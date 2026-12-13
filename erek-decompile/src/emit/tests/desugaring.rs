//! High-level JS/TS desugaring tests: precedence-exact `Logical` /
//! `Conditional` / `OptionalChain` printing, Stage-B phi-diamond folds (`??`,
//! `?.`, `&&`, `||`, `?:`), TypeScript `enum` IIFE recovery, TypeScript
//! `@Decorator` recovery + `sugar` metadata API, and multi-field object
//! destructuring (`Leaf::ObjDestructure`).

use super::*;
use crate::sugar::{
    ClassDecoratorPlan, ClassDecorators, DecoratedMemberKey, LogicalOp, OptionalStep,
    extract_ts_decorators,
};
use erek_ir::function::{Edge, EdgeKind};
use erek_ir::op::{CallKind, MemberAttrs, ModuleVarKind};

fn add_block(m: &mut Module, f: FuncId) -> BlockId {
    let b = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.func_mut(f).unwrap().blocks.push(b);
    b
}

fn add_edge(m: &mut Module, from: BlockId, to: BlockId) {
    m.block_mut(to).unwrap().preds.push(Edge {
        from,
        kind: EdgeKind::Normal,
    });
}

fn emit_stmt_str(m: &Module, stmt: &Stmt) -> String {
    let opts = EmitOptions::default();
    let mut em = emitter(m, &opts);
    let mut out = String::new();
    em.emit_stmt(stmt, 0, &mut out);
    out
}

#[test]
fn logical_conditional_and_optional_chain_precedence_and_stmt_parens() {
    let m = mk_module();

    // ECMA-262 CoalesceExpression rule: `??` cannot mix directly with `&&`/`||` without parens.
    let or_in_nullish = Expr::Logical {
        op: LogicalOp::Nullish,
        left: bx(Expr::Logical {
            op: LogicalOp::Or,
            left: bx(id("a")),
            right: bx(id("b")),
        }),
        right: bx(id("c")),
    };
    assert_eq!(ex(&m, &or_in_nullish), "(a || b) ?? c");

    let and_on_right_of_nullish = Expr::Logical {
        op: LogicalOp::Nullish,
        left: bx(id("a")),
        right: bx(Expr::Logical {
            op: LogicalOp::And,
            left: bx(id("b")),
            right: bx(id("c")),
        }),
    };
    assert_eq!(ex(&m, &and_on_right_of_nullish), "a ?? (b && c)");

    let nullish_in_or = Expr::Logical {
        op: LogicalOp::Or,
        left: bx(Expr::Logical {
            op: LogicalOp::Nullish,
            left: bx(id("a")),
            right: bx(id("b")),
        }),
        right: bx(id("c")),
    };
    assert_eq!(ex(&m, &nullish_in_or), "(a ?? b) || c");

    // Same-operator left-associativity (`a && (b && c)` vs `a && b && c`).
    let right_nested_and = Expr::Logical {
        op: LogicalOp::And,
        left: bx(id("a")),
        right: bx(Expr::Logical {
            op: LogicalOp::And,
            left: bx(id("b")),
            right: bx(id("c")),
        }),
    };
    assert_eq!(ex(&m, &right_nested_and), "a && (b && c)");

    // Conditional right-associativity and nested cond parenthesization.
    let right_assoc_cond = Expr::Conditional {
        cond: bx(id("c1")),
        then_expr: bx(id("a")),
        else_expr: bx(Expr::Conditional {
            cond: bx(id("c2")),
            then_expr: bx(id("b")),
            else_expr: bx(id("d")),
        }),
    };
    assert_eq!(ex(&m, &right_assoc_cond), "c1 ? a : c2 ? b : d");

    let cond_in_cond = Expr::Conditional {
        cond: bx(Expr::Conditional {
            cond: bx(id("c1")),
            then_expr: bx(id("a")),
            else_expr: bx(id("b")),
        }),
        then_expr: bx(id("x")),
        else_expr: bx(id("y")),
    };
    assert_eq!(ex(&m, &cond_in_cond), "(c1 ? a : b) ? x : y");

    // OptionalChain: single short-circuit scope vs outer member/new outside scope.
    let chain = Expr::OptionalChain {
        base: bx(id("a")),
        steps: vec![
            OptionalStep::PropName {
                optional: true,
                name: "b".to_string(),
                dot_legal: true,
            },
            OptionalStep::PropName {
                optional: false,
                name: "foo-bar".to_string(),
                dot_legal: false,
            },
            OptionalStep::PropDyn {
                optional: true,
                key: bx(id("k")),
            },
            OptionalStep::Call {
                optional: false,
                args: vec![id("x"), num(1.0)],
            },
        ],
    };
    assert_eq!(ex(&m, &chain), "a?.b[\"foo-bar\"]?.[k](x, 1.0)");

    let short_a_b = Expr::OptionalChain {
        base: bx(id("a")),
        steps: vec![OptionalStep::PropName {
            optional: true,
            name: "b".to_string(),
            dot_legal: true,
        }],
    };
    let outer_prop = Expr::PropName {
        object: bx(short_a_b.clone()),
        name: "c".to_string(),
        dot_legal: true,
    };
    assert_eq!(ex(&m, &outer_prop), "(a?.b).c");

    let outer_new = Expr::Call {
        callee: bx(short_a_b),
        this: None,
        args: vec![],
        kind: CallKind::New,
    };
    assert_eq!(ex(&m, &outer_new), "new (a?.b)()");

    let neg_base = Expr::OptionalChain {
        base: bx(num(-1.0)),
        steps: vec![
            OptionalStep::PropName {
                optional: true,
                name: "toString".to_string(),
                dot_legal: true,
            },
            OptionalStep::Call {
                optional: false,
                args: vec![],
            },
        ],
    };
    assert_eq!(ex(&m, &neg_base), "(-1.0)?.toString()");

    // Statement-position `{` / `function` parenthesization across Logical / Conditional / OptionalChain.
    let mut m_cls = mk_module();
    let fn0 = add_ret_fn(&mut m_cls, "fn0");
    let fn_expr = Expr::Closure {
        body: fn0,
        name: "fn0".to_string(),
        kind: FunctionKind::Function,
        captures: vec![],
    };
    assert_eq!(
        emit_stmt_str(
            &m_cls,
            &Stmt::Expr(Expr::Logical {
                op: LogicalOp::Or,
                left: bx(fn_expr.clone()),
                right: bx(id("fallback")),
            })
        ),
        "(function fn0() {\n  return;\n}) || fallback;\n"
    );
    assert_eq!(
        emit_stmt_str(
            &m_cls,
            &Stmt::Expr(Expr::OptionalChain {
                base: bx(fn_expr.clone()),
                steps: vec![OptionalStep::PropName {
                    optional: true,
                    name: "name".to_string(),
                    dot_legal: true,
                }],
            })
        ),
        "(function fn0() {\n  return;\n})?.name;\n"
    );
    assert_eq!(
        emit_stmt_str(
            &m_cls,
            &Stmt::Expr(Expr::Conditional {
                cond: bx(fn_expr),
                then_expr: bx(num(1.0)),
                else_expr: bx(num(2.0)),
            })
        ),
        "(function fn0() {\n  return;\n}) ? 1.0 : 2.0;\n"
    );
    let iter_obj = Expr::IterResultObj {
        value: bx(num(1.0)),
        done: bx(Expr::Lit(Lit::Bool(false))),
    };
    assert_eq!(
        emit_stmt_str(
            &m,
            &Stmt::Expr(Expr::Logical {
                op: LogicalOp::Or,
                left: bx(iter_obj.clone()),
                right: bx(id("fallback")),
            })
        ),
        "({ value: 1.0, done: false } /*iter-result*/ || fallback);\n"
    );
    assert_eq!(
        emit_stmt_str(
            &m,
            &Stmt::Expr(Expr::OptionalChain {
                base: bx(iter_obj.clone()),
                steps: vec![OptionalStep::PropName {
                    optional: true,
                    name: "value".to_string(),
                    dot_legal: true,
                }],
            })
        ),
        "({ value: 1.0, done: false } /*iter-result*/?.value);\n"
    );
    assert_eq!(
        emit_stmt_str(
            &m,
            &Stmt::Expr(Expr::Conditional {
                cond: bx(iter_obj),
                then_expr: bx(num(1.0)),
                else_expr: bx(num(2.0)),
            })
        ),
        "({ value: 1.0, done: false } /*iter-result*/ ? 1.0 : 2.0);\n"
    );
    let obj_lit = Expr::ObjectLit {
        entries: vec![(Lit::String("a".to_string()), Lit::Number(1.0_f64.to_bits()))],
    };
    assert_eq!(
        emit_stmt_str(
            &m,
            &Stmt::Expr(Expr::Logical {
                op: LogicalOp::Or,
                left: bx(obj_lit.clone()),
                right: bx(id("fallback")),
            })
        ),
        "({a: 1.0}) || fallback;\n"
    );
    assert_eq!(
        emit_stmt_str(
            &m,
            &Stmt::Expr(Expr::OptionalChain {
                base: bx(obj_lit),
                steps: vec![OptionalStep::PropName {
                    optional: true,
                    name: "a".to_string(),
                    dot_legal: true,
                }],
            })
        ),
        "({a: 1.0})?.a;\n"
    );

    // Dump surface coverage for new Expr variants.
    let dumped = crate::dump::dump_expr(&or_in_nullish);
    assert!(dumped.contains("??") && dumped.contains("||"), "{dumped}");
    let dumped_opt = crate::dump::dump_expr(&chain);
    assert!(dumped_opt.contains("?.b"), "{dumped_opt}");
}

#[test]
fn phi_diamond_folds_nullish_optional_logical_ternary_and_bailouts() {
    // 1. End-to-end IR diamond: `const t = f(); return t == null ? d : t;` => `return f() ?? d;`
    let mut m = mk_module();
    let f = add_fn(&mut m, "test_nullish_call");
    let _this = add_param(&mut m, f);
    let fn_p = add_param(&mut m, f);
    let def_p = add_param(&mut m, f);
    let b0 = entry_of(&m, f);
    let b_null = add_block(&mut m, f);
    let b_keep = add_block(&mut m, f);
    let b_merge = add_block(&mut m, f);
    add_edge(&mut m, b0, b_null);
    add_edge(&mut m, b0, b_keep);
    add_edge(&mut m, b_null, b_merge);
    add_edge(&mut m, b_keep, b_merge);

    let call_v = emit_val(
        &mut m,
        b0,
        Op::Call {
            callee: fn_p,
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );
    let c_null = m.consts.push(Const::Null);
    let null_v = emit_val(&mut m, b0, Op::LoadConst(c_null));
    let is_nullish = emit_val(
        &mut m,
        b0,
        Op::Compare {
            op: CmpOp::Eq,
            lhs: call_v,
            rhs: null_v,
        },
    );
    push_inst(
        &mut m,
        b0,
        Op::CondBranch {
            cond: is_nullish,
            true_dest: b_null,
            false_dest: b_keep,
        },
    );
    push_inst(&mut m, b_null, Op::Branch { dest: b_merge });
    push_inst(&mut m, b_keep, Op::Branch { dest: b_merge });
    let norm = |from: BlockId| Edge {
        from,
        kind: EdgeKind::Normal,
    };
    let phi_v = emit_val(
        &mut m,
        b_merge,
        Op::Phi {
            entries: vec![(norm(b_null), def_p), (norm(b_keep), call_v)],
        },
    );
    push_inst(&mut m, b_merge, Op::Return { value: Some(phi_v) });

    // 2. End-to-end IR diamond: `a == null ? undefined : a.b.c(1)` => `return a?.b.c(1);`
    let f_opt = add_fn(&mut m, "test_optional_chain");
    let _this2 = add_param(&mut m, f_opt);
    let a_p = add_param(&mut m, f_opt);
    let ob0 = entry_of(&m, f_opt);
    let ob_undef = add_block(&mut m, f_opt);
    let ob_chain = add_block(&mut m, f_opt);
    let ob_merge = add_block(&mut m, f_opt);
    add_edge(&mut m, ob0, ob_undef);
    add_edge(&mut m, ob0, ob_chain);
    add_edge(&mut m, ob_undef, ob_merge);
    add_edge(&mut m, ob_chain, ob_merge);

    let null2 = emit_val(&mut m, ob0, Op::LoadConst(c_null));
    let cmp_opt = emit_val(
        &mut m,
        ob0,
        Op::Compare {
            op: CmpOp::Eq,
            lhs: a_p,
            rhs: null2,
        },
    );
    push_inst(
        &mut m,
        ob0,
        Op::CondBranch {
            cond: cmp_opt,
            true_dest: ob_undef,
            false_dest: ob_chain,
        },
    );
    let c_undef = m.consts.push(Const::Undefined);
    let undef_v = emit_val(&mut m, ob_undef, Op::LoadConst(c_undef));
    push_inst(&mut m, ob_undef, Op::Branch { dest: ob_merge });

    let s_b = m.sym.intern("b");
    let s_c = m.sym.intern("c");
    let ab = emit_val(
        &mut m,
        ob_chain,
        Op::LoadProp {
            object: a_p,
            name: s_b,
        },
    );
    let abc_fn = emit_val(
        &mut m,
        ob_chain,
        Op::LoadProp {
            object: ab,
            name: s_c,
        },
    );
    let c_one = m.consts.push(Const::number(1.0));
    let one_v = emit_val(&mut m, ob_chain, Op::LoadConst(c_one));
    let abc_call = emit_val(
        &mut m,
        ob_chain,
        Op::Call {
            callee: abc_fn,
            this: Some(ab),
            args: vec![one_v],
            kind: CallKind::Dynamic,
        },
    );
    push_inst(&mut m, ob_chain, Op::Branch { dest: ob_merge });
    let opt_phi = emit_val(
        &mut m,
        ob_merge,
        Op::Phi {
            entries: vec![(norm(ob_undef), undef_v), (norm(ob_chain), abc_call)],
        },
    );
    push_inst(
        &mut m,
        ob_merge,
        Op::Return {
            value: Some(opt_phi),
        },
    );

    let dec = decompile_module(&m, &EmitOptions::default());
    assert!(
        dec.text.contains("return p1() ?? p2;"),
        "expected `p1() ?? p2`:\n{}",
        dec.text
    );
    assert!(
        dec.text.contains("return p1?.b.c(1.0);"),
        "expected `p1?.b.c(1.0)`:\n{}",
        dec.text
    );

    // 3. Stage-B 2-step strict nullish (`a !== null && a !== undefined` -> `a ?? false` / `a ?? true`),
    //    `&&`, `||`, boolean identity, detached optional call guard, and 3-arm phi bailout.
    let strict_not_null = |e: Expr| Expr::Compare {
        op: CmpOp::StrictNotEq,
        left: bx(e),
        right: bx(Expr::Lit(Lit::Null)),
    };
    let strict_not_undef = |e: Expr| Expr::Compare {
        op: CmpOp::StrictNotEq,
        left: bx(e),
        right: bx(Expr::Lit(Lit::Undefined)),
    };
    let mut nodes = vec![
        // 2-step es2abc `a ?? false`
        SNode::If {
            cond: strict_not_null(id("a")),
            then: vec![
                SNode::If {
                    cond: strict_not_undef(id("a")),
                    then: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::PhiAssign {
                        target: "phi_inner".to_string(),
                        value: id("a"),
                        to: BlockId::new(0),
                        exceptional: false,
                    })])],
                    otherwise: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::PhiAssign {
                        target: "phi_inner".to_string(),
                        value: Expr::Lit(Lit::Bool(false)),
                        to: BlockId::new(0),
                        exceptional: false,
                    })])],
                },
                SNode::Stmts(vec![
                    Leaf::Raw(Stmt::PhiDecl {
                        name: "phi_inner".to_string(),
                        value_id: ValueId::new(10),
                    }),
                    Leaf::Raw(Stmt::PhiAssign {
                        target: "phi_outer".to_string(),
                        value: Expr::Temp {
                            value: ValueId::new(10),
                            name: "phi_inner".to_string(),
                        },
                        to: BlockId::new(0),
                        exceptional: false,
                    }),
                ]),
            ],
            otherwise: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::PhiAssign {
                target: "phi_outer".to_string(),
                value: Expr::Lit(Lit::Bool(false)),
                to: BlockId::new(0),
                exceptional: false,
            })])],
        },
        SNode::Stmts(vec![
            Leaf::Raw(Stmt::PhiDecl {
                name: "phi_outer".to_string(),
                value_id: ValueId::new(11),
            }),
            Leaf::Raw(Stmt::Expr(Expr::Temp {
                value: ValueId::new(11),
                name: "phi_outer".to_string(),
            })),
        ]),
        // Detached optional call: `const fn_tmp = obj.m; fn_tmp == null ? undefined : fn_tmp(1)`
        // MUST keep `const fn_tmp = obj.m; fn_tmp?.(1)` to preserve `this = undefined`.
        SNode::Stmts(vec![Leaf::Raw(Stmt::Declare {
            name: "fn_tmp".to_string(),
            mutable: false,
            value: Expr::PropName {
                object: bx(id("obj")),
                name: "m".to_string(),
                dot_legal: true,
            },
            value_id: ValueId::new(20),
        })]),
        SNode::If {
            cond: Expr::Compare {
                op: CmpOp::Eq,
                left: bx(Expr::Temp {
                    value: ValueId::new(20),
                    name: "fn_tmp".to_string(),
                }),
                right: bx(Expr::Lit(Lit::Null)),
            },
            then: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::PhiAssign {
                target: "phi_det".to_string(),
                value: Expr::Lit(Lit::Undefined),
                to: BlockId::new(0),
                exceptional: false,
            })])],
            otherwise: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::PhiAssign {
                target: "phi_det".to_string(),
                value: Expr::Call {
                    callee: bx(Expr::Temp {
                        value: ValueId::new(20),
                        name: "fn_tmp".to_string(),
                    }),
                    this: None,
                    args: vec![num(1.0)],
                    kind: CallKind::Dynamic,
                },
                to: BlockId::new(0),
                exceptional: false,
            })])],
        },
        SNode::Stmts(vec![
            Leaf::Raw(Stmt::PhiDecl {
                name: "phi_det".to_string(),
                value_id: ValueId::new(21),
            }),
            Leaf::Raw(Stmt::Return(Some(Expr::Temp {
                value: ValueId::new(21),
                name: "phi_det".to_string(),
            }))),
        ]),
    ];

    let mut fstats = crate::folds::FoldStats::default();
    crate::folds::fold(&mut nodes, &mut fstats);
    let opts = EmitOptions::default();
    let mut em = emitter(&m, &opts);
    let mut rendered = String::new();
    em.emit_nodes(&nodes, 0, &mut rendered);
    assert!(
        rendered.contains("a ?? false;"),
        "2-step strict nullish must fold to `a ?? false;`:\n{rendered}"
    );
    assert!(
        rendered.contains("const fn_tmp = obj.m;\nreturn fn_tmp?.(1.0);"),
        "detached optional call must preserve `this = undefined`:\n{rendered}"
    );
}

#[test]
fn ts_enum_iife_recovery_es2abc_and_tsc_respects_ts_and_extension_gating() {
    let mut m = mk_module();

    // Helper closure `(function(Color) { Color[Color["Red"] = 0] = "Red"; Color[Color["Neg"] = -1] = "Neg"; Color["Label"] = "ok"; })`
    let enum_helper = add_fn(&mut m, "color_iife");
    {
        let _this = add_param(&mut m, enum_helper);
        let p_e = add_param(&mut m, enum_helper);
        let b = entry_of(&m, enum_helper);

        let k_red = m.sym.intern("Red");
        let s_red = m.consts.intern(Const::String(k_red));
        let v_red_s = emit_val(&mut m, b, Op::LoadConst(s_red));
        let c_zero = m.consts.push(Const::number(0.0));
        let v_zero = emit_val(&mut m, b, Op::LoadConst(c_zero));
        push_inst(
            &mut m,
            b,
            Op::StoreProp {
                object: p_e,
                name: k_red,
                value: v_zero,
            },
        );
        push_inst(
            &mut m,
            b,
            Op::StorePropIdx {
                object: p_e,
                index: v_zero,
                value: v_red_s,
            },
        );

        let k_neg = m.sym.intern("Neg");
        let s_neg = m.consts.intern(Const::String(k_neg));
        let v_neg_s = emit_val(&mut m, b, Op::LoadConst(s_neg));
        let c_m1 = m.consts.push(Const::number(-1.0));
        let v_m1 = emit_val(&mut m, b, Op::LoadConst(c_m1));
        push_inst(
            &mut m,
            b,
            Op::StoreProp {
                object: p_e,
                name: k_neg,
                value: v_m1,
            },
        );
        push_inst(
            &mut m,
            b,
            Op::StorePropIdx {
                object: p_e,
                index: v_m1,
                value: v_neg_s,
            },
        );

        let k_lbl = m.sym.intern("Label");
        let sym_ok = m.sym.intern("ok");
        let c_ok = m.consts.intern(Const::String(sym_ok));
        let v_ok = emit_val(&mut m, b, Op::LoadConst(c_ok));
        push_inst(
            &mut m,
            b,
            Op::StoreProp {
                object: p_e,
                name: k_lbl,
                value: v_ok,
            },
        );
        push_inst(&mut m, b, Op::Return { value: None });
    }

    // Main function with es2abc diamond `let Color; (function(p){...})(Color || (Color = {}));`
    let f_main = add_fn(&mut m, "func_main_0");
    {
        let _this = add_param(&mut m, f_main);
        let b0 = entry_of(&m, f_main);
        let b_have = add_block(&mut m, f_main);
        let b_init = add_block(&mut m, f_main);
        let b_merge = add_block(&mut m, f_main);
        add_edge(&mut m, b0, b_have);
        add_edge(&mut m, b0, b_init);
        add_edge(&mut m, b_have, b_merge);
        add_edge(&mut m, b_init, b_merge);

        // Export `Color` from module slot 0 so `slot_names` resolves slot 0 -> `Color`.
        let s_color = m.sym.intern("Color");
        m.exports.push(ExportDecl::Local {
            local_name: s_color,
            export_name: s_color,
        });

        let df = emit_val(
            &mut m,
            b0,
            Op::DefineFunc {
                env: erek_ir::EnvBase::Current,
                body: enum_helper,
                captures: vec![],
                length: 1,
            },
        );
        let cl = emit_val(&mut m, b0, Op::AllocClosure { func: df });
        let cur = emit_val(
            &mut m,
            b0,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::Local,
            },
        );
        push_inst(
            &mut m,
            b0,
            Op::CondBranch {
                cond: cur,
                true_dest: b_have,
                false_dest: b_init,
            },
        );
        push_inst(&mut m, b_have, Op::Branch { dest: b_merge });

        let empty_shape = m.consts.push_array(vec![]);
        let empty_obj = emit_val(&mut m, b_init, Op::AllocObject { shape: empty_shape });
        push_inst(
            &mut m,
            b_init,
            Op::StoreModuleVar {
                index: 0,
                value: empty_obj,
            },
        );
        push_inst(&mut m, b_init, Op::Branch { dest: b_merge });

        let arg_phi = emit_val(
            &mut m,
            b_merge,
            Op::Phi {
                entries: vec![
                    (
                        Edge {
                            from: b_have,
                            kind: EdgeKind::Normal,
                        },
                        cur,
                    ),
                    (
                        Edge {
                            from: b_init,
                            kind: EdgeKind::Normal,
                        },
                        empty_obj,
                    ),
                ],
            },
        );
        let _ = emit_val(
            &mut m,
            b_merge,
            Op::Call {
                callee: cl,
                this: None,
                args: vec![arg_phi],
                kind: CallKind::Dynamic,
            },
        );
        push_inst(&mut m, b_merge, Op::Return { value: None });
    }
    m.classes[0].methods.push(f_main);

    // 1. Plain JS mode (`ts: false`, `extension: None`): MUST NOT emit `enum Color`!
    let js_out = decompile_module(&m, &EmitOptions::default());
    assert!(
        !js_out.text.contains("enum Color"),
        "plain JS mode must never emit TS `enum` syntax:\n{}",
        js_out.text
    );

    // 2. TypeScript mode (`ts: true`): MUST emit `enum Color` with exact integer formatting!
    let ts_opts = EmitOptions {
        ts: true,
        ..EmitOptions::default()
    };
    let ts_out = decompile_module(&m, &ts_opts);
    assert!(
        ts_out
            .text
            .contains("enum Color {\n  Red = 0,\n  Neg = -1,\n  Label = \"ok\",\n}\n"),
        "TS mode must recover top-level `enum Color`:\n{}",
        ts_out.text
    );
    assert!(
        !ts_out.text.contains("let Color;"),
        "TS mode must suppress shadowing `let Color;` predeclaration:\n{}",
        ts_out.text
    );
    assert!(
        !ts_out.text.contains("color_iife"),
        "consumed enum IIFE helper must not appear in TS output:\n{}",
        ts_out.text
    );

    let split_ts = crate::split::decompile_module_split(&m, &ts_opts);
    assert_eq!(split_ts.files.len(), 1);
    assert!(
        split_ts.files[0]
            .text
            .contains("enum Color {\n  Red = 0,\n  Neg = -1,\n  Label = \"ok\",\n}\n")
            && !split_ts.files[0].text.contains("let Color;"),
        "split TS mode must hoist top-level `enum Color` without `let Color;`:\n{}",
        split_ts.files[0].text
    );

    // 3. Extension mode (`ts: false`, `extension: Some(...)`) unwrapped module init + split mode:
    #[derive(Debug)]
    struct UnwrapInitExt;
    impl DecompileExtension for UnwrapInitExt {
        fn try_emit_module_init(
            &self,
            em: &mut Emitter<'_>,
            func: FuncId,
            out: &mut String,
        ) -> bool {
            let body = em.peek_prepared(func, true).body().to_vec();
            em.emit_nodes(&body, 0, out);
            true
        }
    }
    let ext_opts = EmitOptions {
        extension: Some(std::sync::Arc::new(UnwrapInitExt)),
        ..EmitOptions::default()
    };
    let ext_out = decompile_module(&m, &ext_opts);
    assert!(
        ext_out
            .text
            .contains("enum Color {\n  Red = 0,\n  Neg = -1,\n  Label = \"ok\",\n}\n"),
        "extension mode must recover top-level `enum Color`:\n{}",
        ext_out.text
    );
    assert!(
        !ext_out.text.contains("let Color;"),
        "top-level `let Color;` hoist must be suppressed when `enum Color` is emitted:\n{}",
        ext_out.text
    );

    let split_ext = crate::split::decompile_module_split(&m, &ext_opts);
    assert_eq!(split_ext.files.len(), 1);
    assert!(
        split_ext.files[0].text.contains("enum Color {"),
        "split extension mode must recover `enum Color`:\n{}",
        split_ext.files[0].text
    );
    assert!(
        !split_ext.files[0].text.contains("let Color;"),
        "split extension mode must suppress duplicate `let Color;`:\n{}",
        split_ext.files[0].text
    );

    // 4. `--forensic` (`EmitOptions::with_forensic(true)`) on dynamic JS/TS must be
    //    byte-for-byte identical to non-forensic output (never activating sugar/enum/unwrap
    //    gates on plain JS, and never disabling `@Decorator` / `enum` recovery on `--ts`),
    //    across single-file, split, and chunked/oversized split paths:
    let forensic_js_opts = EmitOptions::default().with_forensic(true);
    assert!(forensic_js_opts.is_forensic());
    assert!(!forensic_js_opts.has_sugar_extension());
    let forensic_js_out = decompile_module(&m, &forensic_js_opts);
    assert_eq!(forensic_js_out.text, js_out.text);
    assert_eq!(forensic_js_out.stats, js_out.stats);

    let split_js = crate::split::decompile_module_split(&m, &EmitOptions::default());
    let split_forensic_js = crate::split::decompile_module_split(&m, &forensic_js_opts);
    assert_eq!(split_forensic_js.files, split_js.files);
    assert_eq!(split_forensic_js.stats, split_js.stats);

    let tiny_limits = BatchLimits {
        max_insts: 1,
        max_funcs: 1,
    };
    let mut split_js_chunked = Vec::new();
    let stats_js_chunked = crate::split::decompile_module_split_each_with_limits(
        &m,
        &EmitOptions::default(),
        tiny_limits,
        |f| -> Result<(), std::convert::Infallible> {
            split_js_chunked.push(f);
            Ok(())
        },
    )
    .unwrap();
    let mut split_forensic_chunked = Vec::new();
    let stats_forensic_chunked = crate::split::decompile_module_split_each_with_limits(
        &m,
        &forensic_js_opts,
        tiny_limits,
        |f| -> Result<(), std::convert::Infallible> {
            split_forensic_chunked.push(f);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(split_forensic_chunked, split_js_chunked);
    assert_eq!(stats_forensic_chunked, stats_js_chunked);

    let forensic_ts_opts = ts_opts.clone().with_forensic(true);
    let forensic_ts_out = decompile_module(&m, &forensic_ts_opts);
    assert_eq!(forensic_ts_out.text, ts_out.text);
    assert_eq!(forensic_ts_out.stats, ts_out.stats);
    let split_forensic_ts = crate::split::decompile_module_split(&m, &forensic_ts_opts);
    assert_eq!(split_forensic_ts.files, split_ts.files);
    assert_eq!(split_forensic_ts.stats, split_ts.stats);

    // 5. `EmitOptions::with_forensic(false)` round-trip unwrapping:
    let plain_roundtrip = EmitOptions::default()
        .with_forensic(true)
        .with_forensic(true)
        .with_forensic(false);
    assert!(!plain_roundtrip.is_forensic());
    assert!(!plain_roundtrip.has_sugar_extension());
    assert!(plain_roundtrip.extension.is_none());

    let sugar_arc: std::sync::Arc<dyn DecompileExtension> = std::sync::Arc::new(UnwrapInitExt);
    let wrapped_sugar = EmitOptions {
        extension: Some(sugar_arc.clone()),
        ..EmitOptions::default()
    }
    .with_forensic(true);
    assert!(wrapped_sugar.is_forensic());
    assert!(wrapped_sugar.has_sugar_extension());
    assert!(
        format!("{forensic_js_opts:?}").contains("ForensicExtensionWrapper { has_inner: false }"),
        "{forensic_js_opts:?}"
    );
    assert!(
        format!("{wrapped_sugar:?}").contains("ForensicExtensionWrapper { has_inner: true }"),
        "{wrapped_sugar:?}"
    );
    let unwrapped_sugar = wrapped_sugar.with_forensic(false);
    assert!(!unwrapped_sugar.is_forensic());
    assert!(unwrapped_sugar.has_sugar_extension());
    assert!(std::sync::Arc::ptr_eq(
        unwrapped_sugar.extension.as_ref().unwrap(),
        &sugar_arc
    ));
}

#[test]
fn ts_decorator_recovery_es2abc_tslib_and_sugar_void_allowlist() {
    let mut m = mk_module();
    let ctor = add_fn(&mut m, "Service");
    m.func_mut(ctor).unwrap().kind = FunctionKind::Constructor;
    {
        let _f = add_param(&mut m, ctor);
        let _nt = add_param(&mut m, ctor);
        let this = add_param(&mut m, ctor);
        let b = entry_of(&m, ctor);
        push_inst(&mut m, b, Op::Return { value: Some(this) });
    }
    let run_m = add_fn(&mut m, "run");
    {
        let _f = add_param(&mut m, run_m);
        let _nt = add_param(&mut m, run_m);
        let _this = add_param(&mut m, run_m);
        let b = entry_of(&m, run_m);
        let c = m.consts.push(Const::number(42.0));
        let v = emit_val(&mut m, b, Op::LoadConst(c));
        push_inst(&mut m, b, Op::Return { value: Some(v) });
    }
    let get_v = add_fn(&mut m, "val");
    m.func_mut(get_v).unwrap().kind = FunctionKind::Getter;
    {
        let _f = add_param(&mut m, get_v);
        let _nt = add_param(&mut m, get_v);
        let _this = add_param(&mut m, get_v);
        let b = entry_of(&m, get_v);
        let c = m.consts.push(Const::number(1.0));
        let v = emit_val(&mut m, b, Op::LoadConst(c));
        push_inst(&mut m, b, Op::Return { value: Some(v) });
    }
    let set_v = add_fn(&mut m, "val");
    m.func_mut(set_v).unwrap().kind = FunctionKind::Setter;
    {
        let _f = add_param(&mut m, set_v);
        let _nt = add_param(&mut m, set_v);
        let _this = add_param(&mut m, set_v);
        let _arg = add_param(&mut m, set_v);
        let b = entry_of(&m, set_v);
        push_inst(&mut m, b, Op::Return { value: None });
    }

    let s_run = m.sym.intern("run");
    let s_val = m.sym.intern("val");
    let ck_run = m.consts.intern(Const::String(s_run));
    let cm_run = m.consts.intern(Const::method_ref(run_m));
    let ck_gv = m.consts.intern(Const::String(s_val));
    let cm_gv = m.consts.intern(Const::method_ref(get_v));
    let ck_sv = m.consts.intern(Const::String(s_val));
    let cm_sv = m.consts.intern(Const::method_ref(set_v));
    let members = m
        .consts
        .push_array(vec![ck_run, cm_run, ck_gv, cm_gv, ck_sv, cm_sv]);
    let member_attrs = vec![
        MemberAttrs {
            kind: FunctionKind::Function,
            is_static: false,
        },
        MemberAttrs {
            kind: FunctionKind::Getter,
            is_static: false,
        },
        MemberAttrs {
            kind: FunctionKind::Setter,
            is_static: false,
        },
    ];

    // 1. Test `es2abc` inline decorators + `sugar::extract_ts_decorators` void class allowlist.
    let cls_expr = Expr::Class {
        ctor,
        name: "Service".to_string(),
        heritage: None,
        members,
        member_attrs: member_attrs.clone(),
        sendable: false,
    };
    let proto_expr = Expr::PropName {
        object: bx(id("Service")),
        name: "prototype".to_string(),
        dot_legal: true,
    };
    let str_lit = |s: &str| Expr::Lit(Lit::String(s.to_string()));
    let es2abc_nodes = vec![SNode::Stmts(vec![
        Leaf::Decl {
            name: "Service".to_string(),
            mutable: true,
            value: Some(cls_expr.clone()),
        },
        // Field decorator: `PropDec(Service.prototype, "title", undefined);`
        Leaf::Raw(Stmt::Expr(Expr::Call {
            callee: bx(id("PropDec")),
            this: None,
            args: vec![
                proto_expr.clone(),
                str_lit("title"),
                Expr::Lit(Lit::Undefined),
            ],
            kind: CallKind::Dynamic,
        })),
        // Method decorator (folded Wave 2A/2B form):
        // `const d0 = Object.getOwnPropertyDescriptor(Service.prototype, "run");`
        // `Object.defineProperty(Service.prototype, "run", Log("/api")(Service.prototype, "run", d0) || d0);`
        Leaf::Raw(Stmt::Declare {
            name: "d0".to_string(),
            mutable: false,
            value: Expr::Call {
                callee: bx(Expr::PropName {
                    object: bx(id("Object")),
                    name: "getOwnPropertyDescriptor".to_string(),
                    dot_legal: true,
                }),
                this: Some(bx(id("Object"))),
                args: vec![proto_expr.clone(), str_lit("run")],
                kind: CallKind::Dynamic,
            },
            value_id: ValueId::new(1),
        }),
        Leaf::Raw(Stmt::Expr(Expr::Call {
            callee: bx(Expr::PropName {
                object: bx(id("Object")),
                name: "defineProperty".to_string(),
                dot_legal: true,
            }),
            this: Some(bx(id("Object"))),
            args: vec![
                proto_expr.clone(),
                str_lit("run"),
                Expr::Logical {
                    op: LogicalOp::Or,
                    left: bx(Expr::Call {
                        callee: bx(Expr::Call {
                            callee: bx(id("Log")),
                            this: None,
                            args: vec![str_lit("/api")],
                            kind: CallKind::Dynamic,
                        }),
                        this: None,
                        args: vec![
                            proto_expr.clone(),
                            str_lit("run"),
                            Expr::Temp {
                                value: ValueId::new(1),
                                name: "d0".to_string(),
                            },
                        ],
                        kind: CallKind::Dynamic,
                    }),
                    right: bx(Expr::Temp {
                        value: ValueId::new(1),
                        name: "d0".to_string(),
                    }),
                },
            ],
            kind: CallKind::Dynamic,
        })),
        // Accessor decorator on getter/setter pair `val` (must emit `@Computed` ONCE on `get val()`):
        Leaf::Raw(Stmt::Declare {
            name: "d1".to_string(),
            mutable: false,
            value: Expr::Call {
                callee: bx(Expr::PropName {
                    object: bx(id("Object")),
                    name: "getOwnPropertyDescriptor".to_string(),
                    dot_legal: true,
                }),
                this: Some(bx(id("Object"))),
                args: vec![proto_expr.clone(), str_lit("val")],
                kind: CallKind::Dynamic,
            },
            value_id: ValueId::new(2),
        }),
        Leaf::Raw(Stmt::Expr(Expr::Call {
            callee: bx(Expr::PropName {
                object: bx(id("Object")),
                name: "defineProperty".to_string(),
                dot_legal: true,
            }),
            this: Some(bx(id("Object"))),
            args: vec![
                proto_expr.clone(),
                str_lit("val"),
                Expr::Logical {
                    op: LogicalOp::Or,
                    left: bx(Expr::Call {
                        callee: bx(id("Computed")),
                        this: None,
                        args: vec![
                            proto_expr,
                            str_lit("val"),
                            Expr::Temp {
                                value: ValueId::new(2),
                                name: "d1".to_string(),
                            },
                        ],
                        kind: CallKind::Dynamic,
                    }),
                    right: bx(Expr::Temp {
                        value: ValueId::new(2),
                        name: "d1".to_string(),
                    }),
                },
            ],
            kind: CallKind::Dynamic,
        })),
        // Class decorator: `Service = Injectable(Service) || Service;`
        Leaf::Assign {
            target: "Service".to_string(),
            value: Expr::Logical {
                op: LogicalOp::Or,
                left: bx(Expr::Call {
                    callee: bx(id("Injectable")),
                    this: None,
                    args: vec![id("Service")],
                    kind: CallKind::Dynamic,
                }),
                right: bx(id("Service")),
            },
        },
        // Bare void decorator call `RegisterWidget(Service);` (only matched when allowlisted):
        Leaf::Raw(Stmt::Expr(Expr::Call {
            callee: bx(id("RegisterWidget")),
            this: None,
            args: vec![id("Service")],
            kind: CallKind::Dynamic,
        })),
    ])];

    let default_plan: ClassDecoratorPlan = extract_ts_decorators(&es2abc_nodes, &[]);
    let svc_default: &ClassDecorators = default_plan.classes.get("Service").expect("Service plan");
    assert_eq!(svc_default.class_decorators, vec![id("Injectable")]);
    assert!(
        svc_default
            .field_decorators
            .contains_key(&DecoratedMemberKey {
                is_static: false,
                name: "title".to_string(),
            })
    );

    let allow_plan = extract_ts_decorators(&es2abc_nodes, &["RegisterWidget"]);
    assert_eq!(
        allow_plan.classes["Service"].class_decorators,
        vec![id("RegisterWidget"), id("Injectable")]
    );

    // Emit in `--ts` mode and verify `@Injectable`, `@PropDec\n  title;`, `@Log("/api")`,
    // and single `@Computed` on `get val()` (not duplicated on `set val()`), while `RegisterWidget(Service);` stays.
    let mut stripped = es2abc_nodes.clone();
    default_plan.strip_consumed(&mut stripped);
    let ts_opts = EmitOptions {
        ts: true,
        ..EmitOptions::default()
    };
    let mut em_ts = emitter(&m, &ts_opts);
    em_ts.active_ts_decorators = default_plan.classes.clone();
    let mut ts_rendered = String::new();
    em_ts.emit_nodes(&stripped, 0, &mut ts_rendered);
    assert!(
        ts_rendered.contains("@Injectable\nclass Service {\n  @PropDec\n  title;\n  constructor("),
        "expected class & field decorators:\n{ts_rendered}"
    );
    assert!(
        ts_rendered.contains("  @Log(\"/api\")\n  run(p1, p2) {"),
        "expected factory method decorator:\n{ts_rendered}"
    );
    assert_eq!(
        ts_rendered.matches("@Computed").count(),
        1,
        "accessor decorator must appear once on getter, not duplicated on setter:\n{ts_rendered}"
    );
    assert!(
        ts_rendered.contains("RegisterWidget(Service);"),
        "un-allowlisted bare void call must stay intact in generic TS mode:\n{ts_rendered}"
    );

    // 2. Test `tslib` `__decorate` recovery + dead `__decorate` local helper elimination.
    let tslib_nodes = vec![SNode::Stmts(vec![
        Leaf::Decl {
            name: "__decorate".to_string(),
            mutable: true,
            value: Some(id("tslib_decorate_helper")),
        },
        Leaf::Decl {
            name: "Service".to_string(),
            mutable: true,
            value: Some(cls_expr),
        },
        Leaf::Raw(Stmt::Expr(Expr::Call {
            callee: bx(id("__decorate")),
            this: None,
            args: vec![
                Expr::ArrayBuild {
                    elements: vec![ArrayElem::Item(id("StaticDec"))],
                },
                id("Service"),
                str_lit("version"),
                Expr::Lit(Lit::Undefined),
            ],
            kind: CallKind::Dynamic,
        })),
        Leaf::Assign {
            target: "Service".to_string(),
            value: Expr::Call {
                callee: bx(id("__decorate")),
                this: None,
                args: vec![
                    Expr::ArrayBuild {
                        elements: vec![ArrayElem::Item(id("Sealed"))],
                    },
                    id("Service"),
                ],
                kind: CallKind::Dynamic,
            },
        },
    ])];
    let tslib_plan = extract_ts_decorators(&tslib_nodes, &[]);
    assert!(tslib_plan.dead_helpers.contains("__decorate"));
    let mut tslib_stripped = tslib_nodes;
    tslib_plan.strip_consumed(&mut tslib_stripped);
    let mut em_ts2 = emitter(&m, &ts_opts);
    em_ts2.active_ts_decorators = tslib_plan.classes;
    let mut tslib_rendered = String::new();
    em_ts2.emit_nodes(&tslib_stripped, 0, &mut tslib_rendered);
    assert!(
        !tslib_rendered.contains("__decorate"),
        "dead `__decorate` helper and calls must be stripped:\n{tslib_rendered}"
    );
    assert!(
        tslib_rendered.contains("@Sealed\nclass Service {\n  @StaticDec\n  static version;\n"),
        "expected `@Sealed` and `@StaticDec static version;`:\n{tslib_rendered}"
    );
}

#[test]
fn multi_field_obj_destructure_folds_and_bails_conservatively() {
    let m = mk_module();
    let prop = |vid: u32, tname: &str, field: &str, dot: bool| Expr::PropName {
        object: bx(Expr::Temp {
            value: ValueId::new(vid),
            name: tname.to_string(),
        }),
        name: field.to_string(),
        dot_legal: dot,
    };

    let mut nodes = vec![SNode::Stmts(vec![
        // Positive 1: `const v0 = getCfg(); const a = v0.a; const b2 = v0.b; const hy = v0["x-y"];`
        Leaf::Raw(Stmt::Declare {
            name: "v0".to_string(),
            mutable: false,
            value: Expr::Call {
                callee: bx(id("getCfg")),
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
            value_id: ValueId::new(1),
        }),
        Leaf::Decl {
            name: "a".to_string(),
            mutable: false,
            value: Some(prop(1, "v0", "a", true)),
        },
        Leaf::Decl {
            name: "b2".to_string(),
            mutable: false,
            value: Some(prop(1, "v0", "b", true)),
        },
        Leaf::Decl {
            name: "hy".to_string(),
            mutable: false,
            value: Some(prop(1, "v0", "x-y", false)),
        },
        // Negative 1: single-field (`k == 1`) must NOT fold.
        Leaf::Raw(Stmt::Declare {
            name: "v1".to_string(),
            mutable: false,
            value: id("src1"),
            value_id: ValueId::new(2),
        }),
        Leaf::Decl {
            name: "only".to_string(),
            mutable: false,
            value: Some(prop(2, "v1", "only", true)),
        },
        // Negative 2: object literal RHS must NOT fold.
        Leaf::Raw(Stmt::Declare {
            name: "v2".to_string(),
            mutable: false,
            value: Expr::ObjectBuild { entries: vec![] },
            value_id: ValueId::new(3),
        }),
        Leaf::Decl {
            name: "p".to_string(),
            mutable: false,
            value: Some(prop(3, "v2", "p", true)),
        },
        Leaf::Decl {
            name: "q".to_string(),
            mutable: false,
            value: Some(prop(3, "v2", "q", true)),
        },
        // Negative 3: temp `v3` escapes (`total_uses == 3 > k == 2`) — must NOT fold.
        Leaf::Raw(Stmt::Declare {
            name: "v3".to_string(),
            mutable: false,
            value: id("src3"),
            value_id: ValueId::new(4),
        }),
        Leaf::Decl {
            name: "m1".to_string(),
            mutable: true,
            value: Some(prop(4, "v3", "m1", true)),
        },
        Leaf::Decl {
            name: "m2".to_string(),
            mutable: true,
            value: Some(prop(4, "v3", "m2", true)),
        },
        Leaf::Raw(Stmt::Return(Some(Expr::Temp {
            value: ValueId::new(4),
            name: "v3".to_string(),
        }))),
    ])];

    crate::folds::fold_obj_destructure(&mut nodes);
    let opts = EmitOptions::default();
    let mut em = emitter(&m, &opts);
    let mut out = String::new();
    em.emit_nodes(&nodes, 0, &mut out);

    assert!(
        out.contains("const { a, b: b2, \"x-y\": hy } = getCfg();\n"),
        "expected multi-field const destructuring:\n{out}"
    );
    assert!(
        out.contains("const v1 = src1;\nconst only = v1.only;\n"),
        "single-field projection must stay separate:\n{out}"
    );
    assert!(
        out.contains("const v2 = {};\n"),
        "object literal RHS must not destructure:\n{out}"
    );
    assert!(
        out.contains("const v3 = src3;\nlet m1 = v3.m1;\nlet m2 = v3.m2;\nreturn v3;\n"),
        "escaping temp must not destructure:\n{out}"
    );
}

#[test]
fn end_to_end_decompile_module_ts_decorator_gating_and_enum_side_effect_bailout() {
    let mut m = mk_module();

    // Non-enum IIFE helper with an extra side-effect call: MUST NOT recover as `enum`!
    let impure_iife = add_fn(&mut m, "impure_enum_helper");
    {
        let _this = add_param(&mut m, impure_iife);
        let p = add_param(&mut m, impure_iife);
        let b = entry_of(&m, impure_iife);
        let k_a = m.sym.intern("A");
        let c_z = m.consts.push(Const::number(0.0));
        let vz = emit_val(&mut m, b, Op::LoadConst(c_z));
        push_inst(
            &mut m,
            b,
            Op::StoreProp {
                object: p,
                name: k_a,
                value: vz,
            },
        );
        let side_sym = m.sym.intern("sideEffect");
        let side_fn = emit_val(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: side_sym,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: side_fn,
                this: None,
                args: vec![p],
                kind: CallKind::Dynamic,
            },
        );
        push_inst(&mut m, b, Op::Return { value: None });
    }

    // Class + `es2abc` class/field decorator inside `func_main_0`:
    let ctor = add_fn(&mut m, "Controller");
    m.func_mut(ctor).unwrap().kind = FunctionKind::Constructor;
    {
        let _f = add_param(&mut m, ctor);
        let _nt = add_param(&mut m, ctor);
        let this = add_param(&mut m, ctor);
        let b = entry_of(&m, ctor);
        push_inst(&mut m, b, Op::Return { value: Some(this) });
    }
    let f_main = add_fn(&mut m, "func_main_0");
    {
        let _this = add_param(&mut m, f_main);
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
        let s_ctrl = m.sym.intern("Controller");
        push_inst(
            &mut m,
            b,
            Op::StoreGlobalRecord {
                name: s_ctrl,
                value: cls_v,
                is_const: false,
            },
        );
        let ctrl_rd = emit_val(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: s_ctrl,
                default: None,
            },
        );
        let s_proto = m.sym.intern("prototype");
        let proto_v = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: ctrl_rd,
                name: s_proto,
            },
        );
        let s_fdec = m.sym.intern("RouteField");
        let fdec_v = emit_val(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: s_fdec,
                default: None,
            },
        );
        let s_path = m.sym.intern("path");
        let c_path = m.consts.intern(Const::String(s_path));
        let path_v = emit_val(&mut m, b, Op::LoadConst(c_path));
        let c_undef = m.consts.push(Const::Undefined);
        let undef_v = emit_val(&mut m, b, Op::LoadConst(c_undef));
        let _ = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: fdec_v,
                this: None,
                args: vec![proto_v, path_v, undef_v],
                kind: CallKind::Dynamic,
            },
        );

        // Also invoke `impure_iife` on `{}` assigned to `BadEnum`:
        let df = emit_val(
            &mut m,
            b,
            Op::DefineFunc {
                env: erek_ir::EnvBase::Current,
                body: impure_iife,
                captures: vec![],
                length: 1,
            },
        );
        let cl = emit_val(&mut m, b, Op::AllocClosure { func: df });
        let obj = emit_val(
            &mut m,
            b,
            Op::AllocObject {
                shape: empty_members,
            },
        );
        let s_bad = m.sym.intern("BadEnum");
        push_inst(
            &mut m,
            b,
            Op::StoreGlobalRecord {
                name: s_bad,
                value: obj,
                is_const: false,
            },
        );
        let _ = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: cl,
                this: None,
                args: vec![obj],
                kind: CallKind::Dynamic,
            },
        );
        push_inst(&mut m, b, Op::Return { value: None });
    }

    let js = decompile_module(&m, &EmitOptions::default());
    assert!(
        !js.text.contains("@RouteField"),
        "plain JS mode must never emit `@Decorator` syntax:\n{}",
        js.text
    );

    let ts = decompile_module(
        &m,
        &EmitOptions {
            ts: true,
            ..EmitOptions::default()
        },
    );
    assert!(
        ts.text
            .contains("  class Controller$cls {\n    @RouteField\n    path;\n")
            && ts.text.contains("  Controller = Controller$cls;\n"),
        "`--ts` mode must emit `@RouteField` on non-shadowing `Controller$cls` and assign `Controller`:\n{}",
        ts.text
    );
    assert!(
        !ts.text.contains("enum BadEnum"),
        "impure IIFE helper with side-effect call must never fold into `enum`:\n{}",
        ts.text
    );
}

#[test]
fn wave4c_p0_1_value_safe_boolean_negation_and_nan_relational_preservation() {
    let m = mk_module();
    let mk_diamond = |vid: u32, phi_name: &str, cond: Expr, t_val: Expr, f_val: Expr| {
        vec![
            SNode::If {
                cond,
                then: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::PhiAssign {
                    target: phi_name.to_string(),
                    value: t_val,
                    to: BlockId::new(0),
                    exceptional: false,
                })])],
                otherwise: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::PhiAssign {
                    target: phi_name.to_string(),
                    value: f_val,
                    to: BlockId::new(0),
                    exceptional: false,
                })])],
            },
            SNode::Stmts(vec![
                Leaf::Raw(Stmt::PhiDecl {
                    name: phi_name.to_string(),
                    value_id: ValueId::new(vid),
                }),
                Leaf::Raw(Stmt::Expr(Expr::Temp {
                    value: ValueId::new(vid),
                    name: phi_name.to_string(),
                })),
            ]),
        ]
    };

    let not_zero = Expr::Unary {
        op: UnOp::LogicalNot,
        operand: bx(num(0.0)),
    };
    let str_a = Expr::Lit(Lit::String("a".to_string()));
    let mut nodes: Vec<SNode> = Vec::new();
    // 1. `(!0) ? false : "a"` -> `!!0.0 && "a"` (evaluates to `false`, never `0.0 && "a"` = `0.0`).
    nodes.extend(mk_diamond(
        1,
        "p1",
        not_zero.clone(),
        Expr::Lit(Lit::Bool(false)),
        str_a.clone(),
    ));
    // 2. `(!0) ? "a" : true` -> `!!0.0 || "a"` (never `0.0 || "a"` on truthy operand like `!1`).
    let not_one = Expr::Unary {
        op: UnOp::LogicalNot,
        operand: bx(num(1.0)),
    };
    nodes.extend(mk_diamond(
        2,
        "p2",
        not_one,
        str_a.clone(),
        Expr::Lit(Lit::Bool(true)),
    ));
    // 3. `(!0) ? false : true` -> `!!0.0` (evaluates to `false`, never `0.0`).
    nodes.extend(mk_diamond(
        3,
        "p3",
        not_zero.clone(),
        Expr::Lit(Lit::Bool(false)),
        Expr::Lit(Lit::Bool(true)),
    ));
    // 4. `IsFalse(!0) ? true : false` -> `!!0.0` (never `0.0`).
    nodes.extend(mk_diamond(
        4,
        "p4",
        Expr::Unary {
            op: UnOp::IsFalse,
            operand: bx(not_zero),
        },
        Expr::Lit(Lit::Bool(true)),
        Expr::Lit(Lit::Bool(false)),
    ));
    // 5. `(!(a < b)) ? false : "a"` -> `a < b && "a"` (`a < b` IS boolean-valued, safe to unwrap).
    let a_lt_b = Expr::Compare {
        op: CmpOp::Less,
        left: bx(id("a")),
        right: bx(id("b")),
    };
    nodes.extend(mk_diamond(
        5,
        "p5",
        Expr::Unary {
            op: UnOp::LogicalNot,
            operand: bx(a_lt_b.clone()),
        },
        Expr::Lit(Lit::Bool(false)),
        str_a.clone(),
    ));
    // 6. `(a < b) ? false : "a"` -> `!(a < b) && "a"` (NEVER `a >= b && "a"` due to IEEE-754 NaN).
    nodes.extend(mk_diamond(
        6,
        "p6",
        a_lt_b,
        Expr::Lit(Lit::Bool(false)),
        str_a,
    ));

    let mut fstats = crate::folds::FoldStats::default();
    crate::folds::fold(&mut nodes, &mut fstats);
    let opts = EmitOptions::default();
    let mut em = emitter(&m, &opts);
    let mut out = String::new();
    em.emit_nodes(&nodes, 0, &mut out);

    assert!(
        out.contains("!!0.0 && \"a\";\n"),
        "expected `!!0.0 && \"a\";`:\n{out}"
    );
    assert!(
        out.contains("!!1.0 || \"a\";\n"),
        "expected `!!1.0 || \"a\";`:\n{out}"
    );
    assert!(
        out.matches("!!0.0;\n").count() == 2,
        "expected two `!!0.0;` value-safe boolean negations:\n{out}"
    );
    assert!(
        out.contains("a < b && \"a\";\n"),
        "boolean inner comparison should unwrap cleanly:\n{out}"
    );
    assert!(
        out.contains("!(a < b) && \"a\";\n") && !out.contains(">="),
        "relational `<` must never invert to `>=`:\n{out}"
    );
}

#[test]
fn wave4c_p0_2_optional_chain_post_join_and_detached_receiver_preservation() {
    let m = mk_module();
    let eq_null = |e: Expr| Expr::Compare {
        op: CmpOp::Eq,
        left: bx(e),
        right: bx(Expr::Lit(Lit::Null)),
    };

    // 1. `(x?.a).toString()` (post-join `.toString()` MUST NOT flatten to `x?.a.toString()`),
    //    and `y == null ? undefined : (y.a?.b).toString()` MUST NOT flatten to `y?.a?.b.toString()`.
    // 2. `const f = x?.fn; f(1);` and `const f2 = x?.fn; f2?.(1);` MUST keep `this === undefined`.
    // 3. `const m = x?.fn; m.call(x, 1);` MUST preserve TypeError on `x == null` and `this === x`.
    let mut nodes = vec![
        // `(x?.a).toString()`
        SNode::If {
            cond: eq_null(id("x")),
            then: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::PhiAssign {
                target: "t_xa".to_string(),
                value: Expr::Lit(Lit::Undefined),
                to: BlockId::new(0),
                exceptional: false,
            })])],
            otherwise: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::PhiAssign {
                target: "t_xa".to_string(),
                value: Expr::PropName {
                    object: bx(id("x")),
                    name: "a".to_string(),
                    dot_legal: true,
                },
                to: BlockId::new(0),
                exceptional: false,
            })])],
        },
        SNode::Stmts(vec![
            Leaf::Raw(Stmt::PhiDecl {
                name: "t_xa".to_string(),
                value_id: ValueId::new(1),
            }),
            Leaf::Raw(Stmt::Expr(Expr::Call {
                callee: bx(Expr::PropName {
                    object: bx(Expr::Temp {
                        value: ValueId::new(1),
                        name: "t_xa".to_string(),
                    }),
                    name: "toString".to_string(),
                    dot_legal: true,
                }),
                this: Some(bx(Expr::Temp {
                    value: ValueId::new(1),
                    name: "t_xa".to_string(),
                })),
                args: vec![],
                kind: CallKind::Dynamic,
            })),
        ]),
        // Nested guard with inner optional chain + post-join `.toString()`:
        // `y == null ? undefined : (y.a?.b).toString()`
        SNode::If {
            cond: eq_null(id("y")),
            then: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::PhiAssign {
                target: "t_outer".to_string(),
                value: Expr::Lit(Lit::Undefined),
                to: BlockId::new(0),
                exceptional: false,
            })])],
            otherwise: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::PhiAssign {
                target: "t_outer".to_string(),
                value: Expr::Call {
                    callee: bx(Expr::PropName {
                        object: bx(Expr::OptionalChain {
                            base: bx(Expr::PropName {
                                object: bx(id("y")),
                                name: "a".to_string(),
                                dot_legal: true,
                            }),
                            steps: vec![OptionalStep::PropName {
                                optional: true,
                                name: "b".to_string(),
                                dot_legal: true,
                            }],
                        }),
                        name: "toString".to_string(),
                        dot_legal: true,
                    }),
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
                to: BlockId::new(0),
                exceptional: false,
            })])],
        },
        SNode::Stmts(vec![
            Leaf::Raw(Stmt::PhiDecl {
                name: "t_outer".to_string(),
                value_id: ValueId::new(2),
            }),
            Leaf::Raw(Stmt::Expr(Expr::Temp {
                value: ValueId::new(2),
                name: "t_outer".to_string(),
            })),
        ]),
        // `const f = x?.fn; f(1);` (detached non-optional call)
        SNode::If {
            cond: eq_null(id("x")),
            then: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::PhiAssign {
                target: "f_det1".to_string(),
                value: Expr::Lit(Lit::Undefined),
                to: BlockId::new(0),
                exceptional: false,
            })])],
            otherwise: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::PhiAssign {
                target: "f_det1".to_string(),
                value: Expr::PropName {
                    object: bx(id("x")),
                    name: "fn".to_string(),
                    dot_legal: true,
                },
                to: BlockId::new(0),
                exceptional: false,
            })])],
        },
        SNode::Stmts(vec![
            Leaf::Raw(Stmt::PhiDecl {
                name: "f_det1".to_string(),
                value_id: ValueId::new(3),
            }),
            Leaf::Raw(Stmt::Expr(Expr::Call {
                callee: bx(Expr::Temp {
                    value: ValueId::new(3),
                    name: "f_det1".to_string(),
                }),
                this: None,
                args: vec![num(1.0)],
                kind: CallKind::Dynamic,
            })),
        ]),
        // `const f2 = x?.fn; f2?.(1);` (detached optional call)
        SNode::If {
            cond: eq_null(id("x")),
            then: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::PhiAssign {
                target: "f_det2".to_string(),
                value: Expr::Lit(Lit::Undefined),
                to: BlockId::new(0),
                exceptional: false,
            })])],
            otherwise: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::PhiAssign {
                target: "f_det2".to_string(),
                value: Expr::PropName {
                    object: bx(id("x")),
                    name: "fn".to_string(),
                    dot_legal: true,
                },
                to: BlockId::new(0),
                exceptional: false,
            })])],
        },
        SNode::Stmts(vec![Leaf::Raw(Stmt::PhiDecl {
            name: "f_det2".to_string(),
            value_id: ValueId::new(4),
        })]),
        SNode::If {
            cond: eq_null(Expr::Temp {
                value: ValueId::new(4),
                name: "f_det2".to_string(),
            }),
            then: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::PhiAssign {
                target: "res_det2".to_string(),
                value: Expr::Lit(Lit::Undefined),
                to: BlockId::new(0),
                exceptional: false,
            })])],
            otherwise: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::PhiAssign {
                target: "res_det2".to_string(),
                value: Expr::Call {
                    callee: bx(Expr::Temp {
                        value: ValueId::new(4),
                        name: "f_det2".to_string(),
                    }),
                    this: None,
                    args: vec![num(1.0)],
                    kind: CallKind::Dynamic,
                },
                to: BlockId::new(0),
                exceptional: false,
            })])],
        },
        SNode::Stmts(vec![
            Leaf::Raw(Stmt::PhiDecl {
                name: "res_det2".to_string(),
                value_id: ValueId::new(5),
            }),
            Leaf::Raw(Stmt::Expr(Expr::Temp {
                value: ValueId::new(5),
                name: "res_det2".to_string(),
            })),
            // `const m = x?.fn; m.call(x, 2.0);`
            Leaf::Raw(Stmt::Declare {
                name: "m_opt".to_string(),
                mutable: false,
                value: Expr::OptionalChain {
                    base: bx(id("x")),
                    steps: vec![OptionalStep::PropName {
                        optional: true,
                        name: "fn".to_string(),
                        dot_legal: true,
                    }],
                },
                value_id: ValueId::new(6),
            }),
            Leaf::Raw(Stmt::Return(Some(Expr::Call {
                callee: bx(Expr::PropName {
                    object: bx(Expr::Temp {
                        value: ValueId::new(6),
                        name: "m_opt".to_string(),
                    }),
                    name: "call".to_string(),
                    dot_legal: true,
                }),
                this: Some(bx(Expr::Temp {
                    value: ValueId::new(6),
                    name: "m_opt".to_string(),
                })),
                args: vec![id("x"), num(2.0)],
                kind: CallKind::Dynamic,
            }))),
        ]),
    ];

    let mut fstats = crate::folds::FoldStats::default();
    crate::folds::fold(&mut nodes, &mut fstats);
    let opts = EmitOptions::default();
    let mut em = emitter(&m, &opts);
    let mut out = String::new();
    em.emit_nodes(&nodes, 0, &mut out);

    assert!(
        out.contains("(x?.a).toString();\n") && !out.contains("x?.a.toString()"),
        "post-join `.toString()` must stay outside `x?.a`:\n{out}"
    );
    assert!(
        !out.contains("y?.a?.b.toString()"),
        "inner OptionalChain must not be peeled across outer `.toString()`:\n{out}"
    );
    assert!(
        out.contains("const f_det1 = x?.fn;\nf_det1(1.0);\n"),
        "detached `const f = x?.fn; f(1)` must preserve `this === undefined`:\n{out}"
    );
    assert!(
        out.contains("const f_det2 = x?.fn;\nf_det2?.(1.0);\n"),
        "detached `const f = x?.fn; f?.(1)` must preserve `this === undefined`:\n{out}"
    );
    assert!(
        out.contains("return (x?.fn).call(x, 2.0);\n"),
        "`m = x?.fn; m.call(x, 2)` must preserve TypeError on `x == null` and `this === x`:\n{out}"
    );
}

#[test]
fn wave4c_p0_3_p1_2_p2_3_decorator_non_class_guard_outer_store_order_and_parens() {
    let mut m = mk_module();
    let ctor = add_fn(&mut m, "Widget");
    m.func_mut(ctor).unwrap().kind = FunctionKind::Constructor;
    {
        let _f = add_param(&mut m, ctor);
        let _nt = add_param(&mut m, ctor);
        let this = add_param(&mut m, ctor);
        let b = entry_of(&m, ctor);
        push_inst(&mut m, b, Op::Return { value: Some(this) });
    }
    let run_m = add_fn(&mut m, "run");
    {
        let _f = add_param(&mut m, run_m);
        let _nt = add_param(&mut m, run_m);
        let _this = add_param(&mut m, run_m);
        let b = entry_of(&m, run_m);
        push_inst(&mut m, b, Op::Return { value: None });
    }
    let s_run = m.sym.intern("run");
    let ck_run = m.consts.intern(Const::String(s_run));
    let cm_run = m.consts.intern(Const::method_ref(run_m));
    let members = m.consts.push_array(vec![ck_run, cm_run]);
    let member_attrs = vec![MemberAttrs {
        kind: FunctionKind::Function,
        is_static: false,
    }];
    let cls_expr = Expr::Class {
        ctor,
        name: "Widget".to_string(),
        heritage: None,
        members,
        member_attrs,
        sendable: false,
    };
    let proto_expr = Expr::PropName {
        object: bx(id("Widget")),
        name: "prototype".to_string(),
        dot_legal: true,
    };
    let opt_dec = Expr::OptionalChain {
        base: bx(id("ns")),
        steps: vec![OptionalStep::PropName {
            optional: true,
            name: "OptDec".to_string(),
            dot_legal: true,
        }],
    };

    // P0-3A: Non-class reassignments (`cfg = fallbackWrap(cfg) || cfg`, `const r = wrap(cfg); cfg = r ? r : cfg`,
    // `cfg = __decorate([Dec], cfg)`) MUST NOT be stripped!
    // P1-2: `es2abc` executes `Inner` then `Outer`, which MUST store `[Outer, Inner]` and emit `@Outer\n@Inner`!
    // P2-3: `OptionalChain` decorator `ns?.OptDec` MUST parenthesize as `@(ns?.OptDec)`!
    // P0-3B: `ModuleStore` (and collision with local `Widget$cls`) MUST emit `class Widget$cls1` + `Widget = Widget$cls1;`!
    let nodes = vec![SNode::Stmts(vec![
        // Colliding local variable `Widget$cls` to verify collision-free `$cls1` minting:
        Leaf::Decl {
            name: "Widget$cls".to_string(),
            mutable: false,
            value: Some(num(99.0)),
        },
        // Non-class 4a shape:
        Leaf::Assign {
            target: "cfg".to_string(),
            value: Expr::Logical {
                op: LogicalOp::Or,
                left: bx(Expr::Call {
                    callee: bx(id("fallbackWrap")),
                    this: None,
                    args: vec![id("cfg")],
                    kind: CallKind::Dynamic,
                }),
                right: bx(id("cfg")),
            },
        },
        // Non-class 4b shape:
        Leaf::Raw(Stmt::Declare {
            name: "r_cfg".to_string(),
            mutable: false,
            value: Expr::Call {
                callee: bx(id("wrap2")),
                this: None,
                args: vec![id("cfg2")],
                kind: CallKind::Dynamic,
            },
            value_id: ValueId::new(1),
        }),
        Leaf::Assign {
            target: "cfg2".to_string(),
            value: Expr::Conditional {
                cond: bx(Expr::Temp {
                    value: ValueId::new(1),
                    name: "r_cfg".to_string(),
                }),
                then_expr: bx(Expr::Temp {
                    value: ValueId::new(1),
                    name: "r_cfg".to_string(),
                }),
                else_expr: bx(id("cfg2")),
            },
        },
        // Non-class 2-arg `__decorate`:
        Leaf::Assign {
            target: "cfg3".to_string(),
            value: Expr::Call {
                callee: bx(id("__decorate")),
                this: None,
                args: vec![
                    Expr::ArrayBuild {
                        elements: vec![ArrayElem::Item(id("FakeDec"))],
                    },
                    id("cfg3"),
                ],
                kind: CallKind::Dynamic,
            },
        },
        // ModuleStore class `Widget`:
        Leaf::Raw(Stmt::ModuleStore {
            index: 0,
            name: "Widget".to_string(),
            value: cls_expr,
        }),
        // Inline field decorators: `InnerField` applied first, `ns?.OptDec` applied second (outer):
        Leaf::Raw(Stmt::Expr(Expr::Call {
            callee: bx(id("InnerField")),
            this: None,
            args: vec![
                proto_expr.clone(),
                Expr::Lit(Lit::String("tag".to_string())),
                Expr::Lit(Lit::Undefined),
            ],
            kind: CallKind::Dynamic,
        })),
        Leaf::Raw(Stmt::Expr(Expr::Call {
            callee: bx(opt_dec.clone()),
            this: None,
            args: vec![
                proto_expr,
                Expr::Lit(Lit::String("tag".to_string())),
                Expr::Lit(Lit::Undefined),
            ],
            kind: CallKind::Dynamic,
        })),
        // Inline class decorators: `InnerCls` applied first, `OuterCls` applied second, `ns?.OptDec` applied third (outermost):
        Leaf::Raw(Stmt::ModuleStore {
            index: 0,
            name: "Widget".to_string(),
            value: Expr::Logical {
                op: LogicalOp::Or,
                left: bx(Expr::Call {
                    callee: bx(id("InnerCls")),
                    this: None,
                    args: vec![id("Widget")],
                    kind: CallKind::Dynamic,
                }),
                right: bx(id("Widget")),
            },
        }),
        Leaf::Raw(Stmt::ModuleStore {
            index: 0,
            name: "Widget".to_string(),
            value: Expr::Logical {
                op: LogicalOp::Or,
                left: bx(Expr::Call {
                    callee: bx(id("OuterCls")),
                    this: None,
                    args: vec![id("Widget")],
                    kind: CallKind::Dynamic,
                }),
                right: bx(id("Widget")),
            },
        }),
        Leaf::Raw(Stmt::ModuleStore {
            index: 0,
            name: "Widget".to_string(),
            value: Expr::Logical {
                op: LogicalOp::Or,
                left: bx(Expr::Call {
                    callee: bx(opt_dec.clone()),
                    this: None,
                    args: vec![id("Widget")],
                    kind: CallKind::Dynamic,
                }),
                right: bx(id("Widget")),
            },
        }),
    ])];

    let plan = extract_ts_decorators(&nodes, &[]);
    assert!(!plan.classes.contains_key("cfg"));
    assert!(!plan.classes.contains_key("cfg2"));
    assert!(!plan.classes.contains_key("cfg3"));
    assert_eq!(
        plan.classes["Widget"].class_decorators,
        vec![opt_dec.clone(), id("OuterCls"), id("InnerCls")],
        "inline es2abc class decorators must store top-to-bottom TS source order"
    );
    assert_eq!(
        plan.classes["Widget"].field_decorators[&DecoratedMemberKey {
            is_static: false,
            name: "tag".to_string(),
        }],
        vec![opt_dec, id("InnerField")],
        "inline es2abc field decorators must store top-to-bottom TS source order"
    );

    let mut stripped = nodes;
    plan.strip_consumed(&mut stripped);
    let ts_opts = EmitOptions {
        ts: true,
        ..EmitOptions::default()
    };
    let mut em = emitter(&m, &ts_opts);
    em.active_ts_decorators = plan.classes;
    let mut out = String::new();
    em.emit_nodes(&stripped, 0, &mut out);

    assert!(
        out.contains("cfg = fallbackWrap(cfg) || cfg;\n")
            && out.contains("cfg2 = r_cfg ? r_cfg : cfg2;\n")
            && out.contains("cfg3 = __decorate([FakeDec], cfg3);\n"),
        "non-class assignments must never be consumed as decorators:\n{out}"
    );
    assert!(
        out.contains(
            "@(ns?.OptDec)\n@OuterCls\n@InnerCls\nclass Widget$cls1 {\n  @(ns?.OptDec)\n  @InnerField\n  tag;\n"
        ) && out.contains("}\nWidget = Widget$cls1;\n"),
        "expected parenthesized `@(ns?.OptDec)`, `@OuterCls\\n@InnerCls`, and collision-free `Widget = Widget$cls1;`:\n{out}"
    );
}

#[test]
fn wave4c_p0_4_p2_4_derived_ctor_non_arrow_this_capture_and_array_lit_method_ref() {
    let mut m = mk_module();
    let sym_ready = m.sym.intern("ready");
    let sym_fn = m.sym.intern("fnProp");
    let sym_arr = m.sym.intern("arrProp");
    let base_cls = add_ret_fn(&mut m, "Base");
    m.classes[0].methods.push(base_cls);

    // Non-arrow named nested function `function keepThis()` reading lexical `_this` (level 0, slot 0 of ctor):
    let named_fn = add_fn(&mut m, "keepThis");
    {
        let _this_p = add_param(&mut m, named_fn);
        let b = entry_of(&m, named_fn);
        let lex_this = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let v = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: lex_this,
                name: sym_ready,
            },
        );
        push_inst(&mut m, b, Op::Return { value: Some(v) });
    }

    // MethodRef function inside `ArrayLit` reading lexical `_this` (P2-4):
    let arr_method_fn = add_fn(&mut m, "arrReader");
    {
        let _this_p = add_param(&mut m, arr_method_fn);
        let b = entry_of(&m, arr_method_fn);
        let lex_this = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        push_inst(
            &mut m,
            b,
            Op::Return {
                value: Some(lex_this),
            },
        );
    }

    // Derived constructor with `super(p1)` + `this.ready = 1` + `this.fnProp = function keepThis() { return _this.ready; }`:
    let derived_ctor = add_fn(&mut m, "Derived");
    m.func_mut(derived_ctor).unwrap().kind = FunctionKind::Constructor;
    {
        let raw_this = add_param(&mut m, derived_ctor);
        let arg_x = add_param(&mut m, derived_ctor);
        let b = entry_of(&m, derived_ctor);
        let _env = emit_val(
            &mut m,
            b,
            Op::NewLexEnv {
                parent: erek_ir::EnvBase::Current,
                num_vars: 1,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        push_inst(
            &mut m,
            b,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                value: raw_this,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let sup_res = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: raw_this,
                this: None,
                args: vec![arg_x],
                kind: CallKind::Super,
            },
        );
        push_inst(
            &mut m,
            b,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                value: sup_res,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let c1 = m.consts.push(Const::number(1.0));
        let v1 = emit_val(&mut m, b, Op::LoadConst(c1));
        let lt1 = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        push_inst(
            &mut m,
            b,
            Op::StoreProp {
                object: lt1,
                name: sym_ready,
                value: v1,
            },
        );
        let df = emit_val(
            &mut m,
            b,
            Op::DefineFunc {
                env: erek_ir::EnvBase::Current,
                body: named_fn,
                captures: vec![],
                length: 0,
            },
        );
        let cl = emit_val(&mut m, b, Op::AllocClosure { func: df });
        let lt2 = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        push_inst(
            &mut m,
            b,
            Op::StoreProp {
                object: lt2,
                name: sym_fn,
                value: cl,
            },
        );
        push_inst(
            &mut m,
            b,
            Op::Return {
                value: Some(sup_res),
            },
        );
    }

    // Separate top-level function whose ONLY reference to `arr_method_fn` is inside an `AllocArray` literal buffer (`Expr::ArrayLit`):
    let host_arr_fn = add_fn(&mut m, "hostArrayMethodRef");
    {
        let host_this = add_param(&mut m, host_arr_fn);
        let b = entry_of(&m, host_arr_fn);
        let _env = emit_val(
            &mut m,
            b,
            Op::NewLexEnv {
                parent: erek_ir::EnvBase::Current,
                num_vars: 1,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        push_inst(
            &mut m,
            b,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                value: host_this,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let cm = m.consts.intern(Const::method_ref(arr_method_fn));
        let arr_shape = m.consts.push_array(vec![cm]);
        let arr_v = emit_val(
            &mut m,
            b,
            Op::AllocArray {
                shape: Some(arr_shape),
            },
        );
        push_inst(
            &mut m,
            b,
            Op::StoreProp {
                object: host_this,
                name: sym_arr,
                value: arr_v,
            },
        );
        push_inst(&mut m, b, Op::Return { value: None });
    }
    m.classes[0].methods.push(host_arr_fn);

    let f_main = add_fn(&mut m, "func_main_0");
    {
        let _this = add_param(&mut m, f_main);
        let b = entry_of(&m, f_main);
        let s_base = m.sym.intern("Base");
        let base_ref = emit_val(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: s_base,
                default: None,
            },
        );
        let empty_members = m.consts.push_array(vec![]);
        let cls_v = emit_val(
            &mut m,
            b,
            Op::DefineClass(Box::new(erek_ir::DefineClassData {
                ctor: derived_ctor,
                heritage: Some(base_ref),
                members: empty_members,
                member_attrs: vec![],
                count: 0,
            })),
        );
        let s_der = m.sym.intern("Derived");
        push_inst(
            &mut m,
            b,
            Op::StoreGlobalRecord {
                name: s_der,
                value: cls_v,
                is_const: false,
            },
        );
        push_inst(&mut m, b, Op::Return { value: None });
    }
    m.classes[0].methods.push(f_main);

    let out = decompile_module(&m, &EmitOptions::default());
    // P0-4: Derived ctor must NOT read `this` before `super(p3)`, MUST assign `v0_0 = this;` right after `super(p3);`,
    // rewrite own post-super stores to `this.ready = 1.0`, and keep `v0_0` initialized for `function keepThis()`!
    assert!(
        !out.text.contains("= this;\n      super("),
        "derived constructor must never read `this` before `super(...)`:\n{}",
        out.text
    );
    assert!(
        out.text.contains(
            "      let v0_0;\n      super(p3);\n      v0_0 = this;\n      this.ready = 1.0;\n"
        ) || out.text.contains(
            "      let v0_0;\n      super(p1);\n      v0_0 = this;\n      this.ready = 1.0;\n"
        ),
        "derived constructor must emit `let v0_0; super(...); v0_0 = this;` when non-arrow closure still reads `v0_0`:\n{}",
        out.text
    );
    assert!(
        out.text.contains("return v0_0.ready;"),
        "nested non-arrow `function keepThis()` must still read initialized `v0_0`:\n{}",
        out.text
    );
    // P2-4: `hostArrayMethodRef` has a `Lit::MethodRef(arr_method_fn)` inside `Expr::ArrayLit` reading `v0_0`;
    // `v0_0 = this;` MUST NOT be deleted as dead!
    assert!(
        out.text.contains("function hostArrayMethodRef(") && out.text.contains("let v0_0 = this;"),
        "`ArrayLit` `MethodRef` reader must keep `let v0_0 = this;` alive:\n{}",
        out.text
    );
}

#[test]
fn wave4c_p0_5_free_global_receiver_not_reordered_across_side_effects() {
    let m = mk_module();
    let tmp = |v: u32, s: &str| Expr::Temp {
        value: ValueId::new(v),
        name: s.to_string(),
    };
    let mut nodes = vec![SNode::Stmts(vec![
        // 1. Free/global `obj` with intervening `rebindObj()` MUST NOT fold `fn0.call(obj, a0)` into `obj.run(rebindObj())`:
        Leaf::Raw(Stmt::Declare {
            name: "fn0".to_string(),
            mutable: false,
            value: Expr::PropName {
                object: bx(id("obj")),
                name: "run".to_string(),
                dot_legal: true,
            },
            value_id: ValueId::new(1),
        }),
        Leaf::Raw(Stmt::Declare {
            name: "a0".to_string(),
            mutable: false,
            value: Expr::Call {
                callee: bx(id("rebindObj")),
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
            value_id: ValueId::new(2),
        }),
        Leaf::Raw(Stmt::Expr(Expr::Call {
            callee: bx(tmp(1, "fn0")),
            this: Some(bx(id("obj"))),
            args: vec![tmp(2, "a0")],
            kind: CallKind::Dynamic,
        })),
        // 2. Free/global `obj` in `const t = rebindObj(); obj.prop = t;` MUST NOT inline `t` across `obj`:
        Leaf::Raw(Stmt::Declare {
            name: "t_rhs".to_string(),
            mutable: false,
            value: Expr::Call {
                callee: bx(id("rebindObj")),
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
            value_id: ValueId::new(3),
        }),
        Leaf::Raw(Stmt::StoreProp {
            object: id("obj"),
            name: "prop".to_string(),
            dot_legal: true,
            value: tmp(3, "t_rhs"),
            own: false,
        }),
        // 3. Free/global `obj` with ZERO intervening statements (`const fn1 = obj.ok; fn1.call(obj, rebindObj())`)
        //    DOES fold to `obj.ok(rebindObj())` because `obj` and `obj.ok` still evaluate before `rebindObj()`:
        Leaf::Raw(Stmt::Declare {
            name: "fn1".to_string(),
            mutable: false,
            value: Expr::PropName {
                object: bx(id("obj")),
                name: "ok".to_string(),
                dot_legal: true,
            },
            value_id: ValueId::new(4),
        }),
        Leaf::Raw(Stmt::Expr(Expr::Call {
            callee: bx(tmp(4, "fn1")),
            this: Some(bx(id("obj"))),
            args: vec![Expr::Call {
                callee: bx(id("rebindObj")),
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            }],
            kind: CallKind::Dynamic,
        })),
        // 4. Unmutated formal parameter `p_local` WITH intervening `rebindObj()` DOES fold to `p_local.run(rebindObj())`:
        Leaf::Raw(Stmt::Declare {
            name: "fn2".to_string(),
            mutable: false,
            value: Expr::PropName {
                object: bx(id("p_local")),
                name: "run".to_string(),
                dot_legal: true,
            },
            value_id: ValueId::new(5),
        }),
        Leaf::Raw(Stmt::Declare {
            name: "a2".to_string(),
            mutable: false,
            value: Expr::Call {
                callee: bx(id("rebindObj")),
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
            value_id: ValueId::new(6),
        }),
        Leaf::Raw(Stmt::Return(Some(Expr::Call {
            callee: bx(tmp(5, "fn2")),
            this: Some(bx(id("p_local"))),
            args: vec![tmp(6, "a2")],
            kind: CallKind::Dynamic,
        }))),
    ])];

    let mut fstats = crate::folds::FoldStats::default();
    let params = vec!["this".to_string(), "p_local".to_string()];
    crate::folds::fold_with_params(&mut nodes, &params, &mut fstats);
    let opts = EmitOptions::default();
    let mut em = emitter(&m, &opts);
    let mut out = String::new();
    em.emit_nodes(&nodes, 0, &mut out);

    assert!(
        out.contains("const fn0 = obj.run;\nfn0.call(obj, rebindObj());\n")
            || out.contains("const fn0 = obj.run;\nconst a0 = rebindObj();\nfn0.call(obj, a0);\n"),
        "free/global `obj` must not fold across intervening `rebindObj()`:\n{out}"
    );
    assert!(
        out.contains("const t_rhs = rebindObj();\nobj.prop = t_rhs;\n"),
        "free/global `obj.prop = t` must not reorder `obj` evaluation before `rebindObj()`:\n{out}"
    );
    assert!(
        out.contains("obj.ok(rebindObj());\n"),
        "adjacent `const fn1 = obj.ok; fn1.call(obj, ...)` must fold:\n{out}"
    );
    assert!(
        out.contains("return p_local.run(rebindObj());\n"),
        "unmutated formal parameter `p_local` must fold across intervening arg temps:\n{out}"
    );
}

#[test]
fn wave4c_p1_1_ts_enum_lossless_initializers_and_boolean_rejection() {
    let mut m = mk_module();

    // 1. Valid numeric/bitwise/self-ref/Int64/UInt64/-0.0 enum helper:
    let flags_iife = add_fn(&mut m, "flags_iife");
    {
        let _this = add_param(&mut m, flags_iife);
        let p = add_param(&mut m, flags_iife);
        let b = entry_of(&m, flags_iife);

        let store_member = |m: &mut Module, b: BlockId, name: &str, val: ValueId| {
            let sym = m.sym.intern(name);
            push_inst(
                m,
                b,
                Op::StoreProp {
                    object: p,
                    name: sym,
                    value: val,
                },
            );
            let c_name = m.consts.intern(Const::String(sym));
            let v_name = emit_val(m, b, Op::LoadConst(c_name));
            push_inst(
                m,
                b,
                Op::StorePropDyn {
                    object: p,
                    key: val,
                    value: v_name,
                },
            );
        };

        // `I64 = 42` (`Const::Int64`), `U64 = 7` (`Const::UInt64`), `NegZero = -0.0`
        let c_i64 = m.consts.push(Const::Int64(42));
        let v_i64 = emit_val(&mut m, b, Op::LoadConst(c_i64));
        store_member(&mut m, b, "I64", v_i64);

        let c_u64 = m.consts.push(Const::UInt64(7));
        let v_u64 = emit_val(&mut m, b, Op::LoadConst(c_u64));
        store_member(&mut m, b, "U64", v_u64);

        let c_nz = m.consts.push(Const::number(-0.0));
        let v_nz = emit_val(&mut m, b, Op::LoadConst(c_nz));
        store_member(&mut m, b, "NegZero", v_nz);

        // `Inv = ~1`, `Shifted = 1 << 2`, `Combined = I64 | Shifted`
        let c1 = m.consts.push(Const::number(1.0));
        let v1 = emit_val(&mut m, b, Op::LoadConst(c1));
        let v_inv = emit_val(
            &mut m,
            b,
            Op::UnaryOp {
                op: UnOp::BitNot,
                operand: v1,
            },
        );
        store_member(&mut m, b, "Inv", v_inv);

        let c2 = m.consts.push(Const::number(2.0));
        let v2 = emit_val(&mut m, b, Op::LoadConst(c2));
        let v_shl = emit_val(
            &mut m,
            b,
            Op::BinaryOp {
                op: BinOp::Shl,
                lhs: v1,
                rhs: v2,
            },
        );
        store_member(&mut m, b, "Shifted", v_shl);

        let s_i64 = m.sym.intern("I64");
        let s_sh = m.sym.intern("Shifted");
        let r_i64 = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: p,
                name: s_i64,
            },
        );
        let r_sh = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: p,
                name: s_sh,
            },
        );
        let v_or = emit_val(
            &mut m,
            b,
            Op::BinaryOp {
                op: BinOp::BitOr,
                lhs: r_i64,
                rhs: r_sh,
            },
        );
        store_member(&mut m, b, "Combined", v_or);
        push_inst(&mut m, b, Op::Return { value: None });
    }

    // 2. Boolean-valued namespace IIFE `(function(Ns) { Ns.flag = true; })(Ns || (Ns = {}))`
    //    MUST NOT fold into `enum Ns { flag = undefined }`!
    let bool_iife = add_fn(&mut m, "ns_bool_iife");
    {
        let _this = add_param(&mut m, bool_iife);
        let p = add_param(&mut m, bool_iife);
        let b = entry_of(&m, bool_iife);
        let c_true = m.consts.push(Const::Bool(true));
        let v_true = emit_val(&mut m, b, Op::LoadConst(c_true));
        let s_flag = m.sym.intern("flag");
        push_inst(
            &mut m,
            b,
            Op::StoreProp {
                object: p,
                name: s_flag,
                value: v_true,
            },
        );
        push_inst(&mut m, b, Op::Return { value: None });
    }

    let f_main = add_fn(&mut m, "func_main_0");
    {
        let _this = add_param(&mut m, f_main);
        let b0 = entry_of(&m, f_main);
        let b1_have = add_block(&mut m, f_main);
        let b1_init = add_block(&mut m, f_main);
        let b1_merge = add_block(&mut m, f_main);
        let b2_have = add_block(&mut m, f_main);
        let b2_init = add_block(&mut m, f_main);
        let b2_merge = add_block(&mut m, f_main);
        add_edge(&mut m, b0, b1_have);
        add_edge(&mut m, b0, b1_init);
        add_edge(&mut m, b1_have, b1_merge);
        add_edge(&mut m, b1_init, b1_merge);
        add_edge(&mut m, b1_merge, b2_have);
        add_edge(&mut m, b1_merge, b2_init);
        add_edge(&mut m, b2_have, b2_merge);
        add_edge(&mut m, b2_init, b2_merge);

        let s_flags = m.sym.intern("Flags");
        let s_ns = m.sym.intern("Ns");
        m.exports.push(ExportDecl::Local {
            local_name: s_flags,
            export_name: s_flags,
        });
        m.exports.push(ExportDecl::Local {
            local_name: s_ns,
            export_name: s_ns,
        });
        let empty_shape = m.consts.push_array(vec![]);

        // `(function(Flags) { ... })(Flags || (Flags = {}));`
        let df1 = emit_val(
            &mut m,
            b0,
            Op::DefineFunc {
                env: erek_ir::EnvBase::Current,
                body: flags_iife,
                captures: vec![],
                length: 1,
            },
        );
        let cl1 = emit_val(&mut m, b0, Op::AllocClosure { func: df1 });
        let cur1 = emit_val(
            &mut m,
            b0,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::Local,
            },
        );
        push_inst(
            &mut m,
            b0,
            Op::CondBranch {
                cond: cur1,
                true_dest: b1_have,
                false_dest: b1_init,
            },
        );
        push_inst(&mut m, b1_have, Op::Branch { dest: b1_merge });
        let obj1 = emit_val(&mut m, b1_init, Op::AllocObject { shape: empty_shape });
        push_inst(
            &mut m,
            b1_init,
            Op::StoreModuleVar {
                index: 0,
                value: obj1,
            },
        );
        push_inst(&mut m, b1_init, Op::Branch { dest: b1_merge });
        let phi1 = emit_val(
            &mut m,
            b1_merge,
            Op::Phi {
                entries: vec![
                    (
                        Edge {
                            from: b1_have,
                            kind: EdgeKind::Normal,
                        },
                        cur1,
                    ),
                    (
                        Edge {
                            from: b1_init,
                            kind: EdgeKind::Normal,
                        },
                        obj1,
                    ),
                ],
            },
        );
        let _ = emit_val(
            &mut m,
            b1_merge,
            Op::Call {
                callee: cl1,
                this: None,
                args: vec![phi1],
                kind: CallKind::Dynamic,
            },
        );

        // `(function(Ns) { Ns.flag = true; })(Ns || (Ns = {}));` (boolean property -> rejected!)
        let df2 = emit_val(
            &mut m,
            b1_merge,
            Op::DefineFunc {
                env: erek_ir::EnvBase::Current,
                body: bool_iife,
                captures: vec![],
                length: 1,
            },
        );
        let cl2 = emit_val(&mut m, b1_merge, Op::AllocClosure { func: df2 });
        let cur2 = emit_val(
            &mut m,
            b1_merge,
            Op::LoadModuleVar {
                index: 1,
                kind: ModuleVarKind::Local,
            },
        );
        push_inst(
            &mut m,
            b1_merge,
            Op::CondBranch {
                cond: cur2,
                true_dest: b2_have,
                false_dest: b2_init,
            },
        );
        push_inst(&mut m, b2_have, Op::Branch { dest: b2_merge });
        let obj2 = emit_val(&mut m, b2_init, Op::AllocObject { shape: empty_shape });
        push_inst(
            &mut m,
            b2_init,
            Op::StoreModuleVar {
                index: 1,
                value: obj2,
            },
        );
        push_inst(&mut m, b2_init, Op::Branch { dest: b2_merge });
        let phi2 = emit_val(
            &mut m,
            b2_merge,
            Op::Phi {
                entries: vec![
                    (
                        Edge {
                            from: b2_have,
                            kind: EdgeKind::Normal,
                        },
                        cur2,
                    ),
                    (
                        Edge {
                            from: b2_init,
                            kind: EdgeKind::Normal,
                        },
                        obj2,
                    ),
                ],
            },
        );
        let _ = emit_val(
            &mut m,
            b2_merge,
            Op::Call {
                callee: cl2,
                this: None,
                args: vec![phi2],
                kind: CallKind::Dynamic,
            },
        );
        push_inst(&mut m, b2_merge, Op::Return { value: None });
    }
    m.classes[0].methods.push(f_main);

    let ts = decompile_module(
        &m,
        &EmitOptions {
            ts: true,
            ..EmitOptions::default()
        },
    );
    assert!(
        ts.text.contains(
            "enum Flags {\n  I64 = 42,\n  U64 = 7,\n  NegZero = -0.0,\n  Inv = ~1,\n  Shifted = 1 << 2,\n  Combined = I64 | Shifted,\n}\n"
        ) && !ts.text.contains("let Flags;"),
        "TS enum must hoist to module scope and losslessly render Int64, UInt64, -0.0, unary ~, and binary bitwise/self-ref expressions:\n{}",
        ts.text
    );
    assert!(
        !ts.text.contains("= undefined") && !ts.text.contains("enum Ns"),
        "boolean namespace IIFE must be rejected rather than emitting `undefined` or invalid TS enum:\n{}",
        ts.text
    );
}

#[test]
fn ts_enum_module_hoist_split_sibling_reader_and_conditional_global_outer_lex_guards() {
    let mut m = mk_module();
    let s_color = m.sym.intern("Color");
    let s_cond_enum = m.sym.intern("CondEnum");
    m.exports.push(ExportDecl::Local {
        local_name: s_color,
        export_name: s_color,
    });
    m.exports.push(ExportDecl::Local {
        local_name: s_cond_enum,
        export_name: s_cond_enum,
    });
    let cls_desc = m.classes[0].descriptor;
    let _ = m.add_module_record(erek_ir::ModuleRecord {
        name: cls_desc,
        owner_class: Some(ClassId::new(0)),
        entry_func: None,
        kind: erek_ir::ModuleRecordKind::Esm(erek_ir::EsModule {
            module_requests: vec![],
            imports: vec![],
            exports: m.exports.clone(),
        }),
    });

    let mk_numeric_enum_iife = |m: &mut Module, fn_name: &str, member: &str, num_val: f64| {
        let fid = add_fn(m, fn_name);
        let _this = add_param(m, fid);
        let p = add_param(m, fid);
        let b = entry_of(m, fid);
        let c_num = m.consts.push(Const::number(num_val));
        let v_num = emit_val(m, b, Op::LoadConst(c_num));
        let s_mem = m.sym.intern(member);
        push_inst(
            m,
            b,
            Op::StoreProp {
                object: p,
                name: s_mem,
                value: v_num,
            },
        );
        let c_mem = m.consts.intern(Const::String(s_mem));
        let v_mem = emit_val(m, b, Op::LoadConst(c_mem));
        push_inst(
            m,
            b,
            Op::StorePropDyn {
                object: p,
                key: v_num,
                value: v_mem,
            },
        );
        push_inst(m, b, Op::Return { value: None });
        fid
    };

    let color_iife = mk_numeric_enum_iife(&mut m, "color_iife", "Red", 0.0);
    let cond_iife = mk_numeric_enum_iife(&mut m, "cond_iife", "OnlyWhenFlag", 1.0);
    let global_iife = mk_numeric_enum_iife(&mut m, "global_iife", "GlobA", 2.0);
    let outer_lex_iife = mk_numeric_enum_iife(&mut m, "outer_lex_iife", "OuterA", 3.0);

    // Sibling top-level function reading `Color.Red`:
    let read_color = add_fn(&mut m, "readRed");
    {
        let _this = add_param(&mut m, read_color);
        let b = entry_of(&m, read_color);
        let col = emit_val(
            &mut m,
            b,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::Local,
            },
        );
        let s_red = m.sym.intern("Red");
        let red = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: col,
                name: s_red,
            },
        );
        push_inst(&mut m, b, Op::Return { value: Some(red) });
    }

    // Helper function attempting `GlobalStore` and outer-frame `LexStore` enum IIFEs:
    let helper_fn = add_fn(&mut m, "helperWithNonLocalStores");
    {
        let _this = add_param(&mut m, helper_fn);
        let b0 = entry_of(&m, helper_fn);
        let b_g_have = add_block(&mut m, helper_fn);
        let b_g_init = add_block(&mut m, helper_fn);
        let b_g_merge = add_block(&mut m, helper_fn);
        let b_l_have = add_block(&mut m, helper_fn);
        let b_l_init = add_block(&mut m, helper_fn);
        let b_l_merge = add_block(&mut m, helper_fn);
        add_edge(&mut m, b0, b_g_have);
        add_edge(&mut m, b0, b_g_init);
        add_edge(&mut m, b_g_have, b_g_merge);
        add_edge(&mut m, b_g_init, b_g_merge);
        add_edge(&mut m, b_g_merge, b_l_have);
        add_edge(&mut m, b_g_merge, b_l_init);
        add_edge(&mut m, b_l_have, b_l_merge);
        add_edge(&mut m, b_l_init, b_l_merge);

        let empty_shape = m.consts.push_array(vec![]);
        let s_glob = m.sym.intern("GlobEnum");

        // 1) `GlobalStore`-backed enum IIFE inside `helper_fn` -> MUST NOT become local `enum GlobEnum`!
        let df_g = emit_val(
            &mut m,
            b0,
            Op::DefineFunc {
                env: erek_ir::EnvBase::Current,
                body: global_iife,
                captures: vec![],
                length: 1,
            },
        );
        let cl_g = emit_val(&mut m, b0, Op::AllocClosure { func: df_g });
        let cur_g = emit_val(
            &mut m,
            b0,
            Op::TryGetGlobal {
                name: s_glob,
                default: None,
            },
        );
        push_inst(
            &mut m,
            b0,
            Op::CondBranch {
                cond: cur_g,
                true_dest: b_g_have,
                false_dest: b_g_init,
            },
        );
        push_inst(&mut m, b_g_have, Op::Branch { dest: b_g_merge });
        let obj_g = emit_val(&mut m, b_g_init, Op::AllocObject { shape: empty_shape });
        push_inst(
            &mut m,
            b_g_init,
            Op::StoreGlobal {
                name: s_glob,
                value: obj_g,
            },
        );
        push_inst(&mut m, b_g_init, Op::Branch { dest: b_g_merge });
        let phi_g = emit_val(
            &mut m,
            b_g_merge,
            Op::Phi {
                entries: vec![
                    (
                        Edge {
                            from: b_g_have,
                            kind: EdgeKind::Normal,
                        },
                        cur_g,
                    ),
                    (
                        Edge {
                            from: b_g_init,
                            kind: EdgeKind::Normal,
                        },
                        obj_g,
                    ),
                ],
            },
        );
        let _ = emit_val(
            &mut m,
            b_g_merge,
            Op::Call {
                callee: cl_g,
                this: None,
                args: vec![phi_g],
                kind: CallKind::Dynamic,
            },
        );

        // 2) Outer-frame `PutLexVar { level: 1, slot: 0 }` enum IIFE -> MUST NOT become local `enum`!
        let df_l = emit_val(
            &mut m,
            b_g_merge,
            Op::DefineFunc {
                env: erek_ir::EnvBase::Current,
                body: outer_lex_iife,
                captures: vec![],
                length: 1,
            },
        );
        let cl_l = emit_val(&mut m, b_g_merge, Op::AllocClosure { func: df_l });
        let cur_l = emit_val(
            &mut m,
            b_g_merge,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 1,
                slot: 0,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        push_inst(
            &mut m,
            b_g_merge,
            Op::CondBranch {
                cond: cur_l,
                true_dest: b_l_have,
                false_dest: b_l_init,
            },
        );
        push_inst(&mut m, b_l_have, Op::Branch { dest: b_l_merge });
        let obj_l = emit_val(&mut m, b_l_init, Op::AllocObject { shape: empty_shape });
        push_inst(
            &mut m,
            b_l_init,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Current,
                level: 1,
                slot: 0,
                value: obj_l,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        push_inst(&mut m, b_l_init, Op::Branch { dest: b_l_merge });
        let phi_l = emit_val(
            &mut m,
            b_l_merge,
            Op::Phi {
                entries: vec![
                    (
                        Edge {
                            from: b_l_have,
                            kind: EdgeKind::Normal,
                        },
                        cur_l,
                    ),
                    (
                        Edge {
                            from: b_l_init,
                            kind: EdgeKind::Normal,
                        },
                        obj_l,
                    ),
                ],
            },
        );
        let _ = emit_val(
            &mut m,
            b_l_merge,
            Op::Call {
                callee: cl_l,
                this: None,
                args: vec![phi_l],
                kind: CallKind::Dynamic,
            },
        );
        push_inst(&mut m, b_l_merge, Op::Return { value: None });
    }

    let f_main = add_fn(&mut m, "func_main_0");
    {
        let _this = add_param(&mut m, f_main);
        let flag_param = add_param(&mut m, f_main);
        let b0 = entry_of(&m, f_main);
        let b_c_have = add_block(&mut m, f_main);
        let b_c_init = add_block(&mut m, f_main);
        let b_c_merge = add_block(&mut m, f_main);
        let b_if_then = add_block(&mut m, f_main);
        let b_if_have = add_block(&mut m, f_main);
        let b_if_init = add_block(&mut m, f_main);
        let b_if_merge = add_block(&mut m, f_main);
        let b_end = add_block(&mut m, f_main);
        add_edge(&mut m, b0, b_c_have);
        add_edge(&mut m, b0, b_c_init);
        add_edge(&mut m, b_c_have, b_c_merge);
        add_edge(&mut m, b_c_init, b_c_merge);
        add_edge(&mut m, b_c_merge, b_if_then);
        add_edge(&mut m, b_c_merge, b_end);
        add_edge(&mut m, b_if_then, b_if_have);
        add_edge(&mut m, b_if_then, b_if_init);
        add_edge(&mut m, b_if_have, b_if_merge);
        add_edge(&mut m, b_if_init, b_if_merge);
        add_edge(&mut m, b_if_merge, b_end);

        let empty_shape = m.consts.push_array(vec![]);

        // Root `ModuleStore` enum `Color`: MUST hoist to module top-level!
        let df_col = emit_val(
            &mut m,
            b0,
            Op::DefineFunc {
                env: erek_ir::EnvBase::Current,
                body: color_iife,
                captures: vec![],
                length: 1,
            },
        );
        let cl_col = emit_val(&mut m, b0, Op::AllocClosure { func: df_col });
        let cur_col = emit_val(
            &mut m,
            b0,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::Local,
            },
        );
        push_inst(
            &mut m,
            b0,
            Op::CondBranch {
                cond: cur_col,
                true_dest: b_c_have,
                false_dest: b_c_init,
            },
        );
        push_inst(&mut m, b_c_have, Op::Branch { dest: b_c_merge });
        let obj_col = emit_val(&mut m, b_c_init, Op::AllocObject { shape: empty_shape });
        push_inst(
            &mut m,
            b_c_init,
            Op::StoreModuleVar {
                index: 0,
                value: obj_col,
            },
        );
        push_inst(&mut m, b_c_init, Op::Branch { dest: b_c_merge });
        let phi_col = emit_val(
            &mut m,
            b_c_merge,
            Op::Phi {
                entries: vec![
                    (
                        Edge {
                            from: b_c_have,
                            kind: EdgeKind::Normal,
                        },
                        cur_col,
                    ),
                    (
                        Edge {
                            from: b_c_init,
                            kind: EdgeKind::Normal,
                        },
                        obj_col,
                    ),
                ],
            },
        );
        let _ = emit_val(
            &mut m,
            b_c_merge,
            Op::Call {
                callee: cl_col,
                this: None,
                args: vec![phi_col],
                kind: CallKind::Dynamic,
            },
        );

        // Conditional `if (p1)` `ModuleStore` enum `CondEnum` -> MUST NOT hoist or recover as `enum CondEnum`!
        push_inst(
            &mut m,
            b_c_merge,
            Op::CondBranch {
                cond: flag_param,
                true_dest: b_if_then,
                false_dest: b_end,
            },
        );
        let df_cond = emit_val(
            &mut m,
            b_if_then,
            Op::DefineFunc {
                env: erek_ir::EnvBase::Current,
                body: cond_iife,
                captures: vec![],
                length: 1,
            },
        );
        let cl_cond = emit_val(&mut m, b_if_then, Op::AllocClosure { func: df_cond });
        let cur_cond = emit_val(
            &mut m,
            b_if_then,
            Op::LoadModuleVar {
                index: 1,
                kind: ModuleVarKind::Local,
            },
        );
        push_inst(
            &mut m,
            b_if_then,
            Op::CondBranch {
                cond: cur_cond,
                true_dest: b_if_have,
                false_dest: b_if_init,
            },
        );
        push_inst(&mut m, b_if_have, Op::Branch { dest: b_if_merge });
        let obj_cond = emit_val(&mut m, b_if_init, Op::AllocObject { shape: empty_shape });
        push_inst(
            &mut m,
            b_if_init,
            Op::StoreModuleVar {
                index: 1,
                value: obj_cond,
            },
        );
        push_inst(&mut m, b_if_init, Op::Branch { dest: b_if_merge });
        let phi_cond = emit_val(
            &mut m,
            b_if_merge,
            Op::Phi {
                entries: vec![
                    (
                        Edge {
                            from: b_if_have,
                            kind: EdgeKind::Normal,
                        },
                        cur_cond,
                    ),
                    (
                        Edge {
                            from: b_if_init,
                            kind: EdgeKind::Normal,
                        },
                        obj_cond,
                    ),
                ],
            },
        );
        let _ = emit_val(
            &mut m,
            b_if_merge,
            Op::Call {
                callee: cl_cond,
                this: None,
                args: vec![phi_cond],
                kind: CallKind::Dynamic,
            },
        );
        push_inst(&mut m, b_if_merge, Op::Branch { dest: b_end });
        push_inst(&mut m, b_end, Op::Return { value: None });
    }
    m.classes[0].methods.extend([read_color, helper_fn, f_main]);

    let ts_opts = EmitOptions {
        ts: true,
        ..EmitOptions::default()
    };
    let single = decompile_module(&m, &ts_opts);
    let split = crate::split::decompile_module_split(&m, &ts_opts);
    assert_eq!(split.files.len(), 1);

    for (label, text) in [("single", &single.text), ("split", &split.files[0].text)] {
        assert!(
            text.contains("\nenum Color {\n  Red = 0,\n}\n") || text.starts_with("enum Color {"),
            "[{label}] root ModuleStore enum Color must hoist to module scope:\n{text}"
        );
        assert!(
            !text.contains("let Color;") && !text.contains("  enum Color {"),
            "[{label}] Color must neither leave `let Color;` nor stay indented inside func_main_0:\n{text}"
        );
        assert!(
            text.contains("return Color.Red;"),
            "[{label}] sibling top-level function must read module-scope `Color.Red`:\n{text}"
        );
        assert!(
            text.contains("export { Color };"),
            "[{label}] module export `export {{ Color }};` must remain intact:\n{text}"
        );
        assert!(
            !text.contains("enum CondEnum") && text.contains("let CondEnum;"),
            "[{label}] conditional ModuleStore enum IIFE inside `if` must NOT hoist or shadow:\n{text}"
        );
        assert!(
            !text.contains("enum GlobEnum") && !text.contains("enum v1_0"),
            "[{label}] GlobalStore and outer-frame LexStore enum IIFEs must NOT recover as local enums:\n{text}"
        );
    }
}

#[test]
fn ts_enum_namespace_reverse_map_bare_or_arg_prior_binding_and_ts2452_guards() {
    let mut m = mk_module();

    // 1. `namespace NS { export const a = 1; export const b = 2; }` (NO reverse map -> NOT enum!)
    let ns_iife = add_fn(&mut m, "ns_iife");
    {
        let _this = add_param(&mut m, ns_iife);
        let p = add_param(&mut m, ns_iife);
        let b = entry_of(&m, ns_iife);
        for (k, n) in [("a", 1.0), ("b", 2.0)] {
            let c = m.consts.push(Const::number(n));
            let v = emit_val(&mut m, b, Op::LoadConst(c));
            let s = m.sym.intern(k);
            push_inst(
                &mut m,
                b,
                Op::StoreProp {
                    object: p,
                    name: s,
                    value: v,
                },
            );
        }
        push_inst(&mut m, b, Op::Return { value: None });
    }

    // 2. String enum `enum Dir { Up = "UP", Down = "DOWN" }` (no reverse map -> valid string enum!)
    let dir_iife = add_fn(&mut m, "dir_iife");
    {
        let _this = add_param(&mut m, dir_iife);
        let p = add_param(&mut m, dir_iife);
        let b = entry_of(&m, dir_iife);
        for (k, sv) in [("Up", "UP"), ("Down", "DOWN")] {
            let sym_v = m.sym.intern(sv);
            let cv = m.consts.intern(Const::String(sym_v));
            let vv = emit_val(&mut m, b, Op::LoadConst(cv));
            let sk = m.sym.intern(k);
            push_inst(
                &mut m,
                b,
                Op::StoreProp {
                    object: p,
                    name: sk,
                    value: vv,
                },
            );
        }
        push_inst(&mut m, b, Op::Return { value: None });
    }

    // 3. Mixed enum `enum Mixed { A = 0, B = "b" }` (numeric member has reverse map, string omits -> valid!)
    let mixed_iife = add_fn(&mut m, "mixed_iife");
    {
        let _this = add_param(&mut m, mixed_iife);
        let p = add_param(&mut m, mixed_iife);
        let b = entry_of(&m, mixed_iife);
        let c0 = m.consts.push(Const::number(0.0));
        let v0 = emit_val(&mut m, b, Op::LoadConst(c0));
        let sa = m.sym.intern("A");
        push_inst(
            &mut m,
            b,
            Op::StoreProp {
                object: p,
                name: sa,
                value: v0,
            },
        );
        let ca = m.consts.intern(Const::String(sa));
        let va = emit_val(&mut m, b, Op::LoadConst(ca));
        push_inst(
            &mut m,
            b,
            Op::StorePropDyn {
                object: p,
                key: v0,
                value: va,
            },
        );
        let sb_val = m.sym.intern("b");
        let cb_val = m.consts.intern(Const::String(sb_val));
        let vb_val = emit_val(&mut m, b, Op::LoadConst(cb_val));
        let sb_key = m.sym.intern("B");
        push_inst(
            &mut m,
            b,
            Op::StoreProp {
                object: p,
                name: sb_key,
                value: vb_val,
            },
        );
        push_inst(&mut m, b, Op::Return { value: None });
    }

    // 4. Invalid TS2452 numeric member name `"0"` (even with reverse map -> rejected!)
    let ts2452_iife = add_fn(&mut m, "ts2452_iife");
    {
        let _this = add_param(&mut m, ts2452_iife);
        let p = add_param(&mut m, ts2452_iife);
        let b = entry_of(&m, ts2452_iife);
        let s_zero = m.sym.intern("0");
        let c_zero_k = m.consts.intern(Const::String(s_zero));
        let v_zero_k = emit_val(&mut m, b, Op::LoadConst(c_zero_k));
        let c1 = m.consts.push(Const::number(1.0));
        let v1 = emit_val(&mut m, b, Op::LoadConst(c1));
        push_inst(
            &mut m,
            b,
            Op::StorePropDyn {
                object: p,
                key: v_zero_k,
                value: v1,
            },
        );
        push_inst(
            &mut m,
            b,
            Op::StorePropDyn {
                object: p,
                key: v1,
                value: v_zero_k,
            },
        );
        push_inst(&mut m, b, Op::Return { value: None });
    }

    // 5. Valid enum helper body used in `fn(E || {})` without `E = {}` AND on prior-written local `Prior`:
    let bare_or_iife = add_fn(&mut m, "bare_or_iife");
    let prior_iife = add_fn(&mut m, "prior_iife");
    for fid in [bare_or_iife, prior_iife] {
        let _this = add_param(&mut m, fid);
        let p = add_param(&mut m, fid);
        let b = entry_of(&m, fid);
        let sv = m.sym.intern("V");
        let cv = m.consts.intern(Const::String(sv));
        let vv = emit_val(&mut m, b, Op::LoadConst(cv));
        push_inst(
            &mut m,
            b,
            Op::StoreProp {
                object: p,
                name: sv,
                value: vv,
            },
        );
        push_inst(&mut m, b, Op::Return { value: None });
    }

    // Enclosing local function testing all 6 cases using `NewLexEnv` slots:
    let host_fn = add_fn(&mut m, "testLocalEnums");
    {
        let _this = add_param(&mut m, host_fn);
        let b0 = entry_of(&m, host_fn);
        let names = ["NS", "Dir", "Mixed", "NumKey", "BareOr", "Prior"];
        let name_cids: Vec<_> = names
            .iter()
            .map(|n| {
                let s = m.sym.intern(n);
                m.consts.intern(Const::String(s))
            })
            .collect();
        let names_arr = m.consts.push_array(name_cids);
        let env = emit_val(
            &mut m,
            b0,
            Op::NewLexEnvWithName {
                parent: erek_ir::EnvBase::Current,
                num_vars: 6,
                scope_names: names_arr,
            },
        );
        let empty_shape = m.consts.push_array(vec![]);
        let c_undef = m.consts.push(Const::Undefined);
        let v_undef = emit_val(&mut m, b0, Op::LoadConst(c_undef));
        for slot in 0..5u16 {
            push_inst(
                &mut m,
                b0,
                Op::PutLexVar {
                    env: erek_ir::EnvBase::Value(env),
                    level: 0,
                    slot,
                    value: v_undef,
                    kind: erek_ir::LexEnvKind::Plain,
                },
            );
        }
        // `Prior` (slot 5) has an earlier non-`undefined` initialization `let Prior = { x: 1 }`:
        let prior_init = emit_val(&mut m, b0, Op::AllocObject { shape: empty_shape });
        let s_x = m.sym.intern("x");
        let c9 = m.consts.push(Const::number(9.0));
        let v9 = emit_val(&mut m, b0, Op::LoadConst(c9));
        push_inst(
            &mut m,
            b0,
            Op::StoreProp {
                object: prior_init,
                name: s_x,
                value: v9,
            },
        );
        push_inst(
            &mut m,
            b0,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Value(env),
                level: 0,
                slot: 5,
                value: prior_init,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );

        let mut cur_b = b0;
        let emit_lex_enum_call = |m: &mut Module,
                                  from_b: BlockId,
                                  slot: u16,
                                  iife_fid: FuncId,
                                  assign_back: bool|
         -> BlockId {
            let b_have = add_block(m, host_fn);
            let b_init = add_block(m, host_fn);
            let b_merge = add_block(m, host_fn);
            add_edge(m, from_b, b_have);
            add_edge(m, from_b, b_init);
            add_edge(m, b_have, b_merge);
            add_edge(m, b_init, b_merge);
            let df = emit_val(
                m,
                from_b,
                Op::DefineFunc {
                    env: erek_ir::EnvBase::Value(env),
                    body: iife_fid,
                    captures: vec![],
                    length: 1,
                },
            );
            let cl = emit_val(m, from_b, Op::AllocClosure { func: df });
            let cur = emit_val(
                m,
                from_b,
                Op::GetLexVar {
                    env: erek_ir::EnvBase::Value(env),
                    level: 0,
                    slot,
                    kind: erek_ir::LexEnvKind::Plain,
                },
            );
            push_inst(
                m,
                from_b,
                Op::CondBranch {
                    cond: cur,
                    true_dest: b_have,
                    false_dest: b_init,
                },
            );
            push_inst(m, b_have, Op::Branch { dest: b_merge });
            let obj = emit_val(m, b_init, Op::AllocObject { shape: empty_shape });
            if assign_back {
                push_inst(
                    m,
                    b_init,
                    Op::PutLexVar {
                        env: erek_ir::EnvBase::Value(env),
                        level: 0,
                        slot,
                        value: obj,
                        kind: erek_ir::LexEnvKind::Plain,
                    },
                );
            }
            push_inst(m, b_init, Op::Branch { dest: b_merge });
            let phi = emit_val(
                m,
                b_merge,
                Op::Phi {
                    entries: vec![
                        (
                            Edge {
                                from: b_have,
                                kind: EdgeKind::Normal,
                            },
                            cur,
                        ),
                        (
                            Edge {
                                from: b_init,
                                kind: EdgeKind::Normal,
                            },
                            obj,
                        ),
                    ],
                },
            );
            let _ = emit_val(
                m,
                b_merge,
                Op::Call {
                    callee: cl,
                    this: None,
                    args: vec![phi],
                    kind: CallKind::Dynamic,
                },
            );
            b_merge
        };

        cur_b = emit_lex_enum_call(&mut m, cur_b, 0, ns_iife, true);
        cur_b = emit_lex_enum_call(&mut m, cur_b, 1, dir_iife, true);
        cur_b = emit_lex_enum_call(&mut m, cur_b, 2, mixed_iife, true);
        cur_b = emit_lex_enum_call(&mut m, cur_b, 3, ts2452_iife, true);
        cur_b = emit_lex_enum_call(&mut m, cur_b, 4, bare_or_iife, false);
        cur_b = emit_lex_enum_call(&mut m, cur_b, 5, prior_iife, true);
        push_inst(&mut m, cur_b, Op::PopLexEnv);
        push_inst(&mut m, cur_b, Op::Return { value: None });
    }
    m.classes[0].methods.push(host_fn);

    let ts = decompile_module(
        &m,
        &EmitOptions {
            ts: true,
            ..EmitOptions::default()
        },
    );
    assert!(
        ts.text
            .contains("    enum Dir {\n      Up = \"UP\",\n      Down = \"DOWN\",\n    }\n"),
        "string enum `Dir` without reverse mapping must recover as `enum Dir`:\n{}",
        ts.text
    );
    assert!(
        ts.text
            .contains("    enum Mixed {\n      A = 0,\n      B = \"b\",\n    }\n"),
        "mixed enum `Mixed` must recover as `enum Mixed`:\n{}",
        ts.text
    );
    assert!(
        !ts.text.contains("enum NS"),
        "`namespace NS` without reverse mapping on numeric properties must stay an IIFE:\n{}",
        ts.text
    );
    assert!(
        !ts.text.contains("enum NumKey"),
        "TS2452 numeric enum member key `\"0\"` must be rejected:\n{}",
        ts.text
    );
    assert!(
        !ts.text.contains("enum BareOr"),
        "`fn(BareOr || {{}})` without `BareOr = {{}}` must be rejected:\n{}",
        ts.text
    );
    assert!(
        !ts.text.contains("enum Prior"),
        "`Prior` with prior non-undefined initialization must not be overwritten as `enum Prior`:\n{}",
        ts.text
    );
}

#[test]
fn ts_decorator_two_arg_calls_builtin_helpers_contiguity_and_unknown_class_guards() {
    let mut m = mk_module();
    let mk_ctor = |m: &mut Module, cname: &str| {
        let ctor = add_fn(m, cname);
        m.func_mut(ctor).unwrap().kind = FunctionKind::Constructor;
        let _f = add_param(m, ctor);
        let _nt = add_param(m, ctor);
        let this = add_param(m, ctor);
        let b = entry_of(m, ctor);
        push_inst(m, b, Op::Return { value: Some(this) });
        ctor
    };
    let widget_ctor = mk_ctor(&mut m, "Widget");
    let foo_ctor = mk_ctor(&mut m, "Foo");
    let empty_members = m.consts.push_array(vec![]);

    let widget_cls = Expr::Class {
        ctor: widget_ctor,
        name: "Widget".to_string(),
        heritage: None,
        members: empty_members,
        member_attrs: vec![],
        sendable: false,
    };
    let foo_cls = Expr::Class {
        ctor: foo_ctor,
        name: "Foo".to_string(),
        heritage: None,
        members: empty_members,
        member_attrs: vec![],
        sendable: false,
    };
    let foo_proto = Expr::PropName {
        object: bx(id("Foo")),
        name: "prototype".to_string(),
        dot_legal: true,
    };
    let ext_proto = Expr::PropName {
        object: bx(id("External")),
        name: "prototype".to_string(),
        dot_legal: true,
    };

    let nodes = vec![SNode::Stmts(vec![
        // 1. `class Widget {}` followed by 2-arg `register(Widget, "x-widget");` (`P0-3`):
        Leaf::Decl {
            name: "Widget".to_string(),
            mutable: true,
            value: Some(widget_cls),
        },
        Leaf::Raw(Stmt::Expr(Expr::Call {
            callee: bx(id("register")),
            this: None,
            args: vec![id("Widget"), Expr::Lit(Lit::String("x-widget".to_string()))],
            kind: CallKind::Dynamic,
        })),
        // 2. `class Foo {}` followed by:
        //    - valid contiguous 3-arg field decorator `ValidField(Foo.prototype, "ok", void 0);`
        //    - 2-arg `track(Foo.prototype, "bar");` (`P0-3` -> MUST NOT match AND terminates contiguity!)
        //    - non-adjacent 3-arg `LateDec(Foo.prototype, "late", void 0);` (`P1-6` -> MUST NOT hoist across `track(...)`!)
        //    - non-adjacent class decorator `Foo = LateCls(Foo) || Foo;` (`P1-6` -> MUST NOT hoist!)
        Leaf::Decl {
            name: "Foo".to_string(),
            mutable: true,
            value: Some(foo_cls),
        },
        Leaf::Raw(Stmt::Expr(Expr::Call {
            callee: bx(id("ValidField")),
            this: None,
            args: vec![
                foo_proto.clone(),
                Expr::Lit(Lit::String("ok".to_string())),
                Expr::Lit(Lit::Undefined),
            ],
            kind: CallKind::Dynamic,
        })),
        // Builtin helper `_defineProperty(Foo, "x", void 0);` -> MUST NOT match as `@_defineProperty` AND terminates contiguity!
        Leaf::Raw(Stmt::Expr(Expr::Call {
            callee: bx(id("_defineProperty")),
            this: None,
            args: vec![
                id("Foo"),
                Expr::Lit(Lit::String("x".to_string())),
                Expr::Lit(Lit::Undefined),
            ],
            kind: CallKind::Dynamic,
        })),
        Leaf::Raw(Stmt::Expr(Expr::Call {
            callee: bx(id("track")),
            this: None,
            args: vec![foo_proto.clone(), Expr::Lit(Lit::String("bar".to_string()))],
            kind: CallKind::Dynamic,
        })),
        Leaf::Raw(Stmt::Expr(Expr::Call {
            callee: bx(id("sideEffect")),
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        })),
        Leaf::Raw(Stmt::Expr(Expr::Call {
            callee: bx(id("LateDec")),
            this: None,
            args: vec![
                foo_proto,
                Expr::Lit(Lit::String("late".to_string())),
                Expr::Lit(Lit::Undefined),
            ],
            kind: CallKind::Dynamic,
        })),
        Leaf::Assign {
            target: "Foo".to_string(),
            value: Expr::Logical {
                op: LogicalOp::Or,
                left: bx(Expr::Call {
                    callee: bx(id("LateCls")),
                    this: None,
                    args: vec![id("Foo")],
                    kind: CallKind::Dynamic,
                }),
                right: bx(id("Foo")),
            },
        },
        // 3. Unknown class target `External.prototype` (`known_classes` guard):
        Leaf::Raw(Stmt::Expr(Expr::Call {
            callee: bx(id("UnknownTargetDec")),
            this: None,
            args: vec![
                ext_proto,
                Expr::Lit(Lit::String("prop".to_string())),
                Expr::Lit(Lit::Undefined),
            ],
            kind: CallKind::Dynamic,
        })),
    ])];

    let mut plan = extract_ts_decorators(&nodes, &[]);
    assert!(
        !plan.classes.contains_key("Widget"),
        "2-arg `register(Widget, \"x-widget\")` must not match as a decorator"
    );
    assert!(
        !plan.classes.contains_key("External"),
        "unknown class `External.prototype` must not match as a decorator"
    );
    let foo_decs = plan.classes.get("Foo").expect("Foo has ValidField");
    assert!(foo_decs.class_decorators.is_empty());
    assert_eq!(foo_decs.field_decorators.len(), 1);
    assert!(foo_decs.field_decorators.contains_key(&DecoratedMemberKey {
        is_static: false,
        name: "ok".to_string(),
    }));

    plan.retain_claimed_in_module(&m, &nodes);
    let mut stripped = nodes;
    plan.strip_consumed(&mut stripped);
    let ts_opts = EmitOptions {
        ts: true,
        ..EmitOptions::default()
    };
    let mut em = emitter(&m, &ts_opts);
    em.active_ts_decorators = plan.classes;
    let mut out = String::new();
    em.emit_nodes(&stripped, 0, &mut out);

    assert!(
        out.contains("register(Widget, \"x-widget\");\n")
            && out.contains("_defineProperty(Foo, \"x\", undefined);\n")
            && out.contains("track(Foo.prototype, \"bar\");\n")
            && out.contains("sideEffect();\n")
            && out.contains("LateDec(Foo.prototype, \"late\", undefined);\n")
            && out.contains("Foo = LateCls(Foo) || Foo;\n")
            && out.contains("UnknownTargetDec(External.prototype, \"prop\", undefined);\n"),
        "2-arg calls, helper calls, non-adjacent calls, and unknown-class calls must stay verbatim:\n{out}"
    );
    assert!(
        out.contains("class Foo {\n  @ValidField\n  ok;\n"),
        "contiguous 3-arg `ValidField` must still recover cleanly on `Foo`:\n{out}"
    );
    assert!(
        !out.contains("@register")
            && !out.contains("@track")
            && !out.contains("@_defineProperty")
            && !out.contains("@LateDec")
            && !out.contains("@LateCls"),
        "rejected calls must never appear as `@Decorator` annotations:\n{out}"
    );
}

#[test]
fn ts_decorator_unclaimed_inherited_method_preserves_call_and_live_helper() {
    let mut m = mk_module();
    let ctor = add_fn(&mut m, "Child");
    m.func_mut(ctor).unwrap().kind = FunctionKind::Constructor;
    {
        let _f = add_param(&mut m, ctor);
        let _nt = add_param(&mut m, ctor);
        let this = add_param(&mut m, ctor);
        let b = entry_of(&m, ctor);
        push_inst(&mut m, b, Op::Return { value: Some(this) });
    }
    let own_m = add_fn(&mut m, "ownMethod");
    {
        let _f = add_param(&mut m, own_m);
        let _nt = add_param(&mut m, own_m);
        let _this = add_param(&mut m, own_m);
        let b = entry_of(&m, own_m);
        push_inst(&mut m, b, Op::Return { value: None });
    }
    let s_own = m.sym.intern("ownMethod");
    let ck_own = m.consts.intern(Const::String(s_own));
    let cm_own = m.consts.intern(Const::method_ref(own_m));
    let members = m.consts.push_array(vec![ck_own, cm_own]);
    let member_attrs = vec![MemberAttrs {
        kind: FunctionKind::Function,
        is_static: false,
    }];

    // Build an end-to-end function `setupChild` in `m` with:
    // - local `let __decorate = helper;`
    // - `class Child extends Base { ownMethod() {} }`
    // - `__decorate([OwnDec], Child.prototype, "ownMethod", null);` (CLAIMED!)
    // - `__decorate([InheritedDec], Child.prototype, "inheritedMethod", null);` (UNCLAIMED -> MUST NOT BE STRIPPED, and `__decorate` MUST STAY ALIVE!)
    let setup_fn = add_fn(&mut m, "setupChild");
    {
        let _this = add_param(&mut m, setup_fn);
        let helper_param = add_param(&mut m, setup_fn);
        let base_param = add_param(&mut m, setup_fn);
        let own_dec = add_param(&mut m, setup_fn);
        let inh_dec = add_param(&mut m, setup_fn);
        let b = entry_of(&m, setup_fn);

        let s_dec = m.sym.intern("__decorate");
        let s_child = m.sym.intern("Child");
        let c_dec = m.consts.intern(Const::String(s_dec));
        let c_child = m.consts.intern(Const::String(s_child));
        let scope_arr = m.consts.push_array(vec![c_dec, c_child]);
        let env = emit_val(
            &mut m,
            b,
            Op::NewLexEnvWithName {
                parent: erek_ir::EnvBase::Current,
                num_vars: 2,
                scope_names: scope_arr,
            },
        );
        push_inst(
            &mut m,
            b,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Value(env),
                level: 0,
                slot: 0,
                value: helper_param,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let cls_v = emit_val(
            &mut m,
            b,
            Op::DefineClass(Box::new(erek_ir::DefineClassData {
                ctor,
                heritage: Some(base_param),
                members,
                member_attrs,
                count: 1,
            })),
        );
        push_inst(
            &mut m,
            b,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Value(env),
                level: 0,
                slot: 1,
                value: cls_v,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );

        let emit_tslib_member_dec =
            |m: &mut Module, b: BlockId, dec_v: ValueId, method_name: &str| {
                let dec_fn = emit_val(
                    m,
                    b,
                    Op::GetLexVar {
                        env: erek_ir::EnvBase::Value(env),
                        level: 0,
                        slot: 0,
                        kind: erek_ir::LexEnvKind::Plain,
                    },
                );
                let arr_shape = m.consts.push_array(vec![]);
                let arr = emit_val(
                    m,
                    b,
                    Op::AllocArray {
                        shape: Some(arr_shape),
                    },
                );
                let c0 = m.consts.push(Const::number(0.0));
                let v0 = emit_val(m, b, Op::LoadConst(c0));
                push_inst(
                    m,
                    b,
                    Op::StoreOwnPropIdx {
                        object: arr,
                        index: v0,
                        value: dec_v,
                        kind: erek_ir::OwnStoreKind::OwnProp,
                    },
                );
                let cls_cur = emit_val(
                    m,
                    b,
                    Op::GetLexVar {
                        env: erek_ir::EnvBase::Value(env),
                        level: 0,
                        slot: 1,
                        kind: erek_ir::LexEnvKind::Plain,
                    },
                );
                let s_proto = m.sym.intern("prototype");
                let proto = emit_val(
                    m,
                    b,
                    Op::LoadProp {
                        object: cls_cur,
                        name: s_proto,
                    },
                );
                let s_m = m.sym.intern(method_name);
                let cm = m.consts.intern(Const::String(s_m));
                let vm = emit_val(m, b, Op::LoadConst(cm));
                let cnull = m.consts.push(Const::Null);
                let vnull = emit_val(m, b, Op::LoadConst(cnull));
                let _ = emit_val(
                    m,
                    b,
                    Op::Call {
                        callee: dec_fn,
                        this: None,
                        args: vec![arr, proto, vm, vnull],
                        kind: CallKind::Dynamic,
                    },
                );
            };

        emit_tslib_member_dec(&mut m, b, own_dec, "ownMethod");
        emit_tslib_member_dec(&mut m, b, inh_dec, "inheritedMethod");
        let ret_cls = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Value(env),
                level: 0,
                slot: 1,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        push_inst(&mut m, b, Op::PopLexEnv);
        push_inst(
            &mut m,
            b,
            Op::Return {
                value: Some(ret_cls),
            },
        );
    }
    m.classes[0].methods.push(setup_fn);

    let ts = decompile_module(
        &m,
        &EmitOptions {
            ts: true,
            ..EmitOptions::default()
        },
    );
    assert!(
        ts.text.contains("      @p3\n      ownMethod("),
        "own method decorator `@p3` on `ownMethod` must still be claimed and emitted:\n{}",
        ts.text
    );
    assert!(
        !ts.text.contains("\"ownMethod\", null)")
            && ts
                .text
                .contains("__decorate$2(v22, prototype$1, \"inheritedMethod\", null);"),
        "claimed `ownMethod` plumbing must be stripped while unclaimed `inheritedMethod` call is preserved verbatim:\n{}",
        ts.text
    );
    assert!(
        ts.text.contains("let __decorate = p1;"),
        "local `__decorate` helper binding must stay alive when still referenced by unclaimed `__decorate`:\n{}",
        ts.text
    );
}

#[test]
fn folds_tagged_template_mutation_rest_escaped_temp_and_loop_const_head_collision() {
    // 1. Tagged template method call: intervening `obj.tag = other;` MUST prevent moving `obj.tag`
    //    past the property mutation, whereas a pure substitution call `obj.tag`a${foo()}b`` folds cleanly.
    {
        let mut m = mk_module();
        let f_mut = add_fn(&mut m, "taggedMutatedProp");
        {
            let _this = add_param(&mut m, f_mut);
            let obj = add_param(&mut m, f_mut);
            let other = add_param(&mut m, f_mut);
            let b = entry_of(&m, f_mut);
            let s_tag = m.sym.intern("tag");
            let tag_fn = emit_val(
                &mut m,
                b,
                Op::LoadProp {
                    object: obj,
                    name: s_tag,
                },
            );
            let s_a = m.sym.intern("a");
            let ca = m.consts.intern(Const::String(s_a));
            let raw = m.consts.push_array(vec![ca]);
            let raw_ref = m.consts.push(Const::LiteralBufferRef(raw));
            let pair = m.consts.push_array(vec![raw_ref, raw_ref]);
            let lit = emit_val(&mut m, b, Op::LoadConst(pair));
            let tpl = emit_val(&mut m, b, Op::GetTemplateObject { literal: lit });
            // Intervening mutation `obj.tag = other;` BEFORE `tag_fn.call(obj, tpl)`:
            push_inst(
                &mut m,
                b,
                Op::StoreProp {
                    object: obj,
                    name: s_tag,
                    value: other,
                },
            );
            let res = emit_val(
                &mut m,
                b,
                Op::Call {
                    callee: tag_fn,
                    this: Some(obj),
                    args: vec![tpl],
                    kind: CallKind::Dynamic,
                },
            );
            push_inst(&mut m, b, Op::Return { value: Some(res) });
        }

        let f_clean = add_fn(&mut m, "taggedWithSubCall");
        {
            let _this = add_param(&mut m, f_clean);
            let obj = add_param(&mut m, f_clean);
            let foo = add_param(&mut m, f_clean);
            let b = entry_of(&m, f_clean);
            let s_tag = m.sym.intern("tag");
            let tag_fn = emit_val(
                &mut m,
                b,
                Op::LoadProp {
                    object: obj,
                    name: s_tag,
                },
            );
            let s_a = m.sym.intern("a");
            let s_b = m.sym.intern("b");
            let ca = m.consts.intern(Const::String(s_a));
            let cb = m.consts.intern(Const::String(s_b));
            let raw = m.consts.push_array(vec![ca, cb]);
            let raw_ref = m.consts.push(Const::LiteralBufferRef(raw));
            let pair = m.consts.push_array(vec![raw_ref, raw_ref]);
            let lit = emit_val(&mut m, b, Op::LoadConst(pair));
            let tpl = emit_val(&mut m, b, Op::GetTemplateObject { literal: lit });
            let sub = emit_val(
                &mut m,
                b,
                Op::Call {
                    callee: foo,
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            let res = emit_val(
                &mut m,
                b,
                Op::Call {
                    callee: tag_fn,
                    this: Some(obj),
                    args: vec![tpl, sub],
                    kind: CallKind::Dynamic,
                },
            );
            push_inst(&mut m, b, Op::Return { value: Some(res) });
        }
        m.classes[0].methods.extend([f_mut, f_clean]);

        let out = decompile_module(&m, &EmitOptions::default());
        assert!(
            !out.text.contains("return p1.tag`a`;"),
            "intervening `p1.tag = p2;` must NOT reorder `p1.tag` lookup into `p1.tag`a``:\n{}",
            out.text
        );
        assert!(
            out.text.contains("return p1.tag`a${p2()}b`;"),
            "side-effect-ordered `p1.tag`a${{p2()}}b`` must still fold cleanly:\n{}",
            out.text
        );
    }

    // 2. Rest destructuring: escaped temp declared inside `try` and read outside `try` MUST NOT
    //    fold into a block-scoped `const { a: v1, ...rest } = obj;` inside `try`!
    {
        let obj_t = Expr::Ident("src".to_string());
        let mut nodes = vec![
            SNode::Try {
                body: vec![SNode::Stmts(vec![
                    Leaf::Raw(Stmt::Declare {
                        name: "aVal".to_string(),
                        mutable: false,
                        value: Expr::PropName {
                            object: bx(obj_t.clone()),
                            name: "a".to_string(),
                            dot_legal: true,
                        },
                        value_id: ValueId::new(10),
                    }),
                    Leaf::Raw(Stmt::Declare {
                        name: "restObj".to_string(),
                        mutable: false,
                        value: Expr::RestObject {
                            obj: bx(obj_t),
                            excluded: vec![Expr::Lit(Lit::String("a".to_string()))],
                        },
                        value_id: ValueId::new(11),
                    }),
                ])],
                catches: vec![crate::structure::CatchClause {
                    binding: Some("err".to_string()),
                    type_classes: Vec::new(),
                    body: vec![],
                }],
                finally: None,
                note: None,
            },
            SNode::Stmts(vec![Leaf::Raw(Stmt::Return(Some(Expr::Temp {
                value: ValueId::new(11),
                name: "restObj".to_string(),
            })))]),
        ];
        let mut fstats = crate::folds::FoldStats::default();
        crate::folds::fold(&mut nodes, &mut fstats);
        assert_eq!(
            fstats.rest, 0,
            "escaped temp `restObj` read after `try` must not fold into block-scoped `const {{ ...restObj }}`"
        );
    }

    // 3. `for-of` with mutable body binding sharing the same debug name `"x"` as the iterator
    //    value declare: MUST disambiguate the `const` loop head binding to `x$1`!
    {
        let it_vid = ValueId::new(1);
        let next_vid = ValueId::new(2);
        let res_vid = ValueId::new(3);
        let done_vid = ValueId::new(4);
        let val_vid = ValueId::new(5);
        let pre = vec![
            Leaf::Raw(Stmt::Declare {
                name: "it".to_string(),
                mutable: false,
                value: Expr::Iter {
                    op: crate::expr::IterOp::GetIterator,
                    obj: bx(id("items")),
                    status: NodeStatus::Plumbing,
                },
                value_id: it_vid,
            }),
            Leaf::Raw(Stmt::Declare {
                name: "nextFn".to_string(),
                mutable: false,
                value: Expr::PropName {
                    object: bx(Expr::Temp {
                        value: it_vid,
                        name: "it".to_string(),
                    }),
                    name: "next".to_string(),
                    dot_legal: true,
                },
                value_id: next_vid,
            }),
        ];
        let wcond = Expr::Unary {
            op: UnOp::LogicalNot,
            operand: bx(Expr::Temp {
                value: done_vid,
                name: "done".to_string(),
            }),
        };
        let loop_body = vec![
            SNode::Stmts(vec![
                Leaf::Raw(Stmt::Declare {
                    name: "res".to_string(),
                    mutable: false,
                    value: Expr::Call {
                        callee: bx(Expr::Temp {
                            value: next_vid,
                            name: "nextFn".to_string(),
                        }),
                        this: Some(bx(Expr::Temp {
                            value: it_vid,
                            name: "it".to_string(),
                        })),
                        args: vec![],
                        kind: CallKind::Dynamic,
                    },
                    value_id: res_vid,
                }),
                Leaf::Raw(Stmt::Declare {
                    name: "done".to_string(),
                    mutable: false,
                    value: Expr::PropName {
                        object: bx(Expr::Temp {
                            value: res_vid,
                            name: "res".to_string(),
                        }),
                        name: "done".to_string(),
                        dot_legal: true,
                    },
                    value_id: done_vid,
                }),
            ]),
            SNode::Stmts(vec![
                Leaf::Raw(Stmt::Declare {
                    name: "x".to_string(),
                    mutable: false,
                    value: Expr::PropName {
                        object: bx(Expr::Temp {
                            value: res_vid,
                            name: "res".to_string(),
                        }),
                        name: "value".to_string(),
                        dot_legal: true,
                    },
                    value_id: val_vid,
                }),
                Leaf::Raw(Stmt::LexStore {
                    level: 0,
                    slot: 0,
                    name: "x".to_string(),
                    own: true,
                    value: Expr::Binary {
                        op: BinOp::Add,
                        left: bx(Expr::Temp {
                            value: val_vid,
                            name: "x".to_string(),
                        }),
                        right: bx(num(1.0)),
                    },
                }),
            ]),
        ];
        let mut seq = vec![
            SNode::Stmts(pre),
            SNode::While {
                label: None,
                cond: Some(wcond),
                body: loop_body,
            },
        ];
        let mut fstats = crate::folds::FoldStats::default();
        crate::folds::fold(&mut seq, &mut fstats);
        assert_eq!(fstats.for_of, 1);

        let m = mk_module();
        let opts = EmitOptions::default();
        let mut em = emitter(&m, &opts);
        let mut rendered = String::new();
        em.emit_nodes(&seq, 0, &mut rendered);
        assert!(
            rendered.contains("for (const x$1 of items) {\n  x = x$1 + 1.0;\n}\n"),
            "loop head `const` binding must disambiguate to `x$1` when body mutates `x`:\n{rendered}"
        );
    }
}

#[test]
fn ts_enum_symmetric_string_members_and_extension_call_entry_let_suppression() {
    #[derive(Debug)]
    struct DummyExt;
    impl DecompileExtension for DummyExt {}

    let mut m = mk_module();
    let s_opp = m.sym.intern("Opposite");
    m.exports.push(ExportDecl::Local {
        local_name: s_opp,
        export_name: s_opp,
    });
    let cls_desc = m.classes[0].descriptor;
    let _ = m.add_module_record(erek_ir::ModuleRecord {
        name: cls_desc,
        owner_class: Some(ClassId::new(0)),
        entry_func: None,
        kind: erek_ir::ModuleRecordKind::Esm(erek_ir::EsModule {
            module_requests: vec![],
            imports: vec![],
            exports: m.exports.clone(),
        }),
    });

    // `enum Opposite { Left = "Right", Right = "Left" }` — string-literal members
    // never emit reverse mappings, so `Right = "Left"` MUST NOT be consumed as a
    // reverse map for `Left = "Right"`!
    let opp_iife = add_fn(&mut m, "opposite_iife");
    {
        let _this = add_param(&mut m, opp_iife);
        let p = add_param(&mut m, opp_iife);
        let b = entry_of(&m, opp_iife);
        for (k, sv) in [("Left", "Right"), ("Right", "Left")] {
            let sym_v = m.sym.intern(sv);
            let cv = m.consts.intern(Const::String(sym_v));
            let vv = emit_val(&mut m, b, Op::LoadConst(cv));
            let sk = m.sym.intern(k);
            push_inst(
                &mut m,
                b,
                Op::StoreProp {
                    object: p,
                    name: sk,
                    value: vv,
                },
            );
        }
        push_inst(&mut m, b, Op::Return { value: None });
    }

    let f_main = add_fn(&mut m, "func_main_0");
    {
        let _this = add_param(&mut m, f_main);
        let b0 = entry_of(&m, f_main);
        let b_have = add_block(&mut m, f_main);
        let b_init = add_block(&mut m, f_main);
        let b_merge = add_block(&mut m, f_main);
        add_edge(&mut m, b0, b_have);
        add_edge(&mut m, b0, b_init);
        add_edge(&mut m, b_have, b_merge);
        add_edge(&mut m, b_init, b_merge);

        let df = emit_val(
            &mut m,
            b0,
            Op::DefineFunc {
                env: erek_ir::EnvBase::Current,
                body: opp_iife,
                captures: vec![],
                length: 1,
            },
        );
        let cl = emit_val(&mut m, b0, Op::AllocClosure { func: df });
        let cur = emit_val(
            &mut m,
            b0,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::Local,
            },
        );
        push_inst(
            &mut m,
            b0,
            Op::CondBranch {
                cond: cur,
                true_dest: b_have,
                false_dest: b_init,
            },
        );
        push_inst(&mut m, b_have, Op::Branch { dest: b_merge });
        let empty_shape = m.consts.push_array(vec![]);
        let obj = emit_val(&mut m, b_init, Op::AllocObject { shape: empty_shape });
        push_inst(
            &mut m,
            b_init,
            Op::StoreModuleVar {
                index: 0,
                value: obj,
            },
        );
        push_inst(&mut m, b_init, Op::Branch { dest: b_merge });
        let phi = emit_val(
            &mut m,
            b_merge,
            Op::Phi {
                entries: vec![
                    (
                        Edge {
                            from: b_have,
                            kind: EdgeKind::Normal,
                        },
                        cur,
                    ),
                    (
                        Edge {
                            from: b_init,
                            kind: EdgeKind::Normal,
                        },
                        obj,
                    ),
                ],
            },
        );
        let _ = emit_val(
            &mut m,
            b_merge,
            Op::Call {
                callee: cl,
                this: None,
                args: vec![phi],
                kind: CallKind::Dynamic,
            },
        );
        push_inst(&mut m, b_merge, Op::Return { value: None });
    }
    m.classes[0].methods.push(f_main);

    // Test `--call-entry` + `opts.extension = Some(...)` WITHOUT `--ts` (`opts.ts = false`)
    // across BOTH single-file and `--split-modules`:
    let ext_call_opts = EmitOptions {
        ts: false,
        call_entry: true,
        extension: Some(std::sync::Arc::new(DummyExt)),
        ..EmitOptions::default()
    };
    let single = decompile_module(&m, &ext_call_opts);
    let split = crate::split::decompile_module_split(&m, &ext_call_opts);
    assert_eq!(split.files.len(), 1);

    for (label, text) in [("single", &single.text), ("split", &split.files[0].text)] {
        assert!(
            text.contains("enum Opposite {\n  Left = \"Right\",\n  Right = \"Left\",\n}\n"),
            "[{label}] symmetric string enum must preserve both `Left = \"Right\"` and `Right = \"Left\"`:\n{text}"
        );
        assert!(
            !text.contains("let Opposite;"),
            "[{label}] `--call-entry` + `extension` without `--ts` must suppress `let Opposite;`:\n{text}"
        );
        assert!(
            text.contains("func_main_0.call(this);"),
            "[{label}] `--call-entry` must emit `func_main_0.call(this);`:\n{text}"
        );
    }
}

#[test]
fn ts_enum_module_hoist_rejects_early_side_effects_merged_enums_and_strict_null_guard() {
    let mk_num_iife = |m: &mut Module, fn_name: &str, member: &str, val: f64| {
        let fid = add_fn(m, fn_name);
        let _this = add_param(m, fid);
        let p = add_param(m, fid);
        let b = entry_of(m, fid);
        let c = m.consts.push(Const::number(val));
        let v = emit_val(m, b, Op::LoadConst(c));
        let s = m.sym.intern(member);
        push_inst(
            m,
            b,
            Op::StoreProp {
                object: p,
                name: s,
                value: v,
            },
        );
        let cs = m.consts.intern(Const::String(s));
        let vs = emit_val(m, b, Op::LoadConst(cs));
        push_inst(
            m,
            b,
            Op::StorePropDyn {
                object: p,
                key: v,
                value: vs,
            },
        );
        push_inst(m, b, Op::Return { value: None });
        fid
    };

    // 1. `earlyCall(); export enum E { A = 0 }` -> MUST NOT hoist `enum E` above `earlyCall()`!
    {
        let mut m = mk_module();
        let s_e = m.sym.intern("E");
        m.exports.push(ExportDecl::Local {
            local_name: s_e,
            export_name: s_e,
        });
        let e_iife = mk_num_iife(&mut m, "e_iife", "A", 0.0);
        let f_main = add_fn(&mut m, "func_main_0");
        {
            let _this = add_param(&mut m, f_main);
            let b0 = entry_of(&m, f_main);
            let b_have = add_block(&mut m, f_main);
            let b_init = add_block(&mut m, f_main);
            let b_merge = add_block(&mut m, f_main);
            add_edge(&mut m, b0, b_have);
            add_edge(&mut m, b0, b_init);
            add_edge(&mut m, b_have, b_merge);
            add_edge(&mut m, b_init, b_merge);

            let s_early = m.sym.intern("earlyCall");
            let early_fn = emit_val(
                &mut m,
                b0,
                Op::TryGetGlobal {
                    name: s_early,
                    default: None,
                },
            );
            let _ = emit_val(
                &mut m,
                b0,
                Op::Call {
                    callee: early_fn,
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );

            let df = emit_val(
                &mut m,
                b0,
                Op::DefineFunc {
                    env: erek_ir::EnvBase::Current,
                    body: e_iife,
                    captures: vec![],
                    length: 1,
                },
            );
            let cl = emit_val(&mut m, b0, Op::AllocClosure { func: df });
            let cur = emit_val(
                &mut m,
                b0,
                Op::LoadModuleVar {
                    index: 0,
                    kind: ModuleVarKind::Local,
                },
            );
            push_inst(
                &mut m,
                b0,
                Op::CondBranch {
                    cond: cur,
                    true_dest: b_have,
                    false_dest: b_init,
                },
            );
            push_inst(&mut m, b_have, Op::Branch { dest: b_merge });
            let empty_shape = m.consts.push_array(vec![]);
            let obj = emit_val(&mut m, b_init, Op::AllocObject { shape: empty_shape });
            push_inst(
                &mut m,
                b_init,
                Op::StoreModuleVar {
                    index: 0,
                    value: obj,
                },
            );
            push_inst(&mut m, b_init, Op::Branch { dest: b_merge });
            let phi = emit_val(
                &mut m,
                b_merge,
                Op::Phi {
                    entries: vec![
                        (
                            Edge {
                                from: b_have,
                                kind: EdgeKind::Normal,
                            },
                            cur,
                        ),
                        (
                            Edge {
                                from: b_init,
                                kind: EdgeKind::Normal,
                            },
                            obj,
                        ),
                    ],
                },
            );
            let _ = emit_val(
                &mut m,
                b_merge,
                Op::Call {
                    callee: cl,
                    this: None,
                    args: vec![phi],
                    kind: CallKind::Dynamic,
                },
            );
            push_inst(&mut m, b_merge, Op::Return { value: None });
        }
        m.classes[0].methods.push(f_main);

        let ts = decompile_module(
            &m,
            &EmitOptions {
                ts: true,
                ..EmitOptions::default()
            },
        );
        assert!(
            !ts.text.contains("enum E") && ts.text.contains("let E;"),
            "`ModuleStore` enum preceded by `earlyCall()` must not hoist above `earlyCall()`:\n{}",
            ts.text
        );
    }

    // 2. Merged `export enum E { A = 0 }; log(E); export enum E { B = 1 }` -> NEITHER block may hoist!
    //    Plus local `if (StrictNull === null) { StrictNull = {}; } iife(StrictNull);` -> rejected (`P2`).
    {
        let mut m = mk_module();
        let s_e = m.sym.intern("E");
        m.exports.push(ExportDecl::Local {
            local_name: s_e,
            export_name: s_e,
        });
        let e1_iife = mk_num_iife(&mut m, "e1_iife", "A", 0.0);
        let e2_iife = mk_num_iife(&mut m, "e2_iife", "B", 1.0);
        let sn_iife = mk_num_iife(&mut m, "sn_iife", "Z", 0.0);

        let f_local = add_fn(&mut m, "strictNullGuardFn");
        {
            let _this = add_param(&mut m, f_local);
            let b0 = entry_of(&m, f_local);
            let b_init = add_block(&mut m, f_local);
            let b_merge = add_block(&mut m, f_local);
            add_edge(&mut m, b0, b_init);
            add_edge(&mut m, b0, b_merge);
            add_edge(&mut m, b_init, b_merge);

            let s_sn = m.sym.intern("StrictNull");
            let c_sn = m.consts.intern(Const::String(s_sn));
            let scope_arr = m.consts.push_array(vec![c_sn]);
            let env = emit_val(
                &mut m,
                b0,
                Op::NewLexEnvWithName {
                    parent: erek_ir::EnvBase::Current,
                    num_vars: 1,
                    scope_names: scope_arr,
                },
            );
            let c_undef = m.consts.push(Const::Undefined);
            let v_undef = emit_val(&mut m, b0, Op::LoadConst(c_undef));
            push_inst(
                &mut m,
                b0,
                Op::PutLexVar {
                    env: erek_ir::EnvBase::Value(env),
                    level: 0,
                    slot: 0,
                    value: v_undef,
                    kind: erek_ir::LexEnvKind::Plain,
                },
            );
            let cur = emit_val(
                &mut m,
                b0,
                Op::GetLexVar {
                    env: erek_ir::EnvBase::Value(env),
                    level: 0,
                    slot: 0,
                    kind: erek_ir::LexEnvKind::Plain,
                },
            );
            let c_null = m.consts.push(Const::Null);
            let v_null = emit_val(&mut m, b0, Op::LoadConst(c_null));
            let cmp = emit_val(
                &mut m,
                b0,
                Op::Compare {
                    op: CmpOp::StrictEq,
                    lhs: cur,
                    rhs: v_null,
                },
            );
            push_inst(
                &mut m,
                b0,
                Op::CondBranch {
                    cond: cmp,
                    true_dest: b_init,
                    false_dest: b_merge,
                },
            );
            let empty_shape = m.consts.push_array(vec![]);
            let obj = emit_val(&mut m, b_init, Op::AllocObject { shape: empty_shape });
            push_inst(
                &mut m,
                b_init,
                Op::PutLexVar {
                    env: erek_ir::EnvBase::Value(env),
                    level: 0,
                    slot: 0,
                    value: obj,
                    kind: erek_ir::LexEnvKind::Plain,
                },
            );
            push_inst(&mut m, b_init, Op::Branch { dest: b_merge });

            let df = emit_val(
                &mut m,
                b_merge,
                Op::DefineFunc {
                    env: erek_ir::EnvBase::Value(env),
                    body: sn_iife,
                    captures: vec![],
                    length: 1,
                },
            );
            let cl = emit_val(&mut m, b_merge, Op::AllocClosure { func: df });
            let arg = emit_val(
                &mut m,
                b_merge,
                Op::GetLexVar {
                    env: erek_ir::EnvBase::Value(env),
                    level: 0,
                    slot: 0,
                    kind: erek_ir::LexEnvKind::Plain,
                },
            );
            let _ = emit_val(
                &mut m,
                b_merge,
                Op::Call {
                    callee: cl,
                    this: None,
                    args: vec![arg],
                    kind: CallKind::Dynamic,
                },
            );
            push_inst(&mut m, b_merge, Op::PopLexEnv);
            push_inst(&mut m, b_merge, Op::Return { value: None });
        }

        let f_main = add_fn(&mut m, "func_main_0");
        {
            let _this = add_param(&mut m, f_main);
            let b0 = entry_of(&m, f_main);
            let b1_have = add_block(&mut m, f_main);
            let b1_init = add_block(&mut m, f_main);
            let b1_merge = add_block(&mut m, f_main);
            let b2_have = add_block(&mut m, f_main);
            let b2_init = add_block(&mut m, f_main);
            let b2_merge = add_block(&mut m, f_main);
            add_edge(&mut m, b0, b1_have);
            add_edge(&mut m, b0, b1_init);
            add_edge(&mut m, b1_have, b1_merge);
            add_edge(&mut m, b1_init, b1_merge);
            add_edge(&mut m, b1_merge, b2_have);
            add_edge(&mut m, b1_merge, b2_init);
            add_edge(&mut m, b2_have, b2_merge);
            add_edge(&mut m, b2_init, b2_merge);
            let empty_shape = m.consts.push_array(vec![]);

            // Block 1: `E.A = 0`
            let df1 = emit_val(
                &mut m,
                b0,
                Op::DefineFunc {
                    env: erek_ir::EnvBase::Current,
                    body: e1_iife,
                    captures: vec![],
                    length: 1,
                },
            );
            let cl1 = emit_val(&mut m, b0, Op::AllocClosure { func: df1 });
            let cur1 = emit_val(
                &mut m,
                b0,
                Op::LoadModuleVar {
                    index: 0,
                    kind: ModuleVarKind::Local,
                },
            );
            push_inst(
                &mut m,
                b0,
                Op::CondBranch {
                    cond: cur1,
                    true_dest: b1_have,
                    false_dest: b1_init,
                },
            );
            push_inst(&mut m, b1_have, Op::Branch { dest: b1_merge });
            let obj1 = emit_val(&mut m, b1_init, Op::AllocObject { shape: empty_shape });
            push_inst(
                &mut m,
                b1_init,
                Op::StoreModuleVar {
                    index: 0,
                    value: obj1,
                },
            );
            push_inst(&mut m, b1_init, Op::Branch { dest: b1_merge });
            let phi1 = emit_val(
                &mut m,
                b1_merge,
                Op::Phi {
                    entries: vec![
                        (
                            Edge {
                                from: b1_have,
                                kind: EdgeKind::Normal,
                            },
                            cur1,
                        ),
                        (
                            Edge {
                                from: b1_init,
                                kind: EdgeKind::Normal,
                            },
                            obj1,
                        ),
                    ],
                },
            );
            let _ = emit_val(
                &mut m,
                b1_merge,
                Op::Call {
                    callee: cl1,
                    this: None,
                    args: vec![phi1],
                    kind: CallKind::Dynamic,
                },
            );

            // `log(E);`
            let s_log = m.sym.intern("log");
            let log_fn = emit_val(
                &mut m,
                b1_merge,
                Op::TryGetGlobal {
                    name: s_log,
                    default: None,
                },
            );
            let e_mid = emit_val(
                &mut m,
                b1_merge,
                Op::LoadModuleVar {
                    index: 0,
                    kind: ModuleVarKind::Local,
                },
            );
            let _ = emit_val(
                &mut m,
                b1_merge,
                Op::Call {
                    callee: log_fn,
                    this: None,
                    args: vec![e_mid],
                    kind: CallKind::Dynamic,
                },
            );

            // Block 2: `E.B = 1`
            let df2 = emit_val(
                &mut m,
                b1_merge,
                Op::DefineFunc {
                    env: erek_ir::EnvBase::Current,
                    body: e2_iife,
                    captures: vec![],
                    length: 1,
                },
            );
            let cl2 = emit_val(&mut m, b1_merge, Op::AllocClosure { func: df2 });
            let cur2 = emit_val(
                &mut m,
                b1_merge,
                Op::LoadModuleVar {
                    index: 0,
                    kind: ModuleVarKind::Local,
                },
            );
            push_inst(
                &mut m,
                b1_merge,
                Op::CondBranch {
                    cond: cur2,
                    true_dest: b2_have,
                    false_dest: b2_init,
                },
            );
            push_inst(&mut m, b2_have, Op::Branch { dest: b2_merge });
            let obj2 = emit_val(&mut m, b2_init, Op::AllocObject { shape: empty_shape });
            push_inst(
                &mut m,
                b2_init,
                Op::StoreModuleVar {
                    index: 0,
                    value: obj2,
                },
            );
            push_inst(&mut m, b2_init, Op::Branch { dest: b2_merge });
            let phi2 = emit_val(
                &mut m,
                b2_merge,
                Op::Phi {
                    entries: vec![
                        (
                            Edge {
                                from: b2_have,
                                kind: EdgeKind::Normal,
                            },
                            cur2,
                        ),
                        (
                            Edge {
                                from: b2_init,
                                kind: EdgeKind::Normal,
                            },
                            obj2,
                        ),
                    ],
                },
            );
            let _ = emit_val(
                &mut m,
                b2_merge,
                Op::Call {
                    callee: cl2,
                    this: None,
                    args: vec![phi2],
                    kind: CallKind::Dynamic,
                },
            );
            push_inst(&mut m, b2_merge, Op::Return { value: None });
        }
        m.classes[0].methods.extend([f_local, f_main]);

        let ts = decompile_module(
            &m,
            &EmitOptions {
                ts: true,
                ..EmitOptions::default()
            },
        );
        assert!(
            !ts.text.contains("enum E") && ts.text.contains("let E;"),
            "merged `enum E` blocks separated by `log(E)` must not hoist or duplicate:\n{}",
            ts.text
        );
        assert!(
            !ts.text.contains("enum StrictNull"),
            "strict `StrictNull === null` guard must not match as TS enum init:\n{}",
            ts.text
        );
    }
}

#[test]
fn ts_decorator_helper_captured_by_nested_closure_or_lex_store_stays_alive() {
    let mut m = mk_module();
    let ctor = add_fn(&mut m, "OuterCls");
    m.func_mut(ctor).unwrap().kind = FunctionKind::Constructor;
    {
        let _f = add_param(&mut m, ctor);
        let _nt = add_param(&mut m, ctor);
        let this = add_param(&mut m, ctor);
        let b = entry_of(&m, ctor);
        push_inst(&mut m, b, Op::Return { value: Some(this) });
    }
    let empty_members = m.consts.push_array(vec![]);

    // 1. Direct AST test: `Stmt::LexStore` `__decorate` helper + `Expr::Closure`
    //    must NEVER mark `__decorate` in `dead_helpers` even before `retain_claimed_in_module`!
    {
        let cls_expr = Expr::Class {
            ctor,
            name: "OuterCls".to_string(),
            heritage: None,
            members: empty_members,
            member_attrs: vec![],
            sendable: false,
        };
        let lex_nodes = vec![SNode::Stmts(vec![
            Leaf::Raw(Stmt::LexStore {
                level: 0,
                slot: 0,
                name: "__decorate".to_string(),
                own: true,
                value: id("helperFn"),
            }),
            Leaf::Decl {
                name: "OuterCls".to_string(),
                mutable: true,
                value: Some(cls_expr),
            },
            Leaf::Assign {
                target: "OuterCls".to_string(),
                value: Expr::Call {
                    callee: bx(id("__decorate")),
                    this: None,
                    args: vec![
                        Expr::ArrayBuild {
                            elements: vec![ArrayElem::Item(id("Sealed"))],
                        },
                        id("OuterCls"),
                    ],
                    kind: CallKind::Dynamic,
                },
            },
        ])];
        let lex_plan = extract_ts_decorators(&lex_nodes, &[]);
        assert!(
            !lex_plan.dead_helpers.contains("__decorate"),
            "`Stmt::LexStore`-written `__decorate` must never enter `dead_helpers`"
        );
    }

    // 2. End-to-end module test: `scope_fold` promotes outer `NewLexEnvWithName(["__decorate", "OuterCls"])`
    //    `PutLexVar("__decorate", p1)` into `let __decorate = p1;`, outer `OuterCls` claims 100% of its
    //    own `@p2` class decorator, while a nested closure `innerFn` captures `__decorate` (`GetLexVar`
    //    `level: 1, slot: 0`) and invokes an unclaimed `__decorate([p1], extObj, "m", null)`!
    //    `let __decorate = p1;` MUST NOT be stripped from the outer function!
    let inner_fn = add_fn(&mut m, "innerFn");
    {
        let _this = add_param(&mut m, inner_fn);
        let inner_dec = add_param(&mut m, inner_fn);
        let ext_obj = add_param(&mut m, inner_fn);
        let b = entry_of(&m, inner_fn);
        let dec_fn = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let arr_shape = m.consts.push_array(vec![]);
        let arr = emit_val(
            &mut m,
            b,
            Op::AllocArray {
                shape: Some(arr_shape),
            },
        );
        let c0 = m.consts.push(Const::number(0.0));
        let v0 = emit_val(&mut m, b, Op::LoadConst(c0));
        push_inst(
            &mut m,
            b,
            Op::StoreOwnPropIdx {
                object: arr,
                index: v0,
                value: inner_dec,
                kind: erek_ir::OwnStoreKind::OwnProp,
            },
        );
        let s_m = m.sym.intern("unclaimedM");
        let cm = m.consts.intern(Const::String(s_m));
        let vm = emit_val(&mut m, b, Op::LoadConst(cm));
        let cnull = m.consts.push(Const::Null);
        let vnull = emit_val(&mut m, b, Op::LoadConst(cnull));
        let res = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: dec_fn,
                this: None,
                args: vec![arr, ext_obj, vm, vnull],
                kind: CallKind::Dynamic,
            },
        );
        push_inst(&mut m, b, Op::Return { value: Some(res) });
    }

    let outer_fn = add_fn(&mut m, "outerWithCapturedDecorate");
    {
        let _this = add_param(&mut m, outer_fn);
        let helper_param = add_param(&mut m, outer_fn);
        let cls_dec = add_param(&mut m, outer_fn);
        let b = entry_of(&m, outer_fn);
        let s_dec = m.sym.intern("__decorate");
        let s_cls = m.sym.intern("OuterCls");
        let c_dec = m.consts.intern(Const::String(s_dec));
        let c_cls = m.consts.intern(Const::String(s_cls));
        let scope_arr = m.consts.push_array(vec![c_dec, c_cls]);
        let env = emit_val(
            &mut m,
            b,
            Op::NewLexEnvWithName {
                parent: erek_ir::EnvBase::Current,
                num_vars: 2,
                scope_names: scope_arr,
            },
        );
        push_inst(
            &mut m,
            b,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Value(env),
                level: 0,
                slot: 0,
                value: helper_param,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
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
            Op::PutLexVar {
                env: erek_ir::EnvBase::Value(env),
                level: 0,
                slot: 1,
                value: cls_v,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        // `OuterCls = __decorate([p2], OuterCls);` (100% claimed by `OuterCls`)
        let dec_fn = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Value(env),
                level: 0,
                slot: 0,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let arr_shape = m.consts.push_array(vec![]);
        let arr = emit_val(
            &mut m,
            b,
            Op::AllocArray {
                shape: Some(arr_shape),
            },
        );
        let c0 = m.consts.push(Const::number(0.0));
        let v0 = emit_val(&mut m, b, Op::LoadConst(c0));
        push_inst(
            &mut m,
            b,
            Op::StoreOwnPropIdx {
                object: arr,
                index: v0,
                value: cls_dec,
                kind: erek_ir::OwnStoreKind::OwnProp,
            },
        );
        let cls_rd = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Value(env),
                level: 0,
                slot: 1,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let decorated_cls = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: dec_fn,
                this: None,
                args: vec![arr, cls_rd],
                kind: CallKind::Dynamic,
            },
        );
        push_inst(
            &mut m,
            b,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Value(env),
                level: 0,
                slot: 1,
                value: decorated_cls,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );

        let df_inner = emit_val(
            &mut m,
            b,
            Op::DefineFunc {
                env: erek_ir::EnvBase::Value(env),
                body: inner_fn,
                captures: vec![],
                length: 2,
            },
        );
        let cl_inner = emit_val(&mut m, b, Op::AllocClosure { func: df_inner });
        push_inst(&mut m, b, Op::PopLexEnv);
        push_inst(
            &mut m,
            b,
            Op::Return {
                value: Some(cl_inner),
            },
        );
    }
    m.classes[0].methods.push(outer_fn);

    let ts = decompile_module(
        &m,
        &EmitOptions {
            ts: true,
            ..EmitOptions::default()
        },
    );
    assert!(
        ts.text.contains("@p2\n    class OuterCls"),
        "outer class decorator `@p2` must still recover cleanly:\n{}",
        ts.text
    );
    assert!(
        ts.text.contains("let __decorate = p1;"),
        "outer `let __decorate = p1;` must NOT be stripped when captured by nested closure `innerFn`:\n{}",
        ts.text
    );
    assert!(
        ts.text.contains("\"unclaimedM\", null)"),
        "nested closure's unclaimed `__decorate` call must remain intact:\n{}",
        ts.text
    );

    // 3. `P2`: `OptionalChain` property callee `(a?.b)(tpl)` with `this: None` MUST NOT fold
    //    into `(a?.b)`...`` in `fold_inlined_tagged_templates`:
    let opt_prop_callee = Expr::OptionalChain {
        base: bx(id("a")),
        steps: vec![OptionalStep::PropName {
            optional: true,
            name: "b".to_string(),
            dot_legal: true,
        }],
    };
    let mut opt_nodes = vec![SNode::Stmts(vec![Leaf::Raw(Stmt::Return(Some(
        Expr::Call {
            callee: bx(opt_prop_callee),
            this: None,
            args: vec![Expr::TemplateObject {
                raw: Some(vec![Lit::String("hi".to_string())]),
                cooked: Some(vec![Lit::String("hi".to_string())]),
            }],
            kind: CallKind::Dynamic,
        },
    )))])];
    let mut fstats = crate::folds::FoldStats::default();
    crate::folds::fold(&mut opt_nodes, &mut fstats);
    let opts = EmitOptions::default();
    let mut em = emitter(&m, &opts);
    let mut opt_rendered = String::new();
    em.emit_nodes(&opt_nodes, 0, &mut opt_rendered);
    assert!(
        !opt_rendered.contains("a?.b`hi`") && !opt_rendered.contains("(a?.b)`hi`"),
        "`OptionalChain` property callee with `this: None` must never fold into a tagged template:\n{opt_rendered}"
    );
}
