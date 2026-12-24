//! Stack-safety (`256 KiB` thread stack) and scale-conformance tests covering:
//! - `push_main_phi` (`D1`) single-`SNode::Stmts` splicing with
//!   `async_generator_machine_fold` (`agen_entry_elide`), `AsyncMode::EqThrow`
//!   under `count_temp_uses`, and `sweep_async_machinery` stripping dead
//!   catch-context `genobj` phi assigns when `genobj` remains live.
//! - `256 KiB`-stack end-to-end `decompile_module`, `decompile_module_split`,
//!   `dump_module`, and iterative `Drop`/`Clone`/`PartialEq` over:
//!   1. a `4,000`-term single-use `BinaryOp(Add)` + `UnaryOp(LogicalNot)` chain,
//!   2. a `1,000`-level nested `If`/`Else` diamond chain, and
//!   3. a `300`-level nested `DefineFunc` closure chain.

use crate::common::*;
use erek_decompile::dump::dump_module;
use erek_decompile::emit::{EmitOptions, decompile_module};
use erek_decompile::recover::recover_func;
use erek_decompile::split::decompile_module_split;
use erek_decompile::structure::structure_func;
use erek_ir::module::FunctionKind;
use erek_ir::op::{CallKind, CmpOp, LexEnvKind, Op, UnOp};
use erek_ir::{Module, PhiInput, ValueId};

fn run_on_256k_stack<F>(name: &str, f: F)
where
    F: FnOnce() + Send,
{
    std::thread::scope(|s| {
        let handle = std::thread::Builder::new()
            .name(name.to_string())
            .stack_size(256 * 1024)
            .spawn_scoped(s, f)
            .expect("spawn 256 KiB stack thread");
        handle
            .join()
            .expect("256 KiB thread must complete without stack overflow");
    });
}

fn wire_phi(m: &mut Module, phi_val: ValueId, entries: Vec<PhiInput>) {
    let erek_ir::ValueDef::Inst(iid) = m.value(phi_val).unwrap().def else {
        panic!("expected instruction-defined phi value");
    };
    m.inst_mut(iid).unwrap().op = Op::Phi { entries };
}

// ── Part 2 (Issue #88): 256 KiB Stack End-to-End Regression Tests ───────────

#[test]
fn stack_256k_end_to_end_4000_term_expr_chain() {
    let mut m = mk_module();
    let f = add_func_named(&mut m, "deep_expr");
    let b = entry_of(&m, f);
    let _this = add_param(&mut m, f);
    let p1 = add_param(&mut m, f);

    let mut cur = p1;
    for i in 0..2_000 {
        let k = load_number(&mut m, b, (i % 7) as f64);
        cur = add(&mut m, b, cur, k);
        cur = emit(
            &mut m,
            b,
            Op::UnaryOp {
                op: UnOp::LogicalNot,
                operand: cur,
            },
        );
    }
    emit_void(&mut m, b, Op::Return { value: Some(cur) });

    run_on_256k_stack("decompile-4k-expr-256k", || {
        // Stage A + iterative Expr Clone / PartialEq / Drop on 256 KiB stack:
        let rf = recover_func(&m, f);
        let rf_clone = rf.clone();
        assert_eq!(rf.blocks[0].stmts, rf_clone.blocks[0].stmts);
        drop((rf, rf_clone));

        // Deterministic dump_module on 256 KiB stack:
        let dumped = dump_module(&m);
        assert!(dumped.contains("fn #0 \"deep_expr\""));

        // Full decompile_module + streaming writer on 256 KiB stack:
        let decompiled = decompile_module(&m, &EmitOptions::default());
        assert_eq!(decompiled.stats.functions, 1);
        assert!(decompiled.text.contains("function deep_expr(p1)"));
        assert!(decompiled.text.contains("return !("));
    });
}

#[test]
fn stack_256k_end_to_end_1000_nested_if_else_chain() {
    let mut m = mk_module();
    let f = add_func_named(&mut m, "deep_ifs");
    let _this = add_param(&mut m, f);
    let p_cond = add_param(&mut m, f);
    let p_sink = add_param(&mut m, f);

    let depth = 1_000usize;
    let mut cur_head = entry_of(&m, f);
    let mut joins = Vec::with_capacity(depth);

    for level in 0..depth {
        let b_then = add_block(&mut m, f);
        let b_else = add_block(&mut m, f);
        let b_join = add_block(&mut m, f);

        let cond = emit(
            &mut m,
            cur_head,
            Op::UnaryOp {
                op: UnOp::IsTrue,
                operand: p_cond,
            },
        );
        emit_void(
            &mut m,
            cur_head,
            Op::CondBranch {
                cond,
                true_dest: b_then,
                false_dest: b_else,
            },
        );
        link(&mut m, cur_head, b_then);
        link(&mut m, cur_head, b_else);

        let else_n = load_number(&mut m, b_else, level as f64);
        if level % 2 == 0 {
            emit_void(
                &mut m,
                b_else,
                Op::PutLexVar {
                    env: erek_ir::EnvBase::Current,
                    level: 0,
                    slot: 0,
                    value: else_n,
                    kind: LexEnvKind::Plain,
                },
            );
        } else {
            let _ = emit(
                &mut m,
                b_else,
                Op::Call {
                    callee: p_sink,
                    this: None,
                    args: vec![else_n],
                    kind: CallKind::Dynamic,
                },
            );
        }
        emit_void(&mut m, b_else, Op::Branch { dest: b_join });
        link(&mut m, b_else, b_join);

        joins.push(b_join);
        cur_head = b_then;
    }

    // Innermost `then` leaf branches out through all 1,000 joins in reverse.
    let leaf_v = load_number(&mut m, cur_head, 42.0);
    let _ = emit(
        &mut m,
        cur_head,
        Op::Call {
            callee: p_sink,
            this: None,
            args: vec![leaf_v],
            kind: CallKind::Dynamic,
        },
    );
    let deepest_join = *joins.last().unwrap();
    emit_void(&mut m, cur_head, Op::Branch { dest: deepest_join });
    link(&mut m, cur_head, deepest_join);

    for w in (1..joins.len()).rev() {
        let child_j = joins[w];
        let parent_j = joins[w - 1];
        emit_void(&mut m, child_j, Op::Branch { dest: parent_j });
        link(&mut m, child_j, parent_j);
    }
    emit_void(&mut m, joins[0], Op::Return { value: None });

    run_on_256k_stack("decompile-1k-ifs-256k", || {
        // Stage A + Stage B + iterative SNode Clone / PartialEq / Drop on 256 KiB stack:
        let rf = recover_func(&m, f);
        let st = structure_func(&m, &rf);
        assert_eq!(st.stats.ifs, depth);
        let cloned_body = st.body.clone();
        assert_eq!(st.body, cloned_body);
        drop((rf, st, cloned_body));

        // Deterministic dump_module + full decompile_module on 256 KiB stack:
        let dumped = dump_module(&m);
        assert!(dumped.contains("fn #0 \"deep_ifs\""));

        let decompiled = decompile_module(&m, &EmitOptions::default());
        assert_eq!(decompiled.stats.structure.ifs, depth);
        assert!(decompiled.text.contains("p2(42.0);"));
    });
}

#[test]
fn stack_256k_end_to_end_300_nested_define_func_closures() {
    let mut m = mk_module();
    let depth = 300usize;
    let mut fids = Vec::with_capacity(depth + 1);

    for i in 0..=depth {
        let name = if i == 0 {
            "closure_root".to_string()
        } else {
            format!("inner_{i}")
        };
        let fid = add_func_named(&mut m, &name);
        let _this = add_param(&mut m, fid);
        fids.push(fid);
    }

    for i in 0..depth {
        let parent = fids[i];
        let child = fids[i + 1];
        let b = entry_of(&m, parent);
        let clos = emit(
            &mut m,
            b,
            Op::DefineFunc {
                env: erek_ir::EnvBase::Current,
                body: child,
                length: 0,
                captures: vec![],
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(clos) });
    }
    {
        let leaf_b = entry_of(&m, fids[depth]);
        let v = load_number(&mut m, leaf_b, 99.0);
        emit_void(&mut m, leaf_b, Op::Return { value: Some(v) });
    }

    run_on_256k_stack("decompile-300-closures-256k", || {
        let dumped = dump_module(&m);
        assert!(dumped.contains("fn #0 \"closure_root\""));
        assert!(dumped.contains("fn #300 \"inner_300\""));

        let decompiled = decompile_module(&m, &EmitOptions::default());
        assert_eq!(decompiled.stats.functions, 1);
        assert_eq!(decompiled.stats.closures, depth);
        assert_eq!(decompiled.stats.function_bodies, depth + 1);
        assert!(
            !decompiled
                .stats
                .fallback_comments
                .contains_key("DefineFunc(cycle)")
        );
        assert!(decompiled.text.contains("function inner_300()"));
        assert!(decompiled.text.contains("return 99.0;"));

        let split = decompile_module_split(&m, &EmitOptions::default());
        assert_eq!(split.stats.function_bodies, depth + 1);
    });
}

// ── Part 1: D1 (`push_main_phi`) + Async / AsyncGenerator Regression Tests ──

#[test]
fn part1_d1_async_gen_entry_with_exceptional_phi_elides_cleanly() {
    // Reproduces the exact Wave 1 corpus regression: an `AsyncGenerator` whose
    // entry block emits `CreateGenerator(funcObj)` (non-throwing), an exceptional
    // `Phi` edge to a catch handler (inserted at `insert_at == 1` by `D1`), and
    // then the throwing `SuspendGenerator(genobj, undefined)` + `ResumeGenerator`
    // entry protocol. `push_main_phi` must keep the block in ONE `SNode::Stmts`
    // node and `agen_entry_elide` must skip the exceptional `PhiAssign` cleanly!
    let mut m = mk_module();
    let f = add_func_kind(&mut m, "agen_d1", FunctionKind::AsyncGenerator);
    let funcobj = add_param(&mut m, f);
    let _new_target = add_param(&mut m, f);
    let _this = add_param(&mut m, f);

    let b_entry = entry_of(&m, f);
    let b_body = add_block(&mut m, f);
    let b_catch = add_block(&mut m, f);

    let genobj = emit(&mut m, b_entry, Op::CreateGenerator { func: funcobj });
    let undef = load_const(&mut m, b_entry, erek_ir::Const::Undefined);
    let _susp = emit(
        &mut m,
        b_entry,
        Op::SuspendGenerator {
            genobj,
            value: undef,
        },
    );
    let _resumed = emit(&mut m, b_entry, Op::ResumeGenerator { genobj });
    emit_void(&mut m, b_entry, Op::Branch { dest: b_body });

    // Body: DirectReturn (`CreateIterResultObj { value: genobj, done: 7.0 }`)
    let seven = load_number(&mut m, b_body, 7.0);
    let iro = emit(
        &mut m,
        b_body,
        Op::CreateIterResultObj {
            value: genobj,
            done: seven,
        },
    );
    emit_void(&mut m, b_body, Op::Return { value: Some(iro) });

    // Catch handler with exceptional Phi on `genobj` from `b_entry` and `b_body`:
    let exc = add_exception_param(&mut m, b_catch);
    let gen_phi = emit(&mut m, b_catch, Op::Phi { entries: vec![] });
    wire_phi(
        &mut m,
        gen_phi,
        vec![
            PhiInput::exceptional(b_entry, genobj),
            PhiInput::exceptional(b_body, genobj),
        ],
    );
    let rej = emit(
        &mut m,
        b_catch,
        Op::AsyncReject {
            funcobj: gen_phi,
            value: exc,
        },
    );
    emit_void(&mut m, b_catch, Op::Return { value: Some(rej) });

    link(&mut m, b_entry, b_body);
    add_try(&mut m, f, vec![b_entry, b_body], b_catch, exc);

    let decompiled = decompile_module(&m, &EmitOptions::default());
    assert_eq!(
        decompiled.stats.folds.agen_entry, 1,
        "agen_entry must fold when D1 splices exceptional PhiAssign after CreateGenerator:\n{}",
        decompiled.text
    );
    assert_eq!(decompiled.stats.folds.agen_returns, 1);
    assert!(
        decompiled.text.contains("return 7.0;")
            && !decompiled.text.contains("ResumeGenerator")
            && !decompiled.text.contains("CreateGenerator"),
        "all async-generator machinery must be swept cleanly:\n{}",
        decompiled.text
    );
}

#[test]
fn part1_async_eq_throw_await_folds_under_if_cond_use_counting() {
    // Reproduces the Photos.hap (`grantPermissionForUris` / `getPhotoAssetDataByAlbum`)
    // regression: an `Async` function whose await resume-mode check materializes
    // `const eq = (mode === 1.0)` (`AsyncMode::EqThrow`), where `eq` has `1` use
    // in `SNode::If.cond` after Wave 1 `#87.1` added control-header expressions
    // to `count_temp_uses`.
    let mut m = mk_module();
    let f = add_func_kind(&mut m, "async_eq_throw", FunctionKind::Async);
    let _this = add_param(&mut m, f);
    let p_prom = add_param(&mut m, f);

    let b_entry = entry_of(&m, f);
    let b_throw = add_block(&mut m, f);
    let b_ok = add_block(&mut m, f);
    let b_catch = add_block(&mut m, f);

    let funcobj = emit(&mut m, b_entry, Op::AsyncFunctionEnter);
    let awaited = emit(
        &mut m,
        b_entry,
        Op::AwaitUncaught {
            funcobj,
            value: p_prom,
        },
    );
    let _susp = emit(
        &mut m,
        b_entry,
        Op::SuspendGenerator {
            genobj: funcobj,
            value: awaited,
        },
    );
    let resumed = emit(&mut m, b_entry, Op::ResumeGenerator { genobj: funcobj });
    let mode = emit(&mut m, b_entry, Op::GetResumeMode { genobj: funcobj });
    let one = load_number(&mut m, b_entry, 1.0);
    let eq_throw = emit(
        &mut m,
        b_entry,
        Op::Compare {
            op: CmpOp::Eq,
            lhs: mode,
            rhs: one,
        },
    );
    // Effectful barrier between `eq_throw` (`==`) and `IsFalse(eq_throw)` forces
    // Stage A (`R2-C1`) to materialize `const v_eq = (mode == 1.0)` (`AsyncMode::EqThrow`)!
    emit_void(
        &mut m,
        b_entry,
        Op::SetGeneratorState {
            genobj: funcobj,
            state: 1,
        },
    );
    let cond = emit(
        &mut m,
        b_entry,
        Op::UnaryOp {
            op: UnOp::IsFalse,
            operand: eq_throw,
        },
    );
    emit_void(
        &mut m,
        b_entry,
        Op::CondBranch {
            cond,
            true_dest: b_ok,
            false_dest: b_throw,
        },
    );

    emit_void(&mut m, b_throw, Op::Throw { value: resumed });
    emit_void(&mut m, b_throw, Op::Unreachable);

    let resolved = emit(
        &mut m,
        b_ok,
        Op::AsyncResolve {
            funcobj,
            value: resumed,
        },
    );
    emit_void(
        &mut m,
        b_ok,
        Op::Return {
            value: Some(resolved),
        },
    );

    let exc = add_exception_param(&mut m, b_catch);
    let rej = emit(
        &mut m,
        b_catch,
        Op::AsyncReject {
            funcobj,
            value: exc,
        },
    );
    emit_void(&mut m, b_catch, Op::Return { value: Some(rej) });

    link(&mut m, b_entry, b_throw);
    link(&mut m, b_entry, b_ok);
    add_try(&mut m, f, vec![b_entry, b_throw, b_ok], b_catch, exc);

    let decompiled = decompile_module(&m, &EmitOptions::default());
    assert_eq!(
        decompiled.stats.folds.async_machine_sites, 1,
        "AsyncMode::EqThrow await site must fold with 1 If.cond temp use:\n{}",
        decompiled.text
    );
    assert!(
        decompiled.text.contains("await p1")
            && !decompiled.text.contains("ResumeGenerator")
            && !decompiled.text.contains("GetResumeMode"),
        "async state-machine driver ops must fold away cleanly:\n{}",
        decompiled.text
    );
}

#[test]
fn es2abc_dynamic_arkts_getter_hides_three_abi_slots() {
    // Reproduces wild dynamic-ArkTS getter frame layout:
    // `es2abc` tags dynamic `.ets` records with `SourceLang::ArkTS` while
    // emitting `L_ESSlotNumberAnnotation;` and 3 hidden ABI slots
    // `(a0=funcobj, a1=new.target, a2=this)`. Concise getters must emit
    // `get id() { return this; }`, never `get id(p0, p1, p2)`.
    let mut m = Module::new();
    let ark_sym = m.sym.intern("Lcom/example/photos/Page;");
    let mut ark_cls = erek_ir::module::ClassData::new(ark_sym, ark_sym);
    ark_cls.source_lang = erek_ir::SourceLang::ArkTS;
    m.classes.push(ark_cls);

    let es_sym = m.sym.intern("L_ESSlotNumberAnnotation;");
    let es_cls_id = erek_ir::ClassId::new(m.classes.len() as u32);
    m.classes
        .push(erek_ir::module::ClassData::new(es_sym, es_sym));

    let f_main_name = m.sym.intern("func_main_0");
    let mut fd_main = erek_ir::function::FunctionData::new(
        erek_ir::ClassId::new(0),
        f_main_name,
        FunctionKind::Function,
    );
    fd_main.modifiers |= erek_ir::Modifiers::STATIC;
    fd_main.annotations.push(erek_ir::module::Annotation {
        class: es_cls_id,
        elements: vec![],
    });
    let f_main = erek_ir::FuncId::new(0);
    m.functions.push(fd_main);
    m.classes[0].methods.push(f_main);
    let b_main = add_block(&mut m, f_main);
    let _ = add_param(&mut m, f_main);
    let _ = add_param(&mut m, f_main);
    let _ = add_param(&mut m, f_main);

    let f_get_name = m.sym.intern("get_id");
    let mut fd_get = erek_ir::function::FunctionData::new(
        erek_ir::ClassId::new(0),
        f_get_name,
        FunctionKind::Getter,
    );
    fd_get.modifiers |= erek_ir::Modifiers::STATIC;
    fd_get.annotations.push(erek_ir::module::Annotation {
        class: es_cls_id,
        elements: vec![],
    });
    let f_get = erek_ir::FuncId::new(1);
    m.functions.push(fd_get);
    m.classes[0].methods.push(f_get);
    let b_get = add_block(&mut m, f_get);
    let _g0 = add_param(&mut m, f_get);
    let _g1 = add_param(&mut m, f_get);
    let g_this = add_param(&mut m, f_get);
    emit_void(
        &mut m,
        b_get,
        Op::Return {
            value: Some(g_this),
        },
    );

    let empty_shape = m.consts.push(erek_ir::Const::ObjectLiteral(vec![]));
    let obj = emit(&mut m, b_main, Op::AllocObject { shape: empty_shape });
    let getter_closure = emit(
        &mut m,
        b_main,
        Op::DefineFunc {
            env: erek_ir::EnvBase::Current,
            body: f_get,
            captures: vec![],
            length: 0,
        },
    );
    let key = load_string(&mut m, b_main, "id");
    let undef = load_const(&mut m, b_main, erek_ir::Const::Undefined);
    let set_name = load_const(&mut m, b_main, erek_ir::Const::Bool(false));
    let _ = emit(
        &mut m,
        b_main,
        Op::DefineGetterSetterByValue {
            obj,
            key,
            getter: getter_closure,
            setter: undef,
            set_name,
        },
    );
    emit_void(&mut m, b_main, Op::Return { value: Some(obj) });

    let out = decompile_module(&m, &EmitOptions::default()).text;
    assert!(
        out.contains("get id() {") && out.contains("return this;") && !out.contains("get id(p0"),
        "dynamic es2abc ArkTS getter must hide 3 ABI slots and bind params[2] to `this`:\n{out}"
    );
}

#[test]
fn derived_ctor_exceptional_phi_this_param_avoids_premature_tdz() {
    // Reproduces test262 `language/expressions/super/call-arg-evaluation-err`:
    // in a derived constructor (`ThrowIfSuperNotCalled` / `CallKind::Super`),
    // `params[2]` (`this`) holds `Hole` before `super(...)` completes. Hoisting
    // an exceptional `PhiAssign` before `thrower()` must emit `undefined`, never
    // `this` (which would prematurely throw TDZ `ReferenceError` in JS).
    let mut m = mk_module();
    let f = add_func_kind(&mut m, "DerivedCtor", FunctionKind::Constructor);
    m.func_mut(f).unwrap().modifiers |= erek_ir::Modifiers::STATIC;
    let _p_func = add_param(&mut m, f);
    let _p_newt = add_param(&mut m, f);
    let p_this = add_param(&mut m, f);

    let b_try = entry_of(&m, f);
    let b_catch = add_block(&mut m, f);
    let b_join = add_block(&mut m, f);

    let thrower_sym = m.sym.intern("thrower");
    let thrower_fn = emit(
        &mut m,
        b_try,
        Op::TryGetGlobal {
            name: thrower_sym,
            default: None,
        },
    );
    let arg = emit(
        &mut m,
        b_try,
        Op::Call {
            callee: thrower_fn,
            this: None,
            args: vec![],
            kind: erek_ir::op::CallKind::Direct,
        },
    );
    let undef = load_const(&mut m, b_try, erek_ir::Const::Undefined);
    let super_res = emit(
        &mut m,
        b_try,
        Op::Call {
            callee: undef,
            this: None,
            args: vec![arg],
            kind: erek_ir::op::CallKind::Super,
        },
    );
    emit_void(
        &mut m,
        b_try,
        Op::ThrowIfSuperNotCalled {
            value: super_res,
            kind: erek_ir::op::SuperCheck::NotCalled,
        },
    );
    emit_void(&mut m, b_try, Op::Branch { dest: b_join });

    let exc = add_exception_param(&mut m, b_catch);
    let phi_this_catch = emit(&mut m, b_catch, Op::Phi { entries: vec![] });
    wire_phi(
        &mut m,
        phi_this_catch,
        vec![PhiInput::exceptional(b_try, p_this)],
    );
    let caught_sym = m.sym.intern("caught");
    emit_void(
        &mut m,
        b_catch,
        Op::TryStoreGlobal {
            name: caught_sym,
            value: exc,
        },
    );
    emit_void(&mut m, b_catch, Op::Branch { dest: b_join });

    let phi_ret = emit(&mut m, b_join, Op::Phi { entries: vec![] });
    wire_phi(
        &mut m,
        phi_ret,
        vec![
            PhiInput::normal(b_try, super_res),
            PhiInput::normal(b_catch, phi_this_catch),
        ],
    );
    emit_void(
        &mut m,
        b_join,
        Op::ThrowIfSuperNotCalled {
            value: phi_ret,
            kind: erek_ir::op::SuperCheck::NotCalled,
        },
    );
    emit_void(
        &mut m,
        b_join,
        Op::Return {
            value: Some(phi_ret),
        },
    );

    link(&mut m, b_try, b_join);
    link(&mut m, b_catch, b_join);
    add_try(&mut m, f, vec![b_try], b_catch, exc);

    let out = decompile_module(&m, &EmitOptions::default()).text;
    assert!(
        !out.contains("= this;") && out.contains("= undefined;"),
        "derived ctor exceptional PhiAssign from Param(this) must emit `undefined`, not `this`:\n{out}"
    );
}

#[test]
fn stage2_late_decl_preserves_module_var_when_load_global_object_or_this_present() {
    // 1. Module containing `Op::LoadGlobalObject` inside a nested helper while
    //    `func_main_0` writes global `sharedArr` AND an owned lexical slot:
    //    `sharedArr = 42.0;` must NOT convert to a local `let sharedArr = 42.0;`
    //    shadowing `var sharedArr;`, whereas the owned lexical slot STILL folds.
    let mut m = mk_module();
    let helper = add_func_named(&mut m, "readGlobal");
    {
        let _this = add_param(&mut m, helper);
        let bh = entry_of(&m, helper);
        let gobj = emit(&mut m, bh, Op::LoadGlobalObject);
        let sym_arr = m.sym.intern("sharedArr");
        let prop = emit(
            &mut m,
            bh,
            Op::LoadProp {
                object: gobj,
                name: sym_arr,
            },
        );
        emit_void(&mut m, bh, Op::Return { value: Some(prop) });
    }

    let main_fn = add_func_named(&mut m, "func_main_0");
    {
        let _this = add_param(&mut m, main_fn);
        let bm = entry_of(&m, main_fn);
        let _env = emit(
            &mut m,
            bm,
            Op::NewLexEnv {
                parent: erek_ir::EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let v42 = load_number(&mut m, bm, 42.0);
        let sym_arr = m.sym.intern("sharedArr");
        emit_void(
            &mut m,
            bm,
            Op::StoreGlobal {
                name: sym_arr,
                value: v42,
            },
        );
        // Split across a conditional so `scope_fold` leaves `PutLexVar` for `late_decl_fold`.
        let b_mid = add_block(&mut m, main_fn);
        let b_end = add_block(&mut m, main_fn);
        let c_true = load_const(&mut m, bm, erek_ir::Const::Bool(true));
        emit_void(
            &mut m,
            bm,
            Op::CondBranch {
                cond: c_true,
                true_dest: b_mid,
                false_dest: b_end,
            },
        );
        link(&mut m, bm, b_mid);
        link(&mut m, bm, b_end);
        emit_void(&mut m, b_mid, Op::Branch { dest: b_end });
        link(&mut m, b_mid, b_end);
        let v7 = load_number(&mut m, b_end, 7.0);
        emit_void(
            &mut m,
            b_end,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                value: v7,
                kind: LexEnvKind::Plain,
            },
        );
        let rd = emit(
            &mut m,
            b_end,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut m, b_end, Op::Return { value: Some(rd) });
    }

    let text = decompile_module(&m, &EmitOptions::default()).text;
    assert!(
        text.contains("var sharedArr;")
            && text.contains("  sharedArr = 42.0;")
            && !text.contains("let sharedArr"),
        "GlobalStore must not become local `let` when module uses LoadGlobalObject:\n{text}"
    );
    assert!(
        text.contains("let v0_0 = 7.0;"),
        "owned lexical slot must still fold via late_decl_fold:\n{text}"
    );

    // 2. Module without `Op::LoadGlobalObject` where `func_main_0` reads `this.sharedProp`:
    let mut m2 = mk_module();
    let main2 = add_func_named(&mut m2, "func_main_0");
    let this2 = add_param(&mut m2, main2);
    let b2 = entry_of(&m2, main2);
    let v9 = load_number(&mut m2, b2, 9.0);
    let sym_prop = m2.sym.intern("sharedProp");
    emit_void(
        &mut m2,
        b2,
        Op::StoreGlobal {
            name: sym_prop,
            value: v9,
        },
    );
    let prop2 = emit(
        &mut m2,
        b2,
        Op::LoadProp {
            object: this2,
            name: sym_prop,
        },
    );
    emit_void(&mut m2, b2, Op::Return { value: Some(prop2) });

    let text2 = decompile_module(&m2, &EmitOptions::default()).text;
    assert!(
        text2.contains("var sharedProp;")
            && text2.contains("  sharedProp = 9.0;")
            && !text2.contains("let sharedProp"),
        "GlobalStore must not become local `let` when top-level body observes `this`:\n{text2}"
    );
}

#[test]
fn stage2_while_true_internal_diamond_single_return_exit_emits_post_loop() {
    let mut m = mk_module();
    let f = add_func_named(&mut m, "iterSum");
    let _this = add_param(&mut m, f);
    let p_iter = add_param(&mut m, f);
    let p_print = add_param(&mut m, f);

    let h = entry_of(&m, f);
    let step_done = add_block(&mut m, f);
    let step_val = add_block(&mut m, f);
    let cont_blk = add_block(&mut m, f);
    let latch = add_block(&mut m, f);
    let ret_leaf = add_block(&mut m, f);

    let step_cond = emit(
        &mut m,
        h,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: p_iter,
        },
    );
    emit_void(
        &mut m,
        h,
        Op::CondBranch {
            cond: step_cond,
            true_dest: step_done,
            false_dest: step_val,
        },
    );
    link(&mut m, h, step_done);
    link(&mut m, h, step_val);

    let undef_v = load_const(&mut m, step_done, erek_ir::Const::Undefined);
    emit_void(&mut m, step_done, Op::Branch { dest: cont_blk });
    link(&mut m, step_done, cont_blk);

    let one_v = load_number(&mut m, step_val, 1.0);
    emit_void(&mut m, step_val, Op::Branch { dest: cont_blk });
    link(&mut m, step_val, cont_blk);

    let phi = emit(
        &mut m,
        cont_blk,
        Op::Phi {
            entries: vec![
                PhiInput::normal(step_done, undef_v),
                PhiInput::normal(step_val, one_v),
            ],
        },
    );
    let undef_chk = load_const(&mut m, cont_blk, erek_ir::Const::Undefined);
    let is_end = emit(
        &mut m,
        cont_blk,
        Op::Compare {
            op: CmpOp::StrictEq,
            lhs: phi,
            rhs: undef_chk,
        },
    );
    let cond_end = emit(
        &mut m,
        cont_blk,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: is_end,
        },
    );
    emit_void(
        &mut m,
        cont_blk,
        Op::CondBranch {
            cond: cond_end,
            true_dest: ret_leaf,
            false_dest: latch,
        },
    );
    link(&mut m, cont_blk, ret_leaf);
    link(&mut m, cont_blk, latch);

    emit_void(&mut m, latch, Op::Branch { dest: h });
    link(&mut m, latch, h);

    let printed = emit(
        &mut m,
        ret_leaf,
        Op::Call {
            callee: p_print,
            this: None,
            args: vec![phi],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(
        &mut m,
        ret_leaf,
        Op::Return {
            value: Some(printed),
        },
    );

    let text = decompile_module(&m, &EmitOptions::default()).text;
    let while_close = text
        .rfind("  }\n")
        .expect("closing brace of while (true) loop");
    let call_pos = text.find("p2(").expect("post-loop print call");
    assert!(
        call_pos > while_close,
        "single-block Return exit must emit AFTER while (true) closing brace, not inside loop:\n{text}"
    );
}

#[test]
fn stage2_deep_abrupt_if_else_guard_chain_flattens_on_256k_stack() {
    run_on_256k_stack("stage2-abrupt-guard-chain", || {
        const N: usize = 600;
        let mut m = mk_module();
        let f = add_func_named(&mut m, "shiftGuards");
        let _this = add_param(&mut m, f);
        let p_x = add_param(&mut m, f);

        let mut cur_blk = entry_of(&m, f);
        for i in 0..N {
            let throw_blk = add_block(&mut m, f);
            let next_blk = add_block(&mut m, f);
            let rhs = load_number(&mut m, cur_blk, i as f64);
            let neq = emit(
                &mut m,
                cur_blk,
                Op::Compare {
                    op: CmpOp::StrictNotEq,
                    lhs: p_x,
                    rhs,
                },
            );
            let cond = emit(
                &mut m,
                cur_blk,
                Op::UnaryOp {
                    op: UnOp::IsTrue,
                    operand: neq,
                },
            );
            emit_void(
                &mut m,
                cur_blk,
                Op::CondBranch {
                    cond,
                    true_dest: throw_blk,
                    false_dest: next_blk,
                },
            );
            link(&mut m, cur_blk, throw_blk);
            link(&mut m, cur_blk, next_blk);

            let err_val = load_number(&mut m, throw_blk, (i + 1000) as f64);
            emit_void(&mut m, throw_blk, Op::Throw { value: err_val });
            emit_void(&mut m, throw_blk, Op::Unreachable);
            cur_blk = next_blk;
        }
        let ok = load_number(&mut m, cur_blk, 1.0);
        emit_void(&mut m, cur_blk, Op::Return { value: Some(ok) });

        let text = decompile_module(&m, &EmitOptions::default()).text;
        assert!(
            !text.contains("} else {"),
            "600-deep abrupt throw guard chain must flatten with zero `else` blocks:\n{}",
            &text[..text.len().min(600)]
        );
        assert_eq!(text.matches("  if (p1 !== ").count(), N);
        assert!(text.contains("  return 1.0;\n"));
    });
}

#[test]
fn single_block_8192_load_store_pairs_decompile_soundly_on_256k_stack() {
    let mut m = mk_module();
    let f = add_func_named(&mut m, "giant_ic_stress");
    let b = entry_of(&m, f);
    let _this = add_param(&mut m, f);
    let obj = add_param(&mut m, f);
    let v = add_param(&mut m, f);
    let sym_a = m.sym.intern("a");
    let sym_dst = m.sym.intern("dst");

    for _ in 0..8_192 {
        let lp = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: obj,
                name: sym_a,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: obj,
                name: sym_dst,
                value: lp,
            },
        );
    }

    // Interleaved effect-conflict tail: `t1 = obj.a; obj.a = v; return t1;`
    // `t1` must stay temp-bound before `obj.a = v` rather than crossing `StoreProp`.
    let t1 = emit(
        &mut m,
        b,
        Op::LoadProp {
            object: obj,
            name: sym_a,
        },
    );
    emit_void(
        &mut m,
        b,
        Op::StoreProp {
            object: obj,
            name: sym_a,
            value: v,
        },
    );
    emit_void(&mut m, b, Op::Return { value: Some(t1) });

    run_on_256k_stack("decompile-8192-ic-pairs", || {
        let decompiled = decompile_module(&m, &EmitOptions::default());
        let text = &decompiled.text;
        assert_eq!(text.matches("  p1.dst = p1.a;\n").count(), 8_192);
        assert!(
            !text.contains("  return p1.a;\n"),
            "t1 must never inline across conflicting StoreProp(obj, a, v)"
        );
        let store_a_pos = text
            .find("  p1.a = p2;\n")
            .expect("conflicting StoreProp(obj, a, v) must be emitted");
        let after_pairs = text
            .rfind("  p1.dst = p1.a;\n")
            .map(|idx| idx + "  p1.dst = p1.a;\n".len())
            .unwrap_or(0);
        let decl_slice = &text[after_pairs..store_a_pos];
        assert!(
            decl_slice.contains("= p1.a;\n"),
            "t1 must be temp-bound immediately before `p1.a = p2;`, got: {decl_slice:?}"
        );
    });
}

#[test]
fn stack_256k_deeply_nested_hermes_legacy_gen_try_finally_and_yield_guards() {
    use erek_ir::consts::Const;
    use erek_ir::{BlockId, Catch, FrameAbi, TryRegion};

    let mut m = mk_module();
    let f = add_func_kind(&mut m, "deepGenFin", FunctionKind::Generator);
    m.func_mut(f).unwrap().frame_abi = FrameAbi::HERMES_DEFAULT;
    let _this = add_param(&mut m, f);
    let p_sink = add_param(&mut m, f);

    let b_entry = entry_of(&m, f);
    let b_entry_ret = add_block(&mut m, f);
    let cur_b = add_block(&mut m, f);

    let undef_cid = m.consts.intern(Const::Undefined);
    let f_self = emit(&mut m, b_entry, Op::LoadConst(undef_cid));
    let genobj = emit(&mut m, b_entry, Op::CreateGenerator { func: f_self });
    let m0 = emit(&mut m, b_entry, Op::GetResumeMode { genobj });
    let z0 = load_number(&mut m, b_entry, 0.0);
    let eq0 = emit(
        &mut m,
        b_entry,
        Op::Compare {
            op: CmpOp::StrictEq,
            lhs: m0,
            rhs: z0,
        },
    );
    let c0 = emit(
        &mut m,
        b_entry,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: eq0,
        },
    );
    emit_void(
        &mut m,
        b_entry,
        Op::CondBranch {
            cond: c0,
            true_dest: b_entry_ret,
            false_dest: cur_b,
        },
    );
    link(&mut m, b_entry, b_entry_ret);
    link(&mut m, b_entry, cur_b);
    let u0 = emit(&mut m, b_entry_ret, Op::LoadConst(undef_cid));
    emit_void(&mut m, b_entry_ret, Op::Return { value: Some(u0) });

    // 1. Build 64 nested `try { p_sink(1000 + level); ... } finally { p_sink(level); }` layers
    //    (producing >2,000 split Stage-B `Try` wrappers coalesced into a 64-deep `SNode::Try` AST),
    // 2. Followed by an in-`try` plain `yield` + `.return()` guard whose absorbed normal & early
    //    `finally` copies strip cleanly and expose the `yield` guard (`gen_driver_sites == 2`).
    let depth = 64usize;
    let mut pre_blocks: Vec<BlockId> = Vec::with_capacity(depth);
    pre_blocks.push(cur_b);
    for _ in 1..depth {
        pre_blocks.push(add_block(&mut m, f));
    }
    let mut catch_blocks = vec![b_entry; depth];
    let mut post_blocks = vec![b_entry; depth];
    for level in (0..depth).rev() {
        catch_blocks[level] = add_block(&mut m, f);
        post_blocks[level] = add_block(&mut m, f);
    }
    let b_yield_try = add_block(&mut m, f);
    let b_yield_ret = add_block(&mut m, f);
    let b_yield_catch = add_block(&mut m, f);
    let b_after_yield = add_block(&mut m, f);

    for level in 0..depth {
        let b = pre_blocks[level];
        let next_b = if level + 1 < depth {
            pre_blocks[level + 1]
        } else {
            post_blocks[depth - 1]
        };
        let n = load_number(&mut m, b, (1000 + level) as f64);
        let _ = emit(
            &mut m,
            b,
            Op::Call {
                kind: CallKind::Dynamic,
                callee: p_sink,
                this: None,
                args: vec![n],
            },
        );
        emit_void(&mut m, b, Op::Branch { dest: next_b });
        link(&mut m, b, next_b);
    }

    // Normal completion unwinds `post_blocks[depth - 1] -> ... -> post_blocks[0] -> b_yield_try`:
    for level in (0..depth).rev() {
        let pb = post_blocks[level];
        let next_pb = if level > 0 {
            post_blocks[level - 1]
        } else {
            b_yield_try
        };
        let lc = load_number(&mut m, pb, level as f64);
        let _ = emit(
            &mut m,
            pb,
            Op::Call {
                kind: CallKind::Dynamic,
                callee: p_sink,
                this: None,
                args: vec![lc],
            },
        );
        emit_void(&mut m, pb, Op::Branch { dest: next_pb });
        link(&mut m, pb, next_pb);
    }

    // Register contiguous nested `TryRegion`s innermost-outward (`63..=0`):
    let mut inner_protected: Vec<BlockId> = Vec::new();
    for level in (0..depth).rev() {
        let catch_b = catch_blocks[level];
        let exc = add_exception_param(&mut m, catch_b);
        let lvl_c = load_number(&mut m, catch_b, level as f64);
        let _ = emit(
            &mut m,
            catch_b,
            Op::Call {
                kind: CallKind::Dynamic,
                callee: p_sink,
                this: None,
                args: vec![lvl_c],
            },
        );
        emit_void(&mut m, catch_b, Op::Throw { value: exc });
        emit_void(&mut m, catch_b, Op::Unreachable);

        let mut protected = vec![pre_blocks[level]];
        protected.extend_from_slice(&inner_protected);
        for &blk in &protected {
            link_exc(&mut m, blk, catch_b);
        }
        m.func_mut(f).unwrap().try_regions.push(TryRegion {
            protected: protected.clone(),
            catches: vec![Catch {
                handler: catch_b,
                exception: exc,
                type_class: None,
            }],
        });

        protected.push(catch_b);
        protected.push(post_blocks[level]);
        inner_protected = protected;
    }

    // Trailing `try { const yv = yield p_sink; if (mode === 0) { p_sink(900); return yv; } } finally { p_sink(900); }`:
    let yv = emit(
        &mut m,
        b_yield_try,
        Op::SuspendGenerator {
            genobj,
            value: p_sink,
        },
    );
    let ym = emit(&mut m, b_yield_try, Op::GetResumeMode { genobj });
    let yz = load_number(&mut m, b_yield_try, 0.0);
    let yeq = emit(
        &mut m,
        b_yield_try,
        Op::Compare {
            op: CmpOp::StrictEq,
            lhs: ym,
            rhs: yz,
        },
    );
    let yc = emit(
        &mut m,
        b_yield_try,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: yeq,
        },
    );
    emit_void(
        &mut m,
        b_yield_try,
        Op::CondBranch {
            cond: yc,
            true_dest: b_yield_ret,
            false_dest: b_after_yield,
        },
    );
    link(&mut m, b_yield_try, b_yield_ret);
    link(&mut m, b_yield_try, b_after_yield);

    let f900_ret = load_number(&mut m, b_yield_ret, 900.0);
    let _ = emit(
        &mut m,
        b_yield_ret,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: p_sink,
            this: None,
            args: vec![f900_ret],
        },
    );
    emit_void(&mut m, b_yield_ret, Op::Return { value: Some(yv) });

    let f900_norm = load_number(&mut m, b_after_yield, 900.0);
    let _ = emit(
        &mut m,
        b_after_yield,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: p_sink,
            this: None,
            args: vec![f900_norm],
        },
    );
    emit_void(&mut m, b_after_yield, Op::Return { value: Some(yv) });

    let y_exc = add_exception_param(&mut m, b_yield_catch);
    let f900_exc = load_number(&mut m, b_yield_catch, 900.0);
    let _ = emit(
        &mut m,
        b_yield_catch,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: p_sink,
            this: None,
            args: vec![f900_exc],
        },
    );
    emit_void(&mut m, b_yield_catch, Op::Throw { value: y_exc });
    emit_void(&mut m, b_yield_catch, Op::Unreachable);
    link_exc(&mut m, b_yield_try, b_yield_catch);
    m.func_mut(f).unwrap().try_regions.push(TryRegion {
        protected: vec![b_yield_try],
        catches: vec![Catch {
            handler: b_yield_catch,
            exception: y_exc,
            type_class: None,
        }],
    });

    run_on_256k_stack("decompile-64-nested-gen-finally-256k", || {
        let d = decompile_module(&m, &EmitOptions::default());
        assert_eq!(d.stats.folds.finally_fold, depth + 1);
        assert_eq!(d.stats.folds.gen_driver_entry, 1);
        assert_eq!(d.stats.folds.gen_driver_sites, 2);
        assert_eq!(d.stats.folds.gen_driver_bound, 1);
        assert!(
            !d.text.contains("hard-fallback") && !d.text.contains("CreateGenerator"),
            "expected all 65 finally blocks and generator guards to fold on 256 KiB stack:\n{}",
            &d.text[..d.text.len().min(800)]
        );
    });
}

#[test]
fn wide_600_sequential_if_siblings_decompile_linearly() {
    // 600 sequential `if (p_cond) { p_sink(i); }` siblings in one function body (#147,
    // plus two adjacent split-catch `Try` blocks at the end) must
    // scale linearly without `O(N * S)` eager AST suffix cloning.
    let mut m = mk_module();
    let f = add_func_kind(&mut m, "wide_600_siblings", FunctionKind::Function);
    let p_cond = add_param(&mut m, f);
    let p_sink = add_param(&mut m, f);

    let mut cur = entry_of(&m, f);
    let width = 600usize;
    for i in 0..width {
        let b_then = add_block(&mut m, f);
        let b_join = add_block(&mut m, f);
        let c = emit(
            &mut m,
            cur,
            Op::UnaryOp {
                op: UnOp::IsTrue,
                operand: p_cond,
            },
        );
        emit_void(
            &mut m,
            cur,
            Op::CondBranch {
                cond: c,
                true_dest: b_then,
                false_dest: b_join,
            },
        );
        link(&mut m, cur, b_then);
        link(&mut m, cur, b_join);

        let idx_v = load_number(&mut m, b_then, i as f64);
        let _ = emit(
            &mut m,
            b_then,
            Op::Call {
                kind: CallKind::Dynamic,
                callee: p_sink,
                this: None,
                args: vec![idx_v],
            },
        );
        emit_void(&mut m, b_then, Op::Branch { dest: b_join });
        link(&mut m, b_then, b_join);
        cur = b_join;
    }

    // Add two `Try` blocks at the tail so `tree_count_trys_up_to(nodes, 2) == 2`
    // ALSO exercises `coalesce_split_trys_tree` across the 600-wide sequence!
    let b_try1 = cur;
    let b_try2 = add_block(&mut m, f);
    let b_catch1 = add_block(&mut m, f);
    let b_catch2 = add_block(&mut m, f);
    let b_ret = add_block(&mut m, f);

    let n1 = load_number(&mut m, b_try1, 1001.0);
    let _ = emit(
        &mut m,
        b_try1,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: p_sink,
            this: None,
            args: vec![n1],
        },
    );
    emit_void(&mut m, b_try1, Op::Branch { dest: b_try2 });
    link(&mut m, b_try1, b_try2);

    let n2 = load_number(&mut m, b_try2, 1002.0);
    let _ = emit(
        &mut m,
        b_try2,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: p_sink,
            this: None,
            args: vec![n2],
        },
    );
    emit_void(&mut m, b_try2, Op::Branch { dest: b_ret });
    link(&mut m, b_try2, b_ret);

    let e1 = add_exception_param(&mut m, b_catch1);
    emit_void(&mut m, b_catch1, Op::Throw { value: e1 });
    emit_void(&mut m, b_catch1, Op::Unreachable);
    add_try(&mut m, f, vec![b_try1], b_catch1, e1);

    let e2 = add_exception_param(&mut m, b_catch2);
    emit_void(&mut m, b_catch2, Op::Throw { value: e2 });
    emit_void(&mut m, b_catch2, Op::Unreachable);
    add_try(&mut m, f, vec![b_try2], b_catch2, e2);

    let done_v = load_number(&mut m, b_ret, 0.0);
    emit_void(
        &mut m,
        b_ret,
        Op::Return {
            value: Some(done_v),
        },
    );

    let t0 = std::time::Instant::now();
    let d = decompile_module(&m, &EmitOptions::default());
    let elapsed = t0.elapsed();
    assert!(
        !d.text.contains("hard-fallback")
            && d.text.contains("0.0")
            && d.text.contains("599.0")
            && d.stats.fallback_comments.is_empty(),
        "expected clean emission of all 600 wide siblings with zero fallbacks, got:\n{}",
        &d.text[..d.text.len().min(600)]
    );
    assert!(
        elapsed.as_secs() < 30,
        "600 wide siblings with 2 trailing Trys exceeded 30s sanity ceiling ({elapsed:?})"
    );
}

#[test]
fn stack_256k_520_deep_async_abrupt_sibling_throw_and_nested_ifs() {
    // 520-level deep nested `if` cascade inside an `Async` function's (#147)
    // abrupt `CmpOp::NotEq` (`GetResumeMode(g) != 1.0`) `then` arm followed by sibling
    // `throw resume;` — exercises `compute_abrupt_flow` (`O(N)` iterative bottom-up) +
    // `async_machine_fold` + `fold_with_params` + Stage-C emission at 520+ depth on a
    // 256 KiB stack!
    let mut m = mk_module();
    let f = add_func_kind(&mut m, "async_520_abrupt", FunctionKind::Async);
    let _this = add_param(&mut m, f);
    let p_prom = add_param(&mut m, f);
    let p_cond = add_param(&mut m, f);

    let b_entry = entry_of(&m, f);
    let b_throw = add_block(&mut m, f);
    let b_then_top = add_block(&mut m, f);

    let funcobj = emit(&mut m, b_entry, Op::AsyncFunctionEnter);
    let aw = emit(
        &mut m,
        b_entry,
        Op::AwaitUncaught {
            funcobj,
            value: p_prom,
        },
    );
    let _ = emit(
        &mut m,
        b_entry,
        Op::SuspendGenerator {
            genobj: funcobj,
            value: aw,
        },
    );
    let resumed = emit(&mut m, b_entry, Op::ResumeGenerator { genobj: funcobj });
    let mode = emit(&mut m, b_entry, Op::GetResumeMode { genobj: funcobj });
    let one = load_number(&mut m, b_entry, 1.0);
    let neq = emit(
        &mut m,
        b_entry,
        Op::Compare {
            op: CmpOp::NotEq,
            lhs: mode,
            rhs: one,
        },
    );
    let c_neq = emit(
        &mut m,
        b_entry,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: neq,
        },
    );
    emit_void(
        &mut m,
        b_entry,
        Op::CondBranch {
            cond: c_neq,
            true_dest: b_then_top,
            false_dest: b_throw,
        },
    );
    link(&mut m, b_entry, b_then_top);
    link(&mut m, b_entry, b_throw);

    emit_void(&mut m, b_throw, Op::Throw { value: resumed });
    emit_void(&mut m, b_throw, Op::Unreachable);

    let depth = 520usize;
    let mut cur = b_then_top;
    for level in 0..depth {
        let b_deep = add_block(&mut m, f);
        let b_early_ret = add_block(&mut m, f);
        let c = emit(
            &mut m,
            cur,
            Op::UnaryOp {
                op: UnOp::IsTrue,
                operand: p_cond,
            },
        );
        emit_void(
            &mut m,
            cur,
            Op::CondBranch {
                cond: c,
                true_dest: b_deep,
                false_dest: b_early_ret,
            },
        );
        link(&mut m, cur, b_deep);
        link(&mut m, cur, b_early_ret);

        let lv = load_number(&mut m, b_early_ret, level as f64);
        let r_early = emit(&mut m, b_early_ret, Op::AsyncResolve { funcobj, value: lv });
        emit_void(
            &mut m,
            b_early_ret,
            Op::Return {
                value: Some(r_early),
            },
        );
        cur = b_deep;
    }
    let r_leaf = emit(
        &mut m,
        cur,
        Op::AsyncResolve {
            funcobj,
            value: resumed,
        },
    );
    emit_void(
        &mut m,
        cur,
        Op::Return {
            value: Some(r_leaf),
        },
    );

    run_on_256k_stack("decompile-520-deep-async-abrupt-256k", || {
        let d = decompile_module(&m, &EmitOptions::default());
        assert_eq!(d.stats.folds.async_machine_sites, 1);
        assert_eq!(d.stats.folds.async_machine_bound, 1);
        assert_eq!(d.stats.folds.async_driver, depth + 1);
        assert!(
            !d.text.contains("ResumeGenerator") && !d.text.contains("GetResumeMode"),
            "expected 520-deep abrupt-then sibling-throw async site to fold on 256 KiB stack:\n{}",
            &d.text[..d.text.len().min(600)]
        );
    });
}

#[test]
fn stack_256k_5000_deep_nested_blocks_euler_spans_fold_linearly() {
    use erek_ir::{Catch, TryRegion};

    // 5,000-level nested `if (p_cond)` chain along the `then` spine (`else` returns early,
    // keeping CFG structuring O(D) with 10,000+ SNode sequences and 5,000+ distinct temps)
    // terminating in an innermost `try/finally` idiom at depth 5,000 (#147).
    // Under the old Theta(D^2) `Vec<usize>` ancestor-path copy/LCA table this required
    // hundreds of MiBs; Euler-tour interval indexing completes in O(|AST|) time & memory
    // on a 256 KiB thread stack.
    let mut m = mk_module();
    let f = add_func_kind(&mut m, "deep_5000_euler_blocks", FunctionKind::Function);
    let _this = add_param(&mut m, f);
    let p_cond = add_param(&mut m, f);
    let p_sink = add_param(&mut m, f);

    let depth = 5_000usize;
    let mut cur = entry_of(&m, f);
    for level in 0..depth {
        let b_deep = add_block(&mut m, f);
        let b_early = add_block(&mut m, f);
        let c = emit(
            &mut m,
            cur,
            Op::UnaryOp {
                op: UnOp::IsTrue,
                operand: p_cond,
            },
        );
        emit_void(
            &mut m,
            cur,
            Op::CondBranch {
                cond: c,
                true_dest: b_deep,
                false_dest: b_early,
            },
        );
        link(&mut m, cur, b_deep);
        link(&mut m, cur, b_early);

        let lv = load_number(&mut m, b_early, level as f64);
        let call_res = emit(
            &mut m,
            b_early,
            Op::Call {
                kind: CallKind::Dynamic,
                callee: p_sink,
                this: None,
                args: vec![lv],
            },
        );
        emit_void(
            &mut m,
            b_early,
            Op::Return {
                value: Some(call_res),
            },
        );
        cur = b_deep;
    }

    // Innermost depth-5,000 post-try `finally` (`err_phi !== Hole ? throw err_phi : return 42`):
    use erek_ir::consts::Const;
    let b_try = cur;
    let b_catch = add_block(&mut m, f);
    let b_join = add_block(&mut m, f);
    let b_rethrow = add_block(&mut m, f);
    let b_ret = add_block(&mut m, f);

    let v_work = load_number(&mut m, b_try, 5_000.0);
    let _ = emit(
        &mut m,
        b_try,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: p_sink,
            this: None,
            args: vec![v_work],
        },
    );
    let hole_try = load_const(&mut m, b_try, Const::Hole);
    emit_void(&mut m, b_try, Op::Branch { dest: b_join });
    link(&mut m, b_try, b_join);

    let exc = add_exception_param(&mut m, b_catch);
    emit_void(&mut m, b_catch, Op::Branch { dest: b_join });
    link(&mut m, b_catch, b_join);
    link_exc(&mut m, b_try, b_catch);

    let err_phi = emit(
        &mut m,
        b_join,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_try, hole_try),
                PhiInput::normal(b_catch, exc),
            ],
        },
    );
    let v_fin = load_number(&mut m, b_join, 9_999.0);
    let _ = emit(
        &mut m,
        b_join,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: p_sink,
            this: None,
            args: vec![v_fin],
        },
    );
    let hole_join = load_const(&mut m, b_join, Const::Hole);
    let has_err = emit(
        &mut m,
        b_join,
        Op::Compare {
            op: CmpOp::StrictNotEq,
            lhs: err_phi,
            rhs: hole_join,
        },
    );
    let cond_err = emit(
        &mut m,
        b_join,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: has_err,
        },
    );
    emit_void(
        &mut m,
        b_join,
        Op::CondBranch {
            cond: cond_err,
            true_dest: b_rethrow,
            false_dest: b_ret,
        },
    );
    link(&mut m, b_join, b_rethrow);
    link(&mut m, b_join, b_ret);

    emit_void(&mut m, b_rethrow, Op::Throw { value: err_phi });
    emit_void(&mut m, b_rethrow, Op::Unreachable);

    let v_ret = load_number(&mut m, b_ret, 42.0);
    emit_void(&mut m, b_ret, Op::Return { value: Some(v_ret) });

    m.func_mut(f).unwrap().try_regions.push(TryRegion {
        protected: vec![b_try],
        catches: vec![Catch {
            handler: b_catch,
            exception: exc,
            type_class: None,
        }],
    });

    run_on_256k_stack("decompile-5000-deep-euler-256k", || {
        let d = decompile_module(&m, &EmitOptions::default());
        assert_eq!(
            d.stats.folds.finally_fold, 1,
            "expected innermost depth-5,000 finally block to fold linearly on 256 KiB stack"
        );
        assert!(
            d.text.contains("finally {"),
            "expected emitted `finally` block at depth 5,000"
        );
    });
}

#[test]
fn stack_256k_and_linear_time_4000_deep_chained_and_diamond_exprs_with_capture_anchors() {
    use erek_decompile::try_decompile_module;

    // 1. 4,000-deep single-use nested binary + unary chain (`2,000` `Add` + `2,000` `LogicalNot`).
    let mut m_chain = mk_module();
    let f_chain = add_func_named(&mut m_chain, "deep_anchored_chain");
    let b_chain = entry_of(&m_chain, f_chain);
    let _this_c = add_param(&mut m_chain, f_chain);
    let p_c = add_param(&mut m_chain, f_chain);

    let mut cur = p_c;
    for i in 0..2_000 {
        let k = load_number(&mut m_chain, b_chain, (i % 7) as f64);
        cur = add(&mut m_chain, b_chain, cur, k);
        cur = emit(
            &mut m_chain,
            b_chain,
            Op::UnaryOp {
                op: UnOp::LogicalNot,
                operand: cur,
            },
        );
    }
    emit_void(&mut m_chain, b_chain, Op::Return { value: Some(cur) });

    // 2. 4,000-deep diamond-shared SSA expression chain (`v_{i+1} = v_i + v_i`).
    let mut m_diamond = mk_module();
    let f_diamond = add_func_named(&mut m_diamond, "deep_anchored_diamond");
    let b_diamond = entry_of(&m_diamond, f_diamond);
    let _this_d = add_param(&mut m_diamond, f_diamond);
    let p_d = add_param(&mut m_diamond, f_diamond);

    let mut dv = p_d;
    for _ in 0..4_000 {
        dv = add(&mut m_diamond, b_diamond, dv, dv);
    }
    emit_void(&mut m_diamond, b_diamond, Op::Return { value: Some(dv) });

    run_on_256k_stack("decompile-4k-anchors-256k", || {
        use std::collections::BTreeSet;

        let opts = EmitOptions {
            capture_anchors: true,
            ..EmitOptions::default()
        };
        let ceiling = std::time::Duration::from_secs(15);

        let t0 = std::time::Instant::now();
        let dec_chain = try_decompile_module(&m_chain, &opts).expect("4k chained anchor capture");
        let dt_chain = t0.elapsed();
        assert!(
            dt_chain < ceiling,
            "4,000-deep chained anchor capture exceeded 15s runaway ceiling ({dt_chain:?})"
        );
        assert!(dec_chain.text.contains("function deep_anchored_chain(p1)"));
        let chain_inst_ids: BTreeSet<_> = dec_chain
            .anchors
            .iter()
            .filter_map(|a| a.target.inst_id())
            .collect();
        // Deterministic O(N) anchor output: 1 Function header + 1 Return + 2,000 Add + 2,000 LogicalNot.
        assert_eq!(
            chain_inst_ids.len(),
            4_001,
            "expected 4,001 distinct anchored InstIds on 4,000-deep chain"
        );
        assert_eq!(
            dec_chain.anchors.len(),
            4_002,
            "expected exact 4,002 anchors (1 Function + 4,001 Instructions) with 0 duplicates"
        );

        let t1 = std::time::Instant::now();
        let dec_diamond =
            try_decompile_module(&m_diamond, &opts).expect("4k diamond anchor capture");
        let dt_diamond = t1.elapsed();
        assert!(
            dt_diamond < ceiling,
            "4,000-deep diamond anchor capture exceeded 15s runaway ceiling ({dt_diamond:?})"
        );
        assert!(
            dec_diamond
                .text
                .contains("function deep_anchored_diamond(p1)")
        );
        let diamond_inst_ids: BTreeSet<_> = dec_diamond
            .anchors
            .iter()
            .filter_map(|a| a.target.inst_id())
            .collect();
        // Deterministic O(N) anchor output: every one of the 4,000 Add insts + 1 Return inst is anchored,
        // with exact 4*N - 1 = 15,999 anchors (1 Function + 2 on `let v = p1 + p1` + 3,998*4 on
        // `let v_i = v_{i-1} + v_{i-1}` [Stmt + Add + 2 Temp refs] + 4 on `return v + v`).
        assert_eq!(
            diamond_inst_ids.len(),
            4_001,
            "expected 4,001 distinct anchored InstIds on 4,000-deep diamond chain"
        );
        assert_eq!(
            dec_diamond.anchors.len(),
            15_999,
            "expected exact 4*N - 1 = 15,999 deterministic linear anchors on 4,000-deep diamond chain"
        );
    });
}

#[test]
fn stack_256k_and_linear_time_64_level_static_interface_diamond_with_overlay() {
    use erek_decompile::PreparedDecompile;
    use erek_ir::consts::Const;
    use erek_ir::frame::FrameAbi;
    use erek_ir::function::{Block, DebugData, FunctionData, Inst, Value, ValueDef};
    use erek_ir::id::{BlockId, ClassId, FuncId, InstId, ValueId};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, FunctionKind, Modifiers, Signature, SourceLang,
    };
    use erek_ir::symbol::{FunctionSymbolOverride, SymbolOverlay, SymbolOverlayParts};
    use erek_ir::ty::{StaticTy, Ty};
    use std::sync::Arc;

    // Build a 64-level interface diamond under `Dialect::StaticArkTS`:
    // - `I0` (1 root interface)
    // - `I{k}a`, `I{k}b` for `k = 1..=64` (128 diamond interfaces; 2^64 distinct inheritance paths!)
    // - `LeafImpl` implementing `I64a` and `I64b` (1 concrete leaf class = 130 hierarchy types)
    // - `Lpkg/ETSGLOBAL;` calling `LeafImpl` methods under an active `SymbolOverlay`
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let i32_ty = Ty::Static(StaticTy::I32);

    let make_iface = |m: &mut Module, desc: &str, name: &str, parents: Vec<ClassId>| -> ClassId {
        let dsym = m.sym.intern(desc);
        let nsym = m.sym.intern(name);
        let cid = ClassId::new(m.classes.len() as u32);
        let mut cls = ClassData::new(dsym, nsym);
        cls.role = ClassRole::Normal;
        cls.source_lang = SourceLang::ArkTS;
        cls.modifiers = Modifiers::PUBLIC | Modifiers::INTERFACE | Modifiers::ABSTRACT;
        cls.interfaces = parents;
        m.classes.push(cls);
        cid
    };

    let add_iface_method = |m: &mut Module, cid: ClassId, raw_name: &str| -> FuncId {
        let fsym = m.sym.intern(raw_name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::with_dialect_and_modifiers(
            cid,
            fsym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::ABSTRACT,
        );
        fd.frame_abi = FrameAbi::for_static_arkts(false);
        let self_ty = Ty::Static(StaticTy::Reference(cid));
        fd.sig = Some(Signature {
            return_ty: Some(i32_ty.clone()),
            param_tys: vec![self_ty.clone(), i32_ty.clone()],
        });
        let p_this = m.sym.intern("this");
        let p_x = m.sym.intern("x");
        fd.debug = Some(DebugData {
            param_names: vec![p_this, p_x],
            ..DebugData::default()
        });
        for (idx, ty) in [self_ty, i32_ty.clone()].into_iter().enumerate() {
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(idx as u16),
                ty,
            });
            fd.params.push(vid);
        }
        m.functions.push(fd);
        m.classes[cid.index()].methods.push(fid);
        fid
    };

    let i0 = make_iface(&mut m, "Lpkg/I0;", "I0", vec![]);
    let mut iface_methods = vec![add_iface_method(&mut m, i0, "m_root")];

    let mut prev_a = i0;
    let mut prev_b = i0;
    for level in 1..=64usize {
        let parents = if level == 1 {
            vec![i0]
        } else {
            vec![prev_a, prev_b]
        };
        let desc_a = format!("Lpkg/I{level}a;");
        let name_a = format!("I{level}a");
        let cid_a = make_iface(&mut m, &desc_a, &name_a, parents.clone());
        iface_methods.push(add_iface_method(&mut m, cid_a, &format!("ma_{level}")));

        let desc_b = format!("Lpkg/I{level}b;");
        let name_b = format!("I{level}b");
        let cid_b = make_iface(&mut m, &desc_b, &name_b, parents);
        iface_methods.push(add_iface_method(&mut m, cid_b, &format!("mb_{level}")));

        prev_a = cid_a;
        prev_b = cid_b;
    }

    // Concrete `LeafImpl` implementing `I64a` and `I64b` (130th type in the diamond).
    let leaf_cid = {
        let dsym = m.sym.intern("Lpkg/LeafImpl;");
        let nsym = m.sym.intern("LeafImpl");
        let cid = ClassId::new(m.classes.len() as u32);
        let mut cls = ClassData::new(dsym, nsym);
        cls.role = ClassRole::Normal;
        cls.source_lang = SourceLang::ArkTS;
        cls.modifiers = Modifiers::PUBLIC;
        cls.interfaces = vec![prev_a, prev_b];
        m.classes.push(cls);
        cid
    };
    assert_eq!(
        m.classes.len(),
        130,
        "expected exact 130 classes/interfaces in 64-level diamond hierarchy"
    );

    let leaf_ty = Ty::Static(StaticTy::Reference(leaf_cid));
    let add_leaf_method = |m: &mut Module, raw_name: &str, cval: i32| -> FuncId {
        let fsym = m.sym.intern(raw_name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::with_dialect_and_modifiers(
            leaf_cid,
            fsym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC,
        );
        fd.frame_abi = FrameAbi::for_static_arkts(false);
        fd.sig = Some(Signature {
            return_ty: Some(i32_ty.clone()),
            param_tys: vec![leaf_ty.clone(), i32_ty.clone()],
        });
        let p_this = m.sym.intern("this");
        let p_x = m.sym.intern("x");
        fd.debug = Some(DebugData {
            param_names: vec![p_this, p_x],
            ..DebugData::default()
        });
        for (idx, ty) in [leaf_ty.clone(), i32_ty.clone()].into_iter().enumerate() {
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(idx as u16),
                ty,
            });
            fd.params.push(vid);
        }
        let bid = BlockId::new(m.blocks.len() as u32);
        let mut blk = Block::default();
        let k_cid = m.consts.push(Const::Int32(cval as u32));
        let k_vid = ValueId::new(m.values.len() as u32);
        let k_iid = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op: Op::LoadConst(k_cid),
            result: Some(k_vid),
            block: bid,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(k_iid),
            ty: i32_ty.clone(),
        });
        blk.insts.push(k_iid);
        let r_iid = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op: Op::Return { value: Some(k_vid) },
            result: None,
            block: bid,
            loc: None,
        });
        blk.insts.push(r_iid);
        m.blocks.push(blk);
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[leaf_cid.index()].methods.push(fid);
        fid
    };
    let leaf_m0 = add_leaf_method(&mut m, "leaf_a", 10);
    let leaf_m1 = add_leaf_method(&mut m, "leaf_b", 20);

    // `Lpkg/ETSGLOBAL;` entry calling both `LeafImpl` methods.
    let glob_cid = {
        let dsym = m.sym.intern("Lpkg/ETSGLOBAL;");
        let nsym = m.sym.intern("ETSGLOBAL");
        let cid = ClassId::new(m.classes.len() as u32);
        let mut cls = ClassData::new(dsym, nsym);
        cls.role = ClassRole::Global;
        cls.source_lang = SourceLang::ArkTS;
        cls.modifiers = Modifiers::PUBLIC;
        m.classes.push(cls);
        cid
    };
    {
        let fsym = m.sym.intern("runLeaf");
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::with_dialect_and_modifiers(
            glob_cid,
            fsym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::STATIC,
        );
        fd.frame_abi = FrameAbi::for_static_arkts(true);
        fd.sig = Some(Signature {
            return_ty: Some(i32_ty.clone()),
            param_tys: vec![leaf_ty.clone()],
        });
        let p_leaf = m.sym.intern("leaf");
        fd.debug = Some(DebugData {
            param_names: vec![p_leaf],
            ..DebugData::default()
        });
        let p_vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(0),
            ty: leaf_ty,
        });
        fd.params.push(p_vid);

        let bid = BlockId::new(m.blocks.len() as u32);
        let mut blk = Block::default();
        let c7 = m.consts.push(Const::Int32(7));
        let v7 = ValueId::new(m.values.len() as u32);
        let i7 = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op: Op::LoadConst(c7),
            result: Some(v7),
            block: bid,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(i7),
            ty: i32_ty.clone(),
        });
        blk.insts.push(i7);

        let v_call0 = ValueId::new(m.values.len() as u32);
        let i_call0 = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op: Op::CallVirt {
                callee: leaf_m0,
                receiver: p_vid,
                args: Box::new([v7]),
            },
            result: Some(v_call0),
            block: bid,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(i_call0),
            ty: i32_ty.clone(),
        });
        blk.insts.push(i_call0);

        let v_call1 = ValueId::new(m.values.len() as u32);
        let i_call1 = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op: Op::CallVirt {
                callee: leaf_m1,
                receiver: p_vid,
                args: Box::new([v_call0]),
            },
            result: Some(v_call1),
            block: bid,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(i_call1),
            ty: i32_ty.clone(),
        });
        blk.insts.push(i_call1);

        let i_ret = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op: Op::Return {
                value: Some(v_call1),
            },
            result: None,
            block: bid,
            loc: None,
        });
        blk.insts.push(i_ret);

        m.blocks.push(blk);
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[glob_cid.index()].methods.push(fid);
    }

    // Activate `SymbolOverlay` renaming every interface method across the 64-level
    // diamond AND colliding `leaf_m0` + `leaf_m1` onto `"evalStep"`.
    let mut fn_overrides = vec![FunctionSymbolOverride::default(); m.functions.len()];
    for (idx, &fid) in iface_methods.iter().enumerate() {
        fn_overrides[fid.index()] = FunctionSymbolOverride::new(None, Some(format!("step_{idx}")));
    }
    fn_overrides[leaf_m0.index()] = FunctionSymbolOverride::new(None, Some("evalStep".to_owned()));
    fn_overrides[leaf_m1.index()] = FunctionSymbolOverride::new(None, Some("evalStep".to_owned()));

    let overlay = Arc::new(SymbolOverlay::from_parts(SymbolOverlayParts {
        covered_classes: vec![true; m.classes.len()],
        functions: fn_overrides,
        ..SymbolOverlayParts::default()
    }));
    let arc_m = Arc::new(m);
    let opts = EmitOptions {
        symbol_overlay: Some(overlay),
        ..EmitOptions::default()
    };

    run_on_256k_stack("decompile-64-diamond-static-256k", move || {
        let ceiling = std::time::Duration::from_secs(15);
        let t0 = std::time::Instant::now();
        let prep = PreparedDecompile::from_arc(Arc::clone(&arc_m), &opts);
        let dec = prep
            .try_decompile_module(&arc_m, &opts)
            .expect("64-level static diamond decompile");
        let elapsed = t0.elapsed();

        assert!(
            elapsed < ceiling,
            "64-level interface diamond exceeded 15s ceiling ({elapsed:?})"
        );
        // Linear memory: 131 classes + 132 functions must stay well under 8 MiB
        // (exponential 2^64 expansion would have exhausted all RAM).
        assert!(
            prep.approx_heap_bytes() < 8 * 1024 * 1024,
            "expected linear heap footprint (< 8 MiB), got {} bytes",
            prep.approx_heap_bytes()
        );
        assert!(
            dec.text
                .contains("export class LeafImpl implements I64a, I64b")
                && dec.text.contains("evalStep(x: int): int")
                && dec.text.contains("evalStep$1(x: int): int")
                && dec.text.contains("leaf.evalStep(7)")
                && dec.text.contains("leaf.evalStep$1("),
            "unexpected 64-level diamond output:\n{}",
            dec.text
        );
        assert_eq!(dec.text, decompile_module(&arc_m, &opts).text);
    });
}

#[test]
fn stack_256k_and_near_linear_2048_level_comb_hierarchy_with_dup_field_overlay() {
    use erek_decompile::PreparedDecompile;
    use erek_ir::frame::FrameAbi;
    use erek_ir::function::{Block, DebugData, FunctionData, Inst, Value, ValueDef};
    use erek_ir::id::{BlockId, ClassId, FieldId, FuncId, InstId, ValueId};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, FieldData, FunctionKind, Modifiers, Signature, SourceLang,
    };
    use erek_ir::op::{StaticBinOp, StaticScalarTy};
    use erek_ir::symbol::{SymbolOverlay, SymbolOverlayParts};
    use erek_ir::ty::{StaticTy, Ty};
    use std::collections::BTreeMap;
    use std::sync::Arc;

    // 2,048-level comb hierarchy:
    // - Backbone `A_0 <- A_1 <- ... <- A_{2047}` (`ClassId(0..2048)`), each declaring
    //   a public field `f_i: int` (renamed to `"dup"` via `SymbolOverlay`) AND a
    //   public method `m_i(): int`.
    // - Leaf children `L_0 .. L_{2047}` (`ClassId(2048..4096)`) with `L_i <- A_i`,
    //   ensuring `remaining_children[A_i] > 0` when `A_{i+1}` runs!
    const LEVELS: usize = 2_048;
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let i32_ty = Ty::Static(StaticTy::I32);

    let mut backbone_cids = Vec::with_capacity(LEVELS);
    let mut backbone_methods = Vec::with_capacity(LEVELS);
    let mut prop_overrides = BTreeMap::new();

    for i in 0..LEVELS {
        let desc = format!("Lpkg/A{i};");
        let name = format!("A{i}");
        let dsym = m.sym.intern(&desc);
        let nsym = m.sym.intern(&name);
        let cid = ClassId::new(m.classes.len() as u32);
        let mut cls = ClassData::new(dsym, nsym);
        cls.role = ClassRole::Normal;
        cls.source_lang = SourceLang::ArkTS;
        cls.modifiers = Modifiers::PUBLIC | Modifiers::ABSTRACT;
        if i > 0 {
            cls.super_class = Some(backbone_cids[i - 1]);
        }
        let fname = format!("f_{i}");
        prop_overrides.insert(fname.clone(), "dup".to_owned());
        let fsym = m.sym.intern(&fname);
        cls.fields.push(FieldData {
            name: fsym,
            ty: i32_ty.clone(),
            modifiers: Modifiers::PUBLIC,
            initial_value: None,
            annotations: Vec::new(),
        });
        m.classes.push(cls);
        backbone_cids.push(cid);

        let mname = format!("m_{i}");
        let msym = m.sym.intern(&mname);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::with_dialect_and_modifiers(
            cid,
            msym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::ABSTRACT,
        );
        fd.frame_abi = FrameAbi::for_static_arkts(false);
        let self_ty = Ty::Static(StaticTy::Reference(cid));
        fd.sig = Some(Signature {
            return_ty: Some(i32_ty.clone()),
            param_tys: vec![self_ty.clone()],
        });
        let p_this = m.sym.intern("this");
        fd.debug = Some(DebugData {
            param_names: vec![p_this],
            ..DebugData::default()
        });
        let vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(0),
            ty: self_ty,
        });
        fd.params.push(vid);
        m.functions.push(fd);
        m.classes[cid.index()].methods.push(fid);
        backbone_methods.push(fid);
    }

    // Higher-`ClassId` leaf `L_i` extending `A_i` for every `i in 0..2048`.
    for (i, &parent_cid) in backbone_cids.iter().enumerate() {
        let desc = format!("Lpkg/L{i};");
        let name = format!("L{i}");
        let dsym = m.sym.intern(&desc);
        let nsym = m.sym.intern(&name);
        let mut cls = ClassData::new(dsym, nsym);
        cls.role = ClassRole::Normal;
        cls.source_lang = SourceLang::ArkTS;
        cls.modifiers = Modifiers::PUBLIC | Modifiers::ABSTRACT;
        cls.super_class = Some(parent_cid);
        let lfname = format!("lf_{i}");
        prop_overrides.insert(lfname.clone(), "dup".to_owned());
        let lfsym = m.sym.intern(&lfname);
        cls.fields.push(FieldData {
            name: lfsym,
            ty: i32_ty.clone(),
            modifiers: Modifiers::PUBLIC,
            initial_value: None,
            annotations: Vec::new(),
        });
        m.classes.push(cls);
    }

    // `Lpkg/ETSGLOBAL;` reading `x.dup`, `x.dup$2047`, and `x.m_2047()` on `A2047`.
    let deepest_cid = backbone_cids[LEVELS - 1];
    let deepest_ty = Ty::Static(StaticTy::Reference(deepest_cid));
    let glob_cid = {
        let dsym = m.sym.intern("Lpkg/ETSGLOBAL;");
        let nsym = m.sym.intern("ETSGLOBAL");
        let cid = ClassId::new(m.classes.len() as u32);
        let mut cls = ClassData::new(dsym, nsym);
        cls.role = ClassRole::Global;
        cls.source_lang = SourceLang::ArkTS;
        cls.modifiers = Modifiers::PUBLIC;
        m.classes.push(cls);
        cid
    };
    {
        let fsym = m.sym.intern("readComb");
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::with_dialect_and_modifiers(
            glob_cid,
            fsym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::STATIC,
        );
        fd.frame_abi = FrameAbi::for_static_arkts(true);
        fd.sig = Some(Signature {
            return_ty: Some(i32_ty.clone()),
            param_tys: vec![deepest_ty.clone()],
        });
        let p_x = m.sym.intern("x");
        fd.debug = Some(DebugData {
            param_names: vec![p_x],
            ..DebugData::default()
        });
        let p_vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(0),
            ty: deepest_ty,
        });
        fd.params.push(p_vid);

        let bid = BlockId::new(m.blocks.len() as u32);
        let mut blk = Block::default();
        let push_inst = |m: &mut Module, blk: &mut Block, op: Op, ty: Ty| -> ValueId {
            let vid = ValueId::new(m.values.len() as u32);
            let iid = InstId::new(m.insts.len() as u32);
            m.insts.push(Inst {
                op,
                result: Some(vid),
                block: bid,
                loc: None,
            });
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty,
            });
            blk.insts.push(iid);
            vid
        };
        let v_f0 = push_inst(
            &mut m,
            &mut blk,
            Op::LoadField {
                obj: p_vid,
                class: backbone_cids[0],
                field: FieldId::new(0),
            },
            i32_ty.clone(),
        );
        let v_flast = push_inst(
            &mut m,
            &mut blk,
            Op::LoadField {
                obj: p_vid,
                class: deepest_cid,
                field: FieldId::new(0),
            },
            i32_ty.clone(),
        );
        let v_sum0 = push_inst(
            &mut m,
            &mut blk,
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: v_f0,
                rhs: v_flast,
            },
            i32_ty.clone(),
        );
        let v_mcall = push_inst(
            &mut m,
            &mut blk,
            Op::CallVirt {
                callee: backbone_methods[LEVELS - 1],
                receiver: p_vid,
                args: Box::new([]),
            },
            i32_ty.clone(),
        );
        let v_tot = push_inst(
            &mut m,
            &mut blk,
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: v_sum0,
                rhs: v_mcall,
            },
            i32_ty,
        );
        let ret_iid = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op: Op::Return { value: Some(v_tot) },
            result: None,
            block: bid,
            loc: None,
        });
        blk.insts.push(ret_iid);
        m.blocks.push(blk);
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[glob_cid.index()].methods.push(fid);
    }

    let overlay = Arc::new(SymbolOverlay::from_parts(SymbolOverlayParts {
        covered_classes: vec![true; m.classes.len()],
        properties: prop_overrides,
        ..SymbolOverlayParts::default()
    }));
    let arc_m = Arc::new(m);
    let opts = EmitOptions {
        symbol_overlay: Some(overlay),
        ..EmitOptions::default()
    };

    run_on_256k_stack("decompile-2048-comb-static-256k", move || {
        let ceiling = std::time::Duration::from_secs(15);
        let t0 = std::time::Instant::now();
        let prep = PreparedDecompile::from_arc(Arc::clone(&arc_m), &opts);
        let arena_nodes = prep.static_inheritance_arena_nodes();
        let dec = prep
            .try_decompile_module(&arc_m, &opts)
            .expect("2,048-level comb hierarchy decompile");
        let elapsed = t0.elapsed();

        assert!(
            elapsed < ceiling,
            "2,048-level comb hierarchy exceeded 15s ceiling ({elapsed:?})"
        );
        // `O(D log D)` persistent AVL path-copy bound (vs `Θ(D²)` > 4,196,000 cloned entries):
        assert!(
            arena_nodes > 0 && arena_nodes <= 300_000,
            "expected O(D log D) persistent arena node count (<= 300,000), got {arena_nodes}"
        );
        assert!(
            dec.text.contains("export abstract class A0 {\n  dup: int;")
                && dec
                    .text
                    .contains("export abstract class A1 extends A0 {\n  dup$1: int;")
                && dec
                    .text
                    .contains("export abstract class A2047 extends A2046 {\n  dup$2047: int;")
                && dec
                    .text
                    .contains("export abstract class L2047 extends A2047 {\n  dup$2048: int;")
                && dec.text.contains("= x.dup + x.dup$2047;")
                && dec.text.contains("= x.m_2047();"),
            "unexpected 2,048-level comb output:\n{}",
            &dec.text[dec.text.len().saturating_sub(1200)..]
        );
    });
}

#[test]
fn stack_256k_and_near_linear_1024_level_stacked_interface_diamond_hierarchy() {
    use erek_decompile::PreparedDecompile;
    use erek_ir::frame::FrameAbi;
    use erek_ir::function::{DebugData, FunctionData, Value, ValueDef};
    use erek_ir::id::{ClassId, FuncId, ValueId};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, FieldData, FunctionKind, Modifiers, Signature, SourceLang,
    };
    use erek_ir::symbol::{SymbolOverlay, SymbolOverlayParts};
    use erek_ir::ty::{StaticTy, Ty};
    use std::collections::BTreeMap;
    use std::sync::Arc;

    // 1,024-level stacked interface diamond (`I_k -> (A_k, B_k) -> I_{k+1}` for `k = 0..1024`)
    // where EVERY diamond level introduces distinct public methods AND distinct public
    // interface properties (`%%property-*`).
    const LEVELS: usize = 1_024;
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let i32_ty = Ty::Static(StaticTy::I32);

    let add_iface_with_prop_and_method = |m: &mut Module,
                                          desc: &str,
                                          name: &str,
                                          parents: Vec<ClassId>,
                                          prop_raw: &str,
                                          meth_raw: &str|
     -> ClassId {
        let dsym = m.sym.intern(desc);
        let nsym = m.sym.intern(name);
        let cid = ClassId::new(m.classes.len() as u32);
        let mut cls = ClassData::new(dsym, nsym);
        cls.role = ClassRole::Normal;
        cls.source_lang = SourceLang::ArkTS;
        cls.modifiers = Modifiers::PUBLIC | Modifiers::INTERFACE | Modifiers::ABSTRACT;
        cls.interfaces = parents;
        let psym = m.sym.intern(prop_raw);
        cls.fields.push(FieldData {
            name: psym,
            ty: i32_ty.clone(),
            modifiers: Modifiers::PUBLIC,
            initial_value: None,
            annotations: Vec::new(),
        });
        m.classes.push(cls);

        let msym = m.sym.intern(meth_raw);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::with_dialect_and_modifiers(
            cid,
            msym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::ABSTRACT,
        );
        fd.frame_abi = FrameAbi::for_static_arkts(false);
        let self_ty = Ty::Static(StaticTy::Reference(cid));
        fd.sig = Some(Signature {
            return_ty: Some(i32_ty.clone()),
            param_tys: vec![self_ty.clone()],
        });
        let p_this = m.sym.intern("this");
        fd.debug = Some(DebugData {
            param_names: vec![p_this],
            ..DebugData::default()
        });
        let vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(0),
            ty: self_ty,
        });
        fd.params.push(vid);
        m.functions.push(fd);
        m.classes[cid.index()].methods.push(fid);
        cid
    };

    let mut cur_hub = add_iface_with_prop_and_method(
        &mut m,
        "Lpkg/Hub0;",
        "Hub0",
        Vec::new(),
        "%%property-ph_0",
        "mh_0",
    );
    for k in 0..LEVELS {
        let a_cid = add_iface_with_prop_and_method(
            &mut m,
            &format!("Lpkg/BrA{k};"),
            &format!("BrA{k}"),
            vec![cur_hub],
            &format!("%%property-pa_{k}"),
            &format!("ma_{k}"),
        );
        let b_cid = add_iface_with_prop_and_method(
            &mut m,
            &format!("Lpkg/BrB{k};"),
            &format!("BrB{k}"),
            vec![cur_hub],
            &format!("%%property-pb_{k}"),
            &format!("mb_{k}"),
        );
        let next_idx = k + 1;
        cur_hub = add_iface_with_prop_and_method(
            &mut m,
            &format!("Lpkg/Hub{next_idx};"),
            &format!("Hub{next_idx}"),
            vec![a_cid, b_cid],
            &format!("%%property-ph_{next_idx}"),
            &format!("mh_{next_idx}"),
        );
    }

    let overlay = Arc::new(SymbolOverlay::from_parts(SymbolOverlayParts {
        covered_classes: vec![true; m.classes.len()],
        properties: BTreeMap::from([("ph_0".to_owned(), "hubRootProp".to_owned())]),
        ..SymbolOverlayParts::default()
    }));
    let arc_m = Arc::new(m);
    let opts = EmitOptions {
        symbol_overlay: Some(overlay),
        ..EmitOptions::default()
    };

    run_on_256k_stack("decompile-1024-stacked-diamond-256k", move || {
        let ceiling = std::time::Duration::from_secs(15);
        let t0 = std::time::Instant::now();
        let prep = PreparedDecompile::from_arc(Arc::clone(&arc_m), &opts);
        let arena_nodes = prep.static_inheritance_arena_nodes();
        let dec = prep
            .try_decompile_module(&arc_m, &opts)
            .expect("1,024-level stacked interface diamond decompile");
        let elapsed = t0.elapsed();

        assert!(
            elapsed < ceiling,
            "1,024-level stacked diamond exceeded 15s ceiling ({elapsed:?})"
        );
        // Shared-subtree short-circuiting (`a == b`) keeps diamond unions at `O(D log D)`
        // nodes instead of `Θ(D²)` (> 3,100,000 entries across 1,024 merges of 6,146 members):
        assert!(
            arena_nodes > 0 && arena_nodes <= 500_000,
            "expected O(D log D) persistent arena node count (<= 500,000), got {arena_nodes}"
        );
        assert!(
            dec.text.contains("export interface Hub0 {\n  hubRootProp: int;\n  mh_0(): int;\n}")
                && dec.text.contains(
                    "export interface Hub1024 extends BrA1023, BrB1023 {\n  ph_1024: int;\n  mh_1024(): int;\n}"
                ),
            "unexpected 1,024-level stacked diamond output:\n{}",
            &dec.text[dec.text.len().saturating_sub(800)..]
        );
    });
}

#[test]
fn stack_256k_and_order_statistic_suffix_resolution_on_direct_dollar_suffixed_ancestor_members() {
    use erek_decompile::PreparedDecompile;
    use erek_ir::frame::FrameAbi;
    use erek_ir::function::{Block, DebugData, FunctionData, Inst, Value, ValueDef};
    use erek_ir::id::{BlockId, ClassId, FieldId, FuncId, InstId, ValueId};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, FieldData, FunctionKind, Modifiers, Signature, SourceLang,
    };
    use erek_ir::op::{Op, StaticBinOp, StaticScalarTy};
    use erek_ir::symbol::{SymbolOverlay, SymbolOverlayParts};
    use erek_ir::ty::{StaticTy, Ty};
    use std::collections::BTreeMap;
    use std::sync::Arc;

    // Hole-skipping collision-suffix jump regression:
    // Parent class `P` directly declares `1,024` distinct public fields literally
    // named `"dup"`, `"dup$2"`, `"dup$3"`, ..., `"dup$1024"` (no local collision in
    // `P`, and a deliberate hole at `"dup$1"`!), plus `"nested$1"` and `"nested$1$1"`.
    // `1,024` sibling subclasses `S_0 .. S_{1023}` each extend `P` and declare two
    // fields renamed by `SymbolOverlay` to `"dup"` (filling `"dup$1"` and jumping in
    // `O(log² N)` directly to `"dup$1025"` with zero linear probing), plus one field
    // renamed to `"nested$1"` (taking `"nested$1$2"`).
    const SIBLINGS: usize = 1_024;
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let i32_ty = Ty::Static(StaticTy::I32);

    let glob_cid = {
        let dsym = m.sym.intern("Lpkg/ETSGLOBAL;");
        let nsym = m.sym.intern("ETSGLOBAL");
        let cid = ClassId::new(m.classes.len() as u32);
        let mut cls = ClassData::new(dsym, nsym);
        cls.role = ClassRole::Global;
        cls.source_lang = SourceLang::ArkTS;
        cls.modifiers = Modifiers::PUBLIC;
        m.classes.push(cls);
        cid
    };

    let p_cid = {
        let dsym = m.sym.intern("Lpkg/P;");
        let nsym = m.sym.intern("P");
        let cid = ClassId::new(m.classes.len() as u32);
        let mut cls = ClassData::new(dsym, nsym);
        cls.role = ClassRole::Normal;
        cls.source_lang = SourceLang::ArkTS;
        cls.modifiers = Modifiers::PUBLIC | Modifiers::ABSTRACT;

        let f0 = m.sym.intern("dup");
        cls.fields.push(FieldData {
            name: f0,
            ty: i32_ty.clone(),
            modifiers: Modifiers::PUBLIC,
            initial_value: None,
            annotations: Vec::new(),
        });
        for k in 2..=SIBLINGS {
            let fsym = m.sym.intern(&format!("dup${k}"));
            cls.fields.push(FieldData {
                name: fsym,
                ty: i32_ty.clone(),
                modifiers: Modifiers::PUBLIC,
                initial_value: None,
                annotations: Vec::new(),
            });
        }
        for nested in ["nested$1", "nested$1$1"] {
            let fsym = m.sym.intern(nested);
            cls.fields.push(FieldData {
                name: fsym,
                ty: i32_ty.clone(),
                modifiers: Modifiers::PUBLIC,
                initial_value: None,
                annotations: Vec::new(),
            });
        }
        m.classes.push(cls);
        cid
    };

    let mut prop_overrides: BTreeMap<String, String> = BTreeMap::new();
    let mut last_sub_cid = p_cid;
    for i in 0..SIBLINGS {
        let dsym = m.sym.intern(&format!("Lpkg/S_{i};"));
        let nsym = m.sym.intern(&format!("S_{i}"));
        let cid = ClassId::new(m.classes.len() as u32);
        let mut cls = ClassData::new(dsym, nsym);
        cls.role = ClassRole::Normal;
        cls.source_lang = SourceLang::ArkTS;
        cls.modifiers = Modifiers::PUBLIC | Modifiers::ABSTRACT;
        cls.super_class = Some(p_cid);

        let raw_a = format!("sa_{i}");
        let raw_b = format!("sb_{i}");
        let raw_n = format!("sn_{i}");
        for raw in [&raw_a, &raw_b, &raw_n] {
            let fsym = m.sym.intern(raw);
            cls.fields.push(FieldData {
                name: fsym,
                ty: i32_ty.clone(),
                modifiers: Modifiers::PUBLIC,
                initial_value: None,
                annotations: Vec::new(),
            });
        }
        prop_overrides.insert(raw_a, "dup".to_owned());
        prop_overrides.insert(raw_b, "dup".to_owned());
        prop_overrides.insert(raw_n, "nested$1".to_owned());

        m.classes.push(cls);
        last_sub_cid = cid;
    }

    // Top-level reader `probe(x: S_1023): int` loading `dup`, `dup$1024`,
    // `dup$1`, `dup$1025`, and `nested$1$2`.
    {
        let sub_ty = Ty::Static(StaticTy::Reference(last_sub_cid));
        let fsym = m.sym.intern("probe");
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::with_dialect_and_modifiers(
            glob_cid,
            fsym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::STATIC,
        );
        fd.frame_abi = FrameAbi::for_static_arkts(true);
        fd.sig = Some(Signature {
            return_ty: Some(i32_ty.clone()),
            param_tys: vec![sub_ty.clone()],
        });
        let px = m.sym.intern("x");
        fd.debug = Some(DebugData {
            param_names: vec![px],
            ..DebugData::default()
        });
        let p_vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(0),
            ty: sub_ty,
        });
        fd.params.push(p_vid);

        let bid = BlockId::new(m.blocks.len() as u32);
        let mut blk = Block::default();
        let push_inst = |m: &mut Module, blk: &mut Block, op: Op, ty: Ty| -> ValueId {
            let vid = ValueId::new(m.values.len() as u32);
            let iid = InstId::new(m.insts.len() as u32);
            m.insts.push(Inst {
                op,
                result: Some(vid),
                block: bid,
                loc: None,
            });
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty,
            });
            blk.insts.push(iid);
            vid
        };
        let v_p0 = push_inst(
            &mut m,
            &mut blk,
            Op::LoadField {
                obj: p_vid,
                class: p_cid,
                field: FieldId::new(0),
            },
            i32_ty.clone(),
        );
        let v_p1024 = push_inst(
            &mut m,
            &mut blk,
            Op::LoadField {
                obj: p_vid,
                class: p_cid,
                field: FieldId::new((SIBLINGS - 1) as u32),
            },
            i32_ty.clone(),
        );
        let v_s_hole = push_inst(
            &mut m,
            &mut blk,
            Op::LoadField {
                obj: p_vid,
                class: last_sub_cid,
                field: FieldId::new(0),
            },
            i32_ty.clone(),
        );
        let v_s_jump = push_inst(
            &mut m,
            &mut blk,
            Op::LoadField {
                obj: p_vid,
                class: last_sub_cid,
                field: FieldId::new(1),
            },
            i32_ty.clone(),
        );
        let v_s_nested = push_inst(
            &mut m,
            &mut blk,
            Op::LoadField {
                obj: p_vid,
                class: last_sub_cid,
                field: FieldId::new(2),
            },
            i32_ty.clone(),
        );
        let mut acc = v_p0;
        for term in [v_p1024, v_s_hole, v_s_jump, v_s_nested] {
            acc = push_inst(
                &mut m,
                &mut blk,
                Op::StaticBinary {
                    op: StaticBinOp::Add,
                    ty: StaticScalarTy::I32,
                    lhs: acc,
                    rhs: term,
                },
                i32_ty.clone(),
            );
        }
        let ret_iid = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op: Op::Return { value: Some(acc) },
            result: None,
            block: bid,
            loc: None,
        });
        blk.insts.push(ret_iid);
        m.blocks.push(blk);
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[glob_cid.index()].methods.push(fid);
    }

    let overlay = Arc::new(SymbolOverlay::from_parts(SymbolOverlayParts {
        covered_classes: vec![true; m.classes.len()],
        properties: prop_overrides,
        ..SymbolOverlayParts::default()
    }));
    let arc_m = Arc::new(m);
    let opts = EmitOptions {
        symbol_overlay: Some(overlay),
        ..EmitOptions::default()
    };

    run_on_256k_stack("decompile-1024-direct-dollar-siblings-256k", move || {
        let ceiling = std::time::Duration::from_secs(10);
        let t0 = std::time::Instant::now();
        let prep = PreparedDecompile::from_arc(Arc::clone(&arc_m), &opts);
        let arena_nodes = prep.static_inheritance_arena_nodes();
        let dec = prep
            .try_decompile_module(&arc_m, &opts)
            .expect("1,024 sibling subclasses over direct dup$2..dup$1024 parent");
        let elapsed = t0.elapsed();

        assert!(
            elapsed < ceiling,
            "order-statistic suffix resolution exceeded 10s ceiling ({elapsed:?})"
        );
        // Leaf subclasses `S_0..S_1023` truncate their scratch `cur_used_root`
        // insertions back to `P`'s checkpoint, retaining only `P`'s ~22k path-copied
        // insertion nodes:
        assert!(
            arena_nodes > 0 && arena_nodes <= 50_000,
            "expected compact persistent arena node count (<= 50,000), got {arena_nodes}"
        );
        assert!(
            dec.text
                .contains("export abstract class P {\n  dup: int;\n  dup$2: int;")
                && dec.text.contains("  dup$1024: int;\n  nested$1: int;\n  nested$1$1: int;\n}")
                && dec.text.contains(
                    "export abstract class S_0 extends P {\n  dup$1: int;\n  dup$1025: int;\n  nested$1$2: int;\n}"
                )
                && dec.text.contains(
                    "export abstract class S_1023 extends P {\n  dup$1: int;\n  dup$1025: int;\n  nested$1$2: int;\n}"
                )
                && dec.text.contains("x.dup + x.dup$1024")
                && dec.text.contains("x.dup$1")
                && dec.text.contains("x.dup$1025")
                && dec.text.contains("x.nested$1$2"),
            "unexpected direct dollar-suffix sibling hierarchy output:\n{}",
            &dec.text[dec.text.len().saturating_sub(1000)..]
        );
    });
}
