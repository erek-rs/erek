//! Golden generator/async driver-fold tests (d-P11, R4): the es2abc generator state machine
//! (`CreateGenerator` + entry `SuspendGenerator(undefined)` + per-yield
//! `CreateIterResultObj(v, false)` + the `ResumeGenerator`/
//! `GetResumeMode` completion pair + the `mode == RETURN → return` /
//! `mode == THROW → throw` dispatch) folds back into a plain
//! `function*` body.
//!
//! Vendor lowering model: es2panda
//! `compiler/function/generatorFunctionBuilder.cpp` (`Prepare`/`Yield`/
//! `CleanUp`) + `compiler/function/functionBuilder.cpp`
//! (`SuspendResumeExecution`, `resumeGenerator`, `HandleCompletion`);
//! runtime mode enum `ecmascript/js_generator_object.h`
//! `GeneratorResumeMode { RETURN=0, THROW=1, NEXT=2 }`.
//!
//! Shapes covered: the baseline/debug-info profile form (inline
//! immediates), the optimized profile form (mode immediates
//! materialized as shared const temps), a used resumption value
//! (`x = yield v`), a yield inside a loop, the entry-gate bail (a
//! malformed entry dispatch keeps ALL machinery as documented
//! fallbacks), and the async driver fold (N68/G6: the modern
//! `asyncfunction*` bytecodes carry the value in the accumulator —
//! the lift now models it, and the resolve/reject completion pair
//! folds to `return`/`throw`).
//!
//! The expected strings are STABLE emission forms — reviewed,
//! hand-written expectations, not snapshots.

use crate::common;
use erek_decompile::emit::{EmitOptions, decompile_module};
use erek_ir::module::FunctionKind;
use erek_ir::op::{BinOp, CmpOp, UnOp};
use erek_ir::{BlockId, Const, FuncId, Module, Op, ValueId};

use common::*;

/// Decompile and strip the two-line header comment.
fn decompiled(m: &Module) -> String {
    let d = decompile_module(m, &EmitOptions::default());
    let mut lines: Vec<&str> = d.text.lines().collect();
    assert!(lines.len() >= 2, "header missing:\n{}", d.text);
    let mut out = lines.split_off(2).join("\n");
    if !out.is_empty() {
        out.push('\n');
    }
    out
}

/// The pieces every es2abc generator function shares.
struct GenScaffold {
    genobj: ValueId,
    handler: BlockId,
    protected: Vec<BlockId>,
}

/// Begin a generator function: the funcobj hidden param, the
/// `CreateGenerator` temp, and the catch-all rethrow handler
/// (`GeneratorFunctionBuilder::CleanUp`). Call [`finish_gen`] after
/// building the body blocks.
fn begin_gen(m: &mut Module, name: &str) -> (FuncId, BlockId, GenScaffold) {
    let f = add_func_kind(m, name, FunctionKind::Generator);
    let entry = entry_of(m, f);
    let funcobj = add_param(m, f);
    let genobj = emit(m, entry, Op::CreateGenerator { func: funcobj });
    let handler = add_block(m, f);
    (
        f,
        entry,
        GenScaffold {
            genobj,
            handler,
            protected: Vec::new(),
        },
    )
}

/// Wire the catch-all rethrow try region over the body blocks.
fn finish_gen(m: &mut Module, f: FuncId, sc: &GenScaffold) {
    let exc = add_exception_param(m, sc.handler);
    emit_void(m, sc.handler, Op::Throw { value: exc });
    let mut protected = sc.protected.clone();
    // The handler itself is not protected.
    protected.retain(|b| *b != sc.handler);
    add_try(m, f, protected, sc.handler, exc);
}

/// The entry protocol suspend (`Prepare`): `SuspendGenerator(genobj,
/// undefined)` + the completion pair; returns (resume, mode).
fn entry_suspend(m: &mut Module, b: BlockId, sc: &GenScaffold) -> (ValueId, ValueId) {
    let undef = load_const(m, b, Const::Undefined);
    emit(
        m,
        b,
        Op::SuspendGenerator {
            genobj: sc.genobj,
            value: undef,
        },
    );
    let resume = emit(m, b, Op::ResumeGenerator { genobj: sc.genobj });
    let mode = emit(m, b, Op::GetResumeMode { genobj: sc.genobj });
    (resume, mode)
}

/// A real yield point (`Yield`): `CreateIterResultObject(v, false)` +
/// suspend + the completion pair; returns (resume, mode).
fn yield_point(m: &mut Module, b: BlockId, sc: &GenScaffold, v: ValueId) -> (ValueId, ValueId) {
    let f = load_const(m, b, Const::Bool(false));
    let iro = emit(m, b, Op::CreateIterResultObj { value: v, done: f });
    emit(
        m,
        b,
        Op::SuspendGenerator {
            genobj: sc.genobj,
            value: iro,
        },
    );
    let resume = emit(m, b, Op::ResumeGenerator { genobj: sc.genobj });
    let mode = emit(m, b, Op::GetResumeMode { genobj: sc.genobj });
    (resume, mode)
}

/// The `HandleCompletion` dispatch on `mode` with inline immediates
/// (the baseline/debug-info profile shape): allocates the two case-arm
/// blocks (return-resume / throw-resume) and returns the continuation
/// block. `zero`/`one` are loaded fresh in the test block.
fn dispatch_inline(
    m: &mut Module,
    f: FuncId,
    sc: &mut GenScaffold,
    b: BlockId,
    mode: ValueId,
    resume: ValueId,
) -> BlockId {
    let cont = add_block(m, f);
    let ret_b = add_block(m, f);
    let throw_b = add_block(m, f);
    let mid = add_block(m, f);

    let zero = load_number(m, b, 0.0);
    let eq0 = emit(
        m,
        b,
        Op::Compare {
            op: CmpOp::Eq,
            lhs: mode,
            rhs: zero,
        },
    );
    let t0 = emit(
        m,
        b,
        Op::UnaryOp {
            op: UnOp::IsFalse,
            operand: eq0,
        },
    );
    emit_void(
        m,
        b,
        Op::CondBranch {
            cond: t0,
            true_dest: mid,
            false_dest: ret_b,
        },
    );
    let one = load_number(m, mid, 1.0);
    let eq1 = emit(
        m,
        mid,
        Op::Compare {
            op: CmpOp::Eq,
            lhs: mode,
            rhs: one,
        },
    );
    let t1 = emit(
        m,
        mid,
        Op::UnaryOp {
            op: UnOp::IsFalse,
            operand: eq1,
        },
    );
    emit_void(
        m,
        mid,
        Op::CondBranch {
            cond: t1,
            true_dest: cont,
            false_dest: throw_b,
        },
    );
    emit_void(
        m,
        ret_b,
        Op::Return {
            value: Some(resume),
        },
    );
    emit_void(m, throw_b, Op::Throw { value: resume });
    emit_void(m, throw_b, Op::Unreachable);

    link(m, b, mid);
    link(m, b, ret_b);
    link(m, mid, cont);
    link(m, mid, throw_b);
    sc.protected.extend([b, mid, ret_b, throw_b]);
    cont
}

/// g01 — the plain generator, baseline shape (inline immediates):
/// `function* seq() { yield 2; yield 3; return 4; }`.
#[test]
fn g01_plain_generator_inline_immediates() {
    let mut m = mk_module();
    let (f, entry, mut sc) = begin_gen(&mut m, "seq");
    sc.protected.push(entry);

    let (r0, m0) = entry_suspend(&mut m, entry, &sc);
    let b1 = dispatch_inline(&mut m, f, &mut sc, entry, m0, r0);

    let two = load_number(&mut m, b1, 2.0);
    let (r1, m1) = yield_point(&mut m, b1, &sc, two);
    let b2 = dispatch_inline(&mut m, f, &mut sc, b1, m1, r1);

    let three = load_number(&mut m, b2, 3.0);
    let (r2, m2) = yield_point(&mut m, b2, &sc, three);
    let b3 = dispatch_inline(&mut m, f, &mut sc, b2, m2, r2);

    let four = load_number(&mut m, b3, 4.0);
    emit_void(&mut m, b3, Op::Return { value: Some(four) });
    sc.protected.push(b3);
    finish_gen(&mut m, f, &sc);

    let text = decompiled(&m);
    expect(
        &text,
        "function* seq() {\n  /* rethrow-only try/catch dissolved (semantic no-op) */\n  yield 2.0;\n  yield 3.0;\n  return 4.0;\n}\n",
    );
}

/// The `HandleCompletion` dispatch with shared immediate temps (the
/// optimized profile shape): `zero` (and optionally `one`) are loaded
/// once by the caller and reused across dispatches; returns the
/// continuation block and the `one` temp in use.
#[allow(
    clippy::too_many_arguments,
    reason = "generator test builder helper binds IR scaffold, block, mode, resume, and shared immediates"
)]
fn dispatch_shared(
    m: &mut Module,
    f: FuncId,
    sc: &mut GenScaffold,
    b: BlockId,
    mode: ValueId,
    resume: ValueId,
    zero: ValueId,
    one: Option<ValueId>,
) -> (BlockId, ValueId) {
    let cont = add_block(m, f);
    let ret_b = add_block(m, f);
    let throw_b = add_block(m, f);
    let mid = add_block(m, f);
    let eq0 = emit(
        m,
        b,
        Op::Compare {
            op: CmpOp::Eq,
            lhs: mode,
            rhs: zero,
        },
    );
    let t0 = emit(
        m,
        b,
        Op::UnaryOp {
            op: UnOp::IsFalse,
            operand: eq0,
        },
    );
    emit_void(
        m,
        b,
        Op::CondBranch {
            cond: t0,
            true_dest: mid,
            false_dest: ret_b,
        },
    );
    let one = one.unwrap_or_else(|| load_number(m, mid, 1.0));
    let eq1 = emit(
        m,
        mid,
        Op::Compare {
            op: CmpOp::Eq,
            lhs: mode,
            rhs: one,
        },
    );
    let t1 = emit(
        m,
        mid,
        Op::UnaryOp {
            op: UnOp::IsFalse,
            operand: eq1,
        },
    );
    emit_void(
        m,
        mid,
        Op::CondBranch {
            cond: t1,
            true_dest: cont,
            false_dest: throw_b,
        },
    );
    emit_void(
        m,
        ret_b,
        Op::Return {
            value: Some(resume),
        },
    );
    emit_void(m, throw_b, Op::Throw { value: resume });
    emit_void(m, throw_b, Op::Unreachable);
    link(m, b, mid);
    link(m, b, ret_b);
    link(m, mid, cont);
    link(m, mid, throw_b);
    sc.protected.extend([b, mid, ret_b, throw_b]);
    (cont, one)
}

/// g02 — the optimized profile shape: the mode immediates are
/// materialized ONCE as shared const temps (a const-env + dead-sweep
/// exercise).
#[test]
fn g02_generator_shared_mode_consts() {
    let mut m = mk_module();
    let (f, entry, mut sc) = begin_gen(&mut m, "seq");
    sc.protected.push(entry);

    // Shared immediates: zero in the entry block, one in the first
    // dispatch's mid block (the optimized profile's placement).
    let zero = load_number(&mut m, entry, 0.0);

    let (r0, m0) = entry_suspend(&mut m, entry, &sc);
    let (b1, one) = dispatch_shared(&mut m, f, &mut sc, entry, m0, r0, zero, None);

    let two = load_number(&mut m, b1, 2.0);
    let (r1, m1) = yield_point(&mut m, b1, &sc, two);
    let (b2, _) = dispatch_shared(&mut m, f, &mut sc, b1, m1, r1, zero, Some(one));

    let four = load_number(&mut m, b2, 4.0);
    emit_void(&mut m, b2, Op::Return { value: Some(four) });
    sc.protected.push(b2);
    finish_gen(&mut m, f, &sc);

    let text = decompiled(&m);
    expect(
        &text,
        "function* seq() {\n  /* rethrow-only try/catch dissolved (semantic no-op) */\n  yield 2.0;\n  return 4.0;\n}\n",
    );
}

/// g03 — a USED resumption value binds at the yield site:
/// `function* echo() { const x = yield 1; return x + 1; }`.
#[test]
fn g03_yield_result_bound() {
    let mut m = mk_module();
    let (f, entry, mut sc) = begin_gen(&mut m, "echo");
    sc.protected.push(entry);

    let (r0, m0) = entry_suspend(&mut m, entry, &sc);
    let b1 = dispatch_inline(&mut m, f, &mut sc, entry, m0, r0);

    let one = load_number(&mut m, b1, 1.0);
    let (r1, m1) = yield_point(&mut m, b1, &sc, one);
    let b2 = dispatch_inline(&mut m, f, &mut sc, b1, m1, r1);

    // The resumption value is genuinely used: `return x + 1`.
    let one2 = load_number(&mut m, b2, 1.0);
    let sum = emit(
        &mut m,
        b2,
        Op::BinaryOp {
            op: BinOp::Add,
            lhs: r1,
            rhs: one2,
        },
    );
    emit_void(&mut m, b2, Op::Return { value: Some(sum) });
    sc.protected.push(b2);
    finish_gen(&mut m, f, &sc);

    let text = decompiled(&m);
    expect(
        &text,
        "function* echo() {\n  /* rethrow-only try/catch dissolved (semantic no-op) */\n  const v16 = yield 1.0;\n  return v16 + 1.0;\n}\n",
    );
}

/// g04 — a yield inside a loop body folds the same way:
/// `function* f() { while (true) { yield 2; } }`.
#[test]
fn g04_yield_in_loop() {
    let mut m = mk_module();
    let (f, entry, mut sc) = begin_gen(&mut m, "f");
    sc.protected.push(entry);

    let (r0, m0) = entry_suspend(&mut m, entry, &sc);
    let head = dispatch_inline(&mut m, f, &mut sc, entry, m0, r0);

    // `while (true)` header: cond = istrue(true) → body / exit.
    let body = add_block(&mut m, f);
    let exit = add_block(&mut m, f);
    let t = load_const(&mut m, head, Const::Bool(true));
    let cond = emit(
        &mut m,
        head,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: t,
        },
    );
    emit_void(
        &mut m,
        head,
        Op::CondBranch {
            cond,
            true_dest: body,
            false_dest: exit,
        },
    );
    link(&mut m, head, body);
    link(&mut m, head, exit);

    let two = load_number(&mut m, body, 2.0);
    let (r1, m1) = yield_point(&mut m, body, &sc, two);
    let cont = dispatch_inline(&mut m, f, &mut sc, body, m1, r1);
    emit_void(&mut m, cont, Op::Branch { dest: head });
    link(&mut m, cont, head);

    emit_void(&mut m, exit, Op::Return { value: None });
    sc.protected.extend([head, body, cont, exit]);
    finish_gen(&mut m, f, &sc);

    let text = decompiled(&m);
    expect(
        &text,
        "function* f() {\n  /* rethrow-only try/catch dissolved (semantic no-op) */\n  while (true) {\n    yield 2.0;\n    continue;\n  }\n  return;\n}\n",
    );
}

/// g05 — the entry gate: a malformed ENTRY dispatch (the RETURN arm
/// returns the wrong temp) keeps ALL the machinery as documented
/// fallbacks — all-or-nothing per function, never a silent half-fold.
#[test]
fn g05_entry_gate_bail_keeps_fallbacks() {
    let mut m = mk_module();
    let (f, entry, mut sc) = begin_gen(&mut m, "seq");
    sc.protected.push(entry);

    let (r0, m0) = entry_suspend(&mut m, entry, &sc);
    // Sabotage: the RETURN arm returns the genobj, not the resume
    // value — not the vendor `HandleCompletion` shape.
    let cont = add_block(&mut m, f);
    let ret_b = add_block(&mut m, f);
    let throw_b = add_block(&mut m, f);
    let mid = add_block(&mut m, f);
    let zero = load_number(&mut m, entry, 0.0);
    let eq0 = emit(
        &mut m,
        entry,
        Op::Compare {
            op: CmpOp::Eq,
            lhs: m0,
            rhs: zero,
        },
    );
    let t0 = emit(
        &mut m,
        entry,
        Op::UnaryOp {
            op: UnOp::IsFalse,
            operand: eq0,
        },
    );
    emit_void(
        &mut m,
        entry,
        Op::CondBranch {
            cond: t0,
            true_dest: mid,
            false_dest: ret_b,
        },
    );
    let one = load_number(&mut m, mid, 1.0);
    let eq1 = emit(
        &mut m,
        mid,
        Op::Compare {
            op: CmpOp::Eq,
            lhs: m0,
            rhs: one,
        },
    );
    let t1 = emit(
        &mut m,
        mid,
        Op::UnaryOp {
            op: UnOp::IsFalse,
            operand: eq1,
        },
    );
    emit_void(
        &mut m,
        mid,
        Op::CondBranch {
            cond: t1,
            true_dest: cont,
            false_dest: throw_b,
        },
    );
    emit_void(
        &mut m,
        ret_b,
        Op::Return {
            value: Some(sc.genobj), // wrong temp — not the resume value
        },
    );
    emit_void(&mut m, throw_b, Op::Throw { value: r0 });
    emit_void(&mut m, throw_b, Op::Unreachable);
    link(&mut m, entry, mid);
    link(&mut m, entry, ret_b);
    link(&mut m, mid, cont);
    link(&mut m, mid, throw_b);

    let four = load_number(&mut m, cont, 4.0);
    emit_void(&mut m, cont, Op::Return { value: Some(four) });
    sc.protected.extend([mid, ret_b, throw_b, cont]);
    finish_gen(&mut m, f, &sc);

    let text = decompiled(&m);
    expect(
        &text,
        "function* seq() {\n  /* rethrow-only try/catch dissolved (semantic no-op) */\n  const v1 = /*CreateGenerator plumbing*/ this;\n  yield undefined;\n  const v4 = /*hard-fallback ResumeGenerator (generator driver, R4)*/ v1;\n  const v5 = /*hard-fallback GetResumeMode (generator driver, R4)*/ v1;\n  if (!(v5 == 0.0)) {\n    if (!(v5 == 1.0)) {\n      return 4.0;\n    } else {\n      throw v4;\n      /* unreachable */\n    }\n  } else {\n    return v1;\n  }\n}\n",
    );
}

/// g06 — the async folds (N68/G6 + the N68 remainder): with the
/// acc-carried value modeled (isa.yaml `acc: inout:top`; runtime
/// interpreter-inl.cpp `ASYNCFUNCTIONAWAITUNCAUGHT_V8` :5357-5366 /
/// `ASYNCFUNCTIONRESOLVE_V8` :6577-6589 / `ASYNCFUNCTIONREJECT_V8`
/// :6605-6617), the es2abc completion pair folds: `AsyncResolve(r);
/// return` → `return r`, `AsyncReject(e); return` → `throw e` — and
/// the folded rethrow-only catch-all then dissolves as the semantic
/// no-op it is. The suspend/resume/mode machinery around the `await`
/// then folds too (`folds::async_machine_fold`, the ASYNC
/// `HandleCompletion` THROW-only dispatch): the resumption value binds
/// at the await site, and the `AsyncFunctionEnter` fallback temp is
/// swept once no machinery consumes it (the §5 row-72 elision marker
/// stays — the entry protocol is invisible in source by design).
/// `golden_async.rs` owns the full async machine-fold shape matrix.
#[test]
fn g06_async_driver_fold() {
    let mut m = mk_module();
    let f = add_func_kind(&mut m, "value", FunctionKind::Async);
    let b0 = entry_of(&m, f);
    let _this = add_param(&mut m, f);
    let p1 = add_param(&mut m, f);

    // `Prepare`: AsyncFunctionEnter → funcobj.
    let funcobj = emit(&mut m, b0, Op::AsyncFunctionEnter);
    // `await p1`: AsyncFunctionAwaitUncaught(funcobj, acc=p1) + suspend
    // + completion pair.
    let aw = emit(&mut m, b0, Op::AwaitUncaught { funcobj, value: p1 });
    emit(
        &mut m,
        b0,
        Op::SuspendGenerator {
            genobj: funcobj,
            value: aw,
        },
    );
    let r = emit(&mut m, b0, Op::ResumeGenerator { genobj: funcobj });
    let mode = emit(&mut m, b0, Op::GetResumeMode { genobj: funcobj });
    // The async HandleCompletion: THROW check only.
    let cont = add_block(&mut m, f);
    let throw_b = add_block(&mut m, f);
    let one = load_number(&mut m, b0, 1.0);
    let eq = emit(
        &mut m,
        b0,
        Op::Compare {
            op: CmpOp::Eq,
            lhs: mode,
            rhs: one,
        },
    );
    let t = emit(
        &mut m,
        b0,
        Op::UnaryOp {
            op: UnOp::IsFalse,
            operand: eq,
        },
    );
    emit_void(
        &mut m,
        b0,
        Op::CondBranch {
            cond: t,
            true_dest: cont,
            false_dest: throw_b,
        },
    );
    emit_void(&mut m, throw_b, Op::Throw { value: r });
    emit_void(&mut m, throw_b, Op::Unreachable);
    link(&mut m, b0, cont);
    link(&mut m, b0, throw_b);
    // `DirectReturn`: AsyncFunctionResolve(funcobj, acc=r) + return.
    let res = emit(&mut m, cont, Op::AsyncResolve { funcobj, value: r });
    emit_void(&mut m, cont, Op::Return { value: Some(res) });
    // `CleanUp`: catch-all → AsyncFunctionReject(funcobj, acc=exc) +
    // return.
    let handler = add_block(&mut m, f);
    let exc = add_exception_param(&mut m, handler);
    let rej = emit(
        &mut m,
        handler,
        Op::AsyncReject {
            funcobj,
            value: exc,
        },
    );
    emit_void(&mut m, handler, Op::Return { value: Some(rej) });
    add_try(&mut m, f, vec![b0, cont, throw_b], handler, exc);

    let text = decompiled(&m);
    expect(
        &text,
        "async function value(p1) {\n  /* rethrow-only try/catch dissolved (semantic no-op) */\n  /* elided AsyncFunctionEnter: async-machinery entry; recognized and elided inside `async function` emission (§5 row 72) */\n  const v5 = await p1;\n  return v5;\n}\n",
    );
}

/// Issue `#147` Parts 2 & 3:
/// 1. `try { yield p1; } finally { p2(); }` in a generator where `es2abc`
///    inlines `p2()` into `if (mode == 0.0) { p2(); return r; }` and emits the
///    post-try de-absorbed `err_phi != Hole` rethrow tail — `fold_finally` strips
///    `p2()` from the early `.return()` arm and `generator_remaining_sites_fold`
///    re-sweeps the exposed `DriverSite` and dead `CreateGenerator` temp.
/// 2. Unused-binding `for..of` where `res.value;` is emitted as a side-effect
///    expression (`0` temp uses) folds into `for (const _unused of p1)`.
#[test]
fn g10_try_yield_finally_refolds_remaining_driver_site_and_unused_for_of() {
    let mut m = mk_module();
    let (f, entry, mut sc) = begin_gen(&mut m, "genTryFin");
    let p1 = add_param(&mut m, f);
    let p2 = add_param(&mut m, f);
    sc.protected.push(entry);

    let (er, em) = entry_suspend(&mut m, entry, &sc);
    let try_b = dispatch_inline(&mut m, f, &mut sc, entry, em, er);
    sc.protected.push(try_b);

    // Inside `try`: `yield p1`, `mode == 1.0 -> throw r`, `mode == 0.0 -> { p2(); return r; }`,
    // normal completion -> `err_phi = Hole; jmp fin_b`.
    let (yr, ym) = yield_point(&mut m, try_b, &sc, p1);
    let throw_b = add_block(&mut m, f);
    let check_ret_b = add_block(&mut m, f);
    let ret_b = add_block(&mut m, f);
    let norm_b = add_block(&mut m, f);
    let catch_b = add_block(&mut m, f);
    let fin_b = add_block(&mut m, f);
    let rethrow_b = add_block(&mut m, f);
    let after_b = add_block(&mut m, f);
    sc.protected.extend([
        throw_b,
        check_ret_b,
        ret_b,
        norm_b,
        catch_b,
        fin_b,
        rethrow_b,
        after_b,
    ]);

    let one = load_number(&mut m, try_b, 1.0);
    let eq1 = emit(
        &mut m,
        try_b,
        Op::Compare {
            op: CmpOp::Eq,
            lhs: ym,
            rhs: one,
        },
    );
    let c1 = emit(
        &mut m,
        try_b,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: eq1,
        },
    );
    emit_void(
        &mut m,
        try_b,
        Op::CondBranch {
            cond: c1,
            true_dest: throw_b,
            false_dest: check_ret_b,
        },
    );
    link(&mut m, try_b, throw_b);
    link(&mut m, try_b, check_ret_b);

    emit_void(&mut m, throw_b, Op::Throw { value: yr });
    emit_void(&mut m, throw_b, Op::Unreachable);

    let zero = load_number(&mut m, check_ret_b, 0.0);
    let eq0 = emit(
        &mut m,
        check_ret_b,
        Op::Compare {
            op: CmpOp::Eq,
            lhs: ym,
            rhs: zero,
        },
    );
    let c0 = emit(
        &mut m,
        check_ret_b,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: eq0,
        },
    );
    emit_void(
        &mut m,
        check_ret_b,
        Op::CondBranch {
            cond: c0,
            true_dest: ret_b,
            false_dest: norm_b,
        },
    );
    link(&mut m, check_ret_b, ret_b);
    link(&mut m, check_ret_b, norm_b);

    let _ = emit(
        &mut m,
        ret_b,
        Op::Call {
            kind: erek_ir::op::CallKind::Dynamic,
            callee: p2,
            this: None,
            args: vec![],
        },
    );
    emit_void(&mut m, ret_b, Op::Return { value: Some(yr) });

    let hole_norm = load_const(&mut m, norm_b, Const::Hole);
    emit_void(&mut m, norm_b, Op::Branch { dest: fin_b });
    link(&mut m, norm_b, fin_b);

    let exc = add_exception_param(&mut m, catch_b);
    emit_void(&mut m, catch_b, Op::Branch { dest: fin_b });
    link(&mut m, catch_b, fin_b);

    add_try(
        &mut m,
        f,
        vec![try_b, throw_b, check_ret_b, ret_b, norm_b],
        catch_b,
        exc,
    );

    let err_phi = emit(
        &mut m,
        fin_b,
        Op::Phi {
            entries: vec![
                erek_ir::PhiInput::new(
                    erek_ir::Edge {
                        from: norm_b,
                        kind: erek_ir::EdgeKind::Normal,
                    },
                    hole_norm,
                ),
                erek_ir::PhiInput::new(
                    erek_ir::Edge {
                        from: catch_b,
                        kind: erek_ir::EdgeKind::Normal,
                    },
                    exc,
                ),
            ],
        },
    );
    let _ = emit(
        &mut m,
        fin_b,
        Op::Call {
            kind: erek_ir::op::CallKind::Dynamic,
            callee: p2,
            this: None,
            args: vec![],
        },
    );
    let hole_chk = load_const(&mut m, fin_b, Const::Hole);
    let neq_hole = emit(
        &mut m,
        fin_b,
        Op::Compare {
            op: CmpOp::NotEq,
            lhs: hole_chk,
            rhs: err_phi,
        },
    );
    let c_reth = emit(
        &mut m,
        fin_b,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: neq_hole,
        },
    );
    emit_void(
        &mut m,
        fin_b,
        Op::CondBranch {
            cond: c_reth,
            true_dest: rethrow_b,
            false_dest: after_b,
        },
    );
    link(&mut m, fin_b, rethrow_b);
    link(&mut m, fin_b, after_b);

    emit_void(&mut m, rethrow_b, Op::Throw { value: err_phi });
    emit_void(&mut m, rethrow_b, Op::Unreachable);

    let undef = load_const(&mut m, after_b, Const::Undefined);
    emit_void(&mut m, after_b, Op::Return { value: Some(undef) });
    finish_gen(&mut m, f, &sc);

    // Function 2: `for (var _ of p1) { p2(); }` with unread `res.value`:
    let f2 = add_func_named(&mut m, "unusedForOf");
    let _this2 = add_param(&mut m, f2);
    let iter_src = add_param(&mut m, f2);
    let sink2 = add_param(&mut m, f2);
    let b2_pre = entry_of(&m, f2);
    let b2_hdr = add_block(&mut m, f2);
    let b2_body = add_block(&mut m, f2);
    let b2_exit = add_block(&mut m, f2);

    let it = emit(&mut m, b2_pre, Op::GetIterator { obj: iter_src });
    let s_next = m.sym.intern("next");
    let s_done = m.sym.intern("done");
    let s_val = m.sym.intern("value");
    let next_m = emit(
        &mut m,
        b2_pre,
        Op::LoadProp {
            object: it,
            name: s_next,
        },
    );
    emit_void(&mut m, b2_pre, Op::Branch { dest: b2_hdr });
    link(&mut m, b2_pre, b2_hdr);

    let res = emit(
        &mut m,
        b2_hdr,
        Op::Call {
            kind: erek_ir::op::CallKind::Dynamic,
            callee: next_m,
            this: Some(it),
            args: vec![],
        },
    );
    emit_void(&mut m, b2_hdr, Op::ThrowIfNotObject { value: res });
    let done = emit(
        &mut m,
        b2_hdr,
        Op::LoadProp {
            object: res,
            name: s_done,
        },
    );
    let done_c = emit(
        &mut m,
        b2_hdr,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: done,
        },
    );
    emit_void(
        &mut m,
        b2_hdr,
        Op::CondBranch {
            cond: done_c,
            true_dest: b2_exit,
            false_dest: b2_body,
        },
    );
    link(&mut m, b2_hdr, b2_exit);
    link(&mut m, b2_hdr, b2_body);

    // Unread `res.value` load (`0` uses — Stage-A emits `res.value;`):
    let _unused_val = emit(
        &mut m,
        b2_body,
        Op::LoadProp {
            object: res,
            name: s_val,
        },
    );
    let _ = emit(
        &mut m,
        b2_body,
        Op::Call {
            kind: erek_ir::op::CallKind::Dynamic,
            callee: sink2,
            this: None,
            args: vec![],
        },
    );
    emit_void(&mut m, b2_body, Op::Branch { dest: b2_hdr });
    link(&mut m, b2_body, b2_hdr);
    emit_void(&mut m, b2_exit, Op::Return { value: None });

    let d = decompile_module(&m, &EmitOptions::default());
    assert!(
        !d.text.contains("hard-fallback") && !d.text.contains("CreateGenerator"),
        "expected zero generator fallbacks in:\n{}",
        d.text
    );
    assert!(
        d.text.contains("try {\n")
            && d.text
                .contains("    yield p1;\n  } finally {\n    p2();\n  }"),
        "expected clean try/yield/finally in:\n{}",
        d.text
    );
    assert!(
        d.text.contains("for (const _unused of p1) {\n    p2();\n"),
        "expected minted unused for..of binding in:\n{}",
        d.text
    );
}

/// Reviewed-expectation helper: on mismatch, print the actual text in
/// a paste-ready form.
fn expect(actual: &str, expected: &str) {
    if actual != expected {
        eprintln!("──── ACTUAL ────\n{actual}────");
        panic!("golden mismatch (see actual output above)");
    }
}
