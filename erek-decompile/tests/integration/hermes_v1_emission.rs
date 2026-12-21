//! Hermes V1 coroutine desugaring, lexical-frame, and multi-way switch emission tests:
//! - Hermes V1 (`v98`–`v99`) `function*`, `async function`, and `async` arrow
//!   state-machine desugaring (`hbc_v1_coro`), formal parameter `(p1, p2)` /
//!   `arguments[0..1]` binding, trailing `Unreachable` blocks, and sound bailout.
//! - Cross-switch-arm shared terminal yield-tail duplication inside `TryRegion`.
//! - Pure `Return`-island absorption across non-contiguous `TryRegion` spans.
//! - Unfolded `Op::ThrowIfNotObject` runtime `TypeError` guard preservation vs
//!   folded `for..of` guard elision.
//! - Hopped-parent / sibling `EnvBase::Value` lexical frame disambiguation,
//!   per-call child-captured unwritten `NewLexEnv` slot declarations, and
//!   placeholder object-literal own-key overwrite (`{value: x, done: true}`).
//! - `256 KiB` thread-stack safety and `N20` bit-exact determinism.

use crate::common::*;
use erek_decompile::emit::{EmitOptions, decompile_module, decompile_module_to_writer};
use erek_ir::consts::Const;
use erek_ir::module::FunctionKind;
use erek_ir::op::{CallKind, CmpOp, EnvBase, LexEnvKind, Op, OwnStoreKind, UnOp};
use erek_ir::{
    BlockId, FrameAbi, FuncId, Module, PhiInput, SwitchCase as IrSwitchCase, SwitchData, ValueId,
    verify_module,
};

fn load_str(m: &mut Module, b: BlockId, s: &str) -> ValueId {
    let sym = m.sym.intern(s);
    let cid = m.consts.intern(Const::String(sym));
    emit(m, b, Op::LoadConst(cid))
}

fn load_undef(m: &mut Module, b: BlockId) -> ValueId {
    let cid = m.consts.intern(Const::Undefined);
    emit(m, b, Op::LoadConst(cid))
}

fn emit_throw(m: &mut Module, b: BlockId, value: ValueId) {
    emit_void(m, b, Op::Throw { value });
    emit_void(m, b, Op::Unreachable);
}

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

fn add_hermes_func(m: &mut Module, name: &str, kind: FunctionKind) -> FuncId {
    let f = add_func_kind(m, name, kind);
    m.func_mut(f).unwrap().frame_abi = FrameAbi::HERMES_DEFAULT;
    f
}

fn emit_closure(m: &mut Module, b: BlockId, body: FuncId, env: EnvBase, length: u16) -> ValueId {
    let def = emit(
        m,
        b,
        Op::DefineFunc {
            body,
            env,
            captures: Vec::new(),
            length,
        },
    );
    emit(m, b, Op::AllocClosure { func: def })
}

fn emit_iter_result(m: &mut Module, b: BlockId, val: ValueId, done: bool) -> ValueId {
    let k_val = m.sym.intern("value");
    let k_done = m.sym.intern("done");
    let shape = const_object(
        m,
        vec![Const::String(k_val), Const::String(k_done)],
        vec![Const::Null, Const::Bool(done)],
    );
    let obj = emit(m, b, Op::AllocObject { shape });
    emit_void(
        m,
        b,
        Op::StoreOwnPropName {
            object: obj,
            name: k_val,
            value: val,
            kind: OwnStoreKind::OwnProp,
        },
    );
    obj
}

fn emit_switch(
    m: &mut Module,
    b: BlockId,
    disc: ValueId,
    cases: Vec<(f64, BlockId)>,
    default_dest: BlockId,
) {
    let mut ir_cases = Vec::with_capacity(cases.len());
    for (num, target) in cases {
        let cid = m.consts.intern(Const::Number(num.to_bits()));
        link(m, b, target);
        ir_cases.push(IrSwitchCase::new(cid, target));
    }
    link(m, b, default_dest);
    emit_void(
        m,
        b,
        Op::Switch(Box::new(SwitchData {
            discriminant: disc,
            cases: ir_cases,
            default_dest,
        })),
    );
}

fn add_v1_coro_helpers(m: &mut Module) -> (FuncId, FuncId) {
    let cg = add_hermes_func(m, "__erek_hbc_create_generator", FunctionKind::Function);
    let cg_b = entry_of(m, cg);
    let _cg_this = add_param(m, cg);
    let cg_step = add_param(m, cg);
    emit_void(
        m,
        cg_b,
        Op::Return {
            value: Some(cg_step),
        },
    );

    let sa = add_hermes_func(m, "__erek_hbc_spawn_async", FunctionKind::Function);
    let sa_b = entry_of(m, sa);
    let _sa_this = add_param(m, sa);
    let sa_gen = add_param(m, sa);
    let _sa_t = add_param(m, sa);
    let _sa_a = add_param(m, sa);
    emit_void(
        m,
        sa_b,
        Op::Return {
            value: Some(sa_gen),
        },
    );

    (cg, sa)
}

/// Build a canonical V1 generator wrapper + `(action, value)` step state machine
/// with `n_yields` sequential suspension states (`yield 0`, `yield 1`, ..., `return`).
fn build_v1_coro_pair(
    m: &mut Module,
    cg_helper: FuncId,
    parent_env: ValueId,
    gen_name: &str,
    n_yields: usize,
    use_formal_params: bool,
) -> (FuncId, FuncId) {
    let gen_fid = add_hermes_func(m, gen_name, FunctionKind::Function);
    let step_fid = add_hermes_func(m, &format!("{gen_name}_step"), FunctionKind::Function);

    // Outer generator wrapper:
    let gb = entry_of(m, gen_fid);
    let g_this = add_param(m, gen_fid);
    let g_p1 = add_param(m, gen_fid);
    let g_entry_env = emit(
        m,
        gb,
        Op::GetEnv {
            env: EnvBase::Current,
            level: 0,
        },
    );
    // Slots: 0=this, 1=p1, 2=exec_state, 3=inner_state, 4=recv_slot, 5=is_ret, 6=err_slot
    let g_env = emit(
        m,
        gb,
        Op::NewLexEnv {
            parent: EnvBase::Value(g_entry_env),
            num_vars: 7,
            kind: LexEnvKind::Plain,
        },
    );
    for (slot, val) in [(0u16, g_this), (1u16, g_p1)] {
        emit_void(
            m,
            gb,
            Op::PutLexVar {
                env: EnvBase::Value(g_env),
                level: 0,
                slot,
                value: val,
                kind: LexEnvKind::Plain,
            },
        );
    }
    for slot in [2u16, 3u16] {
        let z = load_number(m, gb, 0.0);
        emit_void(
            m,
            gb,
            Op::PutLexVar {
                env: EnvBase::Value(g_env),
                level: 0,
                slot,
                value: z,
                kind: LexEnvKind::Plain,
            },
        );
    }
    let cg_cls = emit_closure(m, gb, cg_helper, EnvBase::Current, 1);
    let step_cls = emit_closure(m, gb, step_fid, EnvBase::Value(g_env), 2);
    let gen_obj = emit(
        m,
        gb,
        Op::Call {
            callee: cg_cls,
            this: None,
            args: vec![step_cls],
            kind: CallKind::Direct,
        },
    );
    emit_void(
        m,
        gb,
        Op::Return {
            value: Some(gen_obj),
        },
    );
    let _ = parent_env;

    // Inner step closure:
    let sb = entry_of(m, step_fid);
    let _s_this = add_param(m, step_fid);
    let (act_v, val_v) = if use_formal_params {
        let p_act = add_param(m, step_fid);
        let p_val = add_param(m, step_fid);
        (p_act, p_val)
    } else {
        let args0 = emit(m, sb, Op::GetUnmappedArgs);
        let k0 = load_number(m, sb, 0.0);
        let a = emit(
            m,
            sb,
            Op::LoadPropDyn {
                object: args0,
                key: k0,
            },
        );
        let args1 = emit(m, sb, Op::GetUnmappedArgs);
        let k1 = load_number(m, sb, 1.0);
        let v = emit(
            m,
            sb,
            Op::LoadPropDyn {
                object: args1,
                key: k1,
            },
        );
        (a, v)
    };
    let s_env = emit(
        m,
        sb,
        Op::GetEnv {
            env: EnvBase::Current,
            level: 0,
        },
    );
    let exec_v = emit(
        m,
        sb,
        Op::GetLexVar {
            env: EnvBase::Value(s_env),
            level: 0,
            slot: 2,
            kind: LexEnvKind::Plain,
        },
    );

    let b_exec2 = add_block(m, step_fid);
    let b_exec3 = add_block(m, step_fid);
    let b_try_head = add_block(m, step_fid);
    let b_catch = add_block(m, step_fid);
    let b_after_switch = add_block(m, step_fid);

    emit_switch(
        m,
        sb,
        exec_v,
        vec![(2.0, b_exec2), (3.0, b_exec3)],
        b_try_head,
    );

    // case 2: executing generator TypeError
    let c3_2 = load_number(m, b_exec2, 3.0);
    emit_void(
        m,
        b_exec2,
        Op::PutLexVar {
            env: EnvBase::Value(s_env),
            level: 0,
            slot: 2,
            value: c3_2,
            kind: LexEnvKind::Plain,
        },
    );
    let err_msg = load_str(m, b_exec2, "executing");
    emit_throw(m, b_exec2, err_msg);

    // case 3: completed generator
    let b_e3_throw = add_block(m, step_fid);
    let b_e3_ret = add_block(m, step_fid);
    let b_e3_def = add_block(m, step_fid);
    emit_switch(
        m,
        b_exec3,
        act_v,
        vec![(1.0, b_e3_throw), (2.0, b_e3_ret)],
        b_e3_def,
    );
    emit_throw(m, b_e3_throw, val_v);
    let r3 = emit_iter_result(m, b_e3_ret, val_v, true);
    emit_void(m, b_e3_ret, Op::Return { value: Some(r3) });
    let u3 = load_undef(m, b_e3_def);
    let r3d = emit_iter_result(m, b_e3_def, u3, true);
    emit_void(m, b_e3_def, Op::Return { value: Some(r3d) });

    // Trailing unreachable block after outer switch (triggers `trim_trailing_unreachable_nodes`!):
    link(m, b_e3_def, b_after_switch);
    let _ = m.block_mut(b_after_switch).unwrap().preds.pop();
    emit_void(m, b_after_switch, Op::Unreachable);

    // default: try { exec_state = 2; switch (inner_state) { ... } } catch (e) { ... }
    let mut protected = vec![b_try_head];
    let c2 = load_number(m, b_try_head, 2.0);
    emit_void(
        m,
        b_try_head,
        Op::PutLexVar {
            env: EnvBase::Value(s_env),
            level: 0,
            slot: 2,
            value: c2,
            kind: LexEnvKind::Plain,
        },
    );

    let k_total = n_yields + 1;
    let mut state_entries = Vec::with_capacity(k_total);
    for _ in 0..k_total {
        state_entries.push(add_block(m, step_fid));
    }
    if k_total == 1 {
        link(m, b_try_head, state_entries[0]);
        emit_void(
            m,
            b_try_head,
            Op::Branch {
                dest: state_entries[0],
            },
        );
    } else {
        let inner_v = emit(
            m,
            b_try_head,
            Op::GetLexVar {
                env: EnvBase::Value(s_env),
                level: 0,
                slot: 3,
                kind: LexEnvKind::Plain,
            },
        );
        let mut cases = Vec::with_capacity(n_yields);
        for (k, &entry_bb) in state_entries.iter().enumerate().take(n_yields) {
            cases.push((k as f64, entry_bb));
        }
        emit_switch(m, b_try_head, inner_v, cases, state_entries[n_yields]);
    }

    for (k, &st_bb) in state_entries.iter().enumerate() {
        protected.push(st_bb);
        let b_throw = add_block(m, step_fid);
        let b_def = add_block(m, step_fid);
        let b_ret = add_block(m, step_fid);
        let b_cont = add_block(m, step_fid);
        protected.extend([b_throw, b_def, b_ret, b_cont]);

        emit_switch(m, st_bb, act_v, vec![(1.0, b_throw)], b_def);

        let c3_t = load_number(m, b_throw, 3.0);
        emit_void(
            m,
            b_throw,
            Op::PutLexVar {
                env: EnvBase::Value(s_env),
                level: 0,
                slot: 2,
                value: c3_t,
                kind: LexEnvKind::Plain,
            },
        );
        emit_throw(m, b_throw, val_v);

        emit_void(
            m,
            b_def,
            Op::PutLexVar {
                env: EnvBase::Value(s_env),
                level: 0,
                slot: 4,
                value: val_v,
                kind: LexEnvKind::Plain,
            },
        );
        let recv_tmp = emit(
            m,
            b_def,
            Op::GetLexVar {
                env: EnvBase::Value(s_env),
                level: 0,
                slot: 4,
                kind: LexEnvKind::Plain,
            },
        );
        let two = load_number(m, b_def, 2.0);
        let is_ret = emit(
            m,
            b_def,
            Op::Compare {
                op: CmpOp::StrictEq,
                lhs: act_v,
                rhs: two,
            },
        );
        emit_void(
            m,
            b_def,
            Op::PutLexVar {
                env: EnvBase::Value(s_env),
                level: 0,
                slot: 5,
                value: is_ret,
                kind: LexEnvKind::Plain,
            },
        );
        let is_ret_read = emit(
            m,
            b_def,
            Op::GetLexVar {
                env: EnvBase::Value(s_env),
                level: 0,
                slot: 5,
                kind: LexEnvKind::Plain,
            },
        );
        link(m, b_def, b_ret);
        link(m, b_def, b_cont);
        emit_void(
            m,
            b_def,
            Op::CondBranch {
                cond: is_ret_read,
                true_dest: b_ret,
                false_dest: b_cont,
            },
        );

        let c3_r = load_number(m, b_ret, 3.0);
        emit_void(
            m,
            b_ret,
            Op::PutLexVar {
                env: EnvBase::Value(s_env),
                level: 0,
                slot: 2,
                value: c3_r,
                kind: LexEnvKind::Plain,
            },
        );
        let rr = emit_iter_result(m, b_ret, recv_tmp, true);
        emit_void(m, b_ret, Op::Return { value: Some(rr) });

        if k < n_yields {
            let base = if k == 0 {
                emit(
                    m,
                    b_cont,
                    Op::GetLexVar {
                        env: EnvBase::Value(s_env),
                        level: 0,
                        slot: 1,
                        kind: LexEnvKind::Plain,
                    },
                )
            } else {
                recv_tmp
            };
            let kn = load_number(m, b_cont, (k + 1) as f64);
            let yval = add(m, b_cont, base, kn);
            let next_st = load_number(m, b_cont, (k + 1) as f64);
            emit_void(
                m,
                b_cont,
                Op::PutLexVar {
                    env: EnvBase::Value(s_env),
                    level: 0,
                    slot: 3,
                    value: next_st,
                    kind: LexEnvKind::Plain,
                },
            );
            let c1 = load_number(m, b_cont, 1.0);
            emit_void(
                m,
                b_cont,
                Op::PutLexVar {
                    env: EnvBase::Value(s_env),
                    level: 0,
                    slot: 2,
                    value: c1,
                    kind: LexEnvKind::Plain,
                },
            );
            let yr = emit_iter_result(m, b_cont, yval, false);
            emit_void(m, b_cont, Op::Return { value: Some(yr) });
        } else {
            let fin_val = if n_yields > 0 {
                recv_tmp
            } else {
                emit(
                    m,
                    b_cont,
                    Op::GetLexVar {
                        env: EnvBase::Value(s_env),
                        level: 0,
                        slot: 1,
                        kind: LexEnvKind::Plain,
                    },
                )
            };
            let c3_f = load_number(m, b_cont, 3.0);
            emit_void(
                m,
                b_cont,
                Op::PutLexVar {
                    env: EnvBase::Value(s_env),
                    level: 0,
                    slot: 2,
                    value: c3_f,
                    kind: LexEnvKind::Plain,
                },
            );
            let fr = emit_iter_result(m, b_cont, fin_val, true);
            emit_void(m, b_cont, Op::Return { value: Some(fr) });
        }
    }

    let exc = add_exception_param(m, b_catch);
    add_try(m, step_fid, protected, b_catch, exc);
    emit_void(
        m,
        b_catch,
        Op::PutLexVar {
            env: EnvBase::Value(s_env),
            level: 0,
            slot: 6,
            value: exc,
            kind: LexEnvKind::Plain,
        },
    );
    let c3_c = load_number(m, b_catch, 3.0);
    emit_void(
        m,
        b_catch,
        Op::PutLexVar {
            env: EnvBase::Value(s_env),
            level: 0,
            slot: 2,
            value: c3_c,
            kind: LexEnvKind::Plain,
        },
    );
    let err_read = emit(
        m,
        b_catch,
        Op::GetLexVar {
            env: EnvBase::Value(s_env),
            level: 0,
            slot: 6,
            kind: LexEnvKind::Plain,
        },
    );
    emit_throw(m, b_catch, err_read);

    (gen_fid, step_fid)
}

#[test]
fn v1_generator_async_and_async_arrow_desugar_cleanly() {
    let mut m = mk_module();
    let main_fn = add_hermes_func(&mut m, "global", FunctionKind::Function);
    let (cg_helper, sa_helper) = add_v1_coro_helpers(&mut m);

    let mb = entry_of(&m, main_fn);
    let _m_this = add_param(&mut m, main_fn);
    let m_entry = emit(
        &mut m,
        mb,
        Op::GetEnv {
            env: EnvBase::Current,
            level: 0,
        },
    );
    let m_env = emit(
        &mut m,
        mb,
        Op::NewLexEnv {
            parent: EnvBase::Value(m_entry),
            num_vars: 2,
            kind: LexEnvKind::Plain,
        },
    );

    // 1. Standalone generator (`use_formal_params: true`):
    let (gen_fid, _) = build_v1_coro_pair(&mut m, cg_helper, m_env, "genFn", 2, true);
    let gen_cls = emit_closure(&mut m, mb, gen_fid, EnvBase::Value(m_env), 1);
    let s_gen = m.sym.intern("genFn");
    emit_void(
        &mut m,
        mb,
        Op::StoreGlobal {
            name: s_gen,
            value: gen_cls,
        },
    );

    // 2. Paired `async function` via parent lexical slot (`use_formal_params: false`):
    let (backing_gen, _) = build_v1_coro_pair(&mut m, cg_helper, m_env, "_anon_async", 2, false);
    let backing_cls = emit_closure(&mut m, mb, backing_gen, EnvBase::Value(m_env), 1);
    emit_void(
        &mut m,
        mb,
        Op::PutLexVar {
            env: EnvBase::Value(m_env),
            level: 0,
            slot: 0,
            value: backing_cls,
            kind: LexEnvKind::Plain,
        },
    );

    let async_fid = add_hermes_func(&mut m, "asyncFn", FunctionKind::Function);
    let ab = entry_of(&m, async_fid);
    let a_this = add_param(&mut m, async_fid);
    let _a_p1 = add_param(&mut m, async_fid);
    let a_env = emit(
        &mut m,
        ab,
        Op::GetEnv {
            env: EnvBase::Current,
            level: 0,
        },
    );
    let gen_slot_read = emit(
        &mut m,
        ab,
        Op::GetLexVar {
            env: EnvBase::Value(a_env),
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    let sa_cls = emit_closure(&mut m, ab, sa_helper, EnvBase::Current, 3);
    let a_args = emit(&mut m, ab, Op::GetUnmappedArgs);
    let prom = emit(
        &mut m,
        ab,
        Op::Call {
            callee: sa_cls,
            this: None,
            args: vec![gen_slot_read, a_this, a_args],
            kind: CallKind::Direct,
        },
    );
    emit_void(&mut m, ab, Op::Return { value: Some(prom) });

    let async_cls = emit_closure(&mut m, mb, async_fid, EnvBase::Value(m_env), 1);
    let s_async = m.sym.intern("asyncFn");
    emit_void(
        &mut m,
        mb,
        Op::StoreGlobal {
            name: s_async,
            value: async_cls,
        },
    );

    // 3. Inline `FunctionKind::Arrow` async wrapper -> upgrades to `FunctionKind::AsyncArrow`:
    let (arr_gen, _) = build_v1_coro_pair(&mut m, cg_helper, m_env, "_anon_arrow", 1, true);
    let arr_fid = add_hermes_func(&mut m, "", FunctionKind::Arrow);
    let arb = entry_of(&m, arr_fid);
    let ar_this = add_param(&mut m, arb_func_id(arr_fid));
    let _ar_p1 = add_param(&mut m, arr_fid);
    let arr_gen_cls = emit_closure(&mut m, arb, arr_gen, EnvBase::Current, 1);
    let sa_cls2 = emit_closure(&mut m, arb, sa_helper, EnvBase::Current, 3);
    let ar_args = emit(&mut m, arb, Op::GetUnmappedArgs);
    let ar_prom = emit(
        &mut m,
        arb,
        Op::Call {
            callee: sa_cls2,
            this: None,
            args: vec![arr_gen_cls, ar_this, ar_args],
            kind: CallKind::Direct,
        },
    );
    emit_void(
        &mut m,
        arb,
        Op::Return {
            value: Some(ar_prom),
        },
    );

    let arr_cls = emit_closure(&mut m, mb, arr_fid, EnvBase::Value(m_env), 1);
    let s_arr = m.sym.intern("asyncArrow");
    emit_void(
        &mut m,
        mb,
        Op::StoreGlobal {
            name: s_arr,
            value: arr_cls,
        },
    );

    let undef = load_undef(&mut m, mb);
    emit_void(&mut m, mb, Op::Return { value: Some(undef) });

    let vr = verify_module(&m);
    assert!(vr.is_ok(), "verify_module failed: {:?}", vr.errors);
    let d = decompile_module(&m, &EmitOptions::default());
    assert!(
        d.text.contains("function* genFn(p1)"),
        "expected V1 generator wrapper to desugar into `function* genFn(p1)`, got:\n{}",
        d.text
    );
    assert!(
        d.text.contains("yield ") && d.text.contains("await "),
        "expected desugared `yield` and `await` expressions, got:\n{}",
        d.text
    );
    assert!(
        d.text.contains("async function asyncFn(p1)"),
        "expected V1 spawnAsync wrapper to desugar into `async function asyncFn(p1)`, got:\n{}",
        d.text
    );
    assert!(
        d.text.contains("async (p1) => {"),
        "expected Arrow spawnAsync wrapper to upgrade into `async (p1) =>`, got:\n{}",
        d.text
    );
    assert!(
        !d.text.contains("__erek_hbc_create_generator")
            && !d.text.contains("__erek_hbc_spawn_async"),
        "expected consumed V1 coroutine helpers to disappear from inline output, got:\n{}",
        d.text
    );
    assert_eq!(d.stats.folds.gen_driver_sites, 1);
    assert_eq!(d.stats.folds.async_machine_sites, 2);
}

#[inline]
fn arb_func_id(fid: FuncId) -> FuncId {
    fid
}

#[test]
fn v1_cross_switch_arm_shared_yield_tail_and_non_contiguous_return_island() {
    let mut m = mk_module();

    // Part A: Cross-switch-arm shared terminal `return` tail inside a `TryRegion`
    let f_sw = add_hermes_func(&mut m, "sharedSwitchTail", FunctionKind::Function);
    let b0 = entry_of(&m, f_sw);
    let _this = add_param(&mut m, f_sw);
    let p_state = add_param(&mut m, f_sw);
    let p_x = add_param(&mut m, f_sw);

    let b_c0 = add_block(&mut m, f_sw);
    let b_def = add_block(&mut m, f_sw);
    let b_shared_tail = add_block(&mut m, f_sw);
    let b_catch = add_block(&mut m, f_sw);

    emit_switch(&mut m, b0, p_state, vec![(0.0, b_c0)], b_def);

    let one = load_number(&mut m, b_c0, 1.0);
    let v_c0 = add(&mut m, b_c0, p_x, one);
    link(&mut m, b_c0, b_shared_tail);
    emit_void(
        &mut m,
        b_c0,
        Op::Branch {
            dest: b_shared_tail,
        },
    );

    let two = load_number(&mut m, b_def, 2.0);
    let v_def = add(&mut m, b_def, p_x, two);
    link(&mut m, b_def, b_shared_tail);
    emit_void(
        &mut m,
        b_def,
        Op::Branch {
            dest: b_shared_tail,
        },
    );

    let preds = m.block(b_shared_tail).unwrap().preds.clone();
    let phi = emit(
        &mut m,
        b_shared_tail,
        Op::Phi {
            entries: vec![
                PhiInput::new(preds[0], v_c0),
                PhiInput::new(preds[1], v_def),
            ],
        },
    );
    let iter_obj = emit_iter_result(&mut m, b_shared_tail, phi, false);
    emit_void(
        &mut m,
        b_shared_tail,
        Op::Return {
            value: Some(iter_obj),
        },
    );

    let exc = add_exception_param(&mut m, b_catch);
    add_try(
        &mut m,
        f_sw,
        vec![b0, b_c0, b_def, b_shared_tail],
        b_catch,
        exc,
    );
    emit_throw(&mut m, b_catch, exc);

    // Part B: Non-contiguous `TryRegion` separated by a pure unprotected `Return` island
    let f_isl = add_hermes_func(&mut m, "returnIslandInTry", FunctionKind::Function);
    let i_entry = entry_of(&m, f_isl);
    let _i_this = add_param(&mut m, f_isl);
    let i_cond = add_param(&mut m, f_isl);
    let i_callee = add_param(&mut m, f_isl);

    let i_ret_island = add_block(&mut m, f_isl); // unprotected pure return between protected blocks!
    let i_prot2 = add_block(&mut m, f_isl);
    let i_catch = add_block(&mut m, f_isl);

    let is_t = emit(
        &mut m,
        i_entry,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: i_cond,
        },
    );
    link(&mut m, i_entry, i_ret_island);
    link(&mut m, i_entry, i_prot2);
    emit_void(
        &mut m,
        i_entry,
        Op::CondBranch {
            cond: is_t,
            true_dest: i_ret_island,
            false_dest: i_prot2,
        },
    );

    let early = load_number(&mut m, i_ret_island, 42.0);
    emit_void(&mut m, i_ret_island, Op::Return { value: Some(early) });

    let called = emit(
        &mut m,
        i_prot2,
        Op::Call {
            callee: i_callee,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_void(
        &mut m,
        i_prot2,
        Op::Return {
            value: Some(called),
        },
    );

    let i_exc = add_exception_param(&mut m, i_catch);
    // Note `i_ret_island` is NOT in `protected`, creating a non-contiguous protected span `[i_entry, i_prot2]`.
    add_try(&mut m, f_isl, vec![i_entry, i_prot2], i_catch, i_exc);
    emit_void(&mut m, i_catch, Op::Return { value: Some(i_exc) });

    let vr = verify_module(&m);
    assert!(vr.is_ok(), "verify_module failed: {:?}", vr.errors);
    let d = decompile_module(&m, &EmitOptions::default());
    assert_eq!(
        d.stats.structure.try_splits, 0,
        "pure Return island should absorb cleanly without splitting TryRegion:\n{}",
        d.text
    );
    assert!(
        !d.text.contains("value: null, done: false, value:"),
        "placeholder object literal key `value` must be overwritten in place:\n{}",
        d.text
    );
    assert!(
        d.text.contains("{value: ") && d.text.contains(", done: false}"),
        "expected clean `{{value: ..., done: false}}` object literal:\n{}",
        d.text
    );
}

#[test]
fn unfolded_throw_if_not_object_emits_runtime_typeerror_guard() {
    let mut m = mk_module();
    let f = add_hermes_func(&mut m, "checkObj", FunctionKind::Function);
    let b = entry_of(&m, f);
    let _this = add_param(&mut m, f);
    let p_val = add_param(&mut m, f);

    emit_void(&mut m, b, Op::ThrowIfNotObject { value: p_val });
    emit_void(&mut m, b, Op::Return { value: Some(p_val) });

    let vr = verify_module(&m);
    assert!(vr.is_ok(), "verify_module failed: {:?}", vr.errors);
    let d = decompile_module(&m, &EmitOptions::default());
    assert!(
        d.text.contains("TypeError(\"Object expected\")"),
        "unfolded ThrowIfNotObject must emit runtime TypeError guard:\n{}",
        d.text
    );
    assert!(
        d.text.contains("typeof p1 !== \"object\"")
            && d.text.contains("typeof p1 !== \"function\""),
        "guard must allow both non-null objects and functions:\n{}",
        d.text
    );
}

#[test]
fn hopped_parent_env_disambiguation_and_child_only_own_lex_slot_isolation() {
    let mut m = mk_module();
    let outer = add_hermes_func(&mut m, "outer", FunctionKind::Function);
    let mid = add_hermes_func(&mut m, "mid", FunctionKind::Function);
    let inner = add_hermes_func(&mut m, "inner", FunctionKind::Function);

    // `outer`: allocates root env (`v0_0`)
    let ob = entry_of(&m, outer);
    let _o_this = add_param(&mut m, outer);
    let o_entry = emit(
        &mut m,
        ob,
        Op::GetEnv {
            env: EnvBase::Current,
            level: 0,
        },
    );
    let o_env = emit(
        &mut m,
        ob,
        Op::NewLexEnv {
            parent: EnvBase::Value(o_entry),
            num_vars: 1,
            kind: LexEnvKind::Plain,
        },
    );
    let mid_cls = emit_closure(&mut m, ob, mid, EnvBase::Value(o_env), 1);
    emit_void(
        &mut m,
        ob,
        Op::Return {
            value: Some(mid_cls),
        },
    );

    // `mid`: allocates `v1_0` (written in `mid`) and `v1_1` (NEVER written in `mid`, only in `inner`!)
    let mb = entry_of(&m, mid);
    let _m_this = add_param(&mut m, mid);
    let m_p1 = add_param(&mut m, mid);
    let m_entry = emit(
        &mut m,
        mb,
        Op::GetEnv {
            env: EnvBase::Current,
            level: 0,
        },
    );
    let m_env = emit(
        &mut m,
        mb,
        Op::NewLexEnv {
            parent: EnvBase::Value(m_entry),
            num_vars: 2,
            kind: LexEnvKind::Plain,
        },
    );
    emit_void(
        &mut m,
        mb,
        Op::PutLexVar {
            env: EnvBase::Value(m_env),
            level: 0,
            slot: 0,
            value: m_p1,
            kind: LexEnvKind::Plain,
        },
    );
    let inner_cls = emit_closure(&mut m, mb, inner, EnvBase::Value(m_env), 0);
    emit_void(
        &mut m,
        mb,
        Op::Return {
            value: Some(inner_cls),
        },
    );

    // `inner`:
    // 1) writes `mid`'s unwritten slot `v1_1`
    // 2) hops UP 1 level (`GetEnv(entry, level: 1)` -> `o_env` at depth 0 < `seed_len = 2`)
    //    and allocates a sibling `NewLexEnv` at depth 1, reading `mid`'s `v1_0` into its slot 0!
    let ib = entry_of(&m, inner);
    let _i_this = add_param(&mut m, inner);
    let i_entry = emit(
        &mut m,
        ib,
        Op::GetEnv {
            env: EnvBase::Current,
            level: 0,
        },
    );
    let n99 = load_number(&mut m, ib, 99.0);
    emit_void(
        &mut m,
        ib,
        Op::PutLexVar {
            env: EnvBase::Value(i_entry),
            level: 0,
            slot: 1,
            value: n99,
            kind: LexEnvKind::Plain,
        },
    );
    let hopped = emit(
        &mut m,
        ib,
        Op::GetEnv {
            env: EnvBase::Value(i_entry),
            level: 1,
        },
    );
    let sib_env = emit(
        &mut m,
        ib,
        Op::NewLexEnv {
            parent: EnvBase::Value(hopped),
            num_vars: 1,
            kind: LexEnvKind::Plain,
        },
    );
    let mid_v1_0 = emit(
        &mut m,
        ib,
        Op::GetLexVar {
            env: EnvBase::Value(i_entry),
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    emit_void(
        &mut m,
        ib,
        Op::PutLexVar {
            env: EnvBase::Value(sib_env),
            level: 0,
            slot: 0,
            value: mid_v1_0,
            kind: LexEnvKind::Plain,
        },
    );
    let sib_read = emit(
        &mut m,
        ib,
        Op::GetLexVar {
            env: EnvBase::Value(sib_env),
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    let slot1_read = emit(
        &mut m,
        ib,
        Op::GetLexVar {
            env: EnvBase::Value(i_entry),
            level: 0,
            slot: 1,
            kind: LexEnvKind::Plain,
        },
    );
    let sum = add(&mut m, ib, sib_read, slot1_read);
    emit_void(&mut m, ib, Op::Return { value: Some(sum) });

    let vr = verify_module(&m);
    assert!(vr.is_ok(), "verify_module failed: {:?}", vr.errors);
    let d = decompile_module(&m, &EmitOptions::default());
    // `mid` must locally declare `let v1_1;` so concurrent calls to `mid()` never share module-top `v1_1`!
    assert!(
        d.text.contains("function mid(p1) {\n  let v1_1;\n"),
        "expected `mid` to declare unwritten child-captured slot `let v1_1;`, got:\n{}",
        d.text
    );
    // `inner`'s hopped-parent frame must NOT collide onto `let v1_0 = v1_0;`!
    assert!(
        !d.text.contains("let v1_0 = v1_0;"),
        "hopped-parent NewLexEnv must disambiguate away from `v1_0`, got:\n{}",
        d.text
    );
    assert!(
        d.text.contains("= v1_0;"),
        "expected `inner` to read `mid`'s `v1_0` without shadowing, got:\n{}",
        d.text
    );
}

#[test]
fn stack_256k_and_n20_determinism_on_60_state_v1_coroutine() {
    let mut m = mk_module();
    let main_fn = add_hermes_func(&mut m, "global", FunctionKind::Function);
    let (cg_helper, sa_helper) = add_v1_coro_helpers(&mut m);

    let mb = entry_of(&m, main_fn);
    let _m_this = add_param(&mut m, main_fn);
    let m_entry = emit(
        &mut m,
        mb,
        Op::GetEnv {
            env: EnvBase::Current,
            level: 0,
        },
    );
    let m_env = emit(
        &mut m,
        mb,
        Op::NewLexEnv {
            parent: EnvBase::Value(m_entry),
            num_vars: 1,
            kind: LexEnvKind::Plain,
        },
    );

    let (gen60, _) = build_v1_coro_pair(&mut m, cg_helper, m_env, "gen60", 60, true);
    let gen60_cls = emit_closure(&mut m, mb, gen60, EnvBase::Value(m_env), 1);
    let s_g60 = m.sym.intern("gen60");
    emit_void(
        &mut m,
        mb,
        Op::StoreGlobal {
            name: s_g60,
            value: gen60_cls,
        },
    );

    let (async40_gen, _) = build_v1_coro_pair(&mut m, cg_helper, m_env, "_anon_a40", 40, true);
    let async40 = add_hermes_func(&mut m, "async40", FunctionKind::Function);
    let a40_b = entry_of(&m, async40);
    let a40_this = add_param(&mut m, async40);
    let _a40_p1 = add_param(&mut m, async40);
    let a40_gcls = emit_closure(&mut m, a40_b, async40_gen, EnvBase::Current, 1);
    let sa_cls = emit_closure(&mut m, a40_b, sa_helper, EnvBase::Current, 3);
    let a40_args = emit(&mut m, a40_b, Op::GetUnmappedArgs);
    let a40_prom = emit(
        &mut m,
        a40_b,
        Op::Call {
            callee: sa_cls,
            this: None,
            args: vec![a40_gcls, a40_this, a40_args],
            kind: CallKind::Direct,
        },
    );
    emit_void(
        &mut m,
        a40_b,
        Op::Return {
            value: Some(a40_prom),
        },
    );
    let a40_cls = emit_closure(&mut m, mb, async40, EnvBase::Value(m_env), 1);
    let s_a40 = m.sym.intern("async40");
    emit_void(
        &mut m,
        mb,
        Op::StoreGlobal {
            name: s_a40,
            value: a40_cls,
        },
    );

    let undef = load_undef(&mut m, mb);
    emit_void(&mut m, mb, Op::Return { value: Some(undef) });

    let vr = verify_module(&m);
    assert!(vr.is_ok(), "verify_module failed: {:?}", vr.errors);

    run_on_256k_stack("v1-coro-60-states-256k", || {
        let opts = EmitOptions::default();
        let d1 = decompile_module(&m, &opts);
        let d2 = decompile_module(&m, &opts);
        assert_eq!(d1.text, d2.text, "N20 determinism across buffered runs");
        assert_eq!(d1.stats, d2.stats);

        let mut streamed = Vec::new();
        let s_stats = decompile_module_to_writer(&m, &opts, &mut streamed).unwrap();
        assert_eq!(
            d1.text.as_bytes(),
            streamed.as_slice(),
            "streaming == buffered"
        );
        assert_eq!(d1.stats, s_stats);

        assert!(d1.text.contains("function* gen60(p1)"));
        assert!(d1.text.contains("async function async40(p1)"));
        assert_eq!(d1.stats.folds.gen_driver_sites, 1);
        assert_eq!(d1.stats.folds.async_machine_sites, 1);
    });
}

#[test]
fn v1_coro_bails_soundly_when_catch_has_user_handler_logic() {
    let mut m = mk_module();
    let main_fn = add_hermes_func(&mut m, "global", FunctionKind::Function);
    let (cg_helper, _) = add_v1_coro_helpers(&mut m);

    let mb = entry_of(&m, main_fn);
    let _m_this = add_param(&mut m, main_fn);
    let m_entry = emit(
        &mut m,
        mb,
        Op::GetEnv {
            env: EnvBase::Current,
            level: 0,
        },
    );
    let m_env = emit(
        &mut m,
        mb,
        Op::NewLexEnv {
            parent: EnvBase::Value(m_entry),
            num_vars: 1,
            kind: LexEnvKind::Plain,
        },
    );

    let (gen_fid, step_fid) = build_v1_coro_pair(&mut m, cg_helper, m_env, "complexGen", 1, true);
    // Inject a custom side-effecting global store into `step_fid`'s catch block so it is
    // no longer a plain rethrow catch — `hbc_v1_coro` must bail all-or-nothing!
    let catch_bid = m.func(step_fid).unwrap().try_regions[0].catches[0].handler;
    let catch_exc = m.func(step_fid).unwrap().try_regions[0].catches[0].exception;
    // Replace the trailing `Throw; Unreachable` in `catch_bid` with `caughtTag = 777; throw e;`:
    let _ = m.block_mut(catch_bid).unwrap().insts.pop();
    let _ = m.block_mut(catch_bid).unwrap().insts.pop();
    let tag = load_number(&mut m, catch_bid, 777.0);
    let s_caught = m.sym.intern("caughtTag");
    emit_void(
        &mut m,
        catch_bid,
        Op::StoreGlobal {
            name: s_caught,
            value: tag,
        },
    );
    emit_throw(&mut m, catch_bid, catch_exc);

    let gen_cls = emit_closure(&mut m, mb, gen_fid, EnvBase::Value(m_env), 1);
    let s_gen = m.sym.intern("complexGen");
    emit_void(
        &mut m,
        mb,
        Op::StoreGlobal {
            name: s_gen,
            value: gen_cls,
        },
    );
    let undef = load_undef(&mut m, mb);
    emit_void(&mut m, mb, Op::Return { value: Some(undef) });

    let vr = verify_module(&m);
    assert!(vr.is_ok(), "verify_module failed: {:?}", vr.errors);
    let d = decompile_module(&m, &EmitOptions::default());
    assert_eq!(d.stats.folds.gen_driver_sites, 0);
    assert!(
        d.text.contains("__erek_hbc_create_generator") && d.text.contains("caughtTag = 777.0;"),
        "expected executable state-machine fallback with user catch logic preserved:\n{}",
        d.text
    );
}

#[test]
fn hermes_legacy_generator_for_of_yield_star_try_finally_and_source_anchors() {
    use erek_decompile::anchor::anchors_for_inst;
    use erek_decompile::{AnchorPrecision, AnchorTarget, try_decompile_module};
    use erek_ir::{BlockId, Edge, EdgeKind, InstId};

    let phi_in = |pred: BlockId, val: ValueId| -> PhiInput {
        PhiInput::new(
            Edge {
                from: pred,
                kind: EdgeKind::Normal,
            },
            val,
        )
    };

    fn last_emitted_inst(m: &Module, b: BlockId) -> InstId {
        *m.block(b).unwrap().insts.last().unwrap()
    }

    let mut m = mk_module();
    let f = add_hermes_func(&mut m, "legacyGen", FunctionKind::Generator);
    let _this = add_param(&mut m, f);
    let p_outer_src = add_param(&mut m, f);
    let p_delegate = add_param(&mut m, f);
    let p_fin = add_param(&mut m, f);
    let p_tail = add_param(&mut m, f);

    let s_next = m.sym.intern("next");
    let s_done = m.sym.intern("done");
    let s_val = m.sym.intern("value");
    let s_ret = m.sym.intern("return");
    let s_thr = m.sym.intern("throw");
    let s_sym = m.sym.intern("Symbol");
    let s_iter = m.sym.intern("iterator");
    let s_te = m.sym.intern("TypeError");

    // 1. Entry `.return()` guard:
    let b_entry = entry_of(&m, f);
    let b_entry_ret = add_block(&mut m, f);
    let b_for_pre = add_block(&mut m, f);
    let func_self = load_undef(&mut m, b_entry);
    let genobj = emit(&mut m, b_entry, Op::CreateGenerator { func: func_self });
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
            false_dest: b_for_pre,
        },
    );
    link(&mut m, b_entry, b_entry_ret);
    link(&mut m, b_entry, b_for_pre);
    let u_ret = load_undef(&mut m, b_entry_ret);
    emit_void(&mut m, b_entry_ret, Op::Return { value: Some(u_ret) });

    // 2. Outer Hermes `for..of` (`GetIterator` + `it_phi` + `next_it === undefined` exit):
    let outer_it = emit(&mut m, b_for_pre, Op::GetIterator { obj: p_outer_src });
    let inst_get_iter = last_emitted_inst(&m, b_for_pre);
    let outer_next_m = emit(
        &mut m,
        b_for_pre,
        Op::LoadProp {
            object: outer_it,
            name: s_next,
        },
    );
    emit_void(
        &mut m,
        b_for_pre,
        Op::Branch {
            dest: BlockId::new(3),
        },
    ); // placeholder replaced below

    let b_for_hdr = add_block(&mut m, f);
    // Fix branch target from `b_for_pre` -> `b_for_hdr`:
    let pre_term = last_emitted_inst(&m, b_for_pre);
    m.inst_mut(pre_term).unwrap().op = Op::Branch { dest: b_for_hdr };
    link(&mut m, b_for_pre, b_for_hdr);

    let b_for_done = add_block(&mut m, f);
    let b_for_next = add_block(&mut m, f);
    let b_for_join = add_block(&mut m, f);
    let b_for_exit = add_block(&mut m, f);
    let b_ys_pre = add_block(&mut m, f);
    let b_for_catch = add_block(&mut m, f);

    let it_phi = emit(
        &mut m,
        b_for_hdr,
        Op::Phi {
            entries: Vec::new(),
        },
    );
    let it_phi_iid = last_emitted_inst(&m, b_for_hdr);
    let outer_res = emit(
        &mut m,
        b_for_hdr,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: outer_next_m,
            this: Some(it_phi),
            args: Vec::new(),
        },
    );
    let outer_done = emit(
        &mut m,
        b_for_hdr,
        Op::LoadProp {
            object: outer_res,
            name: s_done,
        },
    );
    let outer_dc = emit(
        &mut m,
        b_for_hdr,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: outer_done,
        },
    );
    emit_void(
        &mut m,
        b_for_hdr,
        Op::CondBranch {
            cond: outer_dc,
            true_dest: b_for_done,
            false_dest: b_for_next,
        },
    );
    link(&mut m, b_for_hdr, b_for_done);
    link(&mut m, b_for_hdr, b_for_next);

    let u_done = load_undef(&mut m, b_for_done);
    emit_void(&mut m, b_for_done, Op::Branch { dest: b_for_join });
    link(&mut m, b_for_done, b_for_join);

    let outer_elem = emit(
        &mut m,
        b_for_next,
        Op::LoadProp {
            object: outer_res,
            name: s_val,
        },
    );
    emit_void(&mut m, b_for_next, Op::Branch { dest: b_for_join });
    link(&mut m, b_for_next, b_for_join);

    let val_phi = emit(
        &mut m,
        b_for_join,
        Op::Phi {
            entries: vec![phi_in(b_for_done, u_done), phi_in(b_for_next, outer_elem)],
        },
    );
    let next_it = emit(
        &mut m,
        b_for_join,
        Op::Phi {
            entries: vec![phi_in(b_for_done, u_done), phi_in(b_for_next, it_phi)],
        },
    );
    let u_chk = load_undef(&mut m, b_for_join);
    let eq_exit = emit(
        &mut m,
        b_for_join,
        Op::Compare {
            op: CmpOp::StrictEq,
            lhs: next_it,
            rhs: u_chk,
        },
    );
    let c_exit = emit(
        &mut m,
        b_for_join,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: eq_exit,
        },
    );
    emit_void(
        &mut m,
        b_for_join,
        Op::CondBranch {
            cond: c_exit,
            true_dest: b_for_exit,
            false_dest: b_ys_pre,
        },
    );
    link(&mut m, b_for_join, b_for_exit);
    link(&mut m, b_for_join, b_ys_pre);

    // 3. Inside `for..of`: read `val_phi` + Hermes `v96` `yield* p_delegate` loop:
    let _ = emit(
        &mut m,
        b_ys_pre,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: p_tail,
            this: None,
            args: vec![val_phi],
        },
    );
    let sym_g = emit(
        &mut m,
        b_ys_pre,
        Op::TryGetGlobal {
            name: s_sym,
            default: None,
        },
    );
    let sym_iter = emit(
        &mut m,
        b_ys_pre,
        Op::LoadProp {
            object: sym_g,
            name: s_iter,
        },
    );
    let del_fn = emit(
        &mut m,
        b_ys_pre,
        Op::LoadPropDyn {
            object: p_delegate,
            key: sym_iter,
        },
    );
    let del_it = emit(
        &mut m,
        b_ys_pre,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: del_fn,
            this: Some(p_delegate),
            args: Vec::new(),
        },
    );
    emit_void(&mut m, b_ys_pre, Op::ThrowIfNotObject { value: del_it });
    let del_next = emit(
        &mut m,
        b_ys_pre,
        Op::LoadProp {
            object: del_it,
            name: s_next,
        },
    );
    let u_rv0 = load_undef(&mut m, b_ys_pre);

    let b_ys_hdr = add_block(&mut m, f);
    let b_ys_done = add_block(&mut m, f);
    let b_ys_yield = add_block(&mut m, f);
    let b_ys_ret_hdr = add_block(&mut m, f);
    let b_ys_next_mode = add_block(&mut m, f);
    let b_ys_ret_lookup = add_block(&mut m, f);
    let b_ys_ret_undef = add_block(&mut m, f);
    let b_ys_ret_call = add_block(&mut m, f);
    let b_ys_ret_done = add_block(&mut m, f);
    let b_ys_ret_cont = add_block(&mut m, f);
    let b_ys_throw_catch = add_block(&mut m, f);
    let b_ys_throw_undef = add_block(&mut m, f);
    let b_ys_throw_call = add_block(&mut m, f);
    let b_ys_throw_done = add_block(&mut m, f);
    let b_ys_throw_cont = add_block(&mut m, f);
    let b_ys_after = add_block(&mut m, f);

    emit_void(&mut m, b_ys_pre, Op::Branch { dest: b_ys_hdr });
    link(&mut m, b_ys_pre, b_ys_hdr);

    let rv_phi = emit(
        &mut m,
        b_ys_hdr,
        Op::Phi {
            entries: Vec::new(),
        },
    );
    let rv_phi_iid = last_emitted_inst(&m, b_ys_hdr);
    let ys_res = emit(
        &mut m,
        b_ys_hdr,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: del_next,
            this: Some(del_it),
            args: vec![rv_phi],
        },
    );
    emit_void(&mut m, b_ys_hdr, Op::ThrowIfNotObject { value: ys_res });
    let ys_done = emit(
        &mut m,
        b_ys_hdr,
        Op::LoadProp {
            object: ys_res,
            name: s_done,
        },
    );
    let ys_dc = emit(
        &mut m,
        b_ys_hdr,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: ys_done,
        },
    );
    emit_void(
        &mut m,
        b_ys_hdr,
        Op::CondBranch {
            cond: ys_dc,
            true_dest: b_ys_done,
            false_dest: b_ys_yield,
        },
    );
    link(&mut m, b_ys_hdr, b_ys_done);
    link(&mut m, b_ys_hdr, b_ys_yield);

    let _ = load_undef(&mut m, b_ys_done);
    emit_void(&mut m, b_ys_done, Op::Branch { dest: b_ys_after });
    link(&mut m, b_ys_done, b_ys_after);

    let y1 = emit(
        &mut m,
        b_ys_yield,
        Op::SuspendGenerator {
            genobj,
            value: ys_res,
        },
    );
    let inst_ys_y1 = last_emitted_inst(&m, b_ys_yield);
    emit_void(&mut m, b_ys_yield, Op::Branch { dest: b_ys_ret_hdr });
    link(&mut m, b_ys_yield, b_ys_ret_hdr);

    let inner_phi = emit(
        &mut m,
        b_ys_ret_hdr,
        Op::Phi {
            entries: Vec::new(),
        },
    );
    let inner_phi_iid = last_emitted_inst(&m, b_ys_ret_hdr);
    let m_ys = emit(&mut m, b_ys_ret_hdr, Op::GetResumeMode { genobj });
    let z_ys = load_number(&mut m, b_ys_ret_hdr, 0.0);
    let neq_ys = emit(
        &mut m,
        b_ys_ret_hdr,
        Op::Compare {
            op: CmpOp::StrictNotEq,
            lhs: m_ys,
            rhs: z_ys,
        },
    );
    let c_ys = emit(
        &mut m,
        b_ys_ret_hdr,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: neq_ys,
        },
    );
    emit_void(
        &mut m,
        b_ys_ret_hdr,
        Op::CondBranch {
            cond: c_ys,
            true_dest: b_ys_next_mode,
            false_dest: b_ys_ret_lookup,
        },
    );
    link(&mut m, b_ys_ret_hdr, b_ys_next_mode);
    link(&mut m, b_ys_ret_hdr, b_ys_ret_lookup);

    let _ = load_undef(&mut m, b_ys_next_mode);
    emit_void(&mut m, b_ys_next_mode, Op::Branch { dest: b_ys_hdr });
    link(&mut m, b_ys_next_mode, b_ys_hdr);

    let ret_m_raw = emit(
        &mut m,
        b_ys_ret_lookup,
        Op::LoadProp {
            object: del_it,
            name: s_ret,
        },
    );
    // Single-pred phi or directphi for `ret_m_phi` before `ret_m_phi === undefined`:
    let b_ys_ret_disp = add_block(&mut m, f);
    emit_void(
        &mut m,
        b_ys_ret_lookup,
        Op::Branch {
            dest: b_ys_ret_disp,
        },
    );
    link(&mut m, b_ys_ret_lookup, b_ys_ret_disp);
    let b_ys_ret_null = add_block(&mut m, f);
    let null_v = load_const(&mut m, b_ys_ret_lookup, Const::Null);
    let _ = null_v;
    // Give `b_ys_ret_disp` a 2-pred nullish-coalesce phi so Stage-A emits `var ret_m_phi;`:
    let u_ret_l = load_undef(&mut m, b_ys_ret_lookup);
    let eq_ru = emit(
        &mut m,
        b_ys_ret_lookup,
        Op::Compare {
            op: CmpOp::StrictEq,
            lhs: ret_m_raw,
            rhs: u_ret_l,
        },
    );
    let c_ru = emit(
        &mut m,
        b_ys_ret_lookup,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: eq_ru,
        },
    );
    let rl_term = m.block_mut(b_ys_ret_lookup).unwrap().insts.remove(1);
    m.inst_mut(rl_term).unwrap().op = Op::CondBranch {
        cond: c_ru,
        true_dest: b_ys_ret_null,
        false_dest: b_ys_ret_disp,
    };
    m.block_mut(b_ys_ret_lookup).unwrap().insts.push(rl_term);
    link(&mut m, b_ys_ret_lookup, b_ys_ret_null);
    let u_from_null = load_undef(&mut m, b_ys_ret_null);
    emit_void(
        &mut m,
        b_ys_ret_null,
        Op::Branch {
            dest: b_ys_ret_disp,
        },
    );
    link(&mut m, b_ys_ret_null, b_ys_ret_disp);

    let ret_m_phi = emit(
        &mut m,
        b_ys_ret_disp,
        Op::Phi {
            entries: vec![
                phi_in(b_ys_ret_lookup, ret_m_raw),
                phi_in(b_ys_ret_null, u_from_null),
            ],
        },
    );
    let u_rd = load_undef(&mut m, b_ys_ret_disp);
    let eq_rd = emit(
        &mut m,
        b_ys_ret_disp,
        Op::Compare {
            op: CmpOp::StrictEq,
            lhs: ret_m_phi,
            rhs: u_rd,
        },
    );
    let c_rd = emit(
        &mut m,
        b_ys_ret_disp,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: eq_rd,
        },
    );
    emit_void(
        &mut m,
        b_ys_ret_disp,
        Op::CondBranch {
            cond: c_rd,
            true_dest: b_ys_ret_undef,
            false_dest: b_ys_ret_call,
        },
    );
    link(&mut m, b_ys_ret_disp, b_ys_ret_undef);
    link(&mut m, b_ys_ret_disp, b_ys_ret_call);

    // Both `.return()` exits run outer `IteratorClose(next_it)` (`<C>`), which `ForOf` absorbs!
    let emit_outer_close = |m: &mut Module, b: BlockId| {
        let _ = emit(m, b, Op::IteratorReturn { iterator: next_it });
    };
    emit_outer_close(&mut m, b_ys_ret_undef);
    emit_void(
        &mut m,
        b_ys_ret_undef,
        Op::Return {
            value: Some(inner_phi),
        },
    );

    let ret_r = emit(
        &mut m,
        b_ys_ret_call,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: ret_m_phi,
            this: Some(del_it),
            args: vec![inner_phi],
        },
    );
    emit_void(&mut m, b_ys_ret_call, Op::ThrowIfNotObject { value: ret_r });
    let done_r = emit(
        &mut m,
        b_ys_ret_call,
        Op::LoadProp {
            object: ret_r,
            name: s_done,
        },
    );
    let c_dr = emit(
        &mut m,
        b_ys_ret_call,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: done_r,
        },
    );
    emit_void(
        &mut m,
        b_ys_ret_call,
        Op::CondBranch {
            cond: c_dr,
            true_dest: b_ys_ret_done,
            false_dest: b_ys_ret_cont,
        },
    );
    link(&mut m, b_ys_ret_call, b_ys_ret_done);
    link(&mut m, b_ys_ret_call, b_ys_ret_cont);

    let ret_v = emit(
        &mut m,
        b_ys_ret_done,
        Op::LoadProp {
            object: ret_r,
            name: s_val,
        },
    );
    emit_outer_close(&mut m, b_ys_ret_done);
    emit_void(&mut m, b_ys_ret_done, Op::Return { value: Some(ret_v) });

    let y3 = emit(
        &mut m,
        b_ys_ret_cont,
        Op::SuspendGenerator {
            genobj,
            value: ret_r,
        },
    );
    emit_void(&mut m, b_ys_ret_cont, Op::Branch { dest: b_ys_ret_hdr });
    link(&mut m, b_ys_ret_cont, b_ys_ret_hdr);

    // `.throw()` catch on `b_ys_yield` and `b_ys_ret_cont`:
    let ys_exc = add_exception_param(&mut m, b_ys_throw_catch);
    let thr_m = emit(
        &mut m,
        b_ys_throw_catch,
        Op::LoadProp {
            object: del_it,
            name: s_thr,
        },
    );
    let u_tc = load_undef(&mut m, b_ys_throw_catch);
    let eq_tc = emit(
        &mut m,
        b_ys_throw_catch,
        Op::Compare {
            op: CmpOp::StrictEq,
            lhs: thr_m,
            rhs: u_tc,
        },
    );
    let c_tc = emit(
        &mut m,
        b_ys_throw_catch,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: eq_tc,
        },
    );
    emit_void(
        &mut m,
        b_ys_throw_catch,
        Op::CondBranch {
            cond: c_tc,
            true_dest: b_ys_throw_undef,
            false_dest: b_ys_throw_call,
        },
    );
    link(&mut m, b_ys_throw_catch, b_ys_throw_undef);
    link(&mut m, b_ys_throw_catch, b_ys_throw_call);

    let close_m = emit(
        &mut m,
        b_ys_throw_undef,
        Op::LoadProp {
            object: del_it,
            name: s_ret,
        },
    );
    let _ = emit(
        &mut m,
        b_ys_throw_undef,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: close_m,
            this: Some(del_it),
            args: Vec::new(),
        },
    );
    let te_ctor = emit(
        &mut m,
        b_ys_throw_undef,
        Op::TryGetGlobal {
            name: s_te,
            default: None,
        },
    );
    let msg = load_str(&mut m, b_ys_throw_undef, "no throw");
    let te_inst = emit(
        &mut m,
        b_ys_throw_undef,
        Op::Call {
            kind: CallKind::New,
            callee: te_ctor,
            this: None,
            args: vec![msg],
        },
    );
    emit_throw(&mut m, b_ys_throw_undef, te_inst);

    let res_t = emit(
        &mut m,
        b_ys_throw_call,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: thr_m,
            this: Some(del_it),
            args: vec![ys_exc],
        },
    );
    emit_void(
        &mut m,
        b_ys_throw_call,
        Op::ThrowIfNotObject { value: res_t },
    );
    let done_t = emit(
        &mut m,
        b_ys_throw_call,
        Op::LoadProp {
            object: res_t,
            name: s_done,
        },
    );
    let c_dt = emit(
        &mut m,
        b_ys_throw_call,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: done_t,
        },
    );
    emit_void(
        &mut m,
        b_ys_throw_call,
        Op::CondBranch {
            cond: c_dt,
            true_dest: b_ys_throw_done,
            false_dest: b_ys_throw_cont,
        },
    );
    link(&mut m, b_ys_throw_call, b_ys_throw_done);
    link(&mut m, b_ys_throw_call, b_ys_throw_cont);

    emit_void(&mut m, b_ys_throw_done, Op::Branch { dest: b_ys_after });
    link(&mut m, b_ys_throw_done, b_ys_after);

    let y2 = emit(
        &mut m,
        b_ys_throw_cont,
        Op::SuspendGenerator {
            genobj,
            value: res_t,
        },
    );
    emit_void(&mut m, b_ys_throw_cont, Op::Branch { dest: b_ys_ret_hdr });
    link(&mut m, b_ys_throw_cont, b_ys_ret_hdr);

    add_try(
        &mut m,
        f,
        vec![b_ys_yield, b_ys_ret_cont],
        b_ys_throw_catch,
        ys_exc,
    );

    // Wire `rv_phi`, `inner_phi`, `out_phi`, and `it_phi`:
    m.inst_mut(rv_phi_iid).unwrap().op = Op::Phi {
        entries: vec![phi_in(b_ys_pre, u_rv0), phi_in(b_ys_next_mode, inner_phi)],
    };
    m.inst_mut(inner_phi_iid).unwrap().op = Op::Phi {
        entries: vec![
            phi_in(b_ys_yield, y1),
            phi_in(b_ys_ret_cont, y3),
            phi_in(b_ys_throw_cont, y2),
        ],
    };

    let out_phi = emit(
        &mut m,
        b_ys_after,
        Op::Phi {
            entries: vec![phi_in(b_ys_done, ys_res), phi_in(b_ys_throw_done, res_t)],
        },
    );
    let _ = emit(
        &mut m,
        b_ys_after,
        Op::LoadProp {
            object: out_phi,
            name: s_val,
        },
    );
    emit_void(&mut m, b_ys_after, Op::Branch { dest: b_for_hdr });
    link(&mut m, b_ys_after, b_for_hdr);

    m.inst_mut(it_phi_iid).unwrap().op = Op::Phi {
        entries: vec![phi_in(b_for_pre, outer_it), phi_in(b_ys_after, next_it)],
    };

    // Outer `for..of` `IteratorClose` catch handler:
    let for_exc = add_exception_param(&mut m, b_for_catch);
    emit_outer_close(&mut m, b_for_catch);
    emit_throw(&mut m, b_for_catch, for_exc);
    let try_blocks_1 = vec![
        b_ys_pre,
        b_ys_hdr,
        b_ys_done,
        b_ys_yield,
        b_ys_ret_hdr,
        b_ys_next_mode,
        b_ys_ret_lookup,
        b_ys_ret_null,
        b_ys_ret_disp,
        b_ys_ret_undef,
        b_ys_ret_call,
        b_ys_ret_done,
        b_ys_ret_cont,
        b_ys_throw_catch,
        b_ys_throw_undef,
        b_ys_throw_call,
        b_ys_throw_done,
        b_ys_throw_cont,
        b_ys_after,
    ];
    add_try(&mut m, f, try_blocks_1, b_for_catch, for_exc);

    // 4. Post-`for..of` tail (`b_for_exit`): Hermes `try { yield p_fin; } finally { p_fin(); }`
    //    followed by a final plain `yield p_tail;`!
    let b_try_ret = add_block(&mut m, f);
    let b_try_catch = add_block(&mut m, f);
    let b_after_try = add_block(&mut m, f);
    let b_last_ret = add_block(&mut m, f);
    let b_done = add_block(&mut m, f);

    let y_try = emit(
        &mut m,
        b_for_exit,
        Op::SuspendGenerator {
            genobj,
            value: p_fin,
        },
    );
    let inst_try_yield = last_emitted_inst(&m, b_for_exit);
    let m_try = emit(&mut m, b_for_exit, Op::GetResumeMode { genobj });
    let z_try = load_number(&mut m, b_for_exit, 0.0);
    let eq_try = emit(
        &mut m,
        b_for_exit,
        Op::Compare {
            op: CmpOp::StrictEq,
            lhs: m_try,
            rhs: z_try,
        },
    );
    let c_try = emit(
        &mut m,
        b_for_exit,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: eq_try,
        },
    );
    emit_void(
        &mut m,
        b_for_exit,
        Op::CondBranch {
            cond: c_try,
            true_dest: b_try_ret,
            false_dest: b_after_try,
        },
    );
    link(&mut m, b_for_exit, b_try_ret);
    link(&mut m, b_for_exit, b_after_try);

    let _ = emit(
        &mut m,
        b_try_ret,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: p_fin,
            this: None,
            args: Vec::new(),
        },
    );
    emit_void(&mut m, b_try_ret, Op::Return { value: Some(y_try) });

    let try_exc = add_exception_param(&mut m, b_try_catch);
    let _ = emit(
        &mut m,
        b_try_catch,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: p_fin,
            this: None,
            args: Vec::new(),
        },
    );
    emit_throw(&mut m, b_try_catch, try_exc);
    add_try(&mut m, f, vec![b_for_exit, b_try_ret], b_try_catch, try_exc);

    // Normal completion `<F>` followed by final `yield p_tail;`:
    let _ = emit(
        &mut m,
        b_after_try,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: p_fin,
            this: None,
            args: Vec::new(),
        },
    );
    let y_last = emit(
        &mut m,
        b_after_try,
        Op::SuspendGenerator {
            genobj,
            value: p_tail,
        },
    );
    let inst_last_yield = last_emitted_inst(&m, b_after_try);
    let m_last = emit(&mut m, b_after_try, Op::GetResumeMode { genobj });
    let z_last = load_number(&mut m, b_after_try, 0.0);
    let eq_last = emit(
        &mut m,
        b_after_try,
        Op::Compare {
            op: CmpOp::StrictEq,
            lhs: m_last,
            rhs: z_last,
        },
    );
    let c_last = emit(
        &mut m,
        b_after_try,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: eq_last,
        },
    );
    emit_void(
        &mut m,
        b_after_try,
        Op::CondBranch {
            cond: c_last,
            true_dest: b_last_ret,
            false_dest: b_done,
        },
    );
    link(&mut m, b_after_try, b_last_ret);
    link(&mut m, b_after_try, b_done);
    emit_void(
        &mut m,
        b_last_ret,
        Op::Return {
            value: Some(y_last),
        },
    );
    let u_end = load_undef(&mut m, b_done);
    emit_void(&mut m, b_done, Op::Return { value: Some(u_end) });

    let vr = verify_module(&m);
    assert!(vr.is_ok(), "verify_module failed: {:?}", vr.errors);

    let dm = try_decompile_module(
        &m,
        &EmitOptions {
            capture_anchors: true,
            ..EmitOptions::default()
        },
    )
    .expect("decompile with anchors");

    assert!(
        !dm.text.contains("hard-fallback")
            && !dm.text.contains("CreateGenerator")
            && !dm.text.contains("__ys_ret$"),
        "expected zero fallbacks and absorbed ForOf IteratorClose in:\n{}",
        dm.text
    );
    assert!(dm.text.contains("for (const "), "{}", dm.text);
    assert!(dm.text.contains("yield* p2;"), "{}", dm.text);
    assert!(
        dm.text.contains("try {\n    yield p3;")
            && dm.text.contains("  } finally {\n    p3();\n  }"),
        "expected folded Hermes try/finally in:\n{}",
        dm.text
    );
    assert!(dm.text.contains("  yield p4;\n"), "{}", dm.text);

    // Verify `SourceAnchor` alignment across `ForOf` + `YieldStar` + subsequent plain `Yield`s!
    assert!(
        anchors_for_inst(&dm.anchors, inst_get_iter).any(|a| {
            a.precision == AnchorPrecision::Folded
                && a.target
                    == AnchorTarget::Instruction {
                        func: f,
                        inst: inst_get_iter,
                    }
                && dm.text[a.text_span.start as usize..a.text_span.end as usize]
                    .starts_with("for (")
        }),
        "ForOf must keep its GetIterator SourceAnchor: {:#?}",
        dm.anchors
    );
    assert!(
        anchors_for_inst(&dm.anchors, inst_ys_y1).any(|a| {
            a.precision == AnchorPrecision::Folded
                && dm.text[a.text_span.start as usize..a.text_span.end as usize]
                    .starts_with("yield* p2")
        }),
        "Hermes YieldStar must resolve to its primary Op::Yield anchor: {:#?}",
        dm.anchors
    );
    assert!(
        anchors_for_inst(&dm.anchors, inst_try_yield).any(|a| {
            dm.text[a.text_span.start as usize..a.text_span.end as usize].contains("yield p3")
        }),
        "subsequent in-try Yield must resolve to inst_try_yield: {:#?}",
        dm.anchors
    );
    assert!(
        anchors_for_inst(&dm.anchors, inst_last_yield).any(|a| {
            dm.text[a.text_span.start as usize..a.text_span.end as usize].contains("yield p4")
        }),
        "final Yield must resolve to inst_last_yield: {:#?}",
        dm.anchors
    );
}

#[test]
fn hermes_legacy_generator_two_nested_yield_stars_and_finally_stripped_yield_source_anchors() {
    // Nested Hermes `yield*` + `for..of` + `try/finally` provenance regression (#147):
    //   `try { yield* p1; } catch (e) { p2(e); }`
    //   `for (const x of p3) { yield* p4; yield p5; }`
    //   `try { yield p6; } finally { yield p7; }`
    //   `yield p8;`
    // Verifies:
    // 1. Two `yield*` sites at different nesting depths (`try` vs `for..of`) resolve their
    //    `SourceAnchor`s in exact Stage-C emission order (`[p1, p4]`, never swapped to `[p4, p1]`);
    // 2. Neither Hermes `yield*` consumes `iter_insts`, so `for (const ... of p3)` retains
    //    its exact `Op::GetIterator` anchor;
    // 3. `fold_finally` stripping duplicated `yield p7` copies from the early `.return()` exit
    //    and catch handler (#147) does not shift or desynchronize `yield p7` or `yield p8`!
    use erek_decompile::anchor::anchors_for_inst;
    use erek_decompile::{AnchorPrecision, AnchorTarget, try_decompile_module};
    use erek_ir::{BlockId, Edge, EdgeKind, InstId};

    let phi_in = |pred: BlockId, val: ValueId| -> PhiInput {
        PhiInput::new(
            Edge {
                from: pred,
                kind: EdgeKind::Normal,
            },
            val,
        )
    };
    fn last_emitted_inst(m: &Module, b: BlockId) -> InstId {
        *m.block(b).unwrap().insts.last().unwrap()
    }

    let mut m = mk_module();
    let f = add_hermes_func(&mut m, "twoNestedYsGen", FunctionKind::Generator);
    let _this = add_param(&mut m, f);
    let p_del_a = add_param(&mut m, f); // p1
    let p_catch_fn = add_param(&mut m, f); // p2
    let p_xs = add_param(&mut m, f); // p3
    let p_del_b = add_param(&mut m, f); // p4
    let p_yc = add_param(&mut m, f); // p5
    let p_yt = add_param(&mut m, f); // p6
    let p_yf = add_param(&mut m, f); // p7
    let p_yd = add_param(&mut m, f); // p8

    let s_next = m.sym.intern("next");
    let s_done = m.sym.intern("done");
    let s_val = m.sym.intern("value");
    let s_ret = m.sym.intern("return");
    let s_thr = m.sym.intern("throw");
    let s_sym = m.sym.intern("Symbol");
    let s_iter = m.sym.intern("iterator");
    let s_te = m.sym.intern("TypeError");

    // Helper: emit a complete Hermes `v96` `yield* <delegate>` loop from `b_pre` to `b_after`,
    // returning `(inst_primary_y1, all_site_blocks)`.
    let emit_ys_site = |m: &mut Module,
                        genobj: ValueId,
                        delegate: ValueId,
                        b_pre: BlockId,
                        b_after: BlockId,
                        outer_close_it: Option<ValueId>|
     -> (InstId, Vec<BlockId>) {
        let sym_g = emit(
            m,
            b_pre,
            Op::TryGetGlobal {
                name: s_sym,
                default: None,
            },
        );
        let sym_iter = emit(
            m,
            b_pre,
            Op::LoadProp {
                object: sym_g,
                name: s_iter,
            },
        );
        let del_fn = emit(
            m,
            b_pre,
            Op::LoadPropDyn {
                object: delegate,
                key: sym_iter,
            },
        );
        let del_it = emit(
            m,
            b_pre,
            Op::Call {
                kind: CallKind::Dynamic,
                callee: del_fn,
                this: Some(delegate),
                args: Vec::new(),
            },
        );
        emit_void(m, b_pre, Op::ThrowIfNotObject { value: del_it });
        let del_next = emit(
            m,
            b_pre,
            Op::LoadProp {
                object: del_it,
                name: s_next,
            },
        );
        let u_rv0 = load_undef(m, b_pre);

        let b_hdr = add_block(m, f);
        let b_done = add_block(m, f);
        let b_yield = add_block(m, f);
        let b_ret_hdr = add_block(m, f);
        let b_next_mode = add_block(m, f);
        let b_ret_lookup = add_block(m, f);
        let b_ret_undef = add_block(m, f);
        let b_ret_call = add_block(m, f);
        let b_ret_done = add_block(m, f);
        let b_ret_cont = add_block(m, f);
        let b_thr_catch = add_block(m, f);
        let b_thr_undef = add_block(m, f);
        let b_thr_call = add_block(m, f);
        let b_thr_done = add_block(m, f);
        let b_thr_cont = add_block(m, f);

        emit_void(m, b_pre, Op::Branch { dest: b_hdr });
        link(m, b_pre, b_hdr);

        let rv_phi = emit(
            m,
            b_hdr,
            Op::Phi {
                entries: Vec::new(),
            },
        );
        let rv_phi_iid = last_emitted_inst(m, b_hdr);
        let ys_res = emit(
            m,
            b_hdr,
            Op::Call {
                kind: CallKind::Dynamic,
                callee: del_next,
                this: Some(del_it),
                args: vec![rv_phi],
            },
        );
        emit_void(m, b_hdr, Op::ThrowIfNotObject { value: ys_res });
        let ys_done = emit(
            m,
            b_hdr,
            Op::LoadProp {
                object: ys_res,
                name: s_done,
            },
        );
        let ys_dc = emit(
            m,
            b_hdr,
            Op::UnaryOp {
                op: UnOp::IsTrue,
                operand: ys_done,
            },
        );
        emit_void(
            m,
            b_hdr,
            Op::CondBranch {
                cond: ys_dc,
                true_dest: b_done,
                false_dest: b_yield,
            },
        );
        link(m, b_hdr, b_done);
        link(m, b_hdr, b_yield);

        let _ = load_undef(m, b_done);
        emit_void(m, b_done, Op::Branch { dest: b_after });
        link(m, b_done, b_after);

        let y1 = emit(
            m,
            b_yield,
            Op::SuspendGenerator {
                genobj,
                value: ys_res,
            },
        );
        let inst_y1 = last_emitted_inst(m, b_yield);
        emit_void(m, b_yield, Op::Branch { dest: b_ret_hdr });
        link(m, b_yield, b_ret_hdr);

        let inner_phi = emit(
            m,
            b_ret_hdr,
            Op::Phi {
                entries: Vec::new(),
            },
        );
        let inner_phi_iid = last_emitted_inst(m, b_ret_hdr);
        let m_ys = emit(m, b_ret_hdr, Op::GetResumeMode { genobj });
        let z_ys = load_number(m, b_ret_hdr, 0.0);
        let neq_ys = emit(
            m,
            b_ret_hdr,
            Op::Compare {
                op: CmpOp::StrictNotEq,
                lhs: m_ys,
                rhs: z_ys,
            },
        );
        let c_ys = emit(
            m,
            b_ret_hdr,
            Op::UnaryOp {
                op: UnOp::IsTrue,
                operand: neq_ys,
            },
        );
        emit_void(
            m,
            b_ret_hdr,
            Op::CondBranch {
                cond: c_ys,
                true_dest: b_next_mode,
                false_dest: b_ret_lookup,
            },
        );
        link(m, b_ret_hdr, b_next_mode);
        link(m, b_ret_hdr, b_ret_lookup);

        let _ = load_undef(m, b_next_mode);
        emit_void(m, b_next_mode, Op::Branch { dest: b_hdr });
        link(m, b_next_mode, b_hdr);

        let ret_m_raw = emit(
            m,
            b_ret_lookup,
            Op::LoadProp {
                object: del_it,
                name: s_ret,
            },
        );
        let b_ret_null = add_block(m, f);
        let b_ret_disp = add_block(m, f);
        let u_rl = load_undef(m, b_ret_lookup);
        let eq_rl = emit(
            m,
            b_ret_lookup,
            Op::Compare {
                op: CmpOp::StrictEq,
                lhs: ret_m_raw,
                rhs: u_rl,
            },
        );
        let c_rl = emit(
            m,
            b_ret_lookup,
            Op::UnaryOp {
                op: UnOp::IsTrue,
                operand: eq_rl,
            },
        );
        emit_void(
            m,
            b_ret_lookup,
            Op::CondBranch {
                cond: c_rl,
                true_dest: b_ret_null,
                false_dest: b_ret_disp,
            },
        );
        link(m, b_ret_lookup, b_ret_null);
        link(m, b_ret_lookup, b_ret_disp);
        let u_rn = load_undef(m, b_ret_null);
        emit_void(m, b_ret_null, Op::Branch { dest: b_ret_disp });
        link(m, b_ret_null, b_ret_disp);

        let ret_m = emit(
            m,
            b_ret_disp,
            Op::Phi {
                entries: vec![phi_in(b_ret_lookup, ret_m_raw), phi_in(b_ret_null, u_rn)],
            },
        );
        let u_rd = load_undef(m, b_ret_disp);
        let eq_rd = emit(
            m,
            b_ret_disp,
            Op::Compare {
                op: CmpOp::StrictEq,
                lhs: ret_m,
                rhs: u_rd,
            },
        );
        let c_rd = emit(
            m,
            b_ret_disp,
            Op::UnaryOp {
                op: UnOp::IsTrue,
                operand: eq_rd,
            },
        );
        emit_void(
            m,
            b_ret_disp,
            Op::CondBranch {
                cond: c_rd,
                true_dest: b_ret_undef,
                false_dest: b_ret_call,
            },
        );
        link(m, b_ret_disp, b_ret_undef);
        link(m, b_ret_disp, b_ret_call);

        let emit_close = |m: &mut Module, b: BlockId| {
            if let Some(oit) = outer_close_it {
                let _ = emit(m, b, Op::IteratorReturn { iterator: oit });
            }
        };
        emit_close(m, b_ret_undef);
        emit_void(
            m,
            b_ret_undef,
            Op::Return {
                value: Some(inner_phi),
            },
        );

        let ret_r = emit(
            m,
            b_ret_call,
            Op::Call {
                kind: CallKind::Dynamic,
                callee: ret_m,
                this: Some(del_it),
                args: vec![inner_phi],
            },
        );
        emit_void(m, b_ret_call, Op::ThrowIfNotObject { value: ret_r });
        let done_r = emit(
            m,
            b_ret_call,
            Op::LoadProp {
                object: ret_r,
                name: s_done,
            },
        );
        let c_dr = emit(
            m,
            b_ret_call,
            Op::UnaryOp {
                op: UnOp::IsTrue,
                operand: done_r,
            },
        );
        emit_void(
            m,
            b_ret_call,
            Op::CondBranch {
                cond: c_dr,
                true_dest: b_ret_done,
                false_dest: b_ret_cont,
            },
        );
        link(m, b_ret_call, b_ret_done);
        link(m, b_ret_call, b_ret_cont);

        let ret_v = emit(
            m,
            b_ret_done,
            Op::LoadProp {
                object: ret_r,
                name: s_val,
            },
        );
        emit_close(m, b_ret_done);
        emit_void(m, b_ret_done, Op::Return { value: Some(ret_v) });

        let y3 = emit(
            m,
            b_ret_cont,
            Op::SuspendGenerator {
                genobj,
                value: ret_r,
            },
        );
        emit_void(m, b_ret_cont, Op::Branch { dest: b_ret_hdr });
        link(m, b_ret_cont, b_ret_hdr);

        let ys_exc = add_exception_param(m, b_thr_catch);
        let thr_m = emit(
            m,
            b_thr_catch,
            Op::LoadProp {
                object: del_it,
                name: s_thr,
            },
        );
        let u_tc = load_undef(m, b_thr_catch);
        let eq_tc = emit(
            m,
            b_thr_catch,
            Op::Compare {
                op: CmpOp::StrictEq,
                lhs: thr_m,
                rhs: u_tc,
            },
        );
        let c_tc = emit(
            m,
            b_thr_catch,
            Op::UnaryOp {
                op: UnOp::IsTrue,
                operand: eq_tc,
            },
        );
        emit_void(
            m,
            b_thr_catch,
            Op::CondBranch {
                cond: c_tc,
                true_dest: b_thr_undef,
                false_dest: b_thr_call,
            },
        );
        link(m, b_thr_catch, b_thr_undef);
        link(m, b_thr_catch, b_thr_call);

        let close_m = emit(
            m,
            b_thr_undef,
            Op::LoadProp {
                object: del_it,
                name: s_ret,
            },
        );
        let _ = emit(
            m,
            b_thr_undef,
            Op::Call {
                kind: CallKind::Dynamic,
                callee: close_m,
                this: Some(del_it),
                args: Vec::new(),
            },
        );
        let te_ctor = emit(
            m,
            b_thr_undef,
            Op::TryGetGlobal {
                name: s_te,
                default: None,
            },
        );
        let msg = load_str(m, b_thr_undef, "no throw");
        let te_inst = emit(
            m,
            b_thr_undef,
            Op::Call {
                kind: CallKind::New,
                callee: te_ctor,
                this: None,
                args: vec![msg],
            },
        );
        emit_throw(m, b_thr_undef, te_inst);

        let res_t = emit(
            m,
            b_thr_call,
            Op::Call {
                kind: CallKind::Dynamic,
                callee: thr_m,
                this: Some(del_it),
                args: vec![ys_exc],
            },
        );
        emit_void(m, b_thr_call, Op::ThrowIfNotObject { value: res_t });
        let done_t = emit(
            m,
            b_thr_call,
            Op::LoadProp {
                object: res_t,
                name: s_done,
            },
        );
        let c_dt = emit(
            m,
            b_thr_call,
            Op::UnaryOp {
                op: UnOp::IsTrue,
                operand: done_t,
            },
        );
        emit_void(
            m,
            b_thr_call,
            Op::CondBranch {
                cond: c_dt,
                true_dest: b_thr_done,
                false_dest: b_thr_cont,
            },
        );
        link(m, b_thr_call, b_thr_done);
        link(m, b_thr_call, b_thr_cont);

        emit_void(m, b_thr_done, Op::Branch { dest: b_after });
        link(m, b_thr_done, b_after);

        let y2 = emit(
            m,
            b_thr_cont,
            Op::SuspendGenerator {
                genobj,
                value: res_t,
            },
        );
        emit_void(m, b_thr_cont, Op::Branch { dest: b_ret_hdr });
        link(m, b_thr_cont, b_ret_hdr);

        add_try(m, f, vec![b_yield, b_ret_cont], b_thr_catch, ys_exc);

        m.inst_mut(rv_phi_iid).unwrap().op = Op::Phi {
            entries: vec![phi_in(b_pre, u_rv0), phi_in(b_next_mode, inner_phi)],
        };
        m.inst_mut(inner_phi_iid).unwrap().op = Op::Phi {
            entries: vec![
                phi_in(b_yield, y1),
                phi_in(b_ret_cont, y3),
                phi_in(b_thr_cont, y2),
            ],
        };
        let out_phi = emit(
            m,
            b_after,
            Op::Phi {
                entries: vec![phi_in(b_done, ys_res), phi_in(b_thr_done, res_t)],
            },
        );
        let _ = emit(
            m,
            b_after,
            Op::LoadProp {
                object: out_phi,
                name: s_val,
            },
        );
        let all_blks = vec![
            b_pre,
            b_hdr,
            b_done,
            b_yield,
            b_ret_hdr,
            b_next_mode,
            b_ret_lookup,
            b_ret_null,
            b_ret_disp,
            b_ret_undef,
            b_ret_call,
            b_ret_done,
            b_ret_cont,
            b_thr_catch,
            b_thr_undef,
            b_thr_call,
            b_thr_done,
            b_thr_cont,
            b_after,
        ];
        (inst_y1, all_blks)
    };

    // Helper: emit a Hermes guarded plain `yield <val>;` at the end of `b_cur`,
    // branching to `b_next` on normal resume. Returns `(inst_yield, b_early_ret)`.
    let emit_guarded_yield = |m: &mut Module,
                              genobj: ValueId,
                              val: ValueId,
                              b_cur: BlockId,
                              b_next: BlockId|
     -> (InstId, BlockId) {
        let b_ret = add_block(m, f);
        let yv = emit(m, b_cur, Op::SuspendGenerator { genobj, value: val });
        let iid = last_emitted_inst(m, b_cur);
        let md = emit(m, b_cur, Op::GetResumeMode { genobj });
        let z = load_number(m, b_cur, 0.0);
        let eq = emit(
            m,
            b_cur,
            Op::Compare {
                op: CmpOp::StrictEq,
                lhs: md,
                rhs: z,
            },
        );
        let c = emit(
            m,
            b_cur,
            Op::UnaryOp {
                op: UnOp::IsTrue,
                operand: eq,
            },
        );
        emit_void(
            m,
            b_cur,
            Op::CondBranch {
                cond: c,
                true_dest: b_ret,
                false_dest: b_next,
            },
        );
        link(m, b_cur, b_ret);
        link(m, b_cur, b_next);
        emit_void(m, b_ret, Op::Return { value: Some(yv) });
        (iid, b_ret)
    };

    // 1. Entry `.return()` guard:
    let b_entry = entry_of(&m, f);
    let b_entry_ret = add_block(&mut m, f);
    let b_ys_a_pre = add_block(&mut m, f);
    let func_self = load_undef(&mut m, b_entry);
    let genobj = emit(&mut m, b_entry, Op::CreateGenerator { func: func_self });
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
            false_dest: b_ys_a_pre,
        },
    );
    link(&mut m, b_entry, b_entry_ret);
    link(&mut m, b_entry, b_ys_a_pre);
    let u0 = load_undef(&mut m, b_entry_ret);
    emit_void(&mut m, b_entry_ret, Op::Return { value: Some(u0) });

    // 2. `try { yield* p_del_a; } catch (e) { p_catch_fn(e); }` -> `b_for_pre`:
    let b_ys_a_after = add_block(&mut m, f);
    let b_try_a_catch = add_block(&mut m, f);
    let b_for_pre = add_block(&mut m, f);
    let (inst_ys_a, ys_a_blocks) =
        emit_ys_site(&mut m, genobj, p_del_a, b_ys_a_pre, b_ys_a_after, None);
    emit_void(&mut m, b_ys_a_after, Op::Branch { dest: b_for_pre });
    link(&mut m, b_ys_a_after, b_for_pre);

    let exc_a = add_exception_param(&mut m, b_try_a_catch);
    let ca_res = emit(
        &mut m,
        b_try_a_catch,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: p_catch_fn,
            this: None,
            args: vec![exc_a],
        },
    );
    emit_void(
        &mut m,
        b_try_a_catch,
        Op::Return {
            value: Some(ca_res),
        },
    );
    add_try(&mut m, f, ys_a_blocks, b_try_a_catch, exc_a);

    // 3. `for (const x of p_xs) { p_catch_fn(x); yield* p_del_b; yield p_yc; }`:
    let outer_it = emit(&mut m, b_for_pre, Op::GetIterator { obj: p_xs });
    let inst_get_iter = last_emitted_inst(&m, b_for_pre);
    let outer_next_m = emit(
        &mut m,
        b_for_pre,
        Op::LoadProp {
            object: outer_it,
            name: s_next,
        },
    );
    let b_for_hdr = add_block(&mut m, f);
    emit_void(&mut m, b_for_pre, Op::Branch { dest: b_for_hdr });
    link(&mut m, b_for_pre, b_for_hdr);

    let b_for_done = add_block(&mut m, f);
    let b_for_next = add_block(&mut m, f);
    let b_for_join = add_block(&mut m, f);
    let b_for_exit = add_block(&mut m, f);
    let b_ys_b_pre = add_block(&mut m, f);
    let b_ys_b_after = add_block(&mut m, f);
    let b_for_back = add_block(&mut m, f);
    let b_for_catch = add_block(&mut m, f);

    let it_phi = emit(
        &mut m,
        b_for_hdr,
        Op::Phi {
            entries: Vec::new(),
        },
    );
    let it_phi_iid = last_emitted_inst(&m, b_for_hdr);
    let outer_res = emit(
        &mut m,
        b_for_hdr,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: outer_next_m,
            this: Some(it_phi),
            args: Vec::new(),
        },
    );
    let outer_done = emit(
        &mut m,
        b_for_hdr,
        Op::LoadProp {
            object: outer_res,
            name: s_done,
        },
    );
    let outer_dc = emit(
        &mut m,
        b_for_hdr,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: outer_done,
        },
    );
    emit_void(
        &mut m,
        b_for_hdr,
        Op::CondBranch {
            cond: outer_dc,
            true_dest: b_for_done,
            false_dest: b_for_next,
        },
    );
    link(&mut m, b_for_hdr, b_for_done);
    link(&mut m, b_for_hdr, b_for_next);

    let u_done = load_undef(&mut m, b_for_done);
    emit_void(&mut m, b_for_done, Op::Branch { dest: b_for_join });
    link(&mut m, b_for_done, b_for_join);

    let outer_elem = emit(
        &mut m,
        b_for_next,
        Op::LoadProp {
            object: outer_res,
            name: s_val,
        },
    );
    emit_void(&mut m, b_for_next, Op::Branch { dest: b_for_join });
    link(&mut m, b_for_next, b_for_join);

    let val_phi = emit(
        &mut m,
        b_for_join,
        Op::Phi {
            entries: vec![phi_in(b_for_done, u_done), phi_in(b_for_next, outer_elem)],
        },
    );
    let next_it = emit(
        &mut m,
        b_for_join,
        Op::Phi {
            entries: vec![phi_in(b_for_done, u_done), phi_in(b_for_next, it_phi)],
        },
    );
    let u_chk = load_undef(&mut m, b_for_join);
    let eq_exit = emit(
        &mut m,
        b_for_join,
        Op::Compare {
            op: CmpOp::StrictEq,
            lhs: next_it,
            rhs: u_chk,
        },
    );
    let c_exit = emit(
        &mut m,
        b_for_join,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: eq_exit,
        },
    );
    emit_void(
        &mut m,
        b_for_join,
        Op::CondBranch {
            cond: c_exit,
            true_dest: b_for_exit,
            false_dest: b_ys_b_pre,
        },
    );
    link(&mut m, b_for_join, b_for_exit);
    link(&mut m, b_for_join, b_ys_b_pre);

    let _ = emit(
        &mut m,
        b_ys_b_pre,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: p_catch_fn,
            this: None,
            args: vec![val_phi],
        },
    );
    let (inst_ys_b, mut ys_b_blocks) = emit_ys_site(
        &mut m,
        genobj,
        p_del_b,
        b_ys_b_pre,
        b_ys_b_after,
        Some(next_it),
    );
    // Followed inside `for..of` by `yield p_yc;` (whose `.return()` arm closes `next_it`!):
    let b_yc_ret = add_block(&mut m, f);
    let y_c = emit(
        &mut m,
        b_ys_b_after,
        Op::SuspendGenerator {
            genobj,
            value: p_yc,
        },
    );
    let inst_yield_c = last_emitted_inst(&m, b_ys_b_after);
    let m_yc = emit(&mut m, b_ys_b_after, Op::GetResumeMode { genobj });
    let z_yc = load_number(&mut m, b_ys_b_after, 0.0);
    let eq_yc = emit(
        &mut m,
        b_ys_b_after,
        Op::Compare {
            op: CmpOp::StrictEq,
            lhs: m_yc,
            rhs: z_yc,
        },
    );
    let c_yc = emit(
        &mut m,
        b_ys_b_after,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: eq_yc,
        },
    );
    emit_void(
        &mut m,
        b_ys_b_after,
        Op::CondBranch {
            cond: c_yc,
            true_dest: b_yc_ret,
            false_dest: b_for_back,
        },
    );
    link(&mut m, b_ys_b_after, b_yc_ret);
    link(&mut m, b_ys_b_after, b_for_back);
    emit_void(&mut m, b_yc_ret, Op::Return { value: Some(y_c) });

    emit_void(&mut m, b_for_back, Op::Branch { dest: b_for_hdr });
    link(&mut m, b_for_back, b_for_hdr);
    m.inst_mut(it_phi_iid).unwrap().op = Op::Phi {
        entries: vec![phi_in(b_for_pre, outer_it), phi_in(b_for_back, next_it)],
    };

    let for_exc = add_exception_param(&mut m, b_for_catch);
    let _ = emit(
        &mut m,
        b_for_catch,
        Op::IteratorReturn { iterator: next_it },
    );
    emit_throw(&mut m, b_for_catch, for_exc);
    ys_b_blocks.push(b_yc_ret);
    ys_b_blocks.push(b_for_back);
    add_try(&mut m, f, ys_b_blocks, b_for_catch, for_exc);

    // 4. `try { yield p_yt; } finally { yield p_yf; } yield p_yd;` (#147):
    //    `yield p_yf` appears THREE times in IR (early `.return()` exit, catch handler,
    //    and normal completion `b_after_fin`); `hbc_legacy_gen` strips the two duplicate
    //    copies and leaves ONLY `b_after_fin`'s `yield p_yf` in `finally`!
    let b_yt_early = add_block(&mut m, f);
    let b_yt_catch = add_block(&mut m, f);
    let b_yt_catch_rethrow = add_block(&mut m, f);
    let b_after_fin = add_block(&mut m, f);
    let b_tail_yd = add_block(&mut m, f);
    let b_end = add_block(&mut m, f);

    let y_t = emit(
        &mut m,
        b_for_exit,
        Op::SuspendGenerator {
            genobj,
            value: p_yt,
        },
    );
    let inst_yield_t = last_emitted_inst(&m, b_for_exit);
    let m_yt = emit(&mut m, b_for_exit, Op::GetResumeMode { genobj });
    let z_yt = load_number(&mut m, b_for_exit, 0.0);
    let eq_yt = emit(
        &mut m,
        b_for_exit,
        Op::Compare {
            op: CmpOp::StrictEq,
            lhs: m_yt,
            rhs: z_yt,
        },
    );
    let c_yt = emit(
        &mut m,
        b_for_exit,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: eq_yt,
        },
    );
    emit_void(
        &mut m,
        b_for_exit,
        Op::CondBranch {
            cond: c_yt,
            true_dest: b_yt_early,
            false_dest: b_after_fin,
        },
    );
    link(&mut m, b_for_exit, b_yt_early);
    link(&mut m, b_for_exit, b_after_fin);

    // Early `.return()` exit runs duplicated `finally` (`yield p_yf`) then `return y_t;`:
    let b_yt_early_after = add_block(&mut m, f);
    let (inst_early_yf, b_yt_early_yf_ret) =
        emit_guarded_yield(&mut m, genobj, p_yf, b_yt_early, b_yt_early_after);
    emit_void(&mut m, b_yt_early_after, Op::Return { value: Some(y_t) });

    // Catch handler runs `finally` (`yield p_yf`, moved into `Try.finally` by `hbc_legacy_gen`)
    // then `throw yt_exc;`:
    let yt_exc = add_exception_param(&mut m, b_yt_catch);
    let (inst_catch_yf, _b_yt_catch_yf_ret) =
        emit_guarded_yield(&mut m, genobj, p_yf, b_yt_catch, b_yt_catch_rethrow);
    emit_throw(&mut m, b_yt_catch_rethrow, yt_exc);
    add_try(
        &mut m,
        f,
        vec![b_for_exit, b_yt_early, b_yt_early_yf_ret, b_yt_early_after],
        b_yt_catch,
        yt_exc,
    );

    // Normal completion duplicated `finally` (`yield p_yf`, stripped!) -> `b_tail_yd` (`yield p_yd`):
    let (inst_norm_yf, _) = emit_guarded_yield(&mut m, genobj, p_yf, b_after_fin, b_tail_yd);
    let (inst_yield_d, _) = emit_guarded_yield(&mut m, genobj, p_yd, b_tail_yd, b_end);
    let u_end = load_undef(&mut m, b_end);
    emit_void(&mut m, b_end, Op::Return { value: Some(u_end) });

    let vr = verify_module(&m);
    assert!(vr.is_ok(), "verify_module failed: {:?}", vr.errors);

    let dm = try_decompile_module(
        &m,
        &EmitOptions {
            capture_anchors: true,
            ..EmitOptions::default()
        },
    )
    .expect("decompile with anchors");

    assert!(
        !dm.text.contains("hard-fallback")
            && !dm.text.contains("CreateGenerator")
            && !dm.text.contains("__erek_ys_"),
        "expected clean emission with zero leaked markers:\n{}",
        dm.text
    );
    assert!(dm.text.contains("yield* p1;"), "{}", dm.text);
    assert!(dm.text.contains("for (const "), "{}", dm.text);
    assert!(dm.text.contains("yield* p4;"), "{}", dm.text);
    assert!(dm.text.contains("yield p5;"), "{}", dm.text);
    assert!(
        dm.text.contains("try {\n    yield p6;")
            && dm.text.contains("  } finally {\n    yield p7;\n  }"),
        "expected folded Hermes try/finally containing yield p7:\n{}",
        dm.text
    );
    assert!(dm.text.contains("  yield p8;\n"), "{}", dm.text);

    // `yield* p1` (inside `try`) and `yield* p4` (inside `for..of`) MUST resolve (#147)
    // to `inst_ys_a` and `inst_ys_b` respectively in Stage-C emission order!
    assert!(
        anchors_for_inst(&dm.anchors, inst_ys_a).any(|a| {
            a.precision == AnchorPrecision::Folded
                && a.target
                    == AnchorTarget::Instruction {
                        func: f,
                        inst: inst_ys_a,
                    }
                && dm.text[a.text_span.start as usize..a.text_span.end as usize]
                    .starts_with("yield* p1")
        }),
        "first nested yield* p1 must anchor to inst_ys_a (not swapped!): {:#?}\n{}",
        dm.anchors,
        dm.text
    );
    assert!(
        anchors_for_inst(&dm.anchors, inst_get_iter).any(|a| {
            a.precision == AnchorPrecision::Folded
                && dm.text[a.text_span.start as usize..a.text_span.end as usize]
                    .starts_with("for (")
        }),
        "ForOf must keep its GetIterator SourceAnchor: {:#?}",
        dm.anchors
    );
    assert!(
        anchors_for_inst(&dm.anchors, inst_ys_b).any(|a| {
            a.precision == AnchorPrecision::Folded
                && a.target
                    == AnchorTarget::Instruction {
                        func: f,
                        inst: inst_ys_b,
                    }
                && dm.text[a.text_span.start as usize..a.text_span.end as usize]
                    .starts_with("yield* p4")
        }),
        "second nested yield* p4 must anchor to inst_ys_b: {:#?}",
        dm.anchors
    );
    assert!(
        anchors_for_inst(&dm.anchors, inst_yield_c).any(|a| {
            dm.text[a.text_span.start as usize..a.text_span.end as usize].contains("yield p5")
        }),
        "in-loop yield p5 must anchor to inst_yield_c: {:#?}",
        dm.anchors
    );
    assert!(
        anchors_for_inst(&dm.anchors, inst_yield_t).any(|a| {
            dm.text[a.text_span.start as usize..a.text_span.end as usize].contains("yield p6")
        }),
        "in-try yield p6 must anchor to inst_yield_t: {:#?}",
        dm.anchors
    );
    // After `finally` stripping eliminated the two duplicated `yield p7` copies (#147)
    // (`inst_early_yf` and `inst_norm_yf`), the surviving `yield p7` in `finally`
    // (`inst_catch_yf`) and trailing `yield p8` (`inst_yield_d`) MUST anchor to their
    // own exact `InstId`s with zero queue drift!
    assert_eq!(anchors_for_inst(&dm.anchors, inst_early_yf).count(), 0);
    assert_eq!(anchors_for_inst(&dm.anchors, inst_norm_yf).count(), 0);
    assert!(
        anchors_for_inst(&dm.anchors, inst_catch_yf).any(|a| {
            dm.text[a.text_span.start as usize..a.text_span.end as usize].contains("yield p7")
        }),
        "surviving finally yield p7 must anchor to inst_catch_yf: {:#?}",
        dm.anchors
    );
    assert!(
        anchors_for_inst(&dm.anchors, inst_yield_d).any(|a| {
            dm.text[a.text_span.start as usize..a.text_span.end as usize].contains("yield p8")
        }),
        "trailing yield p8 must anchor to inst_yield_d (zero drift after finally stripping!): {:#?}",
        dm.anchors
    );
}

#[test]
fn unfolded_manual_get_iterator_never_shifts_for_of_or_yield_star_source_anchors() {
    use erek_decompile::anchor::{AnchorPrecision, AnchorTarget, anchors_for_inst};
    use erek_decompile::emit::try_decompile_module;
    use erek_ir::{Edge, EdgeKind};
    let phi_in = |pred: BlockId, val: ValueId| -> PhiInput {
        PhiInput::new(
            Edge {
                from: pred,
                kind: EdgeKind::Normal,
            },
            val,
        )
    };

    // Provenance queue alignment (#147):
    // 1. `const manual_it = p1[Symbol.iterator](); manual_it.next();` (`Op::GetIterator` -> `inst_manual_iter`,
    //    NOT folded into `for..of`!)
    // 2. `for (const x of p2) { p3(x); yield* p4; yield p5; }`
    //    - `p2` `Op::GetIterator` (`inst_for_of_iter`) MUST anchor `for (const ... of p2)`
    //      (NOT shifted by `inst_manual_iter`!)
    //    - `p4` `[Symbol.iterator]` `Op::SuspendGenerator` (`inst_ys`) MUST anchor `yield* p4`
    //    - `p5` `Op::SuspendGenerator` (`inst_plain_yield`) MUST anchor `yield p5`!
    let mut m = mk_module();
    let f = add_hermes_func(
        &mut m,
        "genManualIterBeforeForOfAndYieldStar",
        FunctionKind::Generator,
    );
    let _this = add_param(&mut m, f);
    let p_manual = add_param(&mut m, f);
    let p_xs = add_param(&mut m, f);
    let p_sink = add_param(&mut m, f);
    let p_del = add_param(&mut m, f);
    let p_y = add_param(&mut m, f);

    let s_sym = m.sym.intern("Symbol");
    let s_iter = m.sym.intern("iterator");
    let s_next = m.sym.intern("next");
    let s_ret = m.sym.intern("return");
    let s_thr = m.sym.intern("throw");
    let s_done = m.sym.intern("done");
    let s_val = m.sym.intern("value");
    let s_te = m.sym.intern("TypeError");

    let b_entry = entry_of(&m, f);
    let b_entry_ret = add_block(&mut m, f);
    let b_body = add_block(&mut m, f);

    let func_self = load_undef(&mut m, b_entry);
    let genobj = emit(&mut m, b_entry, Op::CreateGenerator { func: func_self });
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
            false_dest: b_body,
        },
    );
    link(&mut m, b_entry, b_entry_ret);
    link(&mut m, b_entry, b_body);
    let u0 = load_undef(&mut m, b_entry_ret);
    emit_void(&mut m, b_entry_ret, Op::Return { value: Some(u0) });

    // Unfolded manual `Op::GetIterator` on `p_manual`:
    let manual_it = emit(&mut m, b_body, Op::GetIterator { obj: p_manual });
    let inst_manual_iter = {
        let blk = m.block(b_body).unwrap();
        *blk.insts.last().unwrap()
    };
    let manual_next = emit(
        &mut m,
        b_body,
        Op::LoadProp {
            object: manual_it,
            name: s_next,
        },
    );
    let manual_step = emit(
        &mut m,
        b_body,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: manual_next,
            this: Some(manual_it),
            args: Vec::new(),
        },
    );
    let _ = emit(
        &mut m,
        b_body,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: p_sink,
            this: None,
            args: vec![manual_step],
        },
    );

    // Folded `for (const x of p_xs)` using `Op::GetIterator`:
    let outer_it = emit(&mut m, b_body, Op::GetIterator { obj: p_xs });
    let inst_for_of_iter = {
        let blk = m.block(b_body).unwrap();
        *blk.insts.last().unwrap()
    };
    let outer_next_m = emit(
        &mut m,
        b_body,
        Op::LoadProp {
            object: outer_it,
            name: s_next,
        },
    );
    let b_for_hdr = add_block(&mut m, f);
    emit_void(&mut m, b_body, Op::Branch { dest: b_for_hdr });
    link(&mut m, b_body, b_for_hdr);

    let b_for_done = add_block(&mut m, f);
    let b_for_next = add_block(&mut m, f);
    let b_for_join = add_block(&mut m, f);
    let b_for_exit = add_block(&mut m, f);
    let b_ys_pre = add_block(&mut m, f);
    let b_ys_after = add_block(&mut m, f);
    let b_for_back = add_block(&mut m, f);
    let b_for_catch = add_block(&mut m, f);

    let it_phi = emit(
        &mut m,
        b_for_hdr,
        Op::Phi {
            entries: Vec::new(),
        },
    );
    let it_phi_iid = *m.block(b_for_hdr).unwrap().insts.last().unwrap();
    let outer_res = emit(
        &mut m,
        b_for_hdr,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: outer_next_m,
            this: Some(it_phi),
            args: Vec::new(),
        },
    );
    let outer_done = emit(
        &mut m,
        b_for_hdr,
        Op::LoadProp {
            object: outer_res,
            name: s_done,
        },
    );
    let outer_dc = emit(
        &mut m,
        b_for_hdr,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: outer_done,
        },
    );
    emit_void(
        &mut m,
        b_for_hdr,
        Op::CondBranch {
            cond: outer_dc,
            true_dest: b_for_done,
            false_dest: b_for_next,
        },
    );
    link(&mut m, b_for_hdr, b_for_done);
    link(&mut m, b_for_hdr, b_for_next);

    let u_done = load_undef(&mut m, b_for_done);
    emit_void(&mut m, b_for_done, Op::Branch { dest: b_for_join });
    link(&mut m, b_for_done, b_for_join);

    let outer_elem = emit(
        &mut m,
        b_for_next,
        Op::LoadProp {
            object: outer_res,
            name: s_val,
        },
    );
    emit_void(&mut m, b_for_next, Op::Branch { dest: b_for_join });
    link(&mut m, b_for_next, b_for_join);

    let val_phi = emit(
        &mut m,
        b_for_join,
        Op::Phi {
            entries: vec![phi_in(b_for_done, u_done), phi_in(b_for_next, outer_elem)],
        },
    );
    let next_it = emit(
        &mut m,
        b_for_join,
        Op::Phi {
            entries: vec![phi_in(b_for_done, u_done), phi_in(b_for_next, it_phi)],
        },
    );
    let u_chk = load_undef(&mut m, b_for_join);
    let eq_exit = emit(
        &mut m,
        b_for_join,
        Op::Compare {
            op: CmpOp::StrictEq,
            lhs: next_it,
            rhs: u_chk,
        },
    );
    let c_exit = emit(
        &mut m,
        b_for_join,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: eq_exit,
        },
    );
    emit_void(
        &mut m,
        b_for_join,
        Op::CondBranch {
            cond: c_exit,
            true_dest: b_for_exit,
            false_dest: b_ys_pre,
        },
    );
    link(&mut m, b_for_join, b_for_exit);
    link(&mut m, b_for_join, b_ys_pre);

    // `yield* p_del` inside `for..of`:
    let _ = emit(
        &mut m,
        b_ys_pre,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: p_sink,
            this: None,
            args: vec![val_phi],
        },
    );
    let sym_g = emit(
        &mut m,
        b_ys_pre,
        Op::TryGetGlobal {
            name: s_sym,
            default: None,
        },
    );
    let sym_iter = emit(
        &mut m,
        b_ys_pre,
        Op::LoadProp {
            object: sym_g,
            name: s_iter,
        },
    );
    let del_fn = emit(
        &mut m,
        b_ys_pre,
        Op::LoadPropDyn {
            object: p_del,
            key: sym_iter,
        },
    );
    let del_it = emit(
        &mut m,
        b_ys_pre,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: del_fn,
            this: Some(p_del),
            args: Vec::new(),
        },
    );
    emit_void(&mut m, b_ys_pre, Op::ThrowIfNotObject { value: del_it });
    let del_next = emit(
        &mut m,
        b_ys_pre,
        Op::LoadProp {
            object: del_it,
            name: s_next,
        },
    );
    let u_rv0 = load_undef(&mut m, b_ys_pre);

    let b_ys_hdr = add_block(&mut m, f);
    let b_ys_done = add_block(&mut m, f);
    let b_ys_yield = add_block(&mut m, f);
    let b_ys_ret_hdr = add_block(&mut m, f);
    let b_ys_next_mode = add_block(&mut m, f);
    let b_ys_ret_lookup = add_block(&mut m, f);
    let b_ys_ret_undef = add_block(&mut m, f);
    let b_ys_ret_call = add_block(&mut m, f);
    let b_ys_ret_done = add_block(&mut m, f);
    let b_ys_ret_cont = add_block(&mut m, f);
    let b_ys_thr_catch = add_block(&mut m, f);
    let b_ys_thr_undef = add_block(&mut m, f);
    let b_ys_thr_call = add_block(&mut m, f);
    let b_ys_thr_done = add_block(&mut m, f);
    let b_ys_thr_cont = add_block(&mut m, f);

    emit_void(&mut m, b_ys_pre, Op::Branch { dest: b_ys_hdr });
    link(&mut m, b_ys_pre, b_ys_hdr);

    let rv_phi = emit(
        &mut m,
        b_ys_hdr,
        Op::Phi {
            entries: Vec::new(),
        },
    );
    let rv_phi_iid = *m.block(b_ys_hdr).unwrap().insts.last().unwrap();
    let ys_res = emit(
        &mut m,
        b_ys_hdr,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: del_next,
            this: Some(del_it),
            args: vec![rv_phi],
        },
    );
    emit_void(&mut m, b_ys_hdr, Op::ThrowIfNotObject { value: ys_res });
    let ys_done = emit(
        &mut m,
        b_ys_hdr,
        Op::LoadProp {
            object: ys_res,
            name: s_done,
        },
    );
    let ys_dc = emit(
        &mut m,
        b_ys_hdr,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: ys_done,
        },
    );
    emit_void(
        &mut m,
        b_ys_hdr,
        Op::CondBranch {
            cond: ys_dc,
            true_dest: b_ys_done,
            false_dest: b_ys_yield,
        },
    );
    link(&mut m, b_ys_hdr, b_ys_done);
    link(&mut m, b_ys_hdr, b_ys_yield);

    emit_void(&mut m, b_ys_done, Op::Branch { dest: b_ys_after });
    link(&mut m, b_ys_done, b_ys_after);

    let y1 = emit(
        &mut m,
        b_ys_yield,
        Op::SuspendGenerator {
            genobj,
            value: ys_res,
        },
    );
    let inst_ys = *m.block(b_ys_yield).unwrap().insts.last().unwrap();
    emit_void(&mut m, b_ys_yield, Op::Branch { dest: b_ys_ret_hdr });
    link(&mut m, b_ys_yield, b_ys_ret_hdr);

    let inner_phi = emit(
        &mut m,
        b_ys_ret_hdr,
        Op::Phi {
            entries: Vec::new(),
        },
    );
    let inner_phi_iid = *m.block(b_ys_ret_hdr).unwrap().insts.last().unwrap();
    let m_ys = emit(&mut m, b_ys_ret_hdr, Op::GetResumeMode { genobj });
    let z_ys = load_number(&mut m, b_ys_ret_hdr, 0.0);
    let neq_ys = emit(
        &mut m,
        b_ys_ret_hdr,
        Op::Compare {
            op: CmpOp::StrictNotEq,
            lhs: m_ys,
            rhs: z_ys,
        },
    );
    let c_ys = emit(
        &mut m,
        b_ys_ret_hdr,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: neq_ys,
        },
    );
    emit_void(
        &mut m,
        b_ys_ret_hdr,
        Op::CondBranch {
            cond: c_ys,
            true_dest: b_ys_next_mode,
            false_dest: b_ys_ret_lookup,
        },
    );
    link(&mut m, b_ys_ret_hdr, b_ys_next_mode);
    link(&mut m, b_ys_ret_hdr, b_ys_ret_lookup);

    emit_void(&mut m, b_ys_next_mode, Op::Branch { dest: b_ys_hdr });
    link(&mut m, b_ys_next_mode, b_ys_hdr);

    let ret_m_raw = emit(
        &mut m,
        b_ys_ret_lookup,
        Op::LoadProp {
            object: del_it,
            name: s_ret,
        },
    );
    let b_ys_ret_null = add_block(&mut m, f);
    let b_ys_ret_disp = add_block(&mut m, f);
    let u_rl = load_undef(&mut m, b_ys_ret_lookup);
    let eq_rl = emit(
        &mut m,
        b_ys_ret_lookup,
        Op::Compare {
            op: CmpOp::StrictEq,
            lhs: ret_m_raw,
            rhs: u_rl,
        },
    );
    let c_rl = emit(
        &mut m,
        b_ys_ret_lookup,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: eq_rl,
        },
    );
    emit_void(
        &mut m,
        b_ys_ret_lookup,
        Op::CondBranch {
            cond: c_rl,
            true_dest: b_ys_ret_null,
            false_dest: b_ys_ret_disp,
        },
    );
    link(&mut m, b_ys_ret_lookup, b_ys_ret_null);
    link(&mut m, b_ys_ret_lookup, b_ys_ret_disp);
    let u_rn = load_undef(&mut m, b_ys_ret_null);
    emit_void(
        &mut m,
        b_ys_ret_null,
        Op::Branch {
            dest: b_ys_ret_disp,
        },
    );
    link(&mut m, b_ys_ret_null, b_ys_ret_disp);

    let ret_m = emit(
        &mut m,
        b_ys_ret_disp,
        Op::Phi {
            entries: vec![
                phi_in(b_ys_ret_lookup, ret_m_raw),
                phi_in(b_ys_ret_null, u_rn),
            ],
        },
    );
    let u_rd = load_undef(&mut m, b_ys_ret_disp);
    let eq_rd = emit(
        &mut m,
        b_ys_ret_disp,
        Op::Compare {
            op: CmpOp::StrictEq,
            lhs: ret_m,
            rhs: u_rd,
        },
    );
    let c_rd = emit(
        &mut m,
        b_ys_ret_disp,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: eq_rd,
        },
    );
    emit_void(
        &mut m,
        b_ys_ret_disp,
        Op::CondBranch {
            cond: c_rd,
            true_dest: b_ys_ret_undef,
            false_dest: b_ys_ret_call,
        },
    );
    link(&mut m, b_ys_ret_disp, b_ys_ret_undef);
    link(&mut m, b_ys_ret_disp, b_ys_ret_call);

    let emit_outer_close_3 = |m: &mut Module, b: BlockId| -> (BlockId, [BlockId; 2]) {
        let cl_m = emit(
            m,
            b,
            Op::LoadProp {
                object: next_it,
                name: s_ret,
            },
        );
        let u_cl = load_undef(m, b);
        let neq_cl = emit(
            m,
            b,
            Op::Compare {
                op: CmpOp::NotEq,
                lhs: cl_m,
                rhs: u_cl,
            },
        );
        let c_cl = emit(
            m,
            b,
            Op::UnaryOp {
                op: UnOp::IsTrue,
                operand: neq_cl,
            },
        );
        let b_call = add_block(m, f);
        let b_join = add_block(m, f);
        emit_void(
            m,
            b,
            Op::CondBranch {
                cond: c_cl,
                true_dest: b_call,
                false_dest: b_join,
            },
        );
        link(m, b, b_call);
        link(m, b, b_join);
        let _ = emit(
            m,
            b_call,
            Op::Call {
                kind: CallKind::Dynamic,
                callee: cl_m,
                this: Some(next_it),
                args: Vec::new(),
            },
        );
        emit_void(m, b_call, Op::Branch { dest: b_join });
        link(m, b_call, b_join);
        (b_join, [b_call, b_join])
    };
    let (b_ys_ret_undef_end, extra_ru_3) = emit_outer_close_3(&mut m, b_ys_ret_undef);
    emit_void(
        &mut m,
        b_ys_ret_undef_end,
        Op::Return {
            value: Some(inner_phi),
        },
    );

    let ret_r = emit(
        &mut m,
        b_ys_ret_call,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: ret_m,
            this: Some(del_it),
            args: vec![inner_phi],
        },
    );
    emit_void(&mut m, b_ys_ret_call, Op::ThrowIfNotObject { value: ret_r });
    let done_r = emit(
        &mut m,
        b_ys_ret_call,
        Op::LoadProp {
            object: ret_r,
            name: s_done,
        },
    );
    let c_dr = emit(
        &mut m,
        b_ys_ret_call,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: done_r,
        },
    );
    emit_void(
        &mut m,
        b_ys_ret_call,
        Op::CondBranch {
            cond: c_dr,
            true_dest: b_ys_ret_done,
            false_dest: b_ys_ret_cont,
        },
    );
    link(&mut m, b_ys_ret_call, b_ys_ret_done);
    link(&mut m, b_ys_ret_call, b_ys_ret_cont);

    let ret_v = emit(
        &mut m,
        b_ys_ret_done,
        Op::LoadProp {
            object: ret_r,
            name: s_val,
        },
    );
    let (b_ys_ret_done_end, extra_rd_3) = emit_outer_close_3(&mut m, b_ys_ret_done);
    emit_void(&mut m, b_ys_ret_done_end, Op::Return { value: Some(ret_v) });

    let y3 = emit(
        &mut m,
        b_ys_ret_cont,
        Op::SuspendGenerator {
            genobj,
            value: ret_r,
        },
    );
    emit_void(&mut m, b_ys_ret_cont, Op::Branch { dest: b_ys_ret_hdr });
    link(&mut m, b_ys_ret_cont, b_ys_ret_hdr);

    let ys_exc = add_exception_param(&mut m, b_ys_thr_catch);
    let thr_m = emit(
        &mut m,
        b_ys_thr_catch,
        Op::LoadProp {
            object: del_it,
            name: s_thr,
        },
    );
    let u_th = load_undef(&mut m, b_ys_thr_catch);
    let eq_th = emit(
        &mut m,
        b_ys_thr_catch,
        Op::Compare {
            op: CmpOp::StrictEq,
            lhs: thr_m,
            rhs: u_th,
        },
    );
    let c_th = emit(
        &mut m,
        b_ys_thr_catch,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: eq_th,
        },
    );
    emit_void(
        &mut m,
        b_ys_thr_catch,
        Op::CondBranch {
            cond: c_th,
            true_dest: b_ys_thr_undef,
            false_dest: b_ys_thr_call,
        },
    );
    link(&mut m, b_ys_thr_catch, b_ys_thr_undef);
    link(&mut m, b_ys_thr_catch, b_ys_thr_call);

    let cl_m_t = emit(
        &mut m,
        b_ys_thr_undef,
        Op::LoadProp {
            object: del_it,
            name: s_ret,
        },
    );
    let _ = emit(
        &mut m,
        b_ys_thr_undef,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: cl_m_t,
            this: Some(del_it),
            args: Vec::new(),
        },
    );
    let te_g = emit(
        &mut m,
        b_ys_thr_undef,
        Op::TryGetGlobal {
            name: s_te,
            default: None,
        },
    );
    let te_inst = emit(
        &mut m,
        b_ys_thr_undef,
        Op::Call {
            kind: CallKind::New,
            callee: te_g,
            this: None,
            args: Vec::new(),
        },
    );
    emit_throw(&mut m, b_ys_thr_undef, te_inst);

    let res_t = emit(
        &mut m,
        b_ys_thr_call,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: thr_m,
            this: Some(del_it),
            args: vec![ys_exc],
        },
    );
    emit_void(&mut m, b_ys_thr_call, Op::ThrowIfNotObject { value: res_t });
    let done_t = emit(
        &mut m,
        b_ys_thr_call,
        Op::LoadProp {
            object: res_t,
            name: s_done,
        },
    );
    let c_dt = emit(
        &mut m,
        b_ys_thr_call,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: done_t,
        },
    );
    emit_void(
        &mut m,
        b_ys_thr_call,
        Op::CondBranch {
            cond: c_dt,
            true_dest: b_ys_thr_done,
            false_dest: b_ys_thr_cont,
        },
    );
    link(&mut m, b_ys_thr_call, b_ys_thr_done);
    link(&mut m, b_ys_thr_call, b_ys_thr_cont);

    emit_void(&mut m, b_ys_thr_done, Op::Branch { dest: b_ys_after });
    link(&mut m, b_ys_thr_done, b_ys_after);

    let y2 = emit(
        &mut m,
        b_ys_thr_cont,
        Op::SuspendGenerator {
            genobj,
            value: res_t,
        },
    );
    emit_void(&mut m, b_ys_thr_cont, Op::Branch { dest: b_ys_ret_hdr });
    link(&mut m, b_ys_thr_cont, b_ys_ret_hdr);

    add_try(
        &mut m,
        f,
        vec![b_ys_yield, b_ys_ret_cont],
        b_ys_thr_catch,
        ys_exc,
    );

    m.inst_mut(rv_phi_iid).unwrap().op = Op::Phi {
        entries: vec![phi_in(b_ys_pre, u_rv0), phi_in(b_ys_next_mode, inner_phi)],
    };
    m.inst_mut(inner_phi_iid).unwrap().op = Op::Phi {
        entries: vec![
            phi_in(b_ys_yield, y1),
            phi_in(b_ys_ret_cont, y3),
            phi_in(b_ys_thr_cont, y2),
        ],
    };
    let out_phi = emit(
        &mut m,
        b_ys_after,
        Op::Phi {
            entries: vec![phi_in(b_ys_done, ys_res), phi_in(b_ys_thr_done, res_t)],
        },
    );
    let _ = emit(
        &mut m,
        b_ys_after,
        Op::LoadProp {
            object: out_phi,
            name: s_val,
        },
    );

    // Plain `yield p_y;` inside `for..of` after `yield* p_del`:
    let b_py_ret = add_block(&mut m, f);
    let py_res = emit(
        &mut m,
        b_ys_after,
        Op::SuspendGenerator { genobj, value: p_y },
    );
    let inst_plain_yield = *m.block(b_ys_after).unwrap().insts.last().unwrap();
    let m_py = emit(&mut m, b_ys_after, Op::GetResumeMode { genobj });
    let z_py = load_number(&mut m, b_ys_after, 0.0);
    let eq_py = emit(
        &mut m,
        b_ys_after,
        Op::Compare {
            op: CmpOp::StrictEq,
            lhs: m_py,
            rhs: z_py,
        },
    );
    let c_py = emit(
        &mut m,
        b_ys_after,
        Op::UnaryOp {
            op: UnOp::IsTrue,
            operand: eq_py,
        },
    );
    emit_void(
        &mut m,
        b_ys_after,
        Op::CondBranch {
            cond: c_py,
            true_dest: b_py_ret,
            false_dest: b_for_back,
        },
    );
    link(&mut m, b_ys_after, b_py_ret);
    link(&mut m, b_ys_after, b_for_back);

    emit_void(
        &mut m,
        b_py_ret,
        Op::Return {
            value: Some(py_res),
        },
    );

    emit_void(&mut m, b_for_back, Op::Branch { dest: b_for_hdr });
    link(&mut m, b_for_back, b_for_hdr);
    m.inst_mut(it_phi_iid).unwrap().op = Op::Phi {
        entries: vec![phi_in(b_body, outer_it), phi_in(b_for_back, next_it)],
    };

    let for_exc = add_exception_param(&mut m, b_for_catch);
    let (b_for_catch_end, _) = emit_outer_close_3(&mut m, b_for_catch);
    emit_throw(&mut m, b_for_catch_end, for_exc);
    let mut try_blocks_3 = vec![
        b_ys_pre,
        b_ys_hdr,
        b_ys_done,
        b_ys_yield,
        b_ys_ret_hdr,
        b_ys_next_mode,
        b_ys_ret_lookup,
        b_ys_ret_null,
        b_ys_ret_disp,
        b_ys_ret_undef,
        b_ys_ret_call,
        b_ys_ret_done,
        b_ys_ret_cont,
        b_ys_thr_catch,
        b_ys_thr_undef,
        b_ys_thr_call,
        b_ys_thr_done,
        b_ys_thr_cont,
        b_ys_after,
        b_py_ret,
        b_for_back,
    ];
    try_blocks_3.extend(extra_ru_3);
    try_blocks_3.extend(extra_rd_3);
    add_try(&mut m, f, try_blocks_3, b_for_catch, for_exc);

    let u_end = load_undef(&mut m, b_for_exit);
    emit_void(&mut m, b_for_exit, Op::Return { value: Some(u_end) });

    let vr = verify_module(&m);
    assert!(vr.is_ok(), "verify_module failed: {:?}", vr.errors);
    let dm = try_decompile_module(
        &m,
        &EmitOptions {
            capture_anchors: true,
            ..EmitOptions::default()
        },
    )
    .expect("decompile with anchors");

    assert!(
        dm.text.contains("for (const ")
            && dm.text.contains(" of p2)")
            && dm.text.contains("yield* p4;"),
        "expected folded for..of and yield*:\n{}",
        dm.text
    );
    // `for (const ... of p2)` MUST anchor to `inst_for_of_iter` (NOT `inst_manual_iter`!):
    assert!(
        anchors_for_inst(&dm.anchors, inst_for_of_iter).any(|a| {
            a.precision == AnchorPrecision::Folded
                && a.target
                    == AnchorTarget::Instruction {
                        func: f,
                        inst: inst_for_of_iter,
                    }
                && dm.text[a.text_span.start as usize..a.text_span.end as usize]
                    .starts_with("for (")
        }),
        "ForOf must anchor to inst_for_of_iter even after unfolded manual GetIterator: {:#?}\n{}",
        dm.anchors,
        dm.text
    );
    assert!(
        !anchors_for_inst(&dm.anchors, inst_manual_iter).any(|a| {
            dm.text[a.text_span.start as usize..a.text_span.end as usize].starts_with("for (")
        }),
        "unfolded manual GetIterator must NEVER steal ForOf's SourceAnchor: {:#?}",
        dm.anchors
    );
    assert!(
        anchors_for_inst(&dm.anchors, inst_ys).any(|a| {
            a.precision == AnchorPrecision::Folded
                && dm.text[a.text_span.start as usize..a.text_span.end as usize]
                    .starts_with("yield* p4")
        }),
        "yield* p4 must anchor to inst_ys: {:#?}",
        dm.anchors
    );
    assert!(
        anchors_for_inst(&dm.anchors, inst_plain_yield).any(|a| {
            dm.text[a.text_span.start as usize..a.text_span.end as usize].contains("yield p5")
        }),
        "yield p5 must anchor to inst_plain_yield: {:#?}",
        dm.anchors
    );

    // Negative test 1 (#147): replace `TypeError` in `b_ys_thr_undef` with a user global
    // `CustomSideEffect` constructor — `verify_hbc_throw_catch` MUST reject folding `yield*`!
    let mut m_bad = m.clone();
    let s_custom = m_bad.sym.intern("CustomSideEffect");
    for inst in &mut m_bad.insts {
        if let Op::TryGetGlobal { name, .. } = &mut inst.op
            && *name == s_te
        {
            *name = s_custom;
        }
    }
    let dm_bad = decompile_module(&m_bad, &EmitOptions::default());
    assert!(
        !dm_bad.text.contains("yield* p4") && dm_bad.text.contains("new CustomSideEffect"),
        "`throw new CustomSideEffect()` inside .throw() catch must NOT fold into yield* (#147):\n{}",
        dm_bad.text
    );

    // Negative test 2 (#147): replace `thr_m === undefined` predicate with `p1 === undefined`
    // (`if (userCond)`) — `is_hbc_protocol_cond_expr` MUST reject folding `yield*`!
    let mut m_bad_cond = m.clone();
    for inst in &mut m_bad_cond.insts {
        if let Op::Compare { lhs, .. } = &mut inst.op
            && *lhs == thr_m
        {
            *lhs = p_manual;
        }
    }
    let dm_bad_cond = decompile_module(&m_bad_cond, &EmitOptions::default());
    assert!(
        !dm_bad_cond.text.contains("yield* p4"),
        "arbitrary `if (userCond)` inside .throw() catch must NOT fold into yield* (#147):\n{}",
        dm_bad_cond.text
    );

    // Negative test 3 (#147): external post-loop read `consumeDone(ys_done)` immediately
    // after `out_phi.value` in `b_ys_after` MUST veto folding `yield*` so `ys_done`'s
    // declaration is never folded away while leaving an undeclared `ys_done` reference!
    let mut m_bad_done = m.clone();
    let s_consume_done = m_bad_done.sym.intern("consumeDone");
    let tail_after_val: Vec<_> = m_bad_done
        .block_mut(b_ys_after)
        .unwrap()
        .insts
        .drain(2..)
        .collect();
    let fn_consume = emit(
        &mut m_bad_done,
        b_ys_after,
        Op::TryGetGlobal {
            name: s_consume_done,
            default: None,
        },
    );
    let _ = emit(
        &mut m_bad_done,
        b_ys_after,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: fn_consume,
            this: None,
            args: vec![ys_done],
        },
    );
    m_bad_done
        .block_mut(b_ys_after)
        .unwrap()
        .insts
        .extend(tail_after_val);
    let vr_bad_done = verify_module(&m_bad_done);
    assert!(
        vr_bad_done.is_ok(),
        "verify_module failed on m_bad_done: {:?}",
        vr_bad_done.errors
    );
    let dm_bad_done = decompile_module(&m_bad_done, &EmitOptions::default());
    assert_eq!(
        dm_bad_done.stats.folds.yield_star_sites, 0,
        "external read of `ys_done` after Hermes yield* loop must veto yield* fold (#147):\n{}",
        dm_bad_done.text
    );
    let consumed_arg = dm_bad_done
        .text
        .split_once("consumeDone(")
        .and_then(|(_, rest)| rest.split_once(')'))
        .map(|(arg, _)| arg.trim())
        .expect("expected consumeDone(<done_temp>) call in output");
    assert!(
        !dm_bad_done.text.contains("yield* p4")
            && (dm_bad_done
                .text
                .contains(&format!("const {consumed_arg} ="))
                || dm_bad_done.text.contains(&format!("let {consumed_arg}"))
                || dm_bad_done.text.contains(&format!("var {consumed_arg}"))),
        "expected unfolded delegation loop keeping `{consumed_arg}` declared for `consumeDone({consumed_arg})` (#147):\n{}",
        dm_bad_done.text
    );
}
