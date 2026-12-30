//! Exceptional SSA dominance, call/env/own-store modifier invariants, and module verifier checks.

use erek_ir::exec::Executor;
use erek_ir::verify::VerifyWarningKind;
use erek_ir::{
    BlockId, CallKind, Catch, ClassId, Const, ConstId, DefineClassData, DynPrim, EdgeKind, EnvBase,
    FuncId, InstId, LexEnvKind, LitMethodKind, Op, OwnStoreKind, PhiInput, Sym, TryRegion, Ty,
    TypedArrayTag, Value, ValueDef, ValueId, VerifyErrorKind, verify_func, verify_module,
    verify_module_with_exec,
};

use crate::common::{
    add_block, add_exc_param, add_func, add_param, add_try, emit, emit_void, link, mk_module,
};

#[test]
fn r2_c1_h2_post_throw_def_and_handler_join_soundness() {
    // 1. Post-throw def in protected block T cannot be used in single-pred H or join J.
    let mut m = mk_module();
    let f = add_func(&mut m);
    let entry = m.func(f).unwrap().blocks[0];
    let callee = add_param(&mut m, f, 0, Ty::Any);
    let t = add_block(&mut m, f);
    let h = add_block(&mut m, f);
    let j = add_block(&mut m, f);
    emit_void(&mut m, entry, Op::Branch { dest: t });
    link(&mut m, entry, t, EdgeKind::Normal);
    let exc = add_exc_param(&mut m, h);
    add_try(&mut m, f, vec![t], h, exc);

    let c1 = m.consts.push(Const::number(1.0));
    let pre_throw = emit(&mut m, t, Op::LoadConst(c1), Ty::DynPrim(DynPrim::Number));
    let post_throw = emit(
        &mut m,
        t,
        Op::Call {
            callee,
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        },
        Ty::Any,
    );
    emit_void(&mut m, t, Op::Branch { dest: j });
    link(&mut m, t, j, EdgeKind::Normal);

    // `pre_throw` dominates both H and J; `post_throw` dominates NEITHER H nor J!
    let _ok_use = emit(&mut m, h, Op::Mov { src: pre_throw }, Ty::Any);
    let _bad_h = emit(&mut m, h, Op::Mov { src: post_throw }, Ty::Any);
    emit_void(&mut m, h, Op::Branch { dest: j });
    link(&mut m, h, j, EdgeKind::Normal);
    emit_void(
        &mut m,
        j,
        Op::Return {
            value: Some(post_throw),
        },
    );

    let r = verify_func(&m, f);
    let non_dom: Vec<_> = r
        .errors
        .iter()
        .filter(|e| matches!(e.kind, VerifyErrorKind::UseNotDominated { value, .. } if value == post_throw))
        .collect();
    assert_eq!(
        non_dom.len(),
        2,
        "both H and J must reject post_throw: {:?}",
        r.errors
    );
    assert!(
        !r.errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::UseNotDominated { value, .. } if value == pre_throw)),
        "pre_throw must remain valid in H: {:?}",
        r.errors
    );

    // 2. Handler subgraph diamond: def in H1 used in H_join is rejected.
    let mut m2 = mk_module();
    let f2 = add_func(&mut m2);
    let e2 = m2.func(f2).unwrap().blocks[0];
    let cond = add_param(&mut m2, f2, 0, Ty::Any);
    let h0 = add_block(&mut m2, f2);
    let h1 = add_block(&mut m2, f2);
    let h2 = add_block(&mut m2, f2);
    let hj = add_block(&mut m2, f2);
    let exc2 = add_exc_param(&mut m2, h0);
    add_try(&mut m2, f2, vec![e2], h0, exc2);
    emit_void(&mut m2, e2, Op::Return { value: None });
    emit_void(
        &mut m2,
        h0,
        Op::CondBranch {
            cond,
            true_dest: h1,
            false_dest: h2,
        },
    );
    link(&mut m2, h0, h1, EdgeKind::Normal);
    link(&mut m2, h0, h2, EdgeKind::Normal);
    let c2 = m2.consts.push(Const::number(9.0));
    let h1_val = emit(&mut m2, h1, Op::LoadConst(c2), Ty::Any);
    emit_void(&mut m2, h1, Op::Branch { dest: hj });
    emit_void(&mut m2, h2, Op::Branch { dest: hj });
    link(&mut m2, h1, hj, EdgeKind::Normal);
    link(&mut m2, h2, hj, EdgeKind::Normal);
    emit_void(
        &mut m2,
        hj,
        Op::Return {
            value: Some(h1_val),
        },
    );
    let r2 = verify_func(&m2, f2);
    assert!(
        r2.errors.iter().any(
            |e| matches!(e.kind, VerifyErrorKind::UseNotDominated { value, .. } if value == h1_val)
        ),
        "handler diamond non-dominated use must error: {:?}",
        r2.errors
    );

    // 3. ExceptionParam(h) used in post-try join J (`entry -> J` & `entry ~exc~> h -> J`) is rejected,
    // AND protected `entry` throwing def used in `h` is rejected!
    let mut m3 = mk_module();
    let f3 = add_func(&mut m3);
    let e3 = m3.func(f3).unwrap().blocks[0];
    let p3 = add_param(&mut m3, f3, 0, Ty::Any);
    let h3 = add_block(&mut m3, f3);
    let j3 = add_block(&mut m3, f3);
    let exc3 = add_exc_param(&mut m3, h3);
    add_try(&mut m3, f3, vec![e3], h3, exc3);
    let entry_throw_val = emit(
        &mut m3,
        e3,
        Op::Call {
            callee: p3,
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        },
        Ty::Any,
    );
    emit_void(&mut m3, e3, Op::Branch { dest: j3 });
    link(&mut m3, e3, j3, EdgeKind::Normal);
    let _bad_entry_use = emit(
        &mut m3,
        h3,
        Op::Mov {
            src: entry_throw_val,
        },
        Ty::Any,
    );
    emit_void(&mut m3, h3, Op::Branch { dest: j3 });
    link(&mut m3, h3, j3, EdgeKind::Normal);
    emit_void(&mut m3, j3, Op::Return { value: Some(exc3) });
    let r3 = verify_func(&m3, f3);
    assert!(
        r3.errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::UseNotDominated { value, .. } if value == entry_throw_val)),
        "protected entry throwing def must not dominate handler: {:?}",
        r3.errors
    );
    assert!(
        r3.errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::ExceptionParamOutOfScope { value, .. } if value == exc3)),
        "ExceptionParam must not escape into post-try join: {:?}",
        r3.errors
    );
}

#[test]
fn r3_stage1_call_lex_ownstore_and_const_verifier_checks() {
    let mut m = mk_module();
    let f = add_func(&mut m);
    let b = m.func(f).unwrap().blocks[0];
    let p0 = add_param(&mut m, f, 0, Ty::Any);
    let h = add_block(&mut m, f);
    let exc = add_exc_param(&mut m, h);
    link(&mut m, b, h, EdgeKind::Exceptional);
    m.func_mut(f).unwrap().try_regions.push(TryRegion {
        protected: vec![b],
        catches: vec![Catch {
            handler: h,
            exception: exc,
            type_class: Some(ClassId::new(404)),
        }],
    });
    emit_void(&mut m, h, Op::Return { value: None });

    // InvalidCallShape for NewSpread (with `this`), SuperArrow (with `this`), ClassInit (with arg).
    let _ = emit(
        &mut m,
        b,
        Op::Call {
            callee: p0,
            this: Some(p0),
            args: vec![p0],
            kind: CallKind::NewSpread,
        },
        Ty::Any,
    );
    let _ = emit(
        &mut m,
        b,
        Op::Call {
            callee: p0,
            this: Some(p0),
            args: vec![],
            kind: CallKind::SuperArrow,
        },
        Ty::Any,
    );
    let _ = emit(
        &mut m,
        b,
        Op::Call {
            callee: p0,
            this: Some(p0),
            args: vec![p0],
            kind: CallKind::ClassInit,
        },
        Ty::Any,
    );

    // InvalidOpModifier for NewLexEnv(Patch), GetLexVar(Patch, level=1), GetLexVar(Patch, env=Value), StoreOwnPropDyn(DefineProperty), StoreOwnPropIdx(OwnPropWithNameSet).
    let _ = emit(
        &mut m,
        b,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 1,
            kind: LexEnvKind::Patch,
        },
        Ty::Any,
    );
    let _ = emit(
        &mut m,
        b,
        Op::GetLexVar {
            env: EnvBase::Current,
            level: 1,
            slot: 0,
            kind: LexEnvKind::Patch,
        },
        Ty::Any,
    );
    let _ = emit(
        &mut m,
        b,
        Op::GetLexVar {
            env: EnvBase::Value(p0),
            level: 0,
            slot: 0,
            kind: LexEnvKind::Patch,
        },
        Ty::Any,
    );
    emit_void(
        &mut m,
        b,
        Op::StoreOwnPropDyn {
            object: p0,
            key: p0,
            value: p0,
            kind: OwnStoreKind::DefineProperty,
        },
    );
    emit_void(
        &mut m,
        b,
        Op::StoreOwnPropIdx {
            object: p0,
            index: p0,
            value: p0,
            kind: OwnStoreKind::OwnPropWithNameSet,
        },
    );
    emit_void(&mut m, b, Op::Return { value: None });

    // Const checks: String & BigInt (SymOutOfRange), MethodRef { func, kind } (FuncOutOfRange),
    // 2-node TypedArrayLiteral -> ObjectLiteral cycle + self-referential ArrayLiteral (`ConstCycle`).
    m.consts.push(Const::String(Sym::new(555)));
    m.consts.push(Const::BigInt(Sym::new(556)));
    m.consts.push(Const::method_ref_with_kind(
        FuncId::new(666),
        LitMethodKind::Setter,
    ));
    let c_acc = m.consts.push(Const::AccessorPlaceholder);
    let cyc_a = ConstId::new(m.consts.len() as u32);
    let cyc_b = ConstId::new(m.consts.len() as u32 + 1);
    m.consts.push(Const::TypedArrayLiteral {
        tag: TypedArrayTag::I32,
        items: vec![cyc_b],
    });
    m.consts
        .push_object([erek_ir::ObjectEntry::new(c_acc, cyc_a)]);
    let self_cyc = ConstId::new(m.consts.len() as u32);
    m.consts.push_array([self_cyc]);

    let r = verify_module(&m);
    assert!(
        r.errors.iter().any(
            |e| matches!(e.kind, VerifyErrorKind::ClassOutOfRange(c) if c == ClassId::new(404))
        )
    );
    for want in [
        CallKind::NewSpread,
        CallKind::SuperArrow,
        CallKind::ClassInit,
    ] {
        assert!(
            r.errors.iter().any(
                |e| matches!(e.kind, VerifyErrorKind::InvalidCallShape { kind } if kind == want)
            ),
            "missing InvalidCallShape for {want:?}: {:?}",
            r.errors
        );
    }
    let mod_errs = r
        .errors
        .iter()
        .filter(|e| matches!(e.kind, VerifyErrorKind::InvalidOpModifier { .. }))
        .count();
    assert_eq!(
        mod_errs, 5,
        "expected 5 InvalidOpModifier errors, got: {:?}",
        r.errors
    );
    assert!(
        r.errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::SymOutOfRange(s) if s == Sym::new(555)))
    );
    assert!(
        r.errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::SymOutOfRange(s) if s == Sym::new(556)))
    );
    assert!(
        r.errors.iter().any(
            |e| matches!(e.kind, VerifyErrorKind::FuncOutOfRange(id) if id == FuncId::new(666))
        )
    );
    assert!(
        r.errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::ConstCycle(c) if c == cyc_a))
    );
    assert!(
        r.errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::ConstCycle(c) if c == self_cyc))
    );
}

#[test]
fn r2_h5_structural_negative_checks() {
    let mut m = mk_module();
    let f = add_func(&mut m);
    let b = m.func(f).unwrap().blocks[0];
    let p0 = add_param(&mut m, f, 0, Ty::Any);

    // Dynamic call with explicit receiver (`callthis*`) is valid; Apply with `this: None`
    // and SuperSpread with `this: Some` trigger InvalidCallShape.
    let ok_dyn_this = emit(
        &mut m,
        b,
        Op::Call {
            callee: p0,
            this: Some(p0),
            args: vec![],
            kind: CallKind::Dynamic,
        },
        Ty::Any,
    );
    let bad_call = emit(
        &mut m,
        b,
        Op::Call {
            callee: p0,
            this: None,
            args: vec![ok_dyn_this],
            kind: CallKind::Apply,
        },
        Ty::Any,
    );
    let _ = emit(
        &mut m,
        b,
        Op::Call {
            callee: p0,
            this: Some(p0),
            args: vec![ok_dyn_this],
            kind: CallKind::SuperSpread,
        },
        Ty::Any,
    );
    let _ = emit(
        &mut m,
        b,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: FuncId::new(777),
            heritage: Some(bad_call),
            members: ConstId::new(888),
            member_attrs: vec![],
            count: 0,
        })),
        Ty::Any,
    );
    let _ = emit(
        &mut m,
        b,
        Op::LoadProp {
            object: p0,
            name: Sym::new(999),
        },
        Ty::Any,
    );

    // ResultPresenceMismatch + DuplicateInst: void Return given `result: Some`, listed twice.
    let ret = emit_void(&mut m, b, Op::Return { value: None });
    let extra_val = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::Inst(ret),
        ty: Ty::Any,
    });
    m.inst_mut(ret).unwrap().result = Some(extra_val);
    m.block_mut(b).unwrap().insts.push(ret);

    // ConstCycle (`c_cyc0 -> c_cyc1 -> c_cyc0`).
    let next_cid = ConstId::new(m.consts.len() as u32);
    let next_cid_2 = ConstId::new(m.consts.len() as u32 + 1);
    m.consts.push_array(vec![next_cid_2]);
    m.consts.push_array(vec![next_cid]);

    let r = verify_module(&m);
    assert!(!r.errors.iter().any(|e| matches!(
        e.kind,
        VerifyErrorKind::InvalidCallShape {
            kind: CallKind::Dynamic
        }
    )));
    assert!(r.errors.iter().any(|e| matches!(
        e.kind,
        VerifyErrorKind::InvalidCallShape {
            kind: CallKind::Apply
        }
    )));
    assert!(r.errors.iter().any(|e| matches!(
        e.kind,
        VerifyErrorKind::InvalidCallShape {
            kind: CallKind::SuperSpread
        }
    )));
    assert!(
        r.errors.iter().any(
            |e| matches!(e.kind, VerifyErrorKind::FuncOutOfRange(id) if id == FuncId::new(777))
        )
    );
    assert!(r.errors.iter().any(
        |e| matches!(e.kind, VerifyErrorKind::ConstOutOfRange(id) if id == ConstId::new(888))
    ));
    assert!(
        r.errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::SymOutOfRange(id) if id == Sym::new(999)))
    );
    assert!(
        r.errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::ResultPresenceMismatch { .. }))
    );
    assert!(
        r.errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::DuplicateInst(id) if id == ret))
    );
    assert!(
        r.errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::ConstCycle(_)))
    );
}

#[derive(Debug)]
struct ReverseChunkScopedExec {
    declared_parallelism: usize,
    spawn_threads: usize,
    last_num_chunks: std::sync::atomic::AtomicUsize,
}

impl ReverseChunkScopedExec {
    const fn new(declared_parallelism: usize, spawn_threads: usize) -> Self {
        Self {
            declared_parallelism,
            spawn_threads,
            last_num_chunks: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    fn observed_chunks(&self) -> usize {
        self.last_num_chunks
            .load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl Executor for ReverseChunkScopedExec {
    fn parallelism(&self) -> usize {
        self.declared_parallelism
    }

    fn for_each_chunk(&self, num_chunks: usize, run_chunk: &(dyn Fn(usize) + Sync)) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        self.last_num_chunks.store(num_chunks, Ordering::Relaxed);
        if num_chunks == 0 {
            return;
        }
        let cursor = AtomicUsize::new(0);
        let workers = self.spawn_threads.max(1);
        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| {
                    loop {
                        let step = cursor.fetch_add(1, Ordering::Relaxed);
                        if step >= num_chunks {
                            break;
                        }
                        // Execute chunks in reverse order (`num_chunks - 1` down to `0`)
                        // to exercise out-of-order completion against N20 report assembly.
                        run_chunk(num_chunks - 1 - step);
                    }
                });
            }
        });
    }
}

#[test]
fn verify_module_with_exec_matches_serial_bit_for_bit_on_valid_and_cross_chunk_malformed_modules() {
    let build_multi_func_module = || {
        let mut m = mk_module();
        let c1 = m.consts.push(Const::Int32(1));
        let c2 = m.consts.push(Const::Int32(2));

        // 260 functions -> spans multiple 64-function chunks under `parallelism = 2`.
        for idx in 0..260u32 {
            let f = add_func(&mut m);
            let entry = m.func(f).unwrap().blocks[0];
            let p0 = add_param(&mut m, f, 0, Ty::Any);
            if idx % 37 == 0 {
                // Include functions with two throwing protected blocks feeding an `N38`
                // handler-phi imprecise join warning so `VerifyReport::warnings` is non-empty!
                let p_b = add_block(&mut m, f);
                let h = add_block(&mut m, f);
                let v_a = emit(&mut m, entry, Op::LoadConst(c1), Ty::Any);
                let _ = emit(
                    &mut m,
                    entry,
                    Op::Call {
                        callee: p0,
                        this: None,
                        args: vec![],
                        kind: CallKind::Dynamic,
                    },
                    Ty::Any,
                );
                emit_void(&mut m, entry, Op::Branch { dest: p_b });
                link(&mut m, entry, p_b, EdgeKind::Normal);

                let v_b = emit(&mut m, p_b, Op::LoadConst(c2), Ty::Any);
                let _ = emit(
                    &mut m,
                    p_b,
                    Op::Call {
                        callee: p0,
                        this: None,
                        args: vec![],
                        kind: CallKind::Dynamic,
                    },
                    Ty::Any,
                );
                emit_void(&mut m, p_b, Op::Return { value: Some(v_b) });

                let exc = add_exc_param(&mut m, h);
                add_try(&mut m, f, vec![entry, p_b], h, exc);
                let joined = emit(
                    &mut m,
                    h,
                    Op::Phi {
                        entries: vec![
                            PhiInput::exceptional(entry, v_a),
                            PhiInput::exceptional(p_b, v_b),
                        ],
                    },
                    Ty::Any,
                );
                emit_void(
                    &mut m,
                    h,
                    Op::Return {
                        value: Some(joined),
                    },
                );
            } else {
                let v = emit(&mut m, entry, Op::LoadConst(c1), Ty::Any);
                emit_void(&mut m, entry, Op::Return { value: Some(v) });
            }
        }
        m
    };

    let rev_exec = ReverseChunkScopedExec::new(2, 4);

    // 1. Fast path (`!any_collision_or_oob`): valid 260-function module with N38 warnings.
    let valid_m = build_multi_func_module();
    let serial_valid = verify_module(&valid_m);
    let par_valid = verify_module_with_exec(&valid_m, &rev_exec);
    assert!(
        serial_valid.is_ok(),
        "unexpected errors: {:?}",
        serial_valid.errors
    );
    assert!(serial_valid.warnings.iter().any(|w| matches!(
        w.kind,
        VerifyWarningKind::HandlerPhiImpreciseJoin { count: 2, .. }
    )));
    assert_eq!(par_valid, serial_valid);

    // 2. Fallback path (`any_collision_or_oob`): inject header errors, body errors,
    //    cross-chunk `DuplicateBlock`, `DuplicateInst`, `DuplicateValueDef` (param + inst result
    //    + catch exception), and cross-chunk out-of-arena ID collisions (`BlockId`/`InstId`/`ValueId`).
    let mut bad_m = build_multi_func_module();

    // Header errors in chunk 0 (`f3`: bad symbol) and chunk 3 (`f210`: unlisted method).
    bad_m.func_mut(FuncId::new(3)).unwrap().name = Sym::new(900_001);
    bad_m.classes[0]
        .methods
        .retain(|&fid| fid != FuncId::new(210));

    // Body error in chunk 1 (`f75`: `InvalidOpModifier` on `NewLexEnv(Patch)`).
    let b75 = bad_m.func(FuncId::new(75)).unwrap().blocks[0];
    let saved_term = bad_m.block_mut(b75).unwrap().insts.pop().unwrap();
    let _ = emit(
        &mut bad_m,
        b75,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 1,
            kind: LexEnvKind::Patch,
        },
        Ty::Any,
    );
    bad_m.block_mut(b75).unwrap().insts.push(saved_term);

    // Cross-chunk `DuplicateBlock`: `f10` (chunk 0) and `f150` (chunk 2) share `b10` (plus `b10`'s insts/results!).
    let b10 = bad_m.func(FuncId::new(10)).unwrap().blocks[0];
    bad_m.func_mut(FuncId::new(150)).unwrap().blocks.push(b10);

    // Cross-chunk `DuplicateInst` & `DuplicateValueDef` (inst result) without sharing the block:
    // `f160` (chunk 2) lists `f20`'s (chunk 0) LoadConst instruction inside `b160`.
    let b20 = bad_m.func(FuncId::new(20)).unwrap().blocks[0];
    let shared_iid = bad_m.block(b20).unwrap().insts[0];
    let b160 = bad_m.func(FuncId::new(160)).unwrap().blocks[0];
    bad_m.block_mut(b160).unwrap().insts.insert(0, shared_iid);

    // Cross-chunk `DuplicateValueDef` on `params`: `f180` reuses `f12`'s param `ValueId`.
    let shared_param = bad_m.func(FuncId::new(12)).unwrap().params[0];
    bad_m.func_mut(FuncId::new(180)).unwrap().params[0] = shared_param;

    // Cross-chunk `DuplicateValueDef` on `catch.exception`: `f222` (37 * 6) reuses `f0`'s catch `ExceptionParam`.
    let shared_exc = bad_m.func(FuncId::new(0)).unwrap().try_regions[0].catches[0].exception;
    bad_m.func_mut(FuncId::new(222)).unwrap().try_regions[0].catches[0].exception = shared_exc;

    // Cross-chunk out-of-arena duplicates (`BlockId(999_999)` and `ValueId(888_888)` in `f5` and `f245`;
    // `InstId(777_777)` in `f6` and `f246`).
    for fid_raw in [5u32, 245u32] {
        let fd = bad_m.func_mut(FuncId::new(fid_raw)).unwrap();
        fd.blocks.push(BlockId::new(999_999));
        fd.frame_init_consts.push(ValueId::new(888_888));
    }
    for fid_raw in [6u32, 246u32] {
        let bb = bad_m.func(FuncId::new(fid_raw)).unwrap().blocks[0];
        bad_m
            .block_mut(bb)
            .unwrap()
            .insts
            .insert(0, InstId::new(777_777));
    }

    let serial_bad = verify_module(&bad_m);
    let par_bad = verify_module_with_exec(&bad_m, &rev_exec);
    assert!(!serial_bad.is_ok());
    assert!(
        serial_bad
            .errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::DuplicateBlock(b) if b == b10))
    );
    assert!(serial_bad.errors.iter().any(
        |e| matches!(e.kind, VerifyErrorKind::DuplicateBlock(b) if b == BlockId::new(999_999))
    ));
    assert!(
        serial_bad
            .errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::DuplicateInst(i) if i == shared_iid))
    );
    assert!(
        serial_bad.errors.iter().any(
            |e| matches!(e.kind, VerifyErrorKind::DuplicateInst(i) if i == InstId::new(777_777))
        )
    );
    assert!(
        serial_bad
            .errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::DuplicateValueDef(v) if v == shared_param))
    );
    assert!(
        serial_bad
            .errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::DuplicateValueDef(v) if v == shared_exc))
    );
    assert!(serial_bad.errors.iter().any(
        |e| matches!(e.kind, VerifyErrorKind::DuplicateValueDef(v) if v == ValueId::new(888_888))
    ));
    assert_eq!(par_bad, serial_bad);

    // 3. Adversarial `parallelism() == usize::MAX` executor (spawning 2 threads) over:
    //    - `64` functions (`num_chunks == 1` -> single-scratch serial fast path),
    //    - `260` functions, and
    //    - `2,048` valid + cross-chunk duplicate-ID functions (`num_chunks <= 256`,
    //      with <= 2 pooled worker `VerifyScratch` bitsets accumulating across chunks).
    let build_n_funcs = |count: u32| {
        let mut m = mk_module();
        let c1 = m.consts.push(Const::Int32(1));
        for _ in 0..count {
            let f = add_func(&mut m);
            let entry = m.func(f).unwrap().blocks[0];
            let _ = add_param(&mut m, f, 0, Ty::Any);
            let v = emit(&mut m, entry, Op::LoadConst(c1), Ty::Any);
            emit_void(&mut m, entry, Op::Return { value: Some(v) });
        }
        m
    };
    let max_par_exec = ReverseChunkScopedExec::new(usize::MAX, 2);
    let m64 = build_n_funcs(64);
    let rep64_serial = verify_module(&m64);
    let rep64_max_par = verify_module_with_exec(&m64, &max_par_exec);
    assert!(rep64_serial.is_ok());
    assert_eq!(rep64_max_par, rep64_serial);
    assert_eq!(max_par_exec.observed_chunks(), 0);

    let rep260_max_par = verify_module_with_exec(&valid_m, &max_par_exec);
    assert_eq!(rep260_max_par, serial_valid);
    assert!(max_par_exec.observed_chunks() <= 256);

    let mut m2048 = build_n_funcs(2_048);
    let rep2048_serial = verify_module(&m2048);
    let rep2048_max_par = verify_module_with_exec(&m2048, &max_par_exec);
    assert!(rep2048_serial.is_ok());
    assert_eq!(rep2048_max_par, rep2048_serial);
    assert!(
        (2..=256).contains(&max_par_exec.observed_chunks()),
        "expected 2..=256 chunks on 2,048 functions, got {}",
        max_par_exec.observed_chunks()
    );

    // Inject cross-chunk duplicate BlockId, InstId, and ValueId across distant chunks
    // of the 2,048-function module (`f7` vs `f1999`, `f19` vs `f1025`) to exercise both
    // same-worker multi-chunk persistence and cross-worker bitset merge under `usize::MAX`.
    let dup_b = m2048.func(FuncId::new(7)).unwrap().blocks[0];
    m2048
        .func_mut(FuncId::new(1999))
        .unwrap()
        .blocks
        .push(dup_b);
    let dup_param = m2048.func(FuncId::new(19)).unwrap().params[0];
    m2048.func_mut(FuncId::new(1025)).unwrap().params[0] = dup_param;

    let rep2048_bad_serial = verify_module(&m2048);
    let rep2048_bad_max_par = verify_module_with_exec(&m2048, &max_par_exec);
    assert!(!rep2048_bad_serial.is_ok());
    assert_eq!(rep2048_bad_max_par, rep2048_bad_serial);
    assert!(max_par_exec.observed_chunks() <= 256);
}
