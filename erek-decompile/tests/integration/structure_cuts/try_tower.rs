//! Cut-try join hoisting (`d-P5`), handler-continuation de-absorption towers (`N77`),
//! and catch-handler shim tests.

use super::*;

// ── Optional catch binding (A4c) ─────────────────────────────────────

/// `try { … } catch { … }` (ES2019 optional catch binding): the
/// handler never binds the exception, so its clause has no binding.
/// (The corpus's curated subset has zero such rows; the structurer's
/// `emit_handler` honesty arm is exercised here by a Stage-A result
/// without the `CatchBind` marker.)
#[test]
fn handler_without_catch_binding() {
    let mut m = mk_module();
    let f = add_func_named(&mut m, "f");
    let b0 = entry_of(&m, f);
    let _this = add_param(&mut m, f);
    let p1 = add_param(&mut m, f);
    let handler = add_block(&mut m, f);
    // Protected body: a throwing call.
    let x = call_p1(&mut m, b0, p1);
    emit_void(&mut m, b0, Op::Throw { value: x });
    // The handler never touches the exception (optional binding).
    call_p1(&mut m, handler, p1);
    emit_void(&mut m, handler, Op::Return { value: None });
    let exc = add_exception_param(&mut m, handler);
    add_try(&mut m, f, vec![b0], handler, exc);

    // The real Stage A mints CatchBind for every catch; the
    // optional-binding shape (the handler does not read the exception)
    // reaches Stage B without one — strip it to model that input.
    let mut rf = recover_func(&m, f);
    for blk in &mut rf.blocks {
        if blk.block == handler {
            blk.stmts.retain(|s| !matches!(s, Stmt::CatchBind { .. }));
        }
    }
    let s = structure_func(&m, &rf);
    let Some(SNode::Try { catches, .. }) = s.body.iter().find(|n| matches!(n, SNode::Try { .. }))
    else {
        panic!("a Try node: {:?}", s.body);
    };
    assert_eq!(catches.len(), 1);
    assert_eq!(
        catches[0].binding, None,
        "no binding without the CatchBind marker"
    );
}

// ── The d-P5 join hoist (emit_cut_try) ───────────────────────────────
//
// A mixed-coverage conditional whose protected arm is terminal absorbs
// the try's continuation into the other arm; the hoist splits the node
// into `try { skeleton } catch { … }` + the tail AFTER it (the VM's
// PC-range dispatch rejoins there). The bails keep the legacy
// whole-wrap.

/// The join-hoist fixture roles.
pub(super) struct CutTry {
    pub(super) f: FuncId,
    pub(super) b0: BlockId,
    pub(super) t: BlockId,
    pub(super) e: BlockId,
    pub(super) j: BlockId,
    pub(super) h: BlockId,
}

/// The base hoist shape (s28-like): the protected `if` has a terminal
/// throw arm; the handler and the else arm rejoin at the unprotected
/// join — hoisted after the try/catch.
pub(super) fn cut_try_base(edit: &mut dyn FnMut(&mut Module, &CutTry)) -> (Module, CutTry) {
    let mut m = mk_module();
    let f = add_func_named(&mut m, "f");
    let b0 = entry_of(&m, f);
    let _this = add_param(&mut m, f);
    let p1 = add_param(&mut m, f);
    let p2 = add_param(&mut m, f);
    let t = add_block(&mut m, f);
    let e = add_block(&mut m, f);
    let j = add_block(&mut m, f);
    let h = add_block(&mut m, f);
    // b0 (protected): the condition.
    let c = istrue(&mut m, b0, p1);
    cond_on(&mut m, b0, c, t, e);
    // t (protected): the terminal arm.
    emit_void(&mut m, t, Op::Throw { value: p2 });
    // e (protected): the falling-through arm.
    call_p1(&mut m, e, p1);
    emit_void(&mut m, e, Op::Branch { dest: j });
    // j (unprotected): the join.
    call_p1(&mut m, j, p2);
    emit_void(&mut m, j, Op::Return { value: None });
    // h: the catch, rejoining at the join.
    let exc = add_exception_param(&mut m, h);
    call_p1(&mut m, h, exc);
    emit_void(&mut m, h, Op::Branch { dest: j });
    link(&mut m, b0, t);
    link(&mut m, b0, e);
    link(&mut m, e, j);
    link(&mut m, h, j);
    add_try(&mut m, f, vec![b0, t, e], h, exc);
    let ct = CutTry { f, b0, t, e, j, h };
    edit(&mut m, &ct);
    (m, ct)
}

/// The base hoist fires (sanity anchor for the mutants).
#[test]
fn cut_try_hoist_mainline() {
    let (m, _) = cut_try_base(&mut |_, _| ());
    let s = structure(&m, m.classes[0].methods[0]);
    assert_eq!(
        s.stats.try_join_hoists, 1,
        "the join hoist fired: {:?}",
        s.stats
    );
}

/// Assertion bundle for a hoist bail: the hoist declined and the
/// try/catch kept the whole-wrap shape.
pub(super) fn assert_hoist_bailed(s: &Structured) {
    assert_eq!(s.stats.try_join_hoists, 0, "no hoist: {:?}", s.stats);
    let mut all = Vec::new();
    flat(&s.body, &mut all);
    assert!(
        all.iter().any(|n| matches!(n, SNode::Try { .. })),
        "the whole-wrap try/catch survives: {:?}",
        s.body
    );
}

/// The cut classification declines when an arm is wholly unprotected
/// (beyond the v1 split).
#[test]
fn cut_try_bail_classify_failed() {
    let (m, ct) = cut_try_base(&mut |m, ct| {
        // The else arm leaves the plan entirely (unprotected).
        m.func_mut(ct.f).unwrap().try_regions[0]
            .protected
            .retain(|&b| b != ct.e);
        // The exceptional edge from e no longer exists.
        let exc = m.func(ct.f).unwrap().try_regions[0].catches[0].exception;
        let _ = exc;
        // (preds: the exceptional link was never recorded as Normal.)
    });
    let s = structure(&m, ct.f);
    assert_hoist_bailed(&s);
}

/// The deferred tail's first node without a known entry (a multi-entry
/// alternates continuation) bails.
#[test]
fn cut_try_bail_tail_entry_unknown() {
    let (m, ct) = cut_try_base(&mut |m, ct| {
        // The else arm ends in a second conditional whose two
        // unprotected arms form a multi-entry tail (labeled alternates).
        let a1 = add_block(m, ct.f);
        let a2 = add_block(m, ct.f);
        let out = add_block(m, ct.f);
        let p2 = m.func(ct.f).unwrap().params[2];
        let c = istrue(m, ct.e, p2);
        set_term(
            m,
            ct.e,
            Op::CondBranch {
                cond: c,
                true_dest: a1,
                false_dest: a2,
            },
        );
        unlink(m, ct.e, ct.j);
        call_p1(m, a1, p2);
        emit_void(m, a1, Op::Branch { dest: out });
        call_p1(m, a2, p2);
        emit_void(m, a2, Op::Branch { dest: out });
        call_p1(m, out, p2);
        emit_void(m, out, Op::Return { value: None });
        // The handler rejoins at a2 (the second arm entry) — giving the
        // tail two entries.
        let h_last = last_inst(m, ct.h);
        m.inst_mut(h_last).unwrap().op = Op::Branch { dest: a2 };
        unlink(m, ct.h, ct.j);
        link(m, ct.e, a1);
        link(m, ct.e, a2);
        link(m, a1, out);
        link(m, a2, out);
        link(m, ct.h, a2);
        // j stays as a dead block (unused) — keep the module tidy.
        let _ = ct.j;
    });
    let s = structure(&m, ct.f);
    assert_eq!(
        s.stats.try_join_hoists, 0,
        "no hoist with an unknown-entry tail: {:?}",
        s.stats
    );
}

/// The handler's rejoin outside the deferred tail bails.
#[test]
fn cut_try_bail_handler_rejoin_not_in_tail() {
    let (m, ct) = cut_try_base(&mut |m, ct| {
        // The handler returns instead of rejoining the tail.
        let h_last = last_inst(m, ct.h);
        m.inst_mut(h_last).unwrap().op = Op::Return { value: None };
        unlink(m, ct.h, ct.j);
    });
    assert_hoist_bailed(&structure(&m, ct.f));
}

/// A try-path-only prefix that can throw (not pure phi wiring) cannot
/// stay inline in the try body — bails.
#[test]
fn cut_try_bail_prefix_can_throw() {
    let mut m = mk_module();
    let f = add_func_named(&mut m, "f");
    let b0 = entry_of(&m, f);
    let _this = add_param(&mut m, f);
    let p1 = add_param(&mut m, f);
    let p2 = add_param(&mut m, f);
    let t = add_block(&mut m, f);
    let e = add_block(&mut m, f);
    let mid = add_block(&mut m, f);
    let j = add_block(&mut m, f);
    let h = add_block(&mut m, f);
    // b0 (protected): cond → t / e.
    let c = istrue(&mut m, b0, p1);
    cond_on(&mut m, b0, c, t, e);
    // t (protected): terminal.
    emit_void(&mut m, t, Op::Throw { value: p2 });
    // e (protected): falls to mid.
    emit_void(&mut m, e, Op::Branch { dest: mid });
    // mid (unprotected): the try-path-only prefix — but it CAN THROW
    // (a call), so it may not stay inline ahead of the hoisted rejoin.
    call_p1(&mut m, mid, p1);
    emit_void(&mut m, mid, Op::Branch { dest: j });
    // j (unprotected): the rejoin.
    call_p1(&mut m, j, p2);
    emit_void(&mut m, j, Op::Return { value: None });
    // The handler rejoins at j (past mid).
    let exc = add_exception_param(&mut m, h);
    call_p1(&mut m, h, exc);
    emit_void(&mut m, h, Op::Branch { dest: j });
    link(&mut m, b0, t);
    link(&mut m, b0, e);
    link(&mut m, e, mid);
    link(&mut m, mid, j);
    link(&mut m, h, j);
    add_try(&mut m, f, vec![b0, t, e], h, exc);

    let s = structure(&m, f);
    assert_hoist_bailed(&s);
}

/// An outer handler-protecting plan (the finally idiom) around the cut
/// plan bails to the generic path (the chain owns the placement).
#[test]
fn cut_try_bail_outer_finally_chain() {
    let (m, ct) = cut_try_base(&mut |m, ct| {
        // The finally idiom: an outer plan protecting the handler.
        let h1 = add_block(m, ct.f);
        let e1 = add_exception_param(m, h1);
        call_p1(m, h1, e1);
        emit_void(m, h1, Op::Branch { dest: ct.j });
        let protected: Vec<BlockId> = {
            let tr = &m.func(ct.f).unwrap().try_regions[0];
            let mut v = tr.protected.clone();
            v.push(ct.h);
            v
        };
        m.func_mut(ct.f).unwrap().try_regions.push(TryRegion {
            protected,
            catches: vec![Catch {
                handler: h1,
                exception: e1,
                type_class: None,
            }],
        });
        link(m, h1, ct.j);
        link_exc(m, ct.b0, h1);
        link_exc(m, ct.t, h1);
        link_exc(m, ct.e, h1);
        link_exc(m, ct.h, h1);
    });
    assert_hoist_bailed(&structure(&m, ct.f));
}

/// The hoisted plan's two handlers rejoining at DIFFERENT tail
/// positions bails (the VM rejoins at one point).
#[test]
fn cut_try_bail_two_rejoin_points() {
    let (m, ct) = cut_try_base(&mut |m, ct| {
        // A second catch on the plan rejoining one block later than the
        // first (j vs. a fresh tail block after j).
        let j2 = add_block(m, ct.f);
        let p2 = m.func(ct.f).unwrap().params[2];
        call_p1(m, j2, p2);
        emit_void(m, j2, Op::Return { value: None });
        // j now branches to j2.
        let j_last = last_inst(m, ct.j);
        m.inst_mut(j_last).unwrap().op = Op::Branch { dest: j2 };
        link(m, ct.j, j2);
        let h2 = add_block(m, ct.f);
        let e2 = add_exception_param(m, h2);
        call_p1(m, h2, e2);
        emit_void(m, h2, Op::Branch { dest: j2 });
        let tc = add_catch_class(m, "LExc5;");
        m.func_mut(ct.f).unwrap().try_regions[0]
            .catches
            .push(Catch {
                handler: h2,
                exception: e2,
                type_class: Some(tc),
            });
        link(m, h2, j2);
        link_exc(m, ct.b0, h2);
        link_exc(m, ct.t, h2);
        link_exc(m, ct.e, h2);
    });
    assert_hoist_bailed(&structure(&m, ct.f));
}

/// The hoist with a two-catch plan merges the handlers with the
/// honesty note (typed catches have no JS surface).
#[test]
fn cut_try_multi_catch() {
    let (m, ct) = cut_try_base(&mut |m, ct| {
        let h2 = add_block(m, ct.f);
        let e2 = add_exception_param(m, h2);
        call_p1(m, h2, e2);
        emit_void(m, h2, Op::Branch { dest: ct.j });
        let tc = add_catch_class(m, "LExc5;");
        m.func_mut(ct.f).unwrap().try_regions[0]
            .catches
            .push(Catch {
                handler: h2,
                exception: e2,
                type_class: Some(tc),
            });
        link(m, h2, ct.j);
        link_exc(m, ct.b0, h2);
        link_exc(m, ct.t, h2);
        link_exc(m, ct.e, h2);
    });
    let s = structure(&m, ct.f);
    assert_eq!(
        s.stats.try_join_hoists, 1,
        "the hoist fired (multi-catch): {:?}",
        s.stats
    );
    assert_eq!(s.stats.multi_catch, 1, "the merge note: {:?}", s.stats);
}
/// The hoisted plan wrapped twice: a block protected by the same plan
/// sits inside a loop emitted BEFORE the cut conditional (the loop
/// body's wrap is the plan's first; the hoist's is the second — and
/// because the plan's range also cuts that loop, the hoist carries the
/// cut-boundary note too).
#[test]
fn cut_try_wraps_twice() {
    let mut m = mk_module();
    let f = add_func_named(&mut m, "f");
    let lhdr = entry_of(&m, f);
    let _this = add_param(&mut m, f);
    let p1 = add_param(&mut m, f);
    let p2 = add_param(&mut m, f);
    let lbody = add_block(&mut m, f);
    let b0 = add_block(&mut m, f);
    let t = add_block(&mut m, f);
    let e = add_block(&mut m, f);
    let j = add_block(&mut m, f);
    let h = add_block(&mut m, f);
    // The entry IS the loop header: while (p1) { lbody } then b0.
    let cl = istrue(&mut m, lhdr, p1);
    cond_on(&mut m, lhdr, cl, lbody, b0);
    // lbody (protected by the plan): the plan's first wrap site.
    call_p1(&mut m, lbody, p1);
    emit_void(&mut m, lbody, Op::Branch { dest: lhdr });
    // b0 (protected): the cut conditional head.
    let c = istrue(&mut m, b0, p1);
    cond_on(&mut m, b0, c, t, e);
    emit_void(&mut m, t, Op::Throw { value: p2 });
    call_p1(&mut m, e, p1);
    emit_void(&mut m, e, Op::Branch { dest: j });
    call_p1(&mut m, j, p2);
    emit_void(&mut m, j, Op::Return { value: None });
    let exc = add_exception_param(&mut m, h);
    call_p1(&mut m, h, exc);
    emit_void(&mut m, h, Op::Branch { dest: j });
    link(&mut m, lhdr, lbody);
    link(&mut m, lhdr, b0);
    link(&mut m, lbody, lhdr);
    link(&mut m, b0, t);
    link(&mut m, b0, e);
    link(&mut m, e, j);
    link(&mut m, h, j);
    add_try(&mut m, f, vec![lbody, b0, t, e], h, exc);

    let s = structure(&m, f);
    assert_eq!(
        s.stats.try_join_hoists, 1,
        "the hoist fired (plan wrapped earlier in the loop): {:?}",
        s.stats
    );
    assert!(s.stats.try_splits >= 1, "the split is noted: {:?}", s.stats);
    assert!(
        s.stats.try_cuts >= 1,
        "the plan cuts the loop — noted: {:?}",
        s.stats
    );
}
/// The hoist inside a loop body: the plan cuts the surrounding loop
/// (the plan's protected range is a strict subset of the loop's
/// blocks), so the cut-boundary honesty note accompanies the hoist.
#[test]
fn cut_try_cuts_loop_note() {
    let mut m = mk_module();
    let f = add_func_named(&mut m, "f");
    let hdr = entry_of(&m, f);
    let _this = add_param(&mut m, f);
    let p1 = add_param(&mut m, f);
    let p2 = add_param(&mut m, f);
    let cnd = add_block(&mut m, f);
    let t = add_block(&mut m, f);
    let e = add_block(&mut m, f);
    let j = add_block(&mut m, f);
    let exit = add_block(&mut m, f);
    let fin = add_block(&mut m, f);
    let h = add_block(&mut m, f);
    // hdr: the loop header (UNPROTECTED) carrying the loop test.
    let c0 = istrue(&mut m, hdr, p1);
    cond_on(&mut m, hdr, c0, cnd, exit);
    // cnd (protected): the in-loop conditional head.
    let c1 = istrue(&mut m, cnd, p2);
    cond_on(&mut m, cnd, c1, t, e);
    // t (protected): terminal; e (protected): falls to the join.
    emit_void(&mut m, t, Op::Throw { value: p2 });
    call_p1(&mut m, e, p1);
    emit_void(&mut m, e, Op::Branch { dest: j });
    // j (unprotected): the hoisted join, looping back.
    call_p1(&mut m, j, p2);
    emit_void(&mut m, j, Op::Branch { dest: hdr });
    emit_void(&mut m, exit, Op::Branch { dest: fin });
    emit_void(&mut m, fin, Op::Return { value: None });
    let exc = add_exception_param(&mut m, h);
    call_p1(&mut m, h, exc);
    emit_void(&mut m, h, Op::Branch { dest: j });
    link(&mut m, hdr, cnd);
    link(&mut m, hdr, exit);
    link(&mut m, cnd, t);
    link(&mut m, cnd, e);
    link(&mut m, e, j);
    link(&mut m, j, hdr);
    link(&mut m, h, j);
    link(&mut m, exit, fin);
    add_try(&mut m, f, vec![cnd, t, e], h, exc);

    let s = structure(&m, f);
    assert_eq!(
        s.stats.try_join_hoists, 1,
        "the hoist fired in the loop: {:?}",
        s.stats
    );
    assert_eq!(
        s.stats.try_cuts, 1,
        "the plan cuts the loop — noted: {:?}",
        s.stats
    );
}

/// A one-armed cut `If` (the else side IS the merge): the missing arm
/// classifies to `None` while the then arm splits — the hoist proceeds.
#[test]
fn cut_try_one_armed_if() {
    let mut m = mk_module();
    let f = add_func_named(&mut m, "f");
    let b0 = entry_of(&m, f);
    let _this = add_param(&mut m, f);
    let p1 = add_param(&mut m, f);
    let p2 = add_param(&mut m, f);
    let th = add_block(&mut m, f);
    let x2 = add_block(&mut m, f);
    let hcont = add_block(&mut m, f);
    let j = add_block(&mut m, f);
    let h = add_block(&mut m, f);
    // b0 (protected): cond → th / hcont (the false edge falls straight
    // to the merge — a one-armed If).
    let c = istrue(&mut m, b0, p1);
    cond_on(&mut m, b0, c, th, hcont);
    // th (protected): the then arm's protected prefix.
    call_p1(&mut m, th, p1);
    emit_void(&mut m, th, Op::Branch { dest: x2 });
    // x2 (unprotected): the arm's tail (pure trampoline — phi-only).
    emit_void(&mut m, x2, Op::Branch { dest: hcont });
    // hcont (unprotected): the merge; the handler rejoins here.
    call_p1(&mut m, hcont, p2);
    emit_void(&mut m, hcont, Op::Branch { dest: j });
    emit_void(&mut m, j, Op::Return { value: None });
    let exc = add_exception_param(&mut m, h);
    call_p1(&mut m, h, exc);
    emit_void(&mut m, h, Op::Branch { dest: hcont });
    link(&mut m, b0, th);
    link(&mut m, b0, hcont);
    link(&mut m, th, x2);
    link(&mut m, x2, hcont);
    link(&mut m, hcont, j);
    link(&mut m, h, hcont);
    add_try(&mut m, f, vec![b0, th], h, exc);

    let s = structure(&m, f);
    assert_eq!(
        s.stats.try_join_hoists, 1,
        "the hoist fired with the one-armed If: {:?}",
        s.stats
    );
}

/// A protected arm whose block falls off the end (no throw/return)
/// fails the terminal-only check — the classify declines.
#[test]
fn cut_try_bail_arm_falls_off_end() {
    let (m, ct) = cut_try_base(&mut |m, ct| {
        // The then arm's throw is replaced by a plain call (the block
        // ends without a terminator).
        let last = last_inst(m, ct.t);
        let p1 = m.func(ct.f).unwrap().params[1];
        m.inst_mut(last).unwrap().op = Op::Call {
            callee: p1,
            this: None,
            args: vec![],
            kind: erek_ir::op::CallKind::Dynamic,
        };
    });
    assert_hoist_bailed(&structure(&m, ct.f));
}

/// A protected arm whose conditional's TRUE edge leaves the arm
/// without a structural action fails the terminal-only check.
#[test]
fn cut_try_bail_arm_cond_true_leaves() {
    let mut m = mk_module();
    let f = add_func_named(&mut m, "f");
    let b0 = entry_of(&m, f);
    let _this = add_param(&mut m, f);
    let p1 = add_param(&mut m, f);
    let p2 = add_param(&mut m, f);
    let tc = add_block(&mut m, f);
    let e = add_block(&mut m, f);
    let j1 = add_block(&mut m, f);
    let j2 = add_block(&mut m, f);
    let h = add_block(&mut m, f);
    // b0 (protected): cond → tc / e.
    let c = istrue(&mut m, b0, p1);
    cond_on(&mut m, b0, c, tc, e);
    // tc (protected): the then arm is JUST this conditional; both its
    // edges leave the arm (no break/continue action).
    let c1 = istrue(&mut m, tc, p2);
    cond_on(&mut m, tc, c1, j1, j2);
    // e (protected): the else arm falls to j1.
    call_p1(&mut m, e, p1);
    emit_void(&mut m, e, Op::Branch { dest: j1 });
    // j1/j2: unprotected continuations; the handler rejoins at j1.
    call_p1(&mut m, j1, p2);
    emit_void(&mut m, j1, Op::Return { value: None });
    call_p1(&mut m, j2, p2);
    emit_void(&mut m, j2, Op::Return { value: None });
    let exc = add_exception_param(&mut m, h);
    call_p1(&mut m, h, exc);
    emit_void(&mut m, h, Op::Branch { dest: j1 });
    link(&mut m, b0, tc);
    link(&mut m, b0, e);
    link(&mut m, tc, j1);
    link(&mut m, tc, j2);
    link(&mut m, e, j1);
    link(&mut m, h, j1);
    add_try(&mut m, f, vec![b0, tc, e], h, exc);
    let s = structure(&m, f);
    assert_hoist_bailed(&s);
}

/// A protected arm whose conditional's FALSE edge leaves the arm
/// without a structural action (the true edge stays in-arm and is
/// terminal) fails the terminal-only check.
#[test]
fn cut_try_bail_arm_cond_false_leaves() {
    let mut m = mk_module();
    let f = add_func_named(&mut m, "f");
    let b0 = entry_of(&m, f);
    let _this = add_param(&mut m, f);
    let p1 = add_param(&mut m, f);
    let p2 = add_param(&mut m, f);
    let tc = add_block(&mut m, f);
    let ta = add_block(&mut m, f);
    let e = add_block(&mut m, f);
    let j = add_block(&mut m, f);
    let h = add_block(&mut m, f);
    // b0 (protected): cond → tc / e.
    let c = istrue(&mut m, b0, p1);
    cond_on(&mut m, b0, c, tc, e);
    // tc (protected): cond → ta (in-arm, terminal) / j (leaves).
    let c1 = istrue(&mut m, tc, p2);
    cond_on(&mut m, tc, c1, ta, j);
    emit_void(&mut m, ta, Op::Throw { value: p1 });
    // e (protected): the else arm falls to j.
    call_p1(&mut m, e, p1);
    emit_void(&mut m, e, Op::Branch { dest: j });
    call_p1(&mut m, j, p2);
    emit_void(&mut m, j, Op::Return { value: None });
    let exc = add_exception_param(&mut m, h);
    call_p1(&mut m, h, exc);
    emit_void(&mut m, h, Op::Branch { dest: j });
    link(&mut m, b0, tc);
    link(&mut m, b0, e);
    link(&mut m, tc, ta);
    link(&mut m, tc, j);
    link(&mut m, e, j);
    link(&mut m, h, j);
    add_try(&mut m, f, vec![b0, tc, ta, e], h, exc);
    let s = structure(&m, f);
    assert_hoist_bailed(&s);
}

// ── The N77 de-absorption tower ──────────────────────────────────────
//
// Two handlers whose Normal-reachable sets share a continuation (the
// es2abc finally idiom's dispatcher tails): the tower emits each
// handler's unique prefix in its catch clause and the shared joins
// ONCE per tower level. Guard failures bail to the legacy absorbed
// emission (`deabsorb_bails`).

/// The tower fixture roles.
pub(super) struct Tower {
    pub(super) f: FuncId,
    pub(super) b0: BlockId,
    pub(super) h0: BlockId,
    pub(super) h1: BlockId,
    pub(super) disp: BlockId,
    pub(super) join: BlockId,
}

/// The base tower: R0 protects b0 (handler h0); R1 protects b0+h0
/// (handler h1 — the finally idiom). Both handlers fall to `disp`
/// (reachable ONLY from them — the shared join), which falls to the
/// try continuation `join`.
pub(super) fn tower_base(edit: &mut dyn FnMut(&mut Module, &Tower)) -> (Module, Tower) {
    let mut m = mk_module();
    let f = add_func_named(&mut m, "f");
    let b0 = entry_of(&m, f);
    let _this = add_param(&mut m, f);
    let p1 = add_param(&mut m, f);
    let h0 = add_block(&mut m, f);
    let h1 = add_block(&mut m, f);
    let disp = add_block(&mut m, f);
    let join = add_block(&mut m, f);

    // b0 (R0+R1): the throwing call, then the normal continuation.
    call_p1(&mut m, b0, p1);
    emit_void(&mut m, b0, Op::Branch { dest: join });
    // h0 (R0's catch; R1-protected): catch body, then the dispatcher.
    let e0 = add_exception_param(&mut m, h0);
    call_p1(&mut m, h0, e0);
    emit_void(&mut m, h0, Op::Branch { dest: disp });
    // h1 (R1's catch): the dispatch handler, falls into the dispatcher.
    let e1 = add_exception_param(&mut m, h1);
    call_p1(&mut m, h1, e1);
    emit_void(&mut m, h1, Op::Branch { dest: disp });
    // disp: the dispatcher body — reachable ONLY from h0 and h1.
    call_p1(&mut m, disp, p1);
    emit_void(&mut m, disp, Op::Branch { dest: join });
    // join: the try continuation.
    call_p1(&mut m, join, p1);
    emit_void(&mut m, join, Op::Return { value: None });

    link(&mut m, b0, join);
    link(&mut m, h0, disp);
    link(&mut m, h1, disp);
    link(&mut m, disp, join);
    add_try(&mut m, f, vec![b0], h0, e0);
    m.func_mut(f).unwrap().try_regions.push(TryRegion {
        protected: vec![b0, h0],
        catches: vec![Catch {
            handler: h1,
            exception: e1,
            type_class: None,
        }],
    });
    link_exc(&mut m, b0, h1);
    link_exc(&mut m, h0, h1);
    let tw = Tower {
        f,
        b0,
        h0,
        h1,
        disp,
        join,
    };
    edit(&mut m, &tw);
    (m, tw)
}

/// Assertion bundle for a tower bail: the de-absorption declined and
/// the legacy absorbed emission produced the try/catch.
pub(super) fn assert_tower_bailed(s: &Structured) {
    assert_eq!(s.stats.tower_deabsorbs, 0, "no tower: {:?}", s.stats);
    let mut all = Vec::new();
    flat(&s.body, &mut all);
    assert!(
        all.iter().any(|n| matches!(n, SNode::Try { .. })),
        "the legacy try/catch survives: {:?}",
        s.body
    );
}

/// The tower mainline: the two handlers' unique prefixes emit in their
/// clauses, the shared dispatcher ONCE after the outer try/catch.
#[test]
fn tower_mainline() {
    let (m, tw) = tower_base(&mut |_, _| ());
    let s = structure(&m, tw.f);
    assert_eq!(s.stats.tower_deabsorbs, 1, "tower fired: {:?}", s.stats);
    assert_eq!(s.stats.deabsorb_bails, 0, "no bail: {:?}", s.stats);
    assert_eq!(
        s.stats.deabsorb_join_blocks, 1,
        "the shared dispatcher emitted once: {:?}",
        s.stats
    );
}

/// A tower handler with no unique-prefix set (its entry is itself a
/// shared join — reachable from the other handler) declines the tower.
#[test]
fn tower_bail_handler_entry_shared() {
    let (m, tw) = tower_base(&mut |m, tw| {
        // h0 also branches to h1's entry (Normal): h1 becomes reachable
        // from two handler entries — it lands in the shared join set
        // and loses its unique prefix.
        set_term(m, tw.h0, Op::Branch { dest: tw.h1 });
        unlink(m, tw.h0, tw.disp);
        link(m, tw.h0, tw.h1);
    });
    assert_tower_bailed(&structure(&m, tw.f));
}
/// Two cut targets at one level with no trampoline-only path between
/// them (no common join head) decline the tower.
#[test]
fn tower_bail_no_common_join_head() {
    let (m, tw) = tower_base(&mut |m, tw| {
        // Both handlers split to two shared dispatchers with real
        // content: neither reaches the other through trampolines.
        let disp2 = add_block(m, tw.f);
        let p1 = m.func(tw.f).unwrap().params[1];
        call_p1(m, disp2, p1);
        emit_void(m, disp2, Op::Branch { dest: tw.join });
        let c0 = emit_before_term(
            m,
            tw.h0,
            Op::UnaryOp {
                op: UnOp::IsTrue,
                operand: p1,
            },
        );
        set_term(
            m,
            tw.h0,
            Op::CondBranch {
                cond: c0,
                true_dest: tw.disp,
                false_dest: disp2,
            },
        );
        let c1 = emit_before_term(
            m,
            tw.h1,
            Op::UnaryOp {
                op: UnOp::IsTrue,
                operand: p1,
            },
        );
        set_term(
            m,
            tw.h1,
            Op::CondBranch {
                cond: c1,
                true_dest: tw.disp,
                false_dest: disp2,
            },
        );
        link(m, tw.h0, disp2);
        link(m, tw.h1, disp2);
        link(m, disp2, tw.join);
    });
    assert_tower_bailed(&structure(&m, tw.f));
}
/// The shared continuation itself iterates: the join set carries a
/// loop, structured through the join shim (the root frame's
/// `loop_headers` only cover main-universe loops, so this shape takes
/// the tower path — pinned as the observed behavior).
#[test]
fn tower_join_with_loop_content() {
    let (m, tw) = tower_base(&mut |m, tw| {
        // The dispatcher becomes a small loop: disp ↔ dispb, exiting
        // to the join.
        let dispb = add_block(m, tw.f);
        let p1 = m.func(tw.f).unwrap().params[1];
        let c = emit_before_term(
            m,
            tw.disp,
            Op::UnaryOp {
                op: UnOp::IsTrue,
                operand: p1,
            },
        );
        set_term(
            m,
            tw.disp,
            Op::CondBranch {
                cond: c,
                true_dest: dispb,
                false_dest: tw.join,
            },
        );
        unlink(m, tw.disp, tw.join);
        call_p1(m, dispb, p1);
        emit_void(m, dispb, Op::Branch { dest: tw.disp });
        link(m, tw.disp, dispb);
        link(m, tw.disp, tw.join);
        link(m, dispb, tw.disp);
    });
    let s = structure(&m, tw.f);
    assert_eq!(
        s.stats.tower_deabsorbs, 1,
        "the tower fired with a looping join: {:?}",
        s.stats
    );
}
/// The AFTER-join's boundary edge to a block outside the caller's
/// verified continuation declines the tower.
#[test]
fn tower_bail_after_join_boundary() {
    let (m, tw) = tower_base(&mut |m, tw| {
        // A main-universe block AFTER the join: the dispatcher skips
        // the join and lands there directly — not the verified
        // continuation of the try/catch being built.
        let post = add_block(m, tw.f);
        let ret = add_block(m, tw.f);
        let p1 = m.func(tw.f).unwrap().params[1];
        call_p1(m, post, p1);
        emit_void(m, post, Op::Branch { dest: ret });
        emit_void(m, ret, Op::Return { value: None });
        set_term(m, tw.join, Op::Branch { dest: post });
        // The dispatcher's exit edge goes to `post` (past the join).
        set_term(m, tw.disp, Op::Branch { dest: post });
        unlink(m, tw.disp, tw.join);
        link(m, tw.join, post);
        link(m, post, ret);
        link(m, tw.disp, post);
    });
    assert_tower_bailed(&structure(&m, tw.f));
}

/// The tower with a two-catch INNER plan merges the typed handlers
/// with the honesty note (level-0 multi-catch).
#[test]
fn tower_multi_catch_inner() {
    let (m, tw) = tower_base(&mut |m, tw| {
        let h0b = add_block(m, tw.f);
        let e0b = add_exception_param(m, h0b);
        call_p1(m, h0b, e0b);
        emit_void(m, h0b, Op::Branch { dest: tw.disp });
        let tc = add_catch_class(m, "LExc7;");
        m.func_mut(tw.f).unwrap().try_regions[0]
            .catches
            .push(Catch {
                handler: h0b,
                exception: e0b,
                type_class: Some(tc),
            });
        link(m, h0b, tw.disp);
        link_exc(m, tw.b0, h0b);
    });
    let s = structure(&m, tw.f);
    assert_eq!(
        s.stats.tower_deabsorbs, 1,
        "tower fired (multi-catch inner): {:?}",
        s.stats
    );
    assert_eq!(s.stats.multi_catch, 1, "the merge note: {:?}", s.stats);
}

/// The tower with a two-catch OUTER (chain) plan merges the typed
/// handlers at the chain level.
#[test]
fn tower_multi_catch_outer() {
    let (m, tw) = tower_base(&mut |m, tw| {
        let h1b = add_block(m, tw.f);
        let e1b = add_exception_param(m, h1b);
        call_p1(m, h1b, e1b);
        emit_void(m, h1b, Op::Branch { dest: tw.disp });
        let tc = add_catch_class(m, "LExc9;");
        m.func_mut(tw.f).unwrap().try_regions[1]
            .catches
            .push(Catch {
                handler: h1b,
                exception: e1b,
                type_class: Some(tc),
            });
        link(m, h1b, tw.disp);
        link_exc(m, tw.b0, h1b);
        link_exc(m, tw.h0, h1b);
    });
    let s = structure(&m, tw.f);
    assert_eq!(
        s.stats.tower_deabsorbs, 1,
        "tower fired (multi-catch outer): {:?}",
        s.stats
    );
    assert_eq!(s.stats.multi_catch, 1, "the merge note: {:?}", s.stats);
}

/// A two-level handler-protecting chain (finally around finally) over
/// the shared dispatcher: the tower emits all three clause levels.
#[test]
fn tower_chain_two_deep() {
    let (m, tw) = tower_base(&mut |m, tw| {
        let h2 = add_block(m, tw.f);
        let e2 = add_exception_param(m, h2);
        call_p1(m, h2, e2);
        emit_void(m, h2, Op::Branch { dest: tw.disp });
        m.func_mut(tw.f).unwrap().try_regions.push(TryRegion {
            protected: vec![tw.b0, tw.h0, tw.h1],
            catches: vec![Catch {
                handler: h2,
                exception: e2,
                type_class: None,
            }],
        });
        link(m, h2, tw.disp);
        link_exc(m, tw.b0, h2);
        link_exc(m, tw.h0, h2);
        link_exc(m, tw.h1, h2);
    });
    let s = structure(&m, tw.f);
    assert_eq!(
        s.stats.tower_deabsorbs, 1,
        "the two-level tower fired: {:?}",
        s.stats
    );
    assert_eq!(
        s.stats.deabsorb_join_blocks, 1,
        "the shared dispatcher emitted once: {:?}",
        s.stats
    );
}
/// The tower's plan also cuts a structured region (its protected range
/// partially overlaps a LATER loop): the cut-boundary honesty note
/// rides the tower emission.
#[test]
fn tower_plan_cuts_loop() {
    let (m, tw) = tower_base(&mut |m, tw| {
        // A loop AFTER the join whose body block is protected by both
        // tower plans — the plans' ranges cut the loop.
        let lhdr = add_block(m, tw.f);
        let lbody = add_block(m, tw.f);
        let ret = add_block(m, tw.f);
        let p1 = m.func(tw.f).unwrap().params[1];
        let c = istrue(m, lhdr, p1);
        cond_on(m, lhdr, c, lbody, ret);
        call_p1(m, lbody, p1);
        emit_void(m, lbody, Op::Branch { dest: lhdr });
        emit_void(m, ret, Op::Return { value: None });
        set_term(m, tw.join, Op::Branch { dest: lhdr });
        link(m, tw.join, lhdr);
        link(m, lhdr, lbody);
        link(m, lbody, lhdr);
        link(m, lhdr, ret);
        // Both tower plans cut the loop.
        m.func_mut(tw.f).unwrap().try_regions[0]
            .protected
            .push(lbody);
        m.func_mut(tw.f).unwrap().try_regions[1]
            .protected
            .push(lbody);
        link_exc(m, lbody, tw.h0);
        link_exc(m, lbody, tw.h1);
    });
    let s = structure(&m, tw.f);
    assert_eq!(
        s.stats.tower_deabsorbs, 1,
        "the tower fired (plan cuts the loop): {:?}",
        s.stats
    );
    assert!(s.stats.try_cuts >= 1, "the cut is noted: {:?}", s.stats);
}

/// The tower's verified continuation walks through a pure trampoline
/// (the after-join boundary check follows empty branch blocks).
#[test]
fn tower_follow_trampoline() {
    let (m, tw) = tower_base(&mut |m, tw| {
        // The join becomes a pure trampoline to the real continuation.
        let real = add_block(m, tw.f);
        let p1 = m.func(tw.f).unwrap().params[1];
        // join keeps only its branch (drop its call): empty trampoline.
        let join_insts = m.block(tw.join).unwrap().insts.clone();
        for &i in &join_insts[..join_insts.len() - 1] {
            // Remove the call from the join block.
            let insts = &mut m.block_mut(tw.join).unwrap().insts;
            insts.retain(|&x| x != i);
        }
        call_p1(m, real, p1);
        emit_void(m, real, Op::Return { value: None });
        set_term(m, tw.join, Op::Branch { dest: real });
        link(m, tw.join, real);
    });
    let s = structure(&m, tw.f);
    assert_eq!(
        s.stats.tower_deabsorbs, 1,
        "the tower fired (trampoline follow): {:?}",
        s.stats
    );
}

/// The raw N77 tower exploration shape: two handlers sharing a
/// dispatch-only continuation (the de-absorption collapses the inner
/// try/catch into the outer dispatcher).
#[test]
fn tower_dispatch_shared_raw_shape() {
    let mut m = mk_module();
    let f = add_func_named(&mut m, "f");
    let b0 = entry_of(&m, f);
    let _this = add_param(&mut m, f);
    let p1 = add_param(&mut m, f);
    let h0 = add_block(&mut m, f);
    let h1 = add_block(&mut m, f);
    let disp = add_block(&mut m, f);
    let join = add_block(&mut m, f);
    // b0 (R0+R1): the throwing call, then the normal continuation.
    call_p1(&mut m, b0, p1);
    emit_void(&mut m, b0, Op::Branch { dest: join });
    // h0 (R0's catch; R1-protected): catch body, then the dispatcher.
    let e0 = add_exception_param(&mut m, h0);
    call_p1(&mut m, h0, e0);
    emit_void(&mut m, h0, Op::Branch { dest: disp });
    // h1 (R1's catch): the dispatch handler, falls into the dispatcher.
    let e1 = add_exception_param(&mut m, h1);
    emit_void(&mut m, h1, Op::Branch { dest: disp });
    // disp: the dispatcher body — reachable ONLY from h0 and h1.
    call_p1(&mut m, disp, p1);
    emit_void(&mut m, disp, Op::Branch { dest: join });
    // join: the try continuation.
    call_p1(&mut m, join, p1);
    emit_void(&mut m, join, Op::Return { value: None });
    link(&mut m, b0, join);
    link(&mut m, h0, disp);
    link(&mut m, h1, disp);
    link(&mut m, disp, join);
    add_try(&mut m, f, vec![b0], h0, e0);
    m.func_mut(f).unwrap().try_regions.push(TryRegion {
        protected: vec![b0, h0],
        catches: vec![Catch {
            handler: h1,
            exception: e1,
            type_class: None,
        }],
    });
    link_exc(&mut m, b0, h1);
    link_exc(&mut m, h0, h1);
    let s = structure(&m, f);
    assert_eq!(
        s.stats.tower_deabsorbs, 1,
        "the tower collapses: {:?}",
        s.stats
    );
    assert_eq!(
        s.stats.deabsorb_join_blocks, 1,
        "one join block: {:?}",
        s.stats
    );
}

/// The join hoist with the plan-shared entry block (`pre` is inside
/// the protected range and falls to the conditional).
#[test]
fn cut_try_hoist_shared_entry() {
    let mut m = mk_module();
    let f = add_func_named(&mut m, "f");
    let pre = entry_of(&m, f);
    let _this = add_param(&mut m, f);
    let p1 = add_param(&mut m, f);
    let p2 = add_param(&mut m, f);
    let b0 = add_block(&mut m, f);
    let t = add_block(&mut m, f);
    let e = add_block(&mut m, f);
    let j = add_block(&mut m, f);
    let h = add_block(&mut m, f);
    // pre (protected): the entry, falls to b0.
    call_p1(&mut m, pre, p1);
    emit_void(&mut m, pre, Op::Branch { dest: b0 });
    let c = istrue(&mut m, b0, p1);
    cond_on(&mut m, b0, c, t, e);
    emit_void(&mut m, t, Op::Throw { value: p2 });
    call_p1(&mut m, e, p1);
    emit_void(&mut m, e, Op::Branch { dest: j });
    call_p1(&mut m, j, p2);
    emit_void(&mut m, j, Op::Return { value: None });
    let exc = add_exception_param(&mut m, h);
    call_p1(&mut m, h, exc);
    emit_void(&mut m, h, Op::Branch { dest: j });
    link(&mut m, pre, b0);
    link(&mut m, b0, t);
    link(&mut m, b0, e);
    link(&mut m, e, j);
    link(&mut m, h, j);
    add_try(&mut m, f, vec![pre, b0, t, e], h, exc);
    let s = structure(&m, f);
    assert_eq!(s.stats.try_join_hoists, 1, "the hoist fires: {:?}", s.stats);
}

/// The de-absorption's unique-set boundary cutting a handler
/// conditional: h0's true arm is its unique prefix while the false arm
/// sits in the shared dispatcher — the de-absorption module collapses
/// the (true-in, false-out) conditional to a branch.
#[test]
fn tower_uniq_cond_boundary() {
    let mut m = mk_module();
    let f = add_func_named(&mut m, "f");
    let b0 = entry_of(&m, f);
    let _this = add_param(&mut m, f);
    let p1 = add_param(&mut m, f);
    let p2 = add_param(&mut m, f);
    let h0 = add_block(&mut m, f);
    let hb = add_block(&mut m, f);
    let h1 = add_block(&mut m, f);
    let disp = add_block(&mut m, f);
    let join = add_block(&mut m, f);
    call_p1(&mut m, b0, p1);
    emit_void(&mut m, b0, Op::Branch { dest: join });
    // h0 (R0's catch; R1-protected): cond → hb / disp.
    let e0 = add_exception_param(&mut m, h0);
    call_p1(&mut m, h0, e0);
    let c = istrue(&mut m, h0, p2);
    cond_on(&mut m, h0, c, hb, disp);
    // hb: h0's unique arm, then the dispatcher.
    call_p1(&mut m, hb, e0);
    emit_void(&mut m, hb, Op::Branch { dest: disp });
    let e1 = add_exception_param(&mut m, h1);
    emit_void(&mut m, h1, Op::Branch { dest: disp });
    call_p1(&mut m, disp, p1);
    emit_void(&mut m, disp, Op::Branch { dest: join });
    call_p1(&mut m, join, p1);
    emit_void(&mut m, join, Op::Return { value: None });
    link(&mut m, b0, join);
    link(&mut m, h0, hb);
    link(&mut m, h0, disp);
    link(&mut m, hb, disp);
    link(&mut m, h1, disp);
    link(&mut m, disp, join);
    add_try(&mut m, f, vec![b0], h0, e0);
    m.func_mut(f).unwrap().try_regions.push(TryRegion {
        protected: vec![b0, h0],
        catches: vec![Catch {
            handler: h1,
            exception: e1,
            type_class: None,
        }],
    });
    link_exc(&mut m, b0, h1);
    link_exc(&mut m, h0, h1);
    let s = structure(&m, f);
    assert_eq!(
        s.stats.tower_deabsorbs, 1,
        "the tower collapses: {:?}",
        s.stats
    );
    assert_eq!(
        s.stats.deabsorb_join_blocks, 1,
        "one join block: {:?}",
        s.stats
    );
}

/// A try over a MIDDLE block of a sequence: the whole sequence defers
/// in the classify (the protected run starts after an unprotected
/// sibling), so the hoist declines and the generic wrap applies.
#[test]
fn cut_try_defer_whole_sequence() {
    let mut m = mk_module();
    let f = add_func_named(&mut m, "f");
    let b0 = entry_of(&m, f);
    let _this = add_param(&mut m, f);
    let p1 = add_param(&mut m, f);
    let p2 = add_param(&mut m, f);
    let u1 = add_block(&mut m, f);
    let mid = add_block(&mut m, f);
    let u2 = add_block(&mut m, f);
    let h = add_block(&mut m, f);
    call_p1(&mut m, b0, p1);
    emit_void(&mut m, b0, Op::Branch { dest: u1 });
    call_p1(&mut m, u1, p1);
    emit_void(&mut m, u1, Op::Branch { dest: mid });
    // mid: the protected middle block.
    call_p1(&mut m, mid, p2);
    emit_void(&mut m, mid, Op::Branch { dest: u2 });
    call_p1(&mut m, u2, p2);
    emit_void(&mut m, u2, Op::Return { value: None });
    let exc = add_exception_param(&mut m, h);
    call_p1(&mut m, h, exc);
    emit_void(&mut m, h, Op::Branch { dest: u2 });
    link(&mut m, b0, u1);
    link(&mut m, u1, mid);
    link(&mut m, mid, u2);
    link(&mut m, h, u2);
    add_try(&mut m, f, vec![mid], h, exc);
    let s = structure(&m, f);
    assert_eq!(
        s.stats.try_join_hoists, 0,
        "no hoist (the whole sequence defers): {:?}",
        s.stats
    );
    assert_eq!(s.stats.try_catches, 1, "the generic wrap: {:?}", s.stats);
}

/// The tower's follow chain walking pure trampolines: the caller's
/// continuation starts with an empty trampoline into a main-empty
/// conditional (the chain walk's non-Branch stop).
#[test]
fn tower_follow_cond_trampoline() {
    let (m, tw) = tower_base(&mut |m, tw| {
        let p1 = m.func(tw.f).unwrap().params[1];
        let t1 = add_block(m, tw.f);
        let t2 = add_block(m, tw.f);
        let real = add_block(m, tw.f);
        let real2 = add_block(m, tw.f);
        // join → t1 (empty trampoline) → t2 (main-empty Cond) →
        // real/real2 (the follow chain walks both stops).
        set_term(m, tw.join, Op::Branch { dest: t1 });
        emit_void(m, t1, Op::Branch { dest: t2 });
        // t2's cond value is defined in join (before its terminator) so
        // t2's own main run stays empty.
        let c = emit_before_term(
            m,
            tw.join,
            Op::UnaryOp {
                op: UnOp::IsTrue,
                operand: p1,
            },
        );
        emit_void(
            m,
            t2,
            Op::CondBranch {
                cond: c,
                true_dest: real,
                false_dest: real2,
            },
        );
        call_p1(m, real, p1);
        emit_void(m, real, Op::Return { value: None });
        call_p1(m, real2, p1);
        emit_void(m, real2, Op::Return { value: None });
        link(m, tw.join, t1);
        link(m, t1, t2);
        link(m, t2, real);
        link(m, t2, real2);
    });
    let s = structure(&m, tw.f);
    assert_eq!(
        s.stats.tower_deabsorbs, 1,
        "the tower fires past the trampoline chain: {:?}",
        s.stats
    );
}

/// The tower's join head being a pure trampoline into a main-empty
/// conditional (the clause fall-out chain walks through it to its
/// non-Branch stop).
#[test]
fn tower_chain_at_cond_trampoline() {
    let (m, tw) = tower_base(&mut |m, tw| {
        let p1 = m.func(tw.f).unwrap().params[1];
        let t2 = add_block(m, tw.f);
        let real = add_block(m, tw.f);
        // disp becomes a pure trampoline (drop its call), branching to
        // t2 (a main-empty Cond whose value b0 defines).
        let last = last_inst(m, tw.disp);
        m.block_mut(tw.disp).unwrap().insts.retain(|&i| i == last);
        set_term(m, tw.disp, Op::Branch { dest: t2 });
        unlink(m, tw.disp, tw.join);
        let c = emit_before_term(
            m,
            tw.b0,
            Op::UnaryOp {
                op: UnOp::IsTrue,
                operand: p1,
            },
        );
        emit_void(
            m,
            t2,
            Op::CondBranch {
                cond: c,
                true_dest: real,
                false_dest: tw.join,
            },
        );
        call_p1(m, real, p1);
        emit_void(m, real, Op::Branch { dest: tw.join });
        link(m, tw.disp, t2);
        link(m, t2, real);
        link(m, t2, tw.join);
        link(m, real, tw.join);
    });
    let s = structure(&m, tw.f);
    assert_eq!(
        s.stats.tower_deabsorbs, 1,
        "the tower fires with the trampoline join head: {:?}",
        s.stats
    );
    assert_eq!(
        s.stats.deabsorb_join_blocks, 3,
        "three join blocks: {:?}",
        s.stats
    );
}

/// The exotic handler: the ancestor trim swallows the handler's OWN
/// entry (it is Normal-reachable from the outer handler's sub-CFG), so
/// no shim tree is built and the catch body is the honest fallback.
#[test]
fn handler_entry_swallowed_by_ancestor() {
    let mut m = mk_module();
    let f = add_func_named(&mut m, "f");
    let b0 = entry_of(&m, f);
    let _this = add_param(&mut m, f);
    let p1 = add_param(&mut m, f);
    let p2 = add_param(&mut m, f);
    let join = add_block(&mut m, f);
    let h1 = add_block(&mut m, f);
    let hx = add_block(&mut m, f);
    let h = add_block(&mut m, f);
    let hend = add_block(&mut m, f);
    // b0 (R1-protected): the throwing call.
    call_p1(&mut m, b0, p1);
    emit_void(&mut m, b0, Op::Branch { dest: join });
    emit_void(&mut m, join, Op::Return { value: None });
    // h1 (R1's catch): falls through hx (R2's protected) toward h —
    // h is Normal-reachable from h1 (an exotic shared entry).
    let e1 = add_exception_param(&mut m, h1);
    call_p1(&mut m, h1, e1);
    emit_void(&mut m, h1, Op::Branch { dest: hx });
    // hx (R2's protected block, inside h1's reach): throws again.
    call_p1(&mut m, hx, p2);
    emit_void(&mut m, hx, Op::Branch { dest: h });
    // h (R2's catch): Normal-reachable from h1 — its own set loses it.
    let e2 = add_exception_param(&mut m, h);
    call_p1(&mut m, h, e2);
    emit_void(&mut m, h, Op::Branch { dest: hend });
    emit_void(&mut m, hend, Op::Return { value: None });
    link(&mut m, b0, join);
    link(&mut m, h1, hx);
    link(&mut m, hx, h);
    link(&mut m, h, hend);
    add_try(&mut m, f, vec![b0], h1, e1);
    m.func_mut(f).unwrap().try_regions.push(TryRegion {
        protected: vec![hx],
        catches: vec![Catch {
            handler: h,
            exception: e2,
            type_class: None,
        }],
    });
    link_exc(&mut m, hx, h);
    let s = structure(&m, f);
    assert_eq!(
        s.stats.handler_shims, 1,
        "only the outer handler gets a shim: {:?}",
        s.stats
    );
    let text = decompiled(&m);
    assert!(
        text.contains("body unavailable (no shim — exotic entry shape)"),
        "the honest fallback body: {text}"
    );
}

/// A tower whose inner handler has no catch binding (the optional
/// `catch {` shape): the de-absorbed clause emits without a binding.
#[test]
fn tower_handler_without_binding() {
    let mut m = mk_module();
    let f = add_func_named(&mut m, "f");
    let b0 = entry_of(&m, f);
    let _this = add_param(&mut m, f);
    let p1 = add_param(&mut m, f);
    let h0 = add_block(&mut m, f);
    let h1 = add_block(&mut m, f);
    let disp = add_block(&mut m, f);
    let join = add_block(&mut m, f);
    call_p1(&mut m, b0, p1);
    emit_void(&mut m, b0, Op::Branch { dest: join });
    // h0 (R0's catch; R1-protected): never reads the exception.
    call_p1(&mut m, h0, p1);
    emit_void(&mut m, h0, Op::Branch { dest: disp });
    let e1 = add_exception_param(&mut m, h1);
    emit_void(&mut m, h1, Op::Branch { dest: disp });
    call_p1(&mut m, disp, p1);
    emit_void(&mut m, disp, Op::Branch { dest: join });
    call_p1(&mut m, join, p1);
    emit_void(&mut m, join, Op::Return { value: None });
    link(&mut m, b0, join);
    link(&mut m, h0, disp);
    link(&mut m, h1, disp);
    link(&mut m, disp, join);
    m.func_mut(f).unwrap().try_regions.push(TryRegion {
        protected: vec![b0],
        catches: vec![Catch {
            handler: h0,
            exception: e1,
            type_class: None,
        }],
    });
    link_exc(&mut m, b0, h0);
    m.func_mut(f).unwrap().try_regions.push(TryRegion {
        protected: vec![b0, h0],
        catches: vec![Catch {
            handler: h1,
            exception: e1,
            type_class: None,
        }],
    });
    link_exc(&mut m, b0, h1);
    link_exc(&mut m, h0, h1);
    // Stage A mints CatchBind for every catch; the optional-binding
    // shape reaches Stage B without one — strip h0's marker to model
    // that input (mirrors handler_without_catch_binding).
    let mut rf = recover_func(&m, f);
    for blk in &mut rf.blocks {
        if blk.block == h0 {
            blk.stmts.retain(|s| !matches!(s, Stmt::CatchBind { .. }));
        }
    }
    let s = structure_func(&m, &rf);
    assert_eq!(s.stats.tower_deabsorbs, 1, "the tower fires: {:?}", s.stats);
    let mut all = Vec::new();
    flat(&s.body, &mut all);
    assert!(
        all.iter().any(|n| matches!(n, SNode::Try { catches, .. }
            if catches.iter().any(|c| c.binding.is_none()))),
        "the binding-less clause: {:?}",
        s.body
    );
}

/// Issue `#147` Part 3.1: nested `CutTryPlan` where inner `p` has an abrupt
/// rethrow `CleanUp` handler (`rejoin_0 == None`) and outer `q` in `outer_chain`
/// rejoins at the deferred join continuation (`rejoin_entry == Some(_)`).
#[test]
fn cut_try_abrupt_inner_cleanup_with_rejoining_outer_finally_hoists() {
    let mut m = mk_module();
    let f = add_func_named(&mut m, "nestedCutAbruptInner");
    let b0 = entry_of(&m, f);
    let _this = add_param(&mut m, f);
    let p1 = add_param(&mut m, f);
    let p2 = add_param(&mut m, f);
    let t = add_block(&mut m, f);
    let e = add_block(&mut m, f);
    let j = add_block(&mut m, f);
    let h_inner = add_block(&mut m, f);
    let h_outer = add_block(&mut m, f);

    // b0 -> t (abrupt throw) / e (falls to unprotected join `j`).
    let c = istrue(&mut m, b0, p1);
    cond_on(&mut m, b0, c, t, e);
    emit_void(&mut m, t, Op::Throw { value: p2 });
    call_p1(&mut m, e, p1);
    emit_void(&mut m, e, Op::Branch { dest: j });
    call_p1(&mut m, j, p2);
    emit_void(&mut m, j, Op::Return { value: None });

    // Inner handler `h_inner`: abrupt `CleanUp` rethrow (`rejoin_0 == None`).
    let e_in = add_exception_param(&mut m, h_inner);
    emit_void(&mut m, h_inner, Op::Throw { value: e_in });

    // Outer handler `h_outer`: protects `b0..e` AND `h_inner`, and rejoins at `j`!
    let e_out = add_exception_param(&mut m, h_outer);
    call_p1(&mut m, h_outer, e_out);
    emit_void(&mut m, h_outer, Op::Branch { dest: j });

    link(&mut m, b0, t);
    link(&mut m, b0, e);
    link(&mut m, e, j);
    link(&mut m, h_outer, j);

    add_try(&mut m, f, vec![b0, t, e], h_inner, e_in);
    m.func_mut(f).unwrap().try_regions.push(TryRegion {
        protected: vec![b0, t, e, h_inner],
        catches: vec![Catch {
            handler: h_outer,
            exception: e_out,
            type_class: None,
        }],
    });
    for blk in [b0, t, e, h_inner] {
        link_exc(&mut m, blk, h_outer);
    }

    let s = structure(&m, f);
    assert_eq!(
        s.stats.try_join_hoists, 1,
        "abrupt inner + rejoining outer CutTryPlan must hoist: {:?}",
        s.stats
    );
    let mut all = Vec::new();
    flat(&s.body, &mut all);
    let try_count = all
        .iter()
        .filter(|n| matches!(n, SNode::Try { .. }))
        .count();
    assert_eq!(
        try_count, 2,
        "both inner and outer Try handlers must be preserved without duplication: {:?}",
        s.body
    );

    // Verify exact nesting structure, handler identities, and single post-Try placement of `j`:
    let Some(outer_pos) = s.body.iter().position(|n| matches!(n, SNode::Try { .. })) else {
        panic!("expected top-level outer SNode::Try: {:?}", s.body);
    };
    let SNode::Try {
        body: outer_body,
        catches: outer_catches,
        finally: None,
        ..
    } = &s.body[outer_pos]
    else {
        panic!(
            "expected outer Try without finally: {:?}",
            s.body[outer_pos]
        );
    };
    assert_eq!(outer_catches.len(), 1);
    // `h_outer` calls `p1(e_out)` (not `Throw`), whereas `h_inner` is an abrupt `Throw(e_in)`.
    let mut outer_catch_nodes = Vec::new();
    flat(&outer_catches[0].body, &mut outer_catch_nodes);
    let outer_catch_has_call = outer_catch_nodes.iter().any(|n| match n {
        SNode::Stmts(ls) => ls.iter().any(|l| {
            matches!(
                l,
                erek_decompile::structure::Leaf::Raw(erek_decompile::recover::Stmt::Expr(
                    erek_decompile::sugar::Expr::Call { .. }
                ))
            )
        }),
        _ => false,
    });
    assert!(
        outer_catch_has_call,
        "outer Try catch must be h_outer (with call): {outer_catches:?}"
    );
    let inner_try = outer_body
        .iter()
        .find_map(|n| match n {
            SNode::Try { catches, .. } => Some(catches),
            _ => None,
        })
        .expect("outer Try.body must wrap inner Try");
    assert_eq!(inner_try.len(), 1);
    let mut inner_catch_nodes = Vec::new();
    flat(&inner_try[0].body, &mut inner_catch_nodes);
    let inner_catch_is_throw = inner_catch_nodes.iter().any(|n| match n {
        SNode::Stmts(ls) => ls.iter().any(|l| {
            matches!(
                l,
                erek_decompile::structure::Leaf::Raw(erek_decompile::recover::Stmt::Throw(_))
            )
        }),
        _ => false,
    });
    assert!(
        inner_catch_is_throw,
        "inner Try catch must be abrupt h_inner rethrow: {inner_try:?}"
    );
    // The deferred join block `j` (`call_p1(p2); return;`) must sit AFTER `s.body[outer_pos]`
    // and execute `Return` exactly once in the structured AST.
    let post_outer = &s.body[outer_pos + 1..];
    let mut post_flat = Vec::new();
    flat(post_outer, &mut post_flat);
    let post_returns = post_flat
        .iter()
        .filter(|n| match n {
            SNode::Stmts(ls) => ls.iter().any(|l| {
                matches!(
                    l,
                    erek_decompile::structure::Leaf::Raw(erek_decompile::recover::Stmt::Return(_))
                )
            }),
            _ => false,
        })
        .count();
    let total_returns = all
        .iter()
        .filter(|n| match n {
            SNode::Stmts(ls) => ls.iter().any(|l| {
                matches!(
                    l,
                    erek_decompile::structure::Leaf::Raw(erek_decompile::recover::Stmt::Return(_))
                )
            }),
            _ => false,
        })
        .count();
    assert_eq!(
        (post_returns, total_returns),
        (1, 1),
        "deferred join j must appear exactly once after outer Try: {:?}",
        s.body
    );
}

/// Coercive loose-equality prefix guard (#147): in `defer_prefix_phi_only` (`try_cut.rs`), a deferred
/// try-path-only prefix terminator testing `p1 == 0` (`CmpOp::Eq` against a non-nullish
/// primitive literal) invokes `ToPrimitive(p1)` when `p1` is an Object and CAN throw,
/// so join hoisting must decline (`try_join_hoists == 0`), whereas `p1 == null` and
/// `p1 === 0` cannot throw and hoist cleanly (`try_join_hoists == 1`).
#[test]
fn cut_try_defer_prefix_rejects_coercive_loose_eq_and_accepts_nullish_or_strict_eq() {
    let build_prefix_cond_case = |op: erek_ir::op::CmpOp, lit: erek_ir::consts::Const| {
        let mut m = mk_module();
        let f = add_func_named(&mut m, "f");
        let b0 = entry_of(&m, f);
        let _this = add_param(&mut m, f);
        let p1 = add_param(&mut m, f);
        let p2 = add_param(&mut m, f);
        let t = add_block(&mut m, f);
        let e = add_block(&mut m, f);
        let mid = add_block(&mut m, f);
        let mid_t = add_block(&mut m, f);
        let mid_f = add_block(&mut m, f);
        let j = add_block(&mut m, f);
        let h = add_block(&mut m, f);

        let c = istrue(&mut m, b0, p1);
        cond_on(&mut m, b0, c, t, e);
        emit_void(&mut m, t, Op::Throw { value: p2 });
        let tmp = call_p1(&mut m, e, p1);
        emit_void(&mut m, e, Op::Branch { dest: mid });

        // `mid` (unprotected prefix before rejoin `j`): pure phi/empty main stmts,
        // branching on `tmp <op> <lit>` into two empty arms that merge into `j`.
        let cid = m.consts.push(lit);
        let rhs = emit(&mut m, mid, Op::LoadConst(cid));
        let cmp_v = emit(&mut m, mid, Op::Compare { op, lhs: tmp, rhs });
        cond_on(&mut m, mid, cmp_v, mid_t, mid_f);
        emit_void(&mut m, mid_t, Op::Branch { dest: j });
        emit_void(&mut m, mid_f, Op::Branch { dest: j });

        call_p1(&mut m, j, p2);
        emit_void(&mut m, j, Op::Return { value: None });

        let exc = add_exception_param(&mut m, h);
        call_p1(&mut m, h, exc);
        emit_void(&mut m, h, Op::Branch { dest: j });

        link(&mut m, b0, t);
        link(&mut m, b0, e);
        link(&mut m, e, mid);
        link(&mut m, mid, mid_t);
        link(&mut m, mid, mid_f);
        link(&mut m, mid_t, j);
        link(&mut m, mid_f, j);
        link(&mut m, h, j);
        add_try(&mut m, f, vec![b0, t, e], h, exc);
        (m, f)
    };

    // Negative: `p1 == 0` (`ToPrimitive` can throw!) -> bail (`try_join_hoists == 0`).
    let (m_bad, f_bad) =
        build_prefix_cond_case(erek_ir::op::CmpOp::Eq, erek_ir::consts::Const::number(0.0));
    assert_hoist_bailed(&structure(&m_bad, f_bad));

    // Positive 1: `p1 == null` (nullish comparison never calls `ToPrimitive`) -> hoists!
    let (m_null, f_null) =
        build_prefix_cond_case(erek_ir::op::CmpOp::Eq, erek_ir::consts::Const::Null);
    assert_eq!(
        structure(&m_null, f_null).stats.try_join_hoists,
        1,
        "`p1 == null` prefix terminator cannot throw and must allow try_join_hoist"
    );

    // Positive 2: `p1 === 0` (strict equality never calls `ToPrimitive`) -> hoists!
    let (m_strict, f_strict) = build_prefix_cond_case(
        erek_ir::op::CmpOp::StrictEq,
        erek_ir::consts::Const::number(0.0),
    );
    assert_eq!(
        structure(&m_strict, f_strict).stats.try_join_hoists,
        1,
        "`p1 === 0` prefix terminator cannot throw and must allow try_join_hoist"
    );
}

/// Shared nested catch handler (`aset.contains(&h)`) inside an outer catch `a`:
/// when `tr` inside `a` jumps on normal completion directly to its own `.catchall`
/// handler `h` (`es2abc --opt-level 2` `AsyncIteratorClose` rethrow continuation
/// `v1 = v0; throw outer_e;`), `build_shims` retains `h`'s shim iff `approx_sets[&h]`
/// is closed, acyclic, 100% abrupt (`throw` / `return`), `CatchBind`-independent,
/// pure, and idempotent (`H ; H ≡ H`), and falls back to `"body unavailable"` on
/// any violation (`x = x + 1`, reading `written_phis` in `PhiAssign` RHS, or reading
/// `h`'s own `CatchBind`).
#[test]
fn shared_nested_abrupt_idempotent_catch_shim_retained_and_violations_rejected() {
    let has_unavailable_honest = |body: &[SNode]| -> bool {
        let mut all = Vec::new();
        flat(body, &mut all);
        all.iter().any(|n| {
            matches!(
                n,
                SNode::Honest(msg) if msg.contains("body unavailable")
            )
        })
    };

    struct SharedNestedEnv {
        b_inner: BlockId,
        h_inner: BlockId,
        outer_e: ValueId,
        inner_e: ValueId,
        v0: ValueId,
    }

    // Helper building an outer try `b0 -> h_outer`, where `h_outer` executes an
    // inner `try { call(p1); jmp h_inner } catch (inner_e) { h_inner }`.
    let build_shared_nested_fixture = |populate_h_inner: &dyn Fn(&mut Module, SharedNestedEnv)| {
        let mut m = mk_module();
        let f = add_func_named(&mut m, "sharedNestedHandler");
        let b0 = entry_of(&m, f);
        let _this = add_param(&mut m, f);
        let p1 = add_param(&mut m, f);
        let p2 = add_param(&mut m, f);

        let h_outer = add_block(&mut m, f);
        let b_inner = add_block(&mut m, f);
        let h_inner = add_block(&mut m, f);

        // b0 (protected by outer try): side-effect call then return.
        call_p1(&mut m, b0, p1);
        emit_void(&mut m, b0, Op::Return { value: None });

        // h_outer: binds `outer_e`, enters `b_inner` (protected by inner try).
        let outer_e = add_exception_param(&mut m, h_outer);
        let v0 = emit(&mut m, h_outer, Op::Mov { src: p2 });
        emit_void(&mut m, h_outer, Op::Branch { dest: b_inner });

        // b_inner (protected by inner try): calls `p1`, then jumps on NORMAL
        // completion directly to its own `.catchall` handler `h_inner`!
        call_p1(&mut m, b_inner, p1);
        emit_void(&mut m, b_inner, Op::Branch { dest: h_inner });

        let inner_e = add_exception_param(&mut m, h_inner);
        link(&mut m, h_outer, b_inner);
        link(&mut m, b_inner, h_inner);
        populate_h_inner(
            &mut m,
            SharedNestedEnv {
                b_inner,
                h_inner,
                outer_e,
                inner_e,
                v0,
            },
        );

        add_try(&mut m, f, vec![b0], h_outer, outer_e);
        add_try(&mut m, f, vec![b_inner], h_inner, inner_e);
        (m, f, h_inner)
    };

    // 1. Positive A: `v1 = v0; throw outer_e;` (with `Phi` on `h_inner` fed from
    //    `b_inner` and exceptional edge, plus throwing `outer_e`).
    {
        let (m, f, h_inner) = build_shared_nested_fixture(&|m, env| {
            let _phi = emit(
                m,
                env.h_inner,
                Op::Phi {
                    entries: vec![
                        erek_ir::PhiInput::normal(env.b_inner, env.v0),
                        erek_ir::PhiInput::exceptional(env.b_inner, env.v0),
                    ],
                },
            );
            emit_void(m, env.h_inner, Op::Throw { value: env.outer_e });
        });
        let rf = recover_func(&m, f);
        let s = structure_func(&m, &rf);
        assert!(
            !has_unavailable_honest(&s.body),
            "pure abrupt idempotent shared handler `v1 = v0; throw outer_e;` must receive its shim: {:?}",
            s.body
        );
        // Verify the inner Try inside `h_outer`'s catch clause has `Throw` in its catch body.
        let mut all = Vec::new();
        flat(&s.body, &mut all);
        let try_nodes: Vec<_> = all
            .iter()
            .filter_map(|n| match n {
                SNode::Try { catches, .. } => Some(catches),
                _ => None,
            })
            .collect();
        assert_eq!(
            try_nodes.len(),
            2,
            "expected outer + inner Try: {:?}",
            s.body
        );
        let inner_catch_body = &try_nodes[1][0].body;
        let mut inner_flat = Vec::new();
        flat(inner_catch_body, &mut inner_flat);
        assert!(
            inner_flat.iter().any(|n| match n {
                SNode::Stmts(ls) => ls.iter().any(|l| matches!(l, Leaf::Raw(Stmt::Throw(_)))),
                _ => false,
            }),
            "inner catch shim for B{} must emit `throw outer_e;`: {inner_catch_body:?}",
            h_inner.index()
        );
    }

    // 2. Positive B: `v_tmp = outer_e; throw v_tmp;` (`written_phis` read by final `Throw`,
    //    while `PhiAssign` RHS reads untouched outer invariant `outer_e ∉ written_phis`).
    {
        let (m, f, h_inner) = build_shared_nested_fixture(&|m, env| {
            emit_void(m, env.h_inner, Op::Throw { value: env.outer_e });
        });
        let mut rf = recover_func(&m, f);
        let outer_name = match &rf.blocks[1].stmts[0] {
            Stmt::CatchBind { name } => name.clone(),
            other => panic!("expected outer CatchBind: {other:?}"),
        };
        if let Some(blk) = rf.blocks.iter_mut().find(|b| b.block == h_inner) {
            let bind = blk.stmts[0].clone();
            blk.stmts = vec![
                bind,
                Stmt::Throw(Expr::Ident("v_tmp".to_string())),
                Stmt::PhiAssign {
                    target: "v_tmp".to_string(),
                    value: Expr::Ident(outer_name),
                    to: h_inner,
                    exceptional: true,
                },
            ];
        }
        rf.blocks[0].stmts.insert(
            0,
            Stmt::PhiDecl {
                name: "v_tmp".to_string(),
                value_id: ValueId::new(900),
            },
        );
        let s = structure_func(&m, &rf);
        assert!(
            !has_unavailable_honest(&s.body),
            "idempotent `v_tmp = outer_e; throw v_tmp;` shared handler must receive its shim: {:?}",
            s.body
        );
    }

    // 3. Negative A: non-idempotent `x = x + 1` / reading `written_phis` in `PhiAssign` RHS
    //    (`y = x; x = outer_e; throw y;`) -> MUST fall back to `"body unavailable"`.
    {
        let (m, f, h_inner) = build_shared_nested_fixture(&|m, env| {
            emit_void(m, env.h_inner, Op::Throw { value: env.outer_e });
        });
        let mut rf = recover_func(&m, f);
        let outer_name = match &rf.blocks[1].stmts[0] {
            Stmt::CatchBind { name } => name.clone(),
            other => panic!("expected outer CatchBind: {other:?}"),
        };
        rf.blocks[0].stmts.insert(
            0,
            Stmt::PhiDecl {
                name: "x_phi".to_string(),
                value_id: ValueId::new(901),
            },
        );
        rf.blocks[0].stmts.insert(
            1,
            Stmt::PhiDecl {
                name: "y_phi".to_string(),
                value_id: ValueId::new(902),
            },
        );
        // Case 3a: pure copy chain reading `x_phi ∈ written_phis` in `PhiAssign` RHS.
        let mut rf_swap = rf.clone();
        if let Some(blk) = rf_swap.blocks.iter_mut().find(|b| b.block == h_inner) {
            let bind = blk.stmts[0].clone();
            blk.stmts = vec![
                bind,
                Stmt::Throw(Expr::Ident("y_phi".to_string())),
                Stmt::PhiAssign {
                    target: "y_phi".to_string(),
                    value: Expr::Ident("x_phi".to_string()),
                    to: h_inner,
                    exceptional: true,
                },
                Stmt::PhiAssign {
                    target: "x_phi".to_string(),
                    value: Expr::Ident(outer_name),
                    to: h_inner,
                    exceptional: true,
                },
            ];
        }
        let s_swap = structure_func(&m, &rf_swap);
        assert!(
            has_unavailable_honest(&s_swap.body),
            "reading `written_phis` in `PhiAssign` RHS breaks `H ; H ≡ H` and must emit body unavailable: {:?}",
            s_swap.body
        );

        // Case 3b: `x_phi = x_phi + 1; throw x_phi;` (`Expr::Binary` + self-mutation).
        let mut rf_inc = rf;
        if let Some(blk) = rf_inc.blocks.iter_mut().find(|b| b.block == h_inner) {
            let bind = blk.stmts[0].clone();
            blk.stmts = vec![
                bind,
                Stmt::Throw(Expr::Ident("x_phi".to_string())),
                Stmt::PhiAssign {
                    target: "x_phi".to_string(),
                    value: Expr::Binary {
                        op: erek_ir::op::BinOp::Add,
                        left: Box::new(Expr::Ident("x_phi".to_string())),
                        right: Box::new(Expr::Lit(Lit::Number(1.0_f64.to_bits()))),
                    },
                    to: h_inner,
                    exceptional: true,
                },
            ];
        }
        let s_inc = structure_func(&m, &rf_inc);
        assert!(
            has_unavailable_honest(&s_inc.body),
            "`x = x + 1` shared handler must emit body unavailable: {:?}",
            s_inc.body
        );
    }

    // 4. Negative B: shared handler reading its own `CatchBind` (`throw inner_e;`) ->
    //    MUST fall back to `"body unavailable"`.
    {
        let (m, f, _) = build_shared_nested_fixture(&|m, env| {
            emit_void(m, env.h_inner, Op::Throw { value: env.inner_e });
        });
        let s = structure(&m, f);
        assert!(
            has_unavailable_honest(&s.body),
            "shared handler reading its own CatchBind (`throw inner_e`) must emit body unavailable: {:?}",
            s.body
        );
    }

    // 5. Negative C: partially overlapping `TryRegion` protecting `[b_outside_set, h_inner]`
    //    (not wholly contained in `set`, yet intersecting `set`) -> MUST reject the shared
    //    shim so duplicating `h_inner` cannot drop that `TryRegion`'s handler on `h_inner`'s `Throw` (#147).
    {
        let (mut m, f, h_inner) = build_shared_nested_fixture(&|m, env| {
            emit_void(m, env.h_inner, Op::Throw { value: env.outer_e });
        });
        let b_outside = add_block(&mut m, f);
        emit_void(&mut m, b_outside, Op::Return { value: None });
        let h_partial = add_block(&mut m, f);
        let partial_e = add_exception_param(&mut m, h_partial);
        emit_void(&mut m, h_partial, Op::Return { value: None });
        add_try(&mut m, f, vec![b_outside, h_inner], h_partial, partial_e);

        let s = structure(&m, f);
        assert!(
            has_unavailable_honest(&s.body),
            "partially overlapping TryRegion intersecting shared handler `set` must reject shared shim (#147): {:?}",
            s.body
        );
    }

    // 6. Negative D: multi-block shared handler `[h_inner -> h_sink]` where a `TryRegion`
    //    protects `b_inner`, `h_outer`, and `h_inner` but NOT `h_sink` (partial overlap
    //    on `set`) -> MUST reject so `h_sink` never gains a spurious enclosing handler!
    {
        let mut m = mk_module();
        let f = add_func_named(&mut m, "sharedMultiBlockPartialTry");
        let b0 = entry_of(&m, f);
        let _this = add_param(&mut m, f);
        let p1 = add_param(&mut m, f);

        let h_outer = add_block(&mut m, f);
        let b_inner = add_block(&mut m, f);
        let h_inner = add_block(&mut m, f);
        let h_sink = add_block(&mut m, f);
        let h_top = add_block(&mut m, f);

        call_p1(&mut m, b0, p1);
        emit_void(&mut m, b0, Op::Return { value: None });

        let outer_e = add_exception_param(&mut m, h_outer);
        emit_void(&mut m, h_outer, Op::Branch { dest: b_inner });

        call_p1(&mut m, b_inner, p1);
        emit_void(&mut m, b_inner, Op::Branch { dest: h_inner });

        let inner_e = add_exception_param(&mut m, h_inner);
        emit_void(&mut m, h_inner, Op::Branch { dest: h_sink });
        emit_void(&mut m, h_sink, Op::Throw { value: outer_e });

        let top_e = add_exception_param(&mut m, h_top);
        emit_void(&mut m, h_top, Op::Return { value: None });

        link(&mut m, h_outer, b_inner);
        link(&mut m, b_inner, h_inner);
        link(&mut m, h_inner, h_sink);

        // `h_top` protects `b0, h_outer, b_inner, h_inner` yet omits `h_sink`!
        add_try(&mut m, f, vec![b0, h_outer, b_inner, h_inner], h_top, top_e);
        add_try(&mut m, f, vec![b0], h_outer, outer_e);
        add_try(&mut m, f, vec![b_inner], h_inner, inner_e);

        let s = structure(&m, f);
        assert!(
            has_unavailable_honest(&s.body),
            "TryRegion partially covering `[h_inner]` but omitting `[h_sink]` must reject shared shim (#147): {:?}",
            s.body
        );
    }
}
