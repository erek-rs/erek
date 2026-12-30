//! Callback-gap propagation: spawning IFDS analysis
//! into user callback bodies invoked by summarized higher-order builtins.
//!
//! ## The mechanism
//!
//! A summary with a [`crate::summary::CallbackGap`] spec declares "the
//! builtin invokes argument `param` with elements of the base". When
//! such a summary wins at a call site AND the callback value resolves
//! to user bodies, the analysis treats the summary call site as ALSO
//! calling the callback — a synthetic **gap edge** layered onto the
//! call graph:
//!
//! 1. **Scan (eager, counter-free)** — [`TaintProblem`](crate::problem::TaintProblem)
//!    construction walks every call site, peek-classifies it (no
//!    fallback-ladder counters fire — they classify only
//!    solver-processed sites), and for every winning callback summary
//!    resolves `args[param]` to function bodies via
//!    [`resolve_callback_funcs`]. The result is a static
//!    `call site → callback bodies` map: gap edges never appear during
//!    the solve, so the solver's monotone dedup is the whole
//!    termination argument (a recursive `arr.forEach(cb)` where `cb`
//!    itself calls `arr.forEach(cb)` converges — there are no new
//!    facts after the first cycle).
//! 2. **Call-graph augmentation** — [`GapCallGraph`] wraps the base
//!    graph and merges the gap callees into `callees_of_call_at` (and
//!    the gap callers into `callers_of`, so unbalanced-return edges
//!    also observe them). The IFDS solver then enters
//!    the callback body through its ordinary call-edge machinery —
//!    spawning the normal IFDS tabulation into user code, NOT a
//!    separate analysis.
//! 3. **Gap enter** ([`crate::problem::TaintProblem`]'s `call_flow`):
//!    at a gap edge the summary's `enter` rules map matching taint
//!    onto the callback's formals (N66 frame-slot binding): the
//!    receiver's whole-object taint (`Base`) and element taint
//!    (`Field([AnyIndex])`) land on formal 0 — the element. The normal
//!    arg→param binding does NOT run on a gap edge (the builtin passes
//!    `(element, index, array)`, not the summary call's operands).
//! 4. **Gap return** (`return_flow`): the callback's returned taint
//!    flows back onto the summary call's result per
//!    `return_to_result` (`Some([AnyIndex])` for map — the result
//!    array's elements; `None` for forEach — the result is undefined,
//!    so the callback return dies). Thrown values and function-global
//!    state bases cross the gap edge exactly like a normal return.
//!
//! ## Interaction with `exclusive`
//!
//! An exclusive summary kills the call edge into the CALLEE's body —
//! never the gap edge into the user callback, keeping exclusive summaries
//! sound across library-to-application callbacks. The exclusive
//! bypass-edge kill in `call_to_return_flow` is likewise unaffected.
//!
//! ## The honest fallback
//!
//! When the callback value does NOT resolve (a global load, an
//! unproven parameter, a call result), no gap edge exists: the
//! mini-gap `[AnyIndex]` tag on the callback value is the only channel
//! (it fires if user code later calls the value directly), and taint
//! never enters the callback body — an FN the wrapper counter
//! `gap_sites_unresolved` records (see
//! [`crate::driver::TaintReport`]): when no callable body can be resolved,
//! the gap flow stays inside the wrapper. A slot
//! provably filled with a non-callable CONSTANT (dual-form summaries —
//! `String.prototype.replace`'s string replacement) is neither
//! resolved nor unresolved: it is not a callback site at all
//! ([`definitely_not_callable`]).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use erek_analysis::callgraph::CallGraph;
pub use erek_analysis::dataflow::definitely_not_callable;
use erek_analysis::dataflow::ifds::CallGraphOracle;
use erek_ir::{ClassId, ConstView, FuncId, InstId, Modifiers, Module, Op, ValueDef, ValueId};

use crate::oracle::Oracle;

#[inline]
fn insert_valid_callback_body(module: &Module, func: FuncId, out: &mut BTreeSet<FuncId>) {
    if module
        .func(func)
        .is_some_and(|fd| !fd.is_external && !fd.blocks.is_empty())
    {
        out.insert(func);
    }
}

/// Resolve a callback VALUE to the function bodies it may invoke:
///
/// 1. **the local def-chain trace** — `Mov`/`Phi` pass through,
///    `DefineFunc` yields its body, `AllocClosure`/`DefineMethod`
///    unwrap to the function value, `LoadConst(MethodRef)` resolves
///    statically (the same walk the base call graph performs on the
///    CALLEE value, here applied to the callback ARGUMENT);
/// 2. **the rung-selected points-to** — `oracle.may_sites_at(value,
///    at)`, the MAY-direction query (the `refine_with_points_to`
///    consumer discipline: resolution is a may-answer, so the rung-1
///    engine's resolution-complete caller fan-out is accepted —
///    `each(a, cb) { a.forEach(cb) }` with `each` called on a closure
///    is the b3 case). Closure allocation sites map back to bodies
///    through their `DefineFunc` chain (the call graph's
///    `trace_alloc_site` discipline).
///
/// Only bodies that exist (non-external, non-empty) are returned —
/// sorted, deduplicated (determinism). An empty answer is the honest
/// fallback (module docs).
pub fn resolve_callback_funcs(
    module: &Module,
    oracle: &Oracle,
    value: ValueId,
    at: InstId,
) -> Vec<FuncId> {
    let mut funcs = BTreeSet::new();
    let mut visiting = HashSet::new();
    resolve_callback_funcs_into(module, oracle, value, at, &mut visiting, &mut funcs);
    funcs.into_iter().collect()
}

/// Accumulate resolved callback target [`FuncId`]s for `value` at `at` into
/// `out`, sharing `visiting` across repeated lookups in the same caller walk
/// so shared `Mov`/`Phi`/`CheckCast`/`ThrowUndefinedIfHole*` chains are
/// traversed at most once (`O(|Graph|)`, `0` recursion).
pub fn resolve_callback_funcs_into(
    module: &Module,
    oracle: &Oracle,
    value: ValueId,
    at: InstId,
    visiting: &mut HashSet<ValueId>,
    out: &mut BTreeSet<FuncId>,
) {
    trace_value(module, value, visiting, out);
    // The points-to arm: closure, method, and function allocation sites → bodies.
    // `trace_value` already performs the full local def-chain walk (`Rung0` and
    // incomplete-query fallback) with shared `visiting`, so only complete
    // refined engine answers (`Rung1` / `Rung2`) need points-to site expansion.
    let refined_sites = match oracle {
        Oracle::Rung0(_) => None,
        Oracle::Rung1(o, _) => {
            let ans = o.query(value, at);
            ans.complete_for_resolution().then_some(ans.sites)
        }
        Oracle::Rung2(o, _) => {
            let ans = o.query(value, at);
            ans.complete_for_resolution().then_some(ans.sites)
        }
    };
    if let Some(sites) = refined_sites {
        for site in sites.iter() {
            match module.inst(site).map(|i| &i.op) {
                Some(Op::DefineFunc { body, .. }) => {
                    insert_valid_callback_body(module, *body, out);
                }
                Some(Op::AllocClosure { func } | Op::DefineMethod { func, .. }) => {
                    trace_value(module, *func, visiting, out);
                }
                Some(Op::LoadConst(c)) => {
                    if let Some(ConstView::MethodRef { func: f, .. }) = module.consts.get(*c) {
                        insert_valid_callback_body(module, f, out);
                    }
                }
                Some(Op::NewObject { class }) => {
                    collect_static_lambda_methods(module, *class, out);
                }
                _ => {}
            }
        }
    }
}

/// Whether `name` is a static-dialect lambda closure entry method (`invoke`,
/// `invoke0`..`invoke9`+, or `$_invoke`).
#[inline]
pub(crate) fn is_static_lambda_invoke_name(name: &str) -> bool {
    name == "invoke"
        || name == "$_invoke"
        || name
            .strip_prefix("invoke")
            .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
}

/// Collect non-static, non-bodyless lambda `invoke` methods declared on `class_id`
/// (walking `super_class` iteratively with a cycle guard if `class_id` inherits its
/// invoke implementation).
pub(crate) fn collect_static_lambda_methods(
    module: &Module,
    class_id: ClassId,
    funcs: &mut BTreeSet<FuncId>,
) {
    let mut cur = Some(class_id);
    let mut visited: Vec<ClassId> = Vec::new();
    let mut seen_names: Vec<&str> = Vec::new();
    while let Some(cid) = cur {
        if visited.contains(&cid) {
            break;
        }
        visited.push(cid);
        let Some(cls) = module.class(cid) else {
            break;
        };
        for &mfid in &cls.methods {
            let Some(mfd) = module.func(mfid) else {
                continue;
            };
            if mfd.modifiers.contains(Modifiers::STATIC) || mfd.is_external || mfd.blocks.is_empty()
            {
                continue;
            }
            let Some(mname) = module.sym.resolve(mfd.name) else {
                continue;
            };
            if is_static_lambda_invoke_name(mname) && !seen_names.contains(&mname) {
                seen_names.push(mname);
                funcs.insert(mfid);
            }
        }
        cur = cls.super_class;
    }
}

/// The iterative def-chain worker (cycle-guarded, zero call-stack recursion).
fn trace_value(
    module: &Module,
    value: ValueId,
    visiting: &mut HashSet<ValueId>,
    funcs: &mut BTreeSet<FuncId>,
) {
    let mut stack = vec![value];
    while let Some(cur) = stack.pop() {
        if !visiting.insert(cur) {
            continue;
        }
        let Some(v) = module.value(cur) else {
            continue;
        };
        match v.def {
            ValueDef::Const(c) => {
                if let Some(ConstView::MethodRef { func: f, .. }) = module.consts.get(c) {
                    insert_valid_callback_body(module, f, funcs);
                }
            }
            ValueDef::Param(_) | ValueDef::ExceptionParam(_) => {}
            ValueDef::Inst(iid) => match module.inst(iid).map(|i| &i.op) {
                Some(
                    Op::Mov { src }
                    | Op::CheckCast { val: src, .. }
                    | Op::EtsNullCheck { val: src }
                    | Op::ThrowUndefinedIfHole { value: src, .. }
                    | Op::ThrowUndefinedIfHoleWithName { value: src, .. }
                    | Op::EtsAsyncOp {
                        kind:
                            erek_ir::op::EtsAsyncKind::Await
                            | erek_ir::op::EtsAsyncKind::Unpack
                            | erek_ir::op::EtsAsyncKind::Resolve,
                        arg: Some(src),
                    },
                ) => {
                    stack.push(*src);
                }
                Some(Op::Phi { entries }) => {
                    for entry in entries.iter().rev() {
                        stack.push(entry.value);
                    }
                }
                Some(Op::DefineFunc { body, .. }) => {
                    insert_valid_callback_body(module, *body, funcs);
                }
                Some(Op::AllocClosure { func } | Op::DefineMethod { func, .. }) => {
                    stack.push(*func);
                }
                Some(Op::LoadConst(c)) => {
                    if let Some(ConstView::MethodRef { func: f, .. }) = module.consts.get(*c) {
                        insert_valid_callback_body(module, f, funcs);
                    }
                }
                Some(Op::NewObject { class }) => {
                    collect_static_lambda_methods(module, *class, funcs);
                }
                _ => {}
            },
        }
    }
}

/// The solver-facing call-graph oracle with the gap edges merged in
/// (the solver consumes the graph only through
/// `CallGraphOracle`, so the gap layer is a pure wrapper — the base graph
/// is untouched and every other consumer (sink collection, path
/// reconstruction, classification) keeps it).
pub struct GapCallGraph<'m> {
    base: &'m CallGraph,
    /// Call sites with gap edges → the FULL callee list (base callees
    /// ++ gap callees, sorted, deduplicated).
    merged_callees: HashMap<InstId, Vec<FuncId>>,
    /// Callback bodies with gap callers → the FULL caller list (base
    /// callers ++ gap callers, sorted, deduplicated).
    merged_callers: HashMap<FuncId, Vec<InstId>>,
}

impl<'m> GapCallGraph<'m> {
    /// Wrap `base` with the gap edges (call site → callback bodies).
    pub fn new(base: &'m CallGraph, gap_edges: &BTreeMap<InstId, Vec<FuncId>>) -> Self {
        let mut merged_callees = HashMap::new();
        let mut gap_callers: BTreeMap<FuncId, Vec<InstId>> = BTreeMap::new();
        for (&call, funcs) in gap_edges {
            let mut all: Vec<FuncId> = base.callees_of_call_at(call).to_vec();
            for &f in funcs {
                if !all.contains(&f) {
                    all.push(f);
                }
                gap_callers.entry(f).or_default().push(call);
            }
            all.sort();
            merged_callees.insert(call, all);
        }
        let mut merged_callers = HashMap::new();
        for (func, sites) in gap_callers {
            let mut all: Vec<InstId> = base.callers_of(func).to_vec();
            for s in sites {
                if !all.contains(&s) {
                    all.push(s);
                }
            }
            all.sort();
            merged_callers.insert(func, all);
        }
        GapCallGraph {
            base,
            merged_callees,
            merged_callers,
        }
    }

    /// Merge additional static call-like edges (such as resolved `Op::RequireModule`
    /// entry functions; `#107`) into the solver-facing oracle without marking them
    /// as callback-gap sites.
    pub(crate) fn with_extra_edges(mut self, extra: &BTreeMap<InstId, Vec<FuncId>>) -> Self {
        if extra.is_empty() {
            return self;
        }
        let mut extra_callers: BTreeMap<FuncId, Vec<InstId>> = BTreeMap::new();
        for (&site, funcs) in extra {
            let mut all: Vec<FuncId> = match self.merged_callees.get(&site) {
                Some(existing) => existing.clone(),
                None => self.base.callees_of_call_at(site).to_vec(),
            };
            for &f in funcs {
                if !all.contains(&f) {
                    all.push(f);
                }
                extra_callers.entry(f).or_default().push(site);
            }
            all.sort();
            self.merged_callees.insert(site, all);
        }
        for (func, sites) in extra_callers {
            let mut all: Vec<InstId> = match self.merged_callers.get(&func) {
                Some(existing) => existing.clone(),
                None => self.base.callers_of(func).to_vec(),
            };
            for s in sites {
                if !all.contains(&s) {
                    all.push(s);
                }
            }
            all.sort();
            self.merged_callers.insert(func, all);
        }
        self
    }
}

impl CallGraphOracle for GapCallGraph<'_> {
    fn callees_of_call_at(&self, call: InstId) -> &[FuncId] {
        match self.merged_callees.get(&call) {
            Some(all) => all.as_slice(),
            None => self.base.callees_of_call_at(call),
        }
    }

    fn callers_of(&self, func: FuncId) -> &[InstId] {
        match self.merged_callers.get(&func) {
            Some(all) => all.as_slice(),
            None => self.base.callers_of(func),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use erek_analysis::dataflow::alias::Rung1AliasOracle;
    use erek_analysis::dataflow::heap::Rung0AliasOracle;
    use erek_ir::module::ClassData;
    use erek_ir::op::{EnvBase, PhiInput};
    use erek_ir::ty::Ty;
    use erek_ir::{
        Block, BlockId, CallKind, Edge, EdgeKind, FunctionData, FunctionKind, Inst, Value,
    };

    fn push_test_inst(m: &mut Module, bid: BlockId, op: Op, with_res: bool) -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let rv = (with_res || op.has_result()).then(|| {
            let v = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty: Ty::Any,
            });
            v
        });
        m.insts.push(Inst {
            op,
            result: rv,
            block: bid,
            loc: None,
        });
        m.blocks[bid.index()].insts.push(iid);
        (iid, rv.unwrap_or(ValueId::new(0)))
    }

    #[test]
    fn resolve_callback_funcs_reuses_visiting_across_256_deep_phi_and_multiple_alloc_closures() {
        const DEPTH: usize = 256;
        const N_CLOSURES: usize = 32;

        let mut m = Module::new();
        let cls_sym = m.sym.intern("Lgap_shared_phi;");
        let cid = ClassId::new(0);
        m.classes.push(ClassData::new(cls_sym, cls_sym));

        let mut expected_fids: Vec<FuncId> = Vec::with_capacity(DEPTH);
        for i in 0..DEPTH {
            let fname = m.sym.intern(&format!("cb_{i}"));
            let fid = FuncId::new(m.functions.len() as u32);
            let mut fd = FunctionData::new(cid, fname, FunctionKind::Arrow);
            fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
            let bid = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            fd.blocks.push(bid);
            m.functions.push(fd);
            m.classes[cid.index()].methods.push(fid);
            let _ = push_test_inst(&mut m, bid, Op::Return { value: None }, false);
            expected_fids.push(fid);
        }

        // `runner(this, cb)` receives `cb` as formal 0 so direct `trace_value` stops at
        // `ValueDef::Param` while `oracle.may_sites_at(p_cb, ret_iid)` yields all `AllocClosure` sites.
        let runner_sym = m.sym.intern("runner");
        let f_runner = FuncId::new(m.functions.len() as u32);
        let mut runner_fd = FunctionData::new(cid, runner_sym, FunctionKind::Function);
        runner_fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        let mut runner_params = Vec::new();
        for pi in 0..4u16 {
            let pv = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(pi),
                ty: Ty::Any,
            });
            runner_fd.params.push(pv);
            runner_params.push(pv);
        }
        let b_runner = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        runner_fd.blocks.push(b_runner);
        m.functions.push(runner_fd);
        m.classes[cid.index()].methods.push(f_runner);
        let p_cb = runner_params[3];
        let (runner_at, _) =
            push_test_inst(&mut m, b_runner, Op::Return { value: Some(p_cb) }, false);

        // Build a 256-deep linear chain of 2-input `Phi` blocks feeding 32 `AllocClosure` sites.
        let main_sym = m.sym.intern("builder");
        let f_main = FuncId::new(m.functions.len() as u32);
        let mut main_fd = FunctionData::new(cid, main_sym, FunctionKind::Function);
        main_fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        for pi in 0..4u16 {
            let pv = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(pi),
                ty: Ty::Any,
            });
            main_fd.params.push(pv);
        }
        let p_cond = main_fd.params[3];

        let b_init = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        main_fd.blocks.push(b_init);
        let (_, mut cur_fn_val) = push_test_inst(
            &mut m,
            b_init,
            Op::DefineFunc {
                body: expected_fids[0],
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let mut prev_block = b_init;

        for &cb_fid in &expected_fids[1..] {
            let b_alt = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            let b_join = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            main_fd.blocks.extend([b_alt, b_join]);

            m.blocks[b_alt.index()].preds.push(Edge {
                from: prev_block,
                kind: EdgeKind::Normal,
            });
            m.blocks[b_join.index()].preds.extend([
                Edge {
                    from: prev_block,
                    kind: EdgeKind::Normal,
                },
                Edge {
                    from: b_alt,
                    kind: EdgeKind::Normal,
                },
            ]);
            let _ = push_test_inst(
                &mut m,
                prev_block,
                Op::CondBranch {
                    cond: p_cond,
                    true_dest: b_alt,
                    false_dest: b_join,
                },
                false,
            );
            let (_, v_next_fn) = push_test_inst(
                &mut m,
                b_alt,
                Op::DefineFunc {
                    body: cb_fid,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
                true,
            );
            let _ = push_test_inst(&mut m, b_alt, Op::Branch { dest: b_join }, false);
            let (_, v_phi) = push_test_inst(
                &mut m,
                b_join,
                Op::Phi {
                    entries: vec![
                        PhiInput::normal(prev_block, cur_fn_val),
                        PhiInput::normal(b_alt, v_next_fn),
                    ],
                },
                true,
            );
            cur_fn_val = v_phi;
            prev_block = b_join;
        }

        let (_, v_runner_fn) = push_test_inst(
            &mut m,
            prev_block,
            Op::DefineFunc {
                body: f_runner,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
            true,
        );
        let mut closure_vals: Vec<ValueId> = Vec::with_capacity(N_CLOSURES);
        for _ in 0..N_CLOSURES {
            let (_, v_cl) = push_test_inst(
                &mut m,
                prev_block,
                Op::AllocClosure { func: cur_fn_val },
                true,
            );
            let _ = push_test_inst(
                &mut m,
                prev_block,
                Op::Call {
                    callee: v_runner_fn,
                    this: None,
                    args: vec![v_cl],
                    kind: CallKind::Direct,
                },
                false,
            );
            closure_vals.push(v_cl);
        }

        // Also merge all 32 `AllocClosure` values into a local `Phi` to test Rung-0
        // direct-walk + `may_sites_at` deduplication simultaneously.
        let mut local_merged = closure_vals[0];
        for &v_cl in &closure_vals[1..] {
            let b_m = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            main_fd.blocks.push(b_m);
            m.blocks[b_m.index()].preds.push(Edge {
                from: prev_block,
                kind: EdgeKind::Normal,
            });
            let _ = push_test_inst(&mut m, prev_block, Op::Branch { dest: b_m }, false);
            let (_, v_p) = push_test_inst(
                &mut m,
                b_m,
                Op::Phi {
                    entries: vec![
                        PhiInput::normal(prev_block, local_merged),
                        PhiInput::normal(prev_block, v_cl),
                    ],
                },
                true,
            );
            local_merged = v_p;
            prev_block = b_m;
        }
        let (main_at, _) = push_test_inst(
            &mut m,
            prev_block,
            Op::Return {
                value: Some(local_merged),
            },
            false,
        );
        m.functions.push(main_fd);
        m.classes[cid.index()].methods.push(f_main);

        let cg = CallGraph::build(&m);
        let oracle_r0 = Oracle::Rung0(Rung0AliasOracle::new(&m));
        let oracle_r1 = Oracle::rung1(Rung1AliasOracle::new(&m, &cg));

        assert_eq!(
            oracle_r1.may_sites_at(p_cb, runner_at).len(),
            N_CLOSURES,
            "expected all {N_CLOSURES} AllocClosure sites at `p_cb`"
        );
        let resolved_r1 = resolve_callback_funcs(&m, &oracle_r1, p_cb, runner_at);
        assert_eq!(resolved_r1, expected_fids);

        let resolved_r0 = resolve_callback_funcs(&m, &oracle_r0, local_merged, main_at);
        assert_eq!(resolved_r0, expected_fids);
    }

    #[test]
    fn resolve_callback_funcs_into_shares_visiting_across_256_check_casts_over_256_mov_chain() {
        const N: usize = 256;

        let mut m = Module::new();
        let cls_sym = m.sym.intern("Lgap_check_cast_mov_chain;");
        let cid = ClassId::new(0);
        m.classes.push(ClassData::new(cls_sym, cls_sym));

        // Valid target callback body.
        let cb_sym = m.sym.intern("target_cb");
        let f_cb = FuncId::new(m.functions.len() as u32);
        let mut cb_fd = FunctionData::new(cid, cb_sym, FunctionKind::Arrow);
        cb_fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        let b_cb = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        cb_fd.blocks.push(b_cb);
        m.functions.push(cb_fd);
        m.classes[cid.index()].methods.push(f_cb);
        let _ = push_test_inst(&mut m, b_cb, Op::Return { value: None }, false);

        // External bodyless function (must be filtered out before insertion into `out`).
        let ext_sym = m.sym.intern("external_cb");
        let f_ext = FuncId::new(m.functions.len() as u32);
        let mut ext_fd = FunctionData::new(cid, ext_sym, FunctionKind::Arrow);
        ext_fd.is_external = true;
        m.functions.push(ext_fd);
        m.classes[cid.index()].methods.push(f_ext);

        let host_sym = m.sym.intern("host");
        let f_host = FuncId::new(m.functions.len() as u32);
        let mut host_fd = FunctionData::new(cid, host_sym, FunctionKind::Function);
        host_fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        for pi in 0..4u16 {
            let pv = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(pi),
                ty: Ty::Any,
            });
            host_fd.params.push(pv);
        }
        let b_entry = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let b_ext = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let b_join = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        host_fd.blocks.extend([b_entry, b_ext, b_join]);
        m.blocks[b_ext.index()].preds.push(Edge {
            from: b_entry,
            kind: EdgeKind::Normal,
        });
        m.blocks[b_join.index()].preds.extend([
            Edge {
                from: b_entry,
                kind: EdgeKind::Normal,
            },
            Edge {
                from: b_ext,
                kind: EdgeKind::Normal,
            },
        ]);

        let p_cond = host_fd.params[3];
        let (_, v_def_valid) = push_test_inst(
            &mut m,
            b_entry,
            Op::DefineFunc {
                body: f_cb,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let _ = push_test_inst(
            &mut m,
            b_entry,
            Op::CondBranch {
                cond: p_cond,
                true_dest: b_ext,
                false_dest: b_join,
            },
            false,
        );
        let (_, v_def_ext) = push_test_inst(
            &mut m,
            b_ext,
            Op::DefineFunc {
                body: f_ext,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let _ = push_test_inst(&mut m, b_ext, Op::Branch { dest: b_join }, false);
        let (_, mut cur_mov) = push_test_inst(
            &mut m,
            b_join,
            Op::Phi {
                entries: vec![
                    PhiInput::normal(b_entry, v_def_valid),
                    PhiInput::normal(b_ext, v_def_ext),
                ],
            },
            true,
        );

        // Shared 256-deep `Op::Mov` chain (`cur_mov` advances 256 steps).
        for _ in 0..N {
            let (_, v_next) = push_test_inst(&mut m, b_join, Op::Mov { src: cur_mov }, true);
            cur_mov = v_next;
        }

        // `N = 256` distinct `Op::CheckCast` nodes all reading the tail of the 256-deep `Mov` chain.
        let mut cast_vals: Vec<(InstId, ValueId)> = Vec::with_capacity(N);
        for _ in 0..N {
            let (cast_iid, v_cast) = push_test_inst(
                &mut m,
                b_join,
                Op::CheckCast {
                    val: cur_mov,
                    target: cid,
                    non_null: false,
                },
                true,
            );
            cast_vals.push((cast_iid, v_cast));
        }
        let _ = push_test_inst(&mut m, b_join, Op::Return { value: None }, false);
        m.functions.push(host_fd);
        m.classes[cid.index()].methods.push(f_host);

        let cg = CallGraph::build(&m);
        let oracle_r0 = Oracle::Rung0(Rung0AliasOracle::new(&m));
        let oracle_r1 = Oracle::rung1(Rung1AliasOracle::new(&m, &cg));

        for oracle in [&oracle_r0, &oracle_r1] {
            let mut visiting = HashSet::new();
            let mut out = BTreeSet::new();
            for &(at_iid, v_cast) in &cast_vals {
                resolve_callback_funcs_into(&m, oracle, v_cast, at_iid, &mut visiting, &mut out);
            }
            assert_eq!(out.iter().copied().collect::<Vec<_>>(), vec![f_cb]);
            // `v_def_valid`, `v_def_ext`, 1 `Phi`, `N` `Mov`s, and `N` `CheckCast`s = `2 * N + 3` nodes.
            assert_eq!(visiting.len(), 2 * N + 3);
        }
    }
}
