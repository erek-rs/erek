//! Conservative intra-module function inlining over [`erek_ir::Module`] (`D2`,
//! `D6`, `N44`, `N82`, `R3-H10`, `#93`, `#100`, `#103`, `#107`, `#148`).
//! **Opt-in only**: nothing in this module runs inside
//! [`crate::optimize_func`] or [`crate::optimize_module`], preserving source
//! function boundaries for decompilation (`erek-decompile`) and corpus gates.
//! Callers opt in explicitly via [`inline_module`].
//!
//! ## Structural & Semantic Soundness (`N44`, `N82`, `#93`, `#100`)
//!
//! - **Pre-validation before caller CFG mutation (`N82`, [`SkipReason`])**:
//!   call sites are validated completely before mutating caller arenas —
//!   rejecting block-terminal calls ([`SkipReason::BlockTerminalCall`]),
//!   unsupported call kinds, self-recursion, bodyless/external callees,
//!   non-[`erek_ir::Dialect::DynamicEcma`] functions,
//!   [`erek_ir::Modifiers::CONCURRENT`] / [`erek_ir::Modifiers::SENDABLE`]
//!   callees into plain callers ([`SkipReason::CalleeKind`]), callees with
//!   [`erek_ir::TryRegion`]s or entry predecessors, cross-class /
//!   cross-[`erek_ir::ModuleRecord`] module operations
//!   ([`SkipReason::CalleeForeignValue`]), `super` calls/accesses
//!   ([`SkipReason::CalleeUsesSuper`]), `arguments`, lexical-environment,
//!   private-name, and suspension operations, and call blocks that also serve
//!   as their own `TryRegion` catch handler
//!   ([`SkipReason::CallBlockIsHandler`]).
//! - **Disjoint arena ownership**: cloned blocks, instructions (including
//!   multi-way [`erek_ir::Op::Switch`] terminators), result values, and
//!   constant materializations ([`erek_ir::Op::LoadConst`]) receive fresh
//!   caller-owned IDs — [`erek_ir::ValueDef::Const`] `frame_init_consts`
//!   [`erek_ir::ValueId`]s are never shared across functions
//!   ([`erek_ir::VerifyErrorKind::DuplicateValueDef`]).
//! - **Canonical [`erek_ir::FrameAbi`] / [`erek_ir::FrameSlots`] parameter
//!   binding (`D6`, `#107`)**: leading implicit frame slots
//!   `[func][new.target][this]` plus left-aligned `undefined`-padded formals
//!   derive directly from [`erek_ir::FunctionData::frame_abi`] (zero
//!   container-annotation string inspection), rewriting callee
//!   [`erek_ir::Op::LoadFunction`] and [`erek_ir::Op::LoadNewTarget`] in place.
//! - **Pre-call handler-phi snapshots & `TryRegion` protection (`N44`,
//!   `R3-H10`, `#100`)**: snapshots pre-call incoming [`erek_ir::Op::Phi`]
//!   values on `Edge { from: call_block, kind: EdgeKind::Exceptional }` across
//!   every enclosing caller catch handler *prior* to return-value substitution
//!   (substituting `undefined` on pre-call / cloned-callee exception edges when
//!   a handler phi previously referenced the call result or a post-call value
//!   moved to the continuation block), then extends enclosing caller
//!   [`erek_ir::TryRegion::protected`] lists to cover cloned callee blocks and
//!   the continuation block while wiring [`erek_ir::EdgeKind::Exceptional`]
//!   edges strictly from blocks that satisfy [`erek_ir::block_may_throw`].
//! - **Complete transitive closure / lexical-environment scan**: nested
//!   functions referenced via `Op::for_each_func_id`,
//!   [`erek_ir::Op::AllocClosure`], [`erek_ir::Op::DefineMethod`], and
//!   transitive [`erek_ir::ConstPool`] literal shapes (`ArrayLiteral` /
//!   `TypedArrayLiteral` / `ObjectLiteral` → `Const::MethodRef`) are inspected
//!   iteratively on explicit heap workstacks with cycle guards so no captured
//!   lexical-environment read or write is missed.
//! - **Inline-cache (`ic8` / `u16`) & instruction budgets**: callers stay
//!   within valid 8-bit (`<= 254`, reserving `0xFF = IC_SLOT_INVALID` with a
//!   2-slot straddle margin) and 16-bit (`<= 0xFFFE`) inline-cache capacities
//!   as well as [`InlinePolicy`] instruction caps.
//! - **Linear call-site pre-indexing & batched substitution**: candidate sites
//!   and caller IC counts are collected in a single pre-pass per caller, callee
//!   summaries and `ConstPool` `MethodRef` DAGs
//!   ([`erek_ir::consts::ConstMethodIndex`]) are memoized across the module
//!   (evicting modified callers on splice, `#103`, `#148`), and call-result
//!   replacements + [`erek_ir::DebugData`] pruning apply in one linear pass per
//!   modified caller.

use std::collections::BTreeMap;

use erek_ir::collections::{
    DetHashMap, DetHashSet, det_hash_map_with_capacity, det_hash_set_with_capacity,
};
use erek_ir::consts::ConstMethodIndex;
use erek_ir::{
    BlockId, CallKind, Const, ConstId, ConstView, Dialect, Edge, EdgeKind, FrameSlots, FuncId,
    FunctionKind, Inst, InstId, Modifiers, Module, ModuleRecordId, Op, PhiInput, PropKey, Ty, UnOp,
    ValueDef, ValueId, normal_succs,
};

use crate::const_eval::{
    block_phis, is_loadable_scalar_const, prune_func_debug_data, replace_uses_map_in_func,
    resolve_subst,
};

/// Maximum 8-bit IC slots (`0..0xFF` excluding `0xFF = IC_SLOT_INVALID`, leaving
/// 1 slot margin so trailing 2-slot `ic8` ops never straddle `0xFE..0xFF`).
const MAX_CALLER_IC8_SLOTS: usize = 254;

/// Maximum total 16-bit IC slots (`0..=0xFFFF` with 2-slot straddle margin).
const MAX_CALLER_TOTAL_IC_SLOTS: usize = 0xFFFE;

/// Inlining policy knobs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InlinePolicy {
    /// Maximum instruction count of an inlinable callee (default 64).
    pub max_callee_insts: usize,
    /// Maximum total instructions inlined into any one caller (default 512).
    pub max_inlined_insts_per_caller: usize,
}

impl Default for InlinePolicy {
    fn default() -> Self {
        Self {
            max_callee_insts: 64,
            max_inlined_insts_per_caller: 512,
        }
    }
}

/// Why a call site was not inlined (stable skip-histogram vocabulary).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SkipReason {
    /// `New`/`Apply`/`Super*`/`NewSpread`/`ClassInit` call kinds.
    UnsupportedCallKind,
    /// Callee value is not `AllocClosure(DefineFunc(body))`.
    UnresolvedCallee,
    /// The callee IS the caller (direct recursion).
    SelfRecursive,
    /// The callee has no body (external/native declaration).
    CalleeNoBody,
    /// The callee is not a plain `FunctionKind::Function` in `DynamicEcma`.
    CalleeKind,
    /// The callee exceeds `InlinePolicy::max_callee_insts`.
    CalleeTooLarge,
    /// The caller's instruction or inline-cache (`ic8`/`u16`) budget is exhausted.
    CallerBudgetExhausted,
    /// The callee has try regions.
    CalleeHasTryRegions,
    /// The callee's entry block has predecessors.
    CalleeEntryHasPreds,
    /// The callee uses a foreign/unmappable value or cross-class module slot.
    CalleeForeignValue,
    /// The callee reads/writes/pushes/pops lexical environments.
    CalleeUsesLexEnv,
    /// The callee uses private-name ops.
    CalleeUsesPrivateNames,
    /// The callee uses `arguments` (`GetUnmappedArgs`/`CopyRestArgs`).
    CalleeUsesArguments,
    /// The callee uses `super` ops.
    CalleeUsesSuper,
    /// The callee suspends (`Await` / generator / async / concurrent ops).
    CalleeSuspends,
    /// A nested function/method/class closure in the callee transitively
    /// observes or mutates the lexical environment it captures.
    CalleeDefinesClosure,
    /// `CallKind::Direct` with `this: None` (malformed input).
    DirectWithoutThis,
    /// The callee's call-type slot roles cannot be determined.
    CallTypeUnknown,
    /// A region protecting the call block also uses it as a catch handler.
    CallBlockIsHandler,
    /// The call is the last instruction of its block (`N82`).
    BlockTerminalCall,
}

impl SkipReason {
    /// Stable histogram label.
    pub fn label(self) -> &'static str {
        match self {
            SkipReason::UnsupportedCallKind => "unsupported-call-kind",
            SkipReason::UnresolvedCallee => "unresolved-callee",
            SkipReason::SelfRecursive => "self-recursive",
            SkipReason::CalleeNoBody => "callee-no-body",
            SkipReason::CalleeKind => "callee-kind",
            SkipReason::CalleeTooLarge => "callee-too-large",
            SkipReason::CallerBudgetExhausted => "caller-budget-exhausted",
            SkipReason::CalleeHasTryRegions => "callee-has-try-regions",
            SkipReason::CalleeEntryHasPreds => "callee-entry-has-preds",
            SkipReason::CalleeForeignValue => "callee-foreign-value",
            SkipReason::CalleeUsesLexEnv => "callee-uses-lexenv",
            SkipReason::CalleeUsesPrivateNames => "callee-uses-private-names",
            SkipReason::CalleeUsesArguments => "callee-uses-arguments",
            SkipReason::CalleeUsesSuper => "callee-uses-super",
            SkipReason::CalleeSuspends => "callee-suspends",
            SkipReason::CalleeDefinesClosure => "callee-defines-closure",
            SkipReason::DirectWithoutThis => "direct-without-this",
            SkipReason::CallTypeUnknown => "call-type-unknown",
            SkipReason::CallBlockIsHandler => "call-block-is-handler",
            SkipReason::BlockTerminalCall => "block-terminal-call",
        }
    }
}

/// Outcome of an [`inline_module`] run.
#[derive(Clone, Debug, Default)]
pub struct InlineReport {
    /// Call sites successfully inlined.
    pub sites_inlined: usize,
    /// Total callee instructions cloned into callers.
    pub insts_inlined: usize,
    /// Skip reason → number of call sites skipped for that reason.
    pub skips: BTreeMap<SkipReason, usize>,
}

impl InlineReport {
    fn record_skip(&mut self, reason: SkipReason) {
        *self.skips.entry(reason).or_insert(0) += 1;
    }

    /// Fold another report into this one (corpus aggregation).
    pub fn merge(&mut self, other: &InlineReport) {
        self.sites_inlined += other.sites_inlined;
        self.insts_inlined += other.insts_inlined;
        for (&reason, &count) in &other.skips {
            *self.skips.entry(reason).or_insert(0) += count;
        }
    }
}

/// Role of one callee `params` slot (`[func][new.target][this][formals...]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotRole {
    Func,
    NewTarget,
    This,
    Formal(usize),
}

/// Cached structural and IC-slot summary of one candidate callee (`FuncId`).
#[derive(Clone)]
struct CalleeSummary {
    class_id: erek_ir::ClassId,
    module_record: Option<ModuleRecordId>,
    has_es_module: bool,
    inst_count: usize,
    ic8_slots: usize,
    ic_total_slots: usize,
    has_module_ops: bool,
    base_skip: Option<SkipReason>,
    roles: Vec<SlotRole>,
}

/// Module-wide caches shared across one [`inline_module`] run.
struct InlineCtx {
    undef_cid: Option<ConstId>,
    const_method_index: Option<ConstMethodIndex>,
    env_reads_cache: DetHashMap<FuncId, bool>,
    callee_cache: DetHashMap<FuncId, CalleeSummary>,
}

impl InlineCtx {
    fn ensure_undef_cid(&mut self, module: &mut Module) -> ConstId {
        *self
            .undef_cid
            .get_or_insert_with(|| module.consts.intern(Const::Undefined))
    }
}

/// Run the opt-in inliner over a whole module.
pub fn inline_module(module: &mut Module, policy: &InlinePolicy) -> InlineReport {
    let mut report = InlineReport::default();
    let mut ctx = InlineCtx {
        undef_cid: None,
        const_method_index: None,
        env_reads_cache: DetHashMap::default(),
        callee_cache: DetHashMap::default(),
    };
    for fi in 0..module.functions.len() {
        inline_func(
            module,
            FuncId::new(fi as u32),
            policy,
            &mut ctx,
            &mut report,
        );
    }
    report
}

/// Estimate `(ic8_slots, total_ic_slots)` consumed by `op` when lowered to
/// ArkCompiler bytecode (`erek-abc-ir/src/lower/isel.rs`, `N71`).
fn op_ic_slots(op: &Op) -> (usize, usize) {
    match op {
        Op::BinaryOp { .. } => (1, 1),
        Op::Compare {
            op: erek_ir::CmpOp::InstanceOf,
            ..
        } => (2, 2),
        Op::Compare { .. } => (1, 1),
        Op::UnaryOp { op: uop, .. } => match uop {
            UnOp::TypeOf => (2, 2),
            UnOp::Minus
            | UnOp::BitNot
            | UnOp::Inc
            | UnOp::Dec
            | UnOp::ToNumber
            | UnOp::ToNumeric => (1, 1),
            UnOp::LogicalNot
            | UnOp::IsTrue
            | UnOp::IsFalse
            | UnOp::JumpEqz
            | UnOp::JumpNez
            | UnOp::ToPropertyKey
            | UnOp::Void => (0, 0),
        },
        Op::AllocRegExp { .. } => (2, 2),
        Op::AllocObject { .. }
        | Op::AllocArray { .. }
        | Op::GetTemplateObject { .. }
        | Op::GetIterator { .. }
        | Op::GetAsyncIterator { .. }
        | Op::IteratorReturn { .. }
        | Op::IteratorThrow { .. }
        | Op::DefineFunc { .. }
        | Op::DefineMethod { .. }
        | Op::DefineClass(_)
        | Op::DefineSendableClass(_) => (1, 1),
        Op::TestProp {
            key: PropKey::Index(_) | PropKey::Dynamic(_),
            ..
        } => (1, 1),
        Op::Call { args, .. } => {
            if args.len() > u8::MAX as usize {
                (0, 0)
            } else {
                (2, 2)
            }
        }
        Op::Switch(sw) => (sw.cases.len(), sw.cases.len()),
        Op::LoadProp { .. }
        | Op::LoadPropIdx { .. }
        | Op::LoadPropDyn { .. }
        | Op::StoreProp { .. }
        | Op::StorePropIdx { .. }
        | Op::StorePropDyn { .. }
        | Op::StoreOwnPropName { .. }
        | Op::StoreOwnPropDyn { .. }
        | Op::StoreOwnPropIdx { .. }
        | Op::SetObjectWithProto { .. }
        | Op::LoadSuper { .. }
        | Op::StoreSuper { .. }
        | Op::TryGetGlobal { .. }
        | Op::StoreGlobal { .. }
        | Op::StoreGlobalRecord { .. }
        | Op::TryStoreGlobal { .. }
        | Op::LoadPrivate { .. }
        | Op::StorePrivate { .. }
        | Op::DefinePrivate { .. }
        | Op::TestPrivate { .. } => (0, 2),
        _ => (0, 0),
    }
}

/// Inline the eligible call sites of one caller in linear time (`#93`).
fn inline_func(
    module: &mut Module,
    caller: FuncId,
    policy: &InlinePolicy,
    ctx: &mut InlineCtx,
    report: &mut InlineReport,
) {
    let Some(caller_func) = module.func(caller) else {
        return;
    };
    if caller_func.blocks.is_empty() {
        return;
    }
    let caller_dialect = module.func_dialect(caller_func);
    let caller_class = caller_func.class_id;
    let caller_module_record = module.class(caller_class).and_then(|c| c.module_record);
    let caller_has_es_module = module.class_es_module(caller_class).is_some();

    // Single linear pre-pass over `caller`: collect candidate call `InstId`s
    // and compute initial `(ic8, ic_total)` slot counts.
    let mut sites: Vec<InstId> = Vec::new();
    let mut caller_ic8 = 0usize;
    let mut caller_ic_total = 0usize;
    for &bb in &caller_func.blocks {
        let Some(block) = module.block(bb) else {
            continue;
        };
        for &iid in &block.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            let (ic8, ict) = op_ic_slots(&inst.op);
            caller_ic8 = caller_ic8.saturating_add(ic8);
            caller_ic_total = caller_ic_total.saturating_add(ict);
            match &inst.op {
                Op::Call { .. } => sites.push(iid),
                Op::CallStatic { callee, .. } => {
                    let reason = if *callee == caller {
                        SkipReason::SelfRecursive
                    } else if module
                        .func(*callee)
                        .is_none_or(|f| f.blocks.is_empty() || f.is_external)
                    {
                        SkipReason::CalleeNoBody
                    } else {
                        SkipReason::CalleeKind
                    };
                    report.record_skip(reason);
                }
                _ => {}
            }
        }
    }
    if sites.is_empty() {
        return;
    }

    let mut budget = policy.max_inlined_insts_per_caller;
    let mut call_result_subst: DetHashMap<ValueId, ValueId> = DetHashMap::default();
    let mut inlined_any = false;

    for iid in sites {
        let Some(inst) = module.inst(iid) else {
            continue;
        };
        let Op::Call {
            callee: raw_callee_val,
            this: raw_this,
            ref args,
            kind,
        } = inst.op
        else {
            continue;
        };
        let (site_ic8, site_ic_total) = op_ic_slots(&inst.op);
        let call_block = inst.block;
        let callee_val = resolve_subst(&call_result_subst, raw_callee_val);
        let this = raw_this.map(|t| resolve_subst(&call_result_subst, t));
        let resolved_args: Vec<ValueId> = args
            .iter()
            .map(|&a| resolve_subst(&call_result_subst, a))
            .collect();

        let check = check_site_eligibility(
            module,
            policy,
            ctx,
            caller,
            caller_dialect,
            caller_class,
            caller_module_record,
            caller_has_es_module,
            call_block,
            iid,
            callee_val,
            this,
            kind,
        );

        let skip_reason = match check {
            Ok((callee, summary)) => {
                let next_ic8 = caller_ic8
                    .saturating_sub(site_ic8)
                    .saturating_add(summary.ic8_slots);
                let next_ic_total = caller_ic_total
                    .saturating_sub(site_ic_total)
                    .saturating_add(summary.ic_total_slots);
                let ic_overflow = (summary.ic8_slots > site_ic8 && next_ic8 > MAX_CALLER_IC8_SLOTS)
                    || (summary.ic_total_slots > site_ic_total
                        && next_ic_total > MAX_CALLER_TOTAL_IC_SLOTS);

                if summary.inst_count > budget || ic_overflow {
                    Some(SkipReason::CallerBudgetExhausted)
                } else {
                    let undef_cid = ctx.ensure_undef_cid(module);
                    match inline_site(
                        module,
                        undef_cid,
                        caller,
                        iid,
                        call_block,
                        callee,
                        &summary.roles,
                        callee_val,
                        &this,
                        &resolved_args,
                        kind,
                        &mut call_result_subst,
                    ) {
                        Ok(()) => {
                            report.sites_inlined += 1;
                            report.insts_inlined += summary.inst_count;
                            budget -= summary.inst_count;
                            caller_ic8 = next_ic8;
                            caller_ic_total = next_ic_total;
                            inlined_any = true;
                            None
                        }
                        Err(reason) => Some(reason),
                    }
                }
            }
            Err(reason) => Some(reason),
        };
        if let Some(reason) = skip_reason {
            report.record_skip(reason);
        }
    }

    if inlined_any {
        if !call_result_subst.is_empty() {
            replace_uses_map_in_func(module, caller, &call_result_subst);
        }
        sync_caller_throwing_exc_preds(module, caller);
        let _ = prune_func_debug_data(module, caller);
        ctx.callee_cache.remove(&caller);
        ctx.env_reads_cache.remove(&caller);
    }
}

/// Defense-in-depth synchronization: ensure every throwing protected block in
/// `caller` lists its `EdgeKind::Exceptional` edge on covering handlers (adding
/// any missing edge when the handler carries no `Op::Phi`s; `#100`).
fn sync_caller_throwing_exc_preds(module: &mut Module, caller: FuncId) {
    let Some(blocks) = module.func(caller).map(|f| f.blocks.clone()) else {
        return;
    };
    let Some(exc_map) = erek_ir::ExceptionHandlerMap::build(module, caller) else {
        return;
    };
    for (bi, &bb) in blocks.iter().enumerate() {
        for &handler in exc_map.throwing_handlers_of_index(bi) {
            let edge = Edge {
                from: bb,
                kind: EdgeKind::Exceptional,
            };
            let missing = module
                .block(handler)
                .is_some_and(|hb| !hb.preds.contains(&edge));
            if missing
                && block_phis(module, handler).is_empty()
                && let Some(hb) = module.block_mut(handler)
            {
                hb.preds.push(edge);
            }
        }
    }
}

/// Resolve `callee_val` across [`Op::Mov`] chains (`O(hops)`, zero hop cap,
/// Floyd cycle-safe via [`erek_ir::peel_movs`]) to
/// `AllocClosure { func: DefineFunc { body } }`.
fn resolve_callee(module: &Module, callee_val: ValueId) -> Option<FuncId> {
    let current = erek_ir::peel_movs(module, callee_val);
    let ValueDef::Inst(def) = module.value(current)?.def else {
        return None;
    };
    let Op::AllocClosure { func } = &module.inst(def)?.op else {
        return None;
    };
    let ValueDef::Inst(define_inst) = module.value(*func)?.def else {
        return None;
    };
    let Op::DefineFunc { body, .. } = &module.inst(define_inst)?.op else {
        return None;
    };
    Some(*body)
}

/// Resolve a closure/template operand of `Op::AllocClosure` or `Op::DefineMethod`
/// across [`Op::Mov`] and [`Op::AllocClosure`] chains (`O(hops)`, zero hop cap,
/// Floyd cycle-safe) to a target [`FuncId`] if statically determinable.
fn resolve_closure_operand_func(module: &Module, start: ValueId) -> Option<FuncId> {
    erek_ir::query::peel_closure_func_with_policy(
        module,
        start,
        erek_ir::query::CarrierPolicy::ALLOC_CLOSURE,
    )
}

/// Append every [`Const::MethodRef`] [`FuncId`] reachable from `root_cid`
/// (`ArrayLiteral`, `TypedArrayLiteral`, `ObjectLiteral`)
/// into `out_funcs`, memoizing composite `ConstPool` literal DAGs across the
/// module via [`ConstMethodIndex`] (`#103`, `#148`).
///
/// Out-of-bounds, scalar, and direct [`Const::MethodRef`] constants return in
/// `O(1)` without building [`ConstMethodIndex`]. Composite literal DAGs lazily
/// build [`ConstMethodIndex`] (and refresh it when `module.consts.len()` grows)
/// with output-sensitive complexity: `O(V + E)` (`V = |ConstPool|`, `E` =
/// composite child-reference edges) on scalars and single-contributor /
/// `Arc`-shared diamond literal DAGs, plus `O(Σ |set| log F)` set merges (and
/// slice-equality checks when `!Arc::ptr_eq`) across multi-contributor unions
/// in `O(V + total_materialized_refs)` storage (with iterative Tarjan SCC cycle
/// safety for forward or cyclic `ConstPool` edges).
fn collect_method_refs_from_const(
    module: &Module,
    root_cid: ConstId,
    ctx: &mut InlineCtx,
    local_seen_consts: &mut DetHashSet<ConstId>,
    out_funcs: &mut Vec<FuncId>,
) {
    let Some(root_konst) = module.consts.get(root_cid) else {
        return;
    };
    match root_konst {
        ConstView::MethodRef { func, .. } => {
            if local_seen_consts.insert(root_cid) {
                out_funcs.push(func);
            }
            return;
        }
        k if !k.is_composite() => return,
        _ => {}
    }
    if !local_seen_consts.insert(root_cid) {
        return;
    }
    let index = match &mut ctx.const_method_index {
        Some(idx) if idx.pool_len() == module.consts.len() => idx,
        slot => slot.insert(ConstMethodIndex::build(&module.consts)),
    };
    out_funcs.extend_from_slice(index.get(root_cid));
}

/// Collect all nested [`FuncId`]s referenced directly or via `ConstPool`
/// literal shapes by `op`. Returns `false` if `op` allocates/defines a closure
/// over an unresolved dynamic operand whose body cannot be inspected.
fn collect_nested_funcs_from_op(
    module: &Module,
    op: &Op,
    ctx: &mut InlineCtx,
    local_seen_consts: &mut DetHashSet<ConstId>,
    out_funcs: &mut Vec<FuncId>,
) -> bool {
    op.for_each_func_id(|fid| out_funcs.push(fid));
    op.for_each_const_id(|cid| {
        collect_method_refs_from_const(module, cid, ctx, local_seen_consts, out_funcs);
    });
    op.for_each_operand(|v| {
        if let Some(ValueDef::Const(cid)) = module.value(v).map(|val| val.def) {
            collect_method_refs_from_const(module, cid, ctx, local_seen_consts, out_funcs);
        }
    });
    match op {
        Op::AllocClosure { func } | Op::DefineMethod { func, .. } => {
            if let Some(fid) = resolve_closure_operand_func(module, *func) {
                out_funcs.push(fid);
                true
            } else {
                false
            }
        }
        _ => true,
    }
}

/// Assign roles to `callee`'s parameters from canonical [`FrameSlots`].
fn slot_roles(slots: FrameSlots, param_count: usize) -> Option<Vec<SlotRole>> {
    let implicit = slots.implicit_count();
    if param_count < implicit {
        return None;
    }
    let mut roles = Vec::with_capacity(param_count);
    if slots.func {
        roles.push(SlotRole::Func);
    }
    if slots.new_target {
        roles.push(SlotRole::NewTarget);
    }
    if slots.this {
        roles.push(SlotRole::This);
    }
    for i in 0..(param_count - implicit) {
        roles.push(SlotRole::Formal(i));
    }
    Some(roles)
}

/// Resolve `callee`'s [`FrameSlots`] for inlining (`D6`, `#107`): explicit
/// [`erek_ir::FrameAbi::explicit`] wins; unannotated `STATIC` callees in
/// `DynamicEcma` take `func.frame_abi.slots` (`0xF` default, `has_extra_argc`
/// verified unobservable because `arguments` ops are barred); unannotated
/// non-static callees return `None` (`SkipReason::CallTypeUnknown`).
fn resolve_callee_frame_slots(func: &erek_ir::FunctionData) -> Option<FrameSlots> {
    if func.frame_abi.explicit || func.modifiers.contains(Modifiers::STATIC) {
        Some(func.frame_abi.slots)
    } else {
        None
    }
}

fn is_concurrent_or_sendable_func(func: &erek_ir::FunctionData) -> bool {
    func.modifiers
        .intersects(Modifiers::CONCURRENT | Modifiers::SENDABLE)
}

#[inline]
const fn is_module_op(op: &Op) -> bool {
    matches!(
        op,
        Op::LoadModuleVar { .. }
            | Op::StoreModuleVar { .. }
            | Op::GetModuleNamespace { .. }
            | Op::DynamicImport { .. }
            | Op::RequireModule { .. }
    )
}

/// Build and memoize the callee summary for `callee`.
fn summarize_callee(module: &Module, ctx: &mut InlineCtx, callee: FuncId) -> Option<CalleeSummary> {
    if let Some(cached) = ctx.callee_cache.get(&callee) {
        return Some(cached.clone());
    }
    let func = module.func(callee)?;
    let class_id = func.class_id;
    let module_record = module.class(class_id).and_then(|c| c.module_record);
    let has_es_module = module.class_es_module(class_id).is_some();
    let early_summary = |skip: SkipReason| CalleeSummary {
        class_id,
        module_record,
        has_es_module,
        inst_count: 0,
        ic8_slots: 0,
        ic_total_slots: 0,
        has_module_ops: false,
        base_skip: Some(skip),
        roles: Vec::new(),
    };
    if func.blocks.is_empty() || func.is_external {
        let s = early_summary(SkipReason::CalleeNoBody);
        ctx.callee_cache.insert(callee, s.clone());
        return Some(s);
    }
    if func.kind != FunctionKind::Function
        || module.func_dialect(func) != Dialect::DynamicEcma
        || is_concurrent_or_sendable_func(func)
    {
        let s = early_summary(SkipReason::CalleeKind);
        ctx.callee_cache.insert(callee, s.clone());
        return Some(s);
    }
    if !func.try_regions.is_empty() {
        let s = early_summary(SkipReason::CalleeHasTryRegions);
        ctx.callee_cache.insert(callee, s.clone());
        return Some(s);
    }
    let entry = func.blocks[0];
    if module.block(entry).is_some_and(|b| !b.preds.is_empty()) {
        let s = early_summary(SkipReason::CalleeEntryHasPreds);
        ctx.callee_cache.insert(callee, s.clone());
        return Some(s);
    }

    let blocks = func.blocks.clone();
    let block_set: DetHashSet<BlockId> = blocks.iter().copied().collect();
    let params_len = func.params.len();

    let mut inst_count = 0usize;
    let mut ic8_slots = 0usize;
    let mut ic_total_slots = 0usize;
    for &bb in &blocks {
        let Some(block) = module.block(bb) else {
            let s = early_summary(SkipReason::CalleeNoBody);
            ctx.callee_cache.insert(callee, s.clone());
            return Some(s);
        };
        inst_count = inst_count.saturating_add(block.insts.len());
    }

    let mut nested_roots: Vec<FuncId> = Vec::new();
    let mut visited_consts: DetHashSet<ConstId> = DetHashSet::default();
    let mut unresolved_closure = false;
    let mut has_module_ops = false;
    let mut body_skip: Option<SkipReason> = None;

    'scan: for &bb in &blocks {
        let Some(block) = module.block(bb) else {
            body_skip = Some(SkipReason::CalleeNoBody);
            break;
        };
        for &iid in &block.insts {
            let Some(inst) = module.inst(iid) else {
                body_skip = Some(SkipReason::CalleeNoBody);
                break 'scan;
            };
            let (ic8, ict) = op_ic_slots(&inst.op);
            ic8_slots = ic8_slots.saturating_add(ic8);
            ic_total_slots = ic_total_slots.saturating_add(ict);

            if is_module_op(&inst.op) {
                has_module_ops = true;
            }
            if !collect_nested_funcs_from_op(
                module,
                &inst.op,
                ctx,
                &mut visited_consts,
                &mut nested_roots,
            ) {
                unresolved_closure = true;
            }
            if let Some(reason) = forbidden_op(&inst.op) {
                body_skip = Some(reason);
                break 'scan;
            }
            let mut foreign_val = false;
            inst.op.for_each_operand(|v| {
                if !foreign_val {
                    match module.value(v).map(|val| val.def) {
                        Some(ValueDef::Param(_) | ValueDef::Inst(_) | ValueDef::Const(_)) => {}
                        _ => foreign_val = true,
                    }
                }
            });
            inst.op.for_each_block_id(|target_bb| {
                if !block_set.contains(&target_bb) {
                    foreign_val = true;
                }
            });
            if foreign_val {
                body_skip = Some(SkipReason::CalleeForeignValue);
                break 'scan;
            }
        }
    }

    if body_skip.is_none()
        && (unresolved_closure || nested_definitions_read_outer_env(module, &nested_roots, ctx))
    {
        body_skip = Some(SkipReason::CalleeDefinesClosure);
    }

    let mut roles = Vec::new();
    if body_skip.is_none() {
        let func_ref = module.func(callee)?;
        match resolve_callee_frame_slots(func_ref).and_then(|slots| slot_roles(slots, params_len)) {
            Some(r) => roles = r,
            None => body_skip = Some(SkipReason::CallTypeUnknown),
        }
    }

    let summary = CalleeSummary {
        class_id,
        module_record,
        has_es_module,
        inst_count,
        ic8_slots,
        ic_total_slots,
        has_module_ops,
        base_skip: body_skip,
        roles,
    };
    ctx.callee_cache.insert(callee, summary.clone());
    Some(summary)
}

#[expect(
    clippy::too_many_arguments,
    reason = "site validation inspects caller, dialect, class/module record, block, inst, callee, receiver, kind, policy, and cache"
)]
fn check_site_eligibility(
    module: &Module,
    policy: &InlinePolicy,
    ctx: &mut InlineCtx,
    caller: FuncId,
    caller_dialect: Dialect,
    caller_class: erek_ir::ClassId,
    caller_module_record: Option<ModuleRecordId>,
    caller_has_es_module: bool,
    call_block: BlockId,
    call_iid: InstId,
    callee_val: ValueId,
    this: Option<ValueId>,
    kind: CallKind,
) -> Result<(FuncId, CalleeSummary), SkipReason> {
    if !matches!(kind, CallKind::Direct | CallKind::Dynamic) {
        return Err(SkipReason::UnsupportedCallKind);
    }
    let callee = resolve_callee(module, callee_val).ok_or(SkipReason::UnresolvedCallee)?;
    if callee == caller {
        return Err(SkipReason::SelfRecursive);
    }
    let summary = summarize_callee(module, ctx, callee).ok_or(SkipReason::CalleeNoBody)?;
    if matches!(summary.base_skip, Some(SkipReason::CalleeNoBody)) {
        return Err(SkipReason::CalleeNoBody);
    }
    if caller_dialect != Dialect::DynamicEcma {
        return Err(SkipReason::CalleeKind);
    }
    if matches!(
        summary.base_skip,
        Some(
            SkipReason::CalleeKind
                | SkipReason::CalleeHasTryRegions
                | SkipReason::CalleeEntryHasPreds
        )
    ) {
        return Err(summary.base_skip.unwrap_or(SkipReason::CalleeKind));
    }
    if summary.inst_count > policy.max_callee_insts {
        return Err(SkipReason::CalleeTooLarge);
    }
    if summary.has_module_ops
        && (summary.class_id != caller_class
            || summary.module_record != caller_module_record
            || summary.has_es_module != caller_has_es_module)
    {
        // `'scan` in `summarize_callee` halts immediately on the first
        // `forbidden_op` or foreign operand/block, so `has_module_ops == true`
        // guarantees a module op preceded any later `forbidden_op`.
        return Err(SkipReason::CalleeForeignValue);
    }
    if let Some(skip) = summary.base_skip {
        return Err(skip);
    }
    if kind == CallKind::Direct && this.is_none() {
        return Err(SkipReason::DirectWithoutThis);
    }
    if let Some(caller_data) = module.func(caller) {
        for region in &caller_data.try_regions {
            if region.protected.contains(&call_block)
                && region.catches.iter().any(|c| c.handler == call_block)
            {
                return Err(SkipReason::CallBlockIsHandler);
            }
        }
    }
    if module
        .block(call_block)
        .is_some_and(|b| b.insts.last() == Some(&call_iid))
    {
        return Err(SkipReason::BlockTerminalCall);
    }
    Ok((callee, summary))
}

fn forbidden_op(op: &Op) -> Option<SkipReason> {
    use Op::*;
    match op {
        GetEnv { .. }
        | GetLexVar { .. }
        | PutLexVar { .. }
        | NewLexEnv { .. }
        | NewLexEnvWithName { .. }
        | PopLexEnv => Some(SkipReason::CalleeUsesLexEnv),
        LoadPrivate { .. }
        | StorePrivate { .. }
        | DefinePrivate { .. }
        | TestPrivate { .. }
        | CreatePrivateNames { .. } => Some(SkipReason::CalleeUsesPrivateNames),
        GetUnmappedArgs | CopyRestArgs { .. } => Some(SkipReason::CalleeUsesArguments),
        LoadSuper { .. } | StoreSuper { .. } | ThrowIfSuperNotCalled { .. } => {
            Some(SkipReason::CalleeUsesSuper)
        }
        Call {
            kind:
                CallKind::Super
                | CallKind::SuperArrow
                | CallKind::SuperSpread
                | CallKind::SuperForwardAllArgs
                | CallKind::ClassInit,
            ..
        } => Some(SkipReason::CalleeUsesSuper),
        Await { .. }
        | AwaitUncaught { .. }
        | SuspendGenerator { .. }
        | ResumeGenerator { .. }
        | GetResumeMode { .. }
        | AsyncFunctionEnter
        | AsyncResolve { .. }
        | AsyncReject { .. }
        | CreateGenerator { .. }
        | CreateAsyncGenerator { .. }
        | AsyncGeneratorResolve { .. }
        | AsyncGeneratorReject { .. }
        | SetGeneratorState { .. }
        | NotifyConcurrentResult { .. } => Some(SkipReason::CalleeSuspends),
        _ => None,
    }
}

/// Iterative transitive check over nested function, class, method, and literal
/// `MethodRef` definitions to determine whether any nested body observes or
/// mutates the lexical environment captured from the callee (`#93`, `#103`).
fn nested_definitions_read_outer_env(
    module: &Module,
    roots: &[FuncId],
    ctx: &mut InlineCtx,
) -> bool {
    for &root in roots {
        if let Some(cached) = ctx.env_reads_cache.get(&root).copied() {
            if cached {
                return true;
            }
            continue;
        }
        let mut visited_set: DetHashSet<FuncId> = DetHashSet::default();
        let mut visited_order: Vec<FuncId> = Vec::new();
        let mut visited_consts: DetHashSet<ConstId> = DetHashSet::default();
        let mut stack: Vec<FuncId> = vec![root];
        let mut reads = false;
        let mut trigger_fid: Option<FuncId> = None;

        while let Some(fid) = stack.pop() {
            if let Some(known) = ctx.env_reads_cache.get(&fid).copied() {
                if known {
                    reads = true;
                    break;
                }
                continue;
            }
            if !visited_set.insert(fid) {
                continue;
            }
            visited_order.push(fid);
            let Some(func) = module.func(fid) else {
                continue;
            };
            for &bb in &func.blocks {
                let Some(block) = module.block(bb) else {
                    continue;
                };
                for &iid in &block.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    if matches!(
                        inst.op,
                        Op::GetEnv { .. }
                            | Op::GetLexVar { .. }
                            | Op::PutLexVar { .. }
                            | Op::NewLexEnv { .. }
                            | Op::NewLexEnvWithName { .. }
                            | Op::PopLexEnv
                            | Op::LoadPrivate { .. }
                            | Op::StorePrivate { .. }
                            | Op::DefinePrivate { .. }
                            | Op::TestPrivate { .. }
                            | Op::CreatePrivateNames { .. }
                            | Op::NotifyConcurrentResult { .. }
                    ) {
                        reads = true;
                        trigger_fid = Some(fid);
                        break;
                    }
                    if !collect_nested_funcs_from_op(
                        module,
                        &inst.op,
                        ctx,
                        &mut visited_consts,
                        &mut stack,
                    ) {
                        reads = true;
                        trigger_fid = Some(fid);
                        break;
                    }
                }
                if reads {
                    break;
                }
            }
            if reads {
                break;
            }
        }

        ctx.env_reads_cache.insert(root, reads);
        if let Some(tf) = trigger_fid {
            ctx.env_reads_cache.insert(tf, true);
        }
        if !reads {
            for v in visited_order {
                ctx.env_reads_cache.insert(v, false);
            }
        } else {
            return true;
        }
    }
    false
}

/// Per-splice helper materializing fresh caller-owned `Op::LoadConst`
/// instructions in `call_block` ahead of the spliced call (deduplicating
/// identical constants within the splice and never sharing `frame_init_consts`
/// `ValueId`s across functions).
struct SiteConstMaterializer {
    undef_cid: ConstId,
    insert_pos: usize,
    materialized: DetHashMap<ConstId, ValueId>,
}

impl SiteConstMaterializer {
    fn new(undef_cid: ConstId, call_pos: usize) -> Self {
        Self {
            undef_cid,
            insert_pos: call_pos,
            materialized: DetHashMap::default(),
        }
    }

    fn materialize_undef(&mut self, module: &mut Module, block: BlockId) -> ValueId {
        self.materialize_const(module, block, self.undef_cid, Ty::Any)
    }

    fn materialize_const(
        &mut self,
        module: &mut Module,
        block: BlockId,
        cid: ConstId,
        ty: Ty,
    ) -> ValueId {
        if ty == Ty::Any
            && let Some(&existing) = self.materialized.get(&cid)
        {
            return existing;
        }
        let is_scalar = module.consts.get(cid).is_some_and(is_loadable_scalar_const);
        if !is_scalar {
            // Defensive fallback for unverified IR referencing a non-scalar
            // `ValueDef::Const(cid)`: allocate a fresh caller-owned
            // `frame_init_consts` `ValueId` (still disjoint from callee!).
            let val = ValueId::new(module.values.len() as u32);
            module.values.push(erek_ir::Value {
                def: ValueDef::Const(cid),
                ty,
            });
            return val;
        }
        let iid = InstId::new(module.insts.len() as u32);
        let val = ValueId::new(module.values.len() as u32);
        let is_any = ty == Ty::Any;
        module.values.push(erek_ir::Value {
            def: ValueDef::Inst(iid),
            ty,
        });
        module.insts.push(Inst {
            op: Op::LoadConst(cid),
            result: Some(val),
            block,
            loc: None,
        });
        let pos = self
            .insert_pos
            .min(module.blocks[block.index()].insts.len());
        module.blocks[block.index()].insts.insert(pos, iid);
        self.insert_pos = pos + 1;
        if is_any {
            self.materialized.insert(cid, val);
        }
        val
    }
}

fn new_target_binding(kind: CallKind) -> Option<NewTargetBinding> {
    match kind {
        CallKind::New => Some(NewTargetBinding::CalleeValue),
        CallKind::Direct | CallKind::Dynamic => Some(NewTargetBinding::Undefined),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NewTargetBinding {
    Undefined,
    CalleeValue,
}

#[expect(
    clippy::too_many_arguments,
    reason = "call-site splice requires caller, call_iid, call_block, callee, roles, receiver, args, kind, and subst map"
)]
fn inline_site(
    module: &mut Module,
    undef_cid: ConstId,
    caller: FuncId,
    call_iid: InstId,
    call_block: BlockId,
    callee: FuncId,
    roles: &[SlotRole],
    callee_val: ValueId,
    this: &Option<ValueId>,
    args: &[ValueId],
    kind: CallKind,
    call_result_subst: &mut DetHashMap<ValueId, ValueId>,
) -> Result<(), SkipReason> {
    let nt_binding = new_target_binding(kind).ok_or(SkipReason::CalleeKind)?;
    let initial_call_pos = module
        .block(call_block)
        .and_then(|b| b.insts.iter().position(|&i| i == call_iid))
        .ok_or(SkipReason::CalleeNoBody)?;
    let mut const_mat = SiteConstMaterializer::new(undef_cid, initial_call_pos);

    // ── Step A: parameter binding via canonical FrameSlots roles ──────
    let callee_data = module.func(callee).ok_or(SkipReason::CalleeNoBody)?;
    let callee_params = callee_data.params.clone();
    let callee_blocks = callee_data.blocks.clone();
    if callee_params.len() != roles.len() {
        return Err(SkipReason::CallTypeUnknown);
    }

    let mut value_map: DetHashMap<ValueId, ValueId> = DetHashMap::default();
    for (param, role) in callee_params.iter().copied().zip(roles.iter().copied()) {
        let binding = match role {
            SlotRole::Func => callee_val,
            SlotRole::NewTarget => match nt_binding {
                NewTargetBinding::Undefined => const_mat.materialize_undef(module, call_block),
                NewTargetBinding::CalleeValue => callee_val,
            },
            SlotRole::This => match this {
                Some(t) => *t,
                None => const_mat.materialize_undef(module, call_block),
            },
            SlotRole::Formal(k) => match args.get(k) {
                Some(a) => *a,
                None => const_mat.materialize_undef(module, call_block),
            },
        };
        value_map.insert(param, binding);
    }

    // Materialize fresh caller-owned `Op::LoadConst` values for any
    // `ValueDef::Const(cid)` operands referenced inside `callee` (`#93` — never
    // share `frame_init_consts` `ValueId`s across functions!).
    let mut callee_const_operands: Vec<(ValueId, ConstId, Ty)> = Vec::new();
    let mut seen_callee_consts: DetHashSet<ValueId> = DetHashSet::default();
    for &gb in &callee_blocks {
        let Some(block) = module.block(gb) else {
            return Err(SkipReason::CalleeNoBody);
        };
        for &iid in &block.insts {
            let Some(inst) = module.inst(iid) else {
                return Err(SkipReason::CalleeNoBody);
            };
            inst.op.for_each_operand(|v| {
                if !value_map.contains_key(&v)
                    && seen_callee_consts.insert(v)
                    && let Some(val) = module.value(v)
                    && let ValueDef::Const(cid) = val.def
                {
                    callee_const_operands.push((v, cid, val.ty.clone()));
                }
            });
        }
    }
    let mut non_scalar_caller_consts: Vec<ValueId> = Vec::new();
    for (callee_vid, cid, ty) in callee_const_operands {
        let fresh_vid = const_mat.materialize_const(module, call_block, cid, ty);
        if matches!(
            module.value(fresh_vid).map(|v| v.def),
            Some(ValueDef::Const(_))
        ) {
            non_scalar_caller_consts.push(fresh_vid);
        }
        value_map.insert(callee_vid, fresh_vid);
    }
    if !non_scalar_caller_consts.is_empty()
        && let Some(caller_fn) = module.func_mut(caller)
    {
        caller_fn.frame_init_consts.extend(non_scalar_caller_consts);
    }

    // ── Step B: clone blocks (fresh BlockIds, arena append) ──────────
    let mut block_map: DetHashMap<BlockId, BlockId> =
        det_hash_map_with_capacity(callee_blocks.len());
    for &gb in &callee_blocks {
        let fresh = BlockId::new(module.blocks.len() as u32);
        module.blocks.push(erek_ir::Block::default());
        block_map.insert(gb, fresh);
    }

    // ── Step C: fresh result values ──────────────────────────────────
    let base_iid = module.insts.len() as u32;
    {
        let mut seq = 0u32;
        for &gb in &callee_blocks {
            let insts: Vec<InstId> = module
                .block(gb)
                .map(|b| b.insts.clone())
                .unwrap_or_default();
            for iid in insts {
                let Some(inst) = module.inst(iid) else {
                    return Err(SkipReason::CalleeNoBody);
                };
                if let Some(result) = inst.result {
                    let Some(ty) = module.value(result).map(|v| v.ty.clone()) else {
                        return Err(SkipReason::CalleeForeignValue);
                    };
                    let fresh = ValueId::new(module.values.len() as u32);
                    module.values.push(erek_ir::Value {
                        def: ValueDef::Inst(InstId::new(base_iid + seq)),
                        ty,
                    });
                    value_map.insert(result, fresh);
                }
                seq += 1;
            }
        }
    }

    // ── Step D: clone instructions ───────────────────────────────────
    let map_block = |b: BlockId| -> Result<BlockId, SkipReason> {
        block_map
            .get(&b)
            .copied()
            .ok_or(SkipReason::CalleeForeignValue)
    };
    for &gb in &callee_blocks {
        let Some(block) = module.block(gb) else {
            return Err(SkipReason::CalleeNoBody);
        };
        let insts = block.insts.clone();
        let fresh_block = map_block(gb)?;
        for &iid in &insts {
            let Some(inst) = module.inst(iid) else {
                return Err(SkipReason::CalleeNoBody);
            };
            let mut op = inst.op.clone();
            op.for_each_operand_mut(|v| {
                if let Some(&mapped) = value_map.get(v) {
                    *v = mapped;
                }
            });
            let mut bad_block = false;
            op.for_each_block_id_mut(|b| {
                if let Some(&mapped) = block_map.get(b) {
                    *b = mapped;
                } else {
                    bad_block = true;
                }
            });
            if bad_block {
                return Err(SkipReason::CalleeForeignValue);
            }
            if matches!(op, Op::LoadNewTarget) {
                op = match nt_binding {
                    NewTargetBinding::Undefined => Op::LoadConst(undef_cid),
                    NewTargetBinding::CalleeValue => Op::Mov { src: callee_val },
                };
            }
            if matches!(op, Op::LoadFunction) {
                op = Op::Mov { src: callee_val };
            }
            let result = match inst.result {
                Some(r) => Some(
                    value_map
                        .get(&r)
                        .copied()
                        .ok_or(SkipReason::CalleeForeignValue)?,
                ),
                None => None,
            };
            let loc = inst.loc;
            let fresh_iid = InstId::new(module.insts.len() as u32);
            module.insts.push(Inst {
                op,
                result,
                block: fresh_block,
                loc,
            });
            module
                .block_mut(fresh_block)
                .ok_or(SkipReason::CalleeNoBody)?
                .insts
                .push(fresh_iid);
        }
        let mut preds: Vec<Edge> = Vec::new();
        if let Some(b) = module.block(gb) {
            for e in &b.preds {
                preds.push(Edge {
                    from: map_block(e.from)?,
                    kind: e.kind,
                });
            }
        }
        module
            .block_mut(fresh_block)
            .ok_or(SkipReason::CalleeNoBody)?
            .preds = preds;
    }
    let clone_entry = map_block(callee_blocks[0])?;

    // ── Step E: split the call block at the call ─────────────────────
    let (pre_len, post) = {
        let Some(block) = module.block(call_block) else {
            return Err(SkipReason::CalleeNoBody);
        };
        let pos = block
            .insts
            .iter()
            .position(|&i| i == call_iid)
            .ok_or(SkipReason::CalleeNoBody)?;
        (pos, block.insts[pos + 1..].to_vec())
    };
    let mut post_results: DetHashSet<ValueId> = DetHashSet::default();
    for &iid in &post {
        if let Some(res) = module.inst(iid).and_then(|i| i.result) {
            post_results.insert(res);
        }
    }
    let cont = BlockId::new(module.blocks.len() as u32);
    module.blocks.push(erek_ir::Block {
        insts: post.clone(),
        preds: Vec::new(),
    });
    for &iid in &post {
        if let Some(inst) = module.inst_mut(iid) {
            inst.block = cont;
        }
    }
    let br = InstId::new(module.insts.len() as u32);
    module.insts.push(Inst {
        op: Op::Branch { dest: clone_entry },
        result: None,
        block: call_block,
        loc: None,
    });
    {
        let block = module
            .block_mut(call_block)
            .ok_or(SkipReason::CalleeNoBody)?;
        block.insts.truncate(pre_len);
        block.insts.push(br);
    }
    if let Some(entry_block) = module.block_mut(clone_entry) {
        entry_block.preds.push(Edge {
            from: call_block,
            kind: EdgeKind::Normal,
        });
    }

    // ── Step F: re-key the call block's old Normal successors to `cont`
    let moved_succs: Vec<BlockId> = module
        .block(cont)
        .and_then(|b| b.insts.last().copied())
        .and_then(|iid| module.inst(iid))
        .map(|inst| normal_succs(&inst.op).as_slice().to_vec())
        .unwrap_or_default();
    for succ in moved_succs {
        if let Some(succ_block) = module.block_mut(succ) {
            for edge in succ_block.preds.iter_mut() {
                if edge.from == call_block && edge.kind == EdgeKind::Normal {
                    edge.from = cont;
                }
            }
        }
        for phi_id in block_phis(module, succ) {
            if let Some(phi) = module.inst_mut(phi_id)
                && let Op::Phi { entries } = &mut phi.op
            {
                for entry in entries.iter_mut() {
                    if entry.edge.from == call_block && entry.edge.kind == EdgeKind::Normal {
                        entry.edge.from = cont;
                    }
                }
            }
        }
    }

    // ── Step I: own the new blocks ───────────────────────────────────
    let mut cloned_blocks: Vec<BlockId> = Vec::with_capacity(callee_blocks.len());
    for &gb in &callee_blocks {
        cloned_blocks.push(map_block(gb)?);
    }
    if let Some(func) = module.func_mut(caller) {
        func.blocks.extend(cloned_blocks.iter().copied());
        func.blocks.push(cont);
    }

    // ── Step G: callee Returns become branches into `cont` ───────────
    let mut ret_points: Vec<(BlockId, InstId, Option<ValueId>)> = Vec::new();
    for &cb in &cloned_blocks {
        let Some(&last) = module.block(cb).and_then(|b| b.insts.last()) else {
            continue;
        };
        if let Some(Op::Return { value }) = module.inst(last).map(|i| &i.op) {
            ret_points.push((cb, last, *value));
        }
    }

    let call_result = module.inst(call_iid).and_then(|i| i.result);
    let orig_call_ty: Ty = call_result
        .and_then(|r| module.value(r).map(|v| v.ty.clone()))
        .unwrap_or(Ty::Any);
    // Insert any late `undefined` materializations immediately before `br` in `call_block`.
    const_mat.insert_pos = module
        .block(call_block)
        .map_or(0, |b| b.insts.len().saturating_sub(1));

    let wrap_narrow_ty =
        |module: &mut Module, raw_val: ValueId, target_ty: Ty| -> Result<ValueId, SkipReason> {
            if call_result.is_none()
                || target_ty == Ty::Any
                || module.value(raw_val).map(|v| &v.ty) == Some(&target_ty)
            {
                return Ok(raw_val);
            }
            let mov_iid = InstId::new(module.insts.len() as u32);
            let mov_val = ValueId::new(module.values.len() as u32);
            module.values.push(erek_ir::Value {
                def: ValueDef::Inst(mov_iid),
                ty: target_ty,
            });
            module.insts.push(Inst {
                op: Op::Mov { src: raw_val },
                result: Some(mov_val),
                block: cont,
                loc: None,
            });
            module
                .block_mut(cont)
                .ok_or(SkipReason::CalleeNoBody)?
                .insts
                .insert(0, mov_iid);
            Ok(mov_val)
        };

    let replacement: ValueId = match ret_points.as_slice() {
        [] => {
            let raw_val = const_mat.materialize_undef(module, call_block);
            wrap_narrow_ty(module, raw_val, orig_call_ty)?
        }
        [(_rb, riid, value)] => {
            if let Some(inst) = module.inst_mut(*riid) {
                inst.op = Op::Branch { dest: cont };
            }
            let raw_val = value.unwrap_or_else(|| const_mat.materialize_undef(module, call_block));
            wrap_narrow_ty(module, raw_val, orig_call_ty)?
        }
        many => {
            let mut entries = Vec::with_capacity(many.len());
            for &(rb, riid, value) in many {
                if let Some(inst) = module.inst_mut(riid) {
                    inst.op = Op::Branch { dest: cont };
                }
                entries.push(PhiInput::normal(
                    rb,
                    value.unwrap_or_else(|| const_mat.materialize_undef(module, call_block)),
                ));
            }
            let joined_ty = if orig_call_ty != Ty::Any {
                orig_call_ty
            } else {
                let mut common: Option<Ty> = None;
                for &PhiInput { value: val, .. } in &entries {
                    let v_ty = module.value(val).map(|v| v.ty.clone()).unwrap_or(Ty::Any);
                    if v_ty == Ty::Any {
                        common = None;
                        break;
                    }
                    match &common {
                        None => common = Some(v_ty),
                        Some(prev) if *prev == v_ty => {}
                        Some(_) => {
                            common = None;
                            break;
                        }
                    }
                }
                common.unwrap_or(Ty::Any)
            };
            let phi_iid = InstId::new(module.insts.len() as u32);
            let phi_val = ValueId::new(module.values.len() as u32);
            module.values.push(erek_ir::Value {
                def: ValueDef::Inst(phi_iid),
                ty: joined_ty,
            });
            module.insts.push(Inst {
                op: Op::Phi { entries },
                result: Some(phi_val),
                block: cont,
                loc: None,
            });
            module
                .block_mut(cont)
                .ok_or(SkipReason::CalleeNoBody)?
                .insts
                .insert(0, phi_iid);
            phi_val
        }
    };
    {
        let preds: Vec<Edge> = ret_points
            .iter()
            .map(|&(rb, _, _)| Edge {
                from: rb,
                kind: EdgeKind::Normal,
            })
            .collect();
        if let Some(cont_block) = module.block_mut(cont) {
            cont_block.preds = preds;
        }
    }

    // ── Step H: exception participation (`R3-H10`) ───────────────────
    let call_edge = Edge {
        from: call_block,
        kind: EdgeKind::Exceptional,
    };
    let protecting: Vec<usize> = module
        .func(caller)
        .map(|f| {
            f.try_regions
                .iter()
                .enumerate()
                .filter(|(_, r)| r.protected.contains(&call_block))
                .map(|(i, _)| i)
                .collect()
        })
        .unwrap_or_default();
    let mut handlers: Vec<BlockId> = module
        .func(caller)
        .map(|f| {
            protecting
                .iter()
                .flat_map(|&idx| f.try_regions[idx].catches.iter().map(|c| c.handler))
                .collect()
        })
        .unwrap_or_default();
    handlers.sort_by_key(|b| b.index());
    handlers.dedup();

    let mut handler_phi_snapshots: Vec<(InstId, ValueId)> = Vec::new();
    for &handler in &handlers {
        for phi_id in block_phis(module, handler) {
            if let Some(Op::Phi { entries }) = module.inst(phi_id).map(|i| &i.op)
                && let Some(raw_v) = entries
                    .iter()
                    .find(|entry| entry.edge == call_edge)
                    .map(|entry| entry.value)
            {
                let snap_v = resolve_subst(call_result_subst, raw_v);
                handler_phi_snapshots.push((phi_id, snap_v));
            }
        }
    }

    if let Some(result) = call_result
        && result != replacement
    {
        call_result_subst.insert(result, replacement);
    }

    // Apply accumulated `call_result_subst` onto `cont`'s moved `post`
    // instructions immediately so `erek_ir::block_may_throw(module, cont)`
    // reflects post-inline operand constants/types (`#100`).
    if !call_result_subst.is_empty() {
        for &iid in &post {
            if let Some(inst) = module.inst_mut(iid) {
                inst.op.for_each_operand_mut(|v| {
                    *v = resolve_subst(call_result_subst, *v);
                });
            }
        }
    }

    let call_block_throws = erek_ir::block_may_throw(module, call_block);
    let cloned_throwing: Vec<BlockId> = cloned_blocks
        .iter()
        .copied()
        .filter(|&cb| erek_ir::block_may_throw(module, cb))
        .collect();
    let cont_throws = erek_ir::block_may_throw(module, cont);
    let new_protected: Vec<BlockId> = cloned_blocks.iter().copied().chain([cont]).collect();
    for &handler in &handlers {
        if let Some(handler_block) = module.block_mut(handler) {
            if !call_block_throws {
                handler_block.preds.retain(|e| *e != call_edge);
            }
            for &x in cloned_throwing.iter().chain(cont_throws.then_some(&cont)) {
                let edge = Edge {
                    from: x,
                    kind: EdgeKind::Exceptional,
                };
                if !handler_block.preds.contains(&edge) {
                    handler_block.preds.push(edge);
                }
            }
        }
    }
    let need_pre_val = call_block_throws || !cloned_throwing.is_empty();
    let mut caller_undef_const_val: Option<ValueId> = None;
    for (phi_id, snap_val) in handler_phi_snapshots {
        let (pre_val, cont_val) =
            if Some(snap_val) == call_result || post_results.contains(&snap_val) {
                let uval = if need_pre_val {
                    *caller_undef_const_val.get_or_insert_with(|| {
                        let existing = module.func(caller).and_then(|f| {
                            f.frame_init_consts.iter().copied().find(|&v| {
                                matches!(
                                    module.value(v).map(|val| val.def),
                                    Some(ValueDef::Const(c)) if c == undef_cid
                                )
                            })
                        });
                        if let Some(v) = existing {
                            v
                        } else {
                            let v = ValueId::new(module.values.len() as u32);
                            module.values.push(erek_ir::Value {
                                def: ValueDef::Const(undef_cid),
                                ty: Ty::Any,
                            });
                            if let Some(f) = module.func_mut(caller) {
                                f.frame_init_consts.push(v);
                            }
                            v
                        }
                    })
                } else {
                    snap_val
                };
                let post_v = if Some(snap_val) == call_result {
                    replacement
                } else {
                    snap_val
                };
                (uval, post_v)
            } else {
                (snap_val, snap_val)
            };
        if let Some(phi) = module.inst_mut(phi_id)
            && let Op::Phi { entries } = &mut phi.op
        {
            if call_block_throws {
                for entry in entries.iter_mut() {
                    if entry.edge == call_edge {
                        entry.value = pre_val;
                    }
                }
            } else {
                entries.retain(|entry| entry.edge != call_edge);
            }
            for &cb in &cloned_throwing {
                let edge = Edge {
                    from: cb,
                    kind: EdgeKind::Exceptional,
                };
                if !entries.iter().any(|entry| entry.edge == edge) {
                    entries.push(PhiInput::new(edge, pre_val));
                }
            }
            if cont_throws {
                let cont_edge = Edge {
                    from: cont,
                    kind: EdgeKind::Exceptional,
                };
                if !entries.iter().any(|entry| entry.edge == cont_edge) {
                    entries.push(PhiInput::new(cont_edge, cont_val));
                }
            }
            let mut seen_edges = det_hash_set_with_capacity(entries.len());
            entries.retain(|entry| seen_edges.insert(entry.edge));
        }
    }
    if let Some(func) = module.func_mut(caller) {
        for region_idx in protecting {
            let region = &mut func.try_regions[region_idx];
            region.protected.extend(new_protected.iter().copied());
            region.protected.sort_by_key(|b| b.index());
            region.protected.dedup();
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_policy_default_constants() {
        let p = InlinePolicy::default();
        assert_eq!(p.max_callee_insts, 64);
        assert_eq!(p.max_inlined_insts_per_caller, 512);
    }

    #[test]
    fn new_target_binding_table() {
        assert_eq!(
            new_target_binding(CallKind::New),
            Some(NewTargetBinding::CalleeValue)
        );
        assert_eq!(
            new_target_binding(CallKind::Direct),
            Some(NewTargetBinding::Undefined)
        );
        assert_eq!(
            new_target_binding(CallKind::Dynamic),
            Some(NewTargetBinding::Undefined)
        );
        for kind in [
            CallKind::Apply,
            CallKind::Super,
            CallKind::SuperArrow,
            CallKind::SuperSpread,
            CallKind::SuperForwardAllArgs,
            CallKind::NewSpread,
            CallKind::ClassInit,
        ] {
            assert_eq!(new_target_binding(kind), None, "{kind:?} is unbindable");
        }
    }

    #[test]
    fn skip_reason_labels_are_stable() {
        let labels: [(SkipReason, &str); 20] = [
            (SkipReason::UnsupportedCallKind, "unsupported-call-kind"),
            (SkipReason::UnresolvedCallee, "unresolved-callee"),
            (SkipReason::SelfRecursive, "self-recursive"),
            (SkipReason::CalleeNoBody, "callee-no-body"),
            (SkipReason::CalleeKind, "callee-kind"),
            (SkipReason::CalleeTooLarge, "callee-too-large"),
            (SkipReason::CallerBudgetExhausted, "caller-budget-exhausted"),
            (SkipReason::CalleeHasTryRegions, "callee-has-try-regions"),
            (SkipReason::CalleeEntryHasPreds, "callee-entry-has-preds"),
            (SkipReason::CalleeForeignValue, "callee-foreign-value"),
            (SkipReason::CalleeUsesLexEnv, "callee-uses-lexenv"),
            (
                SkipReason::CalleeUsesPrivateNames,
                "callee-uses-private-names",
            ),
            (SkipReason::CalleeUsesArguments, "callee-uses-arguments"),
            (SkipReason::CalleeUsesSuper, "callee-uses-super"),
            (SkipReason::CalleeSuspends, "callee-suspends"),
            (SkipReason::CalleeDefinesClosure, "callee-defines-closure"),
            (SkipReason::DirectWithoutThis, "direct-without-this"),
            (SkipReason::CallTypeUnknown, "call-type-unknown"),
            (SkipReason::CallBlockIsHandler, "call-block-is-handler"),
            (SkipReason::BlockTerminalCall, "block-terminal-call"),
        ];
        let mut seen = std::collections::BTreeSet::new();
        for (reason, want) in labels {
            assert_eq!(reason.label(), want, "{reason:?}");
            assert!(seen.insert(want), "labels are unique: {want}");
        }
    }

    #[test]
    fn const_method_refs_memoizes_dags_and_handles_cyclic_constpool() {
        let mut module = Module::new();
        let f_a = FuncId::new(10);
        let f_b = FuncId::new(20);
        let c_num = module.consts.push(Const::number(1.0));
        let mr_a = module.consts.push(Const::method_ref(f_a));
        let mr_b = module.consts.push(Const::method_ref(f_b));

        // Acyclic diamond DAG: root -> [mid, mid], mid -> [mr_a, c_num, mr_b, mr_a].
        let mid = module
            .consts
            .push(Const::ArrayLiteral(vec![mr_a, c_num, mr_b, mr_a]));
        let root = module.consts.push(Const::ArrayLiteral(vec![mid, mid]));

        // Malformed cyclic ConstPool: cyc0 -> [cyc1, mr_b], cyc1 -> [cyc0].
        let cyc0_pred = ConstId::new(root.index() as u32 + 1);
        let cyc1_pred = ConstId::new(root.index() as u32 + 2);
        let cyc0 = module
            .consts
            .push(Const::ArrayLiteral(vec![cyc1_pred, mr_b]));
        let cyc1 = module.consts.push(Const::ArrayLiteral(vec![cyc0]));
        assert_eq!(cyc0, cyc0_pred);
        assert_eq!(cyc1, cyc1_pred);

        let mut ctx = InlineCtx {
            undef_cid: None,
            const_method_index: None,
            env_reads_cache: DetHashMap::default(),
            callee_cache: DetHashMap::default(),
        };

        let mut seen = DetHashSet::default();
        let mut out = Vec::new();
        collect_method_refs_from_const(&module, ConstId::new(9999), &mut ctx, &mut seen, &mut out);
        collect_method_refs_from_const(&module, c_num, &mut ctx, &mut seen, &mut out);
        assert!(out.is_empty());
        assert!(
            ctx.const_method_index.is_none(),
            "out-of-bounds and scalar consts must not build ConstMethodIndex"
        );

        let mut seen_direct = DetHashSet::default();
        let mut out_direct = Vec::new();
        collect_method_refs_from_const(&module, mr_a, &mut ctx, &mut seen_direct, &mut out_direct);
        collect_method_refs_from_const(&module, mr_a, &mut ctx, &mut seen_direct, &mut out_direct);
        assert_eq!(out_direct, vec![f_a]);
        assert!(
            ctx.const_method_index.is_none(),
            "direct MethodRef consts must not build ConstMethodIndex"
        );

        collect_method_refs_from_const(&module, root, &mut ctx, &mut seen, &mut out);
        collect_method_refs_from_const(&module, root, &mut ctx, &mut seen, &mut out);
        assert_eq!(out, vec![f_a, f_b]);
        let index = ctx
            .const_method_index
            .as_ref()
            .expect("composite const lazily builds ConstMethodIndex");
        assert_eq!(index.get(mid), &[f_a, f_b]);
        assert_eq!(index.get(root), &[f_a, f_b]);

        // Query cyc0 first, then cyc1: neither may cache an incomplete cycle-cut subset.
        let mut seen_cyc0 = DetHashSet::default();
        let mut out_cyc0 = Vec::new();
        collect_method_refs_from_const(&module, cyc0, &mut ctx, &mut seen_cyc0, &mut out_cyc0);
        assert_eq!(out_cyc0, vec![f_b]);

        let mut seen_cyc1 = DetHashSet::default();
        let mut out_cyc1 = Vec::new();
        collect_method_refs_from_const(&module, cyc1, &mut ctx, &mut seen_cyc1, &mut out_cyc1);
        assert_eq!(out_cyc1, vec![f_b]);
    }

    #[test]
    fn const_method_index_refreshes_on_pool_growth_and_peels_deep_mov_chains() {
        use erek_ir::{
            Block, ClassData, ClassId, ClassRole, EnvBase, FrameAbi, FunctionData, LexEnvKind,
            ObjectEntry, Value, verify_module,
        };

        // (a) Appending a new composite constant after `ctx.const_method_index` is
        // already populated triggers transparent refresh and discovers its MethodRef.
        let mut module = Module::new();
        let f1 = FuncId::new(1);
        let f2 = FuncId::new(2);
        let mr1 = module.consts.push(Const::method_ref(f1));
        let arr1 = module.consts.push(Const::ArrayLiteral(vec![mr1]));

        let mut ctx = InlineCtx {
            undef_cid: None,
            const_method_index: None,
            env_reads_cache: DetHashMap::default(),
            callee_cache: DetHashMap::default(),
        };
        let mut seen1 = DetHashSet::default();
        let mut out1 = Vec::new();
        collect_method_refs_from_const(&module, arr1, &mut ctx, &mut seen1, &mut out1);
        assert_eq!(out1, vec![f1]);
        assert_eq!(
            ctx.const_method_index
                .as_ref()
                .map(ConstMethodIndex::pool_len),
            Some(module.consts.len())
        );

        let initial_pool_len = module.consts.len();
        let k_sym = module.sym.intern("lateMethod");
        let k_cid = module.consts.push(Const::String(k_sym));
        let mr2 = module.consts.push(Const::method_ref(f2));
        let late_obj = module
            .consts
            .push_object([ObjectEntry::new(k_cid, arr1), ObjectEntry::new(k_cid, mr2)]);
        assert_eq!(
            ctx.const_method_index
                .as_ref()
                .map(ConstMethodIndex::pool_len),
            Some(initial_pool_len),
            "index snapshot still reflects pre-append pool_len before next composite query"
        );

        let mut seen2 = DetHashSet::default();
        let mut out2 = Vec::new();
        collect_method_refs_from_const(&module, late_obj, &mut ctx, &mut seen2, &mut out2);
        assert_eq!(out2, vec![f1, f2]);
        assert_eq!(
            ctx.const_method_index
                .as_ref()
                .map(ConstMethodIndex::pool_len),
            Some(module.consts.len()),
            "ConstMethodIndex transparently refreshed after ConstPool growth"
        );

        // (b) `resolve_callee` and `resolve_closure_operand_func` resolve across > 20-hop
        // `Mov` chains (and drive `inline_module` soundly end-to-end).
        let mut m2 = Module::new();
        let cls_sym = m2.sym.intern("LDeepMov;");
        let cls_id = ClassId::new(0);
        let mut cls = ClassData::new(cls_sym, cls_sym);
        cls.role = ClassRole::Global;
        m2.classes.push(cls);

        let mk_func = |m: &mut Module, name: &str| -> (FuncId, BlockId) {
            let sym = m.sym.intern(name);
            let fid = FuncId::new(m.functions.len() as u32);
            let mut f = FunctionData::new(cls_id, sym, FunctionKind::Function);
            f.modifiers = Modifiers::STATIC;
            f.frame_abi = FrameAbi::from_call_type_bits(0);
            let entry = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            f.blocks.push(entry);
            m.functions.push(f);
            m.classes[cls_id.index()].methods.push(fid);
            (fid, entry)
        };
        let emit_val = |m: &mut Module, bb: BlockId, op: Op| -> ValueId {
            let iid = InstId::new(m.insts.len() as u32);
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty: Ty::Any,
            });
            m.insts.push(Inst {
                op,
                result: Some(vid),
                block: bb,
                loc: None,
            });
            m.blocks[bb.index()].insts.push(iid);
            vid
        };
        let emit_void = |m: &mut Module, bb: BlockId, op: Op| {
            let iid = InstId::new(m.insts.len() as u32);
            m.insts.push(Inst {
                op,
                result: None,
                block: bb,
                loc: None,
            });
            m.blocks[bb.index()].insts.push(iid);
        };

        let (leaf_callee, leaf_entry) = mk_func(&mut m2, "leaf_callee");
        let c42 = m2.consts.intern(Const::number(42.0));
        let v42 = emit_val(&mut m2, leaf_entry, Op::LoadConst(c42));
        emit_void(&mut m2, leaf_entry, Op::Return { value: Some(v42) });

        let (lex_reader, lex_entry) = mk_func(&mut m2, "lex_reader");
        let lex_v = emit_val(
            &mut m2,
            lex_entry,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut m2, lex_entry, Op::Return { value: Some(lex_v) });

        let (closure_callee, cc_entry) = mk_func(&mut m2, "closure_callee");
        let empty_obj = m2.consts.push_object([]);
        let home = emit_val(&mut m2, cc_entry, Op::AllocObject { shape: empty_obj });
        let df_lex = emit_val(
            &mut m2,
            cc_entry,
            Op::DefineFunc {
                body: lex_reader,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let mut cur_lex_op = emit_val(&mut m2, cc_entry, Op::AllocClosure { func: df_lex });
        for _ in 0..25 {
            cur_lex_op = emit_val(&mut m2, cc_entry, Op::Mov { src: cur_lex_op });
        }
        let m_sym = m2.sym.intern("m");
        let dm = emit_val(
            &mut m2,
            cc_entry,
            Op::DefineMethod {
                object: home,
                name: m_sym,
                func: cur_lex_op,
                length: 0,
            },
        );
        emit_void(&mut m2, cc_entry, Op::Return { value: Some(dm) });

        let (caller, caller_entry) = mk_func(&mut m2, "caller");
        let df_leaf = emit_val(
            &mut m2,
            caller_entry,
            Op::DefineFunc {
                body: leaf_callee,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let mut cur_callee = emit_val(&mut m2, caller_entry, Op::AllocClosure { func: df_leaf });
        for _ in 0..25 {
            cur_callee = emit_val(&mut m2, caller_entry, Op::Mov { src: cur_callee });
        }

        assert_eq!(resolve_callee(&m2, cur_callee), Some(leaf_callee));
        assert_eq!(
            resolve_closure_operand_func(&m2, cur_callee),
            Some(leaf_callee)
        );
        assert_eq!(
            resolve_closure_operand_func(&m2, cur_lex_op),
            Some(lex_reader)
        );

        let r1 = emit_val(
            &mut m2,
            caller_entry,
            Op::Call {
                callee: cur_callee,
                this: None,
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        let df_cc = emit_val(
            &mut m2,
            caller_entry,
            Op::DefineFunc {
                body: closure_callee,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let cl_cc = emit_val(&mut m2, caller_entry, Op::AllocClosure { func: df_cc });
        let _r2 = emit_val(
            &mut m2,
            caller_entry,
            Op::Call {
                callee: cl_cc,
                this: None,
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m2, caller_entry, Op::Return { value: Some(r1) });

        assert!(verify_module(&m2).is_ok());
        let report = inline_module(
            &mut m2,
            &InlinePolicy {
                max_callee_insts: 64,
                max_inlined_insts_per_caller: 512,
            },
        );
        assert_eq!(report.sites_inlined, 1, "{report:?}");
        assert_eq!(
            report.skips.get(&SkipReason::CalleeDefinesClosure),
            Some(&1),
            "25-hop Mov closure operand must still detect nested lexenv capture: {report:?}"
        );
        let _ = caller;
        assert!(verify_module(&m2).is_ok());
    }
}
