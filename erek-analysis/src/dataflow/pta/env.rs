//! Lexical-environment stack reconstruction and monotone closure-capture fixed point.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use erek_ir::query::{CarrierPolicy, peel_closure_func, peel_value};
use erek_ir::{EnvBase, FuncId, InstId, LexEnvKind, Module, Op, ValueDef, ValueId};

use crate::dataflow::heap::AllocSiteSet;
use crate::execution::{CancelToken, ExecutionError, check_cancel};

use super::scan::{ConstMethodRefMemo, closure_body};

/// The rung-2 answer to a lexical-environment query: the environment
/// objects a `GetLexVar`/`PutLexVar` at `level` may denote.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EnvAnswer {
    /// The `NewLexEnv`/`NewLexEnvWithName` sites (context-insensitive —
    /// recursion merges, documented).
    pub sites: AllocSiteSet,
    /// The access read past the known stack (or through an unknown
    /// entry): the answer is a lower bound.
    pub has_unknown: bool,
}

/// One lexical-environment stack entry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct EnvEntry {
    pub(super) sites: BTreeSet<InstId>,
    pub(super) unknown: bool,
}

/// Bounded top-aligned lexical-environment chain for one [`erek_ir::LexEnvKind`]
/// (`Plain` vs `Sendable`). `frames.last()` is `level = 0` (innermost top of
/// stack); `truncated_outer` records whether outer frames beyond `frames.len()`
/// may exist (depth cap overflow or `PopLexEnv` on an empty/uncertain stack).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct EnvChain {
    pub(super) frames: Vec<EnvEntry>,
    pub(super) truncated_outer: bool,
}

impl EnvChain {
    #[inline]
    pub(super) fn unknown() -> Self {
        Self {
            frames: Vec::new(),
            truncated_outer: true,
        }
    }

    #[inline]
    pub(super) fn at_level(&self, level: u16) -> Option<&EnvEntry> {
        let lvl = level as usize;
        if lvl < self.frames.len() {
            Some(&self.frames[self.frames.len() - 1 - lvl])
        } else {
            None
        }
    }

    pub(super) fn push_site(&mut self, site: InstId, max_depth: usize) {
        if max_depth == 0 {
            self.frames.clear();
            self.truncated_outer = true;
            return;
        }
        self.frames.push(EnvEntry {
            sites: BTreeSet::from([site]),
            unknown: false,
        });
        if self.frames.len() > max_depth {
            let overflow = self.frames.len() - max_depth;
            self.frames.drain(0..overflow);
            self.truncated_outer = true;
        }
    }

    pub(super) fn with_pushed_site(&self, site: InstId, max_depth: usize) -> Self {
        let mut out = self.clone();
        out.push_site(site, max_depth);
        out
    }

    pub(super) fn hopped(&self, level: u16) -> Self {
        let lvl = level as usize;
        if lvl == 0 {
            return self.clone();
        }
        if lvl >= self.frames.len() {
            return Self::unknown();
        }
        Self {
            frames: self.frames[..self.frames.len() - lvl].to_vec(),
            truncated_outer: self.truncated_outer,
        }
    }

    pub(super) fn pop_frame(&mut self) {
        match self.frames.pop() {
            None => self.truncated_outer = true,
            Some(popped) if popped.unknown => self.truncated_outer = true,
            Some(_) => {}
        }
    }

    /// Top-aligned monotone semilattice join (`self = self ⊔ other`), returning
    /// `true` iff `self` changed.
    pub(super) fn join_into(&mut self, other: &Self) -> bool {
        let joined = join_chains(self, other);
        if *self != joined {
            *self = joined;
            true
        } else {
            false
        }
    }
}

/// Dual lexical-environment stacks (`Plain` and `Sendable` never cross-pop).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct EnvState {
    pub(super) plain: EnvChain,
    pub(super) sendable: EnvChain,
}

impl EnvState {
    #[inline]
    pub(super) fn chain(&self, kind: erek_ir::LexEnvKind) -> Option<&EnvChain> {
        match kind {
            erek_ir::LexEnvKind::Plain => Some(&self.plain),
            erek_ir::LexEnvKind::Sendable => Some(&self.sendable),
            erek_ir::LexEnvKind::Patch => None,
        }
    }

    pub(super) fn join_into(&mut self, other: &Self) -> bool {
        let c1 = self.plain.join_into(&other.plain);
        let c2 = self.sendable.join_into(&other.sendable);
        c1 || c2
    }
}

/// Apply one instruction's lexical-environment transfer to `state`, returning
/// `true` iff `state` mutated. `Plain` (`newlexenv`/`newlexenvwithname`/
/// `poplexenv`) and `Sendable` (`callruntime.newsendableenv`) evolve on
/// separate stacks; `PopLexEnv` NEVER pops `Sendable`.
fn step_env_inst(op: &Op, iid: InstId, max_depth: usize, state: &mut EnvState) -> bool {
    match op {
        Op::NewLexEnv {
            parent: EnvBase::Current,
            kind: LexEnvKind::Sendable,
            ..
        } => {
            state.sendable.push_site(iid, max_depth);
            true
        }
        Op::NewLexEnv {
            parent: EnvBase::Current,
            ..
        }
        | Op::NewLexEnvWithName {
            parent: EnvBase::Current,
            ..
        } => {
            state.plain.push_site(iid, max_depth);
            true
        }
        Op::PopLexEnv => {
            state.plain.pop_frame();
            true
        }
        _ => false,
    }
}

/// Whether `val` (peeled with `policy`) wraps a
/// `DefineFunc { env: EnvBase::Value(_), .. }` closure whose captured
/// environment comes from an explicit SSA value rather than `EnvBase::Current`.
///
/// Callers must pass the exact [`CarrierPolicy`] used by the paired body
/// resolver ([`CarrierPolicy::MOVS`] for [`closure_body`],
/// [`CarrierPolicy::CALLABLE`] for [`peel_closure_func`]) so explicit-env
/// suppression and `capture_points` body resolution never diverge.
fn closure_uses_explicit_env_val(module: &Module, val: ValueId, policy: CarrierPolicy) -> bool {
    let root = peel_value(module, val, policy);
    let Some(ValueDef::Inst(iid)) = module.value(root).map(|v| v.def) else {
        return false;
    };
    matches!(
        module.inst(iid).map(|i| &i.op),
        Some(Op::DefineFunc {
            env: EnvBase::Value(_),
            ..
        })
    )
}

/// Precomputed CFG metadata for one function in `env_analysis`.
struct EnvFuncCfg {
    /// Reachable blocks in Reverse Post-Order starting at `f.blocks[0]`.
    rpo: Vec<erek_ir::BlockId>,
    /// Block → position in `rpo` (for reachable blocks owned by `f`).
    rpo_pos: HashMap<erek_ir::BlockId, usize>,
    /// Prebuilt dense exception-handler map when `has_lex_ops && !try_regions.is_empty()`.
    exc_map: Option<erek_ir::ExceptionHandlerMap>,
}

/// Outcome of `env_analysis` (including optional `step_budget` cutoff).
pub(super) struct EnvAnalysisOut {
    pub(super) env_stack_at: Vec<Arc<EnvState>>,
    pub(super) env_sites: Vec<bool>,
    pub(super) const_method_refs: ConstMethodRefMemo,
    pub(super) rounds: usize,
    pub(super) capped: bool,
}

/// The lexical-environment analysis: per-instruction dual environment stacks
/// (`Plain` + `Sendable`) plus the monotone capture fixed point, charged
/// against `step_budget`.
#[cfg(test)]
pub(super) fn env_analysis(
    module: &Module,
    max_depth: usize,
    step_budget: usize,
    steps: &mut usize,
) -> EnvAnalysisOut {
    try_env_analysis(module, max_depth, step_budget, None, steps)
        .unwrap_or_else(|e| unreachable!("uncancelled env_analysis returned {e}"))
}

/// Fallible lexical-environment analysis polling an optional [`CancelToken`].
pub(super) fn try_env_analysis(
    module: &Module,
    max_depth: usize,
    step_budget: usize,
    cancel: Option<&CancelToken>,
    steps: &mut usize,
) -> Result<EnvAnalysisOut, ExecutionError> {
    check_cancel(cancel)?;
    let mut env_sites = vec![false; module.insts.len()];
    let mut has_lex_ops = vec![false; module.functions.len()];
    let mut has_ssa_env = vec![false; module.functions.len()];
    let mut inst_reached = vec![false; module.insts.len()];
    let mut inst_owner: Vec<Option<usize>> = vec![None; module.insts.len()];
    let mut capture_points: BTreeMap<FuncId, BTreeSet<InstId>> = BTreeMap::new();
    let mut const_method_refs = ConstMethodRefMemo::default();
    let mut func_cfgs: Vec<EnvFuncCfg> = Vec::with_capacity(module.functions.len());

    for (fi, f) in module.functions.iter().enumerate() {
        if (fi & 63) == 0 {
            check_cancel(cancel)?;
        }
        let func = FuncId::new(fi as u32);
        if f.is_external || f.blocks.is_empty() {
            func_cfgs.push(EnvFuncCfg {
                rpo: Vec::new(),
                rpo_pos: HashMap::new(),
                exc_map: None,
            });
            continue;
        }
        let exc_map = (!f.try_regions.is_empty())
            .then(|| erek_ir::ExceptionHandlerMap::build(module, func))
            .flatten();
        let func_block_set: std::collections::HashSet<erek_ir::BlockId> =
            f.blocks.iter().copied().collect();

        // Iterative post-order DFS from `f.blocks[0]` over Normal edges +
        // `ExceptionHandlerMap` edges from protected blocks that contain at
        // least one non-phi `may_throw` instruction.
        let entry = f.blocks[0];
        let block_succs_aug = |b: erek_ir::BlockId| -> Vec<erek_ir::BlockId> {
            let mut out = Vec::new();
            let Some(bb) = module.block(b) else {
                return out;
            };
            if let Some(&last_iid) = bb.insts.last()
                && let Some(last_inst) = module.inst(last_iid)
            {
                for &t in &erek_ir::cfg::normal_succs(&last_inst.op) {
                    if func_block_set.contains(&t) && !out.contains(&t) {
                        out.push(t);
                    }
                }
            }
            if let Some(map) = &exc_map {
                for &h in map.throwing_handlers_of(b) {
                    if func_block_set.contains(&h) && !out.contains(&h) {
                        out.push(h);
                    }
                }
            }
            out
        };

        let mut visited = std::collections::HashSet::with_capacity(f.blocks.len());
        let mut post_order = Vec::with_capacity(f.blocks.len());
        visited.insert(entry);
        let mut dfs_stack: Vec<(erek_ir::BlockId, Vec<erek_ir::BlockId>, usize)> =
            vec![(entry, block_succs_aug(entry), 0)];
        while let Some((node, succs, idx)) = dfs_stack.last_mut() {
            if *idx < succs.len() {
                let s = succs[*idx];
                *idx += 1;
                if visited.insert(s) {
                    let next_succs = block_succs_aug(s);
                    dfs_stack.push((s, next_succs, 0));
                }
            } else {
                post_order.push(*node);
                dfs_stack.pop();
            }
        }
        post_order.reverse();
        let mut rpo_pos = HashMap::with_capacity(post_order.len());
        for (pos, &b) in post_order.iter().enumerate() {
            rpo_pos.insert(b, pos);
        }

        for &b in &f.blocks {
            let Some(bb) = module.block(b) else { continue };
            let b_reached = rpo_pos.contains_key(&b);
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if b_reached {
                    if let Some(slot) = inst_reached.get_mut(iid.index()) {
                        *slot = true;
                    }
                    if let Some(slot) = inst_owner.get_mut(iid.index()) {
                        *slot = Some(fi);
                    }
                }
                match &inst.op {
                    Op::NewLexEnv { parent, .. } | Op::NewLexEnvWithName { parent, .. } => {
                        if let Some(slot) = env_sites.get_mut(iid.index()) {
                            *slot = true;
                        }
                        has_lex_ops[fi] = true;
                        if matches!(parent, EnvBase::Value(_)) {
                            has_ssa_env[fi] = true;
                        }
                    }
                    Op::PopLexEnv => {
                        has_lex_ops[fi] = true;
                    }
                    Op::GetEnv { .. } => {
                        has_lex_ops[fi] = true;
                        has_ssa_env[fi] = true;
                    }
                    Op::GetLexVar {
                        env: EnvBase::Value(_),
                        ..
                    }
                    | Op::PutLexVar {
                        env: EnvBase::Value(_),
                        ..
                    } => {
                        has_lex_ops[fi] = true;
                        has_ssa_env[fi] = true;
                    }
                    Op::AllocClosure { func }
                    | Op::CreateGenerator { func }
                    | Op::CreateAsyncGenerator { func } => {
                        if !closure_uses_explicit_env_val(module, *func, CarrierPolicy::MOVS)
                            && let Some(body) = closure_body(module, *func)
                        {
                            capture_points.entry(body).or_default().insert(iid);
                        }
                    }
                    Op::DefineFunc { body, env, .. } => {
                        capture_points.entry(*body).or_default().insert(iid);
                        if matches!(env, EnvBase::Value(_)) {
                            has_lex_ops[fi] = true;
                            has_ssa_env[fi] = true;
                        }
                    }
                    Op::DefineMethod { func, .. } => {
                        if !closure_uses_explicit_env_val(module, *func, CarrierPolicy::CALLABLE)
                            && let Some(body) = peel_closure_func(module, *func)
                        {
                            capture_points.entry(body).or_default().insert(iid);
                        }
                    }
                    Op::DefineGetterSetterByValue { getter, setter, .. } => {
                        for &inner in [getter, setter] {
                            if !closure_uses_explicit_env_val(
                                module,
                                inner,
                                CarrierPolicy::CALLABLE,
                            ) && let Some(body) = peel_closure_func(module, inner)
                            {
                                capture_points.entry(body).or_default().insert(iid);
                            }
                        }
                    }
                    Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                        capture_points.entry(cls.ctor).or_default().insert(iid);
                        for &mfid in const_method_refs.get(module, cls.members) {
                            capture_points.entry(mfid).or_default().insert(iid);
                        }
                    }
                    Op::AllocObject { shape } => {
                        for &mfid in const_method_refs.get(module, *shape) {
                            capture_points.entry(mfid).or_default().insert(iid);
                        }
                    }
                    Op::AllocArray { shape: Some(shape) } => {
                        for &mfid in const_method_refs.get(module, *shape) {
                            capture_points.entry(mfid).or_default().insert(iid);
                        }
                    }
                    _ => {}
                }
            }
        }
        func_cfgs.push(EnvFuncCfg {
            rpo: post_order,
            rpo_pos: if has_lex_ops[fi] {
                rpo_pos
            } else {
                HashMap::new()
            },
            exc_map: if has_lex_ops[fi] { exc_map } else { None },
        });
    }

    let empty_state = Arc::new(EnvState::default());
    let mut func_stacks: Vec<Arc<EnvState>> = vec![Arc::clone(&empty_state); module.insts.len()];

    let lookup_val_chain = |val_env: &HashMap<ValueId, EnvChain>, v: ValueId| -> Option<EnvChain> {
        if let Some(c) = val_env.get(&v) {
            return Some(c.clone());
        }
        match module.value(v).map(|val| val.def) {
            Some(ValueDef::Inst(def_iid)) => match module.inst(def_iid).map(|i| &i.op) {
                Some(
                    Op::NewLexEnv { .. }
                    | Op::NewLexEnvWithName { .. }
                    | Op::GetEnv { .. }
                    | Op::Mov { .. }
                    | Op::Phi { .. },
                ) => None,
                _ => Some(EnvChain::unknown()),
            },
            _ => Some(EnvChain::unknown()),
        }
    };

    let join_val_chain =
        |val_env: &mut HashMap<ValueId, EnvChain>, dst: ValueId, incoming: &EnvChain| -> bool {
            match val_env.get_mut(&dst) {
                None => {
                    val_env.insert(dst, incoming.clone());
                    true
                }
                Some(cur) => cur.join_into(incoming),
            }
        };

    // Recompute one function's instruction stacks in `func_stacks` given its
    // entry capture state, returning `Ok(true)` if `step_budget` is exceeded
    // or `Err(ExecutionError::Cancelled)` if cancelled.
    let compute_func_stacks = |fi: usize,
                               entry_state: &EnvState,
                               func_stacks: &mut [Arc<EnvState>],
                               steps: &mut usize|
     -> Result<bool, ExecutionError> {
        check_cancel(cancel)?;
        let cfg = &func_cfgs[fi];
        if cfg.rpo.is_empty() {
            return Ok(false);
        }
        if !has_lex_ops[fi] {
            let entry_arc = if *entry_state == EnvState::default() {
                Arc::clone(&empty_state)
            } else {
                Arc::new(entry_state.clone())
            };
            for &b in &cfg.rpo {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    if module.inst(iid).is_some()
                        && let Some(slot) = func_stacks.get_mut(iid.index())
                    {
                        *slot = Arc::clone(&entry_arc);
                    }
                }
            }
            return Ok(false);
        }

        // Phase 1: RPO worklist seeding `entry_state` into `in_state[entry]`
        // (`cfg.rpo[0]`) BEFORE joining predecessor / pre-throw handler edges.
        let ssa_env = has_ssa_env[fi];
        let n_rpo = cfg.rpo.len();
        let mut in_state: Vec<Option<EnvState>> = vec![None; n_rpo];
        let mut val_env: HashMap<ValueId, EnvChain> = HashMap::new();
        in_state[0] = Some(entry_state.clone());
        let mut worklist: BTreeSet<usize> = BTreeSet::from([0]);

        let join_edge = |target: erek_ir::BlockId,
                         incoming: &EnvState,
                         in_state: &mut [Option<EnvState>],
                         worklist: &mut BTreeSet<usize>| {
            let Some(&pos) = cfg.rpo_pos.get(&target) else {
                return;
            };
            match &mut in_state[pos] {
                None => {
                    in_state[pos] = Some(incoming.clone());
                    worklist.insert(pos);
                }
                Some(cur) => {
                    if cur.join_into(incoming) {
                        worklist.insert(pos);
                    }
                }
            }
        };

        while let Some(rpo_idx) = worklist.pop_first() {
            check_cancel(cancel)?;
            if *steps >= step_budget {
                return Ok(true);
            }
            *steps = steps.saturating_add(1);
            let b = cfg.rpo[rpo_idx];
            let Some(bb) = module.block(b) else { continue };
            let Some(mut state) = in_state[rpo_idx].clone() else {
                continue;
            };
            let mut val_changed = false;
            let handlers = cfg
                .exc_map
                .as_ref()
                .map_or(&[][..], |map| map.handlers_of(b));
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if !handlers.is_empty() && !inst.op.is_phi() && inst.op.effects_in(module).may_throw
                {
                    for &h in handlers {
                        join_edge(h, &state, &mut in_state, &mut worklist);
                    }
                }
                step_env_inst(&inst.op, iid, max_depth, &mut state);
                if ssa_env && let Some(res) = inst.result {
                    match &inst.op {
                        Op::NewLexEnv { parent, kind, .. } => match *parent {
                            EnvBase::Current => {
                                if let Some(ch) = state.chain(*kind) {
                                    let next = ch.clone();
                                    val_changed |= join_val_chain(&mut val_env, res, &next);
                                }
                            }
                            EnvBase::Value(pv) => {
                                if let Some(base_ch) = lookup_val_chain(&val_env, pv) {
                                    let next = base_ch.with_pushed_site(iid, max_depth);
                                    val_changed |= join_val_chain(&mut val_env, res, &next);
                                }
                            }
                        },
                        Op::NewLexEnvWithName { parent, .. } => match *parent {
                            EnvBase::Current => {
                                let next = state.plain.clone();
                                val_changed |= join_val_chain(&mut val_env, res, &next);
                            }
                            EnvBase::Value(pv) => {
                                if let Some(base_ch) = lookup_val_chain(&val_env, pv) {
                                    let next = base_ch.with_pushed_site(iid, max_depth);
                                    val_changed |= join_val_chain(&mut val_env, res, &next);
                                }
                            }
                        },
                        Op::GetEnv { env, level } => match *env {
                            EnvBase::Current => {
                                let next = state.plain.hopped(*level);
                                val_changed |= join_val_chain(&mut val_env, res, &next);
                            }
                            EnvBase::Value(ev) => {
                                if let Some(base_ch) = lookup_val_chain(&val_env, ev) {
                                    let next = base_ch.hopped(*level);
                                    val_changed |= join_val_chain(&mut val_env, res, &next);
                                }
                            }
                        },
                        Op::Mov { src } => {
                            if let Some(src_ch) = lookup_val_chain(&val_env, *src) {
                                val_changed |= join_val_chain(&mut val_env, res, &src_ch);
                            }
                        }
                        Op::Phi { entries } => {
                            if entries.is_empty() {
                                val_changed |=
                                    join_val_chain(&mut val_env, res, &EnvChain::unknown());
                            } else {
                                for entry in entries {
                                    if let Some(inc_ch) = lookup_val_chain(&val_env, entry.value) {
                                        val_changed |= join_val_chain(&mut val_env, res, &inc_ch);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            if val_changed {
                for (pos, slot) in in_state.iter().enumerate() {
                    if slot.is_some() {
                        worklist.insert(pos);
                    }
                }
            }
            if let Some(&last_iid) = bb.insts.last()
                && let Some(last_inst) = module.inst(last_iid)
            {
                for &succ in &erek_ir::cfg::normal_succs(&last_inst.op) {
                    join_edge(succ, &state, &mut in_state, &mut worklist);
                }
            }
        }

        // Phase 2: materialize per-instruction `Arc<EnvState>` in ONE final pass.
        for (rpo_idx, &b) in cfg.rpo.iter().enumerate() {
            let Some(bb) = module.block(b) else { continue };
            let Some(mut state) = in_state[rpo_idx].clone() else {
                continue;
            };
            let mut cur_arc = if state == EnvState::default() {
                Arc::clone(&empty_state)
            } else {
                Arc::new(state.clone())
            };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Some(slot) = func_stacks.get_mut(iid.index()) {
                    if ssa_env {
                        match &inst.op {
                            Op::GetLexVar {
                                env: EnvBase::Value(ev),
                                kind,
                                ..
                            }
                            | Op::PutLexVar {
                                env: EnvBase::Value(ev),
                                kind,
                                ..
                            } => {
                                let ev_ch = lookup_val_chain(&val_env, *ev)
                                    .unwrap_or_else(EnvChain::unknown);
                                let overridden = match *kind {
                                    LexEnvKind::Sendable => EnvState {
                                        plain: state.plain.clone(),
                                        sendable: ev_ch,
                                    },
                                    LexEnvKind::Plain | LexEnvKind::Patch => EnvState {
                                        plain: ev_ch,
                                        sendable: state.sendable.clone(),
                                    },
                                };
                                *slot = Arc::new(overridden);
                            }
                            Op::DefineFunc {
                                env: EnvBase::Value(ev),
                                ..
                            } => {
                                let ev_ch = lookup_val_chain(&val_env, *ev)
                                    .unwrap_or_else(EnvChain::unknown);
                                *slot = Arc::new(EnvState {
                                    plain: ev_ch.clone(),
                                    sendable: ev_ch,
                                });
                            }
                            _ => {
                                *slot = Arc::clone(&cur_arc);
                            }
                        }
                    } else {
                        *slot = Arc::clone(&cur_arc);
                    }
                }
                if step_env_inst(&inst.op, iid, max_depth, &mut state) {
                    cur_arc = if state == EnvState::default() {
                        Arc::clone(&empty_state)
                    } else {
                        Arc::new(state.clone())
                    };
                }
            }
        }
        Ok(false)
    };

    // Monotone capture fixed point: functions with capture sites start at `⊥`
    // (`func_computed[fi] == false`) so unseeded outer closures never pollute
    // nested closures with a spurious empty stack before their own capture
    // arrives; `entry_stacks[body]` joins monotonically across rounds.
    let default_env = EnvState::default();
    let mut entry_stacks: BTreeMap<FuncId, EnvState> = BTreeMap::new();
    let mut func_computed = vec![false; module.functions.len()];
    let mut dirty_funcs = vec![false; module.functions.len()];
    let mut rounds = 0usize;
    loop {
        check_cancel(cancel)?;
        rounds += 1;
        if rounds == 1 {
            for (fi, &has_lex) in has_lex_ops.iter().enumerate() {
                if (fi & 63) == 0 {
                    check_cancel(cancel)?;
                }
                let fid = FuncId::new(fi as u32);
                if !capture_points.contains_key(&fid) {
                    func_computed[fi] = true;
                    if has_lex && compute_func_stacks(fi, &default_env, &mut func_stacks, steps)? {
                        return Ok(EnvAnalysisOut {
                            env_stack_at: func_stacks,
                            env_sites,
                            const_method_refs,
                            rounds,
                            capped: true,
                        });
                    }
                }
            }
        } else {
            for (fi, dirty) in dirty_funcs.iter_mut().enumerate() {
                if *dirty {
                    *dirty = false;
                    func_computed[fi] = true;
                    let func = FuncId::new(fi as u32);
                    let entry = entry_stacks.get(&func).unwrap_or(&default_env);
                    if compute_func_stacks(fi, entry, &mut func_stacks, steps)? {
                        return Ok(EnvAnalysisOut {
                            env_stack_at: func_stacks,
                            env_sites,
                            const_method_refs,
                            rounds,
                            capped: true,
                        });
                    }
                }
            }
        }

        let mut changed = false;
        for (&body, points) in &capture_points {
            let mut round_chain: Option<EnvState> = None;
            for &p in points {
                if inst_reached.get(p.index()).copied().unwrap_or(false)
                    && inst_owner
                        .get(p.index())
                        .copied()
                        .flatten()
                        .is_some_and(|owner_fi| func_computed[owner_fi])
                    && let Some(stack) = func_stacks.get(p.index())
                {
                    check_cancel(cancel)?;
                    if *steps >= step_budget {
                        return Ok(EnvAnalysisOut {
                            env_stack_at: func_stacks,
                            env_sites,
                            const_method_refs,
                            rounds,
                            capped: true,
                        });
                    }
                    *steps = steps.saturating_add(1);
                    match &mut round_chain {
                        None => round_chain = Some((**stack).clone()),
                        Some(cur) => {
                            let _ = cur.join_into(stack);
                        }
                    }
                }
            }
            let Some(candidate) = round_chain else {
                continue;
            };
            let advanced = match entry_stacks.get_mut(&body) {
                None => {
                    entry_stacks.insert(body, candidate);
                    true
                }
                Some(prev) => prev.join_into(&candidate),
            };
            if advanced {
                changed = true;
                if let Some(slot) = dirty_funcs.get_mut(body.index()) {
                    *slot = true;
                }
            }
        }
        if !changed {
            // Seed any remaining unreached/isolated self-capturing closure components
            // at `default_env` so their own internal `NewLexEnv`/`PopLexEnv` ops run.
            let mut seeded_uncomputed = false;
            for (fi, computed) in func_computed.iter().enumerate() {
                if !*computed {
                    let fid = FuncId::new(fi as u32);
                    entry_stacks.entry(fid).or_default();
                    dirty_funcs[fi] = true;
                    seeded_uncomputed = true;
                }
            }
            if !seeded_uncomputed {
                check_cancel(cancel)?;
                return Ok(EnvAnalysisOut {
                    env_stack_at: func_stacks,
                    env_sites,
                    const_method_refs,
                    rounds,
                    capped: false,
                });
            }
        }
    }
}

/// Top-aligned join of two environment chains (`level = 0` is the innermost top
/// `frames[len - 1]`). Positions present on only one side become `unknown = true`
/// while retaining known sites; `truncated_outer` joins disjunctively.
pub(super) fn join_chains(a: &EnvChain, b: &EnvChain) -> EnvChain {
    let len = a.frames.len().max(b.frames.len());
    let mut frames = Vec::with_capacity(len);
    for rev_pos in (0..len).rev() {
        let level = rev_pos as u16;
        match (a.at_level(level), b.at_level(level)) {
            (Some(x), Some(y)) => frames.push(EnvEntry {
                sites: x.sites.union(&y.sites).copied().collect(),
                unknown: x.unknown || y.unknown,
            }),
            (Some(x), None) | (None, Some(x)) => frames.push(EnvEntry {
                sites: x.sites.clone(),
                unknown: true,
            }),
            (None, None) => unreachable!(),
        }
    }
    EnvChain {
        frames,
        truncated_outer: a.truncated_outer || b.truncated_outer,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::callgraph::CallGraph;
    use crate::dataflow::pta::{PtaConfig, Rung2AliasOracle, analyze};
    use crate::testutil::{
        add_func_named, add_param, alloc_object, emit, emit_void, entry_of, mk_module,
    };
    use erek_ir::module::ClassData;
    use erek_ir::{CallKind, ClassId, Const, FunctionKind, Modifiers, verify_module};

    fn inst_of(m: &Module, v: ValueId) -> InstId {
        match m.value(v).unwrap().def {
            ValueDef::Inst(iid) => iid,
            other => panic!("expected ValueDef::Inst, got {other:?}"),
        }
    }

    fn add_static_fn(
        m: &mut Module,
        name: &str,
        kind: FunctionKind,
        formals: u16,
    ) -> (FuncId, Vec<ValueId>) {
        let f = add_func_named(m, name);
        let fd = m.func_mut(f).unwrap();
        fd.kind = kind;
        fd.modifiers = Modifiers::STATIC;
        let mut params = Vec::new();
        for i in 0..(3 + formals) {
            params.push(add_param(m, f, i));
        }
        (f, params)
    }

    #[test]
    fn checkcast_wrapped_explicit_env_define_func_is_not_polluted_at_define_method_or_getter() {
        let mut m = mk_module();
        let cls_sym = m.sym.intern("Lpkg/CallableCast;");
        let cls_id = ClassId::new(m.classes.len() as u32);
        m.classes.push(ClassData::new(cls_sym, cls_sym));

        let (main, _) = add_static_fn(&mut m, "func_main_0", FunctionKind::Function, 0);
        let (method_body, _) = add_static_fn(&mut m, "explicit_method", FunctionKind::Function, 0);
        let (getter_body, _) = add_static_fn(&mut m, "explicit_getter", FunctionKind::Getter, 0);

        let b_main = entry_of(&m, main);

        // 1. Explicit lexical environment holding `explicit_obj` in slot 0.
        let explicit_env = emit(
            &mut m,
            b_main,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let explicit_env_iid = inst_of(&m, explicit_env);
        let explicit_obj = alloc_object(&mut m, b_main);
        let explicit_obj_iid = inst_of(&m, explicit_obj);
        emit_void(
            &mut m,
            b_main,
            Op::PutLexVar {
                env: EnvBase::Value(explicit_env),
                level: 0,
                slot: 0,
                value: explicit_obj,
                kind: LexEnvKind::Plain,
            },
        );

        // 2. Push a distinct current lexical environment onto `EnvBase::Current`
        //    holding `polluted_obj` in slot 0 before `DefineMethod` / `DefineGetterSetterByValue`.
        let _outer_cur_env = emit(
            &mut m,
            b_main,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let polluted_obj = alloc_object(&mut m, b_main);
        emit_void(
            &mut m,
            b_main,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: polluted_obj,
                kind: LexEnvKind::Plain,
            },
        );

        let target_obj = alloc_object(&mut m, b_main);

        // 3a. `DefineFunc { env: EnvBase::Value(explicit_env) }` -> `AllocClosure` ->
        //     `CheckCast` -> `DefineMethod`, then invoke `target_obj.m()`.
        let def_method_fn = emit(
            &mut m,
            b_main,
            Op::DefineFunc {
                env: EnvBase::Value(explicit_env),
                body: method_body,
                captures: Vec::new(),
                length: 0,
            },
        );
        let clos_method = emit(
            &mut m,
            b_main,
            Op::AllocClosure {
                func: def_method_fn,
            },
        );
        let cast_method = emit(
            &mut m,
            b_main,
            Op::CheckCast {
                val: clos_method,
                target: cls_id,
                non_null: false,
            },
        );
        let m_sym = m.sym.intern("m");
        let _ = emit(
            &mut m,
            b_main,
            Op::DefineMethod {
                object: target_obj,
                name: m_sym,
                func: cast_method,
                length: 0,
            },
        );
        let loaded_m = emit(
            &mut m,
            b_main,
            Op::LoadProp {
                object: target_obj,
                name: m_sym,
            },
        );
        let call_m = emit(
            &mut m,
            b_main,
            Op::Call {
                callee: loaded_m,
                this: Some(target_obj),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );

        // 3b. `DefineFunc { env: EnvBase::Value(explicit_env) }` -> `CheckCast` ->
        //     `DefineGetterSetterByValue`, then read `target_obj.g`.
        let def_getter_fn = emit(
            &mut m,
            b_main,
            Op::DefineFunc {
                env: EnvBase::Value(explicit_env),
                body: getter_body,
                captures: Vec::new(),
                length: 0,
            },
        );
        let cast_getter = emit(
            &mut m,
            b_main,
            Op::CheckCast {
                val: def_getter_fn,
                target: cls_id,
                non_null: false,
            },
        );
        let g_sym = m.sym.intern("g");
        let g_cid = m.consts.intern(Const::String(g_sym));
        let g_key = emit(&mut m, b_main, Op::LoadConst(g_cid));
        let undef_cid = m.consts.intern(Const::Undefined);
        let undef_val = emit(&mut m, b_main, Op::LoadConst(undef_cid));
        let false_cid = m.consts.intern(Const::Bool(false));
        let false_val = emit(&mut m, b_main, Op::LoadConst(false_cid));
        let _ = emit(
            &mut m,
            b_main,
            Op::DefineGetterSetterByValue {
                obj: target_obj,
                key: g_key,
                getter: cast_getter,
                setter: undef_val,
                set_name: false_val,
            },
        );
        let read_g = emit(
            &mut m,
            b_main,
            Op::LoadProp {
                object: target_obj,
                name: g_sym,
            },
        );
        emit_void(
            &mut m,
            b_main,
            Op::Return {
                value: Some(call_m),
            },
        );

        // Bodies read slot 0 from their captured lexical environment.
        let b_method = entry_of(&m, method_body);
        let method_lex_read = emit(
            &mut m,
            b_method,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let method_lex_iid = inst_of(&m, method_lex_read);
        emit_void(
            &mut m,
            b_method,
            Op::Return {
                value: Some(method_lex_read),
            },
        );

        let b_getter = entry_of(&m, getter_body);
        let getter_lex_read = emit(
            &mut m,
            b_getter,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let getter_lex_iid = inst_of(&m, getter_lex_read);
        emit_void(
            &mut m,
            b_getter,
            Op::Return {
                value: Some(getter_lex_read),
            },
        );

        let report = verify_module(&m);
        assert!(
            report.is_ok(),
            "test module must pass verify_module: {:?}",
            report.errors
        );

        let base = CallGraph::build(&m);
        let out = analyze(&m, &base, &PtaConfig::default());
        let crate::dataflow::pta::PtaParts {
            graph: _,
            tables,
            stats,
        } = out.into_parts();
        let oracle = Rung2AliasOracle::new(&m, tables, stats);

        for (label, lex_iid, val, use_iid) in [
            (
                "DefineMethod",
                method_lex_iid,
                method_lex_read,
                method_lex_iid,
            ),
            (
                "DefineMethod call return",
                method_lex_iid,
                call_m,
                inst_of(&m, read_g),
            ),
            (
                "DefineGetterSetterByValue",
                getter_lex_iid,
                getter_lex_read,
                getter_lex_iid,
            ),
            (
                "DefineGetterSetterByValue prop load",
                getter_lex_iid,
                read_g,
                inst_of(&m, read_g),
            ),
        ] {
            let env_ans = oracle.lex_env_at(lex_iid, 0);
            assert!(
                !env_ans.has_unknown,
                "{label}: explicit-env closure must not join unequal-depth outer env"
            );
            assert_eq!(
                env_ans.sites,
                AllocSiteSet::one(explicit_env_iid),
                "{label}: explicit-env closure must see ONLY explicit_env, never outer_cur_env"
            );

            let val_ans = oracle.query(val, use_iid);
            assert!(!val_ans.has_unknown, "{label}: value query must be exact");
            assert_eq!(
                val_ans.sites,
                AllocSiteSet::one(explicit_obj_iid),
                "{label}: value read must resolve ONLY to explicit_obj, never polluted_obj"
            );
        }
    }
}
