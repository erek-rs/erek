//! Intraprocedural sparse next-relevant propagation (`SparseDroid`, ASE'19
//! Theorem 1) with `(FuncId, u32)` fact-class memoization (`#99`).

use std::collections::HashMap;

use erek_ir::{FuncId, InstId, Module};

use crate::execution::ExecutionError;

use super::solver::{DetHashMap, Supergraph};
use super::{FactId, IfdsProblem};

/// Compact arena slice handle for cached next-relevant target instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct JumpSpan {
    start: u32,
    len: u32,
}

impl JumpSpan {
    pub(super) const EMPTY: Self = Self { start: 0, len: 0 };
    pub(super) const SELF: Self = Self {
        start: u32::MAX,
        len: 1,
    };

    #[inline]
    pub(super) const fn len(self) -> usize {
        self.len as usize
    }
}

/// Memoized iterative intraprocedural next-relevant CFG resolver (`#99`).
pub(super) struct SparseJumpCache {
    enabled: bool,
    /// Lookup-only randomized SipHash interner mapping client `u64` relevance-class
    /// tokens from [`IfdsProblem::sparse_fact_class`] onto dense `u32` IDs (`N20`).
    class_intern: HashMap<u64, u32>,
    fact_class_memo: DetHashMap<(FuncId, u32), Option<u32>>,
    at_by_class: DetHashMap<(InstId, u32), JumpSpan>,
    at_by_fact: DetHashMap<(InstId, u32), JumpSpan>,
    after_by_class: DetHashMap<(InstId, u32), JumpSpan>,
    after_by_fact: DetHashMap<(InstId, u32), JumpSpan>,
    arena: Vec<InstId>,
    visited_gen: Vec<u32>,
    cur_gen: u32,
    stack: Vec<InstId>,
    hits: Vec<InstId>,
    bypassed_calls: Vec<u64>,
}

impl SparseJumpCache {
    pub(super) fn new(enabled: bool) -> Self {
        Self {
            enabled,
            class_intern: HashMap::new(),
            fact_class_memo: DetHashMap::default(),
            at_by_class: DetHashMap::default(),
            at_by_fact: DetHashMap::default(),
            after_by_class: DetHashMap::default(),
            after_by_fact: DetHashMap::default(),
            arena: Vec::new(),
            visited_gen: Vec::new(),
            cur_gen: 0,
            stack: Vec::new(),
            hits: Vec::new(),
            bypassed_calls: Vec::new(),
        }
    }

    #[inline]
    fn mark_bypassed_call(&mut self, inst: InstId) {
        let idx = inst.index();
        let wi = idx >> 6;
        if wi >= self.bypassed_calls.len() {
            self.bypassed_calls.resize(wi + 1, 0);
        }
        self.bypassed_calls[wi] |= 1u64 << (idx & 63);
    }

    #[inline]
    pub(super) fn into_bypassed_calls(self) -> Box<[u64]> {
        self.bypassed_calls.into_boxed_slice()
    }

    #[inline]
    fn fact_class_of<P: IfdsProblem>(
        &mut self,
        module: &Module,
        problem: &P,
        func: FuncId,
        fact_id: FactId,
        fact: &P::Fact,
    ) -> Option<u32> {
        if let Some(&cached) = self.fact_class_memo.get(&(func, fact_id.0)) {
            return cached;
        }
        let computed = problem
            .sparse_fact_class(module, func, fact_id, fact)
            .and_then(|raw_class| {
                if let Some(&id) = self.class_intern.get(&raw_class) {
                    return Some(id);
                }
                let next = u32::try_from(self.class_intern.len()).ok()?;
                self.class_intern.insert(raw_class, next);
                Some(next)
            });
        self.fact_class_memo.insert((func, fact_id.0), computed);
        computed
    }

    #[inline(always)]
    pub(super) const fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[inline(always)]
    pub(super) fn target_at(&self, span: JumpSpan, self_inst: InstId, idx: usize) -> InstId {
        if span.start == u32::MAX {
            self_inst
        } else {
            self.arena[span.start as usize + idx]
        }
    }

    #[inline]
    fn bump_gen(&mut self, needed_slots: usize) -> u32 {
        if self.visited_gen.len() < needed_slots {
            self.visited_gen.resize(needed_slots, 0);
        }
        if self.cur_gen == u32::MAX {
            self.visited_gen.fill(0);
            self.cur_gen = 1;
        } else {
            self.cur_gen += 1;
        }
        self.cur_gen
    }

    /// Resolve the first relevant/exit instructions in `func` reachable starting
    /// **at** `start_inst` (returning [`JumpSpan::SELF`] when `start_inst` itself
    /// is an exit or relevant for `fact`).
    #[expect(
        clippy::too_many_arguments,
        reason = "borrows disjoint solver fields without cloning client facts"
    )]
    pub(super) fn try_resolve_at<P: IfdsProblem>(
        &mut self,
        graph: &mut Supergraph<'_, '_>,
        module: &Module,
        problem: &P,
        func: FuncId,
        start_inst: InstId,
        fact_id: FactId,
        fact: &P::Fact,
    ) -> Result<JumpSpan, ExecutionError> {
        let Some(fg) = graph.ensure_func(func) else {
            return Ok(JumpSpan::SELF);
        };
        let Some(start_slot) = fg.local_slot(start_inst) else {
            return Ok(JumpSpan::SELF);
        };
        if fg.slot_is_exit(start_slot) {
            return Ok(JumpSpan::SELF);
        }
        let start_is_call = fg.slot_is_call(start_slot);
        let cls_opt = self.fact_class_of(module, problem, func, fact_id, fact);
        if let Some(cls) = cls_opt {
            if let Some(&span) = self.at_by_class.get(&(start_inst, cls)) {
                return Ok(span);
            }
        } else if let Some(&span) = self.at_by_fact.get(&(start_inst, fact_id.0)) {
            return Ok(span);
        }

        if problem.is_sparse_relevant(module, func, start_inst, fact_id, fact) {
            let span = JumpSpan::SELF;
            if let Some(cls) = cls_opt {
                self.at_by_class.insert((start_inst, cls), span);
            } else {
                self.at_by_fact.insert((start_inst, fact_id.0), span);
            }
            return Ok(span);
        }
        if start_is_call {
            self.mark_bypassed_call(start_inst);
        }

        // `start_inst` is irrelevant -> its `at` targets equal its `after` targets.
        let cached_after = match cls_opt {
            Some(cls) => self.after_by_class.get(&(start_inst, cls)).copied(),
            None => self.after_by_fact.get(&(start_inst, fact_id.0)).copied(),
        };
        let span = match cached_after {
            Some(s) => s,
            None => self.try_search_after_span(
                fg, module, problem, func, start_inst, start_slot, fact_id, fact,
            )?,
        };
        if let Some(cls) = cls_opt {
            self.after_by_class.insert((start_inst, cls), span);
            self.at_by_class.insert((start_inst, cls), span);
        } else {
            self.after_by_fact.insert((start_inst, fact_id.0), span);
            self.at_by_fact.insert((start_inst, fact_id.0), span);
        }
        Ok(span)
    }

    /// Resolve the first relevant/exit instructions in `func` reachable strictly
    /// **after** stepping across an already-verified irrelevant `origin_inst`.
    #[expect(
        clippy::too_many_arguments,
        reason = "borrows disjoint solver fields without cloning client facts"
    )]
    pub(super) fn try_resolve_after_irrelevant<P: IfdsProblem>(
        &mut self,
        graph: &mut Supergraph<'_, '_>,
        module: &Module,
        problem: &P,
        func: FuncId,
        origin_inst: InstId,
        fact_id: FactId,
        fact: &P::Fact,
    ) -> Result<JumpSpan, ExecutionError> {
        let cls_opt = self.fact_class_of(module, problem, func, fact_id, fact);
        if let Some(cls) = cls_opt {
            if let Some(&span) = self.after_by_class.get(&(origin_inst, cls)) {
                return Ok(span);
            }
        } else if let Some(&span) = self.after_by_fact.get(&(origin_inst, fact_id.0)) {
            return Ok(span);
        }

        let Some(fg) = graph.ensure_func(func) else {
            return Ok(JumpSpan::EMPTY);
        };
        let Some(origin_slot) = fg.local_slot(origin_inst) else {
            return Ok(JumpSpan::EMPTY);
        };

        let span = self.try_search_after_span(
            fg,
            module,
            problem,
            func,
            origin_inst,
            origin_slot,
            fact_id,
            fact,
        )?;
        if let Some(cls) = cls_opt {
            self.after_by_class.insert((origin_inst, cls), span);
            self.at_by_class.insert((origin_inst, cls), span);
        } else {
            self.after_by_fact.insert((origin_inst, fact_id.0), span);
            self.at_by_fact.insert((origin_inst, fact_id.0), span);
        }
        Ok(span)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "iterative workstack search over FuncSupergraph"
    )]
    fn try_search_after_span<P: IfdsProblem>(
        &mut self,
        fg: &super::solver::FuncSupergraph,
        module: &Module,
        problem: &P,
        func: FuncId,
        origin_inst: InstId,
        origin_slot: usize,
        fact_id: FactId,
        fact: &P::Fact,
    ) -> Result<JumpSpan, ExecutionError> {
        if fg.slot_is_call(origin_slot) {
            self.mark_bypassed_call(origin_inst);
        }
        let stamp = self.bump_gen(fg.slot_len());
        self.visited_gen[origin_slot] = stamp;
        self.stack.clear();
        self.hits.clear();
        self.stack.extend_from_slice(fg.succs_of_slot(origin_slot));

        while let Some(u) = self.stack.pop() {
            let Some(slot) = fg.local_slot(u) else {
                continue;
            };
            if self.visited_gen[slot] == stamp {
                continue;
            }
            self.visited_gen[slot] = stamp;
            if fg.slot_is_exit(slot) || problem.is_sparse_relevant(module, func, u, fact_id, fact) {
                self.hits.push(u);
            } else {
                if fg.slot_is_call(slot) {
                    self.mark_bypassed_call(u);
                }
                self.stack.extend_from_slice(fg.succs_of_slot(slot));
            }
        }

        if self.hits.is_empty() {
            return Ok(JumpSpan::EMPTY);
        }
        if self.hits.len() > 1 {
            self.hits.sort_unstable();
        }
        let start = u32::try_from(self.arena.len())
            .ok()
            .filter(|&s| s < u32::MAX)
            .ok_or_else(|| ExecutionError::ResourceLimit {
                stage: "ifds",
                detail: format!("SparseJumpCache arena overflow ({})", self.arena.len()),
            })?;
        let len = u32::try_from(self.hits.len()).map_err(|_| ExecutionError::ResourceLimit {
            stage: "ifds",
            detail: format!("SparseJumpCache hit span overflow ({})", self.hits.len()),
        })?;
        if u64::from(start) + u64::from(len) > u64::from(u32::MAX) {
            return Err(ExecutionError::ResourceLimit {
                stage: "ifds",
                detail: format!("SparseJumpCache arena overflow ({start} + {len})"),
            });
        }
        self.arena.extend_from_slice(&self.hits);
        Ok(JumpSpan { start, len })
    }
}
