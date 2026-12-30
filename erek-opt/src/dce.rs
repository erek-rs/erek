//! Aggressive Dead Code Elimination ([`Adce`]) and CFG simplification
//! ([`CfgSimplify`]) (`ADR-19`, `T3`, `T5`, `N11`, `N20`, `N23`, `N27`,
//! `N48`, `N50`, `X5`, `V4`, `#100`, `#107`).
//!
//! # [`Adce`] — Effects-Derived Dead-Code, `frame_init_consts` & `DebugData` Sweep
//!
//! [`Adce`] marks essential roots (terminators plus instructions with
//! non-removable effects), propagates liveness backward over SSA use-def edges
//! on an explicit workqueue, and sweeps dead instructions, unused
//! [`erek_ir::FunctionData::frame_init_consts`], and stale
//! [`erek_ir::DebugData`] instruction rows (`line_table`, `column_table`, and
//! binary-searched `local_names` [`erek_ir::LocalScope`] extents).
//!
//! ## Essentiality is Derived, Never Hand-Listed (`T3`, `N48`, `N50`, `R2-D2`)
//!
//! Observable load and guard forms ([`erek_ir::Op::GetIterator`],
//! [`erek_ir::Op::GetAsyncIterator`], [`erek_ir::Op::LoadProp`],
//! [`erek_ir::Op::LoadPrivate`], [`erek_ir::Op::TestPrivate`],
//! [`erek_ir::Op::AllocRegExp`], [`erek_ir::Op::TryGetGlobal`],
//! [`erek_ir::Op::LoadSuper`], untyped coercing arithmetic, and zero-divisor
//! static integer divisions) invoke user getters, check private brands, or
//! throw runtime exceptions even when their SSA result is unused. Rather than
//! duplicating an opcode allowlist in `erek-opt`, essentiality derives solely
//! from [`erek_ir::Op::is_terminator`], [`erek_ir::Op::effects_in`], and
//! [`erek_ir::Effects::is_removable_if_unused`].
//!
//! # [`CfgSimplify`] — Exception-Sound `O(B + I)` CFG Contraction
//!
//! [`CfgSimplify`] simplifies control flow while preserving exception-dispatch
//! semantics (`T5`, `N11`, `#100`, `X5`):
//!
//! 1. **Non-throwing `Exceptional`-edge pruning (`#100`, `X5`)**: drops stale
//!    [`erek_ir::EdgeKind::Exceptional`] predecessor edges and matching
//!    catch-header [`erek_ir::Op::Phi`] inputs whenever a protected block no
//!    longer throws ([`erek_ir::ExceptionHandlerMap::block_may_throw`], e.g.
//!    after static non-zero division folding), retaining lexical
//!    [`erek_ir::TryRegion::protected`] coverage for live blocks, collapsing
//!    reduced single-input phis without widening [`erek_ir::Ty`] proofs, and
//!    pruning empty `TryRegion`s once [`erek_ir::ValueDef::ExceptionParam`]
//!    values are unused.
//! 2. **Uniform-target [`erek_ir::Op::Switch`] collapse (`#107`)**: rewrites
//!    `Op::Switch` terminators whose deduplicated [`erek_ir::normal_succs`] set
//!    has length `1` into [`erek_ir::Op::Branch`].
//! 3. **`O(B + I)` union-find chain contraction (`ADR-19`, `R3-A1`, `N27`)**:
//!    identifies maximal single-predecessor/single-successor block chains
//!    (`A -> B -> C -> ...`) with identical `TryRegion` membership, matching
//!    throwing status, and agreeing catch-handler phi inputs via
//!    [`erek_ir::ExceptionHandlerMap`], compresses chain leaders
//!    (`redirect_to_head`), substitutes single-input successor phis rather than
//!    re-keying onto zero-predecessor entry blocks (`N27`), and splices
//!    instructions in linear time.
//! 4. **Empty-jump threading (`V4`) & unreachable-block sweep (`N11`)**:
//!    threads predecessors around empty [`erek_ir::Op::Branch`]-only blocks
//!    (refusing to merge converging edges carrying distinct [`erek_ir::Op::Phi`]
//!    values, `V4`), removes blocks unreachable over `Normal` + throwing
//!    `Exceptional` edges, rebuilds 1-to-1 predecessors and phi entries, and
//!    prunes [`erek_ir::DebugData`].

use std::collections::{HashMap, VecDeque};

use erek_ir::collections::{DetHashMap, DetHashSet};
use erek_ir::{
    BlockId, Edge, EdgeKind, ExceptionHandlerMap, FuncId, InstId, Module, Op, PhiInput, ValueDef,
    ValueId, normal_succs,
};

use crate::const_eval::{
    DebugPruneScratch, block_phis, compatible_subst_ty, fold_terminator_to_jump,
    prune_func_debug_data_with_scratch, replace_uses_map_in_func, resolve_subst,
};
use crate::{
    FuncPass, clear_det_map_for_len, clear_det_set_for_len, clear_or_reset_deque,
    clear_or_reset_map, clear_or_reset_set, clear_or_reset_std_map, clear_or_reset_vec,
    clear_std_map_for_len,
};

const NO_BLOCK_IDX: u32 = u32::MAX;

// ─── ADCE ────────────────────────────────────────────────────────────────────

/// Reusable deterministic tables and buffers for [`Adce`] (`N20`).
#[derive(Debug, Default)]
pub(crate) struct AdceScratch {
    blocks_buf: Vec<BlockId>,
    pub(crate) all_insts: Vec<(BlockId, InstId)>,
    keep_insts_buf: Vec<InstId>,
    pub(crate) live: DetHashSet<InstId>,
    worklist: VecDeque<InstId>,
    pub(crate) def_inst: DetHashMap<ValueId, InstId>,
    live_const_uses: DetHashSet<ValueId>,
}

impl AdceScratch {
    pub(crate) fn trim(&mut self) {
        clear_or_reset_vec(&mut self.blocks_buf);
        clear_or_reset_vec(&mut self.all_insts);
        clear_or_reset_vec(&mut self.keep_insts_buf);
        clear_or_reset_set(&mut self.live);
        clear_or_reset_deque(&mut self.worklist);
        clear_or_reset_map(&mut self.def_inst);
        clear_or_reset_set(&mut self.live_const_uses);
    }

    #[cfg(test)]
    pub(crate) fn max_capacity(&self) -> usize {
        [
            self.blocks_buf.capacity(),
            self.all_insts.capacity(),
            self.keep_insts_buf.capacity(),
            self.live.capacity(),
            self.worklist.capacity(),
            self.def_inst.capacity(),
            self.live_const_uses.capacity(),
        ]
        .into_iter()
        .max()
        .unwrap_or(0)
    }
}

/// The ADCE pass.
pub struct Adce;

impl FuncPass for Adce {
    fn run(&self, module: &mut Module, func: FuncId) -> bool {
        let mut scratch = AdceScratch::default();
        let mut debug_scratch = DebugPruneScratch::default();
        self.run_with_scratch(module, func, &mut scratch, &mut debug_scratch)
    }
}

impl Adce {
    pub(crate) fn run_with_scratch(
        &self,
        module: &mut Module,
        func: FuncId,
        scratch: &mut AdceScratch,
        debug_scratch: &mut DebugPruneScratch,
    ) -> bool {
        let Some(func_data) = module.func(func) else {
            return false;
        };
        scratch.blocks_buf.clear();
        scratch.blocks_buf.extend_from_slice(&func_data.blocks);

        // Collect all instructions.
        scratch.all_insts.clear();
        for &bb in &scratch.blocks_buf {
            let Some(block) = module.block(bb) else {
                continue;
            };
            for &i in &block.insts {
                scratch.all_insts.push((bb, i));
            }
        }

        // Mark essential (side-effecting) instructions.
        let n_insts = scratch.all_insts.len();
        clear_det_set_for_len(&mut scratch.live, n_insts);
        scratch.worklist.clear();

        for &(_bb, inst_id) in &scratch.all_insts {
            let Some(inst) = module.inst(inst_id) else {
                continue;
            };
            if is_essential(module, &inst.op) {
                scratch.live.insert(inst_id);
                scratch.worklist.push_back(inst_id);
            }
        }

        // Build Value → defining Inst map.
        clear_det_map_for_len(&mut scratch.def_inst, n_insts);
        for &(_bb, inst_id) in &scratch.all_insts {
            let Some(inst) = module.inst(inst_id) else {
                continue;
            };
            if let Some(result) = inst.result
                && matches!(module.value(result).map(|v| v.def), Some(ValueDef::Inst(_)))
            {
                scratch.def_inst.insert(result, inst_id);
            }
        }

        // Propagate: if inst is live, its operands' defining insts are live (`R3-A5`).
        while let Some(inst_id) = scratch.worklist.pop_front() {
            let Some(inst) = module.inst(inst_id) else {
                continue;
            };
            let def_inst = &scratch.def_inst;
            let live = &mut scratch.live;
            let worklist = &mut scratch.worklist;
            inst.op.for_each_operand(|val| {
                if let Some(&def) = def_inst.get(&val)
                    && live.insert(def)
                {
                    worklist.push_back(def);
                }
            });
        }

        // Sweep: remove dead instructions without allocating on unchanged blocks.
        let mut changed = false;
        clear_det_set_for_len(&mut scratch.live_const_uses, n_insts);
        for &bb in &scratch.blocks_buf {
            let Some(block) = module.block(bb) else {
                continue;
            };
            let old_len = block.insts.len();
            scratch.keep_insts_buf.clear();
            for &iid in &block.insts {
                if scratch.live.contains(&iid) {
                    scratch.keep_insts_buf.push(iid);
                    if let Some(inst) = module.inst(iid) {
                        let live_const_uses = &mut scratch.live_const_uses;
                        inst.op.for_each_operand(|val| {
                            live_const_uses.insert(val);
                        });
                    }
                }
            }
            if scratch.keep_insts_buf.len() != old_len {
                changed = true;
                if let Some(block) = module.block_mut(bb) {
                    block.insts.clear();
                    block.insts.extend_from_slice(&scratch.keep_insts_buf);
                }
            }
        }

        // Sweep unused frame-initial constants owned by this function (#30).
        if let Some(func_data) = module.func_mut(func) {
            let old_consts = func_data.frame_init_consts.len();
            let live_const_uses = &scratch.live_const_uses;
            func_data
                .frame_init_consts
                .retain(|v| live_const_uses.contains(v));
            if func_data.frame_init_consts.len() != old_consts {
                changed = true;
            }
        }

        // Sweep dead or foreign InstIds from DebugData (`DebugInstNotInFunc`).
        changed |= prune_func_debug_data_with_scratch(module, func, debug_scratch);

        changed
    }
}

/// An instruction is essential if it is a terminator or its context-refined
/// effects forbid dead-result removal (`T3`, `R2-D2`, `N48`/`N50`).
fn is_essential(module: &Module, op: &Op) -> bool {
    op.is_terminator() || !op.effects_in(module).is_removable_if_unused()
}

// ─── CFG Simplify ────────────────────────────────────────────────────────────

/// Reusable deterministic tables and buffers for [`CfgSimplify`] (`N20`).
#[derive(Debug, Default)]
pub(crate) struct CfgSimplifyScratch {
    blocks_buf: Vec<BlockId>,
    phi_blocks_buf: Vec<BlockId>,
    rebuild_blocks_buf: Vec<BlockId>,

    shrunk_phis: DetHashSet<InstId>,
    owned_values: DetHashSet<ValueId>,
    subst: DetHashMap<ValueId, ValueId>,
    collapsed: DetHashSet<InstId>,
    demoted_to_mov: DetHashMap<InstId, ValueId>,
    old_insts_buf: Vec<InstId>,
    surviving_phis_buf: Vec<InstId>,
    demoted_insts_buf: Vec<InstId>,

    used_exc_params: DetHashSet<ValueId>,

    block_to_idx: DetHashMap<BlockId, u32>,
    is_handler: Vec<bool>,
    regions_of: Vec<Vec<u32>>,
    handler_phis: DetHashMap<BlockId, Vec<InstId>>,
    /// Lookup-only `(phi_id, pred_block)` table keyed with `RandomState`
    /// SipHash so attacker-chosen `(InstId, BlockId)` pairs cannot trigger
    /// fixed-seed probe collisions (never iterated, `N20`).
    handler_phi_vals: HashMap<(InstId, BlockId), ValueId>,
    merge_next: Vec<u32>,
    merge_prev: Vec<u32>,
    visited: Vec<bool>,
    chain_ranges: Vec<(usize, usize, usize)>,
    chain_absorbed: Vec<usize>,
    is_absorbed: Vec<bool>,
    redirect_to_head: DetHashMap<BlockId, BlockId>,
    phi_subst: DetHashMap<ValueId, ValueId>,
    appended_insts_buf: Vec<InstId>,

    handler_set: DetHashSet<BlockId>,
    region_vecs: Vec<Vec<BlockId>>,
    region_sets: Vec<DetHashSet<BlockId>>,
    removed_jumps: DetHashSet<BlockId>,
    redirect_map: DetHashMap<BlockId, BlockId>,
    preds_buf: Vec<BlockId>,
    converging_preds: Vec<BlockId>,
    target_pred_blocks: DetHashSet<BlockId>,
    converging_phi_map: DetHashMap<BlockId, ValueId>,

    seen_preds: DetHashMap<BlockId, DetHashSet<Edge>>,
    preds_edge_buf: Vec<Edge>,
    pub(crate) pred_edge_set: DetHashSet<Edge>,
    pub(crate) seen_phi_edges: DetHashSet<Edge>,

    reachable: DetHashSet<BlockId>,
    bfs_queue: VecDeque<BlockId>,
}

impl CfgSimplifyScratch {
    pub(crate) fn trim(&mut self) {
        clear_or_reset_vec(&mut self.blocks_buf);
        clear_or_reset_vec(&mut self.phi_blocks_buf);
        clear_or_reset_vec(&mut self.rebuild_blocks_buf);

        clear_or_reset_set(&mut self.shrunk_phis);
        clear_or_reset_set(&mut self.owned_values);
        clear_or_reset_map(&mut self.subst);
        clear_or_reset_set(&mut self.collapsed);
        clear_or_reset_map(&mut self.demoted_to_mov);
        clear_or_reset_vec(&mut self.old_insts_buf);
        clear_or_reset_vec(&mut self.surviving_phis_buf);
        clear_or_reset_vec(&mut self.demoted_insts_buf);

        clear_or_reset_set(&mut self.used_exc_params);

        clear_or_reset_map(&mut self.block_to_idx);
        clear_or_reset_vec(&mut self.is_handler);
        self.regions_of.clear();
        clear_or_reset_vec(&mut self.regions_of);
        self.handler_phis.clear();
        clear_or_reset_map(&mut self.handler_phis);
        clear_or_reset_std_map(&mut self.handler_phi_vals);
        clear_or_reset_vec(&mut self.merge_next);
        clear_or_reset_vec(&mut self.merge_prev);
        clear_or_reset_vec(&mut self.visited);
        clear_or_reset_vec(&mut self.chain_ranges);
        clear_or_reset_vec(&mut self.chain_absorbed);
        clear_or_reset_vec(&mut self.is_absorbed);
        clear_or_reset_map(&mut self.redirect_to_head);
        clear_or_reset_map(&mut self.phi_subst);
        clear_or_reset_vec(&mut self.appended_insts_buf);

        clear_or_reset_set(&mut self.handler_set);
        self.region_vecs.clear();
        clear_or_reset_vec(&mut self.region_vecs);
        self.region_sets.clear();
        clear_or_reset_vec(&mut self.region_sets);
        clear_or_reset_set(&mut self.removed_jumps);
        clear_or_reset_map(&mut self.redirect_map);
        clear_or_reset_vec(&mut self.preds_buf);
        clear_or_reset_vec(&mut self.converging_preds);
        clear_or_reset_set(&mut self.target_pred_blocks);
        clear_or_reset_map(&mut self.converging_phi_map);

        self.seen_preds.clear();
        clear_or_reset_map(&mut self.seen_preds);
        clear_or_reset_vec(&mut self.preds_edge_buf);
        clear_or_reset_set(&mut self.pred_edge_set);
        clear_or_reset_set(&mut self.seen_phi_edges);

        clear_or_reset_set(&mut self.reachable);
        clear_or_reset_deque(&mut self.bfs_queue);
    }

    #[cfg(test)]
    pub(crate) fn max_capacity(&self) -> usize {
        [
            self.blocks_buf.capacity(),
            self.phi_blocks_buf.capacity(),
            self.rebuild_blocks_buf.capacity(),
            self.shrunk_phis.capacity(),
            self.owned_values.capacity(),
            self.subst.capacity(),
            self.collapsed.capacity(),
            self.demoted_to_mov.capacity(),
            self.old_insts_buf.capacity(),
            self.surviving_phis_buf.capacity(),
            self.demoted_insts_buf.capacity(),
            self.used_exc_params.capacity(),
            self.block_to_idx.capacity(),
            self.is_handler.capacity(),
            self.regions_of.capacity(),
            self.handler_phis.capacity(),
            self.handler_phi_vals.capacity(),
            self.merge_next.capacity(),
            self.merge_prev.capacity(),
            self.visited.capacity(),
            self.chain_ranges.capacity(),
            self.chain_absorbed.capacity(),
            self.is_absorbed.capacity(),
            self.redirect_to_head.capacity(),
            self.phi_subst.capacity(),
            self.appended_insts_buf.capacity(),
            self.handler_set.capacity(),
            self.region_vecs.capacity(),
            self.region_sets.capacity(),
            self.removed_jumps.capacity(),
            self.redirect_map.capacity(),
            self.preds_buf.capacity(),
            self.converging_preds.capacity(),
            self.target_pred_blocks.capacity(),
            self.converging_phi_map.capacity(),
            self.seen_preds.capacity(),
            self.preds_edge_buf.capacity(),
            self.pred_edge_set.capacity(),
            self.seen_phi_edges.capacity(),
            self.reachable.capacity(),
            self.bfs_queue.capacity(),
        ]
        .into_iter()
        .max()
        .unwrap_or(0)
    }
}

/// The CFG simplification pass: block merging, empty-jump elimination,
/// unreachable-block removal.
pub struct CfgSimplify;

impl FuncPass for CfgSimplify {
    fn run(&self, module: &mut Module, func: FuncId) -> bool {
        let mut scratch = CfgSimplifyScratch::default();
        let mut debug_scratch = DebugPruneScratch::default();
        self.run_with_scratch(module, func, &mut scratch, &mut debug_scratch)
    }
}

impl CfgSimplify {
    pub(crate) fn run_with_scratch(
        &self,
        module: &mut Module,
        func: FuncId,
        scratch: &mut CfgSimplifyScratch,
        debug_scratch: &mut DebugPruneScratch,
    ) -> bool {
        let mut changed = false;
        changed |= prune_non_throwing_exceptional_edges(module, func, scratch);
        changed |= collapse_single_target_switches(module, func, scratch);
        changed |= merge_single_succ_pred(module, func, scratch);
        if eliminate_empty_jumps(module, func, scratch) {
            changed = true;
            if collapse_single_target_switches(module, func, scratch) {
                let _ = merge_single_succ_pred(module, func, scratch);
            }
        }
        changed |= remove_unreachable_blocks(module, func, scratch);
        if changed {
            let _ = prune_func_debug_data_with_scratch(module, func, debug_scratch);
        }
        changed
    }
}

/// Collapse [`Op::Switch`] terminators whose deduplicated normal successor set
/// has length `1` (all `cases` target `default_dest`) into `Op::Branch { dest: default_dest }`
/// (`#107`).
fn collapse_single_target_switches(
    module: &mut Module,
    func: FuncId,
    scratch: &mut CfgSimplifyScratch,
) -> bool {
    let Some(func_data) = module.func(func) else {
        return false;
    };
    let Some(entry) = func_data.entry() else {
        return false;
    };
    scratch.blocks_buf.clear();
    scratch.blocks_buf.extend_from_slice(&func_data.blocks);
    let mut changed = false;
    for &bb in &scratch.blocks_buf {
        let Some(&last_iid) = module.block(bb).and_then(|b| b.insts.last()) else {
            continue;
        };
        let target = match module.inst(last_iid).map(|i| &i.op) {
            Some(op @ Op::Switch(data)) if normal_succs(op).len() == 1 => Some(data.default_dest),
            _ => None,
        };
        if let Some(dest) = target
            && fold_terminator_to_jump(module, entry, bb, last_iid, dest)
        {
            changed = true;
        }
    }
    changed
}

/// Normalize stale non-throwing [`EdgeKind::Exceptional`] predecessor edges and
/// matching catch-header [`Op::Phi`] arms while preserving [`erek_ir::TryRegion::protected`]
/// lexical coverage (`#100`, `X5`).
fn prune_non_throwing_exceptional_edges(
    module: &mut Module,
    func: FuncId,
    scratch: &mut CfgSimplifyScratch,
) -> bool {
    let Some(func_data) = module.func(func) else {
        return false;
    };
    if func_data.blocks.is_empty() {
        return false;
    }
    let has_try_regions = !func_data.try_regions.is_empty();
    scratch.blocks_buf.clear();
    scratch.blocks_buf.extend_from_slice(&func_data.blocks);

    if !has_try_regions {
        let has_any_exc_edge = scratch.blocks_buf.iter().any(|&bb| {
            let Some(b) = module.block(bb) else {
                return false;
            };
            if b.preds.iter().any(|e| e.kind == EdgeKind::Exceptional) {
                return true;
            }
            b.insts
                .iter()
                .take_while(|&&id| module.inst(id).is_some_and(|i| i.op.is_phi()))
                .any(|&id| {
                    matches!(
                        module.inst(id).map(|i| &i.op),
                        Some(Op::Phi { entries })
                            if entries.iter().any(|entry| entry.edge.kind == EdgeKind::Exceptional)
                    )
                })
        });
        if !has_any_exc_edge {
            return false;
        }
    }

    let Some(exc_map) = ExceptionHandlerMap::build(module, func) else {
        return false;
    };

    let keep_edge = |edge: &Edge| -> bool {
        edge.kind != EdgeKind::Exceptional || exc_map.block_may_throw(edge.from)
    };

    let mut changed = false;
    clear_det_set_for_len(&mut scratch.shrunk_phis, scratch.blocks_buf.len());
    for bi in 0..scratch.blocks_buf.len() {
        let bb = scratch.blocks_buf[bi];
        if let Some(block) = module.block_mut(bb) {
            let before = block.preds.len();
            block.preds.retain(&keep_edge);
            if block.preds.len() != before {
                changed = true;
            }
        }
        for phi_id in block_phis(module, bb) {
            if let Some(inst) = module.inst_mut(phi_id)
                && let Op::Phi { entries } = &mut inst.op
            {
                let before = entries.len();
                entries.retain(|entry| keep_edge(&entry.edge));
                if entries.len() != before {
                    changed = true;
                    scratch.shrunk_phis.insert(phi_id);
                }
            }
        }
    }

    if !scratch.shrunk_phis.is_empty() {
        changed |= simplify_reduced_phis(module, func, scratch);
    }
    changed |= prune_empty_try_regions(module, func, scratch);
    changed
}

/// Collect all valid [`ValueId`]s owned by `func` into `owned` so trivial-phi
/// collapsing never substitutes a dangling or foreign value on unverified IR.
fn collect_func_owned_values_into(module: &Module, func: FuncId, owned: &mut DetHashSet<ValueId>) {
    let Some(func_data) = module.func(func) else {
        clear_det_set_for_len(owned, 0);
        return;
    };
    let catch_vals: usize = func_data.try_regions.iter().map(|r| r.catches.len()).sum();
    let block_insts: usize = func_data
        .blocks
        .iter()
        .filter_map(|&bb| module.block(bb))
        .map(|b| b.insts.len())
        .sum();
    let est_vals = func_data
        .params
        .len()
        .saturating_add(func_data.frame_init_consts.len())
        .saturating_add(catch_vals)
        .saturating_add(block_insts);
    clear_det_set_for_len(owned, est_vals);
    for &v in func_data
        .params
        .iter()
        .chain(func_data.frame_init_consts.iter())
    {
        if module.value(v).is_some() {
            owned.insert(v);
        }
    }
    for region in &func_data.try_regions {
        for catch in &region.catches {
            if module.value(catch.exception).is_some() {
                owned.insert(catch.exception);
            }
        }
    }
    for &bb in &func_data.blocks {
        let Some(block) = module.block(bb) else {
            continue;
        };
        for &iid in &block.insts {
            if let Some(res) = module.inst(iid).and_then(|i| i.result)
                && module.value(res).is_some()
            {
                owned.insert(res);
            }
        }
    }
}

/// Collapse leading [`Op::Phi`]s in `scratch.shrunk_phis` reduced to a single
/// unique non-self incoming value, chaining transitive trivial-phi substitutions
/// iteratively across `func`. When `phi_res` carries a narrower [`erek_ir::Ty`]
/// than `replacement`, rewrites the `Op::Phi` in-place to `Op::Mov { src }`
/// (placed immediately after any remaining leading `Op::Phi`s) so `Value.ty`
/// non-throwing proofs are never widened (`#100`).
fn simplify_reduced_phis(
    module: &mut Module,
    func: FuncId,
    scratch: &mut CfgSimplifyScratch,
) -> bool {
    if scratch.shrunk_phis.is_empty() {
        return false;
    }
    let Some(func_data) = module.func(func) else {
        return false;
    };
    scratch.phi_blocks_buf.clear();
    scratch.phi_blocks_buf.extend_from_slice(&func_data.blocks);
    collect_func_owned_values_into(module, func, &mut scratch.owned_values);
    let seed_len = scratch.shrunk_phis.len();
    clear_det_map_for_len(&mut scratch.subst, seed_len);
    clear_det_set_for_len(&mut scratch.collapsed, seed_len);
    clear_det_map_for_len(&mut scratch.demoted_to_mov, seed_len);

    enum CollapseAction {
        Substitute(ValueId, ValueId),
        DemoteToMov(ValueId),
    }

    let classify_phi = |module: &Module,
                        bb: BlockId,
                        phi_id: InstId,
                        preds_len: usize,
                        owned_values: &DetHashSet<ValueId>,
                        subst: &DetHashMap<ValueId, ValueId>|
     -> Option<CollapseAction> {
        let inst = module.inst(phi_id)?;
        let phi_res = inst.result?;
        let Op::Phi { entries } = &inst.op else {
            return None;
        };
        if entries.is_empty() || entries.len() != preds_len {
            return None;
        }
        let mut unique: Option<ValueId> = None;
        for entry in entries {
            let resolved = resolve_subst(subst, entry.value);
            if resolved == phi_res {
                continue;
            }
            match unique {
                None => unique = Some(resolved),
                Some(u) if u == resolved => {}
                Some(_) => return None,
            }
        }
        let replacement = unique?;
        if !owned_values.contains(&replacement) {
            return None;
        }
        let res_ty = &module.value(phi_res)?.ty;
        let rep_ty = &module.value(replacement)?.ty;
        if compatible_subst_ty(res_ty, rep_ty) {
            Some(CollapseAction::Substitute(phi_res, replacement))
        } else {
            let def_in_same_block = matches!(
                module.value(replacement).map(|v| v.def),
                Some(ValueDef::Inst(def_iid))
                    if module.inst(def_iid).is_some_and(|i| i.block == bb)
            );
            (!def_in_same_block).then_some(CollapseAction::DemoteToMov(replacement))
        }
    };

    for &bb in &scratch.phi_blocks_buf {
        let preds_len = module.block(bb).map_or(0, |b| b.preds.len());
        for phi_id in block_phis(module, bb) {
            if !scratch.shrunk_phis.contains(&phi_id) {
                continue;
            }
            match classify_phi(
                module,
                bb,
                phi_id,
                preds_len,
                &scratch.owned_values,
                &scratch.subst,
            ) {
                Some(CollapseAction::Substitute(phi_res, replacement)) => {
                    scratch.subst.insert(phi_res, replacement);
                    scratch.collapsed.insert(phi_id);
                }
                Some(CollapseAction::DemoteToMov(replacement)) => {
                    scratch.demoted_to_mov.insert(phi_id, replacement);
                }
                None => {}
            }
        }
    }

    if !scratch.subst.is_empty() {
        loop {
            let mut progress = false;
            for &bb in &scratch.phi_blocks_buf {
                let preds_len = module.block(bb).map_or(0, |b| b.preds.len());
                for phi_id in block_phis(module, bb) {
                    if scratch.collapsed.contains(&phi_id)
                        || scratch.demoted_to_mov.contains_key(&phi_id)
                    {
                        continue;
                    }
                    let uses_subst = module.inst(phi_id).is_some_and(|inst| {
                        matches!(
                            &inst.op,
                            Op::Phi { entries }
                                if entries.iter().any(|entry| scratch.subst.contains_key(&entry.value))
                        )
                    });
                    if !uses_subst {
                        continue;
                    }
                    match classify_phi(
                        module,
                        bb,
                        phi_id,
                        preds_len,
                        &scratch.owned_values,
                        &scratch.subst,
                    ) {
                        Some(CollapseAction::Substitute(phi_res, replacement)) => {
                            scratch.subst.insert(phi_res, replacement);
                            scratch.collapsed.insert(phi_id);
                            progress = true;
                        }
                        Some(CollapseAction::DemoteToMov(replacement)) => {
                            scratch.demoted_to_mov.insert(phi_id, replacement);
                            progress = true;
                        }
                        None => {}
                    }
                }
            }
            if !progress {
                break;
            }
        }
    }

    if scratch.collapsed.is_empty() && scratch.demoted_to_mov.is_empty() {
        return false;
    }

    for bi in 0..scratch.phi_blocks_buf.len() {
        let bb = scratch.phi_blocks_buf[bi];
        let touches_bb = module.block(bb).is_some_and(|b| {
            b.insts
                .iter()
                .take_while(|&&id| module.inst(id).is_some_and(|i| i.op.is_phi()))
                .any(|id| scratch.collapsed.contains(id) || scratch.demoted_to_mov.contains_key(id))
        });
        if !touches_bb {
            continue;
        }
        scratch.old_insts_buf.clear();
        if let Some(b) = module.block(bb) {
            scratch.old_insts_buf.extend_from_slice(&b.insts);
        }
        scratch.surviving_phis_buf.clear();
        scratch.demoted_insts_buf.clear();
        let mut tail_start = 0usize;
        for (idx, &iid) in scratch.old_insts_buf.iter().enumerate() {
            if !module.inst(iid).is_some_and(|i| i.op.is_phi()) {
                break;
            }
            tail_start = idx + 1;
            if scratch.collapsed.contains(&iid) {
                continue;
            }
            if let Some(&raw_src) = scratch.demoted_to_mov.get(&iid) {
                let src = resolve_subst(&scratch.subst, raw_src);
                if let Some(inst) = module.inst_mut(iid) {
                    inst.op = Op::Mov { src };
                }
                scratch.demoted_insts_buf.push(iid);
            } else {
                scratch.surviving_phis_buf.push(iid);
            }
        }
        if let Some(block) = module.block_mut(bb) {
            block.insts.clear();
            block.insts.extend_from_slice(&scratch.surviving_phis_buf);
            block.insts.extend_from_slice(&scratch.demoted_insts_buf);
            block
                .insts
                .extend_from_slice(&scratch.old_insts_buf[tail_start..]);
        }
    }

    if !scratch.subst.is_empty() {
        replace_uses_map_in_func(module, func, &scratch.subst);
    }
    true
}

/// Drop `TryRegion`s whose `protected` or `catches` list is empty, unless a
/// surviving `Normal`-reachable handler block still references `catch.exception`
/// (`ValueDef::ExceptionParam` ownership guard for `verify_func`).
fn prune_empty_try_regions(
    module: &mut Module,
    func: FuncId,
    scratch: &mut CfgSimplifyScratch,
) -> bool {
    let needs_prune = module.func(func).is_some_and(|f| {
        f.try_regions
            .iter()
            .any(|r| r.protected.is_empty() || r.catches.is_empty())
    });
    if !needs_prune {
        return false;
    }

    let catch_count: usize = module
        .func(func)
        .map_or(0, |f| f.try_regions.iter().map(|r| r.catches.len()).sum());
    clear_det_set_for_len(&mut scratch.used_exc_params, catch_count);
    if let Some(func_data) = module.func(func) {
        let used_exc_params = &mut scratch.used_exc_params;
        for &bb in &func_data.blocks {
            let Some(block) = module.block(bb) else {
                continue;
            };
            for &iid in &block.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                inst.op.for_each_operand(|val| {
                    if matches!(
                        module.value(val).map(|v| v.def),
                        Some(ValueDef::ExceptionParam(_))
                    ) {
                        used_exc_params.insert(val);
                    }
                });
            }
        }
    }

    let Some(func_data) = module.func_mut(func) else {
        return false;
    };
    let before = func_data.try_regions.len();
    let used_exc_params = &scratch.used_exc_params;
    func_data.try_regions.retain(|r| {
        !r.catches.is_empty()
            && (!r.protected.is_empty()
                || r.catches
                    .iter()
                    .any(|c| used_exc_params.contains(&c.exception)))
    });
    func_data.try_regions.len() != before
}

/// Contract all maximal mergeable single-pred/single-succ block chains
/// (`A -> B -> C -> ...`) in `O(B + I)` time per pass (`R3-A1`).
fn merge_single_succ_pred(
    module: &mut Module,
    func: FuncId,
    scratch: &mut CfgSimplifyScratch,
) -> bool {
    let mut changed = false;
    while contract_chains_once(module, func, scratch) {
        changed = true;
    }
    changed
}

fn contract_chains_once(
    module: &mut Module,
    func: FuncId,
    scratch: &mut CfgSimplifyScratch,
) -> bool {
    let Some(func_data) = module.func(func) else {
        return false;
    };
    let n = func_data.blocks.len();
    if n <= 1 || n >= NO_BLOCK_IDX as usize {
        return false;
    }
    scratch.blocks_buf.clear();
    scratch.blocks_buf.extend_from_slice(&func_data.blocks);
    let entry = scratch.blocks_buf[0];
    let has_try_regions = !func_data.try_regions.is_empty();
    let catch_count: usize = func_data.try_regions.iter().map(|r| r.catches.len()).sum();

    clear_det_map_for_len(&mut scratch.block_to_idx, n);
    scratch.block_to_idx.reserve(n);
    for (idx, &bb) in scratch.blocks_buf.iter().enumerate() {
        scratch.block_to_idx.entry(bb).or_insert(idx as u32);
    }

    scratch.is_handler.clear();
    scratch.is_handler.resize(n, false);
    scratch.handler_phis.clear();
    clear_det_map_for_len(&mut scratch.handler_phis, catch_count);
    clear_std_map_for_len(
        &mut scratch.handler_phi_vals,
        if has_try_regions { n } else { 0 },
    );

    let exc_map = if has_try_regions {
        for v in &mut scratch.regions_of {
            v.clear();
        }
        if scratch.regions_of.len() < n {
            scratch.regions_of.resize_with(n, Vec::new);
        }
        for (r_idx, region) in func_data.try_regions.iter().enumerate() {
            for catch in &region.catches {
                if let Some(&hi) = scratch.block_to_idx.get(&catch.handler) {
                    scratch.is_handler[hi as usize] = true;
                }
            }
            let r_tag = r_idx as u32;
            for &p in &region.protected {
                if let Some(&pi) = scratch.block_to_idx.get(&p)
                    && scratch.regions_of[pi as usize].last() != Some(&r_tag)
                {
                    scratch.regions_of[pi as usize].push(r_tag);
                }
            }
        }
        let Some(map) = ExceptionHandlerMap::build(module, func) else {
            return false;
        };
        // Pre-index handler leading phis and their per-pred incoming values once.
        for (idx, &bb) in scratch.blocks_buf.iter().enumerate() {
            if !scratch.is_handler[idx] {
                continue;
            }
            let phis = block_phis(module, bb);
            if phis.is_empty() {
                continue;
            }
            for &phi_id in &phis {
                if let Some(Op::Phi { entries }) = module.inst(phi_id).map(|i| &i.op) {
                    for &PhiInput { edge, value: val } in entries {
                        if edge.kind == EdgeKind::Exceptional {
                            scratch.handler_phi_vals.insert((phi_id, edge.from), val);
                        }
                    }
                }
            }
            scratch.handler_phis.insert(bb, phis);
        }
        Some(map)
    } else {
        None
    };

    // Identify all valid single-pred/single-succ merge edges in `O(B)`.
    scratch.merge_next.clear();
    scratch.merge_next.resize(n, NO_BLOCK_IDX);
    scratch.merge_prev.clear();
    scratch.merge_prev.resize(n, NO_BLOCK_IDX);
    for (ui, &bb) in scratch.blocks_buf.iter().enumerate() {
        if scratch.is_handler[ui] {
            continue;
        }
        let Some(&last_iid) = module.block(bb).and_then(|b| b.insts.last()) else {
            continue;
        };
        let Some(Op::Branch { dest: succ }) = module.inst(last_iid).map(|i| &i.op) else {
            continue;
        };
        let succ = *succ;
        if succ == bb || succ == entry {
            continue;
        }
        let Some(&vi_u32) = scratch.block_to_idx.get(&succ) else {
            continue;
        };
        let vi = vi_u32 as usize;
        if scratch.is_handler[vi] {
            continue;
        }
        if has_try_regions && scratch.regions_of[ui] != scratch.regions_of[vi] {
            continue;
        }
        let Some(succ_block) = module.block(succ) else {
            continue;
        };
        if succ_block.preds.len() != 1 || succ_block.preds[0].from != bb {
            continue;
        }
        if let Some(exc_map) = &exc_map
            && !scratch.regions_of[ui].is_empty()
        {
            let ui_throws = exc_map.block_index_may_throw(ui);
            if ui_throws != exc_map.block_index_may_throw(vi) {
                continue;
            }
            if ui_throws {
                let phis_agree = exc_map.throwing_handlers_of_index(ui).iter().all(|h| {
                    scratch.handler_phis.get(h).is_none_or(|phis| {
                        phis.iter().all(|&phi_id| {
                            scratch.handler_phi_vals.get(&(phi_id, bb))
                                == scratch.handler_phi_vals.get(&(phi_id, succ))
                        })
                    })
                });
                if !phis_agree {
                    continue;
                }
            }
        }
        let phi_inputs_match = succ_block
            .insts
            .iter()
            .copied()
            .take_while(|&id| module.inst(id).is_some_and(|i| i.op.is_phi()))
            .all(|phi_id| {
                let Some(inst) = module.inst(phi_id) else {
                    return false;
                };
                let Op::Phi { entries } = &inst.op else {
                    return false;
                };
                if entries.len() != 1 || entries[0].edge.from != bb {
                    return false;
                }
                if let Some(res) = inst.result
                    && entries[0].value != res
                {
                    let inc = entries[0].value;
                    let (Some(res_val), Some(inc_val)) = (module.value(res), module.value(inc))
                    else {
                        return false;
                    };
                    if !compatible_subst_ty(&res_val.ty, &inc_val.ty)
                        && let ValueDef::Inst(def_iid) = inc_val.def
                        && module.inst(def_iid).is_some_and(|i| i.block == succ)
                    {
                        return false;
                    }
                }
                true
            });
        if !phi_inputs_match {
            continue;
        }
        scratch.merge_next[ui] = vi_u32;
        scratch.merge_prev[vi] = ui as u32;
    }

    // Decompose into maximal chains iteratively with explicit `visited` cycle guard.
    scratch.visited.clear();
    scratch.visited.resize(n, false);
    scratch.chain_ranges.clear();
    scratch.chain_absorbed.clear();
    for start in 0..n {
        if scratch.merge_next[start] != NO_BLOCK_IDX
            && scratch.merge_prev[start] == NO_BLOCK_IDX
            && !scratch.visited[start]
        {
            scratch.visited[start] = true;
            let abs_start = scratch.chain_absorbed.len();
            let mut cur = start;
            while scratch.merge_next[cur] != NO_BLOCK_IDX {
                let nxt = scratch.merge_next[cur] as usize;
                if scratch.visited[nxt] {
                    break;
                }
                scratch.visited[nxt] = true;
                scratch.chain_absorbed.push(nxt);
                cur = nxt;
            }
            let abs_end = scratch.chain_absorbed.len();
            if abs_end > abs_start {
                scratch.chain_ranges.push((start, abs_start, abs_end));
            }
        }
    }
    for start in 0..n {
        if scratch.merge_next[start] != NO_BLOCK_IDX && !scratch.visited[start] {
            scratch.visited[start] = true;
            let abs_start = scratch.chain_absorbed.len();
            let mut cur = start;
            while scratch.merge_next[cur] != NO_BLOCK_IDX {
                let nxt = scratch.merge_next[cur] as usize;
                if scratch.visited[nxt] {
                    break;
                }
                scratch.visited[nxt] = true;
                scratch.chain_absorbed.push(nxt);
                cur = nxt;
            }
            let abs_end = scratch.chain_absorbed.len();
            if abs_end > abs_start {
                scratch.chain_ranges.push((start, abs_start, abs_end));
            }
        }
    }

    if scratch.chain_ranges.is_empty() {
        return false;
    }

    scratch.is_absorbed.clear();
    scratch.is_absorbed.resize(n, false);
    let absorbed_total = scratch.chain_absorbed.len();
    clear_det_map_for_len(&mut scratch.redirect_to_head, absorbed_total);
    clear_det_map_for_len(&mut scratch.phi_subst, absorbed_total);

    for ci in 0..scratch.chain_ranges.len() {
        let (head_idx, abs_start, abs_end) = scratch.chain_ranges[ci];
        let head_bb = scratch.blocks_buf[head_idx];
        let mut prev_bb = head_bb;
        for &abs_idx in &scratch.chain_absorbed[abs_start..abs_end] {
            scratch.is_absorbed[abs_idx] = true;
            let abs_bb = scratch.blocks_buf[abs_idx];
            scratch.redirect_to_head.insert(abs_bb, head_bb);
            for phi_id in block_phis(module, abs_bb) {
                let Some((result, incoming)) = module.inst(phi_id).and_then(|inst| {
                    let Op::Phi { entries } = &inst.op else {
                        return None;
                    };
                    let res = inst.result?;
                    let inc = entries
                        .iter()
                        .find(|entry| entry.edge.from == prev_bb)?
                        .value;
                    (inc != res).then_some((res, inc))
                }) else {
                    continue;
                };
                let resolved_inc = resolve_subst(&scratch.phi_subst, incoming);
                let can_subst = match (
                    module.value(result).map(|v| &v.ty),
                    module.value(resolved_inc).map(|v| &v.ty),
                ) {
                    (Some(res_ty), Some(inc_ty)) => compatible_subst_ty(res_ty, inc_ty),
                    _ => false,
                };
                if can_subst {
                    scratch.phi_subst.insert(result, resolved_inc);
                } else if let Some(inst) = module.inst_mut(phi_id) {
                    inst.op = Op::Mov { src: resolved_inc };
                }
            }
            prev_bb = abs_bb;
        }
    }

    if !scratch.phi_subst.is_empty() {
        replace_uses_map_in_func(module, func, &scratch.phi_subst);
    }

    for ci in 0..scratch.chain_ranges.len() {
        let (head_idx, abs_start, abs_end) = scratch.chain_ranges[ci];
        let head_bb = scratch.blocks_buf[head_idx];
        let absorbed_len = abs_end - abs_start;
        let last_abs_pos = absorbed_len - 1;
        scratch.appended_insts_buf.clear();
        for (pos, &abs_idx) in scratch.chain_absorbed[abs_start..abs_end]
            .iter()
            .enumerate()
        {
            let abs_bb = scratch.blocks_buf[abs_idx];
            let Some(abs_block) = module.block(abs_bb) else {
                continue;
            };
            let end = if pos < last_abs_pos {
                abs_block.insts.len().saturating_sub(1)
            } else {
                abs_block.insts.len()
            };
            for &iid in &abs_block.insts[..end] {
                if module.inst(iid).is_some_and(|i| !i.op.is_phi()) {
                    scratch.appended_insts_buf.push(iid);
                }
            }
        }
        for &iid in &scratch.appended_insts_buf {
            if let Some(inst) = module.inst_mut(iid) {
                inst.block = head_bb;
            }
        }
        if let Some(head_block) = module.block_mut(head_bb) {
            head_block.insts.pop();
            head_block
                .insts
                .extend_from_slice(&scratch.appended_insts_buf);
        }

        let tail_bb = scratch.blocks_buf[scratch.chain_absorbed[abs_end - 1]];
        let succs = module
            .block(head_bb)
            .and_then(|b| b.insts.last().copied())
            .and_then(|iid| module.inst(iid))
            .map(|inst| normal_succs(&inst.op));
        if let Some(succs) = &succs {
            for &s in succs.as_slice() {
                for phi_id in block_phis(module, s) {
                    if let Some(inst) = module.inst_mut(phi_id)
                        && let Op::Phi { entries } = &mut inst.op
                    {
                        for entry in entries.iter_mut() {
                            if entry.edge.kind == EdgeKind::Normal && entry.edge.from == tail_bb {
                                entry.edge.from = head_bb;
                            }
                        }
                    }
                }
            }
        }
    }

    for (idx, &bb) in scratch.blocks_buf.iter().enumerate() {
        if !scratch.is_absorbed[idx] {
            redirect_terminator_map(module, bb, &scratch.redirect_to_head);
        }
    }
    if let Some(func_data) = module.func_mut(func) {
        let block_to_idx = &scratch.block_to_idx;
        let is_absorbed = &scratch.is_absorbed;
        func_data.blocks.retain(|b| {
            block_to_idx
                .get(b)
                .is_none_or(|&i| !is_absorbed[i as usize])
        });
        for region in &mut func_data.try_regions {
            region.protected.retain(|b| {
                block_to_idx
                    .get(b)
                    .is_none_or(|&i| !is_absorbed[i as usize])
            });
            region.protected.sort_by_key(|b| b.index());
            region.protected.dedup();
        }
    }
    rebuild_predecessors(module, func, scratch);
    true
}

/// Eliminate empty blocks that only contain an unconditional branch (`R3-A1`).
fn eliminate_empty_jumps(
    module: &mut Module,
    func: FuncId,
    scratch: &mut CfgSimplifyScratch,
) -> bool {
    let Some(func_data) = module.func(func) else {
        return false;
    };
    let Some(entry) = func_data.entry() else {
        return false;
    };
    scratch.blocks_buf.clear();
    scratch.blocks_buf.extend_from_slice(&func_data.blocks);
    let num_regions = func_data.try_regions.len();
    let handler_count: usize = func_data.try_regions.iter().map(|r| r.catches.len()).sum();
    clear_det_set_for_len(&mut scratch.handler_set, handler_count);
    if scratch.region_vecs.len() > num_regions {
        scratch.region_vecs.truncate(num_regions);
    }
    if scratch.region_sets.len() > num_regions {
        scratch.region_sets.truncate(num_regions);
    }
    for (ri, region) in func_data.try_regions.iter().enumerate() {
        for catch in &region.catches {
            scratch.handler_set.insert(catch.handler);
        }
        let prot_len = region.protected.len();
        if ri < scratch.region_vecs.len() {
            let rvec = &mut scratch.region_vecs[ri];
            if rvec.capacity() > prot_len.saturating_mul(4).max(64) {
                *rvec = Vec::with_capacity(prot_len);
            } else {
                rvec.clear();
            }
            rvec.extend_from_slice(&region.protected);
        } else {
            scratch.region_vecs.push(region.protected.clone());
        }
        if ri < scratch.region_sets.len() {
            let rset = &mut scratch.region_sets[ri];
            clear_det_set_for_len(rset, prot_len);
            rset.extend(region.protected.iter().copied());
        } else {
            let mut rset = DetHashSet::default();
            rset.reserve(prot_len);
            rset.extend(region.protected.iter().copied());
            scratch.region_sets.push(rset);
        }
    }
    let n_blocks = scratch.blocks_buf.len();
    clear_det_set_for_len(&mut scratch.removed_jumps, n_blocks);
    clear_det_map_for_len(&mut scratch.redirect_map, n_blocks);

    for bi in 0..scratch.blocks_buf.len() {
        let bb = scratch.blocks_buf[bi];
        if bb == entry {
            continue;
        }
        let Some(block) = module.block(bb) else {
            continue;
        };
        if block.insts.len() != 1 {
            continue;
        }
        let inst_id = block.insts[0];
        let Some(inst) = module.inst(inst_id) else {
            continue;
        };
        if inst.op.is_phi() {
            continue;
        }
        let Op::Branch { dest: raw_target } = inst.op else {
            continue;
        };
        let target = resolve_block_redirect(&scratch.redirect_map, raw_target);
        if target == bb {
            continue;
        }

        if scratch.handler_set.contains(&bb) || scratch.handler_set.contains(&target) {
            continue;
        }

        scratch.preds_buf.clear();
        scratch.preds_buf.extend(block.preds.iter().map(|e| e.from));

        if scratch
            .region_sets
            .iter()
            .any(|rset| rset.contains(&bb) && !scratch.preds_buf.iter().all(|p| rset.contains(p)))
        {
            continue;
        }

        // Hoist `preds(J) ∩ preds(T)` computation out of the per-phi `V4` loop
        // (`O(|preds(J)| + |preds(T)|)` once per `(J, T)` candidate, skipping
        // `T`'s phis entirely when no predecessor converges).
        scratch.converging_preds.clear();
        if let Some(target_block) = module.block(target) {
            if target_block.preds.len() <= 8 {
                for &p in &scratch.preds_buf {
                    if target_block.preds.iter().any(|e| e.from == p) {
                        scratch.converging_preds.push(p);
                    }
                }
            } else {
                clear_det_set_for_len(&mut scratch.target_pred_blocks, target_block.preds.len());
                scratch
                    .target_pred_blocks
                    .extend(target_block.preds.iter().map(|e| e.from));
                for &p in &scratch.preds_buf {
                    if scratch.target_pred_blocks.contains(&p) {
                        scratch.converging_preds.push(p);
                    }
                }
            }
        }
        if !scratch.converging_preds.is_empty()
            && target_loses_converging_phi_value(
                module,
                bb,
                target,
                &scratch.converging_preds,
                &mut scratch.converging_phi_map,
            )
        {
            continue;
        }

        for &pred in &scratch.preds_buf {
            redirect_terminator(module, pred, bb, target);
            let pred_edge = Edge {
                from: pred,
                kind: EdgeKind::Normal,
            };
            if let Some(target_block) = module.block_mut(target)
                && !target_block.preds.contains(&pred_edge)
            {
                for p in target_block.preds.iter_mut() {
                    if p.from == bb {
                        *p = pred_edge;
                        break;
                    }
                }
                if !target_block.preds.contains(&pred_edge) {
                    target_block.preds.push(pred_edge);
                }
            }
        }
        if let Some(target_block) = module.block_mut(target) {
            target_block.preds.retain(|p| p.from != bb);
        }

        for phi_id in block_phis(module, target) {
            let Some(inst) = module.inst_mut(phi_id) else {
                continue;
            };
            if let Op::Phi { entries } = &mut inst.op {
                let incoming = entries
                    .iter()
                    .find(|entry| entry.edge.from == bb)
                    .map(|entry| entry.value);
                entries.retain(|entry| entry.edge.from != bb);
                if let Some(value) = incoming {
                    for &pred in &scratch.preds_buf {
                        if !entries.iter().any(|entry| entry.edge.from == pred) {
                            entries.push(PhiInput::normal(pred, value));
                        }
                    }
                }
            }
        }

        for (rvec, rset) in scratch
            .region_vecs
            .iter_mut()
            .zip(scratch.region_sets.iter_mut())
        {
            if rset.remove(&bb) {
                rvec.retain(|&b| b != bb);
                for &p in &scratch.preds_buf {
                    if rset.insert(p) {
                        rvec.push(p);
                    }
                }
            }
        }
        scratch.removed_jumps.insert(bb);
        scratch.redirect_map.insert(bb, target);
    }

    if scratch.removed_jumps.is_empty() {
        return false;
    }

    for &bb in &scratch.blocks_buf {
        if !scratch.removed_jumps.contains(&bb) {
            redirect_terminator_map(module, bb, &scratch.redirect_map);
        }
    }
    if let Some(func_data) = module.func_mut(func) {
        let removed_jumps = &scratch.removed_jumps;
        func_data.blocks.retain(|b| !removed_jumps.contains(b));
        for (region, protected) in func_data
            .try_regions
            .iter_mut()
            .zip(scratch.region_vecs.iter_mut())
        {
            protected.sort_by_key(|b| b.index());
            protected.dedup();
            region.protected.clear();
            region.protected.extend_from_slice(protected);
        }
    }
    rebuild_predecessors(module, func, scratch);
    true
}

/// Redirect a block's terminator from `old_target` to `new_target`.
fn redirect_terminator(
    module: &mut Module,
    block: BlockId,
    old_target: BlockId,
    new_target: BlockId,
) {
    let Some(&last) = module.block(block).and_then(|b| b.insts.last()) else {
        return;
    };
    if let Some(inst) = module.inst_mut(last)
        && inst.op.is_terminator()
    {
        inst.op.for_each_block_target_mut(|dest| {
            if *dest == old_target {
                *dest = new_target;
            }
        });
    }
}

#[inline]
fn resolve_block_redirect(redirects: &DetHashMap<BlockId, BlockId>, mut b: BlockId) -> BlockId {
    for _ in 0..=redirects.len() {
        match redirects.get(&b) {
            Some(&next) if next != b => b = next,
            _ => break,
        }
    }
    b
}

fn redirect_terminator_map(
    module: &mut Module,
    block: BlockId,
    redirects: &DetHashMap<BlockId, BlockId>,
) {
    if redirects.is_empty() {
        return;
    }
    let Some(&last) = module.block(block).and_then(|b| b.insts.last()) else {
        return;
    };
    if let Some(inst) = module.inst_mut(last)
        && inst.op.is_terminator()
    {
        inst.op.for_each_block_target_mut(|dest| {
            *dest = resolve_block_redirect(redirects, *dest);
        });
    }
}

fn rebuild_predecessors(module: &mut Module, func: FuncId, scratch: &mut CfgSimplifyScratch) {
    let Some(func_data) = module.func(func) else {
        return;
    };
    let has_try_regions = !func_data.try_regions.is_empty();
    scratch.rebuild_blocks_buf.clear();
    scratch
        .rebuild_blocks_buf
        .extend_from_slice(&func_data.blocks);
    let exc_map = if has_try_regions {
        let Some(map) = ExceptionHandlerMap::build(module, func) else {
            return;
        };
        Some(map)
    } else {
        None
    };

    for &block in &scratch.rebuild_blocks_buf {
        if let Some(b) = module.block_mut(block) {
            b.preds.clear();
        }
    }
    let n_rebuild = scratch.rebuild_blocks_buf.len();
    scratch.seen_preds.clear();
    clear_det_map_for_len(&mut scratch.seen_preds, n_rebuild);
    for bi in 0..n_rebuild {
        let block = scratch.rebuild_blocks_buf[bi];
        let succs = module
            .block(block)
            .and_then(|b| b.insts.last().copied())
            .and_then(|iid| module.inst(iid))
            .map(|inst| normal_succs(&inst.op));
        if let Some(succs) = &succs {
            for &succ in succs.as_slice() {
                push_pred_unique(
                    module,
                    &mut scratch.seen_preds,
                    succ,
                    Edge {
                        from: block,
                        kind: EdgeKind::Normal,
                    },
                );
            }
        }
        if let Some(exc_map) = &exc_map {
            for &handler in exc_map.throwing_handlers_of_index(bi) {
                push_pred_unique(
                    module,
                    &mut scratch.seen_preds,
                    handler,
                    Edge {
                        from: block,
                        kind: EdgeKind::Exceptional,
                    },
                );
            }
        }
    }

    clear_det_set_for_len(&mut scratch.shrunk_phis, n_rebuild);
    for bi in 0..n_rebuild {
        let block = scratch.rebuild_blocks_buf[bi];
        let phis = block_phis(module, block);
        if phis.is_empty() {
            continue;
        }
        let Some(b) = module.block(block) else {
            continue;
        };
        scratch.preds_edge_buf.clear();
        scratch.preds_edge_buf.extend_from_slice(&b.preds);
        let use_pred_set = scratch.preds_edge_buf.len() > 8;
        if use_pred_set {
            clear_det_set_for_len(&mut scratch.pred_edge_set, scratch.preds_edge_buf.len());
            scratch
                .pred_edge_set
                .extend(scratch.preds_edge_buf.iter().copied());
        }
        for phi_id in phis {
            let Some(inst) = module.inst_mut(phi_id) else {
                continue;
            };
            if let Op::Phi { entries } = &mut inst.op {
                let before = entries.len();
                clear_det_set_for_len(&mut scratch.seen_phi_edges, before);
                let preds_edge_buf = &scratch.preds_edge_buf;
                let pred_edge_set = &scratch.pred_edge_set;
                let seen_phi_edges = &mut scratch.seen_phi_edges;
                entries.retain(|entry| {
                    let valid = if use_pred_set {
                        pred_edge_set.contains(&entry.edge)
                    } else {
                        preds_edge_buf.contains(&entry.edge)
                    };
                    valid && seen_phi_edges.insert(entry.edge)
                });
                if entries.len() != before {
                    scratch.shrunk_phis.insert(phi_id);
                }
            }
        }
    }
    if !scratch.shrunk_phis.is_empty() {
        let _ = simplify_reduced_phis(module, func, scratch);
    }
}

#[inline]
fn push_pred_unique(
    module: &mut Module,
    seen_preds: &mut DetHashMap<BlockId, DetHashSet<Edge>>,
    succ: BlockId,
    edge: Edge,
) {
    let Some(succ_block) = module.block_mut(succ) else {
        return;
    };
    if succ_block.preds.len() < 8 && !seen_preds.contains_key(&succ) {
        if !succ_block.preds.contains(&edge) {
            succ_block.preds.push(edge);
        }
        return;
    }
    let set = seen_preds.entry(succ).or_insert_with(|| {
        let mut s = DetHashSet::default();
        s.extend(succ_block.preds.iter().copied());
        s
    });
    if set.insert(edge) {
        succ_block.preds.push(edge);
    }
}

/// Converging-edge phi value guard (`V4`) over precomputed
/// `converging_preds = preds(bb) ∩ preds(target)` (`!converging_preds.is_empty()`).
fn target_loses_converging_phi_value(
    module: &Module,
    bb: BlockId,
    target: BlockId,
    converging_preds: &[BlockId],
    converging_phi_map: &mut DetHashMap<BlockId, ValueId>,
) -> bool {
    let Some(target_block) = module.block(target) else {
        return false;
    };
    let use_entry_map = converging_preds.len() > 4;
    for &phi_id in &target_block.insts {
        let Some(inst) = module.inst(phi_id) else {
            break;
        };
        let Op::Phi { entries } = &inst.op else {
            break;
        };
        if use_entry_map && entries.len() > 8 {
            clear_det_map_for_len(converging_phi_map, entries.len());
            for entry in entries {
                converging_phi_map
                    .entry(entry.edge.from)
                    .or_insert(entry.value);
            }
            let via_bb = converging_phi_map.get(&bb).copied();
            if converging_preds
                .iter()
                .any(|pred| converging_phi_map.get(pred).copied() != via_bb)
            {
                return true;
            }
        } else {
            let via_bb = entries
                .iter()
                .find(|entry| entry.edge.from == bb)
                .map(|entry| entry.value);
            if converging_preds.iter().any(|&pred| {
                let direct = entries
                    .iter()
                    .find(|entry| entry.edge.from == pred)
                    .map(|entry| entry.value);
                via_bb != direct
            }) {
                return true;
            }
        }
    }
    false
}

/// Remove blocks not reachable from entry (`R3-A1`: `ExceptionHandlerMap` +
/// `normal_succs` BFS, `N11`).
fn remove_unreachable_blocks(
    module: &mut Module,
    func: FuncId,
    scratch: &mut CfgSimplifyScratch,
) -> bool {
    let Some(func_data) = module.func(func) else {
        return false;
    };
    let Some(entry) = func_data.entry() else {
        return false;
    };
    let has_try_regions = !func_data.try_regions.is_empty();
    scratch.blocks_buf.clear();
    scratch.blocks_buf.extend_from_slice(&func_data.blocks);
    let exc_map = if has_try_regions {
        let Some(map) = ExceptionHandlerMap::build(module, func) else {
            return false;
        };
        Some(map)
    } else {
        None
    };

    clear_det_set_for_len(&mut scratch.reachable, scratch.blocks_buf.len());
    scratch.reachable.reserve(scratch.blocks_buf.len());
    scratch.bfs_queue.clear();
    scratch.reachable.insert(entry);
    scratch.bfs_queue.push_back(entry);
    while let Some(bb) = scratch.bfs_queue.pop_front() {
        let succs = module
            .block(bb)
            .and_then(|b| b.insts.last().copied())
            .and_then(|iid| module.inst(iid))
            .map(|inst| normal_succs(&inst.op));
        if let Some(succs) = &succs {
            for &succ in succs.as_slice() {
                if scratch.reachable.insert(succ) {
                    scratch.bfs_queue.push_back(succ);
                }
            }
        }
        if let Some(exc_map) = &exc_map {
            for &handler in exc_map.throwing_handlers_of(bb) {
                if scratch.reachable.insert(handler) {
                    scratch.bfs_queue.push_back(handler);
                }
            }
        }
    }

    if scratch
        .blocks_buf
        .iter()
        .all(|b| scratch.reachable.contains(b))
    {
        return prune_empty_try_regions(module, func, scratch);
    }

    if let Some(func_data) = module.func_mut(func) {
        let reachable = &scratch.reachable;
        func_data.blocks.retain(|b| reachable.contains(b));
        for region in &mut func_data.try_regions {
            region.protected.retain(|b| reachable.contains(b));
            region.catches.retain(|c| reachable.contains(&c.handler));
        }
    }
    rebuild_predecessors(module, func, scratch);
    let _ = prune_empty_try_regions(module, func, scratch);
    true
}
