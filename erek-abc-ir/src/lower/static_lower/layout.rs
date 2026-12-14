//! RPO basic-block layout, width-typed edge-copy trampoline emission, jump
//! target resolution, and try/catch instruction-range reconstruction for
//! `Dialect::StaticArkTS` (`design/static-core.md` §7.4).

use std::collections::{BTreeMap, HashMap, HashSet};

use erek_abc::isa::{Label, StaticBytecode, StaticExceptionType};
use erek_ir::cfg::{block_succs, normal_succs};
use erek_ir::{BlockId, FuncId, InstId, Module, Op};

use super::StaticLayoutResult;
use super::isel::StaticIselResult;
use super::regalloc::{StaticRegAlloc, emit_typed_parallel_copies};
use crate::lift::static_lift::cfg::static_may_throw_ir;
use crate::lower::LowerError;
use crate::lower::layout::{LoweredCatchBlock, LoweredTryBlock};

/// Flatten per-block static bytecodes in RPO order, place width-typed edge phi
/// copies (inline before unconditional terminators or in out-of-line
/// trampolines), resolve all 17 static jump instruction targets, and reconstruct
/// [`LoweredTryBlock`](crate::lower::LoweredTryBlock) ranges.
pub(crate) fn layout_static_owned(
    module: &Module,
    func_id: FuncId,
    mut isel: StaticIselResult,
    alloc: &StaticRegAlloc,
    populate_arena_vecs: bool,
) -> Result<StaticLayoutResult, LowerError> {
    let func = module
        .func(func_id)
        .ok_or(LowerError::EmptyFunction(func_id))?;

    // Step 1: Resolve each normal edge's parallel phi copies into width-typed
    // `Mov` / `MovWide` / `MovObj` / `MovDyn` sequences in deterministic
    // `BTreeMap` order (`N20`).
    let mut edge_codes: BTreeMap<(BlockId, BlockId), Vec<StaticBytecode>> = BTreeMap::new();
    for (&edge, copies) in &alloc.phi_copies {
        if copies.is_empty() {
            continue;
        }
        let mut codes = Vec::with_capacity(copies.len());
        emit_typed_parallel_copies(
            func_id,
            copies,
            &alloc.allocation,
            &alloc.reg_kinds,
            alloc.copy_temp,
            &mut codes,
        )?;
        if !codes.is_empty() {
            edge_codes.insert(edge, codes);
        }
    }

    // `N21`: Verify no phi copies remain on exception edges or non-terminator edges,
    // and collect all catch handler entry blocks (normal control flow must never
    // fall through directly into `handler_pc`, `ark_verifier` error 1002).
    let mut exception_edges: HashSet<(BlockId, BlockId)> = HashSet::new();
    let mut handler_blocks: HashSet<BlockId> = HashSet::new();
    for region in &func.try_regions {
        for catch in &region.catches {
            handler_blocks.insert(catch.handler);
        }
        for &try_bb in &region.protected {
            for catch in &region.catches {
                exception_edges.insert((try_bb, catch.handler));
            }
        }
    }
    for &(pred, succ) in edge_codes.keys() {
        if !block_succs(module, pred).contains(&succ) {
            if exception_edges.contains(&(pred, succ)) {
                return Err(LowerError::HandlerEdgeCopies {
                    func: func_id,
                    pred,
                    handler: succ,
                });
            }
            return Err(LowerError::InconsistentEdgeCopies {
                func: func_id,
                pred,
                succ,
            });
        }
    }

    // Step 2: Place edge copies, invert conditional branches when `true_dest`
    // falls through cleanly, and elide fallthrough `Jmp`s.
    let mut block_codes: HashMap<BlockId, Vec<StaticBytecode>> =
        HashMap::with_capacity(isel.block_codes.len());
    for (bb, codes) in isel.block_codes {
        block_codes.insert(bb, codes);
    }
    let mut copy_shift: HashMap<BlockId, (usize, usize)> = HashMap::new();
    let mut trampolines: Vec<(BlockId, Vec<StaticBytecode>)> = Vec::new();

    for (i, &bb) in alloc.rpo.iter().enumerate() {
        let next_bb = alloc.rpo.get(i + 1).copied();
        let Some(block_data) = module.block(bb) else {
            continue;
        };
        let term = block_data
            .insts
            .last()
            .and_then(|&iid| module.inst(iid).map(|n| &n.op));

        let can_fallthrough_to = |dest: BlockId| -> bool {
            next_bb == Some(dest)
                && !handler_blocks.contains(&dest)
                && isel.handler_prologue_len.get(&dest).copied().unwrap_or(0) == 0
        };

        match term {
            Some(Op::CondBranch {
                true_dest,
                false_dest,
                ..
            }) => {
                let (true_dest, false_dest) = (*true_dest, *false_dest);
                let true_copies = edge_codes.get(&(bb, true_dest));
                let false_copies = edge_codes.get(&(bb, false_dest));

                let Some(codes) = block_codes.get_mut(&bb) else {
                    continue;
                };

                if isel.invertible_cond_blocks.contains(&bb)
                    && true_copies.is_none()
                    && true_dest != false_dest
                    && can_fallthrough_to(true_dest)
                {
                    let false_target = match false_copies {
                        Some(copies) => add_static_trampoline(&mut trampolines, copies, false_dest),
                        None => false_dest,
                    };
                    if let Some(last) = codes.last_mut() {
                        invert_static_branch(last, false_target);
                    }
                    continue;
                }

                let true_target = match true_copies {
                    Some(copies) => add_static_trampoline(&mut trampolines, copies, true_dest),
                    None => true_dest,
                };
                let false_target = false_copies
                    .map(|copies| add_static_trampoline(&mut trampolines, copies, false_dest));

                if let Some(last) = codes.last_mut() {
                    rewrite_static_branch_target(last, true_target);
                }
                if let Some(tramp) = false_target {
                    codes.push(StaticBytecode::Jmp(Label(tramp.0)));
                } else if !can_fallthrough_to(false_dest) {
                    codes.push(StaticBytecode::Jmp(Label(false_dest.0)));
                }
            }

            Some(term_op @ Op::Switch(data)) if !data.cases.is_empty() => {
                let switch_start_pc = isel
                    .block_inst_pcs
                    .get(&bb)
                    .and_then(|pcs| pcs.last())
                    .map_or(0, |&(_, pc)| pc);
                let Some(codes) = block_codes.get_mut(&bb) else {
                    continue;
                };

                let mut succ_tramp: HashMap<BlockId, BlockId> = HashMap::new();
                for &succ in normal_succs(term_op).as_slice() {
                    if let Some(copies) = edge_codes.get(&(bb, succ)) {
                        let tramp = add_static_trampoline(&mut trampolines, copies, succ);
                        succ_tramp.insert(succ, tramp);
                    }
                }

                if !succ_tramp.is_empty() {
                    let start_pc = switch_start_pc.min(codes.len());
                    let end_cases = codes.len().saturating_sub(1);
                    for bc in &mut codes[start_pc..end_cases] {
                        if let Some(lbl) = branch_label_mut(bc)
                            && let Some(&tramp) = succ_tramp.get(&BlockId::new(lbl.0))
                        {
                            *lbl = Label(tramp.0);
                        }
                    }
                }

                if let Some(&tramp) = succ_tramp.get(&data.default_dest) {
                    if let Some(last) = codes.last_mut() {
                        rewrite_static_branch_target(last, tramp);
                    }
                } else if can_fallthrough_to(data.default_dest)
                    && codes.len() >= 2
                    && matches!(
                        codes.last(),
                        Some(StaticBytecode::Jmp(l)) if l.0 == data.default_dest.0
                    )
                {
                    codes.pop();
                }
            }

            _ => {
                let mut copy_codes: Vec<StaticBytecode> = Vec::new();
                for (_, codes) in
                    edge_codes.range((bb, BlockId::new(0))..=(bb, BlockId::new(u32::MAX)))
                {
                    copy_codes.extend_from_slice(codes);
                }
                let Some(codes) = block_codes.get_mut(&bb) else {
                    continue;
                };
                if !copy_codes.is_empty() {
                    let insert_pos = codes.len().saturating_sub(1);
                    let copy_len = copy_codes.len();
                    codes.splice(insert_pos..insert_pos, copy_codes);
                    copy_shift.insert(bb, (insert_pos, copy_len));
                }

                let fallthrough_dest = match term {
                    Some(Op::Branch { dest }) => Some(*dest),
                    Some(Op::Switch(data)) if data.cases.is_empty() => Some(data.default_dest),
                    _ => None,
                };
                if let Some(dest) = fallthrough_dest
                    && can_fallthrough_to(dest)
                    && codes.len() >= 2
                    && matches!(codes.last(), Some(StaticBytecode::Jmp(l)) if l.0 == dest.0)
                {
                    codes.pop();
                }
            }
        }
    }

    // Step 3: Flatten blocks in RPO order, followed by trampolines.
    let single_block_reuse = alloc.rpo.len() == 1 && trampolines.is_empty();
    let total_bytecodes: usize = if single_block_reuse {
        0
    } else {
        alloc
            .rpo
            .iter()
            .filter_map(|bb| block_codes.get(bb))
            .map(Vec::len)
            .sum::<usize>()
            + trampolines.iter().map(|(_, c)| c.len()).sum::<usize>()
    };
    let mut flat: Vec<StaticBytecode> = Vec::with_capacity(total_bytecodes);
    let mut block_spans: HashMap<BlockId, (usize, usize)> = HashMap::with_capacity(alloc.rpo.len());
    let mut jump_targets: HashMap<u32, usize> =
        HashMap::with_capacity(alloc.rpo.len() + trampolines.len() + isel.internal_labels.len());
    let total_inst_pcs: usize = isel.block_inst_pcs.values().map(Vec::len).sum();
    let mut inst_pcs: HashMap<InstId, u32> = HashMap::with_capacity(total_inst_pcs);

    for &bb in &alloc.rpo {
        let start = flat.len();
        if let Some(mut codes) = block_codes.remove(&bb) {
            if single_block_reuse && flat.is_empty() {
                flat = codes;
            } else {
                flat.append(&mut codes);
            }
        }
        let end = flat.len();
        if end == start {
            return Err(LowerError::ZeroExtentBlock {
                func: func_id,
                block: bb,
            });
        }
        block_spans.insert(bb, (start, end));
        let prol_len = isel.handler_prologue_len.get(&bb).copied().unwrap_or(0);
        jump_targets.insert(bb.0, (start + prol_len).min(end - 1));

        if let Some(local_pcs) = isel.block_inst_pcs.remove(&bb) {
            let shift = copy_shift.get(&bb).copied();
            for (iid, local_pc) in local_pcs {
                let adjusted = match shift {
                    Some((insert_pos, copy_len)) if local_pc >= insert_pos => local_pc + copy_len,
                    _ => local_pc,
                };
                inst_pcs.insert(iid, (start + adjusted) as u32);
            }
        }
    }

    for &(lbl, bb, local_pc) in &isel.internal_labels {
        if let Some(&(start, _)) = block_spans.get(&bb) {
            // `done_lbl` of a block-trailing `StaticCompare` has
            // `local_pc == insert_pos` and must land *before* any spliced
            // block-end phi copies rather than skipping over them (`>` not `>=`).
            let adjusted = match copy_shift.get(&bb).copied() {
                Some((insert_pos, copy_len)) if local_pc > insert_pos => local_pc + copy_len,
                _ => local_pc,
            };
            jump_targets.insert(lbl, start + adjusted);
        }
    }
    for (key, mut codes) in trampolines {
        jump_targets.insert(key.0, flat.len());
        flat.append(&mut codes);
    }

    // Step 4: Resolve all jump targets to flat instruction indices.
    for bc in &mut flat {
        if let Some(lbl) = branch_label_mut(bc) {
            let target = lbl.0;
            let &off = jump_targets
                .get(&target)
                .ok_or(LowerError::UnresolvedLabel {
                    func: func_id,
                    target,
                })?;
            *lbl = Label(off as u32);
        }
    }

    // Step 5: Reconstruct IR-typed try/catch instruction-index ranges.
    let try_blocks = reconstruct_static_try_blocks(module, func_id, &block_spans, &flat);

    // Step 6: Build arena-indexed `block_offsets` & `inst_first_bc` vectors when
    // requested by single-function callers (`lower_static_function*`).
    let (block_offsets, inst_first_bc) = if populate_arena_vecs {
        let mut bo = vec![None; module.blocks.len()];
        for (&bb, &(start, _)) in &block_spans {
            if let Some(slot) = bo.get_mut(bb.index()) {
                *slot = Some(start as u32);
            }
        }
        let mut ifb = vec![None; module.insts.len()];
        for (&iid, &pc) in &inst_pcs {
            if let Some(slot) = ifb.get_mut(iid.index()) {
                *slot = Some(pc);
            }
        }
        (bo, ifb)
    } else {
        (Vec::new(), Vec::new())
    };

    Ok(StaticLayoutResult {
        bytecodes: flat,
        num_vregs: alloc.num_vregs,
        num_args: alloc.num_args,
        try_blocks,
        block_offsets,
        inst_first_bc,
        inst_pcs,
        entities: isel.entities,
    })
}

fn add_static_trampoline(
    trampolines: &mut Vec<(BlockId, Vec<StaticBytecode>)>,
    copies: &[StaticBytecode],
    succ: BlockId,
) -> BlockId {
    let key = BlockId::new(u32::MAX - 1 - trampolines.len() as u32);
    let mut codes = Vec::with_capacity(copies.len() + 1);
    codes.extend_from_slice(copies);
    codes.push(StaticBytecode::Jmp(Label(succ.0)));
    trampolines.push((key, codes));
    key
}

#[inline]
fn branch_label_mut(bc: &mut StaticBytecode) -> Option<&mut Label> {
    use StaticBytecode::*;
    match bc {
        Jmp(l)
        | Jeqz(l)
        | Jnez(l)
        | Jltz(l)
        | Jgtz(l)
        | Jlez(l)
        | Jgez(l)
        | JeqzObj(l)
        | JnezObj(l)
        | Jeq(_, l)
        | Jne(_, l)
        | Jlt(_, l)
        | Jgt(_, l)
        | Jle(_, l)
        | Jge(_, l)
        | JeqObj(_, l)
        | JneObj(_, l) => Some(l),
        _ => None,
    }
}

fn rewrite_static_branch_target(bc: &mut StaticBytecode, target: BlockId) {
    if let Some(lbl) = branch_label_mut(bc) {
        *lbl = Label(target.0);
    }
}

fn invert_static_branch(bc: &mut StaticBytecode, target: BlockId) {
    use StaticBytecode::*;
    let l = Label(target.0);
    *bc = match *bc {
        Jeqz(_) => Jnez(l),
        Jnez(_) => Jeqz(l),
        Jltz(_) => Jgez(l),
        Jgez(_) => Jltz(l),
        Jlez(_) => Jgtz(l),
        Jgtz(_) => Jlez(l),
        JeqzObj(_) => JnezObj(l),
        JnezObj(_) => JeqzObj(l),
        Jeq(r, _) => Jne(r, l),
        Jne(r, _) => Jeq(r, l),
        Jlt(r, _) => Jge(r, l),
        Jge(r, _) => Jlt(r, l),
        Jle(r, _) => Jgt(r, l),
        Jgt(r, _) => Jle(r, l),
        JeqObj(r, _) => JneObj(r, l),
        JneObj(r, _) => JeqObj(r, l),
        _ => {
            rewrite_static_branch_target(bc, target);
            return;
        }
    };
}

#[inline]
const fn needs_verifier_try_exclusion(bc: &StaticBytecode) -> bool {
    !matches!(bc.exception_mask(), StaticExceptionType::X_NONE) && !static_may_throw_ir(bc)
}

/// Reconstruct [`LoweredTryBlock`] entries for `Dialect::StaticArkTS`:
/// - Emits `LoweredCatchBlock::len = 0` (`CatchBlock.code_size == 0`, matching
///   `es2panda`), so Panda `ark_verifier` never classifies the entry block of a
///   multi-block or shared-continuation handler as a closed island rejecting
///   valid jumps (`Verifier error 1003`).
/// - Aligns protected `[start, start + len)` spans with `erek_ir::regalloc` /
///   `N21` write-through liveness (`Verifier error 30`): blocks without any
///   IR-throwing bytecode (`static_may_throw_ir`) are omitted when the region
///   has throwing blocks, and any leading pre-throw prefix containing one of
///   the 5 non-IR-throwing yet verifier-throwing bytecodes (`lda.str`,
///   `lda.const`, `lda.type`, `isinstance`, `ets.typeof`) advances `start` to
///   the block's first IR-throwing bytecode (after pre-throw `N21` stores).
fn reconstruct_static_try_blocks(
    module: &Module,
    func_id: FuncId,
    block_spans: &HashMap<BlockId, (usize, usize)>,
    flat: &[StaticBytecode],
) -> Vec<LoweredTryBlock> {
    let mut try_blocks = Vec::new();
    let Some(func) = module.func(func_id) else {
        return try_blocks;
    };

    for region in &func.try_regions {
        if region.protected.is_empty() || region.catches.is_empty() {
            continue;
        }

        let catches: Vec<LoweredCatchBlock> = region
            .catches
            .iter()
            .filter_map(|ch| {
                let &(handler_start, _) = block_spans.get(&ch.handler)?;
                Some(LoweredCatchBlock {
                    type_class: ch.type_class,
                    handler: handler_start as u32,
                    len: 0,
                })
            })
            .collect();
        if catches.is_empty() {
            continue;
        }

        let runs = erek_ir::regalloc::merge_try_block_ranges(&region.protected, |bb| {
            let &(s, e) = block_spans.get(&bb)?;
            let e = e.min(flat.len());
            if s >= e {
                return None;
            }
            let rel_first_throw = flat[s..e].iter().position(static_may_throw_ir)?;
            let adj_start = if flat[s..s + rel_first_throw]
                .iter()
                .any(needs_verifier_try_exclusion)
            {
                s + rel_first_throw
            } else {
                s
            };
            (adj_start < e).then_some((adj_start as u32, e as u32))
        });

        if !runs.is_empty() {
            for (start, end) in runs {
                try_blocks.push(LoweredTryBlock {
                    start,
                    len: end - start,
                    catches: catches.clone(),
                });
            }
            continue;
        }

        // Degenerate non-throwing `TryRegion`: preserve a non-verifier-throwing
        // (`X_NONE`) span so `region.catches` retains its `.catch` entry on
        // round-trip re-lifting without synthesizing unmodeled verifier edges.
        let raw_runs = erek_ir::regalloc::merge_try_block_ranges(&region.protected, |bb| {
            block_spans.get(&bb).map(|&(s, e)| (s as u32, e as u32))
        });
        let mut fallback_spans: Vec<(u32, u32)> = Vec::new();
        for &(run_start, run_end) in &raw_runs {
            let s = run_start as usize;
            let e = (run_end as usize).min(flat.len());
            let mut seg_start = s;
            for (offset, bc) in flat[s..e].iter().enumerate() {
                let pc = s + offset;
                if needs_verifier_try_exclusion(bc) {
                    if seg_start < pc {
                        fallback_spans.push((seg_start as u32, pc as u32));
                    }
                    seg_start = pc + 1;
                }
            }
            if seg_start < e {
                fallback_spans.push((seg_start as u32, e as u32));
            }
        }
        let chosen = if !fallback_spans.is_empty() {
            &fallback_spans
        } else {
            &raw_runs
        };
        for &(start, end) in chosen {
            if start < end {
                try_blocks.push(LoweredTryBlock {
                    start,
                    len: end - start,
                    catches: catches.clone(),
                });
            }
        }
    }

    try_blocks
}
