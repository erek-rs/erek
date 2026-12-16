//! Width-typed `Dialect::StaticArkTS` register allocation and frame layout
//! (`design/static-core.md` §7.4).
//!
//! Wraps [`erek_ir::regalloc`] (`DomColorer` + `N21` `HandlerStorePlan` +
//! `verify_coloring_with_hooks`) without duplicating SSA dominance coloring or
//! CSSA isolation, adapting the `static_core` register frame ABI:
//! - Local virtual registers occupy `0 .. num_vregs`;
//! - Incoming parameters occupy `num_vregs .. num_vregs + num_args`
//!   (`param_reg(i) = num_vregs + i`, where `params[0]` is `this` on non-`STATIC`
//!   methods and `<ctor>`);
//! - Total addressable `u16` frame size is `num_vregs + num_args <= 65536`;
//! - Low scratch registers `v0, v1, v2` (`<= 15`) are reserved on demand when
//!   any `u4` operand (`newarr`, `starr*`, `fstarr*`, `ets.equals`,
//!   `ets.strictequals`), `u8` operand (`>= 256`), `any.stbyidx` index
//!   conversion, `Switch` scratch comparison, or `Op::Unreachable` requires
//!   low-register routing;
//! - Consecutive `.range` call argument window `call_window_base .. +max_args`
//!   (`call_window_base <= 255`, in practice `0` or `3`) is reserved whenever
//!   any call passes `> 4` arguments (`>= 2` for `any.call.*`) or any `<= 4`-arg
//!   call has an argument colored to a register `>= 16`;
//! - A single `copy_temp` slot (`u16`) is reserved at `num_vregs - 1` whenever
//!   any normal-edge parallel phi copy or same-block `N21` handler-phi store has
//!   a slot-level cycle, sequentialized with exact [`RegKind`] width moves.

use std::collections::{BTreeMap, HashMap};

use erek_abc::isa::StaticBytecode;
use erek_ir::collections::DetHashMap;
#[cfg(debug_assertions)]
use erek_ir::regalloc::verify_coloring_with_hooks;
use erek_ir::regalloc::{
    ColorConfig, ColorError, ColorResult, HandlerStorePlan, allocate_registers_with_hooks,
};
use erek_ir::{
    BlockId, CallKind, ConstView, FuncId, Module, Op, StaticTy, SwitchCase, Ty, ValueId,
};

use super::fusion::{StaticFusion, resolve_any_call_this_target};
use super::reg_kind::{RegKind, RegKindMap};
use crate::lower::LowerError;
use crate::lower::copy_resolve::resolve_slot_copies;
use crate::lower::regalloc::RegSlot;

/// Number of low (`<= 15`) scratch registers reserved when needed (`v0, v1, v2`).
pub(crate) const STATIC_LOW_SCRATCH_COUNT: u16 = 3;

/// Maximum addressable virtual registers (`mov* v1:u16, v2:u16`).
const MAX_STATIC_FRAME_REGS: u32 = 65_536;

/// Complete register allocation result for a `Dialect::StaticArkTS` function.
#[derive(Debug)]
pub(crate) struct StaticRegAlloc {
    /// Reachable-first reverse post-order block sequence.
    pub(crate) rpo: Vec<BlockId>,
    /// Final SSA value → virtual register home (`0 .. num_vregs + num_args`).
    pub(crate) allocation: DetHashMap<ValueId, u16>,
    /// Width/storage-class classification of every SSA value in the function.
    pub(crate) reg_kinds: RegKindMap,
    /// Normal-edge parallel phi copies `(pred, succ) -> [(src_val, dst_phi_val)]`.
    pub(crate) phi_copies: BTreeMap<(BlockId, BlockId), Vec<(ValueId, ValueId)>>,
    /// Partitioned `N21` write-through schedule (`at_block_entry`, `after_inst`, `after_def`).
    pub(crate) store_plan: HandlerStorePlan,
    /// Local virtual register count (`v0 .. v[num_vregs - 1]`).
    pub(crate) num_vregs: u32,
    /// Incoming parameter register count (`v[num_vregs .. num_vregs + num_args - 1]`).
    pub(crate) num_args: u32,
    /// Optional `u16` temporary register for breaking parallel copy cycles.
    pub(crate) copy_temp: Option<u16>,
    /// Optional base (`0`, when active) of the 3 reserved low scratch registers `v0..v3`.
    pub(crate) low_scratch_base: Option<u16>,
    /// Optional base (`<= 255`, `0` or `3`) of the consecutive `.range` argument window.
    pub(crate) call_window_base: Option<u16>,
    /// Reserved slot count of the consecutive `.range` argument window (`0` when absent).
    pub(crate) call_window_len: usize,
}

/// Allocate width-typed virtual registers for a static function.
pub(crate) fn allocate_static(
    module: &Module,
    func_id: FuncId,
    fusion: &StaticFusion,
) -> Result<StaticRegAlloc, LowerError> {
    let func = module
        .func(func_id)
        .ok_or(LowerError::EmptyFunction(func_id))?;
    if func.blocks.is_empty() {
        return Err(LowerError::EmptyFunction(func_id));
    }

    let num_args =
        u32::try_from(func.params.len()).map_err(|_| LowerError::RegisterOverflow(func_id))?;
    if num_args > MAX_STATIC_FRAME_REGS {
        return Err(LowerError::RegisterOverflow(func_id));
    }

    let mut reg_kinds = RegKindMap::compute(module, func_id);
    let scan = scan_function_needs(module, func_id, func, fusion, &reg_kinds)?;

    let mut need_low_scratch = scan.always_needs_low_scratch;
    let mut call_window_len = scan.mandatory_range_args;

    // Precolor incoming parameters at `p_base .. p_base + num_args` (top of
    // the `u16` color space) during `DomColorer`, then bijectively compact
    // `p_base + i -> num_vregs + i` once the exact local register high-water
    // mark `num_vregs` is known.
    let p_base_u32 = MAX_STATIC_FRAME_REGS - num_args;
    let mut precolored: Vec<(ValueId, u16)> = Vec::with_capacity(func.params.len());
    for (i, &pval) in func.params.iter().enumerate() {
        precolored.push((pval, (p_base_u32 + i as u32) as u16));
    }

    // Monotonic bounded fixpoint loop over `(need_low_scratch, call_window_len)`.
    // Reserving `low_scratch` (`+3`) or `call_window` (`+W`) shifts all colored
    // local registers upward, which can push a previously-`< 16` `u4` operand or
    // wider short-call argument across `16` (as in `std.core.Map::rehash`), or
    // push a previously-`< 256` operand across `256`. Re-verifying the finalized
    // coloring until both reservations stabilize prevents any cascading shift
    // from overrunning `call_window` or lacking low scratch slots.
    for attempt in 0..6u8 {
        let low_scratch_base = need_low_scratch.then_some(0u16);
        let prefix_after_scratch = if need_low_scratch {
            STATIC_LOW_SCRATCH_COUNT
        } else {
            0
        };

        let (call_window_base, total_reserved_prefix) = if call_window_len > 0 {
            if prefix_after_scratch > 255 {
                return Err(LowerError::CallWindowOverflow(func_id));
            }
            let win_u16 = u16::try_from(call_window_len)
                .map_err(|_| LowerError::RegisterOverflow(func_id))?;
            let end = prefix_after_scratch
                .checked_add(win_u16)
                .ok_or(LowerError::RegisterOverflow(func_id))?;
            (Some(prefix_after_scratch), end)
        } else {
            (None, prefix_after_scratch)
        };

        if u32::from(total_reserved_prefix) + num_args > MAX_STATIC_FRAME_REGS {
            return Err(LowerError::RegisterOverflow(func_id));
        }

        let mut forbidden: Vec<(u16, u16)> = Vec::new();
        if total_reserved_prefix > 0 {
            forbidden.push((0, total_reserved_prefix));
        }

        let cfg = ColorConfig::accumulator_vm(MAX_STATIC_FRAME_REGS, &precolored, &forbidden);
        let color_res = allocate_registers_with_hooks(module, func_id, &cfg, fusion).map_err(
            |err| match err {
                ColorError::EmptyFunction(_) => LowerError::EmptyFunction(func_id),
                ColorError::RegisterOverflow { .. } => LowerError::RegisterOverflow(func_id),
            },
        )?;

        #[cfg(debug_assertions)]
        debug_assert_eq!(
            verify_coloring_with_hooks(module, func_id, &color_res, &cfg, fusion),
            Ok(())
        );

        let finalized = finalize_frame_coloring(
            module,
            func_id,
            func,
            color_res,
            p_base_u32,
            num_args,
            total_reserved_prefix,
            low_scratch_base,
            call_window_base,
            call_window_len,
            reg_kinds,
            fusion,
        )?;

        let want_scratch = need_low_scratch
            || any_reg_ge_256(&finalized.allocation, finalized.num_vregs + num_args)
            || any_u4_operand_ge_16(module, func, fusion, &finalized.allocation);
        let promoted_win =
            needed_promoted_call_window(module, func, fusion, &finalized.allocation).unwrap_or(0);
        let want_window_len = call_window_len.max(promoted_win);

        if want_scratch == need_low_scratch && want_window_len == call_window_len {
            return Ok(finalized);
        }

        if attempt >= 4 {
            // Clamp directly to the lattice top `(true, max_any_call_args)` before
            // the final iteration so convergence is guaranteed in `<= 6` passes.
            need_low_scratch = true;
            call_window_len = want_window_len.max(scan.max_any_call_args);
        } else {
            need_low_scratch = want_scratch;
            call_window_len = want_window_len;
        }
        reg_kinds = finalized.reg_kinds;
    }

    Err(LowerError::RegisterOverflow(func_id))
}

#[expect(
    clippy::too_many_arguments,
    reason = "frame finalizer compacts sentinel parameter colors into num_vregs..num_vregs+num_args and verifies coloring"
)]
fn finalize_frame_coloring(
    module: &Module,
    func_id: FuncId,
    func: &erek_ir::FunctionData,
    mut color_res: ColorResult,
    p_base_u32: u32,
    num_args: u32,
    total_reserved_prefix: u16,
    low_scratch_base: Option<u16>,
    call_window_base: Option<u16>,
    call_window_len: usize,
    reg_kinds: RegKindMap,
    fusion: &StaticFusion,
) -> Result<StaticRegAlloc, LowerError> {
    let _ = (module, fusion);
    // Validate `N21` handler-phi completeness before slot remapping.
    for &(_, src, phi) in &color_res.handler_phi_stores {
        if !color_res.allocation.contains_key(&src) || !color_res.allocation.contains_key(&phi) {
            return Err(LowerError::HandlerPhiUncoalesced(func_id));
        }
    }

    let mut local_used: u32 = u32::from(total_reserved_prefix);
    for &c in color_res.allocation.values() {
        let cu = u32::from(c);
        if cu < p_base_u32 {
            local_used = local_used.max(cu + 1);
        }
    }

    let has_cycle = any_copy_needs_temp(&color_res);
    let (copy_temp, num_vregs) = if has_cycle {
        let temp_u16 =
            u16::try_from(local_used).map_err(|_| LowerError::RegisterOverflow(func_id))?;
        (Some(temp_u16), local_used + 1)
    } else {
        (None, local_used)
    };

    if num_vregs + num_args > MAX_STATIC_FRAME_REGS {
        return Err(LowerError::RegisterOverflow(func_id));
    }

    // Bijectively compact `p_base_u32 + i -> num_vregs + i`.
    if num_vregs != p_base_u32 {
        for c in color_res.allocation.values_mut() {
            let cu = u32::from(*c);
            if cu >= p_base_u32 {
                let param_offset = cu - p_base_u32;
                *c = (num_vregs + param_offset) as u16;
            }
        }
    }

    // Ensure every declared parameter is explicitly recorded at `num_vregs + i`
    // even if unused.
    for (i, &pval) in func.params.iter().enumerate() {
        color_res
            .allocation
            .insert(pval, (num_vregs + i as u32) as u16);
    }

    #[cfg(debug_assertions)]
    {
        color_res.num_colors_used = num_vregs + num_args;
        let remapped_pre: Vec<(ValueId, u16)> = func
            .params
            .iter()
            .enumerate()
            .map(|(i, &p)| (p, (num_vregs + i as u32) as u16))
            .collect();
        let mut forbidden: Vec<(u16, u16)> = Vec::new();
        if total_reserved_prefix > 0 {
            forbidden.push((0, total_reserved_prefix));
        }
        let verify_cfg =
            ColorConfig::accumulator_vm(MAX_STATIC_FRAME_REGS, &remapped_pre, &forbidden);
        debug_assert_eq!(
            verify_coloring_with_hooks(module, func_id, &color_res, &verify_cfg, fusion),
            Ok(())
        );
    }

    Ok(StaticRegAlloc {
        rpo: color_res.rpo,
        allocation: color_res.allocation,
        reg_kinds,
        phi_copies: color_res.phi_copies,
        store_plan: color_res.store_plan,
        num_vregs,
        num_args,
        copy_temp,
        low_scratch_base,
        call_window_base,
        call_window_len,
    })
}

fn is_f64_index_value(module: &Module, reg_kinds: &RegKindMap, val: ValueId) -> bool {
    if let Some(v) = module.value(val)
        && matches!(v.ty, Ty::Static(StaticTy::F64))
    {
        return true;
    }
    reg_kinds.of(val) == RegKind::Bits64
        && module
            .value(val)
            .is_none_or(|v| !matches!(v.ty, Ty::Static(StaticTy::I64 | StaticTy::U64)))
}

struct FunctionNeeds {
    always_needs_low_scratch: bool,
    mandatory_range_args: usize,
    max_any_call_args: usize,
}

fn scan_function_needs(
    module: &Module,
    func_id: FuncId,
    func: &erek_ir::FunctionData,
    fusion: &StaticFusion,
    reg_kinds: &RegKindMap,
) -> Result<FunctionNeeds, LowerError> {
    let mut always_needs_low_scratch = fusion.has_dead_reg_dest_alloc;
    let mut mandatory_range_args = 0usize;
    let mut max_any_call_args = 0usize;

    for &bb in &func.blocks {
        let Some(blk) = module.block(bb) else {
            continue;
        };
        for &iid in &blk.insts {
            if fusion.suppressed_insts.contains(&iid) {
                continue;
            }
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::Unreachable => {
                    always_needs_low_scratch = true;
                }
                Op::StorePropIdx { index, .. } => {
                    // `any.stbyidx v_obj, v_idx_f64` requires `v_idx` in an `f64`
                    // register; non-`f64` indices convert into low scratch `v1`.
                    if !is_f64_index_value(module, reg_kinds, *index) {
                        always_needs_low_scratch = true;
                    }
                }
                Op::Switch(data) => {
                    // Non-zero `I32` or `I64`/`U64`/`F32`/`F64`/`String` switch cases
                    // materialize case constants into a low scratch register for `Jeq*` / `*cmp`.
                    for &SwitchCase { value: cid, .. } in &data.cases {
                        if !matches!(
                            module.consts.get(cid),
                            Some(
                                ConstView::Int32(0)
                                    | ConstView::Bool(false)
                                    | ConstView::Int8(0)
                                    | ConstView::Null
                            )
                        ) {
                            always_needs_low_scratch = true;
                            break;
                        }
                    }
                }
                Op::CallStatic { args, .. } => {
                    let count = if fusion.initobj_ctor_to_new.contains_key(&iid) {
                        args.len().saturating_sub(1)
                    } else {
                        args.len()
                    };
                    max_any_call_args = max_any_call_args.max(count);
                    if count > 4 {
                        mandatory_range_args = mandatory_range_args.max(count);
                    }
                }
                Op::CallVirt { args, .. } | Op::EtsCallByName { args, .. } => {
                    let count = 1 + args.len();
                    max_any_call_args = max_any_call_args.max(count);
                    if count > 4 {
                        mandatory_range_args = mandatory_range_args.max(count);
                    }
                }
                Op::Call {
                    args,
                    kind: CallKind::Dynamic | CallKind::New,
                    ..
                } => {
                    if args.len() > 255 {
                        return Err(LowerError::CallArgcOverflow {
                            func: func_id,
                            argc: args.len(),
                        });
                    }
                    max_any_call_args = max_any_call_args.max(args.len());
                    if args.len() > 1 {
                        mandatory_range_args = mandatory_range_args.max(args.len());
                    }
                }
                _ => {}
            }
        }
    }

    Ok(FunctionNeeds {
        always_needs_low_scratch,
        mandatory_range_args,
        max_any_call_args,
    })
}

fn any_reg_ge_256(allocation: &DetHashMap<ValueId, u16>, total_frame: u32) -> bool {
    total_frame > 256 || allocation.values().any(|&r| r >= 256)
}

fn any_u4_operand_ge_16(
    module: &Module,
    func: &erek_ir::FunctionData,
    fusion: &StaticFusion,
    allocation: &DetHashMap<ValueId, u16>,
) -> bool {
    let reg_ge_16 = |v: ValueId| allocation.get(&v).is_some_and(|&r| r >= 16);
    for &bb in &func.blocks {
        let Some(blk) = module.block(bb) else {
            continue;
        };
        for &iid in &blk.insts {
            if fusion.suppressed_insts.contains(&iid) {
                continue;
            }
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            let needs_u4 = match &inst.op {
                Op::NewArray { len, .. } => reg_ge_16(*len) || inst.result.is_some_and(reg_ge_16),
                Op::StoreElem { arr, idx, .. } => reg_ge_16(*arr) || reg_ge_16(*idx),
                Op::EtsEquals { lhs, rhs, .. } => reg_ge_16(*lhs) || reg_ge_16(*rhs),
                _ => false,
            };
            if needs_u4 {
                return true;
            }
        }
    }
    false
}

fn needed_promoted_call_window(
    module: &Module,
    func: &erek_ir::FunctionData,
    fusion: &StaticFusion,
    allocation: &DetHashMap<ValueId, u16>,
) -> Option<usize> {
    let reg_ge_16 = |v: ValueId| allocation.get(&v).is_some_and(|&r| r >= 16);
    let mut max_promoted = 0usize;

    for &bb in &func.blocks {
        let Some(blk) = module.block(bb) else {
            continue;
        };
        for &iid in &blk.insts {
            if fusion.suppressed_insts.contains(&iid) {
                continue;
            }
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::CallStatic { args, .. } => {
                    let slice = if fusion.initobj_ctor_to_new.contains_key(&iid) {
                        &args[1..]
                    } else {
                        &args[..]
                    };
                    if slice.len() <= 4 && slice.iter().copied().any(reg_ge_16) {
                        max_promoted = max_promoted.max(slice.len());
                    }
                }
                Op::CallVirt { receiver, args, .. } | Op::EtsCallByName { receiver, args, .. } => {
                    let count = 1 + args.len();
                    if count <= 4 && (reg_ge_16(*receiver) || args.iter().copied().any(reg_ge_16)) {
                        max_promoted = max_promoted.max(count);
                    }
                }
                Op::Call {
                    callee,
                    this,
                    args,
                    kind,
                } if matches!(kind, CallKind::Dynamic | CallKind::New) && args.len() == 1 => {
                    let first_reg = if *kind == CallKind::Dynamic
                        && let Some((recv, _)) =
                            resolve_any_call_this_target(module, fusion, iid, *callee, *this)
                    {
                        recv
                    } else {
                        *callee
                    };
                    if reg_ge_16(first_reg) || reg_ge_16(args[0]) {
                        max_promoted = max_promoted.max(1);
                    }
                }
                _ => {}
            }
        }
    }

    (max_promoted > 0).then_some(max_promoted)
}

fn any_copy_needs_temp(res: &ColorResult) -> bool {
    let pairs_need_temp = |pairs: &[(ValueId, ValueId)]| -> bool {
        if pairs.len() < 2 {
            return false;
        }
        let slot_pairs: Vec<(RegSlot, RegSlot)> = pairs
            .iter()
            .filter_map(|&(s, d)| {
                let sr = *res.allocation.get(&s)?;
                let dr = *res.allocation.get(&d)?;
                Some((RegSlot::Reg(sr), RegSlot::Reg(dr)))
            })
            .collect();
        slot_pairs.len() >= 2 && resolve_slot_copies(&slot_pairs, None).is_err()
    };

    if res.phi_copies.values().any(|c| pairs_need_temp(c)) {
        return true;
    }
    if res
        .store_plan
        .block_entry_write_through
        .values()
        .any(|c| pairs_need_temp(c))
    {
        return true;
    }
    res.store_plan
        .inst_write_through
        .values()
        .any(|c| pairs_need_temp(c))
}

/// Sequentialize parallel `(src_val, dst_val)` copies at slot level using
/// [`resolve_slot_copies`] and emit width-exact `Mov` / `MovWide` / `MovObj` /
/// `MovDyn` instructions (including across heterogeneous `copy_temp` cycles).
pub(crate) fn emit_typed_parallel_copies(
    func_id: FuncId,
    pairs: &[(ValueId, ValueId)],
    allocation: &DetHashMap<ValueId, u16>,
    reg_kinds: &RegKindMap,
    copy_temp: Option<u16>,
    out: &mut Vec<StaticBytecode>,
) -> Result<(), LowerError> {
    if pairs.is_empty() {
        return Ok(());
    }

    let mut slot_pairs: Vec<(RegSlot, RegSlot)> = Vec::with_capacity(pairs.len());
    let mut dst_slot_kind: HashMap<u16, RegKind> = HashMap::with_capacity(pairs.len());
    let mut src_slot_kind: HashMap<u16, RegKind> = HashMap::with_capacity(pairs.len());

    for &(src_val, dst_val) in pairs {
        let Some(&s) = allocation.get(&src_val) else {
            continue;
        };
        let Some(&d) = allocation.get(&dst_val) else {
            continue;
        };
        if s == d {
            continue;
        }
        // Use the destination (`Phi`) value's `RegKind` as the canonical transfer
        // bank for both endpoints of this copy edge.
        let kind = reg_kinds.of(dst_val);
        slot_pairs.push((RegSlot::Reg(s), RegSlot::Reg(d)));
        dst_slot_kind.insert(d, kind);
        src_slot_kind.insert(s, kind);
    }

    if slot_pairs.is_empty() {
        return Ok(());
    }

    let temp_slot = copy_temp.map(RegSlot::Reg);
    let resolved = resolve_slot_copies(&slot_pairs, temp_slot)
        .map_err(|_| LowerError::MissingCopyTemp(func_id))?;

    let mut current_temp_kind = RegKind::Obj;
    for (RegSlot::Reg(s), RegSlot::Reg(d)) in resolved {
        let kind = if Some(d) == copy_temp {
            let k = src_slot_kind.get(&s).copied().unwrap_or(RegKind::Obj);
            current_temp_kind = k;
            k
        } else if Some(s) == copy_temp {
            dst_slot_kind.get(&d).copied().unwrap_or(current_temp_kind)
        } else {
            dst_slot_kind
                .get(&d)
                .or_else(|| src_slot_kind.get(&s))
                .copied()
                .unwrap_or(RegKind::Obj)
        };
        out.push(kind.emit_mov(d, s));
    }

    Ok(())
}
