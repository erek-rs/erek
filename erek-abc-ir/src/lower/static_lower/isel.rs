//! Instruction selection for `Dialect::StaticArkTS` (`design/static-core.md` §7.4).
//!
//! Mirrors `crate::lift::static_lift::translate` across all `Dialect::StaticArkTS`
//! SSA IR operations, tracking the physical accumulator (`AccState`) across
//! basic blocks, routing `u4` (`0..=15`) and `u8` (`0..=255`) register operands
//! through reserved low scratch slots `v0..v3` on demand, preserving IEEE-754
//! `NaN` parity on `Fcmpg` / `Fcmpl`, and compacting symbolic entity references
//! into dense `0..=65535` per-method indices in deterministic RPO emission order.

use std::collections::{HashMap, HashSet};

use erek_abc::isa::{EntityId, Imm, Label, Reg, StaticBytecode, StaticEntityKind};
use erek_ir::regalloc::RegAllocHooks;
use erek_ir::{
    BlockId, CallKind, ClassId, CmpOp, ConstId, ConstView, Edge, EdgeKind, EtsAsyncKind, FieldId,
    FuncId, InstId, Module, Op, PhiInput, StaticBinOp, StaticCmpOp, StaticCmpTy, StaticElemTy,
    StaticScalarTy, StaticTy, StaticUnOp, SwitchCase, SwitchData, Sym, Ty, ValueDef, ValueId,
};

use super::fusion::{StaticFusion, resolve_any_call_this_target};
use super::reg_kind::{RegKind, abi_ty_reg_kind, elem_reg_kind, scalar_reg_kind};
use super::regalloc::{StaticRegAlloc, emit_typed_parallel_copies};
use crate::lower::{LowerError, regalloc as dyn_regalloc};

/// Symbolic IR-level target for a [`StaticBytecode`] entity operand.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SymbolicStaticEntity {
    /// String constant or property name (`StaticEntityKind::StringId`).
    String(Sym),
    /// Class or array type descriptor (`StaticEntityKind::TypeId`).
    Type(ClassId),
    /// Direct or virtual method (`StaticEntityKind::MethodId`).
    Method(FuncId),
    /// Direct or static field (`StaticEntityKind::FieldId`).
    Field {
        /// Owning IR class.
        class: ClassId,
        /// Field index within `class.fields`.
        field: FieldId,
    },
    /// Literal array constant (`StaticEntityKind::LiteralarrayId`).
    LiteralArray(ConstId),
    /// Structural union/interface property access (`ets.ldobj.name*` / `ets.stobj.name*`).
    ByNameField {
        /// Field identifier symbol.
        name: Sym,
        /// Required field storage class (`Bits32`, `Bits64`, or `Obj`).
        kind: RegKind,
    },
    /// Structural union/interface method call (`ets.call.name*`).
    ByNameMethod {
        /// Method identifier symbol.
        name: Sym,
        /// Storage classes of explicit arguments (excluding `receiver`).
        arg_kinds: Box<[RegKind]>,
        /// Storage class of return value (`None` when void).
        ret_kind: Option<RegKind>,
    },
}

/// Deterministic per-method entity table compacting `(StaticEntityKind, SymbolicStaticEntity)`
/// into dense `0, 1, 2, ...` local IDs (`N20`).
#[derive(Debug, Default)]
pub(crate) struct SymbolicEntityPool {
    next_type: u32,
    next_method: u32,
    next_field: u32,
    next_string: u32,
    next_lit: u32,
    dedup: HashMap<(StaticEntityKind, SymbolicStaticEntity), u32>,
    /// Ordered `(kind, local_id, target)` records in deterministic first-appearance order.
    pub(crate) entries: Vec<(StaticEntityKind, u32, SymbolicStaticEntity)>,
}

impl SymbolicEntityPool {
    fn intern(
        &mut self,
        func_id: FuncId,
        kind: StaticEntityKind,
        ent: SymbolicStaticEntity,
    ) -> Result<EntityId, LowerError> {
        let key = (kind, ent);
        if let Some(&id) = self.dedup.get(&key) {
            return Ok(EntityId(id));
        }
        let counter = match kind {
            StaticEntityKind::TypeId => &mut self.next_type,
            StaticEntityKind::MethodId => &mut self.next_method,
            StaticEntityKind::FieldId => &mut self.next_field,
            StaticEntityKind::StringId => &mut self.next_string,
            StaticEntityKind::LiteralarrayId => &mut self.next_lit,
        };
        let id = *counter;
        // `TypeId`, `MethodId`, `LiteralarrayId`, and `u16`-slot `FieldId`
        // instructions require `id <= 65535`; `StringId` uses 32-bit `id_32`
        // slots in `static_core`, though we still guard `u32::MAX`.
        if kind != StaticEntityKind::StringId && id > u32::from(u16::MAX) {
            return Err(LowerError::EntityIndexOverflow(func_id));
        }
        *counter = counter
            .checked_add(1)
            .ok_or(LowerError::EntityIndexOverflow(func_id))?;
        let sym_clone = key.1.clone();
        self.dedup.insert(key, id);
        self.entries.push((kind, id, sym_clone));
        Ok(EntityId(id))
    }
}

/// Per-function output of static instruction selection.
#[derive(Debug)]
pub(crate) struct StaticIselResult {
    /// Bytecodes per basic block in RPO order.
    pub(crate) block_codes: Vec<(BlockId, Vec<StaticBytecode>)>,
    /// Per-block `(InstId, local_pc)` map for debug info and `inst_first_bc`.
    pub(crate) block_inst_pcs: HashMap<BlockId, Vec<(InstId, usize)>>,
    /// Intra-block synthetic `(label_id, block, local_pc)` targets for standalone `StaticCompare`.
    pub(crate) internal_labels: Vec<(u32, BlockId, usize)>,
    /// Leading `ExceptionParam`-homing instruction count per catch handler block.
    pub(crate) handler_prologue_len: HashMap<BlockId, usize>,
    /// Blocks ending in a conditional zero-jump (`Jeqz`/`Jnez`/`Jltz`/`Jlez`/`Jgtz`/`Jgez`
    /// or `JeqzObj`/`JnezObj`) whose sense can be inverted when `true_dest` falls through.
    pub(crate) invertible_cond_blocks: HashSet<BlockId>,
    /// Deduplicated per-method symbolic static entities.
    pub(crate) entities: Vec<(StaticEntityKind, u32, SymbolicStaticEntity)>,
}

/// Tracked physical accumulator content at a program point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AccState {
    Unknown,
    Holds(ValueId, RegKind),
}

fn meet_acc_state(preds: &[Edge], exit_states: &HashMap<BlockId, AccState>) -> AccState {
    let mut meet: Option<AccState> = None;
    for edge in preds {
        let s = exit_states
            .get(&edge.from)
            .copied()
            .unwrap_or(AccState::Unknown);
        meet = Some(match (meet, s) {
            (None, st) => st,
            (Some(a), b) if a == b => a,
            _ => AccState::Unknown,
        });
    }
    meet.unwrap_or(AccState::Unknown)
}

/// Run static instruction selection over `func_id`.
pub(crate) fn select_static(
    module: &Module,
    func_id: FuncId,
    alloc: &StaticRegAlloc,
    fusion: &StaticFusion,
) -> Result<StaticIselResult, LowerError> {
    let func = module
        .func(func_id)
        .ok_or(LowerError::EmptyFunction(func_id))?;
    let entry_block = func.entry().ok_or(LowerError::EmptyFunction(func_id))?;

    let mut handler_exc: HashMap<BlockId, Vec<ValueId>> = HashMap::new();
    for region in &func.try_regions {
        for catch in &region.catches {
            let list = handler_exc.entry(catch.handler).or_default();
            if !list.contains(&catch.exception) {
                list.push(catch.exception);
            }
        }
    }
    let handler_blocks: HashSet<BlockId> = func
        .try_regions
        .iter()
        .flat_map(|r| r.catches.iter().map(|c| c.handler))
        .collect();

    let is_own_exc_on_exc_edge = |bb: BlockId, edge: Edge, v: ValueId| -> bool {
        let is_own = handler_exc.get(&bb).is_some_and(|excs| excs.contains(&v))
            || module
                .value(v)
                .is_some_and(|val| val.def == ValueDef::ExceptionParam(bb));
        if !is_own {
            return false;
        }
        edge.kind == EdgeKind::Exceptional
            || (handler_blocks.contains(&bb)
                && !erek_ir::cfg::block_succs(module, edge.from).contains(&bb))
    };

    // Count all unsuppressed value uses (including Phi incoming edges) so we
    // only store `acc` to a destination register when the result is live/used
    // and know whether a fused `initobj*` result has uses past `<ctor>`.
    let mut use_counts: HashMap<ValueId, u32> = HashMap::new();
    for &bb in &alloc.rpo {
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
            if let Op::Phi { entries } = &inst.op {
                for &PhiInput { edge, value: v } in entries {
                    if !fusion.suppressed_values.contains(&v)
                        && !is_own_exc_on_exc_edge(bb, edge, v)
                    {
                        *use_counts.entry(v).or_insert(0) += 1;
                    }
                }
                continue;
            }
            fusion.for_each_effective_operand(module, iid, &mut |v| {
                *use_counts.entry(v).or_insert(0) += 1;
            });
        }
    }

    let mut entry_consts = dyn_regalloc::frame_init_consts(module, func_id);
    entry_consts.sort_unstable_by(|a, b| b.cmp(a));

    let mut ctx = StaticIselCtx {
        module,
        func_id,
        func,
        alloc,
        fusion,
        use_counts: &use_counts,
        pool: SymbolicEntityPool::default(),
        any_ic_counter: 0,
        next_internal_label: 0x8000_0000,
        internal_labels: Vec::new(),
        invertible_cond_blocks: HashSet::new(),
    };

    let mut block_codes: Vec<(BlockId, Vec<StaticBytecode>)> = Vec::with_capacity(alloc.rpo.len());
    let mut block_inst_pcs: HashMap<BlockId, Vec<(InstId, usize)>> =
        HashMap::with_capacity(alloc.rpo.len());
    let mut handler_prologue_len: HashMap<BlockId, usize> = HashMap::new();
    let mut exit_states: HashMap<BlockId, AccState> = HashMap::new();

    for &bb in &alloc.rpo {
        let Some(block) = module.block(bb) else {
            continue;
        };
        let mut codes: Vec<StaticBytecode> = Vec::new();
        let mut inst_pcs: Vec<(InstId, usize)> = Vec::with_capacity(block.insts.len());

        let has_exc_pred = block.preds.iter().any(|e| e.kind == EdgeKind::Exceptional);
        let mut acc = if bb == entry_block || handler_blocks.contains(&bb) || has_exc_pred {
            AccState::Unknown
        } else {
            meet_acc_state(&block.preds, &exit_states)
        };

        // 1. Catch handler prologue: thrown exception arrives in `acc` (`Obj`).
        //    Home `acc` immediately into every colored `ExceptionParam(bb)` and
        //    every used `Phi` in `bb` taking `ExceptionParam(bb)` on an
        //    `Exceptional` edge (`#100`), BEFORE any other instruction touches `acc`.
        if handler_exc.contains_key(&bb) || has_exc_pred {
            let has_normal_pred = block.preds.iter().any(|e| e.kind == EdgeKind::Normal);
            let prol_start = codes.len();
            let mut homed_slots: Vec<u16> = Vec::new();
            let mut last_homed: Option<ValueId> = None;

            if let Some(excs) = handler_exc.get(&bb) {
                for &exc in excs {
                    if let Some(&dst) = alloc.allocation.get(&exc) {
                        if !homed_slots.contains(&dst) {
                            homed_slots.push(dst);
                            ctx.emit_sta_reg(dst, RegKind::Obj, &mut codes)?;
                        }
                        last_homed = Some(exc);
                    }
                }
            }

            for &iid in &block.insts {
                let Some(phi_inst) = module.inst(iid) else {
                    break;
                };
                let Op::Phi { entries } = &phi_inst.op else {
                    break;
                };
                let Some(res) = phi_inst.result else {
                    continue;
                };
                if !ctx.is_used(res) {
                    continue;
                }
                if entries
                    .iter()
                    .any(|&PhiInput { edge, value: src }| is_own_exc_on_exc_edge(bb, edge, src))
                {
                    let dst = ctx.reg_of(res)?;
                    if !homed_slots.contains(&dst) {
                        homed_slots.push(dst);
                        ctx.emit_sta_reg(dst, RegKind::Obj, &mut codes)?;
                    }
                    last_homed = Some(res);
                }
            }

            let prol_len = codes.len() - prol_start;
            if prol_len > 0 {
                handler_prologue_len.insert(bb, prol_len);
            }
            acc = if !has_normal_pred {
                last_homed.map_or(AccState::Unknown, |v| AccState::Holds(v, RegKind::Obj))
            } else {
                AccState::Unknown
            };
        }

        // 2. Block-entry `N21` write-through stores (`Mov*` has `acc: none`).
        let entry_stores = alloc.store_plan.at_block_entry(bb);
        if !entry_stores.is_empty() {
            emit_typed_parallel_copies(
                func_id,
                entry_stores,
                &alloc.allocation,
                &alloc.reg_kinds,
                alloc.copy_temp,
                &mut codes,
            )?;
        }

        // 3. Entry-block frame-init constants (`ValueDef::Const`) + parameter `N21` stores.
        if bb == entry_block {
            for &pval in &func.params {
                let p_stores = alloc.store_plan.after_def(bb, pval);
                if !p_stores.is_empty() {
                    let pairs: Vec<(ValueId, ValueId)> =
                        p_stores.iter().map(|&phi| (pval, phi)).collect();
                    emit_typed_parallel_copies(
                        func_id,
                        &pairs,
                        &alloc.allocation,
                        &alloc.reg_kinds,
                        alloc.copy_temp,
                        &mut codes,
                    )?;
                }
            }
            for &cval in &entry_consts {
                let Some(ValueDef::Const(cid)) = module.value(cval).map(|v| v.def) else {
                    continue;
                };
                if ctx.is_used(cval) {
                    let dst = ctx.reg_of(cval)?;
                    let kind = alloc.reg_kinds.of(cval);
                    ctx.emit_const_to_reg(cid, dst, kind, &mut acc, cval, &mut codes)?;
                    let c_stores = alloc.store_plan.after_def(bb, cval);
                    if !c_stores.is_empty() {
                        let pairs: Vec<(ValueId, ValueId)> =
                            c_stores.iter().map(|&phi| (cval, phi)).collect();
                        emit_typed_parallel_copies(
                            func_id,
                            &pairs,
                            &alloc.allocation,
                            &alloc.reg_kinds,
                            alloc.copy_temp,
                            &mut codes,
                        )?;
                    }
                }
            }
        }
        if handler_exc.contains_key(&bb)
            && let Some(excs) = handler_exc.get(&bb)
        {
            for &exc in excs {
                let e_stores = alloc.store_plan.after_def(bb, exc);
                if !e_stores.is_empty() {
                    let pairs: Vec<(ValueId, ValueId)> =
                        e_stores.iter().map(|&phi| (exc, phi)).collect();
                    emit_typed_parallel_copies(
                        func_id,
                        &pairs,
                        &alloc.allocation,
                        &alloc.reg_kinds,
                        alloc.copy_temp,
                        &mut codes,
                    )?;
                }
            }
        }

        // 4. Emit block instructions in order.
        for &iid in &block.insts {
            if fusion.suppressed_insts.contains(&iid) {
                continue;
            }
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            if matches!(inst.op, Op::Phi { .. }) {
                continue;
            }
            if fusion.initobj_new_to_ctor.contains_key(&iid) {
                // Fused into the immediately following `<ctor>` `CallStatic`:
                // record the starting PC of `initobj*` for debug tables.
                inst_pcs.push((iid, codes.len()));
                continue;
            }

            inst_pcs.push((iid, codes.len()));
            ctx.select_inst(bb, iid, inst, &mut acc, &mut codes)?;

            let post_stores = alloc.store_plan.after_inst(iid);
            if !post_stores.is_empty() {
                emit_typed_parallel_copies(
                    func_id,
                    post_stores,
                    &alloc.allocation,
                    &alloc.reg_kinds,
                    alloc.copy_temp,
                    &mut codes,
                )?;
            }
        }

        exit_states.insert(bb, acc);
        block_inst_pcs.insert(bb, inst_pcs);
        block_codes.push((bb, codes));
    }

    Ok(StaticIselResult {
        block_codes,
        block_inst_pcs,
        internal_labels: ctx.internal_labels,
        handler_prologue_len,
        invertible_cond_blocks: ctx.invertible_cond_blocks,
        entities: ctx.pool.entries,
    })
}

struct StaticIselCtx<'a> {
    module: &'a Module,
    func_id: FuncId,
    func: &'a erek_ir::FunctionData,
    alloc: &'a StaticRegAlloc,
    fusion: &'a StaticFusion,
    use_counts: &'a HashMap<ValueId, u32>,
    pool: SymbolicEntityPool,
    any_ic_counter: u32,
    next_internal_label: u32,
    internal_labels: Vec<(u32, BlockId, usize)>,
    invertible_cond_blocks: HashSet<BlockId>,
}

impl<'a> StaticIselCtx<'a> {
    #[inline]
    fn is_used(&self, val: ValueId) -> bool {
        self.use_counts.get(&val).copied().unwrap_or(0) > 0
    }

    #[inline]
    fn reg_of(&self, val: ValueId) -> Result<u16, LowerError> {
        self.alloc
            .allocation
            .get(&val)
            .copied()
            .ok_or(LowerError::UnallocatedOperand {
                func: self.func_id,
                value: val,
            })
    }

    #[inline]
    fn scratch(&self, idx: u16) -> Result<u16, LowerError> {
        let base = self
            .alloc
            .low_scratch_base
            .ok_or(LowerError::MissingLowScratch(self.func_id))?;
        if idx >= super::regalloc::STATIC_LOW_SCRATCH_COUNT {
            return Err(LowerError::LowScratchExhausted(self.func_id));
        }
        Ok(base + idx)
    }

    #[inline]
    fn next_any_ic(&mut self) -> Imm {
        let slot = if self.any_ic_counter < 0xFF {
            let s = self.any_ic_counter;
            self.any_ic_counter += 1;
            s
        } else {
            0xFF
        };
        Imm(i64::from(slot))
    }

    #[inline]
    fn alloc_internal_label(&mut self) -> u32 {
        let lbl = self.next_internal_label;
        self.next_internal_label += 1;
        lbl
    }

    /// Ensure `val` is loaded into `acc` with width `kind` (routing `reg >= 256`
    /// through `scratch(scratch_slot)` via `Mov*` + `Lda*`).
    fn ensure_acc_with_scratch(
        &self,
        val: ValueId,
        kind: RegKind,
        scratch_slot: u16,
        acc: &mut AccState,
        codes: &mut Vec<StaticBytecode>,
    ) -> Result<(), LowerError> {
        if *acc == AccState::Holds(val, kind) {
            return Ok(());
        }
        let reg = self.reg_of(val)?;
        if reg <= 255 {
            codes.push(kind.emit_lda_u8(reg));
        } else {
            let s = self.scratch(scratch_slot)?;
            codes.push(kind.emit_mov(s, reg));
            codes.push(kind.emit_lda_u8(s));
        }
        *acc = AccState::Holds(val, kind);
        Ok(())
    }

    #[inline]
    fn ensure_acc(
        &self,
        val: ValueId,
        kind: RegKind,
        acc: &mut AccState,
        codes: &mut Vec<StaticBytecode>,
    ) -> Result<(), LowerError> {
        self.ensure_acc_with_scratch(val, kind, 2, acc, codes)
    }

    /// Store `acc` into `dst_reg` with width `kind` (routing `dst_reg >= 256`
    /// through `scratch(0)` via `Sta*` + `Mov*`; `Mov*` preserves `acc`).
    fn emit_sta_reg(
        &self,
        dst_reg: u16,
        kind: RegKind,
        codes: &mut Vec<StaticBytecode>,
    ) -> Result<(), LowerError> {
        if dst_reg <= 255 {
            codes.push(kind.emit_sta_u8(dst_reg));
        } else {
            let s = self.scratch(0)?;
            codes.push(kind.emit_sta_u8(s));
            codes.push(kind.emit_mov(dst_reg, s));
        }
        Ok(())
    }

    /// Finish an `acc`-writing instruction producing `res`: store `acc` to
    /// `res`'s home register if `res` is used, and update `AccState`.
    fn finish_acc_result(
        &self,
        res: Option<ValueId>,
        kind: RegKind,
        acc: &mut AccState,
        codes: &mut Vec<StaticBytecode>,
    ) -> Result<(), LowerError> {
        if let Some(v) = res {
            if self.is_used(v) {
                let dst = self.reg_of(v)?;
                self.emit_sta_reg(dst, kind, codes)?;
            }
            *acc = AccState::Holds(v, kind);
        } else {
            *acc = AccState::Unknown;
        }
        Ok(())
    }

    /// Place `val` into a `u8` (`<= 255`) register, copying to `scratch(scratch_slot)`
    /// via `Mov*` (`acc: none`) if `val`'s home is `>= 256`.
    fn prep_u8_reg(
        &self,
        val: ValueId,
        kind: RegKind,
        scratch_slot: u16,
        codes: &mut Vec<StaticBytecode>,
    ) -> Result<Reg, LowerError> {
        let r = self.reg_of(val)?;
        if r <= 255 {
            Ok(Reg(r))
        } else {
            let s = self.scratch(scratch_slot)?;
            codes.push(kind.emit_mov(s, r));
            Ok(Reg(s))
        }
    }

    /// Place `val` into a `u4` (`<= 15`) register, copying to `scratch(scratch_slot)`
    /// via `Mov*` (`acc: none`) if `val`'s home is `>= 16`.
    fn prep_u4_reg(
        &self,
        val: ValueId,
        kind: RegKind,
        scratch_slot: u16,
        codes: &mut Vec<StaticBytecode>,
    ) -> Result<Reg, LowerError> {
        let r = self.reg_of(val)?;
        if r <= 15 {
            Ok(Reg(r))
        } else {
            let s = self.scratch(scratch_slot)?;
            codes.push(kind.emit_mov(s, r));
            Ok(Reg(s))
        }
    }

    fn emit_const_to_acc(
        &mut self,
        cid: ConstId,
        kind: RegKind,
        codes: &mut Vec<StaticBytecode>,
    ) -> Result<(), LowerError> {
        let Some(c) = self.module.consts.get(cid) else {
            return Err(LowerError::UnsupportedInstruction {
                func: self.func_id,
                message: format!("dangling ConstId {cid:?}"),
            });
        };
        match c {
            ConstView::Bool(b) => codes.push(StaticBytecode::Ldai(Imm(i64::from(b)))),
            ConstView::Int8(n) => codes.push(StaticBytecode::Ldai(Imm(i64::from(n as i8)))),
            ConstView::Int32(n) => {
                // Sign-extend `u32` bits as `i32 -> i64` so values `>= 0x8000_0000`
                // fit `ldai`'s `i32::MIN..=i32::MAX` immediate check.
                let imm = Imm(i64::from(n as i32));
                if kind == RegKind::Dyn {
                    codes.push(StaticBytecode::LdaiDyn(imm));
                } else {
                    codes.push(StaticBytecode::Ldai(imm));
                }
            }
            ConstView::Int64(n) => codes.push(StaticBytecode::LdaiWide(Imm(n))),
            ConstView::UInt64(n) => codes.push(StaticBytecode::LdaiWide(Imm(n as i64))),
            ConstView::Float32(bits) => {
                // CRITICAL: sign-extend IEEE-754 `f32` `u32` bit pattern through
                // `i32 -> i64` (`static_bytecode.rs` validates `i32::MIN..=i32::MAX`).
                let imm = Imm(i64::from(bits as i32));
                codes.push(StaticBytecode::Fldai(imm));
            }
            ConstView::Number(bits) => {
                let imm = Imm(bits as i64);
                if kind == RegKind::Dyn {
                    codes.push(StaticBytecode::FldaiDyn(imm));
                } else {
                    codes.push(StaticBytecode::FldaiWide(imm));
                }
            }
            ConstView::Null => codes.push(StaticBytecode::LdaNull),
            ConstView::String(sym) => {
                let eid = self.pool.intern(
                    self.func_id,
                    StaticEntityKind::StringId,
                    SymbolicStaticEntity::String(sym),
                )?;
                codes.push(StaticBytecode::LdaStr(eid));
            }
            other => {
                return Err(LowerError::UnsupportedInstruction {
                    func: self.func_id,
                    message: format!("constant {other:?} has no static scalar bytecode encoding"),
                });
            }
        }
        Ok(())
    }

    fn emit_const_to_reg(
        &mut self,
        cid: ConstId,
        dst: u16,
        kind: RegKind,
        acc: &mut AccState,
        val_id: ValueId,
        codes: &mut Vec<StaticBytecode>,
    ) -> Result<(), LowerError> {
        if dst <= 255
            && kind != RegKind::Dyn
            && let Some(c) = self.module.consts.get(cid)
        {
            // Direct register-immediate forms (`movi*`, `fmovi*`, `mov.null`) have
            // `acc: none`, preserving whatever value is already cached in `acc`!
            match c {
                ConstView::Bool(b) => {
                    codes.push(StaticBytecode::Movi(Reg(dst), Imm(i64::from(b))));
                    return Ok(());
                }
                ConstView::Int8(n) => {
                    codes.push(StaticBytecode::Movi(Reg(dst), Imm(i64::from(n as i8))));
                    return Ok(());
                }
                ConstView::Int32(n) => {
                    codes.push(StaticBytecode::Movi(Reg(dst), Imm(i64::from(n as i32))));
                    return Ok(());
                }
                ConstView::Int64(n) => {
                    codes.push(StaticBytecode::MoviWide(Reg(dst), Imm(n)));
                    return Ok(());
                }
                ConstView::UInt64(n) => {
                    codes.push(StaticBytecode::MoviWide(Reg(dst), Imm(n as i64)));
                    return Ok(());
                }
                ConstView::Float32(bits) => {
                    codes.push(StaticBytecode::Fmovi(Reg(dst), Imm(i64::from(bits as i32))));
                    return Ok(());
                }
                ConstView::Number(bits) => {
                    codes.push(StaticBytecode::FmoviWide(Reg(dst), Imm(bits as i64)));
                    return Ok(());
                }
                ConstView::Null => {
                    codes.push(StaticBytecode::MovNull(Reg(dst)));
                    return Ok(());
                }
                _ => {}
            }
        }

        self.emit_const_to_acc(cid, kind, codes)?;
        self.emit_sta_reg(dst, kind, codes)?;
        *acc = AccState::Holds(val_id, kind);
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive static IR Op instruction-selection dispatch kept cohesive per design/standards.md §1.4"
    )]
    fn select_inst(
        &mut self,
        bb: BlockId,
        iid: InstId,
        inst: &erek_ir::Inst,
        acc: &mut AccState,
        codes: &mut Vec<StaticBytecode>,
    ) -> Result<(), LowerError> {
        let res = inst.result;
        match &inst.op {
            Op::Mov { src } => {
                if let Some(dst_val) = res
                    && self.is_used(dst_val)
                {
                    let dst_reg = self.reg_of(dst_val)?;
                    let src_reg = self.reg_of(*src)?;
                    let kind = self.alloc.reg_kinds.of(dst_val);
                    if dst_reg != src_reg {
                        codes.push(kind.emit_mov(dst_reg, src_reg));
                    }
                    if *acc == AccState::Holds(*src, kind) {
                        *acc = AccState::Holds(dst_val, kind);
                    }
                }
            }

            Op::LoadConst(cid) => {
                if let Some(v) = res {
                    let kind = self.alloc.reg_kinds.of(v);
                    if self.is_used(v) {
                        let dst = self.reg_of(v)?;
                        self.emit_const_to_reg(*cid, dst, kind, acc, v, codes)?;
                    }
                }
            }

            Op::EtsNullValue => {
                if let Some(v) = res
                    && self.is_used(v)
                {
                    let dst = self.reg_of(v)?;
                    if dst <= 255 {
                        codes.push(StaticBytecode::EtsMovnullvalue(Reg(dst)));
                    } else {
                        codes.push(StaticBytecode::EtsLdnullvalue);
                        self.emit_sta_reg(dst, RegKind::Obj, codes)?;
                        *acc = AccState::Holds(v, RegKind::Obj);
                    }
                }
            }

            Op::AllocArray { shape: Some(cid) } => {
                let eid = self.pool.intern(
                    self.func_id,
                    StaticEntityKind::LiteralarrayId,
                    SymbolicStaticEntity::LiteralArray(*cid),
                )?;
                if let Some(v) = res
                    && self.is_used(v)
                {
                    let dst = self.reg_of(v)?;
                    if dst <= 255 {
                        codes.push(StaticBytecode::LdaConst(Reg(dst), eid));
                    } else {
                        let s0 = self.scratch(0)?;
                        codes.push(StaticBytecode::LdaConst(Reg(s0), eid));
                        codes.push(StaticBytecode::MovObj(Reg(dst), Reg(s0)));
                    }
                }
            }

            Op::LoadType { class } => {
                let eid = self.pool.intern(
                    self.func_id,
                    StaticEntityKind::TypeId,
                    SymbolicStaticEntity::Type(*class),
                )?;
                codes.push(StaticBytecode::LdaType(eid));
                self.finish_acc_result(res, RegKind::Obj, acc, codes)?;
            }

            Op::StaticUnary { op, ty, src } => {
                let src_kind = scalar_reg_kind(*ty);
                self.ensure_acc(*src, src_kind, acc, codes)?;
                let bc = match (*op, *ty) {
                    (StaticUnOp::Neg, StaticScalarTy::F32)
                    | (StaticUnOp::FNeg, StaticScalarTy::F32) => StaticBytecode::Fneg,
                    (StaticUnOp::Neg, StaticScalarTy::F64)
                    | (StaticUnOp::FNeg, StaticScalarTy::F64) => StaticBytecode::FnegWide,
                    (StaticUnOp::Neg, StaticScalarTy::I64 | StaticScalarTy::U64) => {
                        StaticBytecode::NegWide
                    }
                    (
                        StaticUnOp::Neg,
                        StaticScalarTy::U1
                        | StaticScalarTy::I8
                        | StaticScalarTy::U8
                        | StaticScalarTy::I16
                        | StaticScalarTy::U16
                        | StaticScalarTy::I32
                        | StaticScalarTy::U32,
                    ) => StaticBytecode::Neg,
                    (StaticUnOp::BitNot, StaticScalarTy::I64 | StaticScalarTy::U64) => {
                        StaticBytecode::NotWide
                    }
                    (
                        StaticUnOp::BitNot,
                        StaticScalarTy::U1
                        | StaticScalarTy::I8
                        | StaticScalarTy::U8
                        | StaticScalarTy::I16
                        | StaticScalarTy::U16
                        | StaticScalarTy::I32
                        | StaticScalarTy::U32,
                    ) => StaticBytecode::Not,
                    _ => {
                        return Err(LowerError::UnsupportedInstruction {
                            func: self.func_id,
                            message: format!("invalid StaticUnary ({op:?}, {ty:?})"),
                        });
                    }
                };
                codes.push(bc);
                self.emit_sub32_narrow_if_needed(*ty, codes);
                self.finish_acc_result(res, src_kind, acc, codes)?;
            }

            Op::StaticBinary { op, ty, lhs, rhs } => {
                self.emit_static_binary(iid, *op, *ty, *lhs, *rhs, res, acc, codes)?;
            }

            Op::StaticCast { from, to, src } => {
                let src_kind = scalar_reg_kind(*from);
                let dst_kind = scalar_reg_kind(*to);
                let cast_bcs = static_cast_sequence(*from, *to);
                if cast_bcs.is_empty() {
                    debug_assert_eq!(src_kind, dst_kind);
                    if let Some(dst_val) = res
                        && self.is_used(dst_val)
                    {
                        let dst_reg = self.reg_of(dst_val)?;
                        let src_reg = self.reg_of(*src)?;
                        if dst_reg != src_reg {
                            codes.push(dst_kind.emit_mov(dst_reg, src_reg));
                        }
                        if *acc == AccState::Holds(*src, dst_kind) {
                            *acc = AccState::Holds(dst_val, dst_kind);
                        }
                    }
                } else {
                    self.ensure_acc(*src, src_kind, acc, codes)?;
                    codes.extend_from_slice(cast_bcs);
                    self.finish_acc_result(res, dst_kind, acc, codes)?;
                }
            }

            Op::StaticCompare { op, ty, lhs, rhs } => {
                // Standalone boolean materialization (`0` or `1` in `u1` `Bits32`).
                let true_lbl = self.alloc_internal_label();
                let done_lbl = self.alloc_internal_label();
                let _ = self.emit_static_compare_branch(
                    *op,
                    *ty,
                    *lhs,
                    *rhs,
                    Label(true_lbl),
                    acc,
                    codes,
                )?;
                codes.push(StaticBytecode::Ldai(Imm(0)));
                codes.push(StaticBytecode::Jmp(Label(done_lbl)));
                self.internal_labels.push((true_lbl, bb, codes.len()));
                codes.push(StaticBytecode::Ldai(Imm(1)));
                self.internal_labels.push((done_lbl, bb, codes.len()));
                *acc = AccState::Unknown;
                self.finish_acc_result(res, RegKind::Bits32, acc, codes)?;
            }

            Op::CheckCast {
                val,
                target,
                non_null,
            } => {
                let eid = self.pool.intern(
                    self.func_id,
                    StaticEntityKind::TypeId,
                    SymbolicStaticEntity::Type(*target),
                )?;
                // Panda `ark_verifier` narrows the register holding `*val` alongside
                // `acc` only when `acc` and `reg_of(*val)` share a valid same-block
                // `Origin`. Across a multi-predecessor join + branch (`jne.obj`),
                // fixed-point merging invalidates `Origin` on `acc`, so reload `*val`
                // explicitly in the current block whenever `*val` has any additional
                // uses (`use_counts > 1`) that may rely on the narrowed register type.
                if self.use_counts.get(val).copied().unwrap_or(0) > 1 {
                    *acc = AccState::Unknown;
                }
                self.ensure_acc(*val, RegKind::Obj, acc, codes)?;
                if *non_null {
                    codes.push(StaticBytecode::CheckcastNonnull(eid));
                } else {
                    codes.push(StaticBytecode::Checkcast(eid));
                }
                self.finish_acc_result(res, RegKind::Obj, acc, codes)?;
            }

            Op::StaticInstanceOf { val, target } => {
                let eid = self.pool.intern(
                    self.func_id,
                    StaticEntityKind::TypeId,
                    SymbolicStaticEntity::Type(*target),
                )?;
                self.ensure_acc(*val, RegKind::Obj, acc, codes)?;
                codes.push(StaticBytecode::Isinstance(eid));
                self.finish_acc_result(res, RegKind::Bits32, acc, codes)?;
            }

            Op::NewObject { class } => {
                let eid = self.pool.intern(
                    self.func_id,
                    StaticEntityKind::TypeId,
                    SymbolicStaticEntity::Type(*class),
                )?;
                if let Some(v) = res
                    && self.is_used(v)
                {
                    let dst = self.reg_of(v)?;
                    if dst <= 255 {
                        codes.push(StaticBytecode::Newobj(Reg(dst), eid));
                    } else {
                        let s0 = self.scratch(0)?;
                        codes.push(StaticBytecode::Newobj(Reg(s0), eid));
                        codes.push(StaticBytecode::MovObj(Reg(dst), Reg(s0)));
                    }
                } else {
                    // `newobj` may throw OOM/Verify errors; `StaticFusion::has_dead_reg_dest_alloc`
                    // reserves low scratch `v0` so no live local register is touched.
                    let s0 = self.scratch(0)?;
                    codes.push(StaticBytecode::Newobj(Reg(s0), eid));
                }
            }

            Op::NewArray { array_class, len } => {
                let eid = self.pool.intern(
                    self.func_id,
                    StaticEntityKind::TypeId,
                    SymbolicStaticEntity::Type(*array_class),
                )?;
                let len_u4 = self.prep_u4_reg(*len, RegKind::Bits32, 1, codes)?;
                if let Some(v) = res
                    && self.is_used(v)
                {
                    let dst = self.reg_of(v)?;
                    if dst <= 15 {
                        codes.push(StaticBytecode::Newarr(Reg(dst), len_u4, eid));
                    } else {
                        let s0 = self.scratch(0)?;
                        codes.push(StaticBytecode::Newarr(Reg(s0), len_u4, eid));
                        codes.push(StaticBytecode::MovObj(Reg(dst), Reg(s0)));
                    }
                } else {
                    // Dead result, but `newarr` may throw `NegativeArraySizeError`;
                    // target reserved low scratch `v0` so live `len_u4` is never overwritten.
                    let s0 = self.scratch(0)?;
                    codes.push(StaticBytecode::Newarr(Reg(s0), len_u4, eid));
                }
            }

            Op::ArrayLen { arr } => {
                let arr_u8 = self.prep_u8_reg(*arr, RegKind::Obj, 0, codes)?;
                codes.push(StaticBytecode::Lenarr(arr_u8));
                self.finish_acc_result(res, RegKind::Bits32, acc, codes)?;
            }

            Op::LoadElem { arr, idx, elem_ty } => {
                let arr_u8 = self.prep_u8_reg(*arr, RegKind::Obj, 0, codes)?;
                self.ensure_acc(*idx, RegKind::Bits32, acc, codes)?;
                let bc = match *elem_ty {
                    StaticElemTy::I8 => StaticBytecode::Ldarr8(arr_u8),
                    StaticElemTy::U1 | StaticElemTy::U8 => StaticBytecode::Ldarru8(arr_u8),
                    StaticElemTy::I16 => StaticBytecode::Ldarr16(arr_u8),
                    StaticElemTy::U16 => StaticBytecode::Ldarru16(arr_u8),
                    StaticElemTy::I32 | StaticElemTy::U32 => StaticBytecode::Ldarr(arr_u8),
                    StaticElemTy::I64 | StaticElemTy::U64 => StaticBytecode::LdarrWide(arr_u8),
                    StaticElemTy::F32 => StaticBytecode::Fldarr32(arr_u8),
                    StaticElemTy::F64 => StaticBytecode::FldarrWide(arr_u8),
                    StaticElemTy::Ref => StaticBytecode::LdarrObj(arr_u8),
                };
                codes.push(bc);
                let out_kind = elem_reg_kind(*elem_ty);
                self.finish_acc_result(res, out_kind, acc, codes)?;
            }

            Op::StoreElem {
                arr,
                idx,
                val,
                elem_ty,
            } => {
                // Distinct scratches: `v0` for `arr`, `v1` for `idx`, `v2` for `val` -> `acc`!
                let arr_u4 = self.prep_u4_reg(*arr, RegKind::Obj, 0, codes)?;
                let idx_u4 = self.prep_u4_reg(*idx, RegKind::Bits32, 1, codes)?;
                let val_kind = elem_reg_kind(*elem_ty);
                self.ensure_acc_with_scratch(*val, val_kind, 2, acc, codes)?;
                let bc = match *elem_ty {
                    StaticElemTy::U1 | StaticElemTy::I8 | StaticElemTy::U8 => {
                        StaticBytecode::Starr8(arr_u4, idx_u4)
                    }
                    StaticElemTy::I16 | StaticElemTy::U16 => {
                        StaticBytecode::Starr16(arr_u4, idx_u4)
                    }
                    StaticElemTy::I32 | StaticElemTy::U32 => StaticBytecode::Starr(arr_u4, idx_u4),
                    StaticElemTy::I64 | StaticElemTy::U64 => {
                        StaticBytecode::StarrWide(arr_u4, idx_u4)
                    }
                    StaticElemTy::F32 => StaticBytecode::Fstarr32(arr_u4, idx_u4),
                    StaticElemTy::F64 => StaticBytecode::FstarrWide(arr_u4, idx_u4),
                    StaticElemTy::Ref => StaticBytecode::StarrObj(arr_u4, idx_u4),
                };
                codes.push(bc);
            }

            Op::LoadField { obj, class, field } => {
                let fid = self.pool.intern(
                    self.func_id,
                    StaticEntityKind::FieldId,
                    SymbolicStaticEntity::Field {
                        class: *class,
                        field: *field,
                    },
                )?;
                let fkind = self.field_reg_kind(*class, *field, res);
                let obj_u8 = self.prep_u8_reg(*obj, RegKind::Obj, 0, codes)?;
                let bc = match fkind {
                    RegKind::Bits32 => StaticBytecode::Ldobj(obj_u8, fid),
                    RegKind::Bits64 => StaticBytecode::LdobjWide(obj_u8, fid),
                    RegKind::Obj | RegKind::Dyn => StaticBytecode::LdobjObj(obj_u8, fid),
                };
                codes.push(bc);
                self.finish_acc_result(res, fkind, acc, codes)?;
            }

            Op::StoreField {
                obj,
                class,
                field,
                val,
            } => {
                let fid = self.pool.intern(
                    self.func_id,
                    StaticEntityKind::FieldId,
                    SymbolicStaticEntity::Field {
                        class: *class,
                        field: *field,
                    },
                )?;
                let fkind = self.field_reg_kind(*class, *field, Some(*val));
                let obj_u8 = self.prep_u8_reg(*obj, RegKind::Obj, 0, codes)?;
                self.ensure_acc_with_scratch(*val, fkind, 2, acc, codes)?;
                let bc = match fkind {
                    RegKind::Bits32 => StaticBytecode::Stobj(obj_u8, fid),
                    RegKind::Bits64 => StaticBytecode::StobjWide(obj_u8, fid),
                    RegKind::Obj | RegKind::Dyn => StaticBytecode::StobjObj(obj_u8, fid),
                };
                codes.push(bc);
            }

            Op::LoadStaticField { class, field } => {
                let fid = self.pool.intern(
                    self.func_id,
                    StaticEntityKind::FieldId,
                    SymbolicStaticEntity::Field {
                        class: *class,
                        field: *field,
                    },
                )?;
                let fkind = self.field_reg_kind(*class, *field, res);
                let bc = match fkind {
                    RegKind::Bits32 => StaticBytecode::Ldstatic(fid),
                    RegKind::Bits64 => StaticBytecode::LdstaticWide(fid),
                    RegKind::Obj | RegKind::Dyn => StaticBytecode::LdstaticObj(fid),
                };
                codes.push(bc);
                self.finish_acc_result(res, fkind, acc, codes)?;
            }

            Op::StoreStaticField { class, field, val } => {
                let fid = self.pool.intern(
                    self.func_id,
                    StaticEntityKind::FieldId,
                    SymbolicStaticEntity::Field {
                        class: *class,
                        field: *field,
                    },
                )?;
                let fkind = self.field_reg_kind(*class, *field, Some(*val));
                self.ensure_acc(*val, fkind, acc, codes)?;
                let bc = match fkind {
                    RegKind::Bits32 => StaticBytecode::Ststatic(fid),
                    RegKind::Bits64 => StaticBytecode::StstaticWide(fid),
                    RegKind::Obj | RegKind::Dyn => StaticBytecode::StstaticObj(fid),
                };
                codes.push(bc);
            }

            Op::CallStatic { callee, args } => {
                if let Some(&(new_iid, Some(obj_val))) = self.fusion.initobj_ctor_to_new.get(&iid) {
                    // Fused `NewObject` + `<ctor>` -> `InitobjShort` / `Initobj` / `InitobjRange`!
                    let mid = self.pool.intern(
                        self.func_id,
                        StaticEntityKind::MethodId,
                        SymbolicStaticEntity::Method(*callee),
                    )?;
                    let explicit_args = &args[1..];
                    self.emit_typed_call(
                        StaticCallFlavor::Initobj,
                        mid,
                        Some(*callee),
                        1, // skip `sig.param_tys[0]` (`this`)
                        explicit_args,
                        codes,
                    )?;
                    // `initobj*` leaves the newly constructed & initialized object in `acc`!
                    // `obj_val` has `1` use from `<ctor>` itself (`args[0]`), so store to
                    // `obj_val`'s slot only if `obj_val` is used AFTER `<ctor>` (`use_counts > 1`).
                    let used_after_ctor = self.use_counts.get(&obj_val).copied().unwrap_or(0) > 1;
                    if used_after_ctor {
                        let dst = self.reg_of(obj_val)?;
                        self.emit_sta_reg(dst, RegKind::Obj, codes)?;
                    }
                    *acc = AccState::Holds(obj_val, RegKind::Obj);

                    let new_post = self.alloc.store_plan.after_inst(new_iid);
                    if !new_post.is_empty() {
                        emit_typed_parallel_copies(
                            self.func_id,
                            new_post,
                            &self.alloc.allocation,
                            &self.alloc.reg_kinds,
                            self.alloc.copy_temp,
                            codes,
                        )?;
                    }
                } else {
                    let mid = self.pool.intern(
                        self.func_id,
                        StaticEntityKind::MethodId,
                        SymbolicStaticEntity::Method(*callee),
                    )?;
                    self.emit_typed_call(
                        StaticCallFlavor::Static,
                        mid,
                        Some(*callee),
                        0,
                        args,
                        codes,
                    )?;
                    self.finish_call_result(Some(*callee), res, acc, codes)?;
                }
            }

            Op::CallVirt {
                callee,
                receiver,
                args,
            } => {
                let mid = self.pool.intern(
                    self.func_id,
                    StaticEntityKind::MethodId,
                    SymbolicStaticEntity::Method(*callee),
                )?;
                let mut full_args = Vec::with_capacity(1 + args.len());
                full_args.push(*receiver);
                full_args.extend_from_slice(args);
                self.emit_typed_call(
                    StaticCallFlavor::Virtual,
                    mid,
                    Some(*callee),
                    0,
                    &full_args,
                    codes,
                )?;
                self.finish_call_result(Some(*callee), res, acc, codes)?;
            }

            Op::EtsLoadByName { obj, field } => {
                let kind = res
                    .map(|v| self.alloc.reg_kinds.of(v))
                    .unwrap_or(RegKind::Obj);
                let fid = self.pool.intern(
                    self.func_id,
                    StaticEntityKind::FieldId,
                    SymbolicStaticEntity::ByNameField { name: *field, kind },
                )?;
                let obj_u8 = self.prep_u8_reg(*obj, RegKind::Obj, 0, codes)?;
                let bc = match kind {
                    RegKind::Bits32 => StaticBytecode::EtsLdobjName(obj_u8, fid),
                    RegKind::Bits64 => StaticBytecode::EtsLdobjNameWide(obj_u8, fid),
                    RegKind::Obj | RegKind::Dyn => StaticBytecode::EtsLdobjNameObj(obj_u8, fid),
                };
                codes.push(bc);
                self.finish_acc_result(res, kind, acc, codes)?;
            }

            Op::EtsStoreByName { obj, field, val } => {
                let kind = self.alloc.reg_kinds.of(*val);
                let fid = self.pool.intern(
                    self.func_id,
                    StaticEntityKind::FieldId,
                    SymbolicStaticEntity::ByNameField { name: *field, kind },
                )?;
                let obj_u8 = self.prep_u8_reg(*obj, RegKind::Obj, 0, codes)?;
                self.ensure_acc_with_scratch(*val, kind, 2, acc, codes)?;
                let bc = match kind {
                    RegKind::Bits32 => StaticBytecode::EtsStobjName(obj_u8, fid),
                    RegKind::Bits64 => StaticBytecode::EtsStobjNameWide(obj_u8, fid),
                    RegKind::Obj | RegKind::Dyn => StaticBytecode::EtsStobjNameObj(obj_u8, fid),
                };
                codes.push(bc);
            }

            Op::EtsCallByName {
                receiver,
                method,
                args,
            } => {
                let arg_kinds: Box<[RegKind]> =
                    args.iter().map(|&a| self.alloc.reg_kinds.of(a)).collect();
                let ret_kind = res.and_then(|v| {
                    let is_void = self
                        .module
                        .value(v)
                        .is_some_and(|val| val.ty == Ty::Static(StaticTy::Void));
                    if is_void && !self.is_used(v) {
                        None
                    } else {
                        Some(self.alloc.reg_kinds.of(v))
                    }
                });
                let mid = self.pool.intern(
                    self.func_id,
                    StaticEntityKind::MethodId,
                    SymbolicStaticEntity::ByNameMethod {
                        name: *method,
                        arg_kinds,
                        ret_kind,
                    },
                )?;
                let mut full_args = Vec::with_capacity(1 + args.len());
                full_args.push(*receiver);
                full_args.extend_from_slice(args);
                self.emit_typed_call(StaticCallFlavor::EtsByName, mid, None, 0, &full_args, codes)?;
                if let Some(rk) = ret_kind {
                    self.finish_acc_result(res, rk, acc, codes)?;
                } else {
                    *acc = AccState::Unknown;
                }
            }

            Op::EtsIsNullValue { val } => {
                self.ensure_acc(*val, RegKind::Obj, acc, codes)?;
                codes.push(StaticBytecode::EtsIsnullvalue);
                self.finish_acc_result(res, RegKind::Bits32, acc, codes)?;
            }

            Op::EtsNullCheck { val } => {
                self.ensure_acc(*val, RegKind::Obj, acc, codes)?;
                codes.push(StaticBytecode::EtsNullcheck);
            }

            Op::EtsEquals { strict, lhs, rhs } => {
                // `ets.equals` / `ets.strictequals` encode `v1:u4, v2:u4` (`<= 15`)!
                let r1 = self.prep_u4_reg(*lhs, RegKind::Obj, 0, codes)?;
                let r2 = self.prep_u4_reg(*rhs, RegKind::Obj, 1, codes)?;
                if *strict {
                    codes.push(StaticBytecode::EtsStrictequals(r1, r2));
                } else {
                    codes.push(StaticBytecode::EtsEquals(r1, r2));
                }
                self.finish_acc_result(res, RegKind::Bits32, acc, codes)?;
            }

            Op::EtsTypeOf { val } => {
                let r = self.prep_u8_reg(*val, RegKind::Obj, 0, codes)?;
                codes.push(StaticBytecode::EtsTypeof(r));
                self.finish_acc_result(res, RegKind::Obj, acc, codes)?;
            }

            Op::EtsIsTrue { val } => {
                let r = self.prep_u8_reg(*val, RegKind::Obj, 0, codes)?;
                codes.push(StaticBytecode::EtsIstrue(r));
                self.finish_acc_result(res, RegKind::Bits32, acc, codes)?;
            }

            Op::EtsAsyncOp { kind, arg } => {
                let bc_fn: fn(Reg) -> StaticBytecode = match kind {
                    EtsAsyncKind::Dispatch => {
                        codes.push(StaticBytecode::EtsAsyncDispatch);
                        return Ok(());
                    }
                    EtsAsyncKind::Await => StaticBytecode::EtsAsyncAwait,
                    EtsAsyncKind::Unpack => StaticBytecode::EtsAsyncUnpack,
                    EtsAsyncKind::Resolve => StaticBytecode::EtsAsyncResolve,
                    EtsAsyncKind::Reject => StaticBytecode::EtsAsyncReject,
                };
                let Some(a) = *arg else {
                    return Err(LowerError::UnsupportedInstruction {
                        func: self.func_id,
                        message: format!("EtsAsyncOp({kind:?}) requires an operand"),
                    });
                };
                let r = self.prep_u8_reg(a, RegKind::Obj, 0, codes)?;
                codes.push(bc_fn(r));
                self.finish_acc_result(res, RegKind::Obj, acc, codes)?;
            }

            // ── `0xeb` `any.*` dynamic interop opcodes ──────────────────────
            Op::LoadProp { object, name } => {
                let sid = self.pool.intern(
                    self.func_id,
                    StaticEntityKind::StringId,
                    SymbolicStaticEntity::String(*name),
                )?;
                let obj_u8 = self.prep_u8_reg(*object, RegKind::Obj, 0, codes)?;
                let ic = self.next_any_ic();
                if let Some(v) = res
                    && self.is_used(v)
                {
                    let dst = self.reg_of(v)?;
                    if dst <= 255 {
                        codes.push(StaticBytecode::AnyLdbynameV(Reg(dst), obj_u8, sid, ic));
                    } else {
                        codes.push(StaticBytecode::AnyLdbyname(obj_u8, sid, ic));
                        self.finish_acc_result(res, RegKind::Obj, acc, codes)?;
                    }
                } else {
                    codes.push(StaticBytecode::AnyLdbyname(obj_u8, sid, ic));
                    self.finish_acc_result(res, RegKind::Obj, acc, codes)?;
                }
            }

            Op::StoreProp {
                object,
                name,
                value,
            } => {
                let sid = self.pool.intern(
                    self.func_id,
                    StaticEntityKind::StringId,
                    SymbolicStaticEntity::String(*name),
                )?;
                let obj_u8 = self.prep_u8_reg(*object, RegKind::Obj, 0, codes)?;
                let val_reg = self.reg_of(*value)?;
                let ic = self.next_any_ic();
                if val_reg <= 255 && *acc != AccState::Holds(*value, RegKind::Obj) {
                    codes.push(StaticBytecode::AnyStbynameV(Reg(val_reg), obj_u8, sid, ic));
                } else {
                    self.ensure_acc_with_scratch(*value, RegKind::Obj, 2, acc, codes)?;
                    codes.push(StaticBytecode::AnyStbyname(obj_u8, sid, ic));
                }
            }

            Op::LoadPropIdx { object, index } => {
                // `any.ldbyidx v_obj, ic` requires `index` as `f64` in `acc`!
                let obj_u8 = self.prep_u8_reg(*object, RegKind::Obj, 0, codes)?;
                self.ensure_index_as_f64_in_acc(*index, acc, codes)?;
                let ic = self.next_any_ic();
                codes.push(StaticBytecode::AnyLdbyidx(obj_u8, ic));
                self.finish_acc_result(res, RegKind::Obj, acc, codes)?;
            }

            Op::StorePropIdx {
                object,
                index,
                value,
            } => {
                // `any.stbyidx v_obj, v_idx_f64, ic` requires `v_idx` in an `f64`
                // `u8` register and `value` (`Obj`) in `acc`.
                let idx_u8 = if self.is_f64_value(*index) {
                    self.prep_u8_reg(*index, RegKind::Bits64, 1, codes)?
                } else {
                    self.ensure_index_as_f64_in_acc(*index, acc, codes)?;
                    let s1 = self.scratch(1)?;
                    codes.push(StaticBytecode::StaWide(Reg(s1)));
                    *acc = AccState::Unknown;
                    Reg(s1)
                };
                let obj_u8 = self.prep_u8_reg(*object, RegKind::Obj, 0, codes)?;
                self.ensure_acc_with_scratch(*value, RegKind::Obj, 2, acc, codes)?;
                let ic = self.next_any_ic();
                codes.push(StaticBytecode::AnyStbyidx(obj_u8, idx_u8, ic));
            }

            Op::LoadPropDyn { object, key } => {
                let obj_u8 = self.prep_u8_reg(*object, RegKind::Obj, 0, codes)?;
                let key_u8 = self.prep_u8_reg(*key, RegKind::Obj, 1, codes)?;
                let ic = self.next_any_ic();
                codes.push(StaticBytecode::AnyLdbyval(obj_u8, key_u8, ic));
                self.finish_acc_result(res, RegKind::Obj, acc, codes)?;
            }

            Op::StorePropDyn { object, key, value } => {
                let obj_u8 = self.prep_u8_reg(*object, RegKind::Obj, 0, codes)?;
                let key_u8 = self.prep_u8_reg(*key, RegKind::Obj, 1, codes)?;
                self.ensure_acc_with_scratch(*value, RegKind::Obj, 2, acc, codes)?;
                let ic = self.next_any_ic();
                codes.push(StaticBytecode::AnyStbyval(obj_u8, key_u8, ic));
            }

            Op::Call {
                callee,
                this,
                args,
                kind,
            } => {
                self.emit_any_call(iid, *callee, *this, args, *kind, res, acc, codes)?;
            }

            Op::Compare {
                op: CmpOp::InstanceOf,
                lhs,
                rhs,
            } => {
                let rhs_u8 = self.prep_u8_reg(*rhs, RegKind::Obj, 0, codes)?;
                self.ensure_acc(*lhs, RegKind::Obj, acc, codes)?;
                let ic = self.next_any_ic();
                codes.push(StaticBytecode::AnyIsinstance(rhs_u8, ic));
                self.finish_acc_result(res, RegKind::Bits32, acc, codes)?;
            }

            // ── Terminators ─────────────────────────────────────────────────
            Op::Branch { dest } => {
                codes.push(StaticBytecode::Jmp(Label(dest.0)));
            }

            Op::CondBranch {
                cond,
                true_dest,
                false_dest: _,
            } => {
                if let Some(&cmp_iid) = self.fusion.fused_cond_branches.get(&iid)
                    && let Some(cmp_inst) = self.module.inst(cmp_iid)
                    && let Op::StaticCompare { op, ty, lhs, rhs } = cmp_inst.op
                {
                    let invertible = self.emit_static_compare_branch(
                        op,
                        ty,
                        lhs,
                        rhs,
                        Label(true_dest.0),
                        acc,
                        codes,
                    )?;
                    if invertible {
                        self.invertible_cond_blocks.insert(bb);
                    }
                } else {
                    self.ensure_acc(*cond, RegKind::Bits32, acc, codes)?;
                    codes.push(StaticBytecode::Jnez(Label(true_dest.0)));
                    self.invertible_cond_blocks.insert(bb);
                }
            }

            Op::Switch(data) => {
                self.emit_switch(data, acc, codes)?;
            }

            Op::Return { value: None } => {
                codes.push(StaticBytecode::ReturnVoid);
            }

            Op::Return { value: Some(v) } => {
                let sig_ret = self.func.sig.as_ref().and_then(|s| s.return_ty.as_ref());
                if matches!(sig_ret, Some(Ty::Static(StaticTy::Void))) {
                    codes.push(StaticBytecode::ReturnVoid);
                } else {
                    let ret_kind = sig_ret
                        .and_then(abi_ty_reg_kind)
                        .unwrap_or_else(|| self.alloc.reg_kinds.of(*v));
                    self.ensure_acc(*v, ret_kind, acc, codes)?;
                    codes.push(ret_kind.emit_return());
                }
            }

            Op::Throw { value } => {
                let v_u8 = self.prep_u8_reg(*value, RegKind::Obj, 0, codes)?;
                codes.push(StaticBytecode::Throw(v_u8));
            }

            Op::Unreachable => {
                // `null` is subtype-compatible with every reference type in
                // `static_core` (`v1_throw_type`), and `throw v0` on `null`
                // raises `NullPointerError` with zero external class entries.
                let s0 = self.scratch(0)?;
                codes.push(StaticBytecode::MovNull(Reg(s0)));
                codes.push(StaticBytecode::Throw(Reg(s0)));
            }

            other => {
                return Err(LowerError::UnsupportedInstruction {
                    func: self.func_id,
                    message: format!(
                        "op `{other:?}` has no Dialect::StaticArkTS bytecode encoding"
                    ),
                });
            }
        }
        Ok(())
    }

    fn emit_sub32_narrow_if_needed(&self, ty: StaticScalarTy, codes: &mut Vec<StaticBytecode>) {
        match ty {
            // 1-bit modular mask (`acc & 1`), NOT `i32tou1` (`!= 0`), so
            // `BitNot(U1, 1) -> ~1 & 1 == 0` and `Add(U1, 1, 1) -> 2 & 1 == 0`.
            StaticScalarTy::U1 => codes.push(StaticBytecode::Andi(Imm(1))),
            StaticScalarTy::I8 => codes.push(StaticBytecode::I32toi8),
            StaticScalarTy::U8 => codes.push(StaticBytecode::I32tou8),
            StaticScalarTy::I16 => codes.push(StaticBytecode::I32toi16),
            StaticScalarTy::U16 => codes.push(StaticBytecode::I32tou16),
            _ => {}
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "static binary lowering takes op/type/operands plus output register and accumulator context"
    )]
    fn emit_static_binary(
        &mut self,
        iid: InstId,
        op: StaticBinOp,
        ty: StaticScalarTy,
        lhs: ValueId,
        rhs: ValueId,
        res: Option<ValueId>,
        acc: &mut AccState,
        codes: &mut Vec<StaticBytecode>,
    ) -> Result<(), LowerError> {
        let in_kind = scalar_reg_kind(ty);
        let out_kind = scalar_reg_kind(op.result_ty(ty));

        // 1. Fused immediate right-hand side (`addi`, `subi`, `muli`, `divi`,
        //    `modi`, `andi`, `ori`, `xori`, `shli`, `shri`, `ashri`).
        if let Some(&imm) = self.fusion.fused_bin_imms.get(&iid) {
            let imm64 = Imm(i64::from(imm));
            // Opportunistic `inci v, imm4` when `res` shares `lhs`'s `u4` slot!
            if op == StaticBinOp::Add
                && matches!(ty, StaticScalarTy::I32 | StaticScalarTy::U32)
                && (-8..=7).contains(&imm)
                && let Some(dst_v) = res
                && self.is_used(dst_v)
                && let (Ok(dst_r), Ok(lhs_r)) = (self.reg_of(dst_v), self.reg_of(lhs))
                && dst_r == lhs_r
                && dst_r <= 15
            {
                codes.push(StaticBytecode::Inci(Reg(dst_r), imm64));
                if *acc == AccState::Holds(lhs, RegKind::Bits32) {
                    *acc = AccState::Unknown;
                }
                return Ok(());
            }

            self.ensure_acc(lhs, in_kind, acc, codes)?;
            let bc = match op {
                StaticBinOp::Add => StaticBytecode::Addi(imm64),
                StaticBinOp::Sub => StaticBytecode::Subi(imm64),
                StaticBinOp::Mul => StaticBytecode::Muli(imm64),
                StaticBinOp::Div => StaticBytecode::Divi(imm64),
                StaticBinOp::Rem => StaticBytecode::Modi(imm64),
                StaticBinOp::BitAnd => StaticBytecode::Andi(imm64),
                StaticBinOp::BitOr => StaticBytecode::Ori(imm64),
                StaticBinOp::BitXor => StaticBytecode::Xori(imm64),
                StaticBinOp::Shl => StaticBytecode::Shli(imm64),
                StaticBinOp::Shr => StaticBytecode::Shri(imm64),
                StaticBinOp::Ashr => StaticBytecode::Ashri(imm64),
                _ => {
                    return Err(LowerError::UnsupportedInstruction {
                        func: self.func_id,
                        message: format!("unexpected immediate StaticBinary ({op:?}, {ty:?})"),
                    });
                }
            };
            codes.push(bc);
            self.finish_acc_result(res, out_kind, acc, codes)?;
            return Ok(());
        }

        // 2. General register-accumulator form: IN `static_core`, `acc` IS ALWAYS
        //    `lhs` AND `v_u8` IS ALWAYS `rhs` (`acc = acc OP v_rhs`)!
        let v_rhs = self.prep_u8_reg(rhs, in_kind, 0, codes)?;
        self.ensure_acc_with_scratch(lhs, in_kind, 2, acc, codes)?;

        let is_64 = matches!(ty, StaticScalarTy::I64 | StaticScalarTy::U64);

        let bc = match (op, ty) {
            // Floating-point arithmetic
            (StaticBinOp::Add, StaticScalarTy::F32) => StaticBytecode::Fadd2(v_rhs),
            (StaticBinOp::Add, StaticScalarTy::F64) => StaticBytecode::Fadd2Wide(v_rhs),
            (StaticBinOp::Sub, StaticScalarTy::F32) => StaticBytecode::Fsub2(v_rhs),
            (StaticBinOp::Sub, StaticScalarTy::F64) => StaticBytecode::Fsub2Wide(v_rhs),
            (StaticBinOp::Mul, StaticScalarTy::F32) => StaticBytecode::Fmul2(v_rhs),
            (StaticBinOp::Mul, StaticScalarTy::F64) => StaticBytecode::Fmul2Wide(v_rhs),
            (StaticBinOp::Div, StaticScalarTy::F32) => StaticBytecode::Fdiv2(v_rhs),
            (StaticBinOp::Div, StaticScalarTy::F64) => StaticBytecode::Fdiv2Wide(v_rhs),
            (StaticBinOp::Rem, StaticScalarTy::F32) => StaticBytecode::Fmod2(v_rhs),
            (StaticBinOp::Rem, StaticScalarTy::F64) => StaticBytecode::Fmod2Wide(v_rhs),

            // 3-way comparisons (`Cmp`, `UCmp`, `FCmpl`, `FCmpg` -> `i32` in `acc`)
            (StaticBinOp::FCmpl, StaticScalarTy::F32) => StaticBytecode::Fcmpl(v_rhs),
            (StaticBinOp::FCmpl, StaticScalarTy::F64) => StaticBytecode::FcmplWide(v_rhs),
            (StaticBinOp::FCmpg, StaticScalarTy::F32) => StaticBytecode::Fcmpg(v_rhs),
            (StaticBinOp::FCmpg, StaticScalarTy::F64) => StaticBytecode::FcmpgWide(v_rhs),
            (StaticBinOp::Cmp, StaticScalarTy::I64 | StaticScalarTy::U64) => {
                StaticBytecode::CmpWide(v_rhs)
            }
            (StaticBinOp::UCmp, StaticScalarTy::I64 | StaticScalarTy::U64) => {
                StaticBytecode::UcmpWide(v_rhs)
            }
            (StaticBinOp::UCmp, _) if !matches!(ty, StaticScalarTy::F32 | StaticScalarTy::F64) => {
                StaticBytecode::Ucmp(v_rhs)
            }

            // Integer arithmetic, bitwise, and shifts.
            // Note: `StaticBinOp::Div` and `StaticBinOp::Rem` are always SIGNED
            // (`div2*` / `mod2*`), while `StaticBinOp::UDiv` and `StaticBinOp::URem`
            // are always UNSIGNED (`divu2*` / `modu2*`), matching `erek_opt::const_eval`.
            (StaticBinOp::Add, _) if !matches!(ty, StaticScalarTy::F32 | StaticScalarTy::F64) => {
                if is_64 {
                    StaticBytecode::Add2Wide(v_rhs)
                } else {
                    StaticBytecode::Add2(v_rhs)
                }
            }
            (StaticBinOp::Sub, _) if !matches!(ty, StaticScalarTy::F32 | StaticScalarTy::F64) => {
                if is_64 {
                    StaticBytecode::Sub2Wide(v_rhs)
                } else {
                    StaticBytecode::Sub2(v_rhs)
                }
            }
            (StaticBinOp::Mul, _) if !matches!(ty, StaticScalarTy::F32 | StaticScalarTy::F64) => {
                if is_64 {
                    StaticBytecode::Mul2Wide(v_rhs)
                } else {
                    StaticBytecode::Mul2(v_rhs)
                }
            }
            (StaticBinOp::Div, _) if !matches!(ty, StaticScalarTy::F32 | StaticScalarTy::F64) => {
                if is_64 {
                    StaticBytecode::Div2Wide(v_rhs)
                } else {
                    StaticBytecode::Div2(v_rhs)
                }
            }
            (StaticBinOp::UDiv, _) if !matches!(ty, StaticScalarTy::F32 | StaticScalarTy::F64) => {
                if is_64 {
                    StaticBytecode::Divu2Wide(v_rhs)
                } else {
                    StaticBytecode::Divu2(v_rhs)
                }
            }
            (StaticBinOp::Rem, _) if !matches!(ty, StaticScalarTy::F32 | StaticScalarTy::F64) => {
                if is_64 {
                    StaticBytecode::Mod2Wide(v_rhs)
                } else {
                    StaticBytecode::Mod2(v_rhs)
                }
            }
            (StaticBinOp::URem, _) if !matches!(ty, StaticScalarTy::F32 | StaticScalarTy::F64) => {
                if is_64 {
                    StaticBytecode::Modu2Wide(v_rhs)
                } else {
                    StaticBytecode::Modu2(v_rhs)
                }
            }
            (StaticBinOp::BitAnd, _)
                if !matches!(ty, StaticScalarTy::F32 | StaticScalarTy::F64) =>
            {
                if is_64 {
                    StaticBytecode::And2Wide(v_rhs)
                } else {
                    StaticBytecode::And2(v_rhs)
                }
            }
            (StaticBinOp::BitOr, _) if !matches!(ty, StaticScalarTy::F32 | StaticScalarTy::F64) => {
                if is_64 {
                    StaticBytecode::Or2Wide(v_rhs)
                } else {
                    StaticBytecode::Or2(v_rhs)
                }
            }
            (StaticBinOp::BitXor, _)
                if !matches!(ty, StaticScalarTy::F32 | StaticScalarTy::F64) =>
            {
                if is_64 {
                    StaticBytecode::Xor2Wide(v_rhs)
                } else {
                    StaticBytecode::Xor2(v_rhs)
                }
            }
            (StaticBinOp::Shl, _) if !matches!(ty, StaticScalarTy::F32 | StaticScalarTy::F64) => {
                if is_64 {
                    StaticBytecode::Shl2Wide(v_rhs)
                } else {
                    StaticBytecode::Shl2(v_rhs)
                }
            }
            (StaticBinOp::Shr, _) if !matches!(ty, StaticScalarTy::F32 | StaticScalarTy::F64) => {
                if is_64 {
                    StaticBytecode::Shr2Wide(v_rhs)
                } else {
                    StaticBytecode::Shr2(v_rhs)
                }
            }
            (StaticBinOp::Ashr, _) if !matches!(ty, StaticScalarTy::F32 | StaticScalarTy::F64) => {
                if is_64 {
                    StaticBytecode::Ashr2Wide(v_rhs)
                } else {
                    StaticBytecode::Ashr2(v_rhs)
                }
            }
            _ => {
                return Err(LowerError::UnsupportedInstruction {
                    func: self.func_id,
                    message: format!("invalid StaticBinary ({op:?}, {ty:?})"),
                });
            }
        };

        codes.push(bc);
        if !op.is_three_way_cmp() {
            self.emit_sub32_narrow_if_needed(ty, codes);
        }
        self.finish_acc_result(res, out_kind, acc, codes)?;
        Ok(())
    }

    /// Emit a conditional jump to `true_target` testing `lhs OP rhs` in domain
    /// `ty`. Returns `Ok(true)` if the emitted trailing jump instruction can be
    /// inverted in-place by `layout` when `true_dest` falls through (without
    /// altering IEEE-754 `NaN` behavior!).
    #[expect(
        clippy::too_many_arguments,
        reason = "comparison branch lowering takes predicate, domain, operands, label, and accumulator context"
    )]
    fn emit_static_compare_branch(
        &self,
        op: StaticCmpOp,
        ty: StaticCmpTy,
        lhs: ValueId,
        rhs: ValueId,
        true_target: Label,
        acc: &mut AccState,
        codes: &mut Vec<StaticBytecode>,
    ) -> Result<bool, LowerError> {
        match ty {
            StaticCmpTy::I32 => {
                if self.is_zero_i32_const(rhs) {
                    self.ensure_acc(lhs, RegKind::Bits32, acc, codes)?;
                    codes.push(zero_i32_jump(op, true_target));
                    return Ok(true);
                }
                let v_rhs = self.prep_u8_reg(rhs, RegKind::Bits32, 0, codes)?;
                self.ensure_acc_with_scratch(lhs, RegKind::Bits32, 2, acc, codes)?;
                let bc = match op {
                    StaticCmpOp::Eq => StaticBytecode::Jeq(v_rhs, true_target),
                    StaticCmpOp::Ne => StaticBytecode::Jne(v_rhs, true_target),
                    StaticCmpOp::Lt => StaticBytecode::Jlt(v_rhs, true_target),
                    StaticCmpOp::Le => StaticBytecode::Jle(v_rhs, true_target),
                    StaticCmpOp::Gt => StaticBytecode::Jgt(v_rhs, true_target),
                    StaticCmpOp::Ge => StaticBytecode::Jge(v_rhs, true_target),
                };
                codes.push(bc);
                Ok(true)
            }
            StaticCmpTy::Ref => {
                let is_eq = match op {
                    StaticCmpOp::Eq => true,
                    StaticCmpOp::Ne => false,
                    _ => {
                        return Err(LowerError::UnsupportedInstruction {
                            func: self.func_id,
                            message: format!("StaticCmpTy::Ref supports only Eq/Ne, got {op:?}"),
                        });
                    }
                };
                if self.is_null_const(rhs) {
                    self.ensure_acc(lhs, RegKind::Obj, acc, codes)?;
                    codes.push(if is_eq {
                        StaticBytecode::JeqzObj(true_target)
                    } else {
                        StaticBytecode::JnezObj(true_target)
                    });
                    return Ok(true);
                }
                if self.is_null_const(lhs) && !self.fusion.suppressed_values.contains(&rhs) {
                    self.ensure_acc(rhs, RegKind::Obj, acc, codes)?;
                    codes.push(if is_eq {
                        StaticBytecode::JeqzObj(true_target)
                    } else {
                        StaticBytecode::JnezObj(true_target)
                    });
                    return Ok(true);
                }
                let v_rhs = self.prep_u8_reg(rhs, RegKind::Obj, 0, codes)?;
                self.ensure_acc_with_scratch(lhs, RegKind::Obj, 2, acc, codes)?;
                codes.push(if is_eq {
                    StaticBytecode::JeqObj(v_rhs, true_target)
                } else {
                    StaticBytecode::JneObj(v_rhs, true_target)
                });
                Ok(true)
            }
            StaticCmpTy::U32 => {
                let v_rhs = self.prep_u8_reg(rhs, RegKind::Bits32, 0, codes)?;
                self.ensure_acc_with_scratch(lhs, RegKind::Bits32, 2, acc, codes)?;
                codes.push(StaticBytecode::Ucmp(v_rhs));
                *acc = AccState::Unknown;
                codes.push(zero_i32_jump(op, true_target));
                Ok(true)
            }
            StaticCmpTy::I64 => {
                let v_rhs = self.prep_u8_reg(rhs, RegKind::Bits64, 0, codes)?;
                self.ensure_acc_with_scratch(lhs, RegKind::Bits64, 2, acc, codes)?;
                codes.push(StaticBytecode::CmpWide(v_rhs));
                *acc = AccState::Unknown;
                codes.push(zero_i32_jump(op, true_target));
                Ok(true)
            }
            StaticCmpTy::U64 => {
                let v_rhs = self.prep_u8_reg(rhs, RegKind::Bits64, 0, codes)?;
                self.ensure_acc_with_scratch(lhs, RegKind::Bits64, 2, acc, codes)?;
                codes.push(StaticBytecode::UcmpWide(v_rhs));
                *acc = AccState::Unknown;
                codes.push(zero_i32_jump(op, true_target));
                Ok(true)
            }
            StaticCmpTy::F32 | StaticCmpTy::F64 => {
                let is_64 = ty == StaticCmpTy::F64;
                let width = if is_64 {
                    RegKind::Bits64
                } else {
                    RegKind::Bits32
                };
                let v_rhs = self.prep_u8_reg(rhs, width, 0, codes)?;
                self.ensure_acc_with_scratch(lhs, width, 2, acc, codes)?;
                // IEEE-754 NaN parity:
                // - `Fcmpg` returns `+1` when either operand is `NaN`:
                //   `+1 < 0` (false), `+1 <= 0` (false), `+1 == 0` (false),
                //   `+1 != 0` (true — IEEE `!=` is true on `NaN`!).
                // - `Fcmpl` returns `-1` when either operand is `NaN`:
                //   `-1 > 0` (false), `-1 >= 0` (false).
                // Note: inverting the trailing integer zero-jump (`Jltz` <-> `Jgez`,
                // `Jgtz` <-> `Jlez`, `Jeqz` <-> `Jnez`) AFTER `Fcmpg`/`Fcmpl`
                // preserves 100% IEEE-754 `NaN` semantics because `acc` is an
                // exact `-1/0/+1` `i32`!
                let cmp_bc = match (op, is_64) {
                    (
                        StaticCmpOp::Lt | StaticCmpOp::Le | StaticCmpOp::Eq | StaticCmpOp::Ne,
                        false,
                    ) => StaticBytecode::Fcmpg(v_rhs),
                    (
                        StaticCmpOp::Lt | StaticCmpOp::Le | StaticCmpOp::Eq | StaticCmpOp::Ne,
                        true,
                    ) => StaticBytecode::FcmpgWide(v_rhs),
                    (StaticCmpOp::Gt | StaticCmpOp::Ge, false) => StaticBytecode::Fcmpl(v_rhs),
                    (StaticCmpOp::Gt | StaticCmpOp::Ge, true) => StaticBytecode::FcmplWide(v_rhs),
                };
                codes.push(cmp_bc);
                *acc = AccState::Unknown;
                codes.push(zero_i32_jump(op, true_target));
                Ok(true)
            }
        }
    }

    fn is_zero_i32_const(&self, val: ValueId) -> bool {
        let Some(v) = self.module.value(val) else {
            return false;
        };
        let cid = match v.def {
            ValueDef::Const(c) => Some(c),
            ValueDef::Inst(iid) => match self.module.inst(iid).map(|i| &i.op) {
                Some(Op::LoadConst(c)) => Some(*c),
                _ => None,
            },
            _ => None,
        };
        cid.and_then(|c| self.module.consts.get(c))
            .is_some_and(|c| {
                matches!(
                    c,
                    ConstView::Int32(0) | ConstView::Bool(false) | ConstView::Int8(0)
                )
            })
    }

    fn is_null_const(&self, val: ValueId) -> bool {
        let Some(v) = self.module.value(val) else {
            return false;
        };
        let cid = match v.def {
            ValueDef::Const(c) => Some(c),
            ValueDef::Inst(iid) => match self.module.inst(iid).map(|i| &i.op) {
                Some(Op::LoadConst(c)) => Some(*c),
                _ => None,
            },
            _ => None,
        };
        cid.and_then(|c| self.module.consts.get(c))
            .is_some_and(|c| matches!(c, ConstView::Null))
    }

    fn field_reg_kind(
        &self,
        class: ClassId,
        field: FieldId,
        fallback_val: Option<ValueId>,
    ) -> RegKind {
        if let Some(cls) = self.module.class(class)
            && let Some(fd) = cls.fields.get(field.index())
            && let Some(k) = abi_ty_reg_kind(&fd.ty)
        {
            return k;
        }
        fallback_val
            .map(|v| self.alloc.reg_kinds.of(v))
            .unwrap_or(RegKind::Obj)
    }

    fn emit_typed_call(
        &self,
        flavor: StaticCallFlavor,
        mid: EntityId,
        callee_fid: Option<FuncId>,
        sig_param_offset: usize,
        full_args: &[ValueId],
        codes: &mut Vec<StaticBytecode>,
    ) -> Result<(), LowerError> {
        let mut arg_regs: [u16; 4] = [0; 4];
        let can_use_short = if full_args.len() <= 4 {
            let mut all_u4 = true;
            for (i, &a) in full_args.iter().enumerate() {
                let r = self.reg_of(a)?;
                if r >= 16 {
                    all_u4 = false;
                    break;
                }
                arg_regs[i] = r;
            }
            all_u4
        } else {
            false
        };

        if can_use_short {
            let bc = match (flavor, full_args.len()) {
                (StaticCallFlavor::Static, 0..=2) => {
                    StaticBytecode::CallShort(mid, Reg(arg_regs[0]), Reg(arg_regs[1]))
                }
                (StaticCallFlavor::Static, 3..=4) => StaticBytecode::Call(
                    mid,
                    Reg(arg_regs[0]),
                    Reg(arg_regs[1]),
                    Reg(arg_regs[2]),
                    Reg(arg_regs[3]),
                ),
                (StaticCallFlavor::Initobj, 0..=2) => {
                    StaticBytecode::InitobjShort(mid, Reg(arg_regs[0]), Reg(arg_regs[1]))
                }
                (StaticCallFlavor::Initobj, 3..=4) => StaticBytecode::Initobj(
                    mid,
                    Reg(arg_regs[0]),
                    Reg(arg_regs[1]),
                    Reg(arg_regs[2]),
                    Reg(arg_regs[3]),
                ),
                (StaticCallFlavor::Virtual, 1..=2) => {
                    StaticBytecode::CallVirtShort(mid, Reg(arg_regs[0]), Reg(arg_regs[1]))
                }
                (StaticCallFlavor::Virtual, 3..=4) => StaticBytecode::CallVirt(
                    mid,
                    Reg(arg_regs[0]),
                    Reg(arg_regs[1]),
                    Reg(arg_regs[2]),
                    Reg(arg_regs[3]),
                ),
                (StaticCallFlavor::EtsByName, 1..=2) => {
                    StaticBytecode::EtsCallNameShort(mid, Reg(arg_regs[0]), Reg(arg_regs[1]))
                }
                (StaticCallFlavor::EtsByName, 3..=4) => StaticBytecode::EtsCallName(
                    mid,
                    Reg(arg_regs[0]),
                    Reg(arg_regs[1]),
                    Reg(arg_regs[2]),
                    Reg(arg_regs[3]),
                ),
                _ => {
                    return Err(LowerError::UnsupportedInstruction {
                        func: self.func_id,
                        message: "virtual/by-name call requires a receiver argument".to_string(),
                    });
                }
            };
            codes.push(bc);
            return Ok(());
        }

        // `.range` call: copy arguments into the reserved consecutive window
        // `win_base .. win_base + full_args.len()` (`win_base <= 255`).
        let win_base = self
            .alloc
            .call_window_base
            .ok_or(LowerError::MissingCallWindow(self.func_id))?;
        if win_base > 255 {
            return Err(LowerError::CallWindowOverflow(self.func_id));
        }
        if full_args.len() > self.alloc.call_window_len {
            return Err(LowerError::MissingCallWindow(self.func_id));
        }

        let callee_sig = callee_fid
            .and_then(|fid| self.module.func(fid))
            .and_then(|f| f.sig.as_ref());

        for (k, &arg_val) in full_args.iter().enumerate() {
            let src_reg = self.reg_of(arg_val)?;
            let dst_reg = win_base
                .checked_add(u16::try_from(k).map_err(|_| LowerError::CallArgcOverflow {
                    func: self.func_id,
                    argc: full_args.len(),
                })?)
                .ok_or(LowerError::RegisterOverflow(self.func_id))?;
            if src_reg != dst_reg {
                let kind = callee_sig
                    .and_then(|s| s.param_tys.get(sig_param_offset + k))
                    .and_then(abi_ty_reg_kind)
                    .unwrap_or_else(|| self.alloc.reg_kinds.of(arg_val));
                codes.push(kind.emit_mov(dst_reg, src_reg));
            }
        }

        let bc = match flavor {
            StaticCallFlavor::Static => StaticBytecode::CallRange(mid, Reg(win_base)),
            StaticCallFlavor::Initobj => StaticBytecode::InitobjRange(mid, Reg(win_base)),
            StaticCallFlavor::Virtual => StaticBytecode::CallVirtRange(mid, Reg(win_base)),
            StaticCallFlavor::EtsByName => StaticBytecode::EtsCallNameRange(mid, Reg(win_base)),
        };
        codes.push(bc);
        Ok(())
    }

    fn finish_call_result(
        &self,
        callee_fid: Option<FuncId>,
        res: Option<ValueId>,
        acc: &mut AccState,
        codes: &mut Vec<StaticBytecode>,
    ) -> Result<(), LowerError> {
        let callee_ret_ty = callee_fid
            .and_then(|fid| self.module.func(fid))
            .and_then(|f| f.sig.as_ref())
            .and_then(|s| s.return_ty.as_ref());
        if matches!(callee_ret_ty, Some(Ty::Static(StaticTy::Void))) {
            *acc = AccState::Unknown;
            return Ok(());
        }
        let kind = callee_ret_ty
            .and_then(abi_ty_reg_kind)
            .or_else(|| res.map(|v| self.alloc.reg_kinds.of(v)))
            .unwrap_or(RegKind::Obj);
        self.finish_acc_result(res, kind, acc, codes)
    }

    fn is_f64_value(&self, val: ValueId) -> bool {
        if let Some(v) = self.module.value(val)
            && matches!(v.ty, Ty::Static(StaticTy::F64))
        {
            return true;
        }
        self.alloc.reg_kinds.of(val) == RegKind::Bits64
            && self
                .module
                .value(val)
                .is_none_or(|v| !matches!(v.ty, Ty::Static(StaticTy::I64 | StaticTy::U64)))
    }

    fn ensure_index_as_f64_in_acc(
        &self,
        index: ValueId,
        acc: &mut AccState,
        codes: &mut Vec<StaticBytecode>,
    ) -> Result<(), LowerError> {
        let val_ty = self.module.value(index).map(|v| &v.ty);
        match val_ty {
            Some(Ty::Static(StaticTy::F64)) => {
                self.ensure_acc(index, RegKind::Bits64, acc, codes)?;
            }
            Some(Ty::Static(StaticTy::F32)) => {
                self.ensure_acc(index, RegKind::Bits32, acc, codes)?;
                codes.push(StaticBytecode::F32tof64);
                *acc = AccState::Unknown;
            }
            Some(Ty::Static(StaticTy::I64)) => {
                self.ensure_acc(index, RegKind::Bits64, acc, codes)?;
                codes.push(StaticBytecode::I64tof64);
                *acc = AccState::Unknown;
            }
            Some(Ty::Static(StaticTy::U64)) => {
                self.ensure_acc(index, RegKind::Bits64, acc, codes)?;
                codes.push(StaticBytecode::U64tof64);
                *acc = AccState::Unknown;
            }
            Some(Ty::Static(StaticTy::U1 | StaticTy::U8 | StaticTy::U16 | StaticTy::U32)) => {
                self.ensure_acc(index, RegKind::Bits32, acc, codes)?;
                codes.push(StaticBytecode::U32tof64);
                *acc = AccState::Unknown;
            }
            _ => {
                let kind = self.alloc.reg_kinds.of(index);
                if kind == RegKind::Bits64 {
                    self.ensure_acc(index, RegKind::Bits64, acc, codes)?;
                } else {
                    self.ensure_acc(index, RegKind::Bits32, acc, codes)?;
                    codes.push(StaticBytecode::I32tof64);
                    *acc = AccState::Unknown;
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dynamic interop call lowering takes instruction ID, callee/this/args, call kind, and emission state"
    )]
    fn emit_any_call(
        &mut self,
        iid: InstId,
        callee: ValueId,
        this: Option<ValueId>,
        args: &[ValueId],
        kind: CallKind,
        res: Option<ValueId>,
        acc: &mut AccState,
        codes: &mut Vec<StaticBytecode>,
    ) -> Result<(), LowerError> {
        if args.len() > 255 {
            return Err(LowerError::CallArgcOverflow {
                func: self.func_id,
                argc: args.len(),
            });
        }

        if kind == CallKind::Dynamic
            && let Some((recv, name)) =
                resolve_any_call_this_target(self.module, self.fusion, iid, callee, this)
        {
            let sid = self.pool.intern(
                self.func_id,
                StaticEntityKind::StringId,
                SymbolicStaticEntity::String(name),
            )?;
            let ic = self.next_any_ic();
            match args {
                [] => {
                    let recv_u8 = self.prep_u8_reg(recv, RegKind::Obj, 0, codes)?;
                    codes.push(StaticBytecode::AnyCallThis0(sid, recv_u8, ic));
                }
                [arg0] if self.reg_of(recv)? <= 15 && self.reg_of(*arg0)? <= 15 => {
                    let r_recv = Reg(self.reg_of(recv)?);
                    let r_arg = Reg(self.reg_of(*arg0)?);
                    codes.push(StaticBytecode::AnyCallThisShort(sid, r_recv, r_arg, ic));
                }
                _ => {
                    let win_base = self
                        .alloc
                        .call_window_base
                        .ok_or(LowerError::MissingCallWindow(self.func_id))?;
                    if win_base > 255 {
                        return Err(LowerError::CallWindowOverflow(self.func_id));
                    }
                    if args.len() > self.alloc.call_window_len {
                        return Err(LowerError::MissingCallWindow(self.func_id));
                    }
                    for (k, &a) in args.iter().enumerate() {
                        let ar = self.reg_of(a)?;
                        let dr = win_base + k as u16;
                        if ar != dr {
                            codes.push(StaticBytecode::MovObj(Reg(dr), Reg(ar)));
                        }
                    }
                    let recv_u8 = self.prep_u8_reg(recv, RegKind::Obj, 0, codes)?;
                    codes.push(StaticBytecode::AnyCallThisRange(
                        sid,
                        recv_u8,
                        Reg(win_base),
                        Imm(args.len() as i64),
                        ic,
                    ));
                }
            }
            self.finish_acc_result(res, RegKind::Obj, acc, codes)?;
            return Ok(());
        }

        if !matches!(kind, CallKind::Dynamic | CallKind::New) || this.is_some() {
            return Err(LowerError::UnsupportedInstruction {
                func: self.func_id,
                message: format!(
                    "Op::Call(kind={kind:?}, has_this={}) has no static bytecode encoding",
                    this.is_some()
                ),
            });
        }

        let is_new = kind == CallKind::New;
        let ic = self.next_any_ic();
        match args {
            [] => {
                let c_u8 = self.prep_u8_reg(callee, RegKind::Obj, 0, codes)?;
                if is_new {
                    codes.push(StaticBytecode::AnyCallNew0(c_u8, ic));
                } else {
                    codes.push(StaticBytecode::AnyCall0(c_u8, ic));
                }
            }
            [arg0] if self.reg_of(callee)? <= 15 && self.reg_of(*arg0)? <= 15 => {
                let r_c = Reg(self.reg_of(callee)?);
                let r_a = Reg(self.reg_of(*arg0)?);
                if is_new {
                    codes.push(StaticBytecode::AnyCallNewShort(r_c, r_a, ic));
                } else {
                    codes.push(StaticBytecode::AnyCallShort(r_c, r_a, ic));
                }
            }
            _ => {
                let win_base = self
                    .alloc
                    .call_window_base
                    .ok_or(LowerError::MissingCallWindow(self.func_id))?;
                if win_base > 255 {
                    return Err(LowerError::CallWindowOverflow(self.func_id));
                }
                if args.len() > self.alloc.call_window_len {
                    return Err(LowerError::MissingCallWindow(self.func_id));
                }
                for (k, &a) in args.iter().enumerate() {
                    let ar = self.reg_of(a)?;
                    let dr = win_base + k as u16;
                    if ar != dr {
                        codes.push(StaticBytecode::MovObj(Reg(dr), Reg(ar)));
                    }
                }
                let c_u8 = self.prep_u8_reg(callee, RegKind::Obj, 0, codes)?;
                if is_new {
                    codes.push(StaticBytecode::AnyCallNewRange(
                        c_u8,
                        Reg(win_base),
                        Imm(args.len() as i64),
                        ic,
                    ));
                } else {
                    codes.push(StaticBytecode::AnyCallRange(
                        c_u8,
                        Reg(win_base),
                        Imm(args.len() as i64),
                        ic,
                    ));
                }
            }
        }
        self.finish_acc_result(res, RegKind::Obj, acc, codes)?;
        Ok(())
    }

    fn emit_switch(
        &mut self,
        data: &SwitchData,
        acc: &mut AccState,
        codes: &mut Vec<StaticBytecode>,
    ) -> Result<(), LowerError> {
        let disc_kind = self.alloc.reg_kinds.of(data.discriminant);

        for &SwitchCase {
            value: cid,
            target: target_bb,
        } in &data.cases
        {
            let lbl = Label(target_bb.0);
            let Some(c) = self.module.consts.get(cid) else {
                return Err(LowerError::UnsupportedInstruction {
                    func: self.func_id,
                    message: format!("Switch case references dangling ConstId {cid:?}"),
                });
            };
            match (disc_kind, c) {
                (
                    RegKind::Bits32,
                    ConstView::Int32(0) | ConstView::Bool(false) | ConstView::Int8(0),
                ) => {
                    self.ensure_acc(data.discriminant, RegKind::Bits32, acc, codes)?;
                    codes.push(StaticBytecode::Jeqz(lbl));
                }
                (RegKind::Bits32, ConstView::Int32(n)) => {
                    let s0 = self.scratch(0)?;
                    codes.push(StaticBytecode::Movi(Reg(s0), Imm(i64::from(n as i32))));
                    self.ensure_acc_with_scratch(
                        data.discriminant,
                        RegKind::Bits32,
                        2,
                        acc,
                        codes,
                    )?;
                    codes.push(StaticBytecode::Jeq(Reg(s0), lbl));
                }
                (RegKind::Bits32, ConstView::Bool(b)) => {
                    let s0 = self.scratch(0)?;
                    codes.push(StaticBytecode::Movi(Reg(s0), Imm(i64::from(b))));
                    self.ensure_acc_with_scratch(
                        data.discriminant,
                        RegKind::Bits32,
                        2,
                        acc,
                        codes,
                    )?;
                    codes.push(StaticBytecode::Jeq(Reg(s0), lbl));
                }
                (RegKind::Bits32, ConstView::Int8(n)) => {
                    let s0 = self.scratch(0)?;
                    codes.push(StaticBytecode::Movi(Reg(s0), Imm(i64::from(n as i8))));
                    self.ensure_acc_with_scratch(
                        data.discriminant,
                        RegKind::Bits32,
                        2,
                        acc,
                        codes,
                    )?;
                    codes.push(StaticBytecode::Jeq(Reg(s0), lbl));
                }
                (RegKind::Bits32, ConstView::Float32(bits)) => {
                    let s0 = self.scratch(0)?;
                    codes.push(StaticBytecode::Fmovi(Reg(s0), Imm(i64::from(bits as i32))));
                    self.ensure_acc_with_scratch(
                        data.discriminant,
                        RegKind::Bits32,
                        2,
                        acc,
                        codes,
                    )?;
                    codes.push(StaticBytecode::Fcmpg(Reg(s0)));
                    *acc = AccState::Unknown;
                    codes.push(StaticBytecode::Jeqz(lbl));
                }
                (RegKind::Bits64, ConstView::Int64(n)) => {
                    let s0 = self.scratch(0)?;
                    codes.push(StaticBytecode::MoviWide(Reg(s0), Imm(n)));
                    self.ensure_acc_with_scratch(
                        data.discriminant,
                        RegKind::Bits64,
                        2,
                        acc,
                        codes,
                    )?;
                    codes.push(StaticBytecode::CmpWide(Reg(s0)));
                    *acc = AccState::Unknown;
                    codes.push(StaticBytecode::Jeqz(lbl));
                }
                (RegKind::Bits64, ConstView::UInt64(n)) => {
                    let s0 = self.scratch(0)?;
                    codes.push(StaticBytecode::MoviWide(Reg(s0), Imm(n as i64)));
                    self.ensure_acc_with_scratch(
                        data.discriminant,
                        RegKind::Bits64,
                        2,
                        acc,
                        codes,
                    )?;
                    codes.push(StaticBytecode::UcmpWide(Reg(s0)));
                    *acc = AccState::Unknown;
                    codes.push(StaticBytecode::Jeqz(lbl));
                }
                (RegKind::Bits64, ConstView::Number(bits)) => {
                    let s0 = self.scratch(0)?;
                    codes.push(StaticBytecode::FmoviWide(Reg(s0), Imm(bits as i64)));
                    self.ensure_acc_with_scratch(
                        data.discriminant,
                        RegKind::Bits64,
                        2,
                        acc,
                        codes,
                    )?;
                    codes.push(StaticBytecode::FcmpgWide(Reg(s0)));
                    *acc = AccState::Unknown;
                    codes.push(StaticBytecode::Jeqz(lbl));
                }
                (RegKind::Obj, ConstView::Null) => {
                    self.ensure_acc(data.discriminant, RegKind::Obj, acc, codes)?;
                    codes.push(StaticBytecode::JeqzObj(lbl));
                }
                (RegKind::Obj, ConstView::String(sym)) => {
                    let eid = self.pool.intern(
                        self.func_id,
                        StaticEntityKind::StringId,
                        SymbolicStaticEntity::String(sym),
                    )?;
                    let s0 = self.scratch(0)?;
                    codes.push(StaticBytecode::LdaStr(eid));
                    codes.push(StaticBytecode::StaObj(Reg(s0)));
                    *acc = AccState::Unknown;
                    let disc_u4 = self.prep_u4_reg(data.discriminant, RegKind::Obj, 1, codes)?;
                    codes.push(StaticBytecode::EtsStrictequals(disc_u4, Reg(s0)));
                    *acc = AccState::Unknown;
                    codes.push(StaticBytecode::Jnez(lbl));
                }
                (_, other) => {
                    return Err(LowerError::UnsupportedInstruction {
                        func: self.func_id,
                        message: format!(
                            "Switch case constant {other:?} incompatible with discriminant kind {disc_kind:?}"
                        ),
                    });
                }
            }
        }

        codes.push(StaticBytecode::Jmp(Label(data.default_dest.0)));
        // Earlier switch case comparisons (`fcmpg*`, `cmp.64`, `ucmp.64`,
        // `lda.str` + `ets.strictequals`) clobber `acc` before jumping to their
        // target blocks, so `acc` cannot be assumed to hold `discriminant` on
        // exit from the `Switch` block.
        *acc = AccState::Unknown;
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum StaticCallFlavor {
    Static,
    Initobj,
    Virtual,
    EtsByName,
}

#[inline]
const fn zero_i32_jump(op: StaticCmpOp, target: Label) -> StaticBytecode {
    match op {
        StaticCmpOp::Eq => StaticBytecode::Jeqz(target),
        StaticCmpOp::Ne => StaticBytecode::Jnez(target),
        StaticCmpOp::Lt => StaticBytecode::Jltz(target),
        StaticCmpOp::Le => StaticBytecode::Jlez(target),
        StaticCmpOp::Gt => StaticBytecode::Jgtz(target),
        StaticCmpOp::Ge => StaticBytecode::Jgez(target),
    }
}

/// Complete `11 × 11` `(StaticScalarTy, StaticScalarTy)` cast instruction table
/// covering all 35 hardware `static_core` casts plus identity and 2-step sub-32
/// compositions.
fn static_cast_sequence(from: StaticScalarTy, to: StaticScalarTy) -> &'static [StaticBytecode] {
    use StaticBytecode::*;
    use StaticScalarTy as S;

    if from == to {
        return &[];
    }

    match (from, to) {
        // Direct hardware casts from `I32` (and sign-extended `I8` / `I16` in `i32` regs)
        (S::I32 | S::I8 | S::I16, S::F32) => &[I32tof32],
        (S::I32 | S::I8 | S::I16, S::F64) => &[I32tof64],
        (S::I32 | S::I8 | S::I16, S::U1) => &[I32tou1],
        (S::I32 | S::I8 | S::I16, S::I64 | S::U64) => &[I32toi64],
        (S::I32 | S::I16, S::I8) => &[I32toi8],
        (S::I32 | S::I8 | S::I16, S::U8) => &[I32tou8],
        (S::I32, S::I16) => &[I32toi16],
        (S::I32 | S::I8 | S::I16, S::U16) => &[I32tou16],
        (S::I8, S::I8 | S::I16) | (S::I16, S::I16) | (S::I32 | S::I8 | S::I16, S::I32 | S::U32) => {
            &[]
        }

        // Direct hardware casts from `U32` (and zero-extended `U1` / `U8` / `U16` in `u32` regs)
        (S::U32 | S::U1 | S::U8 | S::U16, S::F32) => &[U32tof32],
        (S::U32 | S::U1 | S::U8 | S::U16, S::F64) => &[U32tof64],
        (S::U32 | S::U8 | S::U16, S::U1) => &[U32tou1],
        (S::U32 | S::U1 | S::U8 | S::U16, S::I64 | S::U64) => &[U32toi64],
        (S::U32 | S::U8 | S::U16, S::I8) => &[U32toi8],
        (S::U32 | S::U16, S::U8) => &[U32tou8],
        (S::U32 | S::U16, S::I16) => &[U32toi16],
        (S::U32, S::U16) => &[U32tou16],
        (S::U1, S::U1 | S::I8 | S::U8 | S::I16 | S::U16 | S::I32 | S::U32)
        | (S::U8, S::U8 | S::I16 | S::U16 | S::I32 | S::U32)
        | (S::U16, S::U16)
        | (S::U16 | S::U32, S::I32 | S::U32) => &[],

        // Direct & 2-step casts from `I64`
        (S::I64, S::F32) => &[I64tof32],
        (S::I64, S::F64) => &[I64tof64],
        (S::I64, S::U1) => &[I64tou1],
        (S::I64, S::I32 | S::U32) => &[I64toi32],
        (S::I64, S::I8) => &[I64toi32, I32toi8],
        (S::I64, S::U8) => &[I64toi32, I32tou8],
        (S::I64, S::I16) => &[I64toi32, I32toi16],
        (S::I64, S::U16) => &[I64toi32, I32tou16],
        (S::I64, S::I64 | S::U64) => &[],

        // Direct & 2-step casts from `U64`
        (S::U64, S::F32) => &[U64tof32],
        (S::U64, S::F64) => &[U64tof64],
        (S::U64, S::U1) => &[U64tou1],
        (S::U64, S::I32) => &[U64toi32],
        (S::U64, S::U32) => &[U64tou32],
        (S::U64, S::I8) => &[U64tou32, U32toi8],
        (S::U64, S::U8) => &[U64tou32, U32tou8],
        (S::U64, S::I16) => &[U64tou32, U32toi16],
        (S::U64, S::U16) => &[U64tou32, U32tou16],
        (S::U64, S::I64 | S::U64) => &[],

        // Direct & 2-step casts from `F32`
        (S::F32, S::F64) => &[F32tof64],
        (S::F32, S::I32) => &[F32toi32],
        (S::F32, S::U32) => &[F32tou32],
        (S::F32, S::I64) => &[F32toi64],
        (S::F32, S::U64) => &[F32tou64],
        (S::F32, S::U1) => &[F32toi32, I32tou1],
        (S::F32, S::I8) => &[F32toi32, I32toi8],
        (S::F32, S::U8) => &[F32tou32, U32tou8],
        (S::F32, S::I16) => &[F32toi32, I32toi16],
        (S::F32, S::U16) => &[F32tou32, U32tou16],
        (S::F32, S::F32) => &[],

        // Direct & 2-step casts from `F64`
        (S::F64, S::F32) => &[F64tof32],
        (S::F64, S::I32) => &[F64toi32],
        (S::F64, S::U32) => &[F64tou32],
        (S::F64, S::I64) => &[F64toi64],
        (S::F64, S::U64) => &[F64tou64],
        (S::F64, S::U1) => &[F64toi32, I32tou1],
        (S::F64, S::I8) => &[F64toi32, I32toi8],
        (S::F64, S::U8) => &[F64tou32, U32tou8],
        (S::F64, S::I16) => &[F64toi32, I32toi16],
        (S::F64, S::U16) => &[F64tou32, U32tou16],
        (S::F64, S::F64) => &[],
    }
}
