//! Static ArkTS 1.2 (`static_core`) Braun SSA method lifting and exhaustive
//! `308`-opcode [`StaticBytecode`] → [`erek_ir::Op`] translation (`#66`).
//!
//! Operand-order contract verified against `vendor/static_core/static_core/isa/isa.yaml`
//! and `vendor/static_core/static_core/plugins/ets/isa/isa.yaml`:
//! - In `static_core`, accumulator-input binary ops (`sub2`, `div2`, `mod2`,
//!   `divu2`, `modu2`, `fsub2*`, `fdiv2*`, `fmod2*`, `shl2*`, `shr2*`, `ashr2*`),
//!   3-address accumulator-source ops (`sub2v`, `div2v`, `shl2v`, …), immediate
//!   ops (`subi`, `divi`, `modi`, `shli`, `shri`, `ashri`), 3-way comparisons
//!   (`cmp.64`, `ucmp*`, `fcmpg*`, `fcmpl*`), and conditional jumps (`jeq*`,
//!   `jne*`, `jlt*`, `jle*`, `jgt*`, `jge*`) ALWAYS place **`acc` on the left
//!   (`lhs = acc, rhs = v / imm`)** — opposite to dynamic `es2abc`!
//! - Register-to-field stores `stobj.v* v1, v2, field_id` store **`v1` (`val`)
//!   into `v2` (`obj`)** (`v2.set(field, v1)`).
//! - Array loads `ldarr* v_arr` / `fldarr* v_arr` take `arr = v_arr, idx = acc`;
//!   array stores `starr* v_arr, v_idx` / `fstarr* v_arr, v_idx` take
//!   `arr = v_arr, idx = v_idx, val = acc`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::AtomicU8;

use erek_abc::isa::{EntityId, Label, Reg, StaticBytecode, StaticEntityKind};
use erek_abc::model::StaticMethodEntities;
use erek_abc::{File, Method, MethodBody, MethodCode, StaticEntityRef, StringId};
use erek_ir::op::{
    CallKind, CmpOp, EtsAsyncKind, StaticBinOp, StaticCmpOp, StaticCmpTy, StaticElemTy,
    StaticScalarTy, StaticUnOp,
};
use erek_ir::ssa_build::{
    IrArenas, LocalArenas, RegOrAcc, SsaBuilder, compute_lexical_augmented_idom,
    prune_non_throwing_exceptional_edges, shrink_function_data, sweep_dead_blocks,
};
use erek_ir::{
    Block, BlockId, Catch, ClassId, ColumnEntry, Const, ConstId, ConstPool, DebugData, DynPrim,
    Edge, EdgeKind, FuncId, FunctionData, Inst, InstId, LineEntry, Loc, LocalName, LocalScope,
    Modifiers, Module, Op, PhiInput, StaticTy, Sym, TryRegion, Ty, Value, ValueDef, ValueId,
};

use super::cfg::{RawCfg, build_static_cfg, static_may_throw_ir};
use super::{
    StaticFieldInfo, StaticMethodInfo, StaticTable, parse_static_local_type_descriptor,
    validate_static_lit_array,
};
use crate::fidelity::{LitOpKind, RawLitOccurrence};
use crate::lift::resolve;
use crate::lift::{LiftBackend, LiftDiagnostic, LiftDiagnosticKind, LiftError, Lifter};

/// Constant-pool side effect recorded by a parallel worker during Pass 2b and
/// replayed sequentially in declaration order during Pass 2c.
pub(crate) enum StaticConstEvent {
    Intern(Const),
    LitArray(u32),
}

/// Shared abstraction over sequential [`SeqStaticBackend`] and parallel
/// [`ParStaticBackend`] so [`lift_static_method_body`] executes one code path.
pub(crate) trait StaticMethodBackend<'f> {
    type Arenas: IrArenas;

    fn file(&self) -> &'f File;
    fn table(&self) -> &StaticTable;
    fn arenas(&self) -> &Self::Arenas;
    fn arenas_mut(&mut self) -> &mut Self::Arenas;
    fn table_and_arenas_mut(&mut self) -> (&StaticTable, &mut Self::Arenas);
    fn sym_of_sid(&self, sid: StringId) -> Option<Sym>;
    fn intern_const(&mut self, c: Const) -> ConstId;
    fn resolve_lit_array(&mut self, table_idx: u32) -> Result<ConstId, LiftError>;
    fn record_lit_occurrence(
        &mut self,
        func_id: FuncId,
        inst_id: InstId,
        op_kind: LitOpKind,
        orig_idx: erek_abc::LiteralArrayIdx,
    );
    fn resolve_source_code(&mut self, sid: StringId) -> Option<Arc<str>>;
}

/// Sequential Pass-2b backend mutating [`Lifter`] directly.
pub(super) struct SeqStaticBackend<'a, 'f> {
    pub(super) lf: &'a mut Lifter<'f>,
    pub(super) table: &'a StaticTable,
}

impl<'f> StaticMethodBackend<'f> for SeqStaticBackend<'_, 'f> {
    type Arenas = Module;

    #[inline]
    fn file(&self) -> &'f File {
        self.lf.file
    }

    #[inline]
    fn table(&self) -> &StaticTable {
        self.table
    }

    #[inline]
    fn arenas(&self) -> &Self::Arenas {
        &self.lf.module
    }

    #[inline]
    fn arenas_mut(&mut self) -> &mut Self::Arenas {
        &mut self.lf.module
    }

    #[inline]
    fn table_and_arenas_mut(&mut self) -> (&StaticTable, &mut Self::Arenas) {
        (self.table, &mut self.lf.module)
    }

    #[inline]
    fn sym_of_sid(&self, sid: StringId) -> Option<Sym> {
        self.lf
            .sid_to_sym
            .get(sid.index())
            .copied()
            .filter(|&raw| raw != u32::MAX)
            .map(Sym::new)
    }

    #[inline]
    fn intern_const(&mut self, c: Const) -> ConstId {
        self.lf.const_scalar(c)
    }

    #[inline]
    fn resolve_lit_array(&mut self, table_idx: u32) -> Result<ConstId, LiftError> {
        resolve::const_for_literal_array(self.lf, table_idx)
    }

    #[inline]
    fn record_lit_occurrence(
        &mut self,
        func_id: FuncId,
        inst_id: InstId,
        op_kind: LitOpKind,
        orig_idx: erek_abc::LiteralArrayIdx,
    ) {
        self.lf
            .backend_record_lit_occurrence(func_id, inst_id, op_kind, orig_idx);
    }

    #[inline]
    fn resolve_source_code(&mut self, sid: StringId) -> Option<Arc<str>> {
        self.lf.backend_resolve_source_code(sid)
    }
}

/// Parallel Pass-2b worker-local backend recording [`StaticConstEvent`]s and
/// local `0`-based arenas.
pub(crate) struct ParStaticBackend<'a, 'f> {
    file: &'f File,
    table: &'a StaticTable,
    base_consts: &'a ConstPool,
    base_const_len: usize,
    base_sid_to_sym: &'a [u32],
    base_lit_cache: &'a HashMap<u32, ConstId>,
    lit_valid_cache: &'a [AtomicU8],
    total_method_count: usize,
    record_fidelity: bool,
    pub(crate) arenas: LocalArenas,
    pub(crate) const_events: Vec<StaticConstEvent>,
    pub(crate) raw_occurrences: Vec<RawLitOccurrence>,
    local_consts: HashMap<Const, ConstId>,
    local_lit_cache: HashMap<u32, ConstId>,
    pub(crate) debug_source_code_sid: Option<StringId>,
    pub(crate) local_const_overflow: bool,
}

impl<'a, 'f> ParStaticBackend<'a, 'f> {
    #[expect(
        clippy::too_many_arguments,
        reason = "borrows immutable Pass-1 slices directly with zero wrapper indirection"
    )]
    pub(crate) fn new(
        file: &'f File,
        table: &'a StaticTable,
        base_consts: &'a ConstPool,
        base_sid_to_sym: &'a [u32],
        base_lit_cache: &'a HashMap<u32, ConstId>,
        lit_valid_cache: &'a [AtomicU8],
        total_method_count: usize,
        insn_hint: usize,
        record_fidelity: bool,
    ) -> Self {
        let mut s = Self::new_with_base_const_len(
            file,
            table,
            base_consts,
            base_consts.len(),
            base_sid_to_sym,
            base_lit_cache,
            lit_valid_cache,
            total_method_count,
            insn_hint,
        );
        s.record_fidelity = record_fidelity;
        s
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "borrows immutable Pass-1 slices directly with explicit base_const_len for boundary tests"
    )]
    pub(crate) fn new_with_base_const_len(
        file: &'f File,
        table: &'a StaticTable,
        base_consts: &'a ConstPool,
        base_const_len: usize,
        base_sid_to_sym: &'a [u32],
        base_lit_cache: &'a HashMap<u32, ConstId>,
        lit_valid_cache: &'a [AtomicU8],
        total_method_count: usize,
        insn_hint: usize,
    ) -> Self {
        let capped_hint = insn_hint.min(crate::lift::parallel::PARALLEL_WINDOW_TARGET_INSNS);
        Self {
            file,
            table,
            base_consts,
            base_const_len,
            base_sid_to_sym,
            base_lit_cache,
            lit_valid_cache,
            total_method_count,
            record_fidelity: false,
            arenas: LocalArenas::with_capacity(
                if capped_hint > 0 { 4 } else { 0 },
                capped_hint,
                capped_hint,
            ),
            const_events: Vec::new(),
            raw_occurrences: Vec::new(),
            local_consts: HashMap::new(),
            local_lit_cache: HashMap::new(),
            debug_source_code_sid: None,
            local_const_overflow: false,
        }
    }

    fn alloc_local_const(&mut self, ev: StaticConstEvent) -> ConstId {
        let Some((id, _)) = crate::lift::parallel::checked_worker_const_slot(
            self.base_const_len,
            self.const_events.len(),
            self.const_events.len(),
        ) else {
            self.local_const_overflow = true;
            // Never observed in valid output: `local_const_overflow` aborts lifting before returning or propagating worker errors.
            return ConstId::new(0);
        };
        self.const_events.push(ev);
        id
    }
}

impl<'f> StaticMethodBackend<'f> for ParStaticBackend<'_, 'f> {
    type Arenas = LocalArenas;

    #[inline]
    fn file(&self) -> &'f File {
        self.file
    }

    #[inline]
    fn table(&self) -> &StaticTable {
        self.table
    }

    #[inline]
    fn arenas(&self) -> &Self::Arenas {
        &self.arenas
    }

    #[inline]
    fn arenas_mut(&mut self) -> &mut Self::Arenas {
        &mut self.arenas
    }

    #[inline]
    fn table_and_arenas_mut(&mut self) -> (&StaticTable, &mut Self::Arenas) {
        (self.table, &mut self.arenas)
    }

    #[inline]
    fn sym_of_sid(&self, sid: StringId) -> Option<Sym> {
        self.base_sid_to_sym
            .get(sid.index())
            .copied()
            .filter(|&raw| raw != u32::MAX)
            .map(Sym::new)
    }

    fn intern_const(&mut self, c: Const) -> ConstId {
        if let Some(global) = self.base_consts.lookup(&c) {
            return global;
        }
        if let Some(&local) = self.local_consts.get(&c) {
            return local;
        }
        let key = c.clone();
        let id = self.alloc_local_const(StaticConstEvent::Intern(c));
        self.local_consts.insert(key, id);
        id
    }

    fn resolve_lit_array(&mut self, table_idx: u32) -> Result<ConstId, LiftError> {
        if let Some(&cached) = self.base_lit_cache.get(&table_idx) {
            return Ok(cached);
        }
        if let Some(&local) = self.local_lit_cache.get(&table_idx) {
            return Ok(local);
        }
        validate_static_lit_array(
            self.file,
            self.lit_valid_cache,
            self.total_method_count,
            table_idx,
        )?;
        let id = self.alloc_local_const(StaticConstEvent::LitArray(table_idx));
        self.local_lit_cache.insert(table_idx, id);
        Ok(id)
    }

    #[inline]
    fn record_lit_occurrence(
        &mut self,
        func_id: FuncId,
        inst_id: InstId,
        op_kind: LitOpKind,
        orig_idx: erek_abc::LiteralArrayIdx,
    ) {
        if self.record_fidelity {
            self.raw_occurrences.push(RawLitOccurrence {
                func: func_id,
                inst: inst_id,
                op_kind,
                orig_idx,
            });
        }
    }

    fn resolve_source_code(&mut self, sid: StringId) -> Option<Arc<str>> {
        let _ = self.file.strings.resolve(sid)?;
        self.debug_source_code_sid = Some(sid);
        None
    }
}

/// Populate `FunctionData::params` (`H = 0` for `STATIC`, `H = 1` with
/// `params[0] = this` for instance/`<ctor>`) on a bodyless declaration
/// (`EXTERNAL | ABSTRACT | NATIVE`).
pub(super) fn populate_bodyless_params<'f, B: StaticMethodBackend<'f>>(
    backend: &mut B,
    class_id: ClassId,
    method: &Method,
    fd: &mut FunctionData,
) -> Result<(), LiftError> {
    let implicit_h = usize::from(!fd.modifiers.contains(Modifiers::STATIC));
    let total_params = implicit_h
        .checked_add(method.arg_types.len())
        .ok_or(LiftError::ParamCountOverflow(u32::MAX))?;
    let _total_u16 = u16::try_from(total_params).map_err(|_| {
        LiftError::ParamCountOverflow(u32::try_from(total_params).unwrap_or(u32::MAX))
    })?;

    let arg_tys: Vec<Ty> = method
        .arg_types
        .iter()
        .map(|t| backend.table().ty_of(t))
        .collect();
    fd.params.reserve_exact(total_params);
    if implicit_h == 1 {
        let values = backend.arenas_mut().values_mut();
        let this_val = ValueId::new(values.len() as u32);
        values.push(Value {
            def: ValueDef::Param(0),
            ty: Ty::Static(StaticTy::Reference(class_id)),
        });
        fd.params.push(this_val);
    }
    for (i, ty) in arg_tys.into_iter().enumerate() {
        let idx = (implicit_h + i) as u16;
        let values = backend.arenas_mut().values_mut();
        let val = ValueId::new(values.len() as u32);
        values.push(Value {
            def: ValueDef::Param(idx),
            ty,
        });
        fd.params.push(val);
    }
    fd.annotations.shrink_to_fit();
    Ok(())
}

/// Per-method static SSA lifting context.
struct StaticFnLift<'a, 'f, B: StaticMethodBackend<'f>> {
    backend: &'a mut B,
    func_id: FuncId,
    method: &'f Method,
    entities: &'a StaticMethodEntities,
    enclosing_ret_ty: Option<Ty>,
    bytecode_len: usize,
    frame_limit: u16,
    block_map: Vec<BlockId>,
    raw_cfg: RawCfg,
    ssa: SsaBuilder,
    null_const: ConstId,
    void_acc_sentinel: Option<ValueId>,
    line_table: Vec<(u32, u32)>,
    col_table: Vec<(u32, u32)>,
    inst_pc: HashMap<InstId, u32>,
}

impl<'a, 'f, B: StaticMethodBackend<'f>> StaticFnLift<'a, 'f, B> {
    #[expect(
        clippy::too_many_arguments,
        reason = "method lifting context binds pre-validated CFG, entity table, and SSA arenas"
    )]
    fn new(
        backend: &'a mut B,
        func_id: FuncId,
        method: &'f Method,
        entities: &'a StaticMethodEntities,
        enclosing_ret_ty: Option<Ty>,
        bytecode_len: usize,
        frame_limit: u16,
        block_base: usize,
        num_fn_blocks: usize,
        block_map: Vec<BlockId>,
        raw_cfg: RawCfg,
    ) -> Self {
        let mut line_table: Vec<(u32, u32)> = method
            .debug
            .as_ref()
            .map(|d| d.line_table.iter().map(|e| (e.index, e.line)).collect())
            .unwrap_or_default();
        line_table.sort_by_key(|&(idx, _)| idx);

        let mut col_table: Vec<(u32, u32)> = method
            .debug
            .as_ref()
            .map(|d| d.column_table.iter().map(|e| (e.index, e.column)).collect())
            .unwrap_or_default();
        col_table.sort_by_key(|&(idx, _)| idx);

        let null_const = backend.intern_const(Const::Null);

        Self {
            backend,
            func_id,
            method,
            entities,
            enclosing_ret_ty,
            bytecode_len,
            frame_limit,
            block_map,
            raw_cfg,
            ssa: SsaBuilder::with_blocks(null_const, null_const, block_base, num_fn_blocks),
            null_const,
            void_acc_sentinel: None,
            line_table,
            col_table,
            inst_pc: HashMap::new(),
        }
    }

    fn new_value(&mut self, def: ValueDef, ty: Ty) -> ValueId {
        let values = self.backend.arenas_mut().values_mut();
        let val = ValueId::new(values.len() as u32);
        values.push(Value { def, ty });
        val
    }

    fn table_lookup(table: &[(u32, u32)], pc: u32) -> Option<u32> {
        match table.partition_point(|&(idx, _)| idx <= pc) {
            0 => None,
            n => Some(table[n - 1].1),
        }
    }

    fn line_of(&self, pc: u32) -> Option<u32> {
        Self::table_lookup(&self.line_table, pc)
    }

    fn column_of(&self, pc: u32) -> Option<u32> {
        Self::table_lookup(&self.col_table, pc)
    }

    fn loc_of(&self, pc: u32) -> Option<Loc> {
        self.line_of(pc).map(|line| Loc {
            line,
            column: self.column_of(pc),
        })
    }

    fn emit_typed(
        &mut self,
        block: BlockId,
        op: Op,
        ty: Ty,
        pc: Option<u32>,
    ) -> (InstId, Option<ValueId>) {
        let loc = pc.and_then(|p| self.loc_of(p));
        let has_result = op.has_result();
        let inst_id = InstId::new(self.backend.arenas().insts().len() as u32);
        let result = if has_result {
            Some(self.new_value(ValueDef::Inst(inst_id), ty))
        } else {
            None
        };
        self.backend.arenas_mut().insts_mut().push(Inst {
            op,
            result,
            block,
            loc,
        });
        self.backend.arenas_mut().blocks_mut()[block.index()]
            .insts
            .push(inst_id);
        if let Some(p) = pc {
            self.inst_pc.insert(inst_id, p);
        }
        (inst_id, result)
    }

    fn emit_val(&mut self, block: BlockId, op: Op, ty: Ty, pc: Option<u32>) -> ValueId {
        let (_, result) = self.emit_typed(block, op, ty, pc);
        result.expect("emit_val called on an op with no result")
    }

    fn emit_void(&mut self, block: BlockId, op: Op, pc: Option<u32>) {
        let (_, result) = self.emit_typed(block, op, Ty::Static(StaticTy::Void), pc);
        debug_assert!(result.is_none());
    }

    fn emit_const(&mut self, block: BlockId, c: Const, ty: Ty, pc: Option<u32>) -> ValueId {
        let cid = self.backend.intern_const(c);
        self.emit_val(block, Op::LoadConst(cid), ty, pc)
    }

    fn read_reg(&mut self, r: Reg, block: BlockId) -> Result<ValueId, LiftError> {
        if r.0 >= self.frame_limit {
            return Err(LiftError::InvalidRegister {
                reg: r.0,
                frame_limit: self.frame_limit,
            });
        }
        Ok(self
            .ssa
            .read_variable(RegOrAcc::Reg(r.0), block, self.backend.arenas_mut()))
    }

    fn write_reg(&mut self, r: Reg, block: BlockId, val: ValueId) -> Result<(), LiftError> {
        if r.0 >= self.frame_limit {
            return Err(LiftError::InvalidRegister {
                reg: r.0,
                frame_limit: self.frame_limit,
            });
        }
        self.ssa.write_variable(RegOrAcc::Reg(r.0), block, val);
        Ok(())
    }

    fn read_acc(&mut self, block: BlockId) -> ValueId {
        self.ssa
            .read_variable(RegOrAcc::Acc, block, self.backend.arenas_mut())
    }

    fn write_acc(&mut self, block: BlockId, val: ValueId) {
        self.ssa.write_variable(RegOrAcc::Acc, block, val);
    }

    /// Clobber `acc` after a `void`-returning call (`isa.yaml:2600, 2736`:
    /// caller `acc` is undefined after `return.void`). Uses a shared
    /// `ValueDef::Const(Const::Null)` recorded in `ssa.frame_init_consts` so no
    /// dead `LoadConst` instruction is emitted unless read.
    fn clobber_acc_void(&mut self, block: BlockId) {
        let sentinel = match self.void_acc_sentinel {
            Some(v) => v,
            None => {
                let v =
                    self.new_value(ValueDef::Const(self.null_const), Ty::DynPrim(DynPrim::Null));
                self.ssa.frame_init_consts.push(v);
                self.void_acc_sentinel = Some(v);
                v
            }
        };
        self.write_acc(block, sentinel);
    }

    fn read_reg_window(
        &mut self,
        start: u16,
        count: usize,
        block: BlockId,
    ) -> Result<Vec<ValueId>, LiftError> {
        if count == 0 {
            if start > self.frame_limit {
                return Err(LiftError::InvalidRegister {
                    reg: start,
                    frame_limit: self.frame_limit,
                });
            }
            return Ok(Vec::new());
        }
        let count_u16 = u16::try_from(count).map_err(|_| LiftError::RegisterRangeOverflow {
            start,
            count: i64::try_from(count).unwrap_or(i64::MAX),
        })?;
        let end_excl = start
            .checked_add(count_u16)
            .ok_or(LiftError::RegisterRangeOverflow {
                start,
                count: i64::from(count_u16),
            })?;
        if end_excl > self.frame_limit {
            return Err(LiftError::InvalidRegister {
                reg: end_excl - 1,
                frame_limit: self.frame_limit,
            });
        }
        let mut out = Vec::with_capacity(count);
        for off in 0..count_u16 {
            out.push(self.read_reg(Reg(start + off), block)?);
        }
        Ok(out)
    }

    fn read_any_reg_range(
        &mut self,
        start: u16,
        count: i64,
        block: BlockId,
    ) -> Result<Vec<ValueId>, LiftError> {
        if count < 0 {
            return Err(LiftError::RegisterRangeOverflow { start, count });
        }
        let count_usize = usize::try_from(count)
            .map_err(|_| LiftError::RegisterRangeOverflow { start, count })?;
        self.read_reg_window(start, count_usize, block)
    }

    fn block_of_label(&self, pc: usize, l: Label) -> Result<BlockId, LiftError> {
        let target = l.0 as usize;
        let &bi =
            self.raw_cfg
                .leader_to_block
                .get(&target)
                .ok_or(LiftError::JumpTargetOutOfBounds {
                    pc,
                    target,
                    len: self.bytecode_len,
                })?;
        self.block_map
            .get(bi)
            .copied()
            .ok_or(LiftError::JumpTargetOutOfBounds {
                pc,
                target,
                len: self.bytecode_len,
            })
    }

    fn fallthrough_block(&self, bi: usize, pc: usize) -> Result<BlockId, LiftError> {
        let next_bi = bi + 1;
        self.block_map
            .get(next_bi)
            .copied()
            .ok_or(LiftError::FallthroughOutOfBounds {
                pc,
                len: self.bytecode_len,
            })
    }

    fn resolve_str(&self, id: EntityId) -> Result<Sym, LiftError> {
        let Some(StaticEntityRef::String { id: sid, .. }) =
            self.entities.get(&(StaticEntityKind::StringId, id.0))
        else {
            return Err(LiftError::UnresolvedEntity(id.0));
        };
        self.backend
            .sym_of_sid(*sid)
            .ok_or(LiftError::UnresolvedEntity(id.0))
    }

    fn resolve_lit(
        &mut self,
        id: EntityId,
    ) -> Result<(ConstId, erek_abc::LiteralArrayIdx), LiftError> {
        let Some(&StaticEntityRef::LiteralArray(la_idx)) =
            self.entities.get(&(StaticEntityKind::LiteralarrayId, id.0))
        else {
            return Err(LiftError::UnresolvedEntity(id.0));
        };
        let cid = self.backend.resolve_lit_array(la_idx.0)?;
        Ok((cid, la_idx))
    }

    fn resolve_type_class(&self, id: EntityId) -> Result<ClassId, LiftError> {
        let Some(StaticEntityRef::Type { ty, descriptor, .. }) =
            self.entities.get(&(StaticEntityKind::TypeId, id.0))
        else {
            return Err(LiftError::UnresolvedEntity(id.0));
        };
        self.backend
            .table()
            .resolve_type_entity(ty, *descriptor)
            .ok_or(LiftError::UnresolvedEntity(id.0))
    }

    fn resolve_field(&self, id: EntityId) -> Result<StaticFieldInfo, LiftError> {
        let Some(eref) = self.entities.get(&(StaticEntityKind::FieldId, id.0)) else {
            return Err(LiftError::UnresolvedEntity(id.0));
        };
        match *eref {
            StaticEntityRef::Field(fidx) => self
                .backend
                .table()
                .field_infos
                .get(fidx.index())
                .cloned()
                .ok_or(LiftError::UnresolvedEntity(id.0)),
            StaticEntityRef::ExternalField {
                class,
                name,
                field_type,
                is_static,
                source_offset,
            } => self
                .backend
                .table()
                .forensic_fields
                .get(&(class, name, field_type, is_static, source_offset))
                .cloned()
                .ok_or(LiftError::UnresolvedEntity(id.0)),
            _ => Err(LiftError::UnresolvedEntity(id.0)),
        }
    }

    fn resolve_method(&self, id: EntityId) -> Result<(FuncId, StaticMethodInfo), LiftError> {
        let Some(eref) = self.entities.get(&(StaticEntityKind::MethodId, id.0)) else {
            return Err(LiftError::UnresolvedEntity(id.0));
        };
        match *eref {
            StaticEntityRef::Method(midx) => {
                let info = self
                    .backend
                    .table()
                    .method_infos
                    .get(midx.index())
                    .cloned()
                    .ok_or(LiftError::UnresolvedEntity(id.0))?;
                Ok((FuncId::new(midx.0), info))
            }
            StaticEntityRef::ExternalMethod {
                class,
                name,
                source_offset,
            } => {
                let &fid = self
                    .backend
                    .table()
                    .forensic_methods
                    .get(&(class, name, source_offset))
                    .ok_or(LiftError::UnresolvedEntity(id.0))?;
                let info = self
                    .backend
                    .table()
                    .method_infos
                    .get(fid.index())
                    .cloned()
                    .ok_or(LiftError::UnresolvedEntity(id.0))?;
                Ok((fid, info))
            }
            _ => Err(LiftError::UnresolvedEntity(id.0)),
        }
    }

    fn value_ty(&self, val: ValueId) -> Ty {
        self.backend
            .arenas()
            .values()
            .get(val.index())
            .map_or(Ty::Any, |v| v.ty.clone())
    }

    fn string_ty(&self) -> Ty {
        self.backend
            .table()
            .string_class_id
            .map_or(Ty::Any, |cid| Ty::Static(StaticTy::Reference(cid)))
    }

    fn class_obj_ty(&self) -> Ty {
        self.backend
            .table()
            .class_class_id
            .map_or(Ty::Any, |cid| Ty::Static(StaticTy::Reference(cid)))
    }

    fn promise_ty(&self) -> Ty {
        if let Some(Ty::Static(StaticTy::Reference(cid))) = &self.enclosing_ret_ty {
            return Ty::Static(StaticTy::Reference(*cid));
        }
        self.backend
            .table()
            .promise_class_id
            .map_or(Ty::Any, |cid| Ty::Static(StaticTy::Reference(cid)))
    }

    /// Infer refined [`StaticElemTy`] and loaded result [`Ty`] from `arr`'s
    /// array class descriptor when available, falling back to the opcode's
    /// width-based default.
    fn array_elem_info(
        &self,
        arr: ValueId,
        default_elem: StaticElemTy,
        allow_unsigned_refine: bool,
    ) -> (StaticElemTy, Ty) {
        if let Ty::Static(StaticTy::Reference(arr_cid)) = self.value_ty(arr) {
            let table = self.backend.table();
            let desc_prim = table
                .array_prim_elem_ty
                .get(arr_cid.index())
                .copied()
                .flatten();
            let elem_cls = table
                .array_elem_class
                .get(arr_cid.index())
                .copied()
                .flatten();
            if default_elem == StaticElemTy::Ref {
                let res_ty = elem_cls.map_or(Ty::Any, |cid| Ty::Static(StaticTy::Reference(cid)));
                return (StaticElemTy::Ref, res_ty);
            }
            if allow_unsigned_refine && let Some(refined) = desc_prim {
                let matches_width = matches!(
                    (default_elem, refined),
                    (
                        StaticElemTy::I8 | StaticElemTy::U8,
                        StaticElemTy::U1 | StaticElemTy::I8 | StaticElemTy::U8
                    ) | (
                        StaticElemTy::I16 | StaticElemTy::U16,
                        StaticElemTy::I16 | StaticElemTy::U16
                    ) | (StaticElemTy::I32, StaticElemTy::I32 | StaticElemTy::U32)
                        | (StaticElemTy::I64, StaticElemTy::I64 | StaticElemTy::U64)
                );
                if matches_width {
                    // Notice `ldarru.8` on `[Z` refines to `U1`, whereas `ldarr.8`
                    // on `[B` stays `I8` (`ldarru.8` passes `default_elem = U8`,
                    // `starr.8` passes `default_elem = I8` with `allow_unsigned_refine = true`).
                    let chosen = if default_elem == StaticElemTy::U8 && refined == StaticElemTy::I8
                    {
                        StaticElemTy::U8
                    } else if default_elem == StaticElemTy::U16 && refined == StaticElemTy::I16 {
                        StaticElemTy::U16
                    } else {
                        refined
                    };
                    return (chosen, elem_result_ty(chosen));
                }
            }
        }
        (default_elem, elem_result_ty(default_elem))
    }
}

const fn elem_result_ty(elem: StaticElemTy) -> Ty {
    match elem {
        StaticElemTy::U1 => Ty::Static(StaticTy::U1),
        StaticElemTy::I8 => Ty::Static(StaticTy::I8),
        StaticElemTy::U8 => Ty::Static(StaticTy::U8),
        StaticElemTy::I16 => Ty::Static(StaticTy::I16),
        StaticElemTy::U16 => Ty::Static(StaticTy::U16),
        StaticElemTy::I32 => Ty::Static(StaticTy::I32),
        StaticElemTy::U32 => Ty::Static(StaticTy::U32),
        StaticElemTy::I64 => Ty::Static(StaticTy::I64),
        StaticElemTy::U64 => Ty::Static(StaticTy::U64),
        StaticElemTy::F32 => Ty::Static(StaticTy::F32),
        StaticElemTy::F64 => Ty::Static(StaticTy::F64),
        StaticElemTy::Ref => Ty::Any,
    }
}

/// Auxiliary diagnostic and bytecode-span metadata produced while lifting one
/// static method body (`#148`).
#[derive(Default)]
pub(crate) struct LiftedStaticBody {
    pub(super) extra_diagnostic: Option<LiftDiagnostic>,
    pub(super) inst_spans: Vec<(InstId, erek_ir::BytecodeSpan)>,
}

/// Lift a single static method body into `fd` (whose header fields `class_id`,
/// `name`, `kind`, `modifiers`, `dialect`, `frame_abi`, `role`, `sig`, and
/// `annotations` were populated in Pass 1).
#[expect(
    clippy::too_many_arguments,
    reason = "method body lifting threads pre-built header, forensic toggle, and span-capture flag directly"
)]
pub(super) fn lift_static_method_body<'f, B: StaticMethodBackend<'f>>(
    backend: &mut B,
    class_id: ClassId,
    func_id: FuncId,
    method: &'f Method,
    body: &'f MethodBody,
    fd: &mut FunctionData,
    forensic: bool,
    capture_bytecode_spans: bool,
) -> Result<LiftedStaticBody, LiftError> {
    let MethodCode::Static(static_code) = &body.code else {
        return Err(LiftError::ExpectedStaticMethodCode);
    };
    let mut span_wire_offsets: Option<(Vec<u32>, u32)> = None;
    let bytecodes_cow: std::borrow::Cow<'_, [StaticBytecode]> =
        match (capture_bytecode_spans, &static_code.storage) {
            (true, erek_abc::model::StaticCodeStorage::Span(span)) => {
                let pairs = span.decode_with_offsets();
                let mut bcs = Vec::with_capacity(pairs.len());
                let mut offs = Vec::with_capacity(pairs.len());
                for (bc, off) in pairs {
                    bcs.push(bc);
                    offs.push(off);
                }
                let byte_len = u32::try_from(span.bytes().len()).unwrap_or(u32::MAX);
                span_wire_offsets = Some((offs, byte_len));
                std::borrow::Cow::Owned(bcs)
            }
            _ => body.static_bytecodes(),
        };
    let bytecodes: &[StaticBytecode] = &bytecodes_cow;
    if bytecodes.is_empty() {
        if forensic {
            fd.set_external(true);
            fd.role = erek_ir::FuncRole::Normal;
            populate_bodyless_params(backend, class_id, method, fd)?;
            return Ok(LiftedStaticBody {
                extra_diagnostic: Some(LiftDiagnostic {
                    func: func_id,
                    method_offset: method.offset,
                    kind: LiftDiagnosticKind::EmptyBodyStubbed,
                }),
                inst_spans: Vec::new(),
            });
        }
        return Err(LiftError::EmptyBytecode);
    }

    let implicit_h = usize::from(!fd.modifiers.contains(Modifiers::STATIC));
    let expected_args_usize = implicit_h
        .checked_add(method.arg_types.len())
        .ok_or(LiftError::ParamCountOverflow(u32::MAX))?;
    let expected_args_u32 =
        u32::try_from(expected_args_usize).map_err(|_| LiftError::ParamCountOverflow(u32::MAX))?;

    let param_count =
        u16::try_from(body.num_args).map_err(|_| LiftError::ParamCountOverflow(body.num_args))?;
    if body.num_args != expected_args_u32 {
        return Err(LiftError::StaticArgCountMismatch {
            expected: expected_args_u32,
            actual: body.num_args,
        });
    }
    let arg_base = u16::try_from(body.num_vregs).map_err(|_| LiftError::FrameTooLarge {
        num_vregs: body.num_vregs,
        num_args: body.num_args,
    })?;
    let frame_limit = arg_base
        .checked_add(param_count)
        .ok_or(LiftError::FrameTooLarge {
            num_vregs: body.num_vregs,
            num_args: body.num_args,
        })?;

    let (try_blocks_cow, dropped_handlers) = if forensic {
        crate::lift::filter_forensic_try_blocks(&body.try_blocks, bytecodes.len())
    } else {
        (std::borrow::Cow::Borrowed(body.try_blocks.as_slice()), 0)
    };
    let try_blocks: &[erek_abc::TryBlock] = &try_blocks_cow;
    let extra_diagnostic = (dropped_handlers > 0).then_some(LiftDiagnostic {
        func: func_id,
        method_offset: method.offset,
        kind: LiftDiagnosticKind::InvalidExceptionHandlersFiltered {
            dropped_count: dropped_handlers,
        },
    });

    let raw_cfg = build_static_cfg(
        bytecodes,
        &static_code.entities,
        backend.table(),
        frame_limit,
        try_blocks,
    )?;

    let needs_pre_entry = raw_cfg
        .blocks
        .iter()
        .any(|rb| rb.succs.contains(&0) || rb.catch_succs.contains(&0))
        || try_blocks
            .iter()
            .flat_map(|tb| &tb.catches)
            .any(|c| c.handler == 0);

    let mut block_map: Vec<BlockId> = Vec::with_capacity(raw_cfg.blocks.len());
    let (entry_block, block_base) = {
        let blocks = backend.arenas_mut().blocks_mut();
        let entry = BlockId::new(blocks.len() as u32);
        let base = entry.index();
        blocks.push(Block::default());
        fd.blocks.push(entry);
        if needs_pre_entry {
            for _ in 0..raw_cfg.blocks.len() {
                let bb = BlockId::new(blocks.len() as u32);
                blocks.push(Block::default());
                fd.blocks.push(bb);
                block_map.push(bb);
            }
        } else {
            block_map.push(entry);
            for _ in 1..raw_cfg.blocks.len() {
                let bb = BlockId::new(blocks.len() as u32);
                blocks.push(Block::default());
                fd.blocks.push(bb);
                block_map.push(bb);
            }
        }
        (entry, base)
    };
    let num_fn_blocks = fd.blocks.len();

    {
        let blocks = backend.arenas_mut().blocks_mut();
        if needs_pre_entry {
            let header0 = block_map[0];
            blocks[header0.index()].preds.push(Edge {
                from: entry_block,
                kind: EdgeKind::Normal,
            });
        }
        for (bi, raw_block) in raw_cfg.blocks.iter().enumerate() {
            let ir_block = block_map[bi];
            for &succ_bi in &raw_block.succs {
                let succ_bb = block_map[succ_bi];
                let edge = Edge {
                    from: ir_block,
                    kind: EdgeKind::Normal,
                };
                if !blocks[succ_bb.index()].preds.contains(&edge) {
                    blocks[succ_bb.index()].preds.push(edge);
                }
            }
            if !raw_block.catch_succs.is_empty() {
                let raw_may_throw = bytecodes[raw_block.start..raw_block.end]
                    .iter()
                    .any(static_may_throw_ir);
                if raw_may_throw {
                    for &catch_bi in &raw_block.catch_succs {
                        let catch_bb = block_map[catch_bi];
                        let edge = Edge {
                            from: ir_block,
                            kind: EdgeKind::Exceptional,
                        };
                        if !blocks[catch_bb.index()].preds.contains(&edge) {
                            blocks[catch_bb.index()].preds.push(edge);
                        }
                    }
                }
            }
        }
    }

    fd.try_regions = build_static_try_regions(backend.table(), try_blocks, &raw_cfg, &block_map)?;

    let enclosing_ret_ty = fd.sig.as_ref().and_then(|s| s.return_ty.clone());
    let mut fx = StaticFnLift::new(
        backend,
        func_id,
        method,
        &static_code.entities,
        enclosing_ret_ty,
        bytecodes.len(),
        frame_limit,
        block_base,
        num_fn_blocks,
        block_map,
        raw_cfg,
    );

    // Seed catch handlers with typed `ValueDef::ExceptionParam(handler)` in `acc`.
    {
        let mut handlers: Vec<BlockId> = fd
            .try_regions
            .iter()
            .flat_map(|region| region.catches.iter().map(|c| c.handler))
            .collect();
        handlers.sort_unstable();
        handlers.dedup();
        let has_zero_pred_handler = handlers
            .iter()
            .any(|&h| h != entry_block && fx.backend.arenas().blocks()[h.index()].preds.is_empty());
        let idom_aug = has_zero_pred_handler
            .then(|| compute_lexical_augmented_idom(fd, fx.backend.arenas().blocks(), block_base));

        for handler in handlers {
            let exc_ty = infer_handler_exception_ty(fx.backend.table(), &fd.try_regions, handler);
            let val = fx.new_value(ValueDef::ExceptionParam(handler), exc_ty);
            for region in &mut fd.try_regions {
                for catch in &mut region.catches {
                    if catch.handler == handler {
                        catch.exception = val;
                    }
                }
            }
            let (has_normal_pred, has_exc_pred, preds_empty) = {
                let preds = &fx.backend.arenas().blocks()[handler.index()].preds;
                let norm = preds.iter().any(|e| e.kind == EdgeKind::Normal);
                let exc = preds.iter().any(|e| e.kind == EdgeKind::Exceptional);
                (norm, exc, preds.is_empty())
            };
            if !has_normal_pred {
                fx.ssa.write_variable(RegOrAcc::Acc, handler, val);
            } else if has_exc_pred {
                fx.ssa.set_mixed_handler_exc_acc(handler, val);
            }
            if preds_empty
                && handler != entry_block
                && let Some(dom) = &idom_aug
                && let Some(h_rel) = handler.index().checked_sub(block_base)
                && let Some(dom_rel) = dom.idom(h_rel)
                && let Some(&dom_bb) = fd.blocks.get(dom_rel as usize)
            {
                fx.ssa.set_lexical_dom_pred(handler, dom_bb);
            }
        }
    }

    // Entry parameter seeding (`H = 0` for `STATIC`, `H = 1` `params[0] = this`
    // for instance methods and `<ctor>`) into `v[num_vregs .. num_vregs + num_args]`.
    fd.params.reserve_exact(param_count as usize);
    for i in 0..param_count {
        let ty = if implicit_h == 1 {
            if i == 0 {
                Ty::Static(StaticTy::Reference(class_id))
            } else {
                method
                    .arg_types
                    .get((i - 1) as usize)
                    .map_or(Ty::Any, |t| fx.backend.table().ty_of(t))
            }
        } else {
            method
                .arg_types
                .get(i as usize)
                .map_or(Ty::Any, |t| fx.backend.table().ty_of(t))
        };
        let val = fx.new_value(ValueDef::Param(i), ty);
        fx.ssa
            .write_variable(RegOrAcc::Reg(arg_base + i), entry_block, val);
        fd.params.push(val);
    }

    fx.ssa.seal_block(entry_block, fx.backend.arenas_mut());
    if needs_pre_entry {
        let header0 = fx.block_map[0];
        fx.emit_void(entry_block, Op::Branch { dest: header0 }, None);
        fx.ssa
            .seal_lexical_dom_children(entry_block, fx.backend.arenas_mut());
    }

    for bi in 0..fx.raw_cfg.blocks.len() {
        let ir_block = fx.block_map[bi];
        let (start, end) = {
            let raw = &fx.raw_cfg.blocks[bi];
            (raw.start, raw.end)
        };
        for (off, bc) in bytecodes[start..end].iter().enumerate() {
            translate_static_bytecode(&mut fx, bc, start + off, bi, ir_block)?;
        }

        let terminated = fx.backend.arenas().blocks()[ir_block.index()]
            .insts
            .last()
            .and_then(|&iid| fx.backend.arenas().insts().get(iid.index()))
            .is_some_and(|inst| inst.op.is_terminator());
        if !terminated {
            let single_dest = match fx.raw_cfg.blocks[bi].succs.as_slice() {
                [succ_bi] => Some(fx.block_map[*succ_bi]),
                _ => None,
            };
            match single_dest {
                Some(dest) => fx.emit_void(ir_block, Op::Branch { dest }, None),
                None => fx.emit_void(ir_block, Op::Unreachable, None),
            }
        }

        fx.ssa.seal_ready_successors(
            ir_block,
            &fx.raw_cfg.blocks[bi],
            &fx.block_map,
            fx.backend.arenas_mut(),
        );
    }

    fx.ssa
        .seal_remaining_blocks(&fx.block_map, fx.backend.arenas_mut());

    prune_non_throwing_exceptional_edges(fd, fx.backend.arenas_mut(), &mut fx.ssa, block_base);

    fd.frame_init_consts = fx.ssa.frame_init_consts.clone();
    for &init_vid in &fd.frame_init_consts {
        if let Some(v) = fx
            .backend
            .arenas_mut()
            .values_mut()
            .get_mut(init_vid.index())
        {
            v.ty = Ty::DynPrim(DynPrim::Null);
        }
    }

    sweep_dead_blocks(fd, fx.backend.arenas_mut(), block_base);

    fx.ssa.finalize_function_data(fx.backend.arenas_mut(), fd);

    {
        let (table, arenas) = fx.backend.table_and_arenas_mut();
        propagate_static_phi_types(fd, table, arenas);
    }

    finish_static_debug(&mut fx, fd);

    let mut inst_spans = Vec::new();
    if capture_bytecode_spans {
        let wire_offsets = match &span_wire_offsets {
            Some((offs, byte_len)) => Some((offs.as_slice(), *byte_len)),
            None => body
                .wire_offsets()
                .map(|w| (w.inst_offsets, w.code_byte_len)),
        };
        if let Some((offs, code_byte_len)) = wire_offsets {
            let blocks_arena = fx.backend.arenas().blocks();
            for &bb in &fd.blocks {
                for &iid in &blocks_arena[bb.index()].insts {
                    if let Some(&pc_idx) = fx.inst_pc.get(&iid)
                        && let Some(&start_pc) = offs.get(pc_idx as usize)
                    {
                        let end_pc = offs
                            .get((pc_idx as usize).saturating_add(1))
                            .copied()
                            .unwrap_or(code_byte_len);
                        inst_spans
                            .push((iid, erek_ir::BytecodeSpan::new(func_id, start_pc, end_pc)));
                    }
                }
            }
        }
    }

    shrink_function_data(fd, fx.backend.arenas_mut());

    Ok(LiftedStaticBody {
        extra_diagnostic,
        inst_spans,
    })
}

fn build_static_try_regions(
    table: &StaticTable,
    try_blocks: &[erek_abc::TryBlock],
    raw_cfg: &RawCfg,
    block_map: &[BlockId],
) -> Result<Vec<TryRegion>, LiftError> {
    let mut regions = Vec::with_capacity(try_blocks.len());
    for try_block in try_blocks {
        let try_start = try_block.start as usize;
        let try_end = try_start.saturating_add(try_block.len as usize);
        let first_bi = raw_cfg.blocks.partition_point(|b| b.end <= try_start);
        let end_bi = raw_cfg.blocks.partition_point(|b| b.start < try_end);
        let protected = if first_bi < end_bi {
            block_map
                .get(first_bi..end_bi)
                .map(<[BlockId]>::to_vec)
                .unwrap_or_else(|| {
                    (first_bi..end_bi)
                        .filter_map(|bi| block_map.get(bi).copied())
                        .collect()
                })
        } else {
            Vec::new()
        };

        let mut catches = Vec::with_capacity(try_block.catches.len());
        for c in &try_block.catches {
            let Some(&handler_bi) = raw_cfg.leader_to_block.get(&(c.handler as usize)) else {
                continue;
            };
            let Some(&handler) = block_map.get(handler_bi) else {
                continue;
            };
            let type_class = match c.type_class {
                Some(sid) => Some(
                    table
                        .sid_to_class
                        .get(&sid)
                        .copied()
                        .ok_or(LiftError::UnresolvedEntity(sid.index() as u32))?,
                ),
                None => None,
            };
            catches.push(Catch {
                handler,
                exception: ValueId::new(u32::MAX),
                type_class,
            });
        }
        regions.push(TryRegion { protected, catches });
    }
    Ok(regions)
}

fn infer_handler_exception_ty(table: &StaticTable, regions: &[TryRegion], handler: BlockId) -> Ty {
    let mut joined: Option<ClassId> = None;
    let mut saw_any = false;
    for region in regions {
        for catch in &region.catches {
            if catch.handler != handler {
                continue;
            }
            saw_any = true;
            let Some(tc) = catch.type_class else {
                return Ty::Any;
            };
            joined = match joined {
                None => Some(tc),
                Some(prev) => match table.lca_class(prev, tc) {
                    Some(lca) => Some(lca),
                    None => return Ty::Any,
                },
            };
        }
    }
    match (saw_any, joined) {
        (true, Some(cid)) => Ty::Static(StaticTy::Reference(cid)),
        _ => Ty::Any,
    }
}

/// Propagate precise [`Ty::Static`] types onto surviving [`Op::Phi`] results
/// iteratively (bounded fixpoint, zero recursion) so loop induction variables
/// and reference/nullable joins retain static type fidelity for `#67`/`#68`.
fn propagate_static_phi_types<A: IrArenas>(fd: &FunctionData, table: &StaticTable, arenas: &mut A) {
    let mut phi_insts: Vec<(InstId, ValueId)> = Vec::new();
    for &bb in &fd.blocks {
        for &iid in &arenas.blocks()[bb.index()].insts {
            let inst = &arenas.insts()[iid.index()];
            if inst.op.is_phi() {
                if let Some(res) = inst.result {
                    phi_insts.push((iid, res));
                }
            } else {
                break;
            }
        }
    }
    if phi_insts.is_empty() {
        return;
    }

    let phi_set: HashSet<ValueId> = phi_insts.iter().map(|&(_, v)| v).collect();
    let max_iters = phi_insts.len().min(8) + 1;
    for _ in 0..max_iters {
        let mut changed = false;
        for &(iid, phi_val) in &phi_insts {
            let Op::Phi { entries } = &arenas.insts()[iid.index()].op else {
                continue;
            };
            let mut acc_ty: Option<StaticTy> = None;
            let mut saw_null = false;
            let mut deferred_untyped_phi = false;
            let mut incompatible = false;

            for &PhiInput { value: op_val, .. } in entries {
                if op_val == phi_val {
                    continue;
                }
                match &arenas.values()[op_val.index()].ty {
                    Ty::DynPrim(DynPrim::Null) => {
                        saw_null = true;
                    }
                    Ty::Static(st) => {
                        let st = *st;
                        acc_ty = match acc_ty {
                            None => Some(st),
                            Some(prev) if prev == st => Some(prev),
                            Some(StaticTy::Reference(c1)) => match st {
                                StaticTy::Reference(c2) => match table.lca_class(c1, c2) {
                                    Some(lca) => Some(StaticTy::Reference(lca)),
                                    None => {
                                        incompatible = true;
                                        break;
                                    }
                                },
                                _ => {
                                    incompatible = true;
                                    break;
                                }
                            },
                            Some(_) => {
                                incompatible = true;
                                break;
                            }
                        };
                    }
                    Ty::Any if phi_set.contains(&op_val) => {
                        deferred_untyped_phi = true;
                    }
                    _ => {
                        incompatible = true;
                        break;
                    }
                }
            }

            let next_ty = if incompatible {
                Ty::Any
            } else if deferred_untyped_phi {
                continue;
            } else {
                match (acc_ty, saw_null) {
                    (Some(StaticTy::Reference(cid)), _) => Ty::Static(StaticTy::Reference(cid)),
                    (Some(st), false) => Ty::Static(st),
                    (None, true) => Ty::DynPrim(DynPrim::Null),
                    _ => Ty::Any,
                }
            };

            if arenas.values()[phi_val.index()].ty != next_ty {
                arenas.values_mut()[phi_val.index()].ty = next_ty;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

fn finish_static_debug<'f, B: StaticMethodBackend<'f>>(
    fx: &mut StaticFnLift<'_, 'f, B>,
    fd: &mut FunctionData,
) {
    let Some(debug) = fx.method.debug.as_ref() else {
        return;
    };
    let empty_source = match debug.source_file {
        None => true,
        Some(sid) => fx
            .backend
            .file()
            .strings
            .resolve(sid)
            .is_some_and(str::is_empty),
    };
    if empty_source
        && debug.source_code.is_none()
        && debug.line_table.is_empty()
        && debug.column_table.is_empty()
        && debug.local_vars.is_empty()
        && debug.params.is_empty()
    {
        return;
    }

    let source_file = debug.source_file.and_then(|s| fx.backend.sym_of_sid(s));
    let source_code = debug
        .source_code
        .and_then(|sid| fx.backend.resolve_source_code(sid));

    let mut line_table = Vec::new();
    let mut column_table = Vec::new();
    let mut inst_pcs: Vec<(InstId, u32)> = Vec::new();
    for &bb in &fd.blocks {
        let insts = &fx.backend.arenas().blocks()[bb.index()].insts;
        for &iid in insts {
            let Some(&pc) = fx.inst_pc.get(&iid) else {
                continue;
            };
            inst_pcs.push((iid, pc));
            if let Some(line) = fx.line_of(pc) {
                line_table.push(LineEntry { inst: iid, line });
            }
            if let Some(column) = fx.column_of(pc) {
                column_table.push(ColumnEntry { inst: iid, column });
            }
        }
    }

    type LocalNameKey = (Sym, Option<Ty>, Option<(InstId, InstId)>);
    let mut local_names: Vec<LocalName> = Vec::with_capacity(debug.local_vars.len());
    let mut seen_locals: HashSet<LocalNameKey> = HashSet::with_capacity(debug.local_vars.len());
    for lv in &debug.local_vars {
        let Some(name) = fx.backend.sym_of_sid(lv.name) else {
            continue;
        };
        let ty = fx
            .backend
            .file()
            .strings
            .resolve(lv.type_signature)
            .filter(|s| !s.is_empty())
            .map(|desc| {
                let parsed = parse_static_local_type_descriptor(desc, lv.type_signature);
                fx.backend.table().ty_of(&parsed)
            });
        let start_pos = inst_pcs.partition_point(|&(_, pc)| pc < lv.start);
        let end_pos = inst_pcs.partition_point(|&(_, pc)| pc <= lv.end);
        let scope = if start_pos < end_pos {
            let start = inst_pcs[start_pos].0;
            let end = inst_pcs[end_pos - 1].0;
            (start.index() <= end.index()).then_some(LocalScope { start, end })
        } else {
            None
        };
        if seen_locals.insert((name, ty.clone(), scope.map(|s| (s.start, s.end)))) {
            local_names.push(LocalName { name, ty, scope });
        }
    }

    let param_names: Vec<Sym> = debug
        .params
        .iter()
        .filter_map(|p| fx.backend.sym_of_sid(p.name))
        .collect();

    fd.debug = Some(DebugData {
        source_file,
        source_code,
        line_table,
        column_table,
        local_names,
        param_names,
        scope_names: None,
    });
}

/// Helper specifications for call operand slicing (`id_shift` & `.range`).
enum CallArgSpec<'a> {
    Slots(&'a [Reg]),
    AccSplice { regs: &'a [Reg], acc_pos: i64 },
    Range { start: Reg },
}

fn collect_static_call_args<'f, B: StaticMethodBackend<'f>>(
    fx: &mut StaticFnLift<'_, 'f, B>,
    info: &StaticMethodInfo,
    is_initobj: bool,
    is_virt: bool,
    spec: CallArgSpec<'_>,
    block: BlockId,
) -> Result<Vec<ValueId>, LiftError> {
    if (is_initobj || is_virt) && info.is_static {
        return Err(LiftError::InvalidStaticCallTarget {
            detail: if is_initobj {
                "initobj target method cannot be static"
            } else {
                "virtual/instance call target method cannot be static"
            },
        });
    }

    let has_receiver = is_virt || (!is_initobj && !info.is_static);
    if !info.has_proto {
        // Forensic `ExternalMethod` fallback (no `Proto` item): slice valid
        // frame-bounded operands deterministically, preserving all `.range`
        // registers from `start` up to `frame_limit` and rejecting out-of-range
        // non-padding registers.
        return match spec {
            CallArgSpec::Slots(regs) => {
                if has_receiver && (regs.is_empty() || regs[0].0 >= fx.frame_limit) {
                    return Err(LiftError::InvalidRegister {
                        reg: regs.first().map_or(0, |r| r.0),
                        frame_limit: fx.frame_limit,
                    });
                }
                let mut out = Vec::with_capacity(regs.len());
                for &r in regs {
                    if r.0 < fx.frame_limit {
                        out.push(fx.read_reg(r, block)?);
                    } else if r.0 == 0 && fx.frame_limit == 0 {
                        // Zero-filled register padding on a 0-register frame.
                    } else {
                        return Err(LiftError::InvalidRegister {
                            reg: r.0,
                            frame_limit: fx.frame_limit,
                        });
                    }
                }
                Ok(out)
            }
            CallArgSpec::AccSplice { regs, acc_pos } => {
                let acc_val = fx.read_acc(block);
                let mut reg_vals = Vec::with_capacity(regs.len() + 1);
                for &r in regs {
                    if r.0 < fx.frame_limit {
                        reg_vals.push(fx.read_reg(r, block)?);
                    } else if r.0 == 0 && fx.frame_limit == 0 {
                        // Zero-filled register padding on a 0-register frame.
                    } else {
                        return Err(LiftError::InvalidRegister {
                            reg: r.0,
                            frame_limit: fx.frame_limit,
                        });
                    }
                }
                let Ok(pos) = usize::try_from(acc_pos) else {
                    return Err(LiftError::InvalidStaticCallTarget {
                        detail: "negative call.acc accumulator position",
                    });
                };
                if pos > reg_vals.len() {
                    return Err(LiftError::InvalidStaticCallTarget {
                        detail: "call.acc accumulator position exceeds active arguments",
                    });
                }
                reg_vals.insert(pos, acc_val);
                Ok(reg_vals)
            }
            CallArgSpec::Range { start } => {
                if start.0 > fx.frame_limit || (has_receiver && start.0 >= fx.frame_limit) {
                    return Err(LiftError::InvalidRegister {
                        reg: start.0,
                        frame_limit: fx.frame_limit,
                    });
                }
                let count = usize::from(fx.frame_limit - start.0);
                fx.read_reg_window(start.0, count, block)
            }
        };
    }

    let total_args = info.explicit_arity + usize::from(has_receiver);
    match spec {
        CallArgSpec::Slots(regs) => {
            if total_args > regs.len() {
                return Err(LiftError::InvalidStaticCallTarget {
                    detail: "callee parameter count exceeds non-range call register slots",
                });
            }
            let mut out = Vec::with_capacity(total_args);
            for &r in &regs[..total_args] {
                out.push(fx.read_reg(r, block)?);
            }
            Ok(out)
        }
        CallArgSpec::AccSplice { regs, acc_pos } => {
            if total_args == 0 || total_args - 1 > regs.len() {
                return Err(LiftError::InvalidStaticCallTarget {
                    detail: "callee parameter count incompatible with call.acc register slots",
                });
            }
            let Ok(pos) = usize::try_from(acc_pos) else {
                return Err(LiftError::InvalidStaticCallTarget {
                    detail: "negative call.acc accumulator position",
                });
            };
            if pos >= total_args {
                return Err(LiftError::InvalidStaticCallTarget {
                    detail: "call.acc accumulator position out of callee parameter range",
                });
            }
            let acc_val = fx.read_acc(block);
            let reg_count = total_args - 1;
            let mut out = Vec::with_capacity(total_args);
            let mut reg_idx = 0usize;
            for arg_idx in 0..total_args {
                if arg_idx == pos {
                    out.push(acc_val);
                } else {
                    out.push(fx.read_reg(regs[reg_idx], block)?);
                    reg_idx += 1;
                }
            }
            debug_assert_eq!(reg_idx, reg_count);
            Ok(out)
        }
        CallArgSpec::Range { start } => fx.read_reg_window(start.0, total_args, block),
    }
}

/// Translate one [`StaticBytecode`] instruction at `pc` inside `block`.
///
/// Exhaustive over all `308` [`StaticBytecode`] variants with **zero `_ =>`
/// wildcard** so any future ISA addition fails to compile until modeled.
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive 308-arm ISA match kept cohesive so static opcode invariants stay co-located"
)]
fn translate_static_bytecode<'f, B: StaticMethodBackend<'f>>(
    fx: &mut StaticFnLift<'_, 'f, B>,
    bc: &StaticBytecode,
    pc: usize,
    bi: usize,
    block: BlockId,
) -> Result<(), LiftError> {
    use StaticBytecode::*;
    let loc = Some(pc as u32);

    // Helpers for recurring typed arithmetic/comparison/branch shapes.
    let emit_acc_bin = |fx: &mut StaticFnLift<'_, 'f, B>,
                        op: StaticBinOp,
                        ty: StaticScalarTy,
                        r: Reg|
     -> Result<(), LiftError> {
        let lhs = fx.read_acc(block);
        let rhs = fx.read_reg(r, block)?;
        let res_ty = Ty::Static(op.result_ty(ty).to_static_ty());
        let val = fx.emit_val(block, Op::StaticBinary { op, ty, lhs, rhs }, res_ty, loc);
        fx.write_acc(block, val);
        Ok(())
    };

    let emit_2v_bin = |fx: &mut StaticFnLift<'_, 'f, B>,
                       op: StaticBinOp,
                       ty: StaticScalarTy,
                       rd: Reg,
                       rs: Reg|
     -> Result<(), LiftError> {
        let lhs = fx.read_acc(block);
        let rhs = fx.read_reg(rs, block)?;
        let res_ty = Ty::Static(op.result_ty(ty).to_static_ty());
        let val = fx.emit_val(block, Op::StaticBinary { op, ty, lhs, rhs }, res_ty, loc);
        fx.write_reg(rd, block, val)
    };

    let emit_3reg_acc_bin = |fx: &mut StaticFnLift<'_, 'f, B>,
                             op: StaticBinOp,
                             ty: StaticScalarTy,
                             r1: Reg,
                             r2: Reg|
     -> Result<(), LiftError> {
        let lhs = fx.read_reg(r1, block)?;
        let rhs = fx.read_reg(r2, block)?;
        let res_ty = Ty::Static(op.result_ty(ty).to_static_ty());
        let val = fx.emit_val(block, Op::StaticBinary { op, ty, lhs, rhs }, res_ty, loc);
        fx.write_acc(block, val);
        Ok(())
    };

    let emit_inplace_v_bin = |fx: &mut StaticFnLift<'_, 'f, B>,
                              op: StaticBinOp,
                              ty: StaticScalarTy,
                              r1: Reg,
                              r2: Reg|
     -> Result<(), LiftError> {
        let lhs = fx.read_reg(r1, block)?;
        let rhs = fx.read_reg(r2, block)?;
        let res_ty = Ty::Static(op.result_ty(ty).to_static_ty());
        let val = fx.emit_val(block, Op::StaticBinary { op, ty, lhs, rhs }, res_ty, loc);
        fx.write_reg(r1, block, val)
    };

    let emit_imm_acc_bin =
        |fx: &mut StaticFnLift<'_, 'f, B>, op: StaticBinOp, imm: i64| -> Result<(), LiftError> {
            let lhs = fx.read_acc(block);
            let rhs = fx.emit_const(
                block,
                Const::Int32((imm as i32) as u32),
                Ty::Static(StaticTy::I32),
                loc,
            );
            let val = fx.emit_val(
                block,
                Op::StaticBinary {
                    op,
                    ty: StaticScalarTy::I32,
                    lhs,
                    rhs,
                },
                Ty::Static(StaticTy::I32),
                loc,
            );
            fx.write_acc(block, val);
            Ok(())
        };

    let emit_iv_bin = |fx: &mut StaticFnLift<'_, 'f, B>,
                       op: StaticBinOp,
                       rd: Reg,
                       rs: Reg,
                       imm: i64|
     -> Result<(), LiftError> {
        let lhs = fx.read_reg(rs, block)?;
        let rhs = fx.emit_const(
            block,
            Const::Int32((imm as i32) as u32),
            Ty::Static(StaticTy::I32),
            loc,
        );
        let val = fx.emit_val(
            block,
            Op::StaticBinary {
                op,
                ty: StaticScalarTy::I32,
                lhs,
                rhs,
            },
            Ty::Static(StaticTy::I32),
            loc,
        );
        fx.write_reg(rd, block, val)
    };

    let emit_cast = |fx: &mut StaticFnLift<'_, 'f, B>, from: StaticScalarTy, to: StaticScalarTy| {
        let src = fx.read_acc(block);
        let val = fx.emit_val(
            block,
            Op::StaticCast { from, to, src },
            Ty::Static(to.to_static_ty()),
            loc,
        );
        fx.write_acc(block, val);
    };

    let emit_cond_zero_jump = |fx: &mut StaticFnLift<'_, 'f, B>,
                               op: StaticCmpOp,
                               ty: StaticCmpTy,
                               is_null: bool,
                               target: Label|
     -> Result<(), LiftError> {
        let true_dest = fx.block_of_label(pc, target)?;
        let false_dest = fx.fallthrough_block(bi, pc)?;
        let lhs = fx.read_acc(block);
        let rhs = if is_null {
            fx.emit_const(block, Const::Null, Ty::DynPrim(DynPrim::Null), loc)
        } else {
            fx.emit_const(block, Const::Int32(0), Ty::Static(StaticTy::I32), loc)
        };
        let cond = fx.emit_val(
            block,
            Op::StaticCompare { op, ty, lhs, rhs },
            Ty::Static(StaticTy::U1),
            loc,
        );
        fx.emit_void(
            block,
            Op::CondBranch {
                cond,
                true_dest,
                false_dest,
            },
            loc,
        );
        Ok(())
    };

    let emit_cond_reg_jump = |fx: &mut StaticFnLift<'_, 'f, B>,
                              op: StaticCmpOp,
                              ty: StaticCmpTy,
                              r: Reg,
                              target: Label|
     -> Result<(), LiftError> {
        let true_dest = fx.block_of_label(pc, target)?;
        let false_dest = fx.fallthrough_block(bi, pc)?;
        let lhs = fx.read_acc(block);
        let rhs = fx.read_reg(r, block)?;
        let cond = fx.emit_val(
            block,
            Op::StaticCompare { op, ty, lhs, rhs },
            Ty::Static(StaticTy::U1),
            loc,
        );
        fx.emit_void(
            block,
            Op::CondBranch {
                cond,
                true_dest,
                false_dest,
            },
            loc,
        );
        Ok(())
    };

    match *bc {
        // ── 1. No-op, Moves & Constants ────────────────────────────────────
        Nop => {}
        Mov(rd, rs) | MovWide(rd, rs) | MovObj(rd, rs) | MovDyn(rd, rs) => {
            let v = fx.read_reg(rs, block)?;
            fx.write_reg(rd, block, v)?;
        }
        Lda(rs) | LdaWide(rs) | LdaObj(rs) | LdaDyn(rs) => {
            let v = fx.read_reg(rs, block)?;
            fx.write_acc(block, v);
        }
        Sta(rd) | StaWide(rd) | StaObj(rd) | StaDyn(rd) => {
            let v = fx.read_acc(block);
            fx.write_reg(rd, block, v)?;
        }
        Movi(rd, imm) => {
            let v = fx.emit_const(
                block,
                Const::Int32((imm.0 as i32) as u32),
                Ty::Static(StaticTy::I32),
                loc,
            );
            fx.write_reg(rd, block, v)?;
        }
        MoviWide(rd, imm) => {
            let v = fx.emit_const(block, Const::Int64(imm.0), Ty::Static(StaticTy::I64), loc);
            fx.write_reg(rd, block, v)?;
        }
        Fmovi(rd, imm) => {
            let v = fx.emit_const(
                block,
                Const::Float32(imm.0 as u32),
                Ty::Static(StaticTy::F32),
                loc,
            );
            fx.write_reg(rd, block, v)?;
        }
        FmoviWide(rd, imm) => {
            let v = fx.emit_const(
                block,
                Const::Number(imm.0 as u64),
                Ty::Static(StaticTy::F64),
                loc,
            );
            fx.write_reg(rd, block, v)?;
        }
        MovNull(rd) => {
            let v = fx.emit_const(block, Const::Null, Ty::DynPrim(DynPrim::Null), loc);
            fx.write_reg(rd, block, v)?;
        }
        Ldai(imm) => {
            let v = fx.emit_const(
                block,
                Const::Int32((imm.0 as i32) as u32),
                Ty::Static(StaticTy::I32),
                loc,
            );
            fx.write_acc(block, v);
        }
        LdaiWide(imm) => {
            let v = fx.emit_const(block, Const::Int64(imm.0), Ty::Static(StaticTy::I64), loc);
            fx.write_acc(block, v);
        }
        Fldai(imm) => {
            let v = fx.emit_const(
                block,
                Const::Float32(imm.0 as u32),
                Ty::Static(StaticTy::F32),
                loc,
            );
            fx.write_acc(block, v);
        }
        FldaiWide(imm) => {
            let v = fx.emit_const(
                block,
                Const::Number(imm.0 as u64),
                Ty::Static(StaticTy::F64),
                loc,
            );
            fx.write_acc(block, v);
        }
        LdaiDyn(imm) => {
            let v = fx.emit_const(block, Const::Int32((imm.0 as i32) as u32), Ty::Any, loc);
            fx.write_acc(block, v);
        }
        FldaiDyn(imm) => {
            let v = fx.emit_const(block, Const::Number(imm.0 as u64), Ty::Any, loc);
            fx.write_acc(block, v);
        }
        LdaNull => {
            let v = fx.emit_const(block, Const::Null, Ty::DynPrim(DynPrim::Null), loc);
            fx.write_acc(block, v);
        }
        LdaStr(str_id) => {
            let sym = fx.resolve_str(str_id)?;
            let ty = fx.string_ty();
            let v = fx.emit_const(block, Const::String(sym), ty, loc);
            fx.write_acc(block, v);
        }
        LdaConst(rd, lit_id) => {
            let (shape, orig_idx) = fx.resolve_lit(lit_id)?;
            let (iid, res) =
                fx.emit_typed(block, Op::AllocArray { shape: Some(shape) }, Ty::Any, loc);
            let fid = fx.func_id;
            fx.backend
                .record_lit_occurrence(fid, iid, LitOpKind::AllocArray, orig_idx);
            let v = res.expect("AllocArray produces a result");
            fx.write_reg(rd, block, v)?;
        }
        LdaType(type_id) => {
            let class = fx.resolve_type_class(type_id)?;
            let ty = fx.class_obj_ty();
            let v = fx.emit_val(block, Op::LoadType { class }, ty, loc);
            fx.write_acc(block, v);
        }

        // ── 2. Unary Operators ─────────────────────────────────────────────
        Neg => {
            let src = fx.read_acc(block);
            let v = fx.emit_val(
                block,
                Op::StaticUnary {
                    op: StaticUnOp::Neg,
                    ty: StaticScalarTy::I32,
                    src,
                },
                Ty::Static(StaticTy::I32),
                loc,
            );
            fx.write_acc(block, v);
        }
        NegWide => {
            let src = fx.read_acc(block);
            let v = fx.emit_val(
                block,
                Op::StaticUnary {
                    op: StaticUnOp::Neg,
                    ty: StaticScalarTy::I64,
                    src,
                },
                Ty::Static(StaticTy::I64),
                loc,
            );
            fx.write_acc(block, v);
        }
        Not => {
            let src = fx.read_acc(block);
            let v = fx.emit_val(
                block,
                Op::StaticUnary {
                    op: StaticUnOp::BitNot,
                    ty: StaticScalarTy::I32,
                    src,
                },
                Ty::Static(StaticTy::I32),
                loc,
            );
            fx.write_acc(block, v);
        }
        NotWide => {
            let src = fx.read_acc(block);
            let v = fx.emit_val(
                block,
                Op::StaticUnary {
                    op: StaticUnOp::BitNot,
                    ty: StaticScalarTy::I64,
                    src,
                },
                Ty::Static(StaticTy::I64),
                loc,
            );
            fx.write_acc(block, v);
        }
        Fneg => {
            let src = fx.read_acc(block);
            let v = fx.emit_val(
                block,
                Op::StaticUnary {
                    op: StaticUnOp::FNeg,
                    ty: StaticScalarTy::F32,
                    src,
                },
                Ty::Static(StaticTy::F32),
                loc,
            );
            fx.write_acc(block, v);
        }
        FnegWide => {
            let src = fx.read_acc(block);
            let v = fx.emit_val(
                block,
                Op::StaticUnary {
                    op: StaticUnOp::FNeg,
                    ty: StaticScalarTy::F64,
                    src,
                },
                Ty::Static(StaticTy::F64),
                loc,
            );
            fx.write_acc(block, v);
        }

        // ── 3. 3-Way Comparisons (`lhs = acc, rhs = r`, result `I32`) ──────
        CmpWide(r) => emit_acc_bin(fx, StaticBinOp::Cmp, StaticScalarTy::I64, r)?,
        Ucmp(r) => emit_acc_bin(fx, StaticBinOp::UCmp, StaticScalarTy::U32, r)?,
        UcmpWide(r) => emit_acc_bin(fx, StaticBinOp::UCmp, StaticScalarTy::U64, r)?,
        Fcmpl(r) => emit_acc_bin(fx, StaticBinOp::FCmpl, StaticScalarTy::F32, r)?,
        FcmplWide(r) => emit_acc_bin(fx, StaticBinOp::FCmpl, StaticScalarTy::F64, r)?,
        Fcmpg(r) => emit_acc_bin(fx, StaticBinOp::FCmpg, StaticScalarTy::F32, r)?,
        FcmpgWide(r) => emit_acc_bin(fx, StaticBinOp::FCmpg, StaticScalarTy::F64, r)?,

        // ── 4. Accumulator Binary Arithmetic, Bitwise & Shifts (`acc = acc OP r`)
        Add2(r) => emit_acc_bin(fx, StaticBinOp::Add, StaticScalarTy::I32, r)?,
        Add2Wide(r) => emit_acc_bin(fx, StaticBinOp::Add, StaticScalarTy::I64, r)?,
        Sub2(r) => emit_acc_bin(fx, StaticBinOp::Sub, StaticScalarTy::I32, r)?,
        Sub2Wide(r) => emit_acc_bin(fx, StaticBinOp::Sub, StaticScalarTy::I64, r)?,
        Mul2(r) => emit_acc_bin(fx, StaticBinOp::Mul, StaticScalarTy::I32, r)?,
        Mul2Wide(r) => emit_acc_bin(fx, StaticBinOp::Mul, StaticScalarTy::I64, r)?,
        Div2(r) => emit_acc_bin(fx, StaticBinOp::Div, StaticScalarTy::I32, r)?,
        Div2Wide(r) => emit_acc_bin(fx, StaticBinOp::Div, StaticScalarTy::I64, r)?,
        Mod2(r) => emit_acc_bin(fx, StaticBinOp::Rem, StaticScalarTy::I32, r)?,
        Mod2Wide(r) => emit_acc_bin(fx, StaticBinOp::Rem, StaticScalarTy::I64, r)?,
        Divu2(r) => emit_acc_bin(fx, StaticBinOp::UDiv, StaticScalarTy::U32, r)?,
        Divu2Wide(r) => emit_acc_bin(fx, StaticBinOp::UDiv, StaticScalarTy::U64, r)?,
        Modu2(r) => emit_acc_bin(fx, StaticBinOp::URem, StaticScalarTy::U32, r)?,
        Modu2Wide(r) => emit_acc_bin(fx, StaticBinOp::URem, StaticScalarTy::U64, r)?,
        Fadd2(r) => emit_acc_bin(fx, StaticBinOp::Add, StaticScalarTy::F32, r)?,
        Fadd2Wide(r) => emit_acc_bin(fx, StaticBinOp::Add, StaticScalarTy::F64, r)?,
        Fsub2(r) => emit_acc_bin(fx, StaticBinOp::Sub, StaticScalarTy::F32, r)?,
        Fsub2Wide(r) => emit_acc_bin(fx, StaticBinOp::Sub, StaticScalarTy::F64, r)?,
        Fmul2(r) => emit_acc_bin(fx, StaticBinOp::Mul, StaticScalarTy::F32, r)?,
        Fmul2Wide(r) => emit_acc_bin(fx, StaticBinOp::Mul, StaticScalarTy::F64, r)?,
        Fdiv2(r) => emit_acc_bin(fx, StaticBinOp::Div, StaticScalarTy::F32, r)?,
        Fdiv2Wide(r) => emit_acc_bin(fx, StaticBinOp::Div, StaticScalarTy::F64, r)?,
        Fmod2(r) => emit_acc_bin(fx, StaticBinOp::Rem, StaticScalarTy::F32, r)?,
        Fmod2Wide(r) => emit_acc_bin(fx, StaticBinOp::Rem, StaticScalarTy::F64, r)?,
        And2(r) => emit_acc_bin(fx, StaticBinOp::BitAnd, StaticScalarTy::I32, r)?,
        And2Wide(r) => emit_acc_bin(fx, StaticBinOp::BitAnd, StaticScalarTy::I64, r)?,
        Or2(r) => emit_acc_bin(fx, StaticBinOp::BitOr, StaticScalarTy::I32, r)?,
        Or2Wide(r) => emit_acc_bin(fx, StaticBinOp::BitOr, StaticScalarTy::I64, r)?,
        Xor2(r) => emit_acc_bin(fx, StaticBinOp::BitXor, StaticScalarTy::I32, r)?,
        Xor2Wide(r) => emit_acc_bin(fx, StaticBinOp::BitXor, StaticScalarTy::I64, r)?,
        Shl2(r) => emit_acc_bin(fx, StaticBinOp::Shl, StaticScalarTy::I32, r)?,
        Shl2Wide(r) => emit_acc_bin(fx, StaticBinOp::Shl, StaticScalarTy::I64, r)?,
        Shr2(r) => emit_acc_bin(fx, StaticBinOp::Shr, StaticScalarTy::U32, r)?,
        Shr2Wide(r) => emit_acc_bin(fx, StaticBinOp::Shr, StaticScalarTy::U64, r)?,
        Ashr2(r) => emit_acc_bin(fx, StaticBinOp::Ashr, StaticScalarTy::I32, r)?,
        Ashr2Wide(r) => emit_acc_bin(fx, StaticBinOp::Ashr, StaticScalarTy::I64, r)?,

        // ── 5. Register-Destination `*2v` Ops (`rd = acc OP rs`) ───────────
        Add2v(rd, rs) => emit_2v_bin(fx, StaticBinOp::Add, StaticScalarTy::I32, rd, rs)?,
        Add2vWide(rd, rs) => emit_2v_bin(fx, StaticBinOp::Add, StaticScalarTy::I64, rd, rs)?,
        Sub2v(rd, rs) => emit_2v_bin(fx, StaticBinOp::Sub, StaticScalarTy::I32, rd, rs)?,
        Sub2vWide(rd, rs) => emit_2v_bin(fx, StaticBinOp::Sub, StaticScalarTy::I64, rd, rs)?,
        Mul2v(rd, rs) => emit_2v_bin(fx, StaticBinOp::Mul, StaticScalarTy::I32, rd, rs)?,
        Mul2vWide(rd, rs) => emit_2v_bin(fx, StaticBinOp::Mul, StaticScalarTy::I64, rd, rs)?,
        Div2v(rd, rs) => emit_2v_bin(fx, StaticBinOp::Div, StaticScalarTy::I32, rd, rs)?,
        Div2vWide(rd, rs) => emit_2v_bin(fx, StaticBinOp::Div, StaticScalarTy::I64, rd, rs)?,
        Mod2v(rd, rs) => emit_2v_bin(fx, StaticBinOp::Rem, StaticScalarTy::I32, rd, rs)?,
        Mod2vWide(rd, rs) => emit_2v_bin(fx, StaticBinOp::Rem, StaticScalarTy::I64, rd, rs)?,
        Divu2v(rd, rs) => emit_2v_bin(fx, StaticBinOp::UDiv, StaticScalarTy::U32, rd, rs)?,
        Divu2vWide(rd, rs) => emit_2v_bin(fx, StaticBinOp::UDiv, StaticScalarTy::U64, rd, rs)?,
        Modu2v(rd, rs) => emit_2v_bin(fx, StaticBinOp::URem, StaticScalarTy::U32, rd, rs)?,
        Modu2vWide(rd, rs) => emit_2v_bin(fx, StaticBinOp::URem, StaticScalarTy::U64, rd, rs)?,
        Fadd2v(rd, rs) => emit_2v_bin(fx, StaticBinOp::Add, StaticScalarTy::F32, rd, rs)?,
        Fadd2vWide(rd, rs) => emit_2v_bin(fx, StaticBinOp::Add, StaticScalarTy::F64, rd, rs)?,
        Fsub2v(rd, rs) => emit_2v_bin(fx, StaticBinOp::Sub, StaticScalarTy::F32, rd, rs)?,
        Fsub2vWide(rd, rs) => emit_2v_bin(fx, StaticBinOp::Sub, StaticScalarTy::F64, rd, rs)?,
        Fmul2v(rd, rs) => emit_2v_bin(fx, StaticBinOp::Mul, StaticScalarTy::F32, rd, rs)?,
        Fmul2vWide(rd, rs) => emit_2v_bin(fx, StaticBinOp::Mul, StaticScalarTy::F64, rd, rs)?,
        Fdiv2v(rd, rs) => emit_2v_bin(fx, StaticBinOp::Div, StaticScalarTy::F32, rd, rs)?,
        Fdiv2vWide(rd, rs) => emit_2v_bin(fx, StaticBinOp::Div, StaticScalarTy::F64, rd, rs)?,
        Fmod2v(rd, rs) => emit_2v_bin(fx, StaticBinOp::Rem, StaticScalarTy::F32, rd, rs)?,
        Fmod2vWide(rd, rs) => emit_2v_bin(fx, StaticBinOp::Rem, StaticScalarTy::F64, rd, rs)?,
        And2v(rd, rs) => emit_2v_bin(fx, StaticBinOp::BitAnd, StaticScalarTy::I32, rd, rs)?,
        And2vWide(rd, rs) => emit_2v_bin(fx, StaticBinOp::BitAnd, StaticScalarTy::I64, rd, rs)?,
        Or2v(rd, rs) => emit_2v_bin(fx, StaticBinOp::BitOr, StaticScalarTy::I32, rd, rs)?,
        Or2vWide(rd, rs) => emit_2v_bin(fx, StaticBinOp::BitOr, StaticScalarTy::I64, rd, rs)?,
        Xor2v(rd, rs) => emit_2v_bin(fx, StaticBinOp::BitXor, StaticScalarTy::I32, rd, rs)?,
        Xor2vWide(rd, rs) => emit_2v_bin(fx, StaticBinOp::BitXor, StaticScalarTy::I64, rd, rs)?,
        Shl2v(rd, rs) => emit_2v_bin(fx, StaticBinOp::Shl, StaticScalarTy::I32, rd, rs)?,
        Shl2vWide(rd, rs) => emit_2v_bin(fx, StaticBinOp::Shl, StaticScalarTy::I64, rd, rs)?,
        Shr2v(rd, rs) => emit_2v_bin(fx, StaticBinOp::Shr, StaticScalarTy::U32, rd, rs)?,
        Shr2vWide(rd, rs) => emit_2v_bin(fx, StaticBinOp::Shr, StaticScalarTy::U64, rd, rs)?,
        Ashr2v(rd, rs) => emit_2v_bin(fx, StaticBinOp::Ashr, StaticScalarTy::I32, rd, rs)?,
        Ashr2vWide(rd, rs) => emit_2v_bin(fx, StaticBinOp::Ashr, StaticScalarTy::I64, rd, rs)?,

        // ── 6. Immediate Ops (`acc = acc OP imm`, `rd = rs OP imm`, `inci`)
        Addi(imm) => emit_imm_acc_bin(fx, StaticBinOp::Add, imm.0)?,
        Subi(imm) => emit_imm_acc_bin(fx, StaticBinOp::Sub, imm.0)?,
        Muli(imm) => emit_imm_acc_bin(fx, StaticBinOp::Mul, imm.0)?,
        Divi(imm) => emit_imm_acc_bin(fx, StaticBinOp::Div, imm.0)?,
        Modi(imm) => emit_imm_acc_bin(fx, StaticBinOp::Rem, imm.0)?,
        Andi(imm) => emit_imm_acc_bin(fx, StaticBinOp::BitAnd, imm.0)?,
        Ori(imm) => emit_imm_acc_bin(fx, StaticBinOp::BitOr, imm.0)?,
        Xori(imm) => emit_imm_acc_bin(fx, StaticBinOp::BitXor, imm.0)?,
        Shli(imm) => emit_imm_acc_bin(fx, StaticBinOp::Shl, imm.0)?,
        Shri(imm) => {
            let lhs = fx.read_acc(block);
            let rhs = fx.emit_const(
                block,
                Const::Int32((imm.0 as i32) as u32),
                Ty::Static(StaticTy::I32),
                loc,
            );
            let val = fx.emit_val(
                block,
                Op::StaticBinary {
                    op: StaticBinOp::Shr,
                    ty: StaticScalarTy::U32,
                    lhs,
                    rhs,
                },
                Ty::Static(StaticTy::U32),
                loc,
            );
            fx.write_acc(block, val);
        }
        Ashri(imm) => emit_imm_acc_bin(fx, StaticBinOp::Ashr, imm.0)?,
        Addiv(rd, rs, imm) => emit_iv_bin(fx, StaticBinOp::Add, rd, rs, imm.0)?,
        Subiv(rd, rs, imm) => emit_iv_bin(fx, StaticBinOp::Sub, rd, rs, imm.0)?,
        Muliv(rd, rs, imm) => emit_iv_bin(fx, StaticBinOp::Mul, rd, rs, imm.0)?,
        Diviv(rd, rs, imm) => emit_iv_bin(fx, StaticBinOp::Div, rd, rs, imm.0)?,
        Modiv(rd, rs, imm) => emit_iv_bin(fx, StaticBinOp::Rem, rd, rs, imm.0)?,
        Andiv(rd, rs, imm) => emit_iv_bin(fx, StaticBinOp::BitAnd, rd, rs, imm.0)?,
        Oriv(rd, rs, imm) => emit_iv_bin(fx, StaticBinOp::BitOr, rd, rs, imm.0)?,
        Xoriv(rd, rs, imm) => emit_iv_bin(fx, StaticBinOp::BitXor, rd, rs, imm.0)?,
        Shliv(rd, rs, imm) => emit_iv_bin(fx, StaticBinOp::Shl, rd, rs, imm.0)?,
        Shriv(rd, rs, imm) => {
            let lhs = fx.read_reg(rs, block)?;
            let rhs = fx.emit_const(
                block,
                Const::Int32((imm.0 as i32) as u32),
                Ty::Static(StaticTy::I32),
                loc,
            );
            let val = fx.emit_val(
                block,
                Op::StaticBinary {
                    op: StaticBinOp::Shr,
                    ty: StaticScalarTy::U32,
                    lhs,
                    rhs,
                },
                Ty::Static(StaticTy::U32),
                loc,
            );
            fx.write_reg(rd, block, val)?;
        }
        Ashriv(rd, rs, imm) => emit_iv_bin(fx, StaticBinOp::Ashr, rd, rs, imm.0)?,
        Inci(r, imm) => emit_iv_bin(fx, StaticBinOp::Add, r, r, imm.0)?,

        // ── 7. 3-Address `acc = r1 OP r2` & In-Place `r1 = r1 OP r2` ───────
        Add(r1, r2) => emit_3reg_acc_bin(fx, StaticBinOp::Add, StaticScalarTy::I32, r1, r2)?,
        Sub(r1, r2) => emit_3reg_acc_bin(fx, StaticBinOp::Sub, StaticScalarTy::I32, r1, r2)?,
        Mul(r1, r2) => emit_3reg_acc_bin(fx, StaticBinOp::Mul, StaticScalarTy::I32, r1, r2)?,
        Div(r1, r2) => emit_3reg_acc_bin(fx, StaticBinOp::Div, StaticScalarTy::I32, r1, r2)?,
        Mod(r1, r2) => emit_3reg_acc_bin(fx, StaticBinOp::Rem, StaticScalarTy::I32, r1, r2)?,
        And(r1, r2) => emit_3reg_acc_bin(fx, StaticBinOp::BitAnd, StaticScalarTy::I32, r1, r2)?,
        Or(r1, r2) => emit_3reg_acc_bin(fx, StaticBinOp::BitOr, StaticScalarTy::I32, r1, r2)?,
        Xor(r1, r2) => emit_3reg_acc_bin(fx, StaticBinOp::BitXor, StaticScalarTy::I32, r1, r2)?,
        Shl(r1, r2) => emit_3reg_acc_bin(fx, StaticBinOp::Shl, StaticScalarTy::I32, r1, r2)?,
        Shr(r1, r2) => emit_3reg_acc_bin(fx, StaticBinOp::Shr, StaticScalarTy::U32, r1, r2)?,
        Ashr(r1, r2) => emit_3reg_acc_bin(fx, StaticBinOp::Ashr, StaticScalarTy::I32, r1, r2)?,

        Addv(r1, r2) => emit_inplace_v_bin(fx, StaticBinOp::Add, StaticScalarTy::I32, r1, r2)?,
        Subv(r1, r2) => emit_inplace_v_bin(fx, StaticBinOp::Sub, StaticScalarTy::I32, r1, r2)?,
        Mulv(r1, r2) => emit_inplace_v_bin(fx, StaticBinOp::Mul, StaticScalarTy::I32, r1, r2)?,
        Divv(r1, r2) => emit_inplace_v_bin(fx, StaticBinOp::Div, StaticScalarTy::I32, r1, r2)?,
        Modv(r1, r2) => emit_inplace_v_bin(fx, StaticBinOp::Rem, StaticScalarTy::I32, r1, r2)?,
        Andv(r1, r2) => emit_inplace_v_bin(fx, StaticBinOp::BitAnd, StaticScalarTy::I32, r1, r2)?,
        Orv(r1, r2) => emit_inplace_v_bin(fx, StaticBinOp::BitOr, StaticScalarTy::I32, r1, r2)?,
        Xorv(r1, r2) => emit_inplace_v_bin(fx, StaticBinOp::BitXor, StaticScalarTy::I32, r1, r2)?,
        Shlv(r1, r2) => emit_inplace_v_bin(fx, StaticBinOp::Shl, StaticScalarTy::I32, r1, r2)?,
        Shrv(r1, r2) => emit_inplace_v_bin(fx, StaticBinOp::Shr, StaticScalarTy::U32, r1, r2)?,
        Ashrv(r1, r2) => emit_inplace_v_bin(fx, StaticBinOp::Ashr, StaticScalarTy::I32, r1, r2)?,

        // ── 8. All 35 Primitive Conversions (`0xed` `cast` + `0xec` `f32`) ─
        I32tof32 => emit_cast(fx, StaticScalarTy::I32, StaticScalarTy::F32),
        U32tof32 => emit_cast(fx, StaticScalarTy::U32, StaticScalarTy::F32),
        I64tof32 => emit_cast(fx, StaticScalarTy::I64, StaticScalarTy::F32),
        U64tof32 => emit_cast(fx, StaticScalarTy::U64, StaticScalarTy::F32),
        F32tof64 => emit_cast(fx, StaticScalarTy::F32, StaticScalarTy::F64),
        F32toi32 => emit_cast(fx, StaticScalarTy::F32, StaticScalarTy::I32),
        F32toi64 => emit_cast(fx, StaticScalarTy::F32, StaticScalarTy::I64),
        F32tou32 => emit_cast(fx, StaticScalarTy::F32, StaticScalarTy::U32),
        F32tou64 => emit_cast(fx, StaticScalarTy::F32, StaticScalarTy::U64),
        F64tof32 => emit_cast(fx, StaticScalarTy::F64, StaticScalarTy::F32),
        I32tof64 => emit_cast(fx, StaticScalarTy::I32, StaticScalarTy::F64),
        U32tof64 => emit_cast(fx, StaticScalarTy::U32, StaticScalarTy::F64),
        I64tof64 => emit_cast(fx, StaticScalarTy::I64, StaticScalarTy::F64),
        U64tof64 => emit_cast(fx, StaticScalarTy::U64, StaticScalarTy::F64),
        F64toi32 => emit_cast(fx, StaticScalarTy::F64, StaticScalarTy::I32),
        F64toi64 => emit_cast(fx, StaticScalarTy::F64, StaticScalarTy::I64),
        F64tou32 => emit_cast(fx, StaticScalarTy::F64, StaticScalarTy::U32),
        F64tou64 => emit_cast(fx, StaticScalarTy::F64, StaticScalarTy::U64),
        I32tou1 => emit_cast(fx, StaticScalarTy::I32, StaticScalarTy::U1),
        I64tou1 => emit_cast(fx, StaticScalarTy::I64, StaticScalarTy::U1),
        U32tou1 => emit_cast(fx, StaticScalarTy::U32, StaticScalarTy::U1),
        U64tou1 => emit_cast(fx, StaticScalarTy::U64, StaticScalarTy::U1),
        I32toi64 => emit_cast(fx, StaticScalarTy::I32, StaticScalarTy::I64),
        I32toi16 => emit_cast(fx, StaticScalarTy::I32, StaticScalarTy::I16),
        I32tou16 => emit_cast(fx, StaticScalarTy::I32, StaticScalarTy::U16),
        I32toi8 => emit_cast(fx, StaticScalarTy::I32, StaticScalarTy::I8),
        I32tou8 => emit_cast(fx, StaticScalarTy::I32, StaticScalarTy::U8),
        I64toi32 => emit_cast(fx, StaticScalarTy::I64, StaticScalarTy::I32),
        U32toi64 => emit_cast(fx, StaticScalarTy::U32, StaticScalarTy::I64),
        U32toi16 => emit_cast(fx, StaticScalarTy::U32, StaticScalarTy::I16),
        U32tou16 => emit_cast(fx, StaticScalarTy::U32, StaticScalarTy::U16),
        U32toi8 => emit_cast(fx, StaticScalarTy::U32, StaticScalarTy::I8),
        U32tou8 => emit_cast(fx, StaticScalarTy::U32, StaticScalarTy::U8),
        U64toi32 => emit_cast(fx, StaticScalarTy::U64, StaticScalarTy::I32),
        U64tou32 => emit_cast(fx, StaticScalarTy::U64, StaticScalarTy::U32),

        // ── 9. Unconditional & Conditional Jumps (`if acc OP v/0/null`) ────
        Jmp(l) => {
            let dest = fx.block_of_label(pc, l)?;
            fx.emit_void(block, Op::Branch { dest }, loc);
        }
        Jeqz(l) => emit_cond_zero_jump(fx, StaticCmpOp::Eq, StaticCmpTy::I32, false, l)?,
        Jnez(l) => emit_cond_zero_jump(fx, StaticCmpOp::Ne, StaticCmpTy::I32, false, l)?,
        Jltz(l) => emit_cond_zero_jump(fx, StaticCmpOp::Lt, StaticCmpTy::I32, false, l)?,
        Jgtz(l) => emit_cond_zero_jump(fx, StaticCmpOp::Gt, StaticCmpTy::I32, false, l)?,
        Jlez(l) => emit_cond_zero_jump(fx, StaticCmpOp::Le, StaticCmpTy::I32, false, l)?,
        Jgez(l) => emit_cond_zero_jump(fx, StaticCmpOp::Ge, StaticCmpTy::I32, false, l)?,
        JeqzObj(l) => emit_cond_zero_jump(fx, StaticCmpOp::Eq, StaticCmpTy::Ref, true, l)?,
        JnezObj(l) => emit_cond_zero_jump(fx, StaticCmpOp::Ne, StaticCmpTy::Ref, true, l)?,
        Jeq(r, l) => emit_cond_reg_jump(fx, StaticCmpOp::Eq, StaticCmpTy::I32, r, l)?,
        Jne(r, l) => emit_cond_reg_jump(fx, StaticCmpOp::Ne, StaticCmpTy::I32, r, l)?,
        Jlt(r, l) => emit_cond_reg_jump(fx, StaticCmpOp::Lt, StaticCmpTy::I32, r, l)?,
        Jgt(r, l) => emit_cond_reg_jump(fx, StaticCmpOp::Gt, StaticCmpTy::I32, r, l)?,
        Jle(r, l) => emit_cond_reg_jump(fx, StaticCmpOp::Le, StaticCmpTy::I32, r, l)?,
        Jge(r, l) => emit_cond_reg_jump(fx, StaticCmpOp::Ge, StaticCmpTy::I32, r, l)?,
        JeqObj(r, l) => emit_cond_reg_jump(fx, StaticCmpOp::Eq, StaticCmpTy::Ref, r, l)?,
        JneObj(r, l) => emit_cond_reg_jump(fx, StaticCmpOp::Ne, StaticCmpTy::Ref, r, l)?,

        // ── 10. Arrays (`ldarr*`, `fldarr*`, `starr*`, `fstarr*`, `lenarr`, `newarr`)
        Ldarr8(r) => {
            let idx = fx.read_acc(block);
            let arr = fx.read_reg(r, block)?;
            let (elem_ty, ty) = fx.array_elem_info(arr, StaticElemTy::I8, false);
            let v = fx.emit_val(block, Op::LoadElem { arr, idx, elem_ty }, ty, loc);
            fx.write_acc(block, v);
        }
        Ldarru8(r) => {
            let idx = fx.read_acc(block);
            let arr = fx.read_reg(r, block)?;
            let (elem_ty, ty) = fx.array_elem_info(arr, StaticElemTy::U8, true);
            let v = fx.emit_val(block, Op::LoadElem { arr, idx, elem_ty }, ty, loc);
            fx.write_acc(block, v);
        }
        Ldarr16(r) => {
            let idx = fx.read_acc(block);
            let arr = fx.read_reg(r, block)?;
            let (elem_ty, ty) = fx.array_elem_info(arr, StaticElemTy::I16, false);
            let v = fx.emit_val(block, Op::LoadElem { arr, idx, elem_ty }, ty, loc);
            fx.write_acc(block, v);
        }
        Ldarru16(r) => {
            let idx = fx.read_acc(block);
            let arr = fx.read_reg(r, block)?;
            let (elem_ty, ty) = fx.array_elem_info(arr, StaticElemTy::U16, false);
            let v = fx.emit_val(block, Op::LoadElem { arr, idx, elem_ty }, ty, loc);
            fx.write_acc(block, v);
        }
        Ldarr(r) => {
            let idx = fx.read_acc(block);
            let arr = fx.read_reg(r, block)?;
            let (elem_ty, ty) = fx.array_elem_info(arr, StaticElemTy::I32, true);
            let v = fx.emit_val(block, Op::LoadElem { arr, idx, elem_ty }, ty, loc);
            fx.write_acc(block, v);
        }
        LdarrWide(r) => {
            let idx = fx.read_acc(block);
            let arr = fx.read_reg(r, block)?;
            let (elem_ty, ty) = fx.array_elem_info(arr, StaticElemTy::I64, true);
            let v = fx.emit_val(block, Op::LoadElem { arr, idx, elem_ty }, ty, loc);
            fx.write_acc(block, v);
        }
        Fldarr32(r) => {
            let idx = fx.read_acc(block);
            let arr = fx.read_reg(r, block)?;
            let v = fx.emit_val(
                block,
                Op::LoadElem {
                    arr,
                    idx,
                    elem_ty: StaticElemTy::F32,
                },
                Ty::Static(StaticTy::F32),
                loc,
            );
            fx.write_acc(block, v);
        }
        FldarrWide(r) => {
            let idx = fx.read_acc(block);
            let arr = fx.read_reg(r, block)?;
            let v = fx.emit_val(
                block,
                Op::LoadElem {
                    arr,
                    idx,
                    elem_ty: StaticElemTy::F64,
                },
                Ty::Static(StaticTy::F64),
                loc,
            );
            fx.write_acc(block, v);
        }
        LdarrObj(r) => {
            let idx = fx.read_acc(block);
            let arr = fx.read_reg(r, block)?;
            let (elem_ty, ty) = fx.array_elem_info(arr, StaticElemTy::Ref, false);
            let v = fx.emit_val(block, Op::LoadElem { arr, idx, elem_ty }, ty, loc);
            fx.write_acc(block, v);
        }
        Starr8(r_arr, r_idx) => {
            let val = fx.read_acc(block);
            let arr = fx.read_reg(r_arr, block)?;
            let idx = fx.read_reg(r_idx, block)?;
            let (elem_ty, _) = fx.array_elem_info(arr, StaticElemTy::I8, true);
            fx.emit_void(
                block,
                Op::StoreElem {
                    arr,
                    idx,
                    val,
                    elem_ty,
                },
                loc,
            );
        }
        Starr16(r_arr, r_idx) => {
            let val = fx.read_acc(block);
            let arr = fx.read_reg(r_arr, block)?;
            let idx = fx.read_reg(r_idx, block)?;
            let (elem_ty, _) = fx.array_elem_info(arr, StaticElemTy::I16, true);
            fx.emit_void(
                block,
                Op::StoreElem {
                    arr,
                    idx,
                    val,
                    elem_ty,
                },
                loc,
            );
        }
        Starr(r_arr, r_idx) => {
            let val = fx.read_acc(block);
            let arr = fx.read_reg(r_arr, block)?;
            let idx = fx.read_reg(r_idx, block)?;
            let (elem_ty, _) = fx.array_elem_info(arr, StaticElemTy::I32, true);
            fx.emit_void(
                block,
                Op::StoreElem {
                    arr,
                    idx,
                    val,
                    elem_ty,
                },
                loc,
            );
        }
        StarrWide(r_arr, r_idx) => {
            let val = fx.read_acc(block);
            let arr = fx.read_reg(r_arr, block)?;
            let idx = fx.read_reg(r_idx, block)?;
            let (elem_ty, _) = fx.array_elem_info(arr, StaticElemTy::I64, true);
            fx.emit_void(
                block,
                Op::StoreElem {
                    arr,
                    idx,
                    val,
                    elem_ty,
                },
                loc,
            );
        }
        Fstarr32(r_arr, r_idx) => {
            let val = fx.read_acc(block);
            let arr = fx.read_reg(r_arr, block)?;
            let idx = fx.read_reg(r_idx, block)?;
            fx.emit_void(
                block,
                Op::StoreElem {
                    arr,
                    idx,
                    val,
                    elem_ty: StaticElemTy::F32,
                },
                loc,
            );
        }
        FstarrWide(r_arr, r_idx) => {
            let val = fx.read_acc(block);
            let arr = fx.read_reg(r_arr, block)?;
            let idx = fx.read_reg(r_idx, block)?;
            fx.emit_void(
                block,
                Op::StoreElem {
                    arr,
                    idx,
                    val,
                    elem_ty: StaticElemTy::F64,
                },
                loc,
            );
        }
        StarrObj(r_arr, r_idx) => {
            let val = fx.read_acc(block);
            let arr = fx.read_reg(r_arr, block)?;
            let idx = fx.read_reg(r_idx, block)?;
            fx.emit_void(
                block,
                Op::StoreElem {
                    arr,
                    idx,
                    val,
                    elem_ty: StaticElemTy::Ref,
                },
                loc,
            );
        }
        Lenarr(r_arr) => {
            let arr = fx.read_reg(r_arr, block)?;
            let v = fx.emit_val(block, Op::ArrayLen { arr }, Ty::Static(StaticTy::I32), loc);
            fx.write_acc(block, v);
        }
        Newarr(r_dst, r_len, type_id) => {
            let len = fx.read_reg(r_len, block)?;
            let array_class = fx.resolve_type_class(type_id)?;
            let v = fx.emit_val(
                block,
                Op::NewArray { array_class, len },
                Ty::Static(StaticTy::Reference(array_class)),
                loc,
            );
            fx.write_reg(r_dst, block, v)?;
        }

        // ── 11. OOP Allocation, `<ctor>` Decomposition, Type Checks & Fields
        Newobj(r_dst, type_id) => {
            let class = fx.resolve_type_class(type_id)?;
            let v = fx.emit_val(
                block,
                Op::NewObject { class },
                Ty::Static(StaticTy::Reference(class)),
                loc,
            );
            fx.write_reg(r_dst, block, v)?;
        }
        InitobjShort(mid, r1, r2) => {
            let (callee, info) = fx.resolve_method(mid)?;
            let explicit_args = collect_static_call_args(
                fx,
                &info,
                true,
                false,
                CallArgSpec::Slots(&[r1, r2]),
                block,
            )?;
            let obj = fx.emit_val(
                block,
                Op::NewObject {
                    class: info.owner_class,
                },
                Ty::Static(StaticTy::Reference(info.owner_class)),
                loc,
            );
            let mut call_args = Vec::with_capacity(1 + explicit_args.len());
            call_args.push(obj);
            call_args.extend(explicit_args);
            let _ = fx.emit_val(
                block,
                Op::CallStatic {
                    callee,
                    args: call_args.into_boxed_slice(),
                },
                info.ret_ty,
                loc,
            );
            fx.write_acc(block, obj);
        }
        Initobj(mid, r1, r2, r3, r4) => {
            let (callee, info) = fx.resolve_method(mid)?;
            let explicit_args = collect_static_call_args(
                fx,
                &info,
                true,
                false,
                CallArgSpec::Slots(&[r1, r2, r3, r4]),
                block,
            )?;
            let obj = fx.emit_val(
                block,
                Op::NewObject {
                    class: info.owner_class,
                },
                Ty::Static(StaticTy::Reference(info.owner_class)),
                loc,
            );
            let mut call_args = Vec::with_capacity(1 + explicit_args.len());
            call_args.push(obj);
            call_args.extend(explicit_args);
            let _ = fx.emit_val(
                block,
                Op::CallStatic {
                    callee,
                    args: call_args.into_boxed_slice(),
                },
                info.ret_ty,
                loc,
            );
            fx.write_acc(block, obj);
        }
        InitobjRange(mid, r_start) => {
            let (callee, info) = fx.resolve_method(mid)?;
            let explicit_args = collect_static_call_args(
                fx,
                &info,
                true,
                false,
                CallArgSpec::Range { start: r_start },
                block,
            )?;
            let obj = fx.emit_val(
                block,
                Op::NewObject {
                    class: info.owner_class,
                },
                Ty::Static(StaticTy::Reference(info.owner_class)),
                loc,
            );
            let mut call_args = Vec::with_capacity(1 + explicit_args.len());
            call_args.push(obj);
            call_args.extend(explicit_args);
            let _ = fx.emit_val(
                block,
                Op::CallStatic {
                    callee,
                    args: call_args.into_boxed_slice(),
                },
                info.ret_ty,
                loc,
            );
            fx.write_acc(block, obj);
        }
        Checkcast(type_id) => {
            let target = fx.resolve_type_class(type_id)?;
            let val = fx.read_acc(block);
            let narrowed = fx.emit_val(
                block,
                Op::CheckCast {
                    val,
                    target,
                    non_null: false,
                },
                Ty::Static(StaticTy::Reference(target)),
                loc,
            );
            fx.write_acc(block, narrowed);
        }
        CheckcastNonnull(type_id) => {
            let target = fx.resolve_type_class(type_id)?;
            let val = fx.read_acc(block);
            let narrowed = fx.emit_val(
                block,
                Op::CheckCast {
                    val,
                    target,
                    non_null: true,
                },
                Ty::Static(StaticTy::Reference(target)),
                loc,
            );
            fx.write_acc(block, narrowed);
        }
        Isinstance(type_id) => {
            let target = fx.resolve_type_class(type_id)?;
            let val = fx.read_acc(block);
            let res = fx.emit_val(
                block,
                Op::StaticInstanceOf { val, target },
                Ty::Static(StaticTy::U1),
                loc,
            );
            fx.write_acc(block, res);
        }
        Ldobj(r_obj, fid) | LdobjWide(r_obj, fid) | LdobjObj(r_obj, fid) => {
            let finfo = fx.resolve_field(fid)?;
            if finfo.is_static {
                return Err(LiftError::FieldStaticMismatch {
                    expected_static: false,
                });
            }
            let obj = fx.read_reg(r_obj, block)?;
            let v = fx.emit_val(
                block,
                Op::LoadField {
                    obj,
                    class: finfo.class_id,
                    field: finfo.field_id,
                },
                finfo.ty,
                loc,
            );
            fx.write_acc(block, v);
        }
        Stobj(r_obj, fid) | StobjWide(r_obj, fid) | StobjObj(r_obj, fid) => {
            let finfo = fx.resolve_field(fid)?;
            if finfo.is_static {
                return Err(LiftError::FieldStaticMismatch {
                    expected_static: false,
                });
            }
            let val = fx.read_acc(block);
            let obj = fx.read_reg(r_obj, block)?;
            fx.emit_void(
                block,
                Op::StoreField {
                    obj,
                    class: finfo.class_id,
                    field: finfo.field_id,
                    val,
                },
                loc,
            );
        }
        LdobjV(r_dst, r_obj, fid)
        | LdobjVWide(r_dst, r_obj, fid)
        | LdobjVObj(r_dst, r_obj, fid) => {
            let finfo = fx.resolve_field(fid)?;
            if finfo.is_static {
                return Err(LiftError::FieldStaticMismatch {
                    expected_static: false,
                });
            }
            let obj = fx.read_reg(r_obj, block)?;
            let v = fx.emit_val(
                block,
                Op::LoadField {
                    obj,
                    class: finfo.class_id,
                    field: finfo.field_id,
                },
                finfo.ty,
                loc,
            );
            fx.write_reg(r_dst, block, v)?;
        }
        StobjV(r_val, r_obj, fid)
        | StobjVWide(r_val, r_obj, fid)
        | StobjVObj(r_val, r_obj, fid) => {
            let finfo = fx.resolve_field(fid)?;
            if finfo.is_static {
                return Err(LiftError::FieldStaticMismatch {
                    expected_static: false,
                });
            }
            let val = fx.read_reg(r_val, block)?;
            let obj = fx.read_reg(r_obj, block)?;
            fx.emit_void(
                block,
                Op::StoreField {
                    obj,
                    class: finfo.class_id,
                    field: finfo.field_id,
                    val,
                },
                loc,
            );
        }
        Ldstatic(fid) | LdstaticWide(fid) | LdstaticObj(fid) => {
            let finfo = fx.resolve_field(fid)?;
            if !finfo.is_static {
                return Err(LiftError::FieldStaticMismatch {
                    expected_static: true,
                });
            }
            let v = fx.emit_val(
                block,
                Op::LoadStaticField {
                    class: finfo.class_id,
                    field: finfo.field_id,
                },
                finfo.ty,
                loc,
            );
            fx.write_acc(block, v);
        }
        Ststatic(fid) | StstaticWide(fid) | StstaticObj(fid) => {
            let finfo = fx.resolve_field(fid)?;
            if !finfo.is_static {
                return Err(LiftError::FieldStaticMismatch {
                    expected_static: true,
                });
            }
            let val = fx.read_acc(block);
            fx.emit_void(
                block,
                Op::StoreStaticField {
                    class: finfo.class_id,
                    field: finfo.field_id,
                    val,
                },
                loc,
            );
        }

        // ── 12. Static/Direct Calls, Virtual Calls, Returns & Exceptions ──
        CallShort(mid, r1, r2) => {
            let (callee, info) = fx.resolve_method(mid)?;
            let args = collect_static_call_args(
                fx,
                &info,
                false,
                false,
                CallArgSpec::Slots(&[r1, r2]),
                block,
            )?;
            let is_void = info.ret_ty == Ty::Static(StaticTy::Void);
            let v = fx.emit_val(
                block,
                Op::CallStatic {
                    callee,
                    args: args.into_boxed_slice(),
                },
                info.ret_ty,
                loc,
            );
            if is_void {
                fx.clobber_acc_void(block);
            } else {
                fx.write_acc(block, v);
            }
        }
        Call(mid, r1, r2, r3, r4) => {
            let (callee, info) = fx.resolve_method(mid)?;
            let args = collect_static_call_args(
                fx,
                &info,
                false,
                false,
                CallArgSpec::Slots(&[r1, r2, r3, r4]),
                block,
            )?;
            let is_void = info.ret_ty == Ty::Static(StaticTy::Void);
            let v = fx.emit_val(
                block,
                Op::CallStatic {
                    callee,
                    args: args.into_boxed_slice(),
                },
                info.ret_ty,
                loc,
            );
            if is_void {
                fx.clobber_acc_void(block);
            } else {
                fx.write_acc(block, v);
            }
        }
        CallRange(mid, r_start) => {
            let (callee, info) = fx.resolve_method(mid)?;
            let args = collect_static_call_args(
                fx,
                &info,
                false,
                false,
                CallArgSpec::Range { start: r_start },
                block,
            )?;
            let is_void = info.ret_ty == Ty::Static(StaticTy::Void);
            let v = fx.emit_val(
                block,
                Op::CallStatic {
                    callee,
                    args: args.into_boxed_slice(),
                },
                info.ret_ty,
                loc,
            );
            if is_void {
                fx.clobber_acc_void(block);
            } else {
                fx.write_acc(block, v);
            }
        }
        CallAccShort(mid, r1, pos_imm) => {
            let (callee, info) = fx.resolve_method(mid)?;
            let args = collect_static_call_args(
                fx,
                &info,
                false,
                false,
                CallArgSpec::AccSplice {
                    regs: &[r1],
                    acc_pos: pos_imm.0,
                },
                block,
            )?;
            let is_void = info.ret_ty == Ty::Static(StaticTy::Void);
            let v = fx.emit_val(
                block,
                Op::CallStatic {
                    callee,
                    args: args.into_boxed_slice(),
                },
                info.ret_ty,
                loc,
            );
            if is_void {
                fx.clobber_acc_void(block);
            } else {
                fx.write_acc(block, v);
            }
        }
        CallAcc(mid, r1, r2, r3, pos_imm) => {
            let (callee, info) = fx.resolve_method(mid)?;
            let args = collect_static_call_args(
                fx,
                &info,
                false,
                false,
                CallArgSpec::AccSplice {
                    regs: &[r1, r2, r3],
                    acc_pos: pos_imm.0,
                },
                block,
            )?;
            let is_void = info.ret_ty == Ty::Static(StaticTy::Void);
            let v = fx.emit_val(
                block,
                Op::CallStatic {
                    callee,
                    args: args.into_boxed_slice(),
                },
                info.ret_ty,
                loc,
            );
            if is_void {
                fx.clobber_acc_void(block);
            } else {
                fx.write_acc(block, v);
            }
        }
        CallVirtShort(mid, r1, r2) => {
            let (callee, info) = fx.resolve_method(mid)?;
            let all_args = collect_static_call_args(
                fx,
                &info,
                false,
                true,
                CallArgSpec::Slots(&[r1, r2]),
                block,
            )?;
            let Some((&receiver, rest)) = all_args.split_first() else {
                return Err(LiftError::InvalidStaticCallTarget {
                    detail: "call.virt requires a receiver argument",
                });
            };
            let is_void = info.ret_ty == Ty::Static(StaticTy::Void);
            let v = fx.emit_val(
                block,
                Op::CallVirt {
                    callee,
                    receiver,
                    args: rest.into(),
                },
                info.ret_ty,
                loc,
            );
            if is_void {
                fx.clobber_acc_void(block);
            } else {
                fx.write_acc(block, v);
            }
        }
        CallVirt(mid, r1, r2, r3, r4) => {
            let (callee, info) = fx.resolve_method(mid)?;
            let all_args = collect_static_call_args(
                fx,
                &info,
                false,
                true,
                CallArgSpec::Slots(&[r1, r2, r3, r4]),
                block,
            )?;
            let Some((&receiver, rest)) = all_args.split_first() else {
                return Err(LiftError::InvalidStaticCallTarget {
                    detail: "call.virt requires a receiver argument",
                });
            };
            let is_void = info.ret_ty == Ty::Static(StaticTy::Void);
            let v = fx.emit_val(
                block,
                Op::CallVirt {
                    callee,
                    receiver,
                    args: rest.into(),
                },
                info.ret_ty,
                loc,
            );
            if is_void {
                fx.clobber_acc_void(block);
            } else {
                fx.write_acc(block, v);
            }
        }
        CallVirtRange(mid, r_start) => {
            let (callee, info) = fx.resolve_method(mid)?;
            let all_args = collect_static_call_args(
                fx,
                &info,
                false,
                true,
                CallArgSpec::Range { start: r_start },
                block,
            )?;
            let Some((&receiver, rest)) = all_args.split_first() else {
                return Err(LiftError::InvalidStaticCallTarget {
                    detail: "call.virt.range requires a receiver argument",
                });
            };
            let is_void = info.ret_ty == Ty::Static(StaticTy::Void);
            let v = fx.emit_val(
                block,
                Op::CallVirt {
                    callee,
                    receiver,
                    args: rest.into(),
                },
                info.ret_ty,
                loc,
            );
            if is_void {
                fx.clobber_acc_void(block);
            } else {
                fx.write_acc(block, v);
            }
        }
        CallVirtAccShort(mid, r1, pos_imm) => {
            let (callee, info) = fx.resolve_method(mid)?;
            let all_args = collect_static_call_args(
                fx,
                &info,
                false,
                true,
                CallArgSpec::AccSplice {
                    regs: &[r1],
                    acc_pos: pos_imm.0,
                },
                block,
            )?;
            let Some((&receiver, rest)) = all_args.split_first() else {
                return Err(LiftError::InvalidStaticCallTarget {
                    detail: "call.virt.acc.short requires a receiver argument",
                });
            };
            let is_void = info.ret_ty == Ty::Static(StaticTy::Void);
            let v = fx.emit_val(
                block,
                Op::CallVirt {
                    callee,
                    receiver,
                    args: rest.into(),
                },
                info.ret_ty,
                loc,
            );
            if is_void {
                fx.clobber_acc_void(block);
            } else {
                fx.write_acc(block, v);
            }
        }
        CallVirtAcc(mid, r1, r2, r3, pos_imm) => {
            let (callee, info) = fx.resolve_method(mid)?;
            let all_args = collect_static_call_args(
                fx,
                &info,
                false,
                true,
                CallArgSpec::AccSplice {
                    regs: &[r1, r2, r3],
                    acc_pos: pos_imm.0,
                },
                block,
            )?;
            let Some((&receiver, rest)) = all_args.split_first() else {
                return Err(LiftError::InvalidStaticCallTarget {
                    detail: "call.virt.acc requires a receiver argument",
                });
            };
            let is_void = info.ret_ty == Ty::Static(StaticTy::Void);
            let v = fx.emit_val(
                block,
                Op::CallVirt {
                    callee,
                    receiver,
                    args: rest.into(),
                },
                info.ret_ty,
                loc,
            );
            if is_void {
                fx.clobber_acc_void(block);
            } else {
                fx.write_acc(block, v);
            }
        }
        Return | ReturnWide | ReturnObj => {
            let v = fx.read_acc(block);
            fx.emit_void(block, Op::Return { value: Some(v) }, loc);
        }
        ReturnVoid => {
            fx.emit_void(block, Op::Return { value: None }, loc);
        }
        Throw(r) => {
            let value = fx.read_reg(r, block)?;
            fx.emit_void(block, Op::Throw { value }, loc);
        }

        // ── 13. ETS Plugin Opcodes (`0xff` `ets.*`, 22 variants) ───────────
        EtsLdobjName(r_obj, fid) | EtsLdobjNameWide(r_obj, fid) | EtsLdobjNameObj(r_obj, fid) => {
            let finfo = fx.resolve_field(fid)?;
            let obj = fx.read_reg(r_obj, block)?;
            let v = fx.emit_val(
                block,
                Op::EtsLoadByName {
                    obj,
                    field: finfo.name,
                },
                finfo.ty,
                loc,
            );
            fx.write_acc(block, v);
        }
        EtsStobjName(r_obj, fid) | EtsStobjNameWide(r_obj, fid) | EtsStobjNameObj(r_obj, fid) => {
            let finfo = fx.resolve_field(fid)?;
            let val = fx.read_acc(block);
            let obj = fx.read_reg(r_obj, block)?;
            fx.emit_void(
                block,
                Op::EtsStoreByName {
                    obj,
                    field: finfo.name,
                    val,
                },
                loc,
            );
        }
        EtsCallNameShort(mid, r1, r2) => {
            let (_callee, info) = fx.resolve_method(mid)?;
            let all_args = collect_static_call_args(
                fx,
                &info,
                false,
                true,
                CallArgSpec::Slots(&[r1, r2]),
                block,
            )?;
            let Some((&receiver, rest)) = all_args.split_first() else {
                return Err(LiftError::InvalidStaticCallTarget {
                    detail: "ets.call.name.short requires a receiver argument",
                });
            };
            let is_void = info.ret_ty == Ty::Static(StaticTy::Void);
            let v = fx.emit_val(
                block,
                Op::EtsCallByName {
                    receiver,
                    method: info.name,
                    args: rest.into(),
                },
                info.ret_ty,
                loc,
            );
            if is_void {
                fx.clobber_acc_void(block);
            } else {
                fx.write_acc(block, v);
            }
        }
        EtsCallName(mid, r1, r2, r3, r4) => {
            let (_callee, info) = fx.resolve_method(mid)?;
            let all_args = collect_static_call_args(
                fx,
                &info,
                false,
                true,
                CallArgSpec::Slots(&[r1, r2, r3, r4]),
                block,
            )?;
            let Some((&receiver, rest)) = all_args.split_first() else {
                return Err(LiftError::InvalidStaticCallTarget {
                    detail: "ets.call.name requires a receiver argument",
                });
            };
            let is_void = info.ret_ty == Ty::Static(StaticTy::Void);
            let v = fx.emit_val(
                block,
                Op::EtsCallByName {
                    receiver,
                    method: info.name,
                    args: rest.into(),
                },
                info.ret_ty,
                loc,
            );
            if is_void {
                fx.clobber_acc_void(block);
            } else {
                fx.write_acc(block, v);
            }
        }
        EtsCallNameRange(mid, r_start) => {
            let (_callee, info) = fx.resolve_method(mid)?;
            let all_args = collect_static_call_args(
                fx,
                &info,
                false,
                true,
                CallArgSpec::Range { start: r_start },
                block,
            )?;
            let Some((&receiver, rest)) = all_args.split_first() else {
                return Err(LiftError::InvalidStaticCallTarget {
                    detail: "ets.call.name.range requires a receiver argument",
                });
            };
            let is_void = info.ret_ty == Ty::Static(StaticTy::Void);
            let v = fx.emit_val(
                block,
                Op::EtsCallByName {
                    receiver,
                    method: info.name,
                    args: rest.into(),
                },
                info.ret_ty,
                loc,
            );
            if is_void {
                fx.clobber_acc_void(block);
            } else {
                fx.write_acc(block, v);
            }
        }
        EtsLdnullvalue => {
            let v = fx.emit_val(block, Op::EtsNullValue, Ty::Any, loc);
            fx.write_acc(block, v);
        }
        EtsMovnullvalue(rd) => {
            let v = fx.emit_val(block, Op::EtsNullValue, Ty::Any, loc);
            fx.write_reg(rd, block, v)?;
        }
        EtsIsnullvalue => {
            let val = fx.read_acc(block);
            let v = fx.emit_val(
                block,
                Op::EtsIsNullValue { val },
                Ty::Static(StaticTy::U1),
                loc,
            );
            fx.write_acc(block, v);
        }
        EtsEquals(r1, r2) => {
            let lhs = fx.read_reg(r1, block)?;
            let rhs = fx.read_reg(r2, block)?;
            let v = fx.emit_val(
                block,
                Op::EtsEquals {
                    strict: false,
                    lhs,
                    rhs,
                },
                Ty::Static(StaticTy::U1),
                loc,
            );
            fx.write_acc(block, v);
        }
        EtsStrictequals(r1, r2) => {
            let lhs = fx.read_reg(r1, block)?;
            let rhs = fx.read_reg(r2, block)?;
            let v = fx.emit_val(
                block,
                Op::EtsEquals {
                    strict: true,
                    lhs,
                    rhs,
                },
                Ty::Static(StaticTy::U1),
                loc,
            );
            fx.write_acc(block, v);
        }
        EtsTypeof(r1) => {
            let val = fx.read_reg(r1, block)?;
            let ty = fx.string_ty();
            let v = fx.emit_val(block, Op::EtsTypeOf { val }, ty, loc);
            fx.write_acc(block, v);
        }
        EtsIstrue(r) => {
            let val = fx.read_reg(r, block)?;
            let v = fx.emit_val(block, Op::EtsIsTrue { val }, Ty::Static(StaticTy::U1), loc);
            fx.write_acc(block, v);
        }
        EtsNullcheck => {
            let val = fx.read_acc(block);
            fx.emit_void(block, Op::EtsNullCheck { val }, loc);
        }
        EtsAsyncAwait(r) => {
            let arg = fx.read_reg(r, block)?;
            let ty = fx.promise_ty();
            let v = fx.emit_val(
                block,
                Op::EtsAsyncOp {
                    kind: EtsAsyncKind::Await,
                    arg: Some(arg),
                },
                ty,
                loc,
            );
            fx.write_acc(block, v);
        }
        EtsAsyncDispatch => {
            fx.emit_void(
                block,
                Op::EtsAsyncOp {
                    kind: EtsAsyncKind::Dispatch,
                    arg: None,
                },
                loc,
            );
        }
        EtsAsyncUnpack(r) => {
            let arg = fx.read_reg(r, block)?;
            let v = fx.emit_val(
                block,
                Op::EtsAsyncOp {
                    kind: EtsAsyncKind::Unpack,
                    arg: Some(arg),
                },
                Ty::Any,
                loc,
            );
            fx.write_acc(block, v);
        }
        EtsAsyncResolve(r) => {
            let arg = fx.read_reg(r, block)?;
            let ty = fx.promise_ty();
            let v = fx.emit_val(
                block,
                Op::EtsAsyncOp {
                    kind: EtsAsyncKind::Resolve,
                    arg: Some(arg),
                },
                ty,
                loc,
            );
            fx.write_acc(block, v);
        }
        EtsAsyncReject(r) => {
            let arg = fx.read_reg(r, block)?;
            let ty = fx.promise_ty();
            let v = fx.emit_val(
                block,
                Op::EtsAsyncOp {
                    kind: EtsAsyncKind::Reject,
                    arg: Some(arg),
                },
                ty,
                loc,
            );
            fx.write_acc(block, v);
        }

        // ── 14. Dynamic `any` Interop Opcodes (`0xeb` `any.*`, 18 variants)
        AnyLdbyname(r_obj, str_id, _ic) => {
            let name = fx.resolve_str(str_id)?;
            let object = fx.read_reg(r_obj, block)?;
            let v = fx.emit_val(block, Op::LoadProp { object, name }, Ty::Any, loc);
            fx.write_acc(block, v);
        }
        AnyLdbynameV(r_dst, r_obj, str_id, _ic) => {
            let name = fx.resolve_str(str_id)?;
            let object = fx.read_reg(r_obj, block)?;
            let v = fx.emit_val(block, Op::LoadProp { object, name }, Ty::Any, loc);
            fx.write_reg(r_dst, block, v)?;
        }
        AnyStbyname(r_obj, str_id, _ic) => {
            let name = fx.resolve_str(str_id)?;
            let value = fx.read_acc(block);
            let object = fx.read_reg(r_obj, block)?;
            fx.emit_void(
                block,
                Op::StoreProp {
                    object,
                    name,
                    value,
                },
                loc,
            );
        }
        AnyStbynameV(r_val, r_obj, str_id, _ic) => {
            let name = fx.resolve_str(str_id)?;
            let value = fx.read_reg(r_val, block)?;
            let object = fx.read_reg(r_obj, block)?;
            fx.emit_void(
                block,
                Op::StoreProp {
                    object,
                    name,
                    value,
                },
                loc,
            );
        }
        AnyLdbyidx(r_obj, _ic) => {
            let index = fx.read_acc(block);
            let object = fx.read_reg(r_obj, block)?;
            let v = fx.emit_val(block, Op::LoadPropIdx { object, index }, Ty::Any, loc);
            fx.write_acc(block, v);
        }
        AnyStbyidx(r_obj, r_idx, _ic) => {
            let value = fx.read_acc(block);
            let object = fx.read_reg(r_obj, block)?;
            let index = fx.read_reg(r_idx, block)?;
            fx.emit_void(
                block,
                Op::StorePropIdx {
                    object,
                    index,
                    value,
                },
                loc,
            );
        }
        AnyLdbyval(r_obj, r_key, _ic) => {
            let object = fx.read_reg(r_obj, block)?;
            let key = fx.read_reg(r_key, block)?;
            let v = fx.emit_val(block, Op::LoadPropDyn { object, key }, Ty::Any, loc);
            fx.write_acc(block, v);
        }
        AnyStbyval(r_obj, r_key, _ic) => {
            let value = fx.read_acc(block);
            let object = fx.read_reg(r_obj, block)?;
            let key = fx.read_reg(r_key, block)?;
            fx.emit_void(block, Op::StorePropDyn { object, key, value }, loc);
        }
        AnyCall0(r_callee, _ic) => {
            let callee = fx.read_reg(r_callee, block)?;
            let v = fx.emit_val(
                block,
                Op::Call {
                    callee,
                    this: None,
                    args: Vec::new(),
                    kind: CallKind::Dynamic,
                },
                Ty::Any,
                loc,
            );
            fx.write_acc(block, v);
        }
        AnyCallShort(r_callee, r_arg, _ic) => {
            let callee = fx.read_reg(r_callee, block)?;
            let arg = fx.read_reg(r_arg, block)?;
            let v = fx.emit_val(
                block,
                Op::Call {
                    callee,
                    this: None,
                    args: vec![arg],
                    kind: CallKind::Dynamic,
                },
                Ty::Any,
                loc,
            );
            fx.write_acc(block, v);
        }
        AnyCallRange(r_callee, r_start, argc, _ic) => {
            let callee = fx.read_reg(r_callee, block)?;
            let args = fx.read_any_reg_range(r_start.0, argc.0, block)?;
            let v = fx.emit_val(
                block,
                Op::Call {
                    callee,
                    this: None,
                    args,
                    kind: CallKind::Dynamic,
                },
                Ty::Any,
                loc,
            );
            fx.write_acc(block, v);
        }
        AnyCallThis0(str_id, r_recv, _ic) => {
            let name = fx.resolve_str(str_id)?;
            let recv = fx.read_reg(r_recv, block)?;
            let callee = fx.emit_val(block, Op::LoadProp { object: recv, name }, Ty::Any, loc);
            let v = fx.emit_val(
                block,
                Op::Call {
                    callee,
                    this: Some(recv),
                    args: Vec::new(),
                    kind: CallKind::Dynamic,
                },
                Ty::Any,
                loc,
            );
            fx.write_acc(block, v);
        }
        AnyCallThisShort(str_id, r_recv, r_arg, _ic) => {
            let name = fx.resolve_str(str_id)?;
            let recv = fx.read_reg(r_recv, block)?;
            let arg = fx.read_reg(r_arg, block)?;
            let callee = fx.emit_val(block, Op::LoadProp { object: recv, name }, Ty::Any, loc);
            let v = fx.emit_val(
                block,
                Op::Call {
                    callee,
                    this: Some(recv),
                    args: vec![arg],
                    kind: CallKind::Dynamic,
                },
                Ty::Any,
                loc,
            );
            fx.write_acc(block, v);
        }
        AnyCallThisRange(str_id, r_recv, r_start, argc, _ic) => {
            let name = fx.resolve_str(str_id)?;
            let recv = fx.read_reg(r_recv, block)?;
            let args = fx.read_any_reg_range(r_start.0, argc.0, block)?;
            let callee = fx.emit_val(block, Op::LoadProp { object: recv, name }, Ty::Any, loc);
            let v = fx.emit_val(
                block,
                Op::Call {
                    callee,
                    this: Some(recv),
                    args,
                    kind: CallKind::Dynamic,
                },
                Ty::Any,
                loc,
            );
            fx.write_acc(block, v);
        }
        AnyCallNew0(r_ctor, _ic) => {
            let callee = fx.read_reg(r_ctor, block)?;
            let v = fx.emit_val(
                block,
                Op::Call {
                    callee,
                    this: None,
                    args: Vec::new(),
                    kind: CallKind::New,
                },
                Ty::Any,
                loc,
            );
            fx.write_acc(block, v);
        }
        AnyCallNewShort(r_ctor, r_arg, _ic) => {
            let callee = fx.read_reg(r_ctor, block)?;
            let arg = fx.read_reg(r_arg, block)?;
            let v = fx.emit_val(
                block,
                Op::Call {
                    callee,
                    this: None,
                    args: vec![arg],
                    kind: CallKind::New,
                },
                Ty::Any,
                loc,
            );
            fx.write_acc(block, v);
        }
        AnyCallNewRange(r_ctor, r_start, argc, _ic) => {
            let callee = fx.read_reg(r_ctor, block)?;
            let args = fx.read_any_reg_range(r_start.0, argc.0, block)?;
            let v = fx.emit_val(
                block,
                Op::Call {
                    callee,
                    this: None,
                    args,
                    kind: CallKind::New,
                },
                Ty::Any,
                loc,
            );
            fx.write_acc(block, v);
        }
        AnyIsinstance(r_rhs, _ic) => {
            let lhs = fx.read_acc(block);
            let rhs = fx.read_reg(r_rhs, block)?;
            let v = fx.emit_val(
                block,
                Op::Compare {
                    op: CmpOp::InstanceOf,
                    lhs,
                    rhs,
                },
                Ty::Static(StaticTy::U1),
                loc,
            );
            fx.write_acc(block, v);
        }
    }

    Ok(())
}
