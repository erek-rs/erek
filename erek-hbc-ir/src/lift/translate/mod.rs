//! Per-function bytecode-to-SSA translation driver (`ADR-26` §2, `#110`, `#111`).
//!
//! Coordinates CFG partitioning (`cfg`), `FrameAbi::HERMES_DEFAULT` parameter
//! allocation, `try`-protected `commit_bb` post-throw write isolation (`R2-D1`),
//! iterative Braun SSA construction, deferred V1 `ShapeId` slot resolution across
//! loop-header `Phi`s, post-SSA micro-diamond expansion (`diamond`), exceptional-edge
//! pruning, dead-block sweeping, and `DebugData` attachment.

mod arith_cmp;
mod calls_builtins;
mod class_private;
mod iter_coro;
mod prop_env;

use std::collections::{BTreeSet, HashMap, HashSet};

use erek_hbc::isa::{HbcOp, Label, Reg, ShapeId};
use erek_hbc::{HbcFile, HbcFunction, SldValue};
use erek_ir::ssa_build::{
    IrArenas, RawBlock, RegOrAcc, SsaBuilder, compute_lexical_augmented_idom, emit_inst,
    prune_non_throwing_exceptional_edges, shrink_function_data, sweep_dead_blocks,
};
use erek_ir::{
    Block, BlockId, BytecodeSpan, CallKind, Catch, Const, ConstId, ConstView, Dialect, Edge,
    EdgeKind, EnvBase, FrameAbi, FuncId, FuncRole, FunctionData, FunctionKind, InstId, Loc,
    Modifiers, Op, OwnStoreKind, TryRegion, Ty, Value, ValueDef, ValueId,
};

use crate::lift::backend::{HbcLiftBackend, emit_val_inst};
use crate::lift::cfg::{FuncBytecodeFacts, build_hbc_cfg};
use crate::lift::debug::FuncDebugCtx;
use crate::lift::diamond::{PendingDiamond, expand_pending_diamonds};
use crate::lift::error::LiftError;
use crate::lift::prescan::ModulePreScan;
use crate::lift::{LiftDiagnostic, LiftDiagnosticKind, LiftOptions};

/// Deferred V1 `PutOwnBySlotIdx` / `GetOwnBySlotIdx` emitted while `obj_val`
/// referenced an unsealed loop-header `Op::Phi`, resolved once all blocks seal.
pub(super) struct DeferredSlotOp {
    pub(super) inst_id: InstId,
    pub(super) obj_val: ValueId,
    pub(super) slot_idx: u32,
    pub(super) val_opt: Option<ValueId>,
}

/// Result of resolving an object SSA value's uniform V1 [`ShapeId`] across `Mov` and `Phi` defs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ResolvedObjShape {
    /// Uniform [`ShapeId`] shared by all reaching definitions, if known.
    pub(super) shape_id: Option<ShapeId>,
    /// `true` when traversal encountered an empty (unsealed loop-header) `Op::Phi`
    /// that must be revisited after all blocks seal.
    pub(super) saw_unsealed_phi: bool,
}

/// Per-function translation state shared across domain opcode translators.
pub(super) struct FnLiftCtx<'a, B: HbcLiftBackend> {
    pub(super) file: &'a HbcFile,
    pub(super) func: &'a HbcFunction,
    pub(super) func_id: FuncId,
    pub(super) capture_bytecode_spans: bool,
    pub(super) prescan: &'a ModulePreScan,
    pub(super) facts: FuncBytecodeFacts,
    pub(super) dbg_ctx: FuncDebugCtx<'a>,
    pub(super) backend: &'a mut B,
    pub(super) fd: FunctionData,
    pub(super) ssa: SsaBuilder,
    pub(super) block_map: Vec<BlockId>,
    pub(super) out_block_map: Vec<BlockId>,
    pub(super) handler_exc_params: HashMap<BlockId, ValueId>,
    pub(super) entry_env: Option<ValueId>,
    pub(super) dummy_gen_obj: Option<ValueId>,
    pub(super) outer_scope_names_cid: Option<ConstId>,
    pub(super) global_obj_vals: HashSet<ValueId>,
    pub(super) constructed_new_vals: HashSet<ValueId>,
    pub(super) spawn_async_closures: HashSet<ValueId>,
    pub(super) async_wrapper_closures: HashSet<ValueId>,
    pub(super) fresh_plain_objects: HashMap<ValueId, InstId>,
    pub(super) null_proto_key_sets: HashMap<ValueId, Vec<prop_env::TrackedExclKey>>,
    pub(super) obj_shapes: HashMap<ValueId, ShapeId>,
    pub(super) shape_key_cache: HashMap<ShapeId, Vec<SldValue>>,
    pub(super) deferred_slot_ops: Vec<DeferredSlotOp>,
    pub(super) closure_envs: HashMap<ValueId, ValueId>,
    pub(super) pending_diamonds: Vec<PendingDiamond>,
    pub(super) cur_raw_bi: usize,
    pub(super) cur_pc: usize,
    pub(super) cur_bb: BlockId,
    pub(super) write_bb: BlockId,
    pub(super) cur_loc: Option<Loc>,
    pub(super) cur_span: Option<BytecodeSpan>,
}

impl<B: HbcLiftBackend> FnLiftCtx<'_, B> {
    /// Read the SSA value currently bound to virtual register `r` in `cur_bb`.
    #[inline]
    pub(super) fn read_reg(&mut self, r: Reg) -> ValueId {
        self.ssa.read_variable(
            RegOrAcc::Reg(r.0 as u16),
            self.cur_bb,
            self.backend.arenas_mut(),
        )
    }

    /// Bind virtual register `r` to `val` in `write_bb` (`commit_bb` when at the
    /// end of a `try`-protected throwing block, else `cur_bb`).
    #[inline]
    pub(super) fn write_reg(&mut self, r: Reg, val: ValueId) {
        self.ssa
            .write_variable(RegOrAcc::Reg(r.0 as u16), self.write_bb, val);
    }

    /// Emit a void or value-producing `op` into `cur_bb` at `cur_loc`, recording
    /// `cur_span` when bytecode span provenance capture is enabled.
    #[inline]
    pub(super) fn emit(&mut self, op: Op) -> (InstId, Option<ValueId>) {
        let (iid, val) = emit_inst(self.backend.arenas_mut(), self.cur_bb, op, self.cur_loc);
        if let Some(span) = self.cur_span {
            self.backend.record_span(iid, span);
        }
        (iid, val)
    }

    /// Emit a value-producing `op` into `cur_bb` at `cur_loc`, recording `cur_span`
    /// when bytecode span provenance capture is enabled, and return `(InstId, ValueId)`.
    #[inline]
    pub(super) fn emit_with_val(&mut self, op: Op) -> (InstId, ValueId) {
        let (iid, val) = emit_val_inst(self.backend.arenas_mut(), self.cur_bb, op, self.cur_loc);
        if let Some(span) = self.cur_span {
            self.backend.record_span(iid, span);
        }
        (iid, val)
    }

    /// Emit a value-producing `op` into `cur_bb` at `cur_loc` and return its [`ValueId`].
    #[inline]
    pub(super) fn emit_val(&mut self, op: Op) -> ValueId {
        self.emit_with_val(op).1
    }

    /// Emit `Op::LoadConst(cid)` into `cur_bb` at `cur_loc`.
    #[inline]
    pub(super) fn emit_const_val(&mut self, cid: ConstId) -> ValueId {
        self.emit_val(Op::LoadConst(cid))
    }

    /// Invoke a synthesized pure-IR helper function (`CallKind::Direct`).
    pub(super) fn emit_helper_call(
        &mut self,
        helper_fid: FuncId,
        length: u16,
        args: Vec<ValueId>,
    ) -> ValueId {
        let def = self.emit_val(Op::DefineFunc {
            body: helper_fid,
            env: EnvBase::Current,
            captures: Vec::new(),
            length,
        });
        let cls = self.emit_val(Op::AllocClosure { func: def });
        self.emit_val(Op::Call {
            callee: cls,
            this: None,
            args,
            kind: CallKind::Direct,
        })
    }

    /// Emit a placeholder `Op::Mov` instruction in `cur_bb` to anchor a [`PendingDiamond`].
    pub(super) fn emit_diamond_marker(&mut self) -> (InstId, ValueId) {
        let undef_v = self
            .ssa
            .frame_initial(RegOrAcc::Reg(0), self.backend.arenas_mut());
        emit_val_inst(
            self.backend.arenas_mut(),
            self.cur_bb,
            Op::Mov { src: undef_v },
            self.cur_loc,
        )
    }

    /// Resolve an instruction [`Label`] to its IR basic block [`BlockId`].
    #[inline]
    pub(super) fn target_block(&self, lbl: Label) -> BlockId {
        let raw_bi = self.facts.raw_cfg.leader_to_block[&(lbl.0 as usize)];
        self.block_map[raw_bi]
    }

    /// Resolve the fallthrough [`BlockId`] (`cur_pc + 1`) of a conditional jump.
    #[inline]
    pub(super) fn fallthrough_block(&self) -> BlockId {
        let raw_bi = self.facts.raw_cfg.leader_to_block[&(self.cur_pc + 1)];
        self.block_map[raw_bi]
    }

    /// Drop tracked fresh-object / excluded-key-set state if `val` escapes.
    #[inline]
    pub(super) fn invalidate_tracked_obj(&mut self, val: ValueId) {
        self.fresh_plain_objects.remove(&val);
        self.null_proto_key_sets.remove(&val);
    }

    /// Decode and cache the `num_props` keys of V1 `shape_id`.
    pub(super) fn shape_keys(&mut self, shape_id: ShapeId) -> Result<&[SldValue], LiftError> {
        if !self.shape_key_cache.contains_key(&shape_id) {
            let keys = self.file.decode_v1_shape_keys(shape_id).map_err(|e| {
                LiftError::InvalidSldLiteral {
                    func_id: self.func.id,
                    pc: self.cur_pc,
                    detail: e.to_string(),
                }
            })?;
            self.shape_key_cache.insert(shape_id, keys);
        }
        Ok(&self.shape_key_cache[&shape_id])
    }

    /// Resolve the uniform V1 [`ShapeId`] of `root` across `Mov` and SSA `Phi`
    /// definitions using an explicit iterative workstack (zero recursion).
    pub(super) fn resolve_obj_shape(&mut self, root: ValueId) -> ResolvedObjShape {
        if let Some(&sid) = self.obj_shapes.get(&root) {
            return ResolvedObjShape {
                shape_id: Some(sid),
                saw_unsealed_phi: false,
            };
        }
        let mut agreed: Option<ShapeId> = None;
        let mut visited: HashSet<ValueId> = HashSet::new();
        let mut stack: Vec<ValueId> = vec![root];
        visited.insert(root);

        while let Some(cur) = stack.pop() {
            if let Some(&sid) = self.obj_shapes.get(&cur) {
                match agreed {
                    None => agreed = Some(sid),
                    Some(prev) if prev == sid => {}
                    Some(_) => {
                        return ResolvedObjShape {
                            shape_id: None,
                            saw_unsealed_phi: false,
                        };
                    }
                }
                continue;
            }
            let Some(val_rec) = self.backend.arenas().values().get(cur.index()) else {
                return ResolvedObjShape {
                    shape_id: None,
                    saw_unsealed_phi: false,
                };
            };
            let ValueDef::Inst(iid) = val_rec.def else {
                return ResolvedObjShape {
                    shape_id: None,
                    saw_unsealed_phi: false,
                };
            };
            let Some(inst) = self.backend.arenas().insts().get(iid.index()) else {
                return ResolvedObjShape {
                    shape_id: None,
                    saw_unsealed_phi: false,
                };
            };
            match &inst.op {
                Op::Mov { src } => {
                    let s = *src;
                    if visited.insert(s) {
                        stack.push(s);
                    }
                }
                Op::Phi { entries } => {
                    if entries.is_empty() {
                        return ResolvedObjShape {
                            shape_id: None,
                            saw_unsealed_phi: true,
                        };
                    }
                    for entry in entries {
                        if visited.insert(entry.value) {
                            stack.push(entry.value);
                        }
                    }
                }
                _ => {
                    return ResolvedObjShape {
                        shape_id: None,
                        saw_unsealed_phi: false,
                    };
                }
            }
        }

        if let Some(sid) = agreed {
            self.obj_shapes.insert(root, sid);
        }
        ResolvedObjShape {
            shape_id: agreed,
            saw_unsealed_phi: false,
        }
    }

    /// Resolve the captured environment SSA [`ValueId`] of `closure` across `Mov` and `Phi`s.
    pub(super) fn resolve_closure_env(&mut self, root: ValueId) -> Option<ValueId> {
        if let Some(&ev) = self.closure_envs.get(&root) {
            return Some(ev);
        }
        let mut agreed: Option<ValueId> = None;
        let mut visited: HashSet<ValueId> = HashSet::new();
        let mut stack: Vec<ValueId> = vec![root];
        visited.insert(root);

        while let Some(cur) = stack.pop() {
            if let Some(&ev) = self.closure_envs.get(&cur) {
                match agreed {
                    None => agreed = Some(ev),
                    Some(prev) if prev == ev => {}
                    Some(_) => return None,
                }
                continue;
            }
            let val_rec = self.backend.arenas().values().get(cur.index())?;
            let ValueDef::Inst(iid) = val_rec.def else {
                return None;
            };
            let inst = self.backend.arenas().insts().get(iid.index())?;
            match &inst.op {
                Op::Mov { src } => {
                    let s = *src;
                    if visited.insert(s) {
                        stack.push(s);
                    }
                }
                Op::Phi { entries } if !entries.is_empty() => {
                    for entry in entries {
                        if visited.insert(entry.value) {
                            stack.push(entry.value);
                        }
                    }
                }
                _ => return None,
            }
        }

        if let Some(ev) = agreed {
            self.closure_envs.insert(root, ev);
        }
        agreed
    }
}

/// Unwrap a pre-scanned helper or CFG-allocated slot without panicking.
#[inline]
pub(super) fn require_invariant<T>(opt: Option<T>, context: &'static str) -> Result<T, LiftError> {
    opt.ok_or(LiftError::ArenaOverflow { context })
}

/// Per-function lift result combining the verified [`FunctionData`] and any
/// non-fatal forensic [`LiftDiagnostic`]s.
pub(crate) struct LiftedFunction {
    pub fd: FunctionData,
    pub diagnostics: Vec<LiftDiagnostic>,
}

/// Lift one [`HbcFunction`] (`func_idx`) into a verified [`FunctionData`].
pub(crate) fn lift_function<B: HbcLiftBackend>(
    file: &HbcFile,
    func_idx: usize,
    prescan: &ModulePreScan,
    backend: &mut B,
    options: LiftOptions,
) -> Result<LiftedFunction, LiftError> {
    let func_id = FuncId::new(func_idx as u32);
    let func = &file.functions[func_idx];
    let mut diagnostics = Vec::new();
    let fn_name = match backend.base().sym_of_str_id(func.name_id) {
        Ok(sym) => sym,
        Err(_) if options.forensic => {
            diagnostics.push(LiftDiagnostic {
                func: func_id,
                function_offset: func.offset,
                kind: LiftDiagnosticKind::InvalidFunctionNameRecovered {
                    hbc_func_id: func.id.0,
                    raw_name_id: func.name_id.0,
                },
            });
            backend.intern_str(&format!("fn{}", func.id.0))
        }
        Err(err) => return Err(err),
    };
    let kind = prescan.func_kinds[func_idx];
    let class_id = prescan.func_classes[func_idx];
    let has_coro_semantics = matches!(kind, FunctionKind::Generator | FunctionKind::Async);
    let is_async_fn = kind == FunctionKind::Async;
    let source_code = prescan.func_sources[func_idx]
        .and_then(|sid| backend.base().source_text_arcs.get(&sid).cloned());

    // Hermes V1 (`v98`–`v99`) legitimately emits 0-byte function headers
    // (`instructions.is_empty()`, `forensic_unlinked.is_none()`, `bytecode_size_in_bytes == 0`,
    // `exception_handlers.is_empty()`) for implicit default base-class constructors
    // (`class C {}`) and dead `-O` stubs. Handle them BEFORE forensic empty-body
    // degradation so legitimate V1 constructors preserve their `new.target` `TypeError`
    // guard and emit zero spurious `EmptyOrUnlinkedBodyStubbed` diagnostics.
    if file.version.is_v1()
        && func.instructions.is_empty()
        && func.forensic_unlinked.is_none()
        && func.bytecode_size_in_bytes == 0
        && func.exception_handlers.is_empty()
    {
        if func.param_count_incl_this > u32::from(u16::MAX) {
            return Err(LiftError::ParamCountOverflow {
                func_id: func.id,
                count: func.param_count_incl_this,
            });
        }
        let dbg_ctx = FuncDebugCtx::new(
            file,
            func,
            prescan.cjs_filenames[func_idx],
            source_code,
            false,
        );
        let fd = lift_empty_stub_function(
            file,
            func_idx,
            func,
            fn_name,
            kind,
            class_id,
            dbg_ctx,
            backend,
            options.retain_tail_capacity,
        );
        return Ok(LiftedFunction { fd, diagnostics });
    }

    // Forensic recovery mode (`options.forensic`): degrade any genuinely empty or unlinked
    // `HbcFunction` body (`func.instructions.is_empty()`, including
    // `func.forensic_unlinked.is_some()`) into a verified 1-block `return undefined`
    // stub without mutating `HbcFile`, ignoring `exception_handlers` and `debug_offsets`.
    if options.forensic && func.instructions.is_empty() {
        if func.param_count_incl_this > u32::from(u16::MAX) {
            return Err(LiftError::ParamCountOverflow {
                func_id: func.id,
                count: func.param_count_incl_this,
            });
        }
        let dbg_ctx = FuncDebugCtx::new(
            file,
            func,
            prescan.cjs_filenames[func_idx],
            source_code,
            true,
        );
        let fd = lift_forensic_return_undefined_stub(
            file,
            func_idx,
            func,
            fn_name,
            kind,
            class_id,
            dbg_ctx,
            backend,
            options.retain_tail_capacity,
        );
        diagnostics.push(LiftDiagnostic {
            func: func_id,
            function_offset: func.offset,
            kind: LiftDiagnosticKind::EmptyOrUnlinkedBodyStubbed {
                hbc_func_id: func.id.0,
            },
        });
        return Ok(LiftedFunction { fd, diagnostics });
    }

    let dbg_ctx = FuncDebugCtx::new(
        file,
        func,
        prescan.cjs_filenames[func_idx],
        source_code,
        false,
    );

    let facts = build_hbc_cfg(
        file,
        func,
        has_coro_semantics,
        is_async_fn,
        options.forensic,
    )?;
    if options.forensic && facts.dropped_exception_handlers > 0 {
        diagnostics.push(LiftDiagnostic {
            func: func_id,
            function_offset: func.offset,
            kind: LiftDiagnosticKind::InvalidExceptionHandlersFiltered {
                hbc_func_id: func.id.0,
                dropped_count: facts.dropped_exception_handlers,
            },
        });
    }

    let mut fd = FunctionData::with_dialect(class_id, fn_name, kind, Dialect::DynamicEcma);
    fd.frame_abi = FrameAbi::HERMES_DEFAULT;
    if func.flags.strict_mode {
        fd.modifiers |= Modifiers::STRICT;
    }
    if func_idx == file.header.global_code_index as usize {
        fd.role = FuncRole::ModuleInit;
    }

    let param_cnt = (func.param_count_incl_this as u16).max(1);
    fd.params.reserve(usize::from(param_cnt));
    for p_idx in 0..param_cnt {
        let vid = ValueId::new(backend.arenas().values().len() as u32);
        backend.arenas_mut().values_mut().push(Value {
            def: ValueDef::Param(p_idx),
            ty: Ty::Any,
        });
        fd.params.push(vid);
    }

    let block_base = backend.arenas().blocks().len();
    let num_raw_blocks = facts.raw_cfg.blocks.len();

    let mut pre_entry_bb: Option<BlockId> = None;
    if facts.needs_pre_entry {
        let bid = alloc_block(&mut fd, backend);
        pre_entry_bb = Some(bid);
    }

    let mut block_map = Vec::with_capacity(num_raw_blocks);
    let mut out_block_map = Vec::with_capacity(num_raw_blocks);
    for rb in &facts.raw_cfg.blocks {
        let ir_bb = alloc_block(&mut fd, backend);
        block_map.push(ir_bb);
        if needs_commit_block(func, &facts, rb) {
            let commit_bb = alloc_block(&mut fd, backend);
            out_block_map.push(commit_bb);
        } else {
            out_block_map.push(ir_bb);
        }
    }

    let total_initial_blocks = fd.blocks.len();
    wire_initial_block_preds(
        &facts,
        pre_entry_bb,
        &block_map,
        &out_block_map,
        backend.arenas_mut(),
    );

    let mut handler_exc_params: HashMap<BlockId, ValueId> = HashMap::new();
    build_try_regions(
        &facts,
        &block_map,
        &out_block_map,
        &mut fd,
        &mut handler_exc_params,
        backend,
    );

    let undef_cid = backend.base().common.undefined;
    let hole_cid = backend.base().common.hole;
    let mut ssa = SsaBuilder::with_blocks(undef_cid, hole_cid, block_base, total_initial_blocks);

    if !fd.try_regions.is_empty() {
        let idom_aug = compute_lexical_augmented_idom(&fd, backend.arenas().blocks(), block_base);
        let mut seen_handlers: BTreeSet<BlockId> = BTreeSet::new();
        for tr in &fd.try_regions {
            for c in &tr.catches {
                let h_bb = c.handler;
                if !seen_handlers.insert(h_bb) || !handler_exc_params.contains_key(&h_bb) {
                    continue;
                }
                if backend.arenas().blocks()[h_bb.index()].preds.is_empty()
                    && let Some(rel) = h_bb.index().checked_sub(block_base)
                    && let Some(dom_rel) = idom_aug.idom(rel)
                    && let Some(&dom_bb) = fd.blocks.get(dom_rel as usize)
                {
                    ssa.set_lexical_dom_pred(h_bb, dom_bb);
                }
            }
        }
    }

    let entry_bb = fd.blocks[0];
    ssa.seal_block(entry_bb, backend.arenas_mut());

    let prologue_loc = dbg_ctx.loc_for_offset(0);
    let entry_env = if facts.has_env_ops {
        Some(
            emit_val_inst(
                backend.arenas_mut(),
                entry_bb,
                Op::GetEnv {
                    env: EnvBase::Current,
                    level: 0,
                },
                prologue_loc,
            )
            .1,
        )
    } else {
        None
    };

    let dummy_gen_obj = if facts.coro_reg.is_some() && kind != FunctionKind::Async {
        let (_, fn_val) = emit_val_inst(
            backend.arenas_mut(),
            entry_bb,
            Op::LoadFunction,
            prologue_loc,
        );
        Some(
            emit_val_inst(
                backend.arenas_mut(),
                entry_bb,
                Op::CreateGenerator { func: fn_val },
                prologue_loc,
            )
            .1,
        )
    } else {
        None
    };

    if let Some(creg) = facts.coro_reg {
        let init_u = ssa.frame_initial(RegOrAcc::Reg(0), backend.arenas_mut());
        ssa.write_variable(creg, entry_bb, init_u);
    }

    if let Some(pre_bb) = pre_entry_bb {
        emit_inst(
            backend.arenas_mut(),
            pre_bb,
            Op::Branch { dest: block_map[0] },
            prologue_loc,
        );
        ssa.seal_lexical_dom_children(pre_bb, backend.arenas_mut());
        if backend.arenas().blocks()[block_map[0].index()]
            .preds
            .iter()
            .all(|e| e.from.index() <= pre_bb.index())
        {
            ssa.seal_block(block_map[0], backend.arenas_mut());
        }
    }

    let mut ctx = FnLiftCtx {
        file,
        func,
        func_id,
        capture_bytecode_spans: options.capture_bytecode_spans,
        prescan,
        facts,
        dbg_ctx,
        backend,
        fd,
        ssa,
        block_map,
        out_block_map,
        handler_exc_params,
        entry_env,
        dummy_gen_obj,
        outer_scope_names_cid: None,
        global_obj_vals: HashSet::new(),
        constructed_new_vals: HashSet::new(),
        spawn_async_closures: HashSet::new(),
        async_wrapper_closures: HashSet::new(),
        fresh_plain_objects: HashMap::new(),
        null_proto_key_sets: HashMap::new(),
        obj_shapes: HashMap::new(),
        shape_key_cache: HashMap::new(),
        deferred_slot_ops: Vec::new(),
        closure_envs: HashMap::new(),
        pending_diamonds: Vec::new(),
        cur_raw_bi: 0,
        cur_pc: 0,
        cur_bb: entry_bb,
        write_bb: entry_bb,
        cur_loc: None,
        cur_span: None,
    };

    for raw_bi in 0..num_raw_blocks {
        translate_raw_block(&mut ctx, raw_bi)?;
    }

    let all_initial_blocks = ctx.fd.blocks.clone();
    ctx.ssa
        .seal_remaining_blocks(&all_initial_blocks, ctx.backend.arenas_mut());

    if !ctx.deferred_slot_ops.is_empty() {
        patch_deferred_slot_ops(&mut ctx)?;
    }

    if !ctx.pending_diamonds.is_empty() {
        expand_pending_diamonds(&mut ctx.fd, &ctx.pending_diamonds, ctx.backend);
    }

    prune_non_throwing_exceptional_edges(
        &ctx.fd,
        ctx.backend.arenas_mut(),
        &mut ctx.ssa,
        block_base,
    );
    sweep_dead_blocks(&mut ctx.fd, ctx.backend.arenas_mut(), block_base);
    ctx.fd.frame_init_consts = std::mem::take(&mut ctx.ssa.frame_init_consts);
    ctx.ssa
        .finalize_function_data(ctx.backend.arenas_mut(), &mut ctx.fd);

    ctx.dbg_ctx
        .attach_to_function(&mut ctx.fd, ctx.outer_scope_names_cid, ctx.backend);

    if !options.retain_tail_capacity {
        shrink_function_data(&mut ctx.fd, ctx.backend.arenas_mut());
    }

    Ok(LiftedFunction {
        fd: ctx.fd,
        diagnostics,
    })
}

#[allow(
    clippy::too_many_arguments,
    reason = "direct scalar metadata for forensic empty/unlinked return-undefined stub functions"
)]
fn lift_forensic_return_undefined_stub<B: HbcLiftBackend>(
    file: &HbcFile,
    func_idx: usize,
    func: &HbcFunction,
    fn_name: erek_ir::Sym,
    kind: FunctionKind,
    class_id: erek_ir::ClassId,
    dbg_ctx: FuncDebugCtx<'_>,
    backend: &mut B,
    retain_tail_capacity: bool,
) -> FunctionData {
    let mut fd = FunctionData::with_dialect(class_id, fn_name, kind, Dialect::DynamicEcma);
    fd.frame_abi = FrameAbi::HERMES_DEFAULT;
    if func.flags.strict_mode {
        fd.modifiers |= Modifiers::STRICT;
    }
    if func_idx == file.header.global_code_index as usize {
        fd.role = FuncRole::ModuleInit;
    }
    let param_cnt = (func.param_count_incl_this as u16).max(1);
    fd.params.reserve(usize::from(param_cnt));
    for p_idx in 0..param_cnt {
        let vid = ValueId::new(backend.arenas().values().len() as u32);
        backend.arenas_mut().values_mut().push(Value {
            def: ValueDef::Param(p_idx),
            ty: Ty::Any,
        });
        fd.params.push(vid);
    }

    let undef_cid = backend.base().common.undefined;
    let entry_bb = alloc_block(&mut fd, backend);
    let (_, u_v) = emit_val_inst(
        backend.arenas_mut(),
        entry_bb,
        Op::LoadConst(undef_cid),
        None,
    );
    emit_inst(
        backend.arenas_mut(),
        entry_bb,
        Op::Return { value: Some(u_v) },
        None,
    );

    dbg_ctx.attach_to_function(&mut fd, None, backend);
    if !retain_tail_capacity {
        shrink_function_data(&mut fd, backend.arenas_mut());
    }
    fd
}

#[allow(
    clippy::too_many_arguments,
    reason = "direct scalar metadata for 0-byte V1 implicit base constructor / stub functions"
)]
fn lift_empty_stub_function<B: HbcLiftBackend>(
    file: &HbcFile,
    func_idx: usize,
    func: &HbcFunction,
    fn_name: erek_ir::Sym,
    kind: FunctionKind,
    class_id: erek_ir::ClassId,
    dbg_ctx: FuncDebugCtx<'_>,
    backend: &mut B,
    retain_tail_capacity: bool,
) -> FunctionData {
    let mut fd = FunctionData::with_dialect(class_id, fn_name, kind, Dialect::DynamicEcma);
    fd.frame_abi = FrameAbi::HERMES_DEFAULT;
    if func.flags.strict_mode {
        fd.modifiers |= Modifiers::STRICT;
    }
    if func_idx == file.header.global_code_index as usize {
        fd.role = FuncRole::ModuleInit;
    }
    let param_cnt = (func.param_count_incl_this as u16).max(1);
    fd.params.reserve(usize::from(param_cnt));
    for p_idx in 0..param_cnt {
        let vid = ValueId::new(backend.arenas().values().len() as u32);
        backend.arenas_mut().values_mut().push(Value {
            def: ValueDef::Param(p_idx),
            ty: Ty::Any,
        });
        fd.params.push(vid);
    }

    let loc = dbg_ctx.loc_for_offset(0);
    let undef_cid = backend.base().common.undefined;
    let wk = backend.base().wk;

    if kind == FunctionKind::Constructor {
        let entry_bb = alloc_block(&mut fd, backend);
        let throw_bb = alloc_block(&mut fd, backend);
        let ret_bb = alloc_block(&mut fd, backend);

        let (_, nt) = emit_val_inst(backend.arenas_mut(), entry_bb, Op::LoadNewTarget, loc);
        let (_, u_v) = emit_val_inst(
            backend.arenas_mut(),
            entry_bb,
            Op::LoadConst(undef_cid),
            loc,
        );
        let (_, is_call) = emit_val_inst(
            backend.arenas_mut(),
            entry_bb,
            Op::Compare {
                op: erek_ir::CmpOp::StrictEq,
                lhs: nt,
                rhs: u_v,
            },
            loc,
        );
        emit_inst(
            backend.arenas_mut(),
            entry_bb,
            Op::CondBranch {
                cond: is_call,
                true_dest: throw_bb,
                false_dest: ret_bb,
            },
            loc,
        );
        backend.arenas_mut().blocks_mut()[throw_bb.index()]
            .preds
            .push(Edge {
                from: entry_bb,
                kind: EdgeKind::Normal,
            });
        backend.arenas_mut().blocks_mut()[ret_bb.index()]
            .preds
            .push(Edge {
                from: entry_bb,
                kind: EdgeKind::Normal,
            });

        let msg_sym = backend.intern_str("Cannot call a class constructor without new");
        let msg_cid = backend.intern_const(Const::String(msg_sym));
        let (_, te_ctor) = emit_val_inst(
            backend.arenas_mut(),
            throw_bb,
            Op::TryGetGlobal {
                name: wk.type_error,
                default: None,
            },
            loc,
        );
        let (_, msg_v) = emit_val_inst(backend.arenas_mut(), throw_bb, Op::LoadConst(msg_cid), loc);
        let (_, err_v) = emit_val_inst(
            backend.arenas_mut(),
            throw_bb,
            Op::Call {
                callee: te_ctor,
                this: None,
                args: vec![msg_v],
                kind: CallKind::New,
            },
            loc,
        );
        emit_inst(
            backend.arenas_mut(),
            throw_bb,
            Op::Throw { value: err_v },
            loc,
        );
        emit_inst(backend.arenas_mut(), throw_bb, Op::Unreachable, loc);

        emit_inst(
            backend.arenas_mut(),
            ret_bb,
            Op::Return { value: Some(u_v) },
            loc,
        );
    } else {
        let entry_bb = alloc_block(&mut fd, backend);
        let (_, u_v) = emit_val_inst(
            backend.arenas_mut(),
            entry_bb,
            Op::LoadConst(undef_cid),
            loc,
        );
        emit_inst(
            backend.arenas_mut(),
            entry_bb,
            Op::Return { value: Some(u_v) },
            loc,
        );
    }

    dbg_ctx.attach_to_function(&mut fd, None, backend);
    if !retain_tail_capacity {
        shrink_function_data(&mut fd, backend.arenas_mut());
    }
    fd
}

fn patch_deferred_slot_ops<B: HbcLiftBackend>(ctx: &mut FnLiftCtx<'_, B>) -> Result<(), LiftError> {
    let deferred = std::mem::take(&mut ctx.deferred_slot_ops);
    for item in deferred {
        let Some(sid) = ctx.resolve_obj_shape(item.obj_val).shape_id else {
            continue;
        };
        let key_opt = ctx.shape_keys(sid)?.get(item.slot_idx as usize).copied();
        let Some(SldValue::String(str_id)) = key_opt else {
            // Only named string slots can be upgraded in-place without inserting
            // a constant-key `LoadConst` instruction into an already-terminated block;
            // non-string keys inside loop headers safely retain `__erek_slot_{idx}`.
            if let Some(kv) = key_opt
                && !matches!(kv, SldValue::PrivateName)
                && let Ok(cid) = ctx.backend.intern_sld_value(kv)
                && let Some(ConstView::String(sym)) = ctx.backend.get_const(cid)
            {
                rewrite_slot_inst_name(ctx, item.inst_id, item.obj_val, sym, item.val_opt);
            }
            continue;
        };
        let name = ctx.backend.base().sym_of_str_id(str_id)?;
        rewrite_slot_inst_name(ctx, item.inst_id, item.obj_val, name, item.val_opt);
    }
    Ok(())
}

fn rewrite_slot_inst_name<B: HbcLiftBackend>(
    ctx: &mut FnLiftCtx<'_, B>,
    inst_id: InstId,
    object: ValueId,
    name: erek_ir::Sym,
    val_opt: Option<ValueId>,
) {
    let inst = &mut ctx.backend.arenas_mut().insts_mut()[inst_id.index()];
    if let Some(value) = val_opt {
        inst.op = Op::StoreOwnPropName {
            object,
            name,
            value,
            kind: OwnStoreKind::OwnProp,
        };
    } else {
        inst.op = Op::LoadProp { object, name };
    }
}

fn alloc_block<B: HbcLiftBackend>(fd: &mut FunctionData, backend: &mut B) -> BlockId {
    let bid = BlockId::new(backend.arenas().blocks().len() as u32);
    backend.arenas_mut().blocks_mut().push(Block::default());
    fd.blocks.push(bid);
    bid
}

fn needs_commit_block(func: &HbcFunction, facts: &FuncBytecodeFacts, rb: &RawBlock) -> bool {
    if rb.catch_succs.is_empty() || rb.end <= rb.start {
        return false;
    }
    let last_pc = rb.end - 1;
    let last_op = &func.instructions[last_pc].op;
    if !facts.insn_may_throw[last_pc] || last_op.is_terminator() || rb.succs.len() != 1 {
        return false;
    }
    let mut writes_any = facts.save_gen_yield_reg[last_pc].is_some();
    if !writes_any {
        last_op.for_each_reg_write(|_| writes_any = true);
    }
    writes_any
}

fn wire_initial_block_preds<A: IrArenas>(
    facts: &FuncBytecodeFacts,
    pre_entry_bb: Option<BlockId>,
    block_map: &[BlockId],
    out_block_map: &[BlockId],
    arenas: &mut A,
) {
    let blocks = arenas.blocks_mut();
    if let Some(pre_bb) = pre_entry_bb {
        blocks[block_map[0].index()].preds.push(Edge {
            from: pre_bb,
            kind: EdgeKind::Normal,
        });
    }
    for (raw_bi, rb) in facts.raw_cfg.blocks.iter().enumerate() {
        let ir_bb = block_map[raw_bi];
        let out_bb = out_block_map[raw_bi];
        if out_bb != ir_bb {
            blocks[out_bb.index()].preds.push(Edge {
                from: ir_bb,
                kind: EdgeKind::Normal,
            });
        }
        for &succ_bi in &rb.succs {
            let edge = Edge {
                from: out_bb,
                kind: EdgeKind::Normal,
            };
            let preds = &mut blocks[block_map[succ_bi].index()].preds;
            if !preds.contains(&edge) {
                preds.push(edge);
            }
        }
        for &catch_bi in &rb.catch_succs {
            let edge = Edge {
                from: ir_bb,
                kind: EdgeKind::Exceptional,
            };
            let preds = &mut blocks[block_map[catch_bi].index()].preds;
            if !preds.contains(&edge) {
                preds.push(edge);
            }
        }
    }
}

fn build_try_regions<B: HbcLiftBackend>(
    facts: &FuncBytecodeFacts,
    block_map: &[BlockId],
    out_block_map: &[BlockId],
    fd: &mut FunctionData,
    handler_exc_params: &mut HashMap<BlockId, ValueId>,
    backend: &mut B,
) {
    for rtb in &facts.raw_try_blocks {
        let try_start = rtb.start as usize;
        let try_end = try_start.saturating_add(rtb.len as usize);
        let first_bi = facts.raw_cfg.blocks.partition_point(|b| b.end <= try_start);
        let end_bi = facts.raw_cfg.blocks.partition_point(|b| b.start < try_end);
        if first_bi >= end_bi {
            continue;
        }
        let mut protected = Vec::with_capacity((end_bi - first_bi) * 2);
        for bi in first_bi..end_bi {
            let ir_bb = block_map[bi];
            let out_bb = out_block_map[bi];
            protected.push(ir_bb);
            if out_bb != ir_bb {
                protected.push(out_bb);
            }
        }
        let mut catches = Vec::with_capacity(rtb.catches.len());
        for rc in &rtb.catches {
            let h_bi = facts.raw_cfg.leader_to_block[&(rc.handler as usize)];
            let h_bb = block_map[h_bi];
            let exc_val = *handler_exc_params.entry(h_bb).or_insert_with(|| {
                let vid = ValueId::new(backend.arenas().values().len() as u32);
                backend.arenas_mut().values_mut().push(Value {
                    def: ValueDef::ExceptionParam(h_bb),
                    ty: Ty::Any,
                });
                vid
            });
            catches.push(Catch {
                handler: h_bb,
                exception: exc_val,
                type_class: None,
            });
        }
        if let Some(prev_idx) = find_mergeable_try_region(&fd.try_regions, &protected, &catches) {
            let prev = &mut fd.try_regions[prev_idx].protected;
            for &b in &protected {
                if !prev.contains(&b) {
                    prev.push(b);
                }
            }
            prev.sort_unstable();
        } else {
            fd.try_regions.push(TryRegion { protected, catches });
        }
    }
}

fn find_mergeable_try_region(
    existing: &[TryRegion],
    protected: &[BlockId],
    catches: &[Catch],
) -> Option<usize> {
    if catches.iter().any(|c| protected.contains(&c.handler)) {
        return None;
    }
    for (prev_idx, prev) in existing.iter().enumerate() {
        if prev.catches != catches {
            continue;
        }
        if catches.iter().any(|c| prev.protected.contains(&c.handler)) {
            continue;
        }
        if existing[(prev_idx + 1)..]
            .iter()
            .any(|mid| protected.iter().any(|b| mid.protected.contains(b)))
        {
            continue;
        }
        let mut merged = prev.protected.clone();
        for &b in protected {
            if !merged.contains(&b) {
                merged.push(b);
            }
        }
        let laminar = existing
            .iter()
            .enumerate()
            .filter(|&(idx, _)| idx != prev_idx)
            .all(|(_, r)| {
                let any_shared = merged.iter().any(|b| r.protected.contains(b));
                !any_shared
                    || merged.iter().all(|b| r.protected.contains(b))
                    || r.protected.iter().all(|b| merged.contains(b))
            });
        if laminar {
            return Some(prev_idx);
        }
    }
    None
}

fn translate_raw_block<B: HbcLiftBackend>(
    ctx: &mut FnLiftCtx<'_, B>,
    raw_bi: usize,
) -> Result<(), LiftError> {
    let rb_start = ctx.facts.raw_cfg.blocks[raw_bi].start;
    let rb_end = ctx.facts.raw_cfg.blocks[raw_bi].end;
    let ir_bb = ctx.block_map[raw_bi];
    let out_bb = ctx.out_block_map[raw_bi];

    ctx.cur_raw_bi = raw_bi;
    ctx.cur_bb = ir_bb;
    if ctx.backend.arenas().blocks()[ir_bb.index()].preds.len() > 1 {
        ctx.fresh_plain_objects.clear();
        ctx.null_proto_key_sets.clear();
    }

    let func_id = ctx.func_id;
    let capture_spans = ctx.capture_bytecode_spans;
    for pc in rb_start..rb_end {
        ctx.cur_pc = pc;
        ctx.write_bb = if pc + 1 == rb_end { out_bb } else { ir_bb };
        let inst = &ctx.func.instructions[pc];
        ctx.cur_loc = ctx.dbg_ctx.loc_for_offset(inst.byte_offset);
        ctx.cur_span = capture_spans.then(|| {
            BytecodeSpan::new(
                func_id,
                inst.byte_offset,
                inst.byte_offset.saturating_add(u32::from(inst.byte_len)),
            )
        });
        translate_inst(ctx, &inst.op)?;
    }
    ctx.cur_span = None;

    if out_bb != ir_bb {
        let succ_bb = ctx.block_map[ctx.facts.raw_cfg.blocks[raw_bi].succs[0]];
        emit_inst(
            ctx.backend.arenas_mut(),
            ir_bb,
            Op::Branch { dest: out_bb },
            ctx.cur_loc,
        );
        ctx.ssa.seal_block(out_bb, ctx.backend.arenas_mut());
        emit_inst(
            ctx.backend.arenas_mut(),
            out_bb,
            Op::Branch { dest: succ_bb },
            ctx.cur_loc,
        );
        let rb = &ctx.facts.raw_cfg.blocks[raw_bi];
        ctx.ssa
            .seal_ready_successors(out_bb, rb, &ctx.block_map, ctx.backend.arenas_mut());
        ctx.ssa
            .seal_lexical_dom_children(ir_bb, ctx.backend.arenas_mut());
    } else {
        let ends_with_term = ctx.backend.arenas().blocks()[ir_bb.index()]
            .insts
            .last()
            .and_then(|&iid| ctx.backend.arenas().insts().get(iid.index()))
            .is_some_and(|i| i.op.is_terminator());
        if !ends_with_term {
            if let Some(&succ_bi) = ctx.facts.raw_cfg.blocks[raw_bi].succs.first() {
                let succ_bb = ctx.block_map[succ_bi];
                emit_inst(
                    ctx.backend.arenas_mut(),
                    ir_bb,
                    Op::Branch { dest: succ_bb },
                    ctx.cur_loc,
                );
            } else {
                emit_inst(
                    ctx.backend.arenas_mut(),
                    ir_bb,
                    Op::Unreachable,
                    ctx.cur_loc,
                );
            }
        }
        let rb = &ctx.facts.raw_cfg.blocks[raw_bi];
        ctx.ssa
            .seal_ready_successors(ir_bb, rb, &ctx.block_map, ctx.backend.arenas_mut());
    }

    Ok(())
}

/// Exhaustive 202-variant [`HbcOp`] dispatch (`139` Legacy + `63` V1) without a `_`
/// wildcard so adding any future ISA variant fails compilation immediately.
fn translate_inst<B: HbcLiftBackend>(
    ctx: &mut FnLiftCtx<'_, B>,
    op: &HbcOp,
) -> Result<(), LiftError> {
    match op {
        // ── Constants, frame/receiver loaders, compute, args & control (`arith_cmp`) ──
        HbcOp::Unreachable
        | HbcOp::Mov { .. }
        | HbcOp::Negate { .. }
        | HbcOp::Not { .. }
        | HbcOp::BitNot { .. }
        | HbcOp::TypeOf { .. }
        | HbcOp::TypeOfIs { .. }
        | HbcOp::Eq { .. }
        | HbcOp::StrictEq { .. }
        | HbcOp::Neq { .. }
        | HbcOp::StrictNeq { .. }
        | HbcOp::Less { .. }
        | HbcOp::LessEq { .. }
        | HbcOp::Greater { .. }
        | HbcOp::GreaterEq { .. }
        | HbcOp::Add { .. }
        | HbcOp::AddN { .. }
        | HbcOp::AddS { .. }
        | HbcOp::Mul { .. }
        | HbcOp::MulN { .. }
        | HbcOp::Div { .. }
        | HbcOp::DivN { .. }
        | HbcOp::Mod { .. }
        | HbcOp::Sub { .. }
        | HbcOp::SubN { .. }
        | HbcOp::LShift { .. }
        | HbcOp::RShift { .. }
        | HbcOp::URshift { .. }
        | HbcOp::BitAnd { .. }
        | HbcOp::BitXor { .. }
        | HbcOp::BitOr { .. }
        | HbcOp::Inc { .. }
        | HbcOp::Dec { .. }
        | HbcOp::InstanceOf { .. }
        | HbcOp::IsIn { .. }
        | HbcOp::GetNewTarget { .. }
        | HbcOp::Ret { .. }
        | HbcOp::Catch { .. }
        | HbcOp::Throw { .. }
        | HbcOp::ThrowIfEmpty { .. }
        | HbcOp::ThrowIfUndefined { .. }
        | HbcOp::Debugger
        | HbcOp::AsyncBreakCheck
        | HbcOp::ProfilePoint { .. }
        | HbcOp::LoadParam { .. }
        | HbcOp::LoadConstInt { .. }
        | HbcOp::LoadConstDouble { .. }
        | HbcOp::LoadConstBigInt { .. }
        | HbcOp::LoadConstString { .. }
        | HbcOp::LoadConstEmpty { .. }
        | HbcOp::LoadConstUndefined { .. }
        | HbcOp::LoadConstNull { .. }
        | HbcOp::LoadConstTrue { .. }
        | HbcOp::LoadConstFalse { .. }
        | HbcOp::LoadConstZero { .. }
        | HbcOp::CoerceThisNS { .. }
        | HbcOp::LoadThisNS { .. }
        | HbcOp::ToNumber { .. }
        | HbcOp::ToNumeric { .. }
        | HbcOp::ToInt32 { .. }
        | HbcOp::ToUint32 { .. }
        | HbcOp::ToPropertyKey { .. }
        | HbcOp::AddEmptyString { .. }
        | HbcOp::GetArgumentsPropByVal { .. }
        | HbcOp::GetArgumentsPropByValLoose { .. }
        | HbcOp::GetArgumentsPropByValStrict { .. }
        | HbcOp::GetArgumentsLength { .. }
        | HbcOp::ReifyArguments { .. }
        | HbcOp::ReifyArgumentsLoose { .. }
        | HbcOp::ReifyArgumentsStrict { .. }
        | HbcOp::CreateRegExp { .. }
        | HbcOp::SwitchImm { .. }
        | HbcOp::UIntSwitchImm { .. }
        | HbcOp::StringSwitchImm { .. }
        | HbcOp::Jmp { .. }
        | HbcOp::JmpTrue { .. }
        | HbcOp::JmpFalse { .. }
        | HbcOp::JmpUndefined { .. }
        | HbcOp::JmpTypeOfIs { .. }
        | HbcOp::JLess { .. }
        | HbcOp::JNotLess { .. }
        | HbcOp::JLessN { .. }
        | HbcOp::JNotLessN { .. }
        | HbcOp::JLessEqual { .. }
        | HbcOp::JNotLessEqual { .. }
        | HbcOp::JLessEqualN { .. }
        | HbcOp::JNotLessEqualN { .. }
        | HbcOp::JGreater { .. }
        | HbcOp::JNotGreater { .. }
        | HbcOp::JGreaterN { .. }
        | HbcOp::JNotGreaterN { .. }
        | HbcOp::JGreaterEqual { .. }
        | HbcOp::JNotGreaterEqual { .. }
        | HbcOp::JGreaterEqualN { .. }
        | HbcOp::JNotGreaterEqualN { .. }
        | HbcOp::JEqual { .. }
        | HbcOp::JNotEqual { .. }
        | HbcOp::JStrictEqual { .. }
        | HbcOp::JStrictNotEqual { .. } => arith_cmp::translate_arith_cmp(ctx, op),

        // ── Objects, shapes, FastArrays, properties, lexical envs & closures (`prop_env`) ──
        HbcOp::NewObjectWithBuffer { .. }
        | HbcOp::NewObjectWithBufferV98 { .. }
        | HbcOp::NewObjectWithBufferAndParent { .. }
        | HbcOp::NewTypedObjectWithBuffer { .. }
        | HbcOp::CacheNewObject { .. }
        | HbcOp::NewObject { .. }
        | HbcOp::NewObjectWithParent { .. }
        | HbcOp::NewArrayWithBuffer { .. }
        | HbcOp::NewArray { .. }
        | HbcOp::NewFastArray { .. }
        | HbcOp::FastArrayLength { .. }
        | HbcOp::FastArrayLoad { .. }
        | HbcOp::FastArrayStore { .. }
        | HbcOp::FastArrayPush { .. }
        | HbcOp::FastArrayAppend { .. }
        | HbcOp::GetEnvironment { .. }
        | HbcOp::GetParentEnvironment { .. }
        | HbcOp::GetEnvironmentV98 { .. }
        | HbcOp::GetClosureEnvironment { .. }
        | HbcOp::StoreToEnvironment { .. }
        | HbcOp::StoreNPToEnvironment { .. }
        | HbcOp::LoadFromEnvironment { .. }
        | HbcOp::GetGlobalObject { .. }
        | HbcOp::CreateEnvironment { .. }
        | HbcOp::CreateInnerEnvironment { .. }
        | HbcOp::CreateFunctionEnvironment { .. }
        | HbcOp::CreateTopLevelEnvironment { .. }
        | HbcOp::CreateEnvironmentV98 { .. }
        | HbcOp::DeclareGlobalVar { .. }
        | HbcOp::ThrowIfHasRestrictedGlobalProperty { .. }
        | HbcOp::LoadParentNoTraps { .. }
        | HbcOp::TypedLoadParent { .. }
        | HbcOp::GetById { .. }
        | HbcOp::GetByIdWithReceiver { .. }
        | HbcOp::TryGetById { .. }
        | HbcOp::PutById { .. }
        | HbcOp::PutByIdLoose { .. }
        | HbcOp::PutByIdStrict { .. }
        | HbcOp::TryPutById { .. }
        | HbcOp::TryPutByIdLoose { .. }
        | HbcOp::TryPutByIdStrict { .. }
        | HbcOp::PutOwnBySlotIdx { .. }
        | HbcOp::GetOwnBySlotIdx { .. }
        | HbcOp::PutNewOwnById { .. }
        | HbcOp::PutNewOwnNEById { .. }
        | HbcOp::DefineOwnById { .. }
        | HbcOp::PutOwnByIndex { .. }
        | HbcOp::DefineOwnByIndex { .. }
        | HbcOp::DefineOwnInDenseArray { .. }
        | HbcOp::PutOwnByVal { .. }
        | HbcOp::DefineOwnByVal { .. }
        | HbcOp::DelById { .. }
        | HbcOp::GetByIndex { .. }
        | HbcOp::GetByVal { .. }
        | HbcOp::GetByValWithReceiver { .. }
        | HbcOp::PutByVal { .. }
        | HbcOp::PutByValLoose { .. }
        | HbcOp::PutByValStrict { .. }
        | HbcOp::PutByValWithReceiver { .. }
        | HbcOp::DelByVal { .. }
        | HbcOp::DelByValV98 { .. }
        | HbcOp::PutOwnGetterSetterByVal { .. }
        | HbcOp::DefineOwnGetterSetterByVal { .. }
        | HbcOp::CreateClosure { .. }
        | HbcOp::CreateGeneratorClosure { .. }
        | HbcOp::CreateAsyncClosure { .. } => prop_env::translate_prop_env(ctx, op),

        // ── Calls, Metro `CallRequire`, `DirectEval` & `HermesBuiltin`s (`calls_builtins`) ──
        HbcOp::Call { .. }
        | HbcOp::Construct { .. }
        | HbcOp::Call1 { .. }
        | HbcOp::CallDirect { .. }
        | HbcOp::Call2 { .. }
        | HbcOp::Call3 { .. }
        | HbcOp::Call4 { .. }
        | HbcOp::CallRequire { .. }
        | HbcOp::CallBuiltin { .. }
        | HbcOp::GetBuiltinClosure { .. }
        | HbcOp::JmpBuiltinIs { .. }
        | HbcOp::JmpBuiltinIsNot { .. }
        | HbcOp::DirectEval { .. }
        | HbcOp::CreateThis { .. }
        | HbcOp::SelectObject { .. } => calls_builtins::translate_calls_builtins(ctx, op),

        // ── V1 ES6 classes, `super()` construction & `#private` fields (`class_private`) ──
        HbcOp::CreateBaseClass { .. }
        | HbcOp::CreateDerivedClass { .. }
        | HbcOp::CreateThisForNew { .. }
        | HbcOp::CreateThisForSuper { .. }
        | HbcOp::CallWithNewTarget { .. }
        | HbcOp::CallWithNewTargetLong { .. }
        | HbcOp::ThrowIfThisInitialized { .. }
        | HbcOp::CreatePrivateName { .. }
        | HbcOp::PrivateIsIn { .. }
        | HbcOp::AddOwnPrivateBySym { .. }
        | HbcOp::GetOwnPrivateBySym { .. }
        | HbcOp::PutOwnPrivateBySym { .. } => class_private::translate_class_private(ctx, op),

        // ── Iteration (`for..of`, `for..in`) & coroutines (`iter_coro`) ──
        HbcOp::GetPNameList { .. }
        | HbcOp::GetNextPName { .. }
        | HbcOp::StartGenerator
        | HbcOp::ResumeGenerator { .. }
        | HbcOp::CompleteGenerator
        | HbcOp::CreateGenerator { .. }
        | HbcOp::IteratorBegin { .. }
        | HbcOp::IteratorNext { .. }
        | HbcOp::IteratorClose { .. }
        | HbcOp::SaveGenerator { .. } => iter_coro::translate_iter_coro(ctx, op),
    }
}
