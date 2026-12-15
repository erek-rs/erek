//! `static_core` / ArkTS 1.2 (`Dialect::Static`) adapter onto
//! [`erek_ir::ssa_build::build_raw_cfg`] (`#66`).
//!
//! Synchronizes `may_throw_ir()` 1-for-1 with the lifted `erek_ir::Op::effects().may_throw`
//! predicate and slices `id_shift` call operands to the callee's active `Proto`
//! argument count when computing handler-liveness pre-write splits (`R2-C1`).

use erek_abc::isa::{StaticBytecode, StaticBytecodeFlags, StaticEntityKind};
use erek_abc::model::StaticMethodEntities;
use erek_abc::{StaticEntityRef, TryBlock};
pub(crate) use erek_ir::ssa_build::RawCfg;
use erek_ir::ssa_build::{
    CfgError, CfgInsn, InsnControl, RawCatch, RawTryBlock, RegOrAcc, build_raw_cfg,
};

use super::StaticTable;
use crate::lift::LiftError;

/// Per-method entity & frame context supplied to [`StaticCfgInsn`] for exact
/// `id_shift` call-register liveness inside `try` regions.
pub(crate) struct StaticCfgCtx<'a> {
    pub(crate) entities: &'a StaticMethodEntities,
    pub(crate) table: &'a StaticTable,
    pub(crate) frame_limit: u16,
}

impl StaticCfgCtx<'_> {
    /// Resolve the active total register/acc argument count (`N`) for a
    /// `MethodId`-targeted call or `initobj*` instruction (`None` on unresolved
    /// or forensic `ExternalMethod` fallbacks without a `Proto`).
    fn active_call_arity(&self, raw_id: u32, is_initobj: bool, is_virt: bool) -> Option<usize> {
        let eref = self
            .entities
            .get(&(StaticEntityKind::MethodId, raw_id))
            .copied()?;
        match eref {
            StaticEntityRef::Method(midx) => {
                let info = self.table.method_infos.get(midx.index())?;
                if !info.has_proto {
                    return None;
                }
                let has_receiver = is_virt || (!is_initobj && !info.is_static);
                Some(info.explicit_arity + usize::from(has_receiver))
            }
            StaticEntityRef::ExternalMethod {
                class,
                name,
                source_offset,
            } => {
                let fid = self
                    .table
                    .forensic_methods
                    .get(&(class, name, source_offset))
                    .copied()?;
                let info = self.table.method_infos.get(fid.index())?;
                if !info.has_proto {
                    return None;
                }
                let has_receiver = is_virt || (!is_initobj && !info.is_static);
                Some(info.explicit_arity + usize::from(has_receiver))
            }
            _ => None,
        }
    }
}

/// Zero-allocation [`CfgInsn`] wrapper over a decoded [`StaticBytecode`].
pub(crate) struct StaticCfgInsn<'a> {
    pub(crate) bc: &'a StaticBytecode,
    pub(crate) ctx: Option<&'a StaticCfgCtx<'a>>,
    pub(crate) force_split_after: bool,
    pub(crate) insns_len: usize,
}

impl CfgInsn for StaticCfgInsn<'_> {
    fn control(&self, pc: usize) -> InsnControl {
        use StaticBytecode::*;
        match self.bc {
            Jmp(l) => InsnControl::Jump {
                target: l.0 as usize,
                conditional: false,
            },
            JeqObj(_, l)
            | JneObj(_, l)
            | JeqzObj(l)
            | JnezObj(l)
            | Jeqz(l)
            | Jnez(l)
            | Jltz(l)
            | Jgtz(l)
            | Jlez(l)
            | Jgez(l)
            | Jeq(_, l)
            | Jne(_, l)
            | Jlt(_, l)
            | Jgt(_, l)
            | Jle(_, l)
            | Jge(_, l) => InsnControl::Jump {
                target: l.0 as usize,
                conditional: true,
            },
            Return | ReturnWide | ReturnObj | ReturnVoid | Throw(_) => InsnControl::Terminal,
            _ => {
                // Force `pc + 1` to be an exact basic-block leader at `try_start`
                // and `try_end` boundaries even when preceding/trailing instructions
                // (`lda.str`, `lda.const`, `lda.type`, `isinstance`, `ets.typeof`)
                // map to non-throwing IR ops while carrying non-`X_NONE` static ISA
                // exception masks in `ark_verifier`.
                if self.force_split_after && pc + 1 < self.insns_len {
                    InsnControl::Jump {
                        target: pc + 1,
                        conditional: false,
                    }
                } else {
                    InsnControl::Fallthrough
                }
            }
        }
    }

    #[inline]
    fn may_throw_ir(&self) -> bool {
        static_may_throw_ir(self.bc)
    }

    fn for_each_loc_read<F: FnMut(RegOrAcc)>(&self, mut f: F) {
        if self.bc.has_flag(StaticBytecodeFlags::ACC_READ) {
            f(RegOrAcc::Acc);
        }
        for_each_static_reg_read(self.bc, self.ctx, |r| f(RegOrAcc::Reg(r)));
    }

    fn for_each_loc_write<F: FnMut(RegOrAcc)>(&self, mut f: F) {
        if self.bc.has_flag(StaticBytecodeFlags::ACC_WRITE)
            || matches!(
                self.bc,
                StaticBytecode::Checkcast(_) | StaticBytecode::CheckcastNonnull(_)
            )
        {
            f(RegOrAcc::Acc);
        }
        if let Some(r) = static_reg_written(self.bc) {
            f(RegOrAcc::Reg(r));
        }
    }
}

/// Build a [`RawCfg`] from decoded [`StaticBytecode`] instructions and `try_blocks`.
pub(crate) fn build_static_cfg(
    bytecodes: &[StaticBytecode],
    entities: &StaticMethodEntities,
    table: &StaticTable,
    frame_limit: u16,
    try_blocks: &[TryBlock],
) -> Result<RawCfg, LiftError> {
    if bytecodes.is_empty() {
        return Err(LiftError::EmptyBytecode);
    }
    let n = bytecodes.len();
    let mut split_after = if try_blocks.is_empty() {
        Vec::new()
    } else {
        let mut flags = vec![false; n];
        for tb in try_blocks {
            let try_start = tb.start as usize;
            if 0 < try_start && try_start < n {
                flags[try_start - 1] = true;
            }
            if let Some(try_end) = try_start.checked_add(tb.len as usize)
                && 0 < try_end
                && try_end < n
            {
                flags[try_end - 1] = true;
            }
        }
        flags
    };
    let ctx = (!try_blocks.is_empty()).then_some(StaticCfgCtx {
        entities,
        table,
        frame_limit,
    });
    let cfg_insns: Vec<StaticCfgInsn<'_>> = bytecodes
        .iter()
        .enumerate()
        .map(|(pc, bc)| StaticCfgInsn {
            bc,
            ctx: ctx.as_ref(),
            force_split_after: split_after.get(pc).copied().unwrap_or(false),
            insns_len: n,
        })
        .collect();
    split_after.clear();
    let raw_tries: Vec<RawTryBlock> = try_blocks
        .iter()
        .map(|tb| RawTryBlock {
            start: tb.start,
            len: tb.len,
            catches: tb
                .catches
                .iter()
                .map(|c| RawCatch {
                    handler: c.handler,
                    len: Some(c.len),
                })
                .collect(),
        })
        .collect();

    build_raw_cfg(&cfg_insns, &raw_tries).map_err(|err| match err {
        CfgError::EmptyBytecode => LiftError::EmptyBytecode,
        CfgError::JumpTargetOutOfBounds { pc, target, len } => {
            LiftError::JumpTargetOutOfBounds { pc, target, len }
        }
        CfgError::FallthroughOutOfBounds { pc, len } => {
            LiftError::FallthroughOutOfBounds { pc, len }
        }
        CfgError::TryRangeOutOfBounds {
            start,
            len,
            bytecode_len,
        } => LiftError::TryRangeOutOfBounds {
            start,
            len,
            bytecode_len,
        },
        CfgError::CatchRangeOutOfBounds {
            handler,
            len,
            bytecode_len,
        } => LiftError::CatchRangeOutOfBounds {
            handler,
            len: len.unwrap_or(0),
            bytecode_len,
        },
    })
}

/// Exact 1-for-1 predicate matching whether translating `bc` emits at least one
/// [`erek_ir::Op`] whose [`erek_ir::Op::effects`] has `may_throw == true`.
///
/// Notable synchronizations with `erek-ir/src/effects.rs`:
/// - `LdaStr`, `LdaConst` (`AllocArray` has `may_throw == false`), `LdaType`
///   (`LoadType`), `Isinstance` (`StaticInstanceOf`), `EtsTypeof` (`EtsTypeOf`),
///   and floating-point `Fdiv*` / `Fmod*` emit non-throwing IR ops (`false`).
/// - Integer `Div*` / `Divu*` / `Mod*` / `Modu*`, `Checkcast*`, `EtsNullcheck`,
///   `Newobj`, `Initobj*`, `Newarr`, `Lenarr`, field/array loads & stores,
///   static/virtual/ETS/dynamic calls, `Throw`, `EtsAsync*` (including
///   `EtsAsyncDispatch`), and `0xeb` `Any*` ops emit throwing IR ops (`true`).
pub(crate) const fn static_may_throw_ir(bc: &StaticBytecode) -> bool {
    use StaticBytecode::*;
    matches!(
        bc,
        // Integer division & remainder (`ArithmeticError` on zero divisor)
        Div2(_)
            | Div2Wide(_)
            | Mod2(_)
            | Mod2Wide(_)
            | Divi(_)
            | Modi(_)
            | Div(_, _)
            | Mod(_, _)
            | Div2v(_, _)
            | Div2vWide(_, _)
            | Mod2v(_, _)
            | Mod2vWide(_, _)
            | Diviv(_, _, _)
            | Modiv(_, _, _)
            | Divv(_, _)
            | Modv(_, _)
            | Divu2(_)
            | Divu2Wide(_)
            | Modu2(_)
            | Modu2Wide(_)
            | Divu2v(_, _)
            | Divu2vWide(_, _)
            | Modu2v(_, _)
            | Modu2vWide(_, _)
            // Typed array loads, stores, length & allocation
            | Ldarr8(_)
            | Ldarru8(_)
            | Ldarr16(_)
            | Ldarru16(_)
            | Ldarr(_)
            | LdarrWide(_)
            | Fldarr32(_)
            | FldarrWide(_)
            | LdarrObj(_)
            | Starr8(_, _)
            | Starr16(_, _)
            | Starr(_, _)
            | StarrWide(_, _)
            | Fstarr32(_, _)
            | FstarrWide(_, _)
            | StarrObj(_, _)
            | Lenarr(_)
            | Newarr(_, _, _)
            // Object allocation, `<ctor>` initialization & typed fields
            | Newobj(_, _)
            | InitobjShort(_, _, _)
            | Initobj(_, _, _, _, _)
            | InitobjRange(_, _)
            | Ldobj(_, _)
            | LdobjWide(_, _)
            | LdobjObj(_, _)
            | Stobj(_, _)
            | StobjWide(_, _)
            | StobjObj(_, _)
            | LdobjV(_, _, _)
            | LdobjVWide(_, _, _)
            | LdobjVObj(_, _, _)
            | StobjV(_, _, _)
            | StobjVWide(_, _, _)
            | StobjVObj(_, _, _)
            | Ldstatic(_)
            | LdstaticWide(_)
            | LdstaticObj(_)
            | Ststatic(_)
            | StstaticWide(_)
            | StstaticObj(_)
            // Exceptions, runtime casts & static/virtual calls
            | Throw(_)
            | Checkcast(_)
            | CheckcastNonnull(_)
            | CallShort(_, _, _)
            | Call(_, _, _, _, _)
            | CallRange(_, _)
            | CallAccShort(_, _, _)
            | CallAcc(_, _, _, _, _)
            | CallVirtShort(_, _, _)
            | CallVirt(_, _, _, _, _)
            | CallVirtRange(_, _)
            | CallVirtAccShort(_, _, _)
            | CallVirtAcc(_, _, _, _, _)
            // `0xff` ETS name-based & async coroutine ops
            | EtsLdobjName(_, _)
            | EtsLdobjNameWide(_, _)
            | EtsLdobjNameObj(_, _)
            | EtsStobjName(_, _)
            | EtsStobjNameWide(_, _)
            | EtsStobjNameObj(_, _)
            | EtsCallNameShort(_, _, _)
            | EtsCallName(_, _, _, _, _)
            | EtsCallNameRange(_, _)
            | EtsNullcheck
            | EtsAsyncAwait(_)
            | EtsAsyncDispatch
            | EtsAsyncUnpack(_)
            | EtsAsyncResolve(_)
            | EtsAsyncReject(_)
            // `0xeb` dynamic `any.*` interop ops
            | AnyLdbyname(_, _, _)
            | AnyLdbynameV(_, _, _, _)
            | AnyStbyname(_, _, _)
            | AnyStbynameV(_, _, _, _)
            | AnyLdbyidx(_, _)
            | AnyStbyidx(_, _, _)
            | AnyLdbyval(_, _, _)
            | AnyStbyval(_, _, _)
            | AnyCall0(_, _)
            | AnyCallShort(_, _, _)
            | AnyCallRange(_, _, _, _)
            | AnyCallThis0(_, _, _)
            | AnyCallThisShort(_, _, _, _)
            | AnyCallThisRange(_, _, _, _, _)
            | AnyCallNew0(_, _)
            | AnyCallNewShort(_, _, _)
            | AnyCallNewRange(_, _, _, _)
            | AnyIsinstance(_, _)
    )
}

/// Destination virtual register written by `bc`, if any.
const fn static_reg_written(bc: &StaticBytecode) -> Option<u16> {
    use StaticBytecode::*;
    match *bc {
        Mov(rd, _)
        | MovWide(rd, _)
        | MovObj(rd, _)
        | MovDyn(rd, _)
        | Movi(rd, _)
        | MoviWide(rd, _)
        | Fmovi(rd, _)
        | FmoviWide(rd, _)
        | MovNull(rd)
        | EtsMovnullvalue(rd)
        | Sta(rd)
        | StaWide(rd)
        | StaObj(rd)
        | StaDyn(rd)
        | LdaConst(rd, _)
        | Inci(rd, _)
        | Newarr(rd, _, _)
        | Newobj(rd, _)
        | LdobjV(rd, _, _)
        | LdobjVWide(rd, _, _)
        | LdobjVObj(rd, _, _)
        | AnyLdbynameV(rd, _, _, _)
        | Add2v(rd, _)
        | Add2vWide(rd, _)
        | Sub2v(rd, _)
        | Sub2vWide(rd, _)
        | Mul2v(rd, _)
        | Mul2vWide(rd, _)
        | Div2v(rd, _)
        | Div2vWide(rd, _)
        | Mod2v(rd, _)
        | Mod2vWide(rd, _)
        | Divu2v(rd, _)
        | Divu2vWide(rd, _)
        | Modu2v(rd, _)
        | Modu2vWide(rd, _)
        | Fadd2v(rd, _)
        | Fadd2vWide(rd, _)
        | Fsub2v(rd, _)
        | Fsub2vWide(rd, _)
        | Fmul2v(rd, _)
        | Fmul2vWide(rd, _)
        | Fdiv2v(rd, _)
        | Fdiv2vWide(rd, _)
        | Fmod2v(rd, _)
        | Fmod2vWide(rd, _)
        | And2v(rd, _)
        | And2vWide(rd, _)
        | Or2v(rd, _)
        | Or2vWide(rd, _)
        | Xor2v(rd, _)
        | Xor2vWide(rd, _)
        | Shl2v(rd, _)
        | Shl2vWide(rd, _)
        | Shr2v(rd, _)
        | Shr2vWide(rd, _)
        | Ashr2v(rd, _)
        | Ashr2vWide(rd, _)
        | Addiv(rd, _, _)
        | Subiv(rd, _, _)
        | Muliv(rd, _, _)
        | Diviv(rd, _, _)
        | Modiv(rd, _, _)
        | Andiv(rd, _, _)
        | Oriv(rd, _, _)
        | Xoriv(rd, _, _)
        | Shliv(rd, _, _)
        | Shriv(rd, _, _)
        | Ashriv(rd, _, _)
        | Addv(rd, _)
        | Subv(rd, _)
        | Mulv(rd, _)
        | Divv(rd, _)
        | Modv(rd, _)
        | Andv(rd, _)
        | Orv(rd, _)
        | Xorv(rd, _)
        | Shlv(rd, _)
        | Shrv(rd, _)
        | Ashrv(rd, _) => Some(rd.0),
        _ => None,
    }
}

/// Visit every virtual register read by `bc` (respecting `id_shift` active
/// argument counts when `ctx` is supplied).
fn for_each_static_reg_read<F: FnMut(u16)>(
    bc: &StaticBytecode,
    ctx: Option<&StaticCfgCtx<'_>>,
    mut f: F,
) {
    use StaticBytecode::*;
    let limit = ctx.map_or(u16::MAX as usize + 1, |c| c.frame_limit as usize);

    match *bc {
        // Destination-only or register-free instructions
        Nop
        | Movi(_, _)
        | MoviWide(_, _)
        | Fmovi(_, _)
        | FmoviWide(_, _)
        | MovNull(_)
        | EtsMovnullvalue(_)
        | Ldai(_)
        | LdaiWide(_)
        | Fldai(_)
        | FldaiWide(_)
        | LdaiDyn(_)
        | FldaiDyn(_)
        | LdaStr(_)
        | LdaConst(_, _)
        | LdaType(_)
        | LdaNull
        | EtsLdnullvalue
        | Sta(_)
        | StaWide(_)
        | StaObj(_)
        | StaDyn(_)
        | Jmp(_)
        | JeqzObj(_)
        | JnezObj(_)
        | Jeqz(_)
        | Jnez(_)
        | Jltz(_)
        | Jgtz(_)
        | Jlez(_)
        | Jgez(_)
        | Fneg
        | FnegWide
        | Neg
        | NegWide
        | Not
        | NotWide
        | Addi(_)
        | Subi(_)
        | Muli(_)
        | Divi(_)
        | Modi(_)
        | Andi(_)
        | Ori(_)
        | Xori(_)
        | Shli(_)
        | Shri(_)
        | Ashri(_)
        | Newobj(_, _)
        | Ldstatic(_)
        | LdstaticWide(_)
        | LdstaticObj(_)
        | Ststatic(_)
        | StstaticWide(_)
        | StstaticObj(_)
        | Return
        | ReturnWide
        | ReturnObj
        | ReturnVoid
        | Checkcast(_)
        | CheckcastNonnull(_)
        | Isinstance(_)
        | EtsIsnullvalue
        | EtsNullcheck
        | EtsAsyncDispatch
        | I32tof64
        | U32tof64
        | I64tof64
        | U64tof64
        | F64toi32
        | F64toi64
        | F64tou32
        | F64tou64
        | I32tou1
        | I64tou1
        | U32tou1
        | U64tou1
        | I32tof32
        | U32tof32
        | I64tof32
        | U64tof32
        | F32tof64
        | F32toi32
        | F32toi64
        | F32tou32
        | F32tou64
        | F64tof32
        | I32toi64
        | I32toi16
        | I32tou16
        | I32toi8
        | I32tou8
        | I64toi32
        | U32toi64
        | U32toi16
        | U32tou16
        | U32toi8
        | U32tou8
        | U64toi32
        | U64tou32 => {}

        // `(rd_out, rs_in)` — only `rs` is read
        Mov(_, rs)
        | MovWide(_, rs)
        | MovObj(_, rs)
        | MovDyn(_, rs)
        | Newarr(_, rs, _)
        | LdobjV(_, rs, _)
        | LdobjVWide(_, rs, _)
        | LdobjVObj(_, rs, _)
        | AnyLdbynameV(_, rs, _, _)
        | Add2v(_, rs)
        | Add2vWide(_, rs)
        | Sub2v(_, rs)
        | Sub2vWide(_, rs)
        | Mul2v(_, rs)
        | Mul2vWide(_, rs)
        | Div2v(_, rs)
        | Div2vWide(_, rs)
        | Mod2v(_, rs)
        | Mod2vWide(_, rs)
        | Divu2v(_, rs)
        | Divu2vWide(_, rs)
        | Modu2v(_, rs)
        | Modu2vWide(_, rs)
        | Fadd2v(_, rs)
        | Fadd2vWide(_, rs)
        | Fsub2v(_, rs)
        | Fsub2vWide(_, rs)
        | Fmul2v(_, rs)
        | Fmul2vWide(_, rs)
        | Fdiv2v(_, rs)
        | Fdiv2vWide(_, rs)
        | Fmod2v(_, rs)
        | Fmod2vWide(_, rs)
        | And2v(_, rs)
        | And2vWide(_, rs)
        | Or2v(_, rs)
        | Or2vWide(_, rs)
        | Xor2v(_, rs)
        | Xor2vWide(_, rs)
        | Shl2v(_, rs)
        | Shl2vWide(_, rs)
        | Shr2v(_, rs)
        | Shr2vWide(_, rs)
        | Ashr2v(_, rs)
        | Ashr2vWide(_, rs)
        | Addiv(_, rs, _)
        | Subiv(_, rs, _)
        | Muliv(_, rs, _)
        | Diviv(_, rs, _)
        | Modiv(_, rs, _)
        | Andiv(_, rs, _)
        | Oriv(_, rs, _)
        | Xoriv(_, rs, _)
        | Shliv(_, rs, _)
        | Shriv(_, rs, _)
        | Ashriv(_, rs, _) => f(rs.0),

        // Single register read (including `Inci` read-modify-write)
        Lda(r)
        | LdaWide(r)
        | LdaObj(r)
        | LdaDyn(r)
        | CmpWide(r)
        | Ucmp(r)
        | UcmpWide(r)
        | Fcmpl(r)
        | FcmplWide(r)
        | Fcmpg(r)
        | FcmpgWide(r)
        | JeqObj(r, _)
        | JneObj(r, _)
        | Jeq(r, _)
        | Jne(r, _)
        | Jlt(r, _)
        | Jgt(r, _)
        | Jle(r, _)
        | Jge(r, _)
        | Add2(r)
        | Add2Wide(r)
        | Sub2(r)
        | Sub2Wide(r)
        | Mul2(r)
        | Mul2Wide(r)
        | Div2(r)
        | Div2Wide(r)
        | Mod2(r)
        | Mod2Wide(r)
        | Divu2(r)
        | Divu2Wide(r)
        | Modu2(r)
        | Modu2Wide(r)
        | Fadd2(r)
        | Fadd2Wide(r)
        | Fsub2(r)
        | Fsub2Wide(r)
        | Fmul2(r)
        | Fmul2Wide(r)
        | Fdiv2(r)
        | Fdiv2Wide(r)
        | Fmod2(r)
        | Fmod2Wide(r)
        | And2(r)
        | And2Wide(r)
        | Or2(r)
        | Or2Wide(r)
        | Xor2(r)
        | Xor2Wide(r)
        | Shl2(r)
        | Shl2Wide(r)
        | Shr2(r)
        | Shr2Wide(r)
        | Ashr2(r)
        | Ashr2Wide(r)
        | Inci(r, _)
        | Ldarr8(r)
        | Ldarru8(r)
        | Ldarr16(r)
        | Ldarru16(r)
        | Ldarr(r)
        | LdarrWide(r)
        | Fldarr32(r)
        | FldarrWide(r)
        | LdarrObj(r)
        | Lenarr(r)
        | Ldobj(r, _)
        | LdobjWide(r, _)
        | LdobjObj(r, _)
        | Stobj(r, _)
        | StobjWide(r, _)
        | StobjObj(r, _)
        | Throw(r)
        | EtsLdobjName(r, _)
        | EtsLdobjNameWide(r, _)
        | EtsLdobjNameObj(r, _)
        | EtsStobjName(r, _)
        | EtsStobjNameWide(r, _)
        | EtsStobjNameObj(r, _)
        | EtsTypeof(r)
        | EtsIstrue(r)
        | EtsAsyncAwait(r)
        | EtsAsyncUnpack(r)
        | EtsAsyncResolve(r)
        | EtsAsyncReject(r)
        | AnyLdbyname(r, _, _)
        | AnyStbyname(r, _, _)
        | AnyLdbyidx(r, _)
        | AnyCall0(r, _)
        | AnyCallThis0(_, r, _)
        | AnyCallNew0(r, _)
        | AnyIsinstance(r, _) => f(r.0),

        // Two registers read (including `*v` in-place read-modify-write & `StobjV*`)
        Add(r1, r2)
        | Sub(r1, r2)
        | Mul(r1, r2)
        | Div(r1, r2)
        | Mod(r1, r2)
        | And(r1, r2)
        | Or(r1, r2)
        | Xor(r1, r2)
        | Shl(r1, r2)
        | Shr(r1, r2)
        | Ashr(r1, r2)
        | Addv(r1, r2)
        | Subv(r1, r2)
        | Mulv(r1, r2)
        | Divv(r1, r2)
        | Modv(r1, r2)
        | Andv(r1, r2)
        | Orv(r1, r2)
        | Xorv(r1, r2)
        | Shlv(r1, r2)
        | Shrv(r1, r2)
        | Ashrv(r1, r2)
        | Starr8(r1, r2)
        | Starr16(r1, r2)
        | Starr(r1, r2)
        | StarrWide(r1, r2)
        | Fstarr32(r1, r2)
        | FstarrWide(r1, r2)
        | StarrObj(r1, r2)
        | StobjV(r1, r2, _)
        | StobjVWide(r1, r2, _)
        | StobjVObj(r1, r2, _)
        | EtsEquals(r1, r2)
        | EtsStrictequals(r1, r2)
        | AnyStbynameV(r1, r2, _, _)
        | AnyStbyidx(r1, r2, _)
        | AnyLdbyval(r1, r2, _)
        | AnyStbyval(r1, r2, _)
        | AnyCallShort(r1, r2, _)
        | AnyCallThisShort(_, r1, r2, _)
        | AnyCallNewShort(r1, r2, _) => {
            f(r1.0);
            f(r2.0);
        }

        // Dynamic `any.call*.range`: receiver/callee `r1` + `[r2 .. r2 + argc)`
        AnyCallRange(r1, r2, argc, _)
        | AnyCallThisRange(_, r1, r2, argc, _)
        | AnyCallNewRange(r1, r2, argc, _) => {
            f(r1.0);
            if argc.0 > 0 {
                let n = usize::try_from(argc.0).unwrap_or(0);
                let max_n = limit.saturating_sub(r2.0 as usize).min(n);
                for off in 0..max_n {
                    f(r2.0 + off as u16);
                }
            }
        }

        // `id_shift` non-range 2-slot calls (`*.short`)
        InitobjShort(mid, r1, r2) => {
            let slots = [r1.0, r2.0];
            let n = ctx
                .and_then(|c| c.active_call_arity(mid.0, true, false))
                .unwrap_or(2)
                .min(2);
            for &r in &slots[..n] {
                f(r);
            }
        }
        CallShort(mid, r1, r2) => {
            let slots = [r1.0, r2.0];
            let n = ctx
                .and_then(|c| c.active_call_arity(mid.0, false, false))
                .unwrap_or(2)
                .min(2);
            for &r in &slots[..n] {
                f(r);
            }
        }
        CallVirtShort(mid, r1, r2) | EtsCallNameShort(mid, r1, r2) => {
            let slots = [r1.0, r2.0];
            let n = ctx
                .and_then(|c| c.active_call_arity(mid.0, false, true))
                .unwrap_or(2)
                .min(2);
            for &r in &slots[..n] {
                f(r);
            }
        }

        // `id_shift` non-range 4-slot calls
        Initobj(mid, r1, r2, r3, r4) => {
            let slots = [r1.0, r2.0, r3.0, r4.0];
            let n = ctx
                .and_then(|c| c.active_call_arity(mid.0, true, false))
                .unwrap_or(4)
                .min(4);
            for &r in &slots[..n] {
                f(r);
            }
        }
        Call(mid, r1, r2, r3, r4) => {
            let slots = [r1.0, r2.0, r3.0, r4.0];
            let n = ctx
                .and_then(|c| c.active_call_arity(mid.0, false, false))
                .unwrap_or(4)
                .min(4);
            for &r in &slots[..n] {
                f(r);
            }
        }
        CallVirt(mid, r1, r2, r3, r4) | EtsCallName(mid, r1, r2, r3, r4) => {
            let slots = [r1.0, r2.0, r3.0, r4.0];
            let n = ctx
                .and_then(|c| c.active_call_arity(mid.0, false, true))
                .unwrap_or(4)
                .min(4);
            for &r in &slots[..n] {
                f(r);
            }
        }

        // `id_shift` accumulator-splicing calls (`N - 1` register slots)
        CallAccShort(mid, r1, _) => {
            let n = ctx
                .and_then(|c| c.active_call_arity(mid.0, false, false))
                .map_or(1, |total| total.saturating_sub(1).min(1));
            if n == 1 {
                f(r1.0);
            }
        }
        CallVirtAccShort(mid, r1, _) => {
            let n = ctx
                .and_then(|c| c.active_call_arity(mid.0, false, true))
                .map_or(1, |total| total.saturating_sub(1).min(1));
            if n == 1 {
                f(r1.0);
            }
        }
        CallAcc(mid, r1, r2, r3, _) => {
            let slots = [r1.0, r2.0, r3.0];
            let n = ctx
                .and_then(|c| c.active_call_arity(mid.0, false, false))
                .map_or(3, |total| total.saturating_sub(1).min(3));
            for &r in &slots[..n] {
                f(r);
            }
        }
        CallVirtAcc(mid, r1, r2, r3, _) => {
            let slots = [r1.0, r2.0, r3.0];
            let n = ctx
                .and_then(|c| c.active_call_arity(mid.0, false, true))
                .map_or(3, |total| total.saturating_sub(1).min(3));
            for &r in &slots[..n] {
                f(r);
            }
        }

        // `Proto`-sized range calls (`[r_start .. r_start + N)`, or up to
        // `frame_limit` on forensic `ExternalMethod` stubs without a `Proto`)
        InitobjRange(mid, r_start) => {
            let rem = limit.saturating_sub(r_start.0 as usize);
            let max_n = ctx
                .and_then(|c| c.active_call_arity(mid.0, true, false))
                .map_or(rem, |n| rem.min(n));
            for off in 0..max_n {
                f(r_start.0 + off as u16);
            }
        }
        CallRange(mid, r_start) => {
            let rem = limit.saturating_sub(r_start.0 as usize);
            let max_n = ctx
                .and_then(|c| c.active_call_arity(mid.0, false, false))
                .map_or(rem, |n| rem.min(n));
            for off in 0..max_n {
                f(r_start.0 + off as u16);
            }
        }
        CallVirtRange(mid, r_start) | EtsCallNameRange(mid, r_start) => {
            let rem = limit.saturating_sub(r_start.0 as usize);
            let max_n = ctx
                .and_then(|c| c.active_call_arity(mid.0, false, true))
                .map_or(rem, |n| rem.min(n));
            for off in 0..max_n {
                f(r_start.0 + off as u16);
            }
        }
    }
}
