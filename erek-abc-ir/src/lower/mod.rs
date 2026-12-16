//! # `erek_abc_ir::lower` — lower converter: `erek_ir::Module` → `erek_abc::File` / `MethodBody`
//!
//! Format-aware lowering and container-preserving binary rewriting layer
//! (`ADR-03`, `ADR-04`, `ADR-10`, `ADR-18`, `ADR-19`, `ADR-22`, `ADR-27`, `#137`,
//! `#148`) supporting both dynamic ECMAScript / ArkTS 1.1
//! ([`erek_ir::Dialect::DynamicEcma`]: `9.0.0.0`–`24.0.0.0`) and width-typed
//! static ArkTS 1.2 ([`erek_ir::Dialect::StaticArkTS`]: `0.0.0.6`–`0.1.0.7`)
//! across container-preserving rewriting ([`rewrite_file`], [`rewrite_file_owned`],
//! [`rewrite_lossless`], [`rewrite_lossless_owned`]), standalone synthesis
//! ([`lower_module`], [`lower_module_with_options`], [`lower_lossless`]), and
//! parallel body lowering ([`lower_module_bodies`]):
//!
//! 1. **Pre-Allocation Emission Fusion** —
//!    - *Dynamic (`Dialect::DynamicEcma`)*: suppresses single-use expansion
//!      intermediates (`DefineFunc → AllocClosure → DefineMethod`, integral
//!      `0..=u32::MAX` by-index `LoadConst` operands, `undefined` `TryGetGlobal`
//!      defaults, and `JumpEqz`/`JumpNez + CondBranch`) before register coloring so
//!      fused values consume zero virtual registers.
//!    - *Static (`Dialect::StaticArkTS`)*: fuses single-use
//!      [`erek_ir::Op::StaticCompare`] + [`erek_ir::Op::CondBranch`] into
//!      `jeq*`/`jne*`/`jlt*`/`jle*`/`jgt*`/`jge*` (including zero/null
//!      `jeqz*`/`jnez*` forms, with standalone `u1` boolean materialization
//!      fallback), immediate `I32`/`U32`/`F64` arithmetic operands, and
//!      handler-safe adjacent [`erek_ir::Op::NewObject`] +
//!      [`erek_ir::Op::CallStatic`] (`<ctor>`) pairs into `initobj.short` /
//!      `initobj` / `initobj.range`.
//! 2. **Dominance-Tree SSA Coloring & CSSA Out-of-SSA ([`erek_ir::regalloc`], [`erek_ir::parallel_copy`])** —
//!    - Isolates `Phi` webs and entry parameters into Conventional SSA (Boissinot
//!      et al., *CGO* 2009) and computes backward liveness over `[u64]` bitsets
//!      with [`erek_ir::cfg::ExceptionHandlerMap`] (including
//!      [`erek_ir::ValueDef::ExceptionParam`] in handler kills).
//!    - Colors live ranges in iterative `DomTree` preorder (Hack–Grund–Goos,
//!      *CC* 2006) with zero materialized $O(V^2)$ interference graph, biased
//!      coalescing, incoming parameters pinned at
//!      `v[num_vregs .. num_vregs + num_args]`, reserved low scratch slots
//!      (`v0..v255` on dynamic frames; `u4` `<= 15` / `u8` `<= 255` `v0..vK`
//!      scratches on static frames for `newarr` / `starr*` and `>= 256`
//!      `lda*`/`sta*` routing), and contiguous `<= 255` `*range` / `.range`
//!      call argument windows (promoted on static calls whenever `total_args > 4`
//!      or any argument register `>= 16`).
//!    - Sequentializes slot-space parallel phi copies via Kahn peeling +
//!      cycle-breaking temporaries on `Normal` edges (splitting critical edges
//!      through deduplicated trampolines) using width-exact moves (`mov` on
//!      dynamic; `mov`, `mov.64`, `mov.obj`, and `mov.dyn` across the four static
//!      storage banks), while enforcing **zero copies on exception edges** (`N21`)
//!      via pinned write-through CSSA stores (`HandlerStorePlan`).
//! 3. **Instruction Selection, RPO Layout, Debug Replay & `u16` Entity Compaction** —
//!    - Emits narrow and `wide.*` instructions with physical accumulator caching
//!      (`AccContent` / `AccState`), canonical `lhs OP rhs` → Panda `vreg OP acc`
//!      operand ordering (`N36`, vs. `acc OP vreg` and NaN-exact `fcmpg*`/`fcmpl*`
//!      on `static_core`), unfused dynamic `cmp + jnez`/`jeqz` branches (`ADR-07`),
//!      and fallthrough `jmp` elision to the immediately following RPO block
//!      (`ADR-19`).
//!    - Orders 8-bit IC-slot instructions ahead of 16-bit IC-slot instructions
//!      (`N71`), records `MethodBody::ic_size` so `erek-abc::encode` synchronizes
//!      `_ESSlotNumberAnnotation` (`N73`), reconstructs `MethodDebugInfo`
//!      line/column tables from post-layout instruction PCs (`ADR-18`), and
//!      compacts module-wide `u32` [`Sym`] / [`FuncId`] / [`erek_ir::ConstId`]
//!      identities into per-method `u16` [`erek_abc::EntityRef`] and
//!      [`erek_abc::StaticEntityRef`] tables (`ADR-10`, `#137`).

pub(crate) mod copy_resolve;
pub(crate) mod fusion;
pub(crate) mod isel;
pub(crate) mod layout;
pub(crate) mod method_body;
pub(crate) mod module_lower;
pub(crate) mod regalloc;
pub(crate) mod static_lower;

use erek_ir::{BlockId, ClassId, Dialect, FuncId, Module, ModuleRecordId, Sym, ValueId};

use self::layout::LayoutResult;
pub use self::method_body::lower_module_bodies;
pub use self::module_lower::{
    lower_lossless, lower_module, lower_module_with_options, rewrite_file, rewrite_file_owned,
    rewrite_lossless, rewrite_lossless_owned,
};

/// Lowering options.
///
/// Frame-initial constant ownership now lives directly on
/// [`erek_ir::FunctionData::frame_init_consts`] and is swept by ADCE (#30),
/// so unoptimized and optimized modules lower through the same uniform
/// configuration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LowerOptions {}

/// Errors that can occur during lowering.
#[derive(Debug, thiserror::Error)]
pub enum LowerError {
    /// The function has no blocks (e.g. an external/native function).
    #[error("function {0:?} has no blocks")]
    EmptyFunction(FuncId),
    /// Register allocation overflow.
    #[error("register allocation overflow in function {0:?}")]
    RegisterOverflow(FuncId),
    /// An instruction has no faithful bytecode encoding.
    #[error("unsupported instruction in function {func:?}: {message}")]
    UnsupportedInstruction {
        /// The owning function.
        func: FuncId,
        /// What cannot be encoded.
        message: String,
    },
    /// A slot-level phi copy cycle exists but no copy temp was reserved.
    #[error(
        "function {0:?} has a slot-level phi copy cycle but no reserved copy temporary register"
    )]
    MissingCopyTemp(FuncId),
    /// An operand was never colored by register allocation.
    #[error("function {func:?} uses value {value:?} that register allocation never colored")]
    UnallocatedOperand {
        /// The owning function.
        func: FuncId,
        /// The uncolored value.
        value: ValueId,
    },
    /// An entity operand cannot be traced back to a source-file offset.
    #[error(
        "function {func:?} has a {kind:?} entity operand with raw value {raw:#x} that cannot \
         be traced to a source-file entity (string content, method function-table index, or \
         literal-array content)"
    )]
    UntraceableEntity {
        /// The owning function.
        func: FuncId,
        /// The entity kind.
        kind: erek_abc::isa::EntityKind,
        /// The raw operand value.
        raw: u32,
    },
    /// A high (>= 256) register routes through the accumulator but no low
    /// scratch block was reserved.
    #[error(
        "function {0:?} routes a high (>= 256) register through the accumulator but register \
         allocation reserved no low (<= 255) scratch block; sta/lda are op_v_8-only"
    )]
    MissingLowScratch(FuncId),
    /// An instruction has more register operands than the low scratch block.
    #[error(
        "function {0:?} has an instruction with more register operands than the reserved low \
         scratch block holds"
    )]
    LowScratchExhausted(FuncId),
    /// A range-form call exists but no argument window was reserved.
    #[error(
        "function {0:?} contains a range-form call but register allocation reserved no \
         consecutive argument window"
    )]
    MissingCallWindow(FuncId),
    /// The range-call window would start above register 255.
    #[error(
        "range-call argument window in function {0:?} would start above register 255; the \
         vendored start-register operand is u8 in every callrange form (narrow and wide)"
    )]
    CallWindowOverflow(FuncId),
    /// A range-form call exceeds the u16 argc encoding limit.
    #[error(
        "range-form call in function {func:?} has {argc} arguments, exceeding the u16 argc \
         encoding limit of the wide callrange forms"
    )]
    CallArgcOverflow {
        /// The owning function.
        func: FuncId,
        /// The argument count.
        argc: usize,
    },
    /// A catch-handler phi has a same-slot result/incoming pair that
    /// interferes.
    #[error(
        "function {0:?}: a catch-handler phi has a same-slot result/incoming pair that \
         interferes (inconsistent input — coloring never assigns one slot to an \
         interfering pair)"
    )]
    HandlerPhiConflict(FuncId),
    /// A catch-handler phi result or incoming value was never colored.
    #[error(
        "function {0:?}: a catch-handler phi result has no register home or an incoming \
         value was never colored"
    )]
    HandlerPhiUncoalesced(FuncId),
    /// Phi copies remain on an exception edge — no code may run there.
    #[error(
        "function {func:?}: phi copies remain on exception edge {pred:?} -> {handler:?}; \
         no code may run on an exception edge — the VM dispatches directly to the handler's \
         flat offset (N21)"
    )]
    HandlerEdgeCopies {
        /// The owning function.
        func: FuncId,
        /// The protected predecessor.
        pred: BlockId,
        /// The handler block.
        handler: BlockId,
    },
    /// Phi copies keyed to an edge that is neither a terminator successor
    /// nor a catch-handler edge.
    #[error(
        "function {func:?}: phi copies keyed to {pred:?} -> {succ:?}, which is neither a \
         terminator successor nor a catch-handler edge — inconsistent input"
    )]
    InconsistentEdgeCopies {
        /// The owning function.
        func: FuncId,
        /// The predecessor.
        pred: BlockId,
        /// The successor.
        succ: BlockId,
    },
    /// isel's IC-immediate operand map disagrees with the vendor property
    /// tables (internal invariant: the map must cover exactly the
    /// `ic_slot`/`jit_ic_slot` instructions isel emits — a gap would leave
    /// a stale slot immediate after the N71 rearrangement).
    #[error(
        "function {func:?}: internal IC-operand map gap for {mnemonic} (vendor ic_slot flag: \
         {vendor_ic})"
    )]
    IcOperandMapGap {
        /// The owning function.
        func: FuncId,
        /// The instruction whose coverage disagrees.
        mnemonic: String,
        /// Whether the vendor tables mark the instruction IC-carrying.
        vendor_ic: bool,
    },
    /// A block emitted zero bytecodes (N49).
    #[error(
        "function {func:?}: block {block:?} emitted zero bytecodes — inconsistent input (a \
         block with no terminator). Its flat offset would alias the next block's, and the \
         next-greater-offset extent in try/handler range reconstruction would swallow the \
         following block into this one's range (N49)"
    )]
    ZeroExtentBlock {
        /// The owning function.
        func: FuncId,
        /// The offending block.
        block: BlockId,
    },
    /// Synthetic entity offset space (`u32`) overflowed while materializing
    /// new container items.
    #[error("synthetic entity offset overflowed u32 address space")]
    SyntheticOffsetOverflow,
    /// A single method references more than `u16::MAX + 1` distinct entities
    /// of one [`erek_abc::isa::EntityKind`], exceeding the 16-bit bytecode `id:u16`
    /// operand encoding limit.
    #[error(
        "function {0:?} references more than 65536 distinct entities of one kind, exceeding \
         the u16 entity operand limit"
    )]
    EntityIndexOverflow(FuncId),
    /// A jump bytecode carries a [`erek_abc::isa::Label`] that resolves to neither a
    /// laid-out basic block nor an internal instruction label (`#57` `R3-M3`).
    #[error(
        "function {func:?}: branch target label {target} does not resolve to any laid-out block"
    )]
    UnresolvedLabel {
        /// The owning function.
        func: FuncId,
        /// The unresolved raw label payload.
        target: u32,
    },
    /// Internal entity-operand visitor count disagreed with
    /// `erek_abc::isa::Bytecode::entity_operands` (`#58` `R3-M9`).
    #[error(
        "function {func:?}: entity operand visitor mismatch for {mnemonic} \
         (expected {expected}, visited {visited})"
    )]
    EntityOperandMismatch {
        /// The owning function.
        func: FuncId,
        /// Bytecode mnemonic.
        mnemonic: String,
        /// Operand count reported by `Bytecode::entity_operands`.
        expected: usize,
        /// Operand count visited by `for_each_entity_operand_mut`.
        visited: usize,
    },
    /// An instruction immediate exceeds its narrow bytecode operand width.
    #[error("function {func:?}: {op} immediate {field} = {value} exceeds {max}")]
    ImmediateOutOfRange {
        /// The owning function.
        func: FuncId,
        /// Instruction or opcode name.
        op: &'static str,
        /// Immediate field name.
        field: &'static str,
        /// Out-of-range immediate value.
        value: u64,
        /// Maximum encodable value.
        max: u64,
    },
    /// Dynamic Panda `.abc` bytecode manages lexical environments on an
    /// implicit VM scope stack and has no encoding for explicit SSA lexical
    /// environment values ([`erek_ir::EnvBase::Value`] or [`erek_ir::Op::GetEnv`]).
    #[error(
        "function {func:?}: explicit SSA lexical environment value (`EnvBase::Value` or `Op::GetEnv`) \
         has no dynamic .abc stack-scoped bytecode encoding"
    )]
    ExplicitLexEnvValue {
        /// The owning function.
        func: FuncId,
    },
    /// Dynamic Panda `.abc` bytecode has no synchronous CommonJS/Metro
    /// [`erek_ir::Op::RequireModule`] instruction.
    #[error("function {func:?}: `Op::RequireModule` has no dynamic .abc bytecode encoding")]
    RequireModule {
        /// The owning function.
        func: FuncId,
    },
    /// Dynamic Panda `.abc` containers carry only ECMAScript `ModuleData`
    /// records and cannot represent CommonJS or Metro [`erek_ir::ModuleRecord`]s.
    #[error(
        "module record {record} has kind `{kind}`, which has no dynamic .abc ModuleData representation"
    )]
    NonEsmModuleRecord {
        /// Offending module record in `Module::module_records`.
        record: ModuleRecordId,
        /// Non-ESM module record kind (`"Cjs"` or `"Metro"`).
        kind: &'static str,
    },
    /// Unowned top-level [`erek_ir::ModuleRecordKind::Esm`] records conflict
    /// with each other, with top-level `Module.{imports, exports, module_requests}`,
    /// or with a pre-existing standalone `ModuleData` record.
    #[error("standalone ESM module record {record} cannot be lowered cleanly: {reason}")]
    ConflictingStandaloneEsm {
        /// Offending unowned ESM module record in `Module::module_records`.
        record: ModuleRecordId,
        /// Conflict explanation.
        reason: &'static str,
    },
    /// [`lower_lossless`] requires `version` to match the lifted `.abc`
    /// container's source version (`#148` `M5`); use [`lower_module`] for
    /// intentional cross-version retargeting.
    #[error(
        "lossless lowering requires source .abc version {expected}, got {requested} \
         (use `lower_module` for cross-version retargeting)"
    )]
    IncompatibleLosslessVersion {
        /// Original `.abc` version recorded in [`crate::LiftedAbc`].
        expected: erek_abc::Version,
        /// Requested target version passed to [`lower_lossless`].
        requested: erek_abc::Version,
    },
    /// [`rewrite_lossless`] or [`rewrite_lossless_owned`] rejected `base_file`
    /// or an incompatible [`crate::LiftedAbc::module`] prefix before mutating
    /// any method bodies (`#148` `B4`).
    #[error("incompatible base .abc file for lossless rewrite: {reason}")]
    IncompatibleBaseFile {
        /// Human-readable mismatch explanation.
        reason: String,
    },
    /// [`lower_lossless`] rejected a [`crate::LiftedAbc`] whose
    /// [`erek_ir::Module::dialect`] was mutated away from its lifted dialect (`#148`).
    #[error("lossless lowering requires lifted module dialect {expected:?}, got {actual:?}")]
    IncompatibleLosslessDialect {
        /// Original [`erek_ir::Dialect`] captured by [`crate::lift_lossless`].
        expected: Dialect,
        /// Current [`erek_ir::Module::dialect`] on [`crate::LiftedAbc::module`].
        actual: Dialect,
    },
    /// An annotation or parameter annotation could not be materialized into a
    /// valid `.abc` wire annotation value (`#148`).
    #[error(
        "invalid annotation value on annotation class {class:?} (element {element:?}): {reason}"
    )]
    InvalidAnnotationValue {
        /// Annotation [`erek_ir::ClassId`] (`ClassId(u32::MAX)` when a wire-only template had no mapped `ClassId`).
        class: ClassId,
        /// Optional element name [`erek_ir::Sym`].
        element: Option<Sym>,
        /// Human-readable reason the annotation could not be materialized.
        reason: String,
    },
}

pub(crate) fn reject_static_dialect_func(
    module: &Module,
    func_id: FuncId,
) -> Result<(), LowerError> {
    if let Some(fd) = module.func(func_id)
        && fd.dialect == Dialect::StaticArkTS
    {
        return Err(LowerError::UnsupportedInstruction {
            func: func_id,
            message: "Dialect::StaticArkTS function has no dynamic .abc bytecode encoding"
                .to_string(),
        });
    }
    if module.dialect == Dialect::StaticArkTS {
        return Err(LowerError::UnsupportedInstruction {
            func: func_id,
            message: "Dialect::StaticArkTS module has no dynamic .abc bytecode encoding"
                .to_string(),
        });
    }
    Ok(())
}

pub(crate) fn reject_static_dialect_module(module: &Module) -> Result<(), LowerError> {
    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.dialect == Dialect::StaticArkTS {
            return Err(LowerError::UnsupportedInstruction {
                func: FuncId::new(fi as u32),
                message: "Dialect::StaticArkTS function has no dynamic .abc bytecode encoding"
                    .to_string(),
            });
        }
    }
    if module.dialect == Dialect::StaticArkTS {
        return Err(LowerError::UnsupportedInstruction {
            func: FuncId::new(0),
            message: "Dialect::StaticArkTS module has no dynamic .abc bytecode encoding"
                .to_string(),
        });
    }
    Ok(())
}

/// Lower a single IR function back to bytecodes with default [`LowerOptions`].
#[cfg(test)]
pub(crate) fn lower_function(module: &Module, func_id: FuncId) -> Result<LayoutResult, LowerError> {
    lower_function_with_options(module, func_id, LowerOptions::default())
}

/// Lower a single IR function back to bytecodes with explicit options.
pub(crate) fn lower_function_with_options(
    module: &Module,
    func_id: FuncId,
    options: LowerOptions,
) -> Result<LayoutResult, LowerError> {
    lower_function_with_occurrences(module, func_id, options, None).map(|(layout, _)| layout)
}

pub(crate) fn lower_function_with_occurrences(
    module: &Module,
    func_id: FuncId,
    options: LowerOptions,
    valid_occs: Option<&crate::fidelity::ValidOccurrences>,
) -> Result<(LayoutResult, Vec<isel::SymbolicLiteral>), LowerError> {
    let func = module
        .func(func_id)
        .ok_or(LowerError::EmptyFunction(func_id))?;
    reject_static_dialect_func(module, func_id)?;
    if func.blocks.is_empty() {
        return Err(LowerError::EmptyFunction(func_id));
    }

    // Step 0: Fusion analysis (BEFORE register allocation): suppress
    // single-use IR expansion intermediates (DefineFunc/AllocClosure chains,
    // integral by-index constant loads, undefined TryGetGlobal defaults) so
    // suppressed values are invisible to register coloring and fold directly
    // into their consuming bytecode at instruction selection.
    let suppression = fusion::analyze(module, &func.blocks);

    // Step 1: Register allocation.
    let alloc = regalloc::allocate_with_options(module, func_id, &suppression, options).map_err(
        |e| match e {
            regalloc::RegAllocError::RegisterOverflow => LowerError::RegisterOverflow(func_id),
            regalloc::RegAllocError::WindowBaseOverflow => LowerError::CallWindowOverflow(func_id),
            regalloc::RegAllocError::HandlerPhiSlotConflict => {
                LowerError::HandlerPhiConflict(func_id)
            }
            regalloc::RegAllocError::HandlerPhiUncoalesced => {
                LowerError::HandlerPhiUncoalesced(func_id)
            }
        },
    )?;

    // Step 2: Compute RPO (reuse from regalloc).
    let rpo = regalloc::compute_rpo(module, func_id);

    // Step 3: Instruction selection.
    let (mut isel_result, symbolic_lits) = isel::select_with_occurrences(
        module,
        func_id,
        &alloc,
        &rpo,
        &suppression,
        options,
        valid_occs,
    )?;
    if let Some(message) = isel_result.unsupported.take() {
        return Err(LowerError::UnsupportedInstruction {
            func: func_id,
            message,
        });
    }

    // Step 4: Layout and jump resolution (consumes `isel_result` in-place).
    let layout = layout::layout_owned(module, func_id, isel_result, &alloc, &rpo)?;
    Ok((layout, symbolic_lits))
}

#[cfg(test)]
mod tests {
    use super::lower_function;
    use erek_ir::{
        Block, BlockId, ClassId, FuncId, FunctionData, FunctionKind, Inst, InstId, Module, Op, Ty,
        Value, ValueDef, ValueId,
    };

    /// N25: the name is the runtime VALUE in the register operand (vendor
    /// `throw.constassignment v:in:top, acc: none`, isa.yaml:987-991) —
    /// lowering succeeds and emits the name's register home, never a
    /// hardcoded Reg(0).
    #[test]
    fn const_assignment_lowers_with_the_name_register() {
        let mut module = Module::new();
        let descriptor = module.sym.intern("Ltest;");
        module
            .classes
            .push(erek_ir::ClassData::new(descriptor, descriptor));
        let name_sym = module.sym.intern("f");
        let func = FuncId::new(0);
        module.functions.push(FunctionData::new(
            ClassId::new(0),
            name_sym,
            FunctionKind::Function,
        ));
        let entry = BlockId::new(0);
        module.blocks.push(Block::default());
        module.functions[0].blocks.push(entry);
        // One parameter (the name value).
        let param = ValueId::new(0);
        module.values.push(Value {
            def: ValueDef::Param(0),
            ty: Ty::Any,
        });
        module.functions[0].params.push(param);
        let throw = InstId::new(0);
        module.insts.push(Inst {
            op: Op::ThrowConstAssignment { name: param },
            result: None,
            block: entry,
            loc: None,
        });
        let ret = InstId::new(1);
        module.insts.push(Inst {
            op: Op::Return { value: None },
            result: None,
            block: entry,
            loc: None,
        });
        module.blocks[0].insts.push(throw);
        module.blocks[0].insts.push(ret);

        let result = lower_function(&module, func).expect("throw.constassignment must lower");
        assert!(
            result
                .bytecodes
                .iter()
                .any(|bc| matches!(bc, erek_abc::isa::Bytecode::ThrowConstassignment(_))),
            "the lowered stream must contain throw.constassignment: {:?}",
            result.bytecodes
        );
    }
}

#[cfg(test)]
mod whitebox_tests;
