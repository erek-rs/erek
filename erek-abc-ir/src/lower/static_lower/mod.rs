//! Width-typed SSA lowering and container-preserving rewriting for
//! [`Dialect::StaticArkTS`] (`#137`).

pub(crate) mod container;
pub(crate) mod fusion;
pub(crate) mod isel;
pub(crate) mod layout;
pub(crate) mod reg_kind;
pub(crate) mod regalloc;

use std::collections::HashMap;

use erek_abc::isa::{StaticBytecode, StaticEntityKind};
use erek_ir::{Dialect, FuncId, InstId, Module};

use self::isel::SymbolicStaticEntity;
use crate::lower::layout::LoweredTryBlock;
use crate::lower::{LowerError, LowerOptions};

/// Result of lowering a single [`Dialect::StaticArkTS`] function to decoded
/// `static_core` bytecodes, register-frame dimensions, try/catch tables, and
/// post-layout block/instruction offsets.
#[derive(Clone, Debug)]
pub(crate) struct StaticLayoutResult {
    /// Flattened `static_core` bytecode stream with all jump labels resolved to
    /// flat instruction indices and entity operands compacted into dense
    /// per-method `0..=65535` local IDs.
    pub bytecodes: Vec<StaticBytecode>,
    /// Number of local virtual registers (`v0 .. v[num_vregs - 1]`).
    /// Incoming parameters sit immediately above locals at
    /// `v[num_vregs .. num_vregs + num_args - 1]`.
    pub num_vregs: u32,
    /// Number of incoming parameter registers (`func.params.len()`, including
    /// implicit `this` at `params[0]` on non-`STATIC` methods and `<ctor>`).
    pub num_args: u32,
    /// Reconstructed IR-typed try/catch instruction-index ranges.
    pub try_blocks: Vec<LoweredTryBlock>,
    /// Post-layout starting bytecode instruction index per basic block,
    /// indexed by [`erek_ir::BlockId::index`].
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "populated when populate_arena_vecs is enabled for white-box layout verification"
        )
    )]
    pub block_offsets: Vec<Option<u32>>,
    /// Post-layout starting bytecode instruction index per IR instruction,
    /// indexed by [`erek_ir::InstId::index`].
    #[expect(
        dead_code,
        reason = "populated when populate_arena_vecs is enabled for white-box layout verification"
    )]
    pub inst_first_bc: Vec<Option<u32>>,
    pub(crate) inst_pcs: HashMap<InstId, u32>,
    pub(crate) entities: Vec<(StaticEntityKind, u32, SymbolicStaticEntity)>,
}

/// Validate that every function in a `Dialect::StaticArkTS` module also carries
/// `Dialect::StaticArkTS` (rejecting mixed-dialect modules cleanly).
pub(crate) fn check_static_module_homogeneity(module: &Module) -> Result<(), LowerError> {
    if module.dialect != Dialect::StaticArkTS {
        return Err(LowerError::UnsupportedInstruction {
            func: FuncId::new(0),
            message: "Dialect::DynamicEcma module cannot be lowered via Dialect::StaticArkTS static lowering"
                .to_string(),
        });
    }
    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.dialect != Dialect::StaticArkTS {
            return Err(LowerError::UnsupportedInstruction {
                func: FuncId::new(fi as u32),
                message:
                    "mixed-dialect module: Dialect::DynamicEcma function inside Dialect::StaticArkTS module"
                        .to_string(),
            });
        }
    }
    Ok(())
}

/// Lower a single [`Dialect::StaticArkTS`] IR function to [`StaticBytecode`]s
/// with default [`LowerOptions`].
#[cfg(test)]
pub(crate) fn lower_static_function(
    module: &Module,
    func_id: FuncId,
) -> Result<StaticLayoutResult, LowerError> {
    lower_static_function_with_options(module, func_id, LowerOptions::default())
}

/// Lower a single [`Dialect::StaticArkTS`] IR function to [`StaticBytecode`]s
/// with explicit [`LowerOptions`].
#[cfg(test)]
pub(crate) fn lower_static_function_with_options(
    module: &Module,
    func_id: FuncId,
    options: LowerOptions,
) -> Result<StaticLayoutResult, LowerError> {
    lower_static_function_core(module, func_id, options, true)
}

pub(crate) fn lower_static_function_core(
    module: &Module,
    func_id: FuncId,
    options: LowerOptions,
    populate_arena_vecs: bool,
) -> Result<StaticLayoutResult, LowerError> {
    lower_static_function_core_with_occurrences(module, func_id, options, populate_arena_vecs, None)
}

pub(crate) fn lower_static_function_core_with_occurrences(
    module: &Module,
    func_id: FuncId,
    _options: LowerOptions,
    populate_arena_vecs: bool,
    valid_occs: Option<&crate::fidelity::ValidOccurrences>,
) -> Result<StaticLayoutResult, LowerError> {
    let func = module
        .func(func_id)
        .ok_or(LowerError::EmptyFunction(func_id))?;
    if module.dialect != Dialect::StaticArkTS {
        return Err(LowerError::UnsupportedInstruction {
            func: func_id,
            message: "Dialect::DynamicEcma module cannot be lowered via lower_static_function"
                .to_string(),
        });
    }
    if func.dialect != Dialect::StaticArkTS {
        return Err(LowerError::UnsupportedInstruction {
            func: func_id,
            message: "Dialect::DynamicEcma function cannot be lowered via lower_static_function"
                .to_string(),
        });
    }
    if func.blocks.is_empty() {
        return Err(LowerError::EmptyFunction(func_id));
    }

    let fusion_plan = fusion::analyze(module, &func.blocks);
    let alloc = regalloc::allocate_static(module, func_id, &fusion_plan)?;
    let isel_res =
        isel::select_static_with_occurrences(module, func_id, &alloc, &fusion_plan, valid_occs)?;
    layout::layout_static_owned(module, func_id, isel_res, &alloc, populate_arena_vecs)
}
