//! Meta Hermes Bytecode (`.hbc` `v84`–`v99`) → frontend-neutral [`erek_ir::Module`]
//! SSA lifter.
//!
//! Converts decoded [`erek_hbc::HbcFile`] containers across Legacy Hermes
//! (`v84`, `v85`, `v89`, `v90`, `v94`, `v96`) and Hermes V1 (`v98`, `v99`) into
//! verified [`erek_ir::Module`] graphs (`erek_ir::verify_module(&module).is_ok()`):
//!
//! - **Lossless Strings, Literals & V1 `ShapeTable` Slots**: preserves unpaired UTF-16
//!   surrogates via `SymbolTable::intern_raw_mutf8`, `HbcBigInt` arbitrary-precision literals,
//!   compiled `RegExp` flags, bounded Legacy `SLD` buffers ([`DEFAULT_MAX_SLD_ELEMENTS`]), and
//!   V1 `ShapeTable` + `PutOwnBySlotIdx` / `GetOwnBySlotIdx` property recovery (including
//!   deferred post-sealing resolution across loop-header `Op::Phi`s).
//! - **CommonJS & Metro Module Records**: maps dynamic filename and static numeric
//!   `CjsModuleEntry` tables + V1 `CallRequire` into [`erek_ir::ModuleRecord`] + carrier
//!   [`erek_ir::ClassData`].
//! - **Calling Convention, Classes & Environments**: lifts [`erek_ir::FrameAbi::HERMES_DEFAULT`]
//!   (`params[0]` = `this`, `params[1..]` = explicit formals), version-aware outgoing
//!   frame-tail calls (`CallerExtraRegistersAtEnd = 6` on `v84`–`v96`, `7` `SHLocals`-inclusive
//!   slots on `v98`–`v99`), `CreateThis` / `CreateThisForNew` + `Construct` /
//!   `CallWithNewTarget` + `SelectObject`, V1 ES6 `CreateBaseClass` / `CreateDerivedClass` +
//!   `#private` `WeakMap` brand checks, and captured lexical scope chains.
//! - **Structured Control, Exceptions & Coroutines**: builds CFGs and Braun SSA via
//!   [`erek_ir::ssa_build`], isolates `try`-protected post-throw register writes via dedicated
//!   `commit_bb` blocks, preserves `NaN` semantics on `JNotLess*` branches, lifts
//!   `SwitchImm` / `UIntSwitchImm` / `StringSwitchImm` and `TypeOfIs` / `JmpTypeOfIs`,
//!   expands `for..of` / `IteratorClose` / `CreateThis` / `SelectObject` / `CoerceThisNS` /
//!   `getMethod` micro-diamonds iteratively, and lifts both Legacy VM coroutines and V1
//!   state-machine generators / `spawnAsync` `Promise`s.
//! - **Non-Mutating Forensic Recovery & Opt-In Bytecode Provenance ([`lift_hbc_report`])**:
//!   when [`LiftOptions::forensic`] is enabled, degrades empty or unlinked `HbcFunction`
//!   bodies into verified 1-block `return undefined` stubs and filters out-of-bounds or
//!   misaligned `ExceptionHandlerInfo` rows on the fly without mutating `&HbcFile`, emitting
//!   [`LiftDiagnostic`]s ordered by ascending [`erek_ir::FuncId`]. When
//!   [`LiftOptions::capture_bytecode_spans`] is enabled, populates an external
//!   [`erek_ir::BytecodeProvenance`] side table mapping live [`erek_ir::InstId`]s back to
//!   method-relative `[start_pc, end_pc)` byte spans (with zero allocation overhead when
//!   disabled).
//! - **`N20` Parallel Determinism**: Rayon worker fragments replay encounter-ordered symbol and
//!   constant events, remapped [`erek_ir::BytecodeSpan`]s, and per-function diagnostics in
//!   `0..fn_count` order so `parallel: true` and `parallel: false` produce bit-identical
//!   [`LiftOutput`]s.

mod backend;
mod cfg;
mod debug;
mod diamond;
mod error;
mod helpers;
mod prescan;
mod translate;

use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;

use erek_hbc::HbcFile;
use erek_ir::{BytecodeProvenance, Dialect, FuncId, Module};

use crate::lift::backend::{
    FuncFragment, ParBackend, SeqBackend, SharedModuleBase, replay_and_merge_fragments,
};
use crate::lift::helpers::synthesize_helpers;
use crate::lift::prescan::prescan_module;
use crate::lift::translate::lift_function;

pub use error::LiftError;

/// Default cumulative SLD literal element budget per lifted `.hbc` module
/// (`4,000,000` constant slots across `NewArrayWithBuffer` elements and
/// `NewObjectWithBuffer` key/value pairs).
pub const DEFAULT_MAX_SLD_ELEMENTS: usize = 4_000_000;

/// Configuration options controlling `.hbc` → [`erek_ir::Module`] lifting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiftOptions {
    /// Retain slack `Vec` capacity on lifted arenas and function/class records
    /// when immediate in-place optimization passes follow (`false` by default).
    pub retain_tail_capacity: bool,
    /// Lift function bodies in parallel across Rayon workers with deterministic
    /// `N20` event-stream replay (`true` by default).
    pub parallel: bool,
    /// Maximum cumulative serialized-literal (`SLD`) element slots materialized
    /// across the module (`NewArrayWithBuffer` charges `static_elements`,
    /// `NewObjectWithBuffer` charges `static_elements * 2`; defaults to
    /// [`DEFAULT_MAX_SLD_ELEMENTS`]).
    pub max_sld_elements: usize,
    /// Forensic recovery mode: non-mutatingly degrade empty or unlinked
    /// `HbcFunction` bodies into verified `return undefined` stubs and filter
    /// out-of-bounds or misaligned exception handler rows with structured
    /// [`LiftDiagnostic`]s.
    pub forensic: bool,
    /// Capture an external [`erek_ir::BytecodeProvenance`] side table mapping
    /// live lifted [`erek_ir::InstId`]s to method-relative `[start_pc, end_pc)` byte spans.
    pub capture_bytecode_spans: bool,
}

impl Default for LiftOptions {
    #[inline]
    fn default() -> Self {
        Self {
            retain_tail_capacity: false,
            parallel: true,
            max_sld_elements: DEFAULT_MAX_SLD_ELEMENTS,
            forensic: false,
            capture_bytecode_spans: false,
        }
    }
}

/// Non-fatal forensic recovery diagnostic classification emitted when
/// [`LiftOptions::forensic`] is `true`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LiftDiagnosticKind {
    /// An out-of-bounds `HbcFunction::name_id` was replaced with a deterministic
    /// `"fn{hbc_func_id}"` symbol fallback.
    InvalidFunctionNameRecovered {
        /// Originating `HbcFunction::id` (`FunctionId::0`) in the `.hbc` container.
        hbc_func_id: u32,
        /// Out-of-bounds `StringId` (`StringId::0`) declared in the function header.
        raw_name_id: u32,
    },
    /// An empty or unlinked `HbcFunction` bytecode body was degraded to a
    /// verified 1-block `return undefined` SSA stub.
    EmptyOrUnlinkedBodyStubbed {
        /// Originating `HbcFunction::id` (`FunctionId::0`) in the `.hbc` container.
        hbc_func_id: u32,
    },
    /// One or more out-of-bounds or unaligned `ExceptionHandlerInfo` rows were
    /// ignored while building a function's CFG.
    InvalidExceptionHandlersFiltered {
        /// Originating `HbcFunction::id` (`FunctionId::0`) in the `.hbc` container.
        hbc_func_id: u32,
        /// Number of invalid exception handler rows dropped from the function.
        dropped_count: u32,
    },
}

impl LiftDiagnosticKind {
    /// Stable forensic warning category tag (`"function_name"`, `"function_body"`,
    /// or `"exception_handler"`).
    #[inline]
    #[must_use]
    pub const fn category(&self) -> &'static str {
        match self {
            Self::InvalidFunctionNameRecovered { .. } => "function_name",
            Self::EmptyOrUnlinkedBodyStubbed { .. } => "function_body",
            Self::InvalidExceptionHandlersFiltered { .. } => "exception_handler",
        }
    }
}

impl fmt::Display for LiftDiagnosticKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidFunctionNameRecovered {
                hbc_func_id,
                raw_name_id,
            } => write!(
                f,
                "out-of-bounds function name s{raw_name_id} in fn{hbc_func_id} replaced with fallback name"
            ),
            Self::EmptyOrUnlinkedBodyStubbed { hbc_func_id } => write!(
                f,
                "empty or unlinked bytecode body in fn{hbc_func_id} degraded to return-undefined stub"
            ),
            Self::InvalidExceptionHandlersFiltered {
                hbc_func_id,
                dropped_count,
            } => write!(
                f,
                "ignored {dropped_count} out-of-bounds or unaligned exception handler(s) in fn{hbc_func_id}"
            ),
        }
    }
}

/// Structured non-fatal forensic recovery diagnostic attached to [`LiftOutput`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LiftDiagnostic {
    /// Lifted [`FuncId`] in [`LiftOutput::module`].
    pub func: FuncId,
    /// Raw function bytecode offset (`HbcFunction::offset`) in the `.hbc` container.
    pub function_offset: u32,
    /// Forensic recovery classification and payload.
    pub kind: LiftDiagnosticKind,
}

impl LiftDiagnostic {
    /// Stable forensic warning category tag delegated from [`LiftDiagnosticKind::category`].
    #[inline]
    #[must_use]
    pub const fn category(&self) -> &'static str {
        self.kind.category()
    }
}

impl fmt::Display for LiftDiagnostic {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.kind, f)
    }
}

/// Full report returned by [`lift_hbc_report`], pairing the lifted [`Module`] with
/// optional [`BytecodeProvenance`] and deterministic forensic [`LiftDiagnostic`]s.
#[derive(Clone, Debug)]
pub struct LiftOutput {
    /// Verified [`erek_ir::Module`] SSA graph lifted from the `.hbc` container.
    pub module: Module,
    /// External [`BytecodeProvenance`] side table mapping live [`erek_ir::InstId`]s
    /// to method-relative `[start_pc, end_pc)` byte spans when
    /// [`LiftOptions::capture_bytecode_spans`] is `true` (`None` otherwise).
    pub bytecode_spans: Option<BytecodeProvenance>,
    /// Non-fatal forensic recovery diagnostics ordered deterministically by
    /// ascending [`FuncId`] (`empty` when [`LiftOptions::forensic`] is `false`).
    pub diagnostics: Vec<LiftDiagnostic>,
}

/// Lift a decoded [`HbcFile`] (`v84`–`v99`) into an [`erek_ir::Module`] using
/// [`LiftOptions::default`].
pub fn lift_hbc(file: &HbcFile) -> Result<Module, LiftError> {
    lift_hbc_with_options(file, LiftOptions::default())
}

/// Lift a decoded [`HbcFile`] (`v84`–`v99`) into an [`erek_ir::Module`] with
/// explicit [`LiftOptions`].
pub fn lift_hbc_with_options(file: &HbcFile, options: LiftOptions) -> Result<Module, LiftError> {
    lift_hbc_report(file, options).map(|out| out.module)
}

/// Lift a decoded [`HbcFile`] (`v84`–`v99`) into a [`LiftOutput`] report with
/// explicit [`LiftOptions`], optionally performing non-mutating forensic recovery
/// and capturing [`BytecodeProvenance`].
pub fn lift_hbc_report(file: &HbcFile, options: LiftOptions) -> Result<LiftOutput, LiftError> {
    let mut module = Module::new();
    module.dialect = Dialect::DynamicEcma;

    let base = SharedModuleBase::build(file, &mut module)?;
    let prescan = prescan_module(
        file,
        &base.str_to_sym,
        base.wk.global,
        options.max_sld_elements,
        &mut module,
    )?;
    let fn_count = file.functions.len();
    let mut bytecode_spans = options.capture_bytecode_spans.then(BytecodeProvenance::new);
    let mut diagnostics = Vec::new();

    if options.parallel && fn_count >= 2 {
        let base_sym_len = module.sym.len();
        let base_const_len = module.consts.len();
        let min_err_idx = AtomicUsize::new(usize::MAX);

        let results: Vec<Result<FuncFragment, LiftError>> = {
            let base_sym = &module.sym;
            let base_consts = &module.consts;
            (0..fn_count)
                .into_par_iter()
                .map(|fi| {
                    if min_err_idx.load(Ordering::Relaxed) < fi {
                        return Err(LiftError::InvalidGlobalCodeIndex {
                            index: 0,
                            function_count: 0,
                        });
                    }
                    let insn_hint = file.functions[fi].instructions.len();
                    let mut par_backend = ParBackend::new(
                        &base,
                        base_sym,
                        base_consts,
                        insn_hint,
                        options.capture_bytecode_spans,
                    );
                    let res = lift_function(file, fi, &prescan, &mut par_backend, options);
                    if par_backend.const_overflow {
                        min_err_idx.fetch_min(fi, Ordering::Relaxed);
                        return Err(LiftError::ArenaOverflow {
                            context: "ConstPool capacity overflow",
                        });
                    }
                    match res {
                        Ok(lifted) => Ok(FuncFragment {
                            fd: lifted.fd,
                            arenas: par_backend.arenas,
                            events: par_backend.events,
                            local_spans: par_backend.local_spans,
                            diagnostics: lifted.diagnostics,
                            const_overflow: par_backend.const_overflow,
                        }),
                        Err(err) => {
                            min_err_idx.fetch_min(fi, Ordering::Relaxed);
                            Err(err)
                        }
                    }
                })
                .collect()
        };

        let mut fragments = Vec::with_capacity(fn_count);
        for res in results {
            fragments.push(res?);
        }
        replay_and_merge_fragments(
            &mut module,
            base_sym_len,
            base_const_len,
            fragments,
            bytecode_spans.as_mut(),
            &mut diagnostics,
        )?;
    } else {
        module.functions.reserve(fn_count);
        let mut seq_backend = SeqBackend {
            base: &base,
            module: &mut module,
            bytecode_spans: bytecode_spans.as_mut(),
            const_overflow: false,
            provenance_overflow: false,
        };
        for fi in 0..fn_count {
            let res = lift_function(file, fi, &prescan, &mut seq_backend, options);
            if seq_backend.const_overflow {
                return Err(LiftError::ArenaOverflow {
                    context: "ConstPool capacity overflow",
                });
            }
            if seq_backend.provenance_overflow {
                return Err(LiftError::ArenaOverflow {
                    context: "BytecodeProvenance capacity overflow",
                });
            }
            let lifted = res?;
            diagnostics.extend(lifted.diagnostics);
            seq_backend.module.functions.push(lifted.fd);
        }
    }

    synthesize_helpers(
        &mut module,
        &base,
        prescan.helpers,
        options.retain_tail_capacity,
    )?;

    // Populate `ClassData::methods` in deterministic `FuncId` order (`N20`).
    for (fi, fd) in module.functions.iter().enumerate() {
        module.classes[fd.class_id.index()]
            .methods
            .push(FuncId::new(fi as u32));
    }

    if let Some(ref mut prov) = bytecode_spans {
        prov.retain_live_in_module(&module);
        if !options.retain_tail_capacity {
            prov.shrink_to_fit();
        }
    }

    if !options.retain_tail_capacity {
        for cls in &mut module.classes {
            cls.methods.shrink_to_fit();
        }
        module.classes.shrink_to_fit();
        module.module_records.shrink_to_fit();
        module.functions.shrink_to_fit();
        module.blocks.shrink_to_fit();
        module.insts.shrink_to_fit();
        module.values.shrink_to_fit();
    }

    Ok(LiftOutput {
        module,
        bytecode_spans,
        diagnostics,
    })
}
