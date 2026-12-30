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
//! - **`N20` Windowed Parallel Determinism**: partitions `0..fn_count` into contiguous
//!   function-count and instruction-budget windows (`4,096` functions / `262,144` HBC
//!   instructions by default), lifting each window across Rayon workers and immediately
//!   replaying encounter-ordered symbol and constant events, remapped
//!   [`erek_ir::BytecodeSpan`]s, and per-function diagnostics into [`erek_ir::Module`]
//!   before dropping window fragments so `parallel: true` and `parallel: false` produce
//!   bit-identical [`LiftOutput`]s with bounded peak memory.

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
    FuncFragment, ParBackend, ReplayScratch, SeqBackend, SharedModuleBase,
    replay_and_merge_fragments,
};
use crate::lift::helpers::synthesize_helpers;
use crate::lift::prescan::prescan_module;
use crate::lift::translate::lift_function;

pub use error::LiftError;

/// Default cumulative SLD literal element budget per lifted `.hbc` module
/// (`4,000,000` constant slots across `NewArrayWithBuffer` elements and
/// `NewObjectWithBuffer` key/value pairs).
pub const DEFAULT_MAX_SLD_ELEMENTS: usize = 4_000_000;

/// Default maximum number of functions lifted simultaneously in one Rayon window.
const PARALLEL_WINDOW_MAX_FUNCS: usize = 4_096;

/// Default target decoded HBC instruction volume per Rayon window before replaying
/// and dropping worker [`FuncFragment`]s.
const PARALLEL_WINDOW_TARGET_INSNS: usize = 262_144;

/// Compute the exclusive upper bound `win_end` (`win_start < win_end <= fn_count`)
/// for the next parallel lift window starting at `win_start`.
///
/// Always includes at least one function (`win_funcs == 0`) so a single function
/// exceeding `target_window_insns` still forms a 1-function window.
#[inline]
fn next_parallel_window_end(
    file: &HbcFile,
    win_start: usize,
    max_window_funcs: usize,
    target_window_insns: usize,
) -> usize {
    let fn_count = file.functions.len();
    let max_window_funcs = max_window_funcs.max(1);
    let mut win_end = win_start;
    let mut win_funcs = 0usize;
    let mut win_insns = 0usize;
    while win_end < fn_count
        && win_funcs < max_window_funcs
        && (win_funcs == 0 || win_insns < target_window_insns)
    {
        win_insns = win_insns.saturating_add(file.functions[win_end].instructions.len());
        win_funcs += 1;
        win_end += 1;
    }
    win_end
}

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
    lift_hbc_report_windowed(
        file,
        options,
        PARALLEL_WINDOW_MAX_FUNCS,
        PARALLEL_WINDOW_TARGET_INSNS,
    )
}

pub(crate) fn lift_hbc_report_windowed(
    file: &HbcFile,
    options: LiftOptions,
    max_window_funcs: usize,
    target_window_insns: usize,
) -> Result<LiftOutput, LiftError> {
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
        let mut replay_scratch = ReplayScratch::default();
        let mut win_start = 0usize;
        while win_start < fn_count {
            let win_end =
                next_parallel_window_end(file, win_start, max_window_funcs, target_window_insns);
            let win_len = win_end - win_start;
            let base_sym_len = module.sym.len();
            let base_const_len = module.consts.len();
            let min_err_idx = AtomicUsize::new(usize::MAX);

            let results: Vec<Option<Result<FuncFragment, LiftError>>> = {
                let base_sym = &module.sym;
                let base_consts = &module.consts;
                (win_start..win_end)
                    .into_par_iter()
                    .map(|fi| {
                        if min_err_idx.load(Ordering::Relaxed) < fi {
                            return None;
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
                            return Some(Err(LiftError::ArenaOverflow {
                                context: "ConstPool capacity overflow",
                            }));
                        }
                        match res {
                            Ok(lifted) => Some(Ok(FuncFragment {
                                fd: lifted.fd,
                                arenas: par_backend.arenas,
                                events: par_backend.events,
                                local_spans: par_backend.local_spans,
                                diagnostics: lifted.diagnostics,
                                const_overflow: false,
                            })),
                            Err(err) => {
                                min_err_idx.fetch_min(fi, Ordering::Relaxed);
                                Some(Err(err))
                            }
                        }
                    })
                    .collect()
            };

            let mut fragments = Vec::with_capacity(win_len);
            for res in results.into_iter().flatten() {
                fragments.push(res?);
            }
            debug_assert_eq!(fragments.len(), win_len);

            replay_and_merge_fragments(
                &mut module,
                base_sym_len,
                base_const_len,
                fragments,
                &mut replay_scratch,
                bytecode_spans.as_mut(),
                &mut diagnostics,
            )?;
            win_start = win_end;
        }
    } else {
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

#[cfg(test)]
mod tests {
    use super::*;
    use erek_hbc::debug::{FunctionDebugOffsets, ScopeDescEntry};
    use erek_hbc::isa::{BigIntId, FunctionId, HbcOp, HbcVersion, Label, Reg, RegExpId, StringId};
    use erek_hbc::{
        ExceptionHandlerInfo, FunctionSpec, HbcBuilder, HbcDebugInfo, HbcString,
        LabelExceptionHandler, SldValue,
    };
    use erek_ir::{ConstId, Sym, modules_structurally_eq, verify_module};

    fn collect_window_ranges(
        file: &HbcFile,
        max_window_funcs: usize,
        target_window_insns: usize,
    ) -> Vec<std::ops::Range<usize>> {
        let mut ranges = Vec::new();
        let mut win_start = 0usize;
        while win_start < file.functions.len() {
            let win_end =
                next_parallel_window_end(file, win_start, max_window_funcs, target_window_insns);
            assert!(
                win_end > win_start,
                "window [{win_start}..{win_end}) must always advance"
            );
            ranges.push(win_start..win_end);
            win_start = win_end;
        }
        ranges
    }

    fn assert_lift_outputs_bit_identical(expected: &LiftOutput, actual: &LiftOutput, label: &str) {
        let rep = verify_module(&actual.module);
        assert!(
            rep.is_ok(),
            "{label}: verify_module failed: {:?}",
            rep.errors
        );
        if let Err(diff) = modules_structurally_eq(&expected.module, &actual.module) {
            panic!("{label}: Module structural mismatch vs sequential baseline: {diff}");
        }

        // Exact SymbolTable parity (`Sym(0)..Sym(len)`).
        assert_eq!(
            expected.module.sym.len(),
            actual.module.sym.len(),
            "{label}: SymbolTable length mismatch"
        );
        for raw in 0..(expected.module.sym.len() as u32) {
            let s = Sym::new(raw);
            assert_eq!(
                (
                    expected.module.sym.as_str(s),
                    expected.module.sym.raw_mutf8(s)
                ),
                (actual.module.sym.as_str(s), actual.module.sym.raw_mutf8(s)),
                "{label}: SymbolTable entry Sym({raw}) mismatch"
            );
        }

        // Exact ConstPool parity (`ConstId(0)..ConstId(len)` + arena lengths).
        assert_eq!(
            expected.module.consts.len(),
            actual.module.consts.len(),
            "{label}: ConstPool length mismatch"
        );
        assert_eq!(
            expected.module.consts.list_arena_len(),
            actual.module.consts.list_arena_len(),
            "{label}: ConstPool list_arena_len mismatch"
        );
        assert_eq!(
            expected.module.consts.property_arena_len(),
            actual.module.consts.property_arena_len(),
            "{label}: ConstPool property_arena_len mismatch"
        );
        for raw in 0..(expected.module.consts.len() as u32) {
            let cid = ConstId::new(raw);
            assert_eq!(
                expected.module.consts.get(cid),
                actual.module.consts.get(cid),
                "{label}: ConstPool entry ConstId({raw}) mismatch"
            );
        }

        assert_eq!(
            expected.bytecode_spans, actual.bytecode_spans,
            "{label}: BytecodeProvenance mismatch"
        );
        assert_eq!(
            expected.diagnostics, actual.diagnostics,
            "{label}: LiftDiagnostic list mismatch"
        );
    }

    #[test]
    fn window_partitioning_bounds_by_func_count_and_insn_volume_including_oversize_single_fn() {
        let mut b = HbcBuilder::new(HbcVersion::V99);
        let g = b.add_identifier("global");

        // fn 0..5: 6 short 2-insn functions -> first 5 capped by `max_window_funcs = 5` (10 insns),
        // then fn 5 starts window 1 (2 insns).
        for _ in 0..6 {
            b.add_function(FunctionSpec::new(
                g,
                1,
                2,
                vec![
                    HbcOp::LoadConstUndefined { dst: Reg(0) },
                    HbcOp::Ret { value: Reg(0) },
                ],
            ));
        }

        // fn 6, fn 7: two 8-insn functions -> window 1 packs fn 5 (2) + fn 6 (8) + fn 7 (8) = 18 >= 16!
        for _ in 0..2 {
            let mut ops = Vec::with_capacity(8);
            ops.push(HbcOp::LoadConstInt {
                dst: Reg(0),
                value: 1,
            });
            for _ in 0..6 {
                ops.push(HbcOp::Inc {
                    dst: Reg(0),
                    src: Reg(0),
                });
            }
            ops.push(HbcOp::Ret { value: Reg(0) });
            b.add_function(FunctionSpec::new(g, 1, 4, ops));
        }

        // fn 8: single oversize 25-insn function (> `target_window_insns = 16`) -> forms 1-fn window `8..9`.
        let mut huge_ops = Vec::with_capacity(25);
        huge_ops.push(HbcOp::LoadConstInt {
            dst: Reg(0),
            value: 0,
        });
        for _ in 0..23 {
            huge_ops.push(HbcOp::Inc {
                dst: Reg(0),
                src: Reg(0),
            });
        }
        huge_ops.push(HbcOp::Ret { value: Reg(0) });
        b.add_function(FunctionSpec::new(g, 1, 4, huge_ops));

        // fn 9: trailing 2-insn function -> window `9..10`.
        b.add_function(FunctionSpec::new(
            g,
            1,
            2,
            vec![
                HbcOp::LoadConstUndefined { dst: Reg(0) },
                HbcOp::Ret { value: Reg(0) },
            ],
        ));

        let hbc = HbcFile::decode(&b.build().expect("build")).expect("decode");
        assert_eq!(
            collect_window_ranges(&hbc, 5, 16),
            vec![0..5, 5..8, 8..9, 9..10]
        );
        // Degenerate zero limits still clamp `max_window_funcs` to >= 1 and advance 1 fn at a time.
        assert_eq!(collect_window_ranges(&hbc, 0, 0).len(), 10);
    }

    #[test]
    fn multi_window_parallel_lift_matches_sequential_and_default_parallel_bit_for_bit() {
        let mut b = HbcBuilder::new(HbcVersion::V99);
        let g_name = b.add_identifier("global");
        let shared_prop = b.add_identifier("sharedProp");
        let k_alpha = b.add_identifier("alpha");
        let k_beta = b.add_identifier("beta");
        let k_gamma = b.add_identifier("gamma");
        let shared_str_a = b.add_string("cross_window_literal_A");
        let shared_str_b = b.add_string("cross_window_literal_B");

        // Shared SLD array buffer and V1 shaped object literal buffers reused across windows.
        let arr_shared = b
            .append_array_sld(&[
                SldValue::Integer(10),
                SldValue::Integer(20),
                SldValue::String(shared_str_a),
                SldValue::Bool(true),
            ])
            .expect("append shared array SLD");
        let (shape_ab, val_ab_one) = b
            .add_v1_object_literal(
                &[SldValue::String(k_alpha), SldValue::String(k_beta)],
                &[SldValue::Integer(111), SldValue::String(shared_str_a)],
            )
            .expect("add_v1_object_literal ab #1");
        let (shape_ab_dup, val_ab_two) = b
            .add_v1_object_literal(
                &[SldValue::String(k_alpha), SldValue::String(k_beta)],
                &[SldValue::Integer(222), SldValue::String(shared_str_b)],
            )
            .expect("add_v1_object_literal ab #2");
        assert_eq!(shape_ab, shape_ab_dup);

        // Per-window unique SLD arrays & objects so middle windows intern fresh composite
        // constants that later windows subsequently hit in `base_consts`.
        let mut cohort_arrays = Vec::with_capacity(4);
        let mut cohort_objs = Vec::with_capacity(4);
        for c in 0..4i32 {
            let arr_idx = b
                .append_array_sld(&[
                    SldValue::Integer(1_000 + c),
                    SldValue::Number(f64::from(c * 7 + 3).to_bits()),
                    SldValue::String(shared_str_b),
                ])
                .expect("cohort array SLD");
            cohort_arrays.push(arr_idx);

            let (sh, val_off) = b
                .add_v1_object_literal(
                    &[
                        SldValue::String(k_alpha),
                        SldValue::String(k_gamma),
                        SldValue::String(shared_prop),
                    ],
                    &[
                        SldValue::Integer(5_000 + c),
                        SldValue::Integer(20),
                        SldValue::Bool(c % 2 == 0),
                    ],
                )
                .expect("cohort v1 object literal");
            cohort_objs.push((sh, val_off));
        }

        // Scope descriptors introducing dynamic variable-name symbols & `ArrayLiteral` scope
        // lists NOT present in `file.strings` (cohort 0 reused across windows 0, 3, 7;
        // cohort 1 first introduced in a middle window and reused in a late window!).
        let scope_descs = vec![
            ScopeDescEntry {
                offset: 0,
                parent_scope_offset: None,
                is_inner_scope: false,
                is_dynamic: false,
                raw_flags: 0,
                variable_names: vec![
                    "dyn_scope_shared_x".to_owned(),
                    "dyn_scope_shared_y".to_owned(),
                ],
            },
            ScopeDescEntry {
                offset: 1,
                parent_scope_offset: None,
                is_inner_scope: false,
                is_dynamic: false,
                raw_flags: 0,
                variable_names: vec![
                    "dyn_scope_mid_only_first".to_owned(),
                    "dyn_scope_shared_x".to_owned(),
                ],
            },
        ];

        let fn_total = 40usize;

        // fn0 (`global`): wires closures across all 39 worker functions so every function is reachable.
        let mut global_ops = Vec::with_capacity(fn_total + 4);
        global_ops.push(HbcOp::CreateTopLevelEnvironment {
            dst: Reg(0),
            size: 2,
        });
        global_ops.push(HbcOp::NewObject { dst: Reg(1) });
        for fi in 1..fn_total {
            global_ops.push(HbcOp::CreateClosure {
                dst: Reg(2),
                env: Reg(0),
                func_id: FunctionId(fi as u32),
            });
        }
        global_ops.push(HbcOp::Ret { value: Reg(2) });
        b.add_function(FunctionSpec::new(g_name, 1, 6, global_ops));

        for fi in 1..fn_total {
            let fname = b.add_identifier(&format!("worker_fn_{fi}"));
            let cohort = fi % 4;
            let (c_shape, c_val_off) = cohort_objs[cohort];
            let c_arr = cohort_arrays[cohort];

            let mut spec = match fi {
                // Two consecutive oversize 24-instruction functions (> `target_window_insns = 16`):
                // `fn 17` closes the preceding partial window (`win_insns < 16 -> >= 16`), and
                // `fn 18` then starts at `win_funcs == 0` to form a dedicated 1-function window `18..19`
                // (alongside `0..1` for 42-insn `global`).
                17 | 18 => {
                    let mut ops = Vec::with_capacity(24);
                    ops.push(HbcOp::LoadParam {
                        dst: Reg(0),
                        param_idx: 1,
                    });
                    ops.push(HbcOp::NewObjectWithBufferV98 {
                        dst: Reg(1),
                        shape_id: shape_ab,
                        val_buf_idx: val_ab_one,
                    });
                    ops.push(HbcOp::NewArrayWithBuffer {
                        dst: Reg(2),
                        size_hint: 4,
                        static_elements: 4,
                        array_buf_idx: arr_shared,
                    });
                    ops.push(HbcOp::LoadConstInt {
                        dst: Reg(3),
                        value: 7,
                    });
                    for step in 0..17 {
                        if step % 2 == 0 {
                            ops.push(HbcOp::Inc {
                                dst: Reg(3),
                                src: Reg(3),
                            });
                        } else {
                            ops.push(HbcOp::Add {
                                dst: Reg(3),
                                lhs: Reg(3),
                                rhs: Reg(0),
                            });
                        }
                    }
                    ops.push(HbcOp::PutOwnBySlotIdx {
                        obj: Reg(1),
                        value: Reg(3),
                        slot_idx: 0,
                    });
                    ops.push(HbcOp::CoerceThisNS {
                        dst: Reg(4),
                        src: Reg(1),
                    });
                    ops.push(HbcOp::Ret { value: Reg(4) });
                    FunctionSpec::new(fname, 2, 8, ops)
                }
                // Loop + Braun `Op::Phi` + V1 `ThrowIfUndefined` synthesized helper + `TypeOfIs` diamond.
                fi if fi % 7 == 0 => FunctionSpec::new(
                    fname,
                    2,
                    6,
                    vec![
                        HbcOp::LoadParam {
                            dst: Reg(0),
                            param_idx: 1,
                        },
                        HbcOp::LoadConstInt {
                            dst: Reg(1),
                            value: 0,
                        },
                        HbcOp::JGreaterEqual {
                            target: Label(6),
                            lhs: Reg(1),
                            rhs: Reg(0),
                        },
                        HbcOp::ThrowIfUndefined {
                            dst: Reg(2),
                            src: Reg(1),
                        },
                        HbcOp::Inc {
                            dst: Reg(1),
                            src: Reg(2),
                        },
                        HbcOp::Jmp { target: Label(2) },
                        HbcOp::TypeOfIs {
                            dst: Reg(3),
                            src: Reg(1),
                            types_mask: 0x24,
                        },
                        HbcOp::Ret { value: Reg(3) },
                    ],
                ),
                // `try/catch` + dynamic fallback `__erek_slot_{slot}` symbol interned inside worker
                // (slot 2 in early/late windows, slot 4 introduced mid-stream and reused later!).
                fi if fi % 5 == 0 => {
                    let slot = if fi >= 15 { 4u32 } else { 2u32 };
                    let mut s = FunctionSpec::new(
                        fname,
                        2,
                        6,
                        vec![
                            HbcOp::LoadParam {
                                dst: Reg(0),
                                param_idx: 1,
                            },
                            HbcOp::GetOwnBySlotIdx {
                                dst: Reg(1),
                                obj: Reg(0),
                                slot_idx: slot,
                            },
                            HbcOp::GetById {
                                dst: Reg(2),
                                obj: Reg(1),
                                cache_idx: 0,
                                name_id: shared_prop,
                            },
                            HbcOp::Ret { value: Reg(2) },
                            HbcOp::Catch { dst: Reg(3) },
                            HbcOp::Ret { value: Reg(3) },
                        ],
                    );
                    s.label_exception_handlers.push(LabelExceptionHandler {
                        start: Label(0),
                        end: Label(3),
                        target: Label(4),
                    });
                    s
                }
                // Compact 3-instruction functions so some windows hit `max_window_funcs = 5`.
                fi if (8..=13).contains(&fi) => FunctionSpec::new(
                    fname,
                    2,
                    4,
                    vec![
                        HbcOp::LoadConstString {
                            dst: Reg(0),
                            str_id: if fi % 2 == 0 {
                                shared_str_a
                            } else {
                                shared_str_b
                            },
                        },
                        HbcOp::LoadConstInt {
                            dst: Reg(1),
                            value: 42 + (cohort as i32),
                        },
                        HbcOp::Ret { value: Reg(0) },
                    ],
                ),
                // Rich SLD + V1 shaped object + shared scalar/string constants across windows.
                _ => FunctionSpec::new(
                    fname,
                    2,
                    8,
                    vec![
                        HbcOp::NewObjectWithBufferV98 {
                            dst: Reg(0),
                            shape_id: c_shape,
                            val_buf_idx: c_val_off,
                        },
                        HbcOp::NewObjectWithBufferV98 {
                            dst: Reg(1),
                            shape_id: shape_ab,
                            val_buf_idx: if fi % 2 == 0 { val_ab_one } else { val_ab_two },
                        },
                        HbcOp::NewArrayWithBuffer {
                            dst: Reg(2),
                            size_hint: 3,
                            static_elements: 3,
                            array_buf_idx: c_arr,
                        },
                        HbcOp::NewArrayWithBuffer {
                            dst: Reg(3),
                            size_hint: 4,
                            static_elements: 4,
                            array_buf_idx: arr_shared,
                        },
                        HbcOp::GetOwnBySlotIdx {
                            dst: Reg(4),
                            obj: Reg(1),
                            slot_idx: 1,
                        },
                        HbcOp::Add {
                            dst: Reg(5),
                            lhs: Reg(4),
                            rhs: Reg(2),
                        },
                        HbcOp::Ret { value: Reg(5) },
                    ],
                ),
            };

            if matches!(fi, 2 | 16 | 33) {
                spec.debug_offsets = Some(FunctionDebugOffsets {
                    source_locations: None,
                    lexical_or_scope_data: Some(0),
                    textified_callees: None,
                });
            } else if matches!(fi, 19 | 36) {
                spec.debug_offsets = Some(FunctionDebugOffsets {
                    source_locations: None,
                    lexical_or_scope_data: Some(1),
                    textified_callees: None,
                });
            }
            b.add_function(spec);
        }

        b.set_debug_info(HbcDebugInfo {
            filenames: vec![HbcString::from_latin1(b"windowed_bundle.js", false, None)],
            file_regions: Vec::new(),
            function_locations: Vec::new(),
            lexical_entries: Vec::new(),
            scope_descriptors: scope_descs,
            textified_callees: Vec::new(),
        });

        let mut hbc = HbcFile::decode(&b.build().expect("build 40-fn hbc")).expect("decode");
        assert_eq!(hbc.functions.len(), fn_total);

        // Inject forensic anomalies across distinct early, middle, and late windows:
        // 1. Out-of-bounds `name_id` in fn 3 (early window) and fn 34 (late window).
        hbc.functions[3].name_id = StringId(90_003);
        hbc.functions[34].name_id = StringId(90_034);
        // 2. Unlinked forensic body in fn 22 (middle window).
        hbc.functions[22].instructions.clear();
        hbc.functions[22].forensic_unlinked = Some(Vec::new());
        // 3. Invalid unaligned exception handlers alongside valid handler in fn 15 & fn 30.
        for bad_eh_fi in [15usize, 30usize] {
            let bc_sz = hbc.functions[bad_eh_fi].bytecode_size_in_bytes;
            hbc.functions[bad_eh_fi]
                .exception_handlers
                .push(ExceptionHandlerInfo {
                    start: 1,
                    end: bc_sz,
                    target: 0,
                });
            hbc.functions[bad_eh_fi]
                .exception_handlers
                .push(ExceptionHandlerInfo {
                    start: 0,
                    end: bc_sz + 8,
                    target: 0,
                });
        }

        let tiny_windows = collect_window_ranges(&hbc, 5, 16);
        assert!(
            tiny_windows.len() >= 10,
            "expected >= 6 (in fact >= 10) tiny windows on 40-fn fixture, got {}: {tiny_windows:?}",
            tiny_windows.len()
        );
        assert!(
            tiny_windows.contains(&(0..1)) && tiny_windows.contains(&(18..19)),
            "oversize functions fn 0 and fn 18 must form dedicated 1-fn windows: {tiny_windows:?}"
        );

        let base_opts = LiftOptions {
            retain_tail_capacity: false,
            parallel: false,
            forensic: true,
            capture_bytecode_spans: true,
            ..LiftOptions::default()
        };
        let seq = lift_hbc_report(&hbc, base_opts).expect("sequential lift_hbc_report");
        let rep_seq = verify_module(&seq.module);
        assert!(
            rep_seq.is_ok(),
            "sequential verify_module failed: {:?}",
            rep_seq.errors
        );
        assert_eq!(seq.diagnostics.len(), 5);
        assert!(
            seq.bytecode_spans
                .as_ref()
                .expect("provenance captured")
                .span_count()
                > 100
        );

        let par_opts = LiftOptions {
            parallel: true,
            ..base_opts
        };
        let par_default =
            lift_hbc_report(&hbc, par_opts).expect("default-window parallel lift_hbc_report");
        let par_tiny = lift_hbc_report_windowed(&hbc, par_opts, 5, 16)
            .expect("tiny-window (5, 16) parallel lift_hbc_report");
        let par_single_fn = lift_hbc_report_windowed(&hbc, par_opts, 1, 1)
            .expect("1-fn-window (1, 1) parallel lift_hbc_report");

        assert_lift_outputs_bit_identical(&seq, &par_default, "default-window parallel");
        assert_lift_outputs_bit_identical(&seq, &par_tiny, "tiny-window (5, 16) parallel");
        assert_lift_outputs_bit_identical(&seq, &par_single_fn, "single-fn-window (1, 1) parallel");

        // End-to-end V99 lowering byte parity between sequential and tiny-window parallel Module.
        let v99_seq = crate::lower_to_hbc_v99(&seq.module).expect("lower seq module");
        let v99_tiny = crate::lower_to_hbc_v99(&par_tiny.module).expect("lower tiny-window module");
        assert_eq!(
            v99_seq, v99_tiny,
            "N20 v99 lowered bytes must match bit-for-bit"
        );
    }

    #[test]
    fn windowed_parallel_lift_preserves_lowest_function_index_error_across_windows() {
        let mut b = HbcBuilder::new(HbcVersion::V99);
        let g = b.add_identifier("global");
        let fn_total = 36usize;

        for fi in 0..fn_total {
            let name = if fi == 0 {
                g
            } else {
                b.add_identifier(&format!("f{fi}"))
            };
            b.add_function(FunctionSpec::new(
                name,
                2,
                4,
                vec![
                    HbcOp::LoadParam {
                        dst: Reg(0),
                        param_idx: 1,
                    },
                    HbcOp::LoadConstInt {
                        dst: Reg(1),
                        value: fi as i32,
                    },
                    HbcOp::Add {
                        dst: Reg(0),
                        lhs: Reg(0),
                        rhs: Reg(1),
                    },
                    HbcOp::Ret { value: Reg(0) },
                ],
            ));
        }

        let clean = HbcFile::decode(&b.build().expect("build 36-fn hbc")).expect("decode");
        // Each function has 4 insns; with `(max_window_funcs = 5, target_window_insns = 16)`,
        // every window holds 4 functions (`4 * 4 == 16`), yielding 9 windows:
        // `[0..4, 4..8, 8..12, 12..16, 16..20, 20..24, 24..28, 28..32, 32..36]`.
        let windows = collect_window_ranges(&clean, 5, 16);
        assert_eq!(windows.len(), 9);

        // Inject 4 worker-time strict lifting errors across multiple windows AND within the
        // same window (`fn 5` and `fn 7` both reside in window 1 `4..8`, `fn 18` in window 4
        // `16..20`, and `fn 31` in window 7 `28..32`):
        let mut broken = clean.clone();
        broken.functions[5].instructions[1].op = HbcOp::LoadConstString {
            dst: Reg(1),
            str_id: StringId(9_995),
        };
        broken.functions[7].instructions[1].op = HbcOp::LoadConstBigInt {
            dst: Reg(1),
            bigint_id: BigIntId(777),
        };
        broken.functions[18].instructions.clear();
        broken.functions[18].forensic_unlinked = Some(Vec::new());
        broken.functions[31].instructions[1].op = HbcOp::CreateRegExp {
            dst: Reg(1),
            pattern_id: g,
            flags_id: g,
            regexp_id: RegExpId(555),
        };

        let assert_all_modes_err_eq = |file: &HbcFile, expected: &LiftError| {
            let seq_err = lift_hbc_report(
                file,
                LiftOptions {
                    parallel: false,
                    ..LiftOptions::default()
                },
            )
            .expect_err("sequential strict lift must fail");
            let par_default_err = lift_hbc_report(
                file,
                LiftOptions {
                    parallel: true,
                    ..LiftOptions::default()
                },
            )
            .expect_err("default-window parallel strict lift must fail");
            let par_tiny_err = lift_hbc_report_windowed(
                file,
                LiftOptions {
                    parallel: true,
                    ..LiftOptions::default()
                },
                5,
                16,
            )
            .expect_err("tiny-window (5, 16) parallel strict lift must fail");
            let par_pair_err = lift_hbc_report_windowed(
                file,
                LiftOptions {
                    parallel: true,
                    ..LiftOptions::default()
                },
                2,
                4,
            )
            .expect_err("2-fn-window (2, 4) parallel strict lift must fail");

            assert_eq!(&seq_err, expected);
            assert_eq!(&par_default_err, expected);
            assert_eq!(&par_tiny_err, expected);
            assert_eq!(&par_pair_err, expected);
        };

        // 1. Both `fn 5` and `fn 7` fail inside window 1 (`4..8`), alongside `fn 18` & `fn 31`
        //    in later windows -> lowest index `fn 5` always wins!
        assert_all_modes_err_eq(
            &broken,
            &LiftError::InvalidStringId {
                id: StringId(9_995),
                string_count: clean.strings.len(),
            },
        );

        // 2. Restore `fn 5` -> `fn 7` (last function in window 1) wins over `fn 18` & `fn 31`!
        broken.functions[5] = clean.functions[5].clone();
        assert_all_modes_err_eq(
            &broken,
            &LiftError::InvalidBigIntId {
                id: BigIntId(777),
                bigint_count: 0,
            },
        );

        // 3. Restore `fn 7` so windows 0..4 (`0..16`) succeed and merge cleanly -> `fn 18`
        //    in window 4 (`16..20`) wins over `fn 31` in window 7 (`28..32`)!
        broken.functions[7] = clean.functions[7].clone();
        assert_all_modes_err_eq(
            &broken,
            &LiftError::UnlinkedForensicFunction {
                func_id: FunctionId(18),
            },
        );

        // 4. Restore `fn 18` -> `fn 31` in window 7 (`28..32`) is reported deterministically!
        broken.functions[18] = clean.functions[18].clone();
        assert_all_modes_err_eq(
            &broken,
            &LiftError::InvalidRegExpId {
                id: RegExpId(555),
                regexp_count: 0,
            },
        );
    }
}
