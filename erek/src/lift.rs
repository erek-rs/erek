//! Terminal-free `.abc` and `.hbc` (`v84`–`v99`) decoding, forensic stubbing,
//! and SSA IR lifting (`ADR-27`, `#125`, `#148`).
//!
//! Emits structured [`ForensicWarning`]s and optional [`PhaseTiming`]s through
//! [`PipelineObserver`] with zero writes to `stdout` or `stderr`, preserving
//! typed [`erek_abc::Error`], [`erek_hbc::Error`], [`erek_abc_ir::LiftError`],
//! and [`erek_hbc_ir::LiftError`] causes on [`ErekError`].

use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::error::{ErekError, ErrorCode, ErrorStage, Result};
use crate::input::InputModule;
use crate::observer::{ExecOptions, ForensicWarning, PhaseTiming, PipelineObserver};

/// Arena tail-capacity retention policy applied when lifting an [`erek_ir::Module`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapacityPolicy {
    /// Shrink lifted IR arenas to fit (`shrink_to_fit`) for compact read-only snapshots.
    #[default]
    Compact,
    /// Retain spare `Vec` tail capacity on lifted IR arenas when an immediate
    /// follow-up pass (`recover_metro_modules`, `NameCache::apply_to_module`,
    /// lifecycle harness synthesis, or multi-module merge) will append entries.
    RetainTailCapacity,
}

impl CapacityPolicy {
    /// Return `true` when [`CapacityPolicy::RetainTailCapacity`] is selected.
    #[must_use]
    #[inline]
    pub const fn retain_tail_capacity(self) -> bool {
        matches!(self, Self::RetainTailCapacity)
    }
}

/// Container and method-body error recovery policy during decode & lift.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecoveryPolicy {
    /// Fail immediately with [`ErrorCode::Decode`] / [`ErrorCode::Lift`] on any
    /// malformed container table, checksum/footer mismatch, or corrupt method body.
    #[default]
    Strict,
    /// Best-effort forensic recovery: decode damaged containers in
    /// `DecodeMode::Forensic`, stub unliftable method bodies, and report
    /// [`ForensicWarning`]s through [`PipelineObserver`].
    Forensic,
}

impl RecoveryPolicy {
    /// Construct a [`RecoveryPolicy`] from a boolean forensic toggle.
    #[must_use]
    #[inline]
    pub const fn from_forensic(forensic: bool) -> Self {
        if forensic {
            Self::Forensic
        } else {
            Self::Strict
        }
    }

    /// Return `true` when [`RecoveryPolicy::Forensic`] is selected.
    #[must_use]
    #[inline]
    pub const fn is_forensic(self) -> bool {
        matches!(self, Self::Forensic)
    }
}

/// Unified, intention-revealing request configuring [`lift_module`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiftRequest {
    /// Arena tail-capacity retention policy after lifting.
    pub capacity: CapacityPolicy,
    /// Container and bytecode recovery policy (`Strict` vs `Forensic`).
    pub recovery: RecoveryPolicy,
    /// Run [`erek_model_rn::recover_metro_modules`] automatically on `.hbc` bundles.
    pub recover_metro: bool,
    /// Capture [`erek_ir::BytecodeProvenance`] (`InstId -> BytecodeSpan`) during lift.
    pub capture_bytecode_spans: bool,
    /// Translate method/function bodies in parallel across Rayon workers (`true` by default).
    pub parallel: bool,
}

impl Default for LiftRequest {
    fn default() -> Self {
        Self {
            capacity: CapacityPolicy::Compact,
            recovery: RecoveryPolicy::Strict,
            recover_metro: false,
            capture_bytecode_spans: false,
            parallel: true,
        }
    }
}

impl LiftRequest {
    /// Construct the default [`LiftRequest`] (`Compact`, `Strict`, `parallel = true`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            capacity: CapacityPolicy::Compact,
            recovery: RecoveryPolicy::Strict,
            recover_metro: false,
            capture_bytecode_spans: false,
            parallel: true,
        }
    }

    /// Set the [`CapacityPolicy`].
    #[must_use]
    pub const fn with_capacity(mut self, capacity: CapacityPolicy) -> Self {
        self.capacity = capacity;
        self
    }

    /// Set the [`RecoveryPolicy`].
    #[must_use]
    pub const fn with_recovery(mut self, recovery: RecoveryPolicy) -> Self {
        self.recovery = recovery;
        self
    }

    /// Enable or disable automatic Metro `__d` / `__r` module recovery on `.hbc` inputs.
    #[must_use]
    pub const fn with_recover_metro(mut self, recover_metro: bool) -> Self {
        self.recover_metro = recover_metro;
        self
    }

    /// Enable or disable [`erek_ir::BytecodeProvenance`] span capture during lift.
    #[must_use]
    pub const fn with_bytecode_spans(mut self, capture_bytecode_spans: bool) -> Self {
        self.capture_bytecode_spans = capture_bytecode_spans;
        self
    }
}

/// Output of [`lift_module`] after eager release of raw bytecode bytes and
/// decoded `.abc` / `.hbc` container intermediates.
#[derive(Clone, Debug)]
pub struct LiftedModuleOutput {
    /// Sanitized module name.
    pub name: String,
    /// Original bytecode container kind (`Abc` or `Hbc`).
    pub kind: erek_pkg::BytecodeKind,
    /// Container/file provenance chain.
    pub provenance: String,
    /// Optional raw `module.json` / `config.json` manifest bytes from the outer package.
    pub module_json: Option<Arc<[u8]>>,
    /// Lifted semantic SSA IR [`erek_ir::Module`].
    pub module: erek_ir::Module,
    /// Opt-in instruction-to-bytecode PC provenance table, when requested.
    pub bytecode_spans: Option<erek_ir::BytecodeProvenance>,
}

/// Format a 20-byte SHA-1 digest as a 40-character lowercase hexadecimal string.
#[must_use]
pub fn hex_lower_20(digest: &[u8; 20]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(40);
    for &b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn emit_abc_forensic_diagnostics(
    name: &str,
    provenance: &str,
    diagnostics: &[erek_abc::DecodeDiagnostic],
    observer: &mut dyn PipelineObserver,
) {
    for d in diagnostics {
        observer.on_forensic_warning(ForensicWarning {
            module: name.to_string(),
            provenance: provenance.to_string(),
            kind: d.kind.to_string(),
            offset: d.offset.map(|o| o as usize),
            message: d.message.clone(),
        });
    }
}

fn emit_hbc_forensic_diagnostics(
    name: &str,
    provenance: &str,
    diagnostics: &[erek_hbc::DecodeDiagnostic],
    observer: &mut dyn PipelineObserver,
) {
    use erek_hbc::DecodeDiagnostic as D;

    for d in diagnostics {
        let (kind, offset, msg): (&str, Option<usize>, String) = match d {
            D::FooterHashMismatch { expected, actual } => (
                "footer_hash",
                None,
                format!(
                    "SHA-1 footer mismatch (expected {}, computed {})",
                    hex_lower_20(expected),
                    hex_lower_20(actual)
                ),
            ),
            D::StringKindCountMismatch { sum, string_count } => (
                "string_kinds",
                None,
                format!("stringKinds RLE count sum ({sum}) != stringCount ({string_count})"),
            ),
            D::IdentifierCountMismatch {
                kind_identifiers,
                header_identifier_count,
            } => (
                "identifier_count",
                None,
                format!(
                    "Identifier run sum ({kind_identifiers}) != identifierCount ({header_identifier_count})"
                ),
            ),
            D::IdentifierHashMismatch {
                identifier_idx,
                string_id,
                expected,
                actual,
            } => (
                "identifier_hash",
                None,
                format!(
                    "identifier #{identifier_idx} (s{string_id}) hash {expected:#010x} != {actual:#010x}"
                ),
            ),
            D::StringOutOfBounds { string_id } => (
                "string_table",
                None,
                format!("string s{string_id} slice out of bounds"),
            ),
            D::LargeFunctionHeaderOutOfBounds {
                func_id,
                large_offset,
            } => (
                "function_header",
                Some(*large_offset as usize),
                format!("fn{func_id} overflow FunctionHeader out of bounds"),
            ),
            D::FunctionBytecodeOutOfBounds {
                func_id,
                offset,
                size,
            } => (
                "function_bytecode",
                Some(*offset as usize),
                format!("fn{func_id} bytecode [+{size}) out of bounds"),
            ),
            D::FunctionInfoOutOfBounds { func_id, offset } => (
                "function_info",
                Some(*offset),
                format!("fn{func_id} metadata out of bounds"),
            ),
            D::InstructionDecodeFallback { func_id, reason } => (
                "instruction_decode",
                None,
                format!("fn{func_id} fell back from linked decode: {reason}"),
            ),
            D::RegExpMalformed { regexp_id, reason } => {
                ("regexp", None, format!("re{regexp_id}: {reason}"))
            }
            D::TableEntryOutOfBounds { table, index } => (
                "table_bounds",
                None,
                format!("{table}[{index}] out of bounds"),
            ),
            D::DebugInfoMalformed { reason } => ("debug_info", None, reason.clone()),
        };

        observer.on_forensic_warning(ForensicWarning {
            module: name.to_string(),
            provenance: provenance.to_string(),
            kind: kind.to_string(),
            offset,
            message: msg,
        });
    }
}

/// Lazily decode `abc` (`MethodCode::Span` zero-copy bodies) in `Strict` or
/// `Forensic` mode, reporting structured warnings and optional `decode` timing
/// through `observer`.
pub fn decode_abc_arc(
    abc: Arc<[u8]>,
    name: &str,
    provenance: &str,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<erek_abc::File> {
    let t0 = observer.wants_timings().then(Instant::now);
    let file = if exec.forensic {
        let opts = erek_abc::DecodeOptions {
            mode: erek_abc::DecodeMode::Forensic,
            lazy_code: true,
        };
        let (file, diagnostics) = erek_abc::decode_with_options(abc, &opts).map_err(|e| {
            ErekError::new(
                ErrorStage::Decode,
                ErrorCode::Decode,
                format!("failed to decode {name} ({provenance}): {e}"),
            )
            .with_module(name, provenance)
            .with_source(e)
        })?;
        emit_abc_forensic_diagnostics(name, provenance, &diagnostics, observer);
        file
    } else {
        erek_abc::decode_lazy(abc).map_err(|e| {
            ErekError::new(
                ErrorStage::Decode,
                ErrorCode::Decode,
                format!("failed to decode {name} ({provenance}): {e}"),
            )
            .with_module(name, provenance)
            .with_source(e)
        })?
    };
    if let Some(start) = t0 {
        observer.on_phase_timing(PhaseTiming {
            label: name.to_string(),
            phase: "decode",
            elapsed: start.elapsed(),
        });
    }
    Ok(file)
}

/// Lazily decode `abc`, lift to SSA IR with `lift_opts` (including non-mutating
/// forensic method repair and optional [`erek_ir::BytecodeProvenance`] capture),
/// and immediately drop both the decoded [`erek_abc::File`] and `abc: Arc<[u8]>`
/// before returning [`erek_abc_ir::lift::LiftOutput`].
pub fn lift_abc_report_arc(
    abc: Arc<[u8]>,
    name: &str,
    provenance: &str,
    lift_opts: &erek_abc_ir::lift::LiftOptions,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<erek_abc_ir::lift::LiftOutput> {
    let mut exec = exec;
    exec.forensic |= lift_opts.forensic;
    let file = decode_abc_arc(abc, name, provenance, exec, observer)?;
    let mut opts = *lift_opts;
    opts.forensic = exec.forensic;
    let t_lift = observer.wants_timings().then(Instant::now);
    let lift_call = || {
        erek_abc_ir::lift::lift_file_report(&file, &opts).map_err(|e| {
            ErekError::new(
                ErrorStage::Lift,
                ErrorCode::Lift,
                format!("failed to lift {name} ({provenance}): {e}"),
            )
            .with_module(name, provenance)
            .with_source(e)
        })
    };
    let report = if opts.parallel {
        crate::observer::PoolConfig::run_with_jobs(None, lift_call)?
    } else {
        lift_call()?
    };
    if opts.forensic {
        for d in &report.diagnostics {
            observer.on_forensic_warning(ForensicWarning {
                module: name.to_string(),
                provenance: provenance.to_string(),
                kind: d.category().to_string(),
                offset: Some(d.method_offset as usize),
                message: d.to_string(),
            });
        }
    }
    if let Some(start) = t_lift {
        observer.on_phase_timing(PhaseTiming {
            label: name.to_string(),
            phase: "lift",
            elapsed: start.elapsed(),
        });
    }
    drop(file);
    Ok(report)
}

/// Lazily decode `abc`, lift to SSA IR with `lift_opts`, and immediately drop
/// both the decoded [`erek_abc::File`] and `abc: Arc<[u8]>` before returning
/// [`erek_ir::Module`].
pub fn lift_abc_arc(
    abc: Arc<[u8]>,
    name: &str,
    provenance: &str,
    lift_opts: &erek_abc_ir::lift::LiftOptions,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<erek_ir::Module> {
    lift_abc_report_arc(abc, name, provenance, lift_opts, exec, observer).map(|out| out.module)
}

/// Decode `bytes` into an owned [`erek_hbc::HbcFile`] in `Strict` or `Forensic`
/// mode, dropping `bytes: Arc<[u8]>` immediately after decoding and reporting
/// warnings/timings through `observer`.
pub fn decode_hbc_arc(
    bytes: Arc<[u8]>,
    name: &str,
    provenance: &str,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<erek_hbc::HbcFile> {
    if erek_pkg::detect_bytecode_kind(&bytes) == Some(erek_pkg::BytecodeKind::HbcDelta) {
        return Err(ErekError::new(
            ErrorStage::Decode,
            ErrorCode::Decode,
            format!(
                "failed to decode {name} ({provenance}): delta-form Hermes bytecode (~HBC_MAGIC) requires base bundle reconstruction"
            ),
        )
        .with_module(name, provenance));
    }
    let t0 = observer.wants_timings().then(Instant::now);
    let file = if exec.forensic {
        let opts = erek_hbc::DecodeOptions {
            mode: erek_hbc::DecodeMode::Forensic,
            ..erek_hbc::DecodeOptions::default()
        };
        let file = erek_hbc::HbcFile::decode_with_options(&bytes, opts).map_err(|e| {
            ErekError::new(
                ErrorStage::Decode,
                ErrorCode::Decode,
                format!("failed to decode {name} ({provenance}): {e}"),
            )
            .with_module(name, provenance)
            .with_source(e)
        })?;
        emit_hbc_forensic_diagnostics(name, provenance, &file.diagnostics, observer);
        file
    } else {
        erek_hbc::HbcFile::decode(&bytes).map_err(|e| {
            ErekError::new(
                ErrorStage::Decode,
                ErrorCode::Decode,
                format!("failed to decode {name} ({provenance}): {e}"),
            )
            .with_module(name, provenance)
            .with_source(e)
        })?
    };
    drop(bytes);
    if let Some(start) = t0 {
        observer.on_phase_timing(PhaseTiming {
            label: name.to_string(),
            phase: "decode",
            elapsed: start.elapsed(),
        });
    }
    Ok(file)
}

/// Decode `bytes`, lift to SSA IR with `lift_opts` (including non-mutating
/// forensic function/handler repair and optional [`erek_ir::BytecodeProvenance`]
/// capture), and immediately drop both `bytes: Arc<[u8]>` and the intermediate
/// [`erek_hbc::HbcFile`] before returning [`erek_hbc_ir::lift::LiftOutput`].
pub fn lift_hbc_report_arc(
    bytes: Arc<[u8]>,
    name: &str,
    provenance: &str,
    lift_opts: &erek_hbc_ir::lift::LiftOptions,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<erek_hbc_ir::lift::LiftOutput> {
    let mut exec = exec;
    exec.forensic |= lift_opts.forensic;
    let file = decode_hbc_arc(bytes, name, provenance, exec, observer)?;
    let mut opts = *lift_opts;
    opts.forensic = exec.forensic;
    let t_lift = observer.wants_timings().then(Instant::now);
    let lift_call = || {
        erek_hbc_ir::lift::lift_hbc_report(&file, opts).map_err(|e| {
            ErekError::new(
                ErrorStage::Lift,
                ErrorCode::Lift,
                format!("failed to lift {name} ({provenance}): {e}"),
            )
            .with_module(name, provenance)
            .with_source(e)
        })
    };
    let report = if opts.parallel {
        crate::observer::PoolConfig::run_with_jobs(None, lift_call)?
    } else {
        lift_call()?
    };
    if opts.forensic {
        for d in &report.diagnostics {
            observer.on_forensic_warning(ForensicWarning {
                module: name.to_string(),
                provenance: provenance.to_string(),
                kind: d.category().to_string(),
                offset: Some(d.function_offset as usize),
                message: d.to_string(),
            });
        }
    }
    if let Some(start) = t_lift {
        observer.on_phase_timing(PhaseTiming {
            label: name.to_string(),
            phase: "lift",
            elapsed: start.elapsed(),
        });
    }
    drop(file);
    Ok(report)
}

/// Decode `bytes`, lift to SSA IR with `lift_opts`, and immediately drop both
/// `bytes: Arc<[u8]>` and the intermediate [`erek_hbc::HbcFile`] before returning
/// [`erek_ir::Module`].
pub fn lift_hbc_arc(
    bytes: Arc<[u8]>,
    name: &str,
    provenance: &str,
    lift_opts: erek_hbc_ir::lift::LiftOptions,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<erek_ir::Module> {
    lift_hbc_report_arc(bytes, name, provenance, &lift_opts, exec, observer).map(|out| out.module)
}

/// Decode and lift an owned [`InputModule`] according to `request`, immediately
/// releasing both `input.abc` (`Arc<[u8]>`) and the decoded `.abc` / `.hbc`
/// container before returning [`LiftedModuleOutput`].
pub fn lift_module(
    input: InputModule,
    request: LiftRequest,
    observer: &mut dyn PipelineObserver,
) -> Result<LiftedModuleOutput> {
    let InputModule {
        name,
        kind,
        abc,
        module_json,
        provenance,
    } = input;
    let forensic = request.recovery.is_forensic();
    let exec = ExecOptions { forensic };
    let retain_tail_capacity = request.capacity.retain_tail_capacity();

    match kind {
        erek_pkg::BytecodeKind::Abc => {
            let opts = erek_abc_ir::lift::LiftOptions {
                retain_tail_capacity,
                parallel: request.parallel,
                forensic,
                capture_bytecode_spans: request.capture_bytecode_spans,
            };
            let report = lift_abc_report_arc(abc, &name, &provenance, &opts, exec, observer)?;
            Ok(LiftedModuleOutput {
                name,
                kind,
                provenance,
                module_json,
                module: report.module,
                bytecode_spans: report.bytecode_spans,
            })
        }
        erek_pkg::BytecodeKind::Hbc | erek_pkg::BytecodeKind::HbcDelta => {
            let opts = erek_hbc_ir::lift::LiftOptions {
                retain_tail_capacity: retain_tail_capacity || request.recover_metro,
                parallel: request.parallel,
                max_sld_elements: erek_hbc_ir::lift::DEFAULT_MAX_SLD_ELEMENTS,
                forensic,
                capture_bytecode_spans: request.capture_bytecode_spans,
            };
            let report = lift_hbc_report_arc(abc, &name, &provenance, &opts, exec, observer)?;
            let mut module = report.module;
            if request.recover_metro {
                erek_model_rn::recover_metro_modules(&mut module);
                if !retain_tail_capacity {
                    shrink_module_to_fit(&mut module);
                }
            }
            Ok(LiftedModuleOutput {
                name,
                kind,
                provenance,
                module_json,
                module,
                bytecode_spans: report.bytecode_spans,
            })
        }
    }
}

/// Compact excess `Vec` tail capacity on an [`erek_ir::Module`] intended for
/// long-lived read-only retention.
pub(crate) fn shrink_module_to_fit(module: &mut erek_ir::Module) {
    for cls in &mut module.classes {
        cls.interfaces.shrink_to_fit();
        cls.fields.shrink_to_fit();
        cls.methods.shrink_to_fit();
        cls.annotations.shrink_to_fit();
    }
    for rec in &mut module.module_records {
        if let Some(esm) = rec.as_esm_mut() {
            esm.imports.shrink_to_fit();
            esm.exports.shrink_to_fit();
            esm.module_requests.shrink_to_fit();
        }
    }
    module.classes.shrink_to_fit();
    module.module_records.shrink_to_fit();
    module.functions.shrink_to_fit();
    module.blocks.shrink_to_fit();
    module.insts.shrink_to_fit();
    module.values.shrink_to_fit();
    module.imports.shrink_to_fit();
    module.exports.shrink_to_fit();
    module.module_requests.shrink_to_fit();
}

/// Unified `.abc` / `.hbc` decode + SSA lift helper over raw module parts,
/// optionally running [`erek_model_rn::recover_metro_modules`] on `.hbc` inputs.
#[allow(
    clippy::too_many_arguments,
    reason = "unpacked InputModule fields plus lift toggles and observer avoid cloning metadata"
)]
pub fn lift_module_parts(
    kind: erek_pkg::BytecodeKind,
    bytes: Arc<[u8]>,
    name: &str,
    provenance: &str,
    retain_tail_capacity: bool,
    recover_metro: bool,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<erek_ir::Module> {
    let req = LiftRequest {
        capacity: if retain_tail_capacity {
            CapacityPolicy::RetainTailCapacity
        } else {
            CapacityPolicy::Compact
        },
        recovery: RecoveryPolicy::from_forensic(exec.forensic),
        recover_metro,
        capture_bytecode_spans: false,
        parallel: true,
    };
    let input = InputModule {
        name: name.to_string(),
        kind,
        abc: bytes,
        module_json: None,
        provenance: provenance.to_string(),
    };
    lift_module(input, req, observer).map(|out| out.module)
}

/// Unified owned [`InputModule`] -> [`erek_ir::Module`] lift helper.
pub fn lift_module_owned(
    module: InputModule,
    retain_tail_capacity: bool,
    recover_metro: bool,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<erek_ir::Module> {
    let req = LiftRequest {
        capacity: if retain_tail_capacity {
            CapacityPolicy::RetainTailCapacity
        } else {
            CapacityPolicy::Compact
        },
        recovery: RecoveryPolicy::from_forensic(exec.forensic),
        recover_metro,
        capture_bytecode_spans: false,
        parallel: true,
    };
    lift_module(module, req, observer).map(|out| out.module)
}

#[cfg(test)]
mod tests {
    use std::error::Error as _;

    use super::*;
    use crate::observer::NoopObserver;

    #[test]
    fn lift_module_drops_raw_abc_backing_and_captures_optional_spans() {
        use erek_abc::isa::Bytecode;
        use erek_abc::{AccessFlags, Builder, Type};

        let mut b = Builder::new();
        b.set_api(12, "");
        let cls = b.add_global_class();
        let proto = b.create_proto(Type::Void, &[]);
        let code = erek_abc::isa::encode(&[Bytecode::Returnundefined])
            .unwrap()
            .code;
        b.class_add_method(cls, "func_main_0", proto, AccessFlags::STATIC, &code, 2, 3);
        b.deduplicate();
        let abc: Arc<[u8]> = Arc::from(b.finalize().expect("finalize"));
        let weak = Arc::downgrade(&abc);
        assert_eq!(weak.strong_count(), 1);

        let input = InputModule {
            name: "drop_probe".to_string(),
            kind: erek_pkg::BytecodeKind::Abc,
            abc,
            module_json: None,
            provenance: "drop_probe.abc".to_string(),
        };
        let out = lift_module(
            input,
            LiftRequest::new().with_bytecode_spans(true),
            &mut NoopObserver,
        )
        .expect("lift_module must succeed");

        assert_eq!(
            weak.strong_count(),
            0,
            "raw .abc Arc<[u8]> must reach strong_count == 0 immediately upon lift_module return"
        );
        assert_eq!(out.module.functions.len(), 1);
        assert!(
            out.bytecode_spans
                .as_ref()
                .is_some_and(|sp| sp.span_count() >= 1)
        );
    }

    #[test]
    fn decode_and_lift_errors_preserve_typed_codec_and_bridge_sources() {
        let bad_abc = InputModule {
            name: "bad".to_string(),
            kind: erek_pkg::BytecodeKind::Abc,
            abc: Arc::from(&b"notpanda"[..]),
            module_json: None,
            provenance: "bad.abc".to_string(),
        };
        let err = lift_module(bad_abc, LiftRequest::new(), &mut NoopObserver).unwrap_err();
        assert_eq!(err.stage(), ErrorStage::Decode);
        assert_eq!(err.code(), ErrorCode::Decode);
        assert!(
            err.source()
                .and_then(|s| s.downcast_ref::<erek_abc::Error>())
                .is_some()
        );
    }

    #[test]
    fn forensic_lift_abc_arc_strips_anomalous_body_on_static_abstract_and_native_decls() {
        use crate::observer::CollectedDiagnostics;
        use erek_abc::isa::StaticBytecode;
        use erek_abc::static_builder::StaticType;
        use erek_abc::{AccessFlags, StaticAbcBuilder};

        let mut sb = StaticAbcBuilder::new();
        let cls = sb.add_class(
            "Lpkg/Anomalous;",
            AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
        );
        let proto = sb.add_proto(StaticType::Void, &[]);
        let m_abs = sb.add_method(
            cls,
            "absWithBody",
            proto,
            AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
        );
        sb.method_set_body(m_abs, 0, 1, &[StaticBytecode::ReturnVoid])
            .expect("attach anomalous body to abstract method");
        let m_fast_native = sb.add_method(
            cls,
            "fastNativeWithBody",
            proto,
            AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::FAST_NATIVE,
        );
        sb.method_set_body(m_fast_native, 0, 0, &[StaticBytecode::ReturnVoid])
            .expect("attach anomalous body to fast_native method");
        let raw_abc: Arc<[u8]> = Arc::from(sb.finalize().expect("finalize static abc"));

        let strict_err = lift_abc_arc(
            Arc::clone(&raw_abc),
            "anomalous_static",
            "anomalous_static.abc",
            &erek_abc_ir::lift::LiftOptions::default(),
            ExecOptions::default(),
            &mut NoopObserver,
        )
        .expect_err("strict lift_abc_arc must reject body on abstract/fast_native declaration");
        assert!(
            strict_err.to_string().contains("bodyless")
                && strict_err.to_string().contains("must not carry a body"),
            "unexpected strict error: {strict_err}"
        );
        assert!(
            strict_err
                .source()
                .and_then(|s| s.downcast_ref::<erek_abc_ir::LiftError>())
                .is_some()
        );

        let mut obs = CollectedDiagnostics::new();
        let ir = lift_abc_arc(
            raw_abc,
            "anomalous_static",
            "anomalous_static.abc",
            &erek_abc_ir::lift::LiftOptions::default(),
            ExecOptions { forensic: true },
            &mut obs,
        )
        .expect("forensic lift_abc_arc must strip anomalous bodies and lift cleanly");
        assert!(
            erek_ir::verify_module(&ir).is_ok(),
            "forensic lifted module must pass verify_module"
        );
        let body_warnings = obs
            .warnings
            .iter()
            .filter(|w| w.kind == "method_body")
            .count();
        assert_eq!(body_warnings, 2);
    }

    #[test]
    fn lift_report_arc_forwards_hbc_forensic_warnings_and_captures_spans() {
        use crate::observer::CollectedDiagnostics;
        use erek_hbc::isa::{HbcOp, HbcVersion, Reg};
        use erek_hbc::{ExceptionHandlerInfo, FunctionSpec, HbcBuilder};

        let mut hb = HbcBuilder::new(HbcVersion::V99);
        let gid = hb.add_identifier("global");
        let mut f0 = FunctionSpec::new(
            gid,
            1,
            2,
            vec![
                HbcOp::LoadConstInt {
                    dst: Reg(0),
                    value: 7,
                },
                HbcOp::Ret { value: Reg(0) },
            ],
        );
        f0.exception_handlers.push(ExceptionHandlerInfo {
            start: 0,
            end: 2,
            target: 999,
        });
        hb.add_function(f0);
        let mut raw_hbc = hb.build().expect("build hbc");
        let last = raw_hbc.len() - 1;
        raw_hbc[last] ^= 0xff;

        let mut obs = CollectedDiagnostics::new();
        let report = lift_hbc_report_arc(
            Arc::from(raw_hbc),
            "bad_eh",
            "bad_eh.hbc",
            &erek_hbc_ir::lift::LiftOptions {
                forensic: true,
                capture_bytecode_spans: true,
                ..erek_hbc_ir::lift::LiftOptions::default()
            },
            ExecOptions::default(),
            &mut obs,
        )
        .expect("forensic lift_hbc_report_arc must filter invalid exception handler");
        assert!(erek_ir::verify_module(&report.module).is_ok());
        assert!(
            obs.warnings.iter().any(|w| w.kind == "footer_hash")
                && obs.warnings.iter().any(|w| w.kind == "exception_handler"),
            "expected footer_hash + exception_handler ForensicWarnings, got: {:?}",
            obs.warnings
        );
        let spans = report
            .bytecode_spans
            .expect("capture_bytecode_spans must populate BytecodeProvenance");
        assert!(
            spans.span_count() >= 2,
            "expected >=2 spans, got {}",
            spans.span_count()
        );
    }
}
