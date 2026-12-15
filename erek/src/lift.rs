//! Terminal-free `.abc` and `.hbc` (`v84`–`v99`) decoding, forensic stubbing,
//! and SSA IR lifting (`ADR-27`, `#125`).
//!
//! Emits structured [`ForensicWarning`]s and optional [`PhaseTiming`]s through
//! [`PipelineObserver`] with zero writes to `stdout` or `stderr`.

use std::sync::Arc;
use std::time::Instant;

use erek_hbc::isa::{DecodedInst, HbcOp, RawMnemonic, Reg};

use crate::error::{ErekError, Result};
use crate::input::InputModule;
use crate::observer::{ExecOptions, ForensicWarning, PhaseTiming, PipelineObserver};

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
            ErekError::processing(format!("failed to decode {name} ({provenance}): {e}"))
        })?;
        emit_abc_forensic_diagnostics(name, provenance, &diagnostics, observer);
        file
    } else {
        erek_abc::decode_lazy(abc).map_err(|e| {
            ErekError::processing(format!("failed to decode {name} ({provenance}): {e}"))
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
    let mut file = decode_abc_arc(abc, name, provenance, exec, observer)?;
    if exec.forensic {
        let is_static_dialect = file.dialect() == Some(erek_abc::Dialect::Static);
        for cls in file.classes.values_mut() {
            for method in &mut cls.methods {
                let is_static_bodyless_decl = is_static_dialect
                    && method.access_flags.intersects(
                        erek_abc::AccessFlags::ABSTRACT
                            | erek_abc::AccessFlags::NATIVE
                            | erek_abc::AccessFlags::FAST_NATIVE
                            | erek_abc::AccessFlags::CRITICAL_NATIVE,
                    );
                if (method.is_external || is_static_bodyless_decl) && method.body.is_some() {
                    observer.on_forensic_warning(ForensicWarning {
                        module: name.to_string(),
                        provenance: provenance.to_string(),
                        kind: "method_body".to_string(),
                        offset: Some(method.offset as usize),
                        message: "unexpected bytecode body on external/abstract/native declaration stripped".to_string(),
                    });
                    method.body = None;
                } else if !method.is_external
                    && !is_static_bodyless_decl
                    && method.body.as_ref().is_none_or(|b| b.insn_count() == 0)
                {
                    if method.body.is_some() {
                        observer.on_forensic_warning(ForensicWarning {
                            module: name.to_string(),
                            provenance: provenance.to_string(),
                            kind: "method_body".to_string(),
                            offset: Some(method.offset as usize),
                            message: "empty bytecode body degraded to external stub".to_string(),
                        });
                    }
                    method.body = None;
                    method.is_external = true;
                }
            }
        }
    }
    let t_lift = observer.wants_timings().then(Instant::now);
    let ir = erek_abc_ir::lift::lift_file_with_options(&file, lift_opts)
        .map_err(|e| ErekError::processing(format!("failed to lift {name} ({provenance}): {e}")))?;
    if let Some(start) = t_lift {
        observer.on_phase_timing(PhaseTiming {
            label: name.to_string(),
            phase: "lift",
            elapsed: start.elapsed(),
        });
    }
    drop(file);
    Ok(ir)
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
        return Err(ErekError::processing(format!(
            "failed to decode {name} ({provenance}): delta-form Hermes bytecode (~HBC_MAGIC) requires base bundle reconstruction"
        )));
    }
    let t0 = observer.wants_timings().then(Instant::now);
    let file = if exec.forensic {
        let opts = erek_hbc::DecodeOptions {
            mode: erek_hbc::DecodeMode::Forensic,
            ..erek_hbc::DecodeOptions::default()
        };
        let file = erek_hbc::HbcFile::decode_with_options(&bytes, opts).map_err(|e| {
            ErekError::processing(format!("failed to decode {name} ({provenance}): {e}"))
        })?;
        emit_hbc_forensic_diagnostics(name, provenance, &file.diagnostics, observer);
        file
    } else {
        erek_hbc::HbcFile::decode(&bytes).map_err(|e| {
            ErekError::processing(format!("failed to decode {name} ({provenance}): {e}"))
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
    let mut file = decode_hbc_arc(bytes, name, provenance, exec, observer)?;
    if exec.forensic {
        for func in &mut file.functions {
            if func.instructions.is_empty() {
                observer.on_forensic_warning(ForensicWarning {
                    module: name.to_string(),
                    provenance: provenance.to_string(),
                    kind: "function_body".to_string(),
                    offset: Some(func.offset as usize),
                    message: format!(
                        "empty or unlinked bytecode body in fn{} degraded to return-undefined stub",
                        func.id.0
                    ),
                });
                func.instructions = vec![
                    DecodedInst {
                        byte_offset: 0,
                        byte_len: 2,
                        raw_opcode: 0,
                        raw_mnemonic: RawMnemonic::LoadConstUndefined,
                        op: HbcOp::LoadConstUndefined { dst: Reg(0) },
                    },
                    DecodedInst {
                        byte_offset: 2,
                        byte_len: 2,
                        raw_opcode: 0,
                        raw_mnemonic: RawMnemonic::Ret,
                        op: HbcOp::Ret { value: Reg(0) },
                    },
                ];
                func.bytecode_size_in_bytes = 4;
                func.frame_size = func.frame_size.max(1);
                func.forensic_unlinked = None;
                func.exception_handlers.clear();
                func.debug_offsets = None;
            } else if !func.exception_handlers.is_empty() {
                let bc_sz = func.bytecode_size_in_bytes;
                let insns = &func.instructions;
                let idx_ok = |off: u32| -> bool {
                    off == bc_sz || insns.binary_search_by_key(&off, |i| i.byte_offset).is_ok()
                };
                func.exception_handlers.retain(|eh| {
                    eh.start <= eh.end
                        && eh.end <= bc_sz
                        && eh.target < bc_sz
                        && idx_ok(eh.start)
                        && idx_ok(eh.end)
                        && idx_ok(eh.target)
                });
            }
        }
    }
    let t_lift = observer.wants_timings().then(Instant::now);
    let ir = erek_hbc_ir::lift::lift_hbc_with_options(&file, lift_opts)
        .map_err(|e| ErekError::processing(format!("failed to lift {name} ({provenance}): {e}")))?;
    if let Some(start) = t_lift {
        observer.on_phase_timing(PhaseTiming {
            label: name.to_string(),
            phase: "lift",
            elapsed: start.elapsed(),
        });
    }
    drop(file);
    Ok(ir)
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
    match kind {
        erek_pkg::BytecodeKind::Abc => {
            let opts = erek_abc_ir::lift::LiftOptions {
                retain_tail_capacity,
                parallel: true,
            };
            lift_abc_arc(bytes, name, provenance, &opts, exec, observer)
        }
        erek_pkg::BytecodeKind::Hbc | erek_pkg::BytecodeKind::HbcDelta => {
            let opts = erek_hbc_ir::lift::LiftOptions {
                retain_tail_capacity: retain_tail_capacity || recover_metro,
                parallel: true,
                ..erek_hbc_ir::lift::LiftOptions::default()
            };
            let mut ir = lift_hbc_arc(bytes, name, provenance, opts, exec, observer)?;
            if recover_metro {
                erek_model_rn::recover_metro_modules(&mut ir);
            }
            Ok(ir)
        }
    }
}

/// Unified owned [`InputModule`] -> [`erek_ir::Module`] lift helper.
pub fn lift_module_owned(
    module: InputModule,
    retain_tail_capacity: bool,
    recover_metro: bool,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<erek_ir::Module> {
    let InputModule {
        name,
        kind,
        abc,
        provenance,
        ..
    } = module;
    lift_module_parts(
        kind,
        abc,
        &name,
        &provenance,
        retain_tail_capacity,
        recover_metro,
        exec,
        observer,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::observer::NoopObserver;

    #[test]
    fn lift_abc_arc_drops_raw_abc_backing_immediately_before_downstream_stages() {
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

        let ir = lift_abc_arc(
            abc,
            "drop_probe",
            "drop_probe.abc",
            &erek_abc_ir::lift::LiftOptions::default(),
            ExecOptions::default(),
            &mut NoopObserver,
        )
        .expect("lift_abc_arc must succeed");

        assert_eq!(
            weak.strong_count(),
            0,
            "raw .abc Arc<[u8]> must reach strong_count == 0 immediately upon lift_abc_arc return"
        );
        assert_eq!(ir.functions.len(), 1);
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
}
