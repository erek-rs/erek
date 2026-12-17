//! Terminal-free header summary & bytecode verification pipeline (`erek info`)
//! over `.abc` and `.hbc` (`v84`–`v99`) modules (`ADR-27`, `#125`, `#148`).

use std::time::Instant;

use erek_abc::{FileSummary, FileType, VerifySummary};
use serde::Serialize;

use crate::error::{ErekError, ErrorCode, ErrorStage, Result};
use crate::input::InputModule;
use crate::lift::hex_lower_20;
use crate::observer::{NoopObserver, PhaseTiming, PipelineObserver};

/// Machine-readable per-module summary report.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct InfoReport {
    /// Module name (container provenance or file stem).
    pub module: String,
    /// Container/file provenance chain.
    pub provenance: String,
    /// Input bytecode payload size in bytes.
    pub input_bytes: usize,
    /// File-format version (`major.minor.patch.build` for `.abc`, `hbc-v<N>` for `.hbc`).
    pub format_version: String,
    /// `static` / `dynamic` / `invalid` (`.abc` header) or `hermes` (`.hbc`).
    pub file_type: String,
    /// `.abc` header checksum field (`0` on `.hbc`; see [`HbcCounts::footer_sha1`]).
    pub checksum: u32,
    /// Header-declared `.abc` file size, or fixed `BytecodeFileHeader` size (`128`) on `.hbc`.
    pub header_size: u32,
    /// Entity counts over the decoded container model.
    pub counts: Counts,
    /// Present only when full verification (`verify = true`) ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verify: Option<VerifyReport>,
}

/// Entity counts of the decoded `.abc` or `.hbc` container.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Counts {
    /// Interned strings.
    pub strings: usize,
    /// Class records (including external references).
    pub classes: usize,
    /// Classes external to this file (descriptors only).
    pub external_classes: usize,
    /// Methods across all classes.
    pub methods: usize,
    /// Methods carrying a bytecode body.
    pub methods_with_body: usize,
    /// Fields across all classes.
    pub fields: usize,
    /// `.abc` literal arrays, including nested ones recovered at decode (`0` on `.hbc`).
    pub literal_arrays: usize,
    /// `.abc` entity-index entries (`0` on `.hbc`).
    pub entity_index_entries: usize,
    /// Methods with debug info (or `1` when an `.hbc` container carries `DebugInfo`).
    pub debug_infos: usize,
    /// Strings with lossy MUTF-8 forms preserved verbatim (lone surrogates).
    pub lossy_strings: usize,
    /// Hermes-specific table counts and SHA-1 footer digest (present on `.hbc` inputs).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hbc: Option<HbcCounts>,
}

/// Hermes-specific container counts and SHA-1 footer digest (`.hbc` `v84`–`v99`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct HbcCounts {
    /// Compiled `RegExp` table entries (`regExpCount`).
    pub reg_exps: usize,
    /// `BigInt` table entries (`bigIntCount`, `0` in `v84`/`v85`).
    pub bigints: usize,
    /// CommonJS module table entries (`cjsModuleCount`).
    pub cjs_modules: usize,
    /// Function source table entries (`functionSourceCount`).
    pub function_sources: usize,
    /// Sniffed Hermes `v98` sub-variant (`"early"` or `"release"`), omitted on other versions.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub v98_variant: Option<&'static str>,
    /// Hermes V1 (`v98`–`v99`) object shape table entries (`objShapeTableCount`; `0` in `v84`–`v96`).
    pub obj_shape_tables: usize,
    /// Hermes V1 (`v98` Release / `v99`) `StringSwitchImm` table count (`numStringSwitchImms`; `0` otherwise).
    pub string_switch_imms: usize,
    /// 20-byte `BytecodeFileFooter` SHA-1 digest as 40 lowercase hex characters.
    pub footer_sha1: String,
}

/// Explicit bytecode & debug-metadata verification verdict (`verify = true`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct VerifyReport {
    /// Methods whose bytecode stream was fully decoded.
    pub methods_checked: usize,
    /// Total instructions decoded across all method bodies.
    pub instructions_decoded: usize,
    /// Verification verdict (`"ok"` when `report` returns `Ok`).
    pub verdict: &'static str,
}

/// Inspect one [`InputModule`] and build its [`InfoReport`].
///
/// When `verify` is `true`, full streaming bytecode, checksum/SHA-1 footer, and
/// debug-info verification runs and any failure returns [`crate::ErrorKind::Processing`].
pub fn report(module: &InputModule, verify: bool) -> Result<InfoReport> {
    report_with_observer(module, verify, &mut NoopObserver)
}

/// Inspect one [`InputModule`] and build its [`InfoReport`], reporting optional
/// `"info"` [`PhaseTiming`] through `observer`.
pub fn report_with_observer(
    module: &InputModule,
    verify: bool,
    observer: &mut dyn PipelineObserver,
) -> Result<InfoReport> {
    let t0 = observer.wants_timings().then(Instant::now);
    let stage = if verify {
        ErrorStage::Verify
    } else {
        ErrorStage::Decode
    };
    let code = if verify {
        ErrorCode::Verify
    } else {
        ErrorCode::Decode
    };
    let rep = match module.kind {
        erek_pkg::BytecodeKind::Abc => {
            let summary: FileSummary =
                erek_abc::inspect_summary(&module.abc, verify).map_err(|e| {
                    ErekError::new(
                        stage,
                        code,
                        format!(
                            "failed to decode {} ({}): {e}",
                            module.name, module.provenance
                        ),
                    )
                    .with_module(&module.name, &module.provenance)
                    .with_source(e)
                })?;
            build_report(&module.name, &module.provenance, module.abc.len(), summary)
        }
        erek_pkg::BytecodeKind::Hbc | erek_pkg::BytecodeKind::HbcDelta => {
            report_hbc(&module.name, &module.provenance, &module.abc, verify)?
        }
    };
    if let Some(start) = t0 {
        observer.on_phase_timing(PhaseTiming {
            label: module.name.clone(),
            phase: "info",
            elapsed: start.elapsed(),
        });
    }
    Ok(rep)
}

/// Inspect a Meta Hermes `.hbc` byte buffer (`v84`–`v99`) and build its [`InfoReport`].
pub fn report_hbc(name: &str, provenance: &str, bytes: &[u8], verify: bool) -> Result<InfoReport> {
    if erek_pkg::detect_bytecode_kind(bytes) == Some(erek_pkg::BytecodeKind::HbcDelta) {
        return Err(ErekError::new(
            ErrorStage::Decode,
            ErrorCode::Decode,
            format!(
                "failed to decode {name} ({provenance}): delta-form Hermes bytecode (~HBC_MAGIC) requires base bundle reconstruction"
            ),
        )
        .with_module(name, provenance));
    }
    let summary = erek_hbc::inspect_summary(bytes).map_err(|e| {
        ErekError::new(
            ErrorStage::Decode,
            ErrorCode::Decode,
            format!("failed to decode {name} ({provenance}): {e}"),
        )
        .with_module(name, provenance)
        .with_source(e)
    })?;
    let verify_report = if verify {
        let file = erek_hbc::HbcFile::decode(bytes).map_err(|e| {
            ErekError::new(
                ErrorStage::Verify,
                ErrorCode::Verify,
                format!("failed to decode {name} ({provenance}): {e}"),
            )
            .with_module(name, provenance)
            .with_source(e)
        })?;
        let methods_checked = file.functions.len();
        let instructions_decoded = file.functions.iter().map(|f| f.instructions.len()).sum();
        Some(VerifyReport {
            methods_checked,
            instructions_decoded,
            verdict: "ok",
        })
    } else {
        None
    };

    let hdr = &summary.header;

    Ok(InfoReport {
        module: name.to_string(),
        provenance: provenance.to_string(),
        input_bytes: bytes.len(),
        format_version: format!("hbc-v{}", hdr.version.as_u32()),
        file_type: "hermes".to_string(),
        checksum: 0,
        header_size: erek_hbc::HEADER_SIZE as u32,
        counts: Counts {
            strings: hdr.string_count as usize,
            classes: 1 + hdr.cjs_module_count as usize,
            external_classes: 0,
            methods: hdr.function_count as usize,
            methods_with_body: hdr.function_count as usize,
            fields: 0,
            literal_arrays: 0,
            entity_index_entries: 0,
            debug_infos: usize::from(hdr.debug_info_offset != 0),
            lossy_strings: 0,
            hbc: Some(HbcCounts {
                reg_exps: hdr.regexp_count as usize,
                bigints: hdr.bigint_count as usize,
                cjs_modules: hdr.cjs_module_count as usize,
                function_sources: hdr.function_source_count as usize,
                v98_variant: hdr.v98_variant.map(|v| match v {
                    erek_hbc::V98Variant::Early => "early",
                    erek_hbc::V98Variant::Release => "release",
                }),
                obj_shape_tables: hdr.obj_shape_table_count as usize,
                string_switch_imms: hdr.num_string_switch_imms as usize,
                footer_sha1: hex_lower_20(&summary.footer_hash),
            }),
        },
        verify: verify_report,
    })
}

/// Zero-copy twin of [`report`] over an `.abc` buffer whose trailing 16 bytes
/// are `[0u8; 16]` (`logical_len = padded_abc.len() - 16`), delegating to
/// [`erek_abc::inspect_summary_zeropadded`].
pub fn report_zeropadded(
    name: &str,
    provenance: &str,
    padded_abc: &[u8],
    verify: bool,
) -> Result<InfoReport> {
    let stage = if verify {
        ErrorStage::Verify
    } else {
        ErrorStage::Decode
    };
    let code = if verify {
        ErrorCode::Verify
    } else {
        ErrorCode::Decode
    };
    let summary: FileSummary =
        erek_abc::inspect_summary_zeropadded(padded_abc, verify).map_err(|e| {
            ErekError::new(
                stage,
                code,
                format!("failed to decode {name} ({provenance}): {e}"),
            )
            .with_module(name, provenance)
            .with_source(e)
        })?;
    Ok(build_report(
        name,
        provenance,
        padded_abc.len().saturating_sub(16),
        summary,
    ))
}

fn build_report(
    name: &str,
    provenance: &str,
    input_bytes: usize,
    summary: FileSummary,
) -> InfoReport {
    let verify_report = summary.verify.map(
        |VerifySummary {
             methods_checked,
             instructions_decoded,
         }| VerifyReport {
            methods_checked,
            instructions_decoded,
            verdict: "ok",
        },
    );

    let file_type = match summary.file_type {
        FileType::Static => "static",
        FileType::Dynamic => "dynamic",
        FileType::Invalid => "invalid",
    };

    InfoReport {
        module: name.to_string(),
        provenance: provenance.to_string(),
        input_bytes,
        format_version: summary.version.to_string(),
        file_type: file_type.to_string(),
        checksum: summary.checksum,
        header_size: summary.size,
        counts: Counts {
            strings: summary.strings,
            classes: summary.classes,
            external_classes: summary.external_classes,
            methods: summary.methods,
            methods_with_body: summary.methods_with_body,
            fields: summary.fields,
            literal_arrays: summary.literal_arrays,
            entity_index_entries: summary.entity_index_entries,
            debug_infos: summary.debug_infos,
            lossy_strings: summary.lossy_strings,
            hbc: None,
        },
        verify: verify_report,
    }
}
