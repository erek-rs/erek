//! Terminal-free pandasm `.pa` -> `.abc` assembly pipeline (`ADR-27`, `#125`, `#148`).

use std::path::Path;
use std::time::Instant;

use crate::error::{ErekError, ErrorCode, ErrorKind, ErrorStage, Result};
use crate::observer::{NoopObserver, PhaseTiming, PipelineObserver};

/// Assemble pandasm `.pa` text bytes into an `.abc` container.
///
/// When `check` is `true`, re-decodes the emitted `.abc` bytes before returning
/// so any encoder/parser inconsistency surfaces as [`ErrorKind::Processing`].
pub fn assemble(
    pa: &[u8],
    source_name: &str,
    version: Option<erek_abc::Version>,
    check: bool,
) -> Result<Vec<u8>> {
    assemble_with_observer(pa, source_name, version, check, &mut NoopObserver)
}

/// Assemble pandasm `.pa` text bytes into `.abc` bytes, recording an optional
/// `"asm"` [`PhaseTiming`] through `observer`.
pub fn assemble_with_observer(
    pa: &[u8],
    source_name: &str,
    version: Option<erek_abc::Version>,
    check: bool,
    observer: &mut dyn PipelineObserver,
) -> Result<Vec<u8>> {
    let t0 = observer.wants_timings().then(Instant::now);
    let file = match version {
        Some(v) => erek_abc::pandasm::parse_file_with_version(pa, v),
        None => erek_abc::pandasm::parse_file(pa),
    }
    .map_err(|e| {
        ErekError::new(
            ErrorStage::Assemble,
            ErrorCode::Assemble,
            format!("{source_name}: parse failed: {e}"),
        )
        .with_source(e)
    })?;
    let abc = erek_abc::encode(&file).map_err(|e| match e {
        erek_abc::Error::UnsupportedOutputVersion(_) => ErekError::with_kind(
            ErrorKind::User,
            ErrorStage::Encode,
            ErrorCode::InvalidArgument,
            format!("{source_name}: encode failed: {e}"),
        )
        .with_source(e),
        other => ErekError::new(
            ErrorStage::Encode,
            ErrorCode::Encode,
            format!("{source_name}: encode failed: {other}"),
        )
        .with_source(other),
    })?;
    if check {
        erek_abc::decode(&abc).map_err(|e| {
            ErekError::new(
                ErrorStage::Verify,
                ErrorCode::Verify,
                format!("{source_name}: --check failed: emitted bytes do not re-decode: {e}"),
            )
            .with_source(e)
        })?;
    }
    if let Some(start) = t0 {
        observer.on_phase_timing(PhaseTiming {
            label: source_name.to_string(),
            phase: "asm",
            elapsed: start.elapsed(),
        });
    }
    Ok(abc)
}

/// Read pandasm `.pa` text from `input` on disk and assemble it into `.abc` bytes.
pub fn assemble_path(
    input: &Path,
    version: Option<erek_abc::Version>,
    check: bool,
    observer: &mut dyn PipelineObserver,
) -> Result<Vec<u8>> {
    let pa = std::fs::read(input).map_err(|e| {
        ErekError::new(
            ErrorStage::Input,
            ErrorCode::InputIo,
            format!("cannot read {}: {e}", input.display()),
        )
        .with_source(e)
    })?;
    assemble_with_observer(&pa, &input.display().to_string(), version, check, observer)
}
