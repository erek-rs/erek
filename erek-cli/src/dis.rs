//! `erek dis` — disassemble `.abc` to pandasm `.pa` text or `.hbc` (`v84`–`v99`)
//! to Hermes `.hasm` text via [`erek::pipeline::dis`] (`ADR-27`, `#125`, `#148`).

use std::path::Path;

pub use erek::pipeline::WrittenArtifact;

use crate::input::InputModule;
use crate::{CliError, ExecContext, StderrObserver};

/// Disassemble one module to `.pa` (`.abc`) or `.hasm` (`.hbc`) text bytes.
pub fn disassemble(module: &InputModule) -> Result<Vec<u8>, CliError> {
    Ok(erek::pipeline::dis::disassemble(module)?)
}

/// Stream disassembled `.pa` / `.hasm` text of `module` directly to `out`, returning
/// the number of emitted bytes (`0` if `out` closes early with `BrokenPipe`).
pub fn disassemble_to_writer<W: std::io::Write>(
    module: &InputModule,
    out: W,
) -> Result<usize, CliError> {
    disassemble_owned_to_writer(module.clone(), out, ExecContext::default())
}

/// Owned twin of [`disassemble_to_writer`] forwarding forensic warnings and
/// optional phase timings through [`ExecContext`].
pub fn disassemble_owned_to_writer<W: std::io::Write>(
    module: InputModule,
    out: W,
    ctx: ExecContext,
) -> Result<usize, CliError> {
    let mut obs = StderrObserver {
        timings: ctx.timings,
    };
    match erek::pipeline::dis::disassemble_owned_to_writer_raw(
        module,
        out,
        ctx.exec_options(),
        &mut obs,
    )? {
        Ok(n) => Ok(n),
        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => Ok(0),
        Err(e) => Err(CliError::Tool(format!("failed writing to stdout: {e}"))),
    }
}

/// Stream disassembled `.pa` / `.hasm` text of `module` to `path`, returning the
/// number of emitted bytes. Decodes `module` before creating or truncating
/// `path` so corrupt inputs never leave an empty file on disk.
pub fn disassemble_to_path(module: &InputModule, path: &Path) -> Result<usize, CliError> {
    Ok(erek::pipeline::dis::disassemble_to_path(module, path)?)
}

/// Owned twin of [`disassemble_to_path`] forwarding forensic warnings and
/// optional phase timings through [`ExecContext`].
pub fn disassemble_owned_to_path(
    module: InputModule,
    path: &Path,
    ctx: ExecContext,
) -> Result<usize, CliError> {
    let mut obs = StderrObserver {
        timings: ctx.timings,
    };
    Ok(erek::pipeline::dis::disassemble_owned_to_path(
        module,
        path,
        ctx.exec_options(),
        &mut obs,
    )?)
}

/// Write one `<module>.pa` (`.abc`) or `<module>.hasm` (`.hbc`) per module into `out_dir`.
pub fn write_all(
    modules: &[InputModule],
    out_dir: &Path,
) -> Result<Vec<WrittenArtifact>, CliError> {
    Ok(erek::pipeline::dis::write_all(modules, out_dir)?)
}

/// Owned twin of [`write_all`] forwarding forensic warnings and optional phase
/// timings through [`ExecContext`].
pub fn write_all_owned(
    modules: Vec<InputModule>,
    out_dir: &Path,
    ctx: ExecContext,
) -> Result<Vec<WrittenArtifact>, CliError> {
    let mut obs = StderrObserver {
        timings: ctx.timings,
    };
    Ok(erek::pipeline::dis::write_all_owned(
        modules,
        out_dir,
        ctx.exec_options(),
        &mut obs,
    )?)
}

/// Print raw bytes to `stdout` (the text may not be UTF-8).
pub fn print_raw(bytes: &[u8]) -> Result<(), CliError> {
    crate::write_stdout_bytes(bytes)
}
