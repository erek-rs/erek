//! `erek asm` — assemble pandasm `.pa` text into an `.abc` file via
//! [`erek::pipeline::asm`] (`design/cli.md` §2, `ADR-11`, `ADR-27`, `#125`).

use std::path::{Path, PathBuf};

use crate::CliError;

/// Assemble one pandasm text slice into `.abc` bytes.
pub fn assemble(
    pa: &[u8],
    source_name: &str,
    version: Option<erek::abc::Version>,
    check: bool,
) -> Result<Vec<u8>, CliError> {
    Ok(erek::pipeline::asm::assemble(
        pa,
        source_name,
        version,
        check,
    )?)
}

/// Run the command: read `input`, assemble, and write the `.abc` bytes.
pub fn run_asm(
    input: &Path,
    output: Option<&PathBuf>,
    version: Option<erek::abc::Version>,
    check: bool,
) -> Result<(), CliError> {
    let abc = erek::pipeline::asm::assemble_path(input, version, check, &mut erek::NoopObserver)?;
    match output {
        Some(path) => {
            std::fs::write(path, &abc)
                .map_err(|e| CliError::Tool(format!("cannot write {}: {e}", path.display())))?;
            crate::write_stdout_fmt_line(format_args!(
                "{} bytes -> {}",
                abc.len(),
                path.display()
            ))?;
        }
        None => {
            crate::write_stdout_bytes(&abc)?;
        }
    }
    Ok(())
}
