//! `erek extract` — write each module's `.abc` / `.hbc` (and `module.json`) to
//! disk via [`erek::input`] (`ADR-27`, `#125`).

use std::path::Path;

pub use erek::input::ExtractedModule;

use crate::CliError;

/// Extract every module of the container at `path` into `out_dir`.
///
/// Existing output files are never overwritten unless `force` is `true` — the
/// preflight check runs before any byte is written, so a collision leaves the
/// output directory untouched.
pub fn extract_path(
    path: &Path,
    out_dir: &Path,
    force: bool,
) -> Result<Vec<ExtractedModule>, CliError> {
    Ok(erek::input::extract_path(path, out_dir, force)?)
}

/// In-memory twin of [`extract_path`].
pub fn extract_bytes(
    bytes: &[u8],
    source_name: &str,
    out_dir: &Path,
    force: bool,
) -> Result<Vec<ExtractedModule>, CliError> {
    Ok(erek::input::extract_bytes(
        bytes,
        source_name,
        out_dir,
        force,
    )?)
}

/// Human-readable summary of an extract run (goes to `stdout`).
pub fn render_summary(source_name: &str, out_dir: &Path, modules: &[ExtractedModule]) -> String {
    let mut out = format!(
        "extracted {} module(s) from {source_name} -> {}\n",
        modules.len(),
        out_dir.display()
    );
    for m in modules {
        out.push_str(&format!(
            "  {}: {} bytes -> {}",
            m.name,
            m.abc_size,
            m.abc_path.display()
        ));
        if let Some(json) = &m.json_path {
            out.push_str(&format!(" (+ {})", json.display()));
        }
        out.push('\n');
    }
    out
}
