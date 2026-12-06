//! `erek rewrite` — rewrite `.abc` or `.hbc` (`v84`–`v99` → `v99`) through the
//! full IR pipeline (`decode → lift → [opt] → lower → encode`), delegating to
//! [`erek::pipeline::rewrite`] (`design/cli.md` §2, `ADR-27`, `#125`).

use std::path::{Path, PathBuf};

pub use erek::pipeline::rewrite::{RewriteOptions, RewriteStats, RewrittenModule};

use crate::input::InputModule;
use crate::{CliError, StderrObserver};

/// Rewrite one module through `decode → lift → [opt] → lower → encode`.
pub fn rewrite(module: &InputModule, opts: RewriteOptions) -> Result<RewrittenModule, CliError> {
    Ok(erek::pipeline::rewrite::rewrite(module, opts)?)
}

/// Owned twin of [`rewrite`] forwarding optional phase timings to `stderr`.
pub fn rewrite_owned(
    module: InputModule,
    opts: RewriteOptions,
    timings: bool,
) -> Result<RewrittenModule, CliError> {
    let mut obs = StderrObserver { timings };
    Ok(erek::pipeline::rewrite::rewrite_owned(
        module, opts, &mut obs,
    )?)
}

/// Rewrite every module and write one `<name>.abc` or `<name>.hbc` per module
/// into `out_dir`.
pub fn write_all(
    modules: &[InputModule],
    out_dir: &Path,
    opts: RewriteOptions,
) -> Result<Vec<(String, PathBuf, usize)>, CliError> {
    Ok(erek::pipeline::rewrite::write_all(modules, out_dir, opts)?)
}

/// Owned twin of [`write_all`] forwarding optional phase timings to `stderr`.
pub fn write_all_owned(
    modules: Vec<InputModule>,
    out_dir: &Path,
    opts: RewriteOptions,
    timings: bool,
) -> Result<Vec<(String, PathBuf, usize)>, CliError> {
    let mut obs = StderrObserver { timings };
    Ok(erek::pipeline::rewrite::write_all_owned(
        modules, out_dir, opts, &mut obs,
    )?)
}
