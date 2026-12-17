//! `erek decompile` — `.abc` or `.hbc` (`v84`–`v99`) bytecode → JavaScript /
//! TypeScript / ArkTS via [`erek::pipeline::decompile`] (`ADR-27`, `#125`, `#148`).

use std::path::{Path, PathBuf};

pub use erek::pipeline::decompile::{
    DecompileOptions, NameRestoration, SplitWriteStats, WrittenArtifact,
};

use crate::input::InputModule;
use crate::{CliError, ExecContext, StderrObserver};

/// Decompile one module to JavaScript / TypeScript / ArkTS text.
pub fn decompile(
    module: &InputModule,
    opts: DecompileOptions,
) -> Result<erek::decompile::DecompiledModule, CliError> {
    Ok(erek::pipeline::decompile::decompile(module, opts)?)
}

/// Stream one decompiled module directly to `out`, returning the number of
/// emitted bytes (`0` if `out` closes early with `BrokenPipe`).
pub fn decompile_to_writer<W: std::io::Write>(
    module: &InputModule,
    opts: DecompileOptions,
    out: W,
) -> Result<usize, CliError> {
    decompile_owned_to_writer(module.clone(), opts, out, ExecContext::default())
}

/// Owned twin of [`decompile_to_writer`] forwarding forensic warnings and
/// optional phase timings through [`ExecContext`].
pub fn decompile_owned_to_writer<W: std::io::Write>(
    module: InputModule,
    opts: DecompileOptions,
    out: W,
    ctx: ExecContext,
) -> Result<usize, CliError> {
    let mut obs = StderrObserver {
        timings: ctx.timings,
    };
    match erek::pipeline::decompile::decompile_owned_to_writer_raw(
        module,
        opts,
        out,
        ctx.exec_options(),
        &mut obs,
    )? {
        Ok(n) => Ok(n),
        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => Ok(0),
        Err(e) => Err(CliError::Tool(format!("failed writing to stdout: {e}"))),
    }
}

/// Stream one decompiled module to `path`, returning the number of emitted
/// bytes. Decodes and lifts `module` before creating or truncating `path` so
/// corrupt or unliftable inputs never leave an empty file on disk.
pub fn decompile_to_path(
    module: &InputModule,
    opts: DecompileOptions,
    path: &Path,
) -> Result<usize, CliError> {
    Ok(erek::pipeline::decompile::decompile_to_path(
        module, opts, path,
    )?)
}

/// Owned twin of [`decompile_to_path`] forwarding forensic warnings and
/// optional phase timings through [`ExecContext`].
pub fn decompile_owned_to_path(
    module: InputModule,
    opts: DecompileOptions,
    path: &Path,
    ctx: ExecContext,
) -> Result<usize, CliError> {
    let mut obs = StderrObserver {
        timings: ctx.timings,
    };
    Ok(erek::pipeline::decompile::decompile_owned_to_path(
        module,
        opts,
        path,
        ctx.exec_options(),
        &mut obs,
    )?)
}

/// Decompile one module into a multi-file directory tree (`--split-modules`).
pub fn decompile_split(
    module: &InputModule,
    opts: DecompileOptions,
) -> Result<erek::decompile::SplitDecompiledModule, CliError> {
    Ok(erek::pipeline::decompile::decompile_split(module, opts)?)
}

/// Write a split module tree under `out_dir`, enforcing relative-path containment.
pub fn write_split(
    module: &InputModule,
    out_dir: &Path,
    opts: DecompileOptions,
) -> Result<SplitWriteStats, CliError> {
    Ok(erek::pipeline::decompile::write_split(
        module, out_dir, opts,
    )?)
}

/// Owned twin of [`write_split`] forwarding forensic warnings and optional
/// phase timings through [`ExecContext`].
pub fn write_split_owned(
    module: InputModule,
    out_dir: &Path,
    opts: DecompileOptions,
    ctx: ExecContext,
) -> Result<SplitWriteStats, CliError> {
    let mut obs = StderrObserver {
        timings: ctx.timings,
    };
    Ok(erek::pipeline::decompile::write_split_owned(
        module,
        out_dir,
        opts,
        ctx.exec_options(),
        &mut obs,
    )?)
}

/// Join a POSIX-style relative split-module path (`a/b/c.js`) onto `root`,
/// validating every segment with [`crate::input::is_safe_path_segment`].
pub fn safe_join(root: &Path, rel: &str) -> Result<PathBuf, CliError> {
    Ok(erek::input::safe_join(root, rel)?)
}

/// Write one decompiled module per input module into `out_dir` as
/// `<module-name>.js` (or `<module-name>.ets` for static ArkTS 1.2 `.abc`
/// modules), returning the written artifact summaries.
pub fn write_all(
    modules: &[InputModule],
    out_dir: &Path,
    opts: DecompileOptions,
) -> Result<Vec<WrittenArtifact>, CliError> {
    Ok(erek::pipeline::decompile::write_all(
        modules, out_dir, opts,
    )?)
}

/// Owned twin of [`write_all`] forwarding forensic warnings and optional phase
/// timings through [`ExecContext`].
pub fn write_all_owned(
    modules: Vec<InputModule>,
    out_dir: &Path,
    opts: DecompileOptions,
    ctx: ExecContext,
) -> Result<Vec<WrittenArtifact>, CliError> {
    let mut obs = StderrObserver {
        timings: ctx.timings,
    };
    Ok(erek::pipeline::decompile::write_all_owned(
        modules,
        out_dir,
        opts,
        ctx.exec_options(),
        &mut obs,
    )?)
}
