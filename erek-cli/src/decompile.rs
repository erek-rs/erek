//! `erek decompile` — `.abc` or `.hbc` (`v84`–`v99`) bytecode → JavaScript /
//! TypeScript / ArkTS via [`erek::pipeline::decompile`] (`ADR-27`, `#125`).

use std::path::{Path, PathBuf};

pub use erek::pipeline::decompile::DecompileOptions;

use crate::input::InputModule;
use crate::{CliError, ExecContext, StderrObserver};

/// Decompile one module to JavaScript / TypeScript / ArkTS text.
pub fn decompile(
    module: &InputModule,
    opts: DecompileOptions,
) -> Result<erek::decompile::DecompiledModule, CliError> {
    decompile_with_name_cache(module, opts, None)
}

/// Decompile one module with optional OpenHarmony `arkguard` [`erek::NameCache`]
/// symbol restoration.
pub fn decompile_with_name_cache(
    module: &InputModule,
    opts: DecompileOptions,
    name_cache: Option<&erek::NameCache>,
) -> Result<erek::decompile::DecompiledModule, CliError> {
    Ok(erek::pipeline::decompile::decompile_with_name_cache(
        module, opts, name_cache,
    )?)
}

/// Stream one decompiled module directly to `out`, returning the number of
/// emitted bytes (`0` if `out` closes early with `BrokenPipe`).
pub fn decompile_to_writer<W: std::io::Write>(
    module: &InputModule,
    opts: DecompileOptions,
    out: W,
) -> Result<usize, CliError> {
    decompile_to_writer_with_name_cache(module, opts, None, out)
}

/// Stream one decompiled module directly to `out` with optional OpenHarmony
/// `arkguard` [`erek::NameCache`] symbol restoration.
pub fn decompile_to_writer_with_name_cache<W: std::io::Write>(
    module: &InputModule,
    opts: DecompileOptions,
    name_cache: Option<&erek::NameCache>,
    out: W,
) -> Result<usize, CliError> {
    decompile_owned_to_writer_with_name_cache(
        module.clone(),
        opts,
        name_cache,
        out,
        ExecContext::default(),
    )
}

/// Owned twin of [`decompile_to_writer`] forwarding forensic warnings and
/// optional phase timings through [`ExecContext`].
pub fn decompile_owned_to_writer<W: std::io::Write>(
    module: InputModule,
    opts: DecompileOptions,
    out: W,
    ctx: ExecContext,
) -> Result<usize, CliError> {
    decompile_owned_to_writer_with_name_cache(module, opts, None, out, ctx)
}

/// Owned twin of [`decompile_to_writer_with_name_cache`] forwarding forensic
/// warnings and optional phase timings through [`ExecContext`].
pub fn decompile_owned_to_writer_with_name_cache<W: std::io::Write>(
    module: InputModule,
    opts: DecompileOptions,
    name_cache: Option<&erek::NameCache>,
    out: W,
    ctx: ExecContext,
) -> Result<usize, CliError> {
    let mut obs = StderrObserver {
        timings: ctx.timings,
    };
    match erek::pipeline::decompile::decompile_owned_to_writer_raw_with_name_cache(
        module,
        opts,
        name_cache,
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
    decompile_to_path_with_name_cache(module, opts, None, path)
}

/// Stream one decompiled module to `path` with optional OpenHarmony `arkguard`
/// [`erek::NameCache`] symbol restoration.
pub fn decompile_to_path_with_name_cache(
    module: &InputModule,
    opts: DecompileOptions,
    name_cache: Option<&erek::NameCache>,
    path: &Path,
) -> Result<usize, CliError> {
    Ok(
        erek::pipeline::decompile::decompile_to_path_with_name_cache(
            module, opts, name_cache, path,
        )?,
    )
}

/// Owned twin of [`decompile_to_path`] forwarding forensic warnings and
/// optional phase timings through [`ExecContext`].
pub fn decompile_owned_to_path(
    module: InputModule,
    opts: DecompileOptions,
    path: &Path,
    ctx: ExecContext,
) -> Result<usize, CliError> {
    decompile_owned_to_path_with_name_cache(module, opts, None, path, ctx)
}

/// Owned twin of [`decompile_to_path_with_name_cache`] forwarding forensic
/// warnings and optional phase timings through [`ExecContext`].
pub fn decompile_owned_to_path_with_name_cache(
    module: InputModule,
    opts: DecompileOptions,
    name_cache: Option<&erek::NameCache>,
    path: &Path,
    ctx: ExecContext,
) -> Result<usize, CliError> {
    let mut obs = StderrObserver {
        timings: ctx.timings,
    };
    Ok(
        erek::pipeline::decompile::decompile_owned_to_path_with_name_cache(
            module,
            opts,
            name_cache,
            path,
            ctx.exec_options(),
            &mut obs,
        )?,
    )
}

/// Decompile one module into a multi-file directory tree (`--split-modules`).
pub fn decompile_split(
    module: &InputModule,
    opts: DecompileOptions,
) -> Result<erek::decompile::SplitDecompiledModule, CliError> {
    decompile_split_with_name_cache(module, opts, None)
}

/// Decompile one module into a multi-file directory tree (`--split-modules`)
/// with optional OpenHarmony `arkguard` [`erek::NameCache`] symbol and path
/// restoration.
pub fn decompile_split_with_name_cache(
    module: &InputModule,
    opts: DecompileOptions,
    name_cache: Option<&erek::NameCache>,
) -> Result<erek::decompile::SplitDecompiledModule, CliError> {
    Ok(erek::pipeline::decompile::decompile_split_with_name_cache(
        module, opts, name_cache,
    )?)
}

/// Write a split module tree under `out_dir`, enforcing relative-path containment.
pub fn write_split(
    module: &InputModule,
    out_dir: &Path,
    opts: DecompileOptions,
) -> Result<(usize, usize), CliError> {
    write_split_with_name_cache(module, out_dir, opts, None)
}

/// Write a split module tree under `out_dir` with optional OpenHarmony
/// `arkguard` [`erek::NameCache`] symbol and path restoration.
pub fn write_split_with_name_cache(
    module: &InputModule,
    out_dir: &Path,
    opts: DecompileOptions,
    name_cache: Option<&erek::NameCache>,
) -> Result<(usize, usize), CliError> {
    Ok(erek::pipeline::decompile::write_split_with_name_cache(
        module, out_dir, opts, name_cache,
    )?)
}

/// Owned twin of [`write_split`] forwarding forensic warnings and optional
/// phase timings through [`ExecContext`].
pub fn write_split_owned(
    module: InputModule,
    out_dir: &Path,
    opts: DecompileOptions,
    ctx: ExecContext,
) -> Result<(usize, usize), CliError> {
    write_split_owned_with_name_cache(module, out_dir, opts, None, ctx)
}

/// Owned twin of [`write_split_with_name_cache`] forwarding forensic warnings
/// and optional phase timings through [`ExecContext`].
pub fn write_split_owned_with_name_cache(
    module: InputModule,
    out_dir: &Path,
    opts: DecompileOptions,
    name_cache: Option<&erek::NameCache>,
    ctx: ExecContext,
) -> Result<(usize, usize), CliError> {
    let mut obs = StderrObserver {
        timings: ctx.timings,
    };
    Ok(
        erek::pipeline::decompile::write_split_owned_with_name_cache(
            module,
            out_dir,
            opts,
            name_cache,
            ctx.exec_options(),
            &mut obs,
        )?,
    )
}

/// Join a POSIX-style relative split-module path (`a/b/c.js`) onto `root`,
/// validating every segment with [`crate::input::is_safe_path_segment`].
pub fn safe_join(root: &Path, rel: &str) -> Result<PathBuf, CliError> {
    Ok(erek::input::safe_join(root, rel)?)
}

/// Write one decompiled module per input module into `out_dir` as
/// `<module-name>.js` (or `<module-name>.ets` for static ArkTS 1.2 `.abc`
/// modules), returning the written paths.
pub fn write_all(
    modules: &[InputModule],
    out_dir: &Path,
    opts: DecompileOptions,
) -> Result<Vec<(String, PathBuf, usize)>, CliError> {
    write_all_with_name_cache(modules, out_dir, opts, None)
}

/// Write one decompiled module per input module into `out_dir` with optional
/// OpenHarmony `arkguard` [`erek::NameCache`] symbol restoration.
pub fn write_all_with_name_cache(
    modules: &[InputModule],
    out_dir: &Path,
    opts: DecompileOptions,
    name_cache: Option<&erek::NameCache>,
) -> Result<Vec<(String, PathBuf, usize)>, CliError> {
    Ok(erek::pipeline::decompile::write_all_with_name_cache(
        modules, out_dir, opts, name_cache,
    )?)
}

/// Owned twin of [`write_all`] forwarding forensic warnings and optional phase
/// timings through [`ExecContext`].
pub fn write_all_owned(
    modules: Vec<InputModule>,
    out_dir: &Path,
    opts: DecompileOptions,
    ctx: ExecContext,
) -> Result<Vec<(String, PathBuf, usize)>, CliError> {
    write_all_owned_with_name_cache(modules, out_dir, opts, None, ctx)
}

/// Owned twin of [`write_all_with_name_cache`] forwarding forensic warnings and
/// optional phase timings through [`ExecContext`].
pub fn write_all_owned_with_name_cache(
    modules: Vec<InputModule>,
    out_dir: &Path,
    opts: DecompileOptions,
    name_cache: Option<&erek::NameCache>,
    ctx: ExecContext,
) -> Result<Vec<(String, PathBuf, usize)>, CliError> {
    let mut obs = StderrObserver {
        timings: ctx.timings,
    };
    Ok(erek::pipeline::decompile::write_all_owned_with_name_cache(
        modules,
        out_dir,
        opts,
        name_cache,
        ctx.exec_options(),
        &mut obs,
    )?)
}
