//! Terminal-free `.abc` and `.hbc` (`v84`–`v99`) -> JavaScript / TypeScript /
//! ArkTS decompilation pipeline (`ADR-27`, `#125`).
//!
//! Consumes lifted pre-`erek-opt` SSA IR directly
//! with automatic OpenHarmony (`OHOS_SPLIT_POLICY` + optional ArkUI) vs
//! React Native Metro (`RN_SPLIT_POLICY`) split-path policy selection.

use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use erek_decompile::{
    DecompiledModule, EmitOptions, SplitDecompiledModule, decompile_module, decompile_module_split,
    decompile_module_split_each, decompile_module_to_writer,
};

use crate::error::{ErekError, Result};
use crate::input::{InputModule, safe_join};
use crate::lift::lift_module_parts;
use crate::observer::{ExecOptions, NoopObserver, PhaseTiming, PipelineObserver};

const IO_BUF_CAPACITY: usize = 256 * 1024;

struct CountingWriter<W> {
    inner: W,
    bytes: usize,
}

impl<W: std::io::Write> std::io::Write for CountingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.bytes += n;
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

fn emit_counted<W: std::io::Write>(
    ir: &erek_ir::Module,
    opts: &EmitOptions,
    out: W,
) -> std::io::Result<usize> {
    let mut writer = BufWriter::with_capacity(
        IO_BUF_CAPACITY,
        CountingWriter {
            inner: out,
            bytes: 0,
        },
    );
    decompile_module_to_writer(ir, opts, &mut writer)?;
    writer.flush()?;
    Ok(writer.get_ref().bytes)
}

/// High-level JavaScript / TypeScript / ArkTS emission options.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecompileOptions {
    /// Emit TypeScript annotations where IR signature metadata is present.
    pub ts: bool,
    /// Emit `// line N` anchors before statements carrying a source location.
    pub line_anchors: bool,
    /// Append a `func_main_0.call(this);` entry-point call after top-level functions.
    pub call_entry: bool,
    /// Reconstruct OpenHarmony ArkUI `@Entry` / `@Component` / `@ComponentV2 struct` & `build()` syntax (`.abc` only).
    pub arkui: bool,
    /// Emit diagnostic `/* elided ... */` guard comments (omitted by default in human-facing output).
    pub guard_comments: bool,
}

impl From<DecompileOptions> for EmitOptions {
    fn from(o: DecompileOptions) -> Self {
        EmitOptions {
            line_anchors: o.line_anchors,
            ts: o.ts,
            call_entry: o.call_entry,
            suppress_elided_comments: !o.guard_comments,
            extension: o.arkui.then(erek_model_ohos::decompile::arkui_extension),
            split_policy: Some(erek_model_ohos::decompile::OHOS_SPLIT_POLICY),
            record_path_map: None,
            ..EmitOptions::default()
        }
    }
}

/// Build format-aware [`EmitOptions`] for `kind`, selecting `OHOS_SPLIT_POLICY`
/// (and optional `arkui_extension`) for `.abc` and `RN_SPLIT_POLICY` for `.hbc`.
pub fn emit_options_for(
    opts: DecompileOptions,
    kind: erek_pkg::BytecodeKind,
) -> Result<EmitOptions> {
    emit_options_for_with_name_cache(opts, kind, None)
}

/// Build format-aware [`EmitOptions`] for `kind` with an optional OpenHarmony
/// `arkguard` [`erek_model_ohos::NameCache`] path-restoration map.
pub fn emit_options_for_with_name_cache(
    opts: DecompileOptions,
    kind: erek_pkg::BytecodeKind,
    name_cache: Option<&erek_model_ohos::NameCache>,
) -> Result<EmitOptions> {
    if kind.is_hbc() {
        if opts.arkui {
            return Err(ErekError::user(
                "--arkui is only supported on OpenHarmony .abc inputs (use --split-modules for React Native Metro .hbc bundles)",
            ));
        }
        if name_cache.is_some() {
            return Err(ErekError::user(
                "--name-cache is only supported on OpenHarmony .abc inputs",
            ));
        }
        Ok(EmitOptions {
            line_anchors: opts.line_anchors,
            ts: opts.ts,
            call_entry: opts.call_entry,
            suppress_elided_comments: !opts.guard_comments,
            extension: None,
            split_policy: Some(erek_model_rn::RN_SPLIT_POLICY),
            record_path_map: None,
            ..EmitOptions::default()
        })
    } else {
        let mut emit_opts: EmitOptions = opts.into();
        if let Some(nc) = name_cache
            && !nc.is_empty()
        {
            let pmap = nc.to_record_path_map();
            if !pmap.is_empty() {
                emit_opts.record_path_map = Some(Arc::new(pmap));
            }
        }
        Ok(emit_opts)
    }
}

/// Decompile one [`InputModule`] to JavaScript / TypeScript / ArkTS text.
pub fn decompile(module: &InputModule, opts: DecompileOptions) -> Result<DecompiledModule> {
    decompile_with_name_cache(module, opts, None)
}

/// Decompile one [`InputModule`] with optional OpenHarmony `arkguard`
/// [`erek_model_ohos::NameCache`] symbol restoration.
pub fn decompile_with_name_cache(
    module: &InputModule,
    opts: DecompileOptions,
    name_cache: Option<&erek_model_ohos::NameCache>,
) -> Result<DecompiledModule> {
    decompile_arc(
        module.kind,
        Arc::clone(&module.abc),
        &module.name,
        &module.provenance,
        opts,
        name_cache,
        ExecOptions::default(),
        &mut NoopObserver,
    )
}

/// Decompile one [`InputModule`] with `exec` options and structured `observer` reporting.
pub fn decompile_with_observer(
    module: &InputModule,
    opts: DecompileOptions,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<DecompiledModule> {
    decompile_arc(
        module.kind,
        Arc::clone(&module.abc),
        &module.name,
        &module.provenance,
        opts,
        None,
        exec,
        observer,
    )
}

/// Owned twin of [`decompile_with_observer`] releasing `module.abc` immediately after lift.
pub fn decompile_owned(
    module: InputModule,
    opts: DecompileOptions,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<DecompiledModule> {
    decompile_owned_with_name_cache(module, opts, None, exec, observer)
}

/// Owned twin of [`decompile_with_name_cache`] accepting `exec` and `observer`.
pub fn decompile_owned_with_name_cache(
    module: InputModule,
    opts: DecompileOptions,
    name_cache: Option<&erek_model_ohos::NameCache>,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<DecompiledModule> {
    let InputModule {
        name,
        kind,
        abc,
        provenance,
        ..
    } = module;
    decompile_arc(
        kind,
        abc,
        &name,
        &provenance,
        opts,
        name_cache,
        exec,
        observer,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "unpacked InputModule fields plus optional NameCache and observer avoid cloning metadata"
)]
fn decompile_arc(
    kind: erek_pkg::BytecodeKind,
    abc: Arc<[u8]>,
    name: &str,
    provenance: &str,
    opts: DecompileOptions,
    name_cache: Option<&erek_model_ohos::NameCache>,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<DecompiledModule> {
    let emit_opts =
        emit_options_for_with_name_cache(opts, kind, name_cache)?.with_forensic(exec.forensic);
    let retain_cap = name_cache.is_some_and(|nc| !nc.is_empty());
    let mut ir = lift_module_parts(
        kind, abc, name, provenance, retain_cap, false, exec, observer,
    )?;
    let t_dec = observer.wants_timings().then(Instant::now);
    if let Some(nc) = name_cache
        && !nc.is_empty()
    {
        nc.apply_to_module(&mut ir);
    }
    let out = decompile_module(&ir, &emit_opts);
    if let Some(start) = t_dec {
        observer.on_phase_timing(PhaseTiming {
            label: name.to_string(),
            phase: "decompile",
            elapsed: start.elapsed(),
        });
    }
    Ok(out)
}

/// Stream one decompiled [`InputModule`] directly to `out`, returning the number
/// of emitted bytes (propagating all writer `io::Error`s, including `BrokenPipe`,
/// as [`ErekError::Processing`]).
pub fn decompile_to_writer<W: std::io::Write>(
    module: &InputModule,
    opts: DecompileOptions,
    out: W,
) -> Result<usize> {
    decompile_to_writer_with_name_cache(module, opts, None, out)
}

/// Stream one decompiled [`InputModule`] directly to `out` with optional
/// [`erek_model_ohos::NameCache`] symbol restoration.
pub fn decompile_to_writer_with_name_cache<W: std::io::Write>(
    module: &InputModule,
    opts: DecompileOptions,
    name_cache: Option<&erek_model_ohos::NameCache>,
    out: W,
) -> Result<usize> {
    decompile_arc_to_writer_raw(
        module.kind,
        Arc::clone(&module.abc),
        &module.name,
        &module.provenance,
        opts,
        name_cache,
        out,
        ExecOptions::default(),
        &mut NoopObserver,
    )?
    .map_err(|e| ErekError::processing(format!("failed writing output: {e}")))
}

/// Owned twin of [`decompile_to_writer`] accepting `exec` and `observer`.
pub fn decompile_owned_to_writer<W: std::io::Write>(
    module: InputModule,
    opts: DecompileOptions,
    out: W,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<usize> {
    decompile_owned_to_writer_raw(module, opts, out, exec, observer)?
        .map_err(|e| ErekError::processing(format!("failed writing output: {e}")))
}

/// Stream one decompiled [`InputModule`] to `out`, returning decode/lift/option
/// errors in the outer [`Result`] and raw writer [`std::io::Error`]s (such as
/// `BrokenPipe`) in the inner `io::Result`.
pub fn decompile_owned_to_writer_raw<W: std::io::Write>(
    module: InputModule,
    opts: DecompileOptions,
    out: W,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<std::io::Result<usize>> {
    decompile_owned_to_writer_raw_with_name_cache(module, opts, None, out, exec, observer)
}

/// Owned twin of [`decompile_owned_to_writer_raw`] accepting an optional
/// [`erek_model_ohos::NameCache`].
pub fn decompile_owned_to_writer_raw_with_name_cache<W: std::io::Write>(
    module: InputModule,
    opts: DecompileOptions,
    name_cache: Option<&erek_model_ohos::NameCache>,
    out: W,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<std::io::Result<usize>> {
    let InputModule {
        name,
        kind,
        abc,
        provenance,
        ..
    } = module;
    decompile_arc_to_writer_raw(
        kind,
        abc,
        &name,
        &provenance,
        opts,
        name_cache,
        out,
        exec,
        observer,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "unpacked InputModule fields plus optional NameCache, output sink, and observer avoid cloning metadata"
)]
fn decompile_arc_to_writer_raw<W: std::io::Write>(
    kind: erek_pkg::BytecodeKind,
    abc: Arc<[u8]>,
    name: &str,
    provenance: &str,
    opts: DecompileOptions,
    name_cache: Option<&erek_model_ohos::NameCache>,
    out: W,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<std::io::Result<usize>> {
    let emit_opts =
        emit_options_for_with_name_cache(opts, kind, name_cache)?.with_forensic(exec.forensic);
    let retain_cap = name_cache.is_some_and(|nc| !nc.is_empty());
    let mut ir = lift_module_parts(
        kind, abc, name, provenance, retain_cap, false, exec, observer,
    )?;
    let t_dec = observer.wants_timings().then(Instant::now);
    if let Some(nc) = name_cache
        && !nc.is_empty()
    {
        nc.apply_to_module(&mut ir);
    }
    let io_res = emit_counted(&ir, &emit_opts, out);
    if let Some(start) = t_dec {
        observer.on_phase_timing(PhaseTiming {
            label: name.to_string(),
            phase: "decompile",
            elapsed: start.elapsed(),
        });
    }
    Ok(io_res)
}

/// Stream one decompiled [`InputModule`] to `path`, decoding and lifting `module`
/// before creating or truncating `path`.
pub fn decompile_to_path(
    module: &InputModule,
    opts: DecompileOptions,
    path: &Path,
) -> Result<usize> {
    decompile_to_path_with_name_cache(module, opts, None, path)
}

/// Stream one decompiled [`InputModule`] to `path` with optional
/// [`erek_model_ohos::NameCache`] symbol restoration.
pub fn decompile_to_path_with_name_cache(
    module: &InputModule,
    opts: DecompileOptions,
    name_cache: Option<&erek_model_ohos::NameCache>,
    path: &Path,
) -> Result<usize> {
    decompile_arc_to_path(
        module.kind,
        Arc::clone(&module.abc),
        &module.name,
        &module.provenance,
        opts,
        name_cache,
        path,
        ExecOptions::default(),
        &mut NoopObserver,
    )
}

/// Owned twin of [`decompile_to_path`] accepting `exec` and `observer`.
pub fn decompile_owned_to_path(
    module: InputModule,
    opts: DecompileOptions,
    path: &Path,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<usize> {
    decompile_owned_to_path_with_name_cache(module, opts, None, path, exec, observer)
}

/// Owned twin of [`decompile_to_path_with_name_cache`] accepting `exec` and `observer`.
pub fn decompile_owned_to_path_with_name_cache(
    module: InputModule,
    opts: DecompileOptions,
    name_cache: Option<&erek_model_ohos::NameCache>,
    path: &Path,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<usize> {
    let InputModule {
        name,
        kind,
        abc,
        provenance,
        ..
    } = module;
    decompile_arc_to_path(
        kind,
        abc,
        &name,
        &provenance,
        opts,
        name_cache,
        path,
        exec,
        observer,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "unpacked InputModule fields plus optional NameCache, output sink, and observer avoid cloning metadata"
)]
fn decompile_arc_to_path(
    kind: erek_pkg::BytecodeKind,
    abc: Arc<[u8]>,
    name: &str,
    provenance: &str,
    opts: DecompileOptions,
    name_cache: Option<&erek_model_ohos::NameCache>,
    path: &Path,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<usize> {
    let emit_opts =
        emit_options_for_with_name_cache(opts, kind, name_cache)?.with_forensic(exec.forensic);
    let retain_cap = name_cache.is_some_and(|nc| !nc.is_empty());
    let mut ir = lift_module_parts(
        kind, abc, name, provenance, retain_cap, false, exec, observer,
    )?;
    let out_file = std::fs::File::create(path)
        .map_err(|e| ErekError::processing(format!("cannot write {}: {e}", path.display())))?;
    let t_dec = observer.wants_timings().then(Instant::now);
    if let Some(nc) = name_cache
        && !nc.is_empty()
    {
        nc.apply_to_module(&mut ir);
    }
    let size = emit_counted(&ir, &emit_opts, out_file)
        .map_err(|e| ErekError::processing(format!("cannot write {}: {e}", path.display())))?;
    if let Some(start) = t_dec {
        observer.on_phase_timing(PhaseTiming {
            label: name.to_string(),
            phase: "decompile",
            elapsed: start.elapsed(),
        });
    }
    Ok(size)
}

/// Decompile one [`InputModule`] into an in-memory multi-file directory tree (`--split-modules`).
pub fn decompile_split(
    module: &InputModule,
    opts: DecompileOptions,
) -> Result<SplitDecompiledModule> {
    decompile_split_with_name_cache(module, opts, None)
}

/// Decompile one [`InputModule`] into an in-memory multi-file directory tree
/// with optional [`erek_model_ohos::NameCache`] symbol and path restoration.
pub fn decompile_split_with_name_cache(
    module: &InputModule,
    opts: DecompileOptions,
    name_cache: Option<&erek_model_ohos::NameCache>,
) -> Result<SplitDecompiledModule> {
    decompile_split_arc(
        module.kind,
        Arc::clone(&module.abc),
        &module.name,
        &module.provenance,
        opts,
        name_cache,
        ExecOptions::default(),
        &mut NoopObserver,
    )
}

/// Decompile one [`InputModule`] into an in-memory multi-file directory tree
/// with `exec` options and structured `observer` reporting.
pub fn decompile_split_with_observer(
    module: &InputModule,
    opts: DecompileOptions,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<SplitDecompiledModule> {
    decompile_split_arc(
        module.kind,
        Arc::clone(&module.abc),
        &module.name,
        &module.provenance,
        opts,
        None,
        exec,
        observer,
    )
}

/// Owned twin of [`decompile_split_with_observer`] releasing `module.abc` immediately after lift.
pub fn decompile_split_owned(
    module: InputModule,
    opts: DecompileOptions,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<SplitDecompiledModule> {
    decompile_split_owned_with_name_cache(module, opts, None, exec, observer)
}

/// Owned twin of [`decompile_split_with_name_cache`] accepting `exec` and `observer`.
pub fn decompile_split_owned_with_name_cache(
    module: InputModule,
    opts: DecompileOptions,
    name_cache: Option<&erek_model_ohos::NameCache>,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<SplitDecompiledModule> {
    let InputModule {
        name,
        kind,
        abc,
        provenance,
        ..
    } = module;
    decompile_split_arc(
        kind,
        abc,
        &name,
        &provenance,
        opts,
        name_cache,
        exec,
        observer,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "unpacked InputModule fields plus optional NameCache and observer avoid cloning metadata"
)]
fn decompile_split_arc(
    kind: erek_pkg::BytecodeKind,
    abc: Arc<[u8]>,
    name: &str,
    provenance: &str,
    opts: DecompileOptions,
    name_cache: Option<&erek_model_ohos::NameCache>,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<SplitDecompiledModule> {
    let emit_opts =
        emit_options_for_with_name_cache(opts, kind, name_cache)?.with_forensic(exec.forensic);
    let retain_cap = name_cache.is_some_and(|nc| !nc.is_empty());
    let mut ir = lift_module_parts(
        kind, abc, name, provenance, retain_cap, true, exec, observer,
    )?;
    let t_dec = observer.wants_timings().then(Instant::now);
    if let Some(nc) = name_cache
        && !nc.is_empty()
    {
        nc.apply_to_module(&mut ir);
    }
    let out = decompile_module_split(&ir, &emit_opts);
    if let Some(start) = t_dec {
        observer.on_phase_timing(PhaseTiming {
            label: name.to_string(),
            phase: "decompile",
            elapsed: start.elapsed(),
        });
    }
    Ok(out)
}

/// Write a split module tree under `out_dir`, enforcing relative-path containment.
pub fn write_split(
    module: &InputModule,
    out_dir: &Path,
    opts: DecompileOptions,
) -> Result<(usize, usize)> {
    write_split_with_name_cache(module, out_dir, opts, None)
}

/// Write a split module tree under `out_dir` with optional
/// [`erek_model_ohos::NameCache`] symbol and path restoration.
pub fn write_split_with_name_cache(
    module: &InputModule,
    out_dir: &Path,
    opts: DecompileOptions,
    name_cache: Option<&erek_model_ohos::NameCache>,
) -> Result<(usize, usize)> {
    write_split_arc(
        module.kind,
        Arc::clone(&module.abc),
        &module.name,
        &module.provenance,
        out_dir,
        opts,
        name_cache,
        ExecOptions::default(),
        &mut NoopObserver,
    )
}

/// Owned twin of [`write_split`] accepting `exec` and `observer`.
pub fn write_split_owned(
    module: InputModule,
    out_dir: &Path,
    opts: DecompileOptions,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<(usize, usize)> {
    write_split_owned_with_name_cache(module, out_dir, opts, None, exec, observer)
}

/// Owned twin of [`write_split_with_name_cache`] accepting `exec` and `observer`.
pub fn write_split_owned_with_name_cache(
    module: InputModule,
    out_dir: &Path,
    opts: DecompileOptions,
    name_cache: Option<&erek_model_ohos::NameCache>,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<(usize, usize)> {
    let InputModule {
        name,
        kind,
        abc,
        provenance,
        ..
    } = module;
    write_split_arc(
        kind,
        abc,
        &name,
        &provenance,
        out_dir,
        opts,
        name_cache,
        exec,
        observer,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "unpacked InputModule fields plus optional NameCache, output sink, and observer avoid cloning metadata"
)]
fn write_split_arc(
    kind: erek_pkg::BytecodeKind,
    abc: Arc<[u8]>,
    name: &str,
    provenance: &str,
    out_dir: &Path,
    opts: DecompileOptions,
    name_cache: Option<&erek_model_ohos::NameCache>,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<(usize, usize)> {
    let emit_opts =
        emit_options_for_with_name_cache(opts, kind, name_cache)?.with_forensic(exec.forensic);
    let retain_cap = name_cache.is_some_and(|nc| !nc.is_empty());
    let mut ir = lift_module_parts(
        kind, abc, name, provenance, retain_cap, true, exec, observer,
    )?;
    std::fs::create_dir_all(out_dir).map_err(|e| {
        ErekError::processing(format!(
            "cannot create output directory {}: {e}",
            out_dir.display()
        ))
    })?;
    let t_dec = observer.wants_timings().then(Instant::now);
    if let Some(nc) = name_cache
        && !nc.is_empty()
    {
        nc.apply_to_module(&mut ir);
    }
    let mut total_files = 0usize;
    let mut total_bytes = 0usize;
    decompile_module_split_each(&ir, &emit_opts, |sf| -> Result<()> {
        let dst = safe_join(out_dir, &sf.rel_path)?;
        if let Some(parent) = dst.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                ErekError::processing(format!("cannot create directory {}: {e}", parent.display()))
            })?;
        }
        std::fs::write(&dst, &sf.text)
            .map_err(|e| ErekError::processing(format!("cannot write {}: {e}", dst.display())))?;
        total_files += 1;
        total_bytes += sf.text.len();
        Ok(())
    })?;
    if let Some(start) = t_dec {
        observer.on_phase_timing(PhaseTiming {
            label: name.to_string(),
            phase: "decompile",
            elapsed: start.elapsed(),
        });
    }
    Ok((total_files, total_bytes))
}

fn write_all_ext(m: &InputModule) -> &'static str {
    if !m.kind.is_hbc()
        && erek_pkg::peek_abc_version(&m.abc).is_some_and(|v| {
            erek_abc::Dialect::is_static_version(erek_abc::Version::new(v[0], v[1], v[2], v[3]))
        })
    {
        "ets"
    } else {
        "js"
    }
}

/// Write one decompiled module per input module into `out_dir` as `<module-name>.js`
/// (or `<module-name>.ets` for static ArkTS 1.2 `.abc` modules).
pub fn write_all(
    modules: &[InputModule],
    out_dir: &Path,
    opts: DecompileOptions,
) -> Result<Vec<(String, PathBuf, usize)>> {
    write_all_with_name_cache(modules, out_dir, opts, None)
}

/// Write one decompiled module per input module into `out_dir` with optional
/// [`erek_model_ohos::NameCache`] symbol restoration.
pub fn write_all_with_name_cache(
    modules: &[InputModule],
    out_dir: &Path,
    opts: DecompileOptions,
    name_cache: Option<&erek_model_ohos::NameCache>,
) -> Result<Vec<(String, PathBuf, usize)>> {
    let has_abc = modules
        .iter()
        .any(|m| m.kind == erek_pkg::BytecodeKind::Abc);
    if !modules.is_empty() && !has_abc && name_cache.is_some() {
        return Err(ErekError::user(
            "--name-cache is only supported on OpenHarmony .abc inputs",
        ));
    }
    for m in modules {
        let m_nc = (!m.kind.is_hbc()).then_some(name_cache).flatten();
        emit_options_for_with_name_cache(opts, m.kind, m_nc)?;
    }
    std::fs::create_dir_all(out_dir).map_err(|e| {
        ErekError::processing(format!(
            "cannot create output directory {}: {e}",
            out_dir.display()
        ))
    })?;
    let mut written = Vec::with_capacity(modules.len());
    for m in modules {
        let ext = write_all_ext(m);
        let path = out_dir.join(format!("{}.{ext}", m.name));
        let m_nc = (!m.kind.is_hbc()).then_some(name_cache).flatten();
        let size = decompile_to_path_with_name_cache(m, opts, m_nc, &path)?;
        written.push((m.name.clone(), path, size));
    }
    Ok(written)
}

/// Owned twin of [`write_all`] accepting `exec` and `observer`.
pub fn write_all_owned(
    modules: Vec<InputModule>,
    out_dir: &Path,
    opts: DecompileOptions,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<Vec<(String, PathBuf, usize)>> {
    write_all_owned_with_name_cache(modules, out_dir, opts, None, exec, observer)
}

/// Owned twin of [`write_all_with_name_cache`] accepting `exec` and `observer`.
pub fn write_all_owned_with_name_cache(
    modules: Vec<InputModule>,
    out_dir: &Path,
    opts: DecompileOptions,
    name_cache: Option<&erek_model_ohos::NameCache>,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<Vec<(String, PathBuf, usize)>> {
    let has_abc = modules
        .iter()
        .any(|m| m.kind == erek_pkg::BytecodeKind::Abc);
    if !modules.is_empty() && !has_abc && name_cache.is_some() {
        return Err(ErekError::user(
            "--name-cache is only supported on OpenHarmony .abc inputs",
        ));
    }
    for m in &modules {
        let m_nc = (!m.kind.is_hbc()).then_some(name_cache).flatten();
        emit_options_for_with_name_cache(opts, m.kind, m_nc)?;
    }
    std::fs::create_dir_all(out_dir).map_err(|e| {
        ErekError::processing(format!(
            "cannot create output directory {}: {e}",
            out_dir.display()
        ))
    })?;
    let mut written = Vec::with_capacity(modules.len());
    for m in modules {
        let ext = write_all_ext(&m);
        let mod_name = m.name.clone();
        let path = out_dir.join(format!("{mod_name}.{ext}"));
        let m_nc = (!m.kind.is_hbc()).then_some(name_cache).flatten();
        let size = decompile_owned_to_path_with_name_cache(m, opts, m_nc, &path, exec, observer)?;
        written.push((mod_name, path, size));
    }
    Ok(written)
}
