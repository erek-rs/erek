//! Terminal-free `.abc` and `.hbc` (`v84`–`v99`) -> JavaScript / TypeScript /
//! ArkTS decompilation pipeline (`ADR-27`, `#125`).
//!
//! Consumes lifted pre-`erek-opt` SSA IR directly (`design/decompile.md` §1)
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
    /// Reconstruct OpenHarmony ArkUI `@Entry` / `@Component struct` & `build()` syntax (`.abc` only).
    pub arkui: bool,
}

impl From<DecompileOptions> for EmitOptions {
    fn from(o: DecompileOptions) -> Self {
        EmitOptions {
            line_anchors: o.line_anchors,
            ts: o.ts,
            call_entry: o.call_entry,
            extension: o.arkui.then(erek_model_ohos::decompile::arkui_extension),
            split_policy: Some(erek_model_ohos::decompile::OHOS_SPLIT_POLICY),
        }
    }
}

/// Build format-aware [`EmitOptions`] for `kind`, selecting `OHOS_SPLIT_POLICY`
/// (and optional `arkui_extension`) for `.abc` and `RN_SPLIT_POLICY` for `.hbc`.
pub fn emit_options_for(
    opts: DecompileOptions,
    kind: erek_pkg::BytecodeKind,
) -> Result<EmitOptions> {
    if kind.is_hbc() {
        if opts.arkui {
            return Err(ErekError::user(
                "--arkui is only supported on OpenHarmony .abc inputs (use --split-modules for React Native Metro .hbc bundles)",
            ));
        }
        Ok(EmitOptions {
            line_anchors: opts.line_anchors,
            ts: opts.ts,
            call_entry: opts.call_entry,
            extension: None,
            split_policy: Some(erek_model_rn::RN_SPLIT_POLICY),
        })
    } else {
        Ok(opts.into())
    }
}

/// Decompile one [`InputModule`] to JavaScript / TypeScript / ArkTS text.
pub fn decompile(module: &InputModule, opts: DecompileOptions) -> Result<DecompiledModule> {
    decompile_with_observer(module, opts, ExecOptions::default(), &mut NoopObserver)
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
    let InputModule {
        name,
        kind,
        abc,
        provenance,
        ..
    } = module;
    decompile_arc(kind, abc, &name, &provenance, opts, exec, observer)
}

fn decompile_arc(
    kind: erek_pkg::BytecodeKind,
    abc: Arc<[u8]>,
    name: &str,
    provenance: &str,
    opts: DecompileOptions,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<DecompiledModule> {
    let emit_opts = emit_options_for(opts, kind)?;
    let ir = lift_module_parts(kind, abc, name, provenance, false, false, exec, observer)?;
    let t_dec = observer.wants_timings().then(Instant::now);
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
    decompile_arc_to_writer_raw(
        module.kind,
        Arc::clone(&module.abc),
        &module.name,
        &module.provenance,
        opts,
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
    let InputModule {
        name,
        kind,
        abc,
        provenance,
        ..
    } = module;
    decompile_arc_to_writer_raw(kind, abc, &name, &provenance, opts, out, exec, observer)
}

#[allow(
    clippy::too_many_arguments,
    reason = "unpacked InputModule fields plus output sink and observer avoid cloning metadata"
)]
fn decompile_arc_to_writer_raw<W: std::io::Write>(
    kind: erek_pkg::BytecodeKind,
    abc: Arc<[u8]>,
    name: &str,
    provenance: &str,
    opts: DecompileOptions,
    out: W,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<std::io::Result<usize>> {
    let emit_opts = emit_options_for(opts, kind)?;
    let ir = lift_module_parts(kind, abc, name, provenance, false, false, exec, observer)?;
    let t_dec = observer.wants_timings().then(Instant::now);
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
    decompile_arc_to_path(
        module.kind,
        Arc::clone(&module.abc),
        &module.name,
        &module.provenance,
        opts,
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
    let InputModule {
        name,
        kind,
        abc,
        provenance,
        ..
    } = module;
    decompile_arc_to_path(kind, abc, &name, &provenance, opts, path, exec, observer)
}

#[allow(
    clippy::too_many_arguments,
    reason = "unpacked InputModule fields plus output sink and observer avoid cloning metadata"
)]
fn decompile_arc_to_path(
    kind: erek_pkg::BytecodeKind,
    abc: Arc<[u8]>,
    name: &str,
    provenance: &str,
    opts: DecompileOptions,
    path: &Path,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<usize> {
    let emit_opts = emit_options_for(opts, kind)?;
    let ir = lift_module_parts(kind, abc, name, provenance, false, false, exec, observer)?;
    let out_file = std::fs::File::create(path)
        .map_err(|e| ErekError::processing(format!("cannot write {}: {e}", path.display())))?;
    let t_dec = observer.wants_timings().then(Instant::now);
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
    decompile_split_with_observer(module, opts, ExecOptions::default(), &mut NoopObserver)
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
    let InputModule {
        name,
        kind,
        abc,
        provenance,
        ..
    } = module;
    decompile_split_arc(kind, abc, &name, &provenance, opts, exec, observer)
}

fn decompile_split_arc(
    kind: erek_pkg::BytecodeKind,
    abc: Arc<[u8]>,
    name: &str,
    provenance: &str,
    opts: DecompileOptions,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<SplitDecompiledModule> {
    let emit_opts = emit_options_for(opts, kind)?;
    let ir = lift_module_parts(kind, abc, name, provenance, false, true, exec, observer)?;
    let t_dec = observer.wants_timings().then(Instant::now);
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
    write_split_arc(
        module.kind,
        Arc::clone(&module.abc),
        &module.name,
        &module.provenance,
        out_dir,
        opts,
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
    let InputModule {
        name,
        kind,
        abc,
        provenance,
        ..
    } = module;
    write_split_arc(kind, abc, &name, &provenance, out_dir, opts, exec, observer)
}

#[allow(
    clippy::too_many_arguments,
    reason = "unpacked InputModule fields plus output sink and observer avoid cloning metadata"
)]
fn write_split_arc(
    kind: erek_pkg::BytecodeKind,
    abc: Arc<[u8]>,
    name: &str,
    provenance: &str,
    out_dir: &Path,
    opts: DecompileOptions,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<(usize, usize)> {
    let emit_opts = emit_options_for(opts, kind)?;
    let ir = lift_module_parts(kind, abc, name, provenance, false, true, exec, observer)?;
    std::fs::create_dir_all(out_dir).map_err(|e| {
        ErekError::processing(format!(
            "cannot create output directory {}: {e}",
            out_dir.display()
        ))
    })?;
    let t_dec = observer.wants_timings().then(Instant::now);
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

/// Write one decompiled module per input module into `out_dir` as `<module-name>.js`.
pub fn write_all(
    modules: &[InputModule],
    out_dir: &Path,
    opts: DecompileOptions,
) -> Result<Vec<(String, PathBuf, usize)>> {
    std::fs::create_dir_all(out_dir).map_err(|e| {
        ErekError::processing(format!(
            "cannot create output directory {}: {e}",
            out_dir.display()
        ))
    })?;
    let mut written = Vec::with_capacity(modules.len());
    for m in modules {
        let path = out_dir.join(format!("{}.js", m.name));
        let size = decompile_to_path(m, opts, &path)?;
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
    std::fs::create_dir_all(out_dir).map_err(|e| {
        ErekError::processing(format!(
            "cannot create output directory {}: {e}",
            out_dir.display()
        ))
    })?;
    let mut written = Vec::with_capacity(modules.len());
    for m in modules {
        let mod_name = m.name.clone();
        let path = out_dir.join(format!("{mod_name}.js"));
        let size = decompile_owned_to_path(m, opts, &path, exec, observer)?;
        written.push((mod_name, path, size));
    }
    Ok(written)
}
