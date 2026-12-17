//! Terminal-free `.abc` and `.hbc` (`v84`–`v99`) -> JavaScript / TypeScript /
//! ArkTS decompilation pipeline (`ADR-27`, `#125`, `#148`).
//!
//! Consumes lifted pre-`erek-opt` SSA IR directly with automatic OpenHarmony
//! (`OHOS_SPLIT_POLICY` + optional ArkUI) vs React Native Metro
//! (`RN_SPLIT_POLICY`) split-path policy selection, optional 3-way
//! [`erek_decompile::SourceAnchor`] capture, and unified [`NameRestoration`]
//! (`Semantic` vs zero-mutation `Display` [`erek_ir::SymbolOverlay`]).

use std::io::{BufWriter, Write as _};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use erek_decompile::{
    DecompiledModule, EmitOptions, SplitDecompiledModule, decompile_module, decompile_module_split,
    decompile_module_split_each, decompile_module_to_writer, try_decompile_module,
    try_decompile_module_split,
};

use crate::error::{ErekError, ErrorCode, ErrorStage, Result};
use crate::input::{InputModule, safe_join};
use crate::lift::{CapacityPolicy, LiftRequest, RecoveryPolicy, lift_module};
use crate::observer::{ExecOptions, NoopObserver, PhaseTiming, PipelineObserver};

pub use super::{SplitWriteStats, WrittenArtifact};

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

fn output_io_err(msg: String, err: std::io::Error) -> ErekError {
    ErekError::new(ErrorStage::Io, ErrorCode::OutputIo, msg).with_source(err)
}

/// OpenHarmony `arkguard` [`erek_model_ohos::NameCache`] restoration policy
/// applied during decompilation (`.abc` modules only).
#[derive(Clone, Debug, Default)]
pub enum NameRestoration {
    /// Emit raw IR symbols and module paths without symbol restoration.
    #[default]
    None,
    /// Mutate the freshly lifted IR module's symbols and constants in place via
    /// [`erek_model_ohos::NameCache::apply_to_module`] and restore split paths
    /// via [`erek_model_ohos::NameCache::to_record_path_map`].
    Semantic(Arc<erek_model_ohos::NameCache>),
    /// Build a zero-mutation per-`.abc`-module [`erek_ir::SymbolOverlay`] via
    /// [`erek_model_ohos::NameCache::to_symbol_overlay`] without mutating IR arenas.
    Display(Arc<erek_model_ohos::NameCache>),
}

impl NameRestoration {
    /// Return `true` when no [`erek_model_ohos::NameCache`] restoration is configured.
    #[must_use]
    #[inline]
    pub const fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    /// Borrow the underlying [`erek_model_ohos::NameCache`], if configured.
    #[must_use]
    #[inline]
    pub fn name_cache(&self) -> Option<&Arc<erek_model_ohos::NameCache>> {
        match self {
            Self::None => None,
            Self::Semantic(nc) | Self::Display(nc) => Some(nc),
        }
    }
}

/// High-level JavaScript / TypeScript / ArkTS emission options.
#[derive(Clone, Debug, Default)]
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
    /// Capture 3-way [`erek_decompile::SourceAnchor`]s (`TextSpan` <-> `FuncId`/`InstId` <-> `BytecodeSpan`).
    pub capture_anchors: bool,
    /// Optional OpenHarmony `arkguard` [`NameRestoration`] policy (`.abc` only).
    pub restoration: NameRestoration,
}

impl DecompileOptions {
    /// Attach an optional [`NameRestoration::Semantic`] `nameCache.json` handle.
    #[must_use]
    pub fn with_name_cache(mut self, name_cache: Option<Arc<erek_model_ohos::NameCache>>) -> Self {
        self.restoration = match name_cache {
            Some(nc) => NameRestoration::Semantic(nc),
            None => NameRestoration::None,
        };
        self
    }

    /// Attach an optional zero-mutation [`NameRestoration::Display`] `nameCache.json` handle.
    #[must_use]
    pub fn with_display_name_cache(
        mut self,
        name_cache: Option<Arc<erek_model_ohos::NameCache>>,
    ) -> Self {
        self.restoration = match name_cache {
            Some(nc) => NameRestoration::Display(nc),
            None => NameRestoration::None,
        };
        self
    }

    /// Enable or disable 3-way [`erek_decompile::SourceAnchor`] capture.
    #[must_use]
    pub fn with_capture_anchors(mut self, capture_anchors: bool) -> Self {
        self.capture_anchors = capture_anchors;
        self
    }

    /// Clone these options with `restoration` cleared to [`NameRestoration::None`]
    /// (used for `.hbc` entries inside hybrid `.abc` + `.hbc` batch writes).
    #[must_use]
    pub fn without_restoration(&self) -> Self {
        let mut copy = self.clone();
        copy.restoration = NameRestoration::None;
        copy
    }
}

fn base_emit_options(o: &DecompileOptions) -> EmitOptions {
    EmitOptions {
        line_anchors: o.line_anchors,
        ts: o.ts,
        call_entry: o.call_entry,
        suppress_elided_comments: !o.guard_comments,
        extension: o.arkui.then(erek_model_ohos::decompile::arkui_extension),
        split_policy: Some(erek_model_ohos::decompile::OHOS_SPLIT_POLICY),
        record_path_map: None,
        capture_anchors: o.capture_anchors,
        ..EmitOptions::default()
    }
}

impl From<&DecompileOptions> for EmitOptions {
    fn from(o: &DecompileOptions) -> Self {
        base_emit_options(o)
    }
}

impl From<DecompileOptions> for EmitOptions {
    fn from(o: DecompileOptions) -> Self {
        base_emit_options(&o)
    }
}

/// Build format-aware [`EmitOptions`] for `kind`, selecting `OHOS_SPLIT_POLICY`
/// (and optional `arkui_extension` / [`NameRestoration::Semantic`] path map)
/// for `.abc` and `RN_SPLIT_POLICY` for `.hbc`.
pub fn emit_options_for(
    opts: &DecompileOptions,
    kind: erek_pkg::BytecodeKind,
) -> Result<EmitOptions> {
    if kind.is_hbc() {
        if opts.arkui {
            return Err(ErekError::new(
                ErrorStage::Config,
                ErrorCode::InvalidArgument,
                "--arkui is only supported on OpenHarmony .abc inputs (use --split-modules for React Native Metro .hbc bundles)",
            ));
        }
        if !opts.restoration.is_none() {
            return Err(ErekError::new(
                ErrorStage::Config,
                ErrorCode::InvalidArgument,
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
            capture_anchors: opts.capture_anchors,
            ..EmitOptions::default()
        })
    } else {
        let mut emit_opts = EmitOptions::from(opts);
        if let NameRestoration::Semantic(nc) = &opts.restoration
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

fn prepare_lifted_for_decompile(
    input: InputModule,
    opts: &DecompileOptions,
    recover_metro: bool,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<(erek_ir::Module, EmitOptions)> {
    let mut emit_opts = emit_options_for(opts, input.kind)?.with_forensic(exec.forensic);
    let retain_cap = matches!(&opts.restoration, NameRestoration::Semantic(nc) if !nc.is_empty());
    let lifted = lift_module(
        input,
        LiftRequest {
            capacity: if retain_cap {
                CapacityPolicy::RetainTailCapacity
            } else {
                CapacityPolicy::Compact
            },
            recovery: RecoveryPolicy::from_forensic(exec.forensic),
            recover_metro,
            capture_bytecode_spans: opts.capture_anchors,
            parallel: true,
        },
        observer,
    )?;
    if opts.capture_anchors {
        emit_opts.bytecode_provenance = lifted.bytecode_spans.map(Arc::new);
    }
    let mut ir = lifted.module;
    match &opts.restoration {
        NameRestoration::None => {}
        NameRestoration::Semantic(nc) => {
            if !nc.is_empty() {
                nc.apply_to_module(&mut ir);
            }
        }
        NameRestoration::Display(nc) => {
            if !nc.is_empty() {
                let overlay = nc.to_symbol_overlay(&ir);
                if !overlay.is_empty() {
                    emit_opts.symbol_overlay = Some(Arc::new(overlay));
                }
            }
        }
    }
    Ok((ir, emit_opts))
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
        &opts,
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
    decompile_arc(kind, abc, &name, &provenance, &opts, exec, observer)
}

fn decompile_arc(
    kind: erek_pkg::BytecodeKind,
    abc: Arc<[u8]>,
    name: &str,
    provenance: &str,
    opts: &DecompileOptions,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<DecompiledModule> {
    let t_start = observer.wants_timings();
    let (ir, emit_opts) = prepare_lifted_for_decompile(
        InputModule {
            name: name.to_string(),
            kind,
            abc,
            module_json: None,
            provenance: provenance.to_string(),
        },
        opts,
        false,
        exec,
        observer,
    )?;
    let t_dec = t_start.then(Instant::now);
    let out = if emit_opts.capture_anchors {
        try_decompile_module(&ir, &emit_opts).map_err(|e| {
            ErekError::new(
                ErrorStage::Decompile,
                ErrorCode::AnchorOverflow,
                e.to_string(),
            )
            .with_module(name, provenance)
            .with_source(e)
        })?
    } else {
        decompile_module(&ir, &emit_opts)
    };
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
/// as [`crate::ErrorKind::Processing`]).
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
        &opts,
        out,
        ExecOptions::default(),
        &mut NoopObserver,
    )?
    .map_err(|e| output_io_err(format!("failed writing output: {e}"), e))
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
        .map_err(|e| output_io_err(format!("failed writing output: {e}"), e))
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
    decompile_arc_to_writer_raw(kind, abc, &name, &provenance, &opts, out, exec, observer)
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
    opts: &DecompileOptions,
    out: W,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<std::io::Result<usize>> {
    let t_start = observer.wants_timings();
    let (ir, emit_opts) = prepare_lifted_for_decompile(
        InputModule {
            name: name.to_string(),
            kind,
            abc,
            module_json: None,
            provenance: provenance.to_string(),
        },
        opts,
        false,
        exec,
        observer,
    )?;
    let t_dec = t_start.then(Instant::now);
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
        &opts,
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
    decompile_arc_to_path(kind, abc, &name, &provenance, &opts, path, exec, observer)
}

#[allow(
    clippy::too_many_arguments,
    reason = "unpacked InputModule fields plus output path and observer avoid cloning metadata"
)]
fn decompile_arc_to_path(
    kind: erek_pkg::BytecodeKind,
    abc: Arc<[u8]>,
    name: &str,
    provenance: &str,
    opts: &DecompileOptions,
    path: &Path,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<usize> {
    let t_start = observer.wants_timings();
    let (ir, emit_opts) = prepare_lifted_for_decompile(
        InputModule {
            name: name.to_string(),
            kind,
            abc,
            module_json: None,
            provenance: provenance.to_string(),
        },
        opts,
        false,
        exec,
        observer,
    )?;
    let out_file = std::fs::File::create(path)
        .map_err(|e| output_io_err(format!("cannot write {}: {e}", path.display()), e))?;
    let t_dec = t_start.then(Instant::now);
    let size = emit_counted(&ir, &emit_opts, out_file)
        .map_err(|e| output_io_err(format!("cannot write {}: {e}", path.display()), e))?;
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
        &opts,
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
    decompile_split_arc(kind, abc, &name, &provenance, &opts, exec, observer)
}

fn decompile_split_arc(
    kind: erek_pkg::BytecodeKind,
    abc: Arc<[u8]>,
    name: &str,
    provenance: &str,
    opts: &DecompileOptions,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<SplitDecompiledModule> {
    let t_start = observer.wants_timings();
    let (ir, emit_opts) = prepare_lifted_for_decompile(
        InputModule {
            name: name.to_string(),
            kind,
            abc,
            module_json: None,
            provenance: provenance.to_string(),
        },
        opts,
        true,
        exec,
        observer,
    )?;
    let t_dec = t_start.then(Instant::now);
    let out = if emit_opts.capture_anchors {
        try_decompile_module_split(&ir, &emit_opts).map_err(|e| {
            ErekError::new(
                ErrorStage::Decompile,
                ErrorCode::AnchorOverflow,
                e.to_string(),
            )
            .with_module(name, provenance)
            .with_source(e)
        })?
    } else {
        decompile_module_split(&ir, &emit_opts)
    };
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
) -> Result<SplitWriteStats> {
    write_split_arc(
        module.kind,
        Arc::clone(&module.abc),
        &module.name,
        &module.provenance,
        out_dir,
        &opts,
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
) -> Result<SplitWriteStats> {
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
        &opts,
        exec,
        observer,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "unpacked InputModule fields plus output dir and observer avoid cloning metadata"
)]
fn write_split_arc(
    kind: erek_pkg::BytecodeKind,
    abc: Arc<[u8]>,
    name: &str,
    provenance: &str,
    out_dir: &Path,
    opts: &DecompileOptions,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<SplitWriteStats> {
    let t_start = observer.wants_timings();
    let (ir, emit_opts) = prepare_lifted_for_decompile(
        InputModule {
            name: name.to_string(),
            kind,
            abc,
            module_json: None,
            provenance: provenance.to_string(),
        },
        opts,
        true,
        exec,
        observer,
    )?;
    std::fs::create_dir_all(out_dir).map_err(|e| {
        output_io_err(
            format!("cannot create output directory {}: {e}", out_dir.display()),
            e,
        )
    })?;
    let t_dec = t_start.then(Instant::now);
    let mut stats = SplitWriteStats::default();
    decompile_module_split_each(&ir, &emit_opts, |sf| -> Result<()> {
        let dst = safe_join(out_dir, &sf.rel_path)?;
        if let Some(parent) = dst.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                output_io_err(
                    format!("cannot create directory {}: {e}", parent.display()),
                    e,
                )
            })?;
        }
        std::fs::write(&dst, &sf.text)
            .map_err(|e| output_io_err(format!("cannot write {}: {e}", dst.display()), e))?;
        stats.files += 1;
        stats.bytes += sf.text.len();
        Ok(())
    })?;
    if let Some(start) = t_dec {
        observer.on_phase_timing(PhaseTiming {
            label: name.to_string(),
            phase: "decompile",
            elapsed: start.elapsed(),
        });
    }
    Ok(stats)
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

fn options_for_batch_member(
    opts: &DecompileOptions,
    kind: erek_pkg::BytecodeKind,
) -> DecompileOptions {
    if kind.is_hbc() {
        opts.without_restoration()
    } else {
        opts.clone()
    }
}

/// Write one decompiled module per input module into `out_dir` as `<module-name>.js`
/// (or `<module-name>.ets` for static ArkTS 1.2 `.abc` modules).
pub fn write_all(
    modules: &[InputModule],
    out_dir: &Path,
    opts: DecompileOptions,
) -> Result<Vec<WrittenArtifact>> {
    let has_abc = modules
        .iter()
        .any(|m| m.kind == erek_pkg::BytecodeKind::Abc);
    if !modules.is_empty() && !has_abc && !opts.restoration.is_none() {
        return Err(ErekError::new(
            ErrorStage::Config,
            ErrorCode::InvalidArgument,
            "--name-cache is only supported on OpenHarmony .abc inputs",
        ));
    }
    for m in modules {
        let m_opts = options_for_batch_member(&opts, m.kind);
        emit_options_for(&m_opts, m.kind)?;
    }
    std::fs::create_dir_all(out_dir).map_err(|e| {
        output_io_err(
            format!("cannot create output directory {}: {e}", out_dir.display()),
            e,
        )
    })?;
    let mut written = Vec::with_capacity(modules.len());
    for m in modules {
        let ext = write_all_ext(m);
        let path = out_dir.join(format!("{}.{ext}", m.name));
        let m_opts = options_for_batch_member(&opts, m.kind);
        let bytes = decompile_to_path(m, m_opts, &path)?;
        written.push(WrittenArtifact {
            module: m.name.clone(),
            path,
            bytes,
        });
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
) -> Result<Vec<WrittenArtifact>> {
    let has_abc = modules
        .iter()
        .any(|m| m.kind == erek_pkg::BytecodeKind::Abc);
    if !modules.is_empty() && !has_abc && !opts.restoration.is_none() {
        return Err(ErekError::new(
            ErrorStage::Config,
            ErrorCode::InvalidArgument,
            "--name-cache is only supported on OpenHarmony .abc inputs",
        ));
    }
    for m in &modules {
        let m_opts = options_for_batch_member(&opts, m.kind);
        emit_options_for(&m_opts, m.kind)?;
    }
    std::fs::create_dir_all(out_dir).map_err(|e| {
        output_io_err(
            format!("cannot create output directory {}: {e}", out_dir.display()),
            e,
        )
    })?;
    let mut written = Vec::with_capacity(modules.len());
    for m in modules {
        let ext = write_all_ext(&m);
        let mod_name = m.name.clone();
        let path = out_dir.join(format!("{mod_name}.{ext}"));
        let m_opts = options_for_batch_member(&opts, m.kind);
        let bytes = decompile_owned_to_path(m, m_opts, &path, exec, observer)?;
        written.push(WrittenArtifact {
            module: mod_name,
            path,
            bytes,
        });
    }
    Ok(written)
}
