//! Terminal-free `.abc` -> pandasm `.pa` and `.hbc` (`v84`–`v99`) -> Hermes `.hasm`
//! disassembly pipeline (`ADR-27`, `#125`, `#148`).
//!
//! `.pa` output is returned as raw `Vec<u8>` (not `String`) because upstream
//! `ark_disasm` emits MUTF-8 string literal bytes unescaped.

use std::io::{BufWriter, Write as _};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crate::error::{ErekError, ErrorCode, ErrorStage, Result};
use crate::input::InputModule;
use crate::lift::{decode_abc_arc, decode_hbc_arc};
use crate::observer::{ExecOptions, NoopObserver, PhaseTiming, PipelineObserver};

pub use super::WrittenArtifact;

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
    file: &erek_abc::File,
    source_name: &str,
    out: W,
) -> std::io::Result<usize> {
    let mut writer = BufWriter::with_capacity(
        IO_BUF_CAPACITY,
        CountingWriter {
            inner: out,
            bytes: 0,
        },
    );
    erek_abc::pandasm::emit_file_to_writer(file, source_name, &mut writer)?;
    writer.flush()?;
    Ok(writer.get_ref().bytes)
}

fn emit_hbc_counted<W: std::io::Write>(file: &erek_hbc::HbcFile, out: W) -> std::io::Result<usize> {
    let mut writer = BufWriter::with_capacity(
        IO_BUF_CAPACITY,
        CountingWriter {
            inner: out,
            bytes: 0,
        },
    );
    erek_hbc::disassemble_hbc_to_writer(file, &mut writer)?;
    writer.flush()?;
    Ok(writer.get_ref().bytes)
}

fn output_io_err(msg: String, err: std::io::Error) -> ErekError {
    ErekError::new(ErrorStage::Io, ErrorCode::OutputIo, msg).with_source(err)
}

/// Extract the `# source binary:` basename from `provenance`, matching upstream
/// `ark_disasm` (`app.app::entry.hap::ets/modules.abc` -> `modules.abc`).
#[must_use]
pub fn source_name_of(provenance: &str) -> String {
    let last = provenance.rsplit("::").next().unwrap_or(provenance);
    last.rsplit(['/', '\\']).next().unwrap_or(last).to_string()
}

/// Disassemble one [`InputModule`] to `.pa` (`.abc`) or `.hasm` (`.hbc`) text bytes.
pub fn disassemble(module: &InputModule) -> Result<Vec<u8>> {
    disassemble_with_observer(module, ExecOptions::default(), &mut NoopObserver)
}

/// Disassemble one [`InputModule`] to `.pa` / `.hasm` bytes with `exec` options
/// and structured `observer` reporting.
pub fn disassemble_with_observer(
    module: &InputModule,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<Vec<u8>> {
    disassemble_arc(
        module.kind,
        Arc::clone(&module.abc),
        &module.name,
        &module.provenance,
        exec,
        observer,
    )
}

/// Owned twin of [`disassemble_with_observer`] releasing `module.abc` immediately after decode.
pub fn disassemble_owned(
    module: InputModule,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<Vec<u8>> {
    let InputModule {
        name,
        kind,
        abc,
        provenance,
        ..
    } = module;
    disassemble_arc(kind, abc, &name, &provenance, exec, observer)
}

fn disassemble_arc(
    kind: erek_pkg::BytecodeKind,
    abc: Arc<[u8]>,
    name: &str,
    provenance: &str,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<Vec<u8>> {
    if kind.is_hbc() {
        let file = decode_hbc_arc(abc, name, provenance, exec, observer)?;
        let t_dis = observer.wants_timings().then(Instant::now);
        let bytes = erek_hbc::disassemble_hbc(&file).into_bytes();
        if let Some(start) = t_dis {
            observer.on_phase_timing(PhaseTiming {
                label: name.to_string(),
                phase: "dis",
                elapsed: start.elapsed(),
            });
        }
        return Ok(bytes);
    }
    let file = decode_abc_arc(abc, name, provenance, exec, observer)?;
    let t_dis = observer.wants_timings().then(Instant::now);
    let bytes = erek_abc::pandasm::emit_file(&file, &source_name_of(provenance));
    if let Some(start) = t_dis {
        observer.on_phase_timing(PhaseTiming {
            label: name.to_string(),
            phase: "dis",
            elapsed: start.elapsed(),
        });
    }
    Ok(bytes)
}

/// Stream disassembled `.pa` / `.hasm` text of `module` directly to `out`,
/// returning the number of emitted bytes (propagating all writer `io::Error`s,
/// including `BrokenPipe`, as [`crate::ErrorKind::Processing`]).
pub fn disassemble_to_writer<W: std::io::Write>(module: &InputModule, out: W) -> Result<usize> {
    disassemble_arc_to_writer_raw(
        module.kind,
        Arc::clone(&module.abc),
        &module.name,
        &module.provenance,
        out,
        ExecOptions::default(),
        &mut NoopObserver,
    )?
    .map_err(|e| output_io_err(format!("failed writing output: {e}"), e))
}

/// Owned twin of [`disassemble_to_writer`] accepting `exec` and `observer`.
pub fn disassemble_owned_to_writer<W: std::io::Write>(
    module: InputModule,
    out: W,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<usize> {
    disassemble_owned_to_writer_raw(module, out, exec, observer)?
        .map_err(|e| output_io_err(format!("failed writing output: {e}"), e))
}

/// Stream disassembled `.pa` / `.hasm` text of `module` to `out`, returning
/// decode errors in the outer [`Result`] and raw writer [`std::io::Error`]s
/// (such as `BrokenPipe`) in the inner `io::Result`.
pub fn disassemble_owned_to_writer_raw<W: std::io::Write>(
    module: InputModule,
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
    disassemble_arc_to_writer_raw(kind, abc, &name, &provenance, out, exec, observer)
}

fn disassemble_arc_to_writer_raw<W: std::io::Write>(
    kind: erek_pkg::BytecodeKind,
    abc: Arc<[u8]>,
    name: &str,
    provenance: &str,
    out: W,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<std::io::Result<usize>> {
    if kind.is_hbc() {
        let file = decode_hbc_arc(abc, name, provenance, exec, observer)?;
        let t_dis = observer.wants_timings().then(Instant::now);
        let io_res = emit_hbc_counted(&file, out);
        if let Some(start) = t_dis {
            observer.on_phase_timing(PhaseTiming {
                label: name.to_string(),
                phase: "dis",
                elapsed: start.elapsed(),
            });
        }
        return Ok(io_res);
    }
    let file = decode_abc_arc(abc, name, provenance, exec, observer)?;
    let t_dis = observer.wants_timings().then(Instant::now);
    let io_res = emit_counted(&file, &source_name_of(provenance), out);
    if let Some(start) = t_dis {
        observer.on_phase_timing(PhaseTiming {
            label: name.to_string(),
            phase: "dis",
            elapsed: start.elapsed(),
        });
    }
    Ok(io_res)
}

/// Stream disassembled `.pa` / `.hasm` text of `module` to `path`, decoding
/// `module` before creating or truncating `path`.
pub fn disassemble_to_path(module: &InputModule, path: &Path) -> Result<usize> {
    disassemble_arc_to_path(
        module.kind,
        Arc::clone(&module.abc),
        &module.name,
        &module.provenance,
        path,
        ExecOptions::default(),
        &mut NoopObserver,
    )
}

/// Owned twin of [`disassemble_to_path`] accepting `exec` and `observer`.
pub fn disassemble_owned_to_path(
    module: InputModule,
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
    disassemble_arc_to_path(kind, abc, &name, &provenance, path, exec, observer)
}

fn disassemble_arc_to_path(
    kind: erek_pkg::BytecodeKind,
    abc: Arc<[u8]>,
    name: &str,
    provenance: &str,
    path: &Path,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<usize> {
    if kind.is_hbc() {
        let file = decode_hbc_arc(abc, name, provenance, exec, observer)?;
        let out_file = std::fs::File::create(path)
            .map_err(|e| output_io_err(format!("cannot write {}: {e}", path.display()), e))?;
        let t_dis = observer.wants_timings().then(Instant::now);
        let size = emit_hbc_counted(&file, out_file)
            .map_err(|e| output_io_err(format!("cannot write {}: {e}", path.display()), e))?;
        if let Some(start) = t_dis {
            observer.on_phase_timing(PhaseTiming {
                label: name.to_string(),
                phase: "dis",
                elapsed: start.elapsed(),
            });
        }
        return Ok(size);
    }
    let file = decode_abc_arc(abc, name, provenance, exec, observer)?;
    let out_file = std::fs::File::create(path)
        .map_err(|e| output_io_err(format!("cannot write {}: {e}", path.display()), e))?;
    let t_dis = observer.wants_timings().then(Instant::now);
    let size = emit_counted(&file, &source_name_of(provenance), out_file)
        .map_err(|e| output_io_err(format!("cannot write {}: {e}", path.display()), e))?;
    if let Some(start) = t_dis {
        observer.on_phase_timing(PhaseTiming {
            label: name.to_string(),
            phase: "dis",
            elapsed: start.elapsed(),
        });
    }
    Ok(size)
}

/// Write one `<module>.pa` (`.abc`) or `<module>.hasm` (`.hbc`) per module into `out_dir`.
pub fn write_all(modules: &[InputModule], out_dir: &Path) -> Result<Vec<WrittenArtifact>> {
    std::fs::create_dir_all(out_dir).map_err(|e| {
        output_io_err(
            format!("cannot create output directory {}: {e}", out_dir.display()),
            e,
        )
    })?;
    let mut written = Vec::with_capacity(modules.len());
    for m in modules {
        let ext = if m.kind.is_hbc() { "hasm" } else { "pa" };
        let path = out_dir.join(format!("{}.{ext}", m.name));
        let bytes = disassemble_to_path(m, &path)?;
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
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<Vec<WrittenArtifact>> {
    std::fs::create_dir_all(out_dir).map_err(|e| {
        output_io_err(
            format!("cannot create output directory {}: {e}", out_dir.display()),
            e,
        )
    })?;
    let mut written = Vec::with_capacity(modules.len());
    for m in modules {
        let mod_name = m.name.clone();
        let ext = if m.kind.is_hbc() { "hasm" } else { "pa" };
        let path = out_dir.join(format!("{mod_name}.{ext}"));
        let bytes = disassemble_owned_to_path(m, &path, exec, observer)?;
        written.push(WrittenArtifact {
            module: mod_name,
            path,
            bytes,
        });
    }
    Ok(written)
}
