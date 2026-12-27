//! Command-line interface (`erek-cli`) providing the unified `erek` binary as a
//! thin terminal shell whose **sole** workspace dependency is the zero-feature
//! [`erek`] SDK facade (`ADR-27`, `#125`, `#148`), pairing `clap` argument
//! parsing, `stdout`/`stderr` text & `--json` rendering, and optional `mimalloc`
//! with [`erek`]'s terminal-free container ingestion and pipeline orchestration.
//!
//! # 1. Shared Input & Container Layer
//!
//! Every bytecode-consuming subcommand (`info`, `dis`, `decompile`, `rewrite`,
//! `analyze`, `taint`) delegates to [`erek::input`] and [`erek::lift`]
//! ([`input`] + `StderrObserver`):
//!
//! 1. **Magic-Byte Sniffing & Zero-Copy `Arc<[u8]>` Handoff (`#49`, `#78`, `#110`)**:
//!    - `PANDA\0\0\0` → wrapped once as `Arc<[u8]>` and decoded lazily via
//!      [`erek::abc::decode_lazy`] (`MethodCode::Span`).
//!    - `\xC6\x1F\xBC\x03\xC1\x03\x19\x1F` (`Hermes` `.hbc` `v84`–`v99`) → decoded
//!      via [`erek::hbc::HbcFile::decode_with_options`].
//!    - `PK\x03\x04` / `PK\x05\x06` → unpacked in memory via [`erek::pkg::pkg_modules`]
//!      (magic-byte sniffing across OpenHarmony `.hap`/`.hsp`/`.app`/`.hqf`
//!      including static ArkTS 1.2 `ets/modules_static.abc` and hybrid 1.1+1.2
//!      `.hap`s, Android `.apk`/`.aab` `assets/*.bundle`, iOS `.ipa`
//!      `Payload/*.app/*.jsbundle`, and hybrid RNOH `resources/rawfile/*.hbc`)
//!      and handed off via [`erek::pkg::EntryData::into_arc`] (`O(1)` zero copy
//!      on inflated payloads), dropping the backing `Arc<[u8]>` immediately once
//!      IR lifting finishes.
//! 2. **Global Execution Flags (`#49`, `#84`)**:
//!    - `-j` / `--jobs <N>` configures a host-owned `rayon::ThreadPool` (`8 MiB`
//!      worker stacks via [`erek::PoolConfig`]); `--timings` emits phase
//!      wall-clock durations strictly to `stderr` on one-shot commands (rejected
//!      on `erek mcp`); `--forensic` enables best-effort `DecodeMode::Forensic`
//!      recovery on read-only inspection subcommands (`dis`, `decompile`,
//!      `analyze`, `taint`, `mcp`), surfacing decode diagnostics on `stderr`
//!      (or silently inside `erek mcp`'s session snapshot summaries so `stdout`
//!      stays 100% pure JSON-RPC frames).
//! 3. **Multi-Module Disambiguation**:
//!    - Single-module `.hap`/`.hsp`/`.hqf`/`.apk`/`.aab`/`.ipa` inputs run
//!      directly without extra flags.
//!    - Multi-module containers (`.app` bundles, per-ability `.hap`s, hybrid
//!      ArkTS 1.1+1.2 `.hap`s, or hybrid RNOH `.hap`s carrying both `.abc` and
//!      `.hbc` payloads) **never** pick an arbitrary module silently: the user
//!      must pass either `--module <NAME>` or `--all`.
//!
//! # 2. Subcommand Surface
//!
//! | Subcommand | Pipeline | Key Options |
//! | :--- | :--- | :--- |
//! | `erek extract` | `erek_pkg::unpack` ([`erek::input::extract_path`]) | `-o <dir>`, `--force` (safe Zip-Slip sanitized extraction of `.abc`/`.hbc` + manifests) |
//! | `erek info` | `erek-{abc,hbc}` header / full `decode` | `--verify` (full decode + Adler-32/SHA-1 check), `--json`, `--module` / `--all` |
//! | `erek dis` | `.abc` → `pandasm::emit_file` (`.pa`); `.hbc` → `disassemble_hbc` (`.hasm`) | `-o <path>`, `--forensic`, `--module` / `--all` |
//! | `erek asm` | `pandasm::parse_file_with_version` → `encode` (`.abc`) | `-o <out.abc>`, `--version <M.m.p.b>`, `--check` (readback verification) |
//! | `erek decompile` | `decode` → `lift_{file,hbc}` → `[recover_metro_modules]` → `erek-decompile` | `-o <path>`, `--split-modules` (`OHOS_SPLIT_POLICY` / `RN_SPLIT_POLICY`), `--arkui` (`@Component struct` sugar), `--ts`, `--line-anchors`, `--call-entry`, `--guard-comments`, `--name-cache <path>`, `--forensic`, `--module` / `--all` |
//! | `erek rewrite` | `.abc` → `rewrite_lossless_owned` → `encode`; `.hbc` (`v84`–`v99`) → `lower_to_hbc_v99` (`v99` `.hbc`) | `-o <path>`, `--opt`, `--check`, `--module` / `--all` |
//! | `erek analyze` | `decode` → `lift_{file,hbc}` → `[recover_metro_modules]` → `erek-analysis` | `--callgraph`, `--dominators`, `--pta` (Rung 2, exposes `root_sliced`), `--alias-rung`, `--pta-budget`, `--name-cache <path>`, `--forensic`, `--json`, `--module` / `--all` |
//! | `erek taint` | `decode` → `lift_{file,hbc}` → `[merge_ir_modules / CompositePlatform::try_link_bridge_modules + PreparedModule]` → `try_run_taint_prepared` | `--preset {ohos\|rn\|rnoh}` or `--config <taint.toml>` (`any_param_from:N`), `--link-modules`, `--alias-rung`, `--pta-budget`, `--ifds-budget`, `--name-cache <path>`, `--forensic`, `--json`, `--module` / `--all` |
//! | `erek mcp` | [`erek::session::Session`] over stdio JSON-RPC 2.0 (MCP `2024-11-05` / `2025-03-26` / `2025-06-18`) | `--soft-memory-budget-bytes <bytes>`, `--max-concurrent-jobs <N>`, `--max-batch-bytes <bytes>`, `-j <N>`, `--forensic` (auto-detected newline-delimited & `Content-Length` dual framing; 10 bounded-item + bounded-byte paginated tools; 100% pure JSON-RPC `stdout`) |
//!
//! # 3. Exit Codes, Path Containment & Stream Discipline
//!
//! - **`0` — Success**: Primary output (`.pa`, `.hasm`, `.js`/`.ts`/`.ets`, JSON
//!   report, info summary) is written to `stdout` (or `-o <path>`). Closed
//!   downstream pipes (`BrokenPipe`, e.g. `| head`) terminate cleanly with `0`
//!   rather than panicking. Zero diagnostic chatter is written to `stdout`.
//! - **`1` — User / Invocation Error**: Invalid or contradictory CLI arguments
//!   (`clap` parse errors remapped from `2` to `1`, `analyze --pta` with
//!   `--alias-rung < 2`, `asm --version 0.0.0.2`), missing or unreadable input
//!   paths, un-disambiguated multi-module container without `--module`/`--all`,
//!   or malformed `taint.toml` (`serde` `deny_unknown_fields`) /
//!   `nameCache.json`; human-readable error printed to `stderr`.
//! - **`2` — Input / Processing Error**: Corrupt `.abc`/`.hbc`/ZIP input, empty
//!   container (`PK\x05\x06` with zero bytecode entries), unsafe or
//!   Windows-reserved output paths (`CON`, `NUL`, `COM0..9`, `LPT0..9`, trailing
//!   dots/spaces), decode/lift/verify/lower/encode error, or `--verify`/`--check`
//!   failure; diagnostic printed to `stderr`.
//! - **Case-Folded Output Disambiguation**: Multi-module container extraction and
//!   `--split-modules` source emission deduplicate collision keys
//!   case-insensitively (`to_ascii_lowercase()`) while preserving display casing,
//!   preventing silent overwrites on APFS and NTFS.
//!
//! # 4. Global Allocator Policy
//!
//! `erek-cli` (`src/main.rs`) is the **sole** crate in the workspace that
//! installs `#[global_allocator]` (`mimalloc::MiMalloc`, gated behind the
//! default-enabled `mimalloc` Cargo feature so `--no-default-features` builds
//! with the system allocator and zero C/C++ toolchain dependencies), providing
//! fast multi-threaded allocation across Linux (glibc & musl), macOS, and Windows
//! MSVC while keeping all library crates allocator-neutral for downstream Rust
//! embedders.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

pub mod analyze;
pub mod asm;
pub mod cli;
pub mod decompile;
pub mod dis;
pub mod extract;
pub mod hbc_bridge;
pub mod info;
pub mod input;
pub mod mcp;
pub mod rewrite;
pub mod taint;
pub mod taint_config;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use cli::{
    AnalyzeArgs, Command, DecompileArgs, DisArgs, ExtractArgs, InfoArgs, RewriteArgs, TaintArgs,
};
use decompile::DecompileOptions;
use input::ModuleSelection;

/// Execution toggles shared across subcommand handlers (`--forensic`, `--timings`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExecContext {
    /// Enable best-effort forensic container/bytecode recovery.
    pub forensic: bool,
    /// Emit per-phase wall-clock timings to `stderr`.
    pub timings: bool,
}

impl ExecContext {
    /// Project CLI [`ExecContext`] onto terminal-free [`erek::ExecOptions`].
    #[must_use]
    pub const fn exec_options(self) -> erek::ExecOptions {
        erek::ExecOptions {
            forensic: self.forensic,
        }
    }
}

/// Error channel of the CLI: user errors exit 1, tool errors exit 2.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CliError {
    /// Bad arguments, unreadable input files, ambiguous module selection —
    /// things the user can fix. Exit code 1.
    User(String),
    /// Decode/lift/write failures — the tool could not complete. Exit 2.
    Tool(String),
}

impl CliError {
    /// Process exit code (`1` for user/invocation errors, `2` for tool/processing errors).
    pub fn exit_code(&self) -> u8 {
        match self {
            CliError::User(_) => 1,
            CliError::Tool(_) => 2,
        }
    }
}

impl From<erek::ErekError> for CliError {
    fn from(err: erek::ErekError) -> Self {
        let kind = err.kind();
        let msg = err.into_message();
        match kind {
            erek::ErrorKind::User => CliError::User(msg),
            erek::ErrorKind::Processing => CliError::Tool(msg),
        }
    }
}

impl std::fmt::Display for CliError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CliError::User(msg) | CliError::Tool(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for CliError {}

/// [`erek::PipelineObserver`] forwarding forensic warnings and optional phase
/// timings strictly to `stderr`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct StderrObserver {
    pub timings: bool,
}

impl erek::PipelineObserver for StderrObserver {
    fn wants_timings(&self) -> bool {
        self.timings
    }

    fn on_forensic_warning(&mut self, w: erek::ForensicWarning) {
        write_stderr_fmt_line(format_args!("{}", w.format_line()));
    }

    fn on_phase_timing(&mut self, t: erek::PhaseTiming) {
        if self.timings {
            write_stderr_fmt_line(format_args!("{}", t.format_line()));
        }
    }
}

/// Map an I/O result from writing to `stdout`: `BrokenPipe` is treated as
/// clean completion (`Ok(())`, exit 0 when piped into `head`, etc.), while any
/// other I/O error becomes [`CliError::Tool`] (exit 2).
pub(crate) fn map_stdout_io(res: std::io::Result<()>) -> Result<(), CliError> {
    match res {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
        Err(e) => Err(CliError::Tool(format!("failed writing to stdout: {e}"))),
    }
}

/// Write raw `bytes` to `writer` and flush, treating `BrokenPipe` as `Ok(())`.
pub fn write_stdout_bytes_to<W: std::io::Write>(
    mut writer: W,
    bytes: &[u8],
) -> Result<(), CliError> {
    map_stdout_io(writer.write_all(bytes).and_then(|()| writer.flush()))
}

/// Write formatted display arguments (without trailing newline) to `writer`
/// and flush, treating `BrokenPipe` as `Ok(())`.
pub fn write_stdout_fmt_to<W: std::io::Write>(
    mut writer: W,
    args: std::fmt::Arguments<'_>,
) -> Result<(), CliError> {
    map_stdout_io(writer.write_fmt(args).and_then(|()| writer.flush()))
}

/// Write raw `bytes` to locked `stdout`, treating `BrokenPipe` as `Ok(())`.
pub fn write_stdout_bytes(bytes: &[u8]) -> Result<(), CliError> {
    write_stdout_bytes_to(std::io::stdout().lock(), bytes)
}

/// Write formatted text (without trailing newline) to locked `stdout`,
/// treating `BrokenPipe` as `Ok(())`.
pub fn write_stdout_fmt(args: std::fmt::Arguments<'_>) -> Result<(), CliError> {
    write_stdout_fmt_to(std::io::stdout().lock(), args)
}

/// Default `stdout` buffer capacity (`64 KiB`) used when streaming text and
/// `--json` reports so large single- and multi-module payloads never
/// materialize an intermediate full-report `String`.
const STDOUT_STREAM_BUF_CAPACITY: usize = 64 * 1024;

/// Streaming JSON sequence wrapper converting at most one report element at a
/// time into a [`serde_json::Value`] (`BTreeMap`-backed alphabetical object
/// keys) while emitting a pretty-printed JSON array.
struct SortedReportSeq<'a, T>(&'a [T]);

impl<T: serde::Serialize> serde::Serialize for SortedReportSeq<'_, T> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeSeq as _;

        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        for report in self.0 {
            let val = serde_json::to_value(report).map_err(serde::ser::Error::custom)?;
            seq.serialize_element(&val)?;
        }
        seq.end()
    }
}

/// Map a [`serde_json::Error`] from [`serde_json::to_writer_pretty`] onto
/// [`CliError`]: `BrokenPipe` returns `Ok(false)` (clean early pipe closure),
/// any other I/O error becomes `CliError::Tool("failed writing to stdout: ...")`,
/// and non-I/O failures become `CliError::Tool("failed to serialize report: ...")`.
fn map_json_writer_result(res: Result<(), serde_json::Error>) -> Result<bool, CliError> {
    match res {
        Ok(()) => Ok(true),
        Err(err) if err.io_error_kind() == Some(std::io::ErrorKind::BrokenPipe) => Ok(false),
        Err(err) if err.is_io() => Err(CliError::Tool(format!("failed writing to stdout: {err}"))),
        Err(err) => Err(CliError::Tool(format!("failed to serialize report: {err}"))),
    }
}

/// Stream `reports` as pretty-printed JSON (one object when `reports.len() == 1`,
/// or a JSON array otherwise) with alphabetical object keys followed by `'\n'`
/// to `writer` and flush, treating `BrokenPipe` as `Ok(())`.
pub(crate) fn write_json_reports_line_to<W: std::io::Write, T: serde::Serialize>(
    mut writer: W,
    reports: &[T],
) -> Result<(), CliError> {
    let wrote_body = if reports.len() == 1 {
        let value = serde_json::to_value(&reports[0])
            .map_err(|e| CliError::Tool(format!("failed to serialize report: {e}")))?;
        map_json_writer_result(serde_json::to_writer_pretty(&mut writer, &value))?
    } else {
        map_json_writer_result(serde_json::to_writer_pretty(
            &mut writer,
            &SortedReportSeq(reports),
        ))?
    };
    if !wrote_body {
        return Ok(());
    }
    map_stdout_io(writer.write_all(b"\n").and_then(|()| writer.flush()))
}

/// Stream `reports` in human-readable text form (`render_one` per report joined
/// by `'\n'`, followed by a trailing `'\n'`) to `writer` and flush, treating
/// `BrokenPipe` as `Ok(())`.
pub(crate) fn write_text_reports_line_to<W, T, F>(
    mut writer: W,
    reports: &[T],
    mut render_one: F,
) -> Result<(), CliError>
where
    W: std::io::Write,
    F: FnMut(&T) -> String,
{
    for (idx, report) in reports.iter().enumerate() {
        if idx > 0
            && let Err(e) = writer.write_all(b"\n")
        {
            return map_stdout_io(Err(e));
        }
        let text = render_one(report);
        if let Err(e) = writer.write_all(text.as_bytes()) {
            return map_stdout_io(Err(e));
        }
    }
    map_stdout_io(writer.write_all(b"\n").and_then(|()| writer.flush()))
}

/// Stream `reports` in either `--json` or human-readable text form (with
/// trailing `'\n'`) to `writer` and flush, treating `BrokenPipe` as `Ok(())`.
pub(crate) fn write_reports_line_to<W, T, F>(
    writer: W,
    reports: &[T],
    json: bool,
    render_one: F,
) -> Result<(), CliError>
where
    W: std::io::Write,
    T: serde::Serialize,
    F: FnMut(&T) -> String,
{
    if json {
        write_json_reports_line_to(writer, reports)
    } else {
        write_text_reports_line_to(writer, reports, render_one)
    }
}

/// Stream `reports` in `--json` or human-readable text form through a `64 KiB`
/// [`std::io::BufWriter`] over locked `stdout`, treating `BrokenPipe` as `Ok(())`.
pub(crate) fn write_reports_stdout<T, F>(
    reports: &[T],
    json: bool,
    render_one: F,
) -> Result<(), CliError>
where
    T: serde::Serialize,
    F: FnMut(&T) -> String,
{
    let stdout = std::io::stdout();
    let out = std::io::BufWriter::with_capacity(STDOUT_STREAM_BUF_CAPACITY, stdout.lock());
    write_reports_line_to(out, reports, json, render_one)
}

/// Write formatted text followed by `'\n'` to locked `stdout`, treating
/// `BrokenPipe` as `Ok(())`.
pub(crate) fn write_stdout_fmt_line(args: std::fmt::Arguments<'_>) -> Result<(), CliError> {
    let mut out = std::io::stdout().lock();
    map_stdout_io(
        std::io::Write::write_fmt(&mut out, args)
            .and_then(|()| std::io::Write::write_all(&mut out, b"\n"))
            .and_then(|()| std::io::Write::flush(&mut out)),
    )
}

/// Write formatted text (without trailing newline) to `writer` (`stderr`),
/// ignoring `BrokenPipe` and any secondary error while reporting diagnostics.
pub fn write_stderr_fmt_to<W: std::io::Write>(
    mut writer: W,
    args: std::fmt::Arguments<'_>,
) -> std::io::Result<()> {
    match writer.write_fmt(args).and_then(|()| writer.flush()) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
        Err(e) => Err(e),
    }
}

/// Write formatted text (without trailing newline) to locked `stderr`,
/// treating `BrokenPipe` as clean completion instead of panicking in `eprint!`.
pub fn write_stderr_fmt(args: std::fmt::Arguments<'_>) {
    let _ = write_stderr_fmt_to(std::io::stderr().lock(), args);
}

/// Write formatted text followed by `'\n'` to locked `stderr`, treating
/// `BrokenPipe` as clean completion instead of panicking in `eprintln!`.
pub fn write_stderr_fmt_line(args: std::fmt::Arguments<'_>) {
    let mut err = std::io::stderr().lock();
    let _ = std::io::Write::write_fmt(&mut err, args)
        .and_then(|()| std::io::Write::write_all(&mut err, b"\n"))
        .and_then(|()| std::io::Write::flush(&mut err));
}

/// Dispatch a parsed command line inside a dedicated host-owned Rayon thread
/// pool. Prints results to stdout; diagnostics are the caller's job (see `main`).
pub fn run(cli: cli::Cli) -> Result<(), CliError> {
    if cli.jobs == Some(0) {
        return Err(CliError::User("--jobs must be at least 1".to_string()));
    }
    if cli.timings && matches!(cli.command, Command::Mcp(_)) {
        return Err(CliError::User(
            "--timings is not supported on `erek mcp`".to_string(),
        ));
    }
    if cli.forensic
        && !matches!(
            cli.command,
            Command::Dis(_)
                | Command::Decompile(_)
                | Command::Analyze(_)
                | Command::Taint(_)
                | Command::Mcp(_)
        )
    {
        return Err(CliError::User(
            "--forensic is only supported on read-only inspection commands (dis, decompile, analyze, taint, mcp)"
                .to_string(),
        ));
    }

    enum OneShotCommand {
        Extract(ExtractArgs),
        Info(InfoArgs),
        Dis(DisArgs),
        Asm(cli::AsmArgs),
        Decompile(DecompileArgs),
        Rewrite(RewriteArgs),
        Analyze(AnalyzeArgs),
        Taint(TaintArgs),
    }

    let command = match cli.command {
        Command::Mcp(args) => return mcp::run_stdio(&args, cli.jobs, cli.forensic),
        Command::Extract(args) => OneShotCommand::Extract(args),
        Command::Info(args) => OneShotCommand::Info(args),
        Command::Dis(args) => OneShotCommand::Dis(args),
        Command::Asm(args) => OneShotCommand::Asm(args),
        Command::Decompile(args) => OneShotCommand::Decompile(args),
        Command::Rewrite(args) => OneShotCommand::Rewrite(args),
        Command::Analyze(args) => OneShotCommand::Analyze(args),
        Command::Taint(args) => OneShotCommand::Taint(args),
    };

    let ctx = ExecContext {
        forensic: cli.forensic,
        timings: cli.timings,
    };
    let pool = erek::PoolConfig::new().with_jobs(cli.jobs).build_pool()?;

    pool.install(|| match command {
        OneShotCommand::Extract(args) => run_extract(&args, ctx),
        OneShotCommand::Info(args) => run_info(&args, ctx),
        OneShotCommand::Dis(args) => run_dis(&args, ctx),
        OneShotCommand::Asm(args) => {
            let t0 = ctx.timings.then(Instant::now);
            let res = asm::run_asm(&args.input, args.output.as_ref(), args.version, args.check);
            if let Some(start) = t0 {
                let mut obs = StderrObserver { timings: true };
                erek::PipelineObserver::on_phase_timing(
                    &mut obs,
                    erek::PhaseTiming {
                        label: args.input.display().to_string(),
                        phase: "asm",
                        elapsed: start.elapsed(),
                    },
                );
            }
            res
        }
        OneShotCommand::Decompile(args) => run_decompile(&args, ctx),
        OneShotCommand::Rewrite(args) => run_rewrite(&args, ctx),
        OneShotCommand::Analyze(args) => run_analyze(&args, ctx),
        OneShotCommand::Taint(args) => run_taint(&args, ctx),
    })
}

fn run_rewrite(args: &RewriteArgs, ctx: ExecContext) -> Result<(), CliError> {
    let opts = rewrite::RewriteOptions {
        optimize: args.opt,
        check: args.check,
    };
    let selection = selection_of(&args.select.module, args.select.all);
    let modules = input::load(&args.input, selection)?;

    if args.select.all {
        let out_dir = match &args.output {
            Some(dir) => dir.clone(),
            None => {
                return Err(CliError::User(
                    "--all requires -o <dir> (one <module>.abc per module)".to_string(),
                ));
            }
        };
        let written = rewrite::write_all_owned(modules, &out_dir, opts, ctx.timings)?;
        let mut summary = String::new();
        for item in &written {
            use std::fmt::Write as _;
            let _ = writeln!(
                summary,
                "{}: {} bytes -> {}",
                item.module,
                item.bytes,
                item.path.display()
            );
        }
        write_stdout_bytes(summary.as_bytes())?;
        return Ok(());
    }

    let module = modules
        .into_iter()
        .next()
        .ok_or_else(|| CliError::Tool("no module loaded".to_string()))?;
    let out = rewrite::rewrite_owned(module, opts, ctx.timings)?;
    match &args.output {
        Some(path) => {
            std::fs::write(path, &out.abc)
                .map_err(|e| CliError::Tool(format!("cannot write {}: {e}", path.display())))?;
            write_stdout_fmt_line(format_args!(
                "{}: {} bytes -> {} ({} methods, {} lowered, instructions {} -> {}{})",
                out.name,
                out.abc.len(),
                path.display(),
                out.stats.methods,
                out.stats.lowered,
                out.stats.input_instructions,
                out.stats.output_instructions,
                if out.stats.optimized_changed {
                    ", optimized"
                } else {
                    ""
                },
            ))?;
        }
        None => dis::print_raw(&out.abc)?,
    }
    Ok(())
}

fn validate_analyze_args(args: &AnalyzeArgs) -> Result<u8, CliError> {
    if args.pta
        && let Some(rung) = args.alias_rung
        && rung < 2
    {
        return Err(CliError::User(format!(
            "--pta conflicts with --alias-rung {rung} (--pta / --pta-budget require --alias-rung 2)"
        )));
    }
    let alias_rung = args.alias_rung.unwrap_or(if args.pta { 2 } else { 0 });
    if args.pta_budget.is_some() && alias_rung < 2 {
        return Err(CliError::User(format!(
            "--pta-budget requires --alias-rung 2 (or --pta), got effective alias rung {alias_rung}"
        )));
    }
    Ok(alias_rung)
}

fn run_analyze(args: &AnalyzeArgs, ctx: ExecContext) -> Result<(), CliError> {
    let alias_rung = validate_analyze_args(args)?;
    let name_cache = args
        .name_cache
        .as_deref()
        .map(input::load_name_cache)
        .transpose()?
        .map(Arc::new);
    let opts = analyze::AnalyzeOptions {
        callgraph: args.callgraph,
        dominators: args.dominators,
        alias_rung,
        pta_budget: args.pta_budget,
        name_cache,
    };
    let selection = selection_of(&args.select.module, args.select.all);
    let modules = input::load(&args.input, selection)?;
    if !modules.is_empty() && modules.iter().all(|m| m.kind.is_hbc()) && opts.name_cache.is_some() {
        return Err(CliError::User(
            "--name-cache is only supported on OpenHarmony .abc inputs".to_string(),
        ));
    }
    let reports: Vec<analyze::AnalyzeReport> = modules
        .into_iter()
        .map(|m| {
            let m_opts = if m.kind.is_hbc() {
                opts.without_name_cache()
            } else {
                opts.clone()
            };
            analyze::report_owned(m, m_opts, ctx)
        })
        .collect::<Result<_, _>>()?;
    write_reports_stdout(&reports, args.json, analyze::render_text)
}

fn run_taint(args: &TaintArgs, ctx: ExecContext) -> Result<(), CliError> {
    let mut cfg = taint::resolve_config(args.config.as_deref(), args.preset.as_deref())?;
    if let Some(r) = args.alias_rung {
        cfg.alias_rung = r;
    }
    if let Some(b) = args.pta_budget {
        cfg.pta_step_budget = Some(b);
    }
    if let Some(b) = args.ifds_budget {
        cfg.ifds_step_budget = Some(b);
    }
    if args.pta_budget.is_some() && cfg.alias_rung < 2 {
        return Err(CliError::User(format!(
            "--pta-budget requires --alias-rung 2, got effective alias rung {}",
            cfg.alias_rung
        )));
    }
    let name_cache = args
        .name_cache
        .as_deref()
        .map(input::load_name_cache)
        .transpose()?
        .map(Arc::new);
    let selection = selection_of(&args.select.module, args.select.all);
    let modules = input::load(&args.input, selection)?;
    let has_abc = modules
        .iter()
        .any(|m| m.kind == erek::pkg::BytecodeKind::Abc);
    if !has_abc && name_cache.is_some() {
        return Err(CliError::User(
            "--name-cache is only supported on OpenHarmony .abc inputs".to_string(),
        ));
    }
    let opts = taint::TaintOptions::new(cfg).with_name_cache(name_cache);
    let has_hbc = modules.iter().any(|m| m.kind.is_hbc());
    let is_hybrid_rnoh = has_abc && has_hbc;
    let reports: Vec<taint::TaintCliReport> = if args.link_modules || is_hybrid_rnoh {
        vec![taint::report_linked_owned(modules, &opts, ctx)?]
    } else {
        let hbc_opts = opts.without_name_cache();
        modules
            .into_iter()
            .map(|m| {
                let m_opts = if m.kind.is_hbc() { &hbc_opts } else { &opts };
                taint::report_owned(m, m_opts, ctx)
            })
            .collect::<Result<_, _>>()?
    };
    write_reports_stdout(&reports, args.json, taint::render_text)
}

fn run_dis(args: &DisArgs, ctx: ExecContext) -> Result<(), CliError> {
    let selection = selection_of(&args.select.module, args.select.all);
    let modules = input::load(&args.input, selection)?;

    if args.select.all {
        let out_dir = match &args.output {
            Some(dir) => dir.clone(),
            None => {
                return Err(CliError::User(
                    "--all requires -o <dir> (one <module>.pa per module)".to_string(),
                ));
            }
        };
        let written = dis::write_all_owned(modules, &out_dir, ctx)?;
        let mut summary = String::new();
        for item in &written {
            use std::fmt::Write as _;
            let _ = writeln!(
                summary,
                "{}: {} bytes -> {}",
                item.module,
                item.bytes,
                item.path.display()
            );
        }
        write_stdout_bytes(summary.as_bytes())?;
        return Ok(());
    }

    let module = modules
        .into_iter()
        .next()
        .ok_or_else(|| CliError::Tool("no module loaded".to_string()))?;
    match &args.output {
        Some(path) => {
            let mod_name = module.name.clone();
            let size = dis::disassemble_owned_to_path(module, path, ctx)?;
            write_stdout_fmt_line(format_args!(
                "{mod_name}: {size} bytes -> {}",
                path.display()
            ))?;
        }
        None => {
            let stdout = std::io::stdout();
            dis::disassemble_owned_to_writer(module, stdout.lock(), ctx)?;
        }
    }
    Ok(())
}

fn run_extract(args: &ExtractArgs, ctx: ExecContext) -> Result<(), CliError> {
    let out_dir = args.out_dir.clone().unwrap_or_else(|| PathBuf::from("."));
    let source = args.container.display().to_string();
    let mut obs = StderrObserver {
        timings: ctx.timings,
    };
    let t0 = ctx.timings.then(Instant::now);
    let modules = extract::extract_path(&args.container, &out_dir, args.force)?;
    if let Some(start) = t0 {
        erek::PipelineObserver::on_phase_timing(
            &mut obs,
            erek::PhaseTiming {
                label: source.clone(),
                phase: "extract",
                elapsed: start.elapsed(),
            },
        );
    }
    let summary = extract::render_summary(&source, &out_dir, &modules);
    write_stdout_bytes(summary.as_bytes())
}

fn run_info(args: &InfoArgs, ctx: ExecContext) -> Result<(), CliError> {
    let selection = selection_of(&args.select.module, args.select.all);
    let source_name = args.input.display().to_string();
    let padded = input::read_padded_file(&args.input)?;
    let logical = &padded[..padded.len() - 16];
    let mut obs = StderrObserver {
        timings: ctx.timings,
    };
    let reports: Vec<info::InfoReport> = if !input::is_container(logical) {
        let kind = input::resolve_bare_bytecode_kind(logical, &source_name)?;
        let stem = input::file_stem(&source_name);
        if let ModuleSelection::Named(want) = selection
            && want != stem
        {
            return Err(CliError::User(format!(
                "{source_name} has no module named {want:?}; available modules: {stem}"
            )));
        }
        let t0 = ctx.timings.then(Instant::now);
        let report = match kind {
            erek::pkg::BytecodeKind::Hbc | erek::pkg::BytecodeKind::HbcDelta => {
                info::report_hbc(&stem, &source_name, logical, args.verify)?
            }
            erek::pkg::BytecodeKind::Abc => {
                info::report_zeropadded(&stem, &source_name, &padded, args.verify)?
            }
        };
        if let Some(start) = t0 {
            erek::PipelineObserver::on_phase_timing(
                &mut obs,
                erek::PhaseTiming {
                    label: stem,
                    phase: "info",
                    elapsed: start.elapsed(),
                },
            );
        }
        drop(padded);
        vec![report]
    } else {
        let modules = input::load_bytes(logical, &source_name, selection)?;
        drop(padded);
        modules
            .into_iter()
            .map(|m| {
                let rep = erek::pipeline::info::report_with_observer(&m, args.verify, &mut obs)?;
                drop(m);
                Ok(rep)
            })
            .collect::<Result<_, CliError>>()?
    };
    write_reports_stdout(&reports, args.json, info::render_text)
}

fn run_decompile(args: &DecompileArgs, ctx: ExecContext) -> Result<(), CliError> {
    let name_cache = args
        .name_cache
        .as_deref()
        .map(input::load_name_cache)
        .transpose()?
        .map(Arc::new);
    let opts = DecompileOptions {
        ts: args.ts,
        line_anchors: args.line_anchors,
        call_entry: args.call_entry,
        arkui: args.arkui,
        guard_comments: args.guard_comments,
        ..DecompileOptions::default()
    }
    .with_name_cache(name_cache);
    let selection = selection_of(&args.select.module, args.select.all);
    let modules = input::load(&args.input, selection)?;
    if !modules.is_empty() && modules.iter().all(|m| m.kind.is_hbc()) && !opts.restoration.is_none()
    {
        return Err(CliError::User(
            "--name-cache is only supported on OpenHarmony .abc inputs".to_string(),
        ));
    }

    if args.split_modules {
        let out_dir = match &args.output {
            Some(dir) => dir.clone(),
            None => {
                return Err(CliError::User(
                    "--split-modules requires -o <dir>".to_string(),
                ));
            }
        };
        if args.select.all && modules.len() > 1 {
            let mut summary = String::new();
            for m in modules {
                let mod_name = m.name.clone();
                let sub = out_dir.join(&mod_name);
                let m_opts = if m.kind.is_hbc() {
                    opts.without_restoration()
                } else {
                    opts.clone()
                };
                let stats = decompile::write_split_owned(m, &sub, m_opts, ctx)?;
                use std::fmt::Write as _;
                let _ = writeln!(
                    summary,
                    "{mod_name}: {} files ({} bytes) -> {}",
                    stats.files,
                    stats.bytes,
                    sub.display()
                );
            }
            write_stdout_bytes(summary.as_bytes())?;
        } else {
            let module = modules
                .into_iter()
                .next()
                .ok_or_else(|| CliError::Tool("no module loaded".to_string()))?;
            let mod_name = module.name.clone();
            let m_opts = if module.kind.is_hbc() {
                opts.without_restoration()
            } else {
                opts
            };
            let stats = decompile::write_split_owned(module, &out_dir, m_opts, ctx)?;
            write_stdout_fmt_line(format_args!(
                "{mod_name}: {} files ({} bytes) -> {}",
                stats.files,
                stats.bytes,
                out_dir.display()
            ))?;
        }
        return Ok(());
    }

    if args.select.all {
        let out_dir = match &args.output {
            Some(dir) => dir.clone(),
            None => {
                return Err(CliError::User(
                    "--all requires -o <dir> (one <module>.js per module)".to_string(),
                ));
            }
        };
        let written = decompile::write_all_owned(modules, &out_dir, opts, ctx)?;
        let mut summary = String::new();
        for item in &written {
            use std::fmt::Write as _;
            let _ = writeln!(
                summary,
                "{}: {} bytes -> {}",
                item.module,
                item.bytes,
                item.path.display()
            );
        }
        write_stdout_bytes(summary.as_bytes())?;
        return Ok(());
    }

    let module = modules
        .into_iter()
        .next()
        .ok_or_else(|| CliError::Tool("no module loaded".to_string()))?;
    let m_opts = if module.kind.is_hbc() {
        opts.without_restoration()
    } else {
        opts
    };
    match &args.output {
        Some(path) => {
            let mod_name = module.name.clone();
            let size = decompile::decompile_owned_to_path(module, m_opts, path, ctx)?;
            write_stdout_fmt_line(format_args!(
                "{mod_name}: {size} bytes -> {}",
                path.display()
            ))?;
        }
        None => {
            let stdout = std::io::stdout();
            decompile::decompile_owned_to_writer(module, m_opts, stdout.lock(), ctx)?;
        }
    }
    Ok(())
}

fn selection_of(module: &Option<String>, all: bool) -> ModuleSelection<'_> {
    if all {
        ModuleSelection::All
    } else if let Some(name) = module {
        ModuleSelection::Named(name)
    } else {
        ModuleSelection::Single
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    #[test]
    fn lift_abc_arc_drops_raw_abc_backing_immediately_before_downstream_stages() {
        use erek::abc as erek_abc;
        use erek_abc::isa::Bytecode;
        use erek_abc::{AccessFlags, Builder, Type};

        let mut b = Builder::new();
        b.set_api(12, "");
        let cls = b.add_global_class();
        let proto = b.create_proto(Type::Void, &[]);
        let code = erek_abc::isa::encode(&[Bytecode::Returnundefined])
            .unwrap()
            .code;
        b.class_add_method(cls, "func_main_0", proto, AccessFlags::STATIC, &code, 2, 3);
        b.deduplicate();
        let abc: Arc<[u8]> = Arc::from(b.finalize().expect("finalize"));
        let weak = Arc::downgrade(&abc);
        assert_eq!(weak.strong_count(), 1);

        let ctx = ExecContext::default();
        let mut obs = StderrObserver {
            timings: ctx.timings,
        };
        let ir = erek::lift::lift_abc_arc(
            abc,
            "drop_probe",
            "drop_probe.abc",
            &erek::abc_ir::lift::LiftOptions::default(),
            ctx.exec_options(),
            &mut obs,
        )
        .expect("lift_abc_arc must succeed");

        assert_eq!(
            weak.strong_count(),
            0,
            "raw .abc Arc<[u8]> must reach strong_count == 0 immediately upon lift_abc_arc return"
        );
        assert_eq!(ir.functions.len(), 1);
    }

    fn sample_info_reports() -> [info::InfoReport; 2] {
        [
            info::InfoReport {
                module: "entry".to_string(),
                provenance: "entry.hap::ets/modules.abc".to_string(),
                input_bytes: 4096,
                format_version: "12.0.6.0".to_string(),
                file_type: "dynamic".to_string(),
                checksum: 0xdead_beef,
                header_size: 4096,
                counts: info::Counts {
                    strings: 42,
                    classes: 5,
                    external_classes: 1,
                    methods: 17,
                    methods_with_body: 16,
                    fields: 3,
                    literal_arrays: 4,
                    entity_index_entries: 9,
                    debug_infos: 12,
                    lossy_strings: 1,
                    hbc: None,
                },
                verify: Some(info::VerifyReport {
                    methods_checked: 16,
                    instructions_decoded: 409,
                    verdict: "ok",
                }),
            },
            info::InfoReport {
                module: "bundle".to_string(),
                provenance: "app.apk::assets/index.android.bundle".to_string(),
                input_bytes: 8192,
                format_version: "hbc-v98".to_string(),
                file_type: "hermes".to_string(),
                checksum: 0,
                header_size: 128,
                counts: info::Counts {
                    strings: 100,
                    classes: 0,
                    external_classes: 0,
                    methods: 28,
                    methods_with_body: 28,
                    fields: 0,
                    literal_arrays: 0,
                    entity_index_entries: 0,
                    debug_infos: 1,
                    lossy_strings: 2,
                    hbc: Some(info::HbcCounts {
                        reg_exps: 3,
                        bigints: 9,
                        cjs_modules: 2,
                        function_sources: 4,
                        v98_variant: Some("release"),
                        obj_shape_tables: 5,
                        string_switch_imms: 1,
                        footer_sha1: "0123456789abcdef0123456789abcdef01234567".to_string(),
                    }),
                },
                verify: None,
            },
        ]
    }

    fn sample_analyze_reports() -> [analyze::AnalyzeReport; 2] {
        [
            analyze::AnalyzeReport {
                module: "alpha".to_string(),
                provenance: "alpha.abc".to_string(),
                input_bytes: 2048,
                summary: analyze::SummaryReport {
                    functions: 3,
                    external_functions: 1,
                    blocks: 6,
                    instructions: 29,
                    call_sites: 2,
                    resolution: analyze::ResolutionReport {
                        resolved_internal: 1,
                        resolved_external: 1,
                        resolved_mixed: 0,
                        unknown: 0,
                    },
                    entry: Some("func_main_0".to_string()),
                },
                pta: Some(analyze::PtaReport {
                    alias_rung_used: 2,
                    activations: 14,
                    facts: 9,
                    flow_edges: 11,
                    call_edges_resolved: 2,
                    call_sites_partial: 0,
                    env_rounds: 2,
                    collapsed_0cfa_funcs: 0,
                    capped: false,
                    root_sliced: true,
                }),
                callgraph: Some(analyze::CallgraphReport {
                    functions: vec![analyze::FunctionCallgraph {
                        function_index: 0,
                        function: "func_main_0".to_string(),
                        sites: vec![analyze::CallSiteReport {
                            inst: 7,
                            kind: "dynamic".to_string(),
                            edge_kind: "resolved_value_flow".to_string(),
                            resolution_complete: true,
                            targets: vec![analyze::CallTarget {
                                index: 1,
                                name: "helper".to_string(),
                                external: false,
                            }],
                        }],
                    }],
                }),
                dominators: Some(vec![analyze::DominatorTree {
                    function_index: 0,
                    function: "func_main_0".to_string(),
                    blocks: 2,
                    reachable: 2,
                    nodes: vec![
                        analyze::DomNode {
                            block: 0,
                            idom: None,
                            depth: 0,
                        },
                        analyze::DomNode {
                            block: 1,
                            idom: Some(0),
                            depth: 1,
                        },
                    ],
                }]),
            },
            analyze::AnalyzeReport {
                module: "beta".to_string(),
                provenance: "beta.abc".to_string(),
                input_bytes: 512,
                summary: analyze::SummaryReport {
                    functions: 1,
                    external_functions: 0,
                    blocks: 1,
                    instructions: 2,
                    call_sites: 0,
                    resolution: analyze::ResolutionReport {
                        resolved_internal: 0,
                        resolved_external: 0,
                        resolved_mixed: 0,
                        unknown: 0,
                    },
                    entry: None,
                },
                pta: None,
                callgraph: None,
                dominators: None,
            },
        ]
    }

    fn sample_taint_reports() -> [taint::TaintCliReport; 2] {
        use std::collections::BTreeMap;

        let mut summary_hits = BTreeMap::new();
        summary_hits.insert("id".to_string(), 2);
        let mut summary_misses = BTreeMap::new();
        summary_misses.insert("unknown_api".to_string(), 1);

        [
            taint::TaintCliReport {
                module: "entry".to_string(),
                provenance: "entry.hap::ets/modules.abc".to_string(),
                config: taint::ConfigReport {
                    sources: vec!["GlobalLoad { name: \"TAINT\" }".to_string()],
                    sinks: vec!["Call { name: \"print\" }".to_string()],
                    builtin_summaries: true,
                    extra_summaries: 1,
                    seed_all_functions: true,
                    follow_returns_past_seeds: true,
                    native_identity: true,
                    ohos_lifecycle: true,
                    max_field_chain: 5,
                    alias_rung: 2,
                    pta_step_budget: Some(25_000),
                    ifds_step_budget: Some(50_000),
                },
                hits: vec![taint::HitReport {
                    sink: "print".to_string(),
                    call: 12,
                    location: Some(taint::LocReport {
                        line: 42,
                        column: Some(7),
                    }),
                    position: "arg 0".to_string(),
                    fact: "local v3.token".to_string(),
                    seed: taint::SeedReport {
                        function: 0,
                        function_name: "func_main_0".to_string(),
                        fact: "zero".to_string(),
                    },
                    path: vec![
                        taint::PathStepReport {
                            inst: 3,
                            location: Some(taint::LocReport {
                                line: 40,
                                column: None,
                            }),
                            op: "GetGlobal".to_string(),
                        },
                        taint::PathStepReport {
                            inst: 12,
                            location: Some(taint::LocReport {
                                line: 42,
                                column: Some(7),
                            }),
                            op: "Call".to_string(),
                        },
                    ],
                }],
                stats: taint::StatsReport {
                    lookups: 8,
                    negative_cache_hits: 3,
                    sites_body_step: 1,
                    sites_native_keep: 1,
                    sites_unknown: 0,
                },
                summary_hits,
                summary_misses,
                summaries_applied: vec![taint::SummaryApplication {
                    inst: 6,
                    summary: "id".to_string(),
                }],
                path_edges: 19,
                gap_sites_resolved: 1,
                gap_sites_unresolved: 0,
                alias_rung_used: 2,
                pta_root_sliced: true,
                ifds_steps: 44,
                ifds_capped: true,
            },
            taint::TaintCliReport {
                module: "feature".to_string(),
                provenance: "feature.hsp::ets/modules.abc".to_string(),
                config: taint::ConfigReport {
                    sources: Vec::new(),
                    sinks: Vec::new(),
                    builtin_summaries: false,
                    extra_summaries: 0,
                    seed_all_functions: false,
                    follow_returns_past_seeds: false,
                    native_identity: false,
                    ohos_lifecycle: false,
                    max_field_chain: 3,
                    alias_rung: 1,
                    pta_step_budget: None,
                    ifds_step_budget: None,
                },
                hits: Vec::new(),
                stats: taint::StatsReport {
                    lookups: 0,
                    negative_cache_hits: 0,
                    sites_body_step: 0,
                    sites_native_keep: 0,
                    sites_unknown: 0,
                },
                summary_hits: BTreeMap::new(),
                summary_misses: BTreeMap::new(),
                summaries_applied: Vec::new(),
                path_edges: 0,
                gap_sites_resolved: 0,
                gap_sites_unresolved: 0,
                alias_rung_used: 1,
                pta_root_sliced: false,
                ifds_steps: 0,
                ifds_capped: false,
            },
        ]
    }

    fn assert_ordered_keys_in_json(haystack: &str, ordered_keys: &[&str]) {
        let mut cursor = 0usize;
        for &key in ordered_keys {
            let needle = format!("\"{key}\":");
            let rel = haystack[cursor..].find(&needle).unwrap_or_else(|| {
                panic!("expected key {needle} after byte {cursor} in:\n{haystack}")
            });
            cursor += rel + needle.len();
        }
    }

    fn assert_streaming_parity<T>(
        all_two: &[T; 2],
        render_all: fn(&[T], bool) -> Result<String, CliError>,
        render_one: fn(&T) -> String,
    ) where
        T: serde::Serialize,
    {
        for len in [0usize, 1, 2] {
            let slice = &all_two[..len];
            for json in [false, true] {
                let expected = format!("{}\n", render_all(slice, json).unwrap()).into_bytes();

                // Direct Vec<u8> sink.
                let mut direct = Vec::new();
                write_reports_line_to(&mut direct, slice, json, render_one).unwrap();
                assert_eq!(
                    direct, expected,
                    "direct streaming mismatch for len={len}, json={json}"
                );

                // Small-capacity BufWriter sink (32 bytes) to exercise multi-chunk flushes.
                let mut chunked = Vec::new();
                {
                    let buf = std::io::BufWriter::with_capacity(32, &mut chunked);
                    write_reports_line_to(buf, slice, json, render_one).unwrap();
                }
                assert_eq!(
                    chunked, expected,
                    "BufWriter streaming mismatch for len={len}, json={json}"
                );

                if len == 0 && json {
                    assert_eq!(direct, b"[]\n");
                }
                if len == 0 && !json {
                    assert_eq!(direct, b"\n");
                }
            }
        }

        // Confirm direct struct-order `to_vec_pretty(&report)` would NOT match
        // alphabetical `Value` serialization on nested report structs.
        let mut raw_struct_order = serde_json::to_vec_pretty(&all_two[0]).unwrap();
        raw_struct_order.push(b'\n');
        let mut streamed_single = Vec::new();
        write_json_reports_line_to(&mut streamed_single, &all_two[..1]).unwrap();
        assert_ne!(
            streamed_single, raw_struct_order,
            "alphabetical JSON key order must differ from raw struct declaration order"
        );
    }

    #[test]
    fn stream_info_reports_matches_render_byte_for_byte_and_sorts_nested_keys() {
        let reports = sample_info_reports();
        assert_streaming_parity(&reports, info::render, info::render_text);

        let mut single = Vec::new();
        write_json_reports_line_to(&mut single, &reports[..1]).unwrap();
        let s1 = String::from_utf8(single).unwrap();
        assert_ordered_keys_in_json(
            &s1,
            &[
                "checksum",
                "counts",
                "classes",
                "debug_infos",
                "entity_index_entries",
                "external_classes",
                "fields",
                "literal_arrays",
                "lossy_strings",
                "methods",
                "methods_with_body",
                "strings",
                "file_type",
                "format_version",
                "header_size",
                "input_bytes",
                "module",
                "provenance",
                "verify",
                "instructions_decoded",
                "methods_checked",
                "verdict",
            ],
        );

        let mut both = Vec::new();
        write_json_reports_line_to(&mut both, &reports).unwrap();
        let s2 = String::from_utf8(both).unwrap();
        assert_ordered_keys_in_json(
            &s2,
            &[
                "hbc",
                "bigints",
                "cjs_modules",
                "footer_sha1",
                "function_sources",
                "obj_shape_tables",
                "reg_exps",
                "string_switch_imms",
                "v98_variant",
            ],
        );
    }

    #[test]
    fn stream_analyze_reports_matches_render_byte_for_byte_and_sorts_nested_keys() {
        let reports = sample_analyze_reports();
        assert_streaming_parity(&reports, analyze::render, analyze::render_text);

        let mut single = Vec::new();
        write_json_reports_line_to(&mut single, &reports[..1]).unwrap();
        let s1 = String::from_utf8(single).unwrap();
        assert_ordered_keys_in_json(
            &s1,
            &[
                "callgraph",
                "functions",
                "function",
                "function_index",
                "sites",
                "edge_kind",
                "inst",
                "kind",
                "resolution_complete",
                "targets",
                "external",
                "index",
                "name",
                "dominators",
                "blocks",
                "nodes",
                "block",
                "depth",
                "idom",
                "reachable",
                "input_bytes",
                "module",
                "provenance",
                "pta",
                "activations",
                "alias_rung_used",
                "call_edges_resolved",
                "call_sites_partial",
                "capped",
                "collapsed_0cfa_funcs",
                "env_rounds",
                "facts",
                "flow_edges",
                "root_sliced",
                "summary",
                "resolved_external",
                "resolved_internal",
                "resolved_mixed",
                "unknown",
            ],
        );
    }

    #[test]
    fn stream_taint_reports_matches_render_byte_for_byte_and_sorts_nested_keys() {
        let reports = sample_taint_reports();
        assert_streaming_parity(&reports, taint::render, taint::render_text);

        let mut single = Vec::new();
        write_json_reports_line_to(&mut single, &reports[..1]).unwrap();
        let s1 = String::from_utf8(single).unwrap();
        assert_ordered_keys_in_json(
            &s1,
            &[
                "alias_rung_used",
                "config",
                "alias_rung",
                "builtin_summaries",
                "extra_summaries",
                "follow_returns_past_seeds",
                "ifds_step_budget",
                "max_field_chain",
                "native_identity",
                "ohos_lifecycle",
                "pta_step_budget",
                "seed_all_functions",
                "sinks",
                "sources",
                "gap_sites_resolved",
                "gap_sites_unresolved",
                "hits",
                "call",
                "fact",
                "location",
                "column",
                "line",
                "path",
                "inst",
                "op",
                "position",
                "seed",
                "function",
                "function_name",
                "sink",
                "ifds_capped",
                "ifds_steps",
                "module",
                "path_edges",
                "provenance",
                "pta_root_sliced",
                "stats",
                "lookups",
                "negative_cache_hits",
                "sites_body_step",
                "sites_native_keep",
                "sites_unknown",
                "summaries_applied",
                "summary_hits",
                "summary_misses",
            ],
        );
    }

    #[derive(Clone, Copy)]
    enum MockFailAt {
        AfterBytes(usize),
        OnFlush,
    }

    struct QuotaFailWriter {
        fail_at: MockFailAt,
        written: usize,
        kind: std::io::ErrorKind,
    }

    impl QuotaFailWriter {
        fn new(fail_at: MockFailAt, kind: std::io::ErrorKind) -> Self {
            Self {
                fail_at,
                written: 0,
                kind,
            }
        }
    }

    impl std::io::Write for QuotaFailWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            match self.fail_at {
                MockFailAt::AfterBytes(limit) => {
                    if self.written >= limit {
                        return Err(std::io::Error::new(self.kind, "simulated pipe error"));
                    }
                    let remaining = limit - self.written;
                    let n = buf.len().min(remaining);
                    self.written += n;
                    Ok(n)
                }
                MockFailAt::OnFlush => {
                    self.written += buf.len();
                    Ok(buf.len())
                }
            }
        }

        fn flush(&mut self) -> std::io::Result<()> {
            match self.fail_at {
                MockFailAt::OnFlush => Err(std::io::Error::new(self.kind, "simulated flush error")),
                MockFailAt::AfterBytes(limit) if self.written >= limit => {
                    Err(std::io::Error::new(self.kind, "simulated pipe error"))
                }
                MockFailAt::AfterBytes(_) => Ok(()),
            }
        }
    }

    struct FailingReport;

    impl serde::Serialize for FailingReport {
        fn serialize<S>(&self, _serializer: S) -> Result<S::Ok, S::Error>
        where
            S: serde::Serializer,
        {
            Err(serde::ser::Error::custom("synthetic serialize failure"))
        }
    }

    #[test]
    fn stream_reports_broken_pipe_returns_ok_and_other_io_errors_return_tool_exit_two() {
        let reports = sample_analyze_reports();

        for len in [0usize, 1, 2] {
            let slice = &reports[..len];
            for json in [false, true] {
                let mut full = Vec::new();
                write_reports_line_to(&mut full, slice, json, analyze::render_text).unwrap();
                let full_len = full.len();

                let mut fail_points = vec![MockFailAt::AfterBytes(0), MockFailAt::OnFlush];
                if full_len > 1 {
                    fail_points.push(MockFailAt::AfterBytes(1));
                    fail_points.push(MockFailAt::AfterBytes(full_len / 2));
                    // Fail specifically on the trailing `b"\n"` write after body serialization.
                    fail_points.push(MockFailAt::AfterBytes(full_len - 1));
                }

                for fail_at in fail_points {
                    // 1. Direct writer: BrokenPipe -> Ok(()).
                    let ok_direct = write_reports_line_to(
                        QuotaFailWriter::new(fail_at, std::io::ErrorKind::BrokenPipe),
                        slice,
                        json,
                        analyze::render_text,
                    );
                    assert_eq!(ok_direct, Ok(()), "direct BrokenPipe len={len} json={json}");

                    // 2. Buffered writer (`BufWriter`): BrokenPipe -> Ok(()).
                    let ok_buffered = write_reports_line_to(
                        std::io::BufWriter::with_capacity(
                            16,
                            QuotaFailWriter::new(fail_at, std::io::ErrorKind::BrokenPipe),
                        ),
                        slice,
                        json,
                        analyze::render_text,
                    );
                    assert_eq!(
                        ok_buffered,
                        Ok(()),
                        "BufWriter BrokenPipe len={len} json={json}"
                    );

                    // 3. Direct writer: ErrorKind::Other -> Err(CliError::Tool(_)) (exit 2).
                    let err_direct = write_reports_line_to(
                        QuotaFailWriter::new(fail_at, std::io::ErrorKind::Other),
                        slice,
                        json,
                        analyze::render_text,
                    )
                    .expect_err("ErrorKind::Other must fail as CliError::Tool");
                    assert_eq!(err_direct.exit_code(), 2);
                    assert!(
                        err_direct.to_string().contains("failed writing to stdout:"),
                        "unexpected error message: {err_direct}"
                    );

                    // 4. Buffered writer (`BufWriter`): ErrorKind::Other -> Err(CliError::Tool(_)) (exit 2).
                    let err_buffered = write_reports_line_to(
                        std::io::BufWriter::with_capacity(
                            16,
                            QuotaFailWriter::new(fail_at, std::io::ErrorKind::Other),
                        ),
                        slice,
                        json,
                        analyze::render_text,
                    )
                    .expect_err("BufWriter ErrorKind::Other must fail as CliError::Tool");
                    assert_eq!(err_buffered.exit_code(), 2);
                    assert!(
                        err_buffered
                            .to_string()
                            .contains("failed writing to stdout:"),
                        "unexpected buffered error message: {err_buffered}"
                    );
                }
            }
        }

        // Non-I/O serde error on both 1-report and 2-report paths maps to
        // `CliError::Tool("failed to serialize report: ...")` (exit 2).
        for count in [1usize, 2] {
            let bad: Vec<FailingReport> = (0..count).map(|_| FailingReport).collect();
            let err = write_json_reports_line_to(Vec::new(), &bad)
                .expect_err("failing Serialize must return CliError::Tool");
            assert_eq!(err.exit_code(), 2);
            assert!(
                err.to_string().contains("failed to serialize report:"),
                "{err}"
            );
        }
    }
}
