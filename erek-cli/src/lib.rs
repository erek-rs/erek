//! erek-cli — thin terminal/clap/mimalloc binary shell over the unified `erek`
//! SDK facade (`design/cli.md`, `ADR-27`, `#125`).
//!
//! Subcommands: `extract` (container → `.abc`/`.hbc` files), `info` (file summary,
//! `--verify`, `--json`), `dis` (`.abc` → pandasm `.pa`, `.hbc` → Hermes `.hasm`),
//! `asm` (pandasm `.pa` → `.abc`), `decompile` (`.abc`/`.hbc` → `.js`/`.ts`/`.ets`),
//! `rewrite` (`lift → [opt] → lower`), `analyze` (call-graph, PTA, and dominator
//! reports), and `taint` (preset / TOML-configured IFDS taint analysis).
//!
//! Output conventions (`design/cli.md` §3): results on `stdout`, diagnostics on
//! `stderr`, exit codes `0` ok / `1` user error / `2` tool error, no panics on data.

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
pub mod rewrite;
pub mod taint;
pub mod taint_config;

use std::path::PathBuf;
use std::time::Instant;

use cli::{
    AnalyzeArgs, Command, DecompileArgs, DisArgs, ExtractArgs, InfoArgs, RewriteArgs, TaintArgs,
};
use decompile::DecompileOptions;
use input::ModuleSelection;
pub use input::load_name_cache;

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
    /// Process exit code per design/cli.md §3.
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
        let (erek::ErekError::User(msg) | erek::ErekError::Processing(msg)) = err;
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

/// Write `text` followed by `'\n'` to locked `stdout`, treating `BrokenPipe`
/// as `Ok(())`.
pub(crate) fn write_stdout_line(text: &str) -> Result<(), CliError> {
    let mut out = std::io::stdout().lock();
    map_stdout_io(
        std::io::Write::write_all(&mut out, text.as_bytes())
            .and_then(|()| std::io::Write::write_all(&mut out, b"\n"))
            .and_then(|()| std::io::Write::flush(&mut out)),
    )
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
    if cli.forensic
        && !matches!(
            cli.command,
            Command::Dis(_) | Command::Decompile(_) | Command::Analyze(_) | Command::Taint(_)
        )
    {
        return Err(CliError::User(
            "--forensic is only supported on read-only inspection commands (dis, decompile, analyze, taint)"
                .to_string(),
        ));
    }

    let ctx = ExecContext {
        forensic: cli.forensic,
        timings: cli.timings,
    };
    let pool = erek::PoolConfig::new().with_jobs(cli.jobs).build_pool()?;

    let command = cli.command;
    pool.install(|| match command {
        Command::Extract(args) => run_extract(&args, ctx),
        Command::Info(args) => run_info(&args, ctx),
        Command::Dis(args) => run_dis(&args, ctx),
        Command::Asm(args) => {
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
        Command::Decompile(args) => run_decompile(&args, ctx),
        Command::Rewrite(args) => run_rewrite(&args, ctx),
        Command::Analyze(args) => run_analyze(&args, ctx),
        Command::Taint(args) => run_taint(&args, ctx),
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
        for (name, path, size) in &written {
            use std::fmt::Write as _;
            let _ = writeln!(summary, "{name}: {size} bytes -> {}", path.display());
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
    let opts = analyze::AnalyzeOptions {
        callgraph: args.callgraph,
        dominators: args.dominators,
        alias_rung,
        pta_budget: args.pta_budget,
    };
    let name_cache = args
        .name_cache
        .as_deref()
        .map(erek::load_name_cache)
        .transpose()?;
    let selection = selection_of(&args.select.module, args.select.all);
    let modules = input::load(&args.input, selection)?;
    if !modules.is_empty() && modules.iter().all(|m| m.kind.is_hbc()) && name_cache.is_some() {
        return Err(CliError::User(
            "--name-cache is only supported on OpenHarmony .abc inputs".to_string(),
        ));
    }
    let reports: Vec<analyze::AnalyzeReport> = modules
        .into_iter()
        .map(|m| {
            let m_nc = (!m.kind.is_hbc()).then_some(name_cache.as_ref()).flatten();
            analyze::report_owned_with_name_cache(m, opts, m_nc, ctx)
        })
        .collect::<Result<_, _>>()?;
    write_stdout_line(&analyze::render(&reports, args.json)?)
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
        .map(erek::load_name_cache)
        .transpose()?;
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
    let has_hbc = modules.iter().any(|m| m.kind.is_hbc());
    let is_hybrid_rnoh = has_abc && has_hbc;
    let reports: Vec<taint::TaintCliReport> = if args.link_modules || is_hybrid_rnoh {
        vec![taint::report_linked_owned_with_name_cache(
            modules,
            &cfg,
            name_cache.as_ref(),
            ctx,
        )?]
    } else {
        modules
            .into_iter()
            .map(|m| {
                let m_nc = (!m.kind.is_hbc()).then_some(name_cache.as_ref()).flatten();
                taint::report_owned_with_name_cache(m, &cfg, m_nc, ctx)
            })
            .collect::<Result<_, _>>()?
    };
    write_stdout_line(&taint::render(&reports, args.json)?)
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
        for (name, path, size) in &written {
            use std::fmt::Write as _;
            let _ = writeln!(summary, "{name}: {size} bytes -> {}", path.display());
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
    write_stdout_line(&info::render(&reports, args.json)?)
}

fn run_decompile(args: &DecompileArgs, ctx: ExecContext) -> Result<(), CliError> {
    let opts = DecompileOptions {
        ts: args.ts,
        line_anchors: args.line_anchors,
        call_entry: args.call_entry,
        arkui: args.arkui,
        guard_comments: args.guard_comments,
    };
    let name_cache = args
        .name_cache
        .as_deref()
        .map(erek::load_name_cache)
        .transpose()?;
    let selection = selection_of(&args.select.module, args.select.all);
    let modules = input::load(&args.input, selection)?;
    if !modules.is_empty() && modules.iter().all(|m| m.kind.is_hbc()) && name_cache.is_some() {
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
                let m_nc = (!m.kind.is_hbc()).then_some(name_cache.as_ref()).flatten();
                let (files, bytes) =
                    decompile::write_split_owned_with_name_cache(m, &sub, opts, m_nc, ctx)?;
                use std::fmt::Write as _;
                let _ = writeln!(
                    summary,
                    "{mod_name}: {files} files ({bytes} bytes) -> {}",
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
            let m_nc = (!module.kind.is_hbc())
                .then_some(name_cache.as_ref())
                .flatten();
            let (files, bytes) =
                decompile::write_split_owned_with_name_cache(module, &out_dir, opts, m_nc, ctx)?;
            write_stdout_fmt_line(format_args!(
                "{mod_name}: {files} files ({bytes} bytes) -> {}",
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
        let written = decompile::write_all_owned_with_name_cache(
            modules,
            &out_dir,
            opts,
            name_cache.as_ref(),
            ctx,
        )?;
        let mut summary = String::new();
        for (name, path, size) in &written {
            use std::fmt::Write as _;
            let _ = writeln!(summary, "{name}: {size} bytes -> {}", path.display());
        }
        write_stdout_bytes(summary.as_bytes())?;
        return Ok(());
    }

    let module = modules
        .into_iter()
        .next()
        .ok_or_else(|| CliError::Tool("no module loaded".to_string()))?;
    let m_nc = (!module.kind.is_hbc())
        .then_some(name_cache.as_ref())
        .flatten();
    match &args.output {
        Some(path) => {
            let mod_name = module.name.clone();
            let size =
                decompile::decompile_owned_to_path_with_name_cache(module, opts, m_nc, path, ctx)?;
            write_stdout_fmt_line(format_args!(
                "{mod_name}: {size} bytes -> {}",
                path.display()
            ))?;
        }
        None => {
            let stdout = std::io::stdout();
            decompile::decompile_owned_to_writer_with_name_cache(
                module,
                opts,
                m_nc,
                stdout.lock(),
                ctx,
            )?;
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
}
