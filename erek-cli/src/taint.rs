//! `erek taint` — source→sink IFDS taint analysis over single modules or
//! linked multi-module / RNOH hybrid bundles, delegating to [`erek::pipeline::taint`]
//! and [`erek::preset`] (`ADR-27`, `#125`).

use std::collections::BTreeMap;
use std::path::Path;

pub use erek::pipeline::taint::{
    ConfigReport, HitReport, LocReport, PathStepReport, SeedReport, StatsReport,
    SummaryApplication, TaintPipelineReport as TaintCliReport,
};

use crate::input::InputModule;
use crate::{CliError, ExecContext, StderrObserver};

/// Read and parse a `--config` TOML file. Read and parse failures are
/// user errors (exit 1); parse errors carry the TOML position.
pub fn load_config(path: &Path) -> Result<erek::taint::TaintConfig, CliError> {
    Ok(erek::preset::load_taint_toml(path)?)
}

/// Build an effective [`erek::taint::TaintConfig`] from optional `--config`
/// TOML and/or `--preset` flags.
pub fn resolve_config(
    config_path: Option<&Path>,
    preset: Option<&str>,
) -> Result<erek::taint::TaintConfig, CliError> {
    Ok(erek::preset::resolve_taint_config(config_path, preset)?)
}

/// Decode, lift, and run the taint analysis over one module.
pub fn report(
    module: &InputModule,
    config: &erek::taint::TaintConfig,
) -> Result<TaintCliReport, CliError> {
    report_with_name_cache(module, config, None)
}

/// Decode, lift, and run the taint analysis over one module with optional
/// OpenHarmony `arkguard` [`erek::NameCache`] report symbolication.
pub fn report_with_name_cache(
    module: &InputModule,
    config: &erek::taint::TaintConfig,
    name_cache: Option<&erek::NameCache>,
) -> Result<TaintCliReport, CliError> {
    Ok(erek::pipeline::taint::report_with_name_cache(
        module, config, name_cache,
    )?)
}

/// Owned twin of [`report`] forwarding forensic warnings and optional phase
/// timings through [`ExecContext`].
pub fn report_owned(
    module: InputModule,
    config: &erek::taint::TaintConfig,
    ctx: ExecContext,
) -> Result<TaintCliReport, CliError> {
    report_owned_with_name_cache(module, config, None, ctx)
}

/// Owned twin of [`report_with_name_cache`] forwarding forensic warnings and
/// optional phase timings through [`ExecContext`].
pub fn report_owned_with_name_cache(
    module: InputModule,
    config: &erek::taint::TaintConfig,
    name_cache: Option<&erek::NameCache>,
    ctx: ExecContext,
) -> Result<TaintCliReport, CliError> {
    let mut obs = StderrObserver {
        timings: ctx.timings,
    };
    Ok(erek::pipeline::taint::report_owned_with_name_cache(
        module,
        config,
        name_cache,
        ctx.exec_options(),
        &mut obs,
    )?)
}

/// Decode, lift, link all `modules` into one unified IR module (including
/// hybrid RNOH `.abc` + `.hbc` bridge pairing), and run whole-application
/// cross-module taint analysis.
pub fn report_linked(
    modules: &[InputModule],
    config: &erek::taint::TaintConfig,
) -> Result<TaintCliReport, CliError> {
    report_linked_with_name_cache(modules, config, None)
}

/// Decode, lift, link all `modules` into one unified IR module, and run
/// whole-application cross-module taint analysis with optional OpenHarmony
/// `arkguard` [`erek::NameCache`] report symbolication.
pub fn report_linked_with_name_cache(
    modules: &[InputModule],
    config: &erek::taint::TaintConfig,
    name_cache: Option<&erek::NameCache>,
) -> Result<TaintCliReport, CliError> {
    Ok(erek::pipeline::taint::report_linked_with_name_cache(
        modules, config, name_cache,
    )?)
}

/// Owned twin of [`report_linked`] forwarding forensic warnings and optional
/// phase timings through [`ExecContext`].
pub fn report_linked_owned(
    modules: Vec<InputModule>,
    config: &erek::taint::TaintConfig,
    ctx: ExecContext,
) -> Result<TaintCliReport, CliError> {
    report_linked_owned_with_name_cache(modules, config, None, ctx)
}

/// Owned twin of [`report_linked_with_name_cache`] forwarding forensic warnings
/// and optional phase timings through [`ExecContext`].
pub fn report_linked_owned_with_name_cache(
    modules: Vec<InputModule>,
    config: &erek::taint::TaintConfig,
    name_cache: Option<&erek::NameCache>,
    ctx: ExecContext,
) -> Result<TaintCliReport, CliError> {
    let mut obs = StderrObserver {
        timings: ctx.timings,
    };
    Ok(erek::pipeline::taint::report_linked_owned_with_name_cache(
        modules,
        config,
        name_cache,
        ctx.exec_options(),
        &mut obs,
    )?)
}

/// Human-readable rendering of one report (goes to `stdout`).
pub fn render_text(report: &TaintCliReport) -> String {
    let c = &report.config;
    let mut out = format!(
        "module:          {} ({})\n\
         sources:         {}\n\
         sinks:           {}\n\
         summaries:       {} builtin, {} extra\n\
         alias rung:      {} (used {})\n",
        report.module,
        report.provenance,
        c.sources.len(),
        c.sinks.len(),
        if c.builtin_summaries { "on" } else { "off" },
        c.extra_summaries,
        c.alias_rung,
        report.alias_rung_used,
    );
    if let Some(budget) = c.pta_step_budget {
        out.push_str(&format!("pta budget:      {budget}\n"));
    }
    if let Some(budget) = c.ifds_step_budget {
        out.push_str(&format!("ifds budget:     {budget}\n"));
    }
    out.push_str(&format!("pta root sliced: {}\n", report.pta_root_sliced));
    out.push_str(&format!("path edges:      {}\n", report.path_edges));
    if report.ifds_capped {
        out.push_str(&format!(
            "ifds steps:      {} (CAPPED — incomplete under-approximation)\n",
            report.ifds_steps
        ));
    } else {
        out.push_str(&format!("ifds steps:      {}\n", report.ifds_steps));
    }

    out.push_str(&format!("\nhits: {}\n", report.hits.len()));
    for (i, h) in report.hits.iter().enumerate() {
        out.push_str(&format!(
            "[{}] sink {} (call i{}, {}) fact: {}\n",
            i + 1,
            h.sink,
            h.call,
            h.position,
            h.fact,
        ));
        if let Some(loc) = h.location {
            out.push_str(&format!("    at {}\n", render_loc(loc)));
        }
        out.push_str(&format!(
            "    seed: fn {} {}, fact {}\n",
            h.seed.function, h.seed.function_name, h.seed.fact
        ));
        if !h.path.is_empty() {
            out.push_str("    path:\n");
            for step in &h.path {
                let loc = step
                    .location
                    .map(|l| format!(" ({})", render_loc(l)))
                    .unwrap_or_default();
                out.push_str(&format!("      i{}  {}{}\n", step.inst, step.op, loc));
            }
        }
    }

    let st = &report.stats;
    out.push_str(&format!(
        "\nstats: lookups={} neg-cache={} body-step={} native-keep={} unknown={}\n",
        st.lookups,
        st.negative_cache_hits,
        st.sites_body_step,
        st.sites_native_keep,
        st.sites_unknown
    ));
    let hits_line = render_name_counts(&report.summary_hits);
    out.push_str(&format!("summary hits: {hits_line}\n"));
    let misses_line = render_name_counts(&report.summary_misses);
    out.push_str(&format!("summary misses: {misses_line}\n"));
    out
}

fn render_loc(loc: LocReport) -> String {
    match loc.column {
        Some(col) => format!("line {}, col {}", loc.line, col),
        None => format!("line {}", loc.line),
    }
}

fn render_name_counts(counts: &BTreeMap<String, usize>) -> String {
    if counts.is_empty() {
        return "(none)".to_string();
    }
    counts
        .iter()
        .map(|(name, n)| format!("{name}={n}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Render reports per `--json`: a single module yields one object,
/// several modules yield an array.
pub fn render(reports: &[TaintCliReport], json: bool) -> Result<String, CliError> {
    if json {
        let value = if reports.len() == 1 {
            serde_json::to_value(&reports[0])
        } else {
            serde_json::to_value(reports)
        }
        .map_err(|e| CliError::Tool(format!("failed to serialize report: {e}")))?;
        serde_json::to_string_pretty(&value)
            .map_err(|e| CliError::Tool(format!("failed to serialize report: {e}")))
    } else {
        Ok(reports
            .iter()
            .map(render_text)
            .collect::<Vec<_>>()
            .join("\n"))
    }
}
