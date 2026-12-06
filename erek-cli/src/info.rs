//! `erek info` — readelf-style summary of an `.abc` or `.hbc` file, delegating
//! container inspection and `--verify` streaming checks to [`erek::pipeline::info`]
//! (`ADR-27`, `#125`).

pub use erek::pipeline::info::{Counts, HbcCounts, InfoReport, VerifyReport};

use crate::CliError;
use crate::input::InputModule;

/// Inspect one module and build its [`InfoReport`]. With `verify`, full streaming
/// bytecode and debug-info verification runs and any failure is reported as
/// [`CliError::Tool`] (exit code 2).
pub fn report(module: &InputModule, verify: bool) -> Result<InfoReport, CliError> {
    Ok(erek::pipeline::info::report(module, verify)?)
}

/// Inspect a Meta Hermes `.hbc` byte buffer (`v84`–`v99`) and build its [`InfoReport`].
pub fn report_hbc(
    name: &str,
    provenance: &str,
    bytes: &[u8],
    verify: bool,
) -> Result<InfoReport, CliError> {
    Ok(erek::pipeline::info::report_hbc(
        name, provenance, bytes, verify,
    )?)
}

/// Zero-copy twin of [`report`] over an `.abc` buffer whose trailing 16 bytes
/// are `[0u8; 16]` (`logical_len = padded_abc.len() - 16`), delegating to
/// [`erek::abc::inspect_summary_zeropadded`].
pub fn report_zeropadded(
    name: &str,
    provenance: &str,
    padded_abc: &[u8],
    verify: bool,
) -> Result<InfoReport, CliError> {
    Ok(erek::pipeline::info::report_zeropadded(
        name, provenance, padded_abc, verify,
    )?)
}

/// Human-readable rendering of one report (goes to `stdout`).
pub fn render_text(report: &InfoReport) -> String {
    let c = &report.counts;
    let mut out = if let Some(hbc) = &c.hbc {
        let mut s = format!(
            "module:          {} ({})\n\
             input bytes:     {}\n\
             format version:  {}\n\
             file type:       {}\n\
             header size:     {}\n\
             strings:         {}\n\
             classes:         {} ({} external)\n\
             methods:         {} ({} with body)\n\
             fields:          {}\n\
             debug infos:     {}\n\
             lossy strings:   {}\n\
             hbc regexps:     {}\n\
             hbc bigints:     {}\n\
             hbc cjs modules: {}\n\
             hbc fn sources:  {}\n",
            report.module,
            report.provenance,
            report.input_bytes,
            report.format_version,
            report.file_type,
            report.header_size,
            c.strings,
            c.classes,
            c.external_classes,
            c.methods,
            c.methods_with_body,
            c.fields,
            c.debug_infos,
            c.lossy_strings,
            hbc.reg_exps,
            hbc.bigints,
            hbc.cjs_modules,
            hbc.function_sources,
        );
        if let Some(variant) = hbc.v98_variant {
            s.push_str(&format!("hbc v98 variant: {variant}\n"));
        }
        if hbc.obj_shape_tables > 0 {
            s.push_str(&format!("hbc shapes:      {}\n", hbc.obj_shape_tables));
        }
        if hbc.string_switch_imms > 0 {
            s.push_str(&format!("hbc str switch:  {}\n", hbc.string_switch_imms));
        }
        s.push_str(&format!("footer sha1:     {}\n", hbc.footer_sha1));
        s
    } else {
        format!(
            "module:          {} ({})\n\
             input bytes:     {}\n\
             format version:  {}\n\
             file type:       {}\n\
             checksum:        {:#010x}\n\
             header size:     {}\n\
             strings:         {}\n\
             classes:         {} ({} external)\n\
             methods:         {} ({} with body)\n\
             fields:          {}\n\
             literal arrays:  {}\n\
             entity index:    {} entries\n\
             debug infos:     {}\n\
             lossy strings:   {}\n",
            report.module,
            report.provenance,
            report.input_bytes,
            report.format_version,
            report.file_type,
            report.checksum,
            report.header_size,
            c.strings,
            c.classes,
            c.external_classes,
            c.methods,
            c.methods_with_body,
            c.fields,
            c.literal_arrays,
            c.entity_index_entries,
            c.debug_infos,
            c.lossy_strings,
        )
    };
    if let Some(v) = &report.verify {
        out.push_str(&format!(
            "verify:          {} ({} methods, {} instructions decoded)\n",
            v.verdict, v.methods_checked, v.instructions_decoded
        ));
    }
    out
}

/// Render reports per `--json`: a single module yields one object,
/// several modules yield an array.
pub fn render(reports: &[InfoReport], json: bool) -> Result<String, CliError> {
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
