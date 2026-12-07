//! `erek analyze` — structural & pointer analysis report over lifted SSA IR,
//! delegating computation to [`erek::pipeline::analyze`] (`ADR-27`, `#125`).

pub use erek::pipeline::analyze::{
    AnalyzeOptions, AnalyzeReport, CallSiteReport, CallTarget, CallgraphReport, DomNode,
    DominatorTree, FunctionCallgraph, PtaReport, ResolutionReport, SummaryReport,
};

use crate::input::InputModule;
use crate::{CliError, ExecContext, StderrObserver};

/// Decode, lift, and analyze one module.
pub fn report(module: &InputModule, opts: AnalyzeOptions) -> Result<AnalyzeReport, CliError> {
    report_with_name_cache(module, opts, None)
}

/// Decode, lift, and analyze one module with optional OpenHarmony `arkguard`
/// [`erek::NameCache`] function-name symbolication.
pub fn report_with_name_cache(
    module: &InputModule,
    opts: AnalyzeOptions,
    name_cache: Option<&erek::NameCache>,
) -> Result<AnalyzeReport, CliError> {
    Ok(erek::pipeline::analyze::report_with_name_cache(
        module, opts, name_cache,
    )?)
}

/// Owned twin of [`report`] forwarding forensic warnings and optional phase
/// timings through [`ExecContext`].
pub fn report_owned(
    module: InputModule,
    opts: AnalyzeOptions,
    ctx: ExecContext,
) -> Result<AnalyzeReport, CliError> {
    report_owned_with_name_cache(module, opts, None, ctx)
}

/// Owned twin of [`report_with_name_cache`] forwarding forensic warnings and
/// optional phase timings through [`ExecContext`].
pub fn report_owned_with_name_cache(
    module: InputModule,
    opts: AnalyzeOptions,
    name_cache: Option<&erek::NameCache>,
    ctx: ExecContext,
) -> Result<AnalyzeReport, CliError> {
    let mut obs = StderrObserver {
        timings: ctx.timings,
    };
    Ok(erek::pipeline::analyze::report_owned_with_name_cache(
        module,
        opts,
        name_cache,
        ctx.exec_options(),
        &mut obs,
    )?)
}

/// Human-readable rendering of one report (goes to `stdout`).
pub fn render_text(report: &AnalyzeReport) -> String {
    let s = &report.summary;
    let mut out = format!(
        "module:          {} ({})\n\
         input bytes:     {}\n\
         functions:       {} ({} external)\n\
         blocks:          {}\n\
         instructions:    {}\n\
         call sites:      {}\n\
         resolution:      {} internal, {} external, {} mixed, {} unknown\n",
        report.module,
        report.provenance,
        report.input_bytes,
        s.functions,
        s.external_functions,
        s.blocks,
        s.instructions,
        s.call_sites,
        s.resolution.resolved_internal,
        s.resolution.resolved_external,
        s.resolution.resolved_mixed,
        s.resolution.unknown,
    );
    match &s.entry {
        Some(name) => out.push_str(&format!("entry:           {name}\n")),
        None => out.push_str("entry:           (none)\n"),
    }
    if let Some(pta) = &report.pta {
        let capped_tag = if pta.capped { ", capped" } else { "" };
        out.push_str(&format!(
            "pta:             rung {}, {} activations, {} facts, {} flow edges, {} call edges, {} partial, {} env rounds{}\n\
             pta root sliced: {}\n",
            pta.alias_rung_used,
            pta.activations,
            pta.facts,
            pta.flow_edges,
            pta.call_edges_resolved,
            pta.call_sites_partial,
            pta.env_rounds,
            capped_tag,
            pta.root_sliced,
        ));
    }

    if let Some(cg) = &report.callgraph {
        out.push_str("\ncall graph:\n");
        for f in &cg.functions {
            out.push_str(&format!("  fn {} {}:\n", f.function_index, f.function));
            for site in &f.sites {
                let targets = if site.targets.is_empty() {
                    "<unknown callees>".to_string()
                } else {
                    site.targets
                        .iter()
                        .map(|t| {
                            if t.external {
                                format!("fn {} {} (external)", t.index, t.name)
                            } else {
                                format!("fn {} {}", t.index, t.name)
                            }
                        })
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                let incomplete = if site.resolution_complete {
                    ""
                } else {
                    " (incomplete)"
                };
                out.push_str(&format!(
                    "    i{}: {} call [{}]{} -> {}\n",
                    site.inst, site.kind, site.edge_kind, incomplete, targets
                ));
            }
        }
    }

    if let Some(trees) = &report.dominators {
        out.push_str("\ndominators:\n");
        for t in trees {
            out.push_str(&format!(
                "  fn {} {} ({} blocks, {} reachable):\n",
                t.function_index, t.function, t.blocks, t.reachable
            ));
            for n in &t.nodes {
                let indent = "    ".repeat(n.depth + 1);
                match n.idom {
                    Some(idom) => out.push_str(&format!("{indent}b{} <- b{idom}\n", n.block)),
                    None => out.push_str(&format!("{indent}b{}\n", n.block)),
                }
            }
        }
    }
    out
}

/// Render reports per `--json`: a single module yields one object,
/// several modules yield an array.
pub fn render(reports: &[AnalyzeReport], json: bool) -> Result<String, CliError> {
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

#[cfg(test)]
mod tests {
    use erek::ir::{ClassData, ClassId, FuncRole, FunctionData, FunctionKind, Module};
    use erek::pipeline::analyze::discover_entry_name;

    fn push_func(m: &mut Module, name: &str, role: FuncRole) {
        if m.classes.is_empty() {
            let desc = m.sym.intern("LGlobal;");
            m.classes.push(ClassData::new(desc, desc));
        }
        let sym = m.sym.intern(name);
        let mut fd = FunctionData::new(ClassId::new(0), sym, FunctionKind::Function);
        fd.role = role;
        m.functions.push(fd);
    }

    #[test]
    fn entry_discovery_prefers_module_init_role_with_func_main_0_fallback() {
        let mut m = Module::new();
        push_func(&mut m, "helper", FuncRole::Normal);
        push_func(&mut m, "cctor", FuncRole::ClassStaticInit);
        push_func(&mut m, "func_main_0", FuncRole::Normal);
        push_func(&mut m, "global_init", FuncRole::ModuleInit);
        assert_eq!(discover_entry_name(&m).as_deref(), Some("global_init"));

        let mut fallback = Module::new();
        push_func(&mut fallback, "cctor", FuncRole::ClassStaticInit);
        push_func(&mut fallback, "__harness__", FuncRole::SyntheticHarness);
        push_func(&mut fallback, "func_main_0", FuncRole::Normal);
        assert_eq!(
            discover_entry_name(&fallback).as_deref(),
            Some("func_main_0")
        );

        let mut none_mod = Module::new();
        push_func(&mut none_mod, "cctor", FuncRole::ClassStaticInit);
        push_func(&mut none_mod, "__harness__", FuncRole::SyntheticHarness);
        push_func(&mut none_mod, "ordinary", FuncRole::Normal);
        assert_eq!(discover_entry_name(&none_mod), None);
    }
}
