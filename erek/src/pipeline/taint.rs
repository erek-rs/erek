//! Terminal-free source -> sink IFDS taint analysis pipeline (`erek taint`)
//! supporting single-module `.abc`/`.hbc`, cross-module linked containers, and
//! automatic hybrid RNOH (`CompositePlatform`) pairing (`ADR-27`, `#125`).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use erek_analysis::dataflow::heap::FieldKey;
use erek_ir::{Loc, Module, Sym};
use erek_taint::{Fact, TaintBase, TaintConfig, TaintFact, TaintReport};
use serde::Serialize;

use crate::error::{ErekError, Result};
use crate::input::InputModule;
use crate::lift::lift_module_parts;
use crate::observer::{ExecOptions, NoopObserver, PhaseTiming, PipelineObserver};
use crate::preset::{rnoh_composite_model, rnoh_composite_platform};

/// Machine-readable taint report of one module or linked multi-module bundle.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct TaintPipelineReport {
    /// Module name (or `+`-joined linked module names).
    pub module: String,
    /// Container/file provenance chain.
    pub provenance: String,
    /// Echoed effective [`TaintConfig`].
    pub config: ConfigReport,
    /// Source -> sink taint hits in deterministic order.
    pub hits: Vec<HitReport>,
    /// Summary-registry counters.
    pub stats: StatsReport,
    /// Summary hit counts by builtin/extra summary name.
    pub summary_hits: BTreeMap<String, usize>,
    /// Unmatched callee name counts.
    pub summary_misses: BTreeMap<String, usize>,
    /// `(call site, summary name)` applications in deterministic order.
    pub summaries_applied: Vec<SummaryApplication>,
    /// Total propagated IFDS path edges.
    pub path_edges: usize,
    /// Callback-summary sites whose callback resolved to user bodies.
    pub gap_sites_resolved: usize,
    /// Callback-summary sites with an unresolved callback value.
    pub gap_sites_unresolved: usize,
    /// Effective alias rung used (`2` can degrade to `1` on PTA step budget exhaustion).
    pub alias_rung_used: u8,
    /// Whether Rung-2 pointer analysis ran in demand-driven root-sliced mode.
    pub pta_root_sliced: bool,
    /// Total IFDS solver dispatch steps executed.
    pub ifds_steps: usize,
    /// Whether `ifds_step_budget` stopped tabulation before fixed point.
    pub ifds_capped: bool,
}

/// Echoed effective [`TaintConfig`] fields for self-describing JSON reports.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ConfigReport {
    /// Configured source specs as rendered debug strings.
    pub sources: Vec<String>,
    /// Configured sink specs as rendered debug strings.
    pub sinks: Vec<String>,
    /// Whether the builtin summary set was registered.
    pub builtin_summaries: bool,
    /// Number of extra user summaries.
    pub extra_summaries: usize,
    /// Dummy-main coverage toggle.
    pub seed_all_functions: bool,
    /// `followReturnsPastSeeds` toggle.
    pub follow_returns_past_seeds: bool,
    /// Unknown-call identity heuristic toggle.
    pub native_identity: bool,
    /// Platform lifecycle harness synthesis toggle (`ohos_lifecycle` wire key for CLI JSON parity).
    pub ohos_lifecycle: bool,
    /// Access-path `k`-limit.
    pub max_field_chain: usize,
    /// Requested alias rung.
    pub alias_rung: u8,
    /// Optional Rung-2 pointer-analysis step budget override.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pta_step_budget: Option<usize>,
    /// Optional IFDS tabulation step budget override.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ifds_step_budget: Option<usize>,
}

/// One source -> sink taint hit.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct HitReport {
    /// Matched sink name.
    pub sink: String,
    /// Sink call instruction `InstId` arena index.
    pub call: u32,
    /// Source location, when present.
    pub location: Option<LocReport>,
    /// Tainted operand position (`arg N`, `this`, `base`, `callee`).
    pub position: String,
    /// Rendered taint fact at the sink.
    pub fact: String,
    /// Seed from which the flow derived.
    pub seed: SeedReport,
    /// Seed-first propagation path.
    pub path: Vec<PathStepReport>,
}

/// 1-based source line and optional 1-based column.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct LocReport {
    /// 1-based source line.
    pub line: u32,
    /// 1-based source column, when present.
    pub column: Option<u32>,
}

/// Seed anchor function and initial fact of a [`HitReport`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SeedReport {
    /// Anchor function `FuncId` arena index.
    pub function: u32,
    /// Anchor function resolved display name.
    pub function_name: String,
    /// Rendered seed fact (`"zero"` for the `Λ` fact).
    pub fact: String,
}

/// One step along a [`HitReport`] propagation path.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PathStepReport {
    /// Instruction `InstId` arena index.
    pub inst: u32,
    /// Source location, when present.
    pub location: Option<LocReport>,
    /// IR `Op` variant tag.
    pub op: String,
}

/// One summary application at a call site.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SummaryApplication {
    /// Call-site `InstId` arena index.
    pub inst: u32,
    /// Applied summary name.
    pub summary: String,
}

/// Summary-registry counters (`erek_taint::RegistryStats`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct StatsReport {
    /// Summary lookups performed.
    pub lookups: usize,
    /// Negative-cache hits.
    pub negative_cache_hits: usize,
    /// Call sites stepped into (no summary, callee has a body).
    pub sites_body_step: usize,
    /// Call sites conservatively kept (native/builtin fallback).
    pub sites_native_keep: usize,
    /// Call sites with no resolvable name.
    pub sites_unknown: usize,
}

/// Decode, lift, and run IFDS taint analysis over one [`InputModule`].
pub fn report(module: &InputModule, config: &TaintConfig) -> Result<TaintPipelineReport> {
    report_with_name_cache(module, config, None)
}

/// Decode, lift, and run IFDS taint analysis over one [`InputModule`] with
/// optional OpenHarmony `arkguard` [`erek_model_ohos::NameCache`] report symbolication.
pub fn report_with_name_cache(
    module: &InputModule,
    config: &TaintConfig,
    name_cache: Option<&erek_model_ohos::NameCache>,
) -> Result<TaintPipelineReport> {
    report_owned_with_name_cache(
        module.clone(),
        config,
        name_cache,
        ExecOptions::default(),
        &mut NoopObserver,
    )
}

/// Owned twin of [`report`] accepting `exec` and `observer`.
pub fn report_owned(
    module: InputModule,
    config: &TaintConfig,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<TaintPipelineReport> {
    report_owned_with_name_cache(module, config, None, exec, observer)
}

/// Owned twin of [`report_with_name_cache`] accepting `exec` and `observer`.
pub fn report_owned_with_name_cache(
    module: InputModule,
    config: &TaintConfig,
    name_cache: Option<&erek_model_ohos::NameCache>,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<TaintPipelineReport> {
    if module.kind.is_hbc() && name_cache.is_some() {
        return Err(ErekError::user(
            "--name-cache is only supported on OpenHarmony .abc inputs",
        ));
    }
    if config.alias_rung > 2 {
        return Err(ErekError::user(format!(
            "invalid alias_rung {} (expected 0, 1, or 2)",
            config.alias_rung
        )));
    }
    let InputModule {
        name,
        kind,
        abc,
        module_json,
        provenance,
    } = module;
    let mut run_cfg = config.clone();
    if run_cfg.manifest_json.is_none()
        && let Some(mj) = module_json.as_deref()
        && let Ok(txt) = std::str::from_utf8(mj)
    {
        run_cfg.manifest_json = Some(txt.to_owned());
    }
    drop(module_json);
    run_single_with_cfg(
        name, kind, provenance, abc, run_cfg, name_cache, exec, observer,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "unpacked InputModule fields plus optional NameCache and observer avoid cloning metadata"
)]
fn run_single_with_cfg(
    name: String,
    kind: erek_pkg::BytecodeKind,
    provenance: String,
    abc: Arc<[u8]>,
    mut run_cfg: TaintConfig,
    name_cache: Option<&erek_model_ohos::NameCache>,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<TaintPipelineReport> {
    if run_cfg.platform_model.is_none() {
        if kind.is_hbc() {
            erek_model_rn::attach_rn_model(&mut run_cfg);
        } else {
            erek_model_ohos::attach_ohos_model(&mut run_cfg);
        }
    }
    let retain_cap = kind.is_hbc() || run_cfg.lifecycle_harness;
    let ir = lift_module_parts(
        kind,
        abc,
        &name,
        &provenance,
        retain_cap,
        true,
        exec,
        observer,
    )?;
    let t_taint = observer.wants_timings().then(Instant::now);
    let prepared = erek_taint::PreparedModule::try_prepare_owned(ir, &run_cfg)
        .map_err(|e| ErekError::processing(e.to_string()))?;
    let report = erek_taint::try_run_taint_prepared(&prepared, &run_cfg)
        .map_err(|e| ErekError::processing(e.to_string()))?
        .into_value();
    let out = build_report_with_name_cache(
        &name,
        &provenance,
        &run_cfg,
        prepared.module(),
        &report,
        name_cache,
    );
    if let Some(start) = t_taint {
        observer.on_phase_timing(PhaseTiming {
            label: name,
            phase: "taint",
            elapsed: start.elapsed(),
        });
    }
    Ok(out)
}

/// Decode, lift, link all `modules` into one unified [`Module`] (automatically
/// pairing hybrid `.abc` + `.hbc` bundles via [`rnoh_composite_platform`]), and
/// run whole-application cross-module taint analysis.
pub fn report_linked(modules: &[InputModule], config: &TaintConfig) -> Result<TaintPipelineReport> {
    report_linked_with_name_cache(modules, config, None)
}

/// Decode, lift, link all `modules` into one unified [`Module`], and run
/// whole-application cross-module taint analysis with optional OpenHarmony
/// `arkguard` [`erek_model_ohos::NameCache`] report symbolication.
pub fn report_linked_with_name_cache(
    modules: &[InputModule],
    config: &TaintConfig,
    name_cache: Option<&erek_model_ohos::NameCache>,
) -> Result<TaintPipelineReport> {
    report_linked_owned_with_name_cache(
        modules.to_vec(),
        config,
        name_cache,
        ExecOptions::default(),
        &mut NoopObserver,
    )
}

/// Owned twin of [`report_linked`] accepting `exec` and `observer`.
pub fn report_linked_owned(
    modules: Vec<InputModule>,
    config: &TaintConfig,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<TaintPipelineReport> {
    report_linked_owned_with_name_cache(modules, config, None, exec, observer)
}

/// Owned twin of [`report_linked_with_name_cache`] accepting `exec` and `observer`.
pub fn report_linked_owned_with_name_cache(
    mut modules: Vec<InputModule>,
    config: &TaintConfig,
    name_cache: Option<&erek_model_ohos::NameCache>,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<TaintPipelineReport> {
    if modules.is_empty() {
        return Err(ErekError::user("no bytecode modules provided"));
    }
    if config.alias_rung > 2 {
        return Err(ErekError::user(format!(
            "invalid alias_rung {} (expected 0, 1, or 2)",
            config.alias_rung
        )));
    }
    if modules.len() == 1 {
        return report_owned_with_name_cache(
            modules.swap_remove(0),
            config,
            name_cache,
            exec,
            observer,
        );
    }

    let has_abc = modules
        .iter()
        .any(|m| m.kind == erek_pkg::BytecodeKind::Abc);
    if !has_abc && name_cache.is_some() {
        return Err(ErekError::user(
            "--name-cache is only supported on OpenHarmony .abc inputs",
        ));
    }
    let has_hbc = modules.iter().any(|m| m.kind.is_hbc());
    let uses_composite_preset = config
        .platform_model
        .as_ref()
        .is_none_or(|pm| pm.leaf_models().is_some());
    let is_hybrid_rnoh = has_abc && has_hbc && uses_composite_preset;

    if is_hybrid_rnoh {
        let mut manifests = Vec::new();
        let mut names = Vec::with_capacity(modules.len());
        let mut provs = Vec::with_capacity(modules.len());
        let mut abc_modules = Vec::new();
        let mut hbc_modules = Vec::new();
        for m in modules {
            let InputModule {
                name,
                kind,
                abc,
                module_json,
                provenance,
            } = m;
            if let Some(mj) = module_json.as_deref()
                && let Ok(txt) = std::str::from_utf8(mj)
                && !manifests.iter().any(|existing| existing == txt)
            {
                manifests.push(txt.to_owned());
            }
            drop(module_json);
            let ir = lift_module_parts(kind, abc, &name, &provenance, true, true, exec, observer)?;
            names.push(name.clone());
            provs.push(provenance);
            if kind == erek_pkg::BytecodeKind::Abc {
                abc_modules.push((name, ir));
            } else {
                hbc_modules.push((name, ir));
            }
        }
        let abc_class_count: usize = abc_modules.iter().map(|(_, m)| m.classes.len()).sum();
        let (merged_ir, _rnoh_rep) =
            rnoh_composite_platform().link_bridge_modules(abc_modules, hbc_modules);
        let mut is_abc_class = vec![false; merged_ir.classes.len()];
        for flag in is_abc_class.iter_mut().take(abc_class_count) {
            *flag = true;
        }
        let linked_name = names.join("+");
        let linked_prov = provs.join(" + ");
        let mut run_cfg = config.clone();
        if run_cfg.platform_model.is_none() {
            run_cfg.platform_model = Some(rnoh_composite_model());
        }
        if run_cfg.manifest_json.is_none() && !manifests.is_empty() {
            run_cfg.manifest_json = Some(manifests.join("\n"));
        }
        let t_taint = observer.wants_timings().then(Instant::now);
        let prepared = erek_taint::PreparedModule::try_prepare_owned(merged_ir, &run_cfg)
            .map_err(|e| ErekError::processing(e.to_string()))?;
        let rep = erek_taint::try_run_taint_prepared(&prepared, &run_cfg)
            .map_err(|e| ErekError::processing(e.to_string()))?
            .into_value();
        let out = build_report_scoped(
            &linked_name,
            &linked_prov,
            &run_cfg,
            prepared.module(),
            &rep,
            name_cache,
            Some(is_abc_class.as_slice()),
        );
        if let Some(start) = t_taint {
            observer.on_phase_timing(PhaseTiming {
                label: linked_name,
                phase: "taint",
                elapsed: start.elapsed(),
            });
        }
        return Ok(out);
    }

    let all_hbc = !modules.is_empty() && modules.iter().all(|m| m.kind.is_hbc());
    let mixed_abc_hbc = has_abc && has_hbc;
    let mut module_kinds = Vec::with_capacity(modules.len());
    let mut manifests = Vec::new();
    let mut names = Vec::with_capacity(modules.len());
    let mut provs = Vec::with_capacity(modules.len());
    let mut first_err: Option<ErekError> = None;
    let retain_for_nc = name_cache.is_some_and(|nc| !nc.is_empty());
    let stream = modules.into_iter().enumerate().map_while(|(idx, m)| {
        let InputModule {
            name,
            kind,
            abc,
            module_json,
            provenance,
        } = m;
        if let Some(mj) = module_json.as_deref()
            && let Ok(txt) = std::str::from_utf8(mj)
            && !manifests.iter().any(|existing| existing == txt)
        {
            manifests.push(txt.to_owned());
        }
        drop(module_json);
        let retain_cap = idx == 0 || retain_for_nc;
        match lift_module_parts(
            kind,
            abc,
            &name,
            &provenance,
            retain_cap,
            true,
            exec,
            observer,
        ) {
            Ok(ir) => {
                module_kinds.push(kind);
                names.push(name.clone());
                provs.push(provenance);
                Some((name, ir))
            }
            Err(e) => {
                first_err = Some(e);
                None
            }
        }
    });
    let use_rn_policy = all_hbc
        || config
            .platform_model
            .as_ref()
            .is_some_and(|pm| Arc::ptr_eq(pm, &erek_model_rn::rn_platform_model()));
    let spec_policy = if use_rn_policy {
        erek_model_rn::RN_SPECIFIER_POLICY
    } else {
        erek_model_ohos::OHOS_SPECIFIER_POLICY
    };
    let merged_res = erek_analysis::module_link::try_merge_ir_modules_with_origins(
        stream,
        &erek_analysis::module_link::SpecifierPolicyChain::single(spec_policy),
    );
    if let Some(err) = first_err {
        return Err(err);
    }
    let erek_analysis::module_link::MergedIrModules {
        module: merged_ir,
        origins,
    } = merged_res.map_err(|e| ErekError::processing(e.to_string()))?;
    let is_abc_class: Option<Vec<bool>> = (mixed_abc_hbc && retain_for_nc).then(|| {
        (0..merged_ir.classes.len())
            .map(|ci| {
                origins
                    .class_origin(erek_ir::ClassId::new(ci as u32))
                    .and_then(|o| module_kinds.get(o.module_index as usize))
                    .is_some_and(|&k| k == erek_pkg::BytecodeKind::Abc)
            })
            .collect()
    });
    let linked_name = names.join("+");
    let linked_prov = provs.join(" + ");
    let mut run_cfg = config.clone();
    if run_cfg.platform_model.is_none() {
        if all_hbc {
            erek_model_rn::attach_rn_model(&mut run_cfg);
        } else {
            erek_model_ohos::attach_ohos_model(&mut run_cfg);
        }
    }
    if run_cfg.manifest_json.is_none() && !manifests.is_empty() {
        run_cfg.manifest_json = Some(manifests.join("\n"));
    }
    let t_taint = observer.wants_timings().then(Instant::now);
    let prepared = erek_taint::PreparedModule::try_prepare_owned(merged_ir, &run_cfg)
        .map_err(|e| ErekError::processing(e.to_string()))?;
    let rep = erek_taint::try_run_taint_prepared(&prepared, &run_cfg)
        .map_err(|e| ErekError::processing(e.to_string()))?
        .into_value();
    let out = build_report_scoped(
        &linked_name,
        &linked_prov,
        &run_cfg,
        prepared.module(),
        &rep,
        name_cache,
        is_abc_class.as_deref(),
    );
    if let Some(start) = t_taint {
        observer.on_phase_timing(PhaseTiming {
            label: linked_name,
            phase: "taint",
            elapsed: start.elapsed(),
        });
    }
    Ok(out)
}

/// Project a raw [`TaintReport`] onto a serializable [`TaintPipelineReport`],
/// resolving symbol IDs against the prepared module's [`erek_ir::SymbolTable`].
#[must_use]
pub fn build_report(
    module_name: &str,
    provenance: &str,
    config: &TaintConfig,
    ir: &Module,
    report: &TaintReport,
) -> TaintPipelineReport {
    build_report_with_name_cache(module_name, provenance, config, ir, report, None)
}

/// Project a raw [`TaintReport`] onto a serializable [`TaintPipelineReport`]
/// with optional OpenHarmony `arkguard` [`erek_model_ohos::NameCache`] function
/// and property symbolication.
#[must_use]
pub fn build_report_with_name_cache(
    module_name: &str,
    provenance: &str,
    config: &TaintConfig,
    ir: &Module,
    report: &TaintReport,
    name_cache: Option<&erek_model_ohos::NameCache>,
) -> TaintPipelineReport {
    build_report_scoped(
        module_name,
        provenance,
        config,
        ir,
        report,
        name_cache,
        None,
    )
}

fn class_scope_masks(ir: &Module, allowed_class: &[bool]) -> (Vec<bool>, Vec<bool>) {
    let mut allowed_funcs = vec![false; ir.functions.len()];
    let mut allowed_insts = vec![false; ir.insts.len()];
    for (fi, fd) in ir.functions.iter().enumerate() {
        if fd.role == erek_ir::FuncRole::SyntheticHarness
            || !allowed_class
                .get(fd.class_id.index())
                .copied()
                .unwrap_or(false)
        {
            continue;
        }
        allowed_funcs[fi] = true;
        for &bid in &fd.blocks {
            if let Some(blk) = ir.block(bid) {
                for &iid in &blk.insts {
                    if let Some(slot) = allowed_insts.get_mut(iid.index()) {
                        *slot = true;
                    }
                }
            }
        }
    }
    (allowed_funcs, allowed_insts)
}

fn raw_func_name(ir: &Module, fid: erek_ir::FuncId) -> String {
    super::analyze::format_ir_func_name(ir, fid)
}

fn build_report_scoped(
    module_name: &str,
    provenance: &str,
    config: &TaintConfig,
    ir: &Module,
    report: &TaintReport,
    name_cache: Option<&erek_model_ohos::NameCache>,
    is_abc_class: Option<&[bool]>,
) -> TaintPipelineReport {
    let active_nc = name_cache.filter(|nc| !nc.is_empty() && !report.hits.is_empty());
    let scope_masks = active_nc.map(|nc| {
        let mut allowed_class = nc.covered_classes(ir);
        if let Some(abc_cls) = is_abc_class {
            for (idx, flag) in allowed_class.iter_mut().enumerate() {
                if !abc_cls.get(idx).copied().unwrap_or(false) {
                    *flag = false;
                }
            }
        }
        class_scope_masks(ir, &allowed_class)
    });
    let any_seed_allowed = scope_masks.as_ref().is_some_and(|(funcs, _)| {
        report
            .hits
            .iter()
            .any(|h| funcs.get(h.seed.0.index()).copied().unwrap_or(false))
    });
    let sym_funcs = if report.hits.len() > 1 && any_seed_allowed {
        active_nc.map(|nc| nc.symbolicate_module_functions(ir))
    } else {
        None
    };

    let hits = report
        .hits
        .iter()
        .map(|h| {
            let seed_allowed = scope_masks
                .as_ref()
                .is_some_and(|(funcs, _)| funcs.get(h.seed.0.index()).copied().unwrap_or(false));
            let sink_allowed = scope_masks
                .as_ref()
                .is_some_and(|(_, insts)| insts.get(h.call.index()).copied().unwrap_or(false));
            let seed_nc = seed_allowed.then_some(active_nc).flatten();
            let sink_nc = sink_allowed.then_some(active_nc).flatten();
            let function_name = if seed_allowed {
                if let Some(table) = sym_funcs.as_deref() {
                    table
                        .get(h.seed.0.index())
                        .and_then(Option::as_deref)
                        .map(str::to_owned)
                        .unwrap_or_else(|| raw_func_name(ir, h.seed.0))
                } else if let Some(nc) = seed_nc
                    && let Some(restored) = nc.symbolicate_function(ir, h.seed.0)
                {
                    restored
                } else {
                    raw_func_name(ir, h.seed.0)
                }
            } else {
                raw_func_name(ir, h.seed.0)
            };
            HitReport {
                sink: h.sink.clone(),
                call: h.call.index() as u32,
                location: h.loc.map(loc_report),
                position: h.position.clone(),
                fact: render_fact(ir, &h.fact, sink_nc),
                seed: SeedReport {
                    function: h.seed.0.index() as u32,
                    function_name,
                    fact: render_seed_fact(ir, &h.seed.1, seed_nc),
                },
                path: h
                    .path
                    .iter()
                    .map(|s| PathStepReport {
                        inst: s.inst.index() as u32,
                        location: s.loc.map(loc_report),
                        op: s.op.clone(),
                    })
                    .collect(),
            }
        })
        .collect();
    TaintPipelineReport {
        module: module_name.to_string(),
        provenance: provenance.to_string(),
        config: ConfigReport {
            sources: config.sources.iter().map(|s| format!("{s:?}")).collect(),
            sinks: config.sinks.iter().map(|s| format!("{s:?}")).collect(),
            builtin_summaries: config.builtin_summaries,
            extra_summaries: config.extra_summaries.len(),
            seed_all_functions: config.seed_all_functions,
            follow_returns_past_seeds: config.follow_returns_past_seeds,
            native_identity: config.native_identity,
            ohos_lifecycle: config.lifecycle_harness,
            max_field_chain: config.max_field_chain,
            alias_rung: config.alias_rung,
            pta_step_budget: config.pta_step_budget,
            ifds_step_budget: config.ifds_step_budget,
        },
        hits,
        stats: StatsReport {
            lookups: report.stats.lookups,
            negative_cache_hits: report.stats.negative_cache_hits,
            sites_body_step: report.stats.sites_body_step,
            sites_native_keep: report.stats.sites_native_keep,
            sites_unknown: report.stats.sites_unknown,
        },
        summary_hits: report.summary_hits.clone(),
        summary_misses: report.summary_misses.clone(),
        summaries_applied: report
            .summaries_applied
            .iter()
            .map(|(iid, name)| SummaryApplication {
                inst: iid.index() as u32,
                summary: name.clone(),
            })
            .collect(),
        path_edges: report.path_edges,
        gap_sites_resolved: report.gap_sites_resolved,
        gap_sites_unresolved: report.gap_sites_unresolved,
        alias_rung_used: report.alias_rung_used,
        pta_root_sliced: report.pta_root_sliced,
        ifds_steps: report.ifds_steps,
        ifds_capped: report.ifds_capped,
    }
}

fn loc_report(loc: Loc) -> LocReport {
    LocReport {
        line: loc.line,
        column: loc.column,
    }
}

fn render_fact(
    ir: &Module,
    fact: &TaintFact,
    name_cache: Option<&erek_model_ohos::NameCache>,
) -> String {
    let mut out = match &fact.base {
        TaintBase::Local(v) => format!("local v{}", v.index()),
        TaintBase::Heap(sites) => {
            let inner = sites
                .iter()
                .map(|i| format!("i{}", i.index()))
                .collect::<Vec<_>>()
                .join(", ");
            format!("heap {{{inner}}}")
        }
        TaintBase::Global(sym) => format!("global {}", resolve_sym(ir, *sym)),
        TaintBase::ModuleVar(cid, slot) => {
            if cid.index() == 0 && ir.classes.len() <= 1 {
                format!("modulevar {slot}")
            } else {
                format!("modulevar c{}:{slot}", cid.index())
            }
        }
        TaintBase::LexVar(level, slot) => format!("lexvar {level}:{slot}"),
    };
    for key in fact.fields.elements() {
        match key {
            FieldKey::Named(sym) => {
                out.push('.');
                let raw = resolve_sym(ir, *sym);
                if let Some(nc) = name_cache
                    && let Some(orig) = nc.symbolicate_property(&raw)
                {
                    out.push_str(orig);
                } else {
                    out.push_str(&raw);
                }
            }
            FieldKey::AnyIndex => out.push_str("[*]"),
            FieldKey::AnyDynamic => out.push_str("[dyn]"),
        }
    }
    out
}

fn render_seed_fact(
    ir: &Module,
    fact: &Fact,
    name_cache: Option<&erek_model_ohos::NameCache>,
) -> String {
    match fact {
        Fact::Zero => "zero".to_string(),
        Fact::Taint(t) => render_fact(ir, t, name_cache),
    }
}

fn resolve_sym(ir: &Module, sym: Sym) -> String {
    ir.sym
        .resolve(sym)
        .map(str::to_string)
        .unwrap_or_else(|| format!("<sym {}>", sym.index()))
}
