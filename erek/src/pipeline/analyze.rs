//! Terminal-free structural & pointer analysis report pipeline (`erek analyze`)
//! over lifted SSA IR (`ADR-27`, `#125`, `#148`).

use std::sync::Arc;
use std::time::Instant;

use erek_analysis::bridge::{AnalysisPlatform, PrepareCtx};
use erek_analysis::callgraph::{CallEdgeKind, CallGraph, CallTargets};
use erek_analysis::control::Dominators;
use erek_analysis::dataflow::alias::Rung1AliasOracle;
use erek_analysis::dataflow::pta::{self, DEFAULT_STEP_BUDGET, PtaConfig};
use erek_analysis::module_link::SpecifierPolicyChain;
use erek_ir::{CallKind, FuncId, Module};
use rayon::prelude::*;
use serde::Serialize;

use crate::error::{ErekError, ErrorCode, ErrorStage, Result};
use crate::input::InputModule;
use crate::lift::lift_module_parts;
use crate::observer::{ExecOptions, NoopObserver, PhaseTiming, PipelineObserver};

/// Optional sections, alias rung, and symbolication computed by [`report`] / [`report_owned`].
#[derive(Clone, Debug, Default)]
pub struct AnalyzeOptions {
    /// Include per-function call-site listing with resolved targets.
    pub callgraph: bool,
    /// Include per-function immediate-dominator tree.
    pub dominators: bool,
    /// Call-graph / alias rung (`0` = base `CallGraph::build_with_reactive`, `1` =
    /// `Rung1AliasOracle` + `CallGraph::refine_with_points_to`, `2` = Rung-2 PTA).
    pub alias_rung: u8,
    /// Optional Rung-2 pointer-analysis step budget override.
    pub pta_budget: Option<usize>,
    /// Optional OpenHarmony `arkguard` [`erek_model_ohos::NameCache`] function-name
    /// symbolication (`.abc` inputs only).
    pub name_cache: Option<Arc<erek_model_ohos::NameCache>>,
}

impl AnalyzeOptions {
    /// Attach an optional [`erek_model_ohos::NameCache`] handle for function-name symbolication.
    #[must_use]
    pub fn with_name_cache(mut self, name_cache: Option<Arc<erek_model_ohos::NameCache>>) -> Self {
        self.name_cache = name_cache;
        self
    }

    /// Clone these options with `name_cache` cleared to `None`.
    #[must_use]
    pub fn without_name_cache(&self) -> Self {
        let mut copy = self.clone();
        copy.name_cache = None;
        copy
    }
}

/// Machine-readable structural & pointer analysis report of one module.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct AnalyzeReport {
    /// Module name (container provenance or file stem).
    pub module: String,
    /// Container/file provenance chain.
    pub provenance: String,
    /// Input bytecode payload size in bytes.
    pub input_bytes: usize,
    /// Module-level IR arena counts and call-graph resolution histogram.
    pub summary: SummaryReport,
    /// Present only when Rung-2 pointer analysis (`alias_rung == 2`) ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pta: Option<PtaReport>,
    /// Present only when `AnalyzeOptions::callgraph` is `true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub callgraph: Option<CallgraphReport>,
    /// Present only when `AnalyzeOptions::dominators` is `true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dominators: Option<Vec<DominatorTree>>,
}

/// Rung-2 pointer-analysis telemetry (`alias_rung == 2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct PtaReport {
    /// Effective alias rung used (`2` when PTA converged within budget; `1` on Rung-1 fallback).
    pub alias_rung_used: u8,
    /// Worklist activations executed.
    pub activations: usize,
    /// Total abstract heap/value facts materialized.
    pub facts: usize,
    /// Constraint-graph flow edges added.
    pub flow_edges: usize,
    /// Indirect call edges newly resolved by PTA.
    pub call_edges_resolved: usize,
    /// Call sites whose points-to set remained incomplete.
    pub call_sites_partial: usize,
    /// Lexical/module environment rounds executed.
    pub env_rounds: usize,
    /// Functions collapsed from 1-CFA to 0-CFA due to high context fan-in.
    pub collapsed_0cfa_funcs: usize,
    /// Whether the step budget was exhausted before fixed point.
    pub capped: bool,
    /// Whether PTA ran in demand-driven root-sliced mode.
    pub root_sliced: bool,
}

/// Module-level counts (IR arena sizes) and call-site resolution histogram.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SummaryReport {
    /// Functions in the IR function table.
    pub functions: usize,
    /// External (bodiless) function declarations.
    pub external_functions: usize,
    /// Basic blocks across all functions.
    pub blocks: usize,
    /// Instructions across all functions.
    pub instructions: usize,
    /// Call sites recorded in the call graph.
    pub call_sites: usize,
    /// Call-site resolution histogram.
    pub resolution: ResolutionReport,
    /// Discovered module entry function name, if present.
    pub entry: Option<String>,
}

/// Call-site resolution histogram.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct ResolutionReport {
    /// Sites resolved to internal (has-body) functions only.
    pub resolved_internal: usize,
    /// Sites resolved to external declarations only.
    pub resolved_external: usize,
    /// Sites with mixed internal + external targets.
    pub resolved_mixed: usize,
    /// Unresolved sites (`UnknownCallees`).
    pub unknown: usize,
}

/// Per-function call-site listing in `FuncId` order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CallgraphReport {
    /// Per-function call-site lists.
    pub functions: Vec<FunctionCallgraph>,
}

/// Call sites belonging to one function.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FunctionCallgraph {
    /// The function's `FuncId` arena index.
    pub function_index: u32,
    /// Resolved function display name.
    pub function: String,
    /// Call sites in instruction order.
    pub sites: Vec<CallSiteReport>,
}

/// One call site in [`FunctionCallgraph`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CallSiteReport {
    /// The call instruction's `InstId` arena index.
    pub inst: u32,
    /// Snake-case IR `CallKind` tag (`direct`, `dynamic`, `apply`, `new`, etc.).
    pub kind: String,
    /// Edge classification (`direct`, `resolved_value_flow`, `unknown_callees`).
    pub edge_kind: String,
    /// Whether callee target resolution was complete.
    pub resolution_complete: bool,
    /// Resolved callees (empty iff `edge_kind == "unknown_callees"`).
    pub targets: Vec<CallTarget>,
}

/// One resolved callee target in [`CallSiteReport`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CallTarget {
    /// Callee `FuncId` arena index.
    pub index: u32,
    /// Resolved callee display name.
    pub name: String,
    /// Whether the callee is an external (bodiless) declaration.
    pub external: bool,
}

/// One function's immediate-dominator tree.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DominatorTree {
    /// Function `FuncId` arena index.
    pub function_index: u32,
    /// Resolved function display name.
    pub function: String,
    /// Total blocks owned by the function (including unreachable blocks).
    pub blocks: usize,
    /// Blocks reachable from entry.
    pub reachable: usize,
    /// Reachable nodes in reverse post-order.
    pub nodes: Vec<DomNode>,
}

/// One node in a [`DominatorTree`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct DomNode {
    /// Block `BlockId` arena index.
    pub block: u32,
    /// Immediate dominator (`None` on entry block).
    pub idom: Option<u32>,
    /// Dominator-tree depth (`0` on entry block).
    pub depth: usize,
}

const ENTRY_NAME: &str = "func_main_0";

/// Decode, lift, and analyze one [`InputModule`].
pub fn report(module: &InputModule, opts: AnalyzeOptions) -> Result<AnalyzeReport> {
    report_arc(
        module.name.clone(),
        module.kind,
        module.provenance.clone(),
        Arc::clone(&module.abc),
        &opts,
        ExecOptions::default(),
        &mut NoopObserver,
    )
}

/// Owned twin of [`report`] accepting `exec` and `observer`.
pub fn report_owned(
    module: InputModule,
    opts: AnalyzeOptions,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<AnalyzeReport> {
    let InputModule {
        name,
        kind,
        abc,
        provenance,
        ..
    } = module;
    report_arc(name, kind, provenance, abc, &opts, exec, observer)
}

fn report_arc(
    name: String,
    kind: erek_pkg::BytecodeKind,
    provenance: String,
    abc: Arc<[u8]>,
    opts: &AnalyzeOptions,
    exec: ExecOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<AnalyzeReport> {
    if kind.is_hbc() && opts.name_cache.is_some() {
        return Err(ErekError::new(
            ErrorStage::Config,
            ErrorCode::InvalidArgument,
            "--name-cache is only supported on OpenHarmony .abc inputs",
        ));
    }
    if opts.alias_rung > 2 {
        return Err(ErekError::new(
            ErrorStage::Config,
            ErrorCode::InvalidArgument,
            format!(
                "invalid alias_rung {} (expected 0, 1, or 2)",
                opts.alias_rung
            ),
        ));
    }
    if opts.pta_budget.is_some() && opts.alias_rung < 2 {
        return Err(ErekError::new(
            ErrorStage::Config,
            ErrorCode::InvalidArgument,
            format!(
                "--pta-budget requires --alias-rung 2 (or --pta), got alias rung {}",
                opts.alias_rung
            ),
        ));
    }
    let input_bytes = abc.len();
    let ir = lift_module_parts(kind, abc, &name, &provenance, false, true, exec, observer)?;

    let t_an = observer.wants_timings().then(Instant::now);
    let (mut ctx, reactive, canary_policy) = if kind.is_hbc() {
        let model = erek_model_rn::RnAnalysisModel::new();
        let mut ctx = PrepareCtx::new(SpecifierPolicyChain::single(
            erek_model_rn::RN_SPECIFIER_POLICY,
        ));
        let reactive = Arc::new(model.build_reactive_model_with_ctx(&ir, &mut ctx));
        (ctx, reactive, erek_model_rn::RnChannels::CANARY_POLICY)
    } else {
        let model = erek_model_ohos::OhosAnalysisModel::new();
        let mut ctx = PrepareCtx::new(SpecifierPolicyChain::single(
            erek_model_ohos::OHOS_SPECIFIER_POLICY,
        ));
        let reactive = Arc::new(model.build_reactive_model_with_ctx(&ir, &mut ctx));
        (ctx, reactive, erek_model_ohos::OhosChannels::CANARY_POLICY)
    };
    let (graph, pta_report) = match opts.alias_rung {
        0 => {
            let links = ctx.ensure_links(&ir);
            let base = CallGraph::build_with_reactive(&ir, links, &reactive);
            drop(ctx);
            (base, None)
        }
        1 => {
            let links = ctx.ensure_links(&ir);
            let base = CallGraph::build_with_reactive(&ir, links, &reactive);
            let oracle = Rung1AliasOracle::with_links(&ir, &base, links, None);
            let cg = CallGraph::refine_with_points_to(&ir, &base, &oracle);
            drop(ctx);
            (cg, None)
        }
        2 => {
            let facts = ctx.freeze(&ir, Some(Arc::clone(&reactive)));
            let base = CallGraph::build_with_reactive(&ir, facts.links(), &reactive);
            let cfg = PtaConfig {
                step_budget: opts.pta_budget.unwrap_or(DEFAULT_STEP_BUDGET),
                reactive_model: Some(Arc::clone(&reactive)),
                facts: Some(Arc::clone(&facts)),
                canary_policy,
                ..PtaConfig::default()
            };
            let stage = pta::analyze_adaptive_with_links(
                &ir,
                facts.links(),
                &base,
                &cfg,
                opts.pta_budget.is_none(),
            )
            .into_value();
            let stats = *stage.stats();
            let alias_rung_used = stage.alias_rung_used();
            let cg = match stage {
                pta::AdaptivePtaStage::Rung2 { outcome, .. } => outcome.into_parts().graph,
                pta::AdaptivePtaStage::Rung1Fallback { graph, .. } => *graph,
            };
            drop(cfg);
            drop(facts);
            let rep = PtaReport {
                alias_rung_used,
                activations: stats.activations,
                facts: stats.facts,
                flow_edges: stats.flow_edges,
                call_edges_resolved: stats.call_edges_resolved,
                call_sites_partial: stats.call_sites_partial,
                env_rounds: stats.env_rounds,
                collapsed_0cfa_funcs: stats.collapsed_0cfa_funcs,
                capped: stats.capped,
                root_sliced: stats.root_sliced,
            };
            (cg, Some(rep))
        }
        other => {
            return Err(ErekError::new(
                ErrorStage::Config,
                ErrorCode::InvalidArgument,
                format!("invalid alias_rung {other} (expected 0, 1, or 2)"),
            ));
        }
    };
    let histogram = graph.histogram(&ir);
    let active_nc = opts.name_cache.as_deref().filter(|nc| !nc.is_empty());
    let sym_funcs = if opts.callgraph || opts.dominators {
        active_nc.map(|nc| nc.symbolicate_module_functions(&ir))
    } else {
        None
    };
    let multi_globals = has_multiple_static_globals(&ir);
    let entry = discover_entry_func(&ir).map(|fid| {
        if let Some(table) = sym_funcs.as_deref() {
            func_name_sym(&ir, fid, Some(table), multi_globals)
        } else if let Some(nc) = active_nc
            && let Some(restored) = nc.symbolicate_function(&ir, fid)
        {
            restored
        } else {
            format_ir_func_name_cached(&ir, fid, multi_globals)
        }
    });

    let callgraph = opts
        .callgraph
        .then(|| callgraph_section(&ir, &graph, sym_funcs.as_deref()));
    let dominators = opts
        .dominators
        .then(|| dominator_sections(&ir, sym_funcs.as_deref()));
    if let Some(start) = t_an {
        observer.on_phase_timing(PhaseTiming {
            label: name.clone(),
            phase: "analyze",
            elapsed: start.elapsed(),
        });
    }

    Ok(AnalyzeReport {
        module: name,
        provenance,
        input_bytes,
        summary: SummaryReport {
            functions: ir.functions.len(),
            external_functions: ir.functions.iter().filter(|f| f.is_external).count(),
            blocks: ir.blocks.len(),
            instructions: ir.insts.len(),
            call_sites: graph.site_count(),
            resolution: ResolutionReport {
                resolved_internal: histogram.resolved_internal,
                resolved_external: histogram.resolved_external,
                resolved_mixed: histogram.resolved_mixed,
                unknown: histogram.unknown,
            },
            entry,
        },
        pta: pta_report,
        callgraph,
        dominators,
    })
}

/// Discover the module's default entry-point function (`FuncId`), preferring
/// [`erek_ir::FuncRole::ModuleInit`] (`fd.role.is_module_init()`), falling back
/// to the dynamic `"func_main_0"` convention, and finally to a static
/// [`erek_ir::Dialect::StaticArkTS`] global `"main"` entry point.
#[must_use]
pub fn discover_entry_func(ir: &Module) -> Option<FuncId> {
    ir.functions
        .iter()
        .position(|fd| fd.role.is_module_init())
        .or_else(|| {
            ir.functions
                .iter()
                .position(|fd| ir.sym.resolve(fd.name) == Some(ENTRY_NAME))
        })
        .or_else(|| {
            ir.functions.iter().position(|fd| {
                fd.dialect == erek_ir::Dialect::StaticArkTS
                    && !fd.is_bodyless()
                    && ir
                        .class(fd.class_id)
                        .is_some_and(|c| c.role == erek_ir::ClassRole::Global)
                    && ir.sym.resolve(fd.name) == Some("main")
            })
        })
        .map(|idx| FuncId::new(idx as u32))
}

/// Discover the module's default entry-point display name, if present.
#[must_use]
pub fn discover_entry_name(ir: &Module) -> Option<String> {
    discover_entry_func(ir).map(|fid| format_ir_func_name(ir, fid))
}

pub(crate) fn has_multiple_static_globals(ir: &Module) -> bool {
    ir.classes
        .iter()
        .filter(|c| c.role == erek_ir::ClassRole::Global)
        .take(2)
        .count()
        > 1
}

pub(crate) fn format_ir_func_name(ir: &Module, f: FuncId) -> String {
    format_ir_func_name_cached(ir, f, has_multiple_static_globals(ir))
}

pub(crate) fn format_ir_func_name_cached(
    ir: &Module,
    f: FuncId,
    multi_static_globals: bool,
) -> String {
    let Some(fd) = ir.func(f) else {
        return "<unnamed>".to_string();
    };
    let raw = ir.sym.resolve(fd.name).unwrap_or("<unnamed>");
    if fd.dialect != erek_ir::Dialect::StaticArkTS {
        return raw.to_string();
    }
    let Some(cls) = ir.class(fd.class_id) else {
        return raw.to_string();
    };
    let Some(desc) = ir.sym.resolve(cls.descriptor) else {
        return raw.to_string();
    };
    let internal = desc
        .strip_prefix('L')
        .and_then(|s| s.strip_suffix(';'))
        .unwrap_or(desc);
    if cls.role == erek_ir::ClassRole::Global
        || internal == "ETSGLOBAL"
        || internal.ends_with("/ETSGLOBAL")
    {
        if multi_static_globals
            && let Some(pkg) = internal.strip_suffix("/ETSGLOBAL")
            && !pkg.is_empty()
        {
            return format!("{}::{raw}", pkg.replace('/', "."));
        }
        return raw.to_string();
    }
    if internal.is_empty() {
        raw.to_string()
    } else {
        format!("{}::{raw}", internal.replace('/', "."))
    }
}

fn func_name_sym(
    ir: &Module,
    f: FuncId,
    sym_funcs: Option<&[Option<String>]>,
    multi_static_globals: bool,
) -> String {
    if let Some(Some(restored)) = sym_funcs.and_then(|t| t.get(f.index())) {
        return restored.clone();
    }
    format_ir_func_name_cached(ir, f, multi_static_globals)
}

fn callgraph_section(
    ir: &Module,
    graph: &CallGraph,
    sym_funcs: Option<&[Option<String>]>,
) -> CallgraphReport {
    let multi_globals = has_multiple_static_globals(ir);
    let mut functions: Vec<FunctionCallgraph> = ir
        .functions
        .iter()
        .enumerate()
        .map(|(fi, _)| FunctionCallgraph {
            function_index: fi as u32,
            function: func_name_sym(ir, FuncId::new(fi as u32), sym_funcs, multi_globals),
            sites: Vec::new(),
        })
        .collect();
    for (iid, edge) in graph.sites() {
        let kind = match edge.kind {
            CallKind::Direct => "direct",
            CallKind::Dynamic => "dynamic",
            CallKind::Apply => "apply",
            CallKind::Super => "super",
            CallKind::SuperArrow => "super_arrow",
            CallKind::SuperSpread => "super_spread",
            CallKind::SuperForwardAllArgs => "super_forward_all_args",
            CallKind::New => "new",
            CallKind::NewSpread => "new_spread",
            CallKind::ClassInit => "class_init",
        };
        let edge_kind = match edge.edge_kind {
            CallEdgeKind::Direct => "direct",
            CallEdgeKind::ResolvedValueFlow => "resolved_value_flow",
            CallEdgeKind::UnknownCallees => "unknown_callees",
        };
        let targets = match &edge.targets {
            CallTargets::Resolved(ts) => ts
                .iter()
                .map(|t| CallTarget {
                    index: t.index() as u32,
                    name: func_name_sym(ir, *t, sym_funcs, multi_globals),
                    external: ir.func(*t).is_some_and(|f| f.is_external),
                })
                .collect(),
            CallTargets::UnknownCallees => Vec::new(),
        };
        let site = CallSiteReport {
            inst: iid.index() as u32,
            kind: kind.to_string(),
            edge_kind: edge_kind.to_string(),
            resolution_complete: edge.resolution_complete,
            targets,
        };
        if let Some(f) = functions.get_mut(edge.caller.index()) {
            f.sites.push(site);
        }
    }
    CallgraphReport { functions }
}

fn dominator_sections(ir: &Module, sym_funcs: Option<&[Option<String>]>) -> Vec<DominatorTree> {
    let multi_globals = has_multiple_static_globals(ir);
    ir.functions
        .par_iter()
        .enumerate()
        .map(|(fi, f)| {
            let func = FuncId::new(fi as u32);
            let dom = Dominators::normal(ir, func);
            let nodes = dom
                .rpo()
                .iter()
                .map(|b| DomNode {
                    block: b.index() as u32,
                    idom: dom.idom(*b).map(|i| i.index() as u32),
                    depth: dom.depth(*b).unwrap_or(0) as usize,
                })
                .collect();
            DominatorTree {
                function_index: fi as u32,
                function: func_name_sym(ir, func, sym_funcs, multi_globals),
                blocks: f.blocks.len(),
                reachable: dom.rpo().len(),
                nodes,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use erek_ir::{ClassData, ClassId, FuncRole, FunctionData, FunctionKind, Module};

    use super::discover_entry_name;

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

        let mut static_mod = Module::new();
        let g_desc = static_mod.sym.intern("Lcom/demo/ETSGLOBAL;");
        let mut g_cls = ClassData::new(g_desc, g_desc);
        g_cls.role = erek_ir::ClassRole::Global;
        static_mod.classes.push(g_cls);
        let c_desc = static_mod.sym.intern("Lcom/demo/Worker;");
        static_mod.classes.push(ClassData::new(c_desc, c_desc));

        let run_sym = static_mod.sym.intern("run");
        let mut worker_fn = FunctionData::with_dialect(
            ClassId::new(1),
            run_sym,
            FunctionKind::Function,
            erek_ir::Dialect::StaticArkTS,
        );
        worker_fn.blocks.push(erek_ir::BlockId::new(0));
        static_mod.functions.push(worker_fn);

        let main_sym = static_mod.sym.intern("main");
        let mut static_main = FunctionData::with_dialect(
            ClassId::new(0),
            main_sym,
            FunctionKind::Function,
            erek_ir::Dialect::StaticArkTS,
        );
        static_main.blocks.push(erek_ir::BlockId::new(0));
        static_mod.functions.push(static_main);

        assert_eq!(discover_entry_name(&static_mod).as_deref(), Some("main"));
        assert_eq!(
            super::format_ir_func_name(&static_mod, erek_ir::FuncId::new(0)),
            "com.demo.Worker::run"
        );
    }
}
