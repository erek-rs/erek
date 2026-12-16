//! Snapshot-reusable [`PreparedDecompile`] index and on-demand renderer (`#148`).

use std::collections::{BTreeMap, BTreeSet};

use erek_ir::id::FuncId;
use erek_ir::module::{Dialect, Module};
use rayon::prelude::*;

use super::static_arkts::{
    StaticSplitPlan, build_static_split_plan, decompile_static_single_function,
    render_static_split_entry,
};
use super::{
    BatchLimits, DecompileExtension, DecompiledModule, EmitOptions, Emitter, PreparedFunc,
    consumed_functions_cached, precompute_func_inst_weights, prepare_func_ex,
    try_decompile_module_with_prebuilt, try_extend_batch_funcs_cached,
};
use crate::anchor::AnchorOverflowError;
use crate::consts::sym_str;
use crate::folds;
use crate::names::DecompileIndex;
use crate::split::{
    DynamicSplitPlan, PlannedSplitFile, SplitDecompiledModule, SplitFile, build_dynamic_split_plan,
    render_dynamic_split_entry, try_decompile_module_split_with_prebuilt,
};

#[derive(Clone)]
enum CachedSplitPlan {
    Dynamic(Box<DynamicSplitPlan>),
    Static(Box<StaticSplitPlan>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ModuleFingerprint {
    dialect: Dialect,
    classes_len: usize,
    module_records_len: usize,
    functions_len: usize,
    blocks_len: usize,
    insts_len: usize,
    values_len: usize,
    consts_len: usize,
    sym_len: usize,
}

impl ModuleFingerprint {
    #[inline]
    fn of(module: &Module) -> Self {
        Self {
            dialect: module.dialect,
            classes_len: module.classes.len(),
            module_records_len: module.module_records.len(),
            functions_len: module.functions.len(),
            blocks_len: module.blocks.len(),
            insts_len: module.insts.len(),
            values_len: module.values.len(),
            consts_len: module.consts.len(),
            sym_len: module.sym.len(),
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
struct SplitPlanOptionsFingerprint {
    active_ext: String,
    call_entry: bool,
    forensic: bool,
    has_sugar_extension: bool,
    explicit_path_map: Option<crate::split::RecordPathMap>,
    overlay_covered_classes: Vec<bool>,
    overlay_exact_paths: Vec<(String, String)>,
    overlay_seg_fallbacks: Vec<(String, String)>,
    has_custom_policy: bool,
    suppress_static_classes: Vec<bool>,
}

impl SplitPlanOptionsFingerprint {
    fn of(module: &Module, opts: &EmitOptions) -> Self {
        let default_ext = if module.dialect == Dialect::StaticArkTS {
            "ets"
        } else if opts.ts {
            "ts"
        } else {
            "js"
        };
        let active_ext = opts
            .extension
            .as_deref()
            .and_then(DecompileExtension::default_split_ext)
            .unwrap_or(default_ext)
            .to_string();
        let explicit_path_map = opts.record_path_map.as_deref().cloned();
        let (overlay_covered_classes, overlay_exact_paths, overlay_seg_fallbacks) =
            if explicit_path_map.is_none()
                && let Some(ov) = opts.active_overlay()
            {
                (
                    ov.covered_classes().to_vec(),
                    ov.exact_record_paths()
                        .iter()
                        .map(|(k, v)| (k.to_string(), v.to_string()))
                        .collect(),
                    ov.record_segment_fallbacks()
                        .iter()
                        .map(|(k, v)| (k.to_string(), v.to_string()))
                        .collect(),
                )
            } else {
                (Vec::new(), Vec::new(), Vec::new())
            };
        let suppress_static_classes = if module.dialect == Dialect::StaticArkTS
            && let Some(ext) = opts.extension.as_deref()
        {
            (0..module.classes.len())
                .map(|i| ext.suppress_static_class(module, erek_ir::ClassId::new(i as u32)))
                .collect()
        } else {
            Vec::new()
        };
        Self {
            active_ext,
            call_entry: opts.call_entry,
            forensic: opts.is_forensic(),
            has_sugar_extension: opts.has_sugar_extension(),
            explicit_path_map,
            overlay_covered_classes,
            overlay_exact_paths,
            overlay_seg_fallbacks,
            has_custom_policy: opts.split_policy.is_some(),
            suppress_static_classes,
        }
    }
}

/// Snapshot-reusable, `Send + Sync` decompilation index and split planner for an
/// immutable [`Module`] (`#148`).
///
/// Built once via [`PreparedDecompile::new`], `PreparedDecompile` caches the
/// module-wide [`DecompileIndex`] (constant `MethodRef` table, lexical seed
/// chains, per-record ES module slot environments, static closure-class plans,
/// and orphan scope tables), per-function instruction weights, and the
/// lightweight [`PlannedSplitFile`] layout without keeping [`PreparedFunc`]
/// statement/expression ASTs resident in memory.
///
/// Concurrent callers (IDE navigation, multi-view UI panes, Tauri/MCP servers,
/// or Python bindings) can share `&PreparedDecompile` across threads to render
/// individual functions ([`Self::decompile_function`]), individual split records
/// ([`Self::decompile_split_entry`]), or the full module
/// ([`Self::try_decompile_module`] / [`Self::try_decompile_split`]) on demand
/// using fresh per-call [`Emitter`] state. If a caller passes a distinct or
/// mutated [`Module`] whose arena counts or dialect differ from the snapshot
/// passed to [`Self::new`], query methods transparently build a temporary
/// `PreparedDecompile` for `module` rather than indexing stale IDs.
pub struct PreparedDecompile {
    module_fp: ModuleFingerprint,
    index: DecompileIndex,
    consumed: BTreeSet<FuncId>,
    inst_weights: Vec<u32>,
    split_plan: CachedSplitPlan,
    plan_fingerprint: SplitPlanOptionsFingerprint,
}

impl std::fmt::Debug for PreparedDecompile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedDecompile")
            .field("module_fp", &self.module_fp)
            .field("consumed_functions", &self.consumed.len())
            .field("tracked_functions", &self.inst_weights.len())
            .field("split_plan_len", &self.split_plan().len())
            .finish_non_exhaustive()
    }
}

impl PreparedDecompile {
    /// Precompute the reusable module-wide decompilation index and lightweight
    /// `--split-modules` file plan for `module` under `options` without keeping
    /// per-function [`PreparedFunc`] ASTs resident.
    #[must_use]
    pub fn new(module: &Module, options: &EmitOptions) -> Self {
        let module_fp = ModuleFingerprint::of(module);
        let index = DecompileIndex::build_unified(module);
        let inst_weights = precompute_func_inst_weights(module);
        let consumed = if module.dialect == Dialect::StaticArkTS {
            BTreeSet::new()
        } else {
            consumed_functions_cached(module, &index.const_method_refs)
        };
        let split_plan = if module.dialect == Dialect::StaticArkTS {
            CachedSplitPlan::Static(Box::new(build_static_split_plan(module, &index, options)))
        } else {
            CachedSplitPlan::Dynamic(Box::new(build_dynamic_split_plan(module, &index, options)))
        };
        let plan_fingerprint = SplitPlanOptionsFingerprint::of(module, options);
        Self {
            module_fp,
            index,
            consumed,
            inst_weights,
            split_plan,
            plan_fingerprint,
        }
    }

    #[inline]
    fn active_for<'a>(
        &'a self,
        module: &Module,
        options: &EmitOptions,
        fallback: &'a mut Option<Self>,
    ) -> &'a Self {
        if ModuleFingerprint::of(module) == self.module_fp {
            self
        } else {
            fallback.insert(Self::new(module, options))
        }
    }

    /// Borrow the planned `--split-modules` output file table computed from the
    /// [`EmitOptions`] passed to [`Self::new`].
    #[inline]
    #[must_use]
    pub fn split_plan(&self) -> &[PlannedSplitFile] {
        match &self.split_plan {
            CachedSplitPlan::Dynamic(plan) => &plan.planned_public,
            CachedSplitPlan::Static(plan) => &plan.planned,
        }
    }

    /// Render a single `func` (and any inline closures or class constructors /
    /// methods it transitively owns) on demand using fresh [`Emitter`] state,
    /// capturing [`crate::SourceAnchor`]s when [`EmitOptions::capture_anchors`]
    /// is `true`.
    pub fn decompile_function(
        &self,
        module: &Module,
        func: FuncId,
        options: &EmitOptions,
    ) -> Result<DecompiledModule, AnchorOverflowError> {
        let mut fallback = None;
        let active = self.active_for(module, options, &mut fallback);
        if module.dialect == Dialect::StaticArkTS {
            return decompile_static_single_function(module, &active.index, func, options);
        }
        if module.func(func).is_none() {
            return Ok(DecompiledModule {
                text: String::new(),
                stats: super::DecompileStats::default(),
                anchors: Vec::new(),
            });
        }

        let mut visited = BTreeSet::new();
        let mut weight = 0usize;
        let _ = try_extend_batch_funcs_cached(
            module,
            &active.index.const_method_refs,
            &active.inst_weights,
            &[func],
            &mut visited,
            &mut weight,
            None,
        );
        let batch_vec: Vec<FuncId> = visited.into_iter().collect();
        let mut prepared_map: BTreeMap<FuncId, PreparedFunc> = if batch_vec.len() <= 1 {
            batch_vec
                .into_iter()
                .map(|fid| {
                    let top_level = fid == func;
                    (
                        fid,
                        prepare_func_ex(
                            module,
                            Some(&active.index),
                            fid,
                            top_level,
                            options,
                            Some(false),
                        ),
                    )
                })
                .collect()
        } else {
            batch_vec
                .into_par_iter()
                .map(|fid| {
                    let top_level = fid == func;
                    (
                        fid,
                        prepare_func_ex(
                            module,
                            Some(&active.index),
                            fid,
                            top_level,
                            options,
                            Some(false),
                        ),
                    )
                })
                .collect()
        };

        folds::desugar_hbc_v1_coroutines(module, &mut prepared_map);
        folds::desugar_lexical_this_and_new_target(
            module,
            &active.index.const_method_refs,
            &mut prepared_map,
        );

        let mut em = Emitter::new_internal(module, Some(&active.index), options, module.dialect);
        em.split_mode_override = Some(false);
        if options.ts || options.has_sugar_extension() {
            em.ts_enums = crate::ts_enum::desugar_ts_enums_in_batch(
                module,
                &active.index.const_method_refs,
                &mut prepared_map,
            );
        }
        em.prepared = prepared_map;

        let mut text = String::new();
        em.run_extension_precompute(func);
        let is_module_init = module.func(func).is_some_and(|fd| {
            fd.role.is_module_init() || sym_str(module, fd.name) == "func_main_0"
        });
        if !(!options.call_entry
            && is_module_init
            && options.has_sugar_extension()
            && em.try_emit_extension_module_init(func, &mut text))
        {
            let _ = em.emit_top_level_function(func, &mut text);
        }
        em.sugar_components.clear();
        em.prepared.clear();

        let anchors = crate::anchor::finalize_anchors(
            text.len(),
            options.capture_anchors,
            em.anchor_overflow,
            em.anchors,
        )?;
        Ok(DecompiledModule {
            text,
            stats: em.stats,
            anchors,
        })
    }

    /// Render a single [`SplitFile`] (`entry_index` into [`Self::split_plan`])
    /// on demand using fresh [`Emitter`] state, returning `Ok(None)` when
    /// `entry_index >= self.split_plan().len()`.
    pub fn decompile_split_entry(
        &self,
        module: &Module,
        entry_index: usize,
        options: &EmitOptions,
    ) -> Result<Option<SplitFile>, AnchorOverflowError> {
        let mut fallback = None;
        let active = self.active_for(module, options, &mut fallback);
        let same_plan = options.split_policy.is_none()
            && !active.plan_fingerprint.has_custom_policy
            && SplitPlanOptionsFingerprint::of(module, options) == active.plan_fingerprint;
        match &active.split_plan {
            CachedSplitPlan::Static(cached) => {
                let owned_plan;
                let plan = if same_plan {
                    cached.as_ref()
                } else {
                    owned_plan = build_static_split_plan(module, &active.index, options);
                    &owned_plan
                };
                render_static_split_entry(
                    module,
                    &active.index,
                    plan,
                    entry_index,
                    options,
                    BatchLimits::default(),
                )
            }
            CachedSplitPlan::Dynamic(cached) => {
                let owned_plan;
                let plan = if same_plan {
                    cached.as_ref()
                } else {
                    owned_plan = build_dynamic_split_plan(module, &active.index, options);
                    &owned_plan
                };
                render_dynamic_split_entry(
                    module,
                    &active.index,
                    &active.inst_weights,
                    plan,
                    entry_index,
                    options,
                    BatchLimits::default(),
                )
            }
        }
    }

    /// Fallibly decompile `module` as a single file, reusing this snapshot's
    /// precomputed [`DecompileIndex`] and instruction weights.
    pub fn try_decompile_module(
        &self,
        module: &Module,
        options: &EmitOptions,
    ) -> Result<DecompiledModule, AnchorOverflowError> {
        let mut fallback = None;
        let active = self.active_for(module, options, &mut fallback);
        try_decompile_module_with_prebuilt(
            module,
            options,
            Some((&active.index, &active.consumed, &active.inst_weights)),
            BatchLimits::default(),
        )
    }

    /// Fallibly decompile `module` into its `--split-modules` directory tree,
    /// reusing this snapshot's precomputed [`DecompileIndex`] and split plan.
    pub fn try_decompile_split(
        &self,
        module: &Module,
        options: &EmitOptions,
    ) -> Result<SplitDecompiledModule, AnchorOverflowError> {
        let mut fallback = None;
        let active = self.active_for(module, options, &mut fallback);
        let same_plan = options.split_policy.is_none()
            && !active.plan_fingerprint.has_custom_policy
            && SplitPlanOptionsFingerprint::of(module, options) == active.plan_fingerprint;
        let (dyn_plan, st_plan) = match (&active.split_plan, same_plan) {
            (CachedSplitPlan::Dynamic(p), true) => (Some(p.as_ref()), None),
            (CachedSplitPlan::Static(p), true) => (None, Some(p.as_ref())),
            _ => (None, None),
        };
        try_decompile_module_split_with_prebuilt(
            module,
            options,
            Some(&active.index),
            Some(&active.inst_weights),
            dyn_plan,
            st_plan,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::PreparedDecompile;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn prepared_decompile_is_send_and_sync() {
        assert_send_sync::<PreparedDecompile>();
    }
}
