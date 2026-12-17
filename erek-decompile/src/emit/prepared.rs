//! Snapshot-reusable [`PreparedDecompile`] index and on-demand renderer (`#148`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use erek_ir::id::FuncId;
use erek_ir::module::{Dialect, Module};
use rayon::prelude::*;

use super::static_arkts::{
    StaticSplitPlan, build_static_split_plan, build_static_split_plan_with_fields,
    decompile_static_single_function, render_static_split_entry,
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
    DynamicSplitPlan, PlannedSplitFile, RecordPathMap, SplitDecompiledModule, SplitFile,
    SplitPathPolicy, build_dynamic_split_plan_with_consumed, render_dynamic_split_entry,
    try_decompile_module_split_with_prebuilt,
};

// ── 32-Bit-Safe (`u64` Saturating) Heap Footprint Helpers ────────────────────

#[inline]
pub(crate) fn arc_box_heap_bytes<T>() -> u64 {
    ((2 * std::mem::size_of::<usize>()) as u64).saturating_add(std::mem::size_of::<T>() as u64)
}

#[inline]
pub(crate) fn arc_slice_heap_bytes<T>(len: usize) -> u64 {
    let header = (2 * std::mem::size_of::<usize>()) as u64;
    let body = (len as u64).saturating_mul(std::mem::size_of::<T>() as u64);
    header.saturating_add(body)
}

#[inline]
pub(crate) fn string_heap_bytes(s: &String) -> u64 {
    s.capacity() as u64
}

#[inline]
pub(crate) fn vec_plain_heap_bytes<T>(v: &Vec<T>) -> u64 {
    (v.capacity() as u64).saturating_mul(std::mem::size_of::<T>() as u64)
}

pub(crate) fn vec_heap_bytes<T>(v: &Vec<T>, mut elem_extra: impl FnMut(&T) -> u64) -> u64 {
    let mut acc = vec_plain_heap_bytes(v);
    for item in v {
        acc = acc.saturating_add(elem_extra(item));
    }
    acc
}

pub(crate) fn btreeset_heap_bytes<T>(
    set: &BTreeSet<T>,
    mut elem_extra: impl FnMut(&T) -> u64,
) -> u64 {
    if set.is_empty() {
        return 0;
    }
    let slot_bytes =
        (std::mem::size_of::<T>() as u64).saturating_add(std::mem::size_of::<usize>() as u64);
    let mut acc = (set.len().max(11) as u64).saturating_mul(slot_bytes);
    for item in set {
        acc = acc.saturating_add(elem_extra(item));
    }
    acc
}

pub(crate) fn btreemap_heap_bytes<K, V>(
    map: &BTreeMap<K, V>,
    mut key_extra: impl FnMut(&K) -> u64,
    mut val_extra: impl FnMut(&V) -> u64,
) -> u64 {
    if map.is_empty() {
        return 0;
    }
    let entry_bytes = (std::mem::size_of::<K>() as u64)
        .saturating_add(std::mem::size_of::<V>() as u64)
        .saturating_add(std::mem::size_of::<usize>() as u64);
    let mut acc = (map.len().max(11) as u64).saturating_mul(entry_bytes);
    for (k, v) in map {
        acc = acc
            .saturating_add(key_extra(k))
            .saturating_add(val_extra(v));
    }
    acc
}

#[inline]
pub(crate) fn hashset_plain_heap_bytes<T>(set: &HashSet<T>) -> u64 {
    if set.capacity() == 0 {
        return 0;
    }
    let slot = (std::mem::size_of::<T>() as u64).saturating_add(1);
    (set.capacity() as u64).saturating_mul(slot)
}

pub(crate) fn hashmap_heap_bytes<K, V>(
    map: &HashMap<K, V>,
    mut key_extra: impl FnMut(&K) -> u64,
    mut val_extra: impl FnMut(&V) -> u64,
) -> u64 {
    let mut acc = if map.capacity() == 0 {
        0
    } else {
        let slot = (std::mem::size_of::<K>() as u64)
            .saturating_add(std::mem::size_of::<V>() as u64)
            .saturating_add(1);
        (map.capacity() as u64).saturating_mul(slot)
    };
    for (k, v) in map {
        acc = acc
            .saturating_add(key_extra(k))
            .saturating_add(val_extra(v));
    }
    acc
}

// ── Split Plan Cache & Fast-Path Options Fingerprint ─────────────────────────

#[derive(Clone)]
enum CachedSplitPlan {
    Dynamic(Box<DynamicSplitPlan>),
    Static(Box<StaticSplitPlan>),
}

impl CachedSplitPlan {
    fn plan_approx_heap_bytes(&self) -> u64 {
        match self {
            Self::Dynamic(plan) => plan.dynamic_split_plan_approx_heap_bytes(),
            Self::Static(plan) => plan.static_split_plan_approx_heap_bytes(),
        }
    }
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

#[inline]
fn active_split_ext(module: &Module, opts: &EmitOptions) -> &'static str {
    let default_ext = if module.dialect == Dialect::StaticArkTS {
        "ets"
    } else if opts.ts {
        "ts"
    } else {
        "js"
    };
    opts.extension
        .as_deref()
        .and_then(DecompileExtension::default_split_ext)
        .unwrap_or(default_ext)
}

#[inline]
fn overlay_split_tables_empty(ov: &erek_ir::SymbolOverlay) -> bool {
    ov.covered_classes().is_empty()
        && ov.exact_record_paths().is_empty()
        && ov.record_segment_fallbacks().is_empty()
}

#[inline]
pub(crate) fn same_split_policy(a: Option<SplitPathPolicy>, b: Option<SplitPathPolicy>) -> bool {
    if a.is_none() && b.is_none() {
        return true;
    }
    let pa = a.unwrap_or(SplitPathPolicy::STANDARD);
    let pb = b.unwrap_or(SplitPathPolicy::STANDARD);
    std::ptr::fn_addr_eq(pa.strip_descriptor, pb.strip_descriptor)
        && std::ptr::fn_addr_eq(pa.is_external_sdk, pb.is_external_sdk)
        && std::ptr::fn_addr_eq(pa.peel_logical_path, pb.peel_logical_path)
        && std::ptr::fn_addr_eq(pa.extra_record_keys, pb.extra_record_keys)
        && std::ptr::fn_addr_eq(
            pa.internal_bundle_lookup_keys,
            pb.internal_bundle_lookup_keys,
        )
}

#[derive(Clone)]
struct SplitPlanOptionsFingerprint {
    active_ext: String,
    call_entry: bool,
    forensic: bool,
    has_sugar_extension: bool,
    split_policy: Option<SplitPathPolicy>,
    path_map_arc: Option<Arc<RecordPathMap>>,
    overlay_arc: Option<Arc<erek_ir::SymbolOverlay>>,
    suppress_static_classes: Vec<bool>,
}

impl SplitPlanOptionsFingerprint {
    fn of(module: &Module, opts: &EmitOptions) -> Self {
        let active_ext = active_split_ext(module, opts).to_string();
        let path_map_arc = opts.record_path_map.clone();
        let overlay_arc = if path_map_arc.is_none() {
            opts.active_overlay_arc().cloned()
        } else {
            None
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
            split_policy: opts.split_policy,
            path_map_arc,
            overlay_arc,
            suppress_static_classes,
        }
    }

    fn matches(&self, module: &Module, opts: &EmitOptions) -> bool {
        if !same_split_policy(self.split_policy, opts.split_policy)
            || active_split_ext(module, opts) != self.active_ext
            || opts.call_entry != self.call_entry
            || opts.is_forensic() != self.forensic
            || opts.has_sugar_extension() != self.has_sugar_extension
        {
            return false;
        }

        if module.dialect == Dialect::StaticArkTS {
            if let Some(ext) = opts.extension.as_deref() {
                if self.suppress_static_classes.len() != module.classes.len() {
                    return false;
                }
                for (i, &expected) in self.suppress_static_classes.iter().enumerate() {
                    if ext.suppress_static_class(module, erek_ir::ClassId::new(i as u32))
                        != expected
                    {
                        return false;
                    }
                }
            } else if !self.suppress_static_classes.is_empty() {
                return false;
            }
        } else if !self.suppress_static_classes.is_empty() {
            return false;
        }

        match (&opts.record_path_map, &self.path_map_arc) {
            (None, None) => {}
            (Some(a), Some(b)) => {
                return Arc::ptr_eq(a, b) || a.as_ref() == b.as_ref();
            }
            _ => return false,
        }

        match (opts.active_overlay_arc(), self.overlay_arc.as_ref()) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                Arc::ptr_eq(a, b)
                    || (a.covered_classes() == b.covered_classes()
                        && a.exact_record_paths() == b.exact_record_paths()
                        && a.record_segment_fallbacks() == b.record_segment_fallbacks())
            }
            (Some(a), None) => overlay_split_tables_empty(a),
            (None, Some(b)) => overlay_split_tables_empty(b),
        }
    }

    fn fingerprint_approx_heap_bytes(&self) -> u64 {
        string_heap_bytes(&self.active_ext)
            .saturating_add(vec_plain_heap_bytes(&self.suppress_static_classes))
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
/// Display [`erek_ir::SymbolOverlay`] views can derive updated split plans in
/// `O(|classes|)` without duplicating [`DecompileIndex`] via
/// [`Self::replan_split`], while preserving identical [`Self::split_plan`] entry
/// counts, ordering, [`PlannedSplitFile::class_id`], and
/// [`PlannedSplitFile::kind`] handles across overlay swaps.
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
    index: Arc<DecompileIndex>,
    consumed: Arc<BTreeSet<FuncId>>,
    inst_weights: Arc<[u32]>,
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
        let index = Arc::new(DecompileIndex::build_unified(module));
        let inst_weights: Arc<[u32]> = Arc::from(precompute_func_inst_weights(module));
        let consumed = Arc::new(if module.dialect == Dialect::StaticArkTS {
            BTreeSet::new()
        } else {
            consumed_functions_cached(module, &index.const_method_refs)
        });
        let split_plan = if module.dialect == Dialect::StaticArkTS {
            CachedSplitPlan::Static(Box::new(build_static_split_plan(module, &index, options)))
        } else {
            CachedSplitPlan::Dynamic(Box::new(build_dynamic_split_plan_with_consumed(
                module,
                &index,
                Some(&consumed),
                options,
            )))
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

    /// Derive a new `PreparedDecompile` for `options` that shares this
    /// snapshot's underlying `Arc`-backed [`DecompileIndex`], consumed-function
    /// set, and instruction weights in `O(1)` while rebuilding only the
    /// lightweight `--split-modules` file plan (`#148`).
    ///
    /// If `module` does not match the snapshot fingerprint used to build `self`,
    /// falls back cleanly to [`Self::new`]`(module, options)`.
    ///
    /// ### Overlay Entry-Index Stability
    ///
    /// Across [`EmitOptions::symbol_overlay`] (and
    /// [`EmitOptions::record_path_map`]) changes on the same `module` (with all
    /// other split-planning flags held equal), [`Self::split_plan`]`().len()`,
    /// entry ordering, [`PlannedSplitFile::class_id`], and
    /// [`PlannedSplitFile::kind`] are strictly invariant — only
    /// [`PlannedSplitFile::rel_path`] changes — guaranteeing that `entry_index`
    /// handles into [`Self::decompile_split_entry`] remain stable across display
    /// overlay swaps.
    #[must_use]
    pub fn replan_split(&self, module: &Module, options: &EmitOptions) -> Self {
        if ModuleFingerprint::of(module) != self.module_fp {
            return Self::new(module, options);
        }
        let index = Arc::clone(&self.index);
        let consumed = Arc::clone(&self.consumed);
        let inst_weights = Arc::clone(&self.inst_weights);
        let split_plan = if module.dialect == Dialect::StaticArkTS {
            let prev_fields = match &self.split_plan {
                CachedSplitPlan::Static(prev) => Some(prev.direct_fields()),
                CachedSplitPlan::Dynamic(_) => None,
            };
            CachedSplitPlan::Static(Box::new(build_static_split_plan_with_fields(
                module,
                &index,
                prev_fields,
                options,
            )))
        } else {
            CachedSplitPlan::Dynamic(Box::new(build_dynamic_split_plan_with_consumed(
                module,
                &index,
                Some(&consumed),
                options,
            )))
        };
        let plan_fingerprint = SplitPlanOptionsFingerprint::of(module, options);
        Self {
            module_fp: self.module_fp,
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

    #[inline]
    fn is_same_split_plan(&self, module: &Module, options: &EmitOptions) -> bool {
        self.plan_fingerprint.matches(module, options)
    }

    /// Borrow the planned `--split-modules` output file table computed from the
    /// [`EmitOptions`] passed to [`Self::new`] or [`Self::replan_split`].
    ///
    /// Across [`EmitOptions::symbol_overlay`] (and
    /// [`EmitOptions::record_path_map`]) changes on the same [`Module`] (with
    /// other split-planning options unchanged), `split_plan().len()`, entry
    /// ordering, [`PlannedSplitFile::class_id`], and [`PlannedSplitFile::kind`]
    /// are invariant — only [`PlannedSplitFile::rel_path`] changes — so
    /// `entry_index` handles passed to [`Self::decompile_split_entry`] stay
    /// stable across display overlay swaps.
    #[inline]
    #[must_use]
    pub fn split_plan(&self) -> &[PlannedSplitFile] {
        match &self.split_plan {
            CachedSplitPlan::Dynamic(plan) => &plan.planned_public,
            CachedSplitPlan::Static(plan) => &plan.planned,
        }
    }

    /// Estimate the total heap memory footprint (in bytes) of this
    /// `PreparedDecompile` (shared module-wide [`DecompileIndex`], consumed
    /// function table, instruction weights, and cached split plan) using
    /// 32-bit-safe `u64` saturating arithmetic (`#148`).
    ///
    /// When accounting for derived overlay views created via
    /// [`Self::replan_split`] that share the same `Arc`-backed index, use
    /// [`Self::split_plan_approx_heap_bytes`] to measure each derived view's
    /// incremental split-plan footprint without double-counting the shared
    /// index.
    #[must_use]
    pub fn approx_heap_bytes(&self) -> u64 {
        let shared_index_bytes = arc_box_heap_bytes::<DecompileIndex>()
            .saturating_add(self.index.index_approx_heap_bytes())
            .saturating_add(arc_box_heap_bytes::<BTreeSet<FuncId>>())
            .saturating_add(btreeset_heap_bytes(&self.consumed, |_| 0))
            .saturating_add(arc_slice_heap_bytes::<u32>(self.inst_weights.len()));
        shared_index_bytes.saturating_add(self.split_plan_approx_heap_bytes())
    }

    /// Estimate the incremental heap memory footprint (in bytes) of this
    /// snapshot's cached `--split-modules` plan (excluding the `Arc`-shared
    /// module-wide [`DecompileIndex`], consumed-function set, and instruction
    /// weights) using 32-bit-safe `u64` saturating arithmetic (`#148`).
    #[must_use]
    pub fn split_plan_approx_heap_bytes(&self) -> u64 {
        self.split_plan
            .plan_approx_heap_bytes()
            .saturating_add(self.plan_fingerprint.fingerprint_approx_heap_bytes())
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
        let same_plan = active.is_same_split_plan(module, options);
        match &active.split_plan {
            CachedSplitPlan::Static(cached) => {
                let owned_plan;
                let plan = if same_plan {
                    cached.as_ref()
                } else {
                    owned_plan = build_static_split_plan_with_fields(
                        module,
                        &active.index,
                        Some(cached.direct_fields()),
                        options,
                    );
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
                    owned_plan = build_dynamic_split_plan_with_consumed(
                        module,
                        &active.index,
                        Some(&active.consumed),
                        options,
                    );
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
        let same_plan = active.is_same_split_plan(module, options);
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
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use erek_ir::SymbolOverlay;
    use erek_ir::id::ClassId;
    use erek_ir::module::{ClassData, ClassRole, Module};
    use erek_ir::symbol::SymbolOverlayParts;

    use super::{EmitOptions, PreparedDecompile};
    use crate::split::RecordPathMap;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn prepared_decompile_is_send_and_sync() {
        assert_send_sync::<PreparedDecompile>();
    }

    #[test]
    fn replan_split_shares_arc_index_and_fast_paths_same_plan() {
        let mut m = Module::new();
        for desc in ["Lapp/x0/r0;", "Lapp/x0/r1;"] {
            let sym = m.sym.intern(desc);
            let mut cls = ClassData::new(sym, sym);
            cls.role = ClassRole::ModuleRecord;
            m.classes.push(cls);
        }
        // Attach a minimal method on each record class so split planning emits both.
        for ci in 0..2u32 {
            let cid = ClassId::new(ci);
            let f_sym = m.sym.intern("func_main_0");
            let fid = erek_ir::id::FuncId::new(m.functions.len() as u32);
            let mut fd = erek_ir::function::FunctionData::new(
                cid,
                f_sym,
                erek_ir::module::FunctionKind::Function,
            );
            fd.role = erek_ir::module::FuncRole::ModuleInit;
            let bid = erek_ir::id::BlockId::new(m.blocks.len() as u32);
            let mut blk = erek_ir::function::Block::default();
            let iid = erek_ir::id::InstId::new(m.insts.len() as u32);
            m.insts.push(erek_ir::function::Inst {
                op: erek_ir::op::Op::Return { value: None },
                result: None,
                block: bid,
                loc: None,
            });
            blk.insts.push(iid);
            m.blocks.push(blk);
            fd.blocks.push(bid);
            m.functions.push(fd);
            m.classes[cid.index()].methods.push(fid);
        }

        let base_opts = EmitOptions::default();
        let base = PreparedDecompile::new(&m, &base_opts);
        assert!(base.is_same_split_plan(&m, &base_opts));
        assert!(base.split_plan_approx_heap_bytes() > 0);
        assert!(base.split_plan_approx_heap_bytes() < base.approx_heap_bytes());

        let make_overlay = || {
            Arc::new(SymbolOverlay::from_parts(SymbolOverlayParts {
                covered_classes: vec![true, true],
                exact_record_paths: BTreeMap::from([(
                    "app/x0/r0".to_owned(),
                    "app/pages/Home.js".to_owned(),
                )]),
                record_segment_fallbacks: BTreeMap::from([
                    ("x0".to_owned(), "services".to_owned()),
                    ("r1".to_owned(), "Client".to_owned()),
                ]),
                ..SymbolOverlayParts::default()
            }))
        };

        let ov_a = make_overlay();
        let opts_ov_a = EmitOptions {
            symbol_overlay: Some(Arc::clone(&ov_a)),
            ..EmitOptions::default()
        };
        assert!(!base.is_same_split_plan(&m, &opts_ov_a));

        let replanned = base.replan_split(&m, &opts_ov_a);

        // `O(1)` Arc pointer sharing of `DecompileIndex`, `consumed`, and `inst_weights`:
        assert!(Arc::ptr_eq(&base.index, &replanned.index));
        assert!(Arc::ptr_eq(&base.consumed, &replanned.consumed));
        assert!(Arc::ptr_eq(&base.inst_weights, &replanned.inst_weights));

        // Shared-index footprint component is identical across `base` and `replanned`:
        assert!(replanned.split_plan_approx_heap_bytes() < replanned.approx_heap_bytes());
        assert_eq!(
            base.approx_heap_bytes() - base.split_plan_approx_heap_bytes(),
            replanned.approx_heap_bytes() - replanned.split_plan_approx_heap_bytes(),
        );

        // Fast-path `Arc::ptr_eq` hit on same `Arc<SymbolOverlay>`:
        assert!(replanned.is_same_split_plan(&m, &opts_ov_a));
        assert!(!replanned.is_same_split_plan(&m, &base_opts));

        // Value-equal distinct `Arc<SymbolOverlay>` also hits cached split plan:
        let ov_b = make_overlay();
        assert!(!Arc::ptr_eq(&ov_a, &ov_b));
        let opts_ov_b = EmitOptions {
            symbol_overlay: Some(ov_b),
            ..EmitOptions::default()
        };
        assert!(replanned.is_same_split_plan(&m, &opts_ov_b));

        // Same fast-path + distinct-Arc parity for `record_path_map`:
        let pm_a = Arc::new(RecordPathMap::from_symbol_overlay(&ov_a));
        let pm_b = Arc::new(RecordPathMap::from_symbol_overlay(&ov_a));
        assert!(!Arc::ptr_eq(&pm_a, &pm_b));
        let opts_pm_a = EmitOptions {
            record_path_map: Some(pm_a),
            ..EmitOptions::default()
        };
        let opts_pm_b = EmitOptions {
            record_path_map: Some(pm_b),
            ..EmitOptions::default()
        };
        let replanned_pm = base.replan_split(&m, &opts_pm_a);
        assert!(Arc::ptr_eq(&base.index, &replanned_pm.index));
        assert!(replanned_pm.is_same_split_plan(&m, &opts_pm_a));
        assert!(replanned_pm.is_same_split_plan(&m, &opts_pm_b));
    }

    fn strip_a(raw: &str) -> &str {
        raw.strip_prefix('L')
            .and_then(|s| s.strip_suffix(';'))
            .unwrap_or(raw)
    }

    fn strip_b(raw: &str) -> &str {
        raw.trim_matches('@')
    }

    fn is_sdk_a(raw: &str) -> bool {
        raw.starts_with("@sdk_a/")
    }

    fn is_sdk_b(raw: &str) -> bool {
        raw.starts_with("@sdk_b/")
    }

    fn peel_a(raw: &str) -> &str {
        raw.strip_prefix("bundle_a/").unwrap_or(raw)
    }

    fn peel_b(raw: &str) -> &str {
        raw.strip_prefix("bundle_b/").unwrap_or(raw)
    }

    fn extra_keys_a(rec: &str, out: &mut Vec<String>) {
        out.push(format!("a:{rec}"));
    }

    fn extra_keys_b(rec: &str, out: &mut Vec<String>) {
        out.push(format!("b:{rec}"));
    }

    fn lookup_a(spec: &str) -> Option<Vec<String>> {
        spec.strip_prefix("@a/").map(|rest| vec![rest.to_owned()])
    }

    fn lookup_b(spec: &str) -> Option<Vec<String>> {
        spec.strip_prefix("@b/").map(|rest| vec![rest.to_owned()])
    }

    #[test]
    fn custom_split_policy_hits_cached_split_plan_and_detects_policy_changes() {
        use super::same_split_policy;
        use crate::split::{SplitPathPolicy, decompile_module_split};

        const POLICY_A: SplitPathPolicy = SplitPathPolicy {
            strip_descriptor: strip_a,
            is_external_sdk: is_sdk_a,
            peel_logical_path: peel_a,
            extra_record_keys: extra_keys_a,
            internal_bundle_lookup_keys: lookup_a,
        };
        const POLICY_B: SplitPathPolicy = SplitPathPolicy {
            peel_logical_path: peel_b,
            ..POLICY_A
        };

        // Direct `same_split_policy` coverage across `None`, `STANDARD`, and all 5 hooks:
        assert!(same_split_policy(None, None));
        assert!(same_split_policy(None, Some(SplitPathPolicy::STANDARD)));
        assert!(same_split_policy(Some(SplitPathPolicy::STANDARD), None));
        assert!(same_split_policy(Some(POLICY_A), Some(POLICY_A)));
        assert!(!same_split_policy(Some(POLICY_A), None));
        assert!(!same_split_policy(None, Some(POLICY_A)));
        assert!(!same_split_policy(
            Some(POLICY_A),
            Some(SplitPathPolicy {
                strip_descriptor: strip_b,
                ..POLICY_A
            })
        ));
        assert!(!same_split_policy(
            Some(POLICY_A),
            Some(SplitPathPolicy {
                is_external_sdk: is_sdk_b,
                ..POLICY_A
            })
        ));
        assert!(!same_split_policy(Some(POLICY_A), Some(POLICY_B)));
        assert!(!same_split_policy(
            Some(POLICY_A),
            Some(SplitPathPolicy {
                extra_record_keys: extra_keys_b,
                ..POLICY_A
            })
        ));
        assert!(!same_split_policy(
            Some(POLICY_A),
            Some(SplitPathPolicy {
                internal_bundle_lookup_keys: lookup_b,
                ..POLICY_A
            })
        ));

        let mut m = Module::new();
        for desc in [
            "Lbundle_a/pages/Index;",
            "Lbundle_b/pages/Other;",
            "L@sdk_a/Stub;",
        ] {
            let sym = m.sym.intern(desc);
            let mut cls = ClassData::new(sym, sym);
            cls.role = ClassRole::ModuleRecord;
            let cid = ClassId::new(m.classes.len() as u32);
            m.classes.push(cls);

            let f_sym = m.sym.intern("func_main_0");
            let fid = erek_ir::id::FuncId::new(m.functions.len() as u32);
            let mut fd = erek_ir::function::FunctionData::new(
                cid,
                f_sym,
                erek_ir::module::FunctionKind::Function,
            );
            fd.role = erek_ir::module::FuncRole::ModuleInit;
            let bid = erek_ir::id::BlockId::new(m.blocks.len() as u32);
            let mut blk = erek_ir::function::Block::default();
            let iid = erek_ir::id::InstId::new(m.insts.len() as u32);
            m.insts.push(erek_ir::function::Inst {
                op: erek_ir::op::Op::Return { value: None },
                result: None,
                block: bid,
                loc: None,
            });
            blk.insts.push(iid);
            m.blocks.push(blk);
            fd.blocks.push(bid);
            m.functions.push(fd);
            m.classes[cid.index()].methods.push(fid);
        }

        let opts_a = EmitOptions {
            split_policy: Some(POLICY_A),
            ..EmitOptions::default()
        };
        let opts_b = EmitOptions {
            split_policy: Some(POLICY_B),
            ..EmitOptions::default()
        };

        let prep_a = PreparedDecompile::new(&m, &opts_a);
        // Same custom `SplitPathPolicy` hits cached split plan in `O(1)`:
        assert!(prep_a.is_same_split_plan(&m, &opts_a));
        // Different `SplitPathPolicy` (or `None`) misses cache and rebuilds on demand:
        assert!(!prep_a.is_same_split_plan(&m, &opts_b));
        assert!(!prep_a.is_same_split_plan(&m, &EmitOptions::default()));

        // Under `POLICY_A`, `@sdk_a/Stub` is filtered out and `bundle_a/` is peeled:
        assert_eq!(
            prep_a
                .split_plan()
                .iter()
                .map(|p| p.rel_path.as_str())
                .collect::<Vec<_>>(),
            vec!["pages/Index.js", "bundle_b/pages/Other.js"]
        );
        let expected_a = decompile_module_split(&m, &opts_a);
        for (idx, expected) in expected_a.files.iter().enumerate() {
            let entry = prep_a
                .decompile_split_entry(&m, idx, &opts_a)
                .unwrap()
                .unwrap();
            assert_eq!(&entry, expected);
        }

        // Passing `opts_b` into `prep_a` rebuilds cleanly on mismatch, and
        // `replan_split` with `POLICY_A` + `SymbolOverlay` shares the `Arc` index
        // while keeping `is_same_split_plan` true for the custom policy + overlay!
        let expected_b = decompile_module_split(&m, &opts_b);
        for (idx, expected) in expected_b.files.iter().enumerate() {
            let entry = prep_a
                .decompile_split_entry(&m, idx, &opts_b)
                .unwrap()
                .unwrap();
            assert_eq!(&entry, expected);
        }

        let ov = Arc::new(SymbolOverlay::from_parts(SymbolOverlayParts {
            covered_classes: vec![true, true, false],
            record_segment_fallbacks: BTreeMap::from([("Index".to_owned(), "Home".to_owned())]),
            ..SymbolOverlayParts::default()
        }));
        let opts_a_ov = EmitOptions {
            split_policy: Some(POLICY_A),
            symbol_overlay: Some(ov),
            ..EmitOptions::default()
        };
        let replanned_a_ov = prep_a.replan_split(&m, &opts_a_ov);
        assert!(Arc::ptr_eq(&prep_a.index, &replanned_a_ov.index));
        assert!(replanned_a_ov.is_same_split_plan(&m, &opts_a_ov));
        assert_eq!(replanned_a_ov.split_plan()[0].rel_path, "pages/Home.js");
        let expected_a_ov = decompile_module_split(&m, &opts_a_ov);
        assert_eq!(
            replanned_a_ov
                .decompile_split_entry(&m, 0, &opts_a_ov)
                .unwrap()
                .unwrap(),
            expected_a_ov.files[0]
        );
    }
}
