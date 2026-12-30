//! Typed ArkTS 1.2 (`Dialect::StaticArkTS`) surface printer and `--split-modules`
//! package splitter (`#68`).
//!
//! Completely isolated from `Dialect::DynamicEcma` emission so dynamic JS/TS
//! output is 100% untouched. Every traversal uses explicit heap workstacks and
//! deterministic index / `BTreeMap` / `BTreeSet` ordering (`N20`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::Write;
use std::sync::Arc;

use erek_ir::function::FunctionData;
use erek_ir::id::{ClassId, FieldId, FuncId};
use erek_ir::module::{
    AnnValue, Annotation, ClassData, Dialect, FieldData, FunctionKind, Modifiers, Module,
};
use erek_ir::op::Op;
use erek_ir::ty::{StaticTy, Ty};
use rayon::prelude::*;

use crate::anchor::{AnchorOverflowError, AnchorPrecision, AnchorTarget, FuncAnchorCursor};
use crate::consts::{lit_of_static, render_pool_string, sym_str};
use crate::emit::{
    BatchLimits, CountingWriter, DecompileExtension, DecompileStats, DecompiledModule, EmitOptions,
    EmittedParamsRet, Emitter, PreparedFunc, accumulate_decompile_stats, escaped_temps,
    func_inst_weight, prepare_func_ex_with_static_names,
};
use crate::expr::{ArrayElem, Expr, Lit};
use crate::folds::expr_children;
use crate::legalize::{Legalizer, is_legal_ident, sanitize};
use crate::names::DecompileIndex;
use crate::recover::{RecoveredFunc, Stmt};
use crate::split::{PlannedSplitFile, RecordPathMap, SplitFile, SplitFileKind, SplitPathPolicy};
use crate::static_folds::{
    StaticGlobalGrouping, StaticImportOverrides, StaticMethodRole, StaticNameTable,
    collect_class_and_element_classes, collect_paired_async_bridges, collect_ty_referenced_classes,
    format_static_async_return_ty, format_static_class_ty, format_static_heritage_class_ty,
    format_static_ty, is_internal_async_annotation_desc, is_internal_compiler_annotation_desc,
    is_static_async_func_with_reg, is_static_global_class, is_static_partial_class,
    is_stdlib_or_runtime_stripped_desc, sanitize_overlay_regular_static_callable,
    sanitize_static_field_name, sort_static_overload_fids, static_field_raw_name,
    wrap_nested_generic_ty,
};
use crate::structure::{Leaf, SNode};

pub(crate) fn build_single_static_name_table(
    module: &Module,
    index: &DecompileIndex,
    prebuilt_direct_fields: Option<&HashSet<(ClassId, FieldId)>>,
    opts: &EmitOptions,
) -> Arc<StaticNameTable> {
    build_single_static_name_table_with_classes(module, index, prebuilt_direct_fields, opts).1
}

pub(crate) fn build_single_static_name_table_with_classes(
    module: &Module,
    index: &DecompileIndex,
    prebuilt_direct_fields: Option<&HashSet<(ClassId, FieldId)>>,
    opts: &EmitOptions,
) -> (Vec<ClassId>, Arc<StaticNameTable>) {
    let unit_classes = collect_emittable_static_classes(module, opts, index);
    let owned_fields;
    let direct_fields = match prebuilt_direct_fields {
        Some(df) => df,
        None => {
            owned_fields = collect_directly_accessed_fields(module, index);
            &owned_fields
        }
    };
    let table = Arc::new(StaticNameTable::build(
        module,
        Some(&index.static_lambdas),
        opts.active_overlay(),
        Some(direct_fields),
        opts.is_forensic(),
        StaticGlobalGrouping::SingleUnit(&unit_classes),
    ));
    (unit_classes, table)
}

/// Stream a `Dialect::StaticArkTS` module as typed ArkTS 1.2 source text to `out`.
pub(crate) fn decompile_static_module_to_writer_capturing_with_names<W: Write>(
    module: &Module,
    opts: &EmitOptions,
    prebuilt_index: Option<&DecompileIndex>,
    prebuilt_static_names: Option<&Arc<StaticNameTable>>,
    prebuilt_ext_scan: Option<&Arc<dyn std::any::Any + Send + Sync>>,
    limits: BatchLimits,
    raw_out: &mut W,
) -> std::io::Result<(
    DecompileStats,
    Vec<crate::anchor::SourceAnchor>,
    Option<usize>,
)> {
    let owned_index;
    let index = match prebuilt_index {
        Some(idx) => idx,
        None => {
            owned_index = DecompileIndex::build(module);
            &owned_index
        }
    };
    let unit_classes = collect_emittable_static_classes(module, opts, index);
    let direct_fields = collect_directly_accessed_fields(module, index);
    let static_names = match prebuilt_static_names {
        Some(names) => Arc::clone(names),
        None => Arc::new(StaticNameTable::build(
            module,
            Some(&index.static_lambdas),
            opts.active_overlay(),
            Some(&direct_fields),
            opts.is_forensic(),
            StaticGlobalGrouping::SingleUnit(&unit_classes),
        )),
    };

    let mut out = CountingWriter {
        inner: raw_out,
        bytes_written: 0,
    };
    out.write_all(
        b"// Decompiled by erek-decompile (erek) \xe2\x80\x94 ArkTS 1.2 Static emitter (#68).\n",
    )?;
    out.write_all(
        b"// Fallback honesty: `/* fallback Op \xe2\x80\xa6 */` marks unrecoverable ops; `/* elided \xe2\x80\xa6 */` marks deliberately dropped compiler guards.\n",
    )?;

    let mut em = new_static_emitter(module, Some(index), opts, Arc::clone(&static_names));
    em.ext_module_scan = match prebuilt_ext_scan {
        Some(scan) => Some(Arc::clone(scan)),
        None => crate::emit::compute_extension_module_scan(module, opts),
    };
    em.base_byte_offset = out.bytes_written + 1;
    let mut text = String::new();
    emit_static_compilation_unit(
        &mut em,
        index,
        &static_names,
        &unit_classes,
        &direct_fields,
        None,
        limits,
        &mut text,
    );
    if !text.is_empty() {
        out.write_all(b"\n")?;
        out.write_all(text.as_bytes())?;
    } else {
        em.anchors.clear();
    }
    out.flush()?;
    if opts.capture_anchors && u32::try_from(out.bytes_written).is_err() {
        em.anchor_overflow = Some(out.bytes_written);
    }
    Ok((em.stats, em.anchors, em.anchor_overflow))
}

/// Planned `.ets` compilation unit for `decompile_module_split` under
/// `Dialect::StaticArkTS`.
#[derive(Clone, Debug)]
struct StaticSplitUnit {
    rel_path: String,
    record_name: String,
    classes: Vec<ClassId>,
}

/// Lightweight `Send + Sync` split plan cached inside [`crate::PreparedDecompile`]
/// for `Dialect::StaticArkTS` modules (`0` resident ASTs).
#[derive(Clone, Debug)]
pub(crate) struct StaticSplitPlan {
    pub(crate) planned: Vec<PlannedSplitFile>,
    units: Vec<StaticSplitUnit>,
    unit_paths: Vec<String>,
    cid_to_unit_idx: HashMap<ClassId, usize>,
    direct_fields: HashSet<(ClassId, FieldId)>,
}

impl StaticSplitPlan {
    #[inline]
    pub(crate) fn direct_fields(&self) -> &HashSet<(ClassId, FieldId)> {
        &self.direct_fields
    }

    #[inline]
    pub(crate) fn single_unit_classes(&self) -> Option<&[ClassId]> {
        (self.units.len() == 1).then(|| self.units[0].classes.as_slice())
    }

    pub(crate) fn static_split_plan_approx_heap_bytes(&self) -> u64 {
        use super::prepared::{
            hashmap_heap_bytes, hashset_plain_heap_bytes, string_heap_bytes, vec_heap_bytes,
            vec_plain_heap_bytes,
        };

        (std::mem::size_of::<Self>() as u64)
            .saturating_add(vec_heap_bytes(&self.planned, |p| {
                string_heap_bytes(&p.rel_path)
            }))
            .saturating_add(vec_heap_bytes(&self.units, |u| {
                string_heap_bytes(&u.rel_path)
                    .saturating_add(string_heap_bytes(&u.record_name))
                    .saturating_add(vec_plain_heap_bytes(&u.classes))
            }))
            .saturating_add(vec_heap_bytes(&self.unit_paths, string_heap_bytes))
            .saturating_add(hashmap_heap_bytes(&self.cid_to_unit_idx, |_| 0, |_| 0))
            .saturating_add(hashset_plain_heap_bytes(&self.direct_fields))
    }
}

pub(crate) fn build_static_split_plan(
    module: &Module,
    index: &DecompileIndex,
    opts: &EmitOptions,
) -> StaticSplitPlan {
    build_static_split_plan_with_fields(module, index, None, opts)
}

pub(crate) fn build_static_split_plan_with_fields(
    module: &Module,
    index: &DecompileIndex,
    prebuilt_direct_fields: Option<&HashSet<(ClassId, FieldId)>>,
    opts: &EmitOptions,
) -> StaticSplitPlan {
    let policy = opts
        .split_policy
        .as_ref()
        .unwrap_or(&SplitPathPolicy::STANDARD);
    let ext = opts
        .extension
        .as_deref()
        .and_then(DecompileExtension::default_split_ext)
        .unwrap_or("ets");
    let active_overlay = opts.active_overlay();
    let derived_overlay_map = if opts.record_path_map.is_none() {
        active_overlay
            .filter(|ov| {
                !ov.exact_record_paths().is_empty() || !ov.record_segment_fallbacks().is_empty()
            })
            .map(RecordPathMap::from_symbol_overlay)
    } else {
        None
    };
    let path_map = opts
        .record_path_map
        .as_deref()
        .or(derived_overlay_map.as_ref())
        .filter(|m| !m.is_empty());
    let overlay_gates_classes = opts.record_path_map.is_none()
        && active_overlay.is_some_and(|ov| !ov.covered_classes().is_empty());

    let emittable = collect_emittable_static_classes(module, opts, index);
    let direct_fields = match prebuilt_direct_fields {
        Some(fields) => fields.clone(),
        None => collect_directly_accessed_fields(module, index),
    };

    // Group non-external classes by package prefix in deterministic first-seen order.
    let mut group_order: Vec<String> = Vec::new();
    let mut groups: BTreeMap<String, (String, Vec<ClassId>)> = BTreeMap::new();

    for cid in emittable {
        let Some(cls) = module.class(cid) else {
            continue;
        };
        let desc = sym_str(module, cls.descriptor);
        let stripped = (policy.strip_descriptor)(&desc);
        if stripped.is_empty() || (policy.is_external_sdk)(stripped) {
            continue;
        }
        let logical = (policy.peel_logical_path)(stripped);
        let (group_key, raw_logical_path) =
            derive_static_package_logical_path(module, cls, logical);
        let entry = groups.entry(group_key.clone()).or_insert_with(|| {
            group_order.push(group_key);
            (raw_logical_path, Vec::new())
        });
        entry.1.push(cid);
    }

    let mut units: Vec<StaticSplitUnit> = Vec::with_capacity(group_order.len());
    let mut planned: Vec<PlannedSplitFile> = Vec::with_capacity(group_order.len());
    let mut used_paths: BTreeSet<String> = BTreeSet::new();
    let mut cid_to_unit_idx: HashMap<ClassId, usize> = HashMap::new();

    for key in group_order {
        let Some((raw_logical, classes)) = groups.remove(&key) else {
            continue;
        };
        let primary_cid = classes
            .iter()
            .copied()
            .find(|&c| is_static_global_class(module, c))
            .or_else(|| classes.first().copied())
            .unwrap_or_else(|| ClassId::new(0));
        let apply_path_map = !overlay_gates_classes
            || active_overlay.is_none_or(|ov| ov.is_class_covered(primary_cid));
        let restored = if let Some(map) = apply_path_map.then_some(path_map).flatten() {
            map.restore_logical_path(&key, &raw_logical)
                .unwrap_or_else(|| raw_logical.clone())
        } else {
            raw_logical.clone()
        };
        let base_rel = crate::split::sanitize_static_split_rel_path(&restored, ext);
        let rel_path = crate::split::disambiguate_split_rel_path(base_rel, &mut used_paths);
        let record_name = if key.is_empty() {
            "ETSGLOBAL".to_string()
        } else {
            key
        };
        let unit_idx = units.len();
        for &cid in &classes {
            cid_to_unit_idx.insert(cid, unit_idx);
        }
        planned.push(PlannedSplitFile {
            rel_path: rel_path.clone(),
            kind: SplitFileKind::Module,
            class_id: primary_cid,
        });
        units.push(StaticSplitUnit {
            rel_path,
            record_name,
            classes,
        });
    }

    let unit_paths: Vec<String> = units.iter().map(|u| u.rel_path.clone()).collect();
    StaticSplitPlan {
        planned,
        units,
        unit_paths,
        cid_to_unit_idx,
        direct_fields,
    }
}

pub(crate) fn build_split_static_name_table(
    module: &Module,
    index: &DecompileIndex,
    plan: &StaticSplitPlan,
    opts: &EmitOptions,
) -> Arc<StaticNameTable> {
    let unit_slices: Vec<&[ClassId]> = plan.units.iter().map(|u| u.classes.as_slice()).collect();
    Arc::new(StaticNameTable::build(
        module,
        Some(&index.static_lambdas),
        opts.active_overlay(),
        Some(&plan.direct_fields),
        opts.is_forensic(),
        StaticGlobalGrouping::SplitUnits(&unit_slices),
    ))
}

#[allow(
    clippy::too_many_arguments,
    reason = "static split entry renderer threads module, shared index, split plan, static name table, optional prebuilt extension scan, entry index, options, and batch limits"
)]
pub(crate) fn render_static_split_entry_with_names(
    module: &Module,
    index: &DecompileIndex,
    plan: &StaticSplitPlan,
    static_names: &Arc<StaticNameTable>,
    prebuilt_ext_scan: Option<&Arc<dyn std::any::Any + Send + Sync>>,
    entry_index: usize,
    opts: &EmitOptions,
    limits: BatchLimits,
) -> Result<Option<SplitFile>, AnchorOverflowError> {
    let Some(unit) = plan.units.get(entry_index) else {
        return Ok(None);
    };
    let suppress_preamble = opts
        .extension
        .as_deref()
        .is_some_and(DecompileExtension::suppress_split_preamble);
    let mut full_text = String::new();
    if !suppress_preamble {
        full_text.push_str(&format!(
            "// Decompiled by erek-decompile (erek) — record `{}`.\n\n",
            unit.record_name
        ));
    }

    let mut em = new_static_emitter(module, Some(index), opts, Arc::clone(static_names));
    em.ext_module_scan = match prebuilt_ext_scan {
        Some(scan) => Some(Arc::clone(scan)),
        None => crate::emit::compute_extension_module_scan(module, opts),
    };
    em.base_byte_offset = full_text.len();
    let mut body_text = String::new();
    let split_ctx = StaticSplitImportCtx {
        my_unit_idx: entry_index,
        unit_paths: &plan.unit_paths,
        cid_to_unit_idx: &plan.cid_to_unit_idx,
    };
    emit_static_compilation_unit(
        &mut em,
        index,
        static_names,
        &unit.classes,
        &plan.direct_fields,
        Some(&split_ctx),
        limits,
        &mut body_text,
    );
    full_text.push_str(&body_text);
    let anchors = crate::anchor::finalize_anchors(
        full_text.len(),
        opts.capture_anchors,
        em.anchor_overflow,
        em.anchors,
    )?;
    Ok(Some(SplitFile {
        rel_path: unit.rel_path.clone(),
        record_name: unit.record_name.clone(),
        kind: SplitFileKind::Module,
        text: full_text,
        stats: em.stats,
        anchors,
    }))
}

/// Partition and stream a `Dialect::StaticArkTS` module by package prefix into
/// `.ets` files (`#68` §2).
#[allow(
    clippy::too_many_arguments,
    reason = "internal static split streamer threads prebuilt index, split plan, static name table, batch limits, file sink, and overflow slot"
)]
pub(crate) fn decompile_static_module_split_each_with_names<F, E>(
    module: &Module,
    opts: &EmitOptions,
    prebuilt_index: Option<&DecompileIndex>,
    prebuilt_plan: Option<&StaticSplitPlan>,
    prebuilt_static_names: Option<&Arc<StaticNameTable>>,
    prebuilt_ext_scan: Option<&Arc<dyn std::any::Any + Send + Sync>>,
    limits: BatchLimits,
    mut on_file: F,
    mut on_overflow: Option<&mut Option<AnchorOverflowError>>,
) -> Result<DecompileStats, E>
where
    F: FnMut(SplitFile) -> Result<(), E>,
{
    let owned_index;
    let index = match prebuilt_index {
        Some(idx) => idx,
        None => {
            owned_index = DecompileIndex::build_split(module);
            &owned_index
        }
    };
    let owned_plan;
    let plan = match prebuilt_plan {
        Some(p) => p,
        None => {
            owned_plan = build_static_split_plan(module, index, opts);
            &owned_plan
        }
    };
    let static_names = match prebuilt_static_names {
        Some(names) => Arc::clone(names),
        None => build_split_static_name_table(module, index, plan, opts),
    };
    let ext_module_scan: Option<Arc<dyn std::any::Any + Send + Sync>> = match prebuilt_ext_scan {
        Some(scan) => Some(Arc::clone(scan)),
        None => crate::emit::compute_extension_module_scan(module, opts),
    };

    let mut total_stats = DecompileStats::default();
    for unit_idx in 0..plan.units.len() {
        match render_static_split_entry_with_names(
            module,
            index,
            plan,
            &static_names,
            ext_module_scan.as_ref(),
            unit_idx,
            opts,
            limits,
        ) {
            Ok(Some(sf)) => {
                accumulate_decompile_stats(&mut total_stats, &sf.stats);
                on_file(sf)?;
            }
            Ok(None) => {}
            Err(err) => {
                if let Some(slot) = on_overflow.as_deref_mut() {
                    if slot.is_none() {
                        *slot = Some(err);
                    }
                    return Ok(total_stats);
                }
                let mut no_anchors = opts.clone();
                no_anchors.capture_anchors = false;
                if let Ok(Some(sf)) = render_static_split_entry_with_names(
                    module,
                    index,
                    plan,
                    &static_names,
                    ext_module_scan.as_ref(),
                    unit_idx,
                    &no_anchors,
                    limits,
                ) {
                    accumulate_decompile_stats(&mut total_stats, &sf.stats);
                    on_file(sf)?;
                }
            }
        }
    }

    Ok(total_stats)
}

/// Render one `FuncId` (and any inline folded lambda `body_func`s it owns)
/// on demand under `Dialect::StaticArkTS` (`#148` `PreparedDecompile`).
pub(crate) fn decompile_static_single_function_with_names(
    module: &Module,
    index: &DecompileIndex,
    prebuilt_static_names: Option<&Arc<StaticNameTable>>,
    prebuilt_ext_scan: Option<&Arc<dyn std::any::Any + Send + Sync>>,
    func: FuncId,
    opts: &EmitOptions,
) -> Result<DecompiledModule, AnchorOverflowError> {
    let Some(fd) = module.func(func) else {
        return Ok(DecompiledModule {
            text: String::new(),
            stats: DecompileStats::default(),
            anchors: Vec::new(),
        });
    };

    let mut roots = vec![func];
    let mut seen: BTreeSet<FuncId> = BTreeSet::from([func]);
    let mut work = vec![func];
    while let Some(fid) = work.pop() {
        let Some(cur_fd) = module.func(fid) else {
            continue;
        };
        for &bid in &cur_fd.blocks {
            let Some(bl) = module.block(bid) else {
                continue;
            };
            for &iid in &bl.insts {
                if let Some(inst) = module.inst(iid)
                    && let Op::NewObject { class } = &inst.op
                    && let Some(plan) = index.static_lambdas.plan_of(*class)
                    && seen.insert(plan.body_func)
                {
                    roots.push(plan.body_func);
                    work.push(plan.body_func);
                }
            }
        }
    }

    let is_global = is_static_global_class(module, fd.class_id);
    let static_names = match prebuilt_static_names {
        Some(names) => Arc::clone(names),
        None => build_single_static_name_table(module, index, None, opts),
    };
    let mut em = new_static_emitter(module, Some(index), opts, Arc::clone(&static_names));
    em.ext_module_scan = match prebuilt_ext_scan {
        Some(scan) => Some(Arc::clone(scan)),
        None => crate::emit::compute_extension_module_scan(module, opts),
    };
    for fid in roots {
        if let Some(cfd) = module.func(fid)
            && !cfd.is_external()
            && !cfd.is_bodyless()
        {
            em.prepared.insert(
                fid,
                prepare_func_ex_with_static_names(
                    module,
                    Some(index),
                    fid,
                    false,
                    opts,
                    Some(&static_names),
                    None,
                ),
            );
        }
    }
    crate::emit::run_batch_extension_hooks(
        module,
        opts,
        em.ext_module_scan.as_deref(),
        &em.prepared,
        &mut em.ext_func_memo,
        &mut em.ext_plans,
    );

    let mut text = String::new();
    let forensic = opts.is_forensic();
    if is_global {
        if StaticMethodRole::classify(module, fd, true) == StaticMethodRole::StaticInit {
            if !fd.is_bodyless() {
                em.stats.functions += 1;
                let (rf, mut body, cursor) = em.take_func_nodes_and_cursor(func, false);
                em.pending_ext_cursor = None;
                strip_trailing_void_return(&mut body);
                em.emit_prepared_static_body_with_cursor(func, &rf, &body, cursor, 0, &mut text);
            }
        } else {
            em.stats.functions += 1;
            emit_static_annotations(
                module,
                &fd.annotations,
                Some(static_names.as_ref()),
                forensic,
                "",
                &mut text,
            );
            if fd.is_bodyless() || fd.modifiers.contains(Modifiers::NATIVE) {
                let (rf, _) = crate::recover::recover_func_ex_with_static_names(
                    module,
                    func,
                    Some(index),
                    opts.active_overlay(),
                    Some(&static_names),
                    None,
                    false,
                );
                let header = format_static_global_callable_header(&em, fd, func, fd.modifiers, &rf);
                let hdr_start = text.len();
                text.push_str(&format!("{header};\n"));
                em.record_anchor_in_buf(
                    &text,
                    hdr_start,
                    text.len(),
                    AnchorTarget::Function(func),
                    AnchorPrecision::FunctionHeader,
                    true,
                );
            } else {
                let (rf, mut body, cursor) = em.take_func_nodes_and_cursor(func, false);
                em.pending_ext_cursor = None;
                let is_async = matches!(rf.kind, FunctionKind::Async | FunctionKind::AsyncArrow)
                    || is_static_async_func_with_reg(module, Some(&index.static_lambdas), func);
                if !is_async && is_void_static_func(module, Some(&index.static_lambdas), func) {
                    strip_trailing_void_return(&mut body);
                }
                let header = format_static_global_callable_header(&em, fd, func, fd.modifiers, &rf);
                let hdr_start = text.len();
                text.push_str(&format!("{header} {{\n"));
                em.record_anchor_in_buf(
                    &text,
                    hdr_start,
                    text.len(),
                    AnchorTarget::Function(func),
                    AnchorPrecision::FunctionHeader,
                    true,
                );
                em.emit_prepared_static_body_with_cursor(func, &rf, &body, cursor, 1, &mut text);
                text.push_str("}\n");
            }
        }
    } else {
        if StaticMethodRole::classify(module, fd, false) == StaticMethodRole::StaticInit {
            if !fd.is_bodyless() {
                em.stats.functions += 1;
                em.stats.class_methods += 1;
                let (rf, mut body, cursor) = em.take_func_nodes_and_cursor(func, false);
                em.pending_ext_cursor = None;
                strip_trailing_void_return(&mut body);
                let hdr_start = text.len();
                text.push_str("static {\n");
                em.record_anchor_in_buf(
                    &text,
                    hdr_start,
                    text.len(),
                    AnchorTarget::Function(func),
                    AnchorPrecision::FunctionHeader,
                    true,
                );
                em.emit_prepared_static_body_with_cursor(func, &rf, &body, cursor, 1, &mut text);
                text.push_str("}\n");
            }
        } else if fd.is_bodyless()
            || fd
                .modifiers
                .intersects(Modifiers::ABSTRACT.union(Modifiers::NATIVE))
        {
            em.stats.functions += 1;
            em.stats.class_methods += 1;
            let in_iface = module.class(fd.class_id).is_some_and(|c| {
                c.modifiers
                    .intersects(Modifiers::INTERFACE.union(Modifiers::ANNOTATION))
            });
            emit_static_bodyless_member(&mut em, fd, func, None, "", in_iface, &mut text);
        } else {
            em.stats.functions += 1;
            em.stats.class_methods += 1;
            let (rf, mut body, cursor) = em.take_func_nodes_and_cursor(func, false);
            em.pending_ext_cursor = None;
            if is_void_static_func(module, Some(&index.static_lambdas), func) {
                strip_trailing_void_return(&mut body);
            }
            emit_static_class_method_with_body(
                &mut em, fd, func, None, &rf, &body, cursor, "", 0, &mut text,
            );
        }
    }

    em.prepared.clear();
    em.ext_plans.clear();

    let anchors = crate::anchor::finalize_anchors(
        text.len(),
        opts.capture_anchors,
        em.anchor_overflow,
        em.anchors,
    )?;
    Ok(DecompiledModule {
        text,
        stats: em.stats,
        anchors,
    })
}

struct StaticSplitImportCtx<'a> {
    my_unit_idx: usize,
    unit_paths: &'a [String],
    cid_to_unit_idx: &'a HashMap<ClassId, usize>,
}

fn derive_static_package_logical_path(
    module: &Module,
    cls: &ClassData,
    logical: &str,
) -> (String, String) {
    if logical == "ETSGLOBAL" || logical == "_GLOBAL" {
        if let Some(sf) = cls.source_file.map(|s| sym_str(module, s))
            && !sf.trim().is_empty()
        {
            let stem = crate::split::strip_known_ext(sf.trim());
            return (stem.to_string(), sf);
        }
        return (String::new(), "index".to_string());
    }
    if let Some((pkg_prefix, _leaf_cls)) = logical.rsplit_once('/')
        && !pkg_prefix.is_empty()
    {
        return (pkg_prefix.to_string(), pkg_prefix.to_string());
    }
    if let Some(sf) = cls.source_file.map(|s| sym_str(module, s))
        && !sf.trim().is_empty()
    {
        let stem = crate::split::strip_known_ext(sf.trim());
        return (stem.to_string(), sf);
    }
    (String::new(), "index".to_string())
}

fn new_static_emitter<'m>(
    module: &'m Module,
    index: Option<&'m DecompileIndex>,
    opts: &'m EmitOptions,
    static_names: Arc<StaticNameTable>,
) -> Emitter<'m> {
    let mut em = Emitter::new_internal(module, index, opts, Dialect::StaticArkTS);
    em.static_names = Some(static_names);
    em
}

fn resolve_emitted_static_field_ident(
    em: &Emitter<'_>,
    cid: ClassId,
    field_id: FieldId,
    fld_name: erek_ir::Sym,
    in_interface: bool,
) -> String {
    if let Some(ident) = em
        .static_names
        .as_deref()
        .and_then(|t| t.field_ident(cid, field_id))
    {
        return ident.to_string();
    }
    let overlay = em.opts.active_overlay();
    let raw = sym_str(em.module, fld_name);
    let disp = match raw.strip_prefix("%%property-").filter(|p| !p.is_empty()) {
        Some(prop) if in_interface => crate::names::resolve_prop_str(overlay, cid, prop),
        Some(prop) => {
            let resolved = crate::names::resolve_prop_str(overlay, cid, prop);
            format!("%%property-{resolved}")
        }
        None => crate::names::resolve_prop_str(overlay, cid, &raw),
    };
    sanitize_static_field_name(&disp)
}

fn resolve_emitted_static_func_ident(
    em: &Emitter<'_>,
    fd: &FunctionData,
    fid: FuncId,
    is_global: bool,
) -> String {
    if let Some(ident) = em.static_names.as_deref().and_then(|t| t.func_ident(fid)) {
        return ident.to_string();
    }
    let overlay = em.opts.active_overlay();
    let forensic = em.opts.is_forensic();
    match StaticMethodRole::classify(em.module, fd, is_global) {
        StaticMethodRole::StaticInit => "<cctor>".to_string(),
        StaticMethodRole::Constructor => "constructor".to_string(),
        StaticMethodRole::Getter { raw_prop } | StaticMethodRole::Setter { raw_prop } => {
            let resolved = crate::names::resolve_prop_str(overlay, fd.class_id, &raw_prop);
            sanitize_static_field_name(&resolved)
        }
        StaticMethodRole::Operator { raw_name } => raw_name,
        StaticMethodRole::Regular {
            raw_name,
            raw_base,
            has_async_prefix,
        } => {
            let orig_key = if !forensic { &raw_base } else { &raw_name };
            if let Some(chosen) = crate::names::overlay_func_leaf_name(overlay, fid).or_else(|| {
                overlay
                    .and_then(|ov| ov.property_name_in_class(fd.class_id, &raw_base))
                    .map(str::to_string)
            }) {
                if forensic && has_async_prefix && !chosen.starts_with("%%async-") {
                    sanitize(&format!("%%async-{chosen}"))
                } else {
                    sanitize_overlay_regular_static_callable(&chosen)
                }
            } else if is_legal_ident(orig_key) {
                orig_key.clone()
            } else {
                sanitize(orig_key)
            }
        }
    }
}

fn is_non_type_descriptor(desc: &str) -> bool {
    desc.starts_with('[')
        || desc.starts_with("{U")
        || matches!(
            desc,
            "Z" | "B"
                | "H"
                | "S"
                | "C"
                | "I"
                | "U"
                | "J"
                | "Q"
                | "F"
                | "D"
                | "V"
                | "Y"
                | "A"
                | "L_ESModuleRecord;"
                | "L_ESScopeNamesRecord;"
                | "L_ModuleRequestPhaseRecord;"
                | "L_ESSlotNumberAnnotation;"
                | "L_ESConcurrentModuleRequestsAnnotation;"
        )
}

fn collect_emittable_static_classes(
    module: &Module,
    opts: &EmitOptions,
    index: &DecompileIndex,
) -> Vec<ClassId> {
    let mut out = Vec::new();
    for (ci, cls) in module.classes.iter().enumerate() {
        let Ok(ci_u32) = u32::try_from(ci) else {
            continue;
        };
        let cid = ClassId::new(ci_u32);
        if cls.is_external() || cls.role.is_metadata() {
            continue;
        }
        let desc = sym_str(module, cls.descriptor);
        if is_non_type_descriptor(&desc) {
            continue;
        }
        if index.static_lambdas.suppressed_classes.contains(&cid) {
            continue;
        }
        if !opts.is_forensic() && is_static_partial_class(module, cid) {
            continue;
        }
        if opts
            .extension
            .as_deref()
            .is_some_and(|ext| ext.suppress_static_class(module, cid))
        {
            continue;
        }
        // Skip empty global carriers with zero fields and zero local methods.
        if is_static_global_class(module, cid) {
            let has_local_field = cls.fields.iter().any(|f| !f.is_external());
            let has_local_method = cls.methods.iter().any(|&fid| {
                !index.static_lambdas.suppressed_helpers.contains(&fid)
                    && module.func(fid).is_some_and(|fd| !fd.is_external())
            });
            if !has_local_field && !has_local_method {
                continue;
            }
        }
        out.push(cid);
    }
    out
}

/// Collect every `(ClassId, FieldId)` directly read or written by a
/// `LoadField` / `StoreField` / `LoadStaticField` / `StoreStaticField`
/// instruction inside any non-suppressed function in `module`.
fn collect_directly_accessed_fields(
    module: &Module,
    index: &DecompileIndex,
) -> HashSet<(ClassId, FieldId)> {
    let mut out = HashSet::new();
    for (fi, fd) in module.functions.iter().enumerate() {
        let Ok(fi_u32) = u32::try_from(fi) else {
            continue;
        };
        let fid = FuncId::new(fi_u32);
        if fd.is_external()
            || index
                .static_lambdas
                .suppressed_classes
                .contains(&fd.class_id)
            || index.static_lambdas.suppressed_helpers.contains(&fid)
        {
            continue;
        }
        for &bid in &fd.blocks {
            let Some(bl) = module.block(bid) else {
                continue;
            };
            for &iid in &bl.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::LoadField { class, field, .. }
                    | Op::StoreField { class, field, .. }
                    | Op::LoadStaticField { class, field }
                    | Op::StoreStaticField { class, field, .. } => {
                        out.insert((*class, *field));
                    }
                    _ => {}
                }
            }
        }
    }
    out
}

/// Prepare all functions belonging to `classes` (plus transitive folded
/// closure-class bodies) in bounded parallel batches (`limits`).
fn prepare_static_unit_funcs(
    module: &Module,
    index: &DecompileIndex,
    static_names: &StaticNameTable,
    opts: &EmitOptions,
    classes: &[ClassId],
    limits: BatchLimits,
) -> Vec<Vec<(FuncId, PreparedFunc)>> {
    let mut roots: Vec<FuncId> = Vec::new();
    let mut seen: BTreeSet<FuncId> = BTreeSet::new();

    for &cid in classes {
        let Some(cls) = module.class(cid) else {
            continue;
        };
        for &fid in &cls.methods {
            if index.static_lambdas.suppressed_helpers.contains(&fid) {
                continue;
            }
            if let Some(fd) = module.func(fid)
                && !fd.is_external()
                && !fd.is_bodyless()
                && seen.insert(fid)
            {
                roots.push(fid);
            }
        }
    }

    // Include any transitively referenced folded lambda `body_func`s.
    let mut work = roots.clone();
    while let Some(fid) = work.pop() {
        let Some(fd) = module.func(fid) else {
            continue;
        };
        for &bid in &fd.blocks {
            let Some(bl) = module.block(bid) else {
                continue;
            };
            for &iid in &bl.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Op::NewObject { class } = &inst.op
                    && let Some(plan) = index.static_lambdas.plan_of(*class)
                    && seen.insert(plan.body_func)
                {
                    roots.push(plan.body_func);
                    work.push(plan.body_func);
                }
            }
        }
    }

    let max_insts = limits.max_insts.max(1);
    let max_funcs = limits.max_funcs.max(1);
    let mut batches: Vec<Vec<FuncId>> = Vec::new();
    let mut cur_batch: Vec<FuncId> = Vec::new();
    let mut cur_weight = 0usize;

    for fid in roots {
        let w = func_inst_weight(module, fid);
        if !cur_batch.is_empty()
            && (cur_batch.len() >= max_funcs || cur_weight.saturating_add(w) > max_insts)
        {
            batches.push(std::mem::take(&mut cur_batch));
            cur_weight = 0;
        }
        cur_batch.push(fid);
        cur_weight = cur_weight.saturating_add(w);
    }
    if !cur_batch.is_empty() {
        batches.push(cur_batch);
    }

    batches
        .into_iter()
        .map(|batch| {
            if batch.len() == 1 {
                let f = batch[0];
                vec![(
                    f,
                    prepare_func_ex_with_static_names(
                        module,
                        Some(index),
                        f,
                        false,
                        opts,
                        Some(static_names),
                        None,
                    ),
                )]
            } else {
                batch
                    .into_par_iter()
                    .map(|f| {
                        (
                            f,
                            prepare_func_ex_with_static_names(
                                module,
                                Some(index),
                                f,
                                false,
                                opts,
                                Some(static_names),
                                None,
                            ),
                        )
                    })
                    .collect()
            }
        })
        .collect()
}

#[allow(
    clippy::too_many_arguments,
    reason = "static compilation unit emitter threads emitter, index, legalized name table, unit classes, direct fields, split context, batch limits, and output buffer"
)]
fn emit_static_compilation_unit(
    em: &mut Emitter<'_>,
    index: &DecompileIndex,
    static_names: &Arc<StaticNameTable>,
    unit_classes: &[ClassId],
    direct_fields: &HashSet<(ClassId, FieldId)>,
    split_ctx: Option<&StaticSplitImportCtx<'_>>,
    limits: BatchLimits,
    out: &mut String,
) {
    let module = em.module;
    let unit_base = em.base_byte_offset;

    // 1. Plan deterministic `import` header (`N20`) and assign collision-free
    //    unit-local import aliases (`import { x as x$1 }`) BEFORE Stage-A
    //    preparation so recovery and type emission resolve identical bindings.
    let (import_block, unit_static_names) = plan_static_unit_imports(
        module,
        index,
        static_names,
        unit_classes,
        split_ctx,
        em.opts.active_overlay(),
        em.opts.is_forensic(),
    );
    em.static_names = Some(Arc::clone(&unit_static_names));

    for batch in prepare_static_unit_funcs(
        module,
        index,
        &unit_static_names,
        em.opts,
        unit_classes,
        limits,
    ) {
        em.prepared.extend(batch);
    }
    crate::emit::run_batch_extension_hooks(
        module,
        em.opts,
        em.ext_module_scan.as_deref(),
        &em.prepared,
        &mut em.ext_func_memo,
        &mut em.ext_plans,
    );

    if !import_block.is_empty() {
        out.push_str(&import_block);
    }

    // 2. Emit `ClassRole::Normal` interfaces / annotations / classes first,
    //    then `ClassRole::Global` (`*ETSGLOBAL;`) top-level declarations & statements.
    for &cid in unit_classes {
        if !is_static_global_class(module, cid) {
            let sep_len = if out.is_empty() { 0 } else { 2 };
            let anchor_mark = em.anchors.len();
            em.base_byte_offset = unit_base + out.len() + sep_len;
            let mut cls_buf = String::new();
            emit_static_normal_class(em, index, cid, direct_fields, &mut cls_buf);
            let trimmed = cls_buf.trim_end();
            if !trimmed.is_empty() {
                if sep_len > 0 {
                    out.push_str("\n\n");
                }
                out.push_str(trimmed);
            } else {
                em.anchors.truncate(anchor_mark);
            }
        }
    }

    for &cid in unit_classes {
        if is_static_global_class(module, cid) {
            let sep_len = if out.is_empty() { 0 } else { 2 };
            let anchor_mark = em.anchors.len();
            em.base_byte_offset = unit_base + out.len() + sep_len;
            let mut glob_buf = String::new();
            emit_static_global_class(em, index, cid, &mut glob_buf);
            let trimmed = glob_buf.trim_end();
            if !trimmed.is_empty() {
                if sep_len > 0 {
                    out.push_str("\n\n");
                }
                out.push_str(trimmed);
            } else {
                em.anchors.truncate(anchor_mark);
            }
        }
    }

    em.prepared.clear();
    em.ext_plans.clear();
    em.base_byte_offset = unit_base;
    if !out.is_empty() {
        out.push('\n');
    }
}

// ── Deterministic `import` Collection & Alias Disambiguation (`N20`) ─────────

#[derive(Default)]
struct ImportedSymbolTargets {
    classes: BTreeSet<ClassId>,
    funcs: BTreeSet<FuncId>,
    fields: BTreeSet<(ClassId, FieldId)>,
}

fn plan_static_unit_imports(
    module: &Module,
    index: &DecompileIndex,
    static_names: &Arc<StaticNameTable>,
    unit_classes: &[ClassId],
    split_ctx: Option<&StaticSplitImportCtx<'_>>,
    active_overlay: Option<&erek_ir::SymbolOverlay>,
    forensic: bool,
) -> (String, Arc<StaticNameTable>) {
    let unit_set: HashSet<ClassId> = unit_classes.iter().copied().collect();
    let mut unit_legal = Legalizer::new();

    // Seed `unit_legal` with `U`'s own top-level declared identifiers so any
    // colliding imported symbol is disambiguated (`import { x as x$1 }`).
    for &cid in unit_classes {
        let Some(cls) = module.class(cid) else {
            continue;
        };
        if !is_static_global_class(module, cid) {
            let cname = static_names.format_declared_class_ty(module, cid);
            if is_legal_ident(&cname) {
                unit_legal.reserve(&cname);
            }
            continue;
        }
        for (fi, fld) in cls.fields.iter().enumerate() {
            if fld.is_external() {
                continue;
            }
            let Ok(fi_u32) = u32::try_from(fi) else {
                continue;
            };
            let field_id = FieldId::new(fi_u32);
            let fname = static_names
                .field_ident(cid, field_id)
                .map(str::to_string)
                .unwrap_or_else(|| {
                    let raw = sym_str(module, fld.name);
                    let disp = match raw.strip_prefix("%%property-").filter(|p| !p.is_empty()) {
                        Some(prop) => {
                            let resolved =
                                crate::names::resolve_prop_str(active_overlay, cid, prop);
                            format!("%%property-{resolved}")
                        }
                        None => crate::names::resolve_prop_str(active_overlay, cid, &raw),
                    };
                    sanitize_static_field_name(&disp)
                });
            if is_legal_ident(&fname) {
                unit_legal.reserve(&fname);
            }
        }
        let paired_async = collect_paired_async_bridges(module, &cls.methods);
        for &fid in &cls.methods {
            if index.static_lambdas.suppressed_helpers.contains(&fid)
                || (!forensic && paired_async.suppressed_bridges.contains(&fid))
            {
                continue;
            }
            let Some(fd) = module.func(fid) else {
                continue;
            };
            if fd.is_external()
                || matches!(
                    StaticMethodRole::classify(module, fd, true),
                    StaticMethodRole::StaticInit | StaticMethodRole::Constructor
                )
            {
                continue;
            }
            if let Some(fn_name) = static_names.func_ident(fid)
                && is_legal_ident(fn_name)
            {
                unit_legal.reserve(fn_name);
            }
        }
    }

    let desc_to_cid = static_names.desc_to_cid();

    let mut ref_classes: BTreeSet<ClassId> = BTreeSet::new();
    let mut ref_global_fields: BTreeSet<(ClassId, FieldId, String)> = BTreeSet::new();
    let mut ref_global_funcs: BTreeSet<(ClassId, FuncId, String)> = BTreeSet::new();

    let mut funcs_to_scan: Vec<FuncId> = Vec::new();
    let mut seen_funcs: HashSet<FuncId> = HashSet::new();

    for &cid in unit_classes {
        let Some(cls) = module.class(cid) else {
            continue;
        };
        if let Some(scid) = cls.super_class {
            collect_class_and_element_classes(module, scid, desc_to_cid, &mut ref_classes);
        }
        for &icid in &cls.interfaces {
            collect_class_and_element_classes(module, icid, desc_to_cid, &mut ref_classes);
        }
        collect_annotation_classes(
            module,
            &cls.annotations,
            desc_to_cid,
            forensic,
            &mut ref_classes,
        );

        for (fi, fld) in cls.fields.iter().enumerate() {
            if fld.is_external() {
                continue;
            }
            collect_ty_referenced_classes(module, &fld.ty, desc_to_cid, &mut ref_classes);
            collect_annotation_classes(
                module,
                &fld.annotations,
                desc_to_cid,
                forensic,
                &mut ref_classes,
            );
            if !forensic
                && let Ok(fi_u32) = u32::try_from(fi)
                && let Some(lcids) = index
                    .static_lambdas
                    .refined_static_field_lambdas
                    .get(&(cid, FieldId::new(fi_u32)))
            {
                for &lcid in lcids {
                    if let Some(plan) = index.static_lambdas.plan_of(lcid)
                        && seen_funcs.insert(plan.body_func)
                    {
                        funcs_to_scan.push(plan.body_func);
                    }
                }
            }
        }

        for &fid in &cls.methods {
            if index.static_lambdas.suppressed_helpers.contains(&fid) {
                continue;
            }
            if let Some(fd) = module.func(fid)
                && !fd.is_external()
                && seen_funcs.insert(fid)
            {
                funcs_to_scan.push(fid);
            }
        }
    }

    while let Some(fid) = funcs_to_scan.pop() {
        let Some(fd) = module.func(fid) else {
            continue;
        };
        collect_annotation_classes(
            module,
            &fd.annotations,
            desc_to_cid,
            forensic,
            &mut ref_classes,
        );
        if let Some(sig) = &fd.sig {
            for (slot_idx, pty) in sig.param_tys.iter().enumerate() {
                collect_ty_referenced_classes(module, pty, desc_to_cid, &mut ref_classes);
                if !forensic
                    && let Some(refined) = index
                        .static_lambdas
                        .refined_func_param_arrows
                        .get(&(fid, slot_idx))
                {
                    for rty in refined.concrete_param_tys.iter().flatten() {
                        collect_ty_referenced_classes(module, rty, desc_to_cid, &mut ref_classes);
                    }
                }
            }
            if let Some(rty) = &sig.return_ty {
                collect_ty_referenced_classes(module, rty, desc_to_cid, &mut ref_classes);
            }
        }
        for tr in &fd.try_regions {
            for c in &tr.catches {
                if let Some(tcid) = c.type_class {
                    collect_class_and_element_classes(module, tcid, desc_to_cid, &mut ref_classes);
                }
            }
        }
        for &bid in &fd.blocks {
            let Some(bl) = module.block(bid) else {
                continue;
            };
            for &iid in &bl.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::CheckCast { target, .. } => {
                        if !index.static_lambdas.suppressed_classes.contains(target) {
                            collect_class_and_element_classes(
                                module,
                                *target,
                                desc_to_cid,
                                &mut ref_classes,
                            );
                        }
                    }
                    Op::StaticInstanceOf { target, .. }
                    | Op::LoadType { class: target }
                    | Op::NewArray {
                        array_class: target,
                        ..
                    } => {
                        collect_class_and_element_classes(
                            module,
                            *target,
                            desc_to_cid,
                            &mut ref_classes,
                        );
                    }
                    Op::NewObject { class } => {
                        if let Some(plan) = index.static_lambdas.plan_of(*class) {
                            if seen_funcs.insert(plan.body_func) {
                                funcs_to_scan.push(plan.body_func);
                            }
                        } else {
                            collect_class_and_element_classes(
                                module,
                                *class,
                                desc_to_cid,
                                &mut ref_classes,
                            );
                        }
                    }
                    Op::LoadStaticField { class, field }
                    | Op::StoreStaticField { class, field, .. } => {
                        if !unit_set.contains(class) {
                            if is_static_global_class(module, *class) {
                                let fname = static_names
                                    .field_ident(*class, *field)
                                    .map(str::to_string)
                                    .unwrap_or_else(|| {
                                        sanitize_static_field_name(&static_field_raw_name(
                                            module, *class, *field,
                                        ))
                                    });
                                ref_global_fields.insert((*class, *field, fname));
                            } else {
                                collect_class_and_element_classes(
                                    module,
                                    *class,
                                    desc_to_cid,
                                    &mut ref_classes,
                                );
                            }
                        }
                    }
                    Op::CallStatic { callee, .. } => {
                        if index.static_lambdas.suppressed_helpers.contains(callee) {
                            continue;
                        }
                        if let Some(cfd) = module.func(*callee)
                            && !unit_set.contains(&cfd.class_id)
                            && !index
                                .static_lambdas
                                .suppressed_classes
                                .contains(&cfd.class_id)
                        {
                            if is_static_global_class(module, cfd.class_id) {
                                let role = StaticMethodRole::classify(module, cfd, true);
                                if !matches!(
                                    role,
                                    StaticMethodRole::StaticInit | StaticMethodRole::Constructor
                                ) && let Some(ident) = static_names.func_ident(*callee)
                                {
                                    ref_global_funcs.insert((
                                        cfd.class_id,
                                        *callee,
                                        ident.to_string(),
                                    ));
                                }
                            } else if cfd.modifiers.contains(Modifiers::STATIC)
                                || cfd.kind == FunctionKind::Constructor
                            {
                                collect_class_and_element_classes(
                                    module,
                                    cfd.class_id,
                                    desc_to_cid,
                                    &mut ref_classes,
                                );
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // Group imported symbol targets by `(resolved_specifier, exported_ident)` (`BTreeMap` -> `N20`).
    let mut imports_by_spec: BTreeMap<String, BTreeMap<String, ImportedSymbolTargets>> =
        BTreeMap::new();

    for tcid in ref_classes {
        if unit_set.contains(&tcid)
            || index.static_lambdas.suppressed_classes.contains(&tcid)
            || (!forensic && is_static_partial_class(module, tcid))
        {
            continue;
        }
        let Some(tcls) = module.class(tcid) else {
            continue;
        };
        let desc = sym_str(module, tcls.descriptor);
        if is_non_type_descriptor(&desc) || is_static_global_class(module, tcid) {
            continue;
        }
        if let Some(spec) = resolve_import_spec_for_class(module, tcid, tcls, split_ctx) {
            let ident = static_names.format_declared_class_ty(module, tcid);
            if is_legal_ident(&ident) {
                imports_by_spec
                    .entry(spec)
                    .or_default()
                    .entry(ident)
                    .or_default()
                    .classes
                    .insert(tcid);
            }
        }
    }

    for (gcid, field_id, sym_name) in ref_global_fields {
        if unit_set.contains(&gcid) || !is_legal_ident(&sym_name) {
            continue;
        }
        let Some(gcls) = module.class(gcid) else {
            continue;
        };
        if let Some(spec) = resolve_import_spec_for_class(module, gcid, gcls, split_ctx) {
            imports_by_spec
                .entry(spec)
                .or_default()
                .entry(sym_name)
                .or_default()
                .fields
                .insert((gcid, field_id));
        }
    }

    for (gcid, fid, sym_name) in ref_global_funcs {
        if unit_set.contains(&gcid) || !is_legal_ident(&sym_name) {
            continue;
        }
        let Some(gcls) = module.class(gcid) else {
            continue;
        };
        if let Some(spec) = resolve_import_spec_for_class(module, gcid, gcls, split_ctx) {
            imports_by_spec
                .entry(spec)
                .or_default()
                .entry(sym_name)
                .or_default()
                .funcs
                .insert(fid);
        }
    }

    let mut overrides = StaticImportOverrides::default();
    let mut lines: Vec<String> = Vec::with_capacity(imports_by_spec.len());
    for (spec, syms) in imports_by_spec {
        if syms.is_empty() {
            continue;
        }
        let mut clauses: Vec<String> = Vec::with_capacity(syms.len());
        for (exported_ident, targets) in syms {
            let local_alias = if !unit_legal.is_taken(&exported_ident) {
                unit_legal.reserve(&exported_ident);
                exported_ident.clone()
            } else {
                unit_legal.mint(&exported_ident)
            };
            if local_alias != exported_ident {
                for tcid in targets.classes {
                    if let Some(tcls) = module.class(tcid) {
                        let d = sym_str(module, tcls.descriptor);
                        if !d.is_empty() {
                            overrides.class_descs.insert(d, local_alias.clone());
                        }
                    }
                    overrides.classes.insert(tcid, local_alias.clone());
                }
                for fid in targets.funcs {
                    overrides.funcs.insert(fid, local_alias.clone());
                }
                for fld_key in targets.fields {
                    overrides.fields.insert(fld_key, local_alias.clone());
                }
                clauses.push(format!("{exported_ident} as {local_alias}"));
            } else {
                clauses.push(exported_ident);
            }
        }
        let quoted_spec = render_pool_string(module, &spec);
        lines.push(format!(
            "import {{ {} }} from {quoted_spec};",
            clauses.join(", ")
        ));
    }

    let unit_static_names = if overrides.is_empty() {
        Arc::clone(static_names)
    } else {
        Arc::new(static_names.with_import_overrides(overrides))
    };
    (lines.join("\n"), unit_static_names)
}

fn collect_annotation_classes(
    module: &Module,
    anns: &[Annotation],
    desc_to_cid: &HashMap<String, ClassId>,
    forensic: bool,
    out: &mut BTreeSet<ClassId>,
) {
    for ann in anns {
        if let Some(acls) = module.class(ann.class) {
            let desc = sym_str(module, acls.descriptor);
            if is_internal_async_annotation_desc(&desc)
                || desc.starts_with("L_ES")
                || (!forensic && is_internal_compiler_annotation_desc(&desc))
            {
                continue;
            }
        }
        collect_class_and_element_classes(module, ann.class, desc_to_cid, out);
        for (_, av) in &ann.elements {
            match av {
                AnnValue::Class(cid) | AnnValue::Field(cid, _) => {
                    collect_class_and_element_classes(module, *cid, desc_to_cid, out);
                }
                _ => {}
            }
        }
    }
}

fn resolve_import_spec_for_class(
    module: &Module,
    tcid: ClassId,
    tcls: &ClassData,
    split_ctx: Option<&StaticSplitImportCtx<'_>>,
) -> Option<String> {
    let desc = sym_str(module, tcls.descriptor);
    let stripped = desc
        .strip_prefix('L')
        .and_then(|s| s.strip_suffix(';'))
        .unwrap_or(&desc);
    if stripped.is_empty() || is_stdlib_or_runtime_stripped_desc(stripped) {
        return None;
    }

    if let Some(ctx) = split_ctx
        && let Some(&other_idx) = ctx.cid_to_unit_idx.get(&tcid)
    {
        if other_idx == ctx.my_unit_idx {
            return None;
        }
        let from_path = &ctx.unit_paths[ctx.my_unit_idx];
        let to_path = &ctx.unit_paths[other_idx];
        return Some(relative_module_spec(from_path, to_path));
    }

    if !tcls.is_external() {
        return None;
    }

    if let Some(pkg) = stripped.strip_suffix("/ETSGLOBAL")
        && !pkg.is_empty()
    {
        return Some(pkg.to_string());
    }
    if let Some((pkg, _leaf)) = stripped.rsplit_once('/')
        && !pkg.is_empty()
    {
        return Some(pkg.to_string());
    }
    Some(stripped.to_string())
}

fn relative_module_spec(from_rel: &str, to_rel: &str) -> String {
    let to_no_ext = crate::split::strip_known_ext(to_rel);
    let from_dir: Vec<&str> = match from_rel.rsplit_once('/') {
        Some((dir, _)) if !dir.is_empty() => dir.split('/').collect(),
        _ => Vec::new(),
    };
    let to_parts: Vec<&str> = to_no_ext.split('/').filter(|s| !s.is_empty()).collect();

    let mut common = 0usize;
    while common < from_dir.len() && common < to_parts.len() && from_dir[common] == to_parts[common]
    {
        common += 1;
    }
    let up = from_dir.len() - common;
    let mut out_parts: Vec<&str> = Vec::new();
    if up == 0 {
        out_parts.push(".");
    } else {
        out_parts.extend(std::iter::repeat_n("..", up));
    }
    out_parts.extend_from_slice(&to_parts[common..]);
    out_parts.join("/")
}

// ── Annotations Formatting ───────────────────────────────────────────────────

fn emit_static_annotations(
    module: &Module,
    anns: &[Annotation],
    static_names: Option<&StaticNameTable>,
    forensic: bool,
    pad: &str,
    out: &mut String,
) {
    for ann in anns {
        let Some(acls) = module.class(ann.class) else {
            continue;
        };
        let desc = sym_str(module, acls.descriptor);
        if is_internal_async_annotation_desc(&desc)
            || desc.starts_with("L_ES")
            || (!forensic && is_internal_compiler_annotation_desc(&desc))
        {
            continue;
        }
        let name = match static_names {
            Some(t) => t.format_class_ty(module, ann.class),
            None => format_static_class_ty(module, ann.class),
        };
        if ann.elements.is_empty() {
            out.push_str(&format!("{pad}@{name}\n"));
        } else if ann.elements.len() == 1 && sym_str(module, ann.elements[0].0) == "value" {
            let non_ext_fields: Vec<&FieldData> =
                acls.fields.iter().filter(|f| !f.is_external()).collect();
            let expected_fld = non_ext_fields
                .iter()
                .copied()
                .find(|f| {
                    let fnm = sym_str(module, f.name);
                    fnm.strip_prefix("%%property-").unwrap_or(&fnm) == "value"
                })
                .or_else(|| (non_ext_fields.len() == 1).then(|| non_ext_fields[0]));
            let v = format_ann_value(module, static_names, &ann.elements[0].1, expected_fld);
            out.push_str(&format!("{pad}@{name}({v})\n"));
        } else {
            let elems: Vec<String> = ann
                .elements
                .iter()
                .map(|(k, v)| {
                    let ks = sym_str(module, *k);
                    let expected_fld = acls.fields.iter().find(|f| {
                        let fnm = sym_str(module, f.name);
                        fnm.strip_prefix("%%property-").unwrap_or(&fnm) == ks
                    });
                    let key = if is_legal_ident(&ks) {
                        ks
                    } else {
                        render_pool_string(module, &ks)
                    };
                    format!(
                        "{key}: {}",
                        format_ann_value(module, static_names, v, expected_fld)
                    )
                })
                .collect();
            out.push_str(&format!("{pad}@{name}({{ {} }})\n", elems.join(", ")));
        }
    }
}

fn format_ann_value(
    module: &Module,
    static_names: Option<&StaticNameTable>,
    av: &AnnValue,
    expected_fld: Option<&FieldData>,
) -> String {
    let expected_ty = expected_fld.map(|f| &f.ty);
    match av {
        AnnValue::Const(cid) => {
            if let Some(fld) = expected_fld
                && let Ty::Static(StaticTy::Reference(rcid)) = &fld.ty
                && module
                    .class(*rcid)
                    .is_some_and(|rc| sym_str(module, rc.descriptor).starts_with('['))
                && let Some(erek_ir::ConstView::String(sym)) = module.consts.get(*cid)
                && sym_str(module, sym).contains("%%annotation-")
            {
                return format_field_const_init(module, static_names, fld)
                    .unwrap_or_else(|| "[]".to_string());
            }
            if let Some(ty) = expected_ty
                && let Some(enum_formatted) =
                    format_expected_static_enum_const(module, static_names, ty, *cid)
            {
                return enum_formatted;
            }
            if let Some(Ty::Static(st)) = expected_ty
                && let Some(c) = module.consts.get(*cid)
            {
                match (st, c) {
                    (
                        StaticTy::I8
                        | StaticTy::U8
                        | StaticTy::I16
                        | StaticTy::I32
                        | StaticTy::U32
                        | StaticTy::I64
                        | StaticTy::U64,
                        erek_ir::ConstView::Number(bits),
                    ) => {
                        let v = f64::from_bits(bits);
                        if v.is_finite() {
                            return (v as i64).to_string();
                        }
                    }
                    (StaticTy::I8, erek_ir::ConstView::Int32(n)) => {
                        return (n as i8).to_string();
                    }
                    (StaticTy::U8, erek_ir::ConstView::Int32(n)) => {
                        return (n as u8).to_string();
                    }
                    (StaticTy::F32, erek_ir::ConstView::Number(bits)) => {
                        let v = f64::from_bits(bits) as f32;
                        return crate::consts::render_static_float32(v.to_bits());
                    }
                    (StaticTy::F32, erek_ir::ConstView::Int32(n)) => {
                        let v = (n as i32) as f32;
                        return crate::consts::render_static_float32(v.to_bits());
                    }
                    (StaticTy::F64, erek_ir::ConstView::Int32(n)) => {
                        return crate::consts::render_static_float64(f64::from(n as i32).to_bits());
                    }
                    (StaticTy::U1, erek_ir::ConstView::Int32(n)) => {
                        return (if n != 0 { "true" } else { "false" }).to_string();
                    }
                    _ => {}
                }
            }
            crate::consts::render_const_static_child(module, *cid)
                .unwrap_or_else(|| "undefined".to_string())
        }
        AnnValue::Class(cid) => match static_names {
            Some(t) => t.format_class_ty(module, *cid),
            None => format_static_class_ty(module, *cid),
        },
        AnnValue::Field(cid, fid) => {
            let owner = match static_names {
                Some(t) => t.format_class_ty(module, *cid),
                None => format_static_class_ty(module, *cid),
            };
            let fname = static_names
                .and_then(|t| t.field_ident(*cid, *fid))
                .map(str::to_string)
                .unwrap_or_else(|| {
                    let raw = static_field_raw_name(module, *cid, *fid);
                    sanitize_static_field_name(&raw)
                });
            format!("{owner}.{fname}")
        }
        AnnValue::Name(sym) => render_pool_string(module, &sym_str(module, *sym)),
    }
}

// ── `ClassRole::Normal` (Interfaces, Annotations, Classes) ───────────────────

fn emit_static_normal_class(
    em: &mut Emitter<'_>,
    index: &DecompileIndex,
    cid: ClassId,
    direct_fields: &HashSet<(ClassId, FieldId)>,
    out: &mut String,
) {
    if let Some(ext) = em.opts.extension.clone() {
        let start = out.len();
        let mark = em.anchors.len();
        if ext.try_emit_static_class(em, cid, out) {
            if out.len() > start
                && let Some(cls) = em.module.class(cid)
                && let Some(&rep_fid) = cls
                    .methods
                    .iter()
                    .find(|&&fid| {
                        em.module.func(fid).is_some_and(|fd| {
                            !fd.is_external()
                                && (fd.kind == FunctionKind::Constructor
                                    || sym_str(em.module, fd.name) == "<ctor>")
                        })
                    })
                    .or_else(|| {
                        cls.methods
                            .iter()
                            .find(|&&fid| em.module.func(fid).is_some_and(|fd| !fd.is_external()))
                    })
            {
                em.ensure_extension_header_anchor(out, start, mark, rep_fid);
            }
            em.pending_ext_cursor = None;
            return;
        }
    }

    let module = em.module;
    let forensic = em.opts.is_forensic();
    let Some(cls) = module.class(cid) else {
        return;
    };
    em.stats.classes += 1;
    let class_name = format_declared_or_forensic_class_name(em, cid, forensic);
    emit_static_annotations(
        module,
        &cls.annotations,
        em.static_names.as_deref(),
        forensic,
        "",
        out,
    );

    let export_kw = if cls.modifiers.contains(Modifiers::PUBLIC) {
        "export "
    } else {
        ""
    };

    if cls
        .modifiers
        .intersects(Modifiers::INTERFACE.union(Modifiers::ANNOTATION))
    {
        emit_static_interface(em, cid, cls, &class_name, export_kw, out);
        return;
    }

    if !forensic
        && try_emit_static_base_enum(
            module,
            em.static_names.as_deref(),
            cid,
            cls,
            &class_name,
            export_kw,
            out,
        )
    {
        return;
    }

    let mod_kw = if cls.modifiers.contains(Modifiers::ABSTRACT) {
        "abstract "
    } else if cls.modifiers.contains(Modifiers::FINAL) {
        "final "
    } else {
        ""
    };

    let extends_clause = cls
        .super_class
        .filter(|&scid| {
            module
                .class(scid)
                .is_none_or(|scls| sym_str(module, scls.descriptor) != "Lstd/core/Object;")
        })
        .map(|scid| {
            format!(
                " extends {}",
                format_declared_or_forensic_class_name(em, scid, forensic)
            )
        })
        .unwrap_or_default();

    let impl_names: Vec<String> = cls
        .interfaces
        .iter()
        .filter(|&&icid| {
            module
                .class(icid)
                .is_none_or(|icls| sym_str(module, icls.descriptor) != "Lstd/core/Object;")
        })
        .map(|&icid| em.format_static_heritage_class_ty(icid))
        .collect();
    let implements_clause = if impl_names.is_empty() {
        String::new()
    } else {
        format!(" implements {}", impl_names.join(", "))
    };

    out.push_str(&format!(
        "{export_kw}{mod_kw}class {class_name}{extends_clause}{implements_clause} {{\n"
    ));

    // Detect `0.1.0.7` `%%async-<base>` implementations paired with a sibling
    // bodyless `native <base>` bridge stub on the same class.
    let paired_async = collect_paired_async_bridges(module, &cls.methods);

    // Partition class methods strictly by raw IR structural roles.
    let mut cctor_fid: Option<FuncId> = None;
    let mut ctor_fids: Vec<FuncId> = Vec::new();
    let mut member_fids: Vec<FuncId> = Vec::new();
    let mut accessor_raw_props: HashSet<String> = HashSet::new();

    for &fid in &cls.methods {
        if index.static_lambdas.suppressed_helpers.contains(&fid)
            || (!forensic && paired_async.suppressed_bridges.contains(&fid))
        {
            continue;
        }
        let Some(fd) = module.func(fid) else {
            continue;
        };
        if fd.is_external() {
            continue;
        }
        match StaticMethodRole::classify(module, fd, false) {
            StaticMethodRole::StaticInit => {
                cctor_fid = Some(fid);
            }
            StaticMethodRole::Constructor => {
                ctor_fids.push(fid);
            }
            StaticMethodRole::Getter { raw_prop } | StaticMethodRole::Setter { raw_prop } => {
                accessor_raw_props.insert(raw_prop);
                member_fids.push(fid);
            }
            StaticMethodRole::Operator { .. } | StaticMethodRole::Regular { .. } => {
                member_fids.push(fid);
            }
        }
    }
    sort_static_overload_fids(module, &mut ctor_fids, forensic);
    sort_static_overload_fids(module, &mut member_fids, forensic);

    let mut static_field_names: HashSet<String> = HashSet::new();
    let mut static_field_rank: HashMap<String, usize> = HashMap::new();
    let mut const_init_static_fields: HashSet<String> = HashSet::new();
    let mut instance_field_names: HashSet<String> = HashSet::new();
    let mut instance_field_rank: HashMap<String, usize> = HashMap::new();
    let mut const_init_instance_fields: HashSet<String> = HashSet::new();
    let mut instance_field_undef_policy: HashMap<String, CtorFieldUndefPolicy> = HashMap::new();
    for (fi, f) in cls.fields.iter().enumerate() {
        if f.is_external() {
            continue;
        }
        let Ok(fi_u32) = u32::try_from(fi) else {
            continue;
        };
        let field_id = FieldId::new(fi_u32);
        let raw_ir_fld = sym_str(module, f.name);
        if let Some(raw_prop) = raw_ir_fld.strip_prefix("%%property-")
            && !raw_prop.is_empty()
            && accessor_raw_props.contains(raw_prop)
            && !direct_fields.contains(&(cid, field_id))
        {
            continue;
        }
        let fname = resolve_emitted_static_field_ident(em, cid, field_id, f.name, false);
        if f.modifiers.contains(Modifiers::STATIC) {
            let rank = static_field_rank.len();
            static_field_rank.entry(fname.clone()).or_insert(rank);
            if f.initial_value.is_some() {
                const_init_static_fields.insert(fname.clone());
            }
            static_field_names.insert(fname);
        } else {
            let rank = instance_field_rank.len();
            instance_field_rank.entry(fname.clone()).or_insert(rank);
            if f.initial_value.is_some() {
                const_init_instance_fields.insert(fname.clone());
            }
            let ty_s = em.format_static_ty(&f.ty);
            let has_header_default_undef = matches!(f.ty, Ty::Static(StaticTy::Reference(_)))
                && index
                    .static_lambdas
                    .optional_undef_fields
                    .contains(&(cid, field_id));
            let allows_undef = has_header_default_undef
                || ty_s == "Any"
                || ty_s == "undefined"
                || ty_s.split(" | ").any(|m| m.trim() == "undefined");
            instance_field_undef_policy.insert(
                fname.clone(),
                CtorFieldUndefPolicy {
                    allows_undef,
                    has_header_default_undef,
                },
            );
            instance_field_names.insert(fname);
        }
    }

    // 1. Hoist leading constant/order-preserving `<cctor>` static field stores;
    //    retain any remaining statements for `static { ... }`.
    let mut hoisted_static_inits: HashMap<String, HoistedFieldInit> = HashMap::new();
    let mut residual_cctor: Option<(FuncId, RecoveredFunc, Vec<SNode>, Option<FuncAnchorCursor>)> =
        None;
    if let Some(cfid) = cctor_fid
        && module.func(cfid).is_some_and(|fd| !fd.is_bodyless())
    {
        em.stats.functions += 1;
        em.stats.class_methods += 1;
        let cctor_non_own_writes = collect_non_own_prop_writes_in_func(em, cid, cfid, true);
        let (rf, mut cbody, mut ccursor) = em.take_func_nodes_and_cursor(cfid, false);
        em.pending_ext_cursor = None;
        strip_trailing_void_return(&mut cbody);
        hoist_cctor_static_field_inits(
            cfid,
            &class_name,
            &static_field_names,
            &const_init_static_fields,
            &static_field_rank,
            &cctor_non_own_writes,
            &mut cbody,
            &mut hoisted_static_inits,
            ccursor.as_mut(),
        );
        if has_executable_snodes(&cbody) {
            residual_cctor = Some((cfid, rf, cbody, ccursor));
        }
    }

    // 2. When `cls` has a single constructor, hoist parameter-independent
    //    constant `this.<field> = <const_expr>;` initializers onto instance fields.
    let mut hoisted_instance_inits: HashMap<String, HoistedFieldInit> = HashMap::new();
    let mut preconsumed_ctor: Option<(
        FuncId,
        RecoveredFunc,
        Vec<SNode>,
        Option<FuncAnchorCursor>,
    )> = None;
    if ctor_fids.len() == 1 {
        let ctor_fid = ctor_fids[0];
        if module.func(ctor_fid).is_some_and(|fd| !fd.is_bodyless()) {
            em.stats.functions += 1;
            em.stats.class_methods += 1;
            let ctor_non_own_writes = collect_non_own_prop_writes_in_func(em, cid, ctor_fid, false);
            let (rf, mut ctor_body, mut ctor_cursor) =
                em.take_func_nodes_and_cursor(ctor_fid, false);
            em.pending_ext_cursor = None;
            strip_trailing_void_return(&mut ctor_body);
            let ctor_param_names: HashSet<String> = rf
                .params
                .get(rf.hidden_params..)
                .unwrap_or(&[])
                .iter()
                .cloned()
                .collect();
            strip_synthetic_ctor_undef_field_inits(
                &instance_field_undef_policy,
                &ctor_non_own_writes,
                &ctor_param_names,
                &mut ctor_body,
                ctor_cursor.as_mut(),
            );
            hoist_ctor_instance_field_inits(
                ctor_fid,
                &rf.params,
                &instance_field_names,
                &const_init_instance_fields,
                &instance_field_rank,
                &ctor_non_own_writes,
                &mut ctor_body,
                &mut hoisted_instance_inits,
                ctor_cursor.as_mut(),
            );
            preconsumed_ctor = Some((ctor_fid, rf, ctor_body, ctor_cursor));
        }
    }

    let mut residual_written_statics: HashSet<String> = HashSet::new();
    if let Some((_, _, ref cbody, _)) = residual_cctor {
        collect_residual_written_class_statics(cbody, &class_name, &mut residual_written_statics);
    }

    // 3. Emit typed fields.
    let mut emitted_instance_fields: HashSet<String> = HashSet::new();
    for (fi, fld) in cls.fields.iter().enumerate() {
        if fld.is_external() {
            continue;
        }
        let Ok(fi_u32) = u32::try_from(fi) else {
            continue;
        };
        let field_id = FieldId::new(fi_u32);
        let raw_ir_fld = sym_str(module, fld.name);
        if let Some(raw_prop) = raw_ir_fld.strip_prefix("%%property-")
            && !raw_prop.is_empty()
            && accessor_raw_props.contains(raw_prop)
            && !direct_fields.contains(&(cid, field_id))
        {
            continue;
        }
        let emitted_fname = resolve_emitted_static_field_ident(em, cid, field_id, fld.name, false);
        if !fld.modifiers.contains(Modifiers::STATIC) {
            emitted_instance_fields.insert(emitted_fname.clone());
        }
        emit_static_class_field(
            em,
            index,
            cid,
            field_id,
            fld,
            &emitted_fname,
            &mut hoisted_static_inits,
            &mut hoisted_instance_inits,
            &residual_written_statics,
            forensic,
            "  ",
            out,
        );
    }

    // 4. Emit `static { ... }` when `<cctor>` had non-trivial initialization statements.
    if let Some((cfid, rf, cbody, ccursor)) = residual_cctor {
        let hdr_start = out.len();
        out.push_str("  static {\n");
        em.record_anchor_in_buf(
            out,
            hdr_start,
            out.len(),
            AnchorTarget::Function(cfid),
            AnchorPrecision::FunctionHeader,
            true,
        );
        em.emit_prepared_static_body_with_cursor(cfid, &rf, &cbody, ccursor, 2, out);
        out.push_str("  }\n");
    }

    // 5. Emit constructors (`constructor(...) { ... }`).
    if let Some((ctor_fid, rf, ctor_body, ctor_cursor)) = preconsumed_ctor {
        if !should_omit_default_empty_ctor(module, cls, ctor_fid, &ctor_body)
            && let Some(fd) = module.func(ctor_fid)
        {
            emit_static_class_method_with_body(
                em,
                fd,
                ctor_fid,
                None,
                &rf,
                &ctor_body,
                ctor_cursor,
                "  ",
                1,
                out,
            );
        }
    } else {
        for ctor_fid in ctor_fids {
            let Some(fd) = module.func(ctor_fid) else {
                continue;
            };
            em.stats.functions += 1;
            em.stats.class_methods += 1;
            if fd.is_bodyless() {
                emit_static_bodyless_member(em, fd, ctor_fid, None, "  ", false, out);
            } else {
                let ctor_non_own_writes =
                    collect_non_own_prop_writes_in_func(em, cid, ctor_fid, false);
                let (rf, mut ctor_body, mut ctor_cursor) =
                    em.take_func_nodes_and_cursor(ctor_fid, false);
                em.pending_ext_cursor = None;
                strip_trailing_void_return(&mut ctor_body);
                let ctor_param_names: HashSet<String> = rf
                    .params
                    .get(rf.hidden_params..)
                    .unwrap_or(&[])
                    .iter()
                    .cloned()
                    .collect();
                strip_synthetic_ctor_undef_field_inits(
                    &instance_field_undef_policy,
                    &ctor_non_own_writes,
                    &ctor_param_names,
                    &mut ctor_body,
                    ctor_cursor.as_mut(),
                );
                if !should_omit_default_empty_ctor(module, cls, ctor_fid, &ctor_body) {
                    emit_static_class_method_with_body(
                        em,
                        fd,
                        ctor_fid,
                        None,
                        &rf,
                        &ctor_body,
                        ctor_cursor,
                        "  ",
                        1,
                        out,
                    );
                }
            }
        }
    }

    // 6. Emit getters, setters, and instance/static/abstract/native/async methods.
    for fid in member_fids {
        let Some(fd) = module.func(fid) else {
            continue;
        };
        let vis_override = (!forensic)
            .then(|| paired_async.vis_overrides.get(&fid).copied())
            .flatten();
        if fd.is_bodyless()
            || fd
                .modifiers
                .intersects(Modifiers::ABSTRACT.union(Modifiers::NATIVE))
        {
            em.stats.functions += 1;
            em.stats.class_methods += 1;
            emit_static_bodyless_member(em, fd, fid, vis_override, "  ", false, out);
        } else {
            let (rf, mut body, cursor) = em.take_func_nodes_and_cursor(fid, false);
            em.pending_ext_cursor = None;
            if !forensic
                && !fd.modifiers.contains(Modifiers::STATIC)
                && is_synthetic_field_accessor_bridge(
                    em,
                    cid,
                    fd,
                    fid,
                    &rf,
                    &body,
                    &emitted_instance_fields,
                )
            {
                continue;
            }
            em.stats.functions += 1;
            em.stats.class_methods += 1;
            if is_void_static_func(module, em.index.map(|ix| &ix.static_lambdas), fid) {
                strip_trailing_void_return(&mut body);
            }
            emit_static_class_method_with_body(
                em,
                fd,
                fid,
                vis_override,
                &rf,
                &body,
                cursor,
                "  ",
                1,
                out,
            );
        }
    }

    out.push_str("}\n");
}

fn emit_static_interface(
    em: &mut Emitter<'_>,
    cid: ClassId,
    cls: &ClassData,
    interface_name: &str,
    export_kw: &str,
    out: &mut String,
) {
    let module = em.module;
    let forensic = em.opts.is_forensic();
    let kw = if cls.modifiers.contains(Modifiers::ANNOTATION) {
        "@interface"
    } else {
        "interface"
    };
    let bases: Vec<String> = cls
        .interfaces
        .iter()
        .filter(|&&icid| {
            module
                .class(icid)
                .is_none_or(|icls| sym_str(module, icls.descriptor) != "Lstd/core/Object;")
        })
        .map(|&icid| em.format_static_heritage_class_ty(icid))
        .collect();
    let extends_clause = if bases.is_empty() {
        String::new()
    } else {
        format!(" extends {}", bases.join(", "))
    };

    out.push_str(&format!(
        "{export_kw}{kw} {interface_name}{extends_clause} {{\n"
    ));

    for (fi, fld) in cls.fields.iter().enumerate() {
        if fld.is_external() {
            continue;
        }
        let Ok(fi_u32) = u32::try_from(fi) else {
            continue;
        };
        emit_static_annotations(
            module,
            &fld.annotations,
            em.static_names.as_deref(),
            forensic,
            "  ",
            out,
        );
        let fname =
            resolve_emitted_static_field_ident(em, cid, FieldId::new(fi_u32), fld.name, true);
        let ro = if fld
            .modifiers
            .intersects(Modifiers::READONLY.union(Modifiers::FINAL))
        {
            "readonly "
        } else {
            ""
        };
        let ty_s = em.format_static_ty(&fld.ty);
        if let Some(init_s) = format_field_const_init(module, em.static_names.as_deref(), fld) {
            out.push_str(&format!("  {ro}{fname}: {ty_s} = {init_s};\n"));
        } else {
            out.push_str(&format!("  {ro}{fname}: {ty_s};\n"));
        }
    }

    // Synthesize `<prop>?: <Ty>;` / `readonly <prop>?: <Ty>;` for non-bodyless
    // interface `%%get-<prop>` / `%%set-<prop>` default methods generated by
    // `ets2panda` for optional interface properties (ArkTS 1.2 forbids `{ ... }`
    // bodies on interface getters/setters: `ESY0031`).
    let mut optional_prop_setters: HashSet<String> = HashSet::new();
    let mut suppressed_opt_accessors: HashSet<FuncId> = HashSet::new();
    if !forensic {
        for &fid in &cls.methods {
            if let Some(fd) = module.func(fid)
                && !fd.is_external()
                && !fd.is_bodyless()
                && !fd.modifiers.contains(Modifiers::ABSTRACT)
                && let StaticMethodRole::Setter { raw_prop } =
                    StaticMethodRole::classify(module, fd, false)
            {
                optional_prop_setters.insert(raw_prop);
                suppressed_opt_accessors.insert(fid);
            }
        }
    }

    for &fid in &cls.methods {
        if suppressed_opt_accessors.contains(&fid)
            || (!forensic
                && em.index.is_some_and(|idx| {
                    idx.static_lambdas
                        .suppressed_iface_shadow_methods
                        .contains(&fid)
                }))
        {
            continue;
        }
        let Some(fd) = module.func(fid) else {
            continue;
        };
        if fd.is_external() {
            continue;
        }
        let role = StaticMethodRole::classify(module, fd, false);
        if matches!(
            role,
            StaticMethodRole::StaticInit | StaticMethodRole::Constructor
        ) {
            continue;
        }
        if !forensic
            && !fd.is_bodyless()
            && !fd.modifiers.contains(Modifiers::ABSTRACT)
            && let StaticMethodRole::Getter { raw_prop } = &role
        {
            let p = resolve_emitted_static_func_ident(em, fd, fid, false);
            let ro = if optional_prop_setters.contains(raw_prop) {
                ""
            } else {
                "readonly "
            };
            let ret_ty = fd
                .sig
                .as_ref()
                .and_then(|s| s.return_ty.as_ref())
                .map(|t| em.format_static_ty(t))
                .unwrap_or_else(|| "Any".to_string());
            let clean_ty = ret_ty
                .split(" | ")
                .map(str::trim)
                .filter(|&m| m != "undefined")
                .collect::<Vec<_>>()
                .join(" | ");
            let final_ty = if clean_ty.is_empty() {
                "Any"
            } else {
                clean_ty.as_str()
            };
            out.push_str(&format!("  {ro}{p}?: {final_ty};\n"));
            continue;
        }
        em.stats.functions += 1;
        em.stats.class_methods += 1;
        let is_iface_accessor = matches!(
            role,
            StaticMethodRole::Getter { .. } | StaticMethodRole::Setter { .. }
        );
        if is_iface_accessor || fd.is_bodyless() || fd.modifiers.contains(Modifiers::ABSTRACT) {
            emit_static_bodyless_member(em, fd, fid, None, "  ", true, out);
        } else {
            let (rf, mut body, cursor) = em.take_func_nodes_and_cursor(fid, false);
            em.pending_ext_cursor = None;
            if is_void_static_func(module, em.index.map(|ix| &ix.static_lambdas), fid) {
                strip_trailing_void_return(&mut body);
            }
            emit_static_class_method_with_body(em, fd, fid, None, &rf, &body, cursor, "  ", 1, out);
        }
    }

    out.push_str("}\n");
}

fn collect_residual_written_globals(nodes: &[SNode], out: &mut HashSet<String>) {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        match l {
                            Leaf::Raw(Stmt::GlobalStore { name, .. }) => {
                                out.insert(name.clone());
                            }
                            Leaf::Assign { target, .. } => {
                                out.insert(target.clone());
                            }
                            _ => {}
                        }
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { body, .. }
                | SNode::DoWhile { body, .. }
                | SNode::Block(body)
                | SNode::Labeled { body, .. }
                | SNode::ForOf { body, .. }
                | SNode::ForIn { body, .. } => stack.push(body),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(fin) = finally {
                        stack.push(fin);
                    }
                    for c in catches {
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases {
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
}

fn collect_residual_written_class_statics(
    nodes: &[SNode],
    class_name: &str,
    out: &mut HashSet<String>,
) {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        match l {
                            Leaf::Raw(Stmt::StoreProp {
                                object: Expr::Ident(owner),
                                name,
                                ..
                            }) if owner == class_name || owner == "this" => {
                                out.insert(name.clone());
                            }
                            Leaf::Raw(Stmt::GlobalStore { name, .. }) => {
                                out.insert(name.clone());
                            }
                            Leaf::Assign { target, .. } => {
                                out.insert(target.clone());
                            }
                            _ => {}
                        }
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { body, .. }
                | SNode::DoWhile { body, .. }
                | SNode::Block(body)
                | SNode::Labeled { body, .. }
                | SNode::ForOf { body, .. }
                | SNode::ForIn { body, .. } => stack.push(body),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(fin) = finally {
                        stack.push(fin);
                    }
                    for c in catches {
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases {
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "class field emitter threads Emitter, owner ids, nullability index, hoisted inits, forensic flag, and output buffer"
)]
fn emit_static_class_field(
    em: &mut Emitter<'_>,
    index: &DecompileIndex,
    cid: ClassId,
    field_id: FieldId,
    fld: &FieldData,
    raw_fname: &str,
    hoisted_static_inits: &mut HashMap<String, HoistedFieldInit>,
    hoisted_instance_inits: &mut HashMap<String, HoistedFieldInit>,
    residual_written_statics: &HashSet<String>,
    forensic: bool,
    pad: &str,
    out: &mut String,
) {
    let module = em.module;
    emit_static_annotations(
        module,
        &fld.annotations,
        em.static_names.as_deref(),
        forensic,
        pad,
        out,
    );
    let fname = sanitize_static_field_name(raw_fname);
    let vis = if fld.modifiers.contains(Modifiers::PRIVATE) {
        "private "
    } else if fld.modifiers.contains(Modifiers::PROTECTED) {
        "protected "
    } else {
        ""
    };
    let is_static = fld.modifiers.contains(Modifiers::STATIC);
    let static_kw = if is_static { "static " } else { "" };
    let mut const_init_opt = format_field_const_init(module, em.static_names.as_deref(), fld);
    let mut hoisted_init_opt = if const_init_opt.is_none() {
        if is_static {
            hoisted_static_inits.remove(&fname)
        } else {
            hoisted_instance_inits.remove(&fname)
        }
    } else {
        None
    };
    let ro_kw = if fld
        .modifiers
        .intersects(Modifiers::READONLY.union(Modifiers::FINAL))
        && (!is_static
            || ((const_init_opt.is_some() || hoisted_init_opt.is_some())
                && !residual_written_statics.contains(&fname)))
    {
        "readonly "
    } else {
        ""
    };
    let uninit_instance_field = index
        .static_lambdas
        .optional_undef_fields
        .contains(&(cid, field_id));
    let is_ref = matches!(fld.ty, Ty::Static(StaticTy::Reference(_)));
    let formatted_fld_ty = if !forensic && is_static {
        index.static_lambdas.format_refined_static_field_ty(
            module,
            em.static_names.as_deref(),
            cid,
            field_id,
        )
    } else {
        None
    }
    .unwrap_or_else(|| em.format_static_ty(&fld.ty));
    if const_init_opt.is_none() && hoisted_init_opt.is_none() && uninit_instance_field {
        if is_ref {
            const_init_opt = Some("undefined".to_string());
        } else {
            const_init_opt = default_static_init_for_ty(&formatted_fld_ty, false);
        }
    }
    let init_is_null = const_init_opt.as_deref() == Some("null")
        || hoisted_init_opt
            .as_ref()
            .is_some_and(|h| matches!(h.expr, Expr::Lit(crate::expr::Lit::Null)));
    let init_is_undef = const_init_opt.as_deref() == Some("undefined")
        || hoisted_init_opt
            .as_ref()
            .is_some_and(|h| matches!(h.expr, Expr::Lit(crate::expr::Lit::Undefined)));
    let add_null = index
        .static_lambdas
        .nullable_fields
        .contains(&(cid, field_id))
        || init_is_null;
    let add_undef = uninit_instance_field || init_is_undef;
    let ty_s = widen_static_ty_nullability(formatted_fld_ty, is_ref, add_undef, add_null);
    let definite_assign = !forensic
        && !is_static
        && const_init_opt.is_none()
        && hoisted_init_opt.is_none()
        && !uninit_instance_field
        && !add_null
        && !add_undef
        && is_ref
        && index
            .static_lambdas
            .definite_assign_fields
            .contains(&(cid, field_id))
        && ty_s != "Any"
        && !crate::static_folds::split_top_level_union_arms(&ty_s)
            .iter()
            .any(|&a| a == "undefined" || a == "null");
    if let Some(ref mut hinit) = hoisted_init_opt {
        let decl_start = out.len();
        out.push_str(&format!("{pad}{vis}{static_kw}{ro_kw}{fname}: {ty_s} = "));
        em.emit_hoisted_static_init_expr(hinit, decl_start, out);
    } else if let Some(init_s) = const_init_opt {
        out.push_str(&format!(
            "{pad}{vis}{static_kw}{ro_kw}{fname}: {ty_s} = {init_s};\n"
        ));
    } else if definite_assign {
        out.push_str(&format!("{pad}{vis}{static_kw}{ro_kw}{fname}!: {ty_s};\n"));
    } else {
        out.push_str(&format!("{pad}{vis}{static_kw}{ro_kw}{fname}: {ty_s};\n"));
    }
}

fn format_field_const_init(
    module: &Module,
    static_names: Option<&StaticNameTable>,
    fld: &FieldData,
) -> Option<String> {
    let cid = fld.initial_value?;
    if let Some(enum_formatted) =
        format_expected_static_enum_const(module, static_names, &fld.ty, cid)
    {
        return Some(enum_formatted);
    }
    if matches!(fld.ty, Ty::Static(StaticTy::U1))
        && let Some(lit) = lit_of_static(module, cid)
    {
        match lit {
            Lit::Bool(b) => return Some(if b { "true" } else { "false" }.to_string()),
            Lit::Int64(n) => return Some(if n != 0 { "true" } else { "false" }.to_string()),
            Lit::UInt64(n) => return Some(if n != 0 { "true" } else { "false" }.to_string()),
            Lit::Number(bits) => {
                let v = f64::from_bits(bits);
                return Some(if v != 0.0 { "true" } else { "false" }.to_string());
            }
            _ => {}
        }
    }
    if matches!(fld.ty, Ty::Static(StaticTy::U16))
        && let Some(lit) = lit_of_static(module, cid)
    {
        match lit {
            Lit::Int64(n) => return Some(format!("({n}).toChar()")),
            Lit::UInt64(n) => return Some(format!("({n}).toChar()")),
            Lit::Number(bits) => {
                let v = f64::from_bits(bits);
                if v.is_finite() {
                    return Some(format!("({}).toChar()", v as i64));
                }
            }
            _ => {}
        }
    }
    crate::consts::render_const_static(module, cid)
}

fn format_static_member_header(
    em: &Emitter<'_>,
    fd: &FunctionData,
    fid: FuncId,
    vis_override: Option<Modifiers>,
    rf: &RecoveredFunc,
    in_interface: bool,
) -> String {
    let module = em.module;
    let role = StaticMethodRole::classify(module, fd, false);
    let eff_mods = vis_override.unwrap_or(fd.modifiers);
    let vis = if in_interface {
        ""
    } else if eff_mods.contains(Modifiers::PRIVATE) {
        "private "
    } else if eff_mods.contains(Modifiers::PROTECTED) {
        "protected "
    } else {
        ""
    };
    let is_ctor = role == StaticMethodRole::Constructor;
    let static_kw = if !is_ctor && fd.modifiers.contains(Modifiers::STATIC) {
        "static "
    } else {
        ""
    };
    let abstract_kw = if !in_interface && fd.modifiers.contains(Modifiers::ABSTRACT) {
        "abstract "
    } else {
        ""
    };
    let native_kw = if !in_interface && fd.modifiers.contains(Modifiers::NATIVE) {
        "native "
    } else {
        ""
    };

    let EmittedParamsRet {
        params,
        ret_annotation: ret,
    } = em.format_static_params_ret(rf);

    if is_ctor {
        return format!("{vis}constructor({params})");
    }
    if matches!(role, StaticMethodRole::Getter { .. }) {
        let p = resolve_emitted_static_func_ident(em, fd, fid, false);
        return format!("{vis}{static_kw}{abstract_kw}{native_kw}get {p}({params}){ret}");
    }
    if matches!(role, StaticMethodRole::Setter { .. }) {
        let p = resolve_emitted_static_func_ident(em, fd, fid, false);
        return format!("{vis}{static_kw}{abstract_kw}{native_kw}set {p}({params})");
    }

    let is_async = matches!(rf.kind, FunctionKind::Async | FunctionKind::AsyncArrow)
        || is_static_async_func_with_reg(module, em.index.map(|ix| &ix.static_lambdas), fid);
    let async_kw = if is_async { "async " } else { "" };
    let clean_name = resolve_emitted_static_func_ident(em, fd, fid, false);
    format!("{vis}{static_kw}{abstract_kw}{native_kw}{async_kw}{clean_name}({params}){ret}")
}

fn emit_static_bodyless_member(
    em: &mut Emitter<'_>,
    fd: &FunctionData,
    fid: FuncId,
    vis_override: Option<Modifiers>,
    pad: &str,
    in_interface: bool,
    out: &mut String,
) {
    emit_static_annotations(
        em.module,
        &fd.annotations,
        em.static_names.as_deref(),
        em.opts.is_forensic(),
        pad,
        out,
    );
    let (rf, _) = crate::recover::recover_func_ex_with_static_names(
        em.module,
        fid,
        em.index,
        em.opts.active_overlay(),
        em.static_names.as_deref(),
        None,
        false,
    );
    let header = format_static_member_header(em, fd, fid, vis_override, &rf, in_interface);
    let hdr_start = out.len();
    out.push_str(&format!("{pad}{header};\n"));
    em.record_anchor_in_buf(
        out,
        hdr_start,
        out.len(),
        AnchorTarget::Function(fid),
        AnchorPrecision::FunctionHeader,
        true,
    );
}

#[allow(
    clippy::too_many_arguments,
    reason = "class method emitter threads function metadata, visibility override, recovered params, structured body, cursor, and indentation"
)]
fn emit_static_class_method_with_body(
    em: &mut Emitter<'_>,
    fd: &FunctionData,
    fid: FuncId,
    vis_override: Option<Modifiers>,
    rf: &RecoveredFunc,
    body: &[SNode],
    cursor: Option<FuncAnchorCursor>,
    pad: &str,
    indent: usize,
    out: &mut String,
) {
    emit_static_annotations(
        em.module,
        &fd.annotations,
        em.static_names.as_deref(),
        em.opts.is_forensic(),
        pad,
        out,
    );
    let header = format_static_member_header(em, fd, fid, vis_override, rf, false);
    let hdr_start = out.len();
    out.push_str(&format!("{pad}{header} {{\n"));
    em.record_anchor_in_buf(
        out,
        hdr_start,
        out.len(),
        AnchorTarget::Function(fid),
        AnchorPrecision::FunctionHeader,
        true,
    );
    em.class_depth += 1;
    em.emit_prepared_static_body_with_cursor(fid, rf, body, cursor, indent + 1, out);
    em.class_depth -= 1;
    out.push_str(&format!("{pad}}}\n"));
}

// ── `ClassRole::Global` (`*ETSGLOBAL;`) Top-Level Emission ───────────────────

fn emit_static_global_class(
    em: &mut Emitter<'_>,
    index: &DecompileIndex,
    cid: ClassId,
    out: &mut String,
) {
    let module = em.module;
    let overlay = em.opts.active_overlay();
    let forensic = em.opts.is_forensic();
    let Some(cls) = module.class(cid) else {
        return;
    };

    let paired_async = collect_paired_async_bridges(module, &cls.methods);

    let mut init_fids: Vec<FuncId> = Vec::new();
    let mut fn_fids: Vec<FuncId> = Vec::new();
    for &fid in &cls.methods {
        if index.static_lambdas.suppressed_helpers.contains(&fid)
            || (!forensic && paired_async.suppressed_bridges.contains(&fid))
        {
            continue;
        }
        let Some(fd) = module.func(fid) else {
            continue;
        };
        if fd.is_external() {
            continue;
        }
        if StaticMethodRole::classify(module, fd, true) == StaticMethodRole::StaticInit {
            init_fids.push(fid);
        } else {
            fn_fids.push(fid);
        }
    }
    sort_static_overload_fids(module, &mut fn_fids, forensic);

    let mut global_field_names: HashSet<String> = HashSet::new();
    let mut const_init_global_fields: HashSet<String> = HashSet::new();
    let mut global_field_emit_rank: HashMap<String, usize> = HashMap::new();
    for (fi, f) in cls.fields.iter().enumerate() {
        if f.is_external() {
            continue;
        }
        let Ok(fi_u32) = u32::try_from(fi) else {
            continue;
        };
        let fname =
            resolve_emitted_static_field_ident(em, cid, FieldId::new(fi_u32), f.name, false);
        let next_rank = global_field_emit_rank.len();
        global_field_emit_rank
            .entry(fname.clone())
            .or_insert(next_rank);
        if f.initial_value.is_some() {
            const_init_global_fields.insert(fname.clone());
        }
        global_field_names.insert(fname);
    }

    let mut hoisted_global_inits: HashMap<String, HoistedFieldInit> = HashMap::new();
    let mut next_hoist_order = 0usize;
    let mut forensic_rank_state: (Option<usize>, bool) = (None, false);
    let mut residual_inits: Vec<(FuncId, RecoveredFunc, Vec<SNode>, Option<FuncAnchorCursor>)> =
        Vec::new();
    for ifid in init_fids {
        if module.func(ifid).is_some_and(|fd| !fd.is_bodyless()) {
            em.stats.functions += 1;
            let (rf, mut ibody, mut icursor) = em.take_func_nodes_and_cursor(ifid, false);
            em.pending_ext_cursor = None;
            strip_trailing_void_return(&mut ibody);
            if residual_inits.is_empty() {
                let non_own_global_writes =
                    collect_non_own_prop_writes_in_func(em, cid, ifid, true);
                hoist_global_field_inits(
                    ifid,
                    forensic,
                    &global_field_names,
                    &const_init_global_fields,
                    &global_field_emit_rank,
                    &non_own_global_writes,
                    &mut ibody,
                    &mut next_hoist_order,
                    &mut forensic_rank_state,
                    &mut hoisted_global_inits,
                    icursor.as_mut(),
                );
            }
            if has_executable_snodes(&ibody) {
                residual_inits.push((ifid, rf, ibody, icursor));
            }
        }
    }

    // 1. Top-level `*ETSGLOBAL;` fields (`[export] let|const name: Ty [= init];`),
    //    emitting un-hoisted fields (`fld.initial_value` compile-time constants and
    //    uninitialized/default-`undefined` globals) before `<cctor>`-hoisted fields
    //    ordered by `<cctor>` hoisted statement execution order (`h.order`), breaking
    //    ties by `FieldId` (`N20`).
    struct OrderedGlobalField<'a> {
        sort_key: (u8, usize, usize),
        field_id: FieldId,
        fld: &'a FieldData,
        fname: String,
    }
    let mut ordered_global_fields: Vec<OrderedGlobalField<'_>> = cls
        .fields
        .iter()
        .enumerate()
        .filter_map(|(fi, fld)| {
            if fld.is_external() {
                return None;
            }
            let fi_u32 = u32::try_from(fi).ok()?;
            let field_id = FieldId::new(fi_u32);
            let fname = resolve_emitted_static_field_ident(em, cid, field_id, fld.name, false);
            let sort_key = match hoisted_global_inits.get(&fname) {
                Some(h) => (1u8, h.order, field_id.index()),
                None => (0u8, 0usize, field_id.index()),
            };
            Some(OrderedGlobalField {
                sort_key,
                field_id,
                fld,
                fname,
            })
        })
        .collect();
    if !forensic {
        ordered_global_fields.sort_unstable_by_key(|entry| entry.sort_key);
    }

    let mut residual_written_globals: HashSet<String> = HashSet::new();
    for (_, _, ibody, _) in &residual_inits {
        collect_residual_written_globals(ibody, &mut residual_written_globals);
    }

    let mut emitted_any_field = false;
    for OrderedGlobalField {
        field_id,
        fld,
        fname,
        ..
    } in ordered_global_fields
    {
        emit_static_annotations(
            module,
            &fld.annotations,
            em.static_names.as_deref(),
            forensic,
            "",
            out,
        );
        let export_kw = if fld.modifiers.contains(Modifiers::PUBLIC) {
            "export "
        } else {
            ""
        };
        let mut const_init_opt = format_field_const_init(module, em.static_names.as_deref(), fld);
        let mut hoisted_init_opt = if const_init_opt.is_none() {
            hoisted_global_inits.remove(&fname)
        } else {
            None
        };
        let opt_undef_global = index
            .static_lambdas
            .optional_undef_fields
            .contains(&(cid, field_id));
        let is_ref = matches!(fld.ty, Ty::Static(StaticTy::Reference(_)));
        if const_init_opt.is_none() && hoisted_init_opt.is_none() && opt_undef_global && is_ref {
            const_init_opt = Some("undefined".to_string());
        }
        let decl_kw = if fld
            .modifiers
            .intersects(Modifiers::READONLY.union(Modifiers::FINAL))
            && (const_init_opt.is_some() || hoisted_init_opt.is_some())
            && !residual_written_globals.contains(&fname)
        {
            "const"
        } else {
            "let"
        };
        let init_is_null = const_init_opt.as_deref() == Some("null")
            || hoisted_init_opt
                .as_ref()
                .is_some_and(|h| matches!(h.expr, Expr::Lit(crate::expr::Lit::Null)));
        let init_is_undef = const_init_opt.as_deref() == Some("undefined")
            || hoisted_init_opt
                .as_ref()
                .is_some_and(|h| matches!(h.expr, Expr::Lit(crate::expr::Lit::Undefined)));
        let add_null = index
            .static_lambdas
            .nullable_fields
            .contains(&(cid, field_id))
            || init_is_null;
        let add_undef = opt_undef_global || init_is_undef;
        let base_fld_ty = if !forensic {
            index.static_lambdas.format_refined_static_field_ty(
                module,
                em.static_names.as_deref(),
                cid,
                field_id,
            )
        } else {
            None
        }
        .unwrap_or_else(|| em.format_static_ty(&fld.ty));
        let ty_s = widen_static_ty_nullability(base_fld_ty, is_ref, add_undef, add_null);
        if let Some(ref mut hinit) = hoisted_init_opt {
            let decl_start = out.len();
            out.push_str(&format!("{export_kw}{decl_kw} {fname}: {ty_s} = "));
            em.emit_hoisted_static_init_expr(hinit, decl_start, out);
        } else if let Some(init_s) = const_init_opt {
            out.push_str(&format!(
                "{export_kw}{decl_kw} {fname}: {ty_s} = {init_s};\n"
            ));
        } else {
            out.push_str(&format!("{export_kw}{decl_kw} {fname}: {ty_s};\n"));
        }
        emitted_any_field = true;
    }

    // 2. Top-level functions and global accessors (`get` / `set` / `function`).
    for (idx_fn, fid) in fn_fids.into_iter().enumerate() {
        let Some(fd) = module.func(fid) else {
            continue;
        };
        if emitted_any_field || idx_fn > 0 {
            out.push('\n');
        }
        em.stats.functions += 1;
        emit_static_annotations(
            module,
            &fd.annotations,
            em.static_names.as_deref(),
            forensic,
            "",
            out,
        );
        let eff_mods = (!forensic)
            .then(|| paired_async.vis_overrides.get(&fid).copied())
            .flatten()
            .unwrap_or(fd.modifiers);

        if fd.is_bodyless() || fd.modifiers.contains(Modifiers::NATIVE) {
            let (rf, _) = crate::recover::recover_func_ex_with_static_names(
                module,
                fid,
                em.index,
                overlay,
                em.static_names.as_deref(),
                None,
                false,
            );
            let header = format_static_global_callable_header(em, fd, fid, eff_mods, &rf);
            let hdr_start = out.len();
            out.push_str(&format!("{header};\n"));
            em.record_anchor_in_buf(
                out,
                hdr_start,
                out.len(),
                AnchorTarget::Function(fid),
                AnchorPrecision::FunctionHeader,
                true,
            );
        } else {
            let (rf, mut body, cursor) = em.take_func_nodes_and_cursor(fid, false);
            em.pending_ext_cursor = None;
            let is_async = matches!(rf.kind, FunctionKind::Async | FunctionKind::AsyncArrow)
                || is_static_async_func_with_reg(
                    module,
                    em.index.map(|ix| &ix.static_lambdas),
                    fid,
                );
            if !is_async && is_void_static_func(module, em.index.map(|ix| &ix.static_lambdas), fid)
            {
                strip_trailing_void_return(&mut body);
            }
            let header = format_static_global_callable_header(em, fd, fid, eff_mods, &rf);
            let hdr_start = out.len();
            out.push_str(&format!("{header} {{\n"));
            em.record_anchor_in_buf(
                out,
                hdr_start,
                out.len(),
                AnchorTarget::Function(fid),
                AnchorPrecision::FunctionHeader,
                true,
            );
            em.emit_prepared_static_body_with_cursor(fid, &rf, &body, cursor, 1, out);
            out.push_str("}\n");
        }
    }

    // 3. Residual top-level `FuncRole::ModuleInit` (`<cctor>`) statements.
    for (ifid, rf, ibody, icursor) in residual_inits {
        if em.try_emit_extension_module_init(ifid, out) {
            em.pending_ext_cursor = None;
            continue;
        }
        if !out.is_empty() && !out.ends_with("\n\n") {
            out.push('\n');
        }
        em.emit_prepared_static_body_with_cursor(ifid, &rf, &ibody, icursor, 0, out);
    }
}

fn format_static_global_callable_header(
    em: &Emitter<'_>,
    fd: &FunctionData,
    fid: FuncId,
    eff_mods: Modifiers,
    rf: &RecoveredFunc,
) -> String {
    let export_kw = if eff_mods.contains(Modifiers::PUBLIC) {
        "export "
    } else {
        ""
    };
    let native_kw = if fd.modifiers.contains(Modifiers::NATIVE) {
        "native "
    } else {
        ""
    };
    let fn_name = resolve_emitted_static_func_ident(em, fd, fid, true);
    let EmittedParamsRet {
        params,
        ret_annotation: ret,
    } = em.format_static_params_ret(rf);
    match StaticMethodRole::classify(em.module, fd, true) {
        StaticMethodRole::Getter { .. } => {
            format!("{export_kw}{native_kw}get {fn_name}({params}){ret}")
        }
        StaticMethodRole::Setter { .. } => {
            format!("{export_kw}{native_kw}set {fn_name}({params})")
        }
        _ => {
            let is_async = matches!(rf.kind, FunctionKind::Async | FunctionKind::AsyncArrow)
                || is_static_async_func_with_reg(
                    em.module,
                    em.index.map(|ix| &ix.static_lambdas),
                    fid,
                );
            let async_kw = if is_async { "async " } else { "" };
            format!("{export_kw}{async_kw}{native_kw}function {fn_name}({params}){ret}")
        }
    }
}

// ── Field Initializer Hoisting & Constructor Helpers ─────────────────────────

fn collect_non_own_prop_writes_in_func(
    em: &Emitter<'_>,
    cid: ClassId,
    func_id: FuncId,
    want_static: bool,
) -> HashSet<String> {
    let mut out = HashSet::new();
    let module = em.module;
    let Some(fd) = module.func(func_id) else {
        return out;
    };
    let overlay = em.opts.symbol_overlay.as_deref();
    let insert_prop_variants = |out: &mut HashSet<String>, owner_cid: ClassId, raw_prop: &str| {
        let clean_raw = sanitize_static_field_name(raw_prop);
        if !clean_raw.is_empty() {
            out.insert(clean_raw);
        }
        let resolved = crate::names::resolve_prop_str(overlay, owner_cid, raw_prop);
        let clean_res = sanitize_static_field_name(&resolved);
        if !clean_res.is_empty() {
            out.insert(clean_res);
        }
    };
    for &bid in &fd.blocks {
        let Some(bl) = module.block(bid) else {
            continue;
        };
        for &iid in &bl.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::StoreField { class, field, .. } if want_static || *class != cid => {
                    if let Some(f) = module
                        .class(*class)
                        .and_then(|c| c.fields.get(field.index()))
                    {
                        let fname =
                            resolve_emitted_static_field_ident(em, *class, *field, f.name, false);
                        out.insert(fname);
                        let raw = sym_str(module, f.name);
                        let peeled = raw.strip_prefix("%%property-").unwrap_or(&raw);
                        insert_prop_variants(&mut out, *class, peeled);
                    }
                }
                Op::StoreStaticField { class, field, .. } if !want_static || *class != cid => {
                    if let Some(f) = module
                        .class(*class)
                        .and_then(|c| c.fields.get(field.index()))
                    {
                        let fname =
                            resolve_emitted_static_field_ident(em, *class, *field, f.name, false);
                        out.insert(fname);
                        let raw = sym_str(module, f.name);
                        let peeled = raw.strip_prefix("%%property-").unwrap_or(&raw);
                        insert_prop_variants(&mut out, *class, peeled);
                    }
                }
                Op::EtsStoreByName { field, .. } => {
                    let raw = sym_str(module, *field);
                    let peeled = raw.strip_prefix("%%property-").unwrap_or(&raw);
                    insert_prop_variants(&mut out, cid, peeled);
                }
                Op::StoreProp { name, .. } | Op::StoreOwnPropName { name, .. } => {
                    let raw = sym_str(module, *name);
                    insert_prop_variants(&mut out, cid, &raw);
                }
                Op::StoreGlobal { name, .. }
                | Op::StoreGlobalRecord { name, .. }
                | Op::TryStoreGlobal { name, .. } => {
                    let raw = sym_str(module, *name);
                    insert_prop_variants(&mut out, cid, &raw);
                    out.insert(raw);
                }
                Op::CallVirt { callee, .. } | Op::CallStatic { callee, .. } => {
                    if let Some(cfd) = module.func(*callee) {
                        let is_glob = is_static_global_class(module, cfd.class_id);
                        if let StaticMethodRole::Setter { raw_prop } =
                            StaticMethodRole::classify(module, cfd, is_glob)
                        {
                            let emitted =
                                resolve_emitted_static_func_ident(em, cfd, *callee, is_glob);
                            out.insert(emitted);
                            insert_prop_variants(&mut out, cfd.class_id, &raw_prop);
                            insert_prop_variants(&mut out, cid, &raw_prop);
                        }
                    }
                }
                Op::EtsCallByName { method, .. } => {
                    let raw = sym_str(module, *method);
                    if let Some(raw_prop) = raw.strip_prefix("%%set-")
                        && !raw_prop.is_empty()
                    {
                        insert_prop_variants(&mut out, cid, raw_prop);
                    }
                }
                _ => {}
            }
        }
    }
    out
}

fn is_synthetic_field_accessor_bridge(
    em: &Emitter<'_>,
    cid: ClassId,
    fd: &FunctionData,
    fid: FuncId,
    rf: &RecoveredFunc,
    body: &[SNode],
    emitted_instance_fields: &HashSet<String>,
) -> bool {
    match StaticMethodRole::classify(em.module, fd, false) {
        StaticMethodRole::Getter { .. } => {
            let fname = resolve_emitted_static_func_ident(em, fd, fid, false);
            if !emitted_instance_fields.contains(&fname) {
                return false;
            }
            matches!(
                body,
                [SNode::Stmts(leaves)]
                    if matches!(
                        leaves.as_slice(),
                        [Leaf::Raw(Stmt::Return(Some(Expr::PropName { object, name, .. })))]
                            if matches!(object.as_ref(), Expr::Ident(id) if id == "this")
                                && name == &fname
                    )
            )
        }
        StaticMethodRole::Setter { .. } => {
            let fname = resolve_emitted_static_func_ident(em, fd, fid, false);
            if !emitted_instance_fields.contains(&fname) {
                return false;
            }
            let non_own_writes = collect_non_own_prop_writes_in_func(em, cid, fid, false);
            if non_own_writes.contains(&fname) {
                return false;
            }
            let param_name = rf.params.get(rf.hidden_params).map(String::as_str);
            matches!(
                body,
                [SNode::Stmts(leaves)]
                    if matches!(
                        leaves.as_slice(),
                        [
                            Leaf::Raw(Stmt::StoreProp {
                                object,
                                name,
                                value,
                                own: false,
                                ..
                            }),
                            Leaf::Raw(Stmt::Return(None)),
                        ]
                        | [Leaf::Raw(Stmt::StoreProp {
                            object,
                            name,
                            value,
                            own: false,
                            ..
                        })]
                            if matches!(object, Expr::Ident(id) if id == "this")
                                && name == &fname
                                && matches!(value, Expr::Ident(v) if param_name == Some(v.as_str()))
                    )
            )
        }
        _ => false,
    }
}

fn is_void_static_func(
    module: &Module,
    reg: Option<&crate::static_folds::StaticLambdaRegistry>,
    func_id: FuncId,
) -> bool {
    let Some(fd) = module.func(func_id) else {
        return false;
    };
    let is_glob = is_static_global_class(module, fd.class_id);
    if matches!(
        StaticMethodRole::classify(module, fd, is_glob),
        StaticMethodRole::StaticInit
            | StaticMethodRole::Constructor
            | StaticMethodRole::Setter { .. }
    ) {
        return true;
    }
    if is_static_async_func_with_reg(module, reg, func_id) {
        return false;
    }
    match fd.sig.as_ref().and_then(|s| s.return_ty.as_ref()) {
        Some(rty) => crate::static_folds::format_static_ty_for_reg(module, reg, rty) == "void",
        None => infer_unannotated_return_static_ty(module, None, func_id) == "void",
    }
}

fn strip_trailing_void_return(body: &mut Vec<SNode>) {
    if let Some(SNode::Stmts(leaves)) = body.last_mut() {
        let last_non_elided = leaves
            .iter()
            .rposition(|l| !matches!(l, Leaf::Raw(Stmt::Elided { .. })));
        if let Some(pos) = last_non_elided
            && matches!(leaves[pos], Leaf::Raw(Stmt::Return(None)))
        {
            leaves.remove(pos);
        }
        if leaves.is_empty() {
            body.pop();
        }
    }
}

fn has_executable_snodes(body: &[SNode]) -> bool {
    for n in body {
        match n {
            SNode::Stmts(leaves) => {
                if leaves
                    .iter()
                    .any(|l| !matches!(l, Leaf::Raw(Stmt::Elided { .. })))
                {
                    return true;
                }
            }
            _ => return true,
        }
    }
    false
}

struct HoistedFieldInit {
    func_id: FuncId,
    order: usize,
    expr: Expr,
    stmt_orig: Option<crate::anchor::TrackedOrigin>,
    cursor: Option<FuncAnchorCursor>,
}

/// Whether evaluating `e` is closed, pure, and non-trapping (zero function calls,
/// zero variable/property reads, zero runtime casts or trapping divisions), so its
/// evaluation order commutes with all other pure field initializers.
fn is_order_invariant_hoist_expr(e: &Expr) -> bool {
    use crate::expr::Lit;
    use erek_ir::op::{BinOp, CmpOp, UnOp};
    let mut stack = vec![e];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Lit(_) => {}
            Expr::Closure { captures, .. } => {
                for (_, cap_e) in captures {
                    stack.push(cap_e);
                }
                continue;
            }
            Expr::ArrayBuild { elements } => {
                for el in elements {
                    match el {
                        ArrayElem::Item(item) => stack.push(item),
                        ArrayElem::Spread(_) => return false,
                    }
                }
                continue;
            }
            Expr::Unary {
                op: UnOp::Minus | UnOp::BitNot | UnOp::LogicalNot,
                operand,
            } if matches!(operand.as_ref(), Expr::Lit(_)) => {}
            Expr::Binary { op, left, right }
                if !matches!(op, BinOp::Div | BinOp::Mod | BinOp::Exp)
                    && matches!(
                        (left.as_ref(), right.as_ref()),
                        (
                            Expr::Lit(Lit::Int64(_) | Lit::UInt64(_) | Lit::Number(_)),
                            Expr::Lit(Lit::Int64(_) | Lit::UInt64(_) | Lit::Number(_))
                        ) | (Expr::Lit(Lit::String(_)), Expr::Lit(Lit::String(_)))
                    ) => {}
            Expr::Compare { op, left, right }
                if !matches!(op, CmpOp::In | CmpOp::InstanceOf)
                    && matches!(
                        (left.as_ref(), right.as_ref()),
                        (Expr::Lit(_), Expr::Lit(_))
                    ) => {}
            _ => return false,
        }
    }
    true
}

/// Whether `e` is a self-contained initializer containing no `this`/`super`
/// references and no local temps.
fn is_hoistable_field_init_expr(e: &Expr) -> bool {
    let mut stack = vec![e];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Lit(_) | Expr::StaticNewArray { .. } => {}
            Expr::Temp { .. }
            | Expr::Fallback { .. }
            | Expr::Await { .. }
            | Expr::Yield { .. }
            | Expr::YieldStar { .. }
            | Expr::EtsAsync { .. } => return false,
            Expr::Ident(id) => {
                if id == "this" || id == "super" {
                    return false;
                }
            }
            Expr::ArrayBuild { elements } => {
                for el in elements {
                    if matches!(el, ArrayElem::Spread(_)) {
                        return false;
                    }
                }
            }
            Expr::Unary { .. }
            | Expr::Binary { .. }
            | Expr::Compare { .. }
            | Expr::Logical { .. }
            | Expr::Conditional { .. }
            | Expr::TypeAs { .. }
            | Expr::NonNull { .. }
            | Expr::PropName { .. }
            | Expr::PropIndex { .. }
            | Expr::Call { .. }
            | Expr::Closure { .. } => {}
            _ => return false,
        }
        stack.extend(expr_children(cur));
    }
    true
}

#[expect(
    clippy::too_many_arguments,
    reason = "class <cctor> hoister enforces initial_value precedence, field emission rank monotonicity, and subcursor extraction"
)]
fn hoist_cctor_static_field_inits(
    func_id: FuncId,
    class_name: &str,
    static_fields: &HashSet<String>,
    const_init_fields: &HashSet<String>,
    field_emit_rank: &HashMap<String, usize>,
    non_own_prop_writes: &HashSet<String>,
    body: &mut Vec<SNode>,
    hoisted: &mut HashMap<String, HoistedFieldInit>,
    cursor: Option<&mut FuncAnchorCursor>,
) {
    use crate::anchor::PrefixLeafAction;
    let Some(SNode::Stmts(leaves)) = body.first_mut() else {
        return;
    };
    let mut actions: Vec<PrefixLeafAction> = Vec::new();
    let mut hoisted_candidates: Vec<(String, usize, Expr)> = Vec::new();
    let mut seen_candidates: HashSet<String> = HashSet::new();
    let mut max_hoisted_rank: Option<usize> = None;
    let mut saw_non_invariant_hoist = false;
    for leaf in leaves.iter() {
        match leaf {
            Leaf::Raw(Stmt::Elided { .. }) => {
                actions.push(PrefixLeafAction::Keep);
            }
            Leaf::Raw(Stmt::StoreProp {
                object: Expr::Ident(owner),
                name,
                value,
                own: false,
                ..
            }) if owner == class_name
                && static_fields.contains(name)
                && !const_init_fields.contains(name)
                && !non_own_prop_writes.contains(name)
                && !hoisted.contains_key(name)
                && !seen_candidates.contains(name)
                && is_hoistable_field_init_expr(value) =>
            {
                let Some(&rank) = field_emit_rank.get(name) else {
                    break;
                };
                let invariant = is_order_invariant_hoist_expr(value);
                if !invariant || saw_non_invariant_hoist {
                    if max_hoisted_rank.is_some_and(|m| rank <= m) {
                        break;
                    }
                    saw_non_invariant_hoist = true;
                }
                max_hoisted_rank = Some(max_hoisted_rank.map_or(rank, |m| m.max(rank)));
                seen_candidates.insert(name.clone());
                let ord = hoisted_candidates.len();
                hoisted_candidates.push((name.clone(), ord, value.clone()));
                actions.push(PrefixLeafAction::ExtractStoreRhs);
            }
            _ => break,
        }
    }
    let prefix_len = actions.len();
    if !hoisted_candidates.is_empty() {
        let mut extracted = cursor
            .map(|cur| cur.filter_and_extract_prefix_leaves(&leaves[..prefix_len], &actions))
            .unwrap_or_default()
            .into_iter();
        for (field_name, order, expr) in hoisted_candidates {
            let (stmt_orig, sub_cur) = match extracted.next() {
                Some((so, sc)) => (so, Some(sc)),
                None => (None, None),
            };
            hoisted.insert(
                field_name,
                HoistedFieldInit {
                    func_id,
                    order,
                    expr,
                    stmt_orig,
                    cursor: sub_cur,
                },
            );
        }
        let mut idx = 0usize;
        leaves.retain(|_| {
            let keep = idx >= prefix_len || actions[idx] == PrefixLeafAction::Keep;
            idx += 1;
            keep
        });
        if leaves.is_empty() {
            body.remove(0);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "global <cctor> hoister enforces initial_value precedence, forensic rank monotonicity, sequential hoist order, and subcursor extraction"
)]
fn hoist_global_field_inits(
    func_id: FuncId,
    forensic: bool,
    global_fields: &HashSet<String>,
    const_init_fields: &HashSet<String>,
    field_emit_rank: &HashMap<String, usize>,
    non_own_global_writes: &HashSet<String>,
    body: &mut Vec<SNode>,
    next_hoist_order: &mut usize,
    forensic_rank_state: &mut (Option<usize>, bool),
    hoisted: &mut HashMap<String, HoistedFieldInit>,
    cursor: Option<&mut FuncAnchorCursor>,
) {
    use crate::anchor::PrefixLeafAction;
    let Some(SNode::Stmts(leaves)) = body.first_mut() else {
        return;
    };
    let mut actions: Vec<PrefixLeafAction> = Vec::new();
    let mut hoisted_candidates: Vec<(String, usize, Expr)> = Vec::new();
    let mut seen_candidates: HashSet<String> = HashSet::new();
    let (max_hoisted_rank, saw_non_invariant_hoist) = forensic_rank_state;
    for leaf in leaves.iter() {
        match leaf {
            Leaf::Raw(Stmt::Elided { .. }) => {
                actions.push(PrefixLeafAction::Keep);
            }
            Leaf::Raw(Stmt::GlobalStore { name, value, .. })
                if global_fields.contains(name)
                    && !const_init_fields.contains(name)
                    && !non_own_global_writes.contains(name)
                    && !hoisted.contains_key(name)
                    && !seen_candidates.contains(name)
                    && is_hoistable_field_init_expr(value) =>
            {
                if forensic {
                    let Some(&rank) = field_emit_rank.get(name) else {
                        break;
                    };
                    let invariant = is_order_invariant_hoist_expr(value);
                    if !invariant || *saw_non_invariant_hoist {
                        if max_hoisted_rank.is_some_and(|m| rank <= m) {
                            break;
                        }
                        *saw_non_invariant_hoist = true;
                    }
                    *max_hoisted_rank = Some(max_hoisted_rank.map_or(rank, |m| m.max(rank)));
                }
                seen_candidates.insert(name.clone());
                let ord = *next_hoist_order;
                *next_hoist_order += 1;
                hoisted_candidates.push((name.clone(), ord, value.clone()));
                actions.push(PrefixLeafAction::ExtractStoreRhs);
            }
            _ => break,
        }
    }
    let prefix_len = actions.len();
    if !hoisted_candidates.is_empty() {
        let mut extracted = cursor
            .map(|cur| cur.filter_and_extract_prefix_leaves(&leaves[..prefix_len], &actions))
            .unwrap_or_default()
            .into_iter();
        for (field_name, order, expr) in hoisted_candidates {
            let (stmt_orig, sub_cur) = match extracted.next() {
                Some((so, sc)) => (so, Some(sc)),
                None => (None, None),
            };
            hoisted.insert(
                field_name,
                HoistedFieldInit {
                    func_id,
                    order,
                    expr,
                    stmt_orig,
                    cursor: sub_cur,
                },
            );
        }
        let mut idx = 0usize;
        leaves.retain(|_| {
            let keep = idx >= prefix_len || actions[idx] == PrefixLeafAction::Keep;
            idx += 1;
            keep
        });
        if leaves.is_empty() {
            body.remove(0);
        }
    }
}

/// Hoist leading parameter-independent constant `this.<field> = <lit_expr>;`
/// assignments (appearing at the top of `<ctor>`, or immediately after
/// `super(...)`) onto instance field declarations while keeping parameter-driven
/// assignments (`this.x = x;`) inside `constructor(...)`.
#[expect(
    clippy::too_many_arguments,
    reason = "class <ctor> hoister enforces initial_value precedence, field emission rank monotonicity, and subcursor extraction"
)]
fn hoist_ctor_instance_field_inits(
    func_id: FuncId,
    params: &[String],
    instance_fields: &HashSet<String>,
    const_init_fields: &HashSet<String>,
    field_emit_rank: &HashMap<String, usize>,
    non_own_prop_writes: &HashSet<String>,
    body: &mut Vec<SNode>,
    hoisted: &mut HashMap<String, HoistedFieldInit>,
    cursor: Option<&mut FuncAnchorCursor>,
) {
    use crate::anchor::PrefixLeafAction;
    let Some(SNode::Stmts(leaves)) = body.first_mut() else {
        return;
    };
    let disallowed: HashSet<String> = params.iter().cloned().collect();
    let mut actions: Vec<PrefixLeafAction> = Vec::new();
    let mut hoisted_candidates: Vec<(String, usize, Expr)> = Vec::new();
    let mut seen_candidates: HashSet<String> = HashSet::new();
    let mut max_hoisted_rank: Option<usize> = None;
    let mut saw_non_invariant_hoist = false;
    let mut saw_kept_non_elided = false;
    for leaf in leaves.iter() {
        match leaf {
            Leaf::Raw(Stmt::Elided { .. }) => {
                actions.push(PrefixLeafAction::Keep);
            }
            Leaf::Raw(Stmt::Expr(Expr::Call {
                kind: erek_ir::op::CallKind::Super,
                ..
            })) if !saw_kept_non_elided => {
                saw_kept_non_elided = true;
                actions.push(PrefixLeafAction::Keep);
            }
            Leaf::Raw(Stmt::StoreProp {
                object: Expr::Ident(recv),
                name,
                value,
                own: false,
                ..
            }) if recv == "this"
                && instance_fields.contains(name)
                && !const_init_fields.contains(name)
                && !non_own_prop_writes.contains(name)
                && !hoisted.contains_key(name)
                && !seen_candidates.contains(name)
                && is_pure_literal_field_init(value, &disallowed) =>
            {
                let Some(&rank) = field_emit_rank.get(name) else {
                    break;
                };
                let invariant = is_order_invariant_hoist_expr(value);
                if !invariant || saw_non_invariant_hoist {
                    if max_hoisted_rank.is_some_and(|m| rank <= m) {
                        break;
                    }
                    saw_non_invariant_hoist = true;
                }
                max_hoisted_rank = Some(max_hoisted_rank.map_or(rank, |m| m.max(rank)));
                seen_candidates.insert(name.clone());
                let ord = hoisted_candidates.len();
                hoisted_candidates.push((name.clone(), ord, value.clone()));
                actions.push(PrefixLeafAction::ExtractStoreRhs);
            }
            _ => break,
        }
    }
    let prefix_len = actions.len();
    if !hoisted_candidates.is_empty() {
        let mut extracted = cursor
            .map(|cur| cur.filter_and_extract_prefix_leaves(&leaves[..prefix_len], &actions))
            .unwrap_or_default()
            .into_iter();
        for (field_name, order, expr) in hoisted_candidates {
            let (stmt_orig, sub_cur) = match extracted.next() {
                Some((so, sc)) => (so, Some(sc)),
                None => (None, None),
            };
            hoisted.insert(
                field_name,
                HoistedFieldInit {
                    func_id,
                    order,
                    expr,
                    stmt_orig,
                    cursor: sub_cur,
                },
            );
        }
        let mut idx = 0usize;
        leaves.retain(|_| {
            let keep = idx >= prefix_len || actions[idx] == PrefixLeafAction::Keep;
            idx += 1;
            keep
        });
        if leaves.is_empty() {
            body.remove(0);
        }
    }
}

fn is_pure_literal_field_init(e: &Expr, disallowed: &HashSet<String>) -> bool {
    let mut stack = vec![e];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Lit(_) => {}
            Expr::ArrayBuild { elements } => {
                for el in elements {
                    if matches!(el, ArrayElem::Spread(_)) {
                        return false;
                    }
                }
            }
            Expr::Unary { .. } | Expr::Binary { .. } | Expr::TypeAs { .. } => {}
            Expr::Ident(id) if !disallowed.contains(id) && id != "this" && id != "super" => {
                return false;
            }
            _ => return false,
        }
        stack.extend(expr_children(cur));
    }
    true
}

fn should_omit_default_empty_ctor(
    module: &Module,
    cls: &ClassData,
    ctor_fid: FuncId,
    body: &[SNode],
) -> bool {
    let Some(fd) = module.func(ctor_fid) else {
        return false;
    };
    if fd.params.len() > 1 || !fd.annotations.is_empty() {
        return false;
    }
    let has_explicit_super = cls.super_class.is_some_and(|scid| {
        module
            .class(scid)
            .is_none_or(|scls| sym_str(module, scls.descriptor) != "Lstd/core/Object;")
    });
    if !has_executable_snodes(body) && !has_explicit_super && fd.is_synthetic() {
        return true;
    }
    if fd.is_synthetic()
        && body.len() == 1
        && let SNode::Stmts(leaves) = &body[0]
    {
        let non_elided: Vec<&Leaf> = leaves
            .iter()
            .filter(|l| !matches!(l, Leaf::Raw(Stmt::Elided { .. })))
            .collect();
        if non_elided.is_empty() {
            return true;
        }
        if non_elided.len() == 1
            && let Leaf::Raw(Stmt::Expr(Expr::Call {
                kind: erek_ir::op::CallKind::Super,
                args,
                ..
            })) = non_elided[0]
        {
            return args.is_empty();
        }
    }
    false
}

// ── Public `Emitter` Static Helpers (`#68` §3.3) ─────────────────────────────

impl<'m> Emitter<'m> {
    /// Format an [`erek_ir::Ty`] as its typed ArkTS 1.2 annotation (`#68` §3.3).
    #[must_use]
    pub fn format_static_ty(&self, ty: &Ty) -> String {
        match self.static_names.as_deref() {
            Some(t) => t.format_ty(self.module, ty),
            None => crate::static_folds::format_static_ty_for_reg(
                self.module,
                self.index.map(|ix| &ix.static_lambdas),
                ty,
            ),
        }
    }

    /// Format a [`ClassId`] in `self.module.classes` as its ArkTS 1.2 type name.
    #[must_use]
    pub fn format_static_class_ty(&self, class_id: ClassId) -> String {
        match self.static_names.as_deref() {
            Some(t) => t.format_class_ty(self.module, class_id),
            None => crate::static_folds::format_static_class_ty_for_reg(
                self.module,
                self.index.map(|ix| &ix.static_lambdas),
                class_id,
            ),
        }
    }

    fn emit_hoisted_static_init_expr(
        &mut self,
        init: &mut HoistedFieldInit,
        decl_start: usize,
        out: &mut String,
    ) {
        let prev_dialect = std::mem::replace(&mut self.current_dialect, Dialect::StaticArkTS);
        let pushed_cursor = if let Some(cur) = init.cursor.take() {
            self.anchor_cursors.push(cur);
            true
        } else {
            false
        };
        let inserted_func = self.emitting_funcs.insert(init.func_id);
        self.expr(&init.expr, 0, out);
        out.push_str(";\n");
        if let Some(orig) = init.stmt_orig {
            self.record_anchor_in_buf(
                out,
                decl_start,
                out.len(),
                AnchorTarget::Instruction {
                    func: init.func_id,
                    inst: orig.inst,
                },
                AnchorPrecision::Folded,
                true,
            );
        }
        if inserted_func {
            self.emitting_funcs.remove(&init.func_id);
        }
        if pushed_cursor {
            self.anchor_cursors.pop();
        }
        self.current_dialect = prev_dialect;
    }

    #[inline]
    #[must_use]
    pub(crate) fn format_static_heritage_class_ty(&self, class_id: ClassId) -> String {
        match self.static_names.as_deref() {
            Some(t) => t.format_heritage_class_ty(self.module, class_id),
            None => format_static_heritage_class_ty(self.module, class_id),
        }
    }

    /// Prepare (or consume from the batch cache) `func_id` and emit its
    /// structured ArkTS 1.2 statement body at `indent` (2 spaces per level)
    /// into `out` (`#68` §3.3).
    pub fn emit_static_method_body(&mut self, func_id: FuncId, indent: usize, out: &mut String) {
        let strip_ret = is_void_static_func(
            self.module,
            self.index.map(|ix| &ix.static_lambdas),
            func_id,
        );
        let (rf, mut body, cursor) = self.take_func_nodes_and_cursor(func_id, false);
        self.pending_ext_cursor = None;
        if strip_ret {
            strip_trailing_void_return(&mut body);
        }
        self.emit_prepared_static_body_with_cursor(func_id, &rf, &body, cursor, indent, out);
    }

    pub(crate) fn emit_prepared_static_body_with_cursor(
        &mut self,
        func_id: FuncId,
        rf: &RecoveredFunc,
        body: &[SNode],
        cursor: Option<FuncAnchorCursor>,
        indent: usize,
        out: &mut String,
    ) {
        let prev_dialect = std::mem::replace(&mut self.current_dialect, Dialect::StaticArkTS);
        let prev_kind = std::mem::replace(&mut self.current_kind, rf.kind);
        let prev_fb = std::mem::replace(&mut self.current_fn_has_fallback, false);
        let esc = escaped_temps(body);
        let (hoisted_set, hoisted_decls) = collect_static_hoisted_decls(
            self.module,
            self.static_names.as_deref(),
            func_id,
            body,
            &esc,
        );
        let prev_hoisted = std::mem::replace(&mut self.hoisted, hoisted_set);

        let pad = "  ".repeat(indent);
        for (h, ty_opt, init_opt) in hoisted_decls {
            match (ty_opt, init_opt) {
                (Some(ty_s), Some(init_s)) => {
                    out.push_str(&format!("{pad}let {h}: {ty_s} = {init_s};\n"));
                }
                (Some(ty_s), None) => {
                    out.push_str(&format!("{pad}let {h}: {ty_s};\n"));
                }
                (None, _) => {
                    out.push_str(&format!("{pad}let {h};\n"));
                }
            }
        }

        let pushed_cursor = if let Some(cur) = cursor {
            self.anchor_cursors.push(cur);
            true
        } else {
            false
        };
        self.emitting_funcs.insert(func_id);
        self.emit_nodes(body, indent, out);
        self.emitting_funcs.remove(&func_id);
        if pushed_cursor {
            self.anchor_cursors.pop();
        }

        if !is_void_static_func(
            self.module,
            self.index.map(|ix| &ix.static_lambdas),
            func_id,
        ) && !is_static_async_func_with_reg(
            self.module,
            self.index.map(|ix| &ix.static_lambdas),
            func_id,
        ) && !snode_seq_syntactically_terminates(body)
        {
            out.push_str(&format!("{pad}throw new Error(\"unreachable\");\n"));
        }

        if self.current_fn_has_fallback {
            self.stats.functions_with_fallbacks += 1;
        }
        self.hoisted = prev_hoisted;
        self.current_fn_has_fallback = prev_fb;
        self.current_kind = prev_kind;
        self.current_dialect = prev_dialect;
    }

    fn format_refined_func_param_arrow_ty(&self, func: FuncId, slot_idx: usize) -> Option<String> {
        if self.opts.is_forensic() {
            return None;
        }
        let refined = self
            .index?
            .static_lambdas
            .refined_func_param_arrows
            .get(&(func, slot_idx))?;
        let parts: Vec<String> = refined
            .concrete_param_tys
            .iter()
            .enumerate()
            .map(|(j, opt_ty)| {
                let mut ty_s = match opt_ty {
                    Some(pty) => self.format_static_ty(pty),
                    None => "Any".to_string(),
                };
                if j >= refined.min_arity {
                    ty_s = crate::static_folds::strip_undefined_from_optional_param_ty(&ty_s);
                    format!("p{j}?: {ty_s}")
                } else {
                    format!("p{j}: {ty_s}")
                }
            })
            .collect();
        Some(format!("({}) => Any", parts.join(", ")))
    }

    pub(crate) fn format_static_params_ret(&self, rf: &RecoveredFunc) -> EmittedParamsRet {
        let is_arrow = matches!(rf.kind, FunctionKind::Arrow | FunctionKind::AsyncArrow);
        self.format_static_params_ret_ex(rf, is_arrow, false)
    }

    pub(crate) fn format_static_params_ret_ex(
        &self,
        rf: &RecoveredFunc,
        is_arrow: bool,
        force_void_ret: bool,
    ) -> EmittedParamsRet {
        let leading_cap = self
            .index
            .and_then(|idx| idx.static_lambdas.leading_captured_params.get(&rf.func))
            .copied()
            .unwrap_or(0);
        let start = (rf.hidden_params + leading_cap).min(rf.params.len());
        let visible = &rf.params[start..];
        let fd_opt = self.module.func(rf.func);
        let sig_opt = fd_opt.and_then(|fd| fd.sig.as_ref());
        let is_varargs = fd_opt.is_some_and(|fd| {
            crate::static_folds::is_static_varargs_func_with_reg(
                self.module,
                self.index.map(|ix| &ix.static_lambdas),
                rf.func,
                fd,
            )
        });
        let is_erased_arrow_carrier = is_arrow
            || self.index.is_some_and(|idx| {
                fd_opt
                    .is_some_and(|fd| idx.static_lambdas.suppressed_classes.contains(&fd.class_id))
            });
        let min_arity_opt = (!self.opts.is_forensic())
            .then(|| {
                self.index
                    .and_then(|idx| idx.static_lambdas.body_min_formal_arity.get(&rf.func))
                    .copied()
            })
            .flatten();

        let params = if rf.params.is_empty()
            && let Some(fd) = fd_opt
            && fd.is_bodyless()
            && let Some(sig) = sig_opt
        {
            let implicit = erek_ir::frame::FrameSlots::of(self.module, fd)
                .implicit_count()
                .min(sig.param_tys.len());
            let slice = &sig.param_tys[implicit..];
            let dbg_names = fd.debug.as_ref().map(|d| d.param_names.as_slice());
            let is_glob = is_static_global_class(self.module, fd.class_id);
            let is_glob_ext_accessor = is_glob
                && implicit == 0
                && match StaticMethodRole::classify(self.module, fd, true) {
                    StaticMethodRole::Getter { .. } => slice.len() == 1,
                    StaticMethodRole::Setter { .. } => slice.len() == 2,
                    _ => false,
                };
            let mut legal = Legalizer::new();
            legal.reserve("this");
            slice
                .iter()
                .enumerate()
                .map(|(i, ty)| {
                    let slot_idx = implicit + i;
                    let raw_dbg = dbg_names
                        .and_then(|dn| {
                            if dn.len() == sig.param_tys.len() {
                                dn.get(slot_idx)
                            } else {
                                dn.get(i)
                            }
                        })
                        .map(|&s| sym_str(self.module, s));
                    let pname = if implicit == 0
                        && i == 0
                        && fd.modifiers.contains(Modifiers::STATIC)
                        && (raw_dbg.as_deref() == Some("this") || is_glob_ext_accessor)
                    {
                        "this".to_string()
                    } else {
                        raw_dbg
                            .map(|s| legal.mint(&s))
                            .unwrap_or_else(|| legal.mint(&format!("p{slot_idx}")))
                    };
                    let is_trailing_varargs = is_varargs && i + 1 == slice.len();
                    let add_undef = !is_trailing_varargs
                        && self.index.is_some_and(|idx| {
                            idx.static_lambdas
                                .optional_undef_params
                                .contains(&(rf.func, slot_idx))
                        });
                    let add_null = !is_trailing_varargs
                        && self.index.is_some_and(|idx| {
                            idx.static_lambdas
                                .nullable_params
                                .contains(&(rf.func, slot_idx))
                        });
                    let base_ty_s = self
                        .format_refined_func_param_arrow_ty(rf.func, slot_idx)
                        .unwrap_or_else(|| self.format_static_ty(ty));
                    let ty_s = widen_static_ty_nullability(
                        base_ty_s,
                        matches!(ty, Ty::Static(StaticTy::Reference(_))),
                        add_undef,
                        add_null,
                    );
                    if is_trailing_varargs
                        && (crate::static_folds::is_static_varargs_trailing_ty(self.module, ty)
                            || ty_s.starts_with("FixedArray<")
                            || ty_s.starts_with("Array<")
                            || ty_s.starts_with("ReadonlyArray<")
                            || ty_s.ends_with("[]")
                            || (ty_s.starts_with('[') && ty_s.ends_with(']')))
                    {
                        format!("...{pname}: {ty_s}")
                    } else if !is_trailing_varargs && min_arity_opt.is_some_and(|min_k| i >= min_k)
                    {
                        let clean_ty =
                            crate::static_folds::strip_undefined_from_optional_param_ty(&ty_s);
                        format!("{pname}?: {clean_ty}")
                    } else {
                        format!("{pname}: {ty_s}")
                    }
                })
                .collect::<Vec<_>>()
                .join(", ")
        } else {
            visible
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let slot_idx = start + i;
                    let ty_opt = sig_opt.and_then(|s| s.param_tys.get(slot_idx)).or_else(|| {
                        fd_opt
                            .and_then(|fd| fd.params.get(slot_idx))
                            .and_then(|&vid| self.module.value(vid))
                            .map(|v| &v.ty)
                    });
                    let is_trailing_varargs = is_varargs && i + 1 == visible.len();
                    let add_undef = !is_trailing_varargs
                        && self.index.is_some_and(|idx| {
                            idx.static_lambdas
                                .optional_undef_params
                                .contains(&(rf.func, slot_idx))
                        });
                    let add_null = !is_trailing_varargs
                        && self.index.is_some_and(|idx| {
                            idx.static_lambdas
                                .nullable_params
                                .contains(&(rf.func, slot_idx))
                        });
                    let is_ref =
                        ty_opt.is_some_and(|t| matches!(t, Ty::Static(StaticTy::Reference(_))));
                    let refined_arrow = self.format_refined_func_param_arrow_ty(rf.func, slot_idx);
                    let had_refined = refined_arrow.is_some();
                    let mut ty_s = match (refined_arrow, ty_opt) {
                        (Some(r_ty), _) => {
                            widen_static_ty_nullability(r_ty, true, add_undef, add_null)
                        }
                        (None, Some(ty)) => widen_static_ty_nullability(
                            self.format_static_ty(ty),
                            is_ref,
                            add_undef,
                            add_null,
                        ),
                        (None, None) => "Object".to_string(),
                    };
                    if !had_refined && is_erased_arrow_carrier && is_object_root_type_str(&ty_s) {
                        ty_s = "Any".to_string();
                    }
                    if is_trailing_varargs
                        && (ty_opt.is_some_and(|t| {
                            crate::static_folds::is_static_varargs_trailing_ty(self.module, t)
                        }) || ty_s.starts_with("FixedArray<")
                            || ty_s.starts_with("Array<")
                            || ty_s.starts_with("ReadonlyArray<")
                            || ty_s.ends_with("[]")
                            || (ty_s.starts_with('[') && ty_s.ends_with(']')))
                    {
                        format!("...{p}: {ty_s}")
                    } else if !is_trailing_varargs && min_arity_opt.is_some_and(|min_k| i >= min_k)
                    {
                        let clean_ty =
                            crate::static_folds::strip_undefined_from_optional_param_ty(&ty_s);
                        format!("{p}?: {clean_ty}")
                    } else {
                        format!("{p}: {ty_s}")
                    }
                })
                .collect::<Vec<_>>()
                .join(", ")
        };

        let is_ctor = rf.kind == FunctionKind::Constructor
            || fd_opt.is_some_and(|fd| sym_str(self.module, fd.name) == "<ctor>");
        let is_setter = fd_opt.map_or(rf.kind == FunctionKind::Setter, |fd| {
            let is_glob = is_static_global_class(self.module, fd.class_id);
            matches!(
                StaticMethodRole::classify(self.module, fd, is_glob),
                StaticMethodRole::Setter { .. }
            )
        });
        if is_ctor || is_setter {
            return EmittedParamsRet {
                params,
                ret_annotation: String::new(),
            };
        }

        let is_async = matches!(rf.kind, FunctionKind::Async | FunctionKind::AsyncArrow)
            || is_static_async_func_with_reg(
                self.module,
                self.index.map(|ix| &ix.static_lambdas),
                rf.func,
            );
        let ret_annotation = if force_void_ret {
            ": void".to_string()
        } else if is_async {
            let ret_s = match self.static_names.as_deref() {
                Some(t) => t.format_async_return_ty(
                    self.module,
                    rf.func,
                    sig_opt.and_then(|s| s.return_ty.as_ref()),
                ),
                None => format_static_async_return_ty(
                    self.module,
                    rf.func,
                    sig_opt.and_then(|s| s.return_ty.as_ref()),
                ),
            };
            format!(": {ret_s}")
        } else if let Some(rty) = sig_opt.and_then(|s| s.return_ty.as_ref()) {
            let add_undef = self
                .index
                .is_some_and(|idx| idx.static_lambdas.optional_undef_returns.contains(&rf.func));
            let add_null = self
                .index
                .is_some_and(|idx| idx.static_lambdas.nullable_returns.contains(&rf.func));
            let mut ty_s = widen_static_ty_nullability(
                self.format_static_ty(rty),
                matches!(rty, Ty::Static(StaticTy::Reference(_))),
                add_undef,
                add_null,
            );
            if is_erased_arrow_carrier && is_object_root_type_str(&ty_s) {
                ty_s = "Any".to_string();
            }
            format!(": {ty_s}")
        } else {
            format!(
                ": {}",
                infer_unannotated_return_static_ty(
                    self.module,
                    self.static_names.as_deref(),
                    rf.func,
                )
            )
        };

        EmittedParamsRet {
            params,
            ret_annotation,
        }
    }
}

fn infer_unannotated_return_static_ty(
    module: &Module,
    static_names: Option<&StaticNameTable>,
    func_id: FuncId,
) -> String {
    let Some(fd) = module.func(func_id) else {
        return "void".to_string();
    };
    let mut tys: Vec<String> = Vec::new();
    let mut seen_tys: HashSet<String> = HashSet::new();
    for &bid in &fd.blocks {
        let Some(bl) = module.block(bid) else {
            continue;
        };
        for &iid in &bl.insts {
            if let Some(inst) = module.inst(iid)
                && let Op::Return { value: Some(v) } = &inst.op
                && let Some(val) = module.value(*v)
            {
                let s = match static_names {
                    Some(t) => t.format_ty(module, &val.ty),
                    None => format_static_ty(module, &val.ty),
                };
                if s != "void" && seen_tys.insert(s.clone()) {
                    tys.push(s);
                }
            }
        }
    }
    if tys.is_empty() {
        "void".to_string()
    } else if tys.len() == 1 {
        tys.into_iter().next().unwrap_or_else(|| "void".to_string())
    } else {
        crate::static_folds::join_canonical_static_union(tys)
    }
}

#[derive(Clone, Copy)]
struct CtorFieldUndefPolicy {
    allows_undef: bool,
    has_header_default_undef: bool,
}

fn is_pure_ctor_numeric_arith_expr(root: &Expr) -> bool {
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Lit(Lit::Number(_) | Lit::Int64(_) | Lit::UInt64(_)) => {}
            Expr::Unary {
                op: erek_ir::op::UnOp::Minus | erek_ir::op::UnOp::BitNot,
                operand,
            } => stack.push(operand),
            Expr::Binary { op, left, right }
                if !matches!(
                    op,
                    erek_ir::op::BinOp::Div | erek_ir::op::BinOp::Mod | erek_ir::op::BinOp::Exp
                ) =>
            {
                stack.push(right);
                stack.push(left);
            }
            _ => return false,
        }
    }
    true
}

fn is_pure_ctor_string_concat_expr(root: &Expr) -> bool {
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Lit(Lit::String(_) | Lit::Utf16(_)) => {}
            Expr::Binary {
                op: erek_ir::op::BinOp::Add,
                left,
                right,
            } => {
                stack.push(right);
                stack.push(left);
            }
            _ => return false,
        }
    }
    true
}

fn is_pure_ctor_zero_init_rhs(root: &Expr, ctor_param_names: &HashSet<String>) -> bool {
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Lit(
                Lit::Undefined
                | Lit::Null
                | Lit::Bool(_)
                | Lit::Number(_)
                | Lit::Int64(_)
                | Lit::UInt64(_)
                | Lit::String(_)
                | Lit::Utf16(_)
                | Lit::BigInt(_),
            ) => {}
            Expr::Ident(n) if n != "this" && n != "super" && ctor_param_names.contains(n) => {}
            Expr::Unary {
                op:
                    erek_ir::op::UnOp::LogicalNot
                    | erek_ir::op::UnOp::IsTrue
                    | erek_ir::op::UnOp::IsFalse,
                operand,
            } => {
                stack.push(operand);
            }
            Expr::Unary {
                op: erek_ir::op::UnOp::Minus | erek_ir::op::UnOp::BitNot,
                ..
            } => {
                if !is_pure_ctor_numeric_arith_expr(cur) {
                    return false;
                }
            }
            Expr::Binary { .. } => {
                if !is_pure_ctor_numeric_arith_expr(cur) && !is_pure_ctor_string_concat_expr(cur) {
                    return false;
                }
            }
            Expr::Compare {
                op: erek_ir::op::CmpOp::StrictEq | erek_ir::op::CmpOp::StrictNotEq,
                left,
                right,
            } => {
                stack.push(right);
                stack.push(left);
            }
            Expr::Compare { op, left, right }
                if !matches!(op, erek_ir::op::CmpOp::In | erek_ir::op::CmpOp::InstanceOf)
                    && is_pure_ctor_numeric_arith_expr(left)
                    && is_pure_ctor_numeric_arith_expr(right) => {}
            _ => return false,
        }
    }
    true
}

/// Elide leading compiler-synthesized `this.<field> = undefined;` zero-init
/// stores at the top of `<ctor>` while preserving explicit trailing
/// `this.<field> = undefined;` resets after an earlier non-`undefined` store
/// or any intervening observable side effect whenever `<field>` allows `undefined`.
fn strip_synthetic_ctor_undef_field_inits(
    undef_policies: &HashMap<String, CtorFieldUndefPolicy>,
    non_own_prop_writes: &HashSet<String>,
    ctor_param_names: &HashSet<String>,
    body: &mut Vec<SNode>,
    cursor: Option<&mut FuncAnchorCursor>,
) {
    let Some(SNode::Stmts(leaves)) = body.first_mut() else {
        return;
    };

    let mut pure_prefix_end = 0usize;
    let mut last_pure_non_undef_idx: HashMap<String, usize> = HashMap::new();
    let mut saw_super_in_scan = false;
    let mut saw_non_undef_in_scan = false;
    for (idx, leaf) in leaves.iter().enumerate() {
        match leaf {
            Leaf::Raw(Stmt::Elided { .. }) => {
                pure_prefix_end = idx + 1;
            }
            Leaf::Raw(Stmt::Expr(Expr::Call {
                kind: erek_ir::op::CallKind::Super,
                args,
                ..
            })) if !saw_super_in_scan
                && !saw_non_undef_in_scan
                && args
                    .iter()
                    .all(|a| is_pure_ctor_zero_init_rhs(a, ctor_param_names)) =>
            {
                saw_super_in_scan = true;
                pure_prefix_end = idx + 1;
            }
            Leaf::Raw(Stmt::StoreProp {
                object: Expr::Ident(recv),
                name,
                value: Expr::Lit(Lit::Undefined),
                own: false,
                ..
            }) if recv == "this"
                && undef_policies.contains_key(name)
                && !non_own_prop_writes.contains(name) =>
            {
                pure_prefix_end = idx + 1;
            }
            Leaf::Raw(Stmt::StoreProp {
                object: Expr::Ident(recv),
                name,
                value,
                own: false,
                ..
            }) if recv == "this"
                && undef_policies.contains_key(name)
                && !non_own_prop_writes.contains(name)
                && is_pure_ctor_zero_init_rhs(value, ctor_param_names) =>
            {
                saw_non_undef_in_scan = true;
                last_pure_non_undef_idx.insert(name.clone(), idx);
                pure_prefix_end = idx + 1;
            }
            _ => break,
        }
    }

    let mut seen_non_undef_in_prefix: HashSet<String> = HashSet::new();
    let mut keep_mask: Vec<bool> = Vec::with_capacity(pure_prefix_end);
    let mut saw_kept_non_elided = false;
    for (i, leaf) in leaves[..pure_prefix_end].iter().enumerate() {
        match leaf {
            Leaf::Raw(Stmt::Elided { .. }) => {
                keep_mask.push(true);
            }
            Leaf::Raw(Stmt::Expr(Expr::Call {
                kind: erek_ir::op::CallKind::Super,
                args,
                ..
            })) if !saw_kept_non_elided
                && args
                    .iter()
                    .all(|a| is_pure_ctor_zero_init_rhs(a, ctor_param_names)) =>
            {
                saw_kept_non_elided = true;
                keep_mask.push(true);
            }
            Leaf::Raw(Stmt::StoreProp {
                object: Expr::Ident(recv),
                name,
                value: Expr::Lit(Lit::Undefined),
                own: false,
                ..
            }) if recv == "this" && !non_own_prop_writes.contains(name) => {
                let Some(&policy) = undef_policies.get(name) else {
                    break;
                };
                let assigned_later = last_pure_non_undef_idx
                    .get(name)
                    .is_some_and(|&last_i| last_i > i);
                let should_strip = if seen_non_undef_in_prefix.contains(name) {
                    !policy.allows_undef
                } else {
                    !policy.allows_undef || policy.has_header_default_undef || assigned_later
                };
                let keep = !should_strip;
                if keep {
                    saw_kept_non_elided = true;
                }
                keep_mask.push(keep);
            }
            Leaf::Raw(Stmt::StoreProp {
                object: Expr::Ident(recv),
                name,
                value,
                own: false,
                ..
            }) if recv == "this"
                && undef_policies.contains_key(name)
                && !non_own_prop_writes.contains(name)
                && is_pure_ctor_zero_init_rhs(value, ctor_param_names) =>
            {
                seen_non_undef_in_prefix.insert(name.clone());
                saw_kept_non_elided = true;
                keep_mask.push(true);
            }
            _ => break,
        }
    }
    let prefix_len = keep_mask.len();
    if keep_mask.iter().any(|&k| !k) {
        if let Some(cur) = cursor {
            cur.filter_prefix_leaves(&leaves[..prefix_len], &keep_mask);
        }
        let mut idx = 0usize;
        leaves.retain(|_| {
            let keep = idx >= prefix_len || keep_mask[idx];
            idx += 1;
            keep
        });
        if leaves.is_empty() {
            body.remove(0);
        }
    }
}

fn format_declared_or_forensic_class_name(
    em: &Emitter<'_>,
    cid: ClassId,
    forensic: bool,
) -> String {
    if forensic
        && is_static_partial_class(em.module, cid)
        && let Some(cls) = em.module.class(cid)
    {
        let raw = sym_str(em.module, cls.name);
        let simple = raw.rsplit(['/', '.']).next().unwrap_or(&raw);
        let clean = sanitize(simple);
        if !clean.is_empty() {
            return clean;
        }
    }
    em.format_static_heritage_class_ty(cid)
}

fn widen_static_ty_nullability(
    base: String,
    is_reference: bool,
    add_undef: bool,
    add_null: bool,
) -> String {
    if !is_reference || base == "Any" || base == "void" || base == "never" {
        return base;
    }
    if !add_undef && !add_null && !base.contains(" | ") {
        return base;
    }
    let mut arms = vec![base];
    if add_null {
        arms.push("null".to_string());
    }
    if add_undef {
        arms.push("undefined".to_string());
    }
    crate::static_folds::join_canonical_static_union(arms)
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ScalarRank {
    Bool,
    Byte,
    Short,
    Char,
    Int,
    Long,
    Float,
    Double,
}

impl ScalarRank {
    fn join(self, other: Self) -> Self {
        use ScalarRank::*;
        if self == other {
            return self;
        }
        if self == Bool || other == Bool {
            return Int.max(self).max(other);
        }
        match (self.min(other), self.max(other)) {
            (Byte, Short) => Short,
            (Byte | Short | Char, Int) | (Byte | Short, Char) => Int,
            (Byte | Short | Char | Int, Long) => Long,
            (Byte | Short | Char, Float) => Float,
            (Int | Long, Float) => Double,
            (_, Double) => Double,
            (_, hi) => hi,
        }
    }

    const fn as_arkts_str(self) -> &'static str {
        match self {
            Self::Bool => "boolean",
            Self::Byte => "byte",
            Self::Short => "short",
            Self::Char => "char",
            Self::Int => "int",
            Self::Long => "long",
            Self::Float => "float",
            Self::Double => "double",
        }
    }
}

#[derive(Clone, Default, PartialEq, Eq)]
struct InferredLocalTy {
    scalar: Option<ScalarRank>,
    refs: Vec<String>,
    has_null: bool,
    has_undef: bool,
    has_any: bool,
}

impl InferredLocalTy {
    fn add_scalar(&mut self, r: ScalarRank) {
        self.scalar = Some(match self.scalar {
            Some(prev) => prev.join(r),
            None => r,
        });
    }

    fn add_ref(&mut self, s: String) {
        match s.as_str() {
            "void" => {}
            "null" => self.has_null = true,
            "undefined" => self.has_undef = true,
            "Any" => self.has_any = true,
            "boolean" => self.add_scalar(ScalarRank::Bool),
            "byte" => self.add_scalar(ScalarRank::Byte),
            "short" => self.add_scalar(ScalarRank::Short),
            "char" => self.add_scalar(ScalarRank::Char),
            "int" => self.add_scalar(ScalarRank::Int),
            "long" => self.add_scalar(ScalarRank::Long),
            "float" => self.add_scalar(ScalarRank::Float),
            "double" => self.add_scalar(ScalarRank::Double),
            _ => {
                if !self.refs.contains(&s) {
                    self.refs.push(s);
                }
            }
        }
    }

    fn merge_other(&mut self, other: &Self) {
        if let Some(sc) = other.scalar {
            self.add_scalar(sc);
        }
        for r in &other.refs {
            if !self.refs.contains(r) {
                self.refs.push(r.clone());
            }
        }
        self.has_null |= other.has_null;
        self.has_undef |= other.has_undef;
        self.has_any |= other.has_any;
    }

    fn merge_ir_ty(&mut self, module: &Module, static_names: Option<&StaticNameTable>, ty: &Ty) {
        let mut stack = vec![ty];
        while let Some(cur) = stack.pop() {
            match cur {
                Ty::Any | Ty::Unknown => {}
                Ty::Never => {}
                Ty::Union(members) => {
                    for m in members.iter().rev() {
                        stack.push(m);
                    }
                }
                _ => {
                    let formatted = match static_names {
                        Some(t) => t.format_ty(module, cur),
                        None => format_static_ty(module, cur),
                    };
                    for part in split_top_level_union_str(&formatted) {
                        self.add_ref(part.to_string());
                    }
                }
            }
        }
    }

    fn finish_ty_str(&self) -> String {
        if self.has_any {
            return "Any".to_string();
        }
        let mut parts: Vec<String> = Vec::new();
        if let Some(sc) = self.scalar {
            parts.push(sc.as_arkts_str().to_string());
        }
        parts.extend(self.refs.iter().cloned());
        if self.has_null {
            parts.push("null".to_string());
        }
        if self.has_undef {
            parts.push("undefined".to_string());
        }
        if parts.is_empty() {
            "Any".to_string()
        } else {
            crate::static_folds::join_canonical_static_union(parts)
        }
    }
}

fn split_top_level_union_str(s: &str) -> Vec<&str> {
    crate::static_folds::split_top_level_union_arms(s)
}

fn merge_expr_into_inferred(
    module: &Module,
    static_names: Option<&StaticNameTable>,
    root: &Expr,
    self_name: &str,
    known: &HashMap<String, InferredLocalTy>,
    dst: &mut InferredLocalTy,
) {
    enum EvalStep<'a> {
        Visit(&'a Expr),
        FinishBitwise(usize),
    }
    let mut stack: Vec<EvalStep<'_>> = vec![EvalStep::Visit(root)];
    let mut sub_stack: Vec<InferredLocalTy> = vec![std::mem::take(dst)];

    while let Some(step) = stack.pop() {
        match step {
            EvalStep::FinishBitwise(prev_idx) => {
                let top = sub_stack.pop().unwrap_or_default();
                if let Some(parent) = sub_stack.get_mut(prev_idx) {
                    if top.scalar == Some(ScalarRank::Long) {
                        parent.add_scalar(ScalarRank::Long);
                    } else {
                        parent.add_scalar(ScalarRank::Int);
                    }
                }
            }
            EvalStep::Visit(expr) => {
                let Some(cur_dst) = sub_stack.last_mut() else {
                    break;
                };
                match expr {
                    Expr::Lit(lit) => match lit {
                        Lit::Null => cur_dst.has_null = true,
                        Lit::Undefined | Lit::Hole => cur_dst.has_undef = true,
                        Lit::Bool(_) => cur_dst.add_scalar(ScalarRank::Bool),
                        Lit::Int64(v) => {
                            if (i32::MIN as i64..=i32::MAX as i64).contains(v) {
                                cur_dst.add_scalar(ScalarRank::Int);
                            } else {
                                cur_dst.add_scalar(ScalarRank::Long);
                            }
                        }
                        Lit::UInt64(_) => cur_dst.add_scalar(ScalarRank::Long),
                        Lit::Number(_) => cur_dst.add_scalar(ScalarRank::Double),
                        Lit::String(_) | Lit::Utf16(_) => cur_dst.add_ref("string".to_string()),
                        Lit::BigInt(_) => cur_dst.add_ref("bigint".to_string()),
                        _ => {}
                    },
                    Expr::Temp { value, name } => {
                        if name != self_name
                            && let Some(other) = known.get(name)
                        {
                            cur_dst.merge_other(other);
                        } else if let Some(val) = module.value(*value) {
                            cur_dst.merge_ir_ty(module, static_names, &val.ty);
                        }
                    }
                    Expr::Ident(name) => {
                        if name.starts_with("Float.")
                            || (name.ends_with('f')
                                && name.as_bytes().first().is_some_and(u8::is_ascii_digit))
                        {
                            cur_dst.add_scalar(ScalarRank::Float);
                        } else if name != self_name
                            && let Some(other) = known.get(name)
                        {
                            cur_dst.merge_other(other);
                        }
                    }
                    Expr::Compare { .. }
                    | Expr::Logical { .. }
                    | Expr::Unary {
                        op:
                            erek_ir::op::UnOp::LogicalNot
                            | erek_ir::op::UnOp::IsTrue
                            | erek_ir::op::UnOp::IsFalse,
                        ..
                    } => {
                        cur_dst.add_scalar(ScalarRank::Bool);
                    }
                    Expr::Unary {
                        op: erek_ir::op::UnOp::Minus | erek_ir::op::UnOp::BitNot,
                        operand,
                    } => {
                        stack.push(EvalStep::Visit(operand));
                    }
                    Expr::Binary { op, left, right } => {
                        use erek_ir::op::BinOp;
                        match op {
                            BinOp::BitAnd
                            | BinOp::BitOr
                            | BinOp::BitXor
                            | BinOp::Shl
                            | BinOp::Shr
                            | BinOp::Ashr => {
                                let parent_idx = sub_stack.len() - 1;
                                sub_stack.push(InferredLocalTy::default());
                                stack.push(EvalStep::FinishBitwise(parent_idx));
                                stack.push(EvalStep::Visit(right));
                                stack.push(EvalStep::Visit(left));
                            }
                            _ => {
                                stack.push(EvalStep::Visit(right));
                                stack.push(EvalStep::Visit(left));
                            }
                        }
                    }
                    Expr::Conditional {
                        then_expr,
                        else_expr,
                        ..
                    } => {
                        stack.push(EvalStep::Visit(else_expr));
                        stack.push(EvalStep::Visit(then_expr));
                    }
                    Expr::TypeAs { ty, .. } => {
                        for part in split_top_level_union_str(ty) {
                            cur_dst.add_ref(part.to_string());
                        }
                    }
                    Expr::StaticNewArray {
                        elem_ty,
                        extra_dims,
                        ..
                    } => {
                        cur_dst.add_ref(wrap_nested_generic_ty(
                            "FixedArray",
                            elem_ty,
                            extra_dims.saturating_add(1),
                        ));
                    }
                    Expr::Call {
                        callee, args, kind, ..
                    } => match kind {
                        erek_ir::op::CallKind::New => {
                            if let Expr::Ident(cname) = callee.as_ref() {
                                cur_dst.add_ref(cname.clone());
                            }
                        }
                        erek_ir::op::CallKind::Direct if args.is_empty() => {
                            if let Expr::PropName { name, .. } = callee.as_ref() {
                                match name.as_str() {
                                    "toBoolean" => cur_dst.add_scalar(ScalarRank::Bool),
                                    "toByte" => cur_dst.add_scalar(ScalarRank::Byte),
                                    "toShort" => cur_dst.add_scalar(ScalarRank::Short),
                                    "toChar" => cur_dst.add_scalar(ScalarRank::Char),
                                    "toInt" => cur_dst.add_scalar(ScalarRank::Int),
                                    "toLong" => cur_dst.add_scalar(ScalarRank::Long),
                                    "toFloat" => cur_dst.add_scalar(ScalarRank::Float),
                                    "toDouble" => cur_dst.add_scalar(ScalarRank::Double),
                                    _ => {}
                                }
                            }
                        }
                        _ => {}
                    },
                    _ => {}
                }
            }
        }
    }
    *dst = sub_stack.pop().unwrap_or_default();
}

fn is_definitely_assigned_before_read(body: &[SNode], target: &str) -> bool {
    enum Step<'a> {
        Seq(&'a [SNode], usize),
        JoinIf {
            after_then: Option<bool>,
            else_arm: &'a [SNode],
        },
    }
    // Conservative iterative check: returns `true` iff along top-level straight-line
    // statements and `if/else` diamonds `target` is assigned before any read of `target`.
    let mut stack: Vec<Step<'_>> = vec![Step::Seq(body, 0)];
    let mut assigned = false;
    let mut pending_joins = 0usize;

    while let Some(step) = stack.pop() {
        match step {
            Step::Seq(slice, idx) => {
                if idx >= slice.len() {
                    continue;
                }
                stack.push(Step::Seq(slice, idx + 1));
                match &slice[idx] {
                    SNode::Stmts(leaves) => {
                        for l in leaves {
                            match l {
                                Leaf::Raw(Stmt::PhiDecl { name, .. }) if name == target => {}
                                Leaf::Raw(
                                    Stmt::Declare { name, value, .. }
                                    | Stmt::PhiAssign {
                                        target: name,
                                        value,
                                        ..
                                    },
                                ) if name == target => {
                                    if !assigned && expr_mentions_name(value, target) {
                                        return false;
                                    }
                                    assigned = true;
                                }
                                Leaf::Assign {
                                    target: name,
                                    value,
                                } if name == target => {
                                    if !assigned && expr_mentions_name(value, target) {
                                        return false;
                                    }
                                    assigned = true;
                                }
                                _ => {
                                    if !assigned && leaf_mentions_name(l, target) {
                                        return false;
                                    }
                                }
                            }
                        }
                        if assigned && pending_joins == 0 {
                            return true;
                        }
                    }
                    SNode::If {
                        cond,
                        then,
                        otherwise,
                    } if !assigned => {
                        if expr_mentions_name(cond, target) {
                            return false;
                        }
                        if otherwise.is_empty() {
                            if nodes_mention_name(then, target) {
                                return false;
                            }
                        } else {
                            pending_joins += 1;
                            stack.push(Step::JoinIf {
                                after_then: None,
                                else_arm: otherwise,
                            });
                            stack.push(Step::Seq(then, 0));
                        }
                    }
                    other if !assigned => {
                        if nodes_mention_name(std::slice::from_ref(other), target) {
                            return false;
                        }
                    }
                    _ => {
                        if pending_joins == 0 {
                            return true;
                        }
                    }
                }
            }
            Step::JoinIf {
                after_then: None,
                else_arm,
            } => {
                let then_assigned = assigned;
                assigned = false;
                stack.push(Step::JoinIf {
                    after_then: Some(then_assigned),
                    else_arm: &[],
                });
                stack.push(Step::Seq(else_arm, 0));
            }
            Step::JoinIf {
                after_then: Some(then_assigned),
                ..
            } => {
                assigned = then_assigned && assigned;
                pending_joins = pending_joins.saturating_sub(1);
                if assigned && pending_joins == 0 {
                    return true;
                }
            }
        }
    }
    assigned
}

fn expr_mentions_name(root: &Expr, target: &str) -> bool {
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        if matches!(cur, Expr::Ident(n) | Expr::Temp { name: n, .. } if n == target) {
            return true;
        }
        stack.extend(expr_children(cur));
    }
    false
}

fn leaf_mentions_name(leaf: &Leaf, target: &str) -> bool {
    match leaf {
        Leaf::Raw(s) => crate::emit::stmt_exprs(s)
            .into_iter()
            .any(|e| expr_mentions_name(e, target)),
        Leaf::Destructure { obj, .. } | Leaf::ObjDestructure { obj, .. } => {
            expr_mentions_name(obj, target)
        }
        Leaf::Decl { value: Some(v), .. } | Leaf::Assign { value: v, .. } => {
            expr_mentions_name(v, target)
        }
        Leaf::Decl { value: None, .. } => false,
    }
}

fn nodes_mention_name(nodes: &[SNode], target: &str) -> bool {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    if leaves.iter().any(|l| leaf_mentions_name(l, target)) {
                        return true;
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    if expr_mentions_name(cond, target) {
                        return true;
                    }
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if cond.as_ref().is_some_and(|c| expr_mentions_name(c, target)) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    if expr_mentions_name(cond, target) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::ForOf { iter, body, .. } => {
                    if expr_mentions_name(iter, target) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    if expr_mentions_name(obj, target) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => stack.push(b),
                SNode::Try {
                    body: b,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push(f);
                    }
                    for c in catches {
                        stack.push(&c.body);
                    }
                    stack.push(b);
                }
                SNode::Switch { disc, cases } => {
                    if expr_mentions_name(disc, target) {
                        return true;
                    }
                    for c in cases {
                        if c.tests.iter().any(|t| expr_mentions_name(t, target)) {
                            return true;
                        }
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
    false
}

fn default_static_init_for_ty(ty_s: &str, definitely_assigned: bool) -> Option<String> {
    let members = split_top_level_union_str(ty_s);
    if members.contains(&"undefined") || ty_s == "Any" {
        return Some("undefined".to_string());
    }
    if members.contains(&"null") {
        return Some("null".to_string());
    }
    match ty_s {
        "boolean" | "Boolean" => Some("false".to_string()),
        "byte" | "short" | "int" | "long" | "Byte" | "Short" | "Int" | "Long" => {
            Some("0".to_string())
        }
        "char" | "Char" => Some("(0).toChar()".to_string()),
        "float" | "Float" => Some("0.0f".to_string()),
        "double" | "Double" => Some("0.0".to_string()),
        "string" => Some("\"\"".to_string()),
        "bigint" => Some("0n".to_string()),
        _ if definitely_assigned => None,
        _ if members.iter().any(|m| m.starts_with("FixedArray<")) => {
            let fa = members
                .iter()
                .copied()
                .find(|m| m.starts_with("FixedArray<"))
                .unwrap_or("FixedArray<Any>");
            Some(format!("([] as {fa})"))
        }
        "Array<Any>" => Some("new Array<Any>()".to_string()),
        "Object" => Some("new Object()".to_string()),
        _ => None,
    }
}

pub(crate) type StaticHoistedDecl = (String, Option<String>, Option<String>);

/// Collect all hoisted local declarations (`escaped_temps` + all `Stmt::PhiDecl`s)
/// for a `Dialect::StaticArkTS` function or inline arrow body in deterministic
/// order (`N20`), refining `Ty::Any` / nullable `Op::Phi` webs iteratively and
/// attaching valid ArkTS 1.2 default initializers (`ESE0143` & `ESE0365`).
pub(crate) fn collect_static_hoisted_decls(
    module: &Module,
    static_names: Option<&StaticNameTable>,
    func_id: FuncId,
    body: &[SNode],
    escaped: &BTreeSet<String>,
) -> (BTreeSet<String>, Vec<StaticHoistedDecl>) {
    let mut hoisted_set = escaped.clone();
    let mut order: Vec<String> = escaped.iter().cloned().collect();
    let mut seen_order: HashSet<String> = order.iter().cloned().collect();
    let mut name_vids: BTreeMap<String, Vec<erek_ir::ValueId>> = BTreeMap::new();
    let mut vid_to_name: HashMap<erek_ir::ValueId, String> = HashMap::new();
    let mut rhs_exprs: BTreeMap<String, Vec<&Expr>> = BTreeMap::new();

    // Seed parameter types so `PhiAssign` / `Declare` from parameters resolves cleanly.
    let mut known_tys: HashMap<String, InferredLocalTy> = HashMap::new();
    if let Some(fd) = module.func(func_id) {
        let sig_opt = fd.sig.as_ref();
        for (idx, &pvid) in fd.params.iter().enumerate() {
            let mut p_inf = InferredLocalTy::default();
            if let Some(pty) = sig_opt.and_then(|s| s.param_tys.get(idx)) {
                p_inf.merge_ir_ty(module, static_names, pty);
            } else if let Some(val) = module.value(pvid) {
                p_inf.merge_ir_ty(module, static_names, &val.ty);
            }
            vid_to_name.insert(pvid, format!("$param${idx}"));
            known_tys.insert(format!("$param${idx}"), p_inf);
        }
    }

    let mut stack: Vec<&[SNode]> = vec![body];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        match l {
                            Leaf::Raw(Stmt::PhiDecl { name, value_id }) => {
                                hoisted_set.insert(name.clone());
                                if seen_order.insert(name.clone()) {
                                    order.push(name.clone());
                                }
                                name_vids.entry(name.clone()).or_default().push(*value_id);
                                vid_to_name.insert(*value_id, name.clone());
                            }
                            Leaf::Raw(Stmt::Declare {
                                name,
                                value,
                                value_id,
                                ..
                            }) => {
                                vid_to_name.insert(*value_id, name.clone());
                                if escaped.contains(name) {
                                    name_vids.entry(name.clone()).or_default().push(*value_id);
                                }
                                rhs_exprs.entry(name.clone()).or_default().push(value);
                            }
                            Leaf::Raw(Stmt::PhiAssign { target, value, .. })
                            | Leaf::Assign { target, value } => {
                                rhs_exprs.entry(target.clone()).or_default().push(value);
                            }
                            Leaf::Decl {
                                name,
                                value: Some(val),
                                ..
                            } => {
                                rhs_exprs.entry(name.clone()).or_default().push(val);
                            }
                            _ => {}
                        }
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::Block(b)
                | SNode::While { body: b, .. }
                | SNode::DoWhile { body: b, .. }
                | SNode::Labeled { body: b, .. }
                | SNode::ForOf { body: b, .. }
                | SNode::ForIn { body: b, .. } => stack.push(b),
                SNode::Try {
                    body: b,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push(f);
                    }
                    for c in catches.iter().rev() {
                        stack.push(&c.body);
                    }
                    stack.push(b);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases.iter().rev() {
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }

    if order.is_empty() {
        return (hoisted_set, Vec::new());
    }

    // Seed every local `Declare` / `PhiDecl` from concrete IR `Value.ty`, deferring
    // `I32` `Op::Phi` registers when `rhs_exprs` are present so narrow `boolean` /
    // `char` / `byte` / `short` phis are not prematurely widened to `int`.
    let mut deferred_i32_phis: HashSet<String> = HashSet::new();
    for (name, vids) in &name_vids {
        let entry = known_tys.entry(name.clone()).or_default();
        let has_rhs = rhs_exprs.get(name).is_some_and(|v| !v.is_empty());
        for &vid in vids {
            if let Some(val) = module.value(vid) {
                let is_i32_phi = has_rhs
                    && matches!(
                        val.ty,
                        Ty::Static(StaticTy::I32) | Ty::Any | Ty::Unknown | Ty::Union(_)
                    )
                    && matches!(val.def, erek_ir::ValueDef::Inst(piid) if module.inst(piid).is_some_and(|i| matches!(i.op, Op::Phi { .. })));
                if is_i32_phi {
                    deferred_i32_phis.insert(name.clone());
                } else {
                    entry.merge_ir_ty(module, static_names, &val.ty);
                }
            }
        }
    }
    for (name, exprs) in &rhs_exprs {
        known_tys.entry(name.clone()).or_default();
        let _ = exprs;
    }

    // Iterative fixed-point refinement over `Op::Phi` edges and AST RHS expressions.
    let all_local_names: Vec<String> = order
        .iter()
        .cloned()
        .chain(
            rhs_exprs
                .keys()
                .filter(|k| !hoisted_set.contains(*k))
                .cloned(),
        )
        .collect();

    let mov_roots = module
        .func(func_id)
        .map(|fd| crate::static_folds::precompute_func_mov_roots(module, fd))
        .unwrap_or_default();

    for _ in 0..8 {
        let mut changed = false;
        for name in &all_local_names {
            let mut next = known_tys.get(name).cloned().unwrap_or_default();
            let is_deferred_phi = deferred_i32_phis.contains(name);
            if let Some(vids) = name_vids.get(name) {
                for &vid in vids {
                    if let Some(val) = module.value(vid)
                        && let erek_ir::ValueDef::Inst(piid) = val.def
                        && let Some(pinst) = module.inst(piid)
                        && let Op::Phi { entries } = &pinst.op
                    {
                        for entry in entries {
                            let cv =
                                crate::static_folds::mov_root_of(&mov_roots, module, entry.value);
                            if cv == vid {
                                continue;
                            }
                            if let Some(oname) = vid_to_name.get(&cv)
                                && oname != name
                                && let Some(oinf) = known_tys.get(oname)
                            {
                                next.merge_other(oinf);
                            }
                            if let Some(in_val) = module.value(cv) {
                                match in_val.def {
                                    erek_ir::ValueDef::Const(cid) => {
                                        if matches!(
                                            module.consts.get(cid),
                                            Some(
                                                erek_ir::ConstView::Null
                                                    | erek_ir::ConstView::Undefined
                                            )
                                        ) {
                                            next.has_undef = true;
                                        } else if !(is_deferred_phi
                                            && in_val.ty == Ty::Static(StaticTy::I32))
                                        {
                                            next.merge_ir_ty(module, static_names, &in_val.ty);
                                        }
                                    }
                                    erek_ir::ValueDef::Inst(diid) => {
                                        if let Some(dinst) = module.inst(diid) {
                                            match &dinst.op {
                                                Op::EtsNullValue => next.has_null = true,
                                                Op::LoadConst(cid)
                                                    if matches!(
                                                        module.consts.get(*cid),
                                                        Some(
                                                            erek_ir::ConstView::Null
                                                                | erek_ir::ConstView::Undefined
                                                        )
                                                    ) =>
                                                {
                                                    next.has_undef = true;
                                                }
                                                Op::LoadConst(_)
                                                    if is_deferred_phi
                                                        && in_val.ty
                                                            == Ty::Static(StaticTy::I32) => {}
                                                _ => next.merge_ir_ty(
                                                    module,
                                                    static_names,
                                                    &in_val.ty,
                                                ),
                                            }
                                        } else {
                                            next.merge_ir_ty(module, static_names, &in_val.ty);
                                        }
                                    }
                                    _ => next.merge_ir_ty(module, static_names, &in_val.ty),
                                }
                            }
                        }
                    }
                }
            }
            if let Some(exprs) = rhs_exprs.get(name) {
                for ex in exprs {
                    merge_expr_into_inferred(module, static_names, ex, name, &known_tys, &mut next);
                }
            }
            if deferred_i32_phis.contains(name) && next.scalar.is_none() && next.refs.is_empty() {
                next.add_scalar(ScalarRank::Int);
            }
            if known_tys.get(name) != Some(&next) {
                known_tys.insert(name.clone(), next);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut decls = Vec::with_capacity(order.len());
    for h in order {
        let ty_s = known_tys
            .get(&h)
            .map(InferredLocalTy::finish_ty_str)
            .or_else(|| infer_declared_temp_static_ty(module, static_names, body, &h))
            .filter(|s| s != "void");
        let def_assigned = is_definitely_assigned_before_read(body, &h);
        let init_opt = ty_s
            .as_deref()
            .and_then(|ts| default_static_init_for_ty(ts, def_assigned));
        decls.push((h, ty_s, init_opt));
    }

    (hoisted_set, decls)
}

pub(crate) fn infer_declared_temp_static_ty(
    module: &Module,
    static_names: Option<&StaticNameTable>,
    body: &[SNode],
    target_name: &str,
) -> Option<String> {
    let mut stack: Vec<&[SNode]> = vec![body];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        if let Leaf::Raw(
                            Stmt::Declare { name, value_id, .. } | Stmt::PhiDecl { name, value_id },
                        ) = l
                            && name == target_name
                            && let Some(val) = module.value(*value_id)
                        {
                            let s = match static_names {
                                Some(t) => t.format_ty(module, &val.ty),
                                None => format_static_ty(module, &val.ty),
                            };
                            if s != "void" {
                                return Some(s);
                            }
                        }
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::Block(b)
                | SNode::While { body: b, .. }
                | SNode::DoWhile { body: b, .. }
                | SNode::Labeled { body: b, .. }
                | SNode::ForOf { body: b, .. }
                | SNode::ForIn { body: b, .. } => stack.push(b),
                SNode::Try {
                    body: b,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push(f);
                    }
                    for c in catches {
                        stack.push(&c.body);
                    }
                    stack.push(b);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases {
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
    None
}

fn is_object_root_type_str(ty_s: &str) -> bool {
    matches!(
        ty_s.trim(),
        "Object"
            | "Object | undefined"
            | "Object | null"
            | "Object | null | undefined"
            | "Object | undefined | null"
    )
}

pub(crate) fn is_static_arrow_declared_ret_erased_object(module: &Module, func_id: FuncId) -> bool {
    let Some(rty) = module
        .func(func_id)
        .and_then(|fd| fd.sig.as_ref())
        .and_then(|s| s.return_ty.as_ref())
    else {
        return true;
    };
    let s = format_static_ty(module, rty);
    s == "void" || s == "Any" || is_object_root_type_str(&s)
}

pub(crate) fn is_static_arrow_body_pure_void(body: &[SNode]) -> bool {
    let mut stack: Vec<&[SNode]> = vec![body];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        if let Leaf::Raw(Stmt::Return(Some(ret_e))) = l
                            && !matches!(ret_e, Expr::Lit(Lit::Undefined))
                        {
                            return false;
                        }
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::Block(b)
                | SNode::While { body: b, .. }
                | SNode::DoWhile { body: b, .. }
                | SNode::Labeled { body: b, .. }
                | SNode::ForOf { body: b, .. }
                | SNode::ForIn { body: b, .. } => stack.push(b),
                SNode::Try {
                    body: b,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push(f);
                    }
                    for c in catches {
                        stack.push(&c.body);
                    }
                    stack.push(b);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases {
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
    true
}

pub(crate) fn rewrite_void_arrow_returns(body: &mut Vec<SNode>) {
    let mut stack: Vec<&mut [SNode]> = vec![body.as_mut_slice()];
    while let Some(slice) = stack.pop() {
        let Some((first, rest)) = slice.split_first_mut() else {
            continue;
        };
        if !rest.is_empty() {
            stack.push(rest);
        }
        match first {
            SNode::Stmts(leaves) => {
                for l in leaves.iter_mut() {
                    if let Leaf::Raw(Stmt::Return(opt)) = l
                        && matches!(opt, Some(Expr::Lit(Lit::Undefined)))
                    {
                        *opt = None;
                    }
                }
            }
            SNode::If {
                then, otherwise, ..
            } => {
                stack.push(otherwise);
                stack.push(then);
            }
            SNode::Block(b)
            | SNode::While { body: b, .. }
            | SNode::DoWhile { body: b, .. }
            | SNode::Labeled { body: b, .. }
            | SNode::ForOf { body: b, .. }
            | SNode::ForIn { body: b, .. } => stack.push(b),
            SNode::Try {
                body: b,
                catches,
                finally,
                ..
            } => {
                if let Some(f) = finally {
                    stack.push(f);
                }
                for c in catches.iter_mut().rev() {
                    stack.push(&mut c.body);
                }
                stack.push(b);
            }
            SNode::Switch { cases, .. } => {
                for c in cases.iter_mut().rev() {
                    stack.push(&mut c.body);
                }
            }
            SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
        }
    }
    strip_trailing_void_return(body);
}

fn snode_seq_syntactically_terminates(root: &[SNode]) -> bool {
    enum TermTask<'a> {
        Eval(&'a [SNode]),
        AllOf(usize),
        TryMerge {
            catch_count: usize,
            has_finally: bool,
        },
    }

    let mut tasks = vec![TermTask::Eval(root)];
    let mut vals: Vec<bool> = Vec::new();
    while let Some(t) = tasks.pop() {
        match t {
            TermTask::AllOf(n) => {
                let start = vals.len().saturating_sub(n);
                let all_true = vals.drain(start..).all(|v| v);
                vals.push(all_true);
            }
            TermTask::TryMerge {
                catch_count,
                has_finally,
            } => {
                let fin_term = if has_finally {
                    vals.pop().unwrap_or(false)
                } else {
                    false
                };
                let start = vals.len().saturating_sub(1 + catch_count);
                let body_and_catches = vals.drain(start..).all(|v| v);
                vals.push(fin_term || body_and_catches);
            }
            TermTask::Eval(seq) => {
                let last_exec = seq.iter().rev().find(|n| !matches!(n, SNode::Honest(_)));
                let Some(last) = last_exec else {
                    vals.push(false);
                    continue;
                };
                match last {
                    SNode::Stmts(leaves) => {
                        let term = leaves
                            .iter()
                            .rev()
                            .find(|l| !matches!(l, Leaf::Raw(Stmt::Elided { .. })))
                            .is_some_and(|l| {
                                matches!(l, Leaf::Raw(Stmt::Return(_) | Stmt::Throw(_)))
                            });
                        vals.push(term);
                    }
                    SNode::Block(b) => tasks.push(TermTask::Eval(b)),
                    SNode::If {
                        then, otherwise, ..
                    } => {
                        if then.is_empty() || otherwise.is_empty() {
                            vals.push(false);
                        } else {
                            tasks.push(TermTask::AllOf(2));
                            tasks.push(TermTask::Eval(otherwise));
                            tasks.push(TermTask::Eval(then));
                        }
                    }
                    SNode::Try {
                        body,
                        catches,
                        finally,
                        ..
                    } => {
                        tasks.push(TermTask::TryMerge {
                            catch_count: catches.len(),
                            has_finally: finally.is_some(),
                        });
                        if let Some(fin) = finally {
                            tasks.push(TermTask::Eval(fin));
                        }
                        for c in catches.iter().rev() {
                            tasks.push(TermTask::Eval(&c.body));
                        }
                        tasks.push(TermTask::Eval(body));
                    }
                    _ => vals.push(false),
                }
            }
        }
    }
    vals.pop().unwrap_or(false)
}

fn lookup_static_base_enum_info<'a>(
    module: &Module,
    static_names: Option<&'a StaticNameTable>,
    cid: ClassId,
    owned_slot: &'a mut Option<crate::static_folds::StaticEnumInfo>,
) -> Option<&'a crate::static_folds::StaticEnumInfo> {
    if let Some(table) = static_names {
        return table.base_enum_info(cid);
    }
    *owned_slot = crate::static_folds::build_static_base_enum_info(module, cid);
    owned_slot.as_ref()
}

fn format_single_static_enum_const(
    module: &Module,
    enum_name: &str,
    info: &crate::static_folds::StaticEnumInfo,
    const_id: erek_ir::ConstId,
) -> Option<String> {
    let c = module.consts.get(const_id)?;
    let (cand_str, cand_int): (String, Option<i64>) = match c {
        erek_ir::ConstView::Int32(n) => {
            let v = n as i32;
            (v.to_string(), Some(i64::from(v)))
        }
        erek_ir::ConstView::Int64(n) => (n.to_string(), Some(n)),
        erek_ir::ConstView::UInt64(n) => (n.to_string(), i64::try_from(n).ok()),
        erek_ir::ConstView::Number(bits) => {
            let f = f64::from_bits(bits);
            if f.is_finite() && f.fract() == 0.0 && f >= (i64::MIN as f64) && f <= (i64::MAX as f64)
            {
                let iv = f as i64;
                (iv.to_string(), Some(iv))
            } else {
                (crate::consts::render_const_static(module, const_id)?, None)
            }
        }
        erek_ir::ConstView::String(sym) => {
            (render_pool_string(module, &sym_str(module, sym)), None)
        }
        _ => return None,
    };
    if let Some(&idx) = info.by_init_str.get(&cand_str)
        && let Some((_, mname, _)) = info.members.get(idx)
    {
        return Some(format!("{enum_name}.{mname}"));
    }
    if let Some(idx) = cand_int.and_then(|v| usize::try_from(v).ok())
        && let Some((_, mname, _)) = info.members.get(idx)
    {
        return Some(format!("{enum_name}.{mname}"));
    }
    None
}

fn format_expected_static_enum_const(
    module: &Module,
    static_names: Option<&StaticNameTable>,
    expected_ty: &Ty,
    const_id: erek_ir::ConstId,
) -> Option<String> {
    let Ty::Static(StaticTy::Reference(rcid)) = expected_ty else {
        return None;
    };
    let mut owned_info = None;
    if let Some(info) = lookup_static_base_enum_info(module, static_names, *rcid, &mut owned_info) {
        let enum_name = match static_names {
            Some(t) => t.format_class_ty(module, *rcid),
            None => format_static_class_ty(module, *rcid),
        };
        return format_single_static_enum_const(module, &enum_name, info, const_id);
    }
    let rcls = module.class(*rcid)?;
    let rdesc = sym_str(module, rcls.descriptor);
    if let Some(elem_desc) = rdesc.strip_prefix('[')
        && elem_desc.starts_with('L')
    {
        let enum_cid = match static_names {
            Some(t) => t.desc_to_cid().get(elem_desc).copied(),
            None => (0..module.classes.len())
                .filter_map(|i| u32::try_from(i).ok().map(ClassId::new))
                .find(|&cid| {
                    module
                        .class(cid)
                        .is_some_and(|c| sym_str(module, c.descriptor) == elem_desc)
                }),
        }?;
        let mut owned_elem_info = None;
        let info =
            lookup_static_base_enum_info(module, static_names, enum_cid, &mut owned_elem_info)?;
        let enum_name = match static_names {
            Some(t) => t.format_class_ty(module, enum_cid),
            None => format_static_class_ty(module, enum_cid),
        };
        match module.consts.get(const_id)? {
            erek_ir::ConstView::ArrayLiteral(items)
            | erek_ir::ConstView::TypedArrayLiteral { items, .. } => {
                let mut parts = Vec::with_capacity(items.len());
                for &ecid in items {
                    let s = format_single_static_enum_const(module, &enum_name, info, ecid)
                        .or_else(|| crate::consts::render_const_static_child(module, ecid))?;
                    parts.push(s);
                }
                return Some(format!("[{}]", parts.join(", ")));
            }
            _ => {}
        }
    }
    None
}

fn try_emit_static_base_enum(
    module: &Module,
    static_names: Option<&StaticNameTable>,
    cid: ClassId,
    _cls: &ClassData,
    class_name: &str,
    export_kw: &str,
    out: &mut String,
) -> bool {
    let mut owned_info = None;
    let Some(info) = lookup_static_base_enum_info(module, static_names, cid, &mut owned_info)
    else {
        return false;
    };
    out.push_str(&format!("{export_kw}enum {class_name} {{\n"));
    for (idx, (_, mname, init_s)) in info.members.iter().enumerate() {
        let comma = if idx + 1 < info.members.len() {
            ","
        } else {
            ""
        };
        out.push_str(&format!("  {mname} = {init_s}{comma}\n"));
    }
    out.push_str("}\n");
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{Expr, Lit};
    use crate::recover::Stmt;
    use crate::structure::{Leaf, SNode};

    #[test]
    fn definite_assignment_intersects_both_if_arms_across_nested_loops() {
        let new_foo = || Expr::Call {
            callee: Box::new(Expr::Ident("Foo".to_string())),
            this: None,
            args: Vec::new(),
            kind: erek_ir::op::CallKind::New,
        };
        let use_x = || {
            SNode::Stmts(vec![Leaf::Raw(Stmt::Expr(Expr::Call {
                callee: Box::new(Expr::Ident("consume".to_string())),
                this: None,
                args: vec![Expr::Ident("x".to_string())],
                kind: erek_ir::op::CallKind::Direct,
            }))])
        };
        let loop_after_assign = || SNode::While {
            label: None,
            cond: Some(Expr::Ident("k".to_string())),
            body: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::Expr(Expr::Lit(
                Lit::Int64(0),
            )))])],
        };

        // `if (c) { x = new Foo(); while (k) { ... } } else { consume(x); }`
        // `x` is NOT definitely assigned on the `else` arm even though `while (k)`
        // follows `x = new Foo()` inside the `then` arm.
        let missing_else_assign = vec![SNode::If {
            cond: Expr::Ident("c".to_string()),
            then: vec![
                SNode::Stmts(vec![Leaf::Assign {
                    target: "x".to_string(),
                    value: new_foo(),
                }]),
                loop_after_assign(),
            ],
            otherwise: vec![use_x()],
        }];
        assert!(!is_definitely_assigned_before_read(
            &missing_else_assign,
            "x"
        ));

        // Both arms assign `x` before `consume(x)`: definitely assigned.
        let both_arms_assign = vec![
            SNode::If {
                cond: Expr::Ident("c".to_string()),
                then: vec![
                    SNode::Stmts(vec![Leaf::Assign {
                        target: "x".to_string(),
                        value: new_foo(),
                    }]),
                    loop_after_assign(),
                ],
                otherwise: vec![SNode::Stmts(vec![Leaf::Assign {
                    target: "x".to_string(),
                    value: new_foo(),
                }])],
            },
            use_x(),
        ];
        assert!(is_definitely_assigned_before_read(&both_arms_assign, "x"));
    }

    #[test]
    fn cctor_field_hoist_enforces_declaration_rank_order_for_effectful_initializers() {
        // Class declares `[b, a]` (`rank[b] = 0, rank[a] = 1`), while `<cctor>` executes
        // `C.a = f(); C.b = g();`. `a` (`rank = 1`) hoists, and `b` (`rank = 0 <= 1`) MUST NOT
        // hoist ahead of `a = f()`, remaining in `<cctor>` (`static { C.b = g(); }`)!
        let static_fields = HashSet::from(["a".to_string(), "b".to_string()]);
        let const_init_fields = HashSet::new();
        let field_emit_rank = HashMap::from([("b".to_string(), 0usize), ("a".to_string(), 1usize)]);
        let non_own = HashSet::new();
        let mut body = vec![SNode::Stmts(vec![
            Leaf::Raw(Stmt::StoreProp {
                object: Expr::Ident("C".to_string()),
                name: "a".to_string(),
                dot_legal: true,
                value: Expr::Call {
                    callee: Box::new(Expr::Ident("f".to_string())),
                    this: None,
                    args: Vec::new(),
                    kind: erek_ir::op::CallKind::Direct,
                },
                own: false,
            }),
            Leaf::Raw(Stmt::StoreProp {
                object: Expr::Ident("C".to_string()),
                name: "b".to_string(),
                dot_legal: true,
                value: Expr::Call {
                    callee: Box::new(Expr::Ident("g".to_string())),
                    this: None,
                    args: Vec::new(),
                    kind: erek_ir::op::CallKind::Direct,
                },
                own: false,
            }),
        ])];
        let mut hoisted = HashMap::new();
        hoist_cctor_static_field_inits(
            FuncId::new(0),
            "C",
            &static_fields,
            &const_init_fields,
            &field_emit_rank,
            &non_own,
            &mut body,
            &mut hoisted,
            None,
        );
        assert!(hoisted.contains_key("a"));
        assert!(
            !hoisted.contains_key("b"),
            "out-of-declaration-order effectful `C.b = g()` must stay in `static {{ ... }}`"
        );
        assert_eq!(body.len(), 1);

        // Conversely, pure literal initializers `C.a = 1; C.b = 2;` are order-invariant and BOTH hoist.
        let mut pure_body = vec![SNode::Stmts(vec![
            Leaf::Raw(Stmt::StoreProp {
                object: Expr::Ident("C".to_string()),
                name: "a".to_string(),
                dot_legal: true,
                value: Expr::Lit(Lit::Int64(1)),
                own: false,
            }),
            Leaf::Raw(Stmt::StoreProp {
                object: Expr::Ident("C".to_string()),
                name: "b".to_string(),
                dot_legal: true,
                value: Expr::Lit(Lit::Int64(2)),
                own: false,
            }),
        ])];
        let mut pure_hoisted = HashMap::new();
        hoist_cctor_static_field_inits(
            FuncId::new(0),
            "C",
            &static_fields,
            &const_init_fields,
            &field_emit_rank,
            &non_own,
            &mut pure_body,
            &mut pure_hoisted,
            None,
        );
        assert!(pure_hoisted.contains_key("a") && pure_hoisted.contains_key("b"));
        assert!(pure_body.is_empty());
    }
}
