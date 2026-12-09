//! Typed ArkTS 1.2 (`Dialect::StaticArkTS`) surface printer and `--split-modules`
//! package splitter (`#68`).
//!
//! Completely isolated from `Dialect::DynamicEcma` emission so dynamic JS/TS
//! output is 100% untouched. Every traversal uses explicit heap workstacks and
//! deterministic index / `BTreeMap` / `BTreeSet` ordering (`N20`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::Write;

use erek_ir::function::FunctionData;
use erek_ir::id::{ClassId, FieldId, FuncId};
use erek_ir::module::{
    AnnValue, Annotation, ClassData, Dialect, FieldData, FuncRole, FunctionKind, Modifiers, Module,
};
use erek_ir::op::Op;
use erek_ir::ty::{StaticTy, Ty};
use rayon::prelude::*;

use crate::consts::{lit_of, render_lit_ex, render_pool_string, sym_str};
use crate::emit::{
    BatchLimits, DecompileExtension, DecompileStats, EmitOptions, Emitter, PreparedFunc,
    accumulate_decompile_stats, escaped_temps, func_inst_weight, prepare_func_only,
};
use crate::expr::{ArrayElem, Expr, Lit};
use crate::folds::expr_children;
use crate::legalize::{Legalizer, is_legal_ident, sanitize};
use crate::names::DecompileIndex;
use crate::recover::{RecoveredFunc, Stmt};
use crate::split::{SplitFile, SplitFileKind, SplitPathPolicy};
use crate::static_folds::{
    collect_class_and_element_classes, collect_ty_referenced_classes,
    format_static_async_return_ty, format_static_class_ty, format_static_ty,
    is_internal_async_annotation_desc, is_static_async_func, is_static_global_class,
    is_stdlib_or_runtime_stripped_desc, sanitize_static_field_name, static_field_raw_name,
};
use crate::structure::{Leaf, SNode};

/// Stream a `Dialect::StaticArkTS` module as typed ArkTS 1.2 source text to `out`.
pub(crate) fn decompile_static_module_to_writer_with_limits<W: Write>(
    module: &Module,
    opts: &EmitOptions,
    limits: BatchLimits,
    out: &mut W,
) -> std::io::Result<DecompileStats> {
    let index = DecompileIndex::build(module);
    let unit_classes = collect_emittable_static_classes(module, opts, &index);
    let direct_fields = collect_directly_accessed_fields(module, &index);

    out.write_all(
        b"// Decompiled by erek-decompile (erek) \xe2\x80\x94 ArkTS 1.2 Static emitter (#68).\n",
    )?;
    out.write_all(
        b"// Fallback honesty: `/* fallback Op \xe2\x80\xa6 */` marks unrecoverable ops; `/* elided \xe2\x80\xa6 */` marks deliberately dropped compiler guards.\n",
    )?;

    let mut em = new_static_emitter(module, Some(&index), opts);
    let mut text = String::new();
    emit_static_compilation_unit(
        &mut em,
        &index,
        &unit_classes,
        &direct_fields,
        None,
        limits,
        &mut text,
    );
    if !text.is_empty() {
        out.write_all(b"\n")?;
        out.write_all(text.as_bytes())?;
    }
    Ok(em.stats)
}

/// Planned `.ets` compilation unit for `decompile_module_split` under
/// `Dialect::StaticArkTS`.
struct StaticSplitUnit {
    rel_path: String,
    record_name: String,
    classes: Vec<ClassId>,
}

/// Partition and stream a `Dialect::StaticArkTS` module by package prefix into
/// `.ets` files (`#68` §2).
pub(crate) fn decompile_static_module_split_each_with_limits<F, E>(
    module: &Module,
    opts: &EmitOptions,
    limits: BatchLimits,
    mut on_file: F,
) -> Result<DecompileStats, E>
where
    F: FnMut(SplitFile) -> Result<(), E>,
{
    let policy = opts
        .split_policy
        .as_ref()
        .unwrap_or(&SplitPathPolicy::STANDARD);
    let ext = opts
        .extension
        .as_deref()
        .and_then(DecompileExtension::default_split_ext)
        .unwrap_or("ets");
    let suppress_preamble = opts
        .extension
        .as_deref()
        .is_some_and(DecompileExtension::suppress_split_preamble);
    let path_map = opts.record_path_map.as_deref().filter(|m| !m.is_empty());

    let index = DecompileIndex::build_split(module);
    let emittable = collect_emittable_static_classes(module, opts, &index);
    let direct_fields = collect_directly_accessed_fields(module, &index);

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
    let mut used_paths: BTreeSet<String> = BTreeSet::new();
    let mut cid_to_unit_idx: HashMap<ClassId, usize> = HashMap::new();

    for key in group_order {
        let Some((raw_logical, classes)) = groups.remove(&key) else {
            continue;
        };
        let restored = if let Some(map) = path_map {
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
        units.push(StaticSplitUnit {
            rel_path,
            record_name,
            classes,
        });
    }

    let unit_paths: Vec<String> = units.iter().map(|u| u.rel_path.clone()).collect();
    let mut total_stats = DecompileStats::default();

    for (unit_idx, unit) in units.into_iter().enumerate() {
        let mut em = new_static_emitter(module, Some(&index), opts);
        let mut body_text = String::new();
        let split_ctx = StaticSplitImportCtx {
            my_unit_idx: unit_idx,
            unit_paths: &unit_paths,
            cid_to_unit_idx: &cid_to_unit_idx,
        };
        emit_static_compilation_unit(
            &mut em,
            &index,
            &unit.classes,
            &direct_fields,
            Some(&split_ctx),
            limits,
            &mut body_text,
        );

        let mut full_text = String::new();
        if !suppress_preamble {
            full_text.push_str(&format!(
                "// Decompiled by erek-decompile (erek) — record `{}`.\n\n",
                unit.record_name
            ));
        }
        full_text.push_str(&body_text);
        accumulate_decompile_stats(&mut total_stats, &em.stats);
        on_file(SplitFile {
            rel_path: unit.rel_path,
            record_name: unit.record_name,
            kind: SplitFileKind::Module,
            text: full_text,
            stats: em.stats,
        })?;
    }

    Ok(total_stats)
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
) -> Emitter<'m> {
    Emitter {
        module,
        index,
        opts,
        stats: DecompileStats::default(),
        fn_names: Legalizer::new(),
        current_fn_has_fallback: false,
        current_kind: FunctionKind::Function,
        current_dialect: Dialect::StaticArkTS,
        current_stmt_indent: 0,
        class_depth: 0,
        hoisted: BTreeSet::new(),
        module_predecls: BTreeSet::new(),
        prepared: BTreeMap::new(),
        emitting_funcs: HashSet::new(),
        sugar_components: HashMap::new(),
        ts_enums: BTreeMap::new(),
        active_ts_decorators: BTreeMap::new(),
        split_rewrite: None,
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
        let cid = ClassId::new(ci as u32);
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
        let fid = FuncId::new(fi as u32);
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
                vec![(f, prepare_func_only(module, Some(index), f, false))]
            } else {
                batch
                    .into_par_iter()
                    .map(|f| (f, prepare_func_only(module, Some(index), f, false)))
                    .collect()
            }
        })
        .collect()
}

fn emit_static_compilation_unit(
    em: &mut Emitter<'_>,
    index: &DecompileIndex,
    unit_classes: &[ClassId],
    direct_fields: &HashSet<(ClassId, FieldId)>,
    split_ctx: Option<&StaticSplitImportCtx<'_>>,
    limits: BatchLimits,
    out: &mut String,
) {
    let module = em.module;
    for batch in prepare_static_unit_funcs(module, index, unit_classes, limits) {
        em.prepared.extend(batch);
    }

    let mut sections: Vec<String> = Vec::new();

    // 1. Deterministic `import` header (`N20`).
    let import_block = build_static_imports(module, index, unit_classes, split_ctx);
    if !import_block.is_empty() {
        sections.push(import_block);
    }

    // 2. Emit `ClassRole::Normal` interfaces / annotations / classes first,
    //    then `ClassRole::Global` (`*ETSGLOBAL;`) top-level declarations & statements.
    for &cid in unit_classes {
        if !is_static_global_class(module, cid) {
            let mut cls_buf = String::new();
            emit_static_normal_class(em, index, cid, direct_fields, &mut cls_buf);
            let trimmed = cls_buf.trim_end().to_string();
            if !trimmed.is_empty() {
                sections.push(trimmed);
            }
        }
    }

    for &cid in unit_classes {
        if is_static_global_class(module, cid) {
            let mut glob_buf = String::new();
            emit_static_global_class(em, index, cid, &mut glob_buf);
            let trimmed = glob_buf.trim_end().to_string();
            if !trimmed.is_empty() {
                sections.push(trimmed);
            }
        }
    }

    if !sections.is_empty() {
        out.push_str(&sections.join("\n\n"));
        out.push('\n');
    }
}

// ── Deterministic `import` Collection (`N20`) ────────────────────────────────

fn build_static_imports(
    module: &Module,
    index: &DecompileIndex,
    unit_classes: &[ClassId],
    split_ctx: Option<&StaticSplitImportCtx<'_>>,
) -> String {
    let unit_set: HashSet<ClassId> = unit_classes.iter().copied().collect();
    let mut desc_to_cid: HashMap<String, ClassId> = HashMap::with_capacity(module.classes.len());
    for (ci, cls) in module.classes.iter().enumerate() {
        let d = sym_str(module, cls.descriptor);
        if !d.is_empty() {
            desc_to_cid
                .entry(d)
                .or_insert_with(|| ClassId::new(ci as u32));
        }
    }

    let mut ref_classes: BTreeSet<ClassId> = BTreeSet::new();
    // `(global_owner_cid, imported_symbol_name)`
    let mut ref_global_syms: BTreeSet<(ClassId, String)> = BTreeSet::new();

    let mut funcs_to_scan: Vec<FuncId> = Vec::new();
    let mut seen_funcs: HashSet<FuncId> = HashSet::new();

    for &cid in unit_classes {
        let Some(cls) = module.class(cid) else {
            continue;
        };
        if let Some(scid) = cls.super_class {
            collect_class_and_element_classes(module, scid, &desc_to_cid, &mut ref_classes);
        }
        for &icid in &cls.interfaces {
            collect_class_and_element_classes(module, icid, &desc_to_cid, &mut ref_classes);
        }
        collect_annotation_classes(module, &cls.annotations, &desc_to_cid, &mut ref_classes);

        for fld in &cls.fields {
            if fld.is_external() {
                continue;
            }
            collect_ty_referenced_classes(module, &fld.ty, &desc_to_cid, &mut ref_classes);
            collect_annotation_classes(module, &fld.annotations, &desc_to_cid, &mut ref_classes);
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
        collect_annotation_classes(module, &fd.annotations, &desc_to_cid, &mut ref_classes);
        if let Some(sig) = &fd.sig {
            for pty in &sig.param_tys {
                collect_ty_referenced_classes(module, pty, &desc_to_cid, &mut ref_classes);
            }
            if let Some(rty) = &sig.return_ty {
                collect_ty_referenced_classes(module, rty, &desc_to_cid, &mut ref_classes);
            }
        }
        for tr in &fd.try_regions {
            for c in &tr.catches {
                if let Some(tcid) = c.type_class {
                    collect_class_and_element_classes(module, tcid, &desc_to_cid, &mut ref_classes);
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
                                &desc_to_cid,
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
                            &desc_to_cid,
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
                                &desc_to_cid,
                                &mut ref_classes,
                            );
                        }
                    }
                    Op::LoadStaticField { class, field }
                    | Op::StoreStaticField { class, field, .. } => {
                        if !unit_set.contains(class) {
                            if is_static_global_class(module, *class) {
                                let raw = static_field_raw_name(module, *class, *field);
                                ref_global_syms.insert((*class, sanitize_static_field_name(&raw)));
                            } else {
                                collect_class_and_element_classes(
                                    module,
                                    *class,
                                    &desc_to_cid,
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
                                let raw = sym_str(module, cfd.name);
                                if !matches!(raw.as_str(), "<cctor>" | "<ctor>") {
                                    let peeled = raw
                                        .strip_prefix("%%get-")
                                        .or_else(|| raw.strip_prefix("%%set-"))
                                        .unwrap_or(&raw);
                                    ref_global_syms.insert((cfd.class_id, sanitize(peeled)));
                                }
                            } else if cfd.modifiers.contains(Modifiers::STATIC)
                                || cfd.kind == FunctionKind::Constructor
                            {
                                collect_class_and_element_classes(
                                    module,
                                    cfd.class_id,
                                    &desc_to_cid,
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

    // Group imported symbol names by resolved module specifier (`BTreeMap` -> `N20`).
    let mut imports_by_spec: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    for tcid in ref_classes {
        if unit_set.contains(&tcid) || index.static_lambdas.suppressed_classes.contains(&tcid) {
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
            let ident = format_static_class_ty(module, tcid);
            if is_legal_ident(&ident) {
                imports_by_spec.entry(spec).or_default().insert(ident);
            }
        }
    }

    for (gcid, sym_name) in ref_global_syms {
        if unit_set.contains(&gcid) || !is_legal_ident(&sym_name) {
            continue;
        }
        let Some(gcls) = module.class(gcid) else {
            continue;
        };
        if let Some(spec) = resolve_import_spec_for_class(module, gcid, gcls, split_ctx) {
            imports_by_spec.entry(spec).or_default().insert(sym_name);
        }
    }

    let mut lines: Vec<String> = Vec::with_capacity(imports_by_spec.len());
    for (spec, syms) in imports_by_spec {
        if syms.is_empty() {
            continue;
        }
        let joined: Vec<String> = syms.into_iter().collect();
        let quoted_spec = render_pool_string(module, &spec);
        lines.push(format!(
            "import {{ {} }} from {quoted_spec};",
            joined.join(", ")
        ));
    }
    lines.join("\n")
}

fn collect_annotation_classes(
    module: &Module,
    anns: &[Annotation],
    desc_to_cid: &HashMap<String, ClassId>,
    out: &mut BTreeSet<ClassId>,
) {
    for ann in anns {
        if let Some(acls) = module.class(ann.class) {
            let desc = sym_str(module, acls.descriptor);
            if is_internal_async_annotation_desc(&desc) || desc.starts_with("L_ES") {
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

fn emit_static_annotations(module: &Module, anns: &[Annotation], pad: &str, out: &mut String) {
    for ann in anns {
        let Some(acls) = module.class(ann.class) else {
            continue;
        };
        let desc = sym_str(module, acls.descriptor);
        if is_internal_async_annotation_desc(&desc) || desc.starts_with("L_ES") {
            continue;
        }
        let name = format_static_class_ty(module, ann.class);
        if ann.elements.is_empty() {
            out.push_str(&format!("{pad}@{name}\n"));
        } else if ann.elements.len() == 1 && sym_str(module, ann.elements[0].0) == "value" {
            let v = format_ann_value(module, &ann.elements[0].1);
            out.push_str(&format!("{pad}@{name}({v})\n"));
        } else {
            let elems: Vec<String> = ann
                .elements
                .iter()
                .map(|(k, v)| {
                    let ks = sym_str(module, *k);
                    let key = if is_legal_ident(&ks) {
                        ks
                    } else {
                        render_pool_string(module, &ks)
                    };
                    format!("{key}: {}", format_ann_value(module, v))
                })
                .collect();
            out.push_str(&format!("{pad}@{name}({{ {} }})\n", elems.join(", ")));
        }
    }
}

fn format_ann_value(module: &Module, av: &AnnValue) -> String {
    match av {
        AnnValue::Const(cid) => lit_of(module, *cid)
            .map(|l| render_lit_ex(&l, true))
            .unwrap_or_else(|| "undefined".to_string()),
        AnnValue::Class(cid) => format_static_class_ty(module, *cid),
        AnnValue::Field(cid, fid) => {
            let raw = static_field_raw_name(module, *cid, *fid);
            format!(
                "{}.{}",
                format_static_class_ty(module, *cid),
                sanitize_static_field_name(&raw)
            )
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
    if let Some(ext) = em.opts.extension.clone()
        && ext.try_emit_static_class(em, cid, out)
    {
        return;
    }

    let module = em.module;
    let Some(cls) = module.class(cid) else {
        return;
    };
    em.stats.classes += 1;
    let class_name = format_static_class_ty(module, cid);
    emit_static_annotations(module, &cls.annotations, "", out);

    let export_kw = if cls.modifiers.contains(Modifiers::PUBLIC) {
        "export "
    } else {
        ""
    };

    if cls.modifiers.contains(Modifiers::INTERFACE) {
        emit_static_interface(em, cls, &class_name, export_kw, out);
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
        .map(|scid| format!(" extends {}", format_static_class_ty(module, scid)))
        .unwrap_or_default();

    let impl_names: Vec<String> = cls
        .interfaces
        .iter()
        .filter(|&&icid| {
            module
                .class(icid)
                .is_none_or(|icls| sym_str(module, icls.descriptor) != "Lstd/core/Object;")
        })
        .map(|&icid| format_static_class_ty(module, icid))
        .collect();
    let implements_clause = if impl_names.is_empty() {
        String::new()
    } else {
        format!(" implements {}", impl_names.join(", "))
    };

    out.push_str(&format!(
        "{export_kw}{mod_kw}class {class_name}{extends_clause}{implements_clause} {{\n"
    ));

    // Partition class methods into `<cctor>`, `<ctor>`s, and regular/accessor methods.
    let mut cctor_fid: Option<FuncId> = None;
    let mut ctor_fids: Vec<FuncId> = Vec::new();
    let mut member_fids: Vec<FuncId> = Vec::new();
    let mut accessor_props: HashSet<String> = HashSet::new();

    for &fid in &cls.methods {
        if index.static_lambdas.suppressed_helpers.contains(&fid) {
            continue;
        }
        let Some(fd) = module.func(fid) else {
            continue;
        };
        if fd.is_external() {
            continue;
        }
        let mname = sym_str(module, fd.name);
        if fd.role == FuncRole::ClassStaticInit || mname == "<cctor>" {
            cctor_fid = Some(fid);
        } else if fd.kind == FunctionKind::Constructor || mname == "<ctor>" {
            ctor_fids.push(fid);
        } else {
            if let Some(prop) = mname
                .strip_prefix("%%get-")
                .or_else(|| mname.strip_prefix("%%set-"))
                && !prop.is_empty()
            {
                accessor_props.insert(prop.to_string());
            }
            member_fids.push(fid);
        }
    }

    let static_field_names: HashSet<String> = cls
        .fields
        .iter()
        .filter(|f| !f.is_external() && f.modifiers.contains(Modifiers::STATIC))
        .map(|f| sanitize_static_field_name(&sym_str(module, f.name)))
        .collect();
    let instance_field_names: HashSet<String> = cls
        .fields
        .iter()
        .filter(|f| !f.is_external() && !f.modifiers.contains(Modifiers::STATIC))
        .map(|f| sanitize_static_field_name(&sym_str(module, f.name)))
        .collect();

    // 1. Hoist leading constant/pure `<cctor>` static field stores; retain any
    //    remaining statements for `static { ... }`.
    let mut hoisted_static_inits: HashMap<String, String> = HashMap::new();
    let mut residual_cctor: Option<(FuncId, RecoveredFunc, Vec<SNode>)> = None;
    if let Some(cfid) = cctor_fid
        && module.func(cfid).is_some_and(|fd| !fd.is_bodyless())
    {
        em.stats.functions += 1;
        em.stats.class_methods += 1;
        let (rf, mut cbody) = em.func_nodes(cfid, false);
        strip_trailing_void_return(&mut cbody);
        hoist_cctor_static_field_inits(
            em,
            &class_name,
            &static_field_names,
            &mut cbody,
            &mut hoisted_static_inits,
        );
        if has_executable_snodes(&cbody) {
            residual_cctor = Some((cfid, rf, cbody));
        }
    }

    // 2. When `cls` has a single constructor, hoist parameter-independent
    //    constant `this.<field> = <const_expr>;` initializers onto instance fields.
    let mut hoisted_instance_inits: HashMap<String, String> = HashMap::new();
    let mut preconsumed_ctor: Option<(FuncId, RecoveredFunc, Vec<SNode>)> = None;
    if ctor_fids.len() == 1 {
        let ctor_fid = ctor_fids[0];
        if module.func(ctor_fid).is_some_and(|fd| !fd.is_bodyless()) {
            em.stats.functions += 1;
            em.stats.class_methods += 1;
            let (rf, mut ctor_body) = em.func_nodes(ctor_fid, false);
            strip_trailing_void_return(&mut ctor_body);
            hoist_ctor_instance_field_inits(
                em,
                &rf.params,
                &instance_field_names,
                &mut ctor_body,
                &mut hoisted_instance_inits,
            );
            preconsumed_ctor = Some((ctor_fid, rf, ctor_body));
        }
    }

    // 3. Emit typed fields.
    for (fi, fld) in cls.fields.iter().enumerate() {
        if fld.is_external() {
            continue;
        }
        let field_id = FieldId::new(fi as u32);
        let raw_fname = sym_str(module, fld.name);
        if let Some(prop) = raw_fname.strip_prefix("%%property-")
            && accessor_props.contains(prop)
            && !direct_fields.contains(&(cid, field_id))
        {
            continue;
        }
        emit_static_class_field(
            module,
            fld,
            &raw_fname,
            &hoisted_static_inits,
            &hoisted_instance_inits,
            "  ",
            out,
        );
    }

    // 4. Emit `static { ... }` when `<cctor>` had non-trivial initialization statements.
    if let Some((cfid, rf, cbody)) = residual_cctor {
        out.push_str("  static {\n");
        em.emit_prepared_static_body(cfid, &rf, &cbody, 2, out);
        out.push_str("  }\n");
    }

    // 5. Emit constructors (`constructor(...) { ... }`).
    if let Some((ctor_fid, rf, ctor_body)) = preconsumed_ctor {
        if !should_omit_default_empty_ctor(module, cls, ctor_fid, &ctor_body)
            && let Some(fd) = module.func(ctor_fid)
        {
            emit_static_class_method_with_body(em, fd, ctor_fid, &rf, &ctor_body, "  ", 1, out);
        }
    } else {
        for ctor_fid in ctor_fids {
            let Some(fd) = module.func(ctor_fid) else {
                continue;
            };
            em.stats.functions += 1;
            em.stats.class_methods += 1;
            if fd.is_bodyless() {
                emit_static_bodyless_member(em, fd, ctor_fid, "  ", false, out);
            } else {
                let (rf, mut ctor_body) = em.func_nodes(ctor_fid, false);
                strip_trailing_void_return(&mut ctor_body);
                if !should_omit_default_empty_ctor(module, cls, ctor_fid, &ctor_body) {
                    emit_static_class_method_with_body(
                        em, fd, ctor_fid, &rf, &ctor_body, "  ", 1, out,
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
        em.stats.functions += 1;
        em.stats.class_methods += 1;
        if fd.is_bodyless()
            || fd
                .modifiers
                .intersects(Modifiers::ABSTRACT.union(Modifiers::NATIVE))
        {
            emit_static_bodyless_member(em, fd, fid, "  ", false, out);
        } else {
            let (rf, mut body) = em.func_nodes(fid, false);
            if is_void_static_func(module, fid) {
                strip_trailing_void_return(&mut body);
            }
            emit_static_class_method_with_body(em, fd, fid, &rf, &body, "  ", 1, out);
        }
    }

    out.push_str("}\n");
}

fn emit_static_interface(
    em: &mut Emitter<'_>,
    cls: &ClassData,
    interface_name: &str,
    export_kw: &str,
    out: &mut String,
) {
    let module = em.module;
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
        .map(|&icid| format_static_class_ty(module, icid))
        .collect();
    let extends_clause = if bases.is_empty() {
        String::new()
    } else {
        format!(" extends {}", bases.join(", "))
    };

    out.push_str(&format!(
        "{export_kw}{kw} {interface_name}{extends_clause} {{\n"
    ));

    for fld in &cls.fields {
        if fld.is_external() {
            continue;
        }
        emit_static_annotations(module, &fld.annotations, "  ", out);
        let raw_name = sym_str(module, fld.name);
        let fname =
            sanitize_static_field_name(raw_name.strip_prefix("%%property-").unwrap_or(&raw_name));
        let ro = if fld
            .modifiers
            .intersects(Modifiers::READONLY.union(Modifiers::FINAL))
        {
            "readonly "
        } else {
            ""
        };
        let ty_s = format_static_ty(module, &fld.ty);
        if let Some(init_s) = format_field_const_init(module, fld) {
            out.push_str(&format!("  {ro}{fname}: {ty_s} = {init_s};\n"));
        } else {
            out.push_str(&format!("  {ro}{fname}: {ty_s};\n"));
        }
    }

    for &fid in &cls.methods {
        let Some(fd) = module.func(fid) else {
            continue;
        };
        if fd.is_external() {
            continue;
        }
        let mname = sym_str(module, fd.name);
        if matches!(mname.as_str(), "<ctor>" | "<cctor>") {
            continue;
        }
        em.stats.functions += 1;
        em.stats.class_methods += 1;
        if fd.is_bodyless() || fd.modifiers.contains(Modifiers::ABSTRACT) {
            emit_static_bodyless_member(em, fd, fid, "  ", true, out);
        } else {
            let (rf, mut body) = em.func_nodes(fid, false);
            if is_void_static_func(module, fid) {
                strip_trailing_void_return(&mut body);
            }
            emit_static_class_method_with_body(em, fd, fid, &rf, &body, "  ", 1, out);
        }
    }

    out.push_str("}\n");
}

fn emit_static_class_field(
    module: &Module,
    fld: &FieldData,
    raw_fname: &str,
    hoisted_static_inits: &HashMap<String, String>,
    hoisted_instance_inits: &HashMap<String, String>,
    pad: &str,
    out: &mut String,
) {
    emit_static_annotations(module, &fld.annotations, pad, out);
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
    let ro_kw = if fld
        .modifiers
        .intersects(Modifiers::READONLY.union(Modifiers::FINAL))
    {
        "readonly "
    } else {
        ""
    };
    let ty_s = format_static_ty(module, &fld.ty);
    let init_opt = format_field_const_init(module, fld).or_else(|| {
        if is_static {
            hoisted_static_inits.get(&fname).cloned()
        } else {
            hoisted_instance_inits.get(&fname).cloned()
        }
    });
    if let Some(init_s) = init_opt {
        out.push_str(&format!(
            "{pad}{vis}{static_kw}{ro_kw}{fname}: {ty_s} = {init_s};\n"
        ));
    } else {
        out.push_str(&format!("{pad}{vis}{static_kw}{ro_kw}{fname}: {ty_s};\n"));
    }
}

fn format_field_const_init(module: &Module, fld: &FieldData) -> Option<String> {
    let cid = fld.initial_value?;
    let lit = lit_of(module, cid)?;
    if matches!(fld.ty, Ty::Static(StaticTy::U1)) {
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
    Some(render_lit_ex(&lit, true))
}

fn format_static_member_header(
    em: &Emitter<'_>,
    fd: &FunctionData,
    fid: FuncId,
    rf: &RecoveredFunc,
    in_interface: bool,
) -> String {
    let module = em.module;
    let raw_name = sym_str(module, fd.name);
    let vis = if in_interface {
        ""
    } else if fd.modifiers.contains(Modifiers::PRIVATE) {
        "private "
    } else if fd.modifiers.contains(Modifiers::PROTECTED) {
        "protected "
    } else {
        ""
    };
    let is_ctor = fd.kind == FunctionKind::Constructor || raw_name == "<ctor>";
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

    let (params, ret) = em.format_static_params_ret(rf);

    if is_ctor {
        return format!("{vis}constructor({params})");
    }
    if let Some(prop) = raw_name.strip_prefix("%%get-")
        && !prop.is_empty()
    {
        let p = sanitize_static_field_name(prop);
        return format!("{vis}{static_kw}{abstract_kw}{native_kw}get {p}({params}){ret}");
    }
    if fd.kind == FunctionKind::Getter {
        let p = sanitize_static_field_name(&raw_name);
        return format!("{vis}{static_kw}{abstract_kw}{native_kw}get {p}({params}){ret}");
    }
    if let Some(prop) = raw_name.strip_prefix("%%set-")
        && !prop.is_empty()
    {
        let p = sanitize_static_field_name(prop);
        return format!("{vis}{static_kw}{abstract_kw}{native_kw}set {p}({params})");
    }
    if fd.kind == FunctionKind::Setter {
        let p = sanitize_static_field_name(&raw_name);
        return format!("{vis}{static_kw}{abstract_kw}{native_kw}set {p}({params})");
    }

    let is_async = matches!(rf.kind, FunctionKind::Async | FunctionKind::AsyncArrow)
        || is_static_async_func(module, fid);
    let async_kw = if is_async { "async " } else { "" };
    let clean_name = if is_legal_ident(&raw_name) {
        raw_name
    } else {
        sanitize(&raw_name)
    };
    format!("{vis}{static_kw}{abstract_kw}{native_kw}{async_kw}{clean_name}({params}){ret}")
}

fn emit_static_bodyless_member(
    em: &Emitter<'_>,
    fd: &FunctionData,
    fid: FuncId,
    pad: &str,
    in_interface: bool,
    out: &mut String,
) {
    emit_static_annotations(em.module, &fd.annotations, pad, out);
    let rf = match em.index {
        Some(idx) => crate::recover::recover_func_with_index(em.module, fid, idx),
        None => crate::recover::recover_func(em.module, fid),
    };
    let header = format_static_member_header(em, fd, fid, &rf, in_interface);
    out.push_str(&format!("{pad}{header};\n"));
}

#[allow(
    clippy::too_many_arguments,
    reason = "class method emitter threads function metadata, recovered params, structured body, and indentation"
)]
fn emit_static_class_method_with_body(
    em: &mut Emitter<'_>,
    fd: &FunctionData,
    fid: FuncId,
    rf: &RecoveredFunc,
    body: &[SNode],
    pad: &str,
    indent: usize,
    out: &mut String,
) {
    emit_static_annotations(em.module, &fd.annotations, pad, out);
    let header = format_static_member_header(em, fd, fid, rf, false);
    out.push_str(&format!("{pad}{header} {{\n"));
    em.class_depth += 1;
    em.emit_prepared_static_body(fid, rf, body, indent + 1, out);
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
    let Some(cls) = module.class(cid) else {
        return;
    };

    let mut init_fids: Vec<FuncId> = Vec::new();
    let mut fn_fids: Vec<FuncId> = Vec::new();
    for &fid in &cls.methods {
        if index.static_lambdas.suppressed_helpers.contains(&fid) {
            continue;
        }
        let Some(fd) = module.func(fid) else {
            continue;
        };
        if fd.is_external() {
            continue;
        }
        let mname = sym_str(module, fd.name);
        if fd.role == FuncRole::ModuleInit
            || fd.role == FuncRole::ClassStaticInit
            || mname == "<cctor>"
        {
            init_fids.push(fid);
        } else {
            fn_fids.push(fid);
        }
    }

    let global_field_names: HashSet<String> = cls
        .fields
        .iter()
        .filter(|f| !f.is_external())
        .map(|f| sanitize_static_field_name(&sym_str(module, f.name)))
        .collect();

    let mut hoisted_global_inits: HashMap<String, String> = HashMap::new();
    let mut residual_inits: Vec<(FuncId, RecoveredFunc, Vec<SNode>)> = Vec::new();
    for ifid in init_fids {
        if module.func(ifid).is_some_and(|fd| !fd.is_bodyless()) {
            em.stats.functions += 1;
            let (rf, mut ibody) = em.func_nodes(ifid, true);
            strip_trailing_void_return(&mut ibody);
            hoist_global_field_inits(
                em,
                &global_field_names,
                &mut ibody,
                &mut hoisted_global_inits,
            );
            if has_executable_snodes(&ibody) {
                residual_inits.push((ifid, rf, ibody));
            }
        }
    }

    // 1. Top-level `*ETSGLOBAL;` fields (`[export] let|const name: Ty [= init];`).
    let mut emitted_any_field = false;
    for fld in &cls.fields {
        if fld.is_external() {
            continue;
        }
        emit_static_annotations(module, &fld.annotations, "", out);
        let export_kw = if fld.modifiers.contains(Modifiers::PUBLIC) {
            "export "
        } else {
            ""
        };
        let decl_kw = if fld
            .modifiers
            .intersects(Modifiers::READONLY.union(Modifiers::FINAL))
        {
            "const"
        } else {
            "let"
        };
        let fname = sanitize_static_field_name(&sym_str(module, fld.name));
        let ty_s = format_static_ty(module, &fld.ty);
        let init_opt = format_field_const_init(module, fld)
            .or_else(|| hoisted_global_inits.get(&fname).cloned());
        if let Some(init_s) = init_opt {
            out.push_str(&format!(
                "{export_kw}{decl_kw} {fname}: {ty_s} = {init_s};\n"
            ));
        } else {
            out.push_str(&format!("{export_kw}{decl_kw} {fname}: {ty_s};\n"));
        }
        emitted_any_field = true;
    }

    // 2. Top-level functions (`[export] [async] [native] function foo(...): Ret`).
    for (idx_fn, fid) in fn_fids.into_iter().enumerate() {
        let Some(fd) = module.func(fid) else {
            continue;
        };
        if emitted_any_field || idx_fn > 0 {
            out.push('\n');
        }
        em.stats.functions += 1;
        emit_static_annotations(module, &fd.annotations, "", out);
        let export_kw = if fd.modifiers.contains(Modifiers::PUBLIC) {
            "export "
        } else {
            ""
        };
        let native_kw = if fd.modifiers.contains(Modifiers::NATIVE) {
            "native "
        } else {
            ""
        };
        let raw_name = sym_str(module, fd.name);
        let fn_name = if is_legal_ident(&raw_name) {
            raw_name
        } else {
            sanitize(&raw_name)
        };

        if fd.is_bodyless() || fd.modifiers.contains(Modifiers::NATIVE) {
            let rf = match em.index {
                Some(idx) => crate::recover::recover_func_with_index(module, fid, idx),
                None => crate::recover::recover_func(module, fid),
            };
            let is_async = matches!(rf.kind, FunctionKind::Async | FunctionKind::AsyncArrow)
                || is_static_async_func(module, fid);
            let async_kw = if is_async { "async " } else { "" };
            let (params, ret) = em.format_static_params_ret(&rf);
            out.push_str(&format!(
                "{export_kw}{async_kw}{native_kw}function {fn_name}({params}){ret};\n"
            ));
        } else {
            let (rf, mut body) = em.func_nodes(fid, true);
            let is_async = matches!(rf.kind, FunctionKind::Async | FunctionKind::AsyncArrow)
                || is_static_async_func(module, fid);
            if !is_async && is_void_static_func(module, fid) {
                strip_trailing_void_return(&mut body);
            }
            let async_kw = if is_async { "async " } else { "" };
            let (params, ret) = em.format_static_params_ret(&rf);
            out.push_str(&format!(
                "{export_kw}{async_kw}{native_kw}function {fn_name}({params}){ret} {{\n"
            ));
            em.emit_prepared_static_body(fid, &rf, &body, 1, out);
            out.push_str("}\n");
        }
    }

    // 3. Residual top-level `FuncRole::ModuleInit` (`<cctor>`) statements.
    for (ifid, rf, ibody) in residual_inits {
        if let Some(ext) = em.opts.extension.clone()
            && ext.try_emit_module_init(em, ifid, out)
        {
            continue;
        }
        if !out.is_empty() && !out.ends_with("\n\n") {
            out.push('\n');
        }
        em.emit_prepared_static_body(ifid, &rf, &ibody, 0, out);
    }
}

// ── Field Initializer Hoisting & Constructor Helpers ─────────────────────────

fn is_void_static_func(module: &Module, func_id: FuncId) -> bool {
    let Some(fd) = module.func(func_id) else {
        return false;
    };
    let name = sym_str(module, fd.name);
    if fd.kind == FunctionKind::Constructor
        || fd.kind == FunctionKind::Setter
        || name == "<ctor>"
        || name == "<cctor>"
        || name.starts_with("%%set-")
    {
        return true;
    }
    if is_static_async_func(module, func_id) {
        return false;
    }
    match fd.sig.as_ref().and_then(|s| s.return_ty.as_ref()) {
        Some(rty) => format_static_ty(module, rty) == "void",
        None => infer_unannotated_return_static_ty(module, func_id) == "void",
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

/// Whether `e` is a self-contained constant/literal/allocation initializer
/// referencing none of `disallowed_idents` and containing no local temps.
fn is_hoistable_field_init_expr(e: &Expr, disallowed_idents: &HashSet<String>) -> bool {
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
                if id == "this" || id == "super" || disallowed_idents.contains(id) {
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

fn hoist_cctor_static_field_inits(
    em: &mut Emitter<'_>,
    class_name: &str,
    static_fields: &HashSet<String>,
    body: &mut Vec<SNode>,
    hoisted: &mut HashMap<String, String>,
) {
    let Some(SNode::Stmts(leaves)) = body.first_mut() else {
        return;
    };
    let mut local_decls: HashSet<String> = HashSet::new();
    let mut i = 0usize;
    while i < leaves.len() {
        match &leaves[i] {
            Leaf::Raw(Stmt::Elided { .. }) => {
                i += 1;
            }
            Leaf::Raw(Stmt::StoreProp {
                object: Expr::Ident(owner),
                name,
                value,
                own: false,
                ..
            }) if owner == class_name
                && static_fields.contains(name)
                && !hoisted.contains_key(name)
                && is_hoistable_field_init_expr(value, &local_decls) =>
            {
                let field_name = name.clone();
                let val_clone = value.clone();
                let rendered = em.estr(&val_clone);
                hoisted.insert(field_name, rendered);
                leaves.remove(i);
            }
            Leaf::Raw(Stmt::Declare { name, .. }) | Leaf::Decl { name, .. } => {
                local_decls.insert(name.clone());
                break;
            }
            _ => break,
        }
    }
    if leaves.is_empty() {
        body.remove(0);
    }
}

fn hoist_global_field_inits(
    em: &mut Emitter<'_>,
    global_fields: &HashSet<String>,
    body: &mut Vec<SNode>,
    hoisted: &mut HashMap<String, String>,
) {
    let Some(SNode::Stmts(leaves)) = body.first_mut() else {
        return;
    };
    let mut local_decls: HashSet<String> = HashSet::new();
    let mut i = 0usize;
    while i < leaves.len() {
        match &leaves[i] {
            Leaf::Raw(Stmt::Elided { .. }) => {
                i += 1;
            }
            Leaf::Raw(Stmt::GlobalStore { name, value, .. })
                if global_fields.contains(name)
                    && !hoisted.contains_key(name)
                    && is_hoistable_field_init_expr(value, &local_decls) =>
            {
                let field_name = name.clone();
                let val_clone = value.clone();
                let rendered = em.estr(&val_clone);
                hoisted.insert(field_name, rendered);
                leaves.remove(i);
            }
            Leaf::Raw(Stmt::Declare { name, .. }) | Leaf::Decl { name, .. } => {
                local_decls.insert(name.clone());
                break;
            }
            _ => break,
        }
    }
    if leaves.is_empty() {
        body.remove(0);
    }
}

/// Hoist leading parameter-independent constant `this.<field> = <lit_expr>;`
/// assignments (appearing at the top of `<ctor>`, or immediately after
/// `super(...)`) onto instance field declarations while keeping parameter-driven
/// assignments (`this.x = x;`) inside `constructor(...)`.
fn hoist_ctor_instance_field_inits(
    em: &mut Emitter<'_>,
    params: &[String],
    instance_fields: &HashSet<String>,
    body: &mut Vec<SNode>,
    hoisted: &mut HashMap<String, String>,
) {
    let Some(SNode::Stmts(leaves)) = body.first_mut() else {
        return;
    };
    let disallowed: HashSet<String> = params.iter().cloned().collect();
    let mut i = 0usize;
    while i < leaves.len() {
        match &leaves[i] {
            Leaf::Raw(Stmt::Elided { .. }) => {
                i += 1;
            }
            Leaf::Raw(Stmt::Expr(Expr::Call {
                kind: erek_ir::op::CallKind::Super,
                ..
            })) if i == 0
                || leaves[..i]
                    .iter()
                    .all(|l| matches!(l, Leaf::Raw(Stmt::Elided { .. }))) =>
            {
                i += 1;
            }
            Leaf::Raw(Stmt::StoreProp {
                object: Expr::Ident(recv),
                name,
                value,
                own: false,
                ..
            }) if recv == "this"
                && instance_fields.contains(name)
                && !hoisted.contains_key(name)
                && is_pure_literal_field_init(value, &disallowed) =>
            {
                let field_name = name.clone();
                let val_clone = value.clone();
                let rendered = em.estr(&val_clone);
                hoisted.insert(field_name, rendered);
                leaves.remove(i);
            }
            _ => break,
        }
    }
    if leaves.is_empty() {
        body.remove(0);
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
        format_static_ty(self.module, ty)
    }

    /// Format a [`ClassId`] in `self.module.classes` as its ArkTS 1.2 type name.
    #[must_use]
    pub fn format_static_class_ty(&self, class_id: ClassId) -> String {
        format_static_class_ty(self.module, class_id)
    }

    /// Prepare (or consume from the batch cache) `func_id` and emit its
    /// structured ArkTS 1.2 statement body at `indent` (2 spaces per level)
    /// into `out` (`#68` §3.3).
    pub fn emit_static_method_body(&mut self, func_id: FuncId, indent: usize, out: &mut String) {
        let strip_ret = is_void_static_func(self.module, func_id);
        let (rf, mut body) = self.func_nodes(func_id, false);
        if strip_ret {
            strip_trailing_void_return(&mut body);
        }
        self.emit_prepared_static_body(func_id, &rf, &body, indent, out);
    }

    pub(crate) fn emit_prepared_static_body(
        &mut self,
        func_id: FuncId,
        rf: &RecoveredFunc,
        body: &[SNode],
        indent: usize,
        out: &mut String,
    ) {
        let prev_dialect = std::mem::replace(&mut self.current_dialect, Dialect::StaticArkTS);
        let prev_kind = std::mem::replace(&mut self.current_kind, rf.kind);
        let prev_fb = std::mem::replace(&mut self.current_fn_has_fallback, false);
        let prev_hoisted = std::mem::replace(&mut self.hoisted, escaped_temps(body));

        let pad = "  ".repeat(indent);
        for h in self.hoisted.clone() {
            if let Some(ty_s) = infer_declared_temp_static_ty(self.module, body, &h) {
                out.push_str(&format!("{pad}let {h}: {ty_s};\n"));
            } else {
                out.push_str(&format!("{pad}let {h};\n"));
            }
        }

        self.emitting_funcs.insert(func_id);
        self.emit_nodes(body, indent, out);
        self.emitting_funcs.remove(&func_id);

        if self.current_fn_has_fallback {
            self.stats.functions_with_fallbacks += 1;
        }
        self.hoisted = prev_hoisted;
        self.current_fn_has_fallback = prev_fb;
        self.current_kind = prev_kind;
        self.current_dialect = prev_dialect;
    }

    pub(crate) fn format_static_params_ret(&self, rf: &RecoveredFunc) -> (String, String) {
        let leading_cap = self
            .index
            .and_then(|idx| idx.static_lambdas.leading_captured_params.get(&rf.func))
            .copied()
            .unwrap_or(0);
        let start = (rf.hidden_params + leading_cap).min(rf.params.len());
        let visible = &rf.params[start..];
        let fd_opt = self.module.func(rf.func);
        let sig_opt = fd_opt.and_then(|fd| fd.sig.as_ref());
        let is_varargs = fd_opt.is_some_and(|fd| fd.modifiers.contains(Modifiers::VARARGS));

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
            let mut legal = Legalizer::new();
            slice
                .iter()
                .enumerate()
                .map(|(i, ty)| {
                    let slot_idx = implicit + i;
                    let pname = dbg_names
                        .and_then(|dn| {
                            if dn.len() == sig.param_tys.len() {
                                dn.get(slot_idx)
                            } else {
                                dn.get(i)
                            }
                        })
                        .map(|&s| legal.mint(&sym_str(self.module, s)))
                        .unwrap_or_else(|| legal.mint(&format!("p{slot_idx}")));
                    let ty_s = format_static_ty(self.module, ty);
                    if is_varargs && i + 1 == slice.len() && ty_s.ends_with("[]") {
                        format!("...{pname}: {ty_s}")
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
                    let ty_s = match ty_opt {
                        Some(ty) => format_static_ty(self.module, ty),
                        None => "Object".to_string(),
                    };
                    if is_varargs && i + 1 == visible.len() && ty_s.ends_with("[]") {
                        format!("...{p}: {ty_s}")
                    } else {
                        format!("{p}: {ty_s}")
                    }
                })
                .collect::<Vec<_>>()
                .join(", ")
        };

        let is_ctor = rf.kind == FunctionKind::Constructor
            || fd_opt.is_some_and(|fd| sym_str(self.module, fd.name) == "<ctor>");
        let is_setter = rf.kind == FunctionKind::Setter
            || fd_opt.is_some_and(|fd| sym_str(self.module, fd.name).starts_with("%%set-"));
        if is_ctor || is_setter {
            return (params, String::new());
        }

        let is_async = matches!(rf.kind, FunctionKind::Async | FunctionKind::AsyncArrow)
            || is_static_async_func(self.module, rf.func);
        let ret = if is_async {
            format!(
                ": {}",
                format_static_async_return_ty(
                    self.module,
                    rf.func,
                    sig_opt.and_then(|s| s.return_ty.as_ref()),
                )
            )
        } else if let Some(rty) = sig_opt.and_then(|s| s.return_ty.as_ref()) {
            format!(": {}", format_static_ty(self.module, rty))
        } else {
            format!(
                ": {}",
                infer_unannotated_return_static_ty(self.module, rf.func)
            )
        };

        (params, ret)
    }
}

fn infer_unannotated_return_static_ty(module: &Module, func_id: FuncId) -> String {
    let Some(fd) = module.func(func_id) else {
        return "void".to_string();
    };
    let mut tys: Vec<String> = Vec::new();
    for &bid in &fd.blocks {
        let Some(bl) = module.block(bid) else {
            continue;
        };
        for &iid in &bl.insts {
            if let Some(inst) = module.inst(iid)
                && let Op::Return { value: Some(v) } = &inst.op
                && let Some(val) = module.value(*v)
            {
                let s = format_static_ty(module, &val.ty);
                if s != "void" && !tys.contains(&s) {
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
        tys.join(" | ")
    }
}

pub(crate) fn infer_declared_temp_static_ty(
    module: &Module,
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
                            let s = format_static_ty(module, &val.ty);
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
