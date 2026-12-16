//! Lossless `.abc` whole-module lowering and container-preserving rewriting
//! ([`lower_lossless`], [`rewrite_lossless`], [`rewrite_lossless_owned`], `#148`).
//!
//! Consumes [`crate::LiftedAbc`] (`module` + crate-private [`AbcFidelity`]):
//! - Replays wire literal-array tags (`Integer8`, `BuiltinTypeIndex`,
//!   `EtsImplements`, `NullValue(u8)`, `Accessor(u8)`, `LiteralBufferIndex`,
//!   `static_core` `AsyncMethod`, duplicate literal arrays, and `source_offset`s)
//!   on validated per-instruction and per-field occurrences (`B1`, `B4`).
//! - Replays 4-bucket wire annotations and `ParamAnnotations` when an entity's
//!   IR annotations match its lifted snapshot, invalidating and rematerializing
//!   from current IR annotations whenever mutated (`B2`).
//! - Restores wire-only record fields (`_ESScopeNamesRecord`, `scopeNames`,
//!   `typeSummaryOffset`, `ModuleData`, `ModuleRequestPhase`, `JsonFileContent`)
//!   in place without emitting duplicate `scopeNames` / `moduleRecordIdx`
//!   fields (`B3`).

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

use erek_abc::isa::EntityKind;
use erek_abc::model::{
    Annotations, ES_MODULE_RECORD_DESCRIPTOR, MODULE_RECORD_IDX_FIELD, MODULE_REQUEST_PHASE_FIELD,
    ParamAnnotations, SCOPE_NAMES_FIELD,
};
use erek_abc::{
    AccessFlags, Class, Field, FieldIdx, FieldValue, File, FileType, LiteralArray, LiteralArrayIdx,
    Method, MethodIdx, SourceLang as FileSourceLang, StringId, StringPool, Type, Version,
};
use erek_ir::{
    Annotation as IrAnnotation, ClassData, ClassId, ConstId, Dialect, FieldData, FuncId,
    FunctionKind as IrFunctionKind, Modifiers, Module,
};
use rayon::prelude::*;

use super::materialize::Materializer;
use super::metadata::{
    build_annotations, build_dynamic_field_init_value, build_dynamic_method_proto,
    build_field_shell, build_method_shell, build_module_data, build_single_annotation,
    function_kind_to_file, is_external_class, modifiers_to_access_flags, source_lang_to_file,
    ty_to_file,
};
use super::{
    PreparedDebugTables, SLOT_NUMBER_ANN_DESC, SLOT_NUMBER_ELEM, build_lower_batches,
    compute_field_indices, compute_func_method_indices, ensure_global_class,
    ensure_slot_number_ann_record, ensure_slot_number_ann_record_in_parts,
    file_has_standalone_module_data, finalize_method_debug, intern_sym, is_array_ref_field_type,
    is_literal_array_field_const, prepare_debug_tables, remap_existing_field_indices,
    remap_existing_method_indices, strip_method_slot_annotation,
    sync_explicit_dynamic_call_type_annotation, sync_method_slot_annotation,
    validate_and_resolve_standalone_es_module, validate_dynamic_bodyless_functions,
};
use crate::fidelity::{
    AbcFidelity, FidelityAnnBucket, FidelityEntityAnnotations, FidelityFieldRole,
    FidelityFieldTemplate, FidelityFieldValue, FidelityMethodTemplate, LiftedAbc,
    LiteralTemplateValidator, LosslessLitMaterializer, ValidOccurrences,
};
use crate::lower::isel::SymbolicLiteral;
use crate::lower::layout::LayoutResult;
use crate::lower::method_body::BaseEntityIndex;
use crate::lower::{LowerError, LowerOptions, lower_function_with_occurrences};

/// Standalone lossless lowering of a [`LiftedAbc`] into a complete, encodable
/// [`File`] at the source container's [`Version`] (`#148`).
///
/// Replays all referenced wire literal arrays and literal-array fields (keeping
/// wire tags such as `Integer8`, `BuiltinTypeIndex`, `EtsImplements`,
/// `LiteralBufferIndex`, and `AsyncMethod`, as well as per-occurrence duplicate
/// literal-array slots), 4-bucket wire annotations, [`ParamAnnotations`],
/// wire-only record fields, and `Dialect::Static` container visibility/export
/// metadata into a fresh [`File`], while materializing mutated or synthesized IR
/// constructs cleanly. Unreferenced orphan literal arrays and original file
/// header byte offsets belong strictly to container-preserving
/// [`rewrite_lossless`] / [`rewrite_lossless_owned`].
///
/// Returns [`LowerError::IncompatibleLosslessVersion`] when
/// `version != lifted_source_version` (`M5`), and
/// [`LowerError::IncompatibleLosslessDialect`] if `lifted.module.dialect` was
/// mutated away from the lifted container's dialect; use [`crate::lower_module`]
/// on `&lifted.module` for intentional cross-version retargeting.
///
/// # Bodyless Method Representability (`Dialect::DynamicEcma` vs. `Dialect::StaticArkTS`)
///
/// On `Dialect::StaticArkTS`, bodyless (`blocks.is_empty()`) declarations may
/// carry [`Modifiers::ABSTRACT`], [`Modifiers::NATIVE`], or external linkage
/// (`is_external = true` / [`Modifiers::EXTERNAL`]). On `Dialect::DynamicEcma`,
/// `libpandafile` reserves `MethodItem::access_flags[8..15]` (`0xFF00`) for
/// `FunctionKind`, so bodyless declarations are representable solely as external
/// `ForeignMethodItem`s (`is_external = true` or [`Modifiers::EXTERNAL`]);
/// non-external `Modifiers::ABSTRACT` / `Modifiers::NATIVE` bodyless declarations
/// return [`LowerError::UnsupportedInstruction`], and non-bodyless empty
/// functions return [`LowerError::EmptyFunction`].
pub fn lower_lossless(
    lifted: &LiftedAbc,
    version: Version,
    options: LowerOptions,
) -> Result<File, LowerError> {
    if version != lifted.fidelity.version {
        return Err(LowerError::IncompatibleLosslessVersion {
            expected: lifted.fidelity.version,
            requested: version,
        });
    }
    if lifted.module.dialect != lifted.fidelity.lifted_dialect {
        return Err(LowerError::IncompatibleLosslessDialect {
            expected: lifted.fidelity.lifted_dialect,
            actual: lifted.module.dialect,
        });
    }
    if lifted.module.dialect == Dialect::StaticArkTS {
        return crate::lower::static_lower::container::lower_static_lossless(
            lifted, version, options,
        );
    }
    crate::lower::reject_static_dialect_module(&lifted.module)?;
    lower_dynamic_lossless(lifted, version, options)
}

/// Lossless container-preserving rewrite of a cloned `base_file` from
/// [`LiftedAbc`] (`#148`).
///
/// Validates `base_file` once against [`LiftedAbc`]'s structural fingerprint
/// and base class/method-owner prefix **before** cloning or clearing any method
/// bodies, returning [`LowerError::IncompatibleBaseFile`] on mismatch (`B4`).
pub fn rewrite_lossless(
    lifted: &LiftedAbc,
    base_file: &File,
    options: LowerOptions,
) -> Result<File, LowerError> {
    validate_lossless_rewrite_preflight(lifted, base_file)?;
    rewrite_lossless_validated_owned(lifted, base_file.clone(), options)
}

/// Streaming, by-value counterpart of [`rewrite_lossless`] (`#148`).
///
/// Validates `base_file` once against [`LiftedAbc`]'s structural fingerprint
/// and base class/method-owner prefix **before** mutating or clearing any
/// [`erek_abc::MethodBody`] buffers (`B4`).
pub fn rewrite_lossless_owned(
    lifted: &LiftedAbc,
    base_file: File,
    options: LowerOptions,
) -> Result<File, LowerError> {
    validate_lossless_rewrite_preflight(lifted, &base_file)?;
    rewrite_lossless_validated_owned(lifted, base_file, options)
}

fn validate_lossless_rewrite_preflight(
    lifted: &LiftedAbc,
    base_file: &File,
) -> Result<(), LowerError> {
    lifted
        .fidelity
        .validate_base_file(base_file, &lifted.module)?;
    if lifted.module.dialect == Dialect::StaticArkTS {
        crate::lower::static_lower::container::validate_static_lossless_rewrite_preflight(
            &lifted.module,
            base_file,
        )
    } else {
        crate::lower::reject_static_dialect_module(&lifted.module)?;
        if base_file.dialect() == Some(erek_abc::Dialect::Static) {
            return Err(LowerError::IncompatibleBaseFile {
                reason:
                    "Dialect::Static base .abc container cannot be rewritten via dynamic lowering"
                        .to_string(),
            });
        }
        validate_dynamic_bodyless_functions(&lifted.module, None)
    }
}

fn rewrite_lossless_validated_owned(
    lifted: &LiftedAbc,
    base_file: File,
    options: LowerOptions,
) -> Result<File, LowerError> {
    if lifted.module.dialect == Dialect::StaticArkTS {
        return crate::lower::static_lower::container::rewrite_static_lossless_owned(
            lifted, base_file, options,
        );
    }
    crate::lower::reject_static_dialect_module(&lifted.module)?;
    rewrite_dynamic_lossless_owned(lifted, base_file, options)
}

// ---------------------------------------------------------------------------
// Dynamic Lossless Lowering & Rewriting
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum DeferredFieldLit {
    Original {
        orig_idx: LiteralArrayIdx,
        source_offset: Option<u32>,
    },
    Canonical(ConstId),
}

type LosslessBatchItem = Result<
    Option<(
        LayoutResult,
        Vec<SymbolicLiteral>,
        Option<PreparedDebugTables>,
    )>,
    LowerError,
>;

fn lower_batch_lossless_parallel(
    module: &Module,
    batch: Range<usize>,
    options: LowerOptions,
    valid_occs: &ValidOccurrences,
) -> Vec<LosslessBatchItem> {
    batch
        .into_par_iter()
        .map(|fi| {
            let func_id = FuncId::new(fi as u32);
            let Some(func) = module.func(func_id) else {
                return Ok(None);
            };
            if func.blocks.is_empty() {
                return Ok(None);
            }
            let (layout, sym_lits) =
                lower_function_with_occurrences(module, func_id, options, Some(valid_occs))?;
            let dbg_tables = prepare_debug_tables(module, func, Some(&layout));
            Ok(Some((layout, sym_lits, dbg_tables)))
        })
        .collect()
}

#[derive(Clone, Copy, Default)]
struct DynamicClassFuncFlags {
    owns_any: bool,
    has_defined: bool,
}

fn summarize_dynamic_class_funcs(module: &Module) -> Vec<DynamicClassFuncFlags> {
    let mut flags = vec![DynamicClassFuncFlags::default(); module.classes.len()];
    for fd in &module.functions {
        if let Some(slot) = flags.get_mut(fd.class_id.index()) {
            slot.owns_any = true;
            if !fd.blocks.is_empty()
                || (!fd.is_external && !fd.modifiers.contains(Modifiers::EXTERNAL))
            {
                slot.has_defined = true;
            }
        }
    }
    flags
}

fn is_untouched_foreign_stub_class(
    ci: usize,
    cid: ClassId,
    cls_data: &ClassData,
    module: &Module,
    fidelity: &AbcFidelity,
    owns_any_func: bool,
) -> bool {
    ci >= fidelity.classes.len()
        && ci < fidelity.lifted_classes_len
        && cls_data.fields.is_empty()
        && cls_data.methods.is_empty()
        && cls_data.annotations.is_empty()
        && cls_data.scope_names.is_none()
        && module.class_es_module(cid).is_none()
        && !owns_any_func
}

fn resolve_lossless_dynamic_class_is_external(
    cid: ClassId,
    cls_data: &ClassData,
    module: &Module,
    tpl: Option<&crate::fidelity::FidelityClassTemplate>,
    has_defined_func: bool,
) -> bool {
    let Some(tpl) = tpl else {
        return is_external_class(cid, cls_data, module);
    };
    let has_defined_content = !cls_data.fields.is_empty()
        || module.class_es_module(cid).is_some()
        || cls_data.scope_names.is_some()
        || has_defined_func;
    if !tpl.is_external {
        cls_data.modifiers.contains(Modifiers::EXTERNAL)
            && !tpl.lifted_modifiers.contains(Modifiers::EXTERNAL)
            && !has_defined_content
    } else if !cls_data.modifiers.contains(Modifiers::EXTERNAL)
        && tpl.lifted_modifiers.contains(Modifiers::EXTERNAL)
    {
        false
    } else {
        !has_defined_content
    }
}

fn build_lossless_dynamic_method_shell(
    module: &Module,
    fidelity: &AbcFidelity,
    func_data: &erek_ir::FunctionData,
    mtpl: Option<&FidelityMethodTemplate>,
    owner_lang: FileSourceLang,
    class_desc_sids: &[StringId],
    strings: &mut StringPool,
) -> Result<Method, LowerError> {
    let effective_lang = match mtpl {
        Some(tpl) => {
            let owner_lang_unchanged = module
                .classes
                .get(func_data.class_id.index())
                .is_some_and(|cd| cd.source_lang == tpl.lifted_owner_source_lang);
            if owner_lang_unchanged || tpl.source_lang != tpl.wire_owner_source_lang {
                tpl.source_lang
            } else {
                owner_lang
            }
        }
        None => owner_lang,
    };
    if let Some(tpl) = mtpl {
        let name = if func_data.name == tpl.lifted_name
            && fidelity.sym_unchanged(&module.sym, func_data.name)
        {
            tpl.name
                .intern_into(&fidelity.wire_strings, strings)
                .ok_or(LowerError::UntraceableEntity {
                    func: FuncId::new(0),
                    kind: EntityKind::StringId,
                    raw: func_data.name.0,
                })?
        } else {
            intern_sym(&module.sym, strings, func_data.name).ok_or(
                LowerError::UntraceableEntity {
                    func: FuncId::new(0),
                    kind: EntityKind::StringId,
                    raw: func_data.name.0,
                },
            )?
        };
        let access_flags =
            if func_data.modifiers == tpl.lifted_modifiers && func_data.kind == tpl.lifted_kind {
                tpl.access_flags
            } else {
                let mut flags = modifiers_to_access_flags(func_data.modifiers);
                if func_data.kind == IrFunctionKind::Constructor {
                    flags |= AccessFlags::CONSTRUCTOR;
                }
                flags
            };
        let function_kind = if func_data.kind == tpl.lifted_kind
            && func_data.modifiers.contains(Modifiers::CONCURRENT)
                == tpl.lifted_modifiers.contains(Modifiers::CONCURRENT)
            && func_data.modifiers.contains(Modifiers::SENDABLE)
                == tpl.lifted_modifiers.contains(Modifiers::SENDABLE)
        {
            tpl.function_kind
        } else {
            function_kind_to_file(func_data.kind, func_data.modifiers)
        };
        let is_external = if func_data.is_external == tpl.lifted_is_external
            && func_data.modifiers == tpl.lifted_modifiers
        {
            tpl.lifted_is_external
        } else {
            func_data.is_external || func_data.modifiers.contains(Modifiers::EXTERNAL)
        };
        let (return_type, arg_types) = if func_data.sig == tpl.lifted_sig
            && (is_external || func_data.params.len() == tpl.param_annotations.lifted_param_len)
        {
            let return_type = tpl.return_type.as_ref().map(|rt| {
                rt.to_file_type(&fidelity.wire_strings, strings, class_desc_sids)
                    .unwrap_or(Type::Tagged)
            });
            let mut arg_types = Vec::with_capacity(tpl.arg_types.len());
            for at in &tpl.arg_types {
                arg_types.push(
                    at.to_file_type(&fidelity.wire_strings, strings, class_desc_sids)
                        .unwrap_or(Type::Tagged),
                );
            }
            (return_type, arg_types)
        } else {
            build_dynamic_method_proto(func_data, class_desc_sids)
        };
        let debug = super::rebuild_method_debug(module, func_data, None, strings);
        return Ok(Method {
            name,
            offset: 0,
            access_flags,
            function_kind,
            source_lang: effective_lang,
            is_external,
            return_type,
            arg_types,
            body: None,
            annotations: Annotations::default(),
            param_annotations: ParamAnnotations::default(),
            debug,
        });
    }
    build_method_shell(
        module,
        func_data,
        None,
        effective_lang,
        class_desc_sids,
        strings,
    )
}

pub(crate) type ResolveOrigLitFn<'a> = dyn FnMut(&mut StringPool, &mut Vec<LiteralArray>, LiteralArrayIdx) -> Option<LiteralArrayIdx>
    + 'a;

#[expect(
    clippy::too_many_arguments,
    reason = "replays 4-bucket wire annotations (including surviving siblings on partial edits) or materializes mutated IR annotations"
)]
pub(crate) fn replay_or_rebuild_entity_annotations(
    module: &Module,
    fidelity: &AbcFidelity,
    tpl: Option<&FidelityEntityAnnotations>,
    current_ir_anns: &[IrAnnotation],
    class_desc_sids: &[StringId],
    func_to_method_idx: &[MethodIdx],
    field_to_field_idx: &[Vec<FieldIdx>],
    materializer: &mut Materializer<'_, '_>,
    validator: &mut LiteralTemplateValidator<'_>,
    materialize_orig_lit: &mut ResolveOrigLitFn<'_>,
) -> Result<Annotations, LowerError> {
    if let Some(ann_tpl) = tpl
        && ann_tpl.capture_complete
        && current_ir_anns.len() == ann_tpl.lifted_ir_snapshot.len()
        && ((current_ir_anns == ann_tpl.lifted_ir_snapshot.as_slice()
            && current_ir_anns
                .iter()
                .all(|a| fidelity.ir_ann_syms_unchanged(module, a)))
            || (ann_tpl.entries.len() == current_ir_anns.len()
                && ann_tpl
                    .entries
                    .iter()
                    .zip(current_ir_anns.iter())
                    .all(|(entry, ir_ann)| {
                        fidelity.ann_entry_matches_ir(module, entry, ir_ann, validator)
                    })))
    {
        if ann_tpl.buckets.is_empty() {
            return Ok(Annotations::default());
        }
        let (strings, literal_arrays) = materializer.strings_and_lits_mut();
        let mut resolve_cb =
            |pool: &mut StringPool, orig_idx: LiteralArrayIdx| -> Option<LiteralArrayIdx> {
                if !validator.validate_wire_only_slot(orig_idx) {
                    return None;
                }
                materialize_orig_lit(pool, literal_arrays, orig_idx)
            };
        return fidelity.ann_arena.replay_buckets(
            module,
            &ann_tpl.buckets,
            &fidelity.wire_strings,
            strings,
            class_desc_sids,
            func_to_method_idx,
            field_to_field_idx,
            &mut resolve_cb,
        );
    }

    if current_ir_anns.is_empty() {
        return Ok(Annotations::default());
    }

    if let Some(ann_tpl) = tpl
        && !ann_tpl.entries.is_empty()
    {
        let mut used_entries = vec![false; ann_tpl.entries.len()];
        let mut matched: Vec<Option<usize>> = vec![None; current_ir_anns.len()];

        // Pass 1: Positional match by `lifted_ir_idx` so identical lifted
        // siblings in distinct retention buckets/widths preserve their own slot
        // even when earlier annotations failed wire capture or were edited.
        for (cur_idx, ir_ann) in current_ir_anns.iter().enumerate() {
            if let Ok(entry_idx) = ann_tpl
                .entries
                .binary_search_by_key(&cur_idx, |e| e.lifted_ir_idx)
                && !used_entries[entry_idx]
                && fidelity.ann_entry_matches_ir(
                    module,
                    &ann_tpl.entries[entry_idx],
                    ir_ann,
                    validator,
                )
            {
                matched[cur_idx] = Some(entry_idx);
                used_entries[entry_idx] = true;
            }
        }

        // Pass 2: Equality fallback for shifted surviving items.
        for (cur_idx, ir_ann) in current_ir_anns.iter().enumerate() {
            if matched[cur_idx].is_none()
                && let Some((entry_idx, _)) =
                    ann_tpl.entries.iter().enumerate().find(|(idx, entry)| {
                        !used_entries[*idx]
                            && fidelity.ann_entry_matches_ir(module, entry, ir_ann, validator)
                    })
            {
                matched[cur_idx] = Some(entry_idx);
                used_entries[entry_idx] = true;
            }
        }

        // Pass 3: Replay matched entries into their original retention buckets
        // or materialize mutated/new entries into `compile_time` in order.
        let mut out = Annotations::default();
        for (cur_idx, ir_ann) in current_ir_anns.iter().enumerate() {
            if let Some(entry_idx) = matched[cur_idx] {
                let entry = &ann_tpl.entries[entry_idx];
                let (strings, literal_arrays) = materializer.strings_and_lits_mut();
                let mut resolve_cb =
                    |pool: &mut StringPool, orig_idx: LiteralArrayIdx| -> Option<LiteralArrayIdx> {
                        if !validator.validate_wire_only_slot(orig_idx) {
                            return None;
                        }
                        materialize_orig_lit(pool, literal_arrays, orig_idx)
                    };
                let replayed = fidelity.ann_arena.replay_single_node(
                    module,
                    entry.node_id,
                    &fidelity.wire_strings,
                    strings,
                    class_desc_sids,
                    func_to_method_idx,
                    field_to_field_idx,
                    &mut resolve_cb,
                )?;
                match entry.bucket {
                    FidelityAnnBucket::CompileTime => out.compile_time.push(replayed),
                    FidelityAnnBucket::Runtime => out.runtime.push(replayed),
                    FidelityAnnBucket::CompileTimeType => out.compile_time_type.push(replayed),
                    FidelityAnnBucket::RuntimeType => out.runtime_type.push(replayed),
                }
            } else {
                let built = build_single_annotation(
                    module,
                    ir_ann,
                    class_desc_sids,
                    func_to_method_idx,
                    field_to_field_idx,
                    materializer,
                )?;
                out.compile_time.push(built);
            }
        }
        return Ok(out);
    }

    build_annotations(
        module,
        current_ir_anns,
        class_desc_sids,
        func_to_method_idx,
        field_to_field_idx,
        materializer,
    )
}

pub(crate) fn match_field_template<'a>(
    fi: usize,
    fdata: &FieldData,
    fidelity: &AbcFidelity,
    sym_table: &erek_ir::SymbolTable,
    templates: &'a [FidelityFieldTemplate],
    used: &mut [bool],
) -> Option<(usize, &'a FidelityFieldTemplate)> {
    if !fidelity.sym_unchanged(sym_table, fdata.name) {
        return None;
    }
    if let Some(tpl) = templates.get(fi)
        && !used[fi]
        && tpl.lifted_name == fdata.name
    {
        used[fi] = true;
        return Some((fi, tpl));
    }
    for (idx, tpl) in templates.iter().enumerate() {
        if !used[idx] && tpl.lifted_name == fdata.name && tpl.lifted_ty == fdata.ty {
            used[idx] = true;
            return Some((idx, tpl));
        }
    }
    for (idx, tpl) in templates.iter().enumerate() {
        if !used[idx] && tpl.lifted_name == fdata.name {
            used[idx] = true;
            return Some((idx, tpl));
        }
    }
    None
}

/// Remap any references to renamed base class descriptor `StringId`s across
/// untouched classes, fields, methods, catch blocks, annotations, and literal
/// arrays during container-preserving lossless rewriting (`#148`).
pub(crate) fn remap_renamed_class_sids_in_file(
    file: &mut File,
    sid_remap: &HashMap<StringId, StringId>,
) {
    if sid_remap.is_empty() {
        return;
    }
    let remap_sid = |sid: &mut StringId| {
        if let Some(&new_sid) = sid_remap.get(sid) {
            *sid = new_sid;
        }
    };
    let remap_ty = |ty: &mut Type| {
        if let Type::Reference(sid) = ty {
            remap_sid(sid);
        }
    };
    let remap_ann_elems = |elems: &mut [erek_abc::model::AnnotationElem]| {
        let mut stack: Vec<&mut erek_abc::model::AnnotationValue> =
            elems.iter_mut().map(|e| &mut e.value).collect();
        while let Some(val) = stack.pop() {
            match val {
                erek_abc::model::AnnotationValue::Record(sid) => remap_sid(sid),
                erek_abc::model::AnnotationValue::LiteralArray(vals) => {
                    for v in vals {
                        if let erek_abc::LiteralValue::EtsImplements(sid) = v {
                            remap_sid(sid);
                        }
                    }
                }
                erek_abc::model::AnnotationValue::Annotation(nested) => {
                    remap_sid(&mut nested.class_descriptor);
                    stack.extend(nested.elements.iter_mut().map(|e| &mut e.value));
                }
                erek_abc::model::AnnotationValue::Array { values, .. } => {
                    stack.extend(values.iter_mut());
                }
                _ => {}
            }
        }
    };
    let remap_anns = |anns: &mut Annotations| {
        for bucket in [
            &mut anns.compile_time,
            &mut anns.runtime,
            &mut anns.compile_time_type,
            &mut anns.runtime_type,
        ] {
            for ann in bucket {
                remap_sid(&mut ann.class_descriptor);
                remap_ann_elems(&mut ann.elements);
            }
        }
    };

    for la in &mut file.literal_arrays {
        for v in &mut la.values {
            if let erek_abc::LiteralValue::EtsImplements(sid) = v {
                remap_sid(sid);
            }
        }
    }
    for cls in file.classes.values_mut() {
        if let Some(sc) = &mut cls.super_class {
            remap_sid(sc);
        }
        for iface in &mut cls.interfaces {
            remap_sid(iface);
        }
        remap_anns(&mut cls.annotations);
        for f in &mut cls.fields {
            remap_ty(&mut f.field_type);
            remap_anns(&mut f.annotations);
        }
        for m in &mut cls.methods {
            if let Some(rt) = &mut m.return_type {
                remap_ty(rt);
            }
            for at in &mut m.arg_types {
                remap_ty(at);
            }
            remap_anns(&mut m.annotations);
            for bucket in [
                &mut m.param_annotations.compile_time,
                &mut m.param_annotations.runtime,
            ] {
                for slot in bucket {
                    for ann in slot {
                        remap_sid(&mut ann.class_descriptor);
                        remap_ann_elems(&mut ann.elements);
                    }
                }
            }
            if let Some(body) = &mut m.body {
                for tb in &mut body.try_blocks {
                    for cb in &mut tb.catches {
                        if let Some(tc) = &mut cb.type_class {
                            remap_sid(tc);
                        }
                    }
                }
                if let erek_abc::MethodCode::Static(smc) = &mut body.code {
                    for ent in smc.entities.values_mut() {
                        if let erek_abc::StaticEntityRef::Type { ty, descriptor, .. } = ent {
                            remap_ty(ty);
                            remap_sid(descriptor);
                        }
                    }
                }
            }
        }
    }
}

fn lower_dynamic_lossless(
    lifted: &LiftedAbc,
    version: Version,
    options: LowerOptions,
) -> Result<File, LowerError> {
    let module = &lifted.module;
    let fidelity = &lifted.fidelity;
    if erek_abc::Dialect::is_static_version(version) {
        return Err(LowerError::IncompatibleLosslessVersion {
            expected: fidelity.version,
            requested: version,
        });
    }
    validate_dynamic_bodyless_functions(module, None)?;
    let all_syms_unchanged = fidelity.all_lifted_syms_unchanged(&module.sym);
    let standalone_esm = validate_and_resolve_standalone_es_module(module)?;
    let standalone_esm_unchanged = match &standalone_esm {
        Some(esm) => {
            all_syms_unchanged
                && esm.imports == fidelity.lifted_standalone_imports.as_slice()
                && esm.exports == fidelity.lifted_standalone_exports.as_slice()
                && esm.requests == fidelity.lifted_standalone_requests.as_slice()
        }
        None => {
            fidelity.lifted_standalone_imports.is_empty()
                && fidelity.lifted_standalone_exports.is_empty()
                && fidelity.lifted_standalone_requests.is_empty()
        }
    };

    let mut validator = LiteralTemplateValidator::new(module, fidelity);
    let valid_occs = validator.build_valid_occurrences();

    let mut file = File {
        version,
        checksum: 0,
        size: 0,
        file_type: FileType::Dynamic,
        strings: StringPool::new(),
        classes: BTreeMap::new(),
        literal_arrays: Vec::new(),
        literal_array_header_offsets: Vec::new(),
    };

    let cls_func_flags = summarize_dynamic_class_funcs(module);

    // 1. Intern class descriptors.
    let mut class_desc_sids: Vec<StringId> = Vec::with_capacity(module.classes.len());
    for cls_data in &module.classes {
        let desc_sid = intern_sym(&module.sym, &mut file.strings, cls_data.descriptor).ok_or(
            LowerError::UntraceableEntity {
                func: FuncId::new(0),
                kind: EntityKind::StringId,
                raw: cls_data.descriptor.0,
            },
        )?;
        class_desc_sids.push(desc_sid);
    }
    if class_desc_sids.is_empty() && !module.functions.is_empty() {
        class_desc_sids.push(ensure_global_class(&mut file));
    }

    // 2. Build classes and fields, restoring wire-only fields (`scopeNames`,
    //    `typeSummaryOffset`, `_ESScopeNamesRecord`, `ModuleData`,
    //    `ModuleRequestPhase`, `JsonFileContent`) in place without duplicates (`B3`).
    let mut materialized_class: Vec<bool> = vec![false; module.classes.len()];
    let mut matched_class_tpl: Vec<Option<usize>> = vec![None; module.classes.len()];
    let mut field_slots: Vec<Vec<(StringId, usize)>> = Vec::with_capacity(module.classes.len());
    let mut matched_field_tpls: Vec<Vec<Option<usize>>> = Vec::with_capacity(module.classes.len());
    let mut deferred_lit_fields: Vec<(StringId, usize, DeferredFieldLit)> = Vec::new();

    let mut handled_standalone_module_data = false;
    let mut handled_standalone_module_phase = false;
    let mut standalone_record_class_sid: Option<StringId> = None;
    let mut rebuilt_standalone_md_phase = if !standalone_esm_unchanged {
        match &standalone_esm {
            Some(esm) => Some(build_module_data(
                &module.sym,
                &mut file.strings,
                esm.imports,
                esm.exports,
                esm.requests,
            )?),
            None => None,
        }
    } else {
        None
    };

    for (ci, cls_data) in module.classes.iter().enumerate() {
        let cid = ClassId::new(ci as u32);
        if is_untouched_foreign_stub_class(
            ci,
            cid,
            cls_data,
            module,
            fidelity,
            cls_func_flags[ci].owns_any,
        ) {
            field_slots.push(Vec::new());
            matched_field_tpls.push(Vec::new());
            continue;
        }
        materialized_class[ci] = true;
        let desc_sid = class_desc_sids[ci];

        let cls_tpl_opt = fidelity.classes.get(ci);
        if cls_tpl_opt.is_some() {
            matched_class_tpl[ci] = Some(ci);
        }

        let name_sid = if let Some(tpl) = cls_tpl_opt
            && tpl.lifted_name == tpl.lifted_descriptor
            && cls_data.name == tpl.lifted_name
            && (cls_data.descriptor != tpl.lifted_descriptor
                || !fidelity.sym_unchanged(&module.sym, cls_data.descriptor))
        {
            desc_sid
        } else {
            intern_sym(&module.sym, &mut file.strings, cls_data.name).unwrap_or(desc_sid)
        };
        let had_lifted_standalone_esm = !fidelity.lifted_standalone_imports.is_empty()
            || !fidelity.lifted_standalone_exports.is_empty()
            || !fidelity.lifted_standalone_requests.is_empty();
        let needs_global_esm_public = (cls_data.role.is_global()
            || file.strings.as_str(desc_sid) == Some("L_GLOBAL;"))
            && standalone_esm.is_some();
        let flags = if let Some(tpl) = cls_tpl_opt
            && cls_data.modifiers == tpl.lifted_modifiers
        {
            let mut fl = tpl.access_flags;
            if needs_global_esm_public && !had_lifted_standalone_esm {
                fl |= AccessFlags::PUBLIC;
            }
            fl
        } else {
            let mut fl = modifiers_to_access_flags(cls_data.modifiers);
            if needs_global_esm_public {
                fl |= AccessFlags::PUBLIC;
            }
            fl
        };
        let source_lang = if let Some(tpl) = cls_tpl_opt
            && cls_data.source_lang == tpl.lifted_source_lang
        {
            tpl.source_lang
        } else {
            source_lang_to_file(cls_data.source_lang)
        };
        let is_external = resolve_lossless_dynamic_class_is_external(
            cid,
            cls_data,
            module,
            cls_tpl_opt,
            cls_func_flags[ci].has_defined,
        );
        let super_class = cls_data
            .super_class
            .and_then(|sc| class_desc_sids.get(sc.index()).copied());
        let interfaces = cls_data
            .interfaces
            .iter()
            .filter_map(|ic| class_desc_sids.get(ic.index()).copied())
            .collect();
        let source_file = cls_data
            .source_file
            .and_then(|sf| intern_sym(&module.sym, &mut file.strings, sf));

        let class_scope_unchanged = cls_tpl_opt.is_some_and(|tpl| {
            cls_data.scope_names == tpl.lifted_scope_names
                && cls_data
                    .scope_names
                    .is_none_or(|sc| fidelity.const_syms_unchanged(module, sc))
        });
        let cur_cls_esm = module.class_es_module(cid);
        let class_esm_unchanged = cls_tpl_opt.is_some_and(|tpl| {
            (all_syms_unchanged || cur_cls_esm.is_none())
                && cur_cls_esm == tpl.lifted_es_module.as_ref()
        });
        let mut rebuilt_cls_md_phase = if !class_esm_unchanged {
            match cur_cls_esm {
                Some(es) => Some(build_module_data(
                    &module.sym,
                    &mut file.strings,
                    &es.imports,
                    &es.exports,
                    &es.module_requests,
                )?),
                None => None,
            }
        } else {
            None
        };

        let mut handled_class_scope = false;
        let mut handled_class_md = false;
        let mut handled_class_phase = false;

        let base_field_idx = file.classes.get(&desc_sid).map_or(0, |c| c.fields.len());
        let mut fields = Vec::with_capacity(cls_data.fields.len());
        let mut cls_field_slots = Vec::with_capacity(cls_data.fields.len());
        let mut cls_matched_ftpls = Vec::with_capacity(cls_data.fields.len());
        let empty_ftpls: &[FidelityFieldTemplate] = &[];
        let ftpls = cls_tpl_opt.map_or(empty_ftpls, |t| t.fields.as_slice());
        let mut used_ftpls = vec![false; ftpls.len()];

        for (fi, fdata) in cls_data.fields.iter().enumerate() {
            let slot_idx = base_field_idx + fields.len();
            let f_sid = intern_sym(&module.sym, &mut file.strings, fdata.name).ok_or(
                LowerError::UntraceableEntity {
                    func: FuncId::new(0),
                    kind: EntityKind::StringId,
                    raw: fdata.name.0,
                },
            )?;
            let matched =
                match_field_template(fi, fdata, fidelity, &module.sym, ftpls, &mut used_ftpls);
            cls_matched_ftpls.push(matched.map(|(idx, _)| idx));

            if let Some((_, ftpl)) = matched {
                let iv_unchanged = fdata.initial_value == ftpl.lifted_initial_value
                    && fdata
                        .initial_value
                        .is_none_or(|cid| fidelity.const_syms_unchanged(module, cid));
                let field_type = if fdata.ty == ftpl.lifted_ty {
                    ftpl.field_type
                        .to_file_type(&fidelity.wire_strings, &mut file.strings, &class_desc_sids)
                        .unwrap_or_else(|| ty_to_file(&fdata.ty, &class_desc_sids))
                } else {
                    ty_to_file(&fdata.ty, &class_desc_sids)
                };
                let access_flags = if fdata.modifiers == ftpl.lifted_modifiers {
                    ftpl.access_flags
                } else {
                    modifiers_to_access_flags(fdata.modifiers)
                };
                let f_is_ext = if fdata.modifiers == ftpl.lifted_modifiers {
                    ftpl.is_external
                } else {
                    false
                };

                let mk_shell = |iv: Option<FieldValue>| Field {
                    name: f_sid,
                    offset: 0,
                    field_type,
                    access_flags,
                    is_external: f_is_ext,
                    initial_value: iv,
                    annotations: Annotations::default(),
                };

                match ftpl.role {
                    FidelityFieldRole::ClassScopeNames {
                        orig_idx,
                        source_offset,
                        ..
                    } => {
                        handled_class_scope = true;
                        fields.push(mk_shell(None));
                        if let Some(sn_cid) = cls_data.scope_names {
                            let def = if class_scope_unchanged
                                && validator.validate_pair(orig_idx, sn_cid)
                            {
                                DeferredFieldLit::Original {
                                    orig_idx,
                                    source_offset,
                                }
                            } else {
                                DeferredFieldLit::Canonical(sn_cid)
                            };
                            deferred_lit_fields.push((desc_sid, slot_idx, def));
                        }
                    }
                    FidelityFieldRole::StandaloneScopeNames {
                        orig_idx,
                        source_offset,
                    }
                    | FidelityFieldRole::TypeSummaryOffset {
                        orig_idx,
                        source_offset,
                    } => {
                        if fdata.initial_value != ftpl.lifted_initial_value
                            && fdata.initial_value.is_some()
                        {
                            let lit_iv = check_dynamic_field_lit(module, fdata)?;
                            if let Some(iv_cid) = lit_iv {
                                fields.push(mk_shell(None));
                                deferred_lit_fields.push((
                                    desc_sid,
                                    slot_idx,
                                    DeferredFieldLit::Canonical(iv_cid),
                                ));
                            } else {
                                let iv = build_dynamic_field_init_value(
                                    module,
                                    fdata,
                                    field_type,
                                    &mut file.strings,
                                );
                                fields.push(mk_shell(iv));
                            }
                        } else {
                            fields.push(mk_shell(None));
                            if fdata.initial_value.is_none()
                                && validator.validate_wire_only_slot(orig_idx)
                            {
                                deferred_lit_fields.push((
                                    desc_sid,
                                    slot_idx,
                                    DeferredFieldLit::Original {
                                        orig_idx,
                                        source_offset,
                                    },
                                ));
                            }
                        }
                    }
                    FidelityFieldRole::ClassModuleData => {
                        handled_class_md = true;
                        let iv = if class_esm_unchanged {
                            ftpl.wire_value.as_ref().and_then(|wv| {
                                wv.to_non_lit_file_value(&fidelity.wire_strings, &mut file.strings)
                            })
                        } else {
                            rebuilt_cls_md_phase
                                .as_mut()
                                .map(|(md, _)| FieldValue::ModuleData(md.clone()))
                        };
                        fields.push(mk_shell(iv));
                    }
                    FidelityFieldRole::ClassModulePhase => {
                        handled_class_phase = true;
                        let iv = if class_esm_unchanged {
                            ftpl.wire_value.as_ref().and_then(|wv| {
                                wv.to_non_lit_file_value(&fidelity.wire_strings, &mut file.strings)
                            })
                        } else {
                            rebuilt_cls_md_phase
                                .as_mut()
                                .and_then(|(_, ph)| ph.take())
                                .map(FieldValue::ModuleRequestPhase)
                        };
                        fields.push(mk_shell(iv));
                    }
                    FidelityFieldRole::StandaloneModuleData => {
                        let first_slot = !handled_standalone_module_data;
                        handled_standalone_module_data = true;
                        standalone_record_class_sid.get_or_insert(desc_sid);
                        let iv = if standalone_esm_unchanged {
                            ftpl.wire_value.as_ref().and_then(|wv| {
                                wv.to_non_lit_file_value(&fidelity.wire_strings, &mut file.strings)
                            })
                        } else if first_slot {
                            rebuilt_standalone_md_phase
                                .as_mut()
                                .map(|(md, _)| FieldValue::ModuleData(md.clone()))
                        } else {
                            None
                        };
                        fields.push(mk_shell(iv));
                    }
                    FidelityFieldRole::StandaloneModulePhase => {
                        let first_phase = !handled_standalone_module_phase;
                        handled_standalone_module_phase = true;
                        standalone_record_class_sid.get_or_insert(desc_sid);
                        let iv = if standalone_esm_unchanged {
                            ftpl.wire_value.as_ref().and_then(|wv| {
                                wv.to_non_lit_file_value(&fidelity.wire_strings, &mut file.strings)
                            })
                        } else if first_phase {
                            rebuilt_standalone_md_phase
                                .as_mut()
                                .and_then(|(_, ph)| ph.take())
                                .map(FieldValue::ModuleRequestPhase)
                        } else {
                            None
                        };
                        fields.push(mk_shell(iv));
                    }
                    FidelityFieldRole::Normal => {
                        if fdata.ty == ftpl.lifted_ty
                            && let Some(FidelityFieldValue::LiteralArrayRef {
                                orig_idx,
                                source_offset,
                            }) = &ftpl.wire_value
                            && (fdata.initial_value.is_some() || iv_unchanged)
                        {
                            fields.push(mk_shell(None));
                            if let Some(iv_cid) = fdata.initial_value {
                                let _ = check_dynamic_field_lit(module, fdata)?;
                                let def = if validator.validate_pair(*orig_idx, iv_cid) {
                                    DeferredFieldLit::Original {
                                        orig_idx: *orig_idx,
                                        source_offset: *source_offset,
                                    }
                                } else {
                                    DeferredFieldLit::Canonical(iv_cid)
                                };
                                deferred_lit_fields.push((desc_sid, slot_idx, def));
                            } else if validator.validate_wire_only_slot(*orig_idx) {
                                deferred_lit_fields.push((
                                    desc_sid,
                                    slot_idx,
                                    DeferredFieldLit::Original {
                                        orig_idx: *orig_idx,
                                        source_offset: *source_offset,
                                    },
                                ));
                            }
                        } else if fdata.ty == ftpl.lifted_ty && iv_unchanged {
                            match &ftpl.wire_value {
                                Some(wv) => {
                                    let iv = wv.to_non_lit_file_value(
                                        &fidelity.wire_strings,
                                        &mut file.strings,
                                    );
                                    fields.push(mk_shell(iv));
                                }
                                None => {
                                    fields.push(mk_shell(None));
                                }
                            }
                        } else {
                            let lit_iv = check_dynamic_field_lit(module, fdata)?;
                            if let Some(iv_cid) = fdata.initial_value
                                && lit_iv.is_some()
                                    != is_array_ref_field_type(field_type, &file.strings)
                            {
                                return Err(LowerError::UntraceableEntity {
                                    func: FuncId::new(0),
                                    kind: EntityKind::LiteralarrayId,
                                    raw: iv_cid.0,
                                });
                            }
                            if let Some(iv_cid) = lit_iv {
                                fields.push(mk_shell(None));
                                deferred_lit_fields.push((
                                    desc_sid,
                                    slot_idx,
                                    DeferredFieldLit::Canonical(iv_cid),
                                ));
                            } else {
                                let iv = build_dynamic_field_init_value(
                                    module,
                                    fdata,
                                    field_type,
                                    &mut file.strings,
                                );
                                fields.push(mk_shell(iv));
                            }
                        }
                    }
                }
            } else {
                let lit_iv = check_dynamic_field_lit(module, fdata)?;
                let shell =
                    build_field_shell(module, fdata, f_sid, &class_desc_sids, &mut file.strings);
                if let Some(iv_cid) = fdata.initial_value
                    && lit_iv.is_some() != is_array_ref_field_type(shell.field_type, &file.strings)
                {
                    return Err(LowerError::UntraceableEntity {
                        func: FuncId::new(0),
                        kind: EntityKind::LiteralarrayId,
                        raw: iv_cid.0,
                    });
                }
                if let Some(iv_cid) = lit_iv {
                    deferred_lit_fields.push((
                        desc_sid,
                        slot_idx,
                        DeferredFieldLit::Canonical(iv_cid),
                    ));
                }
                fields.push(shell);
            }
            cls_field_slots.push((desc_sid, slot_idx));
        }

        field_slots.push(cls_field_slots);
        matched_field_tpls.push(cls_matched_ftpls);

        if !handled_class_scope && let Some(sn_cid) = cls_data.scope_names {
            let sn_name = file.strings.get_or_intern(SCOPE_NAMES_FIELD);
            let reused_local = fields.iter().enumerate().find_map(|(local_idx, f)| {
                let candidate_slot = base_field_idx + local_idx;
                (f.name == sn_name
                    && f.field_type == Type::U32
                    && f.initial_value.is_none()
                    && !deferred_lit_fields
                        .iter()
                        .any(|&(d, s, _)| d == desc_sid && s == candidate_slot))
                .then_some(candidate_slot)
            });
            let slot_idx = if let Some(existing_slot) = reused_local {
                existing_slot
            } else {
                let idx = base_field_idx + fields.len();
                fields.push(Field {
                    name: sn_name,
                    offset: 0,
                    field_type: Type::U32,
                    access_flags: AccessFlags::STATIC,
                    is_external: false,
                    initial_value: None,
                    annotations: Annotations::default(),
                });
                idx
            };
            deferred_lit_fields.push((desc_sid, slot_idx, DeferredFieldLit::Canonical(sn_cid)));
        }

        if !handled_class_md {
            if let Some((md, phase_opt)) = rebuilt_cls_md_phase {
                let mr_name = file.strings.get_or_intern(MODULE_RECORD_IDX_FIELD);
                fields.push(Field {
                    name: mr_name,
                    offset: 0,
                    field_type: Type::U32,
                    access_flags: AccessFlags::STATIC,
                    is_external: false,
                    initial_value: Some(FieldValue::ModuleData(md)),
                    annotations: Annotations::default(),
                });
                if let Some(ph) = phase_opt {
                    let pname = file.strings.get_or_intern(MODULE_REQUEST_PHASE_FIELD);
                    fields.push(Field {
                        name: pname,
                        offset: 0,
                        field_type: Type::U32,
                        access_flags: AccessFlags::STATIC,
                        is_external: false,
                        initial_value: Some(FieldValue::ModuleRequestPhase(ph)),
                        annotations: Annotations::default(),
                    });
                }
            }
        } else if !handled_class_phase && let Some((_, Some(ph))) = rebuilt_cls_md_phase {
            let pname = file.strings.get_or_intern(MODULE_REQUEST_PHASE_FIELD);
            fields.push(Field {
                name: pname,
                offset: 0,
                field_type: Type::U32,
                access_flags: AccessFlags::STATIC,
                is_external: false,
                initial_value: Some(FieldValue::ModuleRequestPhase(ph)),
                annotations: Annotations::default(),
            });
        }

        if let Some(existing) = file.classes.get_mut(&desc_sid) {
            existing.fields.extend(fields);
        } else {
            file.classes.insert(
                desc_sid,
                Class {
                    descriptor: desc_sid,
                    name: name_sid,
                    access_flags: flags,
                    source_lang,
                    source_file,
                    is_external,
                    super_class,
                    interfaces,
                    methods: Vec::new(),
                    fields,
                    annotations: Annotations::default(),
                },
            );
        }
    }

    // 3. Top-level standalone ES module record if newly added or newly gained lazy phase flags.
    if !handled_standalone_module_data {
        if let Some(esm) = standalone_esm {
            let (md, phase_opt) = match rebuilt_standalone_md_phase.take() {
                Some(pair) => pair,
                None => build_module_data(
                    &module.sym,
                    &mut file.strings,
                    esm.imports,
                    esm.exports,
                    esm.requests,
                )?,
            };
            let rec_desc = file.strings.get_or_intern(ES_MODULE_RECORD_DESCRIPTOR);
            let field_name = file.strings.get_or_intern(MODULE_RECORD_IDX_FIELD);
            let mut fields = vec![Field {
                name: field_name,
                offset: 0,
                field_type: Type::U32,
                access_flags: AccessFlags::STATIC,
                is_external: false,
                initial_value: Some(FieldValue::ModuleData(md)),
                annotations: Annotations::default(),
            }];
            if let Some(ph) = phase_opt {
                let ph_name = file.strings.get_or_intern(MODULE_REQUEST_PHASE_FIELD);
                fields.push(Field {
                    name: ph_name,
                    offset: 0,
                    field_type: Type::U32,
                    access_flags: AccessFlags::STATIC,
                    is_external: false,
                    initial_value: Some(FieldValue::ModuleRequestPhase(ph)),
                    annotations: Annotations::default(),
                });
            }
            file.classes
                .entry(rec_desc)
                .and_modify(|cls| cls.fields.extend(fields.clone()))
                .or_insert_with(|| Class {
                    descriptor: rec_desc,
                    name: rec_desc,
                    access_flags: AccessFlags::PUBLIC,
                    source_lang: FileSourceLang::EcmaScript,
                    source_file: None,
                    is_external: false,
                    super_class: None,
                    interfaces: Vec::new(),
                    methods: Vec::new(),
                    fields,
                    annotations: Annotations::default(),
                });
        }
    } else if !handled_standalone_module_phase
        && let Some((_, Some(ph))) = rebuilt_standalone_md_phase
    {
        let rec_desc = standalone_record_class_sid
            .unwrap_or_else(|| file.strings.get_or_intern(ES_MODULE_RECORD_DESCRIPTOR));
        let ph_name = file.strings.get_or_intern(MODULE_REQUEST_PHASE_FIELD);
        if let Some(cls) = file.classes.get_mut(&rec_desc) {
            cls.fields.push(Field {
                name: ph_name,
                offset: 0,
                field_type: Type::U32,
                access_flags: AccessFlags::STATIC,
                is_external: false,
                initial_value: Some(FieldValue::ModuleRequestPhase(ph)),
                annotations: Annotations::default(),
            });
        }
    }

    // 4. Place method shells into `file.classes`.
    let mut func_slots: Vec<(StringId, usize)> = Vec::with_capacity(module.functions.len());
    let mut matched_method_tpls: Vec<Option<usize>> = Vec::with_capacity(module.functions.len());
    for (fi, func_data) in module.functions.iter().enumerate() {
        let desc_sid = class_desc_sids
            .get(func_data.class_id.index())
            .copied()
            .filter(|sid| file.classes.contains_key(sid))
            .ok_or(LowerError::UntraceableEntity {
                func: FuncId::new(fi as u32),
                kind: EntityKind::MethodId,
                raw: func_data.class_id.0,
            })?;
        let mtpl = fidelity
            .methods
            .get(fi)
            .filter(|t| t.owner_class == func_data.class_id);
        matched_method_tpls.push(mtpl.map(|_| fi));
        let owner_lang = file
            .classes
            .get(&desc_sid)
            .map_or(FileSourceLang::EcmaScript, |c| c.source_lang);
        let method = build_lossless_dynamic_method_shell(
            module,
            fidelity,
            func_data,
            mtpl,
            owner_lang,
            &class_desc_sids,
            &mut file.strings,
        )?;
        let cls = file
            .classes
            .get_mut(&desc_sid)
            .ok_or(LowerError::UntraceableEntity {
                func: FuncId::new(fi as u32),
                kind: EntityKind::MethodId,
                raw: func_data.class_id.0,
            })?;
        let mi = cls.methods.len();
        cls.methods.push(method);
        func_slots.push((desc_sid, mi));
    }

    let func_to_method_idx = compute_func_method_indices(&file.classes, &func_slots);
    let field_to_field_idx = compute_field_indices(&file.classes, &field_slots);

    // 5. Lower functions in bounded parallel batches with occurrence-preserving
    //    `isel`, relocating original occurrences via `LosslessLitMaterializer`
    //    and canonical constants via `Materializer`.
    let mut lossless_lits = LosslessLitMaterializer::new(fidelity.literal_arrays.len());
    let mut body_ic_sizes: Vec<Option<u32>> = vec![None; module.functions.len()];
    let mut resolved_lit_fields: Vec<(StringId, usize, FieldValue)> =
        Vec::with_capacity(deferred_lit_fields.len());
    {
        let File {
            strings,
            classes,
            literal_arrays,
            ..
        } = &mut file;
        let mut materializer = Materializer::new(
            module,
            strings,
            literal_arrays,
            &func_to_method_idx,
            None,
            false,
        );
        for batch in build_lower_batches(module) {
            let lowered_batch =
                lower_batch_lossless_parallel(module, batch.clone(), options, &valid_occs);
            for (offset, item_res) in lowered_batch.into_iter().enumerate() {
                let fi = batch.start + offset;
                if let Some((layout, sym_lits, dbg_tables)) = item_res? {
                    let func_id = FuncId::new(fi as u32);
                    let body = materializer.build_lossless_method_body_owned(
                        func_id,
                        layout,
                        &sym_lits,
                        fidelity,
                        |mat, orig_idx| {
                            let (pool, lits) = mat.strings_and_lits_mut();
                            lossless_lits.materialize_orig(
                                orig_idx,
                                fidelity,
                                pool,
                                lits,
                                &class_desc_sids,
                                &func_to_method_idx,
                            )
                        },
                    )?;
                    body_ic_sizes[fi] = body.ic_size;
                    let (desc_sid, mi) = func_slots[fi];
                    if let Some(cls) = classes.get_mut(&desc_sid)
                        && let Some(method) = cls.methods.get_mut(mi)
                    {
                        if let (Some(dbg), Some(tables)) = (&mut method.debug, dbg_tables) {
                            dbg.line_table = tables.line_table;
                            dbg.column_table = tables.column_table;
                        }
                        method.body = Some(body);
                    }
                }
            }
        }
        for &(desc_sid, f_idx, def_lit) in &deferred_lit_fields {
            let fv = match def_lit {
                DeferredFieldLit::Original {
                    orig_idx,
                    source_offset,
                } => {
                    let (pool, lits) = materializer.strings_and_lits_mut();
                    let out_idx = lossless_lits
                        .materialize_orig(
                            orig_idx,
                            fidelity,
                            pool,
                            lits,
                            &class_desc_sids,
                            &func_to_method_idx,
                        )
                        .ok_or(LowerError::UntraceableEntity {
                            func: FuncId::new(0),
                            kind: EntityKind::LiteralarrayId,
                            raw: orig_idx.0,
                        })?;
                    FieldValue::LiteralArrayRef {
                        index: out_idx,
                        source_offset,
                    }
                }
                DeferredFieldLit::Canonical(lit_cid) => {
                    let out_idx = materializer.literal_array_idx(lit_cid).ok_or(
                        LowerError::UntraceableEntity {
                            func: FuncId::new(0),
                            kind: EntityKind::LiteralarrayId,
                            raw: lit_cid.0,
                        },
                    )?;
                    FieldValue::literal_array_ref(out_idx)
                }
            };
            resolved_lit_fields.push((desc_sid, f_idx, fv));
        }
    }

    for (desc_sid, f_idx, fv) in resolved_lit_fields {
        if let Some(cls) = file.classes.get_mut(&desc_sid)
            && let Some(field) = cls.fields.get_mut(f_idx)
        {
            field.initial_value = Some(fv);
        }
    }

    // 6. Replay 4-bucket wire annotations (or rebuild mutated entries while
    //    preserving untouched sibling retention buckets, `B2`), preserve valid
    //    `ParamAnnotations`, and synchronize `_ESSlotNumberAnnotation` /
    //    `_ESCallTypeAnnotation` using a single shared `Materializer`.
    {
        let File {
            strings,
            classes,
            literal_arrays,
            ..
        } = &mut file;
        let mut mat = Materializer::new(
            module,
            strings,
            literal_arrays,
            &func_to_method_idx,
            None,
            false,
        );

        for (ci, cls_data) in module.classes.iter().enumerate() {
            if !materialized_class[ci] {
                continue;
            }
            let desc_sid = class_desc_sids[ci];
            let cls_tpl = matched_class_tpl[ci].and_then(|idx| fidelity.classes.get(idx));
            let cls_anns = {
                let mut mat_orig = |pool: &mut StringPool,
                                    lits: &mut Vec<LiteralArray>,
                                    orig_idx: LiteralArrayIdx|
                 -> Option<LiteralArrayIdx> {
                    lossless_lits.materialize_orig(
                        orig_idx,
                        fidelity,
                        pool,
                        lits,
                        &class_desc_sids,
                        &func_to_method_idx,
                    )
                };
                replay_or_rebuild_entity_annotations(
                    module,
                    fidelity,
                    cls_tpl.map(|t| &t.annotations),
                    &cls_data.annotations,
                    &class_desc_sids,
                    &func_to_method_idx,
                    &field_to_field_idx,
                    &mut mat,
                    &mut validator,
                    &mut mat_orig,
                )?
            };
            if let Some(cls) = classes.get_mut(&desc_sid) {
                cls.annotations = cls_anns;
            }
            for (fi, fdata) in cls_data.fields.iter().enumerate() {
                let ftpl_ann = cls_tpl
                    .and_then(|t| {
                        matched_field_tpls[ci]
                            .get(fi)
                            .copied()
                            .flatten()
                            .and_then(|t_idx| t.fields.get(t_idx))
                    })
                    .map(|ft| &ft.annotations);
                let f_anns = {
                    let mut mat_orig = |pool: &mut StringPool,
                                        lits: &mut Vec<LiteralArray>,
                                        orig_idx: LiteralArrayIdx|
                     -> Option<LiteralArrayIdx> {
                        lossless_lits.materialize_orig(
                            orig_idx,
                            fidelity,
                            pool,
                            lits,
                            &class_desc_sids,
                            &func_to_method_idx,
                        )
                    };
                    replay_or_rebuild_entity_annotations(
                        module,
                        fidelity,
                        ftpl_ann,
                        &fdata.annotations,
                        &class_desc_sids,
                        &func_to_method_idx,
                        &field_to_field_idx,
                        &mut mat,
                        &mut validator,
                        &mut mat_orig,
                    )?
                };
                let (f_desc, f_pos) = field_slots[ci][fi];
                if let Some(cls) = classes.get_mut(&f_desc)
                    && let Some(field) = cls.fields.get_mut(f_pos)
                {
                    field.annotations = f_anns;
                }
            }
        }

        let need_slot_ann = body_ic_sizes.iter().flatten().any(|&ic| ic > 0);
        let slot_ann_sids = if need_slot_ann {
            Some(ensure_slot_number_ann_record_in_parts(
                mat.strings_mut(),
                classes,
            ))
        } else if let Some(desc_sid) = mat.strings().get(SLOT_NUMBER_ANN_DESC) {
            let elem_sid = mat.strings_mut().get_or_intern(SLOT_NUMBER_ELEM);
            Some((desc_sid, elem_sid))
        } else {
            None
        };

        let mut call_type_ann_sids: Option<(StringId, StringId)> = None;

        for (fi, func_data) in module.functions.iter().enumerate() {
            let mtpl = matched_method_tpls[fi].and_then(|idx| fidelity.methods.get(idx));
            let m_anns = {
                let mut mat_orig = |pool: &mut StringPool,
                                    lits: &mut Vec<LiteralArray>,
                                    orig_idx: LiteralArrayIdx|
                 -> Option<LiteralArrayIdx> {
                    lossless_lits.materialize_orig(
                        orig_idx,
                        fidelity,
                        pool,
                        lits,
                        &class_desc_sids,
                        &func_to_method_idx,
                    )
                };
                replay_or_rebuild_entity_annotations(
                    module,
                    fidelity,
                    mtpl.map(|t| &t.annotations),
                    &func_data.annotations,
                    &class_desc_sids,
                    &func_to_method_idx,
                    &field_to_field_idx,
                    &mut mat,
                    &mut validator,
                    &mut mat_orig,
                )?
            };
            let param_anns = if let Some(tpl) = mtpl
                && tpl.param_annotations_still_valid(func_data)
                && (!tpl.param_annotations.is_empty() || !tpl.param_annotations.capture_complete)
            {
                let (pool, lits) = mat.strings_and_lits_mut();
                let mut resolve_orig =
                    |p: &mut StringPool, orig_idx: LiteralArrayIdx| -> Option<LiteralArrayIdx> {
                        if !validator.validate_wire_only_slot(orig_idx) {
                            return None;
                        }
                        lossless_lits.materialize_orig(
                            orig_idx,
                            fidelity,
                            p,
                            lits,
                            &class_desc_sids,
                            &func_to_method_idx,
                        )
                    };
                fidelity.ann_arena.replay_param_annotations(
                    module,
                    &tpl.param_annotations,
                    &fidelity.wire_strings,
                    pool,
                    &class_desc_sids,
                    &func_to_method_idx,
                    &field_to_field_idx,
                    &mut resolve_orig,
                )?
            } else {
                ParamAnnotations::default()
            };

            let (desc_sid, mi) = func_slots[fi];
            if let Some(cls) = classes.get_mut(&desc_sid)
                && let Some(method) = cls.methods.get_mut(mi)
            {
                method.annotations = m_anns;
                method.param_annotations = param_anns;
                if let Some(ic) = body_ic_sizes[fi] {
                    sync_method_slot_annotation(
                        &mut method.annotations,
                        mat.strings(),
                        slot_ann_sids,
                        ic,
                    );
                } else if mtpl.is_some_and(|t| t.had_body)
                    && func_data.blocks.is_empty()
                    && func_data.is_bodyless()
                {
                    strip_method_slot_annotation(
                        &mut method.annotations,
                        mat.strings(),
                        slot_ann_sids,
                    );
                }
            }
            sync_explicit_dynamic_call_type_annotation(
                func_data,
                desc_sid,
                mi,
                mat.strings_mut(),
                classes,
                &mut call_type_ann_sids,
            );
        }
    }

    Ok(file)
}

fn rewrite_dynamic_lossless_owned(
    lifted: &LiftedAbc,
    base_file: File,
    options: LowerOptions,
) -> Result<File, LowerError> {
    let module = &lifted.module;
    let fidelity = &lifted.fidelity;
    if base_file.dialect() == Some(erek_abc::Dialect::Static) {
        return Err(LowerError::IncompatibleBaseFile {
            reason: "Dialect::Static base .abc container cannot be rewritten via dynamic lowering"
                .to_string(),
        });
    }
    validate_dynamic_bodyless_functions(module, None)?;
    let all_syms_unchanged = fidelity.all_lifted_syms_unchanged(&module.sym);
    let standalone_esm = validate_and_resolve_standalone_es_module(module)?;
    let standalone_esm_unchanged = match &standalone_esm {
        Some(esm) => {
            all_syms_unchanged
                && esm.imports == fidelity.lifted_standalone_imports.as_slice()
                && esm.exports == fidelity.lifted_standalone_exports.as_slice()
                && esm.requests == fidelity.lifted_standalone_requests.as_slice()
        }
        None => {
            fidelity.lifted_standalone_imports.is_empty()
                && fidelity.lifted_standalone_exports.is_empty()
                && fidelity.lifted_standalone_requests.is_empty()
        }
    };

    let mut validator = LiteralTemplateValidator::new(module, fidelity);
    let valid_occs = validator.build_valid_occurrences();

    let mut out = base_file;
    let base_index = BaseEntityIndex::from_file(module, &out);

    let mut class_desc_sids: Vec<StringId> = Vec::with_capacity(module.classes.len());
    for cls_data in &module.classes {
        let desc_sid = intern_sym(&module.sym, &mut out.strings, cls_data.descriptor).ok_or(
            LowerError::UntraceableEntity {
                func: FuncId::new(0),
                kind: EntityKind::StringId,
                raw: cls_data.descriptor.0,
            },
        )?;
        class_desc_sids.push(desc_sid);
    }

    let base_class_sids: Vec<StringId> = out.classes.keys().copied().collect();
    let mut base_method_locs: Vec<(StringId, usize)> = Vec::new();
    let mut base_method_had_body: Vec<bool> = Vec::new();
    let mut base_field_locs: Vec<(StringId, usize)> = Vec::new();
    for (ci, &old_desc_sid) in base_class_sids.iter().enumerate() {
        let new_desc_sid = class_desc_sids.get(ci).copied().unwrap_or(old_desc_sid);
        if let Some(cls) = out.classes.get_mut(&old_desc_sid) {
            for (mi, m) in cls.methods.iter_mut().enumerate() {
                let fi = base_method_locs.len();
                base_method_locs.push((new_desc_sid, mi));
                base_method_had_body.push(m.body.is_some());
                if module
                    .functions
                    .get(fi)
                    .is_some_and(|f| !f.blocks.is_empty() || f.is_bodyless())
                {
                    m.body = None;
                }
            }
            for fi in 0..cls.fields.len() {
                base_field_locs.push((new_desc_sid, fi));
            }
        }
    }

    let mut renamed_class_sid_map: HashMap<StringId, StringId> = HashMap::new();
    let mut moved_base_classes: Vec<(usize, Class)> = Vec::new();
    for (ci, &old_sid) in base_class_sids.iter().enumerate() {
        if let Some(&new_sid) = class_desc_sids.get(ci)
            && new_sid != old_sid
        {
            renamed_class_sid_map.insert(old_sid, new_sid);
            if let Some(cls) = out.classes.remove(&old_sid) {
                moved_base_classes.push((ci, cls));
            }
        }
    }
    for (ci, mut cls) in moved_base_classes {
        let new_sid = class_desc_sids[ci];
        cls.descriptor = new_sid;
        if let Some(tpl) = fidelity.classes.get(ci)
            && tpl.lifted_name == tpl.lifted_descriptor
            && module.classes[ci].name == tpl.lifted_name
        {
            cls.name = new_sid;
        }
        out.classes.insert(new_sid, cls);
    }
    remap_renamed_class_sids_in_file(&mut out, &renamed_class_sid_map);

    let cls_func_flags = summarize_dynamic_class_funcs(module);

    type FieldSlotMap = HashMap<(StringId, Type), usize>;
    let mut is_synth_class: Vec<bool> = Vec::with_capacity(module.classes.len());
    let mut field_slots: Vec<Vec<(StringId, usize)>> = Vec::with_capacity(module.classes.len());
    let mut matched_field_tpls: Vec<Vec<Option<usize>>> = Vec::with_capacity(module.classes.len());
    let mut deferred_lit_field_slots: Vec<(StringId, usize, ConstId)> = Vec::new();
    let mut class_field_indices: HashMap<StringId, (FieldSlotMap, usize)> = HashMap::new();

    let mut handled_standalone_md = false;
    let mut handled_standalone_phase = false;
    let mut standalone_record_class_sid: Option<StringId> = None;
    let mut rebuilt_standalone_md_phase = if !standalone_esm_unchanged {
        match &standalone_esm {
            Some(esm) => Some(build_module_data(
                &module.sym,
                &mut out.strings,
                esm.imports,
                esm.exports,
                esm.requests,
            )?),
            None => None,
        }
    } else {
        None
    };

    for (ci, cls_data) in module.classes.iter().enumerate() {
        let cid = ClassId::new(ci as u32);
        let desc_sid = class_desc_sids[ci];
        let exists_in_base = out.classes.contains_key(&desc_sid);
        if !exists_in_base
            && is_untouched_foreign_stub_class(
                ci,
                cid,
                cls_data,
                module,
                fidelity,
                cls_func_flags[ci].owns_any,
            )
        {
            is_synth_class.push(false);
            field_slots.push(Vec::new());
            matched_field_tpls.push(Vec::new());
            continue;
        }
        let is_new_cls = !exists_in_base;
        is_synth_class.push(is_new_cls);

        if is_new_cls {
            let name_sid =
                intern_sym(&module.sym, &mut out.strings, cls_data.name).unwrap_or(desc_sid);
            let is_external = is_external_class(cid, cls_data, module);
            let mut flags = modifiers_to_access_flags(cls_data.modifiers);
            if (cls_data.role.is_global() || out.strings.as_str(desc_sid) == Some("L_GLOBAL;"))
                && standalone_esm.is_some()
            {
                flags |= AccessFlags::PUBLIC;
            }
            let super_class = cls_data
                .super_class
                .and_then(|sc| class_desc_sids.get(sc.index()).copied());
            let interfaces = cls_data
                .interfaces
                .iter()
                .filter_map(|ic| class_desc_sids.get(ic.index()).copied())
                .collect();
            let source_file = cls_data
                .source_file
                .and_then(|sf| intern_sym(&module.sym, &mut out.strings, sf));
            out.classes.insert(
                desc_sid,
                Class {
                    descriptor: desc_sid,
                    name: name_sid,
                    access_flags: flags,
                    source_lang: source_lang_to_file(cls_data.source_lang),
                    source_file,
                    is_external,
                    super_class,
                    interfaces,
                    methods: Vec::new(),
                    fields: Vec::new(),
                    annotations: Annotations::default(),
                },
            );
        }

        let cls_tpl_opt = fidelity.classes.get(ci);
        if !is_new_cls && let Some(tpl) = cls_tpl_opt {
            let new_name_sid = if cls_data.name != tpl.lifted_name
                || !fidelity.sym_unchanged(&module.sym, cls_data.name)
            {
                Some(intern_sym(&module.sym, &mut out.strings, cls_data.name).unwrap_or(desc_sid))
            } else {
                None
            };
            let new_sf_sid = if cls_data.source_file != tpl.lifted_source_file
                || cls_data
                    .source_file
                    .is_some_and(|sf| !fidelity.sym_unchanged(&module.sym, sf))
            {
                Some(
                    cls_data
                        .source_file
                        .and_then(|sf| intern_sym(&module.sym, &mut out.strings, sf)),
                )
            } else {
                None
            };
            let mods_changed = cls_data.modifiers != tpl.lifted_modifiers;
            let lang_changed = cls_data.source_lang != tpl.lifted_source_lang;
            let super_changed = cls_data.super_class != tpl.lifted_super_class;
            let ifaces_changed = cls_data.interfaces != tpl.lifted_interfaces;
            let resolved_ext = resolve_lossless_dynamic_class_is_external(
                cid,
                cls_data,
                module,
                Some(tpl),
                cls_func_flags[ci].has_defined,
            );
            let had_lifted_standalone_esm = !fidelity.lifted_standalone_imports.is_empty()
                || !fidelity.lifted_standalone_exports.is_empty()
                || !fidelity.lifted_standalone_requests.is_empty();
            let needs_global_esm_public = (cls_data.role.is_global()
                || out.strings.as_str(desc_sid) == Some("L_GLOBAL;"))
                && standalone_esm.is_some();
            if let Some(cls) = out.classes.get_mut(&desc_sid) {
                if let Some(ns) = new_name_sid {
                    cls.name = ns;
                }
                if let Some(sf) = new_sf_sid {
                    cls.source_file = sf;
                }
                if mods_changed {
                    let mut fl = modifiers_to_access_flags(cls_data.modifiers);
                    if needs_global_esm_public {
                        fl |= AccessFlags::PUBLIC;
                    }
                    cls.access_flags = fl;
                } else if needs_global_esm_public && !had_lifted_standalone_esm {
                    cls.access_flags |= AccessFlags::PUBLIC;
                }
                cls.is_external = resolved_ext;
                if lang_changed {
                    cls.source_lang = source_lang_to_file(cls_data.source_lang);
                }
                if super_changed {
                    cls.super_class = cls_data
                        .super_class
                        .and_then(|sc| class_desc_sids.get(sc.index()).copied());
                }
                if ifaces_changed {
                    cls.interfaces = cls_data
                        .interfaces
                        .iter()
                        .filter_map(|ic| class_desc_sids.get(ic.index()).copied())
                        .collect();
                }
            }
        }
        let class_scope_unchanged = cls_tpl_opt.is_some_and(|tpl| {
            cls_data.scope_names == tpl.lifted_scope_names
                && cls_data
                    .scope_names
                    .is_none_or(|sc| fidelity.const_syms_unchanged(module, sc))
        });
        let cur_cls_esm = module.class_es_module(cid);
        let class_esm_unchanged = cls_tpl_opt.is_some_and(|tpl| {
            (all_syms_unchanged || cur_cls_esm.is_none())
                && cur_cls_esm == tpl.lifted_es_module.as_ref()
        });
        let mut rebuilt_cls_md_phase = if !class_esm_unchanged && !is_new_cls {
            match cur_cls_esm {
                Some(es) => Some(build_module_data(
                    &module.sym,
                    &mut out.strings,
                    &es.imports,
                    &es.exports,
                    &es.module_requests,
                )?),
                None => None,
            }
        } else {
            None
        };
        let mut handled_class_scope = false;
        let mut handled_class_md = false;
        let mut handled_class_phase = false;

        let empty_ftpls: &[FidelityFieldTemplate] = &[];
        let ftpls = cls_tpl_opt.map_or(empty_ftpls, |t| t.fields.as_slice());
        let mut used_ftpls = vec![false; ftpls.len()];

        let mut cls_field_slots = Vec::with_capacity(cls_data.fields.len());
        let mut cls_matched_ftpls = Vec::with_capacity(cls_data.fields.len());
        if !cls_data.fields.is_empty() {
            let base_cls_fields_len = if is_new_cls {
                0
            } else {
                out.classes.get(&desc_sid).map_or(0, |c| c.fields.len())
            };
            let (field_map, base_field_count) =
                class_field_indices.entry(desc_sid).or_insert_with(|| {
                    let existing_fields = out
                        .classes
                        .get(&desc_sid)
                        .map_or(&[][..], |c| c.fields.as_slice());
                    let mut map =
                        HashMap::with_capacity(existing_fields.len() + cls_data.fields.len());
                    for (idx, ef) in existing_fields.iter().enumerate() {
                        map.entry((ef.name, ef.field_type)).or_insert(idx);
                    }
                    (map, base_cls_fields_len)
                });
            let base_field_count = *base_field_count;

            for (fi, fdata) in cls_data.fields.iter().enumerate() {
                let matched =
                    match_field_template(fi, fdata, fidelity, &module.sym, ftpls, &mut used_ftpls);
                cls_matched_ftpls.push(matched.map(|(idx, _)| idx));
                let f_sid = intern_sym(&module.sym, &mut out.strings, fdata.name).ok_or(
                    LowerError::UntraceableEntity {
                        func: FuncId::new(0),
                        kind: EntityKind::StringId,
                        raw: fdata.name.0,
                    },
                )?;
                let f_ty = match matched {
                    Some((_, ftpl)) if fdata.ty == ftpl.lifted_ty => ftpl
                        .field_type
                        .to_file_type(&fidelity.wire_strings, &mut out.strings, &class_desc_sids)
                        .unwrap_or_else(|| ty_to_file(&fdata.ty, &class_desc_sids)),
                    _ => ty_to_file(&fdata.ty, &class_desc_sids),
                };
                let f_key = (f_sid, f_ty);
                let lit_iv = check_dynamic_field_lit(module, fdata)?;

                let existing_pos = matched
                    .and_then(|(t_idx, _)| (t_idx < base_field_count).then_some(t_idx))
                    .or_else(|| field_map.get(&f_key).copied());

                if let Some(pos) = existing_pos {
                    if let Some((_, ftpl)) = matched {
                        if (fdata.ty != ftpl.lifted_ty || fdata.modifiers != ftpl.lifted_modifiers)
                            && let Some(cls) = out.classes.get_mut(&desc_sid)
                            && let Some(ef) = cls.fields.get_mut(pos)
                        {
                            if fdata.ty != ftpl.lifted_ty {
                                ef.field_type = f_ty;
                            }
                            if fdata.modifiers != ftpl.lifted_modifiers {
                                ef.access_flags = modifiers_to_access_flags(fdata.modifiers);
                                ef.is_external = false;
                            }
                        }
                        let iv_unchanged = fdata.initial_value == ftpl.lifted_initial_value
                            && fdata
                                .initial_value
                                .is_none_or(|cid| fidelity.const_syms_unchanged(module, cid));
                        match ftpl.role {
                            FidelityFieldRole::ClassScopeNames { orig_idx, .. } => {
                                handled_class_scope = true;
                                if let Some(sn_cid) = cls_data.scope_names {
                                    if !class_scope_unchanged
                                        || !validator.validate_pair(orig_idx, sn_cid)
                                    {
                                        deferred_lit_field_slots.push((desc_sid, pos, sn_cid));
                                    }
                                } else if let Some(cls) = out.classes.get_mut(&desc_sid)
                                    && let Some(ef) = cls.fields.get_mut(pos)
                                {
                                    ef.initial_value = None;
                                }
                            }
                            FidelityFieldRole::ClassModuleData => {
                                handled_class_md = true;
                                if !class_esm_unchanged
                                    && let Some(cls) = out.classes.get_mut(&desc_sid)
                                    && let Some(ef) = cls.fields.get_mut(pos)
                                {
                                    ef.initial_value = rebuilt_cls_md_phase
                                        .as_mut()
                                        .map(|(md, _)| FieldValue::ModuleData(md.clone()));
                                }
                            }
                            FidelityFieldRole::ClassModulePhase => {
                                handled_class_phase = true;
                                if !class_esm_unchanged
                                    && let Some(cls) = out.classes.get_mut(&desc_sid)
                                    && let Some(ef) = cls.fields.get_mut(pos)
                                {
                                    ef.initial_value = rebuilt_cls_md_phase
                                        .as_mut()
                                        .and_then(|(_, ph)| ph.take())
                                        .map(FieldValue::ModuleRequestPhase);
                                }
                            }
                            FidelityFieldRole::StandaloneModuleData => {
                                let first_slot = !handled_standalone_md;
                                handled_standalone_md = true;
                                standalone_record_class_sid.get_or_insert(desc_sid);
                                if !standalone_esm_unchanged
                                    && let Some(cls) = out.classes.get_mut(&desc_sid)
                                    && let Some(ef) = cls.fields.get_mut(pos)
                                {
                                    ef.initial_value = if first_slot {
                                        rebuilt_standalone_md_phase
                                            .as_mut()
                                            .map(|(md, _)| FieldValue::ModuleData(md.clone()))
                                    } else {
                                        None
                                    };
                                }
                            }
                            FidelityFieldRole::StandaloneModulePhase => {
                                let first_phase = !handled_standalone_phase;
                                handled_standalone_phase = true;
                                standalone_record_class_sid.get_or_insert(desc_sid);
                                if !standalone_esm_unchanged
                                    && let Some(cls) = out.classes.get_mut(&desc_sid)
                                    && let Some(ef) = cls.fields.get_mut(pos)
                                {
                                    ef.initial_value = if first_phase {
                                        rebuilt_standalone_md_phase
                                            .as_mut()
                                            .and_then(|(_, ph)| ph.take())
                                            .map(FieldValue::ModuleRequestPhase)
                                    } else {
                                        None
                                    };
                                }
                            }
                            FidelityFieldRole::StandaloneScopeNames { .. }
                            | FidelityFieldRole::TypeSummaryOffset { .. } => {
                                if fdata.initial_value != ftpl.lifted_initial_value
                                    && fdata.initial_value.is_some()
                                {
                                    if let Some(iv_cid) = lit_iv {
                                        deferred_lit_field_slots.push((desc_sid, pos, iv_cid));
                                    } else {
                                        let File {
                                            strings, classes, ..
                                        } = &mut out;
                                        if let Some(cls) = classes.get_mut(&desc_sid)
                                            && let Some(ef) = cls.fields.get_mut(pos)
                                        {
                                            ef.initial_value = build_dynamic_field_init_value(
                                                module,
                                                fdata,
                                                ef.field_type,
                                                strings,
                                            );
                                        }
                                    }
                                }
                            }
                            FidelityFieldRole::Normal => {
                                let File {
                                    strings, classes, ..
                                } = &mut out;
                                if let Some(cls) = classes.get_mut(&desc_sid)
                                    && let Some(ef) = cls.fields.get_mut(pos)
                                {
                                    let is_array_ref =
                                        is_array_ref_field_type(ef.field_type, strings);
                                    if let Some(iv_cid) = fdata.initial_value
                                        && lit_iv.is_some() != is_array_ref
                                    {
                                        return Err(LowerError::UntraceableEntity {
                                            func: FuncId::new(0),
                                            kind: EntityKind::LiteralarrayId,
                                            raw: iv_cid.0,
                                        });
                                    }
                                    if let Some(iv_cid) = lit_iv {
                                        let keep_orig = match &ftpl.wire_value {
                                            Some(FidelityFieldValue::LiteralArrayRef {
                                                orig_idx,
                                                ..
                                            }) => validator.validate_pair(*orig_idx, iv_cid),
                                            _ => false,
                                        };
                                        if !keep_orig {
                                            deferred_lit_field_slots.push((desc_sid, pos, iv_cid));
                                        }
                                    } else if !iv_unchanged || fdata.ty != ftpl.lifted_ty {
                                        ef.initial_value = build_dynamic_field_init_value(
                                            module,
                                            fdata,
                                            ef.field_type,
                                            strings,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    cls_field_slots.push((desc_sid, pos));
                } else {
                    let shell =
                        build_field_shell(module, fdata, f_sid, &class_desc_sids, &mut out.strings);
                    if let Some(iv_cid) = fdata.initial_value
                        && lit_iv.is_some()
                            != is_array_ref_field_type(shell.field_type, &out.strings)
                    {
                        return Err(LowerError::UntraceableEntity {
                            func: FuncId::new(0),
                            kind: EntityKind::LiteralarrayId,
                            raw: iv_cid.0,
                        });
                    }
                    let cls =
                        out.classes
                            .get_mut(&desc_sid)
                            .ok_or(LowerError::UntraceableEntity {
                                func: FuncId::new(0),
                                kind: EntityKind::StringId,
                                raw: cls_data.descriptor.0,
                            })?;
                    let pos = cls.fields.len();
                    cls.fields.push(shell);
                    field_map.insert(f_key, pos);
                    if let Some(iv_cid) = lit_iv {
                        deferred_lit_field_slots.push((desc_sid, pos, iv_cid));
                    }
                    cls_field_slots.push((desc_sid, pos));
                }
            }
        }
        field_slots.push(cls_field_slots);
        matched_field_tpls.push(cls_matched_ftpls);

        if (is_new_cls || !handled_class_scope)
            && let Some(sn_cid) = cls_data.scope_names
        {
            let sn_name = out.strings.get_or_intern(SCOPE_NAMES_FIELD);
            if let Some(cls) = out.classes.get_mut(&desc_sid) {
                let reused_slot = cls.fields.iter().enumerate().find_map(|(idx, f)| {
                    (f.name == sn_name
                        && f.field_type == Type::U32
                        && f.initial_value.is_none()
                        && !deferred_lit_field_slots
                            .iter()
                            .any(|&(d, s, _)| d == desc_sid && s == idx))
                    .then_some(idx)
                });
                let slot_idx = if let Some(existing_idx) = reused_slot {
                    existing_idx
                } else {
                    let idx = cls.fields.len();
                    cls.fields.push(Field {
                        name: sn_name,
                        offset: 0,
                        field_type: Type::U32,
                        access_flags: AccessFlags::STATIC,
                        is_external: false,
                        initial_value: None,
                        annotations: Annotations::default(),
                    });
                    if let Some((field_map, _)) = class_field_indices.get_mut(&desc_sid) {
                        field_map.entry((sn_name, Type::U32)).or_insert(idx);
                    }
                    idx
                };
                deferred_lit_field_slots.push((desc_sid, slot_idx, sn_cid));
            }
        }

        if is_new_cls {
            if let Some(es_mod) = cur_cls_esm {
                let (md, phase_opt) = build_module_data(
                    &module.sym,
                    &mut out.strings,
                    &es_mod.imports,
                    &es_mod.exports,
                    &es_mod.module_requests,
                )?;
                append_class_esm_fields(
                    &mut out,
                    desc_sid,
                    md,
                    phase_opt,
                    &mut class_field_indices,
                );
            }
        } else if !handled_class_md {
            if let Some((md, phase_opt)) = rebuilt_cls_md_phase {
                append_class_esm_fields(
                    &mut out,
                    desc_sid,
                    md,
                    phase_opt,
                    &mut class_field_indices,
                );
            }
        } else if !handled_class_phase && let Some((_, Some(ph))) = rebuilt_cls_md_phase {
            let pname = out.strings.get_or_intern(MODULE_REQUEST_PHASE_FIELD);
            if let Some(cls) = out.classes.get_mut(&desc_sid) {
                let ph_idx = cls.fields.len();
                cls.fields.push(Field {
                    name: pname,
                    offset: 0,
                    field_type: Type::U32,
                    access_flags: AccessFlags::STATIC,
                    is_external: false,
                    initial_value: Some(FieldValue::ModuleRequestPhase(ph)),
                    annotations: Annotations::default(),
                });
                if let Some((field_map, _)) = class_field_indices.get_mut(&desc_sid) {
                    field_map.entry((pname, Type::U32)).or_insert(ph_idx);
                }
            }
        }
    }

    if !handled_standalone_md {
        let has_existing_mod_record = file_has_standalone_module_data(&out);
        if let Some(esm) = standalone_esm {
            if has_existing_mod_record {
                if let Some(mrid) = esm.unowned_record {
                    return Err(LowerError::ConflictingStandaloneEsm {
                        record: mrid,
                        reason: "base .abc file already carries a standalone ModuleData record",
                    });
                }
            } else {
                let (md, phase_opt) = match rebuilt_standalone_md_phase.take() {
                    Some(pair) => pair,
                    None => build_module_data(
                        &module.sym,
                        &mut out.strings,
                        esm.imports,
                        esm.exports,
                        esm.requests,
                    )?,
                };
                let rec_desc = out.strings.get_or_intern(ES_MODULE_RECORD_DESCRIPTOR);
                let field_name = out.strings.get_or_intern(MODULE_RECORD_IDX_FIELD);
                let mut fields = vec![Field {
                    name: field_name,
                    offset: 0,
                    field_type: Type::U32,
                    access_flags: AccessFlags::STATIC,
                    is_external: false,
                    initial_value: Some(FieldValue::ModuleData(md)),
                    annotations: Annotations::default(),
                }];
                if let Some(ph) = phase_opt {
                    let ph_name = out.strings.get_or_intern(MODULE_REQUEST_PHASE_FIELD);
                    fields.push(Field {
                        name: ph_name,
                        offset: 0,
                        field_type: Type::U32,
                        access_flags: AccessFlags::STATIC,
                        is_external: false,
                        initial_value: Some(FieldValue::ModuleRequestPhase(ph)),
                        annotations: Annotations::default(),
                    });
                }
                out.classes
                    .entry(rec_desc)
                    .and_modify(|cls| cls.fields.extend(fields.clone()))
                    .or_insert_with(|| Class {
                        descriptor: rec_desc,
                        name: rec_desc,
                        access_flags: AccessFlags::PUBLIC,
                        source_lang: FileSourceLang::EcmaScript,
                        source_file: None,
                        is_external: false,
                        super_class: None,
                        interfaces: Vec::new(),
                        methods: Vec::new(),
                        fields,
                        annotations: Annotations::default(),
                    });
            }
        }
    } else if !handled_standalone_phase && let Some((_, Some(ph))) = rebuilt_standalone_md_phase {
        let rec_desc = standalone_record_class_sid
            .unwrap_or_else(|| out.strings.get_or_intern(ES_MODULE_RECORD_DESCRIPTOR));
        let ph_name = out.strings.get_or_intern(MODULE_REQUEST_PHASE_FIELD);
        if let Some(cls) = out.classes.get_mut(&rec_desc) {
            cls.fields.push(Field {
                name: ph_name,
                offset: 0,
                field_type: Type::U32,
                access_flags: AccessFlags::STATIC,
                is_external: false,
                initial_value: Some(FieldValue::ModuleRequestPhase(ph)),
                annotations: Annotations::default(),
            });
        }
    }

    // Place every `FuncId` into `out.classes`.
    let mut func_slots: Vec<(StringId, usize)> = Vec::with_capacity(module.functions.len());
    for (fi, func_data) in module.functions.iter().enumerate() {
        if let Some(&(desc_sid, mi)) = base_method_locs.get(fi) {
            if let Some(mtpl) = fidelity.methods.get(fi) {
                if func_data.class_id != mtpl.owner_class {
                    return Err(LowerError::IncompatibleBaseFile {
                        reason: format!(
                            "module function {fi} owner {:?} no longer corresponds to base_file method owner {:?}",
                            func_data.class_id, mtpl.owner_class
                        ),
                    });
                }
                let owner_lang_changed = mtpl.source_lang == mtpl.wire_owner_source_lang
                    && module
                        .classes
                        .get(func_data.class_id.index())
                        .is_some_and(|cd| cd.source_lang != mtpl.lifted_owner_source_lang);
                let wire_ext_mismatch = out
                    .classes
                    .get(&desc_sid)
                    .and_then(|c| c.methods.get(mi))
                    .is_some_and(|m| m.is_external != func_data.is_external);
                let header_mutated = func_data.name != mtpl.lifted_name
                    || !fidelity.sym_unchanged(&module.sym, func_data.name)
                    || func_data.modifiers != mtpl.lifted_modifiers
                    || func_data.kind != mtpl.lifted_kind
                    || func_data.is_external != mtpl.lifted_is_external
                    || wire_ext_mismatch
                    || func_data.sig != mtpl.lifted_sig
                    || (!func_data.is_external
                        && func_data.params.len() != mtpl.param_annotations.lifted_param_len)
                    || owner_lang_changed;
                if header_mutated {
                    let owner_lang = out
                        .classes
                        .get(&desc_sid)
                        .map_or(FileSourceLang::EcmaScript, |c| c.source_lang);
                    let updated = build_lossless_dynamic_method_shell(
                        module,
                        fidelity,
                        func_data,
                        Some(mtpl),
                        owner_lang,
                        &class_desc_sids,
                        &mut out.strings,
                    )?;
                    if let Some(cls) = out.classes.get_mut(&desc_sid)
                        && let Some(m) = cls.methods.get_mut(mi)
                    {
                        m.name = updated.name;
                        m.access_flags = updated.access_flags;
                        m.function_kind = updated.function_kind;
                        m.source_lang = updated.source_lang;
                        m.is_external = updated.is_external;
                        m.return_type = updated.return_type;
                        m.arg_types = updated.arg_types;
                    }
                }
            }
            func_slots.push((desc_sid, mi));
        } else {
            let desc_sid = match class_desc_sids.get(func_data.class_id.index()).copied() {
                Some(sid) => sid,
                None => module
                    .classes
                    .iter()
                    .enumerate()
                    .find(|(_, c)| c.role.is_global())
                    .and_then(|(ci, _)| class_desc_sids.get(ci).copied())
                    .or_else(|| out.classes.keys().next().copied())
                    .unwrap_or_else(|| ensure_global_class(&mut out)),
            };
            let cls_sid = if out.classes.contains_key(&desc_sid) {
                desc_sid
            } else {
                ensure_global_class(&mut out)
            };
            let owner_lang = out
                .classes
                .get(&cls_sid)
                .map_or(FileSourceLang::EcmaScript, |c| c.source_lang);
            let synth_method = build_method_shell(
                module,
                func_data,
                None,
                owner_lang,
                &class_desc_sids,
                &mut out.strings,
            )?;
            let cls =
                out.classes
                    .get_mut(&cls_sid)
                    .ok_or_else(|| LowerError::UntraceableEntity {
                        func: FuncId::new(fi as u32),
                        kind: EntityKind::StringId,
                        raw: cls_sid.index() as u32,
                    })?;
            let mi = cls.methods.len();
            cls.methods.push(synth_method);
            func_slots.push((cls_sid, mi));
        }
    }

    let need_slot_ann_record = crate::lower::isel::module_emits_any_ic(module);
    let slot_ann_sids = if need_slot_ann_record {
        Some(ensure_slot_number_ann_record(&mut out))
    } else if let Some(desc_sid) = out.strings.get(SLOT_NUMBER_ANN_DESC) {
        let elem_sid = out.strings.get_or_intern(SLOT_NUMBER_ELEM);
        Some((desc_sid, elem_sid))
    } else {
        None
    };

    let m_anns_mutated_flags: Vec<bool> = module
        .functions
        .iter()
        .enumerate()
        .map(|(fi, func_data)| {
            let is_synth_fn = fi >= base_method_locs.len();
            match fidelity.methods.get(fi) {
                Some(tpl) => {
                    !tpl.annotations.capture_complete
                        || tpl.annotations.has_entity_fallback
                        || func_data.annotations != tpl.annotations.lifted_ir_snapshot
                        || !func_data
                            .annotations
                            .iter()
                            .all(|a| fidelity.ir_ann_syms_unchanged(module, a))
                }
                None => is_synth_fn && !func_data.annotations.is_empty(),
            }
        })
        .collect();

    let func_to_method_idx = compute_func_method_indices(&out.classes, &func_slots);
    let field_to_field_idx = compute_field_indices(&out.classes, &field_slots);
    remap_existing_method_indices(&mut out, base_method_locs.len(), &func_to_method_idx);
    remap_existing_field_indices(&mut out, &base_field_locs);

    let mut prepared_debug: Vec<Option<PreparedDebugTables>> = std::iter::repeat_with(|| None)
        .take(module.functions.len())
        .collect();
    let mut body_ic_sizes: Vec<Option<u32>> = vec![None; module.functions.len()];
    let mut resolved_lit_fields: Vec<(StringId, usize, LiteralArrayIdx)> =
        Vec::with_capacity(deferred_lit_field_slots.len());
    {
        let File {
            strings,
            classes,
            literal_arrays,
            ..
        } = &mut out;
        let mut materializer = Materializer::new(
            module,
            strings,
            literal_arrays,
            &func_to_method_idx,
            Some(&base_index),
            false,
        );
        for batch in build_lower_batches(module) {
            let lowered_batch =
                lower_batch_lossless_parallel(module, batch.clone(), options, &valid_occs);
            for (offset, item_res) in lowered_batch.into_iter().enumerate() {
                let fi = batch.start + offset;
                if let Some((layout, sym_lits, dbg_tables)) = item_res? {
                    let func_id = FuncId::new(fi as u32);
                    let body = materializer.build_lossless_method_body_owned(
                        func_id,
                        layout,
                        &sym_lits,
                        fidelity,
                        |_mat, orig_idx| Some(orig_idx),
                    )?;
                    body_ic_sizes[fi] = body.ic_size;
                    prepared_debug[fi] = dbg_tables;
                    let (desc_sid, mi) = func_slots[fi];
                    if let Some(cls) = classes.get_mut(&desc_sid)
                        && let Some(m) = cls.methods.get_mut(mi)
                    {
                        m.body = Some(body);
                    }
                }
            }
        }
        for &(desc_sid, f_idx, lit_cid) in &deferred_lit_field_slots {
            let lit_idx =
                materializer
                    .literal_array_idx(lit_cid)
                    .ok_or(LowerError::UntraceableEntity {
                        func: FuncId::new(0),
                        kind: EntityKind::LiteralarrayId,
                        raw: lit_cid.0,
                    })?;
            resolved_lit_fields.push((desc_sid, f_idx, lit_idx));
        }
    }

    for (desc_sid, f_idx, lit_idx) in resolved_lit_fields {
        if let Some(cls) = out.classes.get_mut(&desc_sid)
            && let Some(field) = cls.fields.get_mut(f_idx)
        {
            field.initial_value = Some(FieldValue::literal_array_ref(lit_idx));
        }
    }

    // Invalidate & rebuild annotations on any mutated existing or newly synthesized
    // class, field, or method while preserving untouched sibling retention buckets (`B2`),
    // sharing a single `Materializer`.
    {
        let File {
            strings,
            classes,
            literal_arrays,
            ..
        } = &mut out;
        let mut mat = Materializer::new(
            module,
            strings,
            literal_arrays,
            &func_to_method_idx,
            Some(&base_index),
            false,
        );

        for (ci, cls_data) in module.classes.iter().enumerate() {
            let desc_sid = class_desc_sids[ci];
            let cls_tpl = fidelity.classes.get(ci);
            let cls_anns_mutated = match cls_tpl {
                Some(tpl) => {
                    !tpl.annotations.capture_complete
                        || tpl.annotations.has_entity_fallback
                        || cls_data.annotations != tpl.annotations.lifted_ir_snapshot
                        || !cls_data
                            .annotations
                            .iter()
                            .all(|a| fidelity.ir_ann_syms_unchanged(module, a))
                }
                None => is_synth_class[ci] && !cls_data.annotations.is_empty(),
            };
            if cls_anns_mutated {
                let mut keep_orig = |_pool: &mut StringPool,
                                     _lits: &mut Vec<LiteralArray>,
                                     orig_idx: LiteralArrayIdx|
                 -> Option<LiteralArrayIdx> { Some(orig_idx) };
                let cls_anns = replay_or_rebuild_entity_annotations(
                    module,
                    fidelity,
                    cls_tpl.map(|t| &t.annotations),
                    &cls_data.annotations,
                    &class_desc_sids,
                    &func_to_method_idx,
                    &field_to_field_idx,
                    &mut mat,
                    &mut validator,
                    &mut keep_orig,
                )?;
                if let Some(cls) = classes.get_mut(&desc_sid) {
                    cls.annotations = cls_anns;
                }
            }

            for (fi, fdata) in cls_data.fields.iter().enumerate() {
                let Some(&(f_desc, f_pos)) = field_slots.get(ci).and_then(|v| v.get(fi)) else {
                    continue;
                };
                let ftpl = cls_tpl.and_then(|tpl| {
                    matched_field_tpls
                        .get(ci)
                        .and_then(|v| v.get(fi))
                        .copied()
                        .flatten()
                        .and_then(|t_idx| tpl.fields.get(t_idx))
                });
                let f_anns_mutated = match ftpl {
                    Some(ft) => {
                        !ft.annotations.capture_complete
                            || ft.annotations.has_entity_fallback
                            || fdata.annotations != ft.annotations.lifted_ir_snapshot
                            || !fdata
                                .annotations
                                .iter()
                                .all(|a| fidelity.ir_ann_syms_unchanged(module, a))
                    }
                    None => !fdata.annotations.is_empty(),
                };
                if f_anns_mutated {
                    let mut keep_orig =
                        |_pool: &mut StringPool,
                         _lits: &mut Vec<LiteralArray>,
                         orig_idx: LiteralArrayIdx|
                         -> Option<LiteralArrayIdx> { Some(orig_idx) };
                    let f_anns = replay_or_rebuild_entity_annotations(
                        module,
                        fidelity,
                        ftpl.map(|ft| &ft.annotations),
                        &fdata.annotations,
                        &class_desc_sids,
                        &func_to_method_idx,
                        &field_to_field_idx,
                        &mut mat,
                        &mut validator,
                        &mut keep_orig,
                    )?;
                    if let Some(cls) = classes.get_mut(&f_desc)
                        && let Some(field) = cls.fields.get_mut(f_pos)
                    {
                        field.annotations = f_anns;
                    }
                }
            }
        }

        let mut call_type_ann_sids: Option<(StringId, StringId)> = None;
        for (fi, func_data) in module.functions.iter().enumerate() {
            let (desc_sid, mi) = func_slots[fi];
            let is_synth_fn = fi >= base_method_locs.len();
            let had_layout = body_ic_sizes[fi].is_some();
            let became_bodyless = base_method_had_body.get(fi).copied().unwrap_or(false)
                && func_data.blocks.is_empty()
                && func_data.is_bodyless();
            let mtpl = fidelity.methods.get(fi);
            let rebuilt_m_anns = if m_anns_mutated_flags[fi] {
                let mut keep_orig = |_pool: &mut StringPool,
                                     _lits: &mut Vec<LiteralArray>,
                                     orig_idx: LiteralArrayIdx|
                 -> Option<LiteralArrayIdx> { Some(orig_idx) };
                Some(replay_or_rebuild_entity_annotations(
                    module,
                    fidelity,
                    mtpl.map(|t| &t.annotations),
                    &func_data.annotations,
                    &class_desc_sids,
                    &func_to_method_idx,
                    &field_to_field_idx,
                    &mut mat,
                    &mut validator,
                    &mut keep_orig,
                )?)
            } else {
                None
            };
            let clear_param_anns =
                mtpl.is_some_and(|tpl| !tpl.param_annotations_still_valid(func_data));
            let replayed_param_anns = if let Some(tpl) = mtpl
                && tpl.param_annotations_still_valid(func_data)
                && (!tpl.param_annotations.capture_complete
                    || tpl.param_annotations.has_entity_fallback)
            {
                let (pool, _lits) = mat.strings_and_lits_mut();
                let mut resolve_orig =
                    |_p: &mut StringPool, orig_idx: LiteralArrayIdx| -> Option<LiteralArrayIdx> {
                        validator
                            .validate_wire_only_slot(orig_idx)
                            .then_some(orig_idx)
                    };
                Some(fidelity.ann_arena.replay_param_annotations(
                    module,
                    &tpl.param_annotations,
                    &fidelity.wire_strings,
                    pool,
                    &class_desc_sids,
                    &func_to_method_idx,
                    &field_to_field_idx,
                    &mut resolve_orig,
                )?)
            } else {
                None
            };

            let debug_rebuilt = if had_layout || is_synth_fn || became_bodyless {
                Some(finalize_method_debug(
                    module,
                    func_data,
                    prepared_debug[fi].take(),
                    mat.strings_mut(),
                ))
            } else {
                None
            };

            if let Some(cls) = classes.get_mut(&desc_sid)
                && let Some(m) = cls.methods.get_mut(mi)
            {
                if let Some(m_anns) = rebuilt_m_anns {
                    m.annotations = m_anns;
                }
                if clear_param_anns {
                    m.param_annotations = ParamAnnotations::default();
                } else if let Some(pa) = replayed_param_anns {
                    m.param_annotations = pa;
                }
                if let Some(dbg) = debug_rebuilt {
                    m.debug = dbg;
                }
                if let Some(ic) = body_ic_sizes[fi] {
                    sync_method_slot_annotation(
                        &mut m.annotations,
                        mat.strings(),
                        slot_ann_sids,
                        ic,
                    );
                } else if became_bodyless {
                    strip_method_slot_annotation(&mut m.annotations, mat.strings(), slot_ann_sids);
                }
            }
            sync_explicit_dynamic_call_type_annotation(
                func_data,
                desc_sid,
                mi,
                mat.strings_mut(),
                classes,
                &mut call_type_ann_sids,
            );
        }
    }

    Ok(out)
}

fn check_dynamic_field_lit(
    module: &Module,
    fdata: &FieldData,
) -> Result<Option<ConstId>, LowerError> {
    match fdata.initial_value {
        Some(iv_cid) => {
            let iv_const = module
                .consts
                .get(iv_cid)
                .ok_or(LowerError::UntraceableEntity {
                    func: FuncId::new(0),
                    kind: EntityKind::LiteralarrayId,
                    raw: iv_cid.0,
                })?;
            Ok(is_literal_array_field_const(iv_const).then_some(iv_cid))
        }
        None => Ok(None),
    }
}

type DynFieldSlotMap = HashMap<(StringId, Type), usize>;

fn append_class_esm_fields(
    out: &mut File,
    desc_sid: StringId,
    md: erek_abc::model::ModuleData,
    phase_opt: Option<erek_abc::model::ModuleRequestPhase>,
    class_field_indices: &mut HashMap<StringId, (DynFieldSlotMap, usize)>,
) {
    let mr_name = out.strings.get_or_intern(MODULE_RECORD_IDX_FIELD);
    let pname_opt = phase_opt
        .as_ref()
        .map(|_| out.strings.get_or_intern(MODULE_REQUEST_PHASE_FIELD));
    if let Some(cls) = out.classes.get_mut(&desc_sid) {
        let mr_idx = cls.fields.len();
        cls.fields.push(Field {
            name: mr_name,
            offset: 0,
            field_type: Type::U32,
            access_flags: AccessFlags::STATIC,
            is_external: false,
            initial_value: Some(FieldValue::ModuleData(md)),
            annotations: Annotations::default(),
        });
        if let Some((field_map, _)) = class_field_indices.get_mut(&desc_sid) {
            field_map.entry((mr_name, Type::U32)).or_insert(mr_idx);
        }
        if let (Some(ph), Some(pname)) = (phase_opt, pname_opt) {
            let ph_idx = cls.fields.len();
            cls.fields.push(Field {
                name: pname,
                offset: 0,
                field_type: Type::U32,
                access_flags: AccessFlags::STATIC,
                is_external: false,
                initial_value: Some(FieldValue::ModuleRequestPhase(ph)),
                annotations: Annotations::default(),
            });
            if let Some((field_map, _)) = class_field_indices.get_mut(&desc_sid) {
                field_map.entry((pname, Type::U32)).or_insert(ph_idx);
            }
        }
    }
}
