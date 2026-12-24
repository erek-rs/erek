//! Module-level `Dialect::StaticArkTS` body lowering, container-preserving
//! static `.abc` rewriting, and standalone `FileType::Static` (`0.0.0.6`–`0.1.0.7`)
//! module lowering (`#137`).

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

use erek_abc::isa::EntityKind;
use erek_abc::model::{
    Annotations, ColumnEntry, LineEntry, MethodDebugInfo, ParamAnnotations, ParamInfo,
    StaticCodeStorage, StaticMethodCode, StaticMethodEntities,
};
use erek_abc::{
    AccessFlags, CatchBlock, Class, Field, FieldIdx, FieldValue, File, FileType,
    FunctionKind as FileFunctionKind, LiteralArray, LiteralArrayIdx, Method, MethodBody,
    MethodCode, MethodEntities, MethodIdx, SourceLang as FileSourceLang, StaticEntityRef, StringId,
    StringPool, TryBlock, Type, Version,
};
use erek_ir::{
    ClassData, ClassId, ConstId, ConstView, FieldData, FuncId, FunctionKind as IrFunctionKind,
    InstId, Modifiers, Module, ModuleRecordId, ModuleRecordKind, Op, SourceLang as IrSourceLang,
    StaticTy, Sym, Ty,
};
use rayon::prelude::*;

use super::isel::SymbolicStaticEntity;
use super::reg_kind::{RegKind, RegKindMap};
use super::{
    StaticLayoutResult, check_static_module_homogeneity, lower_static_function_core,
    lower_static_function_core_with_occurrences,
};
use crate::fidelity::{
    AbcFidelity, FidelityFieldValue, FidelityMethodTemplate, LiftedAbc, LiteralTemplateValidator,
    LosslessLitMaterializer, ValidOccurrences,
};
use crate::lower::layout::LoweredTryBlock;
use crate::lower::method_body::BaseEntityIndex;
use crate::lower::module_lower::{
    Materializer, build_annotations, build_lower_batches, compute_field_indices,
    compute_func_method_indices, file_annotations_match_ir, intern_sym, is_array_ref_field_type,
    is_literal_array_field_const, match_field_template, remap_existing_field_indices,
    remap_existing_method_indices, remap_renamed_class_sids_in_file,
    replay_or_rebuild_entity_annotations, source_lang_to_file,
};
use crate::lower::{LowerError, LowerOptions};

const BYNAME_FALLBACK_CLASS_DESC: &str = "L%%erek_byname;";
const STD_CORE_OBJECT_DESC: &str = "Lstd/core/Object;";
const STATIC_NATIVE_FLAGS: AccessFlags = AccessFlags::from_bits_retain(
    AccessFlags::NATIVE.bits()
        | AccessFlags::FAST_NATIVE.bits()
        | AccessFlags::CRITICAL_NATIVE.bits(),
);

pub(crate) fn validate_static_bodyless_functions(
    module: &Module,
    passthrough_base: Option<&File>,
) -> Result<(), LowerError> {
    let mut base_methods: Option<Vec<bool>> = None;
    for (fi, fd) in module.functions.iter().enumerate() {
        if !fd.blocks.is_empty() || fd.is_bodyless() {
            continue;
        }
        if let Some(base) = passthrough_base {
            let methods = base_methods.get_or_insert_with(|| {
                let mut v = Vec::new();
                for cls in base.classes.values() {
                    for m in &cls.methods {
                        let valid_passthrough = m.body.is_some()
                            && !m.is_external
                            && !cls.is_external
                            && !m
                                .access_flags
                                .intersects(AccessFlags::ABSTRACT | STATIC_NATIVE_FLAGS);
                        v.push(valid_passthrough);
                    }
                }
                v
            });
            if methods.get(fi).copied().unwrap_or(false) {
                continue;
            }
        }
        return Err(LowerError::EmptyFunction(FuncId::new(fi as u32)));
    }
    Ok(())
}

pub(crate) fn validate_static_rewrite_preflight(
    module: &Module,
    base_file: &File,
) -> Result<(), LowerError> {
    check_static_module_homogeneity(module)?;
    if base_file.dialect() != Some(erek_abc::Dialect::Static) {
        return Err(LowerError::UnsupportedInstruction {
            func: FuncId::new(0),
            message: "Dialect::StaticArkTS module cannot rewrite a non-static .abc container"
                .to_string(),
        });
    }
    reject_dynamic_module_records_in_static(module)?;
    validate_static_bodyless_functions(module, Some(base_file))
}

pub(crate) fn validate_static_lossless_rewrite_preflight(
    module: &Module,
    base_file: &File,
) -> Result<(), LowerError> {
    check_static_module_homogeneity(module)?;
    if base_file.dialect() != Some(erek_abc::Dialect::Static) {
        return Err(LowerError::IncompatibleBaseFile {
            reason: "Dialect::StaticArkTS module cannot rewrite a non-static .abc container"
                .to_string(),
        });
    }
    reject_dynamic_module_records_in_static(module)?;
    validate_static_bodyless_functions(module, None)
}

/// Lower every non-empty `Dialect::StaticArkTS` function in `module` against an
/// immutable `Dialect::Static` `base_file` in bounded parallel batches (`N20`).
pub(crate) fn lower_static_module_bodies(
    module: &Module,
    base_file: &File,
    options: LowerOptions,
) -> Result<Vec<Option<MethodBody>>, LowerError> {
    check_static_module_homogeneity(module)?;
    if base_file.dialect() != Some(erek_abc::Dialect::Static) {
        return Err(LowerError::UnsupportedInstruction {
            func: FuncId::new(0),
            message: "Dialect::StaticArkTS module requires a Dialect::Static base .abc container"
                .to_string(),
        });
    }

    let base_index = BaseEntityIndex::from_file(module, base_file);
    let class_info = build_readonly_class_types(module, base_file, &base_index);
    let func_to_method = build_readonly_func_map(module, base_file);
    let field_to_field = build_readonly_field_map(module, base_file, &base_index);
    let byname = ByNameTable::from_file(&base_file.classes, &base_file.strings);

    let mut out: Vec<Option<MethodBody>> = (0..module.functions.len()).map(|_| None).collect();
    for batch in build_lower_batches(module) {
        let batch_res: Vec<Result<Option<MethodBody>, LowerError>> = batch
            .clone()
            .into_par_iter()
            .map(|fi| {
                let func_id = FuncId::new(fi as u32);
                let Some(func) = module.func(func_id) else {
                    return Ok(None);
                };
                if func.blocks.is_empty() {
                    return Ok(None);
                }
                let layout = lower_static_function_core(module, func_id, options, false)?;
                let body = build_readonly_static_body(
                    module,
                    base_file,
                    &base_index,
                    &class_info,
                    &func_to_method,
                    &field_to_field,
                    &byname,
                    func_id,
                    layout,
                )?;
                Ok(Some(body))
            })
            .collect();
        for (offset, item) in batch_res.into_iter().enumerate() {
            out[batch.start + offset] = item?;
        }
    }
    Ok(out)
}

/// Container-preserving `Dialect::StaticArkTS` rewrite of an owned `Dialect::Static`
/// `base_file` (`#137`).
///
/// Mutates `base_file.strings` in-place so all static container metadata
/// (`static_quickened_flag`, `static_exported_classes`, `static_export_metadata`,
/// `is_static_region_only_class`, `known_external_classes`) and untouched class,
/// field, method, and parameter annotations are preserved automatically.
pub(crate) fn rewrite_static_file_owned(
    module: &Module,
    base_file: File,
    options: LowerOptions,
) -> Result<File, LowerError> {
    validate_static_rewrite_preflight(module, &base_file)?;

    let mut out = base_file;
    let base_index = BaseEntityIndex::from_file(module, &out);

    // Record base method and field coordinates in `all_methods()` / `all_fields()`
    // order, freeing replaced method bodies upfront (`#84`).
    let mut base_method_locs: Vec<(StringId, usize)> = Vec::new();
    let mut base_method_had_body: Vec<bool> = Vec::new();
    let mut base_method_was_ext: Vec<bool> = Vec::new();
    let mut base_field_locs: Vec<(StringId, usize)> = Vec::new();
    for (&desc_sid, cls) in &mut out.classes {
        let cls_was_ext = cls.is_external;
        for (mi, m) in cls.methods.iter_mut().enumerate() {
            let fi = base_method_locs.len();
            base_method_locs.push((desc_sid, mi));
            base_method_had_body.push(m.body.is_some());
            base_method_was_ext.push(m.is_external || cls_was_ext);
            if module
                .functions
                .get(fi)
                .is_some_and(|f| !f.blocks.is_empty() || f.is_bodyless())
            {
                m.body = None;
            }
        }
        for fi in 0..cls.fields.len() {
            base_field_locs.push((desc_sid, fi));
        }
    }

    // Intern all `module.classes` descriptors and identify primitive pseudo-classes
    // (`lda.type i32` stubs created by `static_lift`).
    let mut class_desc_sids: Vec<StringId> = Vec::with_capacity(module.classes.len());
    let mut class_prim_types: Vec<Option<Type>> = Vec::with_capacity(module.classes.len());
    for cls_data in &module.classes {
        let prim = primitive_pseudo_class_type(module, cls_data);
        class_prim_types.push(prim);
        let desc_sid = intern_sym(&module.sym, &mut out.strings, cls_data.descriptor).ok_or(
            LowerError::UntraceableEntity {
                func: FuncId::new(0),
                kind: EntityKind::StringId,
                raw: cls_data.descriptor.0,
            },
        )?;
        class_desc_sids.push(desc_sid);
    }

    let cls_func_flags = summarize_static_class_funcs(module);

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum StaticFieldSlotKind {
        Base,
        SynthFirst,
        DuplicateSynth,
    }
    type FieldSlotMap = HashMap<(StringId, Type, bool), usize>;
    let mut is_synth_class: Vec<bool> = Vec::with_capacity(module.classes.len());
    let mut field_slots: Vec<Vec<(StringId, usize)>> = Vec::with_capacity(module.classes.len());
    let mut field_slot_kinds: Vec<Vec<StaticFieldSlotKind>> =
        Vec::with_capacity(module.classes.len());
    let mut deferred_lit_field_slots: Vec<(StringId, usize, ConstId)> = Vec::new();
    let mut class_field_indices: HashMap<StringId, (FieldSlotMap, usize)> = HashMap::new();

    for (ci, cls_data) in module.classes.iter().enumerate() {
        let desc_sid = class_desc_sids[ci];
        if class_prim_types[ci].is_some() {
            is_synth_class.push(false);
            field_slots.push(Vec::new());
            field_slot_kinds.push(Vec::new());
            continue;
        }

        let exists_in_base = out.classes.contains_key(&desc_sid);
        let is_ext = is_external_static_class(ClassId::new(ci as u32), cls_data, module);
        let should_materialize_new = !exists_in_base
            && (!is_ext
                || !cls_data.fields.is_empty()
                || !cls_data.methods.is_empty()
                || !cls_data.annotations.is_empty()
                || cls_func_flags[ci].owns_any);
        is_synth_class.push(should_materialize_new);

        if should_materialize_new {
            let name_sid =
                intern_sym(&module.sym, &mut out.strings, cls_data.name).unwrap_or(desc_sid);
            let flags = static_class_access_flags(cls_data.modifiers);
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
                    source_lang: static_class_source_lang(cls_data.source_lang),
                    source_file,
                    is_external: is_ext,
                    super_class,
                    interfaces,
                    methods: Vec::new(),
                    fields: Vec::new(),
                    annotations: Annotations::default(),
                },
            );
        } else if exists_in_base {
            let has_defined_members = cls_data
                .fields
                .iter()
                .any(|f| !f.modifiers.contains(Modifiers::EXTERNAL))
                || cls_func_flags[ci].has_defined;
            if let Some(cls) = out.classes.get_mut(&desc_sid) {
                let base_was_ext = cls.is_external;
                let next_is_ext = if !base_was_ext {
                    cls_data.modifiers.contains(Modifiers::EXTERNAL) && !has_defined_members
                } else if has_defined_members {
                    false
                } else {
                    cls_data.modifiers.contains(Modifiers::EXTERNAL) || is_ext
                };
                cls.is_external = next_is_ext;
                if next_is_ext {
                    if !base_was_ext {
                        for ef in &mut cls.fields {
                            ef.is_external = true;
                            ef.initial_value = None;
                        }
                    }
                } else if base_was_ext {
                    let mut fl = static_class_access_flags(cls_data.modifiers);
                    if fl.is_empty() && cls_data.role.is_global() {
                        fl |= AccessFlags::PUBLIC;
                    }
                    cls.access_flags = fl;
                } else if cls_data.modifiers.contains(Modifiers::ABSTRACT) {
                    cls.access_flags.insert(AccessFlags::ABSTRACT);
                } else {
                    cls.access_flags.remove(AccessFlags::ABSTRACT);
                }
            }
        }

        let mut cls_field_slots = Vec::with_capacity(cls_data.fields.len());
        let mut cls_slot_kinds = Vec::with_capacity(cls_data.fields.len());
        if !cls_data.fields.is_empty() && out.classes.contains_key(&desc_sid) {
            let base_cls_fields_len = if should_materialize_new {
                0
            } else {
                out.classes.get(&desc_sid).map_or(0, |c| c.fields.len())
            };
            let cls_is_ext = out.classes.get(&desc_sid).is_some_and(|c| c.is_external);
            let (field_map, base_field_count) =
                class_field_indices.entry(desc_sid).or_insert_with(|| {
                    let existing_fields = out
                        .classes
                        .get(&desc_sid)
                        .map_or(&[][..], |c| c.fields.as_slice());
                    let mut map =
                        HashMap::with_capacity(existing_fields.len() + cls_data.fields.len());
                    for (idx, ef) in existing_fields.iter().enumerate() {
                        let ef_is_static = ef.access_flags.contains(AccessFlags::STATIC);
                        map.entry((ef.name, ef.field_type, ef_is_static))
                            .or_insert(idx);
                    }
                    (map, base_cls_fields_len)
                });
            let base_field_count = *base_field_count;

            for fdata in &cls_data.fields {
                let f_sid = intern_sym(&module.sym, &mut out.strings, fdata.name).ok_or(
                    LowerError::UntraceableEntity {
                        func: FuncId::new(0),
                        kind: EntityKind::StringId,
                        raw: fdata.name.0,
                    },
                )?;
                let f_ty = static_ty_to_file(&fdata.ty, &class_desc_sids, &class_prim_types);
                let f_is_static = fdata.modifiers.contains(Modifiers::STATIC);
                let f_key = (f_sid, f_ty, f_is_static);
                let lit_iv = validate_field_lit_init(module, fdata)?;

                if let Some(&pos) = field_map.get(&f_key) {
                    if pos < base_field_count
                        && let Some(cls) = out.classes.get_mut(&desc_sid)
                        && let Some(existing_field) = cls.fields.get_mut(pos)
                    {
                        if let Some(iv_cid) = lit_iv {
                            let already_matches = match existing_field.initial_value {
                                Some(FieldValue::LiteralArrayRef {
                                    index: existing_idx,
                                    ..
                                }) => base_index.literal_array_matches_const(existing_idx, iv_cid),
                                _ => false,
                            };
                            if !already_matches {
                                deferred_lit_field_slots.push((desc_sid, pos, iv_cid));
                            }
                        } else if fdata.initial_value.is_none()
                            && is_array_ref_field_type(existing_field.field_type, &out.strings)
                            && matches!(
                                existing_field.initial_value,
                                Some(FieldValue::LiteralArrayRef { .. })
                            )
                        {
                            existing_field.initial_value = None;
                        }
                    }
                    cls_field_slots.push((desc_sid, pos));
                    cls_slot_kinds.push(if pos < base_field_count {
                        StaticFieldSlotKind::Base
                    } else {
                        StaticFieldSlotKind::DuplicateSynth
                    });
                } else {
                    let shell = build_static_field_shell(
                        module,
                        fdata,
                        f_sid,
                        cls_is_ext,
                        &class_desc_sids,
                        &class_prim_types,
                        &mut out.strings,
                    );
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
                    cls_slot_kinds.push(StaticFieldSlotKind::SynthFirst);
                }
            }
        }
        field_slots.push(cls_field_slots);
        field_slot_kinds.push(cls_slot_kinds);
    }

    // Place every `FuncId` into `out.classes`, preserving `0..base_method_locs.len()`
    // and appending any forensic/synthesized methods onto their owning class.
    let mut func_slots: Vec<(StringId, usize)> = Vec::with_capacity(module.functions.len());
    for (fi, func_data) in module.functions.iter().enumerate() {
        if let Some(&(desc_sid, mi)) = base_method_locs.get(fi) {
            let cls_is_ext = out.classes.get(&desc_sid).is_some_and(|c| c.is_external);
            let want_ext = cls_is_ext
                || func_data.is_external
                || func_data.modifiers.contains(Modifiers::EXTERNAL);
            if func_data.blocks.is_empty() && func_data.is_bodyless() {
                let rebuilt_flags = if base_method_had_body[fi] {
                    Some(static_method_access_flags(func_data))
                } else {
                    None
                };
                if let Some(cls) = out.classes.get_mut(&desc_sid)
                    && let Some(m) = cls.methods.get_mut(mi)
                {
                    m.is_external = want_ext;
                    m.body = None;
                    if let Some(fl) = rebuilt_flags {
                        m.access_flags = fl;
                    } else {
                        if func_data.modifiers.contains(Modifiers::ABSTRACT) {
                            m.access_flags.insert(AccessFlags::ABSTRACT);
                        } else {
                            m.access_flags.remove(AccessFlags::ABSTRACT);
                        }
                        if func_data.modifiers.contains(Modifiers::NATIVE) {
                            if !m.access_flags.intersects(STATIC_NATIVE_FLAGS) {
                                m.access_flags.insert(AccessFlags::NATIVE);
                            }
                        } else {
                            m.access_flags.remove(STATIC_NATIVE_FLAGS);
                        }
                    }
                }
            } else if !func_data.blocks.is_empty() {
                let rebuilt_flags = if base_method_was_ext[fi] {
                    Some(static_method_access_flags(func_data))
                } else {
                    None
                };
                if let Some(cls) = out.classes.get_mut(&desc_sid)
                    && let Some(m) = cls.methods.get_mut(mi)
                    && (!base_method_had_body[fi]
                        || m.is_external
                        || m.access_flags
                            .intersects(AccessFlags::ABSTRACT | STATIC_NATIVE_FLAGS))
                {
                    m.is_external = false;
                    if let Some(fl) = rebuilt_flags {
                        m.access_flags = fl;
                    } else {
                        m.access_flags
                            .remove(AccessFlags::ABSTRACT | STATIC_NATIVE_FLAGS);
                    }
                }
            } else if cls_is_ext
                && let Some(cls) = out.classes.get_mut(&desc_sid)
                && let Some(m) = cls.methods.get_mut(mi)
            {
                m.is_external = true;
                m.body = None;
            }
            func_slots.push((desc_sid, mi));
        } else {
            let desc_sid = class_desc_sids
                .get(func_data.class_id.index())
                .copied()
                .filter(|sid| out.classes.contains_key(sid))
                .unwrap_or_else(|| ensure_etsglobal_class(&mut out));
            let (owner_lang, cls_is_ext) = out
                .classes
                .get(&desc_sid)
                .map_or((FileSourceLang::ArkTs, false), |c| {
                    (c.source_lang, c.is_external)
                });
            let synth_method = build_static_method_shell(
                module,
                func_data,
                cls_is_ext,
                owner_lang,
                &class_desc_sids,
                &class_prim_types,
                &mut out.strings,
            )?;
            let cls = out
                .classes
                .get_mut(&desc_sid)
                .ok_or(LowerError::UntraceableEntity {
                    func: FuncId::new(fi as u32),
                    kind: EntityKind::MethodId,
                    raw: func_data.class_id.0,
                })?;
            let mi = cls.methods.len();
            cls.methods.push(synth_method);
            func_slots.push((desc_sid, mi));
        }
    }

    // Pre-scan `EtsLoadByName` / `EtsStoreByName` / `EtsCallByName` ops and
    // synthesize external `L%%erek_byname;` stubs ONLY when no matching member
    // already exists in `out.classes`, BEFORE freezing `MethodIdx` / `FieldIdx`.
    ensure_byname_stubs_in_file(module, &mut out)?;

    let func_to_method_idx = compute_func_method_indices(&out.classes, &func_slots);
    let field_to_field_idx = compute_field_indices(&out.classes, &field_slots);
    remap_existing_method_indices(&mut out, base_method_locs.len(), &func_to_method_idx);
    remap_existing_field_indices(&mut out, &base_field_locs);
    let byname_table = ByNameTable::from_file(&out.classes, &out.strings);

    // Lower all defined functions in bounded Rayon batches.
    let mut prepared_debug: Vec<Option<PreparedStaticDebugTables>> =
        std::iter::repeat_with(|| None)
            .take(module.functions.len())
            .collect();
    let mut had_lowered_body: Vec<bool> = vec![false; module.functions.len()];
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
            true,
        );
        for batch in build_lower_batches(module) {
            let lowered_batch = lower_static_batch_parallel(module, batch.clone(), options);
            for (offset, item_res) in lowered_batch.into_iter().enumerate() {
                let fi = batch.start + offset;
                if let Some((layout, dbg_tables)) = item_res? {
                    let func_id = FuncId::new(fi as u32);
                    let body = materialize_static_method_body(
                        module,
                        &mut materializer,
                        &class_desc_sids,
                        &class_prim_types,
                        &func_to_method_idx,
                        &field_to_field_idx,
                        &byname_table,
                        func_id,
                        layout,
                    )?;
                    had_lowered_body[fi] = true;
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

    // Attach or clear annotations on synthesized or mutated classes, fields, and
    // functions, and rebuild `MethodDebugInfo` in deterministic `0..N` order
    // using a single shared `Materializer`.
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
            true,
        );

        for (ci, cls_data) in module.classes.iter().enumerate() {
            if class_prim_types[ci].is_some() {
                continue;
            }
            let desc_sid = class_desc_sids[ci];
            let should_rebuild_cls_anns = if is_synth_class[ci] {
                !cls_data.annotations.is_empty()
            } else {
                classes.get(&desc_sid).is_some_and(|cls| {
                    !file_annotations_match_ir(
                        module,
                        mat.strings(),
                        mat.literal_arrays(),
                        &class_desc_sids,
                        &func_to_method_idx,
                        &field_to_field_idx,
                        &cls.annotations,
                        &cls_data.annotations,
                    )
                })
            };
            if should_rebuild_cls_anns {
                let cls_anns = build_annotations(
                    module,
                    &cls_data.annotations,
                    &class_desc_sids,
                    &func_to_method_idx,
                    &field_to_field_idx,
                    &mut mat,
                )?;
                if let Some(cls) = classes.get_mut(&desc_sid) {
                    cls.annotations = cls_anns;
                }
            }
            for (fi, fdata) in cls_data.fields.iter().enumerate() {
                let Some(&(f_desc, f_pos)) = field_slots.get(ci).and_then(|v| v.get(fi)) else {
                    continue;
                };
                let slot_kind = field_slot_kinds
                    .get(ci)
                    .and_then(|v| v.get(fi))
                    .copied()
                    .unwrap_or(StaticFieldSlotKind::SynthFirst);
                let should_rebuild_f_anns = match slot_kind {
                    StaticFieldSlotKind::SynthFirst | StaticFieldSlotKind::DuplicateSynth => {
                        !fdata.annotations.is_empty()
                    }
                    StaticFieldSlotKind::Base => classes
                        .get(&f_desc)
                        .and_then(|c| c.fields.get(f_pos))
                        .is_some_and(|field| {
                            !file_annotations_match_ir(
                                module,
                                mat.strings(),
                                mat.literal_arrays(),
                                &class_desc_sids,
                                &func_to_method_idx,
                                &field_to_field_idx,
                                &field.annotations,
                                &fdata.annotations,
                            )
                        }),
                };
                if should_rebuild_f_anns {
                    let f_anns = build_annotations(
                        module,
                        &fdata.annotations,
                        &class_desc_sids,
                        &func_to_method_idx,
                        &field_to_field_idx,
                        &mut mat,
                    )?;
                    if let Some(cls) = classes.get_mut(&f_desc)
                        && let Some(field) = cls.fields.get_mut(f_pos)
                    {
                        field.annotations = f_anns;
                    }
                }
            }
        }

        for (fi, func_data) in module.functions.iter().enumerate() {
            let (desc_sid, mi) = func_slots[fi];
            let is_synth_fn = fi >= base_method_locs.len();
            let should_rebuild_m_anns = if is_synth_fn {
                !func_data.annotations.is_empty()
            } else {
                classes
                    .get(&desc_sid)
                    .and_then(|c| c.methods.get(mi))
                    .is_some_and(|m| {
                        !file_annotations_match_ir(
                            module,
                            mat.strings(),
                            mat.literal_arrays(),
                            &class_desc_sids,
                            &func_to_method_idx,
                            &field_to_field_idx,
                            &m.annotations,
                            &func_data.annotations,
                        )
                    })
            };
            let synth_m_anns = if should_rebuild_m_anns {
                Some(build_annotations(
                    module,
                    &func_data.annotations,
                    &class_desc_sids,
                    &func_to_method_idx,
                    &field_to_field_idx,
                    &mut mat,
                )?)
            } else {
                None
            };
            let became_bodyless = base_method_had_body.get(fi).copied().unwrap_or(false)
                && func_data.blocks.is_empty()
                && func_data.is_bodyless();
            let debug_rebuilt = if had_lowered_body[fi] || is_synth_fn || became_bodyless {
                Some(finalize_static_method_debug(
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
                if let Some(m_anns) = synth_m_anns {
                    m.annotations = m_anns;
                }
                if let Some(dbg) = debug_rebuilt {
                    m.debug = dbg;
                }
            }
        }
    }

    Ok(out)
}

/// Standalone whole-module lowering of a `Dialect::StaticArkTS` [`Module`] into
/// an encodable [`FileType::Static`] [`File`] at `version` (`0.0.0.6`–`0.1.0.7`).
pub(crate) fn lower_static_module_with_options(
    module: &Module,
    version: Version,
    options: LowerOptions,
) -> Result<File, LowerError> {
    check_static_module_homogeneity(module)?;
    let vb = *version.as_bytes();
    if !erek_abc::Dialect::is_static_version(version)
        || !([0, 0, 0, 6]..=[0, 1, 0, 7]).contains(&vb)
    {
        return Err(LowerError::UnsupportedInstruction {
            func: FuncId::new(0),
            message: format!(
                "Dialect::StaticArkTS standalone lowering requires static .abc version 0.0.0.6..=0.1.0.7, got {version}"
            ),
        });
    }
    reject_dynamic_module_records_in_static(module)?;
    validate_static_bodyless_functions(module, None)?;

    let mut file = File {
        version,
        checksum: 0,
        size: 0,
        file_type: FileType::Static,
        strings: StringPool::new(),
        classes: BTreeMap::new(),
        literal_arrays: Vec::new(),
        literal_array_header_offsets: Vec::new(),
    };

    // 1. Intern all class descriptors and detect primitive pseudo-classes.
    let mut class_desc_sids: Vec<StringId> = Vec::with_capacity(module.classes.len());
    let mut class_prim_types: Vec<Option<Type>> = Vec::with_capacity(module.classes.len());
    for cls_data in &module.classes {
        let prim = primitive_pseudo_class_type(module, cls_data);
        class_prim_types.push(prim);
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
        class_desc_sids.push(ensure_etsglobal_class(&mut file));
        class_prim_types.push(None);
    }

    let cls_func_flags = summarize_static_class_funcs(module);

    // 2. Materialize classes and fields.
    let mut field_slots: Vec<Vec<(StringId, usize)>> = Vec::with_capacity(module.classes.len());
    let mut deferred_lit_field_slots: Vec<(StringId, usize, ConstId)> = Vec::new();

    for (ci, cls_data) in module.classes.iter().enumerate() {
        if class_prim_types[ci].is_some() {
            field_slots.push(Vec::new());
            continue;
        }
        let cid = ClassId::new(ci as u32);
        let desc_sid = class_desc_sids[ci];
        let is_ext = is_external_static_class(cid, cls_data, module);
        let is_region_only_stub = is_ext
            && cls_data.fields.is_empty()
            && cls_data.methods.is_empty()
            && cls_data.annotations.is_empty()
            && !cls_func_flags[ci].owns_any
            && file.strings.to_mutf8_bytes(desc_sid).is_some_and(|raw| {
                raw.starts_with(b"[") || raw.starts_with(b"{") || raw.starts_with(b"L{")
            });
        if is_region_only_stub {
            field_slots.push(Vec::new());
            continue;
        }

        let name_sid =
            intern_sym(&module.sym, &mut file.strings, cls_data.name).unwrap_or(desc_sid);
        let mut flags = static_class_access_flags(cls_data.modifiers);
        if !is_ext && flags.is_empty() && cls_data.role.is_global() {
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
            .and_then(|sf| intern_sym(&module.sym, &mut file.strings, sf));

        let base_field_idx = file.classes.get(&desc_sid).map_or(0, |c| c.fields.len());
        let mut fields = Vec::with_capacity(cls_data.fields.len());
        let mut cls_field_slots = Vec::with_capacity(cls_data.fields.len());
        for (fi, fdata) in cls_data.fields.iter().enumerate() {
            let f_sid = intern_sym(&module.sym, &mut file.strings, fdata.name).ok_or(
                LowerError::UntraceableEntity {
                    func: FuncId::new(0),
                    kind: EntityKind::StringId,
                    raw: fdata.name.0,
                },
            )?;
            let lit_iv = validate_field_lit_init(module, fdata)?;
            let shell = build_static_field_shell(
                module,
                fdata,
                f_sid,
                is_ext,
                &class_desc_sids,
                &class_prim_types,
                &mut file.strings,
            );
            if let Some(iv_cid) = lit_iv {
                deferred_lit_field_slots.push((desc_sid, base_field_idx + fi, iv_cid));
            }
            fields.push(shell);
            cls_field_slots.push((desc_sid, base_field_idx + fi));
        }
        field_slots.push(cls_field_slots);

        if let Some(existing) = file.classes.get_mut(&desc_sid) {
            existing.fields.extend(fields);
        } else {
            file.classes.insert(
                desc_sid,
                Class {
                    descriptor: desc_sid,
                    name: name_sid,
                    access_flags: flags,
                    source_lang: static_class_source_lang(cls_data.source_lang),
                    source_file,
                    is_external: is_ext,
                    super_class,
                    interfaces,
                    methods: Vec::new(),
                    fields,
                    annotations: Annotations::default(),
                },
            );
        }
    }

    // 3. Place method shells into `file.classes`.
    let mut func_slots: Vec<(StringId, usize)> = Vec::with_capacity(module.functions.len());
    for (fi, func_data) in module.functions.iter().enumerate() {
        let desc_sid = class_desc_sids
            .get(func_data.class_id.index())
            .copied()
            .ok_or(LowerError::UntraceableEntity {
                func: FuncId::new(fi as u32),
                kind: EntityKind::MethodId,
                raw: func_data.class_id.0,
            })?;
        let (owner_lang, cls_is_ext) = file
            .classes
            .get(&desc_sid)
            .map_or((FileSourceLang::ArkTs, false), |c| {
                (c.source_lang, c.is_external)
            });
        let method = build_static_method_shell(
            module,
            func_data,
            cls_is_ext,
            owner_lang,
            &class_desc_sids,
            &class_prim_types,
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

    // 4. Pre-scan `Ets*ByName` ops so any unmatched union/structural member
    //    materializes on `L%%erek_byname;` before computing dense table indices.
    ensure_byname_stubs_in_file(module, &mut file)?;

    let func_to_method_idx = compute_func_method_indices(&file.classes, &func_slots);
    let field_to_field_idx = compute_field_indices(&file.classes, &field_slots);
    let byname_table = ByNameTable::from_file(&file.classes, &file.strings);

    // 5. Lower functions in bounded parallel batches and attach `MethodCode::Static`
    //    bodies + reconstructed debug tables.
    let mut resolved_lit_fields: Vec<(StringId, usize, LiteralArrayIdx)> =
        Vec::with_capacity(deferred_lit_field_slots.len());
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
            true,
        );
        for batch in build_lower_batches(module) {
            let lowered_batch = lower_static_batch_parallel(module, batch.clone(), options);
            for (offset, item_res) in lowered_batch.into_iter().enumerate() {
                let fi = batch.start + offset;
                if let Some((layout, dbg_tables)) = item_res? {
                    let func_id = FuncId::new(fi as u32);
                    let body = materialize_static_method_body(
                        module,
                        &mut materializer,
                        &class_desc_sids,
                        &class_prim_types,
                        &func_to_method_idx,
                        &field_to_field_idx,
                        &byname_table,
                        func_id,
                        layout,
                    )?;
                    let (desc_sid, mi) = func_slots[fi];
                    if let Some(cls) = classes.get_mut(&desc_sid)
                        && let Some(m) = cls.methods.get_mut(mi)
                    {
                        if let (Some(dbg), Some(tables)) = (&mut m.debug, dbg_tables) {
                            dbg.line_table = tables.line_table;
                            dbg.column_table = tables.column_table;
                        }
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
        if let Some(cls) = file.classes.get_mut(&desc_sid)
            && let Some(field) = cls.fields.get_mut(f_idx)
        {
            field.initial_value = Some(FieldValue::literal_array_ref(lit_idx));
        }
    }

    // 6. Populate class, field, and method annotations using a single shared `Materializer`.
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
            true,
        );
        for (ci, cls_data) in module.classes.iter().enumerate() {
            if class_prim_types[ci].is_some() {
                continue;
            }
            let desc_sid = class_desc_sids[ci];
            if !cls_data.annotations.is_empty() {
                let cls_anns = build_annotations(
                    module,
                    &cls_data.annotations,
                    &class_desc_sids,
                    &func_to_method_idx,
                    &field_to_field_idx,
                    &mut mat,
                )?;
                if let Some(cls) = classes.get_mut(&desc_sid) {
                    cls.annotations = cls_anns;
                }
            }
            for (fi, fdata) in cls_data.fields.iter().enumerate() {
                if !fdata.annotations.is_empty()
                    && let Some(&(f_desc, f_pos)) = field_slots.get(ci).and_then(|v| v.get(fi))
                {
                    let f_anns = build_annotations(
                        module,
                        &fdata.annotations,
                        &class_desc_sids,
                        &func_to_method_idx,
                        &field_to_field_idx,
                        &mut mat,
                    )?;
                    if let Some(cls) = classes.get_mut(&f_desc)
                        && let Some(field) = cls.fields.get_mut(f_pos)
                    {
                        field.annotations = f_anns;
                    }
                }
            }
        }

        for (fi, func_data) in module.functions.iter().enumerate() {
            if !func_data.annotations.is_empty() {
                let m_anns = build_annotations(
                    module,
                    &func_data.annotations,
                    &class_desc_sids,
                    &func_to_method_idx,
                    &field_to_field_idx,
                    &mut mat,
                )?;
                let (desc_sid, mi) = func_slots[fi];
                if let Some(cls) = classes.get_mut(&desc_sid)
                    && let Some(m) = cls.methods.get_mut(mi)
                {
                    m.annotations = m_anns;
                }
            }
        }
    }

    Ok(file)
}

#[derive(Clone, Copy)]
enum StaticDeferredFieldLit {
    Original {
        orig_idx: LiteralArrayIdx,
        source_offset: Option<u32>,
    },
    Canonical(ConstId),
}

#[derive(Clone, Copy, Default)]
struct StaticClassFuncFlags {
    owns_any: bool,
    has_defined: bool,
}

fn summarize_static_class_funcs(module: &Module) -> Vec<StaticClassFuncFlags> {
    let mut flags = vec![StaticClassFuncFlags::default(); module.classes.len()];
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

fn resolve_lossless_static_class_source_lang(
    ir_lang: IrSourceLang,
    tpl: Option<&crate::fidelity::FidelityClassTemplate>,
) -> FileSourceLang {
    match tpl {
        Some(tpl) => {
            if ir_lang == tpl.lifted_source_lang {
                tpl.source_lang
            } else {
                source_lang_to_file(ir_lang)
            }
        }
        None => static_class_source_lang(ir_lang),
    }
}

fn resolve_lossless_static_class_is_external(
    cid: ClassId,
    cls_data: &ClassData,
    module: &Module,
    tpl: Option<&crate::fidelity::FidelityClassTemplate>,
    has_defined_func: bool,
) -> bool {
    let Some(tpl) = tpl else {
        return is_external_static_class(cid, cls_data, module);
    };
    let has_defined_members = cls_data
        .fields
        .iter()
        .any(|f| !f.modifiers.contains(Modifiers::EXTERNAL))
        || has_defined_func;
    if !tpl.is_external {
        cls_data.modifiers.contains(Modifiers::EXTERNAL)
            && !tpl.lifted_modifiers.contains(Modifiers::EXTERNAL)
            && !has_defined_members
    } else if !cls_data.modifiers.contains(Modifiers::EXTERNAL)
        && tpl.lifted_modifiers.contains(Modifiers::EXTERNAL)
    {
        false
    } else {
        !has_defined_members
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "method shell builder takes pre-indexed class descriptor and primitive-type tables"
)]
fn build_lossless_static_method_shell(
    module: &Module,
    fidelity: &AbcFidelity,
    func_data: &erek_ir::FunctionData,
    mtpl: Option<&FidelityMethodTemplate>,
    cls_is_external: bool,
    owner_lang: FileSourceLang,
    class_desc_sids: &[StringId],
    class_prim_types: &[Option<Type>],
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
                static_method_access_flags(func_data)
            };
        let function_kind = if func_data.kind == tpl.lifted_kind {
            tpl.function_kind
        } else {
            FileFunctionKind::None
        };
        let is_external = if func_data.is_external == tpl.lifted_is_external
            && func_data.modifiers == tpl.lifted_modifiers
            && (!cls_is_external || tpl.is_external)
        {
            tpl.lifted_is_external
        } else {
            cls_is_external
                || func_data.is_external
                || func_data.modifiers.contains(Modifiers::EXTERNAL)
        };
        let is_static = access_flags.contains(AccessFlags::STATIC);
        let (return_type, arg_types) = if func_data.sig == tpl.lifted_sig
            && is_static == tpl.access_flags.contains(AccessFlags::STATIC)
            && (func_data.is_external
                || func_data.params.len() == tpl.param_annotations.lifted_param_len)
        {
            let return_type = tpl.return_type.as_ref().map(|rt| {
                rt.to_file_type(&fidelity.wire_strings, strings, class_desc_sids)
                    .unwrap_or(Type::Void)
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
            build_static_method_proto(
                module,
                func_data,
                is_static,
                class_desc_sids,
                class_prim_types,
            )
        };
        let debug = finalize_static_method_debug(module, func_data, None, strings);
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
    build_static_method_shell(
        module,
        func_data,
        cls_is_external,
        effective_lang,
        class_desc_sids,
        class_prim_types,
        strings,
    )
}

/// Standalone lossless lowering of a `Dialect::StaticArkTS` [`LiftedAbc`] into
/// a [`FileType::Static`] [`File`] (`#148`).
pub(crate) fn lower_static_lossless(
    lifted: &LiftedAbc,
    version: Version,
    options: LowerOptions,
) -> Result<File, LowerError> {
    let module = &lifted.module;
    let fidelity = &lifted.fidelity;
    check_static_module_homogeneity(module)?;
    let vb = *version.as_bytes();
    if !erek_abc::Dialect::is_static_version(version)
        || !([0, 0, 0, 6]..=[0, 1, 0, 7]).contains(&vb)
    {
        return Err(LowerError::IncompatibleLosslessVersion {
            expected: fidelity.version,
            requested: version,
        });
    }
    reject_dynamic_module_records_in_static(module)?;
    validate_static_bodyless_functions(module, None)?;

    let mut validator = LiteralTemplateValidator::new(module, fidelity);
    let valid_occs = validator.build_valid_occurrences();

    let mut file = File {
        version,
        checksum: 0,
        size: 0,
        file_type: FileType::Static,
        strings: StringPool::new(),
        classes: BTreeMap::new(),
        literal_arrays: Vec::new(),
        literal_array_header_offsets: Vec::new(),
    };

    let mut class_desc_sids: Vec<StringId> = Vec::with_capacity(module.classes.len());
    let mut class_prim_types: Vec<Option<Type>> = Vec::with_capacity(module.classes.len());
    for (ci, cls_data) in module.classes.iter().enumerate() {
        let prim = if ci < fidelity.classes.len() {
            None
        } else {
            primitive_pseudo_class_type(module, cls_data)
        };
        class_prim_types.push(prim);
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
        class_desc_sids.push(ensure_etsglobal_class(&mut file));
        class_prim_types.push(None);
    }

    let cls_func_flags = summarize_static_class_funcs(module);

    let mut materialized_class: Vec<bool> = vec![false; module.classes.len()];
    let mut matched_class_tpl: Vec<Option<usize>> = vec![None; module.classes.len()];
    let mut field_slots: Vec<Vec<(StringId, usize)>> = Vec::with_capacity(module.classes.len());
    let mut matched_field_tpls: Vec<Vec<Option<usize>>> = Vec::with_capacity(module.classes.len());
    let mut deferred_lit_fields: Vec<(StringId, usize, StaticDeferredFieldLit)> = Vec::new();

    for (ci, cls_data) in module.classes.iter().enumerate() {
        if class_prim_types[ci].is_some() {
            field_slots.push(Vec::new());
            matched_field_tpls.push(Vec::new());
            continue;
        }
        let cid = ClassId::new(ci as u32);
        let desc_sid = class_desc_sids[ci];
        let cls_tpl_opt = fidelity.classes.get(ci);
        if cls_tpl_opt.is_some() {
            matched_class_tpl[ci] = Some(ci);
        } else {
            let is_ext = is_external_static_class(cid, cls_data, module);
            let is_region_only_stub = is_ext
                && cls_data.fields.is_empty()
                && cls_data.methods.is_empty()
                && cls_data.annotations.is_empty()
                && !cls_func_flags[ci].owns_any
                && (ci < fidelity.lifted_classes_len
                    || file.strings.to_mutf8_bytes(desc_sid).is_some_and(|raw| {
                        raw.starts_with(b"[") || raw.starts_with(b"{") || raw.starts_with(b"L{")
                    }));
            if is_region_only_stub {
                field_slots.push(Vec::new());
                matched_field_tpls.push(Vec::new());
                continue;
            }
        }

        materialized_class[ci] = true;
        let is_ext = resolve_lossless_static_class_is_external(
            cid,
            cls_data,
            module,
            cls_tpl_opt,
            cls_func_flags[ci].has_defined,
        );
        let name_sid = match cls_tpl_opt {
            Some(tpl)
                if tpl.lifted_name == tpl.lifted_descriptor
                    && cls_data.name == tpl.lifted_name
                    && (cls_data.descriptor != tpl.lifted_descriptor
                        || !fidelity.sym_unchanged(&module.sym, cls_data.descriptor)) =>
            {
                desc_sid
            }
            Some(tpl)
                if cls_data.name == tpl.lifted_name
                    && fidelity.sym_unchanged(&module.sym, cls_data.name) =>
            {
                tpl.name
                    .intern_into(&fidelity.wire_strings, &mut file.strings)
                    .unwrap_or(desc_sid)
            }
            _ => intern_sym(&module.sym, &mut file.strings, cls_data.name).unwrap_or(desc_sid),
        };
        let flags = match cls_tpl_opt {
            Some(tpl) if cls_data.modifiers == tpl.lifted_modifiers => tpl.access_flags,
            _ => {
                let mut f = static_class_access_flags(cls_data.modifiers);
                if !is_ext && f.is_empty() && cls_data.role.is_global() {
                    f |= AccessFlags::PUBLIC;
                }
                f
            }
        };
        let file_lang =
            resolve_lossless_static_class_source_lang(cls_data.source_lang, cls_tpl_opt);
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

        let base_field_idx = file.classes.get(&desc_sid).map_or(0, |c| c.fields.len());
        let mut fields = Vec::with_capacity(cls_data.fields.len());
        let mut cls_field_slots = Vec::with_capacity(cls_data.fields.len());
        let mut cls_matched_tpls = Vec::with_capacity(cls_data.fields.len());
        let tpl_fields = cls_tpl_opt.map_or(&[][..], |t| t.fields.as_slice());
        let mut used_tpl = vec![false; tpl_fields.len()];

        for (fi, fdata) in cls_data.fields.iter().enumerate() {
            let f_sid = intern_sym(&module.sym, &mut file.strings, fdata.name).ok_or(
                LowerError::UntraceableEntity {
                    func: FuncId::new(0),
                    kind: EntityKind::StringId,
                    raw: fdata.name.0,
                },
            )?;
            let pos_in_cls = base_field_idx + fields.len();
            let matched =
                match_field_template(fi, fdata, fidelity, &module.sym, tpl_fields, &mut used_tpl);
            cls_matched_tpls.push(matched.map(|(idx, _)| idx));
            let lit_iv = validate_field_lit_init(module, fdata)?;

            let iv_unchanged = matched.is_some_and(|(_, ftpl)| {
                fdata.initial_value == ftpl.lifted_initial_value
                    && fdata
                        .initial_value
                        .is_none_or(|cid| fidelity.const_syms_unchanged(module, cid))
            });
            let can_replay_lit_ref = matched.is_some_and(|(_, ftpl)| {
                matches!(
                    ftpl.wire_value,
                    Some(FidelityFieldValue::LiteralArrayRef { .. })
                ) && (fdata.initial_value.is_some() || iv_unchanged)
            });

            let shell = if let Some((_, ftpl)) = matched {
                let field_type = if fdata.ty == ftpl.lifted_ty {
                    ftpl.field_type
                        .to_file_type(&fidelity.wire_strings, &mut file.strings, &class_desc_sids)
                        .unwrap_or_else(|| {
                            static_ty_to_file(&fdata.ty, &class_desc_sids, &class_prim_types)
                        })
                } else {
                    static_ty_to_file(&fdata.ty, &class_desc_sids, &class_prim_types)
                };
                let access_flags = if fdata.modifiers == ftpl.lifted_modifiers {
                    ftpl.access_flags
                } else {
                    static_field_access_flags(fdata.modifiers)
                };
                let lifted_ext_mod = ftpl.lifted_modifiers.contains(Modifiers::EXTERNAL);
                let cur_ext_mod = fdata.modifiers.contains(Modifiers::EXTERNAL);
                let f_is_ext = if cur_ext_mod == lifted_ext_mod && (!is_ext || ftpl.is_external) {
                    ftpl.is_external
                } else {
                    is_ext || cur_ext_mod
                };
                let initial_value = if f_is_ext {
                    None
                } else if fdata.ty == ftpl.lifted_ty && (iv_unchanged || can_replay_lit_ref) {
                    match &ftpl.wire_value {
                        Some(FidelityFieldValue::LiteralArrayRef {
                            orig_idx,
                            source_offset,
                        }) => {
                            let ok = match fdata.initial_value {
                                Some(iv_cid) => validator.validate_pair(*orig_idx, iv_cid),
                                None => validator.validate_wire_only_slot(*orig_idx),
                            };
                            if ok {
                                deferred_lit_fields.push((
                                    desc_sid,
                                    pos_in_cls,
                                    StaticDeferredFieldLit::Original {
                                        orig_idx: *orig_idx,
                                        source_offset: *source_offset,
                                    },
                                ));
                            } else if let Some(iv_cid) = lit_iv {
                                deferred_lit_fields.push((
                                    desc_sid,
                                    pos_in_cls,
                                    StaticDeferredFieldLit::Canonical(iv_cid),
                                ));
                            }
                            None
                        }
                        Some(non_lit) => {
                            non_lit.to_non_lit_file_value(&fidelity.wire_strings, &mut file.strings)
                        }
                        None => None,
                    }
                } else if let Some(iv_cid) = lit_iv {
                    deferred_lit_fields.push((
                        desc_sid,
                        pos_in_cls,
                        StaticDeferredFieldLit::Canonical(iv_cid),
                    ));
                    None
                } else {
                    build_static_field_init_value(
                        module,
                        fdata,
                        field_type,
                        f_is_ext,
                        &mut file.strings,
                    )
                };
                Field {
                    name: f_sid,
                    offset: 0,
                    field_type,
                    access_flags,
                    is_external: f_is_ext,
                    initial_value,
                    annotations: Annotations::default(),
                }
            } else {
                let s = build_static_field_shell(
                    module,
                    fdata,
                    f_sid,
                    is_ext,
                    &class_desc_sids,
                    &class_prim_types,
                    &mut file.strings,
                );
                if let Some(iv_cid) = lit_iv {
                    deferred_lit_fields.push((
                        desc_sid,
                        pos_in_cls,
                        StaticDeferredFieldLit::Canonical(iv_cid),
                    ));
                }
                s
            };
            fields.push(shell);
            cls_field_slots.push((desc_sid, pos_in_cls));
        }
        field_slots.push(cls_field_slots);
        matched_field_tpls.push(cls_matched_tpls);

        if let Some(existing) = file.classes.get_mut(&desc_sid) {
            existing.fields.extend(fields);
        } else {
            file.classes.insert(
                desc_sid,
                Class {
                    descriptor: desc_sid,
                    name: name_sid,
                    access_flags: flags,
                    source_lang: file_lang,
                    source_file,
                    is_external: is_ext,
                    super_class,
                    interfaces,
                    methods: Vec::new(),
                    fields,
                    annotations: Annotations::default(),
                },
            );
        }
    }

    let mut func_slots: Vec<(StringId, usize)> = Vec::with_capacity(module.functions.len());
    let mut matched_method_tpls: Vec<Option<usize>> = Vec::with_capacity(module.functions.len());
    for (fi, func_data) in module.functions.iter().enumerate() {
        let desc_sid = class_desc_sids
            .get(func_data.class_id.index())
            .copied()
            .ok_or(LowerError::UntraceableEntity {
                func: FuncId::new(fi as u32),
                kind: EntityKind::MethodId,
                raw: func_data.class_id.0,
            })?;
        if !file.classes.contains_key(&desc_sid) {
            ensure_etsglobal_class(&mut file);
        }
        let target_sid = if file.classes.contains_key(&desc_sid) {
            desc_sid
        } else {
            ensure_etsglobal_class(&mut file)
        };
        let (owner_lang, cls_is_ext) = file
            .classes
            .get(&target_sid)
            .map_or((FileSourceLang::ArkTs, false), |c| {
                (c.source_lang, c.is_external)
            });
        let mtpl = fidelity
            .methods
            .get(fi)
            .filter(|t| t.owner_class == func_data.class_id);
        matched_method_tpls.push(mtpl.map(|_| fi));
        let method = build_lossless_static_method_shell(
            module,
            fidelity,
            func_data,
            mtpl,
            cls_is_ext,
            owner_lang,
            &class_desc_sids,
            &class_prim_types,
            &mut file.strings,
        )?;
        let cls = file
            .classes
            .get_mut(&target_sid)
            .ok_or(LowerError::UntraceableEntity {
                func: FuncId::new(fi as u32),
                kind: EntityKind::MethodId,
                raw: func_data.class_id.0,
            })?;
        let mi = cls.methods.len();
        cls.methods.push(method);
        func_slots.push((target_sid, mi));
    }

    ensure_byname_stubs_in_file(module, &mut file)?;

    let func_to_method_idx = compute_func_method_indices(&file.classes, &func_slots);
    let field_to_field_idx = compute_field_indices(&file.classes, &field_slots);
    let byname_table = ByNameTable::from_file(&file.classes, &file.strings);

    let mut lossless_lits = LosslessLitMaterializer::new(fidelity.literal_arrays.len());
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
            true,
        );
        for batch in build_lower_batches(module) {
            let lowered_batch =
                lower_static_batch_lossless_parallel(module, batch.clone(), options, &valid_occs);
            for (offset, item_res) in lowered_batch.into_iter().enumerate() {
                let fi = batch.start + offset;
                if let Some((layout, dbg_tables)) = item_res? {
                    let func_id = FuncId::new(fi as u32);
                    let body = materialize_static_method_body_with_fidelity(
                        module,
                        &mut materializer,
                        Some(fidelity),
                        &class_desc_sids,
                        &class_prim_types,
                        &func_to_method_idx,
                        &field_to_field_idx,
                        &byname_table,
                        func_id,
                        layout,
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
                    let (desc_sid, mi) = func_slots[fi];
                    if let Some(cls) = classes.get_mut(&desc_sid)
                        && let Some(m) = cls.methods.get_mut(mi)
                    {
                        if let (Some(dbg), Some(tables)) = (&mut m.debug, dbg_tables) {
                            dbg.line_table = tables.line_table;
                            dbg.column_table = tables.column_table;
                        }
                        m.body = Some(body);
                    }
                }
            }
        }
        for &(desc_sid, f_idx, def_lit) in &deferred_lit_fields {
            let fv = match def_lit {
                StaticDeferredFieldLit::Original {
                    orig_idx,
                    source_offset,
                } => {
                    let (pool, lits) = materializer.strings_and_lits_mut();
                    let lit_idx = lossless_lits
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
                        index: lit_idx,
                        source_offset,
                    }
                }
                StaticDeferredFieldLit::Canonical(lit_cid) => {
                    let lit_idx = materializer.literal_array_idx(lit_cid).ok_or(
                        LowerError::UntraceableEntity {
                            func: FuncId::new(0),
                            kind: EntityKind::LiteralarrayId,
                            raw: lit_cid.0,
                        },
                    )?;
                    FieldValue::literal_array_ref(lit_idx)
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

    // Replay 4-bucket wire annotations (preserving untouched sibling retention
    // buckets on partial edits) and valid `ParamAnnotations` (`B2`) using a
    // single shared `Materializer`.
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
            true,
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
                let Some(&(f_desc, f_pos)) = field_slots.get(ci).and_then(|v| v.get(fi)) else {
                    continue;
                };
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
                if let Some(cls) = classes.get_mut(&f_desc)
                    && let Some(field) = cls.fields.get_mut(f_pos)
                {
                    field.annotations = f_anns;
                }
            }
        }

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
                && let Some(m) = cls.methods.get_mut(mi)
            {
                m.annotations = m_anns;
                m.param_annotations = param_anns;
            }
        }
    }

    fidelity.apply_static_container_metadata(module, &mut file);
    Ok(file)
}

/// Lossless container-preserving `Dialect::StaticArkTS` rewrite of an owned
/// `Dialect::Static` `base_file` (`#148`).
pub(crate) fn rewrite_static_lossless_owned(
    lifted: &LiftedAbc,
    base_file: File,
    options: LowerOptions,
) -> Result<File, LowerError> {
    let module = &lifted.module;
    let fidelity = &lifted.fidelity;
    validate_static_lossless_rewrite_preflight(module, &base_file)?;

    let mut validator = LiteralTemplateValidator::new(module, fidelity);
    let valid_occs = validator.build_valid_occurrences();

    let mut out = base_file;
    let base_index = BaseEntityIndex::from_file(module, &out);

    let mut class_desc_sids: Vec<StringId> = Vec::with_capacity(module.classes.len());
    let mut class_prim_types: Vec<Option<Type>> = Vec::with_capacity(module.classes.len());
    for (ci, cls_data) in module.classes.iter().enumerate() {
        let prim = if ci < fidelity.classes.len() {
            None
        } else {
            primitive_pseudo_class_type(module, cls_data)
        };
        class_prim_types.push(prim);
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

    let cls_func_flags = summarize_static_class_funcs(module);

    type FieldSlotMap = HashMap<(StringId, Type, bool), usize>;
    let mut is_synth_class: Vec<bool> = Vec::with_capacity(module.classes.len());
    let mut field_slots: Vec<Vec<(StringId, usize)>> = Vec::with_capacity(module.classes.len());
    let mut matched_field_tpls: Vec<Vec<Option<usize>>> = Vec::with_capacity(module.classes.len());
    let mut deferred_lit_field_slots: Vec<(StringId, usize, ConstId)> = Vec::new();
    let mut class_field_indices: HashMap<StringId, (FieldSlotMap, usize)> = HashMap::new();

    for (ci, cls_data) in module.classes.iter().enumerate() {
        let desc_sid = class_desc_sids[ci];
        if class_prim_types[ci].is_some() {
            is_synth_class.push(false);
            field_slots.push(Vec::new());
            matched_field_tpls.push(Vec::new());
            continue;
        }

        let cls_tpl = fidelity.classes.get(ci);
        let exists_in_base = out.classes.contains_key(&desc_sid);
        let is_ext = resolve_lossless_static_class_is_external(
            ClassId::new(ci as u32),
            cls_data,
            module,
            cls_tpl,
            cls_func_flags[ci].has_defined,
        );
        let should_materialize_new = !exists_in_base
            && (!is_ext
                || !cls_data.fields.is_empty()
                || !cls_data.methods.is_empty()
                || !cls_data.annotations.is_empty()
                || cls_func_flags[ci].owns_any);
        is_synth_class.push(should_materialize_new);

        if should_materialize_new {
            let name_sid =
                intern_sym(&module.sym, &mut out.strings, cls_data.name).unwrap_or(desc_sid);
            let flags = static_class_access_flags(cls_data.modifiers);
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
                    source_lang: resolve_lossless_static_class_source_lang(
                        cls_data.source_lang,
                        cls_tpl,
                    ),
                    source_file,
                    is_external: is_ext,
                    super_class,
                    interfaces,
                    methods: Vec::new(),
                    fields: Vec::new(),
                    annotations: Annotations::default(),
                },
            );
        }

        if !should_materialize_new
            && exists_in_base
            && let Some(tpl) = cls_tpl
        {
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
            if let Some(cls) = out.classes.get_mut(&desc_sid) {
                if let Some(ns) = new_name_sid {
                    cls.name = ns;
                }
                if let Some(sf) = new_sf_sid {
                    cls.source_file = sf;
                }
                cls.is_external = is_ext;
                if mods_changed {
                    let mut fl = static_class_access_flags(cls_data.modifiers);
                    if !is_ext && fl.is_empty() && cls_data.role.is_global() {
                        fl |= AccessFlags::PUBLIC;
                    }
                    cls.access_flags = fl;
                }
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
        let tpl_fields = cls_tpl.map_or(&[][..], |t| t.fields.as_slice());
        let mut used_tpl = vec![false; tpl_fields.len()];
        let mut cls_field_slots = Vec::with_capacity(cls_data.fields.len());
        let mut cls_matched_tpls = Vec::with_capacity(cls_data.fields.len());

        if !cls_data.fields.is_empty() && out.classes.contains_key(&desc_sid) {
            let base_cls_fields_len = if should_materialize_new {
                0
            } else {
                out.classes.get(&desc_sid).map_or(0, |c| c.fields.len())
            };
            let cls_is_ext = out.classes.get(&desc_sid).is_some_and(|c| c.is_external);
            let (field_map, base_field_count) =
                class_field_indices.entry(desc_sid).or_insert_with(|| {
                    let existing_fields = out
                        .classes
                        .get(&desc_sid)
                        .map_or(&[][..], |c| c.fields.as_slice());
                    let mut map =
                        HashMap::with_capacity(existing_fields.len() + cls_data.fields.len());
                    for (idx, ef) in existing_fields.iter().enumerate() {
                        let ef_is_static = ef.access_flags.contains(AccessFlags::STATIC);
                        map.entry((ef.name, ef.field_type, ef_is_static))
                            .or_insert(idx);
                    }
                    (map, base_cls_fields_len)
                });
            let base_field_count = *base_field_count;

            for (fi, fdata) in cls_data.fields.iter().enumerate() {
                let f_sid = intern_sym(&module.sym, &mut out.strings, fdata.name).ok_or(
                    LowerError::UntraceableEntity {
                        func: FuncId::new(0),
                        kind: EntityKind::StringId,
                        raw: fdata.name.0,
                    },
                )?;
                let matched = match_field_template(
                    fi,
                    fdata,
                    fidelity,
                    &module.sym,
                    tpl_fields,
                    &mut used_tpl,
                );
                let f_ty = match matched {
                    Some((_, ftpl)) if fdata.ty == ftpl.lifted_ty => ftpl
                        .field_type
                        .to_file_type(&fidelity.wire_strings, &mut out.strings, &class_desc_sids)
                        .unwrap_or_else(|| {
                            static_ty_to_file(&fdata.ty, &class_desc_sids, &class_prim_types)
                        }),
                    _ => static_ty_to_file(&fdata.ty, &class_desc_sids, &class_prim_types),
                };
                let f_is_static = match matched {
                    Some((_, ftpl)) if fdata.modifiers == ftpl.lifted_modifiers => {
                        ftpl.access_flags.contains(AccessFlags::STATIC)
                    }
                    _ => fdata.modifiers.contains(Modifiers::STATIC),
                };
                let f_key = (f_sid, f_ty, f_is_static);
                let lit_iv = validate_field_lit_init(module, fdata)?;

                let existing_pos = matched
                    .filter(|(t_idx, _)| *t_idx < base_field_count)
                    .and_then(|(t_idx, _)| {
                        let cls = out.classes.get(&desc_sid)?;
                        let ef = cls.fields.get(t_idx)?;
                        (ef.name == f_sid).then_some(t_idx)
                    })
                    .or_else(|| field_map.get(&f_key).copied());

                if let Some(pos) = existing_pos {
                    cls_matched_tpls.push(matched.map(|(t_idx, _)| t_idx));
                    if pos < base_field_count
                        && let Some(cls) = out.classes.get_mut(&desc_sid)
                        && let Some(existing_field) = cls.fields.get_mut(pos)
                    {
                        if let Some((_, ftpl)) = matched {
                            if fdata.ty != ftpl.lifted_ty {
                                existing_field.field_type = f_ty;
                            }
                            if fdata.modifiers != ftpl.lifted_modifiers {
                                existing_field.access_flags =
                                    static_field_access_flags(fdata.modifiers);
                            }
                            let lifted_ext_mod =
                                ftpl.lifted_modifiers.contains(Modifiers::EXTERNAL);
                            let cur_ext_mod = fdata.modifiers.contains(Modifiers::EXTERNAL);
                            if cur_ext_mod != lifted_ext_mod || (cls_is_ext && !ftpl.is_external) {
                                existing_field.is_external = cls_is_ext || cur_ext_mod;
                                if existing_field.is_external {
                                    existing_field.initial_value = None;
                                }
                            }
                        }
                        let iv_unchanged = matched.is_some_and(|(_, ft)| {
                            fdata.initial_value == ft.lifted_initial_value
                                && fdata
                                    .initial_value
                                    .is_none_or(|cid| fidelity.const_syms_unchanged(module, cid))
                        });
                        if existing_field.is_external {
                            existing_field.initial_value = None;
                        } else if let Some(iv_cid) = lit_iv {
                            let already_matches = match existing_field.initial_value {
                                Some(FieldValue::LiteralArrayRef {
                                    index: existing_idx,
                                    ..
                                }) => {
                                    matched.is_some_and(|(_, ft)| fdata.ty == ft.lifted_ty)
                                        && validator.validate_pair(existing_idx, iv_cid)
                                }
                                _ => false,
                            };
                            if !already_matches {
                                deferred_lit_field_slots.push((desc_sid, pos, iv_cid));
                            }
                        } else if matched
                            .is_some_and(|(_, ft)| !iv_unchanged || fdata.ty != ft.lifted_ty)
                        {
                            existing_field.initial_value = build_static_field_init_value(
                                module,
                                fdata,
                                existing_field.field_type,
                                existing_field.is_external,
                                &mut out.strings,
                            );
                        } else if fdata.initial_value.is_none()
                            && is_array_ref_field_type(existing_field.field_type, &out.strings)
                            && let Some(FieldValue::LiteralArrayRef {
                                index: existing_idx,
                                ..
                            }) = existing_field.initial_value
                            && (!iv_unchanged || !validator.validate_wire_only_slot(existing_idx))
                        {
                            existing_field.initial_value = None;
                        }
                    }
                    cls_field_slots.push((desc_sid, pos));
                } else {
                    cls_matched_tpls.push(None);
                    let shell = build_static_field_shell(
                        module,
                        fdata,
                        f_sid,
                        cls_is_ext,
                        &class_desc_sids,
                        &class_prim_types,
                        &mut out.strings,
                    );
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
        matched_field_tpls.push(cls_matched_tpls);
    }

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
                let (owner_lang, cls_is_ext) = out
                    .classes
                    .get(&desc_sid)
                    .map_or((FileSourceLang::ArkTs, false), |c| {
                        (c.source_lang, c.is_external)
                    });
                let owner_lang_changed = mtpl.source_lang == mtpl.wire_owner_source_lang
                    && module
                        .classes
                        .get(func_data.class_id.index())
                        .is_some_and(|cd| cd.source_lang != mtpl.lifted_owner_source_lang);
                let owner_mods_changed = fidelity
                    .classes
                    .get(func_data.class_id.index())
                    .zip(module.classes.get(func_data.class_id.index()))
                    .is_some_and(|(ct, cd)| cd.modifiers != ct.lifted_modifiers);
                let owner_ext_changed = cls_is_ext && !mtpl.is_external;
                let wire_ext_mismatch = !cls_is_ext
                    && out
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
                    || owner_lang_changed
                    || owner_mods_changed
                    || owner_ext_changed;
                if header_mutated {
                    let updated = build_lossless_static_method_shell(
                        module,
                        fidelity,
                        func_data,
                        Some(mtpl),
                        cls_is_ext,
                        owner_lang,
                        &class_desc_sids,
                        &class_prim_types,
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
            let desc_sid = class_desc_sids
                .get(func_data.class_id.index())
                .copied()
                .filter(|sid| out.classes.contains_key(sid))
                .unwrap_or_else(|| ensure_etsglobal_class(&mut out));
            let (owner_lang, cls_is_ext) = out
                .classes
                .get(&desc_sid)
                .map_or((FileSourceLang::ArkTs, false), |c| {
                    (c.source_lang, c.is_external)
                });
            let synth_method = build_static_method_shell(
                module,
                func_data,
                cls_is_ext,
                owner_lang,
                &class_desc_sids,
                &class_prim_types,
                &mut out.strings,
            )?;
            let cls = out
                .classes
                .get_mut(&desc_sid)
                .ok_or(LowerError::UntraceableEntity {
                    func: FuncId::new(fi as u32),
                    kind: EntityKind::MethodId,
                    raw: func_data.class_id.0,
                })?;
            let mi = cls.methods.len();
            cls.methods.push(synth_method);
            func_slots.push((desc_sid, mi));
        }
    }

    ensure_byname_stubs_in_file(module, &mut out)?;

    let func_to_method_idx = compute_func_method_indices(&out.classes, &func_slots);
    let field_to_field_idx = compute_field_indices(&out.classes, &field_slots);
    remap_existing_method_indices(&mut out, base_method_locs.len(), &func_to_method_idx);
    remap_existing_field_indices(&mut out, &base_field_locs);
    let byname_table = ByNameTable::from_file(&out.classes, &out.strings);

    let mut prepared_debug: Vec<Option<PreparedStaticDebugTables>> =
        std::iter::repeat_with(|| None)
            .take(module.functions.len())
            .collect();
    let mut had_lowered_body: Vec<bool> = vec![false; module.functions.len()];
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
            true,
        );
        for batch in build_lower_batches(module) {
            let lowered_batch =
                lower_static_batch_lossless_parallel(module, batch.clone(), options, &valid_occs);
            for (offset, item_res) in lowered_batch.into_iter().enumerate() {
                let fi = batch.start + offset;
                if let Some((layout, dbg_tables)) = item_res? {
                    let func_id = FuncId::new(fi as u32);
                    let body = materialize_static_method_body_with_fidelity(
                        module,
                        &mut materializer,
                        Some(fidelity),
                        &class_desc_sids,
                        &class_prim_types,
                        &func_to_method_idx,
                        &field_to_field_idx,
                        &byname_table,
                        func_id,
                        layout,
                        |_mat, orig_idx| Some(orig_idx),
                    )?;
                    had_lowered_body[fi] = true;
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

    // Invalidate and rebuild annotations on any mutated existing or synthesized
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
            true,
        );

        for (ci, cls_data) in module.classes.iter().enumerate() {
            if class_prim_types[ci].is_some() {
                continue;
            }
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

        for (fi, func_data) in module.functions.iter().enumerate() {
            let (desc_sid, mi) = func_slots[fi];
            let is_synth_fn = fi >= base_method_locs.len();
            let mtpl = fidelity.methods.get(fi);
            let m_anns_mutated = match mtpl {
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
            };
            let rebuilt_m_anns = if m_anns_mutated {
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

            let became_bodyless = base_method_had_body.get(fi).copied().unwrap_or(false)
                && func_data.blocks.is_empty()
                && func_data.is_bodyless();
            let debug_rebuilt = if had_lowered_body[fi] || is_synth_fn || became_bodyless {
                Some(finalize_static_method_debug(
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
            }
        }
    }

    // Re-apply recorded static container metadata AFTER any newly synthesized
    // external classes (e.g. `[I` or `L%%erek_byname;`) have been added so
    // `static_known_external_classes` retains its exact original snapshot (`B3`),
    // synchronizing any renamed class descriptors (`M7`).
    fidelity.apply_static_container_metadata(module, &mut out);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Internal Helpers: Batching, Metadata, Entity Relocation & `ets.*` By-Name
// ---------------------------------------------------------------------------

struct PreparedStaticDebugTables {
    line_table: Vec<LineEntry>,
    column_table: Vec<ColumnEntry>,
}

type StaticBatchItem =
    Result<Option<(StaticLayoutResult, Option<PreparedStaticDebugTables>)>, LowerError>;

fn lower_static_batch_parallel(
    module: &Module,
    batch: Range<usize>,
    options: LowerOptions,
) -> Vec<StaticBatchItem> {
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
            let layout = lower_static_function_core(module, func_id, options, false)?;
            let dbg = prepare_static_debug_tables(module, func, &layout.inst_pcs);
            Ok(Some((layout, dbg)))
        })
        .collect()
}

fn lower_static_batch_lossless_parallel(
    module: &Module,
    batch: Range<usize>,
    options: LowerOptions,
    valid_occs: &ValidOccurrences,
) -> Vec<StaticBatchItem> {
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
            let layout = lower_static_function_core_with_occurrences(
                module,
                func_id,
                options,
                false,
                Some(valid_occs),
            )?;
            let dbg = prepare_static_debug_tables(module, func, &layout.inst_pcs);
            Ok(Some((layout, dbg)))
        })
        .collect()
}

fn prepare_static_debug_tables(
    module: &Module,
    func_data: &erek_ir::FunctionData,
    inst_pcs: &HashMap<InstId, u32>,
) -> Option<PreparedStaticDebugTables> {
    let dbg = func_data.debug.as_ref()?;
    let mut line_table: Vec<LineEntry> = Vec::new();
    let mut column_table: Vec<ColumnEntry> = Vec::new();

    if !dbg.line_table.is_empty() {
        for e in &dbg.line_table {
            if let Some(&pc) = inst_pcs.get(&e.inst) {
                line_table.push(LineEntry {
                    index: pc,
                    line: e.line,
                });
            }
        }
    }
    if line_table.is_empty() {
        for &bb in &func_data.blocks {
            if let Some(blk) = module.block(bb) {
                for &iid in &blk.insts {
                    if let (Some(loc), Some(&pc)) =
                        (module.inst(iid).and_then(|i| i.loc), inst_pcs.get(&iid))
                    {
                        line_table.push(LineEntry {
                            index: pc,
                            line: loc.line,
                        });
                    }
                }
            }
        }
    }
    line_table.sort_by_key(|e| (e.index, e.line));
    line_table.dedup_by_key(|e| e.index);
    line_table.dedup_by(|b, a| a.line == b.line);

    if !dbg.column_table.is_empty() {
        for e in &dbg.column_table {
            if let Some(&pc) = inst_pcs.get(&e.inst) {
                column_table.push(ColumnEntry {
                    index: pc,
                    column: e.column,
                });
            }
        }
    } else {
        for &bb in &func_data.blocks {
            if let Some(blk) = module.block(bb) {
                for &iid in &blk.insts {
                    if let (Some(col), Some(&pc)) = (
                        module.inst(iid).and_then(|i| i.loc).and_then(|l| l.column),
                        inst_pcs.get(&iid),
                    ) {
                        column_table.push(ColumnEntry {
                            index: pc,
                            column: col,
                        });
                    }
                }
            }
        }
    }
    column_table.sort_by_key(|e| (e.index, e.column));
    column_table.dedup_by_key(|e| e.index);
    column_table.dedup_by(|b, a| a.column == b.column);

    Some(PreparedStaticDebugTables {
        line_table,
        column_table,
    })
}

fn finalize_static_method_debug(
    module: &Module,
    func_data: &erek_ir::FunctionData,
    tables: Option<PreparedStaticDebugTables>,
    strings: &mut StringPool,
) -> Option<MethodDebugInfo> {
    let dbg = func_data.debug.as_ref()?;
    let source_file = dbg
        .source_file
        .and_then(|sf| intern_sym(&module.sym, strings, sf));
    let source_code = dbg
        .source_code
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(|s| strings.get_or_intern(s));
    let (line_table, column_table) = match tables {
        Some(t) => (t.line_table, t.column_table),
        None => (Vec::new(), Vec::new()),
    };
    let params = if dbg.param_names.is_empty() {
        Vec::new()
    } else {
        let empty_sig = strings.get_or_intern("");
        dbg.param_names
            .iter()
            .filter_map(|&p| {
                let name = intern_sym(&module.sym, strings, p)?;
                Some(ParamInfo {
                    name,
                    signature: empty_sig,
                })
            })
            .collect()
    };
    Some(MethodDebugInfo {
        source_file,
        source_code,
        line_table,
        column_table,
        local_vars: Vec::new(),
        params,
    })
}

fn reject_dynamic_module_records_in_static(module: &Module) -> Result<(), LowerError> {
    if let Some(rec) = module.module_records.first() {
        let mrid = ModuleRecordId::new(0);
        return match &rec.kind {
            ModuleRecordKind::Cjs { .. } => Err(LowerError::NonEsmModuleRecord {
                record: mrid,
                kind: "Cjs",
            }),
            ModuleRecordKind::Metro { .. } => Err(LowerError::NonEsmModuleRecord {
                record: mrid,
                kind: "Metro",
            }),
            ModuleRecordKind::Esm(_) => Err(LowerError::UnsupportedInstruction {
                func: FuncId::new(0),
                message: "dynamic ECMAScript ModuleData record has no static .abc representation"
                    .to_string(),
            }),
        };
    }
    if !module.imports.is_empty()
        || !module.exports.is_empty()
        || !module.module_requests.is_empty()
    {
        return Err(LowerError::UnsupportedInstruction {
            func: FuncId::new(0),
            message: "dynamic top-level ECMAScript module imports/exports have no static .abc representation"
                .to_string(),
        });
    }
    Ok(())
}

fn primitive_pseudo_class_type(module: &Module, cls: &ClassData) -> Option<Type> {
    if !cls.fields.is_empty()
        || !cls.methods.is_empty()
        || !cls.annotations.is_empty()
        || cls.modifiers != Modifiers::EXTERNAL
    {
        return None;
    }
    if let erek_ir::module::StaticClassType::PrimitiveReflect(reflect_ty) = &cls.static_type {
        return match reflect_ty {
            Ty::Static(StaticTy::Void) => Some(Type::Void),
            Ty::Static(StaticTy::U1) => Some(Type::Bool),
            Ty::Static(StaticTy::I8) => Some(Type::I8),
            Ty::Static(StaticTy::U8) => Some(Type::U8),
            Ty::Static(StaticTy::I16) => Some(Type::I16),
            Ty::Static(StaticTy::U16) => Some(Type::U16),
            Ty::Static(StaticTy::I32) => Some(Type::I32),
            Ty::Static(StaticTy::U32) => Some(Type::U32),
            Ty::Static(StaticTy::I64) => Some(Type::I64),
            Ty::Static(StaticTy::U64) => Some(Type::U64),
            Ty::Static(StaticTy::F32) => Some(Type::F32),
            Ty::Static(StaticTy::F64) => Some(Type::F64),
            Ty::Any => Some(Type::Tagged),
            _ => None,
        };
    }
    let desc = module.sym.as_str(cls.descriptor)?;
    match desc {
        "V" | "void" => Some(Type::Void),
        "Z" | "u1" => Some(Type::Bool),
        "B" | "i8" => Some(Type::I8),
        "H" | "u8" => Some(Type::U8),
        "S" | "i16" => Some(Type::I16),
        "C" | "u16" => Some(Type::U16),
        "I" | "i32" => Some(Type::I32),
        "U" | "u32" => Some(Type::U32),
        "J" | "i64" => Some(Type::I64),
        "Q" | "u64" => Some(Type::U64),
        "F" | "f32" => Some(Type::F32),
        "D" | "f64" => Some(Type::F64),
        "A" | "any" => Some(Type::Tagged),
        _ => None,
    }
}

fn is_external_static_class(cid: ClassId, cls: &ClassData, module: &Module) -> bool {
    if cls.modifiers.contains(Modifiers::EXTERNAL) {
        return true;
    }
    if module
        .sym
        .to_mutf8_bytes(cls.descriptor)
        .is_some_and(|b| b.starts_with(b"[") || b.starts_with(b"{") || b.starts_with(b"L{"))
        && cls.fields.is_empty()
        && cls.methods.is_empty()
        && cls.annotations.is_empty()
    {
        return true;
    }
    let _ = cid;
    if cls.role.is_global() || !cls.annotations.is_empty() {
        return false;
    }
    if !cls.fields.is_empty() {
        return cls
            .fields
            .iter()
            .all(|f| f.modifiers.contains(Modifiers::EXTERNAL));
    }
    if !cls.methods.is_empty() {
        return cls.methods.iter().all(|&fid| {
            module
                .func(fid)
                .is_some_and(|f| f.is_external || f.modifiers.contains(Modifiers::EXTERNAL))
        });
    }
    cls.modifiers == Modifiers::NONE
        && cls.super_class.is_none()
        && cls.interfaces.is_empty()
        && cls.source_file.is_none()
}

fn static_class_source_lang(lang: IrSourceLang) -> FileSourceLang {
    match lang {
        IrSourceLang::TypeScript => FileSourceLang::TypeScript,
        // `ClassData::new` defaults `source_lang` to `EcmaScript`; on
        // `Dialect::StaticArkTS` modules, defined classes default to `ArkTs`.
        IrSourceLang::ArkTS | IrSourceLang::EcmaScript => FileSourceLang::ArkTs,
    }
}

fn static_class_access_flags(m: Modifiers) -> AccessFlags {
    let mut out = AccessFlags::empty();
    if m.contains(Modifiers::PUBLIC) {
        out |= AccessFlags::PUBLIC;
    }
    if m.contains(Modifiers::PRIVATE) {
        out |= AccessFlags::PRIVATE;
    }
    if m.contains(Modifiers::PROTECTED) {
        out |= AccessFlags::PROTECTED;
    }
    if m.contains(Modifiers::STATIC) {
        out |= AccessFlags::STATIC;
    }
    if m.contains(Modifiers::FINAL) {
        out |= AccessFlags::FINAL;
    }
    if m.contains(Modifiers::ABSTRACT) {
        out |= AccessFlags::ABSTRACT;
    }
    if m.contains(Modifiers::INTERFACE) {
        out |= AccessFlags::INTERFACE;
    }
    if m.contains(Modifiers::ENUM) {
        out |= AccessFlags::ENUM;
    }
    if m.contains(Modifiers::ANNOTATION) {
        out |= AccessFlags::ANNOTATION;
    }
    if m.contains(Modifiers::SYNTHETIC) {
        out |= AccessFlags::SYNTHETIC;
    }
    out
}

fn static_field_access_flags(m: Modifiers) -> AccessFlags {
    let mut out = AccessFlags::empty();
    if m.contains(Modifiers::PUBLIC) {
        out |= AccessFlags::PUBLIC;
    }
    if m.contains(Modifiers::PRIVATE) {
        out |= AccessFlags::PRIVATE;
    }
    if m.contains(Modifiers::PROTECTED) {
        out |= AccessFlags::PROTECTED;
    }
    if m.contains(Modifiers::STATIC) {
        out |= AccessFlags::STATIC;
    }
    if m.contains(Modifiers::FINAL) {
        out |= AccessFlags::FINAL;
    }
    if m.contains(Modifiers::VOLATILE) {
        out |= AccessFlags::VOLATILE;
    }
    if m.contains(Modifiers::SYNTHETIC) {
        out |= AccessFlags::SYNTHETIC;
    }
    if m.contains(Modifiers::ENUM) {
        out |= AccessFlags::ENUM;
    }
    out
}

fn static_method_access_flags(func_data: &erek_ir::FunctionData) -> AccessFlags {
    let m = func_data.modifiers;
    let mut out = AccessFlags::empty();
    if m.contains(Modifiers::PUBLIC) {
        out |= AccessFlags::PUBLIC;
    }
    if m.contains(Modifiers::PRIVATE) {
        out |= AccessFlags::PRIVATE;
    }
    if m.contains(Modifiers::PROTECTED) {
        out |= AccessFlags::PROTECTED;
    }
    if m.contains(Modifiers::STATIC) {
        out |= AccessFlags::STATIC;
    }
    if m.contains(Modifiers::FINAL) {
        out |= AccessFlags::FINAL;
    }
    if m.contains(Modifiers::ABSTRACT) {
        out |= AccessFlags::ABSTRACT;
    }
    if m.contains(Modifiers::NATIVE) {
        out |= AccessFlags::NATIVE;
    }
    if m.contains(Modifiers::SYNTHETIC) {
        out |= AccessFlags::SYNTHETIC;
    }
    if m.contains(Modifiers::VARARGS) {
        out |= AccessFlags::VARARGS;
    }
    if m.contains(Modifiers::STRICT) {
        out |= AccessFlags::STRICT;
    }
    if func_data.kind == IrFunctionKind::Constructor {
        out |= AccessFlags::CONSTRUCTOR;
        out.remove(AccessFlags::STATIC);
    }
    out
}

fn static_ty_to_file(
    ty: &Ty,
    class_desc_sids: &[StringId],
    class_prim_types: &[Option<Type>],
) -> Type {
    match ty {
        Ty::Static(StaticTy::U1) | Ty::DynPrim(erek_ir::DynPrim::Bool) => Type::Bool,
        Ty::Static(StaticTy::I8) => Type::I8,
        Ty::Static(StaticTy::U8) => Type::U8,
        Ty::Static(StaticTy::I16) => Type::I16,
        Ty::Static(StaticTy::U16) => Type::U16,
        Ty::Static(StaticTy::I32) => Type::I32,
        Ty::Static(StaticTy::U32) => Type::U32,
        Ty::Static(StaticTy::I64) => Type::I64,
        Ty::Static(StaticTy::U64) => Type::U64,
        Ty::Static(StaticTy::F32) => Type::F32,
        Ty::Static(StaticTy::F64) => Type::F64,
        Ty::Static(StaticTy::Void) => Type::Void,
        Ty::Static(StaticTy::Reference(cid)) => {
            if let Some(Some(prim)) = class_prim_types.get(cid.index()) {
                return *prim;
            }
            class_desc_sids
                .get(cid.index())
                .copied()
                .map(Type::Reference)
                .unwrap_or(Type::Tagged)
        }
        _ => Type::Tagged,
    }
}

fn validate_field_lit_init(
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

fn build_static_field_init_value(
    module: &Module,
    fdata: &FieldData,
    field_type: Type,
    is_external: bool,
    strings: &mut StringPool,
) -> Option<FieldValue> {
    if is_external {
        return None;
    }
    match fdata.initial_value.and_then(|cid| module.consts.get(cid)) {
        Some(ConstView::Bool(b)) => Some(FieldValue::I32(i32::from(b))),
        Some(ConstView::Int32(n)) => Some(FieldValue::I32(n as i32)),
        Some(ConstView::Float32(bits)) => Some(FieldValue::F32(f32::from_bits(bits))),
        Some(ConstView::Int64(n)) => Some(FieldValue::I64(n)),
        Some(ConstView::UInt64(n)) => Some(FieldValue::I64(n as i64)),
        Some(ConstView::Number(bits)) => {
            let v = f64::from_bits(bits);
            match field_type {
                Type::F32 => Some(FieldValue::F32(v as f32)),
                Type::I64 | Type::U64 => Some(FieldValue::I64(v as i64)),
                Type::I32
                | Type::U32
                | Type::I16
                | Type::U16
                | Type::I8
                | Type::U8
                | Type::Bool => Some(FieldValue::I32(v as i32)),
                _ => Some(FieldValue::F64(v)),
            }
        }
        Some(ConstView::String(sym)) => {
            intern_sym(&module.sym, strings, sym).map(FieldValue::String)
        }
        _ => None,
    }
}

fn build_static_field_shell(
    module: &Module,
    fdata: &FieldData,
    name: StringId,
    cls_is_external: bool,
    class_desc_sids: &[StringId],
    class_prim_types: &[Option<Type>],
    strings: &mut StringPool,
) -> Field {
    let field_type = static_ty_to_file(&fdata.ty, class_desc_sids, class_prim_types);
    let is_external = cls_is_external || fdata.modifiers.contains(Modifiers::EXTERNAL);
    let initial_value =
        build_static_field_init_value(module, fdata, field_type, is_external, strings);
    Field {
        name,
        offset: 0,
        field_type,
        access_flags: static_field_access_flags(fdata.modifiers),
        is_external,
        initial_value,
        annotations: Annotations::default(),
    }
}

fn build_static_method_proto(
    module: &Module,
    func_data: &erek_ir::FunctionData,
    is_static: bool,
    class_desc_sids: &[StringId],
    class_prim_types: &[Option<Type>],
) -> (Option<Type>, Vec<Type>) {
    let implicit_this = usize::from(!is_static);
    match &func_data.sig {
        Some(sig) => {
            let ret = sig.return_ty.as_ref().map_or(Type::Void, |t| {
                static_ty_to_file(t, class_desc_sids, class_prim_types)
            });
            // Strip leading `this` from `Proto.params` (`Method.arg_types`) on
            // non-`STATIC` methods while keeping `MethodBody.num_args == func.params.len()`.
            let explicit_slice: &[Ty] = if !is_static {
                if !func_data.params.is_empty() {
                    if sig.param_tys.len() >= func_data.params.len() {
                        &sig.param_tys[1..func_data.params.len()]
                    } else {
                        &sig.param_tys[..]
                    }
                } else if !sig.param_tys.is_empty() {
                    &sig.param_tys[1..]
                } else {
                    &[]
                }
            } else {
                &sig.param_tys[..]
            };
            let mut args: Vec<Type> = explicit_slice
                .iter()
                .map(|t| static_ty_to_file(t, class_desc_sids, class_prim_types))
                .collect();
            let expected_explicit = func_data.params.len().saturating_sub(implicit_this);
            while !func_data.params.is_empty() && args.len() < expected_explicit {
                let pval = func_data.params[implicit_this + args.len()];
                let pty = module.value(pval).map_or(Type::Tagged, |v| {
                    static_ty_to_file(&v.ty, class_desc_sids, class_prim_types)
                });
                args.push(pty);
            }
            (Some(ret), args)
        }
        None => {
            let ret =
                infer_static_return_type(module, func_data, class_desc_sids, class_prim_types);
            let args: Vec<Type> = func_data
                .params
                .iter()
                .skip(implicit_this)
                .map(|&pval| {
                    module.value(pval).map_or(Type::Tagged, |v| {
                        static_ty_to_file(&v.ty, class_desc_sids, class_prim_types)
                    })
                })
                .collect();
            (Some(ret), args)
        }
    }
}

fn build_static_method_shell(
    module: &Module,
    func_data: &erek_ir::FunctionData,
    cls_is_external: bool,
    source_lang: FileSourceLang,
    class_desc_sids: &[StringId],
    class_prim_types: &[Option<Type>],
    strings: &mut StringPool,
) -> Result<Method, LowerError> {
    let name =
        intern_sym(&module.sym, strings, func_data.name).ok_or(LowerError::UntraceableEntity {
            func: FuncId::new(0),
            kind: EntityKind::StringId,
            raw: func_data.name.0,
        })?;
    let flags = static_method_access_flags(func_data);
    let is_static = flags.contains(AccessFlags::STATIC);
    let is_external = cls_is_external
        || func_data.is_external
        || func_data.modifiers.contains(Modifiers::EXTERNAL);
    let (return_type, arg_types) = build_static_method_proto(
        module,
        func_data,
        is_static,
        class_desc_sids,
        class_prim_types,
    );

    let debug = finalize_static_method_debug(module, func_data, None, strings);

    Ok(Method {
        name,
        offset: 0,
        access_flags: flags,
        function_kind: FileFunctionKind::None,
        source_lang,
        is_external,
        return_type,
        arg_types,
        body: None,
        annotations: Annotations::default(),
        param_annotations: ParamAnnotations::default(),
        debug,
    })
}

fn infer_static_return_type(
    module: &Module,
    func_data: &erek_ir::FunctionData,
    class_desc_sids: &[StringId],
    class_prim_types: &[Option<Type>],
) -> Type {
    for &bb in &func_data.blocks {
        let Some(blk) = module.block(bb) else {
            continue;
        };
        if let Some(&last_iid) = blk.insts.last()
            && let Some(inst) = module.inst(last_iid)
            && let Op::Return { value: Some(v) } = inst.op
            && let Some(val) = module.value(v)
        {
            let ty = static_ty_to_file(&val.ty, class_desc_sids, class_prim_types);
            if ty != Type::Void {
                return ty;
            }
        }
    }
    Type::Void
}

fn ensure_etsglobal_class(file: &mut File) -> StringId {
    let desc = file.strings.get_or_intern("LETSGLOBAL;");
    file.classes.entry(desc).or_insert_with(|| Class {
        descriptor: desc,
        name: desc,
        access_flags: AccessFlags::PUBLIC,
        source_lang: FileSourceLang::ArkTs,
        source_file: None,
        is_external: false,
        super_class: None,
        interfaces: Vec::new(),
        methods: Vec::new(),
        fields: Vec::new(),
        annotations: Annotations::default(),
    });
    desc
}

#[expect(
    clippy::too_many_arguments,
    reason = "method-body materializer binds pre-indexed class, method, field, and by-name tables"
)]
fn materialize_static_method_body(
    module: &Module,
    materializer: &mut Materializer<'_, '_>,
    class_desc_sids: &[StringId],
    class_prim_types: &[Option<Type>],
    func_to_method_idx: &[MethodIdx],
    field_to_field_idx: &[Vec<FieldIdx>],
    byname_table: &ByNameTable,
    func_id: FuncId,
    layout: StaticLayoutResult,
) -> Result<MethodBody, LowerError> {
    materialize_static_method_body_with_fidelity(
        module,
        materializer,
        None,
        class_desc_sids,
        class_prim_types,
        func_to_method_idx,
        field_to_field_idx,
        byname_table,
        func_id,
        layout,
        |_mat, orig_idx| Some(orig_idx),
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "method-body materializer binds pre-indexed class, method, field, by-name, and wire-fidelity tables"
)]
fn materialize_static_method_body_with_fidelity(
    module: &Module,
    materializer: &mut Materializer<'_, '_>,
    fidelity: Option<&AbcFidelity>,
    class_desc_sids: &[StringId],
    class_prim_types: &[Option<Type>],
    func_to_method_idx: &[MethodIdx],
    field_to_field_idx: &[Vec<FieldIdx>],
    byname_table: &ByNameTable,
    func_id: FuncId,
    layout: StaticLayoutResult,
    mut resolve_orig_lit: impl FnMut(
        &mut Materializer<'_, '_>,
        LiteralArrayIdx,
    ) -> Option<LiteralArrayIdx>,
) -> Result<MethodBody, LowerError> {
    let mut entities = StaticMethodEntities::with_capacity(layout.entities.len());
    for (kind, local_id, sym_ent) in layout.entities {
        let eref = match sym_ent {
            SymbolicStaticEntity::String(sym) => {
                let sid = materializer_intern_sym(module, materializer, sym).ok_or(
                    LowerError::UntraceableEntity {
                        func: func_id,
                        kind: EntityKind::StringId,
                        raw: sym.0,
                    },
                )?;
                StaticEntityRef::String {
                    id: sid,
                    source_offset: fidelity.and_then(|f| f.string_source_offset(&module.sym, sym)),
                }
            }
            SymbolicStaticEntity::Type(cid) => {
                let &desc_sid =
                    class_desc_sids
                        .get(cid.index())
                        .ok_or(LowerError::UntraceableEntity {
                            func: func_id,
                            kind: EntityKind::StringId,
                            raw: cid.0,
                        })?;
                let ty = match class_prim_types.get(cid.index()).copied().flatten() {
                    Some(Type::Void) => {
                        return Err(LowerError::UnsupportedInstruction {
                            func: func_id,
                            message: "Type::Void is not a valid static bytecode type operand"
                                .to_string(),
                        });
                    }
                    Some(prim) => prim,
                    None => Type::Reference(desc_sid),
                };
                StaticEntityRef::Type {
                    ty,
                    descriptor: desc_sid,
                    source_offset: fidelity.and_then(|f| f.static_type_source_offset(cid)),
                }
            }
            SymbolicStaticEntity::Method(fid) => {
                let &midx =
                    func_to_method_idx
                        .get(fid.index())
                        .ok_or(LowerError::UntraceableEntity {
                            func: func_id,
                            kind: EntityKind::MethodId,
                            raw: fid.0,
                        })?;
                StaticEntityRef::Method(midx)
            }
            SymbolicStaticEntity::Field { class, field } => {
                let &fidx = field_to_field_idx
                    .get(class.index())
                    .and_then(|v| v.get(field.index()))
                    .ok_or(LowerError::UntraceableEntity {
                        func: func_id,
                        kind: EntityKind::MethodId,
                        raw: field.0,
                    })?;
                StaticEntityRef::Field(fidx)
            }
            SymbolicStaticEntity::OriginalLiteralArray(orig_idx) => {
                let lidx = resolve_orig_lit(materializer, orig_idx).ok_or(
                    LowerError::UntraceableEntity {
                        func: func_id,
                        kind: EntityKind::LiteralarrayId,
                        raw: orig_idx.0,
                    },
                )?;
                StaticEntityRef::LiteralArray(lidx)
            }
            SymbolicStaticEntity::LiteralArray(cid) => {
                let lidx =
                    materializer
                        .literal_array_idx(cid)
                        .ok_or(LowerError::UntraceableEntity {
                            func: func_id,
                            kind: EntityKind::LiteralarrayId,
                            raw: cid.0,
                        })?;
                StaticEntityRef::LiteralArray(lidx)
            }
            SymbolicStaticEntity::ByNameField { name, kind: rkind } => {
                let name_bytes =
                    module
                        .sym
                        .to_mutf8_bytes(name)
                        .ok_or(LowerError::UntraceableEntity {
                            func: func_id,
                            kind: EntityKind::StringId,
                            raw: name.0,
                        })?;
                let fidx = byname_table
                    .lookup_field(name_bytes.as_ref(), rkind)
                    .ok_or(LowerError::UntraceableEntity {
                        func: func_id,
                        kind: EntityKind::StringId,
                        raw: name.0,
                    })?;
                StaticEntityRef::Field(fidx)
            }
            SymbolicStaticEntity::ByNameMethod {
                name,
                arg_kinds,
                ret_kind,
            } => {
                let name_bytes =
                    module
                        .sym
                        .to_mutf8_bytes(name)
                        .ok_or(LowerError::UntraceableEntity {
                            func: func_id,
                            kind: EntityKind::StringId,
                            raw: name.0,
                        })?;
                let midx = byname_table
                    .lookup_method(name_bytes.as_ref(), &arg_kinds, ret_kind)
                    .ok_or(LowerError::UntraceableEntity {
                        func: func_id,
                        kind: EntityKind::MethodId,
                        raw: name.0,
                    })?;
                StaticEntityRef::Method(midx)
            }
        };
        entities.insert((kind, local_id), eref);
    }

    let try_blocks = resolve_static_try_blocks(&layout.try_blocks, class_desc_sids, func_id)?;

    Ok(MethodBody {
        num_vregs: layout.num_vregs,
        num_args: layout.num_args,
        code: MethodCode::Static(StaticMethodCode {
            storage: StaticCodeStorage::Decoded(layout.bytecodes),
            entities,
        }),
        entities: MethodEntities::new(),
        try_blocks,
        ic_size: None,
    })
}

fn materializer_intern_sym(
    module: &Module,
    materializer: &mut Materializer<'_, '_>,
    sym: Sym,
) -> Option<StringId> {
    materializer.intern_string_id(module, sym)
}

fn resolve_static_try_blocks(
    lowered: &[LoweredTryBlock],
    class_desc_sids: &[StringId],
    func_id: FuncId,
) -> Result<Vec<TryBlock>, LowerError> {
    let mut out = Vec::with_capacity(lowered.len());
    for tb in lowered {
        let mut catches = Vec::with_capacity(tb.catches.len());
        for c in &tb.catches {
            let type_class = match c.type_class {
                None => None,
                Some(cid) => {
                    let &sid =
                        class_desc_sids
                            .get(cid.index())
                            .ok_or(LowerError::UntraceableEntity {
                                func: func_id,
                                kind: EntityKind::StringId,
                                raw: cid.0,
                            })?;
                    Some(sid)
                }
            };
            catches.push(CatchBlock {
                type_class,
                handler: c.handler,
                len: c.len,
            });
        }
        out.push(TryBlock {
            start: tb.start,
            len: tb.len,
            catches,
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Read-only `lower_module_bodies` resolution helpers
// ---------------------------------------------------------------------------

fn build_readonly_class_types(
    module: &Module,
    file: &File,
    base_index: &BaseEntityIndex,
) -> Vec<Option<(Type, StringId)>> {
    module
        .classes
        .iter()
        .map(|cls| {
            let sid = base_index.string_id(module, &file.strings, cls.descriptor)?;
            let ty = primitive_pseudo_class_type(module, cls).unwrap_or(Type::Reference(sid));
            Some((ty, sid))
        })
        .collect()
}

fn build_readonly_func_map(module: &Module, file: &File) -> Vec<Option<StaticEntityRef>> {
    let file_method_count = file.all_methods().count();
    (0..module.functions.len())
        .map(|fi| {
            if fi < file_method_count {
                Some(StaticEntityRef::Method(MethodIdx(fi as u32)))
            } else {
                None
            }
        })
        .collect()
}

fn build_readonly_field_map(
    module: &Module,
    file: &File,
    base_index: &BaseEntityIndex,
) -> Vec<Vec<Option<StaticEntityRef>>> {
    let mut file_fields: HashMap<(StringId, StringId, Type, bool), FieldIdx> = HashMap::new();
    let mut running = 0u32;
    for (&cls_sid, cls) in &file.classes {
        for f in &cls.fields {
            let f_is_static = f.access_flags.contains(AccessFlags::STATIC);
            file_fields
                .entry((cls_sid, f.name, f.field_type, f_is_static))
                .or_insert(FieldIdx(running));
            running += 1;
        }
    }

    let class_sids: Vec<Option<StringId>> = module
        .classes
        .iter()
        .map(|c| base_index.string_id(module, &file.strings, c.descriptor))
        .collect();
    let class_prims: Vec<Option<Type>> = module
        .classes
        .iter()
        .map(|c| primitive_pseudo_class_type(module, c))
        .collect();

    module
        .classes
        .iter()
        .enumerate()
        .map(|(ci, cls)| {
            let Some(cls_sid) = class_sids[ci] else {
                return vec![None; cls.fields.len()];
            };
            cls.fields
                .iter()
                .map(|fd| {
                    let name_sid = base_index.string_id(module, &file.strings, fd.name)?;
                    let f_ty = readonly_ty_to_file(&fd.ty, &class_sids, &class_prims)?;
                    let is_static = fd.modifiers.contains(Modifiers::STATIC);
                    if let Some(&fidx) = file_fields.get(&(cls_sid, name_sid, f_ty, is_static)) {
                        Some(StaticEntityRef::Field(fidx))
                    } else {
                        Some(StaticEntityRef::ExternalField {
                            class: cls_sid,
                            name: name_sid,
                            field_type: f_ty,
                            is_static,
                            source_offset: 0,
                        })
                    }
                })
                .collect()
        })
        .collect()
}

fn readonly_ty_to_file(
    ty: &Ty,
    class_sids: &[Option<StringId>],
    class_prims: &[Option<Type>],
) -> Option<Type> {
    match ty {
        Ty::Static(StaticTy::U1) | Ty::DynPrim(erek_ir::DynPrim::Bool) => Some(Type::Bool),
        Ty::Static(StaticTy::I8) => Some(Type::I8),
        Ty::Static(StaticTy::U8) => Some(Type::U8),
        Ty::Static(StaticTy::I16) => Some(Type::I16),
        Ty::Static(StaticTy::U16) => Some(Type::U16),
        Ty::Static(StaticTy::I32) => Some(Type::I32),
        Ty::Static(StaticTy::U32) => Some(Type::U32),
        Ty::Static(StaticTy::I64) => Some(Type::I64),
        Ty::Static(StaticTy::U64) => Some(Type::U64),
        Ty::Static(StaticTy::F32) => Some(Type::F32),
        Ty::Static(StaticTy::F64) => Some(Type::F64),
        Ty::Static(StaticTy::Void) => Some(Type::Void),
        Ty::Static(StaticTy::Reference(cid)) => {
            if let Some(Some(prim)) = class_prims.get(cid.index()) {
                return Some(*prim);
            }
            let sid = (*class_sids.get(cid.index())?)?;
            Some(Type::Reference(sid))
        }
        _ => Some(Type::Tagged),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "read-only static body builder binds precomputed container entity tables without mutating File"
)]
fn build_readonly_static_body(
    module: &Module,
    base_file: &File,
    base_index: &BaseEntityIndex,
    class_info: &[Option<(Type, StringId)>],
    func_to_method: &[Option<StaticEntityRef>],
    field_to_field: &[Vec<Option<StaticEntityRef>>],
    byname: &ByNameTable,
    func_id: FuncId,
    layout: StaticLayoutResult,
) -> Result<MethodBody, LowerError> {
    let mut entities = StaticMethodEntities::with_capacity(layout.entities.len());
    for (kind, local_id, sym_ent) in layout.entities {
        let eref = match sym_ent {
            SymbolicStaticEntity::String(sym) => {
                let sid = base_index
                    .string_id(module, &base_file.strings, sym)
                    .ok_or(LowerError::UntraceableEntity {
                        func: func_id,
                        kind: EntityKind::StringId,
                        raw: sym.0,
                    })?;
                StaticEntityRef::string(sid)
            }
            SymbolicStaticEntity::Type(cid) => {
                let &(ty, desc_sid) = class_info.get(cid.index()).and_then(Option::as_ref).ok_or(
                    LowerError::UntraceableEntity {
                        func: func_id,
                        kind: EntityKind::StringId,
                        raw: cid.0,
                    },
                )?;
                if ty == Type::Void {
                    return Err(LowerError::UnsupportedInstruction {
                        func: func_id,
                        message: "Type::Void is not a valid static bytecode type operand"
                            .to_string(),
                    });
                }
                StaticEntityRef::ty(ty, desc_sid)
            }
            SymbolicStaticEntity::Method(fid) => {
                func_to_method.get(fid.index()).copied().flatten().ok_or(
                    LowerError::UntraceableEntity {
                        func: func_id,
                        kind: EntityKind::MethodId,
                        raw: fid.0,
                    },
                )?
            }
            SymbolicStaticEntity::Field { class, field } => field_to_field
                .get(class.index())
                .and_then(|v| v.get(field.index()))
                .copied()
                .flatten()
                .ok_or(LowerError::UntraceableEntity {
                    func: func_id,
                    kind: EntityKind::MethodId,
                    raw: field.0,
                })?,
            SymbolicStaticEntity::OriginalLiteralArray(orig_idx) => {
                StaticEntityRef::LiteralArray(orig_idx)
            }
            SymbolicStaticEntity::LiteralArray(cid) => {
                let lidx =
                    base_index
                        .literal_array_idx(cid)
                        .ok_or(LowerError::UntraceableEntity {
                            func: func_id,
                            kind: EntityKind::LiteralarrayId,
                            raw: cid.0,
                        })?;
                StaticEntityRef::LiteralArray(lidx)
            }
            SymbolicStaticEntity::ByNameField { name, kind: rkind } => {
                let name_bytes =
                    module
                        .sym
                        .to_mutf8_bytes(name)
                        .ok_or(LowerError::UntraceableEntity {
                            func: func_id,
                            kind: EntityKind::StringId,
                            raw: name.0,
                        })?;
                let fidx = byname.lookup_field(name_bytes.as_ref(), rkind).ok_or(
                    LowerError::UntraceableEntity {
                        func: func_id,
                        kind: EntityKind::StringId,
                        raw: name.0,
                    },
                )?;
                StaticEntityRef::Field(fidx)
            }
            SymbolicStaticEntity::ByNameMethod {
                name,
                arg_kinds,
                ret_kind,
            } => {
                let name_bytes =
                    module
                        .sym
                        .to_mutf8_bytes(name)
                        .ok_or(LowerError::UntraceableEntity {
                            func: func_id,
                            kind: EntityKind::StringId,
                            raw: name.0,
                        })?;
                let midx = byname
                    .lookup_method(name_bytes.as_ref(), &arg_kinds, ret_kind)
                    .ok_or(LowerError::UntraceableEntity {
                        func: func_id,
                        kind: EntityKind::MethodId,
                        raw: name.0,
                    })?;
                StaticEntityRef::Method(midx)
            }
        };
        entities.insert((kind, local_id), eref);
    }

    let mut try_blocks = Vec::with_capacity(layout.try_blocks.len());
    for tb in &layout.try_blocks {
        let mut catches = Vec::with_capacity(tb.catches.len());
        for c in &tb.catches {
            let type_class = match c.type_class {
                None => None,
                Some(cid) => {
                    let &(_, sid) = class_info.get(cid.index()).and_then(Option::as_ref).ok_or(
                        LowerError::UntraceableEntity {
                            func: func_id,
                            kind: EntityKind::StringId,
                            raw: cid.0,
                        },
                    )?;
                    Some(sid)
                }
            };
            catches.push(CatchBlock {
                type_class,
                handler: c.handler,
                len: c.len,
            });
        }
        try_blocks.push(TryBlock {
            start: tb.start,
            len: tb.len,
            catches,
        });
    }

    Ok(MethodBody {
        num_vregs: layout.num_vregs,
        num_args: layout.num_args,
        code: MethodCode::Static(StaticMethodCode {
            storage: StaticCodeStorage::Decoded(layout.bytecodes),
            entities,
        }),
        entities: MethodEntities::new(),
        try_blocks,
        ic_size: None,
    })
}

// ---------------------------------------------------------------------------
// Structural `ets.ldobj.name*` / `ets.stobj.name*` / `ets.call.name*` Lookup
// ---------------------------------------------------------------------------

#[inline]
const fn file_type_reg_kind(ty: &Type) -> Option<RegKind> {
    match ty {
        Type::Void => None,
        Type::Bool
        | Type::I8
        | Type::U8
        | Type::I16
        | Type::U16
        | Type::I32
        | Type::U32
        | Type::F32 => Some(RegKind::Bits32),
        Type::I64 | Type::U64 | Type::F64 => Some(RegKind::Bits64),
        Type::Reference(_) | Type::Tagged => Some(RegKind::Obj),
    }
}

#[inline]
const fn normalize_byname_kind(k: RegKind) -> RegKind {
    match k {
        RegKind::Bits32 => RegKind::Bits32,
        RegKind::Bits64 => RegKind::Bits64,
        RegKind::Obj | RegKind::Dyn => RegKind::Obj,
    }
}

struct ByNameMethodEntry {
    name_bytes: Box<[u8]>,
    arg_kinds: Box<[RegKind]>,
    ret_kind: Option<RegKind>,
    midx: MethodIdx,
    is_union_prop: bool,
}

type ByNameFieldKey = (Box<[u8]>, RegKind);

/// Deterministic structural member lookup table preferring `#stdlib.%%union_prop-*`
/// (and `L%%erek_byname;`) owners over ordinary classes (`N20`).
struct ByNameTable {
    fields: HashMap<ByNameFieldKey, FieldIdx>,
    methods: Vec<ByNameMethodEntry>,
}

impl ByNameTable {
    fn from_file(classes: &BTreeMap<StringId, Class>, strings: &StringPool) -> Self {
        let mut preferred_fields: Vec<(ByNameFieldKey, FieldIdx)> = Vec::new();
        let mut fallback_fields: Vec<(ByNameFieldKey, FieldIdx)> = Vec::new();
        let mut methods: Vec<ByNameMethodEntry> = Vec::new();

        let mut running_field = 0u32;
        let mut running_method = 0u32;

        for (&desc_sid, cls) in classes {
            let desc_bytes = strings.to_mutf8_bytes(desc_sid);
            let is_union_prop = desc_bytes.as_deref().is_some_and(|b| {
                b.windows(b"%%union_prop-".len())
                    .any(|w| w == b"%%union_prop-")
                    || b == BYNAME_FALLBACK_CLASS_DESC.as_bytes()
            });

            for f in &cls.fields {
                let fidx = FieldIdx(running_field);
                running_field += 1;
                if f.access_flags.contains(AccessFlags::STATIC) {
                    continue;
                }
                let Some(fkind) = file_type_reg_kind(&f.field_type) else {
                    continue;
                };
                let Some(nbytes) = strings.to_mutf8_bytes(f.name) else {
                    continue;
                };
                let key = (nbytes.into_owned().into_boxed_slice(), fkind);
                if is_union_prop {
                    preferred_fields.push((key, fidx));
                } else {
                    fallback_fields.push((key, fidx));
                }
            }

            for m in &cls.methods {
                let midx = MethodIdx(running_method);
                running_method += 1;
                if m.access_flags.contains(AccessFlags::STATIC) {
                    continue;
                }
                let Some(nbytes) = strings.to_mutf8_bytes(m.name) else {
                    continue;
                };
                let mut arg_kinds = Vec::with_capacity(m.arg_types.len());
                let mut valid_args = true;
                for at in &m.arg_types {
                    if let Some(ak) = file_type_reg_kind(at) {
                        arg_kinds.push(ak);
                    } else {
                        valid_args = false;
                        break;
                    }
                }
                if !valid_args {
                    continue;
                }
                let ret_kind = m.return_type.as_ref().and_then(file_type_reg_kind);
                methods.push(ByNameMethodEntry {
                    name_bytes: nbytes.into_owned().into_boxed_slice(),
                    arg_kinds: arg_kinds.into_boxed_slice(),
                    ret_kind,
                    midx,
                    is_union_prop,
                });
            }
        }

        let mut fields = HashMap::with_capacity(preferred_fields.len() + fallback_fields.len());
        for (k, fidx) in preferred_fields.into_iter().chain(fallback_fields) {
            fields.entry(k).or_insert(fidx);
        }

        Self { fields, methods }
    }

    fn lookup_field(&self, name_bytes: &[u8], kind: RegKind) -> Option<FieldIdx> {
        let nk = normalize_byname_kind(kind);
        self.fields
            .get(&(Box::<[u8]>::from(name_bytes), nk))
            .copied()
    }

    fn lookup_method(
        &self,
        name_bytes: &[u8],
        arg_kinds: &[RegKind],
        ret_kind: Option<RegKind>,
    ) -> Option<MethodIdx> {
        let norm_args: Vec<RegKind> = arg_kinds
            .iter()
            .copied()
            .map(normalize_byname_kind)
            .collect();
        let norm_ret = ret_kind.map(normalize_byname_kind);

        // Pass 1: exact `(name, arg_kinds, ret_kind)` on preferred `%%union_prop-` owners,
        // then on any owner.
        for prefer_union in [true, false] {
            for entry in &self.methods {
                if entry.is_union_prop == prefer_union
                    && entry.name_bytes.as_ref() == name_bytes
                    && entry.arg_kinds.as_ref() == norm_args.as_slice()
                    && entry.ret_kind == norm_ret
                {
                    return Some(entry.midx);
                }
            }
        }

        // Pass 2: if the IR call ignored a return value (`norm_ret == None`), match
        // any non-void return kind with identical `(name, arg_kinds)`.
        if norm_ret.is_none() {
            for prefer_union in [true, false] {
                for entry in &self.methods {
                    if entry.is_union_prop == prefer_union
                        && entry.name_bytes.as_ref() == name_bytes
                        && entry.arg_kinds.as_ref() == norm_args.as_slice()
                    {
                        return Some(entry.midx);
                    }
                }
            }
        }

        None
    }
}

fn ensure_byname_stubs_in_file(module: &Module, file: &mut File) -> Result<(), LowerError> {
    let mut needed_fields: Vec<(Sym, RegKind)> = Vec::new();
    let mut needed_methods: Vec<(Sym, Box<[RegKind]>, Option<RegKind>)> = Vec::new();

    for (fi, func) in module.functions.iter().enumerate() {
        if func.blocks.is_empty() {
            continue;
        }
        let has_byname = func.blocks.iter().any(|&bb| {
            module.block(bb).is_some_and(|blk| {
                blk.insts.iter().any(|&iid| {
                    module.inst(iid).is_some_and(|inst| {
                        matches!(
                            inst.op,
                            Op::EtsLoadByName { .. }
                                | Op::EtsStoreByName { .. }
                                | Op::EtsCallByName { .. }
                        )
                    })
                })
            })
        });
        if !has_byname {
            continue;
        }

        let func_id = FuncId::new(fi as u32);
        let reg_kinds = RegKindMap::compute(module, func_id);
        for &bb in &func.blocks {
            let Some(blk) = module.block(bb) else {
                continue;
            };
            for &iid in &blk.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::EtsLoadByName { field, .. } => {
                        let k = normalize_byname_kind(
                            inst.result.map_or(RegKind::Obj, |v| reg_kinds.of(v)),
                        );
                        if !needed_fields.contains(&(*field, k)) {
                            needed_fields.push((*field, k));
                        }
                    }
                    Op::EtsStoreByName { field, val, .. } => {
                        let k = normalize_byname_kind(reg_kinds.of(*val));
                        if !needed_fields.contains(&(*field, k)) {
                            needed_fields.push((*field, k));
                        }
                    }
                    Op::EtsCallByName { method, args, .. } => {
                        let ak: Box<[RegKind]> = args
                            .iter()
                            .map(|&a| normalize_byname_kind(reg_kinds.of(a)))
                            .collect();
                        let rk = inst.result.and_then(|v| {
                            let is_void = module
                                .value(v)
                                .is_some_and(|val| val.ty == Ty::Static(StaticTy::Void));
                            if is_void {
                                None
                            } else {
                                Some(normalize_byname_kind(reg_kinds.of(v)))
                            }
                        });
                        let key = (*method, ak, rk);
                        if !needed_methods.contains(&key) {
                            needed_methods.push(key);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    if needed_fields.is_empty() && needed_methods.is_empty() {
        return Ok(());
    }

    let existing = ByNameTable::from_file(&file.classes, &file.strings);
    let mut missing_fields: Vec<(Sym, RegKind)> = Vec::new();
    for (sym, k) in needed_fields {
        let bytes = module
            .sym
            .to_mutf8_bytes(sym)
            .ok_or(LowerError::UntraceableEntity {
                func: FuncId::new(0),
                kind: EntityKind::StringId,
                raw: sym.0,
            })?;
        if existing.lookup_field(bytes.as_ref(), k).is_none() {
            missing_fields.push((sym, k));
        }
    }

    let mut missing_methods: Vec<(Sym, Box<[RegKind]>, Option<RegKind>)> = Vec::new();
    for (sym, ak, rk) in needed_methods {
        let bytes = module
            .sym
            .to_mutf8_bytes(sym)
            .ok_or(LowerError::UntraceableEntity {
                func: FuncId::new(0),
                kind: EntityKind::StringId,
                raw: sym.0,
            })?;
        if existing.lookup_method(bytes.as_ref(), &ak, rk).is_none() {
            missing_methods.push((sym, ak, rk));
        }
    }

    if missing_fields.is_empty() && missing_methods.is_empty() {
        return Ok(());
    }

    let owner_sid = file.strings.get_or_intern(BYNAME_FALLBACK_CLASS_DESC);
    let obj_type = Type::Reference(file.strings.get_or_intern(STD_CORE_OBJECT_DESC));
    let kind_to_type = |k: RegKind| -> Type {
        match k {
            RegKind::Bits32 => Type::I32,
            RegKind::Bits64 => Type::I64,
            RegKind::Obj | RegKind::Dyn => obj_type,
        }
    };

    let mut new_fields = Vec::with_capacity(missing_fields.len());
    for (sym, k) in missing_fields {
        let name_sid = intern_sym(&module.sym, &mut file.strings, sym).ok_or(
            LowerError::UntraceableEntity {
                func: FuncId::new(0),
                kind: EntityKind::StringId,
                raw: sym.0,
            },
        )?;
        new_fields.push(Field {
            name: name_sid,
            offset: 0,
            field_type: kind_to_type(k),
            access_flags: AccessFlags::PUBLIC,
            is_external: true,
            initial_value: None,
            annotations: Annotations::default(),
        });
    }

    let mut new_methods = Vec::with_capacity(missing_methods.len());
    for (sym, ak, rk) in missing_methods {
        let name_sid = intern_sym(&module.sym, &mut file.strings, sym).ok_or(
            LowerError::UntraceableEntity {
                func: FuncId::new(0),
                kind: EntityKind::StringId,
                raw: sym.0,
            },
        )?;
        let arg_types: Vec<Type> = ak.iter().copied().map(kind_to_type).collect();
        let return_type = Some(rk.map_or(Type::Void, kind_to_type));
        new_methods.push(Method {
            name: name_sid,
            offset: 0,
            access_flags: AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
            function_kind: FileFunctionKind::None,
            source_lang: FileSourceLang::ArkTs,
            is_external: true,
            return_type,
            arg_types,
            body: None,
            annotations: Annotations::default(),
            param_annotations: ParamAnnotations::default(),
            debug: None,
        });
    }

    let cls = file.classes.entry(owner_sid).or_insert_with(|| Class {
        descriptor: owner_sid,
        name: owner_sid,
        access_flags: AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
        source_lang: FileSourceLang::ArkTs,
        source_file: None,
        is_external: true,
        super_class: None,
        interfaces: Vec::new(),
        methods: Vec::new(),
        fields: Vec::new(),
        annotations: Annotations::default(),
    });
    cls.fields.extend(new_fields);
    cls.methods.extend(new_methods);
    Ok(())
}
