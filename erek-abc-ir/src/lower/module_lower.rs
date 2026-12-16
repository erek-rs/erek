//! Whole-module lowering and pool-materializing file rewrite (#30, `#50`
//! `R3-D2`, `#57` `R3-H8`/`R3-H9`/`R3-M8`).
//!
//! Bridges the gap between pure IR transformations and encodable
//! [`erek_abc::File`] containers in two modes:
//!
//! 1. [`rewrite_file`] / [`rewrite_file_owned`]: lowers all functions of
//!    `module` onto an existing `base_file` (cloning or consuming by value),
//!    preserving untouched container metadata while materializing any newly
//!    introduced [`Sym`] strings, [`erek_ir::Const`] literal arrays, classes,
//!    helper functions, and reconstructed [`MethodDebugInfo`] records into the
//!    output [`File`] in bounded parallel batches (`#84`).
//! 2. [`lower_module`] / [`lower_module_with_options`]: standalone lowering
//!    from `&erek_ir::Module` + [`erek_abc::Version`] directly to a complete,
//!    encodable [`erek_abc::File`] with zero source `File` dependency and zero
//!    fabricated file offsets (`#50`, `#84`).

mod lossless;
mod materialize;
mod metadata;
#[cfg(test)]
mod tests;

pub use self::lossless::{lower_lossless, rewrite_lossless, rewrite_lossless_owned};
pub(crate) use self::lossless::{
    match_field_template, remap_renamed_class_sids_in_file, replay_or_rebuild_entity_annotations,
};

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

use erek_abc::isa::EntityKind;
use erek_abc::model::{
    Annotation, AnnotationElem, AnnotationValue, Annotations, ColumnEntry,
    ES_MODULE_RECORD_DESCRIPTOR, LineEntry, MODULE_RECORD_IDX_FIELD, MODULE_REQUEST_PHASE_FIELD,
    MethodDebugInfo, ParamAnnotations, ParamInfo, ResolvedMethodHandle, SCOPE_NAMES_FIELD,
};
use erek_abc::{
    AccessFlags, Class, EntityRef, Field, FieldIdx, FieldValue, File, FileType, LiteralArrayIdx,
    MethodIdx, SourceLang as FileSourceLang, StringId, StringPool, Type, Version,
};
use erek_ir::{
    ClassId, ConstId, ConstView, Dialect, ExportDecl, FrameAbi, FuncId, ImportDecl, Module,
    ModuleRecordId, ModuleRecordKind, ModuleRequest, Sym,
};
use rayon::prelude::*;

pub(crate) use self::materialize::Materializer;
pub(crate) use self::metadata::{
    build_annotations, file_annotations_match_ir, source_lang_to_file,
};
use self::metadata::{
    build_field_shell, build_method_shell, build_module_data, function_kind_to_file,
    is_external_class, method_access_flags, modifiers_to_access_flags, ty_to_file,
};
use crate::lower::layout::LayoutResult;
use crate::lower::method_body::BaseEntityIndex;
use crate::lower::{LowerError, LowerOptions, lower_function_with_options};

const SLOT_NUMBER_ANN_DESC: &str = "L_ESSlotNumberAnnotation;";
const SLOT_NUMBER_ELEM: &str = "SlotNumber";
const CALL_TYPE_ANN_DESC: &str = "L_ESCallTypeAnnotation;";
const CALL_TYPE_ELEM: &str = "callType";
const MAX_LOWER_BATCH_INSTS: usize = 65_536;
const MAX_LOWER_BATCH_FUNCS: usize = 512;

/// Rewrite a cloned `base_file` with lowered bodies from `module`,
/// materializing any IR-synthesized strings, literal arrays, classes, helper
/// functions, and reconstructed [`MethodDebugInfo`] tables into the returned
/// [`File`] (#30, `#50`, `#57`, `#84`).
///
/// Prefer [`rewrite_file_owned`] when the caller no longer needs `base_file`
/// after lowering, avoiding cloning pre-existing [`erek_abc::MethodBody`]
/// buffers.
///
/// Invalid/dangling entity IDs (`Sym` outside `module.sym`, `FuncId` outside
/// `module.functions`, `ConstId` outside `module.consts` or non-shape
/// constants in `LiteralarrayId` slots) fail loudly with
/// [`LowerError::UntraceableEntity`].
///
/// # Canonical Rewrite vs. Wire-Fidelity Rewrite
///
/// Canonical rewriting matches `base_file` literal arrays by strict
/// tag-exactness on canonical [`erek_ir::Const`] shapes and materializes new or
/// non-canonical literal shapes from [`erek_ir::ConstPool`]. Callers that need
/// to preserve non-canonical wire literal tags (`Integer8`, `BuiltinTypeIndex`,
/// `EtsImplements`, `LiteralBufferIndex`, `AsyncMethod`), per-instruction
/// duplicate literal-array slots, or multi-bucket annotation scalar widths
/// should lift with [`crate::lift_lossless`] and lower with
/// [`crate::rewrite_lossless`], [`crate::rewrite_lossless_owned`], or
/// [`crate::lower_lossless`].
pub fn rewrite_file(
    module: &Module,
    base_file: &File,
    options: LowerOptions,
) -> Result<File, LowerError> {
    if module.dialect == Dialect::StaticArkTS {
        crate::lower::static_lower::container::validate_static_rewrite_preflight(
            module, base_file,
        )?;
    } else {
        validate_dynamic_rewrite_preflight(module, base_file)?;
    }
    rewrite_file_owned(module, base_file.clone(), options)
}

/// Streaming, by-value counterpart of [`rewrite_file`] (`#84` Part 1b):
/// consumes `base_file`, drops replaced [`erek_abc::MethodBody`] buffers
/// before lowering, and lowers + relocates functions in bounded parallel
/// batches with zero duplicate bytecode vector clones.
///
/// Like [`rewrite_file`], canonical entity matching uses strict tag-exactness on
/// canonical [`erek_ir::Const`] shapes; callers requiring wire-tag preservation
/// (`Integer8`, `BuiltinTypeIndex`, `EtsImplements`, `LiteralBufferIndex`,
/// `AsyncMethod`) should use [`crate::lift_lossless`] with
/// [`crate::rewrite_lossless_owned`] or [`crate::lower_lossless`].
pub fn rewrite_file_owned(
    module: &Module,
    base_file: File,
    options: LowerOptions,
) -> Result<File, LowerError> {
    if module.dialect == Dialect::StaticArkTS {
        return crate::lower::static_lower::container::rewrite_static_file_owned(
            module, base_file, options,
        );
    }
    validate_dynamic_rewrite_preflight(module, &base_file)?;
    let standalone_esm = validate_and_resolve_standalone_es_module(module)?;
    let mut out = base_file;
    // Index `out`'s original strings (`HashTable<u32>`), `source_offset`
    // provenance, method count, and literal arrays BEFORE mutating `out` or
    // clearing replaced method bodies.
    let base_index = BaseEntityIndex::from_file(module, &out);

    // Map existing methods and fields in `all_methods()` / `all_fields()` order,
    // immediately freeing `m.body` on every method that `module` will replace
    // with a lowered body (`#84`).
    let mut base_method_locs: Vec<(StringId, usize)> = Vec::new();
    let mut base_method_had_body: Vec<bool> = Vec::new();
    let mut base_field_locs: Vec<(StringId, usize)> = Vec::new();
    for (&desc_sid, cls) in &mut out.classes {
        for (mi, m) in cls.methods.iter_mut().enumerate() {
            let fi = base_method_locs.len();
            base_method_locs.push((desc_sid, mi));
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
            base_field_locs.push((desc_sid, fi));
        }
    }

    // Intern all `module.classes` descriptors first so synthesized `super_class`
    // and `interfaces` resolve regardless of `ClassId` order.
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

    // Ensure every class in `module.classes` exists in `out.classes` and
    // materialize synthesized classes' fields, `scope_names`, and `es_module`.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum FieldSlotKind {
        Base,
        SynthFirst,
        DuplicateSynth,
    }
    type FieldSlotMap = HashMap<(StringId, Type), usize>;

    let mut is_synth_class: Vec<bool> = Vec::with_capacity(module.classes.len());
    let mut field_slots: Vec<Vec<(StringId, usize)>> = Vec::with_capacity(module.classes.len());
    let mut field_slot_kinds: Vec<Vec<FieldSlotKind>> = Vec::with_capacity(module.classes.len());
    let mut deferred_lit_field_slots: Vec<(StringId, usize, ConstId)> = Vec::new();
    let mut class_field_indices: HashMap<StringId, (FieldSlotMap, usize)> = HashMap::new();

    for (ci, cls_data) in module.classes.iter().enumerate() {
        let cid = ClassId::new(ci as u32);
        let desc_sid = class_desc_sids[ci];
        let is_new_cls = !out.classes.contains_key(&desc_sid);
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

        let mut cls_field_slots = Vec::with_capacity(cls_data.fields.len());
        let mut cls_slot_kinds = Vec::with_capacity(cls_data.fields.len());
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
            for fdata in &cls_data.fields {
                let f_sid = intern_sym(&module.sym, &mut out.strings, fdata.name).ok_or(
                    LowerError::UntraceableEntity {
                        func: FuncId::new(0),
                        kind: EntityKind::StringId,
                        raw: fdata.name.0,
                    },
                )?;
                let f_key = (f_sid, ty_to_file(&fdata.ty, &class_desc_sids));
                let lit_iv = match fdata.initial_value {
                    Some(iv_cid) => {
                        let iv_const =
                            module
                                .consts
                                .get(iv_cid)
                                .ok_or(LowerError::UntraceableEntity {
                                    func: FuncId::new(0),
                                    kind: EntityKind::LiteralarrayId,
                                    raw: iv_cid.0,
                                })?;
                        is_literal_array_field_const(iv_const).then_some(iv_cid)
                    }
                    None => None,
                };
                if let Some(&pos) = field_map.get(&f_key) {
                    let File {
                        strings, classes, ..
                    } = &mut out;
                    if let Some(cls) = classes.get_mut(&desc_sid)
                        && let Some(existing_field) = cls.fields.get_mut(pos)
                    {
                        let is_array_ref =
                            is_array_ref_field_type(existing_field.field_type, strings);
                        if let Some(iv_cid) = fdata.initial_value
                            && lit_iv.is_some() != is_array_ref
                        {
                            return Err(LowerError::UntraceableEntity {
                                func: FuncId::new(0),
                                kind: EntityKind::LiteralarrayId,
                                raw: iv_cid.0,
                            });
                        }
                        // Non-array existing base fields intentionally retain their wire
                        // `FieldValue` (`ModuleData`, `ModuleRequestPhase`, `Type::U32`
                        // `scopeNames`/`typeSummaryOffset`, and scalar/string provenance)
                        // untouched during container-preserving rewrite; only array-ranked
                        // `Type::Reference` (`[`-prefixed) fields sync mutations or clear to `None`.
                        if pos < base_field_count {
                            if let Some(iv_cid) = lit_iv {
                                let already_matches = match existing_field.initial_value {
                                    Some(FieldValue::LiteralArrayRef {
                                        index: existing_idx,
                                        ..
                                    }) => {
                                        base_index.literal_array_matches_const(existing_idx, iv_cid)
                                    }
                                    _ => false,
                                };
                                if !already_matches {
                                    deferred_lit_field_slots.push((desc_sid, pos, iv_cid));
                                }
                            } else if fdata.initial_value.is_none()
                                && is_array_ref
                                && matches!(
                                    existing_field.initial_value,
                                    Some(FieldValue::LiteralArrayRef { .. })
                                )
                            {
                                existing_field.initial_value = None;
                            }
                        }
                    }
                    cls_field_slots.push((desc_sid, pos));
                    cls_slot_kinds.push(if pos < base_field_count {
                        FieldSlotKind::Base
                    } else {
                        FieldSlotKind::DuplicateSynth
                    });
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
                    let cls = out.classes.get_mut(&desc_sid).expect("inserted above");
                    let pos = cls.fields.len();
                    cls.fields.push(shell);
                    field_map.insert(f_key, pos);
                    if let Some(iv_cid) = lit_iv {
                        deferred_lit_field_slots.push((desc_sid, pos, iv_cid));
                    }
                    cls_field_slots.push((desc_sid, pos));
                    cls_slot_kinds.push(FieldSlotKind::SynthFirst);
                }
            }
        }
        field_slots.push(cls_field_slots);
        field_slot_kinds.push(cls_slot_kinds);

        if is_new_cls {
            if let Some(sn_cid) = cls_data.scope_names {
                let sn_name = out.strings.get_or_intern(SCOPE_NAMES_FIELD);
                let cls = out.classes.get_mut(&desc_sid).expect("inserted above");
                let slot_idx = cls.fields.len();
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
                    field_map.entry((sn_name, Type::U32)).or_insert(slot_idx);
                }
                deferred_lit_field_slots.push((desc_sid, slot_idx, sn_cid));
            }
            if let Some(es_mod) = module.class_es_module(cid) {
                let (md, phase_opt) = build_module_data(
                    &module.sym,
                    &mut out.strings,
                    &es_mod.imports,
                    &es_mod.exports,
                    &es_mod.module_requests,
                )?;
                let mr_name = out.strings.get_or_intern(MODULE_RECORD_IDX_FIELD);
                let pname_opt = phase_opt
                    .as_ref()
                    .map(|_| out.strings.get_or_intern(MODULE_REQUEST_PHASE_FIELD));
                let cls = out.classes.get_mut(&desc_sid).expect("inserted above");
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
    }

    // Synthesize standalone `_ESModuleRecord` if `module` carries top-level ES
    // module declarations (or a single unowned `ModuleRecordKind::Esm` record)
    // and `out` has no existing standalone `FieldValue::ModuleData` carrier.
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
            for (ci, cls_data) in module.classes.iter().enumerate() {
                let desc_sid = class_desc_sids[ci];
                if (cls_data.role.is_global() || out.strings.as_str(desc_sid) == Some("L_GLOBAL;"))
                    && let Some(cls) = out.classes.get_mut(&desc_sid)
                {
                    cls.access_flags |= AccessFlags::PUBLIC;
                }
            }
            let (md, phase_opt) = build_module_data(
                &module.sym,
                &mut out.strings,
                esm.imports,
                esm.exports,
                esm.requests,
            )?;
            let rec_desc = out.strings.get_or_intern(ES_MODULE_RECORD_DESCRIPTOR);
            let field_name = out.strings.get_or_intern("moduleRecordIdx");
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

    // Place every `FuncId` into `out.classes`, recording `(class_desc_sid, mi)`.
    let mut func_slots: Vec<(StringId, usize)> = Vec::with_capacity(module.functions.len());
    for (fi, func_data) in module.functions.iter().enumerate() {
        if let Some(&(desc_sid, mi)) = base_method_locs.get(fi) {
            let want_ext =
                func_data.is_external || func_data.modifiers.contains(erek_ir::Modifiers::EXTERNAL);
            if want_ext && func_data.blocks.is_empty() {
                if let Some(cls) = out.classes.get_mut(&desc_sid)
                    && let Some(m) = cls.methods.get_mut(mi)
                {
                    m.is_external = true;
                    m.body = None;
                }
            } else if !want_ext && !func_data.blocks.is_empty() {
                let new_flags = method_access_flags(func_data);
                let new_fkind = function_kind_to_file(func_data.kind, func_data.modifiers);
                if let Some(cls) = out.classes.get_mut(&desc_sid) {
                    if cls.is_external {
                        cls.is_external = false;
                    }
                    if let Some(m) = cls.methods.get_mut(mi)
                        && m.is_external
                    {
                        m.is_external = false;
                        m.access_flags = new_flags;
                        m.function_kind = new_fkind;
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

    // Ensure `_ESSlotNumberAnnotation` / `_ESCallTypeAnnotation` class records
    // BEFORE running `Materializer` so `out.strings` `StringId` order and
    // `out.classes` match verbatim. Both annotation class records carry zero
    // methods and zero fields, so `func_to_method_idx` / `field_to_field_idx`
    // and existing entity remapping can run immediately before checking
    // post-mutation method annotations (`#148` `B1`).
    let need_slot_ann_record = crate::lower::isel::module_emits_any_ic(module);
    let slot_ann_sids = if need_slot_ann_record {
        Some(ensure_slot_number_ann_record(&mut out))
    } else if let Some(desc_sid) = out.strings.get(SLOT_NUMBER_ANN_DESC) {
        let elem_sid = out.strings.get_or_intern(SLOT_NUMBER_ELEM);
        Some((desc_sid, elem_sid))
    } else {
        None
    };

    // Compute exact `FuncId -> MethodIdx` and `(ClassId, FieldId) -> FieldIdx`
    // over `out.classes` (`BTreeMap` order) and remap any pre-existing
    // `MethodIdx` / `FieldIdx` handles (including `param_annotations`) if
    // synthesized classes, fields, or methods shifted dense indices.
    let func_to_method_idx = compute_func_method_indices(&out.classes, &func_slots);
    let field_to_field_idx = compute_field_indices(&out.classes, &field_slots);
    remap_existing_method_indices(&mut out, base_method_locs.len(), &func_to_method_idx);
    remap_existing_field_indices(&mut out, &base_field_locs);

    let should_rebuild_m_anns: Vec<bool> = module
        .functions
        .iter()
        .enumerate()
        .map(|(fi, func_data)| {
            let is_synth_fn = fi >= base_method_locs.len();
            if is_synth_fn {
                !func_data.annotations.is_empty()
            } else {
                let (desc_sid, mi) = func_slots[fi];
                out.classes
                    .get(&desc_sid)
                    .and_then(|c| c.methods.get(mi))
                    .is_some_and(|m| {
                        !file_annotations_match_ir(
                            module,
                            &out.strings,
                            &out.literal_arrays,
                            &class_desc_sids,
                            &func_to_method_idx,
                            &field_to_field_idx,
                            &m.annotations,
                            &func_data.annotations,
                        )
                    })
            }
        })
        .collect();

    // Phase A: Lower functions in bounded Rayon batches, relocating bytecodes
    // in-place and attaching `MethodBody`s directly onto `out.classes` while
    // retaining only compact `PreparedDebugTables` and `ic_size` for Phase B.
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
            let lowered_batch = lower_batch_parallel(module, batch.clone(), options);
            for (offset, item_res) in lowered_batch.into_iter().enumerate() {
                let fi = batch.start + offset;
                if let Some((layout, dbg_tables)) = item_res? {
                    let func_id = FuncId::new(fi as u32);
                    let body = materializer.build_method_body_owned(func_id, layout)?;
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
    debug_assert_eq!(
        need_slot_ann_record,
        body_ic_sizes.iter().flatten().any(|&ic| ic > 0),
        "module_emits_any_ic disagreed with lowered LayoutResult::ic_size > 0"
    );

    for (desc_sid, f_idx, lit_idx) in resolved_lit_fields {
        if let Some(cls) = out.classes.get_mut(&desc_sid)
            && let Some(field) = cls.fields.get_mut(f_idx)
        {
            field.initial_value = Some(FieldValue::literal_array_ref(lit_idx));
        }
    }

    // Populate annotations on synthesized or mutated/cleared classes, fields,
    // and methods with a single shared `Materializer`, then synchronize
    // `_ESSlotNumberAnnotation` and `_ESCallTypeAnnotation`.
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
                let (f_desc, f_pos) = field_slots[ci][fi];
                let should_rebuild_field_anns = match field_slot_kinds[ci][fi] {
                    FieldSlotKind::SynthFirst => !fdata.annotations.is_empty(),
                    FieldSlotKind::DuplicateSynth => !fdata.annotations.is_empty(),
                    FieldSlotKind::Base => classes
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
                if should_rebuild_field_anns {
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

        // Phase B: Intern method annotations & debug strings in exact `0..N` order
        // and synchronize `_ESSlotNumberAnnotation` / `_ESCallTypeAnnotation`.
        let mut call_type_ann_sids: Option<(StringId, StringId)> = None;
        for (fi, func_data) in module.functions.iter().enumerate() {
            let (desc_sid, mi) = func_slots[fi];
            let is_synth_fn = fi >= base_method_locs.len();
            let had_layout = body_ic_sizes[fi].is_some();
            let became_bodyless = base_method_had_body.get(fi).copied().unwrap_or(false)
                && func_data.blocks.is_empty()
                && func_data.is_bodyless();
            let synth_m_anns = if should_rebuild_m_anns[fi] {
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
                if let Some(m_anns) = synth_m_anns {
                    m.annotations = m_anns;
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

/// Standalone whole-module lowering with default [`LowerOptions`] (#30):
/// lowers `module` directly into a complete, encodable [`File`] at `version`
/// without requiring an original source `File`.
///
/// # Bodyless Method Representability (`Dialect::DynamicEcma` vs. `Dialect::StaticArkTS`)
///
/// - **`Dialect::StaticArkTS`** (`FileType::Static`): bodyless (`blocks.is_empty()`)
///   declarations may carry [`erek_ir::Modifiers::ABSTRACT`],
///   [`erek_ir::Modifiers::NATIVE`], or external linkage (`is_external = true` /
///   [`erek_ir::Modifiers::EXTERNAL`]).
/// - **`Dialect::DynamicEcma`** (`FileType::Dynamic`): dynamic `libpandafile`
///   reserves `MethodItem::access_flags[8..15]` (`0xFF00`) for the 8-bit
///   `FunctionKind`, so non-external [`erek_ir::Modifiers::ABSTRACT`] or
///   [`erek_ir::Modifiers::NATIVE`] bodyless declarations have no wire
///   `MethodItem` representation and return
///   [`LowerError::UnsupportedInstruction`]; dynamic bodyless declarations must
///   be external (`is_external = true` or [`erek_ir::Modifiers::EXTERNAL`],
///   encoded as `ForeignMethodItem`). Non-bodyless empty functions
///   (`blocks.is_empty() && !is_bodyless()`) return [`LowerError::EmptyFunction`].
pub fn lower_module(module: &Module, version: Version) -> Result<File, LowerError> {
    lower_module_with_options(module, version, LowerOptions::default())
}

/// Standalone whole-module lowering with explicit [`LowerOptions`] (#30, `#50`,
/// `#57`, `#84`).
///
/// Enforces the same dynamic vs. static bodyless declaration contract as
/// [`lower_module`].
pub fn lower_module_with_options(
    module: &Module,
    version: Version,
    options: LowerOptions,
) -> Result<File, LowerError> {
    if module.dialect == Dialect::StaticArkTS {
        return crate::lower::static_lower::container::lower_static_module_with_options(
            module, version, options,
        );
    }
    crate::lower::reject_static_dialect_module(module)?;
    if erek_abc::Dialect::is_static_version(version) {
        return Err(LowerError::UnsupportedInstruction {
            func: FuncId::new(0),
            message: format!("static .abc version {version} has no dynamic lowering target"),
        });
    }
    validate_dynamic_bodyless_functions(module, None)?;
    let standalone_esm = validate_and_resolve_standalone_es_module(module)?;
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

    // 2. Build skeleton classes and fields (tracking `(desc_sid, field_idx_in_cls)`
    //    for every IR `(ClassId, FieldId)` and deferred literal-array field /
    //    `scope_names` slot).
    let mut field_slots: Vec<Vec<(StringId, usize)>> = Vec::with_capacity(module.classes.len());
    let mut deferred_lit_field_slots: Vec<(StringId, usize, ConstId)> = Vec::new();

    for (ci, cls_data) in module.classes.iter().enumerate() {
        let cid = ClassId::new(ci as u32);
        let desc_sid = class_desc_sids[ci];
        let name_sid =
            intern_sym(&module.sym, &mut file.strings, cls_data.name).unwrap_or(desc_sid);
        let is_external = is_external_class(cid, cls_data, module);
        let mut flags = modifiers_to_access_flags(cls_data.modifiers);
        if (cls_data.role.is_global() || file.strings.as_str(desc_sid) == Some("L_GLOBAL;"))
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
            let lit_iv = match fdata.initial_value {
                Some(iv_cid) => {
                    let iv_const =
                        module
                            .consts
                            .get(iv_cid)
                            .ok_or(LowerError::UntraceableEntity {
                                func: FuncId::new(0),
                                kind: EntityKind::LiteralarrayId,
                                raw: iv_cid.0,
                            })?;
                    is_literal_array_field_const(iv_const).then_some(iv_cid)
                }
                None => None,
            };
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
                deferred_lit_field_slots.push((desc_sid, base_field_idx + fi, iv_cid));
            }
            fields.push(shell);
            cls_field_slots.push((desc_sid, base_field_idx + fi));
        }
        field_slots.push(cls_field_slots);

        if let Some(sn_cid) = cls_data.scope_names {
            let sn_name = file.strings.get_or_intern(SCOPE_NAMES_FIELD);
            let slot_idx = base_field_idx + fields.len();
            fields.push(Field {
                name: sn_name,
                offset: 0,
                field_type: Type::U32,
                access_flags: AccessFlags::STATIC,
                is_external: false,
                initial_value: None,
                annotations: Annotations::default(),
            });
            deferred_lit_field_slots.push((desc_sid, slot_idx, sn_cid));
        }
        if let Some(es_mod) = module.class_es_module(cid) {
            let (md, phase_opt) = build_module_data(
                &module.sym,
                &mut file.strings,
                &es_mod.imports,
                &es_mod.exports,
                &es_mod.module_requests,
            )?;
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

        if let Some(existing) = file.classes.get_mut(&desc_sid) {
            existing.fields.extend(fields);
        } else {
            file.classes.insert(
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
                    fields,
                    annotations: Annotations::default(),
                },
            );
        }
    }

    // 3. Top-level standalone ES module record (`Module.imports` / `exports` /
    //    `module_requests`, or a single unowned `ModuleRecordKind::Esm` record).
    if let Some(esm) = standalone_esm {
        let (md, phase_opt) = build_module_data(
            &module.sym,
            &mut file.strings,
            esm.imports,
            esm.exports,
            esm.requests,
        )?;
        let rec_desc = file.strings.get_or_intern(ES_MODULE_RECORD_DESCRIPTOR);
        let field_name = file.strings.get_or_intern("moduleRecordIdx");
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

    // 4. Place method shells into `file.classes` so `FuncId -> MethodIdx` and
    //    `(ClassId, FieldId) -> FieldIdx` match `file.all_methods()` /
    //    `file.all_fields()` (`BTreeMap` order) with 100% precision.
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
        let owner_lang = module
            .class(func_data.class_id)
            .map_or(FileSourceLang::EcmaScript, |c| {
                source_lang_to_file(c.source_lang)
            });
        let method = build_method_shell(
            module,
            func_data,
            None,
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

    // 5. Lower functions in bounded Rayon batches, relocating bytecodes in-place
    //    and attaching `MethodBody` + `PreparedDebugTables` directly onto
    //    `file.classes` without holding all `LayoutResult`s + `MethodBody`s at once.
    let mut body_ic_sizes: Vec<Option<u32>> = vec![None; module.functions.len()];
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
            false,
        );
        for batch in build_lower_batches(module) {
            let lowered_batch = lower_batch_parallel(module, batch.clone(), options);
            for (offset, item_res) in lowered_batch.into_iter().enumerate() {
                let fi = batch.start + offset;
                if let Some((layout, dbg_tables)) = item_res? {
                    let func_id = FuncId::new(fi as u32);
                    let body = materializer.build_method_body_owned(func_id, layout)?;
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

    // 6. Populate class, field, and method annotations + sync `SlotNumber` /
    //    `callType` using a single shared `Materializer`.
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
            let desc_sid = class_desc_sids[ci];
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
            for (fi, fdata) in cls_data.fields.iter().enumerate() {
                let f_anns = build_annotations(
                    module,
                    &fdata.annotations,
                    &class_desc_sids,
                    &func_to_method_idx,
                    &field_to_field_idx,
                    &mut mat,
                )?;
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
                && let Some(method) = cls.methods.get_mut(mi)
            {
                method.annotations = m_anns;
                if let Some(ic) = body_ic_sizes[fi] {
                    sync_method_slot_annotation(
                        &mut method.annotations,
                        mat.strings(),
                        slot_ann_sids,
                        ic,
                    );
                } else if func_data.blocks.is_empty() && func_data.is_bodyless() {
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

/// Reconstruct [`MethodDebugInfo`] for `func_data` from its IR [`erek_ir::DebugData`]
/// and post-layout instruction PCs (`#57` `R3-H8`).
///
/// - Returns `None` when `func_data.debug` is `None`.
/// - Maps `DebugData::line_table` and `DebugData::column_table` `InstId`s
///   through `LayoutResult::inst_pcs` (falling back to `Inst.loc` when the
///   explicit table is empty), sorting by bytecode index and deduplicating
///   same-PC and consecutive-identical-line/column entries.
/// - Clears `local_vars` (`Vec::new()`) because register numbers and scope PCs
///   are invalidated by SSA + register allocation + block layout.
pub(crate) fn rebuild_method_debug(
    module: &Module,
    func_data: &erek_ir::FunctionData,
    layout: Option<&LayoutResult>,
    strings: &mut StringPool,
) -> Option<MethodDebugInfo> {
    let tables = prepare_debug_tables(module, func_data, layout);
    finalize_method_debug(module, func_data, tables, strings)
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

struct PreparedDebugTables {
    line_table: Vec<LineEntry>,
    column_table: Vec<ColumnEntry>,
}

fn prepare_debug_tables(
    module: &Module,
    func_data: &erek_ir::FunctionData,
    layout: Option<&LayoutResult>,
) -> Option<PreparedDebugTables> {
    let dbg = func_data.debug.as_ref()?;
    let lay = layout?;

    let mut line_table: Vec<LineEntry> = Vec::new();
    let mut column_table: Vec<ColumnEntry> = Vec::new();

    if !dbg.line_table.is_empty() {
        for e in &dbg.line_table {
            if let Some(&pc) = lay.inst_pcs.get(&e.inst) {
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
                        (module.inst(iid).and_then(|i| i.loc), lay.inst_pcs.get(&iid))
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
            if let Some(&pc) = lay.inst_pcs.get(&e.inst) {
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
                        lay.inst_pcs.get(&iid),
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

    Some(PreparedDebugTables {
        line_table,
        column_table,
    })
}

fn finalize_method_debug(
    module: &Module,
    func_data: &erek_ir::FunctionData,
    tables: Option<PreparedDebugTables>,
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

/// Partition `0..module.functions.len()` into contiguous batches bounded by
/// `MAX_LOWER_BATCH_FUNCS` and `MAX_LOWER_BATCH_INSTS` (`#84`).
pub(crate) fn build_lower_batches(module: &Module) -> Vec<Range<usize>> {
    let total = module.functions.len();
    if total == 0 {
        return Vec::new();
    }
    let mut batches: Vec<Range<usize>> = Vec::new();
    let mut start = 0usize;
    let mut batch_insts = 0usize;

    for (fi, func) in module.functions.iter().enumerate() {
        let fn_insts: usize = func
            .blocks
            .iter()
            .filter_map(|&bb| module.block(bb))
            .map(|b| b.insts.len())
            .sum();
        if fi > start
            && (fi - start >= MAX_LOWER_BATCH_FUNCS
                || batch_insts.saturating_add(fn_insts) > MAX_LOWER_BATCH_INSTS)
        {
            batches.push(start..fi);
            start = fi;
            batch_insts = 0;
        }
        batch_insts = batch_insts.saturating_add(fn_insts);
    }
    batches.push(start..total);
    batches
}

type LoweredBatchItem = Result<Option<(LayoutResult, Option<PreparedDebugTables>)>, LowerError>;

fn lower_batch_parallel(
    module: &Module,
    batch: Range<usize>,
    options: LowerOptions,
) -> Vec<LoweredBatchItem> {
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
            let layout = lower_function_with_options(module, func_id, options)?;
            let dbg_tables = prepare_debug_tables(module, func, Some(&layout));
            Ok(Some((layout, dbg_tables)))
        })
        .collect()
}

pub(crate) fn compute_func_method_indices(
    classes: &BTreeMap<StringId, Class>,
    func_slots: &[(StringId, usize)],
) -> Vec<MethodIdx> {
    let mut class_base: HashMap<StringId, u32> = HashMap::with_capacity(classes.len());
    let mut running = 0u32;
    for (&sid, cls) in classes {
        class_base.insert(sid, running);
        running += cls.methods.len() as u32;
    }
    func_slots
        .iter()
        .map(|&(sid, mi)| MethodIdx(class_base[&sid] + mi as u32))
        .collect()
}

pub(crate) fn compute_field_indices(
    classes: &BTreeMap<StringId, Class>,
    field_slots: &[Vec<(StringId, usize)>],
) -> Vec<Vec<FieldIdx>> {
    let mut class_base: HashMap<StringId, u32> = HashMap::with_capacity(classes.len());
    let mut running = 0u32;
    for (&sid, cls) in classes {
        class_base.insert(sid, running);
        running += cls.fields.len() as u32;
    }
    field_slots
        .iter()
        .map(|slots| {
            slots
                .iter()
                .map(|&(sid, fi)| FieldIdx(class_base[&sid] + fi as u32))
                .collect()
        })
        .collect()
}

pub(crate) fn remap_existing_method_indices(
    file: &mut File,
    base_method_count: usize,
    func_to_method_idx: &[MethodIdx],
) {
    let any_shifted = (0..base_method_count)
        .any(|old| func_to_method_idx.get(old).copied() != Some(MethodIdx(old as u32)));
    if !any_shifted {
        return;
    }
    let remap = |midx: &mut MethodIdx| {
        if let Some(&new_midx) = func_to_method_idx.get(midx.index()) {
            *midx = new_midx;
        }
    };
    for la in &mut file.literal_arrays {
        for v in &mut la.values {
            if let Some(midx) = v.method_idx_mut() {
                remap(midx);
            }
        }
    }
    for cls in file.classes.values_mut() {
        remap_annotations_methods(&mut cls.annotations, &remap);
        for f in &mut cls.fields {
            remap_annotations_methods(&mut f.annotations, &remap);
        }
        for m in &mut cls.methods {
            remap_annotations_methods(&mut m.annotations, &remap);
            remap_param_annotations_methods(&mut m.param_annotations, &remap);
            if let Some(body) = &mut m.body {
                for entity in body.entities.values_mut() {
                    if let EntityRef::Method(midx) = entity {
                        remap(midx);
                    }
                }
                if let erek_abc::MethodCode::Static(smc) = &mut body.code {
                    for entity in smc.entities.values_mut() {
                        if let erek_abc::StaticEntityRef::Method(midx) = entity {
                            remap(midx);
                        }
                    }
                }
            }
        }
    }
}

pub(crate) fn remap_existing_field_indices(file: &mut File, base_field_locs: &[(StringId, usize)]) {
    if base_field_locs.is_empty() {
        return;
    }
    let mut class_base: HashMap<StringId, u32> = HashMap::with_capacity(file.classes.len());
    let mut running = 0u32;
    for (&sid, cls) in &file.classes {
        class_base.insert(sid, running);
        running += cls.fields.len() as u32;
    }
    let new_indices: Vec<FieldIdx> = base_field_locs
        .iter()
        .map(|&(sid, fi)| FieldIdx(class_base[&sid] + fi as u32))
        .collect();
    let any_shifted = new_indices
        .iter()
        .enumerate()
        .any(|(old, &new_fidx)| new_fidx != FieldIdx(old as u32));
    if !any_shifted {
        return;
    }
    let remap_f = |fidx: &mut FieldIdx| {
        if let Some(&new_fidx) = new_indices.get(fidx.index()) {
            *fidx = new_fidx;
        }
    };
    for cls in file.classes.values_mut() {
        remap_annotations_fields(&mut cls.annotations, &remap_f);
        for f in &mut cls.fields {
            remap_annotations_fields(&mut f.annotations, &remap_f);
        }
        for m in &mut cls.methods {
            remap_annotations_fields(&mut m.annotations, &remap_f);
            for bucket in [
                &mut m.param_annotations.compile_time,
                &mut m.param_annotations.runtime,
            ] {
                for param_anns in bucket {
                    for ann in param_anns {
                        remap_ann_slice_fields(&mut ann.elements, &remap_f);
                    }
                }
            }
            if let Some(body) = &mut m.body
                && let erek_abc::MethodCode::Static(smc) = &mut body.code
            {
                for entity in smc.entities.values_mut() {
                    if let erek_abc::StaticEntityRef::Field(fidx) = entity {
                        remap_f(fidx);
                    }
                }
            }
        }
    }
}

fn remap_param_annotations_methods(pa: &mut ParamAnnotations, remap: &impl Fn(&mut MethodIdx)) {
    for bucket in [&mut pa.compile_time, &mut pa.runtime] {
        for param_anns in bucket {
            for ann in param_anns {
                remap_ann_slice(&mut ann.elements, remap);
            }
        }
    }
}

fn remap_annotations_fields(anns: &mut Annotations, remap: &impl Fn(&mut FieldIdx)) {
    for bucket in [
        &mut anns.compile_time,
        &mut anns.runtime,
        &mut anns.compile_time_type,
        &mut anns.runtime_type,
    ] {
        for ann in bucket {
            remap_ann_slice_fields(&mut ann.elements, remap);
        }
    }
}

fn remap_ann_slice_fields(elems: &mut [AnnotationElem], remap: &impl Fn(&mut FieldIdx)) {
    let mut stack: Vec<&mut AnnotationValue> = elems.iter_mut().map(|e| &mut e.value).collect();
    while let Some(val) = stack.pop() {
        match val {
            AnnotationValue::Enum {
                field: Some(fidx), ..
            } => remap(fidx),
            AnnotationValue::MethodHandle(ResolvedMethodHandle {
                target_field: Some(fidx),
                ..
            }) => remap(fidx),
            AnnotationValue::Annotation(nested) => {
                stack.extend(nested.elements.iter_mut().map(|e| &mut e.value));
            }
            AnnotationValue::Array { values, .. } => {
                stack.extend(values.iter_mut());
            }
            _ => {}
        }
    }
}

fn remap_annotations_methods(anns: &mut Annotations, remap: &impl Fn(&mut MethodIdx)) {
    for bucket in [
        &mut anns.compile_time,
        &mut anns.runtime,
        &mut anns.compile_time_type,
        &mut anns.runtime_type,
    ] {
        for ann in bucket {
            remap_ann_slice(&mut ann.elements, remap);
        }
    }
}

fn remap_ann_slice(elems: &mut [AnnotationElem], remap: &impl Fn(&mut MethodIdx)) {
    let mut stack: Vec<&mut AnnotationValue> = elems.iter_mut().map(|e| &mut e.value).collect();
    while let Some(val) = stack.pop() {
        match val {
            AnnotationValue::Method {
                method: Some(midx), ..
            } => remap(midx),
            AnnotationValue::MethodHandle(ResolvedMethodHandle {
                target_method: Some(midx),
                ..
            }) => remap(midx),
            AnnotationValue::LiteralArray(vals) => {
                for v in vals {
                    if let Some(midx) = v.method_idx_mut() {
                        remap(midx);
                    }
                }
            }
            AnnotationValue::Annotation(nested) => {
                stack.extend(nested.elements.iter_mut().map(|e| &mut e.value));
            }
            AnnotationValue::Array { values, .. } => {
                stack.extend(values.iter_mut());
            }
            _ => {}
        }
    }
}

#[inline]
pub(crate) const fn is_literal_array_field_const(c: ConstView<'_>) -> bool {
    matches!(
        c,
        ConstView::ArrayLiteral(_) | ConstView::TypedArrayLiteral { .. }
    )
}

#[inline]
pub(crate) fn is_array_ref_field_type(field_type: Type, strings: &StringPool) -> bool {
    match field_type {
        Type::Reference(type_sid) => strings
            .raw_mutf8(type_sid)
            .or_else(|| strings.resolve(type_sid).map(str::as_bytes))
            .is_some_and(|b| b.starts_with(b"[")),
        _ => false,
    }
}

pub(crate) fn intern_sym(
    sym_table: &erek_ir::SymbolTable,
    pool: &mut StringPool,
    sym: Sym,
) -> Option<StringId> {
    if let Some(raw) = sym_table.raw_mutf8(sym) {
        let lossy = sym_table.resolve(sym)?;
        return Some(pool.intern_lossy_raw(lossy, raw));
    }
    let s = sym_table.as_str(sym)?;
    Some(pool.get_or_intern(s))
}

fn ensure_global_class(file: &mut File) -> StringId {
    let desc = file.strings.get_or_intern("L_GLOBAL;");
    file.classes.entry(desc).or_insert_with(|| Class {
        descriptor: desc,
        name: desc,
        access_flags: AccessFlags::PUBLIC,
        source_lang: FileSourceLang::EcmaScript,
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

fn ensure_slot_number_ann_record(file: &mut File) -> (StringId, StringId) {
    ensure_slot_number_ann_record_in_parts(&mut file.strings, &mut file.classes)
}

fn ensure_slot_number_ann_record_in_parts(
    strings: &mut StringPool,
    classes: &mut BTreeMap<StringId, Class>,
) -> (StringId, StringId) {
    let desc = strings.get_or_intern(SLOT_NUMBER_ANN_DESC);
    let elem = strings.get_or_intern(SLOT_NUMBER_ELEM);
    classes.entry(desc).or_insert_with(|| Class {
        descriptor: desc,
        name: desc,
        access_flags: AccessFlags::PUBLIC | AccessFlags::ANNOTATION,
        source_lang: FileSourceLang::EcmaScript,
        source_file: None,
        is_external: true,
        super_class: None,
        interfaces: Vec::new(),
        methods: Vec::new(),
        fields: Vec::new(),
        annotations: Annotations::default(),
    });
    (desc, elem)
}

#[inline]
pub(crate) fn file_has_standalone_module_data(file: &File) -> bool {
    file.classes.iter().any(|(&sid, c)| {
        matches!(
            file.strings.as_str(sid),
            Some(ES_MODULE_RECORD_DESCRIPTOR | "L_ModuleRequestPhaseRecord;")
        ) && c
            .fields
            .iter()
            .any(|f| matches!(f.initial_value, Some(FieldValue::ModuleData(_))))
    })
}

pub(crate) fn strip_method_slot_annotation(
    anns: &mut Annotations,
    strings: &StringPool,
    slot_ann_sids: Option<(StringId, StringId)>,
) {
    let is_slot_ann = |ann: &Annotation| {
        slot_ann_sids.is_some_and(|(desc, _)| ann.class_descriptor == desc)
            || strings.as_str(ann.class_descriptor) == Some(SLOT_NUMBER_ANN_DESC)
    };
    for bucket in [
        &mut anns.compile_time,
        &mut anns.runtime,
        &mut anns.compile_time_type,
        &mut anns.runtime_type,
    ] {
        bucket.retain(|ann| !is_slot_ann(ann));
    }
}

fn sync_method_slot_annotation(
    anns: &mut Annotations,
    strings: &StringPool,
    slot_ann_sids: Option<(StringId, StringId)>,
    ic_size: u32,
) {
    let mut found_any = false;
    for bucket in [
        &mut anns.compile_time,
        &mut anns.runtime,
        &mut anns.compile_time_type,
        &mut anns.runtime_type,
    ] {
        for ann in bucket {
            let is_slot_ann = slot_ann_sids.is_some_and(|(desc, _)| ann.class_descriptor == desc)
                || strings.as_str(ann.class_descriptor) == Some(SLOT_NUMBER_ANN_DESC);
            if !is_slot_ann {
                continue;
            }
            found_any = true;
            let mut updated_elem = false;
            for el in &mut ann.elements {
                let is_slot_elem = slot_ann_sids.is_some_and(|(_, ename)| el.name == ename)
                    || strings.as_str(el.name) == Some(SLOT_NUMBER_ELEM);
                if is_slot_elem {
                    el.value = AnnotationValue::U32(ic_size);
                    updated_elem = true;
                }
            }
            if !updated_elem && let Some((_, elem_name)) = slot_ann_sids {
                ann.elements.push(AnnotationElem {
                    name: elem_name,
                    value: AnnotationValue::U32(ic_size),
                });
            }
        }
    }
    if !found_any
        && ic_size > 0
        && let Some((ann_desc, elem_name)) = slot_ann_sids
    {
        anns.compile_time.push(Annotation {
            class_descriptor: ann_desc,
            elements: vec![AnnotationElem {
                name: elem_name,
                value: AnnotationValue::U32(ic_size),
            }],
        });
    }
}

struct StandaloneEsmDecls<'a> {
    unowned_record: Option<ModuleRecordId>,
    imports: &'a [ImportDecl],
    exports: &'a [ExportDecl],
    requests: &'a [ModuleRequest],
}

fn validate_and_resolve_standalone_es_module(
    module: &Module,
) -> Result<Option<StandaloneEsmDecls<'_>>, LowerError> {
    let mut first_unowned_esm: Option<(ModuleRecordId, &erek_ir::EsModule)> = None;
    for (idx, rec) in module.module_records.iter().enumerate() {
        let mrid = ModuleRecordId::new(idx as u32);
        match &rec.kind {
            ModuleRecordKind::Cjs { .. } => {
                return Err(LowerError::NonEsmModuleRecord {
                    record: mrid,
                    kind: "Cjs",
                });
            }
            ModuleRecordKind::Metro { .. } => {
                return Err(LowerError::NonEsmModuleRecord {
                    record: mrid,
                    kind: "Metro",
                });
            }
            ModuleRecordKind::Esm(es) if rec.owner_class.is_none() => {
                if first_unowned_esm.is_some() {
                    return Err(LowerError::ConflictingStandaloneEsm {
                        record: mrid,
                        reason: "multiple unowned ModuleRecordKind::Esm records cannot be merged \
                                 into one .abc standalone _ESModuleRecord without shifting \
                                 module-var slot indices",
                    });
                }
                first_unowned_esm = Some((mrid, es));
            }
            ModuleRecordKind::Esm(_) => {}
        }
    }

    let has_top_decls = !module.imports.is_empty()
        || !module.exports.is_empty()
        || !module.module_requests.is_empty();

    if let Some((mrid, es)) = first_unowned_esm {
        let es_non_empty =
            !es.imports.is_empty() || !es.exports.is_empty() || !es.module_requests.is_empty();
        if has_top_decls && es_non_empty {
            return Err(LowerError::ConflictingStandaloneEsm {
                record: mrid,
                reason: "non-empty unowned ModuleRecordKind::Esm conflicts with non-empty \
                         top-level Module.{imports, exports, module_requests}",
            });
        }
        if has_top_decls {
            return Ok(Some(StandaloneEsmDecls {
                unowned_record: None,
                imports: &module.imports,
                exports: &module.exports,
                requests: &module.module_requests,
            }));
        }
        if es_non_empty {
            return Ok(Some(StandaloneEsmDecls {
                unowned_record: Some(mrid),
                imports: &es.imports,
                exports: &es.exports,
                requests: &es.module_requests,
            }));
        }
        return Ok(None);
    }

    if has_top_decls {
        Ok(Some(StandaloneEsmDecls {
            unowned_record: None,
            imports: &module.imports,
            exports: &module.exports,
            requests: &module.module_requests,
        }))
    } else {
        Ok(None)
    }
}

fn frame_abi_to_call_type_bits(abi: FrameAbi) -> u32 {
    let mut bits = 0u32;
    if abi.slots.this {
        bits |= 0b0001;
    }
    if abi.slots.new_target {
        bits |= 0b0010;
    }
    if abi.has_extra_argc {
        bits |= 0b0100;
    }
    if abi.slots.func {
        bits |= 0b1000;
    }
    bits
}

fn ensure_call_type_ann_record_in_parts(
    strings: &mut StringPool,
    classes: &mut BTreeMap<StringId, Class>,
) -> (StringId, StringId) {
    let desc = strings.get_or_intern(CALL_TYPE_ANN_DESC);
    let elem = strings.get_or_intern(CALL_TYPE_ELEM);
    classes.entry(desc).or_insert_with(|| Class {
        descriptor: desc,
        name: desc,
        access_flags: AccessFlags::PUBLIC | AccessFlags::ANNOTATION,
        source_lang: FileSourceLang::EcmaScript,
        source_file: None,
        is_external: true,
        super_class: None,
        interfaces: Vec::new(),
        methods: Vec::new(),
        fields: Vec::new(),
        annotations: Annotations::default(),
    });
    (desc, elem)
}

pub(crate) fn sync_explicit_dynamic_call_type_annotation(
    func_data: &erek_ir::FunctionData,
    desc_sid: StringId,
    mi: usize,
    strings: &mut StringPool,
    classes: &mut BTreeMap<StringId, Class>,
    call_type_ann_sids: &mut Option<(StringId, StringId)>,
) {
    if func_data.dialect != Dialect::DynamicEcma || !func_data.frame_abi.explicit {
        return;
    }
    let already_matches = classes
        .get(&desc_sid)
        .and_then(|c| c.methods.get(mi))
        .is_none_or(|m| {
            file_anns_has_matching_call_type(
                &m.annotations,
                strings,
                *call_type_ann_sids,
                func_data.frame_abi,
            )
        });
    if already_matches {
        return;
    }
    let sids = match *call_type_ann_sids {
        Some(s) => s,
        None => {
            let s = ensure_call_type_ann_record_in_parts(strings, classes);
            *call_type_ann_sids = Some(s);
            s
        }
    };
    if let Some(cls) = classes.get_mut(&desc_sid)
        && let Some(m) = cls.methods.get_mut(mi)
    {
        attach_synth_call_type_annotation(
            &mut m.annotations,
            strings,
            Some(sids),
            func_data.frame_abi,
        );
    }
}

fn file_anns_has_matching_call_type(
    anns: &Annotations,
    strings: &StringPool,
    call_type_sids: Option<(StringId, StringId)>,
    expected_abi: FrameAbi,
) -> bool {
    for bucket in [
        &anns.compile_time,
        &anns.runtime,
        &anns.compile_time_type,
        &anns.runtime_type,
    ] {
        for ann in bucket {
            let is_call_type_ann = call_type_sids
                .is_some_and(|(desc, _)| ann.class_descriptor == desc)
                || strings.as_str(ann.class_descriptor) == Some(CALL_TYPE_ANN_DESC);
            if !is_call_type_ann {
                continue;
            }
            for elem in &ann.elements {
                let is_call_type_elem = call_type_sids.is_some_and(|(_, ename)| elem.name == ename)
                    || strings.as_str(elem.name) == Some(CALL_TYPE_ELEM);
                if !is_call_type_elem {
                    continue;
                }
                let bits = match &elem.value {
                    AnnotationValue::U32(v) => *v,
                    AnnotationValue::I32(v) => *v as u32,
                    AnnotationValue::U16(v) => u32::from(*v),
                    AnnotationValue::I16(v) => (*v as i32) as u32,
                    AnnotationValue::U8(v) => u32::from(*v),
                    AnnotationValue::I8(v) => (*v as i32) as u32,
                    AnnotationValue::U64(v) => *v as u32,
                    AnnotationValue::I64(v) => *v as u32,
                    AnnotationValue::F32(v) if v.is_finite() => (*v as i64) as u32,
                    AnnotationValue::F64(v) if v.is_finite() => (*v as i64) as u32,
                    _ => continue,
                };
                return FrameAbi::from_call_type_bits(bits) == expected_abi;
            }
        }
    }
    false
}

fn attach_synth_call_type_annotation(
    anns: &mut Annotations,
    strings: &StringPool,
    call_type_sids: Option<(StringId, StringId)>,
    abi: FrameAbi,
) {
    if file_anns_has_matching_call_type(anns, strings, call_type_sids, abi) {
        return;
    }
    let bits = frame_abi_to_call_type_bits(abi);
    for bucket in [
        &mut anns.compile_time,
        &mut anns.runtime,
        &mut anns.compile_time_type,
        &mut anns.runtime_type,
    ] {
        for ann in bucket {
            let is_call_type_ann = call_type_sids
                .is_some_and(|(desc, _)| ann.class_descriptor == desc)
                || strings.as_str(ann.class_descriptor) == Some(CALL_TYPE_ANN_DESC);
            if !is_call_type_ann {
                continue;
            }
            let mut updated_elem = false;
            for el in &mut ann.elements {
                let is_call_type_elem = call_type_sids.is_some_and(|(_, ename)| el.name == ename)
                    || strings.as_str(el.name) == Some(CALL_TYPE_ELEM);
                if is_call_type_elem {
                    el.value = AnnotationValue::U32(bits);
                    updated_elem = true;
                }
            }
            if !updated_elem
                && let Some(elem_name) = call_type_sids
                    .map(|(_, ename)| ename)
                    .or_else(|| strings.get(CALL_TYPE_ELEM))
            {
                ann.elements.push(AnnotationElem {
                    name: elem_name,
                    value: AnnotationValue::U32(bits),
                });
            }
            return;
        }
    }
    if let Some((ann_desc, elem_name)) = call_type_sids {
        anns.compile_time.push(Annotation {
            class_descriptor: ann_desc,
            elements: vec![AnnotationElem {
                name: elem_name,
                value: AnnotationValue::U32(bits),
            }],
        });
    }
}

fn validate_dynamic_rewrite_preflight(module: &Module, base_file: &File) -> Result<(), LowerError> {
    crate::lower::reject_static_dialect_module(module)?;
    if base_file.dialect() == Some(erek_abc::Dialect::Static) {
        return Err(LowerError::UnsupportedInstruction {
            func: FuncId::new(0),
            message:
                "Dialect::Static base .abc container cannot be rewritten via dynamic .abc lowering"
                    .to_string(),
        });
    }
    validate_dynamic_bodyless_functions(module, Some(base_file))
}

/// Enforce the dynamic `.abc` bodyless declaration representability contract
/// across all dynamic module lowering/rewriting entrypoints (`#148`).
///
/// Dynamic `libpandafile` reserves `MethodItem::access_flags[8..15]` (`0xFF00`)
/// for the 8-bit `FunctionKind` (`0x0100 == Function == ACC_NATIVE`,
/// `0x0400 == AsyncFunction == ACC_ABSTRACT`), so a bodyless dynamic function
/// (`fd.blocks.is_empty()`) has a wire representation **only** as an external
/// `ForeignMethodItem` (`fd.is_external || fd.modifiers.contains(Modifiers::EXTERNAL)`).
pub(crate) fn validate_dynamic_bodyless_functions(
    module: &Module,
    passthrough_base: Option<&File>,
) -> Result<(), LowerError> {
    let mut base_methods: Option<Vec<bool>> = None;
    for (fi, fd) in module.functions.iter().enumerate() {
        if !fd.blocks.is_empty() {
            continue;
        }
        let is_ext = fd.is_external || fd.modifiers.contains(erek_ir::Modifiers::EXTERNAL);
        if is_ext {
            continue;
        }
        if fd
            .modifiers
            .intersects(erek_ir::Modifiers::ABSTRACT.union(erek_ir::Modifiers::NATIVE))
        {
            return Err(LowerError::UnsupportedInstruction {
                func: FuncId::new(fi as u32),
                message: "non-external Modifiers::ABSTRACT / Modifiers::NATIVE bodyless declaration has no dynamic .abc MethodItem representation (access_flags[8..15] is reserved for FunctionKind; dynamic foreign declarations require is_external = true or Modifiers::EXTERNAL)".to_string(),
            });
        }
        if let Some(base) = passthrough_base {
            let methods = base_methods.get_or_insert_with(|| {
                let mut v = Vec::new();
                for cls in base.classes.values() {
                    for m in &cls.methods {
                        v.push(m.body.is_some() && !m.is_external && !cls.is_external);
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
