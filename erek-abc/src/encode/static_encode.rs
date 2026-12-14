//! Semantic [`File`] → static `.abc` (`0.0.0.6` / `0.1.0.7`) container encoder.
//!
//! Translates a decoded, `.pa`-parsed, or lowered `Dialect::Static` [`File`]
//! into an Adler-32-checksummed static `.abc` byte buffer via
//! [`StaticAbcBuilder`], preserving raw MUTF-8 bytes (including lone
//! surrogates), `CompareMUtf8ToMUtf8` class/export ordering,
//! `MethodCompByName` inline method ordering, region-only external class
//! visibility, multi-region `IndexSection` relocation, and all static
//! annotations, literal arrays, try/catch blocks, and DWARF debug info.

#![forbid(unsafe_code)]

use std::collections::HashMap;

use crate::annotation::{AnnotationValue, MethodHandleType};
use crate::error::Error;
use crate::isa::{STATIC_MIN_VERSION_BYTES, STATIC_VERSION_BYTES, StaticEntityKind, Version};
use crate::model::{
    Annotation, Annotations, Field, FieldIdx, FieldValue, File, LiteralValue, Method,
    MethodDebugInfo, MethodIdx, StaticEntityRef,
};
use crate::static_builder::{
    StaticAbcBuilder, StaticAnnotationElem, StaticAnnotationId, StaticAnnotationValue,
    StaticCatchDef, StaticClassId, StaticCodeEntity, StaticCodeReloc, StaticDebugLocalDef,
    StaticFieldId, StaticFieldInit, StaticLiteralArrayId, StaticLiteralElem, StaticMethodDebugDef,
    StaticMethodHandleTarget, StaticMethodId, StaticProtoId, StaticStringId, StaticTryDef,
    StaticType, StaticTypedArray,
};
use crate::types::{AccessFlags, AnnotationValueType as AVT, Dialect, FileType, SourceLang, Type};
use crate::{StringId, StringPool};

use super::EncodeOptions;

#[derive(Default)]
struct StaticEntityHandles {
    methods_by_idx: Vec<StaticMethodId>,
    methods_by_offset: HashMap<u32, StaticMethodId>,
    methods_by_name: HashMap<StringId, StaticMethodId>,
    fields_by_idx: Vec<StaticFieldId>,
    fields_by_offset: HashMap<u32, StaticFieldId>,
    fields_by_owner_name_static: HashMap<(StringId, StringId, bool), Option<StaticFieldId>>,
    fields_by_owner_name: HashMap<(StringId, StringId), Option<StaticFieldId>>,
    unique_fields_by_name_static: HashMap<(StringId, bool), Option<StaticFieldId>>,
    unique_fields_by_name: HashMap<StringId, Option<StaticFieldId>>,
}

fn insert_unambiguous<K: Eq + std::hash::Hash>(
    map: &mut HashMap<K, Option<StaticFieldId>>,
    key: K,
    id: StaticFieldId,
) {
    map.entry(key)
        .and_modify(|slot| *slot = None)
        .or_insert(Some(id));
}

impl StaticEntityHandles {
    fn insert_method(&mut self, m: &Method, id: StaticMethodId) {
        self.methods_by_idx.push(id);
        self.methods_by_name.insert(m.name, id);
        if m.offset != 0 {
            self.methods_by_offset.insert(m.offset, id);
        }
    }

    fn insert_field(&mut self, owner_class: StringId, f: &Field, id: StaticFieldId) {
        let is_static = f.access_flags.contains(AccessFlags::STATIC);
        self.fields_by_idx.push(id);
        insert_unambiguous(
            &mut self.fields_by_owner_name_static,
            (owner_class, f.name, is_static),
            id,
        );
        insert_unambiguous(&mut self.fields_by_owner_name, (owner_class, f.name), id);
        insert_unambiguous(
            &mut self.unique_fields_by_name_static,
            (f.name, is_static),
            id,
        );
        insert_unambiguous(&mut self.unique_fields_by_name, f.name, id);
        if f.offset != 0 {
            self.fields_by_offset.insert(f.offset, id);
        }
    }

    fn resolve_method(
        &self,
        name: StringId,
        method: Option<MethodIdx>,
        offset: u32,
    ) -> Option<StaticMethodId> {
        if let Some(idx) = method {
            return self.methods_by_idx.get(idx.index()).copied();
        }
        if offset != 0 {
            return self.methods_by_offset.get(&offset).copied();
        }
        self.methods_by_name.get(&name).copied()
    }

    fn resolve_field(
        &self,
        owner_class: Option<StringId>,
        name: StringId,
        field: Option<FieldIdx>,
        offset: u32,
        is_static: Option<bool>,
    ) -> Option<StaticFieldId> {
        if let Some(idx) = field {
            return self.fields_by_idx.get(idx.index()).copied();
        }
        if offset != 0 {
            return self.fields_by_offset.get(&offset).copied();
        }
        if let Some(owner) = owner_class {
            if let Some(st) = is_static {
                if let Some(&opt) = self.fields_by_owner_name_static.get(&(owner, name, st)) {
                    return opt;
                }
            } else if let Some(&opt) = self.fields_by_owner_name.get(&(owner, name)) {
                return opt;
            }
        }
        if let Some(st) = is_static {
            return self
                .unique_fields_by_name_static
                .get(&(name, st))
                .copied()
                .flatten();
        }
        self.unique_fields_by_name.get(&name).copied().flatten()
    }
}

struct StaticEncodeCtx<'a> {
    file: &'a File,
    pool: &'a StringPool,
    b: StaticAbcBuilder,
    string_ids: Vec<Option<StaticStringId>>,
    class_map: HashMap<StringId, StaticClassId>,
    proto_dedup: HashMap<(StaticType, Vec<StaticType>), StaticProtoId>,
    entities: StaticEntityHandles,
    ext_field_fallbacks: HashMap<(StringId, StringId, StaticType, bool), StaticFieldId>,
}

impl<'a> StaticEncodeCtx<'a> {
    fn new(file: &'a File) -> Self {
        let mut b = StaticAbcBuilder::with_version(file.version);
        b.set_quickened_flag(file.static_quickened_flag());
        if file.version != Version::new(0, 0, 0, 6)
            && let Some(meta) = file.static_export_metadata()
        {
            b.set_export_metadata(meta.to_vec());
        }
        Self {
            file,
            pool: &file.strings,
            b,
            string_ids: vec![None; file.strings.len()],
            class_map: HashMap::with_capacity(file.classes.len()),
            proto_dedup: HashMap::new(),
            entities: StaticEntityHandles::default(),
            ext_field_fallbacks: HashMap::new(),
        }
    }

    fn intern_sid(&mut self, sid: StringId) -> Result<StaticStringId, Error> {
        if let Some(Some(existing)) = self.string_ids.get(sid.index()).copied() {
            return Ok(existing);
        }
        let raw = self
            .pool
            .to_mutf8_bytes(sid)
            .ok_or_else(|| Error::Malformed {
                field: "string_id",
                context: format!("dangling StringId {sid:?} in static file"),
            })?;
        let id = self.b.intern_mutf8(&raw);
        if let Some(slot) = self.string_ids.get_mut(sid.index()) {
            *slot = Some(id);
        }
        Ok(id)
    }

    fn external_in_header(&self, sid: StringId, raw_mutf8: &[u8]) -> bool {
        if self.file.is_static_region_only_class(sid) {
            return false;
        }
        if self.file.is_known_static_external_class(sid) {
            return true;
        }
        !(raw_mutf8.starts_with(b"[")
            || raw_mutf8.starts_with(b"{")
            || raw_mutf8.starts_with(b"L{"))
    }

    fn ensure_class(&mut self, desc_sid: StringId) -> Result<StaticClassId, Error> {
        if let Some(&cid) = self.class_map.get(&desc_sid) {
            return Ok(cid);
        }
        let raw = self
            .pool
            .to_mutf8_bytes(desc_sid)
            .ok_or_else(|| Error::Malformed {
                field: "class_descriptor",
                context: format!("dangling class descriptor StringId {desc_sid:?}"),
            })?;
        let in_hdr = self.external_in_header(desc_sid, &raw);
        let cid = self.b.add_external_class_mutf8(&raw, in_hdr);
        self.class_map.insert(desc_sid, cid);
        Ok(cid)
    }

    fn lower_type(&mut self, ty: &Type, allow_void: bool) -> Result<StaticType, Error> {
        match ty {
            Type::Void if allow_void => Ok(StaticType::Void),
            Type::Void => Err(Error::Malformed {
                field: "type",
                context: "Type::Void is only valid as a method return type".into(),
            }),
            Type::Bool => Ok(StaticType::Bool),
            Type::I8 => Ok(StaticType::I8),
            Type::U8 => Ok(StaticType::U8),
            Type::I16 => Ok(StaticType::I16),
            Type::U16 => Ok(StaticType::U16),
            Type::I32 => Ok(StaticType::I32),
            Type::U32 => Ok(StaticType::U32),
            Type::F32 => Ok(StaticType::F32),
            Type::F64 => Ok(StaticType::F64),
            Type::I64 => Ok(StaticType::I64),
            Type::U64 => Ok(StaticType::U64),
            Type::Tagged => Ok(StaticType::Tagged),
            Type::Reference(sid) => Ok(StaticType::Reference(self.ensure_class(*sid)?)),
        }
    }

    fn get_or_add_proto(
        &mut self,
        return_type: StaticType,
        arg_types: Vec<StaticType>,
    ) -> StaticProtoId {
        let key = (return_type, arg_types);
        if let Some(&existing) = self.proto_dedup.get(&key) {
            return existing;
        }
        let pid = self.b.add_proto(key.0, &key.1);
        self.proto_dedup.insert(key, pid);
        pid
    }
}

pub(super) fn encode_static_file(file: &File, options: EncodeOptions) -> Result<Vec<u8>, Error> {
    if !Dialect::is_static_version(file.version) {
        return Err(Error::UnsupportedOutputVersion(file.version));
    }
    if file.file_type != FileType::Static {
        return Err(Error::Malformed {
            field: "file_type",
            context: format!(
                "cannot encode {:?} file with static version {}",
                file.file_type, file.version
            ),
        });
    }
    let found_bytes = *file.version.as_bytes();
    if found_bytes < STATIC_MIN_VERSION_BYTES || found_bytes > STATIC_VERSION_BYTES {
        return Err(Error::UnsupportedOutputVersion(file.version));
    }

    super::validate_annotation_arrays(file)?;
    super::validate_literal_array_graph(&file.literal_arrays)?;

    let mut ctx = StaticEncodeCtx::new(file);

    // 1. Register declared classes (`file.classes` in deterministic `BTreeMap` order).
    for (&desc_sid, cls) in &file.classes {
        let raw = ctx
            .pool
            .to_mutf8_bytes(desc_sid)
            .ok_or_else(|| Error::Malformed {
                field: "class_descriptor",
                context: format!("dangling class descriptor StringId {desc_sid:?}"),
            })?;
        let cid = if cls.is_external {
            let in_hdr = ctx.external_in_header(desc_sid, &raw);
            ctx.b.add_external_class_mutf8(&raw, in_hdr)
        } else {
            let c = ctx.b.add_class_mutf8(&raw, cls.access_flags);
            ctx.b.class_set_source_lang(c, Some(cls.source_lang));
            if let Some(sf) = cls.source_file {
                let sf_id = ctx.intern_sid(sf)?;
                ctx.b.class_set_source_file(c, sf_id);
            }
            c
        };
        ctx.class_map.insert(desc_sid, cid);
    }

    // Wire superclass & implemented interfaces for defined classes.
    for (&desc_sid, cls) in &file.classes {
        if cls.is_external {
            continue;
        }
        let cid = ctx.class_map[&desc_sid];
        if let Some(sup_sid) = cls.super_class {
            let sup_cid = ctx.ensure_class(sup_sid)?;
            ctx.b.class_set_super(cid, sup_cid);
        }
        for &iface_sid in &cls.interfaces {
            let iface_cid = ctx.ensure_class(iface_sid)?;
            ctx.b.class_add_interface(cid, iface_cid);
        }
    }

    // Wire `export_table` (`Some(explicit)` from decode/user, or auto-export
    // defined `PUBLIC` `LETSGLOBAL;` / `*/ETSGLOBAL;` when `None`).
    if let Some(explicit_exports) = file.static_exported_classes() {
        for &exp_sid in explicit_exports {
            let cid = ctx.ensure_class(exp_sid)?;
            ctx.b.add_exported_class(cid);
        }
    } else {
        for (&desc_sid, cls) in &file.classes {
            if !cls.is_external
                && cls.access_flags.contains(AccessFlags::PUBLIC)
                && let Some(raw) = ctx.pool.to_mutf8_bytes(desc_sid)
                && (&*raw == b"LETSGLOBAL;" || raw.ends_with(b"/ETSGLOBAL;"))
            {
                ctx.b.add_exported_class(ctx.class_map[&desc_sid]);
            }
        }
    }

    // 2. Register all methods in exact `MethodIdx` order (`file.classes` -> `cls.methods`).
    for (&desc_sid, cls) in &file.classes {
        let owner_cid = ctx.class_map[&desc_sid];
        let class_is_ext = cls.is_external;
        for mth in &cls.methods {
            if !mth.is_external && class_is_ext {
                return Err(Error::Malformed {
                    field: "method",
                    context: "defined method cannot belong to an external class".into(),
                });
            }
            let ret_ty = match &mth.return_type {
                Some(ty) => ctx.lower_type(ty, true)?,
                None => StaticType::Void,
            };
            let mut arg_tys = Vec::with_capacity(mth.arg_types.len());
            for arg_ty in &mth.arg_types {
                arg_tys.push(ctx.lower_type(arg_ty, false)?);
            }
            let proto_id = ctx.get_or_add_proto(ret_ty, arg_tys);
            let name_id = ctx.intern_sid(mth.name)?;
            let mid = if mth.is_external {
                ctx.b.add_external_method_with_name_id(
                    owner_cid,
                    name_id,
                    proto_id,
                    mth.access_flags,
                )
            } else {
                let m =
                    ctx.b
                        .add_method_with_name_id(owner_cid, name_id, proto_id, mth.access_flags);
                if mth.source_lang == cls.source_lang
                    || (cls.source_lang == SourceLang::ArkTs
                        && mth.source_lang == SourceLang::PandaAssembly)
                {
                    ctx.b.method_set_source_lang(m, None);
                } else {
                    ctx.b.method_set_source_lang(m, Some(mth.source_lang));
                }
                m
            };
            ctx.entities.insert_method(mth, mid);
        }
    }

    // 3. Emit top-level `file.literal_arrays` in exact `LiteralArrayIdx(0..N)` order
    //    before any annotation-embedded unindexed literal arrays.
    let top_lit_count = file.literal_arrays.len();
    for (idx, la) in file.literal_arrays.iter().enumerate() {
        let lid = lower_static_literal_array(&mut ctx, &la.values, true, top_lit_count)?;
        debug_assert_eq!(lid.as_raw() as usize, idx);
    }

    // 4. Register all fields in exact `FieldIdx` order (`file.classes` -> `cls.fields`).
    for (&desc_sid, cls) in &file.classes {
        let owner_cid = ctx.class_map[&desc_sid];
        let class_is_ext = cls.is_external;
        for fld in &cls.fields {
            if !fld.is_external && class_is_ext {
                return Err(Error::Malformed {
                    field: "field",
                    context: "defined field cannot belong to an external class".into(),
                });
            }
            let field_sty = ctx.lower_type(&fld.field_type, false)?;
            let name_id = ctx.intern_sid(fld.name)?;
            let fid = if fld.is_external {
                ctx.b.add_external_field_with_name_id(
                    owner_cid,
                    name_id,
                    field_sty,
                    fld.access_flags,
                )
            } else {
                let init = match &fld.initial_value {
                    None => None,
                    Some(fv) => Some(lower_static_field_init(
                        &mut ctx,
                        &fld.field_type,
                        fv,
                        top_lit_count,
                    )?),
                };
                ctx.b
                    .add_field_with_name_id(owner_cid, name_id, field_sty, fld.access_flags, init)
            };
            ctx.entities.insert_field(desc_sid, fld, fid);
        }
    }

    // 5. Populate method bodies, try/catch blocks, debug info, and all
    //    class / method / parameter / field annotations.
    let mut flat_method_idx = 0usize;
    let mut flat_field_idx = 0usize;
    for (&desc_sid, cls) in &file.classes {
        let cid = ctx.class_map[&desc_sid];
        attach_class_annotations(&mut ctx, desc_sid, cid, &cls.annotations, top_lit_count)?;

        for fld in &cls.fields {
            let fid = ctx.entities.fields_by_idx[flat_field_idx];
            flat_field_idx += 1;
            attach_field_annotations(&mut ctx, desc_sid, fid, &fld.annotations, top_lit_count)?;
        }

        for mth in &cls.methods {
            let mid = ctx.entities.methods_by_idx[flat_method_idx];
            flat_method_idx += 1;
            attach_method_annotations(&mut ctx, desc_sid, mid, mth, top_lit_count)?;

            if mth.is_external {
                continue;
            }
            if let Some(body) = &mth.body {
                let Some(static_ents) = body.static_entities() else {
                    return Err(Error::Malformed {
                        field: "method_body",
                        context: "dynamic MethodCode cannot be encoded into a static .abc file"
                            .into(),
                    });
                };
                let insns = body.static_bytecodes();
                let mut relocs = Vec::new();
                for (insn_idx, insn) in insns.iter().enumerate() {
                    let (ops, ops_len) = insn.entity_operands_inline();
                    for (ent_ord, &(kind, raw_eid)) in ops[..ops_len].iter().enumerate() {
                        let eref = *static_ents.get(&(kind, raw_eid.0)).ok_or_else(|| {
                            Error::CodeRelocation(format!(
                                "{kind:?} index {} at instruction #{insn_idx}",
                                raw_eid.0
                            ))
                        })?;
                        let target = lower_static_code_entity(
                            &mut ctx,
                            kind,
                            eref,
                            top_lit_count,
                            insn_idx,
                        )?;
                        relocs.push(StaticCodeReloc {
                            insn_index: insn_idx as u32,
                            entity_ordinal: ent_ord as u32,
                            target,
                        });
                    }
                }
                ctx.b.method_set_body_with_relocs(
                    mid,
                    body.num_vregs,
                    body.num_args,
                    &insns,
                    &relocs,
                )?;

                for tb in &body.try_blocks {
                    let end_insn =
                        tb.start
                            .checked_add(tb.len)
                            .ok_or_else(|| Error::Malformed {
                                field: "try_block",
                                context: "try_block start + len overflowed u32".into(),
                            })?;
                    let mut catches = Vec::with_capacity(tb.catches.len());
                    for cb in &tb.catches {
                        let type_class = match cb.type_class {
                            Some(tc_sid) => Some(ctx.ensure_class(tc_sid)?),
                            None => None,
                        };
                        let handler_end =
                            cb.handler
                                .checked_add(cb.len)
                                .ok_or_else(|| Error::Malformed {
                                    field: "catch_block",
                                    context: "catch_block handler + len overflowed u32".into(),
                                })?;
                        catches.push(StaticCatchDef {
                            type_class,
                            handler_insn: cb.handler,
                            end_insn: handler_end,
                        });
                    }
                    ctx.b.method_add_try_block(
                        mid,
                        StaticTryDef {
                            start_insn: tb.start,
                            end_insn,
                            catches,
                        },
                    );
                }
            }

            if let Some(dbg) = &mth.debug {
                let insn_count = mth.body.as_ref().map_or(0, |b| b.insn_count() as u32);
                if let Some((dbg_def, param_slots)) =
                    lower_static_method_debug(&mut ctx, dbg, insn_count)?
                {
                    ctx.b.method_set_debug_info(mid, dbg_def);
                    ctx.b.method_set_debug_param_slots(mid, param_slots);
                }
            }
        }
    }

    let output = ctx.b.finalize()?;
    if options.verify {
        crate::inspect_summary(&output, true)
            .map_err(|e| Error::FinalizeValidation(e.to_string()))?;
    }
    Ok(output)
}

fn lower_static_field_init(
    ctx: &mut StaticEncodeCtx<'_>,
    field_type: &Type,
    fv: &FieldValue,
    top_lit_count: usize,
) -> Result<StaticFieldInit, Error> {
    match fv {
        FieldValue::I32(v) => match field_type {
            Type::U32 | Type::Tagged | Type::Reference(_) => {
                Ok(StaticFieldInit::InlineU32(*v as u32))
            }
            _ => Ok(StaticFieldInit::I32(*v)),
        },
        FieldValue::I64(v) => match field_type {
            Type::U64 => Ok(StaticFieldInit::U64(*v as u64)),
            _ => Ok(StaticFieldInit::I64(*v)),
        },
        FieldValue::F32(v) => Ok(StaticFieldInit::F32(*v)),
        FieldValue::F64(v) => Ok(StaticFieldInit::F64(*v)),
        FieldValue::String(sid) => Ok(StaticFieldInit::String(ctx.intern_sid(*sid)?)),
        FieldValue::JsonFileContent { content, .. } => {
            Ok(StaticFieldInit::String(ctx.intern_sid(*content)?))
        }
        FieldValue::LiteralArrayRef { index, .. } => {
            if index.index() >= top_lit_count {
                return Err(Error::CodeRelocation(format!(
                    "field LiteralArrayRef index {} out of bounds (table len {top_lit_count})",
                    index.0
                )));
            }
            Ok(StaticFieldInit::LiteralArray(
                StaticLiteralArrayId::from_raw_checked(index.0),
            ))
        }
        FieldValue::ModuleData(_) | FieldValue::ModuleRequestPhase(_) => Err(Error::Malformed {
            field: "field_initial_value",
            context: "dynamic ECMAScript module record FieldValue is invalid in static .abc".into(),
        }),
    }
}

trait FromRawStaticLitId {
    fn from_raw_checked(raw: u32) -> Self;
}

impl FromRawStaticLitId for StaticLiteralArrayId {
    #[inline]
    fn from_raw_checked(raw: u32) -> Self {
        // Every top-level literal array `0..top_lit_count` is added in order at
        // step 3, receiving `StaticLiteralArrayId(0..top_lit_count)`.
        // Use a helper conversion via `StaticAbcBuilder` indexing invariant.
        static_lit_id_from_raw(raw)
    }
}

fn lower_static_code_entity(
    ctx: &mut StaticEncodeCtx<'_>,
    kind: StaticEntityKind,
    eref: StaticEntityRef,
    top_lit_count: usize,
    insn_idx: usize,
) -> Result<StaticCodeEntity, Error> {
    match (kind, eref) {
        (StaticEntityKind::StringId, StaticEntityRef::String { id, .. }) => {
            Ok(StaticCodeEntity::String(ctx.intern_sid(id)?))
        }
        (StaticEntityKind::TypeId, StaticEntityRef::Type { ty, .. }) => {
            Ok(StaticCodeEntity::Type(ctx.lower_type(&ty, false)?))
        }
        (StaticEntityKind::MethodId, StaticEntityRef::Method(midx)) => {
            let mid = ctx
                .entities
                .methods_by_idx
                .get(midx.index())
                .copied()
                .ok_or_else(|| {
                    Error::CodeRelocation(format!(
                        "MethodIdx({}) out of bounds at instruction #{insn_idx}",
                        midx.0
                    ))
                })?;
            Ok(StaticCodeEntity::Method(mid))
        }
        (
            StaticEntityKind::MethodId,
            StaticEntityRef::ExternalMethod {
                class,
                name,
                source_offset,
            },
        ) => {
            if source_offset != 0
                && let Some(&mid) = ctx.entities.methods_by_offset.get(&source_offset)
            {
                return Ok(StaticCodeEntity::Method(mid));
            }
            let cls_name = ctx.pool.resolve(class).unwrap_or("<unknown>");
            let mth_name = ctx.pool.resolve(name).unwrap_or("<unknown>");
            Err(Error::CodeRelocation(format!(
                "unresolved StaticEntityRef::ExternalMethod {cls_name}::{mth_name} (source_offset={source_offset:#x}) at instruction #{insn_idx}"
            )))
        }
        (StaticEntityKind::FieldId, StaticEntityRef::Field(fidx)) => {
            let fid = ctx
                .entities
                .fields_by_idx
                .get(fidx.index())
                .copied()
                .ok_or_else(|| {
                    Error::CodeRelocation(format!(
                        "FieldIdx({}) out of bounds at instruction #{insn_idx}",
                        fidx.0
                    ))
                })?;
            Ok(StaticCodeEntity::Field(fid))
        }
        (
            StaticEntityKind::FieldId,
            StaticEntityRef::ExternalField {
                class,
                name,
                field_type,
                is_static,
                source_offset,
            },
        ) => {
            if source_offset != 0
                && let Some(&fid) = ctx.entities.fields_by_offset.get(&source_offset)
            {
                return Ok(StaticCodeEntity::Field(fid));
            }
            let sty = ctx.lower_type(&field_type, false)?;
            let key = (class, name, sty, is_static);
            if let Some(&fid) = ctx.ext_field_fallbacks.get(&key) {
                return Ok(StaticCodeEntity::Field(fid));
            }
            let owner_cid = ctx.ensure_class(class)?;
            let name_id = ctx.intern_sid(name)?;
            let flags = if is_static {
                AccessFlags::STATIC
            } else {
                AccessFlags::empty()
            };
            let fid = ctx
                .b
                .add_external_field_with_name_id(owner_cid, name_id, sty, flags);
            ctx.ext_field_fallbacks.insert(key, fid);
            Ok(StaticCodeEntity::Field(fid))
        }
        (StaticEntityKind::LiteralarrayId, StaticEntityRef::LiteralArray(la_idx)) => {
            if la_idx.index() >= top_lit_count {
                return Err(Error::CodeRelocation(format!(
                    "LiteralArrayIdx({}) out of bounds at instruction #{insn_idx} (table len {top_lit_count})",
                    la_idx.0
                )));
            }
            Ok(StaticCodeEntity::LiteralArray(
                StaticLiteralArrayId::from_raw_checked(la_idx.0),
            ))
        }
        _ => Err(Error::CodeRelocation(format!(
            "mismatched StaticEntityRef {eref:?} for {kind:?} at instruction #{insn_idx}"
        ))),
    }
}

fn lower_static_literal_array(
    ctx: &mut StaticEncodeCtx<'_>,
    values: &[LiteralValue],
    in_header_table: bool,
    top_lit_count: usize,
) -> Result<StaticLiteralArrayId, Error> {
    if values.len() == 1 {
        let typed_opt = match &values[0] {
            LiteralValue::ArrayU1(v) => Some(StaticTypedArray::U1(v.clone())),
            LiteralValue::ArrayU8(v) => Some(StaticTypedArray::U8(v.clone())),
            LiteralValue::ArrayI8(v) => Some(StaticTypedArray::I8(v.clone())),
            LiteralValue::ArrayU16(v) => Some(StaticTypedArray::U16(v.clone())),
            LiteralValue::ArrayI16(v) => Some(StaticTypedArray::I16(v.clone())),
            LiteralValue::ArrayU32(v) => Some(StaticTypedArray::U32(v.clone())),
            LiteralValue::ArrayI32(v) => Some(StaticTypedArray::I32(v.clone())),
            LiteralValue::ArrayU64(v) => Some(StaticTypedArray::U64(v.clone())),
            LiteralValue::ArrayI64(v) => Some(StaticTypedArray::I64(v.clone())),
            LiteralValue::ArrayF32(v) => Some(StaticTypedArray::F32(v.clone())),
            LiteralValue::ArrayF64(v) => Some(StaticTypedArray::F64(v.clone())),
            LiteralValue::ArrayString(sids) => {
                let mut out = Vec::with_capacity(sids.len());
                for &sid in sids {
                    out.push(ctx.intern_sid(sid)?);
                }
                Some(StaticTypedArray::String(out))
            }
            _ => None,
        };
        if let Some(arr) = typed_opt {
            return Ok(if in_header_table {
                ctx.b.add_typed_literal_array(arr)
            } else {
                ctx.b.add_unindexed_typed_literal_array(arr)
            });
        }
    }

    let mut elems = Vec::with_capacity(values.len());
    for item in values {
        let elem = match item {
            LiteralValue::Integer8(v) | LiteralValue::BuiltinTypeIndex(v) => {
                StaticLiteralElem::TagValue(*v)
            }
            LiteralValue::Bool(v) => StaticLiteralElem::Bool(*v),
            LiteralValue::Integer(v) => StaticLiteralElem::U32(*v),
            LiteralValue::Float(v) => StaticLiteralElem::F32(*v),
            LiteralValue::Double(v) => StaticLiteralElem::F64(*v),
            LiteralValue::String(sid) | LiteralValue::EtsImplements(sid) => {
                StaticLiteralElem::String(ctx.intern_sid(*sid)?)
            }
            LiteralValue::BigInt(v) => StaticLiteralElem::BigInt(*v),
            LiteralValue::Method(midx)
            | LiteralValue::Getter(midx)
            | LiteralValue::Setter(midx) => {
                let mid = ctx
                    .entities
                    .methods_by_idx
                    .get(midx.index())
                    .copied()
                    .ok_or_else(|| {
                        Error::CodeRelocation(format!(
                            "literal array MethodIdx({}) out of bounds",
                            midx.0
                        ))
                    })?;
                StaticLiteralElem::Method(mid)
            }
            LiteralValue::GeneratorMethod(midx) => {
                let mid = ctx
                    .entities
                    .methods_by_idx
                    .get(midx.index())
                    .copied()
                    .ok_or_else(|| {
                        Error::CodeRelocation(format!(
                            "literal array GeneratorMethodIdx({}) out of bounds",
                            midx.0
                        ))
                    })?;
                StaticLiteralElem::GeneratorMethod(mid)
            }
            LiteralValue::AsyncGeneratorMethod(midx) => {
                let mid = ctx
                    .entities
                    .methods_by_idx
                    .get(midx.index())
                    .copied()
                    .ok_or_else(|| {
                        Error::CodeRelocation(format!(
                            "literal array AsyncGeneratorMethodIdx({}) out of bounds",
                            midx.0
                        ))
                    })?;
                StaticLiteralElem::AsyncGeneratorMethod(mid)
            }
            LiteralValue::AsyncMethod(midx) => {
                let mid = ctx
                    .entities
                    .methods_by_idx
                    .get(midx.index())
                    .copied()
                    .ok_or_else(|| {
                        Error::CodeRelocation(format!(
                            "literal array AsyncMethodIdx({}) out of bounds",
                            midx.0
                        ))
                    })?;
                StaticLiteralElem::AsyncMethod(mid)
            }
            LiteralValue::Accessor(v) => StaticLiteralElem::Accessor(*v),
            LiteralValue::MethodAffiliate(v) => StaticLiteralElem::MethodAffiliate(*v),
            LiteralValue::LiteralArray(idx) | LiteralValue::LiteralBufferIndex(idx) => {
                if idx.index() >= top_lit_count {
                    return Err(Error::CodeRelocation(format!(
                        "nested literal array index {} out of bounds",
                        idx.0
                    )));
                }
                StaticLiteralElem::LiteralArray(StaticLiteralArrayId::from_raw_checked(idx.0))
            }
            LiteralValue::NullValue(v) => StaticLiteralElem::NullValue(*v),
            LiteralValue::ArrayU1(_)
            | LiteralValue::ArrayU8(_)
            | LiteralValue::ArrayI8(_)
            | LiteralValue::ArrayU16(_)
            | LiteralValue::ArrayI16(_)
            | LiteralValue::ArrayU32(_)
            | LiteralValue::ArrayI32(_)
            | LiteralValue::ArrayU64(_)
            | LiteralValue::ArrayI64(_)
            | LiteralValue::ArrayF32(_)
            | LiteralValue::ArrayF64(_)
            | LiteralValue::ArrayString(_) => {
                return Err(Error::Malformed {
                    field: "literal_array",
                    context: "typed static ARRAY_* payload must be the sole item in LiteralArray"
                        .into(),
                });
            }
        };
        elems.push(elem);
    }

    Ok(if in_header_table {
        ctx.b.add_literal_array(elems)
    } else {
        ctx.b.add_unindexed_literal_array(elems)
    })
}

type LoweredMethodDebug = (StaticMethodDebugDef, Vec<Option<StaticStringId>>);

fn lower_static_method_debug(
    ctx: &mut StaticEncodeCtx<'_>,
    dbg: &MethodDebugInfo,
    insn_count: u32,
) -> Result<Option<LoweredMethodDebug>, Error> {
    let non_empty_str = |sid: StringId| ctx.pool.resolve(sid).is_some_and(|s| !s.is_empty());
    let has_content = !dbg.line_table.is_empty()
        || !dbg.column_table.is_empty()
        || !dbg.local_vars.is_empty()
        || !dbg.params.is_empty()
        || dbg.source_file.is_some_and(non_empty_str)
        || dbg.source_code.is_some_and(non_empty_str);
    if !has_content {
        return Ok(None);
    }

    let source_file = match dbg.source_file {
        Some(sf) if non_empty_str(sf) => Some(ctx.intern_sid(sf)?),
        _ => None,
    };
    let source_code = match dbg.source_code {
        Some(sc) if non_empty_str(sc) => Some(ctx.intern_sid(sc)?),
        _ => None,
    };

    let mut param_slots = Vec::with_capacity(dbg.params.len());
    for p in &dbg.params {
        let is_unnamed = !non_empty_str(p.name) && !non_empty_str(p.signature);
        if is_unnamed {
            param_slots.push(None);
        } else {
            param_slots.push(Some(ctx.intern_sid(p.name)?));
        }
    }

    let clamp_idx = |idx: u32| -> u32 {
        if insn_count == 0 {
            idx
        } else {
            idx.min(insn_count)
        }
    };

    let (line_start, line_slice) = match dbg.line_table.first() {
        Some(first) if clamp_idx(first.index) == 0 => (first.line, &dbg.line_table[1..]),
        Some(first) => (first.line, &dbg.line_table[..]),
        None => (0, &[][..]),
    };

    let mut lines = Vec::with_capacity(line_slice.len());
    for entry in line_slice {
        lines.push((clamp_idx(entry.index), entry.line));
    }
    let mut columns = Vec::with_capacity(dbg.column_table.len());
    for entry in &dbg.column_table {
        columns.push((clamp_idx(entry.index), entry.column));
    }
    let mut locals = Vec::with_capacity(dbg.local_vars.len());
    for lv in &dbg.local_vars {
        let name = ctx.intern_sid(lv.name)?;
        let type_name = ctx.intern_sid(lv.type_name)?;
        let type_signature = if lv.type_signature == lv.type_name {
            None
        } else {
            Some(ctx.intern_sid(lv.type_signature)?)
        };
        let start_insn = clamp_idx(lv.start);
        let end_insn = clamp_idx(lv.end).max(start_insn);
        locals.push(StaticDebugLocalDef {
            reg: lv.reg_number,
            name,
            type_name,
            type_signature,
            start_insn,
            end_insn,
        });
    }

    Ok(Some((
        StaticMethodDebugDef {
            line_start,
            source_file,
            source_code,
            param_names: Vec::new(),
            lines,
            columns,
            locals,
        },
        param_slots,
    )))
}

fn attach_class_annotations(
    ctx: &mut StaticEncodeCtx<'_>,
    owner_desc: StringId,
    cid: StaticClassId,
    anns: &Annotations,
    top_lit_count: usize,
) -> Result<(), Error> {
    for ann in &anns.compile_time {
        let aid = lower_static_annotation_tree(ctx, owner_desc, ann, top_lit_count)?;
        ctx.b.class_add_annotation(cid, aid);
    }
    for ann in &anns.runtime {
        let aid = lower_static_annotation_tree(ctx, owner_desc, ann, top_lit_count)?;
        ctx.b.class_add_runtime_annotation(cid, aid);
    }
    for ann in &anns.compile_time_type {
        let aid = lower_static_annotation_tree(ctx, owner_desc, ann, top_lit_count)?;
        ctx.b.class_add_type_annotation(cid, aid);
    }
    for ann in &anns.runtime_type {
        let aid = lower_static_annotation_tree(ctx, owner_desc, ann, top_lit_count)?;
        ctx.b.class_add_runtime_type_annotation(cid, aid);
    }
    Ok(())
}

fn attach_field_annotations(
    ctx: &mut StaticEncodeCtx<'_>,
    owner_desc: StringId,
    fid: StaticFieldId,
    anns: &Annotations,
    top_lit_count: usize,
) -> Result<(), Error> {
    for ann in &anns.compile_time {
        let aid = lower_static_annotation_tree(ctx, owner_desc, ann, top_lit_count)?;
        ctx.b.field_add_annotation(fid, aid);
    }
    for ann in &anns.runtime {
        let aid = lower_static_annotation_tree(ctx, owner_desc, ann, top_lit_count)?;
        ctx.b.field_add_runtime_annotation(fid, aid);
    }
    Ok(())
}

fn attach_method_annotations(
    ctx: &mut StaticEncodeCtx<'_>,
    owner_desc: StringId,
    mid: StaticMethodId,
    mth: &Method,
    top_lit_count: usize,
) -> Result<(), Error> {
    for ann in &mth.annotations.compile_time {
        let aid = lower_static_annotation_tree(ctx, owner_desc, ann, top_lit_count)?;
        ctx.b.method_add_annotation(mid, aid);
    }
    for ann in &mth.annotations.runtime {
        let aid = lower_static_annotation_tree(ctx, owner_desc, ann, top_lit_count)?;
        ctx.b.method_add_runtime_annotation(mid, aid);
    }
    for ann in &mth.annotations.compile_time_type {
        let aid = lower_static_annotation_tree(ctx, owner_desc, ann, top_lit_count)?;
        ctx.b.method_add_type_annotation(mid, aid);
    }
    for ann in &mth.annotations.runtime_type {
        let aid = lower_static_annotation_tree(ctx, owner_desc, ann, top_lit_count)?;
        ctx.b.method_add_runtime_type_annotation(mid, aid);
    }
    if !mth.param_annotations.compile_time.is_empty() {
        let mut per_param = Vec::with_capacity(mth.param_annotations.compile_time.len());
        for slot in &mth.param_annotations.compile_time {
            let mut slot_ids = Vec::with_capacity(slot.len());
            for ann in slot {
                slot_ids.push(lower_static_annotation_tree(
                    ctx,
                    owner_desc,
                    ann,
                    top_lit_count,
                )?);
            }
            per_param.push(slot_ids);
        }
        ctx.b.method_set_param_annotations(mid, per_param);
    }
    if !mth.param_annotations.runtime.is_empty() {
        let mut per_param = Vec::with_capacity(mth.param_annotations.runtime.len());
        for slot in &mth.param_annotations.runtime {
            let mut slot_ids = Vec::with_capacity(slot.len());
            for ann in slot {
                slot_ids.push(lower_static_annotation_tree(
                    ctx,
                    owner_desc,
                    ann,
                    top_lit_count,
                )?);
            }
            per_param.push(slot_ids);
        }
        ctx.b.method_set_runtime_param_annotations(mid, per_param);
    }
    Ok(())
}

/// Iteratively lower a potentially deeply-nested [`Annotation`] tree without
/// call-stack recursion, emitting leaf/child `AnnotationItem`s before parents.
fn lower_static_annotation_tree(
    ctx: &mut StaticEncodeCtx<'_>,
    owner_desc: StringId,
    root: &Annotation,
    top_lit_count: usize,
) -> Result<StaticAnnotationId, Error> {
    let mut nodes: Vec<&Annotation> = vec![root];
    let mut child_links: Vec<usize> = Vec::new();
    let mut node_link_start: Vec<usize> = Vec::new();

    let mut idx = 0usize;
    while idx < nodes.len() {
        node_link_start.push(child_links.len());
        let ann = nodes[idx];
        for elem in &ann.elements {
            match &elem.value {
                AnnotationValue::Annotation(child) => {
                    let c_idx = nodes.len();
                    nodes.push(child);
                    child_links.push(c_idx);
                }
                AnnotationValue::Array { tag, values } if *tag == AVT::ArrayAnnotation as u8 => {
                    for item in values {
                        match item {
                            AnnotationValue::Annotation(child) => {
                                let c_idx = nodes.len();
                                nodes.push(child);
                                child_links.push(c_idx);
                            }
                            _ => {
                                return Err(Error::Malformed {
                                    field: "annotation array element",
                                    context: "ArrayAnnotation ('Z') must contain Annotation items"
                                        .into(),
                                });
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        idx += 1;
    }

    let mut lowered_ids: Vec<Option<StaticAnnotationId>> = vec![None; nodes.len()];
    for i in (0..nodes.len()).rev() {
        let ann = nodes[i];
        let cls_id = ctx.ensure_class(ann.class_descriptor)?;
        let mut link_cur = node_link_start[i];
        let mut elements = Vec::with_capacity(ann.elements.len());
        for elem in &ann.elements {
            let name_id = ctx.intern_sid(elem.name)?;
            let value = lower_static_ann_elem_value(
                ctx,
                owner_desc,
                &elem.value,
                &child_links,
                &mut link_cur,
                &lowered_ids,
                top_lit_count,
            )?;
            elements.push(StaticAnnotationElem {
                name: name_id,
                value,
            });
        }
        lowered_ids[i] = Some(ctx.b.add_annotation(cls_id, elements));
    }

    lowered_ids[0].ok_or_else(|| Error::Malformed {
        field: "annotation",
        context: "missing root annotation handle".into(),
    })
}

fn resolve_mh_target(
    ctx: &StaticEncodeCtx<'_>,
    owner_desc: StringId,
    mh: &crate::annotation::ResolvedMethodHandle,
) -> Result<StaticMethodHandleTarget, Error> {
    if mh.handle_type.is_field_op() {
        let is_static = match mh.handle_type {
            MethodHandleType::PutStatic | MethodHandleType::GetStatic => Some(true),
            MethodHandleType::PutInstance | MethodHandleType::GetInstance => Some(false),
            _ => None,
        };
        let fid = ctx
            .entities
            .resolve_field(
                Some(owner_desc),
                mh.entity,
                mh.target_field,
                mh.entity_offset,
                is_static,
            )
            .ok_or_else(|| {
                Error::CodeRelocation(format!(
                    "unresolved annotation MethodHandle field {:?}",
                    ctx.pool.resolve(mh.entity).unwrap_or("?")
                ))
            })?;
        Ok(StaticMethodHandleTarget::Field(fid))
    } else {
        let mid = ctx
            .entities
            .resolve_method(mh.entity, mh.target_method, mh.entity_offset)
            .ok_or_else(|| {
                Error::CodeRelocation(format!(
                    "unresolved annotation MethodHandle method {:?}",
                    ctx.pool.resolve(mh.entity).unwrap_or("?")
                ))
            })?;
        Ok(StaticMethodHandleTarget::Method(mid))
    }
}

fn lower_static_ann_elem_value(
    ctx: &mut StaticEncodeCtx<'_>,
    owner_desc: StringId,
    val: &AnnotationValue,
    child_links: &[usize],
    link_cur: &mut usize,
    lowered_ids: &[Option<StaticAnnotationId>],
    top_lit_count: usize,
) -> Result<StaticAnnotationValue, Error> {
    match val {
        AnnotationValue::Bool(v) => Ok(StaticAnnotationValue::Bool(*v)),
        AnnotationValue::I8(v) => Ok(StaticAnnotationValue::I8(*v)),
        AnnotationValue::U8(v) => Ok(StaticAnnotationValue::U8(*v)),
        AnnotationValue::I16(v) => Ok(StaticAnnotationValue::I16(*v)),
        AnnotationValue::U16(v) => Ok(StaticAnnotationValue::U16(*v)),
        AnnotationValue::I32(v) => Ok(StaticAnnotationValue::I32(*v)),
        AnnotationValue::U32(v) => Ok(StaticAnnotationValue::U32(*v)),
        AnnotationValue::I64(v) => Ok(StaticAnnotationValue::I64(*v)),
        AnnotationValue::U64(v) => Ok(StaticAnnotationValue::U64(*v)),
        AnnotationValue::F32(v) => Ok(StaticAnnotationValue::F32(*v)),
        AnnotationValue::F64(v) => Ok(StaticAnnotationValue::F64(*v)),
        AnnotationValue::String(sid) => Ok(StaticAnnotationValue::String(ctx.intern_sid(*sid)?)),
        AnnotationValue::Record(sid) => Ok(StaticAnnotationValue::Record(ctx.ensure_class(*sid)?)),
        AnnotationValue::Method {
            name,
            method,
            offset,
        } => {
            let mid = ctx
                .entities
                .resolve_method(*name, *method, *offset)
                .ok_or_else(|| {
                    Error::CodeRelocation(format!(
                        "unresolved annotation method reference {:?}",
                        ctx.pool.resolve(*name).unwrap_or("?")
                    ))
                })?;
            Ok(StaticAnnotationValue::Method(mid))
        }
        AnnotationValue::Enum {
            name,
            field,
            offset,
        } => {
            let fid = ctx
                .entities
                .resolve_field(Some(owner_desc), *name, *field, *offset, Some(true))
                .ok_or_else(|| {
                    Error::CodeRelocation(format!(
                        "unresolved annotation enum field reference {:?}",
                        ctx.pool.resolve(*name).unwrap_or("?")
                    ))
                })?;
            Ok(StaticAnnotationValue::Enum(fid))
        }
        AnnotationValue::Annotation(_) => {
            let c_idx = child_links[*link_cur];
            *link_cur += 1;
            let aid = lowered_ids[c_idx].ok_or_else(|| Error::Malformed {
                field: "nested_annotation",
                context: "missing lowered child StaticAnnotationId".into(),
            })?;
            Ok(StaticAnnotationValue::Annotation(aid))
        }
        AnnotationValue::MethodHandle(mh) => Ok(StaticAnnotationValue::MethodHandle {
            handle_type: mh.handle_type as u8,
            target: resolve_mh_target(ctx, owner_desc, mh)?,
        }),
        AnnotationValue::LiteralArray(values) => {
            let lid = lower_static_literal_array(ctx, values, false, top_lit_count)?;
            Ok(StaticAnnotationValue::LiteralArray(lid))
        }
        AnnotationValue::Void => Ok(StaticAnnotationValue::Void),
        AnnotationValue::StringNullptr => Ok(StaticAnnotationValue::StringNullptr),
        AnnotationValue::Array { tag, values } => {
            let avt = AVT::try_from(*tag).map_err(|_| Error::Malformed {
                field: "annotation array element tag",
                context: format!("unknown annotation array tag {tag:#x}"),
            })?;
            match avt {
                AVT::Array => {
                    if !values.is_empty() {
                        return Err(Error::Malformed {
                            field: "annotation array element tag",
                            context: format!(
                                "untyped array tag 0x48 ('H') requires count == 0, got {}",
                                values.len()
                            ),
                        });
                    }
                    Ok(StaticAnnotationValue::EmptyArray)
                }
                AVT::ArrayU1 => {
                    let mut out = Vec::with_capacity(values.len());
                    for item in values {
                        match item {
                            AnnotationValue::Bool(v) => out.push(*v),
                            _ => return Err(array_elem_type_err(avt)),
                        }
                    }
                    Ok(StaticAnnotationValue::U1Array(out))
                }
                AVT::ArrayI8 => {
                    let mut out = Vec::with_capacity(values.len());
                    for item in values {
                        match item {
                            AnnotationValue::I8(v) => out.push(*v),
                            _ => return Err(array_elem_type_err(avt)),
                        }
                    }
                    Ok(StaticAnnotationValue::I8Array(out))
                }
                AVT::ArrayU8 => {
                    let mut out = Vec::with_capacity(values.len());
                    for item in values {
                        match item {
                            AnnotationValue::U8(v) => out.push(*v),
                            _ => return Err(array_elem_type_err(avt)),
                        }
                    }
                    Ok(StaticAnnotationValue::U8Array(out))
                }
                AVT::ArrayI16 => {
                    let mut out = Vec::with_capacity(values.len());
                    for item in values {
                        match item {
                            AnnotationValue::I16(v) => out.push(*v),
                            _ => return Err(array_elem_type_err(avt)),
                        }
                    }
                    Ok(StaticAnnotationValue::I16Array(out))
                }
                AVT::ArrayU16 => {
                    let mut out = Vec::with_capacity(values.len());
                    for item in values {
                        match item {
                            AnnotationValue::U16(v) => out.push(*v),
                            _ => return Err(array_elem_type_err(avt)),
                        }
                    }
                    Ok(StaticAnnotationValue::U16Array(out))
                }
                AVT::ArrayI32 => {
                    let mut out = Vec::with_capacity(values.len());
                    for item in values {
                        match item {
                            AnnotationValue::I32(v) => out.push(*v),
                            _ => return Err(array_elem_type_err(avt)),
                        }
                    }
                    Ok(StaticAnnotationValue::I32Array(out))
                }
                AVT::ArrayU32 => {
                    let mut out = Vec::with_capacity(values.len());
                    for item in values {
                        match item {
                            AnnotationValue::U32(v) => out.push(*v),
                            _ => return Err(array_elem_type_err(avt)),
                        }
                    }
                    Ok(StaticAnnotationValue::U32Array(out))
                }
                AVT::ArrayI64 => {
                    let mut out = Vec::with_capacity(values.len());
                    for item in values {
                        match item {
                            AnnotationValue::I64(v) => out.push(*v),
                            _ => return Err(array_elem_type_err(avt)),
                        }
                    }
                    Ok(StaticAnnotationValue::I64Array(out))
                }
                AVT::ArrayU64 => {
                    let mut out = Vec::with_capacity(values.len());
                    for item in values {
                        match item {
                            AnnotationValue::U64(v) => out.push(*v),
                            _ => return Err(array_elem_type_err(avt)),
                        }
                    }
                    Ok(StaticAnnotationValue::U64Array(out))
                }
                AVT::ArrayF32 => {
                    let mut out = Vec::with_capacity(values.len());
                    for item in values {
                        match item {
                            AnnotationValue::F32(v) => out.push(*v),
                            _ => return Err(array_elem_type_err(avt)),
                        }
                    }
                    Ok(StaticAnnotationValue::F32Array(out))
                }
                AVT::ArrayF64 => {
                    let mut out = Vec::with_capacity(values.len());
                    for item in values {
                        match item {
                            AnnotationValue::F64(v) => out.push(*v),
                            _ => return Err(array_elem_type_err(avt)),
                        }
                    }
                    Ok(StaticAnnotationValue::F64Array(out))
                }
                AVT::ArrayString => {
                    let mut out = Vec::with_capacity(values.len());
                    for item in values {
                        match item {
                            AnnotationValue::String(sid) => out.push(ctx.intern_sid(*sid)?),
                            _ => return Err(array_elem_type_err(avt)),
                        }
                    }
                    Ok(StaticAnnotationValue::StringArray(out))
                }
                AVT::ArrayRecord => {
                    let mut out = Vec::with_capacity(values.len());
                    for item in values {
                        match item {
                            AnnotationValue::Record(sid) => out.push(ctx.ensure_class(*sid)?),
                            _ => return Err(array_elem_type_err(avt)),
                        }
                    }
                    Ok(StaticAnnotationValue::RecordArray(out))
                }
                AVT::ArrayMethod => {
                    let mut out = Vec::with_capacity(values.len());
                    for item in values {
                        match item {
                            AnnotationValue::Method {
                                name,
                                method,
                                offset,
                            } => {
                                let mid = ctx
                                    .entities
                                    .resolve_method(*name, *method, *offset)
                                    .ok_or_else(|| {
                                        Error::CodeRelocation(format!(
                                            "unresolved annotation array method {:?}",
                                            ctx.pool.resolve(*name).unwrap_or("?")
                                        ))
                                    })?;
                                out.push(mid);
                            }
                            _ => return Err(array_elem_type_err(avt)),
                        }
                    }
                    Ok(StaticAnnotationValue::MethodArray(out))
                }
                AVT::ArrayEnum => {
                    let mut out = Vec::with_capacity(values.len());
                    for item in values {
                        match item {
                            AnnotationValue::Enum {
                                name,
                                field,
                                offset,
                            } => {
                                let fid = ctx
                                    .entities
                                    .resolve_field(
                                        Some(owner_desc),
                                        *name,
                                        *field,
                                        *offset,
                                        Some(true),
                                    )
                                    .ok_or_else(|| {
                                        Error::CodeRelocation(format!(
                                            "unresolved annotation array enum field {:?}",
                                            ctx.pool.resolve(*name).unwrap_or("?")
                                        ))
                                    })?;
                                out.push(fid);
                            }
                            _ => return Err(array_elem_type_err(avt)),
                        }
                    }
                    Ok(StaticAnnotationValue::EnumArray(out))
                }
                AVT::ArrayAnnotation => {
                    let mut out = Vec::with_capacity(values.len());
                    for _ in values {
                        let c_idx = child_links[*link_cur];
                        *link_cur += 1;
                        let aid = lowered_ids[c_idx].ok_or_else(|| Error::Malformed {
                            field: "nested_annotation",
                            context: "missing lowered child StaticAnnotationId in ArrayAnnotation"
                                .into(),
                        })?;
                        out.push(aid);
                    }
                    Ok(StaticAnnotationValue::AnnotationArray(out))
                }
                AVT::ArrayMethodHandle => {
                    let mut out = Vec::with_capacity(values.len());
                    for item in values {
                        match item {
                            AnnotationValue::MethodHandle(mh) => {
                                out.push((
                                    mh.handle_type as u8,
                                    resolve_mh_target(ctx, owner_desc, mh)?,
                                ));
                            }
                            _ => return Err(array_elem_type_err(avt)),
                        }
                    }
                    Ok(StaticAnnotationValue::MethodHandleArray(out))
                }
                _ => Err(Error::Malformed {
                    field: "annotation array element tag",
                    context: format!("tag {avt:?} ({tag:#x}) is not an annotation array tag"),
                }),
            }
        }
    }
}

#[inline]
fn array_elem_type_err(avt: AVT) -> Error {
    Error::Malformed {
        field: "annotation array element",
        context: format!("element variant does not match annotation array tag {avt:?}"),
    }
}

#[inline]
const fn static_lit_id_from_raw(raw: u32) -> StaticLiteralArrayId {
    StaticLiteralArrayId::from_raw_internal(raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_field(name: StringId, is_static: bool, offset: u32) -> Field {
        Field {
            name,
            offset,
            field_type: Type::I32,
            access_flags: if is_static {
                AccessFlags::PUBLIC | AccessFlags::STATIC
            } else {
                AccessFlags::PUBLIC
            },
            is_external: false,
            initial_value: None,
            annotations: Annotations::default(),
        }
    }

    #[test]
    fn static_entity_handles_scope_fields_by_owner_and_staticness() {
        let mut pool = StringPool::new();
        let cls_a = pool.get_or_intern("Lpkg/A;");
        let cls_b = pool.get_or_intern("Lpkg/B;");
        let cls_c = pool.get_or_intern("Lpkg/C;");
        let name_x = pool.get_or_intern("x");
        let name_only_b = pool.get_or_intern("only_b");

        let mut b = StaticAbcBuilder::new();
        let cid_a = b.add_class("Lpkg/A;", AccessFlags::PUBLIC);
        let cid_b = b.add_class("Lpkg/B;", AccessFlags::PUBLIC);
        let fid_a_static = b.add_field(
            cid_a,
            "x",
            StaticType::I32,
            AccessFlags::PUBLIC | AccessFlags::STATIC,
            None,
        );
        let fid_a_inst = b.add_field(cid_a, "x", StaticType::F64, AccessFlags::PUBLIC, None);
        let fid_b_static = b.add_field(
            cid_b,
            "x",
            StaticType::I32,
            AccessFlags::PUBLIC | AccessFlags::STATIC,
            None,
        );
        let fid_b_only = b.add_field(cid_b, "only_b", StaticType::I32, AccessFlags::PUBLIC, None);

        let mut handles = StaticEntityHandles::default();
        handles.insert_field(cls_a, &mk_field(name_x, true, 100), fid_a_static);
        handles.insert_field(cls_a, &mk_field(name_x, false, 104), fid_a_inst);
        handles.insert_field(cls_b, &mk_field(name_x, true, 200), fid_b_static);
        handles.insert_field(cls_b, &mk_field(name_only_b, false, 204), fid_b_only);

        // Exact `(owner, name, is_static)` resolves cleanly even when both static
        // and instance `x` exist on `A` and static `x` also exists on `B`.
        assert_eq!(
            handles.resolve_field(Some(cls_a), name_x, None, 0, Some(true)),
            Some(fid_a_static)
        );
        assert_eq!(
            handles.resolve_field(Some(cls_a), name_x, None, 0, Some(false)),
            Some(fid_a_inst)
        );
        assert_eq!(
            handles.resolve_field(Some(cls_b), name_x, None, 0, Some(true)),
            Some(fid_b_static)
        );

        // `(owner, name)` fallback without `is_static` succeeds ONLY when unambiguous
        // on `owner` (`cls_b` has only one `x`), and rejects ambiguous `cls_a` (`2` `x`s).
        assert_eq!(
            handles.resolve_field(Some(cls_b), name_x, None, 0, None),
            Some(fid_b_static)
        );
        assert_eq!(
            handles.resolve_field(Some(cls_a), name_x, None, 0, None),
            None
        );

        // Cross-class fallback from unrelated `cls_c` rejects ambiguous static `x`
        // (present on both `A` and `B`), while resolving globally unique `only_b`
        // and globally unique instance `x` (`(name_x, false)` exists only on `A`).
        assert_eq!(
            handles.resolve_field(Some(cls_c), name_x, None, 0, Some(true)),
            None
        );
        assert_eq!(
            handles.resolve_field(Some(cls_c), name_x, None, 0, Some(false)),
            Some(fid_a_inst)
        );
        assert_eq!(
            handles.resolve_field(Some(cls_c), name_only_b, None, 0, None),
            Some(fid_b_only)
        );
    }
}
