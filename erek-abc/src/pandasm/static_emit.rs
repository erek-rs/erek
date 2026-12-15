//! Static ArkTS 1.2 / `static_core` `pandasm` (`.pa`) text emitter (`#63`).
//!
//! Routed from [`super::emit_file`] / [`super::emit_file_to_writer`] strictly
//! when `file.dialect() == Some(Dialect::Static)`, leaving dynamic `pandasm`
//! emission 100% untouched. Matches `static_core/disassembler/disassembler.cpp`
//! (`ark_disasm`) syntax for `.language eTS`, `.array`, `.record`, `.function`,
//! `id_shift` call argument register trimming, and `.catch` / `.catchall`.

use std::collections::{BTreeMap, HashSet};
use std::io::{self, Write as _};

use crate::StringId;
use crate::isa::{
    STATIC_ETS_CCTOR_NAME, STATIC_ETS_CTOR_NAME, STATIC_ETS_DIRECTIVE_NAME, StaticBytecode,
    StaticBytecodeFlags, StaticEntityKind, StaticOperand,
};
use crate::model::{
    Annotation, AnnotationValue, Annotations, Class, Field, FieldIdx, FieldValue, File,
    LiteralArrayIdx, LiteralValue, Method, MethodBody, MethodIdx, StaticEntityRef,
};
use crate::string_pool::{StaticAnnBucket, StaticAnnKey, StaticAnnOwner};
use crate::types::{AccessFlags, AnnotationValueType, HasAccessFlags, SourceLang, Type};

use super::{alloc_label, file_name_by_path, format_g6, string_bytes};

const MAX_STATIC_LITERAL_STEPS: usize = 65_536;

/// Static `IsSystemType` (`static_core/disassembler/disassembler.cpp:326`):
/// array descriptors (`...[]`), synthetic `{...}`, and `_GLOBAL`.
#[inline]
fn is_static_system_type(record_name: &[u8]) -> bool {
    record_name.ends_with(b"]") || record_name.starts_with(b"{") || record_name == b"_GLOBAL"
}

fn static_prim_descriptor_name(b: u8) -> Option<&'static [u8]> {
    match b {
        b'Z' => Some(b"u1"),
        b'B' => Some(b"i8"),
        b'H' => Some(b"u8"),
        b'S' => Some(b"i16"),
        b'C' => Some(b"u16"),
        b'I' => Some(b"i32"),
        b'U' => Some(b"u32"),
        b'F' => Some(b"f32"),
        b'D' => Some(b"f64"),
        b'J' => Some(b"i64"),
        b'Q' => Some(b"u64"),
        b'V' => Some(b"void"),
        b'A' => Some(b"any"),
        _ => None,
    }
}

/// Iteratively demangle a `static_core` class/type descriptor (including
/// arbitrarily nested ArkTS 1.2 canonical union descriptors `{U...}` /
/// `L{U...};` and array ranks `[...`) into `pandasm` type syntax without
/// recursion.
fn static_record_pandasm_name(descriptor: &[u8]) -> Vec<u8> {
    struct UnionFrame {
        rank: usize,
        has_trailing_semi: bool,
        need_comma: bool,
    }

    if descriptor.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(descriptor.len());
    let mut union_stack: Vec<UnionFrame> = Vec::new();
    let mut pos = 0usize;

    while pos < descriptor.len() {
        if !union_stack.is_empty() && descriptor[pos] == b'}' {
            let Some(frame) = union_stack.pop() else {
                break;
            };
            pos += 1;
            if frame.has_trailing_semi && descriptor.get(pos) == Some(&b';') {
                pos += 1;
            }
            out.push(b'}');
            for _ in 0..frame.rank {
                out.extend_from_slice(b"[]");
            }
            if union_stack.is_empty() {
                break;
            }
            continue;
        }

        if let Some(top) = union_stack.last_mut() {
            if top.need_comma {
                out.push(b',');
            } else {
                top.need_comma = true;
            }
        }

        let mut rank = 0usize;
        while descriptor.get(pos) == Some(&b'[') {
            rank += 1;
            pos += 1;
        }

        if descriptor.get(pos..pos.saturating_add(3)) == Some(b"L{U") {
            pos += 3;
            out.extend_from_slice(b"{U");
            union_stack.push(UnionFrame {
                rank,
                has_trailing_semi: true,
                need_comma: false,
            });
            continue;
        }
        if descriptor.get(pos..pos.saturating_add(2)) == Some(b"{U") {
            pos += 2;
            out.extend_from_slice(b"{U");
            union_stack.push(UnionFrame {
                rank,
                has_trailing_semi: false,
                need_comma: false,
            });
            continue;
        }

        if descriptor.get(pos) == Some(&b'L') {
            pos += 1;
            if union_stack.is_empty() {
                // Top-level `L...;` descriptor (drop trailing `;` if present).
                let rem = &descriptor[pos..];
                let end = rem
                    .strip_suffix(b";")
                    .map_or(rem.len(), |stripped| stripped.len());
                for &ch in &rem[..end] {
                    out.push(if ch == b'/' { b'.' } else { ch });
                }
                pos = descriptor.len();
            } else {
                while pos < descriptor.len() && descriptor[pos] != b';' && descriptor[pos] != b'}' {
                    let ch = descriptor[pos];
                    out.push(if ch == b'/' { b'.' } else { ch });
                    pos += 1;
                }
                if descriptor.get(pos) == Some(&b';') {
                    pos += 1;
                }
            }
            for _ in 0..rank {
                out.extend_from_slice(b"[]");
            }
        } else if let Some(&b) = descriptor.get(pos)
            && let Some(prim) = static_prim_descriptor_name(b)
            && (!union_stack.is_empty() || rank > 0 || pos + 1 == descriptor.len())
        {
            pos += 1;
            out.extend_from_slice(prim);
            for _ in 0..rank {
                out.extend_from_slice(b"[]");
            }
        } else {
            // Bare non-descriptor fallback (e.g. `_GLOBAL`):
            while pos < descriptor.len() && (union_stack.is_empty() || descriptor[pos] != b'}') {
                let ch = descriptor[pos];
                out.push(if ch == b'/' { b'.' } else { ch });
                pos += 1;
            }
            for _ in 0..rank {
                out.extend_from_slice(b"[]");
            }
        }

        if union_stack.is_empty() {
            break;
        }
    }

    while let Some(frame) = union_stack.pop() {
        out.push(b'}');
        for _ in 0..frame.rank {
            out.extend_from_slice(b"[]");
        }
    }

    out
}

/// Escape C single-character sequences matching `static_core`'s
/// `pandasm` string literal printer (`\a`, `\b`, `\t`, `\n`, `\v`, `\f`, `\r`,
/// `\'`, `\?`, `\\`; double quotes `"` and non-ASCII MUTF-8 bytes pass raw).
fn write_static_escaped_str(bytes: &[u8], out: &mut Vec<u8>) {
    for &b in bytes {
        match b {
            0x07 => out.extend_from_slice(b"\\a"),
            0x08 => out.extend_from_slice(b"\\b"),
            b'\t' => out.extend_from_slice(b"\\t"),
            b'\n' => out.extend_from_slice(b"\\n"),
            0x0b => out.extend_from_slice(b"\\v"),
            0x0c => out.extend_from_slice(b"\\f"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\'' => out.extend_from_slice(b"\\'"),
            b'?' => out.extend_from_slice(b"\\?"),
            b'\\' => out.extend_from_slice(b"\\\\"),
            other => out.push(other),
        }
    }
}

fn static_ann_array_component_type(tag: u8) -> Option<&'static str> {
    use AnnotationValueType as AVT;
    match AVT::try_from(tag).ok()? {
        AVT::Array => None,
        AVT::ArrayU1 => Some("u1"),
        AVT::ArrayI8 => Some("i8"),
        AVT::ArrayU8 => Some("u8"),
        AVT::ArrayI16 => Some("i16"),
        AVT::ArrayU16 => Some("u16"),
        AVT::ArrayI32 => Some("i32"),
        AVT::ArrayU32 => Some("u32"),
        AVT::ArrayI64 => Some("i64"),
        AVT::ArrayU64 => Some("u64"),
        AVT::ArrayF32 => Some("f32"),
        AVT::ArrayF64 => Some("f64"),
        AVT::ArrayString => Some("string"),
        AVT::ArrayRecord => Some("record"),
        AVT::ArrayMethod => Some("method"),
        AVT::ArrayEnum => Some("enum"),
        AVT::ArrayAnnotation => Some("annotation"),
        _ => None,
    }
}

fn static_language_directive(file: &File) -> &'static str {
    let mut saw_ecma = false;
    for cls in file.classes.values() {
        if !cls.is_external {
            if cls.source_lang == SourceLang::ArkTs {
                return STATIC_ETS_DIRECTIVE_NAME;
            }
            if cls.source_lang == SourceLang::EcmaScript {
                saw_ecma = true;
            }
        }
        for m in &cls.methods {
            if !m.is_external && m.source_lang == SourceLang::ArkTs {
                return STATIC_ETS_DIRECTIVE_NAME;
            }
            if !m.is_external && m.source_lang == SourceLang::EcmaScript {
                saw_ecma = true;
            }
        }
    }
    if saw_ecma {
        "ECMAScript"
    } else {
        "PandaAssembly"
    }
}

fn rename_ctor_segment(raw_name: &[u8]) -> (Vec<u8>, bool, bool) {
    if raw_name == STATIC_ETS_CTOR_NAME.as_bytes() || raw_name == b".ctor" {
        (b"_ctor_".to_vec(), true, false)
    } else if raw_name == STATIC_ETS_CCTOR_NAME.as_bytes() || raw_name == b".cctor" {
        (b"_cctor_".to_vec(), false, true)
    } else {
        (raw_name.to_vec(), false, false)
    }
}

struct StaticCatchLine {
    exception_record: Vec<u8>,
    try_begin: String,
    try_end: String,
    catch_begin: String,
    catch_end: String,
}

struct StaticFnHeader {
    full_name: Vec<u8>,
    return_type: String,
    params: Vec<Vec<u8>>,
    is_static: bool,
    is_external: bool,
    is_ctor: bool,
    is_cctor: bool,
}

impl StaticFnHeader {
    fn signature(&self) -> Vec<u8> {
        let mut sig = self.full_name.clone();
        sig.extend_from_slice(b":(");
        for (i, p) in self.params.iter().enumerate() {
            if i > 0 {
                sig.push(b',');
            }
            sig.extend_from_slice(p);
        }
        sig.push(b')');
        sig
    }
}

struct StaticEmitter<'f> {
    file: &'f File,
    methods: Vec<crate::model::MethodEntry<'f>>,
    fields: Vec<crate::model::FieldEntry<'f>>,
    string_type_name: String,
    is_ets_lang: bool,
}

impl<'f> StaticEmitter<'f> {
    fn new(file: &'f File) -> Self {
        let methods = file.method_table();
        let fields = file.field_table();
        let lang = static_language_directive(file);
        let is_ets_lang = lang == STATIC_ETS_DIRECTIVE_NAME;
        let string_type_name = if is_ets_lang {
            "std.core.String".to_owned()
        } else {
            "panda.String".to_owned()
        };
        Self {
            file,
            methods,
            fields,
            string_type_name,
            is_ets_lang,
        }
    }

    #[inline]
    fn str_bytes(&self, sid: StringId) -> Vec<u8> {
        string_bytes(self.file, sid)
    }

    #[inline]
    fn class_name(&self, desc: StringId) -> Vec<u8> {
        static_record_pandasm_name(&self.str_bytes(desc))
    }

    fn type_name_bytes(&self, ty: &Type) -> Vec<u8> {
        match ty {
            Type::Void => b"void".to_vec(),
            Type::Bool => b"u1".to_vec(),
            Type::I8 => b"i8".to_vec(),
            Type::U8 => b"u8".to_vec(),
            Type::I16 => b"i16".to_vec(),
            Type::U16 => b"u16".to_vec(),
            Type::I32 => b"i32".to_vec(),
            Type::U32 => b"u32".to_vec(),
            Type::F32 => b"f32".to_vec(),
            Type::F64 => b"f64".to_vec(),
            Type::I64 => b"i64".to_vec(),
            Type::U64 => b"u64".to_vec(),
            Type::Tagged => b"any".to_vec(),
            Type::Reference(sid) => self.class_name(*sid),
        }
    }

    fn full_member_name(&self, owner_desc: StringId, member_raw: &[u8]) -> Vec<u8> {
        let cls = self.class_name(owner_desc);
        if is_static_system_type(&cls) {
            member_raw.to_vec()
        } else {
            let mut full = cls;
            full.push(b'.');
            full.extend_from_slice(member_raw);
            full
        }
    }

    fn build_fn_header(
        &self,
        owner_desc: StringId,
        class: &Class,
        method: &Method,
    ) -> StaticFnHeader {
        let raw_name = self.str_bytes(method.name);
        let (renamed, is_ctor, is_cctor) = rename_ctor_segment(&raw_name);
        let full_name = self.full_member_name(owner_desc, &renamed);
        let is_static = method.is_static();

        let mut params = Vec::with_capacity(method.arg_types.len() + usize::from(!is_static));
        if !is_static {
            params.push(self.class_name(class.descriptor));
        }
        for arg_ty in &method.arg_types {
            params.push(self.type_name_bytes(arg_ty));
        }
        let return_type = String::from_utf8_lossy(
            &self.type_name_bytes(&method.return_type.unwrap_or(Type::Void)),
        )
        .into_owned();

        StaticFnHeader {
            full_name,
            return_type,
            params,
            is_static,
            is_external: method.is_external,
            is_ctor,
            is_cctor,
        }
    }

    fn method_signature_by_idx(&self, idx: MethodIdx) -> Vec<u8> {
        if let Some(&entry) = self.methods.get(idx.index()) {
            return self
                .build_fn_header(entry.class_descriptor, entry.class, entry.method)
                .signature();
        }
        format!("!invalid:method:{:#x}:()", idx.0).into_bytes()
    }

    fn field_name_by_idx(&self, idx: FieldIdx, name_only: bool) -> Vec<u8> {
        if let Some(&entry) = self.fields.get(idx.index()) {
            let raw = self.str_bytes(entry.field.name);
            let short = file_name_by_path(&raw);
            if name_only {
                return short.to_vec();
            }
            return self.full_member_name(entry.class_descriptor, short);
        }
        format!("!invalid:field:{:#x}", idx.0).into_bytes()
    }

    fn emit_to_writer<W: io::Write>(&self, source_name: &str, out: &mut W) -> io::Result<()> {
        write!(out, "# source binary: {source_name}\n\n")?;
        writeln!(out, ".language {}\n", static_language_directive(self.file))?;

        // 1. LITERALS (`.array array_<idx> ...`, sorted lexicographically by key
        //    matching `std::map<std::string, pandasm::LiteralArray>`)
        let mut literal_entries: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        for (idx, la) in self.file.literal_arrays.iter().enumerate() {
            let mut buf = Vec::new();
            self.emit_literal_array(idx, &la.values, &mut buf);
            if !buf.is_empty() {
                literal_entries.insert(idx.to_string(), buf);
            }
        }
        for rendered in literal_entries.values() {
            out.write_all(rendered)?;
        }
        if !literal_entries.is_empty() {
            out.write_all(b"\n")?;
        }
        let mut scratch = Vec::new();

        // 2. RECORDS (`.record ...`, sorted deterministically by demangled record name)
        let mut records: BTreeMap<Vec<u8>, (StringId, &'f Class)> = BTreeMap::new();
        let mut static_fns: BTreeMap<Vec<u8>, (StringId, &'f Class, &'f Method)> = BTreeMap::new();
        let mut instance_fns: BTreeMap<Vec<u8>, (StringId, &'f Class, &'f Method)> =
            BTreeMap::new();

        let mut sorted_classes: Vec<(Vec<u8>, StringId, &'f Class, usize)> =
            Vec::with_capacity(self.file.classes.len());
        let mut method_base_idx = 0usize;
        for (&desc, cls) in &self.file.classes {
            sorted_classes.push((self.str_bytes(desc), desc, cls, method_base_idx));
            method_base_idx += cls.methods.len();
        }
        sorted_classes.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        // Match upstream `ark_disasm` (`AddMethodToTables`): external methods
        // present in `RegionHeader::method_idx` (e.g. left unreferenced after
        // `arkbytecodeopt` folds `StringBuilder`) are only emitted when actually
        // referenced by non-external method bodies, literal arrays, or emitted
        // annotations.
        let ext_method_referenced = self.collect_referenced_method_mask();

        for &(_, desc, cls, cls_method_base) in &sorted_classes {
            let rec_name = self.class_name(desc);
            if !is_static_system_type(&rec_name) {
                records.entry(rec_name).or_insert((desc, cls));
            }
            for (m_i, method) in cls.methods.iter().enumerate() {
                if method.is_external
                    && !ext_method_referenced
                        .get(cls_method_base + m_i)
                        .copied()
                        .unwrap_or(false)
                {
                    continue;
                }
                let hdr = self.build_fn_header(desc, cls, method);
                let sig = hdr.signature();
                if hdr.is_static {
                    static_fns.entry(sig).or_insert((desc, cls, method));
                } else {
                    instance_fns.entry(sig).or_insert((desc, cls, method));
                }
            }
        }

        // Collect first-seen instruction walk order for external `FieldIdx`s so
        // foreign `.record <external> { ... }` field lists match `ark_disasm`'s
        // on-demand `GetFieldId` insertion order.
        let mut ext_field_first_seen: HashSet<usize> = HashSet::new();
        let mut ext_fields_by_owner: BTreeMap<StringId, Vec<&'f Field>> = BTreeMap::new();
        for &(_, _, cls, _) in &sorted_classes {
            if cls.is_external {
                continue;
            }
            for method in &cls.methods {
                let Some(body) = &method.body else {
                    continue;
                };
                let Some(ents) = body.static_entities() else {
                    continue;
                };
                for bc in body.static_bytecodes().iter() {
                    let (ops, len) = bc.entity_operands_inline();
                    for &(kind, id) in &ops[..len] {
                        if kind == StaticEntityKind::FieldId
                            && let Some(&StaticEntityRef::Field(fidx)) = ents.get(&(kind, id.0))
                            && let Some(&fentry) = self.fields.get(fidx.index())
                            && fentry.class.is_external
                            && ext_field_first_seen.insert(fidx.index())
                        {
                            ext_fields_by_owner
                                .entry(fentry.class_descriptor)
                                .or_default()
                                .push(fentry.field);
                        }
                    }
                }
            }
        }

        for (rec_name, &(desc, cls)) in &records {
            scratch.clear();
            self.emit_record(
                rec_name,
                cls,
                ext_fields_by_owner.get(&desc).map(Vec::as_slice),
                &mut scratch,
            );
            if !scratch.is_empty() {
                out.write_all(&scratch)?;
            }
        }

        // 3. METHODS (`.function ...`, static functions then instance functions)
        let mut insn_buf = Vec::new();
        let mut insn_ranges = Vec::new();
        for &(desc, cls, method) in static_fns.values().chain(instance_fns.values()) {
            scratch.clear();
            self.emit_method(
                desc,
                cls,
                method,
                &mut insn_buf,
                &mut insn_ranges,
                &mut scratch,
            );
            out.write_all(&scratch)?;
        }

        Ok(())
    }

    fn collect_referenced_method_mask(&self) -> Vec<bool> {
        let mut used = vec![false; self.methods.len()];
        let mark_lit_values = |vals: &[LiteralValue], mask: &mut [bool]| {
            for v in vals {
                if let LiteralValue::Method(midx)
                | LiteralValue::GeneratorMethod(midx)
                | LiteralValue::AsyncGeneratorMethod(midx)
                | LiteralValue::AsyncMethod(midx)
                | LiteralValue::Getter(midx)
                | LiteralValue::Setter(midx) = v
                    && let Some(slot) = mask.get_mut(midx.index())
                {
                    *slot = true;
                }
            }
        };
        let mark_anns = |anns: &Annotations, mask: &mut [bool]| {
            let mut stack: Vec<&Annotation> = Vec::new();
            for list in [
                &anns.runtime,
                &anns.compile_time,
                &anns.runtime_type,
                &anns.compile_time_type,
            ] {
                for root in list {
                    stack.push(root);
                }
            }
            while let Some(ann) = stack.pop() {
                for elem in &ann.elements {
                    match &elem.value {
                        AnnotationValue::Method {
                            method: Some(midx), ..
                        } => {
                            if let Some(slot) = mask.get_mut(midx.index()) {
                                *slot = true;
                            }
                        }
                        AnnotationValue::MethodHandle(mh) => {
                            if let Some(midx) = mh.target_method
                                && let Some(slot) = mask.get_mut(midx.index())
                            {
                                *slot = true;
                            }
                        }
                        AnnotationValue::LiteralArray(vals) => mark_lit_values(vals, mask),
                        AnnotationValue::Annotation(child) => stack.push(child),
                        AnnotationValue::Array { values, .. } => {
                            for item in values {
                                match item {
                                    AnnotationValue::Method {
                                        method: Some(midx), ..
                                    } => {
                                        if let Some(slot) = mask.get_mut(midx.index()) {
                                            *slot = true;
                                        }
                                    }
                                    AnnotationValue::MethodHandle(mh) => {
                                        if let Some(midx) = mh.target_method
                                            && let Some(slot) = mask.get_mut(midx.index())
                                        {
                                            *slot = true;
                                        }
                                    }
                                    AnnotationValue::LiteralArray(vals) => {
                                        mark_lit_values(vals, mask);
                                    }
                                    AnnotationValue::Annotation(child) => stack.push(child),
                                    _ => {}
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        };

        for la in &self.file.literal_arrays {
            mark_lit_values(&la.values, &mut used);
        }
        for cls in self.file.classes.values() {
            if cls.is_external {
                continue;
            }
            if self.is_ets_lang {
                mark_anns(&cls.annotations, &mut used);
            }
            for field in &cls.fields {
                if !field.is_external && self.is_ets_lang {
                    mark_anns(&field.annotations, &mut used);
                }
            }
            for method in &cls.methods {
                if method.is_external {
                    continue;
                }
                if !method.is_static() && self.is_ets_lang {
                    mark_anns(&method.annotations, &mut used);
                }
                if let Some(body) = &method.body
                    && let Some(ents) = body.static_entities()
                {
                    for bc in body.static_bytecodes().iter() {
                        let (ops, len) = bc.entity_operands_inline();
                        for &(kind, id) in &ops[..len] {
                            if kind == StaticEntityKind::MethodId
                                && let Some(&StaticEntityRef::Method(midx)) =
                                    ents.get(&(kind, id.0))
                                && let Some(slot) = used.get_mut(midx.index())
                            {
                                *slot = true;
                            }
                        }
                    }
                }
            }
        }
        used
    }

    fn emit_literal_array(&self, idx: usize, values: &[LiteralValue], out: &mut Vec<u8>) {
        if values.is_empty() {
            return;
        }
        // Homogeneous typed static array (`[first]` is `LiteralValue::Array*`).
        if values.len() == 1 {
            match &values[0] {
                LiteralValue::ArrayU1(elems) => {
                    let _ = write!(out, ".array array_{idx} u1 {} {{", elems.len());
                    for &x in elems {
                        let _ = write!(out, " {}", u8::from(x));
                    }
                    out.extend_from_slice(b" }\n");
                    return;
                }
                LiteralValue::ArrayU8(elems) => {
                    let _ = write!(out, ".array array_{idx} u8 {} {{", elems.len());
                    for &x in elems {
                        let _ = write!(out, " {x}");
                    }
                    out.extend_from_slice(b" }\n");
                    return;
                }
                LiteralValue::ArrayI8(elems) => {
                    let _ = write!(out, ".array array_{idx} i8 {} {{", elems.len());
                    for &x in elems {
                        let _ = write!(out, " {x}");
                    }
                    out.extend_from_slice(b" }\n");
                    return;
                }
                LiteralValue::ArrayU16(elems) => {
                    let _ = write!(out, ".array array_{idx} u16 {} {{", elems.len());
                    for &x in elems {
                        let _ = write!(out, " {x}");
                    }
                    out.extend_from_slice(b" }\n");
                    return;
                }
                LiteralValue::ArrayI16(elems) => {
                    let _ = write!(out, ".array array_{idx} i16 {} {{", elems.len());
                    for &x in elems {
                        let _ = write!(out, " {x}");
                    }
                    out.extend_from_slice(b" }\n");
                    return;
                }
                LiteralValue::ArrayU32(elems) => {
                    let _ = write!(out, ".array array_{idx} u32 {} {{", elems.len());
                    for &x in elems {
                        let _ = write!(out, " {x}");
                    }
                    out.extend_from_slice(b" }\n");
                    return;
                }
                LiteralValue::ArrayI32(elems) => {
                    let _ = write!(out, ".array array_{idx} i32 {} {{", elems.len());
                    for &x in elems {
                        let _ = write!(out, " {x}");
                    }
                    out.extend_from_slice(b" }\n");
                    return;
                }
                LiteralValue::ArrayU64(elems) => {
                    let _ = write!(out, ".array array_{idx} u64 {} {{", elems.len());
                    for &x in elems {
                        let _ = write!(out, " {x}");
                    }
                    out.extend_from_slice(b" }\n");
                    return;
                }
                LiteralValue::ArrayI64(elems) => {
                    let _ = write!(out, ".array array_{idx} i64 {} {{", elems.len());
                    for &x in elems {
                        let _ = write!(out, " {x}");
                    }
                    out.extend_from_slice(b" }\n");
                    return;
                }
                LiteralValue::ArrayF32(elems) => {
                    let _ = write!(out, ".array array_{idx} f32 {} {{", elems.len());
                    for &x in elems {
                        out.push(b' ');
                        out.extend_from_slice(format_g6(f64::from(x)).as_bytes());
                    }
                    out.extend_from_slice(b" }\n");
                    return;
                }
                LiteralValue::ArrayF64(elems) => {
                    let _ = write!(out, ".array array_{idx} f64 {} {{", elems.len());
                    for &x in elems {
                        out.push(b' ');
                        out.extend_from_slice(format_g6(x).as_bytes());
                    }
                    out.extend_from_slice(b" }\n");
                    return;
                }
                LiteralValue::ArrayString(elems) => {
                    let _ = write!(
                        out,
                        ".array array_{idx} {} {} {{",
                        self.string_type_name,
                        elems.len()
                    );
                    for &sid in elems {
                        out.extend_from_slice(b" \"");
                        write_static_escaped_str(&self.str_bytes(sid), out);
                        out.push(b'"');
                    }
                    out.extend_from_slice(b" }\n");
                    return;
                }
                _ => {}
            }
        }

        let has_visible = values
            .iter()
            .any(|v| !matches!(v, LiteralValue::Integer8(_)));
        if !has_visible {
            return;
        }
        let _ = writeln!(out, ".array array_{idx} {{");
        for v in values {
            if matches!(v, LiteralValue::Integer8(_)) {
                continue;
            }
            out.push(b'\t');
            match v {
                LiteralValue::Bool(b) => {
                    let _ = writeln!(out, "u1 {}", u8::from(*b));
                }
                LiteralValue::Integer(n) => {
                    let _ = writeln!(out, "i32 {}", *n as i32);
                }
                LiteralValue::BigInt(n) => {
                    let _ = writeln!(out, "i64 {n}");
                }
                LiteralValue::Float(f) => {
                    let _ = writeln!(out, "f32 {}", format_g6(f64::from(*f)));
                }
                LiteralValue::Double(d) => {
                    let _ = writeln!(out, "f64 {}", format_g6(*d));
                }
                LiteralValue::String(sid) | LiteralValue::EtsImplements(sid) => {
                    let _ = write!(out, "{} \"", self.string_type_name);
                    write_static_escaped_str(&self.str_bytes(*sid), out);
                    out.extend_from_slice(b"\"\n");
                }
                LiteralValue::Method(midx) => {
                    out.extend_from_slice(b"method ");
                    out.extend_from_slice(&self.method_signature_by_idx(*midx));
                    out.push(b'\n');
                }
                LiteralValue::GeneratorMethod(midx) => {
                    out.extend_from_slice(b"generator_method ");
                    out.extend_from_slice(&self.method_signature_by_idx(*midx));
                    out.push(b'\n');
                }
                LiteralValue::AsyncGeneratorMethod(midx) => {
                    out.extend_from_slice(b"async_generator_method ");
                    out.extend_from_slice(&self.method_signature_by_idx(*midx));
                    out.push(b'\n');
                }
                LiteralValue::AsyncMethod(midx) => {
                    out.extend_from_slice(b"async_method ");
                    out.extend_from_slice(&self.method_signature_by_idx(*midx));
                    out.push(b'\n');
                }
                LiteralValue::Getter(midx) => {
                    out.extend_from_slice(b"getter ");
                    out.extend_from_slice(&self.method_signature_by_idx(*midx));
                    out.push(b'\n');
                }
                LiteralValue::Setter(midx) => {
                    out.extend_from_slice(b"setter ");
                    out.extend_from_slice(&self.method_signature_by_idx(*midx));
                    out.push(b'\n');
                }
                LiteralValue::Accessor(a) => {
                    let _ = writeln!(out, "accessor {}", i16::from(*a as i8));
                }
                LiteralValue::MethodAffiliate(a) => {
                    let _ = writeln!(out, "method_affiliate {a}");
                }
                LiteralValue::NullValue(n) => {
                    let _ = writeln!(out, "nullvalue {}", i16::from(*n as i8));
                }
                LiteralValue::LiteralArray(child) | LiteralValue::LiteralBufferIndex(child) => {
                    if let Some(off) = self
                        .file
                        .literal_arrays
                        .get(child.index())
                        .and_then(|la| la.source_offset)
                    {
                        let _ = writeln!(out, "lit_offset 0x{off:x}, ");
                    } else {
                        let _ = writeln!(out, "lit_offset array_{}", child.0);
                    }
                }
                LiteralValue::BuiltinTypeIndex(b) => {
                    let _ = writeln!(out, "builtin_type {b}");
                }
                LiteralValue::Integer8(_) => {}
                _ => {
                    let _ = writeln!(out, "any 0");
                }
            }
        }
        out.extend_from_slice(b"}\n");
    }

    fn emit_record(
        &self,
        rec_name: &[u8],
        cls: &Class,
        seen_ext_fields: Option<&[&'f Field]>,
        out: &mut Vec<u8>,
    ) {
        out.extend_from_slice(b".record ");
        out.extend_from_slice(rec_name);

        let mut attrs: Vec<Vec<u8>> = Vec::new();
        if cls.is_external {
            attrs.push(b"external".to_vec());
        } else {
            let flags = cls.access_flags;
            if flags.contains(AccessFlags::ANNOTATION) {
                attrs.push(b"ets.annotation".to_vec());
            }
            if flags.contains(AccessFlags::ENUM) {
                attrs.push(b"ets.enum".to_vec());
            }
            if flags.contains(AccessFlags::ABSTRACT) {
                attrs.push(b"ets.abstract".to_vec());
            }
            if flags.contains(AccessFlags::INTERFACE) {
                attrs.push(b"ets.interface".to_vec());
            }
            if flags.contains(AccessFlags::SYNTHETIC) {
                attrs.push(b"ets.synthetic".to_vec());
            }
            if flags.contains(AccessFlags::FINAL) {
                attrs.push(b"final".to_vec());
            }
            for &iface in &cls.interfaces {
                let mut a = b"ets.implements=".to_vec();
                a.extend_from_slice(&self.class_name(iface));
                attrs.push(a);
            }
            if let Some(sup) = cls.super_class {
                let mut a = b"ets.extends=".to_vec();
                a.extend_from_slice(&self.class_name(sup));
                attrs.push(a);
            }
            if flags.contains(AccessFlags::PUBLIC) {
                attrs.push(b"access.record=public".to_vec());
            } else if flags.contains(AccessFlags::PROTECTED) {
                attrs.push(b"access.record=protected".to_vec());
            } else if flags.contains(AccessFlags::PRIVATE) {
                attrs.push(b"access.record=private".to_vec());
            }
            if self.is_ets_lang {
                self.append_annotations_attrs(
                    StaticAnnOwner::Class(cls.descriptor),
                    &cls.annotations,
                    &mut attrs,
                );
            }
        }

        if !attrs.is_empty() {
            out.extend_from_slice(b" <");
            for (i, a) in attrs.iter().enumerate() {
                if i > 0 {
                    out.extend_from_slice(b", ");
                }
                out.extend_from_slice(a);
            }
            out.push(b'>');
        }

        if cls.is_external && cls.fields.is_empty() {
            out.extend_from_slice(b"\n\n");
            return;
        }

        out.extend_from_slice(b" {\n");
        let ordered_ext_fields: Vec<&Field>;
        let fields_iter: &[&Field] = if cls.is_external && cls.fields.len() > 1 {
            let mut list: Vec<&Field> = Vec::with_capacity(cls.fields.len());
            let mut included_ptrs: HashSet<usize> = HashSet::with_capacity(cls.fields.len());
            if let Some(seen) = seen_ext_fields {
                for &fl in seen {
                    if included_ptrs.insert(std::ptr::from_ref(fl) as usize) {
                        list.push(fl);
                    }
                }
            }
            for fl in &cls.fields {
                if included_ptrs.insert(std::ptr::from_ref(fl) as usize) {
                    list.push(fl);
                }
            }
            ordered_ext_fields = list;
            &ordered_ext_fields
        } else {
            ordered_ext_fields = cls.fields.iter().collect();
            &ordered_ext_fields
        };

        // Match upstream `Disassembler::SerializeFields`: one `std::stringstream`
        // (`fieldOs`) is reused across all fields of a `.record` without resetting
        // `fmtflags`, so any `i8`/`u8`/`u32` initializer (`std::hex`) leaves the
        // stream in hex mode for subsequent integer field initializers in the same
        // `.record`.
        let mut field_stream_hex = false;
        for &field in fields_iter {
            out.push(b'\t');
            out.extend_from_slice(&self.type_name_bytes(&field.field_type));
            out.push(b' ');
            let fname = self.str_bytes(field.name);
            out.extend_from_slice(file_name_by_path(&fname));
            if field.initial_value.is_some() {
                self.emit_field_value(field, &mut field_stream_hex, out);
            }
            self.emit_field_attrs(field, out);
            out.push(b'\n');
        }
        out.extend_from_slice(b"}\n\n");
    }

    fn emit_field_attrs(&self, field: &Field, out: &mut Vec<u8>) {
        let mut attrs: Vec<Vec<u8>> = Vec::new();
        let flags = field.access_flags;
        if flags.contains(AccessFlags::FINAL) {
            attrs.push(b"final".to_vec());
        }
        if flags.contains(AccessFlags::STATIC) {
            attrs.push(b"static".to_vec());
        }
        if field.is_external {
            attrs.push(b"external".to_vec());
        }
        if flags.contains(AccessFlags::VOLATILE) {
            attrs.push(b"volatile".to_vec());
        }
        if flags.contains(AccessFlags::SYNTHETIC) {
            attrs.push(b"ets.synthetic".to_vec());
        }
        if flags.contains(AccessFlags::PUBLIC) {
            attrs.push(b"access.field=public".to_vec());
        } else if flags.contains(AccessFlags::PROTECTED) {
            attrs.push(b"access.field=protected".to_vec());
        } else if flags.contains(AccessFlags::PRIVATE) {
            attrs.push(b"access.field=private".to_vec());
        }
        if !field.is_external && self.is_ets_lang {
            self.append_annotations_attrs(
                StaticAnnOwner::Field(field.offset),
                &field.annotations,
                &mut attrs,
            );
        }
        if !attrs.is_empty() {
            out.extend_from_slice(b" <");
            for (i, a) in attrs.iter().enumerate() {
                if i > 0 {
                    out.extend_from_slice(b", ");
                }
                out.extend_from_slice(a);
            }
            out.push(b'>');
        }
    }

    fn emit_field_value(&self, field: &Field, field_stream_hex: &mut bool, out: &mut Vec<u8>) {
        // Match `static_core/disassembler/disassembler.cpp` (`FillFieldValue` /
        // `SerializeFieldValue`): only `u1`, `i8`, `u8`, `i32`, `u32`, `f64`,
        // `String`, and array literal references render `= <val>`; `i16`, `u16`,
        // `i64`, `u64`, and `f32` initial values are intentionally omitted by
        // upstream `ark_disasm`, and `i8`/`u8`/`u32` switch the per-record
        // `fieldOs` stream permanently to `std::hex`.
        match (&field.field_type, &field.initial_value) {
            (Type::Bool, Some(FieldValue::I32(v))) => {
                let _ = write!(out, " = {}", u8::from(*v != 0));
            }
            (Type::U8, Some(FieldValue::I32(v))) => {
                *field_stream_hex = true;
                let _ = write!(out, " = 0x{:x}", u32::from(*v as u8));
            }
            (Type::I8, Some(FieldValue::I32(v))) => {
                *field_stream_hex = true;
                let _ = write!(out, " = 0x{:x}", (i32::from(*v as i8)) as u32);
            }
            (Type::U32, Some(FieldValue::I32(v))) => {
                *field_stream_hex = true;
                let _ = write!(out, " = 0x{:x}", *v as u32);
            }
            (Type::I32 | Type::Tagged, Some(FieldValue::I32(v))) => {
                if *field_stream_hex {
                    let _ = write!(out, " = {:x}", *v as u32);
                } else {
                    let _ = write!(out, " = {v}");
                }
            }
            (Type::F64, Some(FieldValue::F64(v))) => {
                let _ = write!(out, " = {}", format_g6(*v));
            }
            (Type::Reference(_), Some(FieldValue::String(sid))) => {
                out.extend_from_slice(b" = \"");
                write_static_escaped_str(&self.str_bytes(*sid), out);
                out.push(b'"');
            }
            (Type::Reference(_), Some(FieldValue::LiteralArrayRef { index, .. })) => {
                out.extend_from_slice(b" = ");
                self.dump_inline_literal_array(*index, *field_stream_hex, out);
            }
            _ => {}
        }
    }

    fn dump_inline_literal_array(
        &self,
        root_idx: LiteralArrayIdx,
        field_stream_hex: bool,
        out: &mut Vec<u8>,
    ) {
        enum Step<'a> {
            Close(u32),
            Slice {
                values: &'a [LiteralValue],
                pos: usize,
            },
        }
        let Some(root) = self.file.literal_arrays.get(root_idx.index()) else {
            let _ = write!(out, "array_{}", root_idx.0);
            return;
        };
        let mut visiting: HashSet<u32> = HashSet::new();
        visiting.insert(root_idx.0);
        let mut budget = MAX_STATIC_LITERAL_STEPS;
        out.push(b'[');
        let mut stack = vec![
            Step::Close(root_idx.0),
            Step::Slice {
                values: &root.values,
                pos: 0,
            },
        ];
        while let Some(step) = stack.pop() {
            match step {
                Step::Close(id) => {
                    visiting.remove(&id);
                    out.push(b']');
                }
                Step::Slice { values, pos } => {
                    if pos >= values.len() {
                        continue;
                    }
                    if budget == 0 {
                        if pos > 0 {
                            out.extend_from_slice(b", ");
                        }
                        out.extend_from_slice(b"\"<truncated>\"");
                        continue;
                    }
                    budget -= 1;
                    if pos > 0 {
                        out.extend_from_slice(b", ");
                    }
                    if pos + 1 < values.len() {
                        stack.push(Step::Slice {
                            values,
                            pos: pos + 1,
                        });
                    }
                    match &values[pos] {
                        LiteralValue::Bool(b) => out.push(if *b { b'1' } else { b'0' }),
                        LiteralValue::Integer(n) => {
                            if field_stream_hex {
                                let _ = write!(out, "{n:x}");
                            } else {
                                let _ = write!(out, "{}", *n as i32);
                            }
                        }
                        LiteralValue::BigInt(n) => {
                            if field_stream_hex {
                                let _ = write!(out, "{:x}", *n as u64);
                            } else {
                                let _ = write!(out, "{n}");
                            }
                        }
                        LiteralValue::Float(f) => {
                            out.extend_from_slice(format_g6(f64::from(*f)).as_bytes());
                        }
                        LiteralValue::Double(d) => {
                            out.extend_from_slice(format_g6(*d).as_bytes());
                        }
                        LiteralValue::String(sid) | LiteralValue::EtsImplements(sid) => {
                            out.push(b'"');
                            write_static_escaped_str(&self.str_bytes(*sid), out);
                            out.push(b'"');
                        }
                        LiteralValue::ArrayU1(v) => {
                            for (i, &x) in v.iter().enumerate() {
                                if i > 0 {
                                    out.extend_from_slice(b", ");
                                }
                                out.push(if x { b'1' } else { b'0' });
                            }
                        }
                        LiteralValue::ArrayI8(v) => {
                            for (i, &x) in v.iter().enumerate() {
                                if i > 0 {
                                    out.extend_from_slice(b", ");
                                }
                                let _ = write!(out, "{x}");
                            }
                        }
                        LiteralValue::ArrayU8(v) => {
                            for (i, &x) in v.iter().enumerate() {
                                if i > 0 {
                                    out.extend_from_slice(b", ");
                                }
                                let _ = write!(out, "{x}");
                            }
                        }
                        LiteralValue::ArrayI16(v) => {
                            for (i, &x) in v.iter().enumerate() {
                                if i > 0 {
                                    out.extend_from_slice(b", ");
                                }
                                let _ = write!(out, "{x}");
                            }
                        }
                        LiteralValue::ArrayU16(v) => {
                            for (i, &x) in v.iter().enumerate() {
                                if i > 0 {
                                    out.extend_from_slice(b", ");
                                }
                                let _ = write!(out, "{x}");
                            }
                        }
                        LiteralValue::ArrayI32(v) => {
                            for (i, &x) in v.iter().enumerate() {
                                if i > 0 {
                                    out.extend_from_slice(b", ");
                                }
                                let _ = write!(out, "{x}");
                            }
                        }
                        LiteralValue::ArrayU32(v) => {
                            for (i, &x) in v.iter().enumerate() {
                                if i > 0 {
                                    out.extend_from_slice(b", ");
                                }
                                let _ = write!(out, "{x}");
                            }
                        }
                        LiteralValue::ArrayI64(v) => {
                            for (i, &x) in v.iter().enumerate() {
                                if i > 0 {
                                    out.extend_from_slice(b", ");
                                }
                                let _ = write!(out, "{x}");
                            }
                        }
                        LiteralValue::ArrayU64(v) => {
                            for (i, &x) in v.iter().enumerate() {
                                if i > 0 {
                                    out.extend_from_slice(b", ");
                                }
                                let _ = write!(out, "{x}");
                            }
                        }
                        LiteralValue::ArrayF32(v) => {
                            for (i, &x) in v.iter().enumerate() {
                                if i > 0 {
                                    out.extend_from_slice(b", ");
                                }
                                out.extend_from_slice(format_g6(f64::from(x)).as_bytes());
                            }
                        }
                        LiteralValue::ArrayF64(v) => {
                            for (i, &x) in v.iter().enumerate() {
                                if i > 0 {
                                    out.extend_from_slice(b", ");
                                }
                                out.extend_from_slice(format_g6(x).as_bytes());
                            }
                        }
                        LiteralValue::ArrayString(v) => {
                            for (i, &sid) in v.iter().enumerate() {
                                if i > 0 {
                                    out.extend_from_slice(b", ");
                                }
                                out.push(b'"');
                                write_static_escaped_str(&self.str_bytes(sid), out);
                                out.push(b'"');
                            }
                        }
                        LiteralValue::LiteralArray(child)
                        | LiteralValue::LiteralBufferIndex(child) => {
                            if !visiting.insert(child.0) {
                                let _ = write!(out, "\"<cycle array_{}>\"", child.0);
                            } else if let Some(c_arr) = self.file.literal_arrays.get(child.index())
                            {
                                out.push(b'[');
                                stack.push(Step::Close(child.0));
                                stack.push(Step::Slice {
                                    values: &c_arr.values,
                                    pos: 0,
                                });
                            } else {
                                visiting.remove(&child.0);
                                let _ = write!(out, "array_{}", child.0);
                            }
                        }
                        _ => {
                            out.push(b'0');
                        }
                    }
                }
            }
        }
    }

    fn append_annotations_attrs(
        &self,
        owner: StaticAnnOwner,
        anns: &Annotations,
        attrs: &mut Vec<Vec<u8>>,
    ) {
        let off_table = self.file.strings.static_ann_offsets();
        let buckets: [(StaticAnnBucket, &str, &[Annotation]); 4] = [
            (StaticAnnBucket::Runtime, "runtime", &anns.runtime),
            (StaticAnnBucket::CompileTime, "class", &anns.compile_time),
            (
                StaticAnnBucket::RuntimeType,
                "runtime_type",
                &anns.runtime_type,
            ),
            (
                StaticAnnBucket::CompileTimeType,
                "type",
                &anns.compile_time_type,
            ),
        ];

        for (bucket, ann_type_str, list) in buckets {
            for (idx, root_ann) in list.iter().enumerate() {
                let preorder = off_table.and_then(|t| {
                    t.lookup(StaticAnnKey {
                        owner,
                        bucket,
                        index: idx as u32,
                    })
                });
                self.append_single_annotation_tree(root_ann, ann_type_str, preorder, attrs);
            }
        }
    }

    fn append_single_annotation_tree(
        &self,
        root_ann: &Annotation,
        ann_type_str: &str,
        preorder: Option<&[u32]>,
        attrs: &mut Vec<Vec<u8>>,
    ) {
        enum EmitStep<'a> {
            Ann {
                ann: &'a Annotation,
                type_str: Option<&'a str>,
            },
            Elem {
                parent: &'a Annotation,
                type_str: Option<&'a str>,
                elem: &'a crate::annotation::AnnotationElem,
            },
        }

        // Assign wire `id_<offset>` in iterative left-to-right pre-order (zero recursion).
        let mut node_ids: BTreeMap<usize, u32> = BTreeMap::new();
        let mut pre_stack: Vec<&Annotation> = vec![root_ann];
        let mut ord = 0usize;
        while let Some(node) = pre_stack.pop() {
            let off = preorder
                .and_then(|s| s.get(ord).copied())
                .unwrap_or(ord as u32);
            ord += 1;
            node_ids.insert(std::ptr::from_ref(node) as usize, off);

            for elem in node.elements.iter().rev() {
                match &elem.value {
                    AnnotationValue::Annotation(child) => pre_stack.push(child),
                    AnnotationValue::Array { values, .. } => {
                        for item in values.iter().rev() {
                            if let AnnotationValue::Annotation(child) = item {
                                pre_stack.push(child);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let push_ann_header = |ann: &Annotation, type_str: Option<&str>, dst: &mut Vec<Vec<u8>>| {
            if let Some(t) = type_str {
                dst.push(format!("ets.annotation.type={t}").into_bytes());
            }
            let mut cls_attr = b"ets.annotation.class=".to_vec();
            cls_attr.extend_from_slice(&self.class_name(ann.class_descriptor));
            dst.push(cls_attr);
            let ann_off = node_ids
                .get(&(std::ptr::from_ref(ann) as usize))
                .copied()
                .unwrap_or(0);
            dst.push(format!("ets.annotation.id=id_{ann_off}").into_bytes());
        };

        // Match upstream `GetETSAnnotation` + `EnumerateAnnotations` iteratively:
        // - Zero-element annotations emit their header once.
        // - Non-empty annotations emit any nested child annotation(s) immediately
        //   before the referencing element (with `type_str = None`, omitting
        //   `ets.annotation.type=`) and repeat the annotation header before EVERY
        //   element.
        let mut emit_stack: Vec<EmitStep<'_>> = vec![EmitStep::Ann {
            ann: root_ann,
            type_str: Some(ann_type_str),
        }];
        while let Some(step) = emit_stack.pop() {
            match step {
                EmitStep::Ann { ann, type_str } => {
                    if ann.elements.is_empty() {
                        push_ann_header(ann, type_str, attrs);
                    } else {
                        for elem in ann.elements.iter().rev() {
                            emit_stack.push(EmitStep::Elem {
                                parent: ann,
                                type_str,
                                elem,
                            });
                            match &elem.value {
                                AnnotationValue::Annotation(child) => {
                                    emit_stack.push(EmitStep::Ann {
                                        ann: child,
                                        type_str: None,
                                    });
                                }
                                AnnotationValue::Array { values, .. } => {
                                    for item in values.iter().rev() {
                                        if let AnnotationValue::Annotation(child) = item {
                                            emit_stack.push(EmitStep::Ann {
                                                ann: child,
                                                type_str: None,
                                            });
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                EmitStep::Elem {
                    parent,
                    type_str,
                    elem,
                } => {
                    push_ann_header(parent, type_str, attrs);

                    let mut name_attr = b"ets.annotation.element.name=".to_vec();
                    name_attr.extend_from_slice(&self.str_bytes(elem.name));
                    attrs.push(name_attr);

                    match &elem.value {
                        AnnotationValue::Array { tag, values } => {
                            attrs.push(b"ets.annotation.element.type=array".to_vec());
                            if let Some(comp) = static_ann_array_component_type(*tag) {
                                attrs.push(
                                    format!("ets.annotation.element.array.component.type={comp}")
                                        .into_bytes(),
                                );
                            }
                            if values.is_empty() {
                                attrs.push(b"ets.annotation.element.value=".to_vec());
                            } else {
                                for item in values {
                                    let mut val_attr = b"ets.annotation.element.value=".to_vec();
                                    self.write_annotation_scalar_value(
                                        item,
                                        &node_ids,
                                        &mut val_attr,
                                    );
                                    attrs.push(val_attr);
                                }
                            }
                        }
                        scalar => {
                            let ty_str = Self::annotation_scalar_type_name(scalar);
                            attrs
                                .push(format!("ets.annotation.element.type={ty_str}").into_bytes());
                            let mut val_attr = b"ets.annotation.element.value=".to_vec();
                            self.write_annotation_scalar_value(scalar, &node_ids, &mut val_attr);
                            attrs.push(val_attr);
                        }
                    }
                }
            }
        }
    }

    fn annotation_scalar_type_name(val: &AnnotationValue) -> &'static str {
        match val {
            AnnotationValue::Bool(_) => "u1",
            AnnotationValue::I8(_) => "i8",
            AnnotationValue::U8(_) => "u8",
            AnnotationValue::I16(_) => "i16",
            AnnotationValue::U16(_) => "u16",
            AnnotationValue::I32(_) => "i32",
            AnnotationValue::U32(_) => "u32",
            AnnotationValue::I64(_) => "i64",
            AnnotationValue::U64(_) => "u64",
            AnnotationValue::F32(_) => "f32",
            AnnotationValue::F64(_) => "f64",
            AnnotationValue::String(_) | AnnotationValue::StringNullptr => "string",
            AnnotationValue::Record(_) => "record",
            AnnotationValue::Method { .. } | AnnotationValue::MethodHandle(_) => "method",
            AnnotationValue::Enum { .. } => "enum",
            AnnotationValue::Annotation(_) => "annotation",
            AnnotationValue::LiteralArray(_) => "lit_offset",
            AnnotationValue::Void => "void",
            AnnotationValue::Array { .. } => "array",
        }
    }

    fn write_annotation_scalar_value(
        &self,
        val: &AnnotationValue,
        node_ids: &BTreeMap<usize, u32>,
        out: &mut Vec<u8>,
    ) {
        match val {
            AnnotationValue::Bool(v) => {
                let _ = write!(out, "{}", u8::from(*v));
            }
            AnnotationValue::I8(v) => {
                let _ = write!(out, "{v}");
            }
            AnnotationValue::U8(v) => {
                let _ = write!(out, "{v}");
            }
            AnnotationValue::I16(v) => {
                let _ = write!(out, "{v}");
            }
            AnnotationValue::U16(v) => {
                let _ = write!(out, "{v}");
            }
            AnnotationValue::I32(v) => {
                let _ = write!(out, "{v}");
            }
            AnnotationValue::U32(v) => {
                let _ = write!(out, "{v}");
            }
            AnnotationValue::I64(v) => {
                let _ = write!(out, "{v}");
            }
            AnnotationValue::U64(v) => {
                let _ = write!(out, "{v}");
            }
            AnnotationValue::F32(v) => {
                out.extend_from_slice(format_g6(f64::from(*v)).as_bytes());
            }
            AnnotationValue::F64(v) => {
                out.extend_from_slice(format_g6(*v).as_bytes());
            }
            AnnotationValue::String(sid) => {
                out.push(b'"');
                write_static_escaped_str(&self.str_bytes(*sid), out);
                out.push(b'"');
            }
            AnnotationValue::StringNullptr | AnnotationValue::Void => {}
            AnnotationValue::Record(sid) => {
                out.extend_from_slice(&self.class_name(*sid));
            }
            AnnotationValue::Method {
                name,
                method,
                offset: _,
            } => {
                if let Some(midx) = method {
                    if self
                        .methods
                        .get(midx.index())
                        .is_some_and(|entry| entry.method.is_static())
                    {
                        out.extend_from_slice(b"<static> ");
                    }
                    out.extend_from_slice(&self.method_signature_by_idx(*midx));
                } else {
                    out.extend_from_slice(&self.str_bytes(*name));
                }
            }
            AnnotationValue::Enum {
                name,
                field,
                offset: _,
            } => {
                if let Some(fidx) = field {
                    out.extend_from_slice(&self.field_name_by_idx(*fidx, false));
                } else {
                    out.extend_from_slice(&self.str_bytes(*name));
                }
            }
            AnnotationValue::Annotation(child) => {
                let id = node_ids
                    .get(&(std::ptr::from_ref(child.as_ref()) as usize))
                    .copied()
                    .unwrap_or(0);
                let _ = write!(out, "id_{id}");
            }
            AnnotationValue::MethodHandle(mh) => {
                if let Some(midx) = mh.target_method {
                    if self
                        .methods
                        .get(midx.index())
                        .is_some_and(|entry| entry.method.is_static())
                    {
                        out.extend_from_slice(b"<static> ");
                    }
                    out.extend_from_slice(&self.method_signature_by_idx(midx));
                } else if let Some(fidx) = mh.target_field {
                    out.extend_from_slice(&self.field_name_by_idx(fidx, false));
                } else {
                    out.extend_from_slice(&self.str_bytes(mh.entity));
                }
            }
            AnnotationValue::LiteralArray(vals) => {
                let _ = write!(out, "lit_{}", vals.len());
            }
            AnnotationValue::Array { .. } => {}
        }
    }

    fn emit_method(
        &self,
        owner_desc: StringId,
        class: &Class,
        method: &Method,
        insn_buf: &mut Vec<u8>,
        insn_ranges: &mut Vec<(usize, usize)>,
        out: &mut Vec<u8>,
    ) {
        let hdr = self.build_fn_header(owner_desc, class, method);
        let _ = write!(out, ".function {} ", hdr.return_type);
        out.extend_from_slice(&hdr.full_name);
        out.push(b'(');
        for (i, p) in hdr.params.iter().enumerate() {
            if i > 0 {
                out.extend_from_slice(b", ");
            }
            out.extend_from_slice(p);
            let _ = write!(out, " a{i}");
        }
        out.push(b')');

        let flags = method.access_flags;
        let is_ets = self.is_ets_lang || method.source_lang == SourceLang::ArkTs;
        let mut attrs: Vec<Vec<u8>> = Vec::new();
        if hdr.is_cctor {
            attrs.push(b"cctor".to_vec());
        }
        if hdr.is_ctor {
            attrs.push(b"ctor".to_vec());
        }
        if flags.contains(AccessFlags::ABSTRACT) && is_ets {
            attrs.push(b"ets.abstract".to_vec());
        }
        if flags.contains(AccessFlags::FINAL) {
            attrs.push(b"final".to_vec());
        }
        if flags.contains(AccessFlags::NATIVE) {
            attrs.push(b"native".to_vec());
        }
        if flags.contains(AccessFlags::VARARGS) {
            attrs.push(b"varargs".to_vec());
        }
        if flags.contains(AccessFlags::ABSTRACT) {
            attrs.push(b"noimpl".to_vec());
        }
        if hdr.is_external {
            attrs.push(b"external".to_vec());
        }
        if hdr.is_static {
            attrs.push(b"static".to_vec());
        }
        if flags.contains(AccessFlags::SYNTHETIC) && is_ets {
            attrs.push(b"ets.synthetic".to_vec());
        }
        if flags.contains(AccessFlags::PUBLIC) {
            attrs.push(b"access.function=public".to_vec());
        } else if flags.contains(AccessFlags::PROTECTED) {
            attrs.push(b"access.function=protected".to_vec());
        } else if flags.contains(AccessFlags::PRIVATE) {
            attrs.push(b"access.function=private".to_vec());
        }
        if !hdr.is_external && !hdr.is_static && self.is_ets_lang {
            self.append_annotations_attrs(
                StaticAnnOwner::Method(method.offset),
                &method.annotations,
                &mut attrs,
            );
        }

        if !attrs.is_empty() {
            out.extend_from_slice(b" <");
            for (i, a) in attrs.iter().enumerate() {
                if i > 0 {
                    out.extend_from_slice(b", ");
                }
                out.extend_from_slice(a);
            }
            out.push(b'>');
        }

        let Some(body) = &method.body else {
            out.extend_from_slice(b"\n\n");
            return;
        };
        if hdr.is_external
            || flags.intersects(AccessFlags::NATIVE | AccessFlags::ABSTRACT)
                && body.insn_count() == 0
        {
            out.extend_from_slice(b"\n\n");
            return;
        }

        out.extend_from_slice(b" {\n");
        let (labels, catches) = self.build_static_body_into(body, insn_buf, insn_ranges);
        for (i, &(start, end)) in insn_ranges.iter().enumerate() {
            if let Some(label) = labels.get(&(i as u32)) {
                out.extend_from_slice(label.as_bytes());
                out.extend_from_slice(b":\n");
            }
            out.push(b'\t');
            out.extend_from_slice(&insn_buf[start..end]);
            out.push(b'\n');
        }
        if let Some(end_label) = labels.get(&(insn_ranges.len() as u32)) {
            out.extend_from_slice(end_label.as_bytes());
            out.extend_from_slice(b":\n");
        }
        if !catches.is_empty() {
            out.push(b'\n');
            for catch in &catches {
                if catch.exception_record.is_empty() {
                    out.extend_from_slice(b".catchall ");
                } else {
                    out.extend_from_slice(b".catch ");
                    out.extend_from_slice(&catch.exception_record);
                    out.extend_from_slice(b", ");
                }
                let _ = write!(
                    out,
                    "{}, {}, {}",
                    catch.try_begin, catch.try_end, catch.catch_begin
                );
                if !catch.catch_end.is_empty() {
                    let _ = write!(out, ", {}", catch.catch_end);
                }
                out.push(b'\n');
            }
        }
        out.extend_from_slice(b"}\n\n");
    }

    fn build_static_body_into(
        &self,
        body: &MethodBody,
        insn_buf: &mut Vec<u8>,
        insn_ranges: &mut Vec<(usize, usize)>,
    ) -> (BTreeMap<u32, String>, Vec<StaticCatchLine>) {
        let bcs = body.static_bytecodes();
        let count = bcs.len() as u32;
        let mut labels: BTreeMap<u32, String> = BTreeMap::new();
        let mut catches: Vec<StaticCatchLine> = Vec::new();

        'tries: for (try_idx, tb) in body.try_blocks.iter().enumerate() {
            let begin = tb.start;
            let Some(end) = tb.start.checked_add(tb.len) else {
                break 'tries;
            };
            if begin >= count || end > count {
                break 'tries;
            }
            let try_begin = alloc_label(&mut labels, begin, format!("try_begin_label_{try_idx}"));
            let try_end = alloc_label(&mut labels, end, format!("try_end_label_{try_idx}"));
            for (catch_idx, cb) in tb.catches.iter().enumerate() {
                let exception_record = match cb.type_class {
                    None => Vec::new(),
                    Some(sid) => self.class_name(sid),
                };
                let hbegin = cb.handler;
                let Some(hend) = cb.handler.checked_add(cb.len) else {
                    break 'tries;
                };
                if hbegin >= count || hend > count {
                    break 'tries;
                }
                let catch_begin = alloc_label(
                    &mut labels,
                    hbegin,
                    format!("handler_begin_label_{try_idx}_{catch_idx}"),
                );
                let catch_end = if cb.len != 0 {
                    alloc_label(
                        &mut labels,
                        hend,
                        format!("handler_end_label_{try_idx}_{catch_idx}"),
                    )
                } else {
                    String::new()
                };
                catches.push(StaticCatchLine {
                    exception_record,
                    try_begin: try_begin.clone(),
                    try_end: try_end.clone(),
                    catch_begin,
                    catch_end,
                });
            }
        }

        insn_buf.clear();
        insn_ranges.clear();
        insn_ranges.reserve(bcs.len());
        for bc in bcs.iter() {
            let start = insn_buf.len();
            self.render_static_insn_into(bc, body, &mut labels, insn_buf);
            insn_ranges.push((start, insn_buf.len()));
        }
        (labels, catches)
    }

    /// Whether `bc` is a non-virtual direct `call*` instruction targeting a
    /// static method, which `static_core` `ark_disasm` renders as `call* <static> ...`.
    fn is_direct_static_call(
        &self,
        bc: &StaticBytecode,
        operands: &[StaticOperand],
        body: &MethodBody,
    ) -> bool {
        if !bc.is_call()
            || bc.is_call_virt()
            || bc.is_initobj()
            || bc.has_flag(StaticBytecodeFlags::ANY_CALL)
        {
            return false;
        }
        let Some(&StaticOperand::Entity(StaticEntityKind::MethodId, raw_id)) = operands.first()
        else {
            return false;
        };
        let eref = body
            .static_entities()
            .and_then(|ents| ents.get(&(StaticEntityKind::MethodId, raw_id)).copied());
        match eref {
            Some(StaticEntityRef::Method(midx)) => self
                .methods
                .get(midx.index())
                .is_some_and(|entry| entry.method.is_static()),
            _ => false,
        }
    }

    /// Compute active register slice count for non-range, non-acc `id_shift`
    /// static call instructions (`bc_ins_to_pandasm_ins.cpp.erb:85-106`),
    /// trimming unused trailing `v0` padding slots using the target method's
    /// `arg_types.len()`.
    fn trimmed_call_operands(
        &self,
        bc: &StaticBytecode,
        operands: &[StaticOperand],
        body: &MethodBody,
    ) -> Vec<StaticOperand> {
        let is_acc_call = matches!(
            bc,
            StaticBytecode::CallAccShort(..)
                | StaticBytecode::CallAcc(..)
                | StaticBytecode::CallVirtAccShort(..)
                | StaticBytecode::CallVirtAcc(..)
        );
        let is_non_range_call = (bc.is_call() || bc.is_call_virt() || bc.is_initobj())
            && !bc.is_range()
            && !is_acc_call
            && !bc.has_flag(StaticBytecodeFlags::ANY_CALL);
        if !is_non_range_call {
            return operands.to_vec();
        }
        let Some(&StaticOperand::Entity(StaticEntityKind::MethodId, raw_id)) = operands.first()
        else {
            return operands.to_vec();
        };
        let Some(StaticEntityRef::Method(midx)) = body
            .static_entities()
            .and_then(|ents| ents.get(&(StaticEntityKind::MethodId, raw_id)).copied())
        else {
            return operands.to_vec();
        };
        let Some(&entry) = self.methods.get(midx.index()) else {
            return operands.to_vec();
        };
        let target_m = entry.method;

        let is_initobj = bc.is_initobj();
        let is_virt_or_instance = bc.is_call_virt() || (!is_initobj && !target_m.is_static());
        let total_logical_args = target_m.arg_types.len() + usize::from(is_virt_or_instance);

        let max_regs = operands.len() - 1;
        let active_regs = total_logical_args.min(max_regs);
        operands[..1 + active_regs].to_vec()
    }

    fn render_static_insn_into(
        &self,
        bc: &StaticBytecode,
        body: &MethodBody,
        labels: &mut BTreeMap<u32, String>,
        out: &mut Vec<u8>,
    ) {
        let (ops_arr, ops_len) = bc.operands_inline();
        let raw_ops = &ops_arr[..ops_len];
        let ops = self.trimmed_call_operands(bc, raw_ops, body);
        out.extend_from_slice(bc.mnemonic().as_bytes());
        if self.is_direct_static_call(bc, raw_ops, body) {
            out.extend_from_slice(b" <static>");
        }
        for (i, op) in ops.iter().enumerate() {
            out.extend_from_slice(if i == 0 { b" " } else { b", " });
            self.render_static_operand(bc, op, body, labels, out);
        }
    }

    fn render_static_operand(
        &self,
        bc: &StaticBytecode,
        op: &StaticOperand,
        body: &MethodBody,
        labels: &mut BTreeMap<u32, String>,
        out: &mut Vec<u8>,
    ) {
        match *op {
            StaticOperand::Reg(r) => {
                let ru = u32::from(r);
                if ru >= body.num_vregs && ru < body.num_vregs.saturating_add(body.num_args) {
                    let _ = write!(out, "a{}", ru - body.num_vregs);
                } else {
                    let _ = write!(out, "v{r}");
                }
            }
            StaticOperand::Imm(i) => {
                if matches!(bc, StaticBytecode::Fldai(_) | StaticBytecode::Fmovi(..)) {
                    let _ = write!(out, "0x{:x}", i as u32);
                } else {
                    let _ = write!(out, "0x{:x}", i as u64);
                }
            }
            StaticOperand::Label(l) => {
                let count = body.insn_count() as u32;
                if l < count {
                    let next_idx = labels.len();
                    let name = labels
                        .entry(l)
                        .or_insert_with(|| format!("jump_label_{next_idx}"));
                    out.extend_from_slice(name.as_bytes());
                } else {
                    let _ = write!(out, "{l}");
                }
            }
            StaticOperand::Entity(kind, raw_id) => {
                self.render_static_entity(bc, kind, raw_id, body, out);
            }
        }
    }

    fn render_static_entity(
        &self,
        bc: &StaticBytecode,
        kind: StaticEntityKind,
        raw_id: u32,
        body: &MethodBody,
        out: &mut Vec<u8>,
    ) {
        let _ = bc;
        let eref = body
            .static_entities()
            .and_then(|ents| ents.get(&(kind, raw_id)).copied());
        match (kind, eref) {
            (StaticEntityKind::StringId, Some(StaticEntityRef::String { id, .. })) => {
                out.push(b'"');
                write_static_escaped_str(&self.str_bytes(id), out);
                out.push(b'"');
            }
            (StaticEntityKind::TypeId, Some(StaticEntityRef::Type { ty, .. })) => {
                out.extend_from_slice(&self.type_name_bytes(&ty));
            }
            (StaticEntityKind::MethodId, Some(StaticEntityRef::Method(midx))) => {
                out.extend_from_slice(&self.method_signature_by_idx(midx));
            }
            (
                StaticEntityKind::MethodId,
                Some(StaticEntityRef::ExternalMethod { class, name, .. }),
            ) => {
                let raw_name = self.str_bytes(name);
                let (renamed, _, _) = rename_ctor_segment(&raw_name);
                out.extend_from_slice(&self.full_member_name(class, &renamed));
                out.extend_from_slice(b":()");
            }
            (StaticEntityKind::FieldId, Some(StaticEntityRef::Field(fidx))) => {
                out.extend_from_slice(&self.field_name_by_idx(fidx, false));
            }
            (
                StaticEntityKind::FieldId,
                Some(StaticEntityRef::ExternalField { class, name, .. }),
            ) => {
                let raw = self.str_bytes(name);
                out.extend_from_slice(&self.full_member_name(class, file_name_by_path(&raw)));
            }
            (StaticEntityKind::LiteralarrayId, Some(StaticEntityRef::LiteralArray(la_idx))) => {
                let _ = write!(out, "array_{}", la_idx.0);
            }
            _ => {
                let _ = write!(out, "!invalid:static_entity:{kind:?}:{raw_id}");
            }
        }
    }
}

pub(super) fn emit_static_file_to_writer<W: io::Write>(
    file: &File,
    source_name: &str,
    out: &mut W,
) -> io::Result<()> {
    StaticEmitter::new(file).emit_to_writer(source_name, out)
}
