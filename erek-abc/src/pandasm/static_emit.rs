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
    Class, Field, FieldIdx, FieldValue, File, LiteralArrayIdx, LiteralValue, Method, MethodBody,
    MethodIdx, StaticEntityRef,
};
use crate::types::{AccessFlags, HasAccessFlags, SourceLang, Type};

use super::{
    alloc_label, file_name_by_path, format_g6, format_scientific6, record_pandasm_name,
    string_bytes, type_pandasm_name, write_exact_f32, write_exact_f64,
};

const MAX_STATIC_LITERAL_STEPS: usize = 65_536;

/// Static `IsSystemType` (`static_core/disassembler/disassembler.cpp:326`):
/// array descriptors (`...[]`), synthetic `{...}`, and `_GLOBAL`.
#[inline]
fn is_static_system_type(record_name: &[u8]) -> bool {
    record_name.ends_with(b"]") || record_name.starts_with(b"{") || record_name == b"_GLOBAL"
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
    methods: Vec<(StringId, &'f Class, &'f Method)>,
    fields: Vec<(StringId, &'f Class, &'f Field)>,
    string_type_name: String,
}

impl<'f> StaticEmitter<'f> {
    fn new(file: &'f File) -> Self {
        let methods = file.method_table();
        let fields: Vec<(StringId, &'f Class, &'f Field)> = file
            .classes
            .iter()
            .flat_map(|(&desc, cls)| cls.fields.iter().map(move |fl| (desc, cls, fl)))
            .collect();
        let lang = static_language_directive(file);
        let string_type_name = if lang == STATIC_ETS_DIRECTIVE_NAME {
            "std.core.String".to_owned()
        } else {
            "panda.String".to_owned()
        };
        Self {
            file,
            methods,
            fields,
            string_type_name,
        }
    }

    #[inline]
    fn str_bytes(&self, sid: StringId) -> Vec<u8> {
        string_bytes(self.file, sid)
    }

    #[inline]
    fn class_name(&self, desc: StringId) -> Vec<u8> {
        record_pandasm_name(&self.str_bytes(desc))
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
            params.push(type_pandasm_name(self.file, arg_ty).into_bytes());
        }
        let return_type = type_pandasm_name(self.file, &method.return_type.unwrap_or(Type::Void));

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
        if let Some(&(desc, cls, m)) = self.methods.get(idx.index()) {
            return self.build_fn_header(desc, cls, m).signature();
        }
        format!("!invalid:method:{:#x}:()", idx.0).into_bytes()
    }

    fn field_name_by_idx(&self, idx: FieldIdx, name_only: bool) -> Vec<u8> {
        if let Some(&(desc, _, fl)) = self.fields.get(idx.index()) {
            let raw = self.str_bytes(fl.name);
            let short = file_name_by_path(&raw);
            if name_only {
                return short.to_vec();
            }
            return self.full_member_name(desc, short);
        }
        format!("!invalid:field:{:#x}", idx.0).into_bytes()
    }

    fn emit_to_writer<W: io::Write>(&self, source_name: &str, out: &mut W) -> io::Result<()> {
        write!(out, "# source binary: {source_name}\n\n")?;
        writeln!(out, ".language {}\n", static_language_directive(self.file))?;

        // 1. LITERALS (`.array array_<idx> ...`)
        out.write_all(b"# ====================\n# LITERALS\n\n")?;
        let mut scratch = Vec::new();
        for (idx, la) in self.file.literal_arrays.iter().enumerate() {
            scratch.clear();
            self.emit_literal_array(idx, &la.values, &mut scratch);
            if !scratch.is_empty() {
                out.write_all(&scratch)?;
            }
        }
        out.write_all(b"\n")?;

        // 2. RECORDS (`.record ...`, sorted deterministically by demangled record name)
        out.write_all(b"# ====================\n# RECORDS\n\n")?;
        let mut records: BTreeMap<Vec<u8>, (StringId, &'f Class)> = BTreeMap::new();
        let mut static_fns: BTreeMap<Vec<u8>, (StringId, &'f Class, &'f Method)> = BTreeMap::new();
        let mut instance_fns: BTreeMap<Vec<u8>, (StringId, &'f Class, &'f Method)> =
            BTreeMap::new();

        let mut sorted_classes: Vec<(Vec<u8>, StringId, &'f Class)> = self
            .file
            .classes
            .iter()
            .map(|(&desc, cls)| (self.str_bytes(desc), desc, cls))
            .collect();
        sorted_classes.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        for (_, desc, cls) in sorted_classes {
            let rec_name = self.class_name(desc);
            if !is_static_system_type(&rec_name) {
                records.entry(rec_name).or_insert((desc, cls));
            }
            for method in &cls.methods {
                let hdr = self.build_fn_header(desc, cls, method);
                let sig = hdr.signature();
                if hdr.is_static {
                    static_fns.entry(sig).or_insert((desc, cls, method));
                } else {
                    instance_fns.entry(sig).or_insert((desc, cls, method));
                }
            }
        }

        for (rec_name, &(_desc, cls)) in &records {
            scratch.clear();
            self.emit_record(rec_name, cls, &mut scratch);
            if !scratch.is_empty() {
                out.write_all(&scratch)?;
            }
        }

        // 3. METHODS (`.function ...`, static functions then instance functions)
        out.write_all(b"# ====================\n# METHODS\n\n")?;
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
                        write_exact_f32(x, out);
                    }
                    out.extend_from_slice(b" }\n");
                    return;
                }
                LiteralValue::ArrayF64(elems) => {
                    let _ = write!(out, ".array array_{idx} f64 {} {{", elems.len());
                    for &x in elems {
                        out.push(b' ');
                        write_exact_f64(x, out);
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
                        out.extend_from_slice(&self.str_bytes(sid));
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
                    out.extend_from_slice(&self.str_bytes(*sid));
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
                    let _ = writeln!(out, "lit_offset array_{}", child.0);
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

    fn emit_record(&self, rec_name: &[u8], cls: &Class, out: &mut Vec<u8>) {
        out.extend_from_slice(b".record ");
        out.extend_from_slice(rec_name);

        let mut attrs: Vec<Vec<u8>> = Vec::new();
        if cls.is_external {
            attrs.push(b"external".to_vec());
        } else {
            let flags = cls.access_flags;
            if flags.contains(AccessFlags::INTERFACE) {
                attrs.push(b"ets.interface".to_vec());
            }
            if flags.contains(AccessFlags::ABSTRACT) {
                attrs.push(b"ets.abstract".to_vec());
            }
            if flags.contains(AccessFlags::ANNOTATION) {
                attrs.push(b"ets.annotation".to_vec());
            }
            if flags.contains(AccessFlags::ENUM) {
                attrs.push(b"ets.enum".to_vec());
            }
            if flags.contains(AccessFlags::SYNTHETIC) {
                attrs.push(b"ets.synthetic".to_vec());
            }
            if flags.contains(AccessFlags::FINAL) {
                attrs.push(b"final".to_vec());
            }
            if let Some(sup) = cls.super_class {
                let mut a = b"ets.extends=".to_vec();
                a.extend_from_slice(&self.class_name(sup));
                attrs.push(a);
            }
            for &iface in &cls.interfaces {
                let mut a = b"ets.implements=".to_vec();
                a.extend_from_slice(&self.class_name(iface));
                attrs.push(a);
            }
            if flags.contains(AccessFlags::PUBLIC) {
                attrs.push(b"access.record=public".to_vec());
            } else if flags.contains(AccessFlags::PROTECTED) {
                attrs.push(b"access.record=protected".to_vec());
            } else if flags.contains(AccessFlags::PRIVATE) {
                attrs.push(b"access.record=private".to_vec());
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
        for field in &cls.fields {
            out.push(b'\t');
            out.extend_from_slice(type_pandasm_name(self.file, &field.field_type).as_bytes());
            out.push(b' ');
            let fname = self.str_bytes(field.name);
            out.extend_from_slice(file_name_by_path(&fname));
            if field.initial_value.is_some() {
                self.emit_field_value(field, out);
            }
            self.emit_field_attrs(field, out);
            out.push(b'\n');
        }
        out.extend_from_slice(b"}\n\n");
    }

    fn emit_field_attrs(&self, field: &Field, out: &mut Vec<u8>) {
        let mut attrs: Vec<&str> = Vec::new();
        let flags = field.access_flags;
        if field.is_external {
            attrs.push("external");
        }
        if flags.contains(AccessFlags::STATIC) {
            attrs.push("static");
        }
        if flags.contains(AccessFlags::FINAL) {
            attrs.push("final");
        }
        if flags.contains(AccessFlags::VOLATILE) {
            attrs.push("volatile");
        }
        if flags.contains(AccessFlags::SYNTHETIC) {
            attrs.push("ets.synthetic");
        }
        if flags.contains(AccessFlags::PUBLIC) {
            attrs.push("access.field=public");
        } else if flags.contains(AccessFlags::PROTECTED) {
            attrs.push("access.field=protected");
        } else if flags.contains(AccessFlags::PRIVATE) {
            attrs.push("access.field=private");
        }
        if !attrs.is_empty() {
            out.extend_from_slice(b" <");
            out.extend_from_slice(attrs.join(", ").as_bytes());
            out.push(b'>');
        }
    }

    fn emit_field_value(&self, field: &Field, out: &mut Vec<u8>) {
        match (&field.field_type, &field.initial_value) {
            (Type::Bool, Some(FieldValue::I32(v))) => {
                let _ = write!(out, " = {}", u8::from(*v != 0));
            }
            (Type::U8, Some(FieldValue::I32(v))) => {
                let _ = write!(out, " = 0x{:x}", u32::from(*v as u8));
            }
            (Type::I8, Some(FieldValue::I32(v))) => {
                let _ = write!(out, " = {}", i32::from(*v as i8));
            }
            (Type::U16, Some(FieldValue::I32(v))) => {
                let _ = write!(out, " = 0x{:x}", u32::from(*v as u16));
            }
            (Type::I16, Some(FieldValue::I32(v))) => {
                let _ = write!(out, " = {}", i32::from(*v as i16));
            }
            (Type::U32, Some(FieldValue::I32(v))) => {
                let _ = write!(out, " = 0x{:x}", *v as u32);
            }
            (Type::I32 | Type::Tagged, Some(FieldValue::I32(v))) => {
                let _ = write!(out, " = {v}");
            }
            (Type::I64, Some(FieldValue::I64(v))) => {
                let _ = write!(out, " = {v}");
            }
            (Type::U64, Some(FieldValue::I64(v))) => {
                let _ = write!(out, " = 0x{:x}", *v as u64);
            }
            (Type::F32, Some(FieldValue::F32(v))) => {
                let _ = write!(out, " = {}", format_g6(f64::from(*v)));
            }
            (Type::F64, Some(FieldValue::F64(v))) => {
                let _ = write!(out, " = {}", format_g6(*v));
            }
            (Type::Reference(_), Some(FieldValue::String(sid))) => {
                out.extend_from_slice(b" = \"");
                out.extend_from_slice(&self.str_bytes(*sid));
                out.push(b'"');
            }
            (Type::Reference(_), Some(FieldValue::LiteralArrayRef { index, .. })) => {
                out.extend_from_slice(b" = ");
                self.dump_inline_literal_array(*index, out);
            }
            _ => {}
        }
    }

    fn dump_inline_literal_array(&self, root_idx: LiteralArrayIdx, out: &mut Vec<u8>) {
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
                            let _ = write!(out, "{}", *n as i32);
                        }
                        LiteralValue::BigInt(n) => {
                            let _ = write!(out, "{n}");
                        }
                        LiteralValue::Float(f) => {
                            out.extend_from_slice(format_g6(f64::from(*f)).as_bytes());
                        }
                        LiteralValue::Double(d) => {
                            out.extend_from_slice(format_g6(*d).as_bytes());
                        }
                        LiteralValue::String(sid) | LiteralValue::EtsImplements(sid) => {
                            out.push(b'"');
                            out.extend_from_slice(&self.str_bytes(*sid));
                            out.push(b'"');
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
                        LiteralValue::ArrayF64(v) => {
                            for (i, &x) in v.iter().enumerate() {
                                if i > 0 {
                                    out.extend_from_slice(b", ");
                                }
                                write_exact_f64(x, out);
                            }
                        }
                        LiteralValue::ArrayString(v) => {
                            for (i, &sid) in v.iter().enumerate() {
                                if i > 0 {
                                    out.extend_from_slice(b", ");
                                }
                                out.push(b'"');
                                out.extend_from_slice(&self.str_bytes(sid));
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
        let mut attrs: Vec<&str> = Vec::new();
        if hdr.is_static {
            attrs.push("static");
        }
        if hdr.is_external {
            attrs.push("external");
        }
        if flags.contains(AccessFlags::NATIVE) {
            attrs.push("native");
        }
        if flags.contains(AccessFlags::ABSTRACT) {
            attrs.push("noimpl");
            if method.source_lang == SourceLang::ArkTs {
                attrs.push("ets.abstract");
            }
        }
        if flags.contains(AccessFlags::VARARGS) {
            attrs.push("varargs");
        }
        if flags.contains(AccessFlags::FINAL) {
            attrs.push("final");
        }
        if flags.contains(AccessFlags::SYNTHETIC) && method.source_lang == SourceLang::ArkTs {
            attrs.push("ets.synthetic");
        }
        if hdr.is_ctor {
            attrs.push("ctor");
        }
        if hdr.is_cctor {
            attrs.push("cctor");
        }
        if flags.contains(AccessFlags::PUBLIC) {
            attrs.push("access.function=public");
        } else if flags.contains(AccessFlags::PROTECTED) {
            attrs.push("access.function=protected");
        } else if flags.contains(AccessFlags::PRIVATE) {
            attrs.push("access.function=private");
        }

        if !attrs.is_empty() {
            out.extend_from_slice(b" <");
            out.extend_from_slice(attrs.join(", ").as_bytes());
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

    /// Compute active register slice count for non-range `id_shift` static call
    /// instructions (`bc_ins_to_pandasm_ins.cpp.erb:85-106`), trimming unused
    /// trailing `v0` padding slots using the target method's `arg_types.len()`.
    fn trimmed_call_operands(
        &self,
        bc: &StaticBytecode,
        operands: &[StaticOperand],
        body: &MethodBody,
    ) -> Vec<StaticOperand> {
        let is_non_range_call = (bc.is_call() || bc.is_call_virt() || bc.is_initobj())
            && !bc.is_range()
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
        let Some(&(_, _, target_m)) = self.methods.get(midx.index()) else {
            return operands.to_vec();
        };

        let is_initobj = bc.is_initobj();
        let is_virt_or_instance = bc.is_call_virt() || (!is_initobj && !target_m.is_static());
        let total_logical_args = target_m.arg_types.len() + usize::from(is_virt_or_instance);

        let is_acc_call = matches!(
            bc,
            StaticBytecode::CallAccShort(..)
                | StaticBytecode::CallAcc(..)
                | StaticBytecode::CallVirtAccShort(..)
                | StaticBytecode::CallVirtAcc(..)
        );
        if is_acc_call {
            if operands.len() < 2 {
                return operands.to_vec();
            }
            let max_regs = operands.len() - 2;
            let active_regs = total_logical_args.saturating_sub(1).min(max_regs);
            let mut out = Vec::with_capacity(2 + active_regs);
            out.push(operands[0]);
            out.extend_from_slice(&operands[1..1 + active_regs]);
            out.push(operands[operands.len() - 1]);
            return out;
        }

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
        let ops = self.trimmed_call_operands(bc, &ops_arr[..ops_len], body);
        out.extend_from_slice(bc.mnemonic().as_bytes());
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
                if u32::from(r) >= body.num_vregs {
                    let _ = write!(out, "a{}", u32::from(r) - body.num_vregs);
                } else {
                    let _ = write!(out, "v{r}");
                }
            }
            StaticOperand::Imm(i) => {
                if matches!(bc, StaticBytecode::Fldai(_) | StaticBytecode::Fmovi(..)) {
                    let f = f64::from(f32::from_bits(i as u32));
                    out.extend_from_slice(format_scientific6(f).as_bytes());
                } else if bc.has_flag(StaticBytecodeFlags::FLOAT) {
                    out.extend_from_slice(format_scientific6(f64::from_bits(i as u64)).as_bytes());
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
                out.extend_from_slice(&self.str_bytes(id));
                out.push(b'"');
            }
            (StaticEntityKind::TypeId, Some(StaticEntityRef::Type { ty, .. })) => {
                out.extend_from_slice(type_pandasm_name(self.file, &ty).as_bytes());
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
