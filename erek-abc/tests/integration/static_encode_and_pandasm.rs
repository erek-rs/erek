//! Hermetic L1 integration tests for `Dialect::Static` (`0.0.0.6` & `0.1.0.7`)
//! container encoding (`erek_abc::encode*`), `StaticAbcBuilder` ordering &
//! multi-region partitioning, and static `pandasm` (`.pa`) parsing (`#137`).

#![forbid(unsafe_code)]

use std::sync::Arc;

use erek_abc::pandasm::{emit_file, parse_file, parse_file_with_version};
use erek_abc::static_builder::{
    StaticAbcBuilder, StaticAnnotationElem, StaticAnnotationValue, StaticCatchDef,
    StaticDebugLocalDef, StaticFieldInit, StaticLiteralElem, StaticMethodDebugDef,
    StaticMethodHandleTarget, StaticTryDef, StaticType, StaticTypedArray,
};
use erek_abc::{
    AccessFlags, Dialect, EncodeOptions, Error, FieldValue, FileType, LiteralArrayIdx,
    LiteralValue, SourceLang, Type, Version, decode, decode_lazy, encode, encode_with_options,
    inspect_summary,
    isa::{EntityId, Imm, Reg, StaticBytecode},
    model::{
        Annotation, AnnotationElem, AnnotationValue, inspect_export_metadata,
        inspect_exported_classes,
    },
    validate_checksum,
};

fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_string_item_mutf8(bytes: &[u8], off: usize) -> &[u8] {
    // Skip ULEB128 `(utf16_len << 1) | is_ascii` prefix of `StringItem` / `ClassItem`.
    let mut pos = off;
    while bytes[pos] & 0x80 != 0 {
        pos += 1;
    }
    pos += 1;
    let end = bytes[pos..]
        .iter()
        .position(|&b| b == 0)
        .expect("NUL terminator");
    &bytes[pos..pos + end]
}

/// Replace file-offset-derived `id_<digits>` annotation identifiers and
/// `\tlit_offset 0x<hex>, ` nested-array file offsets in `.pa` text with
/// deterministic sequential `id_ord_<k>` / `lit_ord_<k>` tokens so semantic
/// `.pa` structure can be compared across different string-table orderings.
fn canonicalize_pa_ann_ids(pa: &[u8]) -> String {
    let text = String::from_utf8_lossy(pa);
    let mut out = String::with_capacity(text.len());
    let mut lit_map: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for line in text.split_inclusive('\n') {
        if let Some(rest) = line.strip_prefix("\tlit_offset 0x")
            && let Some(end_hex) = rest.find(", ")
            && rest[..end_hex].bytes().all(|b| b.is_ascii_hexdigit())
        {
            let hex_tok = &rest[..end_hex];
            let next_lit = lit_map.len();
            let ord = *lit_map.entry(hex_tok).or_insert(next_lit);
            out.push_str(&format!(
                "\tlit_offset lit_ord_{ord}, {}",
                &rest[end_hex + 2..]
            ));
            continue;
        }
        let mut map: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
        let bytes = line.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i..].starts_with(b"id_")
                && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'))
            {
                let mut j = i + 3;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if j > i + 3 {
                    let tok = &line[i..j];
                    let next_id = map.len();
                    let ord = *map.entry(tok).or_insert(next_id);
                    out.push_str(&format!("id_ord_{ord}"));
                    i = j;
                    continue;
                }
            }
            let ch = line[i..].chars().next().expect("char");
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 1. `CompareMUtf8ToMUtf8` (`header.class_idx` & `export_table`) and
//    `MethodCompByName` inline `MethodItem` emission order
// ---------------------------------------------------------------------------

#[test]
fn compare_mutf8_class_idx_export_table_and_method_comp_by_name_sorting() {
    let mut b = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));

    // Include descriptors that distinguish UTF-16 `CompareMUtf8ToMUtf8` order
    // from naive raw UTF-8 byte order:
    // - `U+0000` (MUTF-8 `C0 80`) < `'A'` (`0x41`)
    // - Astral `U+1F600` (CESU-8 `ED A0 BD ED B8 80`, leading UTF-16 surrogate
    //   `0xD83D`) < BMP Private-Use `U+E000` (UTF-8 `EE 80 80`, UTF-16 `0xE000`)!
    //   (Note: in standard 4-byte UTF-8 `F0 9F 98 80 > EE 80 80`, and even in
    //   CESU-8 vs BMP we also test `C0 80` vs ASCII where `0xC0 > 0x41` in raw
    //   bytes yet `U+0000 < 'A'` in `CompareMUtf8ToMUtf8`!)
    let desc_zebra = b"Lpkg/Zebra;".as_slice();
    let desc_pua = "Lpkg/\u{E000};".as_bytes(); // EE 80 80 -> UTF-16 0xE000
    let desc_astral: &[u8] = &[
        b'L', b'p', b'k', b'g', b'/', 0xED, 0xA0, 0xBD, 0xED, 0xB8, 0x80, b';',
    ]; // UTF-16 0xD83D, 0xDE00
    let desc_alpha = b"Lpkg/Alpha;".as_slice();
    let desc_nul: &[u8] = &[b'L', b'p', b'k', b'g', b'/', 0xC0, 0x80, b'A', b';']; // UTF-16 0x0000

    // Add in deliberately scrambled order.
    let c_zebra = b.add_class_mutf8(desc_zebra, AccessFlags::PUBLIC);
    let c_pua = b.add_class_mutf8(desc_pua, AccessFlags::PUBLIC);
    let c_alpha = b.add_class_mutf8(desc_alpha, AccessFlags::PUBLIC);
    let c_astral = b.add_class_mutf8(desc_astral, AccessFlags::PUBLIC);
    let c_nul = b.add_class_mutf8(desc_nul, AccessFlags::PUBLIC);

    // Export in reverse + with duplicates.
    b.add_exported_class(c_zebra);
    b.add_exported_class(c_pua);
    b.add_exported_class(c_alpha);
    b.add_exported_class(c_zebra);
    b.add_exported_class(c_nul);
    b.add_exported_class(c_astral);

    // Add defined methods on `Lpkg/Alpha;` in reverse alphabetical & mixed
    // UTF-16 length order, plus two overloads of `"ab"` and two fields in
    // reverse alphabetical order (`field_z`, `field_a`) to verify fields keep
    // declaration order while methods sort by `(utf16_len, mutf8_bytes)`.
    let _f_z = b.add_field(
        c_alpha,
        "field_z",
        StaticType::I32,
        AccessFlags::PUBLIC,
        None,
    );
    let _f_a = b.add_field(
        c_alpha,
        "field_a",
        StaticType::I32,
        AccessFlags::PUBLIC,
        None,
    );

    let p_noarg = b.add_proto(StaticType::I32, &[]);
    let p_i32 = b.add_proto(StaticType::I32, &[StaticType::I32]);
    let p_i64 = b.add_proto(StaticType::I32, &[StaticType::I64]);

    let m_zzz = b.add_method(
        c_alpha,
        "zzz",
        p_noarg,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    let m_ab_i64 = b.add_method(
        c_alpha,
        "ab",
        p_i64,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    let m_a = b.add_method(
        c_alpha,
        "a",
        p_noarg,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    let m_ab_i32 = b.add_method(
        c_alpha,
        "ab",
        p_i32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    let m_aa = b.add_method(
        c_alpha,
        "aa",
        p_noarg,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );

    for (mid, val) in [
        (m_zzz, 100),
        (m_ab_i64, 200),
        (m_a, 10),
        (m_ab_i32, 201),
        (m_aa, 20),
    ] {
        let num_args = if mid == m_ab_i64 || mid == m_ab_i32 {
            1
        } else {
            0
        };
        b.method_set_body(
            mid,
            0,
            num_args,
            &[StaticBytecode::Ldai(Imm(val)), StaticBytecode::Return],
        )
        .expect("set leaf body");
    }

    // Pre-encode `StaticMethodId::entity_id()` call handles on `c_zebra::caller`
    // BEFORE `finalize()` sorts `c_alpha`'s inline `MethodItem`s!
    let m_caller = b.add_method(
        c_zebra,
        "caller",
        p_noarg,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m_caller,
        2,
        0,
        &[
            StaticBytecode::CallShort(m_zzz.entity_id(), Reg(0), Reg(0)),
            StaticBytecode::Movi(Reg(0), Imm(7)),
            StaticBytecode::CallShort(m_ab_i64.entity_id(), Reg(0), Reg(0)),
            StaticBytecode::Movi(Reg(1), Imm(9)),
            StaticBytecode::CallShort(m_ab_i32.entity_id(), Reg(1), Reg(0)),
            StaticBytecode::CallShort(m_a.entity_id(), Reg(0), Reg(0)),
            StaticBytecode::CallShort(m_aa.entity_id(), Reg(0), Reg(0)),
            StaticBytecode::Return,
        ],
    )
    .expect("set caller body");

    let bytes = b.finalize().expect("finalize");
    assert!(validate_checksum(&bytes));
    inspect_summary(&bytes, true).expect("verify summary");

    // Inspect raw `header.class_idx` (`num_classes` at +0x20, `class_idx_off` at +0x24)
    // to verify exact `CompareMUtf8ToMUtf8` descriptor ordering on wire!
    let num_classes = read_u32_le(&bytes, 0x20) as usize;
    let class_idx_off = read_u32_le(&bytes, 0x24) as usize;
    assert_eq!(num_classes, 5);
    let wire_class_descs: Vec<&[u8]> = (0..num_classes)
        .map(|i| {
            let cls_off = read_u32_le(&bytes, class_idx_off + i * 4) as usize;
            read_string_item_mutf8(&bytes, cls_off)
        })
        .collect();
    assert_eq!(
        wire_class_descs,
        vec![desc_nul, desc_alpha, desc_zebra, desc_astral, desc_pua],
        "header.class_idx must follow Panda CompareMUtf8ToMUtf8 UTF-16 unit ordering"
    );

    // Inspect `export_table` (`0.1.0.7` header offset 44 = `0x2c` writes `[has_metadata=0, off0..off4]`).
    let export_off = read_u32_le(&bytes, 44) as usize;
    assert_eq!(read_u32_le(&bytes, export_off), 0);
    let wire_export_descs: Vec<&[u8]> = (0..5)
        .map(|i| {
            let cls_off = read_u32_le(&bytes, export_off + 4 + i * 4) as usize;
            read_string_item_mutf8(&bytes, cls_off)
        })
        .collect();
    assert_eq!(
        wire_export_descs,
        vec![desc_nul, desc_alpha, desc_zebra, desc_astral, desc_pua],
        "export_table must be deduplicated and sorted by CompareMUtf8ToMUtf8"
    );

    // Decode and verify `MethodCompByName` (`(utf16_len, mutf8_bytes)`, stable on ties),
    // field declaration order, and intact `StaticMethodId` call targets!
    let file = decode(&bytes).expect("decode");
    let alpha_sid = file.strings.get("Lpkg/Alpha;").expect("Alpha sid");
    let alpha_cls = &file.classes[&alpha_sid];

    let field_names: Vec<&str> = alpha_cls
        .fields
        .iter()
        .map(|f| file.strings.resolve(f.name).expect("field name"))
        .collect();
    assert_eq!(field_names, vec!["field_z", "field_a"]);

    let method_sigs: Vec<(&str, Vec<Type>)> = alpha_cls
        .methods
        .iter()
        .map(|m| {
            (
                file.strings.resolve(m.name).expect("method name"),
                m.arg_types.clone(),
            )
        })
        .collect();
    assert_eq!(
        method_sigs,
        vec![
            ("a", vec![]),
            ("aa", vec![]),
            ("ab", vec![Type::I64]),
            ("ab", vec![Type::I32]),
            ("zzz", vec![]),
        ]
    );

    // Disassemble `caller` and verify every pre-encoded `StaticMethodId` call
    // still targets its exact method signature in `.pa`!
    let raw_pa = emit_file(&file, "sort.abc");
    let pa = String::from_utf8_lossy(&raw_pa);
    assert!(pa.contains("call.short <static> pkg.Alpha.zzz:()"));
    assert!(pa.contains("call.short <static> pkg.Alpha.ab:(i64), v0"));
    assert!(pa.contains("call.short <static> pkg.Alpha.ab:(i32), v1"));
    assert!(pa.contains("call.short <static> pkg.Alpha.a:()"));
    assert!(pa.contains("call.short <static> pkg.Alpha.aa:()"));
}

// ---------------------------------------------------------------------------
// 2. Backwards-Compatible `File` Static Metadata Accessors, Auto-Export
//    `ETSGLOBAL`, and Region-Only Foreign Class Visibility
// ---------------------------------------------------------------------------

#[test]
fn file_static_metadata_accessors_auto_export_and_region_only_visibility() {
    let mut b = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    b.set_quickened_flag(0xA55A_0001);
    b.set_export_metadata(b"meta-7b".to_vec());

    let c_ets = b.add_class("Lapp/ETSGLOBAL;", AccessFlags::PUBLIC);
    let _c_priv_ets = b.add_class("Lpriv/ETSGLOBAL;", AccessFlags::empty());
    let _c_other = b.add_class("Lapp/Helper;", AccessFlags::PUBLIC);
    let _c_header_ext = b.add_external_class("Lext/HeaderVisible;");
    let c_region_ext = b.add_region_only_external_class("Lext/RegionOnly;");

    let p_void = b.add_proto(StaticType::Void, &[StaticType::Reference(c_region_ext)]);
    let m = b.add_method(
        c_ets,
        "run",
        p_void,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(m, 0, 1, &[StaticBytecode::ReturnVoid])
        .expect("set body");
    // Deliberately leave `export_table` empty in `b`!

    let bytes = b.finalize().expect("finalize");
    let mut file = decode(&bytes).expect("decode");

    // 1. Verify decoded metadata accessors.
    assert_eq!(file.static_quickened_flag(), 0xA55A_0001);
    assert_eq!(file.static_exported_classes(), Some([].as_slice()));
    assert_eq!(file.static_export_metadata(), Some(b"meta-7b".as_slice()));

    let header_ext_sid = file
        .strings
        .get("Lext/HeaderVisible;")
        .expect("HeaderVisible");
    let region_ext_sid = file.strings.get("Lext/RegionOnly;").expect("RegionOnly");
    assert!(!file.is_static_region_only_class(header_ext_sid));
    assert!(file.is_static_region_only_class(region_ext_sid));

    // 2. Re-encoding when `exported_classes == Some(&[])` MUST preserve the
    //    explicit empty export table (no auto-export!).
    let reencoded_empty =
        encode_with_options(&file, EncodeOptions { verify: true }).expect("encode empty exports");
    assert_eq!(
        inspect_exported_classes(&reencoded_empty).expect("inspect exports"),
        Vec::<String>::new()
    );
    assert_eq!(
        inspect_export_metadata(&reencoded_empty).expect("inspect meta"),
        Some(b"meta-7b".to_vec())
    );
    let file_re = decode(&reencoded_empty).expect("decode reencoded");
    assert_eq!(file_re.static_quickened_flag(), 0xA55A_0001);
    let h_sid_re = file_re.strings.get("Lext/HeaderVisible;").unwrap();
    let r_sid_re = file_re.strings.get("Lext/RegionOnly;").unwrap();
    assert!(!file_re.is_static_region_only_class(h_sid_re));
    assert!(file_re.is_static_region_only_class(r_sid_re));

    // 3. Clearing `exported_classes` to `None` triggers auto-export of defined
    //    `PUBLIC` `*/ETSGLOBAL;` and `LETSGLOBAL;` classes (and ONLY those!),
    //    while newly added external classes default `[` / `{` / `L{` to
    //    region-only and normal `L...;` to `in_header_class_idx = true`!
    file.set_static_exported_classes(None);
    file.set_static_quickened_flag(7);
    file.set_static_export_metadata(None);

    let root_ets_sid = file.strings.get_or_intern("LETSGLOBAL;");
    let ext_ets_sid = file.strings.get_or_intern("Lext/ETSGLOBAL;");
    let new_arr_sid = file.strings.get_or_intern("[I");
    let new_union_sid = file.strings.get_or_intern("{ULa/A;Lb/B;}");
    let new_l_union_sid = file.strings.get_or_intern("L{ULc/C;Ld/D;};");
    let new_norm_ext_sid = file.strings.get_or_intern("Lext/BrandNew;");

    let template_cls = file.classes[&header_ext_sid].clone();
    let mut root_ets_cls = template_cls.clone();
    root_ets_cls.descriptor = root_ets_sid;
    root_ets_cls.name = root_ets_sid;
    root_ets_cls.is_external = false;
    root_ets_cls.access_flags = AccessFlags::PUBLIC;
    root_ets_cls.source_lang = SourceLang::ArkTs;
    file.classes.insert(root_ets_sid, root_ets_cls);

    for (sid, flags) in [
        (ext_ets_sid, AccessFlags::PUBLIC),
        (new_arr_sid, AccessFlags::empty()),
        (new_union_sid, AccessFlags::empty()),
        (new_l_union_sid, AccessFlags::empty()),
        (new_norm_ext_sid, AccessFlags::empty()),
    ] {
        let mut ext_cls = template_cls.clone();
        ext_cls.descriptor = sid;
        ext_cls.name = sid;
        ext_cls.is_external = true;
        ext_cls.access_flags = flags;
        file.classes.insert(sid, ext_cls);
    }
    // Ensure the new region-only external classes are actually referenced in a
    // method prototype so `RegionHeader` indexes them!
    let app_ets_sid = file.strings.get("Lapp/ETSGLOBAL;").unwrap();
    file.classes.get_mut(&app_ets_sid).unwrap().methods[0].arg_types = vec![
        Type::Reference(region_ext_sid),
        Type::Reference(new_arr_sid),
        Type::Reference(new_union_sid),
        Type::Reference(new_l_union_sid),
        Type::Reference(new_norm_ext_sid),
    ];
    file.classes.get_mut(&app_ets_sid).unwrap().methods[0]
        .body
        .as_mut()
        .unwrap()
        .num_args = 5;

    let auto_bytes =
        encode_with_options(&file, EncodeOptions { verify: true }).expect("encode auto exports");
    assert_eq!(
        inspect_exported_classes(&auto_bytes).expect("auto exported classes"),
        vec!["LETSGLOBAL;".to_owned(), "Lapp/ETSGLOBAL;".to_owned()]
    );
    assert_eq!(inspect_export_metadata(&auto_bytes).unwrap(), None);

    let decoded_auto = decode(&auto_bytes).expect("decode auto");
    assert_eq!(decoded_auto.static_quickened_flag(), 7);
    assert!(
        !decoded_auto
            .is_static_region_only_class(decoded_auto.strings.get("Lext/HeaderVisible;").unwrap())
    );
    assert!(
        decoded_auto
            .is_static_region_only_class(decoded_auto.strings.get("Lext/RegionOnly;").unwrap())
    );
    assert!(
        !decoded_auto
            .is_static_region_only_class(decoded_auto.strings.get("Lext/BrandNew;").unwrap())
    );
    assert!(decoded_auto.is_static_region_only_class(decoded_auto.strings.get("[I").unwrap()));
    assert!(
        decoded_auto
            .is_static_region_only_class(decoded_auto.strings.get("{ULa/A;Lb/B;}").unwrap())
    );
    assert!(
        decoded_auto
            .is_static_region_only_class(decoded_auto.strings.get("L{ULc/C;Ld/D;};").unwrap())
    );
}

// ---------------------------------------------------------------------------
// 3. Comprehensive `0.0.0.6` & `0.1.0.7` `decode -> encode -> decode`
//    Lossless Round-Trip (All Items, Annotations, DebugInfo, Lone Surrogates)
// ---------------------------------------------------------------------------

fn build_all_features_static_abc(version: Version) -> Vec<u8> {
    let mut b = StaticAbcBuilder::with_version(version);
    b.set_quickened_flag(0x1234_5678);
    if version == Version::new(0, 1, 0, 7) {
        b.set_export_metadata(b"unaligned-13b".to_vec());
    }

    // Lone-surrogate + MUTF-8 NUL raw strings.
    let s_surrogate = b.intern_mutf8(&[b'p', b'r', b'e', 0xED, 0xA0, 0x80, b's', b'u', b'f']);
    let s_nul = b.intern_mutf8(&[b'a', 0xC0, 0x80, b'b']);
    let s_hello = b.intern_string("hello-static");
    let s_src_file = b.intern_string("demo/Widget.ets");
    let s_src_code = b.intern_string("export class Widget {}");

    let c_obj = b.add_external_class("Lstd/core/Object;");
    let c_str = b.add_external_class("Lstd/core/String;");
    let c_err = b.add_external_class("Lstd/core/Exception;");
    let c_iface = b.add_external_class("Ldemo/Renderable;");
    let c_i32_arr = b.add_region_only_external_class("[I");
    let c_console = b.add_region_only_external_class("Lstd/core/Console;");
    let c_ann = b.add_external_class("Ldemo/MetaAnn;");
    let c_child_ann = b.add_external_class("Ldemo/ChildAnn;");
    let c_enum = b.add_class("Ldemo/Color;", AccessFlags::PUBLIC | AccessFlags::ENUM);

    let f_enum_red = b.add_field(
        c_enum,
        "RED",
        StaticType::Reference(c_enum),
        AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::FINAL | AccessFlags::ENUM,
        None,
    );

    let f_console_out = b.add_external_field(
        c_console,
        "OUT",
        StaticType::Reference(c_console),
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    let p_console_log = b.add_proto(
        StaticType::Void,
        &[
            StaticType::Reference(c_console),
            StaticType::Reference(c_str),
        ],
    );
    let m_console_log = b.add_external_method(c_console, "log", p_console_log, AccessFlags::PUBLIC);

    let c_widget = b.add_class("Ldemo/Widget;", AccessFlags::PUBLIC);
    b.class_set_super(c_widget, c_obj);
    b.class_add_interface(c_widget, c_iface);
    b.class_set_source_lang(c_widget, Some(SourceLang::ArkTs));
    b.class_set_source_file(c_widget, s_src_file);
    b.add_exported_class(c_widget);
    b.add_exported_class(c_enum);

    // Typed & tagged literal arrays.
    let la_u1 = b.add_typed_literal_array(StaticTypedArray::U1(vec![true, false, true]));
    let la_u8 = b.add_typed_literal_array(StaticTypedArray::U8(vec![1, 255]));
    let la_i8 = b.add_typed_literal_array(StaticTypedArray::I8(vec![-128, 127]));
    let la_u16 = b.add_typed_literal_array(StaticTypedArray::U16(vec![1000, 65535]));
    let la_i16 = b.add_typed_literal_array(StaticTypedArray::I16(vec![-32000, 32000]));
    let la_u32 = b.add_typed_literal_array(StaticTypedArray::U32(vec![0xDEAD_BEEF]));
    let la_i32 = b.add_typed_literal_array(StaticTypedArray::I32(vec![-42, 0, 99]));
    let la_u64 = b.add_typed_literal_array(StaticTypedArray::U64(vec![0xFFFF_FFFF_0000_0001]));
    let la_i64 = b.add_typed_literal_array(StaticTypedArray::I64(vec![-9_000_000_000]));
    let la_f32 = b.add_typed_literal_array(StaticTypedArray::F32(vec![1.5, -2.25]));
    let la_f64 = b.add_typed_literal_array(StaticTypedArray::F64(vec![3.125, -0.5]));
    let la_str = b.add_typed_literal_array(StaticTypedArray::String(vec![s_hello, s_surrogate]));
    let _ = (
        la_u1, la_u8, la_i8, la_u16, la_i16, la_u32, la_u64, la_i64, la_f32, la_f64, la_str,
    );

    // All FieldValue initializers on `c_widget`.
    let _f_bool = b.add_field(
        c_widget,
        "f_bool",
        StaticType::Bool,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::I32(1)),
    );
    let _f_i8 = b.add_field(
        c_widget,
        "f_i8",
        StaticType::I8,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::I32(-12)),
    );
    let _f_u8 = b.add_field(
        c_widget,
        "f_u8",
        StaticType::U8,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::I32(200)),
    );
    let _f_i16 = b.add_field(
        c_widget,
        "f_i16",
        StaticType::I16,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::I32(-1234)),
    );
    let _f_u16 = b.add_field(
        c_widget,
        "f_u16",
        StaticType::U16,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::I32(50000)),
    );
    let f_i32 = b.add_field(
        c_widget,
        "f_i32",
        StaticType::I32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::I32(-987_654)),
    );
    let _f_u32 = b.add_field(
        c_widget,
        "f_u32",
        StaticType::U32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::InlineU32(0x8000_0005)),
    );
    let _f_i64 = b.add_field(
        c_widget,
        "f_i64",
        StaticType::I64,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::I64(-123_456_789_012)),
    );
    let _f_u64 = b.add_field(
        c_widget,
        "f_u64",
        StaticType::U64,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::U64(0x9000_0000_0000_0007)),
    );
    let _f_f32 = b.add_field(
        c_widget,
        "f_f32",
        StaticType::F32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::F32(2.5)),
    );
    let _f_f64 = b.add_field(
        c_widget,
        "f_f64",
        StaticType::F64,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::F64(-6.25)),
    );
    let _f_str = b.add_field(
        c_widget,
        "f_str",
        StaticType::Reference(c_str),
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::String(s_surrogate)),
    );
    let _f_arr = b.add_field(
        c_widget,
        "f_arr",
        StaticType::Reference(c_i32_arr),
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::LiteralArray(la_i32)),
    );

    // Methods on `c_widget`.
    let p_work = b.add_proto(
        StaticType::I32,
        &[StaticType::I32, StaticType::Reference(c_str)],
    );
    let m_work = b.add_method(c_widget, "work", p_work, AccessFlags::PUBLIC);

    let la_tagged = b.add_literal_array(vec![
        StaticLiteralElem::Bool(true),
        StaticLiteralElem::I32(-77),
        StaticLiteralElem::F32(1.25),
        StaticLiteralElem::F64(9.5),
        StaticLiteralElem::String(s_nul),
        StaticLiteralElem::BigInt(-999_999_999_999),
        StaticLiteralElem::Method(m_work),
        StaticLiteralElem::GeneratorMethod(m_work),
        StaticLiteralElem::AsyncGeneratorMethod(m_work),
        StaticLiteralElem::AsyncMethod(m_work),
        StaticLiteralElem::Accessor(1),
        StaticLiteralElem::MethodAffiliate(2),
        StaticLiteralElem::LiteralArray(la_i32),
        StaticLiteralElem::NullValue(0),
    ]);

    // Method body exercising all 5 `StaticEntityKind`s + try/catch + debug info!
    b.method_set_body(
        m_work,
        3,
        3, // this (a0), x (a1), msg (a2)
        &[
            StaticBytecode::LdaStr(s_surrogate.entity_id()),
            StaticBytecode::StaObj(Reg(0)),
            StaticBytecode::LdaConst(Reg(1), la_i32.entity_id()),
            StaticBytecode::Newarr(Reg(2), Reg(4), c_i32_arr.entity_id()),
            StaticBytecode::LdstaticObj(f_console_out.entity_id()),
            StaticBytecode::StaObj(Reg(2)),
            StaticBytecode::CallVirtShort(m_console_log.entity_id(), Reg(2), Reg(0)),
            StaticBytecode::LdaType(EntityId(5)), // primitive I32 -> raw 5
            StaticBytecode::Lda(Reg(4)),
            StaticBytecode::Return,
            // Catch handler at insn 10..12
            StaticBytecode::Ldai(Imm(-1)),
            StaticBytecode::Return,
        ],
    )
    .expect("set work body");

    b.method_add_try_block(
        m_work,
        StaticTryDef {
            start_insn: 0,
            end_insn: 10,
            catches: vec![
                StaticCatchDef {
                    type_class: Some(c_err),
                    handler_insn: 10,
                    end_insn: 12,
                },
                StaticCatchDef {
                    type_class: None,
                    handler_insn: 10,
                    end_insn: 12,
                },
            ],
        },
    );

    let s_p_x = b.intern_string("x");
    let s_p_msg = b.intern_string("msg");
    let s_lv_tmp = b.intern_string("tmp");
    let s_lv_ty = b.intern_string("Lstd/core/String;");
    let s_lv_sig = b.intern_string("Lstd/core/String;<T>");
    b.method_set_debug_info(
        m_work,
        StaticMethodDebugDef {
            line_start: 10,
            source_file: Some(s_src_file),
            source_code: Some(s_src_code),
            param_names: Vec::new(),
            lines: vec![(2, 11), (6, 14), (10, 20)],
            columns: vec![(0, 4), (6, 8)],
            locals: vec![
                StaticDebugLocalDef {
                    reg: 0,
                    name: s_lv_tmp,
                    type_name: s_lv_ty,
                    type_signature: Some(s_lv_sig),
                    start_insn: 1,
                    end_insn: 6,
                },
                // Register 0 reused at exact end PC!
                StaticDebugLocalDef {
                    reg: 0,
                    name: s_p_msg,
                    type_name: s_lv_ty,
                    type_signature: None,
                    start_insn: 6,
                    end_insn: 10,
                },
            ],
        },
    );
    // Unnamed implicit `this` slot (`None`) + named `x`, `msg`!
    b.method_set_debug_param_slots(m_work, vec![None, Some(s_p_x), Some(s_p_msg)]);

    // Annotations covering EVERY `StaticAnnotationValue` scalar & array variant!
    let e_child_k = b.intern_string("k");
    let ann_child0 = b.add_annotation(
        c_child_ann,
        vec![StaticAnnotationElem {
            name: e_child_k,
            value: StaticAnnotationValue::I32(10),
        }],
    );
    let ann_child1 = b.add_annotation(
        c_child_ann,
        vec![StaticAnnotationElem {
            name: e_child_k,
            value: StaticAnnotationValue::I32(11),
        }],
    );
    let ann_child2 = b.add_annotation(
        c_child_ann,
        vec![StaticAnnotationElem {
            name: e_child_k,
            value: StaticAnnotationValue::I32(22),
        }],
    );

    let mk_elem = |b: &mut StaticAbcBuilder, name: &str, value: StaticAnnotationValue| {
        let sid = b.intern_string(name);
        StaticAnnotationElem { name: sid, value }
    };
    let mega_elems = vec![
        mk_elem(&mut b, "s_u1", StaticAnnotationValue::Bool(true)),
        mk_elem(&mut b, "s_i8", StaticAnnotationValue::I8(-5)),
        mk_elem(&mut b, "s_u8", StaticAnnotationValue::U8(250)),
        mk_elem(&mut b, "s_i16", StaticAnnotationValue::I16(-300)),
        mk_elem(&mut b, "s_u16", StaticAnnotationValue::U16(60000)),
        mk_elem(&mut b, "s_i32", StaticAnnotationValue::I32(-100_000)),
        mk_elem(&mut b, "s_u32", StaticAnnotationValue::U32(0xF000_0001)),
        mk_elem(&mut b, "s_i64", StaticAnnotationValue::I64(-5_000_000_000)),
        mk_elem(
            &mut b,
            "s_u64",
            StaticAnnotationValue::U64(0x8000_0000_0000_0009),
        ),
        mk_elem(&mut b, "s_f32", StaticAnnotationValue::F32(1.5)),
        mk_elem(&mut b, "s_f64", StaticAnnotationValue::F64(-2.75)),
        mk_elem(&mut b, "s_str", StaticAnnotationValue::String(s_hello)),
        mk_elem(&mut b, "s_nullstr", StaticAnnotationValue::StringNullptr),
        mk_elem(&mut b, "s_void", StaticAnnotationValue::Void),
        mk_elem(&mut b, "s_cls", StaticAnnotationValue::Record(c_widget)),
        mk_elem(&mut b, "s_mth", StaticAnnotationValue::Method(m_work)),
        mk_elem(&mut b, "s_enum", StaticAnnotationValue::Enum(f_enum_red)),
        mk_elem(
            &mut b,
            "s_ann",
            StaticAnnotationValue::Annotation(ann_child0),
        ),
        mk_elem(
            &mut b,
            "s_lit",
            StaticAnnotationValue::LiteralArray(la_tagged),
        ),
        mk_elem(
            &mut b,
            "s_mh",
            StaticAnnotationValue::MethodHandle {
                handle_type: 0x04, // INVOKE_INSTANCE
                target: StaticMethodHandleTarget::Method(m_work),
            },
        ),
        mk_elem(&mut b, "a_empty_h", StaticAnnotationValue::EmptyArray),
        mk_elem(
            &mut b,
            "a_u1",
            StaticAnnotationValue::U1Array(vec![true, false]),
        ),
        mk_elem(&mut b, "a_i8", StaticAnnotationValue::I8Array(vec![-1, 2])),
        mk_elem(
            &mut b,
            "a_u8",
            StaticAnnotationValue::U8Array(vec![10, 200]),
        ),
        mk_elem(
            &mut b,
            "a_i16",
            StaticAnnotationValue::I16Array(vec![-1000, 1000]),
        ),
        mk_elem(
            &mut b,
            "a_u16",
            StaticAnnotationValue::U16Array(vec![1, 65000]),
        ),
        mk_elem(
            &mut b,
            "a_i32",
            StaticAnnotationValue::I32Array(vec![-10, 20]),
        ),
        mk_elem(
            &mut b,
            "a_u32",
            StaticAnnotationValue::U32Array(vec![1, 0x9000_0000]),
        ),
        mk_elem(
            &mut b,
            "a_i64",
            StaticAnnotationValue::I64Array(vec![-9_999_999_999]),
        ),
        mk_elem(
            &mut b,
            "a_u64",
            StaticAnnotationValue::U64Array(vec![0xA000_0000_0000_0001]),
        ),
        mk_elem(
            &mut b,
            "a_f32",
            StaticAnnotationValue::F32Array(vec![0.5, -1.5]),
        ),
        mk_elem(
            &mut b,
            "a_f64",
            StaticAnnotationValue::F64Array(vec![10.25, -20.5]),
        ),
        mk_elem(
            &mut b,
            "a_str",
            StaticAnnotationValue::StringArray(vec![s_hello, s_surrogate]),
        ),
        mk_elem(
            &mut b,
            "a_cls",
            StaticAnnotationValue::RecordArray(vec![c_widget, c_i32_arr]),
        ),
        mk_elem(
            &mut b,
            "a_mth",
            StaticAnnotationValue::MethodArray(vec![m_work, m_console_log]),
        ),
        mk_elem(
            &mut b,
            "a_enum",
            StaticAnnotationValue::EnumArray(vec![f_enum_red]),
        ),
        mk_elem(
            &mut b,
            "a_ann",
            StaticAnnotationValue::AnnotationArray(vec![ann_child1, ann_child2]),
        ),
        mk_elem(
            &mut b,
            "a_mh",
            StaticAnnotationValue::MethodHandleArray(vec![(
                0x00, // PUT_STATIC
                StaticMethodHandleTarget::Field(f_i32),
            )]),
        ),
    ];
    let ann_mega = b.add_annotation(c_ann, mega_elems);

    let mk_child = |b: &mut StaticAbcBuilder, val: i32| {
        b.add_annotation(
            c_child_ann,
            vec![StaticAnnotationElem {
                name: e_child_k,
                value: StaticAnnotationValue::I32(val),
            }],
        )
    };
    // Attach distinct `AnnotationItem` instances across all 4 class buckets,
    // all 4 method buckets, 2 field buckets, and 2 param annotation buckets!
    b.class_add_annotation(c_widget, ann_mega);
    let c_rt = mk_child(&mut b, 101);
    let c_ty = mk_child(&mut b, 102);
    let c_rtty = mk_child(&mut b, 103);
    b.class_add_runtime_annotation(c_widget, c_rt);
    b.class_add_type_annotation(c_widget, c_ty);
    b.class_add_runtime_type_annotation(c_widget, c_rtty);

    let f_ct = mk_child(&mut b, 201);
    let f_rt = mk_child(&mut b, 202);
    b.field_add_annotation(f_i32, f_ct);
    b.field_add_runtime_annotation(f_i32, f_rt);

    let m_rt = mk_child(&mut b, 301);
    let m_ty = mk_child(&mut b, 302);
    let m_rtty = mk_child(&mut b, 303);
    let p_ct0 = mk_child(&mut b, 401);
    let p_ct1 = mk_child(&mut b, 402);
    let p_rt1 = mk_child(&mut b, 403);
    b.method_add_annotation(m_work, ann_mega);
    b.method_add_runtime_annotation(m_work, m_rt);
    b.method_add_type_annotation(m_work, m_ty);
    b.method_add_runtime_type_annotation(m_work, m_rtty);
    b.method_set_param_annotations(m_work, vec![vec![p_ct0], vec![p_ct1]]);
    b.method_set_runtime_param_annotations(m_work, vec![vec![], vec![p_rt1]]);

    b.finalize().expect("finalize all-features static abc")
}

#[test]
fn comprehensive_decode_encode_pandasm_roundtrip_v0006_and_v0107() {
    for version in [Version::new(0, 0, 0, 6), Version::new(0, 1, 0, 7)] {
        let bytes1 = build_all_features_static_abc(version);
        let file1 = decode(&bytes1).expect("decode1");
        let lazy1 = decode_lazy(Arc::from(bytes1.as_slice())).expect("decode_lazy1");

        let bytes2 = encode_with_options(&file1, EncodeOptions { verify: true })
            .expect("encode_with_options(verify: true)");
        let bytes2_lazy = encode_with_options(&lazy1, EncodeOptions { verify: true })
            .expect("encode lazy static file");
        assert_eq!(
            bytes2, bytes2_lazy,
            "lazy StaticCodeStorage::Span encode must match eager decode bit-for-bit"
        );

        let file2 = decode(&bytes2).expect("decode2");

        // 1. Semantic `.pa` disassembly parity across `decode -> encode -> decode`,
        //    plus byte-exact `.pa` & `.abc` idempotence on re-encode (`file2 -> file3`)!
        let pa1 = emit_file(&file1, "all_features.abc");
        let pa2 = emit_file(&file2, "all_features.abc");
        assert_eq!(
            canonicalize_pa_ann_ids(&pa1),
            canonicalize_pa_ann_ids(&pa2),
            "pandasm output differed after static encode round-trip for {version:?}"
        );

        // 2. Bit-exact `N20` container & `.pa` re-encode idempotence (`bytes2 == bytes3`, `pa2 == pa3`).
        let bytes3 = encode_with_options(&file2, EncodeOptions { verify: true }).expect("encode3");
        assert_eq!(
            bytes2, bytes3,
            "static encode must be N20 bit-exact idempotent"
        );
        let file3 = decode(&bytes3).expect("decode3");
        let pa3 = emit_file(&file3, "all_features.abc");
        assert_eq!(
            pa2, pa3,
            "pandasm output must be byte-exact (including exact id_<offset>) on re-encode"
        );

        // 3. Verify lone-surrogate & MUTF-8 NUL strings survived losslessly without
        //    U+FFFD replacement corruption!
        let w_sid = file2.strings.get("Ldemo/Widget;").expect("Widget");
        let w_cls = &file2.classes[&w_sid];
        let f_str = w_cls
            .fields
            .iter()
            .find(|f| file2.strings.resolve(f.name) == Some("f_str"))
            .expect("f_str");
        let Some(FieldValue::String(surr_sid)) = f_str.initial_value else {
            panic!("expected FieldValue::String on f_str");
        };
        assert_eq!(
            file2.strings.to_mutf8_bytes(surr_sid).as_deref(),
            Some([b'p', b'r', b'e', 0xED, 0xA0, 0x80, b's', b'u', b'f'].as_slice()),
            "lone surrogate MUTF-8 bytes must round-trip losslessly"
        );

        // 4. Verify `MethodDebugInfo`, `ParamAnnotations`, and `TryBlock`s survived!
        let m_work = w_cls
            .methods
            .iter()
            .find(|m| file2.strings.resolve(m.name) == Some("work"))
            .expect("work");
        assert_eq!(m_work.param_annotations.compile_time.len(), 2);
        assert_eq!(m_work.param_annotations.runtime.len(), 2);
        let dbg1 = file1.classes[&file1.strings.get("Ldemo/Widget;").unwrap()]
            .methods
            .iter()
            .find(|m| file1.strings.resolve(m.name) == Some("work"))
            .unwrap()
            .debug
            .as_ref()
            .unwrap();
        let dbg2 = m_work.debug.as_ref().expect("debug info preserved");
        assert_eq!(dbg1.line_table, dbg2.line_table);
        assert_eq!(dbg1.column_table, dbg2.column_table);
        assert_eq!(dbg1.local_vars.len(), dbg2.local_vars.len());
        assert_eq!(dbg1.params.len(), dbg2.params.len());
        assert_eq!(file2.strings.resolve(dbg2.params[0].name), Some(""));
        assert_eq!(file2.strings.resolve(dbg2.params[1].name), Some("x"));
        assert_eq!(file2.strings.resolve(dbg2.params[2].name), Some("msg"));

        // 5. Non-empty untyped `'H'` (`0x48`) annotation array MUST be rejected on `encode`!
        let mut bad_file = file2.clone();
        let ann_cls_sid = bad_file.strings.get_or_intern("Ldemo/BadAnn;");
        let elem_sid = bad_file.strings.get_or_intern("bad");
        bad_file
            .classes
            .get_mut(&w_sid)
            .unwrap()
            .annotations
            .compile_time
            .push(Annotation {
                class_descriptor: ann_cls_sid,
                elements: vec![AnnotationElem {
                    name: elem_sid,
                    value: AnnotationValue::Array {
                        tag: b'H', // 0x48 untyped Array
                        values: vec![AnnotationValue::I32(1)],
                    },
                }],
            });
        assert!(
            matches!(encode(&bad_file), Err(Error::Malformed { .. })),
            "non-empty 'H' 0x48 annotation array must be rejected"
        );
    }
}

// ---------------------------------------------------------------------------
// 4. Multi-Region `IndexSection` (`> MAX_INDEX_16 = 65,534`) Relocation
// ---------------------------------------------------------------------------

#[test]
fn multi_region_index_section_above_65534_relocates_and_verifies() {
    let mut b = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));

    // Create 65,540 external classes so `12 + classes.len() = 65,552 > 65,534`,
    // forcing `StaticAbcBuilder::finalize` to partition `IndexSection` into
    // multiple `IndexHeader` regions (`num_indexes >= 2`).
    let ext_count = 65_540usize;
    let mut ext_ids = Vec::with_capacity(ext_count);
    for i in 0..ext_count {
        let desc = format!("Lext/C{i:05};");
        ext_ids.push(b.add_region_only_external_class(&desc));
    }
    let first_ext = ext_ids[0];
    let last_ext = ext_ids[ext_count - 1];

    let c_main = b.add_class("Lapp/ETSGLOBAL;", AccessFlags::PUBLIC);
    b.add_exported_class(c_main);

    let p_first = b.add_proto(StaticType::Reference(first_ext), &[]);
    let p_last = b.add_proto(StaticType::Reference(last_ext), &[]);

    let m_first = b.add_method(
        c_main,
        "useFirst",
        p_first,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m_first,
        1,
        0,
        &[
            StaticBytecode::Checkcast(first_ext.entity_id()),
            StaticBytecode::MovNull(Reg(0)),
            StaticBytecode::LdaObj(Reg(0)),
            StaticBytecode::ReturnObj,
        ],
    )
    .expect("set m_first");

    let m_last = b.add_method(
        c_main,
        "useLast",
        p_last,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m_last,
        1,
        0,
        &[
            StaticBytecode::Checkcast(last_ext.entity_id()),
            StaticBytecode::MovNull(Reg(0)),
            StaticBytecode::LdaObj(Reg(0)),
            StaticBytecode::ReturnObj,
        ],
    )
    .expect("set m_last");

    let bytes = b.finalize().expect("finalize multi-region static abc");
    assert!(validate_checksum(&bytes));

    // 72-byte static header offset 64 (`+0x40`) is `num_indexes`.
    let num_indexes = read_u32_le(&bytes, 64);
    assert!(
        num_indexes >= 2,
        "expected >= 2 IndexHeaders when 12 + classes.len() > 65,534, got {num_indexes}"
    );
    inspect_summary(&bytes, true).expect("inspect_summary verify on multi-region static abc");

    // Decode -> `encode_with_options(verify: true)` -> decode round-trip!
    let file = decode(&bytes).expect("decode multi-region");
    let pa1 = String::from_utf8(emit_file(&file, "multi.abc")).expect("emit pa1");
    assert!(pa1.contains("checkcast ext.C00000"));
    assert!(pa1.contains("checkcast ext.C65539"));

    let reencoded =
        encode_with_options(&file, EncodeOptions { verify: true }).expect("reencode multi-region");
    assert!(read_u32_le(&reencoded, 64) >= 2);
    let file2 = decode(&reencoded).expect("decode reencoded multi-region");
    let pa2 = String::from_utf8(emit_file(&file2, "multi.abc")).expect("emit pa2");
    assert_eq!(pa1, pa2);
}

// ---------------------------------------------------------------------------
// 5. Static `pandasm` `.pa` Parser (`parse_file` & `parse_file_with_version`)
// ---------------------------------------------------------------------------

#[test]
fn static_pandasm_parse_and_roundtrip_all_constructs() {
    let pa_src = br#".language eTS

.array array_0 i32 3 { 10 20 -30 }

.array array_1 std.core.String 2 { "alpha", "beta\n" }

.array array_2 {
	u1 1
	i32 -42
	i64 -9000000000
	f32 1.5
	f64 -3.25
	std.core.String "tagged"
	method pkg.Widget.compute:(pkg.Widget, i32)
	async_method pkg.ETSGLOBAL.entry:(i32, {Ustd.core.Null,std.core.String}[])
	method_affiliate 2
	nullvalue 0
	lit_offset array_0
}

.record std.core.Object <external>

.record std.core.String <external>

.record std.core.Null <external>

.record std.core.Exception <external>

.record pkg.ChildAnn <external, ets.annotation, access.record=public>

.record pkg.MetaAnn <external, ets.annotation, access.record=public>

.record pkg.Mode <ets.enum, final, access.record=public> {
	pkg.Mode FAST <static, final, access.field=public>
}

.record pkg.Widget <ets.extends=std.core.Object, access.record=public, ets.annotation.type=class, ets.annotation.class=pkg.ChildAnn, ets.annotation.id=id_0, ets.annotation.element.name=tag, ets.annotation.element.type=i32, ets.annotation.element.value=7, ets.annotation.type=runtime, ets.annotation.class=pkg.MetaAnn, ets.annotation.element.name=empty, ets.annotation.element.type=array, ets.annotation.element.value={}, ets.annotation.element.name=nums, ets.annotation.element.type=array, ets.annotation.element.array.component.type=i32, ets.annotation.element.value={1, -2, 3}, ets.annotation.element.name=nested, ets.annotation.element.type=annotation, ets.annotation.element.value=id_0, ets.annotation.element.name=mode, ets.annotation.element.type=enum, ets.annotation.element.value=pkg.Mode.FAST, ets.annotation.element.name=cls, ets.annotation.element.type=record, ets.annotation.element.value={Ustd.core.Null,std.core.String}[]> {
	i32 count = 42 <static, access.field=public, ets.annotation.type=class, ets.annotation.class=pkg.MetaAnn, ets.annotation.element.name=empty, ets.annotation.element.type=array, ets.annotation.element.value={}>
	f64 ratio = 2.5 <static, access.field=public>
	std.core.String title = "hi\t\"there\"" <static, access.field=public>
	i32[] presets = [10, 20, -30] <static, access.field=public>
	{Ustd.core.Null,std.core.String} label <access.field=public>
}

.record pkg.ETSGLOBAL <access.record=public> {
}

.function void pkg.Widget._ctor_(pkg.Widget a0) <ctor, access.function=public> {
	return.void
}

.function i32 pkg.Widget.compute(pkg.Widget a0, i32 a1) <access.function=public> {
	lda a1
	addi 1
	return
}

.function i32 pkg.ETSGLOBAL.helper0() <static, access.function=public> {
	ldai 0xffffffffffffffff
	return
}

.function i32 pkg.ETSGLOBAL.helper3(i32 a0, i32 a1, i32 a2) <static, access.function=public> {
	lda a0
	add2 a1
	add2 a2
	return
}

.function i32 pkg.ETSGLOBAL.entry(i32 a0, {Ustd.core.Null,std.core.String}[] a1) <static, access.function=public, ets.annotation.type=class, ets.annotation.class=pkg.MetaAnn, ets.annotation.element.name=empty, ets.annotation.element.type=array, ets.annotation.element.value={}> {
	movi v0, 5
	movi v1, 6
	movi v2, 7
try_begin:
	initobj.short pkg.Widget._ctor_:(pkg.Widget)
	sta.obj v3
	call.short <static> pkg.ETSGLOBAL.helper0:()
	call <static> pkg.ETSGLOBAL.helper3:(i32, i32, i32), v0, v1, v2
	call.acc.short <static> pkg.ETSGLOBAL.helper3:(i32, i32, i32), v0, 0x0
	call.virt.short pkg.Widget.compute:(pkg.Widget, i32), v3, v0
	call.virt.acc.short pkg.Widget.compute:(pkg.Widget, i32), v3, 0x1
	lda.const v4, array_1
	isinstance {Ustd.core.Null,std.core.String}[]
	jeqz done_lbl
	fldai.64 0x4004000000000000
	f64toi32
	return
done_lbl:
	lda a0
	return
try_end:
catch_err:
	ldai -1
	return
catch_all:
	ldai -2
	return
:

.catch std.core.Exception, try_begin, try_end, catch_err, catch_all
.catchall try_begin, try_end, catch_all
}
"#;

    // 1. `parse_file` auto-detects `.language eTS` -> `0.1.0.7` (`FileType::Static`)!
    let parsed = parse_file(pa_src).expect("parse_file static .pa");
    assert_eq!(parsed.file_type, FileType::Static);
    assert_eq!(parsed.version, Version::new(0, 1, 0, 7));
    assert_eq!(parsed.dialect(), Some(Dialect::Static));

    // Verify untyped empty `'H'` (`0x48`) annotation array was created for `value={}`!
    let widget_sid = parsed.strings.get("Lpkg/Widget;").expect("Lpkg/Widget;");
    let widget_cls = &parsed.classes[&widget_sid];
    let rt_ann = &widget_cls.annotations.runtime[0];
    let empty_elem = rt_ann
        .elements
        .iter()
        .find(|e| parsed.strings.resolve(e.name) == Some("empty"))
        .expect("empty elem");
    assert_eq!(
        empty_elem.value,
        AnnotationValue::Array {
            tag: b'H', // 0x48 untyped Array
            values: Vec::new(),
        }
    );

    // Verify `id_shift` `Reg(0)` padding on `call.short <static> pkg.ETSGLOBAL.helper0:()`
    // and `call <static> pkg.ETSGLOBAL.helper3:(i32, i32, i32), v0, v1, v2`, and
    // grouped `.catch` + `.catchall` into a single `TryBlock`!
    let ets_sid = parsed
        .strings
        .get("Lpkg/ETSGLOBAL;")
        .expect("Lpkg/ETSGLOBAL;");
    let entry_m = parsed.classes[&ets_sid]
        .methods
        .iter()
        .find(|m| parsed.strings.resolve(m.name) == Some("entry"))
        .expect("entry method");
    let entry_body = entry_m.body.as_ref().expect("entry body");
    assert_eq!(entry_body.num_vregs, 5); // v0..v4
    assert_eq!(entry_body.num_args, 2); // a0, a1
    assert_eq!(entry_body.try_blocks.len(), 1);
    assert_eq!(entry_body.try_blocks[0].catches.len(), 2);
    assert!(entry_body.try_blocks[0].catches[0].type_class.is_some());
    assert!(entry_body.try_blocks[0].catches[1].type_class.is_none());

    let insns = entry_body.static_bytecodes();
    assert!(
        insns
            .iter()
            .any(|bc| matches!(bc, StaticBytecode::CallShort(_, Reg(0), Reg(0))))
    );
    assert!(
        insns
            .iter()
            .any(|bc| matches!(bc, StaticBytecode::Call(_, Reg(0), Reg(1), Reg(2), Reg(0))))
    );
    assert!(
        insns
            .iter()
            .any(|bc| matches!(bc, StaticBytecode::CallAccShort(_, Reg(0), Imm(0))))
    );
    assert!(
        insns
            .iter()
            .any(|bc| matches!(bc, StaticBytecode::CallVirtAccShort(_, Reg(3), Imm(1))))
    );

    // 2. Encode -> Decode -> Emit -> Parse -> Encode -> Decode -> Emit byte-exact `.pa`!
    for ver in [Version::new(0, 0, 0, 6), Version::new(0, 1, 0, 7)] {
        let mut f_ver = parse_file_with_version(pa_src, ver).expect("parse with explicit version");
        assert_eq!(f_ver.version, ver);
        let abc1 = encode_with_options(&f_ver, EncodeOptions { verify: true })
            .expect("encode parsed static .pa");
        // Auto-exported `Lpkg/ETSGLOBAL;`!
        assert_eq!(
            inspect_exported_classes(&abc1).expect("exported classes"),
            vec!["Lpkg/ETSGLOBAL;".to_owned()]
        );

        let dec1 = decode(&abc1).expect("decode1");
        let emitted1 = emit_file(&dec1, "roundtrip.abc");

        f_ver = parse_file_with_version(&emitted1, ver).expect("reparse emitted static .pa");
        let abc2 = encode_with_options(&f_ver, EncodeOptions { verify: true }).expect("encode2");
        let dec2 = decode(&abc2).expect("decode2");
        let emitted2 = emit_file(&dec2, "roundtrip.abc");

        assert_eq!(
            String::from_utf8_lossy(&emitted1),
            String::from_utf8_lossy(&emitted2),
            "emit -> parse -> encode -> decode -> emit must be byte-exact for {ver:?}"
        );
    }

    // 3. Also verify `.language PandaAssembly` and `.language ECMAScript` on static version!
    for lang in ["PandaAssembly", "ECMAScript"] {
        let src = format!(
            ".language {lang}\n.record Demo <access.record=public> {{}}\n.function void Demo.main() <static, access.function=public> {{\n\treturn.void\n}}\n"
        );
        let f = parse_file_with_version(src.as_bytes(), Version::new(0, 1, 0, 7))
            .expect("parse static PandaAssembly/ECMAScript");
        let abc = encode_with_options(&f, EncodeOptions { verify: true }).expect("encode");
        let dec = decode(&abc).expect("decode");
        let pa = emit_file(&dec, "lang.abc");
        let f2 = parse_file_with_version(&pa, Version::new(0, 1, 0, 7)).expect("reparse");
        let abc2 = encode_with_options(&f2, EncodeOptions { verify: true }).expect("encode2");
        let dec2 = decode(&abc2).expect("decode2");
        assert_eq!(emit_file(&dec2, "lang.abc"), pa);
    }
}

// ---------------------------------------------------------------------------
// 6. Negative Version, Language, and Malformed Static `.pa` Error Handling
// ---------------------------------------------------------------------------

#[test]
fn static_pandasm_negative_version_language_and_syntax_errors() {
    let min_ets = b".language eTS\n.record ETSGLOBAL <access.record=public> {}\n";

    // Reject `0.0.0.5` and out-of-range static versions.
    assert!(parse_file_with_version(min_ets, Version::new(0, 0, 0, 5)).is_err());
    assert!(parse_file_with_version(min_ets, Version::new(0, 0, 0, 8)).is_err());

    // Reject `.language eTS` when an explicit dynamic version (`24.0.0.0`, `12.0.6.0`) is requested.
    let err_dyn =
        parse_file_with_version(min_ets, Version::new(24, 0, 0, 0)).expect_err("eTS on 24.0.0.0");
    assert_eq!(err_dyn.line, 1);
    assert!(err_dyn.message.contains("eTS"));

    // Reject dynamic-only `.language JavaScript` / `TypeScript` / `ArkTS` on static versions.
    for dyn_lang in ["JavaScript", "TypeScript", "ArkTS"] {
        let src = format!(".language {dyn_lang}\n");
        let err = parse_file_with_version(src.as_bytes(), Version::new(0, 1, 0, 7))
            .expect_err("dynamic lang on static version");
        assert_eq!(err.line, 1);
    }

    // Malformed static `.pa` snippets must return structured 1-based `ParseError`s and never panic!
    let bad_cases: &[&[u8]] = &[
        b".language eTS\n.record {U} {}\n",
        b".language eTS\n.record {Ustd.core.String {}\n",
        b".language eTS\n.record i32 {}\n",
        b".language eTS\n.record Foo {\n\ti32 x = \"unterminated\n}\n",
        b".language eTS\n.record Foo <ets.annotation.type=class, ets.annotation.class=Ann, ets.annotation.id=id_0, ets.annotation.element.name=self, ets.annotation.element.type=annotation, ets.annotation.element.value=id_0> {}\n",
        b".language eTS\n.record Foo {}\n.function void Foo.f() <static> {\n\tjmp missing_lbl\n}\n",
        b".language eTS\n.record Foo {}\n.function void Foo.f(i32 a0) <static> {\n\tlda a5\n\treturn.void\n}\n",
        b".language eTS\n.record Foo {}\n.function void Foo.f() <static> {\n\tnot.a.real.opcode v0\n}\n",
        b".language eTS\n.array array_0 i32 2 { 1 }\n",
        b".language eTS\n\xff\xfe\x00\x01{{{<<<\"\"\"",
    ];

    for (idx, &bad) in bad_cases.iter().enumerate() {
        let err = parse_file(bad).unwrap_err();
        assert!(err.line >= 1, "case #{idx} returned 0 line number: {err:?}");
    }
}

// ---------------------------------------------------------------------------
// 7. `256 KiB`-Stack Zero-Recursion Stress Tests (`encode` & `pandasm::parse_file`)
// ---------------------------------------------------------------------------

#[test]
fn zero_recursion_256_kib_stack_encode_and_pandasm_parse() {
    let handle = std::thread::Builder::new()
        .name("static-phase-b-256k".into())
        .stack_size(256 * 1024)
        .spawn(|| {
            // (A) Deeply nested static `AnnotationValue::Annotation` chain (depth 1,200)
            //     and deeply nested `LiteralValue::LiteralArray` chain (depth 1,200)
            //     encoded via `encode_with_options(verify: true)` & decoded!
            let mut b = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
            let c_main = b.add_class("Ldeep/ETSGLOBAL;", AccessFlags::PUBLIC);
            let p_void = b.add_proto(StaticType::Void, &[]);
            let m = b.add_method(
                c_main,
                "main",
                p_void,
                AccessFlags::PUBLIC | AccessFlags::STATIC,
            );
            b.method_set_body(m, 0, 0, &[StaticBytecode::ReturnVoid])
                .unwrap();
            let seed_bytes = b.finalize().unwrap();
            let mut file = decode(&seed_bytes).unwrap();

            let ann_cls_sid = file.strings.get_or_intern("Ldeep/NodeAnn;");
            let mut ann_ext = file.classes[&file.strings.get("Ldeep/ETSGLOBAL;").unwrap()].clone();
            ann_ext.descriptor = ann_cls_sid;
            ann_ext.name = ann_cls_sid;
            ann_ext.is_external = true;
            ann_ext.methods.clear();
            ann_ext.fields.clear();
            file.classes.insert(ann_cls_sid, ann_ext);

            let child_key = file.strings.get_or_intern("child");
            let depth = 1_200usize;
            let mut cur_ann = Annotation {
                class_descriptor: ann_cls_sid,
                elements: Vec::new(),
            };
            for _ in 0..depth {
                cur_ann = Annotation {
                    class_descriptor: ann_cls_sid,
                    elements: vec![AnnotationElem {
                        name: child_key,
                        value: AnnotationValue::Annotation(Box::new(cur_ann)),
                    }],
                };
            }
            let main_sid = file.strings.get("Ldeep/ETSGLOBAL;").unwrap();
            file.classes
                .get_mut(&main_sid)
                .unwrap()
                .annotations
                .compile_time
                .push(cur_ann);

            // Deeply nested literal array chain: `array[i] -> array[i + 1]`.
            file.literal_arrays.clear();
            for i in 0..depth {
                file.literal_arrays
                    .push(erek_abc::LiteralArray::new(vec![LiteralValue::LiteralArray(
                        LiteralArrayIdx((i + 1) as u32),
                    )]));
            }
            file.literal_arrays
                .push(erek_abc::LiteralArray::new(vec![LiteralValue::Integer(42)]));

            let encoded_deep =
                encode_with_options(&file, EncodeOptions { verify: true }).expect("deep encode");
            let decoded_deep = decode(&encoded_deep).expect("deep decode");
            assert_eq!(decoded_deep.literal_arrays.len(), depth + 1);
            // Explicitly drop deeply nested `File` models on the 256 KiB stack
            // to verify non-recursive `Drop`!
            drop(file);
            drop(decoded_deep);

            // (B) Deeply nested `{Ua.B,{Ua.B,...}[]}[]` union descriptor (depth 800)
            //     and deeply nested `ets.annotation.id` chain (depth 400) through
            //     `pandasm::parse_file -> encode_with_options(verify: true) -> decode -> emit_file`!
            let union_depth = 800usize;
            let mut deep_union = String::with_capacity(union_depth * 12 + 32);
            for _ in 0..union_depth {
                deep_union.push_str("{Ua.B,");
            }
            deep_union.push_str("c.D");
            for _ in 0..union_depth {
                deep_union.push_str("}[]");
            }

            let ann_depth = 400usize;
            let mut pa_doc = String::with_capacity(64 * 1024);
            pa_doc.push_str(".language eTS\n");
            pa_doc.push_str(".record a.B <external>\n");
            pa_doc.push_str(".record c.D <external>\n");
            pa_doc.push_str(".record a.Ann <external, ets.annotation>\n");
            pa_doc.push_str(".record app.ETSGLOBAL <access.record=public");
            for i in 0..ann_depth {
                pa_doc.push_str(
                    ", ets.annotation.type=class, ets.annotation.class=a.Ann",
                );
                pa_doc.push_str(&format!(", ets.annotation.id=id_{i}"));
                if i > 0 {
                    pa_doc.push_str(&format!(
                        ", ets.annotation.element.name=next, ets.annotation.element.type=annotation, ets.annotation.element.value=id_{}",
                        i - 1
                    ));
                }
            }
            pa_doc.push_str("> {}\n");
            pa_doc.push_str(&format!(
                ".function {deep_union} app.ETSGLOBAL.id({deep_union} a0) <static, access.function=public> {{\n\tlda.obj a0\n\tisinstance {deep_union}\n\tlda.obj a0\n\treturn.obj\n}}\n"
            ));

            let parsed_pa = parse_file(pa_doc.as_bytes()).expect("parse deep static .pa on 256K");
            let abc_pa = encode_with_options(&parsed_pa, EncodeOptions { verify: true })
                .expect("encode deep static .pa on 256K");
            let dec_pa = decode(&abc_pa).expect("decode deep static .pa on 256K");
            let out_pa = emit_file(&dec_pa, "deep.abc");
            assert!(out_pa.len() > union_depth * 6);
            drop(parsed_pa);
            drop(dec_pa);
        })
        .expect("spawn 256k stack thread");

    handle
        .join()
        .expect("256 KiB zero-recursion static encode/parse thread panicked");
}

// ---------------------------------------------------------------------------
// 8. Live `exports/static-corpus/` Edge-Case Regression Suite (`#137`)
// ---------------------------------------------------------------------------

#[test]
fn omitted_method_source_lang_inherits_class_lang_and_omits_redundant_wire_tag() {
    let mut b = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let c_ets = b.add_class("Lpkg/ETSGLOBAL;", AccessFlags::PUBLIC);
    b.class_set_source_lang(c_ets, Some(SourceLang::ArkTs));
    b.add_exported_class(c_ets);

    let c_pa = b.add_class("Lpkg/AsmHelper;", AccessFlags::PUBLIC);
    b.class_set_source_lang(c_pa, Some(SourceLang::PandaAssembly));

    let p_void = b.add_proto(StaticType::Void, &[]);

    // `ets2panda` wire pattern: `ClassTag::SOURCE_LANG = 5` (`ArkTs`), while
    // `MethodItem` omits `MethodTag::SOURCE_LANG` (`None`).
    let m_ets_inherited = b.add_method(
        c_ets,
        "main",
        p_void,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_source_lang(m_ets_inherited, None);
    b.method_set_body(m_ets_inherited, 0, 0, &[StaticBytecode::ReturnVoid])
        .unwrap();

    // Explicit cross-language override on an `ArkTs` class (`EcmaScript` = wire `0`).
    let m_ets_override = b.add_method(
        c_ets,
        "interop",
        p_void,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_source_lang(m_ets_override, Some(SourceLang::EcmaScript));
    b.method_set_body(m_ets_override, 0, 0, &[StaticBytecode::ReturnVoid])
        .unwrap();

    // Omitted `MethodTag::SOURCE_LANG` inside a `PandaAssembly` class still decodes as `PandaAssembly`.
    let m_pa_inherited = b.add_method(
        c_pa,
        "asmFn",
        p_void,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_source_lang(m_pa_inherited, None);
    b.method_set_body(m_pa_inherited, 0, 0, &[StaticBytecode::ReturnVoid])
        .unwrap();

    let bytes1 = b.finalize().expect("finalize");
    let mut file1 = decode(&bytes1).expect("decode1");

    let ets_sid = file1.strings.get("Lpkg/ETSGLOBAL;").unwrap();
    let pa_sid = file1.strings.get("Lpkg/AsmHelper;").unwrap();
    let m_main = file1.classes[&ets_sid]
        .methods
        .iter()
        .find(|m| file1.strings.resolve(m.name) == Some("main"))
        .unwrap();
    let m_interop = file1.classes[&ets_sid]
        .methods
        .iter()
        .find(|m| file1.strings.resolve(m.name) == Some("interop"))
        .unwrap();
    let m_asm = &file1.classes[&pa_sid].methods[0];

    assert_eq!(m_main.source_lang, SourceLang::ArkTs);
    assert_eq!(m_interop.source_lang, SourceLang::EcmaScript);
    assert_eq!(m_asm.source_lang, SourceLang::PandaAssembly);

    // Also simulate an IR-lowered method inside an `ArkTs` class whose `Method::source_lang`
    // was left at `SourceLang::PandaAssembly`: `encode` must omit `MethodTag::SOURCE_LANG`
    // so `MethodItem` inherits `ClassTag::SOURCE_LANG = ArkTs` on disk!
    for m in &mut file1.classes.get_mut(&ets_sid).unwrap().methods {
        if file1.strings.resolve(m.name) == Some("main") {
            m.source_lang = SourceLang::PandaAssembly;
        }
    }

    let bytes2 =
        encode_with_options(&file1, EncodeOptions { verify: true }).expect("reencode static");
    let file2 = decode(&bytes2).expect("decode2");
    let ets_sid2 = file2.strings.get("Lpkg/ETSGLOBAL;").unwrap();
    let m_main2 = file2.classes[&ets_sid2]
        .methods
        .iter()
        .find(|m| file2.strings.resolve(m.name) == Some("main"))
        .unwrap();
    let m_interop2 = file2.classes[&ets_sid2]
        .methods
        .iter()
        .find(|m| file2.strings.resolve(m.name) == Some("interop"))
        .unwrap();
    assert_eq!(
        m_main2.source_lang,
        SourceLang::ArkTs,
        "MethodTag::SOURCE_LANG must be omitted on disk so main inherits ArkTs from ClassItem"
    );
    assert_eq!(
        m_interop2.source_lang,
        SourceLang::EcmaScript,
        "explicit non-PandaAssembly MethodTag::SOURCE_LANG override must be preserved"
    );

    // Inspect raw `MethodItem` tagged list for `main` at `m_main2.offset` to confirm
    // wire tag `2` (`MethodTag::SOURCE_LANG`) is physically absent!
    let mut off = m_main2.offset as usize + 2 + 2 + 4; // class_idx(u16) + proto_idx(u16) + name_off(u32)
    while bytes2[off] & 0x80 != 0 {
        off += 1; // skip access_flags uleb128
    }
    off += 1;
    loop {
        let tag = bytes2[off];
        off += 1;
        match tag {
            0 => break,
            1 | 3..=9 => off += 4,
            2 => panic!("redundant MethodTag::SOURCE_LANG (tag 2) must not be emitted on main"),
            other => panic!("unexpected MethodTag {other}"),
        }
    }
}

#[test]
fn lnp_sentinel_u32_max_line_numbers_roundtrip_via_wrapping_i32_delta() {
    let mut b = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let cls = b.add_class("Lpkg/LambdaSentinel;", AccessFlags::PUBLIC);
    let p_void = b.add_proto(StaticType::Void, &[]);

    let m1 = b.add_method(
        cls,
        "curry",
        p_void,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m1,
        1,
        0,
        &[
            StaticBytecode::Movi(Reg(0), Imm(1)),
            StaticBytecode::Movi(Reg(0), Imm(2)),
            StaticBytecode::Movi(Reg(0), Imm(3)),
            StaticBytecode::Movi(Reg(0), Imm(4)),
            StaticBytecode::ReturnVoid,
        ],
    )
    .unwrap();
    b.method_set_debug_info(
        m1,
        StaticMethodDebugDef {
            line_start: 11,
            source_file: None,
            source_code: None,
            param_names: Vec::new(),
            lines: vec![
                (1, u32::MAX),     // 11 -> 4294967295 (-12i32 wrapping delta)
                (2, 11),           // 4294967295 -> 11 (+12i32 wrapping delta)
                (3, u32::MAX - 4), // 11 -> 4294967291 (-16i32 wrapping delta)
                (4, 25),           // 4294967291 -> 25 (+30i32 wrapping delta)
            ],
            columns: vec![(0, 4), (1, 0)],
            locals: Vec::new(),
        },
    );

    // Also test `line_start == u32::MAX` advancing back to normal positive lines.
    let m2 = b.add_method(
        cls,
        "startSentinel",
        p_void,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m2,
        1,
        0,
        &[
            StaticBytecode::Movi(Reg(0), Imm(9)),
            StaticBytecode::ReturnVoid,
        ],
    )
    .unwrap();
    b.method_set_debug_info(
        m2,
        StaticMethodDebugDef {
            line_start: u32::MAX,
            source_file: None,
            source_code: None,
            param_names: Vec::new(),
            lines: vec![(1, 42)],
            columns: Vec::new(),
            locals: Vec::new(),
        },
    );

    let bytes1 = b.finalize().expect("finalize u32::MAX LNP");
    inspect_summary(&bytes1, true).expect("verify summary u32::MAX LNP");
    let file1 = decode(&bytes1).expect("decode1");
    let bytes2 =
        encode_with_options(&file1, EncodeOptions { verify: true }).expect("reencode u32::MAX LNP");
    let file2 = decode(&bytes2).expect("decode2");

    let cls_sid = file2.strings.get("Lpkg/LambdaSentinel;").unwrap();
    let curry_m = file2.classes[&cls_sid]
        .methods
        .iter()
        .find(|m| file2.strings.resolve(m.name) == Some("curry"))
        .unwrap();
    let line_nums: Vec<(u32, u32)> = curry_m
        .debug
        .as_ref()
        .unwrap()
        .line_table
        .iter()
        .map(|e| (e.index, e.line))
        .collect();
    assert_eq!(
        line_nums,
        vec![(0, 11), (1, u32::MAX), (2, 11), (3, u32::MAX - 4), (4, 25),]
    );

    let start_m = file2.classes[&cls_sid]
        .methods
        .iter()
        .find(|m| file2.strings.resolve(m.name) == Some("startSentinel"))
        .unwrap();
    let start_lines: Vec<(u32, u32)> = start_m
        .debug
        .as_ref()
        .unwrap()
        .line_table
        .iter()
        .map(|e| (e.index, e.line))
        .collect();
    assert_eq!(start_lines, vec![(0, u32::MAX), (1, 42)]);
}

#[test]
fn hash_prefixed_enum_and_stdlib_identifiers_parse_and_roundtrip() {
    let pa_src = br#"# leading full-line comment
.language eTS # trailing language comment

.record std.core.Object <external>
.record std.core.String <external>
.record std.core.Null <external>
.record #stdlib.%%union_prop-0_1 <external>

.record pkg.Color <ets.enum, final, access.record=public> { # record header comment
	i32 #ordinal <access.field=private> # field trailing comment
	pkg.Color[] #ItemsArray <static, access.field=private>
	#stdlib.%%union_prop-0_1 #rawUnionProp <access.field=public>
}

.function std.core.String pkg.Color.describe(pkg.Color a0, i32 a1, {U#stdlib.%%union_prop-0_1,std.core.Null} a2) <access.function=public> {
	stobj.v a1, a0, pkg.Color.#ordinal # store #ordinal
	ldstatic.obj pkg.Color.#ItemsArray ## double-hash comment with "quotes"
	sta.obj v0
	lda.str "keep # inside string" # strip "quoted" trailing comment
	return.obj
}
"#;

    let parsed = parse_file(pa_src).expect("parse #-prefixed identifiers");
    let color_sid = parsed.strings.get("Lpkg/Color;").expect("Lpkg/Color;");
    let stdlib_sid = parsed
        .strings
        .get("L#stdlib/%%union_prop-0_1;")
        .expect("L#stdlib/%%union_prop-0_1;");
    assert!(parsed.classes.contains_key(&stdlib_sid));

    let field_names: Vec<&str> = parsed.classes[&color_sid]
        .fields
        .iter()
        .map(|f| parsed.strings.resolve(f.name).unwrap())
        .collect();
    assert_eq!(
        field_names,
        vec!["#ordinal", "#ItemsArray", "#rawUnionProp"]
    );

    let abc1 =
        encode_with_options(&parsed, EncodeOptions { verify: true }).expect("encode #-prefixed");
    let dec1 = decode(&abc1).expect("decode1");
    let emitted1 = emit_file(&dec1, "hash_ids.abc");
    let emitted_str = String::from_utf8_lossy(&emitted1);
    assert!(emitted_str.contains("i32 #ordinal"));
    assert!(emitted_str.contains("pkg.Color[] #ItemsArray"));
    assert!(emitted_str.contains("pkg.Color.#ordinal"));
    assert!(emitted_str.contains("pkg.Color.#ItemsArray"));
    assert!(emitted_str.contains("#stdlib.%%union_prop-0_1"));

    let reparsed = parse_file(&emitted1).expect("reparse emitted #-prefixed .pa");
    let abc2 = encode_with_options(&reparsed, EncodeOptions { verify: true })
        .expect("reencode #-prefixed");
    let dec2 = decode(&abc2).expect("decode2");
    assert_eq!(emit_file(&dec2, "hash_ids.abc"), emitted1);
}

#[test]
fn boxed_wrapper_array_field_initializers_parse_dedup_and_roundtrip() {
    let pa_src = br#".language eTS

.array array_0 {
	u1 0
	u1 1
	u1 1
}

.array array_1 {
	i32 8
	i32 -10
}

.record std.core.Boolean <external>
.record std.core.Byte <external>
.record std.core.Short <external>
.record std.core.Char <external>
.record std.core.Int <external>
.record std.core.Long <external>
.record std.core.Float <external>
.record std.core.Double <external>
.record std.core.String <external>

.record pkg.AnnoDefaults <ets.annotation, ets.abstract, ets.interface, access.record=public> {
	std.core.Boolean[] a = [0, 1, 1] <access.field=public>
	std.core.Byte[] b = [-1, 127] <access.field=public>
	std.core.Short[] c = [-300, 300] <access.field=public>
	std.core.Char[] d = [65, 90] <access.field=public>
	std.core.Int[] e = [8, -10] <access.field=public>
	std.core.Long[] f = [-9000000000, 42] <access.field=public>
	std.core.Float[] g = [1.5, -2.25] <access.field=public>
	std.core.Double[] h = [3.125, -0.5] <access.field=public>
	std.core.String[] s = ["alpha", "beta"] <access.field=public>
	std.core.Int[][] grid = [[8, -10], [1, 2]] <access.field=public>
}
"#;

    let parsed = parse_file(pa_src).expect("parse boxed wrapper array defaults");
    let anno_sid = parsed
        .strings
        .get("Lpkg/AnnoDefaults;")
        .expect("Lpkg/AnnoDefaults;");
    let fields = &parsed.classes[&anno_sid].fields;

    // `a = [0, 1, 1]` and `e = [8, -10]` MUST reuse `array_0` and `array_1`!
    assert_eq!(
        fields[0].initial_value,
        Some(FieldValue::literal_array_ref(LiteralArrayIdx(0)))
    );
    assert_eq!(
        fields[4].initial_value,
        Some(FieldValue::literal_array_ref(LiteralArrayIdx(1)))
    );

    let abc1 = encode_with_options(&parsed, EncodeOptions { verify: true })
        .expect("encode boxed defaults");
    let dec1 = decode(&abc1).expect("decode1");
    let emitted1 = emit_file(&dec1, "boxed_defaults.abc");
    let emitted_text = String::from_utf8_lossy(&emitted1);
    assert!(emitted_text.contains("std.core.Boolean[] a = [0, 1, 1]"));
    assert!(emitted_text.contains("std.core.Int[] e = [8, -10]"));
    assert!(emitted_text.contains("std.core.Long[] f = [-9000000000, 42]"));
    assert!(emitted_text.contains("std.core.Double[] h = [3.125, -0.5]"));
    assert!(emitted_text.contains("std.core.Int[][] grid = [[8, -10], [1, 2]]"));

    let reparsed = parse_file(&emitted1).expect("reparse emitted boxed defaults");
    let abc2 = encode_with_options(&reparsed, EncodeOptions { verify: true }).expect("encode2");
    let dec2 = decode(&abc2).expect("decode2");
    assert_eq!(
        String::from_utf8_lossy(&emit_file(&dec2, "boxed_defaults.abc")),
        emitted_text
    );
    assert_eq!(
        dec1.literal_arrays.len(),
        dec2.literal_arrays.len(),
        "re-parsing inline boxed array defaults must not grow duplicate .array entries"
    );
}

#[test]
fn ets_native_async_wrapper_recovers_arkruntime_async_annotation() {
    let pa_src = br#".language eTS

.record std.core.Object <external>
.record std.core.Promise <external>
.record arkruntime.annotation.Async <external>

.record pkg.Worker <access.record=public> {
}

.record pkg.ETSGLOBAL <access.record=public> {
}

.function std.core.Object pkg.ETSGLOBAL.%%async-fetch(i32 a0) <static, access.function=public> {
	mov.null v0
	lda.obj v0
	return.obj
}

.function std.core.Promise pkg.ETSGLOBAL.fetch(i32 a0) <native, static, access.function=public>

.function i32 pkg.ETSGLOBAL.trueNative(i32 a0) <native, static, access.function=public>

.function std.core.Object pkg.Worker.%%async-step(pkg.Worker a0, i32 a1) <access.function=public> {
	mov.null v0
	lda.obj v0
	return.obj
}

.function std.core.Promise pkg.Worker.step(pkg.Worker a0, i32 a1) <native, access.function=public>
"#;

    let parsed = parse_file(pa_src).expect("parse async .pa");
    let abc = encode_with_options(&parsed, EncodeOptions { verify: true }).expect("encode async");
    let dec = decode(&abc).expect("decode async");

    let async_ann_sid = dec
        .strings
        .get("Larkruntime/annotation/Async;")
        .expect("Larkruntime/annotation/Async;");
    let value_sid = dec.strings.get("value").expect("value");

    // 1. Static `pkg.ETSGLOBAL.fetch` must carry `@arkruntime.annotation.Async(value = %%async-fetch)`!
    let ets_sid = dec.strings.get("Lpkg/ETSGLOBAL;").unwrap();
    let ets_cls = &dec.classes[&ets_sid];
    let m_fetch = ets_cls
        .methods
        .iter()
        .find(|m| dec.strings.resolve(m.name) == Some("fetch"))
        .expect("fetch");
    assert_eq!(m_fetch.annotations.compile_time.len(), 1);
    let fetch_ann = &m_fetch.annotations.compile_time[0];
    assert_eq!(fetch_ann.class_descriptor, async_ann_sid);
    assert_eq!(fetch_ann.elements.len(), 1);
    assert_eq!(fetch_ann.elements[0].name, value_sid);
    match &fetch_ann.elements[0].value {
        AnnotationValue::Method {
            name,
            method: Some(target_midx),
            ..
        } => {
            assert_eq!(dec.strings.resolve(*name), Some("%%async-fetch"));
            let erek_abc::MethodEntry {
                class_descriptor: owner_sid,
                method: resolved_m,
                ..
            } = dec.method_by_idx(*target_midx).expect("resolve MethodIdx");
            assert_eq!(owner_sid, ets_sid);
            assert_eq!(dec.strings.resolve(resolved_m.name), Some("%%async-fetch"));
        }
        other => panic!("expected AnnotationValue::Method, got {other:?}"),
    }

    // 2. Unpaired `<native>` method `trueNative` must NOT get a synthetic `@Async` annotation!
    let m_true_native = ets_cls
        .methods
        .iter()
        .find(|m| dec.strings.resolve(m.name) == Some("trueNative"))
        .expect("trueNative");
    assert!(m_true_native.annotations.compile_time.is_empty());

    // 3. Instance `pkg.Worker.step` must carry `@arkruntime.annotation.Async(value = %%async-step)`!
    let worker_sid = dec.strings.get("Lpkg/Worker;").unwrap();
    let worker_cls = &dec.classes[&worker_sid];
    let m_step = worker_cls
        .methods
        .iter()
        .find(|m| dec.strings.resolve(m.name) == Some("step"))
        .expect("step");
    assert_eq!(m_step.annotations.compile_time.len(), 1);
    match &m_step.annotations.compile_time[0].elements[0].value {
        AnnotationValue::Method {
            name,
            method: Some(target_midx),
            ..
        } => {
            assert_eq!(dec.strings.resolve(*name), Some("%%async-step"));
            let erek_abc::MethodEntry {
                class_descriptor: owner_sid,
                method: resolved_m,
                ..
            } = dec.method_by_idx(*target_midx).expect("resolve MethodIdx");
            assert_eq!(owner_sid, worker_sid);
            assert_eq!(dec.strings.resolve(resolved_m.name), Some("%%async-step"));
        }
        other => panic!("expected AnnotationValue::Method, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// 9. Blind-Review Hardening Regression Suite (`#137`)
// ---------------------------------------------------------------------------

#[test]
fn untrusted_pa_lit_offset_overflow_and_undeclared_names_fail_without_alloc_or_panic() {
    for bad_ref in [
        "lit_18446744073709551615",
        "lit_4000000000",
        "lit_99",
        "array_999",
    ] {
        let src = format!(
            ".language eTS\n.record pkg.Ann <external, ets.annotation>\n.record pkg.Foo <access.record=public, ets.annotation.type=class, ets.annotation.class=pkg.Ann, ets.annotation.element.name=arr, ets.annotation.element.type=lit_offset, ets.annotation.element.value={bad_ref}> {{}}\n"
        );
        let err = parse_file(src.as_bytes()).expect_err("undeclared lit_offset must error");
        assert_eq!(err.line, 3);
    }

    // Explicitly declared `.array` targets (`array_0` and `lit_custom`) resolve cleanly.
    let valid_src = br#".language eTS
.array array_0 i32 2 { 7 9 }
.array lit_custom i32 1 { 42 }
.record pkg.Ann <external, ets.annotation>
.record pkg.Foo <access.record=public, ets.annotation.type=class, ets.annotation.class=pkg.Ann, ets.annotation.element.name=a, ets.annotation.element.type=lit_offset, ets.annotation.element.value=array_0, ets.annotation.element.name=b, ets.annotation.element.type=lit_offset, ets.annotation.element.value=lit_custom> {}
"#;
    let parsed = parse_file(valid_src).expect("declared lit_offset arrays parse");
    let foo_sid = parsed.strings.get("Lpkg/Foo;").unwrap();
    let elems = &parsed.classes[&foo_sid].annotations.compile_time[0].elements;
    assert_eq!(
        elems[0].value,
        AnnotationValue::LiteralArray(vec![LiteralValue::ArrayI32(vec![7, 9])])
    );
    assert_eq!(
        elems[1].value,
        AnnotationValue::LiteralArray(vec![LiteralValue::ArrayI32(vec![42])])
    );
}

#[test]
fn unresolved_static_external_method_returns_code_relocation_error() {
    let mut b = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let cls = b.add_class("Lpkg/Caller;", AccessFlags::PUBLIC);
    let p_void = b.add_proto(StaticType::Void, &[]);
    let m = b.add_method(
        cls,
        "callMissing",
        p_void,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m,
        0,
        0,
        &[
            StaticBytecode::CallShort(m.entity_id(), Reg(0), Reg(0)),
            StaticBytecode::ReturnVoid,
        ],
    )
    .unwrap();
    let seed = b.finalize().unwrap();
    let mut file = decode(&seed).unwrap();

    let ext_cls = file.strings.get_or_intern("Lext/Unresolved;");
    let ext_name = file.strings.get_or_intern("missingFn");
    let caller_sid = file.strings.get("Lpkg/Caller;").unwrap();

    for bogus_off in [0u32, 0xDEAD_BEEF] {
        let mut mutated = file.clone();
        let ents = mutated
            .classes
            .get_mut(&caller_sid)
            .unwrap()
            .methods
            .get_mut(0)
            .unwrap()
            .body
            .as_mut()
            .unwrap()
            .code
            .static_entities_mut()
            .unwrap();
        let (_, eref) = ents.iter().next().map(|(&k, &v)| (k, v)).unwrap();
        let _ = eref;
        let key = *ents.keys().next().unwrap();
        ents.insert(
            key,
            erek_abc::StaticEntityRef::ExternalMethod {
                class: ext_cls,
                name: ext_name,
                source_offset: bogus_off,
            },
        );
        assert!(
            matches!(encode(&mutated), Err(Error::CodeRelocation(_))),
            "unresolved StaticEntityRef::ExternalMethod(source_offset={bogus_off:#x}) must return Error::CodeRelocation"
        );
    }
}

#[test]
fn method_comp_by_name_tie_breaks_equal_utf16_len_by_compare_mutf8() {
    let mut b = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let cls = b.add_class("Lpkg/TieBreak;", AccessFlags::PUBLIC);
    let p_void = b.add_proto(StaticType::Void, &[]);

    // All four valid Unicode method names have `utf16_length == 2`, but differ
    // in leading UTF-16 code unit vs raw MUTF-8 byte:
    // - `\u{0000}a`: MUTF-8 `[0xC0, 0x80, 0x61]`,             UTF-16 `[0x0000, 0x0061]`
    // - `Aa`:        MUTF-8 `[0x41, 0x61]`,                   UTF-16 `[0x0041, 0x0061]`
    // - `\u{1F600}`: MUTF-8 `[0xED, 0xA0, 0xBD, 0xED, 0xB8, 0x80]`, UTF-16 `[0xD83D, 0xDE00]`
    // - `\u{E000}a`: MUTF-8 `[0xEE, 0x80, 0x80, 0x61]`,       UTF-16 `[0xE000, 0x0061]`
    // Note: in raw bytes `0xC0 > 0x41`, whereas in `CompareMUtf8ToMUtf8` `0x0000 < 0x0041 < 0xD83D < 0xE000`!
    let s_pua = b.intern_mutf8("\u{E000}a".as_bytes());
    let s_nul = b.intern_mutf8(&[0xC0, 0x80, b'a']);
    let s_astral = b.intern_mutf8(&[0xED, 0xA0, 0xBD, 0xED, 0xB8, 0x80]);
    let s_ascii = b.intern_mutf8(b"Aa");

    for sid in [s_pua, s_nul, s_astral, s_ascii] {
        let mid =
            b.add_method_with_name_id(cls, sid, p_void, AccessFlags::PUBLIC | AccessFlags::STATIC);
        b.method_set_body(mid, 0, 0, &[StaticBytecode::ReturnVoid])
            .unwrap();
    }

    let bytes = b.finalize().expect("finalize tie-break");
    let dec = decode(&bytes).expect("decode tie-break");
    let cls_sid = dec.strings.get("Lpkg/TieBreak;").unwrap();
    let wire_names: Vec<Vec<u8>> = dec.classes[&cls_sid]
        .methods
        .iter()
        .map(|m| dec.strings.to_mutf8_bytes(m.name).unwrap().into_owned())
        .collect();
    assert_eq!(
        wire_names,
        vec![
            vec![0xC0, 0x80, b'a'],
            b"Aa".to_vec(),
            vec![0xED, 0xA0, 0xBD, 0xED, 0xB8, 0x80],
            "\u{E000}a".as_bytes().to_vec(),
        ]
    );
}

#[test]
fn linear_time_20000_quotes_and_angle_bracket_stdlib_union_prop_records_roundtrip() {
    // 1. 20,000 quotes (`10,000` string elements) on a single `.array` line with
    //    a trailing `#` comment must parse in linear `O(n)` time!
    let count = 10_000usize;
    let mut big_pa = String::with_capacity(count * 10 + 256);
    big_pa.push_str(".language eTS\n.record std.core.String <external>\n");
    big_pa.push_str(&format!(".array array_0 std.core.String {count} {{"));
    for i in 0..count {
        big_pa.push_str(&format!(" \"s{i}\""));
    }
    big_pa.push_str(" } # trailing comment after 20,000 quotes\n");

    let t0 = std::time::Instant::now();
    let parsed_big = parse_file(big_pa.as_bytes()).expect("parse 20,000-quote line");
    let elapsed = t0.elapsed();
    assert!(
        elapsed.as_secs() < 2,
        "20,000-quote line took too long ({elapsed:?}), expected O(n)"
    );
    assert_eq!(parsed_big.literal_arrays.len(), 1);
    match &parsed_big.literal_arrays[0].values[0] {
        LiteralValue::ArrayString(v) => assert_eq!(v.len(), count),
        other => panic!("expected ArrayString, got {other:?}"),
    }

    // 2. `#stdlib.%%union_prop-Array<Double|String>|Array<String>|Array<Double>`
    //    record headers, `ets.implements=...` attributes, fields, methods, and
    //    bytecode type/method operands round-trip cleanly!
    let union_prop_pa = br#".language eTS

.record std.core.Object <external>
.record std.core.Null <external>

.record #stdlib.%%union_prop-Array<Double|String>|Array<String>|Array<Double> <ets.abstract, ets.interface, ets.extends=std.core.Object, access.record=public> {
}

.record pkg.Holder <ets.extends=std.core.Object, ets.implements=#stdlib.%%union_prop-Array<Double|String>|Array<String>|Array<Double>, access.record=public> {
	#stdlib.%%union_prop-Array<Double|String>|Array<String>|Array<Double> item <access.field=public>
}

.function i32 #stdlib.%%union_prop-Array<Double|String>|Array<String>|Array<Double>.len(#stdlib.%%union_prop-Array<Double|String>|Array<String>|Array<Double> a0) <ets.abstract, noimpl, access.function=public>

.function i32 pkg.Holder.check(pkg.Holder a0, {U#stdlib.%%union_prop-Array<Double|String>|Array<String>|Array<Double>,std.core.Null} a1) <access.function=public> {
	lda.obj a1
	isinstance #stdlib.%%union_prop-Array<Double|String>|Array<String>|Array<Double>
	return
}
"#;

    let parsed = parse_file(union_prop_pa).expect("parse angle-bracket stdlib union_prop");
    let expected_desc = "L#stdlib/%%union_prop-Array<Double|String>|Array<String>|Array<Double>;";
    let up_sid = parsed
        .strings
        .get(expected_desc)
        .expect("mangled angle-bracket union_prop descriptor");
    let up_cls = &parsed.classes[&up_sid];
    assert!(up_cls.access_flags.contains(AccessFlags::ABSTRACT));
    assert!(up_cls.access_flags.contains(AccessFlags::INTERFACE));
    assert!(up_cls.access_flags.contains(AccessFlags::PUBLIC));

    let holder_sid = parsed.strings.get("Lpkg/Holder;").unwrap();
    assert_eq!(parsed.classes[&holder_sid].interfaces, vec![up_sid]);

    let abc1 = encode_with_options(&parsed, EncodeOptions { verify: true })
        .expect("encode angle-bracket union_prop");
    let dec1 = decode(&abc1).expect("decode1");
    let emitted1 = emit_file(&dec1, "union_prop.abc");
    let reparsed = parse_file(&emitted1).expect("reparse emitted angle-bracket union_prop");
    let abc2 = encode_with_options(&reparsed, EncodeOptions { verify: true }).expect("encode2");
    let dec2 = decode(&abc2).expect("decode2");
    assert_eq!(emit_file(&dec2, "union_prop.abc"), emitted1);
}

// ---------------------------------------------------------------------------
// 9. Static `ark_disasm` Parity & Assembler Edge Cases:
//    - Multi-element annotation header repetition & nested child emission
//    - `<static> ` prefix on static `method` annotation values
//    - Omission of unreferenced `<external>` methods
//    - `lit_offset 0x<hex>, ` & per-record sticky-hex `i32` field initializers
//    - Enum/record `.array` element types & same-name static/instance fields
// ---------------------------------------------------------------------------

#[test]
fn static_pandasm_multi_element_annotations_and_static_method_values_roundtrip() {
    let mut b = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let c_obj = b.add_external_class("Lstd/core/Object;");
    let c_str = b.add_external_class("Lstd/core/String;");
    let c_ann = b.add_external_class("Lpkg/Anno;");
    let c_child = b.add_external_class("Lpkg/ChildAnno;");

    let c_ets = b.add_class("Lpkg/ETSGLOBAL;", AccessFlags::PUBLIC);
    b.class_set_super(c_ets, c_obj);
    b.add_exported_class(c_ets);
    let c_target = b.add_class("Lpkg/Target;", AccessFlags::PUBLIC);
    b.class_set_super(c_target, c_obj);

    let p_static_cb = b.add_proto(StaticType::Bool, &[StaticType::Bool]);
    let p_inst_cb = b.add_proto(StaticType::Bool, &[]);
    let m_static_cb = b.add_method(
        c_ets,
        "test",
        p_static_cb,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m_static_cb,
        0,
        1,
        &[StaticBytecode::Lda(Reg(0)), StaticBytecode::Return],
    )
    .unwrap();

    // Overload pair on `Target` sharing demangled param list `(pkg.Target)`:
    // - `<static> pkg.Target.op:(pkg.Target)` (`is_static = true`, 1 explicit arg)
    // - `pkg.Target.op:(pkg.Target)` (`is_static = false`, implicit receiver `a0`)
    let p_target_static = b.add_proto(StaticType::I32, &[StaticType::Reference(c_target)]);
    let m_target_static = b.add_method(
        c_target,
        "op",
        p_target_static,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m_target_static,
        0,
        1,
        &[StaticBytecode::Ldai(Imm(1)), StaticBytecode::Return],
    )
    .unwrap();
    let m_target_inst = b.add_method(c_target, "op", p_inst_cb, AccessFlags::PUBLIC);
    b.method_set_body(
        m_target_inst,
        0,
        1,
        &[StaticBytecode::Ldai(Imm(0)), StaticBytecode::Return],
    )
    .unwrap();

    let s_empty = b.intern_string("");
    let s_name = b.intern_string("name");
    let s_id = b.intern_string("id");
    let s_nested = b.intern_string("nested");
    let s_cb = b.intern_string("cb");
    let s_cbs = b.intern_string("cbs");
    let s_tag = b.intern_string("tag");

    let child_ann = b.add_annotation(
        c_child,
        vec![
            StaticAnnotationElem {
                name: s_tag,
                value: StaticAnnotationValue::I32(7),
            },
            StaticAnnotationElem {
                name: s_id,
                value: StaticAnnotationValue::I32(8),
            },
        ],
    );
    let main_ann = b.add_annotation(
        c_ann,
        vec![
            StaticAnnotationElem {
                name: s_name,
                value: StaticAnnotationValue::String(s_empty),
            },
            StaticAnnotationElem {
                name: s_nested,
                value: StaticAnnotationValue::Annotation(child_ann),
            },
            StaticAnnotationElem {
                name: s_cb,
                value: StaticAnnotationValue::Method(m_static_cb),
            },
            StaticAnnotationElem {
                name: s_cbs,
                value: StaticAnnotationValue::MethodArray(vec![m_target_static, m_target_inst]),
            },
            StaticAnnotationElem {
                name: s_id,
                value: StaticAnnotationValue::I32(1),
            },
        ],
    );
    b.class_add_annotation(c_target, main_ann);
    let _ = c_str;

    let abc1 = b.finalize().expect("finalize");
    let dec1 = decode(&abc1).expect("decode1");
    let pa1_bytes = emit_file(&dec1, "anno_parity.abc");
    let pa1 = String::from_utf8(pa1_bytes.clone()).expect("utf8");

    // 1. Root 5-element annotation repeats `ets.annotation.type=class, ets.annotation.class=pkg.Anno, ets.annotation.id=id_*`
    //    before all 5 elements (`name`, `nested`, `cb`, `cbs`, `id`).
    let target_line = pa1
        .lines()
        .find(|l| l.starts_with(".record pkg.Target <"))
        .expect("pkg.Target header");
    assert_eq!(
        target_line
            .matches("ets.annotation.type=class, ets.annotation.class=pkg.Anno, ")
            .count(),
        5,
        "expected 5 repeated root annotation headers:\n{target_line}"
    );
    // 2. Nested 2-element child annotation omits `ets.annotation.type=` and repeats
    //    `ets.annotation.class=pkg.ChildAnno` before both `tag` and `id`, placed
    //    immediately before `ets.annotation.element.name=nested`.
    assert_eq!(
        target_line
            .matches("ets.annotation.class=pkg.ChildAnno, ")
            .count(),
        2,
        "expected 2 repeated nested child headers:\n{target_line}"
    );
    assert!(
        !target_line.contains("ets.annotation.type=class, ets.annotation.class=pkg.ChildAnno"),
        "nested child annotation must omit ets.annotation.type=:\n{target_line}"
    );
    let pos_name = target_line
        .find("ets.annotation.element.name=name")
        .unwrap();
    let pos_child = target_line
        .find("ets.annotation.class=pkg.ChildAnno")
        .unwrap();
    let pos_nested = target_line
        .find("ets.annotation.element.name=nested")
        .unwrap();
    assert!(
        pos_name < pos_child && pos_child < pos_nested,
        "nested child must appear right before `nested` element:\n{target_line}"
    );

    // 3. Static `method` annotation values emit `<static> `, whereas instance methods do not.
    assert!(
        target_line.contains(
            "ets.annotation.element.name=cb, ets.annotation.element.type=method, ets.annotation.element.value=<static> pkg.ETSGLOBAL.test:(u1)"
        ),
        "expected `<static> ` on static scalar method annotation:\n{target_line}"
    );
    assert!(
        target_line.contains(
            "ets.annotation.element.name=cbs, ets.annotation.element.type=array, ets.annotation.element.array.component.type=method, ets.annotation.element.value=<static> pkg.Target.op:(pkg.Target), ets.annotation.element.value=pkg.Target.op:(pkg.Target)"
        ),
        "expected `<static> ` on static array method item only:\n{target_line}"
    );

    // 4. Parse back and verify repeated headers merge into a single 5-element root
    //    `Annotation` with a 2-element nested child and exact static/instance method binding!
    let reparsed = parse_file(&pa1_bytes).expect("reparse multi-element .pa");
    let t_sid = reparsed.strings.get("Lpkg/Target;").unwrap();
    let ct_anns = &reparsed.classes[&t_sid].annotations.compile_time;
    assert_eq!(
        ct_anns.len(),
        1,
        "repeated element triplets must merge into 1 Annotation"
    );
    assert_eq!(ct_anns[0].elements.len(), 5);

    let abc2 = encode_with_options(&reparsed, EncodeOptions { verify: true }).expect("encode2");
    let dec2 = decode(&abc2).expect("decode2");
    let pa2 = emit_file(&dec2, "anno_parity.abc");
    let reparsed2 = parse_file(&pa2).expect("reparse2");
    let abc3 = encode_with_options(&reparsed2, EncodeOptions { verify: true }).expect("encode3");
    assert_eq!(abc2, abc3, "asm(dis(asm(pa))) binary fixpoint must hold");
}

#[test]
fn static_pandasm_omits_unreferenced_external_methods_and_keeps_referenced_ones() {
    let mut b = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let c_obj = b.add_external_class("Lstd/core/Object;");
    let c_sb = b.add_external_class("Lstd/core/StringBuilder;");
    let c_ets = b.add_class("Lpkg/ETSGLOBAL;", AccessFlags::PUBLIC);
    b.class_set_super(c_ets, c_obj);
    b.add_exported_class(c_ets);

    let p_i32 = b.add_proto(StaticType::I32, &[]);
    let p_void = b.add_proto(StaticType::Void, &[]);

    // Unreferenced external method in `RegionHeader::method_idx` (must be omitted from `.pa`).
    let _m_unused = b.add_external_method(c_sb, "%%get-stringLength", p_i32, AccessFlags::PUBLIC);
    // Referenced external method called by `main` (must be emitted in `.pa`).
    let m_used = b.add_external_method(
        c_sb,
        "concatStrings",
        p_void,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );

    let m_main = b.add_method(
        c_ets,
        "main",
        p_void,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m_main,
        0,
        0,
        &[
            StaticBytecode::CallShort(m_used.entity_id(), Reg(0), Reg(0)),
            StaticBytecode::ReturnVoid,
        ],
    )
    .unwrap();

    let abc = b.finalize().expect("finalize");
    let dec = decode(&abc).expect("decode");
    // Lossless container decode preserves both external methods in `File`...
    let sb_sid = dec.strings.get("Lstd/core/StringBuilder;").unwrap();
    assert_eq!(dec.classes[&sb_sid].methods.len(), 2);

    // ...while `emit_file` matches `ark_disasm` (`AddMethodToTables`) and omits the unreferenced one.
    let pa = String::from_utf8(emit_file(&dec, "ext.abc")).expect("utf8");
    assert!(
        !pa.contains("%%get-stringLength"),
        "unreferenced external method must be omitted:\n{pa}"
    );
    assert!(
        pa.contains(".function void std.core.StringBuilder.concatStrings() <external, static, access.function=public>"),
        "referenced external method must be emitted:\n{pa}"
    );
}

#[test]
fn static_pandasm_hex_lit_offset_and_sticky_hex_field_initializers_roundtrip() {
    // 1. Per-record sticky `std::hex` field stream (`i32` decimal before `i8`/`u8`/`u32`,
    //    lowercase unprefixed hex after `i8`/`u8`/`u32` within the same `.record`,
    //    and reset back to decimal at the next `.record`).
    let mut b = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let c_obj = b.add_external_class("Lstd/core/Object;");
    let c_a = b.add_class(
        "Lpkg/AnnoA;",
        AccessFlags::PUBLIC | AccessFlags::ANNOTATION | AccessFlags::ABSTRACT,
    );
    let c_b = b.add_class(
        "Lpkg/AnnoB;",
        AccessFlags::PUBLIC | AccessFlags::ANNOTATION | AccessFlags::ABSTRACT,
    );
    b.add_field(
        c_a,
        "a",
        StaticType::I32,
        AccessFlags::PUBLIC,
        Some(StaticFieldInit::I32(49)),
    );
    b.add_field(
        c_a,
        "b",
        StaticType::I8,
        AccessFlags::PUBLIC,
        Some(StaticFieldInit::I32(1)),
    );
    b.add_field(c_a, "c", StaticType::I16, AccessFlags::PUBLIC, None);
    b.add_field(
        c_a,
        "d",
        StaticType::I32,
        AccessFlags::PUBLIC,
        Some(StaticFieldInit::I32(12)),
    );
    b.add_field(
        c_a,
        "e",
        StaticType::I32,
        AccessFlags::PUBLIC,
        Some(StaticFieldInit::I32(18)),
    );
    b.add_field(
        c_a,
        "g",
        StaticType::F64,
        AccessFlags::PUBLIC,
        Some(StaticFieldInit::F64(99.0)),
    );
    // Next `.record` resets `field_stream_hex` back to decimal (`18` -> `= 18`, NOT `= 12`).
    b.add_field(
        c_b,
        "fresh",
        StaticType::I32,
        AccessFlags::PUBLIC,
        Some(StaticFieldInit::I32(18)),
    );
    let _ = c_obj;

    let abc1 = b.finalize().expect("finalize");
    let dec1 = decode(&abc1).expect("decode1");
    let pa1_bytes = emit_file(&dec1, "sticky_hex.abc");
    let pa1 = String::from_utf8(pa1_bytes.clone()).expect("utf8");
    assert!(pa1.contains("\ti32 a = 49 <access.field=public>\n"));
    assert!(pa1.contains("\ti8 b = 0x1 <access.field=public>\n"));
    assert!(pa1.contains("\ti32 d = c <access.field=public>\n"));
    assert!(pa1.contains("\ti32 e = 12 <access.field=public>\n"));
    assert!(pa1.contains("\tf64 g = 99 <access.field=public>\n"));
    assert!(pa1.contains("\ti32 fresh = 18 <access.field=public>\n"));

    let parsed_hex = parse_file(&pa1_bytes).expect("reparse sticky hex fields");
    let a_sid = parsed_hex.strings.get("Lpkg/AnnoA;").unwrap();
    let a_fields = &parsed_hex.classes[&a_sid].fields;
    assert_eq!(a_fields[0].initial_value, Some(FieldValue::I32(49)));
    assert_eq!(a_fields[3].initial_value, Some(FieldValue::I32(12)));
    assert_eq!(a_fields[4].initial_value, Some(FieldValue::I32(18)));
    let b_sid = parsed_hex.strings.get("Lpkg/AnnoB;").unwrap();
    assert_eq!(
        parsed_hex.classes[&b_sid].fields[0].initial_value,
        Some(FieldValue::I32(18))
    );

    // 2. `es2panda`-style unaligned post-order `lit_offset 0x<hex>, ` resolution
    //    (`0x3130`, `0x314f = 0x3130 + 0x1f`, `0x316e = 0x314f + 0x1f`) + inline
    //    2D `f64[][]` deduplication onto `array_4`, and error on bogus `0xdeadbeef`.
    let es2panda_pa = br#".language eTS

.array array_0 {
	i32 0
	i32 2
}
.array array_1 {
	f64 1
	f64 2
	f64 3
}
.array array_2 {
	f64 4
	f64 -5
	f64 6
}
.array array_3 {
	f64 7
	f64 8
	f64 -9
}
.array array_4 {
	lit_offset 0x3130, 
	lit_offset 0x314f, 
	lit_offset 0x316e, 
}

.record pkg.Color <final, access.record=public> {
	i32 #ordinal <access.field=private>
}

.record pkg.Author <ets.annotation, ets.abstract, access.record=public> {
	pkg.Color[] color = [0, 2] <access.field=public>
	std.core.Double[][] matrix = [[1, 2, 3], [4, -5, 6], [7, 8, -9]] <access.field=public>
}
"#;
    let parsed_es2 = parse_file(es2panda_pa).expect("parse es2panda hex lit_offset & Color[]");
    assert_eq!(
        parsed_es2.literal_arrays.len(),
        5,
        "inline `Color[]` and `Double[][]` defaults must deduplicate onto `array_0` and `array_4`"
    );
    assert_eq!(
        parsed_es2.literal_arrays[4].values,
        vec![
            LiteralValue::LiteralArray(LiteralArrayIdx(1)),
            LiteralValue::LiteralArray(LiteralArrayIdx(2)),
            LiteralValue::LiteralArray(LiteralArrayIdx(3)),
        ]
    );
    let es2_abc1 =
        encode_with_options(&parsed_es2, EncodeOptions { verify: true }).expect("encode es2");
    let es2_dec1 = decode(&es2_abc1).expect("decode es2");
    let es2_emitted = emit_file(&es2_dec1, "es2.abc");
    assert!(
        String::from_utf8_lossy(&es2_emitted).contains("\tlit_offset 0x"),
        "decoded LiteralArray with source_offset must emit `lit_offset 0x<hex>, `"
    );
    let es2_reparsed = parse_file(&es2_emitted).expect("reparse builder hex lit_offset");
    assert_eq!(
        es2_reparsed.literal_arrays[4].values,
        vec![
            LiteralValue::LiteralArray(LiteralArrayIdx(1)),
            LiteralValue::LiteralArray(LiteralArrayIdx(2)),
            LiteralValue::LiteralArray(LiteralArrayIdx(3)),
        ]
    );
    let es2_abc2 =
        encode_with_options(&es2_reparsed, EncodeOptions { verify: true }).expect("encode es2 2");
    let es2_dec2 = decode(&es2_abc2).expect("decode es2 2");
    let es2_emitted2 = emit_file(&es2_dec2, "es2.abc");
    assert_eq!(es2_emitted, es2_emitted2, "disassembled .pa fixpoint");
    let es2_abc3 = encode_with_options(
        &parse_file(&es2_emitted2).expect("reparse es2 2"),
        EncodeOptions { verify: true },
    )
    .expect("encode es2 3");
    assert_eq!(es2_abc2, es2_abc3, "hex lit_offset binary fixpoint");

    // Bogus `lit_offset 0xdeadbeef, ` must fail cleanly with `ParseError`.
    let bogus_pa = b".language eTS\n.array array_0 i32 1 { 1 }\n.array array_1 {\n\tlit_offset 0xdeadbeef, \n}\n";
    assert!(parse_file(bogus_pa).is_err());
    // Unsupported `void` / `any` homogeneous `.array` element types remain rejected,
    // while top-level record/enum `.array <name> <RecordType> <len> { ... }` succeeds.
    assert!(parse_file(b".language eTS\n.array array_0 void 0 {}\n").is_err());
    assert!(parse_file(b".language eTS\n.array array_0 any 1 { 0 }\n").is_err());
    let top_enum_arr = parse_file(
        b".language eTS\n.array array_0 pkg.Color 2 { 0 2 }\n.record pkg.Color <final, access.record=public> {}\n",
    )
    .expect("parse top-level record/enum .array");
    assert_eq!(
        top_enum_arr.literal_arrays[0].values,
        vec![LiteralValue::Integer(0), LiteralValue::Integer(2)]
    );
}

#[test]
fn static_pandasm_same_name_static_and_instance_fields_roundtrip() {
    let pa_src = br#".language eTS

.record std.core.Object <external>

.record pkg.Ext <external>

.record pkg.A <ets.extends=std.core.Object, access.record=public> {
	i32 x = 1 <static, access.field=public>
	f64 x <access.field=public>
}

.record pkg.ETSGLOBAL <ets.extends=std.core.Object, access.record=public> {
}

.function void pkg.A._cctor_() <cctor, static> {
	ldai 0x1
	ststatic pkg.A.x
	return.void
}

.function void pkg.A._ctor_(pkg.A a0) <ctor, access.function=public> {
	fldai.64 0xbff0000000000000
	stobj.64 a0, pkg.A.x
	return.void
}

.function i32 pkg.ETSGLOBAL.main() <static, access.function=public> {
	initobj.short pkg.A._ctor_:(pkg.A)
	sta.obj v1
	ldstatic pkg.A.x
	sta v0
	ldobj.v.64 v2, v1, pkg.A.x
	ldstatic pkg.Ext.sharedOrInst
	ldobj v1, pkg.Ext.sharedOrInst
	lda v0
	return
}
"#;

    let parsed = parse_file(pa_src).expect("parse same-name static and instance fields");
    let a_sid = parsed.strings.get("Lpkg/A;").unwrap();
    let a_fields = &parsed.classes[&a_sid].fields;
    assert_eq!(a_fields.len(), 2);
    assert!(a_fields[0].access_flags.contains(AccessFlags::STATIC));
    assert_eq!(a_fields[0].field_type, Type::I32);
    assert!(!a_fields[1].access_flags.contains(AccessFlags::STATIC));
    assert_eq!(a_fields[1].field_type, Type::F64);

    // Undeclared external record `pkg.Ext` referenced via both `ldstatic` and
    // `ldobj` synthesizes two distinct external fields (`<static>` and instance).
    let ext_sid = parsed.strings.get("Lpkg/Ext;").unwrap();
    let ext_fields = &parsed.classes[&ext_sid].fields;
    assert_eq!(ext_fields.len(), 2);
    assert!(ext_fields[0].access_flags.contains(AccessFlags::STATIC));
    assert!(!ext_fields[1].access_flags.contains(AccessFlags::STATIC));

    // Encode -> Decode -> Verify `ststatic`/`ldstatic` point to static `FieldIdx`
    // and `stobj.64`/`ldobj.v.64` point to instance `FieldIdx`, plus binary fixpoint!
    let abc1 = encode_with_options(&parsed, EncodeOptions { verify: true }).expect("encode1");
    let dec1 = decode(&abc1).expect("decode1");
    let emitted1 = emit_file(&dec1, "same_field.abc");
    let emitted1_str = String::from_utf8_lossy(&emitted1);
    assert!(
        emitted1_str
            .contains("\ti32 x = 1 <static, access.field=public>\n\tf64 x <access.field=public>\n"),
        "expected both static and instance `x` fields preserved:\n{emitted1_str}"
    );
    let reparsed = parse_file(&emitted1).expect("reparse emitted same_field");
    let abc2 = encode_with_options(&reparsed, EncodeOptions { verify: true }).expect("encode2");
    let dec2 = decode(&abc2).expect("decode2");
    let emitted2 = emit_file(&dec2, "same_field.abc");
    assert_eq!(emitted1, emitted2, "same-name static/instance .pa fixpoint");
    let abc3 = encode_with_options(
        &parse_file(&emitted2).expect("reparse2"),
        EncodeOptions { verify: true },
    )
    .expect("encode3");
    assert_eq!(
        abc2, abc3,
        "same-name static/instance field binary fixpoint"
    );

    // Calling `ldobj` on a defined record that ONLY declared `<static>` field `x`
    // must be rejected as an undeclared instance field.
    let mismatch_pa = b".language eTS\n.record pkg.OnlyStatic <access.record=public> {\n\ti32 x <static, access.field=public>\n}\n.function i32 pkg.OnlyStatic.bad(pkg.OnlyStatic a0) <access.function=public> {\n\tldobj a0, pkg.OnlyStatic.x\n\treturn\n}\n";
    assert!(parse_file(mismatch_pa).is_err());
}

#[test]
fn static_pandasm_hex_lit_offset_verifies_wire_lengths_and_rejects_unreachable_offsets() {
    // 1. Both large (`0xdeadbeef`) and small (`0x100`) unverified single `lit_offset`s
    //    must return `Err` instead of silently guessing `p_slot - 1`.
    for bad_off in ["0xdeadbeef", "0x100", "0x48"] {
        let single_bad = format!(
            ".language eTS\n.array array_0 {{\n\tf64 1\n\tf64 2\n\tf64 3\n}}\n.array array_1 {{\n\tlit_offset {bad_off}, \n}}\n"
        );
        assert!(
            parse_file(single_bad.as_bytes()).is_err(),
            "unreachable single lit_offset `{bad_off}` must fail"
        );
    }

    // 2. Off-by-1 wire-length delta (`array_0` has wire_len `4 + 3*(1+8) = 31 = 0x1f`,
    //    so `0x3130` followed by `0x3150` has delta `0x20 != 0x1f`) must return `Err`.
    let bad_delta_pa = br#".language eTS
.array array_0 {
	f64 1
	f64 2
	f64 3
}
.array array_1 {
	f64 4
	f64 5
	f64 6
}
.array array_2 {
	lit_offset 0x3130, 
	lit_offset 0x3150, 
}
"#;
    assert!(
        parse_file(bad_delta_pa).is_err(),
        "off-by-1 wire-length delta must be rejected"
    );

    // 3. Conflicting cross-parent `lit_offset` bindings (two distinct subtrees claiming
    //    the exact same file offsets `0x3130` and `0x314f`) must return `Err`.
    let conflicting_parents_pa = br#".language eTS
.array array_0 {
	f64 1
	f64 2
	f64 3
}
.array array_1 {
	f64 4
	f64 5
	f64 6
}
.array array_2 {
	lit_offset 0x3130, 
	lit_offset 0x314f, 
}
.array array_3 {
	f64 7
	f64 8
	f64 9
}
.array array_4 {
	f64 10
	f64 11
	f64 12
}
.array array_5 {
	lit_offset 0x3130, 
	lit_offset 0x314f, 
}
"#;
    assert!(
        parse_file(conflicting_parents_pa).is_err(),
        "two distinct array pairs claiming identical offsets must fail"
    );

    // 4. Valid 3D `es2panda` contiguous post-order subtree (`array_0..array_6`):
    //    - `array_0`, `array_1`: 2 x `i32` each => wire_len `4 + 2*(1+4) = 14 = 0x0e`
    //      (`0x2000`, `0x200e`)
    //    - `array_2` (`[array_0, array_1]`): 2 x `lit_offset` => wire_len `4 + 2*(1+4) = 14 = 0x0e`
    //      (`0x201c`)
    //    - `array_3`, `array_4`: 2 x `i32` each => wire_len `0x0e` (`0x202a`, `0x2038`)
    //    - `array_5` (`[array_3, array_4]`): wire_len `0x0e` (`0x2046`)
    //    - `array_6` (`[array_2, array_5]`): references `0x201c` and `0x2046`
    //      (`0x2046 - 0x201c = 0x2a = 14 + 14 + 14 = wire_len(2) + wire_len(3) + wire_len(4)`!)
    let valid_3d_pa = br#".language eTS
.array array_0 {
	i32 10
	i32 20
}
.array array_1 {
	i32 30
	i32 40
}
.array array_2 {
	lit_offset 0x2000, 
	lit_offset 0x200e, 
}
.array array_3 {
	i32 50
	i32 60
}
.array array_4 {
	i32 70
	i32 80
}
.array array_5 {
	lit_offset 0x202a, 
	lit_offset 0x2038, 
}
.array array_6 {
	lit_offset 0x201c, 
	lit_offset 0x2046, 
}
"#;
    let parsed_3d = parse_file(valid_3d_pa).expect("parse valid 3D es2panda post-order lit_offset");
    assert_eq!(
        parsed_3d.literal_arrays[2].values,
        vec![
            LiteralValue::LiteralArray(LiteralArrayIdx(0)),
            LiteralValue::LiteralArray(LiteralArrayIdx(1)),
        ]
    );
    assert_eq!(
        parsed_3d.literal_arrays[5].values,
        vec![
            LiteralValue::LiteralArray(LiteralArrayIdx(3)),
            LiteralValue::LiteralArray(LiteralArrayIdx(4)),
        ]
    );
    assert_eq!(
        parsed_3d.literal_arrays[6].values,
        vec![
            LiteralValue::LiteralArray(LiteralArrayIdx(2)),
            LiteralValue::LiteralArray(LiteralArrayIdx(5)),
        ]
    );

    // 5. A 1-element nested `StaticAbcBuilder` array (`[[1, 2, 3]]`) emits an exact
    //    4-byte-aligned `lit_offset 0x<hex>, ` and round-trips via `O(items)` direct
    //    `StaticAbcBuilder` wire-offset computation.
    let mut b = StaticAbcBuilder::new();
    let _g = b.add_class("Lpkg/ETSGLOBAL;", AccessFlags::PUBLIC);
    let leaf = b.add_literal_array(vec![
        StaticLiteralElem::F64(1.0),
        StaticLiteralElem::F64(2.0),
        StaticLiteralElem::F64(3.0),
    ]);
    let _outer = b.add_literal_array(vec![StaticLiteralElem::LiteralArray(leaf)]);
    let single_abc = b.finalize().expect("finalize 1-elem nested lit array");
    let single_pa = emit_file(&decode(&single_abc).expect("decode"), "single_nested.abc");
    let reparsed_single =
        parse_file(&single_pa).expect("reparse exact StaticAbcBuilder 1-elem lit_offset");
    assert_eq!(
        reparsed_single.literal_arrays[1].values,
        vec![LiteralValue::LiteralArray(LiteralArrayIdx(0))]
    );
}

#[test]
fn static_pandasm_type_directed_record_and_enum_arrays_preserve_literal_variants() {
    // `.record pkg.Author` is declared BEFORE `pkg.Label`, `pkg.Measure`, and `pkg.Stamp`
    // (mirroring alphabetical `.pa` emission) AND turns on sticky-hex mode via `i8 tag = 0x1`
    // prior to inline `pkg.Measure[]`, `pkg.Label[]`, and `pkg.Stamp[]` fields.
    let pa_src = br#".language eTS

.record std.core.Object <external>
.record std.core.String <external>

.array array_0 pkg.Measure 2 { 10 1e5 }
.array array_1 pkg.Label 2 { "ok" "err" }
.array array_2 pkg.Stamp 2 { 10 20 }

.record pkg.Author <ets.annotation, ets.abstract, access.record=public> {
	i8 tag = 0x1 <access.field=public>
	pkg.Measure[] measures = [10, 1e5] <access.field=public>
	pkg.Label[] labels = ["ok", "err"] <access.field=public>
	pkg.Stamp[] stamps = [a, 14] <access.field=public>
}

.record pkg.Label <final, access.record=public> {
	i32 #ordinal <access.field=private>
}

.record pkg.Measure <final, access.record=public> {
	f64 value <access.field=public>
}

.record pkg.Stamp <final, access.record=public> {
	i64 #value <access.field=private>
}

.function pkg.Label pkg.Label.fromValue(std.core.String a0) <static, access.function=public> {
	lda.null
	return.obj
}
"#;

    let parsed = parse_file(pa_src).expect("parse type-directed record/enum arrays");
    assert_eq!(
        parsed.literal_arrays.len(),
        3,
        "all 3 inline record/enum arrays must match and deduplicate onto array_0..array_2"
    );
    assert_eq!(
        parsed.literal_arrays[0].values,
        vec![LiteralValue::Double(10.0), LiteralValue::Double(100_000.0)],
        "f64-backed record array must preserve Double(10.0) and Double(1e5) without Integer coercion or 0x1e5 sticky-hex bleed"
    );
    let ok_sid = parsed.strings.get("ok").expect("ok string");
    let err_sid = parsed.strings.get("err").expect("err string");
    assert_eq!(
        parsed.literal_arrays[1].values,
        vec![LiteralValue::String(ok_sid), LiteralValue::String(err_sid)],
        "string-backed BaseEnum (`fromValue(std.core.String)` + `i32 #ordinal`) must resolve to String elements"
    );
    assert_eq!(
        parsed.literal_arrays[2].values,
        vec![LiteralValue::BigInt(10), LiteralValue::BigInt(20)],
        "i64-backed record array must preserve BigInt in top-level decimal `.array` and sticky-hex inline `[a, 14]`"
    );

    // Encode -> Decode -> Emit -> Parse -> Encode fixpoint!
    let abc1 = encode_with_options(&parsed, EncodeOptions { verify: true }).expect("encode1");
    let emitted1 = emit_file(&decode(&abc1).expect("decode1"), "type_directed.abc");
    let reparsed = parse_file(&emitted1).expect("reparse emitted");
    assert_eq!(
        reparsed.literal_arrays[0].values,
        vec![LiteralValue::Double(10.0), LiteralValue::Double(100_000.0)]
    );
    assert_eq!(
        reparsed.literal_arrays[2].values,
        vec![LiteralValue::BigInt(10), LiteralValue::BigInt(20)]
    );
    let abc2 = encode_with_options(&reparsed, EncodeOptions { verify: true }).expect("encode2");
    let emitted2 = emit_file(&decode(&abc2).expect("decode2"), "type_directed.abc");
    assert_eq!(
        emitted1, emitted2,
        "type-directed record array .pa fixpoint"
    );
    let abc3 = encode_with_options(
        &parse_file(&emitted2).expect("reparse2"),
        EncodeOptions { verify: true },
    )
    .expect("encode3");
    assert_eq!(abc2, abc3, "type-directed record array binary fixpoint");

    // String-backed `pkg.Label` array must reject unquoted numeric tokens.
    let bad_str_enum_pa = br#".language eTS
.record std.core.String <external>
.array array_0 pkg.Label 1 { 0 }
.record pkg.Label <final, access.record=public> {
	i32 #ordinal <access.field=private>
}
.function pkg.Label pkg.Label.fromValue(std.core.String a0) <static, access.function=public> {
	lda.null
	return.obj
}
"#;
    assert!(parse_file(bad_str_enum_pa).is_err());
}

#[test]
fn static_encode_unindexed_field_annotations_disambiguate_by_owner_and_staticness() {
    use erek_abc::{
        FieldIdx,
        model::{MethodHandleType, ResolvedMethodHandle},
    };

    let mut b = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let ann_cls = b.add_class(
        "Lpkg/FieldRefAnno;",
        AccessFlags::PUBLIC | AccessFlags::ANNOTATION | AccessFlags::ABSTRACT,
    );
    let k_st = b.intern_string("mh_static");
    let k_in = b.intern_string("mh_inst");
    let k_en = b.intern_string("enum_val");
    let x_name = b.intern_string("x");

    let alpha_cls = b.add_class("Lpkg/Alpha;", AccessFlags::PUBLIC);
    let alpha_st = b.add_field_with_name_id(
        alpha_cls,
        x_name,
        StaticType::I32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        None,
    );
    let alpha_in = b.add_field_with_name_id(
        alpha_cls,
        x_name,
        StaticType::F64,
        AccessFlags::PUBLIC,
        None,
    );
    let alpha_ann = b.add_annotation(
        ann_cls,
        vec![
            StaticAnnotationElem {
                name: k_st,
                value: StaticAnnotationValue::MethodHandle {
                    handle_type: MethodHandleType::GetStatic as u8,
                    target: StaticMethodHandleTarget::Field(alpha_st),
                },
            },
            StaticAnnotationElem {
                name: k_in,
                value: StaticAnnotationValue::MethodHandle {
                    handle_type: MethodHandleType::GetInstance as u8,
                    target: StaticMethodHandleTarget::Field(alpha_in),
                },
            },
            StaticAnnotationElem {
                name: k_en,
                value: StaticAnnotationValue::Enum(alpha_st),
            },
        ],
    );
    b.class_add_runtime_annotation(alpha_cls, alpha_ann);

    let beta_cls = b.add_class("Lpkg/Beta;", AccessFlags::PUBLIC);
    let beta_st = b.add_field_with_name_id(
        beta_cls,
        x_name,
        StaticType::I32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        None,
    );
    let beta_in =
        b.add_field_with_name_id(beta_cls, x_name, StaticType::F64, AccessFlags::PUBLIC, None);
    let beta_ann = b.add_annotation(
        ann_cls,
        vec![
            StaticAnnotationElem {
                name: k_st,
                value: StaticAnnotationValue::MethodHandle {
                    handle_type: MethodHandleType::GetStatic as u8,
                    target: StaticMethodHandleTarget::Field(beta_st),
                },
            },
            StaticAnnotationElem {
                name: k_in,
                value: StaticAnnotationValue::MethodHandle {
                    handle_type: MethodHandleType::GetInstance as u8,
                    target: StaticMethodHandleTarget::Field(beta_in),
                },
            },
            StaticAnnotationElem {
                name: k_en,
                value: StaticAnnotationValue::Enum(beta_st),
            },
        ],
    );
    b.class_add_runtime_annotation(beta_cls, beta_ann);

    let gamma_cls = b.add_class("Lpkg/Gamma;", AccessFlags::PUBLIC);
    let _ = gamma_cls;

    let seed_abc = b.finalize().expect("finalize seed abc");
    let mut file = decode(&seed_abc).expect("decode seed abc");

    // Strip all wire offsets and `FieldIdx` handles so `encode` MUST resolve
    // `MethodHandle` and `Enum` references strictly via `(owner_class, name, is_static)`.
    for cls in file.classes.values_mut() {
        for f in &mut cls.fields {
            f.offset = 0;
        }
        for ann in &mut cls.annotations.runtime {
            for elem in &mut ann.elements {
                match &mut elem.value {
                    AnnotationValue::MethodHandle(mh) => {
                        mh.target_field = None;
                        mh.entity_offset = 0;
                    }
                    AnnotationValue::Enum { field, offset, .. } => {
                        *field = None;
                        *offset = 0;
                    }
                    _ => {}
                }
            }
        }
    }

    let abc = encode_with_options(&file, EncodeOptions { verify: true })
        .expect("encode owner-scoped same-name fields");
    let dec = decode(&abc).expect("decode owner-scoped same-name fields");

    let dec_alpha = dec.strings.get("Lpkg/Alpha;").unwrap();
    let dec_beta = dec.strings.get("Lpkg/Beta;").unwrap();
    let alpha_elems = &dec.classes[&dec_alpha].annotations.runtime[0].elements;
    assert!(matches!(
        alpha_elems[0].value,
        AnnotationValue::MethodHandle(ResolvedMethodHandle {
            target_field: Some(FieldIdx(0)),
            ..
        })
    ));
    assert!(matches!(
        alpha_elems[1].value,
        AnnotationValue::MethodHandle(ResolvedMethodHandle {
            target_field: Some(FieldIdx(1)),
            ..
        })
    ));
    assert!(matches!(
        alpha_elems[2].value,
        AnnotationValue::Enum {
            field: Some(FieldIdx(0)),
            ..
        }
    ));

    let beta_elems = &dec.classes[&dec_beta].annotations.runtime[0].elements;
    assert!(matches!(
        beta_elems[0].value,
        AnnotationValue::MethodHandle(ResolvedMethodHandle {
            target_field: Some(FieldIdx(2)),
            ..
        })
    ));
    assert!(matches!(
        beta_elems[1].value,
        AnnotationValue::MethodHandle(ResolvedMethodHandle {
            target_field: Some(FieldIdx(3)),
            ..
        })
    ));
    assert!(matches!(
        beta_elems[2].value,
        AnnotationValue::Enum {
            field: Some(FieldIdx(2)),
            ..
        }
    ));

    // Copying an unindexed `Enum { name: "x", field: None, offset: 0 }` onto `Lpkg/Gamma;`
    // (which does NOT declare `x`) is genuinely ambiguous across `Alpha` and `Beta`, and
    // must return `Err(Error::CodeRelocation(_))`.
    let mut ambig_file = file;
    let gamma_sid = ambig_file.strings.get("Lpkg/Gamma;").unwrap();
    let ann_cls_sid = ambig_file.strings.get("Lpkg/FieldRefAnno;").unwrap();
    let k_en_sid = ambig_file.strings.get("enum_val").unwrap();
    let x_sid = ambig_file.strings.get("x").unwrap();
    ambig_file
        .classes
        .get_mut(&gamma_sid)
        .unwrap()
        .annotations
        .runtime
        .push(Annotation {
            class_descriptor: ann_cls_sid,
            elements: vec![AnnotationElem {
                name: k_en_sid,
                value: AnnotationValue::Enum {
                    name: x_sid,
                    field: None,
                    offset: 0,
                },
            }],
        });
    assert!(matches!(encode(&ambig_file), Err(Error::CodeRelocation(_))));
}
