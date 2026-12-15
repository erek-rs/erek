//! Hermetic L1 tests for pure-Rust `Dialect::Static` container decoding
//! (`0.0.0.5`, `0.0.0.6`, `0.1.0.7`), [`StaticAbcBuilder`], static `pandasm`
//! emission, and `256 KiB`-stack `Strict`/`Forensic` error recovery
//! (`#63`, `#69`).

use std::sync::Arc;

use erek_abc::isa::{
    EntityId, Imm, Reg, STATIC_ETS_CCTOR_NAME, STATIC_ETS_CTOR_NAME,
    STATIC_ETS_STRING_CLASS_DESCRIPTOR, StaticBytecode, StaticEntityKind, Version, static_insn,
};
use erek_abc::static_builder::{
    StaticAbcBuilder, StaticAnnotationElem, StaticAnnotationValue, StaticCatchDef,
    StaticDebugLocalDef, StaticFieldInit, StaticLiteralElem, StaticMethodDebugDef, StaticTryDef,
    StaticType, StaticTypedArray,
};
use erek_abc::{
    AccessFlags, DecodeMode, DecodeOptions, Dialect, Error, FieldValue, FileType, FunctionKind,
    LiteralValue, MethodCode, SourceLang, StaticEntityRef, Type, decode, decode_arc, decode_lazy,
    decode_with_options, encode, file_type, inspect_summary,
    model::{
        AnnotationValue, StaticCodeStorage, StaticMethodEntities, inspect_export_metadata,
        inspect_exported_classes,
    },
    pandasm, validate_checksum,
};

#[derive(Clone, Copy)]
struct ExportVariant {
    version: Version,
    with_metadata: bool,
}

fn build_comprehensive_static_abc(variant: ExportVariant) -> Vec<u8> {
    let mut b = StaticAbcBuilder::with_version(variant.version);
    b.set_quickened_flag(0);

    // External `etsstdlib.abc` classes (both header-listed and region-only!).
    let std_obj = b.add_external_class("Lstd/core/Object;");
    let std_str = b.add_external_class(STATIC_ETS_STRING_CLASS_DESCRIPTOR);
    let std_err = b.add_external_class("Lstd/core/Exception;");
    let std_console = b.add_region_only_external_class("Lstd/core/Console;");
    let i32_arr_cls = b.add_external_class("[I");
    let ann_cls = b.add_external_class("Larkui/annotations/Component;");
    let inner_ann_cls = b.add_external_class("Larkui/annotations/Track;");

    // Interface + abstract base + concrete record + `ETSGLOBAL`.
    let runnable_iface = b.add_class(
        "Lcom/example/Runnable;",
        AccessFlags::PUBLIC | AccessFlags::INTERFACE | AccessFlags::ABSTRACT,
    );
    let base_cls = b.add_class(
        "Lcom/example/BaseWidget;",
        AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
    );
    b.class_set_super(base_cls, std_obj);

    let app_cls = b.add_class(
        "Lcom/example/AppWidget;",
        AccessFlags::PUBLIC | AccessFlags::FINAL,
    );
    b.class_set_super(app_cls, base_cls);
    b.class_add_interface(app_cls, runnable_iface);
    let sf_str = b.intern_string("entry/src/main/ets/AppWidget.ets");
    b.class_set_source_file(app_cls, sf_str);

    let ets_global = b.add_class(
        "Lcom/example/ETSGLOBAL;",
        AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
    );
    b.class_set_super(ets_global, std_obj);
    b.add_exported_class(ets_global);
    b.add_exported_class(app_cls);
    if variant.with_metadata {
        b.set_export_metadata(b"ets-meta-v7".to_vec());
    }

    // Literal arrays:
    // 0: Canonical homogeneous `ARRAY_I32` (`[2 + len, 0x11, len, ...]`).
    let lit_i32_arr = b.add_typed_literal_array(StaticTypedArray::I32(vec![10, -20, 30]));
    // 1: Compact homogeneous `ARRAY_STRING` (`[len, 0x16, ...]`).
    let s_alpha = b.intern_string("alpha");
    let s_beta = b.intern_string("beta");
    let lit_compact_strs =
        b.add_compact_typed_literal_array(StaticTypedArray::String(vec![s_alpha, s_beta]));

    // Prototypes exercising swapped `Tagged` (`0x0d`) & `Reference` (`0x0e`).
    let proto_void_noarg = b.add_proto(StaticType::Void, &[]);
    let proto_void_str = b.add_proto(StaticType::Void, &[StaticType::Reference(std_str)]);
    let proto_compute = b.add_proto(
        StaticType::Reference(std_str),
        &[
            StaticType::I32,
            StaticType::Tagged,
            StaticType::Reference(std_str),
            StaticType::F64,
        ],
    );
    let proto_async = b.add_proto(StaticType::Tagged, &[StaticType::Reference(std_obj)]);

    // External `etsstdlib` field & method (owned by region-only `Lstd/core/Console;`).
    let ext_console_out = b.add_external_field(
        std_console,
        "OUT",
        StaticType::Reference(std_obj),
        AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::FINAL,
    );
    let ext_console_log = b.add_external_method(
        std_console,
        "log",
        proto_void_str,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    let ext_obj_ctor = b.add_external_method(
        std_obj,
        STATIC_ETS_CTOR_NAME,
        proto_void_noarg,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );

    // Defined fields covering ALL static `FieldValue` encodings + `Tagged` (`0x0b`)
    // + dynamic-heuristic field names (`moduleRecordIdx`, `scopeNames`, `jsonFileContent`)
    // that MUST NOT trigger dynamic `es2abc` module decoding under `Dialect::Static`!
    let f_neg_sleb = b.add_field(
        ets_global,
        "negCount",
        StaticType::I32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::I32(-123_456)),
    );
    let _f_i64 = b.add_field(
        ets_global,
        "bigTimestamp",
        StaticType::I64,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::I64(-9_123_456_789_012_345_678)),
    );
    let _f_u64 = b.add_field(
        ets_global,
        "bitMask64",
        StaticType::U64,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::U64(0xfedc_ba98_7654_3210)),
    );
    let _f_f32 = b.add_field(
        ets_global,
        "ratio32",
        StaticType::F32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::F32(2.5)),
    );
    let _f_f64 = b.add_field(
        ets_global,
        "pi64",
        StaticType::F64,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::F64(3.1415925)),
    );
    let s_greeting = b.intern_string("hello static arkts 1.2");
    let _f_str = b.add_field(
        ets_global,
        "greeting",
        StaticType::Reference(std_str),
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::String(s_greeting)),
    );
    let _f_arr = b.add_field(
        ets_global,
        "presetInts",
        StaticType::Reference(i32_arr_cls),
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::LiteralArray(lit_i32_arr)),
    );
    let f_tagged = b.add_field(
        app_cls,
        "anyPayload",
        StaticType::Tagged,
        AccessFlags::PRIVATE,
        None,
    );
    let f_label = b.add_field(
        app_cls,
        "label",
        StaticType::Reference(std_str),
        AccessFlags::PUBLIC,
        None,
    );
    // U32 fields carrying names that dynamic `es2abc` treats specially — must stay plain U32/I32!
    let _f_mod_idx = b.add_field(
        ets_global,
        "moduleRecordIdx",
        StaticType::U32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::InlineU32(7)),
    );
    let _f_scope = b.add_field(
        ets_global,
        "scopeNames",
        StaticType::U32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::InlineU32(9)),
    );
    let _f_json = b.add_field(
        ets_global,
        "jsonFileContent",
        StaticType::U32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::InlineU32(11)),
    );

    // Interface abstract method (`ACC_PUBLIC | ACC_ABSTRACT`) and native synthetic method
    // (`ACC_PUBLIC | ACC_STATIC | ACC_NATIVE | ACC_SYNTHETIC`) — bits 8..15 MUST NOT
    // trigger dynamic `UnknownFunctionKind`!
    let _m_iface_run = b.add_method(
        runnable_iface,
        "run",
        proto_void_noarg,
        AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
    );
    let _m_native_bridge = b.add_method(
        ets_global,
        "aniBridgeInit",
        proto_void_noarg,
        AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::NATIVE | AccessFlags::SYNTHETIC,
    );

    // Async helper method referenced by `LiteralTag::ASYNCMETHOD (0x18)`.
    let m_async_task = b.add_method(
        ets_global,
        "asyncTask",
        proto_async,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m_async_task,
        1,
        1,
        &[
            StaticBytecode::EtsAsyncDispatch,
            StaticBytecode::LdaObj(Reg(1)),
            StaticBytecode::ReturnObj,
        ],
    )
    .expect("encode asyncTask");

    // Constructor `<ctor>` and static initializer `<cctor>` on `AppWidget`.
    let m_cctor = b.add_method(
        app_cls,
        STATIC_ETS_CCTOR_NAME,
        proto_void_noarg,
        AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::CONSTRUCTOR,
    );
    b.method_set_body(
        m_cctor,
        1,
        0,
        &[
            static_insn::Ldai::new(Imm(1)),
            StaticBytecode::Ststatic(f_neg_sleb.entity_id()),
            StaticBytecode::ReturnVoid,
        ],
    )
    .expect("encode <cctor>");

    let m_ctor = b.add_method(
        app_cls,
        STATIC_ETS_CTOR_NAME,
        proto_void_str,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    // Non-static `(this = a0 = v1, label = a1 = v2)`.
    b.method_set_body(
        m_ctor,
        1,
        2,
        &[
            // `call.short std.core.Object.<ctor>, v1` (padded trailing `v0` trimmed in pandasm!).
            StaticBytecode::CallShort(ext_obj_ctor.entity_id(), Reg(1), Reg(0)),
            StaticBytecode::LdaObj(Reg(2)),
            StaticBytecode::StobjObj(Reg(1), f_label.entity_id()),
            StaticBytecode::ReturnVoid,
        ],
    )
    .expect("encode <ctor>");

    // Instance method `run` implementing `Runnable.run`.
    let m_app_run = b.add_method(app_cls, "run", proto_void_noarg, AccessFlags::PUBLIC);
    b.method_set_body(
        m_app_run,
        1,
        1,
        &[
            StaticBytecode::LdobjObj(Reg(1), f_label.entity_id()),
            StaticBytecode::StaObj(Reg(0)),
            StaticBytecode::CallShort(ext_console_log.entity_id(), Reg(0), Reg(0)),
            StaticBytecode::ReturnVoid,
        ],
    )
    .expect("encode AppWidget.run");

    // Rich heterogeneous static `LiteralArray` (`BIGINT = 0x06`, `METHOD = 0x07`,
    // `ASYNCMETHOD = 0x18`, nested `LITERALARRAY = 0x19`, `NULLVALUE = 0xff`).
    let lit_hetero = b.add_literal_array(vec![
        StaticLiteralElem::Bool(true),
        StaticLiteralElem::I32(-42),
        StaticLiteralElem::BigInt(9_007_199_254_740_993),
        StaticLiteralElem::String(s_greeting),
        StaticLiteralElem::Method(m_app_run),
        StaticLiteralElem::AsyncMethod(m_async_task),
        StaticLiteralElem::LiteralArray(lit_compact_strs),
        StaticLiteralElem::NullValue(0),
    ]);

    // Annotations (nested + literal-array payload) attached to class, field, method, and params.
    let k_name = b.intern_string("name");
    let k_inner = b.intern_string("track");
    let k_items = b.intern_string("items");
    let inner_ann = b.add_annotation(
        inner_ann_cls,
        vec![StaticAnnotationElem {
            name: k_name,
            value: StaticAnnotationValue::String(s_alpha),
        }],
    );
    let comp_ann = b.add_annotation(
        ann_cls,
        vec![
            StaticAnnotationElem {
                name: k_inner,
                value: StaticAnnotationValue::Annotation(inner_ann),
            },
            StaticAnnotationElem {
                name: k_items,
                value: StaticAnnotationValue::LiteralArray(lit_i32_arr),
            },
        ],
    );
    b.class_add_runtime_annotation(app_cls, comp_ann);
    b.field_add_annotation(f_label, inner_ann);

    // Rich method `ETSGLOBAL.compute` exercising all 5 `StaticEntityKind` domains,
    // `f32`/`f64` immediates, `id_shift` calls (`initobj.short`, `call.virt.short`,
    // `call.acc.short`), `ets.ldobj.name` (`id_32` FieldId), typed `CatchBlock` +
    // `catchall`, and DWARF/LNP debug info with `Tagged` + `Reference` param signatures!
    let m_compute = b.add_method(
        ets_global,
        "compute",
        proto_compute,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_add_runtime_annotation(m_compute, comp_ann);
    b.method_set_runtime_param_annotations(
        m_compute,
        vec![vec![inner_ann], vec![], vec![inner_ann], vec![]],
    );

    let s_fallback = b.intern_string("fallback");
    let f32_imm = Imm(i64::from(1.25f32.to_bits() as i32));
    let f64_imm = Imm(6.5f64.to_bits() as i64);
    // num_vregs = 4 (v0..v3), num_args = 4 (a0=v4: i32, a1=v5: any/Tagged, a2=v6: String, a3=v7: f64).
    let compute_insns = vec![
        /* 0  */ StaticBytecode::LdaStr(s_greeting.entity_id()),
        /* 1  */ StaticBytecode::StaObj(Reg(0)),
        /* 2  */ StaticBytecode::InitobjShort(m_ctor.entity_id(), Reg(0), Reg(0)),
        /* 3  */ StaticBytecode::StaObj(Reg(1)),
        /* 4  */ StaticBytecode::LdaObj(Reg(5)),
        /* 5  */ StaticBytecode::StobjObj(Reg(1), f_tagged.entity_id()),
        /* 6  */ StaticBytecode::EtsLdobjNameObj(Reg(1), f_label.entity_id()),
        /* 7  */ StaticBytecode::Checkcast(std_str.entity_id()),
        /* 8  */ StaticBytecode::LdaConst(Reg(2), lit_hetero.entity_id()),
        /* 9  */ StaticBytecode::LdaType(app_cls.entity_id()),
        /* 10 */ StaticBytecode::LdstaticObj(ext_console_out.entity_id()),
        /* 11 */ StaticBytecode::Fldai(f32_imm),
        /* 12 */ StaticBytecode::FmoviWide(Reg(3), f64_imm),
        /* 13 */ StaticBytecode::CallVirtShort(m_app_run.entity_id(), Reg(1), Reg(0)),
        /* 14 */ StaticBytecode::LdaObj(Reg(6)),
        /* 15 */ StaticBytecode::CallAccShort(ext_console_log.entity_id(), Reg(0), Imm(0)),
        /* 16 */ StaticBytecode::LdaObj(Reg(6)),
        /* 17 */ StaticBytecode::ReturnObj,
        // Typed catch handler (`std.core.Exception`, insns 18..20):
        /* 18 */
        StaticBytecode::LdaStr(s_fallback.entity_id()),
        /* 19 */ StaticBytecode::ReturnObj,
        // Catch-all handler (insns 20..22):
        /* 20 */ StaticBytecode::LdaObj(Reg(0)),
        /* 21 */ StaticBytecode::ReturnObj,
    ];
    b.method_set_body(m_compute, 4, 4, &compute_insns)
        .expect("encode ETSGLOBAL.compute");
    b.method_add_try_block(
        m_compute,
        StaticTryDef {
            start_insn: 0,
            end_insn: 16,
            catches: vec![
                StaticCatchDef {
                    type_class: Some(std_err),
                    handler_insn: 18,
                    end_insn: 20,
                },
                StaticCatchDef {
                    type_class: None,
                    handler_insn: 20,
                    end_insn: 22,
                },
            ],
        },
    );

    let p_n = b.intern_string("count");
    let p_any = b.intern_string("payload");
    let p_msg = b.intern_string("msg");
    let p_scale = b.intern_string("scale");
    let loc_widget = b.intern_string("widget");
    let loc_widget_ty = b.intern_string("Lcom/example/AppWidget;");
    let src_code = b.intern_string("export function compute() {}");
    b.method_set_debug_info(
        m_compute,
        StaticMethodDebugDef {
            line_start: 10,
            source_file: Some(sf_str),
            source_code: Some(src_code),
            param_names: vec![p_n, p_any, p_msg, p_scale],
            lines: vec![(2, 12), (13, 18), (18, 25)],
            columns: vec![(0, 4), (13, 8)],
            locals: vec![StaticDebugLocalDef {
                reg: 1,
                name: loc_widget,
                type_name: loc_widget_ty,
                type_signature: None,
                start_insn: 3,
                end_insn: 17,
            }],
        },
    );

    b.finalize().expect("finalize static .abc")
}

#[test]
fn static_abc_builder_decodes_summarizes_and_disassembles_across_v0006_and_v0107() {
    let variants = [
        ExportVariant {
            version: Version::new(0, 0, 0, 6),
            with_metadata: false,
        },
        ExportVariant {
            version: Version::new(0, 1, 0, 7),
            with_metadata: false,
        },
        ExportVariant {
            version: Version::new(0, 1, 0, 7),
            with_metadata: true,
        },
    ];

    for variant in variants {
        let bytes = build_comprehensive_static_abc(variant);
        assert!(
            validate_checksum(&bytes),
            "Adler-32 valid for {:?}",
            variant.version
        );
        assert_eq!(file_type(&bytes), FileType::Static);

        // Export table (`CompareMUtf8ToMUtf8`-sorted) & unpadded 11-byte metadata (`"ets-meta-v7"`) inspection.
        let exported = inspect_exported_classes(&bytes).expect("inspect_exported_classes");
        assert_eq!(
            exported,
            vec![
                "Lcom/example/AppWidget;".to_owned(),
                "Lcom/example/ETSGLOBAL;".to_owned(),
            ]
        );
        let meta = inspect_export_metadata(&bytes).expect("inspect_export_metadata");
        if variant.with_metadata {
            assert_eq!(meta.as_deref(), Some(b"ets-meta-v7".as_slice()));
        } else {
            assert_eq!(meta, None);
        }

        // `inspect_summary` parity for `verify = false` and `verify = true`.
        let sum_fast = inspect_summary(&bytes, false).expect("inspect_summary(false)");
        let sum_ver = inspect_summary(&bytes, true).expect("inspect_summary(true)");
        assert_eq!(sum_fast.file_type, FileType::Static);
        assert_eq!(sum_fast.dialect(), Some(Dialect::Static));
        assert_eq!(sum_fast.version, variant.version);
        assert_eq!(sum_fast.classes, sum_ver.classes);
        assert_eq!(sum_fast.external_classes, sum_ver.external_classes);
        assert_eq!(sum_fast.methods, sum_ver.methods);
        assert_eq!(sum_fast.fields, sum_ver.fields);
        assert_eq!(sum_fast.literal_arrays, sum_ver.literal_arrays);
        let ver = sum_ver.verify.expect("verify summary present");
        assert_eq!(ver.methods_checked, 5);
        assert!(ver.instructions_decoded >= 30);

        // Eager `decode`, `decode_lazy`, and `decode_arc` parity.
        let file = decode(&bytes).expect("eager decode");
        let lazy_file = decode_lazy(Arc::from(bytes.as_slice())).expect("lazy decode");
        let arc_file = decode_arc(Arc::from(bytes.as_slice())).expect("arc eager decode");

        assert_eq!(file.version, variant.version);
        assert_eq!(file.file_type, FileType::Static);
        assert_eq!(file.dialect(), Some(Dialect::Static));

        // `encode(&static_file)` succeeds for `0.0.0.6` and `0.1.0.7` (`#137`),
        // while legacy `0.0.0.5` remains rejected with `UnsupportedOutputVersion`.
        let reencoded = encode(&file).expect("static encode succeeds for 0.0.0.6/0.1.0.7");
        assert!(validate_checksum(&reencoded));
        let mut v0005 = file.clone();
        v0005.version = Version::new(0, 0, 0, 5);
        assert!(matches!(
            encode(&v0005),
            Err(Error::UnsupportedOutputVersion(v)) if v == Version::new(0, 0, 0, 5)
        ));

        // Verify region-only external class `Lstd/core/Console;` was discovered and attached
        // with its `is_external: true` `OUT` field and `log` method!
        let console_sid = file.strings.get("Lstd/core/Console;").expect("Console sid");
        let console_cls = file.classes.get(&console_sid).expect("Console class");
        assert!(console_cls.is_external);
        assert_eq!(console_cls.fields.len(), 1);
        assert!(console_cls.fields[0].is_external);
        assert_eq!(
            file.strings.resolve(console_cls.fields[0].name),
            Some("OUT")
        );
        assert!(
            console_cls.fields[0]
                .access_flags
                .contains(AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::FINAL)
        );
        assert_eq!(console_cls.methods.len(), 1);
        assert!(console_cls.methods[0].is_external);
        assert_eq!(
            file.strings.resolve(console_cls.methods[0].name),
            Some("log")
        );

        // Verify `AppWidget` record metadata, swapped `Tagged` field, and `<ctor>`/`<cctor>`.
        let app_sid = file
            .strings
            .get("Lcom/example/AppWidget;")
            .expect("AppWidget sid");
        let app_cls = file.classes.get(&app_sid).expect("AppWidget class");
        assert!(!app_cls.is_external);
        assert_eq!(app_cls.source_lang, SourceLang::ArkTs);
        assert_eq!(
            app_cls.source_file.and_then(|s| file.strings.resolve(s)),
            Some("entry/src/main/ets/AppWidget.ets")
        );
        assert_eq!(
            app_cls.super_class.and_then(|s| file.strings.resolve(s)),
            Some("Lcom/example/BaseWidget;")
        );
        assert_eq!(app_cls.interfaces.len(), 1);
        assert_eq!(
            file.strings.resolve(app_cls.interfaces[0]),
            Some("Lcom/example/Runnable;")
        );
        assert_eq!(app_cls.annotations.runtime.len(), 1);
        let any_field = app_cls
            .fields
            .iter()
            .find(|f| file.strings.resolve(f.name) == Some("anyPayload"))
            .expect("anyPayload field");
        assert_eq!(any_field.field_type, Type::Tagged);

        // Verify `ETSGLOBAL` fields, native/synthetic method flags, and `compute` body!
        let global_sid = file
            .strings
            .get("Lcom/example/ETSGLOBAL;")
            .expect("ETSGLOBAL sid");
        let global_cls = file.classes.get(&global_sid).expect("ETSGLOBAL class");
        let find_field = |name: &str| {
            global_cls
                .fields
                .iter()
                .find(|f| file.strings.resolve(f.name) == Some(name))
                .unwrap_or_else(|| panic!("missing ETSGLOBAL field {name}"))
        };
        assert_eq!(
            find_field("negCount").initial_value,
            Some(FieldValue::I32(-123_456))
        );
        assert_eq!(
            find_field("bigTimestamp").initial_value,
            Some(FieldValue::I64(-9_123_456_789_012_345_678))
        );
        assert_eq!(
            find_field("bitMask64").initial_value,
            Some(FieldValue::I64(0xfedc_ba98_7654_3210u64 as i64))
        );
        assert_eq!(
            find_field("ratio32").initial_value,
            Some(FieldValue::F32(2.5))
        );
        assert_eq!(
            find_field("pi64").initial_value,
            Some(FieldValue::F64(3.1415925))
        );
        assert!(matches!(
            find_field("greeting").initial_value,
            Some(FieldValue::String(sid)) if file.strings.resolve(sid) == Some("hello static arkts 1.2")
        ));
        assert!(matches!(
            find_field("presetInts").initial_value,
            Some(FieldValue::LiteralArrayRef { index, .. })
                if file.literal_arrays[index.index()].values
                    == vec![LiteralValue::ArrayI32(vec![10, -20, 30])]
        ));
        assert_eq!(
            find_field("moduleRecordIdx").initial_value,
            Some(FieldValue::I32(7))
        );

        let native_m = global_cls
            .methods
            .iter()
            .find(|m| file.strings.resolve(m.name) == Some("aniBridgeInit"))
            .expect("aniBridgeInit");
        assert_eq!(native_m.function_kind, FunctionKind::None);
        assert!(
            native_m
                .access_flags
                .contains(AccessFlags::NATIVE | AccessFlags::SYNTHETIC)
        );

        let compute_m = global_cls
            .methods
            .iter()
            .find(|m| file.strings.resolve(m.name) == Some("compute"))
            .expect("compute method");
        let str_sid = file
            .strings
            .get(STATIC_ETS_STRING_CLASS_DESCRIPTOR)
            .expect("String sid");
        assert_eq!(compute_m.return_type, Some(Type::Reference(str_sid)));
        assert_eq!(
            compute_m.arg_types,
            vec![Type::I32, Type::Tagged, Type::Reference(str_sid), Type::F64,]
        );

        // Verify debug info parameter signatures (`I`, `A` for Tagged, `Lstd/core/String;`, `D`),
        // line numbers, columns, and local variable table!
        let dbg = compute_m.debug.as_ref().expect("compute debug");
        let param_sigs: Vec<(&str, &str)> = dbg
            .params
            .iter()
            .map(|p| {
                (
                    file.strings.resolve(p.name).unwrap_or(""),
                    file.strings.resolve(p.signature).unwrap_or(""),
                )
            })
            .collect();
        assert_eq!(
            param_sigs,
            vec![
                ("count", "I"),
                ("payload", "A"),
                ("msg", "Lstd/core/String;"),
                ("scale", "D"),
            ]
        );
        assert_eq!(dbg.line_table[0].line, 10);
        assert_eq!(dbg.local_vars.len(), 1);
        assert_eq!(file.strings.resolve(dbg.local_vars[0].name), Some("widget"));

        // Verify eager vs lazy `MethodBody` storage & all 5 `StaticEntityKind` resolutions!
        let body = compute_m.body.as_ref().expect("compute body");
        assert!(
            body.bytecodes().is_empty(),
            "dynamic bytecodes() stays empty on Static"
        );
        assert_eq!(body.insn_count(), 22);
        assert_eq!(body.static_bytecodes().len(), 22);
        assert!(matches!(
            body.code,
            MethodCode::Static(ref sc) if matches!(sc.storage, StaticCodeStorage::Decoded(_))
        ));

        let lazy_compute = lazy_file.classes[&global_sid]
            .methods
            .iter()
            .find(|m| lazy_file.strings.resolve(m.name) == Some("compute"))
            .unwrap();
        let lazy_body = lazy_compute.body.as_ref().unwrap();
        assert!(matches!(
            lazy_body.code,
            MethodCode::Static(ref sc) if matches!(sc.storage, StaticCodeStorage::Span(_))
        ));
        assert_eq!(lazy_body.insn_count(), 22);
        assert_eq!(
            lazy_body.static_bytecodes().as_ref(),
            body.static_bytecodes().as_ref()
        );

        let ents: &StaticMethodEntities = body.static_entities().expect("static entities");
        assert!(!ents.is_empty());
        // Check that all 5 `StaticEntityKind` domains resolved in `ents`:
        let mut saw_string = false;
        let mut saw_type = false;
        let mut saw_method = false;
        let mut saw_ext_method = false;
        let mut saw_field = false;
        let mut saw_ext_field = false;
        let mut saw_lit = false;
        let all_methods: Vec<_> = file.all_methods().collect();
        let all_fields: Vec<_> = file.all_fields().collect();
        for ((kind, _raw), eref) in ents.iter() {
            match (kind, eref) {
                (StaticEntityKind::StringId, StaticEntityRef::String { id, .. }) => {
                    if file.strings.resolve(*id) == Some("hello static arkts 1.2") {
                        saw_string = true;
                    }
                }
                (StaticEntityKind::TypeId, StaticEntityRef::Type { descriptor, .. }) => {
                    if file.strings.resolve(*descriptor) == Some("Lcom/example/AppWidget;") {
                        saw_type = true;
                    }
                }
                (StaticEntityKind::MethodId, StaticEntityRef::Method(midx)) => {
                    saw_method = true;
                    let (_, m) = all_methods[midx.index()];
                    if m.is_external {
                        saw_ext_method = true;
                    }
                }
                (StaticEntityKind::FieldId, StaticEntityRef::Field(fidx)) => {
                    saw_field = true;
                    let (_, f) = all_fields[fidx.index()];
                    if f.is_external {
                        saw_ext_field = true;
                    }
                }
                (StaticEntityKind::LiteralarrayId, StaticEntityRef::LiteralArray(lidx)) => {
                    saw_lit = true;
                    let vals = &file.literal_arrays[lidx.index()].values;
                    assert!(vals.contains(&LiteralValue::BigInt(9_007_199_254_740_993)));
                    assert!(
                        vals.iter()
                            .any(|v| matches!(v, LiteralValue::AsyncMethod(_)))
                    );
                }
                _ => {}
            }
        }
        assert!(
            saw_string
                && saw_type
                && saw_method
                && saw_ext_method
                && saw_field
                && saw_ext_field
                && saw_lit,
            "expected all 5 static entity domains (including external MethodIdx/FieldIdx) resolved"
        );

        // Verify annotation literal-array payload & nested annotation decoded cleanly.
        assert!(
            app_cls.annotations.runtime[0]
                .elements
                .iter()
                .any(|e| matches!(e.value, AnnotationValue::LiteralArray(_)))
        );

        // Verify `TryBlock` + typed `CatchBlock` (`Lstd/core/Exception;`) + `.catchall`.
        assert_eq!(body.try_blocks.len(), 1);
        assert_eq!(body.try_blocks[0].catches.len(), 2);
        assert_eq!(
            body.try_blocks[0].catches[0]
                .type_class
                .and_then(|s| file.strings.resolve(s)),
            Some("Lstd/core/Exception;")
        );
        assert_eq!(body.try_blocks[0].catches[1].type_class, None);

        // Verify static `pandasm::emit_file` output & bit-exact parity across eager/lazy/arc!
        let pa_eager = pandasm::emit_file(&file, "static_test.abc");
        let pa_lazy = pandasm::emit_file(&lazy_file, "static_test.abc");
        let pa_arc = pandasm::emit_file(&arc_file, "static_test.abc");
        assert_eq!(pa_eager, pa_lazy);
        assert_eq!(pa_eager, pa_arc);

        let pa = String::from_utf8(pa_eager).expect("UTF-8 pandasm");
        assert!(
            pa.contains(".language eTS\n"),
            "missing .language eTS:\n{pa}"
        );
        assert!(
            pa.contains(".array array_0"),
            "missing .array section:\n{pa}"
        );
        assert!(
            pa.contains(
                ".record com.example.Runnable <ets.abstract, ets.interface, access.record=public>"
            ),
            "missing interface record header:\n{pa}"
        );
        assert!(
            pa.contains(".record com.example.AppWidget <final, ets.implements=com.example.Runnable, ets.extends=com.example.BaseWidget, access.record=public, ets.annotation.class=arkui.annotations.Track, "),
            "missing AppWidget record header:\n{pa}"
        );
        assert!(
            pa.contains("com.example.AppWidget._cctor_() <cctor, static, access.function=public>"),
            "missing _cctor_ rename:\n{pa}"
        );
        assert!(
            pa.contains("com.example.AppWidget._ctor_(com.example.AppWidget a0, std.core.String a1) <ctor, access.function=public>"),
            "missing _ctor_ rename & receiver param:\n{pa}"
        );
        // `id_shift` call argument trimming: `Object.<ctor>` takes 1 arg (`this = a0`), NOT trailing `v0`!
        assert!(
            pa.contains("call.short std.core.Object._ctor_:(std.core.Object), a0\n"),
            "expected trimmed 1-arg call.short without trailing v0:\n{pa}"
        );
        // Typed `.catch` + `.catchall` (including end-of-method label `handler_end_label_0_1:`):
        assert!(
            pa.contains("handler_end_label_0_1:\n"),
            "missing defined end-of-method handler label:\n{pa}"
        );
        assert!(
            pa.contains(".catch std.core.Exception, try_begin_label_0, try_end_label_0, handler_begin_label_0_0, handler_end_label_0_0"),
            "missing typed .catch directive:\n{pa}"
        );
        assert!(
            pa.contains(".catchall try_begin_label_0, try_end_label_0, handler_end_label_0_0, handler_end_label_0_1"),
            "missing .catchall directive:\n{pa}"
        );
    }
}

#[test]
fn strict_vs_forensic_recovery_and_cycle_guards_run_within_256_kib_stack() {
    let handle = std::thread::Builder::new()
        .name("static-abc-256k-gate".into())
        .stack_size(256 * 1024)
        .spawn(|| {
            // 1. Builder cycle guards reject cyclic nested annotations & cyclic literal arrays
            //    iteratively with zero call-stack recursion.
            let mut cyc_b = StaticAbcBuilder::new();
            let ann_cls = cyc_b.add_external_class("Ltest/Ann;");
            let k = cyc_b.intern_string("self");
            let a0 = cyc_b.add_annotation(ann_cls, Vec::new());
            let a1 = cyc_b.add_annotation(
                ann_cls,
                vec![StaticAnnotationElem {
                    name: k,
                    value: StaticAnnotationValue::Annotation(a0),
                }],
            );
            cyc_b.annotation_add_element(
                a0,
                StaticAnnotationElem {
                    name: k,
                    value: StaticAnnotationValue::Annotation(a1),
                },
            );
            assert!(matches!(
                cyc_b.finalize(),
                Err(Error::Malformed {
                    field: "nested annotation",
                    ..
                })
            ));

            let mut cyc_lit = StaticAbcBuilder::new();
            let l0 = cyc_lit.add_literal_array(Vec::new());
            let l1 = cyc_lit.add_literal_array(vec![StaticLiteralElem::LiteralArray(l0)]);
            cyc_lit.literal_array_push(l0, StaticLiteralElem::LiteralArray(l1));
            assert!(matches!(
                cyc_lit.finalize(),
                Err(Error::Malformed {
                    field: "literal_array",
                    ..
                })
            ));

            // 2. Construct a static container with:
            //    - unknown raw `SourceLang` (`99`) on a class,
            //    - one corrupt method body (`[0xf0]` unassigned opcode),
            //    - one method referencing an out-of-bounds `MethodId(999)`, and
            //    - one healthy method body (`ldai 77; return`),
            //    plus a corrupted Adler-32 checksum!
            let mut b = StaticAbcBuilder::new();
            let cls = b.add_class("Lcom/example/ForensicTarget;", AccessFlags::PUBLIC);
            b.class_set_raw_source_lang(cls, Some(99));
            let proto_i32 = b.add_proto(StaticType::I32, &[]);

            let m_good = b.add_method(cls, "healthy", proto_i32, AccessFlags::PUBLIC | AccessFlags::STATIC);
            b.method_set_body(
                m_good,
                0,
                0,
                &[static_insn::Ldai::new(Imm(77)), StaticBytecode::Return],
            )
            .unwrap();

            let m_bad_isa = b.add_method(
                cls,
                "corruptIsa",
                proto_i32,
                AccessFlags::PUBLIC | AccessFlags::STATIC,
            );
            b.method_set_raw_body(m_bad_isa, 1, 0, vec![0xf0]);

            let m_bad_ent = b.add_method(
                cls,
                "danglingEntity",
                proto_i32,
                AccessFlags::PUBLIC | AccessFlags::STATIC,
            );
            b.method_set_body(
                m_bad_ent,
                1,
                0,
                &[
                    StaticBytecode::CallShort(EntityId(999), Reg(0), Reg(0)),
                    StaticBytecode::Return,
                ],
            )
            .unwrap();

            let mut bytes = b.finalize().unwrap();
            // Corrupt Adler-32 checksum in header `bytes[8..12]`.
            bytes[8] ^= 0xff;
            assert!(!validate_checksum(&bytes));

            // Strict mode rejects immediately.
            assert!(decode(&bytes).is_err());

            // Forensic mode recovers the class, degrades the two broken bodies to `None` with
            // structured diagnostics, and preserves the healthy static method intact!
            let (forensic, forensic_diags) = decode_with_options(
                Arc::from(bytes.as_slice()),
                &DecodeOptions {
                    mode: DecodeMode::Forensic,
                    lazy_code: false,
                },
            )
            .expect("Forensic decode recovers");
            assert_eq!(forensic.dialect(), Some(Dialect::Static));
            assert!(
                forensic_diags.len() >= 4,
                "expected checksum + source_lang + bytecode + entity diagnostics, got: {forensic_diags:?}",
            );

            let cls_sid = forensic
                .strings
                .get("Lcom/example/ForensicTarget;")
                .expect("ForensicTarget sid");
            let dec_cls = &forensic.classes[&cls_sid];
            let good = dec_cls
                .methods
                .iter()
                .find(|m| forensic.strings.resolve(m.name) == Some("healthy"))
                .expect("healthy method");
            assert_eq!(good.body.as_ref().unwrap().static_bytecodes().len(), 2);

            let bad_isa = dec_cls
                .methods
                .iter()
                .find(|m| forensic.strings.resolve(m.name) == Some("corruptIsa"))
                .expect("corruptIsa method");
            assert!(bad_isa.body.is_none());

            let bad_ent = dec_cls
                .methods
                .iter()
                .find(|m| forensic.strings.resolve(m.name) == Some("danglingEntity"))
                .expect("danglingEntity method");
            assert!(bad_ent.body.is_none());

            // Also exercise a 2,000-deep chain of nested static literal arrays on the 256 KiB stack!
            let mut deep_b = StaticAbcBuilder::new();
            let mut prev = deep_b.add_typed_literal_array(StaticTypedArray::I32(vec![1, 2, 3]));
            for _ in 0..512 {
                prev = deep_b.add_literal_array(vec![StaticLiteralElem::LiteralArray(prev)]);
            }
            let d_cls = deep_b.add_class("Lcom/example/DeepLit;", AccessFlags::PUBLIC);
            let d_arr_cls = deep_b.add_external_class("[I");
            deep_b.add_field(
                d_cls,
                "deep",
                StaticType::Reference(d_arr_cls),
                AccessFlags::PUBLIC | AccessFlags::STATIC,
                Some(StaticFieldInit::LiteralArray(prev)),
            );
            let deep_bytes = deep_b.finalize().expect("finalize 512-deep literal array");
            let deep_file = decode(&deep_bytes).expect("decode 512-deep literal array on 256K stack");
            let deep_pa = pandasm::emit_file(&deep_file, "deep.abc");
            assert!(!deep_pa.is_empty());
        })
        .expect("spawn 256 KiB thread");

    handle.join().expect("256 KiB stack thread panicked");
}

#[test]
fn v0107_unaligned_3byte_metadata_roundtrips_verbatim_and_corrupt_header_has_zero_60b_fallback() {
    let mut b = StaticAbcBuilder::new(); // 0.1.0.7 (`72B`)
    let std_str = b.add_external_class(STATIC_ETS_STRING_CLASS_DESCRIPTOR);
    let cls = b.add_class("Lcom/example/ETSGLOBAL;", AccessFlags::PUBLIC);
    let sf = b.intern_string("main.ets");
    b.class_set_source_file(cls, sf);
    b.add_exported_class(cls);
    // Arbitrary 3-byte unaligned metadata blob (`MetadataItem::Alignment() == 1`).
    b.set_export_metadata(b"xyz".to_vec());

    let lit = b.add_typed_literal_array(StaticTypedArray::I32(vec![7, 8, 9]));
    let proto = b.add_proto(StaticType::Reference(std_str), &[]);
    let s_hi = b.intern_string("unaligned-meta-ok");
    let m = b.add_method(
        cls,
        "main",
        proto,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m,
        1,
        0,
        &[
            StaticBytecode::LdaConst(Reg(0), lit.entity_id()),
            StaticBytecode::LdaStr(s_hi.entity_id()),
            StaticBytecode::ReturnObj,
        ],
    )
    .expect("encode main");
    b.method_set_debug_info(
        m,
        StaticMethodDebugDef {
            line_start: 1,
            lines: vec![(1, 2)],
            ..StaticMethodDebugDef::default()
        },
    );

    let bytes = b.build().expect("build 0.1.0.7 with 3-byte metadata");
    assert!(validate_checksum(&bytes));
    assert_eq!(file_type(&bytes), FileType::Static);

    // Header layout check:
    // `export_raw_size` (`bytes[40..44]`) = `8 + 4 * 1 + 3 = 15` (`15 % 4 == 3`!).
    // `lnp_idx_off` (`bytes[52..56]`), `literalarray_idx_off` (`bytes[60..64]`), and
    // `index_section_off` (`bytes[68..72]`) are all unaligned (`% 4 == 3`)!
    let export_raw_size = u32::from_le_bytes(bytes[40..44].try_into().unwrap());
    let lnp_idx_off = u32::from_le_bytes(bytes[52..56].try_into().unwrap());
    let lit_idx_off = u32::from_le_bytes(bytes[60..64].try_into().unwrap());
    let idx_sec_off = u32::from_le_bytes(bytes[68..72].try_into().unwrap());
    assert_eq!(export_raw_size, 15);
    assert_eq!(lnp_idx_off % 4, 3);
    assert_eq!(lit_idx_off % 4, 3);
    assert_eq!(idx_sec_off % 4, 3);

    // Exact 3-byte metadata round-trips with zero trailing padding!
    assert_eq!(
        inspect_export_metadata(&bytes).expect("inspect_export_metadata"),
        Some(b"xyz".to_vec())
    );
    assert_eq!(
        inspect_exported_classes(&bytes).expect("inspect_exported_classes"),
        vec!["Lcom/example/ETSGLOBAL;".to_owned()]
    );

    let sum = inspect_summary(&bytes, true).expect("inspect_summary(true) on unaligned 0.1.0.7");
    assert_eq!(sum.literal_arrays, 1);
    assert_eq!(sum.debug_infos, 1);

    let dec = decode(&bytes).expect("decode unaligned 0.1.0.7");
    let lazy = decode_lazy(Arc::from(bytes.as_slice())).expect("decode_lazy unaligned 0.1.0.7");
    let cls_sid = dec.strings.get("Lcom/example/ETSGLOBAL;").unwrap();
    let body = dec.classes[&cls_sid].methods[0].body.as_ref().unwrap();
    assert!(body.code.is_static());
    assert_eq!(body.code.insn_count(), 3);
    assert!(body.code.decode_cow().is_empty());
    assert_eq!(body.code.static_bytecodes().len(), 3);
    assert!(body.code.clone().into_vec().is_empty());
    assert_eq!(body.code.clone().into_static_vec().len(), 3);
    assert_eq!(
        pandasm::emit_file(&dec, "unaligned.abc"),
        pandasm::emit_file(&lazy, "unaligned.abc")
    );

    // Corrupting the `0.1.0.7` export header (`flag = 2`, or invalid `meta_len = 2`
    // leaving 5 bytes for `u32` export class offsets) MUST fail static header validation
    // directly (`FileType::Invalid` / `Error::Open`) with ZERO fallback to 60B dynamic!
    let export_off = u32::from_le_bytes(bytes[44..48].try_into().unwrap()) as usize;
    let mut bad_flag = bytes.clone();
    bad_flag[export_off..export_off + 4].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(file_type(&bad_flag), FileType::Invalid);
    assert!(matches!(decode(&bad_flag), Err(Error::Open(_))));
    assert!(matches!(
        inspect_summary(&bad_flag, false),
        Err(Error::Open(_))
    ));

    let mut bad_meta_len = bytes;
    bad_meta_len[export_off + 4..export_off + 8].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(file_type(&bad_meta_len), FileType::Invalid);
    assert!(matches!(decode(&bad_meta_len), Err(Error::Open(_))));
}

#[test]
fn v0005_reports_static_file_type_and_rejects_decode_and_summary_below_min_version() {
    let v5_bytes = build_comprehensive_static_abc(ExportVariant {
        version: Version::new(0, 0, 0, 5),
        with_metadata: false,
    });
    assert!(validate_checksum(&v5_bytes));
    assert_eq!(file_type(&v5_bytes), FileType::Static);
    assert!(Dialect::is_static_version(Version::new(0, 0, 0, 5)));

    let expected = Err(Error::StaticVersionBelowMinimum {
        found: Version::new(0, 0, 0, 5),
        minimum: Version::new(0, 0, 0, 6),
    });
    assert_eq!(decode(&v5_bytes).map(|_| ()), expected);
    assert_eq!(
        decode_lazy(Arc::from(v5_bytes.as_slice())).map(|_| ()),
        expected
    );
    assert_eq!(
        decode_with_options(
            Arc::from(v5_bytes.as_slice()),
            &DecodeOptions {
                mode: DecodeMode::Forensic,
                lazy_code: false,
            },
        )
        .map(|_| ()),
        expected,
        "Forensic mode must also reject ambiguous 0.0.0.5 static ISA containers"
    );
    assert_eq!(inspect_summary(&v5_bytes, false).map(|_| ()), expected);
    assert_eq!(inspect_summary(&v5_bytes, true).map(|_| ()), expected);
    assert_eq!(inspect_exported_classes(&v5_bytes).map(|_| ()), expected);
    assert_eq!(inspect_export_metadata(&v5_bytes).map(|_| ()), expected);
}

#[test]
fn static_abc_builder_rejects_dynamic_only_javascript_and_typescript_source_langs() {
    for bad_lang in [SourceLang::JavaScript, SourceLang::TypeScript] {
        let mut cls_b = StaticAbcBuilder::new();
        let cls = cls_b.add_class("Lcom/example/BadLang;", AccessFlags::PUBLIC);
        cls_b.class_set_source_lang(cls, Some(bad_lang));
        assert_eq!(
            cls_b.build(),
            Err(Error::UnknownSourceLang(bad_lang as u8)),
            "class_set_source_lang({bad_lang:?}) must be rejected"
        );

        let mut mth_b = StaticAbcBuilder::new();
        let m_cls = mth_b.add_class("Lcom/example/BadMethodLang;", AccessFlags::PUBLIC);
        let proto = mth_b.add_proto(StaticType::Void, &[]);
        let mth = mth_b.add_method(m_cls, "f", proto, AccessFlags::PUBLIC | AccessFlags::STATIC);
        mth_b.method_set_source_lang(mth, Some(bad_lang));
        assert_eq!(
            mth_b.build(),
            Err(Error::UnknownSourceLang(bad_lang as u8)),
            "method_set_source_lang({bad_lang:?}) must be rejected"
        );
    }

    // `ArkTs`, `PandaAssembly`, and `EcmaScript` are accepted by both builder and decoder.
    for ok_lang in [
        SourceLang::ArkTs,
        SourceLang::PandaAssembly,
        SourceLang::EcmaScript,
    ] {
        let mut b = StaticAbcBuilder::new();
        let cls = b.add_class("Lcom/example/GoodLang;", AccessFlags::PUBLIC);
        b.class_set_source_lang(cls, Some(ok_lang));
        let proto = b.add_proto(StaticType::Void, &[]);
        let m = b.add_method(cls, "f", proto, AccessFlags::PUBLIC | AccessFlags::STATIC);
        b.method_set_source_lang(m, Some(ok_lang));
        b.method_set_body(m, 0, 0, &[StaticBytecode::ReturnVoid])
            .unwrap();
        let bytes = b.build().expect("valid static SourceLang builds");
        let file = decode(&bytes).expect("valid static SourceLang decodes");
        let sid = file.strings.get("Lcom/example/GoodLang;").unwrap();
        assert_eq!(file.classes[&sid].source_lang, ok_lang);
        assert_eq!(file.classes[&sid].methods[0].source_lang, ok_lang);
    }
}

#[test]
fn static_empty_h_annotation_array_and_ark_disasm_pandasm_parity() {
    let mut b = StaticAbcBuilder::new();
    let obj_cls = b.add_external_class("Lstd/core/Object;");
    let str_cls = b.add_external_class("Lstd/core/String;");
    let mod_ann_cls = b.add_external_class("Larkruntime/annotation/Module;");
    let async_ann_cls = b.add_external_class("Larkruntime/annotation/Async;");
    let int_ext = b.add_external_class("Lstd/core/Int;");
    // Register `MIN_VALUE` before `MAX_VALUE` in the builder, then reference
    // `MAX_VALUE` first in bytecode to verify `ark_disasm` first-seen external
    // field ordering!
    let f_min = b.add_external_field(
        int_ext,
        "MIN_VALUE",
        StaticType::I32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    let f_max = b.add_external_field(
        int_ext,
        "MAX_VALUE",
        StaticType::I32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );

    // Canonical ArkTS 1.2 union descriptors (including nested array-of-union).
    let union_opt = b.add_external_class("L{ULstd/core/Null;Lstd/core/String;};");
    let union_nested =
        b.add_external_class("{ULstd/core/String;[{ULstd/core/Int;Lstd/core/String;}}");

    let exported_cls_a = b.add_class("Ldemo/Alpha;", AccessFlags::PUBLIC);
    b.class_set_super(exported_cls_a, obj_cls);
    let exported_cls_b = b.add_class("Ldemo/Beta;", AccessFlags::PUBLIC);
    b.class_set_super(exported_cls_b, obj_cls);

    // 1. `ETSGLOBAL` with empty `'H'` (`StaticAnnotationValue::EmptyArray`) annotation
    //    plus `i8 = -128` (`0xffffff80`), omitted `i64`/`u16`/`f32` field initializers,
    //    and escaped strings (`\'`, `\?`, `\\`, `\n`, unescaped `"`).
    let ets_global = b.add_class(
        "Ldemo/ETSGLOBAL;",
        AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
    );
    b.class_set_super(ets_global, obj_cls);
    let k_exported = b.intern_string("exported");
    let empty_mod_ann = b.add_annotation(
        mod_ann_cls,
        vec![StaticAnnotationElem {
            name: k_exported,
            value: StaticAnnotationValue::EmptyArray,
        }],
    );
    b.class_add_annotation(ets_global, empty_mod_ann);

    b.add_field(
        ets_global,
        "MIN_BYTE",
        StaticType::I8,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::I32(-128)),
    );
    b.add_field(
        ets_global,
        "HIDDEN_I64",
        StaticType::I64,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::I64(-99)),
    );
    b.add_field(
        ets_global,
        "HIDDEN_U16",
        StaticType::U16,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::I32(0x41)),
    );
    let s_escaped = b.intern_string("'quote'\n\"raw\"?\\end");
    b.add_field(
        ets_global,
        "BANNER",
        StaticType::Reference(str_cls),
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::String(s_escaped)),
    );

    // 2. Namespace record with non-empty `'W'` (`RecordArray`) of 2 records.
    let ns_cls = b.add_class("Ldemo/Ns;", AccessFlags::PUBLIC | AccessFlags::ABSTRACT);
    b.class_set_super(ns_cls, obj_cls);
    let typed_mod_ann = b.add_annotation(
        mod_ann_cls,
        vec![StaticAnnotationElem {
            name: k_exported,
            value: StaticAnnotationValue::RecordArray(vec![exported_cls_a, exported_cls_b]),
        }],
    );
    b.class_add_annotation(ns_cls, typed_mod_ann);

    // 3. 11 literal arrays (`array_0`..`array_10`) to verify lexicographic `.array`
    //    ordering (`array_0`, `array_1`, `array_10`, `array_2`, ...) and `%g` `f64` print.
    for i in 0..10 {
        b.add_typed_literal_array(StaticTypedArray::I32(vec![i]));
    }
    let lit_10 = b.add_typed_literal_array(StaticTypedArray::F64(vec![2.0, 2e11, 2.222224]));

    // 4. Static helper (`pairs(i32) -> i32`), 0-arg static caller (`num_vregs=0, num_args=0`,
    //    verifying `call.acc.short <static> ..., v0, 0x0`), and annotated instance method!
    let p_i32_to_i32 = b.add_proto(StaticType::I32, &[StaticType::I32]);
    let m_pairs = b.add_method(
        ets_global,
        "pairs",
        p_i32_to_i32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m_pairs,
        0,
        1,
        &[StaticBytecode::Lda(Reg(0)), StaticBytecode::Return],
    )
    .unwrap();
    // Static methods carry annotations in `.abc` model, but `ark_disasm` omits
    // `ets.annotation.*` on static `.function` headers.
    b.method_add_annotation(m_pairs, empty_mod_ann);

    let p_union = b.add_proto(
        StaticType::Reference(union_opt),
        &[StaticType::Reference(union_nested)],
    );
    let m_inst = b.add_method(exported_cls_a, "work", p_union, AccessFlags::PUBLIC);
    let k_val = b.intern_string("value");
    let inst_ann = b.add_annotation(
        async_ann_cls,
        vec![StaticAnnotationElem {
            name: k_val,
            value: StaticAnnotationValue::Method(m_pairs),
        }],
    );
    b.method_add_annotation(m_inst, inst_ann);
    b.method_set_body(
        m_inst,
        1,
        2,
        &[
            StaticBytecode::MovNull(Reg(0)),
            StaticBytecode::LdaObj(Reg(0)),
            StaticBytecode::ReturnObj,
        ],
    )
    .unwrap();

    let p_void = b.add_proto(StaticType::Void, &[]);
    let m_zero = b.add_method(
        ets_global,
        "zeroArgCaller",
        p_void,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m_zero,
        0,
        0,
        &[
            StaticBytecode::Ldstatic(f_max.entity_id()),
            StaticBytecode::CallAccShort(m_pairs.entity_id(), Reg(0), Imm(0)),
            StaticBytecode::Ldstatic(f_min.entity_id()),
            StaticBytecode::Fldai(Imm(i64::from(2.0f32.to_bits() as i32))),
            StaticBytecode::LdaConst(Reg(0), lit_10.entity_id()),
            StaticBytecode::LdaStr(s_escaped.entity_id()),
            StaticBytecode::ReturnVoid,
        ],
    )
    .unwrap();

    let bytes = b.finalize().expect("finalize static parity fixture");
    inspect_summary(&bytes, true).expect("inspect_summary accepts static empty 'H' array");
    let file = decode(&bytes).expect("decode accepts static empty 'H' array");
    let lazy_file =
        decode_lazy(Arc::from(bytes.as_slice())).expect("decode_lazy accepts static empty 'H'");

    let global_sid = file.strings.get("Ldemo/ETSGLOBAL;").unwrap();
    assert_eq!(
        file.classes[&global_sid].annotations.compile_time[0].elements[0].value,
        AnnotationValue::Array {
            tag: b'H',
            values: Vec::new(),
        }
    );

    let pa_bytes = pandasm::emit_file(&file, "demo.abc");
    assert_eq!(pa_bytes, pandasm::emit_file(&lazy_file, "demo.abc"));
    let pa = String::from_utf8(pa_bytes).expect("UTF-8 pandasm");

    assert!(
        !pa.contains("# ===================="),
        "static pandasm must not emit dynamic section banners:\n{pa}"
    );
    // Lexicographic `.array` key order: `array_10` comes between `array_1` and `array_2`.
    let pos_a1 = pa.find(".array array_1 i32").expect("array_1");
    let pos_a10 = pa
        .find(".array array_10 f64 3 { 2 2e+11 2.22222 }")
        .expect("array_10 g6 formatting");
    let pos_a2 = pa.find(".array array_2 i32").expect("array_2");
    assert!(
        pos_a1 < pos_a10 && pos_a10 < pos_a2,
        "expected lexicographic .array ordering:\n{pa}"
    );
    // Empty `'H'` array omits `ets.annotation.element.array.component.type`.
    assert!(
        pa.contains("ets.annotation.class=arkruntime.annotation.Module, ets.annotation.id=id_")
            && pa.contains(
                "ets.annotation.element.name=exported, ets.annotation.element.type=array, ets.annotation.element.value=>"
            ),
        "expected empty 'H' annotation formatting without component.type:\n{pa}"
    );
    // Typed `'W'` `RecordArray` emits `component.type=record` and one `value=` per item.
    assert!(
        pa.contains("ets.annotation.element.type=array, ets.annotation.element.array.component.type=record, ets.annotation.element.value=demo.Alpha, ets.annotation.element.value=demo.Beta>"),
        "expected multi-element RecordArray formatting:\n{pa}"
    );
    // Field value filter & string escaping:
    assert!(
        pa.contains("\ti8 MIN_BYTE = 0xffffff80 <static, access.field=public>\n")
            && pa.contains("\ti64 HIDDEN_I64 <static, access.field=public>\n")
            && pa.contains("\tu16 HIDDEN_U16 <static, access.field=public>\n")
            && pa.contains(
                "\tstd.core.String BANNER = \"\\'quote\\'\\n\"raw\"\\?\\\\end\" <static, access.field=public>\n"
            ),
        "unexpected field value / string escape formatting:\n{pa}"
    );
    // External field first-seen instruction walk order (`MAX_VALUE` before `MIN_VALUE`):
    let pos_fmax = pa
        .find("i32 MAX_VALUE <static, external")
        .expect("MAX_VALUE");
    let pos_fmin = pa
        .find("i32 MIN_VALUE <static, external")
        .expect("MIN_VALUE");
    assert!(
        pos_fmax < pos_fmin,
        "expected first-seen external field order:\n{pa}"
    );
    // Union return/arg types + instance method annotation + static method annotation omission:
    assert!(
        pa.contains(".function {Ustd.core.Null,std.core.String} demo.Alpha.work(demo.Alpha a0, {Ustd.core.String,{Ustd.core.Int,std.core.String}[]} a1) <access.function=public, ets.annotation.type=class, ets.annotation.class=arkruntime.annotation.Async, ")
            && pa.contains("ets.annotation.element.type=method, ets.annotation.element.value=<static> demo.ETSGLOBAL.pairs:(i32)>"),
        "expected union demangling and instance method annotation:\n{pa}"
    );
    assert!(
        pa.contains(
            ".function i32 demo.ETSGLOBAL.pairs(i32 a0) <static, access.function=public> {"
        ),
        "static function header must omit ets.annotation.* matching ark_disasm:\n{pa}"
    );
    // `<static>` modifier, `v0` register when `num_vregs == 0 && num_args == 0`, and hex `fldai`:
    assert!(
        pa.contains("\tcall.acc.short <static> demo.ETSGLOBAL.pairs:(i32), v0, 0x0\n")
            && pa.contains("\tfldai 0x40000000\n")
            && pa.contains("\tlda.str \"\\'quote\\'\\n\"raw\"\\?\\\\end\"\n"),
        "expected <static> call.acc.short v0, hex fldai, and escaped lda.str:\n{pa}"
    );

    // Mutate the `'H'` (`0x48`) empty array's ULEB128 `count` byte from `0` to `1`
    // and recalculate Adler-32: `decode`, `decode_lazy`, and `inspect_summary` must
    // reject non-zero `'H'` array counts with `Error::Malformed`!
    let mut corrupted = bytes.clone();
    // Locate `[name_off(4)][val_off(4)][0x48]` for the 1-element `'H'` annotation.
    let mut patched = false;
    for pos in 72..corrupted.len().saturating_sub(13) {
        let count_u16 = u16::from_le_bytes([corrupted[pos + 2], corrupted[pos + 3]]);
        if count_u16 == 1 && corrupted[pos + 12] == b'H' {
            let val_off = u32::from_le_bytes([
                corrupted[pos + 8],
                corrupted[pos + 9],
                corrupted[pos + 10],
                corrupted[pos + 11],
            ]) as usize;
            if val_off < corrupted.len() && corrupted[val_off] == 0 {
                corrupted[val_off] = 1;
                patched = true;
                break;
            }
        }
    }
    assert!(
        patched,
        "failed to locate empty 'H' annotation item in static .abc"
    );
    // Recompute Adler-32 over `corrupted[12..]` into `corrupted[8..12]`.
    let adler = {
        const MOD_ADLER: u32 = 65_521;
        let (mut a, mut b_sum) = (1u32, 0u32);
        for &byte in &corrupted[12..] {
            a = (a + u32::from(byte)) % MOD_ADLER;
            b_sum = (b_sum + a) % MOD_ADLER;
        }
        (b_sum << 16) | a
    };
    corrupted[8..12].copy_from_slice(&adler.to_le_bytes());

    assert!(matches!(
        decode(&corrupted),
        Err(Error::Malformed {
            field: "annotation array element tag",
            ..
        })
    ));
    assert!(matches!(
        decode_lazy(Arc::from(corrupted.as_slice())),
        Err(Error::Malformed {
            field: "annotation array element tag",
            ..
        })
    ));
    assert!(matches!(
        inspect_summary(&corrupted, true),
        Err(Error::Malformed {
            field: "annotation array element tag",
            ..
        })
    ));
}

#[test]
fn deeply_nested_static_union_descriptors_demangle_within_256_kib_stack() {
    let handle = std::thread::Builder::new()
        .name("static-union-256k".into())
        .stack_size(256 * 1024)
        .spawn(|| {
            let depth = 512usize;
            let mut desc = String::with_capacity(depth * 10 + 32);
            for _ in 0..depth {
                desc.push_str("[{ULa/B;");
            }
            desc.push_str("Lc/D;");
            for _ in 0..depth {
                desc.push('}');
            }
            let mut b = StaticAbcBuilder::new();
            let deep_u = b.add_external_class(&desc);
            let cls = b.add_class("Ldemo/DeepUnion;", AccessFlags::PUBLIC);
            let proto = b.add_proto(StaticType::Reference(deep_u), &[]);
            let m = b.add_method(cls, "f", proto, AccessFlags::PUBLIC | AccessFlags::STATIC);
            b.method_set_body(
                m,
                1,
                0,
                &[
                    StaticBytecode::MovNull(Reg(0)),
                    StaticBytecode::LdaObj(Reg(0)),
                    StaticBytecode::ReturnObj,
                ],
            )
            .unwrap();
            let bytes = b.finalize().expect("finalize deep union");
            let file = decode(&bytes).expect("decode deep union");
            let pa = String::from_utf8(pandasm::emit_file(&file, "deep_union.abc")).unwrap();
            assert!(pa.contains("{Ua.B,{Ua.B,") && pa.contains(",c.D}[]"));
        })
        .expect("spawn 256k thread");
    handle
        .join()
        .expect("256 KiB union demangle thread panicked");
}
