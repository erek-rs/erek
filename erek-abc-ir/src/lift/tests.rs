//! Unit tests for the top-level `erek_abc_ir::lift` orchestration pipeline:
//! arena capacity shrinking, `O(1)` `StringId → Sym` memoization (including
//! lone surrogates), parallel vs. sequential structural equivalence on `256 KiB`
//! worker stacks, deterministic lowest-method error selection, and `decode_lazy`
//! `MethodSpan` parity.

use std::collections::HashMap;
use std::sync::Arc;

use erek_abc::builder::CatchBlockDef;
use erek_abc::isa::{
    Bytecode, EncodedCode, EntityId, EntityKind, Imm, Label, Reg, encode as encode_bytecodes,
};
use erek_abc::model::{
    Annotation as FileAnnotation, AnnotationElem, AnnotationValue, Annotations, ColumnEntry,
    ES_MODULE_RECORD_DESCRIPTOR, ES_SCOPE_NAMES_RECORD_DESCRIPTOR, LineEntry, LocalVarInfo,
    MODULE_RECORD_IDX_FIELD, MODULE_REQUEST_PHASE_FIELD, MethodDebugInfo, ModuleData, ModuleRecord,
    ModuleRequestPhase, ParamInfo, SCOPE_NAMES_FIELD,
};
use erek_abc::{
    AccessFlags, Builder, CatchBlock, EntityRef, Field, FieldValue, File, FileType,
    FunctionKind as FileFunctionKind, LiteralArray, LiteralArrayIdx, LiteralValue, Method,
    MethodBody, MethodCode, MethodEntities, MethodIdx, SourceLang as FileSourceLang, StringPool,
    TryBlock, Type, Version, decode, decode_lazy,
};
use erek_ir::modules_structurally_eq;

use super::{
    LiftError, LiftOptions, Lifter, lift_file, lift_file_forced_parallel, lift_file_with_options,
    lift_lossless, lift_lossless_forced_parallel,
};

#[test]
fn lift_file_shrinks_arena_and_per_function_capacities() {
    let mut b = Builder::new();
    b.set_api(12, "");
    let cls = b.add_global_class();
    let proto = b.create_proto(Type::Void, &[]);
    for idx in 0..8 {
        let EncodedCode {
            code: insns,
            inst_offsets: offsets,
        } = encode_bytecodes(&[
            Bytecode::Lda(Reg(0)),
            Bytecode::Throw,
            Bytecode::Sta(Reg(1)),
            Bytecode::Lda(Reg(1)),
            Bytecode::Return,
        ])
        .unwrap();
        let code = b.create_code(&insns, 2, 3);
        b.code_add_try_block(
            code,
            offsets[0],
            offsets[2] - offsets[0],
            &[CatchBlockDef {
                type_class: None,
                handler_pc: offsets[2],
                code_size: insns.len() as u32 - offsets[2],
            }],
        );
        let m = b.class_add_method(
            cls,
            &format!("f{idx}"),
            proto,
            AccessFlags::STATIC,
            &[],
            0,
            0,
        );
        b.method_set_code(m, code);
    }
    let file = decode(&b.finalize().unwrap()).unwrap();
    let m = lift_file(&file).unwrap();
    assert!(erek_ir::verify_module(&m).errors.is_empty());

    assert_eq!(m.classes.capacity(), m.classes.len());
    assert_eq!(m.module_records.capacity(), m.module_records.len());
    assert_eq!(m.functions.capacity(), m.functions.len());
    assert_eq!(m.blocks.capacity(), m.blocks.len());
    assert_eq!(m.insts.capacity(), m.insts.len());
    assert_eq!(m.values.capacity(), m.values.len());
    assert_eq!(m.imports.capacity(), m.imports.len());
    assert_eq!(m.exports.capacity(), m.exports.len());
    assert_eq!(m.module_requests.capacity(), m.module_requests.len());

    for c in &m.classes {
        assert_eq!(c.interfaces.capacity(), c.interfaces.len());
        assert_eq!(c.fields.capacity(), c.fields.len());
        assert_eq!(c.methods.capacity(), c.methods.len());
        assert_eq!(c.annotations.capacity(), c.annotations.len());
    }
    for rec in &m.module_records {
        if let Some(es) = rec.as_esm() {
            assert_eq!(es.imports.capacity(), es.imports.len());
            assert_eq!(es.exports.capacity(), es.exports.len());
            assert_eq!(es.module_requests.capacity(), es.module_requests.len());
        }
    }
    for f in &m.functions {
        assert_eq!(f.params.capacity(), f.params.len());
        assert_eq!(f.frame_init_consts.capacity(), f.frame_init_consts.len());
        assert_eq!(f.blocks.capacity(), f.blocks.len());
        assert_eq!(f.try_regions.capacity(), f.try_regions.len());
        assert_eq!(f.annotations.capacity(), f.annotations.len());
        for r in &f.try_regions {
            assert_eq!(r.protected.capacity(), r.protected.len());
            assert_eq!(r.catches.capacity(), r.catches.len());
        }
        if let Some(dbg) = &f.debug {
            assert_eq!(dbg.line_table.capacity(), dbg.line_table.len());
            assert_eq!(dbg.column_table.capacity(), dbg.column_table.len());
            assert_eq!(dbg.local_names.capacity(), dbg.local_names.len());
            assert_eq!(dbg.param_names.capacity(), dbg.param_names.len());
        }
    }
    for blk in &m.blocks {
        assert_eq!(blk.insts.capacity(), blk.insts.len());
        assert_eq!(blk.preds.capacity(), blk.preds.len());
    }
}

#[test]
fn sid_to_sym_memo_preserves_lone_surrogates_and_rejects_dangling_ids() {
    let mut strings = StringPool::new();
    let utf8_sid = strings.get_or_intern("alpha");
    let fffd_sid = strings.get_or_intern("\u{FFFD}\u{FFFD}\u{FFFD}");
    let hi_sid = strings.intern_mutf8(&[0xED, 0xA0, 0xB4]);
    let lo_sid = strings.intern_mutf8(&[0xED, 0xBC, 0x86]);

    let mut other = StringPool::new();
    for i in 0..8 {
        other.get_or_intern(format!("pad_{i}"));
    }
    let dangling = other.get_or_intern("dangling");

    let file = File {
        version: Version::new(12, 0, 6, 0),
        checksum: 0,
        size: 0,
        file_type: FileType::Dynamic,
        strings,
        classes: Default::default(),
        literal_arrays: Vec::new(),
        literal_array_header_offsets: Vec::new(),
    };
    let mut lf = Lifter::new(&file);
    assert_eq!(lf.sid_to_sym, vec![u32::MAX; 4]);

    let s_hi = lf.sym_of_file_sid(hi_sid).unwrap();
    let s_fffd = lf.sym_of_file_sid(fffd_sid).unwrap();
    let s_lo = lf.sym_of_file_sid(lo_sid).unwrap();
    let s_utf8 = lf.sym_of_file_sid(utf8_sid).unwrap();
    assert_eq!(lf.sym_of_file_sid(dangling), None);

    // Cached O(1) hits return identical symbols even after dropping SymbolTable index.
    lf.module.sym.drop_index();
    assert_eq!(lf.sym_of_file_sid(hi_sid), Some(s_hi));
    assert_eq!(lf.sym_of_file_sid(fffd_sid), Some(s_fffd));
    assert_eq!(lf.sym_of_file_sid(lo_sid), Some(s_lo));
    assert_eq!(lf.sym_of_file_sid(utf8_sid), Some(s_utf8));
    assert!(
        !lf.module.sym.has_index(),
        "O(1) sid_to_sym hit must not touch SymbolTable"
    );

    assert_ne!(s_hi, s_fffd);
    assert_ne!(s_hi, s_lo);
    assert_eq!(lf.module.sym.raw_mutf8(s_hi), Some(&[0xED, 0xA0, 0xB4][..]));
    assert_eq!(lf.module.sym.raw_mutf8(s_lo), Some(&[0xED, 0xBC, 0x86][..]));
    assert_eq!(
        lf.module.sym.as_str(s_fffd),
        Some("\u{FFFD}\u{FFFD}\u{FFFD}")
    );
}

/// Build a rich multi-class synthetic `File` exercising every global-table
/// side effect across method boundaries:
/// - Shared & nested literal arrays (`PlainArray` and `BufferRef`, shared
///   between methods in different classes)
/// - Foreign catch `type_class` descriptors & foreign annotations (including
///   foreign `L_ESCallTypeAnnotation;` shifting `this` to `params[1]`)
/// - Annotation `LiteralArray` with a failing element (`Const::Null` degrade)
/// - Lone-surrogate MUTF-8 strings + colliding lossless `U+FFFD` strings
/// - `--merge-abc` `EsModule` + `scopeNames` AND legacy `0.0.0.2` module-var
///   opcodes (both matched slots and fallback `Sym.0` patches)
/// - Shared `Arc<str>` debug `source_code`, local var foreign `Type::Reference`,
///   and a body-less `is_external` native declaration.
fn build_rich_parallel_fixture() -> File {
    let mut s = StringPool::new();
    let cls_a_desc = s.get_or_intern("Lpkg/Alpha;");
    let cls_b_desc = s.get_or_intern("Lpkg/Beta;");
    let cls_c_desc = s.get_or_intern("Lpkg/NativeDecl;");

    let mod_field = s.get_or_intern(MODULE_RECORD_IDX_FIELD);
    let phase_field = s.get_or_intern(MODULE_REQUEST_PHASE_FIELD);
    let scope_field = s.get_or_intern(SCOPE_NAMES_FIELD);

    let req_dep = s.get_or_intern("./dep");
    let imp_local = s.get_or_intern("impVal");
    let exp_local = s.get_or_intern("expVal");
    let scope_str = s.get_or_intern("lexScope0");

    // Strings intentionally NOT referenced in Pass 1 / Pass 2a so Pass 2b
    // interns them for the first time across different worker threads!
    let foreign_exc_1 = s.get_or_intern("Lforeign/CustomError;");
    let foreign_exc_2 = s.get_or_intern("Lforeign/IoError;");
    let foreign_call_ann = s.get_or_intern("L_ESCallTypeAnnotation;");
    let call_type_key = s.get_or_intern("callType");
    let foreign_tag_ann = s.get_or_intern("Lforeign/TagAnn;");
    let tag_elem_key = s.get_or_intern("payload");
    let foreign_local_ty = s.get_or_intern("Lforeign/LocalWidget;");
    let lone_hi = s.intern_mutf8(&[0xED, 0xA0, 0x81]);
    let lone_lo = s.intern_mutf8(&[0xED, 0xBF, 0xBF]);
    let fffd_str = s.get_or_intern("\u{FFFD}\u{FFFD}\u{FFFD}");
    let lit_str_0 = s.get_or_intern("shared_lit_zero");
    let lit_str_1 = s.get_or_intern("nested_lit_one");
    let unmapped_modvar = s.get_or_intern("unmapped_legacy_mod_sym");
    let src_file_a = s.get_or_intern("alpha.ts");
    let src_file_b = s.get_or_intern("beta.ts");
    let shared_src_code = s.get_or_intern("export function run(x) { return x + 1; }\n");
    let param_x = s.get_or_intern("x");
    let local_tmp = s.get_or_intern("tmpWidget");

    let m_a0_name = s.get_or_intern("a0_first_lit_and_catch");
    let m_a1_name = s.get_or_intern("a1_calltype_this_and_lone");
    let m_a2_name = s.get_or_intern("a2_esm_slots");
    let m_b0_name = s.get_or_intern("b0_reuses_shared_lit_and_catch");
    let m_b1_name = s.get_or_intern("b1_legacy_modvar_fallback_and_homeobj");
    let m_c0_name = s.get_or_intern("c0_external_native");

    let mut other_pool = StringPool::new();
    for i in 0..64 {
        other_pool.get_or_intern(format!("pad_{i}"));
    }
    let ghost_sid = other_pool.get_or_intern("ghost");

    // Literal arrays:
    // [0] scopeNames for Alpha (resolved in Pass 2a)
    // [1] nested child array `[lit_str_1, lone_lo]`
    // [2] shared parent array `[lit_str_0, LiteralArray(1), LiteralBufferIndex(1), Method(0)]`
    let lit_arrays = vec![
        LiteralArray::new(vec![LiteralValue::String(scope_str)]),
        LiteralArray::new(vec![
            LiteralValue::String(lit_str_1),
            LiteralValue::String(lone_lo),
        ]),
        LiteralArray::new(vec![
            LiteralValue::String(lit_str_0),
            LiteralValue::LiteralArray(LiteralArrayIdx(1)),
            LiteralValue::LiteralBufferIndex(LiteralArrayIdx(1)),
            LiteralValue::Method(MethodIdx(0)),
        ]),
    ];

    // Method A0: references shared literal array 2, foreign catch `foreign_exc_1`,
    // shared debug `source_code`, and foreign local var type `foreign_local_ty`.
    let m_a0 = Method {
        name: m_a0_name,
        offset: 0x100,
        access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
        function_kind: FileFunctionKind::Function,
        source_lang: FileSourceLang::TypeScript,
        is_external: false,
        return_type: None,
        arg_types: Vec::new(),
        body: Some(MethodBody {
            num_vregs: 2,
            num_args: 3,
            code: MethodCode::Decoded(vec![
                Bytecode::Createarraywithbuffer(Imm(0), EntityId(0)), // 0 (try)
                Bytecode::Sta(Reg(0)),                                // 1
                Bytecode::Add2(Imm(0), Reg(0)),                       // 2 (may_throw)
                Bytecode::Return,                                     // 3
                Bytecode::Sta(Reg(1)),                                // 4 (catch)
                Bytecode::Lda(Reg(1)),                                // 5
                Bytecode::Return,                                     // 6
            ]),
            entities: HashMap::from([(
                (EntityKind::LiteralarrayId, 0),
                EntityRef::LiteralArray(LiteralArrayIdx(2)),
            )])
            .into(),
            try_blocks: vec![TryBlock {
                start: 0,
                len: 4,
                catches: vec![CatchBlock {
                    type_class: Some(foreign_exc_1),
                    handler: 4,
                    len: 3,
                }],
            }],
            ic_size: None,
        }),
        annotations: Default::default(),
        param_annotations: Default::default(),
        debug: Some(MethodDebugInfo {
            source_file: Some(src_file_a),
            source_code: Some(shared_src_code),
            line_table: vec![LineEntry { index: 0, line: 10 }],
            column_table: vec![ColumnEntry {
                index: 0,
                column: 4,
            }],
            local_vars: vec![LocalVarInfo {
                name: local_tmp,
                type_name: foreign_local_ty,
                type_signature: foreign_local_ty,
                reg_number: 0,
                start: 0,
                end: 3,
            }],
            params: vec![ParamInfo {
                name: param_x,
                signature: foreign_local_ty,
            }],
        }),
    };

    // Method A1: carries foreign `L_ESCallTypeAnnotation;` (`callType = 0b1001` ->
    // `this` at `params[1]`), foreign `TagAnn` with partial-failing `LiteralArray`,
    // lone-surrogate `LdaStr`, and `Ldthis`.
    let m_a1 = Method {
        name: m_a1_name,
        offset: 0x200,
        access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
        function_kind: FileFunctionKind::Function,
        source_lang: FileSourceLang::TypeScript,
        is_external: false,
        return_type: None,
        arg_types: Vec::new(),
        body: Some(MethodBody {
            num_vregs: 2,
            num_args: 2,
            code: MethodCode::Decoded(vec![
                Bytecode::Ldthis,               // 0 -> params[1] via callType 0b1001
                Bytecode::Sta(Reg(0)),          // 1
                Bytecode::LdaStr(EntityId(0)),  // 2 -> lone_hi
                Bytecode::Sta(Reg(1)),          // 3
                Bytecode::LdaStr(EntityId(1)),  // 4 -> fffd_str
                Bytecode::Add2(Imm(0), Reg(0)), // 5
                Bytecode::Add2(Imm(1), Reg(1)), // 6
                Bytecode::Return,               // 7
            ]),
            entities: HashMap::from([
                ((EntityKind::StringId, 0), EntityRef::string(lone_hi)),
                ((EntityKind::StringId, 1), EntityRef::string(fffd_str)),
            ])
            .into(),
            try_blocks: Vec::new(),
            ic_size: None,
        }),
        annotations: Annotations {
            compile_time: vec![
                FileAnnotation {
                    class_descriptor: foreign_call_ann,
                    elements: vec![AnnotationElem {
                        name: call_type_key,
                        value: AnnotationValue::U32(0b1001),
                    }],
                },
                FileAnnotation {
                    class_descriptor: foreign_tag_ann,
                    elements: vec![AnnotationElem {
                        name: tag_elem_key,
                        value: AnnotationValue::LiteralArray(vec![
                            LiteralValue::LiteralArray(LiteralArrayIdx(1)),
                            LiteralValue::String(ghost_sid), // degrades to Const::Null
                        ]),
                    }],
                },
            ],
            ..Default::default()
        },
        param_annotations: Default::default(),
        debug: Some(MethodDebugInfo {
            source_file: Some(src_file_a),
            source_code: Some(shared_src_code),
            line_table: vec![LineEntry { index: 0, line: 20 }],
            column_table: Vec::new(),
            local_vars: Vec::new(),
            params: Vec::new(),
        }),
    };

    // Method A2: resolves legacy `0.0.0.2` module-var strings against Alpha's `--merge-abc` EsModule.
    let m_a2 = Method {
        name: m_a2_name,
        offset: 0x300,
        access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
        function_kind: FileFunctionKind::Function,
        source_lang: FileSourceLang::TypeScript,
        is_external: false,
        return_type: None,
        arg_types: Vec::new(),
        body: Some(MethodBody {
            num_vregs: 1,
            num_args: 3,
            code: MethodCode::Decoded(vec![
                Bytecode::DeprecatedLdmodulevar(EntityId(0), Imm(0)),
                Bytecode::DeprecatedStmodulevar(EntityId(1)),
                Bytecode::DeprecatedGetmodulenamespace(EntityId(2)),
                Bytecode::Return,
            ]),
            entities: HashMap::from([
                ((EntityKind::StringId, 0), EntityRef::string(imp_local)),
                ((EntityKind::StringId, 1), EntityRef::string(exp_local)),
                ((EntityKind::StringId, 2), EntityRef::string(req_dep)),
            ])
            .into(),
            try_blocks: Vec::new(),
            ic_size: None,
        }),
        annotations: Default::default(),
        param_annotations: Default::default(),
        debug: None,
    };

    // Method B0 (in Beta, which has NO EsModule!): reuses shared literal array 2,
    // reuses `foreign_exc_1`, introduces `foreign_exc_2`, and shares `shared_src_code`.
    let m_b0 = Method {
        name: m_b0_name,
        offset: 0x400,
        access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
        function_kind: FileFunctionKind::Function,
        source_lang: FileSourceLang::EcmaScript,
        is_external: false,
        return_type: None,
        arg_types: Vec::new(),
        body: Some(MethodBody {
            num_vregs: 2,
            num_args: 3,
            code: MethodCode::Decoded(vec![
                Bytecode::Createarraywithbuffer(Imm(0), EntityId(0)), // 0 (try: non-throwing block)
                Bytecode::Jnez(Label(3)),                             // 1
                Bytecode::Callarg0(Imm(0)),                           // 2 (try: throwing block)
                Bytecode::Return,                                     // 3
                Bytecode::Return,                                     // 4 (catch 1)
                Bytecode::Returnundefined,                            // 5 (catch 2)
            ]),
            entities: HashMap::from([(
                (EntityKind::LiteralarrayId, 0),
                EntityRef::LiteralArray(LiteralArrayIdx(2)),
            )])
            .into(),
            try_blocks: vec![TryBlock {
                start: 0,
                len: 3,
                catches: vec![
                    CatchBlock {
                        type_class: Some(foreign_exc_1),
                        handler: 4,
                        len: 1,
                    },
                    CatchBlock {
                        type_class: Some(foreign_exc_2),
                        handler: 5,
                        len: 1,
                    },
                ],
            }],
            ic_size: None,
        }),
        annotations: Default::default(),
        param_annotations: Default::default(),
        debug: Some(MethodDebugInfo {
            source_file: Some(src_file_b),
            source_code: Some(shared_src_code),
            line_table: vec![LineEntry { index: 0, line: 5 }],
            column_table: Vec::new(),
            local_vars: Vec::new(),
            params: Vec::new(),
        }),
    };

    // Method B1 (in Beta, NO EsModule): exercises `DeprecatedLdmodulevar` /
    // `DeprecatedStmodulevar` / `DeprecatedGetmodulenamespace` fallback onto a
    // newly interned method-local symbol (`legacy_modvar_patches`) + `DeprecatedLdhomeobject`!
    let m_b1 = Method {
        name: m_b1_name,
        offset: 0x500,
        access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
        function_kind: FileFunctionKind::Function,
        source_lang: FileSourceLang::EcmaScript,
        is_external: false,
        return_type: None,
        arg_types: Vec::new(),
        body: Some(MethodBody {
            num_vregs: 1,
            num_args: 3,
            code: MethodCode::Decoded(vec![
                Bytecode::DeprecatedLdhomeobject,
                Bytecode::Sta(Reg(0)),
                Bytecode::DeprecatedLdmodulevar(EntityId(0), Imm(0)),
                Bytecode::DeprecatedStmodulevar(EntityId(0)),
                Bytecode::DeprecatedGetmodulenamespace(EntityId(0)),
                Bytecode::Add2(Imm(0), Reg(0)),
                Bytecode::Return,
            ]),
            entities: HashMap::from([(
                (EntityKind::StringId, 0),
                EntityRef::string(unmapped_modvar),
            )])
            .into(),
            try_blocks: Vec::new(),
            ic_size: None,
        }),
        annotations: Default::default(),
        param_annotations: Default::default(),
        debug: None,
    };

    // Method C0: body-less external declaration with foreign Reference param type.
    let m_c0 = Method {
        name: m_c0_name,
        offset: 0x600,
        access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
        function_kind: FileFunctionKind::None,
        source_lang: FileSourceLang::ArkTs,
        is_external: true,
        return_type: Some(Type::I32),
        arg_types: vec![Type::Reference(foreign_local_ty), Type::F64],
        body: None,
        annotations: Default::default(),
        param_annotations: Default::default(),
        debug: None,
    };

    let cls_a = erek_abc::Class {
        descriptor: cls_a_desc,
        name: cls_a_desc,
        access_flags: AccessFlags::PUBLIC,
        source_lang: FileSourceLang::TypeScript,
        source_file: Some(src_file_a),
        is_external: false,
        super_class: None,
        interfaces: Vec::new(),
        methods: vec![m_a0, m_a1, m_a2],
        fields: vec![
            Field {
                name: mod_field,
                offset: 0,
                field_type: Type::U32,
                access_flags: AccessFlags::STATIC,
                is_external: false,
                initial_value: Some(FieldValue::ModuleData(ModuleData {
                    source_offset: 0,
                    requests: vec![req_dep],
                    records: vec![
                        ModuleRecord::RegularImport {
                            local_name: imp_local,
                            import_name: imp_local,
                            module_request_idx: 0,
                        },
                        ModuleRecord::LocalExport {
                            local_name: exp_local,
                            export_name: exp_local,
                        },
                    ],
                })),
                annotations: Default::default(),
            },
            Field {
                name: phase_field,
                offset: 4,
                field_type: Type::U32,
                access_flags: AccessFlags::STATIC,
                is_external: false,
                initial_value: Some(FieldValue::ModuleRequestPhase(ModuleRequestPhase {
                    source_offset: 0,
                    flags: vec![1],
                })),
                annotations: Default::default(),
            },
            Field {
                name: scope_field,
                offset: 8,
                field_type: Type::U32,
                access_flags: AccessFlags::STATIC,
                is_external: false,
                initial_value: Some(FieldValue::literal_array_ref(LiteralArrayIdx(0))),
                annotations: Default::default(),
            },
        ],
        annotations: Default::default(),
    };

    let cls_b = erek_abc::Class {
        descriptor: cls_b_desc,
        name: cls_b_desc,
        access_flags: AccessFlags::PUBLIC,
        source_lang: FileSourceLang::EcmaScript,
        source_file: Some(src_file_b),
        is_external: false,
        super_class: None,
        interfaces: Vec::new(),
        methods: vec![m_b0, m_b1],
        fields: Vec::new(),
        annotations: Default::default(),
    };

    let cls_c = erek_abc::Class {
        descriptor: cls_c_desc,
        name: cls_c_desc,
        access_flags: AccessFlags::PUBLIC,
        source_lang: FileSourceLang::ArkTs,
        source_file: None,
        is_external: true,
        super_class: None,
        interfaces: Vec::new(),
        methods: vec![m_c0],
        fields: Vec::new(),
        annotations: Default::default(),
    };

    File {
        version: Version::new(12, 0, 6, 0),
        checksum: 0,
        size: 0,
        file_type: FileType::Dynamic,
        strings: s,
        classes: [
            (cls_a_desc, cls_a),
            (cls_b_desc, cls_b),
            (cls_c_desc, cls_c),
        ]
        .into_iter()
        .collect(),
        literal_arrays: lit_arrays,
        literal_array_header_offsets: Vec::new(),
    }
}

#[test]
fn forced_parallel_lifting_matches_sequential_across_thread_counts_on_256k_stacks() {
    let file = build_rich_parallel_fixture();
    let seq = lift_file_with_options(
        &file,
        &LiftOptions {
            retain_tail_capacity: false,
            parallel: false,
            ..LiftOptions::default()
        },
    )
    .expect("sequential lift succeeds");
    assert!(erek_ir::verify_module(&seq).errors.is_empty());

    for threads in [1usize, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .stack_size(256 * 1024)
            .build()
            .unwrap();
        let par = pool
            .install(|| lift_file_forced_parallel(&file, false))
            .expect("forced-parallel lift succeeds");
        assert!(erek_ir::verify_module(&par).errors.is_empty());
        assert_eq!(
            modules_structurally_eq(&seq, &par),
            Ok(()),
            "parallel lift with {threads} Rayon threads diverged from sequential"
        );
        assert_eq!(seq.consts.list_arena_len(), par.consts.list_arena_len());
        assert_eq!(
            seq.consts.property_arena_len(),
            par.consts.property_arena_len()
        );

        // Verify shared `Arc<str>` source_code deduplication survives Pass 2c merge!
        let sc_a0 = par.functions[0]
            .debug
            .as_ref()
            .and_then(|d| d.source_code.as_ref())
            .expect("a0 source_code");
        let sc_a1 = par.functions[1]
            .debug
            .as_ref()
            .and_then(|d| d.source_code.as_ref())
            .expect("a1 source_code");
        let sc_b0 = par.functions[3]
            .debug
            .as_ref()
            .and_then(|d| d.source_code.as_ref())
            .expect("b0 source_code");
        assert!(Arc::ptr_eq(sc_a0, sc_a1));
        assert!(Arc::ptr_eq(sc_a0, sc_b0));
    }
}

#[test]
fn forced_parallel_lifting_returns_lowest_method_error_deterministically() {
    let mut file = build_rich_parallel_fixture();
    // Inject distinct errors into methods 1 (`InvalidRegister`), 3 (`LiteralArrayOutOfRange`),
    // and 4 (`EmptyBytecode`) — both sequential and parallel MUST return Method 1's error!
    let classes: Vec<_> = file.classes.keys().copied().collect();
    let cls_a = file.classes.get_mut(&classes[0]).unwrap();
    cls_a.methods[1].body = Some(MethodBody {
        num_vregs: 1,
        num_args: 1,
        code: MethodCode::Decoded(vec![Bytecode::Lda(Reg(9)), Bytecode::Return]),
        entities: MethodEntities::new(),
        try_blocks: Vec::new(),
        ic_size: None,
    });
    let cls_b = file.classes.get_mut(&classes[1]).unwrap();
    cls_b.methods[0].body = Some(MethodBody {
        num_vregs: 0,
        num_args: 0,
        code: MethodCode::Decoded(vec![
            Bytecode::DeprecatedCreatearraywithbuffer(Imm(99)),
            Bytecode::Return,
        ]),
        entities: MethodEntities::new(),
        try_blocks: Vec::new(),
        ic_size: None,
    });
    cls_b.methods[1].body = Some(MethodBody {
        num_vregs: 0,
        num_args: 0,
        code: MethodCode::Decoded(Vec::new()),
        entities: MethodEntities::new(),
        try_blocks: Vec::new(),
        ic_size: None,
    });

    let seq_err = lift_file_with_options(
        &file,
        &LiftOptions {
            retain_tail_capacity: false,
            parallel: false,
            ..LiftOptions::default()
        },
    )
    .expect_err("sequential must fail on method 1");
    assert!(matches!(
        seq_err,
        LiftError::InvalidRegister {
            reg: 9,
            frame_limit: 2
        }
    ));

    for threads in [1usize, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .stack_size(256 * 1024)
            .build()
            .unwrap();
        let par_err = pool
            .install(|| lift_file_forced_parallel(&file, false))
            .expect_err("parallel must fail on lowest failing method");
        assert!(
            matches!(
                par_err,
                LiftError::InvalidRegister {
                    reg: 9,
                    frame_limit: 2
                }
            ),
            "threads={threads}: expected lowest-method InvalidRegister, got {par_err:?}"
        );
    }
}

#[test]
fn decode_lazy_method_spans_lift_identically_to_eager_decode() {
    let mut b = Builder::new();
    b.set_api(12, "");
    let g = b.add_global_class();
    let proto = b.create_proto(Type::Void, &[]);
    for idx in 0..6 {
        let insns = encode_bytecodes(&[
            Bytecode::Ldai(Imm(idx)),
            Bytecode::Add2(Imm(0), Reg(0)),
            Bytecode::Return,
        ])
        .unwrap()
        .code;
        b.class_add_method(
            g,
            &format!("fn_{idx}"),
            proto,
            AccessFlags::STATIC,
            &insns,
            0,
            3,
        );
    }
    let raw_abc: Arc<[u8]> = b.finalize().unwrap().into();
    let eager_file = decode(&raw_abc).unwrap();
    let lazy_file = decode_lazy(Arc::clone(&raw_abc)).unwrap();
    assert!(
        lazy_file
            .all_methods()
            .all(|(_, m)| matches!(m.body.as_ref().map(|b| &b.code), Some(MethodCode::Span(_))))
    );

    let m_eager = lift_file(&eager_file).unwrap();
    let m_lazy_seq = lift_file_with_options(
        &lazy_file,
        &LiftOptions {
            retain_tail_capacity: false,
            parallel: false,
            ..LiftOptions::default()
        },
    )
    .unwrap();
    let m_lazy_par = lift_file_forced_parallel(&lazy_file, false).unwrap();

    assert_eq!(modules_structurally_eq(&m_eager, &m_lazy_seq), Ok(()));
    assert_eq!(modules_structurally_eq(&m_eager, &m_lazy_par), Ok(()));
    assert_eq!(
        m_eager.consts.list_arena_len(),
        m_lazy_par.consts.list_arena_len()
    );
    assert_eq!(
        m_eager.consts.property_arena_len(),
        m_lazy_par.consts.property_arena_len()
    );
}

#[test]
fn legacy_module_slots_scope_names_and_local_vars_seq_vs_parallel_parity() {
    // Exercises `#103` pre-indexed tables across sequential and Rayon parallel paths:
    // 1. Standalone `_ESModuleRecord` + `_ESScopeNamesRecord` (including duplicate
    //    `source_file` field names where first-occurrence wins!).
    // 2. Class with `--merge-abc` `EsModule` shared across multiple methods (testing
    //    concurrent `OnceLock<Box<LegacyModuleSlotIndex>>` initialization + hits).
    // 3. Class with an EMPTY `--merge-abc` `EsModule` (`requests: [], records: []`)
    //    which MUST NOT fall back to standalone `_ESModuleRecord` slots!
    // 4. `debug.local_vars` with duplicate `(name, ty, scope)` entries AND same-`name`
    //    entries carrying distinct `scope` / `ty` (`O(L)` `HashSet` deduplication).
    let mut s = StringPool::new();
    let esm_rec_desc = s.get_or_intern(ES_MODULE_RECORD_DESCRIPTOR);
    let scope_rec_desc = s.get_or_intern(ES_SCOPE_NAMES_RECORD_DESCRIPTOR);
    let cls_standalone_desc = s.get_or_intern("Lpkg/UsesStandalone;");
    let cls_merged_desc = s.get_or_intern("Lpkg/UsesMerged;");
    let cls_empty_esm_desc = s.get_or_intern("Lpkg/UsesEmptyEsm;");

    let mod_field = s.get_or_intern(MODULE_RECORD_IDX_FIELD);
    let standalone_mod_field = s.get_or_intern("standalone.js");
    let sf_one = s.get_or_intern("standalone_one.ts");
    let sf_two = s.get_or_intern("standalone_two.ts");
    let scope_s0 = s.get_or_intern("scopeZero");
    let scope_s1 = s.get_or_intern("scopeOneShadow");
    let scope_s2 = s.get_or_intern("scopeTwo");

    let st_req = s.get_or_intern("./standalone_dep");
    let st_imp_local = s.get_or_intern("stImpLocal");
    let st_imp_pub = s.get_or_intern("stImpPub");
    let st_exp_local = s.get_or_intern("stExpLocal");
    let st_exp_pub = s.get_or_intern("stExpPub");

    let mg_req0 = s.get_or_intern("./mg0");
    let mg_req1 = s.get_or_intern("./mg1");
    let mg_ns1 = s.get_or_intern("mgNs1");
    let mg_imp0 = s.get_or_intern("mgImp0");
    let mg_collide = s.get_or_intern("mgCollide"); // imp0 import_name (0) AND imp1 local_name (1); exp0 export_name (0) AND exp1 local_name (1)
    let mg_other = s.get_or_intern("mgOther");
    let mg_exp0 = s.get_or_intern("mgExp0");

    let fn0 = s.get_or_intern("f0");
    let fn1 = s.get_or_intern("f1");
    let loc_x = s.get_or_intern("x");
    let i32_sig = s.get_or_intern("i32");
    let f64_sig = s.get_or_intern("f64");

    let lit_arrays = vec![
        LiteralArray::new(vec![LiteralValue::String(scope_s0)]),
        LiteralArray::new(vec![LiteralValue::String(scope_s1)]),
        LiteralArray::new(vec![LiteralValue::String(scope_s2)]),
    ];

    let esm_rec_cls = erek_abc::Class {
        descriptor: esm_rec_desc,
        name: esm_rec_desc,
        access_flags: AccessFlags::PUBLIC,
        source_lang: FileSourceLang::EcmaScript,
        source_file: None,
        is_external: false,
        super_class: None,
        interfaces: Vec::new(),
        methods: Vec::new(),
        fields: vec![Field {
            name: standalone_mod_field,
            offset: 0,
            field_type: Type::U32,
            access_flags: AccessFlags::STATIC,
            is_external: false,
            initial_value: Some(FieldValue::ModuleData(ModuleData {
                source_offset: 0,
                requests: vec![st_req],
                records: vec![
                    ModuleRecord::RegularImport {
                        local_name: st_imp_local,
                        import_name: st_imp_pub,
                        module_request_idx: 0,
                    },
                    ModuleRecord::LocalExport {
                        local_name: st_exp_local,
                        export_name: st_exp_pub,
                    },
                ],
            })),
            annotations: Default::default(),
        }],
        annotations: Default::default(),
    };

    // Standalone `_ESScopeNamesRecord` with duplicate `sf_one` field (`lit[0]` must beat `lit[1]`).
    let scope_rec_cls = erek_abc::Class {
        descriptor: scope_rec_desc,
        name: scope_rec_desc,
        access_flags: AccessFlags::PUBLIC,
        source_lang: FileSourceLang::EcmaScript,
        source_file: None,
        is_external: false,
        super_class: None,
        interfaces: Vec::new(),
        methods: Vec::new(),
        fields: vec![
            Field {
                name: sf_one,
                offset: 0,
                field_type: Type::U32,
                access_flags: AccessFlags::STATIC,
                is_external: false,
                initial_value: Some(FieldValue::literal_array_ref(LiteralArrayIdx(0))),
                annotations: Default::default(),
            },
            Field {
                name: sf_one,
                offset: 4,
                field_type: Type::U32,
                access_flags: AccessFlags::STATIC,
                is_external: false,
                initial_value: Some(FieldValue::literal_array_ref(LiteralArrayIdx(1))),
                annotations: Default::default(),
            },
            Field {
                name: sf_two,
                offset: 8,
                field_type: Type::U32,
                access_flags: AccessFlags::STATIC,
                is_external: false,
                initial_value: Some(FieldValue::literal_array_ref(LiteralArrayIdx(2))),
                annotations: Default::default(),
            },
        ],
        annotations: Default::default(),
    };

    // Method in `cls_standalone` resolving `stImpPub` (`import_name` fallback -> 0),
    // `stExpPub` (`export_name` fallback -> 0), `st_req` (0), standalone `sf_one` scope,
    // and deduplicating `debug.local_vars`.
    let m_st_0 = Method {
        name: fn0,
        offset: 0x100,
        access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
        function_kind: FileFunctionKind::Function,
        source_lang: FileSourceLang::TypeScript,
        is_external: false,
        return_type: None,
        arg_types: Vec::new(),
        body: Some(MethodBody {
            num_vregs: 1,
            num_args: 0,
            code: MethodCode::Decoded(vec![
                Bytecode::DeprecatedLdmodulevar(EntityId(0), Imm(0)), // 0
                Bytecode::DeprecatedStmodulevar(EntityId(1)),         // 1
                Bytecode::DeprecatedGetmodulenamespace(EntityId(2)),  // 2
                Bytecode::Return,                                     // 3
            ]),
            entities: HashMap::from([
                ((EntityKind::StringId, 0), EntityRef::string(st_imp_pub)),
                ((EntityKind::StringId, 1), EntityRef::string(st_exp_pub)),
                ((EntityKind::StringId, 2), EntityRef::string(st_req)),
            ])
            .into(),
            try_blocks: Vec::new(),
            ic_size: None,
        }),
        annotations: Default::default(),
        param_annotations: Default::default(),
        debug: Some(MethodDebugInfo {
            source_file: Some(sf_one),
            source_code: None,
            line_table: vec![LineEntry { index: 0, line: 1 }],
            column_table: Vec::new(),
            local_vars: vec![
                // [0] `x: i32` over `[0..1]`
                LocalVarInfo {
                    name: loc_x,
                    type_name: i32_sig,
                    type_signature: i32_sig,
                    reg_number: 0,
                    start: 0,
                    end: 1,
                },
                // [1] Exact duplicate of [0] -> deduplicated!
                LocalVarInfo {
                    name: loc_x,
                    type_name: i32_sig,
                    type_signature: i32_sig,
                    reg_number: 0,
                    start: 0,
                    end: 1,
                },
                // [2] Same name `x` & type `i32`, DIFFERENT scope `[2..3]` -> preserved!
                LocalVarInfo {
                    name: loc_x,
                    type_name: i32_sig,
                    type_signature: i32_sig,
                    reg_number: 0,
                    start: 2,
                    end: 3,
                },
                // [3] Same name `x` & scope `[0..1]`, DIFFERENT type `f64` -> preserved!
                LocalVarInfo {
                    name: loc_x,
                    type_name: f64_sig,
                    type_signature: f64_sig,
                    reg_number: 0,
                    start: 0,
                    end: 1,
                },
            ],
            params: Vec::new(),
        }),
    };

    let m_st_1 = Method {
        name: fn1,
        offset: 0x180,
        debug: Some(MethodDebugInfo {
            source_file: Some(sf_two),
            source_code: None,
            line_table: vec![LineEntry { index: 0, line: 2 }],
            column_table: Vec::new(),
            local_vars: Vec::new(),
            params: Vec::new(),
        }),
        ..m_st_0.clone()
    };

    let cls_standalone = erek_abc::Class {
        descriptor: cls_standalone_desc,
        name: cls_standalone_desc,
        access_flags: AccessFlags::PUBLIC,
        source_lang: FileSourceLang::TypeScript,
        source_file: Some(sf_one),
        is_external: false,
        super_class: None,
        interfaces: Vec::new(),
        methods: vec![m_st_0, m_st_1],
        fields: Vec::new(),
        annotations: Default::default(),
    };

    let make_merged_method = |name, off| Method {
        name,
        offset: off,
        access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
        function_kind: FileFunctionKind::Function,
        source_lang: FileSourceLang::EcmaScript,
        is_external: false,
        return_type: None,
        arg_types: Vec::new(),
        body: Some(MethodBody {
            num_vregs: 0,
            num_args: 0,
            code: MethodCode::Decoded(vec![
                Bytecode::DeprecatedLdmodulevar(EntityId(0), Imm(0)), // External `mgCollide` -> slot 1
                Bytecode::DeprecatedLdmodulevar(EntityId(0), Imm(1)), // Local `mgCollide` -> slot 1
                Bytecode::DeprecatedStmodulevar(EntityId(0)),         // Store `mgCollide` -> slot 1
                Bytecode::DeprecatedGetmodulenamespace(EntityId(1)),  // Namespace `mgNs1` -> slot 1
                Bytecode::Return,
            ]),
            entities: HashMap::from([
                ((EntityKind::StringId, 0), EntityRef::string(mg_collide)),
                ((EntityKind::StringId, 1), EntityRef::string(mg_ns1)),
            ])
            .into(),
            try_blocks: Vec::new(),
            ic_size: None,
        }),
        annotations: Default::default(),
        param_annotations: Default::default(),
        debug: None,
    };

    let cls_merged = erek_abc::Class {
        descriptor: cls_merged_desc,
        name: cls_merged_desc,
        access_flags: AccessFlags::PUBLIC,
        source_lang: FileSourceLang::EcmaScript,
        source_file: None,
        is_external: false,
        super_class: None,
        interfaces: Vec::new(),
        methods: vec![
            make_merged_method(fn0, 0x200),
            make_merged_method(fn1, 0x280),
        ],
        fields: vec![Field {
            name: mod_field,
            offset: 0,
            field_type: Type::U32,
            access_flags: AccessFlags::STATIC,
            is_external: false,
            initial_value: Some(FieldValue::ModuleData(ModuleData {
                source_offset: 0,
                requests: vec![mg_req0, mg_req1],
                records: vec![
                    ModuleRecord::RegularImport {
                        local_name: mg_imp0,
                        import_name: mg_collide,
                        module_request_idx: 0,
                    },
                    ModuleRecord::NamespaceImport {
                        local_name: mg_ns1,
                        module_request_idx: 1,
                    },
                    ModuleRecord::RegularImport {
                        local_name: mg_collide,
                        import_name: mg_other,
                        module_request_idx: 1,
                    },
                    ModuleRecord::LocalExport {
                        local_name: mg_exp0,
                        export_name: mg_collide,
                    },
                    ModuleRecord::LocalExport {
                        local_name: mg_collide,
                        export_name: mg_other,
                    },
                ],
            })),
            annotations: Default::default(),
        }],
        annotations: Default::default(),
    };

    // Empty `EsModule` class: `stImpLocal` MUST NOT fall back to standalone `_ESModuleRecord`!
    let cls_empty_esm = erek_abc::Class {
        descriptor: cls_empty_esm_desc,
        name: cls_empty_esm_desc,
        access_flags: AccessFlags::PUBLIC,
        source_lang: FileSourceLang::EcmaScript,
        source_file: None,
        is_external: false,
        super_class: None,
        interfaces: Vec::new(),
        methods: vec![Method {
            name: fn0,
            offset: 0x300,
            access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
            function_kind: FileFunctionKind::Function,
            source_lang: FileSourceLang::EcmaScript,
            is_external: false,
            return_type: None,
            arg_types: Vec::new(),
            body: Some(MethodBody {
                num_vregs: 0,
                num_args: 0,
                code: MethodCode::Decoded(vec![
                    Bytecode::DeprecatedLdmodulevar(EntityId(0), Imm(0)),
                    Bytecode::Return,
                ]),
                entities: HashMap::from([(
                    (EntityKind::StringId, 0),
                    EntityRef::string(st_imp_local),
                )])
                .into(),
                try_blocks: Vec::new(),
                ic_size: None,
            }),
            annotations: Default::default(),
            param_annotations: Default::default(),
            debug: None,
        }],
        fields: vec![Field {
            name: mod_field,
            offset: 0,
            field_type: Type::U32,
            access_flags: AccessFlags::STATIC,
            is_external: false,
            initial_value: Some(FieldValue::ModuleData(ModuleData {
                source_offset: 0,
                requests: Vec::new(),
                records: Vec::new(),
            })),
            annotations: Default::default(),
        }],
        annotations: Default::default(),
    };

    let file = File {
        version: Version::new(0, 0, 0, 2),
        checksum: 0,
        size: 0,
        file_type: FileType::Dynamic,
        strings: s,
        classes: [
            (esm_rec_desc, esm_rec_cls),
            (scope_rec_desc, scope_rec_cls),
            (cls_standalone_desc, cls_standalone),
            (cls_merged_desc, cls_merged),
            (cls_empty_esm_desc, cls_empty_esm),
        ]
        .into_iter()
        .collect(),
        literal_arrays: lit_arrays,
        literal_array_header_offsets: Vec::new(),
    };

    let seq = lift_file_with_options(
        &file,
        &LiftOptions {
            retain_tail_capacity: false,
            parallel: false,
            ..LiftOptions::default()
        },
    )
    .expect("sequential lift succeeds");
    assert!(erek_ir::verify_module(&seq).errors.is_empty());

    // Check local_vars deduplication on `m_st_0` (`functions[0]`): 3 distinct `LocalName`s!
    let dbg0 = seq.functions[0].debug.as_ref().expect("m_st_0 debug");
    assert_eq!(dbg0.local_names.len(), 3);
    assert_ne!(dbg0.local_names[0].scope, dbg0.local_names[1].scope);
    assert_ne!(dbg0.local_names[0].ty, dbg0.local_names[2].ty);

    // Check first-wins standalone `_ESScopeNamesRecord` lookup (`scopeZero`, not `scopeOneShadow`).
    let scope_cid = dbg0.scope_names.expect("standalone scope_names");
    let s0_sym = seq.sym.get("scopeZero").expect("scopeZero interned");
    let s0_const = seq.consts.lookup(&erek_ir::Const::String(s0_sym)).unwrap();
    assert_eq!(
        seq.consts.get(scope_cid),
        Some(erek_ir::ConstView::ArrayLiteral(&[s0_const]))
    );

    // Check empty `EsModule` isolation (`functions[4]` falls back to `stImpLocal` Sym.0, NOT 0!).
    let st_imp_sym = seq.sym.get("stImpLocal").expect("stImpLocal interned");
    assert_ne!(st_imp_sym.raw(), 0);
    let empty_esm_op =
        &seq.insts[seq.blocks[seq.functions[4].blocks[0].index()].insts[0].index()].op;
    assert!(matches!(
        empty_esm_op,
        erek_ir::Op::LoadModuleVar { index, kind: erek_ir::ModuleVarKind::External }
            if *index == st_imp_sym.raw()
    ));

    for threads in [1usize, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .stack_size(256 * 1024)
            .build()
            .unwrap();
        let par = pool
            .install(|| lift_file_forced_parallel(&file, false))
            .expect("forced-parallel lift succeeds");
        assert!(erek_ir::verify_module(&par).errors.is_empty());
        assert_eq!(modules_structurally_eq(&seq, &par), Ok(()));
        assert_eq!(seq.consts.list_arena_len(), par.consts.list_arena_len());
        assert_eq!(
            seq.consts.property_arena_len(),
            par.consts.property_arena_len()
        );
    }
}

#[test]
fn stage0_roles_modifiers_frame_abi_module_records_and_lhs_rhs_parallel_parity() {
    let mut s = StringPool::new();
    let global_desc = s.get_or_intern("L_GLOBAL;");
    let mod_cls_desc = s.get_or_intern("Lapp/Entry;");
    let mod_cls_name = s.get_or_intern("app/Entry");
    let json_rec_desc = s.get_or_intern("L_JsonFileContentRecord;");
    let ann_cls_desc = s.get_or_intern("L_ESConcurrentModuleRequestsAnnotation;");
    let sendable_ann_desc = s.get_or_intern("L_ESSendableAnnotation;");
    let call_type_ann_desc = s.get_or_intern("L_ESCallTypeAnnotation;");
    let call_type_elem = s.get_or_intern("callType");
    let foreign_es_ann_desc = s.get_or_intern("L_ESSlotNumberAnnotation;");
    let slot_elem = s.get_or_intern("SlotNumber");
    let user_cls_desc = s.get_or_intern("Lpkg/Widget;");

    let fn_main = s.get_or_intern("func_main_0");
    let fn_cctor = s.get_or_intern("<cctor>");
    let fn_sub = s.get_or_intern("computeDiff");
    let fn_ext_native = s.get_or_intern("nativeHook");
    let mod_field = s.get_or_intern(MODULE_RECORD_IDX_FIELD);
    let dep_sid = s.get_or_intern("./dep");
    let exp_local = s.get_or_intern("val");
    let exp_name = s.get_or_intern("default");

    // Global class: `func_main_0` (`ModuleInit`) + `nativeHook` (external `ACC_NATIVE`).
    let global_cls = erek_abc::Class {
        descriptor: global_desc,
        name: global_desc,
        access_flags: AccessFlags::PUBLIC,
        source_lang: FileSourceLang::EcmaScript,
        source_file: None,
        is_external: false,
        super_class: None,
        interfaces: Vec::new(),
        methods: vec![
            Method {
                name: fn_main,
                offset: 0,
                access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
                function_kind: FileFunctionKind::Function,
                source_lang: FileSourceLang::EcmaScript,
                is_external: false,
                return_type: None,
                arg_types: Vec::new(),
                body: Some(MethodBody {
                    num_vregs: 0,
                    num_args: 3,
                    code: MethodCode::Decoded(vec![Bytecode::Ldthis, Bytecode::Return]),
                    entities: MethodEntities::new(),
                    try_blocks: Vec::new(),
                    ic_size: None,
                }),
                annotations: Default::default(),
                param_annotations: Default::default(),
                debug: None,
            },
            Method {
                name: fn_ext_native,
                offset: 0,
                access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::NATIVE,
                function_kind: FileFunctionKind::None,
                source_lang: FileSourceLang::EcmaScript,
                is_external: true,
                return_type: None,
                arg_types: vec![Type::I32],
                body: None,
                annotations: Default::default(),
                param_annotations: Default::default(),
                debug: None,
            },
        ],
        fields: Vec::new(),
        annotations: Default::default(),
    };

    // Module-record carrier `Lapp/Entry;`: owns `ModuleData` + `func_main_0` + `@Concurrent`/`@Sendable` `computeDiff`.
    let mut diff_anns = Annotations::default();
    diff_anns.compile_time.push(FileAnnotation {
        class_descriptor: ann_cls_desc,
        elements: Vec::new(),
    });
    diff_anns.runtime.push(FileAnnotation {
        class_descriptor: sendable_ann_desc,
        elements: Vec::new(),
    });
    diff_anns.compile_time_type.push(FileAnnotation {
        class_descriptor: call_type_ann_desc,
        elements: vec![AnnotationElem {
            name: call_type_elem,
            value: AnnotationValue::U16(0b0001),
        }],
    });
    diff_anns.runtime_type.push(FileAnnotation {
        class_descriptor: foreign_es_ann_desc,
        elements: vec![AnnotationElem {
            name: slot_elem,
            value: AnnotationValue::U8(4),
        }],
    });

    // In `computeDiff`: frame has `num_vregs = 0`, `num_args = 3` (`params[0]` = `this` under `0b0001`,
    // `params[1]` = `a` in `Reg(1)`, `params[2]` = `b` in `Reg(2)`):
    // `lda v2` (`acc = b`); `sub2 0, v1` (`v1 - acc` = `a - b` -> `lhs = a`, `rhs = b`).
    let mod_cls = erek_abc::Class {
        descriptor: mod_cls_desc,
        name: mod_cls_name,
        access_flags: AccessFlags::PUBLIC,
        source_lang: FileSourceLang::ArkTs,
        source_file: None,
        is_external: false,
        super_class: None,
        interfaces: Vec::new(),
        methods: vec![
            Method {
                name: fn_main,
                offset: 0,
                access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
                function_kind: FileFunctionKind::Function,
                source_lang: FileSourceLang::ArkTs,
                is_external: false,
                return_type: None,
                arg_types: Vec::new(),
                body: Some(MethodBody {
                    num_vregs: 0,
                    num_args: 3,
                    code: MethodCode::Decoded(vec![Bytecode::Returnundefined]),
                    entities: MethodEntities::new(),
                    try_blocks: Vec::new(),
                    ic_size: None,
                }),
                annotations: Default::default(),
                param_annotations: Default::default(),
                debug: None,
            },
            Method {
                name: fn_sub,
                offset: 0,
                access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
                function_kind: FileFunctionKind::Function,
                source_lang: FileSourceLang::ArkTs,
                is_external: false,
                return_type: None,
                arg_types: Vec::new(),
                body: Some(MethodBody {
                    num_vregs: 0,
                    num_args: 3,
                    code: MethodCode::Decoded(vec![
                        Bytecode::Lda(Reg(2)),
                        Bytecode::Sub2(Imm(0), Reg(1)),
                        Bytecode::Return,
                    ]),
                    entities: MethodEntities::new(),
                    try_blocks: Vec::new(),
                    ic_size: None,
                }),
                annotations: diff_anns,
                param_annotations: Default::default(),
                debug: None,
            },
        ],
        fields: vec![Field {
            name: mod_field,
            offset: 0,
            field_type: Type::U32,
            access_flags: AccessFlags::STATIC,
            is_external: false,
            initial_value: Some(FieldValue::ModuleData(ModuleData {
                source_offset: 0,
                requests: vec![dep_sid],
                records: vec![ModuleRecord::LocalExport {
                    local_name: exp_local,
                    export_name: exp_name,
                }],
            })),
            annotations: Default::default(),
        }],
        annotations: Default::default(),
    };

    // Metadata class `L_JsonFileContentRecord;` + normal user class `Lpkg/Widget;` with `<cctor>`.
    let json_rec_cls = erek_abc::Class {
        descriptor: json_rec_desc,
        name: json_rec_desc,
        access_flags: AccessFlags::PUBLIC,
        source_lang: FileSourceLang::EcmaScript,
        source_file: None,
        is_external: false,
        super_class: None,
        interfaces: Vec::new(),
        methods: Vec::new(),
        fields: Vec::new(),
        annotations: Default::default(),
    };
    let ann_decl_cls = erek_abc::Class {
        descriptor: ann_cls_desc,
        name: ann_cls_desc,
        access_flags: AccessFlags::PUBLIC,
        source_lang: FileSourceLang::EcmaScript,
        source_file: None,
        is_external: true,
        super_class: None,
        interfaces: Vec::new(),
        methods: Vec::new(),
        fields: Vec::new(),
        annotations: Default::default(),
    };
    let user_cls = erek_abc::Class {
        descriptor: user_cls_desc,
        name: user_cls_desc,
        access_flags: AccessFlags::PUBLIC,
        source_lang: FileSourceLang::ArkTs,
        source_file: None,
        is_external: false,
        super_class: None,
        interfaces: Vec::new(),
        methods: vec![Method {
            name: fn_cctor,
            offset: 0,
            access_flags: AccessFlags::STATIC,
            function_kind: FileFunctionKind::Function,
            source_lang: FileSourceLang::ArkTs,
            is_external: false,
            return_type: None,
            arg_types: Vec::new(),
            body: Some(MethodBody {
                num_vregs: 0,
                num_args: 3,
                code: MethodCode::Decoded(vec![Bytecode::Returnundefined]),
                entities: MethodEntities::new(),
                try_blocks: Vec::new(),
                ic_size: None,
            }),
            annotations: Default::default(),
            param_annotations: Default::default(),
            debug: None,
        }],
        fields: Vec::new(),
        annotations: Default::default(),
    };

    let file = File {
        version: Version::new(12, 0, 6, 0),
        checksum: 0,
        size: 0,
        file_type: FileType::Dynamic,
        strings: s,
        classes: [
            (global_desc, global_cls),
            (mod_cls_desc, mod_cls),
            (json_rec_desc, json_rec_cls),
            (ann_cls_desc, ann_decl_cls),
            (user_cls_desc, user_cls),
        ]
        .into_iter()
        .collect(),
        literal_arrays: Vec::new(),
        literal_array_header_offsets: Vec::new(),
    };

    let seq = lift_file_with_options(
        &file,
        &LiftOptions {
            retain_tail_capacity: false,
            parallel: false,
            ..LiftOptions::default()
        },
    )
    .expect("sequential lift succeeds");
    assert!(erek_ir::verify_module(&seq).errors.is_empty());

    let find_cls = |desc: &str| {
        seq.classes
            .iter()
            .enumerate()
            .find(|(_, c)| seq.sym.resolve(c.descriptor) == Some(desc))
            .map(|(idx, c)| (erek_ir::ClassId::new(idx as u32), c))
            .unwrap()
    };
    assert_eq!(find_cls("L_GLOBAL;").1.role, erek_ir::ClassRole::Global);
    let (entry_cid, entry_cls) = find_cls("Lapp/Entry;");
    assert_eq!(entry_cls.role, erek_ir::ClassRole::ModuleRecord);
    assert_eq!(
        find_cls("L_JsonFileContentRecord;").1.role,
        erek_ir::ClassRole::Metadata
    );
    assert_eq!(
        find_cls("L_ESConcurrentModuleRequestsAnnotation;").1.role,
        erek_ir::ClassRole::Metadata
    );
    // Foreign `L_ESSlotNumberAnnotation;` stubbed during method annotation lifting is also `Metadata`.
    assert_eq!(
        find_cls("L_ESSlotNumberAnnotation;").1.role,
        erek_ir::ClassRole::Metadata
    );
    assert_eq!(find_cls("Lpkg/Widget;").1.role, erek_ir::ClassRole::Normal);

    // ModuleRecord check: `entry_cls.module_record` points to `ModuleRecord` with `owner_class` and `entry_func`.
    assert_eq!(seq.module_records.len(), 1);
    let rec = seq
        .class_module_record(entry_cid)
        .expect("Lapp/Entry; module_record");
    assert_eq!(seq.sym.resolve(rec.name), Some("app/Entry"));
    assert_eq!(rec.owner_class, Some(entry_cid));
    assert_eq!(rec.entry_func, Some(entry_cls.methods[0]));
    assert_eq!(
        seq.functions[entry_cls.methods[0].index()].role,
        erek_ir::FuncRole::ModuleInit
    );

    // Function roles, modifiers, frame_abi, and `a - b` operand order.
    let cctor_fn = find_cls("Lpkg/Widget;").1.methods[0];
    assert_eq!(
        seq.functions[cctor_fn.index()].role,
        erek_ir::FuncRole::ClassStaticInit
    );

    let native_fn = seq
        .functions
        .iter()
        .find(|f| seq.sym.resolve(f.name) == Some("nativeHook"))
        .unwrap();
    assert!(native_fn.is_external);
    assert!(!native_fn.modifiers.contains(erek_ir::Modifiers::NATIVE));
    assert_eq!(native_fn.frame_abi, erek_ir::FrameAbi::DYNAMIC_DEFAULT);

    let diff_fn = &seq.functions[entry_cls.methods[1].index()];
    assert_eq!(diff_fn.role, erek_ir::FuncRole::Normal);
    assert_eq!(diff_fn.dialect, erek_ir::Dialect::DynamicEcma);
    assert!(diff_fn.modifiers.contains(erek_ir::Modifiers::CONCURRENT));
    assert!(diff_fn.modifiers.contains(erek_ir::Modifiers::SENDABLE));
    assert_eq!(
        diff_fn.frame_abi,
        erek_ir::FrameAbi::from_call_type_bits(0b0001)
    );
    let sub_op = seq.blocks[diff_fn.blocks[0].index()]
        .insts
        .iter()
        .map(|&iid| &seq.insts[iid.index()].op)
        .find(|op| matches!(op, erek_ir::Op::BinaryOp { .. }))
        .expect("Sub2 BinaryOp");
    assert_eq!(
        sub_op,
        &erek_ir::Op::BinaryOp {
            op: erek_ir::BinOp::Sub,
            lhs: diff_fn.params[1],
            rhs: diff_fn.params[2],
        }
    );

    let par = lift_file_forced_parallel(&file, false).expect("parallel lift succeeds");
    assert!(erek_ir::verify_module(&par).errors.is_empty());
    assert_eq!(modules_structurally_eq(&seq, &par), Ok(()));
    assert_eq!(seq.consts.list_arena_len(), par.consts.list_arena_len());
    assert_eq!(
        seq.consts.property_arena_len(),
        par.consts.property_arena_len()
    );
}

#[test]
fn function_kind_concurrent_and_sendable_set_modifiers_without_annotations_seq_and_parallel() {
    let mut b = Builder::new();
    b.set_api(12, "");
    let cls = b.add_global_class();
    let proto = b.create_proto(Type::Void, &[]);
    let code = encode_bytecodes(&[Bytecode::Returnundefined]).unwrap().code;

    let m_concurrent =
        b.class_add_method(cls, "concurrentFn", proto, AccessFlags::STATIC, &code, 0, 3);
    b.method_set_function_kind(m_concurrent, FileFunctionKind::ConcurrentFunction);

    let m_sendable = b.class_add_method(cls, "sendableFn", proto, AccessFlags::STATIC, &code, 0, 3);
    b.method_set_function_kind(m_sendable, FileFunctionKind::SendableFunction);

    let m_plain = b.class_add_method(cls, "plainFn", proto, AccessFlags::STATIC, &code, 0, 3);
    b.method_set_function_kind(m_plain, FileFunctionKind::Function);

    let file = decode(&b.finalize().unwrap()).unwrap();
    for (_, method) in file.all_methods() {
        assert!(method.annotations.compile_time.is_empty());
        assert!(method.annotations.runtime.is_empty());
        assert!(method.annotations.compile_time_type.is_empty());
        assert!(method.annotations.runtime_type.is_empty());
    }

    let seq = lift_file_with_options(
        &file,
        &LiftOptions {
            retain_tail_capacity: false,
            parallel: false,
            ..LiftOptions::default()
        },
    )
    .expect("sequential lift succeeds");
    assert!(erek_ir::verify_module(&seq).errors.is_empty());

    let par = lift_file_forced_parallel(&file, false).expect("forced-parallel lift succeeds");
    assert!(erek_ir::verify_module(&par).errors.is_empty());
    assert_eq!(modules_structurally_eq(&seq, &par), Ok(()));
    assert_eq!(seq.consts.list_arena_len(), par.consts.list_arena_len());
    assert_eq!(
        seq.consts.property_arena_len(),
        par.consts.property_arena_len()
    );

    for module in [&seq, &par] {
        let find_fn = |name: &str| {
            module
                .functions
                .iter()
                .find(|f| module.sym.resolve(f.name) == Some(name))
                .unwrap()
        };
        let conc_fd = find_fn("concurrentFn");
        assert!(conc_fd.annotations.is_empty());
        assert_eq!(conc_fd.kind, erek_ir::FunctionKind::Function);
        assert!(conc_fd.modifiers.contains(erek_ir::Modifiers::CONCURRENT));
        assert!(!conc_fd.modifiers.contains(erek_ir::Modifiers::SENDABLE));

        let send_fd = find_fn("sendableFn");
        assert!(send_fd.annotations.is_empty());
        assert_eq!(send_fd.kind, erek_ir::FunctionKind::Function);
        assert!(send_fd.modifiers.contains(erek_ir::Modifiers::SENDABLE));
        assert!(!send_fd.modifiers.contains(erek_ir::Modifiers::CONCURRENT));

        let plain_fd = find_fn("plainFn");
        assert!(!plain_fd.modifiers.contains(erek_ir::Modifiers::CONCURRENT));
        assert!(!plain_fd.modifiers.contains(erek_ir::Modifiers::SENDABLE));
    }
}

#[test]
fn static_forced_parallel_on_256k_rayon_stacks_matches_sequential_bit_for_bit() {
    use erek_abc::isa::StaticBytecode as S;
    use erek_abc::static_builder::{
        StaticAbcBuilder, StaticLiteralElem, StaticMethodDebugDef, StaticType,
    };

    let mut b = StaticAbcBuilder::new();
    let str_cls = b.add_external_class("Lstd/core/String;");
    let glob = b.add_class("Lcom/example/ETSGLOBAL;", AccessFlags::PUBLIC);
    let src_file = b.intern_string("app.ets");
    let src_code = b.intern_string("function f(x: int): int { return x + 1; }");
    let p_name = b.intern_string("x");
    let proto = b.add_proto(StaticType::I32, &[StaticType::I32]);
    let proto_str = b.add_proto(StaticType::Reference(str_cls), &[]);

    for idx in 0..10 {
        let lit = b.add_literal_array(vec![
            StaticLiteralElem::I32(idx),
            StaticLiteralElem::BigInt(i64::from(idx) * 1_000_000_000),
        ]);
        let m = b.add_method(
            glob,
            &format!("compute_{idx}"),
            proto,
            AccessFlags::PUBLIC | AccessFlags::STATIC,
        );
        b.method_set_body(
            m,
            2,
            1,
            &[
                S::LdaConst(Reg(0), lit.entity_id()),
                S::Lda(Reg(2)),
                S::Addi(Imm(i64::from(idx + 1))),
                S::Sta(Reg(1)),
                S::Lda(Reg(1)),
                S::Return,
            ],
        )
        .unwrap();
        b.method_set_debug_info(
            m,
            StaticMethodDebugDef {
                line_start: 10 + idx as u32,
                source_file: Some(src_file),
                source_code: Some(src_code),
                param_names: vec![p_name],
                lines: vec![(2, 11 + idx as u32)],
                columns: vec![(0, 4)],
                locals: Vec::new(),
            },
        );
    }

    let s_hello = b.intern_string("hello-static");
    let m_str = b.add_method(
        glob,
        "greet",
        proto_str,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(m_str, 0, 0, &[S::LdaStr(s_hello.entity_id()), S::ReturnObj])
        .unwrap();

    let bytes = b.finalize().unwrap();
    let eager = decode(&bytes).unwrap();
    let lazy = decode_lazy(Arc::from(bytes)).unwrap();

    let seq = super::lift_static_file_with_options(
        &eager,
        &LiftOptions {
            retain_tail_capacity: false,
            parallel: false,
            ..LiftOptions::default()
        },
    )
    .unwrap();
    assert!(erek_ir::verify_module(&seq).is_ok());

    for n_threads in [1usize, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n_threads)
            .stack_size(256 * 1024)
            .build()
            .unwrap();
        let (par_eager, par_lazy) = pool.install(|| {
            (
                super::static_lift::lift_static_file_forced_parallel(&eager, false).unwrap(),
                super::lift_file_forced_parallel(&lazy, true).unwrap(),
            )
        });
        assert_eq!(modules_structurally_eq(&seq, &par_eager), Ok(()));
        assert_eq!(modules_structurally_eq(&seq, &par_lazy), Ok(()));
        assert_eq!(
            seq.consts.list_arena_len(),
            par_eager.consts.list_arena_len()
        );
        assert_eq!(
            seq.consts.property_arena_len(),
            par_eager.consts.property_arena_len()
        );
        assert_eq!(
            seq.consts.list_arena_len(),
            par_lazy.consts.list_arena_len()
        );
        assert_eq!(
            seq.consts.property_arena_len(),
            par_lazy.consts.property_arena_len()
        );
        assert_eq!(seq.classes, par_eager.classes);
        assert_eq!(seq.functions, par_eager.functions);
        assert_eq!(seq.blocks, par_eager.blocks);
        assert_eq!(seq.insts, par_eager.insts);
        assert_eq!(seq.values, par_eager.values);
        assert_eq!(seq.functions, par_lazy.functions);
        assert_eq!(seq.insts, par_lazy.insts);
    }
}

#[test]
fn forensic_dynamic_function_kind_none_strips_0xff00_native_and_abstract_bits() {
    let mut s = StringPool::new();
    let global_desc = s.get_or_intern("L_GLOBAL;");
    let fn_0100 = s.get_or_intern("forensicKind0100");
    let fn_0400 = s.get_or_intern("forensicKind0400");
    let fn_ff00 = s.get_or_intern("forensicKindFf00");

    let mk_method = |name, raw_bits: u32| Method {
        name,
        offset: 0,
        access_flags: AccessFlags::PUBLIC
            | AccessFlags::STATIC
            | AccessFlags::from_bits_retain(raw_bits),
        function_kind: FileFunctionKind::None,
        source_lang: FileSourceLang::EcmaScript,
        is_external: false,
        return_type: None,
        arg_types: Vec::new(),
        body: Some(MethodBody {
            num_vregs: 0,
            num_args: 3,
            code: MethodCode::Decoded(vec![Bytecode::Returnundefined]),
            entities: MethodEntities::new(),
            try_blocks: Vec::new(),
            ic_size: None,
        }),
        annotations: Default::default(),
        param_annotations: Default::default(),
        debug: None,
    };

    let global_cls = erek_abc::Class {
        descriptor: global_desc,
        name: global_desc,
        access_flags: AccessFlags::PUBLIC,
        source_lang: FileSourceLang::EcmaScript,
        source_file: None,
        is_external: false,
        super_class: None,
        interfaces: Vec::new(),
        methods: vec![
            mk_method(fn_0100, 0x0100),
            mk_method(fn_0400, 0x0400),
            mk_method(fn_ff00, 0xFF00),
        ],
        fields: Vec::new(),
        annotations: Default::default(),
    };

    let file = File {
        version: Version::new(12, 0, 6, 0),
        checksum: 0,
        size: 0,
        file_type: FileType::Dynamic,
        strings: s,
        classes: [(global_desc, global_cls)].into_iter().collect(),
        literal_arrays: Vec::new(),
        literal_array_header_offsets: Vec::new(),
    };

    let seq = lift_file_with_options(
        &file,
        &LiftOptions {
            retain_tail_capacity: false,
            parallel: false,
            ..LiftOptions::default()
        },
    )
    .expect("sequential dynamic lift succeeds");
    assert!(erek_ir::verify_module(&seq).errors.is_empty());

    let par = lift_file_forced_parallel(&file, false).expect("parallel dynamic lift succeeds");
    assert!(erek_ir::verify_module(&par).errors.is_empty());
    assert_eq!(modules_structurally_eq(&seq, &par), Ok(()));
    assert_eq!(seq.consts.list_arena_len(), par.consts.list_arena_len());
    assert_eq!(
        seq.consts.property_arena_len(),
        par.consts.property_arena_len()
    );

    for fd in &seq.functions {
        assert!(!fd.is_bodyless());
        assert!(fd.modifiers.contains(erek_ir::Modifiers::PUBLIC));
        assert!(fd.modifiers.contains(erek_ir::Modifiers::STATIC));
        assert!(!fd.modifiers.contains(erek_ir::Modifiers::NATIVE));
        assert!(!fd.modifiers.contains(erek_ir::Modifiers::ABSTRACT));
    }
}

#[test]
fn static_malformed_literal_arrays_match_sequential_and_forced_parallel_errors() {
    use erek_abc::isa::{EntityId, StaticBytecode as S, StaticEntityKind};
    use erek_abc::model::{StaticCodeStorage, StaticMethodCode, StaticMethodEntities};
    use erek_abc::{
        LiteralArray, LiteralArrayIdx, LiteralValue, MethodIdx, StaticEntityRef, StringId,
    };

    let build_case = |lit_arrays: Vec<LiteralArray>, with_forensic_stub: bool| -> File {
        let mut s = StringPool::new();
        let cls_desc = s.get_or_intern("LETSGLOBAL;");
        let m_name = s.get_or_intern("entry");
        let ext_cls = s.get_or_intern("Lcom/forensic/Ext;");
        let ext_fn = s.get_or_intern("hook");

        let mut ents = StaticMethodEntities::new();
        ents.insert(
            (StaticEntityKind::LiteralarrayId, 0),
            StaticEntityRef::LiteralArray(LiteralArrayIdx(0)),
        );
        let mut insns = vec![S::LdaConst(Reg(0), EntityId(0))];
        if with_forensic_stub {
            ents.insert(
                (StaticEntityKind::MethodId, 1),
                StaticEntityRef::ExternalMethod {
                    class: ext_cls,
                    name: ext_fn,
                    source_offset: 0x5000,
                },
            );
            insns.push(S::CallShort(EntityId(1), Reg(0), Reg(0)));
        }
        insns.push(S::ReturnVoid);

        let cls = erek_abc::Class {
            descriptor: cls_desc,
            name: cls_desc,
            access_flags: AccessFlags::PUBLIC,
            source_lang: FileSourceLang::ArkTs,
            source_file: None,
            is_external: false,
            super_class: None,
            interfaces: Vec::new(),
            methods: vec![Method {
                name: m_name,
                offset: 0,
                access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
                function_kind: FileFunctionKind::None,
                source_lang: FileSourceLang::ArkTs,
                is_external: false,
                return_type: Some(Type::Void),
                arg_types: Vec::new(),
                body: Some(MethodBody {
                    num_vregs: 1,
                    num_args: 0,
                    code: MethodCode::Static(StaticMethodCode {
                        storage: StaticCodeStorage::Decoded(insns),
                        entities: ents,
                    }),
                    entities: MethodEntities::new(),
                    try_blocks: Vec::new(),
                    ic_size: None,
                }),
                annotations: Default::default(),
                param_annotations: Default::default(),
                debug: None,
            }],
            fields: Vec::new(),
            annotations: Default::default(),
        };

        File {
            version: Version::new(0, 0, 0, 7),
            checksum: 0,
            size: 0,
            file_type: FileType::Static,
            strings: s,
            classes: [(cls_desc, cls)].into_iter().collect(),
            literal_arrays: lit_arrays,
            literal_array_header_offsets: Vec::new(),
        }
    };

    let cases: Vec<(File, &str)> = vec![
        (build_case(Vec::new(), false), "root out-of-range"),
        (
            build_case(
                vec![LiteralArray {
                    source_offset: None,
                    values: vec![LiteralValue::LiteralArray(LiteralArrayIdx(7))],
                }],
                false,
            ),
            "nested out-of-range",
        ),
        (
            build_case(
                vec![LiteralArray {
                    source_offset: None,
                    values: vec![LiteralValue::LiteralArray(LiteralArrayIdx(0))],
                }],
                false,
            ),
            "direct self-cycle",
        ),
        (
            build_case(
                vec![
                    LiteralArray {
                        source_offset: None,
                        values: vec![LiteralValue::LiteralBufferIndex(LiteralArrayIdx(1))],
                    },
                    LiteralArray {
                        source_offset: None,
                        values: vec![LiteralValue::LiteralArray(LiteralArrayIdx(0))],
                    },
                ],
                false,
            ),
            "nested 2-node cycle",
        ),
        (
            build_case(
                vec![LiteralArray {
                    source_offset: None,
                    values: vec![LiteralValue::String(StringId::new(999))],
                }],
                false,
            ),
            "dangling string id",
        ),
        (
            build_case(
                vec![LiteralArray {
                    source_offset: None,
                    values: vec![LiteralValue::ArrayString(vec![
                        StringId::new(0),
                        StringId::new(888),
                    ])],
                }],
                false,
            ),
            "dangling array-string id",
        ),
        (
            build_case(
                vec![LiteralArray {
                    source_offset: None,
                    values: vec![LiteralValue::Method(MethodIdx(1))],
                }],
                true,
            ),
            "out-of-bounds method idx must not alias forensic stub",
        ),
    ];

    for (file, label) in &cases {
        let seq_err = super::lift_static_file_with_options(
            file,
            &LiftOptions {
                retain_tail_capacity: false,
                parallel: false,
                ..LiftOptions::default()
            },
        )
        .expect_err(label);
        let par_err =
            super::static_lift::lift_static_file_forced_parallel(file, false).expect_err(label);
        assert_eq!(
            std::mem::discriminant(&seq_err),
            std::mem::discriminant(&par_err),
            "mismatch on {label}: seq={seq_err:?}, par={par_err:?}"
        );
        assert_eq!(
            seq_err.to_string(),
            par_err.to_string(),
            "error payload mismatch on {label}"
        );
    }
}

#[test]
fn translate_method_modifiers_maps_fast_and_critical_native_only_on_static_dialect() {
    let mut s = StringPool::new();
    let fn_fast = s.get_or_intern("aniQuickFn");
    let fn_crit = s.get_or_intern("aniDirectFn");

    let mk_method = |name, flags: AccessFlags| Method {
        name,
        offset: 0,
        access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC | flags,
        function_kind: FileFunctionKind::None,
        source_lang: FileSourceLang::ArkTs,
        is_external: false,
        return_type: Some(Type::Void),
        arg_types: Vec::new(),
        body: None,
        annotations: Default::default(),
        param_annotations: Default::default(),
        debug: None,
    };

    let m_fast = mk_method(fn_fast, AccessFlags::FAST_NATIVE);
    let m_crit = mk_method(fn_crit, AccessFlags::CRITICAL_NATIVE);

    let static_file = File {
        version: Version::new(0, 0, 0, 7),
        checksum: 0,
        size: 0,
        file_type: FileType::Static,
        strings: s.clone(),
        classes: Default::default(),
        literal_arrays: Vec::new(),
        literal_array_header_offsets: Vec::new(),
    };
    let dynamic_file = File {
        version: Version::new(12, 0, 6, 0),
        checksum: 0,
        size: 0,
        file_type: FileType::Dynamic,
        strings: s,
        classes: Default::default(),
        literal_arrays: Vec::new(),
        literal_array_header_offsets: Vec::new(),
    };

    for m in [&m_fast, &m_crit] {
        let static_mods = super::metadata::translate_method_modifiers(&static_file, m);
        assert!(static_mods.contains(erek_ir::Modifiers::NATIVE));
        let dyn_mods = super::metadata::translate_method_modifiers(&dynamic_file, m);
        assert!(!dyn_mods.contains(erek_ir::Modifiers::NATIVE));
    }
}

#[test]
fn const_pool_overflow_preserves_typed_source_and_escapes_annotation_lit_array_fallback() {
    use std::error::Error as _;

    use erek_abc::model::{
        Annotation as FileAnnotation, AnnotationElem, AnnotationValue, Annotations,
    };
    use erek_abc::{LiteralArrayIdx, LiteralValue};
    use erek_ir::consts::ConstPoolOverflow;

    let err = LiftError::from(ConstPoolOverflow);
    assert!(matches!(
        err,
        LiftError::ConstPoolOverflow(ConstPoolOverflow)
    ));
    assert!(err.source().is_some());
    assert!(err.to_string().contains("constant pool capacity overflow"));

    struct OverflowOnNestedLitBackend<'f> {
        inner: Lifter<'f>,
    }

    impl<'f> super::LiftBackend<'f> for OverflowOnNestedLitBackend<'f> {
        type Arenas = erek_ir::Module;

        fn file(&self) -> &'f File {
            self.inner.file()
        }
        fn backend_dialect(&self) -> erek_ir::Dialect {
            self.inner.backend_dialect()
        }
        fn arenas(&self) -> &Self::Arenas {
            self.inner.arenas()
        }
        fn arenas_mut(&mut self) -> &mut Self::Arenas {
            self.inner.arenas_mut()
        }
        fn backend_method_count(&self) -> usize {
            self.inner.backend_method_count()
        }
        fn backend_method_name(&self, idx: erek_abc::MethodIdx) -> Option<erek_ir::Sym> {
            self.inner.backend_method_name(idx)
        }
        fn backend_field_id(
            &self,
            idx: erek_abc::FieldIdx,
        ) -> Option<(erek_ir::ClassId, erek_ir::FieldId)> {
            self.inner.backend_field_id(idx)
        }
        fn backend_field_name(
            &self,
            cid: erek_ir::ClassId,
            fid: erek_ir::FieldId,
        ) -> Option<erek_ir::Sym> {
            self.inner.backend_field_name(cid, fid)
        }
        fn backend_sym_of_file_sid(&mut self, sid: erek_abc::StringId) -> Option<erek_ir::Sym> {
            self.inner.backend_sym_of_file_sid(sid)
        }
        fn backend_sym(&mut self, s: &'static str) -> erek_ir::Sym {
            self.inner.backend_sym(s)
        }
        fn backend_class_of_descriptor(
            &mut self,
            sid: erek_abc::StringId,
        ) -> Option<erek_ir::ClassId> {
            self.inner.backend_class_of_descriptor(sid)
        }
        fn backend_const_scalar(&mut self, c: erek_ir::Const) -> erek_ir::ConstId {
            self.inner.backend_const_scalar(c)
        }
        fn backend_const_shape(&mut self, c: erek_ir::Const) -> erek_ir::ConstId {
            self.inner.backend_const_shape(c)
        }
        fn backend_resolve_lit_array(
            &mut self,
            _table_idx: u32,
        ) -> Result<erek_ir::ConstId, LiftError> {
            Err(LiftError::ConstPoolOverflow(ConstPoolOverflow))
        }
        fn backend_try_lit_array_or_null(
            &mut self,
            table_idx: u32,
        ) -> Result<erek_ir::ConstId, LiftError> {
            if table_idx == 777 {
                Err(LiftError::ConstPoolOverflow(ConstPoolOverflow))
            } else {
                Ok(self.inner.const_scalar(erek_ir::Const::Null))
            }
        }
        fn backend_record_lit_occurrence(
            &mut self,
            _func_id: erek_ir::FuncId,
            _inst_id: erek_ir::InstId,
            _op_kind: crate::fidelity::LitOpKind,
            _orig_idx: erek_abc::LiteralArrayIdx,
        ) {
        }
        fn backend_this_param_index(&self, fd: &erek_ir::FunctionData) -> Option<usize> {
            self.inner.backend_this_param_index(fd)
        }
        fn backend_is_const_bool(&self, cid: erek_ir::ConstId) -> bool {
            self.inner.backend_is_const_bool(cid)
        }
        fn backend_legacy_module_slots(
            &self,
            class_id: erek_ir::ClassId,
        ) -> Option<&super::metadata::LegacyModuleSlotIndex> {
            self.inner.backend_legacy_module_slots(class_id)
        }
        fn backend_record_legacy_modvar_fallback(
            &mut self,
            inst_id: erek_ir::InstId,
            sym: erek_ir::Sym,
        ) {
            self.inner
                .backend_record_legacy_modvar_fallback(inst_id, sym);
        }
        fn backend_lookup_scope_names(
            &self,
            class_id: erek_ir::ClassId,
            source_file: Option<erek_ir::Sym>,
        ) -> Option<erek_ir::ConstId> {
            self.inner.backend_lookup_scope_names(class_id, source_file)
        }
        fn backend_resolve_source_code(&mut self, sid: erek_abc::StringId) -> Option<Arc<str>> {
            self.inner.backend_resolve_source_code(sid)
        }
    }

    let mut s = StringPool::new();
    let ann_cls = s.get_or_intern("LTestAnn;");
    let elem_name = s.get_or_intern("payload");
    let file = File {
        version: Version::new(12, 0, 6, 0),
        checksum: 0,
        size: 0,
        file_type: FileType::Dynamic,
        strings: s,
        classes: Default::default(),
        literal_arrays: Vec::new(),
        literal_array_header_offsets: Vec::new(),
    };

    // 1. Direct `AnnotationValue::LiteralArray` propagates `LiftError::ConstPoolOverflow`.
    let direct_anns = Annotations {
        compile_time: vec![FileAnnotation {
            class_descriptor: ann_cls,
            elements: vec![AnnotationElem {
                name: elem_name,
                value: AnnotationValue::LiteralArray(vec![LiteralValue::LiteralArray(
                    LiteralArrayIdx(777),
                )]),
            }],
        }],
        ..Default::default()
    };
    let mut mock = OverflowOnNestedLitBackend {
        inner: Lifter::new(&file),
    };
    assert!(matches!(
        super::metadata::lift_annotations(&mut mock, &direct_anns),
        Err(LiftError::ConstPoolOverflow(ConstPoolOverflow))
    ));

    // 2. Nested `AnnotationValue::Array` -> `AnnotationValue::LiteralArray` also propagates
    //    `LiftError::ConstPoolOverflow` instead of degrading to `Const::Null`.
    let nested_anns = Annotations {
        compile_time: vec![FileAnnotation {
            class_descriptor: ann_cls,
            elements: vec![AnnotationElem {
                name: elem_name,
                value: AnnotationValue::Array {
                    tag: b'[',
                    values: vec![AnnotationValue::LiteralArray(vec![
                        LiteralValue::LiteralBufferIndex(LiteralArrayIdx(777)),
                    ])],
                },
            }],
        }],
        ..Default::default()
    };
    let mut mock2 = OverflowOnNestedLitBackend {
        inner: Lifter::new(&file),
    };
    assert!(matches!(
        super::metadata::lift_annotations(&mut mock2, &nested_anns),
        Err(LiftError::ConstPoolOverflow(ConstPoolOverflow))
    ));
}

#[test]
fn worker_local_const_id_boundary_and_deferred_overflow_precedence() {
    use std::collections::HashMap;
    use std::sync::atomic::AtomicUsize;

    use erek_ir::consts::ConstPoolOverflow;

    use super::LiftBackend as _;
    use super::parallel::{
        MethodLiftCtx, SharedLiftState, checked_worker_const_slot, finalize_worker_fragment,
    };
    use super::static_lift::translate::{ParStaticBackend, StaticMethodBackend as _};
    use super::static_lift::{StaticTable, finalize_static_worker_fragment};

    // 1. Direct `checked_worker_const_slot` boundary cases:
    //    `u32::MAX - 1` is the highest valid `ConstId`; `u32::MAX` (reserved sentinel)
    //    and arithmetic / `u32` event-index overflows return `None`.
    assert_eq!(
        checked_worker_const_slot(u32::MAX as usize - 1, 0, 7),
        Some((erek_ir::ConstId::new(u32::MAX - 1), 7))
    );
    assert_eq!(checked_worker_const_slot(u32::MAX as usize - 1, 1, 8), None);
    assert_eq!(checked_worker_const_slot(u32::MAX as usize, 0, 0), None);
    assert_eq!(checked_worker_const_slot(usize::MAX, 1, 0), None);
    #[cfg(target_pointer_width = "64")]
    assert_eq!(
        checked_worker_const_slot(0, 0, (u32::MAX as usize) + 1),
        None
    );

    // 2. Dynamic worker (`MethodLiftCtx`) at `base_const_len = u32::MAX - 1`:
    //    first constant allocates `ConstId(u32::MAX - 1)`; second distinct constant
    //    sets `local_const_overflow = true` instead of aliasing onto `ConstId(u32::MAX)`,
    //    and `finalize_worker_fragment` prioritizes `ConstPoolOverflow` ahead of any
    //    subsequent worker error.
    let file = File {
        version: Version::new(12, 0, 6, 0),
        checksum: 0,
        size: 0,
        file_type: FileType::Dynamic,
        strings: StringPool::new(),
        classes: Default::default(),
        literal_arrays: Vec::new(),
        literal_array_header_offsets: Vec::new(),
    };
    let mut lf = Lifter::new(&file);
    let shared = SharedLiftState {
        file: &file,
        dialect: erek_ir::Dialect::DynamicEcma,
        base_sym: &lf.module.sym,
        base_consts: &lf.module.consts,
        base_classes: &lf.module.classes,
        base_module_records: &lf.module.module_records,
        base_class_to_id: &lf.class_to_id,
        method_names: &lf.method_names,
        field_ids: &lf.field_ids,
        base_sid_to_sym: &lf.sid_to_sym,
        base_lit_cache: &lf.lit_cache,
        base_imports: &lf.module.imports,
        base_exports: &lf.module.exports,
        base_module_requests: &lf.module.module_requests,
        class_module_slots: &lf.class_module_slots,
        standalone_module_slots: &lf.standalone_module_slots,
        scope_name_fields: &lf.scope_name_fields,
        record_fidelity: false,
        lit_valid_cache: &[],
        min_err_idx: AtomicUsize::new(usize::MAX),
    };
    let mut dyn_ctx = MethodLiftCtx::new_with_base_const_len(&shared, 0, u32::MAX as usize - 1);
    let first_id = dyn_ctx.backend_const_scalar(erek_ir::Const::Int32(10));
    assert_eq!(first_id, erek_ir::ConstId::new(u32::MAX - 1));
    assert!(!dyn_ctx.local_const_overflow);

    let overflow_id = dyn_ctx.backend_const_scalar(erek_ir::Const::Int32(20));
    assert_eq!(overflow_id, erek_ir::ConstId::new(0));
    assert_ne!(overflow_id, erek_ir::ConstId::new(u32::MAX));
    assert!(dyn_ctx.local_const_overflow);

    let dyn_res = finalize_worker_fragment(
        dyn_ctx,
        Err(LiftError::InvalidRegister {
            reg: 9,
            frame_limit: 1,
        }),
    );
    assert!(matches!(
        dyn_res,
        Err(LiftError::ConstPoolOverflow(ConstPoolOverflow))
    ));

    // 3. Static worker (`ParStaticBackend`) at `base_const_len = u32::MAX - 1`:
    //    same non-aliasing guarantee and error precedence over intervening `LiftError`.
    let static_table = StaticTable {
        sid_to_class: HashMap::new(),
        primitive_pseudo_classes: HashMap::new(),
        array_elem_class: Vec::new(),
        array_prim_elem_ty: Vec::new(),
        super_class: Vec::new(),
        super_depth: Vec::new(),
        method_infos: Vec::new(),
        field_infos: Vec::new(),
        forensic_methods: HashMap::new(),
        forensic_fields: HashMap::new(),
        string_class_id: None,
        class_class_id: None,
        promise_class_id: None,
    };
    let mut static_backend = ParStaticBackend::new_with_base_const_len(
        &file,
        &static_table,
        &lf.module.consts,
        u32::MAX as usize - 1,
        &lf.sid_to_sym,
        &lf.lit_cache,
        &[],
        0,
        0,
    );
    let st_first = static_backend.intern_const(erek_ir::Const::Int32(10));
    assert_eq!(st_first, erek_ir::ConstId::new(u32::MAX - 1));
    assert!(!static_backend.local_const_overflow);

    let st_overflow = static_backend.intern_const(erek_ir::Const::Int32(20));
    assert_eq!(st_overflow, erek_ir::ConstId::new(0));
    assert_ne!(st_overflow, erek_ir::ConstId::new(u32::MAX));
    assert!(static_backend.local_const_overflow);

    let dummy_fd = erek_ir::FunctionData::with_dialect(
        erek_ir::ClassId::new(0),
        erek_ir::Sym::new(0),
        erek_ir::FunctionKind::Function,
        erek_ir::Dialect::StaticArkTS,
    );
    let st_res = finalize_static_worker_fragment(static_backend, dummy_fd, Err(LiftError::NoBody));
    assert!(matches!(
        st_res,
        Err(LiftError::ConstPoolOverflow(ConstPoolOverflow))
    ));

    // 4. Sequential `Lifter::check_const_overflow` prioritizes deferred `const_overflow`
    //    ahead of any intervening stage or method `LiftError`.
    assert!(matches!(
        lf.check_const_overflow::<()>(Err(LiftError::NoBody)),
        Err(LiftError::NoBody)
    ));
    lf.const_overflow = Some(ConstPoolOverflow);
    assert!(matches!(
        lf.check_const_overflow::<()>(Err(LiftError::NoBody)),
        Err(LiftError::ConstPoolOverflow(ConstPoolOverflow))
    ));
    assert!(matches!(
        lf.check_const_overflow(Ok(())),
        Err(LiftError::ConstPoolOverflow(ConstPoolOverflow))
    ));
}

#[test]
fn lift_lossless_forced_parallel_matches_sequential_module_and_fidelity_bit_for_bit() {
    use erek_abc::isa::StaticBytecode as S;
    use erek_abc::static_builder::{StaticAbcBuilder, StaticType, StaticTypedArray};

    // 1. Dynamic fixture with unreferenced literal array carrying an uninterned MUTF-8 string
    //    plus duplicate wire-tagged literal arrays across multiple small methods.
    let mut b = Builder::new();
    b.set_api(12, "");
    let cls = b.add_global_class();
    let proto = b.create_proto(Type::Tagged, &[]);
    let placeholder = EntityId(0);
    let EncodedCode {
        code: insns,
        inst_offsets: offs,
    } = encode_bytecodes(&[
        Bytecode::Createarraywithbuffer(Imm(0), placeholder),
        Bytecode::Createarraywithbuffer(Imm(1), placeholder),
        Bytecode::Return,
    ])
    .unwrap();

    let la0 = b.add_literal_array("la0");
    b.literal_array_add_integer(la0, 42);
    let la1 = b.add_literal_array("la1");
    b.literal_array_add_integer(la1, 77);

    for mi in 0_u32..4 {
        let m = b.class_add_method(
            cls,
            &format!("fn_{mi}"),
            proto,
            AccessFlags::PUBLIC | AccessFlags::STATIC,
            &insns,
            0,
            0,
        );
        b.relocate_code_id(
            m,
            offs[0],
            0,
            erek_abc::builder::CodeEntity::LiteralArray(la0),
        )
        .unwrap();
        b.relocate_code_id(
            m,
            offs[1],
            0,
            erek_abc::builder::CodeEntity::LiteralArray(la1),
        )
        .unwrap();
    }
    let mut dyn_file = decode(&b.finalize().unwrap()).unwrap();
    // Append an unreferenced literal array carrying a wire-only string with lone surrogate
    // MUTF-8 bytes so `WireText::RawMutf8` is exercised without perturbing `Module::sym`!
    let unref_sid = dyn_file
        .strings
        .intern_mutf8(&[b'u', b'n', b'r', b'e', b'f', 0xED, 0xA0, 0x80]);
    dyn_file.literal_arrays.push(LiteralArray {
        source_offset: Some(0xDEAD),
        values: vec![
            LiteralValue::EtsImplements(unref_sid),
            LiteralValue::Integer8(42),
            LiteralValue::NullValue(0x7F),
            LiteralValue::Accessor(0x03),
        ],
    });

    let seq_opts = LiftOptions {
        retain_tail_capacity: false,
        parallel: false,
        ..LiftOptions::default()
    };
    let plain_dyn = lift_file_with_options(&dyn_file, &seq_opts).expect("plain dynamic lift");
    let seq_dyn = lift_lossless(&dyn_file, &seq_opts).expect("sequential dynamic lift_lossless");
    let par_dyn = lift_lossless_forced_parallel(&dyn_file, false)
        .expect("forced-parallel dynamic lift_lossless");

    assert_eq!(modules_structurally_eq(&plain_dyn, &seq_dyn.module), Ok(()));
    assert_eq!(plain_dyn.sym.len(), seq_dyn.module.sym.len());
    assert_eq!(plain_dyn.consts.len(), seq_dyn.module.consts.len());
    assert_eq!(
        modules_structurally_eq(&seq_dyn.module, &par_dyn.module),
        Ok(())
    );
    assert_eq!(seq_dyn.fidelity, par_dyn.fidelity);

    // 2. Static `0.1.0.7` fixture with small methods exercised through `lift_lossless_forced_parallel`.
    let mut sb = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let glob = sb.add_class("Lcom/example/ETSGLOBAL;", AccessFlags::PUBLIC);
    let i32_arr = sb.add_region_only_external_class("[I");
    let st_la0 = sb.add_typed_literal_array(StaticTypedArray::I32(vec![10, 20]));
    let st_la1 = sb.add_typed_literal_array(StaticTypedArray::I32(vec![30, 40]));
    let p_arr = sb.add_proto(StaticType::Reference(i32_arr), &[]);
    for mi in 0_u32..4 {
        let m = sb.add_method(
            glob,
            &format!("st_fn_{mi}"),
            p_arr,
            AccessFlags::PUBLIC | AccessFlags::STATIC,
        );
        let la = if mi.is_multiple_of(2) { st_la0 } else { st_la1 };
        sb.method_set_body(
            m,
            1,
            0,
            &[
                S::LdaConst(Reg(0), la.entity_id()),
                S::LdaObj(Reg(0)),
                S::ReturnObj,
            ],
        )
        .unwrap();
    }
    let mut st_file = decode(&sb.finalize().unwrap()).unwrap();
    let st_unref_sid = st_file.strings.get_or_intern("Lcom/example/UnrefIface;");
    st_file.literal_arrays.push(LiteralArray {
        source_offset: Some(0xBEEF),
        values: vec![
            LiteralValue::EtsImplements(st_unref_sid),
            LiteralValue::AsyncMethod(MethodIdx(0)),
        ],
    });

    let plain_st = lift_file_with_options(&st_file, &seq_opts).expect("plain static lift");
    let seq_st = lift_lossless(&st_file, &seq_opts).expect("sequential static lift_lossless");
    let par_st = lift_lossless_forced_parallel(&st_file, false)
        .expect("forced-parallel static lift_lossless");

    assert_eq!(modules_structurally_eq(&plain_st, &seq_st.module), Ok(()));
    assert_eq!(plain_st.sym.len(), seq_st.module.sym.len());
    assert_eq!(plain_st.consts.len(), seq_st.module.consts.len());
    assert_eq!(
        modules_structurally_eq(&seq_st.module, &par_st.module),
        Ok(())
    );
    assert_eq!(seq_st.fidelity, par_st.fidelity);
}

#[test]
fn super_by_index_is_a_hard_error() {
    use super::translate::{SuperKeyForm, super_key};

    assert!(matches!(
        super_key(SuperKeyForm::Index(3)),
        Err(LiftError::UnsupportedSuperByIndex)
    ));
    let name = erek_ir::Sym::new(0);
    assert!(super_key(SuperKeyForm::Name(name)).is_ok());
    assert!(super_key(SuperKeyForm::Dynamic(erek_ir::ValueId::new(0))).is_ok());
}

#[test]
fn literal_value_bigint_and_async_method_lift_and_do_not_alias_in_base_entity_index() {
    use crate::lower::LowerError;
    use crate::lower::lower_function;
    use crate::lower::method_body::to_method_body;
    use erek_abc::isa::{Bytecode, EntityId, EntityKind, Imm};
    use erek_abc::{
        AccessFlags, Class, EntityRef, File, FileType, FunctionKind as FileFunctionKind,
        LiteralArray, LiteralArrayIdx, LiteralValue, Method, MethodBody, MethodCode, MethodIdx,
        SourceLang as FileSourceLang, StringPool, Version,
    };
    use erek_ir::{Const, ConstId, FuncId, LitMethodKind, Module, Op, verify_module};

    let literal_consumer_file =
        |bytecodes: Vec<Bytecode>, arrays: Vec<Vec<LiteralValue>>| -> File {
            let mut strings = StringPool::default();
            let desc = strings.get_or_intern("LK;");
            let f_name = strings.get_or_intern("f");
            let method = Method {
                name: f_name,
                offset: 0,
                access_flags: AccessFlags::PUBLIC,
                function_kind: FileFunctionKind::None,
                source_lang: FileSourceLang::EcmaScript,
                is_external: false,
                return_type: None,
                arg_types: Vec::new(),
                body: Some(MethodBody {
                    num_vregs: 1,
                    num_args: 0,
                    code: MethodCode::Decoded(bytecodes),
                    entities: HashMap::new().into(),
                    try_blocks: Vec::new(),
                    ic_size: None,
                }),
                annotations: Default::default(),
                param_annotations: Default::default(),
                debug: None,
            };
            let class = Class {
                descriptor: desc,
                name: desc,
                access_flags: AccessFlags::PUBLIC,
                source_lang: FileSourceLang::EcmaScript,
                source_file: None,
                is_external: false,
                super_class: None,
                interfaces: Vec::new(),
                methods: vec![method],
                fields: Vec::new(),
                annotations: Default::default(),
            };
            File {
                version: Version::new(12, 0, 6, 0),
                checksum: 0,
                size: 0,
                file_type: FileType::Dynamic,
                strings,
                classes: [(desc, class)].into_iter().collect(),
                literal_arrays: arrays.into_iter().map(LiteralArray::new).collect(),
                literal_array_header_offsets: Vec::new(),
            }
        };

    let lifted_array_shape = |file: &File| -> (Module, ConstId) {
        let m = lift_file(file).expect("lift");
        assert!(verify_module(&m).errors.is_empty());
        let alloc = m
            .insts
            .iter()
            .find(|i| matches!(i.op, Op::AllocArray { shape: Some(_) }))
            .expect("AllocArray emitted");
        let Op::AllocArray { shape: Some(shape) } = alloc.op else {
            unreachable!()
        };
        (m, shape)
    };

    // 1. `LiteralValue::BigInt` lifts to `Const::Int64` and resolves back to its
    //    pre-existing `LiteralArrayIdx` through `BaseEntityIndex`.
    let mut bigint_file = literal_consumer_file(
        vec![
            Bytecode::Createarraywithbuffer(Imm(0), EntityId(0)),
            Bytecode::Return,
        ],
        vec![vec![
            LiteralValue::BigInt(i64::MIN),
            LiteralValue::BigInt(-42),
            LiteralValue::BigInt(i64::MAX),
        ]],
    );
    bigint_file.classes.values_mut().next().unwrap().methods[0]
        .body
        .as_mut()
        .unwrap()
        .entities
        .insert(
            (EntityKind::LiteralarrayId, 0),
            EntityRef::LiteralArray(LiteralArrayIdx(0)),
        );

    let (mut m_bi, shape_bi) = lifted_array_shape(&bigint_file);
    let c_min = m_bi.consts.intern(Const::Int64(i64::MIN));
    let c_neg = m_bi.consts.intern(Const::Int64(-42));
    let c_max = m_bi.consts.intern(Const::Int64(i64::MAX));
    assert_eq!(
        m_bi.consts.get(shape_bi),
        Some(erek_ir::ConstView::ArrayLiteral(&[c_min, c_neg, c_max])),
    );

    let lowered_bi = lower_function(&m_bi, FuncId::new(0))
        .expect("lower function referencing pre-existing BigInt literal array");
    let body_bi = to_method_body(&m_bi, FuncId::new(0), &lowered_bi, &bigint_file)
        .expect("relocate pre-existing BigInt literal array");
    assert_eq!(
        body_bi.entities.get(&(EntityKind::LiteralarrayId, 0)),
        Some(&EntityRef::LiteralArray(LiteralArrayIdx(0))),
    );

    // 2. `BaseEntityIndex` keeps `LiteralValue::AsyncMethod` strictly distinct from
    //    `LiteralValue::Method`.
    let mut non_alias_file = literal_consumer_file(
        vec![
            Bytecode::Createarraywithbuffer(Imm(0), EntityId(0)),
            Bytecode::Return,
        ],
        vec![
            vec![LiteralValue::AsyncMethod(MethodIdx(0))],
            vec![LiteralValue::Method(MethodIdx(0))],
        ],
    );
    non_alias_file.classes.values_mut().next().unwrap().methods[0]
        .body
        .as_mut()
        .unwrap()
        .entities
        .insert(
            (EntityKind::LiteralarrayId, 0),
            EntityRef::LiteralArray(LiteralArrayIdx(1)),
        );

    let (mut m_method, shape_method) = lifted_array_shape(&non_alias_file);
    let c_mref = m_method.consts.intern(Const::method_ref_with_kind(
        FuncId::new(0),
        LitMethodKind::Method,
    ));
    assert_eq!(
        m_method.consts.get(shape_method),
        Some(erek_ir::ConstView::ArrayLiteral(&[c_mref])),
    );
    let lowered_m = lower_function(&m_method, FuncId::new(0)).expect("lower plain Method array");
    let body_m = to_method_body(&m_method, FuncId::new(0), &lowered_m, &non_alias_file)
        .expect("resolve plain Method array past leading AsyncMethod slot");
    assert_eq!(
        body_m.entities.get(&(EntityKind::LiteralarrayId, 0)),
        Some(&EntityRef::LiteralArray(LiteralArrayIdx(1))),
        "BaseEntityIndex must select slot 1 (Method) and never alias slot 0 (AsyncMethod)"
    );

    // And when a file contains ONLY `[AsyncMethod(0)]`, `to_method_body` rejects
    // a plain `LitMethodKind::Method` array as `UntraceableEntity(LiteralarrayId)`.
    let mut async_only_file = non_alias_file;
    async_only_file.literal_arrays.truncate(1);
    let alias_err = to_method_body(&m_method, FuncId::new(0), &lowered_m, &async_only_file)
        .expect_err("plain Method shape must not alias AsyncMethod-only literal array");
    assert!(matches!(
        alias_err,
        LowerError::UntraceableEntity {
            kind: EntityKind::LiteralarrayId,
            ..
        }
    ));

    // 3. Out-of-range `AsyncMethod(MethodIdx)` fails cleanly with `LiftError::UnresolvedEntity`.
    let bad_file = literal_consumer_file(
        vec![
            Bytecode::DeprecatedCreatearraywithbuffer(Imm(0)),
            Bytecode::Returnundefined,
        ],
        vec![vec![LiteralValue::AsyncMethod(MethodIdx(99))]],
    );
    let err = lift_file(&bad_file).expect_err("out-of-range AsyncMethod index");
    assert!(
        matches!(err, LiftError::UnresolvedEntity(99)),
        "got {err:?}"
    );
}

#[test]
fn forced_parallel_report_and_lossless_match_sequential_with_forensic_and_spans() {
    use super::{
        LiftDiagnosticKind, LiftOptions, lift_file_report, lift_file_report_forced_parallel,
        lift_lossless, lift_lossless_with_options_forced_parallel,
    };
    use erek_abc::isa::{Bytecode, Imm, Reg, StaticBytecode, encode as encode_dyn};
    use erek_abc::static_builder::{StaticAbcBuilder, StaticType};
    use erek_abc::{AccessFlags, Builder, Type, decode};

    let opts = LiftOptions {
        retain_tail_capacity: false,
        parallel: false,
        forensic: true,
        capture_bytecode_spans: true,
    };
    let par_opts = LiftOptions {
        parallel: true,
        ..opts
    };

    // 1. Small dynamic fixture with forced parallel.
    let mut b = Builder::new();
    b.set_api(12, "");
    let cls = b.add_global_class();
    let proto = b.create_proto(Type::Void, &[]);
    let code = encode_dyn(&[
        Bytecode::Ldai(Imm(9)),
        Bytecode::Sta(Reg(0)),
        Bytecode::Return,
    ])
    .unwrap()
    .code;
    b.class_add_method(cls, "m0", proto, AccessFlags::STATIC, &code, 1, 3);
    b.class_add_method(cls, "m1", proto, AccessFlags::STATIC, &code, 1, 3);
    let mut dyn_file = decode(&b.finalize().unwrap()).unwrap();
    dyn_file.classes.values_mut().next().unwrap().methods[1].body = None;

    let seq_rep = lift_file_report(&dyn_file, &opts).unwrap();
    let par_rep = lift_file_report_forced_parallel(&dyn_file, &par_opts).unwrap();
    assert_eq!(
        modules_structurally_eq(&seq_rep.module, &par_rep.module),
        Ok(())
    );
    assert_eq!(seq_rep.diagnostics, par_rep.diagnostics);
    assert_eq!(seq_rep.diagnostics.len(), 1);
    assert_eq!(
        seq_rep.diagnostics[0].kind,
        LiftDiagnosticKind::MissingBodyStubbed
    );
    assert_eq!(seq_rep.bytecode_spans, par_rep.bytecode_spans);

    let seq_ll = lift_lossless(&dyn_file, &opts).unwrap();
    let par_ll = lift_lossless_with_options_forced_parallel(&dyn_file, &par_opts).unwrap();
    assert_eq!(seq_ll.diagnostics, par_ll.diagnostics);
    assert_eq!(seq_ll.bytecode_spans, par_ll.bytecode_spans);
    assert_eq!(seq_ll.fidelity, par_ll.fidelity);

    // 2. Small static fixture with forced parallel.
    let mut sb = StaticAbcBuilder::new();
    let scls = sb.add_class("Lpkg/Small;", AccessFlags::PUBLIC | AccessFlags::ABSTRACT);
    let sp = sb.add_proto(StaticType::Void, &[]);
    let sm0 = sb.add_method(
        scls,
        "a_abs",
        sp,
        AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
    );
    sb.method_set_body(sm0, 0, 1, &[StaticBytecode::ReturnVoid])
        .unwrap();
    let sm1 = sb.add_method(scls, "b_ok", sp, AccessFlags::PUBLIC | AccessFlags::STATIC);
    sb.method_set_body(sm1, 0, 0, &[StaticBytecode::ReturnVoid])
        .unwrap();
    let st_file = decode(&sb.finalize().unwrap()).unwrap();

    let st_seq_rep = lift_file_report(&st_file, &opts).unwrap();
    let st_par_rep = lift_file_report_forced_parallel(&st_file, &par_opts).unwrap();
    assert_eq!(
        modules_structurally_eq(&st_seq_rep.module, &st_par_rep.module),
        Ok(())
    );
    assert_eq!(st_seq_rep.diagnostics, st_par_rep.diagnostics);
    assert_eq!(
        st_seq_rep.diagnostics[0].kind,
        LiftDiagnosticKind::DeclarationBodyStripped
    );
    assert_eq!(st_seq_rep.bytecode_spans, st_par_rep.bytecode_spans);

    let st_seq_ll = lift_lossless(&st_file, &opts).unwrap();
    let st_par_ll = lift_lossless_with_options_forced_parallel(&st_file, &par_opts).unwrap();
    assert_eq!(st_seq_ll.diagnostics, st_par_ll.diagnostics);
    assert_eq!(st_seq_ll.bytecode_spans, st_par_ll.bytecode_spans);
    assert_eq!(st_seq_ll.fidelity, st_par_ll.fidelity);
}

#[test]
fn build_bytecode_provenance_propagates_capacity_and_id_overflows_with_typed_source() {
    use erek_ir::{FuncId, InstId, Module};
    use std::error::Error as _;

    let module = Module::new();
    let max_slots = (i32::MAX as usize) / 12;

    // 1. Pre-allocation beyond portable `MAX_PROVENANCE_SLOTS` (`(i32::MAX / 12) + 1`)
    //    must reject immediately without allocating.
    let cap_err =
        super::build_bytecode_provenance(max_slots + 1, std::iter::empty(), &module, false)
            .expect_err("inst_capacity > MAX_PROVENANCE_SLOTS must return ProvenanceOverflow");
    assert!(matches!(
        cap_err,
        LiftError::ProvenanceOverflow(erek_ir::provenance::ProvenanceOverflow)
    ));
    assert!(
        cap_err
            .source()
            .and_then(|s| s.downcast_ref::<erek_ir::provenance::ProvenanceOverflow>())
            .is_some(),
        "LiftError::ProvenanceOverflow must preserve typed #[source] ProvenanceOverflow"
    );

    // 2. `InstId` at slot `max_slots` (`min_len = max_slots + 1`), `InstId(u32::MAX)`,
    //    and `FuncId(u32::MAX)` must all return `Err(LiftError::ProvenanceOverflow)` via `try_set`.
    let boundary_iid = InstId::new((i32::MAX as u32) / 12);
    let valid_fid = FuncId::new(0);
    for (iid, fid) in [
        (boundary_iid, valid_fid),
        (InstId::new(u32::MAX), valid_fid),
        (InstId::new(0), FuncId::new(u32::MAX)),
    ] {
        let err = super::build_bytecode_provenance(
            0,
            [(iid, erek_ir::BytecodeSpan::new(fid, 0, 1))],
            &module,
            false,
        )
        .expect_err("out-of-budget or sentinel IDs must return ProvenanceOverflow");
        assert!(matches!(
            err,
            LiftError::ProvenanceOverflow(erek_ir::provenance::ProvenanceOverflow)
        ));
    }
}

#[test]
fn partition_parallel_windows_bounds_method_count_insn_volume_and_oversized_singletons() {
    use super::parallel::{
        PARALLEL_WINDOW_MAX_METHODS, PARALLEL_WINDOW_TARGET_INSNS, partition_parallel_windows,
    };

    assert_eq!(
        partition_parallel_windows(
            0,
            PARALLEL_WINDOW_MAX_METHODS,
            PARALLEL_WINDOW_TARGET_INSNS,
            |_| 10
        ),
        (Vec::new(), 0)
    );

    // Single window when total methods and insns fit inside default bounds.
    let (single, sum_single) = partition_parallel_windows(
        40,
        PARALLEL_WINDOW_MAX_METHODS,
        PARALLEL_WINDOW_TARGET_INSNS,
        |_| 30,
    );
    assert_eq!(single, vec![(0, 40)]);
    assert_eq!(sum_single, 1_200);

    // Cut strictly by `max_window_methods = 5` when per-method insns are tiny (`2` each).
    let (by_count, sum_count) = partition_parallel_windows(12, 5, 16, |_| 2);
    assert_eq!(by_count, vec![(0, 5), (5, 10), (10, 12)]);
    assert_eq!(sum_count, 24);

    // Cut strictly by `target_window_insns = 16` (`6 + 6 + 6 = 18 >= 16` -> 3 methods/window).
    let (by_insns, sum_insns) = partition_parallel_windows(10, 5, 16, |_| 6);
    assert_eq!(by_insns, vec![(0, 3), (3, 6), (6, 9), (9, 10)]);
    assert_eq!(sum_insns, 60);

    // Oversized single method (`300_000` insns) at window start forms a 1-method window.
    let sizes = [8usize, 8, 300_000, 5, 5, 5, 5];
    let (mixed, sum_mixed) = partition_parallel_windows(sizes.len(), 5, 16, |i| sizes[i]);
    assert_eq!(mixed, vec![(0, 2), (2, 3), (3, 7)]);
    assert_eq!(sum_mixed, 300_036);

    // Degenerate zero thresholds still guarantee forward progress of 1 method per window.
    let (degen, sum_degen) = partition_parallel_windows(4, 0, 0, |i| i + 1);
    assert_eq!(degen, vec![(0, 1), (1, 2), (2, 3), (3, 4)]);
    assert_eq!(sum_degen, 10);
}

/// Build a 40-method (`> 1,100` bytecodes) multi-class dynamic `.abc` container
/// that exceeds production parallel thresholds (`>= 32` methods, `>= 1,024`
/// bytecodes) AND partitions into `>= 25` windows under `(5, 16)` (mixing
/// 3-insn count-capped batches with 36-insn volume-capped methods, shared &
/// window-late literal arrays, foreign catch classes, cross-window `SymStr`
/// `"[[HomeObject]]"` vs. file-string `StringId` memo updates, and debug info).
fn build_windowed_dynamic_abc_bytes() -> Vec<u8> {
    use erek_abc::builder::CodeEntity;

    let placeholder = EntityId(u16::MAX as u32);
    let mut b = Builder::new();
    b.set_api(12, "");
    let proto = b.create_proto(Type::Void, &[]);

    let shared_lit_early = b.add_literal_array("shared_early");
    let s_early_0 = b.add_string("win_shared_early_0");
    let s_early_1 = b.add_string("win_shared_early_1");
    b.literal_array_add_string(shared_lit_early, s_early_0);
    b.literal_array_add_string(shared_lit_early, s_early_1);
    b.literal_array_add_integer(shared_lit_early, 101);

    let shared_lit_late = b.add_literal_array("shared_late");
    let s_late_0 = b.add_string("win_shared_late_0");
    b.literal_array_add_string(shared_lit_late, s_late_0);
    b.literal_array_add_integer(shared_lit_late, 202);

    let home_obj_str = b.add_string("[[HomeObject]]");
    let shared_greeting = b.add_string("hello_across_windows");
    let foreign_err_a = b.add_foreign_class("Lforeign/WinErrA;");
    let foreign_err_b = b.add_foreign_class("Lforeign/WinErrB;");

    // 4 classes × 10 methods = 40 methods.
    // Methods 0..5 (cls 0 m 0..5) and 20..25 (cls 2 m 0..5) are 3-insn methods
    // so `(max_window_methods = 5, target_window_insns = 16)` forms 5-method
    // count-capped windows (`5 * 3 = 15 < 16`), while the remaining 30 methods
    // carry 36 bytecodes each (`>= 16`, volume-capped windows).
    for cls_idx in 0..4u32 {
        let cls = b.add_class(&format!("Lpkg/WinMod{cls_idx};"));
        for m_idx in 0..10u32 {
            let global_idx = cls_idx * 10 + m_idx;
            if (0..5).contains(&global_idx) || (20..25).contains(&global_idx) {
                if global_idx == 0 {
                    // Interns `"[[HomeObject]]"` via `SymStr` in window 0 before any
                    // method references `home_obj_str` via `StringId` in later windows.
                    let EncodedCode { code, .. } = encode_bytecodes(&[
                        Bytecode::DeprecatedLdhomeobject,
                        Bytecode::Sta(Reg(0)),
                        Bytecode::Return,
                    ])
                    .unwrap();
                    b.class_add_method(
                        cls,
                        &format!("m_{m_idx:02}"),
                        proto,
                        AccessFlags::PUBLIC | AccessFlags::STATIC,
                        &code,
                        2,
                        4,
                    );
                } else {
                    let EncodedCode {
                        code,
                        inst_offsets: offs,
                    } = encode_bytecodes(&[
                        Bytecode::LdaStr(placeholder),
                        Bytecode::Add2(Imm(0), Reg(4)),
                        Bytecode::Return,
                    ])
                    .unwrap();
                    let mh = b.class_add_method(
                        cls,
                        &format!("m_{m_idx:02}"),
                        proto,
                        AccessFlags::PUBLIC | AccessFlags::STATIC,
                        &code,
                        2,
                        4,
                    );
                    let str_target = if global_idx == 21 {
                        home_obj_str
                    } else {
                        shared_greeting
                    };
                    b.relocate_code_id(mh, offs[0], 0, CodeEntity::String(str_target))
                        .unwrap();
                }
            } else {
                let ord = i64::from(global_idx);
                let prop_str = b.add_string(&format!("win_prop_{global_idx}"));
                let mut insns = Vec::with_capacity(36);
                insns.push(Bytecode::Createarraywithbuffer(Imm(0), placeholder)); // 0
                insns.push(Bytecode::Sta(Reg(0))); // 1
                insns.push(Bytecode::Lda(Reg(4))); // 2 (arg0)
                insns.push(Bytecode::Jeqz(Label(8))); // 3 -> else at 8
                insns.push(Bytecode::Ldai(Imm(ord))); // 4
                insns.push(Bytecode::Ldobjbyname(Imm(0), placeholder)); // 5
                insns.push(Bytecode::Sta(Reg(1))); // 6
                insns.push(Bytecode::Jmp(Label(11))); // 7 -> join at 11
                insns.push(Bytecode::Ldai(Imm(ord + 100))); // 8
                insns.push(Bytecode::Add2(Imm(1), Reg(0))); // 9
                insns.push(Bytecode::Sta(Reg(1))); // 10
                for step in 0..5i64 {
                    insns.push(Bytecode::Lda(Reg(1)));
                    insns.push(Bytecode::Ldai(Imm(step + 1)));
                    insns.push(Bytecode::Add2(Imm(2), Reg(1)));
                    insns.push(Bytecode::Sta(Reg(1)));
                }
                let catch_pc_idx = insns.len() + 2;
                insns.push(Bytecode::Lda(Reg(1)));
                insns.push(Bytecode::Return);
                insns.push(Bytecode::Sta(Reg(2))); // catch handler
                insns.push(Bytecode::Lda(Reg(2)));
                insns.push(Bytecode::Return);

                let EncodedCode {
                    code,
                    inst_offsets: offs,
                } = encode_bytecodes(&insns).unwrap();
                let code_h = b.create_code(&code, 4, 4);
                let catch_ty = if global_idx % 2 == 0 {
                    Some(foreign_err_a)
                } else {
                    Some(foreign_err_b)
                };
                let handler_off = offs[catch_pc_idx];
                b.code_add_try_block(
                    code_h,
                    offs[0],
                    offs[catch_pc_idx - 2] - offs[0],
                    &[CatchBlockDef {
                        type_class: catch_ty,
                        handler_pc: handler_off,
                        code_size: code.len() as u32 - handler_off,
                    }],
                );
                let mh = b.class_add_method(
                    cls,
                    &format!("m_{m_idx:02}"),
                    proto,
                    AccessFlags::PUBLIC | AccessFlags::STATIC,
                    &[],
                    0,
                    0,
                );
                b.method_set_code(mh, code_h);
                let lit_target = if global_idx < 18 {
                    shared_lit_early
                } else {
                    shared_lit_late
                };
                b.relocate_code_id(mh, offs[0], 0, CodeEntity::LiteralArray(lit_target))
                    .unwrap();
                b.relocate_code_id(mh, offs[5], 0, CodeEntity::String(prop_str))
                    .unwrap();
            }
        }
    }

    b.finalize().unwrap()
}

/// Build a 40-method (`> 1,100` bytecodes) multi-class static ArkTS 1.2
/// (`0.1.0.7`) `.abc` container exceeding production parallel thresholds and
/// spanning `>= 25` windows under `(max_window_methods = 5, target_window_insns = 16)`.
fn build_windowed_static_abc_bytes() -> Vec<u8> {
    use erek_abc::isa::StaticBytecode as S;
    use erek_abc::static_builder::{
        StaticAbcBuilder, StaticMethodDebugDef, StaticType, StaticTypedArray,
    };

    let mut b = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let str_cls = b.add_external_class("Lstd/core/String;");
    let _i32_arr = b.add_region_only_external_class("[I");
    let src_file = b.intern_string("windowed.ets");
    let src_code = b.intern_string("export function compute(v: int): int { return v + 1; }\n");
    let p_v = b.intern_string("v");
    let shared_str = b.intern_string("static_shared_across_windows");

    let lit_early = b.add_typed_literal_array(StaticTypedArray::I32(vec![11, 22, 33]));
    let lit_late = b.add_typed_literal_array(StaticTypedArray::I32(vec![44, 55, 66, 77]));

    let p_str = b.add_proto(StaticType::Reference(str_cls), &[]);
    let p_i32 = b.add_proto(StaticType::I32, &[StaticType::I32]);

    let classes = [
        b.add_class("Lcom/example/ETSGLOBAL;", AccessFlags::PUBLIC),
        b.add_class("Lcom/example/Svc0;", AccessFlags::PUBLIC),
        b.add_class("Lcom/example/Svc1;", AccessFlags::PUBLIC),
        b.add_class("Lcom/example/Svc2;", AccessFlags::PUBLIC),
    ];

    for (cls_idx, &cls) in classes.iter().enumerate() {
        for m_idx in 0..10u32 {
            let global_idx = (cls_idx as u32) * 10 + m_idx;
            if (0..5).contains(&global_idx) || (20..25).contains(&global_idx) {
                let m = b.add_method(
                    cls,
                    &format!("m_{m_idx:02}"),
                    p_str,
                    AccessFlags::PUBLIC | AccessFlags::STATIC,
                );
                b.method_set_body(
                    m,
                    1,
                    0,
                    &[
                        S::LdaStr(shared_str.entity_id()),
                        S::StaObj(Reg(0)),
                        S::ReturnObj,
                    ],
                )
                .unwrap();
            } else {
                let ord = i64::from(global_idx);
                let lit = if global_idx < 18 { lit_early } else { lit_late };
                let mut insns = Vec::with_capacity(37);
                insns.push(S::LdaConst(Reg(0), lit.entity_id())); // 0
                insns.push(S::Lda(Reg(3))); // 1 (`arg0` at `num_vregs = 3`)
                insns.push(S::Jeqz(Label(6))); // 2 -> else at 6
                insns.push(S::Addi(Imm(ord + 1))); // 3
                insns.push(S::Sta(Reg(1))); // 4
                insns.push(S::Jmp(Label(8))); // 5 -> join at 8
                insns.push(S::Movi(Reg(1), Imm(ord + 50))); // 6
                insns.push(S::Lda(Reg(1))); // 7
                for step in 0..9i64 {
                    insns.push(S::Lda(Reg(1)));
                    insns.push(S::Addi(Imm(step + 1)));
                    insns.push(S::Sta(Reg(1)));
                }
                insns.push(S::Lda(Reg(1)));
                insns.push(S::Return);

                let m = b.add_method(
                    cls,
                    &format!("m_{m_idx:02}"),
                    p_i32,
                    AccessFlags::PUBLIC | AccessFlags::STATIC,
                );
                b.method_set_body(m, 3, 1, &insns).unwrap();
                b.method_set_debug_info(
                    m,
                    StaticMethodDebugDef {
                        line_start: 10 + global_idx,
                        source_file: Some(src_file),
                        source_code: Some(src_code),
                        param_names: vec![p_v],
                        lines: vec![(0, 10 + global_idx), (3, 11 + global_idx)],
                        columns: vec![(0, 4)],
                        locals: Vec::new(),
                    },
                );
            }
        }
    }

    b.finalize().unwrap()
}

#[test]
fn dynamic_windowed_parallel_lifting_matches_sequential_module_fidelity_forensic_and_spans() {
    use super::parallel::partition_parallel_windows;
    use super::{
        LiftDiagnosticKind, lift_file_report, lift_file_report_windowed_parallel, lift_lossless,
        lift_lossless_windowed_parallel,
    };

    let raw_bytes: Arc<[u8]> = build_windowed_dynamic_abc_bytes().into();
    let lazy_clean = decode_lazy(Arc::clone(&raw_bytes)).unwrap();
    let mut forensic_file = decode(&raw_bytes).unwrap();

    // Attach shared `source_code` debug info + forensic anomalies in distinct windows:
    // - Class 0 method 2 (`func_idx = 2`, window 0): external method with body -> `DeclarationBodyStripped`
    // - Class 1 method 3 (`func_idx = 13`, middle window): missing body -> `MissingBodyStubbed`
    // - Class 2 method 7 (`func_idx = 27`, later window): empty body -> `EmptyBodyStubbed`
    // - Class 3 method 4 (`func_idx = 34`, final windows): out-of-bounds CatchBlock -> `InvalidExceptionHandlersFiltered`
    let shared_src_sid = forensic_file
        .strings
        .get_or_intern("export function win(x) { return x; }\n");
    let sf_sid = forensic_file.strings.get_or_intern("win_mod.ts");
    let cls_keys: Vec<_> = forensic_file
        .classes
        .iter()
        .filter(|(_, c)| !c.methods.is_empty())
        .map(|(&k, _)| k)
        .collect();
    assert_eq!(cls_keys.len(), 4);

    for (ci, &ck) in cls_keys.iter().enumerate() {
        let cls = forensic_file.classes.get_mut(&ck).unwrap();
        for (mi, m) in cls.methods.iter_mut().enumerate() {
            m.debug = Some(MethodDebugInfo {
                source_file: Some(sf_sid),
                source_code: Some(shared_src_sid),
                line_table: vec![LineEntry {
                    index: 0,
                    line: (ci * 20 + mi + 1) as u32,
                }],
                column_table: vec![ColumnEntry {
                    index: 0,
                    column: 2,
                }],
                local_vars: Vec::new(),
                params: Vec::new(),
            });
        }
    }
    forensic_file.classes.get_mut(&cls_keys[0]).unwrap().methods[2].is_external = true;
    forensic_file.classes.get_mut(&cls_keys[1]).unwrap().methods[3].body = None;
    forensic_file.classes.get_mut(&cls_keys[2]).unwrap().methods[7]
        .body
        .as_mut()
        .unwrap()
        .code = MethodCode::Decoded(Vec::new());
    forensic_file.classes.get_mut(&cls_keys[3]).unwrap().methods[4]
        .body
        .as_mut()
        .unwrap()
        .try_blocks
        .push(TryBlock {
            start: 999,
            len: 5,
            catches: vec![CatchBlock {
                type_class: None,
                handler: 0,
                len: 1,
            }],
        });

    let methods_vec: Vec<_> = forensic_file.all_methods().map(|(_, m)| m).collect();
    assert_eq!(methods_vec.len(), 40);
    let (windows, total_insns) = partition_parallel_windows(methods_vec.len(), 5, 16, |idx| {
        methods_vec[idx].body.as_ref().map_or(0, |b| b.insn_count())
    });
    assert!(
        windows.len() >= 6,
        "expected >= 6 windows under (5, 16), got {}",
        windows.len()
    );
    assert!(total_insns >= 1_024);

    for target_file in [&lazy_clean, &forensic_file] {
        let seq_opts = LiftOptions {
            retain_tail_capacity: false,
            parallel: false,
            forensic: true,
            capture_bytecode_spans: true,
        };
        let default_par_opts = LiftOptions {
            parallel: true,
            ..seq_opts
        };

        let seq_rep = lift_file_report(target_file, &seq_opts).unwrap();
        let def_rep = lift_file_report(target_file, &default_par_opts).unwrap();
        assert!(erek_ir::verify_module(&seq_rep.module).is_ok());
        assert_eq!(
            modules_structurally_eq(&seq_rep.module, &def_rep.module),
            Ok(())
        );
        assert_eq!(seq_rep.diagnostics, def_rep.diagnostics);
        assert_eq!(seq_rep.bytecode_spans, def_rep.bytecode_spans);
        assert!(seq_rep.bytecode_spans.is_some());

        let seq_ll = lift_lossless(target_file, &seq_opts).unwrap();
        let def_ll = lift_lossless(target_file, &default_par_opts).unwrap();
        assert_eq!(
            modules_structurally_eq(&seq_ll.module, &def_ll.module),
            Ok(())
        );
        assert_eq!(seq_ll.fidelity, def_ll.fidelity);
        assert_eq!(seq_ll.diagnostics, def_ll.diagnostics);
        assert_eq!(seq_ll.bytecode_spans, def_ll.bytecode_spans);

        for threads in [1usize, 2, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .stack_size(256 * 1024)
                .build()
                .unwrap();
            for retain in [false, true] {
                let win_opts = LiftOptions {
                    retain_tail_capacity: retain,
                    parallel: true,
                    forensic: true,
                    capture_bytecode_spans: true,
                };
                let (win_rep, win_ll) = pool.install(|| {
                    (
                        lift_file_report_windowed_parallel(target_file, &win_opts, 5, 16).unwrap(),
                        lift_lossless_windowed_parallel(target_file, &win_opts, 5, 16).unwrap(),
                    )
                });
                assert!(erek_ir::verify_module(&win_rep.module).is_ok());
                assert_eq!(
                    modules_structurally_eq(&seq_rep.module, &win_rep.module),
                    Ok(()),
                    "dynamic report diverged at threads={threads}, retain={retain}"
                );
                assert_eq!(seq_rep.module.sym.len(), win_rep.module.sym.len());
                assert_eq!(seq_rep.module.consts.len(), win_rep.module.consts.len());
                assert_eq!(
                    seq_rep.module.consts.list_arena_len(),
                    win_rep.module.consts.list_arena_len()
                );
                assert_eq!(
                    seq_rep.module.consts.property_arena_len(),
                    win_rep.module.consts.property_arena_len()
                );
                assert_eq!(seq_rep.diagnostics, win_rep.diagnostics);
                assert_eq!(seq_rep.bytecode_spans, win_rep.bytecode_spans);

                assert_eq!(
                    modules_structurally_eq(&seq_ll.module, &win_ll.module),
                    Ok(())
                );
                assert_eq!(seq_ll.fidelity, win_ll.fidelity);
                assert_eq!(seq_ll.diagnostics, win_ll.diagnostics);
                assert_eq!(seq_ll.bytecode_spans, win_ll.bytecode_spans);

                if retain {
                    assert!(win_rep.module.blocks.capacity() > win_rep.module.blocks.len());
                    assert!(win_rep.module.insts.capacity() > win_rep.module.insts.len());
                    assert!(win_rep.module.values.capacity() > win_rep.module.values.len());
                } else {
                    assert_eq!(
                        win_rep.module.blocks.capacity(),
                        win_rep.module.blocks.len()
                    );
                    assert_eq!(win_rep.module.insts.capacity(), win_rep.module.insts.len());
                    assert_eq!(
                        win_rep.module.values.capacity(),
                        win_rep.module.values.len()
                    );
                }
            }
        }
    }

    // Confirm all 4 forensic diagnostics fired in ascending FuncId order on `forensic_file`.
    let forensic_rep = lift_file_report(
        &forensic_file,
        &LiftOptions {
            forensic: true,
            parallel: false,
            ..LiftOptions::default()
        },
    )
    .unwrap();
    let kinds: Vec<_> = forensic_rep.diagnostics.iter().map(|d| d.kind).collect();
    assert_eq!(
        kinds,
        vec![
            LiftDiagnosticKind::DeclarationBodyStripped,
            LiftDiagnosticKind::MissingBodyStubbed,
            LiftDiagnosticKind::EmptyBodyStubbed,
            LiftDiagnosticKind::InvalidExceptionHandlersFiltered { dropped_count: 1 },
        ]
    );
}

#[test]
fn static_windowed_parallel_lifting_matches_sequential_module_fidelity_forensic_and_spans() {
    use super::parallel::partition_parallel_windows;
    use super::{
        LiftDiagnosticKind, lift_file_report, lift_file_report_windowed_parallel, lift_lossless,
        lift_lossless_windowed_parallel,
    };
    use erek_abc::model::{StaticCodeStorage, StaticMethodCode, StaticMethodEntities};

    let raw_bytes: Arc<[u8]> = build_windowed_static_abc_bytes().into();
    let lazy_clean = decode_lazy(Arc::clone(&raw_bytes)).unwrap();
    let mut forensic_file = decode(&raw_bytes).unwrap();

    // Inject static forensic repairs across distinct windows:
    // - Class 0 method 1: NATIVE declaration carrying a body -> `DeclarationBodyStripped`
    // - Class 1 method 4: concrete method with `body: None` -> `MissingBodyStubbed`
    // - Class 2 method 6: concrete method with empty `StaticCodeStorage::Decoded` -> `EmptyBodyStubbed`
    // - Class 3 method 5: concrete method with out-of-bounds `TryBlock` -> `InvalidExceptionHandlersFiltered`
    let cls_keys: Vec<_> = forensic_file
        .classes
        .iter()
        .filter(|(_, c)| !c.methods.is_empty())
        .map(|(&k, _)| k)
        .collect();
    assert_eq!(cls_keys.len(), 4);
    forensic_file.classes.get_mut(&cls_keys[0]).unwrap().methods[1].access_flags |=
        AccessFlags::NATIVE;
    forensic_file.classes.get_mut(&cls_keys[1]).unwrap().methods[4].body = None;
    forensic_file.classes.get_mut(&cls_keys[2]).unwrap().methods[6]
        .body
        .as_mut()
        .unwrap()
        .code = MethodCode::Static(StaticMethodCode {
        storage: StaticCodeStorage::Decoded(Vec::new()),
        entities: StaticMethodEntities::default(),
    });
    forensic_file.classes.get_mut(&cls_keys[3]).unwrap().methods[5]
        .body
        .as_mut()
        .unwrap()
        .try_blocks
        .push(TryBlock {
            start: 500,
            len: 4,
            catches: vec![CatchBlock {
                type_class: None,
                handler: 0,
                len: 1,
            }],
        });

    let methods_vec: Vec<_> = forensic_file.all_methods().map(|(_, m)| m).collect();
    assert_eq!(methods_vec.len(), 40);
    let (windows, total_insns) = partition_parallel_windows(methods_vec.len(), 5, 16, |idx| {
        methods_vec[idx].body.as_ref().map_or(0, |b| b.insn_count())
    });
    assert!(
        windows.len() >= 6,
        "expected >= 6 static windows under (5, 16), got {}",
        windows.len()
    );
    assert!(total_insns >= 1_024);

    for target_file in [&lazy_clean, &forensic_file] {
        let seq_opts = LiftOptions {
            retain_tail_capacity: false,
            parallel: false,
            forensic: true,
            capture_bytecode_spans: true,
        };
        let default_par_opts = LiftOptions {
            parallel: true,
            ..seq_opts
        };

        let seq_rep = lift_file_report(target_file, &seq_opts).unwrap();
        let def_rep = lift_file_report(target_file, &default_par_opts).unwrap();
        assert!(erek_ir::verify_module(&seq_rep.module).is_ok());
        assert_eq!(
            modules_structurally_eq(&seq_rep.module, &def_rep.module),
            Ok(())
        );
        assert_eq!(seq_rep.diagnostics, def_rep.diagnostics);
        assert_eq!(seq_rep.bytecode_spans, def_rep.bytecode_spans);
        assert!(seq_rep.bytecode_spans.is_some());

        let seq_ll = lift_lossless(target_file, &seq_opts).unwrap();
        let def_ll = lift_lossless(target_file, &default_par_opts).unwrap();
        assert_eq!(
            modules_structurally_eq(&seq_ll.module, &def_ll.module),
            Ok(())
        );
        assert_eq!(seq_ll.fidelity, def_ll.fidelity);
        assert_eq!(seq_ll.diagnostics, def_ll.diagnostics);
        assert_eq!(seq_ll.bytecode_spans, def_ll.bytecode_spans);

        for threads in [1usize, 2, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .stack_size(256 * 1024)
                .build()
                .unwrap();
            for retain in [false, true] {
                let win_opts = LiftOptions {
                    retain_tail_capacity: retain,
                    parallel: true,
                    forensic: true,
                    capture_bytecode_spans: true,
                };
                let (win_rep, win_ll) = pool.install(|| {
                    (
                        lift_file_report_windowed_parallel(target_file, &win_opts, 5, 16).unwrap(),
                        lift_lossless_windowed_parallel(target_file, &win_opts, 5, 16).unwrap(),
                    )
                });
                assert!(erek_ir::verify_module(&win_rep.module).is_ok());
                assert_eq!(
                    modules_structurally_eq(&seq_rep.module, &win_rep.module),
                    Ok(()),
                    "static report diverged at threads={threads}, retain={retain}"
                );
                assert_eq!(seq_rep.module.sym.len(), win_rep.module.sym.len());
                assert_eq!(seq_rep.module.consts.len(), win_rep.module.consts.len());
                assert_eq!(
                    seq_rep.module.consts.list_arena_len(),
                    win_rep.module.consts.list_arena_len()
                );
                assert_eq!(
                    seq_rep.module.consts.property_arena_len(),
                    win_rep.module.consts.property_arena_len()
                );
                assert_eq!(seq_rep.diagnostics, win_rep.diagnostics);
                assert_eq!(seq_rep.bytecode_spans, win_rep.bytecode_spans);

                assert_eq!(
                    modules_structurally_eq(&seq_ll.module, &win_ll.module),
                    Ok(())
                );
                assert_eq!(seq_ll.fidelity, win_ll.fidelity);
                assert_eq!(seq_ll.diagnostics, win_ll.diagnostics);
                assert_eq!(seq_ll.bytecode_spans, win_ll.bytecode_spans);

                if retain {
                    assert!(win_rep.module.blocks.capacity() > win_rep.module.blocks.len());
                    assert!(win_rep.module.insts.capacity() > win_rep.module.insts.len());
                    assert!(win_rep.module.values.capacity() > win_rep.module.values.len());
                } else {
                    assert_eq!(
                        win_rep.module.blocks.capacity(),
                        win_rep.module.blocks.len()
                    );
                    assert_eq!(win_rep.module.insts.capacity(), win_rep.module.insts.len());
                    assert_eq!(
                        win_rep.module.values.capacity(),
                        win_rep.module.values.len()
                    );
                }
            }
        }
    }

    let forensic_rep = lift_file_report(
        &forensic_file,
        &LiftOptions {
            forensic: true,
            parallel: false,
            ..LiftOptions::default()
        },
    )
    .unwrap();
    let kinds: Vec<_> = forensic_rep.diagnostics.iter().map(|d| d.kind).collect();
    assert_eq!(
        kinds,
        vec![
            LiftDiagnosticKind::DeclarationBodyStripped,
            LiftDiagnosticKind::MissingBodyStubbed,
            LiftDiagnosticKind::EmptyBodyStubbed,
            LiftDiagnosticKind::InvalidExceptionHandlersFiltered { dropped_count: 1 },
        ]
    );
}

#[test]
fn windowed_parallel_lifting_returns_lowest_func_idx_error_across_and_within_windows() {
    use super::{lift_file_report, lift_file_report_windowed_parallel};
    use erek_abc::isa::StaticBytecode as S;
    use erek_abc::model::{StaticCodeStorage, StaticMethodCode, StaticMethodEntities};

    let seq_strict = LiftOptions {
        retain_tail_capacity: false,
        parallel: false,
        forensic: false,
        capture_bytecode_spans: false,
    };
    let par_strict = LiftOptions {
        parallel: true,
        ..seq_strict
    };

    // ── 1. Dynamic `.abc`: errors in DIFFERENT windows (`func_idx = 7` vs `func_idx = 33`) ──
    {
        let mut dyn_cross = decode(&build_windowed_dynamic_abc_bytes()).unwrap();
        let keys: Vec<_> = dyn_cross
            .classes
            .iter()
            .filter(|(_, c)| !c.methods.is_empty())
            .map(|(&k, _)| k)
            .collect();
        dyn_cross.classes.get_mut(&keys[0]).unwrap().methods[7].body = Some(MethodBody {
            num_vregs: 1,
            num_args: 1,
            code: MethodCode::Decoded(vec![Bytecode::Lda(Reg(17)), Bytecode::Return]),
            entities: MethodEntities::new(),
            try_blocks: Vec::new(),
            ic_size: None,
        });
        dyn_cross.classes.get_mut(&keys[3]).unwrap().methods[3].body = Some(MethodBody {
            num_vregs: 0,
            num_args: 0,
            code: MethodCode::Decoded(Vec::new()),
            entities: MethodEntities::new(),
            try_blocks: Vec::new(),
            ic_size: None,
        });

        let seq_err = lift_file_report(&dyn_cross, &seq_strict).unwrap_err();
        assert!(matches!(
            seq_err,
            LiftError::InvalidRegister {
                reg: 17,
                frame_limit: 2
            }
        ));
        let def_err = lift_file_report(&dyn_cross, &par_strict).unwrap_err();
        assert!(matches!(
            def_err,
            LiftError::InvalidRegister {
                reg: 17,
                frame_limit: 2
            }
        ));
        for threads in [1usize, 2, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .stack_size(256 * 1024)
                .build()
                .unwrap();
            let win_err = pool
                .install(|| lift_file_report_windowed_parallel(&dyn_cross, &par_strict, 5, 16))
                .unwrap_err();
            assert!(
                matches!(
                    win_err,
                    LiftError::InvalidRegister {
                        reg: 17,
                        frame_limit: 2
                    }
                ),
                "dynamic cross-window threads={threads}: got {win_err:?}"
            );
        }
    }

    // ── 2. Dynamic `.abc`: multiple errors WITHIN THE SAME later window `[20..25)` ──
    {
        let mut dyn_same = decode(&build_windowed_dynamic_abc_bytes()).unwrap();
        let dyn_methods: Vec<_> = dyn_same.all_methods().map(|(_, m)| m).collect();
        let (dyn_wins, _) =
            super::parallel::partition_parallel_windows(dyn_methods.len(), 5, 16, |i| {
                dyn_methods[i].body.as_ref().map_or(0, |b| b.insn_count())
            });
        assert!(dyn_wins.contains(&(20, 25)), "windows={dyn_wins:?}");
        let keys: Vec<_> = dyn_same
            .classes
            .iter()
            .filter(|(_, c)| !c.methods.is_empty())
            .map(|(&k, _)| k)
            .collect();
        // Methods 20..25 (Class 2 methods 0..5) are 3-insn methods forming one 5-method window.
        dyn_same.classes.get_mut(&keys[2]).unwrap().methods[1].body = Some(MethodBody {
            num_vregs: 1,
            num_args: 1,
            code: MethodCode::Decoded(vec![Bytecode::Lda(Reg(21)), Bytecode::Return]),
            entities: MethodEntities::new(),
            try_blocks: Vec::new(),
            ic_size: None,
        });
        dyn_same.classes.get_mut(&keys[2]).unwrap().methods[4].body = Some(MethodBody {
            num_vregs: 1,
            num_args: 1,
            code: MethodCode::Decoded(vec![Bytecode::Lda(Reg(44)), Bytecode::Return]),
            entities: MethodEntities::new(),
            try_blocks: Vec::new(),
            ic_size: None,
        });

        let seq_err = lift_file_report(&dyn_same, &seq_strict).unwrap_err();
        assert!(matches!(
            seq_err,
            LiftError::InvalidRegister {
                reg: 21,
                frame_limit: 2
            }
        ));
        for threads in [1usize, 2, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .stack_size(256 * 1024)
                .build()
                .unwrap();
            let win_err = pool
                .install(|| lift_file_report_windowed_parallel(&dyn_same, &par_strict, 5, 16))
                .unwrap_err();
            assert!(
                matches!(
                    win_err,
                    LiftError::InvalidRegister {
                        reg: 21,
                        frame_limit: 2
                    }
                ),
                "dynamic same-window threads={threads}: got {win_err:?}"
            );
        }
    }

    // ── 3. Static `.abc`: errors in DIFFERENT windows AND within the SAME later window ──
    {
        let st_bytes = build_windowed_static_abc_bytes();

        // 3a. Cross-window (`Svc0` method 6 vs `Svc2` method 8):
        // Note: `BTreeMap` orders `Lcom/example/ETSGLOBAL;` (0..10),
        // `Lcom/example/Svc0;` (10..20), `Lcom/example/Svc1;` (20..30),
        // `Lcom/example/Svc2;` (30..40).
        let mut st_cross = decode(&st_bytes).unwrap();
        let keys: Vec<_> = st_cross
            .classes
            .iter()
            .filter(|(_, c)| !c.methods.is_empty())
            .map(|(&k, _)| k)
            .collect();
        st_cross.classes.get_mut(&keys[1]).unwrap().methods[6].body = Some(MethodBody {
            num_vregs: 1,
            num_args: 1,
            code: MethodCode::Static(StaticMethodCode {
                storage: StaticCodeStorage::Decoded(vec![S::Lda(Reg(19)), S::Return]),
                entities: StaticMethodEntities::default(),
            }),
            entities: MethodEntities::new(),
            try_blocks: Vec::new(),
            ic_size: None,
        });
        st_cross.classes.get_mut(&keys[3]).unwrap().methods[8].body = Some(MethodBody {
            num_vregs: 1,
            num_args: 1,
            code: MethodCode::Static(StaticMethodCode {
                storage: StaticCodeStorage::Decoded(Vec::new()),
                entities: StaticMethodEntities::default(),
            }),
            entities: MethodEntities::new(),
            try_blocks: Vec::new(),
            ic_size: None,
        });

        let seq_err = lift_file_report(&st_cross, &seq_strict).unwrap_err();
        assert!(matches!(
            seq_err,
            LiftError::InvalidRegister {
                reg: 19,
                frame_limit: 2
            }
        ));
        let def_err = lift_file_report(&st_cross, &par_strict).unwrap_err();
        assert!(matches!(
            def_err,
            LiftError::InvalidRegister {
                reg: 19,
                frame_limit: 2
            }
        ));

        // 3b. Same-window (`Svc1` methods 0..5 are 3-insn methods `[20..25)` in one 5-method window):
        let mut st_same = decode(&st_bytes).unwrap();
        let st_methods: Vec<_> = st_same.all_methods().map(|(_, m)| m).collect();
        let (st_wins, _) =
            super::parallel::partition_parallel_windows(st_methods.len(), 5, 16, |i| {
                st_methods[i].body.as_ref().map_or(0, |b| b.insn_count())
            });
        assert!(st_wins.contains(&(20, 25)), "windows={st_wins:?}");
        st_same.classes.get_mut(&keys[2]).unwrap().methods[1].body = Some(MethodBody {
            num_vregs: 1,
            num_args: 0,
            code: MethodCode::Static(StaticMethodCode {
                storage: StaticCodeStorage::Decoded(vec![S::LdaObj(Reg(15)), S::ReturnObj]),
                entities: StaticMethodEntities::default(),
            }),
            entities: MethodEntities::new(),
            try_blocks: Vec::new(),
            ic_size: None,
        });
        st_same.classes.get_mut(&keys[2]).unwrap().methods[3].body = Some(MethodBody {
            num_vregs: 1,
            num_args: 0,
            code: MethodCode::Static(StaticMethodCode {
                storage: StaticCodeStorage::Decoded(vec![S::LdaObj(Reg(29)), S::ReturnObj]),
                entities: StaticMethodEntities::default(),
            }),
            entities: MethodEntities::new(),
            try_blocks: Vec::new(),
            ic_size: None,
        });

        let seq_same_err = lift_file_report(&st_same, &seq_strict).unwrap_err();
        assert!(matches!(
            seq_same_err,
            LiftError::InvalidRegister {
                reg: 15,
                frame_limit: 1
            }
        ));

        for threads in [1usize, 2, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .stack_size(256 * 1024)
                .build()
                .unwrap();
            let cross_err = pool
                .install(|| lift_file_report_windowed_parallel(&st_cross, &par_strict, 5, 16))
                .unwrap_err();
            assert!(
                matches!(
                    cross_err,
                    LiftError::InvalidRegister {
                        reg: 19,
                        frame_limit: 2
                    }
                ),
                "static cross-window threads={threads}: got {cross_err:?}"
            );

            let same_err = pool
                .install(|| lift_file_report_windowed_parallel(&st_same, &par_strict, 5, 16))
                .unwrap_err();
            assert!(
                matches!(
                    same_err,
                    LiftError::InvalidRegister {
                        reg: 15,
                        frame_limit: 1
                    }
                ),
                "static same-window threads={threads}: got {same_err:?}"
            );
        }
    }
}

#[test]
fn first_method_error_before_8192_huge_shared_spans_returns_error_without_upfront_alloc_overflow() {
    use super::parallel::reserve_window_arenas;
    use super::{lift_file_report_windowed_parallel, lift_static_file};
    use erek_abc::isa::{StaticBytecode as S, encode_static};
    use erek_abc::model::{
        MethodSpan, StaticCodeStorage, StaticMethodCode, StaticMethodEntities, StaticMethodSpan,
    };

    // 1. Direct `reserve_window_arenas` fallible guard checks (`u32::MAX` sentinel & `usize::MAX` OOM):
    {
        let mut m = erek_ir::Module::new();
        let mut spans = Vec::new();
        assert!(matches!(
            reserve_window_arenas(
                &mut m,
                &mut spans,
                u32::MAX as usize,
                0,
                0,
                true,
                false,
                false
            ),
            Err(LiftError::ConstPoolOverflow(
                erek_ir::consts::ConstPoolOverflow
            ))
        ));
        assert!(matches!(
            reserve_window_arenas(
                &mut m,
                &mut spans,
                0,
                u32::MAX as usize,
                0,
                false,
                false,
                false
            ),
            Err(LiftError::ConstPoolOverflow(
                erek_ir::consts::ConstPoolOverflow
            ))
        ));
        assert!(matches!(
            reserve_window_arenas(&mut m, &mut spans, 0, 0, usize::MAX, true, true, false),
            Err(LiftError::ConstPoolOverflow(
                erek_ir::consts::ConstPoolOverflow
            ))
        ));
    }

    // 2. Dynamic `.abc` Astra P0-2 counterexample:
    //    `func_idx = 0` has `body: None` (`LiftError::NoBody`), followed by `8,192`
    //    concrete methods sharing one `262,144`-instruction lazy `MethodSpan`
    //    (`8,192 * 262,144 = 2^31` instructions, exceeding 32-bit `i686` addressable
    //    `Vec<Inst>` capacity). Both sequential and multi-window parallel lifting
    //    must return `Err(LiftError::NoBody)` without upfront-reservation panic.
    let dyn_encoded: Arc<[u8]> = encode_bytecodes(&[Bytecode::Returnundefined])
        .unwrap()
        .code
        .into();
    let shared_dyn_body = MethodBody {
        num_vregs: 0,
        num_args: 0,
        code: MethodCode::Span(MethodSpan {
            backing: Arc::clone(&dyn_encoded),
            offset: 0,
            len: dyn_encoded.len() as u32,
            insn_count: 262_144,
            legacy: false,
        }),
        entities: MethodEntities::new(),
        try_blocks: Vec::new(),
        ic_size: None,
    };

    let mut dyn_strings = StringPool::new();
    let dyn_cls_sid = dyn_strings.get_or_intern("Lpkg/HugeSharedSpans;");
    let dyn_m0_sid = dyn_strings.get_or_intern("m_0000_nobody");
    let dyn_shared_sid = dyn_strings.get_or_intern("m_shared");
    let mut dyn_methods = Vec::with_capacity(8_193);
    dyn_methods.push(Method {
        name: dyn_m0_sid,
        offset: 0x100,
        access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
        function_kind: FileFunctionKind::Function,
        source_lang: FileSourceLang::EcmaScript,
        is_external: false,
        return_type: None,
        arg_types: Vec::new(),
        body: None,
        annotations: Default::default(),
        param_annotations: Default::default(),
        debug: None,
    });
    for idx in 0..8_192u32 {
        dyn_methods.push(Method {
            name: dyn_shared_sid,
            offset: 0x200 + idx * 4,
            access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
            function_kind: FileFunctionKind::Function,
            source_lang: FileSourceLang::EcmaScript,
            is_external: false,
            return_type: None,
            arg_types: Vec::new(),
            body: Some(shared_dyn_body.clone()),
            annotations: Default::default(),
            param_annotations: Default::default(),
            debug: None,
        });
    }
    let dyn_file = File {
        version: Version::new(12, 0, 6, 0),
        checksum: 0,
        size: 0,
        file_type: FileType::Dynamic,
        strings: dyn_strings,
        classes: [(
            dyn_cls_sid,
            erek_abc::Class {
                descriptor: dyn_cls_sid,
                name: dyn_cls_sid,
                access_flags: AccessFlags::PUBLIC,
                source_lang: FileSourceLang::EcmaScript,
                source_file: None,
                is_external: false,
                super_class: None,
                interfaces: Vec::new(),
                methods: dyn_methods,
                fields: Vec::new(),
                annotations: Default::default(),
            },
        )]
        .into_iter()
        .collect(),
        literal_arrays: Vec::new(),
        literal_array_header_offsets: Vec::new(),
    };

    assert!(matches!(lift_file(&dyn_file), Err(LiftError::NoBody)));
    for parallel in [false, true] {
        let opts = LiftOptions {
            retain_tail_capacity: false,
            parallel,
            forensic: false,
            capture_bytecode_spans: true,
        };
        assert!(matches!(
            lift_file_with_options(&dyn_file, &opts),
            Err(LiftError::NoBody)
        ));
        assert!(matches!(
            lift_lossless(&dyn_file, &opts),
            Err(LiftError::NoBody)
        ));
    }
    assert!(matches!(
        lift_file_report_windowed_parallel(
            &dyn_file,
            &LiftOptions {
                capture_bytecode_spans: true,
                ..LiftOptions::default()
            },
            5,
            16,
        ),
        Err(LiftError::NoBody)
    ));

    // 3. Static ArkTS 1.2 (`0.1.0.7`) `.abc` Astra P0-2 counterexample:
    //    Test both `body: None` (`LiftError::NoBody`) and a Pass-2b body error
    //    (`LiftError::InvalidRegister`) on `func_idx = 0` followed by `8,192`
    //    methods sharing a `262,144`-instruction lazy `StaticMethodSpan`.
    let st_encoded: Arc<[u8]> = encode_static(&[S::ReturnVoid]).unwrap().code.into();
    let shared_st_body = MethodBody {
        num_vregs: 0,
        num_args: 0,
        code: MethodCode::Static(StaticMethodCode {
            storage: StaticCodeStorage::Span(StaticMethodSpan {
                backing: Arc::clone(&st_encoded),
                offset: 0,
                len: st_encoded.len() as u32,
                insn_count: 262_144,
            }),
            entities: StaticMethodEntities::default(),
        }),
        entities: MethodEntities::new(),
        try_blocks: Vec::new(),
        ic_size: None,
    };

    let mut st_strings = StringPool::new();
    let st_cls_sid = st_strings.get_or_intern("Lcom/example/ETSGLOBAL;");
    let st_m0_sid = st_strings.get_or_intern("m_0000_fail");
    let st_shared_sid = st_strings.get_or_intern("m_shared");
    let mut st_methods = Vec::with_capacity(8_193);
    st_methods.push(Method {
        name: st_m0_sid,
        offset: 0x100,
        access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
        function_kind: FileFunctionKind::None,
        source_lang: FileSourceLang::ArkTs,
        is_external: false,
        return_type: Some(Type::Void),
        arg_types: Vec::new(),
        body: None,
        annotations: Default::default(),
        param_annotations: Default::default(),
        debug: None,
    });
    for idx in 0..8_192u32 {
        st_methods.push(Method {
            name: st_shared_sid,
            offset: 0x200 + idx * 4,
            access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
            function_kind: FileFunctionKind::None,
            source_lang: FileSourceLang::ArkTs,
            is_external: false,
            return_type: Some(Type::Void),
            arg_types: Vec::new(),
            body: Some(shared_st_body.clone()),
            annotations: Default::default(),
            param_annotations: Default::default(),
            debug: None,
        });
    }
    let mut st_file = File {
        version: Version::new(0, 1, 0, 7),
        checksum: 0,
        size: 0,
        file_type: FileType::Static,
        strings: st_strings,
        classes: [(
            st_cls_sid,
            erek_abc::Class {
                descriptor: st_cls_sid,
                name: st_cls_sid,
                access_flags: AccessFlags::PUBLIC,
                source_lang: FileSourceLang::ArkTs,
                source_file: None,
                is_external: false,
                super_class: None,
                interfaces: Vec::new(),
                methods: st_methods,
                fields: Vec::new(),
                annotations: Default::default(),
            },
        )]
        .into_iter()
        .collect(),
        literal_arrays: Vec::new(),
        literal_array_header_offsets: Vec::new(),
    };

    assert!(matches!(lift_static_file(&st_file), Err(LiftError::NoBody)));

    // Now give `func_idx = 0` an invalid-register static body so Pass 1 succeeds
    // and Pass 2b (`lift_static_methods_parallel_windowed`) runs directly!
    st_file.classes.get_mut(&st_cls_sid).unwrap().methods[0].body = Some(MethodBody {
        num_vregs: 1,
        num_args: 0,
        code: MethodCode::Static(StaticMethodCode {
            storage: StaticCodeStorage::Decoded(vec![S::Lda(Reg(99)), S::ReturnVoid]),
            entities: StaticMethodEntities::default(),
        }),
        entities: MethodEntities::new(),
        try_blocks: Vec::new(),
        ic_size: None,
    });
    for parallel in [false, true] {
        let opts = LiftOptions {
            retain_tail_capacity: false,
            parallel,
            forensic: false,
            capture_bytecode_spans: true,
        };
        assert!(matches!(
            lift_file_with_options(&st_file, &opts),
            Err(LiftError::InvalidRegister {
                reg: 99,
                frame_limit: 1
            })
        ));
        assert!(matches!(
            lift_lossless(&st_file, &opts),
            Err(LiftError::InvalidRegister {
                reg: 99,
                frame_limit: 1
            })
        ));
    }
}
