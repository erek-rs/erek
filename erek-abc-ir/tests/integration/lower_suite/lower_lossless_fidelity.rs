//! Hermetic L1 regressions for the explicit `.abc` wire-fidelity boundary
//! (`#148` Wave 2D): [`erek_abc_ir::LiftedAbc`], [`erek_abc_ir::lift_lossless`],
//! [`erek_abc_ir::lower_lossless`], [`erek_abc_ir::rewrite_lossless`], and
//! [`erek_abc_ir::rewrite_lossless_owned`].
//!
//! Covers all 5 pre-code contract groups (`B1`–`B5`, `M1`–`M7`, `NIT 1`–`4`):
//! 1. `B1`: Multi-occurrence same-`ConstId` provenance through `isel` & entity
//!    compaction (dynamic `AllocArray`, `NewLexEnvWithName`, `CreatePrivateNames`,
//!    and static `LdaConst`).
//! 2. All wire-only literal tags & payloads (`ArrayU8([255])` vs `ArrayI8([-1])`,
//!    `NullValue(0x7f)`, `Accessor(0x03)`, `BuiltinTypeIndex(3)`,
//!    `EtsImplements`, `NestedArray` vs `NestedBufferIndex`, duplicate literal
//!    arrays at distinct `source_offset`s, `static_core` `AsyncMethod`, `-0.0` /
//!    `NaN` float bits, and `MethodIdx` shifting under synthesized classes).
//! 3. `B2`: 4-bucket wire annotation retention, `i64::MAX` / `u64::MAX` exact
//!    scalars, nested `AnnotationValue::Annotation`, inline
//!    `AnnotationValue::LiteralArray` + nested `LiteralArrayIdx`,
//!    `ParamAnnotations`, `_ESSlotNumberAnnotation` sync, and mutation/clearing
//!    invalidation in both `lower_lossless` and `rewrite_lossless`.
//! 4. `B3` & `M5`: Standalone `_ESScopeNamesRecord`, `--merge-abc` `scopeNames`
//!    (untouched and mutated without duplicate fields), `typeSummaryOffset`,
//!    `static_exported_classes` (`None` vs `Some([])`),
//!    `static_region_only_classes` + `static_known_external_classes` under newly
//!    synthesized external classes, and `LowerError::IncompatibleLosslessVersion`.
//! 5. `B4` & `M4`: `LowerError::IncompatibleBaseFile` pre-mutation rejection,
//!    post-transform literal template invalidation fallback, `parallel: true` vs
//!    `parallel: false` bit-exact `.abc` determinism in dynamic and static
//!    dialects, and `256 KiB`-stack `2_048`-level nested literal/annotation DAGs.

use std::collections::{BTreeMap, HashMap};

use erek_abc::isa::{
    Bytecode, EntityId, EntityKind, Imm, Reg, StaticBytecode as S, StaticEntityKind,
};
use erek_abc::model::{
    Annotation as FileAnnotation, AnnotationElem, AnnotationValue, Annotations,
    ES_SCOPE_NAMES_RECORD_DESCRIPTOR, MethodHandleType, ParamAnnotations, ResolvedMethodHandle,
    SCOPE_NAMES_FIELD, StaticCodeStorage, StaticMethodCode, TYPE_SUMMARY_OFFSET_FIELD,
};
use erek_abc::static_builder::{StaticAbcBuilder, StaticFieldInit, StaticType, StaticTypedArray};
use erek_abc::{
    AccessFlags, Builder, Class, EntityRef, Field, FieldIdx, FieldValue, File, FileType,
    FunctionKind as FileFunctionKind, LiteralArray, LiteralArrayIdx, LiteralValue, Method,
    MethodBody, MethodCode, MethodEntities, MethodIdx, SourceLang as FileSourceLang,
    StaticEntityRef, StringId, StringPool, Type, Version, decode, encode,
};
use erek_abc_ir::{
    LiftOptions, LiftedAbc, LowerError, LowerOptions, lift_file, lift_file_with_options,
    lift_lossless, lower_lossless, lower_module, rewrite_file, rewrite_lossless,
    rewrite_lossless_owned,
};
use erek_ir::{
    AnnValue, Annotation as IrAnnotation, Block, ClassData, ClassId, Const, ConstView, Dialect,
    FieldData, FrameAbi, FuncId, FunctionData, FunctionKind, Inst, InstId, Modifiers, Op,
    Signature, SourceLang as IrSourceLang, StaticTy, SymbolTable, Ty, TypedArrayTag, Value,
    ValueDef, ValueId, modules_structurally_eq, verify_module,
};

fn build_single_method_dynamic_file(
    version: Version,
    strings: StringPool,
    code: Vec<Bytecode>,
    entities: MethodEntities,
    num_vregs: u32,
    num_args: u32,
    literal_arrays: Vec<LiteralArray>,
) -> File {
    let mut strings = strings;
    let g_sid = strings.get_or_intern("L_GLOBAL;");
    let f_sid = strings.get_or_intern("func_main_0");
    let method = Method {
        name: f_sid,
        offset: 0,
        access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
        function_kind: FileFunctionKind::Function,
        source_lang: FileSourceLang::EcmaScript,
        is_external: false,
        return_type: Some(Type::Tagged),
        arg_types: vec![Type::Tagged; num_args as usize],
        body: Some(MethodBody {
            num_vregs,
            num_args,
            code: MethodCode::Decoded(code),
            entities,
            try_blocks: Vec::new(),
            ic_size: Some(0),
        }),
        annotations: Annotations::default(),
        param_annotations: ParamAnnotations::default(),
        debug: None,
    };
    let cls = Class {
        descriptor: g_sid,
        name: g_sid,
        access_flags: AccessFlags::PUBLIC,
        source_lang: FileSourceLang::EcmaScript,
        source_file: None,
        is_external: false,
        super_class: None,
        interfaces: Vec::new(),
        methods: vec![method],
        fields: Vec::new(),
        annotations: Annotations::default(),
    };
    File {
        version,
        checksum: 0,
        size: 0,
        file_type: FileType::Dynamic,
        strings,
        classes: BTreeMap::from([(g_sid, cls)]),
        literal_arrays,
        literal_array_header_offsets: Vec::new(),
    }
}

/// `B1`: Two instructions in the same method lifted from `LiteralArrayIdx(0) = [Integer8(42)]`
/// and `LiteralArrayIdx(1) = [Integer(42)]` share the same canonical `ConstId` in `Module::consts`;
/// appending a 3rd synthetic instruction referencing that shared `ConstId` preserves 3 distinct
/// entity slots (`Integer8(42)`, `Integer(42)`, and canonical `Integer(42)`) across both
/// `rewrite_lossless` and `lower_lossless`, alongside `NewLexEnvWithName` and `CreatePrivateNames`
/// occurrences and static `LdaConst` multi-occurrence dedup.
#[test]
fn multi_occurrence_same_const_id_preserves_distinct_wire_arrays_dynamic_and_static() {
    let mut strings = StringPool::new();
    let lex_sid = strings.get_or_intern("lex_slot_a");
    let priv_sid = strings.get_or_intern("#secret");

    let literal_arrays = vec![
        // 0: `[Integer8(42)]`
        LiteralArray {
            source_offset: Some(0x1100),
            values: vec![LiteralValue::Integer8(42)],
        },
        // 1: `[Integer(42)]` (lifts to the EXACT SAME `ConstId` as slot 0!)
        LiteralArray {
            source_offset: Some(0x1200),
            values: vec![LiteralValue::Integer(42)],
        },
        // 2: `NewLexEnvWithName` scope literal array #1
        LiteralArray {
            source_offset: Some(0x1300),
            values: vec![LiteralValue::String(lex_sid)],
        },
        // 3: Duplicate `NewLexEnvWithName` scope literal array #2 at distinct `source_offset`
        LiteralArray {
            source_offset: Some(0x1400),
            values: vec![LiteralValue::String(lex_sid)],
        },
        // 4: `CreatePrivateNames` literal array with wire `BuiltinTypeIndex(0)` tag
        LiteralArray {
            source_offset: Some(0x1500),
            values: vec![
                LiteralValue::String(priv_sid),
                LiteralValue::BuiltinTypeIndex(0),
            ],
        },
    ];

    let code = vec![
        Bytecode::Newlexenvwithname(Imm(1), EntityId(0)),
        Bytecode::Newlexenvwithname(Imm(1), EntityId(1)),
        Bytecode::CallruntimeCreateprivateproperty(Imm(1), EntityId(2)),
        Bytecode::Createarraywithbuffer(Imm(0), EntityId(3)),
        Bytecode::Sta(Reg(0)),
        Bytecode::Createarraywithbuffer(Imm(1), EntityId(4)),
        Bytecode::Sta(Reg(1)),
        Bytecode::Lda(Reg(0)),
        Bytecode::Return,
    ];
    let entities: MethodEntities = HashMap::from([
        (
            (EntityKind::LiteralarrayId, 0),
            EntityRef::LiteralArray(LiteralArrayIdx(2)),
        ),
        (
            (EntityKind::LiteralarrayId, 1),
            EntityRef::LiteralArray(LiteralArrayIdx(3)),
        ),
        (
            (EntityKind::LiteralarrayId, 2),
            EntityRef::LiteralArray(LiteralArrayIdx(4)),
        ),
        (
            (EntityKind::LiteralarrayId, 3),
            EntityRef::LiteralArray(LiteralArrayIdx(0)),
        ),
        (
            (EntityKind::LiteralarrayId, 4),
            EntityRef::LiteralArray(LiteralArrayIdx(1)),
        ),
    ])
    .into();

    let base_file = build_single_method_dynamic_file(
        Version::new(12, 0, 6, 0),
        strings,
        code,
        entities,
        2,
        3,
        literal_arrays,
    );
    let mut lifted: LiftedAbc =
        lift_lossless(&base_file, &LiftOptions::default()).expect("lift_lossless");
    assert!(verify_module(&lifted.module).is_ok());

    // Confirm `inst1` (`[Integer8(42)]`) and `inst2` (`[Integer(42)]`) share ONE `ConstId`,
    // and the two `NewLexEnvWithName` instructions also share ONE `ConstId`!
    let alloc_shapes: Vec<erek_ir::ConstId> = lifted
        .module
        .insts
        .iter()
        .filter_map(|i| match i.op {
            Op::AllocArray { shape: Some(cid) } => Some(cid),
            _ => None,
        })
        .collect();
    assert_eq!(alloc_shapes.len(), 2);
    assert_eq!(
        alloc_shapes[0], alloc_shapes[1],
        "[Integer8(42)] and [Integer(42)] must normalize to the exact same semantic ConstId"
    );
    let shared_cid = alloc_shapes[0];

    let lex_shapes: Vec<erek_ir::ConstId> = lifted
        .module
        .insts
        .iter()
        .filter_map(|i| match i.op {
            Op::NewLexEnvWithName { scope_names, .. } => Some(scope_names),
            _ => None,
        })
        .collect();
    assert_eq!(lex_shapes.len(), 2);
    assert_eq!(lex_shapes[0], lex_shapes[1]);

    // Append a 3rd synthetic `AllocArray { shape: Some(shared_cid) }` right before `Return`
    // and return a live tuple/call or store so DCE isn't even run (direct lowering).
    let entry_bb = lifted.module.functions[0].blocks[0];
    let ret_pos = lifted.module.blocks[entry_bb.index()].insts.len() - 1;
    let ret_iid = lifted.module.blocks[entry_bb.index()].insts[ret_pos];
    let synth_vid = ValueId::new(lifted.module.values.len() as u32);
    let synth_iid = InstId::new(lifted.module.insts.len() as u32);
    lifted.module.values.push(Value {
        def: ValueDef::Inst(synth_iid),
        ty: Ty::Any,
    });
    lifted.module.insts.push(Inst {
        op: Op::AllocArray {
            shape: Some(shared_cid),
        },
        result: Some(synth_vid),
        block: entry_bb,
        loc: None,
    });
    lifted.module.blocks[entry_bb.index()]
        .insts
        .insert(ret_pos, synth_iid);
    // Keep all 3 array results live via a synthetic `AllocArray` / `StoreElem` or `Return`!
    lifted.module.insts[ret_iid.index()].op = Op::Return {
        value: Some(synth_vid),
    };
    assert!(verify_module(&lifted.module).is_ok());

    for out_file in [
        rewrite_lossless(&lifted, &base_file, LowerOptions::default()).expect("rewrite_lossless"),
        lower_lossless(&lifted, Version::new(12, 0, 6, 0), LowerOptions::default())
            .expect("lower_lossless"),
    ] {
        // Wire encode + decode round-trip must succeed cleanly.
        let encoded = encode(&out_file).expect("encode dynamic lossless File");
        let decoded = decode(&encoded).expect("decode dynamic lossless File");

        // Inspect in-order `Createarraywithbuffer`, `Newlexenvwithname`, and
        // `CallruntimeCreateprivateproperty` instructions on the lowered method body!
        for check_file in [&out_file, &decoded] {
            let (_, m) = check_file.all_methods().next().expect("func_main_0");
            let body = m.body.as_ref().expect("lowered body");
            let MethodCode::Decoded(bcs) = &body.code else {
                panic!("expected dynamic decoded bytecodes");
            };

            let mut create_arr_lits = Vec::new();
            let mut lex_lits = Vec::new();
            let mut priv_lits = Vec::new();
            for bc in bcs {
                match *bc {
                    Bytecode::Createarraywithbuffer(_, eid) => {
                        let Some(&EntityRef::LiteralArray(lidx)) =
                            body.entities.get(&(EntityKind::LiteralarrayId, eid.0))
                        else {
                            panic!("missing Createarraywithbuffer entity");
                        };
                        create_arr_lits.push(lidx);
                    }
                    Bytecode::Newlexenvwithname(_, eid) => {
                        let Some(&EntityRef::LiteralArray(lidx)) =
                            body.entities.get(&(EntityKind::LiteralarrayId, eid.0))
                        else {
                            panic!("missing Newlexenvwithname entity");
                        };
                        lex_lits.push(lidx);
                    }
                    Bytecode::CallruntimeCreateprivateproperty(_, eid) => {
                        let Some(&EntityRef::LiteralArray(lidx)) =
                            body.entities.get(&(EntityKind::LiteralarrayId, eid.0))
                        else {
                            panic!("missing CallruntimeCreateprivateproperty entity");
                        };
                        priv_lits.push(lidx);
                    }
                    _ => {}
                }
            }

            assert_eq!(create_arr_lits.len(), 3);
            assert_eq!(
                check_file.literal_arrays[create_arr_lits[0].index()].values,
                vec![LiteralValue::Integer8(42)],
                "inst1 must preserve wire Integer8(42)"
            );
            assert_eq!(
                check_file.literal_arrays[create_arr_lits[1].index()].values,
                vec![LiteralValue::Integer(42)],
                "inst2 must preserve wire Integer(42)"
            );
            assert_eq!(
                check_file.literal_arrays[create_arr_lits[2].index()].values,
                vec![LiteralValue::Integer(42)],
                "synthetic inst3 without provenance must materialize canonical Integer(42)"
            );
            assert_ne!(
                create_arr_lits[0], create_arr_lits[1],
                "inst1 and inst2 must NOT collapse into one method entity slot"
            );

            assert_eq!(lex_lits.len(), 2);
            assert_ne!(
                lex_lits[0], lex_lits[1],
                "duplicate NewLexEnvWithName literal arrays at distinct slots must stay distinct"
            );

            assert_eq!(priv_lits.len(), 1);
            assert!(matches!(
                check_file.literal_arrays[priv_lits[0].index()]
                    .values
                    .as_slice(),
                [LiteralValue::String(_), LiteralValue::BuiltinTypeIndex(0)]
            ));
        }
        // Source offsets preserved in-memory on `out_file`:
        let (_, m_mem) = out_file.all_methods().next().unwrap();
        let b_mem = m_mem.body.as_ref().unwrap();
        let MethodCode::Decoded(bcs_mem) = &b_mem.code else {
            unreachable!()
        };
        let lex_mem: Vec<LiteralArrayIdx> = bcs_mem
            .iter()
            .filter_map(|bc| match *bc {
                Bytecode::Newlexenvwithname(_, eid) => {
                    match b_mem.entities.get(&(EntityKind::LiteralarrayId, eid.0)) {
                        Some(&EntityRef::LiteralArray(idx)) => Some(idx),
                        _ => None,
                    }
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            out_file.literal_arrays[lex_mem[0].index()].source_offset,
            Some(0x1300)
        );
        assert_eq!(
            out_file.literal_arrays[lex_mem[1].index()].source_offset,
            Some(0x1400)
        );
    }

    // Static `0.1.0.7` counterpart: two `LdaConst` instructions referencing duplicate
    // `[ArrayI32([7])]` literal arrays at distinct indices + a 3rd synthetic `AllocArray`!
    let mut sb = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let glob = sb.add_class("Lcom/example/ETSGLOBAL;", AccessFlags::PUBLIC);
    let _i32_arr = sb.add_region_only_external_class("[I");
    let st_la0 = sb.add_typed_literal_array(StaticTypedArray::I32(vec![7]));
    let st_la1 = sb.add_typed_literal_array(StaticTypedArray::I32(vec![7]));
    let proto = sb.add_proto(StaticType::I32, &[]);
    let m_st = sb.add_method(
        glob,
        "dupStaticLits",
        proto,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    sb.method_set_body(
        m_st,
        2,
        0,
        &[
            S::LdaConst(Reg(0), st_la0.entity_id()),
            S::Lenarr(Reg(0)),
            S::Sta(Reg(1)),
            S::LdaConst(Reg(0), st_la1.entity_id()),
            S::Lenarr(Reg(0)),
            S::Add2(Reg(1)),
            S::Return,
        ],
    )
    .unwrap();
    let st_base = decode(&sb.finalize().unwrap()).unwrap();
    assert_eq!(st_base.literal_arrays.len(), 2);

    let mut st_lifted =
        lift_lossless(&st_base, &LiftOptions::default()).expect("static lift_lossless");
    assert_eq!(st_lifted.module.dialect, Dialect::StaticArkTS);
    let st_shapes: Vec<(erek_ir::ConstId, Ty)> = st_lifted
        .module
        .insts
        .iter()
        .filter_map(|i| match i.op {
            Op::AllocArray { shape: Some(cid) } => {
                let ty = st_lifted.module.value(i.result?)?.ty.clone();
                Some((cid, ty))
            }
            _ => None,
        })
        .collect();
    assert_eq!(st_shapes.len(), 2);
    assert_eq!(st_shapes[0].0, st_shapes[1].0);

    // Append a 3rd synthetic `AllocArray` + `ArrayLength` in the static function.
    let (st_shared_cid, st_arr_ty) = st_shapes[0].clone();
    let st_bb = st_lifted.module.functions[0].blocks[0];
    let st_ret_pos = st_lifted.module.blocks[st_bb.index()].insts.len() - 1;
    let st_arr_vid = ValueId::new(st_lifted.module.values.len() as u32);
    let st_arr_iid = InstId::new(st_lifted.module.insts.len() as u32);
    st_lifted.module.values.push(Value {
        def: ValueDef::Inst(st_arr_iid),
        ty: st_arr_ty,
    });
    st_lifted.module.insts.push(Inst {
        op: Op::AllocArray {
            shape: Some(st_shared_cid),
        },
        result: Some(st_arr_vid),
        block: st_bb,
        loc: None,
    });
    let st_len_vid = ValueId::new(st_lifted.module.values.len() as u32);
    let st_len_iid = InstId::new(st_lifted.module.insts.len() as u32);
    st_lifted.module.values.push(Value {
        def: ValueDef::Inst(st_len_iid),
        ty: Ty::Static(StaticTy::I32),
    });
    st_lifted.module.insts.push(Inst {
        op: Op::ArrayLen { arr: st_arr_vid },
        result: Some(st_len_vid),
        block: st_bb,
        loc: None,
    });
    st_lifted.module.blocks[st_bb.index()]
        .insts
        .splice(st_ret_pos..st_ret_pos, [st_arr_iid, st_len_iid]);
    let st_ret_iid = *st_lifted.module.blocks[st_bb.index()].insts.last().unwrap();
    st_lifted.module.insts[st_ret_iid.index()].op = Op::Return {
        value: Some(st_len_vid),
    };
    assert!(verify_module(&st_lifted.module).is_ok());

    let st_rewritten =
        rewrite_lossless(&st_lifted, &st_base, LowerOptions::default()).expect("static rewrite");
    let st_lowered = lower_lossless(
        &st_lifted,
        Version::new(0, 1, 0, 7),
        LowerOptions::default(),
    )
    .expect("static lower_lossless");
    for st_out in [&st_rewritten, &st_lowered] {
        let st_bytes = encode(st_out).expect("encode static lossless");
        let st_dec = decode(&st_bytes).expect("decode static lossless");
        let (_, sm) = st_dec.all_methods().next().unwrap();
        let MethodCode::Static(StaticMethodCode {
            storage: StaticCodeStorage::Decoded(sbcs),
            entities: sents,
        }) = &sm.body.as_ref().unwrap().code
        else {
            panic!("expected static decoded body");
        };
        let lda_lits: Vec<LiteralArrayIdx> = sbcs
            .iter()
            .filter_map(|bc| match *bc {
                S::LdaConst(_, eid) => {
                    match sents.get(&(StaticEntityKind::LiteralarrayId, eid.0)) {
                        Some(&StaticEntityRef::LiteralArray(idx)) => Some(idx),
                        _ => None,
                    }
                }
                _ => None,
            })
            .collect();
        assert_eq!(lda_lits.len(), 3);
        assert_ne!(
            lda_lits[0], lda_lits[1],
            "static LdaConst occurrences 0 and 1 must keep distinct duplicate literal array slots"
        );
    }
}

/// All wire-only tags & payloads (`ArrayU8([255])` vs `ArrayI8([-1])`, `NullValue(0x7f)`,
/// `Accessor(0x03)`, `BuiltinTypeIndex(3)`, `EtsImplements("LMyIface;")`, `-0.0` & quiet `NaN`
/// `f32`/`f64` bit patterns, `NestedArray` vs `NestedBufferIndex`, `static_core` `AsyncMethod`,
/// and synthetic class/method insertion shifting `MethodIdx`s by `+1` without double-remapping).
#[test]
fn wire_tags_typed_arrays_async_method_and_method_idx_shift_roundtrip_losslessly() {
    let mut strings = StringPool::new();
    // Pre-intern `"L_AAA;"` at `StringId(0)` so inserting synthesized class `"L_AAA;"`
    // sorts BEFORE `"L_GLOBAL;"` in `File::classes: BTreeMap<StringId, Class>`,
    // shifting `func_main_0` from `MethodIdx(0)` to `MethodIdx(1)`!
    let _aaa_sid = strings.get_or_intern("L_AAA;");
    let iface_sid = strings.get_or_intern("LMyIface;");
    let nan32 = f32::from_bits(0x7fc0_1234);
    let nan64 = f64::from_bits(0x7ff8_0000_1234_5678);

    let literal_arrays = vec![
        // 0: `ArrayU8([255])` -> lifts to `TypedArrayLiteral { U8, [Int32(255)] }`
        LiteralArray {
            source_offset: Some(0x2000),
            values: vec![LiteralValue::ArrayU8(vec![255])],
        },
        // 1: `ArrayI8([-1])` -> lifts to `TypedArrayLiteral { I8, [Int32((-1i32) as u32)] }`
        LiteralArray {
            source_offset: Some(0x2010),
            values: vec![LiteralValue::ArrayI8(vec![-1])],
        },
        // 2: Shared child array `[Integer8(9)]`
        LiteralArray {
            source_offset: Some(0x2020),
            values: vec![LiteralValue::Integer8(9)],
        },
        // 3: Heterogeneous wire tag showcase + `Method` / `Getter` + `LiteralArray` vs `LiteralBufferIndex`
        LiteralArray {
            source_offset: Some(0x2030),
            values: vec![
                LiteralValue::NullValue(0x7F),
                LiteralValue::Accessor(0x03),
                LiteralValue::BuiltinTypeIndex(3),
                LiteralValue::EtsImplements(iface_sid),
                LiteralValue::Float(-0.0),
                LiteralValue::Float(nan32),
                LiteralValue::Double(-0.0),
                LiteralValue::Double(nan64),
                LiteralValue::Method(MethodIdx(0)),
                LiteralValue::Getter(MethodIdx(0)),
                LiteralValue::LiteralArray(LiteralArrayIdx(2)),
                LiteralValue::LiteralBufferIndex(LiteralArrayIdx(2)),
            ],
        },
    ];

    let code = vec![
        Bytecode::Createarraywithbuffer(Imm(0), EntityId(0)),
        Bytecode::Sta(Reg(0)),
        Bytecode::Createarraywithbuffer(Imm(1), EntityId(1)),
        Bytecode::Sta(Reg(1)),
        Bytecode::Createarraywithbuffer(Imm(2), EntityId(2)),
        Bytecode::Return,
    ];
    let entities: MethodEntities = HashMap::from([
        (
            (EntityKind::LiteralarrayId, 0),
            EntityRef::LiteralArray(LiteralArrayIdx(0)),
        ),
        (
            (EntityKind::LiteralarrayId, 1),
            EntityRef::LiteralArray(LiteralArrayIdx(1)),
        ),
        (
            (EntityKind::LiteralarrayId, 2),
            EntityRef::LiteralArray(LiteralArrayIdx(3)),
        ),
    ])
    .into();
    let base_file = build_single_method_dynamic_file(
        Version::new(12, 0, 6, 0),
        strings,
        code,
        entities,
        2,
        3,
        literal_arrays,
    );

    let mut lifted = lift_lossless(&base_file, &LiftOptions::default()).expect("lift_lossless");
    // Verify canonical semantic `Const` normalization in `lifted.module.consts`:
    let has_u8_255 = (0..lifted.module.consts.len()).any(|i| {
        matches!(
            lifted.module.consts.get(erek_ir::ConstId::new(i as u32)),
            Some(ConstView::TypedArrayLiteral { tag: TypedArrayTag::U8, items })
                if items.len() == 1
                    && lifted.module.consts.get(items[0]) == Some(ConstView::Int32(255))
        )
    });
    let has_i8_neg1 = (0..lifted.module.consts.len()).any(|i| {
        matches!(
            lifted.module.consts.get(erek_ir::ConstId::new(i as u32)),
            Some(ConstView::TypedArrayLiteral { tag: TypedArrayTag::I8, items })
                if items.len() == 1
                    && lifted.module.consts.get(items[0]) == Some(ConstView::Int32((-1_i32) as u32))
        )
    });
    assert!(has_u8_255, "ArrayU8([255]) must normalize to Int32(255)");
    assert!(
        has_i8_neg1,
        "ArrayI8([-1]) must normalize to Int32((-1i32) as u32)"
    );

    // Synthesize class `"L_AAA;"` + method `"prepended_helper"` so `func_main_0` shifts
    // from `MethodIdx(0)` to `MethodIdx(1)` in `File::classes`!
    let aaa_sym = lifted.module.sym.intern("L_AAA;");
    let helper_sym = lifted.module.sym.intern("prepended_helper");
    let synth_cid = ClassId::new(lifted.module.classes.len() as u32);
    let synth_fid = FuncId::new(lifted.module.functions.len() as u32);
    let mut aaa_cls = ClassData::new(aaa_sym, aaa_sym);
    aaa_cls.modifiers = Modifiers::PUBLIC;
    aaa_cls.methods.push(synth_fid);
    lifted.module.classes.push(aaa_cls);

    let synth_bb = erek_ir::BlockId::new(lifted.module.blocks.len() as u32);
    let synth_ret = InstId::new(lifted.module.insts.len() as u32);
    lifted.module.blocks.push(Block {
        insts: vec![synth_ret],
        preds: Vec::new(),
    });
    lifted.module.insts.push(Inst {
        op: Op::Return { value: None },
        result: None,
        block: synth_bb,
        loc: None,
    });
    let mut helper_fn = FunctionData::new(synth_cid, helper_sym, FunctionKind::Function);
    helper_fn.modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    helper_fn.blocks.push(synth_bb);
    lifted.module.functions.push(helper_fn);
    assert!(verify_module(&lifted.module).is_ok());

    for out_file in [
        rewrite_lossless_owned(&lifted, base_file.clone(), LowerOptions::default())
            .expect("rewrite_lossless_owned"),
        lower_lossless(&lifted, Version::new(12, 0, 6, 0), LowerOptions::default())
            .expect("lower_lossless"),
    ] {
        let encoded = encode(&out_file).expect("encode dynamic shifted");
        let decoded = decode(&encoded).expect("decode dynamic shifted");

        // Locate `func_main_0`'s new `MethodIdx` (must be `MethodIdx(1)` after `"L_AAA;"`).
        let main_midx = MethodIdx(
            decoded
                .all_methods()
                .position(|(_, m)| decoded.strings.as_str(m.name) == Some("func_main_0"))
                .expect("func_main_0 present") as u32,
        );
        assert_eq!(main_midx, MethodIdx(1));

        assert!(
            decoded
                .literal_arrays
                .iter()
                .any(|la| la.values == vec![LiteralValue::ArrayU8(vec![255])])
        );
        assert!(
            decoded
                .literal_arrays
                .iter()
                .any(|la| la.values == vec![LiteralValue::ArrayI8(vec![-1])])
        );

        let showcase = decoded
            .literal_arrays
            .iter()
            .find(|la| la.values.len() == 12)
            .expect("12-element showcase literal array");
        assert_eq!(showcase.values[0], LiteralValue::NullValue(0x7F));
        assert_eq!(showcase.values[1], LiteralValue::Accessor(0x03));
        assert_eq!(showcase.values[2], LiteralValue::BuiltinTypeIndex(3));
        assert!(
            matches!(showcase.values[3], LiteralValue::EtsImplements(sid) if decoded.strings.as_str(sid) == Some("LMyIface;"))
        );
        assert!(
            matches!(showcase.values[4], LiteralValue::Float(f) if f.to_bits() == (-0.0_f32).to_bits())
        );
        assert!(
            matches!(showcase.values[5], LiteralValue::Float(f) if f.to_bits() == nan32.to_bits())
        );
        assert!(
            matches!(showcase.values[6], LiteralValue::Double(d) if d.to_bits() == (-0.0_f64).to_bits())
        );
        assert!(
            matches!(showcase.values[7], LiteralValue::Double(d) if d.to_bits() == nan64.to_bits())
        );
        assert_eq!(
            showcase.values[8],
            LiteralValue::Method(main_midx),
            "Method literal tag must remap exactly once to shifted MethodIdx(1)"
        );
        assert_eq!(
            showcase.values[9],
            LiteralValue::Getter(main_midx),
            "Getter literal tag must remap exactly once to shifted MethodIdx(1)"
        );
        let LiteralValue::LiteralArray(child_a) = showcase.values[10] else {
            panic!("expected NestedArray at index 10");
        };
        let LiteralValue::LiteralBufferIndex(child_b) = showcase.values[11] else {
            panic!("expected NestedBufferIndex at index 11");
        };
        assert_eq!(child_a, child_b);
        assert_eq!(
            decoded.literal_arrays[child_a.index()].values,
            vec![LiteralValue::Integer8(9)]
        );
    }

    // Static `0.1.0.7` `LiteralValue::AsyncMethod` (`0x18`) preservation + genuine `MethodIdx` shift:
    let mut sb = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let _aaa_cls = sb.add_class("LAaaFirst;", AccessFlags::PUBLIC);
    let glob = sb.add_class("Lcom/example/ETSGLOBAL;", AccessFlags::PUBLIC);
    let i32_arr = sb.add_region_only_external_class("[I");
    let st_la = sb.add_typed_literal_array(StaticTypedArray::I32(vec![1]));
    let p_ret = sb.add_proto(StaticType::Reference(i32_arr), &[]);
    let m_async = sb.add_method(
        glob,
        "asyncEntry",
        p_ret,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    sb.method_set_body(
        m_async,
        1,
        0,
        &[
            S::LdaConst(Reg(0), st_la.entity_id()),
            S::LdaObj(Reg(0)),
            S::ReturnObj,
        ],
    )
    .unwrap();
    let mut st_file = decode(&sb.finalize().unwrap()).unwrap();
    assert_eq!(
        st_file
            .all_methods()
            .position(|(_, m)| st_file.strings.as_str(m.name) == Some("asyncEntry")),
        Some(0),
        "asyncEntry must start at MethodIdx(0) before prepending firstFn onto LAaaFirst;"
    );
    // Replace `st_file.literal_arrays[0]` with `[AsyncMethod(MethodIdx(0))]` in-memory to
    // verify `AsyncMethod` (`0x18`) lifts to `LitMethodKind::Method` and round-trips as
    // `LiteralValue::AsyncMethod` through `lower_lossless` & `rewrite_lossless`!
    st_file.literal_arrays[0] = LiteralArray {
        source_offset: Some(0x3300),
        values: vec![LiteralValue::AsyncMethod(MethodIdx(0))],
    };

    let mut st_lifted =
        lift_lossless(&st_file, &LiftOptions::default()).expect("lift static AsyncMethod");
    // Synthesize `firstFn` onto `LAaaFirst;` (which sorts before `Lcom/example/ETSGLOBAL;` in
    // `st_file.classes`) so `asyncEntry` genuinely shifts from `MethodIdx(0)` to `MethodIdx(1)`!
    let first_cid = st_lifted
        .module
        .classes
        .iter()
        .enumerate()
        .find_map(|(ci, c)| {
            (st_lifted.module.sym.as_str(c.descriptor) == Some("LAaaFirst;"))
                .then_some(ClassId::new(ci as u32))
        })
        .expect("LAaaFirst; class");
    let first_fn_sym = st_lifted.module.sym.intern("firstFn");
    let first_fid = FuncId::new(st_lifted.module.functions.len() as u32);
    st_lifted.module.classes[first_cid.index()]
        .methods
        .push(first_fid);

    let first_bb = erek_ir::BlockId::new(st_lifted.module.blocks.len() as u32);
    let first_ret = InstId::new(st_lifted.module.insts.len() as u32);
    st_lifted.module.blocks.push(Block {
        insts: vec![first_ret],
        preds: Vec::new(),
    });
    st_lifted.module.insts.push(Inst {
        op: Op::Return { value: None },
        result: None,
        block: first_bb,
        loc: None,
    });
    let mut first_fn = FunctionData::with_dialect(
        first_cid,
        first_fn_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
    );
    first_fn.modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    first_fn.frame_abi = erek_ir::FrameAbi::for_static_arkts(true);
    first_fn.blocks.push(first_bb);
    st_lifted.module.functions.push(first_fn);
    assert!(verify_module(&st_lifted.module).is_ok());

    for st_out in [
        rewrite_lossless(&st_lifted, &st_file, LowerOptions::default())
            .expect("rewrite static AsyncMethod"),
        lower_lossless(
            &st_lifted,
            Version::new(0, 1, 0, 7),
            LowerOptions::default(),
        )
        .expect("lower_lossless static AsyncMethod"),
    ] {
        let async_midx = MethodIdx(
            st_out
                .all_methods()
                .position(|(_, m)| st_out.strings.as_str(m.name) == Some("asyncEntry"))
                .unwrap() as u32,
        );
        assert_eq!(async_midx, MethodIdx(1));
        assert!(
            st_out
                .literal_arrays
                .iter()
                .any(|la| la.values == vec![LiteralValue::AsyncMethod(async_midx)]),
            "static AsyncMethod (0x18) must survive and remap to shifted {async_midx:?}: {:?}",
            st_out.literal_arrays
        );
    }
}

/// `B2`: 4-bucket wire annotation retention (`compile_time`, `runtime`, `compile_time_type`,
/// `runtime_type`), `i64::MAX` / `u64::MAX` exact scalars, nested `AnnotationValue::Annotation`,
/// inline `AnnotationValue::LiteralArray` + nested `LiteralArrayIdx`, `ParamAnnotations`,
/// `_ESSlotNumberAnnotation` sync, and mutation/clearing invalidation in both `lower_lossless`
/// and `rewrite_lossless`.
#[test]
fn annotations_4_buckets_exact_64bit_nested_param_anns_slot_sync_and_mutation_invalidation() {
    let mut strings = StringPool::new();
    let g_sid = strings.get_or_intern("L_GLOBAL;");
    let ann_ct_sid = strings.get_or_intern("LAnnCt;");
    let ann_rt_sid = strings.get_or_intern("LAnnRt;");
    let ann_ctt_sid = strings.get_or_intern("LAnnCtt;");
    let ann_rtt_sid = strings.get_or_intern("LAnnRtt;");
    let ann_nested_sid = strings.get_or_intern("LAnnNested;");
    let slot_ann_sid = strings.get_or_intern("L_ESSlotNumberAnnotation;");
    let slot_elem_sid = strings.get_or_intern("SlotNumber");
    let k_i64 = strings.get_or_intern("big_i64");
    let k_u64 = strings.get_or_intern("big_u64");
    let k_nested = strings.get_or_intern("nested");
    let k_lit = strings.get_or_intern("inline_lit");
    let k_inner = strings.get_or_intern("inner_k");
    let k_target = strings.get_or_intern("target_fn");
    let f_name_sid = strings.get_or_intern("TAGGED_FIELD");
    let m_name_sid = strings.get_or_intern("func_main_0");
    let prop_sid = strings.get_or_intern("x");

    let mk_ann_cls = |sid| Class {
        descriptor: sid,
        name: sid,
        access_flags: AccessFlags::PUBLIC | AccessFlags::ANNOTATION,
        source_lang: FileSourceLang::ArkTs,
        source_file: None,
        is_external: false,
        super_class: None,
        interfaces: Vec::new(),
        methods: Vec::new(),
        fields: Vec::new(),
        annotations: Annotations::default(),
    };

    let nested_child_lit = LiteralArray {
        source_offset: Some(0x4100),
        values: vec![LiteralValue::Integer8(77)],
    };

    let four_bucket_anns = Annotations {
        compile_time: vec![FileAnnotation {
            class_descriptor: ann_ct_sid,
            elements: vec![
                AnnotationElem {
                    name: k_i64,
                    value: AnnotationValue::I64(i64::MAX),
                },
                AnnotationElem {
                    name: k_u64,
                    value: AnnotationValue::U64(u64::MAX),
                },
            ],
        }],
        runtime: vec![FileAnnotation {
            class_descriptor: ann_rt_sid,
            elements: vec![
                AnnotationElem {
                    name: k_nested,
                    value: AnnotationValue::Annotation(Box::new(FileAnnotation {
                        class_descriptor: ann_nested_sid,
                        elements: vec![AnnotationElem {
                            name: k_inner,
                            value: AnnotationValue::I32(12345),
                        }],
                    })),
                },
                AnnotationElem {
                    name: k_lit,
                    value: AnnotationValue::LiteralArray(vec![
                        LiteralValue::BuiltinTypeIndex(5),
                        LiteralValue::LiteralArray(LiteralArrayIdx(0)),
                    ]),
                },
            ],
        }],
        compile_time_type: vec![FileAnnotation {
            class_descriptor: ann_ctt_sid,
            elements: vec![AnnotationElem {
                name: k_inner,
                value: AnnotationValue::U16(65000),
            }],
        }],
        runtime_type: vec![FileAnnotation {
            class_descriptor: ann_rtt_sid,
            elements: vec![AnnotationElem {
                name: k_target,
                value: AnnotationValue::Method {
                    name: m_name_sid,
                    offset: 0,
                    method: Some(MethodIdx(0)),
                },
            }],
        }],
    };

    let mut method_anns = four_bucket_anns.clone();
    // Deliberately stale `SlotNumber = 99` before body lowering (actual body uses 1 8-bit IC slot!).
    method_anns.runtime.push(FileAnnotation {
        class_descriptor: slot_ann_sid,
        elements: vec![AnnotationElem {
            name: slot_elem_sid,
            value: AnnotationValue::U32(99),
        }],
    });

    let param_anns = ParamAnnotations {
        compile_time: vec![
            vec![FileAnnotation {
                class_descriptor: ann_ct_sid,
                elements: vec![AnnotationElem {
                    name: k_inner,
                    value: AnnotationValue::I8(-12),
                }],
            }],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ],
        runtime: vec![
            Vec::new(),
            vec![FileAnnotation {
                class_descriptor: ann_rt_sid,
                elements: vec![AnnotationElem {
                    name: k_target,
                    value: AnnotationValue::Method {
                        name: m_name_sid,
                        offset: 0,
                        method: Some(MethodIdx(0)),
                    },
                }],
            }],
            Vec::new(),
            Vec::new(),
        ],
    };

    let method = Method {
        name: m_name_sid,
        offset: 0,
        access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
        function_kind: FileFunctionKind::Function,
        source_lang: FileSourceLang::EcmaScript,
        is_external: false,
        return_type: Some(Type::Tagged),
        arg_types: vec![Type::Tagged; 4],
        body: Some(MethodBody {
            num_vregs: 1,
            num_args: 4,
            code: MethodCode::Decoded(vec![
                Bytecode::Lda(Reg(4)),
                Bytecode::Ldobjbyname(Imm(0), EntityId(0)),
                Bytecode::Return,
            ]),
            entities: HashMap::from([((EntityKind::StringId, 0), EntityRef::string(prop_sid))])
                .into(),
            try_blocks: Vec::new(),
            ic_size: Some(99),
        }),
        annotations: method_anns,
        param_annotations: param_anns,
        debug: None,
    };

    let field = Field {
        name: f_name_sid,
        offset: 0,
        field_type: Type::I32,
        access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
        is_external: false,
        initial_value: Some(FieldValue::I32(7)),
        annotations: four_bucket_anns.clone(),
    };

    let g_cls = Class {
        descriptor: g_sid,
        name: g_sid,
        access_flags: AccessFlags::PUBLIC,
        source_lang: FileSourceLang::ArkTs,
        source_file: None,
        is_external: false,
        super_class: None,
        interfaces: Vec::new(),
        methods: vec![method],
        fields: vec![field],
        annotations: four_bucket_anns,
    };

    let mut classes = BTreeMap::new();
    for sid in [
        ann_ct_sid,
        ann_rt_sid,
        ann_ctt_sid,
        ann_rtt_sid,
        ann_nested_sid,
        slot_ann_sid,
    ] {
        classes.insert(sid, mk_ann_cls(sid));
    }
    classes.insert(g_sid, g_cls);

    let base_file = File {
        version: Version::new(12, 0, 6, 0),
        checksum: 0,
        size: 0,
        file_type: FileType::Dynamic,
        strings,
        classes,
        literal_arrays: vec![nested_child_lit],
        literal_array_header_offsets: Vec::new(),
    };

    // Case 1: Untouched annotations -> all 4 buckets, `i64::MAX`, `u64::MAX`, nested
    // `AnnotationValue::Annotation`, inline `AnnotationValue::LiteralArray` + nested
    // `LiteralArrayIdx`, and `ParamAnnotations` replay verbatim while `_ESSlotNumberAnnotation`
    // synchronizes to lowered `ic_size`!
    let lifted = lift_lossless(&base_file, &LiftOptions::default()).expect("lift_lossless");
    let expected_ic = {
        let bodies =
            erek_abc_ir::lower_module_bodies(&lifted.module, &base_file, LowerOptions::default())
                .unwrap();
        bodies[0].as_ref().unwrap().ic_size.unwrap()
    };
    assert_ne!(expected_ic, 99);

    for out_file in [
        lower_lossless(&lifted, Version::new(12, 0, 6, 0), LowerOptions::default())
            .expect("lower_lossless"),
        rewrite_lossless(&lifted, &base_file, LowerOptions::default()).expect("rewrite_lossless"),
    ] {
        let g_out_sid = out_file.strings.get("L_GLOBAL;").unwrap();
        let g_out = &out_file.classes[&g_out_sid];

        for entity_anns in [&g_out.annotations, &g_out.fields[0].annotations] {
            assert_eq!(entity_anns.compile_time.len(), 1);
            assert_eq!(entity_anns.runtime.len(), 1);
            assert_eq!(entity_anns.compile_time_type.len(), 1);
            assert_eq!(entity_anns.runtime_type.len(), 1);
            assert_eq!(
                entity_anns.compile_time[0].elements[0].value,
                AnnotationValue::I64(i64::MAX)
            );
            assert_eq!(
                entity_anns.compile_time[0].elements[1].value,
                AnnotationValue::U64(u64::MAX)
            );
            let AnnotationValue::Annotation(nested_box) = &entity_anns.runtime[0].elements[0].value
            else {
                panic!("expected nested AnnotationValue::Annotation");
            };
            assert_eq!(nested_box.elements[0].value, AnnotationValue::I32(12345));
            let AnnotationValue::LiteralArray(inline_vals) =
                &entity_anns.runtime[0].elements[1].value
            else {
                panic!("expected inline AnnotationValue::LiteralArray");
            };
            assert_eq!(inline_vals[0], LiteralValue::BuiltinTypeIndex(5));
            let LiteralValue::LiteralArray(nested_idx) = inline_vals[1] else {
                panic!("expected nested LiteralArrayIdx inside inline annotation literal array");
            };
            assert_eq!(
                out_file.literal_arrays[nested_idx.index()].values,
                vec![LiteralValue::Integer8(77)]
            );
        }

        let m_out = &g_out.methods[0];
        assert_eq!(m_out.annotations.compile_time.len(), 1);
        assert_eq!(m_out.annotations.compile_time_type.len(), 1);
        assert_eq!(m_out.annotations.runtime_type.len(), 1);
        assert_eq!(m_out.param_annotations.compile_time[0].len(), 1);
        assert_eq!(m_out.param_annotations.runtime[1].len(), 1);

        let slot_sid = out_file.strings.get("L_ESSlotNumberAnnotation;").unwrap();
        let slot_ann = m_out
            .annotations
            .runtime
            .iter()
            .find(|a| a.class_descriptor == slot_sid)
            .expect("_ESSlotNumberAnnotation present");
        assert_eq!(
            slot_ann.elements[0].value,
            AnnotationValue::U32(expected_ic),
            "_ESSlotNumberAnnotation must sync to newly lowered ic_size"
        );
    }

    // Case 2: Mutating IR annotations on class, field, and method invalidates the stale
    // 4-bucket wire templates in BOTH `lower_lossless` and `rewrite_lossless`, and composite
    // `AnnValue::Const(array_cid)` materializes into `AnnotationValue::LiteralArray`!
    let mut mutated = lifted;
    let g_idx = mutated.module_class_by_desc("L_GLOBAL;").unwrap().index();
    let ann_rt_cid = ClassId::new(
        mutated
            .module
            .classes
            .iter()
            .position(|c| mutated.module.sym.as_str(c.descriptor) == Some("LAnnRt;"))
            .unwrap() as u32,
    );
    let c10 = mutated.module.consts.intern(Const::Int32(10));
    let c20 = mutated.module.consts.intern(Const::Int32(20));
    let arr_cid = mutated.module.consts.push_array(vec![c10, c20]);
    let k_arr_sym = mutated.module.sym.intern("rebuilt_arr");

    // Replace class annotations with a single annotation carrying composite `AnnValue::Const(arr_cid)`.
    mutated.module.classes[g_idx].annotations = vec![IrAnnotation {
        class: ann_rt_cid,
        elements: vec![(k_arr_sym, AnnValue::Const(arr_cid))],
    }];
    // Clear field annotations completely.
    mutated.module.classes[g_idx].fields[0].annotations.clear();
    // Replace method annotations completely and add an extra parameter (invalidating `ParamAnnotations`).
    mutated.module.functions[0].annotations = vec![IrAnnotation {
        class: ann_rt_cid,
        elements: vec![(k_arr_sym, AnnValue::Const(arr_cid))],
    }];
    let extra_param = ValueId::new(mutated.module.values.len() as u32);
    mutated.module.values.push(Value {
        def: ValueDef::Param(4),
        ty: Ty::Any,
    });
    mutated.module.functions[0].params.push(extra_param);

    for out_file in [
        lower_lossless(&mutated, Version::new(12, 0, 6, 0), LowerOptions::default())
            .expect("lower_lossless mutated annotations"),
        rewrite_lossless(&mutated, &base_file, LowerOptions::default())
            .expect("rewrite_lossless mutated annotations"),
    ] {
        let g_out_sid = out_file.strings.get("L_GLOBAL;").unwrap();
        let g_out = &out_file.classes[&g_out_sid];

        // Stale `runtime` / `compile_time_type` / `runtime_type` buckets wiped on mutated class,
        // and canonical `build_annotations` materializes the new IR annotation into `compile_time`!
        assert!(g_out.annotations.runtime.is_empty());
        assert!(g_out.annotations.compile_time_type.is_empty());
        assert!(g_out.annotations.runtime_type.is_empty());
        assert_eq!(g_out.annotations.compile_time.len(), 1);
        assert_eq!(
            g_out.annotations.compile_time[0].elements[0].value,
            AnnotationValue::LiteralArray(vec![
                LiteralValue::Integer(10),
                LiteralValue::Integer(20),
            ]),
            "composite AnnValue::Const(ArrayLiteral) must materialize as AnnotationValue::LiteralArray"
        );

        // Cleared field annotations must wipe all 4 buckets (even on `rewrite_lossless`!).
        assert!(g_out.fields[0].annotations.compile_time.is_empty());
        assert!(g_out.fields[0].annotations.runtime.is_empty());
        assert!(g_out.fields[0].annotations.compile_time_type.is_empty());
        assert!(g_out.fields[0].annotations.runtime_type.is_empty());

        // Mutated method annotations wiped stale `runtime`, `compile_time_type`, and `runtime_type`
        // buckets while rebuilding `compile_time` + `_ESSlotNumberAnnotation` and clearing
        // `ParamAnnotations` because `params.len()` changed!
        let m_out = &g_out.methods[0];
        assert!(m_out.annotations.runtime.is_empty());
        assert!(m_out.annotations.compile_time_type.is_empty());
        assert!(m_out.annotations.runtime_type.is_empty());
        assert!(m_out.param_annotations.compile_time.is_empty());
        assert!(m_out.param_annotations.runtime.is_empty());
        let slot_sid = out_file.strings.get("L_ESSlotNumberAnnotation;").unwrap();
        assert!(
            m_out
                .annotations
                .compile_time
                .iter()
                .chain(m_out.annotations.runtime.iter())
                .any(|a| a.class_descriptor == slot_sid)
        );
    }
}

trait LiftedTestExt {
    fn module_class_by_desc(&self, desc: &str) -> Option<ClassId>;
}

impl LiftedTestExt for LiftedAbc {
    fn module_class_by_desc(&self, desc: &str) -> Option<ClassId> {
        self.module
            .classes
            .iter()
            .enumerate()
            .find(|(_, c)| self.module.sym.as_str(c.descriptor) == Some(desc))
            .map(|(i, _)| ClassId::new(i as u32))
    }
}

/// `B3` & `M5`: Standalone `_ESScopeNamesRecord`, `--merge-abc` `scopeNames` (untouched and
/// mutated without duplicate fields!), `typeSummaryOffset` (`Type::U32` `LiteralArrayRef`),
/// `static_exported_classes = None` vs `Some([])`, `static_region_only_classes` +
/// `static_known_external_classes` under newly synthesized external classes (`[I`), and
/// `LowerError::IncompatibleLosslessVersion`.
#[test]
fn container_wire_fields_static_visibility_metadata_and_version_mismatch_guard() {
    // 1. Dynamic container with standalone `_ESScopeNamesRecord`, `--merge-abc` `scopeNames`,
    //    and `typeSummaryOffset` `Type::U32` `LiteralArrayRef` fields (`B3`).
    let mut strings = StringPool::new();
    let scope_rec_sid = strings.get_or_intern(ES_SCOPE_NAMES_RECORD_DESCRIPTOR);
    let file_key_sid = strings.get_or_intern("entry/src/main/ets/Index.ets");
    let merged_cls_sid = strings.get_or_intern("Lentry/Index;");
    let scope_field_sid = strings.get_or_intern(SCOPE_NAMES_FIELD);
    let type_sum_sid = strings.get_or_intern(TYPE_SUMMARY_OFFSET_FIELD);
    let m_sid = strings.get_or_intern("func_main_0");
    let s_scope_a = strings.get_or_intern("standalone_scope");
    let s_scope_b = strings.get_or_intern("merged_scope");

    let literal_arrays = vec![
        // 0: standalone `_ESScopeNamesRecord` literal array (with `Integer8` wire tag)
        LiteralArray {
            source_offset: Some(0x5100),
            values: vec![LiteralValue::String(s_scope_a), LiteralValue::Integer8(1)],
        },
        // 1: `--merge-abc` `scopeNames` literal array
        LiteralArray {
            source_offset: Some(0x5200),
            values: vec![LiteralValue::String(s_scope_b), LiteralValue::Integer8(2)],
        },
        // 2: `typeSummaryOffset` wire-only `Type::U32` `LiteralArrayRef` (`initial_value: None` in IR!)
        LiteralArray {
            source_offset: Some(0x5300),
            values: vec![
                LiteralValue::BuiltinTypeIndex(9),
                LiteralValue::Integer8(99),
            ],
        },
    ];

    let scope_rec_cls = Class {
        descriptor: scope_rec_sid,
        name: scope_rec_sid,
        access_flags: AccessFlags::PUBLIC,
        source_lang: FileSourceLang::EcmaScript,
        source_file: None,
        is_external: false,
        super_class: None,
        interfaces: Vec::new(),
        methods: Vec::new(),
        fields: vec![Field {
            name: file_key_sid,
            offset: 0,
            field_type: Type::U32,
            access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
            is_external: false,
            initial_value: Some(FieldValue::LiteralArrayRef {
                index: LiteralArrayIdx(0),
                source_offset: Some(0x5100),
            }),
            annotations: Annotations::default(),
        }],
        annotations: Annotations::default(),
    };

    let merged_cls = Class {
        descriptor: merged_cls_sid,
        name: merged_cls_sid,
        access_flags: AccessFlags::PUBLIC,
        source_lang: FileSourceLang::ArkTs,
        source_file: None,
        is_external: false,
        super_class: None,
        interfaces: Vec::new(),
        methods: vec![Method {
            name: m_sid,
            offset: 0,
            access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
            function_kind: FileFunctionKind::Function,
            source_lang: FileSourceLang::ArkTs,
            is_external: false,
            return_type: Some(Type::Tagged),
            arg_types: vec![Type::Tagged; 3],
            body: Some(MethodBody {
                num_vregs: 0,
                num_args: 3,
                code: MethodCode::Decoded(vec![Bytecode::Returnundefined]),
                entities: MethodEntities::new(),
                try_blocks: Vec::new(),
                ic_size: Some(0),
            }),
            annotations: Annotations::default(),
            param_annotations: ParamAnnotations::default(),
            debug: None,
        }],
        fields: vec![
            Field {
                name: scope_field_sid,
                offset: 0,
                field_type: Type::U32,
                access_flags: AccessFlags::STATIC,
                is_external: false,
                initial_value: Some(FieldValue::LiteralArrayRef {
                    index: LiteralArrayIdx(1),
                    source_offset: Some(0x5200),
                }),
                annotations: Annotations::default(),
            },
            Field {
                name: type_sum_sid,
                offset: 0,
                field_type: Type::U32,
                access_flags: AccessFlags::STATIC,
                is_external: false,
                initial_value: Some(FieldValue::LiteralArrayRef {
                    index: LiteralArrayIdx(2),
                    source_offset: Some(0x5300),
                }),
                annotations: Annotations::default(),
            },
        ],
        annotations: Annotations::default(),
    };

    let dyn_base = File {
        version: Version::new(12, 0, 6, 0),
        checksum: 0,
        size: 0,
        file_type: FileType::Dynamic,
        strings,
        classes: BTreeMap::from([(scope_rec_sid, scope_rec_cls), (merged_cls_sid, merged_cls)]),
        literal_arrays,
        literal_array_header_offsets: Vec::new(),
    };

    let mut dyn_lifted =
        lift_lossless(&dyn_base, &LiftOptions::default()).expect("lift dynamic B3 container");

    // `M5`: Cross-version `lower_lossless` MUST fail with `LowerError::IncompatibleLosslessVersion`!
    let ver_err = lower_lossless(
        &dyn_lifted,
        Version::new(12, 0, 2, 0),
        LowerOptions::default(),
    )
    .expect_err("mismatched version must fail");
    assert!(matches!(
        ver_err,
        LowerError::IncompatibleLosslessVersion {
            expected,
            requested,
        } if expected == Version::new(12, 0, 6, 0) && requested == Version::new(12, 0, 2, 0)
    ));
    // Intentional cross-version retargeting still works via canonical `lower_module`:
    assert!(lower_module(&dyn_lifted.module, Version::new(12, 0, 2, 0)).is_ok());

    // Untouched `lower_lossless` + `encode` + `decode`: preserves `_ESScopeNamesRecord`,
    // `scopeNames`, and `typeSummaryOffset` with ZERO duplicate fields!
    let dyn_out = lower_lossless(
        &dyn_lifted,
        Version::new(12, 0, 6, 0),
        LowerOptions::default(),
    )
    .unwrap();
    let dyn_dec = decode(&encode(&dyn_out).expect("encode B3")).expect("decode B3");
    let sr_cls = dyn_dec
        .class_by_str(ES_SCOPE_NAMES_RECORD_DESCRIPTOR)
        .expect("_ESScopeNamesRecord preserved");
    assert_eq!(sr_cls.fields.len(), 1);
    let Some(FieldValue::LiteralArrayRef { index: sr_idx, .. }) = sr_cls.fields[0].initial_value
    else {
        panic!("expected LiteralArrayRef on _ESScopeNamesRecord field");
    };
    assert!(matches!(
        dyn_dec.literal_arrays[sr_idx.index()].values.as_slice(),
        [LiteralValue::String(_), LiteralValue::Integer8(1)]
    ));

    let m_cls = dyn_dec
        .class_by_str("Lentry/Index;")
        .expect("Lentry/Index; preserved");
    assert_eq!(
        m_cls.fields.len(),
        2,
        "scopeNames and typeSummaryOffset must be restored in place with zero duplicate fields"
    );
    let Some(FieldValue::LiteralArrayRef { index: ts_idx, .. }) = m_cls.fields[1].initial_value
    else {
        panic!("expected LiteralArrayRef on typeSummaryOffset");
    };
    assert_eq!(
        dyn_dec.literal_arrays[ts_idx.index()].values,
        vec![
            LiteralValue::BuiltinTypeIndex(9),
            LiteralValue::Integer8(99)
        ]
    );

    // Mutate `ClassData::scope_names` in IR -> updates existing `scopeNames` slot in place
    // with ZERO duplicate `scopeNames` fields in both `lower_lossless` and `rewrite_lossless`!
    let idx_ci = dyn_lifted
        .module
        .classes
        .iter()
        .position(|c| dyn_lifted.module.sym.as_str(c.descriptor) == Some("Lentry/Index;"))
        .unwrap();
    let new_scope_sym = dyn_lifted.module.sym.intern("updated_scope");
    let c_new_scope = dyn_lifted
        .module
        .consts
        .intern(Const::String(new_scope_sym));
    let new_scope_arr = dyn_lifted.module.consts.push_array(vec![c_new_scope]);
    dyn_lifted.module.classes[idx_ci].scope_names = Some(new_scope_arr);

    for updated_file in [
        lower_lossless(
            &dyn_lifted,
            Version::new(12, 0, 6, 0),
            LowerOptions::default(),
        )
        .unwrap(),
        rewrite_lossless(&dyn_lifted, &dyn_base, LowerOptions::default()).unwrap(),
    ] {
        let u_cls = updated_file.class_by_str("Lentry/Index;").unwrap();
        assert_eq!(
            u_cls.fields.len(),
            2,
            "mutating ClassData::scope_names must update in place without emitting duplicate scopeNames"
        );
        let Some(FieldValue::LiteralArrayRef { index: sc_idx, .. }) = u_cls.fields[0].initial_value
        else {
            panic!("expected updated scopeNames LiteralArrayRef");
        };
        assert_eq!(updated_file.literal_arrays[sc_idx.index()].values.len(), 1);
    }

    // 2. Static `0.1.0.7` container metadata (`B3`):
    //    - `static_exported_classes = None` vs `Some(vec![])`
    //    - `static_region_only_classes` + `static_known_external_classes` when a NEW external
    //      array class `[I` is synthesized in IR after `lift_lossless`!
    for explicit_empty_exports in [false, true] {
        let mut sb = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
        let ext_header = sb.add_external_class("Lcom/ext/HeaderVisible;");
        let ext_region = sb.add_region_only_external_class("Lcom/ext/RegionOnly;");
        let glob = sb.add_class("Lcom/example/ETSGLOBAL;", AccessFlags::PUBLIC);
        let p = sb.add_proto(
            StaticType::Void,
            &[
                StaticType::Reference(ext_header),
                StaticType::Reference(ext_region),
            ],
        );
        let m = sb.add_method(glob, "entry", p, AccessFlags::PUBLIC | AccessFlags::STATIC);
        sb.method_set_body(m, 0, 2, &[S::ReturnVoid]).unwrap();

        let mut st_base = decode(&sb.finalize().unwrap()).unwrap();
        st_base.set_static_quickened_flag(1);
        if explicit_empty_exports {
            st_base.set_static_exported_classes(Some(Vec::new()));
        } else {
            st_base.set_static_exported_classes(None);
        }

        let mut st_lifted = lift_lossless(&st_base, &LiftOptions::default()).unwrap();
        // Synthesize a new external array class `[I` referenced by a new static field on `ETSGLOBAL`
        // so `[I` is inserted into `out.classes`, verifying `static_known_external_classes` is NOT
        // polluted with `[I` (`[I` remains `RegionHeader`-only after `encode` + `decode`)!
        let i32_arr_sym = st_lifted.module.sym.intern("[I");
        let i32_arr_cid = ClassId::new(st_lifted.module.classes.len() as u32);
        let mut i32_arr_cls = ClassData::new(i32_arr_sym, i32_arr_sym);
        i32_arr_cls.modifiers = Modifiers::EXTERNAL;
        i32_arr_cls.source_lang = erek_ir::SourceLang::ArkTS;
        st_lifted.module.classes.push(i32_arr_cls);

        let glob_ci = st_lifted
            .module
            .classes
            .iter()
            .position(|c| {
                st_lifted.module.sym.as_str(c.descriptor) == Some("Lcom/example/ETSGLOBAL;")
            })
            .unwrap();
        let synth_f_sym = st_lifted.module.sym.intern("SYNTH_ARR");
        st_lifted.module.classes[glob_ci].fields.push(FieldData {
            name: synth_f_sym,
            ty: Ty::Static(StaticTy::Reference(i32_arr_cid)),
            modifiers: Modifiers::PUBLIC | Modifiers::STATIC,
            initial_value: None,
            annotations: Vec::new(),
        });

        for st_out in [
            lower_lossless(
                &st_lifted,
                Version::new(0, 1, 0, 7),
                LowerOptions::default(),
            )
            .unwrap(),
            rewrite_lossless(&st_lifted, &st_base, LowerOptions::default()).unwrap(),
        ] {
            assert_eq!(st_out.static_quickened_flag(), 1);
            if explicit_empty_exports {
                assert_eq!(st_out.static_exported_classes(), Some(&[][..]));
            } else {
                assert_eq!(st_out.static_exported_classes(), None);
            }

            let encoded = encode(&st_out).expect("encode static container metadata");
            let decoded = decode(&encoded).expect("decode static container metadata");
            assert_eq!(decoded.static_quickened_flag(), 1);
            if explicit_empty_exports {
                assert_eq!(decoded.static_exported_classes(), Some(&[][..]));
            } else {
                // `None` triggers `ETSGLOBAL` auto-export on `encode`!
                assert_eq!(decoded.static_exported_classes().map(<[_]>::len), Some(1));
            }

            let hdr_sid = decoded.strings.get("Lcom/ext/HeaderVisible;").unwrap();
            let reg_sid = decoded.strings.get("Lcom/ext/RegionOnly;").unwrap();
            let arr_sid = decoded.strings.get("[I").unwrap();
            assert!(
                !decoded.is_static_region_only_class(hdr_sid),
                "Lcom/ext/HeaderVisible; must remain in top-level header.class_idx"
            );
            assert!(
                decoded.is_static_region_only_class(reg_sid),
                "Lcom/ext/RegionOnly; must remain RegionHeader-only"
            );
            assert!(
                decoded.is_static_region_only_class(arr_sid),
                "newly synthesized external [I must default to RegionHeader-only without polluting known_external_classes"
            );
        }
    }
}

/// `B4` & `M4`: Base-file fingerprint rejection before mutating bodies, post-transform literal
/// template invalidation fallback, `parallel: true` vs `parallel: false` bit-exact `.abc`
/// determinism in dynamic and static dialects, and `256 KiB`-stack `2_048`-level nested
/// literal-array DAG round-trip.
#[test]
fn base_fingerprint_rejection_template_invalidation_parallel_determinism_and_256k_stack_dag() {
    // 1. `B4`: `rewrite_lossless` / `rewrite_lossless_owned` reject mismatched `base_file`
    //    with `LowerError::IncompatibleBaseFile` BEFORE clearing/mutating method bodies.
    let base_a = build_single_method_dynamic_file(
        Version::new(12, 0, 6, 0),
        StringPool::new(),
        vec![
            Bytecode::Createarraywithbuffer(Imm(0), EntityId(0)),
            Bytecode::Return,
        ],
        HashMap::from([(
            (EntityKind::LiteralarrayId, 0),
            EntityRef::LiteralArray(LiteralArrayIdx(0)),
        )])
        .into(),
        0,
        3,
        vec![LiteralArray {
            source_offset: Some(0x6000),
            values: vec![LiteralValue::Integer8(11)],
        }],
    );
    let lifted_a = lift_lossless(&base_a, &LiftOptions::default()).unwrap();

    let mut wrong_ver = base_a.clone();
    wrong_ver.version = Version::new(12, 0, 2, 0);
    assert!(matches!(
        rewrite_lossless(&lifted_a, &wrong_ver, LowerOptions::default()),
        Err(LowerError::IncompatibleBaseFile { .. })
    ));

    let mut wrong_strings = base_a.clone();
    wrong_strings
        .strings
        .get_or_intern("unexpected_extra_string");
    assert!(matches!(
        rewrite_lossless(&lifted_a, &wrong_strings, LowerOptions::default()),
        Err(LowerError::IncompatibleBaseFile { .. })
    ));

    let mut wrong_lits = base_a.clone();
    wrong_lits.literal_arrays[0].values = vec![LiteralValue::Integer(11)];
    assert!(matches!(
        rewrite_lossless_owned(&lifted_a, wrong_lits, LowerOptions::default()),
        Err(LowerError::IncompatibleBaseFile { .. })
    ));

    let mut truncated_classes = lifted_a.clone();
    truncated_classes.module.classes.clear();
    assert!(matches!(
        rewrite_lossless(&truncated_classes, &base_a, LowerOptions::default()),
        Err(LowerError::IncompatibleBaseFile { .. })
    ));

    // 2. Post-transform template invalidation: changing `AllocArray`'s `ConstId` in IR
    //    invalidates its occurrence template (`[Integer8(11)]`) and materializes canonical
    //    `[Integer(999)]` cleanly!
    let mut mutated_const = lifted_a;
    let c999 = mutated_const.module.consts.intern(Const::Int32(999));
    let new_arr = mutated_const.module.consts.push_array(vec![c999]);
    for inst in &mut mutated_const.module.insts {
        if let Op::AllocArray { shape: Some(cid) } = &mut inst.op {
            *cid = new_arr;
        }
    }
    let inv_lowered = lower_lossless(
        &mutated_const,
        Version::new(12, 0, 6, 0),
        LowerOptions::default(),
    )
    .unwrap();
    assert_eq!(inv_lowered.literal_arrays.len(), 1);
    assert_eq!(
        inv_lowered.literal_arrays[0].values,
        vec![LiteralValue::Integer(999)]
    );

    // 3. `M4` & `N20`: `parallel: false` vs `parallel: true` across 40 methods (>= 32 threshold)
    //    produces bit-exact `Module` AND bit-exact `lower_lossless` `.abc` bytes in BOTH
    //    dynamic (`12.0.6.0`) and static (`0.1.0.7`) dialects!
    let mut db = Builder::new();
    db.set_api(12, "");
    let d_cls = db.add_global_class();
    let d_proto = db.create_proto(Type::Tagged, &[]);
    let placeholder = EntityId(0);
    let erek_abc::isa::EncodedCode {
        code: d_insns,
        inst_offsets: d_offs,
    } = erek_abc::isa::encode(&[
        Bytecode::Createarraywithbuffer(Imm(0), placeholder),
        Bytecode::Return,
    ])
    .unwrap();
    for i in 0..40 {
        let la = db.add_literal_array(&format!("dyn_la_{i}"));
        db.literal_array_add_integer(la, i as u32);
        let m = db.class_add_method(
            d_cls,
            &format!("dyn_m_{i:02}"),
            d_proto,
            AccessFlags::PUBLIC | AccessFlags::STATIC,
            &d_insns,
            0,
            0,
        );
        db.relocate_code_id(
            m,
            d_offs[0],
            0,
            erek_abc::builder::CodeEntity::LiteralArray(la),
        )
        .unwrap();
    }
    let mut dyn_many = decode(&db.finalize().unwrap()).unwrap();
    // Inject `Integer8` wire tags on even slots so lossless fidelity is non-trivially exercised.
    for (i, la) in dyn_many.literal_arrays.iter_mut().enumerate() {
        if i.is_multiple_of(2) {
            la.values = vec![LiteralValue::Integer8(i as u8)];
        }
    }

    let seq_opts = LiftOptions {
        retain_tail_capacity: false,
        parallel: false,
        ..LiftOptions::default()
    };
    let par_opts = LiftOptions {
        retain_tail_capacity: false,
        parallel: true,
        ..LiftOptions::default()
    };
    let dyn_plain = lift_file_with_options(&dyn_many, &par_opts).unwrap();
    let dyn_seq = lift_lossless(&dyn_many, &seq_opts).unwrap();
    let dyn_par = lift_lossless(&dyn_many, &par_opts).unwrap();
    assert_eq!(modules_structurally_eq(&dyn_plain, &dyn_par.module), Ok(()));
    assert_eq!(
        modules_structurally_eq(&dyn_seq.module, &dyn_par.module),
        Ok(())
    );
    let dyn_seq_bytes =
        encode(&lower_lossless(&dyn_seq, dyn_many.version, LowerOptions::default()).unwrap())
            .unwrap();
    let dyn_par_bytes =
        encode(&lower_lossless(&dyn_par, dyn_many.version, LowerOptions::default()).unwrap())
            .unwrap();
    assert_eq!(
        dyn_seq_bytes, dyn_par_bytes,
        "dynamic sequential vs parallel lift_lossless -> lower_lossless must be bit-exact"
    );

    let mut sb = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let s_glob = sb.add_class("Lcom/example/ETSGLOBAL;", AccessFlags::PUBLIC);
    let s_arr = sb.add_region_only_external_class("[I");
    let s_proto = sb.add_proto(StaticType::Reference(s_arr), &[]);
    for i in 0..40 {
        let la = sb.add_typed_literal_array(StaticTypedArray::I32(vec![i, i + 1]));
        let m = sb.add_method(
            s_glob,
            &format!("st_m_{i:02}"),
            s_proto,
            AccessFlags::PUBLIC | AccessFlags::STATIC,
        );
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
    let st_many = decode(&sb.finalize().unwrap()).unwrap();
    let st_seq = lift_lossless(&st_many, &seq_opts).unwrap();
    let st_par = lift_lossless(&st_many, &par_opts).unwrap();
    assert_eq!(
        modules_structurally_eq(&st_seq.module, &st_par.module),
        Ok(())
    );
    let st_seq_bytes =
        encode(&lower_lossless(&st_seq, st_many.version, LowerOptions::default()).unwrap())
            .unwrap();
    let st_par_bytes =
        encode(&lower_lossless(&st_par, st_many.version, LowerOptions::default()).unwrap())
            .unwrap();
    assert_eq!(
        st_seq_bytes, st_par_bytes,
        "static sequential vs parallel lift_lossless -> lower_lossless must be bit-exact"
    );

    // 4. `256 KiB`-stack regression over a `2_048`-level nested literal-array chain +
    //    `512`-level nested `AnnotationValue::Annotation` chain (zero recursion!).
    let handle = std::thread::Builder::new()
        .name("lossless-256k-dag".to_string())
        .stack_size(256 * 1024)
        .spawn(|| {
            const DEPTH: usize = 2_048;
            let mut lits = Vec::with_capacity(DEPTH);
            // Leaf at `DEPTH - 1`, chain `0 -> 1 -> ... -> DEPTH - 1` alternating
            // `LiteralArray` and `LiteralBufferIndex`.
            for i in 0..DEPTH {
                let val = if i + 1 < DEPTH {
                    if i.is_multiple_of(2) {
                        LiteralValue::LiteralArray(LiteralArrayIdx((i + 1) as u32))
                    } else {
                        LiteralValue::LiteralBufferIndex(LiteralArrayIdx((i + 1) as u32))
                    }
                } else {
                    LiteralValue::Integer8(77)
                };
                lits.push(LiteralArray {
                    source_offset: Some(0x8000 + i as u32),
                    values: vec![val],
                });
            }

            let mut strings = StringPool::new();
            let ann_sid = strings.get_or_intern("LDeepAnn;");
            let elem_sid = strings.get_or_intern("child");
            let mut deep_file = build_single_method_dynamic_file(
                Version::new(12, 0, 6, 0),
                strings,
                vec![
                    Bytecode::Createarraywithbuffer(Imm(0), EntityId(0)),
                    Bytecode::Return,
                ],
                HashMap::from([(
                    (EntityKind::LiteralarrayId, 0),
                    EntityRef::LiteralArray(LiteralArrayIdx(0)),
                )])
                .into(),
                0,
                3,
                lits,
            );
            deep_file.classes.insert(
                ann_sid,
                Class {
                    descriptor: ann_sid,
                    name: ann_sid,
                    access_flags: AccessFlags::PUBLIC | AccessFlags::ANNOTATION,
                    source_lang: FileSourceLang::ArkTs,
                    source_file: None,
                    is_external: false,
                    super_class: None,
                    interfaces: Vec::new(),
                    methods: Vec::new(),
                    fields: Vec::new(),
                    annotations: Annotations::default(),
                },
            );
            let mut cur_ann = FileAnnotation {
                class_descriptor: ann_sid,
                elements: vec![AnnotationElem {
                    name: elem_sid,
                    value: AnnotationValue::I64(i64::MIN),
                }],
            };
            for _ in 0..512 {
                cur_ann = FileAnnotation {
                    class_descriptor: ann_sid,
                    elements: vec![AnnotationElem {
                        name: elem_sid,
                        value: AnnotationValue::Annotation(Box::new(cur_ann)),
                    }],
                };
            }
            let g_sid = deep_file.strings.get("L_GLOBAL;").unwrap();
            deep_file
                .classes
                .get_mut(&g_sid)
                .unwrap()
                .annotations
                .runtime
                .push(cur_ann);

            let plain = lift_file(&deep_file).expect("256k lift_file");
            let lifted =
                lift_lossless(&deep_file, &LiftOptions::default()).expect("256k lift_lossless");
            assert_eq!(modules_structurally_eq(&plain, &lifted.module), Ok(()));

            let lowered = lower_lossless(&lifted, deep_file.version, LowerOptions::default())
                .expect("256k lower_lossless");
            assert_eq!(lowered.literal_arrays.len(), DEPTH);
            let rewritten = rewrite_lossless_owned(&lifted, deep_file, LowerOptions::default())
                .expect("256k rewrite_lossless_owned");
            assert_eq!(rewritten.literal_arrays.len(), DEPTH);
            drop(plain);
            drop(lifted);
            drop(lowered);
            drop(rewritten);
        })
        .expect("spawn 256 KiB thread");
    handle
        .join()
        .expect("256 KiB thread must not overflow stack");
}

/// Exercises the remaining 3 `LitOpKind` variants (`AllocObject`, `DefineClass`,
/// and `DefineSendableClass`) plus diamond literal-array DAG reuse across both
/// `LiteralArray` and `LiteralBufferIndex` incoming edges.
#[test]
fn alloc_object_define_class_define_sendable_class_and_diamond_dag_roundtrip() {
    let mut strings = StringPool::new();
    let g_sid = strings.get_or_intern("L_GLOBAL;");
    let main_sid = strings.get_or_intern("func_main_0");
    let ctor_a_sid = strings.get_or_intern("CtorA");
    let ctor_b_sid = strings.get_or_intern("SendableCtorB");
    let k_prop = strings.get_or_intern("prop");
    let m_helper_name = strings.get_or_intern("m");

    let mk_fn = |name, kind| Method {
        name,
        offset: 0,
        access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
        function_kind: kind,
        source_lang: FileSourceLang::EcmaScript,
        is_external: false,
        return_type: Some(Type::Tagged),
        arg_types: vec![Type::Tagged; 3],
        body: Some(MethodBody {
            num_vregs: 0,
            num_args: 3,
            code: MethodCode::Decoded(vec![Bytecode::Lda(Reg(2)), Bytecode::Return]),
            entities: MethodEntities::new(),
            try_blocks: Vec::new(),
            ic_size: Some(0),
        }),
        annotations: Annotations::default(),
        param_annotations: ParamAnnotations::default(),
        debug: None,
    };

    let literal_arrays = vec![
        // 0: `AllocObject` buffer (`{ prop: 7 }` with `Integer8(7)` wire tag)
        LiteralArray {
            source_offset: Some(0x9000),
            values: vec![LiteralValue::String(k_prop), LiteralValue::Integer8(7)],
        },
        // 1: `DefineClass` buffer (`[String("m"), Method(1), MethodAffiliate(0), Integer(0)]` with `Integer8(0)` wire tag)
        LiteralArray {
            source_offset: Some(0x9100),
            values: vec![
                LiteralValue::String(m_helper_name),
                LiteralValue::Method(MethodIdx(1)),
                LiteralValue::MethodAffiliate(0),
                LiteralValue::Integer8(0),
            ],
        },
        // 2: `DefineSendableClass` buffer (distinct wire `BuiltinTypeIndex(0)` trailing count/tag)
        LiteralArray {
            source_offset: Some(0x9200),
            values: vec![
                LiteralValue::String(m_helper_name),
                LiteralValue::Method(MethodIdx(2)),
                LiteralValue::MethodAffiliate(0),
                LiteralValue::BuiltinTypeIndex(0),
            ],
        },
        // 3: Shared diamond leaf `[Integer8(55)]`
        LiteralArray {
            source_offset: Some(0x9300),
            values: vec![LiteralValue::Integer8(55)],
        },
        // 4: Diamond root referencing leaf 3 via BOTH `LiteralArray(3)` and `LiteralBufferIndex(3)`
        LiteralArray {
            source_offset: Some(0x9400),
            values: vec![
                LiteralValue::LiteralArray(LiteralArrayIdx(3)),
                LiteralValue::LiteralBufferIndex(LiteralArrayIdx(3)),
            ],
        },
    ];

    let main_method = Method {
        name: main_sid,
        offset: 0,
        access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
        function_kind: FileFunctionKind::Function,
        source_lang: FileSourceLang::EcmaScript,
        is_external: false,
        return_type: Some(Type::Tagged),
        arg_types: vec![Type::Tagged; 3],
        body: Some(MethodBody {
            num_vregs: 3,
            num_args: 3,
            code: MethodCode::Decoded(vec![
                Bytecode::Createobjectwithbuffer(Imm(0), EntityId(0)),
                Bytecode::Sta(Reg(0)),
                Bytecode::Ldnull,
                Bytecode::Sta(Reg(1)),
                Bytecode::Defineclasswithbuffer(Imm(1), EntityId(1), EntityId(2), Imm(0), Reg(1)),
                Bytecode::Sta(Reg(2)),
                Bytecode::CallruntimeDefinesendableclass(
                    Imm(2),
                    EntityId(3),
                    EntityId(4),
                    Imm(0),
                    Reg(1),
                ),
                Bytecode::Createarraywithbuffer(Imm(3), EntityId(5)),
                Bytecode::Return,
            ]),
            entities: HashMap::from([
                (
                    (EntityKind::LiteralarrayId, 0),
                    EntityRef::LiteralArray(LiteralArrayIdx(0)),
                ),
                ((EntityKind::MethodId, 1), EntityRef::Method(MethodIdx(1))),
                (
                    (EntityKind::LiteralarrayId, 2),
                    EntityRef::LiteralArray(LiteralArrayIdx(1)),
                ),
                ((EntityKind::MethodId, 3), EntityRef::Method(MethodIdx(2))),
                (
                    (EntityKind::LiteralarrayId, 4),
                    EntityRef::LiteralArray(LiteralArrayIdx(2)),
                ),
                (
                    (EntityKind::LiteralarrayId, 5),
                    EntityRef::LiteralArray(LiteralArrayIdx(4)),
                ),
            ])
            .into(),
            try_blocks: Vec::new(),
            ic_size: Some(4),
        }),
        annotations: Annotations::default(),
        param_annotations: ParamAnnotations::default(),
        debug: None,
    };

    let cls = Class {
        descriptor: g_sid,
        name: g_sid,
        access_flags: AccessFlags::PUBLIC,
        source_lang: FileSourceLang::EcmaScript,
        source_file: None,
        is_external: false,
        super_class: None,
        interfaces: Vec::new(),
        methods: vec![
            main_method,
            mk_fn(ctor_a_sid, FileFunctionKind::Function),
            mk_fn(ctor_b_sid, FileFunctionKind::SendableFunction),
        ],
        fields: Vec::new(),
        annotations: Annotations::default(),
    };

    let base_file = File {
        version: Version::new(12, 0, 6, 0),
        checksum: 0,
        size: 0,
        file_type: FileType::Dynamic,
        strings,
        classes: BTreeMap::from([(g_sid, cls)]),
        literal_arrays,
        literal_array_header_offsets: Vec::new(),
    };

    let lifted = lift_lossless(&base_file, &LiftOptions::default()).expect("lift_lossless");
    assert!(verify_module(&lifted.module).is_ok());

    for out_file in [
        lower_lossless(&lifted, base_file.version, LowerOptions::default())
            .expect("lower_lossless"),
        rewrite_lossless(&lifted, &base_file, LowerOptions::default()).expect("rewrite_lossless"),
    ] {
        let decoded = decode(&encode(&out_file).expect("encode")).expect("decode");
        assert!(
            decoded.literal_arrays.iter().any(|la| matches!(
                la.values.as_slice(),
                [LiteralValue::String(_), LiteralValue::Integer8(7)]
            )),
            "AllocObject Integer8(7) preserved"
        );
        assert!(
            decoded.literal_arrays.iter().any(|la| matches!(
                la.values.as_slice(),
                [
                    LiteralValue::String(_),
                    LiteralValue::Method(_),
                    LiteralValue::MethodAffiliate(0),
                    LiteralValue::Integer8(0)
                ]
            )),
            "DefineClass Integer8(0) preserved"
        );
        assert!(
            decoded.literal_arrays.iter().any(|la| matches!(
                la.values.as_slice(),
                [
                    LiteralValue::String(_),
                    LiteralValue::Method(_),
                    LiteralValue::MethodAffiliate(0),
                    LiteralValue::BuiltinTypeIndex(0)
                ]
            )),
            "DefineSendableClass BuiltinTypeIndex(0) preserved"
        );
        assert!(
            decoded.literal_arrays.iter().any(|la| matches!(
                la.values.as_slice(),
                [
                    LiteralValue::LiteralArray(a),
                    LiteralValue::LiteralBufferIndex(b)
                ] if a == b
                    && decoded.literal_arrays[a.index()].values
                        == vec![LiteralValue::Integer8(55)]
            )),
            "diamond DAG LiteralArray + LiteralBufferIndex sharing leaf [Integer8(55)] preserved"
        );
    }
}

/// Clearing `func_data.annotations` on a dynamic method with explicit
/// `callType = 0b1001` (`FrameAbi`) re-synthesizes `L_ESCallTypeAnnotation;`
/// across `rewrite_lossless`, `lower_lossless`, `rewrite_file`, and `lower_module`.
#[test]
fn call_type_annotation_resynthesized_after_clearing_method_annotations() {
    let mut strings = StringPool::new();
    let g_sid = strings.get_or_intern("L_GLOBAL;");
    let ct_ann_sid = strings.get_or_intern("L_ESCallTypeAnnotation;");
    let ct_elem_sid = strings.get_or_intern("callType");
    let user_ann_sid = strings.get_or_intern("LUserTag;");
    let user_elem_sid = strings.get_or_intern("tag");
    let fn_sid = strings.get_or_intern("fastThisFn");

    let mk_ann_cls = |sid| Class {
        descriptor: sid,
        name: sid,
        access_flags: AccessFlags::PUBLIC | AccessFlags::ANNOTATION,
        source_lang: FileSourceLang::EcmaScript,
        source_file: None,
        is_external: true,
        super_class: None,
        interfaces: Vec::new(),
        methods: Vec::new(),
        fields: Vec::new(),
        annotations: Annotations::default(),
    };

    let method = Method {
        name: fn_sid,
        offset: 0,
        access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
        function_kind: FileFunctionKind::Function,
        source_lang: FileSourceLang::EcmaScript,
        is_external: false,
        return_type: Some(Type::Tagged),
        arg_types: vec![Type::Tagged; 2],
        body: Some(MethodBody {
            num_vregs: 0,
            num_args: 2,
            code: MethodCode::Decoded(vec![Bytecode::Ldthis, Bytecode::Return]),
            entities: MethodEntities::default(),
            try_blocks: Vec::new(),
            ic_size: Some(0),
        }),
        annotations: Annotations {
            compile_time: vec![
                FileAnnotation {
                    class_descriptor: ct_ann_sid,
                    elements: vec![AnnotationElem {
                        name: ct_elem_sid,
                        value: AnnotationValue::U32(0b1001),
                    }],
                },
                FileAnnotation {
                    class_descriptor: user_ann_sid,
                    elements: vec![AnnotationElem {
                        name: user_elem_sid,
                        value: AnnotationValue::U32(123),
                    }],
                },
            ],
            runtime: Vec::new(),
            compile_time_type: Vec::new(),
            runtime_type: Vec::new(),
        },
        param_annotations: ParamAnnotations::default(),
        debug: None,
    };

    let g_cls = Class {
        descriptor: g_sid,
        name: g_sid,
        access_flags: AccessFlags::PUBLIC,
        source_lang: FileSourceLang::EcmaScript,
        source_file: None,
        is_external: false,
        super_class: None,
        interfaces: Vec::new(),
        methods: vec![method],
        fields: Vec::new(),
        annotations: Annotations::default(),
    };

    let base_file = File {
        version: Version::new(12, 0, 6, 0),
        checksum: 0,
        size: 0,
        file_type: FileType::Dynamic,
        strings,
        classes: BTreeMap::from([
            (ct_ann_sid, mk_ann_cls(ct_ann_sid)),
            (user_ann_sid, mk_ann_cls(user_ann_sid)),
            (g_sid, g_cls),
        ]),
        literal_arrays: Vec::new(),
        literal_array_header_offsets: Vec::new(),
    };

    let expected_abi = FrameAbi::from_call_type_bits(0b1001);
    let mut lifted = lift_lossless(&base_file, &LiftOptions::default()).expect("lift_lossless");
    assert_eq!(lifted.module.functions[0].frame_abi, expected_abi);
    lifted.module.functions[0].annotations.clear();

    let mut canon = lift_file(&base_file).expect("lift_file");
    assert_eq!(canon.functions[0].frame_abi, expected_abi);
    canon.functions[0].annotations.clear();

    for (label, out_file) in [
        (
            "rewrite_lossless",
            rewrite_lossless(&lifted, &base_file, LowerOptions::default())
                .expect("rewrite_lossless"),
        ),
        (
            "lower_lossless",
            lower_lossless(&lifted, base_file.version, LowerOptions::default())
                .expect("lower_lossless"),
        ),
        (
            "rewrite_file",
            rewrite_file(&canon, &base_file, LowerOptions::default()).expect("rewrite_file"),
        ),
        (
            "lower_module",
            lower_module(&canon, base_file.version).expect("lower_module"),
        ),
    ] {
        let decoded = decode(&encode(&out_file).expect("encode")).expect("decode");
        let relifted = lift_file(&decoded).expect("relift");
        assert_eq!(
            relifted.functions[0].frame_abi, expected_abi,
            "{label} must preserve explicit callType = 0b1001 FrameAbi after annotations.clear()"
        );
        let has_user_tag = relifted.functions[0].annotations.iter().any(|ann| {
            relifted
                .class(ann.class)
                .and_then(|c| relifted.sym.as_str(c.descriptor))
                == Some("LUserTag;")
        });
        assert!(
            !has_user_tag,
            "{label} must clear LUserTag; when func_data.annotations.clear() was called"
        );
    }

    // Sub-case B: Removing ONLY the `"callType"` element while keeping the empty
    // `L_ESCallTypeAnnotation;` shell (and `LUserTag;`) repairs `"callType"` in place
    // across `rewrite_lossless`, `lower_lossless`, `rewrite_file`, and `lower_module`.
    let mut shell_lifted = lift_lossless(&base_file, &LiftOptions::default()).expect("lift");
    shell_lifted.module.functions[0].annotations[0]
        .elements
        .clear();
    let mut shell_canon = lift_file(&base_file).expect("lift_file");
    shell_canon.functions[0].annotations[0].elements.clear();

    for (label, out_file) in [
        (
            "rewrite_lossless(empty shell)",
            rewrite_lossless(&shell_lifted, &base_file, LowerOptions::default())
                .expect("rewrite_lossless empty shell"),
        ),
        (
            "lower_lossless(empty shell)",
            lower_lossless(&shell_lifted, base_file.version, LowerOptions::default())
                .expect("lower_lossless empty shell"),
        ),
        (
            "rewrite_file(empty shell)",
            rewrite_file(&shell_canon, &base_file, LowerOptions::default())
                .expect("rewrite_file empty shell"),
        ),
        (
            "lower_module(empty shell)",
            lower_module(&shell_canon, base_file.version).expect("lower_module empty shell"),
        ),
    ] {
        let decoded = decode(&encode(&out_file).expect("encode")).expect("decode");
        let relifted = lift_file(&decoded).expect("relift");
        assert_eq!(
            relifted.functions[0].frame_abi, expected_abi,
            "{label} must repair empty L_ESCallTypeAnnotation; shell so FrameAbi retains 0b1001"
        );
        let ct_ann_count = decoded.classes[&decoded.strings.get("L_GLOBAL;").unwrap()].methods[0]
            .annotations
            .compile_time
            .iter()
            .filter(|a| {
                decoded.strings.as_str(a.class_descriptor) == Some("L_ESCallTypeAnnotation;")
            })
            .count();
        assert_eq!(
            ct_ann_count, 1,
            "{label} must repair existing L_ESCallTypeAnnotation; shell in place without duplicating"
        );
    }

    // Sub-case C: Replacing `"callType"` with a non-numeric `AnnValue` OR mutating
    // `func_data.frame_abi` while leaving `func_data.annotations` stale repairs `"callType"`.
    let mut non_num_lifted = lift_lossless(&base_file, &LiftOptions::default()).expect("lift");
    let bogus_sym = non_num_lifted.module.sym.intern("not_a_number");
    let bogus_cid = non_num_lifted
        .module
        .consts
        .intern(Const::String(bogus_sym));
    non_num_lifted.module.functions[0].annotations[0].elements[0].1 = AnnValue::Const(bogus_cid);

    let updated_abi = FrameAbi::from_call_type_bits(0b0001);
    let mut abi_edited_lifted = lift_lossless(&base_file, &LiftOptions::default()).expect("lift");
    abi_edited_lifted.module.functions[0].frame_abi = updated_abi;
    let mut abi_edited_canon = lift_file(&base_file).expect("lift_file");
    abi_edited_canon.functions[0].frame_abi = updated_abi;

    for (label, out_file, want_abi) in [
        (
            "rewrite_lossless(non-numeric callType)",
            rewrite_lossless(&non_num_lifted, &base_file, LowerOptions::default()).unwrap(),
            expected_abi,
        ),
        (
            "lower_lossless(non-numeric callType)",
            lower_lossless(&non_num_lifted, base_file.version, LowerOptions::default()).unwrap(),
            expected_abi,
        ),
        (
            "rewrite_lossless(frame_abi edit)",
            rewrite_lossless(&abi_edited_lifted, &base_file, LowerOptions::default()).unwrap(),
            updated_abi,
        ),
        (
            "lower_lossless(frame_abi edit)",
            lower_lossless(
                &abi_edited_lifted,
                base_file.version,
                LowerOptions::default(),
            )
            .unwrap(),
            updated_abi,
        ),
        (
            "rewrite_file(frame_abi edit)",
            rewrite_file(&abi_edited_canon, &base_file, LowerOptions::default()).unwrap(),
            updated_abi,
        ),
        (
            "lower_module(frame_abi edit)",
            lower_module(&abi_edited_canon, base_file.version).unwrap(),
            updated_abi,
        ),
    ] {
        let decoded = decode(&encode(&out_file).expect("encode")).expect("decode");
        let relifted = lift_file(&decoded).expect("relift");
        assert_eq!(
            relifted.functions[0].frame_abi, want_abi,
            "{label} must repair callType to match func_data.frame_abi"
        );
    }

    // Sub-case D (`v3` Blocker 1): Untouched `runtime` `L_ESCallTypeAnnotation;` (`callType = 9`,
    // `FrameAbi` `0b1001`) plus a newly appended IR `L_ESCallTypeAnnotation;` (`callType = 1`,
    // emitted into `compile_time` ahead of `runtime`!). Both `lower_lossless` and
    // `rewrite_lossless` must validate against the FINAL emitted `method.annotations` and repair
    // the effective first `callType` so re-lifting yields `FrameAbi` `0b1001`.
    let mut rt_base_file = base_file.clone();
    {
        let rt_m = &mut rt_base_file.classes.get_mut(&g_sid).unwrap().methods[0];
        let orig_ct = rt_m.annotations.compile_time.remove(0);
        rt_m.annotations.runtime.push(orig_ct);
    }
    let mut rt_lifted = lift_lossless(&rt_base_file, &LiftOptions::default()).expect("lift rt");
    assert_eq!(rt_lifted.module.functions[0].frame_abi, expected_abi);
    let ct_ann_cid = rt_lifted.module.functions[0].annotations[0].class;
    let ct_elem_sym = rt_lifted.module.sym.intern("callType");
    let c1 = rt_lifted.module.consts.intern(Const::Int32(1));
    rt_lifted.module.functions[0]
        .annotations
        .push(IrAnnotation {
            class: ct_ann_cid,
            elements: vec![(ct_elem_sym, AnnValue::Const(c1))],
        });

    for (label, out_file) in [
        (
            "lower_lossless(runtime callType=9 + appended callType=1)",
            lower_lossless(&rt_lifted, rt_base_file.version, LowerOptions::default())
                .expect("lower_lossless"),
        ),
        (
            "rewrite_lossless(runtime callType=9 + appended callType=1)",
            rewrite_lossless(&rt_lifted, &rt_base_file, LowerOptions::default())
                .expect("rewrite_lossless"),
        ),
    ] {
        let relifted_mem = lift_file(&out_file).expect("relift in-memory");
        assert_eq!(
            relifted_mem.functions[0].frame_abi, expected_abi,
            "{label} in-memory File effective first callType must match 0b1001"
        );
        let decoded = decode(&encode(&out_file).expect("encode")).expect("decode");
        let relifted_wire = lift_file(&decoded).expect("relift wire");
        assert_eq!(
            relifted_wire.functions[0].frame_abi, expected_abi,
            "{label} wire-decoded File effective first callType must match 0b1001"
        );
    }
}

/// `AbcBaseFingerprint` hashes full method prototypes (including `Type::Reference(sid)`),
/// field initializers, annotations, and static export/visibility lists, rejecting
/// already-interned metadata edits and `func_data.class_id` relocation with
/// `LowerError::IncompatibleBaseFile`.
#[test]
fn base_fingerprint_rejects_static_prototype_and_metadata_mutations_with_existing_types() {
    let mut sb = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let cls_a = sb.add_class("Lcom/example/A;", AccessFlags::PUBLIC);
    let cls_b = sb.add_class("Lcom/example/B;", AccessFlags::PUBLIC);
    let _f_a = sb.add_field(
        cls_a,
        "COUNT",
        StaticType::I32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::I32(10)),
    );
    let proto = sb.add_proto(
        StaticType::Reference(cls_a),
        &[StaticType::Reference(cls_b)],
    );
    let m_fn = sb.add_method(
        cls_a,
        "pick",
        proto,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    sb.method_set_body(m_fn, 0, 1, &[S::EtsLdnullvalue, S::ReturnObj])
        .unwrap();
    let mut base_file = decode(&sb.finalize().unwrap()).unwrap();
    let sid_a = base_file.strings.get("Lcom/example/A;").unwrap();
    let sid_b = base_file.strings.get("Lcom/example/B;").unwrap();
    base_file.set_static_exported_classes(Some(vec![sid_a]));

    let lifted = lift_lossless(&base_file, &LiftOptions::default()).expect("lift_lossless");

    // 1. Mutating `return_type` from `Reference(A)` to already-interned `Reference(B)`:
    let mut bad_proto = base_file.clone();
    bad_proto.classes.get_mut(&sid_a).unwrap().methods[0].return_type =
        Some(Type::Reference(sid_b));
    assert!(
        matches!(
            rewrite_lossless(&lifted, &bad_proto, LowerOptions::default()),
            Err(LowerError::IncompatibleBaseFile { .. })
        ),
        "changing static method return_type using already-interned types must be rejected"
    );

    // 2. Mutating `arg_types[0]` from `Reference(B)` to already-interned `Reference(A)`:
    let mut bad_arg = base_file.clone();
    bad_arg.classes.get_mut(&sid_a).unwrap().methods[0].arg_types[0] = Type::Reference(sid_a);
    assert!(
        matches!(
            rewrite_lossless(&lifted, &bad_arg, LowerOptions::default()),
            Err(LowerError::IncompatibleBaseFile { .. })
        ),
        "changing static method arg_types using already-interned types must be rejected"
    );

    // 3. Mutating `static_exported_classes` from `[A]` to already-interned `[B]`:
    let mut bad_export = base_file.clone();
    bad_export.set_static_exported_classes(Some(vec![sid_b]));
    assert!(
        matches!(
            rewrite_lossless(&lifted, &bad_export, LowerOptions::default()),
            Err(LowerError::IncompatibleBaseFile { .. })
        ),
        "changing static_exported_classes using already-interned StringId must be rejected"
    );

    // 4. Mutating field `initial_value`:
    let mut bad_field = base_file.clone();
    bad_field.classes.get_mut(&sid_a).unwrap().fields[0].initial_value = Some(FieldValue::I32(11));
    assert!(
        matches!(
            rewrite_lossless(&lifted, &bad_field, LowerOptions::default()),
            Err(LowerError::IncompatibleBaseFile { .. })
        ),
        "changing field initial_value on base_file must be rejected"
    );

    // 5. Mutating `func_data.class_id` away from `mtpl.owner_class`:
    let mut bad_owner = lifted.clone();
    let cid_b = bad_owner
        .module
        .classes
        .iter()
        .enumerate()
        .find_map(|(i, c)| {
            (bad_owner.module.sym.as_str(c.descriptor) == Some("Lcom/example/B;"))
                .then_some(ClassId::new(i as u32))
        })
        .unwrap();
    bad_owner.module.functions[0].class_id = cid_b;
    assert!(
        matches!(
            rewrite_lossless(&bad_owner, &base_file, LowerOptions::default()),
            Err(LowerError::IncompatibleBaseFile { .. })
        ),
        "changing base function owner ClassId must be rejected by rewrite_lossless"
    );
}

/// Replacing `lifted.module.sym` with a fresh `SymbolTable` that reuses numeric
/// `Sym` IDs for different strings invalidates wire string templates (`WireStringArena`)
/// instead of falsely matching `Sym(k) == Sym(k)`.
#[test]
fn replacing_module_symbol_table_invalidates_wire_string_templates() {
    let mut strings = StringPool::new();
    let g_sid = strings.get_or_intern("L_GLOBAL;");
    let fn_sid = strings.get_or_intern("func_main_0");
    let lit_str_sid = strings.get_or_intern("orig_lit_string");
    let bc_str_sid = strings.get_or_intern("orig_bc_string");
    let f_name_sid = strings.get_or_intern("STR_FIELD");
    let f_val_sid = strings.get_or_intern("orig_field_string");

    let lit = LiteralArray {
        source_offset: Some(0x5200),
        values: vec![
            LiteralValue::String(lit_str_sid),
            LiteralValue::Integer8(12),
        ],
    };

    let method = Method {
        name: fn_sid,
        offset: 0,
        access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
        function_kind: FileFunctionKind::Function,
        source_lang: FileSourceLang::EcmaScript,
        is_external: false,
        return_type: Some(Type::Tagged),
        arg_types: vec![Type::Tagged; 3],
        body: Some(MethodBody {
            num_vregs: 1,
            num_args: 3,
            code: MethodCode::Decoded(vec![
                Bytecode::LdaStr(EntityId(0)),
                Bytecode::Sta(Reg(0)),
                Bytecode::Createarraywithbuffer(Imm(0), EntityId(0)),
                Bytecode::Return,
            ]),
            entities: HashMap::from([
                (
                    (EntityKind::StringId, 0),
                    EntityRef::String {
                        id: bc_str_sid,
                        source_offset: Some(0x6600),
                    },
                ),
                (
                    (EntityKind::LiteralarrayId, 0),
                    EntityRef::LiteralArray(LiteralArrayIdx(0)),
                ),
            ])
            .into(),
            try_blocks: Vec::new(),
            ic_size: Some(0),
        }),
        annotations: Annotations::default(),
        param_annotations: ParamAnnotations::default(),
        debug: None,
    };

    let field = Field {
        name: f_name_sid,
        offset: 0,
        field_type: Type::Tagged,
        access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
        is_external: false,
        initial_value: Some(FieldValue::String(f_val_sid)),
        annotations: Annotations::default(),
    };

    let cls = Class {
        descriptor: g_sid,
        name: g_sid,
        access_flags: AccessFlags::PUBLIC,
        source_lang: FileSourceLang::EcmaScript,
        source_file: None,
        is_external: false,
        super_class: None,
        interfaces: Vec::new(),
        methods: vec![method],
        fields: vec![field],
        annotations: Annotations::default(),
    };

    let base_file = File {
        version: Version::new(12, 0, 6, 0),
        checksum: 0,
        size: 0,
        file_type: FileType::Dynamic,
        strings,
        classes: BTreeMap::from([(g_sid, cls)]),
        literal_arrays: vec![lit],
        literal_array_header_offsets: Vec::new(),
    };

    let mut lifted = lift_lossless(&base_file, &LiftOptions::default()).expect("lift_lossless");
    let mut replacement_sym = SymbolTable::new();
    for i in 0..lifted.module.sym.len() {
        let old = lifted
            .module
            .sym
            .as_str(erek_ir::Sym::new(i as u32))
            .unwrap()
            .to_string();
        let mapped = match old.as_str() {
            "L_GLOBAL;" => "LRenamedGlobal;".to_string(),
            "func_main_0" => "renamed_entry".to_string(),
            "orig_lit_string" => "replaced_lit_string".to_string(),
            "orig_bc_string" => "replaced_bc_string".to_string(),
            "STR_FIELD" => "REPLACED_FIELD".to_string(),
            "orig_field_string" => "replaced_field_string".to_string(),
            other => format!("replaced_{other}"),
        };
        let new_id = replacement_sym.intern(&mapped);
        assert_eq!(new_id.index(), i, "reused exact numeric Sym({i})");
    }
    lifted.module.sym = replacement_sym;

    for (label, out_file) in [
        (
            "lower_lossless",
            lower_lossless(&lifted, base_file.version, LowerOptions::default())
                .expect("lower_lossless"),
        ),
        (
            "rewrite_lossless",
            rewrite_lossless(&lifted, &base_file, LowerOptions::default())
                .expect("rewrite_lossless"),
        ),
    ] {
        let cls_sid = out_file
            .strings
            .get("LRenamedGlobal;")
            .unwrap_or_else(|| panic!("{label}: LRenamedGlobal; missing"));
        assert!(
            out_file
                .strings
                .get("L_GLOBAL;")
                .is_none_or(|old| !out_file.classes.contains_key(&old)),
            "{label}: old L_GLOBAL; class must not remain in out.classes"
        );
        let out_cls = &out_file.classes[&cls_sid];
        assert_eq!(
            out_file.strings.as_str(out_cls.methods[0].name),
            Some("renamed_entry"),
            "{label}: method name must use replaced SymbolTable"
        );
        assert!(
            out_file.literal_arrays.iter().any(|la| matches!(
                la.values.as_slice(),
                [LiteralValue::String(sid), LiteralValue::Integer(12)]
                    if out_file.strings.as_str(*sid) == Some("replaced_lit_string")
            )),
            "{label}: literal array must invalidate wire Integer8/orig_lit_string template and materialize replaced_lit_string: {:?}",
            out_file.literal_arrays
        );
        let str_ent = out_cls.methods[0]
            .body
            .as_ref()
            .unwrap()
            .entities
            .get(&(EntityKind::StringId, 0))
            .unwrap();
        match str_ent {
            EntityRef::String { id, source_offset } => {
                assert_eq!(out_file.strings.as_str(*id), Some("replaced_bc_string"));
                assert_eq!(
                    *source_offset, None,
                    "{label}: replaced Sym must not inherit orig_bc_string source_offset"
                );
            }
            other => panic!("unexpected entity: {other:?}"),
        }
    }
}

/// Static method header & `param_annotations` edits, exported static class renames,
/// and dynamic field `ty` / `modifiers` / `TypeSummaryOffset` initializer edits stay
/// consistent across `rewrite_lossless` and `lower_lossless`.
#[test]
fn lossless_rewrite_and_lower_sync_static_headers_class_renames_and_dynamic_fields() {
    // Part A: Static method header sync + stale `param_annotations` clearing + exported class rename.
    let mut sb = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let exp_cls = sb.add_class("Lcom/example/OrigExported;", AccessFlags::PUBLIC);
    let ann_cls = sb.add_class(
        "Lcom/example/ParamTag;",
        AccessFlags::PUBLIC | AccessFlags::ANNOTATION,
    );
    let _ = ann_cls;
    let p_i32 = sb.add_proto(StaticType::I32, &[StaticType::I32]);
    let m_fn = sb.add_method(
        exp_cls,
        "origCompute",
        p_i32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    sb.method_set_body(m_fn, 0, 1, &[S::Lda(Reg(0)), S::Return])
        .unwrap();
    let mut st_base = decode(&sb.finalize().unwrap()).unwrap();
    let orig_exp_sid = st_base.strings.get("Lcom/example/OrigExported;").unwrap();
    let param_ann_sid = st_base.strings.get("Lcom/example/ParamTag;").unwrap();
    let k_sid = st_base.strings.get_or_intern("slot");
    st_base.classes.get_mut(&orig_exp_sid).unwrap().methods[0].param_annotations =
        ParamAnnotations {
            compile_time: vec![vec![FileAnnotation {
                class_descriptor: param_ann_sid,
                elements: vec![AnnotationElem {
                    name: k_sid,
                    value: AnnotationValue::I8(3),
                }],
            }]],
            runtime: Vec::new(),
        };
    st_base.set_static_exported_classes(Some(vec![orig_exp_sid]));

    let mut st_lifted = lift_lossless(&st_base, &LiftOptions::default()).expect("lift static");
    let exp_cid = st_lifted
        .module
        .classes
        .iter()
        .enumerate()
        .find_map(|(i, c)| {
            (st_lifted.module.sym.as_str(c.descriptor) == Some("Lcom/example/OrigExported;"))
                .then_some(ClassId::new(i as u32))
        })
        .unwrap();
    let renamed_cls_sym = st_lifted.module.sym.intern("Lcom/example/RenamedExported;");
    st_lifted.module.classes[exp_cid.index()].descriptor = renamed_cls_sym;
    st_lifted.module.classes[exp_cid.index()].name = renamed_cls_sym;

    let renamed_fn_sym = st_lifted.module.sym.intern("renamedCompute64");
    let fd = &mut st_lifted.module.functions[0];
    fd.name = renamed_fn_sym;
    fd.modifiers = Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::FINAL;
    fd.sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::I64)),
        param_tys: vec![Ty::Static(StaticTy::I64)],
    });
    let param_vid = fd.params[0];
    st_lifted.module.values[param_vid.index()].ty = Ty::Static(StaticTy::I64);
    let ret_bb = fd.blocks[0];
    let ret_iid = st_lifted.module.blocks[ret_bb.index()].insts[0];
    st_lifted.module.insts[ret_iid.index()].op = Op::Return {
        value: Some(param_vid),
    };
    assert!(verify_module(&st_lifted.module).is_ok());

    let st_rewritten =
        rewrite_lossless(&st_lifted, &st_base, LowerOptions::default()).expect("rewrite static");
    let st_lowered = lower_lossless(&st_lifted, st_base.version, LowerOptions::default())
        .expect("lower_lossless static");

    for (label, out) in [
        ("rewrite_lossless", &st_rewritten),
        ("lower_lossless", &st_lowered),
    ] {
        assert!(
            out.strings
                .get("Lcom/example/OrigExported;")
                .is_none_or(|old| !out.classes.contains_key(&old)),
            "{label}: renamed static class must not leave phantom old class"
        );
        let new_sid = out
            .strings
            .get("Lcom/example/RenamedExported;")
            .expect("new exported class StringId");
        assert_eq!(
            out.static_exported_classes(),
            Some([new_sid].as_slice()),
            "{label}: static_exported_classes must update to renamed class StringId"
        );
        let m = &out.classes[&new_sid].methods[0];
        assert_eq!(out.strings.as_str(m.name), Some("renamedCompute64"));
        assert!(m.access_flags.contains(AccessFlags::FINAL));
        assert_eq!(m.return_type, Some(Type::I64));
        assert_eq!(m.arg_types, vec![Type::I64]);
        assert!(
            m.param_annotations.compile_time.is_empty() && m.param_annotations.runtime.is_empty(),
            "{label}: stale param_annotations must clear when parameter signature changes"
        );
    }
    let m_rw = &st_rewritten.classes[&st_rewritten
        .strings
        .get("Lcom/example/RenamedExported;")
        .unwrap()]
        .methods[0];
    let m_lw = &st_lowered.classes[&st_lowered
        .strings
        .get("Lcom/example/RenamedExported;")
        .unwrap()]
        .methods[0];
    assert_eq!(m_rw.access_flags, m_lw.access_flags);
    assert_eq!(m_rw.function_kind, m_lw.function_kind);
    assert_eq!(m_rw.source_lang, m_lw.source_lang);
    assert_eq!(m_rw.is_external, m_lw.is_external);
    assert_eq!(m_rw.return_type, m_lw.return_type);
    assert_eq!(m_rw.arg_types, m_lw.arg_types);

    // Part B: Dynamic field `ty` + `modifiers` edits and `TypeSummaryOffset` initializer mutation.
    let mut dyn_strings = StringPool::new();
    let g_sid = dyn_strings.get_or_intern("L_GLOBAL;");
    let fn_sid = dyn_strings.get_or_intern("func_main_0");
    let norm_sid = dyn_strings.get_or_intern("COUNT");
    let tso_sid = dyn_strings.get_or_intern(TYPE_SUMMARY_OFFSET_FIELD);

    let mut dyn_file = build_single_method_dynamic_file(
        Version::new(12, 0, 6, 0),
        dyn_strings,
        vec![Bytecode::Ldai(Imm(1)), Bytecode::Return],
        MethodEntities::default(),
        0,
        3,
        vec![LiteralArray {
            source_offset: Some(0x1100),
            values: vec![LiteralValue::Integer8(3)],
        }],
    );
    let _ = fn_sid;
    dyn_file.classes.get_mut(&g_sid).unwrap().fields = vec![
        Field {
            name: norm_sid,
            offset: 0,
            field_type: Type::I32,
            access_flags: AccessFlags::PUBLIC,
            is_external: false,
            initial_value: None,
            annotations: Annotations::default(),
        },
        Field {
            name: tso_sid,
            offset: 0,
            field_type: Type::U32,
            access_flags: AccessFlags::STATIC,
            is_external: false,
            initial_value: Some(FieldValue::literal_array_ref(LiteralArrayIdx(0))),
            annotations: Annotations::default(),
        },
    ];

    let mut dyn_lifted = lift_lossless(&dyn_file, &LiftOptions::default()).expect("lift dynamic");
    let c99 = dyn_lifted.module.consts.intern(Const::Int32(99));
    let new_arr = dyn_lifted
        .module
        .consts
        .intern(Const::ArrayLiteral(vec![c99]));
    let f_norm = &mut dyn_lifted.module.classes[0].fields[0];
    f_norm.ty = Ty::Static(StaticTy::F64);
    f_norm.modifiers = Modifiers::PRIVATE | Modifiers::STATIC | Modifiers::FINAL;
    dyn_lifted.module.classes[0].fields[1].initial_value = Some(new_arr);

    let dyn_rw =
        rewrite_lossless(&dyn_lifted, &dyn_file, LowerOptions::default()).expect("rewrite dyn");
    let dyn_lw = lower_lossless(&dyn_lifted, dyn_file.version, LowerOptions::default())
        .expect("lower_lossless dyn");
    let rw_fields = &dyn_rw.classes[&dyn_rw.strings.get("L_GLOBAL;").unwrap()].fields;
    let lw_fields = &dyn_lw.classes[&dyn_lw.strings.get("L_GLOBAL;").unwrap()].fields;
    assert_eq!(rw_fields[0].field_type, Type::F64);
    assert_eq!(rw_fields[0].field_type, lw_fields[0].field_type);
    assert_eq!(rw_fields[0].access_flags, lw_fields[0].access_flags);
    for (label, out, f_tso) in [
        ("rewrite_lossless", &dyn_rw, &rw_fields[1]),
        ("lower_lossless", &dyn_lw, &lw_fields[1]),
    ] {
        let Some(FieldValue::LiteralArrayRef { index, .. }) = f_tso.initial_value else {
            panic!("{label}: expected LiteralArrayRef on mutated typeSummaryOffset");
        };
        assert_eq!(
            out.literal_arrays[index.index()].values,
            vec![LiteralValue::Integer(99)],
            "{label}: mutated typeSummaryOffset initial_value must materialize new literal array"
        );
    }
}

/// Canonical `file_annotations_match_ir` checks `LiteralArray` elements and `MethodHandle`
/// symbols, `annotations.clear()` clears existing annotations in `rewrite_file`, partial
/// annotation edits in lossless mode preserve untouched `runtime` bucket siblings, and
/// invalid annotation values / dialect mismatches return typed `LowerError`s.
#[test]
fn canonical_and_lossless_annotation_matching_clearing_partial_buckets_and_typed_errors() {
    let mut strings = StringPool::new();
    let g_sid = strings.get_or_intern("L_GLOBAL;");
    let fn_sid = strings.get_or_intern("func_main_0");
    let ann_ct_sid = strings.get_or_intern("LAnnCt;");
    let ann_rt_sid = strings.get_or_intern("LAnnRt;");
    let k_arr_sid = strings.get_or_intern("arr");
    let k_mh_sid = strings.get_or_intern("mh");
    let k_small_sid = strings.get_or_intern("small");
    let mh_ent_sid = strings.get_or_intern("origHandle");
    let f_sid = strings.get_or_intern("F");

    let mk_ann_cls = |sid| Class {
        descriptor: sid,
        name: sid,
        access_flags: AccessFlags::PUBLIC | AccessFlags::ANNOTATION,
        source_lang: FileSourceLang::EcmaScript,
        source_file: None,
        is_external: true,
        super_class: None,
        interfaces: Vec::new(),
        methods: Vec::new(),
        fields: Vec::new(),
        annotations: Annotations::default(),
    };

    let cls_anns = Annotations {
        compile_time: vec![FileAnnotation {
            class_descriptor: ann_ct_sid,
            elements: vec![
                AnnotationElem {
                    name: k_arr_sid,
                    value: AnnotationValue::LiteralArray(vec![LiteralValue::Integer(10)]),
                },
                AnnotationElem {
                    name: k_mh_sid,
                    value: AnnotationValue::MethodHandle(ResolvedMethodHandle {
                        handle_type: MethodHandleType::InvokeStatic,
                        entity_offset: 0,
                        entity: mh_ent_sid,
                        target_method: None,
                        target_field: None,
                    }),
                },
            ],
        }],
        runtime: vec![FileAnnotation {
            class_descriptor: ann_rt_sid,
            elements: vec![AnnotationElem {
                name: k_small_sid,
                value: AnnotationValue::I8(-7),
            }],
        }],
        compile_time_type: Vec::new(),
        runtime_type: Vec::new(),
    };

    let mut base_file = build_single_method_dynamic_file(
        Version::new(12, 0, 6, 0),
        strings,
        vec![Bytecode::Ldai(Imm(0)), Bytecode::Return],
        MethodEntities::default(),
        0,
        3,
        Vec::new(),
    );
    let _ = fn_sid;
    base_file.classes.insert(ann_ct_sid, mk_ann_cls(ann_ct_sid));
    base_file.classes.insert(ann_rt_sid, mk_ann_cls(ann_rt_sid));
    {
        let g = base_file.classes.get_mut(&g_sid).unwrap();
        g.annotations = cls_anns.clone();
        g.fields.push(Field {
            name: f_sid,
            offset: 0,
            field_type: Type::I32,
            access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
            is_external: false,
            initial_value: Some(FieldValue::I32(1)),
            annotations: cls_anns.clone(),
        });
        g.methods[0].annotations = cls_anns;
    }

    // 1. Mutating `[Integer(10)]` -> `[Integer(99)]` (same length!) and `MethodHandle` name
    //    in canonical `rewrite_file` invalidates and rebuilds:
    {
        let mut canon = lift_file(&base_file).expect("lift_file");
        let g_cid = canon
            .classes
            .iter()
            .position(|c| canon.sym.as_str(c.descriptor) == Some("L_GLOBAL;"))
            .unwrap();
        let c99 = canon.consts.intern(Const::Int32(99));
        let arr99 = canon.consts.intern(Const::ArrayLiteral(vec![c99]));
        let new_mh = canon.sym.intern("mutatedHandle");
        canon.classes[g_cid].annotations[0].elements[0].1 = AnnValue::Const(arr99);
        canon.classes[g_cid].annotations[0].elements[1].1 = AnnValue::Name(new_mh);

        let rewritten =
            rewrite_file(&canon, &base_file, LowerOptions::default()).expect("rewrite_file");
        let out_g = &rewritten.classes[&rewritten.strings.get("L_GLOBAL;").unwrap()];
        assert_eq!(
            out_g.annotations.compile_time[0].elements[0].value,
            AnnotationValue::LiteralArray(vec![LiteralValue::Integer(99)]),
            "same-length LiteralArray mutation [10] -> [99] must rebuild in rewrite_file"
        );
        let AnnotationValue::String(mh_out_sid) =
            out_g.annotations.compile_time[0].elements[1].value
        else {
            panic!("expected String for rebuilt MethodHandle AnnValue::Name");
        };
        assert_eq!(rewritten.strings.as_str(mh_out_sid), Some("mutatedHandle"));
    }

    // 2. `annotations.clear()` in canonical `rewrite_file` clears existing class, field, and method annotations:
    {
        let mut canon = lift_file(&base_file).expect("lift_file");
        for cls in &mut canon.classes {
            cls.annotations.clear();
            for f in &mut cls.fields {
                f.annotations.clear();
            }
        }
        for func in &mut canon.functions {
            func.annotations.clear();
        }
        let rewritten =
            rewrite_file(&canon, &base_file, LowerOptions::default()).expect("rewrite_file clear");
        let out_g = &rewritten.classes[&rewritten.strings.get("L_GLOBAL;").unwrap()];
        let anns_empty = |a: &Annotations| {
            a.compile_time.is_empty()
                && a.runtime.is_empty()
                && a.compile_time_type.is_empty()
                && a.runtime_type.is_empty()
        };
        assert!(
            anns_empty(&out_g.annotations),
            "class annotations must clear"
        );
        assert!(
            anns_empty(&out_g.fields[0].annotations),
            "field annotations must clear"
        );
        assert!(
            anns_empty(&out_g.methods[0].annotations),
            "method annotations must clear"
        );
    }

    // 3. Partial annotation edit in `lower_lossless` & `rewrite_lossless` preserves untouched
    //    `runtime` bucket sibling with exact `AnnotationValue::I8(-7)` scalar width:
    {
        let mut lifted = lift_lossless(&base_file, &LiftOptions::default()).expect("lift_lossless");
        let g_cid = lifted
            .module
            .classes
            .iter()
            .position(|c| lifted.module.sym.as_str(c.descriptor) == Some("L_GLOBAL;"))
            .unwrap();
        let c55 = lifted.module.consts.intern(Const::Int32(55));
        let arr55 = lifted.module.consts.intern(Const::ArrayLiteral(vec![c55]));
        // Mutate ONLY `annotations[0]` (`compile_time` `LAnnCt;`), leaving `annotations[1]`
        // (`runtime` `LAnnRt;` with `I8(-7)`) completely untouched!
        lifted.module.classes[g_cid].annotations[0].elements[0].1 = AnnValue::Const(arr55);

        for (label, out_file) in [
            (
                "lower_lossless",
                lower_lossless(&lifted, base_file.version, LowerOptions::default())
                    .expect("lower_lossless partial"),
            ),
            (
                "rewrite_lossless",
                rewrite_lossless(&lifted, &base_file, LowerOptions::default())
                    .expect("rewrite_lossless partial"),
            ),
        ] {
            let out_g = &out_file.classes[&out_file.strings.get("L_GLOBAL;").unwrap()];
            assert_eq!(out_g.annotations.compile_time.len(), 1);
            assert_eq!(
                out_g.annotations.compile_time[0].elements[0].value,
                AnnotationValue::LiteralArray(vec![LiteralValue::Integer(55)]),
                "{label}: mutated compile_time annotation must rebuild"
            );
            assert_eq!(
                out_g.annotations.runtime.len(),
                1,
                "{label}: untouched runtime bucket sibling annotation must stay in runtime bucket"
            );
            assert_eq!(
                out_g.annotations.runtime[0].elements[0].value,
                AnnotationValue::I8(-7),
                "{label}: untouched runtime bucket sibling must keep exact I8(-7) width"
            );
        }
    }

    // 4. Unmaterializable dynamic `AnnValue::Const(ArrayLiteral([Int64(42)]))` returns
    //    `Err(LowerError::InvalidAnnotationValue { .. })`, and dialect mutation returns
    //    `Err(LowerError::IncompatibleLosslessDialect { .. })`:
    {
        let mut lifted = lift_lossless(&base_file, &LiftOptions::default()).expect("lift_lossless");
        let g_cid = lifted
            .module
            .classes
            .iter()
            .position(|c| lifted.module.sym.as_str(c.descriptor) == Some("L_GLOBAL;"))
            .unwrap();
        let bad_i64 = lifted.module.consts.intern(Const::Int64(42));
        let bad_arr = lifted
            .module
            .consts
            .intern(Const::ArrayLiteral(vec![bad_i64]));
        lifted.module.classes[g_cid].annotations[0].elements[0].1 = AnnValue::Const(bad_arr);

        assert!(matches!(
            lower_lossless(&lifted, base_file.version, LowerOptions::default()),
            Err(LowerError::InvalidAnnotationValue { .. })
        ));
        assert!(matches!(
            rewrite_lossless(&lifted, &base_file, LowerOptions::default()),
            Err(LowerError::InvalidAnnotationValue { .. })
        ));
        assert!(matches!(
            lower_module(&lifted.module, base_file.version),
            Err(LowerError::InvalidAnnotationValue { .. })
        ));
        assert!(matches!(
            rewrite_file(&lifted.module, &base_file, LowerOptions::default()),
            Err(LowerError::InvalidAnnotationValue { .. })
        ));

        let mut wrong_dialect =
            lift_lossless(&base_file, &LiftOptions::default()).expect("lift_lossless");
        wrong_dialect.module.dialect = Dialect::StaticArkTS;
        assert!(matches!(
            lower_lossless(&wrong_dialect, base_file.version, LowerOptions::default()),
            Err(LowerError::IncompatibleLosslessDialect {
                expected: Dialect::DynamicEcma,
                actual: Dialect::StaticArkTS,
            })
        ));
    }
}

/// Moving an `InstId` across `FuncId`s invalidates its `(FuncId, InstId)` occurrence
/// lookup, and populating `ClassData::scope_names` reuses an initially uninitialized
/// `Type::U32` `scopeNames` field slot instead of appending a duplicate field.
#[test]
fn cross_function_inst_move_invalidates_occurrence_and_empty_scopenames_slot_reused() {
    let mut strings = StringPool::new();
    let g_sid = strings.get_or_intern("L_GLOBAL;");
    let fn0_sid = strings.get_or_intern("fn_source");
    let fn1_sid = strings.get_or_intern("fn_dest");
    let sn_field_sid = strings.get_or_intern(SCOPE_NAMES_FIELD);

    let lit = LiteralArray {
        source_offset: Some(0x7100),
        values: vec![LiteralValue::Integer8(77)],
    };

    let m0 = Method {
        name: fn0_sid,
        offset: 0,
        access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
        function_kind: FileFunctionKind::Function,
        source_lang: FileSourceLang::EcmaScript,
        is_external: false,
        return_type: Some(Type::Tagged),
        arg_types: vec![Type::Tagged; 3],
        body: Some(MethodBody {
            num_vregs: 0,
            num_args: 3,
            code: MethodCode::Decoded(vec![
                Bytecode::Createarraywithbuffer(Imm(0), EntityId(0)),
                Bytecode::Return,
            ]),
            entities: HashMap::from([(
                (EntityKind::LiteralarrayId, 0),
                EntityRef::LiteralArray(LiteralArrayIdx(0)),
            )])
            .into(),
            try_blocks: Vec::new(),
            ic_size: Some(0),
        }),
        annotations: Annotations::default(),
        param_annotations: ParamAnnotations::default(),
        debug: None,
    };

    let m1 = Method {
        name: fn1_sid,
        offset: 0,
        access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
        function_kind: FileFunctionKind::Function,
        source_lang: FileSourceLang::EcmaScript,
        is_external: false,
        return_type: Some(Type::Tagged),
        arg_types: vec![Type::Tagged; 3],
        body: Some(MethodBody {
            num_vregs: 0,
            num_args: 3,
            code: MethodCode::Decoded(vec![Bytecode::Returnundefined]),
            entities: MethodEntities::default(),
            try_blocks: Vec::new(),
            ic_size: Some(0),
        }),
        annotations: Annotations::default(),
        param_annotations: ParamAnnotations::default(),
        debug: None,
    };

    let reserved_empty_scope_field = Field {
        name: sn_field_sid,
        offset: 0,
        field_type: Type::U32,
        access_flags: AccessFlags::STATIC,
        is_external: false,
        initial_value: None,
        annotations: Annotations::default(),
    };

    let cls = Class {
        descriptor: g_sid,
        name: g_sid,
        access_flags: AccessFlags::PUBLIC,
        source_lang: FileSourceLang::EcmaScript,
        source_file: None,
        is_external: false,
        super_class: None,
        interfaces: Vec::new(),
        methods: vec![m0, m1],
        fields: vec![reserved_empty_scope_field],
        annotations: Annotations::default(),
    };

    let base_file = File {
        version: Version::new(12, 0, 6, 0),
        checksum: 0,
        size: 0,
        file_type: FileType::Dynamic,
        strings,
        classes: BTreeMap::from([(g_sid, cls)]),
        literal_arrays: vec![lit],
        literal_array_header_offsets: Vec::new(),
    };

    let mut lifted = lift_lossless(&base_file, &LiftOptions::default()).expect("lift_lossless");
    assert_eq!(lifted.module.classes[0].scope_names, None);

    // 1. Move `alloc_iid` (`Op::AllocArray`) from `FuncId(0)` into `FuncId(1)`:
    let bb0 = lifted.module.functions[0].blocks[0];
    let bb1 = lifted.module.functions[1].blocks[0];
    let alloc_iid = *lifted.module.blocks[bb0.index()]
        .insts
        .iter()
        .find(|&&iid| matches!(lifted.module.insts[iid.index()].op, Op::AllocArray { .. }))
        .expect("AllocArray inst in fn0");
    let alloc_res = lifted.module.insts[alloc_iid.index()].result.unwrap();

    lifted.module.blocks[bb0.index()]
        .insts
        .retain(|&iid| iid != alloc_iid);
    let ret0_iid = *lifted.module.blocks[bb0.index()].insts.last().unwrap();
    lifted.module.insts[ret0_iid.index()].op = Op::Return { value: None };

    lifted.module.insts[alloc_iid.index()].block = bb1;
    let ret1_iid = *lifted.module.blocks[bb1.index()].insts.last().unwrap();
    lifted.module.blocks[bb1.index()].insts.insert(0, alloc_iid);
    lifted.module.insts[ret1_iid.index()].op = Op::Return {
        value: Some(alloc_res),
    };

    // 2. Populate `ClassData::scope_names` on `L_GLOBAL;` (which already carries an
    //    uninitialized `Type::U32` `scopeNames` field slot):
    let sx = lifted.module.sym.intern("alpha");
    let sy = lifted.module.sym.intern("beta");
    let cx = lifted.module.consts.intern(Const::String(sx));
    let cy = lifted.module.consts.intern(Const::String(sy));
    let sn_arr = lifted
        .module
        .consts
        .intern(Const::ArrayLiteral(vec![cx, cy]));
    lifted.module.classes[0].scope_names = Some(sn_arr);
    assert!(verify_module(&lifted.module).is_ok());

    // In `lower_lossless`, `alloc_iid` moved to `FuncId(1)` must NOT inherit `FuncId(0)`'s
    // `Integer8(77)` wire occurrence (materializes canonical `Integer(77)` instead), and
    // `scopeNames` must reuse the single existing `Type::U32` slot!
    let lowered = lower_lossless(&lifted, base_file.version, LowerOptions::default())
        .expect("lower_lossless");
    assert!(
        !lowered
            .literal_arrays
            .iter()
            .any(|la| la.values == vec![LiteralValue::Integer8(77)]),
        "moved InstId across FuncId must not replay stale Integer8(77) wire occurrence: {:?}",
        lowered.literal_arrays
    );
    assert!(
        lowered
            .literal_arrays
            .iter()
            .any(|la| la.values == vec![LiteralValue::Integer(77)]),
        "moved InstId must materialize canonical Integer(77)"
    );

    let rewritten =
        rewrite_lossless(&lifted, &base_file, LowerOptions::default()).expect("rewrite_lossless");
    for (label, out_file) in [
        ("lower_lossless", &lowered),
        ("rewrite_lossless", &rewritten),
    ] {
        let out_g = &out_file.classes[&out_file.strings.get("L_GLOBAL;").unwrap()];
        let sn_fields: Vec<&Field> = out_g
            .fields
            .iter()
            .filter(|f| out_file.strings.as_str(f.name) == Some(SCOPE_NAMES_FIELD))
            .collect();
        assert_eq!(
            sn_fields.len(),
            1,
            "{label}: must reuse existing empty scopeNames field slot without duplicating"
        );
        let Some(FieldValue::LiteralArrayRef { index, .. }) = sn_fields[0].initial_value else {
            panic!("{label}: reused scopeNames field slot must receive LiteralArrayRef");
        };
        let vals = &out_file.literal_arrays[index.index()].values;
        assert_eq!(vals.len(), 2);
    }
}

/// Positional-first sibling annotation matching preserves retention bucket and wire scalar
/// width when two annotations on the same entity share identical class & element values in IR
/// (`[compile_time U8(7), runtime I8(7)]`) and index 0 is edited to `99`.
#[test]
fn positional_sibling_annotation_matching_preserves_duplicate_runtime_bucket_and_width() {
    let mut strings = StringPool::new();
    let g_sid = strings.get_or_intern("L_GLOBAL;");
    let dup_ann_sid = strings.get_or_intern("LDupTag;");
    let val_sid = strings.get_or_intern("v");

    let mut base_file = build_single_method_dynamic_file(
        Version::new(12, 0, 6, 0),
        strings,
        vec![Bytecode::Returnundefined],
        MethodEntities::default(),
        0,
        3,
        Vec::new(),
    );
    base_file.classes.insert(
        dup_ann_sid,
        Class {
            descriptor: dup_ann_sid,
            name: dup_ann_sid,
            access_flags: AccessFlags::PUBLIC | AccessFlags::ANNOTATION,
            source_lang: FileSourceLang::EcmaScript,
            source_file: None,
            is_external: true,
            super_class: None,
            interfaces: Vec::new(),
            methods: Vec::new(),
            fields: Vec::new(),
            annotations: Annotations::default(),
        },
    );
    base_file.classes.get_mut(&g_sid).unwrap().annotations = Annotations {
        compile_time: vec![FileAnnotation {
            class_descriptor: dup_ann_sid,
            elements: vec![AnnotationElem {
                name: val_sid,
                value: AnnotationValue::U8(7),
            }],
        }],
        runtime: vec![FileAnnotation {
            class_descriptor: dup_ann_sid,
            elements: vec![AnnotationElem {
                name: val_sid,
                value: AnnotationValue::I8(7),
            }],
        }],
        compile_time_type: Vec::new(),
        runtime_type: Vec::new(),
    };

    let mut lifted = lift_lossless(&base_file, &LiftOptions::default()).expect("lift_lossless");
    let g_cid = lifted
        .module
        .classes
        .iter()
        .position(|c| lifted.module.sym.as_str(c.descriptor) == Some("L_GLOBAL;"))
        .unwrap();
    assert_eq!(
        lifted.module.classes[g_cid].annotations[0], lifted.module.classes[g_cid].annotations[1],
        "compile_time U8(7) and runtime I8(7) lift to identical IrAnnotations"
    );

    // Edit index 0 (`compile_time` `U8(7)`) to `99` while leaving index 1 (`runtime` `I8(7)`) untouched.
    let c99 = lifted.module.consts.intern(Const::Int32(99));
    lifted.module.classes[g_cid].annotations[0].elements[0].1 = AnnValue::Const(c99);

    for (label, out_file) in [
        (
            "lower_lossless",
            lower_lossless(&lifted, base_file.version, LowerOptions::default())
                .expect("lower_lossless"),
        ),
        (
            "rewrite_lossless",
            rewrite_lossless(&lifted, &base_file, LowerOptions::default())
                .expect("rewrite_lossless"),
        ),
    ] {
        let out_g = &out_file.classes[&out_file.strings.get("L_GLOBAL;").unwrap()];
        assert_eq!(out_g.annotations.compile_time.len(), 1);
        assert_eq!(
            out_g.annotations.compile_time[0].elements[0].value,
            AnnotationValue::U32(99),
            "{label}: edited index 0 must materialize U32(99) in compile_time"
        );
        assert_eq!(
            out_g.annotations.runtime.len(),
            1,
            "{label}: untouched index 1 must remain in runtime bucket"
        );
        assert_eq!(
            out_g.annotations.runtime[0].elements[0].value,
            AnnotationValue::I8(7),
            "{label}: untouched index 1 must preserve exact AnnotationValue::I8(7) scalar width"
        );
    }

    // Sub-case B (`v3` Minor 1): `[uncapturable, compile_time U8(7), runtime I8(7)]` where index 0
    // fails `capture_single_annotation` (so `entries` has length 2 with `lifted_ir_idx` 1 and 2)
    // and the middle sibling (`cur_idx = 1`) is edited to `99` — `cur_idx = 2` (`runtime I8(7)`)
    // must still match `lifted_ir_idx == 2` in Pass 1 rather than claiming `entries[0]`.
    let mut shifted_file = base_file.clone();
    let bad_ann_sid = shifted_file.strings.get_or_intern("LBadPrefixAnn;");
    shifted_file.classes.insert(
        bad_ann_sid,
        Class {
            descriptor: bad_ann_sid,
            name: bad_ann_sid,
            access_flags: AccessFlags::PUBLIC | AccessFlags::ANNOTATION,
            source_lang: FileSourceLang::EcmaScript,
            source_file: None,
            is_external: true,
            super_class: None,
            interfaces: Vec::new(),
            methods: Vec::new(),
            fields: Vec::new(),
            annotations: Annotations::default(),
        },
    );
    shifted_file
        .classes
        .get_mut(&g_sid)
        .unwrap()
        .annotations
        .compile_time
        .insert(
            0,
            FileAnnotation {
                class_descriptor: bad_ann_sid,
                elements: vec![AnnotationElem {
                    name: val_sid,
                    value: AnnotationValue::String(StringId::new(99_999)),
                }],
            },
        );
    let mut shifted_lifted =
        lift_lossless(&shifted_file, &LiftOptions::default()).expect("lift shifted");
    let sg_cid = shifted_lifted
        .module
        .classes
        .iter()
        .position(|c| shifted_lifted.module.sym.as_str(c.descriptor) == Some("L_GLOBAL;"))
        .unwrap();
    let sc99 = shifted_lifted.module.consts.intern(Const::Int32(99));
    shifted_lifted.module.classes[sg_cid].annotations[1].elements[0].1 = AnnValue::Const(sc99);

    for (label, out_file) in [
        (
            "lower_lossless(uncapturable prefix)",
            lower_lossless(
                &shifted_lifted,
                shifted_file.version,
                LowerOptions::default(),
            )
            .expect("lower_lossless"),
        ),
        (
            "rewrite_lossless(uncapturable prefix)",
            rewrite_lossless(&shifted_lifted, &shifted_file, LowerOptions::default())
                .expect("rewrite_lossless"),
        ),
    ] {
        let out_g = &out_file.classes[&out_file.strings.get("L_GLOBAL;").unwrap()];
        assert_eq!(out_g.annotations.compile_time.len(), 2, "{label}");
        assert_eq!(
            out_g.annotations.compile_time[0].elements[0].value,
            AnnotationValue::StringNullptr,
            "{label}: uncapturable index 0 rebuilt cleanly"
        );
        assert_eq!(
            out_g.annotations.compile_time[1].elements[0].value,
            AnnotationValue::U32(99),
            "{label}: edited middle sibling (cur_idx = 1) rebuilt as U32(99)"
        );
        assert_eq!(out_g.annotations.runtime.len(), 1, "{label}");
        assert_eq!(
            out_g.annotations.runtime[0].elements[0].value,
            AnnotationValue::I8(7),
            "{label}: untouched cur_idx = 2 must keep runtime bucket and I8(7) width"
        );
    }
}

/// Renaming a referenced interface `ClassData::descriptor` updates `LiteralValue::EtsImplements`
/// in BOTH `file.literal_arrays` and inline `AnnotationValue::LiteralArray` across `lower_lossless`
/// and `rewrite_lossless` (with or without updating the `ConstPool` string).
#[test]
fn ets_implements_remaps_renamed_interface_in_literal_arrays_and_inline_annotations() {
    let mut strings = StringPool::new();
    let g_sid = strings.get_or_intern("L_GLOBAL;");
    let iface_sid = strings.get_or_intern("Lcom/example/OrigIface;");
    let ann_sid = strings.get_or_intern("LIfaceMeta;");
    let impls_sid = strings.get_or_intern("impls");

    let literal_arrays = vec![
        LiteralArray {
            source_offset: Some(0x4100),
            values: vec![
                LiteralValue::EtsImplements(iface_sid),
                LiteralValue::Integer8(5),
            ],
        },
        LiteralArray {
            source_offset: Some(0x4200),
            values: vec![LiteralValue::Integer8(42)],
        },
    ];
    let code = vec![
        Bytecode::Createarraywithbuffer(Imm(0), EntityId(0)),
        Bytecode::Return,
    ];
    let entities: MethodEntities = HashMap::from([(
        (EntityKind::LiteralarrayId, 0),
        EntityRef::LiteralArray(LiteralArrayIdx(0)),
    )])
    .into();

    let mut base_file = build_single_method_dynamic_file(
        Version::new(12, 0, 6, 0),
        strings,
        code,
        entities,
        0,
        3,
        literal_arrays,
    );
    base_file.classes.insert(
        iface_sid,
        Class {
            descriptor: iface_sid,
            name: iface_sid,
            access_flags: AccessFlags::PUBLIC | AccessFlags::INTERFACE | AccessFlags::ABSTRACT,
            source_lang: FileSourceLang::ArkTs,
            source_file: None,
            is_external: true,
            super_class: None,
            interfaces: Vec::new(),
            methods: Vec::new(),
            fields: Vec::new(),
            annotations: Annotations::default(),
        },
    );
    base_file.classes.insert(
        ann_sid,
        Class {
            descriptor: ann_sid,
            name: ann_sid,
            access_flags: AccessFlags::PUBLIC | AccessFlags::ANNOTATION,
            source_lang: FileSourceLang::ArkTs,
            source_file: None,
            is_external: true,
            super_class: None,
            interfaces: Vec::new(),
            methods: Vec::new(),
            fields: Vec::new(),
            annotations: Annotations::default(),
        },
    );
    {
        let g = base_file.classes.get_mut(&g_sid).unwrap();
        let inline_impl_ann = FileAnnotation {
            class_descriptor: ann_sid,
            elements: vec![AnnotationElem {
                name: impls_sid,
                value: AnnotationValue::LiteralArray(vec![
                    LiteralValue::EtsImplements(iface_sid),
                    LiteralValue::LiteralArray(LiteralArrayIdx(1)),
                ]),
            }],
        };
        g.annotations.runtime.push(inline_impl_ann.clone());
        g.methods[0].annotations.runtime.push(inline_impl_ann);
    }

    // Mode 1: Rename `ClassData::descriptor` WITHOUT updating `ConstPool` strings.
    let mut lifted_class_only =
        lift_lossless(&base_file, &LiftOptions::default()).expect("lift_lossless");
    let iface_cid = lifted_class_only
        .module
        .classes
        .iter()
        .enumerate()
        .find_map(|(i, c)| {
            (lifted_class_only.module.sym.as_str(c.descriptor) == Some("Lcom/example/OrigIface;"))
                .then_some(ClassId::new(i as u32))
        })
        .unwrap();
    let new_desc_sym = lifted_class_only
        .module
        .sym
        .intern("Lcom/example/RenamedIface;");
    lifted_class_only.module.classes[iface_cid.index()].descriptor = new_desc_sym;
    lifted_class_only.module.classes[iface_cid.index()].name = new_desc_sym;

    // Mode 2: Rename `ClassData::descriptor` AND update `ConstPool` strings in both instruction &
    // nested-array-carrying inline `runtime` annotation (`v3` Blocker 2).
    let mut lifted_with_consts = lifted_class_only.clone();
    let g_cid = lifted_with_consts
        .module
        .classes
        .iter()
        .position(|c| lifted_with_consts.module.sym.as_str(c.descriptor) == Some("L_GLOBAL;"))
        .unwrap();
    let AnnValue::Const(orig_ann_arr) =
        lifted_with_consts.module.classes[g_cid].annotations[0].elements[0].1
    else {
        panic!("expected Const inline array");
    };
    let Some(ConstView::ArrayLiteral(orig_ann_items)) =
        lifted_with_consts.module.consts.get(orig_ann_arr)
    else {
        panic!("expected ArrayLiteral");
    };
    let nested_child_cid = orig_ann_items[1];
    let new_str_cid = lifted_with_consts
        .module
        .consts
        .intern(Const::String(new_desc_sym));
    let c5 = lifted_with_consts.module.consts.intern(Const::Int32(5));
    let new_top_arr = lifted_with_consts
        .module
        .consts
        .intern(Const::ArrayLiteral(vec![new_str_cid, c5]));
    let new_ann_arr = lifted_with_consts
        .module
        .consts
        .intern(Const::ArrayLiteral(vec![new_str_cid, nested_child_cid]));
    for inst in &mut lifted_with_consts.module.insts {
        if let Op::AllocArray { shape: Some(cid) } = &mut inst.op {
            *cid = new_top_arr;
        }
    }
    lifted_with_consts.module.classes[g_cid].annotations[0].elements[0].1 =
        AnnValue::Const(new_ann_arr);
    lifted_with_consts.module.functions[0].annotations[0].elements[0].1 =
        AnnValue::Const(new_ann_arr);

    for (mode_label, lifted_case) in [
        ("class-only rename", &lifted_class_only),
        ("class + ConstPool rename", &lifted_with_consts),
    ] {
        for (fn_label, out_file) in [
            (
                "lower_lossless",
                lower_lossless(lifted_case, base_file.version, LowerOptions::default())
                    .expect("lower_lossless"),
            ),
            (
                "rewrite_lossless",
                rewrite_lossless(lifted_case, &base_file, LowerOptions::default())
                    .expect("rewrite_lossless"),
            ),
        ] {
            // In-memory class & method `runtime` buckets preserve `EtsImplements(Lcom/example/RenamedIface;)`
            // AND the nested `LiteralArray` (`[Integer8(42)]`):
            let mem_g = &out_file.classes[&out_file.strings.get("L_GLOBAL;").unwrap()];
            assert_eq!(mem_g.annotations.runtime.len(), 1);
            assert_eq!(mem_g.methods[0].annotations.runtime.len(), 1);
            let AnnotationValue::LiteralArray(cls_inline_vals) =
                &mem_g.annotations.runtime[0].elements[0].value
            else {
                panic!("{mode_label} / {fn_label}: expected class inline LiteralArray");
            };
            assert!(
                matches!(
                    cls_inline_vals.as_slice(),
                    [LiteralValue::EtsImplements(sid), LiteralValue::LiteralArray(child_idx)]
                        if out_file.strings.as_str(*sid) == Some("Lcom/example/RenamedIface;")
                            && out_file.literal_arrays[child_idx.index()].values
                                == vec![LiteralValue::Integer8(42)]
                ),
                "{mode_label} / {fn_label}: class inline LiteralArray must stay in runtime with EtsImplements + nested LiteralArray: {cls_inline_vals:?}"
            );

            // Full wire `encode` + `decode` round-trip preserves `EtsImplements` + nested `LiteralArray`
            // in both `file.literal_arrays` and inline `AnnotationValue::LiteralArray`:
            let decoded = decode(&encode(&out_file).expect("encode")).expect("decode");
            assert!(
                decoded.literal_arrays.iter().any(|la| matches!(
                    la.values.as_slice(),
                    [LiteralValue::EtsImplements(sid), LiteralValue::Integer8(5)]
                        if decoded.strings.as_str(*sid) == Some("Lcom/example/RenamedIface;")
                )),
                "{mode_label} / {fn_label}: top-level literal_arrays must emit EtsImplements(Lcom/example/RenamedIface;) + Integer8(5): {:?}",
                decoded.literal_arrays
            );
            let out_g = &decoded.classes[&decoded.strings.get("L_GLOBAL;").unwrap()];
            let iface_meta_ann = out_g.methods[0]
                .annotations
                .compile_time
                .iter()
                .find(|a| decoded.strings.as_str(a.class_descriptor) == Some("LIfaceMeta;"))
                .expect("LIfaceMeta; method annotation");
            let AnnotationValue::LiteralArray(inline_vals) = &iface_meta_ann.elements[0].value
            else {
                panic!("{mode_label} / {fn_label}: expected inline AnnotationValue::LiteralArray");
            };
            assert!(
                matches!(
                    inline_vals.as_slice(),
                    [LiteralValue::EtsImplements(sid), LiteralValue::LiteralArray(child_idx)]
                        if decoded.strings.as_str(*sid) == Some("Lcom/example/RenamedIface;")
                            && decoded.literal_arrays[child_idx.index()].values
                                == vec![LiteralValue::Integer8(42)]
                ),
                "{mode_label} / {fn_label}: inline AnnotationValue::LiteralArray must emit EtsImplements(Lcom/example/RenamedIface;) + nested LiteralArray: {inline_vals:?}"
            );
        }
    }
}

/// Owner-only `ClassData::source_lang` edits propagate to inherited method `source_lang` across
/// dynamic & static `lower_lossless` / `rewrite_lossless`; `MethodHandle` falls back when
/// `rmh.entity` is dangling; `!capture_complete` never silently drops failed wire captures; and
/// canonical `file_annotations_match_ir` memoizes deep diamond literal-array DAGs.
#[test]
fn owner_source_lang_method_handle_fallback_incomplete_capture_and_diamond_memoization() {
    // 1. Dynamic & Static owner-class-only `ClassData::source_lang` edit updates inherited
    //    method `source_lang` while preserving explicit method-specific `source_lang` overrides
    //    (`v3` Minor 3).
    let mut dyn_base = build_single_method_dynamic_file(
        Version::new(12, 0, 6, 0),
        StringPool::new(),
        vec![Bytecode::Returnundefined],
        MethodEntities::default(),
        0,
        3,
        Vec::new(),
    );
    {
        let override_fn_sid = dyn_base.strings.get_or_intern("explicit_js_override");
        let dg_sid = dyn_base.strings.get("L_GLOBAL;").unwrap();
        let mut override_m = dyn_base.classes[&dg_sid].methods[0].clone();
        override_m.name = override_fn_sid;
        override_m.source_lang = FileSourceLang::JavaScript;
        dyn_base
            .classes
            .get_mut(&dg_sid)
            .unwrap()
            .methods
            .push(override_m);
    }
    let mut dyn_lifted = lift_lossless(&dyn_base, &LiftOptions::default()).expect("lift dyn");
    dyn_lifted.module.classes[0].source_lang = IrSourceLang::TypeScript;
    // Also rename the explicit-override method while simultaneously editing its owner's
    // `source_lang` (`v4` Minor 1) so `build_lossless_dynamic_method_shell` takes the fallback
    // rebuild path and must still preserve `FileSourceLang::JavaScript`:
    let renamed_dyn_override = dyn_lifted.module.sym.intern("explicit_js_override_renamed");
    dyn_lifted.module.functions[1].name = renamed_dyn_override;
    for (label, out_file) in [
        (
            "dyn lower_lossless",
            lower_lossless(&dyn_lifted, dyn_base.version, LowerOptions::default()).unwrap(),
        ),
        (
            "dyn rewrite_lossless",
            rewrite_lossless(&dyn_lifted, &dyn_base, LowerOptions::default()).unwrap(),
        ),
    ] {
        let g = &out_file.classes[&out_file.strings.get("L_GLOBAL;").unwrap()];
        assert_eq!(g.source_lang, FileSourceLang::TypeScript, "{label}");
        assert_eq!(
            g.methods[0].source_lang,
            FileSourceLang::TypeScript,
            "{label}: inherited method source_lang must update to owner TypeScript"
        );
        assert_eq!(
            out_file.strings.as_str(g.methods[1].name),
            Some("explicit_js_override_renamed"),
            "{label}"
        );
        assert_eq!(
            g.methods[1].source_lang,
            FileSourceLang::JavaScript,
            "{label}: explicit method.source_lang override must survive combined rename + owner source_lang edit"
        );
    }

    let mut sb = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let st_cls = sb.add_class("Lcom/example/LangOwner;", AccessFlags::PUBLIC);
    let st_proto = sb.add_proto(StaticType::Void, &[]);
    let st_m0 = sb.add_method(
        st_cls,
        "noopInherited",
        st_proto,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    sb.method_set_body(st_m0, 0, 0, &[S::ReturnVoid]).unwrap();
    let st_m1 = sb.add_method(
        st_cls,
        "noopExplicitEcma",
        st_proto,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    sb.method_set_body(st_m1, 0, 0, &[S::ReturnVoid]).unwrap();
    let mut st_base = decode(&sb.finalize().unwrap()).unwrap();
    let st_owner_sid = st_base.strings.get("Lcom/example/LangOwner;").unwrap();
    st_base.classes.get_mut(&st_owner_sid).unwrap().methods[1].source_lang =
        FileSourceLang::EcmaScript;

    let mut st_lifted = lift_lossless(&st_base, &LiftOptions::default()).expect("lift static");
    let owner_cid = st_lifted
        .module
        .classes
        .iter()
        .position(|c| st_lifted.module.sym.as_str(c.descriptor) == Some("Lcom/example/LangOwner;"))
        .unwrap();
    st_lifted.module.classes[owner_cid].source_lang = IrSourceLang::TypeScript;
    let st_m1_fid = st_lifted.module.classes[owner_cid].methods[1];
    let renamed_st_override = st_lifted.module.sym.intern("noopExplicitEcmaRenamed");
    st_lifted.module.functions[st_m1_fid.index()].name = renamed_st_override;
    for (label, out_file) in [
        (
            "static lower_lossless",
            lower_lossless(&st_lifted, st_base.version, LowerOptions::default()).unwrap(),
        ),
        (
            "static rewrite_lossless",
            rewrite_lossless(&st_lifted, &st_base, LowerOptions::default()).unwrap(),
        ),
    ] {
        let c = &out_file.classes[&out_file.strings.get("Lcom/example/LangOwner;").unwrap()];
        assert_eq!(c.source_lang, FileSourceLang::TypeScript, "{label}");
        assert_eq!(
            c.methods[0].source_lang,
            FileSourceLang::TypeScript,
            "{label}: static inherited method source_lang must update to owner TypeScript"
        );
        assert_eq!(
            out_file.strings.as_str(c.methods[1].name),
            Some("noopExplicitEcmaRenamed"),
            "{label}"
        );
        assert_eq!(
            c.methods[1].source_lang,
            FileSourceLang::EcmaScript,
            "{label}: static explicit method.source_lang override must survive combined rename + owner source_lang edit"
        );
    }

    // 2. `MethodHandle` with dangling `rmh.entity` + valid `target_method` / `target_field`,
    //    AND `!capture_complete` (dangling `AnnotationValue::String(StringId::new(99_999))`)
    //    rebuilding cleanly without silently discarding the annotation while preserving a
    //    valid `runtime` `I8(-5)` sibling!
    let mut mh_strings = StringPool::new();
    let g_sid = mh_strings.get_or_intern("L_GLOBAL;");
    let ann_mh_sid = mh_strings.get_or_intern("LMhAnn;");
    let ann_bad_sid = mh_strings.get_or_intern("LPartialAnn;");
    let ann_rt_sid = mh_strings.get_or_intern("LRtSibling;");
    let k_m_sid = mh_strings.get_or_intern("mHandle");
    let k_f_sid = mh_strings.get_or_intern("fHandle");
    let k_s_sid = mh_strings.get_or_intern("danglingStr");
    let k_rt_sid = mh_strings.get_or_intern("small");
    let f_name_sid = mh_strings.get_or_intern("TARGET_FIELD");

    let mk_ann = |sid| Class {
        descriptor: sid,
        name: sid,
        access_flags: AccessFlags::PUBLIC | AccessFlags::ANNOTATION,
        source_lang: FileSourceLang::EcmaScript,
        source_file: None,
        is_external: true,
        super_class: None,
        interfaces: Vec::new(),
        methods: Vec::new(),
        fields: Vec::new(),
        annotations: Annotations::default(),
    };

    let mut mh_file = build_single_method_dynamic_file(
        Version::new(12, 0, 6, 0),
        mh_strings,
        vec![Bytecode::Returnundefined],
        MethodEntities::default(),
        0,
        3,
        Vec::new(),
    );
    mh_file.classes.insert(ann_mh_sid, mk_ann(ann_mh_sid));
    mh_file.classes.insert(ann_bad_sid, mk_ann(ann_bad_sid));
    mh_file.classes.insert(ann_rt_sid, mk_ann(ann_rt_sid));
    {
        let g = mh_file.classes.get_mut(&g_sid).unwrap();
        g.fields.push(Field {
            name: f_name_sid,
            offset: 0,
            field_type: Type::I32,
            access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
            is_external: false,
            initial_value: Some(FieldValue::I32(1)),
            annotations: Annotations::default(),
        });
        // Method carries `LMhAnn;` with dangling `entity = StringId::new(99_999)` but valid targets.
        g.methods[0].annotations.runtime.push(FileAnnotation {
            class_descriptor: ann_mh_sid,
            elements: vec![
                AnnotationElem {
                    name: k_m_sid,
                    value: AnnotationValue::MethodHandle(ResolvedMethodHandle {
                        handle_type: MethodHandleType::InvokeStatic,
                        entity_offset: 0,
                        entity: StringId::new(99_999),
                        target_method: Some(MethodIdx(0)),
                        target_field: None,
                    }),
                },
                AnnotationElem {
                    name: k_f_sid,
                    value: AnnotationValue::MethodHandle(ResolvedMethodHandle {
                        handle_type: MethodHandleType::GetStatic,
                        entity_offset: 0,
                        entity: StringId::new(99_999),
                        target_method: None,
                        target_field: Some(FieldIdx(0)),
                    }),
                },
            ],
        });
        // Class carries `LPartialAnn;` with uncapturable `String(99_999)` + valid `runtime` `LRtSibling;`.
        g.annotations = Annotations {
            compile_time: vec![FileAnnotation {
                class_descriptor: ann_bad_sid,
                elements: vec![AnnotationElem {
                    name: k_s_sid,
                    value: AnnotationValue::String(StringId::new(99_999)),
                }],
            }],
            runtime: vec![FileAnnotation {
                class_descriptor: ann_rt_sid,
                elements: vec![AnnotationElem {
                    name: k_rt_sid,
                    value: AnnotationValue::I8(-5),
                }],
            }],
            compile_time_type: Vec::new(),
            runtime_type: Vec::new(),
        };
    }

    let mh_lifted = lift_lossless(&mh_file, &LiftOptions::default()).expect("lift_lossless");
    for (label, out_file) in [
        (
            "lower_lossless",
            lower_lossless(&mh_lifted, mh_file.version, LowerOptions::default())
                .expect("lower_lossless"),
        ),
        (
            "rewrite_lossless",
            rewrite_lossless(&mh_lifted, &mh_file, LowerOptions::default())
                .expect("rewrite_lossless"),
        ),
    ] {
        let mem_g = &out_file.classes[&out_file.strings.get("L_GLOBAL;").unwrap()];
        assert_eq!(mem_g.methods[0].annotations.runtime.len(), 1, "{label}");
        let mem_mh_elems = &mem_g.methods[0].annotations.runtime[0].elements;
        assert!(matches!(
            mem_mh_elems[0].value,
            AnnotationValue::MethodHandle(ref rmh)
                if out_file.strings.as_str(rmh.entity) == Some("func_main_0")
        ));
        assert!(matches!(
            mem_mh_elems[1].value,
            AnnotationValue::MethodHandle(ref rmh)
                if out_file.strings.as_str(rmh.entity) == Some("TARGET_FIELD")
        ));

        let decoded = decode(&encode(&out_file).expect("encode")).expect("decode");
        let out_g = &decoded.classes[&decoded.strings.get("L_GLOBAL;").unwrap()];
        // Method `MethodHandle` annotations also round-trip through dynamic wire `encode` -> `decode`:
        assert_eq!(
            out_g.methods[0].annotations.compile_time.len(),
            1,
            "{label}"
        );
        let mh_elems = &out_g.methods[0].annotations.compile_time[0].elements;
        assert!(matches!(
            mh_elems[0].value,
            AnnotationValue::MethodHandle(ref rmh)
                if decoded.strings.as_str(rmh.entity) == Some("func_main_0")
        ));
        assert!(matches!(
            mh_elems[1].value,
            AnnotationValue::MethodHandle(ref rmh)
                if decoded.strings.as_str(rmh.entity) == Some("TARGET_FIELD")
        ));
        // Class `!capture_complete` rebuilt `LPartialAnn;` in `compile_time` instead of silently
        // discarding it, while keeping `LRtSibling;` `I8(-5)` in `runtime` in memory (and both
        // survive wire `encode` -> `decode`):
        assert_eq!(mem_g.annotations.compile_time.len(), 1, "{label}");
        assert_eq!(
            out_file
                .strings
                .as_str(mem_g.annotations.compile_time[0].class_descriptor),
            Some("LPartialAnn;"),
            "{label}"
        );
        assert_eq!(
            mem_g.annotations.compile_time[0].elements[0].value,
            AnnotationValue::StringNullptr,
            "{label}"
        );
        assert_eq!(mem_g.annotations.runtime.len(), 1, "{label}");
        assert_eq!(
            mem_g.annotations.runtime[0].elements[0].value,
            AnnotationValue::I8(-5),
            "{label}"
        );
        assert_eq!(out_g.annotations.compile_time.len(), 2, "{label}");
    }

    // 3. Deep 48-level diamond literal-array DAG (`2^48` paths without memoization) inside
    //    `AnnotationValue::LiteralArray` completes in linear time in canonical `rewrite_file`.
    const DIAMOND_DEPTH: usize = 48;
    let mut dm_strings = StringPool::new();
    let dm_g_sid = dm_strings.get_or_intern("L_GLOBAL;");
    let dm_ann_sid = dm_strings.get_or_intern("LDiamondAnn;");
    let dm_elem_sid = dm_strings.get_or_intern("dag");
    let mut dm_lits = Vec::with_capacity(DIAMOND_DEPTH + 1);
    dm_lits.push(LiteralArray {
        source_offset: None,
        values: vec![LiteralValue::Integer(1)],
    });
    for lvl in 0..DIAMOND_DEPTH {
        let prev = LiteralArrayIdx(lvl as u32);
        dm_lits.push(LiteralArray {
            source_offset: None,
            values: vec![
                LiteralValue::LiteralArray(prev),
                LiteralValue::LiteralBufferIndex(prev),
            ],
        });
    }
    let root_lit_idx = LiteralArrayIdx(DIAMOND_DEPTH as u32);
    let mut dm_file = build_single_method_dynamic_file(
        Version::new(12, 0, 6, 0),
        dm_strings,
        vec![Bytecode::Returnundefined],
        MethodEntities::default(),
        0,
        3,
        dm_lits,
    );
    dm_file.classes.insert(dm_ann_sid, mk_ann(dm_ann_sid));
    dm_file
        .classes
        .get_mut(&dm_g_sid)
        .unwrap()
        .annotations
        .runtime
        .push(FileAnnotation {
            class_descriptor: dm_ann_sid,
            elements: vec![AnnotationElem {
                name: dm_elem_sid,
                value: AnnotationValue::LiteralArray(vec![
                    LiteralValue::LiteralArray(root_lit_idx),
                    LiteralValue::LiteralBufferIndex(root_lit_idx),
                ]),
            }],
        });

    let dm_canon = lift_file(&dm_file).expect("lift diamond annotation DAG");
    let dm_rewritten = rewrite_file(&dm_canon, &dm_file, LowerOptions::default())
        .expect("rewrite_file diamond annotation DAG");
    assert_eq!(
        dm_rewritten.classes[&dm_rewritten.strings.get("L_GLOBAL;").unwrap()]
            .annotations
            .runtime
            .len(),
        1,
        "untouched 48-level diamond annotation literal DAG must match in O(depth) time and stay in runtime"
    );

    // 4. Incomplete `ParamAnnotations` wire capture (`!pa.capture_complete`, `v3` Minor 2)
    //    returns `Err(LowerError::InvalidAnnotationValue { .. })` when retained, while
    //    changing `params` invalidates `param_annotations` and succeeds cleanly.
    let mut pa_file = build_single_method_dynamic_file(
        Version::new(12, 0, 6, 0),
        StringPool::new(),
        vec![Bytecode::Returnundefined],
        MethodEntities::default(),
        0,
        4,
        Vec::new(),
    );
    let pa_ann_sid = pa_file.strings.get_or_intern("LBadParamAnn;");
    let pa_elem_sid = pa_file.strings.get_or_intern("bad");
    pa_file.classes.insert(pa_ann_sid, mk_ann(pa_ann_sid));
    let pa_g_sid = pa_file.strings.get("L_GLOBAL;").unwrap();
    pa_file.classes.get_mut(&pa_g_sid).unwrap().methods[0]
        .param_annotations
        .compile_time = vec![vec![FileAnnotation {
        class_descriptor: pa_ann_sid,
        elements: vec![AnnotationElem {
            name: pa_elem_sid,
            value: AnnotationValue::String(StringId::new(99_999)),
        }],
    }]];

    let mut pa_lifted = lift_lossless(&pa_file, &LiftOptions::default()).expect("lift bad pa");
    assert!(
        matches!(
            lower_lossless(&pa_lifted, pa_file.version, LowerOptions::default()),
            Err(LowerError::InvalidAnnotationValue { .. })
        ),
        "retained incomplete wire ParamAnnotations must return InvalidAnnotationValue in lower_lossless"
    );
    assert!(
        matches!(
            rewrite_lossless(&pa_lifted, &pa_file, LowerOptions::default()),
            Err(LowerError::InvalidAnnotationValue { .. })
        ),
        "retained incomplete wire ParamAnnotations must return InvalidAnnotationValue in rewrite_lossless"
    );

    // Popping the explicit formal parameter invalidates `param_annotations` cleanly:
    pa_lifted.module.functions[0].params.pop();
    let pa_lowered = lower_lossless(&pa_lifted, pa_file.version, LowerOptions::default())
        .expect("lower_lossless after invalidating params");
    let pa_rewritten = rewrite_lossless(&pa_lifted, &pa_file, LowerOptions::default())
        .expect("rewrite_lossless after invalidating params");
    for out_file in [&pa_lowered, &pa_rewritten] {
        let out_m = &out_file.classes[&out_file.strings.get("L_GLOBAL;").unwrap()].methods[0];
        assert!(out_m.param_annotations.compile_time.is_empty());
        assert!(out_m.param_annotations.runtime.is_empty());
    }
}

/// Editing `cls_data.source_lang` on an internal empty unannotated class (`is_external: false`,
/// `Modifiers::NONE`) preserves `is_external == false` and wire `access_flags` across both
/// `lower_lossless` and `rewrite_lossless` (and through `encode` -> `decode`, `v4` Blocker);
/// synthesized fallback symbols in `WireStringArena` never alias `StringId(orig_pool_len)` (`v4`
/// Minor 2); and dangling direct or transitive nested `LiteralArrayIdx` inside parameter
/// annotations sets `capture_complete = false` so both `lower_lossless` and `rewrite_lossless`
/// reject it (`v4` Minor 3).
#[test]
fn internal_empty_class_source_lang_edit_wire_len_bound_and_nested_lit_param_ann_validation() {
    // 1. Dynamic & Static internal empty unannotated class (`is_external: false`,
    //    `AccessFlags::empty()`, `Modifiers::NONE`) with `cls_data.source_lang` edited (`v4` Blocker).
    let mut dyn_file = build_single_method_dynamic_file(
        Version::new(12, 0, 6, 0),
        StringPool::new(),
        vec![Bytecode::Returnundefined],
        MethodEntities::default(),
        0,
        3,
        Vec::new(),
    );
    let empty_sid = dyn_file
        .strings
        .get_or_intern("Lcom/example/InternalEmpty;");
    dyn_file.classes.insert(
        empty_sid,
        Class {
            descriptor: empty_sid,
            name: empty_sid,
            access_flags: AccessFlags::SYNTHETIC,
            source_lang: FileSourceLang::EcmaScript,
            source_file: None,
            is_external: false,
            super_class: None,
            interfaces: Vec::new(),
            methods: Vec::new(),
            fields: Vec::new(),
            annotations: Annotations::default(),
        },
    );
    let mut dyn_lifted = lift_lossless(&dyn_file, &LiftOptions::default()).expect("lift dyn");
    let dyn_empty_cid = dyn_lifted
        .module
        .classes
        .iter()
        .position(|c| {
            dyn_lifted.module.sym.as_str(c.descriptor) == Some("Lcom/example/InternalEmpty;")
        })
        .unwrap();
    // Note: dynamic `lift::metadata::modifiers` does not map `AccessFlags::SYNTHETIC`, so
    // `lifted_modifiers` is `Modifiers::NONE` while `tpl.access_flags` is `AccessFlags::SYNTHETIC`
    // and `tpl.is_external` is `false`!
    assert_eq!(
        dyn_lifted.module.classes[dyn_empty_cid].modifiers,
        Modifiers::NONE
    );
    dyn_lifted.module.classes[dyn_empty_cid].source_lang = IrSourceLang::TypeScript;

    for (label, out_file) in [
        (
            "dyn lower_lossless",
            lower_lossless(&dyn_lifted, dyn_file.version, LowerOptions::default())
                .expect("dyn lower_lossless"),
        ),
        (
            "dyn rewrite_lossless",
            rewrite_lossless(&dyn_lifted, &dyn_file, LowerOptions::default())
                .expect("dyn rewrite_lossless"),
        ),
    ] {
        let mem_cls =
            &out_file.classes[&out_file.strings.get("Lcom/example/InternalEmpty;").unwrap()];
        assert!(
            !mem_cls.is_external,
            "{label}: internal empty class must remain is_external == false after source_lang edit"
        );
        assert_eq!(
            mem_cls.access_flags,
            AccessFlags::SYNTHETIC,
            "{label}: wire access_flags must be preserved independently of source_lang edit"
        );
        assert_eq!(mem_cls.source_lang, FileSourceLang::TypeScript, "{label}");

        let decoded = decode(&encode(&out_file).expect("encode")).expect("decode");
        let dec_cls =
            &decoded.classes[&decoded.strings.get("Lcom/example/InternalEmpty;").unwrap()];
        assert!(
            !dec_cls.is_external,
            "{label}: wire encode -> decode must preserve is_external == false"
        );
        assert_eq!(
            dec_cls.access_flags,
            AccessFlags::SYNTHETIC,
            "{label}: wire encode -> decode must preserve AccessFlags::SYNTHETIC"
        );
        assert_eq!(dec_cls.source_lang, FileSourceLang::TypeScript, "{label}");
    }

    let mut sb = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let _st_empty = sb.add_class("Lcom/example/StaticEmpty;", AccessFlags::empty());
    let mut st_file = decode(&sb.finalize().unwrap()).unwrap();
    let st_empty_sid = st_file.strings.get("Lcom/example/StaticEmpty;").unwrap();
    st_file.classes.get_mut(&st_empty_sid).unwrap().source_lang = FileSourceLang::EcmaScript;
    let mut st_lifted = lift_lossless(&st_file, &LiftOptions::default()).expect("lift static");
    let st_empty_cid = st_lifted
        .module
        .classes
        .iter()
        .position(|c| {
            st_lifted.module.sym.as_str(c.descriptor) == Some("Lcom/example/StaticEmpty;")
        })
        .unwrap();
    assert_eq!(
        st_lifted.module.classes[st_empty_cid].modifiers,
        Modifiers::NONE
    );
    assert_eq!(
        st_lifted.module.classes[st_empty_cid].source_lang,
        IrSourceLang::EcmaScript
    );
    st_lifted.module.classes[st_empty_cid].source_lang = IrSourceLang::ArkTS;
    for (label, out_file) in [
        (
            "static lower_lossless",
            lower_lossless(&st_lifted, st_file.version, LowerOptions::default())
                .expect("static lower_lossless"),
        ),
        (
            "static rewrite_lossless",
            rewrite_lossless(&st_lifted, &st_file, LowerOptions::default())
                .expect("static rewrite_lossless"),
        ),
    ] {
        let decoded = decode(&encode(&out_file).expect("encode")).expect("decode");
        let dec_cls = &decoded.classes[&decoded.strings.get("Lcom/example/StaticEmpty;").unwrap()];
        assert!(
            !dec_cls.is_external,
            "{label}: static internal empty class must remain is_external == false"
        );
        assert_eq!(dec_cls.access_flags, AccessFlags::empty(), "{label}");
        assert_eq!(dec_cls.source_lang, FileSourceLang::ArkTs, "{label}");
    }

    // Reverse direction (`ArkTS -> EcmaScript`) on a templated static class: both the class and
    // any method inheriting its language must emit `FileSourceLang::EcmaScript` across
    // `lower_lossless` and `rewrite_lossless` (`encode` -> `decode`), while a sibling method with
    // a distinct explicit wire `source_lang` override (`PandaAssembly`) retains its override and
    // newly synthesized untemplated `ClassData::new` classes still default to `ArkTs`.
    let mut rev_sb = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let rev_cls = rev_sb.add_class("Lcom/example/ArkTsToEcma;", AccessFlags::PUBLIC);
    let rev_p_void = rev_sb.add_proto(StaticType::Void, &[]);
    let rev_m_inh = rev_sb.add_method(
        rev_cls,
        "inheritedLang",
        rev_p_void,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    rev_sb
        .method_set_body(rev_m_inh, 0, 0, &[S::ReturnVoid])
        .unwrap();
    rev_sb.method_set_source_lang(rev_m_inh, None);
    let rev_m_ovr = rev_sb.add_method(
        rev_cls,
        "explicitPaOverride",
        rev_p_void,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    rev_sb
        .method_set_body(rev_m_ovr, 0, 0, &[S::ReturnVoid])
        .unwrap();
    rev_sb.method_set_source_lang(rev_m_ovr, Some(FileSourceLang::PandaAssembly));
    let rev_st_file = decode(&rev_sb.finalize().unwrap()).unwrap();

    let mut rev_lifted =
        lift_lossless(&rev_st_file, &LiftOptions::default()).expect("lift reverse static");
    let rev_cid = rev_lifted
        .module
        .classes
        .iter()
        .position(|c| {
            rev_lifted.module.sym.as_str(c.descriptor) == Some("Lcom/example/ArkTsToEcma;")
        })
        .unwrap();
    assert_eq!(
        rev_lifted.module.classes[rev_cid].source_lang,
        IrSourceLang::ArkTS
    );
    rev_lifted.module.classes[rev_cid].source_lang = IrSourceLang::EcmaScript;

    // Also append an untemplated synthesized static class (`ClassData::new` defaults
    // `source_lang` to `IrSourceLang::EcmaScript`) to verify `static_class_source_lang` still
    // defaults untemplated classes to `FileSourceLang::ArkTs`.
    let synth_desc_sym = rev_lifted
        .module
        .sym
        .intern("Lcom/example/SynthUntemplated;");
    let mut synth_cls = ClassData::new(synth_desc_sym, synth_desc_sym);
    synth_cls.modifiers = Modifiers::PUBLIC;
    assert_eq!(synth_cls.source_lang, IrSourceLang::EcmaScript);
    rev_lifted.module.classes.push(synth_cls);
    assert!(verify_module(&rev_lifted.module).is_ok());

    for (label, out_file) in [
        (
            "reverse static lower_lossless",
            lower_lossless(&rev_lifted, rev_st_file.version, LowerOptions::default())
                .expect("reverse static lower_lossless"),
        ),
        (
            "reverse static rewrite_lossless",
            rewrite_lossless(&rev_lifted, &rev_st_file, LowerOptions::default())
                .expect("reverse static rewrite_lossless"),
        ),
    ] {
        let decoded = decode(&encode(&out_file).expect("encode")).expect("decode");
        let dec_cls = &decoded.classes[&decoded.strings.get("Lcom/example/ArkTsToEcma;").unwrap()];
        assert_eq!(
            dec_cls.source_lang,
            FileSourceLang::EcmaScript,
            "{label}: templated static class edited ArkTS -> EcmaScript must preserve EcmaScript"
        );
        let dec_inh = dec_cls
            .methods
            .iter()
            .find(|m| decoded.strings.as_str(m.name) == Some("inheritedLang"))
            .expect("inheritedLang");
        assert_eq!(
            dec_inh.source_lang,
            FileSourceLang::EcmaScript,
            "{label}: inherited method must follow owning static class ArkTS -> EcmaScript edit"
        );
        let dec_ovr = dec_cls
            .methods
            .iter()
            .find(|m| decoded.strings.as_str(m.name) == Some("explicitPaOverride"))
            .expect("explicitPaOverride");
        assert_eq!(
            dec_ovr.source_lang,
            FileSourceLang::PandaAssembly,
            "{label}: method with distinct explicit wire source_lang override must retain override"
        );
        let dec_synth = &decoded.classes[&decoded
            .strings
            .get("Lcom/example/SynthUntemplated;")
            .unwrap()];
        assert_eq!(
            dec_synth.source_lang,
            FileSourceLang::ArkTs,
            "{label}: untemplated ClassData::new static class must still default to ArkTs"
        );
    }

    // 2. Synthesized fallback symbol (`"<unnamed>"` from an out-of-bounds helper method name)
    //    must NOT expand `WireStringArena::wire_len`, so a dangling wire `StringId(orig_pool_len)`
    //    inside a parameter annotation sets `capture_complete = false` (`v4` Minor 2).
    let mut fb_file = build_single_method_dynamic_file(
        Version::new(12, 0, 6, 0),
        StringPool::new(),
        vec![Bytecode::Returnundefined],
        MethodEntities::default(),
        0,
        4,
        Vec::new(),
    );
    let fb_ann_sid = fb_file.strings.get_or_intern("LFbParamAnn;");
    let fb_elem_sid = fb_file.strings.get_or_intern("val");
    fb_file.classes.insert(
        fb_ann_sid,
        Class {
            descriptor: fb_ann_sid,
            name: fb_ann_sid,
            access_flags: AccessFlags::PUBLIC | AccessFlags::ANNOTATION,
            source_lang: FileSourceLang::EcmaScript,
            source_file: None,
            is_external: true,
            super_class: None,
            interfaces: Vec::new(),
            methods: Vec::new(),
            fields: Vec::new(),
            annotations: Annotations::default(),
        },
    );
    let orig_pool_len = fb_file.strings.len() as u32;
    let fb_g_sid = fb_file.strings.get("L_GLOBAL;").unwrap();
    {
        let g = fb_file.classes.get_mut(&fb_g_sid).unwrap();
        let mut unnamed_m = g.methods[0].clone();
        unnamed_m.name = StringId::new(99_999); // triggers `"<unnamed>"` fallback Sym
        g.methods.push(unnamed_m);
        g.methods[0].param_annotations.compile_time = vec![vec![FileAnnotation {
            class_descriptor: fb_ann_sid,
            elements: vec![AnnotationElem {
                name: fb_elem_sid,
                value: AnnotationValue::String(StringId::new(orig_pool_len)),
            }],
        }]];
    }
    let mut fb_lifted = lift_lossless(&fb_file, &LiftOptions::default()).expect("lift fb_file");
    // Give the second method a valid IR name so method header lowering itself succeeds and only
    // the dangling `StringId(orig_pool_len)` parameter annotation is tested:
    fb_lifted.module.functions[1].name = fb_lifted.module.sym.intern("repaired_helper_name");
    assert!(
        matches!(
            lower_lossless(&fb_lifted, fb_file.version, LowerOptions::default()),
            Err(LowerError::InvalidAnnotationValue { .. })
        ),
        "StringId(orig_pool_len) must not alias synthesized fallback WireText in lower_lossless"
    );
    assert!(
        matches!(
            rewrite_lossless(&fb_lifted, &fb_file, LowerOptions::default()),
            Err(LowerError::InvalidAnnotationValue { .. })
        ),
        "StringId(orig_pool_len) must not alias synthesized fallback WireText in rewrite_lossless"
    );

    // 3. Direct AND transitive dangling nested `LiteralArrayIdx` inside a parameter annotation's
    //    `AnnotationValue::LiteralArray` sets `capture_complete = false` so BOTH `lower_lossless`
    //    and `rewrite_lossless` return `Err(LowerError::InvalidAnnotationValue { .. })` (`v4` Minor 3).
    for (case_label, top_lits, nested_target) in [
        (
            "direct dangling LiteralArrayIdx(9999)",
            Vec::new(),
            LiteralArrayIdx(9999),
        ),
        (
            "transitive dangling LiteralArrayIdx(0) -> LiteralArrayIdx(9999)",
            vec![LiteralArray {
                source_offset: None,
                values: vec![LiteralValue::LiteralArray(LiteralArrayIdx(9999))],
            }],
            LiteralArrayIdx(0),
        ),
    ] {
        let mut lit_pa_file = build_single_method_dynamic_file(
            Version::new(12, 0, 6, 0),
            StringPool::new(),
            vec![Bytecode::Returnundefined],
            MethodEntities::default(),
            0,
            4,
            top_lits,
        );
        let lit_ann_sid = lit_pa_file.strings.get_or_intern("LLitParamAnn;");
        let lit_elem_sid = lit_pa_file.strings.get_or_intern("nested");
        lit_pa_file.classes.insert(
            lit_ann_sid,
            Class {
                descriptor: lit_ann_sid,
                name: lit_ann_sid,
                access_flags: AccessFlags::PUBLIC | AccessFlags::ANNOTATION,
                source_lang: FileSourceLang::EcmaScript,
                source_file: None,
                is_external: true,
                super_class: None,
                interfaces: Vec::new(),
                methods: Vec::new(),
                fields: Vec::new(),
                annotations: Annotations::default(),
            },
        );
        let lit_g_sid = lit_pa_file.strings.get("L_GLOBAL;").unwrap();
        lit_pa_file.classes.get_mut(&lit_g_sid).unwrap().methods[0]
            .param_annotations
            .compile_time = vec![vec![FileAnnotation {
            class_descriptor: lit_ann_sid,
            elements: vec![AnnotationElem {
                name: lit_elem_sid,
                value: AnnotationValue::LiteralArray(vec![LiteralValue::LiteralArray(
                    nested_target,
                )]),
            }],
        }]];

        let lit_pa_lifted =
            lift_lossless(&lit_pa_file, &LiftOptions::default()).expect("lift lit_pa_file");
        assert!(
            matches!(
                lower_lossless(&lit_pa_lifted, lit_pa_file.version, LowerOptions::default()),
                Err(LowerError::InvalidAnnotationValue { .. })
            ),
            "{case_label}: lower_lossless must reject dangling nested LiteralArrayIdx in ParamAnnotations"
        );
        assert!(
            matches!(
                rewrite_lossless(&lit_pa_lifted, &lit_pa_file, LowerOptions::default()),
                Err(LowerError::InvalidAnnotationValue { .. })
            ),
            "{case_label}: rewrite_lossless must reject dangling nested LiteralArrayIdx in ParamAnnotations"
        );
    }
}

/// Renaming a method or editing its parameter/return signature while keeping `modifiers` and
/// `kind` unchanged preserves wire-only `access_flags` (`AccessFlags::FAST_NATIVE`,
/// `AccessFlags::CRITICAL_NATIVE`, `AccessFlags::BRIDGE`) and `function_kind`, and editing a
/// matched field's `initial_value` preserves wire-only `AccessFlags::TRANSIENT`, across both
/// `lower_lossless` and `rewrite_lossless` (+ `encode` -> `decode`).
#[test]
fn decoupled_method_and_field_shells_preserve_fast_critical_native_and_wire_flags() {
    // 1. Static `FAST_NATIVE` / `CRITICAL_NATIVE` methods + `TRANSIENT` field.
    let mut sb = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let cls = sb.add_class("Lcom/example/NativeBridge;", AccessFlags::PUBLIC);
    let p_i32_to_i32 = sb.add_proto(StaticType::I32, &[StaticType::I32]);
    let p_i32_to_void = sb.add_proto(StaticType::Void, &[StaticType::I32]);
    let _m_fast = sb.add_method(
        cls,
        "origFastOp",
        p_i32_to_i32,
        AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::FAST_NATIVE,
    );
    let _m_crit = sb.add_method(
        cls,
        "critSigOp",
        p_i32_to_i32,
        AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::CRITICAL_NATIVE,
    );
    let _m_inst_fast = sb.add_method(
        cls,
        "instFastSigOp",
        p_i32_to_void,
        AccessFlags::PUBLIC | AccessFlags::FAST_NATIVE,
    );
    let _f_transient = sb.add_field(
        cls,
        "transientCounter",
        StaticType::I32,
        AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::TRANSIENT,
        Some(StaticFieldInit::I32(10)),
    );
    let st_base = decode(&sb.finalize().unwrap()).unwrap();

    let mut st_lifted = lift_lossless(&st_base, &LiftOptions::default()).expect("lift static");
    let bridge_cid = st_lifted
        .module
        .classes
        .iter()
        .enumerate()
        .find_map(|(i, c)| {
            (st_lifted.module.sym.as_str(c.descriptor) == Some("Lcom/example/NativeBridge;"))
                .then_some(ClassId::new(i as u32))
        })
        .unwrap();

    // Edit the matched `TRANSIENT` static field's `initial_value` without touching `modifiers`/`ty`.
    let new_c77 = st_lifted
        .module
        .consts
        .intern(Const::Number(77.0f64.to_bits()));
    st_lifted.module.classes[bridge_cid.index()].fields[0].initial_value = Some(new_c77);

    // Method 1 (`origFastOp`): rename only (`modifiers` == `PUBLIC | STATIC | NATIVE`, untouched).
    let fast_fi = st_lifted
        .module
        .functions
        .iter()
        .position(|f| st_lifted.module.sym.as_str(f.name) == Some("origFastOp"))
        .unwrap();
    assert_eq!(
        st_lifted.module.functions[fast_fi].modifiers,
        Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::NATIVE
    );
    st_lifted.module.functions[fast_fi].name = st_lifted.module.sym.intern("renamedFastNativeOp");

    // Method 2 (`critSigOp`): edit parameter & return signature `(I32) -> I32` to `(I64, F64) -> I64`
    // while keeping `modifiers` and `kind` untouched.
    let crit_fi = st_lifted
        .module
        .functions
        .iter()
        .position(|f| st_lifted.module.sym.as_str(f.name) == Some("critSigOp"))
        .unwrap();
    assert_eq!(
        st_lifted.module.functions[crit_fi].modifiers,
        Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::NATIVE
    );
    let crit_p0 = st_lifted.module.functions[crit_fi].params[0];
    st_lifted.module.values[crit_p0.index()].ty = Ty::Static(StaticTy::I64);
    let crit_p1 = ValueId::new(st_lifted.module.values.len() as u32);
    st_lifted.module.values.push(Value {
        def: ValueDef::Param(1),
        ty: Ty::Static(StaticTy::F64),
    });
    st_lifted.module.functions[crit_fi].params.push(crit_p1);
    st_lifted.module.functions[crit_fi].sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::I64)),
        param_tys: vec![Ty::Static(StaticTy::I64), Ty::Static(StaticTy::F64)],
    });

    // Method 3 (`instFastSigOp`): instance `FAST_NATIVE` method with `(this, I32) -> Void` edited
    // to `(this, I64) -> I32` while keeping `modifiers` (`PUBLIC | NATIVE`) untouched.
    let inst_fi = st_lifted
        .module
        .functions
        .iter()
        .position(|f| st_lifted.module.sym.as_str(f.name) == Some("instFastSigOp"))
        .unwrap();
    let inst_arg0 = st_lifted.module.functions[inst_fi].params[1];
    st_lifted.module.values[inst_arg0.index()].ty = Ty::Static(StaticTy::I64);
    st_lifted.module.functions[inst_fi].sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::I32)),
        param_tys: vec![
            Ty::Static(StaticTy::Reference(bridge_cid)),
            Ty::Static(StaticTy::I64),
        ],
    });
    assert!(verify_module(&st_lifted.module).is_ok());

    for (label, out_file) in [
        (
            "static lower_lossless",
            lower_lossless(&st_lifted, st_base.version, LowerOptions::default())
                .expect("static lower_lossless"),
        ),
        (
            "static rewrite_lossless",
            rewrite_lossless(&st_lifted, &st_base, LowerOptions::default())
                .expect("static rewrite_lossless"),
        ),
    ] {
        let decoded = decode(&encode(&out_file).expect("encode")).expect("decode");
        let dec_cls = &decoded.classes[&decoded.strings.get("Lcom/example/NativeBridge;").unwrap()];

        let dec_fast = dec_cls
            .methods
            .iter()
            .find(|m| decoded.strings.as_str(m.name) == Some("renamedFastNativeOp"))
            .expect("renamedFastNativeOp");
        assert_eq!(
            dec_fast.access_flags,
            AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::FAST_NATIVE,
            "{label}: renamed FAST_NATIVE method must preserve AccessFlags::FAST_NATIVE"
        );
        assert_eq!(dec_fast.return_type, Some(Type::I32));
        assert_eq!(dec_fast.arg_types, vec![Type::I32]);

        let dec_crit = dec_cls
            .methods
            .iter()
            .find(|m| decoded.strings.as_str(m.name) == Some("critSigOp"))
            .expect("critSigOp");
        assert_eq!(
            dec_crit.access_flags,
            AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::CRITICAL_NATIVE,
            "{label}: signature-edited CRITICAL_NATIVE method must preserve AccessFlags::CRITICAL_NATIVE"
        );
        assert_eq!(dec_crit.return_type, Some(Type::I64));
        assert_eq!(dec_crit.arg_types, vec![Type::I64, Type::F64]);

        let dec_inst = dec_cls
            .methods
            .iter()
            .find(|m| decoded.strings.as_str(m.name) == Some("instFastSigOp"))
            .expect("instFastSigOp");
        assert_eq!(
            dec_inst.access_flags,
            AccessFlags::PUBLIC | AccessFlags::FAST_NATIVE,
            "{label}: signature-edited instance FAST_NATIVE method must preserve AccessFlags::FAST_NATIVE"
        );
        assert_eq!(dec_inst.return_type, Some(Type::I32));
        assert_eq!(dec_inst.arg_types, vec![Type::I64]);

        assert_eq!(
            dec_cls.fields[0].access_flags,
            AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::TRANSIENT,
            "{label}: initializer-edited static field must preserve wire AccessFlags::TRANSIENT"
        );
        assert_eq!(dec_cls.fields[0].initial_value, Some(FieldValue::I32(77)));
    }

    // 2. Dynamic method (`AccessFlags::BRIDGE` + `FileFunctionKind::None`) rename & arity edit +
    //    matched dynamic field (`AccessFlags::TRANSIENT`) `initial_value` edit.
    let mut dyn_file = build_single_method_dynamic_file(
        Version::new(12, 0, 6, 0),
        StringPool::new(),
        vec![Bytecode::Returnundefined],
        MethodEntities::default(),
        0,
        3,
        Vec::new(),
    );
    let tf_sid = dyn_file.strings.get_or_intern("transientDynField");
    let g_sid = dyn_file.strings.get("L_GLOBAL;").unwrap();
    {
        let g_cls = dyn_file.classes.get_mut(&g_sid).unwrap();
        g_cls.methods[0].access_flags =
            AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::BRIDGE;
        g_cls.methods[0].function_kind = FileFunctionKind::None;
        g_cls.fields.push(Field {
            name: tf_sid,
            offset: 0,
            field_type: Type::I32,
            access_flags: AccessFlags::PUBLIC | AccessFlags::TRANSIENT,
            is_external: false,
            initial_value: Some(FieldValue::I32(5)),
            annotations: Annotations::default(),
        });
    }

    let mut dyn_lifted = lift_lossless(&dyn_file, &LiftOptions::default()).expect("lift dynamic");
    dyn_lifted.module.functions[0].name = dyn_lifted.module.sym.intern("renamedConciseMethod");
    let extra_param = ValueId::new(dyn_lifted.module.values.len() as u32);
    dyn_lifted.module.values.push(Value {
        def: ValueDef::Param(3),
        ty: Ty::Any,
    });
    dyn_lifted.module.functions[0].params.push(extra_param);
    let c123 = dyn_lifted
        .module
        .consts
        .intern(Const::Number(123.0f64.to_bits()));
    dyn_lifted.module.classes[0].fields[0].initial_value = Some(c123);
    assert!(verify_module(&dyn_lifted.module).is_ok());

    for (label, out_file) in [
        (
            "dynamic lower_lossless",
            lower_lossless(&dyn_lifted, dyn_file.version, LowerOptions::default())
                .expect("dynamic lower_lossless"),
        ),
        (
            "dynamic rewrite_lossless",
            rewrite_lossless(&dyn_lifted, &dyn_file, LowerOptions::default())
                .expect("dynamic rewrite_lossless"),
        ),
    ] {
        let out_m = &out_file.classes[&out_file.strings.get("L_GLOBAL;").unwrap()].methods[0];
        assert_eq!(out_m.arg_types, vec![Type::Tagged; 4], "{label}");

        let decoded = decode(&encode(&out_file).expect("encode")).expect("decode");
        let dec_g = &decoded.classes[&decoded.strings.get("L_GLOBAL;").unwrap()];
        let dec_m = &dec_g.methods[0];
        assert_eq!(
            decoded.strings.as_str(dec_m.name),
            Some("renamedConciseMethod")
        );
        assert_eq!(
            dec_m.access_flags,
            AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::BRIDGE,
            "{label}: renamed dynamic method must preserve wire AccessFlags::BRIDGE"
        );
        assert_eq!(
            dec_m.function_kind,
            FileFunctionKind::None,
            "{label}: renamed dynamic method must preserve FileFunctionKind::None"
        );
        assert_eq!(dec_m.body.as_ref().unwrap().num_args, 4, "{label}");
        assert_eq!(
            dec_g.fields[0].access_flags,
            AccessFlags::PUBLIC | AccessFlags::TRANSIENT,
            "{label}: initializer-edited dynamic field must preserve wire AccessFlags::TRANSIENT"
        );
        assert_eq!(dec_g.fields[0].initial_value, Some(FieldValue::I32(123)));
    }
}

/// Adding top-level standalone ESM declarations (or an unowned `ModuleRecordKind::Esm` record)
/// onto a merged dynamic `.abc` container that already carries class-owned `FieldValue::ModuleData`
/// fields (e.g. `Lapp/Entry;`, with no `L_ESModuleRecord;`) synthesizes `L_ESModuleRecord;`
/// (`ModuleData` + `ModuleRequestPhase`) across `lower_lossless`, `rewrite_lossless`, and
/// canonical `rewrite_file` while preserving the class-owned `ModuleData`.
#[test]
fn merged_dynamic_class_esm_preserves_synthesized_standalone_esm_across_rewrite_and_lower() {
    use erek_abc::model::{
        ES_MODULE_RECORD_DESCRIPTOR, MODULE_RECORD_IDX_FIELD, ModuleData,
        ModuleRecord as FileModuleRecord,
    };
    use erek_ir::{
        EsModule, ExportDecl, ModuleRecord as IrModuleRecord, ModuleRecordKind, ModuleRequest,
    };

    let mut strings = StringPool::new();
    let g_sid = strings.get_or_intern("L_GLOBAL;");
    let entry_cls_sid = strings.get_or_intern("Lapp/Entry;");
    let mr_field_sid = strings.get_or_intern(MODULE_RECORD_IDX_FIELD);
    let dep_entry_sid = strings.get_or_intern("./dep_entry");
    let entry_local_sid = strings.get_or_intern("entryVal");
    let entry_exp_sid = strings.get_or_intern("entryExport");
    let entry_fn_sid = strings.get_or_intern("func_main_0");

    let mut merged_mem = build_single_method_dynamic_file(
        Version::new(12, 0, 6, 0),
        strings,
        vec![Bytecode::Returnundefined],
        MethodEntities::default(),
        0,
        3,
        Vec::new(),
    );
    // Start `L_GLOBAL;` WITHOUT `AccessFlags::PUBLIC` so adding top-level standalone ESM
    // exercises `L_GLOBAL;` visibility promotion to `AccessFlags::PUBLIC` across
    // `lower_lossless`, `rewrite_lossless`, and canonical `rewrite_file`.
    merged_mem
        .classes
        .get_mut(&g_sid)
        .expect("L_GLOBAL; present")
        .access_flags = AccessFlags::empty();
    merged_mem.classes.insert(
        entry_cls_sid,
        Class {
            descriptor: entry_cls_sid,
            name: entry_cls_sid,
            access_flags: AccessFlags::PUBLIC,
            source_lang: FileSourceLang::EcmaScript,
            source_file: None,
            is_external: false,
            super_class: None,
            interfaces: Vec::new(),
            methods: vec![Method {
                name: entry_fn_sid,
                offset: 0,
                access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
                function_kind: FileFunctionKind::Function,
                source_lang: FileSourceLang::EcmaScript,
                is_external: false,
                return_type: Some(Type::Tagged),
                arg_types: vec![Type::Tagged; 3],
                body: Some(MethodBody {
                    num_vregs: 0,
                    num_args: 3,
                    code: MethodCode::Decoded(vec![Bytecode::Returnundefined]),
                    entities: MethodEntities::default(),
                    try_blocks: Vec::new(),
                    ic_size: Some(0),
                }),
                annotations: Annotations::default(),
                param_annotations: ParamAnnotations::default(),
                debug: None,
            }],
            fields: vec![Field {
                name: mr_field_sid,
                offset: 0,
                field_type: Type::U32,
                access_flags: AccessFlags::STATIC,
                is_external: false,
                initial_value: Some(FieldValue::ModuleData(ModuleData {
                    source_offset: 0,
                    requests: vec![dep_entry_sid],
                    records: vec![FileModuleRecord::LocalExport {
                        local_name: entry_local_sid,
                        export_name: entry_exp_sid,
                    }],
                })),
                annotations: Annotations::default(),
            }],
            annotations: Annotations::default(),
        },
    );
    let merged_base = decode(&encode(&merged_mem).expect("encode merged")).expect("decode merged");
    assert!(
        merged_base
            .strings
            .get(ES_MODULE_RECORD_DESCRIPTOR)
            .is_none(),
        "precondition: merged base has no standalone L_ESModuleRecord;"
    );
    assert!(
        !merged_base.classes[&merged_base.strings.get("L_GLOBAL;").unwrap()]
            .access_flags
            .contains(AccessFlags::PUBLIC),
        "precondition: merged base L_GLOBAL; must start without AccessFlags::PUBLIC"
    );

    // Sub-case A: Top-level `module.module_requests` (with lazy phase) + `module.exports`.
    {
        let mut lifted =
            lift_lossless(&merged_base, &LiftOptions::default()).expect("lift merged base");
        let eager_sym = lifted.module.sym.intern("./top_eager");
        let lazy_sym = lifted.module.sym.intern("./top_lazy");
        let loc_sym = lifted.module.sym.intern("topLocal");
        let exp_sym = lifted.module.sym.intern("topExport");
        lifted.module.module_requests = vec![
            ModuleRequest {
                specifier: eager_sym,
                lazy: false,
            },
            ModuleRequest {
                specifier: lazy_sym,
                lazy: true,
            },
        ];
        lifted.module.exports = vec![ExportDecl::Local {
            local_name: loc_sym,
            export_name: exp_sym,
        }];
        assert!(verify_module(&lifted.module).is_ok());

        for (label, out_file) in [
            (
                "top-level lower_lossless",
                lower_lossless(&lifted, merged_base.version, LowerOptions::default())
                    .expect("lower_lossless"),
            ),
            (
                "top-level rewrite_lossless",
                rewrite_lossless(&lifted, &merged_base, LowerOptions::default())
                    .expect("rewrite_lossless"),
            ),
            (
                "top-level rewrite_file",
                rewrite_file(&lifted.module, &merged_base, LowerOptions::default())
                    .expect("rewrite_file"),
            ),
        ] {
            let decoded = decode(&encode(&out_file).expect("encode")).expect("decode");
            assert!(
                decoded.classes[&decoded.strings.get("L_GLOBAL;").unwrap()]
                    .access_flags
                    .contains(AccessFlags::PUBLIC),
                "{label}: L_GLOBAL; must be promoted to AccessFlags::PUBLIC when standalone ESM is added"
            );
            let relifted = lift_file(&decoded).expect("relift merged + standalone ESM");
            assert!(verify_module(&relifted).is_ok(), "{label}");
            assert!(
                relifted
                    .classes
                    .iter()
                    .find(|c| c.role.is_global())
                    .expect("relifted global class")
                    .modifiers
                    .contains(Modifiers::PUBLIC),
                "{label}: relifted L_GLOBAL; must carry Modifiers::PUBLIC"
            );
            let dec_entry = &decoded.classes[&decoded.strings.get("Lapp/Entry;").unwrap()];
            let entry_md = dec_entry
                .fields
                .iter()
                .find_map(|f| match &f.initial_value {
                    Some(FieldValue::ModuleData(md)) => Some(md),
                    _ => None,
                })
                .expect("class-owned Lapp/Entry; ModuleData must survive");
            assert_eq!(entry_md.requests.len(), 1, "{label}");
            assert_eq!(
                decoded.strings.as_str(entry_md.requests[0]),
                Some("./dep_entry"),
                "{label}"
            );

            let rec_sid = decoded
                .strings
                .get(ES_MODULE_RECORD_DESCRIPTOR)
                .unwrap_or_else(|| panic!("{label}: standalone L_ESModuleRecord; must be emitted"));
            let dec_rec = &decoded.classes[&rec_sid];
            let top_md = dec_rec
                .fields
                .iter()
                .find_map(|f| match &f.initial_value {
                    Some(FieldValue::ModuleData(md)) => Some(md),
                    _ => None,
                })
                .unwrap_or_else(|| panic!("{label}: L_ESModuleRecord; must carry ModuleData"));
            let req_strs: Vec<&str> = top_md
                .requests
                .iter()
                .filter_map(|&s| decoded.strings.as_str(s))
                .collect();
            assert_eq!(req_strs, vec!["./top_eager", "./top_lazy"], "{label}");
            assert_eq!(top_md.records.len(), 1, "{label}");

            let top_phase = dec_rec
                .fields
                .iter()
                .find_map(|f| match &f.initial_value {
                    Some(FieldValue::ModuleRequestPhase(ph)) => Some(ph),
                    _ => None,
                })
                .unwrap_or_else(|| {
                    panic!(
                        "{label}: L_ESModuleRecord; must carry ModuleRequestPhase for lazy request"
                    )
                });
            assert_eq!(top_phase.flags, vec![0, 1], "{label}");
        }
    }

    // Sub-case B: Unowned `ModuleRecordKind::Esm` record (must NOT spuriously fail with
    // `ConflictingStandaloneEsm` when only class-owned `ModuleData` exists in `base_file`).
    {
        let mut lifted =
            lift_lossless(&merged_base, &LiftOptions::default()).expect("lift merged base");
        let rec_name = lifted.module.sym.intern("unowned_top_esm");
        let lazy_dep = lifted.module.sym.intern("./unowned_lazy_dep");
        let _ = lifted.module.add_module_record(IrModuleRecord {
            name: rec_name,
            owner_class: None,
            entry_func: Some(FuncId::new(0)),
            kind: ModuleRecordKind::Esm(EsModule {
                imports: Vec::new(),
                exports: vec![ExportDecl::Star {
                    module_request: lazy_dep,
                }],
                module_requests: vec![ModuleRequest {
                    specifier: lazy_dep,
                    lazy: true,
                }],
            }),
        });
        assert!(verify_module(&lifted.module).is_ok());

        for (label, out_file) in [
            (
                "unowned lower_lossless",
                lower_lossless(&lifted, merged_base.version, LowerOptions::default())
                    .expect("unowned lower_lossless"),
            ),
            (
                "unowned rewrite_lossless",
                rewrite_lossless(&lifted, &merged_base, LowerOptions::default())
                    .expect("unowned rewrite_lossless"),
            ),
            (
                "unowned rewrite_file",
                rewrite_file(&lifted.module, &merged_base, LowerOptions::default())
                    .expect("unowned rewrite_file"),
            ),
        ] {
            let decoded = decode(&encode(&out_file).expect("encode")).expect("decode");
            assert!(
                decoded.classes[&decoded.strings.get("L_GLOBAL;").unwrap()]
                    .access_flags
                    .contains(AccessFlags::PUBLIC),
                "{label}: L_GLOBAL; must be promoted to AccessFlags::PUBLIC for unowned standalone ESM"
            );
            let relifted = lift_file(&decoded).expect("relift unowned standalone ESM");
            assert!(verify_module(&relifted).is_ok(), "{label}");
            assert!(
                relifted
                    .classes
                    .iter()
                    .find(|c| c.role.is_global())
                    .expect("relifted global class")
                    .modifiers
                    .contains(Modifiers::PUBLIC),
                "{label}: relifted L_GLOBAL; must carry Modifiers::PUBLIC"
            );
            assert!(
                decoded.classes[&decoded.strings.get("Lapp/Entry;").unwrap()]
                    .fields
                    .iter()
                    .any(|f| matches!(f.initial_value, Some(FieldValue::ModuleData(_)))),
                "{label}: class-owned ModuleData must survive"
            );
            let rec_sid = decoded
                .strings
                .get(ES_MODULE_RECORD_DESCRIPTOR)
                .unwrap_or_else(|| panic!("{label}: standalone L_ESModuleRecord; must be emitted"));
            let dec_rec = &decoded.classes[&rec_sid];
            let top_md = dec_rec
                .fields
                .iter()
                .find_map(|f| match &f.initial_value {
                    Some(FieldValue::ModuleData(md)) => Some(md),
                    _ => None,
                })
                .expect("standalone ModuleData");
            assert_eq!(top_md.requests.len(), 1, "{label}");
            assert_eq!(
                decoded.strings.as_str(top_md.requests[0]),
                Some("./unowned_lazy_dep"),
                "{label}"
            );
            let top_phase = dec_rec
                .fields
                .iter()
                .find_map(|f| match &f.initial_value {
                    Some(FieldValue::ModuleRequestPhase(ph)) => Some(ph),
                    _ => None,
                })
                .expect("standalone ModuleRequestPhase");
            assert_eq!(top_phase.flags, vec![1], "{label}");
        }
    }
}

/// Dynamic `.abc` bodyless method representability & bodyless transition regression:
/// 1. Converting a formerly defined dynamic method (carrying bytecode, an IC slot annotation
///    `L_ESSlotNumberAnnotation;`, and PC-indexed `MethodDebugInfo`) into an external bodyless
///    declaration (`Modifiers::EXTERNAL` / `is_external = true`) clears `m.body`, updates
///    `m.is_external = true`, strips stale `_ESSlotNumberAnnotation`, and clears stale PC debug
///    tables identically across all four dynamic entrypoints (`lower_module`, `lower_lossless`,
///    `rewrite_lossless`, and canonical `rewrite_file`), round-tripping cleanly through
///    `encode -> decode -> lift_file -> verify_module` and `lift_lossless -> verify_module`.
/// 2. Transitioning a dynamic method to non-external `Modifiers::ABSTRACT` or `Modifiers::NATIVE`
///    (without `is_external` / `Modifiers::EXTERNAL`) deterministically returns
///    `Err(LowerError::UnsupportedInstruction { .. })` across all four dynamic entrypoints without
///    mutating `base_file`.
#[test]
fn defined_dynamic_method_becoming_bodyless_clears_stale_bytecode_debug_and_slot_annotation() {
    use erek_abc::model::{ColumnEntry, LineEntry, LocalVarInfo, MethodDebugInfo};

    let mut strings = StringPool::new();
    let g_sid = strings.get_or_intern("L_GLOBAL;");
    let slot_ann_sid = strings.get_or_intern("L_ESSlotNumberAnnotation;");
    let slot_elem_sid = strings.get_or_intern("SlotNumber");
    let keep_ann_sid = strings.get_or_intern("LUserKeepAnn;");
    let keep_elem_sid = strings.get_or_intern("tag");
    let sf_sid = strings.get_or_intern("entry.ts");
    let lv_name_sid = strings.get_or_intern("tmpVal");
    let any_sid = strings.get_or_intern("any");

    let mut mem_file = build_single_method_dynamic_file(
        Version::new(12, 0, 6, 0),
        strings,
        vec![
            Bytecode::Lda(Reg(0)),
            Bytecode::Add2(Imm(0), Reg(0)),
            Bytecode::Return,
        ],
        MethodEntities::default(),
        1,
        4,
        Vec::new(),
    );
    for ann_sid in [slot_ann_sid, keep_ann_sid] {
        mem_file.classes.insert(
            ann_sid,
            Class {
                descriptor: ann_sid,
                name: ann_sid,
                access_flags: AccessFlags::PUBLIC | AccessFlags::ANNOTATION,
                source_lang: FileSourceLang::EcmaScript,
                source_file: None,
                is_external: true,
                super_class: None,
                interfaces: Vec::new(),
                methods: Vec::new(),
                fields: Vec::new(),
                annotations: Annotations::default(),
            },
        );
    }
    {
        let m = &mut mem_file.classes.get_mut(&g_sid).unwrap().methods[0];
        if let Some(body) = &mut m.body {
            body.ic_size = Some(1);
        }
        m.annotations.compile_time = vec![
            FileAnnotation {
                class_descriptor: slot_ann_sid,
                elements: vec![AnnotationElem {
                    name: slot_elem_sid,
                    value: AnnotationValue::U32(1),
                }],
            },
            FileAnnotation {
                class_descriptor: keep_ann_sid,
                elements: vec![AnnotationElem {
                    name: keep_elem_sid,
                    value: AnnotationValue::U32(7),
                }],
            },
        ];
        m.debug = Some(MethodDebugInfo {
            source_file: Some(sf_sid),
            source_code: None,
            line_table: vec![
                LineEntry { index: 0, line: 10 },
                LineEntry { index: 1, line: 11 },
            ],
            column_table: vec![ColumnEntry {
                index: 1,
                column: 4,
            }],
            local_vars: vec![LocalVarInfo {
                name: lv_name_sid,
                type_name: any_sid,
                type_signature: any_sid,
                reg_number: 0,
                start: 0,
                end: 2,
            }],
            params: Vec::new(),
        });
    }
    let main_fn_sid = mem_file.strings.get("func_main_0").unwrap();
    let obs_name_sid = mem_file.strings.get_or_intern("observer");
    {
        mem_file
            .classes
            .get_mut(&g_sid)
            .unwrap()
            .methods
            .push(Method {
                name: obs_name_sid,
                offset: 0,
                access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
                function_kind: FileFunctionKind::Function,
                source_lang: FileSourceLang::EcmaScript,
                is_external: false,
                return_type: Some(Type::Tagged),
                arg_types: vec![Type::Tagged; 3],
                body: Some(MethodBody {
                    num_vregs: 0,
                    num_args: 3,
                    code: MethodCode::Decoded(vec![Bytecode::Returnundefined]),
                    entities: MethodEntities::default(),
                    try_blocks: Vec::new(),
                    ic_size: Some(0),
                }),
                annotations: Annotations {
                    compile_time: vec![FileAnnotation {
                        class_descriptor: keep_ann_sid,
                        elements: vec![AnnotationElem {
                            name: keep_elem_sid,
                            value: AnnotationValue::Method {
                                name: main_fn_sid,
                                method: Some(MethodIdx(0)),
                                offset: 0,
                            },
                        }],
                    }],
                    ..Annotations::default()
                },
                param_annotations: ParamAnnotations::default(),
                debug: None,
            });
    }
    fn find_main(f: &File) -> &Method {
        let g = &f.classes[&f.strings.get("L_GLOBAL;").unwrap()];
        g.methods
            .iter()
            .find(|m| f.strings.as_str(m.name) == Some("func_main_0"))
            .expect("func_main_0 present")
    }
    let base_file = decode(&encode(&mem_file).expect("encode seed")).expect("decode seed");
    {
        let base_m = find_main(&base_file);
        assert!(base_m.body.is_some());
        assert!(!base_m.debug.as_ref().unwrap().line_table.is_empty());
        assert!(base_m.annotations.compile_time.iter().any(|a| {
            base_file.strings.as_str(a.class_descriptor) == Some("L_ESSlotNumberAnnotation;")
        }));
    }
    let base_snapshot_bytes = encode(&base_file).expect("encode snapshot");

    // 1. Valid dynamic external bodyless transitions (`Modifiers::EXTERNAL` and `is_external = true`)
    //    succeed identically across all 4 dynamic entrypoints and round-trip cleanly.
    for (ext_label, set_mod_ext, set_flag_ext) in [
        ("Modifiers::EXTERNAL", true, false),
        ("is_external = true", false, true),
        ("Modifiers::EXTERNAL + is_external", true, true),
    ] {
        let mut lifted = lift_lossless(&base_file, &LiftOptions::default()).expect("lift seed");
        {
            let main_fi = lifted
                .module
                .functions
                .iter()
                .position(|f| lifted.module.sym.as_str(f.name) == Some("func_main_0"))
                .expect("lifted func_main_0");
            let fd = &mut lifted.module.functions[main_fi];
            fd.blocks.clear();
            fd.try_regions.clear();
            if set_mod_ext {
                fd.modifiers |= Modifiers::EXTERNAL;
            }
            if set_flag_ext {
                fd.is_external = true;
            }
            if let Some(dbg) = &mut fd.debug {
                dbg.line_table.clear();
                dbg.column_table.clear();
                dbg.local_names.clear();
            }
        }
        assert!(verify_module(&lifted.module).is_ok());

        let lowered_canon = lower_module(&lifted.module, base_file.version).expect("lower_module");
        let lowered_ll = lower_lossless(&lifted, base_file.version, LowerOptions::default())
            .expect("lower_lossless");
        let rewritten_ll = rewrite_lossless(&lifted, &base_file, LowerOptions::default())
            .expect("rewrite_lossless");
        let canonical_rw = rewrite_file(&lifted.module, &base_file, LowerOptions::default())
            .expect("rewrite_file");
        assert_eq!(
            encode(&base_file).expect("encode base"),
            base_snapshot_bytes
        );

        let lw_mem_m = find_main(&lowered_ll);

        for (path_label, out_file) in [
            ("lower_module", &lowered_canon),
            ("lower_lossless", &lowered_ll),
            ("rewrite_lossless", &rewritten_ll),
            ("rewrite_file", &canonical_rw),
        ] {
            let mem_m = find_main(out_file);
            assert!(
                mem_m.body.is_none(),
                "{ext_label} ({path_label}): stale MethodBody must be cleared"
            );
            assert!(
                mem_m.is_external,
                "{ext_label} ({path_label}): Method::is_external must be true"
            );
            assert_eq!(
                mem_m
                    .debug
                    .as_ref()
                    .map(|d| (&d.line_table, &d.column_table, &d.local_vars)),
                lw_mem_m
                    .debug
                    .as_ref()
                    .map(|d| (&d.line_table, &d.column_table, &d.local_vars)),
                "{ext_label} ({path_label}): in-memory debug tables must match lower_lossless"
            );
            if let Some(dbg) = &mem_m.debug {
                assert!(
                    dbg.line_table.is_empty()
                        && dbg.column_table.is_empty()
                        && dbg.local_vars.is_empty(),
                    "{ext_label} ({path_label}): stale PC debug entries must be cleared"
                );
            }
            let has_slot_in_mem = [
                &mem_m.annotations.compile_time,
                &mem_m.annotations.runtime,
                &mem_m.annotations.compile_time_type,
                &mem_m.annotations.runtime_type,
            ]
            .into_iter()
            .flatten()
            .any(|a| {
                out_file.strings.as_str(a.class_descriptor) == Some("L_ESSlotNumberAnnotation;")
            });
            assert!(
                !has_slot_in_mem,
                "{ext_label} ({path_label}): stale _ESSlotNumberAnnotation must be stripped"
            );

            // Both in-memory `out_file` (carrying `Method::is_external == true`) and wire
            // `decode(&encode(out_file))` (where `func_main_0` encodes as a `ForeignMethodItem`
            // referenced by `observer`'s compile-time annotation) must round-trip cleanly
            // through `lift_file -> verify_module` and `lift_lossless -> verify_module`.
            let mem_relifted = lift_file(out_file)
                .unwrap_or_else(|e| panic!("{ext_label} ({path_label}): in-mem lift_file: {e:?}"));
            assert!(verify_module(&mem_relifted).is_ok());
            assert!(
                mem_relifted
                    .functions
                    .iter()
                    .find(|f| mem_relifted.sym.as_str(f.name) == Some("func_main_0"))
                    .is_some_and(|f| f.is_external && f.blocks.is_empty())
            );
            let mem_relifted_ll =
                lift_lossless(out_file, &LiftOptions::default()).unwrap_or_else(|e| {
                    panic!("{ext_label} ({path_label}): in-mem lift_lossless: {e:?}")
                });
            assert!(verify_module(&mem_relifted_ll.module).is_ok());

            let decoded = decode(&encode(out_file).expect("encode")).expect("decode");
            let dec_g = &decoded.classes[&decoded.strings.get("L_GLOBAL;").unwrap()];
            assert!(
                dec_g
                    .methods
                    .iter()
                    .all(|m| decoded.strings.as_str(m.name) != Some("func_main_0")),
                "{ext_label} ({path_label}): externalized dynamic method must encode as ForeignMethodItem"
            );
            let dec_obs = dec_g
                .methods
                .iter()
                .find(|m| decoded.strings.as_str(m.name) == Some("observer"))
                .expect("observer present");
            let obs_ann_val = &dec_obs.annotations.compile_time[0].elements[0].value;
            assert!(
                matches!(
                    obs_ann_val,
                    AnnotationValue::Method {
                        name: sid,
                        method: None,
                        offset,
                    } if decoded.strings.as_str(*sid) == Some("func_main_0") && *offset > 0
                ),
                "{ext_label} ({path_label}): observer annotation must resolve externalized func_main_0 as ForeignMethodItem, got {obs_ann_val:?}"
            );

            let relifted = lift_file(&decoded)
                .unwrap_or_else(|e| panic!("{ext_label} ({path_label}): lift_file failed: {e:?}"));
            assert!(
                verify_module(&relifted).is_ok(),
                "{ext_label} ({path_label}): verify_module after lift_file"
            );

            let relifted_ll =
                lift_lossless(&decoded, &LiftOptions::default()).unwrap_or_else(|e| {
                    panic!("{ext_label} ({path_label}): lift_lossless failed: {e:?}")
                });
            assert!(
                verify_module(&relifted_ll.module).is_ok(),
                "{ext_label} ({path_label}): verify_module after lift_lossless"
            );

            // Dynamic reverse transition (external -> defined) on `out_file`:
            let mut rev_dyn = mem_relifted_ll;
            let rev_main_fi = rev_dyn
                .module
                .functions
                .iter()
                .position(|f| rev_dyn.module.sym.as_str(f.name) == Some("func_main_0"))
                .expect("func_main_0");
            {
                let mut new_params = Vec::with_capacity(3);
                for pi in 0..3u16 {
                    let vid = ValueId::new(rev_dyn.module.values.len() as u32);
                    rev_dyn.module.values.push(Value {
                        def: ValueDef::Param(pi),
                        ty: Ty::Any,
                    });
                    new_params.push(vid);
                }
                let bb = erek_ir::BlockId::new(rev_dyn.module.blocks.len() as u32);
                let ret_iid = InstId::new(rev_dyn.module.insts.len() as u32);
                rev_dyn.module.insts.push(Inst {
                    op: Op::Return { value: None },
                    result: None,
                    block: bb,
                    loc: None,
                });
                rev_dyn.module.blocks.push(Block {
                    insts: vec![ret_iid],
                    ..Block::default()
                });
                let fd = &mut rev_dyn.module.functions[rev_main_fi];
                fd.is_external = false;
                fd.modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
                fd.params = new_params;
                fd.blocks = vec![bb];
            }
            assert!(verify_module(&rev_dyn.module).is_ok());
            for (rev_label, rev_out) in [
                (
                    "reverse rewrite_file",
                    rewrite_file(&rev_dyn.module, out_file, LowerOptions::default())
                        .expect("reverse dynamic rewrite_file"),
                ),
                (
                    "reverse rewrite_lossless",
                    rewrite_lossless(&rev_dyn, out_file, LowerOptions::default())
                        .expect("reverse dynamic rewrite_lossless"),
                ),
            ] {
                let rev_dec =
                    decode(&encode(&rev_out).expect("encode rev dyn")).expect("decode rev dyn");
                let rev_lifted = lift_file(&rev_dec).unwrap_or_else(|e| {
                    panic!("{ext_label} ({path_label} -> {rev_label}): lift_file failed: {e:?}")
                });
                assert!(verify_module(&rev_lifted).is_ok());
                let rev_main = rev_lifted
                    .functions
                    .iter()
                    .find(|f| rev_lifted.sym.as_str(f.name) == Some("func_main_0"))
                    .expect("restored defined func_main_0");
                assert!(!rev_main.is_external && !rev_main.blocks.is_empty());
            }
        }
    }

    // 2. Non-external `Modifiers::ABSTRACT` / `Modifiers::NATIVE` bodyless declarations on dynamic
    //    `.abc` are unrepresentable (`access_flags[8..15]` is reserved for `FunctionKind`) and
    //    deterministically fail pre-flight across all 4 dynamic entrypoints without mutating `base_file`.
    for (bad_label, bad_mod) in [
        ("Modifiers::ABSTRACT", Modifiers::ABSTRACT),
        ("Modifiers::NATIVE", Modifiers::NATIVE),
    ] {
        let mut lifted = lift_lossless(&base_file, &LiftOptions::default()).expect("lift seed");
        let main_fi = lifted
            .module
            .functions
            .iter()
            .position(|f| lifted.module.sym.as_str(f.name) == Some("func_main_0"))
            .expect("lifted func_main_0");
        {
            let fd = &mut lifted.module.functions[main_fi];
            fd.blocks.clear();
            fd.try_regions.clear();
            fd.modifiers |= bad_mod;
            if let Some(dbg) = &mut fd.debug {
                dbg.line_table.clear();
                dbg.column_table.clear();
                dbg.local_names.clear();
            }
        }
        assert!(verify_module(&lifted.module).is_ok());
        let expected_fid = FuncId::new(main_fi as u32);

        for (entry_label, res) in [
            (
                "lower_module",
                lower_module(&lifted.module, base_file.version),
            ),
            (
                "lower_lossless",
                lower_lossless(&lifted, base_file.version, LowerOptions::default()),
            ),
            (
                "rewrite_lossless",
                rewrite_lossless(&lifted, &base_file, LowerOptions::default()),
            ),
            (
                "rewrite_lossless_owned",
                erek_abc_ir::rewrite_lossless_owned(
                    &lifted,
                    base_file.clone(),
                    LowerOptions::default(),
                ),
            ),
            (
                "rewrite_file",
                rewrite_file(&lifted.module, &base_file, LowerOptions::default()),
            ),
            (
                "rewrite_file_owned",
                erek_abc_ir::rewrite_file_owned(
                    &lifted.module,
                    base_file.clone(),
                    LowerOptions::default(),
                ),
            ),
        ] {
            assert!(
                matches!(
                    res,
                    Err(LowerError::UnsupportedInstruction { func, .. }) if func == expected_fid
                ),
                "{bad_label} ({entry_label}): expected UnsupportedInstruction({expected_fid:?}), got {res:?}"
            );
        }
        assert_eq!(
            encode(&base_file).expect("encode base"),
            base_snapshot_bytes,
            "{bad_label}: pre-flight rejection must not mutate base_file"
        );
    }

    // 3. Non-bodyless empty-blocks function (`blocks.is_empty() && !is_bodyless()`) returns
    //    `Err(LowerError::EmptyFunction)` in `lower_module`, `lower_lossless`, and `rewrite_lossless`.
    {
        let mut empty_lifted = lift_lossless(&base_file, &LiftOptions::default()).expect("lift");
        let main_fi = empty_lifted
            .module
            .functions
            .iter()
            .position(|f| empty_lifted.module.sym.as_str(f.name) == Some("func_main_0"))
            .expect("func_main_0");
        empty_lifted.module.functions[main_fi].blocks.clear();
        empty_lifted.module.functions[main_fi].try_regions.clear();
        let expected_fid = FuncId::new(main_fi as u32);
        for (entry_label, res) in [
            (
                "lower_module",
                lower_module(&empty_lifted.module, base_file.version),
            ),
            (
                "lower_lossless",
                lower_lossless(&empty_lifted, base_file.version, LowerOptions::default()),
            ),
            (
                "rewrite_lossless",
                rewrite_lossless(&empty_lifted, &base_file, LowerOptions::default()),
            ),
        ] {
            assert!(
                matches!(res, Err(LowerError::EmptyFunction(fid)) if fid == expected_fid),
                "dynamic empty non-bodyless ({entry_label}): expected EmptyFunction({expected_fid:?}), got {res:?}"
            );
        }
    }
}

/// Companion `Dialect::StaticArkTS` (`0.1.0.7`) bodyless-transition round-trip regression:
/// transitioning a defined static method (carrying bytecode and PC-indexed `MethodDebugInfo`) to:
/// (a) `Modifiers::ABSTRACT` (on an abstract class),
/// (b) `Modifiers::NATIVE`, or
/// (c) `Modifiers::EXTERNAL` / `is_external = true`
/// succeeds across all four static entrypoints (`lower_module`, `lower_lossless`,
/// `rewrite_lossless`, and canonical `rewrite_file`) and round-trips cleanly through
/// `encode -> decode -> lift_file -> verify_module` and `lift_lossless -> verify_module`.
#[test]
fn defined_static_method_becoming_bodyless_roundtrips_across_all_four_entrypoints() {
    use erek_abc::static_builder::{StaticDebugLocalDef, StaticMethodDebugDef};

    let mut sb = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let worker_cls = sb.add_class("Lcom/example/StaticWorker;", AccessFlags::PUBLIC);
    let p_i32_to_i32 = sb.add_proto(StaticType::I32, &[StaticType::I32]);
    let p_void_to_void = sb.add_proto(StaticType::Void, &[]);

    let m_compute = sb.add_method(worker_cls, "compute", p_i32_to_i32, AccessFlags::PUBLIC);
    sb.method_set_body(m_compute, 0, 2, &[S::Lda(Reg(1)), S::Return])
        .expect("set compute body");
    let sf_sid = sb.intern_string("StaticWorker.ets");
    let p_name_sid = sb.intern_string("input");
    let i32_name_sid = sb.intern_string("i32");
    sb.method_set_debug_info(
        m_compute,
        StaticMethodDebugDef {
            line_start: 20,
            source_file: Some(sf_sid),
            source_code: None,
            param_names: vec![p_name_sid],
            lines: vec![(1, 21)],
            columns: vec![(1, 8)],
            locals: vec![StaticDebugLocalDef {
                reg: 1,
                name: p_name_sid,
                type_name: i32_name_sid,
                type_signature: None,
                start_insn: 0,
                end_insn: 2,
            }],
        },
    );

    let m_keep = sb.add_method(
        worker_cls,
        "keepAlive",
        p_void_to_void,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    sb.method_set_body(m_keep, 0, 0, &[S::ReturnVoid])
        .expect("set keepAlive body");

    let base_file = decode(&sb.finalize().expect("finalize static seed")).expect("decode static");
    {
        let base_cls =
            &base_file.classes[&base_file.strings.get("Lcom/example/StaticWorker;").unwrap()];
        let base_compute = base_cls
            .methods
            .iter()
            .find(|m| base_file.strings.as_str(m.name) == Some("compute"))
            .expect("compute present");
        assert!(base_compute.body.is_some());
        assert!(!base_compute.debug.as_ref().unwrap().line_table.is_empty());
    }

    for (case_label, extra_mod, set_flag_ext, make_cls_abstract, expect_ext) in [
        (
            "Modifiers::ABSTRACT",
            Modifiers::ABSTRACT,
            false,
            true,
            false,
        ),
        ("Modifiers::NATIVE", Modifiers::NATIVE, false, false, false),
        (
            "Modifiers::EXTERNAL",
            Modifiers::EXTERNAL,
            false,
            false,
            true,
        ),
        (
            "Modifiers::EXTERNAL + is_external",
            Modifiers::EXTERNAL,
            true,
            false,
            true,
        ),
    ] {
        let mut lifted =
            lift_lossless(&base_file, &LiftOptions::default()).expect("lift static seed");
        let worker_ci = lifted
            .module
            .classes
            .iter()
            .position(|c| {
                lifted.module.sym.as_str(c.descriptor) == Some("Lcom/example/StaticWorker;")
            })
            .expect("lifted StaticWorker");
        if make_cls_abstract {
            lifted.module.classes[worker_ci].modifiers |= Modifiers::ABSTRACT;
        }
        let compute_fi = lifted
            .module
            .functions
            .iter()
            .position(|f| lifted.module.sym.as_str(f.name) == Some("compute"))
            .expect("lifted compute");
        {
            let fd = &mut lifted.module.functions[compute_fi];
            fd.blocks.clear();
            fd.try_regions.clear();
            fd.modifiers |= extra_mod;
            if set_flag_ext {
                fd.is_external = true;
            }
            if let Some(dbg) = &mut fd.debug {
                dbg.line_table.clear();
                dbg.column_table.clear();
                dbg.local_names.clear();
            }
        }
        assert!(verify_module(&lifted.module).is_ok(), "{case_label}");

        let lowered_canon =
            lower_module(&lifted.module, base_file.version).expect("static lower_module");
        let lowered_ll = lower_lossless(&lifted, base_file.version, LowerOptions::default())
            .expect("static lower_lossless");
        let rewritten_ll = rewrite_lossless(&lifted, &base_file, LowerOptions::default())
            .expect("static rewrite_lossless");
        let canonical_rw = rewrite_file(&lifted.module, &base_file, LowerOptions::default())
            .expect("static rewrite_file");

        for (path_label, out_file) in [
            ("lower_module", &lowered_canon),
            ("lower_lossless", &lowered_ll),
            ("rewrite_lossless", &rewritten_ll),
            ("rewrite_file", &canonical_rw),
        ] {
            let mem_cls =
                &out_file.classes[&out_file.strings.get("Lcom/example/StaticWorker;").unwrap()];
            assert_eq!(
                mem_cls.access_flags.contains(AccessFlags::ABSTRACT),
                make_cls_abstract,
                "{case_label} ({path_label}): class AccessFlags::ABSTRACT mismatch"
            );
            let mem_m = mem_cls
                .methods
                .iter()
                .find(|m| out_file.strings.as_str(m.name) == Some("compute"))
                .expect("compute in out_file");
            assert!(
                mem_m.body.is_none(),
                "{case_label} ({path_label}): stale MethodBody must be cleared"
            );
            assert_eq!(
                mem_m.is_external, expect_ext,
                "{case_label} ({path_label}): Method::is_external mismatch"
            );
            if let Some(dbg) = &mem_m.debug {
                assert!(
                    dbg.line_table.is_empty()
                        && dbg.column_table.is_empty()
                        && dbg.local_vars.is_empty(),
                    "{case_label} ({path_label}): stale PC debug entries must be cleared"
                );
            }

            let decoded =
                decode(&encode(out_file).expect("encode static out_file")).expect("decode static");
            let dec_cls =
                &decoded.classes[&decoded.strings.get("Lcom/example/StaticWorker;").unwrap()];
            let dec_m = dec_cls
                .methods
                .iter()
                .find(|m| decoded.strings.as_str(m.name) == Some("compute"))
                .expect("decoded compute");
            assert!(dec_m.body.is_none(), "{case_label} ({path_label})");
            assert_eq!(dec_m.is_external, expect_ext, "{case_label} ({path_label})");

            let relifted = lift_file(&decoded).unwrap_or_else(|e| {
                panic!("{case_label} ({path_label}): static lift_file failed: {e:?}")
            });
            assert!(
                verify_module(&relifted).is_ok(),
                "{case_label} ({path_label}): verify_module after static lift_file"
            );
            let relifted_cls = relifted
                .classes
                .iter()
                .find(|c| relifted.sym.as_str(c.descriptor) == Some("Lcom/example/StaticWorker;"))
                .expect("relifted StaticWorker");
            assert_eq!(
                relifted_cls.modifiers.contains(Modifiers::ABSTRACT),
                make_cls_abstract,
                "{case_label} ({path_label}): relifted class Modifiers::ABSTRACT"
            );
            let relifted_compute = relifted
                .functions
                .iter()
                .find(|f| relifted.sym.as_str(f.name) == Some("compute"))
                .expect("relifted compute");
            assert!(relifted_compute.blocks.is_empty() && relifted_compute.is_bodyless());
            assert_eq!(relifted_compute.is_external, expect_ext);
            assert!(
                relifted_compute.modifiers.contains(extra_mod),
                "{case_label} ({path_label}): relifted compute modifiers {:?} missing {extra_mod:?}",
                relifted_compute.modifiers
            );

            let relifted_ll =
                lift_lossless(&decoded, &LiftOptions::default()).unwrap_or_else(|e| {
                    panic!("{case_label} ({path_label}): static lift_lossless failed: {e:?}")
                });
            assert!(
                verify_module(&relifted_ll.module).is_ok(),
                "{case_label} ({path_label}): verify_module after static lift_lossless"
            );
            let relifted_ll_compute = relifted_ll
                .module
                .functions
                .iter()
                .find(|f| relifted_ll.module.sym.as_str(f.name) == Some("compute"))
                .expect("relifted_lossless compute");
            assert!(relifted_ll_compute.blocks.is_empty() && relifted_ll_compute.is_bodyless());
            assert_eq!(relifted_ll_compute.is_external, expect_ext);
            assert!(relifted_ll_compute.modifiers.contains(extra_mod));

            // Reverse transition (bodyless -> defined): give `compute` a body and clear bodyless
            // modifiers / `is_external` across `rewrite_file` and `rewrite_lossless`, verifying
            // headers (`m.is_external = false`, stripped `ABSTRACT`/`NATIVE`) sync back cleanly!
            let mut rev_ll = relifted_ll;
            let rev_ci = rev_ll
                .module
                .classes
                .iter()
                .position(|c| {
                    rev_ll.module.sym.as_str(c.descriptor) == Some("Lcom/example/StaticWorker;")
                })
                .expect("StaticWorker");
            rev_ll.module.classes[rev_ci].modifiers = Modifiers::PUBLIC;
            let rev_fi = rev_ll
                .module
                .functions
                .iter()
                .position(|f| rev_ll.module.sym.as_str(f.name) == Some("compute"))
                .expect("compute");
            {
                let x_val = rev_ll.module.functions[rev_fi].params[1];
                let bb = erek_ir::BlockId::new(rev_ll.module.blocks.len() as u32);
                let ret_iid = InstId::new(rev_ll.module.insts.len() as u32);
                rev_ll.module.insts.push(Inst {
                    op: Op::Return { value: Some(x_val) },
                    result: None,
                    block: bb,
                    loc: None,
                });
                rev_ll.module.blocks.push(Block {
                    insts: vec![ret_iid],
                    ..Block::default()
                });
                let fd = &mut rev_ll.module.functions[rev_fi];
                fd.is_external = false;
                fd.modifiers = Modifiers::PUBLIC;
                fd.blocks = vec![bb];
            }
            assert!(verify_module(&rev_ll.module).is_ok());

            for (rev_label, rev_out) in [
                (
                    "reverse rewrite_file",
                    rewrite_file(&rev_ll.module, &decoded, LowerOptions::default())
                        .expect("reverse static rewrite_file"),
                ),
                (
                    "reverse rewrite_lossless",
                    rewrite_lossless(&rev_ll, &decoded, LowerOptions::default())
                        .expect("reverse static rewrite_lossless"),
                ),
            ] {
                let rev_dec = decode(&encode(&rev_out).expect("encode rev")).expect("decode rev");
                let rev_relifted = lift_file(&rev_dec).unwrap_or_else(|e| {
                    panic!("{case_label} ({path_label} -> {rev_label}): lift_file failed: {e:?}")
                });
                assert!(verify_module(&rev_relifted).is_ok());
                let rev_compute = rev_relifted
                    .functions
                    .iter()
                    .find(|f| rev_relifted.sym.as_str(f.name) == Some("compute"))
                    .expect("defined compute");
                assert!(
                    !rev_compute.is_external
                        && !rev_compute.is_bodyless()
                        && !rev_compute.blocks.is_empty(),
                    "{case_label} ({path_label} -> {rev_label}): compute must round-trip back to defined"
                );
            }
        }
    }
}

/// Clearing `is_external` and bodyless modifiers (`EXTERNAL | ABSTRACT | NATIVE`) on an originally
/// bodyless static (`Ext.extFn` on an external class `Ext`, or `ABSTRACT` / `NATIVE` declarations)
/// or dynamic (`is_external: true`) method while leaving `blocks` empty deterministically returns
/// `Err(LowerError::EmptyFunction(fid))` across all six entrypoints (`lower_module`,
/// `lower_lossless`, `rewrite_lossless`, `rewrite_lossless_owned`, `rewrite_file`,
/// `rewrite_file_owned`) without mutating `base_file`.
#[test]
fn stripping_bodyless_flags_without_adding_blocks_returns_empty_function_across_all_entrypoints() {
    // 1. Static `Ext.extFn` on an external class `Ext` (`Modifiers::EXTERNAL` retained on `Ext`).
    let mut sb_ext = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let p_void = sb_ext.add_proto(StaticType::Void, &[]);
    let ext_cls = sb_ext.add_external_class("Lcom/example/Ext;");
    let _ext_m = sb_ext.add_external_method(
        ext_cls,
        "extFn",
        p_void,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    let g_cls = sb_ext.add_class("LETSGLOBAL;", AccessFlags::PUBLIC);
    let g_main = sb_ext.add_method(
        g_cls,
        "main",
        p_void,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    sb_ext
        .method_set_body(g_main, 0, 0, &[S::ReturnVoid])
        .expect("set main body");
    let st_ext_base = decode(&sb_ext.finalize().expect("finalize")).expect("decode");
    let st_ext_snapshot = encode(&st_ext_base).expect("encode snapshot");

    {
        let mut lifted = lift_lossless(&st_ext_base, &LiftOptions::default()).expect("lift");
        let ext_ci = lifted
            .module
            .classes
            .iter()
            .position(|c| lifted.module.sym.as_str(c.descriptor) == Some("Lcom/example/Ext;"))
            .expect("Ext class");
        assert!(
            lifted.module.classes[ext_ci]
                .modifiers
                .contains(Modifiers::EXTERNAL)
        );
        let ext_fi = lifted
            .module
            .functions
            .iter()
            .position(|f| lifted.module.sym.as_str(f.name) == Some("extFn"))
            .expect("extFn");
        assert!(lifted.module.functions[ext_fi].is_external);
        lifted.module.functions[ext_fi].is_external = false;
        lifted.module.functions[ext_fi].modifiers = lifted.module.functions[ext_fi]
            .modifiers
            .without(Modifiers::EXTERNAL | Modifiers::ABSTRACT | Modifiers::NATIVE);
        assert!(lifted.module.functions[ext_fi].blocks.is_empty());
        assert!(!lifted.module.functions[ext_fi].is_bodyless());
        // `Ext` still carries `Modifiers::EXTERNAL`!
        assert!(
            lifted.module.classes[ext_ci]
                .modifiers
                .contains(Modifiers::EXTERNAL)
        );

        let expected_fid = FuncId::new(ext_fi as u32);
        for (entry_label, res) in [
            (
                "static Ext.extFn lower_module",
                lower_module(&lifted.module, st_ext_base.version),
            ),
            (
                "static Ext.extFn lower_lossless",
                lower_lossless(&lifted, st_ext_base.version, LowerOptions::default()),
            ),
            (
                "static Ext.extFn rewrite_lossless",
                rewrite_lossless(&lifted, &st_ext_base, LowerOptions::default()),
            ),
            (
                "static Ext.extFn rewrite_lossless_owned",
                erek_abc_ir::rewrite_lossless_owned(
                    &lifted,
                    st_ext_base.clone(),
                    LowerOptions::default(),
                ),
            ),
            (
                "static Ext.extFn rewrite_file",
                rewrite_file(&lifted.module, &st_ext_base, LowerOptions::default()),
            ),
            (
                "static Ext.extFn rewrite_file_owned",
                erek_abc_ir::rewrite_file_owned(
                    &lifted.module,
                    st_ext_base.clone(),
                    LowerOptions::default(),
                ),
            ),
        ] {
            assert!(
                matches!(res, Err(LowerError::EmptyFunction(fid)) if fid == expected_fid),
                "{entry_label}: expected EmptyFunction({expected_fid:?}), got {res:?}"
            );
        }
        assert_eq!(encode(&st_ext_base).expect("encode base"), st_ext_snapshot);
    }

    // 2. Static `ABSTRACT` and `NATIVE` methods stripped of bodyless modifiers with empty blocks.
    let mut sb_decl = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let p_void = sb_decl.add_proto(StaticType::Void, &[]);
    let decl_cls = sb_decl.add_class(
        "Lcom/example/DeclHost;",
        AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
    );
    let _m_abs = sb_decl.add_method(
        decl_cls,
        "absOp",
        p_void,
        AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
    );
    let _m_nat = sb_decl.add_method(
        decl_cls,
        "natOp",
        p_void,
        AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::NATIVE,
    );
    let st_decl_base = decode(&sb_decl.finalize().expect("finalize")).expect("decode");
    let st_decl_snapshot = encode(&st_decl_base).expect("encode snapshot");

    for target_name in ["absOp", "natOp"] {
        let mut lifted = lift_lossless(&st_decl_base, &LiftOptions::default()).expect("lift");
        let target_fi = lifted
            .module
            .functions
            .iter()
            .position(|f| lifted.module.sym.as_str(f.name) == Some(target_name))
            .expect(target_name);
        lifted.module.functions[target_fi].is_external = false;
        lifted.module.functions[target_fi].modifiers = lifted.module.functions[target_fi]
            .modifiers
            .without(Modifiers::EXTERNAL | Modifiers::ABSTRACT | Modifiers::NATIVE);
        assert!(lifted.module.functions[target_fi].blocks.is_empty());
        assert!(!lifted.module.functions[target_fi].is_bodyless());

        let expected_fid = FuncId::new(target_fi as u32);
        for (entry_label, res) in [
            (
                "lower_module",
                lower_module(&lifted.module, st_decl_base.version),
            ),
            (
                "lower_lossless",
                lower_lossless(&lifted, st_decl_base.version, LowerOptions::default()),
            ),
            (
                "rewrite_lossless",
                rewrite_lossless(&lifted, &st_decl_base, LowerOptions::default()),
            ),
            (
                "rewrite_lossless_owned",
                erek_abc_ir::rewrite_lossless_owned(
                    &lifted,
                    st_decl_base.clone(),
                    LowerOptions::default(),
                ),
            ),
            (
                "rewrite_file",
                rewrite_file(&lifted.module, &st_decl_base, LowerOptions::default()),
            ),
            (
                "rewrite_file_owned",
                erek_abc_ir::rewrite_file_owned(
                    &lifted.module,
                    st_decl_base.clone(),
                    LowerOptions::default(),
                ),
            ),
        ] {
            assert!(
                matches!(res, Err(LowerError::EmptyFunction(fid)) if fid == expected_fid),
                "static {target_name} ({entry_label}): expected EmptyFunction({expected_fid:?}), got {res:?}"
            );
        }
        assert_eq!(
            encode(&st_decl_base).expect("encode base"),
            st_decl_snapshot
        );
    }

    // 3. Dynamic external method stripped of `is_external` and `Modifiers::EXTERNAL` with empty blocks.
    let mut dyn_ext_base = build_single_method_dynamic_file(
        Version::new(12, 0, 6, 0),
        StringPool::new(),
        vec![Bytecode::Returnundefined],
        MethodEntities::default(),
        0,
        3,
        Vec::new(),
    );
    let ext_dyn_sid = dyn_ext_base.strings.get_or_intern("extDynFn");
    let g_sid = dyn_ext_base.strings.get("L_GLOBAL;").unwrap();
    dyn_ext_base
        .classes
        .get_mut(&g_sid)
        .unwrap()
        .methods
        .push(Method {
            name: ext_dyn_sid,
            offset: 0,
            access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
            function_kind: FileFunctionKind::Function,
            source_lang: FileSourceLang::EcmaScript,
            is_external: true,
            return_type: Some(Type::Tagged),
            arg_types: vec![Type::Tagged; 3],
            body: None,
            annotations: Annotations::default(),
            param_annotations: ParamAnnotations::default(),
            debug: None,
        });
    let dyn_ext_snapshot = encode(&dyn_ext_base).expect("encode dyn snapshot");

    {
        let mut lifted = lift_lossless(&dyn_ext_base, &LiftOptions::default()).expect("lift dyn");
        let ext_fi = lifted
            .module
            .functions
            .iter()
            .position(|f| lifted.module.sym.as_str(f.name) == Some("extDynFn"))
            .expect("extDynFn");
        assert!(lifted.module.functions[ext_fi].is_external);
        lifted.module.functions[ext_fi].is_external = false;
        lifted.module.functions[ext_fi].modifiers = lifted.module.functions[ext_fi]
            .modifiers
            .without(Modifiers::EXTERNAL | Modifiers::ABSTRACT | Modifiers::NATIVE);
        assert!(lifted.module.functions[ext_fi].blocks.is_empty());
        assert!(!lifted.module.functions[ext_fi].is_bodyless());

        let expected_fid = FuncId::new(ext_fi as u32);
        for (entry_label, res) in [
            (
                "dynamic extDynFn lower_module",
                lower_module(&lifted.module, dyn_ext_base.version),
            ),
            (
                "dynamic extDynFn lower_lossless",
                lower_lossless(&lifted, dyn_ext_base.version, LowerOptions::default()),
            ),
            (
                "dynamic extDynFn rewrite_lossless",
                rewrite_lossless(&lifted, &dyn_ext_base, LowerOptions::default()),
            ),
            (
                "dynamic extDynFn rewrite_lossless_owned",
                erek_abc_ir::rewrite_lossless_owned(
                    &lifted,
                    dyn_ext_base.clone(),
                    LowerOptions::default(),
                ),
            ),
            (
                "dynamic extDynFn rewrite_file",
                rewrite_file(&lifted.module, &dyn_ext_base, LowerOptions::default()),
            ),
            (
                "dynamic extDynFn rewrite_file_owned",
                erek_abc_ir::rewrite_file_owned(
                    &lifted.module,
                    dyn_ext_base.clone(),
                    LowerOptions::default(),
                ),
            ),
        ] {
            assert!(
                matches!(res, Err(LowerError::EmptyFunction(fid)) if fid == expected_fid),
                "{entry_label}: expected EmptyFunction({expected_fid:?}), got {res:?}"
            );
        }
        assert_eq!(
            encode(&dyn_ext_base).expect("encode dyn base"),
            dyn_ext_snapshot
        );
    }
}
