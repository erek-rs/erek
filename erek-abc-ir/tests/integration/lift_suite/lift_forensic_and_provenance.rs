//! Integration tests for non-mutating forensic `.abc` method repair
//! (`LiftOptions::forensic`, `LiftDiagnostic`, `LiftDiagnosticKind`) and opt-in
//! `InstId -> BytecodeSpan` provenance capture
//! (`LiftOptions::capture_bytecode_spans`, `erek_ir::BytecodeProvenance`) across
//! dynamic (`12.0.6.0` + legacy `0.0.0.2`) and static (`0.1.0.7`) containers.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use erek_abc::builder::CodeEntity;
use erek_abc::isa::{
    Bytecode, EntityId, EntityKind, Imm, Label, Reg, STATIC_JMP_IMM32_OPCODE, StaticBytecode,
    StaticEntityKind, decode as decode_dyn_isa, decode_legacy, decode_static,
    encode as encode_dyn_isa, encode_static,
};
use erek_abc::model::{MethodSpan, StaticCodeStorage, StaticMethodCode, StaticMethodSpan};
use erek_abc::static_builder::{StaticAbcBuilder, StaticType};
use erek_abc::{
    AccessFlags, Builder, CatchBlock, Class, EntityRef, File, FileType,
    FunctionKind as FileFunctionKind, Method, MethodBody, MethodCode, SourceLang as FileSourceLang,
    StaticEntityRef, StringPool, TryBlock, Type, Version, adler32_abc, decode, decode_lazy, encode,
};
use erek_abc_ir::{
    LiftDiagnostic, LiftDiagnosticKind, LiftError, LiftOptions, LowerOptions, lift_file,
    lift_file_report, lift_file_with_options, lift_lossless, lift_static_file_with_options,
    lower_lossless, lower_module, rewrite_file, rewrite_lossless,
};
use erek_ir::remap::modules_structurally_eq;
use erek_ir::{BytecodeSpan, FuncId, Modifiers, Op, verify_module};

#[test]
fn dynamic_forensic_method_repair_non_mutating_parallel_and_lossless_parity() {
    // Build a base dynamic `.abc` exceeding `PARALLEL_MIN_METHODS` (>= 32) and
    // `PARALLEL_MIN_BYTECODES` (>= 1,024) so `parallel: true` genuinely executes
    // across Rayon workers while `parallel: false` runs sequentially.
    let mut b = Builder::new();
    b.set_api(12, "");
    let cls = b.add_global_class();
    let proto_void = b.create_proto(Type::Void, &[]);

    let mut worker_insns = Vec::with_capacity(36);
    worker_insns.push(Bytecode::Ldai(Imm(1)));
    worker_insns.push(Bytecode::Sta(Reg(0)));
    for k in 0..16 {
        worker_insns.push(Bytecode::Ldai(Imm(k + 2)));
        worker_insns.push(Bytecode::Add2(Imm(0), Reg(0)));
    }
    worker_insns.push(Bytecode::Return);
    let worker_code = encode_dyn_isa(&worker_insns).expect("encode worker").code;

    for i in 0..40 {
        let name = format!("worker_{i:02}");
        b.class_add_method(
            cls,
            &name,
            proto_void,
            AccessFlags::STATIC,
            &worker_code,
            2,
            3,
        );
    }
    b.deduplicate();
    let mut file = decode(&b.finalize().expect("finalize dynamic base")).expect("decode");

    let g_sid = *file.classes.keys().next().expect("global class");
    let ext_name_sid = file.strings.get_or_intern("ext_with_anomalous_body");
    let missing_name_sid = file.strings.get_or_intern("concrete_missing_body");
    let empty_dec_sid = file.strings.get_or_intern("concrete_empty_decoded");
    let corrupt_span_sid = file
        .strings
        .get_or_intern("concrete_corrupt_zero_decoded_span");

    {
        let g_cls = file.classes.get_mut(&g_sid).expect("global class mut");
        // Slot 1: external declaration unexpectedly carrying a bytecode body -> `DeclarationBodyStripped`.
        g_cls.methods[1] = Method {
            name: ext_name_sid,
            offset: 0x2100,
            access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
            function_kind: FileFunctionKind::Function,
            source_lang: FileSourceLang::EcmaScript,
            is_external: true,
            return_type: Some(Type::Tagged),
            arg_types: vec![Type::Tagged, Type::Tagged],
            body: Some(MethodBody {
                num_vregs: 0,
                num_args: 2,
                code: MethodCode::Decoded(vec![Bytecode::Returnundefined]),
                entities: Default::default(),
                try_blocks: Vec::new(),
                ic_size: None,
            }),
            annotations: Default::default(),
            param_annotations: Default::default(),
            debug: None,
        };
        // Slot 2: non-external method with `body: None` -> `MissingBodyStubbed`.
        g_cls.methods[2] = Method {
            name: missing_name_sid,
            offset: 0x2200,
            access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
            function_kind: FileFunctionKind::Function,
            source_lang: FileSourceLang::EcmaScript,
            is_external: false,
            return_type: Some(Type::Tagged),
            arg_types: vec![Type::Tagged],
            body: None,
            annotations: Default::default(),
            param_annotations: Default::default(),
            debug: None,
        };
        // Slot 3: non-external method with `Decoded(vec![])` -> `EmptyBodyStubbed`.
        g_cls.methods[3] = Method {
            name: empty_dec_sid,
            offset: 0x2300,
            access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
            function_kind: FileFunctionKind::Function,
            source_lang: FileSourceLang::EcmaScript,
            is_external: false,
            return_type: None,
            arg_types: vec![Type::Tagged, Type::Tagged, Type::Tagged],
            body: Some(MethodBody {
                num_vregs: 0,
                num_args: 3,
                code: MethodCode::Decoded(Vec::new()),
                entities: Default::default(),
                try_blocks: Vec::new(),
                ic_size: None,
            }),
            annotations: Default::default(),
            param_annotations: Default::default(),
            debug: None,
        };
        // Slot 4: non-external method whose forensic `MethodSpan` fails ISA decode and yields 0 instructions -> `EmptyBodyStubbed`.
        // `0xfe` is the `throw.*` prefix requiring a sub-opcode byte; a 1-byte `[0xfe]` buffer fails `isa::decode` with `Truncated`.
        g_cls.methods[4] = Method {
            name: corrupt_span_sid,
            offset: 0x2400,
            access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
            function_kind: FileFunctionKind::Function,
            source_lang: FileSourceLang::EcmaScript,
            is_external: false,
            return_type: None,
            arg_types: vec![Type::Tagged, Type::Tagged],
            body: Some(MethodBody {
                num_vregs: 0,
                num_args: 2,
                code: MethodCode::Span(MethodSpan {
                    backing: Arc::from([0xfeu8]),
                    offset: 0,
                    len: 1,
                    insn_count: 1,
                    legacy: false,
                }),
                entities: Default::default(),
                try_blocks: Vec::new(),
                ic_size: None,
            }),
            annotations: Default::default(),
            param_annotations: Default::default(),
            debug: None,
        };
    }

    // Strict mode (`forensic: false`) rejects missing/empty bodies in both sequential and parallel modes.
    for parallel in [false, true] {
        let err = lift_file_report(
            &file,
            &LiftOptions {
                parallel,
                forensic: false,
                ..LiftOptions::default()
            },
        )
        .expect_err("strict lift must reject missing/empty concrete dynamic method bodies");
        assert!(
            matches!(
                err,
                LiftError::BodylessMethodHasBody | LiftError::NoBody | LiftError::EmptyBytecode
            ),
            "unexpected strict error (parallel={parallel}): {err:?}"
        );
    }

    // Snapshot `&File` method headers/bodies before forensic lifting to prove zero mutation.
    let pre_snapshot: Vec<(bool, bool)> = file
        .all_methods()
        .map(|(_, m)| (m.is_external, m.body.is_some()))
        .collect();

    let seq_opts = LiftOptions {
        retain_tail_capacity: false,
        parallel: false,
        forensic: true,
        capture_bytecode_spans: false,
    };
    let par_opts = LiftOptions {
        parallel: true,
        ..seq_opts
    };

    let seq_out = lift_file_report(&file, &seq_opts).expect("sequential forensic dynamic lift");
    let par_out = lift_file_report(&file, &par_opts).expect("parallel forensic dynamic lift");
    let via_with_opts =
        lift_file_with_options(&file, &par_opts).expect("lift_file_with_options forensic");

    let post_snapshot: Vec<(bool, bool)> = file
        .all_methods()
        .map(|(_, m)| (m.is_external, m.body.is_some()))
        .collect();
    assert_eq!(
        pre_snapshot, post_snapshot,
        "&File must remain completely unmutated"
    );

    assert!(verify_module(&seq_out.module).is_ok());
    assert!(verify_module(&par_out.module).is_ok());
    assert_eq!(
        modules_structurally_eq(&seq_out.module, &par_out.module),
        Ok(())
    );
    assert_eq!(
        modules_structurally_eq(&seq_out.module, &via_with_opts),
        Ok(())
    );
    assert_eq!(seq_out.bytecode_spans, None);
    assert_eq!(par_out.bytecode_spans, None);

    let expected_diags = vec![
        LiftDiagnostic {
            func: FuncId::new(1),
            method_offset: 0x2100,
            kind: LiftDiagnosticKind::DeclarationBodyStripped,
        },
        LiftDiagnostic {
            func: FuncId::new(2),
            method_offset: 0x2200,
            kind: LiftDiagnosticKind::MissingBodyStubbed,
        },
        LiftDiagnostic {
            func: FuncId::new(3),
            method_offset: 0x2300,
            kind: LiftDiagnosticKind::EmptyBodyStubbed,
        },
        LiftDiagnostic {
            func: FuncId::new(4),
            method_offset: 0x2400,
            kind: LiftDiagnosticKind::EmptyBodyStubbed,
        },
    ];
    assert_eq!(seq_out.diagnostics, expected_diags);
    assert_eq!(par_out.diagnostics, expected_diags);

    assert_eq!(seq_out.diagnostics[0].kind.category(), "method_body");
    assert_eq!(
        seq_out.diagnostics[0].to_string(),
        "unexpected bytecode body on external/abstract/native declaration stripped"
    );
    assert_eq!(
        seq_out.diagnostics[1].to_string(),
        "missing bytecode body degraded to external stub"
    );
    assert_eq!(
        seq_out.diagnostics[2].to_string(),
        "empty bytecode body degraded to external stub"
    );

    // Check repaired `FunctionData` shapes.
    for (idx, expected_params) in [(1usize, 2usize), (2, 1), (3, 3), (4, 2)] {
        let fd = &seq_out.module.functions[idx];
        assert!(fd.is_external);
        assert!(fd.blocks.is_empty());
        assert_eq!(fd.params.len(), expected_params);
    }

    // Non-body-presence errors inside a non-empty concrete method MUST still surface as `LiftError` in forensic mode.
    {
        let mut corrupt_jump_file = file.clone();
        corrupt_jump_file.classes.get_mut(&g_sid).unwrap().methods[0].body = Some(MethodBody {
            num_vregs: 0,
            num_args: 0,
            code: MethodCode::Decoded(vec![Bytecode::Jmp(Label(99))]),
            entities: Default::default(),
            try_blocks: Vec::new(),
            ic_size: None,
        });
        let err = lift_file_report(&corrupt_jump_file, &par_opts)
            .expect_err("out-of-bounds jump must still return LiftError in forensic mode");
        assert!(matches!(err, LiftError::JumpTargetOutOfBounds { .. }));
    }

    // `lift_lossless` consistency + round-trip through `lower_lossless`, `rewrite_lossless`,
    // `lower_module`, and `rewrite_file` + `erek_abc::encode`.
    let ll_seq = lift_lossless(&file, &seq_opts).expect("sequential forensic lift_lossless");
    let ll_par = lift_lossless(&file, &par_opts).expect("parallel forensic lift_lossless");
    assert_eq!(
        modules_structurally_eq(&ll_seq.module, &seq_out.module),
        Ok(())
    );
    assert_eq!(
        modules_structurally_eq(&ll_seq.module, &ll_par.module),
        Ok(())
    );
    assert_eq!(ll_seq.diagnostics, expected_diags);
    assert_eq!(ll_par.diagnostics, expected_diags);
    assert_eq!(ll_seq.bytecode_spans, None);

    for out_file in [
        lower_lossless(&ll_par, Version::new(12, 0, 6, 0), LowerOptions::default())
            .expect("lower_lossless on forensic LiftedAbc"),
        rewrite_lossless(&ll_par, &file, LowerOptions::default())
            .expect("rewrite_lossless on forensic LiftedAbc"),
        lower_module(&par_out.module, Version::new(12, 0, 6, 0))
            .expect("lower_module on forensic Module"),
        rewrite_file(&par_out.module, &file, LowerOptions::default())
            .expect("rewrite_file on forensic Module"),
    ] {
        let encoded = encode(&out_file).expect("encode forensic-repaired dynamic File");
        let redecoded = decode(&encoded).expect("decode forensic-repaired dynamic File");
        let relifted = lift_file_report(&redecoded, &LiftOptions::default())
            .expect("strict re-lift of encoded forensic-repaired dynamic File");
        assert!(relifted.diagnostics.is_empty());
        assert!(verify_module(&relifted.module).is_ok());
    }
}

#[test]
fn static_forensic_method_repair_non_mutating_parallel_and_lossless_parity() {
    let mut sb = StaticAbcBuilder::new();
    let cls = sb.add_class(
        "Lpkg/ForensicStatic;",
        AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
    );
    let p_void = sb.add_proto(StaticType::Void, &[]);
    let p_i32_i32 = sb.add_proto(StaticType::I32, &[StaticType::I32]);

    // 7 anomalous/missing/empty methods + 35 concrete worker methods = 42 methods (> 32, > 1,024 insns).
    let m_abs = sb.add_method(
        cls,
        "absWithBody",
        p_i32_i32,
        AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
    );
    sb.method_set_body(
        m_abs,
        0,
        2,
        &[StaticBytecode::Lda(Reg(1)), StaticBytecode::Return],
    )
    .unwrap();

    let m_fast_native = sb.add_method(
        cls,
        "fastNativeWithAsyncBody",
        p_void,
        AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::FAST_NATIVE,
    );
    // Include `EtsAsyncDispatch` in the anomalous body to prove stripping ignores body async signals.
    sb.method_set_body(
        m_fast_native,
        0,
        0,
        &[StaticBytecode::EtsAsyncDispatch, StaticBytecode::ReturnVoid],
    )
    .unwrap();

    let m_crit_native = sb.add_method(
        cls,
        "critNativeWithBody",
        p_void,
        AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::CRITICAL_NATIVE,
    );
    sb.method_set_body(m_crit_native, 0, 0, &[StaticBytecode::ReturnVoid])
        .unwrap();

    let m_stub_callee = sb.add_method(cls, "concreteMissingBody", p_i32_i32, AccessFlags::PUBLIC);
    sb.method_set_body(
        m_stub_callee,
        0,
        2,
        &[StaticBytecode::Lda(Reg(1)), StaticBytecode::Return],
    )
    .unwrap();

    let m_empty_dec = sb.add_method(
        cls,
        "concreteEmptyDecoded",
        p_i32_i32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    sb.method_set_body(
        m_empty_dec,
        0,
        1,
        &[StaticBytecode::Lda(Reg(0)), StaticBytecode::Return],
    )
    .unwrap();

    let m_empty_span0 = sb.add_method(
        cls,
        "concreteEmptySpanZero",
        p_void,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    sb.method_set_body(m_empty_span0, 0, 0, &[StaticBytecode::ReturnVoid])
        .unwrap();

    let m_corrupt_span = sb.add_method(
        cls,
        "concreteCorruptSpan",
        p_void,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    sb.method_set_body(m_corrupt_span, 0, 0, &[StaticBytecode::ReturnVoid])
        .unwrap();

    let mut worker_insns = Vec::with_capacity(38);
    worker_insns.push(StaticBytecode::Lda(Reg(0)));
    worker_insns.push(StaticBytecode::Sta(Reg(0)));
    for k in 0..17 {
        worker_insns.push(StaticBytecode::Addi(Imm(k + 1)));
        worker_insns.push(StaticBytecode::Sta(Reg(0)));
    }
    worker_insns.push(StaticBytecode::Lda(Reg(0)));
    worker_insns.push(StaticBytecode::Return);

    for i in 0..35 {
        let name = format!("work_{i:02}");
        let wm = sb.add_method(
            cls,
            &name,
            p_i32_i32,
            AccessFlags::PUBLIC | AccessFlags::STATIC,
        );
        sb.method_set_body(wm, 1, 1, &worker_insns).unwrap();
    }

    let mut file = decode(&sb.finalize().expect("finalize static")).expect("decode static");
    let cls_sid = *file.classes.keys().next().expect("static class");

    // Mutate the decoded model once to inject missing, empty-decoded, 0-count span,
    // and corrupt-bytes span bodies (note: `StaticAbcBuilder` sorts methods by `MethodCompByName`).
    let find_idx = |f: &File, target: &str| -> usize {
        f.classes[&cls_sid]
            .methods
            .iter()
            .position(|m| f.strings.as_str(m.name) == Some(target))
            .expect(target)
    };
    let idx_abs = find_idx(&file, "absWithBody");
    let idx_fast = find_idx(&file, "fastNativeWithAsyncBody");
    let idx_crit = find_idx(&file, "critNativeWithBody");
    let idx_missing = find_idx(&file, "concreteMissingBody");
    let idx_empty_dec = find_idx(&file, "concreteEmptyDecoded");
    let idx_empty_span0 = find_idx(&file, "concreteEmptySpanZero");
    let idx_corrupt_span = find_idx(&file, "concreteCorruptSpan");

    {
        let methods = &mut file.classes.get_mut(&cls_sid).unwrap().methods;
        methods[idx_abs].offset = 0x3100;
        methods[idx_fast].offset = 0x3200;
        methods[idx_crit].offset = 0x3300;

        methods[idx_missing].offset = 0x3400;
        methods[idx_missing].body = None;

        methods[idx_empty_dec].offset = 0x3500;
        methods[idx_empty_dec].body = Some(MethodBody {
            num_vregs: 0,
            num_args: 1,
            code: MethodCode::Static(StaticMethodCode {
                storage: StaticCodeStorage::Decoded(Vec::new()),
                entities: Default::default(),
            }),
            entities: Default::default(),
            try_blocks: Vec::new(),
            ic_size: None,
        });

        methods[idx_empty_span0].offset = 0x3600;
        methods[idx_empty_span0].body = Some(MethodBody {
            num_vregs: 0,
            num_args: 0,
            code: MethodCode::Static(StaticMethodCode {
                storage: StaticCodeStorage::Span(StaticMethodSpan {
                    backing: Arc::from([] as [u8; 0]),
                    offset: 0,
                    len: 0,
                    insn_count: 0,
                }),
                entities: Default::default(),
            }),
            entities: Default::default(),
            try_blocks: Vec::new(),
            ic_size: None,
        });

        // `0xff` is an unallocated static prefix without a trailing sub-opcode, failing `decode_static` in Pass 2b.
        methods[idx_corrupt_span].offset = 0x3700;
        methods[idx_corrupt_span].body = Some(MethodBody {
            num_vregs: 0,
            num_args: 0,
            code: MethodCode::Static(StaticMethodCode {
                storage: StaticCodeStorage::Span(StaticMethodSpan {
                    backing: Arc::from([0xffu8]),
                    offset: 0,
                    len: 1,
                    insn_count: 1,
                }),
                entities: Default::default(),
            }),
            entities: Default::default(),
            try_blocks: Vec::new(),
            ic_size: None,
        });
    }

    // Strict mode (`forensic: false`) rejects anomalous declaration bodies and missing/empty bodies.
    let strict_err = lift_file_report(&file, &LiftOptions::default())
        .expect_err("strict static lift must reject anomalous/missing/empty method bodies");
    assert!(matches!(
        strict_err,
        LiftError::BodylessMethodHasBody | LiftError::NoBody | LiftError::EmptyBytecode
    ));

    let pre_snapshot: Vec<(bool, bool)> = file
        .all_methods()
        .map(|(_, m)| (m.is_external, m.body.is_some()))
        .collect();

    let seq_opts = LiftOptions {
        retain_tail_capacity: false,
        parallel: false,
        forensic: true,
        capture_bytecode_spans: false,
    };
    let par_opts = LiftOptions {
        parallel: true,
        ..seq_opts
    };

    let seq_out = lift_file_report(&file, &seq_opts).expect("sequential forensic static lift");
    let par_out = lift_file_report(&file, &par_opts).expect("parallel forensic static lift");
    let via_static_fn = lift_static_file_with_options(&file, &par_opts)
        .expect("lift_static_file_with_options forensic");

    let post_snapshot: Vec<(bool, bool)> = file
        .all_methods()
        .map(|(_, m)| (m.is_external, m.body.is_some()))
        .collect();
    assert_eq!(
        pre_snapshot, post_snapshot,
        "static &File must remain unmutated"
    );

    assert!(verify_module(&seq_out.module).is_ok());
    assert!(verify_module(&par_out.module).is_ok());
    assert_eq!(
        modules_structurally_eq(&seq_out.module, &par_out.module),
        Ok(())
    );
    assert_eq!(
        modules_structurally_eq(&seq_out.module, &via_static_fn),
        Ok(())
    );

    let mut expected_diags = vec![
        LiftDiagnostic {
            func: FuncId::new(idx_abs as u32),
            method_offset: 0x3100,
            kind: LiftDiagnosticKind::DeclarationBodyStripped,
        },
        LiftDiagnostic {
            func: FuncId::new(idx_fast as u32),
            method_offset: 0x3200,
            kind: LiftDiagnosticKind::DeclarationBodyStripped,
        },
        LiftDiagnostic {
            func: FuncId::new(idx_crit as u32),
            method_offset: 0x3300,
            kind: LiftDiagnosticKind::DeclarationBodyStripped,
        },
        LiftDiagnostic {
            func: FuncId::new(idx_missing as u32),
            method_offset: 0x3400,
            kind: LiftDiagnosticKind::MissingBodyStubbed,
        },
        LiftDiagnostic {
            func: FuncId::new(idx_empty_dec as u32),
            method_offset: 0x3500,
            kind: LiftDiagnosticKind::EmptyBodyStubbed,
        },
        LiftDiagnostic {
            func: FuncId::new(idx_empty_span0 as u32),
            method_offset: 0x3600,
            kind: LiftDiagnosticKind::EmptyBodyStubbed,
        },
        LiftDiagnostic {
            func: FuncId::new(idx_corrupt_span as u32),
            method_offset: 0x3700,
            kind: LiftDiagnosticKind::EmptyBodyStubbed,
        },
    ];
    expected_diags.sort_by_key(|d| d.func.raw());

    assert_eq!(seq_out.diagnostics, expected_diags);
    assert_eq!(par_out.diagnostics, expected_diags);

    // Stripped ABSTRACT / NATIVE declarations keep `!is_external` + bodyless modifiers + prototype params.
    let fd_abs = &seq_out.module.functions[idx_abs];
    assert!(!fd_abs.is_external);
    assert!(fd_abs.modifiers.contains(Modifiers::ABSTRACT));
    assert!(fd_abs.blocks.is_empty());
    assert_eq!(fd_abs.params.len(), 2); // `[this, i32]`

    let fd_fast = &seq_out.module.functions[idx_fast];
    assert!(!fd_fast.is_external);
    assert!(fd_fast.modifiers.contains(Modifiers::NATIVE));
    assert_eq!(
        fd_fast.kind,
        erek_ir::FunctionKind::Function,
        "stripped body's EtsAsyncDispatch must not mark declaration Async"
    );

    // Stubbed concrete missing/empty methods degrade to `is_external = true` + `Modifiers::EXTERNAL`.
    let fd_missing = &seq_out.module.functions[idx_missing];
    assert!(fd_missing.is_external);
    assert!(fd_missing.modifiers.contains(Modifiers::EXTERNAL));
    assert_eq!(fd_missing.params.len(), 2); // `[this, i32]`
    assert!(fd_missing.blocks.is_empty());

    for idx in [idx_empty_dec, idx_empty_span0, idx_corrupt_span] {
        let fd = &seq_out.module.functions[idx];
        assert!(fd.is_external);
        assert!(fd.modifiers.contains(Modifiers::EXTERNAL));
        assert!(fd.blocks.is_empty());
    }

    // `lift_lossless` + `lower_lossless` + `rewrite_lossless` + `encode` consistency.
    let ll_seq = lift_lossless(&file, &seq_opts).expect("sequential static forensic lift_lossless");
    let ll_par = lift_lossless(&file, &par_opts).expect("parallel static forensic lift_lossless");
    assert_eq!(
        modules_structurally_eq(&ll_seq.module, &seq_out.module),
        Ok(())
    );
    assert_eq!(
        modules_structurally_eq(&ll_seq.module, &ll_par.module),
        Ok(())
    );
    assert_eq!(ll_seq.diagnostics, expected_diags);
    assert_eq!(ll_par.diagnostics, expected_diags);

    for out_file in [
        lower_lossless(&ll_par, Version::new(0, 1, 0, 7), LowerOptions::default())
            .expect("static lower_lossless on forensic LiftedAbc"),
        rewrite_lossless(&ll_par, &file, LowerOptions::default())
            .expect("static rewrite_lossless on forensic LiftedAbc"),
        lower_module(&par_out.module, Version::new(0, 1, 0, 7))
            .expect("static lower_module on forensic Module"),
        rewrite_file(&par_out.module, &file, LowerOptions::default())
            .expect("static rewrite_file on forensic Module"),
    ] {
        let encoded = encode(&out_file).expect("encode forensic-repaired static File");
        let redecoded = decode(&encoded).expect("decode forensic-repaired static File");
        let relifted = lift_file_report(&redecoded, &LiftOptions::default())
            .expect("strict re-lift of encoded forensic-repaired static File");
        assert!(relifted.diagnostics.is_empty());
        assert!(verify_module(&relifted.module).is_ok());
    }
}

#[test]
fn dynamic_bytecode_spans_modern_and_legacy_span_vs_decoded_and_parallel_determinism() {
    // 1. Modern `12.0.6.0` `.abc` with >= 36 methods & >= 1,200 bytecodes:
    //    - Method 0: helper function target for `Definefunc`.
    //    - Method 1: loop with back-edge to offset 0 (`pre_entry` trampoline + Braun `Op::Phi`),
    //      `Definefunc` (`DefineFunc` + `AllocClosure` 1-to-2 expansion),
    //      `Ldobjbyindex` (`LoadConst` + `LoadPropIdx` 1-to-2 expansion),
    //      and `Jnez` (`UnaryOp::IsTrue` + `CondBranch` 1-to-2 expansion).
    //    - Methods 2..38: loop workers pushing total bytecode count past 1,024.
    let mut b = Builder::new();
    b.set_api(12, "");
    let cls = b.add_global_class();
    let proto = b.create_proto(Type::Void, &[]);

    let helper_code = encode_dyn_isa(&[Bytecode::Returnundefined]).unwrap().code;
    let helper_m = b.class_add_method(
        cls,
        "helper",
        proto,
        AccessFlags::STATIC,
        &helper_code,
        0,
        3,
    );

    // `probe_expansions_and_phi` instruction stream:
    // [0] lda v0                    -> reads `v0` before write -> genuinely live Braun `Op::Phi` at header!
    // [1] definefunc 0, helper, 0   -> DefineFunc + AllocClosure (same [start_pc, end_pc))
    // [2] sta v0                    -> writes loop-carried `v0`
    // [3] ldundefined               -> LoadConst
    // [4] ldobjbyindex 0, 7         -> LoadConst(7) + LoadPropIdx (same [start_pc, end_pc))
    // [5] jnez 0                    -> UnaryOp(IsTrue) + CondBranch (back-edge to 0 -> pre_entry + Phi on v0!)
    // [6] lda v0
    // [7] return
    let m1_insns = [
        Bytecode::Lda(Reg(0)),
        Bytecode::Definefunc(Imm(0), EntityId(u16::MAX as u32), Imm(0)),
        Bytecode::Sta(Reg(0)),
        Bytecode::Ldundefined,
        Bytecode::Ldobjbyindex(Imm(0), Imm(7)),
        Bytecode::Jnez(Label(0)),
        Bytecode::Lda(Reg(0)),
        Bytecode::Return,
    ];
    let m1_enc = encode_dyn_isa(&m1_insns).expect("encode m1");
    let m1_handle = b.class_add_method(
        cls,
        "probe_expansions_and_phi",
        proto,
        AccessFlags::STATIC,
        &m1_enc.code,
        2,
        3,
    );
    b.relocate_code_id(
        m1_handle,
        m1_enc.inst_offsets[1],
        0,
        CodeEntity::Method(helper_m),
    )
    .expect("relocate definefunc target");

    let mut worker_insns = Vec::with_capacity(34);
    worker_insns.push(Bytecode::Ldai(Imm(0)));
    worker_insns.push(Bytecode::Sta(Reg(0)));
    for k in 0..15 {
        worker_insns.push(Bytecode::Ldai(Imm(k + 1)));
        worker_insns.push(Bytecode::Add2(Imm(0), Reg(0)));
    }
    worker_insns.push(Bytecode::Return);
    let worker_code = encode_dyn_isa(&worker_insns).unwrap().code;
    for i in 0..36 {
        let name = format!("span_worker_{i:02}");
        b.class_add_method(cls, &name, proto, AccessFlags::STATIC, &worker_code, 2, 3);
    }
    b.deduplicate();
    let raw_abc: Arc<[u8]> = Arc::from(b.finalize().expect("finalize modern abc"));

    let lazy_file = decode_lazy(Arc::clone(&raw_abc)).expect("decode_lazy");
    let eager_file = decode(&raw_abc).expect("eager decode");

    // Disabled (`capture_bytecode_spans: false`) -> `bytecode_spans: None`.
    let disabled = lift_file_report(&lazy_file, &LiftOptions::default()).expect("disabled spans");
    assert_eq!(disabled.bytecode_spans, None);

    // Compare `Span` (`lazy_file`) vs `Decoded` (`eager_file`), and `parallel: false` vs `parallel: true`.
    let seq_span = lift_file_report(
        &lazy_file,
        &LiftOptions {
            parallel: false,
            capture_bytecode_spans: true,
            ..LiftOptions::default()
        },
    )
    .expect("seq span");
    let par_span = lift_file_report(
        &lazy_file,
        &LiftOptions {
            parallel: true,
            capture_bytecode_spans: true,
            ..LiftOptions::default()
        },
    )
    .expect("par span");
    let par_decoded = lift_file_report(
        &eager_file,
        &LiftOptions {
            parallel: true,
            capture_bytecode_spans: true,
            ..LiftOptions::default()
        },
    )
    .expect("par decoded");
    let par_retained = lift_file_report(
        &lazy_file,
        &LiftOptions {
            retain_tail_capacity: true,
            parallel: true,
            capture_bytecode_spans: true,
            ..LiftOptions::default()
        },
    )
    .expect("par retained");

    assert_eq!(
        modules_structurally_eq(&disabled.module, &seq_span.module),
        Ok(())
    );
    assert_eq!(
        modules_structurally_eq(&seq_span.module, &par_span.module),
        Ok(())
    );
    assert_eq!(
        modules_structurally_eq(&par_span.module, &par_decoded.module),
        Ok(())
    );
    assert_eq!(seq_span.bytecode_spans, par_span.bytecode_spans);
    assert_eq!(par_span.bytecode_spans, par_decoded.bytecode_spans);
    assert_eq!(par_span.bytecode_spans, par_retained.bytecode_spans);

    // Also verify `lift_lossless` populates identical `bytecode_spans`.
    let ll_seq = lift_lossless(
        &lazy_file,
        &LiftOptions {
            parallel: false,
            capture_bytecode_spans: true,
            ..LiftOptions::default()
        },
    )
    .expect("ll seq");
    let ll_par = lift_lossless(
        &lazy_file,
        &LiftOptions {
            parallel: true,
            capture_bytecode_spans: true,
            ..LiftOptions::default()
        },
    )
    .expect("ll par");
    assert_eq!(ll_seq.bytecode_spans, seq_span.bytecode_spans);
    assert_eq!(ll_par.bytecode_spans, par_span.bytecode_spans);

    let prov = par_span
        .bytecode_spans
        .as_ref()
        .expect("bytecode_spans Some");
    let probe_sym = par_span
        .module
        .sym
        .get("probe_expansions_and_phi")
        .expect("probe_expansions_and_phi sym");
    let m1_fi = par_span
        .module
        .functions
        .iter()
        .position(|f| f.name == probe_sym)
        .expect("probe_expansions_and_phi func");
    let m1_fid = FuncId::new(m1_fi as u32);
    let m1_fd = &par_span.module.functions[m1_fi];

    // Ground-truth wire spans for `probe_expansions_and_phi` from its lazy `MethodSpan` bytes.
    let (_, m1_file_method) = lazy_file.all_methods().nth(m1_fi).expect("probe method");
    let MethodCode::Span(m1_span) = &m1_file_method.body.as_ref().unwrap().code else {
        panic!("expected MethodCode::Span from decode_lazy");
    };
    let m1_wire = decode_dyn_isa(m1_span.bytes()).expect("decode m1 wire");
    let wire_span = |pc_idx: usize| -> BytecodeSpan {
        let start_pc = m1_wire[pc_idx].1;
        let end_pc = m1_wire
            .get(pc_idx + 1)
            .map_or(m1_span.bytes().len() as u32, |&(_, off)| off);
        BytecodeSpan::new(m1_fid, start_pc, end_pc)
    };

    // Synthetic `pre_entry` trampoline `Op::Branch` at `m1_fd.blocks[0]` MUST have `None`.
    let pre_entry_bb = m1_fd.blocks[0];
    let pre_entry_branch = par_span.module.blocks[pre_entry_bb.index()].insts[0];
    assert!(matches!(
        par_span.module.insts[pre_entry_branch.index()].op,
        Op::Branch { .. }
    ));
    assert_eq!(prov.get(pre_entry_branch), None);

    // Header block `m1_fd.blocks[1]` starts with a Braun `Op::Phi` (which MUST have `None`),
    // followed by `DefineFunc` + `AllocClosure` (both sharing `wire_span(0)`),
    // `LoadConst(Undefined)` (`wire_span(2)`),
    // `LoadConst(7)` + `LoadPropIdx` (both sharing `wire_span(3)`),
    // and `UnaryOp(IsTrue)` + `CondBranch` (both sharing `wire_span(4)`).
    let mut saw_phi = false;
    let mut define_func_span = None;
    let mut alloc_closure_span = None;
    let mut prop_idx_const_span = None;
    let mut load_prop_idx_span = None;
    let mut is_true_span = None;
    let mut cond_branch_span = None;

    for &bb in &m1_fd.blocks {
        for &iid in &par_span.module.blocks[bb.index()].insts {
            match &par_span.module.insts[iid.index()].op {
                Op::Phi { .. } => {
                    saw_phi = true;
                    assert_eq!(
                        prov.get(iid),
                        None,
                        "Braun Phi must have None bytecode span"
                    );
                }
                Op::DefineFunc { .. } => define_func_span = prov.get(iid),
                Op::AllocClosure { .. } => alloc_closure_span = prov.get(iid),
                Op::LoadPropIdx { index, .. } => {
                    load_prop_idx_span = prov.get(iid);
                    if let erek_ir::ValueDef::Inst(def_iid) =
                        par_span.module.values[index.index()].def
                    {
                        prop_idx_const_span = prov.get(def_iid);
                    }
                }
                Op::UnaryOp {
                    op: erek_ir::UnOp::JumpNez,
                    ..
                } => is_true_span = prov.get(iid),
                Op::CondBranch { .. } => cond_branch_span = prov.get(iid),
                _ => {}
            }
        }
    }

    assert!(saw_phi, "expected live Braun Phi on loop-carried v0");
    assert_eq!(define_func_span, Some(wire_span(1)));
    assert_eq!(alloc_closure_span, Some(wire_span(1)));
    assert_eq!(prop_idx_const_span, Some(wire_span(4)));
    assert_eq!(load_prop_idx_span, Some(wire_span(4)));
    assert_eq!(is_true_span, Some(wire_span(5)));
    assert_eq!(cond_branch_span, Some(wire_span(5)));

    // 2. Legacy `0.0.0.2` dynamic `.abc`:
    //    - Method 0 (`MethodCode::Span { legacy: true }`): raw `0.0.0.2` bytes
    //      `[0xff, 0x07]` (`ecma.ldtrue`, `[0, 2)`),
    //      `[0xff, 0x0a]` (`ecma.typeofdyn`, `[2, 4)`),
    //      `[0x18, 0, 0, 0, 0]` (`lda.str 0`, `[4, 9)`),
    //      `[0xff, 0x11]` (`ecma.returnundefined`, `[9, 11)`).
    //    - Method 1 (`MethodCode::Decoded`): `DeprecatedTonumber(Reg(0))` + `Return`.
    let legacy_raw: Arc<[u8]> = Arc::from([
        0xff, 0x07, 0xff, 0x0a, 0x18, 0x00, 0x00, 0x00, 0x00, 0xff, 0x11,
    ]);
    let legacy_pairs = decode_legacy(&legacy_raw).expect("valid 0.0.0.2 legacy bytecode stream");
    assert_eq!(
        legacy_pairs.iter().map(|&(_, off)| off).collect::<Vec<_>>(),
        vec![0, 2, 4, 9]
    );

    let mut strings = StringPool::default();
    let g_desc = strings.get_or_intern("L_GLOBAL;");
    let hello_sid = strings.get_or_intern("legacy_str");
    let m0_sid = strings.get_or_intern("legacy_span_fn");
    let m1_sid = strings.get_or_intern("legacy_decoded_fn");

    let dec_insns = vec![Bytecode::DeprecatedTonumber(Reg(0)), Bytecode::Return];

    let legacy_cls = Class {
        descriptor: g_desc,
        name: g_desc,
        access_flags: AccessFlags::PUBLIC,
        source_lang: FileSourceLang::EcmaScript,
        source_file: None,
        is_external: false,
        super_class: None,
        interfaces: Vec::new(),
        methods: vec![
            Method {
                name: m0_sid,
                offset: 0x100,
                access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
                function_kind: FileFunctionKind::Function,
                source_lang: FileSourceLang::EcmaScript,
                is_external: false,
                return_type: None,
                arg_types: Vec::new(),
                body: Some(MethodBody {
                    num_vregs: 1,
                    num_args: 0,
                    code: MethodCode::Span(MethodSpan {
                        backing: Arc::clone(&legacy_raw),
                        offset: 0,
                        len: legacy_raw.len() as u32,
                        insn_count: 4,
                        legacy: true,
                    }),
                    entities: HashMap::from([(
                        (EntityKind::StringId, 0),
                        EntityRef::string(hello_sid),
                    )])
                    .into(),
                    try_blocks: Vec::new(),
                    ic_size: None,
                }),
                annotations: Default::default(),
                param_annotations: Default::default(),
                debug: None,
            },
            Method {
                name: m1_sid,
                offset: 0x200,
                access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
                function_kind: FileFunctionKind::Function,
                source_lang: FileSourceLang::EcmaScript,
                is_external: false,
                return_type: None,
                arg_types: Vec::new(),
                body: Some(MethodBody {
                    num_vregs: 0,
                    num_args: 1,
                    code: MethodCode::Decoded(dec_insns),
                    entities: Default::default(),
                    try_blocks: Vec::new(),
                    ic_size: None,
                }),
                annotations: Default::default(),
                param_annotations: Default::default(),
                debug: None,
            },
        ],
        fields: Vec::new(),
        annotations: Default::default(),
    };
    let legacy_file = File {
        version: Version::new(0, 0, 0, 2),
        checksum: 0,
        size: 0,
        file_type: FileType::Dynamic,
        strings,
        classes: BTreeMap::from([(g_desc, legacy_cls)]),
        literal_arrays: Vec::new(),
        literal_array_header_offsets: Vec::new(),
    };

    let leg_out = lift_file_report(
        &legacy_file,
        &LiftOptions {
            capture_bytecode_spans: true,
            ..LiftOptions::default()
        },
    )
    .expect("lift legacy 0.0.0.2 with spans");
    assert!(verify_module(&leg_out.module).is_ok());
    let leg_prov = leg_out.bytecode_spans.as_ref().expect("legacy spans");

    let f0_spans: Vec<BytecodeSpan> = leg_out.module.functions[0]
        .blocks
        .iter()
        .flat_map(|&bb| &leg_out.module.blocks[bb.index()].insts)
        .filter_map(|&iid| leg_prov.get(iid))
        .collect();
    assert_eq!(
        f0_spans,
        vec![
            BytecodeSpan::new(FuncId::new(0), 0, 2),
            BytecodeSpan::new(FuncId::new(0), 2, 4),
            BytecodeSpan::new(FuncId::new(0), 4, 9),
            BytecodeSpan::new(FuncId::new(0), 9, 11),
        ]
    );

    // Hand-built unencoded `MethodCode::Decoded` has no genuine wire byte offsets
    // (`body.wire_offsets() == None`), so zero fabricated re-encoded spans are emitted.
    let f1_spans: Vec<BytecodeSpan> = leg_out.module.functions[1]
        .blocks
        .iter()
        .flat_map(|&bb| &leg_out.module.blocks[bb.index()].insts)
        .filter_map(|&iid| leg_prov.get(iid))
        .collect();
    assert!(
        f1_spans.is_empty(),
        "unencoded in-memory MethodCode::Decoded must emit zero fabricated spans, got {f1_spans:?}"
    );
}

#[test]
fn static_bytecode_spans_initobj_expansion_phi_none_span_vs_decoded_and_parallel_determinism() {
    let mut sb = StaticAbcBuilder::new();
    let box_cls = sb.add_class("Lpkg/Box;", AccessFlags::PUBLIC);
    let glob_cls = sb.add_class("LETSGLOBAL;", AccessFlags::PUBLIC);

    // Instance `<ctor>` prototype lists explicit args only (`H = 1` implicit `this` -> `num_args = 2`).
    let p_ctor = sb.add_proto(StaticType::Void, &[StaticType::I32]);
    let p_probe = sb.add_proto(StaticType::Reference(box_cls), &[StaticType::I32]);
    let p_work = sb.add_proto(StaticType::I32, &[StaticType::I32]);

    let ctor_m = sb.add_method(
        box_cls,
        "<ctor>",
        p_ctor,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    sb.method_set_body(ctor_m, 0, 2, &[StaticBytecode::ReturnVoid])
        .unwrap();

    // Probe method on `LETSGLOBAL;` (`num_vregs = 2`, `num_args = 1`, `v2` = incoming `i32` arg):
    // [0] lda.obj v1                   -> reads `v1` before write -> genuinely live Braun `Op::Phi` at header!
    // [1] jeqz.obj 3                   -> uses `v1` Phi result so trivial-phi/unused-phi stays live!
    // [2] return.obj
    // [3] initobj.short <ctor>, v2, v0 -> expands to `Op::NewObject` + `Op::CallStatic` (sharing wire span [3])
    // [4] sta.obj v1                   -> writes loop-carried object ref `v1`
    // [5] lda v2
    // [6] jeqz 0                       -> `StaticCompare` + `CondBranch` back-edge to 0 (`pre_entry` + `Op::Phi` on `v1`)
    // [7] lda.obj v1
    // [8] return.obj
    let probe_m = sb.add_method(
        glob_cls,
        "probe_initobj_and_phi",
        p_probe,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    sb.method_set_body(
        probe_m,
        2,
        1,
        &[
            StaticBytecode::LdaObj(Reg(1)),
            StaticBytecode::JeqzObj(Label(3)),
            StaticBytecode::ReturnObj,
            StaticBytecode::InitobjShort(ctor_m.entity_id(), Reg(2), Reg(0)),
            StaticBytecode::StaObj(Reg(1)),
            StaticBytecode::Lda(Reg(2)),
            StaticBytecode::Jeqz(Label(0)),
            StaticBytecode::LdaObj(Reg(1)),
            StaticBytecode::ReturnObj,
        ],
    )
    .unwrap();

    let mut worker_insns = Vec::with_capacity(38);
    worker_insns.push(StaticBytecode::Lda(Reg(0)));
    worker_insns.push(StaticBytecode::Sta(Reg(0)));
    for k in 0..17 {
        worker_insns.push(StaticBytecode::Addi(Imm(k + 1)));
        worker_insns.push(StaticBytecode::Sta(Reg(0)));
    }
    worker_insns.push(StaticBytecode::Lda(Reg(0)));
    worker_insns.push(StaticBytecode::Return);

    for i in 0..36 {
        let name = format!("st_span_worker_{i:02}");
        let wm = sb.add_method(
            glob_cls,
            &name,
            p_work,
            AccessFlags::PUBLIC | AccessFlags::STATIC,
        );
        sb.method_set_body(wm, 1, 1, &worker_insns).unwrap();
    }

    let raw_static: Arc<[u8]> = Arc::from(sb.finalize().expect("finalize static"));
    let lazy_static = decode_lazy(Arc::clone(&raw_static)).expect("decode_lazy static");
    let eager_static = decode(&raw_static).expect("eager decode static");

    // Disabled -> `None`.
    let disabled =
        lift_file_report(&lazy_static, &LiftOptions::default()).expect("disabled static");
    assert_eq!(disabled.bytecode_spans, None);

    let seq_span = lift_file_report(
        &lazy_static,
        &LiftOptions {
            parallel: false,
            capture_bytecode_spans: true,
            ..LiftOptions::default()
        },
    )
    .expect("seq static span");
    let par_span = lift_file_report(
        &lazy_static,
        &LiftOptions {
            parallel: true,
            capture_bytecode_spans: true,
            ..LiftOptions::default()
        },
    )
    .expect("par static span");
    let par_decoded = lift_file_report(
        &eager_static,
        &LiftOptions {
            parallel: true,
            capture_bytecode_spans: true,
            ..LiftOptions::default()
        },
    )
    .expect("par static decoded");

    assert!(verify_module(&par_span.module).is_ok());
    assert_eq!(
        modules_structurally_eq(&disabled.module, &seq_span.module),
        Ok(())
    );
    assert_eq!(
        modules_structurally_eq(&seq_span.module, &par_span.module),
        Ok(())
    );
    assert_eq!(
        modules_structurally_eq(&par_span.module, &par_decoded.module),
        Ok(())
    );
    assert_eq!(seq_span.bytecode_spans, par_span.bytecode_spans);
    assert_eq!(par_span.bytecode_spans, par_decoded.bytecode_spans);

    // `lift_lossless` static parity.
    let ll_seq = lift_lossless(
        &lazy_static,
        &LiftOptions {
            parallel: false,
            capture_bytecode_spans: true,
            ..LiftOptions::default()
        },
    )
    .expect("ll static seq");
    let ll_par = lift_lossless(
        &lazy_static,
        &LiftOptions {
            parallel: true,
            capture_bytecode_spans: true,
            ..LiftOptions::default()
        },
    )
    .expect("ll static par");
    assert_eq!(ll_seq.bytecode_spans, seq_span.bytecode_spans);
    assert_eq!(ll_par.bytecode_spans, par_span.bytecode_spans);

    let prov = par_span.bytecode_spans.as_ref().expect("static provenance");
    let probe_sym = par_span
        .module
        .sym
        .get("probe_initobj_and_phi")
        .expect("probe sym");
    let probe_fi = par_span
        .module
        .functions
        .iter()
        .position(|f| f.name == probe_sym)
        .expect("probe function");
    let probe_fid = FuncId::new(probe_fi as u32);
    let probe_fd = &par_span.module.functions[probe_fi];

    // Extract raw wire bytes of `probe_initobj_and_phi` from `lazy_static` to check exact wire offsets.
    let (_, probe_file_method) = lazy_static
        .all_methods()
        .nth(probe_fi)
        .expect("probe file method");
    let MethodCode::Static(smc) = &probe_file_method.body.as_ref().unwrap().code else {
        panic!("expected MethodCode::Static");
    };
    let StaticCodeStorage::Span(st_span) = &smc.storage else {
        panic!("expected StaticCodeStorage::Span from decode_lazy");
    };
    let wire_pairs = decode_static(st_span.bytes()).expect("decode_static wire");
    let initobj_wire_span = BytecodeSpan::new(
        probe_fid,
        wire_pairs[3].1,
        wire_pairs
            .get(4)
            .map_or(st_span.bytes().len() as u32, |&(_, off)| off),
    );
    let jeqz_wire_span = BytecodeSpan::new(
        probe_fid,
        wire_pairs[6].1,
        wire_pairs
            .get(7)
            .map_or(st_span.bytes().len() as u32, |&(_, off)| off),
    );
    // Also verify canonical `encode_static` on `eager_static` produces identical offsets!
    let (_, eager_probe_method) = eager_static.all_methods().nth(probe_fi).unwrap();
    let eager_bcs = eager_probe_method.body.as_ref().unwrap().static_bytecodes();
    let enc_st = encode_static(&eager_bcs).expect("encode_static");
    assert_eq!(enc_st.inst_offsets[3], initobj_wire_span.start_pc);
    assert_eq!(enc_st.inst_offsets[4], initobj_wire_span.end_pc);

    // Pre-entry trampoline `Op::Branch` has `None`.
    let pre_entry_iid = par_span.module.blocks[probe_fd.blocks[0].index()].insts[0];
    assert!(matches!(
        par_span.module.insts[pre_entry_iid.index()].op,
        Op::Branch { .. }
    ));
    assert_eq!(prov.get(pre_entry_iid), None);

    let mut saw_phi = false;
    let mut new_obj_span = None;
    let mut call_static_span = None;
    let mut static_cmp_span = None;
    let mut cond_br_span = None;
    let _ = StaticEntityKind::MethodId;
    let _ = StaticEntityRef::Method;

    for &bb in &probe_fd.blocks {
        for &iid in &par_span.module.blocks[bb.index()].insts {
            match &par_span.module.insts[iid.index()].op {
                Op::Phi { .. } => {
                    saw_phi = true;
                    assert_eq!(prov.get(iid), None, "static Braun Phi must have None span");
                }
                Op::NewObject { .. } => new_obj_span = prov.get(iid),
                Op::CallStatic { .. } => call_static_span = prov.get(iid),
                Op::StaticCompare { .. } => static_cmp_span = prov.get(iid),
                Op::CondBranch { .. } => cond_br_span = prov.get(iid),
                _ => {}
            }
        }
    }

    assert!(
        saw_phi,
        "expected Braun Phi on loop-carried static object ref"
    );
    assert_eq!(
        new_obj_span,
        Some(initobj_wire_span),
        "Op::NewObject from initobj.short must carry exact initobj.short [start_pc, end_pc)"
    );
    assert_eq!(
        call_static_span,
        Some(initobj_wire_span),
        "Op::CallStatic from initobj.short must share exact initobj.short [start_pc, end_pc)"
    );
    assert_eq!(static_cmp_span, Some(jeqz_wire_span));
    assert_eq!(cond_br_span, Some(jeqz_wire_span));
}

#[test]
fn non_canonical_wire_byte_offsets_match_across_eager_decode_and_lazy_decode_for_all_dialects() {
    let span_opts = LiftOptions {
        parallel: false,
        capture_bytecode_spans: true,
        ..LiftOptions::default()
    };

    // 1. Dynamic modern `.abc` with non-canonical 5-byte `jmp.32 +5`
    //    (`[0x98, 0x05, 0x00, 0x00, 0x00]`) targeting immediately following
    //    1-byte `returnundefined` (`0x65`). Canonical re-encoding would shrink
    //    `jmp.32 +5` to 2-byte `jmp +2` (`[0, 2)` / `[2, 3)`), whereas genuine
    //    wire offsets MUST report `[0, 5)` and `[5, 6)` across BOTH `decode`
    //    and `decode_lazy`.
    {
        let mut b = Builder::new();
        b.set_api(12, "");
        let cls = b.add_global_class();
        let proto = b.create_proto(Type::Tagged, &[]);
        b.class_add_method(
            cls,
            "raw_dyn_jmp32",
            proto,
            AccessFlags::PUBLIC | AccessFlags::STATIC,
            &[0x98, 0x05, 0x00, 0x00, 0x00, 0x65],
            1,
            0,
        );
        let raw = b.finalize().expect("finalize dynamic jmp32");
        let eager = decode(&raw).expect("eager decode dynamic jmp32");
        let lazy = decode_lazy(Arc::from(raw.as_slice())).expect("lazy decode dynamic jmp32");

        let eager_out = lift_file_report(&eager, &span_opts).expect("lift eager dynamic jmp32");
        let lazy_out = lift_file_report(&lazy, &span_opts).expect("lift lazy dynamic jmp32");
        assert!(verify_module(&eager_out.module).is_ok());
        assert_eq!(eager_out.bytecode_spans, lazy_out.bytecode_spans);

        let prov = eager_out
            .bytecode_spans
            .as_ref()
            .expect("dynamic jmp32 provenance");
        let fid = FuncId::new(0);
        let fd = &eager_out.module.functions[0];
        let mut branch_span = None;
        let mut ret_spans = Vec::new();
        for &bb in &fd.blocks {
            for &iid in &eager_out.module.blocks[bb.index()].insts {
                match &eager_out.module.insts[iid.index()].op {
                    Op::Branch { .. } => branch_span = prov.get(iid),
                    Op::LoadConst(_) | Op::Return { .. } => {
                        if let Some(sp) = prov.get(iid) {
                            ret_spans.push(sp);
                        }
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(branch_span, Some(BytecodeSpan::new(fid, 0, 5)));
        assert!(!ret_spans.is_empty());
        for sp in ret_spans {
            assert_eq!(sp, BytecodeSpan::new(fid, 5, 6));
        }
    }

    // 2. Dynamic legacy `0.0.0.2` `.abc` containing 2-byte `ecma.ldtrue`
    //    (`[0xFF, 0x07]`, `[0, 2)`) + 2-byte `ecma.returnundefined`
    //    (`[0xFF, 0x11]`, `[2, 4)`). Modern re-encoding would produce 1-byte
    //    `ldtrue` (`[0, 1)`) + 1-byte `returnundefined` (`[1, 2)`), whereas
    //    BOTH `decode` and `decode_lazy` MUST report `[0, 2)` and `[2, 4)`.
    {
        let mut b = Builder::new();
        let cls = b.add_global_class();
        let proto = b.create_proto(Type::Tagged, &[]);
        let m = b.class_add_method(
            cls,
            "legacy_wire_bool_ret",
            proto,
            AccessFlags::PUBLIC | AccessFlags::STATIC,
            &[0xFF, 0x07, 0xFF, 0x11],
            1,
            0,
        );
        b.method_set_source_lang(m, FileSourceLang::EcmaScript);
        let mut raw = b.finalize().expect("finalize legacy 0.0.0.2");
        raw[12..16].copy_from_slice(&[0, 0, 0, 2]);
        let crc = adler32_abc(&raw[12..]);
        raw[8..12].copy_from_slice(&crc.to_le_bytes());

        let eager = decode(&raw).expect("eager decode legacy 0.0.0.2");
        let lazy = decode_lazy(Arc::from(raw.as_slice())).expect("lazy decode legacy 0.0.0.2");

        let eager_out = lift_file_report(&eager, &span_opts).expect("lift eager legacy 0.0.0.2");
        let lazy_out = lift_file_report(&lazy, &span_opts).expect("lift lazy legacy 0.0.0.2");
        assert!(verify_module(&eager_out.module).is_ok());
        assert_eq!(eager_out.bytecode_spans, lazy_out.bytecode_spans);

        let prov = eager_out
            .bytecode_spans
            .as_ref()
            .expect("legacy 0.0.0.2 provenance");
        let fid = FuncId::new(0);
        let spans: Vec<BytecodeSpan> = eager_out.module.functions[0]
            .blocks
            .iter()
            .flat_map(|&bb| &eager_out.module.blocks[bb.index()].insts)
            .filter_map(|&iid| prov.get(iid))
            .collect();
        assert_eq!(
            spans,
            vec![BytecodeSpan::new(fid, 0, 2), BytecodeSpan::new(fid, 2, 4)]
        );
    }

    // 3. Static `0.1.0.7` `.abc` containing non-canonical 5-byte `jmp.32 +5`
    //    (`[STATIC_JMP_IMM32_OPCODE, 0x05, 0, 0, 0]`, `[0, 5)`) followed by
    //    1-byte `return.void` (`0x92`, `[5, 6)`), plus an unencoded hand-built
    //    `StaticCodeStorage::Decoded` method verifying zero fabricated spans.
    {
        let mut sb = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
        let cls = sb.add_class("LETSGLOBAL;", AccessFlags::PUBLIC);
        let proto = sb.add_proto(StaticType::Void, &[]);
        let m = sb.add_method(
            cls,
            "raw_static_jmp32",
            proto,
            AccessFlags::PUBLIC | AccessFlags::STATIC,
        );
        sb.method_set_raw_body(
            m,
            0,
            0,
            vec![STATIC_JMP_IMM32_OPCODE, 0x05, 0x00, 0x00, 0x00, 0x92],
        );
        let raw = sb.finalize().expect("finalize static jmp32");

        let eager = decode(&raw).expect("eager decode static jmp32");
        let lazy = decode_lazy(Arc::from(raw.as_slice())).expect("lazy decode static jmp32");

        let eager_out = lift_file_report(&eager, &span_opts).expect("lift eager static jmp32");
        let lazy_out = lift_file_report(&lazy, &span_opts).expect("lift lazy static jmp32");
        assert!(verify_module(&eager_out.module).is_ok());
        assert_eq!(eager_out.bytecode_spans, lazy_out.bytecode_spans);

        let prov = eager_out
            .bytecode_spans
            .as_ref()
            .expect("static jmp32 provenance");
        let fid = FuncId::new(0);
        let spans: Vec<BytecodeSpan> = eager_out.module.functions[0]
            .blocks
            .iter()
            .flat_map(|&bb| &eager_out.module.blocks[bb.index()].insts)
            .filter_map(|&iid| prov.get(iid))
            .collect();
        assert_eq!(
            spans,
            vec![BytecodeSpan::new(fid, 0, 5), BytecodeSpan::new(fid, 5, 6)]
        );

        // Mutating/replacing the method body with a hand-built unencoded `StaticCodeStorage::Decoded`
        // produces `Some(BytecodeProvenance)` with zero fabricated spans.
        let mut unencoded_static = eager;
        let g_sid = *unencoded_static.classes.keys().next().unwrap();
        unencoded_static.classes.get_mut(&g_sid).unwrap().methods[0].body = Some(MethodBody {
            num_vregs: 0,
            num_args: 0,
            code: MethodCode::Static(StaticMethodCode {
                storage: StaticCodeStorage::Decoded(vec![StaticBytecode::ReturnVoid]),
                entities: Default::default(),
            }),
            entities: Default::default(),
            try_blocks: Vec::new(),
            ic_size: None,
        });
        let unencoded_out =
            lift_file_report(&unencoded_static, &span_opts).expect("lift unencoded static");
        let unencoded_prov = unencoded_out
            .bytecode_spans
            .as_ref()
            .expect("Some(BytecodeProvenance) on unencoded static");
        let unencoded_spans: Vec<BytecodeSpan> = unencoded_out.module.functions[0]
            .blocks
            .iter()
            .flat_map(|&bb| &unencoded_out.module.blocks[bb.index()].insts)
            .filter_map(|&iid| unencoded_prov.get(iid))
            .collect();
        assert!(unencoded_spans.is_empty());
    }
}

#[test]
fn dynamic_strict_mode_rejects_external_method_with_body_while_forensic_strips_it() {
    // Build a valid multi-method dynamic `.abc` (>= 32 methods & >= 1,024 bytecodes
    // so `parallel: true` genuinely dispatches Rayon workers) where EVERY concrete
    // method is valid and ONLY a single external method carries an unexpected body.
    let mut b = Builder::new();
    b.set_api(12, "");
    let cls = b.add_global_class();
    let proto_void = b.create_proto(Type::Void, &[]);

    let mut worker_insns = Vec::with_capacity(36);
    worker_insns.push(Bytecode::Ldai(Imm(1)));
    worker_insns.push(Bytecode::Sta(Reg(0)));
    for k in 0..16 {
        worker_insns.push(Bytecode::Ldai(Imm(k + 2)));
        worker_insns.push(Bytecode::Add2(Imm(0), Reg(0)));
    }
    worker_insns.push(Bytecode::Return);
    let worker_code = encode_dyn_isa(&worker_insns).expect("encode worker").code;

    for i in 0..36 {
        let name = format!("valid_fn_{i:02}");
        b.class_add_method(
            cls,
            &name,
            proto_void,
            AccessFlags::STATIC,
            &worker_code,
            2,
            3,
        );
    }
    let mut file = decode(&b.finalize().expect("finalize")).expect("decode");
    let g_sid = *file.classes.keys().next().unwrap();
    let ext_sid = file.strings.get_or_intern("single_ext_with_body");
    file.classes.get_mut(&g_sid).unwrap().methods.push(Method {
        name: ext_sid,
        offset: 0x7777,
        access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
        function_kind: FileFunctionKind::Function,
        source_lang: FileSourceLang::EcmaScript,
        is_external: true,
        return_type: Some(Type::Tagged),
        arg_types: vec![Type::Tagged],
        body: Some(MethodBody {
            num_vregs: 0,
            num_args: 1,
            code: MethodCode::Decoded(vec![Bytecode::Returnundefined]),
            entities: Default::default(),
            try_blocks: Vec::new(),
            ic_size: None,
        }),
        annotations: Default::default(),
        param_annotations: Default::default(),
        debug: None,
    });
    let ext_fid = FuncId::new(36);

    // Strict `lift_file`, `lift_file_report`, and `lift_lossless` MUST reject with `BodylessMethodHasBody`.
    assert!(matches!(
        lift_file(&file),
        Err(LiftError::BodylessMethodHasBody)
    ));
    for parallel in [false, true] {
        let strict_opts = LiftOptions {
            parallel,
            forensic: false,
            ..LiftOptions::default()
        };
        assert!(matches!(
            lift_file_report(&file, &strict_opts),
            Err(LiftError::BodylessMethodHasBody)
        ));
        assert!(matches!(
            lift_lossless(&file, &strict_opts),
            Err(LiftError::BodylessMethodHasBody)
        ));
    }

    // Forensic mode strips the anomalous body with `DeclarationBodyStripped` and passes `verify_module`.
    for parallel in [false, true] {
        let forensic_opts = LiftOptions {
            parallel,
            forensic: true,
            ..LiftOptions::default()
        };
        let rep = lift_file_report(&file, &forensic_opts).expect("forensic lift_file_report");
        assert!(verify_module(&rep.module).is_ok());
        assert_eq!(
            rep.diagnostics,
            vec![LiftDiagnostic {
                func: ext_fid,
                method_offset: 0x7777,
                kind: LiftDiagnosticKind::DeclarationBodyStripped,
            }]
        );
        assert_eq!(rep.diagnostics[0].category(), "method_body");
        let ext_fd = &rep.module.functions[ext_fid.index()];
        assert!(ext_fd.is_external);
        assert!(ext_fd.blocks.is_empty());
        assert_eq!(ext_fd.params.len(), 1);

        let ll = lift_lossless(&file, &forensic_opts).expect("forensic lift_lossless");
        assert_eq!(ll.diagnostics, rep.diagnostics);
        assert!(verify_module(&ll.module).is_ok());
    }
}

#[test]
fn forensic_filters_invalid_try_and_catch_blocks_across_dynamic_and_static_sequential_and_parallel()
{
    // ── Part A: Dynamic `.abc` (>= 32 methods & >= 1,024 bytecodes) ──
    {
        let mut b = Builder::new();
        b.set_api(12, "");
        let cls = b.add_global_class();
        let proto_void = b.create_proto(Type::Void, &[]);

        let mut worker_insns = Vec::with_capacity(36);
        worker_insns.push(Bytecode::Ldai(Imm(1)));
        worker_insns.push(Bytecode::Sta(Reg(0)));
        for k in 0..16 {
            worker_insns.push(Bytecode::Ldai(Imm(k + 2)));
            worker_insns.push(Bytecode::Add2(Imm(0), Reg(0)));
        }
        worker_insns.push(Bytecode::Return);
        let worker_code = encode_dyn_isa(&worker_insns).expect("encode worker").code;

        for i in 0..36 {
            let name = format!("dyn_try_worker_{i:02}");
            b.class_add_method(
                cls,
                &name,
                proto_void,
                AccessFlags::STATIC,
                &worker_code,
                2,
                3,
            );
        }
        let mut file = decode(&b.finalize().expect("finalize")).expect("decode");
        let g_sid = *file.classes.keys().next().unwrap();

        // 4-instruction body (`len == 4`):
        // [0] ldai 1; [1] throw; [2] ldundefined; [3] returnundefined (handler at pc 2, len 2).
        let try_body_insns = vec![
            Bytecode::Ldai(Imm(1)),
            Bytecode::Throw,
            Bytecode::Ldundefined,
            Bytecode::Returnundefined,
        ];

        // Slot 2: 1 valid `TryBlock` + 1 empty `TryBlock` (`len: 0`) + 1 OOB `TryBlock` (`start: 1, len: 10`) -> `dropped_count: 2`.
        {
            let m2 = &mut file.classes.get_mut(&g_sid).unwrap().methods[2];
            m2.offset = 0x3200;
            m2.body = Some(MethodBody {
                num_vregs: 1,
                num_args: 3,
                code: MethodCode::Decoded(try_body_insns.clone()),
                entities: Default::default(),
                try_blocks: vec![
                    TryBlock {
                        start: 0,
                        len: 2,
                        catches: vec![CatchBlock {
                            type_class: None,
                            handler: 2,
                            len: 2,
                        }],
                    },
                    TryBlock {
                        start: 0,
                        len: 0,
                        catches: vec![CatchBlock {
                            type_class: None,
                            handler: 2,
                            len: 2,
                        }],
                    },
                    TryBlock {
                        start: 1,
                        len: 10,
                        catches: vec![CatchBlock {
                            type_class: None,
                            handler: 2,
                            len: 2,
                        }],
                    },
                ],
                ic_size: None,
            });
        }

        // Strict mode on Slot 2 alone -> `TryRangeOutOfBounds`.
        assert!(matches!(
            lift_file(&file),
            Err(LiftError::TryRangeOutOfBounds { .. })
        ));

        // Slot 5:
        // - `TryBlock` 0 (`[0..2)`) has 2 invalid catches (`handler: 99`, `handler: 2, len: 5`) -> both catches dropped, so `TryBlock` 0 is dropped too (`+2`).
        // - `TryBlock` 1 (`[0..2)`) has 1 valid catch (`handler: 2, len: 2`) and 1 OOB catch (`handler: 4, len: 0`) -> OOB catch dropped (`+1`), `TryBlock` 1 survives with 1 catch.
        // Total `dropped_count == 3`.
        {
            let mut catch_only_file = file.clone();
            catch_only_file.classes.get_mut(&g_sid).unwrap().methods[2]
                .body
                .as_mut()
                .unwrap()
                .try_blocks
                .truncate(1);
            let m5 = &mut catch_only_file.classes.get_mut(&g_sid).unwrap().methods[5];
            m5.offset = 0x3500;
            m5.body = Some(MethodBody {
                num_vregs: 1,
                num_args: 3,
                code: MethodCode::Decoded(try_body_insns.clone()),
                entities: Default::default(),
                try_blocks: vec![
                    TryBlock {
                        start: 0,
                        len: 2,
                        catches: vec![
                            CatchBlock {
                                type_class: None,
                                handler: 99,
                                len: 1,
                            },
                            CatchBlock {
                                type_class: None,
                                handler: 2,
                                len: 5,
                            },
                        ],
                    },
                    TryBlock {
                        start: 0,
                        len: 2,
                        catches: vec![
                            CatchBlock {
                                type_class: None,
                                handler: 2,
                                len: 2,
                            },
                            CatchBlock {
                                type_class: None,
                                handler: 4,
                                len: 0,
                            },
                        ],
                    },
                ],
                ic_size: None,
            });
            assert!(matches!(
                lift_file(&catch_only_file),
                Err(LiftError::CatchRangeOutOfBounds { .. })
            ));

            // Combine both Slot 2 and Slot 5 into `file`.
            file.classes.get_mut(&g_sid).unwrap().methods[5] =
                catch_only_file.classes[&g_sid].methods[5].clone();
        }

        let pre_try_counts: Vec<usize> = file
            .all_methods()
            .map(|(_, m)| m.body.as_ref().map_or(0, |b| b.try_blocks.len()))
            .collect();

        let seq = lift_file_report(
            &file,
            &LiftOptions {
                parallel: false,
                forensic: true,
                ..LiftOptions::default()
            },
        )
        .expect("dynamic forensic try/catch seq");
        let par = lift_file_report(
            &file,
            &LiftOptions {
                parallel: true,
                forensic: true,
                ..LiftOptions::default()
            },
        )
        .expect("dynamic forensic try/catch par");

        let post_try_counts: Vec<usize> = file
            .all_methods()
            .map(|(_, m)| m.body.as_ref().map_or(0, |b| b.try_blocks.len()))
            .collect();
        assert_eq!(pre_try_counts, post_try_counts, "&File must not be mutated");

        assert!(verify_module(&seq.module).is_ok());
        assert!(verify_module(&par.module).is_ok());
        assert_eq!(modules_structurally_eq(&seq.module, &par.module), Ok(()));

        let expected = vec![
            LiftDiagnostic {
                func: FuncId::new(2),
                method_offset: 0x3200,
                kind: LiftDiagnosticKind::InvalidExceptionHandlersFiltered { dropped_count: 2 },
            },
            LiftDiagnostic {
                func: FuncId::new(5),
                method_offset: 0x3500,
                kind: LiftDiagnosticKind::InvalidExceptionHandlersFiltered { dropped_count: 3 },
            },
        ];
        assert_eq!(seq.diagnostics, expected);
        assert_eq!(par.diagnostics, expected);
        assert_eq!(seq.diagnostics[0].category(), "exception_handler");
        assert_eq!(
            seq.diagnostics[0].to_string(),
            "ignored 2 out-of-bounds, empty-try, or handler-less try/catch entry(ies)"
        );
        assert_eq!(seq.module.functions[2].try_regions.len(), 1);
        assert_eq!(seq.module.functions[5].try_regions.len(), 1);
        assert_eq!(seq.module.functions[5].try_regions[0].catches.len(), 1);
    }

    // ── Part B: Static `0.1.0.7` `.abc` (>= 32 methods & >= 1,024 bytecodes) ──
    {
        let mut sb = StaticAbcBuilder::new();
        let err_cls = sb.add_external_class("Lstd/core/Exception;");
        let glob_cls = sb.add_class("LETSGLOBAL;", AccessFlags::PUBLIC);
        let p_work = sb.add_proto(StaticType::I32, &[StaticType::I32]);
        let p_try = sb.add_proto(StaticType::Void, &[StaticType::Reference(err_cls)]);

        let mut worker_insns = Vec::with_capacity(38);
        worker_insns.push(StaticBytecode::Lda(Reg(0)));
        worker_insns.push(StaticBytecode::Sta(Reg(0)));
        for k in 0..17 {
            worker_insns.push(StaticBytecode::Addi(Imm(k + 1)));
            worker_insns.push(StaticBytecode::Sta(Reg(0)));
        }
        worker_insns.push(StaticBytecode::Lda(Reg(0)));
        worker_insns.push(StaticBytecode::Return);

        for i in 0..34 {
            let name = format!("st_try_worker_{i:02}");
            let wm = sb.add_method(
                glob_cls,
                &name,
                p_work,
                AccessFlags::PUBLIC | AccessFlags::STATIC,
            );
            sb.method_set_body(wm, 1, 1, &worker_insns).unwrap();
        }
        for name in ["st_oob_try", "st_oob_catch"] {
            let tm = sb.add_method(
                glob_cls,
                name,
                p_try,
                AccessFlags::PUBLIC | AccessFlags::STATIC,
            );
            // 2 instructions: `[0] throw v0; [1] return.void`
            sb.method_set_body(
                tm,
                0,
                1,
                &[StaticBytecode::Throw(Reg(0)), StaticBytecode::ReturnVoid],
            )
            .unwrap();
        }

        let mut st_file = decode(&sb.finalize().expect("finalize static")).expect("decode static");
        let g_sid = st_file.strings.get("LETSGLOBAL;").unwrap();
        let err_sid = st_file.strings.get("Lstd/core/Exception;").unwrap();
        let phantom_sid = st_file
            .strings
            .get_or_intern("Lphantom/DroppedForensicCatchType;");

        let oob_try_sid = st_file.strings.get("st_oob_try").unwrap();
        let oob_catch_sid = st_file.strings.get("st_oob_catch").unwrap();
        let try_mi = st_file.classes[&g_sid]
            .methods
            .iter()
            .position(|m| m.name == oob_try_sid)
            .expect("st_oob_try method");
        let catch_mi = st_file.classes[&g_sid]
            .methods
            .iter()
            .position(|m| m.name == oob_catch_sid)
            .expect("st_oob_catch method");

        // `st_oob_try`: 1 valid `TryBlock` (`[0..1)` -> handler 1) + 1 empty `TryBlock` + 1 OOB `TryBlock` -> `dropped_count: 2`.
        {
            let m_try = &mut st_file.classes.get_mut(&g_sid).unwrap().methods[try_mi];
            m_try.offset = 0x4400;
            m_try.body.as_mut().unwrap().try_blocks = vec![
                TryBlock {
                    start: 0,
                    len: 1,
                    catches: vec![CatchBlock {
                        type_class: Some(err_sid),
                        handler: 1,
                        len: 1,
                    }],
                },
                TryBlock {
                    start: 0,
                    len: 0,
                    catches: vec![CatchBlock {
                        type_class: Some(phantom_sid),
                        handler: 1,
                        len: 1,
                    }],
                },
                TryBlock {
                    start: 0,
                    len: 9,
                    catches: vec![CatchBlock {
                        type_class: Some(phantom_sid),
                        handler: 1,
                        len: 1,
                    }],
                },
            ];
        }

        // Strict mode on OOB `TryBlock` -> `TryRangeOutOfBounds`.
        assert!(matches!(
            lift_static_file_with_options(&st_file, &LiftOptions::default()),
            Err(LiftError::TryRangeOutOfBounds { .. })
        ));

        // `st_oob_catch`: 1 `TryBlock` whose sole catch is OOB (`handler: 5`) -> dropped (`+1`), plus 1 `TryBlock` with 1 valid catch & 1 OOB catch (`len: 5`) -> (`+1`) => `dropped_count: 2`.
        {
            let mut catch_only = st_file.clone();
            catch_only.classes.get_mut(&g_sid).unwrap().methods[try_mi]
                .body
                .as_mut()
                .unwrap()
                .try_blocks
                .truncate(1);
            let m_catch = &mut catch_only.classes.get_mut(&g_sid).unwrap().methods[catch_mi];
            m_catch.offset = 0x4500;
            m_catch.body.as_mut().unwrap().try_blocks = vec![
                TryBlock {
                    start: 0,
                    len: 1,
                    catches: vec![CatchBlock {
                        type_class: Some(phantom_sid),
                        handler: 5,
                        len: 1,
                    }],
                },
                TryBlock {
                    start: 0,
                    len: 1,
                    catches: vec![
                        CatchBlock {
                            type_class: Some(err_sid),
                            handler: 1,
                            len: 1,
                        },
                        CatchBlock {
                            type_class: Some(phantom_sid),
                            handler: 1,
                            len: 5,
                        },
                    ],
                },
            ];
            assert!(matches!(
                lift_static_file_with_options(&catch_only, &LiftOptions::default()),
                Err(LiftError::CatchRangeOutOfBounds { .. })
            ));
            st_file.classes.get_mut(&g_sid).unwrap().methods[catch_mi] =
                catch_only.classes[&g_sid].methods[catch_mi].clone();
        }

        let seq = lift_file_report(
            &st_file,
            &LiftOptions {
                parallel: false,
                forensic: true,
                ..LiftOptions::default()
            },
        )
        .expect("static forensic try/catch seq");
        let par = lift_file_report(
            &st_file,
            &LiftOptions {
                parallel: true,
                forensic: true,
                ..LiftOptions::default()
            },
        )
        .expect("static forensic try/catch par");

        assert!(verify_module(&seq.module).is_ok());
        assert!(verify_module(&par.module).is_ok());
        assert_eq!(modules_structurally_eq(&seq.module, &par.module), Ok(()));

        // Note: `Lstd/core/Exception;` has 0 methods, so `LETSGLOBAL;` method indices equal `FuncId`s;
        // diagnostics are sorted by ascending `FuncId`.
        let mut expected = vec![
            LiftDiagnostic {
                func: FuncId::new(try_mi as u32),
                method_offset: 0x4400,
                kind: LiftDiagnosticKind::InvalidExceptionHandlersFiltered { dropped_count: 2 },
            },
            LiftDiagnostic {
                func: FuncId::new(catch_mi as u32),
                method_offset: 0x4500,
                kind: LiftDiagnosticKind::InvalidExceptionHandlersFiltered { dropped_count: 2 },
            },
        ];
        expected.sort_by_key(|d| d.func.raw());
        assert_eq!(seq.diagnostics, expected);
        assert_eq!(par.diagnostics, expected);
        assert!(
            seq.module
                .sym
                .get("Lphantom/DroppedForensicCatchType;")
                .is_none(),
            "dropped forensic catch type_class must not register phantom stub classes in Pass 1b"
        );
    }
}

#[test]
fn static_unedited_method_in_external_class_with_false_method_is_external_rewrites_losslessly() {
    let mut sb = StaticAbcBuilder::new();
    let ext_cls = sb.add_external_class("Lext/HostApi;");
    let glob_cls = sb.add_class("LETSGLOBAL;", AccessFlags::PUBLIC);
    let p_ping = sb.add_proto(StaticType::I32, &[StaticType::I32]);
    let ext_m = sb.add_external_method(
        ext_cls,
        "ping",
        p_ping,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    let main_m = sb.add_method(
        glob_cls,
        "entry",
        p_ping,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    sb.method_set_body(
        main_m,
        0,
        1,
        &[
            StaticBytecode::CallShort(ext_m.entity_id(), Reg(0), Reg(0)),
            StaticBytecode::Return,
        ],
    )
    .unwrap();

    let mut file = decode(&sb.finalize().expect("finalize static")).expect("decode static");
    let ext_sid = file.strings.get("Lext/HostApi;").expect("ext class sid");
    {
        let cls = file.classes.get_mut(&ext_sid).expect("ext class");
        assert!(cls.is_external);
        // Construct the exact wire mismatch where an external class (`cls.is_external = true`)
        // holds an unedited method record with `method.is_external = false`.
        cls.methods[0].is_external = false;
    }

    let lifted = lift_lossless(&file, &LiftOptions::default()).expect("lift_lossless");
    assert!(verify_module(&lifted.module).is_ok());

    let lowered =
        lower_lossless(&lifted, file.version, LowerOptions::default()).expect("lower_lossless");
    let lowered_bytes = encode(&lowered).expect("encode lower_lossless");
    let lowered_decoded = decode(&lowered_bytes).expect("decode lower_lossless");
    let low_ext_sid = lowered_decoded.strings.get("Lext/HostApi;").unwrap();
    assert!(lowered_decoded.classes[&low_ext_sid].is_external);
    assert!(lowered_decoded.classes[&low_ext_sid].methods[0].is_external);

    let rewritten =
        rewrite_lossless(&lifted, &file, LowerOptions::default()).expect("rewrite_lossless");
    let rewritten_bytes = encode(&rewritten).expect("encode rewrite_lossless");
    let rewritten_decoded = decode(&rewritten_bytes).expect("decode rewrite_lossless");
    let rew_ext_sid = rewritten_decoded.strings.get("Lext/HostApi;").unwrap();
    assert!(rewritten_decoded.classes[&rew_ext_sid].is_external);
    assert!(rewritten_decoded.classes[&rew_ext_sid].methods[0].is_external);
}

#[test]
fn forensic_counts_handlerless_try_blocks_preserves_zero_len_catches_and_hashes_diagnostics() {
    use std::collections::HashSet;

    let forensic_opts = LiftOptions {
        parallel: false,
        forensic: true,
        ..LiftOptions::default()
    };

    // 1. Dynamic `.abc`:
    //    - Method 0 (`handlerless_try`): in-bounds `TryBlock` (`[0..2)`) with `catches: Vec::new()`
    //      -> forensic mode drops it with `InvalidExceptionHandlersFiltered { dropped_count: 1 }`.
    //    - Method 1 (`zero_len_catch_extent`): in-bounds `TryBlock` (`[0..2)`) with valid
    //      `CatchBlock { handler: 2, len: 0 }` (`cb.handler < bytecodes.len()`)
    //      -> forensic mode preserves the `TryRegion` with `0` diagnostics!
    {
        let mut b = Builder::new();
        b.set_api(12, "");
        let cls = b.add_global_class();
        let proto = b.create_proto(Type::Void, &[]);
        let body_insns = [
            Bytecode::Ldai(Imm(1)),
            Bytecode::Throw,
            Bytecode::Ldundefined,
            Bytecode::Returnundefined,
        ];
        let code = encode_dyn_isa(&body_insns).unwrap().code;
        b.class_add_method(
            cls,
            "a_handlerless_try",
            proto,
            AccessFlags::STATIC,
            &code,
            1,
            3,
        );
        b.class_add_method(
            cls,
            "b_zero_len_catch_extent",
            proto,
            AccessFlags::STATIC,
            &code,
            1,
            3,
        );
        let mut dyn_file = decode(&b.finalize().unwrap()).unwrap();
        let g_sid = *dyn_file.classes.keys().next().unwrap();
        {
            let methods = &mut dyn_file.classes.get_mut(&g_sid).unwrap().methods;
            methods[0].offset = 0x5100;
            methods[0].body.as_mut().unwrap().try_blocks = vec![TryBlock {
                start: 0,
                len: 2,
                catches: Vec::new(),
            }];
            methods[1].offset = 0x5200;
            methods[1].body.as_mut().unwrap().try_blocks = vec![TryBlock {
                start: 0,
                len: 2,
                catches: vec![CatchBlock {
                    type_class: None,
                    handler: 2,
                    len: 0,
                }],
            }];
        }

        // Strict mode sweeps the catch-less `TryRegion` while keeping Method 1's valid `len: 0` catch.
        let strict_mod = lift_file(&dyn_file).expect("strict lift dynamic handlerless try");
        assert!(verify_module(&strict_mod).is_ok());
        assert!(strict_mod.functions[0].try_regions.is_empty());
        assert_eq!(strict_mod.functions[1].try_regions.len(), 1);

        // Forensic mode explicitly reports `InvalidExceptionHandlersFiltered { dropped_count: 1 }`
        // for Method 0 while preserving Method 1's `len: 0` catch with zero diagnostics.
        let rep = lift_file_report(&dyn_file, &forensic_opts).expect("forensic dynamic lift");
        assert!(verify_module(&rep.module).is_ok());
        let expected_diag = LiftDiagnostic {
            func: FuncId::new(0),
            method_offset: 0x5100,
            kind: LiftDiagnosticKind::InvalidExceptionHandlersFiltered { dropped_count: 1 },
        };
        assert_eq!(rep.diagnostics, vec![expected_diag]);
        assert_eq!(
            rep.diagnostics[0].to_string(),
            "ignored 1 out-of-bounds, empty-try, or handler-less try/catch entry(ies)"
        );
        assert!(rep.module.functions[0].try_regions.is_empty());
        assert_eq!(rep.module.functions[1].try_regions.len(), 1);
        assert_eq!(rep.module.functions[1].try_regions[0].catches.len(), 1);

        // Verify `LiftDiagnostic: Hash` deduplicates identical diagnostics in a `HashSet`.
        let mut set = HashSet::new();
        assert!(set.insert(expected_diag));
        assert!(!set.insert(expected_diag));
        assert_eq!(set.len(), 1);
    }

    // 2. Static `0.1.0.7` `.abc`:
    //    - `a_handlerless_try`: in-bounds `TryBlock` (`[0..1)`) with `catches: Vec::new()`
    //      -> forensic mode emits `InvalidExceptionHandlersFiltered { dropped_count: 1 }`.
    //    - `b_zero_len_catch_extent`: in-bounds `TryBlock` (`[0..1)`) with valid
    //      `CatchBlock { handler: 1, len: 0 }` (matching `static_lower`'s canonical `len: 0` emission)
    //      -> forensic mode preserves the `TryRegion` with `0` diagnostics!
    {
        let mut sb = StaticAbcBuilder::new();
        let err_cls = sb.add_external_class("Lstd/core/Exception;");
        let glob_cls = sb.add_class("LETSGLOBAL;", AccessFlags::PUBLIC);
        let p_try = sb.add_proto(StaticType::Void, &[StaticType::Reference(err_cls)]);
        for name in ["a_handlerless_try", "b_zero_len_catch_extent"] {
            let m = sb.add_method(
                glob_cls,
                name,
                p_try,
                AccessFlags::PUBLIC | AccessFlags::STATIC,
            );
            sb.method_set_body(
                m,
                0,
                1,
                &[StaticBytecode::Throw(Reg(0)), StaticBytecode::ReturnVoid],
            )
            .unwrap();
        }
        let mut st_file = decode(&sb.finalize().unwrap()).unwrap();
        let g_sid = st_file.strings.get("LETSGLOBAL;").unwrap();
        let err_sid = st_file.strings.get("Lstd/core/Exception;").unwrap();
        {
            let methods = &mut st_file.classes.get_mut(&g_sid).unwrap().methods;
            methods[0].offset = 0x6100;
            methods[0].body.as_mut().unwrap().try_blocks = vec![TryBlock {
                start: 0,
                len: 1,
                catches: Vec::new(),
            }];
            methods[1].offset = 0x6200;
            methods[1].body.as_mut().unwrap().try_blocks = vec![TryBlock {
                start: 0,
                len: 1,
                catches: vec![CatchBlock {
                    type_class: Some(err_sid),
                    handler: 1,
                    len: 0,
                }],
            }];
        }

        let strict_st = lift_static_file_with_options(&st_file, &LiftOptions::default())
            .expect("strict static handlerless try");
        assert!(verify_module(&strict_st).is_ok());
        assert!(strict_st.functions[0].try_regions.is_empty());
        assert_eq!(strict_st.functions[1].try_regions.len(), 1);

        let rep_st = lift_file_report(&st_file, &forensic_opts).expect("forensic static lift");
        assert!(verify_module(&rep_st.module).is_ok());
        assert_eq!(
            rep_st.diagnostics,
            vec![LiftDiagnostic {
                func: FuncId::new(0),
                method_offset: 0x6100,
                kind: LiftDiagnosticKind::InvalidExceptionHandlersFiltered { dropped_count: 1 },
            }]
        );
        assert!(rep_st.module.functions[0].try_regions.is_empty());
        assert_eq!(rep_st.module.functions[1].try_regions.len(), 1);
        assert_eq!(rep_st.module.functions[1].try_regions[0].catches.len(), 1);
    }
}
