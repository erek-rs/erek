//! Pure-Rust L1 integration tests for `LiftOptions::forensic`, structured
//! [`LiftDiagnostic`] reporting, [`lift_hbc_report`], and opt-in
//! [`BytecodeProvenance`] (`InstId -> BytecodeSpan`) capture (`N20`).

use std::collections::HashSet;

use erek_hbc::debug::{FunctionDebugOffsets, ScopeDescEntry};
use erek_hbc::isa::{HbcBuiltin, HbcOp, HbcVersion, Label, Reg, StringId};
use erek_hbc::{
    DecodeMode, DecodeOptions, ExceptionHandlerInfo, FunctionSpec, HbcBuilder, HbcDebugInfo,
    HbcFile, HbcString, LabelExceptionHandler, ProhibitInvoke,
};
use erek_hbc_ir::{
    LiftDiagnostic, LiftDiagnosticKind, LiftError, LiftOptions, LiftOutput, lift_hbc_report,
    lift_hbc_with_options,
};
use erek_ir::ssa_build::CfgError;
use erek_ir::{
    BytecodeSpan, ConstView, FrameAbi, FuncId, InstId, Modifiers, Op, modules_structurally_eq,
    verify_module,
};

fn lift_report_both_and_verify(hbc: &HbcFile, forensic: bool, capture_spans: bool) -> LiftOutput {
    let before = hbc.clone();
    let par = lift_hbc_report(
        hbc,
        LiftOptions {
            retain_tail_capacity: false,
            parallel: true,
            forensic,
            capture_bytecode_spans: capture_spans,
            ..LiftOptions::default()
        },
    )
    .expect("parallel lift_hbc_report");
    assert_eq!(hbc, &before, "lift_hbc_report must never mutate &HbcFile");

    let rep_par = verify_module(&par.module);
    assert!(
        rep_par.is_ok(),
        "parallel verify_module failed: {:?}",
        rep_par.errors
    );

    let seq = lift_hbc_report(
        hbc,
        LiftOptions {
            retain_tail_capacity: false,
            parallel: false,
            forensic,
            capture_bytecode_spans: capture_spans,
            ..LiftOptions::default()
        },
    )
    .expect("sequential lift_hbc_report");
    assert_eq!(hbc, &before, "lift_hbc_report must never mutate &HbcFile");

    let rep_seq = verify_module(&seq.module);
    assert!(
        rep_seq.is_ok(),
        "sequential verify_module failed: {:?}",
        rep_seq.errors
    );

    modules_structurally_eq(&par.module, &seq.module)
        .expect("N20 parallel vs sequential Module structural equality");
    assert_eq!(
        par.diagnostics, seq.diagnostics,
        "N20 parallel vs sequential LiftDiagnostic equality"
    );
    assert_eq!(
        par.bytecode_spans, seq.bytecode_spans,
        "N20 parallel vs sequential BytecodeProvenance equality"
    );

    par
}

#[test]
fn forensic_empty_and_unlinked_bodies_degrade_non_mutatingly_and_match_seq_par() {
    let mut b = HbcBuilder::new(HbcVersion::V96);
    let g_name = b.add_identifier("global");
    let unlinked_name = b.add_identifier("brokenUnlinked");
    let empty_name = b.add_identifier("brokenEmpty");
    let healthy_name = b.add_identifier("healthyPeer");

    b.add_function(FunctionSpec::new(
        g_name,
        1,
        10,
        vec![
            HbcOp::CreateEnvironment { dst: Reg(0) },
            HbcOp::CreateClosure {
                dst: Reg(1),
                env: Reg(0),
                func_id: erek_hbc::isa::FunctionId(1),
            },
            HbcOp::CreateClosure {
                dst: Reg(2),
                env: Reg(0),
                func_id: erek_hbc::isa::FunctionId(2),
            },
            HbcOp::CreateClosure {
                dst: Reg(3),
                env: Reg(0),
                func_id: erek_hbc::isa::FunctionId(3),
            },
            HbcOp::Ret { value: Reg(3) },
        ],
    ));

    // fn1: initially valid with debug locations & exception handlers, then mutated
    // below into an unlinked forensic function with stale handlers/debug offsets.
    let mut fn1_spec = FunctionSpec::new(
        unlinked_name,
        3,
        6,
        vec![
            HbcOp::Jmp { target: Label(1) },
            HbcOp::LoadConstUndefined { dst: Reg(0) },
            HbcOp::Ret { value: Reg(0) },
            HbcOp::Catch { dst: Reg(1) },
            HbcOp::Ret { value: Reg(1) },
        ],
    );
    fn1_spec
        .label_exception_handlers
        .push(LabelExceptionHandler {
            start: Label(0),
            end: Label(2),
            target: Label(3),
        });
    fn1_spec.debug_offsets = Some(FunctionDebugOffsets {
        source_locations: None,
        lexical_or_scope_data: Some(0),
        textified_callees: None,
    });
    b.add_function(fn1_spec);

    // fn2: strict 4-param function whose instructions will be cleared (`forensic_unlinked = None`).
    let mut fn2_spec = FunctionSpec::new(
        empty_name,
        4,
        6,
        vec![
            HbcOp::LoadConstInt {
                dst: Reg(0),
                value: 7,
            },
            HbcOp::Ret { value: Reg(0) },
        ],
    );
    fn2_spec.strict_mode = true;
    fn2_spec.debug_offsets = Some(FunctionDebugOffsets {
        source_locations: None,
        lexical_or_scope_data: Some(0),
        textified_callees: None,
    });
    b.add_function(fn2_spec);

    // fn3: healthy sibling function that must lift untouched alongside degraded stubs.
    b.add_function(FunctionSpec::new(
        healthy_name,
        2,
        4,
        vec![
            HbcOp::LoadParam {
                dst: Reg(0),
                param_idx: 1,
            },
            HbcOp::LoadConstInt {
                dst: Reg(1),
                value: 42,
            },
            HbcOp::Add {
                dst: Reg(0),
                lhs: Reg(0),
                rhs: Reg(1),
            },
            HbcOp::Ret { value: Reg(0) },
        ],
    ));

    b.set_debug_info(HbcDebugInfo {
        filenames: vec![HbcString::from_latin1(b"forensic_bundle.js", false, None)],
        file_regions: Vec::new(),
        function_locations: Vec::new(),
        lexical_entries: Vec::new(),
        scope_descriptors: vec![ScopeDescEntry {
            offset: 0,
            parent_scope_offset: None,
            is_inner_scope: false,
            is_dynamic: false,
            raw_flags: 0,
            variable_names: vec!["stale_var".to_owned()],
        }],
        textified_callees: Vec::new(),
    });

    let mut raw = b.build().expect("build 4-fn hbc");
    let clean = HbcFile::decode(&raw).expect("decode clean hbc");

    // 1) Real byte-corrupted `.hbc` decoded via `DecodeMode::Forensic` (`fn1` falls back
    //    to `forensic_unlinked: Some(...)` with `instructions: []`).
    let fn1_file_off = clean.functions[1].offset;
    raw[(fn1_file_off as usize) + 1] = 0x7F; // corrupt Jmp target displacement
    let mut forensic_hbc = HbcFile::decode_with_options(
        &raw,
        DecodeOptions {
            mode: DecodeMode::Forensic,
            ..DecodeOptions::default()
        },
    )
    .expect("DecodeMode::Forensic must decode");
    assert!(forensic_hbc.functions[1].instructions.is_empty());
    assert!(forensic_hbc.functions[1].forensic_unlinked.is_some());

    // Also make `fn2` an empty-instruction body (`forensic_unlinked == None`) with a
    // stale out-of-bounds exception handler so both empty and unlinked paths are tested.
    let fn2_file_off = forensic_hbc.functions[2].offset;
    forensic_hbc.functions[2].instructions.clear();
    forensic_hbc.functions[2].forensic_unlinked = None;
    forensic_hbc.functions[2]
        .exception_handlers
        .push(ExceptionHandlerInfo {
            start: 3,
            end: 99,
            target: 77,
        });

    // Strict mode (`forensic: false`) rejects in both sequential and parallel modes.
    for parallel in [false, true] {
        let err = lift_hbc_with_options(
            &forensic_hbc,
            LiftOptions {
                parallel,
                forensic: false,
                ..LiftOptions::default()
            },
        )
        .expect_err("strict lift must reject unlinked/empty functions");
        assert!(
            matches!(err, LiftError::UnlinkedForensicFunction { func_id } if func_id.0 == 1),
            "expected UnlinkedForensicFunction for fn1 (parallel={parallel}), got {err:?}"
        );
    }

    // Strict mode on an empty body alone (`forensic_unlinked: None`) rejects with `EmptyBytecode`.
    let mut empty_only = clean;
    empty_only.functions[2].instructions.clear();
    for parallel in [false, true] {
        let err = lift_hbc_with_options(
            &empty_only,
            LiftOptions {
                parallel,
                forensic: false,
                ..LiftOptions::default()
            },
        )
        .expect_err("strict lift must reject empty Legacy function body");
        assert!(
            matches!(
                err,
                LiftError::Cfg {
                    func_id,
                    source: CfgError::EmptyBytecode
                } if func_id.0 == 2
            ),
            "expected CfgError::EmptyBytecode for fn2 (parallel={parallel}), got {err:?}"
        );
    }

    // Forensic mode (`forensic: true`) recovers both `fn1` and `fn2` deterministically!
    let report = lift_report_both_and_verify(&forensic_hbc, true, false);
    assert!(report.bytecode_spans.is_none());
    assert_eq!(
        report.diagnostics,
        vec![
            LiftDiagnostic {
                func: FuncId::new(1),
                function_offset: fn1_file_off,
                kind: LiftDiagnosticKind::EmptyOrUnlinkedBodyStubbed { hbc_func_id: 1 },
            },
            LiftDiagnostic {
                func: FuncId::new(2),
                function_offset: fn2_file_off,
                kind: LiftDiagnosticKind::EmptyOrUnlinkedBodyStubbed { hbc_func_id: 2 },
            },
        ]
    );
    assert_eq!(report.diagnostics[0].category(), "function_body");
    assert_eq!(
        report.diagnostics[0].to_string(),
        "empty or unlinked bytecode body in fn1 degraded to return-undefined stub"
    );
    assert_eq!(
        report.diagnostics[1].to_string(),
        "empty or unlinked bytecode body in fn2 degraded to return-undefined stub"
    );

    // Verify stubbed IR bodies (`fn1` has 3 params, `fn2` has 4 params + STRICT, both 1-block
    // `LoadConst(Undefined) -> Return(Some(undef))`, zero `try_regions`, ignored `debug_offsets`).
    for (fid_raw, expected_params, expect_strict) in [(1u32, 3usize, false), (2u32, 4usize, true)] {
        let fd = report
            .module
            .func(FuncId::new(fid_raw))
            .expect("stubbed FunctionData");
        assert_eq!(fd.frame_abi, FrameAbi::HERMES_DEFAULT);
        assert_eq!(fd.params.len(), expected_params);
        assert_eq!(fd.modifiers.contains(Modifiers::STRICT), expect_strict);
        assert!(fd.try_regions.is_empty());
        assert!(fd.debug.is_none());
        assert_eq!(fd.blocks.len(), 1);

        let blk = report.module.block(fd.blocks[0]).expect("stub entry block");
        assert_eq!(blk.insts.len(), 2);
        let i0 = report.module.inst(blk.insts[0]).expect("LoadConst");
        let i1 = report.module.inst(blk.insts[1]).expect("Return");
        assert_eq!(i0.loc, None);
        assert_eq!(i1.loc, None);
        let Op::LoadConst(cid) = i0.op else {
            panic!("expected Op::LoadConst(Undefined), got {:?}", i0.op);
        };
        assert_eq!(report.module.consts.get(cid), Some(ConstView::Undefined));
        assert_eq!(
            i1.op,
            Op::Return {
                value: Some(i0.result.expect("LoadConst result"))
            }
        );
    }

    // Healthy `fn3` retained its real `Add` instruction.
    let fn3 = report.module.func(FuncId::new(3)).expect("healthy fn3");
    let fn3_has_add = fn3.blocks.iter().any(|&bb| {
        report
            .module
            .block(bb)
            .expect("block")
            .insts
            .iter()
            .any(|&iid| {
                matches!(
                    report.module.inst(iid).expect("inst").op,
                    Op::BinaryOp {
                        op: erek_ir::BinOp::Add,
                        ..
                    }
                )
            })
    });
    assert!(fn3_has_add, "healthy sibling fn3 must preserve its IR body");
}

#[test]
fn forensic_invalid_exception_handlers_filter_on_the_fly_while_keeping_valid_handlers() {
    let mut b = HbcBuilder::new(HbcVersion::V99);
    let g_name = b.add_identifier("global");
    let mixed_eh_name = b.add_identifier("mixedHandlers");
    let all_bad_eh_name = b.add_identifier("allBadHandlers");
    let prop_name = b.add_identifier("payload");

    b.add_function(FunctionSpec::new(
        g_name,
        1,
        4,
        vec![
            HbcOp::LoadConstUndefined { dst: Reg(0) },
            HbcOp::Ret { value: Reg(0) },
        ],
    ));

    // fn1: 1 valid `try/catch` handler plus 4 malformed rows injected post-decode.
    let mut fn1_spec = FunctionSpec::new(
        mixed_eh_name,
        2,
        6,
        vec![
            HbcOp::LoadParam {
                dst: Reg(0),
                param_idx: 1,
            },
            HbcOp::GetById {
                dst: Reg(1),
                obj: Reg(0),
                cache_idx: 0,
                name_id: prop_name,
            },
            HbcOp::Ret { value: Reg(1) },
            HbcOp::Catch { dst: Reg(2) },
            HbcOp::Ret { value: Reg(2) },
        ],
    );
    fn1_spec
        .label_exception_handlers
        .push(LabelExceptionHandler {
            start: Label(0),
            end: Label(2),
            target: Label(3),
        });
    b.add_function(fn1_spec);

    // fn2: non-empty function that will receive 1 unaligned exception handler row.
    b.add_function(FunctionSpec::new(
        all_bad_eh_name,
        2,
        4,
        vec![
            HbcOp::LoadParam {
                dst: Reg(0),
                param_idx: 1,
            },
            HbcOp::LoadConstInt {
                dst: Reg(1),
                value: 99,
            },
            HbcOp::Add {
                dst: Reg(0),
                lhs: Reg(0),
                rhs: Reg(1),
            },
            HbcOp::Ret { value: Reg(0) },
        ],
    ));

    let mut hbc = HbcFile::decode(&b.build().expect("build v99 hbc")).expect("decode v99 hbc");
    let fn1_off = hbc.functions[1].offset;
    let fn1_bc_sz = hbc.functions[1].bytecode_size_in_bytes;
    let valid_target = hbc.functions[1].exception_handlers[0].target;

    // Inject 4 distinct invalid handler shapes into `fn1`:
    // 1. `start > end`
    hbc.functions[1]
        .exception_handlers
        .push(ExceptionHandlerInfo {
            start: valid_target,
            end: 0,
            target: valid_target,
        });
    // 2. `end > bc_sz`
    hbc.functions[1]
        .exception_handlers
        .push(ExceptionHandlerInfo {
            start: 0,
            end: fn1_bc_sz + 4,
            target: valid_target,
        });
    // 3. `target == bc_sz` (`target < bc_sz` violated even though `idx_ok(bc_sz)` is true for `end`)
    hbc.functions[1]
        .exception_handlers
        .push(ExceptionHandlerInfo {
            start: 0,
            end: fn1_bc_sz,
            target: fn1_bc_sz,
        });
    // 4. mid-instruction unaligned `start` byte offset (`byte_offset == 1` inside `LoadParam`)
    hbc.functions[1]
        .exception_handlers
        .push(ExceptionHandlerInfo {
            start: 1,
            end: fn1_bc_sz,
            target: valid_target,
        });

    // Inject 1 mid-instruction unaligned `target` into `fn2`:
    let fn2_off = hbc.functions[2].offset;
    let fn2_bc_sz = hbc.functions[2].bytecode_size_in_bytes;
    hbc.functions[2]
        .exception_handlers
        .push(ExceptionHandlerInfo {
            start: 0,
            end: fn2_bc_sz,
            target: 1,
        });

    // Strict mode (`forensic: false`) rejects in both sequential and parallel modes.
    for parallel in [false, true] {
        let err = lift_hbc_with_options(
            &hbc,
            LiftOptions {
                parallel,
                forensic: false,
                ..LiftOptions::default()
            },
        )
        .expect_err("strict lift must reject invalid exception handlers");
        assert!(
            matches!(err, LiftError::InvalidExceptionHandler { .. }),
            "expected InvalidExceptionHandler (parallel={parallel}), got {err:?}"
        );
    }

    // Forensic mode (`forensic: true`) filters the invalid rows on the fly without mutating `hbc`.
    let report = lift_report_both_and_verify(&hbc, true, false);
    assert_eq!(hbc.functions[1].exception_handlers.len(), 5);
    assert_eq!(hbc.functions[2].exception_handlers.len(), 1);
    assert_eq!(
        report.diagnostics,
        vec![
            LiftDiagnostic {
                func: FuncId::new(1),
                function_offset: fn1_off,
                kind: LiftDiagnosticKind::InvalidExceptionHandlersFiltered {
                    hbc_func_id: 1,
                    dropped_count: 4,
                },
            },
            LiftDiagnostic {
                func: FuncId::new(2),
                function_offset: fn2_off,
                kind: LiftDiagnosticKind::InvalidExceptionHandlersFiltered {
                    hbc_func_id: 2,
                    dropped_count: 1,
                },
            },
        ]
    );
    assert_eq!(report.diagnostics[0].category(), "exception_handler");
    assert_eq!(
        report.diagnostics[0].to_string(),
        "ignored 4 out-of-bounds or unaligned exception handler(s) in fn1"
    );
    assert_eq!(
        report.diagnostics[1].to_string(),
        "ignored 1 out-of-bounds or unaligned exception handler(s) in fn2"
    );

    // `fn1` preserved its 1 valid `try` region; `fn2` dropped its sole invalid handler.
    assert_eq!(
        report
            .module
            .func(FuncId::new(1))
            .expect("fn1")
            .try_regions
            .len(),
        1
    );
    assert!(
        report
            .module
            .func(FuncId::new(2))
            .expect("fn2")
            .try_regions
            .is_empty()
    );
}

#[test]
fn bytecode_span_provenance_opt_in_covers_compound_diamonds_phis_and_helpers_n20() {
    let mut b = HbcBuilder::new(HbcVersion::V99);
    let g_name = b.add_identifier("global");
    let iter_fn_name = b.add_identifier("iterAndDiamond");
    let loop_fn_name = b.add_identifier("loopPhiAndHelper");
    let export_all_idx = HbcBuiltin::HermesBuiltinExportAll
        .to_index(HbcVersion::V99)
        .expect("exportAll builtin in v99");

    // fn0 (`global`): invokes `HermesBuiltin.exportAll` (reserving synthesized
    // `__erek_hbc_export_all` helper at `FuncId(3)`!) and returns `CoerceThisNS` diamond.
    b.add_function(FunctionSpec::new(
        g_name,
        2,
        14,
        vec![
            HbcOp::NewObject { dst: Reg(0) },
            HbcOp::LoadParam {
                dst: Reg(1),
                param_idx: 1,
            },
            // Stage SHLocals outgoing call frame for `CallBuiltin(exportAll, argc=3)`:
            // `frame_size = 14`, `v99` `call_arg_reg_for(V99, 14, k)`:
            // `this` (undefined) -> r13, `arg0` -> r12, `arg1` -> r11
            HbcOp::LoadConstUndefined { dst: Reg(13) },
            HbcOp::Mov {
                dst: Reg(12),
                src: Reg(0),
            },
            HbcOp::Mov {
                dst: Reg(11),
                src: Reg(1),
            },
            HbcOp::CallBuiltin {
                dst: Reg(2),
                builtin_idx: export_all_idx,
                argc: 3,
            },
            HbcOp::CoerceThisNS {
                dst: Reg(3),
                src: Reg(1),
            },
            HbcOp::Ret { value: Reg(3) },
        ],
    ));

    // fn1: `IteratorBegin` (compound 2-IR op: `GetIterator` + `LoadProp("next")`),
    // `IteratorNext` (multi-block diamond + 2 continuation `Phi`s),
    // `IteratorClose` (multi-block void diamond), and `TypeOfIs` (multi-clause diamond).
    b.add_function(FunctionSpec::new(
        iter_fn_name,
        2,
        8,
        vec![
            HbcOp::LoadParam {
                dst: Reg(1),
                param_idx: 1,
            },
            HbcOp::IteratorBegin {
                iter_or_idx: Reg(2),
                source_or_next: Reg(1),
            },
            HbcOp::IteratorNext {
                dst: Reg(3),
                iter_or_idx: Reg(2),
                source_or_next: Reg(1),
            },
            HbcOp::IteratorClose {
                iter_or_idx: Reg(2),
                ignore_inner_exception: false,
            },
            // Multi-clause `TypeOfIs`: `String (1<<2) | Number (1<<5) = 0x24`
            HbcOp::TypeOfIs {
                dst: Reg(4),
                src: Reg(3),
                types_mask: 0x24,
            },
            HbcOp::Ret { value: Reg(4) },
        ],
    ));

    // fn2: real loop header producing Braun `Op::Phi`s + V1 `ThrowIfUndefined`
    // (compound helper call `DefineFunc` + `AllocClosure` + `Call` to synthesized
    // `__erek_hbc_throw_if_undef`!).
    b.add_function(FunctionSpec::new(
        loop_fn_name,
        2,
        6,
        vec![
            HbcOp::LoadParam {
                dst: Reg(0),
                param_idx: 1,
            },
            HbcOp::LoadConstInt {
                dst: Reg(1),
                value: 0,
            },
            // Loop header (pc = 2):
            HbcOp::JGreaterEqual {
                target: Label(6),
                lhs: Reg(1),
                rhs: Reg(0),
            },
            HbcOp::ThrowIfUndefined {
                dst: Reg(2),
                src: Reg(1),
            },
            HbcOp::Inc {
                dst: Reg(1),
                src: Reg(2),
            },
            HbcOp::Jmp { target: Label(2) },
            // Exit (pc = 6):
            HbcOp::Ret { value: Reg(1) },
        ],
    ));

    let hbc = HbcFile::decode(&b.build().expect("build v99")).expect("decode v99");
    assert_eq!(hbc.functions.len(), 3);

    // 1) Opt-out (`capture_bytecode_spans: false`) allocates zero provenance and produces
    //    the exact same SSA `Module` as `capture_bytecode_spans: true`.
    let out_off = lift_report_both_and_verify(&hbc, false, false);
    assert!(out_off.bytecode_spans.is_none());
    assert!(out_off.diagnostics.is_empty());

    // 2) Opt-in (`capture_bytecode_spans: true`) matches bit-for-bit across `parallel: true`
    //    and `parallel: false` (`N20`).
    let out_on = lift_report_both_and_verify(&hbc, false, true);
    modules_structurally_eq(&out_off.module, &out_on.module)
        .expect("capture_bytecode_spans must never alter lifted Module");

    let prov = out_on
        .bytecode_spans
        .as_ref()
        .expect("bytecode_spans populated when capture_bytecode_spans is true");
    assert!(prov.span_count() > 0);

    // Also verify `retain_tail_capacity: true` yields the exact same logical provenance entries.
    let out_retained = lift_hbc_report(
        &hbc,
        LiftOptions {
            retain_tail_capacity: true,
            parallel: true,
            capture_bytecode_spans: true,
            ..LiftOptions::default()
        },
    )
    .expect("lift with retain_tail_capacity");
    assert_eq!(
        prov.iter().collect::<Vec<_>>(),
        out_retained
            .bytecode_spans
            .as_ref()
            .expect("retained spans")
            .iter()
            .collect::<Vec<_>>()
    );

    // Build exact set of valid `BytecodeSpan`s per container function (`0..3`) directly
    // from `HbcFunction::instructions`.
    let mut valid_spans_per_fn: Vec<HashSet<BytecodeSpan>> = Vec::with_capacity(3);
    for (fi, func) in hbc.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        let spans = func
            .instructions
            .iter()
            .map(|inst| {
                BytecodeSpan::new(
                    fid,
                    inst.byte_offset,
                    inst.byte_offset.saturating_add(u32::from(inst.byte_len)),
                )
            })
            .collect();
        valid_spans_per_fn.push(spans);
    }

    // Collect live instructions per function and verify universal invariants:
    // - Every `Entry` in `prov` belongs to a live `InstId` in `0..3` and matches an exact
    //   `DecodedInst` `[byte_offset, byte_offset + byte_len)`.
    // - Every `Op::Phi` (both Braun loop `Phi`s and diamond join `Phi`s) carries `None`.
    // - Every instruction in synthesized `__erek_hbc_*` helper functions (`fi >= 3`) carries `None`.
    assert!(
        out_on.module.functions.len() >= 5,
        "expected >= 2 synthesized __erek_hbc_* helpers, got {}",
        out_on.module.functions.len()
    );

    let mut live_owner = vec![None; out_on.module.insts.len()];
    let mut total_phis = 0usize;
    let mut helper_insts = 0usize;

    for (fi, fd) in out_on.module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        for &bb in &fd.blocks {
            let blk = out_on.module.block(bb).expect("live block");
            for &iid in &blk.insts {
                live_owner[iid.index()] = Some(fid);
                let inst = out_on.module.inst(iid).expect("live inst");
                if matches!(inst.op, Op::Phi { .. }) {
                    total_phis += 1;
                    assert_eq!(
                        prov.get(iid),
                        None,
                        "Op::Phi {iid:?} in fn{fi} must carry None in BytecodeProvenance"
                    );
                }
                if fi >= hbc.functions.len() {
                    helper_insts += 1;
                    assert_eq!(
                        prov.get(iid),
                        None,
                        "synthesized helper instruction {iid:?} in fn{fi} must carry None"
                    );
                }
            }
        }
    }
    assert!(
        total_phis >= 3,
        "expected Braun + diamond Phis, got {total_phis}"
    );
    assert!(helper_insts > 0, "expected synthesized helper instructions");

    for (iid, span) in prov.iter() {
        assert_eq!(
            live_owner.get(iid.index()).copied().flatten(),
            Some(span.function),
            "BytecodeProvenance retained dead or mis-owned instruction {iid:?}"
        );
        assert!(
            span.byte_len() > 0,
            "DecodedInst BytecodeSpan must be non-empty: {span:?}"
        );
        assert!(
            valid_spans_per_fn[span.function.index()].contains(&span),
            "span {span:?} on {iid:?} does not match any DecodedInst in fn{}",
            span.function.index()
        );
    }

    // Verify compound & diamond multi-IR expansions share their single `DecodedInst` span:
    // - In `fn0`: `CoerceThisNS` (pc = 6) expands into a multi-block diamond (`LoadGlobalObject`,
    //   `TryGetGlobal("Object")`, `Compare`, `CondBranch`, `Call`, `Branch`s) all sharing `pc 6`'s span.
    let coerce_inst = &hbc.functions[0].instructions[6];
    let coerce_span = BytecodeSpan::new(
        FuncId::new(0),
        coerce_inst.byte_offset,
        coerce_inst.byte_offset + u32::from(coerce_inst.byte_len),
    );
    let coerce_ir_ids: Vec<InstId> = prov
        .iter()
        .filter_map(|(iid, sp)| (sp == coerce_span).then_some(iid))
        .collect();
    assert!(
        coerce_ir_ids.len() >= 8,
        "CoerceThisNS diamond expansion should map >= 8 non-Phi IR insts to {coerce_span:?}, got {}",
        coerce_ir_ids.len()
    );

    // - In `fn1`:
    //   * `IteratorBegin` (pc = 1) expands to `GetIterator` + `LoadProp("next")` (2 IR insts) sharing `pc 1`'s span.
    //   * `IteratorNext` (pc = 2) expands to a multi-block diamond (>= 6 non-Phi IR insts) sharing `pc 2`'s span.
    //   * `IteratorClose` (pc = 3) expands to a multi-block diamond (>= 10 non-Phi IR insts, including `ThrowIfNotObject`) sharing `pc 3`'s span.
    //   * `TypeOfIs` (pc = 4) expands to a multi-clause diamond (>= 6 non-Phi IR insts) sharing `pc 4`'s span.
    for (pc, min_count, label) in [
        (1usize, 2usize, "IteratorBegin"),
        (2usize, 6usize, "IteratorNext"),
        (3usize, 10usize, "IteratorClose"),
        (4usize, 6usize, "TypeOfIs"),
    ] {
        let d_inst = &hbc.functions[1].instructions[pc];
        let expected_span = BytecodeSpan::new(
            FuncId::new(1),
            d_inst.byte_offset,
            d_inst.byte_offset + u32::from(d_inst.byte_len),
        );
        let count = prov.iter().filter(|&(_, sp)| sp == expected_span).count();
        assert!(
            count >= min_count,
            "{label} at pc={pc} expected >= {min_count} IR insts with {expected_span:?}, got {count}"
        );
    }

    // - In `fn2`: `ThrowIfUndefined` (pc = 3) expands to `DefineFunc` + `AllocClosure` + `Call`
    //   (3 IR insts) all sharing `pc 3`'s span, and explicit `Jmp` (pc = 5) maps `Op::Branch` to `pc 5`'s span.
    let tiu_inst = &hbc.functions[2].instructions[3];
    let tiu_span = BytecodeSpan::new(
        FuncId::new(2),
        tiu_inst.byte_offset,
        tiu_inst.byte_offset + u32::from(tiu_inst.byte_len),
    );
    assert_eq!(
        prov.iter().filter(|&(_, sp)| sp == tiu_span).count(),
        3,
        "ThrowIfUndefined helper call expansion must map DefineFunc+AllocClosure+Call to {tiu_span:?}"
    );
    let jmp_inst = &hbc.functions[2].instructions[5];
    let jmp_span = BytecodeSpan::new(
        FuncId::new(2),
        jmp_inst.byte_offset,
        jmp_inst.byte_offset + u32::from(jmp_inst.byte_len),
    );
    assert_eq!(
        prov.iter().filter(|&(_, sp)| sp == jmp_span).count(),
        1,
        "explicit Jmp must map its Op::Branch to {jmp_span:?}"
    );

    // 3) Combined `forensic: true` + `capture_bytecode_spans: true`: synthetic stub
    //    instructions on a degraded empty function carry `None`, while surviving functions
    //    preserve exact `BytecodeSpan`s.
    let mut mixed_forensic = hbc;
    mixed_forensic.functions[1].instructions.clear();
    mixed_forensic.functions[1].forensic_unlinked = Some(Vec::new());
    let mixed_out = lift_report_both_and_verify(&mixed_forensic, true, true);
    assert_eq!(mixed_out.diagnostics.len(), 1);
    let mixed_prov = mixed_out.bytecode_spans.as_ref().expect("mixed prov");
    let fn1_stub = mixed_out.module.func(FuncId::new(1)).expect("fn1 stub");
    for &bb in &fn1_stub.blocks {
        for &iid in &mixed_out.module.block(bb).expect("stub block").insts {
            assert_eq!(
                mixed_prov.get(iid),
                None,
                "synthetic forensic stub inst {iid:?} must carry None"
            );
        }
    }
    assert!(
        mixed_prov
            .iter()
            .any(|(_, sp)| sp.function == FuncId::new(0)),
        "healthy fn0 must retain spans alongside forensic stub fn1"
    );
    assert!(
        mixed_prov
            .iter()
            .any(|(_, sp)| sp.function == FuncId::new(2)),
        "healthy fn2 must retain spans alongside forensic stub fn1"
    );
}

#[test]
fn v1_zero_byte_implicit_constructor_preserved_in_forensic_while_corrupt_v1_degrades() {
    let mut b = HbcBuilder::new(HbcVersion::V99);
    let g_name = b.add_identifier("global");
    let valid_ctor = b.add_identifier("ValidImplicitCtor");
    let corrupt_ctor = b.add_identifier("CorruptNonZeroSizeCtor");
    let unlinked_ctor = b.add_identifier("UnlinkedForensicCtor");

    b.add_function(FunctionSpec::new(
        g_name,
        1,
        4,
        vec![
            HbcOp::LoadConstUndefined { dst: Reg(0) },
            HbcOp::Ret { value: Reg(0) },
        ],
    ));

    // fn1: legitimate 0-byte V1 implicit base constructor (`class C {}`).
    let mut fn1_spec = FunctionSpec::new(valid_ctor, 1, 0, vec![]);
    fn1_spec.prohibit_invoke = ProhibitInvoke::ProhibitCall;
    b.add_function(fn1_spec);

    // fn2: constructor whose decoded instructions will be cleared while `bytecode_size_in_bytes > 0`.
    let mut fn2_spec = FunctionSpec::new(
        corrupt_ctor,
        1,
        2,
        vec![
            HbcOp::LoadConstUndefined { dst: Reg(0) },
            HbcOp::Ret { value: Reg(0) },
        ],
    );
    fn2_spec.prohibit_invoke = ProhibitInvoke::ProhibitCall;
    b.add_function(fn2_spec);

    // fn3: 0-byte constructor marked `forensic_unlinked = Some(...)` after forensic decode fallback.
    let mut fn3_spec = FunctionSpec::new(unlinked_ctor, 1, 0, vec![]);
    fn3_spec.prohibit_invoke = ProhibitInvoke::ProhibitCall;
    b.add_function(fn3_spec);

    let mut hbc = HbcFile::decode(&b.build().expect("build v99")).expect("decode v99");
    let fn2_off = hbc.functions[2].offset;
    let fn3_off = hbc.functions[3].offset;
    assert!(hbc.functions[2].bytecode_size_in_bytes > 0);
    hbc.functions[2].instructions.clear();
    hbc.functions[3].forensic_unlinked = Some(Vec::new());

    let out = lift_report_both_and_verify(&hbc, true, false);
    assert_eq!(
        out.diagnostics,
        vec![
            LiftDiagnostic {
                func: FuncId::new(2),
                function_offset: fn2_off,
                kind: LiftDiagnosticKind::EmptyOrUnlinkedBodyStubbed { hbc_func_id: 2 },
            },
            LiftDiagnostic {
                func: FuncId::new(3),
                function_offset: fn3_off,
                kind: LiftDiagnosticKind::EmptyOrUnlinkedBodyStubbed { hbc_func_id: 3 },
            },
        ],
        "legitimate 0-byte V1 constructor fn1 must emit 0 diagnostics while fn2/fn3 degrade"
    );

    // `fn1` keeps its 3-block V1 `new.target` guard (`Op::LoadNewTarget`).
    let fn1 = out.module.func(FuncId::new(1)).expect("fn1");
    assert_eq!(fn1.blocks.len(), 3);
    let fn1_has_new_target = fn1.blocks.iter().any(|&bb| {
        out.module
            .block(bb)
            .expect("blk")
            .insts
            .iter()
            .any(|&iid| matches!(out.module.inst(iid).expect("inst").op, Op::LoadNewTarget))
    });
    assert!(
        fn1_has_new_target,
        "legitimate V1 0-byte constructor must preserve `LoadNewTarget` guard under forensic: true"
    );

    // `fn2` and `fn3` degraded to 1-block `return undefined` stubs.
    for fid_raw in [2u32, 3u32] {
        let fd = out.module.func(FuncId::new(fid_raw)).expect("stubbed fn");
        assert_eq!(fd.blocks.len(), 1);
    }
}

#[test]
fn forensic_invalid_function_name_recovered_emits_diagnostic_and_composes_in_order() {
    let mut b = HbcBuilder::new(HbcVersion::V99);
    let g_name = b.add_identifier("global");
    let f1_name = b.add_identifier("f1");
    let f2_name = b.add_identifier("f2");

    b.add_function(FunctionSpec::new(
        g_name,
        1,
        2,
        vec![
            HbcOp::LoadConstUndefined { dst: Reg(0) },
            HbcOp::Ret { value: Reg(0) },
        ],
    ));
    b.add_function(FunctionSpec::new(
        f1_name,
        2,
        2,
        vec![
            HbcOp::LoadConstUndefined { dst: Reg(0) },
            HbcOp::Ret { value: Reg(0) },
        ],
    ));
    b.add_function(FunctionSpec::new(
        f2_name,
        2,
        2,
        vec![
            HbcOp::LoadConstUndefined { dst: Reg(0) },
            HbcOp::Ret { value: Reg(0) },
        ],
    ));

    let mut hbc = HbcFile::decode(&b.build().expect("build v99")).expect("decode v99");
    let fn0_off = hbc.functions[0].offset;
    let fn1_off = hbc.functions[1].offset;
    let fn2_off = hbc.functions[2].offset;

    // fn0: out-of-bounds `name_id` on an otherwise healthy function.
    hbc.functions[0].name_id = StringId(999);

    // fn1: out-of-bounds `name_id` COMBINED with an unlinked empty body.
    hbc.functions[1].name_id = StringId(777);
    hbc.functions[1].instructions.clear();
    hbc.functions[1].forensic_unlinked = Some(Vec::new());

    // fn2: out-of-bounds `name_id` COMBINED with an invalid exception handler.
    hbc.functions[2].name_id = StringId(555);
    hbc.functions[2]
        .exception_handlers
        .push(ExceptionHandlerInfo {
            start: 1,
            end: 99,
            target: 0,
        });

    // Strict mode (`forensic: false`) rejects out-of-bounds `StringId` in both modes.
    for parallel in [false, true] {
        let err = lift_hbc_with_options(
            &hbc,
            LiftOptions {
                parallel,
                forensic: false,
                ..LiftOptions::default()
            },
        )
        .expect_err("strict mode must reject out-of-bounds function name_id");
        assert!(
            matches!(
                err,
                LiftError::InvalidStringId {
                    id: StringId(999),
                    ..
                }
            ),
            "expected InvalidStringId(999) (parallel={parallel}), got {err:?}"
        );
    }

    // Forensic mode recovers fallback names `"fn0"`, `"fn1"`, `"fn2"` and emits
    // `InvalidFunctionNameRecovered` before any per-function body/handler diagnostic.
    let out = lift_report_both_and_verify(&hbc, true, false);
    for fi in 0..3u32 {
        let fd = out.module.func(FuncId::new(fi)).expect("func");
        assert_eq!(
            out.module.sym.as_str(fd.name),
            Some(format!("fn{fi}").as_str())
        );
    }

    assert_eq!(
        out.diagnostics,
        vec![
            LiftDiagnostic {
                func: FuncId::new(0),
                function_offset: fn0_off,
                kind: LiftDiagnosticKind::InvalidFunctionNameRecovered {
                    hbc_func_id: 0,
                    raw_name_id: 999,
                },
            },
            LiftDiagnostic {
                func: FuncId::new(1),
                function_offset: fn1_off,
                kind: LiftDiagnosticKind::InvalidFunctionNameRecovered {
                    hbc_func_id: 1,
                    raw_name_id: 777,
                },
            },
            LiftDiagnostic {
                func: FuncId::new(1),
                function_offset: fn1_off,
                kind: LiftDiagnosticKind::EmptyOrUnlinkedBodyStubbed { hbc_func_id: 1 },
            },
            LiftDiagnostic {
                func: FuncId::new(2),
                function_offset: fn2_off,
                kind: LiftDiagnosticKind::InvalidFunctionNameRecovered {
                    hbc_func_id: 2,
                    raw_name_id: 555,
                },
            },
            LiftDiagnostic {
                func: FuncId::new(2),
                function_offset: fn2_off,
                kind: LiftDiagnosticKind::InvalidExceptionHandlersFiltered {
                    hbc_func_id: 2,
                    dropped_count: 1,
                },
            },
        ]
    );
    assert_eq!(out.diagnostics[0].category(), "function_name");
    assert_eq!(
        out.diagnostics[0].to_string(),
        "out-of-bounds function name s999 in fn0 replaced with fallback name"
    );
}
