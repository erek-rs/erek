//! End-to-end L1 integration tests for `ErekError` (1-word layout + typed
//! `#[source]` causes) and `erek::session::Session` (bounded memory, packed
//! `(nonce, seq)` handles, display overlay vs derived semantic restoration,
//! 5-way UTF-8/UTF-16/IR/PC selection anchors, `O(deg)` CSR xrefs, and
//! sync/async cancellable cross-VM taint jobs; `#148` Wave 5A).

use std::error::Error as _;
use std::sync::Arc;

use erek::abc::{AccessFlags, Builder as AbcBuilder, SourceLang, Type};
use erek::abc_isa::{Bytecode, EncodedCode, EntityId, Imm, Reg as AbcReg};
use erek::analysis::CancelToken;
use erek::error::{Diagnostic, ErrorCode, ErrorStage};
use erek::hbc::{FunctionId as HbcFunctionId, FunctionSpec, HbcBuilder};
use erek::hbc_isa::{HbcOp, HbcVersion, Reg as HbcReg};
use erek::model_ohos::NameCache;
use erek::session::{
    DocumentKind, DocumentRef, FuncRef, JobStatus, ModuleIndex, OpenOptions, ScopedAnchorTarget,
    SearchDomain, SearchMatchMode, SearchQuery, SelectionQuery, Session, SessionConfig,
    SessionDecompileOptions, StepOrigin, SyntheticStepKind, TaintScanRequest,
};
use erek::{ErekError, ErrorKind, PoolConfig, preset};

use crate::{build_abc_two_sink_prop_a, build_foldable_abc, build_hbc_sink_prop_a};

#[test]
fn erek_error_is_one_word_preserves_typed_source_and_serializes_diagnostic() {
    assert_eq!(
        std::mem::size_of::<ErekError>(),
        std::mem::size_of::<usize>()
    );

    // 1. Corrupt `.abc` preserves `erek_abc::Error` as typed `source()`.
    let mut bad_abc = Vec::from(erek::ABC_MAGIC);
    bad_abc.extend_from_slice(&[0xff; 24]);
    let abc_dec_err = erek::info_bytes(&bad_abc, "corrupt.abc", false).unwrap_err();
    assert_eq!(abc_dec_err.kind(), ErrorKind::Processing);
    assert_eq!(abc_dec_err.stage(), ErrorStage::Decode);
    let abc_err = erek::info_bytes(&bad_abc, "corrupt.abc", true).unwrap_err();
    assert_eq!(abc_err.kind(), ErrorKind::Processing);
    assert_eq!(abc_err.stage(), ErrorStage::Verify);
    assert!(
        abc_err
            .source()
            .and_then(|s| s.downcast_ref::<erek::abc::Error>())
            .is_some(),
        "expected typed erek_abc::Error source, got {:?}",
        abc_err.source()
    );

    // 2. Corrupt `.hbc` preserves `erek_hbc::Error` as typed `source()`.
    let mut bad_hbc = Vec::from(erek::HBC_MAGIC.to_le_bytes());
    bad_hbc.extend_from_slice(&96u32.to_le_bytes());
    bad_hbc.extend_from_slice(&[0x00; 12]);
    let hbc_err = erek::info_bytes(&bad_hbc, "corrupt.hbc", true).unwrap_err();
    assert_eq!(hbc_err.kind(), ErrorKind::Processing);
    assert!(
        hbc_err
            .source()
            .and_then(|s| s.downcast_ref::<erek::hbc::Error>())
            .is_some(),
        "expected typed erek_hbc::Error source, got {:?}",
        hbc_err.source()
    );

    // 3. Corrupt `.zip` preserves `erek_pkg::Error` as typed `source()`.
    let bad_zip = b"PK\x03\x04\x14\x00corrupt-zip-body";
    let zip_err = erek::info_bytes(bad_zip, "corrupt.hap", false).unwrap_err();
    assert!(
        zip_err
            .source()
            .and_then(|s| s.downcast_ref::<erek::pkg::Error>())
            .is_some(),
        "expected typed erek_pkg::Error source, got {:?}",
        zip_err.source()
    );

    // 4. Invalid TOML preserves `toml::de::Error` and serializes `Diagnostic`.
    let toml_err = preset::parse_taint_toml("[[sources]\nbroken =").unwrap_err();
    assert_eq!(toml_err.kind(), ErrorKind::User);
    assert_eq!(toml_err.stage(), ErrorStage::Config);
    assert_eq!(toml_err.code(), ErrorCode::InvalidConfig);
    assert!(toml_err.source().is_some());

    let diag: Diagnostic = toml_err.to_diagnostic();
    let json = serde_json::to_string(&diag).expect("serialize Diagnostic");
    let roundtrip: Diagnostic = serde_json::from_str(&json).expect("deserialize Diagnostic");
    assert_eq!(roundtrip, diag);
}

#[test]
fn session_admission_budget_stale_vs_unknown_handles_and_close_release() {
    let abc = build_foldable_abc();

    // Tight 64-byte soft ceiling rejects admission cleanly and leaks zero reserved bytes.
    let tight = Session::with_config(
        SessionConfig::new()
            .with_soft_memory_budget_bytes(64)
            .with_pool(PoolConfig::new().with_jobs(Some(1))),
    );
    let rejected = tight
        .open_bytes(&abc, "fold.abc", OpenOptions::new())
        .unwrap_err();
    assert_eq!(rejected.code(), ErrorCode::AdmissionRejected);
    assert_eq!(tight.status().memory.reserved_bytes, 0);

    // Normal session admits, tracks memory, and distinguishes cross-session UnknownHandle
    // from closed StaleHandle.
    let sess_a =
        Session::with_config(SessionConfig::new().with_pool(PoolConfig::new().with_jobs(Some(2))));
    let sess_b =
        Session::with_config(SessionConfig::new().with_pool(PoolConfig::new().with_jobs(Some(1))));

    let summary_a = sess_a
        .open_bytes(&abc, "fold.abc", OpenOptions::new())
        .expect("open fold.abc");
    assert_eq!(summary_a.modules.len(), 1);
    assert!(sess_a.status().memory.reserved_bytes >= summary_a.approx_heap_bytes);

    // Querying `sess_a`'s SnapshotId on `sess_b` must report `UnknownHandle` (distinct session nonce).
    let cross_err = sess_b.snapshot_summary(summary_a.snapshot).unwrap_err();
    assert_eq!(cross_err.code(), ErrorCode::UnknownHandle);

    // Closing `summary_a.snapshot` on `sess_a` releases all reserved bytes and classifies
    // subsequent lookups as `StaleHandle`.
    sess_a
        .close_snapshot(summary_a.snapshot)
        .expect("close snapshot");
    assert_eq!(sess_a.status().memory.reserved_bytes, 0);
    let stale_err = sess_a.snapshot_summary(summary_a.snapshot).unwrap_err();
    assert_eq!(stale_err.code(), ErrorCode::StaleHandle);
}

#[test]
fn session_display_overlay_vs_derived_semantic_snapshot_and_split_stability() {
    let abc = build_abc_two_sink_prop_a("L&com.example.app/entry/ets/a/b&;");
    let hbc = build_hbc_sink_prop_a();
    let mut zip = erek::pkg::StoredZipBuilder::new();
    zip.add_file("00_bundle.hbc", &hbc).unwrap();
    zip.add_file("01_modules.abc", &abc).unwrap();
    let hybrid_zip = zip.finish().unwrap();

    let nc = Arc::new(
        NameCache::from_json_str(
            r##"{
                "entryPackageInfo": "entry|1.0.0",
                "PropertyCache": {
                    "secretToken": "a"
                },
                "entry/src/main/ets/pages/LoginPage.ets": {
                    "obfName": "entry/src/main/ets/a/b.ets",
                    "IdentifierCache": {
                        "#sendCredentials:10:25": "g1"
                    },
                    "MemberMethodCache": {}
                }
            }"##,
        )
        .unwrap(),
    );

    let session =
        Session::with_config(SessionConfig::new().with_pool(PoolConfig::new().with_jobs(Some(2))));
    let base = session
        .open_bytes(&hybrid_zip, "hybrid.zip", OpenOptions::new())
        .expect("open hybrid.zip");
    assert_eq!(base.modules.len(), 2);
    assert_eq!(base.display_overlay_epoch, 0);
    let abc_mod = ModuleIndex::new(1);

    let trees_before = session
        .module_trees(base.snapshot, Some(abc_mod))
        .expect("trees before");
    assert_eq!(trees_before[0].split_files.len(), 1);
    let split_doc: DocumentRef = trees_before[0].split_files[0].document;
    assert_eq!(split_doc.kind, DocumentKind::SplitEntry { entry_index: 0 });
    assert!(trees_before[0].split_files[0].rel_path.ends_with("a/b.js"));

    // Attach zero-relift Display NameCache: epoch bumps to 1, SplitEntry { entry_index: 0 }
    // handle stays stable, split path replans to LoginPage.js, and search/decompile reflect
    // restored symbols while `use_display_overlay: false` still renders raw IR names.
    let ov1 = session
        .set_display_name_cache(base.snapshot, Some(Arc::clone(&nc)))
        .expect("set display name_cache");
    assert_eq!(ov1.display_overlay_epoch, 1);
    assert!(ov1.has_display_overlay);

    let trees_ov1 = session
        .module_trees(base.snapshot, Some(abc_mod))
        .expect("trees ov1");
    assert_eq!(trees_ov1[0].split_files[0].document, split_doc);
    assert!(
        trees_ov1[0].split_files[0]
            .rel_path
            .ends_with("pages/LoginPage.js"),
        "expected restored split path, got {}",
        trees_ov1[0].split_files[0].rel_path
    );

    let hits = session
        .search(
            base.snapshot,
            &SearchQuery {
                pattern: "sendCredentials".to_owned(),
                mode: SearchMatchMode::CaseInsensitiveSubstring,
                domains: vec![SearchDomain::Functions],
                module: Some(abc_mod),
                limit: 16,
            },
        )
        .expect("search restored function");
    assert_eq!(hits.len(), 1);
    let helper_func = hits[0].func.expect("FuncRef on function search hit");

    let rendered_restored = session
        .decompile_document(split_doc, &SessionDecompileOptions::default())
        .expect("decompile split doc with overlay");
    assert_eq!(rendered_restored.overlay_epoch, 1);
    assert!(rendered_restored.text.contains("sendCredentials"));
    assert!(rendered_restored.text.contains("secretToken"));

    let rendered_raw = session
        .decompile_document(
            split_doc,
            &SessionDecompileOptions {
                use_display_overlay: false,
                ..SessionDecompileOptions::default()
            },
        )
        .expect("decompile split doc raw");
    assert_eq!(rendered_raw.overlay_epoch, 0);
    assert!(rendered_raw.text.contains("g1"));

    // Clearing display overlay bumps epoch to 2 and restores original split path.
    let ov2 = session
        .set_display_name_cache(base.snapshot, None)
        .expect("clear display overlay");
    assert_eq!(ov2.display_overlay_epoch, 2);
    assert!(!ov2.has_display_overlay);

    // Derived semantic snapshot mutates `.abc` IR symbols (sharing `.hbc` zero-copy)
    // and keeps shared `.hbc` alive when parent closes.
    let bytes_before_derive = session.status().memory.reserved_bytes;
    let derived = session
        .derive_restored_snapshot(base.snapshot, &nc)
        .expect("derive semantic snapshot");
    assert_eq!(derived.parent_snapshot, Some(base.snapshot));
    assert!(derived.semantic_restored);
    let bytes_both = session.status().memory.reserved_bytes;
    assert!(bytes_both > bytes_before_derive);

    // Close parent snapshot while derived snapshot remains open: shared `.hbc` reservation
    // must NOT be prematurely released.
    session
        .close_snapshot(base.snapshot)
        .expect("close parent snapshot");
    let bytes_after_parent_close = session.status().memory.reserved_bytes;
    assert_eq!(bytes_after_parent_close, derived.approx_heap_bytes);

    let hbc_doc = DocumentRef {
        snapshot: derived.snapshot,
        module: ModuleIndex::new(0),
        kind: DocumentKind::SingleModule,
    };
    let hbc_rendered = session
        .decompile_document(hbc_doc, &SessionDecompileOptions::default())
        .expect("decompile shared .hbc on derived snapshot");
    assert!(hbc_rendered.text.contains("SINK_HBC"));
    assert_eq!(helper_func.module, abc_mod);

    session
        .close_snapshot(derived.snapshot)
        .expect("close derived snapshot");
    assert_eq!(session.status().memory.reserved_bytes, 0);
}

#[test]
fn session_selection_query_5way_roundtrip_with_utf8_and_utf16_surrogates() {
    // Build a 2-function `.hbc` module where `main` calls `callee("你好🚀")`
    // so we exercise multi-byte BMP UTF-8 + 4-byte astral UTF-16 surrogate pairs,
    // 5-way SelectionQuery resolution, `inspect_function_ir`, and `xrefs`.
    let mut b = HbcBuilder::new(HbcVersion::V96);
    let global_s = b.add_string("global");
    let callee_s = b.add_string("greetAstral");
    let msg_s = b.add_string("你好🚀!");

    // Function 0: `global` creates closure for Function 1 and calls it.
    b.add_function(FunctionSpec::new(
        global_s,
        1,
        4,
        vec![
            HbcOp::CreateEnvironment { dst: HbcReg(0) },
            HbcOp::CreateClosure {
                dst: HbcReg(1),
                env: HbcReg(0),
                func_id: HbcFunctionId(1),
            },
            HbcOp::LoadConstUndefined { dst: HbcReg(2) },
            HbcOp::Call1 {
                dst: HbcReg(3),
                callee: HbcReg(1),
                arg0: HbcReg(2),
            },
            HbcOp::Ret { value: HbcReg(3) },
        ],
    ));
    // Function 1: `greetAstral` returns `"你好🚀!"`.
    b.add_function(FunctionSpec::new(
        callee_s,
        1,
        2,
        vec![
            HbcOp::LoadConstString {
                dst: HbcReg(0),
                str_id: msg_s,
            },
            HbcOp::Ret { value: HbcReg(0) },
        ],
    ));
    let hbc = b.build().expect("build unicode hbc");

    let session = Session::new();
    let snap = session
        .open_bytes(&hbc, "unicode.hbc", OpenOptions::new())
        .expect("open unicode.hbc");
    let mod0 = ModuleIndex::new(0);
    let fn0 = FuncRef {
        snapshot: snap.snapshot,
        module: mod0,
        index: 0,
    };
    let fn1 = FuncRef {
        snapshot: snap.snapshot,
        module: mod0,
        index: 1,
    };

    // Verify `xrefs`: fn1 has incoming caller + ConstMethodRef from fn0, and fn0 has outgoing callee fn1.
    let xrefs_fn1 = session.xrefs(fn1).expect("xrefs fn1");
    assert!(
        xrefs_fn1.callers.iter().any(|x| x.peer_func == Some(fn0)),
        "expected fn0 in fn1 callers: {:?}",
        xrefs_fn1
    );
    assert!(
        xrefs_fn1
            .method_refs
            .iter()
            .any(|x| x.peer_func == Some(fn0)),
        "expected fn0 in fn1 method_refs: {:?}",
        xrefs_fn1
    );
    let xrefs_fn0 = session.xrefs(fn0).expect("xrefs fn0");
    assert!(
        xrefs_fn0.callees.iter().any(|x| x.peer_func == Some(fn1)),
        "expected fn1 in fn0 callees: {:?}",
        xrefs_fn0
    );

    // Verify `inspect_function_ir` carries bytecode spans for fn1's instructions.
    let ir_fn1 = session.inspect_function_ir(fn1).expect("inspect ir fn1");
    assert_eq!(ir_fn1.name, "greetAstral");
    assert!(!ir_fn1.blocks.is_empty());
    let span_inst = ir_fn1
        .blocks
        .iter()
        .flat_map(|bb| bb.instructions.iter())
        .find(|i| i.bytecode_span.is_some())
        .expect("at least one instruction with BytecodeSpan");

    // Render whole-module document and test all 5 SelectionQuery variants.
    let doc_ref = DocumentRef {
        snapshot: snap.snapshot,
        module: mod0,
        kind: DocumentKind::SingleModule,
    };
    let doc = session
        .decompile_document(doc_ref, &SessionDecompileOptions::default())
        .expect("decompile unicode.hbc");
    assert!(doc.text.contains("你好🚀!"), "{}", doc.text);
    assert!(!doc.anchors.is_empty());

    // 1 & 2. UTF-8 byte offset inside/after `"你好🚀!"` roundtrips with UTF-16 `(line, utf16_col)`,
    // including clamping an unaligned byte inside `"🚀"` (4 UTF-8 bytes, 2 UTF-16 code units).
    let rocket_byte = doc.text.find('🚀').expect("find rocket") as u32;
    let sel_rocket_mid = doc.resolve_selection(SelectionQuery::Utf8Offset {
        byte_offset: rocket_byte + 2,
    });
    assert_eq!(sel_rocket_mid.utf8_offset, Some(rocket_byte));
    let rocket_line = sel_rocket_mid.line.expect("rocket line");
    let rocket_col = sel_rocket_mid.utf16_col.expect("rocket utf16_col");

    // Querying the trailing surrogate column (`rocket_col + 1`) clamps cleanly back to `rocket_byte`,
    // while `rocket_col + 2` advances past `'🚀'` to `'!'` (`rocket_byte + 4`).
    let sel_trail_surrogate = doc.resolve_selection(SelectionQuery::Utf16LineCol {
        line: rocket_line,
        utf16_col: rocket_col + 1,
    });
    assert_eq!(sel_trail_surrogate.utf8_offset, Some(rocket_byte));
    let sel_after_rocket = doc.resolve_selection(SelectionQuery::Utf16LineCol {
        line: rocket_line,
        utf16_col: rocket_col + 2,
    });
    assert_eq!(sel_after_rocket.utf8_offset, Some(rocket_byte + 4));

    // 3. `SelectionQuery::Function` locates `fn1` (either standalone or inlined statement anchors).
    let sel_fn0 = doc.resolve_selection(SelectionQuery::Function { func: fn0 });
    assert!(sel_fn0.primary_anchor.is_some());

    // 4 & 5. `SelectionQuery::Instruction` and `SelectionQuery::BytecodePc` locate anchored IR instruction.
    let anchored_inst = doc
        .anchors
        .iter()
        .find_map(|a| match a.target {
            ScopedAnchorTarget::Instruction { inst } => a.bytecode_span.map(|bs| (inst, bs)),
            ScopedAnchorTarget::Function { .. } => None,
        })
        .unwrap_or_else(|| {
            (
                span_inst.inst,
                span_inst.bytecode_span.expect("bytecode span"),
            )
        });
    let sel_inst = doc.resolve_selection(SelectionQuery::Instruction {
        inst: anchored_inst.0,
    });
    if let Some(primary) = sel_inst.primary_anchor {
        let sel_pc = doc.resolve_selection(SelectionQuery::BytecodePc {
            func: anchored_inst.0.func,
            pc: anchored_inst.1.start_pc,
        });
        assert!(
            sel_pc
                .matching_anchors
                .iter()
                .any(|a| a.utf8_start == primary.utf8_start),
            "expected BytecodePc query to recover instruction anchor"
        );
    }
}

fn build_rnoh_host_event_emit_abc() -> Vec<u8> {
    // Host `.abc`:
    //   v0 = globalThis.SRC
    //   v1 = globalThis.rnInstance
    //   v2 = []
    //   v2[0] = "onPush"
    //   v2.push(v0)
    //   v3 = v1.callRNFunction
    //   v3.call(v1, "DeviceEventEmitter", "emit", v2)
    let mut b = AbcBuilder::new();
    b.set_api(12, "");
    let cls = b.add_global_class();
    b.class_set_source_lang(cls, SourceLang::EcmaScript);
    let proto = b.create_proto(Type::Void, &[]);
    let ph = EntityId(u16::MAX as u32);
    let EncodedCode {
        code,
        inst_offsets: off,
    } = erek::abc_isa::encode(&[
        Bytecode::Tryldglobalbyname(Imm(0), ph),
        Bytecode::Sta(AbcReg(0)),
        Bytecode::Tryldglobalbyname(Imm(1), ph),
        Bytecode::Sta(AbcReg(1)),
        Bytecode::Createemptyarray(Imm(2)),
        Bytecode::Sta(AbcReg(2)),
        Bytecode::LdaStr(ph),
        Bytecode::Stownbyindex(Imm(3), AbcReg(2), Imm(0)),
        Bytecode::Lda(AbcReg(2)),
        Bytecode::Ldobjbyname(Imm(4), ph),
        Bytecode::Callthis1(Imm(5), AbcReg(2), AbcReg(0)),
        Bytecode::Lda(AbcReg(1)),
        Bytecode::Ldobjbyname(Imm(6), ph),
        Bytecode::Sta(AbcReg(3)),
        Bytecode::LdaStr(ph),
        Bytecode::Sta(AbcReg(4)),
        Bytecode::LdaStr(ph),
        Bytecode::Sta(AbcReg(5)),
        Bytecode::Lda(AbcReg(3)),
        Bytecode::Callthis3(Imm(7), AbcReg(1), AbcReg(4), AbcReg(5), AbcReg(2)),
        Bytecode::Returnundefined,
    ])
    .unwrap();
    let mh = b.class_add_method(cls, "func_main_0", proto, AccessFlags::STATIC, &code, 8, 3);
    let s_src = b.add_string("SRC");
    let s_rn = b.add_string("rnInstance");
    let s_ev = b.add_string("onPush");
    let s_push = b.add_string("push");
    let s_call_rn = b.add_string("callRNFunction");
    let s_dee = b.add_string("DeviceEventEmitter");
    let s_emit = b.add_string("emit");
    b.relocate_code_id(mh, off[0], 0, erek::abc::builder::CodeEntity::String(s_src))
        .unwrap();
    b.relocate_code_id(mh, off[2], 0, erek::abc::builder::CodeEntity::String(s_rn))
        .unwrap();
    b.relocate_code_id(mh, off[6], 0, erek::abc::builder::CodeEntity::String(s_ev))
        .unwrap();
    b.relocate_code_id(
        mh,
        off[9],
        0,
        erek::abc::builder::CodeEntity::String(s_push),
    )
    .unwrap();
    b.relocate_code_id(
        mh,
        off[12],
        0,
        erek::abc::builder::CodeEntity::String(s_call_rn),
    )
    .unwrap();
    b.relocate_code_id(
        mh,
        off[14],
        0,
        erek::abc::builder::CodeEntity::String(s_dee),
    )
    .unwrap();
    b.relocate_code_id(
        mh,
        off[16],
        0,
        erek::abc::builder::CodeEntity::String(s_emit),
    )
    .unwrap();
    b.deduplicate();
    b.finalize().unwrap()
}

fn build_rnoh_guest_event_listener_hbc() -> Vec<u8> {
    // Guest `.hbc`:
    //   fn 0 (`global`): `DeviceEventEmitter.addListener("onPush", cb)`
    //   fn 1 (`onPushCb`): `(payload) => SINK_HBC(payload)`
    let mut b = HbcBuilder::new(HbcVersion::V96);
    let s_global = b.add_string("global");
    let s_cb = b.add_string("onPushCb");
    let s_dee = b.add_string("DeviceEventEmitter");
    let s_add = b.add_string("addListener");
    let s_ev = b.add_string("onPush");
    let s_sink = b.add_string("SINK_HBC");

    let mut fn0 = FunctionSpec::new(
        s_global,
        1,
        7,
        vec![
            HbcOp::CreateEnvironment { dst: HbcReg(0) },
            HbcOp::CreateClosure {
                dst: HbcReg(1),
                env: HbcReg(0),
                func_id: HbcFunctionId(1),
            },
            HbcOp::GetGlobalObject { dst: HbcReg(2) },
            HbcOp::TryGetById {
                dst: HbcReg(3),
                obj: HbcReg(2),
                cache_idx: 1,
                name_id: s_dee,
            },
            HbcOp::GetById {
                dst: HbcReg(4),
                obj: HbcReg(3),
                cache_idx: 2,
                name_id: s_add,
            },
            HbcOp::LoadConstString {
                dst: HbcReg(5),
                str_id: s_ev,
            },
            HbcOp::Call3 {
                dst: HbcReg(6),
                callee: HbcReg(4),
                arg0: HbcReg(3),
                arg1: HbcReg(5),
                arg2: HbcReg(1),
            },
            HbcOp::Ret { value: HbcReg(6) },
        ],
    );
    fn0.highest_read_cache_index = 2;
    b.add_function(fn0);

    let mut fn1 = FunctionSpec::new(
        s_cb,
        2, // `this` + `payload`
        5,
        vec![
            HbcOp::LoadParam {
                dst: HbcReg(0),
                param_idx: 1,
            },
            HbcOp::GetGlobalObject { dst: HbcReg(1) },
            HbcOp::TryGetById {
                dst: HbcReg(2),
                obj: HbcReg(1),
                cache_idx: 1,
                name_id: s_sink,
            },
            HbcOp::LoadConstUndefined { dst: HbcReg(3) },
            HbcOp::Call2 {
                dst: HbcReg(4),
                callee: HbcReg(2),
                arg0: HbcReg(3),
                arg1: HbcReg(0),
            },
            HbcOp::Ret { value: HbcReg(4) },
        ],
    );
    fn1.highest_read_cache_index = 1;
    b.add_function(fn1);

    b.build().expect("build guest listener hbc")
}

#[test]
fn session_sync_and_async_taint_jobs_cancellation_and_cross_vm_bridge_trace() {
    let host_abc = build_rnoh_host_event_emit_abc();
    let guest_hbc = build_rnoh_guest_event_listener_hbc();

    let mut zip = erek::pkg::StoredZipBuilder::new();
    zip.add_file(
        "module.json",
        br#"{"app":{"bundleName":"com.example.rnoh"},"module":{"name":"entry","type":"entry"}}"#,
    )
    .unwrap();
    zip.add_file("ets/modules.abc", &host_abc).unwrap();
    zip.add_file("resources/rawfile/bundle.harmony.js", &guest_hbc)
        .unwrap();
    let hap = zip.finish().unwrap();

    let mut cfg = preset::parse_taint_toml(
        "[[sources]]\nkind = \"global_load\"\nname = \"SRC\"\n\
         [[sinks]]\nkind = \"call\"\nname = \"SINK_HBC\"\n",
    )
    .unwrap();
    preset::apply_preset(&mut cfg, preset::TaintPreset::Rnoh);

    let session =
        Session::with_config(SessionConfig::new().with_pool(PoolConfig::new().with_jobs(Some(2))));
    let snap = session
        .open_bytes(&hap, "rnoh_event.hap", OpenOptions::new())
        .expect("open rnoh_event.hap");
    assert_eq!(snap.modules.len(), 2);
    let baseline_bytes = session.status().memory.reserved_bytes;

    // 1. Synchronous cross-VM RNOH taint scan preserves real ModuleInst origins on BOTH
    //    VMs plus StepOrigin::Synthetic(CrossVmBridge) with enclosing real function context.
    let summary = session
        .run_taint_scan(TaintScanRequest::new(snap.snapshot, cfg.clone()))
        .expect("run_taint_scan");
    assert_eq!(summary.finding_count, 1);
    assert!(session.status().memory.reserved_bytes > baseline_bytes);

    let findings = session
        .scan_findings(summary.scan, 0, 10)
        .expect("scan_findings");
    assert_eq!(findings.len(), 1);
    assert_eq!(findings[0].sink, "SINK_HBC");

    let trace = session
        .finding_trace(findings[0].finding)
        .expect("finding_trace");
    assert!(
        matches!(
            trace.sink_site.origin,
            StepOrigin::ModuleInst { inst, .. } if inst.func.module == ModuleIndex::new(1)
        ),
        "expected sink_site on guest .hbc module 1, got {:?}",
        trace.sink_site
    );
    assert!(
        trace.path.iter().any(|s| matches!(
            s.origin,
            StepOrigin::ModuleInst { inst, .. } if inst.func.module == ModuleIndex::new(0)
        )),
        "expected host .abc ModuleInst step on trace: {:?}",
        trace.path
    );
    assert!(
        trace.path.iter().any(|s| matches!(
            s.origin,
            StepOrigin::Synthetic {
                synthetic_kind: SyntheticStepKind::CrossVmBridge,
                enclosing_func: Some(_),
                ..
            }
        )),
        "expected spliced CrossVmBridge synthetic hop with enclosing_func on trace: {:?}",
        trace.path
    );

    session.evict_scan(summary.scan).expect("evict sync scan");
    assert_eq!(session.status().memory.reserved_bytes, baseline_bytes);
    assert_eq!(
        session.scan_summary(summary.scan).unwrap_err().code(),
        ErrorCode::StaleHandle
    );

    // 2. Asynchronous background job lifecycle: `start_taint_job` -> `wait_job` -> `evict_job`.
    let job_ok = session
        .start_taint_job(TaintScanRequest::new(snap.snapshot, cfg.clone()))
        .expect("start_taint_job");
    let async_summary = session.wait_job(job_ok).expect("wait_job ok");
    assert_eq!(async_summary.finding_count, 1);
    assert!(matches!(
        session.job_status(job_ok).expect("job_status"),
        JobStatus::Completed { .. }
    ));
    session.evict_job(job_ok).expect("evict completed job");
    session
        .evict_scan(async_summary.scan)
        .expect("evict async scan");
    assert_eq!(session.status().memory.reserved_bytes, baseline_bytes);

    // 3. Cooperative cancellation via caller's CancelToken adopted by `JobEntry`
    //    transitions cleanly to `JobStatus::Cancelled` without minting phantom ScanIds.
    let mut cancelled_cfg = cfg.clone();
    let tok = CancelToken::new();
    cancelled_cfg.cancel = Some(tok.clone());
    tok.cancel();
    let job_cancel = session
        .start_taint_job(TaintScanRequest::new(snap.snapshot, cancelled_cfg))
        .expect("start caller-cancelled job");
    let wait_err = session.wait_job(job_cancel).unwrap_err();
    assert_eq!(wait_err.code(), ErrorCode::Cancelled);
    assert!(matches!(
        session.job_status(job_cancel).expect("cancelled status"),
        JobStatus::Cancelled { .. }
    ));
    assert!(session.status().scans.is_empty());
    assert_eq!(session.status().jobs.len(), 1);
    session.evict_job(job_cancel).expect("evict cancelled job");
    assert!(session.status().jobs.is_empty());
    assert_eq!(session.status().memory.reserved_bytes, baseline_bytes);

    // 4. Failed background job round-trips `Diagnostic` losslessly through `wait_job`.
    let mut bad_cfg = cfg;
    bad_cfg.alias_rung = 99;
    let job_fail = session
        .start_taint_job(TaintScanRequest::new(snap.snapshot, bad_cfg))
        .expect("start failing job");
    let fail_err = session.wait_job(job_fail).unwrap_err();
    assert_eq!(fail_err.code(), ErrorCode::InvalidConfig);
    let st = session.job_status(job_fail).expect("failed job status");
    match st {
        JobStatus::Failed { error, .. } => {
            assert_eq!(fail_err.to_diagnostic(), error);
        }
        other => panic!("expected JobStatus::Failed, got {other:?}"),
    }
    session.evict_job(job_fail).expect("evict failed job");
    assert_eq!(session.status().memory.reserved_bytes, baseline_bytes);
}

#[test]
fn pool_config_install_is_inherited_by_byte_helpers_and_job_cap_validates() {
    let abc = build_foldable_abc();
    PoolConfig::new()
        .with_jobs(Some(2))
        .install(|| {
            let dec = erek::decompile_bytes(
                &abc,
                "fold.abc",
                erek::pipeline::decompile::DecompileOptions::default(),
            )?;
            assert!(dec.text.contains("func_main_0"));
            Ok(())
        })
        .expect("decompile_bytes inside caller PoolConfig::install");

    let zero_jobs_sess = Session::with_config(SessionConfig::new().with_max_concurrent_jobs(0));
    let snap = zero_jobs_sess
        .open_bytes(&abc, "fold.abc", OpenOptions::new())
        .expect("open fold.abc");
    let err = zero_jobs_sess
        .start_taint_job(TaintScanRequest::new(
            snap.snapshot,
            erek::taint::TaintConfig::default(),
        ))
        .unwrap_err();
    assert_eq!(err.code(), ErrorCode::InvalidArgument);
}

#[test]
fn gui_selection_and_taint_trace_to_editor_anchor_contract_across_split_and_overlay() {
    // End-to-end GUI contract test (`#148` Wave 5B):
    // 1. Open an obfuscated `.abc` module, attach a display `NameCache` (`epoch == 1`),
    //    and navigate `module_trees` -> `SplitEntry` (`pages/LoginPage.js`) + `decompile_function`.
    // 2. Run a taint scan, fetch `finding_trace`, and jump from `sink_site` (`StepOrigin::ModuleInst`)
    //    directly into the `SplitEntry` and single-function `RenderedDocument`s via BOTH
    //    `SelectionQuery::Instruction` and `SelectionQuery::BytecodePc`.
    // 3. Click the resolved `(line, utf16_col)` in the editor (`SelectionQuery::Utf16LineCol`)
    //    and verify bidirectional round-trip back to the exact `SINK_ABC` call statement and
    //    active `overlay_epoch == 1`.
    let abc = build_abc_two_sink_prop_a("L&com.example.app/entry/ets/a/b&;");
    let nc = Arc::new(
        NameCache::from_json_str(
            r##"{
                "entryPackageInfo": "entry|1.0.0",
                "PropertyCache": {
                    "secretToken": "a"
                },
                "entry/src/main/ets/pages/LoginPage.ets": {
                    "obfName": "entry/src/main/ets/a/b.ets",
                    "IdentifierCache": {
                        "#sendCredentials:10:25": "g1"
                    },
                    "MemberMethodCache": {}
                }
            }"##,
        )
        .unwrap(),
    );

    let session =
        Session::with_config(SessionConfig::new().with_pool(PoolConfig::new().with_jobs(Some(2))));
    let opened = session
        .open_bytes(
            &abc,
            "modules.abc",
            OpenOptions {
                display_name_cache: Some(Arc::clone(&nc)),
                ..OpenOptions::new()
            },
        )
        .expect("open modules.abc with initial display NameCache");
    assert_eq!(opened.display_overlay_epoch, 1);

    let trees = session
        .module_trees(opened.snapshot, Some(ModuleIndex::new(0)))
        .expect("module_trees");
    let split_doc_ref = trees[0].split_files[0].document;
    assert!(
        trees[0].split_files[0]
            .rel_path
            .ends_with("pages/LoginPage.js")
    );

    let split_doc = session
        .decompile_document(split_doc_ref, &SessionDecompileOptions::default())
        .expect("decompile SplitEntry");
    assert_eq!(split_doc.overlay_epoch, 1);
    assert!(split_doc.text.contains("sendCredentials"));
    assert!(split_doc.text.contains("secretToken"));

    // Run taint scan (`SRC` -> `SINK_ABC`) and resolve `sink_site` onto editor lines.
    let cfg = preset::parse_taint_toml(
        "[[sources]]\nkind = \"global_load\"\nname = \"SRC\"\n\
         [[sinks]]\nkind = \"call\"\nname = \"SINK_ABC\"\n",
    )
    .unwrap();
    let scan = session
        .run_taint_scan(TaintScanRequest::new(opened.snapshot, cfg))
        .expect("run_taint_scan");
    assert_eq!(scan.finding_count, 2);
    assert_eq!(scan.overlay_epoch, 1);

    let findings = session
        .scan_findings(scan.scan, 0, 10)
        .expect("scan_findings");
    assert_eq!(findings.len(), 2);
    assert!(findings[0].fact.ends_with(".secretToken"));
    assert!(findings[0].seed.function_name.contains("LoginPage.ets"));

    let trace = session
        .finding_trace(findings[0].finding)
        .expect("finding_trace");
    let (sink_inst, sink_bspan) = match trace.sink_site.origin {
        StepOrigin::ModuleInst {
            inst,
            bytecode_span: Some(bs),
        } => (inst, bs),
        other => panic!("expected ModuleInst with BytecodeSpan on sink_site, got {other:?}"),
    };

    // Jump from taint finding `sink_inst` & `sink_bspan.start_pc` to `SplitEntry` editor span.
    let by_inst = split_doc.resolve_selection(SelectionQuery::Instruction { inst: sink_inst });
    assert_eq!(by_inst.overlay_epoch, 1);
    let inst_anchor = by_inst
        .primary_anchor
        .expect("SplitEntry must anchor taint sink instruction");
    let sink_slice =
        &split_doc.text[inst_anchor.utf8_start as usize..inst_anchor.utf8_end as usize];
    assert!(
        sink_slice.contains("SINK_ABC"),
        "expected anchor span to highlight SINK_ABC call, got {sink_slice:?}"
    );

    let by_pc = split_doc.resolve_selection(SelectionQuery::BytecodePc {
        func: sink_inst.func,
        pc: sink_bspan.start_pc,
    });
    assert!(
        by_pc
            .matching_anchors
            .iter()
            .any(|a| a.utf8_start == inst_anchor.utf8_start && a.utf8_end == inst_anchor.utf8_end),
        "BytecodePc selection must recover identical sink statement span"
    );

    // Reverse click in GUI editor at `(by_inst.line, by_inst.utf16_col)` lands on the same statement
    // and recovers `sink_inst` (inside `sink_inst.func`) as the innermost anchor.
    let by_cursor = split_doc.resolve_selection(SelectionQuery::Utf16LineCol {
        line: by_inst.line.expect("line"),
        utf16_col: by_inst.utf16_col.expect("utf16_col"),
    });
    assert_eq!(by_cursor.utf8_offset, Some(inst_anchor.utf8_start));
    assert!(
        by_cursor.matching_anchors.iter().any(|a| {
            matches!(a.target, ScopedAnchorTarget::Instruction { inst } if inst == sink_inst)
        }),
        "containing anchor stack must include sink instruction {:?}: {:?}",
        sink_inst,
        by_cursor.matching_anchors
    );
    assert!(
        matches!(
            by_cursor.primary_anchor.map(|a| a.target),
            Some(ScopedAnchorTarget::Instruction { inst }) if inst.func == sink_inst.func
        ),
        "innermost primary_anchor at sink line must belong to {:?}: {:?}",
        sink_inst.func,
        by_cursor.primary_anchor
    );

    // Selecting `SelectionQuery::Function { func: sink_inst.func }` on `SplitEntry` jumps to the
    // `FunctionHeader` anchor (`sendCredentials`), and clicking that header line round-trips back
    // to `ScopedAnchorTarget::Function { func: sink_inst.func }`.
    let by_fn = split_doc.resolve_selection(SelectionQuery::Function {
        func: sink_inst.func,
    });
    let fn_hdr_anchor = by_fn
        .primary_anchor
        .expect("SplitEntry must anchor FunctionHeader for sink_inst.func");
    assert_eq!(
        fn_hdr_anchor.target,
        ScopedAnchorTarget::Function {
            func: sink_inst.func
        }
    );
    let hdr_slice =
        &split_doc.text[fn_hdr_anchor.utf8_start as usize..fn_hdr_anchor.utf8_end as usize];
    assert!(
        hdr_slice.contains("sendCredentials"),
        "expected FunctionHeader span to contain restored name `sendCredentials`, got {hdr_slice:?}"
    );
    let by_hdr_cursor = split_doc.resolve_selection(SelectionQuery::Utf16LineCol {
        line: by_fn.line.expect("fn header line"),
        utf16_col: by_fn.utf16_col.expect("fn header utf16_col"),
    });
    assert!(
        by_hdr_cursor.matching_anchors.iter().any(|a| {
            matches!(a.target, ScopedAnchorTarget::Function { func } if func == sink_inst.func)
        }),
        "clicking FunctionHeader line must recover ScopedAnchorTarget::Function {:?}: {:?}",
        sink_inst.func,
        by_hdr_cursor.matching_anchors
    );

    // Single-function view (`decompile_function(sink_inst.func)`) also resolves `sink_inst` cleanly,
    // and `decompile_document_arc` / `decompile_function_arc` reuse cached `Arc<RenderedDocument>`s
    // across paginated reads until display overlay epoch changes or snapshot closes.
    let split_arc_1 = session
        .decompile_document_arc(split_doc_ref, &SessionDecompileOptions::default())
        .expect("decompile_document_arc 1");
    let split_arc_2 = session
        .decompile_document_arc(split_doc_ref, &SessionDecompileOptions::default())
        .expect("decompile_document_arc 2");
    assert!(
        Arc::ptr_eq(&split_arc_1, &split_arc_2),
        "repeated decompile_document_arc at unchanged overlay epoch must hit per-snapshot cache"
    );

    let fn_arc_1 = session
        .decompile_function_arc(sink_inst.func, &SessionDecompileOptions::default())
        .expect("decompile_function_arc 1");
    let fn_arc_2 = session
        .decompile_function_arc(sink_inst.func, &SessionDecompileOptions::default())
        .expect("decompile_function_arc 2");
    assert!(
        Arc::ptr_eq(&fn_arc_1, &fn_arc_2),
        "repeated decompile_function_arc at unchanged overlay epoch must hit per-snapshot cache"
    );
    assert_eq!(fn_arc_1.function, Some(sink_inst.func));
    let fn_sel = fn_arc_1.resolve_selection(SelectionQuery::Instruction { inst: sink_inst });
    let fn_anchor = fn_sel
        .primary_anchor
        .expect("single-function view must anchor sink_inst");
    assert!(
        fn_arc_1.text[fn_anchor.utf8_start as usize..fn_anchor.utf8_end as usize]
            .contains("SINK_ABC")
    );

    // Clearing the display overlay invalidates overlay-dependent cached renders, and bounded
    // `wait_job_timeout` + `evict_scan` + `close_snapshot` return reserved_bytes to 0.
    let cleared = session
        .set_display_name_cache(opened.snapshot, None)
        .expect("clear display overlay");
    assert_eq!(cleared.display_overlay_epoch, 2);
    let split_arc_after = session
        .decompile_document_arc(split_doc_ref, &SessionDecompileOptions::default())
        .expect("decompile_document_arc after overlay clear");
    assert!(!Arc::ptr_eq(&split_arc_1, &split_arc_after));
    assert_eq!(split_arc_after.overlay_epoch, 2);
    // Exercise 4-entry LRU eviction: rendering 5 distinct option sets evicts the oldest entry
    // while keeping total reserved memory strictly accounted.
    let mut first_lru: Option<Arc<erek::session::RenderedDocument>> = None;
    for idx in 0..5usize {
        let opts = SessionDecompileOptions {
            ts: (idx & 1) != 0,
            line_anchors: (idx & 2) != 0,
            call_entry: (idx & 4) != 0,
            ..SessionDecompileOptions::default()
        };
        let rendered = session
            .decompile_document_arc(split_doc_ref, &opts)
            .expect("LRU fill render");
        if idx == 0 {
            first_lru = Some(rendered);
        }
    }
    let first_reloaded = session
        .decompile_document_arc(split_doc_ref, &SessionDecompileOptions::default())
        .expect("reload after 4-entry LRU eviction");
    assert!(
        !Arc::ptr_eq(first_lru.as_ref().unwrap(), &first_reloaded),
        "5th distinct render must evict oldest entry from 4-slot per-snapshot LRU cache"
    );
    drop((
        split_arc_1,
        split_arc_2,
        fn_arc_1,
        fn_arc_2,
        split_arc_after,
        first_lru,
        first_reloaded,
    ));

    let cfg2 = preset::parse_taint_toml(
        "[[sources]]\nkind = \"global_load\"\nname = \"SRC\"\n\
         [[sinks]]\nkind = \"call\"\nname = \"SINK_ABC\"\n",
    )
    .unwrap();
    let job = session
        .start_taint_job(TaintScanRequest::new(opened.snapshot, cfg2))
        .expect("start_taint_job");
    let _zero_poll = session
        .wait_job_timeout(job, std::time::Duration::ZERO)
        .expect("wait_job_timeout zero");
    let waited = session
        .wait_job_timeout(job, std::time::Duration::from_secs(30))
        .expect("wait_job_timeout");
    let job_scan = match waited {
        erek::session::JobStatus::Completed { summary, .. } => summary.scan,
        other => panic!("expected Completed from wait_job_timeout, got {other:?}"),
    };
    session.evict_job(job).expect("evict_job");
    session.evict_scan(job_scan).expect("evict job_scan");
    session.evict_scan(scan.scan).expect("evict sync scan");
    session
        .close_snapshot(opened.snapshot)
        .expect("close snapshot");
    assert_eq!(session.status().memory.reserved_bytes, 0);
}

#[test]
fn session_name_cache_accounting_shared_ownership_and_terminal_job_eviction() {
    let abc = build_foldable_abc();

    let session = Session::with_config(
        SessionConfig::new()
            .with_pool(PoolConfig::new().with_jobs(Some(2)))
            .with_max_retained_terminal_jobs(2),
    );
    let snap1 = session
        .open_bytes(&abc, "fold1.abc", OpenOptions::new())
        .expect("open snap1");
    let snap2 = session
        .open_bytes(&abc, "fold2.abc", OpenOptions::new())
        .expect("open snap2");
    let base_reserved = session.status().memory.reserved_bytes;

    // 1. W5-B1: Attaching a populated `NameCache` with ZERO matching symbols on `fold.abc`
    //    must still charge `NameCache::approx_heap_bytes()` to `Session::admission()`.
    let unmatched_nc = Arc::new(
        NameCache::from_json_str(
            r##"{
                "entryPackageInfo": "unmatched|1.0.0",
                "PropertyCache": {
                    "unmatchedPropertyAlpha": "zz1",
                    "unmatchedPropertyBeta": "zz2"
                },
                "entry/src/main/ets/unmatched/File.ets": {
                    "obfName": "entry/src/main/ets/x/y.ets",
                    "IdentifierCache": { "#unmatchedFn": "q9" },
                    "MemberMethodCache": {}
                }
            }"##,
        )
        .expect("parse unmatched NameCache"),
    );
    assert!(unmatched_nc.approx_heap_bytes() > 0);
    let after_ov1 = session
        .set_display_name_cache(snap1.snapshot, Some(Arc::clone(&unmatched_nc)))
        .expect("attach unmatched NameCache to snap1");
    assert!(after_ov1.has_display_overlay);
    let reserved_one_nc = session.status().memory.reserved_bytes;
    assert!(
        reserved_one_nc >= base_reserved + unmatched_nc.approx_heap_bytes(),
        "non-matching retained NameCache must still reserve its heap bytes ({reserved_one_nc} vs base {base_reserved})"
    );

    // 2. Shared `Arc<NameCache>` attached to `snap2` charges per-snapshot view overhead only,
    //    without double-charging the shared `NameCache` heap tables.
    let _after_ov2 = session
        .set_display_name_cache(snap2.snapshot, Some(Arc::clone(&unmatched_nc)))
        .expect("attach shared NameCache to snap2");
    let reserved_shared_nc = session.status().memory.reserved_bytes;
    let delta_second_attach = reserved_shared_nc.saturating_sub(reserved_one_nc);
    assert!(
        delta_second_attach < unmatched_nc.approx_heap_bytes(),
        "shared Arc<NameCache> must not double-charge NameCache heap ({delta_second_attach} vs {})",
        unmatched_nc.approx_heap_bytes()
    );

    // 3. Clearing `snap1`'s overlay keeps the shared `NameCache` reservation alive while `snap2`
    //    still retains it; replacing `snap2`'s overlay and then clearing/closing returns cleanly.
    session
        .set_display_name_cache(snap1.snapshot, None)
        .expect("clear snap1 overlay");
    assert!(
        session.status().memory.reserved_bytes >= base_reserved + unmatched_nc.approx_heap_bytes()
    );
    let replacement_nc = Arc::new(
        NameCache::from_json_str(
            r#"{"entryPackageInfo":"rep|1.0.0","PropertyCache":{"otherProp":"k1"}}"#,
        )
        .expect("parse replacement NameCache"),
    );
    session
        .set_display_name_cache(snap2.snapshot, Some(replacement_nc))
        .expect("replace snap2 overlay");
    session
        .set_display_name_cache(snap2.snapshot, None)
        .expect("clear snap2 overlay");
    assert_eq!(session.status().memory.reserved_bytes, base_reserved);

    // 4. Unsuccessful overlay update on a tight session preserves the existing snapshot & accounting.
    let tight = Session::with_config(
        SessionConfig::new()
            .with_soft_memory_budget_bytes(base_reserved)
            .with_pool(PoolConfig::new().with_jobs(Some(1))),
    );
    let tight_snap = tight
        .open_bytes(&abc, "tight.abc", OpenOptions::new())
        .expect("open tight.abc");
    let tight_before = tight.status().memory.reserved_bytes;
    let ov_err = tight
        .set_display_name_cache(tight_snap.snapshot, Some(Arc::clone(&unmatched_nc)))
        .unwrap_err();
    assert_eq!(ov_err.code(), ErrorCode::AdmissionRejected);
    assert_eq!(tight.status().memory.reserved_bytes, tight_before);
    tight
        .close_snapshot(tight_snap.snapshot)
        .expect("close tight_snap");
    assert_eq!(tight.status().memory.reserved_bytes, 0);

    // 5. W5-M3: Automatic FIFO eviction of terminal jobs beyond `max_retained_terminal_jobs == 2`
    //    evicts the oldest finished job (`StaleHandle`) and releases its `JobEntry` reservation.
    let cfg = preset::parse_taint_toml(
        "[[sources]]\nkind = \"global_load\"\nname = \"SRC\"\n\
         [[sinks]]\nkind = \"call\"\nname = \"SINK\"\n",
    )
    .expect("parse taint toml");
    let mut job_ids = Vec::new();
    let mut scan_ids = Vec::new();
    for _ in 0..4 {
        let jid = session
            .start_taint_job(TaintScanRequest::new(snap1.snapshot, cfg.clone()))
            .expect("start_taint_job");
        let summary = session.wait_job(jid).expect("wait_job");
        job_ids.push(jid);
        scan_ids.push(summary.scan);
    }
    let st = session.status();
    assert!(
        st.total_jobs <= 2,
        "expected terminal job cap <= 2, got {}",
        st.total_jobs
    );
    assert_eq!(
        session.job_status(job_ids[0]).unwrap_err().code(),
        ErrorCode::StaleHandle
    );
    for &jid in &job_ids {
        let _ = session.evict_job(jid);
    }
    for sid in scan_ids {
        session.evict_scan(sid).expect("evict_scan");
    }

    // 6. W5-M1: Pool initialization errors preserve original `ErrorStage::Config` + `InvalidArgument`.
    let bad_pool_sess =
        Session::with_config(SessionConfig::new().with_pool(PoolConfig::new().with_jobs(Some(0))));
    let pool_err = bad_pool_sess
        .set_display_name_cache(snap1.snapshot, None)
        .unwrap_err();
    // Note: `snap1` belongs to `session`, so `bad_pool_sess` rejects unknown handle; verify `open_bytes`
    // and direct `PoolConfig::build_pool` preserve stage/code too:
    assert_eq!(pool_err.code(), ErrorCode::UnknownHandle);
    let open_zero_err = bad_pool_sess
        .open_bytes(&abc, "fold.abc", OpenOptions::new())
        .unwrap_err();
    assert_eq!(open_zero_err.stage(), ErrorStage::Config);
    assert_eq!(open_zero_err.code(), ErrorCode::InvalidArgument);

    session.close_snapshot(snap1.snapshot).expect("close snap1");
    session.close_snapshot(snap2.snapshot).expect("close snap2");
    assert_eq!(session.status().memory.reserved_bytes, 0);
}

#[test]
fn session_zero_terminal_job_cap_bounded_failed_diag_and_container_pre_reservation() {
    let abc = build_foldable_abc();

    // 1. `max_retained_terminal_jobs == 0`: scheduling-independent verification whether
    //    `wait_job` enters `lookup_job` before or after the worker thread prunes `jid`,
    //    plus `abort_and_evict_job` reaping the produced `ScanId` even after `jid` is pruned.
    let zero_cap_session = Session::with_config(
        SessionConfig::new()
            .with_pool(PoolConfig::new().with_jobs(Some(1)))
            .with_max_retained_terminal_jobs(0),
    );
    let snap = zero_cap_session
        .open_bytes(&abc, "zero_cap.abc", OpenOptions::new())
        .expect("open zero_cap.abc");
    let cfg = preset::parse_taint_toml(
        "[[sources]]\nkind = \"global_load\"\nname = \"SRC\"\n\
         [[sinks]]\nkind = \"call\"\nname = \"SINK\"\n",
    )
    .expect("parse taint toml");
    let jid = zero_cap_session
        .start_taint_job(TaintScanRequest::new(snap.snapshot, cfg.clone()))
        .expect("start_taint_job");
    match zero_cap_session.wait_job(jid) {
        Ok(summary) => {
            assert_eq!(
                zero_cap_session.status().total_jobs,
                0,
                "cap == 0 must prune completed job entry before waking waiters"
            );
            assert_eq!(
                zero_cap_session.job_status(jid).unwrap_err().code(),
                ErrorCode::StaleHandle
            );
            zero_cap_session
                .evict_scan(summary.scan)
                .expect("evict scan");
        }
        Err(err) => {
            // Worker completed and pruned `jid` before `wait_job` acquired `Arc<JobEntry>`.
            assert_eq!(err.code(), ErrorCode::StaleHandle);
            assert_eq!(zero_cap_session.status().total_jobs, 0);
            let scans = zero_cap_session.status().scans;
            assert_eq!(scans.len(), 1);
            zero_cap_session.evict_scan(scans[0]).expect("evict scan");
        }
    }

    // Verify `abort_and_evict_job` reaps a job's produced `ScanId` even after `cap == 0`
    // has already pruned `JobId` from `reg.jobs` (`W5-B2/M3`).
    let jid2 = zero_cap_session
        .start_taint_job(TaintScanRequest::new(snap.snapshot, cfg))
        .expect("start_taint_job 2");
    let _ = zero_cap_session.wait_job(jid2);
    assert_eq!(zero_cap_session.status().total_jobs, 0);
    assert_eq!(zero_cap_session.status().live_scans, 1);
    zero_cap_session.abort_and_evict_job(jid2);
    assert_eq!(
        zero_cap_session.status().live_scans,
        0,
        "abort_and_evict_job must reap scan via origin_job even after JobId was pruned"
    );
    zero_cap_session
        .close_snapshot(snap.snapshot)
        .expect("close snap");
    assert_eq!(zero_cap_session.status().memory.reserved_bytes, 0);

    // 2. Failed background job under a 100%-saturated soft budget bounds its terminal
    //    `Diagnostic` within the upfront `JobEntry` reservation (zero uncharged bytes)
    //    and releases cleanly back to `0`.
    let saturated_session =
        Session::with_config(SessionConfig::new().with_pool(PoolConfig::new().with_jobs(Some(1))));
    let sat_snap = saturated_session
        .open_bytes(&abc, "sat.abc", OpenOptions::new())
        .expect("open sat.abc");
    let bad_cfg = erek::taint::TaintConfig {
        alias_rung: 99,
        ..erek::taint::TaintConfig::default()
    };
    let avail_before_job = saturated_session.admission().available_bytes();
    // Leave exact room for `JobEntry` upfront reservation (`1024` bytes), saturating the rest.
    let filler_bytes = avail_before_job.saturating_sub(1024);
    let filler = saturated_session
        .admission()
        .try_reserve(filler_bytes, ErrorStage::Session, "test_saturate")
        .expect("reserve filler");
    let failed_job = saturated_session
        .start_taint_job(TaintScanRequest::new(sat_snap.snapshot, bad_cfg))
        .expect("start failing job at exact JobEntry headroom");
    let wait_err = saturated_session
        .wait_job(failed_job)
        .expect_err("alias_rung 99 must fail");
    assert_eq!(wait_err.code(), ErrorCode::InvalidConfig);
    assert!(
        saturated_session.status().memory.reserved_bytes
            <= saturated_session.admission().soft_budget_bytes()
    );
    drop(filler);
    saturated_session
        .evict_job(failed_job)
        .expect("evict failed_job");
    saturated_session
        .close_snapshot(sat_snap.snapshot)
        .expect("close sat_snap");
    assert_eq!(saturated_session.status().memory.reserved_bytes, 0);

    // 3. Container pre-reservation rejects oversized archives from central-directory
    //    uncompressed sizes before payload inflation and leaks zero reserved bytes.
    let mut zip = erek::pkg::StoredZipBuilder::new();
    zip.add_file("ets/modules.abc", &abc).unwrap();
    let hap_bytes = zip.finish().unwrap();
    let tiny_container_sess = Session::with_config(
        SessionConfig::new()
            .with_soft_memory_budget_bytes((hap_bytes.len() as u64) + 64)
            .with_pool(PoolConfig::new().with_jobs(Some(1))),
    );
    let rej = tiny_container_sess
        .open_bytes(&hap_bytes, "tiny.hap", OpenOptions::new())
        .expect_err("container unpacked payload exceeds remaining 64 bytes");
    assert_eq!(rej.code(), ErrorCode::AdmissionRejected);
    assert_eq!(tiny_container_sess.status().memory.reserved_bytes, 0);

    // 4. Multi-module `.hap` shares one `Arc<[u8]>` `module.json` across all sibling
    //    `InputModule`s and charges the manifest once (rather than `N * manifest_len`).
    let mut big_manifest = String::from(r#"{"module":{"name":"entry","type":"entry","metadata":""#);
    big_manifest.push_str(&"M".repeat(64 * 1024));
    big_manifest.push_str(r#""}}"#);
    let mut multi_zip = erek::pkg::StoredZipBuilder::new();
    multi_zip
        .add_file("module.json", big_manifest.as_bytes())
        .unwrap();
    for idx in 0..8 {
        multi_zip
            .add_file(&format!("ets/mod_{idx}.abc"), &abc)
            .unwrap();
    }
    let multi_hap = multi_zip.finish().unwrap();
    let unpacked_mods =
        erek::input::load_bytes(&multi_hap, "multi.hap", erek::input::ModuleSelection::All)
            .expect("load multi.hap");
    assert_eq!(unpacked_mods.len(), 8);
    let first_mj = unpacked_mods[0].module_json.as_ref().expect("module_json");
    for m in &unpacked_mods[1..] {
        assert!(
            Arc::ptr_eq(first_mj, m.module_json.as_ref().expect("module_json")),
            "sibling modules unpacked from one container must share a single Arc<[u8]> manifest"
        );
    }
    // Budget `384 KiB` easily holds `multi_hap` (~70 KiB) + 1 shared `64 KiB` manifest + 8 tiny modules,
    // whereas 8 duplicated `64 KiB` manifests (`512 KiB`) would have exceeded `384 KiB`.
    let shared_manifest_sess = Session::with_config(
        SessionConfig::new()
            .with_soft_memory_budget_bytes(384 * 1024)
            .with_pool(PoolConfig::new().with_jobs(Some(1))),
    );
    let multi_snap = shared_manifest_sess
        .open_bytes(&multi_hap, "multi.hap", OpenOptions::new())
        .expect("shared Arc<[u8]> manifest must fit within 384 KiB budget");
    assert_eq!(multi_snap.modules.len(), 8);
    shared_manifest_sess
        .close_snapshot(multi_snap.snapshot)
        .expect("close multi_snap");
    assert_eq!(shared_manifest_sess.status().memory.reserved_bytes, 0);

    // 5. `Session::load_name_cache` enforces `from_json_slice_with_max_heap_bytes` during
    //    `entryPackageInfo` prefix expansion, rejecting `< 16 KiB` JSON bombs that expand
    //    past a `128 KiB` soft budget with `ErrorCode::AdmissionRejected` before overshoot.
    let tmp_dir = std::env::temp_dir().join(format!(
        "erek_session_nc_bound_{}_{}",
        std::process::id(),
        snap.snapshot.raw()
    ));
    std::fs::create_dir_all(&tmp_dir).expect("create temp dir");
    let nc_path = tmp_dir.join("amplified_name_cache.json");
    let long_pkg = "pkg/".repeat(1024); // 4 KiB package prefix
    let mut nc_json = format!(r#"{{"entryPackageInfo":"{long_pkg}|1.0.0""#);
    for i in 0..160 {
        nc_json.push_str(&format!(r#","ets/f{i}.ets":{{"obfName":"ets/a{i}.ets"}}"#));
    }
    nc_json.push('}');
    assert!(nc_json.len() < 16 * 1024);
    std::fs::write(&nc_path, nc_json.as_bytes()).expect("write amplified nameCache.json");

    let tight_nc_sess = Session::with_config(
        SessionConfig::new()
            .with_soft_memory_budget_bytes(128 * 1024)
            .with_pool(PoolConfig::new().with_jobs(Some(1))),
    );
    let nc_err = tight_nc_sess.load_name_cache(&nc_path).expect_err(
        "prefix-amplified NameCache (>1.5 MiB expanded) must reject under 128 KiB budget",
    );
    assert_eq!(nc_err.code(), ErrorCode::AdmissionRejected);
    assert_eq!(tight_nc_sess.status().memory.reserved_bytes, 0);
    assert!(
        tight_nc_sess.status().memory.peak_reserved_bytes <= 128 * 1024,
        "peak reserved bytes must never exceed 128 KiB soft budget"
    );

    let ample_nc_sess = Session::with_config(
        SessionConfig::new()
            .with_soft_memory_budget_bytes(16 * 1024 * 1024)
            .with_pool(PoolConfig::new().with_jobs(Some(1))),
    );
    let loaded_nc = ample_nc_sess
        .load_name_cache(&nc_path)
        .expect("ample budget loads amplified NameCache cleanly");
    assert!(loaded_nc.approx_heap_bytes() > 512 * 1024);
    assert_eq!(ample_nc_sess.status().memory.reserved_bytes, 0);
    let _ = std::fs::remove_dir_all(&tmp_dir);

    // 6. Manifest-derived module-name amplification (`O(siblings * manifest.name.len())`
    //    staged names + `used_keys`) is budgeted against `AdmissionController` before
    //    allocating across sibling modules, even under `ModuleSelection::Named`.
    let huge_mod_name = "Module_".repeat(4096); // 28 KiB module name inside a ~29 KiB manifest
    let name_amp_manifest = format!(r#"{{"module":{{"name":"{huge_mod_name}","type":"entry"}}}}"#);
    let mut name_amp_zip = erek::pkg::StoredZipBuilder::new();
    name_amp_zip
        .add_file("module.json", name_amp_manifest.as_bytes())
        .unwrap();
    for idx in 0..24 {
        name_amp_zip
            .add_file(&format!("ets/s_{idx}.abc"), &abc)
            .unwrap();
    }
    let name_amp_hap = name_amp_zip.finish().unwrap();
    // Raw archive is < 45 KiB, but 24 sibling disambiguated names + `used_keys` exceed `1.3 MiB`.
    assert!(name_amp_hap.len() < 48 * 1024);
    let tight_name_amp_sess = Session::with_config(
        SessionConfig::new()
            .with_soft_memory_budget_bytes(256 * 1024)
            .with_pool(PoolConfig::new().with_jobs(Some(1))),
    );
    let name_amp_err = tight_name_amp_sess
        .open_bytes(
            &name_amp_hap,
            "name_amp.hap",
            OpenOptions {
                module: Some("nonexistent".to_owned()),
                ..OpenOptions::new()
            },
        )
        .expect_err(
            "manifest-name staging amplification (>1.3 MiB) must reject under 256 KiB budget",
        );
    assert_eq!(name_amp_err.code(), ErrorCode::AdmissionRejected);
    assert_eq!(tight_name_amp_sess.status().memory.reserved_bytes, 0);

    // 7. Nested `.app` `container_path` amplification (`O(siblings * nested_hap_name.len())`
    //    cloned inside `erek_pkg::PkgModule::extract_bounded`) and manifest
    //    `staticDepModuleInfos` dependency-array parsing are bounded prior to allocation.
    let mut inner_hap_zip = erek::pkg::StoredZipBuilder::new();
    let mut dep_manifest =
        String::from(r#"{"module":{"name":"nested_entry","type":"entry","staticDepModuleInfos":["#);
    for idx in 0..400 {
        if idx > 0 {
            dep_manifest.push(',');
        }
        dep_manifest.push_str(&format!(r#""dep_module_{idx:04}_shared_static_library""#));
    }
    dep_manifest.push_str("]}}");
    inner_hap_zip
        .add_file("module.json", dep_manifest.as_bytes())
        .unwrap();
    for idx in 0..32 {
        inner_hap_zip
            .add_file(&format!("ets/d{idx:03}/index.abc"), &abc)
            .unwrap();
    }
    let inner_hap_bytes = inner_hap_zip.finish().unwrap();
    let long_nested_hap_name = format!("{}.hap", "nested_pkg_".repeat(2500)); // ~27.5 KiB filename
    let mut outer_app_zip = erek::pkg::StoredZipBuilder::new();
    outer_app_zip
        .add_file("pack.info", br#"{"summary":{"modules":[]}}"#)
        .unwrap();
    outer_app_zip
        .add_file(&long_nested_hap_name, &inner_hap_bytes)
        .unwrap();
    let outer_app_bytes = outer_app_zip.finish().unwrap();
    let tight_app_sess = Session::with_config(
        SessionConfig::new()
            .with_soft_memory_budget_bytes(384 * 1024)
            .with_pool(PoolConfig::new().with_jobs(Some(1))),
    );
    let app_err = tight_app_sess
        .open_bytes(
            &outer_app_bytes,
            "nested_amp.app",
            OpenOptions {
                module: Some("nested_entry__index31".to_owned()),
                ..OpenOptions::new()
            },
        )
        .expect_err("32 * 27.5 KiB nested container_path clones (>880 KiB) must reject pre-allocation under 384 KiB budget");
    assert_eq!(app_err.code(), ErrorCode::AdmissionRejected);
    assert_eq!(tight_app_sess.status().memory.reserved_bytes, 0);

    // Under an ample budget, all 32 same-stem `ets/d*/index.abc` siblings resolve
    // deterministically via the `O(M log M)` collision suffix cursor (`nested_entry`,
    // `nested_entry__index`, `nested_entry__index2` .. `nested_entry__index31`).
    let ample_app_sess = Session::with_config(
        SessionConfig::new()
            .with_soft_memory_budget_bytes(16 * 1024 * 1024)
            .with_pool(PoolConfig::new().with_jobs(Some(1))),
    );
    let selected_snap = ample_app_sess
        .open_bytes(
            &outer_app_bytes,
            "nested_amp.app",
            OpenOptions {
                module: Some("nested_entry__index31".to_owned()),
                ..OpenOptions::new()
            },
        )
        .expect("ample budget opens disambiguated sibling nested_entry__index31 cleanly");
    assert_eq!(selected_snap.modules.len(), 1);
    assert_eq!(selected_snap.modules[0].name, "nested_entry__index31");
    ample_app_sess
        .close_snapshot(selected_snap.snapshot)
        .expect("close selected_snap");
    assert_eq!(ample_app_sess.status().memory.reserved_bytes, 0);

    // 8. Peak-only collision probe accounting & monotonic suffix cursor: 128 same-stem
    //    siblings (`ets/d000/index.abc`..`ets/d127/index.abc`) plus a pre-seeded
    //    `ets/pre/index2.abc` collision unpack cleanly under a tight `256 KiB` soft budget
    //    (whereas cumulative quadratic probe charging `128 * 127 / 2 * 48 = 390,144 B (~381 KiB)`
    //    would have rejected with `AdmissionRejected`), skipping `cur_entry__index2`
    //    via the advancing cursor and assigning `cur_entry__index129` to the last sibling.
    let mut cursor_zip = erek::pkg::StoredZipBuilder::new();
    cursor_zip
        .add_file(
            "module.json",
            br#"{"module":{"name":"cur_entry","type":"entry"}}"#,
        )
        .unwrap();
    cursor_zip.add_file("ets/modules.abc", &abc).unwrap();
    cursor_zip.add_file("ets/pre/index2.abc", &abc).unwrap();
    for idx in 0..128 {
        cursor_zip
            .add_file(&format!("ets/d{idx:03}/index.abc"), &abc)
            .unwrap();
    }
    let cursor_hap = cursor_zip.finish().unwrap();
    let tight_cursor_sess = Session::with_config(
        SessionConfig::new()
            .with_soft_memory_budget_bytes(256 * 1024)
            .with_pool(PoolConfig::new().with_jobs(Some(1))),
    );
    let cursor_snap = tight_cursor_sess
        .open_bytes(
            &cursor_hap,
            "cursor_tight.hap",
            OpenOptions {
                module: Some("cur_entry__index129".to_owned()),
                ..OpenOptions::new()
            },
        )
        .expect("peak-only probe accounting must fit 130 colliding siblings within 256 KiB");
    assert_eq!(cursor_snap.modules.len(), 1);
    assert_eq!(cursor_snap.modules[0].name, "cur_entry__index129");
    tight_cursor_sess
        .close_snapshot(cursor_snap.snapshot)
        .expect("close cursor_snap");
    assert_eq!(tight_cursor_sess.status().memory.reserved_bytes, 0);

    // 9. Bounded `ModuleSelection::Named` Debug-escaped selector diagnostics & bounded
    //    `erek_pkg::Error` wrapper messages:
    //    (a) A 4 KiB `\x01` control-char selector (which would expand > 20 KiB under
    //        unbounded `{want:?}`) stays bounded within a single <= 1,792-byte buffer.
    let ctrl_selector = "\x01".repeat(4096);
    let sel_err = tight_cursor_sess
        .open_bytes(
            &cursor_hap,
            "ctrl_sel.hap",
            OpenOptions {
                module: Some(ctrl_selector),
                ..OpenOptions::new()
            },
        )
        .expect_err("missing control-char module selector must return ModuleSelection");
    assert_eq!(sel_err.code(), ErrorCode::ModuleSelection);
    assert!(
        sel_err.message().len() <= 1792,
        "selection diagnostic message must be bounded <= 1792 B, got {} B",
        sel_err.message().len()
    );
    assert_eq!(tight_cursor_sess.status().memory.reserved_bytes, 0);

    //    (b) An unsupported-method ZIP entry carrying a 16 KiB borrowed UTF-8 filename wraps
    //        into a <= 384-byte outer `ContainerFormat` message (retaining the full inner
    //        `erek_pkg::Error::UnsupportedMethod` in `err.source()` without duplicating 16 KiB)
    //        and rejects with `AdmissionRejected` when soft budget cannot hold the source.
    let long_enc_name = format!("ets/{}.abc", "e".repeat(16 * 1024));
    let mut enc_zip = erek::pkg::StoredZipBuilder::new();
    enc_zip.add_raw_entry(
        long_enc_name.as_bytes(),
        99, // unsupported compression method
        0,
        abc.len() as u32,
        &abc,
    );
    let enc_hap = enc_zip.finish().unwrap();
    // `enc_hap` itself is ~32.5 KiB (16 KiB local-header name + 16 KiB CD name).
    // Under a 44 KiB budget (~11.5 KiB remaining after `open_bytes`), cloning even 1x
    // 16 KiB diagnostic name exceeds the budget and rejects cleanly with `AdmissionRejected`;
    // under a 56 KiB budget (~23.5 KiB remaining — large enough for 1x 16 KiB `#[source]`
    // name + <= 384 B wrapper, strictly smaller than 2x 16 KiB = 32 KiB duplication!),
    // `open_bytes` returns `ContainerFormat` with `#[source]` intact.
    let tight_enc_sess = Session::with_config(
        SessionConfig::new()
            .with_soft_memory_budget_bytes(44 * 1024)
            .with_pool(PoolConfig::new().with_jobs(Some(1))),
    );
    let enc_tight_err = tight_enc_sess
        .open_bytes(&enc_hap, "enc_16k.hap", OpenOptions::new())
        .expect_err("32.5 KiB archive + 16 KiB diagnostic name exceeds 44 KiB total");
    assert_eq!(enc_tight_err.code(), ErrorCode::AdmissionRejected);
    assert_eq!(tight_enc_sess.status().memory.reserved_bytes, 0);

    let fit_enc_sess = Session::with_config(
        SessionConfig::new()
            .with_soft_memory_budget_bytes(56 * 1024)
            .with_pool(PoolConfig::new().with_jobs(Some(1))),
    );
    let enc_fit_err = fit_enc_sess
        .open_bytes(&enc_hap, "enc_16k.hap", OpenOptions::new())
        .expect_err("unsupported entry must fail with ContainerFormat when budget fits 1x name");
    assert_eq!(enc_fit_err.code(), ErrorCode::ContainerFormat);
    assert!(
        enc_fit_err.message().len() <= 384,
        "outer wrapper message must not duplicate 16 KiB entry name: got {} B",
        enc_fit_err.message().len()
    );
    assert!(
        std::error::Error::source(&enc_fit_err).is_some(),
        "inner erek_pkg::Error::UnsupportedMethod must remain attached via #[source]"
    );
    assert_eq!(fit_enc_sess.status().memory.reserved_bytes, 0);
}
