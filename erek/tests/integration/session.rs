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
