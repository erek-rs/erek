//! End-to-end subprocess and protocol integration tests for `erek mcp` (`#148` Wave 5B).
//!
//! Exercises:
//! - Real-pipe subprocess `CARGO_BIN_EXE_erek --forensic -j 2 mcp` across the full
//!   lifecycle of all 10 bounded-item + bounded-byte paginated MCP tools, hybrid
//!   `.abc` + `.hbc` RNOH `.hap` cross-VM taint tracing, trace `InstRef` ->
//!   `erek_decompile` `SelectionQuery::Instruction` round-trip, corrupt-footer
//!   `.hbc` forensic recovery with zero `stdout` pollution, unified `max_bytes`
//!   multi-byte UTF-8 / astral emoji decompile windowing + `200+`-instruction
//!   `PaginatedSelection` bounding, all 5 `SelectionQuery` variants, `1 MiB`
//!   constant-string search preview bounding, `erek_tree` (`split_files`,
//!   `classes` with `class_fn_offset` continuation, `functions`, and deduplicated
//!   multi-page `all`), `erek_xrefs` (`callers`, `method_refs`, `callees`, and
//!   multi-page `all`), `erek_inspect_ir` byte-budget intra-block splits &
//!   `inst_offset` normalization, display overlay vs derived semantic restoration,
//!   sync & async jobs (`status`, `wait` with & without `timeout_ms`, `findings`,
//!   `cancel`, `evict`), and zero-leak memory cleanup (`reserved_bytes == 0`).
//! - Auto-detected dual framing (`\n`-delimited JSON-RPC with oversized-line
//!   session recovery and LSP `Content-Length`), batch cap (`MAX_BATCH_ITEMS = 64`),
//!   `u64` `1 TiB` `Content-Length` pre-allocation rejection (`i686`-clean),
//!   `256 KiB`-stack depth-64 acceptance vs depth-2000 `-32700` rejection,
//!   `BrokenPipe` exit `0`, `--timings` CLI rejection, MCP protocol version
//!   negotiation (`2025-06-18` / `2025-03-26` / `2024-11-05`), explicit `"id": null`
//!   rejection (`-32600`), `limit: 0` / `pta_budget: 0` rejection (`-32602`), and
//!   `isError: true` structured `Diagnostic` codes (`StaleHandle`, `UnknownHandle`,
//!   `AdmissionRejected`, `InvalidArgument`).

use std::collections::BTreeSet;
use std::io::{BufRead, BufReader, Cursor, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::common;
use erek::abc::{AccessFlags, Builder as AbcBuilder, SourceLang, Type};
use erek::abc_isa::{Bytecode, EncodedCode, EntityId, Imm, Label, Reg as AbcReg};
use erek::error::{Diagnostic, ErrorCode, ErrorKind, ErrorStage};
use erek::hbc::{FunctionId as HbcFunctionId, FunctionSpec, HbcBuilder};
use erek::hbc_isa::{HbcOp, HbcVersion, Reg as HbcReg};
use erek::session::{Session, SessionConfig};
use erek_cli::mcp::{
    MAX_BATCH_ITEMS, MAX_INCOMING_FRAME_BYTES, MIN_BATCH_BYTES, McpServeOptions, serve_io,
};
use serde_json::{Value, json};

fn mcp_tempdir(tag: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let seq = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("erek-mcp-test-{}-{tag}-{seq}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create mcp tempdir");
    dir
}

// ── Synthetic Bytecode & Hybrid Container Fixtures ────────────────────────────

/// Build an obfuscated + RNOH host `.abc` module (`L&com.example.app/entry/ets/a/b&;`)
/// containing:
/// - `g1`: reads `SRC`, stores onto `{ a: v0 }`, emits RNOH `DeviceEventEmitter`
///   `"onPush"` via `rnInstance.callRNFunction`, AND carries > 2,600 UTF-8 bytes
///   of multi-byte Chinese + 4-byte emoji literals (`"你好🚀🎉"`) so `max_bytes = 1024`
///   paginates across multiple UTF-8 char-aligned windows!
/// - `func_main_0`: multi-block branching CFG that calls `g1()` twice (giving `g1`
///   both `ConstMethodRef` and multiple caller xrefs, and `func_main_0` outgoing
///   callee xrefs).
/// - `mega_fn`: straight-line single basic block with 220+ live global calls so
///   `erek_decompile` with `SelectionQuery::Function` produces 200+ matching
///   anchors under `max_bytes: 1024, anchor_limit: 0`, and `erek_inspect_ir` splits
///   a single large block purely via `max_bytes: 1024`!
/// - `ext_decl`: external (bodiless, `0`-block) method declaration on an external
///   record for `erek_inspect_ir` empty-block coverage.
fn build_rich_host_abc() -> Vec<u8> {
    let mut b = AbcBuilder::new();
    b.set_api(12, "");
    let rec = b.add_class("L&com.example.app/entry/ets/a/b&;");
    b.class_set_source_lang(rec, SourceLang::EcmaScript);
    let proto = b.create_proto(Type::Void, &[]);
    let _ = b.class_add_method(rec, "ext_decl", proto, AccessFlags::STATIC, &[], 0, 0);
    let ph = EntityId(u16::MAX as u32);

    let unicode_chunk_a = format!("bannerA_{}", "你好🚀🎉αβγ_".repeat(75));
    let unicode_chunk_b = format!("bannerB_{}", "鸿蒙🔥✨世界_".repeat(75));

    let EncodedCode {
        code: g1_code,
        inst_offsets: g1_off,
    } = erek::abc_isa::encode(&[
        Bytecode::LdaStr(ph),                                                    // 0
        Bytecode::Sta(AbcReg(6)),                                                // 1
        Bytecode::LdaStr(ph),                                                    // 2
        Bytecode::Sta(AbcReg(7)),                                                // 3
        Bytecode::Tryldglobalbyname(Imm(0), ph),                                 // 4: SRC
        Bytecode::Sta(AbcReg(0)),                                                // 5
        Bytecode::Createemptyobject,                                             // 6
        Bytecode::Sta(AbcReg(1)),                                                // 7
        Bytecode::Lda(AbcReg(0)),                                                // 8
        Bytecode::Stobjbyname(Imm(1), ph, AbcReg(1)),                            // 9: obj.a = SRC
        Bytecode::Lda(AbcReg(1)),                                                // 10
        Bytecode::Ldobjbyname(Imm(2), ph),                                       // 11: obj.a
        Bytecode::Sta(AbcReg(0)),                                                // 12
        Bytecode::Tryldglobalbyname(Imm(3), ph),                                 // 13: rnInstance
        Bytecode::Sta(AbcReg(2)),                                                // 14
        Bytecode::Createemptyarray(Imm(4)),                                      // 15
        Bytecode::Sta(AbcReg(3)),                                                // 16
        Bytecode::LdaStr(ph),                                                    // 17: "onPush"
        Bytecode::Stownbyindex(Imm(5), AbcReg(3), Imm(0)),                       // 18
        Bytecode::Lda(AbcReg(3)),                                                // 19
        Bytecode::Ldobjbyname(Imm(6), ph),                                       // 20: "push"
        Bytecode::Callthis1(Imm(7), AbcReg(3), AbcReg(0)),                       // 21
        Bytecode::Lda(AbcReg(2)),                                                // 22
        Bytecode::Ldobjbyname(Imm(8), ph), // 23: "callRNFunction"
        Bytecode::Sta(AbcReg(4)),          // 24
        Bytecode::LdaStr(ph),              // 25: "DeviceEventEmitter"
        Bytecode::Sta(AbcReg(5)),          // 26
        Bytecode::LdaStr(ph),              // 27: "emit"
        Bytecode::Sta(AbcReg(8)),          // 28
        Bytecode::Lda(AbcReg(4)),          // 29
        Bytecode::Callthis3(Imm(9), AbcReg(2), AbcReg(5), AbcReg(8), AbcReg(3)), // 30
        Bytecode::Tryldglobalbyname(Imm(10), ph), // 31: LOG_UNICODE
        Bytecode::Callargs2(Imm(11), AbcReg(6), AbcReg(7)), // 32
        Bytecode::Returnundefined,         // 33
    ])
    .expect("encode g1");

    let g1 = b.class_add_method(rec, "g1", proto, AccessFlags::STATIC, &g1_code, 10, 3);
    let s_ua = b.add_string(&unicode_chunk_a);
    let s_ub = b.add_string(&unicode_chunk_b);
    let s_src = b.add_string("SRC");
    let s_prop_a = b.add_string("a");
    let s_rn = b.add_string("rnInstance");
    let s_ev = b.add_string("onPush");
    let s_push = b.add_string("push");
    let s_call_rn = b.add_string("callRNFunction");
    let s_dee = b.add_string("DeviceEventEmitter");
    let s_emit = b.add_string("emit");
    let s_log = b.add_string("LOG_UNICODE");

    for (inst_idx, sid) in [
        (0usize, s_ua),
        (2, s_ub),
        (4, s_src),
        (9, s_prop_a),
        (11, s_prop_a),
        (13, s_rn),
        (17, s_ev),
        (20, s_push),
        (23, s_call_rn),
        (25, s_dee),
        (27, s_emit),
        (31, s_log),
    ] {
        b.relocate_code_id(
            g1,
            g1_off[inst_idx],
            0,
            erek::abc::builder::CodeEntity::String(sid),
        )
        .expect("relocate g1 string");
    }

    // `mega_fn`: 115 side-effecting `Tryldglobalbyname("TICK"); Ldai(i); Sta(v0); Callarg1(v0)`
    // sequences (> 230 SSA instructions & > 115 statement anchors in one basic block).
    let mut mega_insns = Vec::with_capacity(470);
    let mut tick_reloc_slots = Vec::with_capacity(115);
    for i in 0..115i64 {
        tick_reloc_slots.push(mega_insns.len());
        mega_insns.push(Bytecode::Tryldglobalbyname(Imm(i & 0x7f), ph));
        mega_insns.push(Bytecode::Sta(AbcReg(0)));
        mega_insns.push(Bytecode::Ldai(Imm(i)));
        mega_insns.push(Bytecode::Sta(AbcReg(1)));
        mega_insns.push(Bytecode::Lda(AbcReg(0)));
        mega_insns.push(Bytecode::Callarg1(Imm((i + 1) & 0x7f), AbcReg(1)));
    }
    mega_insns.push(Bytecode::Returnundefined);
    let EncodedCode {
        code: mega_code,
        inst_offsets: mega_off,
    } = erek::abc_isa::encode(&mega_insns).expect("encode mega_fn");
    let mega_mh = b.class_add_method(rec, "mega_fn", proto, AccessFlags::STATIC, &mega_code, 4, 3);
    let s_tick = b.add_string("TICK");
    for slot in tick_reloc_slots {
        b.relocate_code_id(
            mega_mh,
            mega_off[slot],
            0,
            erek::abc::builder::CodeEntity::String(s_tick),
        )
        .expect("relocate TICK");
    }

    // `func_main_0` branches across multiple blocks and invokes both `g1()` and `mega_fn()`.
    let EncodedCode {
        code: main_code,
        inst_offsets: main_off,
    } = erek::abc_isa::encode(&[
        Bytecode::Definefunc(Imm(0), ph, Imm(0)), // 0 -> g1
        Bytecode::Sta(AbcReg(0)),                 // 1
        Bytecode::Definefunc(Imm(1), ph, Imm(0)), // 2 -> mega_fn
        Bytecode::Sta(AbcReg(1)),                 // 3
        Bytecode::Tryldglobalbyname(Imm(2), ph),  // 4 -> RUN_FLAG
        Bytecode::Jeqz(Label(10)),                // 5 -> jumps to Returnundefined (10)
        Bytecode::Lda(AbcReg(0)),                 // 6
        Bytecode::Callarg0(Imm(3)),               // 7 -> g1()
        Bytecode::Lda(AbcReg(1)),                 // 8
        Bytecode::Callarg0(Imm(4)),               // 9 -> mega_fn()
        Bytecode::Returnundefined,                // 10
    ])
    .expect("encode func_main_0");
    let main_mh = b.class_add_method(
        rec,
        "func_main_0",
        proto,
        AccessFlags::STATIC,
        &main_code,
        4,
        3,
    );
    let s_flag = b.add_string("RUN_FLAG");
    b.relocate_code_id(
        main_mh,
        main_off[0],
        0,
        erek::abc::builder::CodeEntity::Method(g1),
    )
    .expect("relocate g1 method");
    b.relocate_code_id(
        main_mh,
        main_off[2],
        0,
        erek::abc::builder::CodeEntity::Method(mega_mh),
    )
    .expect("relocate mega_fn method");
    b.relocate_code_id(
        main_mh,
        main_off[4],
        0,
        erek::abc::builder::CodeEntity::String(s_flag),
    )
    .expect("relocate RUN_FLAG");

    b.deduplicate();
    b.finalize().expect("finalize rich host abc")
}

/// Build a guest React Native `.hbc` bundle carrying:
/// - `global`: registers `DeviceEventEmitter.addListener("onPush", onPushCb)` AND
///   loads a **`> 1 MiB` (`~1.1 MiB`) multi-byte UTF-8 constant string** containing
///   `"DEEP_SECRET_NEEDLE_🚀"` past byte offset `800,000`.
/// - `onPushCb(payload)`: forwards `payload` into `SINK_HBC(payload)`.
fn build_guest_hbc_with_1mib_string() -> Vec<u8> {
    let mut b = HbcBuilder::new(HbcVersion::V96);
    let s_global = b.add_string("global");
    let s_cb = b.add_string("onPushCb");
    let s_dee = b.add_string("DeviceEventEmitter");
    let s_add = b.add_string("addListener");
    let s_ev = b.add_string("onPush");
    let s_sink = b.add_string("SINK_HBC");

    let prefix = "前🚀缀_".repeat(75_000); // 825,000 bytes
    let suffix = "_尾🎉部".repeat(25_000); // 275,000 bytes
    let giant_const = format!("{prefix}DEEP_SECRET_NEEDLE_🚀{suffix}");
    assert!(giant_const.len() > 1_048_576);
    let s_giant = b.add_string(&giant_const);

    let mut fn0 = FunctionSpec::new(
        s_global,
        1,
        8,
        vec![
            HbcOp::LoadConstString {
                dst: HbcReg(7),
                str_id: s_giant,
            },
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
        2,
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

    b.build().expect("build guest .hbc with 1 MiB string")
}

fn build_corrupt_footer_hbc() -> Vec<u8> {
    let mut hbc = common::tiny_hbc();
    let last = hbc.len() - 1;
    hbc[last] ^= 0xFF; // flip SHA-1 footer digest byte
    hbc
}

// ── Pipe Client Harness for Subprocess `erek mcp` ────────────────────────────

struct McpPipeClient {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl McpPipeClient {
    fn spawn(args: &[&str]) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_erek"))
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn `erek mcp` subprocess");
        let stdin = child.stdin.take().expect("piped stdin");
        let stdout = BufReader::new(child.stdout.take().expect("piped stdout"));
        Self {
            child,
            stdin: Some(stdin),
            stdout,
            next_id: 1,
        }
    }

    fn send_raw_bytes(&mut self, raw: &[u8]) {
        let stdin = self.stdin.as_mut().expect("stdin open");
        stdin.write_all(raw).expect("write raw stdin bytes");
        stdin.flush().expect("flush stdin");
    }

    fn send_line_raw(&mut self, json_msg: &Value) {
        let stdin = self.stdin.as_mut().expect("stdin open");
        let bytes = serde_json::to_vec(json_msg).expect("serialize req");
        stdin.write_all(&bytes).expect("write json line");
        stdin.write_all(b"\n").expect("write newline");
        stdin.flush().expect("flush stdin");
    }

    fn read_line_json(&mut self) -> Value {
        let mut line = String::new();
        let n = self
            .stdout
            .read_line(&mut line)
            .expect("read stdout line from `erek mcp`");
        assert!(n > 0, "unexpected EOF on `erek mcp` stdout");
        serde_json::from_str(&line).unwrap_or_else(|e| {
            panic!("`erek mcp` stdout emitted non-JSON-RPC pollution: {e}: {line:?}")
        })
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        self.send_line_raw(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        }));
        let resp = self.read_line_json();
        assert_eq!(resp["jsonrpc"], "2.0");
        assert_eq!(resp["id"], id, "mismatched response id: {resp}");
        assert!(
            resp.get("error").is_none(),
            "unexpected JSON-RPC error for {method}: {resp}"
        );
        resp["result"].clone()
    }

    fn call_tool_ok(&mut self, name: &str, arguments: Value) -> Value {
        let res = self.request(
            "tools/call",
            json!({
                "name": name,
                "arguments": arguments
            }),
        );
        assert_eq!(
            res["isError"], false,
            "expected isError=false for tool {name}, got: {res}"
        );
        let text = res["content"][0]["text"]
            .as_str()
            .expect("content[0].text string");
        let parsed_text: Value = serde_json::from_str(text).expect("content[0].text valid JSON");
        assert_eq!(parsed_text, res["structuredContent"]);
        res["structuredContent"].clone()
    }

    fn call_tool_domain_err(&mut self, name: &str, arguments: Value) -> Diagnostic {
        let res = self.request(
            "tools/call",
            json!({
                "name": name,
                "arguments": arguments
            }),
        );
        assert_eq!(
            res["isError"], true,
            "expected isError=true for tool {name}, got: {res}"
        );
        let text = res["content"][0]["text"]
            .as_str()
            .expect("diagnostic content[0].text");
        let from_text: Diagnostic =
            serde_json::from_str(text).expect("deserialize Diagnostic from text");
        let from_structured: Diagnostic = serde_json::from_value(res["structuredContent"].clone())
            .expect("deserialize Diagnostic from structuredContent");
        assert_eq!(from_text, from_structured);
        from_structured
    }

    fn close_and_wait(mut self) -> std::process::Output {
        drop(self.stdin.take());
        let mut leftover_stdout = Vec::new();
        self.stdout
            .read_to_end(&mut leftover_stdout)
            .expect("drain remaining stdout");
        assert!(
            leftover_stdout.is_empty(),
            "unexpected trailing bytes on stdout after clean shutdown: {:?}",
            String::from_utf8_lossy(&leftover_stdout)
        );
        self.child.wait_with_output().expect("wait for `erek mcp`")
    }
}

// ── 1. Full Subprocess E2E Lifecycle Across All 10 MCP Tools ──────────────────

#[test]
fn subprocess_mcp_e2e_exercises_all_10_paginated_tools_forensic_purity_and_zero_leak_cleanup() {
    let dir = mcp_tempdir("subprocess-e2e");

    let host_abc = build_rich_host_abc();
    let guest_hbc = build_guest_hbc_with_1mib_string();
    let hybrid_hap = common::zip(&[
        (
            "module.json",
            br#"{"app":{"bundleName":"com.example.rnoh"},"module":{"name":"entry","type":"entry"}}"#,
        ),
        ("ets/modules.abc", &host_abc),
        ("resources/rawfile/bundle.harmony.js", &guest_hbc),
    ]);
    let hap_path = dir.join("hybrid_rnoh.hap");
    std::fs::write(&hap_path, &hybrid_hap).expect("write hybrid_rnoh.hap");

    let corrupt_hbc_path = dir.join("tampered.hbc");
    std::fs::write(&corrupt_hbc_path, build_corrupt_footer_hbc()).expect("write tampered.hbc");

    let name_cache_path = dir.join("nameCache.json");
    std::fs::write(&name_cache_path, common::OBFUSCATED_NAME_CACHE_JSON)
        .expect("write nameCache.json");

    let mut client = McpPipeClient::spawn(&["--forensic", "-j", "2", "mcp"]);

    // 1. `initialize` + `notifications/initialized` (zero stdout reply!) + `tools/list`
    let init_res = client.request(
        "initialize",
        json!({
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": { "name": "erek-e2e-test", "version": "1.0.0" }
        }),
    );
    assert_eq!(init_res["protocolVersion"], "2025-03-26");
    assert_eq!(init_res["capabilities"]["tools"]["listChanged"], false);
    assert_eq!(init_res["serverInfo"]["name"], "erek");
    assert_eq!(init_res["serverInfo"]["version"], env!("CARGO_PKG_VERSION"));

    // Notifications (omitted `"id"`, even with arbitrary/scalar `params`) MUST emit
    // zero response frames on stdout.
    client.send_line_raw(&json!({
        "jsonrpc": "2.0",
        "method": "notifications/initialized"
    }));
    client.send_line_raw(&json!({
        "jsonrpc": "2.0",
        "method": "notifications/cancelled",
        "params": { "requestId": 999, "reason": "noop" }
    }));

    // Unknown forward-compatible key in `tools/call` `params` (alongside `_meta`) works cleanly!
    let ping_res = client.request("ping", json!({}));
    assert_eq!(ping_res, json!({}));

    let list_res = client.request("tools/list", json!({}));
    let tools_arr = list_res["tools"].as_array().expect("tools array");
    assert_eq!(tools_arr.len(), 10);
    let tool_names: BTreeSet<&str> = tools_arr
        .iter()
        .map(|t| {
            assert!(t["description"].as_str().is_some_and(|d| !d.is_empty()));
            assert_eq!(t["inputSchema"]["type"], "object");
            t["name"].as_str().expect("tool name")
        })
        .collect();
    let expected_names: BTreeSet<&str> = [
        "erek_open",
        "erek_session",
        "erek_tree",
        "erek_search",
        "erek_decompile",
        "erek_inspect_ir",
        "erek_xrefs",
        "erek_taint_scan",
        "erek_job",
        "erek_taint_trace",
    ]
    .into_iter()
    .collect();
    assert_eq!(tool_names, expected_names);

    // 2. `erek_open`:
    //    (a) Corrupt-footer `.hbc` in `--forensic` mode recovers cleanly with
    //        `forensic_warnings >= 1` and ZERO forensic chatter on `stdout`.
    let forensic_open = client.call_tool_ok(
        "erek_open",
        json!({
            "path": corrupt_hbc_path.to_str().unwrap()
        }),
    );
    let forensic_snap = forensic_open["snapshot"]
        .as_u64()
        .expect("forensic snap id");
    assert_eq!(forensic_open["total_modules"], 1);
    assert!(
        forensic_open["modules"][0]["forensic_warnings"]
            .as_u64()
            .unwrap()
            >= 1,
        "expected forensic warning count in summary: {forensic_open}"
    );

    //    (b) Oversized `\n`-delimited line (> 16 MiB) mid-session emits a `-32700`
    //        line error frame and KEEPS `forensic_snap` alive in the session!
    let mut big_line = vec![b'a'; MAX_INCOMING_FRAME_BYTES + 128];
    big_line.push(b'\n');
    client.send_raw_bytes(&big_line);
    drop(big_line);
    let oversize_reply = client.read_line_json();
    assert_eq!(oversize_reply["id"], Value::Null);
    assert_eq!(oversize_reply["error"]["code"], -32700);

    //    (c) Hybrid `.abc` + `.hbc` RNOH `.hap` with `module_limit: 1` pagination,
    //        then page 2 via `erek_session` `snapshot_summary`.
    let open_p1 = client.call_tool_ok(
        "erek_open",
        json!({
            "path": hap_path.to_str().unwrap(),
            "module_offset": 0,
            "module_limit": 1
        }),
    );
    let base_snap = open_p1["snapshot"].as_u64().expect("base_snap id");
    assert_eq!(open_p1["total_modules"], 2);
    assert_eq!(open_p1["modules"].as_array().unwrap().len(), 1);
    assert_eq!(open_p1["truncated"], true);
    assert_eq!(open_p1["next_module_offset"], 1);
    assert_eq!(open_p1["modules"][0]["format"], "abc");

    let open_p2 = client.call_tool_ok(
        "erek_session",
        json!({
            "action": "snapshot_summary",
            "snapshot": base_snap,
            "offset": 1,
            "limit": 1
        }),
    );
    assert_eq!(open_p2["modules"].as_array().unwrap().len(), 1);
    assert_eq!(open_p2["modules"][0]["format"], "hbc");
    assert_eq!(open_p2["truncated"], false);
    assert!(open_p2["next_module_offset"].is_null());

    // 3. `erek_tree`: exercise `split_files`, `classes` (including `class_fn_offset`
    //    continuation), `functions`, and multi-page deduplicated `all` crossing
    //    `split_files -> classes -> functions`!
    let tree_sf = client.call_tool_ok(
        "erek_tree",
        json!({
            "snapshot": base_snap,
            "module": 0,
            "section": "split_files",
            "limit": 1
        }),
    );
    assert_eq!(tree_sf["total_split_files"], 1);
    assert_eq!(tree_sf["split_files"].as_array().unwrap().len(), 1);
    assert_eq!(tree_sf["truncated"], false);
    let single_doc = tree_sf["modules"][0]["single_document"].clone();
    let hbc_single_doc = json!({
        "snapshot": base_snap,
        "module": 1,
        "kind": { "kind": "single_module" }
    });
    let split_doc = tree_sf["split_files"][0]["document"].clone();
    assert!(
        tree_sf["split_files"][0]["rel_path"]
            .as_str()
            .unwrap()
            .ends_with("a/b.js")
    );

    // `section: "classes"` with `limit: 1` splits a multi-method class via
    // `next_class_fn_offset` and resumes cleanly on the next call!
    let mut cls_fn_collected = Vec::new();
    let mut cls_off = 0usize;
    let mut cls_fn_off = 0usize;
    let mut saw_mid_class_split = false;
    loop {
        let cls_page = client.call_tool_ok(
            "erek_tree",
            json!({
                "snapshot": base_snap,
                "module": 0,
                "section": "classes",
                "offset": cls_off,
                "class_fn_offset": cls_fn_off,
                "limit": 1
            }),
        );
        for c in cls_page["classes"].as_array().unwrap() {
            for f in c["functions"].as_array().unwrap() {
                cls_fn_collected.push(f.clone());
            }
        }
        match cls_page["next_offset"].as_u64() {
            Some(next_c) => {
                assert_eq!(cls_page["truncated"], true);
                if let Some(next_fn) = cls_page["next_class_fn_offset"].as_u64() {
                    saw_mid_class_split = true;
                    assert_eq!(next_c as usize, cls_off);
                    assert!(next_fn > 0);
                    cls_fn_off = next_fn as usize;
                } else {
                    cls_off = next_c as usize;
                    cls_fn_off = 0;
                }
            }
            None => {
                assert_eq!(cls_page["truncated"], false);
                break;
            }
        }
    }
    assert!(
        saw_mid_class_split,
        "expected mid-class `next_class_fn_offset` continuation on 3-method class"
    );

    // Multi-page `section: "all"` (`limit: 1`) crosses `split_files -> classes -> functions`
    // with compact deduplicated class headers (`functions: []` on class items).
    let mut all_sf_count = 0usize;
    let mut all_cls_count = 0usize;
    let mut fn_summaries = Vec::new();
    let mut all_off = 0usize;
    let expected_totals: (usize, usize, usize);
    loop {
        let page = client.call_tool_ok(
            "erek_tree",
            json!({
                "snapshot": base_snap,
                "module": 0,
                "section": "all",
                "offset": all_off,
                "limit": 1
            }),
        );
        let cur_totals = (
            page["total_split_files"].as_u64().unwrap() as usize,
            page["total_classes"].as_u64().unwrap() as usize,
            page["total_functions"].as_u64().unwrap() as usize,
        );
        all_sf_count += page["split_files"].as_array().unwrap().len();
        for c in page["classes"].as_array().unwrap() {
            assert!(
                c["functions"].as_array().unwrap().is_empty(),
                "section=all must emit compact class headers without duplicating functions"
            );
            all_cls_count += 1;
        }
        for f in page["functions"].as_array().unwrap() {
            fn_summaries.push(f.clone());
        }
        match page["next_offset"].as_u64() {
            Some(next) => {
                assert_eq!(page["truncated"], true);
                assert!(next as usize > all_off);
                all_off = next as usize;
            }
            None => {
                assert_eq!(page["truncated"], false);
                expected_totals = cur_totals;
                break;
            }
        }
    }
    assert_eq!(
        (all_sf_count, all_cls_count, fn_summaries.len()),
        expected_totals
    );
    assert_eq!(cls_fn_collected.len(), fn_summaries.len());

    let g1_func = fn_summaries
        .iter()
        .find(|f| f["raw_name"] == "g1")
        .expect("locate g1 FuncRef")["func"]
        .clone();
    let main_func = fn_summaries
        .iter()
        .find(|f| f["raw_name"] == "func_main_0")
        .expect("locate func_main_0 FuncRef")["func"]
        .clone();
    let mega_func = fn_summaries
        .iter()
        .find(|f| f["raw_name"] == "mega_fn")
        .expect("locate mega_fn FuncRef")["func"]
        .clone();
    let ext_func = fn_summaries
        .iter()
        .find(|f| f["raw_name"] == "ext_decl")
        .expect("locate ext_decl FuncRef")["func"]
        .clone();

    // 4. `erek_search`: verify 1 MiB UTF-8/emoji `StringConst` preview is char-bounded,
    //    retains `"DEEP_SECRET_NEEDLE_🚀"`, preserves `"preview truncated"` marker,
    //    reports `scan_capped: false`, and stays `<= 1024` bytes.
    let search_giant = client.call_tool_ok(
        "erek_search",
        json!({
            "snapshot": base_snap,
            "pattern": "DEEP_SECRET_NEEDLE_🚀",
            "domains": ["strings"],
            "max_bytes": 1024
        }),
    );
    assert_eq!(search_giant["total_hits"], 1);
    assert_eq!(search_giant["scan_capped"], false);
    assert_eq!(search_giant["truncated"], false);
    let hit0 = &search_giant["hits"][0];
    assert_eq!(hit0["kind"], "string_const");
    let preview_label = hit0["label"].as_str().expect("string_const preview");
    assert!(
        preview_label.len() <= 256,
        "preview len={}",
        preview_label.len()
    );
    assert!(
        preview_label.contains("DEEP_SECRET_NEEDLE_🚀"),
        "preview must center on deep match: {preview_label:?}"
    );
    assert!(
        hit0["detail"]
            .as_str()
            .unwrap()
            .ends_with("bytes, preview truncated)"),
        "expected unclipped truncated detail suffix: {hit0}"
    );
    assert!(serde_json::to_vec(&search_giant).unwrap().len() <= 1024);

    // 5. `erek_decompile`:
    //    (a) Full function render + anchor pagination (`anchor_limit: 2`).
    let dec_full = client.call_tool_ok(
        "erek_decompile",
        json!({
            "func": g1_func,
            "line_anchors": true,
            "anchor_offset": 0,
            "anchor_limit": 2
        }),
    );
    let full_text = dec_full["text_slice"]
        .as_str()
        .expect("full g1 text")
        .to_owned();
    assert!(
        full_text.len() > 2_500,
        "expected >2.5 KiB unicode text, got {}",
        full_text.len()
    );
    assert!(full_text.contains("你好🚀🎉"));
    assert!(full_text.contains("鸿蒙🔥✨世界"));
    assert_eq!(dec_full["text_truncated"], false);
    assert!(dec_full["total_anchors"].as_u64().unwrap() > 2);
    assert_eq!(dec_full["anchors"].as_array().unwrap().len(), 2);
    assert_eq!(dec_full["anchors_truncated"], true);
    assert_eq!(dec_full["next_anchor_offset"], 2);

    //    (b) Unified `max_bytes: 1024` multi-page UTF-8 / 4-byte emoji windowing
    //        (hitting `Session::decompile_function_arc` LRU cache) keeps EVERY
    //        serialized `structuredContent` response `<= 1024` bytes while
    //        reconstructing `full_text` byte-for-byte!
    let mut reassembled = String::new();
    let mut cur_byte_off = 0usize;
    let mut page_count = 0usize;
    loop {
        let page = client.call_tool_ok(
            "erek_decompile",
            json!({
                "func": g1_func,
                "line_anchors": true,
                "capture_anchors": false,
                "byte_offset": cur_byte_off,
                "max_bytes": 1024
            }),
        );
        let serialized_len = serde_json::to_vec(&page).unwrap().len();
        assert!(
            serialized_len <= 1024,
            "decompile page exceeded unified max_bytes=1024: {serialized_len} bytes"
        );
        let chunk = page["text_slice"].as_str().expect("valid UTF-8 slice");
        let byte_len = page["text_byte_len"].as_u64().unwrap() as usize;
        assert_eq!(chunk.len(), byte_len);
        assert_eq!(
            page["text_byte_offset"].as_u64().unwrap() as usize,
            cur_byte_off
        );
        assert_eq!(
            page["total_text_bytes"].as_u64().unwrap() as usize,
            full_text.len()
        );
        reassembled.push_str(chunk);
        page_count += 1;
        match page["next_byte_offset"].as_u64() {
            Some(next) => {
                assert_eq!(page["text_truncated"], true);
                assert!(next as usize > cur_byte_off);
                cur_byte_off = next as usize;
            }
            None => {
                assert_eq!(page["text_truncated"], false);
                break;
            }
        }
    }
    assert!(page_count >= 4, "expected >= 4 pages, got {page_count}");
    assert_eq!(reassembled, full_text);

    //    (b2) Interior UTF-8 byte offset (`rocket_off + 2` inside 4-byte `'🚀'`)
    //         snaps safely to `rocket_off` via `floor_char_boundary`.
    let rocket_off = full_text.find('🚀').expect("rocket emoji in g1") as u32;
    let unaligned_page = client.call_tool_ok(
        "erek_decompile",
        json!({
            "func": g1_func,
            "line_anchors": true,
            "capture_anchors": false,
            "byte_offset": rocket_off + 2,
            "max_bytes": 1024
        }),
    );
    assert_eq!(unaligned_page["text_byte_offset"], rocket_off);
    assert!(
        unaligned_page["text_slice"]
            .as_str()
            .unwrap()
            .starts_with('🚀')
    );

    //    (b3) `SelectionQuery::Function` on 200+-instruction `mega_fn` under
    //         `max_bytes: 1024, anchor_limit: 0` keeps `structuredContent <= 1024`
    //         bytes, preserves `primary_anchor`, sets `matching_truncated == true`,
    //         and returns `next_anchor_offset == null`!
    let mega_sel = client.call_tool_ok(
        "erek_decompile",
        json!({
            "document": single_doc,
            "max_bytes": 1024,
            "anchor_limit": 0,
            "selection": {
                "kind": "function",
                "func": mega_func
            }
        }),
    );
    let mega_sel_bytes = serde_json::to_vec(&mega_sel).unwrap().len();
    assert!(
        mega_sel_bytes <= 1024,
        "200+-inst selection response exceeded 1024 bytes: {mega_sel_bytes}"
    );
    assert!(mega_sel["selection"]["primary_anchor"].is_object());
    assert!(mega_sel["selection"]["matching_total"].as_u64().unwrap() >= 100);
    assert_eq!(mega_sel["selection"]["matching_truncated"], true);
    assert!(mega_sel["next_anchor_offset"].is_null());

    //    (b4) With `anchor_limit: 500, max_bytes: 2048` on the same 200+-instruction
    //         `mega_fn`, `matching_anchors` packs a non-empty bounded prefix while
    //         setting `matching_truncated == true` and staying `<= 2048` bytes!
    let mega_sel_2k = client.call_tool_ok(
        "erek_decompile",
        json!({
            "document": single_doc,
            "max_bytes": 2048,
            "anchor_limit": 500,
            "selection": {
                "kind": "function",
                "func": mega_func
            }
        }),
    );
    let mega_sel_2k_bytes = serde_json::to_vec(&mega_sel_2k).unwrap().len();
    assert!(
        mega_sel_2k_bytes <= 2048,
        "200+-inst selection response exceeded 2048 bytes: {mega_sel_2k_bytes}"
    );
    assert!(
        !mega_sel_2k["selection"]["matching_anchors"]
            .as_array()
            .unwrap()
            .is_empty(),
        "expected non-empty matching_anchors under max_bytes=2048: {mega_sel_2k}"
    );
    assert_eq!(mega_sel_2k["selection"]["matching_truncated"], true);

    //    (c) All 5 `SelectionQuery` variants resolved against full document BEFORE slicing!
    // Variant 1: `utf8_offset`
    let sel_utf8 = client.call_tool_ok(
        "erek_decompile",
        json!({
            "document": single_doc,
            "max_bytes": 16384,
            "anchor_limit": 500,
            "selection": {
                "kind": "utf8_offset",
                "byte_offset": rocket_off + 2
            }
        }),
    );
    let line_for_utf16 = sel_utf8["selection"]["line"]
        .as_u64()
        .expect("selection line");
    let col_for_utf16 = sel_utf8["selection"]["utf16_col"]
        .as_u64()
        .expect("selection utf16_col");

    // Variant 2: `utf16_line_col`
    let sel_utf16 = client.call_tool_ok(
        "erek_decompile",
        json!({
            "document": single_doc,
            "max_bytes": 1024,
            "anchor_limit": 0,
            "selection": {
                "kind": "utf16_line_col",
                "line": line_for_utf16,
                "utf16_col": col_for_utf16
            }
        }),
    );
    assert_eq!(
        sel_utf16["selection"]["utf8_offset"],
        sel_utf8["selection"]["utf8_offset"]
    );

    // Variant 3: `function`
    let sel_fn = client.call_tool_ok(
        "erek_decompile",
        json!({
            "document": single_doc,
            "max_bytes": 1024,
            "anchor_limit": 0,
            "selection": {
                "kind": "function",
                "func": g1_func
            }
        }),
    );
    assert!(sel_fn["selection"]["primary_anchor"].is_object());

    let inst_anchor = sel_utf8["anchors"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["target"]["kind"] == "instruction" && a["bytecode_span"].is_object())
        .expect("instruction anchor with bytecode_span")
        .clone();
    let target_inst = inst_anchor["target"]["inst"].clone();
    let target_pc = inst_anchor["bytecode_span"]["start_pc"].as_u64().unwrap();
    let target_pc_func = inst_anchor["bytecode_span"]["func"].clone();

    // Variant 4: `instruction`
    let sel_inst = client.call_tool_ok(
        "erek_decompile",
        json!({
            "document": single_doc,
            "max_bytes": 1024,
            "anchor_limit": 0,
            "selection": {
                "kind": "instruction",
                "inst": target_inst
            }
        }),
    );
    assert!(sel_inst["selection"]["primary_anchor"].is_object());

    // Variant 5: `bytecode_pc`
    let sel_pc = client.call_tool_ok(
        "erek_decompile",
        json!({
            "document": single_doc,
            "max_bytes": 1024,
            "anchor_limit": 0,
            "selection": {
                "kind": "bytecode_pc",
                "func": target_pc_func,
                "pc": target_pc
            }
        }),
    );
    assert!(sel_pc["selection"]["primary_anchor"].is_object());

    // 6. `erek_inspect_ir`:
    //    (a) External bodiless function (`0` blocks) returns empty `blocks` cleanly.
    let ir_ext = client.call_tool_ok("erek_inspect_ir", json!({ "func": ext_func }));
    assert_eq!(ir_ext["is_external"], true);
    assert_eq!(ir_ext["total_blocks"], 0);
    assert_eq!(ir_ext["truncated"], false);
    assert!(ir_ext["next_block_offset"].is_null());

    //    (b) `inst_offset` normalization past block 0's end advances `block_offset` to `1`
    //        and resets `inst_offset` to `0`!
    let ir_main_full = client.call_tool_ok("erek_inspect_ir", json!({ "func": main_func }));
    let bb0_len = ir_main_full["blocks"][0]["total_block_instructions"]
        .as_u64()
        .unwrap() as usize;
    let ir_norm = client.call_tool_ok(
        "erek_inspect_ir",
        json!({
            "func": main_func,
            "block_offset": 0,
            "inst_offset": bb0_len
        }),
    );
    assert_eq!(ir_norm["block_offset"], 1);
    assert_eq!(ir_norm["inst_offset"], 0);

    //    (c) Tight byte-budget (`max_bytes: 1024`, default `inst_limit`) splits
    //        single-block 200+-instruction `mega_fn` mid-block and reconstructs 100%!
    let ir_mega_full = client.call_tool_ok("erek_inspect_ir", json!({ "func": mega_func }));
    let total_mega_insts = ir_mega_full["total_instructions"].as_u64().unwrap() as usize;
    assert!(total_mega_insts >= 200);

    let mut collected_mega_insts = 0usize;
    let mut mb_off = 0usize;
    let mut mi_off = 0usize;
    let mut ir_pages = 0usize;
    loop {
        let ir_page = client.call_tool_ok(
            "erek_inspect_ir",
            json!({
                "func": mega_func,
                "block_offset": mb_off,
                "inst_offset": mi_off,
                "max_bytes": 1024
            }),
        );
        assert!(serde_json::to_vec(&ir_page).unwrap().len() <= 1024);
        for bb in ir_page["blocks"].as_array().unwrap() {
            collected_mega_insts += bb["instructions"].as_array().unwrap().len();
        }
        ir_pages += 1;
        match ir_page["next_block_offset"].as_u64() {
            Some(nb) => {
                assert_eq!(ir_page["truncated"], true);
                mb_off = nb as usize;
                mi_off = ir_page["next_inst_offset"].as_u64().unwrap_or(0) as usize;
            }
            None => {
                assert_eq!(ir_page["truncated"], false);
                break;
            }
        }
    }
    assert!(
        ir_pages >= 4,
        "expected byte-budget intra-block split across >= 4 pages"
    );
    assert_eq!(collected_mega_insts, total_mega_insts);

    // 7. `erek_xrefs`: exercise `callers`, `method_refs`, `callees`, AND multi-page `all`.
    let xrefs_callers = client.call_tool_ok(
        "erek_xrefs",
        json!({
            "func": g1_func,
            "direction": "callers",
            "limit": 1
        }),
    );
    assert!(xrefs_callers["total_callers"].as_u64().unwrap() >= 1);
    assert_eq!(xrefs_callers["callers"].as_array().unwrap().len(), 1);

    let xrefs_mrefs = client.call_tool_ok(
        "erek_xrefs",
        json!({
            "func": g1_func,
            "direction": "method_refs",
            "limit": 1
        }),
    );
    assert!(xrefs_mrefs["total_method_refs"].as_u64().unwrap() >= 1);
    assert_eq!(xrefs_mrefs["method_refs"].as_array().unwrap().len(), 1);

    let mut xrefs_all_seen = 0usize;
    let mut x_off = 0usize;
    loop {
        let xp = client.call_tool_ok(
            "erek_xrefs",
            json!({
                "func": g1_func,
                "direction": "all",
                "offset": x_off,
                "limit": 1
            }),
        );
        let c = xp["callers"].as_array().unwrap().len()
            + xp["method_refs"].as_array().unwrap().len()
            + xp["callees"].as_array().unwrap().len();
        assert_eq!(c, 1);
        xrefs_all_seen += c;
        match xp["next_offset"].as_u64() {
            Some(next) => {
                assert_eq!(xp["truncated"], true);
                x_off = next as usize;
            }
            None => {
                assert_eq!(xp["truncated"], false);
                assert_eq!(xrefs_all_seen, xp["total_items"].as_u64().unwrap() as usize);
                break;
            }
        }
    }
    assert!(xrefs_all_seen >= 2);

    // 8. `erek_session`: `set_display_name_cache` (attach & clear) + `derive_restored_snapshot` + `status`.
    let ov_attached = client.call_tool_ok(
        "erek_session",
        json!({
            "action": "set_display_name_cache",
            "snapshot": base_snap,
            "name_cache_path": name_cache_path.to_str().unwrap()
        }),
    );
    assert_eq!(ov_attached["has_display_overlay"], true);
    assert_eq!(ov_attached["display_overlay_epoch"], 1);

    let dec_split_restored = client.call_tool_ok(
        "erek_decompile",
        json!({
            "document": split_doc,
            "capture_anchors": false
        }),
    );
    assert!(
        dec_split_restored["rel_path"]
            .as_str()
            .unwrap()
            .ends_with("pages/LoginPage.js")
    );
    let restored_split_text = dec_split_restored["text_slice"].as_str().unwrap();
    assert!(restored_split_text.contains("sendCredentials"));
    assert!(restored_split_text.contains("secretToken"));

    let derived = client.call_tool_ok(
        "erek_session",
        json!({
            "action": "derive_restored_snapshot",
            "snapshot": base_snap,
            "name_cache_path": name_cache_path.to_str().unwrap()
        }),
    );
    let derived_snap = derived["snapshot"].as_u64().expect("derived snapshot id");
    assert_eq!(derived["semantic_restored"], true);
    assert_eq!(derived["parent_snapshot"], base_snap);

    let status_p1 = client.call_tool_ok(
        "erek_session",
        json!({
            "action": "status",
            "offset": 0,
            "limit": 2
        }),
    );
    assert_eq!(status_p1["live_snapshots"], 3); // forensic_snap + base_snap + derived_snap
    assert_eq!(status_p1["snapshots"].as_array().unwrap().len(), 2);
    assert_eq!(status_p1["next_offset"], 2);
    assert_eq!(status_p1["truncated"], true);
    assert!(status_p1["snapshots"][1]["module_count"].as_u64().is_some());
    assert!(status_p1["memory"]["reserved_bytes"].as_u64().unwrap() > 0);

    let ov_cleared = client.call_tool_ok(
        "erek_session",
        json!({
            "action": "set_display_name_cache",
            "snapshot": base_snap
        }),
    );
    assert_eq!(ov_cleared["has_display_overlay"], false);
    assert_eq!(ov_cleared["display_overlay_epoch"], 2);

    // 9. `erek_taint_scan` (sync & async) + `erek_job` (`status`, `wait` with `timeout_ms`,
    //    `findings`, `cancel`, `evict`) + `erek_taint_trace` -> `erek_decompile` `InstRef` round-trip!
    let taint_toml = r#"
        [[sources]]
        kind = "global_load"
        name = "SRC"

        [[sinks]]
        kind = "call"
        name = "SINK_HBC"
    "#;

    let sync_scan = client.call_tool_ok(
        "erek_taint_scan",
        json!({
            "snapshot": derived_snap,
            "preset": "rnoh",
            "config_toml": taint_toml,
            "finding_limit": 1
        }),
    );
    let sync_scan_id = sync_scan["summary"]["scan"].as_u64().expect("sync scan id");
    assert_eq!(sync_scan["total_findings"], 1);
    assert_eq!(sync_scan["findings"][0]["sink"], "SINK_HBC");
    assert!(
        sync_scan["findings"][0]["seed"]["function_name"]
            .as_str()
            .unwrap()
            .contains("sendCredentials")
    );
    let finding_ref = sync_scan["findings"][0]["finding"].clone();

    let mut trace_steps = Vec::new();
    let mut step_off = 0usize;
    let expected_total_steps: usize;
    let sink_site_val: Value;
    loop {
        let trace_page = client.call_tool_ok(
            "erek_taint_trace",
            json!({
                "finding": finding_ref,
                "step_offset": step_off,
                "step_limit": 1
            }),
        );
        let tot = trace_page["total_steps"].as_u64().unwrap() as usize;
        let chunk = trace_page["path"].as_array().unwrap();
        assert_eq!(chunk.len(), 1);
        trace_steps.push(chunk[0].clone());
        match trace_page["next_step_offset"].as_u64() {
            Some(next) => {
                assert_eq!(trace_page["truncated"], true);
                step_off = next as usize;
            }
            None => {
                assert_eq!(trace_page["truncated"], false);
                expected_total_steps = tot;
                sink_site_val = trace_page["sink_site"].clone();
                break;
            }
        }
    }
    assert_eq!(trace_steps.len(), expected_total_steps);
    assert!(
        trace_steps
            .iter()
            .any(|s| s["origin"]["kind"] == "synthetic"
                && s["origin"]["synthetic_kind"] == "cross_vm_bridge"),
        "expected cross_vm_bridge synthetic step in trace: {trace_steps:?}"
    );

    // Feed `sink_site`'s `InstRef` (on `derived_snap` guest `.hbc` module 1) directly back
    // over JSON-RPC into `erek_decompile` with `SelectionQuery::Instruction`!
    assert_eq!(sink_site_val["origin"]["kind"], "module_inst");
    let sink_inst_ref = sink_site_val["origin"]["inst"].clone();
    let derived_hbc_doc = json!({
        "snapshot": derived_snap,
        "module": sink_inst_ref["func"]["module"],
        "kind": { "kind": "single_module" }
    });
    let trace_to_dec = client.call_tool_ok(
        "erek_decompile",
        json!({
            "document": derived_hbc_doc,
            "anchor_limit": 0,
            "selection": {
                "kind": "instruction",
                "inst": sink_inst_ref
            }
        }),
    );
    assert!(
        trace_to_dec["selection"]["primary_anchor"].is_object(),
        "taint trace sink_site InstRef must resolve to a primary_anchor in erek_decompile: {trace_to_dec}"
    );
    assert!(
        trace_to_dec["text_slice"]
            .as_str()
            .unwrap()
            .contains("SINK_HBC")
    );
    let _ = hbc_single_doc;

    // Async taint job -> `status` -> `wait` (`timeout_ms: 0`) -> untimed `wait` ->
    // `findings` -> `cancel` -> `evict`.
    let async_launch = client.call_tool_ok(
        "erek_taint_scan",
        json!({
            "snapshot": derived_snap,
            "preset": "rnoh",
            "config_toml": taint_toml,
            "async_job": true
        }),
    );
    let async_job_id = async_launch["job"].as_u64().expect("async job id");

    let polled = client.call_tool_ok(
        "erek_job",
        json!({
            "action": "status",
            "job": async_job_id
        }),
    );
    assert_eq!(polled["job"], async_job_id);

    // Exercise `timeout_ms: 0` non-blocking wait probe (validating schema in both
    // `timed_out: true` running and `timed_out: false` fast-completion outcomes).
    let zero_wait = client.call_tool_ok(
        "erek_job",
        json!({
            "action": "wait",
            "job": async_job_id,
            "timeout_ms": 0
        }),
    );
    assert_eq!(zero_wait["action"], "wait");
    assert_eq!(zero_wait["job"], async_job_id);
    if zero_wait["timed_out"] == true {
        assert_eq!(zero_wait["status"], "running");
        assert_eq!(zero_wait["snapshot"], derived_snap);
        assert!(zero_wait["cancel_requested"].is_boolean());
    } else {
        assert_eq!(zero_wait["timed_out"], false);
        assert_eq!(zero_wait["status"], "completed");
        assert!(zero_wait["summary"]["scan"].is_u64());
    }

    // Exercise untimed `wait` (omitting `timeout_ms`) until completion.
    let waited = client.call_tool_ok(
        "erek_job",
        json!({
            "action": "wait",
            "job": async_job_id
        }),
    );
    assert_eq!(waited["timed_out"], false);
    assert_eq!(waited["status"], "completed");
    let async_scan_id = waited["summary"]["scan"].as_u64().expect("async scan id");

    let job_findings = client.call_tool_ok(
        "erek_job",
        json!({
            "action": "findings",
            "job": async_job_id,
            "offset": 0,
            "limit": 10
        }),
    );
    assert_eq!(job_findings["scan"], async_scan_id);
    assert_eq!(job_findings["total_findings"], 1);

    let cancel_done = client.call_tool_ok(
        "erek_job",
        json!({
            "action": "cancel",
            "job": async_job_id
        }),
    );
    assert_eq!(cancel_done["was_running"], false);

    let evicted_job = client.call_tool_ok(
        "erek_job",
        json!({
            "action": "evict",
            "job": async_job_id
        }),
    );
    assert_eq!(evicted_job["evicted"], true);

    let stale_job_diag = client.call_tool_domain_err(
        "erek_job",
        json!({
            "action": "status",
            "job": async_job_id
        }),
    );
    assert_eq!(stale_job_diag.code, ErrorCode::StaleHandle);

    // 10. Evict all scans, close all snapshots, and verify `reserved_bytes == 0`.
    for sid in [sync_scan_id, async_scan_id] {
        let ev = client.call_tool_ok(
            "erek_session",
            json!({
                "action": "evict_scan",
                "scan": sid
            }),
        );
        assert_eq!(ev["evicted"], true);
    }

    let stale_scan_diag = client.call_tool_domain_err(
        "erek_job",
        json!({
            "action": "findings",
            "scan": sync_scan_id
        }),
    );
    assert_eq!(stale_scan_diag.code, ErrorCode::StaleHandle);

    for snap in [forensic_snap, base_snap, derived_snap] {
        let cl = client.call_tool_ok(
            "erek_session",
            json!({
                "action": "close_snapshot",
                "snapshot": snap
            }),
        );
        assert_eq!(cl["closed"], true);
    }

    let final_status = client.call_tool_ok("erek_session", json!({ "action": "status" }));
    assert_eq!(final_status["live_snapshots"], 0);
    assert_eq!(final_status["live_scans"], 0);
    assert_eq!(final_status["total_jobs"], 0);
    assert_eq!(final_status["memory"]["reserved_bytes"], 0);

    let stale_diag = client.call_tool_domain_err(
        "erek_session",
        json!({
            "action": "snapshot_summary",
            "snapshot": base_snap
        }),
    );
    assert_eq!(stale_diag.code, ErrorCode::StaleHandle);

    let out = client.close_and_wait();
    assert!(
        out.status.success(),
        "`erek mcp` exited {:?}, stderr={}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
}

// ── 2. Dual Framing, Version Negotiation, Batch Caps, Error Codes & Diagnostics ──

fn encode_content_length_frame(msg: &Value) -> Vec<u8> {
    let body = serde_json::to_vec(msg).expect("serialize JSON");
    let mut out = format!("Content-Length: {}\r\n\r\n", body.len()).into_bytes();
    out.extend_from_slice(&body);
    out
}

fn decode_content_length_frames(mut raw: &[u8]) -> Vec<Value> {
    let mut frames = Vec::new();
    while !raw.is_empty() {
        let sep = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("expected \\r\\n\\r\\n in Content-Length reply");
        let hdr = std::str::from_utf8(&raw[..sep]).expect("ASCII header");
        let len_str = hdr
            .strip_prefix("Content-Length: ")
            .expect("Content-Length prefix");
        let len: usize = len_str.parse().expect("Content-Length usize");
        let body_start = sep + 4;
        let body_end = body_start + len;
        let val: Value =
            serde_json::from_slice(&raw[body_start..body_end]).expect("valid JSON frame body");
        frames.push(val);
        raw = &raw[body_end..];
    }
    frames
}

#[test]
fn dual_framing_batches_jsonrpc_errors_and_structured_diagnostic_codes() {
    let dir = mcp_tempdir("protocol-and-errors");
    let abc_path = dir.join("tiny.abc");
    let hbc_path = dir.join("tiny.hbc");
    std::fs::write(&abc_path, common::tiny_abc()).unwrap();
    std::fs::write(&hbc_path, common::tiny_hbc()).unwrap();

    // 1. LSP `Content-Length` framing:
    //    - version negotiation (`2024-11-05`, `2025-06-18`, and unknown -> `2025-06-18`)
    //    - notifications emit 0 frames
    //    - explicit `"id": null` is REJECTED with `-32600`!
    //    - batch > `MAX_BATCH_ITEMS` (`65`) is REJECTED with `-32600`!
    let session = Session::new();
    let mut cl_input = Vec::new();
    let init_body = serde_json::to_vec(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": { "protocolVersion": "2024-11-05" }
    }))
    .unwrap();
    write!(
        cl_input,
        "Content-Type: application/vscode-jsonrpc; charset=utf-8\r\ncontent-length: {}\r\n\r\n",
        init_body.len()
    )
    .unwrap();
    cl_input.extend_from_slice(&init_body);

    // Unknown protocolVersion falls back to latest `"2025-06-18"`.
    cl_input.extend_from_slice(&encode_content_length_frame(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "initialize",
        "params": { "protocolVersion": "1999-01-01" }
    })));

    // Notification in Content-Length mode -> ZERO response frame!
    cl_input.extend_from_slice(&encode_content_length_frame(&json!({
        "jsonrpc": "2.0",
        "method": "notifications/initialized"
    })));

    // Explicit `"id": null` MUST be rejected with `-32600` (response `"id": null`)!
    cl_input.extend_from_slice(&encode_content_length_frame(&json!({
        "jsonrpc": "2.0",
        "id": null,
        "method": "ping"
    })));

    // Oversized batch (`65 > MAX_BATCH_ITEMS`) MUST be rejected with `-32600`!
    let oversized_batch: Vec<Value> = (0..(MAX_BATCH_ITEMS + 1))
        .map(|i| json!({ "jsonrpc": "2.0", "id": i + 1, "method": "ping" }))
        .collect();
    cl_input.extend_from_slice(&encode_content_length_frame(&Value::Array(oversized_batch)));

    // All-notification batch -> ZERO response frame!
    cl_input.extend_from_slice(&encode_content_length_frame(&json!([
        { "jsonrpc": "2.0", "method": "notifications/initialized" },
        { "jsonrpc": "2.0", "method": "notifications/cancelled" }
    ])));

    // Mixed batch: valid request + notification + invalid primitive + unknown method (-32601)
    cl_input.extend_from_slice(&encode_content_length_frame(&json!([
        { "jsonrpc": "2.0", "id": "b1", "method": "ping" },
        { "jsonrpc": "2.0", "method": "notifications/initialized" },
        42,
        { "jsonrpc": "2.0", "id": "b2", "method": "unknown/method" }
    ])));

    let mut cl_output = Vec::new();
    serve_io(&session, Cursor::new(cl_input), &mut cl_output).expect("serve_io Content-Length");
    let cl_frames = decode_content_length_frames(&cl_output);
    assert_eq!(
        cl_frames.len(),
        5,
        "notifications and all-notif batch must emit 0 frames"
    );
    assert_eq!(cl_frames[0]["id"], 1);
    assert_eq!(cl_frames[0]["result"]["protocolVersion"], "2024-11-05");
    assert_eq!(cl_frames[1]["id"], 2);
    assert_eq!(cl_frames[1]["result"]["protocolVersion"], "2025-06-18");
    assert_eq!(cl_frames[2]["id"], Value::Null);
    assert_eq!(cl_frames[2]["error"]["code"], -32600);
    assert_eq!(cl_frames[3]["id"], Value::Null);
    assert_eq!(cl_frames[3]["error"]["code"], -32600);

    let batch_arr = cl_frames[4].as_array().expect("batch response array");
    assert_eq!(batch_arr.len(), 3);
    assert_eq!(batch_arr[0]["id"], "b1");
    assert_eq!(batch_arr[0]["result"], json!({}));
    assert_eq!(batch_arr[1]["error"]["code"], -32600);
    assert_eq!(batch_arr[2]["id"], "b2");
    assert_eq!(batch_arr[2]["error"]["code"], -32601);

    // 2. JSON-RPC error codes (`-32700`, `-32600`, `-32601`, `-32602`, including `limit: 0`,
    //    `pta_budget: 0`, `ifds_budget: 0`, and forward-compatible unknown top-level key in
    //    `tools/call` `params`) in newline-delimited mode.
    let mut nd_in = Vec::new();
    nd_in.extend_from_slice(b"\n   \r\n{malformed json\n[]\n");
    for req in [
        json!({"jsonrpc":"1.0","id":1,"method":"ping"}),
        json!({"jsonrpc":"2.0","id":true,"method":"ping"}),
        json!({"jsonrpc":"2.0","id":2,"method":123}),
        json!({"jsonrpc":"2.0","id":3,"method":"no_such_method"}),
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"erek_unknown","arguments":{}}}),
        json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"erek_open","arguments":{"unknown_field":1}}}),
        json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"erek_session","arguments":{"action":"status","limit":0}}}),
        json!({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"erek_taint_scan","arguments":{"snapshot":1,"preset":"ohos","pta_budget":0}}}),
        json!({"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"erek_taint_scan","arguments":{"snapshot":1,"preset":"ohos","ifds_budget":0}}}),
        json!({"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"erek_session","arguments":{"action":"status"},"_meta":{"progressToken":1},"futureMcpField":true}}),
    ] {
        writeln!(nd_in, "{req}").unwrap();
    }
    let mut nd_output = Vec::new();
    serve_io(&session, Cursor::new(nd_in), &mut nd_output).expect("serve_io newline errors");
    let nd_lines: Vec<Value> = String::from_utf8(nd_output)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).expect("valid JSON line"))
        .collect();
    assert_eq!(nd_lines.len(), 12);
    assert_eq!(nd_lines[0]["error"]["code"], -32700); // Parse error
    assert_eq!(nd_lines[0]["id"], Value::Null);
    assert_eq!(nd_lines[1]["error"]["code"], -32600); // Empty batch
    assert_eq!(nd_lines[2]["error"]["code"], -32600); // jsonrpc != "2.0"
    assert_eq!(nd_lines[3]["error"]["code"], -32600); // boolean id
    assert_eq!(nd_lines[4]["error"]["code"], -32600); // non-string method
    assert_eq!(nd_lines[5]["error"]["code"], -32601); // Method not found
    assert_eq!(nd_lines[6]["error"]["code"], -32602); // Unknown tool name
    assert_eq!(nd_lines[7]["error"]["code"], -32602); // deny_unknown_fields schema mismatch
    assert_eq!(nd_lines[8]["error"]["code"], -32602); // limit == 0 rejected
    assert_eq!(nd_lines[9]["error"]["code"], -32602); // pta_budget == 0 rejected
    assert_eq!(nd_lines[10]["error"]["code"], -32602); // ifds_budget == 0 rejected
    assert_eq!(nd_lines[11]["result"]["isError"], false); // forward-compatible tools/call params accepted!

    // 3. Structured `isError: true` `Diagnostic` codes:
    //    `UnknownHandle`, `StaleHandle`, `InvalidArgument`, and `AdmissionRejected`!
    let tight_session =
        Session::with_config(SessionConfig::new().with_soft_memory_budget_bytes(64));
    let mut adm_out = Vec::new();
    let adm_req = format!(
        "{}\n",
        json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "erek_open",
                "arguments": { "path": abc_path.to_str().unwrap() }
            }
        })
    );
    serve_io(
        &tight_session,
        Cursor::new(adm_req.into_bytes()),
        &mut adm_out,
    )
    .unwrap();
    let adm_resp: Value = serde_json::from_slice(&adm_out).unwrap();
    assert_eq!(adm_resp["result"]["isError"], true);
    let adm_diag: Diagnostic =
        serde_json::from_value(adm_resp["result"]["structuredContent"].clone()).unwrap();
    assert_eq!(adm_diag.code, ErrorCode::AdmissionRejected);
    assert_eq!(adm_diag.kind, ErrorKind::Processing);
    assert_eq!(adm_diag.stage, ErrorStage::Session);
    assert_eq!(tight_session.status().memory.reserved_bytes, 0);

    let mut diag_in = Vec::new();
    for req in [
        json!({
            "jsonrpc": "2.0",
            "id": 20,
            "method": "tools/call",
            "params": {
                "name": "erek_tree",
                "arguments": { "snapshot": 999_999_999u64 }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 21,
            "method": "tools/call",
            "params": {
                "name": "erek_decompile",
                "arguments": {}
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 22,
            "method": "tools/call",
            "params": {
                "name": "erek_open",
                "arguments": { "path": hbc_path.to_str().unwrap() }
            }
        }),
    ] {
        writeln!(diag_in, "{req}").unwrap();
    }
    let mut diag_out = Vec::new();
    serve_io(&session, Cursor::new(diag_in), &mut diag_out).unwrap();
    let diag_resps: Vec<Value> = String::from_utf8(diag_out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();

    assert_eq!(diag_resps[0]["result"]["isError"], true);
    let unk_diag: Diagnostic =
        serde_json::from_value(diag_resps[0]["result"]["structuredContent"].clone()).unwrap();
    assert_eq!(unk_diag.code, ErrorCode::UnknownHandle);

    assert_eq!(diag_resps[1]["result"]["isError"], true);
    let inv_diag: Diagnostic =
        serde_json::from_value(diag_resps[1]["result"]["structuredContent"].clone()).unwrap();
    assert_eq!(inv_diag.code, ErrorCode::InvalidArgument);

    let hbc_snap = diag_resps[2]["result"]["structuredContent"]["snapshot"]
        .as_u64()
        .unwrap();

    let mut diag_in2 = Vec::new();
    for req in [
        json!({
            "jsonrpc": "2.0",
            "id": 23,
            "method": "tools/call",
            "params": {
                "name": "erek_decompile",
                "arguments": {
                    "document": { "snapshot": hbc_snap, "module": 0, "kind": { "kind": "single_module" } },
                    "func": { "snapshot": hbc_snap, "module": 0, "index": 0 }
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 24,
            "method": "tools/call",
            "params": {
                "name": "erek_session",
                "arguments": {
                    "action": "derive_restored_snapshot",
                    "snapshot": hbc_snap
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 25,
            "method": "tools/call",
            "params": {
                "name": "erek_taint_scan",
                "arguments": {
                    "snapshot": hbc_snap,
                    "preset": "rn",
                    "alias_rung": 1,
                    "pta_budget": 1000
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 26,
            "method": "tools/call",
            "params": {
                "name": "erek_session",
                "arguments": {
                    "action": "close_snapshot",
                    "snapshot": hbc_snap
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 27,
            "method": "tools/call",
            "params": {
                "name": "erek_tree",
                "arguments": { "snapshot": hbc_snap }
            }
        }),
    ] {
        writeln!(diag_in2, "{req}").unwrap();
    }
    let mut diag_out2 = Vec::new();
    serve_io(&session, Cursor::new(diag_in2), &mut diag_out2).unwrap();
    let diag_resps2: Vec<Value> = String::from_utf8(diag_out2)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();

    for idx in [0, 1, 2] {
        assert_eq!(diag_resps2[idx]["result"]["isError"], true);
        let d: Diagnostic =
            serde_json::from_value(diag_resps2[idx]["result"]["structuredContent"].clone())
                .unwrap();
        assert_eq!(d.code, ErrorCode::InvalidArgument, "idx={idx}: {d:?}");
    }
    assert_eq!(diag_resps2[3]["result"]["isError"], false);
    assert_eq!(diag_resps2[4]["result"]["isError"], true);
    let stale: Diagnostic =
        serde_json::from_value(diag_resps2[4]["result"]["structuredContent"].clone()).unwrap();
    assert_eq!(stale.code, ErrorCode::StaleHandle);
}

#[test]
fn oversized_content_length_256kib_stack_nesting_broken_pipe_and_cli_flag_guards() {
    let session = Session::new();

    // 1. Oversized `Content-Length` (`> 16 MiB` and `1 TiB` as `u64`, 32-bit `i686`-safe!)
    //    must fail BEFORE allocating N bytes.
    for huge in [(MAX_INCOMING_FRAME_BYTES as u64) + 1, 1_099_511_627_776u64] {
        let frame = format!("Content-Length: {huge}\r\n\r\n{{}}");
        let mut out = Vec::new();
        let err = serve_io(&session, Cursor::new(frame.into_bytes()), &mut out)
            .expect_err("oversized Content-Length must be rejected");
        assert_eq!(err.exit_code(), 2);
        assert!(
            err.to_string()
                .contains("exceeds maximum incoming frame size"),
            "{err}"
        );
        assert!(out.is_empty());
    }

    // 2. Both an accepted depth-64 JSON request AND a rejected depth-2,000 JSON frame
    //    execute safely on a `256 KiB` worker stack without stack overflow!
    let handle = std::thread::Builder::new()
        .name("mcp-256k-stack".to_owned())
        .stack_size(256 * 1024)
        .spawn(|| {
            let s = Session::new();

            // (a) Depth-64 valid JSON-RPC request (`1` outer `{...}` + `63` nested `{"a": ...}`)
            //     parses and succeeds cleanly on `256 KiB` stack!
            let mut ok_64 =
                String::from("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\",\"params\":");
            for _ in 0..63 {
                ok_64.push_str("{\"a\":");
            }
            ok_64.push('1');
            for _ in 0..63 {
                ok_64.push('}');
            }
            ok_64.push_str("}\n");

            let mut out_ok = Vec::new();
            serve_io(&s, Cursor::new(ok_64.into_bytes()), &mut out_ok)
                .expect("serve_io depth-64 on 256 KiB stack");
            let resp_ok: Value = serde_json::from_slice(&out_ok).expect("parse depth-64 reply");
            assert_eq!(resp_ok["id"], 1);
            assert_eq!(resp_ok["result"], json!({}));

            // (b) Depth-2,000 adversarial `[` frame returns `-32700`.
            let mut deep = Vec::with_capacity(4002);
            deep.extend(std::iter::repeat_n(b'[', 2000));
            deep.extend(std::iter::repeat_n(b']', 2000));
            deep.push(b'\n');
            let mut out_deep = Vec::new();
            serve_io(&s, Cursor::new(deep), &mut out_deep)
                .expect("serve_io depth-2000 on 256 KiB stack");
            let resp_deep: Value = serde_json::from_slice(&out_deep).expect("parse -32700 reply");
            assert_eq!(resp_deep["error"]["code"], -32700);
        })
        .expect("spawn 256 KiB thread");
    handle.join().expect("256 KiB thread must not overflow");

    // 3. `BrokenPipe` on `writer` returns `Ok(())` (and subprocess exits 0).
    struct BrokenPipeWriter;
    impl Write for BrokenPipeWriter {
        fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "closed",
            ))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "closed",
            ))
        }
    }
    serve_io(
        &session,
        Cursor::new(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}\n".as_slice()),
        BrokenPipeWriter,
    )
    .expect("BrokenPipe writer must return Ok(())");

    let mut child = Command::new(env!("CARGO_BIN_EXE_erek"))
        .args(["mcp"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn `erek mcp` for BrokenPipe");
    drop(child.stdout.take());
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}\n");
        let _ = stdin.flush();
    }
    let status = child.wait().expect("wait `erek mcp` BrokenPipe");
    assert!(
        status.success(),
        "expected exit 0 on BrokenPipe, got {status:?}"
    );

    // 4. `--max-concurrent-jobs 0` and `--timings` on `erek mcp` exit with code 1 (`CliError::User`).
    let bad_jobs = Command::new(env!("CARGO_BIN_EXE_erek"))
        .args(["mcp", "--max-concurrent-jobs", "0"])
        .output()
        .expect("spawn `erek mcp --max-concurrent-jobs 0`");
    assert_eq!(bad_jobs.status.code(), Some(1));
    assert!(bad_jobs.stdout.is_empty());
    assert!(
        String::from_utf8_lossy(&bad_jobs.stderr)
            .contains("--max-concurrent-jobs must be at least 1")
    );

    let bad_timings = Command::new(env!("CARGO_BIN_EXE_erek"))
        .args(["--timings", "mcp"])
        .output()
        .expect("spawn `erek --timings mcp`");
    assert_eq!(bad_timings.status.code(), Some(1));
    assert!(bad_timings.stdout.is_empty());
    assert!(
        String::from_utf8_lossy(&bad_timings.stderr)
            .contains("--timings is not supported on `erek mcp`"),
        "stderr={}",
        String::from_utf8_lossy(&bad_timings.stderr)
    );
}

#[test]
fn batch_max_bytes_hard_ceiling_enforced_across_framing_modes_and_subprocess_cli() {
    let session = Session::new();
    let max_batch_bytes = 320usize;

    let partial_prefix_batch = json!([
        { "jsonrpc": "2.0", "id": 1, "method": "ping" },
        { "jsonrpc": "2.0", "id": 2, "method": "tools/list" },
        { "jsonrpc": "2.0", "method": "notifications/initialized" },
        { "jsonrpc": "2.0", "id": "req-3", "method": "ping" }
    ]);
    let zero_prefix_batch = json!([
        { "jsonrpc": "2.0", "id": 1, "method": "tools/list" },
        { "jsonrpc": "2.0", "id": 2, "method": "ping" }
    ]);
    let fifty_pings_batch = Value::Array(
        (1..=50)
            .map(|i| json!({ "jsonrpc": "2.0", "id": i, "method": "ping" }))
            .collect(),
    );

    // 1. Newline-delimited framing under `max_batch_bytes = 320`: every response
    //    frame is strictly `<= 320` bytes.
    let mut nd_in = Vec::new();
    for msg in [
        &partial_prefix_batch,
        &zero_prefix_batch,
        &fifty_pings_batch,
    ] {
        writeln!(nd_in, "{msg}").unwrap();
    }
    let mut nd_out = Vec::new();
    McpServeOptions::new()
        .with_max_batch_bytes(max_batch_bytes)
        .serve_io(&session, Cursor::new(nd_in), &mut nd_out)
        .expect("serve_io with 320-byte batch cap");

    let nd_frames: Vec<Value> = String::from_utf8(nd_out)
        .unwrap()
        .lines()
        .map(|line| {
            assert!(
                line.len() <= max_batch_bytes,
                "wire line len {} > {max_batch_bytes}: {line}",
                line.len()
            );
            let parsed: Value = serde_json::from_str(line).unwrap();
            assert!(serde_json::to_vec(&parsed).unwrap().len() <= max_batch_bytes);
            parsed
        })
        .collect();
    assert_eq!(nd_frames.len(), 3);

    let arr0 = nd_frames[0].as_array().expect("partial-prefix batch array");
    assert_eq!(arr0.len(), 3);
    assert_eq!(arr0[0]["id"], 1);
    assert_eq!(arr0[0]["result"], json!({}));
    assert_eq!(arr0[1]["id"], 2);
    assert_eq!(arr0[1]["error"]["code"], -32603);
    assert_eq!(arr0[2]["id"], "req-3");
    assert_eq!(arr0[2]["error"]["code"], -32603);

    let arr1 = nd_frames[1].as_array().expect("zero-prefix stub array");
    assert_eq!(arr1.len(), 2);
    assert_eq!(arr1[0]["id"], 1);
    assert_eq!(arr1[0]["error"]["code"], -32603);
    assert_eq!(arr1[1]["id"], 2);
    assert_eq!(arr1[1]["error"]["code"], -32603);

    assert!(
        nd_frames[2].is_object(),
        "50-request overflow must collapse"
    );
    assert_eq!(nd_frames[2]["id"], Value::Null);
    assert_eq!(nd_frames[2]["error"]["code"], -32603);

    // 2. LSP `Content-Length` framing at `MIN_BATCH_BYTES = 128` also bounds every
    //    serialized body to `<= 128` bytes.
    let mut cl_in = Vec::new();
    cl_in.extend_from_slice(&encode_content_length_frame(&fifty_pings_batch));
    cl_in.extend_from_slice(&encode_content_length_frame(&json!([])));
    let mut cl_out = Vec::new();
    McpServeOptions::new()
        .with_max_batch_bytes(MIN_BATCH_BYTES)
        .serve_io(&session, Cursor::new(cl_in), &mut cl_out)
        .expect("serve_io Content-Length at MIN_BATCH_BYTES");
    let cl_frames = decode_content_length_frames(&cl_out);
    assert_eq!(cl_frames.len(), 2);
    for frame in &cl_frames {
        assert!(serde_json::to_vec(frame).unwrap().len() <= MIN_BATCH_BYTES);
    }
    assert_eq!(cl_frames[0]["error"]["code"], -32603);
    assert_eq!(cl_frames[1]["error"]["code"], -32600);

    // 3. CLI flag `--max-batch-bytes`: `< MIN_BATCH_BYTES` exits 1; `320` caps real stdio batches.
    let bad_batch_cap = Command::new(env!("CARGO_BIN_EXE_erek"))
        .args(["mcp", "--max-batch-bytes", "127"])
        .output()
        .expect("spawn `erek mcp --max-batch-bytes 127`");
    assert_eq!(bad_batch_cap.status.code(), Some(1));
    assert!(bad_batch_cap.stdout.is_empty());
    assert!(
        String::from_utf8_lossy(&bad_batch_cap.stderr)
            .contains("--max-batch-bytes must be at least 128"),
        "stderr={}",
        String::from_utf8_lossy(&bad_batch_cap.stderr)
    );

    let mut client = McpPipeClient::spawn(&["mcp", "--max-batch-bytes", "320"]);
    client.send_line_raw(&partial_prefix_batch);
    let sub_batch_resp = client.read_line_json();
    assert!(serde_json::to_vec(&sub_batch_resp).unwrap().len() <= 320);
    assert_eq!(sub_batch_resp.as_array().unwrap().len(), 3);
    client.send_line_raw(&fifty_pings_batch);
    let sub_collapsed_resp = client.read_line_json();
    assert!(serde_json::to_vec(&sub_collapsed_resp).unwrap().len() <= 320);
    assert_eq!(sub_collapsed_resp["error"]["code"], -32603);
    let out = client.close_and_wait();
    assert!(out.status.success());
}

#[test]
fn mcp_auxiliary_name_cache_and_taint_toml_loads_enforce_session_admission() {
    let dir = mcp_tempdir("aux-file-admission");
    let abc_path = dir.join("tiny.abc");
    std::fs::write(&abc_path, common::tiny_abc()).unwrap();

    // Synthesize a valid ~45 KiB `nameCache.json` and a valid ~48 KiB `taint.toml`,
    // plus a compact `< 256`-byte `small_taint.toml`.
    let mut big_nc = String::from("{\"entry/src/main/ets/Index.ts\":{\"IdentifierCache\":{");
    for i in 0..1200usize {
        if i > 0 {
            big_nc.push(',');
        }
        big_nc.push_str(&format!("\"obf_{i:04}\":\"restoredSymbolName_{i:04}\""));
    }
    big_nc.push_str("}}}");
    assert!(big_nc.len() > 36 * 1024);
    let big_nc_path = dir.join("big_name_cache.json");
    std::fs::write(&big_nc_path, &big_nc).unwrap();

    let mut big_toml = String::new();
    for i in 0..1000usize {
        big_toml.push_str(&format!(
            "[[sources]]\nkind = \"global_load\"\nname = \"SRC_{i:04}\"\n\n"
        ));
    }
    big_toml.push_str("[[sinks]]\nkind = \"call\"\nname = \"SINK_0\"\n");
    assert!(big_toml.len() > 36 * 1024);
    let big_toml_path = dir.join("big_taint.toml");
    std::fs::write(&big_toml_path, &big_toml).unwrap();

    let small_toml_path = dir.join("small_taint.toml");
    std::fs::write(
        &small_toml_path,
        b"[[sources]]\nkind = \"global_load\"\nname = \"SRC\"\n\n[[sinks]]\nkind = \"call\"\nname = \"SINK\"\n",
    )
    .unwrap();

    // Measure baseline resting footprint of `tiny.abc` so `tight_session` has
    // enough budget to open `tiny.abc` (+ 12 KiB headroom) while rejecting 36+ KiB
    // auxiliary `nameCache.json` and `taint.toml` files before unbounded reads.
    let probe_session = Session::new();
    let _ = probe_session
        .open_path(&abc_path, erek::session::OpenOptions::new())
        .expect("probe open tiny.abc");
    let base_reserved = probe_session.status().memory.reserved_bytes;
    drop(probe_session);

    // 1. `erek_open` with `display_name_cache_path` on a 4 KiB budget rejects the
    //    oversized `nameCache.json` cleanly with `AdmissionRejected` and 0 leaked bytes.
    let ultra_tight =
        Session::with_config(SessionConfig::new().with_soft_memory_budget_bytes(4 * 1024));
    let mut open_nc_out = Vec::new();
    let open_nc_req = format!(
        "{}\n",
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "erek_open",
                "arguments": {
                    "path": abc_path.to_str().unwrap(),
                    "display_name_cache_path": big_nc_path.to_str().unwrap()
                }
            }
        })
    );
    serve_io(
        &ultra_tight,
        Cursor::new(open_nc_req.into_bytes()),
        &mut open_nc_out,
    )
    .unwrap();
    let open_nc_resp: Value = serde_json::from_slice(&open_nc_out).unwrap();
    assert_eq!(open_nc_resp["result"]["isError"], true);
    let open_nc_diag: Diagnostic =
        serde_json::from_value(open_nc_resp["result"]["structuredContent"].clone()).unwrap();
    assert_eq!(open_nc_diag.code, ErrorCode::AdmissionRejected);
    assert_eq!(ultra_tight.status().memory.reserved_bytes, 0);

    // 2. Open `tiny.abc` inside `tight_session`, then verify `set_display_name_cache`,
    //    `derive_restored_snapshot`, and `erek_taint_scan` (`config_path`) all reject
    //    oversized auxiliary files with `AdmissionRejected` and zero reservation leak.
    let tight_budget = base_reserved.saturating_add(12 * 1024);
    let tight_session =
        Session::with_config(SessionConfig::new().with_soft_memory_budget_bytes(tight_budget));

    let call_one = |req: Value| -> Value {
        let mut out = Vec::new();
        let line = format!("{req}\n");
        serve_io(&tight_session, Cursor::new(line.into_bytes()), &mut out).unwrap();
        serde_json::from_slice(&out).unwrap()
    };

    let opened = call_one(json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "erek_open",
            "arguments": { "path": abc_path.to_str().unwrap() }
        }
    }));
    assert_eq!(opened["result"]["isError"], false, "{opened}");
    let snap_id = opened["result"]["structuredContent"]["snapshot"]
        .as_u64()
        .unwrap();
    let snap_reserved = tight_session.status().memory.reserved_bytes;

    for (req_id, tool_name, arguments) in [
        (
            3u64,
            "erek_session",
            json!({
                "action": "set_display_name_cache",
                "snapshot": snap_id,
                "name_cache_path": big_nc_path.to_str().unwrap()
            }),
        ),
        (
            4,
            "erek_session",
            json!({
                "action": "derive_restored_snapshot",
                "snapshot": snap_id,
                "name_cache_path": big_nc_path.to_str().unwrap()
            }),
        ),
        (
            5,
            "erek_taint_scan",
            json!({
                "snapshot": snap_id,
                "config_path": big_toml_path.to_str().unwrap()
            }),
        ),
        (
            6,
            "erek_taint_scan",
            json!({
                "snapshot": snap_id,
                "config_path": big_toml_path.to_str().unwrap(),
                "preset": "ohos"
            }),
        ),
    ] {
        let resp = call_one(json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": arguments
            }
        }));
        assert_eq!(
            resp["result"]["isError"], true,
            "req_id={req_id} ({tool_name}) expected AdmissionRejected, got: {resp}"
        );
        assert_eq!(
            resp["result"]["structuredContent"]["code"], "admission_rejected",
            "req_id={req_id}: {resp}"
        );
        let diag: Diagnostic =
            serde_json::from_value(resp["result"]["structuredContent"].clone()).unwrap();
        assert_eq!(diag.code, ErrorCode::AdmissionRejected);
        assert_eq!(
            tight_session.status().memory.reserved_bytes,
            snap_reserved,
            "req_id={req_id} must release transient reservation on rejection"
        );
    }

    // 3. Verify compact `config_path` and inline `config_toml` + `preset` still work
    //    identically on a standard-budget session.
    let normal_session = Session::new();
    let mut norm_in = Vec::new();
    writeln!(
        norm_in,
        "{}",
        json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "erek_open",
                "arguments": { "path": abc_path.to_str().unwrap() }
            }
        })
    )
    .unwrap();
    let mut norm_out = Vec::new();
    serve_io(&normal_session, Cursor::new(norm_in), &mut norm_out).unwrap();
    let norm_open: Value = serde_json::from_slice(&norm_out).unwrap();
    let norm_snap = norm_open["result"]["structuredContent"]["snapshot"]
        .as_u64()
        .unwrap();

    let mut scan_in = Vec::new();
    for req in [
        json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "erek_taint_scan",
                "arguments": {
                    "snapshot": norm_snap,
                    "config_path": small_toml_path.to_str().unwrap()
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "erek_taint_scan",
                "arguments": {
                    "snapshot": norm_snap,
                    "config_toml": "[[sources]]\nkind = \"global_load\"\nname = \"INLINE_SRC\"\n",
                    "preset": "ohos",
                    "alias_rung": 1
                }
            }
        }),
    ] {
        writeln!(scan_in, "{req}").unwrap();
    }
    let mut scan_out = Vec::new();
    serve_io(&normal_session, Cursor::new(scan_in), &mut scan_out).unwrap();
    for line in String::from_utf8(scan_out).unwrap().lines() {
        let parsed: Value = serde_json::from_str(line).unwrap();
        assert_eq!(parsed["result"]["isError"], false, "{parsed}");
    }
}

#[test]
fn mcp_batch_byte_cap_never_orphans_snapshots_scans_or_jobs() {
    let dir = mcp_tempdir("batch-zero-orphan-handles");
    let abc_path = dir.join("tiny.abc");
    std::fs::write(&abc_path, common::tiny_abc()).unwrap();
    let nc_path = dir.join("nameCache.json");
    std::fs::write(&nc_path, common::OBFUSCATED_NAME_CACHE_JSON).unwrap();

    let session = Session::new();
    let run_batch = |cap: usize, batch: Value| -> Value {
        let mut req_buf = Vec::new();
        writeln!(req_buf, "{batch}").unwrap();
        let mut resp_buf = Vec::new();
        McpServeOptions::new()
            .with_max_batch_bytes(cap)
            .serve_io(&session, Cursor::new(req_buf), &mut resp_buf)
            .expect("serve_io bounded batch");
        let text = String::from_utf8(resp_buf).unwrap();
        let mut lines = text.lines();
        let line = lines.next().expect("single batch reply line");
        assert!(lines.next().is_none(), "expected single reply frame");
        assert!(
            line.len() <= cap,
            "serialized frame len {} > cap {cap}: {line}",
            line.len()
        );
        serde_json::from_str(line).expect("valid JSON-RPC batch response")
    };

    let open_req = |id: u64| {
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": "erek_open",
                "arguments": { "path": abc_path.to_str().unwrap() }
            }
        })
    };

    // 1. Case A: `[err_0, err_1, err_2]` (`301` bytes) exceeds `max_batch_bytes = 256`.
    //    Zero requests execute (`live_snapshots == 0`, `reserved_bytes == 0`) and the
    //    top-level `-32603` error object (`102 <= 256` bytes) is returned immediately.
    let collapsed = run_batch(256, json!([open_req(1), open_req(2), open_req(3)]));
    assert!(
        collapsed.is_object(),
        "expected top-level -32603 object: {collapsed}"
    );
    assert_eq!(collapsed["id"], Value::Null);
    assert_eq!(collapsed["error"]["code"], -32603);
    let st_after_collapse = session.status();
    assert_eq!(st_after_collapse.live_snapshots, 0);
    assert_eq!(st_after_collapse.memory.reserved_bytes, 0);

    // 2. Case B (`erek_open` overflows remaining budget after an accepted prefix item):
    //    `[err_0, err_1, err_2]` (`301 <= 350`) passes upfront check; item 0 (`ping`)
    //    succeeds, item 1 (`erek_open`) runs and overflows `350`, automatically closes
    //    its newly opened snapshot before substituting `err_1`, and item 2 (`erek_open`)
    //    is short-circuited to `err_2` without executing.
    let tight_open = run_batch(
        350,
        json!([
            { "jsonrpc": "2.0", "id": 1, "method": "ping" },
            open_req(2),
            open_req(3)
        ]),
    );
    let tight_arr = tight_open.as_array().expect("batch array");
    assert_eq!(tight_arr.len(), 3);
    assert_eq!(tight_arr[0]["id"], 1);
    assert_eq!(tight_arr[0]["result"], json!({}));
    assert_eq!(tight_arr[1]["id"], 2);
    assert_eq!(tight_arr[1]["error"]["code"], -32603);
    assert_eq!(tight_arr[2]["id"], 3);
    assert_eq!(tight_arr[2]["error"]["code"], -32603);
    let st_after_tight_open = session.status();
    assert_eq!(st_after_tight_open.live_snapshots, 0);
    assert_eq!(st_after_tight_open.memory.reserved_bytes, 0);

    // 3. Measure one single-request `erek_open` response size, then run a 2-open batch
    //    `[erek_open(10), erek_open(11)]` whose `max_batch_bytes` fits `[r_0, err_1]`
    //    but NOT `[r_0, r_1]`. Item 0's snapshot is kept and returned to the client,
    //    while item 1's overflowing snapshot is automatically closed (zero orphans)
    //    and item 0 is NEVER rolled back!
    let mut single_in = Vec::new();
    writeln!(single_in, "{}", open_req(9)).unwrap();
    let mut single_out = Vec::new();
    serve_io(&session, Cursor::new(single_in), &mut single_out).unwrap();
    let single_resp: Value = serde_json::from_slice(&single_out).unwrap();
    let single_open_len = serde_json::to_vec(&single_resp).unwrap().len();
    let probe_snap = single_resp["result"]["structuredContent"]["snapshot"]
        .as_u64()
        .unwrap();
    let mut close_probe_in = Vec::new();
    writeln!(
        close_probe_in,
        "{}",
        json!({
            "jsonrpc": "2.0",
            "id": 90,
            "method": "tools/call",
            "params": {
                "name": "erek_session",
                "arguments": { "action": "close_snapshot", "snapshot": probe_snap }
            }
        })
    )
    .unwrap();
    let mut close_probe_out = Vec::new();
    serve_io(&session, Cursor::new(close_probe_in), &mut close_probe_out).unwrap();
    assert_eq!(session.status().live_snapshots, 0);
    assert_eq!(session.status().memory.reserved_bytes, 0);

    // `[r_0, err_1]` needs `3 + r_0_len + 100` bytes (`id: 11` is 2 digits -> stub is 100 bytes),
    // plus +64 bytes slack for any handle digit growth, still strictly `< 3 + 2 * single_open_len`.
    let one_open_plus_stub_cap = 3 + single_open_len + 100 + 64;
    assert!(one_open_plus_stub_cap < 3 + single_open_len * 2);
    let partial_open = run_batch(one_open_plus_stub_cap, json!([open_req(10), open_req(11)]));
    let partial_arr = partial_open.as_array().expect("2-item batch array");
    assert_eq!(partial_arr.len(), 2);
    let kept_snap = partial_arr[0]["result"]["structuredContent"]["snapshot"]
        .as_u64()
        .expect("item 0 erek_open must succeed and never roll back");
    assert_eq!(partial_arr[1]["id"], 11);
    assert_eq!(partial_arr[1]["error"]["code"], -32603);

    let st_with_kept = session.status();
    assert_eq!(
        st_with_kept.live_snapshots, 1,
        "only item 0's returned snapshot may remain open"
    );
    let baseline_reserved = st_with_kept.memory.reserved_bytes;
    assert!(baseline_reserved > 0);

    // 4. Overflowing `erek_taint_scan` (sync `ScanId` & async `JobId`) and
    //    `erek_session` (`derive_restored_snapshot` `SnapshotId`) under a tight
    //    `256`-byte batch cap (`[err_0] = 101 <= 256`) also clean up their newly
    //    minted handles automatically without leaking scans, jobs, snapshots, or RAM.
    for mutating_req in [
        json!({
            "jsonrpc": "2.0",
            "id": 21,
            "method": "tools/call",
            "params": {
                "name": "erek_taint_scan",
                "arguments": {
                    "snapshot": kept_snap,
                    "preset": "ohos",
                    "alias_rung": 1,
                    "async_job": false
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 22,
            "method": "tools/call",
            "params": {
                "name": "erek_taint_scan",
                "arguments": {
                    "snapshot": kept_snap,
                    "preset": "ohos",
                    "alias_rung": 1,
                    "async_job": true
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 23,
            "method": "tools/call",
            "params": {
                "name": "erek_session",
                "arguments": {
                    "action": "derive_restored_snapshot",
                    "snapshot": kept_snap,
                    "name_cache_path": nc_path.to_str().unwrap()
                }
            }
        }),
    ] {
        let expected_id = mutating_req["id"].clone();
        let out = run_batch(256, json!([mutating_req]));
        let arr = out.as_array().expect("1-item stubbed batch array");
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0]["id"], expected_id);
        assert_eq!(arr[0]["error"]["code"], -32603);

        let st = session.status();
        assert_eq!(st.live_snapshots, 1);
        assert_eq!(st.live_scans, 0);
        assert_eq!(st.running_jobs, 0);
        assert_eq!(st.total_jobs, 0);
        assert_eq!(st.memory.reserved_bytes, baseline_reserved);
    }

    // Closing `kept_snap` returns the session to 0 snapshots and 0 reserved bytes.
    let mut final_close_in = Vec::new();
    writeln!(
        final_close_in,
        "{}",
        json!({
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {
                "name": "erek_session",
                "arguments": { "action": "close_snapshot", "snapshot": kept_snap }
            }
        })
    )
    .unwrap();
    let mut final_close_out = Vec::new();
    serve_io(&session, Cursor::new(final_close_in), &mut final_close_out).unwrap();
    let st_final = session.status();
    assert_eq!(st_final.live_snapshots, 0);
    assert_eq!(st_final.live_scans, 0);
    assert_eq!(st_final.total_jobs, 0);
    assert_eq!(st_final.memory.reserved_bytes, 0);
}

#[test]
fn mcp_batch_async_taint_overflow_evicts_produced_scan_when_max_retained_terminal_jobs_is_zero() {
    let dir = mcp_tempdir("batch-zero-retained-jobs-async-rollback");
    let abc_path = dir.join("tiny.abc");
    std::fs::write(&abc_path, common::tiny_abc()).unwrap();

    let session = Session::with_config(SessionConfig::new().with_max_retained_terminal_jobs(0));

    let mut open_in = Vec::new();
    writeln!(
        open_in,
        "{}",
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "erek_open",
                "arguments": { "path": abc_path.to_str().unwrap() }
            }
        })
    )
    .unwrap();
    let mut open_out = Vec::new();
    McpServeOptions::new()
        .serve_io(&session, Cursor::new(open_in), &mut open_out)
        .unwrap();
    let open_resp: Value = serde_json::from_slice(&open_out).unwrap();
    assert_eq!(open_resp["result"]["isError"], false, "{open_resp}");
    let snap_id = open_resp["result"]["structuredContent"]["snapshot"]
        .as_u64()
        .expect("opened snapshot id");

    let baseline = session.status();
    assert_eq!(baseline.live_snapshots, 1);
    assert_eq!(baseline.live_scans, 0);
    assert_eq!(baseline.total_jobs, 0);
    let baseline_reserved = baseline.memory.reserved_bytes;
    assert!(baseline_reserved > 0);

    // Run repeated tight-budget batches (`max_batch_bytes = 320`: fits `[ping_ok, err_1]`,
    // whereas `erek_taint_scan` with `"async_job": true` overflows slot 1 and returns `-32603`)
    // under `max_retained_terminal_jobs == 0`. Whether the background taint thread is still
    // running at rollback time or has already completed and been pruned from `reg.jobs`,
    // `Session::abort_and_evict_job` must evict any `ScanRecord` carrying `origin_job == Some(job)`.
    let rounds = 16u64;
    for round in 0..rounds {
        let ping_id = 100 + round * 2;
        let scan_req_id = 101 + round * 2;
        let batch = json!([
            {
                "jsonrpc": "2.0",
                "id": ping_id,
                "method": "ping"
            },
            {
                "jsonrpc": "2.0",
                "id": scan_req_id,
                "method": "tools/call",
                "params": {
                    "name": "erek_taint_scan",
                    "arguments": {
                        "snapshot": snap_id,
                        "preset": "ohos",
                        "alias_rung": 1,
                        "async_job": true
                    }
                }
            }
        ]);

        let mut req_buf = Vec::new();
        writeln!(req_buf, "{batch}").unwrap();
        let mut resp_buf = Vec::new();
        McpServeOptions::new()
            .with_max_batch_bytes(320)
            .serve_io(&session, Cursor::new(req_buf), &mut resp_buf)
            .expect("serve_io with max_batch_bytes = 320");
        let line = String::from_utf8(resp_buf).unwrap();
        let trimmed = line.trim_end_matches('\n');
        assert!(
            trimmed.len() <= 320,
            "batch frame {} exceeded 320 bytes: {trimmed}",
            trimmed.len()
        );
        let arr: Vec<Value> = serde_json::from_str(trimmed).unwrap();
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0]["id"], ping_id);
        assert_eq!(arr[0]["result"], json!({}));
        assert_eq!(arr[1]["id"], scan_req_id);
        assert_eq!(arr[1]["error"]["code"], -32603);
        assert_eq!(
            arr[1]["error"]["message"],
            "Batch response exceeds max_batch_bytes"
        );

        let st = session.status();
        assert_eq!(st.live_snapshots, 1);
        assert_eq!(
            st.live_scans, 0,
            "round {round}: overflowing async taint scan leaked a ScanRecord at max_retained_terminal_jobs == 0"
        );
        assert_eq!(st.running_jobs, 0);
        assert_eq!(st.total_jobs, 0);
        assert_eq!(
            st.memory.reserved_bytes, baseline_reserved,
            "round {round}: reserved_bytes must return to pre-batch snapshot baseline"
        );
    }

    // Verify that `rounds` background jobs were genuinely minted and rolled back
    // (not rejected at argument parsing) by checking the next monotonic low-32 job counter.
    let probe_cfg = erek::taint::TaintConfig {
        alias_rung: 0,
        ..Default::default()
    };
    let probe_job = session
        .start_taint_job(erek::session::TaintScanRequest::new(
            erek::session::SnapshotId::from_raw(std::num::NonZeroU64::new(snap_id).unwrap()),
            probe_cfg,
        ))
        .expect("probe start_taint_job");
    assert_eq!(
        probe_job.raw().get() & 0xffff_ffff,
        rounds + 1,
        "all {rounds} batch async jobs must have been minted and rolled back"
    );
    session.abort_and_evict_job(probe_job);
    let after_probe = session.status();
    assert_eq!(after_probe.live_scans, 0);
    assert_eq!(after_probe.total_jobs, 0);
    assert_eq!(after_probe.memory.reserved_bytes, baseline_reserved);
}
