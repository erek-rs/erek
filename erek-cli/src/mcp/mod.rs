//! Bounded-memory stdio JSON-RPC 2.0 Model Context Protocol (`MCP`) server over
//! [`erek::session::Session`] (`#148`).
//!
//! # Architecture & Stream Contract
//!
//! - **100% Pure JSON-RPC `stdout`**: `erek mcp` never writes banners, phase
//!   timings, or forensic warning prose to `stdout`. All decode/lift warnings
//!   are captured silently inside [`erek::session::SnapshotSummary`] so
//!   `stdout` carries exclusively JSON-RPC 2.0 response frames.
//! - **Auto-Detected Bounded Dual Framing ([`MAX_INCOMING_FRAME_BYTES`] = `16 MiB`)**:
//!   supports both MCP newline-delimited JSON-RPC (`1` compact JSON frame per
//!   `\n`-terminated line) and LSP-style `Content-Length: <N>\r\n\r\n<body>`
//!   headers, replying in the same framing style as each incoming request while
//!   rejecting oversized frames prior to allocation. Oversized `\n`-delimited
//!   lines recover in-stream with a `-32700` JSON-RPC error frame (keeping open
//!   session snapshots alive), whereas malformed or oversized `Content-Length`
//!   framing terminates with [`CliError::Tool`] (exit `2`) because stream
//!   framing synchronization cannot be recovered.
//! - **Structured Domain Diagnostics**: transport/schema errors use standard
//!   JSON-RPC 2.0 error codes (`-32700`, `-32600`, `-32601`, `-32602`), whereas
//!   domain [`erek::ErekError`] failures from [`erek::session::Session`],
//!   [`erek::input`], or [`erek::preset`] return MCP tool results with
//!   `isError: true` and `structuredContent: Diagnostic` (preserving
//!   `ErrorKind`, `ErrorStage`, `ErrorCode`, `ErrorLocation`, and `causes`).
//! - **Zero-Orphan Bounded Batch Execution (`max_batch_bytes`)**: JSON-RPC batch
//!   arrays pre-verify upfront that per-ID `-32603` error stubs `[err_0, ..., err_{m-1}]`
//!   fit within `max_batch_bytes` before executing request `0` (collapsing
//!   immediately to a single `102`-byte top-level `-32603` error object with
//!   zero executed requests if not), then accept each response `r_i` only when
//!   `[r_0, ..., r_i, err_{i+1}, ..., err_{m-1}] <= max_batch_bytes`. No
//!   accepted prefix item is ever rolled back, and if `r_i` itself overflows
//!   after minting a new `SnapshotId`, `ScanId`, or `JobId`, that handle (plus
//!   any scan produced by that job via
//!   [`erek::session::Session::abort_and_evict_job`]) is automatically rolled
//!   back before substituting `err_i`. By contrast, non-minting mutations on
//!   existing handles (`close_snapshot`, `evict_scan`, `cancel_job` / `erek_job`
//!   `cancel`, `evict_job` / `erek_job` `evict`, and `set_display_name_cache`
//!   display-overlay updates) do not maintain transactional undo logs and remain
//!   applied if their serialized response frame overflows a tight batch ceiling.

mod framing;
mod pagination;
mod schema;
mod tools;

use std::io::{BufRead, BufWriter, Write};

use erek::lift::RecoveryPolicy;
use erek::session::{Session, SessionConfig};
use serde_json::{Map, Value, json};

use crate::CliError;
use crate::cli::McpArgs;

pub use framing::MAX_INCOMING_FRAME_BYTES;
pub use pagination::{DEFAULT_MAX_BYTES, MAX_MAX_BYTES, MIN_MAX_BYTES};

use framing::{
    FrameStyle, INITIAL_SCRATCH_CAP, IncomingFrame, MAX_JSON_NESTING_DEPTH, WriteOutcome,
    check_json_nesting_depth, read_frame, write_frame,
};
use pagination::json_byte_len;
use schema::tools_list_result;
use tools::{AllocatedHandle, ToolCallOutcome, ToolSuccess, dispatch_tool};

/// Maximum number of JSON-RPC items permitted in a single batch array (`64`).
pub const MAX_BATCH_ITEMS: usize = 64;

/// Minimum configurable UTF-8 JSON byte ceiling for a single batch response
/// (`128` bytes), guaranteeing that top-level JSON-RPC 2.0 batch error objects
/// always fit strictly within `max_batch_bytes`.
pub const MIN_BATCH_BYTES: usize = 128;

/// Maximum aggregate UTF-8 JSON byte size permitted across a single batch
/// response (`32 MiB`).
///
/// Before executing item `0`, batch processing verifies that `[err_0, ..., err_{m-1}]`
/// fits within `max_batch_bytes` (collapsing immediately to a single top-level
/// `-32603` error object with zero executed requests otherwise). Each response
/// `r_i` is then accepted iff `[r_0, ..., r_i, err_{i+1}, ..., err_{m-1}]` fits
/// within `max_batch_bytes`, ensuring accepted prefix items are never rolled
/// back while automatically rolling back any session handle newly minted by an
/// overflowing `r_i` (`SnapshotId`, `ScanId`, or `JobId` plus any scan produced
/// by that job). Non-minting mutations on existing handles (`close_snapshot`,
/// `evict_scan`, `cancel_job`, `evict_job`, `set_display_name_cache`) are not
/// transactional undo logs and remain applied if their response frame overflows
/// a tight batch ceiling.
pub const MAX_BATCH_RESPONSE_BYTES: usize = 32 * 1024 * 1024;

const BATCH_BUDGET_EXCEEDED_MSG: &str = "Batch response exceeds max_batch_bytes";

/// Transport-level configuration for serving JSON-RPC 2.0 MCP streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct McpServeOptions {
    /// Hard ceiling in UTF-8 bytes on any serialized JSON-RPC 2.0 batch
    /// response ([`MAX_BATCH_RESPONSE_BYTES`] = `32 MiB` by default; must be at
    /// least [`MIN_BATCH_BYTES`] = `128`).
    pub max_batch_bytes: usize,
}

impl Default for McpServeOptions {
    fn default() -> Self {
        Self {
            max_batch_bytes: MAX_BATCH_RESPONSE_BYTES,
        }
    }
}

impl McpServeOptions {
    /// Construct default [`McpServeOptions`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Override `max_batch_bytes`.
    #[must_use]
    pub const fn with_max_batch_bytes(mut self, max_batch_bytes: usize) -> Self {
        self.max_batch_bytes = max_batch_bytes;
        self
    }

    /// Validate transport options and serve bounded-memory JSON-RPC 2.0 MCP
    /// requests from `reader` onto `writer` using `session`.
    pub fn serve_io<R: BufRead, W: Write>(
        &self,
        session: &Session,
        reader: R,
        writer: W,
    ) -> Result<(), CliError> {
        if self.max_batch_bytes < MIN_BATCH_BYTES {
            return Err(CliError::User(format!(
                "--max-batch-bytes must be at least {MIN_BATCH_BYTES} (got {})",
                self.max_batch_bytes
            )));
        }
        serve_io_inner(session, reader, writer, self.max_batch_bytes)
    }
}

const JSONRPC_PARSE_ERROR: i32 = -32700;
const JSONRPC_INVALID_REQUEST: i32 = -32600;
const JSONRPC_METHOD_NOT_FOUND: i32 = -32601;
const JSONRPC_INVALID_PARAMS: i32 = -32602;
const JSONRPC_INTERNAL_ERROR: i32 = -32603;

const MCP_PROTOCOL_LATEST: &str = "2025-06-18";
const MCP_PROTOCOL_2025_03: &str = "2025-03-26";
const MCP_PROTOCOL_2024_11: &str = "2024-11-05";

/// Build a dedicated [`Session`] from CLI [`McpArgs`] and serve JSON-RPC 2.0
/// MCP frames over `stdin` / `stdout`.
pub fn run_stdio(args: &McpArgs, jobs: Option<usize>, forensic: bool) -> Result<(), CliError> {
    if jobs == Some(0) {
        return Err(CliError::User("--jobs must be at least 1".to_string()));
    }
    if args.max_concurrent_jobs == Some(0) {
        return Err(CliError::User(
            "--max-concurrent-jobs must be at least 1".to_string(),
        ));
    }
    let mut serve_opts = McpServeOptions::new();
    if let Some(max_batch_bytes) = args.max_batch_bytes {
        if max_batch_bytes < MIN_BATCH_BYTES {
            return Err(CliError::User(format!(
                "--max-batch-bytes must be at least {MIN_BATCH_BYTES} (got {max_batch_bytes})"
            )));
        }
        serve_opts = serve_opts.with_max_batch_bytes(max_batch_bytes);
    }
    let mut cfg = SessionConfig::new().with_pool(erek::PoolConfig::new().with_jobs(jobs));
    cfg.recovery = RecoveryPolicy::from_forensic(forensic);
    if let Some(budget) = args.soft_memory_budget_bytes {
        cfg = cfg.with_soft_memory_budget_bytes(budget);
    }
    if let Some(max_jobs) = args.max_concurrent_jobs {
        cfg = cfg.with_max_concurrent_jobs(max_jobs);
    }
    let session = Session::with_config(cfg);
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let reader = stdin.lock();
    let writer = BufWriter::new(stdout.lock());
    serve_opts.serve_io(&session, reader, writer)
}

/// Serve bounded-memory JSON-RPC 2.0 MCP requests from `reader` onto `writer`
/// using `session` and default [`McpServeOptions`].
///
/// Clean EOF before a frame starts returns `Ok(())`; `BrokenPipe` on `writer`
/// also terminates cleanly with `Ok(())` (exit `0`).
pub fn serve_io<R: BufRead, W: Write>(
    session: &Session,
    reader: R,
    writer: W,
) -> Result<(), CliError> {
    McpServeOptions::default().serve_io(session, reader, writer)
}

fn serve_io_inner<R: BufRead, W: Write>(
    session: &Session,
    mut reader: R,
    mut writer: W,
    max_batch_bytes: usize,
) -> Result<(), CliError> {
    let mut scratch = Vec::with_capacity(INITIAL_SCRATCH_CAP);
    loop {
        let (style, payload) = match read_frame(&mut reader, &mut scratch)? {
            IncomingFrame::Eof => return Ok(()),
            IncomingFrame::OversizedLine => {
                let err_resp = jsonrpc_error(
                    Value::Null,
                    JSONRPC_PARSE_ERROR,
                    format!(
                        "Parse error: incoming JSON-RPC line exceeds maximum frame size ({MAX_INCOMING_FRAME_BYTES} bytes)"
                    ),
                );
                if write_frame(&mut writer, FrameStyle::Line, &err_resp)?
                    == WriteOutcome::BrokenPipe
                {
                    return Ok(());
                }
                continue;
            }
            IncomingFrame::Message { style, payload } => (style, payload),
        };

        let maybe_reply = process_payload(session, &payload, max_batch_bytes);
        if let Some(reply) = maybe_reply
            && write_frame(&mut writer, style, &reply)? == WriteOutcome::BrokenPipe
        {
            return Ok(());
        }
    }
}

fn jsonrpc_result(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    })
}

fn jsonrpc_error(id: Value, code: i32, message: impl Into<String>) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message.into()
        }
    })
}

fn batch_budget_top_level_error() -> Value {
    jsonrpc_error(
        Value::Null,
        JSONRPC_INTERNAL_ERROR,
        BATCH_BUDGET_EXCEEDED_MSG,
    )
}

fn process_payload(session: &Session, payload: &[u8], max_batch_bytes: usize) -> Option<Value> {
    if !check_json_nesting_depth(payload, MAX_JSON_NESTING_DEPTH) {
        return Some(jsonrpc_error(
            Value::Null,
            JSONRPC_PARSE_ERROR,
            format!("Parse error: JSON nesting depth exceeds {MAX_JSON_NESTING_DEPTH}"),
        ));
    }

    let parsed: Value = match serde_json::from_slice(payload) {
        Ok(v) => v,
        Err(e) => {
            return Some(jsonrpc_error(
                Value::Null,
                JSONRPC_PARSE_ERROR,
                format!("Parse error: {e}"),
            ));
        }
    };

    match parsed {
        Value::Object(obj) => process_single_object(session, obj),
        Value::Array(batch) => process_batch_with_byte_cap(session, batch, max_batch_bytes),
        _ => Some(jsonrpc_error(
            Value::Null,
            JSONRPC_INVALID_REQUEST,
            "Invalid Request: JSON-RPC payload must be an object or batch array",
        )),
    }
}

enum ClassifiedEnvelope {
    Notification,
    InvalidEnvelope(Value),
    Request {
        id: Value,
        method: String,
        params: Option<Value>,
    },
}

enum BatchResponseSlot {
    InvalidEnvelope {
        resp: Value,
        byte_len: usize,
    },
    Request {
        id: Value,
        method: String,
        params: Option<Value>,
        stub: Value,
        stub_len: usize,
    },
}

impl BatchResponseSlot {
    fn stub_len(&self) -> usize {
        match self {
            Self::InvalidEnvelope { byte_len, .. } => *byte_len,
            Self::Request { stub_len, .. } => *stub_len,
        }
    }

    fn into_stub(self) -> Value {
        match self {
            Self::InvalidEnvelope { resp, .. } => resp,
            Self::Request { stub, .. } => stub,
        }
    }
}

struct DispatchedResponse {
    response: Value,
    allocated: Option<AllocatedHandle>,
}

impl DispatchedResponse {
    const fn pure(response: Value) -> Self {
        Self {
            response,
            allocated: None,
        }
    }
}

fn classify_jsonrpc_object(mut obj: Map<String, Value>) -> ClassifiedEnvelope {
    let id_result = obj.remove("id").map(|raw| validate_request_id(&raw));

    if matches!(id_result, Some(Err(()))) {
        return ClassifiedEnvelope::InvalidEnvelope(jsonrpc_error(
            Value::Null,
            JSONRPC_INVALID_REQUEST,
            "Invalid Request: `id` must be a string or number (must not be null)",
        ));
    }

    let reply_id_for_invalid = match &id_result {
        Some(Ok(valid_id)) => valid_id.clone(),
        Some(Err(())) | None => Value::Null,
    };

    let valid_version = obj
        .get("jsonrpc")
        .and_then(Value::as_str)
        .is_some_and(|v| v == "2.0");
    if !valid_version {
        return ClassifiedEnvelope::InvalidEnvelope(jsonrpc_error(
            reply_id_for_invalid,
            JSONRPC_INVALID_REQUEST,
            "Invalid Request: `jsonrpc` must be \"2.0\"",
        ));
    }

    let Some(method) = obj.remove("method").and_then(|v| {
        if let Value::String(s) = v {
            Some(s)
        } else {
            None
        }
    }) else {
        return ClassifiedEnvelope::InvalidEnvelope(jsonrpc_error(
            reply_id_for_invalid,
            JSONRPC_INVALID_REQUEST,
            "Invalid Request: `method` must be a string",
        ));
    };

    // Notifications (omitted `"id"` key with valid `"jsonrpc": "2.0"` and string
    // `"method"`) NEVER emit a response frame, regardless of `params` or `method`.
    let Some(Ok(id)) = id_result else {
        return ClassifiedEnvelope::Notification;
    };

    let params = obj.remove("params");
    ClassifiedEnvelope::Request { id, method, params }
}

fn classify_batch_item(item: Value) -> Option<BatchResponseSlot> {
    let Value::Object(obj) = item else {
        let resp = jsonrpc_error(
            Value::Null,
            JSONRPC_INVALID_REQUEST,
            "Invalid Request: batch entry must be a JSON object",
        );
        let byte_len = json_byte_len(&resp);
        return Some(BatchResponseSlot::InvalidEnvelope { resp, byte_len });
    };

    match classify_jsonrpc_object(obj) {
        ClassifiedEnvelope::Notification => None,
        ClassifiedEnvelope::InvalidEnvelope(resp) => {
            let byte_len = json_byte_len(&resp);
            Some(BatchResponseSlot::InvalidEnvelope { resp, byte_len })
        }
        ClassifiedEnvelope::Request { id, method, params } => {
            let stub = jsonrpc_error(
                id.clone(),
                JSONRPC_INTERNAL_ERROR,
                BATCH_BUDGET_EXCEEDED_MSG,
            );
            let stub_len = json_byte_len(&stub);
            Some(BatchResponseSlot::Request {
                id,
                method,
                params,
                stub,
                stub_len,
            })
        }
    }
}

fn process_batch_with_byte_cap(
    session: &Session,
    batch: Vec<Value>,
    max_batch_bytes: usize,
) -> Option<Value> {
    let max_batch_bytes = max_batch_bytes.max(MIN_BATCH_BYTES);

    if batch.is_empty() {
        return Some(jsonrpc_error(
            Value::Null,
            JSONRPC_INVALID_REQUEST,
            "Invalid Request: empty JSON-RPC batch",
        ));
    }
    if batch.len() > MAX_BATCH_ITEMS {
        return Some(jsonrpc_error(
            Value::Null,
            JSONRPC_INVALID_REQUEST,
            format!("Invalid Request: batch exceeds maximum ({MAX_BATCH_ITEMS} items)"),
        ));
    }

    let mut slots = Vec::with_capacity(batch.len());
    for item in batch {
        if let Some(slot) = classify_batch_item(item) {
            slots.push(slot);
        }
    }
    if slots.is_empty() {
        return None;
    }

    let m = slots.len();
    // `[` + `]` + `(m - 1)` commas = `m + 1` bytes of JSON array punctuation.
    let array_punct_bytes = m.saturating_add(1);

    let mut suffix_stub_bytes = vec![0usize; m + 1];
    let mut idx = m;
    while idx > 0 {
        idx -= 1;
        suffix_stub_bytes[idx] = suffix_stub_bytes[idx + 1].saturating_add(slots[idx].stub_len());
    }

    // Case A: Pre-verify `[err_0, ..., err_{m-1}] <= max_batch_bytes` BEFORE
    // executing item `0`. When even per-ID `-32603` stubs exceed `max_batch_bytes`,
    // immediately return the `102`-byte top-level `-32603` error object with
    // zero requests executed and zero session handles minted.
    if array_punct_bytes.saturating_add(suffix_stub_bytes[0]) > max_batch_bytes {
        return Some(batch_budget_top_level_error());
    }

    // Case B: Maintain `prefix_used_bytes` across accepted items `0..i` and
    // accept `r_i` iff `[r_0, ..., r_i, err_{i+1}, ..., err_{m-1}]` fits within
    // `max_batch_bytes`. Because that suffix-stub bound already holds whenever
    // `r_i` is accepted, no accepted prefix item is ever rolled back. If `r_i`
    // itself overflows, release any handle newly minted by `r_i`, substitute
    // `err_i`, and emit `err_{i+1} .. err_{m-1}` without executing `i+1 .. m-1`.
    let mut responses = Vec::with_capacity(m);
    let mut prefix_used_bytes = 0usize;
    let mut slot_iter = slots.into_iter().enumerate();

    while let Some((i, slot)) = slot_iter.next() {
        match slot {
            BatchResponseSlot::InvalidEnvelope { resp, byte_len } => {
                prefix_used_bytes = prefix_used_bytes.saturating_add(byte_len);
                responses.push(resp);
            }
            BatchResponseSlot::Request {
                id,
                method,
                params,
                stub,
                ..
            } => {
                let dispatched = dispatch_validated_request(session, id, &method, params);
                let resp_len = json_byte_len(&dispatched.response);
                let total_with_resp_and_suffix_stubs = array_punct_bytes
                    .saturating_add(prefix_used_bytes)
                    .saturating_add(resp_len)
                    .saturating_add(suffix_stub_bytes[i + 1]);
                if total_with_resp_and_suffix_stubs <= max_batch_bytes {
                    prefix_used_bytes = prefix_used_bytes.saturating_add(resp_len);
                    responses.push(dispatched.response);
                } else {
                    if let Some(allocated) = dispatched.allocated {
                        allocated.rollback(session);
                    }
                    responses.push(stub);
                    for (_, remaining_slot) in slot_iter {
                        responses.push(remaining_slot.into_stub());
                    }
                    break;
                }
            }
        }
    }

    let out = Value::Array(responses);
    if json_byte_len(&out) > max_batch_bytes {
        Some(batch_budget_top_level_error())
    } else {
        Some(out)
    }
}

/// MCP requires request IDs to be a JSON string or number (explicit `null`,
/// boolean, array, and object IDs are rejected with `-32600`).
fn validate_request_id(raw_id: &Value) -> Result<Value, ()> {
    match raw_id {
        Value::String(_) | Value::Number(_) => Ok(raw_id.clone()),
        Value::Null | Value::Bool(_) | Value::Array(_) | Value::Object(_) => Err(()),
    }
}

fn dispatch_validated_request(
    session: &Session,
    id: Value,
    method: &str,
    params: Option<Value>,
) -> DispatchedResponse {
    if let Some(ref p) = params
        && !matches!(p, Value::Object(_) | Value::Array(_) | Value::Null)
    {
        return DispatchedResponse::pure(jsonrpc_error(
            id,
            JSONRPC_INVALID_REQUEST,
            "Invalid Request: `params` must be an object or array",
        ));
    }

    match method {
        "initialize" => DispatchedResponse::pure(handle_initialize(id, params)),
        "ping" => DispatchedResponse::pure(handle_ping(id, params)),
        "tools/list" => DispatchedResponse::pure(handle_tools_list(id, params)),
        "tools/call" => handle_tools_call(session, id, params),
        _ => DispatchedResponse::pure(jsonrpc_error(
            id,
            JSONRPC_METHOD_NOT_FOUND,
            format!("Method not found: {method}"),
        )),
    }
}

fn process_single_object(session: &Session, obj: Map<String, Value>) -> Option<Value> {
    match classify_jsonrpc_object(obj) {
        ClassifiedEnvelope::Notification => None,
        ClassifiedEnvelope::InvalidEnvelope(err) => Some(err),
        ClassifiedEnvelope::Request { id, method, params } => {
            Some(dispatch_validated_request(session, id, &method, params).response)
        }
    }
}

fn handle_initialize(id: Value, params: Option<Value>) -> Value {
    let requested_version = match params {
        None | Some(Value::Null) => None,
        Some(Value::Object(map)) => match map.get("protocolVersion") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.clone()),
            Some(_) => {
                return jsonrpc_error(
                    id,
                    JSONRPC_INVALID_PARAMS,
                    "Invalid params: `protocolVersion` must be a string",
                );
            }
        },
        Some(_) => {
            return jsonrpc_error(
                id,
                JSONRPC_INVALID_PARAMS,
                "Invalid params: `initialize` expects an object",
            );
        }
    };

    let negotiated = match requested_version.as_deref() {
        Some(MCP_PROTOCOL_LATEST) => MCP_PROTOCOL_LATEST,
        Some(MCP_PROTOCOL_2025_03) => MCP_PROTOCOL_2025_03,
        Some(MCP_PROTOCOL_2024_11) => MCP_PROTOCOL_2024_11,
        _ => MCP_PROTOCOL_LATEST,
    };

    jsonrpc_result(
        id,
        json!({
            "protocolVersion": negotiated,
            "capabilities": {
                "tools": {
                    "listChanged": false
                }
            },
            "serverInfo": {
                "name": "erek",
                "version": env!("CARGO_PKG_VERSION")
            }
        }),
    )
}

fn handle_ping(id: Value, params: Option<Value>) -> Value {
    if let Some(p) = params
        && !matches!(p, Value::Object(_) | Value::Null)
    {
        return jsonrpc_error(
            id,
            JSONRPC_INVALID_PARAMS,
            "Invalid params: `ping` expects an object or omitted params",
        );
    }
    jsonrpc_result(id, json!({}))
}

fn handle_tools_list(id: Value, params: Option<Value>) -> Value {
    if let Some(p) = params {
        match p {
            Value::Null => {}
            Value::Object(map) => {
                if let Some(cursor) = map.get("cursor")
                    && !cursor.is_null()
                {
                    return jsonrpc_error(
                        id,
                        JSONRPC_INVALID_PARAMS,
                        "Invalid params: unknown pagination cursor for `tools/list`",
                    );
                }
            }
            _ => {
                return jsonrpc_error(
                    id,
                    JSONRPC_INVALID_PARAMS,
                    "Invalid params: `tools/list` expects an object",
                );
            }
        }
    }
    jsonrpc_result(id, tools_list_result())
}

fn handle_tools_call(session: &Session, id: Value, params: Option<Value>) -> DispatchedResponse {
    let Some(Value::Object(mut map)) = params else {
        return DispatchedResponse::pure(jsonrpc_error(
            id,
            JSONRPC_INVALID_PARAMS,
            "Invalid params: `tools/call` requires a params object",
        ));
    };

    let Some(Value::String(tool_name)) = map.remove("name") else {
        return DispatchedResponse::pure(jsonrpc_error(
            id,
            JSONRPC_INVALID_PARAMS,
            "Invalid params: `tools/call` requires string `name`",
        ));
    };

    let arguments = match map.remove("arguments") {
        None | Some(Value::Null) => Value::Object(Map::new()),
        Some(obj @ Value::Object(_)) => obj,
        Some(_) => {
            return DispatchedResponse::pure(jsonrpc_error(
                id,
                JSONRPC_INVALID_PARAMS,
                "Invalid params: `arguments` must be a JSON object",
            ));
        }
    };

    match dispatch_tool(session, &tool_name, arguments) {
        ToolCallOutcome::InvalidParams(msg) => {
            DispatchedResponse::pure(jsonrpc_error(id, JSONRPC_INVALID_PARAMS, msg))
        }
        ToolCallOutcome::DomainResult(Ok(ToolSuccess {
            structured,
            allocated,
        })) => {
            let text = match serde_json::to_string(&structured) {
                Ok(s) => s,
                Err(e) => {
                    if let Some(handle) = allocated {
                        handle.rollback(session);
                    }
                    return DispatchedResponse::pure(jsonrpc_error(
                        id,
                        JSONRPC_INTERNAL_ERROR,
                        format!("failed serializing tool text content: {e}"),
                    ));
                }
            };
            DispatchedResponse {
                response: jsonrpc_result(
                    id,
                    json!({
                        "content": [
                            {
                                "type": "text",
                                "text": text
                            }
                        ],
                        "structuredContent": structured,
                        "isError": false
                    }),
                ),
                allocated,
            }
        }
        ToolCallOutcome::DomainResult(Err(erek_err)) => {
            let diag = erek_err.into_diagnostic();
            let diag_val = match serde_json::to_value(&diag) {
                Ok(v) => v,
                Err(e) => {
                    return DispatchedResponse::pure(jsonrpc_error(
                        id,
                        JSONRPC_INTERNAL_ERROR,
                        format!("failed serializing diagnostic: {e}"),
                    ));
                }
            };
            let text = match serde_json::to_string(&diag) {
                Ok(s) => s,
                Err(e) => {
                    return DispatchedResponse::pure(jsonrpc_error(
                        id,
                        JSONRPC_INTERNAL_ERROR,
                        format!("failed serializing diagnostic text: {e}"),
                    ));
                }
            };
            DispatchedResponse::pure(jsonrpc_result(
                id,
                json!({
                    "content": [
                        {
                            "type": "text",
                            "text": text
                        }
                    ],
                    "structuredContent": diag_val,
                    "isError": true
                }),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn batch_aggregate_byte_cap_replaces_overflowing_and_subsequent_requests_preserving_ids() {
        let session = Session::new();
        // `tools/list` produces several KiB of schema JSON, whereas `ping` is 36 bytes.
        // Set `max_batch_bytes = 320` so `[err_0, err_1, err_2]` (`307` bytes) passes
        // upfront stub-budget pre-verification, item 0 (`ping`) fits alongside per-ID
        // stubs for items 1 and 3 (`244 <= 320`), item 1 (`tools/list`) trips the
        // byte cap, item 2 (notification) stays silent, and item 3 (`ping`) is
        // short-circuited without execution while preserving `"id": "req-3"`.
        let max_batch_bytes = 320;
        let batch = vec![
            json!({ "jsonrpc": "2.0", "id": 1, "method": "ping" }),
            json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
            json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
            json!({ "jsonrpc": "2.0", "id": "req-3", "method": "ping" }),
        ];

        let out = process_batch_with_byte_cap(&session, batch, max_batch_bytes)
            .expect("non-empty batch reply");
        let serialized = serde_json::to_vec(&out).unwrap();
        assert!(
            serialized.len() <= max_batch_bytes,
            "serialized batch len {} exceeded max_batch_bytes {max_batch_bytes}: {}",
            serialized.len(),
            String::from_utf8_lossy(&serialized)
        );
        assert_eq!(serialized.len(), json_byte_len(&out));

        let arr = out.as_array().expect("batch array");
        assert_eq!(arr.len(), 3, "notification must remain omitted");

        assert_eq!(arr[0]["id"], 1);
        assert_eq!(arr[0]["result"], json!({}));

        assert_eq!(arr[1]["id"], 2);
        assert_eq!(arr[1]["error"]["code"], JSONRPC_INTERNAL_ERROR);
        assert_eq!(arr[1]["error"]["message"], BATCH_BUDGET_EXCEEDED_MSG);

        assert_eq!(arr[2]["id"], "req-3");
        assert_eq!(arr[2]["error"]["code"], JSONRPC_INTERNAL_ERROR);
        assert_eq!(arr[2]["error"]["message"], BATCH_BUDGET_EXCEEDED_MSG);
    }

    #[test]
    fn batch_byte_cap_prechecks_stub_budget_and_never_rolls_back_accepted_prefix() {
        let session = Session::new();

        // 1. `initialize` (~160 bytes) + `ping` (36 bytes) under `320` bytes:
        //    `[err_0, err_1]` (`201 <= 320`) passes upfront check, `[r_0, err_1]`
        //    (`~262 <= 320`) accepts `r_0`, and `[r_0, r_1]` (`~199 <= 320`) accepts `r_1`.
        let both_fit = vec![
            json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize" }),
            json!({ "jsonrpc": "2.0", "id": 2, "method": "ping" }),
        ];
        let out_fit = process_batch_with_byte_cap(&session, both_fit, 320).unwrap();
        assert!(serde_json::to_vec(&out_fit).unwrap().len() <= 320);
        let arr_fit = out_fit.as_array().unwrap();
        assert!(arr_fit[0].get("result").is_some());
        assert_eq!(arr_fit[1]["result"], json!({}));

        // 2. `initialize` (~160 bytes) + `tools/list` (several KiB) under `256` bytes:
        //    `[err_0, err_1]` = `201 <= 256` passes upfront check, while `[r_0, err_1]`
        //    (`~262 > 256`) rejects `r_0` immediately at `i = 0` and short-circuits
        //    `i = 1` without executing `tools/list`, emitting `[err_0, err_1]` (`201 <= 256`).
        let max_batch_bytes = 256;
        let replace_from_zero = vec![
            json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize" }),
            json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
        ];
        let out_zero =
            process_batch_with_byte_cap(&session, replace_from_zero, max_batch_bytes).unwrap();
        let zero_bytes = serde_json::to_vec(&out_zero).unwrap();
        assert!(
            zero_bytes.len() <= max_batch_bytes,
            "len={}",
            zero_bytes.len()
        );
        let arr_zero = out_zero.as_array().unwrap();
        assert_eq!(arr_zero.len(), 2);
        assert_eq!(arr_zero[0]["id"], 1);
        assert_eq!(arr_zero[0]["error"]["code"], JSONRPC_INTERNAL_ERROR);
        assert_eq!(arr_zero[1]["id"], 2);
        assert_eq!(arr_zero[1]["error"]["code"], JSONRPC_INTERNAL_ERROR);

        // 3. 4 compact `ping` responses succeed in full when `[err_0..err_3]` (`401 <= 420`)
        //    fits, and collapse upfront before executing item 0 when `cap = 256 < 401`.
        let four_pings: Vec<Value> = (1..=4)
            .map(|i| json!({ "jsonrpc": "2.0", "id": i, "method": "ping" }))
            .collect();
        let out_pings = process_batch_with_byte_cap(&session, four_pings.clone(), 420).unwrap();
        assert!(serde_json::to_vec(&out_pings).unwrap().len() <= 420);
        assert_eq!(out_pings.as_array().unwrap().len(), 4);
        let collapsed_four =
            process_batch_with_byte_cap(&session, four_pings, max_batch_bytes).unwrap();
        assert!(collapsed_four.is_object());
        assert_eq!(collapsed_four["error"]["code"], JSONRPC_INTERNAL_ERROR);

        // 4. 10 or 50 requests under `max_batch_bytes = 256` (and under `MIN_BATCH_BYTES = 128`),
        //    plus a 1-item batch with a 300-byte string `id` whose per-ID stub exceeds `cap`,
        //    where even `[err_0, ..., err_{m-1}]` exceeds `max_batch_bytes`, collapse cleanly
        //    to a single compact JSON-RPC 2.0 top-level error object `<= max_batch_bytes`.
        let huge_id = "a".repeat(300);
        for cap in [max_batch_bytes, MIN_BATCH_BYTES] {
            for batch in [
                (1..=10)
                    .map(|i| json!({ "jsonrpc": "2.0", "id": i, "method": "ping" }))
                    .collect::<Vec<Value>>(),
                (1..=50)
                    .map(|i| json!({ "jsonrpc": "2.0", "id": i, "method": "ping" }))
                    .collect::<Vec<Value>>(),
                vec![json!({ "jsonrpc": "2.0", "id": huge_id, "method": "tools/list" })],
            ] {
                let collapsed = process_batch_with_byte_cap(&session, batch, cap).unwrap();
                let collapsed_bytes = serde_json::to_vec(&collapsed).unwrap();
                assert!(
                    collapsed_bytes.len() <= cap,
                    "collapsed len {} > cap {cap}",
                    collapsed_bytes.len()
                );
                assert_eq!(collapsed_bytes.len(), json_byte_len(&collapsed));
                assert!(
                    collapsed.is_object(),
                    "expected top-level error object: {collapsed}"
                );
                assert_eq!(collapsed["jsonrpc"], "2.0");
                assert_eq!(collapsed["id"], Value::Null);
                assert_eq!(collapsed["error"]["code"], JSONRPC_INTERNAL_ERROR);
                assert_eq!(collapsed["error"]["message"], BATCH_BUDGET_EXCEEDED_MSG);
            }

            // Empty batch and `> MAX_BATCH_ITEMS` error objects also fit `<= MIN_BATCH_BYTES`.
            let empty_out = process_batch_with_byte_cap(&session, Vec::new(), cap).unwrap();
            assert!(serde_json::to_vec(&empty_out).unwrap().len() <= cap);
            let too_many: Vec<Value> = (0..=MAX_BATCH_ITEMS)
                .map(|i| json!({ "jsonrpc": "2.0", "id": i, "method": "ping" }))
                .collect();
            let too_many_out = process_batch_with_byte_cap(&session, too_many, cap).unwrap();
            assert!(serde_json::to_vec(&too_many_out).unwrap().len() <= cap);
        }

        // 5. `max_batch_bytes < MIN_BATCH_BYTES` is rejected as a configuration error.
        let mut sink = Vec::new();
        let err = McpServeOptions::new()
            .with_max_batch_bytes(MIN_BATCH_BYTES - 1)
            .serve_io(&session, Cursor::new(Vec::<u8>::new()), &mut sink)
            .expect_err("max_batch_bytes < MIN_BATCH_BYTES must be rejected");
        assert_eq!(err.exit_code(), 1);
        assert!(
            err.to_string()
                .contains("--max-batch-bytes must be at least")
        );
    }
}
