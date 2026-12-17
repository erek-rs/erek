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
use tools::{ToolCallOutcome, dispatch_tool};

/// Maximum number of JSON-RPC items permitted in a single batch array (`64`).
pub const MAX_BATCH_ITEMS: usize = 64;

/// Maximum aggregate UTF-8 JSON byte size permitted across a single batch
/// response (`32 MiB`); batch items exceeding this cumulative ceiling are
/// replaced with `-32603` error objects preserving each request's `id`.
pub const MAX_BATCH_RESPONSE_BYTES: usize = 32 * 1024 * 1024;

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
    serve_io(&session, reader, writer)
}

/// Serve bounded-memory JSON-RPC 2.0 MCP requests from `reader` onto `writer`
/// using `session`.
///
/// Clean EOF before a frame starts returns `Ok(())`; `BrokenPipe` on `writer`
/// also terminates cleanly with `Ok(())` (exit `0`).
pub fn serve_io<R: BufRead, W: Write>(
    session: &Session,
    mut reader: R,
    mut writer: W,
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

        let maybe_reply = process_payload(session, &payload);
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

fn process_payload(session: &Session, payload: &[u8]) -> Option<Value> {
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
        Value::Array(batch) => {
            process_batch_with_byte_cap(session, batch, MAX_BATCH_RESPONSE_BYTES)
        }
        _ => Some(jsonrpc_error(
            Value::Null,
            JSONRPC_INVALID_REQUEST,
            "Invalid Request: JSON-RPC payload must be an object or batch array",
        )),
    }
}

fn process_batch_with_byte_cap(
    session: &Session,
    batch: Vec<Value>,
    max_batch_bytes: usize,
) -> Option<Value> {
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
            format!(
                "Invalid Request: JSON-RPC batch length {} exceeds maximum ({MAX_BATCH_ITEMS})",
                batch.len()
            ),
        ));
    }

    let mut responses = Vec::with_capacity(batch.len());
    let mut cumulative_bytes = 2usize; // `[` and `]`
    let mut budget_exceeded = false;

    for item in batch {
        if budget_exceeded {
            if let Some(capped_resp) = process_budget_exceeded_batch_item(item) {
                responses.push(capped_resp);
            }
            continue;
        }

        let maybe_resp = match item {
            Value::Object(obj) => process_single_object(session, obj),
            _ => Some(jsonrpc_error(
                Value::Null,
                JSONRPC_INVALID_REQUEST,
                "Invalid Request: batch entry must be a JSON object",
            )),
        };

        if let Some(resp) = maybe_resp {
            let sep = usize::from(!responses.is_empty());
            let resp_bytes = json_byte_len(&resp);
            let next_bytes = cumulative_bytes
                .saturating_add(sep)
                .saturating_add(resp_bytes);
            if next_bytes > max_batch_bytes {
                budget_exceeded = true;
                let resp_id = resp.get("id").cloned().unwrap_or(Value::Null);
                let err_resp = jsonrpc_error(
                    resp_id,
                    JSONRPC_INTERNAL_ERROR,
                    "Batch response exceeds maximum aggregate size (32 MiB)",
                );
                let err_bytes = json_byte_len(&err_resp);
                cumulative_bytes = cumulative_bytes
                    .saturating_add(sep)
                    .saturating_add(err_bytes);
                responses.push(err_resp);
            } else {
                cumulative_bytes = next_bytes;
                responses.push(resp);
            }
        }
    }

    if responses.is_empty() {
        None
    } else {
        Some(Value::Array(responses))
    }
}

/// Validate a batch item's JSON-RPC envelope without executing its method after
/// the aggregate batch response ceiling has already been exceeded: valid
/// notifications still emit no response, invalid envelopes emit `-32600`, and
/// valid requests emit `-32603` preserving their `id`.
fn process_budget_exceeded_batch_item(item: Value) -> Option<Value> {
    let Value::Object(mut obj) = item else {
        return Some(jsonrpc_error(
            Value::Null,
            JSONRPC_INVALID_REQUEST,
            "Invalid Request: batch entry must be a JSON object",
        ));
    };

    let id_result = obj.remove("id").map(|raw| validate_request_id(&raw));
    if matches!(id_result, Some(Err(()))) {
        return Some(jsonrpc_error(
            Value::Null,
            JSONRPC_INVALID_REQUEST,
            "Invalid Request: `id` must be a string or number (must not be null)",
        ));
    }

    let reply_id = match &id_result {
        Some(Ok(valid_id)) => valid_id.clone(),
        Some(Err(())) | None => Value::Null,
    };

    let valid_version = obj
        .get("jsonrpc")
        .and_then(Value::as_str)
        .is_some_and(|v| v == "2.0");
    if !valid_version {
        return Some(jsonrpc_error(
            reply_id,
            JSONRPC_INVALID_REQUEST,
            "Invalid Request: `jsonrpc` must be \"2.0\"",
        ));
    }

    let has_string_method = obj.get("method").is_some_and(Value::is_string);
    if !has_string_method {
        return Some(jsonrpc_error(
            reply_id,
            JSONRPC_INVALID_REQUEST,
            "Invalid Request: `method` must be a string",
        ));
    }

    let Some(Ok(id)) = id_result else {
        return None;
    };

    Some(jsonrpc_error(
        id,
        JSONRPC_INTERNAL_ERROR,
        "Batch response exceeds maximum aggregate size (32 MiB)",
    ))
}

/// MCP requires request IDs to be a JSON string or number (explicit `null`,
/// boolean, array, and object IDs are rejected with `-32600`).
fn validate_request_id(raw_id: &Value) -> Result<Value, ()> {
    match raw_id {
        Value::String(_) | Value::Number(_) => Ok(raw_id.clone()),
        Value::Null | Value::Bool(_) | Value::Array(_) | Value::Object(_) => Err(()),
    }
}

fn process_single_object(session: &Session, mut obj: Map<String, Value>) -> Option<Value> {
    let id_result = obj.remove("id").map(|raw| validate_request_id(&raw));

    if matches!(id_result, Some(Err(()))) {
        return Some(jsonrpc_error(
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
        return Some(jsonrpc_error(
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
        return Some(jsonrpc_error(
            reply_id_for_invalid,
            JSONRPC_INVALID_REQUEST,
            "Invalid Request: `method` must be a string",
        ));
    };

    // Notifications (omitted `"id"` key with valid `"jsonrpc": "2.0"` and string
    // `"method"`) NEVER emit a response frame, regardless of `params` or `method`.
    let Some(Ok(id)) = id_result else {
        return None;
    };

    let params = obj.remove("params");
    if let Some(ref p) = params
        && !matches!(p, Value::Object(_) | Value::Array(_) | Value::Null)
    {
        return Some(jsonrpc_error(
            id,
            JSONRPC_INVALID_REQUEST,
            "Invalid Request: `params` must be an object or array",
        ));
    }

    match method.as_str() {
        "initialize" => Some(handle_initialize(id, params)),
        "ping" => Some(handle_ping(id, params)),
        "tools/list" => Some(handle_tools_list(id, params)),
        "tools/call" => Some(handle_tools_call(session, id, params)),
        _ => Some(jsonrpc_error(
            id,
            JSONRPC_METHOD_NOT_FOUND,
            format!("Method not found: {method}"),
        )),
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

fn handle_tools_call(session: &Session, id: Value, params: Option<Value>) -> Value {
    let Some(Value::Object(mut map)) = params else {
        return jsonrpc_error(
            id,
            JSONRPC_INVALID_PARAMS,
            "Invalid params: `tools/call` requires a params object",
        );
    };

    let Some(Value::String(tool_name)) = map.remove("name") else {
        return jsonrpc_error(
            id,
            JSONRPC_INVALID_PARAMS,
            "Invalid params: `tools/call` requires string `name`",
        );
    };

    let arguments = match map.remove("arguments") {
        None | Some(Value::Null) => Value::Object(Map::new()),
        Some(obj @ Value::Object(_)) => obj,
        Some(_) => {
            return jsonrpc_error(
                id,
                JSONRPC_INVALID_PARAMS,
                "Invalid params: `arguments` must be a JSON object",
            );
        }
    };

    match dispatch_tool(session, &tool_name, arguments) {
        ToolCallOutcome::InvalidParams(msg) => jsonrpc_error(id, JSONRPC_INVALID_PARAMS, msg),
        ToolCallOutcome::DomainResult(Ok(structured)) => {
            let text = match serde_json::to_string(&structured) {
                Ok(s) => s,
                Err(e) => {
                    return jsonrpc_error(
                        id,
                        JSONRPC_INTERNAL_ERROR,
                        format!("failed serializing tool text content: {e}"),
                    );
                }
            };
            jsonrpc_result(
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
            )
        }
        ToolCallOutcome::DomainResult(Err(erek_err)) => {
            let diag = erek_err.into_diagnostic();
            let diag_val = match serde_json::to_value(&diag) {
                Ok(v) => v,
                Err(e) => {
                    return jsonrpc_error(
                        id,
                        JSONRPC_INTERNAL_ERROR,
                        format!("failed serializing diagnostic: {e}"),
                    );
                }
            };
            let text = match serde_json::to_string(&diag) {
                Ok(s) => s,
                Err(e) => {
                    return jsonrpc_error(
                        id,
                        JSONRPC_INTERNAL_ERROR,
                        format!("failed serializing diagnostic text: {e}"),
                    );
                }
            };
            jsonrpc_result(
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
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_aggregate_byte_cap_replaces_overflowing_and_subsequent_requests_preserving_ids() {
        let session = Session::new();
        // `tools/list` produces several KiB of schema JSON, whereas `ping` is ~40 bytes.
        // Set `max_batch_bytes = 256` so item 0 (`ping`) fits, item 1 (`tools/list`)
        // trips the byte cap, item 2 (notification) stays silent, and item 3 (`ping`)
        // is short-circuited without execution while preserving `"id": "req-3"`.
        let batch = vec![
            json!({ "jsonrpc": "2.0", "id": 1, "method": "ping" }),
            json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
            json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
            json!({ "jsonrpc": "2.0", "id": "req-3", "method": "ping" }),
        ];

        let out = process_batch_with_byte_cap(&session, batch, 256).expect("non-empty batch reply");
        let arr = out.as_array().expect("batch array");
        assert_eq!(arr.len(), 3, "notification must remain omitted");

        assert_eq!(arr[0]["id"], 1);
        assert_eq!(arr[0]["result"], json!({}));

        assert_eq!(arr[1]["id"], 2);
        assert_eq!(arr[1]["error"]["code"], JSONRPC_INTERNAL_ERROR);
        assert!(
            arr[1]["error"]["message"]
                .as_str()
                .unwrap()
                .contains("Batch response exceeds maximum aggregate size (32 MiB)")
        );

        assert_eq!(arr[2]["id"], "req-3");
        assert_eq!(arr[2]["error"]["code"], JSONRPC_INTERNAL_ERROR);
    }
}
