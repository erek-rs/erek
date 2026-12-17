//! MCP `tools/list` JSON Schema descriptors for all 10 `erek mcp` tools (`#148`).

use serde_json::{Value, json};

const U32_MAX_JSON: u64 = u32::MAX as u64;

fn snapshot_id_schema(desc: &str) -> Value {
    json!({
        "type": "integer",
        "minimum": 1,
        "description": desc
    })
}

fn u32_schema(desc: &str) -> Value {
    json!({
        "type": "integer",
        "minimum": 0,
        "maximum": U32_MAX_JSON,
        "description": desc
    })
}

fn module_index_schema(desc: &str) -> Value {
    u32_schema(desc)
}

fn func_ref_schema(desc: &str) -> Value {
    json!({
        "type": "object",
        "description": desc,
        "additionalProperties": false,
        "required": ["snapshot", "module", "index"],
        "properties": {
            "snapshot": snapshot_id_schema("Owning snapshot handle (NonZeroU64)."),
            "module": module_index_schema("Zero-based module index within the snapshot (u32)."),
            "index": u32_schema("Zero-based FuncId index within module (u32).")
        }
    })
}

fn inst_ref_schema(desc: &str) -> Value {
    json!({
        "type": "object",
        "description": desc,
        "additionalProperties": false,
        "required": ["func", "inst"],
        "properties": {
            "func": func_ref_schema("Enclosing function handle."),
            "inst": u32_schema("Zero-based pre-merge InstId index within module (u32).")
        }
    })
}

fn document_ref_schema(desc: &str) -> Value {
    json!({
        "type": "object",
        "description": desc,
        "additionalProperties": false,
        "required": ["snapshot", "module", "kind"],
        "properties": {
            "snapshot": snapshot_id_schema("Owning snapshot handle (NonZeroU64)."),
            "module": module_index_schema("Zero-based module index within the snapshot (u32)."),
            "kind": {
                "description": "Virtual document selector (`single_module` or `split_entry`).",
                "oneOf": [
                    {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["kind"],
                        "properties": {
                            "kind": { "type": "string", "const": "single_module" }
                        }
                    },
                    {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["kind", "entry_index"],
                        "properties": {
                            "kind": { "type": "string", "const": "split_entry" },
                            "entry_index": u32_schema("Zero-based index into PreparedDecompile::split_plan() (u32).")
                        }
                    }
                ]
            }
        }
    })
}

fn finding_ref_schema() -> Value {
    json!({
        "type": "object",
        "description": "Handle to one taint finding within a retained ScanId.",
        "additionalProperties": false,
        "required": ["scan", "index"],
        "properties": {
            "scan": { "type": "integer", "minimum": 1, "description": "Owning taint scan handle (NonZeroU64)." },
            "index": u32_schema("Zero-based finding index within scan (u32).")
        }
    })
}

fn selection_query_schema() -> Value {
    json!({
        "description": "5-way source/IR/bytecode coordinate query resolved against the full RenderedDocument prior to text slicing (`utf8_offset`, `utf16_line_col`, `function`, `instruction`, or `bytecode_pc`).",
        "oneOf": [
            {
                "type": "object",
                "additionalProperties": false,
                "required": ["kind", "byte_offset"],
                "properties": {
                    "kind": { "type": "string", "const": "utf8_offset" },
                    "byte_offset": u32_schema("UTF-8 byte offset in RenderedDocument::text (u32).")
                }
            },
            {
                "type": "object",
                "additionalProperties": false,
                "required": ["kind", "line", "utf16_col"],
                "properties": {
                    "kind": { "type": "string", "const": "utf16_line_col" },
                    "line": u32_schema("Zero-based line index (u32)."),
                    "utf16_col": u32_schema("Zero-based UTF-16 code-unit column offset (u32).")
                }
            },
            {
                "type": "object",
                "additionalProperties": false,
                "required": ["kind", "func"],
                "properties": {
                    "kind": { "type": "string", "const": "function" },
                    "func": func_ref_schema("Target function handle.")
                }
            },
            {
                "type": "object",
                "additionalProperties": false,
                "required": ["kind", "inst"],
                "properties": {
                    "kind": { "type": "string", "const": "instruction" },
                    "inst": inst_ref_schema("Target instruction handle.")
                }
            },
            {
                "type": "object",
                "additionalProperties": false,
                "required": ["kind", "func", "pc"],
                "properties": {
                    "kind": { "type": "string", "const": "bytecode_pc" },
                    "func": func_ref_schema("Target function handle."),
                    "pc": u32_schema("Method-relative bytecode offset (u32).")
                }
            }
        ]
    })
}

fn max_bytes_schema() -> Value {
    json!({
        "type": "integer",
        "minimum": 1,
        "description": "Compact UTF-8 JSON byte budget for `structuredContent` on this page (default 262144 = 256 KiB; clamped to [1024, 2097152]; at least 1 item / 1 UTF-8 codepoint is always emitted when remaining data exists to guarantee forward pagination progress even if a single item exceeds the remaining budget; note that MCP also echoes `structuredContent` as escaped JSON text in `content[0].text`)."
    })
}

/// Construct the MCP `tools/list` response payload containing all 10 `erek_*` tools.
#[must_use]
pub(crate) fn tools_list_result() -> Value {
    json!({
        "tools": [
            {
                "name": "erek_open",
                "description": "Open a bare .abc/.hbc file or multi-module container (.hap/.hsp/.app/.hqf/.apk/.aab/.ipa) into an immutable bounded-memory snapshot, eagerly releasing raw bytecode buffers and returning a paginated module summary.",
                "inputSchema": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["path"],
                    "properties": {
                        "path": { "type": "string", "description": "Filesystem path to the .abc, .hbc, or mobile archive container." },
                        "module": { "type": "string", "description": "Optional single-module name filter inside a multi-module container." },
                        "forensic": { "type": "boolean", "description": "Optional forensic recovery override (`null`/omitted inherits session default)." },
                        "capture_bytecode_spans": { "type": "boolean", "description": "Capture InstId -> BytecodeSpan provenance (`true` by default)." },
                        "display_name_cache_path": { "type": "string", "description": "Optional OpenHarmony arkguard nameCache.json path attached as an initial zero-relift display overlay." },
                        "module_offset": { "type": "integer", "minimum": 0, "default": 0, "description": "Zero-based module offset for paginating `modules`." },
                        "module_limit": { "type": "integer", "minimum": 1, "description": "Maximum module summaries to return (default 200, max 2000, must be >= 1)." },
                        "max_bytes": max_bytes_schema()
                    }
                }
            },
            {
                "name": "erek_session",
                "description": "Inspect session memory/snapshot/job status, fetch a snapshot summary, attach or clear a zero-relift display NameCache, derive a semantically restored snapshot, close a snapshot, or evict a retained taint scan.",
                "inputSchema": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["action"],
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": [
                                "status",
                                "snapshot_summary",
                                "close_snapshot",
                                "set_display_name_cache",
                                "derive_restored_snapshot",
                                "evict_scan"
                            ]
                        },
                        "snapshot": snapshot_id_schema("Target snapshot handle (required for snapshot actions)."),
                        "scan": { "type": "integer", "minimum": 1, "description": "Target taint scan handle (required for `evict_scan`)." },
                        "name_cache_path": { "type": "string", "description": "Filesystem path to OpenHarmony nameCache.json (`Some` loads & attaches on `set_display_name_cache`, `None`/omitted clears; required on `derive_restored_snapshot`)." },
                        "offset": { "type": "integer", "minimum": 0, "default": 0, "description": "Zero-based pagination offset over snapshots (on `status`) or modules (on snapshot summary actions)." },
                        "scan_offset": { "type": "integer", "minimum": 0, "default": 0, "description": "Zero-based pagination offset over `scans` in `status`." },
                        "job_offset": { "type": "integer", "minimum": 0, "default": 0, "description": "Zero-based pagination offset over `jobs` in `status`." },
                        "limit": { "type": "integer", "minimum": 1, "description": "Maximum items to return per list (default 200, max 2000, must be >= 1)." },
                        "max_bytes": max_bytes_schema()
                    }
                }
            },
            {
                "name": "erek_tree",
                "description": "Navigate the virtual `--split-modules` file tree, IR classes, and functions of one or all modules in a snapshot with bounded item and byte pagination.",
                "inputSchema": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["snapshot"],
                    "properties": {
                        "snapshot": snapshot_id_schema("Target snapshot handle."),
                        "module": module_index_schema("Optional zero-based module index filter (omitted returns all modules)."),
                        "section": {
                            "type": "string",
                            "enum": ["all", "split_files", "classes", "functions"],
                            "default": "all"
                        },
                        "offset": { "type": "integer", "minimum": 0, "default": 0 },
                        "class_fn_offset": { "type": "integer", "minimum": 0, "default": 0, "description": "Zero-based function offset within `classes[offset]` when resuming a split large class under `section: \"classes\"`." },
                        "module_header_offset": { "type": "integer", "minimum": 0, "default": 0, "description": "Zero-based offset into `modules` headers when a container carries hundreds of modules." },
                        "limit": { "type": "integer", "minimum": 1, "description": "Maximum items to return (default 200, max 2000, must be >= 1)." },
                        "max_bytes": max_bytes_schema()
                    }
                }
            },
            {
                "name": "erek_search",
                "description": "Search functions, classes, `--split-modules` paths, ES imports/exports, and constant-pool strings across a snapshot with UTF-8 char-bounded previews on large string literals.",
                "inputSchema": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["snapshot", "pattern"],
                    "properties": {
                        "snapshot": snapshot_id_schema("Target snapshot handle."),
                        "pattern": { "type": "string", "description": "Search needle." },
                        "mode": {
                            "type": "string",
                            "enum": ["case_insensitive_substring", "substring", "exact"],
                            "default": "case_insensitive_substring"
                        },
                        "module": module_index_schema("Optional single-module index filter."),
                        "domains": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": ["functions", "classes", "split_files", "strings", "imports_exports"]
                            },
                            "description": "Domains to search (empty/omitted searches all domains)."
                        },
                        "offset": { "type": "integer", "minimum": 0, "default": 0 },
                        "limit": { "type": "integer", "minimum": 1, "description": "Maximum search hits per page (default 200, max 2000, must be >= 1)." },
                        "max_bytes": max_bytes_schema()
                    }
                }
            },
            {
                "name": "erek_decompile",
                "description": "Decompile either a virtual `document` (whole-module or `--split-modules` file) or a single `func` to JS/TS/ArkTS with optional 5-way `selection` resolution, unified `max_bytes` UTF-8 char-safe `(byte_offset, max_bytes)` text window pagination, and `(anchor_offset, anchor_limit)` 3-way anchor pagination.",
                "inputSchema": {
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "document": document_ref_schema("Target virtual document handle (mutually exclusive with `func`)."),
                        "func": func_ref_schema("Target function handle (mutually exclusive with `document`)."),
                        "ts": { "type": "boolean", "description": "Emit TypeScript type annotations when available (`false` by default)." },
                        "line_anchors": { "type": "boolean", "description": "Emit `// line N` comments (`false` by default)." },
                        "call_entry": { "type": "boolean", "description": "Append `func_main_0.call(this);` entry invocation (`false` by default)." },
                        "arkui": { "type": "boolean", "description": "Enable OpenHarmony ArkUI `@Component struct` sugar on `.abc` modules (`false` by default)." },
                        "guard_comments": { "type": "boolean", "description": "Emit `/* elided ... */` guard comments (`false` by default)." },
                        "capture_anchors": { "type": "boolean", "description": "Capture 3-way source/IR/bytecode anchors (`true` by default)." },
                        "use_display_overlay": { "type": "boolean", "description": "Apply active zero-relift display NameCache (`true` by default)." },
                        "selection": selection_query_schema(),
                        "byte_offset": { "type": "integer", "minimum": 0, "default": 0, "description": "UTF-8 start byte offset for `text_slice` window." },
                        "max_bytes": max_bytes_schema(),
                        "anchor_offset": { "type": "integer", "minimum": 0, "default": 0, "description": "Zero-based start index into `anchors`." },
                        "anchor_limit": { "type": "integer", "minimum": 0, "description": "Maximum anchors to return (default 500, max 5000; pass 0 to omit `anchors` while keeping `primary_anchor` on `selection`)." }
                    }
                }
            },
            {
                "name": "erek_inspect_ir",
                "description": "Inspect structured SSA IR basic blocks, instructions, source locations, and bytecode PC spans of a function with bounded block and instruction pagination.",
                "inputSchema": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["func"],
                    "properties": {
                        "func": func_ref_schema("Target function handle."),
                        "block_offset": { "type": "integer", "minimum": 0, "default": 0 },
                        "block_limit": { "type": "integer", "minimum": 1, "description": "Maximum basic blocks per page (default 64, max 512, must be >= 1)." },
                        "inst_offset": { "type": "integer", "minimum": 0, "default": 0, "description": "Zero-based instruction offset within `blocks[block_offset]` when resuming a split large block." },
                        "inst_limit": { "type": "integer", "minimum": 1, "description": "Maximum instructions across this page (default 2000, max 10000, must be >= 1)." },
                        "max_bytes": max_bytes_schema()
                    }
                }
            },
            {
                "name": "erek_xrefs",
                "description": "Query pre-indexed `O(deg)` incoming callers, constant/method-table `MethodRef` sites, and outgoing callees of a target function with bounded pagination.",
                "inputSchema": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["func"],
                    "properties": {
                        "func": func_ref_schema("Target function handle."),
                        "direction": {
                            "type": "string",
                            "enum": ["all", "callers", "method_refs", "callees"],
                            "default": "all"
                        },
                        "offset": { "type": "integer", "minimum": 0, "default": 0 },
                        "limit": { "type": "integer", "minimum": 1, "description": "Maximum xref sites per page (default 200, max 2000, must be >= 1)." },
                        "max_bytes": max_bytes_schema()
                    }
                }
            },
            {
                "name": "erek_taint_scan",
                "description": "Run synchronous (`async_job = false`) or background asynchronous (`async_job = true`) interprocedural IFDS taint analysis over a single module or whole linked/hybrid snapshot.",
                "inputSchema": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["snapshot"],
                    "properties": {
                        "snapshot": snapshot_id_schema("Target snapshot handle."),
                        "module": module_index_schema("Optional single-module index (omitted links all modules including hybrid RNOH .abc + .hbc bridges)."),
                        "preset": { "type": "string", "enum": ["ohos", "rn", "rnoh"], "description": "Built-in platform taint rule preset." },
                        "config_toml": { "type": "string", "description": "Inline `taint.toml` configuration text (mutually exclusive with `config_path`)." },
                        "config_path": { "type": "string", "description": "Filesystem path to a `taint.toml` file (mutually exclusive with `config_toml`)." },
                        "alias_rung": { "type": "integer", "minimum": 0, "maximum": 2, "description": "Override alias rung (`0` = def-chain, `1` = demand alias, `2` = k=1 PTA)." },
                        "pta_budget": { "type": "integer", "minimum": 1, "description": "Override PTA solver step budget (must be >= 1; requires effective `alias_rung == 2`)." },
                        "ifds_budget": { "type": "integer", "minimum": 1, "description": "Override IFDS solver step budget (must be >= 1)." },
                        "use_display_overlay": { "type": "boolean", "description": "Symbolicate findings with active display NameCache (`true` by default)." },
                        "async_job": { "type": "boolean", "default": false, "description": "When `true`, launches a cancellable background job and returns `JobStatus` immediately." },
                        "finding_limit": { "type": "integer", "minimum": 1, "description": "Initial findings page cap for synchronous scans (default 100, max 2000, must be >= 1)." },
                        "max_bytes": max_bytes_schema()
                    }
                }
            },
            {
                "name": "erek_job",
                "description": "Poll status, request cooperative cancellation, wait (optionally bounded by `timeout_ms`), evict a finished job, or paginate retained taint findings by `scan` or completed `job`.",
                "inputSchema": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["action"],
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["status", "cancel", "wait", "evict", "findings"]
                        },
                        "job": { "type": "integer", "minimum": 1, "description": "Target background job handle (NonZeroU64)." },
                        "scan": { "type": "integer", "minimum": 1, "description": "Target retained scan handle for `findings` (optional when a completed `job` is supplied)." },
                        "timeout_ms": { "type": "integer", "minimum": 0, "description": "Optional timeout in milliseconds for `action: \"wait\"` (`timed_out: true` with `status: \"running\"` if still running when elapsed; omitting `timeout_ms` blocks the serial stdio loop until the job finishes)." },
                        "offset": { "type": "integer", "minimum": 0, "default": 0 },
                        "limit": { "type": "integer", "minimum": 1, "description": "Maximum findings per page for `findings` (default 100, max 2000, must be >= 1)." },
                        "max_bytes": max_bytes_schema()
                    }
                }
            },
            {
                "name": "erek_taint_trace",
                "description": "Fetch the seed-to-sink IFDS propagation trace of a `FindingRef` with bounded step and byte pagination over `path`.",
                "inputSchema": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["finding"],
                    "properties": {
                        "finding": finding_ref_schema(),
                        "step_offset": { "type": "integer", "minimum": 0, "default": 0 },
                        "step_limit": { "type": "integer", "minimum": 1, "description": "Maximum propagation steps per page (default 200, max 2000, must be >= 1)." },
                        "max_bytes": max_bytes_schema()
                    }
                }
            }
        ]
    })
}
