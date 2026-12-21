//! Typed argument parsing, execution, and bounded-item + bounded-byte
//! pagination for all 10 `erek mcp` tools (`#148`).

use std::num::NonZeroUsize;
use std::path::Path;
use std::time::Duration;

use erek::ErekError;
use erek::error::{ErrorCode, ErrorStage};
use erek::lift::RecoveryPolicy;
use erek::session::{
    ClassSummary, DialectTag, DocumentRef, FindingRef, FuncRef, FunctionSummary, InstIrView, JobId,
    JobStatus, MemorySnapshot, ModuleIndex, ModuleSummary, OpenOptions, ScanId, ScopedAnchor,
    ScopedSeed, ScopedTaintStep, SearchDomain, SearchHit, SearchHitKind, SearchMatchMode,
    SearchQuery, SelectionQuery, Session, SessionDecompileOptions, SnapshotId, SnapshotSummary,
    SplitEntrySummary, TaintFindingSummary, TaintScanRequest, TaintScanSummary, XrefSite,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::pagination::{
    DEFAULT_ANCHOR_LIMIT, DEFAULT_BLOCK_LIMIT, DEFAULT_FINDING_LIMIT, DEFAULT_INST_LIMIT,
    DEFAULT_PAGE_LIMIT, MAX_ANCHOR_LIMIT, MAX_BLOCK_LIMIT, MAX_FINDING_LIMIT, MAX_INST_LIMIT,
    MAX_PAGE_LIMIT, MAX_STRING_PREVIEW_BYTES, bound_string_preview, clamp_limit, clamp_max_bytes,
    clamp_nonzero_limit, json_byte_len, pack_prefix_strict_budget, paginate_slice,
    slice_utf8_window_json_bounded,
};

/// Upper bound on hits fetched from `Session::search` per call (`+ 1` probe
/// detects whether additional matches exist past `MAX_SEARCH_SCAN_HITS`).
const MAX_SEARCH_SCAN_HITS: usize = 50_000;
const MIN_SEARCH_SCAN_HITS: usize = 10_000;

/// Maximum inline module previews retained per snapshot row inside
/// `erek_session` `action: "status"`.
const STATUS_SNAPSHOT_MODULE_PREVIEW_LIMIT: usize = 8;

/// Newly minted session handle produced by a successful mutating MCP tool call,
/// tracked so batch execution can automatically release the resource if the
/// serialized response itself overflows the remaining batch byte budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AllocatedHandle {
    Snapshot(SnapshotId),
    Scan(ScanId),
    Job(JobId),
}

impl AllocatedHandle {
    /// Release this newly minted handle from `session` so an unreturned batch
    /// response never leaks an orphaned snapshot, scan, or background job
    /// (including any `ScanId` produced by `Job(id)` when
    /// `max_retained_terminal_jobs == 0` has already pruned `id`).
    pub(crate) fn rollback(self, session: &Session) {
        match self {
            Self::Snapshot(id) => {
                let _ = session.close_snapshot(id);
            }
            Self::Scan(id) => {
                let _ = session.evict_scan(id);
            }
            Self::Job(id) => session.abort_and_evict_job(id),
        }
    }
}

/// Successful MCP tool output paired with any newly minted session handle.
pub(crate) struct ToolSuccess {
    pub(crate) structured: Value,
    pub(crate) allocated: Option<AllocatedHandle>,
}

impl ToolSuccess {
    pub(crate) const fn pure(structured: Value) -> Self {
        Self {
            structured,
            allocated: None,
        }
    }
}

/// Outcome of dispatching a `tools/call` invocation.
pub(crate) enum ToolCallOutcome {
    /// Unknown tool name or schema/deserialization mismatch -> JSON-RPC `-32602`.
    InvalidParams(String),
    /// Valid tool invocation producing either `Ok(ToolSuccess)` or a
    /// structured domain `Err(ErekError)` (`isError: true`).
    DomainResult(Result<ToolSuccess, ErekError>),
}

fn serialize_tool_value<T: Serialize>(val: &T) -> Result<Value, ErekError> {
    serde_json::to_value(val).map_err(|e| {
        ErekError::new(
            ErrorStage::Session,
            ErrorCode::Internal,
            format!("failed serializing MCP tool result: {e}"),
        )
    })
}

fn serialize_allocated_tool_value<T: Serialize>(
    session: &Session,
    val: &T,
    allocated: AllocatedHandle,
) -> Result<ToolSuccess, ErekError> {
    match serialize_tool_value(val) {
        Ok(structured) => Ok(ToolSuccess {
            structured,
            allocated: Some(allocated),
        }),
        Err(err) => {
            allocated.rollback(session);
            Err(err)
        }
    }
}

fn invalid_arg(msg: impl Into<String>) -> ErekError {
    ErekError::new(ErrorStage::Config, ErrorCode::InvalidArgument, msg)
}

/// Dispatch one of the 10 registered MCP tools against `session`.
pub(crate) fn dispatch_tool(
    session: &Session,
    tool_name: &str,
    arguments: Value,
) -> ToolCallOutcome {
    match tool_name {
        "erek_open" => match serde_json::from_value::<OpenArgs>(arguments) {
            Ok(args) => ToolCallOutcome::DomainResult(handle_open(session, args)),
            Err(e) => {
                ToolCallOutcome::InvalidParams(format!("invalid arguments for erek_open: {e}"))
            }
        },
        "erek_session" => match serde_json::from_value::<SessionArgs>(arguments) {
            Ok(args) => ToolCallOutcome::DomainResult(handle_session(session, args)),
            Err(e) => {
                ToolCallOutcome::InvalidParams(format!("invalid arguments for erek_session: {e}"))
            }
        },
        "erek_tree" => match serde_json::from_value::<TreeArgs>(arguments) {
            Ok(args) => {
                ToolCallOutcome::DomainResult(handle_tree(session, args).map(ToolSuccess::pure))
            }
            Err(e) => {
                ToolCallOutcome::InvalidParams(format!("invalid arguments for erek_tree: {e}"))
            }
        },
        "erek_search" => match serde_json::from_value::<SearchArgs>(arguments) {
            Ok(args) => {
                ToolCallOutcome::DomainResult(handle_search(session, args).map(ToolSuccess::pure))
            }
            Err(e) => {
                ToolCallOutcome::InvalidParams(format!("invalid arguments for erek_search: {e}"))
            }
        },
        "erek_decompile" => match serde_json::from_value::<DecompileToolArgs>(arguments) {
            Ok(args) => ToolCallOutcome::DomainResult(
                handle_decompile(session, args).map(ToolSuccess::pure),
            ),
            Err(e) => {
                ToolCallOutcome::InvalidParams(format!("invalid arguments for erek_decompile: {e}"))
            }
        },
        "erek_inspect_ir" => match serde_json::from_value::<InspectIrArgs>(arguments) {
            Ok(args) => ToolCallOutcome::DomainResult(
                handle_inspect_ir(session, args).map(ToolSuccess::pure),
            ),
            Err(e) => ToolCallOutcome::InvalidParams(format!(
                "invalid arguments for erek_inspect_ir: {e}"
            )),
        },
        "erek_xrefs" => match serde_json::from_value::<XrefsArgs>(arguments) {
            Ok(args) => {
                ToolCallOutcome::DomainResult(handle_xrefs(session, args).map(ToolSuccess::pure))
            }
            Err(e) => {
                ToolCallOutcome::InvalidParams(format!("invalid arguments for erek_xrefs: {e}"))
            }
        },
        "erek_taint_scan" => match serde_json::from_value::<TaintScanArgs>(arguments) {
            Ok(args) => ToolCallOutcome::DomainResult(handle_taint_scan(session, args)),
            Err(e) => ToolCallOutcome::InvalidParams(format!(
                "invalid arguments for erek_taint_scan: {e}"
            )),
        },
        "erek_job" => match serde_json::from_value::<JobArgs>(arguments) {
            Ok(args) => {
                ToolCallOutcome::DomainResult(handle_job(session, args).map(ToolSuccess::pure))
            }
            Err(e) => {
                ToolCallOutcome::InvalidParams(format!("invalid arguments for erek_job: {e}"))
            }
        },
        "erek_taint_trace" => match serde_json::from_value::<TaintTraceArgs>(arguments) {
            Ok(args) => ToolCallOutcome::DomainResult(
                handle_taint_trace(session, args).map(ToolSuccess::pure),
            ),
            Err(e) => ToolCallOutcome::InvalidParams(format!(
                "invalid arguments for erek_taint_trace: {e}"
            )),
        },
        other => ToolCallOutcome::InvalidParams(format!("unknown MCP tool {other:?}")),
    }
}

// ── 1. erek_open ──────────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct OpenArgs {
    path: String,
    module: Option<String>,
    forensic: Option<bool>,
    capture_bytecode_spans: Option<bool>,
    display_name_cache_path: Option<String>,
    #[serde(default)]
    module_offset: usize,
    module_limit: Option<NonZeroUsize>,
    max_bytes: Option<usize>,
}

#[derive(Debug, Serialize)]
struct PaginatedSnapshotResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    action: Option<&'static str>,
    snapshot: SnapshotId,
    #[serde(skip_serializing_if = "Option::is_none")]
    parent_snapshot: Option<SnapshotId>,
    source_name: String,
    semantic_restored: bool,
    display_overlay_epoch: u64,
    has_display_overlay: bool,
    approx_heap_bytes: u64,
    modules: Vec<ModuleSummary>,
    module_offset: usize,
    total_modules: usize,
    next_module_offset: Option<usize>,
    truncated: bool,
}

fn build_paginated_snapshot_response(
    action: Option<&'static str>,
    summary: SnapshotSummary,
    module_offset: usize,
    module_limit: Option<NonZeroUsize>,
    max_bytes: Option<usize>,
) -> PaginatedSnapshotResponse {
    let max_b = clamp_max_bytes(max_bytes);
    let limit = clamp_nonzero_limit(module_limit, DEFAULT_PAGE_LIMIT, MAX_PAGE_LIMIT);
    let total_modules = summary.modules.len();
    let all_modules = summary.modules;

    let shell = PaginatedSnapshotResponse {
        action,
        snapshot: summary.snapshot,
        parent_snapshot: summary.parent_snapshot,
        source_name: summary.source_name,
        semantic_restored: summary.semantic_restored,
        display_overlay_epoch: summary.display_overlay_epoch,
        has_display_overlay: summary.has_display_overlay,
        approx_heap_bytes: summary.approx_heap_bytes,
        modules: Vec::new(),
        module_offset,
        total_modules,
        next_module_offset: Some(total_modules),
        truncated: false,
    };
    let overhead = json_byte_len(&shell).saturating_add(32);
    let item_budget = max_b.saturating_sub(overhead);
    let page = paginate_slice(&all_modules, module_offset, limit, item_budget);

    PaginatedSnapshotResponse {
        modules: page.items,
        module_offset: page.offset,
        total_modules: page.total,
        next_module_offset: page.next_offset,
        truncated: page.truncated,
        ..shell
    }
}

fn handle_open(session: &Session, args: OpenArgs) -> Result<ToolSuccess, ErekError> {
    let display_name_cache = match args.display_name_cache_path.as_deref() {
        Some(p) => Some(session.load_name_cache(Path::new(p))?),
        None => None,
    };
    let opts = OpenOptions {
        module: args.module,
        recovery: args.forensic.map(RecoveryPolicy::from_forensic),
        capture_bytecode_spans: args.capture_bytecode_spans,
        display_name_cache,
    };
    let summary = session.open_path(Path::new(&args.path), opts)?;
    let allocated = AllocatedHandle::Snapshot(summary.snapshot);
    let resp = build_paginated_snapshot_response(
        None,
        summary,
        args.module_offset,
        args.module_limit,
        args.max_bytes,
    );
    serialize_allocated_tool_value(session, &resp, allocated)
}

// ── 2. erek_session ───────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum SessionAction {
    Status,
    SnapshotSummary,
    CloseSnapshot,
    SetDisplayNameCache,
    DeriveRestoredSnapshot,
    EvictScan,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SessionArgs {
    action: SessionAction,
    snapshot: Option<SnapshotId>,
    scan: Option<ScanId>,
    name_cache_path: Option<String>,
    #[serde(default)]
    offset: usize,
    #[serde(default)]
    scan_offset: usize,
    #[serde(default)]
    job_offset: usize,
    limit: Option<NonZeroUsize>,
    max_bytes: Option<usize>,
}

#[derive(Clone, Debug, Serialize)]
struct StatusSnapshotSummary {
    snapshot: SnapshotId,
    #[serde(skip_serializing_if = "Option::is_none")]
    parent_snapshot: Option<SnapshotId>,
    source_name: String,
    semantic_restored: bool,
    display_overlay_epoch: u64,
    has_display_overlay: bool,
    approx_heap_bytes: u64,
    module_count: usize,
    modules: Vec<ModuleSummary>,
    modules_truncated: bool,
}

#[derive(Debug, Serialize)]
struct SessionStatusResponse {
    action: &'static str,
    memory: MemorySnapshot,
    live_snapshots: usize,
    live_scans: usize,
    running_jobs: usize,
    total_jobs: usize,
    snapshots: Vec<StatusSnapshotSummary>,
    offset: usize,
    total_snapshots: usize,
    next_offset: Option<usize>,
    scans: Vec<ScanId>,
    scan_offset: usize,
    total_scans: usize,
    next_scan_offset: Option<usize>,
    jobs: Vec<JobStatus>,
    job_offset: usize,
    next_job_offset: Option<usize>,
    truncated: bool,
}

#[derive(Debug, Serialize)]
struct CloseSnapshotResponse {
    action: &'static str,
    snapshot: SnapshotId,
    closed: bool,
    memory: MemorySnapshot,
    truncated: bool,
}

#[derive(Debug, Serialize)]
struct EvictScanResponse {
    action: &'static str,
    scan: ScanId,
    evicted: bool,
    memory: MemorySnapshot,
    truncated: bool,
}

fn compact_status_snapshot(summary: SnapshotSummary, mod_byte_cap: usize) -> StatusSnapshotSummary {
    let module_count = summary.modules.len();
    let (modules, modules_truncated) = pack_prefix_strict_budget(
        &summary.modules,
        STATUS_SNAPSHOT_MODULE_PREVIEW_LIMIT,
        mod_byte_cap,
    );
    StatusSnapshotSummary {
        snapshot: summary.snapshot,
        parent_snapshot: summary.parent_snapshot,
        source_name: summary.source_name,
        semantic_restored: summary.semantic_restored,
        display_overlay_epoch: summary.display_overlay_epoch,
        has_display_overlay: summary.has_display_overlay,
        approx_heap_bytes: summary.approx_heap_bytes,
        module_count,
        modules,
        modules_truncated,
    }
}

fn handle_session(session: &Session, args: SessionArgs) -> Result<ToolSuccess, ErekError> {
    match args.action {
        SessionAction::Status => {
            let max_b = clamp_max_bytes(args.max_bytes);
            let limit = clamp_nonzero_limit(args.limit, DEFAULT_PAGE_LIMIT, MAX_PAGE_LIMIT);
            let st = session.status();

            let total_snapshots = st.snapshots.len();
            let total_scans = st.scans.len();
            let per_snap_mod_cap = (max_b / 8).max(256);
            let compact_snapshots: Vec<StatusSnapshotSummary> = st
                .snapshots
                .into_iter()
                .map(|s| compact_status_snapshot(s, per_snap_mod_cap))
                .collect();
            let all_scans = st.scans;
            let all_jobs = st.jobs;

            let mut resp = SessionStatusResponse {
                action: "status",
                memory: st.memory,
                live_snapshots: st.live_snapshots,
                live_scans: st.live_scans,
                running_jobs: st.running_jobs,
                total_jobs: st.total_jobs,
                snapshots: Vec::new(),
                offset: args.offset.min(total_snapshots),
                total_snapshots,
                next_offset: Some(total_snapshots),
                scans: Vec::new(),
                scan_offset: args.scan_offset.min(total_scans),
                total_scans,
                next_scan_offset: Some(total_scans),
                jobs: Vec::new(),
                job_offset: args.job_offset.min(st.total_jobs),
                next_job_offset: Some(st.total_jobs),
                truncated: false,
            };

            let overhead = json_byte_len(&resp).saturating_add(48);
            let mut rem = max_b.saturating_sub(overhead);

            let scan_page = paginate_slice(&all_scans, args.scan_offset, limit, rem / 6);
            rem = rem.saturating_sub(json_byte_len(&scan_page.items));

            let job_page = paginate_slice(&all_jobs, args.job_offset, limit, rem / 3);
            rem = rem.saturating_sub(json_byte_len(&job_page.items));

            let snap_page = paginate_slice(&compact_snapshots, args.offset, limit, rem);
            let any_snap_mods_truncated = snap_page.items.iter().any(|s| s.modules_truncated);

            resp.scans = scan_page.items;
            resp.scan_offset = scan_page.offset;
            resp.next_scan_offset = scan_page.next_offset;

            resp.jobs = job_page.items;
            resp.job_offset = job_page.offset;
            resp.next_job_offset = job_page.next_offset;

            resp.snapshots = snap_page.items;
            resp.offset = snap_page.offset;
            resp.next_offset = snap_page.next_offset;

            resp.truncated = snap_page.truncated
                || scan_page.truncated
                || job_page.truncated
                || any_snap_mods_truncated;
            serialize_tool_value(&resp).map(ToolSuccess::pure)
        }
        SessionAction::SnapshotSummary => {
            let snap_id = args.snapshot.ok_or_else(|| {
                invalid_arg("erek_session `snapshot_summary` requires `snapshot`")
            })?;
            let summary = session.snapshot_summary(snap_id)?;
            let resp = build_paginated_snapshot_response(
                Some("snapshot_summary"),
                summary,
                args.offset,
                args.limit,
                args.max_bytes,
            );
            serialize_tool_value(&resp).map(ToolSuccess::pure)
        }
        SessionAction::CloseSnapshot => {
            let snap_id = args
                .snapshot
                .ok_or_else(|| invalid_arg("erek_session `close_snapshot` requires `snapshot`"))?;
            session.close_snapshot(snap_id)?;
            let resp = CloseSnapshotResponse {
                action: "close_snapshot",
                snapshot: snap_id,
                closed: true,
                memory: session.admission().snapshot(),
                truncated: false,
            };
            serialize_tool_value(&resp).map(ToolSuccess::pure)
        }
        SessionAction::SetDisplayNameCache => {
            let snap_id = args.snapshot.ok_or_else(|| {
                invalid_arg("erek_session `set_display_name_cache` requires `snapshot`")
            })?;
            let nc = match args.name_cache_path.as_deref() {
                Some(p) => Some(session.load_name_cache(Path::new(p))?),
                None => None,
            };
            let summary = session.set_display_name_cache(snap_id, nc)?;
            let resp = build_paginated_snapshot_response(
                Some("set_display_name_cache"),
                summary,
                args.offset,
                args.limit,
                args.max_bytes,
            );
            serialize_tool_value(&resp).map(ToolSuccess::pure)
        }
        SessionAction::DeriveRestoredSnapshot => {
            let snap_id = args.snapshot.ok_or_else(|| {
                invalid_arg("erek_session `derive_restored_snapshot` requires `snapshot`")
            })?;
            let path = args.name_cache_path.as_deref().ok_or_else(|| {
                invalid_arg("erek_session `derive_restored_snapshot` requires `name_cache_path`")
            })?;
            let nc = session.load_name_cache(Path::new(path))?;
            let summary = session.derive_restored_snapshot(snap_id, &nc)?;
            let allocated = AllocatedHandle::Snapshot(summary.snapshot);
            let resp = build_paginated_snapshot_response(
                Some("derive_restored_snapshot"),
                summary,
                args.offset,
                args.limit,
                args.max_bytes,
            );
            serialize_allocated_tool_value(session, &resp, allocated)
        }
        SessionAction::EvictScan => {
            let scan_id = args
                .scan
                .ok_or_else(|| invalid_arg("erek_session `evict_scan` requires `scan`"))?;
            session.evict_scan(scan_id)?;
            let resp = EvictScanResponse {
                action: "evict_scan",
                scan: scan_id,
                evicted: true,
                memory: session.admission().snapshot(),
                truncated: false,
            };
            serialize_tool_value(&resp).map(ToolSuccess::pure)
        }
    }
}

// ── 3. erek_tree ──────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum TreeSection {
    #[default]
    All,
    SplitFiles,
    Classes,
    Functions,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TreeArgs {
    snapshot: SnapshotId,
    module: Option<ModuleIndex>,
    #[serde(default)]
    section: TreeSection,
    #[serde(default)]
    offset: usize,
    #[serde(default)]
    class_fn_offset: usize,
    #[serde(default)]
    module_header_offset: usize,
    limit: Option<NonZeroUsize>,
    max_bytes: Option<usize>,
}

#[derive(Clone, Debug, Serialize)]
struct TreeModuleHeader {
    module: ModuleIndex,
    name: String,
    overlay_epoch: u64,
    single_document: DocumentRef,
    split_file_count: usize,
    class_count: usize,
    function_count: usize,
}

#[derive(Clone, Debug, Serialize)]
struct TreeClassSummary {
    module: ModuleIndex,
    class_index: u32,
    name: String,
    descriptor: String,
    is_external: bool,
    function_count: usize,
    functions: Vec<FunctionSummary>,
    functions_truncated: bool,
}

#[derive(Debug, Serialize)]
struct TreeResponse {
    snapshot: SnapshotId,
    section: TreeSection,
    modules: Vec<TreeModuleHeader>,
    module_header_offset: usize,
    total_modules: usize,
    next_module_header_offset: Option<usize>,
    split_files: Vec<SplitEntrySummary>,
    classes: Vec<TreeClassSummary>,
    functions: Vec<FunctionSummary>,
    offset: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    class_fn_offset: Option<usize>,
    total_split_files: usize,
    total_classes: usize,
    total_functions: usize,
    total_items: usize,
    next_offset: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    next_class_fn_offset: Option<usize>,
    truncated: bool,
}

fn compact_class_summary(cls: &ClassSummary) -> TreeClassSummary {
    TreeClassSummary {
        module: cls.module,
        class_index: cls.class_index,
        name: cls.name.clone(),
        descriptor: cls.descriptor.clone(),
        is_external: cls.is_external,
        function_count: cls.functions.len(),
        functions: Vec::new(),
        functions_truncated: false,
    }
}

fn bound_class_summary_from(
    cls: &ClassSummary,
    fn_offset: usize,
    fn_limit: usize,
    max_class_bytes: usize,
) -> (TreeClassSummary, Option<usize>) {
    let shell = compact_class_summary(cls);
    if cls.functions.is_empty() || fn_offset >= cls.functions.len() {
        return (shell, None);
    }
    let shell_bytes = json_byte_len(&shell);
    let fn_budget = max_class_bytes.saturating_sub(shell_bytes);
    let fn_page = paginate_slice(&cls.functions, fn_offset, fn_limit, fn_budget);
    let next_fn = fn_page.next_offset;
    let item = TreeClassSummary {
        functions: fn_page.items,
        functions_truncated: fn_page.truncated,
        ..shell
    };
    (item, next_fn)
}

fn handle_tree(session: &Session, args: TreeArgs) -> Result<Value, ErekError> {
    let max_b = clamp_max_bytes(args.max_bytes);
    let limit = clamp_nonzero_limit(args.limit, DEFAULT_PAGE_LIMIT, MAX_PAGE_LIMIT);
    let trees = session.module_trees(args.snapshot, args.module)?;

    let mut module_headers = Vec::with_capacity(trees.len());
    let mut all_split_files = Vec::new();
    let mut all_classes = Vec::new();
    let mut all_functions = Vec::new();

    for t in trees {
        let fn_count: usize = t.classes.iter().map(|c| c.functions.len()).sum();
        module_headers.push(TreeModuleHeader {
            module: t.module,
            name: t.name,
            overlay_epoch: t.overlay_epoch,
            single_document: t.single_document,
            split_file_count: t.split_files.len(),
            class_count: t.classes.len(),
            function_count: fn_count,
        });
        all_split_files.extend(t.split_files);
        for c in t.classes {
            all_functions.extend(c.functions.iter().cloned());
            all_classes.push(c);
        }
    }

    let total_split_files = all_split_files.len();
    let total_classes = all_classes.len();
    let total_functions = all_functions.len();
    let total_items = match args.section {
        TreeSection::SplitFiles => total_split_files,
        TreeSection::Classes => total_classes,
        TreeSection::Functions => total_functions,
        TreeSection::All => total_split_files
            .saturating_add(total_classes)
            .saturating_add(total_functions),
    };

    let header_page = paginate_slice(&module_headers, args.module_header_offset, limit, max_b / 4);
    let headers_truncated = header_page.truncated;

    let mut resp = TreeResponse {
        snapshot: args.snapshot,
        section: args.section,
        modules: header_page.items,
        module_header_offset: header_page.offset,
        total_modules: header_page.total,
        next_module_header_offset: header_page.next_offset,
        split_files: Vec::new(),
        classes: Vec::new(),
        functions: Vec::new(),
        offset: args.offset.min(total_items),
        class_fn_offset: (args.section == TreeSection::Classes).then_some(args.class_fn_offset),
        total_split_files,
        total_classes,
        total_functions,
        total_items,
        next_offset: Some(total_items),
        next_class_fn_offset: (args.section == TreeSection::Classes).then_some(total_functions),
        truncated: false,
    };

    let overhead = json_byte_len(&resp).saturating_add(32);
    let item_budget = max_b.saturating_sub(overhead);
    resp.next_class_fn_offset = None;

    if args.offset >= total_items {
        resp.class_fn_offset = (args.section == TreeSection::Classes).then_some(0);
        resp.next_offset = None;
        resp.truncated = headers_truncated;
        return serialize_tool_value(&resp);
    }

    match args.section {
        TreeSection::SplitFiles => {
            let page = paginate_slice(&all_split_files, args.offset, limit, item_budget);
            resp.split_files = page.items;
            resp.offset = page.offset;
            resp.next_offset = page.next_offset;
            resp.truncated = page.truncated || headers_truncated;
        }
        TreeSection::Functions => {
            let page = paginate_slice(&all_functions, args.offset, limit, item_budget);
            resp.functions = page.items;
            resp.offset = page.offset;
            resp.next_offset = page.next_offset;
            resp.truncated = page.truncated || headers_truncated;
        }
        TreeSection::Classes => {
            let mut idx = args.offset;
            let mut cur_fn_off = args.class_fn_offset;
            while idx < total_classes
                && cur_fn_off >= all_classes[idx].functions.len()
                && !all_classes[idx].functions.is_empty()
            {
                idx += 1;
                cur_fn_off = 0;
            }
            resp.offset = idx.min(total_classes);
            resp.class_fn_offset = Some(if idx < total_classes { cur_fn_off } else { 0 });
            if idx >= total_classes {
                resp.next_offset = None;
                resp.truncated = headers_truncated;
                return serialize_tool_value(&resp);
            }

            let end_cap = idx.saturating_add(limit).min(total_classes);
            let mut used = 2usize;
            let mut split_mid_class: Option<(usize, usize)> = None;
            while idx < end_cap {
                let remaining = item_budget.saturating_sub(used);
                let (cls_item, next_fn) =
                    bound_class_summary_from(&all_classes[idx], cur_fn_off, limit, remaining);
                let item_bytes = json_byte_len(&cls_item);
                let sep = usize::from(!resp.classes.is_empty());
                let next_used = used.saturating_add(sep).saturating_add(item_bytes);
                if next_used > item_budget && !resp.classes.is_empty() {
                    break;
                }
                resp.classes.push(cls_item);
                used = next_used;
                if let Some(nf) = next_fn {
                    split_mid_class = Some((idx, nf));
                    break;
                }
                idx += 1;
                cur_fn_off = 0;
                if used >= item_budget {
                    break;
                }
            }

            if let Some((stay_idx, nf)) = split_mid_class {
                resp.next_offset = Some(stay_idx);
                resp.next_class_fn_offset = Some(nf);
                resp.truncated = true;
            } else {
                let has_more = idx < total_classes;
                resp.next_offset = has_more.then_some(idx);
                resp.next_class_fn_offset = None;
                resp.truncated = has_more || headers_truncated;
            }
        }
        TreeSection::All => {
            // In `TreeSection::All`, classes emit compact headers (`functions: []`)
            // because all functions appear once in `[fn_base .. total_items)` (`resp.functions`).
            let end_cap = args.offset.saturating_add(limit).min(total_items);
            let mut used = 6usize;
            let mut idx = args.offset;
            let cls_base = total_split_files;
            let fn_base = total_split_files.saturating_add(total_classes);

            while idx < end_cap {
                let emitted_any = !resp.split_files.is_empty()
                    || !resp.classes.is_empty()
                    || !resp.functions.is_empty();
                if idx < cls_base {
                    let sf = &all_split_files[idx];
                    let b = json_byte_len(sf);
                    let sep = usize::from(!resp.split_files.is_empty());
                    let next_used = used.saturating_add(sep).saturating_add(b);
                    if next_used > item_budget && emitted_any {
                        break;
                    }
                    resp.split_files.push(sf.clone());
                    used = next_used;
                } else if idx < fn_base {
                    let cls_item = compact_class_summary(&all_classes[idx - cls_base]);
                    let b = json_byte_len(&cls_item);
                    let sep = usize::from(!resp.classes.is_empty());
                    let next_used = used.saturating_add(sep).saturating_add(b);
                    if next_used > item_budget && emitted_any {
                        break;
                    }
                    resp.classes.push(cls_item);
                    used = next_used;
                } else {
                    let fn_item = &all_functions[idx - fn_base];
                    let b = json_byte_len(fn_item);
                    let sep = usize::from(!resp.functions.is_empty());
                    let next_used = used.saturating_add(sep).saturating_add(b);
                    if next_used > item_budget && emitted_any {
                        break;
                    }
                    resp.functions.push(fn_item.clone());
                    used = next_used;
                }
                idx += 1;
                if used >= item_budget {
                    break;
                }
            }
            let has_more = idx < total_items;
            resp.next_offset = has_more.then_some(idx);
            resp.truncated = has_more || headers_truncated;
        }
    }

    serialize_tool_value(&resp)
}

// ── 4. erek_search ────────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SearchArgs {
    snapshot: SnapshotId,
    pattern: String,
    #[serde(default)]
    mode: SearchMatchMode,
    module: Option<ModuleIndex>,
    #[serde(default)]
    domains: Vec<SearchDomain>,
    #[serde(default)]
    offset: usize,
    limit: Option<NonZeroUsize>,
    max_bytes: Option<usize>,
}

#[derive(Debug, Serialize)]
struct SearchResponse {
    snapshot: SnapshotId,
    hits: Vec<SearchHit>,
    offset: usize,
    total_hits: usize,
    next_offset: Option<usize>,
    scan_capped: bool,
    truncated: bool,
}

fn sanitize_search_hit(mut hit: SearchHit, needle: &str, preview_cap: usize) -> SearchHit {
    if let Some(detail) = hit.detail.take() {
        let (bounded_detail, _) = bound_string_preview(&detail, needle, preview_cap);
        hit.detail = Some(bounded_detail);
    }
    if hit.kind == SearchHitKind::StringConst || hit.label.len() > preview_cap {
        let orig_bytes = hit.label.len();
        let (preview, cut) = bound_string_preview(&hit.label, needle, preview_cap);
        if cut {
            hit.label = preview;
            hit.detail = Some(match hit.detail.take() {
                Some(d) => format!("{d} ({orig_bytes} bytes, preview truncated)"),
                None => format!("{orig_bytes} bytes, preview truncated"),
            });
        }
    }
    hit
}

fn handle_search(session: &Session, args: SearchArgs) -> Result<Value, ErekError> {
    let max_b = clamp_max_bytes(args.max_bytes);
    let limit = clamp_nonzero_limit(args.limit, DEFAULT_PAGE_LIMIT, MAX_PAGE_LIMIT);
    let scan_cap = args
        .offset
        .saturating_add(limit)
        .clamp(MIN_SEARCH_SCAN_HITS, MAX_SEARCH_SCAN_HITS);
    let probe_limit = scan_cap.saturating_add(1);

    let query = SearchQuery {
        pattern: args.pattern.clone(),
        mode: args.mode,
        module: args.module,
        domains: args.domains,
        limit: probe_limit,
    };
    let mut raw_hits = session.search(args.snapshot, &query)?;
    let scan_capped = raw_hits.len() > scan_cap;
    if scan_capped {
        raw_hits.truncate(scan_cap);
    }
    let total_hits = raw_hits.len();

    let preview_cap = MAX_STRING_PREVIEW_BYTES.min(max_b / 4).max(32);
    let sanitized: Vec<SearchHit> = raw_hits
        .into_iter()
        .map(|h| sanitize_search_hit(h, &args.pattern, preview_cap))
        .collect();

    let shell = SearchResponse {
        snapshot: args.snapshot,
        hits: Vec::new(),
        offset: args.offset,
        total_hits,
        next_offset: Some(total_hits),
        scan_capped,
        truncated: false,
    };
    let overhead = json_byte_len(&shell).saturating_add(32);
    let item_budget = max_b.saturating_sub(overhead);
    let page = paginate_slice(&sanitized, args.offset, limit, item_budget);

    let resp = SearchResponse {
        snapshot: args.snapshot,
        hits: page.items,
        offset: page.offset,
        total_hits: page.total,
        next_offset: page.next_offset,
        scan_capped,
        truncated: page.truncated || scan_capped,
    };
    serialize_tool_value(&resp)
}

// ── 5. erek_decompile ─────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DecompileToolArgs {
    document: Option<DocumentRef>,
    func: Option<FuncRef>,
    ts: Option<bool>,
    line_anchors: Option<bool>,
    call_entry: Option<bool>,
    arkui: Option<bool>,
    guard_comments: Option<bool>,
    capture_anchors: Option<bool>,
    use_display_overlay: Option<bool>,
    selection: Option<SelectionQuery>,
    #[serde(default)]
    byte_offset: usize,
    max_bytes: Option<usize>,
    #[serde(default)]
    anchor_offset: usize,
    anchor_limit: Option<usize>,
}

#[derive(Clone, Debug, Serialize)]
struct PaginatedSelection {
    overlay_epoch: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    utf8_offset: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    line: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    utf16_col: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    primary_anchor: Option<ScopedAnchor>,
    matching_anchors: Vec<ScopedAnchor>,
    matching_total: usize,
    matching_truncated: bool,
}

#[derive(Debug, Serialize)]
struct DecompileToolResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    document: Option<DocumentRef>,
    #[serde(skip_serializing_if = "Option::is_none")]
    function: Option<FuncRef>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rel_path: Option<String>,
    overlay_epoch: u64,
    fallback_comments: usize,
    elided_comments: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    selection: Option<PaginatedSelection>,
    text_slice: String,
    text_byte_offset: usize,
    text_byte_len: usize,
    total_text_bytes: usize,
    next_byte_offset: Option<usize>,
    text_truncated: bool,
    anchors: Vec<ScopedAnchor>,
    anchor_offset: usize,
    total_anchors: usize,
    next_anchor_offset: Option<usize>,
    anchors_truncated: bool,
    truncated: bool,
}

fn handle_decompile(session: &Session, args: DecompileToolArgs) -> Result<Value, ErekError> {
    let want_anchors = args.capture_anchors.unwrap_or(true);
    let opts = SessionDecompileOptions {
        ts: args.ts.unwrap_or(false),
        line_anchors: args.line_anchors.unwrap_or(false),
        call_entry: args.call_entry.unwrap_or(false),
        arkui: args.arkui.unwrap_or(false),
        guard_comments: args.guard_comments.unwrap_or(false),
        capture_anchors: want_anchors || args.selection.is_some(),
        use_display_overlay: args.use_display_overlay.unwrap_or(true),
    };

    let rendered = match (args.document, args.func) {
        (Some(doc_ref), None) => session.decompile_document_arc(doc_ref, &opts)?,
        (None, Some(func_ref)) => session.decompile_function_arc(func_ref, &opts)?,
        (None, None) => {
            return Err(invalid_arg(
                "erek_decompile requires either `document` or `func` (got neither)",
            ));
        }
        (Some(_), Some(_)) => {
            return Err(invalid_arg(
                "erek_decompile accepts either `document` or `func`, not both",
            ));
        }
    };

    // Resolve 5-way selection against the full RenderedDocument BEFORE slicing.
    let raw_selection = args.selection.map(|q| rendered.resolve_selection(q));
    let effective_anchors: &[ScopedAnchor] = if want_anchors { &rendered.anchors } else { &[] };

    let max_b = clamp_max_bytes(args.max_bytes);
    let anchor_limit = clamp_limit(args.anchor_limit, DEFAULT_ANCHOR_LIMIT, MAX_ANCHOR_LIMIT);
    let total_anchors = effective_anchors.len();
    let clamped_anchor_offset = args.anchor_offset.min(total_anchors);
    let total_text_bytes = rendered.text.len();

    let initial_selection = raw_selection.as_ref().map(|sel| PaginatedSelection {
        overlay_epoch: sel.overlay_epoch,
        utf8_offset: sel.utf8_offset,
        line: sel.line,
        utf16_col: sel.utf16_col,
        primary_anchor: sel.primary_anchor,
        matching_anchors: Vec::new(),
        matching_total: sel.matching_anchors.len(),
        matching_truncated: !sel.matching_anchors.is_empty(),
    });

    let mut resp = DecompileToolResponse {
        document: rendered.document,
        function: rendered.function,
        rel_path: rendered.rel_path.clone(),
        overlay_epoch: rendered.overlay_epoch,
        fallback_comments: rendered.fallback_comments,
        elided_comments: rendered.elided_comments,
        selection: initial_selection,
        text_slice: String::new(),
        text_byte_offset: total_text_bytes,
        text_byte_len: 0,
        total_text_bytes,
        next_byte_offset: Some(total_text_bytes),
        text_truncated: true,
        anchors: Vec::new(),
        anchor_offset: clamped_anchor_offset,
        total_anchors,
        next_anchor_offset: Some(total_anchors),
        anchors_truncated: true,
        truncated: true,
    };

    let shell_overhead = json_byte_len(&resp).saturating_add(48);
    let mut remaining = max_b.saturating_sub(shell_overhead);

    // 1. Bound `selection.matching_anchors` strictly within `sel_budget` (never
    //    force-overflowing `max_b`, since `primary_anchor` is already preserved).
    let mut sel_matching_truncated = false;
    if let (Some(raw_sel), Some(pag_sel)) = (&raw_selection, resp.selection.as_mut()) {
        let will_page_anchors =
            want_anchors && anchor_limit > 0 && clamped_anchor_offset < total_anchors;
        let sel_budget = if will_page_anchors {
            remaining / 4
        } else {
            remaining / 3
        };
        let (packed_matching, m_trunc) =
            pack_prefix_strict_budget(&raw_sel.matching_anchors, anchor_limit, sel_budget);
        if !packed_matching.is_empty() {
            remaining = remaining.saturating_sub(json_byte_len(&packed_matching));
        }
        pag_sel.matching_anchors = packed_matching;
        pag_sel.matching_truncated = m_trunc;
        sel_matching_truncated = m_trunc;
    }

    // 2. Paginate `anchors` within `remaining / 3` (guaranteeing >= 1 anchor of
    //    progress when `anchor_limit > 0`, and returning `next_anchor_offset: None`
    //    when `anchor_limit == 0`).
    let anchor_page = if !want_anchors || clamped_anchor_offset >= total_anchors {
        paginate_slice(effective_anchors, total_anchors, anchor_limit, 0)
    } else if anchor_limit == 0 {
        paginate_slice(effective_anchors, clamped_anchor_offset, 0, 0)
    } else {
        let anchor_budget = remaining / 3;
        let page = paginate_slice(
            effective_anchors,
            clamped_anchor_offset,
            anchor_limit,
            anchor_budget,
        );
        if !page.items.is_empty() {
            remaining = remaining.saturating_sub(json_byte_len(&page.items));
        }
        page
    };

    // 3. Allocate all remaining JSON byte budget to `text_slice` with exact
    //    JSON-escape-aware UTF-8 char-boundary slicing.
    let text_page = slice_utf8_window_json_bounded(&rendered.text, args.byte_offset, remaining);

    resp.text_slice = text_page.text_slice;
    resp.text_byte_offset = text_page.text_byte_offset;
    resp.text_byte_len = text_page.text_byte_len;
    resp.total_text_bytes = text_page.total_text_bytes;
    resp.next_byte_offset = text_page.next_byte_offset;
    resp.text_truncated = text_page.text_truncated;

    resp.anchors = anchor_page.items;
    resp.anchor_offset = anchor_page.offset;
    resp.next_anchor_offset = anchor_page.next_offset;
    resp.anchors_truncated = anchor_page.truncated;

    resp.truncated = text_page.text_truncated || anchor_page.truncated || sel_matching_truncated;
    serialize_tool_value(&resp)
}

// ── 6. erek_inspect_ir ────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct InspectIrArgs {
    func: FuncRef,
    #[serde(default)]
    block_offset: usize,
    block_limit: Option<NonZeroUsize>,
    #[serde(default)]
    inst_offset: usize,
    inst_limit: Option<NonZeroUsize>,
    max_bytes: Option<usize>,
}

#[derive(Clone, Debug, Serialize)]
struct IrBlockPage {
    block: u32,
    preds: Vec<u32>,
    succs: Vec<u32>,
    inst_offset: usize,
    total_block_instructions: usize,
    instructions_truncated: bool,
    instructions: Vec<InstIrView>,
}

#[derive(Debug, Serialize)]
struct InspectIrResponse {
    func: FuncRef,
    name: String,
    raw_name: String,
    dialect: DialectTag,
    is_external: bool,
    params: Vec<u32>,
    implicit_param_slots: usize,
    blocks: Vec<IrBlockPage>,
    block_offset: usize,
    inst_offset: usize,
    total_blocks: usize,
    total_instructions: usize,
    next_block_offset: Option<usize>,
    next_inst_offset: Option<usize>,
    truncated: bool,
}

fn handle_inspect_ir(session: &Session, args: InspectIrArgs) -> Result<Value, ErekError> {
    let max_b = clamp_max_bytes(args.max_bytes);
    let block_limit = clamp_nonzero_limit(args.block_limit, DEFAULT_BLOCK_LIMIT, MAX_BLOCK_LIMIT);
    let inst_limit = clamp_nonzero_limit(args.inst_limit, DEFAULT_INST_LIMIT, MAX_INST_LIMIT);
    let view = session.inspect_function_ir(args.func)?;

    let total_blocks = view.blocks.len();
    let total_instructions: usize = view.blocks.iter().map(|b| b.instructions.len()).sum();

    // Normalize starting `(b_idx, cur_inst_offset)` past any blocks shorter than
    // `args.inst_offset` so `resp.block_offset` / `resp.inst_offset` always report
    // the effective starting cursor.
    let mut b_idx = args.block_offset;
    let mut cur_inst_offset = args.inst_offset;
    while b_idx < total_blocks {
        let bb_len = view.blocks[b_idx].instructions.len();
        if cur_inst_offset >= bb_len && (bb_len > 0 || cur_inst_offset > 0) {
            b_idx += 1;
            cur_inst_offset = 0;
        } else {
            break;
        }
    }

    let mut resp = InspectIrResponse {
        func: view.func,
        name: view.name,
        raw_name: view.raw_name,
        dialect: view.dialect,
        is_external: view.is_external,
        params: view.params,
        implicit_param_slots: view.implicit_param_slots,
        blocks: Vec::new(),
        block_offset: b_idx.min(total_blocks),
        inst_offset: if b_idx < total_blocks {
            cur_inst_offset
        } else {
            0
        },
        total_blocks,
        total_instructions,
        next_block_offset: Some(total_blocks),
        next_inst_offset: Some(total_instructions),
        truncated: false,
    };

    if b_idx >= total_blocks {
        resp.next_block_offset = None;
        resp.next_inst_offset = None;
        resp.truncated = false;
        return serialize_tool_value(&resp);
    }

    let overhead = json_byte_len(&resp).saturating_add(48);
    let mut byte_budget = max_b.saturating_sub(overhead);
    let block_end_cap = b_idx.saturating_add(block_limit).min(total_blocks);

    let mut total_emitted_insts = 0usize;
    let mut resume_cursor: Option<(usize, usize)> = None;

    while b_idx < block_end_cap {
        let src_bb = &view.blocks[b_idx];
        let bb_inst_len = src_bb.instructions.len();

        let bb_shell = IrBlockPage {
            block: src_bb.block,
            preds: src_bb.preds.clone(),
            succs: src_bb.succs.clone(),
            inst_offset: cur_inst_offset,
            total_block_instructions: bb_inst_len,
            instructions_truncated: false,
            instructions: Vec::new(),
        };
        let bb_shell_bytes = json_byte_len(&bb_shell).saturating_add(2);
        if bb_shell_bytes > byte_budget && !resp.blocks.is_empty() {
            resume_cursor = Some((b_idx, cur_inst_offset));
            break;
        }
        byte_budget = byte_budget.saturating_sub(bb_shell_bytes);

        let rem_inst_cap = inst_limit.saturating_sub(total_emitted_insts);
        if rem_inst_cap == 0 && bb_inst_len > cur_inst_offset {
            resume_cursor = Some((b_idx, cur_inst_offset));
            break;
        }

        let inst_page = paginate_slice(
            &src_bb.instructions,
            cur_inst_offset,
            rem_inst_cap,
            byte_budget,
        );
        let inst_bytes = json_byte_len(&inst_page.items);
        byte_budget = byte_budget.saturating_sub(inst_bytes);
        total_emitted_insts = total_emitted_insts.saturating_add(inst_page.items.len());

        if let Some(next_i) = inst_page.next_offset {
            resp.blocks.push(IrBlockPage {
                instructions_truncated: true,
                instructions: inst_page.items,
                ..bb_shell
            });
            resume_cursor = Some((b_idx, next_i));
            break;
        }

        resp.blocks.push(IrBlockPage {
            instructions_truncated: false,
            instructions: inst_page.items,
            ..bb_shell
        });
        b_idx += 1;
        cur_inst_offset = 0;

        if b_idx < total_blocks
            && (b_idx >= block_end_cap || byte_budget == 0 || total_emitted_insts >= inst_limit)
        {
            resume_cursor = Some((b_idx, 0));
            break;
        }
    }

    if resume_cursor.is_none() && b_idx < total_blocks {
        resume_cursor = Some((b_idx, 0));
    }

    match resume_cursor {
        Some((nb, ni)) => {
            resp.next_block_offset = Some(nb);
            resp.next_inst_offset = Some(ni);
            resp.truncated = true;
        }
        None => {
            resp.next_block_offset = None;
            resp.next_inst_offset = None;
            resp.truncated = false;
        }
    }

    serialize_tool_value(&resp)
}

// ── 7. erek_xrefs ─────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum XrefDirection {
    #[default]
    All,
    Callers,
    MethodRefs,
    Callees,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct XrefsArgs {
    func: FuncRef,
    #[serde(default)]
    direction: XrefDirection,
    #[serde(default)]
    offset: usize,
    limit: Option<NonZeroUsize>,
    max_bytes: Option<usize>,
}

#[derive(Debug, Serialize)]
struct XrefsResponse {
    target: FuncRef,
    target_name: String,
    direction: XrefDirection,
    callers: Vec<XrefSite>,
    method_refs: Vec<XrefSite>,
    callees: Vec<XrefSite>,
    offset: usize,
    total_callers: usize,
    total_method_refs: usize,
    total_callees: usize,
    total_items: usize,
    next_offset: Option<usize>,
    truncated: bool,
}

fn handle_xrefs(session: &Session, args: XrefsArgs) -> Result<Value, ErekError> {
    let max_b = clamp_max_bytes(args.max_bytes);
    let limit = clamp_nonzero_limit(args.limit, DEFAULT_PAGE_LIMIT, MAX_PAGE_LIMIT);
    let xrefs = session.xrefs(args.func)?;

    let total_callers = xrefs.callers.len();
    let total_method_refs = xrefs.method_refs.len();
    let total_callees = xrefs.callees.len();
    let total_items = match args.direction {
        XrefDirection::Callers => total_callers,
        XrefDirection::MethodRefs => total_method_refs,
        XrefDirection::Callees => total_callees,
        XrefDirection::All => total_callers
            .saturating_add(total_method_refs)
            .saturating_add(total_callees),
    };

    let mut resp = XrefsResponse {
        target: xrefs.target,
        target_name: xrefs.target_name,
        direction: args.direction,
        callers: Vec::new(),
        method_refs: Vec::new(),
        callees: Vec::new(),
        offset: args.offset.min(total_items),
        total_callers,
        total_method_refs,
        total_callees,
        total_items,
        next_offset: Some(total_items),
        truncated: false,
    };

    let overhead = json_byte_len(&resp).saturating_add(32);
    let item_budget = max_b.saturating_sub(overhead);

    if args.offset >= total_items {
        resp.next_offset = None;
        resp.truncated = false;
        return serialize_tool_value(&resp);
    }

    match args.direction {
        XrefDirection::Callers => {
            let page = paginate_slice(&xrefs.callers, args.offset, limit, item_budget);
            resp.callers = page.items;
            resp.offset = page.offset;
            resp.next_offset = page.next_offset;
            resp.truncated = page.truncated;
        }
        XrefDirection::MethodRefs => {
            let page = paginate_slice(&xrefs.method_refs, args.offset, limit, item_budget);
            resp.method_refs = page.items;
            resp.offset = page.offset;
            resp.next_offset = page.next_offset;
            resp.truncated = page.truncated;
        }
        XrefDirection::Callees => {
            let page = paginate_slice(&xrefs.callees, args.offset, limit, item_budget);
            resp.callees = page.items;
            resp.offset = page.offset;
            resp.next_offset = page.next_offset;
            resp.truncated = page.truncated;
        }
        XrefDirection::All => {
            let end_cap = args.offset.saturating_add(limit).min(total_items);
            let mut used = 6usize;
            let mut idx = args.offset;
            let mr_base = total_callers;
            let callee_base = total_callers.saturating_add(total_method_refs);

            while idx < end_cap {
                let emitted_any = !resp.callers.is_empty()
                    || !resp.method_refs.is_empty()
                    || !resp.callees.is_empty();
                if idx < mr_base {
                    let item = &xrefs.callers[idx];
                    let b = json_byte_len(item);
                    let sep = usize::from(!resp.callers.is_empty());
                    let next_used = used.saturating_add(sep).saturating_add(b);
                    if next_used > item_budget && emitted_any {
                        break;
                    }
                    resp.callers.push(item.clone());
                    used = next_used;
                } else if idx < callee_base {
                    let item = &xrefs.method_refs[idx - mr_base];
                    let b = json_byte_len(item);
                    let sep = usize::from(!resp.method_refs.is_empty());
                    let next_used = used.saturating_add(sep).saturating_add(b);
                    if next_used > item_budget && emitted_any {
                        break;
                    }
                    resp.method_refs.push(item.clone());
                    used = next_used;
                } else {
                    let item = &xrefs.callees[idx - callee_base];
                    let b = json_byte_len(item);
                    let sep = usize::from(!resp.callees.is_empty());
                    let next_used = used.saturating_add(sep).saturating_add(b);
                    if next_used > item_budget && emitted_any {
                        break;
                    }
                    resp.callees.push(item.clone());
                    used = next_used;
                }
                idx += 1;
                if used >= item_budget {
                    break;
                }
            }
            let has_more = idx < total_items;
            resp.next_offset = has_more.then_some(idx);
            resp.truncated = has_more;
        }
    }

    serialize_tool_value(&resp)
}

// ── 8. erek_taint_scan ────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TaintScanArgs {
    snapshot: SnapshotId,
    module: Option<ModuleIndex>,
    preset: Option<String>,
    config_toml: Option<String>,
    config_path: Option<String>,
    alias_rung: Option<u8>,
    pta_budget: Option<NonZeroUsize>,
    ifds_budget: Option<NonZeroUsize>,
    use_display_overlay: Option<bool>,
    #[serde(default)]
    async_job: bool,
    finding_limit: Option<NonZeroUsize>,
    max_bytes: Option<usize>,
}

#[derive(Debug, Serialize)]
struct SyncTaintScanResponse {
    summary: TaintScanSummary,
    findings: Vec<TaintFindingSummary>,
    total_findings: usize,
    next_finding_offset: Option<usize>,
    truncated: bool,
}

#[derive(Debug, Serialize)]
struct AsyncTaintScanResponse {
    #[serde(flatten)]
    job_status: JobStatus,
    truncated: bool,
}

fn build_taint_config(
    session: &Session,
    args: &TaintScanArgs,
) -> Result<erek::taint::TaintConfig, ErekError> {
    if args.config_toml.is_some() && args.config_path.is_some() {
        return Err(invalid_arg(
            "erek_taint_scan accepts at most one of `config_toml` or `config_path`",
        ));
    }
    if args.preset.is_none() && args.config_toml.is_none() && args.config_path.is_none() {
        return Err(invalid_arg(
            "erek_taint_scan requires at least one of `preset`, `config_toml`, or `config_path`",
        ));
    }
    let mut cfg = if let Some(toml_text) = args.config_toml.as_deref() {
        let mut parsed = erek::preset::parse_taint_toml(toml_text)?;
        if let Some(preset_name) = args.preset.as_deref() {
            erek::preset::apply_preset_by_name(&mut parsed, preset_name)?;
        }
        parsed
    } else {
        session.resolve_taint_config(
            args.config_path.as_deref().map(Path::new),
            args.preset.as_deref(),
        )?
    };
    if let Some(rung) = args.alias_rung {
        if rung > 2 {
            return Err(invalid_arg(format!(
                "alias_rung must be 0, 1, or 2 (got {rung})"
            )));
        }
        cfg.alias_rung = rung;
    }
    if let Some(pta) = args.pta_budget {
        cfg.pta_step_budget = Some(pta.get());
    }
    if let Some(ifds) = args.ifds_budget {
        cfg.ifds_step_budget = Some(ifds.get());
    }
    if args.pta_budget.is_some() && cfg.alias_rung < 2 {
        return Err(invalid_arg(format!(
            "pta_budget requires alias_rung 2, got effective alias_rung {}",
            cfg.alias_rung
        )));
    }
    Ok(cfg)
}

fn handle_taint_scan(session: &Session, args: TaintScanArgs) -> Result<ToolSuccess, ErekError> {
    let cfg = build_taint_config(session, &args)?;
    let mut req = TaintScanRequest::new(args.snapshot, cfg)
        .with_display_overlay(args.use_display_overlay.unwrap_or(true));
    if let Some(mod_idx) = args.module {
        req = req.with_single_module(mod_idx);
    }

    if args.async_job {
        let job_id = session.start_taint_job(req)?;
        let allocated = AllocatedHandle::Job(job_id);
        let job_status = match session.job_status(job_id) {
            Ok(st) => st,
            Err(err) => {
                allocated.rollback(session);
                return Err(err);
            }
        };
        return serialize_allocated_tool_value(
            session,
            &AsyncTaintScanResponse {
                job_status,
                truncated: false,
            },
            allocated,
        );
    }

    let max_b = clamp_max_bytes(args.max_bytes);
    let finding_limit =
        clamp_nonzero_limit(args.finding_limit, DEFAULT_FINDING_LIMIT, MAX_FINDING_LIMIT);
    let summary = session.run_taint_scan(req)?;
    let allocated = AllocatedHandle::Scan(summary.scan);
    let total_findings = summary.finding_count;
    let raw_findings = match session.scan_findings(summary.scan, 0, finding_limit) {
        Ok(f) => f,
        Err(err) => {
            allocated.rollback(session);
            return Err(err);
        }
    };

    let shell = SyncTaintScanResponse {
        summary,
        findings: Vec::new(),
        total_findings,
        next_finding_offset: Some(total_findings),
        truncated: false,
    };
    let overhead = json_byte_len(&shell).saturating_add(32);
    let item_budget = max_b.saturating_sub(overhead);
    let page = paginate_slice(&raw_findings, 0, finding_limit, item_budget);
    let emitted = page.items.len();
    let has_more = emitted < total_findings;

    let resp = SyncTaintScanResponse {
        findings: page.items,
        total_findings,
        next_finding_offset: has_more.then_some(emitted),
        truncated: has_more,
        ..shell
    };
    serialize_allocated_tool_value(session, &resp, allocated)
}

// ── 9. erek_job ───────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum JobAction {
    Status,
    Cancel,
    Wait,
    Evict,
    Findings,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct JobArgs {
    action: JobAction,
    job: Option<JobId>,
    scan: Option<ScanId>,
    timeout_ms: Option<u64>,
    #[serde(default)]
    offset: usize,
    limit: Option<NonZeroUsize>,
    max_bytes: Option<usize>,
}

#[derive(Debug, Serialize)]
struct JobStatusActionResponse {
    action: &'static str,
    #[serde(flatten)]
    job_status: JobStatus,
    truncated: bool,
}

#[derive(Debug, Serialize)]
struct JobCancelActionResponse {
    action: &'static str,
    was_running: bool,
    #[serde(flatten)]
    job_status: JobStatus,
    truncated: bool,
}

#[derive(Debug, Serialize)]
struct JobWaitCompletedResponse {
    action: &'static str,
    timed_out: bool,
    job: JobId,
    status: &'static str,
    summary: TaintScanSummary,
    truncated: bool,
}

#[derive(Debug, Serialize)]
struct JobWaitTimedOutResponse {
    action: &'static str,
    timed_out: bool,
    job: JobId,
    status: &'static str,
    snapshot: SnapshotId,
    cancel_requested: bool,
    truncated: bool,
}

#[derive(Debug, Serialize)]
struct JobEvictActionResponse {
    action: &'static str,
    job: JobId,
    evicted: bool,
    truncated: bool,
}

#[derive(Debug, Serialize)]
struct JobFindingsActionResponse {
    action: &'static str,
    scan: ScanId,
    #[serde(skip_serializing_if = "Option::is_none")]
    job: Option<JobId>,
    findings: Vec<TaintFindingSummary>,
    offset: usize,
    total_findings: usize,
    next_offset: Option<usize>,
    truncated: bool,
}

fn resolve_findings_scan_id(session: &Session, args: &JobArgs) -> Result<ScanId, ErekError> {
    match (args.scan, args.job) {
        (Some(scan_id), None) => Ok(scan_id),
        (Some(scan_id), Some(job_id)) => match session.job_status(job_id)? {
            JobStatus::Completed { summary, .. } if summary.scan == scan_id => Ok(scan_id),
            JobStatus::Completed { summary, .. } => Err(invalid_arg(format!(
                "scan handle {scan_id} does not match completed job {job_id}'s scan {}",
                summary.scan
            ))),
            JobStatus::Running { .. } => Err(ErekError::new(
                ErrorStage::Session,
                ErrorCode::InvalidArgument,
                format!("job {job_id} is still running; wait for completion first"),
            )),
            JobStatus::Cancelled { .. } => Err(ErekError::new(
                ErrorStage::Taint,
                ErrorCode::Cancelled,
                format!("job {job_id} was cancelled and produced no scan"),
            )),
            JobStatus::Failed { error, .. } => Err(ErekError::from_diagnostic(error)),
        },
        (None, Some(job_id)) => match session.job_status(job_id)? {
            JobStatus::Completed { summary, .. } => Ok(summary.scan),
            JobStatus::Running { .. } => Err(ErekError::new(
                ErrorStage::Session,
                ErrorCode::InvalidArgument,
                format!(
                    "job {job_id} is still running; wait for completion before fetching findings"
                ),
            )),
            JobStatus::Cancelled { .. } => Err(ErekError::new(
                ErrorStage::Taint,
                ErrorCode::Cancelled,
                format!("job {job_id} was cancelled and produced no scan"),
            )),
            JobStatus::Failed { error, .. } => Err(ErekError::from_diagnostic(error)),
        },
        (None, None) => Err(invalid_arg(
            "erek_job `findings` requires either `scan` or a completed `job`",
        )),
    }
}

fn handle_job(session: &Session, args: JobArgs) -> Result<Value, ErekError> {
    match args.action {
        JobAction::Status => {
            let job_id = args
                .job
                .ok_or_else(|| invalid_arg("erek_job `status` requires `job`"))?;
            let job_status = session.job_status(job_id)?;
            serialize_tool_value(&JobStatusActionResponse {
                action: "status",
                job_status,
                truncated: false,
            })
        }
        JobAction::Cancel => {
            let job_id = args
                .job
                .ok_or_else(|| invalid_arg("erek_job `cancel` requires `job`"))?;
            let was_running = session.cancel_job(job_id)?;
            let job_status = session.job_status(job_id)?;
            serialize_tool_value(&JobCancelActionResponse {
                action: "cancel",
                was_running,
                job_status,
                truncated: false,
            })
        }
        JobAction::Wait => {
            let job_id = args
                .job
                .ok_or_else(|| invalid_arg("erek_job `wait` requires `job`"))?;
            if let Some(ms) = args.timeout_ms {
                match session.wait_job_timeout(job_id, Duration::from_millis(ms))? {
                    JobStatus::Completed { summary, .. } => {
                        serialize_tool_value(&JobWaitCompletedResponse {
                            action: "wait",
                            timed_out: false,
                            job: job_id,
                            status: "completed",
                            summary,
                            truncated: false,
                        })
                    }
                    JobStatus::Running {
                        snapshot,
                        cancel_requested,
                        ..
                    } => serialize_tool_value(&JobWaitTimedOutResponse {
                        action: "wait",
                        timed_out: true,
                        job: job_id,
                        status: "running",
                        snapshot,
                        cancel_requested,
                        truncated: false,
                    }),
                    JobStatus::Cancelled { .. } => Err(ErekError::new(
                        ErrorStage::Taint,
                        ErrorCode::Cancelled,
                        format!("taint job {job_id} was cancelled"),
                    )),
                    JobStatus::Failed { error, .. } => Err(ErekError::from_diagnostic(error)),
                }
            } else {
                let summary = session.wait_job(job_id)?;
                serialize_tool_value(&JobWaitCompletedResponse {
                    action: "wait",
                    timed_out: false,
                    job: job_id,
                    status: "completed",
                    summary,
                    truncated: false,
                })
            }
        }
        JobAction::Evict => {
            let job_id = args
                .job
                .ok_or_else(|| invalid_arg("erek_job `evict` requires `job`"))?;
            session.evict_job(job_id)?;
            serialize_tool_value(&JobEvictActionResponse {
                action: "evict",
                job: job_id,
                evicted: true,
                truncated: false,
            })
        }
        JobAction::Findings => {
            let scan_id = resolve_findings_scan_id(session, &args)?;
            let max_b = clamp_max_bytes(args.max_bytes);
            let limit = clamp_nonzero_limit(args.limit, DEFAULT_FINDING_LIMIT, MAX_FINDING_LIMIT);
            let summary = session.scan_summary(scan_id)?;
            let total_findings = summary.finding_count;
            let raw_slice = session.scan_findings(scan_id, args.offset, limit)?;

            let clamped_offset = args.offset.min(total_findings);
            let shell = JobFindingsActionResponse {
                action: "findings",
                scan: scan_id,
                job: args.job,
                findings: Vec::new(),
                offset: clamped_offset,
                total_findings,
                next_offset: Some(total_findings),
                truncated: false,
            };
            let overhead = json_byte_len(&shell).saturating_add(32);
            let item_budget = max_b.saturating_sub(overhead);
            let page = paginate_slice(&raw_slice, 0, limit, item_budget);
            let next_idx = clamped_offset.saturating_add(page.items.len());
            let has_more = next_idx < total_findings;

            let resp = JobFindingsActionResponse {
                findings: page.items,
                offset: clamped_offset,
                total_findings,
                next_offset: has_more.then_some(next_idx),
                truncated: has_more,
                ..shell
            };
            serialize_tool_value(&resp)
        }
    }
}

// ── 10. erek_taint_trace ──────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TaintTraceArgs {
    finding: FindingRef,
    #[serde(default)]
    step_offset: usize,
    step_limit: Option<NonZeroUsize>,
    max_bytes: Option<usize>,
}

#[derive(Debug, Serialize)]
struct TaintTraceResponse {
    finding: FindingRef,
    sink: String,
    position: String,
    fact: String,
    seed: ScopedSeed,
    sink_site: ScopedTaintStep,
    path: Vec<ScopedTaintStep>,
    step_offset: usize,
    total_steps: usize,
    next_step_offset: Option<usize>,
    truncated: bool,
}

fn handle_taint_trace(session: &Session, args: TaintTraceArgs) -> Result<Value, ErekError> {
    let max_b = clamp_max_bytes(args.max_bytes);
    let step_limit = clamp_nonzero_limit(args.step_limit, DEFAULT_PAGE_LIMIT, MAX_PAGE_LIMIT);
    let trace = session.finding_trace(args.finding)?;

    let total_steps = trace.path.len();
    let all_steps = trace.path;

    let shell = TaintTraceResponse {
        finding: trace.finding,
        sink: trace.sink,
        position: trace.position,
        fact: trace.fact,
        seed: trace.seed,
        sink_site: trace.sink_site,
        path: Vec::new(),
        step_offset: args.step_offset,
        total_steps,
        next_step_offset: Some(total_steps),
        truncated: false,
    };
    let overhead = json_byte_len(&shell).saturating_add(32);
    let item_budget = max_b.saturating_sub(overhead);
    let page = paginate_slice(&all_steps, args.step_offset, step_limit, item_budget);

    let resp = TaintTraceResponse {
        path: page.items,
        step_offset: page.offset,
        total_steps: page.total,
        next_step_offset: page.next_offset,
        truncated: page.truncated,
        ..shell
    };
    serialize_tool_value(&resp)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use super::*;

    #[test]
    fn job_wait_timed_out_response_serializes_expected_running_schema() {
        let job = JobId::from_raw(NonZeroU64::new(0x0000_0001_0000_0007).unwrap());
        let snapshot = SnapshotId::from_raw(NonZeroU64::new(0x0000_0001_0000_0001).unwrap());
        let val = serialize_tool_value(&JobWaitTimedOutResponse {
            action: "wait",
            timed_out: true,
            job,
            status: "running",
            snapshot,
            cancel_requested: false,
            truncated: false,
        })
        .expect("serialize JobWaitTimedOutResponse");

        assert_eq!(val["action"], "wait");
        assert_eq!(val["timed_out"], true);
        assert_eq!(val["status"], "running");
        assert_eq!(val["job"], job.raw().get());
        assert_eq!(val["snapshot"], snapshot.raw().get());
        assert_eq!(val["cancel_requested"], false);
        assert_eq!(val["truncated"], false);
    }
}
