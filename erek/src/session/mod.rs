//! Bounded-memory, `Send + Sync` interactive inspection, decompilation,
//! navigation, and cancellable taint analysis session engine (`#148`).
//!
//! `erek::session::Session` is the single canonical state and query backend
//! shared directly in-process by native GUI applications (`erek-gui` / Tauri 2)
//! and over JSON-RPC stdio by `erek mcp` (Wave 5B):
//!
//! - **Bounded Resident Memory**: [`AdmissionController`] enforces a configurable
//!   soft memory ceiling ([`DEFAULT_SOFT_MEMORY_BUDGET_BYTES`] = `22 GiB` on
//!   64-bit targets, `1,536 MiB` on 32-bit targets) via RAII
//!   [`MemoryReservation`]s attached per module, per display overlay, and per
//!   retained taint scan record.
//! - **Eager Intermediate Drop**: [`Session::open_path`] and [`Session::open_bytes`]
//!   release raw `.abc` / `.hbc` byte buffers (`Arc<[u8]>`) and decoded container
//!   structures immediately upon lifting each module into SSA IR + optional
//!   [`erek_ir::BytecodeProvenance`].
//! - **Lock-Free Long-Running Execution**: Internal registry locks are held only
//!   for `O(1)` handle lookup, monotonic ID allocation, and atomic reservation
//!   bookkeeping — never across container unpacking, bytecode decoding, SSA
//!   lifting, decompilation, search, xref resolution, or PTA/IFDS taint scans.
//! - **Merge-Safe Scoped Handles**: [`FuncRef`], [`InstRef`], [`DocumentRef`],
//!   and [`FindingRef`] address `(snapshot, module, pre-merge local ID)` or
//!   `(scan, finding_index)`, backed by [`erek_analysis::module_link::ModuleOriginMap`]
//!   and [`erek_analysis::bridge::LinkedBridgeModules`] across multi-module and
//!   hybrid RNOH `.abc` + `.hbc` packages.
//! - **Dual `NameCache` Integration**:
//!   1. *Zero-Relift Display Overlay* ([`Session::set_display_name_cache`]):
//!      atomically swaps an immutable epoch-stamped [`erek_ir::SymbolOverlay`]
//!      and shared-index replanned `--split-modules` tree without mutating IR
//!      or invalidating existing handles.
//!   2. *Derived-Snapshot Semantic Restoration*
//!      ([`Session::derive_restored_snapshot`]): clones `.abc` IR modules
//!      (sharing unchanged `.hbc` modules zero-copy), runs
//!      [`erek_model_ohos::NameCache::apply_to_module`], and mints a new
//!      immutable [`SnapshotId`] so restored symbols participate in taint rules
//!      and call-graph resolution.
//! - **3-Way Source / IR / Bytecode Anchors**: [`RenderedDocument::resolve_selection`]
//!   resolves [`SelectionQuery`] across UTF-8 byte offsets, zero-based UTF-16
//!   `(line, utf16_col)` coordinates, [`FuncRef`] / [`InstRef`], and
//!   method-relative bytecode PCs.

mod budget;
mod handles;
mod jobs;
mod query;
mod snapshot;

use std::collections::{BTreeMap, VecDeque};
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Duration;

use crate::error::{ErekError, ErrorCode, ErrorStage, Result};
use crate::input::{self, InputModule, ModuleSelection};
use crate::lift::RecoveryPolicy;
use crate::observer::PoolConfig;

pub use budget::{
    AdmissionController, DEFAULT_SOFT_MEMORY_BUDGET_BYTES, MemoryReservation, MemorySnapshot,
};
pub use handles::{
    DocumentKind, DocumentRef, FindingRef, FuncRef, InstRef, JobId, ModuleIndex, ScanId, SnapshotId,
};
pub use jobs::{
    CompletionReport, JobStatus, ScopedSeed, ScopedTaintStep, StepOrigin, SyntheticStepKind,
    TaintFindingSummary, TaintFindingTrace, TaintModuleScope, TaintScanRequest, TaintScanSummary,
};
pub use query::{
    AnchorPrecisionTag, BlockIrView, BytecodeFormatTag, ClassSummary, DialectTag, FunctionIrView,
    FunctionSummary, FunctionXrefs, InstIrView, ModuleSummary, ModuleTree, RenderedDocument,
    ResolvedSelection, ScopedAnchor, ScopedAnchorTarget, ScopedBytecodeSpan, SearchDomain,
    SearchHit, SearchHitKind, SearchMatchMode, SearchQuery, SelectionQuery,
    SessionDecompileOptions, SessionStatus, SnapshotSummary, SplitEntrySummary, SplitFileKindTag,
    XrefKind, XrefSite,
};

use handles::{HandleSeq, allocate_session_nonce};
use jobs::{
    ExecutedTaintScan, JobEntry, JobTerminalState, PreparedTaintArtifact, PreparedTaintKey,
    ScanRecord, WorkerFinishGuard, execute_taint_scan, resolve_prepared_taint_key,
};
use query::{
    build_function_ir_view, build_function_xrefs, build_module_tree, build_snapshot_summary,
    execute_search, render_document, render_function,
};
use snapshot::{DisplayOverlaySet, RetainedNameCacheTable, Snapshot, SnapshotModule};

/// Default cap on simultaneously running background taint threads (`4`).
pub const DEFAULT_MAX_CONCURRENT_JOBS: usize = 4;

const DEFAULT_MAX_RETAINED_TERMINAL_JOBS: usize = 64;

/// Session-wide memory, worker-pool, and default lift configuration (`#148`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionConfig {
    /// Soft resident + scratch memory ceiling in bytes (`DEFAULT_SOFT_MEMORY_BUDGET_BYTES` by default).
    pub soft_memory_budget_bytes: u64,
    /// Dedicated Rayon worker pool configuration (`8 MiB` worker stacks by default).
    pub pool: PoolConfig,
    /// Maximum simultaneously running background taint jobs (`DEFAULT_MAX_CONCURRENT_JOBS` by default).
    pub max_concurrent_jobs: usize,
    /// Maximum completed/cancelled/failed [`JobId`] entries retained in the job
    /// registry before automatic completion-order FIFO eviction (`64` by default).
    ///
    /// Evicting a completed [`JobId`] releases its job-status record (so later
    /// [`Session::job_status`] / [`Session::wait_job`] queries on that `JobId`
    /// return [`ErrorCode::StaleHandle`]) while leaving any produced [`ScanId`]
    /// intact in [`SessionStatus::scans`] until [`Session::evict_scan`] or
    /// [`Session::abort_and_evict_job`].
    pub max_retained_terminal_jobs: usize,
    /// Capture `InstId -> BytecodeSpan` provenance by default on [`Session::open_path`] / [`Session::open_bytes`].
    pub capture_bytecode_spans: bool,
    /// Default decode/lift recovery policy (`Strict` by default).
    pub recovery: RecoveryPolicy,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            soft_memory_budget_bytes: DEFAULT_SOFT_MEMORY_BUDGET_BYTES,
            pool: PoolConfig::default(),
            max_concurrent_jobs: DEFAULT_MAX_CONCURRENT_JOBS,
            max_retained_terminal_jobs: DEFAULT_MAX_RETAINED_TERMINAL_JOBS,
            capture_bytecode_spans: true,
            recovery: RecoveryPolicy::Strict,
        }
    }
}

impl SessionConfig {
    /// Construct the default [`SessionConfig`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Override `soft_memory_budget_bytes`.
    #[must_use]
    pub const fn with_soft_memory_budget_bytes(mut self, bytes: u64) -> Self {
        self.soft_memory_budget_bytes = bytes;
        self
    }

    /// Override the session's dedicated [`PoolConfig`].
    #[must_use]
    pub const fn with_pool(mut self, pool: PoolConfig) -> Self {
        self.pool = pool;
        self
    }

    /// Override `max_concurrent_jobs`.
    #[must_use]
    pub const fn with_max_concurrent_jobs(mut self, max_concurrent_jobs: usize) -> Self {
        self.max_concurrent_jobs = max_concurrent_jobs;
        self
    }

    /// Override `max_retained_terminal_jobs` (automatic FIFO cap on completed,
    /// cancelled, or failed job status records).
    #[must_use]
    pub const fn with_max_retained_terminal_jobs(
        mut self,
        max_retained_terminal_jobs: usize,
    ) -> Self {
        self.max_retained_terminal_jobs = max_retained_terminal_jobs;
        self
    }
}

/// Per-open overrides passed to [`Session::open_path`] and [`Session::open_bytes`].
#[derive(Clone, Debug, Default)]
pub struct OpenOptions {
    /// Optional single-module name filter (`None` loads all modules in a container,
    /// or the single module of a bare `.abc` / `.hbc` file).
    pub module: Option<String>,
    /// Optional recovery policy override (`None` inherits [`SessionConfig::recovery`]).
    pub recovery: Option<RecoveryPolicy>,
    /// Optional bytecode-span provenance override (`None` inherits [`SessionConfig::capture_bytecode_spans`]).
    pub capture_bytecode_spans: Option<bool>,
    /// Optional initial zero-relift display [`erek_model_ohos::NameCache`] attached upon open.
    pub display_name_cache: Option<Arc<erek_model_ohos::NameCache>>,
}

impl OpenOptions {
    /// Construct default [`OpenOptions`] (all modules, session-default recovery & spans).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

const MAX_RENDER_CACHE_ENTRIES_PER_SNAPSHOT: usize = 4;
const MAX_PREPARED_TAINT_CACHE_ENTRIES_PER_SNAPSHOT: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RenderCacheTarget {
    Document(DocumentRef),
    Function(FuncRef),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RenderCacheKey {
    target: RenderCacheTarget,
    effective_overlay_epoch: u64,
    opts: SessionDecompileOptions,
}

#[derive(Debug)]
struct CachedRender {
    key: RenderCacheKey,
    doc: Arc<RenderedDocument>,
    _reservation: MemoryReservation,
}

#[derive(Debug)]
struct CachedPreparedTaint {
    key: PreparedTaintKey,
    artifact: Arc<PreparedTaintArtifact>,
}

#[derive(Debug)]
struct SnapshotSlot {
    snapshot: Arc<Snapshot>,
    overlay: Arc<DisplayOverlaySet>,
    next_overlay_epoch: u64,
    render_cache: VecDeque<CachedRender>,
    prepared_taint_cache: VecDeque<CachedPreparedTaint>,
}

#[derive(Debug)]
struct SessionRegistry {
    snapshot_seq: HandleSeq,
    job_seq: HandleSeq,
    scan_seq: HandleSeq,
    job_completed_seq: u64,
    snapshots: BTreeMap<SnapshotId, SnapshotSlot>,
    scans: BTreeMap<ScanId, Arc<ScanRecord>>,
    jobs: BTreeMap<JobId, Arc<JobEntry>>,
}

impl SessionRegistry {
    fn prune_terminal_jobs_locked(&mut self, cap: usize) -> Vec<Arc<JobEntry>> {
        let mut terminal: Vec<(u64, JobId)> = self
            .jobs
            .iter()
            .filter_map(|(&id, j)| j.completed_seq().map(|seq| (seq, id)))
            .collect();
        if terminal.len() <= cap {
            return Vec::new();
        }
        terminal.sort_unstable();
        let remove_count = terminal.len() - cap;
        let mut evicted = Vec::with_capacity(remove_count);
        for (_, old_id) in terminal.into_iter().take(remove_count) {
            if let Some(removed) = self.jobs.remove(&old_id) {
                // Release the job's reservation atomically with registry removal
                // while holding `registry` so concurrent observers (`status`,
                // `abort_and_evict_job`) never observe an absent job whose
                // reservation is still held (`#148` W5-B2/M3).
                drop(removed.take_reservation());
                evicted.push(removed);
            }
        }
        evicted
    }

    fn snapshot_has_active_taint_context_excluding(
        &self,
        snapshot: SnapshotId,
        exclude_job: Option<JobId>,
    ) -> bool {
        self.scans
            .values()
            .any(|rec| rec.summary.snapshot == snapshot)
            || self.jobs.values().any(|job| {
                Some(job.id) != exclude_job
                    && job.snapshot == snapshot
                    && matches!(job.status(), JobStatus::Running { .. })
            })
    }

    fn take_idle_prepared_taint_cache_locked(
        &mut self,
        snapshot: SnapshotId,
    ) -> Vec<CachedPreparedTaint> {
        self.take_idle_prepared_taint_cache_locked_excluding(snapshot, None)
    }

    fn take_idle_prepared_taint_cache_locked_excluding(
        &mut self,
        snapshot: SnapshotId,
        exclude_job: Option<JobId>,
    ) -> Vec<CachedPreparedTaint> {
        if self.snapshot_has_active_taint_context_excluding(snapshot, exclude_job) {
            return Vec::new();
        }
        let Some(slot) = self.snapshots.get_mut(&snapshot) else {
            return Vec::new();
        };
        slot.prepared_taint_cache.drain(..).collect()
    }
}

enum RenderLookup {
    Hit(Arc<RenderedDocument>),
    Miss {
        snap: Arc<Snapshot>,
        overlay: Arc<DisplayOverlaySet>,
    },
}

#[derive(Debug)]
struct SessionInner {
    config: SessionConfig,
    admission: AdmissionController,
    retained_ncs: RetainedNameCacheTable,
    pool: OnceLock<std::result::Result<rayon::ThreadPool, crate::observer::CachedPoolInitError>>,
    registry: Mutex<SessionRegistry>,
}

fn lock_registry(mutex: &Mutex<SessionRegistry>) -> MutexGuard<'_, SessionRegistry> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

impl SessionInner {
    fn install_in_pool<R: Send>(&self, op: impl FnOnce() -> Result<R> + Send) -> Result<R> {
        let pool_cfg = self.config.pool;
        let pool = self
            .pool
            .get_or_init(|| pool_cfg.build_pool_preserve_cause())
            .as_ref()
            .map_err(crate::observer::CachedPoolInitError::to_erek_error)?;
        pool.install(op)
    }

    fn prune_terminal_jobs(&self) {
        let cap = self.config.max_retained_terminal_jobs;
        let evicted = {
            let mut reg = lock_registry(&self.registry);
            reg.prune_terminal_jobs_locked(cap)
        };
        drop(evicted);
    }

    fn complete_and_prune_job(&self, entry: &Arc<JobEntry>, next: JobTerminalState) {
        if !matches!(next, JobTerminalState::Completed(_)) {
            // Drain and release any now-idle `PreparedTaintArtifact` reservation
            // while `entry` is still `Running` so concurrent `wait_job` /
            // `job_status` callers never observe a terminal job before the worker
            // thread has finished returning idle cache reservations to admission.
            let pre_idle_prepared = {
                let mut reg = lock_registry(&self.registry);
                reg.take_idle_prepared_taint_cache_locked_excluding(entry.snapshot, Some(entry.id))
            };
            drop(pre_idle_prepared);
        }
        let prepared = entry.prepare_terminal_reservation(next);
        let cap = self.config.max_retained_terminal_jobs;
        let (evicted, post_idle_prepared) = {
            let mut reg = lock_registry(&self.registry);
            reg.job_completed_seq = reg.job_completed_seq.saturating_add(1).max(1);
            let seq = reg.job_completed_seq;
            entry.set_terminal_with_seq(prepared, seq);
            let evicted = reg.prune_terminal_jobs_locked(cap);
            let post_idle_prepared = reg.take_idle_prepared_taint_cache_locked(entry.snapshot);
            (evicted, post_idle_prepared)
        };
        drop((evicted, post_idle_prepared));
        entry.notify_waiters();
    }

    fn lookup_snapshot(&self, id: SnapshotId) -> Result<(Arc<Snapshot>, Arc<DisplayOverlaySet>)> {
        let reg = lock_registry(&self.registry);
        if let Some(slot) = reg.snapshots.get(&id) {
            return Ok((Arc::clone(&slot.snapshot), Arc::clone(&slot.overlay)));
        }
        let code = reg.snapshot_seq.classify_absent(id.raw());
        Err(ErekError::new(
            ErrorStage::Session,
            code,
            format!("snapshot handle {id} is {}", handle_code_desc(code)),
        ))
    }

    fn lookup_scan(&self, id: ScanId) -> Result<Arc<ScanRecord>> {
        let reg = lock_registry(&self.registry);
        if let Some(rec) = reg.scans.get(&id) {
            return Ok(Arc::clone(rec));
        }
        let code = reg.scan_seq.classify_absent(id.raw());
        Err(ErekError::new(
            ErrorStage::Session,
            code,
            format!("scan handle {id} is {}", handle_code_desc(code)),
        ))
    }

    fn lookup_job(&self, id: JobId) -> Result<Arc<JobEntry>> {
        let reg = lock_registry(&self.registry);
        if let Some(job) = reg.jobs.get(&id) {
            return Ok(Arc::clone(job));
        }
        let code = reg.job_seq.classify_absent(id.raw());
        Err(ErekError::new(
            ErrorStage::Session,
            code,
            format!("job handle {id} is {}", handle_code_desc(code)),
        ))
    }

    fn reclaim_all_render_caches(&self) {
        if self.admission.snapshot().reserved_bytes == 0 {
            return;
        }
        let evicted = {
            let mut reg = lock_registry(&self.registry);
            let mut out = Vec::new();
            for slot in reg.snapshots.values_mut() {
                out.extend(slot.render_cache.drain(..));
            }
            out
        };
        drop(evicted);
    }

    fn reclaim_all_prepared_taint_caches(&self) {
        if self.admission.snapshot().reserved_bytes == 0 {
            return;
        }
        let evicted = {
            let mut reg = lock_registry(&self.registry);
            let mut out = Vec::new();
            for slot in reg.snapshots.values_mut() {
                out.extend(slot.prepared_taint_cache.drain(..));
            }
            out
        };
        drop(evicted);
    }

    fn reclaim_all_ephemeral_caches(&self) {
        if self.admission.snapshot().reserved_bytes == 0 {
            return;
        }
        let (renders, preps) = {
            let mut reg = lock_registry(&self.registry);
            let mut renders = Vec::new();
            let mut preps = Vec::new();
            for slot in reg.snapshots.values_mut() {
                renders.extend(slot.render_cache.drain(..));
                preps.extend(slot.prepared_taint_cache.drain(..));
            }
            (renders, preps)
        };
        drop((renders, preps));
    }

    fn lookup_cached_prepared_taint(
        &self,
        snapshot: SnapshotId,
        key: &PreparedTaintKey,
    ) -> Option<Arc<PreparedTaintArtifact>> {
        if !key.is_cacheable() {
            return None;
        }
        let mut reg = lock_registry(&self.registry);
        let slot = reg.snapshots.get_mut(&snapshot)?;
        let pos = slot
            .prepared_taint_cache
            .iter()
            .position(|e| e.key == *key)?;
        let hit = slot.prepared_taint_cache.remove(pos)?;
        let artifact = Arc::clone(&hit.artifact);
        slot.prepared_taint_cache.push_back(hit);
        Some(artifact)
    }

    fn store_scan_and_cache_prepared_taint(
        &self,
        snapshot: SnapshotId,
        key: PreparedTaintKey,
        executed: ExecutedTaintScan,
        origin_job: Option<JobId>,
    ) -> Result<TaintScanSummary> {
        let ExecutedTaintScan {
            pending,
            cacheable_artifact,
        } = executed;
        // Evaluate `is_cacheable()` strictly outside `lock_registry` so custom
        // `TaintPlatformModel` implementations can never deadlock by re-entering
        // `Session` methods (`status()`, etc.) inside their trait callback.
        let can_cache = cacheable_artifact.is_some() && key.is_cacheable();
        let mut evicted_entry: Option<CachedPreparedTaint> = None;
        let mut unused_artifact: Option<Arc<PreparedTaintArtifact>> = None;
        let summary_res = {
            let mut reg = lock_registry(&self.registry);
            match reg.scan_seq.mint("scan") {
                Ok(raw_id) => {
                    let scan_id = ScanId(raw_id);
                    let rec = pending.into_scan_record(scan_id, origin_job);
                    let summary = rec.summary.clone();
                    // Move `rec` (`strong_count == 1`) directly into `reg.scans`
                    // without retaining an extra `Arc<ScanRecord>` clone on the
                    // caller/worker stack across `complete_and_prune_job`.
                    reg.scans.insert(scan_id, rec);
                    if let Some(artifact) = cacheable_artifact {
                        if can_cache
                            && let Some(slot) = reg.snapshots.get_mut(&snapshot)
                            && !slot.prepared_taint_cache.iter().any(|e| e.key == key)
                        {
                            if slot.prepared_taint_cache.len()
                                >= MAX_PREPARED_TAINT_CACHE_ENTRIES_PER_SNAPSHOT
                            {
                                evicted_entry = slot.prepared_taint_cache.pop_front();
                            }
                            slot.prepared_taint_cache
                                .push_back(CachedPreparedTaint { key, artifact });
                        } else {
                            unused_artifact = Some(artifact);
                        }
                    }
                    Ok(summary)
                }
                Err(err) => {
                    unused_artifact = cacheable_artifact;
                    Err(err)
                }
            }
        };
        drop((evicted_entry, unused_artifact));
        summary_res
    }

    fn lookup_cached_render(
        &self,
        snapshot: SnapshotId,
        target: RenderCacheTarget,
        opts: SessionDecompileOptions,
    ) -> Result<RenderLookup> {
        let mut reg = lock_registry(&self.registry);
        let Some(slot) = reg.snapshots.get_mut(&snapshot) else {
            let code = reg.snapshot_seq.classify_absent(snapshot.raw());
            return Err(ErekError::new(
                ErrorStage::Session,
                code,
                format!("snapshot handle {snapshot} is {}", handle_code_desc(code)),
            ));
        };
        let snap = Arc::clone(&slot.snapshot);
        let overlay = Arc::clone(&slot.overlay);
        let effective_epoch = if opts.use_display_overlay {
            overlay.epoch
        } else {
            0
        };
        let key = RenderCacheKey {
            target,
            effective_overlay_epoch: effective_epoch,
            opts,
        };
        if let Some(pos) = slot.render_cache.iter().position(|e| e.key == key)
            && let Some(hit) = slot.render_cache.remove(pos)
        {
            let doc = Arc::clone(&hit.doc);
            slot.render_cache.push_back(hit);
            return Ok(RenderLookup::Hit(doc));
        }
        Ok(RenderLookup::Miss { snap, overlay })
    }

    fn store_cached_render(
        &self,
        snapshot: SnapshotId,
        key: RenderCacheKey,
        doc: &Arc<RenderedDocument>,
    ) {
        let bytes = doc.approx_heap_bytes().max(1);
        let max_single_cache = (self.config.soft_memory_budget_bytes / 4).max(1);
        if bytes > max_single_cache {
            return;
        }
        {
            let reg = lock_registry(&self.registry);
            let Some(slot) = reg.snapshots.get(&snapshot) else {
                return;
            };
            if (key.opts.use_display_overlay && slot.overlay.epoch != key.effective_overlay_epoch)
                || slot.render_cache.iter().any(|e| e.key == key)
            {
                return;
            }
        }

        let reservation = match self.admission.try_reserve(
            bytes,
            ErrorStage::Decompile,
            "rendered_document_cache",
        ) {
            Ok(res) => res,
            Err(_) => {
                let evicted_old = {
                    let mut reg = lock_registry(&self.registry);
                    reg.snapshots
                        .get_mut(&snapshot)
                        .and_then(|slot| slot.render_cache.pop_front())
                };
                if evicted_old.is_none() {
                    return;
                }
                drop(evicted_old);
                let Ok(res) = self.admission.try_reserve(
                    bytes,
                    ErrorStage::Decompile,
                    "rendered_document_cache",
                ) else {
                    return;
                };
                res
            }
        };

        let mut evicted_render: Option<CachedRender> = None;
        let mut unused_res: Option<MemoryReservation> = None;
        {
            let mut reg = lock_registry(&self.registry);
            if let Some(slot) = reg.snapshots.get_mut(&snapshot) {
                let stale_epoch = key.opts.use_display_overlay
                    && slot.overlay.epoch != key.effective_overlay_epoch;
                if stale_epoch || slot.render_cache.iter().any(|e| e.key == key) {
                    unused_res = Some(reservation);
                } else {
                    if slot.render_cache.len() >= MAX_RENDER_CACHE_ENTRIES_PER_SNAPSHOT {
                        evicted_render = slot.render_cache.pop_front();
                    }
                    slot.render_cache.push_back(CachedRender {
                        key,
                        doc: Arc::clone(doc),
                        _reservation: reservation,
                    });
                }
            } else {
                unused_res = Some(reservation);
            }
        }
        drop((evicted_render, unused_res));
    }
}

const fn handle_code_desc(code: ErrorCode) -> &'static str {
    match code {
        ErrorCode::StaleHandle => "stale (closed or evicted)",
        _ => "unknown to this session",
    }
}

/// Interactive, bounded-memory `Send + Sync` inspection and analysis session (`#148`).
#[derive(Clone, Debug)]
pub struct Session {
    inner: Arc<SessionInner>,
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Session>();
};

impl Default for Session {
    fn default() -> Self {
        Self::with_config(SessionConfig::default())
    }
}

impl Session {
    /// Construct a new [`Session`] with default [`SessionConfig`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct a new [`Session`] with explicit [`SessionConfig`].
    #[must_use]
    pub fn with_config(config: SessionConfig) -> Self {
        let nonce = allocate_session_nonce();
        let admission = AdmissionController::new(config.soft_memory_budget_bytes);
        Self {
            inner: Arc::new(SessionInner {
                config,
                admission,
                retained_ncs: RetainedNameCacheTable::default(),
                pool: OnceLock::new(),
                registry: Mutex::new(SessionRegistry {
                    snapshot_seq: HandleSeq::new(nonce),
                    job_seq: HandleSeq::new(nonce),
                    scan_seq: HandleSeq::new(nonce),
                    job_completed_seq: 0,
                    snapshots: BTreeMap::new(),
                    scans: BTreeMap::new(),
                    jobs: BTreeMap::new(),
                }),
            }),
        }
    }

    /// Borrow this session's [`AdmissionController`].
    #[must_use]
    pub fn admission(&self) -> &AdmissionController {
        &self.inner.admission
    }

    /// Return a point-in-time [`SessionStatus`] across memory, snapshots, scans, and jobs.
    #[must_use]
    pub fn status(&self) -> SessionStatus {
        let reg = lock_registry(&self.inner.registry);
        let memory = self.inner.admission.snapshot();
        let live_snapshots = reg.snapshots.len();
        let live_scans = reg.scans.len();
        let total_jobs = reg.jobs.len();
        let scans: Vec<ScanId> = reg.scans.keys().copied().collect();
        let jobs: Vec<JobStatus> = reg.jobs.values().map(|j| j.status()).collect();
        let running_jobs = jobs
            .iter()
            .filter(|st| matches!(st, JobStatus::Running { .. }))
            .count();
        let pairs: Vec<(Arc<Snapshot>, Arc<DisplayOverlaySet>)> = reg
            .snapshots
            .values()
            .map(|s| (Arc::clone(&s.snapshot), Arc::clone(&s.overlay)))
            .collect();
        drop(reg);

        let snapshots = pairs
            .iter()
            .map(|(snap, ov)| build_snapshot_summary(snap, ov))
            .collect();
        SessionStatus {
            memory,
            live_snapshots,
            live_scans,
            running_jobs,
            total_jobs,
            snapshots,
            scans,
            jobs,
        }
    }

    /// Open a bare `.abc` / `.hbc` file or multi-module `.hap` / `.hsp` / `.app` /
    /// `.apk` / `.aab` / `.ipa` container from `path`, lifting all selected
    /// modules into an immutable [`SnapshotSummary`] and eagerly dropping raw
    /// bytecode buffers while keeping every in-flight input buffer continuously
    /// accounted against [`Self::admission`].
    pub fn open_path(&self, path: &Path, opts: OpenOptions) -> Result<SnapshotSummary> {
        if self.inner.config.pool.jobs == Some(0) {
            return Err(ErekError::new(
                ErrorStage::Config,
                ErrorCode::InvalidArgument,
                "jobs must be at least 1",
            ));
        }
        self.inner.reclaim_all_ephemeral_caches();
        let source_name = path.display().to_string();
        let (raw_bytes, mut raw_guard) = input::read_file_bounded_by_admission(
            path,
            &self.inner.admission,
            ErrorStage::Session,
            &format!("read:{source_name}"),
        )?;
        let selection = match opts.module.as_deref() {
            Some(name) => ModuleSelection::Named(name),
            None => ModuleSelection::All,
        };
        let (inputs, pending_guard) = if input::is_container(&raw_bytes) {
            let (inputs, expanded_guard) = input::unpack_container_bounded_by_admission(
                &raw_bytes,
                &source_name,
                selection,
                &self.inner.admission,
                ErrorStage::Session,
            )?;
            drop(raw_bytes);
            drop(raw_guard);
            (inputs, expanded_guard)
        } else {
            let sel_overhead = if matches!(selection, ModuleSelection::All) {
                256u64
            } else {
                input::SELECTION_DIAG_PEAK_BYTES.saturating_add(256)
            };
            let copy_peak = raw_guard
                .bytes()
                .saturating_add(raw_bytes.len() as u64)
                .saturating_add(sel_overhead)
                .saturating_add((source_name.len() as u64).saturating_mul(2))
                .max(1);
            raw_guard.try_resize(
                copy_peak,
                ErrorStage::Session,
                &format!("pending_inputs:{source_name}"),
            )?;
            let inputs = input::wrap_owned_bare_module(raw_bytes, &source_name, selection)?;
            let mod_bytes = input::approx_input_modules_bytes(&inputs);
            raw_guard.try_resize(
                mod_bytes,
                ErrorStage::Session,
                &format!("pending_inputs:{source_name}"),
            )?;
            (inputs, raw_guard)
        };
        self.ingest_inputs(inputs, pending_guard, source_name, opts)
    }

    /// In-memory twin of [`Self::open_path`], lifting `bytes` into an immutable
    /// [`SnapshotSummary`] and releasing decoded container structures before returning.
    pub fn open_bytes(
        &self,
        bytes: &[u8],
        source_name: &str,
        opts: OpenOptions,
    ) -> Result<SnapshotSummary> {
        if self.inner.config.pool.jobs == Some(0) {
            return Err(ErekError::new(
                ErrorStage::Config,
                ErrorCode::InvalidArgument,
                "jobs must be at least 1",
            ));
        }
        self.inner.reclaim_all_ephemeral_caches();
        let caller_guard = self.inner.admission.try_reserve(
            (bytes.len() as u64).max(1),
            ErrorStage::Session,
            &format!("open_bytes:{source_name}"),
        )?;
        let selection = match opts.module.as_deref() {
            Some(name) => ModuleSelection::Named(name),
            None => ModuleSelection::All,
        };
        let (inputs, pending_guard) = if input::is_container(bytes) {
            let (inputs, expanded_guard) = input::unpack_container_bounded_by_admission(
                bytes,
                source_name,
                selection,
                &self.inner.admission,
                ErrorStage::Session,
            )?;
            drop(caller_guard);
            (inputs, expanded_guard)
        } else {
            let sel_overhead = if matches!(selection, ModuleSelection::All) {
                256u64
            } else {
                input::SELECTION_DIAG_PEAK_BYTES.saturating_add(256)
            };
            let bare_est = (bytes.len() as u64)
                .saturating_add(sel_overhead)
                .saturating_add((source_name.len() as u64).saturating_mul(2))
                .max(1);
            let mut expanded_guard = self.inner.admission.try_reserve(
                bare_est,
                ErrorStage::Session,
                &format!("pending_inputs:{source_name}"),
            )?;
            let inputs = input::wrap_borrowed_bare_module(bytes, source_name, selection)?;
            let expanded_bytes = input::approx_input_modules_bytes(&inputs);
            expanded_guard.try_resize(
                expanded_bytes,
                ErrorStage::Session,
                &format!("pending_inputs:{source_name}"),
            )?;
            drop(caller_guard);
            (inputs, expanded_guard)
        };
        self.ingest_inputs(inputs, pending_guard, source_name.to_owned(), opts)
    }

    /// Read and parse an OpenHarmony `arkguard` `nameCache.json` file from `path`
    /// while bounding both the raw JSON buffer and streaming [`erek_model_ohos::NameCache`]
    /// construction + path-index expansion strictly beneath [`Self::admission`]
    /// (`#148` W5-B3/M4).
    ///
    /// Parsing uses [`erek_model_ohos::NameCache::from_json_slice_with_max_heap_bytes`]
    /// inside an admission-backed reservation loop (zero intermediate `serde_json::Value`
    /// DOM tree and zero uncharged expansion overshoot). Both the raw file reservation
    /// and transient parse reservation are released when returning the standalone
    /// caller-owned [`Arc<erek_model_ohos::NameCache>`]; attaching that `Arc` to one
    /// or more snapshots via [`OpenOptions::display_name_cache`] or
    /// [`Self::set_display_name_cache`] then retains and deduplicates its resident
    /// footprint inside [`Self::admission`].
    pub fn load_name_cache(&self, path: &Path) -> Result<Arc<erek_model_ohos::NameCache>> {
        self.inner.reclaim_all_render_caches();
        let try_load = || -> Result<Arc<erek_model_ohos::NameCache>> {
            let (bytes, raw_guard) = input::read_file_bounded_by_admission(
                path,
                &self.inner.admission,
                ErrorStage::Session,
                &format!("read_name_cache:{}", path.display()),
            )?;
            let parse_label = format!("parse_name_cache:{}", path.display());
            let struct_bytes = (std::mem::size_of::<erek_model_ohos::NameCache>() as u64).max(1);
            let min_parse_bytes = (bytes.len() as u64).max(256).saturating_add(struct_bytes);
            let preferred_parse_bytes = (bytes.len() as u64)
                .saturating_mul(4)
                .max(256)
                .saturating_add(struct_bytes);
            let mut parsed_guard = match self.inner.admission.try_reserve(
                preferred_parse_bytes,
                ErrorStage::Session,
                &parse_label,
            ) {
                Ok(g) => g,
                Err(_) => self.inner.admission.try_reserve(
                    min_parse_bytes,
                    ErrorStage::Session,
                    &parse_label,
                )?,
            };

            let nc = loop {
                let max_heap = parsed_guard.bytes().saturating_sub(struct_bytes);
                match erek_model_ohos::NameCache::from_json_slice_with_max_heap_bytes(
                    &bytes, max_heap,
                ) {
                    Ok(nc) => break nc,
                    Err(e) if e.is_memory_limit() => {
                        let next_bytes = parsed_guard
                            .bytes()
                            .saturating_mul(2)
                            .max(parsed_guard.bytes().saturating_add(4096));
                        parsed_guard.try_resize(next_bytes, ErrorStage::Session, &parse_label)?;
                    }
                    Err(e) => {
                        return Err(ErekError::new(
                            ErrorStage::Config,
                            ErrorCode::InvalidConfig,
                            format!("{}: {e}", path.display()),
                        )
                        .with_source(e));
                    }
                }
            };

            drop(bytes);
            drop(raw_guard);
            drop(parsed_guard);
            Ok(Arc::new(nc))
        };

        match try_load() {
            Ok(nc) => Ok(nc),
            Err(err) if err.is_admission_rejected() => {
                self.inner.reclaim_all_prepared_taint_caches();
                try_load()
            }
            Err(err) => Err(err),
        }
    }

    /// Read and resolve an optional `taint.toml` configuration file and/or named
    /// preset (`"ohos"`, `"rn"`, `"rnoh"`) while charging raw TOML file reads
    /// against [`Self::admission`].
    pub fn resolve_taint_config(
        &self,
        config_path: Option<&Path>,
        preset: Option<&str>,
    ) -> Result<erek_taint::TaintConfig> {
        let mut cfg = match config_path {
            Some(path) => {
                self.inner.reclaim_all_render_caches();
                let label = format!("read_taint_toml:{}", path.display());
                let (bytes, raw_guard) = match input::read_file_bounded_by_admission(
                    path,
                    &self.inner.admission,
                    ErrorStage::Session,
                    &label,
                ) {
                    Ok(res) => res,
                    Err(err) if err.is_admission_rejected() => {
                        self.inner.reclaim_all_prepared_taint_caches();
                        input::read_file_bounded_by_admission(
                            path,
                            &self.inner.admission,
                            ErrorStage::Session,
                            &label,
                        )?
                    }
                    Err(err) => return Err(err),
                };
                let text = std::str::from_utf8(&bytes).map_err(|e| {
                    let io_err = std::io::Error::new(std::io::ErrorKind::InvalidData, e);
                    ErekError::new(
                        ErrorStage::Input,
                        ErrorCode::InputIo,
                        format!("cannot read {}: {io_err}", path.display()),
                    )
                    .with_source(io_err)
                })?;
                let parsed = crate::preset::parse_taint_toml(text).map_err(|e| {
                    let msg = format!("{}: {}", path.display(), e.message());
                    let diag = e.to_diagnostic();
                    ErekError::from_diagnostic(crate::error::Diagnostic {
                        message: msg,
                        ..diag
                    })
                })?;
                drop(bytes);
                drop(raw_guard);
                parsed
            }
            None => erek_taint::TaintConfig::default(),
        };
        if let Some(name) = preset {
            crate::preset::apply_preset_by_name(&mut cfg, name)?;
        }
        Ok(cfg)
    }

    fn ingest_inputs(
        &self,
        inputs: Vec<InputModule>,
        mut pending_guard: MemoryReservation,
        source_name: String,
        opts: OpenOptions,
    ) -> Result<SnapshotSummary> {
        if inputs.is_empty() {
            return Err(ErekError::new(
                ErrorStage::Container,
                ErrorCode::ContainerFormat,
                format!("{source_name} contains no bytecode modules"),
            ));
        }
        let has_abc = inputs.iter().any(|m| m.kind == erek_pkg::BytecodeKind::Abc);
        if !has_abc && opts.display_name_cache.is_some() {
            return Err(ErekError::new(
                ErrorStage::Config,
                ErrorCode::InvalidArgument,
                "--name-cache is only supported on OpenHarmony .abc inputs",
            ));
        }

        let recovery = opts.recovery.unwrap_or(self.inner.config.recovery);
        let capture_spans = opts
            .capture_bytecode_spans
            .unwrap_or(self.inner.config.capture_bytecode_spans);
        let admission = self.inner.admission.clone();
        let initial_nc = opts.display_name_cache;
        let inner_ref = &self.inner;

        let (modules, overlay, next_epoch) = self.inner.install_in_pool(move || {
            struct SharedManifestRes {
                _data: Arc<[u8]>,
                res: Arc<MemoryReservation>,
            }
            let mut remaining_pending = pending_guard.bytes();
            let mut lifted_mods = Vec::with_capacity(inputs.len());
            let mut shared_json_res_table: BTreeMap<(usize, usize), SharedManifestRes> =
                BTreeMap::new();
            for input_mod in inputs {
                let unshared_mod_bytes = input::approx_input_module_unshared_bytes(&input_mod);
                let (pre_json_res, json_release_bytes) = match &input_mod.module_json {
                    Some(mj) if !mj.is_empty() => {
                        let key = (mj.as_ptr() as usize, mj.len());
                        if let Some(existing) = shared_json_res_table.get(&key) {
                            (Some(Arc::clone(&existing.res)), 0u64)
                        } else {
                            let res = Arc::new(admission.try_reserve(
                                mj.len() as u64,
                                ErrorStage::Session,
                                &format!("manifest:{}", input_mod.name),
                            )?);
                            shared_json_res_table.insert(
                                key,
                                SharedManifestRes {
                                    _data: Arc::clone(mj),
                                    res: Arc::clone(&res),
                                },
                            );
                            (Some(res), mj.len() as u64)
                        }
                    }
                    _ => (None, 0u64),
                };
                let sm = SnapshotModule::lift_and_index(
                    input_mod,
                    recovery,
                    capture_spans,
                    pre_json_res,
                    &admission,
                )?;
                remaining_pending = remaining_pending
                    .saturating_sub(unshared_mod_bytes.saturating_add(json_release_bytes));
                pending_guard.shrink_to(remaining_pending);
                lifted_mods.push(sm);
            }
            drop(pending_guard);
            let boxed = lifted_mods.into_boxed_slice();
            let (ov, next_ep) = match initial_nc {
                Some(nc) => (
                    DisplayOverlaySet::build(
                        1,
                        &boxed,
                        Some(nc),
                        &inner_ref.retained_ncs,
                        &admission,
                    )?,
                    2,
                ),
                None => (DisplayOverlaySet::base(&boxed), 1),
            };
            Ok((boxed, ov, next_ep))
        })?;

        let snap = {
            let mut reg = lock_registry(&self.inner.registry);
            let id = SnapshotId(reg.snapshot_seq.mint("snapshot")?);
            let snap = Arc::new(Snapshot {
                id,
                parent_snapshot: None,
                source_name,
                semantic_restored: false,
                modules,
            });
            reg.snapshots.insert(
                id,
                SnapshotSlot {
                    snapshot: Arc::clone(&snap),
                    overlay: Arc::clone(&overlay),
                    next_overlay_epoch: next_epoch,
                    render_cache: VecDeque::new(),
                    prepared_taint_cache: VecDeque::new(),
                },
            );
            snap
        };
        Ok(build_snapshot_summary(&snap, &overlay))
    }

    /// Return the current [`SnapshotSummary`] for `snapshot`.
    pub fn snapshot_summary(&self, snapshot: SnapshotId) -> Result<SnapshotSummary> {
        let (snap, overlay) = self.inner.lookup_snapshot(snapshot)?;
        Ok(build_snapshot_summary(&snap, &overlay))
    }

    /// Close `snapshot`, releasing its per-module and display-overlay
    /// [`MemoryReservation`]s as soon as any in-flight readers drop their `Arc`s.
    pub fn close_snapshot(&self, snapshot: SnapshotId) -> Result<()> {
        let removed = {
            let mut reg = lock_registry(&self.inner.registry);
            if let Some(slot) = reg.snapshots.remove(&snapshot) {
                slot
            } else {
                let code = reg.snapshot_seq.classify_absent(snapshot.raw());
                return Err(ErekError::new(
                    ErrorStage::Session,
                    code,
                    format!("snapshot handle {snapshot} is {}", handle_code_desc(code)),
                ));
            }
        };
        drop(removed);
        Ok(())
    }

    /// Atomically attach or clear (`None`) a zero-relift display
    /// [`erek_model_ohos::NameCache`] on `snapshot`, bumping `display_overlay_epoch`
    /// and replanning `--split-modules` paths against the shared `DecompileIndex`.
    pub fn set_display_name_cache(
        &self,
        snapshot: SnapshotId,
        name_cache: Option<Arc<erek_model_ohos::NameCache>>,
    ) -> Result<SnapshotSummary> {
        let (snap, epoch) = {
            let mut reg = lock_registry(&self.inner.registry);
            let Some(slot) = reg.snapshots.get_mut(&snapshot) else {
                let code = reg.snapshot_seq.classify_absent(snapshot.raw());
                return Err(ErekError::new(
                    ErrorStage::Session,
                    code,
                    format!("snapshot handle {snapshot} is {}", handle_code_desc(code)),
                ));
            };
            let ep = slot.next_overlay_epoch;
            slot.next_overlay_epoch = slot.next_overlay_epoch.saturating_add(1);
            (Arc::clone(&slot.snapshot), ep)
        };

        self.inner.reclaim_all_render_caches();
        let build_overlay = |nc: Option<Arc<erek_model_ohos::NameCache>>| {
            let admission = self.inner.admission.clone();
            let snap_for_build = Arc::clone(&snap);
            let inner_ref = &self.inner;
            self.inner.install_in_pool(move || {
                DisplayOverlaySet::build(
                    epoch,
                    &snap_for_build.modules,
                    nc,
                    &inner_ref.retained_ncs,
                    &admission,
                )
            })
        };
        let new_overlay = match build_overlay(name_cache.clone()) {
            Ok(ov) => ov,
            Err(err) if err.is_admission_rejected() => {
                self.inner.reclaim_all_prepared_taint_caches();
                build_overlay(name_cache)?
            }
            Err(err) => return Err(err),
        };

        let (old_overlay, stale_renders) = {
            let mut reg = lock_registry(&self.inner.registry);
            let Some(slot) = reg.snapshots.get_mut(&snapshot) else {
                return Err(ErekError::new(
                    ErrorStage::Session,
                    ErrorCode::StaleHandle,
                    format!("snapshot handle {snapshot} was closed while building display overlay"),
                ));
            };
            if new_overlay.epoch >= slot.overlay.epoch {
                let mut evicted = Vec::new();
                let mut idx = 0usize;
                while idx < slot.render_cache.len() {
                    let drop_it = slot.render_cache[idx].key.opts.use_display_overlay
                        && slot.render_cache[idx].key.effective_overlay_epoch != new_overlay.epoch;
                    if drop_it {
                        if let Some(removed) = slot.render_cache.remove(idx) {
                            evicted.push(removed);
                        }
                    } else {
                        idx += 1;
                    }
                }
                (
                    Some(std::mem::replace(
                        &mut slot.overlay,
                        Arc::clone(&new_overlay),
                    )),
                    evicted,
                )
            } else {
                (None, Vec::new())
            }
        };
        drop((old_overlay, stale_renders));
        let (_, current_overlay) = self.inner.lookup_snapshot(snapshot)?;
        Ok(build_snapshot_summary(&snap, &current_overlay))
    }

    /// Derive a new immutable [`SnapshotId`] from `base_snapshot` with
    /// [`erek_model_ohos::NameCache::apply_to_module`] semantically applied to
    /// all `.abc` modules (sharing unchanged `.hbc` modules zero-copy without
    /// double-counting their [`MemoryReservation`]s).
    pub fn derive_restored_snapshot(
        &self,
        base_snapshot: SnapshotId,
        name_cache: &erek_model_ohos::NameCache,
    ) -> Result<SnapshotSummary> {
        let (base, _) = self.inner.lookup_snapshot(base_snapshot)?;
        let has_abc = base
            .modules
            .iter()
            .any(|m| m.kind == erek_pkg::BytecodeKind::Abc);
        if !has_abc {
            return Err(ErekError::new(
                ErrorStage::Session,
                ErrorCode::InvalidArgument,
                "--name-cache semantic restoration requires at least one OpenHarmony .abc module",
            ));
        }
        self.inner.reclaim_all_ephemeral_caches();
        let admission = self.inner.admission.clone();
        let base_clone = Arc::clone(&base);
        let (derived_modules, base_overlay) = self.inner.install_in_pool(|| {
            let mut out = Vec::with_capacity(base_clone.modules.len());
            for m in base_clone.modules.iter() {
                if m.kind.is_hbc() {
                    out.push(Arc::clone(m));
                } else {
                    out.push(SnapshotModule::derive_semantically_restored(
                        m, name_cache, &admission,
                    )?);
                }
            }
            let boxed = out.into_boxed_slice();
            let ov = DisplayOverlaySet::base(&boxed);
            Ok((boxed, ov))
        })?;

        let derived_snap = {
            let mut reg = lock_registry(&self.inner.registry);
            let id = SnapshotId(reg.snapshot_seq.mint("snapshot")?);
            let snap = Arc::new(Snapshot {
                id,
                parent_snapshot: Some(base_snapshot),
                source_name: base.source_name.clone(),
                semantic_restored: true,
                modules: derived_modules,
            });
            reg.snapshots.insert(
                id,
                SnapshotSlot {
                    snapshot: Arc::clone(&snap),
                    overlay: Arc::clone(&base_overlay),
                    next_overlay_epoch: 1,
                    render_cache: VecDeque::new(),
                    prepared_taint_cache: VecDeque::new(),
                },
            );
            snap
        };
        Ok(build_snapshot_summary(&derived_snap, &base_overlay))
    }

    /// Build the hierarchical [`ModuleTree`] navigation table for `module` (or
    /// all modules when `module` is `None`) in `snapshot` (`erek_tree`).
    pub fn module_trees(
        &self,
        snapshot: SnapshotId,
        module: Option<ModuleIndex>,
    ) -> Result<Vec<ModuleTree>> {
        let (snap, overlay) = self.inner.lookup_snapshot(snapshot)?;
        match module {
            Some(idx) => {
                let m = snap.module(idx)?;
                Ok(vec![build_module_tree(&snap, idx, m, &overlay)])
            }
            None => Ok(snap
                .modules
                .iter()
                .enumerate()
                .map(|(mi, m)| build_module_tree(&snap, ModuleIndex::new(mi as u32), m, &overlay))
                .collect()),
        }
    }

    /// Search functions, classes, `--split-modules` file paths, imports/exports,
    /// and string constants in `snapshot` (`erek_search`).
    pub fn search(&self, snapshot: SnapshotId, query: &SearchQuery) -> Result<Vec<SearchHit>> {
        let (snap, overlay) = self.inner.lookup_snapshot(snapshot)?;
        execute_search(&snap, &overlay, query)
    }

    /// Decompile a virtual [`DocumentRef`] (whole-module or `--split-modules`
    /// entry) on demand with 3-way [`ScopedAnchor`]s (`erek_decompile`), using
    /// an admission-bounded per-snapshot LRU cache so multi-page windowing and
    /// selection lookups reuse the rendered document in `O(1)`.
    pub fn decompile_document(
        &self,
        document: DocumentRef,
        opts: &SessionDecompileOptions,
    ) -> Result<RenderedDocument> {
        let arc = self.decompile_document_arc(document, opts)?;
        Ok(Arc::unwrap_or_clone(arc))
    }

    /// Shared-ownership [`Arc<RenderedDocument>`] twin of [`Self::decompile_document`],
    /// avoiding full-document clones across paginated `erek_decompile` windows.
    pub fn decompile_document_arc(
        &self,
        document: DocumentRef,
        opts: &SessionDecompileOptions,
    ) -> Result<Arc<RenderedDocument>> {
        let opts_copy = *opts;
        let target = RenderCacheTarget::Document(document);
        let (snap, overlay) =
            match self
                .inner
                .lookup_cached_render(document.snapshot, target, opts_copy)?
            {
                RenderLookup::Hit(hit) => return Ok(hit),
                RenderLookup::Miss { snap, overlay } => (snap, overlay),
            };
        let rendered = self
            .inner
            .install_in_pool(move || render_document(&snap, document, &overlay, &opts_copy))?;
        let key = RenderCacheKey {
            target,
            effective_overlay_epoch: rendered.overlay_epoch,
            opts: opts_copy,
        };
        let arc = Arc::new(rendered);
        self.inner.store_cached_render(document.snapshot, key, &arc);
        Ok(arc)
    }

    /// Decompile a single [`FuncRef`] (and its transitive inline closures) on
    /// demand with 3-way [`ScopedAnchor`]s (`erek_decompile`).
    pub fn decompile_function(
        &self,
        func: FuncRef,
        opts: &SessionDecompileOptions,
    ) -> Result<RenderedDocument> {
        let arc = self.decompile_function_arc(func, opts)?;
        Ok(Arc::unwrap_or_clone(arc))
    }

    /// Shared-ownership [`Arc<RenderedDocument>`] twin of [`Self::decompile_function`],
    /// avoiding full-document clones across paginated `erek_decompile` windows.
    pub fn decompile_function_arc(
        &self,
        func: FuncRef,
        opts: &SessionDecompileOptions,
    ) -> Result<Arc<RenderedDocument>> {
        let opts_copy = *opts;
        let target = RenderCacheTarget::Function(func);
        let (snap, overlay) =
            match self
                .inner
                .lookup_cached_render(func.snapshot, target, opts_copy)?
            {
                RenderLookup::Hit(hit) => return Ok(hit),
                RenderLookup::Miss { snap, overlay } => (snap, overlay),
            };
        let rendered = self
            .inner
            .install_in_pool(move || render_function(&snap, func, &overlay, &opts_copy))?;
        let key = RenderCacheKey {
            target,
            effective_overlay_epoch: rendered.overlay_epoch,
            opts: opts_copy,
        };
        let arc = Arc::new(rendered);
        self.inner.store_cached_render(func.snapshot, key, &arc);
        Ok(arc)
    }

    /// Inspect the structured SSA IR blocks, instructions, source locations,
    /// and bytecode spans of `func` (`erek_inspect_ir`).
    pub fn inspect_function_ir(&self, func: FuncRef) -> Result<FunctionIrView> {
        let (snap, overlay) = self.inner.lookup_snapshot(func.snapshot)?;
        build_function_ir_view(&snap, func, &overlay)
    }

    /// Query `O(deg)` incoming callers, constant/definition `MethodRef` sites,
    /// and outgoing callees of `target` within `target.module`'s pre-indexed
    /// [`erek_analysis::callgraph::CallGraph`] and CSR tables (`erek_xrefs`).
    pub fn xrefs(&self, target: FuncRef) -> Result<FunctionXrefs> {
        let (snap, overlay) = self.inner.lookup_snapshot(target.snapshot)?;
        build_function_xrefs(&snap, target, &overlay)
    }

    /// Run a synchronous IFDS taint scan over `req.snapshot`, storing the
    /// resulting [`ScanId`] record in the session (`erek_taint_scan`).
    pub fn run_taint_scan(&self, req: TaintScanRequest) -> Result<TaintScanSummary> {
        let target_snapshot = req.snapshot;
        let (snap, overlay) = self.inner.lookup_snapshot(target_snapshot)?;
        let cancel = req.config.cancel.clone().unwrap_or_default();
        self.inner.reclaim_all_render_caches();
        let prep_key = resolve_prepared_taint_key(&snap, &req)?;
        let cached_prep = self
            .inner
            .lookup_cached_prepared_taint(target_snapshot, &prep_key);
        let admission = self.inner.admission.clone();
        let inner_ref = &self.inner;
        let key_for_run = prep_key.clone();
        let executed = self.inner.install_in_pool(move || {
            execute_taint_scan(
                &snap,
                &overlay,
                &req,
                &key_for_run,
                cached_prep,
                cancel,
                &admission,
                || inner_ref.reclaim_all_prepared_taint_caches(),
            )
        })?;
        self.inner
            .store_scan_and_cache_prepared_taint(target_snapshot, prep_key, executed, None)
    }

    /// Launch an asynchronous background IFDS taint job, returning its [`JobId`]
    /// immediately (`erek_taint_scan` async mode / `erek_job`).
    pub fn start_taint_job(&self, req: TaintScanRequest) -> Result<JobId> {
        let max_jobs = self.inner.config.max_concurrent_jobs;
        if max_jobs == 0 {
            return Err(ErekError::new(
                ErrorStage::Config,
                ErrorCode::InvalidArgument,
                "max_concurrent_jobs must be at least 1",
            ));
        }
        let (snap, overlay) = self.inner.lookup_snapshot(req.snapshot)?;
        let job_cancel = req.config.cancel.clone().unwrap_or_default();
        self.inner.prune_terminal_jobs();
        let job_res = match JobEntry::reserve_entry(&self.inner.admission) {
            Ok(res) => res,
            Err(err) if err.is_admission_rejected() => {
                self.inner.reclaim_all_ephemeral_caches();
                JobEntry::reserve_entry(&self.inner.admission)?
            }
            Err(err) => return Err(err),
        };
        let mut unused_job_res: Option<MemoryReservation> = None;
        let reg_res = {
            let mut reg = lock_registry(&self.inner.registry);
            let running = reg
                .jobs
                .values()
                .filter(|j| matches!(j.status(), JobStatus::Running { .. }))
                .count();
            if running >= max_jobs {
                unused_job_res = Some(job_res);
                Err(ErekError::new(
                    ErrorStage::Session,
                    ErrorCode::AdmissionRejected,
                    format!(
                        "background taint job limit reached ({running}/{max_jobs} concurrent jobs running)"
                    ),
                ))
            } else {
                match reg.job_seq.mint("job") {
                    Ok(raw_id) => {
                        let job_id = JobId(raw_id);
                        let entry = JobEntry::new_with_reservation(
                            job_id,
                            req.snapshot,
                            job_cancel,
                            job_res,
                        );
                        reg.jobs.insert(job_id, Arc::clone(&entry));
                        Ok((job_id, entry))
                    }
                    Err(err) => {
                        unused_job_res = Some(job_res);
                        Err(err)
                    }
                }
            }
        };
        drop(unused_job_res);
        let (job_id, entry) = reg_res?;

        let worker_cancel = entry.cancel.clone();
        let inner = Arc::clone(&self.inner);
        let inner_for_guard = Arc::clone(&self.inner);
        let guard = WorkerFinishGuard::new(Arc::clone(&entry), move |ent, term| {
            inner_for_guard.complete_and_prune_job(ent, term);
        });
        let stack_bytes = self.inner.config.pool.stack_size_bytes;
        let origin_job_id = job_id;

        struct AsyncTaintWorkerOutput {
            prep_key: PreparedTaintKey,
            executed: ExecutedTaintScan,
        }

        let spawn_res = std::thread::Builder::new()
            .name(format!("erek-taint-{}", job_id.0.get() as u32))
            .stack_size(stack_bytes)
            .spawn(move || {
                let terminal = {
                    let target_snapshot = req.snapshot;
                    let res = (|| -> Result<AsyncTaintWorkerOutput> {
                        let snap = snap;
                        let overlay = overlay;
                        let req = req;
                        let admission = inner.admission.clone();
                        inner.reclaim_all_render_caches();
                        let prep_key = resolve_prepared_taint_key(&snap, &req)?;
                        let cached_prep =
                            inner.lookup_cached_prepared_taint(target_snapshot, &prep_key);
                        let key_for_run = prep_key.clone();
                        let inner_for_reclaim = &inner;
                        let executed = inner.install_in_pool(|| {
                            execute_taint_scan(
                                &snap,
                                &overlay,
                                &req,
                                &key_for_run,
                                cached_prep,
                                worker_cancel,
                                &admission,
                                || inner_for_reclaim.reclaim_all_prepared_taint_caches(),
                            )
                        })?;
                        Ok(AsyncTaintWorkerOutput { prep_key, executed })
                    })();
                    match res {
                        Ok(out) => match inner.store_scan_and_cache_prepared_taint(
                            target_snapshot,
                            out.prep_key,
                            out.executed,
                            Some(origin_job_id),
                        ) {
                            Ok(summary) => JobTerminalState::Completed(summary),
                            Err(err) => JobTerminalState::Failed(err.into_diagnostic()),
                        },
                        Err(err) if err.is_cancelled() => JobTerminalState::Cancelled,
                        Err(err) => JobTerminalState::Failed(err.into_diagnostic()),
                    }
                };
                drop(inner);
                guard.complete(terminal);
            });

        if let Err(io_err) = spawn_res {
            let (removed, idle_prepared) = {
                let mut reg = lock_registry(&self.inner.registry);
                let rj = reg.jobs.remove(&job_id);
                if let Some(ref e) = rj {
                    drop(e.take_reservation());
                }
                let idle_prepared = reg.take_idle_prepared_taint_cache_locked(entry.snapshot);
                (rj, idle_prepared)
            };
            drop((removed, idle_prepared));
            return Err(ErekError::new(
                ErrorStage::Session,
                ErrorCode::Internal,
                format!("failed to spawn background taint thread: {io_err}"),
            )
            .with_source(io_err));
        }

        Ok(job_id)
    }

    /// Poll the current [`JobStatus`] of `job` without blocking (`erek_job`).
    ///
    /// Returns [`ErrorCode::StaleHandle`] if `job` has already been evicted via
    /// [`Self::evict_job`] or automatic [`SessionConfig::max_retained_terminal_jobs`]
    /// completion-order pruning (any completed [`ScanId`] remains accessible in
    /// [`SessionStatus::scans`]).
    pub fn job_status(&self, job: JobId) -> Result<JobStatus> {
        let entry = self.inner.lookup_job(job)?;
        Ok(entry.status())
    }

    /// Signal cooperative cancellation on `job` (`erek_job` cancel).
    ///
    /// Never races with worker state transitions: the worker thread alone moves
    /// `Running -> Completed | Cancelled | Failed`. Returns `true` if `job` was
    /// still `Running` when signaled.
    pub fn cancel_job(&self, job: JobId) -> Result<bool> {
        let entry = self.inner.lookup_job(job)?;
        let was_running = matches!(entry.status(), JobStatus::Running { .. });
        entry.cancel.cancel();
        Ok(was_running)
    }

    /// Block the calling thread on a [`std::sync::Condvar`] until `job` finishes, returning
    /// its [`TaintScanSummary`] or an [`ErrorCode::Cancelled`] / failure [`ErekError`].
    ///
    /// Returns [`ErrorCode::StaleHandle`] if `job` was already pruned from the
    /// job registry before `wait_job` was called (see [`SessionConfig::max_retained_terminal_jobs`]).
    /// Callers must invoke `wait_job` from outside this session's worker pool.
    pub fn wait_job(&self, job: JobId) -> Result<TaintScanSummary> {
        let entry = self.inner.lookup_job(job)?;
        entry.wait()
    }

    /// Wait up to `timeout` on a [`std::sync::Condvar`] for `job` to reach a
    /// terminal state, returning its current [`JobStatus`] (`Running` if
    /// `timeout` elapsed before completion, or `Completed` / `Cancelled` /
    /// `Failed` once finished).
    ///
    /// Callers must invoke `wait_job_timeout` from outside this session's worker pool.
    pub fn wait_job_timeout(&self, job: JobId, timeout: Duration) -> Result<JobStatus> {
        let entry = self.inner.lookup_job(job)?;
        Ok(entry.wait_timeout(timeout))
    }

    /// Remove a finished (`Completed`, `Cancelled`, or `Failed`) job entry from
    /// the job registry (`Running` jobs must be cancelled and awaited first).
    pub fn evict_job(&self, job: JobId) -> Result<()> {
        let (removed, idle_prepared) = {
            let mut reg = lock_registry(&self.inner.registry);
            let Some(entry) = reg.jobs.get(&job) else {
                let code = reg.job_seq.classify_absent(job.raw());
                return Err(ErekError::new(
                    ErrorStage::Session,
                    code,
                    format!("job handle {job} is {}", handle_code_desc(code)),
                ));
            };
            if matches!(entry.status(), JobStatus::Running { .. }) {
                return Err(ErekError::new(
                    ErrorStage::Session,
                    ErrorCode::InvalidArgument,
                    format!("cannot evict running job {job}; cancel and wait first"),
                ));
            }
            let target_snapshot = entry.snapshot;
            let rj = reg.jobs.remove(&job);
            if let Some(ref entry) = rj {
                drop(entry.take_reservation());
            }
            let idle_prepared = reg.take_idle_prepared_taint_cache_locked(target_snapshot);
            (rj, idle_prepared)
        };
        drop((removed, idle_prepared));
        Ok(())
    }

    /// Cooperatively cancel `job`, await worker termination if still running,
    /// remove `job` from the job registry, and evict any [`ScanId`] produced
    /// by `job` — even if automatic `max_retained_terminal_jobs` pruning has
    /// already evicted `job` from the job table (`#148` W5-B2/M3).
    ///
    /// Callers must invoke `abort_and_evict_job` from outside this session's
    /// worker pool.
    pub fn abort_and_evict_job(&self, job: JobId) {
        let entry_opt = {
            let reg = lock_registry(&self.inner.registry);
            reg.jobs.get(&job).cloned()
        };
        if let Some(ref entry) = entry_opt {
            entry.cancel.cancel();
            let _ = entry.wait();
        }
        let (removed_job, removed_scans, idle_prepared) = {
            let mut reg = lock_registry(&self.inner.registry);
            let mut affected_snapshots = Vec::new();
            if let Some(ref entry) = entry_opt {
                affected_snapshots.push(entry.snapshot);
            }
            let rj = reg.jobs.remove(&job);
            if let Some(ref entry) = entry_opt {
                drop(entry.take_reservation());
            }
            if let Some(ref entry) = rj {
                if !affected_snapshots.contains(&entry.snapshot) {
                    affected_snapshots.push(entry.snapshot);
                }
                drop(entry.take_reservation());
            }
            let matching_scan_ids: Vec<ScanId> = reg
                .scans
                .iter()
                .filter_map(|(&sid, rec)| (rec.origin_job == Some(job)).then_some(sid))
                .collect();
            let mut rs = Vec::with_capacity(matching_scan_ids.len());
            for sid in matching_scan_ids {
                if let Some(rec) = reg.scans.remove(&sid) {
                    if !affected_snapshots.contains(&rec.summary.snapshot) {
                        affected_snapshots.push(rec.summary.snapshot);
                    }
                    rs.push(rec);
                }
            }
            let mut idle_prepared = Vec::new();
            for snap_id in affected_snapshots {
                idle_prepared.extend(reg.take_idle_prepared_taint_cache_locked(snap_id));
            }
            (rj, rs, idle_prepared)
        };
        drop((entry_opt, removed_job, removed_scans, idle_prepared));
    }

    /// Return the [`TaintScanSummary`] of a retained [`ScanId`].
    pub fn scan_summary(&self, scan: ScanId) -> Result<TaintScanSummary> {
        let rec = self.inner.lookup_scan(scan)?;
        Ok(rec.summary.clone())
    }

    /// Return a bounded slice `[offset .. offset + limit)` of
    /// [`TaintFindingSummary`] entries for `scan`.
    pub fn scan_findings(
        &self,
        scan: ScanId,
        offset: usize,
        limit: usize,
    ) -> Result<Vec<TaintFindingSummary>> {
        let rec = self.inner.lookup_scan(scan)?;
        if offset >= rec.findings.len() || limit == 0 {
            return Ok(Vec::new());
        }
        let end = offset.saturating_add(limit).min(rec.findings.len());
        Ok(rec.findings[offset..end]
            .iter()
            .map(|f| TaintFindingSummary {
                finding: f.finding,
                sink: f.sink.clone(),
                position: f.position.clone(),
                fact: f.fact.clone(),
                seed: f.seed.clone(),
                sink_site: f.sink_site.clone(),
                path_len: f.path.len(),
            })
            .collect())
    }

    /// Fetch the full propagation trace of a [`FindingRef`] (`erek_taint_trace`).
    pub fn finding_trace(&self, finding: FindingRef) -> Result<TaintFindingTrace> {
        let rec = self.inner.lookup_scan(finding.scan)?;
        rec.findings
            .get(finding.index as usize)
            .cloned()
            .ok_or_else(|| {
                ErekError::new(
                    ErrorStage::Session,
                    ErrorCode::UnknownHandle,
                    format!(
                        "finding index {} out of range for scan {} ({} findings)",
                        finding.index,
                        finding.scan,
                        rec.findings.len()
                    ),
                )
            })
    }

    /// Evict a retained [`ScanId`] record and release its [`MemoryReservation`].
    pub fn evict_scan(&self, scan: ScanId) -> Result<()> {
        let (removed, idle_prepared) = {
            let mut reg = lock_registry(&self.inner.registry);
            if let Some(rec) = reg.scans.remove(&scan) {
                let target_snapshot = rec.summary.snapshot;
                let idle_prepared = reg.take_idle_prepared_taint_cache_locked(target_snapshot);
                (rec, idle_prepared)
            } else {
                let code = reg.scan_seq.classify_absent(scan.raw());
                return Err(ErekError::new(
                    ErrorStage::Session,
                    code,
                    format!("scan handle {scan} is {}", handle_code_desc(code)),
                ));
            }
        };
        drop((removed, idle_prepared));
        Ok(())
    }
}
