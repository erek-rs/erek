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
use jobs::{JobEntry, JobTerminalState, ScanRecord, WorkerFinishGuard, execute_taint_scan};
use query::{
    build_function_ir_view, build_function_xrefs, build_module_tree, build_snapshot_summary,
    execute_search, render_document, render_function,
};
use snapshot::{DisplayOverlaySet, Snapshot, SnapshotModule};

/// Default cap on simultaneously running background taint threads (`4`).
pub const DEFAULT_MAX_CONCURRENT_JOBS: usize = 4;

/// Session-wide memory, worker-pool, and default lift configuration (`#148`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionConfig {
    /// Soft resident + scratch memory ceiling in bytes (`DEFAULT_SOFT_MEMORY_BUDGET_BYTES` by default).
    pub soft_memory_budget_bytes: u64,
    /// Dedicated Rayon worker pool configuration (`8 MiB` worker stacks by default).
    pub pool: PoolConfig,
    /// Maximum simultaneously running background taint jobs (`DEFAULT_MAX_CONCURRENT_JOBS` by default).
    pub max_concurrent_jobs: usize,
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
struct SnapshotSlot {
    snapshot: Arc<Snapshot>,
    overlay: Arc<DisplayOverlaySet>,
    next_overlay_epoch: u64,
    render_cache: VecDeque<CachedRender>,
}

#[derive(Debug)]
struct SessionRegistry {
    snapshot_seq: HandleSeq,
    job_seq: HandleSeq,
    scan_seq: HandleSeq,
    snapshots: BTreeMap<SnapshotId, SnapshotSlot>,
    scans: BTreeMap<ScanId, Arc<ScanRecord>>,
    jobs: BTreeMap<JobId, Arc<JobEntry>>,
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
    pool: OnceLock<std::result::Result<rayon::ThreadPool, String>>,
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
            .get_or_init(|| pool_cfg.build_pool().map_err(|e| e.to_string()))
            .as_ref()
            .map_err(|msg| ErekError::new(ErrorStage::Session, ErrorCode::Internal, msg.clone()))?;
        pool.install(op)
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

        let mut drop_guard = None;
        {
            let mut reg = lock_registry(&self.registry);
            if let Some(slot) = reg.snapshots.get_mut(&snapshot) {
                let stale_epoch = key.opts.use_display_overlay
                    && slot.overlay.epoch != key.effective_overlay_epoch;
                if stale_epoch || slot.render_cache.iter().any(|e| e.key == key) {
                    drop_guard = Some(reservation);
                } else {
                    if slot.render_cache.len() >= MAX_RENDER_CACHE_ENTRIES_PER_SNAPSHOT {
                        drop_guard = slot.render_cache.pop_front().map(|e| e._reservation);
                    }
                    slot.render_cache.push_back(CachedRender {
                        key,
                        doc: Arc::clone(doc),
                        _reservation: reservation,
                    });
                }
            } else {
                drop_guard = Some(reservation);
            }
        }
        drop(drop_guard);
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
                pool: OnceLock::new(),
                registry: Mutex::new(SessionRegistry {
                    snapshot_seq: HandleSeq::new(nonce),
                    job_seq: HandleSeq::new(nonce),
                    scan_seq: HandleSeq::new(nonce),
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
        let memory = self.inner.admission.snapshot();
        let reg = lock_registry(&self.inner.registry);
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
    /// bytecode buffers.
    pub fn open_path(&self, path: &Path, opts: OpenOptions) -> Result<SnapshotSummary> {
        if self.inner.config.pool.jobs == Some(0) {
            return Err(ErekError::new(
                ErrorStage::Config,
                ErrorCode::InvalidArgument,
                "jobs must be at least 1",
            ));
        }
        let file_len = std::fs::metadata(path)
            .map_err(|e| {
                ErekError::new(
                    ErrorStage::Input,
                    ErrorCode::InputIo,
                    format!("cannot read {}: {e}", path.display()),
                )
                .with_source(e)
            })?
            .len();
        self.inner.reclaim_all_render_caches();
        let raw_guard = self.inner.admission.try_reserve(
            file_len.max(1),
            ErrorStage::Session,
            &format!("read:{}", path.display()),
        )?;
        let selection = match opts.module.as_deref() {
            Some(name) => ModuleSelection::Named(name),
            None => ModuleSelection::All,
        };
        let inputs = input::load(path, selection)?;
        drop(raw_guard);
        let source_name = path.display().to_string();
        self.ingest_inputs(inputs, source_name, opts)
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
        self.inner.reclaim_all_render_caches();
        let raw_guard = self.inner.admission.try_reserve(
            (bytes.len() as u64).max(1),
            ErrorStage::Session,
            &format!("open_bytes:{source_name}"),
        )?;
        let selection = match opts.module.as_deref() {
            Some(name) => ModuleSelection::Named(name),
            None => ModuleSelection::All,
        };
        let inputs = input::load_bytes(bytes, source_name, selection)?;
        drop(raw_guard);
        self.ingest_inputs(inputs, source_name.to_owned(), opts)
    }

    fn ingest_inputs(
        &self,
        inputs: Vec<InputModule>,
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

        let (modules, overlay, next_epoch) = self.inner.install_in_pool(move || {
            let mut lifted_mods = Vec::with_capacity(inputs.len());
            for input_mod in inputs {
                let sm =
                    SnapshotModule::lift_and_index(input_mod, recovery, capture_spans, &admission)?;
                lifted_mods.push(sm);
            }
            let boxed = lifted_mods.into_boxed_slice();
            let (ov, next_ep) = match initial_nc {
                Some(nc) => (
                    DisplayOverlaySet::build(1, &boxed, Some(nc), &admission)?,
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
        let admission = self.inner.admission.clone();
        let snap_for_build = Arc::clone(&snap);
        let new_overlay = self.inner.install_in_pool(move || {
            DisplayOverlaySet::build(epoch, &snap_for_build.modules, name_cache, &admission)
        })?;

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
        self.inner.reclaim_all_render_caches();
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
        let (snap, overlay) = self.inner.lookup_snapshot(req.snapshot)?;
        let cancel = req.config.cancel.clone().unwrap_or_default();
        self.inner.reclaim_all_render_caches();
        let admission = self.inner.admission.clone();
        let pending = self.inner.install_in_pool(move || {
            execute_taint_scan(&snap, &overlay, &req, cancel, &admission)
        })?;
        let record = {
            let mut reg = lock_registry(&self.inner.registry);
            let scan_id = ScanId(reg.scan_seq.mint("scan")?);
            let rec = pending.into_scan_record(scan_id);
            reg.scans.insert(scan_id, Arc::clone(&rec));
            rec
        };
        Ok(record.summary.clone())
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
        let (job_id, entry) = {
            let mut reg = lock_registry(&self.inner.registry);
            let running = reg
                .jobs
                .values()
                .filter(|j| matches!(j.status(), JobStatus::Running { .. }))
                .count();
            if running >= max_jobs {
                return Err(ErekError::new(
                    ErrorStage::Session,
                    ErrorCode::AdmissionRejected,
                    format!(
                        "background taint job limit reached ({running}/{max_jobs} concurrent jobs running)"
                    ),
                ));
            }
            let job_id = JobId(reg.job_seq.mint("job")?);
            let entry = JobEntry::new(job_id, req.snapshot, job_cancel);
            reg.jobs.insert(job_id, Arc::clone(&entry));
            (job_id, entry)
        };

        let worker_cancel = entry.cancel.clone();
        let inner = Arc::clone(&self.inner);
        let guard = WorkerFinishGuard::new(Arc::clone(&entry));
        let stack_bytes = self.inner.config.pool.stack_size_bytes;

        let spawn_res = std::thread::Builder::new()
            .name(format!("erek-taint-{}", job_id.0.get() as u32))
            .stack_size(stack_bytes)
            .spawn(move || {
                let res = {
                    let snap = snap;
                    let overlay = overlay;
                    let req = req;
                    let admission = inner.admission.clone();
                    inner.reclaim_all_render_caches();
                    inner.install_in_pool(|| {
                        execute_taint_scan(&snap, &overlay, &req, worker_cancel, &admission)
                    })
                };
                match res {
                    Ok(pending) => {
                        let finish_res = (|| -> Result<TaintScanSummary> {
                            let mut reg = lock_registry(&inner.registry);
                            let scan_id = ScanId(reg.scan_seq.mint("scan")?);
                            let record = pending.into_scan_record(scan_id);
                            let summary = record.summary.clone();
                            reg.scans.insert(scan_id, record);
                            Ok(summary)
                        })();
                        match finish_res {
                            Ok(summary) => guard.complete(JobTerminalState::Completed(summary)),
                            Err(err) => {
                                guard.complete(JobTerminalState::Failed(err.into_diagnostic()));
                            }
                        }
                    }
                    Err(err) if err.is_cancelled() => {
                        guard.complete(JobTerminalState::Cancelled);
                    }
                    Err(err) => {
                        guard.complete(JobTerminalState::Failed(err.into_diagnostic()));
                    }
                }
            });

        if let Err(io_err) = spawn_res {
            let mut reg = lock_registry(&self.inner.registry);
            reg.jobs.remove(&job_id);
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
        reg.jobs.remove(&job);
        Ok(())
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
        let removed = {
            let mut reg = lock_registry(&self.inner.registry);
            if let Some(rec) = reg.scans.remove(&scan) {
                rec
            } else {
                let code = reg.scan_seq.classify_absent(scan.raw());
                return Err(ErekError::new(
                    ErrorStage::Session,
                    code,
                    format!("scan handle {scan} is {}", handle_code_desc(code)),
                ));
            }
        };
        drop(removed);
        Ok(())
    }
}
