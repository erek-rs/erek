//! Synchronous and asynchronous cancellable IFDS taint jobs, merge-safe
//! [`FindingRef`] origin projection, and retained [`ScanRecord`]s for
//! `erek::session::Session` (`#148`).

use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use erek_analysis::bridge::{
    BridgeClassOrigin, BridgeFuncOrigin, BridgeInputBase, BridgeInstOrigin, BridgeSide,
    LinkedBridgeModules,
};
use erek_analysis::module_link::{ModuleOriginMap, SpecifierPolicyChain};
use erek_analysis::{CancelToken, Completion};
use erek_ir::{ClassId, FuncId, InstId, Module};
use erek_taint::TaintConfig;
use serde::{Deserialize, Serialize};

use crate::error::{Diagnostic, ErekError, ErrorCode, ErrorStage, Result};
use crate::pipeline::taint::{
    LocReport, class_scope_masks, loc_report, raw_func_name, render_fact, render_seed_fact,
};
use crate::preset::{rnoh_composite_model, rnoh_composite_platform};

use super::budget::{AdmissionController, MemoryReservation};
use super::handles::{FindingRef, FuncRef, InstRef, JobId, ModuleIndex, ScanId, SnapshotId};
use super::query::ScopedBytecodeSpan;
use super::snapshot::{DisplayOverlaySet, Snapshot, UNOWNED_FUNC_INDEX};

/// Module scope analyzed by a [`TaintScanRequest`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "scope", rename_all = "snake_case")]
pub enum TaintModuleScope {
    /// Link and analyze all modules in the snapshot (automatically wiring
    /// cross-VM bridges on hybrid `.abc` + `.hbc` packages).
    #[default]
    AllLinked,
    /// Analyze one specific module in isolation.
    Single {
        /// Zero-based target module index within the snapshot.
        module: ModuleIndex,
    },
}

/// Request configuring [`super::Session::run_taint_scan`] or
/// [`super::Session::start_taint_job`].
#[derive(Clone, Debug)]
pub struct TaintScanRequest {
    /// Target immutable snapshot handle.
    pub snapshot: SnapshotId,
    /// Single-module vs whole-snapshot linked scope.
    pub scope: TaintModuleScope,
    /// Taint sources, sinks, summaries, alias rung, and step budgets.
    pub config: TaintConfig,
    /// Symbolicate finding function and property names with the snapshot's
    /// active display `NameCache` (`true` by default).
    pub use_display_overlay: bool,
}

impl TaintScanRequest {
    /// Construct a whole-snapshot [`TaintScanRequest`] (`AllLinked`, `use_display_overlay = true`).
    #[must_use]
    pub fn new(snapshot: SnapshotId, config: TaintConfig) -> Self {
        Self {
            snapshot,
            scope: TaintModuleScope::AllLinked,
            config,
            use_display_overlay: true,
        }
    }

    /// Restrict this taint scan to a single `module`.
    #[must_use]
    pub fn with_single_module(mut self, module: ModuleIndex) -> Self {
        self.scope = TaintModuleScope::Single { module };
        self
    }

    /// Enable or disable display-overlay finding symbolication.
    #[must_use]
    pub fn with_display_overlay(mut self, use_display_overlay: bool) -> Self {
        self.use_display_overlay = use_display_overlay;
        self
    }
}

/// Wire-serializable mirror of [`Completion`] distinguishing complete fixed-point
/// convergence from step-budget-capped partial completion (`u64` step count).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum CompletionReport {
    /// Analysis converged to fixed point within all configured step budgets.
    Complete,
    /// Step budget was reached before fixed point; findings are sound up to `steps`
    /// under conservative fallback.
    BudgetExceeded {
        /// Solver dispatch steps executed before hitting the budget ceiling.
        steps: u64,
    },
}

impl From<Completion> for CompletionReport {
    fn from(c: Completion) -> Self {
        match c {
            Completion::Complete => Self::Complete,
            Completion::BudgetExceeded { steps } => Self::BudgetExceeded {
                steps: steps as u64,
            },
        }
    }
}

/// Subsystem that synthesized a non-input IR instruction along a taint trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SyntheticStepKind {
    /// Synthesized during pre-bridge host/guest `AnalysisPlatform::prepare_module`
    /// on hybrid cross-VM bundles.
    PlatformPrepare,
    /// Synthesized during cross-VM host↔guest bridge wiring (`__erek_bridge_init__`,
    /// `__erek_tramp_*`, or spliced event-bus loads/stores/calls).
    CrossVmBridge,
    /// Synthesized during `PreparedModule` preparation, lifecycle entry-harness
    /// construction, or solver pseudo-node wiring.
    LifecycleHarness,
}

/// Merge-safe provenance of one instruction site on a taint finding or trace step.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StepOrigin {
    /// Real pre-merge instruction inside an opened snapshot module.
    ModuleInst {
        /// Scoped `(snapshot, module, func, inst)` handle.
        inst: InstRef,
        /// Optional method-relative bytecode PC span from lifted provenance.
        #[serde(skip_serializing_if = "Option::is_none")]
        bytecode_span: Option<ScopedBytecodeSpan>,
    },
    /// Synthetic bridge, platform-prep, or lifecycle-harness instruction.
    Synthetic {
        /// Subsystem that synthesized this instruction.
        synthetic_kind: SyntheticStepKind,
        /// Enclosing real snapshot function when the synthetic instruction was
        /// spliced into an existing host/guest function block (preserving
        /// cross-VM event-bus hop navigation).
        #[serde(skip_serializing_if = "Option::is_none")]
        enclosing_func: Option<FuncRef>,
        /// Nearest preceding real snapshot instruction in the same basic block,
        /// when spliced after an anchor instruction.
        #[serde(skip_serializing_if = "Option::is_none")]
        after_inst: Option<InstRef>,
        /// Diagnostic function or subsystem label (e.g. `"__erek_bridge_init__"`).
        label: String,
    },
}

/// Merge-safe taint seed anchor of a [`TaintFindingSummary`] / [`TaintFindingTrace`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopedSeed {
    /// Originating function handle (`None` when seeded inside a synthetic harness/bridge function).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub func: Option<FuncRef>,
    /// Display function name (reflecting active display overlay when enabled).
    pub function_name: String,
    /// Rendered initial taint fact (`"zero"` for `Λ`).
    pub fact: String,
}

/// One propagation or sink call step in a [`TaintFindingTrace`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopedTaintStep {
    /// IR `Op` tag recorded at scan time on the prepared module.
    pub op: String,
    /// Optional 1-based source location recorded at scan time.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub location: Option<LocReport>,
    /// Merge-safe real [`StepOrigin::ModuleInst`] or [`StepOrigin::Synthetic`] provenance.
    pub origin: StepOrigin,
}

/// Compact summary of one taint finding returned by [`super::Session::scan_findings`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaintFindingSummary {
    /// Handle to fetch the full propagation trace via [`super::Session::finding_trace`].
    pub finding: FindingRef,
    /// Matched sink name.
    pub sink: String,
    /// Tainted argument/receiver slot (`arg N`, `this`, `base`, `callee`).
    pub position: String,
    /// Rendered taint access-path fact reaching the sink.
    pub fact: String,
    /// Seed function and initial fact.
    pub seed: ScopedSeed,
    /// Sink call site step.
    pub sink_site: ScopedTaintStep,
    /// Number of steps in the full propagation trace.
    pub path_len: usize,
}

/// Full seed -> sink propagation trace of one [`FindingRef`] (`erek_taint_trace`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaintFindingTrace {
    /// Finding handle.
    pub finding: FindingRef,
    /// Matched sink name.
    pub sink: String,
    /// Tainted argument/receiver slot.
    pub position: String,
    /// Rendered taint fact at the sink.
    pub fact: String,
    /// Seed function and initial fact.
    pub seed: ScopedSeed,
    /// Sink call site step.
    pub sink_site: ScopedTaintStep,
    /// Ordered seed-to-sink propagation path.
    pub path: Vec<ScopedTaintStep>,
}

/// Summary metadata of a completed taint scan (`erek_taint_scan` / `erek_job`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaintScanSummary {
    /// Retained scan handle.
    pub scan: ScanId,
    /// Target snapshot handle.
    pub snapshot: SnapshotId,
    /// Scope analyzed (`all_linked` or `single`).
    pub scope: TaintModuleScope,
    /// Display-overlay epoch used to symbolicate findings (`0` if disabled/none).
    pub overlay_epoch: u64,
    /// Fixed-point completion vs step-budget partial completion.
    pub completion: CompletionReport,
    /// Number of source -> sink findings recorded.
    pub finding_count: usize,
    /// Effective alias rung used (`0`, `1`, or `2`).
    pub alias_rung_used: u8,
    /// Whether Rung-2 pointer analysis ran in demand-driven root-sliced mode.
    pub pta_root_sliced: bool,
    /// Total IFDS solver dispatch steps executed (`u64`).
    pub ifds_steps: u64,
    /// Whether `ifds_step_budget` stopped IFDS tabulation early.
    pub ifds_capped: bool,
    /// Total IFDS path edges tabulated (`u64`).
    pub path_edges: u64,
    /// Callback-summary sites resolved to concrete user functions.
    pub gap_sites_resolved: usize,
    /// Callback-summary sites with unresolved callback targets.
    pub gap_sites_unresolved: usize,
    /// Approximate retained heap bytes of this [`ScanId`] record.
    pub approx_heap_bytes: u64,
}

/// Lifecycle state of an asynchronous background taint job (`erek_job`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum JobStatus {
    /// Job is queued or actively executing on a session worker.
    Running {
        /// Job handle.
        job: JobId,
        /// Target snapshot handle.
        snapshot: SnapshotId,
        /// Whether `Session::cancel_job` has already signaled cancellation.
        cancel_requested: bool,
    },
    /// Job finished and stored its results under `summary.scan`.
    Completed {
        /// Job handle.
        job: JobId,
        /// Completed scan summary.
        summary: TaintScanSummary,
    },
    /// Job stopped cooperatively after `Session::cancel_job`.
    Cancelled {
        /// Job handle.
        job: JobId,
        /// Target snapshot handle.
        snapshot: SnapshotId,
    },
    /// Job failed with a structured [`Diagnostic`].
    Failed {
        /// Job handle.
        job: JobId,
        /// Target snapshot handle.
        snapshot: SnapshotId,
        /// Serializable failure diagnostic.
        error: Diagnostic,
    },
}

#[derive(Debug)]
pub(crate) struct ScanRecord {
    pub(crate) summary: TaintScanSummary,
    pub(crate) findings: Box<[TaintFindingTrace]>,
    pub(crate) origin_job: Option<JobId>,
    pub(crate) _reservation: MemoryReservation,
}

#[derive(Clone, Debug)]
pub(crate) enum JobTerminalState {
    Running,
    Completed(TaintScanSummary),
    Cancelled,
    Failed(Diagnostic),
}

#[derive(Clone, Debug)]
struct JobState {
    terminal: JobTerminalState,
    /// Monotonic session completion sequence (`0` while `Running`, `>= 1` once terminal).
    completed_seq: u64,
}

#[derive(Debug)]
pub(crate) struct JobEntry {
    pub(crate) id: JobId,
    pub(crate) snapshot: SnapshotId,
    pub(crate) cancel: CancelToken,
    state: Mutex<JobState>,
    pub(crate) condvar: Condvar,
    pub(crate) reservation: Mutex<Option<MemoryReservation>>,
}

const JOB_ENTRY_BASE_BYTES: u64 = 1024;
const BOUNDED_FALLBACK_DIAG_MESSAGE_BYTES: usize = 256;

fn truncate_string_in_place_bounded(s: &mut String, max_bytes: usize) {
    if s.len() > max_bytes {
        let mut cut = max_bytes.saturating_sub(3);
        while cut > 0 && !s.is_char_boundary(cut) {
            cut -= 1;
        }
        s.truncate(cut);
        s.push_str("...");
    }
    s.shrink_to_fit();
}

fn approx_terminal_extra_bytes(state: &JobTerminalState) -> u64 {
    match state {
        JobTerminalState::Running | JobTerminalState::Cancelled => 0,
        JobTerminalState::Completed(_) => std::mem::size_of::<TaintScanSummary>() as u64,
        JobTerminalState::Failed(diag) => {
            let loc_bytes = diag.location.as_ref().map_or(0u64, |l| {
                l.module
                    .as_ref()
                    .map_or(0u64, |s| s.capacity() as u64)
                    .saturating_add(l.provenance.as_ref().map_or(0u64, |s| s.capacity() as u64))
            });
            let causes_bytes = (diag.causes.capacity() as u64)
                .saturating_mul(std::mem::size_of::<String>() as u64)
                .saturating_add(
                    diag.causes
                        .iter()
                        .map(|s| s.capacity() as u64)
                        .fold(0u64, u64::saturating_add),
                );
            (std::mem::size_of::<Diagnostic>() as u64)
                .saturating_add(diag.message.capacity() as u64)
                .saturating_add(loc_bytes)
                .saturating_add(causes_bytes)
        }
    }
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ScanRecord>();
    assert_send_sync::<JobEntry>();
};

fn lock_job_state(mutex: &Mutex<JobState>) -> MutexGuard<'_, JobState> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

impl JobEntry {
    pub(crate) fn reserve_entry(admission: &AdmissionController) -> Result<MemoryReservation> {
        let base_bytes = (std::mem::size_of::<Self>() as u64).max(JOB_ENTRY_BASE_BYTES);
        admission.try_reserve(base_bytes, ErrorStage::Session, "taint_job_entry")
    }

    pub(crate) fn new_with_reservation(
        id: JobId,
        snapshot: SnapshotId,
        cancel: CancelToken,
        reservation: MemoryReservation,
    ) -> Arc<Self> {
        Arc::new(Self {
            id,
            snapshot,
            cancel,
            state: Mutex::new(JobState {
                terminal: JobTerminalState::Running,
                completed_seq: 0,
            }),
            condvar: Condvar::new(),
            reservation: Mutex::new(Some(reservation)),
        })
    }

    pub(crate) fn take_reservation(&self) -> Option<MemoryReservation> {
        self.reservation
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
    }

    pub(crate) fn status(&self) -> JobStatus {
        let guard = lock_job_state(&self.state);
        self.project_status(&guard.terminal)
    }

    /// Return `Some(completed_seq)` (`>= 1`) once this job has reached a
    /// terminal state, or `None` while still `Running`.
    pub(crate) fn completed_seq(&self) -> Option<u64> {
        let guard = lock_job_state(&self.state);
        (!matches!(guard.terminal, JobTerminalState::Running) && guard.completed_seq > 0)
            .then_some(guard.completed_seq)
    }

    fn project_status(&self, state: &JobTerminalState) -> JobStatus {
        match state {
            JobTerminalState::Running => JobStatus::Running {
                job: self.id,
                snapshot: self.snapshot,
                cancel_requested: self.cancel.is_cancelled(),
            },
            JobTerminalState::Completed(summary) => JobStatus::Completed {
                job: self.id,
                summary: summary.clone(),
            },
            JobTerminalState::Cancelled => JobStatus::Cancelled {
                job: self.id,
                snapshot: self.snapshot,
            },
            JobTerminalState::Failed(diag) => JobStatus::Failed {
                job: self.id,
                snapshot: self.snapshot,
                error: diag.clone(),
            },
        }
    }

    /// True up this entry's [`MemoryReservation`] for `next` outside any
    /// registry lock. If `next` is `Failed(diag)` and the session soft budget
    /// is completely full, bounds `diag` in-place so its retained heap
    /// footprint fits strictly within the upfront `JOB_ENTRY_BASE_BYTES`
    /// reservation (`0` uncharged bytes).
    pub(crate) fn prepare_terminal_reservation(
        &self,
        mut next: JobTerminalState,
    ) -> JobTerminalState {
        let struct_bytes = std::mem::size_of::<Self>() as u64;
        let desired_bytes = struct_bytes
            .saturating_add(approx_terminal_extra_bytes(&next))
            .max(1);
        let mut res_guard = self
            .reservation
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(res) = res_guard.as_mut() else {
            return next;
        };
        if desired_bytes <= res.bytes() {
            res.shrink_to(desired_bytes);
            return next;
        }
        if res
            .try_resize(desired_bytes, ErrorStage::Session, "taint_job_entry")
            .is_ok()
        {
            return next;
        }
        if let JobTerminalState::Failed(ref mut diag) = next {
            diag.causes = Vec::new();
            diag.location = None;
            truncate_string_in_place_bounded(
                &mut diag.message,
                BOUNDED_FALLBACK_DIAG_MESSAGE_BYTES,
            );
        }
        let bounded_bytes = struct_bytes
            .saturating_add(approx_terminal_extra_bytes(&next))
            .max(1);
        if bounded_bytes <= res.bytes() {
            res.shrink_to(bounded_bytes);
        }
        next
    }

    pub(crate) fn set_terminal_with_seq(&self, next: JobTerminalState, completed_seq: u64) {
        let mut guard = lock_job_state(&self.state);
        guard.terminal = next;
        guard.completed_seq = completed_seq.max(1);
    }

    pub(crate) fn notify_waiters(&self) {
        self.condvar.notify_all();
    }

    pub(crate) fn wait(&self) -> Result<TaintScanSummary> {
        let mut guard = lock_job_state(&self.state);
        while matches!(guard.terminal, JobTerminalState::Running) {
            guard = self
                .condvar
                .wait(guard)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        match &guard.terminal {
            JobTerminalState::Completed(summary) => Ok(summary.clone()),
            JobTerminalState::Cancelled => Err(ErekError::new(
                ErrorStage::Taint,
                ErrorCode::Cancelled,
                format!("taint job {} was cancelled", self.id),
            )),
            JobTerminalState::Failed(diag) => Err(ErekError::from_diagnostic(diag.clone())),
            JobTerminalState::Running => Err(ErekError::new(
                ErrorStage::Session,
                ErrorCode::Internal,
                "job wait exited while still marked Running",
            )),
        }
    }

    pub(crate) fn wait_timeout(&self, timeout: std::time::Duration) -> JobStatus {
        let mut guard = lock_job_state(&self.state);
        if !matches!(guard.terminal, JobTerminalState::Running) || timeout.is_zero() {
            return self.project_status(&guard.terminal);
        }
        let start = std::time::Instant::now();
        while matches!(guard.terminal, JobTerminalState::Running) {
            let elapsed = start.elapsed();
            let Some(remaining) = timeout.checked_sub(elapsed) else {
                break;
            };
            if remaining.is_zero() {
                break;
            }
            let (next_guard, wait_res) = self
                .condvar
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard = next_guard;
            if wait_res.timed_out() {
                break;
            }
        }
        self.project_status(&guard.terminal)
    }
}

type JobFinishCallback = Box<dyn FnOnce(&Arc<JobEntry>, JobTerminalState) + Send>;

/// RAII panic safety guard ensuring [`JobEntry::condvar`] wakes all waiters
/// with `JobTerminalState::Failed` (after completion-ordered pruning) even if
/// a worker thread ever unwinds.
pub(crate) struct WorkerFinishGuard {
    entry: Option<Arc<JobEntry>>,
    on_finish: Option<JobFinishCallback>,
}

impl WorkerFinishGuard {
    pub(crate) fn new(
        entry: Arc<JobEntry>,
        on_finish: impl FnOnce(&Arc<JobEntry>, JobTerminalState) + Send + 'static,
    ) -> Self {
        Self {
            entry: Some(entry),
            on_finish: Some(Box::new(on_finish)),
        }
    }

    pub(crate) fn complete(mut self, terminal: JobTerminalState) {
        if let (Some(entry), Some(finish_fn)) = (self.entry.take(), self.on_finish.take()) {
            finish_fn(&entry, terminal);
        }
    }
}

impl Drop for WorkerFinishGuard {
    fn drop(&mut self) {
        if let (Some(entry), Some(finish_fn)) = (self.entry.take(), self.on_finish.take()) {
            let diag = ErekError::new(
                ErrorStage::Session,
                ErrorCode::Internal,
                format!(
                    "background taint worker for {} terminated unexpectedly",
                    entry.id
                ),
            )
            .into_diagnostic();
            finish_fn(&entry, JobTerminalState::Failed(diag));
        }
    }
}

// ── Scan execution & origin projection ────────────────────────────────────────

enum OriginProjector {
    Single {
        module: ModuleIndex,
        base_classes: u32,
        base_funcs: u32,
        base_insts: u32,
    },
    Merged {
        origins: ModuleOriginMap,
        mod_slots: Box<[ModuleIndex]>,
    },
    Hybrid {
        linked: BridgeOriginSnapshot,
        host_slots: Box<[ModuleIndex]>,
        guest_slots: Box<[ModuleIndex]>,
        post_bridge_insts: u32,
    },
}

impl OriginProjector {
    fn approx_heap_bytes(&self) -> u64 {
        match self {
            Self::Single { .. } => 0,
            Self::Merged { origins, mod_slots } => origins
                .approx_heap_bytes()
                .saturating_add((mod_slots.len() * std::mem::size_of::<ModuleIndex>()) as u64),
            Self::Hybrid {
                linked,
                host_slots,
                guest_slots,
                ..
            } => linked.origins.approx_heap_bytes().saturating_add(
                ((host_slots.len().saturating_add(guest_slots.len()))
                    * std::mem::size_of::<ModuleIndex>()
                    + linked.inputs.len() * std::mem::size_of::<BridgeInputBase>())
                    as u64,
            ),
        }
    }
}

struct BridgeOriginSnapshot {
    origins: ModuleOriginMap,
    inputs: Box<[BridgeInputBase]>,
}

impl BridgeOriginSnapshot {
    fn from_linked(linked: &LinkedBridgeModules) -> Self {
        Self {
            origins: linked.origins.clone(),
            inputs: linked.inputs.clone(),
        }
    }

    fn resolve_class(&self, merged: ClassId) -> BridgeClassOrigin {
        let Some(co) = self.origins.class_origin(merged) else {
            return BridgeClassOrigin::BridgeSynthetic;
        };
        let Some(base) = usize::try_from(co.module_index)
            .ok()
            .and_then(|idx| self.inputs.get(idx))
        else {
            return BridgeClassOrigin::BridgeSynthetic;
        };
        if co.class_id.raw() < base.base_classes {
            BridgeClassOrigin::Input {
                side: base.side,
                side_index: base.side_index,
                class_id: co.class_id,
            }
        } else {
            BridgeClassOrigin::PreparedSynthetic {
                side: base.side,
                side_index: base.side_index,
            }
        }
    }

    fn resolve_func(&self, merged: FuncId) -> BridgeFuncOrigin {
        let Some(fo) = self.origins.func_origin(merged) else {
            return BridgeFuncOrigin::BridgeSynthetic;
        };
        let Some(base) = usize::try_from(fo.module_index)
            .ok()
            .and_then(|idx| self.inputs.get(idx))
        else {
            return BridgeFuncOrigin::BridgeSynthetic;
        };
        if fo.func_id.raw() < base.base_funcs {
            BridgeFuncOrigin::Input {
                side: base.side,
                side_index: base.side_index,
                func_id: fo.func_id,
            }
        } else {
            BridgeFuncOrigin::PreparedSynthetic {
                side: base.side,
                side_index: base.side_index,
            }
        }
    }

    fn resolve_inst(&self, merged: InstId) -> BridgeInstOrigin {
        let Some(io) = self.origins.inst_origin(merged) else {
            return BridgeInstOrigin::BridgeSynthetic;
        };
        let Some(base) = usize::try_from(io.module_index)
            .ok()
            .and_then(|idx| self.inputs.get(idx))
        else {
            return BridgeInstOrigin::BridgeSynthetic;
        };
        if io.inst_id.raw() < base.base_insts {
            BridgeInstOrigin::Input {
                side: base.side,
                side_index: base.side_index,
                inst_id: io.inst_id,
            }
        } else {
            BridgeInstOrigin::PreparedSynthetic {
                side: base.side,
                side_index: base.side_index,
            }
        }
    }
}

impl OriginProjector {
    fn map_side_slot(
        host_slots: &[ModuleIndex],
        guest_slots: &[ModuleIndex],
        side: BridgeSide,
        side_index: u32,
    ) -> Option<ModuleIndex> {
        let i = usize::try_from(side_index).ok()?;
        match side {
            BridgeSide::Host => host_slots.get(i).copied(),
            BridgeSide::Guest => guest_slots.get(i).copied(),
        }
    }

    fn is_abc_class(&self, snap: &Snapshot, merged_cid: ClassId) -> bool {
        match self {
            Self::Single {
                module,
                base_classes,
                ..
            } => {
                merged_cid.raw() < *base_classes
                    && snap
                        .modules
                        .get(module.index())
                        .is_some_and(|m| m.kind == erek_pkg::BytecodeKind::Abc)
            }
            Self::Merged { origins, mod_slots } => origins
                .class_origin(merged_cid)
                .and_then(|co| mod_slots.get(co.module_index as usize))
                .and_then(|slot| snap.modules.get(slot.index()))
                .is_some_and(|m| {
                    co_in_bounds_class(origins, merged_cid, m)
                        && m.kind == erek_pkg::BytecodeKind::Abc
                }),
            Self::Hybrid {
                linked,
                host_slots,
                guest_slots,
                ..
            } => match linked.resolve_class(merged_cid) {
                BridgeClassOrigin::Input {
                    side, side_index, ..
                } => Self::map_side_slot(host_slots, guest_slots, side, side_index)
                    .and_then(|slot| snap.modules.get(slot.index()))
                    .is_some_and(|m| m.kind == erek_pkg::BytecodeKind::Abc),
                BridgeClassOrigin::PreparedSynthetic { .. }
                | BridgeClassOrigin::BridgeSynthetic => false,
            },
        }
    }

    fn resolve_func(&self, snap: &Snapshot, merged_fid: FuncId) -> Option<FuncRef> {
        match self {
            Self::Single {
                module, base_funcs, ..
            } => (merged_fid.raw() < *base_funcs).then_some(FuncRef {
                snapshot: snap.id,
                module: *module,
                index: merged_fid.raw(),
            }),
            Self::Merged { origins, mod_slots } => {
                let fo = origins.func_origin(merged_fid)?;
                let mod_idx = *mod_slots.get(fo.module_index as usize)?;
                let base_mod = snap.modules.get(mod_idx.index())?;
                (fo.func_id.index() < base_mod.ir.functions.len()).then_some(FuncRef {
                    snapshot: snap.id,
                    module: mod_idx,
                    index: fo.func_id.raw(),
                })
            }
            Self::Hybrid {
                linked,
                host_slots,
                guest_slots,
                ..
            } => match linked.resolve_func(merged_fid) {
                BridgeFuncOrigin::Input {
                    side,
                    side_index,
                    func_id,
                } => {
                    let mod_idx = Self::map_side_slot(host_slots, guest_slots, side, side_index)?;
                    let base_mod = snap.modules.get(mod_idx.index())?;
                    (func_id.index() < base_mod.ir.functions.len()).then_some(FuncRef {
                        snapshot: snap.id,
                        module: mod_idx,
                        index: func_id.raw(),
                    })
                }
                BridgeFuncOrigin::PreparedSynthetic { .. } | BridgeFuncOrigin::BridgeSynthetic => {
                    None
                }
            },
        }
    }

    fn resolve_real_inst(&self, snap: &Snapshot, merged_iid: InstId) -> Option<InstRef> {
        let (mod_idx, local_iid) = match self {
            Self::Single {
                module, base_insts, ..
            } => {
                if merged_iid.raw() >= *base_insts {
                    return None;
                }
                (*module, merged_iid)
            }
            Self::Merged { origins, mod_slots } => {
                let io = origins.inst_origin(merged_iid)?;
                let mod_idx = *mod_slots.get(io.module_index as usize)?;
                (mod_idx, io.inst_id)
            }
            Self::Hybrid {
                linked,
                host_slots,
                guest_slots,
                ..
            } => match linked.resolve_inst(merged_iid) {
                BridgeInstOrigin::Input {
                    side,
                    side_index,
                    inst_id,
                } => {
                    let mod_idx = Self::map_side_slot(host_slots, guest_slots, side, side_index)?;
                    (mod_idx, inst_id)
                }
                BridgeInstOrigin::PreparedSynthetic { .. } | BridgeInstOrigin::BridgeSynthetic => {
                    return None;
                }
            },
        };
        let base_mod = snap.modules.get(mod_idx.index())?;
        if local_iid.index() >= base_mod.ir.insts.len() {
            return None;
        }
        let local_fid = base_mod.owning_func(local_iid)?;
        Some(InstRef {
            func: FuncRef {
                snapshot: snap.id,
                module: mod_idx,
                index: local_fid.raw(),
            },
            inst: local_iid.raw(),
        })
    }

    fn classify_synthetic_kind(&self, merged_iid: InstId) -> SyntheticStepKind {
        match self {
            Self::Single { .. } | Self::Merged { .. } => SyntheticStepKind::LifecycleHarness,
            Self::Hybrid {
                linked,
                post_bridge_insts,
                ..
            } => match linked.resolve_inst(merged_iid) {
                BridgeInstOrigin::PreparedSynthetic { .. } => SyntheticStepKind::PlatformPrepare,
                BridgeInstOrigin::BridgeSynthetic if merged_iid.raw() < *post_bridge_insts => {
                    SyntheticStepKind::CrossVmBridge
                }
                BridgeInstOrigin::BridgeSynthetic | BridgeInstOrigin::Input { .. } => {
                    SyntheticStepKind::LifecycleHarness
                }
            },
        }
    }
}

fn co_in_bounds_class(
    origins: &ModuleOriginMap,
    merged_cid: ClassId,
    base_mod: &super::snapshot::SnapshotModule,
) -> bool {
    origins
        .class_origin(merged_cid)
        .is_some_and(|co| co.class_id.index() < base_mod.ir.classes.len())
}

struct PreparedBlockContext {
    owner_func_for_inst: Vec<u32>,
    prev_real_for_synth: std::collections::BTreeMap<u32, InstRef>,
}

impl PreparedBlockContext {
    fn build(prepared_ir: &Module, snap: &Snapshot, proj: &OriginProjector) -> Self {
        let mut owner_func_for_inst = vec![UNOWNED_FUNC_INDEX; prepared_ir.insts.len()];
        let mut prev_real_for_synth = std::collections::BTreeMap::new();
        for (fi, fd) in prepared_ir.functions.iter().enumerate() {
            let f_raw = fi as u32;
            for &bid in &fd.blocks {
                let Some(bb) = prepared_ir.block(bid) else {
                    continue;
                };
                let mut last_real: Option<InstRef> = None;
                for &iid in &bb.insts {
                    if let Some(slot) = owner_func_for_inst.get_mut(iid.index()) {
                        *slot = f_raw;
                    }
                    if let Some(real) = proj.resolve_real_inst(snap, iid) {
                        last_real = Some(real);
                    } else if let Some(prev) = last_real {
                        prev_real_for_synth.insert(iid.raw(), prev);
                    }
                }
            }
        }
        Self {
            owner_func_for_inst,
            prev_real_for_synth,
        }
    }

    fn project_step(
        &self,
        prepared_ir: &Module,
        snap: &Snapshot,
        proj: &OriginProjector,
        merged_iid: InstId,
        fallback_op: Option<&str>,
        fallback_loc: Option<erek_ir::Loc>,
    ) -> ScopedTaintStep {
        let live_inst = prepared_ir.inst(merged_iid);
        let op = match fallback_op {
            Some(s) if !s.is_empty() => s.to_owned(),
            _ => live_inst.map_or_else(|| "<synthetic>".to_owned(), |i| op_variant_name(&i.op)),
        };
        let location = live_inst
            .and_then(|i| i.loc)
            .or(fallback_loc)
            .map(loc_report);

        if let Some(inst_ref) = proj.resolve_real_inst(snap, merged_iid) {
            let bytecode_span = snap
                .modules
                .get(inst_ref.func.module.index())
                .and_then(|m| m.bytecode_spans.as_ref())
                .and_then(|sp| sp.get(inst_ref.inst_id()))
                .map(|bs| ScopedBytecodeSpan::from_ir(snap.id, inst_ref.func.module, bs));
            return ScopedTaintStep {
                op,
                location,
                origin: StepOrigin::ModuleInst {
                    inst: inst_ref,
                    bytecode_span,
                },
            };
        }

        let synthetic_kind = proj.classify_synthetic_kind(merged_iid);
        let owner_raw = self
            .owner_func_for_inst
            .get(merged_iid.index())
            .copied()
            .unwrap_or(UNOWNED_FUNC_INDEX);
        let (enclosing_func, label) = if owner_raw != UNOWNED_FUNC_INDEX {
            let owner_fid = FuncId::new(owner_raw);
            let fn_label = prepared_ir
                .func(owner_fid)
                .and_then(|fd| prepared_ir.sym.resolve(fd.name))
                .unwrap_or("<synthetic>")
                .to_owned();
            (proj.resolve_func(snap, owner_fid), fn_label)
        } else {
            (None, "<synthetic>".to_owned())
        };
        let after_inst = self.prev_real_for_synth.get(&merged_iid.raw()).copied();

        ScopedTaintStep {
            op,
            location,
            origin: StepOrigin::Synthetic {
                synthetic_kind,
                enclosing_func,
                after_inst,
                label,
            },
        }
    }
}

fn op_variant_name(op: &erek_ir::Op) -> String {
    let dbg = format!("{op:?}");
    let end = dbg.find([' ', '{', '(']).unwrap_or(dbg.len());
    dbg[..end].to_owned()
}

fn validate_taint_config(cfg: &TaintConfig) -> Result<()> {
    if cfg.alias_rung > 2 {
        return Err(ErekError::new(
            ErrorStage::Config,
            ErrorCode::InvalidConfig,
            format!(
                "invalid alias_rung {} (expected 0, 1, or 2)",
                cfg.alias_rung
            ),
        ));
    }
    if cfg.pta_step_budget.is_some() && cfg.alias_rung < 2 {
        return Err(ErekError::new(
            ErrorStage::Config,
            ErrorCode::InvalidConfig,
            format!(
                "pta_step_budget requires alias_rung == 2, got {}",
                cfg.alias_rung
            ),
        ));
    }
    Ok(())
}

pub(crate) struct PendingScanRecord {
    summary: TaintScanSummary,
    findings: Vec<TaintFindingTrace>,
    reservation: MemoryReservation,
}

impl PendingScanRecord {
    pub(crate) fn into_scan_record(
        mut self,
        scan_id: ScanId,
        origin_job: Option<JobId>,
    ) -> Arc<ScanRecord> {
        self.summary.scan = scan_id;
        for f in &mut self.findings {
            f.finding.scan = scan_id;
        }
        Arc::new(ScanRecord {
            summary: self.summary,
            findings: self.findings.into_boxed_slice(),
            origin_job,
            _reservation: self.reservation,
        })
    }
}

/// Cache key identifying a prepared IR + [`erek_taint::platform::ModuleFacts`]
/// + [`OriginProjector`] bundle reusable across taint scans on the same [`Snapshot`].
#[derive(Clone)]
pub(crate) struct PreparedTaintKey {
    pub(crate) selected_slots: Box<[ModuleIndex]>,
    pub(crate) platform_model: Arc<dyn erek_taint::platform::TaintPlatformModel>,
    pub(crate) lifecycle_harness: bool,
    pub(crate) manifest_json: Option<Arc<str>>,
}

impl std::fmt::Debug for PreparedTaintKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedTaintKey")
            .field("selected_slots", &self.selected_slots)
            .field(
                "platform_model_addr",
                &(Arc::as_ptr(&self.platform_model) as *const () as usize),
            )
            .field("lifecycle_harness", &self.lifecycle_harness)
            .field(
                "manifest_len",
                &self.manifest_json.as_ref().map(|s| s.len()),
            )
            .finish()
    }
}

impl PartialEq for PreparedTaintKey {
    fn eq(&self, other: &Self) -> bool {
        self.selected_slots == other.selected_slots
            && self.lifecycle_harness == other.lifecycle_harness
            && self.manifest_json == other.manifest_json
            && std::ptr::addr_eq(
                Arc::as_ptr(&self.platform_model),
                Arc::as_ptr(&other.platform_model),
            )
    }
}

impl Eq for PreparedTaintKey {}

impl PreparedTaintKey {
    #[inline]
    pub(crate) fn is_cacheable(&self) -> bool {
        self.platform_model.is_stateless_for_session_cache()
    }

    #[inline]
    pub(crate) fn manifest_bytes(&self) -> u64 {
        self.manifest_json.as_ref().map_or(0, |s| s.len() as u64)
    }
}

/// Immutable prepared IR + [`erek_taint::platform::ModuleFacts`] + [`OriginProjector`]
/// artifact shared across taint scans matching a [`PreparedTaintKey`].
///
/// Embeds its own [`MemoryReservation`] directly inside the reference-counted
/// artifact so its resident footprint remains continuously charged to
/// [`AdmissionController`] for as long as any cache slot or in-flight taint
/// worker holds an [`Arc<PreparedTaintArtifact>`].
pub(crate) struct PreparedTaintArtifact {
    pub(crate) prepared: Arc<erek_taint::PreparedModule<'static>>,
    projector: OriginProjector,
    _reservation: MemoryReservation,
}

impl std::fmt::Debug for PreparedTaintArtifact {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedTaintArtifact")
            .field("reserved_bytes", &self._reservation.bytes())
            .finish()
    }
}

impl PreparedTaintArtifact {
    fn compute_approx_heap_bytes(
        prepared: &erek_taint::PreparedModule<'static>,
        projector: &OriginProjector,
        key: &PreparedTaintKey,
    ) -> u64 {
        (std::mem::size_of::<Self>() as u64)
            .saturating_add(key.manifest_bytes())
            .saturating_add(prepared.unshared_approx_heap_bytes())
            .saturating_add(projector.approx_heap_bytes())
            .max(256)
    }
}

/// Outcome of [`execute_taint_scan`] before registry scan-ID assignment and
/// optional [`PreparedTaintArtifact`] LRU cache insertion.
pub(crate) struct ExecutedTaintScan {
    pub(crate) pending: PendingScanRecord,
    pub(crate) cacheable_artifact: Option<Arc<PreparedTaintArtifact>>,
}

/// Validate `req.config` and compute the canonical [`PreparedTaintKey`] for `req`
/// against `snap` outside any registry lock.
pub(crate) fn resolve_prepared_taint_key(
    snap: &Snapshot,
    req: &TaintScanRequest,
) -> Result<PreparedTaintKey> {
    validate_taint_config(&req.config)?;
    let selected_slots: Vec<ModuleIndex> = match req.scope {
        TaintModuleScope::Single { module } => {
            let _ = snap.module(module)?;
            vec![module]
        }
        TaintModuleScope::AllLinked => {
            if snap.modules.is_empty() {
                return Err(ErekError::new(
                    ErrorStage::Taint,
                    ErrorCode::InvalidArgument,
                    "snapshot contains no bytecode modules",
                ));
            }
            (0..snap.modules.len())
                .map(|i| ModuleIndex::new(i as u32))
                .collect()
        }
    };

    let (platform_model, manifest_json) = if let [only_slot] = selected_slots.as_slice() {
        let base_mod = snap.module(*only_slot)?;
        let pm = req.config.platform_model.clone().unwrap_or_else(|| {
            if base_mod.kind.is_hbc() {
                erek_model_rn::rn_platform_model()
            } else {
                erek_model_ohos::ohos_platform_model()
            }
        });
        let manifest_json = req
            .config
            .manifest_json
            .as_deref()
            .map(Arc::<str>::from)
            .or_else(|| {
                base_mod
                    .module_json
                    .as_deref()
                    .and_then(|mj| std::str::from_utf8(mj).ok())
                    .map(Arc::<str>::from)
            });
        (pm, manifest_json)
    } else {
        let mut manifests: Vec<&str> = Vec::new();
        let mut has_abc = false;
        let mut has_hbc = false;
        for &slot in &selected_slots {
            let m = snap.module(slot)?;
            has_abc |= m.kind == erek_pkg::BytecodeKind::Abc;
            has_hbc |= m.kind.is_hbc();
            if let Some(mj) = m.module_json.as_deref()
                && let Ok(txt) = std::str::from_utf8(mj)
                && !manifests.contains(&txt)
            {
                manifests.push(txt);
            }
        }
        let manifest_json = match req.config.manifest_json.as_deref() {
            Some(s) => Some(Arc::<str>::from(s)),
            None if !manifests.is_empty() => Some(Arc::<str>::from(manifests.join("\n"))),
            None => None,
        };
        let uses_composite = req
            .config
            .platform_model
            .as_ref()
            .is_none_or(|pm| pm.leaf_models().is_some());
        let is_hybrid = has_abc && has_hbc && uses_composite;
        let pm = match &req.config.platform_model {
            Some(pm) => Arc::clone(pm),
            None if is_hybrid => rnoh_composite_model(),
            None if !has_abc && has_hbc => erek_model_rn::rn_platform_model(),
            None => erek_model_ohos::ohos_platform_model(),
        };
        (pm, manifest_json)
    };

    Ok(PreparedTaintKey {
        selected_slots: selected_slots.into_boxed_slice(),
        platform_model,
        lifecycle_harness: req.config.lifecycle_harness,
        manifest_json,
    })
}

fn build_prepared_taint_parts(
    snap: &Snapshot,
    key: &PreparedTaintKey,
    base_cfg: &TaintConfig,
    cancel: &CancelToken,
) -> Result<(erek_taint::PreparedModule<'static>, OriginProjector)> {
    let mut prep_cfg = base_cfg.clone();
    prep_cfg.platform_model = Some(Arc::clone(&key.platform_model));
    prep_cfg.lifecycle_harness = key.lifecycle_harness;
    prep_cfg.manifest_json = key.manifest_json.as_deref().map(str::to_owned);
    prep_cfg.cancel = Some(cancel.clone());

    let (prepared, projector) = if let [only_slot] = key.selected_slots.as_ref() {
        let base_mod = snap.module(*only_slot)?;
        let base_classes = u32::try_from(base_mod.ir.classes.len()).map_err(|_| {
            ErekError::new(
                ErrorStage::Taint,
                ErrorCode::ResourceLimit,
                "ClassId arena exceeds u32::MAX",
            )
        })?;
        let base_funcs = u32::try_from(base_mod.ir.functions.len()).map_err(|_| {
            ErekError::new(
                ErrorStage::Taint,
                ErrorCode::ResourceLimit,
                "FuncId arena exceeds u32::MAX",
            )
        })?;
        let base_insts = u32::try_from(base_mod.ir.insts.len()).map_err(|_| {
            ErekError::new(
                ErrorStage::Taint,
                ErrorCode::ResourceLimit,
                "InstId arena exceeds u32::MAX",
            )
        })?;
        let prep =
            erek_taint::PreparedModule::try_prepare_shared(Arc::clone(&base_mod.ir), &prep_cfg)
                .map_err(|e| ErekError::from_execution(ErrorStage::Taint, e))?;
        (
            prep,
            OriginProjector::Single {
                module: *only_slot,
                base_classes,
                base_funcs,
                base_insts,
            },
        )
    } else {
        let mut has_abc = false;
        let mut has_hbc = false;
        for &slot in key.selected_slots.iter() {
            let m = snap.module(slot)?;
            has_abc |= m.kind == erek_pkg::BytecodeKind::Abc;
            has_hbc |= m.kind.is_hbc();
        }
        let uses_composite = base_cfg
            .platform_model
            .as_ref()
            .is_none_or(|pm| pm.leaf_models().is_some());
        let is_hybrid = has_abc && has_hbc && uses_composite;

        if is_hybrid {
            let mut host_slots = Vec::new();
            let mut guest_slots = Vec::new();
            for &slot in key.selected_slots.iter() {
                let m = snap.module(slot)?;
                if m.kind == erek_pkg::BytecodeKind::Abc {
                    host_slots.push(slot);
                } else {
                    guest_slots.push(slot);
                }
            }
            let host_stream = host_slots.iter().filter_map(|&slot| {
                let m = snap.modules.get(slot.index())?;
                Some((m.name.clone(), (*m.ir).clone()))
            });
            let guest_stream = guest_slots.iter().filter_map(|&slot| {
                let m = snap.modules.get(slot.index())?;
                Some((m.name.clone(), (*m.ir).clone()))
            });
            let linked = rnoh_composite_platform()
                .try_link_bridge_modules(host_stream, guest_stream, Some(cancel))
                .map_err(|e| ErekError::from_execution(ErrorStage::Taint, e))?;
            let post_bridge_insts = u32::try_from(linked.module.insts.len()).unwrap_or(u32::MAX);
            let origin_snap = BridgeOriginSnapshot::from_linked(&linked);
            let prep = erek_taint::PreparedModule::try_prepare_owned(linked.module, &prep_cfg)
                .map_err(|e| ErekError::from_execution(ErrorStage::Taint, e))?;
            (
                prep,
                OriginProjector::Hybrid {
                    linked: origin_snap,
                    host_slots: host_slots.into_boxed_slice(),
                    guest_slots: guest_slots.into_boxed_slice(),
                    post_bridge_insts,
                },
            )
        } else {
            let all_hbc = !has_abc && has_hbc;
            let mut cancel_err: Option<ErekError> = None;
            let stream = key.selected_slots.iter().map_while(|&slot| {
                if let Err(e) = cancel.check() {
                    cancel_err = Some(ErekError::from_execution(ErrorStage::Taint, e));
                    return None;
                }
                let m = snap.modules.get(slot.index())?;
                Some((m.name.clone(), (*m.ir).clone()))
            });
            let use_rn_policy = all_hbc
                || std::ptr::addr_eq(
                    Arc::as_ptr(&key.platform_model),
                    Arc::as_ptr(&erek_model_rn::rn_platform_model()),
                );
            let spec_policy = if use_rn_policy {
                erek_model_rn::RN_SPECIFIER_POLICY
            } else {
                erek_model_ohos::OHOS_SPECIFIER_POLICY
            };
            let merged_res = erek_analysis::module_link::try_merge_ir_modules_with_origins(
                stream,
                &SpecifierPolicyChain::single(spec_policy),
            );
            if let Some(err) = cancel_err {
                return Err(err);
            }
            let merged = merged_res.map_err(|e| ErekError::from_execution(ErrorStage::Taint, e))?;
            let prep = erek_taint::PreparedModule::try_prepare_owned(merged.module, &prep_cfg)
                .map_err(|e| ErekError::from_execution(ErrorStage::Taint, e))?;
            (
                prep,
                OriginProjector::Merged {
                    origins: merged.origins,
                    mod_slots: key.selected_slots.clone(),
                },
            )
        }
    };

    Ok((prepared, projector))
}

/// Execute a taint scan completely outside any `Session` registry lock, reusing
/// a cached [`PreparedTaintArtifact`] when `cached` is `Some` and shrinking the
/// transient `AdmissionController` reservation down to the compact [`ScanRecord`]
/// footprint upon completion.
#[allow(
    clippy::too_many_arguments,
    reason = "internal worker entrypoint receives pre-looked-up snapshot, overlay, key, cache hit, and reclaim callback"
)]
pub(crate) fn execute_taint_scan(
    snap: &Snapshot,
    overlay: &DisplayOverlaySet,
    req: &TaintScanRequest,
    key: &PreparedTaintKey,
    cached: Option<Arc<PreparedTaintArtifact>>,
    cancel: CancelToken,
    admission: &AdmissionController,
    reclaim_prepared_caches: impl FnOnce(),
) -> Result<ExecutedTaintScan> {
    cancel
        .check()
        .map_err(|e| ErekError::from_execution(ErrorStage::Taint, e))?;

    let base_ir_bytes: u64 = key
        .selected_slots
        .iter()
        .filter_map(|s| snap.modules.get(s.index()))
        .map(|m| m.ir.approx_heap_bytes())
        .fold(0u64, u64::saturating_add);
    let mut reclaim_once = Some(reclaim_prepared_caches);
    let mut reserve_with_reclaim = |bytes: u64, purpose: &str| -> Result<MemoryReservation> {
        match admission.try_reserve(bytes, ErrorStage::Taint, purpose) {
            Ok(res) => Ok(res),
            Err(_) if reclaim_once.is_some() => {
                if let Some(reclaim) = reclaim_once.take() {
                    reclaim();
                }
                admission.try_reserve(bytes, ErrorStage::Taint, purpose)
            }
            Err(err) => Err(err),
        }
    };

    let scratch_est = base_ir_bytes.saturating_mul(2).max(4096);

    let mut run_cfg = req.config.clone();
    run_cfg.platform_model = Some(Arc::clone(&key.platform_model));
    run_cfg.lifecycle_harness = key.lifecycle_harness;
    run_cfg.manifest_json = key.manifest_json.as_deref().map(str::to_owned);
    run_cfg.cancel = Some(cancel.clone());

    struct FreshPrepared {
        prepared: Arc<erek_taint::PreparedModule<'static>>,
        projector: OriginProjector,
        artifact_res: MemoryReservation,
    }

    enum ActivePrepared {
        Cached(Arc<PreparedTaintArtifact>),
        Fresh(Box<FreshPrepared>),
    }

    let (active, mut reservation) = match cached {
        Some(hit) => match reserve_with_reclaim(scratch_est, "taint_scan_scratch") {
            Ok(scratch_res) => (ActivePrepared::Cached(hit), scratch_res),
            Err(err) if err.is_admission_rejected() => {
                // Release our local Arc<PreparedTaintArtifact> handle (freeing its
                // embedded reservation when no other concurrent worker holds it) and
                // retry via the 3x cold-miss budget so a warm cache entry never
                // causes AdmissionRejected when a cold session would succeed.
                drop(hit);
                let artifact_res =
                    reserve_with_reclaim(base_ir_bytes.max(256), "prepared_taint_artifact")?;
                let scratch_res = reserve_with_reclaim(scratch_est, "taint_scan_scratch")?;
                let (prepared, projector) =
                    build_prepared_taint_parts(snap, key, &req.config, &cancel)?;
                (
                    ActivePrepared::Fresh(Box::new(FreshPrepared {
                        prepared: Arc::new(prepared),
                        projector,
                        artifact_res,
                    })),
                    scratch_res,
                )
            }
            Err(err) => return Err(err),
        },
        None => {
            let artifact_res =
                reserve_with_reclaim(base_ir_bytes.max(256), "prepared_taint_artifact")?;
            let scratch_res = reserve_with_reclaim(scratch_est, "taint_scan_scratch")?;
            let (prepared, projector) =
                build_prepared_taint_parts(snap, key, &req.config, &cancel)?;
            (
                ActivePrepared::Fresh(Box::new(FreshPrepared {
                    prepared: Arc::new(prepared),
                    projector,
                    artifact_res,
                })),
                scratch_res,
            )
        }
    };
    let (prepared, projector): (&erek_taint::PreparedModule<'static>, &OriginProjector) =
        match &active {
            ActivePrepared::Cached(hit) => (&hit.prepared, &hit.projector),
            ActivePrepared::Fresh(fresh) => (&fresh.prepared, &fresh.projector),
        };

    let outcome = erek_taint::try_run_taint_prepared(prepared, &run_cfg)
        .map_err(|e| ErekError::from_execution(ErrorStage::Taint, e))?;
    let completion = CompletionReport::from(outcome.completion);
    let report = outcome.value;

    let overlay_epoch = if req.use_display_overlay {
        overlay.epoch
    } else {
        0
    };
    let placeholder_scan = ScanId::from_raw(std::num::NonZeroU64::MIN);
    let mut findings = Vec::with_capacity(report.hits.len());
    if !report.hits.is_empty() {
        let prepared_ir = prepared.module();
        let block_ctx = PreparedBlockContext::build(prepared_ir, snap, projector);
        let active_nc = if req.use_display_overlay {
            overlay.name_cache().filter(|nc| !nc.is_empty())
        } else {
            None
        };
        let scope_masks = active_nc.map(|nc| {
            let mut allowed_class = nc.covered_classes(prepared_ir);
            for (ci, flag) in allowed_class.iter_mut().enumerate() {
                if *flag && !projector.is_abc_class(snap, ClassId::new(ci as u32)) {
                    *flag = false;
                }
            }
            class_scope_masks(prepared_ir, &allowed_class)
        });

        for (hi, h) in report.hits.iter().enumerate() {
            let finding = FindingRef {
                scan: placeholder_scan,
                index: hi as u32,
            };
            let seed_allowed = scope_masks
                .as_ref()
                .is_some_and(|(funcs, _)| funcs.get(h.seed.0.index()).copied().unwrap_or(false));
            let sink_allowed = scope_masks
                .as_ref()
                .is_some_and(|(_, insts)| insts.get(h.call.index()).copied().unwrap_or(false));
            let seed_nc = seed_allowed.then_some(active_nc).flatten();
            let sink_nc = sink_allowed.then_some(active_nc).flatten();

            let seed_func_ref = projector.resolve_func(snap, h.seed.0);
            let seed_fn_name = if let Some(fref) = seed_func_ref
                && req.use_display_overlay
                && let Some(base_mod) = snap.modules.get(fref.module.index())
            {
                overlay.func_display_name(fref.module, base_mod, fref.func_id())
            } else if let Some(nc) = seed_nc
                && let Some(restored) = nc.symbolicate_function(prepared_ir, h.seed.0)
            {
                restored
            } else {
                raw_func_name(prepared_ir, h.seed.0)
            };

            let sink_site =
                block_ctx.project_step(prepared_ir, snap, projector, h.call, None, h.loc);
            let path = h
                .path
                .iter()
                .map(|s| {
                    block_ctx.project_step(prepared_ir, snap, projector, s.inst, Some(&s.op), s.loc)
                })
                .collect();

            findings.push(TaintFindingTrace {
                finding,
                sink: h.sink.clone(),
                position: h.position.clone(),
                fact: render_fact(prepared_ir, &h.fact, sink_nc),
                seed: ScopedSeed {
                    func: seed_func_ref,
                    function_name: seed_fn_name,
                    fact: render_seed_fact(prepared_ir, &h.seed.1, seed_nc),
                },
                sink_site,
                path,
            });
        }
    }

    let alias_rung_used = report.alias_rung_used;
    let pta_root_sliced = report.pta_root_sliced;
    let ifds_steps = report.ifds_steps as u64;
    let ifds_capped = report.ifds_capped;
    let path_edges = report.path_edges as u64;
    let gap_sites_resolved = report.gap_sites_resolved;
    let gap_sites_unresolved = report.gap_sites_unresolved;

    // Eagerly release the IFDS solver report before shrinking the transient
    // scan reservation down to the retained finding records.
    drop(report);

    let mut active_opt = Some(active);
    let retained_bytes = estimate_findings_bytes(&findings);
    if let Err(err) = reservation.try_resize(retained_bytes, ErrorStage::Taint, "scan_record") {
        if err.is_admission_rejected() {
            // When retained finding traces exceed the 2x transient solver scratch
            // reservation, release our local prepared artifact handle (and reclaim
            // any remaining snapshot prepared-taint caches) before retrying resize
            // so a warm cache hit never fails a completed scan that fits without
            // retaining the prepared artifact.
            drop(active_opt.take());
            if let Some(reclaim) = reclaim_once.take() {
                reclaim();
            }
            reservation.try_resize(retained_bytes, ErrorStage::Taint, "scan_record")?;
        } else {
            return Err(err);
        }
    }

    let max_single_cache = (admission.soft_budget_bytes() / 2).max(1);
    let cacheable_artifact = match active_opt {
        None => None,
        Some(ActivePrepared::Cached(hit)) => {
            if reclaim_once.is_some() && key.is_cacheable() {
                Some(hit)
            } else {
                drop(hit);
                None
            }
        }
        Some(ActivePrepared::Fresh(fresh)) => {
            let FreshPrepared {
                prepared,
                projector,
                mut artifact_res,
            } = *fresh;
            let artifact_bytes =
                PreparedTaintArtifact::compute_approx_heap_bytes(&prepared, &projector, key);
            if key.is_cacheable() && artifact_bytes <= max_single_cache {
                let resized = if artifact_res
                    .try_resize(artifact_bytes, ErrorStage::Taint, "prepared_taint_artifact")
                    .is_ok()
                {
                    true
                } else if let Some(reclaim) = reclaim_once.take() {
                    reclaim();
                    artifact_res
                        .try_resize(artifact_bytes, ErrorStage::Taint, "prepared_taint_artifact")
                        .is_ok()
                } else {
                    false
                };
                if resized {
                    Some(Arc::new(PreparedTaintArtifact {
                        prepared,
                        projector,
                        _reservation: artifact_res,
                    }))
                } else {
                    drop((prepared, projector, artifact_res));
                    None
                }
            } else {
                drop((prepared, projector, artifact_res));
                None
            }
        }
    };

    let summary = TaintScanSummary {
        scan: placeholder_scan,
        snapshot: snap.id,
        scope: req.scope,
        overlay_epoch,
        completion,
        finding_count: findings.len(),
        alias_rung_used,
        pta_root_sliced,
        ifds_steps,
        ifds_capped,
        path_edges,
        gap_sites_resolved,
        gap_sites_unresolved,
        approx_heap_bytes: retained_bytes,
    };

    Ok(ExecutedTaintScan {
        pending: PendingScanRecord {
            summary,
            findings,
            reservation,
        },
        cacheable_artifact,
    })
}

fn estimate_findings_bytes(findings: &[TaintFindingTrace]) -> u64 {
    let mut total = (std::mem::size_of::<ScanRecord>() as u64).saturating_add(
        (findings.len() as u64).saturating_mul(std::mem::size_of::<TaintFindingTrace>() as u64),
    );
    for f in findings {
        total = total
            .saturating_add(f.sink.capacity() as u64)
            .saturating_add(f.position.capacity() as u64)
            .saturating_add(f.fact.capacity() as u64)
            .saturating_add(f.seed.function_name.capacity() as u64)
            .saturating_add(f.seed.fact.capacity() as u64)
            .saturating_add(f.sink_site.op.capacity() as u64)
            .saturating_add(
                (f.path.capacity() as u64)
                    .saturating_mul(std::mem::size_of::<ScopedTaintStep>() as u64),
            );
        if let StepOrigin::Synthetic { label, .. } = &f.sink_site.origin {
            total = total.saturating_add(label.capacity() as u64);
        }
        for step in &f.path {
            total = total.saturating_add(step.op.capacity() as u64);
            if let StepOrigin::Synthetic { label, .. } = &step.origin {
                total = total.saturating_add(label.capacity() as u64);
            }
        }
    }
    total.max(256)
}
