//! Terminal-free diagnostic & phase-timing observers and caller-owned Rayon
//! thread-pool configuration (`ADR-27`, `#125`, `#148`).
//!
//! `erek` never writes to `stdout` or `stderr` and never installs a global
//! Rayon pool. Callers that want forensic recovery diagnostics or phase wall-clock
//! telemetry pass a [`PipelineObserver`] implementation (such as
//! [`CollectedDiagnostics`]), and callers that want isolated worker threads
//! construct a [`PoolConfig`].

use std::sync::OnceLock;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::error::{ErekError, ErrorCode, ErrorStage, Result};

/// Default worker thread stack size (`8 MiB`) for caller-built Rayon pools.
pub const DEFAULT_WORKER_STACK_BYTES: usize = 8 * 1024 * 1024;

/// Structured warning emitted during `DecodeMode::Forensic` container/method recovery.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForensicWarning {
    /// Logical module name.
    pub module: String,
    /// Container/file provenance chain.
    pub provenance: String,
    /// Subsystem/category tag (e.g. `"footer_hash"`, `"method_body"`, `"function_body"`).
    pub kind: String,
    /// Optional byte/entity offset within the payload.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub offset: Option<usize>,
    /// Human-readable diagnostic description.
    pub message: String,
}

impl ForensicWarning {
    /// Format this warning in the canonical single-line diagnostic representation
    /// (`warning: <module> (<provenance>): forensic decode [<kind>]: <message>`).
    #[must_use]
    pub fn format_line(&self) -> String {
        match self.offset {
            Some(off) => format!(
                "warning: {} ({}): forensic decode [{} @ {off:#x}]: {}",
                self.module, self.provenance, self.kind, self.message,
            ),
            None => format!(
                "warning: {} ({}): forensic decode [{}]: {}",
                self.module, self.provenance, self.kind, self.message,
            ),
        }
    }
}

/// Wall-clock duration of one pipeline phase (`decode`, `lift`, `decompile`, `analyze`, `taint`, `rewrite`, `check`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhaseTiming {
    /// Logical module or input label.
    pub label: String,
    /// Pipeline phase tag.
    pub phase: &'static str,
    /// Measured wall-clock duration.
    pub elapsed: Duration,
}

impl PhaseTiming {
    /// Format this phase timing in the canonical single-line representation
    /// (`timing: <label>: <phase> <ms>ms`).
    #[must_use]
    pub fn format_line(&self) -> String {
        format!(
            "timing: {}: {} {:.3}ms",
            self.label,
            self.phase,
            self.elapsed.as_secs_f64() * 1_000.0,
        )
    }
}

/// Observer sink receiving structured forensic warnings and optional phase timings
/// during `erek` pipeline execution without writing to process streams.
pub trait PipelineObserver {
    /// Whether pipeline stages should measure and report [`PhaseTiming`] events.
    fn wants_timings(&self) -> bool {
        false
    }

    /// Receive one structured [`ForensicWarning`].
    fn on_forensic_warning(&mut self, warning: ForensicWarning) {
        let _ = warning;
    }

    /// Receive one measured [`PhaseTiming`].
    fn on_phase_timing(&mut self, timing: PhaseTiming) {
        let _ = timing;
    }
}

/// Zero-overhead no-op [`PipelineObserver`] discarding warnings and timings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NoopObserver;

impl PipelineObserver for NoopObserver {}

/// In-memory [`PipelineObserver`] collecting [`ForensicWarning`]s and optional
/// [`PhaseTiming`]s into owned vectors for programmatic inspection.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CollectedDiagnostics {
    /// Whether [`PhaseTiming`] events should be recorded.
    pub record_timings: bool,
    /// Ordered forensic warnings emitted during execution.
    pub warnings: Vec<ForensicWarning>,
    /// Ordered phase timings emitted during execution (populated when `record_timings` is `true`).
    pub timings: Vec<PhaseTiming>,
}

impl CollectedDiagnostics {
    /// Construct a [`CollectedDiagnostics`] collector with `record_timings = false`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            record_timings: false,
            warnings: Vec::new(),
            timings: Vec::new(),
        }
    }

    /// Construct a [`CollectedDiagnostics`] collector that also records [`PhaseTiming`]s.
    #[must_use]
    pub const fn with_timings() -> Self {
        Self {
            record_timings: true,
            warnings: Vec::new(),
            timings: Vec::new(),
        }
    }
}

impl PipelineObserver for CollectedDiagnostics {
    fn wants_timings(&self) -> bool {
        self.record_timings
    }

    fn on_forensic_warning(&mut self, warning: ForensicWarning) {
        self.warnings.push(warning);
    }

    fn on_phase_timing(&mut self, timing: PhaseTiming) {
        if self.record_timings {
            self.timings.push(timing);
        }
    }
}

/// Execution options shared across read-only `erek` inspection & analysis pipelines.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExecOptions {
    /// Enable best-effort `DecodeMode::Forensic` recovery on corrupt containers/bodies.
    pub forensic: bool,
}

/// Caller-owned Rayon worker thread-pool configuration (`ADR-27`, `#125`).
///
/// Builds an isolated [`rayon::ThreadPool`] rather than mutating Rayon's global pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolConfig {
    /// Optional worker thread count (`None` uses Rayon's default CPU/environment count; `Some(0)` is rejected).
    pub jobs: Option<usize>,
    /// Per-worker stack size in bytes (defaults to [`DEFAULT_WORKER_STACK_BYTES`] = `8 MiB`).
    pub stack_size_bytes: usize,
}

impl Default for PoolConfig {
    fn default() -> Self {
        Self {
            jobs: None,
            stack_size_bytes: DEFAULT_WORKER_STACK_BYTES,
        }
    }
}

impl PoolConfig {
    /// Construct the default [`PoolConfig`] (`8 MiB` worker stacks, automatic thread count).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            jobs: None,
            stack_size_bytes: DEFAULT_WORKER_STACK_BYTES,
        }
    }

    /// Override the worker thread count (`0` will return [`ErrorCode::InvalidArgument`] when built).
    #[must_use]
    pub const fn with_jobs(mut self, jobs: Option<usize>) -> Self {
        self.jobs = jobs;
        self
    }

    /// Override the per-worker stack size in bytes.
    #[must_use]
    pub const fn with_stack_size_bytes(mut self, stack_size_bytes: usize) -> Self {
        self.stack_size_bytes = stack_size_bytes;
        self
    }

    /// Materialize a dedicated [`rayon::ThreadPool`] from this configuration.
    pub fn build_pool(self) -> Result<rayon::ThreadPool> {
        if self.jobs == Some(0) {
            return Err(ErekError::new(
                ErrorStage::Config,
                ErrorCode::InvalidArgument,
                "jobs must be at least 1",
            ));
        }
        let mut builder = rayon::ThreadPoolBuilder::new().stack_size(self.stack_size_bytes);
        if let Some(jobs) = self.jobs {
            builder = builder.num_threads(jobs);
        }
        builder.build().map_err(|e| {
            ErekError::new(
                ErrorStage::Io,
                ErrorCode::Internal,
                format!("failed to initialize worker thread pool: {e}"),
            )
            .with_source(e)
        })
    }

    /// Build the configured [`rayon::ThreadPool`] and run `op` inside `pool.install(...)`.
    pub fn install<R: Send>(&self, op: impl FnOnce() -> Result<R> + Send) -> Result<R> {
        let pool = self.build_pool()?;
        pool.install(op)
    }

    /// Execute `op` inside an isolated `jobs`-sized `8 MiB`-stack pool when
    /// `jobs` is `Some(n)`. When `jobs` is `None`, runs `op` directly inside the
    /// caller's active Rayon pool if already executing inside one (such as a
    /// [`PoolConfig::install`] scope), or installs into `erek`'s lazily
    /// initialized `8 MiB`-stack shared fallback pool otherwise (never touching
    /// Rayon's global pool).
    ///
    /// Callers waiting on asynchronous `erek::session::Session` background jobs
    /// must not call `Session::wait_job` from inside `SHARED_POOL`.
    pub fn run_with_jobs<R: Send>(
        jobs: Option<usize>,
        op: impl FnOnce() -> Result<R> + Send,
    ) -> Result<R> {
        if jobs.is_some() {
            return Self::new().with_jobs(jobs).install(op);
        }
        if rayon::current_thread_index().is_some() {
            return op();
        }
        static SHARED_POOL: OnceLock<std::result::Result<rayon::ThreadPool, String>> =
            OnceLock::new();
        let pool = SHARED_POOL
            .get_or_init(|| Self::new().build_pool().map_err(|e| e.to_string()))
            .as_ref()
            .map_err(|msg| ErekError::new(ErrorStage::Io, ErrorCode::Internal, msg.clone()))?;
        pool.install(op)
    }
}
