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
        self.build_pool_preserve_cause()
            .map_err(|e| e.to_erek_error())
    }

    pub(crate) fn build_pool_preserve_cause(
        self,
    ) -> std::result::Result<rayon::ThreadPool, CachedPoolInitError> {
        if self.jobs == Some(0) {
            return Err(CachedPoolInitError {
                stage: ErrorStage::Config,
                code: ErrorCode::InvalidArgument,
                message: "jobs must be at least 1".to_owned(),
                cause: None,
            });
        }
        let mut builder = rayon::ThreadPoolBuilder::new().stack_size(self.stack_size_bytes);
        if let Some(jobs) = self.jobs {
            builder = builder.num_threads(jobs);
        }
        builder.build().map_err(|e| {
            let arc_err: std::sync::Arc<dyn std::error::Error + Send + Sync + 'static> =
                std::sync::Arc::new(e);
            CachedPoolInitError {
                stage: ErrorStage::Io,
                code: ErrorCode::Internal,
                message: format!("failed to initialize worker thread pool: {arc_err}"),
                cause: Some(arc_err),
            }
        })
    }

    /// Build the configured [`rayon::ThreadPool`] and run `op` inside `pool.install(...)`.
    pub fn install<R: Send>(&self, op: impl FnOnce() -> Result<R> + Send) -> Result<R> {
        let pool = self.build_pool()?;
        pool.install(op)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct CachedPoolInitError {
    stage: ErrorStage,
    code: ErrorCode,
    message: String,
    cause: Option<std::sync::Arc<dyn std::error::Error + Send + Sync + 'static>>,
}

impl CachedPoolInitError {
    pub(crate) fn to_erek_error(&self) -> ErekError {
        let err = ErekError::new(self.stage, self.code, self.message.clone());
        match &self.cause {
            Some(cause) => err.with_shared_source(std::sync::Arc::clone(cause)),
            None => err,
        }
    }
}

fn shared_fallback_pool()
-> std::result::Result<&'static rayon::ThreadPool, &'static CachedPoolInitError> {
    static SHARED_POOL: OnceLock<std::result::Result<rayon::ThreadPool, CachedPoolInitError>> =
        OnceLock::new();
    SHARED_POOL
        .get_or_init(|| PoolConfig::new().build_pool_preserve_cause())
        .as_ref()
}

/// Object-safe [`erek_ir::exec::Executor`] adapter backed by a caller-owned
/// [`rayon::ThreadPool`] or `erek`'s ambient / `8 MiB`-stack shared fallback
/// pool without ever touching Rayon's process-global pool (`ADR-27`, `#166`).
#[derive(Clone, Copy, Debug, Default)]
pub struct PoolExec<'a> {
    pool: Option<&'a rayon::ThreadPool>,
}

impl PoolExec<'static> {
    /// Ambient [`PoolExec`] reusing the caller's active Rayon pool when already
    /// installed inside one, or `erek`'s `8 MiB`-stack shared fallback pool
    /// otherwise.
    pub const AMBIENT: Self = Self { pool: None };

    /// Construct an ambient [`PoolExec`].
    #[must_use]
    pub const fn ambient() -> Self {
        Self { pool: None }
    }
}

impl<'a> PoolExec<'a> {
    /// Bind this [`PoolExec`] to an explicit [`rayon::ThreadPool`].
    #[must_use]
    pub const fn with_pool(pool: &'a rayon::ThreadPool) -> Self {
        Self { pool: Some(pool) }
    }
}

impl erek_ir::exec::Executor for PoolExec<'_> {
    fn parallelism(&self) -> usize {
        if let Some(pool) = self.pool {
            return pool.current_num_threads().max(1);
        }
        if rayon::current_thread_index().is_some() {
            return rayon::current_num_threads().max(1);
        }
        shared_fallback_pool().map_or(1, |pool| pool.current_num_threads().max(1))
    }

    fn for_each_chunk(&self, num_chunks: usize, run_chunk: &(dyn Fn(usize) + Sync)) {
        use rayon::prelude::*;

        if num_chunks == 0 {
            return;
        }
        if num_chunks == 1 {
            run_chunk(0);
            return;
        }
        if let Some(pool) = self.pool {
            pool.install(|| (0..num_chunks).into_par_iter().for_each(run_chunk));
            return;
        }
        if rayon::current_thread_index().is_some() {
            (0..num_chunks).into_par_iter().for_each(run_chunk);
            return;
        }
        match shared_fallback_pool() {
            Ok(pool) => pool.install(|| (0..num_chunks).into_par_iter().for_each(run_chunk)),
            Err(_) => {
                for ci in 0..num_chunks {
                    run_chunk(ci);
                }
            }
        }
    }
}

impl PoolConfig {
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
        let pool = shared_fallback_pool().map_err(CachedPoolInitError::to_erek_error)?;
        pool.install(op)
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error as _;

    use super::*;

    #[test]
    fn pool_exec_dispatches_chunks_and_matches_serial_verify_module() {
        use erek_ir::exec::{Executor, map_ordered};
        use erek_ir::{
            BinOp, Dialect, FrameAbi, FuncBuilder, FunctionKind, Module, Op, Ty, verify_module,
            verify_module_with_exec,
        };

        let pool = PoolConfig::new()
            .with_jobs(Some(3))
            .build_pool()
            .expect("build 3-worker pool");
        let exec = PoolExec::with_pool(&pool);
        let dyn_exec: &dyn Executor = &exec;
        assert_eq!(dyn_exec.parallelism(), 3);

        let nums: Vec<u32> = (0..200).collect();
        let mapped = map_ordered(dyn_exec, &nums, 16, |idx, &v| (idx as u32, v * 2));
        for (i, &(idx, doubled)) in mapped.iter().enumerate() {
            assert_eq!(idx, i as u32);
            assert_eq!(doubled, (i as u32) * 2);
        }

        // Ambient executor outside an active pool uses `SHARED_POOL` cleanly.
        let ambient_mapped = map_ordered(&PoolExec::AMBIENT, &nums, 16, |_, &v| v + 1);
        assert_eq!(ambient_mapped.len(), 200);
        assert_eq!(ambient_mapped[199], 200);

        let mut module = Module::new();
        for fi in 0..96u32 {
            let fname = module.sym.intern(&format!("f_{fi}"));
            let mut b = FuncBuilder::new(
                &mut module,
                fname,
                FunctionKind::Function,
                Dialect::DynamicEcma,
                FrameAbi::DYNAMIC_DEFAULT,
                &[Ty::Any, Ty::Any, Ty::Any, Ty::Any, Ty::Any],
            );
            let lhs = b.param(3).expect("p3");
            let rhs = b.param(4).expect("p4");
            let sum = b.emit_val(
                Op::BinaryOp {
                    op: BinOp::Add,
                    lhs,
                    rhs,
                },
                Ty::Any,
            );
            b.ret(Some(sum));
            let _ = b.finish();
        }
        let serial_report = verify_module(&module);
        let par_report = verify_module_with_exec(&module, dyn_exec);
        assert!(serial_report.is_ok());
        assert_eq!(par_report, serial_report);
    }

    #[test]
    fn cached_pool_init_error_preserves_direct_rayon_thread_pool_build_error_downcast() {
        let build_err = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .spawn_handler(|_| {
                Err(std::io::Error::new(
                    std::io::ErrorKind::WouldBlock,
                    "simulated thread spawn failure",
                ))
            })
            .build()
            .expect_err("custom spawn_handler must return ThreadPoolBuildError");
        let arc_err: std::sync::Arc<dyn std::error::Error + Send + Sync + 'static> =
            std::sync::Arc::new(build_err);
        let cached = CachedPoolInitError {
            stage: ErrorStage::Io,
            code: ErrorCode::Internal,
            message: format!("failed to initialize worker thread pool: {arc_err}"),
            cause: Some(arc_err),
        };

        for _ in 0..2 {
            let err = cached.to_erek_error();
            assert_eq!(err.stage(), ErrorStage::Io);
            assert_eq!(err.code(), ErrorCode::Internal);
            let rayon_src = err
                .source()
                .expect("ErekError::source must return immediate cause");
            assert!(
                rayon_src
                    .downcast_ref::<rayon::ThreadPoolBuildError>()
                    .is_some(),
                "immediate source must downcast to rayon::ThreadPoolBuildError"
            );
            let io_src = rayon_src
                .source()
                .and_then(|s| s.downcast_ref::<std::io::Error>())
                .expect("second hop must downcast to std::io::Error");
            assert_eq!(io_src.kind(), std::io::ErrorKind::WouldBlock);
        }
    }
}
