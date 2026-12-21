//! Soft-memory [`AdmissionController`] and RAII [`MemoryReservation`] guards
//! keeping interactive `erek::session::Session` memory bounded beneath shared
//! host ceilings (`#148`).
//!
//! Uses `u64` byte accounting protected by a poison-recovering [`Mutex`] (zero
//! `AtomicU64` platform restriction across 32-bit targets and zero `unwrap()`).

use std::sync::{Arc, Mutex, MutexGuard};

use serde::{Deserialize, Serialize};

use crate::error::{ErekError, ErrorCode, ErrorStage, Result};

/// Default soft memory budget on 64-bit targets (`22 GiB`, safely inside the
/// `20–24 GiB` interactive target under `refmon3`'s `28 GiB / 32 GiB` `erek.slice`).
#[cfg(target_pointer_width = "64")]
pub const DEFAULT_SOFT_MEMORY_BUDGET_BYTES: u64 = 22 * 1024 * 1024 * 1024;

/// Default soft memory budget on 32-bit targets (`1,536 MiB`), fitting within a
/// 32-bit user-space virtual address ceiling.
#[cfg(not(target_pointer_width = "64"))]
pub const DEFAULT_SOFT_MEMORY_BUDGET_BYTES: u64 = 1536 * 1024 * 1024;

/// Point-in-time snapshot of an [`AdmissionController`]'s byte accounting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemorySnapshot {
    /// Configured soft memory ceiling in bytes.
    pub soft_budget_bytes: u64,
    /// Currently reserved resident + in-flight scratch bytes.
    pub reserved_bytes: u64,
    /// High-water mark of `reserved_bytes` observed during this session's lifetime.
    pub peak_reserved_bytes: u64,
    /// Remaining unreserved headroom (`soft_budget_bytes.saturating_sub(reserved_bytes)`).
    pub available_bytes: u64,
}

#[derive(Debug)]
struct BudgetState {
    soft_budget_bytes: u64,
    reserved_bytes: u64,
    peak_reserved_bytes: u64,
}

fn lock_state(mutex: &Mutex<BudgetState>) -> MutexGuard<'_, BudgetState> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Thread-safe soft-memory admission controller governing snapshots, display
/// overlays, retained taint scan records, and transient solver scratch (`#148`).
#[derive(Clone, Debug)]
pub struct AdmissionController {
    inner: Arc<Mutex<BudgetState>>,
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<AdmissionController>();
    assert_send_sync::<MemoryReservation>();
};

impl Default for AdmissionController {
    fn default() -> Self {
        Self::new(DEFAULT_SOFT_MEMORY_BUDGET_BYTES)
    }
}

impl AdmissionController {
    /// Construct an [`AdmissionController`] enforcing `soft_budget_bytes`.
    #[must_use]
    pub fn new(soft_budget_bytes: u64) -> Self {
        Self {
            inner: Arc::new(Mutex::new(BudgetState {
                soft_budget_bytes,
                reserved_bytes: 0,
                peak_reserved_bytes: 0,
            })),
        }
    }

    /// Return a point-in-time [`MemorySnapshot`] of reserved and available bytes.
    #[must_use]
    pub fn snapshot(&self) -> MemorySnapshot {
        let state = lock_state(&self.inner);
        MemorySnapshot {
            soft_budget_bytes: state.soft_budget_bytes,
            reserved_bytes: state.reserved_bytes,
            peak_reserved_bytes: state.peak_reserved_bytes,
            available_bytes: state.soft_budget_bytes.saturating_sub(state.reserved_bytes),
        }
    }

    /// Configured soft memory budget in bytes.
    #[must_use]
    pub fn soft_budget_bytes(&self) -> u64 {
        lock_state(&self.inner).soft_budget_bytes
    }

    /// Currently reserved bytes across all live [`MemoryReservation`]s.
    #[must_use]
    pub fn reserved_bytes(&self) -> u64 {
        lock_state(&self.inner).reserved_bytes
    }

    /// Remaining unreserved headroom (`soft_budget_bytes.saturating_sub(reserved_bytes)`).
    #[must_use]
    pub fn available_bytes(&self) -> u64 {
        let state = lock_state(&self.inner);
        state.soft_budget_bytes.saturating_sub(state.reserved_bytes)
    }

    /// Attempt to reserve `bytes` for `purpose`, rejecting immediately with
    /// [`ErrorCode::AdmissionRejected`] when `reserved_bytes + bytes > soft_budget_bytes`.
    pub fn try_reserve(
        &self,
        bytes: u64,
        stage: ErrorStage,
        purpose: &str,
    ) -> Result<MemoryReservation> {
        let mut state = lock_state(&self.inner);
        let next = state.reserved_bytes.checked_add(bytes).ok_or_else(|| {
            ErekError::new(
                stage,
                ErrorCode::AdmissionRejected,
                format!(
                    "memory admission rejected for {purpose}: requested {bytes} bytes overflows u64 counter (reserved {} / budget {} bytes)",
                    state.reserved_bytes, state.soft_budget_bytes
                ),
            )
        })?;
        if next > state.soft_budget_bytes {
            return Err(ErekError::new(
                stage,
                ErrorCode::AdmissionRejected,
                format!(
                    "memory admission rejected for {purpose}: requesting {bytes} bytes exceeds soft budget (reserved {} + requested {bytes} > budget {} bytes)",
                    state.reserved_bytes, state.soft_budget_bytes
                ),
            ));
        }
        state.reserved_bytes = next;
        if next > state.peak_reserved_bytes {
            state.peak_reserved_bytes = next;
        }
        drop(state);
        Ok(MemoryReservation {
            controller: Arc::clone(&self.inner),
            bytes,
        })
    }
}

/// RAII memory reservation guard that atomically returns its reserved bytes to
/// [`AdmissionController`] on [`Drop`].
#[derive(Debug)]
pub struct MemoryReservation {
    controller: Arc<Mutex<BudgetState>>,
    bytes: u64,
}

impl MemoryReservation {
    /// Number of bytes currently held by this reservation.
    #[must_use]
    #[inline]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// True up this reservation to `new_bytes`:
    /// - If `new_bytes <= self.bytes`, releases the surplus immediately and succeeds.
    /// - If `new_bytes > self.bytes`, atomically checks `delta` against `soft_budget_bytes`,
    ///   leaving `self.bytes` unchanged on [`ErrorCode::AdmissionRejected`].
    pub fn try_resize(&mut self, new_bytes: u64, stage: ErrorStage, purpose: &str) -> Result<()> {
        if new_bytes == self.bytes {
            return Ok(());
        }
        let mut state = lock_state(&self.controller);
        if new_bytes < self.bytes {
            let delta = self.bytes - new_bytes;
            state.reserved_bytes = state.reserved_bytes.saturating_sub(delta);
            self.bytes = new_bytes;
            return Ok(());
        }
        let delta = new_bytes - self.bytes;
        let next = state.reserved_bytes.checked_add(delta).ok_or_else(|| {
            ErekError::new(
                stage,
                ErrorCode::AdmissionRejected,
                format!(
                    "memory admission resize rejected for {purpose}: +{delta} bytes overflows counter"
                ),
            )
        })?;
        if next > state.soft_budget_bytes {
            return Err(ErekError::new(
                stage,
                ErrorCode::AdmissionRejected,
                format!(
                    "memory admission resize rejected for {purpose}: +{delta} bytes exceeds soft budget (reserved {} / budget {} bytes)",
                    state.reserved_bytes, state.soft_budget_bytes
                ),
            ));
        }
        state.reserved_bytes = next;
        if next > state.peak_reserved_bytes {
            state.peak_reserved_bytes = next;
        }
        self.bytes = new_bytes;
        Ok(())
    }

    /// Release any excess above `actual_bytes` (`no-op` if `actual_bytes >= self.bytes`).
    pub fn shrink_to(&mut self, actual_bytes: u64) {
        if actual_bytes < self.bytes {
            let mut state = lock_state(&self.controller);
            let delta = self.bytes - actual_bytes;
            state.reserved_bytes = state.reserved_bytes.saturating_sub(delta);
            self.bytes = actual_bytes;
        }
    }
}

impl Drop for MemoryReservation {
    fn drop(&mut self) {
        if self.bytes > 0 {
            let mut state = lock_state(&self.controller);
            state.reserved_bytes = state.reserved_bytes.saturating_sub(self.bytes);
            self.bytes = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admission_controller_enforces_ceiling_resizes_and_releases_on_drop() {
        let ctl = AdmissionController::new(1024);
        let mut r1 = ctl
            .try_reserve(600, ErrorStage::Session, "snap1")
            .expect("600 <= 1024");
        assert_eq!(ctl.reserved_bytes(), 600);

        let err = ctl
            .try_reserve(500, ErrorStage::Session, "snap2")
            .expect_err("600 + 500 > 1024 must reject");
        assert!(err.is_admission_rejected());
        assert_eq!(ctl.reserved_bytes(), 600);

        r1.shrink_to(400);
        assert_eq!(ctl.reserved_bytes(), 400);
        assert_eq!(ctl.snapshot().peak_reserved_bytes, 600);

        let r2 = ctl
            .try_reserve(500, ErrorStage::Session, "snap2")
            .expect("400 + 500 <= 1024");
        assert_eq!(ctl.reserved_bytes(), 900);
        assert_eq!(ctl.snapshot().peak_reserved_bytes, 900);

        drop(r1);
        assert_eq!(ctl.reserved_bytes(), 500);
        drop(r2);
        assert_eq!(ctl.reserved_bytes(), 0);
    }
}
