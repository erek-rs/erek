//! Cooperative cancellation, step-budget completion classification, and typed
//! execution errors shared across pointer analysis, call-graph refinement,
//! IFDS tabulation, and multi-module merging (`#148`).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Fixed-point completion status of a budgeted static analysis run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Completion {
    /// The solver reached its full fixed point without exhausting its step budget.
    Complete,
    /// The solver stopped deterministically at its configured step budget while
    /// pending work remained.
    BudgetExceeded {
        /// Exact number of solver steps consumed before terminating.
        steps: usize,
    },
}

impl Completion {
    /// Return `true` when the analysis converged completely ([`Self::Complete`]).
    #[must_use]
    #[inline]
    pub const fn is_complete(&self) -> bool {
        matches!(self, Self::Complete)
    }

    /// Return `true` when the analysis stopped at its step budget
    /// ([`Self::BudgetExceeded`]).
    #[must_use]
    #[inline]
    pub const fn is_budget_exceeded(&self) -> bool {
        matches!(self, Self::BudgetExceeded { .. })
    }

    /// Return `Some(steps)` when [`Self::BudgetExceeded`], or `None` when
    /// [`Self::Complete`].
    #[must_use]
    #[inline]
    pub const fn exceeded_steps(&self) -> Option<usize> {
        match *self {
            Self::Complete => None,
            Self::BudgetExceeded { steps } => Some(steps),
        }
    }
}

/// Value paired with its [`Completion`] classification (`Complete` vs.
/// `BudgetExceeded`).
///
/// Annotated `#[must_use]` so callers explicitly inspect or unwrap degraded
/// budget-exceeded results rather than silently discarding completion status.
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outcome<T> {
    /// Analysis output value (either converged or sound degraded/partial result).
    pub value: T,
    /// Fixed-point completion vs. budget-exceeded status.
    pub completion: Completion,
}

impl<T> Outcome<T> {
    /// Wrap a fully converged `value` with [`Completion::Complete`].
    #[inline]
    pub const fn complete(value: T) -> Self {
        Self {
            value,
            completion: Completion::Complete,
        }
    }

    /// Wrap a budget-terminated `value` with [`Completion::BudgetExceeded`]
    /// recording `steps` consumed.
    #[inline]
    pub const fn budget_exceeded(value: T, steps: usize) -> Self {
        Self {
            value,
            completion: Completion::BudgetExceeded { steps },
        }
    }

    /// Return `true` when [`Self::completion`] is [`Completion::Complete`].
    #[must_use]
    #[inline]
    pub const fn is_complete(&self) -> bool {
        self.completion.is_complete()
    }

    /// Return `true` when [`Self::completion`] is [`Completion::BudgetExceeded`].
    #[must_use]
    #[inline]
    pub const fn is_budget_exceeded(&self) -> bool {
        self.completion.is_budget_exceeded()
    }

    /// Transform [`Self::value`] with `f` while preserving [`Self::completion`].
    pub fn map<U>(self, f: impl FnOnce(T) -> U) -> Outcome<U> {
        Outcome {
            value: f(self.value),
            completion: self.completion,
        }
    }

    /// Consume `self` and return the inner [`Self::value`].
    #[must_use]
    #[inline]
    pub fn into_value(self) -> T {
        self.value
    }
}

#[cfg(test)]
#[derive(Debug)]
struct PollCancelBudget {
    seen: std::sync::atomic::AtomicUsize,
    ok_polls: usize,
}

/// Thread-safe (`Send + Sync`) cooperative cancellation token polled by
/// fallible analysis entry points (`try_*`).
///
/// Cloning a [`CancelToken`] shares the same underlying atomic flag, allowing a
/// watchdog thread or caller timeout to signal cancellation via [`Self::cancel`]
/// with zero lock contention.
#[derive(Clone, Debug, Default)]
pub struct CancelToken {
    cancelled: Arc<AtomicBool>,
    #[cfg(test)]
    poll_budget: Option<Arc<PollCancelBudget>>,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CancelToken>();
};

impl CancelToken {
    /// Create a fresh uncancelled [`CancelToken`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a test [`CancelToken`] whose first `ok_polls` calls to
    /// [`Self::check`] succeed and whose `(ok_polls + 1)`-th call transitions
    /// the token into the cancelled state and returns
    /// `Err(ExecutionError::Cancelled)`.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn cancel_after_ok_polls(ok_polls: usize) -> Self {
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
            poll_budget: Some(Arc::new(PollCancelBudget {
                seen: std::sync::atomic::AtomicUsize::new(0),
                ok_polls,
            })),
        }
    }

    /// Signal cooperative cancellation to all holders of this token.
    #[inline]
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    /// Return `true` if [`Self::cancel`] has been called on this token or any
    /// clone of it.
    #[must_use]
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    /// Poll this token, returning `Err(ExecutionError::Cancelled)` if
    /// [`Self::cancel`] has been called on this token or any clone of it.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutionError::Cancelled`] when [`Self::is_cancelled`] is
    /// `true`.
    #[inline]
    pub fn check(&self) -> Result<(), ExecutionError> {
        if self.is_cancelled() {
            return Err(ExecutionError::Cancelled);
        }
        #[cfg(test)]
        if let Some(budget) = &self.poll_budget
            && budget.seen.fetch_add(1, Ordering::Relaxed) >= budget.ok_polls
        {
            self.cancelled.store(true, Ordering::Relaxed);
            return Err(ExecutionError::Cancelled);
        }
        Ok(())
    }
}

/// Poll an optional [`CancelToken`], returning `Err(ExecutionError::Cancelled)`
/// immediately when cancelled.
#[inline]
pub(crate) fn check_cancel(cancel: Option<&CancelToken>) -> Result<(), ExecutionError> {
    if let Some(tok) = cancel {
        tok.check()?;
    }
    Ok(())
}

/// Error returned when a fallible analysis or module-merge operation aborts
/// without producing output.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ExecutionError {
    /// Cooperative cancellation was signaled via [`CancelToken`].
    #[error("analysis cancelled")]
    Cancelled,
    /// An internal arena index (`u32`), table capacity, or memory reservation
    /// limit was exceeded.
    #[error("{stage} exceeded resource limit: {detail}")]
    ResourceLimit {
        /// Canonical stage identifier (`"ifds"`, `"module_merge"`, ...).
        stage: &'static str,
        /// Human-readable description of the exceeded limit.
        detail: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completion_and_outcome_combinators_preserve_status() {
        let ok = Outcome::complete(42u32);
        assert!(ok.is_complete());
        assert!(!ok.is_budget_exceeded());
        assert_eq!(ok.completion.exceeded_steps(), None);
        let mapped_ok = ok.map(|x| x + 8);
        assert!(mapped_ok.is_complete());
        assert_eq!(mapped_ok.into_value(), 50);

        let capped = Outcome::budget_exceeded("fallback", 128);
        assert!(!capped.is_complete());
        assert!(capped.is_budget_exceeded());
        assert_eq!(capped.completion.exceeded_steps(), Some(128));
        let mapped_capped = capped.map(str::len);
        assert!(mapped_capped.is_budget_exceeded());
        assert_eq!(
            mapped_capped.completion,
            Completion::BudgetExceeded { steps: 128 }
        );
        assert_eq!(mapped_capped.into_value(), 8);
    }

    #[test]
    fn cancel_token_clones_share_relaxed_flag_and_errors_format() {
        let tok = CancelToken::new();
        let clone = tok.clone();
        assert!(!tok.is_cancelled());
        assert!(!clone.is_cancelled());
        assert_eq!(tok.check(), Ok(()));
        assert_eq!(clone.check(), Ok(()));
        assert_eq!(check_cancel(None), Ok(()));
        assert_eq!(check_cancel(Some(&tok)), Ok(()));

        tok.cancel();
        assert!(tok.is_cancelled());
        assert!(clone.is_cancelled());
        assert_eq!(tok.check(), Err(ExecutionError::Cancelled));
        assert_eq!(clone.check(), Err(ExecutionError::Cancelled));
        assert_eq!(check_cancel(Some(&clone)), Err(ExecutionError::Cancelled));
        assert_eq!(ExecutionError::Cancelled.to_string(), "analysis cancelled");

        let lim = ExecutionError::ResourceLimit {
            stage: "ifds",
            detail: "fact arena full".to_owned(),
        };
        assert_eq!(
            lim.to_string(),
            "ifds exceeded resource limit: fact arena full"
        );

        let countdown = CancelToken::cancel_after_ok_polls(2);
        assert!(!countdown.is_cancelled());
        assert_eq!(countdown.check(), Ok(()));
        assert_eq!(countdown.check(), Ok(()));
        assert!(!countdown.is_cancelled());
        assert_eq!(countdown.check(), Err(ExecutionError::Cancelled));
        assert!(countdown.is_cancelled());
        assert_eq!(countdown.check(), Err(ExecutionError::Cancelled));
    }
}
