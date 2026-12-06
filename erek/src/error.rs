//! Structured error types for the unified `erek` SDK facade (`ADR-27`, `#125`).
//!
//! Distinguishes caller/input-configuration errors ([`ErekError::User`]) from
//! container/bytecode/pipeline processing errors ([`ErekError::Processing`])
//! without coupling library code to process exit codes or terminal streams.

use thiserror::Error;

/// Coarse failure classification returned by high-level `erek` SDK operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ErrorKind {
    /// Caller/configuration/invocation error (unreadable path, ambiguous
    /// multi-module container without a selector, invalid TOML/preset/option).
    User,
    /// Container, bytecode decode/lift/verify/lower/encode, or output I/O failure.
    Processing,
}

/// Unified error returned by high-level `erek` SDK pipelines.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ErekError {
    /// Invalid caller input, option combination, or configuration (`ErrorKind::User`).
    #[error("{0}")]
    User(String),
    /// Malformed bytecode/container payload or pipeline processing failure (`ErrorKind::Processing`).
    #[error("{0}")]
    Processing(String),
}

impl ErekError {
    /// Construct an [`ErekError::User`] from any displayable message.
    #[must_use]
    pub fn user(msg: impl Into<String>) -> Self {
        Self::User(msg.into())
    }

    /// Construct an [`ErekError::Processing`] from any displayable message.
    #[must_use]
    pub fn processing(msg: impl Into<String>) -> Self {
        Self::Processing(msg.into())
    }

    /// Return the [`ErrorKind`] category of this error.
    #[must_use]
    #[inline]
    pub const fn kind(&self) -> ErrorKind {
        match self {
            Self::User(_) => ErrorKind::User,
            Self::Processing(_) => ErrorKind::Processing,
        }
    }

    /// Borrow the underlying human-readable error message.
    #[must_use]
    #[inline]
    pub fn message(&self) -> &str {
        match self {
            Self::User(msg) | Self::Processing(msg) => msg,
        }
    }
}

/// Convenience `Result` alias parameterized over [`ErekError`].
pub type Result<T> = std::result::Result<T, ErekError>;
