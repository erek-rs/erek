//! Word-sized structured error & diagnostic types for the unified `erek` SDK
//! facade (`#148`).
//!
//! [`ErekError`] boxes its rich failure payload behind a single pointer
//! (`size_of::<ErekError>() == size_of::<usize>()` across both 64-bit and 32-bit
//! `i686` targets) so `Result<T, ErekError>` stays register-compact on every
//! SDK call path while preserving:
//! - coarse CLI/caller category ([`ErrorKind::User`] vs [`ErrorKind::Processing`]);
//! - pipeline phase ([`ErrorStage`]) and machine-actionable discriminant ([`ErrorCode`]);
//! - optional entity/byte location metadata ([`ErrorLocation`]);
//! - human-readable message ([`ErekError::message`], emitted verbatim by [`std::fmt::Display`]
//!   for 100% CLI and Python compatibility; note that legacy messages may embed
//!   the leaf cause summary inline in addition to exposing [`std::error::Error::source`]);
//! - typed [`std::error::Error::source`] cause chains (`Send + Sync + 'static`),
//!   projected onto serializable [`Diagnostic`] records (`Clone + PartialEq + Eq + Serialize`)
//!   for `erek::session`, MCP tools, GUI views, and hermetic tests.
//!
//! Intentionally omits blanket `From<std::io::Error>` and `From<erek_pkg::Error>`
//! conversions because the same underlying I/O or container error maps to
//! different [`ErrorKind`] categories depending on stage (for example, unreadable
//! caller input paths are [`ErrorKind::User`], whereas output write failures are
//! [`ErrorKind::Processing`]).

use std::fmt;

use serde::{Deserialize, Serialize};

/// Maximum `std::error::Error::source()` chain depth walked when materializing
/// [`Diagnostic::causes`].
const MAX_DIAGNOSTIC_CAUSE_DEPTH: usize = 32;

/// Coarse failure classification returned by high-level `erek` SDK operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    /// Caller/configuration/invocation error (unreadable input path, ambiguous
    /// multi-module container without a selector, invalid TOML/preset/option,
    /// unknown or stale session handle). Maps to CLI exit code `1`.
    User,
    /// Container, bytecode decode/lift/verify/lower/encode, resource/admission
    /// limit, cancellation, or output I/O failure. Maps to CLI exit code `2`.
    Processing,
}

impl ErrorKind {
    /// Canonical `snake_case` machine-readable identifier matching serde output.
    #[must_use]
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Processing => "processing",
        }
    }
}

/// Pipeline or subsystem stage where an [`ErekError`] originated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ErrorStage {
    /// Caller argument, option, or configuration validation.
    Config,
    /// File input reading, magic-byte sniffing, or module selection.
    Input,
    /// PKZIP / `.hap` / `.app` / `.apk` / `.aab` / `.ipa` container unpacking.
    Container,
    /// `.abc` or `.hbc` container/bytecode decoding.
    Decode,
    /// Explicit container, checksum/SHA-1, or SSA IR verification.
    Verify,
    /// Bytecode -> `erek-ir` SSA lifting (or Metro module recovery).
    Lift,
    /// `erek-opt` SSA optimization passes.
    Optimize,
    /// `erek-ir` -> bytecode lowering / register allocation / instruction selection.
    Lower,
    /// `.abc` or `.hbc` binary container encoding.
    Encode,
    /// `.pa` `pandasm` text parsing and assembly.
    Assemble,
    /// `.pa` / `.hasm` disassembly emission.
    Disassemble,
    /// Three-stage JS / TS / ArkTS decompilation or anchor capture.
    Decompile,
    /// Call-graph, dominator, module-linking, or pointer analysis.
    Analyze,
    /// Interprocedural IFDS taint preparation or solving.
    Taint,
    /// Interactive `erek::session::Session` admission, handle, or job management.
    Session,
    /// Filesystem or stream output writing / thread-pool initialization.
    Io,
}

impl ErrorStage {
    /// Canonical `snake_case` machine-readable identifier matching serde output.
    #[must_use]
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Config => "config",
            Self::Input => "input",
            Self::Container => "container",
            Self::Decode => "decode",
            Self::Verify => "verify",
            Self::Lift => "lift",
            Self::Optimize => "optimize",
            Self::Lower => "lower",
            Self::Encode => "encode",
            Self::Assemble => "assemble",
            Self::Disassemble => "disassemble",
            Self::Decompile => "decompile",
            Self::Analyze => "analyze",
            Self::Taint => "taint",
            Self::Session => "session",
            Self::Io => "io",
        }
    }
}

/// Machine-actionable failure code classifying an [`ErekError`].
///
/// Note that [`ErrorCode::ResourceLimit`] and [`ErrorCode::AdmissionRejected`]
/// represent hard failure boundaries (`Err(ErekError)`), distinct from
/// [`erek_analysis::Completion::BudgetExceeded`] which is a successful,
/// conservative partial completion (`Ok(Outcome { completion: BudgetExceeded { .. }, .. })`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ErrorCode {
    /// Invalid caller option, argument combination, or path constraint.
    InvalidArgument,
    /// Ambiguous or unmatched module selector on a container input.
    ModuleSelection,
    /// Malformed `taint.toml`, `nameCache.json`, preset, or solver configuration.
    InvalidConfig,
    /// Unreadable caller input file (`ErrorKind::User`).
    InputIo,
    /// Output directory/file/stream I/O failure (`ErrorKind::Processing`).
    OutputIo,
    /// Malformed or unsupported outer ZIP / mobile package archive.
    ContainerFormat,
    /// Malformed, truncated, delta-form, or unsupported `.abc` / `.hbc` payload.
    Decode,
    /// Checksum, footer digest, `--check`, or `verify_module` failure.
    Verify,
    /// Bytecode-to-SSA lifting or provenance overflow failure.
    Lift,
    /// SSA-to-bytecode lowering failure.
    Lower,
    /// Binary `.abc` / `.hbc` container encoding failure.
    Encode,
    /// `pandasm` `.pa` syntax or semantic assembly error (`ErrorKind::User`).
    Assemble,
    /// Emitted source buffer exceeded `u32::MAX` UTF-8 bytes during anchor capture.
    AnchorOverflow,
    /// Cooperative cancellation triggered via [`erek_analysis::CancelToken`].
    Cancelled,
    /// Hard `u32::MAX` arena/CSR/handle limit or fallible allocation failure.
    ResourceLimit,
    /// Rejected by `erek::session::Session`'s soft-memory admission controller.
    AdmissionRejected,
    /// Handle never existed in this `Session` (or index out of bounds).
    UnknownHandle,
    /// Handle belonged to a snapshot, scan, or job that has already been closed/evicted.
    StaleHandle,
    /// Internal thread-pool initialization or unexpected worker failure.
    Internal,
}

impl ErrorCode {
    /// Canonical `snake_case` machine-readable identifier matching serde output.
    #[must_use]
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidArgument => "invalid_argument",
            Self::ModuleSelection => "module_selection",
            Self::InvalidConfig => "invalid_config",
            Self::InputIo => "input_io",
            Self::OutputIo => "output_io",
            Self::ContainerFormat => "container_format",
            Self::Decode => "decode",
            Self::Verify => "verify",
            Self::Lift => "lift",
            Self::Lower => "lower",
            Self::Encode => "encode",
            Self::Assemble => "assemble",
            Self::AnchorOverflow => "anchor_overflow",
            Self::Cancelled => "cancelled",
            Self::ResourceLimit => "resource_limit",
            Self::AdmissionRejected => "admission_rejected",
            Self::UnknownHandle => "unknown_handle",
            Self::StaleHandle => "stale_handle",
            Self::Internal => "internal",
        }
    }

    /// Deterministic [`ErrorKind`] associated with this [`ErrorCode`].
    #[must_use]
    #[inline]
    pub const fn default_kind(self) -> ErrorKind {
        match self {
            Self::InvalidArgument
            | Self::ModuleSelection
            | Self::InvalidConfig
            | Self::InputIo
            | Self::Assemble
            | Self::UnknownHandle
            | Self::StaleHandle => ErrorKind::User,
            Self::OutputIo
            | Self::ContainerFormat
            | Self::Decode
            | Self::Verify
            | Self::Lift
            | Self::Lower
            | Self::Encode
            | Self::AnchorOverflow
            | Self::Cancelled
            | Self::ResourceLimit
            | Self::AdmissionRejected
            | Self::Internal => ErrorKind::Processing,
        }
    }
}

/// Optional module, provenance, byte-offset, or IR entity location attached to
/// an [`ErekError`] / [`Diagnostic`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorLocation {
    /// Logical module name, when known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub module: Option<String>,
    /// File path or nested container provenance chain, when known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provenance: Option<String>,
    /// 64-bit byte or entity offset within the payload, when applicable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub offset: Option<u64>,
    /// Originating function arena index (`FuncId`), when applicable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function: Option<u32>,
    /// Originating instruction arena index (`InstId`), when applicable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instruction: Option<u32>,
}

impl ErrorLocation {
    /// Return `true` when every location field is `None`.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.module.is_none()
            && self.provenance.is_none()
            && self.offset.is_none()
            && self.function.is_none()
            && self.instruction.is_none()
    }
}

/// Serializable, `Clone + PartialEq + Eq` projection of an [`ErekError`] for
/// `erek::session` job statuses, MCP tool responses, GUI alerts, and tests.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diagnostic {
    /// Coarse error category (`User` vs `Processing`).
    pub kind: ErrorKind,
    /// Originating pipeline or session stage.
    pub stage: ErrorStage,
    /// Machine-actionable failure discriminant.
    pub code: ErrorCode,
    /// Top-level human-readable message (`Display` text of [`ErekError`]).
    pub message: String,
    /// Optional structured module/offset/entity location.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub location: Option<ErrorLocation>,
    /// Formatted `std::error::Error::source()` chain from immediate cause to leaf
    /// (bounded to `32` hops). May overlap with inline cause text in `message`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub causes: Vec<String>,
}

struct ErrorData {
    kind: ErrorKind,
    stage: ErrorStage,
    code: ErrorCode,
    message: String,
    location: ErrorLocation,
    source: Option<std::sync::Arc<dyn std::error::Error + Send + Sync + 'static>>,
    preformatted_causes: Vec<String>,
}

/// Exact heap allocation size of `Box<ErrorData>` backing an [`ErekError`].
pub(crate) const ERROR_BOX_HEAP_BYTES: usize = std::mem::size_of::<ErrorData>();

/// Word-sized unified error returned by all `erek` SDK pipelines and `erek::session`
/// (`size_of::<ErekError>() == size_of::<usize>()`).
pub struct ErekError(Box<ErrorData>);

const _: [(); std::mem::size_of::<usize>()] = [(); std::mem::size_of::<ErekError>()];
const _: fn() = || {
    fn assert_send_sync_static<T: Send + Sync + 'static>() {}
    assert_send_sync_static::<ErekError>();
    assert_send_sync_static::<Diagnostic>();
};

impl ErekError {
    /// Construct a structured [`ErekError`] with [`ErrorKind`] derived from `code`.
    #[must_use]
    pub fn new(stage: ErrorStage, code: ErrorCode, msg: impl Into<String>) -> Self {
        Self::with_kind(code.default_kind(), stage, code, msg)
    }

    /// Construct a structured [`ErekError`] with an explicit [`ErrorKind`],
    /// [`ErrorStage`], and [`ErrorCode`].
    #[must_use]
    pub fn with_kind(
        kind: ErrorKind,
        stage: ErrorStage,
        code: ErrorCode,
        msg: impl Into<String>,
    ) -> Self {
        Self(Box::new(ErrorData {
            kind,
            stage,
            code,
            message: msg.into(),
            location: ErrorLocation::default(),
            source: None,
            preformatted_causes: Vec::new(),
        }))
    }

    /// Reconstruct an [`ErekError`] from a wire-serializable [`Diagnostic`],
    /// preserving its `kind`, `stage`, `code`, `message`, `location`, and
    /// formatted `causes` chain.
    #[must_use]
    pub fn from_diagnostic(diag: Diagnostic) -> Self {
        Self(Box::new(ErrorData {
            kind: diag.kind,
            stage: diag.stage,
            code: diag.code,
            message: diag.message,
            location: diag.location.unwrap_or_default(),
            source: None,
            preformatted_causes: diag.causes,
        }))
    }

    /// Construct a caller/configuration error (`ErrorKind::User`,
    /// `ErrorStage::Config`, `ErrorCode::InvalidArgument`).
    #[must_use]
    pub fn user(msg: impl Into<String>) -> Self {
        Self::with_kind(
            ErrorKind::User,
            ErrorStage::Config,
            ErrorCode::InvalidArgument,
            msg,
        )
    }

    /// Construct a processing failure (`ErrorKind::Processing`,
    /// `ErrorStage::Decode`, `ErrorCode::Decode` by default; refine with
    /// [`Self::with_stage`] / [`Self::with_code`]).
    #[must_use]
    pub fn processing(msg: impl Into<String>) -> Self {
        Self::with_kind(
            ErrorKind::Processing,
            ErrorStage::Decode,
            ErrorCode::Decode,
            msg,
        )
    }

    /// Map an [`erek_analysis::ExecutionError`] into a structured [`ErekError`]
    /// at `stage`, preserving `err` as the typed [`std::error::Error::source`].
    #[must_use]
    pub fn from_execution(stage: ErrorStage, err: erek_analysis::ExecutionError) -> Self {
        let (kind, code) = match &err {
            erek_analysis::ExecutionError::Cancelled => {
                (ErrorKind::Processing, ErrorCode::Cancelled)
            }
            erek_analysis::ExecutionError::ResourceLimit { .. } => {
                (ErrorKind::Processing, ErrorCode::ResourceLimit)
            }
            _ => (ErrorKind::Processing, ErrorCode::Internal),
        };
        let msg = err.to_string();
        Self::with_kind(kind, stage, code, msg).with_source(err)
    }

    /// Override the [`ErrorStage`] recorded on this error.
    #[must_use]
    pub fn with_stage(mut self, stage: ErrorStage) -> Self {
        self.0.stage = stage;
        self
    }

    /// Override the [`ErrorCode`] recorded on this error (without altering
    /// [`Self::kind`]).
    #[must_use]
    pub fn with_code(mut self, code: ErrorCode) -> Self {
        self.0.code = code;
        self
    }

    /// Attach full [`ErrorLocation`] metadata to this error.
    #[must_use]
    pub fn with_location(mut self, location: ErrorLocation) -> Self {
        self.0.location = location;
        self
    }

    /// Attach `(module, provenance)` location context to this error.
    #[must_use]
    pub fn with_module(mut self, module: impl Into<String>, provenance: impl Into<String>) -> Self {
        self.0.location.module = Some(module.into());
        self.0.location.provenance = Some(provenance.into());
        self
    }

    /// Attach a `u64` byte or entity offset to this error's [`ErrorLocation`].
    #[must_use]
    pub fn with_offset(mut self, offset: u64) -> Self {
        self.0.location.offset = Some(offset);
        self
    }

    /// Attach a typed underlying cause (`#[source]`) to this error.
    #[must_use]
    pub fn with_source<E>(mut self, source: E) -> Self
    where
        E: std::error::Error + Send + Sync + 'static,
    {
        self.0.source = Some(std::sync::Arc::new(source));
        self
    }

    /// Attach an already reference-counted underlying cause (`#[source]`) to
    /// this error while preserving direct typed `downcast_ref::<E>()` access on
    /// [`std::error::Error::source`].
    #[must_use]
    pub(crate) fn with_shared_source(
        mut self,
        source: std::sync::Arc<dyn std::error::Error + Send + Sync + 'static>,
    ) -> Self {
        self.0.source = Some(source);
        self
    }

    /// Return the coarse [`ErrorKind`] category of this error.
    #[must_use]
    #[inline]
    pub fn kind(&self) -> ErrorKind {
        self.0.kind
    }

    /// Return the [`ErrorStage`] where this error originated.
    #[must_use]
    #[inline]
    pub fn stage(&self) -> ErrorStage {
        self.0.stage
    }

    /// Return the machine-actionable [`ErrorCode`] of this error.
    #[must_use]
    #[inline]
    pub fn code(&self) -> ErrorCode {
        self.0.code
    }

    /// Borrow the top-level human-readable error message.
    #[must_use]
    #[inline]
    pub fn message(&self) -> &str {
        &self.0.message
    }

    /// Consume this error and return its owned human-readable message string.
    #[must_use]
    #[inline]
    pub fn into_message(self) -> String {
        self.0.message
    }

    /// Borrow the [`ErrorLocation`] metadata attached to this error.
    #[must_use]
    #[inline]
    pub fn location(&self) -> &ErrorLocation {
        &self.0.location
    }

    /// Return `true` when `self.code() == ErrorCode::Cancelled`.
    #[must_use]
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.0.code == ErrorCode::Cancelled
    }

    /// Return `true` when `self.code() == ErrorCode::ResourceLimit`.
    #[must_use]
    #[inline]
    pub fn is_resource_limit(&self) -> bool {
        self.0.code == ErrorCode::ResourceLimit
    }

    /// Return `true` when `self.code() == ErrorCode::AdmissionRejected`.
    #[must_use]
    #[inline]
    pub fn is_admission_rejected(&self) -> bool {
        self.0.code == ErrorCode::AdmissionRejected
    }

    /// Materialize a serializable, `Clone + Eq` [`Diagnostic`] snapshot of this error.
    #[must_use]
    pub fn to_diagnostic(&self) -> Diagnostic {
        let causes = match self
            .0
            .source
            .as_deref()
            .map(|e| e as &(dyn std::error::Error + 'static))
        {
            Some(src) => collect_source_causes(src),
            None => self.0.preformatted_causes.clone(),
        };
        let location = (!self.0.location.is_empty()).then(|| self.0.location.clone());
        Diagnostic {
            kind: self.0.kind,
            stage: self.0.stage,
            code: self.0.code,
            message: self.0.message.clone(),
            location,
            causes,
        }
    }

    /// Consume this error into a serializable, `Clone + Eq` [`Diagnostic`].
    #[must_use]
    pub fn into_diagnostic(self) -> Diagnostic {
        let ErrorData {
            kind,
            stage,
            code,
            message,
            location,
            source,
            preformatted_causes,
        } = *self.0;
        let causes = match source
            .as_deref()
            .map(|e| e as &(dyn std::error::Error + 'static))
        {
            Some(src) => collect_source_causes(src),
            None => preformatted_causes,
        };
        let location = (!location.is_empty()).then_some(location);
        Diagnostic {
            kind,
            stage,
            code,
            message,
            location,
            causes,
        }
    }
}

fn collect_source_causes(first: &(dyn std::error::Error + 'static)) -> Vec<String> {
    let mut causes = Vec::new();
    let mut cur = Some(first);
    while let Some(err) = cur {
        if causes.len() >= MAX_DIAGNOSTIC_CAUSE_DEPTH {
            break;
        }
        causes.push(err.to_string());
        cur = err.source();
    }
    causes
}

impl fmt::Debug for ErekError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ErekError")
            .field("kind", &self.0.kind)
            .field("stage", &self.0.stage)
            .field("code", &self.0.code)
            .field("message", &self.0.message)
            .field("location", &self.0.location)
            .field("has_source", &self.0.source.is_some())
            .finish()
    }
}

impl fmt::Display for ErekError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0.message)
    }
}

impl std::error::Error for ErekError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.0
            .source
            .as_deref()
            .map(|e| e as &(dyn std::error::Error + 'static))
    }
}

/// Convenience `Result` alias parameterized over [`ErekError`].
pub type Result<T> = std::result::Result<T, ErekError>;

#[cfg(test)]
mod tests {
    use std::error::Error as _;

    use super::*;

    #[test]
    fn word_sized_layout_and_typed_source_downcast() {
        assert_eq!(
            std::mem::size_of::<ErekError>(),
            std::mem::size_of::<usize>()
        );
        assert_eq!(
            std::mem::size_of::<Result<()>>(),
            std::mem::size_of::<usize>()
        );

        let io_err = std::io::Error::new(std::io::ErrorKind::NotFound, "missing.abc");
        let err = ErekError::new(
            ErrorStage::Input,
            ErrorCode::InputIo,
            "cannot read missing.abc: missing.abc",
        )
        .with_module("missing", "missing.abc")
        .with_offset(64)
        .with_source(io_err);

        assert_eq!(err.kind(), ErrorKind::User);
        assert_eq!(err.stage(), ErrorStage::Input);
        assert_eq!(err.code(), ErrorCode::InputIo);
        assert_eq!(err.to_string(), "cannot read missing.abc: missing.abc");
        let src = err
            .source()
            .expect("typed io::Error source must be preserved");
        let downcast = src
            .downcast_ref::<std::io::Error>()
            .expect("must downcast to std::io::Error");
        assert_eq!(downcast.kind(), std::io::ErrorKind::NotFound);

        let diag = err.to_diagnostic();
        assert_eq!(diag.kind, ErrorKind::User);
        assert_eq!(diag.stage, ErrorStage::Input);
        assert_eq!(diag.code, ErrorCode::InputIo);
        assert_eq!(diag.causes, vec!["missing.abc".to_string()]);
        assert_eq!(
            diag.location.as_ref().and_then(|l| l.offset),
            Some(64),
            "diagnostic must retain offset metadata"
        );
        assert_eq!(diag, err.into_diagnostic());
    }

    #[test]
    fn execution_error_mapping_separates_cancel_and_resource_limit() {
        let cancel =
            ErekError::from_execution(ErrorStage::Taint, erek_analysis::ExecutionError::Cancelled);
        assert!(cancel.is_cancelled());
        assert_eq!(cancel.kind(), ErrorKind::Processing);
        assert!(
            cancel
                .source()
                .and_then(|s| s.downcast_ref::<erek_analysis::ExecutionError>())
                .is_some()
        );

        let limit = ErekError::from_execution(
            ErrorStage::Analyze,
            erek_analysis::ExecutionError::ResourceLimit {
                stage: "module_merge",
                detail: "FuncId overflow".to_string(),
            },
        );
        assert!(limit.is_resource_limit());
        assert_eq!(limit.kind(), ErrorKind::Processing);
    }
}
