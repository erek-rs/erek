//! Session-scoped, merge-safe opaque handles (`SnapshotId`, `ModuleIndex`,
//! `FuncRef`, `InstRef`, `DocumentRef`, `JobId`, `ScanId`, `FindingRef`) for
//! `erek::session::Session` (`#148`).
//!
//! Each top-level handle (`SnapshotId`, `JobId`, `ScanId`) packs a 32-bit
//! per-[`super::Session`] nonce in its high bits and a monotonic 32-bit
//! sequence number in its low bits (`NonZeroU64`). This distinguishes:
//! - handles forged or minted by a different `Session` ([`ErrorCode::UnknownHandle`]);
//! - handles minted by this `Session` that have since been closed or evicted
//!   (`seq < next_seq` -> [`ErrorCode::StaleHandle`], `O(1)` with zero tombstones);
//! - handles whose sequence has not yet been minted ([`ErrorCode::UnknownHandle`]).

use std::fmt;
use std::num::{NonZeroU32, NonZeroU64};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::error::{ErekError, ErrorCode, ErrorStage, Result};

static NEXT_SESSION_NONCE: Mutex<u32> = Mutex::new(1);

pub(crate) fn allocate_session_nonce() -> NonZeroU32 {
    let mut guard = NEXT_SESSION_NONCE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let cur = if *guard == 0 { 1 } else { *guard };
    *guard = cur.wrapping_add(1);
    if *guard == 0 {
        *guard = 1;
    }
    NonZeroU32::new(cur).unwrap_or(NonZeroU32::MIN)
}

#[inline]
const fn pack_handle(nonce: NonZeroU32, seq: NonZeroU32) -> NonZeroU64 {
    let raw = ((nonce.get() as u64) << 32) | (seq.get() as u64);
    // `nonce` and `seq` are both non-zero, so `raw` is strictly non-zero.
    match NonZeroU64::new(raw) {
        Some(v) => v,
        None => NonZeroU64::MIN,
    }
}

#[inline]
const fn unpack_handle(raw: NonZeroU64) -> (u32, u32) {
    let v = raw.get();
    ((v >> 32) as u32, v as u32)
}

#[derive(Debug)]
pub(crate) struct HandleSeq {
    nonce: NonZeroU32,
    next_seq: u32,
}

impl HandleSeq {
    pub(crate) const fn new(nonce: NonZeroU32) -> Self {
        Self { nonce, next_seq: 1 }
    }

    pub(crate) fn mint(&mut self, label: &str) -> Result<NonZeroU64> {
        let Some(seq) = NonZeroU32::new(self.next_seq) else {
            return Err(ErekError::new(
                ErrorStage::Session,
                ErrorCode::ResourceLimit,
                format!("session {label} handle counter exhausted u32::MAX"),
            ));
        };
        self.next_seq = self.next_seq.checked_add(1).ok_or_else(|| {
            ErekError::new(
                ErrorStage::Session,
                ErrorCode::ResourceLimit,
                format!("session {label} handle counter exhausted u32::MAX"),
            )
        })?;
        Ok(pack_handle(self.nonce, seq))
    }

    pub(crate) const fn classify_absent(&self, raw: NonZeroU64) -> ErrorCode {
        let (nonce, seq) = unpack_handle(raw);
        if nonce != self.nonce.get() || seq == 0 || seq >= self.next_seq {
            ErrorCode::UnknownHandle
        } else {
            ErrorCode::StaleHandle
        }
    }
}

/// Opaque session-scoped identifier of an immutable loaded or derived [`super::SnapshotSummary`].
///
/// Packs a process-scoped 32-bit session nonce in the high 32 bits and a
/// per-session monotonic sequence number in the low 32 bits (runtime session
/// identity — distinct from `N20` bit-exact codegen/analysis outputs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SnapshotId(pub(crate) NonZeroU64);

impl SnapshotId {
    /// Wrap a raw non-zero 64-bit wire token into a [`SnapshotId`].
    #[must_use]
    #[inline]
    pub const fn from_raw(raw: NonZeroU64) -> Self {
        Self(raw)
    }

    /// Raw non-zero 64-bit token value.
    #[must_use]
    #[inline]
    pub const fn raw(self) -> NonZeroU64 {
        self.0
    }
}

impl fmt::Display for SnapshotId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "snap:{:016x}", self.0.get())
    }
}

/// Zero-based module index within a snapshot's deterministic module list.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct ModuleIndex(pub u32);

impl ModuleIndex {
    /// Construct a [`ModuleIndex`] from a `u32` slot.
    #[must_use]
    #[inline]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    /// Raw `u32` index.
    #[must_use]
    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Zero-based `usize` slice index.
    #[must_use]
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for ModuleIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "mod:{}", self.0)
    }
}

/// Merge-safe function handle scoped to `(snapshot, module, local FuncId)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FuncRef {
    /// Owning snapshot handle.
    pub snapshot: SnapshotId,
    /// Zero-based module index inside `snapshot`.
    pub module: ModuleIndex,
    /// Pre-merge `FuncId` index within `module`.
    pub index: u32,
}

impl FuncRef {
    /// Convert `self.index` into an [`erek_ir::FuncId`].
    #[must_use]
    #[inline]
    pub const fn func_id(self) -> erek_ir::FuncId {
        erek_ir::FuncId::new(self.index)
    }
}

/// Merge-safe instruction handle scoped to its enclosing [`FuncRef`] and
/// pre-merge module-local `InstId` index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct InstRef {
    /// Enclosing function handle.
    pub func: FuncRef,
    /// Pre-merge `InstId` index within `func.module`.
    pub inst: u32,
}

impl InstRef {
    /// Convert `self.inst` into an [`erek_ir::InstId`].
    #[must_use]
    #[inline]
    pub const fn inst_id(self) -> erek_ir::InstId {
        erek_ir::InstId::new(self.inst)
    }
}

/// Virtual document variant addressable within a snapshot module.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DocumentKind {
    /// Single-file module rendering (`erek decompile` whole-module view).
    SingleModule,
    /// One entry in [`erek_decompile::PreparedDecompile::split_plan`]
    /// (`--split-modules` file view; `entry_index` stays invariant across
    /// [`erek_ir::SymbolOverlay`] display swaps).
    SplitEntry {
        /// Zero-based index into `PreparedDecompile::split_plan()`.
        entry_index: u32,
    },
}

/// Virtual decompiled document handle scoped to `(snapshot, module, kind)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DocumentRef {
    /// Owning snapshot handle.
    pub snapshot: SnapshotId,
    /// Zero-based module index inside `snapshot`.
    pub module: ModuleIndex,
    /// Whole-module vs split-file document selector.
    pub kind: DocumentKind,
}

/// Opaque session-scoped handle to an asynchronous background job.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct JobId(pub(crate) NonZeroU64);

impl JobId {
    /// Wrap a raw non-zero 64-bit wire token into a [`JobId`].
    #[must_use]
    #[inline]
    pub const fn from_raw(raw: NonZeroU64) -> Self {
        Self(raw)
    }

    /// Raw non-zero 64-bit token value.
    #[must_use]
    #[inline]
    pub const fn raw(self) -> NonZeroU64 {
        self.0
    }
}

impl fmt::Display for JobId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "job:{:016x}", self.0.get())
    }
}

/// Opaque session-scoped handle to a completed taint scan record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ScanId(pub(crate) NonZeroU64);

impl ScanId {
    /// Wrap a raw non-zero 64-bit wire token into a [`ScanId`].
    #[must_use]
    #[inline]
    pub const fn from_raw(raw: NonZeroU64) -> Self {
        Self(raw)
    }

    /// Raw non-zero 64-bit token value.
    #[must_use]
    #[inline]
    pub const fn raw(self) -> NonZeroU64 {
        self.0
    }
}

impl fmt::Display for ScanId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "scan:{:016x}", self.0.get())
    }
}

/// Handle to one taint finding (`0..finding_count`) inside a retained [`ScanId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FindingRef {
    /// Owning taint scan handle.
    pub scan: ScanId,
    /// Zero-based finding index within `scan`.
    pub index: u32,
}
