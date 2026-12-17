//! External bytecode offset provenance side table ([`BytecodeSpan`],
//! [`BytecodeProvenance`], [`ProvenanceOverflow`]).
//!
//! Semantic SSA IR structures ([`Module`], [`FunctionData`](crate::FunctionData),
//! [`Op`](crate::Op), and [`Inst`](crate::Inst)) remain strictly
//! format-independent (`ADR-01`) and carry zero file or method bytecode
//! offsets. Bridges and diagnostic consumers that need to correlate lifted
//! [`InstId`]s back to originating method-relative `[start_pc, end_pc)` byte
//! ranges populate an external [`BytecodeProvenance`] side table alongside the
//! lifted [`Module`].
//!
//! # Layout & Complexity
//!
//! - **Compact dense storage (`12` bytes per [`InstId`] slot)**:
//!   [`BytecodeProvenance`] packs `(FuncId, start_pc, end_pc)` into three
//!   contiguous `u32` words, reserving `u32::MAX` as the empty-slot sentinel
//!   instead of paying `16` bytes for `Option<BytecodeSpan>`.
//! - **Fallible, 32-bit-portable capacity bounds**: reservations enforce both
//!   the target `isize::MAX`-byte allocation bound and the portable 32-bit
//!   `i32::MAX`-byte (`178_956_970`-slot) dense ceiling via
//!   [`Vec::try_reserve`], returning [`ProvenanceOverflow`] (or `false` from
//!   [`BytecodeProvenance::set`]) without panicking, aborting, or mutating
//!   existing entries.
//! - **`O(1)` random access, canonical equality & `N20` deterministic iteration**:
//!   [`InstId`]-indexed lookups run in `O(1)`, [`BytecodeProvenance::iter`]
//!   yields populated entries in strictly ascending [`InstId`] order, and
//!   `PartialEq`/`Eq` compare semantic `(InstId, BytecodeSpan)` entries
//!   independently of pre-sized trailing sentinel slots.
//! - **Post-pass liveness pruning**: after dead-code elimination, block
//!   sweeping, or cross-function instruction splicing/inlining,
//!   [`BytecodeProvenance::retain_live_in_module`] prunes stale entries and
//!   trims trailing empty sentinel slots in a single `O(|live_insts| + len)`
//!   pass.
//!
//! # Examples
//!
//! ```
//! use erek_ir::{
//!     BinOp, BytecodeProvenance, BytecodeSpan, Dialect, FrameAbi, FuncBuilder, FunctionKind,
//!     InstId, Module, Op, Ty,
//! };
//!
//! let mut module = Module::new();
//! let name = module.sym.intern("add");
//! let mut b = FuncBuilder::new(
//!     &mut module,
//!     name,
//!     FunctionKind::Function,
//!     Dialect::DynamicEcma,
//!     FrameAbi::DYNAMIC_DEFAULT,
//!     &[Ty::Any, Ty::Any, Ty::Any, Ty::Any, Ty::Any],
//! );
//! let lhs = b.param(3).expect("formal lhs");
//! let rhs = b.param(4).expect("formal rhs");
//! let sum = b.emit_val(Op::BinaryOp { op: BinOp::Add, lhs, rhs }, Ty::Any);
//! b.ret(Some(sum));
//! let fid = b.finish();
//!
//! let mut prov = BytecodeProvenance::with_inst_capacity(module.insts.len());
//! prov.set(InstId::new(0), BytecodeSpan::new(fid, 0, 3));
//! prov.set(InstId::new(1), BytecodeSpan::new(fid, 3, 4));
//!
//! assert_eq!(prov.span_count(), 2);
//! assert_eq!(
//!     prov.get(InstId::new(0)).map(|s| s.byte_len()),
//!     Some(3),
//! );
//! prov.retain_live_in_module(&module);
//! assert_eq!(prov.span_count(), 2);
//! ```

use crate::id::{FuncId, InstId};
use crate::module::Module;

/// Capacity or index-limit error returned by
/// [`BytecodeProvenance::try_with_inst_capacity`] and
/// [`BytecodeProvenance::try_set`] when a requested slot count or ID reaches
/// the reserved `u32::MAX` sentinel, exceeds the portable `i32::MAX`-byte /
/// target `isize::MAX`-byte dense allocation limit, or fails allocator
/// reservation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[error("bytecode provenance table capacity overflow")]
pub struct ProvenanceOverflow;

/// Method-relative half-open bytecode byte range `[start_pc, end_pc)`
/// recording the originating bytecode instruction(s) of a lifted [`InstId`].
///
/// Stored exclusively in an external [`BytecodeProvenance`] side table
/// (never inside [`Module`] or [`Inst`](crate::Inst)) so semantic SSA IR passes
/// stay format-independent and [`Inst`](crate::Inst) retains its compact
/// `<= 64`-byte layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BytecodeSpan {
    /// Owning function in the lifted [`Module`].
    pub function: FuncId,
    /// Inclusive method-relative start byte offset.
    pub start_pc: u32,
    /// Exclusive method-relative end byte offset (`>= start_pc`).
    pub end_pc: u32,
}

impl BytecodeSpan {
    /// Construct a half-open bytecode byte span `[start_pc, end_pc)` owned by
    /// `function`, clamping `end_pc` to `>= start_pc`.
    #[inline]
    #[must_use]
    pub const fn new(function: FuncId, start_pc: u32, end_pc: u32) -> Self {
        let clamped_end = if end_pc < start_pc { start_pc } else { end_pc };
        Self {
            function,
            start_pc,
            end_pc: clamped_end,
        }
    }

    /// Byte length of this half-open span (`end_pc - start_pc`, saturating at
    /// `0` if constructed via struct literal with `end_pc < start_pc`).
    #[inline]
    #[must_use]
    pub const fn byte_len(&self) -> u32 {
        self.end_pc.saturating_sub(self.start_pc)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PackedSpan {
    func_raw: u32,
    start_pc: u32,
    end_pc: u32,
}

const _: () = assert!(core::mem::size_of::<PackedSpan>() == 12);

/// Portable upper bound on dense [`PackedSpan`] slot count (`178_956_970`
/// slots, `~2.0 GiB`): matches the 32-bit `isize::MAX`-byte `Vec` ceiling
/// (`i32::MAX / 12`) across all target pointer widths so oversized or corrupted
/// `InstId`s (such as `InstId(u32::MAX - 1)`) deterministically return
/// [`ProvenanceOverflow`] before overcommitting or faulting multi-tens-of-GiB
/// allocations on 64-bit hosts.
const MAX_PROVENANCE_SLOTS: usize = (i32::MAX as usize) / core::mem::size_of::<PackedSpan>();

impl PackedSpan {
    const NONE_FUNC: u32 = u32::MAX;
    const NONE: Self = Self {
        func_raw: Self::NONE_FUNC,
        start_pc: 0,
        end_pc: 0,
    };

    #[inline]
    const fn is_present(self) -> bool {
        self.func_raw != Self::NONE_FUNC
    }

    #[inline]
    const fn decode(self) -> Option<BytecodeSpan> {
        if self.func_raw == Self::NONE_FUNC {
            None
        } else {
            Some(BytecodeSpan {
                function: FuncId::new(self.func_raw),
                start_pc: self.start_pc,
                end_pc: self.end_pc,
            })
        }
    }
}

#[inline]
const fn within_slot_budget(slot_len: usize) -> bool {
    if slot_len > MAX_PROVENANCE_SLOTS {
        return false;
    }
    match slot_len.checked_mul(core::mem::size_of::<PackedSpan>()) {
        Some(bytes) => bytes <= isize::MAX as usize,
        None => false,
    }
}

/// Dense [`InstId`]-indexed side table mapping lifted instructions to their
/// originating method-relative [`BytecodeSpan`]s.
///
/// Backed by a flat `12`-byte-per-slot table using `u32::MAX` as the reserved
/// [`FuncId`] sentinel (`12` bytes per [`InstId`] instead of `16` bytes for
/// `Option<BytecodeSpan>`). Two [`BytecodeProvenance`] tables compare equal iff
/// they contain the exact same populated `(InstId, BytecodeSpan)` entries,
/// regardless of pre-allocated trailing sentinel slots.
#[derive(Clone, Debug, Default)]
pub struct BytecodeProvenance {
    slots: Vec<PackedSpan>,
}

impl PartialEq for BytecodeProvenance {
    fn eq(&self, other: &Self) -> bool {
        self.iter().eq(other.iter())
    }
}

impl Eq for BytecodeProvenance {}

impl BytecodeProvenance {
    /// Create an empty provenance side table with zero allocated capacity.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self { slots: Vec::new() }
    }

    /// Fallibly allocate a provenance side table pre-sized to `inst_len`
    /// unpopulated [`InstId`] slots.
    ///
    /// # Errors
    ///
    /// Returns [`ProvenanceOverflow`] without panicking or aborting when
    /// `inst_len` exceeds the portable dense slot limit (`i32::MAX / 12` slots,
    /// `<= isize::MAX` bytes) or when the global allocator rejects the
    /// reservation.
    pub fn try_with_inst_capacity(inst_len: usize) -> Result<Self, ProvenanceOverflow> {
        if inst_len == 0 {
            return Ok(Self::new());
        }
        if !within_slot_budget(inst_len) {
            return Err(ProvenanceOverflow);
        }
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(inst_len)
            .map_err(|_| ProvenanceOverflow)?;
        slots.resize(inst_len, PackedSpan::NONE);
        Ok(Self { slots })
    }

    /// Allocate a provenance side table pre-sized to `inst_len` unpopulated
    /// [`InstId`] slots, falling back to an empty table if `inst_len` exceeds
    /// representable capacity.
    ///
    /// Prefer [`Self::try_with_inst_capacity`] when pre-sizing from untrusted
    /// or potentially oversized instruction counts that require explicit
    /// [`ProvenanceOverflow`] reporting.
    #[inline]
    #[must_use]
    pub fn with_inst_capacity(inst_len: usize) -> Self {
        Self::try_with_inst_capacity(inst_len).unwrap_or_default()
    }

    /// Number of indexed [`InstId`] slots currently in the dense table
    /// (including unpopulated sentinel slots; see [`Self::span_count`] for the
    /// number of populated entries).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Return `true` iff the underlying dense slot table has length `0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Count the number of populated (non-sentinel) [`InstId`] span entries.
    #[must_use]
    pub fn span_count(&self) -> usize {
        self.slots.iter().filter(|slot| slot.is_present()).count()
    }

    /// Look up the [`BytecodeSpan`] recorded for `inst` in `O(1)` time.
    #[inline]
    #[must_use]
    pub fn get(&self, inst: InstId) -> Option<BytecodeSpan> {
        self.slots
            .get(inst.index())
            .copied()
            .and_then(PackedSpan::decode)
    }

    /// Fallibly record or overwrite the [`BytecodeSpan`] of `inst`.
    ///
    /// Extends the underlying slot table with empty sentinel entries when
    /// `inst.index() >= self.len()` and clamps `span.end_pc` to
    /// `>= span.start_pc`.
    ///
    /// # Errors
    ///
    /// Returns [`ProvenanceOverflow`] (leaving `self` completely unmodified)
    /// when `inst` or `span.function` uses the reserved `u32::MAX` sentinel,
    /// when `inst.index() + 1` exceeds the portable dense slot limit
    /// (`i32::MAX / 12` slots, `<= isize::MAX` bytes), or when
    /// [`Vec::try_reserve`] fails.
    #[inline]
    pub fn try_set(&mut self, inst: InstId, span: BytecodeSpan) -> Result<(), ProvenanceOverflow> {
        if span.function.raw() == PackedSpan::NONE_FUNC || inst.raw() == PackedSpan::NONE_FUNC {
            return Err(ProvenanceOverflow);
        }
        let idx = inst.index();
        let min_len = idx.checked_add(1).ok_or(ProvenanceOverflow)?;
        if min_len > self.slots.len() {
            if !within_slot_budget(min_len) {
                return Err(ProvenanceOverflow);
            }
            self.slots
                .try_reserve(min_len - self.slots.len())
                .map_err(|_| ProvenanceOverflow)?;
            self.slots.resize(min_len, PackedSpan::NONE);
        }
        self.slots[idx] = PackedSpan {
            func_raw: span.function.raw(),
            start_pc: span.start_pc,
            end_pc: span.end_pc.max(span.start_pc),
        };
        Ok(())
    }

    /// Record or overwrite the [`BytecodeSpan`] of `inst`, returning `true` if
    /// the span was stored and `false` if rejected by [`Self::try_set`].
    ///
    /// Never panics or aborts on reserved `u32::MAX` sentinel IDs or capacity
    /// overflow (including 32-bit `isize::MAX` limits), leaving the table
    /// unchanged on failure.
    #[inline]
    pub fn set(&mut self, inst: InstId, span: BytecodeSpan) -> bool {
        self.try_set(inst, span).is_ok()
    }

    /// Clear any [`BytecodeSpan`] recorded for `inst` and trim trailing
    /// unpopulated sentinel slots.
    ///
    /// Out-of-bounds [`InstId`]s do not touch populated entries (any pre-sized
    /// trailing unpopulated sentinel slots are still trimmed).
    #[inline]
    pub fn clear(&mut self, inst: InstId) {
        if let Some(slot) = self.slots.get_mut(inst.index()) {
            *slot = PackedSpan::NONE;
        }
        self.trim_trailing_empty();
    }

    /// Prune spans whose [`InstId`] is no longer live inside its recorded
    /// owning [`FuncId`] in `module`, truncate any slots beyond
    /// `module.insts.len()`, and trim trailing unpopulated sentinel slots.
    ///
    /// Walks `module.functions` -> `fd.blocks` -> `blk.insts` in a single
    /// `O(|live_insts|)` pass to compute each live instruction's current owning
    /// function, then clears dead instructions as well as instructions spliced
    /// or inlined into a different function (whose method-relative bytecode
    /// offsets no longer belong to the new owner).
    pub fn retain_live_in_module(&mut self, module: &Module) {
        if self.slots.len() > module.insts.len() {
            self.slots.truncate(module.insts.len());
        }
        self.trim_trailing_empty();
        let tracked_len = self.slots.len();
        if tracked_len == 0 {
            return;
        }

        let mut live_owner = vec![PackedSpan::NONE_FUNC; tracked_len];
        for (func_idx, fd) in module.functions.iter().enumerate() {
            let Ok(func_raw) = u32::try_from(func_idx) else {
                break;
            };
            if func_raw == PackedSpan::NONE_FUNC {
                break;
            }
            for &bid in &fd.blocks {
                let Some(blk) = module.blocks.get(bid.index()) else {
                    continue;
                };
                for &iid in &blk.insts {
                    if let Some(slot) = live_owner.get_mut(iid.index()) {
                        *slot = func_raw;
                    }
                }
            }
        }

        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.is_present() && live_owner.get(idx).copied() != Some(slot.func_raw) {
                *slot = PackedSpan::NONE;
            }
        }
        self.trim_trailing_empty();
    }

    /// Iterate over all populated `(InstId, BytecodeSpan)` entries in `N20`
    /// deterministic ascending [`InstId`] order.
    pub fn iter(&self) -> impl Iterator<Item = (InstId, BytecodeSpan)> + '_ {
        self.slots.iter().enumerate().filter_map(|(idx, slot)| {
            let inst_raw = u32::try_from(idx).ok()?;
            if inst_raw == PackedSpan::NONE_FUNC {
                return None;
            }
            slot.decode().map(|span| (InstId::new(inst_raw), span))
        })
    }

    /// Shrink excess capacity of the underlying dense slot vector to fit its
    /// current length.
    #[inline]
    pub fn shrink_to_fit(&mut self) {
        self.slots.shrink_to_fit();
    }

    /// Approximate heap memory footprint of this provenance table in bytes.
    ///
    /// Accounts for the allocated capacity of the underlying `12`-byte-per-slot
    /// dense span vector using 32-bit-safe saturating `u64` arithmetic.
    #[inline]
    #[must_use]
    pub fn approx_heap_bytes(&self) -> u64 {
        (self.slots.capacity() as u64).saturating_mul(core::mem::size_of::<PackedSpan>() as u64)
    }

    #[inline]
    fn trim_trailing_empty(&mut self) {
        while self.slots.last().is_some_and(|s| !s.is_present()) {
            self.slots.pop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BinOp, Dialect, FrameAbi, FuncBuilder, FunctionKind, Inst, Op, Ty, verify_module};

    #[test]
    fn packed_span_and_ir_layouts_stay_compact() {
        assert_eq!(core::mem::size_of::<PackedSpan>(), 12);
        assert_eq!(core::mem::size_of::<BytecodeSpan>(), 12);
        assert!(core::mem::size_of::<Op>() <= 40);
        assert!(core::mem::size_of::<Inst>() <= 64);
    }

    #[test]
    fn get_set_clear_sparse_autogrow_and_trailing_trim() {
        let mut prov = BytecodeProvenance::new();
        assert!(prov.is_empty());
        assert_eq!(prov.len(), 0);
        assert_eq!(prov.span_count(), 0);
        assert_eq!(prov.get(InstId::new(4)), None);

        let f0 = FuncId::new(0);
        let s4 = BytecodeSpan::new(f0, 12, 18);
        assert!(prov.set(InstId::new(4), s4));
        assert!(!prov.is_empty());
        assert_eq!(prov.len(), 5);
        assert_eq!(prov.span_count(), 1);
        assert_eq!(prov.get(InstId::new(0)), None);
        assert_eq!(prov.get(InstId::new(3)), None);
        assert_eq!(prov.get(InstId::new(4)), Some(s4));

        // Overwrite existing slot and populate an earlier sparse slot.
        let s4_updated = BytecodeSpan::new(f0, 12, 20);
        let s1 = BytecodeSpan::new(FuncId::new(2), 0, 5);
        assert_eq!(prov.try_set(InstId::new(4), s4_updated), Ok(()));
        assert!(prov.set(InstId::new(1), s1));
        assert_eq!(prov.len(), 5);
        assert_eq!(prov.span_count(), 2);
        assert_eq!(prov.get(InstId::new(1)), Some(s1));
        assert_eq!(prov.get(InstId::new(4)), Some(s4_updated));

        // Clearing an interior slot preserves `len()` up to the highest populated `InstId`.
        prov.clear(InstId::new(1));
        prov.clear(InstId::new(99));
        assert_eq!(prov.len(), 5);
        assert_eq!(prov.span_count(), 1);
        assert_eq!(prov.get(InstId::new(1)), None);
        assert_eq!(prov.get(InstId::new(4)), Some(s4_updated));

        prov.shrink_to_fit();
        assert_eq!(prov.len(), 5);
        assert_eq!(prov.get(InstId::new(4)), Some(s4_updated));

        // Clearing the final highest populated slot trims all trailing empty sentinel slots.
        prov.clear(InstId::new(4));
        assert!(prov.is_empty());
        assert_eq!(prov.len(), 0);
        assert_eq!(prov.span_count(), 0);
    }

    #[test]
    fn u32_max_sentinel_and_capacity_overflow_safety() {
        let mut prov = BytecodeProvenance::try_with_inst_capacity(3).expect("3 slots");
        assert_eq!(prov.len(), 3);
        assert_eq!(prov.span_count(), 0);

        let valid = BytecodeSpan::new(FuncId::new(1), 4, 8);
        assert_eq!(prov.try_set(InstId::new(1), valid), Ok(()));

        // `FuncId(u32::MAX)` is the reserved sentinel and must be rejected
        // without corrupting an already-populated slot or growing the table.
        let sentinel_span = BytecodeSpan::new(FuncId::new(u32::MAX), 10, 20);
        assert_eq!(
            prov.try_set(InstId::new(1), sentinel_span),
            Err(ProvenanceOverflow),
        );
        assert!(!prov.set(InstId::new(1), sentinel_span));
        assert!(!prov.set(
            InstId::new(9),
            BytecodeSpan::new(FuncId::new(u32::MAX), 0, 2),
        ));
        assert_eq!(prov.len(), 3);
        assert_eq!(prov.span_count(), 1);
        assert_eq!(prov.get(InstId::new(1)), Some(valid));
        assert_eq!(prov.get(InstId::new(9)), None);

        // `InstId(u32::MAX)` and oversized indices (`u32::MAX - 1`, 32-bit `isize::MAX / 12`)
        // fail cleanly with `ProvenanceOverflow` / `false` without panicking or mutating `prov`.
        for bad_inst in [
            InstId::new(u32::MAX),
            InstId::new(u32::MAX - 1),
            InstId::new((i32::MAX as u32) / 12),
        ] {
            assert_eq!(prov.try_set(bad_inst, valid), Err(ProvenanceOverflow));
            assert!(!prov.set(bad_inst, valid));
            assert_eq!(prov.get(bad_inst), None);
        }
        assert_eq!(prov.len(), 3);
        assert_eq!(prov.span_count(), 1);
        assert_eq!(prov.get(InstId::new(1)), Some(valid));

        // `clear` on out-of-bounds `u32::MAX` trims trailing empty slot `2` down to `len() == 2`
        // while keeping `InstId(1)` intact.
        prov.clear(InstId::new(u32::MAX));
        assert_eq!(prov.len(), 2);
        assert_eq!(prov.span_count(), 1);
        assert_eq!(prov.get(InstId::new(1)), Some(valid));

        // Oversized `try_with_inst_capacity` / `with_inst_capacity` requests fail cleanly.
        let over_isize_slots = (isize::MAX as usize) / core::mem::size_of::<PackedSpan>() + 1;
        assert_eq!(
            BytecodeProvenance::try_with_inst_capacity(usize::MAX),
            Err(ProvenanceOverflow),
        );
        assert_eq!(
            BytecodeProvenance::try_with_inst_capacity(over_isize_slots),
            Err(ProvenanceOverflow),
        );
        assert_eq!(
            BytecodeProvenance::try_with_inst_capacity(MAX_PROVENANCE_SLOTS + 1),
            Err(ProvenanceOverflow),
        );
        assert!(BytecodeProvenance::with_inst_capacity(usize::MAX).is_empty());
        assert!(BytecodeProvenance::with_inst_capacity(over_isize_slots).is_empty());
    }

    #[test]
    fn end_pc_clamping_and_byte_len() {
        let f = FuncId::new(0);
        let clamped_ctor = BytecodeSpan::new(f, 40, 12);
        assert_eq!(clamped_ctor.start_pc, 40);
        assert_eq!(clamped_ctor.end_pc, 40);
        assert_eq!(clamped_ctor.byte_len(), 0);

        // Direct struct literal with `end_pc < start_pc` also saturates `byte_len()`
        // and is clamped upon `BytecodeProvenance::set`.
        let raw_inverted = BytecodeSpan {
            function: f,
            start_pc: 25,
            end_pc: 10,
        };
        assert_eq!(raw_inverted.byte_len(), 0);

        let mut prov = BytecodeProvenance::new();
        assert!(prov.set(InstId::new(0), raw_inverted));
        assert_eq!(prov.get(InstId::new(0)), Some(BytecodeSpan::new(f, 25, 25)));
    }

    #[test]
    fn retain_live_in_module_prunes_dead_spliced_out_of_range_and_trims_trailing() {
        let mut module = Module::new();
        let f0_name = module.sym.intern("alpha");
        let mut b0 = FuncBuilder::new(
            &mut module,
            f0_name,
            FunctionKind::Function,
            Dialect::DynamicEcma,
            FrameAbi::DYNAMIC_DEFAULT,
            &[Ty::Any, Ty::Any, Ty::Any, Ty::Any, Ty::Any],
        );
        let a = b0.param(3).expect("formal a");
        let b = b0.param(4).expect("formal b");
        let dead_sum = b0.emit_val(
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: a,
                rhs: b,
            },
            Ty::Any,
        );
        let live_mov = b0.emit_val(Op::Mov { src: a }, Ty::Any);
        let _ = dead_sum;
        b0.ret(Some(live_mov));
        let f0 = b0.finish();

        let f1_name = module.sym.intern("beta");
        let mut b1 = FuncBuilder::new(
            &mut module,
            f1_name,
            FunctionKind::Function,
            Dialect::DynamicEcma,
            FrameAbi::DYNAMIC_DEFAULT,
            &[Ty::Any, Ty::Any, Ty::Any, Ty::Any],
        );
        let x = b1.param(3).expect("formal x");
        let spliced = b1.emit_val(Op::Mov { src: x }, Ty::Any);
        b1.ret(Some(spliced));
        let f1 = b1.finish();
        assert!(verify_module(&module).is_ok());

        // f0 owns InstId(0) (dead_sum), InstId(1) (live_mov), InstId(2) (Return).
        // f1 owns InstId(3) (spliced), InstId(4) (Return).
        assert_eq!(module.insts.len(), 5);

        let mut prov = BytecodeProvenance::with_inst_capacity(12);
        prov.set(InstId::new(0), BytecodeSpan::new(f0, 0, 3));
        prov.set(InstId::new(1), BytecodeSpan::new(f0, 3, 5));
        prov.set(InstId::new(2), BytecodeSpan::new(f0, 5, 6));
        // Simulate an instruction originally recorded against `f0` that now lives in `f1`,
        // plus `InstId(4)` owned properly by `f1`, plus trailing out-of-range `InstId(8)`.
        prov.set(InstId::new(3), BytecodeSpan::new(f0, 9, 11));
        prov.set(InstId::new(4), BytecodeSpan::new(f1, 2, 3));
        prov.set(InstId::new(8), BytecodeSpan::new(f1, 20, 24));
        assert_eq!(prov.len(), 12);
        assert_eq!(prov.span_count(), 6);

        // Simulate DCE removing `InstId(0)` from f0's entry block.
        let f0_entry = module.func(f0).expect("f0").blocks[0];
        module
            .block_mut(f0_entry)
            .expect("f0 entry")
            .insts
            .retain(|&iid| iid != InstId::new(0));
        assert!(verify_module(&module).is_ok());

        prov.retain_live_in_module(&module);

        assert_eq!(prov.len(), 5);
        assert_eq!(prov.span_count(), 3);
        assert_eq!(prov.get(InstId::new(0)), None); // pruned dead inst
        assert_eq!(prov.get(InstId::new(1)), Some(BytecodeSpan::new(f0, 3, 5)));
        assert_eq!(prov.get(InstId::new(2)), Some(BytecodeSpan::new(f0, 5, 6)));
        assert_eq!(prov.get(InstId::new(3)), None); // pruned cross-function owner mismatch
        assert_eq!(prov.get(InstId::new(4)), Some(BytecodeSpan::new(f1, 2, 3)));
        assert_eq!(prov.get(InstId::new(8)), None); // truncated past module.insts.len()

        // If `InstId(4)` also carried a mismatched owner, `retain_live_in_module`
        // trims trailing empty slots `[3, 4]` down to `len() == 3` (`InstId(2)`).
        prov.set(InstId::new(4), BytecodeSpan::new(f0, 7, 8));
        prov.retain_live_in_module(&module);
        assert_eq!(prov.len(), 3);
        assert_eq!(prov.span_count(), 2);
    }

    #[test]
    fn retain_live_in_module_with_small_table_on_larger_module() {
        let mut module = Module::new();
        let f0_name = module.sym.intern("head");
        let mut b0 = FuncBuilder::new(
            &mut module,
            f0_name,
            FunctionKind::Function,
            Dialect::DynamicEcma,
            FrameAbi::DYNAMIC_DEFAULT,
            &[Ty::Any, Ty::Any, Ty::Any, Ty::Any],
        );
        let p = b0.param(3).expect("formal p");
        let dead = b0.emit_val(Op::Mov { src: p }, Ty::Any);
        let kept = b0.emit_val(Op::Mov { src: p }, Ty::Any);
        let _ = dead;
        b0.ret(Some(kept));
        let f0 = b0.finish();

        // Append many subsequent unrecorded instructions so `prov.len() << module.insts.len()`.
        let f1_name = module.sym.intern("tail");
        let mut b1 = FuncBuilder::new(
            &mut module,
            f1_name,
            FunctionKind::Function,
            Dialect::DynamicEcma,
            FrameAbi::DYNAMIC_DEFAULT,
            &[Ty::Any, Ty::Any, Ty::Any, Ty::Any],
        );
        let mut cur = b1.param(3).expect("formal q");
        for _ in 0..32 {
            cur = b1.emit_val(Op::Mov { src: cur }, Ty::Any);
        }
        b1.ret(Some(cur));
        let _f1 = b1.finish();
        assert!(verify_module(&module).is_ok());
        assert!(module.insts.len() > 30);

        let mut prov = BytecodeProvenance::new();
        prov.set(InstId::new(0), BytecodeSpan::new(f0, 0, 2));
        prov.set(InstId::new(1), BytecodeSpan::new(f0, 2, 4));
        assert_eq!(prov.len(), 2);
        assert!(prov.len() < module.insts.len());

        let f0_entry = module.func(f0).expect("f0").blocks[0];
        module
            .block_mut(f0_entry)
            .expect("f0 entry")
            .insts
            .retain(|&iid| iid != InstId::new(0));
        assert!(verify_module(&module).is_ok());

        prov.retain_live_in_module(&module);
        assert_eq!(prov.len(), 2);
        assert_eq!(prov.span_count(), 1);
        assert_eq!(prov.get(InstId::new(0)), None);
        assert_eq!(prov.get(InstId::new(1)), Some(BytecodeSpan::new(f0, 2, 4)));
    }

    #[test]
    fn semantic_eq_ignores_trailing_capacity_and_iter_is_deterministic() {
        let f0 = FuncId::new(0);
        let f1 = FuncId::new(1);

        // Empty tables compare equal regardless of pre-allocated sentinel slot count.
        assert_eq!(
            BytecodeProvenance::with_inst_capacity(64),
            BytecodeProvenance::new(),
        );

        let mut prov_a = BytecodeProvenance::with_inst_capacity(64);
        prov_a.set(InstId::new(9), BytecodeSpan::new(f1, 30, 34));
        prov_a.set(InstId::new(2), BytecodeSpan::new(f0, 4, 8));
        prov_a.set(InstId::new(5), BytecodeSpan::new(f0, 12, 14));
        prov_a.set(InstId::new(0), BytecodeSpan::new(f0, 0, 4));
        // Keep `prov_a` with trailing unpopulated sentinel slots by re-pre-sizing a peer table.
        let mut prov_preallocated = BytecodeProvenance::with_inst_capacity(64);
        prov_preallocated.set(InstId::new(0), BytecodeSpan::new(f0, 0, 4));
        prov_preallocated.set(InstId::new(2), BytecodeSpan::new(f0, 4, 8));
        prov_preallocated.set(InstId::new(9), BytecodeSpan::new(f1, 30, 34));
        assert_eq!(prov_preallocated.len(), 64);

        prov_a.clear(InstId::new(5));
        assert_eq!(prov_a.len(), 10);

        let mut prov_b = BytecodeProvenance::new();
        prov_b.set(InstId::new(0), BytecodeSpan::new(f0, 0, 4));
        prov_b.set(InstId::new(2), BytecodeSpan::new(f0, 4, 8));
        prov_b.set(InstId::new(9), BytecodeSpan::new(f1, 30, 34));
        assert_eq!(prov_b.len(), 10);

        assert_eq!(prov_preallocated, prov_b);
        assert_eq!(prov_a, prov_preallocated);

        let mut prov_diff = prov_b.clone();
        prov_diff.set(InstId::new(2), BytecodeSpan::new(f0, 4, 9));
        assert_ne!(prov_diff, prov_preallocated);

        let entries: Vec<(InstId, BytecodeSpan)> = prov_preallocated.iter().collect();
        assert_eq!(
            entries,
            vec![
                (InstId::new(0), BytecodeSpan::new(f0, 0, 4)),
                (InstId::new(2), BytecodeSpan::new(f0, 4, 8)),
                (InstId::new(9), BytecodeSpan::new(f1, 30, 34)),
            ],
        );
    }

    #[test]
    fn approx_heap_bytes_grows_monotonically_and_shrinks_on_fit() {
        let mut prov = BytecodeProvenance::new();
        let p0 = prov.approx_heap_bytes();
        assert_eq!(p0, 0);

        let f0 = FuncId::new(0);
        assert!(prov.set(InstId::new(0), BytecodeSpan::new(f0, 0, 2)));
        let p1 = prov.approx_heap_bytes();
        assert!(p1 >= 12);

        assert!(prov.set(InstId::new(32), BytecodeSpan::new(f0, 2, 6)));
        let p2 = prov.approx_heap_bytes();
        assert!(p2 > p1);

        assert!(prov.set(InstId::new(128), BytecodeSpan::new(f0, 6, 10)));
        let p3 = prov.approx_heap_bytes();
        assert!(p3 > p2);

        prov.clear(InstId::new(128));
        prov.clear(InstId::new(32));
        prov.shrink_to_fit();
        let p_shrunk = prov.approx_heap_bytes();
        assert!(p_shrunk < p3);
        assert!(p_shrunk >= 12);
    }
}
