//! Deterministic FIFO worklist with [`BitSet`]-backed in-queue deduplication (`N20`).

use std::collections::VecDeque;

use crate::collections::BitSet;
use crate::id::{BlockId, ClassId, ConstId, FieldId, FuncId, InstId, ModuleRecordId, Sym, ValueId};

/// Maximum valid `0`-based dense arena index (`(u32::MAX - 1) as usize`).
///
/// All `u32`-backed IR arena identifiers reserve `u32::MAX` as an invalid /
/// sentinel value, so valid dense arena indices lie strictly in
/// `0..=MAX_VALID_DENSE_INDEX` (`< SENTINEL_INDEX`).
const MAX_VALID_DENSE_INDEX: usize = (u32::MAX - 1) as usize;

/// Reserved out-of-band sentinel index (`u32::MAX as usize`).
const SENTINEL_INDEX: usize = u32::MAX as usize;

#[inline(always)]
fn checked_dense_u32(index: usize) -> u32 {
    match u32::try_from(index) {
        Ok(raw) if (raw as usize) < SENTINEL_INDEX => raw,
        _ => panic!(
            "DenseId index {index} exceeds maximum valid arena index {MAX_VALID_DENSE_INDEX} (u32::MAX is reserved sentinel)"
        ),
    }
}

/// Dense `0`-based arena identifier convertible to and from `usize` for
/// bitset-backed worklists and dense index tables.
///
/// # Sentinel & Bounds Contract
///
/// All `u32`-backed IR arena identifiers (`FuncId`, `BlockId`, `InstId`,
/// `ValueId`, `ClassId`, `ConstId`, `FieldId`, `Sym`, `ModuleRecordId`, and
/// raw `u32`) reserve `u32::MAX` as an out-of-band invalid / sentinel value:
///
/// - Valid dense arena indices lie strictly in `0..(u32::MAX as usize)`
///   (`0..=(u32::MAX - 1) as usize`).
/// - [`DenseId::index`] returns `u32::MAX as usize` for a sentinel value so
///   collections such as [`Worklist`] can ignore sentinels in `O(1)` without
///   growing backing bitsets.
/// - [`DenseId::from_index`] checks `u32::try_from(index)` and panics if
///   `index >= u32::MAX as usize` rather than silently truncating on 64-bit
///   targets or synthesizing the reserved `u32::MAX` sentinel.
pub trait DenseId: Copy + Eq {
    /// Zero-based dense index of this identifier (`u32::MAX as usize` when
    /// carrying the reserved `u32::MAX` sentinel).
    fn index(self) -> usize;

    /// Reconstruct a valid non-sentinel identifier from its zero-based dense
    /// index (`0..(u32::MAX as usize)`).
    ///
    /// # Panics
    ///
    /// Panics if `index >= u32::MAX as usize`.
    fn from_index(index: usize) -> Self;
}

macro_rules! impl_dense_id {
    ($($ty:ident),+ $(,)?) => {
        $(
            impl DenseId for $ty {
                #[inline(always)]
                fn index(self) -> usize {
                    self.0 as usize
                }

                #[inline(always)]
                fn from_index(index: usize) -> Self {
                    Self(checked_dense_u32(index))
                }
            }
        )+
    };
}

impl_dense_id!(
    FuncId,
    BlockId,
    InstId,
    ValueId,
    ClassId,
    ConstId,
    FieldId,
    Sym,
    ModuleRecordId,
);

impl DenseId for u32 {
    #[inline(always)]
    fn index(self) -> usize {
        self as usize
    }

    #[inline(always)]
    fn from_index(index: usize) -> Self {
        checked_dense_u32(index)
    }
}

/// Deterministic FIFO worklist with `O(1)` [`BitSet`]-backed in-queue
/// deduplication (`N20`).
///
/// An item present in the queue cannot be enqueued a second time until it is
/// popped via [`Self::pop`] (or cleared via [`Self::clear`]), after which it
/// may be woken and pushed again during iterative fixed-point solving.
///
/// # Sentinel Safety
///
/// Any item with `item.index() >= u32::MAX as usize` (such as the reserved
/// `u32::MAX` invalid-ID sentinel) is treated as an out-of-band sentinel:
/// [`Self::push`] and [`Self::contains`] immediately return `false` in `O(1)`
/// without enqueuing the item or growing the backing [`BitSet`].
#[derive(Clone, Debug)]
pub struct Worklist<K: DenseId> {
    queue: VecDeque<K>,
    in_queue: BitSet,
}

impl<K: DenseId> Default for Worklist<K> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<K: DenseId> Worklist<K> {
    /// Construct an empty worklist with zero initial domain preallocation.
    #[must_use]
    #[inline]
    pub fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            in_queue: BitSet::new(0),
        }
    }

    /// Construct an empty worklist whose deduplication [`BitSet`] is pre-sized
    /// for dense indices in `0..domain_len` (clamped to `u32::MAX as usize`).
    #[must_use]
    #[inline]
    pub fn with_domain(domain_len: usize) -> Self {
        Self {
            queue: VecDeque::new(),
            in_queue: BitSet::new(domain_len.min(SENTINEL_INDEX)),
        }
    }

    /// Enqueue `item` at the tail if it is a valid dense identifier
    /// (`item.index() < u32::MAX as usize`) and not currently in the worklist,
    /// returning `true` iff `item` was newly enqueued.
    ///
    /// Sentinel values (`item.index() >= u32::MAX as usize`) are ignored in
    /// `O(1)` and return `false` without mutating the queue or growing the
    /// backing [`BitSet`].
    #[inline]
    pub fn push(&mut self, item: K) -> bool {
        let idx = item.index();
        if idx >= SENTINEL_INDEX {
            return false;
        }
        if self.in_queue.set(idx) {
            self.queue.push_back(item);
            true
        } else {
            false
        }
    }

    /// Enqueue all items from `iter` in iteration order (skipping duplicates
    /// already in the worklist), returning the count of newly enqueued items.
    pub fn extend<I: IntoIterator<Item = K>>(&mut self, iter: I) -> usize {
        let mut added = 0usize;
        for item in iter {
            if self.push(item) {
                added += 1;
            }
        }
        added
    }

    /// Pop the oldest item from the head of the FIFO queue and clear its
    /// in-queue bit so it can be re-enqueued on subsequent updates.
    #[inline]
    pub fn pop(&mut self) -> Option<K> {
        let item = self.queue.pop_front()?;
        let cleared = self.in_queue.clear(item.index());
        debug_assert!(
            cleared,
            "popped worklist item must have been marked in_queue"
        );
        Some(item)
    }

    /// Return `true` iff `item` is currently queued in the worklist.
    ///
    /// Sentinel values (`item.index() >= u32::MAX as usize`) always return
    /// `false` in `O(1)`.
    #[must_use]
    #[inline]
    pub fn contains(&self, item: K) -> bool {
        let idx = item.index();
        if idx >= SENTINEL_INDEX {
            return false;
        }
        self.in_queue.contains(idx)
    }

    /// Number of distinct items currently waiting in the queue.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.queue.len()
    }

    /// Return `true` iff the queue contains zero items.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    /// Remove all queued items and reset all in-queue bits while retaining
    /// allocated buffer capacities.
    #[inline]
    pub fn clear(&mut self) {
        if self.queue.len() < self.in_queue.words().len() {
            while let Some(item) = self.queue.pop_front() {
                self.in_queue.clear(item.index());
            }
        } else {
            self.queue.clear();
            self.in_queue.clear_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_dense_id_roundtrip<K: DenseId + core::fmt::Debug>(idx: usize) {
        let id = K::from_index(idx);
        assert_eq!(DenseId::index(id), idx);
    }

    #[test]
    fn dense_id_roundtrips_for_all_ir_ids_and_u32() {
        for idx in [0usize, 1, 63, 64, 4096, MAX_VALID_DENSE_INDEX] {
            assert_dense_id_roundtrip::<FuncId>(idx);
            assert_dense_id_roundtrip::<BlockId>(idx);
            assert_dense_id_roundtrip::<InstId>(idx);
            assert_dense_id_roundtrip::<ValueId>(idx);
            assert_dense_id_roundtrip::<ClassId>(idx);
            assert_dense_id_roundtrip::<ConstId>(idx);
            assert_dense_id_roundtrip::<FieldId>(idx);
            assert_dense_id_roundtrip::<Sym>(idx);
            assert_dense_id_roundtrip::<ModuleRecordId>(idx);
            assert_dense_id_roundtrip::<u32>(idx);
        }
    }

    #[test]
    #[should_panic(expected = "exceeds maximum valid arena index")]
    fn dense_id_func_id_from_index_rejects_u32_max_sentinel() {
        let _ = FuncId::from_index(u32::MAX as usize);
    }

    #[test]
    #[should_panic(expected = "exceeds maximum valid arena index")]
    fn dense_id_u32_from_index_rejects_u32_max_sentinel() {
        let _ = u32::from_index(u32::MAX as usize);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    #[should_panic(expected = "exceeds maximum valid arena index")]
    fn dense_id_func_id_from_index_rejects_above_u32_max_on_64bit() {
        let _ = FuncId::from_index((u32::MAX as usize) + 1);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    #[should_panic(expected = "exceeds maximum valid arena index")]
    fn dense_id_u32_from_index_rejects_above_u32_max_on_64bit() {
        let _ = u32::from_index((u32::MAX as usize) + 1);
    }

    #[test]
    fn worklist_ignores_u32_max_sentinel_without_growing_bitset() {
        let mut wl_u32: Worklist<u32> = Worklist::new();
        assert!(!wl_u32.push(u32::MAX));
        assert!(!wl_u32.contains(u32::MAX));
        assert!(wl_u32.is_empty());
        assert_eq!(wl_u32.len(), 0);
        assert_eq!(wl_u32.in_queue.words().len(), 0);
        assert_eq!(wl_u32.in_queue.len_bits(), 0);
        assert_eq!(wl_u32.pop(), None);

        assert_eq!(wl_u32.extend([u32::MAX, 5, u32::MAX, 0, 5]), 2);
        assert!(!wl_u32.contains(u32::MAX));
        assert!(wl_u32.contains(5));
        assert!(wl_u32.contains(0));
        assert_eq!(wl_u32.len(), 2);
        assert_eq!(wl_u32.in_queue.words().len(), 1);
        assert_eq!(wl_u32.pop(), Some(5));
        assert_eq!(wl_u32.pop(), Some(0));
        assert_eq!(wl_u32.pop(), None);
        wl_u32.clear();
        assert!(wl_u32.is_empty());

        let invalid_func = FuncId::new(u32::MAX);
        let f0 = FuncId::new(0);
        let f64 = FuncId::new(64);
        let mut wl_func: Worklist<FuncId> = Worklist::new();
        assert!(!wl_func.push(invalid_func));
        assert!(!wl_func.contains(invalid_func));
        assert!(wl_func.is_empty());
        assert_eq!(wl_func.len(), 0);
        assert_eq!(wl_func.in_queue.words().len(), 0);

        assert!(wl_func.push(f64));
        assert!(!wl_func.push(invalid_func));
        assert!(wl_func.push(f0));
        assert!(!wl_func.contains(invalid_func));
        assert!(wl_func.contains(f64));
        assert!(wl_func.contains(f0));
        assert_eq!(wl_func.len(), 2);
        assert_eq!(wl_func.in_queue.words().len(), 2);
        assert_eq!(wl_func.pop(), Some(f64));
        wl_func.clear();
        assert!(wl_func.is_empty());
        assert!(!wl_func.contains(f0));
        assert!(wl_func.push(f0));
        assert_eq!(wl_func.pop(), Some(f0));
    }

    #[test]
    fn worklist_fifo_dedup_requeue_extend_and_clear() {
        let mut wl: Worklist<ValueId> = Worklist::with_domain(128);
        assert!(wl.is_empty());
        assert_eq!(wl.len(), 0);
        assert_eq!(wl.pop(), None);

        let v3 = ValueId::new(3);
        let v1 = ValueId::new(1);
        let v70 = ValueId::new(70);
        let v200 = ValueId::new(200); // auto-grows past initial domain 128

        assert!(wl.push(v3));
        assert!(!wl.push(v3));
        assert!(wl.contains(v3));
        assert!(!wl.contains(v1));
        assert_eq!(wl.len(), 1);

        let added = wl.extend([v1, v3, v70, v1, v200]);
        assert_eq!(added, 3);
        assert_eq!(wl.len(), 4);
        assert!(wl.contains(v200));

        // FIFO pop order + re-enqueue after pop.
        assert_eq!(wl.pop(), Some(v3));
        assert!(!wl.contains(v3));
        assert_eq!(wl.len(), 3);
        assert!(wl.push(v3));
        assert_eq!(wl.len(), 4);

        let drained = [wl.pop(), wl.pop(), wl.pop(), wl.pop(), wl.pop()];
        assert_eq!(drained, [Some(v1), Some(v70), Some(v200), Some(v3), None]);
        assert!(wl.is_empty());

        // Sparse clear path (`queue.len() < in_queue.words().len()`).
        assert!(wl.push(v70));
        wl.clear();
        assert!(wl.is_empty());
        assert!(!wl.contains(v70));
        assert!(wl.push(v70));
        assert_eq!(wl.pop(), Some(v70));

        // Dense clear path (`queue.len() >= in_queue.words().len()`).
        let mut small_wl: Worklist<u32> = Worklist::default();
        assert_eq!(small_wl.extend([10u32, 20, 30]), 3);
        small_wl.clear();
        assert!(small_wl.is_empty());
        assert!(!small_wl.contains(10));
        assert!(!small_wl.contains(20));
        assert!(small_wl.push(20));
        assert_eq!(small_wl.pop(), Some(20));
    }
}
