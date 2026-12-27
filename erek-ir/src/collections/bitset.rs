//! Dense growable `[u64]` bitset with deterministic ascending bit iteration (`N20`).

/// Dense `[u64]`-backed bitset supporting both fixed-width allocation and
/// automatic growth on [`Self::set`] / [`Self::union_with`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct BitSet {
    num_bits: usize,
    words: Vec<u64>,
}

impl BitSet {
    /// Allocate a zeroed bitset pre-sized for `num_bits` bit positions.
    #[must_use]
    pub fn new(num_bits: usize) -> Self {
        Self {
            num_bits,
            words: vec![0u64; words_for_bits(num_bits)],
        }
    }

    /// Logical bit capacity currently tracked by this bitset.
    ///
    /// Saturates at `usize::MAX` if bit index `usize::MAX` is explicitly set.
    #[must_use]
    #[inline]
    pub const fn len_bits(&self) -> usize {
        self.num_bits
    }

    /// Resize the logical bit capacity to `new_num_bits`, zero-filling newly
    /// grown words or masking out bits `>= new_num_bits` when shrinking.
    pub fn resize(&mut self, new_num_bits: usize) {
        let new_words = words_for_bits(new_num_bits);
        self.words.resize(new_words, 0);
        let rem = new_num_bits & 63;
        if rem != 0
            && let Some(last) = self.words.last_mut()
        {
            *last &= (1u64 << rem) - 1;
        }
        self.num_bits = new_num_bits;
    }

    /// Ensure `self.words` and `self.num_bits` cover bit position `bit`,
    /// returning its `64`-bit word index (`bit >> 6`).
    #[inline]
    fn ensure_bit_capacity(&mut self, bit: usize) -> usize {
        let plan = plan_bit_capacity(bit);
        if plan.req_words > self.words.len() {
            self.words.resize(plan.req_words, 0);
        }
        if plan.next_bits > self.num_bits {
            self.num_bits = plan.next_bits;
        }
        plan.word_idx
    }

    /// Set bit `idx` to `1` (growing the bitset automatically if `idx >= self.len_bits()`),
    /// returning `true` iff the bit transitioned from `0` to `1`.
    #[inline]
    pub fn set(&mut self, idx: usize) -> bool {
        let wi = self.ensure_bit_capacity(idx);
        let mask = 1u64 << (idx & 63);
        let prev = self.words[wi];
        self.words[wi] = prev | mask;
        (prev & mask) == 0
    }

    /// Clear bit `idx` to `0`, returning `true` iff the bit was previously `1`.
    /// Out-of-range indices safely return `false` without panicking or growing.
    #[inline]
    pub fn clear(&mut self, idx: usize) -> bool {
        if self.num_bits < usize::MAX && idx >= self.num_bits {
            return false;
        }
        let Some(slot) = self.words.get_mut(idx >> 6) else {
            return false;
        };
        let mask = 1u64 << (idx & 63);
        let was_set = (*slot & mask) != 0;
        *slot &= !mask;
        was_set
    }

    /// Return `true` if bit `idx` is within bounds and set to `1`.
    #[must_use]
    #[inline]
    pub fn contains(&self, idx: usize) -> bool {
        if self.num_bits < usize::MAX && idx >= self.num_bits {
            return false;
        }
        self.words
            .get(idx >> 6)
            .is_some_and(|&w| (w & (1u64 << (idx & 63))) != 0)
    }

    /// Zero all bits while retaining the current `len_bits()` and word buffer capacity.
    #[inline]
    pub fn clear_all(&mut self) {
        self.words.fill(0);
    }

    /// Return `true` iff every bit in the set is `0`.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    /// Count the total number of `1` bits in the set.
    #[must_use]
    #[inline]
    pub fn count_ones(&self) -> usize {
        self.words
            .iter()
            .fold(0usize, |acc, w| acc.saturating_add(w.count_ones() as usize))
    }

    /// In-place bitwise OR (`self |= other`), growing `self` if `other` is wider
    /// and returning `true` iff at least one bit in `self` changed from `0` to `1`.
    pub fn union_with(&mut self, other: &Self) -> bool {
        if other.num_bits > self.num_bits {
            self.num_bits = other.num_bits;
        }
        if other.words.len() > self.words.len() {
            self.words.resize(other.words.len(), 0);
        }
        let mut changed = false;
        for (dst, &src) in self.words.iter_mut().zip(other.words.iter()) {
            let next = *dst | src;
            if next != *dst {
                *dst = next;
                changed = true;
            }
        }
        changed
    }

    /// In-place bitwise AND (`self &= other`), clearing any trailing words beyond
    /// `other` and returning `true` iff at least one bit changed from `1` to `0`.
    pub fn intersect_with(&mut self, other: &Self) -> bool {
        let mut changed = false;
        let common = self.words.len().min(other.words.len());
        for (dst, &src) in self.words[..common].iter_mut().zip(&other.words[..common]) {
            let next = *dst & src;
            if next != *dst {
                *dst = next;
                changed = true;
            }
        }
        for dst in &mut self.words[common..] {
            if *dst != 0 {
                *dst = 0;
                changed = true;
            }
        }
        changed
    }

    /// In-place set difference (`self &= !other`), returning `true` iff at least
    /// one bit changed from `1` to `0`.
    pub fn difference_with(&mut self, other: &Self) -> bool {
        let mut changed = false;
        let common = self.words.len().min(other.words.len());
        for (dst, &src) in self.words[..common].iter_mut().zip(&other.words[..common]) {
            let next = *dst & !src;
            if next != *dst {
                *dst = next;
                changed = true;
            }
        }
        changed
    }

    /// Borrow the underlying 64-bit words slice.
    #[must_use]
    #[inline]
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// Mutably borrow the underlying 64-bit words slice.
    #[must_use]
    #[inline]
    pub fn words_mut(&mut self) -> &mut [u64] {
        &mut self.words
    }

    /// Iterate all set bit indices in strictly ascending order (`N20`).
    #[must_use]
    #[inline]
    pub fn iter_ones(&self) -> BitSetOnesIter<'_> {
        BitSetOnesIter {
            words: self.words.iter(),
            num_bits: self.num_bits,
            next_word_idx: 0,
            cur_base: 0,
            cur_mask: 0,
        }
    }
}

/// Number of `64`-bit words required to store `num_bits` bit positions (`0..num_bits`).
///
/// Uses shift-and-mask arithmetic so `num_bits == usize::MAX` never overflows
/// `usize` on 32-bit (`0xffff_ffff -> 0x0400_0000` words) or 64-bit targets.
#[inline(always)]
const fn words_for_bits(num_bits: usize) -> usize {
    (num_bits >> 6) + if (num_bits & 63) != 0 { 1 } else { 0 }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BitCapacityPlan {
    word_idx: usize,
    req_words: usize,
    next_bits: usize,
}

/// Compute checked word sizing and saturating logical bit bound for addressing
/// bit index `bit` without `bit + 1` wrap-around when `bit == usize::MAX`.
#[inline(always)]
fn plan_bit_capacity(bit: usize) -> BitCapacityPlan {
    let word_idx = bit >> 6;
    let req_words = word_idx.checked_add(1).expect("BitSet bit index overflow");
    let next_bits = bit.saturating_add(1);
    BitCapacityPlan {
        word_idx,
        req_words,
        next_bits,
    }
}

/// Ascending iterator over `1`-bit positions in a [`BitSet`].
#[derive(Clone, Debug)]
pub struct BitSetOnesIter<'a> {
    words: core::slice::Iter<'a, u64>,
    num_bits: usize,
    next_word_idx: usize,
    cur_base: usize,
    cur_mask: u64,
}

impl Iterator for BitSetOnesIter<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        while self.cur_mask == 0 {
            let &w = self.words.next()?;
            let wi = self.next_word_idx;
            self.next_word_idx = wi + 1;
            if w != 0 {
                self.cur_base = wi << 6;
                self.cur_mask = w;
            }
        }
        let tz = self.cur_mask.trailing_zeros() as usize;
        self.cur_mask &= self.cur_mask - 1;
        let bit = self.cur_base | tz;
        if self.num_bits < usize::MAX && bit >= self.num_bits {
            self.cur_mask = 0;
            return None;
        }
        Some(bit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitset_set_clear_algebra_and_iter_ones() {
        let mut a = BitSet::new(130);
        assert_eq!(a.len_bits(), 130);
        assert!(a.is_empty());
        assert_eq!(a.count_ones(), 0);

        assert!(a.set(0));
        assert!(!a.set(0));
        assert!(a.set(63));
        assert!(a.set(64));
        assert!(a.set(129));
        // Auto-grow past initial 130 bits:
        assert!(a.set(200));
        assert_eq!(a.len_bits(), 201);
        assert_eq!(a.count_ones(), 5);
        assert!(a.contains(200));
        assert!(!a.contains(201));
        assert!(!a.clear(999));

        let ones: Vec<usize> = a.iter_ones().collect();
        assert_eq!(ones, vec![0, 63, 64, 129, 200]);

        let mut b = BitSet::new(65);
        b.set(63);
        b.set(64);
        b.set(10);

        let mut u = b.clone();
        assert!(u.union_with(&a));
        assert!(!u.union_with(&a));
        assert_eq!(
            u.iter_ones().collect::<Vec<_>>(),
            vec![0, 10, 63, 64, 129, 200]
        );

        let mut inter = a.clone();
        assert!(inter.intersect_with(&b));
        assert!(!inter.intersect_with(&b));
        assert_eq!(inter.iter_ones().collect::<Vec<_>>(), vec![63, 64]);

        let mut diff = a.clone();
        assert!(diff.difference_with(&b));
        assert!(!diff.difference_with(&b));
        assert_eq!(diff.iter_ones().collect::<Vec<_>>(), vec![0, 129, 200]);

        diff.resize(129);
        assert_eq!(diff.iter_ones().collect::<Vec<_>>(), vec![0]);

        diff.clear_all();
        assert!(diff.is_empty());
        assert_eq!(diff.count_ones(), 0);
    }

    #[test]
    fn bitset_word_boundaries_and_high_index_capacity_arithmetic() {
        // Multi-word boundaries (`63`, `64`, `65`, `127`, `128`, `129`) and high bit indices.
        assert_eq!(BitSet::new(0).words().len(), 0);
        assert_eq!(BitSet::new(1).words().len(), 1);
        assert_eq!(BitSet::new(63).words().len(), 1);
        assert_eq!(BitSet::new(64).words().len(), 1);
        assert_eq!(BitSet::new(65).words().len(), 2);
        assert_eq!(BitSet::new(128).words().len(), 2);
        assert_eq!(BitSet::new(129).words().len(), 3);

        let mut bs = BitSet::new(0);
        for &bit in &[
            63usize, 64, 65, 127, 128, 129, 4095, 4096, 4097, 65_535, 65_536,
        ] {
            assert!(!bs.contains(bit));
            assert!(bs.set(bit));
            assert!(!bs.set(bit));
            assert!(bs.contains(bit));
            assert_eq!(bs.len_bits(), bit + 1);
            assert_eq!(bs.words().len(), (bit >> 6) + 1);
        }
        assert_eq!(
            bs.iter_ones().collect::<Vec<_>>(),
            vec![63, 64, 65, 127, 128, 129, 4095, 4096, 4097, 65_535, 65_536]
        );

        // Shrink across `65 -> 64 -> 63` word boundaries, checking trailing-bit masking.
        bs.resize(65);
        assert_eq!(bs.words().len(), 2);
        assert_eq!(bs.iter_ones().collect::<Vec<_>>(), vec![63, 64]);

        bs.resize(64);
        assert_eq!(bs.words().len(), 1);
        assert!(!bs.contains(64));
        assert_eq!(bs.iter_ones().collect::<Vec<_>>(), vec![63]);

        bs.resize(63);
        assert_eq!(bs.words().len(), 1);
        assert!(!bs.contains(63));
        assert!(bs.is_empty());

        // Boundary arithmetic at `u32::MAX as usize` and `usize::MAX` (32-bit `i686` parity):
        // `(usize::MAX >> 6) + 1` must never overflow and `next_bits` must never wrap to `0`.
        assert_eq!(
            plan_bit_capacity(63),
            BitCapacityPlan {
                word_idx: 0,
                req_words: 1,
                next_bits: 64,
            }
        );
        assert_eq!(
            plan_bit_capacity(64),
            BitCapacityPlan {
                word_idx: 1,
                req_words: 2,
                next_bits: 65,
            }
        );
        assert_eq!(
            plan_bit_capacity(65),
            BitCapacityPlan {
                word_idx: 1,
                req_words: 2,
                next_bits: 66,
            }
        );

        let u32_max_idx = u32::MAX as usize;
        let u32_plan = plan_bit_capacity(u32_max_idx);
        assert_eq!(u32_plan.word_idx, 0x03ff_ffff);
        assert_eq!(u32_plan.req_words, 0x0400_0000);
        assert_eq!(u32_plan.next_bits, u32_max_idx.saturating_add(1));
        assert!(u32_plan.next_bits >= u32_max_idx);
        assert_eq!(words_for_bits(u32_max_idx), 0x0400_0000);

        let usize_max_plan = plan_bit_capacity(usize::MAX);
        assert_eq!(usize_max_plan.word_idx, usize::MAX >> 6);
        assert_eq!(usize_max_plan.req_words, (usize::MAX >> 6) + 1);
        assert_eq!(usize_max_plan.next_bits, usize::MAX);
        assert_ne!(usize_max_plan.next_bits, 0);
        assert_eq!(words_for_bits(usize::MAX), (usize::MAX >> 6) + 1);
    }
}
