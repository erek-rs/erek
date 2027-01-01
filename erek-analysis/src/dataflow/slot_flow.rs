//! Two-axis [`May`] reachability domain and deterministic sparse cross-slot
//! carrier solver ([`SlotFlowBuilder`], [`SlotFlow`]).
//!
//! [`May<I, S>`] separates finite tracked candidate sets ([`Candidates<I>`])
//! from closed-world completeness ([`Coverage<S>`]):
//! - [`May::exact`] succeeds strictly when `known == Candidates::Singleton(x)`
//!   **and** `coverage == Coverage::Closed`.
//! - Widening coverage to `Coverage::Open(reason)` (for example under
//!   [`OpenFlags::ESCAPED`], [`OpenFlags::EXTERNAL`], or [`OpenFlags::NULLISH`])
//!   clears [`May::exact`] while **preserving** already-known non-escaped
//!   candidates in `known`.
//! - Once `coverage` carries an overflow reason ([`OpenReason::is_overflow`],
//!   e.g. [`OpenFlags::OVERFLOW`]), `known` freezes so per-node lattice height
//!   stays strictly bounded by `cap + 1 + |flags|`.
//!
//! [`SlotFlowBuilder`] wires SSA values, lexical environment frames, unmapped
//! record lexical fallbacks, ESM module slots, and global bindings into a dense
//! `u32`-indexed graph (`0` `HashMap` iteration; `N20` registration order) and
//! solves to fixed point in `O(|active_nodes| + |active_edges|)` time.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet, VecDeque};
use std::marker::PhantomData;
use std::ops::{
    BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not, Sub, SubAssign,
};

use erek_ir::collections::{BitSet, DenseId, DetHashSet, Worklist};
use erek_ir::query::{CarrierPolicy, ValueRoots};
use erek_ir::{ClassId, EnvBase, Inst, InstId, LexEnvKind, Module, Op, PhiInput, Sym, ValueId};

use crate::dataflow::lex_env::StaticLexEnvIndex;
use crate::module_link::{ModuleLinkTable, ModuleSlotRef};

/// Tracked finite candidate set inside a [`May`] fact.
///
/// # Invariant
///
/// [`Candidates::Finite`] is always sorted in ascending `I: Ord` order,
/// deduplicated, and carries `vec.len() >= 2`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Candidates<I> {
    /// Zero known candidates.
    Empty,
    /// Exactly one known candidate stored inline without heap allocation.
    Singleton(I),
    /// Two or more sorted, deduplicated candidates.
    Finite(Vec<I>),
}

impl<I> Default for Candidates<I> {
    #[inline]
    fn default() -> Self {
        Self::Empty
    }
}

impl<I> Candidates<I> {
    /// Whether zero candidates are recorded.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    /// Number of recorded candidates.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Singleton(_) => 1,
            Self::Finite(vec) => vec.len(),
        }
    }

    /// Borrow all recorded candidates as a sorted slice.
    #[must_use]
    #[inline]
    pub fn as_slice(&self) -> &[I] {
        match self {
            Self::Empty => &[],
            Self::Singleton(item) => std::slice::from_ref(item),
            Self::Finite(vec) => vec.as_slice(),
        }
    }

    /// Return `Some(&item)` iff `self` is [`Self::Singleton`].
    #[must_use]
    #[inline]
    pub const fn singleton(&self) -> Option<&I> {
        match self {
            Self::Singleton(item) => Some(item),
            Self::Empty | Self::Finite(_) => None,
        }
    }

    /// Membership query using binary search over [`Self::Finite`].
    #[must_use]
    #[inline]
    pub fn contains(&self, item: &I) -> bool
    where
        I: Ord,
    {
        match self {
            Self::Empty => false,
            Self::Singleton(only) => only == item,
            Self::Finite(vec) => vec.binary_search(item).is_ok(),
        }
    }

    /// Borrowed slice iterator over recorded candidates in ascending order.
    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, I> {
        self.as_slice().iter()
    }
}

impl<'a, I> IntoIterator for &'a Candidates<I> {
    type Item = &'a I;
    type IntoIter = std::slice::Iter<'a, I>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Completeness axis of a [`May`] fact (`Closed` vs. `Open(reason)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coverage<S = OpenFlags> {
    /// Every runtime value reaching this slot is accounted for in [`May::known`].
    Closed,
    /// Additional untracked, nullish, external, or overflowed values may reach this slot.
    Open(S),
}

impl<S> Default for Coverage<S> {
    #[inline]
    fn default() -> Self {
        Self::Closed
    }
}

impl<S> Coverage<S> {
    /// Whether `self` is [`Self::Closed`].
    #[must_use]
    #[inline]
    pub const fn is_closed(&self) -> bool {
        matches!(self, Self::Closed)
    }

    /// Whether `self` is [`Self::Open`].
    #[must_use]
    #[inline]
    pub const fn is_open(&self) -> bool {
        matches!(self, Self::Open(_))
    }

    /// Borrow the open-world reason when `self` is [`Self::Open`].
    #[must_use]
    #[inline]
    pub const fn reason(&self) -> Option<&S> {
        match self {
            Self::Closed => None,
            Self::Open(reason) => Some(reason),
        }
    }
}

/// Bitmask describing why a [`May`] reachability fact became [`Coverage::Open`].
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct OpenFlags(u8);

impl OpenFlags {
    /// Candidate count exceeded the configured finite `cap` (freezes `known`).
    pub const OVERFLOW: Self = Self(1 << 0);
    /// Untracked non-nullish value or unstored/open slot reached this carrier.
    pub const ESCAPED: Self = Self(1 << 1);
    /// Nullish (`undefined` / `null` / TDZ `hole`) or ungrounded cycle reached this carrier.
    pub const NULLISH: Self = Self(1 << 2);
    /// Unresolved external module import reached this carrier.
    pub const EXTERNAL: Self = Self(1 << 3);

    const ALL_BITS: u8 = Self::OVERFLOW.0 | Self::ESCAPED.0 | Self::NULLISH.0 | Self::EXTERNAL.0;

    /// Empty flag set (`0`).
    #[must_use]
    #[inline]
    pub const fn empty() -> Self {
        Self(0)
    }

    /// All defined [`OpenFlags`] bits.
    #[must_use]
    #[inline]
    pub const fn all() -> Self {
        Self(Self::ALL_BITS)
    }

    /// Underlying raw `u8` bitmask.
    #[must_use]
    #[inline]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Construct from raw bits if no unknown bits are set.
    #[must_use]
    #[inline]
    pub const fn from_bits(bits: u8) -> Option<Self> {
        if (bits & !Self::ALL_BITS) == 0 {
            Some(Self(bits))
        } else {
            None
        }
    }

    /// Construct from raw bits, truncating any unknown bits.
    #[must_use]
    #[inline]
    pub const fn from_bits_truncate(bits: u8) -> Self {
        Self(bits & Self::ALL_BITS)
    }

    /// Whether no flags are set.
    #[must_use]
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Whether all defined flags are set.
    #[must_use]
    #[inline]
    pub const fn is_all(self) -> bool {
        self.0 == Self::ALL_BITS
    }

    /// Whether `self` shares at least one set bit with `other`.
    #[must_use]
    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Whether all bits of `other` are set in `self`.
    #[must_use]
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Bitwise union (`self | other`).
    #[must_use]
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Bitwise intersection (`self & other`).
    #[must_use]
    #[inline]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Bitwise difference (`self & !other`).
    #[must_use]
    #[inline]
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Bitwise complement within [`Self::all`].
    #[must_use]
    #[inline]
    pub const fn complement(self) -> Self {
        Self(!self.0 & Self::ALL_BITS)
    }

    /// Set all bits from `other` in `self`.
    #[inline]
    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    /// Clear all bits from `other` in `self`.
    #[inline]
    pub fn remove(&mut self, other: Self) {
        self.0 &= !other.0;
    }
}

impl BitOr for OpenFlags {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl BitOrAssign for OpenFlags {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.insert(rhs);
    }
}

impl BitAnd for OpenFlags {
    type Output = Self;

    #[inline]
    fn bitand(self, rhs: Self) -> Self::Output {
        self.intersection(rhs)
    }
}

impl BitAndAssign for OpenFlags {
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

impl BitXor for OpenFlags {
    type Output = Self;

    #[inline]
    fn bitxor(self, rhs: Self) -> Self::Output {
        Self(self.0 ^ rhs.0)
    }
}

impl BitXorAssign for OpenFlags {
    #[inline]
    fn bitxor_assign(&mut self, rhs: Self) {
        self.0 ^= rhs.0;
    }
}

impl Sub for OpenFlags {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        self.difference(rhs)
    }
}

impl SubAssign for OpenFlags {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.remove(rhs);
    }
}

impl Not for OpenFlags {
    type Output = Self;

    #[inline]
    fn not(self) -> Self::Output {
        self.complement()
    }
}

/// Semilattice join contract for the open-world reason `S` in [`Coverage<S>`].
pub trait OpenReason: Clone + Eq {
    /// Monotone least upper bound of two open reasons.
    #[must_use]
    fn join(&self, other: &Self) -> Self;

    /// Whether `self` indicates candidate-set saturation (`known` is frozen).
    #[must_use]
    fn is_overflow(&self) -> bool {
        false
    }
}

impl OpenReason for OpenFlags {
    #[inline]
    fn join(&self, other: &Self) -> Self {
        self.union(*other)
    }

    #[inline]
    fn is_overflow(&self) -> bool {
        self.contains(Self::OVERFLOW)
    }
}

impl OpenReason for () {
    #[inline]
    fn join(&self, _other: &Self) -> Self {}
}

/// Two-axis reachability fact separating finite `known` [`Candidates`] from
/// closed-world [`Coverage`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct May<I, S = OpenFlags> {
    /// Tracked finite candidates (preserved under non-overflow `Open` widenings
    /// and frozen once `coverage` carries an overflow reason).
    pub known: Candidates<I>,
    /// Whether `known` exhausts all reaching values (`Closed`) or is open (`Open(S)`).
    pub coverage: Coverage<S>,
}

impl<I, S> Default for May<I, S> {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl<I, S> May<I, S> {
    /// Bottom element (`known: Empty`, `coverage: Closed`).
    #[must_use]
    #[inline]
    pub const fn empty() -> Self {
        Self {
            known: Candidates::Empty,
            coverage: Coverage::Closed,
        }
    }

    /// Closed singleton (`known: Singleton(item)`, `coverage: Closed`).
    #[must_use]
    #[inline]
    pub const fn singleton(item: I) -> Self {
        Self {
            known: Candidates::Singleton(item),
            coverage: Coverage::Closed,
        }
    }

    /// Open fact with zero known candidates (`known: Empty`, `coverage: Open(reason)`).
    #[must_use]
    #[inline]
    pub const fn open(reason: S) -> Self {
        Self {
            known: Candidates::Empty,
            coverage: Coverage::Open(reason),
        }
    }

    /// Construct a [`May`] fact from `items`, capping `known` at `cap` and
    /// widening `coverage` with `overflow_reason` if more than `cap` distinct
    /// items are encountered.
    #[must_use]
    pub fn from_items_capped(
        items: impl IntoIterator<Item = I>,
        cap: usize,
        overflow_reason: S,
    ) -> Self
    where
        I: Clone + Ord,
        S: OpenReason,
    {
        let mut out = Self::empty();
        for item in items {
            let _ = out.insert_capped(item, cap, overflow_reason.clone());
        }
        out
    }

    /// Whether `self` is the lattice bottom (`known.is_empty() && coverage.is_closed()`).
    #[must_use]
    #[inline]
    pub const fn is_bottom(&self) -> bool {
        self.known.is_empty() && self.coverage.is_closed()
    }

    /// Whether `self.coverage` is [`Coverage::Closed`].
    #[must_use]
    #[inline]
    pub const fn is_closed(&self) -> bool {
        self.coverage.is_closed()
    }

    /// Whether `self.coverage` is [`Coverage::Open`].
    #[must_use]
    #[inline]
    pub const fn is_open(&self) -> bool {
        self.coverage.is_open()
    }

    /// Borrow the open-world reason when `self.coverage` is [`Coverage::Open`].
    #[must_use]
    #[inline]
    pub const fn open_reason(&self) -> Option<&S> {
        self.coverage.reason()
    }

    /// Return `Some(&item)` strictly when `known == Candidates::Singleton(item)`
    /// **and** `coverage == Coverage::Closed`.
    #[must_use]
    #[inline]
    pub const fn exact(&self) -> Option<&I> {
        match (&self.known, &self.coverage) {
            (Candidates::Singleton(item), Coverage::Closed) => Some(item),
            _ => None,
        }
    }

    /// Return `Some(item)` strictly when `known == Candidates::Singleton(item)`
    /// **and** `coverage == Coverage::Closed`.
    #[must_use]
    #[inline]
    pub const fn exact_copied(&self) -> Option<I>
    where
        I: Copy,
    {
        match (&self.known, &self.coverage) {
            (Candidates::Singleton(item), Coverage::Closed) => Some(*item),
            _ => None,
        }
    }

    /// Widen `self.coverage` with `reason` without clearing `self.known`,
    /// returning `true` iff `self.coverage` changed.
    pub fn widen_open(&mut self, reason: S) -> bool
    where
        S: OpenReason,
    {
        match &mut self.coverage {
            Coverage::Closed => {
                self.coverage = Coverage::Open(reason);
                true
            }
            Coverage::Open(cur) => {
                let merged = cur.join(&reason);
                if merged != *cur {
                    *cur = merged;
                    true
                } else {
                    false
                }
            }
        }
    }

    #[inline]
    fn is_frozen_overflow(&self) -> bool
    where
        S: OpenReason,
    {
        self.coverage.reason().is_some_and(S::is_overflow)
    }

    /// Insert `item` into `self.known` up to `cap`, widening `self.coverage`
    /// with `overflow_reason` and freezing `self.known` once `cap` is exceeded
    /// or `self.coverage` already carries an overflow reason.
    pub fn insert_capped(&mut self, item: I, cap: usize, overflow_reason: S) -> bool
    where
        I: Clone + Ord,
        S: OpenReason,
    {
        if self.is_frozen_overflow() {
            return false;
        }
        if cap == 0 {
            return self.widen_open(overflow_reason);
        }
        match &mut self.known {
            Candidates::Empty => {
                self.known = Candidates::Singleton(item);
                true
            }
            Candidates::Singleton(existing) => match item.cmp(existing) {
                Ordering::Equal => false,
                Ordering::Less => {
                    if cap < 2 {
                        self.widen_open(overflow_reason)
                    } else {
                        let prev = existing.clone();
                        self.known = Candidates::Finite(vec![item, prev]);
                        true
                    }
                }
                Ordering::Greater => {
                    if cap < 2 {
                        self.widen_open(overflow_reason)
                    } else {
                        let prev = existing.clone();
                        self.known = Candidates::Finite(vec![prev, item]);
                        true
                    }
                }
            },
            Candidates::Finite(vec) => match vec.binary_search(&item) {
                Ok(_) => false,
                Err(pos) => {
                    if vec.len() >= cap {
                        self.widen_open(overflow_reason)
                    } else {
                        vec.insert(pos, item);
                        true
                    }
                }
            },
        }
    }

    /// Monotonically join `other` into `self` with candidate cap `cap` and
    /// `overflow_reason`, freezing `self.known` once overflow is active so
    /// per-node lattice height is strictly bounded.
    pub fn join_capped(&mut self, other: &Self, cap: usize, overflow_reason: S) -> bool
    where
        I: Clone + Ord,
        S: OpenReason,
    {
        let mut changed = false;
        if !self.is_frozen_overflow() {
            for item in other.known.as_slice() {
                changed |= self.insert_capped(item.clone(), cap, overflow_reason.clone());
                if self.is_frozen_overflow() {
                    break;
                }
            }
        }
        if let Coverage::Open(other_reason) = &other.coverage {
            changed |= self.widen_open(other_reason.clone());
        }
        changed
    }
}

impl<I> May<I, OpenFlags> {
    /// Whether `self.coverage` is [`Coverage::Open`] containing all bits of `flag`.
    #[must_use]
    #[inline]
    pub const fn has_flag(&self, flag: OpenFlags) -> bool {
        match self.coverage {
            Coverage::Closed => false,
            Coverage::Open(cur) => cur.contains(flag),
        }
    }

    /// Whether [`OpenFlags::OVERFLOW`] is set on `self.coverage`.
    #[must_use]
    #[inline]
    pub const fn has_overflow(&self) -> bool {
        self.has_flag(OpenFlags::OVERFLOW)
    }

    /// Whether [`OpenFlags::ESCAPED`] is set on `self.coverage`.
    #[must_use]
    #[inline]
    pub const fn has_escaped(&self) -> bool {
        self.has_flag(OpenFlags::ESCAPED)
    }

    /// Whether [`OpenFlags::NULLISH`] is set on `self.coverage`.
    #[must_use]
    #[inline]
    pub const fn has_nullish(&self) -> bool {
        self.has_flag(OpenFlags::NULLISH)
    }

    /// Whether [`OpenFlags::EXTERNAL`] is set on `self.coverage`.
    #[must_use]
    #[inline]
    pub const fn has_external(&self) -> bool {
        self.has_flag(OpenFlags::EXTERNAL)
    }

    /// Whether at least one tracked candidate (or candidate overflow) reached `self`.
    #[must_use]
    #[inline]
    pub const fn has_any_candidate(&self) -> bool {
        !self.known.is_empty() || self.has_overflow()
    }
}

/// Abstract storage location in a [`SlotFlow`] carrier graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SlotKey {
    /// SSA value [`ValueId`].
    Value(ValueId),
    /// Concrete lexical environment frame `(env_id, slot)`.
    Env {
        /// Static or PTA environment identifier.
        env_id: u32,
        /// Zero-based variable slot index.
        slot: u16,
    },
    /// Record-scoped lexical fallback `(class_id, kind, slot)` used by unmapped `GetLexVar`s.
    Record {
        /// Enclosing record [`ClassId`].
        class_id: ClassId,
        /// Lexical environment flavor.
        kind: LexEnvKind,
        /// Zero-based variable slot index.
        slot: u16,
    },
    /// Record-scoped unmapped `PutLexVar` channel `(class_id, kind, slot)` flowing into mapped `GetLexVar`s.
    UnmappedRecordPut {
        /// Enclosing record [`ClassId`].
        class_id: ClassId,
        /// Lexical environment flavor.
        kind: LexEnvKind,
        /// Zero-based variable slot index.
        slot: u16,
    },
    /// ESM module variable slot [`ModuleSlotRef`].
    Module(ModuleSlotRef),
    /// Global variable binding [`Sym`].
    Global(Sym),
    /// Client-defined auxiliary slot identifier.
    Custom(u32),
}

/// Abstract domain driving [`SlotFlowBuilder::solve`].
pub trait SlotDomain {
    /// Per-slot abstract fact (`Self::Fact::default()` is the lattice bottom).
    type Fact: Clone + Default + PartialEq;

    /// Whether `fact` is the lattice bottom (`⊥`).
    fn is_bottom(&self, fact: &Self::Fact) -> bool;

    /// Monotonically join `src` into `dst`, returning `true` iff `dst` changed.
    fn join_from(&self, dst: &mut Self::Fact, src: &Self::Fact) -> bool;

    /// Open-world fact joined when an untracked non-nullish SSA value, dynamic
    /// SSA lexical frame, or unwritten/dynamic global binding flows into a slot.
    fn open_untracked(&self) -> Self::Fact {
        Self::Fact::default()
    }

    /// Open-world fact joined when an internal lexical, record, or module load
    /// reads a slot with missing or open stores.
    fn open_unstored(&self) -> Self::Fact {
        self.open_untracked()
    }

    /// Open-world fact joined when an external or unresolved ESM import reaches
    /// a `LoadModuleVar` or namespace export load.
    fn open_external(&self) -> Self::Fact {
        self.open_unstored()
    }

    /// Fact joined when a nullish constant (`undefined` / `null` / `hole` / `EtsNullValue`) flows into a slot.
    fn open_nullish(&self) -> Self::Fact {
        Self::Fact::default()
    }

    /// Fact joined in the post-pass onto derived cyclic carriers that remain at bottom (`⊥`) after fixed point.
    fn open_ungrounded(&self) -> Self::Fact {
        self.open_unstored()
    }

    /// Return `true` iff `fact` carries candidate items whose provenance must be
    /// recorded in `seed_history` for [`SlotFlow::collect_items_reaching_overflow`].
    #[inline]
    fn has_seed_candidates(&self, _fact: &Self::Fact) -> bool {
        false
    }
}

/// Configurable [`SlotDomain`] over [`May<I, OpenFlags>`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MayDomain<I> {
    cap: usize,
    untracked_flags: OpenFlags,
    unstored_flags: OpenFlags,
    external_flags: OpenFlags,
    nullish_flags: OpenFlags,
    ungrounded_flags: OpenFlags,
    _marker: PhantomData<fn() -> I>,
}

impl<I> MayDomain<I> {
    /// Closed-world carrier domain with candidate capacity `cap`:
    /// - `open_untracked` / `open_unstored`: `May::open(OpenFlags::ESCAPED)`
    /// - `open_external`: `May::open(OpenFlags::ESCAPED | OpenFlags::EXTERNAL)`
    /// - `open_nullish`: `May::empty()` (nullish branches do not poison grounded `Phi`s)
    /// - `open_ungrounded`: `May::open(OpenFlags::NULLISH)` (ungrounded dead cycles
    ///   have `exact() == None` without falsely asserting `has_escaped()`).
    #[must_use]
    #[inline]
    pub const fn closed_world(cap: usize) -> Self {
        Self {
            cap,
            untracked_flags: OpenFlags::ESCAPED,
            unstored_flags: OpenFlags::ESCAPED,
            external_flags: OpenFlags::ESCAPED.union(OpenFlags::EXTERNAL),
            nullish_flags: OpenFlags::empty(),
            ungrounded_flags: OpenFlags::NULLISH,
            _marker: PhantomData,
        }
    }

    /// Pure forward candidate-reachability domain with capacity `cap` (all
    /// `open_*` hooks return [`May::empty`]; only [`OpenFlags::OVERFLOW`] fires
    /// when `> cap` distinct candidates reach a slot).
    #[must_use]
    #[inline]
    pub const fn forward_only(cap: usize) -> Self {
        Self {
            cap,
            untracked_flags: OpenFlags::empty(),
            unstored_flags: OpenFlags::empty(),
            external_flags: OpenFlags::empty(),
            nullish_flags: OpenFlags::empty(),
            ungrounded_flags: OpenFlags::empty(),
            _marker: PhantomData,
        }
    }

    /// Return the configured finite candidate cap.
    #[must_use]
    #[inline]
    pub const fn cap(&self) -> usize {
        self.cap
    }

    /// Override the [`OpenFlags`] emitted by [`SlotDomain::open_nullish`].
    #[must_use]
    #[inline]
    pub const fn with_nullish_flags(mut self, flags: OpenFlags) -> Self {
        self.nullish_flags = flags;
        self
    }

    /// Override the [`OpenFlags`] emitted by [`SlotDomain::open_external`].
    #[must_use]
    #[inline]
    pub const fn with_external_flags(mut self, flags: OpenFlags) -> Self {
        self.external_flags = flags;
        self
    }

    /// Override the [`OpenFlags`] emitted by [`SlotDomain::open_unstored`].
    #[must_use]
    #[inline]
    pub const fn with_unstored_flags(mut self, flags: OpenFlags) -> Self {
        self.unstored_flags = flags;
        self
    }

    /// Override the [`OpenFlags`] emitted by [`SlotDomain::open_untracked`].
    #[must_use]
    #[inline]
    pub const fn with_untracked_flags(mut self, flags: OpenFlags) -> Self {
        self.untracked_flags = flags;
        self
    }

    /// Override the [`OpenFlags`] emitted by [`SlotDomain::open_ungrounded`].
    #[must_use]
    #[inline]
    pub const fn with_ungrounded_flags(mut self, flags: OpenFlags) -> Self {
        self.ungrounded_flags = flags;
        self
    }
}

#[inline]
fn flags_to_may<I>(flags: OpenFlags) -> May<I, OpenFlags> {
    if flags.is_empty() {
        May::empty()
    } else {
        May::open(flags)
    }
}

impl<I: Clone + Ord> SlotDomain for MayDomain<I> {
    type Fact = May<I, OpenFlags>;

    #[inline]
    fn is_bottom(&self, fact: &Self::Fact) -> bool {
        fact.is_bottom()
    }

    #[inline]
    fn join_from(&self, dst: &mut Self::Fact, src: &Self::Fact) -> bool {
        dst.join_capped(src, self.cap, OpenFlags::OVERFLOW)
    }

    #[inline]
    fn open_untracked(&self) -> Self::Fact {
        flags_to_may(self.untracked_flags)
    }

    #[inline]
    fn open_unstored(&self) -> Self::Fact {
        flags_to_may(self.unstored_flags)
    }

    #[inline]
    fn open_external(&self) -> Self::Fact {
        flags_to_may(self.external_flags)
    }

    #[inline]
    fn open_nullish(&self) -> Self::Fact {
        flags_to_may(self.nullish_flags)
    }

    #[inline]
    fn open_ungrounded(&self) -> Self::Fact {
        flags_to_may(self.ungrounded_flags)
    }

    #[inline]
    fn has_seed_candidates(&self, fact: &Self::Fact) -> bool {
        fact.has_any_candidate()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct EnvSlot {
    env_id: u32,
    slot: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct RecordSlot {
    class_id: ClassId,
    kind: LexEnvKind,
    slot: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct EdgeKey {
    src: u32,
    dst: u32,
}

#[derive(Clone, Debug)]
struct SeedEntry<L> {
    node: u32,
    fact: L,
}

#[derive(Clone, Copy, Debug)]
struct PendingValueFlow {
    src_val: ValueId,
    dst_node: u32,
}

#[derive(Clone, Copy, Debug)]
enum DeferredCheck {
    OpenUntracked { dst_node: u32 },
    OpenUnstored { dst_node: u32 },
    OpenExternal { dst_node: u32 },
    RequireRecordStored { slot: RecordSlot, dst_node: u32 },
    RequireEnvStored { slot: EnvSlot, dst_node: u32 },
    RequireModuleStored { slot: ModuleSlotRef, dst_node: u32 },
    RequireGlobalStored { name: Sym, dst_node: u32 },
}

/// Sparse cross-slot carrier graph builder (`N20` deterministic node registration).
#[derive(Clone, Debug)]
pub struct SlotFlowBuilder<L> {
    nodes: Vec<SlotKey>,
    node_lookup: HashMap<SlotKey, u32>,
    adj: Vec<Vec<u32>>,
    edge_seen: HashSet<EdgeKey>,
    seeds: Vec<SeedEntry<L>>,
    base_values: DetHashSet<ValueId>,
    poisoned_values: DetHashSet<ValueId>,
    tracked_values: DetHashSet<ValueId>,
    derived_nodes: BitSet,
    pending_value_flows: Vec<PendingValueFlow>,
    deferred_checks: Vec<DeferredCheck>,
    env_stored: HashSet<EnvSlot>,
    record_stored: HashSet<RecordSlot>,
    unmapped_record_puts: Vec<RecordSlot>,
    unmapped_record_puts_seen: HashSet<RecordSlot>,
    module_stored: HashSet<ModuleSlotRef>,
    global_stored: DetHashSet<Sym>,
    has_dynamic_global_store: bool,
}

impl<L> Default for SlotFlowBuilder<L> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<L> SlotFlowBuilder<L> {
    /// Construct an empty [`SlotFlowBuilder`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            node_lookup: HashMap::new(),
            adj: Vec::new(),
            edge_seen: HashSet::new(),
            seeds: Vec::new(),
            base_values: DetHashSet::default(),
            poisoned_values: DetHashSet::default(),
            tracked_values: DetHashSet::default(),
            derived_nodes: BitSet::new(0),
            pending_value_flows: Vec::new(),
            deferred_checks: Vec::new(),
            env_stored: HashSet::new(),
            record_stored: HashSet::new(),
            unmapped_record_puts: Vec::new(),
            unmapped_record_puts_seen: HashSet::new(),
            module_stored: HashSet::new(),
            global_stored: DetHashSet::default(),
            has_dynamic_global_store: false,
        }
    }

    fn intern_slot(&mut self, key: SlotKey) -> u32 {
        if let Some(&id) = self.node_lookup.get(&key) {
            return id;
        }
        let id = <u32 as DenseId>::from_index(self.nodes.len());
        self.nodes.push(key);
        self.adj.push(Vec::new());
        self.node_lookup.insert(key, id);
        id
    }

    fn push_raw_edge(&mut self, src_id: u32, dst_id: u32) {
        if src_id == dst_id {
            return;
        }
        if self.edge_seen.insert(EdgeKey {
            src: src_id,
            dst: dst_id,
        }) && let Some(list) = self.adj.get_mut(src_id as usize)
        {
            list.push(dst_id);
        }
    }

    /// Seed `fact` onto `key` (marking `v` as tracked when `key` is [`SlotKey::Value`]).
    pub fn seed(&mut self, key: SlotKey, fact: L) {
        if let SlotKey::Value(v) = key {
            self.tracked_values.insert(v);
        }
        let node = self.intern_slot(key);
        self.seeds.push(SeedEntry { node, fact });
    }

    /// Seed `fact` onto `SlotKey::Value(val)` and protect `val` from being
    /// overwritten as a derived carrier (`Mov` / `Phi` / `GetLexVar` / `LoadModuleVar`).
    pub fn seed_base_value(&mut self, val: ValueId, fact: L) {
        if self.poisoned_values.contains(&val) {
            return;
        }
        self.base_values.insert(val);
        self.tracked_values.insert(val);
        let node = self.intern_slot(SlotKey::Value(val));
        self.seeds.push(SeedEntry { node, fact });
    }

    /// Poison a duplicate-definition SSA [`ValueId`] (malformed unverified IR)
    /// with `poison` so neither base seeding nor derived carrier edges can leave
    /// it closed/exact.
    pub fn poison_duplicate_value(&mut self, val: ValueId, poison: L) {
        self.poisoned_values.insert(val);
        self.base_values.insert(val);
        self.tracked_values.insert(val);
        let node = self.intern_slot(SlotKey::Value(val));
        self.derived_nodes.clear(node as usize);
        self.seeds.push(SeedEntry { node, fact: poison });
    }

    /// Mark `val` as a derived SSA value carrier (unless protected by [`Self::seed_base_value`]).
    pub fn mark_derived_value(&mut self, val: ValueId) {
        if self.base_values.contains(&val) {
            return;
        }
        self.tracked_values.insert(val);
        let id = self.intern_slot(SlotKey::Value(val));
        self.derived_nodes.set(id as usize);
    }

    /// Mark `key` as a derived carrier slot eligible for post-pass ungrounded-cycle widening.
    pub fn mark_derived_slot(&mut self, key: SlotKey) {
        if let SlotKey::Value(val) = key {
            self.mark_derived_value(val);
        } else {
            let id = self.intern_slot(key);
            self.derived_nodes.set(id as usize);
        }
    }

    /// Add a direct monotone propagation edge `src -> dst`.
    pub fn add_edge(&mut self, src: SlotKey, dst: SlotKey) {
        if !matches!(dst, SlotKey::Value(_)) {
            self.mark_derived_slot(dst);
        }
        let src_id = self.intern_slot(src);
        let dst_id = self.intern_slot(dst);
        self.push_raw_edge(src_id, dst_id);
    }

    /// Record a deferred SSA value operand flow `src_val -> dst`, resolved at
    /// [`Self::solve`] time against [`ValueRoots`] and all registered base/derived values.
    pub fn add_value_flow(&mut self, src_val: ValueId, dst: SlotKey) {
        if !matches!(dst, SlotKey::Value(_)) {
            self.mark_derived_slot(dst);
        }
        let dst_node = self.intern_slot(dst);
        self.pending_value_flows
            .push(PendingValueFlow { src_val, dst_node });
    }

    /// Record that concrete lexical slot `(env_id, slot)` has at least one non-nullish store.
    #[inline]
    pub fn mark_env_stored(&mut self, env_id: u32, slot: u16) {
        self.env_stored.insert(EnvSlot { env_id, slot });
    }

    /// Record that record lexical slot `(class_id, kind, slot)` has at least one non-nullish store.
    #[inline]
    pub fn mark_record_stored(&mut self, class_id: ClassId, kind: LexEnvKind, slot: u16) {
        self.record_stored.insert(RecordSlot {
            class_id,
            kind,
            slot,
        });
    }

    /// Record that `(class_id, kind, slot)` has at least one unmapped `PutLexVar`.
    #[inline]
    pub fn mark_unmapped_record_put(&mut self, class_id: ClassId, kind: LexEnvKind, slot: u16) {
        let rec = RecordSlot {
            class_id,
            kind,
            slot,
        };
        if self.unmapped_record_puts_seen.insert(rec) {
            self.unmapped_record_puts.push(rec);
        }
    }

    /// Record that ESM module slot `sr` has at least one non-nullish store.
    #[inline]
    pub fn mark_module_stored(&mut self, sr: ModuleSlotRef) {
        self.module_stored.insert(sr);
    }

    /// Record that global binding `sym` has at least one non-nullish store.
    #[inline]
    pub fn mark_global_stored(&mut self, sym: Sym) {
        self.global_stored.insert(sym);
    }

    /// Configure whether a dynamic/indexed write to `globalThis` occurred in the module.
    #[inline]
    pub fn set_has_dynamic_global_store(&mut self, yes: bool) {
        self.has_dynamic_global_store = yes;
    }

    /// Wire a unary SSA copy/guard `res = copy(src)` (no-op if `res` is a protected base seed).
    pub fn add_copy(&mut self, src: ValueId, res: ValueId) {
        if self.base_values.contains(&res) {
            return;
        }
        self.mark_derived_value(res);
        self.add_value_flow(src, SlotKey::Value(res));
    }

    /// Wire an [`Op::Phi`] node `res = phi(entries)` (no-op if `res` is a protected base seed).
    pub fn add_phi(&mut self, entries: &[PhiInput], res: ValueId) {
        if self.base_values.contains(&res) {
            return;
        }
        self.mark_derived_value(res);
        let dst = SlotKey::Value(res);
        if entries.is_empty() {
            let dst_node = self.intern_slot(dst);
            self.deferred_checks
                .push(DeferredCheck::OpenUnstored { dst_node });
        } else {
            for entry in entries {
                if entry.value != res {
                    self.add_value_flow(entry.value, dst);
                }
            }
        }
    }

    /// Wire an [`Op::PutLexVar`] write using pre-resolved environment IDs `eids`
    /// (ignoring [`LexEnvKind::Patch`]).
    #[expect(
        clippy::too_many_arguments,
        reason = "granular lexical store helper matching PutLexVar operands and pre-resolved eids"
    )]
    pub fn add_lex_put_eids(
        &mut self,
        module: &Module,
        roots: &ValueRoots,
        f_cid: ClassId,
        kind: LexEnvKind,
        slot: u16,
        value: ValueId,
        eids: &[u32],
    ) {
        if kind == LexEnvKind::Patch {
            return;
        }
        let non_nullish = !roots.is_nullish(module, value);
        let rec_key = SlotKey::Record {
            class_id: f_cid,
            kind,
            slot,
        };
        self.add_value_flow(value, rec_key);
        if non_nullish {
            self.mark_record_stored(f_cid, kind, slot);
        }
        if eids.is_empty() {
            let unmapped_key = SlotKey::UnmappedRecordPut {
                class_id: f_cid,
                kind,
                slot,
            };
            self.add_value_flow(value, unmapped_key);
        } else {
            for &eid in eids {
                self.add_value_flow(value, SlotKey::Env { env_id: eid, slot });
                if non_nullish {
                    self.mark_env_stored(eid, slot);
                }
            }
        }
    }

    /// Wire an [`Op::GetLexVar`] load using pre-resolved environment IDs `eids`
    /// (ignoring [`LexEnvKind::Patch`]).
    pub fn add_lex_get_eids(
        &mut self,
        f_cid: ClassId,
        kind: LexEnvKind,
        slot: u16,
        env_is_value: bool,
        res: ValueId,
        eids: &[u32],
    ) {
        if kind == LexEnvKind::Patch || self.base_values.contains(&res) {
            return;
        }
        self.mark_derived_value(res);
        let dst = SlotKey::Value(res);
        let dst_node = self.intern_slot(dst);
        if eids.is_empty() {
            self.add_edge(
                SlotKey::Record {
                    class_id: f_cid,
                    kind,
                    slot,
                },
                dst,
            );
            if env_is_value {
                self.deferred_checks
                    .push(DeferredCheck::OpenUntracked { dst_node });
            } else {
                self.deferred_checks
                    .push(DeferredCheck::RequireRecordStored {
                        slot: RecordSlot {
                            class_id: f_cid,
                            kind,
                            slot,
                        },
                        dst_node,
                    });
            }
        } else {
            for &eid in eids {
                self.add_edge(SlotKey::Env { env_id: eid, slot }, dst);
                self.deferred_checks.push(DeferredCheck::RequireEnvStored {
                    slot: EnvSlot { env_id: eid, slot },
                    dst_node,
                });
            }
            self.add_edge(
                SlotKey::UnmappedRecordPut {
                    class_id: f_cid,
                    kind,
                    slot,
                },
                dst,
            );
        }
    }

    /// Wire an [`Op::StoreModuleVar`] write in record `f_cid`.
    pub fn add_module_store(
        &mut self,
        module: &Module,
        roots: &ValueRoots,
        f_cid: ClassId,
        index: u32,
        value: ValueId,
    ) {
        let sr = ModuleSlotRef {
            class_id: f_cid,
            slot: index,
        };
        self.add_value_flow(value, SlotKey::Module(sr));
        if !roots.is_nullish(module, value) {
            self.mark_module_stored(sr);
        }
    }

    /// Wire an [`Op::LoadModuleVar`] read (`is_local` or cross-record external) in `f_cid`.
    pub fn add_module_load(
        &mut self,
        links: &ModuleLinkTable,
        f_cid: ClassId,
        index: u32,
        is_local: bool,
        res: ValueId,
    ) {
        if self.base_values.contains(&res) {
            return;
        }
        self.mark_derived_value(res);
        let dst = SlotKey::Value(res);
        let dst_node = self.intern_slot(dst);
        if is_local {
            let sr = ModuleSlotRef {
                class_id: f_cid,
                slot: index,
            };
            self.add_edge(SlotKey::Module(sr), dst);
            self.deferred_checks
                .push(DeferredCheck::RequireModuleStored { slot: sr, dst_node });
        } else if let Some(target) = links.external_load(f_cid, index) {
            for &sr in &target.slots {
                self.add_edge(SlotKey::Module(sr), dst);
                self.deferred_checks
                    .push(DeferredCheck::RequireModuleStored { slot: sr, dst_node });
            }
            if !target.external_imports.is_empty()
                || target.unresolved_external
                || !target.namespace_classes.is_empty()
                || target.slots.is_empty()
            {
                self.deferred_checks
                    .push(DeferredCheck::OpenExternal { dst_node });
            }
        } else {
            self.deferred_checks
                .push(DeferredCheck::OpenExternal { dst_node });
        }
    }

    /// Wire a module-namespace property load `ns.prop` resolved to `slots` (and
    /// optional `ext_unresolved` flag).
    pub fn add_export_slots_load(
        &mut self,
        slots: &[ModuleSlotRef],
        ext_unresolved: bool,
        res: ValueId,
    ) {
        if self.base_values.contains(&res) {
            return;
        }
        self.mark_derived_value(res);
        let dst = SlotKey::Value(res);
        let dst_node = self.intern_slot(dst);
        for &sr in slots {
            self.add_edge(SlotKey::Module(sr), dst);
            self.deferred_checks
                .push(DeferredCheck::RequireModuleStored { slot: sr, dst_node });
        }
        if ext_unresolved {
            self.deferred_checks
                .push(DeferredCheck::OpenExternal { dst_node });
        } else if slots.is_empty() {
            self.deferred_checks
                .push(DeferredCheck::OpenUnstored { dst_node });
        }
    }

    /// Wire a global variable store (`StoreGlobal` / `StoreGlobalRecord` / `TryStoreGlobal`).
    pub fn add_global_store(
        &mut self,
        module: &Module,
        roots: &ValueRoots,
        name: Sym,
        value: ValueId,
    ) {
        self.add_value_flow(value, SlotKey::Global(name));
        if !roots.is_nullish(module, value) {
            self.mark_global_stored(name);
        }
    }

    /// Wire a global variable load (`TryGetGlobal`).
    pub fn add_global_load(&mut self, name: Sym, res: ValueId) {
        if self.base_values.contains(&res) {
            return;
        }
        self.mark_derived_value(res);
        let dst = SlotKey::Value(res);
        let dst_node = self.intern_slot(dst);
        self.add_edge(SlotKey::Global(name), dst);
        self.deferred_checks
            .push(DeferredCheck::RequireGlobalStored { name, dst_node });
    }

    /// Dispatch standard SSA copy/guard, `Phi`, lexical (`StaticLexEnvIndex`),
    /// module (`ModuleLinkTable`), and optional global carrier instructions,
    /// returning `true` iff `inst` matched a handled carrier operation.
    #[expect(
        clippy::too_many_arguments,
        reason = "canonical single-call instruction dispatcher across module, linkage, lex_env, and roots"
    )]
    pub fn add_standard_inst(
        &mut self,
        module: &Module,
        links: &ModuleLinkTable,
        lex_env: &StaticLexEnvIndex,
        roots: &ValueRoots,
        f_cid: ClassId,
        iid: InstId,
        inst: &Inst,
        track_globals: bool,
    ) -> bool {
        let policy = roots.policy();
        match &inst.op {
            Op::Mov { src } => {
                if let Some(res) = inst.result {
                    self.add_copy(*src, res);
                }
                true
            }
            Op::CheckCast { val: src, .. } if policy.contains(CarrierPolicy::CHECK_CAST) => {
                if let Some(res) = inst.result {
                    self.add_copy(*src, res);
                }
                true
            }
            Op::EtsNullCheck { val: src } if policy.contains(CarrierPolicy::NULL_CHECK) => {
                if let Some(res) = inst.result {
                    self.add_copy(*src, res);
                }
                true
            }
            Op::ThrowUndefinedIfHole { value: src, .. }
            | Op::ThrowUndefinedIfHoleWithName { value: src, .. }
                if policy.contains(CarrierPolicy::HOLE_GUARDS) =>
            {
                if let Some(res) = inst.result {
                    self.add_copy(*src, res);
                }
                true
            }
            Op::Phi { entries } => {
                if let Some(res) = inst.result {
                    self.add_phi(entries, res);
                }
                true
            }
            Op::PutLexVar {
                slot, value, kind, ..
            } if *kind != LexEnvKind::Patch => {
                self.add_lex_put_eids(
                    module,
                    roots,
                    f_cid,
                    *kind,
                    *slot,
                    *value,
                    lex_env.env_ids_at(iid),
                );
                true
            }
            Op::GetLexVar {
                env, slot, kind, ..
            } if *kind != LexEnvKind::Patch => {
                if let Some(res) = inst.result {
                    self.add_lex_get_eids(
                        f_cid,
                        *kind,
                        *slot,
                        matches!(env, EnvBase::Value(_)),
                        res,
                        lex_env.env_ids_at(iid),
                    );
                }
                true
            }
            Op::StoreModuleVar { index, value } => {
                self.add_module_store(module, roots, f_cid, *index, *value);
                true
            }
            Op::LoadModuleVar { index, kind } => {
                if let Some(res) = inst.result {
                    self.add_module_load(links, f_cid, *index, kind.is_local(), res);
                }
                true
            }
            Op::StoreGlobal { name, value }
            | Op::StoreGlobalRecord { name, value, .. }
            | Op::TryStoreGlobal { name, value }
                if track_globals =>
            {
                self.add_global_store(module, roots, *name, *value);
                true
            }
            Op::TryGetGlobal { name, .. } if track_globals => {
                if let Some(res) = inst.result {
                    self.add_global_load(*name, res);
                }
                true
            }
            _ => false,
        }
    }

    fn precompute_nearest_poison(
        &mut self,
        module: &Module,
        policy: CarrierPolicy,
        pending_flows: &[PendingValueFlow],
    ) -> Vec<Option<ValueId>> {
        if self.poisoned_values.is_empty() {
            return Vec::new();
        }
        let n = module.values.len();
        let mut state = vec![0u8; n];
        let mut nearest_poison: Vec<Option<ValueId>> = vec![None; n];
        let mut path: Vec<(usize, ValueId)> = Vec::new();
        let mut cycle_poisons: Vec<ValueId> = Vec::new();

        for flow in pending_flows {
            let start = flow.src_val;
            let start_idx = start.index();
            if start_idx >= n || state[start_idx] != 0 {
                continue;
            }
            path.clear();
            let mut cur = start;
            let mut cur_poison: Option<ValueId> = loop {
                let idx = cur.index();
                state[idx] = 1;
                path.push((idx, cur));
                let Some(next) = erek_ir::query::step_carrier(module, cur, policy) else {
                    break None;
                };
                let next_idx = next.index();
                if next_idx >= n {
                    break self.poisoned_values.contains(&next).then_some(next);
                }
                match state[next_idx] {
                    0 => {
                        cur = next;
                    }
                    2 => {
                        break nearest_poison[next_idx];
                    }
                    _ => {
                        // `state[next_idx] == 1`: malformed cyclic carrier chain.
                        let mut cycle_start = path.len();
                        while cycle_start > 0 {
                            cycle_start -= 1;
                            if path[cycle_start].0 == next_idx {
                                break;
                            }
                        }
                        cycle_poisons.clear();
                        for &(_, u) in &path[cycle_start..] {
                            if self.poisoned_values.contains(&u) {
                                cycle_poisons.push(u);
                            }
                        }
                        cycle_poisons.sort_unstable();
                        let rep = cycle_poisons.first().copied();
                        if let Some(rep_val) = rep {
                            let rep_id = self.intern_slot(SlotKey::Value(rep_val));
                            for &p_val in &cycle_poisons[1..] {
                                let p_id = self.intern_slot(SlotKey::Value(p_val));
                                self.push_raw_edge(p_id, rep_id);
                            }
                        }
                        for &(u_idx, _) in &path[cycle_start..] {
                            nearest_poison[u_idx] = rep;
                            state[u_idx] = 2;
                        }
                        path.truncate(cycle_start);
                        break rep;
                    }
                }
            };

            while let Some((u_idx, u)) = path.pop() {
                if self.poisoned_values.contains(&u) {
                    if let Some(up_p) = cur_poison
                        && up_p != u
                    {
                        let up_id = self.intern_slot(SlotKey::Value(up_p));
                        let u_id = self.intern_slot(SlotKey::Value(u));
                        self.push_raw_edge(up_id, u_id);
                    }
                    cur_poison = Some(u);
                }
                nearest_poison[u_idx] = cur_poison;
                state[u_idx] = 2;
            }
        }

        nearest_poison
    }

    /// Solve the carrier graph to fixed point without reactive hooks.
    #[must_use]
    pub fn solve<D>(self, module: &Module, roots: &ValueRoots, domain: &D) -> SlotFlow<L>
    where
        L: Clone + Default + PartialEq,
        D: SlotDomain<Fact = L>,
    {
        self.solve_with_hook(module, roots, domain, |_, _| {})
    }

    /// Solve the carrier graph to fixed point, invoking `on_change(slot_key, &mut runtime)`
    /// whenever a slot's abstract fact transitions so callers can inject dynamic
    /// facts or edges (e.g. resolving `ns.prop` loads once `ns` gains module targets).
    #[must_use]
    pub fn solve_with_hook<D, F>(
        mut self,
        module: &Module,
        roots: &ValueRoots,
        domain: &D,
        mut on_change: F,
    ) -> SlotFlow<L>
    where
        L: Clone + Default + PartialEq,
        D: SlotDomain<Fact = L>,
        F: FnMut(SlotKey, &mut SlotFlowRuntime<'_, L, D>),
    {
        let open_nullish = domain.open_nullish();
        let open_untracked = domain.open_untracked();
        let open_unstored = domain.open_unstored();
        let open_external = domain.open_external();

        // 1. Resolve deferred SSA value flows (`pending_value_flows`) and store-presence checks.
        let pending_flows = std::mem::take(&mut self.pending_value_flows);
        let nearest_poison = self.precompute_nearest_poison(module, roots.policy(), &pending_flows);
        let mut extra_seeds: Vec<SeedEntry<L>> = Vec::new();
        for flow in pending_flows {
            let pv = roots.peel_in(module, flow.src_val);
            let mut is_poisoned = false;
            if !self.poisoned_values.is_empty() {
                let p_opt = nearest_poison
                    .get(flow.src_val.index())
                    .copied()
                    .flatten()
                    .or_else(|| {
                        self.poisoned_values
                            .contains(&flow.src_val)
                            .then_some(flow.src_val)
                    });
                if let Some(p_val) = p_opt {
                    is_poisoned = true;
                    let p_id = self.intern_slot(SlotKey::Value(p_val));
                    self.push_raw_edge(p_id, flow.dst_node);
                }
            }
            if !is_poisoned && roots.is_nullish(module, flow.src_val) {
                if !domain.is_bottom(&open_nullish) {
                    extra_seeds.push(SeedEntry {
                        node: flow.dst_node,
                        fact: open_nullish.clone(),
                    });
                }
            } else if self.tracked_values.contains(&flow.src_val) {
                let src_id = self.intern_slot(SlotKey::Value(flow.src_val));
                self.push_raw_edge(src_id, flow.dst_node);
            } else if pv != flow.src_val && self.tracked_values.contains(&pv) {
                let src_id = self.intern_slot(SlotKey::Value(pv));
                self.push_raw_edge(src_id, flow.dst_node);
            } else if is_poisoned && roots.is_nullish(module, flow.src_val) {
                if !domain.is_bottom(&open_nullish) {
                    extra_seeds.push(SeedEntry {
                        node: flow.dst_node,
                        fact: open_nullish.clone(),
                    });
                }
            } else if !domain.is_bottom(&open_untracked) {
                extra_seeds.push(SeedEntry {
                    node: flow.dst_node,
                    fact: open_untracked.clone(),
                });
            }
        }

        // Standalone `mark_unmapped_record_put` unconditionally widens that record's
        // `UnmappedRecordPut` slot with `open_unstored` (even if another site in the
        // same record also called `add_lex_put_eids(..., &[])`).
        if !self.unmapped_record_puts.is_empty() && !domain.is_bottom(&open_unstored) {
            let unmapped_list = std::mem::take(&mut self.unmapped_record_puts);
            for rec in unmapped_list {
                let key = SlotKey::UnmappedRecordPut {
                    class_id: rec.class_id,
                    kind: rec.kind,
                    slot: rec.slot,
                };
                if let Some(&id) = self.node_lookup.get(&key) {
                    extra_seeds.push(SeedEntry {
                        node: id,
                        fact: open_unstored.clone(),
                    });
                }
            }
        }

        let checks = std::mem::take(&mut self.deferred_checks);
        for check in checks {
            match check {
                DeferredCheck::OpenUntracked { dst_node } => {
                    if !domain.is_bottom(&open_untracked) {
                        extra_seeds.push(SeedEntry {
                            node: dst_node,
                            fact: open_untracked.clone(),
                        });
                    }
                }
                DeferredCheck::OpenUnstored { dst_node } => {
                    if !domain.is_bottom(&open_unstored) {
                        extra_seeds.push(SeedEntry {
                            node: dst_node,
                            fact: open_unstored.clone(),
                        });
                    }
                }
                DeferredCheck::OpenExternal { dst_node } => {
                    if !domain.is_bottom(&open_external) {
                        extra_seeds.push(SeedEntry {
                            node: dst_node,
                            fact: open_external.clone(),
                        });
                    }
                }
                DeferredCheck::RequireRecordStored { slot, dst_node } => {
                    if !self.record_stored.contains(&slot) && !domain.is_bottom(&open_unstored) {
                        extra_seeds.push(SeedEntry {
                            node: dst_node,
                            fact: open_unstored.clone(),
                        });
                    }
                }
                DeferredCheck::RequireEnvStored { slot, dst_node } => {
                    if !self.env_stored.contains(&slot) && !domain.is_bottom(&open_unstored) {
                        extra_seeds.push(SeedEntry {
                            node: dst_node,
                            fact: open_unstored.clone(),
                        });
                    }
                }
                DeferredCheck::RequireModuleStored { slot, dst_node } => {
                    if !self.module_stored.contains(&slot) && !domain.is_bottom(&open_unstored) {
                        extra_seeds.push(SeedEntry {
                            node: dst_node,
                            fact: open_unstored.clone(),
                        });
                    }
                }
                DeferredCheck::RequireGlobalStored { name, dst_node } => {
                    if (self.has_dynamic_global_store || !self.global_stored.contains(&name))
                        && !domain.is_bottom(&open_untracked)
                    {
                        extra_seeds.push(SeedEntry {
                            node: dst_node,
                            fact: open_untracked.clone(),
                        });
                    }
                }
            }
        }

        let num_nodes = self.nodes.len();
        let candidate_seed_cap = self
            .seeds
            .iter()
            .filter(|s| !domain.is_bottom(&s.fact) && domain.has_seed_candidates(&s.fact))
            .count();
        let mut runtime = SlotFlowRuntime {
            domain,
            bottom: L::default(),
            nodes: self.nodes,
            node_lookup: self.node_lookup,
            facts: vec![L::default(); num_nodes],
            adj: self.adj,
            edge_seen: self.edge_seen,
            derived_nodes: self.derived_nodes,
            seed_history: Vec::with_capacity(candidate_seed_cap),
            worklist: Worklist::with_domain(num_nodes),
        };

        for seed in self.seeds {
            if !domain.is_bottom(&seed.fact) {
                if domain.has_seed_candidates(&seed.fact) {
                    runtime.seed_history.push(seed.clone());
                }
                if domain.join_from(&mut runtime.facts[seed.node as usize], &seed.fact) {
                    runtime.worklist.push(seed.node);
                }
            }
        }
        for seed in extra_seeds {
            if domain.join_from(&mut runtime.facts[seed.node as usize], &seed.fact) {
                runtime.worklist.push(seed.node);
            }
        }

        // 2. Drain monotone worklist to fixed point, invoking `on_change` on transitions.
        runtime.drain_worklist(&mut on_change);

        // 3. Post-pass ungrounded-cycle check: any derived node still at bottom (`⊥`)
        //    after fixed point belongs to an ungrounded cycle (or ungrounded nullish
        //    carrier) and receives `domain.open_ungrounded()`.
        let open_ungrounded = domain.open_ungrounded();
        if !domain.is_bottom(&open_ungrounded) {
            let snapshot_len = runtime.nodes.len();
            let mut idx = 0usize;
            while idx < snapshot_len {
                if runtime.derived_nodes.contains(idx)
                    && domain.is_bottom(&runtime.facts[idx])
                    && domain.join_from(&mut runtime.facts[idx], &open_ungrounded)
                    && let Ok(u) = u32::try_from(idx)
                {
                    runtime.worklist.push(u);
                }
                idx += 1;
            }
            if !runtime.worklist.is_empty() {
                runtime.drain_worklist(&mut on_change);
            }
        }

        let final_len = runtime.facts.len();
        let mut non_bottom = BitSet::new(final_len);
        for (idx, fact) in runtime.facts.iter().enumerate() {
            if !domain.is_bottom(fact) {
                non_bottom.set(idx);
            }
        }

        SlotFlow {
            bottom: runtime.bottom,
            nodes: runtime.nodes,
            node_lookup: runtime.node_lookup,
            facts: runtime.facts,
            non_bottom,
            adj: runtime.adj,
            seed_history: runtime.seed_history,
        }
    }
}

/// Mutable fixed-point runtime passed to `on_change` callbacks during
/// [`SlotFlowBuilder::solve_with_hook`].
pub struct SlotFlowRuntime<'a, L, D: SlotDomain<Fact = L>> {
    domain: &'a D,
    bottom: L,
    nodes: Vec<SlotKey>,
    node_lookup: HashMap<SlotKey, u32>,
    facts: Vec<L>,
    adj: Vec<Vec<u32>>,
    edge_seen: HashSet<EdgeKey>,
    derived_nodes: BitSet,
    seed_history: Vec<SeedEntry<L>>,
    worklist: Worklist<u32>,
}

impl<'a, L, D> SlotFlowRuntime<'a, L, D>
where
    L: Clone + Default + PartialEq,
    D: SlotDomain<Fact = L>,
{
    fn intern_slot(&mut self, key: SlotKey) -> u32 {
        if let Some(&id) = self.node_lookup.get(&key) {
            return id;
        }
        let id = <u32 as DenseId>::from_index(self.nodes.len());
        self.nodes.push(key);
        self.facts.push(L::default());
        self.adj.push(Vec::new());
        self.node_lookup.insert(key, id);
        id
    }

    fn drain_worklist<F>(&mut self, on_change: &mut F)
    where
        F: FnMut(SlotKey, &mut Self),
    {
        while let Some(u) = self.worklist.pop() {
            let u_idx = u as usize;
            let Some(u_fact) = self.facts.get(u_idx).cloned() else {
                continue;
            };
            if !self.domain.is_bottom(&u_fact) {
                let deg = self.adj.get(u_idx).map_or(0, Vec::len);
                let mut ei = 0usize;
                while ei < deg {
                    let v = self.adj[u_idx][ei];
                    if let Some(dst_fact) = self.facts.get_mut(v as usize)
                        && self.domain.join_from(dst_fact, &u_fact)
                    {
                        self.worklist.push(v);
                    }
                    ei += 1;
                }
            }
            let key = self.nodes[u_idx];
            on_change(key, self);
        }
    }

    /// Borrow the current abstract fact at `key` (returning bottom if `key` is unreached).
    #[must_use]
    #[inline]
    pub fn get(&self, key: SlotKey) -> &L {
        self.node_lookup
            .get(&key)
            .and_then(|&id| self.facts.get(id as usize))
            .unwrap_or(&self.bottom)
    }

    /// Borrow the current abstract fact for `val`, falling back to `roots.peel(val)`
    /// when `val` itself has no non-bottom fact.
    #[must_use]
    #[inline]
    pub fn get_value(&self, roots: &ValueRoots, val: ValueId) -> &L {
        if let Some(&id) = self.node_lookup.get(&SlotKey::Value(val))
            && let Some(fact) = self.facts.get(id as usize)
            && !self.domain.is_bottom(fact)
        {
            return fact;
        }
        let pv = roots.peel(val);
        if pv != val
            && let Some(&id) = self.node_lookup.get(&SlotKey::Value(pv))
            && let Some(fact) = self.facts.get(id as usize)
        {
            return fact;
        }
        &self.bottom
    }

    /// Join `fact` directly into `dst` during fixed-point iteration, enqueuing
    /// `dst` and returning `true` iff `dst`'s fact changed.
    pub fn join_into(&mut self, dst: SlotKey, fact: &L) -> bool {
        if self.domain.is_bottom(fact) {
            return false;
        }
        let dst_id = self.intern_slot(dst);
        if self.domain.has_seed_candidates(fact) {
            self.seed_history.push(SeedEntry {
                node: dst_id,
                fact: fact.clone(),
            });
        }
        if self
            .domain
            .join_from(&mut self.facts[dst_id as usize], fact)
        {
            self.worklist.push(dst_id);
            true
        } else {
            false
        }
    }

    /// Dynamically insert a deduplicated edge `src -> dst` during fixed-point
    /// iteration (immediately replaying `facts[src]` into `facts[dst]`),
    /// returning `true` iff the edge was newly added.
    pub fn add_edge(&mut self, src: SlotKey, dst: SlotKey) -> bool {
        if src == dst {
            return false;
        }
        if !matches!(dst, SlotKey::Value(_)) {
            let dst_id = self.intern_slot(dst);
            self.derived_nodes.set(dst_id as usize);
        }
        let src_id = self.intern_slot(src);
        let dst_id = self.intern_slot(dst);
        if !self.edge_seen.insert(EdgeKey {
            src: src_id,
            dst: dst_id,
        }) {
            return false;
        }
        self.adj[src_id as usize].push(dst_id);
        let src_fact = self.facts[src_id as usize].clone();
        if !self.domain.is_bottom(&src_fact)
            && self
                .domain
                .join_from(&mut self.facts[dst_id as usize], &src_fact)
        {
            self.worklist.push(dst_id);
        }
        true
    }
}

/// Immutable solved cross-slot carrier table produced by [`SlotFlowBuilder::solve`].
#[derive(Clone, Debug)]
pub struct SlotFlow<L> {
    bottom: L,
    nodes: Vec<SlotKey>,
    node_lookup: HashMap<SlotKey, u32>,
    facts: Vec<L>,
    non_bottom: BitSet,
    adj: Vec<Vec<u32>>,
    seed_history: Vec<SeedEntry<L>>,
}

impl<L: Default> Default for SlotFlow<L> {
    #[inline]
    fn default() -> Self {
        Self {
            bottom: L::default(),
            nodes: Vec::new(),
            node_lookup: HashMap::new(),
            facts: Vec::new(),
            non_bottom: BitSet::new(0),
            adj: Vec::new(),
            seed_history: Vec::new(),
        }
    }
}

impl<L> SlotFlow<L> {
    /// Look up the solved non-bottom fact for `key` (`None` if unregistered or bottom).
    #[must_use]
    #[inline]
    pub fn get(&self, key: SlotKey) -> Option<&L> {
        let &id = self.node_lookup.get(&key)?;
        let idx = id as usize;
        self.non_bottom
            .contains(idx)
            .then(|| self.facts.get(idx))
            .flatten()
    }

    /// Borrow the solved fact for `key`, or `&L::default()` (bottom) when absent.
    #[must_use]
    #[inline]
    pub fn slot_or_bottom(&self, key: SlotKey) -> &L {
        self.get(key).unwrap_or(&self.bottom)
    }

    /// Look up the solved non-bottom fact for `SlotKey::Value(val)`.
    #[must_use]
    #[inline]
    pub fn value(&self, val: ValueId) -> Option<&L> {
        self.get(SlotKey::Value(val))
    }

    /// Look up the solved non-bottom fact for `val`, falling back to
    /// `roots.peel(val)` when `val` is an unwired transparent carrier copy.
    #[must_use]
    #[inline]
    pub fn value_peeled(&self, roots: &ValueRoots, val: ValueId) -> Option<&L> {
        self.value(val).or_else(|| {
            let pv = roots.peel(val);
            (pv != val).then(|| self.value(pv)).flatten()
        })
    }

    /// Iterate over all solved non-bottom `(ValueId, &L)` entries in deterministic
    /// registration order (`N20`).
    pub fn iter_values(&self) -> impl Iterator<Item = (ValueId, &L)> {
        self.iter_slots().filter_map(|(key, fact)| match key {
            SlotKey::Value(val) => Some((val, fact)),
            _ => None,
        })
    }

    /// Iterate over all solved non-bottom `(SlotKey, &L)` entries in deterministic
    /// registration order (`N20`).
    pub fn iter_slots(&self) -> impl Iterator<Item = (SlotKey, &L)> {
        self.nodes
            .iter()
            .copied()
            .zip(self.facts.iter())
            .enumerate()
            .filter(|(idx, _)| self.non_bottom.contains(*idx))
            .map(|(_, pair)| pair)
    }
}

impl<I> SlotFlow<May<I, OpenFlags>> {
    /// Return `Some(item)` iff `self.value_peeled(roots, val)` resolves to an
    /// [`May::exact_copied`] closed singleton.
    #[must_use]
    #[inline]
    pub fn exact_value(&self, roots: &ValueRoots, val: ValueId) -> Option<I>
    where
        I: Copy,
    {
        self.value_peeled(roots, val).and_then(May::exact_copied)
    }

    /// Collect all known candidate items `I` that can reach any overflowed node
    /// (`has_overflow() == true`) via static or dynamic edges in `O(|V| + |E|)`
    /// time, returned sorted and deduplicated (`N20`).
    #[must_use]
    pub fn collect_items_reaching_overflow(&self) -> Vec<I>
    where
        I: Copy + Ord,
    {
        let n = self.nodes.len();
        if n == 0 {
            return Vec::new();
        }

        let mut visited = BitSet::new(n);
        let mut queue: VecDeque<u32> = VecDeque::new();
        for (idx, fact) in self.facts.iter().enumerate() {
            if fact.has_overflow()
                && let Ok(u) = u32::try_from(idx)
            {
                visited.set(idx);
                queue.push_back(u);
            }
        }
        if queue.is_empty() {
            return Vec::new();
        }

        // Build reverse CSR `(rev_off, rev_src)` over `self.adj` in `O(|V| + |E|)`.
        let mut in_deg = vec![0u32; n];
        for outs in &self.adj {
            for &dst in outs {
                if let Some(d) = in_deg.get_mut(dst as usize) {
                    *d = d.saturating_add(1);
                }
            }
        }
        let mut rev_off = vec![0u32; n + 1];
        for i in 0..n {
            rev_off[i + 1] = rev_off[i].saturating_add(in_deg[i]);
        }
        let mut rev_src = vec![0u32; rev_off[n] as usize];
        let mut cursor = rev_off[..n].to_vec();
        for (src_idx, outs) in self.adj.iter().enumerate() {
            let Ok(src_u32) = u32::try_from(src_idx) else {
                break;
            };
            for &dst in outs {
                if let Some(pos_ref) = cursor.get_mut(dst as usize) {
                    let pos = *pos_ref as usize;
                    if let Some(slot) = rev_src.get_mut(pos) {
                        *slot = src_u32;
                    }
                    *pos_ref = pos_ref.saturating_add(1);
                }
            }
        }

        while let Some(cur) = queue.pop_front() {
            let ci = cur as usize;
            let start = rev_off[ci] as usize;
            let end = rev_off[ci + 1] as usize;
            for &pred in &rev_src[start..end] {
                if visited.set(pred as usize) {
                    queue.push_back(pred);
                }
            }
        }

        let mut out: Vec<I> = Vec::new();
        for (idx, fact) in self.facts.iter().enumerate() {
            if visited.contains(idx) {
                out.extend_from_slice(fact.known.as_slice());
            }
        }
        for seed in &self.seed_history {
            if visited.contains(seed.node as usize) {
                out.extend_from_slice(seed.fact.known.as_slice());
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use erek_ir::consts::Const;
    use erek_ir::module::{
        ClassData, ClassRole, EsModule, ExportDecl, ImportDecl, ModuleRecord, ModuleRecordKind,
        ModuleRequest,
    };
    use erek_ir::query::{CarrierPolicy, ValueRoots};
    use erek_ir::{
        Block, BlockId, ClassId, Dialect, Edge, EdgeKind, EnvBase, FrameAbi, FuncId, FunctionData,
        FunctionKind, Inst, InstId, LexEnvKind, Module, ModuleRecordId, ModuleVarKind, Op,
        PhiInput, Sym, Ty, Value, ValueDef, ValueId,
    };

    use super::{Candidates, Coverage, May, MayDomain, OpenFlags, SlotFlowBuilder, SlotKey};
    use crate::dataflow::const_strings::ConstStringAnalysis;
    use crate::dataflow::lex_env::StaticLexEnvIndex;
    use crate::module_link::{ModuleLinkTable, ModuleSlotRef};

    fn push_class(m: &mut Module, desc: &str, name: &str, role: ClassRole) -> ClassId {
        let cid = ClassId::new(m.classes.len() as u32);
        let d_sym = m.sym.intern(desc);
        let n_sym = m.sym.intern(name);
        let mut cls = ClassData::new(d_sym, n_sym);
        cls.role = role;
        m.classes.push(cls);
        cid
    }

    fn push_func(m: &mut Module, class_id: ClassId, name: &str) -> (FuncId, BlockId) {
        let fid = FuncId::new(m.functions.len() as u32);
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block {
            preds: Vec::new(),
            insts: Vec::new(),
        });
        let n_sym = m.sym.intern(name);
        let mut fd = FunctionData::new(class_id, n_sym, FunctionKind::Function);
        fd.dialect = Dialect::DynamicEcma;
        fd.frame_abi = FrameAbi::DYNAMIC_DEFAULT;
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[class_id.index()].methods.push(fid);
        (fid, bid)
    }

    fn add_block(m: &mut Module, fid: FuncId) -> BlockId {
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block {
            preds: Vec::new(),
            insts: Vec::new(),
        });
        m.functions[fid.index()].blocks.push(bid);
        bid
    }

    fn emit_val(m: &mut Module, bid: BlockId, op: Op) -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Any,
        });
        m.insts.push(Inst {
            op,
            result: Some(vid),
            block: bid,
            loc: None,
        });
        m.blocks[bid.index()].insts.push(iid);
        (iid, vid)
    }

    fn emit_void(m: &mut Module, bid: BlockId, op: Op) -> InstId {
        let iid = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op,
            result: None,
            block: bid,
            loc: None,
        });
        m.blocks[bid.index()].insts.push(iid);
        iid
    }

    fn emit_const(m: &mut Module, bid: BlockId, c: Const) -> ValueId {
        let cid = m.consts.push(c);
        emit_val(m, bid, Op::LoadConst(cid)).1
    }

    #[test]
    fn may_two_axis_laws_and_overflow_height_bound() {
        let bot: May<u32> = May::empty();
        assert!(bot.is_bottom());
        assert!(bot.is_closed());
        assert!(!bot.is_open());
        assert_eq!(bot.exact(), None);
        assert!(!bot.has_any_candidate());

        let mut s = May::singleton(10u32);
        assert!(!s.is_bottom());
        assert!(s.is_closed());
        assert_eq!(s.exact(), Some(&10));
        assert_eq!(s.exact_copied(), Some(10));
        assert_eq!(s.known.singleton(), Some(&10));
        assert!(s.known.contains(&10));
        assert!(!s.known.contains(&20));

        // Widening coverage to ESCAPED clears `exact()` while preserving `known`!
        assert!(s.widen_open(OpenFlags::ESCAPED));
        assert!(!s.widen_open(OpenFlags::ESCAPED));
        assert!(s.is_open());
        assert!(s.has_escaped());
        assert!(!s.has_overflow());
        assert_eq!(s.exact(), None);
        assert_eq!(s.exact_copied(), None);
        assert_eq!(s.known, Candidates::Singleton(10));
        assert!(s.has_any_candidate());

        // `from_items_capped` keeps `Finite` sorted & deduplicated below/at `cap`.
        let fin: May<u32> = May::from_items_capped([30, 10, 20, 10], 3, OpenFlags::OVERFLOW);
        assert_eq!(fin.known.as_slice(), &[10, 20, 30]);
        assert_eq!(fin.coverage, Coverage::Closed);
        assert_eq!(fin.exact(), None);
        assert!(fin.known.contains(&20));

        // Overflow freezes `known` so per-node height is strictly bounded by `cap + 1 + |flags|`.
        let mut capped: May<u32> = May::empty();
        assert!(capped.insert_capped(20, 2, OpenFlags::OVERFLOW));
        assert!(capped.insert_capped(10, 2, OpenFlags::OVERFLOW));
        assert_eq!(capped.known.as_slice(), &[10, 20]);
        assert!(capped.is_closed());

        // Third distinct item triggers OVERFLOW and freezes `known` at `[10, 20]`.
        assert!(capped.insert_capped(30, 2, OpenFlags::OVERFLOW));
        assert!(capped.has_overflow());
        assert_eq!(capped.known.as_slice(), &[10, 20]);

        // Further candidate inserts or candidate joins are O(1) no-ops on `known`.
        assert!(!capped.insert_capped(5, 2, OpenFlags::OVERFLOW));
        assert!(!capped.join_capped(&May::singleton(1), 2, OpenFlags::OVERFLOW));
        assert_eq!(capped.known.as_slice(), &[10, 20]);

        // Non-overflow coverage flags still join monotonically at most once per bit.
        assert!(capped.join_capped(&May::open(OpenFlags::EXTERNAL), 2, OpenFlags::OVERFLOW));
        assert!(!capped.join_capped(&May::open(OpenFlags::EXTERNAL), 2, OpenFlags::OVERFLOW));
        assert!(capped.has_overflow() && capped.has_external());
    }

    #[test]
    fn collect_items_reaching_overflow_is_order_independent_and_excludes_non_overflow() {
        let m = Module::new();
        let roots = ValueRoots::build(&m, CarrierPolicy::MOVS);
        let domain: MayDomain<u32> = MayDomain::closed_world(2);

        let build_order = |reverse: bool| {
            let mut b = SlotFlowBuilder::new();
            let seeds = [(1u32, 10u32), (2, 20), (3, 30), (4, 40), (5, 50)];
            if reverse {
                for &(id, item) in seeds.iter().rev() {
                    b.seed(SlotKey::Custom(id), May::singleton(item));
                }
                b.add_edge(SlotKey::Custom(100), SlotKey::Custom(200));
                b.add_edge(SlotKey::Custom(4), SlotKey::Custom(200));
                b.add_edge(SlotKey::Custom(3), SlotKey::Custom(100));
                b.add_edge(SlotKey::Custom(2), SlotKey::Custom(100));
                b.add_edge(SlotKey::Custom(1), SlotKey::Custom(100));
                // Disjoint non-overflowing component (`50` must not appear).
                b.add_edge(SlotKey::Custom(5), SlotKey::Custom(300));
            } else {
                for &(id, item) in &seeds {
                    b.seed(SlotKey::Custom(id), May::singleton(item));
                }
                b.add_edge(SlotKey::Custom(1), SlotKey::Custom(100));
                b.add_edge(SlotKey::Custom(2), SlotKey::Custom(100));
                b.add_edge(SlotKey::Custom(3), SlotKey::Custom(100));
                b.add_edge(SlotKey::Custom(4), SlotKey::Custom(200));
                b.add_edge(SlotKey::Custom(100), SlotKey::Custom(200));
                b.add_edge(SlotKey::Custom(5), SlotKey::Custom(300));
            }
            // Also test direct multi-seed overflow on a single slot `Custom(777)`.
            for item in [701u32, 702, 703] {
                b.seed(SlotKey::Custom(777), May::singleton(item));
            }
            b.solve(&m, &roots, &domain)
        };

        let fwd = build_order(false);
        let rev = build_order(true);
        assert_eq!(
            fwd.collect_items_reaching_overflow(),
            vec![10, 20, 30, 40, 701, 702, 703]
        );
        assert_eq!(
            fwd.collect_items_reaching_overflow(),
            rev.collect_items_reaching_overflow()
        );
    }

    #[test]
    fn slot_flow_propagates_across_carriers_ungrounded_cycles_and_dynamic_hooks() {
        let mut m = Module::new();
        let cid_a = push_class(&mut m, "Lpkg/a;", "pkg/a", ClassRole::ModuleRecord);
        let cid_b = push_class(&mut m, "Lpkg/b;", "pkg/b", ClassRole::ModuleRecord);
        let s_val = m.sym.intern("exportedVal");
        let s_req_a = m.sym.intern("pkg/a");
        let s_glob = m.sym.intern("GLOBAL_SLOT");

        m.add_module_record(ModuleRecord {
            name: s_req_a,
            owner_class: Some(cid_a),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: Vec::new(),
                exports: vec![ExportDecl::Local {
                    export_name: s_val,
                    local_name: s_val,
                }],
                module_requests: Vec::new(),
            }),
        });
        let s_rec_b = m.sym.intern("pkg/b");
        m.add_module_record(ModuleRecord {
            name: s_rec_b,
            owner_class: Some(cid_b),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: vec![ImportDecl::Regular {
                    module_request: s_req_a,
                    import_name: s_val,
                    local_name: s_val,
                }],
                exports: Vec::new(),
                module_requests: vec![ModuleRequest {
                    specifier: s_req_a,
                    lazy: false,
                }],
            }),
        });
        m.classes[cid_a.index()].module_record = Some(ModuleRecordId::new(0));
        m.classes[cid_b.index()].module_record = Some(ModuleRecordId::new(1));

        // Record A initializer: seeds `v_seed1`, copies through `Mov` + `CheckCast` + `ThrowUndefinedIfHole`,
        // exports slot 0, writes global `GLOBAL_SLOT`, and exercises lexical + ungrounded self-cycle carriers.
        let (fa, ba0) = push_func(&mut m, cid_a, "func_main_0");
        let ba_left = add_block(&mut m, fa);
        let ba_right = add_block(&mut m, fa);
        let ba_join = add_block(&mut m, fa);
        let ba_loop = add_block(&mut m, fa);

        let null_shape = m.consts.push(Const::Null);
        let v_undef = emit_const(&mut m, ba0, Const::Undefined);
        let (_, v_seed1) = emit_val(&mut m, ba0, Op::AllocObject { shape: null_shape });
        let (_, v_seed2) = emit_val(&mut m, ba0, Op::AllocObject { shape: null_shape });
        let (_, v_mov) = emit_val(&mut m, ba0, Op::Mov { src: v_seed1 });
        let (_, v_cast) = emit_val(
            &mut m,
            ba0,
            Op::CheckCast {
                val: v_mov,
                target: cid_a,
                non_null: false,
            },
        );
        let (_, v_hole_guard) = emit_val(
            &mut m,
            ba0,
            Op::ThrowUndefinedIfHoleWithName {
                name: s_val,
                value: v_cast,
            },
        );
        emit_void(
            &mut m,
            ba0,
            Op::StoreModuleVar {
                index: 0,
                value: v_hole_guard,
            },
        );
        emit_void(
            &mut m,
            ba0,
            Op::StoreGlobal {
                name: s_glob,
                value: v_seed1,
            },
        );
        let (_, v_cond) = emit_val(
            &mut m,
            ba0,
            Op::TryGetGlobal {
                name: s_glob,
                default: None,
            },
        );
        emit_void(
            &mut m,
            ba0,
            Op::CondBranch {
                cond: v_cond,
                true_dest: ba_left,
                false_dest: ba_right,
            },
        );
        m.blocks[ba_left.index()].preds.push(Edge {
            from: ba0,
            kind: EdgeKind::Normal,
        });
        m.blocks[ba_right.index()].preds.push(Edge {
            from: ba0,
            kind: EdgeKind::Normal,
        });

        // Left branch creates a lexical env and writes `v_seed1` to slot 0 (slot 1 unwritten);
        // Right branch creates a lexical env and leaves slot 0 unwritten!
        let _ = emit_val(
            &mut m,
            ba_left,
            Op::NewLexEnv {
                num_vars: 2,
                parent: EnvBase::Current,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(
            &mut m,
            ba_left,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: v_seed1,
                kind: LexEnvKind::Plain,
            },
        );
        let (_, v_lex_exact) = emit_val(
            &mut m,
            ba_left,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut m, ba_left, Op::Branch { dest: ba_join });

        let _ = emit_val(
            &mut m,
            ba_right,
            Op::NewLexEnv {
                num_vars: 2,
                parent: EnvBase::Current,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut m, ba_right, Op::Branch { dest: ba_join });
        m.blocks[ba_join.index()].preds.push(Edge {
            from: ba_left,
            kind: EdgeKind::Normal,
        });
        m.blocks[ba_join.index()].preds.push(Edge {
            from: ba_right,
            kind: EdgeKind::Normal,
        });

        let (_, v_phi_grounded_nullish) = emit_val(
            &mut m,
            ba_join,
            Op::Phi {
                entries: vec![
                    PhiInput::normal(ba_left, v_seed1),
                    PhiInput::normal(ba_right, v_undef),
                ],
            },
        );
        let (_, v_lex_partial) = emit_val(
            &mut m,
            ba_join,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut m, ba_join, Op::PopLexEnv);
        emit_void(&mut m, ba_join, Op::Branch { dest: ba_loop });
        m.blocks[ba_loop.index()].preds.push(Edge {
            from: ba_join,
            kind: EdgeKind::Normal,
        });
        m.blocks[ba_loop.index()].preds.push(Edge {
            from: ba_loop,
            kind: EdgeKind::Normal,
        });

        // Self-referential ungrounded `Phi(undefined, self)` in `ba_loop`.
        let phi_ung_iid = InstId::new(m.insts.len() as u32);
        let v_phi_ung = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Inst(phi_ung_iid),
            ty: Ty::Any,
        });
        m.insts.push(Inst {
            op: Op::Phi {
                entries: vec![
                    PhiInput::normal(ba_join, v_undef),
                    PhiInput::normal(ba_loop, v_phi_ung),
                ],
            },
            result: Some(v_phi_ung),
            block: ba_loop,
            loc: None,
        });
        m.blocks[ba_loop.index()].insts.push(phi_ung_iid);
        emit_void(&mut m, ba_loop, Op::Return { value: None });

        // Record B imports slot 0 from Record A, reads an unstored local module var slot 1,
        // and reads global `GLOBAL_SLOT`.
        let (_fb, bb0) = push_func(&mut m, cid_b, "func_main_0");
        let (_, v_ext_mod) = emit_val(
            &mut m,
            bb0,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::External,
            },
        );
        let (_, v_unstored_local_mod) = emit_val(
            &mut m,
            bb0,
            Op::LoadModuleVar {
                index: 1,
                kind: ModuleVarKind::Local,
            },
        );
        let (_, v_glob_read) = emit_val(
            &mut m,
            bb0,
            Op::TryGetGlobal {
                name: s_glob,
                default: None,
            },
        );
        let (_, v_dyn_target) = emit_val(&mut m, bb0, Op::AllocObject { shape: null_shape });
        emit_void(&mut m, bb0, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let lex_env = StaticLexEnvIndex::build(&m, &links);
        let roots = ValueRoots::build(&m, CarrierPolicy::CHECK_CAST_AND_HOLE_GUARDS);

        let mut builder: SlotFlowBuilder<May<u32>> = SlotFlowBuilder::new();
        builder.seed_base_value(v_seed1, May::singleton(101));
        builder.seed_base_value(v_seed2, May::singleton(202));
        builder.seed(SlotKey::Custom(99), May::singleton(909));
        builder.mark_derived_value(v_dyn_target);

        for fd in &m.functions {
            for &b in &fd.blocks {
                for &iid in &m.blocks[b.index()].insts {
                    let inst = &m.insts[iid.index()];
                    let _ = builder.add_standard_inst(
                        &m,
                        &links,
                        &lex_env,
                        &roots,
                        fd.class_id,
                        iid,
                        inst,
                        true,
                    );
                }
            }
        }
        // Also wire an unmapped PutLexVar on slot 1 of `cid_a` (`eids = &[]`) and verify it reaches
        // mapped GetLexVar via `UnmappedRecordPut`.
        let v_unmapped_get = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(0),
            ty: Ty::Any,
        });
        builder.mark_env_stored(9999, 1);
        builder.seed(
            SlotKey::Env {
                env_id: 9999,
                slot: 1,
            },
            May::singleton(101),
        );
        builder.add_lex_put_eids(&m, &roots, cid_a, LexEnvKind::Plain, 1, v_seed2, &[]);
        builder.add_lex_get_eids(cid_a, LexEnvKind::Plain, 1, false, v_unmapped_get, &[9999]);

        let domain: MayDomain<u32> = MayDomain::closed_world(4);
        let flow = builder.solve_with_hook(&m, &roots, &domain, |changed, rt| {
            if changed == SlotKey::Value(v_ext_mod)
                && rt.get_value(&roots, v_ext_mod).exact_copied() == Some(101)
            {
                let _ = rt.add_edge(SlotKey::Custom(99), SlotKey::Value(v_dyn_target));
            }
        });

        // Mov / CheckCast / ThrowUndefinedIfHole / grounded Phi / mapped Lex / cross-record ESM / Global:
        assert_eq!(flow.exact_value(&roots, v_hole_guard), Some(101));
        assert_eq!(flow.exact_value(&roots, v_phi_grounded_nullish), Some(101));
        assert_eq!(flow.exact_value(&roots, v_lex_exact), Some(101));
        assert_eq!(flow.exact_value(&roots, v_ext_mod), Some(101));
        assert_eq!(flow.exact_value(&roots, v_glob_read), Some(101));
        // Dynamic edge wired by `solve_with_hook`:
        assert_eq!(flow.exact_value(&roots, v_dyn_target), Some(909));
        // Partial lexical branch preserves `known = [101]` while widening `ESCAPED`:
        let partial_fact = flow.value(v_lex_partial).expect("partial lex fact");
        assert_eq!(partial_fact.known.as_slice(), &[101]);
        assert!(partial_fact.has_escaped());
        assert_eq!(partial_fact.exact_copied(), None);
        // Unmapped record put (`202`) joins with mapped env (`101`):
        let unmapped_join = flow.value(v_unmapped_get).expect("unmapped join");
        assert_eq!(unmapped_join.known.as_slice(), &[101, 202]);
        assert!(unmapped_join.is_closed());
        // Unstored local module var gets `ESCAPED`:
        assert!(
            flow.value(v_unstored_local_mod)
                .is_some_and(May::has_escaped)
        );
        // Ungrounded self-referential Phi gets `NULLISH` without falsely claiming `ESCAPED`:
        let ung_fact = flow.value(v_phi_ung).expect("ungrounded phi fact");
        assert_eq!(ung_fact.exact_copied(), None);
        assert!(ung_fact.has_nullish());
        assert!(!ung_fact.has_escaped());
        // `ModuleSlotRef` slot query:
        assert_eq!(
            flow.get(SlotKey::Module(ModuleSlotRef {
                class_id: cid_a,
                slot: 0,
            }))
            .and_then(May::exact_copied),
            Some(101)
        );
    }

    #[test]
    fn const_string_analysis_has_zero_reactive_fields_and_require_records_resolve_all_forms() {
        // Compile/runtime structural proof that `ConstStringAnalysis` wraps ONLY `HashMap<ValueId, Sym>`.
        assert_eq!(
            std::mem::size_of::<ConstStringAnalysis>(),
            std::mem::size_of::<HashMap<ValueId, Sym>>()
        );

        let mut m = Module::new();
        let cid_glob = push_class(&mut m, "L_GLOBAL;", "_GLOBAL", ClassRole::Global);
        let cid_feat = push_class(
            &mut m,
            "Lpkg/sub/feature;",
            "pkg/sub/feature",
            ClassRole::ModuleRecord,
        );
        let (f_entry, b_entry) = push_func(&mut m, cid_glob, "cjs_entry");

        let s_entry = m.sym.intern("src/app/index.js");
        let s_util = m.sym.intern("src/util/helper.js");
        let s_metro = m.sym.intern("metro/chunk99.js");
        let s_sdk = m.sym.intern("@ext/logger");
        let s_feat = m.sym.intern("pkg/sub/feature");

        // Record 0: CJS caller with `entry_func`.
        m.add_module_record(ModuleRecord {
            name: s_entry,
            owner_class: None,
            entry_func: Some(f_entry),
            kind: ModuleRecordKind::Cjs { module_id: None },
        });
        // Record 1: Bodyless CJS record (`entry_func: None`) with `module_id: Some(7)`.
        m.add_module_record(ModuleRecord {
            name: s_util,
            owner_class: None,
            entry_func: None,
            kind: ModuleRecordKind::Cjs { module_id: Some(7) },
        });
        // Record 2: Bodyless Metro record (`entry_func: None`) with `module_id: 99`.
        m.add_module_record(ModuleRecord {
            name: s_metro,
            owner_class: None,
            entry_func: None,
            kind: ModuleRecordKind::Metro { module_id: 99 },
        });
        // Record 3: External-SDK-named record (`entry_func: None`).
        m.add_module_record(ModuleRecord {
            name: s_sdk,
            owner_class: None,
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule::default()),
        });
        // Record 4: Owner-class ESM record (`entry_func: None`).
        m.add_module_record(ModuleRecord {
            name: s_feat,
            owner_class: Some(cid_feat),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule::default()),
        });
        m.classes[cid_feat.index()].module_record = Some(ModuleRecordId::new(4));

        let v_i32_7 = emit_const(&mut m, b_entry, Const::Int32(7));
        let (_, v_i32_7_mov) = emit_val(&mut m, b_entry, Op::Mov { src: v_i32_7 });
        let v_i64_7 = emit_const(&mut m, b_entry, Const::Int64(7));
        let v_u64_99 = emit_const(&mut m, b_entry, Const::UInt64(99));
        let v_f32_7 = emit_const(&mut m, b_entry, Const::Float32(7.0_f32.to_bits()));
        let v_f64_99 = emit_const(&mut m, b_entry, Const::Number(99.0_f64.to_bits()));
        let v_neg_i32 = emit_const(&mut m, b_entry, Const::Int32((-1_i32) as u32));
        let v_frac_f64 = emit_const(&mut m, b_entry, Const::Number(7.5_f64.to_bits()));
        let s_dec_99 = m.sym.intern("99");
        let v_str_99 = emit_const(&mut m, b_entry, Const::String(s_dec_99));
        let s_rel = m.sym.intern("../util/helper");
        let v_rel = emit_const(&mut m, b_entry, Const::String(s_rel));
        let v_sdk = emit_const(&mut m, b_entry, Const::String(s_sdk));
        let s_feat_desc = m.sym.intern("Lpkg/sub/feature;");
        let v_feat_desc = emit_const(&mut m, b_entry, Const::String(s_feat_desc));
        emit_void(&mut m, b_entry, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        for v7 in [v_i32_7_mov, v_i64_7, v_f32_7] {
            assert_eq!(
                links.resolve_require_module_records(&m, Some(f_entry), v7),
                vec![ModuleRecordId::new(1)]
            );
        }
        for v99 in [v_u64_99, v_f64_99, v_str_99] {
            assert_eq!(
                links.resolve_require_module_records(&m, Some(f_entry), v99),
                vec![ModuleRecordId::new(2)]
            );
        }
        assert!(
            links
                .resolve_require_module_records(&m, Some(f_entry), v_neg_i32)
                .is_empty()
        );
        assert!(
            links
                .resolve_require_module_records(&m, Some(f_entry), v_frac_f64)
                .is_empty()
        );
        assert_eq!(
            links.resolve_require_module_records(&m, Some(f_entry), v_rel),
            vec![ModuleRecordId::new(1)]
        );
        assert_eq!(
            links.resolve_require_module_records(&m, Some(f_entry), v_sdk),
            vec![ModuleRecordId::new(3)]
        );
        assert_eq!(
            links.resolve_require_module_records(&m, Some(f_entry), v_feat_desc),
            vec![ModuleRecordId::new(4)]
        );
    }

    #[test]
    fn lex_get_with_explicit_env_value_preserves_exact_resolved_eids_and_widens_empty_eids() {
        let mut m = Module::new();
        let cid = push_class(
            &mut m,
            "Lpkg/env_val;",
            "pkg/env_val",
            ClassRole::ModuleRecord,
        );
        let (fid, bid) = push_func(&mut m, cid, "func_main_0");
        let v_ext_env = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(0),
            ty: Ty::Any,
        });
        m.functions[fid.index()].params.push(v_ext_env);

        let null_shape = m.consts.push(Const::Null);
        let (_, v_seed) = emit_val(&mut m, bid, Op::AllocObject { shape: null_shape });
        let (_, v_env) = emit_val(
            &mut m,
            bid,
            Op::NewLexEnv {
                num_vars: 1,
                parent: EnvBase::Current,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(
            &mut m,
            bid,
            Op::PutLexVar {
                env: EnvBase::Value(v_env),
                level: 0,
                slot: 0,
                value: v_seed,
                kind: LexEnvKind::Plain,
            },
        );
        let (get_resolved_iid, v_get_resolved) = emit_val(
            &mut m,
            bid,
            Op::GetLexVar {
                env: EnvBase::Value(v_env),
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let (get_unmapped_val_iid, v_get_unmapped_val) = emit_val(
            &mut m,
            bid,
            Op::GetLexVar {
                env: EnvBase::Value(v_ext_env),
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut m, bid, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let lex_env = StaticLexEnvIndex::build(&m, &links);
        assert!(!lex_env.env_ids_at(get_resolved_iid).is_empty());
        assert!(lex_env.env_ids_at(get_unmapped_val_iid).is_empty());

        let roots = ValueRoots::build(&m, CarrierPolicy::MOVS);
        let mut builder: SlotFlowBuilder<May<u32>> = SlotFlowBuilder::new();
        builder.seed_base_value(v_seed, May::singleton(42));
        for &iid in &m.blocks[bid.index()].insts {
            let inst = &m.insts[iid.index()];
            let _ = builder.add_standard_inst(&m, &links, &lex_env, &roots, cid, iid, inst, false);
        }

        // Also verify `env_is_value = false` with `eids = &[]` stays closed when `record_stored` is true.
        let v_get_unmapped_cur = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(1),
            ty: Ty::Any,
        });
        builder.add_lex_get_eids(cid, LexEnvKind::Plain, 0, false, v_get_unmapped_cur, &[]);

        let domain: MayDomain<u32> = MayDomain::closed_world(4);
        let flow = builder.solve(&m, &roots, &domain);

        // `EnvBase::Value(v_env)` with resolved non-empty `eids` resolves `Exact(42)` from `SlotKey::Env`!
        assert_eq!(flow.exact_value(&roots, v_get_resolved), Some(42));

        // `EnvBase::Value(v_ext_env)` with empty `eids` widens to `Open(ESCAPED)` even though `record_stored` is true,
        // while preserving `known = [42]` from `SlotKey::Record`!
        let unmapped_val_fact = flow
            .value(v_get_unmapped_val)
            .expect("unmapped EnvBase::Value fact");
        assert_eq!(unmapped_val_fact.known.as_slice(), &[42]);
        assert!(unmapped_val_fact.has_escaped());
        assert_eq!(unmapped_val_fact.exact_copied(), None);

        // Contrast: `EnvBase::Current` (`env_is_value = false`) with empty `eids` and `record_stored == true` stays closed.
        assert_eq!(flow.exact_value(&roots, v_get_unmapped_cur), Some(42));
    }

    #[test]
    fn unmapped_non_nullish_lex_put_satisfies_mapped_lex_get_without_spurious_unstored_widening() {
        let mut m = Module::new();
        let cid = push_class(
            &mut m,
            "Lpkg/deep_closure;",
            "pkg/deep_closure",
            ClassRole::ModuleRecord,
        );
        let (fid, bid) = push_func(&mut m, cid, "func_main_0");

        let v_untracked = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(0),
            ty: Ty::Any,
        });
        m.functions[fid.index()].params.push(v_untracked);

        let null_shape = m.consts.push(Const::Null);
        let (_, v_seed) = emit_val(&mut m, bid, Op::AllocObject { shape: null_shape });
        let (_, v_seed2) = emit_val(&mut m, bid, Op::AllocObject { shape: null_shape });
        let v_undef = emit_const(&mut m, bid, Const::Undefined);
        let (_, v_res_exact) = emit_val(&mut m, bid, Op::AllocObject { shape: null_shape });
        let (_, v_res_untracked) = emit_val(&mut m, bid, Op::AllocObject { shape: null_shape });
        let (_, v_res_nullish) = emit_val(&mut m, bid, Op::AllocObject { shape: null_shape });
        let (_, v_res_standalone) = emit_val(&mut m, bid, Op::AllocObject { shape: null_shape });
        let (_, v_res_mapped_plus_unmapped) =
            emit_val(&mut m, bid, Op::AllocObject { shape: null_shape });
        let (_, v_res_combined_standalone) =
            emit_val(&mut m, bid, Op::AllocObject { shape: null_shape });
        emit_void(&mut m, bid, Op::Return { value: None });

        let roots = ValueRoots::build(&m, CarrierPolicy::MOVS);
        let mut builder: SlotFlowBuilder<May<u32>> = SlotFlowBuilder::new();
        builder.seed_base_value(v_seed, May::singleton(77));
        builder.seed_base_value(v_seed2, May::singleton(88));

        // Slot 0 (`P0-2`): unmapped `PutLexVar` (`eids = &[]`) in record `cid` + mapped
        // `GetLexVar` (`eids = &[100]`) where `Env(100, 0)` itself has NO mapped store:
        // candidate `[77]` is preserved via `UnmappedRecordPut`, while `RequireEnvStored`
        // widens coverage to `Open(ESCAPED)` so `exact_value` is `None`.
        builder.add_lex_put_eids(&m, &roots, cid, LexEnvKind::Plain, 0, v_seed, &[]);
        builder.add_lex_get_eids(cid, LexEnvKind::Plain, 0, false, v_res_exact, &[100]);

        // Slot 1: unmapped untracked `PutLexVar` (`eids = &[]`) + mapped `GetLexVar` (`eids = &[100]`).
        builder.add_lex_put_eids(&m, &roots, cid, LexEnvKind::Plain, 1, v_untracked, &[]);
        builder.add_lex_get_eids(cid, LexEnvKind::Plain, 1, false, v_res_untracked, &[100]);

        // Slot 2: unmapped nullish-only `PutLexVar` (`eids = &[]`) + mapped `GetLexVar` (`eids = &[100]`).
        builder.add_lex_put_eids(&m, &roots, cid, LexEnvKind::Plain, 2, v_undef, &[]);
        builder.add_lex_get_eids(cid, LexEnvKind::Plain, 2, false, v_res_nullish, &[100]);

        // Slot 3: standalone `mark_unmapped_record_put` (without `add_lex_put_eids`)
        // + mapped `GetLexVar` (`eids = &[100]`).
        builder.mark_unmapped_record_put(cid, LexEnvKind::Plain, 3);
        builder.add_lex_get_eids(cid, LexEnvKind::Plain, 3, false, v_res_standalone, &[100]);

        // Slot 4: `Env(100, 4)` HAS a mapped store (`77`) AND an unmapped tracked store (`88`)
        // -> `known == [77, 88]` and stays `Closed` (`!has_escaped()`).
        builder.add_lex_put_eids(&m, &roots, cid, LexEnvKind::Plain, 4, v_seed, &[100]);
        builder.add_lex_put_eids(&m, &roots, cid, LexEnvKind::Plain, 4, v_seed2, &[]);
        builder.add_lex_get_eids(
            cid,
            LexEnvKind::Plain,
            4,
            false,
            v_res_mapped_plus_unmapped,
            &[100],
        );

        // Slot 5 (`P2-1`): `Env(100, 5)` HAS a mapped store (`77`) AND `add_lex_put_eids(..., &[])` (`88`)
        // COMBINED WITH standalone `mark_unmapped_record_put` on the same `(cid, Plain, 5)`
        // -> `known == [77, 88]` AND `has_escaped() == true`.
        builder.add_lex_put_eids(&m, &roots, cid, LexEnvKind::Plain, 5, v_seed, &[100]);
        builder.add_lex_put_eids(&m, &roots, cid, LexEnvKind::Plain, 5, v_seed2, &[]);
        builder.mark_unmapped_record_put(cid, LexEnvKind::Plain, 5);
        builder.add_lex_get_eids(
            cid,
            LexEnvKind::Plain,
            5,
            false,
            v_res_combined_standalone,
            &[100],
        );

        let domain: MayDomain<u32> = MayDomain::closed_world(4);
        let flow = builder.solve(&m, &roots, &domain);

        // Slot 0 preserves `known == [77]` while requiring `Env(100, 0)` to be stored for `exact_value`.
        let slot0_fact = flow.value(v_res_exact).expect("slot 0 fact");
        assert_eq!(slot0_fact.known.as_slice(), &[77]);
        assert!(slot0_fact.has_escaped());
        assert_eq!(flow.exact_value(&roots, v_res_exact), None);

        // Slot 1 widens via `open_untracked` on `UnmappedRecordPut -> Value(v_res_untracked)`.
        assert_eq!(flow.exact_value(&roots, v_res_untracked), None);
        assert!(
            flow.value(v_res_untracked)
                .expect("slot 1 fact")
                .has_escaped()
        );

        // Slot 2 wrote only `undefined`, so `RequireEnvStored` fires `open_unstored`.
        assert_eq!(flow.exact_value(&roots, v_res_nullish), None);
        assert!(
            flow.value(v_res_nullish)
                .expect("slot 2 fact")
                .has_escaped()
        );

        // Slot 3 standalone `mark_unmapped_record_put` seeds `open_unstored` onto `UnmappedRecordPut`.
        assert_eq!(flow.exact_value(&roots, v_res_standalone), None);
        assert!(
            flow.value(v_res_standalone)
                .expect("slot 3 fact")
                .has_escaped()
        );

        // Slot 4 stays `Closed` with `[77, 88]` when `Env(100, 4)` itself is stored.
        let slot4_fact = flow.value(v_res_mapped_plus_unmapped).expect("slot 4 fact");
        assert_eq!(slot4_fact.known.as_slice(), &[77, 88]);
        assert!(slot4_fact.is_closed());

        // Slot 5 (`P2-1`) widens to `Open(ESCAPED)` while preserving `[77, 88]` when combined
        // with standalone `mark_unmapped_record_put`.
        let slot5_fact = flow.value(v_res_combined_standalone).expect("slot 5 fact");
        assert_eq!(slot5_fact.known.as_slice(), &[77, 88]);
        assert!(slot5_fact.has_escaped());
    }

    #[test]
    fn intermediate_poisoned_carrier_over_nullish_root_and_seed_history_gating() {
        let mut m = Module::new();
        let cid = push_class(
            &mut m,
            "Lpkg/poison_chain;",
            "pkg/poison_chain",
            ClassRole::ModuleRecord,
        );
        let (_fid, bid) = push_func(&mut m, cid, "func_main_0");

        let v0_undef = emit_const(&mut m, bid, Const::Undefined);
        let (_, v1_poisoned) = emit_val(&mut m, bid, Op::Mov { src: v0_undef });
        let (_, v2_peeled_only) = emit_val(&mut m, bid, Op::Mov { src: v1_poisoned });
        let (_, v2_tracked_copy) = emit_val(&mut m, bid, Op::Mov { src: v1_poisoned });
        emit_void(&mut m, bid, Op::Return { value: None });

        let roots = ValueRoots::build(&m, CarrierPolicy::MOVS);
        assert!(roots.is_nullish(&m, v2_peeled_only));
        assert!(roots.is_nullish(&m, v2_tracked_copy));

        let mut builder: SlotFlowBuilder<May<u32>> = SlotFlowBuilder::new();
        builder.poison_duplicate_value(v1_poisoned, May::open(OpenFlags::ESCAPED));
        builder.add_copy(v1_poisoned, v2_tracked_copy);
        builder.add_value_flow(v2_peeled_only, SlotKey::Custom(10));
        builder.add_value_flow(v2_tracked_copy, SlotKey::Custom(11));

        let domain: MayDomain<u32> = MayDomain::closed_world(4);
        let flow = builder.solve_with_hook(&m, &roots, &domain, |key, rt| {
            if key == SlotKey::Custom(10) {
                let _ = rt.join_into(SlotKey::Custom(12), &May::open(OpenFlags::EXTERNAL));
            }
        });

        // `P2-2`: intermediate poisoned `v1 = Mov(Undefined)` is never masked by `roots.is_nullish(v2)`.
        assert!(
            flow.get(SlotKey::Custom(10))
                .expect("peeled-only flow")
                .has_escaped()
        );
        assert!(
            flow.get(SlotKey::Custom(11))
                .expect("tracked-copy flow")
                .has_escaped()
        );
        assert!(
            flow.get(SlotKey::Custom(12))
                .expect("hook open flow")
                .has_external()
        );

        // `P1-2b`: open-flag-only seeds (`May::open(...)`) do not allocate/push into `seed_history`.
        assert!(flow.seed_history.is_empty());
    }

    #[test]
    fn nullish_unstored_flags_distinguish_internal_unstored_slots_from_ambient_and_external_loads()
    {
        let mut m = Module::new();
        let cid = push_class(
            &mut m,
            "Lpkg/nullish_unstored;",
            "pkg/nullish_unstored",
            ClassRole::ModuleRecord,
        );
        let s_rec = m.sym.intern("pkg/nullish_unstored");
        let s_ext_spec = m.sym.intern("@ext/unmodeled_host_pkg");
        let s_ext_sym = m.sym.intern("hostObj");
        let s_ambient_glob = m.sym.intern("ambientGlobalHostObj");
        m.add_module_record(ModuleRecord {
            name: s_rec,
            owner_class: Some(cid),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: vec![ImportDecl::Regular {
                    module_request: s_ext_spec,
                    import_name: s_ext_sym,
                    local_name: s_ext_sym,
                }],
                exports: Vec::new(),
                module_requests: vec![ModuleRequest {
                    specifier: s_ext_spec,
                    lazy: false,
                }],
            }),
        });
        m.classes[cid.index()].module_record = Some(ModuleRecordId::new(0));

        let (fid, bid) = push_func(&mut m, cid, "func_main_0");
        let v_dyn_env = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(0),
            ty: Ty::Any,
        });
        m.functions[fid.index()].params.push(v_dyn_env);

        let null_shape = m.consts.push(Const::Null);
        let (_, v_seed) = emit_val(&mut m, bid, Op::AllocObject { shape: null_shape });
        let (_, v_lex_mapped_from_unmapped_put) =
            emit_val(&mut m, bid, Op::AllocObject { shape: null_shape });
        let (_, v_lex_dyn_env) = emit_val(
            &mut m,
            bid,
            Op::GetLexVar {
                env: EnvBase::Value(v_dyn_env),
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let (_, v_ext_mod_unresolved) = emit_val(
            &mut m,
            bid,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::External,
            },
        );
        let (_, v_ext_mod_missing_idx) = emit_val(
            &mut m,
            bid,
            Op::LoadModuleVar {
                index: 99,
                kind: ModuleVarKind::External,
            },
        );
        let (_, v_local_mod_unstored) = emit_val(
            &mut m,
            bid,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::Local,
            },
        );
        let (_, v_export_slots_ext) = emit_val(&mut m, bid, Op::AllocObject { shape: null_shape });
        let (_, v_export_slots_internal_empty) =
            emit_val(&mut m, bid, Op::AllocObject { shape: null_shape });
        let (_, v_unwritten_global) = emit_val(
            &mut m,
            bid,
            Op::TryGetGlobal {
                name: s_ambient_glob,
                default: None,
            },
        );
        emit_void(&mut m, bid, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let lex_env = StaticLexEnvIndex::build(&m, &links);
        let roots = ValueRoots::build(&m, CarrierPolicy::MOVS);

        let mut builder: SlotFlowBuilder<May<u32>> = SlotFlowBuilder::new();
        builder.seed_base_value(v_seed, May::singleton(505));

        // 1. Unmapped `PutLexVar(..., v_seed, &[])` + mapped `GetLexVar(..., &[700])` where
        //    `Env(700, 0)` has no mapped store: under `with_unstored_flags(NULLISH)`, preserves
        //    `known == [505]`, sets `has_nullish()`, does NOT set `has_escaped()`, and still
        //    keeps `exact_value == None` (Neon `P0-2`).
        builder.add_lex_put_eids(&m, &roots, cid, LexEnvKind::Plain, 0, v_seed, &[]);
        builder.add_lex_get_eids(
            cid,
            LexEnvKind::Plain,
            0,
            false,
            v_lex_mapped_from_unmapped_put,
            &[700],
        );

        // 2. Wire standard instructions (`GetLexVar` with `EnvBase::Value(v_dyn_env)` & `eids = &[]`,
        //    unresolved external `LoadModuleVar`, unstored local `LoadModuleVar`, unwritten `TryGetGlobal`).
        for &iid in &m.blocks[bid.index()].insts {
            let inst = &m.insts[iid.index()];
            let _ = builder.add_standard_inst(&m, &links, &lex_env, &roots, cid, iid, inst, true);
        }

        // 3. Namespace property export loads: external unresolved vs. closed internal missing slot.
        builder.add_export_slots_load(&[], true, v_export_slots_ext);
        builder.add_export_slots_load(&[], false, v_export_slots_internal_empty);

        let domain: MayDomain<u32> =
            MayDomain::closed_world(2).with_unstored_flags(OpenFlags::NULLISH);
        assert_eq!(
            MayDomain::<u32>::closed_world(2).unstored_flags,
            OpenFlags::ESCAPED
        );
        let flow = builder.solve(&m, &roots, &domain);

        let mapped_fact = flow
            .value(v_lex_mapped_from_unmapped_put)
            .expect("mapped lex get with unmapped put");
        assert_eq!(mapped_fact.known.as_slice(), &[505]);
        assert!(mapped_fact.has_nullish());
        assert!(!mapped_fact.has_escaped());
        assert_eq!(
            flow.exact_value(&roots, v_lex_mapped_from_unmapped_put),
            None
        );

        // Dynamic `EnvBase::Value` (`env_is_value = true`, `eids = &[]`) STILL widens `ESCAPED`.
        let dyn_env_fact = flow.value(v_lex_dyn_env).expect("dynamic env lex get");
        assert_eq!(dyn_env_fact.known.as_slice(), &[505]);
        assert!(dyn_env_fact.has_escaped());
        assert_eq!(flow.exact_value(&roots, v_lex_dyn_env), None);

        // Unresolved external `LoadModuleVar` (both `Some(unresolved)` and `None`) STILL widens `ESCAPED | EXTERNAL`.
        let ext_mod_fact = flow
            .value(v_ext_mod_unresolved)
            .expect("unresolved external module load");
        assert!(ext_mod_fact.has_escaped());
        assert!(ext_mod_fact.has_external());
        let ext_missing_fact = flow
            .value(v_ext_mod_missing_idx)
            .expect("unmapped external module load index");
        assert!(ext_missing_fact.has_escaped());
        assert!(ext_missing_fact.has_external());

        // Unstored local `LoadModuleVar` is internal, so it widens `NULLISH` without `ESCAPED`.
        let local_mod_fact = flow
            .value(v_local_mod_unstored)
            .expect("unstored local module load");
        assert!(local_mod_fact.has_nullish());
        assert!(!local_mod_fact.has_escaped());

        // `add_export_slots_load` separates `ext_unresolved == true` (`ESCAPED | EXTERNAL`)
        // from `!ext_unresolved && slots.is_empty()` (`NULLISH`).
        let exp_ext_fact = flow
            .value(v_export_slots_ext)
            .expect("unresolved external export slots load");
        assert!(exp_ext_fact.has_escaped());
        assert!(exp_ext_fact.has_external());
        let exp_int_fact = flow
            .value(v_export_slots_internal_empty)
            .expect("closed internal empty export slots load");
        assert!(exp_int_fact.has_nullish());
        assert!(!exp_int_fact.has_escaped());

        // Unwritten `TryGetGlobal` STILL widens `ESCAPED` (ambient `globalThis` binding).
        let glob_fact = flow.value(v_unwritten_global).expect("unwritten global");
        assert!(glob_fact.has_escaped());
        assert!(!glob_fact.has_nullish());
        assert_eq!(flow.exact_value(&roots, v_unwritten_global), None);
    }

    #[test]
    fn deep_2048_hop_poisoned_mov_chain_solves_in_linear_graph_size_and_delivers_poison() {
        const HOPS: usize = 2_048;
        const MID_ESCAPED: usize = 1_024;
        const MID_EXTERNAL: usize = 1_536;

        let mut m = Module::new();
        let cid = push_class(
            &mut m,
            "Lpkg/deep_poison_2048;",
            "pkg/deep_poison_2048",
            ClassRole::ModuleRecord,
        );
        let (_fid, bid) = push_func(&mut m, cid, "func_main_0");

        let null_shape = m.consts.push(Const::Null);
        let (_, v_root) = emit_val(&mut m, bid, Op::AllocObject { shape: null_shape });
        let mut chain = Vec::with_capacity(HOPS);
        let mut prev = v_root;
        for _ in 0..HOPS {
            let (_, v_next) = emit_val(&mut m, bid, Op::Mov { src: prev });
            chain.push(v_next);
            prev = v_next;
        }

        // Also include a malformed 2-node cyclic carrier chain (`v_cyc_a <-> v_cyc_b`) with a
        // downstream tail `v_cyc_tail -> v_cyc_a`, plus an out-of-bounds poisoned operand.
        let iid_cyc_a = InstId::new(m.insts.len() as u32);
        let v_cyc_a = ValueId::new(m.values.len() as u32);
        let iid_cyc_b = InstId::new(m.insts.len() as u32 + 1);
        let v_cyc_b = ValueId::new(m.values.len() as u32 + 1);
        m.values.push(Value {
            def: ValueDef::Inst(iid_cyc_a),
            ty: Ty::Any,
        });
        m.values.push(Value {
            def: ValueDef::Inst(iid_cyc_b),
            ty: Ty::Any,
        });
        m.insts.push(Inst {
            op: Op::Mov { src: v_cyc_b },
            result: Some(v_cyc_a),
            block: bid,
            loc: None,
        });
        m.insts.push(Inst {
            op: Op::Mov { src: v_cyc_a },
            result: Some(v_cyc_b),
            block: bid,
            loc: None,
        });
        m.blocks[bid.index()].insts.push(iid_cyc_a);
        m.blocks[bid.index()].insts.push(iid_cyc_b);
        let (_, v_cyc_tail) = emit_val(&mut m, bid, Op::Mov { src: v_cyc_a });

        let v_oob = ValueId::new(m.values.len() as u32 + 500);
        let (_, v_from_oob) = emit_val(&mut m, bid, Op::Mov { src: v_oob });
        emit_void(&mut m, bid, Op::Return { value: None });

        let roots = ValueRoots::build(&m, CarrierPolicy::MOVS);
        let mut builder: SlotFlowBuilder<May<u32>> = SlotFlowBuilder::new();
        builder.seed_base_value(v_root, May::singleton(7));
        builder.poison_duplicate_value(chain[MID_ESCAPED], May::open(OpenFlags::ESCAPED));
        builder.poison_duplicate_value(chain[MID_EXTERNAL], May::open(OpenFlags::EXTERNAL));
        builder.poison_duplicate_value(v_cyc_a, May::singleton(11));
        builder.poison_duplicate_value(v_cyc_b, May::open(OpenFlags::ESCAPED));
        builder.poison_duplicate_value(v_oob, May::open(OpenFlags::EXTERNAL));

        for (i, &v_hop) in chain.iter().enumerate() {
            builder.add_value_flow(v_hop, SlotKey::Custom(i as u32));
        }
        builder.add_value_flow(v_cyc_tail, SlotKey::Custom(10_000));
        builder.add_value_flow(v_cyc_b, SlotKey::Custom(10_001));
        builder.add_value_flow(v_oob, SlotKey::Custom(10_002));
        builder.add_value_flow(v_from_oob, SlotKey::Custom(10_003));

        let domain: MayDomain<u32> = MayDomain::closed_world(4);
        let flow = builder.solve(&m, &roots, &domain);

        // Graph edge count stays strictly O(HOPS) linear (`<= 3 * HOPS + 16`), never O(HOPS^2).
        let total_edges: usize = flow.adj.iter().map(Vec::len).sum();
        assert!(
            total_edges <= 3 * HOPS + 16,
            "expected linear edge count, got {total_edges}"
        );

        for i in 0..HOPS {
            let fact = flow
                .get(SlotKey::Custom(i as u32))
                .expect("solved hop fact");
            let expected_known: &[u32] = if i == MID_ESCAPED || i == MID_EXTERNAL {
                &[]
            } else {
                &[7]
            };
            assert_eq!(
                fact.known.as_slice(),
                expected_known,
                "hop {i} known candidates"
            );
            if i < MID_ESCAPED {
                assert!(fact.is_closed(), "hop {i} before poison must remain closed");
                assert_eq!(fact.exact_copied(), Some(7));
            } else if i < MID_EXTERNAL {
                assert!(fact.has_escaped(), "hop {i} must receive ESCAPED poison");
                assert!(
                    !fact.has_external(),
                    "hop {i} must not receive downstream EXTERNAL poison"
                );
                assert_eq!(fact.exact_copied(), None);
            } else {
                assert!(
                    fact.has_escaped(),
                    "hop {i} must transitively receive upstream ESCAPED poison"
                );
                assert!(
                    fact.has_external(),
                    "hop {i} must receive downstream EXTERNAL poison"
                );
                assert_eq!(fact.exact_copied(), None);
            }
        }

        // Malformed cycle joins both cycle poisons (`11` and `ESCAPED`) deterministically.
        for key in [SlotKey::Custom(10_000), SlotKey::Custom(10_001)] {
            let cyc_fact = flow.get(key).expect("cyclic poison fact");
            assert_eq!(cyc_fact.known.as_slice(), &[11]);
            assert!(cyc_fact.has_escaped());
            assert_eq!(cyc_fact.exact_copied(), None);
        }

        // Out-of-bounds poisoned `ValueId` delivers poison both directly and through an in-bounds `Mov`.
        assert!(
            flow.get(SlotKey::Custom(10_002))
                .expect("direct oob poison")
                .has_external()
        );
        assert!(
            flow.get(SlotKey::Custom(10_003))
                .expect("mov from oob poison")
                .has_external()
        );
    }
}
