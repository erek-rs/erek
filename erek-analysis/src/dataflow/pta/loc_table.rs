//! Dense first-touch `ObjLocId(u32)` arena and compact `Ord`-exact [`SlotBuckets`]
//! replacing `15` separate `ObjLoc`-keyed `BTreeMap` / `DetHashMap` / `DetHashSet`
//! tables on [`super::solver::Pta`] (`N20`).

use std::collections::BTreeSet;

use erek_ir::collections::{DetHashSet, det_hash};
use erek_ir::{FuncId, InstId, Sym};
use hashbrown::HashTable;

use crate::callgraph::reactive::ChannelDomain;

use super::{Obj, ObjLoc, PackedCtx, Slot};

const SLOT_HAS_INDEX: u8 = 1 << 0;
const SLOT_HAS_DYNAMIC: u8 = 1 << 1;
const SLOT_HAS_REACTIVE_CELL_VAL: u8 = 1 << 2;
/// Maximum distinct elements stored in the inline sorted `Vec` tier before
/// upgrading to `Box<BTreeSet<T>>` (`O(log N)` high-degree inserts).
const SMALL_SLOT_CAP: usize = 32;
/// Maximum distinct accessor `FuncId`s scanned linearly per location before
/// promoting `(ObjLocId, FuncId)` membership checks to `O(1)` [`DetHashSet`].
const SMALL_ACCESSOR_FUNC_CAP: usize = 8;

/// Adaptive two-tier ordered set (`Small(Vec<T>)` for `<= 32` distinct keys,
/// upgrading to `Large(Box<BTreeSet<T>>)` on the `33`rd distinct key) yielding
/// strictly ascending `Ord` iteration across both tiers (`N20`).
#[derive(Clone, Debug)]
enum OrderedTierSet<T> {
    Small(Vec<T>),
    #[expect(
        clippy::box_collection,
        reason = "keeps Small(Vec<T>) inline footprint compact on 99.9% of objects"
    )]
    Large(Box<BTreeSet<T>>),
}

impl<T> Default for OrderedTierSet<T> {
    #[inline]
    fn default() -> Self {
        Self::Small(Vec::new())
    }
}

impl<T: Ord + Copy> OrderedTierSet<T> {
    fn insert(&mut self, item: T) -> bool {
        match self {
            Self::Small(vec) => match vec.binary_search(&item) {
                Ok(_) => false,
                Err(pos) => {
                    if vec.len() < SMALL_SLOT_CAP {
                        vec.insert(pos, item);
                    } else {
                        let mut tree: BTreeSet<T> = vec.drain(..).collect();
                        tree.insert(item);
                        *self = Self::Large(Box::new(tree));
                    }
                    true
                }
            },
            Self::Large(tree) => tree.insert(item),
        }
    }

    #[inline]
    fn contains(&self, item: &T) -> bool {
        match self {
            Self::Small(vec) => vec.binary_search(item).is_ok(),
            Self::Large(tree) => tree.contains(item),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Small(vec) => vec.len(),
            Self::Large(tree) => tree.len(),
        }
    }

    #[inline]
    fn iter(&self) -> OrderedTierIter<'_, T> {
        match self {
            Self::Small(vec) => OrderedTierIter::Small(vec.iter()),
            Self::Large(tree) => OrderedTierIter::Large(tree.iter()),
        }
    }

    #[cfg(test)]
    const fn is_large(&self) -> bool {
        matches!(self, Self::Large(_))
    }
}

pub(super) enum OrderedTierIter<'a, T> {
    Small(std::slice::Iter<'a, T>),
    Large(std::collections::btree_set::Iter<'a, T>),
}

impl<T: Copy> Iterator for OrderedTierIter<'_, T> {
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Small(it) => it.next().copied(),
            Self::Large(it) => it.next().copied(),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::Small(it) => it.size_hint(),
            Self::Large(it) => it.size_hint(),
        }
    }
}

/// Compact per-object field bucket set replacing `BTreeSet<Slot>`.
///
/// Stores adaptive two-tier ordered `Named(Sym)` symbols (`<= 32` sorted `Vec`,
/// `> 32` `Box<BTreeSet>`), bitflags for `Index` / `Dynamic` /
/// `ReactiveCellVal`, and adaptive two-tier ordered `Private((PackedCtx, u16))`
/// entries (`0` heap bytes when empty), while iterating in the **exact**
/// derived `Ord` order of [`Slot`]:
/// `Named(Sym)` ascending -> `Index` -> `Dynamic` -> `Private(..)` ascending -> `ReactiveCellVal`.
#[derive(Clone, Debug, Default)]
pub(super) struct SlotBuckets {
    named: OrderedTierSet<Sym>,
    flags: u8,
    private: OrderedTierSet<(PackedCtx, u16)>,
}

impl SlotBuckets {
    /// Insert `slot`, returning `true` iff newly added.
    pub(super) fn insert(&mut self, slot: Slot) -> bool {
        match slot {
            Slot::Named(sym) => self.named.insert(sym),
            Slot::Index => {
                let prev = self.flags & SLOT_HAS_INDEX;
                self.flags |= SLOT_HAS_INDEX;
                prev == 0
            }
            Slot::Dynamic => {
                let prev = self.flags & SLOT_HAS_DYNAMIC;
                self.flags |= SLOT_HAS_DYNAMIC;
                prev == 0
            }
            Slot::Private(priv_key) => self.private.insert(priv_key),
            Slot::ReactiveCellVal => {
                let prev = self.flags & SLOT_HAS_REACTIVE_CELL_VAL;
                self.flags |= SLOT_HAS_REACTIVE_CELL_VAL;
                prev == 0
            }
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn contains(&self, slot: Slot) -> bool {
        match slot {
            Slot::Named(sym) => self.has_named(sym),
            Slot::Index => self.has_index(),
            Slot::Dynamic => self.has_dynamic(),
            Slot::Private(priv_key) => self.private.contains(&priv_key),
            Slot::ReactiveCellVal => self.has_reactive_cell_val(),
        }
    }

    #[inline]
    pub(super) fn has_named(&self, sym: Sym) -> bool {
        self.named.contains(&sym)
    }

    #[inline]
    pub(super) const fn has_index(&self) -> bool {
        (self.flags & SLOT_HAS_INDEX) != 0
    }

    #[inline]
    pub(super) const fn has_dynamic(&self) -> bool {
        (self.flags & SLOT_HAS_DYNAMIC) != 0
    }

    #[inline]
    pub(super) const fn has_reactive_cell_val(&self) -> bool {
        (self.flags & SLOT_HAS_REACTIVE_CELL_VAL) != 0
    }

    #[inline]
    pub(super) fn iter_named(&self) -> OrderedTierIter<'_, Sym> {
        self.named.iter()
    }

    /// Zero-allocation iterator over public slots (`!Private && !ReactiveCellVal`)
    /// in exact `Slot::Ord` order (`Named(Sym)` ascending -> `Index` -> `Dynamic`).
    #[inline]
    pub(super) fn iter_public(&self) -> PublicSlotIter<'_> {
        PublicSlotIter {
            named: self.named.iter(),
            flags: self.flags,
            phase: 0,
        }
    }

    /// Zero-allocation iterator over non-private slots (`!Private`) in exact
    /// `Slot::Ord` order (`Named(Sym)` ascending -> `Index` -> `Dynamic` -> `ReactiveCellVal`).
    #[inline]
    pub(super) fn iter_non_private(&self) -> NonPrivateSlotIter<'_> {
        NonPrivateSlotIter {
            named: self.named.iter(),
            flags: self.flags,
            phase: 0,
        }
    }

    /// Collect public slots (`!Private && !ReactiveCellVal`) in exact `Slot::Ord`
    /// order, optionally appending `Slot::ReactiveCellVal` when `append_reactive_cell`
    /// is `true` (`0` heap allocations when empty).
    pub(super) fn collect_public_with_wrapper(&self, append_reactive_cell: bool) -> Vec<Slot> {
        let extra = usize::from(self.has_index())
            + usize::from(self.has_dynamic())
            + usize::from(append_reactive_cell);
        let cap = self.named.len() + extra;
        if cap == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(cap);
        out.extend(self.iter_public());
        if append_reactive_cell {
            out.push(Slot::ReactiveCellVal);
        }
        out
    }

    /// Collect non-private slots (`!Private`) in exact `Slot::Ord` order, optionally
    /// appending `Slot::ReactiveCellVal` when `append_reactive_cell` is `true`
    /// (`0` heap allocations when empty).
    pub(super) fn collect_non_private_with_wrapper(&self, append_reactive_cell: bool) -> Vec<Slot> {
        let extra = usize::from(self.has_index())
            + usize::from(self.has_dynamic())
            + usize::from(self.has_reactive_cell_val())
            + usize::from(append_reactive_cell);
        let cap = self.named.len() + extra;
        if cap == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(cap);
        out.extend(self.iter_non_private());
        if append_reactive_cell {
            out.push(Slot::ReactiveCellVal);
        }
        out
    }

    #[cfg(test)]
    pub(super) fn iter_all(&self) -> Vec<Slot> {
        let mut out = Vec::with_capacity(
            self.named.len()
                + self.private.len()
                + usize::from(self.has_index())
                + usize::from(self.has_dynamic())
                + usize::from(self.has_reactive_cell_val()),
        );
        for sym in self.named.iter() {
            out.push(Slot::Named(sym));
        }
        if self.has_index() {
            out.push(Slot::Index);
        }
        if self.has_dynamic() {
            out.push(Slot::Dynamic);
        }
        for p in self.private.iter() {
            out.push(Slot::Private(p));
        }
        if self.has_reactive_cell_val() {
            out.push(Slot::ReactiveCellVal);
        }
        out
    }
}

pub(super) struct PublicSlotIter<'a> {
    named: OrderedTierIter<'a, Sym>,
    flags: u8,
    phase: u8,
}

impl Iterator for PublicSlotIter<'_> {
    type Item = Slot;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.phase == 0 {
            if let Some(sym) = self.named.next() {
                return Some(Slot::Named(sym));
            }
            self.phase = 1;
        }
        if self.phase == 1 {
            self.phase = 2;
            if (self.flags & SLOT_HAS_INDEX) != 0 {
                return Some(Slot::Index);
            }
        }
        if self.phase == 2 {
            self.phase = 3;
            if (self.flags & SLOT_HAS_DYNAMIC) != 0 {
                return Some(Slot::Dynamic);
            }
        }
        None
    }
}

pub(super) struct NonPrivateSlotIter<'a> {
    named: OrderedTierIter<'a, Sym>,
    flags: u8,
    phase: u8,
}

impl Iterator for NonPrivateSlotIter<'_> {
    type Item = Slot;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.phase == 0 {
            if let Some(sym) = self.named.next() {
                return Some(Slot::Named(sym));
            }
            self.phase = 1;
        }
        if self.phase == 1 {
            self.phase = 2;
            if (self.flags & SLOT_HAS_INDEX) != 0 {
                return Some(Slot::Index);
            }
        }
        if self.phase == 2 {
            self.phase = 3;
            if (self.flags & SLOT_HAS_DYNAMIC) != 0 {
                return Some(Slot::Dynamic);
            }
        }
        if self.phase == 3 {
            self.phase = 4;
            if (self.flags & SLOT_HAS_REACTIVE_CELL_VAL) != 0 {
                return Some(Slot::ReactiveCellVal);
            }
        }
        None
    }
}

/// Dense first-touch object-location identifier (`N20`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct ObjLocId(pub(super) u32);

impl ObjLocId {
    #[inline(always)]
    pub(super) const fn index(self) -> usize {
        self.0 as usize
    }
}

const LOC_TAINTED: u8 = 1 << 0;
const LOC_COPIED: u8 = 1 << 1;
const LOC_ACTIVATION_ESCAPED: u8 = 1 << 2;
const LOC_WRAPPER: u8 = 1 << 3;

/// Consolidated per-`ObjLoc` solver state (`0` heap allocations for untouched fields).
pub(super) struct ObjLocEntry {
    pub(super) loc: ObjLoc,
    flags: u8,
    channel_handle: Option<ChannelDomain>,
    mega_membership: u64,
    pub(super) buckets: SlotBuckets,
    pub(super) own_written_slots: SlotBuckets,
    #[expect(
        clippy::box_collection,
        reason = "8-byte Option<Box<_>> saves 16 inline bytes per ObjLocEntry on cold dyn_loads"
    )]
    dyn_loads: Option<Box<BTreeSet<(u32, Obj)>>>,
    filter_this_wild_waiters: Vec<(u32, Obj)>,
    filter_this_index_waiters: Vec<(u32, Obj)>,
    accessor_funcs: Vec<FuncId>,
    accessor_props: Vec<Sym>,
    /// Strictly sorted & deduplicated `DefineClass` sites matching `BTreeSet<InstId>`.
    inst_classes: Vec<InstId>,
}

impl ObjLocEntry {
    fn new(loc: ObjLoc) -> Self {
        Self {
            loc,
            flags: 0,
            channel_handle: None,
            mega_membership: 0,
            buckets: SlotBuckets::default(),
            own_written_slots: SlotBuckets::default(),
            dyn_loads: None,
            filter_this_wild_waiters: Vec::new(),
            filter_this_index_waiters: Vec::new(),
            accessor_funcs: Vec::new(),
            accessor_props: Vec::new(),
            inst_classes: Vec::new(),
        }
    }

    #[inline]
    pub(super) const fn is_tainted(&self) -> bool {
        (self.flags & LOC_TAINTED) != 0
    }

    #[inline]
    pub(super) const fn is_copied(&self) -> bool {
        (self.flags & LOC_COPIED) != 0
    }

    #[inline]
    pub(super) const fn is_activation_escaped(&self) -> bool {
        (self.flags & LOC_ACTIVATION_ESCAPED) != 0
    }

    #[inline]
    pub(super) const fn is_wrapper(&self) -> bool {
        (self.flags & LOC_WRAPPER) != 0
    }
}

/// Dense `ObjLoc -> ObjLocId(u32)` interning table and hot per-location arena.
///
/// Read-only queries never allocate an [`ObjLocEntry`] for uninterned locations.
#[derive(Default)]
pub(super) struct ObjLocTable {
    table: HashTable<u32>,
    entries: Vec<ObjLocEntry>,
    tainted_ids: Vec<ObjLocId>,
    accessor_func_seen: DetHashSet<(u32, FuncId)>,
    has_any_mega: bool,
}

impl ObjLocTable {
    pub(super) fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub(super) fn lookup(&self, loc: ObjLoc) -> Option<ObjLocId> {
        let hash = det_hash(&loc);
        let entries = &self.entries;
        self.table
            .find(hash, |&idx| entries[idx as usize].loc == loc)
            .copied()
            .map(ObjLocId)
    }

    #[inline]
    pub(super) fn intern(&mut self, loc: ObjLoc) -> ObjLocId {
        let hash = det_hash(&loc);
        let entries = &self.entries;
        if let Some(&idx) = self
            .table
            .find(hash, |&idx| entries[idx as usize].loc == loc)
        {
            return ObjLocId(idx);
        }
        let id = self.entries.len() as u32;
        self.entries.push(ObjLocEntry::new(loc));
        let entries = &self.entries;
        self.table.insert_unique(hash, id, |&existing| {
            det_hash(&entries[existing as usize].loc)
        });
        ObjLocId(id)
    }

    #[inline]
    pub(super) fn get(&self, loc: ObjLoc) -> Option<&ObjLocEntry> {
        self.lookup(loc).map(|id| &self.entries[id.index()])
    }

    #[inline]
    pub(super) fn entry_mut(&mut self, loc: ObjLoc) -> &mut ObjLocEntry {
        let id = self.intern(loc);
        &mut self.entries[id.index()]
    }

    #[inline]
    pub(super) fn is_tainted(&self, loc: ObjLoc) -> bool {
        self.get(loc).is_some_and(ObjLocEntry::is_tainted)
    }

    #[inline]
    pub(super) fn mark_tainted(&mut self, loc: ObjLoc) -> bool {
        let id = self.intern(loc);
        let entry = &mut self.entries[id.index()];
        if entry.is_tainted() {
            false
        } else {
            entry.flags |= LOC_TAINTED;
            self.tainted_ids.push(id);
            true
        }
    }

    #[inline]
    pub(super) fn for_each_tainted(&self, mut f: impl FnMut(ObjLoc)) {
        for &id in &self.tainted_ids {
            f(self.entries[id.index()].loc);
        }
    }

    #[inline]
    pub(super) fn is_copied(&self, loc: ObjLoc) -> bool {
        self.get(loc).is_some_and(ObjLocEntry::is_copied)
    }

    #[inline]
    pub(super) fn mark_copied(&mut self, loc: ObjLoc) -> bool {
        let entry = self.entry_mut(loc);
        if entry.is_copied() {
            false
        } else {
            entry.flags |= LOC_COPIED;
            true
        }
    }

    #[inline]
    pub(super) fn is_activation_escaped(&self, loc: ObjLoc) -> bool {
        self.get(loc)
            .is_some_and(ObjLocEntry::is_activation_escaped)
    }

    #[inline]
    pub(super) fn mark_activation_escaped(&mut self, loc: ObjLoc) -> bool {
        let entry = self.entry_mut(loc);
        if entry.is_activation_escaped() {
            false
        } else {
            entry.flags |= LOC_ACTIVATION_ESCAPED;
            true
        }
    }

    #[inline]
    pub(super) fn is_wrapper(&self, loc: ObjLoc) -> bool {
        self.get(loc).is_some_and(ObjLocEntry::is_wrapper)
    }

    #[inline]
    pub(super) fn mark_wrapper(&mut self, loc: ObjLoc) {
        self.entry_mut(loc).flags |= LOC_WRAPPER;
    }

    #[inline]
    pub(super) fn channel_handle(&self, loc: ObjLoc) -> Option<ChannelDomain> {
        self.get(loc).and_then(|e| e.channel_handle)
    }

    #[inline]
    pub(super) fn set_channel_handle(&mut self, loc: ObjLoc, domain: ChannelDomain) {
        self.entry_mut(loc).channel_handle = Some(domain);
    }

    #[inline]
    pub(super) const fn has_any_mega_membership(&self) -> bool {
        self.has_any_mega
    }

    #[inline]
    pub(super) fn mega_membership(&self, loc: ObjLoc) -> Option<u64> {
        self.get(loc).map(|e| e.mega_membership).filter(|&m| m != 0)
    }

    #[inline]
    pub(super) fn or_mega_membership(&mut self, loc: ObjLoc, mask: u64) {
        if mask == 0 {
            return;
        }
        self.has_any_mega = true;
        self.entry_mut(loc).mega_membership |= mask;
    }

    #[inline]
    pub(super) fn buckets(&self, loc: ObjLoc) -> Option<&SlotBuckets> {
        self.get(loc).map(|e| &e.buckets)
    }

    #[inline]
    pub(super) fn insert_bucket(&mut self, loc: ObjLoc, slot: Slot) -> bool {
        self.entry_mut(loc).buckets.insert(slot)
    }

    #[inline]
    pub(super) fn own_written_slots(&self, loc: ObjLoc) -> Option<&SlotBuckets> {
        self.get(loc).map(|e| &e.own_written_slots)
    }

    #[inline]
    pub(super) fn insert_own_written_slot(&mut self, loc: ObjLoc, slot: Slot) -> bool {
        self.entry_mut(loc).own_written_slots.insert(slot)
    }

    #[inline]
    pub(super) fn insert_dyn_load(&mut self, loc: ObjLoc, item: (u32, Obj)) {
        self.entry_mut(loc)
            .dyn_loads
            .get_or_insert_with(|| Box::new(BTreeSet::new()))
            .insert(item);
    }

    #[inline]
    pub(super) fn dyn_loads(&self, loc: ObjLoc) -> Option<&BTreeSet<(u32, Obj)>> {
        self.get(loc).and_then(|e| e.dyn_loads.as_deref())
    }

    #[inline]
    pub(super) fn push_wild_waiter(&mut self, loc: ObjLoc, waiter: (u32, Obj)) {
        self.entry_mut(loc).filter_this_wild_waiters.push(waiter);
    }

    #[inline]
    pub(super) fn take_wild_waiters(&mut self, loc: ObjLoc) -> Vec<(u32, Obj)> {
        match self.lookup(loc) {
            Some(id) => std::mem::take(&mut self.entries[id.index()].filter_this_wild_waiters),
            None => Vec::new(),
        }
    }

    #[inline]
    pub(super) fn push_index_waiter(&mut self, loc: ObjLoc, waiter: (u32, Obj)) {
        self.entry_mut(loc).filter_this_index_waiters.push(waiter);
    }

    #[inline]
    pub(super) fn take_index_waiters(&mut self, loc: ObjLoc) -> Vec<(u32, Obj)> {
        match self.lookup(loc) {
            Some(id) => std::mem::take(&mut self.entries[id.index()].filter_this_index_waiters),
            None => Vec::new(),
        }
    }

    #[inline]
    pub(super) fn accessor_funcs(&self, loc: ObjLoc) -> &[FuncId] {
        self.get(loc).map_or(&[], |e| e.accessor_funcs.as_slice())
    }

    #[inline]
    pub(super) fn push_accessor_func(&mut self, loc: ObjLoc, fid: FuncId) {
        let id = self.intern(loc);
        let list = &mut self.entries[id.index()].accessor_funcs;
        if list.len() < SMALL_ACCESSOR_FUNC_CAP {
            if list.contains(&fid) {
                return;
            }
            list.push(fid);
            if list.len() == SMALL_ACCESSOR_FUNC_CAP {
                for &existing in list.iter() {
                    self.accessor_func_seen.insert((id.0, existing));
                }
            }
        } else if self.accessor_func_seen.insert((id.0, fid)) {
            list.push(fid);
        }
    }

    #[inline]
    pub(super) fn accessor_props(&self, loc: ObjLoc) -> &[Sym] {
        self.get(loc).map_or(&[], |e| e.accessor_props.as_slice())
    }

    #[inline]
    pub(super) fn push_accessor_prop(&mut self, loc: ObjLoc, prop: Sym) {
        self.entry_mut(loc).accessor_props.push(prop);
    }

    #[inline]
    pub(super) fn inst_classes(&self, loc: ObjLoc) -> &[InstId] {
        self.get(loc).map_or(&[], |e| e.inst_classes.as_slice())
    }

    #[inline]
    pub(super) fn insert_inst_classes(&mut self, loc: ObjLoc, sites: &[InstId]) -> bool {
        if sites.is_empty() {
            return false;
        }
        let list = &mut self.entry_mut(loc).inst_classes;
        let mut changed = false;
        for &s in sites {
            if let Err(pos) = list.binary_search(&s) {
                list.insert(pos, s);
                changed = true;
            }
        }
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_buckets_preserve_exact_derived_slot_ord_order() {
        let samples = [
            Slot::ReactiveCellVal,
            Slot::Private((PackedCtx(7), 2)),
            Slot::Dynamic,
            Slot::Named(Sym::new(19)),
            Slot::Index,
            Slot::Named(Sym::new(3)),
            Slot::Private((PackedCtx::NONE, 5)),
            Slot::Named(Sym::new(11)),
            Slot::Private((PackedCtx(7), 0)),
            Slot::Named(Sym::new(3)),
            Slot::Index,
        ];

        let mut btree = BTreeSet::new();
        let mut compact = SlotBuckets::default();
        for s in samples {
            assert_eq!(compact.insert(s), btree.insert(s));
            assert!(compact.contains(s));
        }

        let expected_all: Vec<Slot> = btree.iter().copied().collect();
        assert_eq!(compact.iter_all(), expected_all);

        let expected_public: Vec<Slot> = btree
            .iter()
            .copied()
            .filter(|s| !matches!(s, Slot::Private(_) | Slot::ReactiveCellVal))
            .collect();
        assert_eq!(compact.iter_public().collect::<Vec<_>>(), expected_public);
        assert_eq!(compact.collect_public_with_wrapper(false), expected_public);

        let expected_non_priv: Vec<Slot> = btree
            .iter()
            .copied()
            .filter(|s| !matches!(s, Slot::Private(_)))
            .collect();
        assert_eq!(
            compact.iter_non_private().collect::<Vec<_>>(),
            expected_non_priv
        );
        assert_eq!(
            compact.collect_non_private_with_wrapper(false),
            expected_non_priv
        );
    }

    #[test]
    fn obj_loc_table_readonly_queries_do_not_intern_entries() {
        let mut locs = ObjLocTable::new();
        let loc_a = ObjLoc::Site(InstId::new(10), PackedCtx::NONE);
        let loc_b = ObjLoc::ClassProto(InstId::new(10), PackedCtx::COLLAPSED);

        assert!(!locs.is_tainted(loc_a));
        assert!(!locs.is_copied(loc_a));
        assert!(!locs.is_wrapper(loc_a));
        assert_eq!(locs.mega_membership(loc_a), None);
        assert!(locs.buckets(loc_a).is_none());
        assert!(locs.take_wild_waiters(loc_a).is_empty());
        assert!(locs.lookup(loc_a).is_none());

        let id_a = locs.intern(loc_a);
        assert_eq!(id_a, ObjLocId(0));
        assert!(locs.mark_tainted(loc_b));
        assert!(!locs.mark_tainted(loc_b));
        assert_eq!(locs.lookup(loc_b), Some(ObjLocId(1)));
        assert!(locs.insert_inst_classes(loc_a, &[InstId::new(9), InstId::new(2), InstId::new(9)]));
        assert_eq!(locs.inst_classes(loc_a), &[InstId::new(2), InstId::new(9)]);
    }

    #[test]
    fn high_degree_2048_descending_named_and_64_private_slots_upgrade_and_match_slot_ord() {
        let mut locs = ObjLocTable::new();
        let loc = ObjLoc::Site(InstId::new(42), PackedCtx::NONE);
        let mut btree = BTreeSet::new();

        // Insert 32 descending `Named` + 32 descending `Private` slots: must stay in `Small(Vec)` tier!
        for raw in (2016..2048u32).rev() {
            let s = Slot::Named(Sym::new(raw));
            assert_eq!(locs.insert_bucket(loc, s), btree.insert(s));
        }
        for idx in (32..64u16).rev() {
            let s = Slot::Private((PackedCtx(u32::from(idx) + 1), idx));
            assert_eq!(locs.insert_bucket(loc, s), btree.insert(s));
        }
        {
            let b = locs.buckets(loc).expect("buckets");
            assert!(!b.named.is_large());
            assert!(!b.private.is_large());
        }

        // Insert non-named/non-private `Slot` variants + remaining descending `Named` (`2,048` total)
        // and descending `Private` (`64` total) slots, crossing `32 -> 33` into `Large(Box<BTreeSet>)`.
        for special in [
            Slot::ReactiveCellVal,
            Slot::Dynamic,
            Slot::Index,
            Slot::Dynamic,
            Slot::Index,
            Slot::ReactiveCellVal,
        ] {
            assert_eq!(locs.insert_bucket(loc, special), btree.insert(special));
        }
        for raw in (0..2016u32).rev() {
            let s = Slot::Named(Sym::new(raw));
            assert_eq!(locs.insert_bucket(loc, s), btree.insert(s));
            // Duplicate re-insert must report `false`.
            assert!(!locs.insert_bucket(loc, s));
        }
        for idx in (0..32u16).rev() {
            let s = Slot::Private((PackedCtx(u32::from(idx) + 1), idx));
            assert_eq!(locs.insert_bucket(loc, s), btree.insert(s));
            assert!(!locs.insert_bucket(loc, s));
        }

        let b = locs.buckets(loc).expect("buckets");
        assert!(b.named.is_large());
        assert!(b.private.is_large());
        for raw in [0u32, 31, 32, 33, 1024, 2047] {
            assert!(b.has_named(Sym::new(raw)));
            assert!(b.contains(Slot::Named(Sym::new(raw))));
        }
        assert!(!b.has_named(Sym::new(2048)));

        let expected_all: Vec<Slot> = btree.iter().copied().collect();
        assert_eq!(b.iter_all(), expected_all);

        let expected_public: Vec<Slot> = btree
            .iter()
            .copied()
            .filter(|s| !matches!(s, Slot::Private(_) | Slot::ReactiveCellVal))
            .collect();
        assert_eq!(b.iter_public().collect::<Vec<_>>(), expected_public);
        assert_eq!(b.collect_public_with_wrapper(false), expected_public);

        let expected_non_priv: Vec<Slot> = btree
            .iter()
            .copied()
            .filter(|s| !matches!(s, Slot::Private(_)))
            .collect();
        assert_eq!(b.iter_non_private().collect::<Vec<_>>(), expected_non_priv);
        assert_eq!(b.collect_non_private_with_wrapper(false), expected_non_priv);
    }

    #[test]
    fn attaching_256_getters_on_one_class_deduplicates_in_o1_and_preserves_order() {
        let mut locs = ObjLocTable::new();
        let proto_loc = ObjLoc::ClassProto(InstId::new(7), PackedCtx::NONE);
        let static_loc = ObjLoc::Site(InstId::new(7), PackedCtx::NONE);

        // `< 8` distinct accessor functions stay on the zero-hash inline path.
        for i in 0..7u32 {
            locs.push_accessor_func(proto_loc, FuncId::new(i));
            locs.push_accessor_func(proto_loc, FuncId::new(i));
        }
        assert!(locs.accessor_func_seen.is_empty());
        assert_eq!(locs.accessor_funcs(proto_loc).len(), 7);

        // 8th distinct accessor promotes `(loc_id, fid)` into `accessor_func_seen`,
        // and scaling to `256` getters + duplicate re-registrations preserves exact order.
        for i in 7..256u32 {
            locs.push_accessor_func(proto_loc, FuncId::new(i));
        }
        assert_eq!(locs.accessor_func_seen.len(), 256);
        for i in (0..256u32).rev() {
            locs.push_accessor_func(proto_loc, FuncId::new(i));
        }
        let expected: Vec<FuncId> = (0..256u32).map(FuncId::new).collect();
        assert_eq!(locs.accessor_funcs(proto_loc), expected.as_slice());

        // Distinct location IDs never collide in `(u32, FuncId)` deduplication.
        locs.push_accessor_func(static_loc, FuncId::new(42));
        assert_eq!(locs.accessor_funcs(static_loc), &[FuncId::new(42)]);
    }
}
