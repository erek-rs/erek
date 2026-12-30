//! Persistent hash-consed binary Patricia bit-tree over interned `u32` string IDs.
//!
//! Used by [`crate::names::DecompileIndex`], [`crate::names::ModuleDesugarSummary`],
//! [`crate::legalize::Legalizer`], and [`crate::folds`] so cross-constant string-set
//! unions share canonical subtrees in `O(1)` (`4` bytes per parent) rather than
//! cloning `N` strings into `N` parent sets (`Θ(N^2)`).

use std::collections::{BTreeSet, HashMap};

use crate::emit::prepared::{
    hashmap_heap_bytes, string_heap_bytes, vec_heap_bytes, vec_plain_heap_bytes,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum PatriciaNode {
    Leaf {
        chunk: u32,
        mask: u64,
    },
    Branch {
        prefix: u32,
        branching_bit: u32,
        left: u32,
        right: u32,
    },
}

#[inline]
fn highest_bit(diff: u32) -> u32 {
    1u32 << 31u32.saturating_sub(diff.leading_zeros())
}

#[inline]
fn mask_prefix(key: u32, branching_bit: u32) -> u32 {
    key & !(branching_bit.wrapping_shl(1).wrapping_sub(1))
}

enum UnionFrame {
    FinishOne {
        key_lo: u32,
        key_hi: u32,
        prefix: u32,
        branching_bit: u32,
        fixed_sibling: u32,
        merged_is_left: bool,
    },
    NextRight {
        key_lo: u32,
        key_hi: u32,
        prefix: u32,
        branching_bit: u32,
        r1: u32,
        r2: u32,
    },
    FinishTwo {
        key_lo: u32,
        key_hi: u32,
        prefix: u32,
        branching_bit: u32,
        left_res: u32,
    },
}

/// Arena-backed, zero-recursion, canonical hash-consed binary Patricia bit-tree
/// over deterministically interned `u32` identifier IDs (`0` = empty trie).
#[derive(Clone, Debug, Default)]
pub(crate) struct IdentSetDag {
    intern_map: HashMap<String, u32>,
    strings: Vec<String>,
    nodes: Vec<PatriciaNode>,
    node_dedup: HashMap<PatriciaNode, u32>,
    union_memo: HashMap<(u32, u32), u32>,
}

impl IdentSetDag {
    /// Construct an empty [`IdentSetDag`] with zero heap allocations.
    #[inline]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// True when no strings have been interned.
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.strings.is_empty()
    }

    /// Intern `s` in deterministic call order, returning its dense `u32` ID.
    pub(crate) fn intern(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.intern_map.get(s) {
            return id;
        }
        let id = self.strings.len() as u32;
        let owned = s.to_owned();
        self.strings.push(owned.clone());
        self.intern_map.insert(owned, id);
        id
    }

    /// Look up a previously interned string ID without mutating the arena.
    #[inline]
    pub(crate) fn lookup_id(&self, s: &str) -> Option<u32> {
        self.intern_map.get(s).copied()
    }

    #[inline]
    fn get_node(&self, trie: u32) -> Option<PatriciaNode> {
        let idx = trie.checked_sub(1)? as usize;
        self.nodes.get(idx).copied()
    }

    fn intern_node(&mut self, node: PatriciaNode) -> u32 {
        if let Some(&id) = self.node_dedup.get(&node) {
            return id;
        }
        let id = (self.nodes.len() as u32).saturating_add(1);
        self.nodes.push(node);
        self.node_dedup.insert(node, id);
        id
    }

    fn join_disjoint(&mut self, p1: u32, t1: u32, p2: u32, t2: u32) -> u32 {
        let m = highest_bit(p1 ^ p2);
        let prefix = mask_prefix(p1, m);
        let (left, right) = if (p1 & m) == 0 { (t1, t2) } else { (t2, t1) };
        self.intern_node(PatriciaNode::Branch {
            prefix,
            branching_bit: m,
            left,
            right,
        })
    }

    /// Return the canonical singleton trie `{name_id}`.
    #[inline]
    pub(crate) fn singleton(&mut self, name_id: u32) -> u32 {
        self.intern_node(PatriciaNode::Leaf {
            chunk: name_id >> 6,
            mask: 1u64 << (name_id & 63),
        })
    }

    /// Compute the canonical persistent union `root_a ∪ root_b` iteratively.
    pub(crate) fn union(&mut self, root_a: u32, root_b: u32) -> u32 {
        if root_a == 0 {
            return root_b;
        }
        if root_b == 0 || root_a == root_b {
            return root_a;
        }
        let mut frames: Vec<UnionFrame> = Vec::new();
        let mut pending: Option<(u32, u32)> = Some((root_a, root_b));
        let mut ret_val: u32 = 0;

        loop {
            if let Some((t1, t2)) = pending.take() {
                if t1 == 0 {
                    ret_val = t2;
                } else if t2 == 0 || t1 == t2 {
                    ret_val = t1;
                } else {
                    let (key_lo, key_hi) = if t1 <= t2 { (t1, t2) } else { (t2, t1) };
                    if let Some(&cached) = self.union_memo.get(&(key_lo, key_hi)) {
                        ret_val = cached;
                    } else {
                        match (self.get_node(t1), self.get_node(t2)) {
                            (None, _) => ret_val = t2,
                            (_, None) => ret_val = t1,
                            (
                                Some(PatriciaNode::Leaf {
                                    chunk: c1,
                                    mask: m1,
                                }),
                                Some(PatriciaNode::Leaf {
                                    chunk: c2,
                                    mask: m2,
                                }),
                            ) => {
                                let res = if c1 == c2 {
                                    self.intern_node(PatriciaNode::Leaf {
                                        chunk: c1,
                                        mask: m1 | m2,
                                    })
                                } else {
                                    self.join_disjoint(c1, t1, c2, t2)
                                };
                                self.union_memo.insert((key_lo, key_hi), res);
                                ret_val = res;
                            }
                            (
                                Some(PatriciaNode::Branch {
                                    prefix: p1,
                                    branching_bit: b1,
                                    left: l1,
                                    right: r1,
                                }),
                                Some(PatriciaNode::Leaf { chunk: c2, .. }),
                            ) => {
                                if mask_prefix(c2, b1) == p1 {
                                    let go_left = (c2 & b1) == 0;
                                    frames.push(UnionFrame::FinishOne {
                                        key_lo,
                                        key_hi,
                                        prefix: p1,
                                        branching_bit: b1,
                                        fixed_sibling: if go_left { r1 } else { l1 },
                                        merged_is_left: go_left,
                                    });
                                    pending = Some((if go_left { l1 } else { r1 }, t2));
                                    continue;
                                }
                                let res = self.join_disjoint(p1, t1, c2, t2);
                                self.union_memo.insert((key_lo, key_hi), res);
                                ret_val = res;
                            }
                            (
                                Some(PatriciaNode::Leaf { chunk: c1, .. }),
                                Some(PatriciaNode::Branch {
                                    prefix: p2,
                                    branching_bit: b2,
                                    left: l2,
                                    right: r2,
                                }),
                            ) => {
                                if mask_prefix(c1, b2) == p2 {
                                    let go_left = (c1 & b2) == 0;
                                    frames.push(UnionFrame::FinishOne {
                                        key_lo,
                                        key_hi,
                                        prefix: p2,
                                        branching_bit: b2,
                                        fixed_sibling: if go_left { r2 } else { l2 },
                                        merged_is_left: go_left,
                                    });
                                    pending = Some((t1, if go_left { l2 } else { r2 }));
                                    continue;
                                }
                                let res = self.join_disjoint(c1, t1, p2, t2);
                                self.union_memo.insert((key_lo, key_hi), res);
                                ret_val = res;
                            }
                            (
                                Some(PatriciaNode::Branch {
                                    prefix: p1,
                                    branching_bit: b1,
                                    left: l1,
                                    right: r1,
                                }),
                                Some(PatriciaNode::Branch {
                                    prefix: p2,
                                    branching_bit: b2,
                                    left: l2,
                                    right: r2,
                                }),
                            ) => {
                                if b1 == b2 && p1 == p2 {
                                    frames.push(UnionFrame::NextRight {
                                        key_lo,
                                        key_hi,
                                        prefix: p1,
                                        branching_bit: b1,
                                        r1,
                                        r2,
                                    });
                                    pending = Some((l1, l2));
                                    continue;
                                } else if b1 > b2 && mask_prefix(p2, b1) == p1 {
                                    let go_left = (p2 & b1) == 0;
                                    frames.push(UnionFrame::FinishOne {
                                        key_lo,
                                        key_hi,
                                        prefix: p1,
                                        branching_bit: b1,
                                        fixed_sibling: if go_left { r1 } else { l1 },
                                        merged_is_left: go_left,
                                    });
                                    pending = Some((if go_left { l1 } else { r1 }, t2));
                                    continue;
                                } else if b2 > b1 && mask_prefix(p1, b2) == p2 {
                                    let go_left = (p1 & b2) == 0;
                                    frames.push(UnionFrame::FinishOne {
                                        key_lo,
                                        key_hi,
                                        prefix: p2,
                                        branching_bit: b2,
                                        fixed_sibling: if go_left { r2 } else { l2 },
                                        merged_is_left: go_left,
                                    });
                                    pending = Some((t1, if go_left { l2 } else { r2 }));
                                    continue;
                                } else {
                                    let res = self.join_disjoint(p1, t1, p2, t2);
                                    self.union_memo.insert((key_lo, key_hi), res);
                                    ret_val = res;
                                }
                            }
                        }
                    }
                }
            }

            let Some(frame) = frames.pop() else {
                return ret_val;
            };
            match frame {
                UnionFrame::FinishOne {
                    key_lo,
                    key_hi,
                    prefix,
                    branching_bit,
                    fixed_sibling,
                    merged_is_left,
                } => {
                    let (left, right) = if merged_is_left {
                        (ret_val, fixed_sibling)
                    } else {
                        (fixed_sibling, ret_val)
                    };
                    let res = self.intern_node(PatriciaNode::Branch {
                        prefix,
                        branching_bit,
                        left,
                        right,
                    });
                    self.union_memo.insert((key_lo, key_hi), res);
                    ret_val = res;
                }
                UnionFrame::NextRight {
                    key_lo,
                    key_hi,
                    prefix,
                    branching_bit,
                    r1,
                    r2,
                } => {
                    frames.push(UnionFrame::FinishTwo {
                        key_lo,
                        key_hi,
                        prefix,
                        branching_bit,
                        left_res: ret_val,
                    });
                    pending = Some((r1, r2));
                }
                UnionFrame::FinishTwo {
                    key_lo,
                    key_hi,
                    prefix,
                    branching_bit,
                    left_res,
                } => {
                    let res = self.intern_node(PatriciaNode::Branch {
                        prefix,
                        branching_bit,
                        left: left_res,
                        right: ret_val,
                    });
                    self.union_memo.insert((key_lo, key_hi), res);
                    ret_val = res;
                }
            }
        }
    }

    /// Compute the canonical persistent union of `tries` via an iterative
    /// balanced pairwise tournament (`O(log m)` merge depth, `N20` deterministic).
    pub(crate) fn union_many(&mut self, tries: &[u32]) -> u32 {
        let mut level: Vec<u32> = tries.iter().copied().filter(|&t| t != 0).collect();
        if level.is_empty() {
            return 0;
        }
        if level.len() == 1 {
            return level[0];
        }
        level.sort_unstable();
        level.dedup();
        while level.len() > 1 {
            let mut write = 0usize;
            let mut i = 0usize;
            while i + 1 < level.len() {
                level[write] = self.union(level[i], level[i + 1]);
                write += 1;
                i += 2;
            }
            if i < level.len() {
                level[write] = level[i];
                write += 1;
            }
            level.truncate(write);
        }
        level[0]
    }

    /// Number of interned Patricia nodes in this arena (test scaling assertions).
    #[cfg(test)]
    #[inline]
    pub(crate) fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Return the canonical trie `trie \ {name_id}` iteratively.
    pub(crate) fn remove(&mut self, mut trie: u32, name_id: u32) -> u32 {
        if trie == 0 {
            return 0;
        }
        let chunk = name_id >> 6;
        let bit = 1u64 << (name_id & 63);
        let mut path: Vec<(u32, u32, u32, bool)> = Vec::new();
        while let Some(node) = self.get_node(trie) {
            match node {
                PatriciaNode::Leaf { chunk: lc, mask } => {
                    if lc != chunk || (mask & bit) == 0 {
                        return if let Some(&(_, _, _, _)) = path.first() {
                            // Element absent; reconstruct original root unchanged.
                            let mut orig = trie;
                            while let Some((pref, bm, sib, went_left)) = path.pop() {
                                let (l, r) = if went_left { (orig, sib) } else { (sib, orig) };
                                orig = self.intern_node(PatriciaNode::Branch {
                                    prefix: pref,
                                    branching_bit: bm,
                                    left: l,
                                    right: r,
                                });
                            }
                            orig
                        } else {
                            trie
                        };
                    }
                    let new_mask = mask & !bit;
                    let mut cur = if new_mask == 0 {
                        0
                    } else {
                        self.intern_node(PatriciaNode::Leaf {
                            chunk,
                            mask: new_mask,
                        })
                    };
                    while let Some((pref, bm, sib, went_left)) = path.pop() {
                        if cur == 0 {
                            cur = sib;
                        } else {
                            let (l, r) = if went_left { (cur, sib) } else { (sib, cur) };
                            cur = self.intern_node(PatriciaNode::Branch {
                                prefix: pref,
                                branching_bit: bm,
                                left: l,
                                right: r,
                            });
                        }
                    }
                    return cur;
                }
                PatriciaNode::Branch {
                    prefix,
                    branching_bit,
                    left,
                    right,
                } => {
                    if mask_prefix(chunk, branching_bit) != prefix {
                        while let Some((pref, bm, sib, went_left)) = path.pop() {
                            let (l, r) = if went_left { (trie, sib) } else { (sib, trie) };
                            trie = self.intern_node(PatriciaNode::Branch {
                                prefix: pref,
                                branching_bit: bm,
                                left: l,
                                right: r,
                            });
                        }
                        return trie;
                    }
                    let go_left = (chunk & branching_bit) == 0;
                    let (next, sib) = if go_left {
                        (left, right)
                    } else {
                        (right, left)
                    };
                    path.push((prefix, branching_bit, sib, go_left));
                    trie = next;
                }
            }
        }
        0
    }

    /// Test membership of `name_id` in `trie` in `O(log(K/64))` iterative steps.
    pub(crate) fn contains(&self, mut trie: u32, name_id: u32) -> bool {
        let chunk = name_id >> 6;
        let bit = 1u64 << (name_id & 63);
        while let Some(node) = self.get_node(trie) {
            match node {
                PatriciaNode::Leaf { chunk: lc, mask } => {
                    return lc == chunk && (mask & bit) != 0;
                }
                PatriciaNode::Branch {
                    prefix,
                    branching_bit,
                    left,
                    right,
                } => {
                    if mask_prefix(chunk, branching_bit) != prefix {
                        return false;
                    }
                    trie = if (chunk & branching_bit) == 0 {
                        left
                    } else {
                        right
                    };
                }
            }
        }
        false
    }

    /// Test membership of string `s` in `trie` without heap allocation.
    #[inline]
    pub(crate) fn contains_str(&self, trie: u32, s: &str) -> bool {
        if trie == 0 {
            return false;
        }
        let Some(id) = self.lookup_id(s) else {
            return false;
        };
        self.contains(trie, id)
    }

    /// Visit every `name_id` in `trie` in strictly ascending `u32` order.
    pub(crate) fn for_each_id(&self, trie: u32, mut f: impl FnMut(u32)) {
        if trie == 0 {
            return;
        }
        let mut stack = vec![trie];
        while let Some(cur) = stack.pop() {
            match self.get_node(cur) {
                Some(PatriciaNode::Leaf { chunk, mut mask }) => {
                    let base = chunk << 6;
                    while mask != 0 {
                        let tz = mask.trailing_zeros();
                        f(base | tz);
                        mask &= mask - 1;
                    }
                }
                Some(PatriciaNode::Branch { left, right, .. }) => {
                    stack.push(right);
                    stack.push(left);
                }
                None => {}
            }
        }
    }

    /// Visit every `name_id` in `root_a ∩ root_b` in strictly ascending `u32` order,
    /// pruning disjoint Patricia subtrees in `O(1)`.
    pub(crate) fn for_each_intersection(&self, root_a: u32, root_b: u32, mut f: impl FnMut(u32)) {
        if root_a == 0 || root_b == 0 {
            return;
        }
        let mut stack = vec![(root_a, root_b)];
        while let Some((a, b)) = stack.pop() {
            if a == 0 || b == 0 {
                continue;
            }
            if a == b {
                self.for_each_id(a, &mut f);
                continue;
            }
            match (self.get_node(a), self.get_node(b)) {
                (
                    Some(PatriciaNode::Leaf {
                        chunk: c1,
                        mask: m1,
                    }),
                    Some(PatriciaNode::Leaf {
                        chunk: c2,
                        mask: m2,
                    }),
                ) => {
                    if c1 == c2 {
                        let mut both = m1 & m2;
                        let base = c1 << 6;
                        while both != 0 {
                            let tz = both.trailing_zeros();
                            f(base | tz);
                            both &= both - 1;
                        }
                    }
                }
                (
                    Some(PatriciaNode::Leaf { chunk: c1, .. }),
                    Some(PatriciaNode::Branch {
                        prefix: p2,
                        branching_bit: b2,
                        left: l2,
                        right: r2,
                    }),
                ) => {
                    if mask_prefix(c1, b2) == p2 {
                        stack.push((a, if (c1 & b2) == 0 { l2 } else { r2 }));
                    }
                }
                (
                    Some(PatriciaNode::Branch {
                        prefix: p1,
                        branching_bit: b1,
                        left: l1,
                        right: r1,
                    }),
                    Some(PatriciaNode::Leaf { chunk: c2, .. }),
                ) => {
                    if mask_prefix(c2, b1) == p1 {
                        stack.push((if (c2 & b1) == 0 { l1 } else { r1 }, b));
                    }
                }
                (
                    Some(PatriciaNode::Branch {
                        prefix: p1,
                        branching_bit: b1,
                        left: l1,
                        right: r1,
                    }),
                    Some(PatriciaNode::Branch {
                        prefix: p2,
                        branching_bit: b2,
                        left: l2,
                        right: r2,
                    }),
                ) => {
                    if b1 == b2 && p1 == p2 {
                        stack.push((r1, r2));
                        stack.push((l1, l2));
                    } else if b1 > b2 && mask_prefix(p2, b1) == p1 {
                        stack.push((if (p2 & b1) == 0 { l1 } else { r1 }, b));
                    } else if b2 > b1 && mask_prefix(p1, b2) == p2 {
                        stack.push((a, if (p1 & b2) == 0 { l2 } else { r2 }));
                    }
                }
                _ => {}
            }
        }
    }

    /// Materialize `trie` into an ordered [`BTreeSet`] for diagnostics and unit tests.
    #[cfg(test)]
    pub(crate) fn to_btree_set(&self, trie: u32) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        self.for_each_id(trie, |id| {
            if let Some(s) = self.strings.get(id as usize) {
                out.insert(s.clone());
            }
        });
        out
    }

    /// Release construction-only hash-cons and union-memo tables once immutable.
    pub(crate) fn drop_build_caches(&mut self) {
        self.node_dedup = HashMap::new();
        self.union_memo = HashMap::new();
    }

    /// Approximate heap bytes owned by this arena.
    pub(crate) fn approx_heap_bytes(&self) -> u64 {
        let _ = BTreeSet::<u8>::new;
        hashmap_heap_bytes(&self.intern_map, string_heap_bytes, |_| 0)
            .saturating_add(vec_heap_bytes(&self.strings, string_heap_bytes))
            .saturating_add(vec_plain_heap_bytes(&self.nodes))
            .saturating_add(hashmap_heap_bytes(&self.node_dedup, |_| 0, |_| 0))
            .saturating_add(hashmap_heap_bytes(&self.union_memo, |_| 0, |_| 0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_patricia_union_remove_and_intersection_across_orders() {
        let mut dag = IdentSetDag::new();
        assert!(dag.is_empty());
        assert_eq!(dag.approx_heap_bytes(), 0);

        let total = 600u32;
        let mut ids = Vec::with_capacity(total as usize);
        for i in 0..total {
            let id = dag.intern(&format!("ident_{i}"));
            assert_eq!(id, i);
            ids.push(id);
        }

        // Forward union, reverse union, and balanced binary tree union must produce
        // the exact same canonical hash-consed TrieId!
        let mut fwd = 0u32;
        for &id in &ids {
            let s = dag.singleton(id);
            fwd = dag.union(fwd, s);
        }
        let mut rev = 0u32;
        for &id in ids.iter().rev() {
            let s = dag.singleton(id);
            rev = dag.union(rev, s);
        }
        let mut evens = 0u32;
        let mut odds = 0u32;
        for &id in &ids {
            let s = dag.singleton(id);
            if id % 2 == 0 {
                evens = dag.union(evens, s);
            } else {
                odds = dag.union(odds, s);
            }
        }
        let merged_halves = dag.union(odds, evens);
        let singletons: Vec<u32> = ids.iter().map(|&id| dag.singleton(id)).collect();
        let tournament = dag.union_many(&singletons);
        assert_eq!(dag.union_many(&[]), 0);
        assert_eq!(dag.union_many(&[0, 0]), 0);
        assert_eq!(
            dag.union_many(&[0, singletons[7], 0, singletons[7]]),
            singletons[7]
        );
        assert_eq!(fwd, rev);
        assert_eq!(fwd, merged_halves);
        assert_eq!(fwd, tournament);

        for i in 0..total {
            assert!(dag.contains_str(fwd, &format!("ident_{i}")));
            assert_eq!(dag.contains(evens, i), i % 2 == 0);
            assert_eq!(dag.contains(odds, i), i % 2 == 1);
        }
        assert!(!dag.contains_str(fwd, "missing"));

        let mut both = Vec::new();
        dag.for_each_intersection(evens, odds, |id| both.push(id));
        assert!(both.is_empty());

        let mut sub = 0u32;
        for &probe in &[3u32, 64, 129, 511, 599] {
            let s = dag.singleton(probe);
            sub = dag.union(sub, s);
        }
        dag.for_each_intersection(fwd, sub, |id| both.push(id));
        assert_eq!(both, vec![3, 64, 129, 511, 599]);

        // Removing all odd IDs from `fwd` must canonically equal `evens`!
        let mut stripped = fwd;
        for &id in &ids {
            if id % 2 == 1 {
                stripped = dag.remove(stripped, id);
            }
        }
        assert_eq!(stripped, evens);
        assert_eq!(dag.to_btree_set(sub).len(), 5);

        let before_drop = dag.approx_heap_bytes();
        dag.drop_build_caches();
        assert!(dag.approx_heap_bytes() < before_drop);
        assert!(dag.contains_str(fwd, "ident_599"));
    }
}
