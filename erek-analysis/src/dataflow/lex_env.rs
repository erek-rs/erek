//! Whole-module static lexical-environment scope-chain index (`#97`).
//!
//! Maps each `GetLexVar`, `PutLexVar`, and `*Private` instruction to canonical
//! `u32` scope IDs and explicit `NewLexEnv` / `NewLexEnvWithName` sites so
//! outer-scope writes (`PutLexVar { level: 0, slot }`) and nested-closure reads
//! (`GetLexVar { level: 1, slot }`) resolve to a shared canonical scope key
//! across Rung 0, Rung 1, `ClosedDispatchIndex`, and `erek-taint`.

use std::collections::hash_map::RandomState;
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::hash::BuildHasher;

use erek_ir::cfg::{ExceptionHandlerMap, augmented_succs_throwing, block_succs, compute_rpo_with};
use erek_ir::collections::{BitSet, DetHashMap, DetKey};
use erek_ir::consts::ConstMethodIndex;
use erek_ir::{
    BlockId, ConstId, ConstView, EnvBase, FuncId, InstId, LexEnvKind, Module, Op, ValueDef,
    ValueId, tarjan_scc,
};
use hashbrown::HashTable;

use crate::module_link::ModuleLinkTable;

const MAX_ENV_CHAIN_DEPTH: usize = 32;
/// Maximum distinct [`StaticEnvKey`]s tracked in a single lexical [`FrameId`]
/// before widening to [`FrameId::EMPTY_UNKNOWN`] (`512 > 300` preserves exact
/// 300-way merges while capping 58,000-diamond slice pools below `2 MB`).
const MAX_TRACKED_LEX_FRAME_KEYS: u32 = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum StaticEnvKey {
    Inst(InstId),
    ImplicitFunc(FuncId),
}

impl DetKey for StaticEnvKey {}

/// Interned lexical-frame identifier inside [`EnvDag`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct FrameId(u32);

impl FrameId {
    const EMPTY_KNOWN: Self = Self(0);
    const EMPTY_UNKNOWN: Self = Self(1);

    #[inline(always)]
    const fn from_trie(trie_id: u32) -> Self {
        Self(trie_id + 2)
    }

    #[inline(always)]
    const fn trie_id(self) -> Option<u32> {
        if self.0 >= 2 { Some(self.0 - 2) } else { None }
    }

    #[inline(always)]
    const fn is_unknown(self) -> bool {
        self.0 == 1
    }

    #[inline(always)]
    const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Canonical big-endian binary Patricia bit-tree node over 64-key `u64` chunks
/// (`chunk = key_ord >> 6`, `mask = 1u64 << (key_ord & 63)`).
///
/// Every non-empty finite set of `key_ord: u32` has a unique canonical tree, so
/// hash-consed `u32` root IDs stand in 1-to-1 bijection with non-empty known
/// [`FrameId`]s while retaining `O(N log N)` arena nodes across sequential
/// `Phi` diamonds (`0` recursion).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum KeyTrieNode {
    Leaf {
        chunk: u32,
        mask: u64,
        key_count: u32,
    },
    Branch {
        /// Shared high-bit prefix (`chunk & high_prefix_mask(bit)`).
        prefix: u32,
        /// Highest differing bit (`0..=31`) between `left` (`0`) and `right` (`1`).
        bit: u8,
        key_count: u32,
        left: u32,
        right: u32,
    },
}

impl KeyTrieNode {
    #[inline]
    const fn leaf(chunk: u32, mask: u64) -> Self {
        Self::Leaf {
            chunk,
            mask,
            key_count: mask.count_ones(),
        }
    }

    #[inline]
    const fn key_count(self) -> u32 {
        match self {
            Self::Leaf { key_count, .. } | Self::Branch { key_count, .. } => key_count,
        }
    }
}

#[inline]
const fn high_prefix_mask(bit: u8) -> u32 {
    if bit >= 31 { 0 } else { !0u32 << (bit + 1) }
}

#[inline]
const fn mask_prefix(chunk: u32, bit: u8) -> u32 {
    chunk & high_prefix_mask(bit)
}

#[inline]
const fn matches_prefix(chunk: u32, prefix: u32, bit: u8) -> bool {
    mask_prefix(chunk, bit) == prefix
}

#[inline]
const fn zero_bit(chunk: u32, bit: u8) -> bool {
    ((chunk >> bit) & 1) == 0
}

enum TrieUnionFrame {
    Eval(u32, u32),
    FinishOneSide {
        pair: (u32, u32),
        orig_branch: u32,
        prefix: u32,
        bit: u8,
        update_left: bool,
        keep_other: u32,
    },
    FinishBothSides {
        pair: (u32, u32),
        orig_a: u32,
        orig_b: u32,
        prefix: u32,
        bit: u8,
    },
}

/// Interned lexical-chain identifier inside [`EnvDag`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct ChainId(u32);

impl DetKey for ChainId {}

impl ChainId {
    /// Unreached bottom chain (`frames: [], tail_unknown: false`).
    const BOTTOM: Self = Self(0);
    /// Unknown chain (`frames: [], tail_unknown: true`).
    const UNKNOWN: Self = Self(1);

    #[inline(always)]
    const fn index(self) -> usize {
        self.0 as usize
    }

    #[inline(always)]
    const fn is_bottom(self) -> bool {
        self.0 == 0
    }
}

struct ChainData {
    /// Outermost-to-innermost frames (`len <= MAX_ENV_CHAIN_DEPTH`).
    frames: Box<[FrameId]>,
    tail_unknown: bool,
}

/// Hash-consed DAG arena for persistent Patricia-tree lexical frames and
/// bounded scope chains, turning every per-block/per-instruction state into a
/// 12-byte `Copy` [`StaticEnvState`] with memoized `push_key`, `pop_frame`,
/// `hopped`, and commutative `join` transitions (`0` recursion).
struct EnvDag {
    /// `module.insts.len() as u32`, mapping `StaticEnvKey::Inst(iid) -> iid.raw()`
    /// and `StaticEnvKey::ImplicitFunc(fid) -> n_insts_u32 + fid.raw()` in exact
    /// [`StaticEnvKey::Ord`] order.
    n_insts_u32: u32,
    hasher: RandomState,
    trie_nodes: Vec<KeyTrieNode>,
    trie_table: HashTable<u32>,
    singleton_frames: DetHashMap<StaticEnvKey, FrameId>,
    trie_union_memo: DetHashMap<(u32, u32), u32>,
    trie_work_stack: Vec<TrieUnionFrame>,
    trie_result_stack: Vec<u32>,
    merge_tries_scratch: Vec<u32>,
    merge_chains_scratch: Vec<ChainId>,

    chains: Vec<ChainData>,
    chain_table: HashTable<u32>,
    push_memo: DetHashMap<(ChainId, StaticEnvKey), ChainId>,
    pop_memo: Vec<u32>,
    hop_memo: DetHashMap<(ChainId, u8), ChainId>,
    join_chain_memo: DetHashMap<(ChainId, ChainId), ChainId>,
}

impl EnvDag {
    fn new(n_insts_u32: u32) -> Self {
        let chains = vec![
            ChainData {
                frames: Box::new([]),
                tail_unknown: false,
            },
            ChainData {
                frames: Box::new([]),
                tail_unknown: true,
            },
        ];
        Self {
            n_insts_u32,
            hasher: RandomState::new(),
            trie_nodes: Vec::new(),
            trie_table: HashTable::new(),
            singleton_frames: DetHashMap::default(),
            trie_union_memo: DetHashMap::default(),
            trie_work_stack: Vec::new(),
            trie_result_stack: Vec::new(),
            merge_tries_scratch: Vec::new(),
            merge_chains_scratch: Vec::new(),
            chains,
            chain_table: HashTable::new(),
            push_memo: DetHashMap::default(),
            pop_memo: vec![ChainId::BOTTOM.0, ChainId::UNKNOWN.0],
            hop_memo: DetHashMap::default(),
            join_chain_memo: DetHashMap::default(),
        }
    }

    #[inline]
    const fn encode_key(&self, key: StaticEnvKey) -> u32 {
        match key {
            StaticEnvKey::Inst(iid) => iid.raw(),
            StaticEnvKey::ImplicitFunc(fid) => self.n_insts_u32 + fid.raw(),
        }
    }

    #[inline]
    const fn decode_key(&self, ord: u32) -> StaticEnvKey {
        if ord < self.n_insts_u32 {
            StaticEnvKey::Inst(InstId::new(ord))
        } else {
            StaticEnvKey::ImplicitFunc(FuncId::new(ord - self.n_insts_u32))
        }
    }

    #[inline]
    fn chain(&self, id: ChainId) -> &ChainData {
        &self.chains[id.index()]
    }

    #[inline]
    fn frame_count(&self) -> usize {
        2 + self.trie_nodes.len()
    }

    #[cfg(test)]
    fn retained_trie_node_count(&self) -> usize {
        self.trie_nodes.len()
    }

    fn intern_trie_node(&mut self, node: KeyTrieNode) -> u32 {
        let hash = self.hasher.hash_one(node);
        let nodes = &self.trie_nodes;
        if let Some(&idx) = self
            .trie_table
            .find(hash, |&idx| nodes[idx as usize] == node)
        {
            return idx;
        }
        let id = self.trie_nodes.len() as u32;
        self.trie_nodes.push(node);
        let nodes = &self.trie_nodes;
        let hasher = &self.hasher;
        self.trie_table.insert_unique(hash, id, |&existing| {
            hasher.hash_one(nodes[existing as usize])
        });
        id
    }

    #[inline]
    fn intern_branch(&mut self, prefix: u32, bit: u8, left: u32, right: u32) -> u32 {
        let key_count = self.trie_nodes[left as usize]
            .key_count()
            .saturating_add(self.trie_nodes[right as usize].key_count());
        self.intern_trie_node(KeyTrieNode::Branch {
            prefix,
            bit,
            key_count,
            left,
            right,
        })
    }

    #[inline]
    fn trie_key_count(&self, tid: u32) -> u32 {
        self.trie_nodes[tid as usize].key_count()
    }

    #[inline]
    fn bounded_frame_from_trie(&self, tid: u32) -> FrameId {
        if self.trie_key_count(tid) > MAX_TRACKED_LEX_FRAME_KEYS {
            FrameId::EMPTY_UNKNOWN
        } else {
            FrameId::from_trie(tid)
        }
    }

    #[inline]
    fn join_disjoint_subtrees(&mut self, p1: u32, t1: u32, p2: u32, t2: u32) -> u32 {
        debug_assert_ne!(p1, p2);
        let bit = (31 - (p1 ^ p2).leading_zeros()) as u8;
        let prefix = mask_prefix(p1, bit);
        let (left, right) = if zero_bit(p1, bit) {
            (t1, t2)
        } else {
            (t2, t1)
        };
        self.intern_branch(prefix, bit, left, right)
    }

    #[inline]
    fn singleton_trie(&mut self, ord: u32) -> u32 {
        let chunk = ord >> 6;
        let mask = 1u64 << (ord & 63);
        self.intern_trie_node(KeyTrieNode::leaf(chunk, mask))
    }

    #[inline]
    fn trie_single_key(&self, root: u32) -> Option<u32> {
        match self.trie_nodes[root as usize] {
            KeyTrieNode::Leaf {
                chunk,
                mask,
                key_count: 1,
            } => Some((chunk << 6) | mask.trailing_zeros()),
            _ => None,
        }
    }

    fn trie_contains_key(&self, root: u32, ord: u32) -> bool {
        let chunk = ord >> 6;
        let bit_mask = 1u64 << (ord & 63);
        let mut cur = root;
        loop {
            match self.trie_nodes[cur as usize] {
                KeyTrieNode::Leaf {
                    chunk: lc, mask, ..
                } => return lc == chunk && (mask & bit_mask) != 0,
                KeyTrieNode::Branch {
                    prefix,
                    bit,
                    left,
                    right,
                    ..
                } => {
                    if !matches_prefix(chunk, prefix, bit) {
                        return false;
                    }
                    cur = if zero_bit(chunk, bit) { left } else { right };
                }
            }
        }
    }

    #[inline]
    fn singleton_frame(&mut self, key: StaticEnvKey) -> FrameId {
        if let Some(&fid) = self.singleton_frames.get(&key) {
            return fid;
        }
        let tid = self.singleton_trie(self.encode_key(key));
        let fid = FrameId::from_trie(tid);
        self.singleton_frames.insert(key, fid);
        fid
    }

    /// Iterative zero-recursion union over two Patricia bit-tree roots `root_a`
    /// and `root_b` with `(min, max)` pair memoization (`O(1)` when `a == b`).
    fn union_tries(&mut self, root_a: u32, root_b: u32) -> u32 {
        if root_a == root_b {
            return root_a;
        }
        let top_pair = if root_a <= root_b {
            (root_a, root_b)
        } else {
            (root_b, root_a)
        };
        if let Some(&cached) = self.trie_union_memo.get(&top_pair) {
            return cached;
        }

        let mut work = std::mem::take(&mut self.trie_work_stack);
        let mut results = std::mem::take(&mut self.trie_result_stack);
        work.clear();
        results.clear();
        work.push(TrieUnionFrame::Eval(root_a, root_b));

        while let Some(step) = work.pop() {
            match step {
                TrieUnionFrame::Eval(a, b) => {
                    if a == b {
                        results.push(a);
                        continue;
                    }
                    let pair = if a <= b { (a, b) } else { (b, a) };
                    if let Some(&cached) = self.trie_union_memo.get(&pair) {
                        results.push(cached);
                        continue;
                    }
                    let na = self.trie_nodes[a as usize];
                    let nb = self.trie_nodes[b as usize];
                    match (na, nb) {
                        (
                            KeyTrieNode::Leaf {
                                chunk: ca,
                                mask: ma,
                                ..
                            },
                            KeyTrieNode::Leaf {
                                chunk: cb,
                                mask: mb,
                                ..
                            },
                        ) => {
                            let res = if ca == cb {
                                if (ma | mb) == ma {
                                    a
                                } else if (ma | mb) == mb {
                                    b
                                } else {
                                    self.intern_trie_node(KeyTrieNode::leaf(ca, ma | mb))
                                }
                            } else {
                                self.join_disjoint_subtrees(ca, a, cb, b)
                            };
                            self.trie_union_memo.insert(pair, res);
                            results.push(res);
                        }
                        (
                            KeyTrieNode::Leaf { chunk: cl, .. },
                            KeyTrieNode::Branch {
                                prefix: pb,
                                bit: bb,
                                left,
                                right,
                                ..
                            },
                        ) => {
                            if !matches_prefix(cl, pb, bb) {
                                let res = self.join_disjoint_subtrees(cl, a, pb, b);
                                self.trie_union_memo.insert(pair, res);
                                results.push(res);
                            } else if zero_bit(cl, bb) {
                                work.push(TrieUnionFrame::FinishOneSide {
                                    pair,
                                    orig_branch: b,
                                    prefix: pb,
                                    bit: bb,
                                    update_left: true,
                                    keep_other: right,
                                });
                                work.push(TrieUnionFrame::Eval(a, left));
                            } else {
                                work.push(TrieUnionFrame::FinishOneSide {
                                    pair,
                                    orig_branch: b,
                                    prefix: pb,
                                    bit: bb,
                                    update_left: false,
                                    keep_other: left,
                                });
                                work.push(TrieUnionFrame::Eval(a, right));
                            }
                        }
                        (
                            KeyTrieNode::Branch {
                                prefix: pa,
                                bit: ba,
                                left,
                                right,
                                ..
                            },
                            KeyTrieNode::Leaf { chunk: cl, .. },
                        ) => {
                            if !matches_prefix(cl, pa, ba) {
                                let res = self.join_disjoint_subtrees(pa, a, cl, b);
                                self.trie_union_memo.insert(pair, res);
                                results.push(res);
                            } else if zero_bit(cl, ba) {
                                work.push(TrieUnionFrame::FinishOneSide {
                                    pair,
                                    orig_branch: a,
                                    prefix: pa,
                                    bit: ba,
                                    update_left: true,
                                    keep_other: right,
                                });
                                work.push(TrieUnionFrame::Eval(left, b));
                            } else {
                                work.push(TrieUnionFrame::FinishOneSide {
                                    pair,
                                    orig_branch: a,
                                    prefix: pa,
                                    bit: ba,
                                    update_left: false,
                                    keep_other: left,
                                });
                                work.push(TrieUnionFrame::Eval(right, b));
                            }
                        }
                        (
                            KeyTrieNode::Branch {
                                prefix: pa,
                                bit: ba,
                                left: la,
                                right: ra,
                                ..
                            },
                            KeyTrieNode::Branch {
                                prefix: pb,
                                bit: bb,
                                left: lb,
                                right: rb,
                                ..
                            },
                        ) => {
                            if ba == bb && pa == pb {
                                work.push(TrieUnionFrame::FinishBothSides {
                                    pair,
                                    orig_a: a,
                                    orig_b: b,
                                    prefix: pa,
                                    bit: ba,
                                });
                                work.push(TrieUnionFrame::Eval(ra, rb));
                                work.push(TrieUnionFrame::Eval(la, lb));
                            } else if ba > bb && matches_prefix(pb, pa, ba) {
                                if zero_bit(pb, ba) {
                                    work.push(TrieUnionFrame::FinishOneSide {
                                        pair,
                                        orig_branch: a,
                                        prefix: pa,
                                        bit: ba,
                                        update_left: true,
                                        keep_other: ra,
                                    });
                                    work.push(TrieUnionFrame::Eval(la, b));
                                } else {
                                    work.push(TrieUnionFrame::FinishOneSide {
                                        pair,
                                        orig_branch: a,
                                        prefix: pa,
                                        bit: ba,
                                        update_left: false,
                                        keep_other: la,
                                    });
                                    work.push(TrieUnionFrame::Eval(ra, b));
                                }
                            } else if bb > ba && matches_prefix(pa, pb, bb) {
                                if zero_bit(pa, bb) {
                                    work.push(TrieUnionFrame::FinishOneSide {
                                        pair,
                                        orig_branch: b,
                                        prefix: pb,
                                        bit: bb,
                                        update_left: true,
                                        keep_other: rb,
                                    });
                                    work.push(TrieUnionFrame::Eval(a, lb));
                                } else {
                                    work.push(TrieUnionFrame::FinishOneSide {
                                        pair,
                                        orig_branch: b,
                                        prefix: pb,
                                        bit: bb,
                                        update_left: false,
                                        keep_other: lb,
                                    });
                                    work.push(TrieUnionFrame::Eval(a, rb));
                                }
                            } else {
                                let res = self.join_disjoint_subtrees(pa, a, pb, b);
                                self.trie_union_memo.insert(pair, res);
                                results.push(res);
                            }
                        }
                    }
                }
                TrieUnionFrame::FinishOneSide {
                    pair,
                    orig_branch,
                    prefix,
                    bit,
                    update_left,
                    keep_other,
                } => {
                    let new_child = results.pop().unwrap_or(orig_branch);
                    let (left, right) = if update_left {
                        (new_child, keep_other)
                    } else {
                        (keep_other, new_child)
                    };
                    let res = match self.trie_nodes[orig_branch as usize] {
                        KeyTrieNode::Branch {
                            left: ol,
                            right: or,
                            ..
                        } if ol == left && or == right => orig_branch,
                        _ => self.intern_branch(prefix, bit, left, right),
                    };
                    self.trie_union_memo.insert(pair, res);
                    results.push(res);
                }
                TrieUnionFrame::FinishBothSides {
                    pair,
                    orig_a,
                    orig_b,
                    prefix,
                    bit,
                } => {
                    let new_right = results.pop().unwrap_or(orig_a);
                    let new_left = results.pop().unwrap_or(orig_a);
                    let res = match (
                        self.trie_nodes[orig_a as usize],
                        self.trie_nodes[orig_b as usize],
                    ) {
                        (
                            KeyTrieNode::Branch {
                                left: la,
                                right: ra,
                                ..
                            },
                            _,
                        ) if la == new_left && ra == new_right => orig_a,
                        (
                            _,
                            KeyTrieNode::Branch {
                                left: lb,
                                right: rb,
                                ..
                            },
                        ) if lb == new_left && rb == new_right => orig_b,
                        _ => self.intern_branch(prefix, bit, new_left, new_right),
                    };
                    self.trie_union_memo.insert(pair, res);
                    results.push(res);
                }
            }
        }

        let out = results.pop().unwrap_or(root_a);
        debug_assert!(results.is_empty());
        self.trie_work_stack = work;
        self.trie_result_stack = results;
        out
    }

    fn join_frames(&mut self, a: FrameId, b: FrameId) -> FrameId {
        if a == b {
            return a;
        }
        if a == FrameId::EMPTY_KNOWN {
            return b;
        }
        if b == FrameId::EMPTY_KNOWN {
            return a;
        }
        if a.is_unknown() || b.is_unknown() {
            return FrameId::EMPTY_UNKNOWN;
        }
        let (Some(ta), Some(tb)) = (a.trie_id(), b.trie_id()) else {
            return FrameId::EMPTY_UNKNOWN;
        };
        let merged = self.union_tries(ta, tb);
        self.bounded_frame_from_trie(merged)
    }

    /// Balanced pairwise Patricia bit-tree union over `roots` (`0` recursion).
    fn union_tries_many(&mut self, roots: &[u32]) -> Option<u32> {
        match roots {
            [] => return None,
            [only] => return Some(*only),
            [a, b] => return Some(self.union_tries(*a, *b)),
            _ => {}
        }
        let mut scratch = std::mem::take(&mut self.merge_tries_scratch);
        scratch.clear();
        scratch.extend_from_slice(roots);
        scratch.sort_unstable();
        scratch.dedup();
        while scratch.len() > 1 {
            let len = scratch.len();
            let mut write = 0usize;
            let mut read = 0usize;
            while read + 1 < len {
                scratch[write] = self.union_tries(scratch[read], scratch[read + 1]);
                write += 1;
                read += 2;
            }
            if read < len {
                scratch[write] = scratch[read];
                write += 1;
            }
            scratch.truncate(write);
        }
        let out = scratch.first().copied();
        self.merge_tries_scratch = scratch;
        out
    }

    /// Iterate all `u32` ordinals in `root` in strictly ascending order using a
    /// fixed 34-slot stack (`0` recursion, `0` heap allocations).
    fn for_each_trie_key(&self, root: u32, mut f: impl FnMut(u32)) {
        let mut stack = [0u32; 34];
        stack[0] = root;
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let cur = stack[sp];
            match self.trie_nodes[cur as usize] {
                KeyTrieNode::Leaf {
                    chunk, mut mask, ..
                } => {
                    let base = chunk << 6;
                    while mask != 0 {
                        let bit_idx = mask.trailing_zeros();
                        mask &= mask - 1;
                        f(base | bit_idx);
                    }
                }
                KeyTrieNode::Branch { left, right, .. } => {
                    stack[sp] = right;
                    stack[sp + 1] = left;
                    sp += 2;
                }
            }
        }
    }

    /// Iterate all [`StaticEnvKey`]s in `root` in strictly ascending
    /// [`StaticEnvKey::Ord`] order (`0` recursion, `0` heap allocations).
    fn for_each_frame_key(&self, root: u32, mut f: impl FnMut(StaticEnvKey)) {
        self.for_each_trie_key(root, |ord| f(self.decode_key(ord)));
    }

    fn intern_chain(&mut self, frames: &[FrameId], tail_unknown: bool) -> ChainId {
        if frames.is_empty() {
            return if tail_unknown {
                ChainId::UNKNOWN
            } else {
                ChainId::BOTTOM
            };
        }
        debug_assert!(frames.len() <= MAX_ENV_CHAIN_DEPTH);
        let hash = self.hasher.hash_one((frames, tail_unknown));
        let chains = &self.chains;
        if let Some(&idx) = self.chain_table.find(hash, |&idx| {
            let c = &chains[idx as usize];
            c.tail_unknown == tail_unknown && c.frames.as_ref() == frames
        }) {
            return ChainId(idx);
        }
        let id = self.chains.len() as u32;
        self.chains.push(ChainData {
            frames: frames.into(),
            tail_unknown,
        });
        self.pop_memo.push(u32::MAX);
        let chains = &self.chains;
        let hasher = &self.hasher;
        self.chain_table.insert_unique(hash, id, |&existing| {
            let c = &chains[existing as usize];
            hasher.hash_one((c.frames.as_ref(), c.tail_unknown))
        });
        ChainId(id)
    }

    #[inline]
    fn with_implicit_func(&mut self, fid: FuncId) -> ChainId {
        self.push_key(ChainId::BOTTOM, StaticEnvKey::ImplicitFunc(fid))
    }

    fn push_key(&mut self, base: ChainId, key: StaticEnvKey) -> ChainId {
        if let Some(&cached) = self.push_memo.get(&(base, key)) {
            return cached;
        }
        let top_frame = self.singleton_frame(key);
        let mut buf = [FrameId::EMPTY_KNOWN; MAX_ENV_CHAIN_DEPTH];
        let (out_len, new_tail_unknown) = {
            let c = &self.chains[base.index()];
            let len = c.frames.len();
            if len < MAX_ENV_CHAIN_DEPTH {
                buf[..len].copy_from_slice(&c.frames);
                buf[len] = top_frame;
                (len + 1, c.tail_unknown)
            } else {
                let overflow = len + 1 - MAX_ENV_CHAIN_DEPTH;
                let keep = MAX_ENV_CHAIN_DEPTH - 1;
                buf[..keep].copy_from_slice(&c.frames[overflow..]);
                buf[keep] = top_frame;
                // Evicting any outer frame loses knowledge below the 32-frame
                // window, so popping all 32 retained frames must yield
                // `ChainId::UNKNOWN` (`tail_unknown: true`), never `BOTTOM`.
                (MAX_ENV_CHAIN_DEPTH, true)
            }
        };
        let res = self.intern_chain(&buf[..out_len], new_tail_unknown);
        self.push_memo.insert((base, key), res);
        res
    }

    #[inline]
    fn pop_frame(&mut self, base: ChainId) -> ChainId {
        let cached = self.pop_memo[base.index()];
        if cached != u32::MAX {
            return ChainId(cached);
        }
        let mut buf = [FrameId::EMPTY_KNOWN; MAX_ENV_CHAIN_DEPTH];
        let (new_len, tail_unknown) = {
            let c = &self.chains[base.index()];
            let new_len = c.frames.len().saturating_sub(1);
            buf[..new_len].copy_from_slice(&c.frames[..new_len]);
            (new_len, c.tail_unknown)
        };
        let res = self.intern_chain(&buf[..new_len], tail_unknown);
        self.pop_memo[base.index()] = res.0;
        res
    }

    fn hopped(&mut self, base: ChainId, level: usize) -> ChainId {
        if level == 0 {
            return base;
        }
        let (len, tail_unknown) = {
            let c = &self.chains[base.index()];
            (c.frames.len(), c.tail_unknown)
        };
        if level >= len {
            return if tail_unknown {
                ChainId::UNKNOWN
            } else {
                ChainId::BOTTOM
            };
        }
        let lvl_u8 = level as u8;
        if let Some(&cached) = self.hop_memo.get(&(base, lvl_u8)) {
            return cached;
        }
        let keep = len - level;
        let mut buf = [FrameId::EMPTY_KNOWN; MAX_ENV_CHAIN_DEPTH];
        buf[..keep].copy_from_slice(&self.chains[base.index()].frames[..keep]);
        let res = self.intern_chain(&buf[..keep], tail_unknown);
        self.hop_memo.insert((base, lvl_u8), res);
        res
    }

    fn join_chains(&mut self, a: ChainId, b: ChainId) -> ChainId {
        if b.is_bottom() || a == b {
            return a;
        }
        if a.is_bottom() {
            return b;
        }
        let pair = if a.0 <= b.0 { (a, b) } else { (b, a) };
        if let Some(&cached) = self.join_chain_memo.get(&pair) {
            return cached;
        }
        let mut a_buf = [FrameId::EMPTY_KNOWN; MAX_ENV_CHAIN_DEPTH];
        let mut b_buf = [FrameId::EMPTY_KNOWN; MAX_ENV_CHAIN_DEPTH];
        let (a_len, a_tail, b_len, b_tail) = {
            let ca = &self.chains[a.index()];
            let cb = &self.chains[b.index()];
            a_buf[..ca.frames.len()].copy_from_slice(&ca.frames);
            b_buf[..cb.frames.len()].copy_from_slice(&cb.frames);
            (
                ca.frames.len(),
                ca.tail_unknown,
                cb.frames.len(),
                cb.tail_unknown,
            )
        };
        let max_len = a_len.max(b_len);
        let new_tail = a_tail || b_tail;
        let res = if max_len == 0 {
            if new_tail {
                ChainId::UNKNOWN
            } else {
                ChainId::BOTTOM
            }
        } else {
            let a_miss = if a_tail {
                FrameId::EMPTY_UNKNOWN
            } else {
                FrameId::EMPTY_KNOWN
            };
            let b_miss = if b_tail {
                FrameId::EMPTY_UNKNOWN
            } else {
                FrameId::EMPTY_KNOWN
            };
            let mut out_buf = [FrameId::EMPTY_KNOWN; MAX_ENV_CHAIN_DEPTH];
            for (out_idx, from_top) in (0..max_len).rev().enumerate() {
                let fa = if from_top < a_len {
                    a_buf[a_len - 1 - from_top]
                } else {
                    a_miss
                };
                let fb = if from_top < b_len {
                    b_buf[b_len - 1 - from_top]
                } else {
                    b_miss
                };
                out_buf[out_idx] = self.join_frames(fa, fb);
            }
            self.intern_chain(&out_buf[..max_len], new_tail)
        };
        self.join_chain_memo.insert(pair, res);
        res
    }

    /// Multi-way chain semilattice join over `inputs` (`0` intermediate prefix
    /// [`FrameId`] allocations for `>= 3` distinct non-bottom chains).
    fn join_chains_many(&mut self, inputs: &[ChainId]) -> ChainId {
        match inputs {
            [] => return ChainId::BOTTOM,
            [only] => return *only,
            [a, b] => return self.join_chains(*a, *b),
            _ => {}
        }
        let mut uniq = std::mem::take(&mut self.merge_chains_scratch);
        uniq.clear();
        for &c in inputs {
            if !c.is_bottom() && uniq.last() != Some(&c) {
                uniq.push(c);
            }
        }
        if uniq.len() > 1 {
            uniq.sort_unstable();
            uniq.dedup();
        }
        match uniq.as_slice() {
            [] => {
                self.merge_chains_scratch = uniq;
                return ChainId::BOTTOM;
            }
            [only] => {
                let res = *only;
                self.merge_chains_scratch = uniq;
                return res;
            }
            [a, b] => {
                let (ca, cb) = (*a, *b);
                self.merge_chains_scratch = uniq;
                return self.join_chains(ca, cb);
            }
            _ => {}
        }

        let mut max_len = 0usize;
        let mut new_tail = false;
        for &cid in &uniq {
            let c = &self.chains[cid.index()];
            max_len = max_len.max(c.frames.len());
            new_tail |= c.tail_unknown;
        }
        if max_len == 0 {
            self.merge_chains_scratch = uniq;
            return if new_tail {
                ChainId::UNKNOWN
            } else {
                ChainId::BOTTOM
            };
        }

        let mut tries_scratch = std::mem::take(&mut self.merge_tries_scratch);
        let mut out_buf = [FrameId::EMPTY_KNOWN; MAX_ENV_CHAIN_DEPTH];
        for (out_idx, from_top) in (0..max_len).rev().enumerate() {
            tries_scratch.clear();
            let mut unknown = false;
            for &cid in &uniq {
                let c = &self.chains[cid.index()];
                let clen = c.frames.len();
                if from_top < clen {
                    let fid = c.frames[clen - 1 - from_top];
                    if fid.is_unknown() {
                        unknown = true;
                        break;
                    }
                    if let Some(tid) = fid.trie_id()
                        && tries_scratch.last() != Some(&tid)
                    {
                        tries_scratch.push(tid);
                    }
                } else if c.tail_unknown {
                    unknown = true;
                    break;
                }
            }
            if unknown {
                out_buf[out_idx] = FrameId::EMPTY_UNKNOWN;
                continue;
            }
            if tries_scratch.len() > 1 {
                tries_scratch.sort_unstable();
                tries_scratch.dedup();
            }
            out_buf[out_idx] = match tries_scratch.as_slice() {
                [] => FrameId::EMPTY_KNOWN,
                [only] => self.bounded_frame_from_trie(*only),
                [ta, tb] => {
                    let merged = self.union_tries(*ta, *tb);
                    self.bounded_frame_from_trie(merged)
                }
                _ => {
                    let mut exceeded = tries_scratch
                        .iter()
                        .any(|&tid| self.trie_key_count(tid) > MAX_TRACKED_LEX_FRAME_KEYS);
                    while !exceeded && tries_scratch.len() > 1 {
                        let len = tries_scratch.len();
                        let mut write = 0usize;
                        let mut read = 0usize;
                        while read + 1 < len {
                            let merged =
                                self.union_tries(tries_scratch[read], tries_scratch[read + 1]);
                            if self.trie_key_count(merged) > MAX_TRACKED_LEX_FRAME_KEYS {
                                exceeded = true;
                                break;
                            }
                            tries_scratch[write] = merged;
                            write += 1;
                            read += 2;
                        }
                        if !exceeded && read < len {
                            tries_scratch[write] = tries_scratch[read];
                            write += 1;
                        }
                        tries_scratch.truncate(write);
                    }
                    if exceeded {
                        FrameId::EMPTY_UNKNOWN
                    } else {
                        FrameId::from_trie(tries_scratch[0])
                    }
                }
            };
        }
        self.merge_tries_scratch = tries_scratch;
        self.merge_chains_scratch = uniq;
        self.intern_chain(&out_buf[..max_len], new_tail)
    }

    #[inline]
    fn join_chain_into(&mut self, dst: &mut ChainId, other: ChainId) -> bool {
        let next = self.join_chains(*dst, other);
        if next != *dst {
            *dst = next;
            true
        } else {
            false
        }
    }
}

/// 12-byte `Copy` lexical-environment state `(plain, sendable, patch)` at a program point.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct StaticEnvState {
    plain: ChainId,
    sendable: ChainId,
    patch: ChainId,
}

impl StaticEnvState {
    #[inline]
    fn root_for_func(dag: &mut EnvDag, fid: FuncId) -> Self {
        let root = dag.with_implicit_func(fid);
        Self {
            plain: root,
            sendable: root,
            patch: root,
        }
    }

    #[inline]
    fn with_fallback_for_func(self, dag: &mut EnvDag, fid: FuncId) -> Self {
        if !self.plain.is_bottom() && !self.sendable.is_bottom() && !self.patch.is_bottom() {
            return self;
        }
        let fallback = dag.with_implicit_func(fid);
        Self {
            plain: if self.plain.is_bottom() {
                fallback
            } else {
                self.plain
            },
            sendable: if self.sendable.is_bottom() {
                fallback
            } else {
                self.sendable
            },
            patch: if self.patch.is_bottom() {
                fallback
            } else {
                self.patch
            },
        }
    }

    #[inline]
    const fn chain(self, kind: LexEnvKind) -> ChainId {
        match kind {
            LexEnvKind::Plain => self.plain,
            LexEnvKind::Sendable => self.sendable,
            LexEnvKind::Patch => self.patch,
        }
    }

    #[inline]
    fn chain_mut(&mut self, kind: LexEnvKind) -> &mut ChainId {
        match kind {
            LexEnvKind::Plain => &mut self.plain,
            LexEnvKind::Sendable => &mut self.sendable,
            LexEnvKind::Patch => &mut self.patch,
        }
    }

    #[inline]
    const fn is_bottom(self) -> bool {
        self.plain.is_bottom() && self.sendable.is_bottom() && self.patch.is_bottom()
    }

    #[inline]
    fn join(dag: &mut EnvDag, a: Self, b: Self) -> Self {
        Self {
            plain: dag.join_chains(a.plain, b.plain),
            sendable: dag.join_chains(a.sendable, b.sendable),
            patch: dag.join_chains(a.patch, b.patch),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PoolSlice {
    offset: u32,
    len: u32,
}

impl PoolSlice {
    const EMPTY: Self = Self { offset: 0, len: 0 };

    #[inline]
    const fn is_empty(self) -> bool {
        self.len == 0
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct LexInstSlices {
    env_ids: PoolSlice,
    explicit_sites: PoolSlice,
}

impl LexInstSlices {
    #[inline]
    const fn is_empty(self) -> bool {
        self.env_ids.is_empty() && self.explicit_sites.is_empty()
    }
}

/// Deduplicated flat arena builder for `env_id_data` and `explicit_site_data`.
struct SliceInterner<T> {
    data: Vec<T>,
    table: HashTable<PoolSlice>,
    hasher: RandomState,
}

impl<T: Copy + Eq + std::hash::Hash + DetKey> SliceInterner<T> {
    fn new() -> Self {
        Self {
            data: Vec::new(),
            table: HashTable::new(),
            hasher: RandomState::new(),
        }
    }

    fn intern(&mut self, items: &[T]) -> PoolSlice {
        if items.is_empty() {
            return PoolSlice::EMPTY;
        }
        let hash = self.hasher.hash_one(items);
        let data = &self.data;
        if let Some(&found) = self.table.find(hash, |&s| {
            let start = s.offset as usize;
            let end = start + s.len as usize;
            &data[start..end] == items
        }) {
            return found;
        }
        let offset = u32::try_from(self.data.len()).unwrap_or(u32::MAX);
        let len = u32::try_from(items.len()).unwrap_or(0);
        if u64::from(offset) + u64::from(len) > u64::from(u32::MAX) {
            return PoolSlice::EMPTY;
        }
        self.data.extend_from_slice(items);
        let slice = PoolSlice { offset, len };
        let data = &self.data;
        let hasher = &self.hasher;
        self.table.insert_unique(hash, slice, |&existing| {
            let start = existing.offset as usize;
            let end = start + existing.len as usize;
            let existing_slice = &data[start..end];
            hasher.hash_one(existing_slice)
        });
        slice
    }

    fn into_boxed_slice(self) -> Box<[T]> {
        self.data.into_boxed_slice()
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct LexBuildStats {
    frame_count: usize,
    env_trie_nodes: usize,
    #[cfg(test)]
    func_trie_nodes: usize,
}

/// Fixed-size `O(1)` binary tournament carry accumulator over [`ChainId`]s.
///
/// Folds arbitrarily long capture streams in balanced power-of-2 pairs (`0`
/// `Vec` allocations, `44` bytes `Copy`), avoiding sequential left-spine
/// Patricia trie bloat while widening past `512` keys on the fly in slot `9`.
#[derive(Clone, Copy, Default)]
struct ChainJoinAcc {
    last: ChainId,
    carry: [ChainId; 10],
}

impl ChainJoinAcc {
    #[inline]
    fn push(&mut self, dag: &mut EnvDag, c: ChainId) {
        if c.is_bottom() || c == self.last {
            return;
        }
        self.last = c;
        let mut cur = c;
        for slot in &mut self.carry[..9] {
            if slot.is_bottom() {
                *slot = cur;
                return;
            }
            cur = dag.join_chains(*slot, cur);
            *slot = ChainId::BOTTOM;
        }
        self.carry[9] = dag.join_chains(self.carry[9], cur);
    }

    #[inline]
    fn finish(self, dag: &mut EnvDag, base: ChainId) -> ChainId {
        let mut acc = ChainId::BOTTOM;
        for c in self.carry {
            if !c.is_bottom() {
                acc = dag.join_chains(acc, c);
            }
        }
        dag.join_chains(base, acc)
    }
}

#[derive(Clone, Copy, Default)]
struct StateJoinAcc {
    plain: ChainJoinAcc,
    sendable: ChainJoinAcc,
    patch: ChainJoinAcc,
}

impl StateJoinAcc {
    #[inline]
    fn push(&mut self, dag: &mut EnvDag, state: StaticEnvState) {
        self.plain.push(dag, state.plain);
        self.sendable.push(dag, state.sendable);
        self.patch.push(dag, state.patch);
    }

    #[inline]
    fn finish(self, dag: &mut EnvDag, base: StaticEnvState) -> StaticEnvState {
        StaticEnvState {
            plain: self.plain.finish(dag, base.plain),
            sendable: self.sendable.finish(dag, base.sendable),
            patch: self.patch.finish(dag, base.patch),
        }
    }
}

#[derive(Default)]
struct WaveHubCapture {
    external: StateJoinAcc,
    internal: BTreeMap<FuncId, StateJoinAcc>,
}

impl WaveHubCapture {
    #[inline]
    fn record_site(
        &mut self,
        dag: &mut EnvDag,
        creator_fid: FuncId,
        creator_in_hub: bool,
        state: StaticEnvState,
    ) {
        if state.is_bottom() {
            return;
        }
        if creator_in_hub {
            self.internal
                .entry(creator_fid)
                .or_default()
                .push(dag, state);
        } else {
            self.external.push(dag, state);
        }
    }
}

/// Bipartite capture accumulator for a shared multi-target [`ConstId`] shape or
/// multi-function Patricia trie root, preserving exact `child_fid != creator_fid`
/// leave-one-out self-capture exclusion in `O(1)` external space.
#[derive(Default)]
struct HubCaptureState {
    external: StaticEnvState,
    internal: BTreeMap<FuncId, StaticEnvState>,
}

impl HubCaptureState {
    fn merge_from(&mut self, dag: &mut EnvDag, delta: WaveHubCapture) -> bool {
        let next_ext = delta.external.finish(dag, self.external);
        let mut changed = next_ext != self.external;
        self.external = next_ext;
        for (creator_fid, acc) in delta.internal {
            let slot = self.internal.entry(creator_fid).or_default();
            let next_int = acc.finish(dag, *slot);
            if next_int != *slot {
                *slot = next_int;
                changed = true;
            }
        }
        changed
    }

    fn propagate_sorted_members(
        &self,
        dag: &mut EnvDag,
        members: impl IntoIterator<Item = FuncId>,
        mut emit: impl FnMut(&mut EnvDag, FuncId, StaticEnvState),
    ) {
        match self.internal.len() {
            0 => {
                let all = self.external;
                if all.is_bottom() {
                    return;
                }
                for child_fid in members {
                    emit(dag, child_fid, all);
                }
            }
            1 => {
                let Some((&sole_fid, &sole_state)) = self.internal.iter().next() else {
                    return;
                };
                let ext = self.external;
                let all = StaticEnvState::join(dag, ext, sole_state);
                for child_fid in members {
                    let inc = if child_fid == sole_fid { ext } else { all };
                    if !inc.is_bottom() {
                        emit(dag, child_fid, inc);
                    }
                }
            }
            k => {
                let internal_vec: Vec<(FuncId, StaticEnvState)> =
                    self.internal.iter().map(|(&f, &s)| (f, s)).collect();
                let mut pref = Vec::with_capacity(k + 1);
                let mut acc = self.external;
                pref.push(acc);
                for &(_, s) in &internal_vec {
                    acc = StaticEnvState::join(dag, acc, s);
                    pref.push(acc);
                }
                let mut suff = vec![StaticEnvState::default(); k + 1];
                let mut tail_acc = StaticEnvState::default();
                for idx in (0..k).rev() {
                    tail_acc = StaticEnvState::join(dag, internal_vec[idx].1, tail_acc);
                    suff[idx] = tail_acc;
                }
                let all = pref[k];
                let mut cursor = 0usize;
                for child_fid in members {
                    while cursor < k && internal_vec[cursor].0 < child_fid {
                        cursor += 1;
                    }
                    let inc = if cursor < k && internal_vec[cursor].0 == child_fid {
                        let without_self =
                            StaticEnvState::join(dag, pref[cursor], suff[cursor + 1]);
                        cursor += 1;
                        without_self
                    } else {
                        all
                    };
                    if !inc.is_bottom() {
                        emit(dag, child_fid, inc);
                    }
                }
            }
        }
    }
}

/// Static lexical-environment scope index (`#97`).
///
/// Maps each `GetLexVar`, `PutLexVar`, and `*Private` instruction to canonical
/// `u32` scope IDs (covering both explicit `NewLexEnv` sites and implicit
/// function-entry frames; `u32::MAX` is reserved as an unmapped wildcard) as
/// well as explicit `NewLexEnv` / `NewLexEnvWithName` allocation [`InstId`]s.
///
/// Backed by a single `DetHashMap<InstId, LexInstSlices>` indexing into
/// deduplicated flat `Box<[u32]>` and `Box<[InstId]>` pools (`0` per-instruction
/// `Vec` allocations, `0` heap bytes when empty).
#[derive(Clone, Debug, Default)]
pub struct StaticLexEnvIndex {
    inst_entries: DetHashMap<InstId, LexInstSlices>,
    env_id_data: Box<[u32]>,
    explicit_site_data: Box<[InstId]>,
}

impl PartialEq for StaticLexEnvIndex {
    fn eq(&self, other: &Self) -> bool {
        if self.inst_entries.len() != other.inst_entries.len() {
            return false;
        }
        for (&iid, &slices) in &self.inst_entries {
            if self.slice_env_ids(slices.env_ids) != other.env_ids_at(iid)
                || self.slice_explicit_sites(slices.explicit_sites) != other.explicit_sites_at(iid)
            {
                return false;
            }
        }
        true
    }
}

impl Eq for StaticLexEnvIndex {}

impl StaticLexEnvIndex {
    /// Construct an empty lexical-environment index (`0` heap bytes).
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    #[inline]
    fn slice_env_ids(&self, s: PoolSlice) -> &[u32] {
        if s.is_empty() {
            &[]
        } else {
            let start = s.offset as usize;
            let end = start + s.len as usize;
            &self.env_id_data[start..end]
        }
    }

    #[inline]
    fn slice_explicit_sites(&self, s: PoolSlice) -> &[InstId] {
        if s.is_empty() {
            &[]
        } else {
            let start = s.offset as usize;
            let end = start + s.len as usize;
            &self.explicit_site_data[start..end]
        }
    }

    /// Build the whole-module static lexical-environment index over `module`
    /// using pre-instruction throwing exception edges and full fixed-point
    /// iteration (`#97`, `#100(a)`).
    #[must_use]
    pub fn build(module: &Module, links: &ModuleLinkTable) -> Self {
        let _ = links;
        Self::build_inner(module).0
    }

    fn build_inner(module: &Module) -> (Self, usize, usize) {
        let (idx, stats) = Self::build_with_stats(module);
        (idx, stats.frame_count, stats.env_trie_nodes)
    }

    fn build_with_stats(module: &Module) -> (Self, LexBuildStats) {
        let n_funcs = module.functions.len();
        let n_blocks = module.blocks.len();
        let n_values = module.values.len();
        if n_funcs == 0 || n_blocks == 0 {
            return (Self::empty(), LexBuildStats::default());
        }

        let const_methods = ConstMethodIndex::build(&module.consts);

        // 1. Sparse closure-value propagation (`val_funcs`) backed by hash-consed
        //    Patricia bit-trees (`func_dag`): 4 bytes (`u32` trie root) per function
        //    `ValueId`, `O(1)` root sharing across `Mov`, and balanced pairwise
        //    `union_tries_many` across wide `Phi`s.
        let mut func_dag = EnvDag::new(0);
        let mut val_funcs: DetHashMap<ValueId, u32> = DetHashMap::default();
        let mut seeded_vals: Vec<ValueId> = Vec::new();
        let mut fwd_edges: Vec<(ValueId, ValueId)> = Vec::new();

        for (vi, val) in module.values.iter().enumerate() {
            if let ValueDef::Const(cid) = val.def
                && let Some(ConstView::MethodRef { func, .. }) = module.consts.get(cid)
                && func.index() < n_funcs
            {
                let vid = ValueId::new(vi as u32);
                let tid = func_dag.singleton_trie(func.raw());
                val_funcs.insert(vid, tid);
                seeded_vals.push(vid);
            }
        }
        for fd in &module.functions {
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::DefineFunc {
                            body,
                            env: EnvBase::Current,
                            ..
                        } => {
                            if let Some(res) = inst.result
                                && res.index() < n_values
                                && body.index() < n_funcs
                            {
                                let tid = func_dag.singleton_trie(body.raw());
                                if let Some(prev) = val_funcs.get_mut(&res) {
                                    *prev = func_dag.union_tries(*prev, tid);
                                } else {
                                    val_funcs.insert(res, tid);
                                    seeded_vals.push(res);
                                }
                            }
                        }
                        Op::LoadConst(cid) => {
                            if let Some(ConstView::MethodRef { func, .. }) = module.consts.get(*cid)
                                && let Some(res) = inst.result
                                && res.index() < n_values
                                && func.index() < n_funcs
                            {
                                let tid = func_dag.singleton_trie(func.raw());
                                if let Some(prev) = val_funcs.get_mut(&res) {
                                    *prev = func_dag.union_tries(*prev, tid);
                                } else {
                                    val_funcs.insert(res, tid);
                                    seeded_vals.push(res);
                                }
                            }
                        }
                        Op::Mov { src }
                        | Op::AllocClosure { func: src }
                        | Op::CreateGenerator { func: src }
                        | Op::CreateAsyncGenerator { func: src }
                        | Op::DefineMethod { func: src, .. } => {
                            if let Some(res) = inst.result
                                && src.index() < n_values
                                && res.index() < n_values
                            {
                                fwd_edges.push((*src, res));
                            }
                        }
                        Op::Phi { entries } => {
                            if let Some(res) = inst.result
                                && res.index() < n_values
                            {
                                for entry in entries {
                                    if entry.value.index() < n_values {
                                        fwd_edges.push((entry.value, res));
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        if !val_funcs.is_empty() && !fwd_edges.is_empty() {
            fwd_edges.sort_unstable();
            fwd_edges.dedup();

            // Discover the closure-value subgraph reachable forward from
            // `seeded_vals` along `fwd_edges` (`O(|V_reach| + |E_reach|)` CSR).
            let mut reach_vals: Vec<ValueId> = seeded_vals;
            let mut reach_id: DetHashMap<ValueId, u32> = DetHashMap::default();
            reach_id.reserve(reach_vals.len());
            for (idx, &v) in reach_vals.iter().enumerate() {
                reach_id.insert(v, idx as u32);
            }
            let mut reach_adj_offsets: Vec<usize> = Vec::with_capacity(reach_vals.len() + 1);
            reach_adj_offsets.push(0);
            let mut reach_adj_targets: Vec<u32> = Vec::new();
            let mut q_idx = 0usize;
            while q_idx < reach_vals.len() {
                let src = reach_vals[q_idx];
                let mut e_idx = fwd_edges.partition_point(|&(s, _)| s < src);
                while e_idx < fwd_edges.len() && fwd_edges[e_idx].0 == src {
                    let dst = fwd_edges[e_idx].1;
                    e_idx += 1;
                    if dst == src {
                        continue;
                    }
                    let dst_dense = match reach_id.get(&dst) {
                        Some(&id) => id,
                        None => {
                            let id = reach_vals.len() as u32;
                            reach_vals.push(dst);
                            reach_id.insert(dst, id);
                            id
                        }
                    };
                    reach_adj_targets.push(dst_dense);
                }
                reach_adj_offsets.push(reach_adj_targets.len());
                q_idx += 1;
            }
            drop((reach_id, fwd_edges));

            // Condense the reachable subgraph with iterative Tarjan SCC and
            // evaluate each SCC once in topological source-to-sink order via a
            // single balanced `func_dag.union_tries_many` call (`0` partial tries).
            if !reach_adj_targets.is_empty() {
                let sccs = tarjan_scc(reach_vals.len(), |u| {
                    let s = reach_adj_offsets[u as usize];
                    let e = reach_adj_offsets[u as usize + 1];
                    reach_adj_targets[s..e].iter().copied()
                });
                let n_sccs = sccs.len();
                let mut scc_of = vec![0u32; reach_vals.len()];
                for (si, comp) in sccs.iter().enumerate() {
                    let si_u32 = si as u32;
                    for &u in comp {
                        scc_of[u as usize] = si_u32;
                    }
                }
                let mut scc_inputs: Vec<Vec<u32>> = vec![Vec::new(); n_sccs];
                let mut last_pushed_from: Vec<u32> = vec![u32::MAX; n_sccs];
                for si in (0..n_sccs).rev() {
                    let mut inputs = std::mem::take(&mut scc_inputs[si]);
                    for &u in &sccs[si] {
                        if let Some(&seed_tid) = val_funcs.get(&reach_vals[u as usize]) {
                            inputs.push(seed_tid);
                        }
                    }
                    let Some(scc_tid) = func_dag.union_tries_many(&inputs) else {
                        continue;
                    };
                    let si_u32 = si as u32;
                    for &u in &sccs[si] {
                        val_funcs.insert(reach_vals[u as usize], scc_tid);
                        let s = reach_adj_offsets[u as usize];
                        let e = reach_adj_offsets[u as usize + 1];
                        for &w in &reach_adj_targets[s..e] {
                            let succ_si = scc_of[w as usize] as usize;
                            if succ_si != si && last_pushed_from[succ_si] != si_u32 {
                                last_pushed_from[succ_si] = si_u32;
                                scc_inputs[succ_si].push(scc_tid);
                            }
                        }
                    }
                }
            }
        } else {
            drop((seeded_vals, fwd_edges));
        }

        // 2. Single scan per function classifying:
        //    - `has_enclosing_creator[ci]`: whether `ci` is captured/created by any outer function,
        //    - `func_has_child_creator[fi]`: whether `fi` creates any child function (`!= fid`),
        //    - `func_has_lex_queries[fi]`: whether `fi` contains `GetLexVar` / `PutLexVar` / `*Private`,
        //    - `func_has_ssa_env[fi]`: whether `fi` uses `GetEnv` or `EnvBase::Value`.
        //    Multi-method `ConstId`s and multi-target `func_dag` tries are expanded at
        //    most once across the entire module via `seen_const_in_step2` / `seen_trie_in_step2`.
        let mut has_enclosing_creator = vec![false; n_funcs];
        let mut func_has_child_creator = vec![false; n_funcs];
        let mut func_has_lex_queries = vec![false; n_funcs];
        let mut func_has_ssa_env = vec![false; n_funcs];
        let mut func_exc_maps: Vec<Option<ExceptionHandlerMap>> = Vec::with_capacity(n_funcs);
        let mut func_rpos: Vec<Vec<BlockId>> = Vec::with_capacity(n_funcs);
        let mut seen_const_in_step2 = BitSet::new(const_methods.pool_len());
        let mut partial_const_self: DetHashMap<ConstId, FuncId> = DetHashMap::default();
        let mut seen_trie_in_step2 = BitSet::new(func_dag.trie_nodes.len());
        let mut partial_trie_self: DetHashMap<u32, FuncId> = DetHashMap::default();
        let mut any_lex_queries_in_module = false;

        let mark_direct_child =
            |enclosing: &mut [bool], child_fid: FuncId, fid: FuncId, has_creator: &mut bool| {
                let ci = child_fid.index();
                if ci < n_funcs && child_fid != fid {
                    enclosing[ci] = true;
                    *has_creator = true;
                }
            };
        let mut mark_const_hub =
            |enclosing: &mut [bool], cid: ConstId, fid: FuncId, has_creator: &mut bool| {
                let methods = const_methods.get(cid);
                let valid_end = methods.partition_point(|f| f.index() < n_funcs);
                let valid = &methods[..valid_end];
                match valid {
                    [] => {}
                    [only] => {
                        if *only != fid {
                            enclosing[only.index()] = true;
                            *has_creator = true;
                        }
                    }
                    _ => {
                        *has_creator = true;
                        let c_idx = cid.index();
                        if !seen_const_in_step2.contains(c_idx) {
                            if let Some(&prev_self) = partial_const_self.get(&cid) {
                                if prev_self != fid {
                                    enclosing[prev_self.index()] = true;
                                    seen_const_in_step2.set(c_idx);
                                }
                            } else if valid.binary_search(&fid).is_err() {
                                seen_const_in_step2.set(c_idx);
                                for &child_fid in valid {
                                    enclosing[child_fid.index()] = true;
                                }
                            } else {
                                partial_const_self.insert(cid, fid);
                                for &child_fid in valid {
                                    if child_fid != fid {
                                        enclosing[child_fid.index()] = true;
                                    }
                                }
                            }
                        }
                    }
                }
            };
        let mut mark_trie_hub =
            |enclosing: &mut [bool], tid: u32, fid: FuncId, has_creator: &mut bool| {
                if let Some(only_raw) = func_dag.trie_single_key(tid) {
                    let only = FuncId::new(only_raw);
                    if only != fid {
                        enclosing[only.index()] = true;
                        *has_creator = true;
                    }
                } else {
                    *has_creator = true;
                    let t_idx = tid as usize;
                    if !seen_trie_in_step2.contains(t_idx) {
                        if let Some(&prev_self) = partial_trie_self.get(&tid) {
                            if prev_self != fid {
                                enclosing[prev_self.index()] = true;
                                seen_trie_in_step2.set(t_idx);
                            }
                        } else if !func_dag.trie_contains_key(tid, fid.raw()) {
                            seen_trie_in_step2.set(t_idx);
                            func_dag.for_each_trie_key(tid, |raw| {
                                enclosing[raw as usize] = true;
                            });
                        } else {
                            partial_trie_self.insert(tid, fid);
                            func_dag.for_each_trie_key(tid, |raw| {
                                if raw != fid.raw() {
                                    enclosing[raw as usize] = true;
                                }
                            });
                        }
                    }
                }
            };

        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if fd.blocks.is_empty() {
                func_exc_maps.push(None);
                func_rpos.push(Vec::new());
                continue;
            }
            let mut has_creator = false;
            let mut has_queries = false;
            let mut has_ssa_env = false;
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::GetEnv { .. }
                        | Op::NewLexEnv {
                            parent: EnvBase::Value(_),
                            ..
                        }
                        | Op::NewLexEnvWithName {
                            parent: EnvBase::Value(_),
                            ..
                        }
                        | Op::DefineFunc {
                            env: EnvBase::Value(_),
                            ..
                        } => {
                            has_ssa_env = true;
                        }
                        Op::GetLexVar { env, .. } | Op::PutLexVar { env, .. } => {
                            has_queries = true;
                            if matches!(env, EnvBase::Value(_)) {
                                has_ssa_env = true;
                            }
                        }
                        Op::LoadPrivate { .. }
                        | Op::StorePrivate { .. }
                        | Op::DefinePrivate { .. } => {
                            has_queries = true;
                        }
                        _ => {}
                    }
                    match &inst.op {
                        Op::DefineFunc { body, .. } => {
                            mark_direct_child(
                                &mut has_enclosing_creator,
                                *body,
                                fid,
                                &mut has_creator,
                            );
                        }
                        Op::AllocClosure { func }
                        | Op::CreateGenerator { func }
                        | Op::CreateAsyncGenerator { func }
                        | Op::DefineMethod { func, .. } => {
                            if let Some(&tid) = val_funcs.get(func) {
                                mark_trie_hub(
                                    &mut has_enclosing_creator,
                                    tid,
                                    fid,
                                    &mut has_creator,
                                );
                            }
                        }
                        Op::DefineGetterSetterByValue { getter, setter, .. } => {
                            if let Some(&tid) = val_funcs.get(getter) {
                                mark_trie_hub(
                                    &mut has_enclosing_creator,
                                    tid,
                                    fid,
                                    &mut has_creator,
                                );
                            }
                            if let Some(&tid) = val_funcs.get(setter) {
                                mark_trie_hub(
                                    &mut has_enclosing_creator,
                                    tid,
                                    fid,
                                    &mut has_creator,
                                );
                            }
                        }
                        Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                            mark_direct_child(
                                &mut has_enclosing_creator,
                                cls.ctor,
                                fid,
                                &mut has_creator,
                            );
                            mark_const_hub(
                                &mut has_enclosing_creator,
                                cls.members,
                                fid,
                                &mut has_creator,
                            );
                        }
                        Op::AllocObject { shape } | Op::AllocArray { shape: Some(shape) } => {
                            mark_const_hub(
                                &mut has_enclosing_creator,
                                *shape,
                                fid,
                                &mut has_creator,
                            );
                        }
                        _ => {}
                    }
                }
            }
            func_has_child_creator[fi] = has_creator;
            func_has_lex_queries[fi] = has_queries;
            func_has_ssa_env[fi] = has_ssa_env;
            any_lex_queries_in_module |= has_queries;

            if !has_creator && !has_queries {
                func_exc_maps.push(None);
                func_rpos.push(Vec::new());
                continue;
            }
            let exc_map = ExceptionHandlerMap::build(module, fid);
            let valid_entry = fd.blocks.iter().copied().find(|b| b.index() < n_blocks);
            let mut rpo = match valid_entry {
                Some(entry) => compute_rpo_with(entry, &fd.blocks, |b| match &exc_map {
                    Some(em) => augmented_succs_throwing(module, em, b),
                    None => block_succs(module, b),
                }),
                None => Vec::new(),
            };
            rpo.retain(|b| b.index() < n_blocks);
            func_exc_maps.push(exc_map);
            func_rpos.push(rpo);
        }
        drop((
            seen_const_in_step2,
            partial_const_self,
            seen_trie_in_step2,
            partial_trie_self,
        ));

        if !any_lex_queries_in_module {
            return (
                Self::empty(),
                LexBuildStats {
                    #[cfg(test)]
                    func_trie_nodes: func_dag.retained_trie_node_count(),
                    ..LexBuildStats::default()
                },
            );
        }

        let mut dag = EnvDag::new(u32::try_from(module.insts.len()).unwrap_or(u32::MAX / 2));
        let mut entry_env: Vec<StaticEnvState> = (0..n_funcs)
            .map(|fi| {
                if has_enclosing_creator[fi] {
                    StaticEnvState::default()
                } else {
                    StaticEnvState::root_for_func(&mut dag, FuncId::new(fi as u32))
                }
            })
            .collect();

        // Single module-wide dense RPO index table bounded strictly by
        // `module.blocks.len()` (`u32::MAX` = unmapped; zero per-function `HashMap`),
        // plus reusable `O(1)` successor-deduplication stamp vectors.
        let mut block_to_rpo_idx: Vec<u32> = vec![u32::MAX; n_blocks];
        let mut norm_seen_stamp: Vec<u32> = Vec::new();
        let mut exc_seen_stamp: Vec<u32> = Vec::new();
        let mut stamp_counter: u32 = 0;

        let lookup_val_env = |val_env: &DetHashMap<ValueId, ChainId>, v: ValueId| -> ChainId {
            if let Some(&c) = val_env.get(&v) {
                return c;
            }
            match module.value(v).map(|val| val.def) {
                Some(ValueDef::Inst(def_iid)) => match module.inst(def_iid).map(|i| &i.op) {
                    Some(
                        Op::NewLexEnv { .. }
                        | Op::NewLexEnvWithName { .. }
                        | Op::GetEnv { .. }
                        | Op::Mov { .. }
                        | Op::Phi { .. },
                    ) => ChainId::BOTTOM,
                    _ => ChainId::UNKNOWN,
                },
                _ => ChainId::UNKNOWN,
            }
        };

        let mut solve_intraprocedural =
            |dag: &mut EnvDag,
             rpo: &[BlockId],
             exc_map: Option<&ExceptionHandlerMap>,
             has_ssa_env: bool,
             init_entry: StaticEnvState|
             -> (Vec<StaticEnvState>, DetHashMap<ValueId, ChainId>) {
                let n_blks = rpo.len();
                let mut block_in = vec![StaticEnvState::default(); n_blks];
                let mut val_env: DetHashMap<ValueId, ChainId> = DetHashMap::default();
                if n_blks == 0 {
                    return (block_in, val_env);
                }
                for (bi, &b) in rpo.iter().enumerate() {
                    if let Some(slot) = block_to_rpo_idx.get_mut(b.index()) {
                        *slot = bi as u32;
                    }
                }
                if norm_seen_stamp.len() < n_blks {
                    norm_seen_stamp.resize(n_blks, 0);
                }
                if exc_seen_stamp.len() < n_blks {
                    exc_seen_stamp.resize(n_blks, 0);
                }

                let mut norm_succs: Vec<Vec<u32>> = vec![Vec::new(); n_blks];
                let mut norm_preds: Vec<Vec<u32>> = vec![Vec::new(); n_blks];
                let mut exc_succs: Vec<Vec<u32>> = vec![Vec::new(); n_blks];
                let mut exc_preds: Vec<Vec<u32>> = vec![Vec::new(); n_blks];
                for (bi, &b) in rpo.iter().enumerate() {
                    let bi_u32 = bi as u32;
                    stamp_counter = stamp_counter.wrapping_add(1);
                    if stamp_counter == 0 {
                        norm_seen_stamp.fill(0);
                        exc_seen_stamp.fill(0);
                        stamp_counter = 1;
                    }
                    let stamp = stamp_counter;
                    for sb in block_succs(module, b) {
                        if let Some(&sbi) = block_to_rpo_idx.get(sb.index())
                            && sbi != u32::MAX
                            && norm_seen_stamp[sbi as usize] != stamp
                        {
                            norm_seen_stamp[sbi as usize] = stamp;
                            norm_succs[bi].push(sbi);
                            norm_preds[sbi as usize].push(bi_u32);
                        }
                    }
                    if let Some(em) = exc_map {
                        for &hb in em.handlers_of(b) {
                            if let Some(&hbi) = block_to_rpo_idx.get(hb.index())
                                && hbi != u32::MAX
                                && exc_seen_stamp[hbi as usize] != stamp
                            {
                                exc_seen_stamp[hbi as usize] = stamp;
                                exc_succs[bi].push(hbi);
                                exc_preds[hbi as usize].push(bi_u32);
                            }
                        }
                    }
                }

                let mut val_use_blocks: DetHashMap<ValueId, Vec<u32>> = DetHashMap::default();
                if has_ssa_env {
                    let push_use_blk =
                        |map: &mut DetHashMap<ValueId, Vec<u32>>, v: ValueId, bi_u32: u32| {
                            let list = map.entry(v).or_default();
                            if list.last() != Some(&bi_u32) {
                                list.push(bi_u32);
                            }
                        };
                    for (bi, &b) in rpo.iter().enumerate() {
                        let bi_u32 = bi as u32;
                        let Some(bb) = module.block(b) else { continue };
                        for &iid in &bb.insts {
                            let Some(inst) = module.inst(iid) else {
                                continue;
                            };
                            match &inst.op {
                                Op::NewLexEnv {
                                    parent: EnvBase::Value(pv),
                                    ..
                                }
                                | Op::NewLexEnvWithName {
                                    parent: EnvBase::Value(pv),
                                    ..
                                }
                                | Op::GetEnv {
                                    env: EnvBase::Value(pv),
                                    ..
                                }
                                | Op::Mov { src: pv } => {
                                    push_use_blk(&mut val_use_blocks, *pv, bi_u32);
                                }
                                Op::Phi { entries } => {
                                    for entry in entries {
                                        push_use_blk(&mut val_use_blocks, entry.value, bi_u32);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }

                let mut block_out = vec![StaticEnvState::default(); n_blks];
                let mut block_throw_out = vec![StaticEnvState::default(); n_blks];
                block_in[0] = init_entry;
                let mut in_work = vec![true; n_blks];
                let mut work: VecDeque<usize> = (0..n_blks).collect();

                let mut join_plain_buf: Vec<ChainId> = Vec::new();
                let mut join_sendable_buf: Vec<ChainId> = Vec::new();
                let mut join_patch_buf: Vec<ChainId> = Vec::new();
                let mut throw_plain_buf: Vec<ChainId> = Vec::new();
                let mut throw_sendable_buf: Vec<ChainId> = Vec::new();
                let mut throw_patch_buf: Vec<ChainId> = Vec::new();
                let mut phi_chains_buf: Vec<ChainId> = Vec::new();
                let mut changed_vals_buf: Vec<ValueId> = Vec::new();

                while let Some(bi) = work.pop_front() {
                    in_work[bi] = false;
                    join_plain_buf.clear();
                    join_sendable_buf.clear();
                    join_patch_buf.clear();
                    join_plain_buf.push(block_in[bi].plain);
                    join_sendable_buf.push(block_in[bi].sendable);
                    join_patch_buf.push(block_in[bi].patch);
                    if bi == 0 {
                        join_plain_buf.push(init_entry.plain);
                        join_sendable_buf.push(init_entry.sendable);
                        join_patch_buf.push(init_entry.patch);
                    }
                    for &p in &norm_preds[bi] {
                        let ps = block_out[p as usize];
                        join_plain_buf.push(ps.plain);
                        join_sendable_buf.push(ps.sendable);
                        join_patch_buf.push(ps.patch);
                    }
                    for &ep in &exc_preds[bi] {
                        let ts = block_throw_out[ep as usize];
                        join_plain_buf.push(ts.plain);
                        join_sendable_buf.push(ts.sendable);
                        join_patch_buf.push(ts.patch);
                    }
                    block_in[bi] = StaticEnvState {
                        plain: dag.join_chains_many(&join_plain_buf),
                        sendable: dag.join_chains_many(&join_sendable_buf),
                        patch: dag.join_chains_many(&join_patch_buf),
                    };

                    let b = rpo[bi];
                    let mut state = block_in[bi];
                    changed_vals_buf.clear();
                    let has_exc_succs = !exc_succs[bi].is_empty();
                    if has_exc_succs {
                        throw_plain_buf.clear();
                        throw_sendable_buf.clear();
                        throw_patch_buf.clear();
                        throw_plain_buf.push(block_throw_out[bi].plain);
                        throw_sendable_buf.push(block_throw_out[bi].sendable);
                        throw_patch_buf.push(block_throw_out[bi].patch);
                    }
                    if let Some(bb) = module.block(b) {
                        for &iid in &bb.insts {
                            let Some(inst) = module.inst(iid) else {
                                continue;
                            };
                            if has_exc_succs
                                && !inst.op.is_phi()
                                && inst.op.effects_in(module).may_throw
                            {
                                throw_plain_buf.push(state.plain);
                                throw_sendable_buf.push(state.sendable);
                                throw_patch_buf.push(state.patch);
                            }
                            match &inst.op {
                                Op::NewLexEnv { parent, kind, .. } => match *parent {
                                    EnvBase::Current => {
                                        let slot = state.chain_mut(*kind);
                                        *slot = dag.push_key(*slot, StaticEnvKey::Inst(iid));
                                        if has_ssa_env && let Some(res) = inst.result {
                                            let next = state.chain(*kind);
                                            let entry =
                                                val_env.entry(res).or_insert(ChainId::BOTTOM);
                                            if dag.join_chain_into(entry, next) {
                                                changed_vals_buf.push(res);
                                            }
                                        }
                                    }
                                    EnvBase::Value(pv) => {
                                        if has_ssa_env && let Some(res) = inst.result {
                                            let base = lookup_val_env(&val_env, pv);
                                            let next = dag.push_key(base, StaticEnvKey::Inst(iid));
                                            let entry =
                                                val_env.entry(res).or_insert(ChainId::BOTTOM);
                                            if dag.join_chain_into(entry, next) {
                                                changed_vals_buf.push(res);
                                            }
                                        }
                                    }
                                },
                                Op::NewLexEnvWithName { parent, .. } => match *parent {
                                    EnvBase::Current => {
                                        let slot = state.chain_mut(LexEnvKind::Plain);
                                        *slot = dag.push_key(*slot, StaticEnvKey::Inst(iid));
                                        if has_ssa_env && let Some(res) = inst.result {
                                            let next = state.chain(LexEnvKind::Plain);
                                            let entry =
                                                val_env.entry(res).or_insert(ChainId::BOTTOM);
                                            if dag.join_chain_into(entry, next) {
                                                changed_vals_buf.push(res);
                                            }
                                        }
                                    }
                                    EnvBase::Value(pv) => {
                                        if has_ssa_env && let Some(res) = inst.result {
                                            let base = lookup_val_env(&val_env, pv);
                                            let next = dag.push_key(base, StaticEnvKey::Inst(iid));
                                            let entry =
                                                val_env.entry(res).or_insert(ChainId::BOTTOM);
                                            if dag.join_chain_into(entry, next) {
                                                changed_vals_buf.push(res);
                                            }
                                        }
                                    }
                                },
                                Op::PopLexEnv => {
                                    let slot = state.chain_mut(LexEnvKind::Plain);
                                    *slot = dag.pop_frame(*slot);
                                }
                                Op::GetEnv { env, level } if has_ssa_env => {
                                    if let Some(res) = inst.result {
                                        let base = match *env {
                                            EnvBase::Current => state.chain(LexEnvKind::Plain),
                                            EnvBase::Value(ev) => lookup_val_env(&val_env, ev),
                                        };
                                        let hopped = dag.hopped(base, *level as usize);
                                        let entry = val_env.entry(res).or_insert(ChainId::BOTTOM);
                                        if dag.join_chain_into(entry, hopped) {
                                            changed_vals_buf.push(res);
                                        }
                                    }
                                }
                                Op::Mov { src } if has_ssa_env => {
                                    if let Some(res) = inst.result {
                                        let src_chain = lookup_val_env(&val_env, *src);
                                        let entry = val_env.entry(res).or_insert(ChainId::BOTTOM);
                                        if dag.join_chain_into(entry, src_chain) {
                                            changed_vals_buf.push(res);
                                        }
                                    }
                                }
                                Op::Phi { entries } if has_ssa_env => {
                                    if let Some(res) = inst.result {
                                        let prev =
                                            val_env.get(&res).copied().unwrap_or(ChainId::BOTTOM);
                                        let next = if entries.is_empty() {
                                            dag.join_chains(prev, ChainId::UNKNOWN)
                                        } else {
                                            phi_chains_buf.clear();
                                            phi_chains_buf.push(prev);
                                            for phi_entry in entries {
                                                phi_chains_buf.push(lookup_val_env(
                                                    &val_env,
                                                    phi_entry.value,
                                                ));
                                            }
                                            dag.join_chains_many(&phi_chains_buf)
                                        };
                                        if next != prev {
                                            val_env.insert(res, next);
                                            changed_vals_buf.push(res);
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    if has_exc_succs {
                        let next_throw = StaticEnvState {
                            plain: dag.join_chains_many(&throw_plain_buf),
                            sendable: dag.join_chains_many(&throw_sendable_buf),
                            patch: dag.join_chains_many(&throw_patch_buf),
                        };
                        if next_throw != block_throw_out[bi] {
                            block_throw_out[bi] = next_throw;
                            for &hbi_u32 in &exc_succs[bi] {
                                let hbi = hbi_u32 as usize;
                                if !in_work[hbi] {
                                    in_work[hbi] = true;
                                    work.push_back(hbi);
                                }
                            }
                        }
                    }
                    let next_out = StaticEnvState {
                        plain: dag.join_chains(block_out[bi].plain, state.plain),
                        sendable: dag.join_chains(block_out[bi].sendable, state.sendable),
                        patch: dag.join_chains(block_out[bi].patch, state.patch),
                    };
                    if next_out != block_out[bi] {
                        block_out[bi] = next_out;
                        for &sbi_u32 in &norm_succs[bi] {
                            let sbi = sbi_u32 as usize;
                            if !in_work[sbi] {
                                in_work[sbi] = true;
                                work.push_back(sbi);
                            }
                        }
                    }
                    for v in changed_vals_buf.drain(..) {
                        if let Some(use_blks) = val_use_blocks.get(&v) {
                            for &ubi_u32 in use_blks {
                                let ubi = ubi_u32 as usize;
                                if !in_work[ubi] {
                                    in_work[ubi] = true;
                                    work.push_back(ubi);
                                }
                            }
                        }
                    }
                }
                for &b in rpo {
                    if let Some(slot) = block_to_rpo_idx.get_mut(b.index()) {
                        *slot = u32::MAX;
                    }
                }
                (block_in, val_env)
            };

        // 3. Interprocedural fixed-point propagation over creator functions,
        //    joining captured `StaticEnvState`s incrementally on the fly (`O(1)`
        //    space per child/hub) and factoring multi-target captures through
        //    bipartite `ConstId` and `FuncTrieId` hubs.
        type CachedSolve = (
            StaticEnvState,
            Vec<StaticEnvState>,
            DetHashMap<ValueId, ChainId>,
        );

        let mut cached_solved: Vec<Option<CachedSolve>> = (0..n_funcs).map(|_| None).collect();
        let mut pending_func_captures: DetHashMap<FuncId, StateJoinAcc> = DetHashMap::default();
        let mut touched_children: Vec<FuncId> = Vec::new();
        let mut const_entry_env: DetHashMap<ConstId, HubCaptureState> = DetHashMap::default();
        let mut wave_const_captures: DetHashMap<ConstId, WaveHubCapture> = DetHashMap::default();
        let mut touched_consts: Vec<ConstId> = Vec::new();
        let mut trie_entry_env: DetHashMap<u32, HubCaptureState> = DetHashMap::default();
        let mut wave_trie_captures: DetHashMap<u32, WaveHubCapture> = DetHashMap::default();
        let mut touched_tries: Vec<u32> = Vec::new();
        let mut trie_members_scratch: Vec<FuncId> = Vec::new();

        let record_func_capture = |dag: &mut EnvDag,
                                   pending: &mut DetHashMap<FuncId, StateJoinAcc>,
                                   touched: &mut Vec<FuncId>,
                                   child_fid: FuncId,
                                   inc: StaticEnvState| {
            let ci = child_fid.index();
            if ci >= n_funcs || inc.is_bottom() {
                return;
            }
            let slot = pending.entry(child_fid).or_insert_with(|| {
                touched.push(child_fid);
                StateJoinAcc::default()
            });
            slot.push(dag, inc);
        };

        let mut fn_queue: VecDeque<FuncId> = VecDeque::new();
        let mut in_fn_queue = vec![false; n_funcs];
        for fi in 0..n_funcs {
            if !has_enclosing_creator[fi] && func_has_child_creator[fi] {
                in_fn_queue[fi] = true;
                fn_queue.push_back(FuncId::new(fi as u32));
            }
        }
        // Also seed any SCC of mutually-capturing functions that has no external root.
        for fi in 0..n_funcs {
            if func_has_child_creator[fi] && !in_fn_queue[fi] {
                in_fn_queue[fi] = true;
                fn_queue.push_back(FuncId::new(fi as u32));
            }
        }

        while !fn_queue.is_empty() {
            let wave_len = fn_queue.len();
            {
                let mut record_const_capture =
                    |dag: &mut EnvDag,
                     pending_fn: &mut DetHashMap<FuncId, StateJoinAcc>,
                     touched_fn: &mut Vec<FuncId>,
                     cid: ConstId,
                     fid: FuncId,
                     state: StaticEnvState| {
                        if state.is_bottom() {
                            return;
                        }
                        let methods = const_methods.get(cid);
                        let valid_end = methods.partition_point(|f| f.index() < n_funcs);
                        let valid = &methods[..valid_end];
                        match valid {
                            [] => {}
                            [only] => {
                                if *only != fid {
                                    record_func_capture(dag, pending_fn, touched_fn, *only, state);
                                }
                            }
                            _ => {
                                let in_hub = valid.binary_search(&fid).is_ok();
                                let hub = wave_const_captures.entry(cid).or_insert_with(|| {
                                    touched_consts.push(cid);
                                    WaveHubCapture::default()
                                });
                                hub.record_site(dag, fid, in_hub, state);
                            }
                        }
                    };
                let mut record_trie_capture =
                    |dag: &mut EnvDag,
                     pending_fn: &mut DetHashMap<FuncId, StateJoinAcc>,
                     touched_fn: &mut Vec<FuncId>,
                     tid: u32,
                     fid: FuncId,
                     state: StaticEnvState| {
                        if state.is_bottom() {
                            return;
                        }
                        if let Some(only_raw) = func_dag.trie_single_key(tid) {
                            let only = FuncId::new(only_raw);
                            if only != fid {
                                record_func_capture(dag, pending_fn, touched_fn, only, state);
                            }
                        } else {
                            let in_hub = func_dag.trie_contains_key(tid, fid.raw());
                            let hub = wave_trie_captures.entry(tid).or_insert_with(|| {
                                touched_tries.push(tid);
                                WaveHubCapture::default()
                            });
                            hub.record_site(dag, fid, in_hub, state);
                        }
                    };

                for _ in 0..wave_len {
                    let Some(fid) = fn_queue.pop_front() else {
                        break;
                    };
                    let fi = fid.index();
                    in_fn_queue[fi] = false;
                    let rpo = &func_rpos[fi];
                    if rpo.is_empty() {
                        continue;
                    }
                    let solved_entry = entry_env[fi];
                    let (block_in, val_env) = solve_intraprocedural(
                        &mut dag,
                        rpo,
                        func_exc_maps[fi].as_ref(),
                        func_has_ssa_env[fi],
                        solved_entry,
                    );
                    for (bi, &b) in rpo.iter().enumerate() {
                        let mut state = block_in[bi];
                        let Some(bb) = module.block(b) else { continue };
                        for &iid in &bb.insts {
                            let Some(inst) = module.inst(iid) else {
                                continue;
                            };
                            match &inst.op {
                                Op::NewLexEnv {
                                    parent: EnvBase::Current,
                                    kind,
                                    ..
                                } => {
                                    let slot = state.chain_mut(*kind);
                                    *slot = dag.push_key(*slot, StaticEnvKey::Inst(iid));
                                }
                                Op::NewLexEnvWithName {
                                    parent: EnvBase::Current,
                                    ..
                                } => {
                                    let slot = state.chain_mut(LexEnvKind::Plain);
                                    *slot = dag.push_key(*slot, StaticEnvKey::Inst(iid));
                                }
                                Op::PopLexEnv => {
                                    let slot = state.chain_mut(LexEnvKind::Plain);
                                    *slot = dag.pop_frame(*slot);
                                }
                                _ => {}
                            }
                            match &inst.op {
                                Op::DefineFunc {
                                    body,
                                    env: EnvBase::Value(ev),
                                    ..
                                } => {
                                    if *body != fid {
                                        let ev_chain = lookup_val_env(&val_env, *ev);
                                        record_func_capture(
                                            &mut dag,
                                            &mut pending_func_captures,
                                            &mut touched_children,
                                            *body,
                                            StaticEnvState {
                                                plain: ev_chain,
                                                sendable: ev_chain,
                                                patch: ChainId::BOTTOM,
                                            },
                                        );
                                    }
                                }
                                Op::DefineFunc {
                                    body,
                                    env: EnvBase::Current,
                                    ..
                                } => {
                                    if *body != fid {
                                        record_func_capture(
                                            &mut dag,
                                            &mut pending_func_captures,
                                            &mut touched_children,
                                            *body,
                                            state,
                                        );
                                    }
                                }
                                Op::AllocClosure { func }
                                | Op::CreateGenerator { func }
                                | Op::CreateAsyncGenerator { func }
                                | Op::DefineMethod { func, .. } => {
                                    if let Some(&tid) = val_funcs.get(func) {
                                        record_trie_capture(
                                            &mut dag,
                                            &mut pending_func_captures,
                                            &mut touched_children,
                                            tid,
                                            fid,
                                            state,
                                        );
                                    }
                                }
                                Op::DefineGetterSetterByValue { getter, setter, .. } => {
                                    if let Some(&tid) = val_funcs.get(getter) {
                                        record_trie_capture(
                                            &mut dag,
                                            &mut pending_func_captures,
                                            &mut touched_children,
                                            tid,
                                            fid,
                                            state,
                                        );
                                    }
                                    if let Some(&tid) = val_funcs.get(setter) {
                                        record_trie_capture(
                                            &mut dag,
                                            &mut pending_func_captures,
                                            &mut touched_children,
                                            tid,
                                            fid,
                                            state,
                                        );
                                    }
                                }
                                Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                                    if cls.ctor != fid {
                                        record_func_capture(
                                            &mut dag,
                                            &mut pending_func_captures,
                                            &mut touched_children,
                                            cls.ctor,
                                            state,
                                        );
                                    }
                                    record_const_capture(
                                        &mut dag,
                                        &mut pending_func_captures,
                                        &mut touched_children,
                                        cls.members,
                                        fid,
                                        state,
                                    );
                                }
                                Op::AllocObject { shape }
                                | Op::AllocArray { shape: Some(shape) } => {
                                    record_const_capture(
                                        &mut dag,
                                        &mut pending_func_captures,
                                        &mut touched_children,
                                        *shape,
                                        fid,
                                        state,
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                    if func_has_lex_queries[fi] {
                        cached_solved[fi] = Some((solved_entry, block_in, val_env));
                    }
                }
            }

            touched_consts.sort_unstable();
            for cid in touched_consts.drain(..) {
                let Some(delta) = wave_const_captures.remove(&cid) else {
                    continue;
                };
                let hub = const_entry_env.entry(cid).or_default();
                if hub.merge_from(&mut dag, delta) {
                    let methods = const_methods.get(cid);
                    let valid_end = methods.partition_point(|f| f.index() < n_funcs);
                    hub.propagate_sorted_members(
                        &mut dag,
                        methods[..valid_end].iter().copied(),
                        |d, child_fid, inc| {
                            record_func_capture(
                                d,
                                &mut pending_func_captures,
                                &mut touched_children,
                                child_fid,
                                inc,
                            );
                        },
                    );
                }
            }

            touched_tries.sort_unstable();
            for tid in touched_tries.drain(..) {
                let Some(delta) = wave_trie_captures.remove(&tid) else {
                    continue;
                };
                let hub = trie_entry_env.entry(tid).or_default();
                if hub.merge_from(&mut dag, delta) {
                    trie_members_scratch.clear();
                    func_dag.for_each_trie_key(tid, |raw| {
                        trie_members_scratch.push(FuncId::new(raw));
                    });
                    hub.propagate_sorted_members(
                        &mut dag,
                        trie_members_scratch.iter().copied(),
                        |d, child_fid, inc| {
                            record_func_capture(
                                d,
                                &mut pending_func_captures,
                                &mut touched_children,
                                child_fid,
                                inc,
                            );
                        },
                    );
                }
            }

            touched_children.sort_unstable();
            for child_fid in touched_children.drain(..) {
                if let Some(acc) = pending_func_captures.remove(&child_fid) {
                    let ci = child_fid.index();
                    let next_state = acc.finish(&mut dag, entry_env[ci]);
                    if next_state != entry_env[ci] {
                        entry_env[ci] = next_state;
                        if func_has_child_creator[ci] && !in_fn_queue[ci] {
                            in_fn_queue[ci] = true;
                            fn_queue.push_back(child_fid);
                        }
                    }
                }
            }
        }
        #[cfg(test)]
        let func_trie_nodes = func_dag.retained_trie_node_count();
        drop((
            val_funcs,
            func_dag,
            const_methods,
            const_entry_env,
            wave_const_captures,
            trie_entry_env,
            wave_trie_captures,
            trie_members_scratch,
        ));

        // 4. Final extraction pass across functions with lexical/private queries,
        //    assigning canonical `u32` scope IDs in exact `(FuncId, RPO, InstId, StaticEnvKey)`
        //    first-touch order and deduplicating per-frame slices into flat pools.
        let mut key_to_id: BTreeMap<StaticEnvKey, u32> = BTreeMap::new();
        let mut intern_env_key = |key: StaticEnvKey| -> u32 {
            if let Some(&id) = key_to_id.get(&key) {
                return id;
            }
            let next = (key_to_id.len() as u64).min(u64::from(u32::MAX - 1)) as u32;
            key_to_id.insert(key, next);
            next
        };

        let mut inst_entries: DetHashMap<InstId, LexInstSlices> = DetHashMap::default();
        let mut env_id_pool: SliceInterner<u32> = SliceInterner::new();
        let mut explicit_site_pool: SliceInterner<InstId> = SliceInterner::new();
        let mut frame_lex_cache: Vec<Option<LexInstSlices>> = vec![None; dag.frame_count()];
        let mut frame_priv_cache: Vec<Option<PoolSlice>> = vec![None; dag.frame_count()];
        let mut ids_scratch: Vec<u32> = Vec::new();
        let mut sites_scratch: Vec<InstId> = Vec::new();

        for fi in 0..n_funcs {
            if !func_has_lex_queries[fi] {
                cached_solved[fi] = None;
                continue;
            }
            let rpo = &func_rpos[fi];
            if rpo.is_empty() {
                cached_solved[fi] = None;
                continue;
            }
            let fid = FuncId::new(fi as u32);
            let init_state = entry_env[fi].with_fallback_for_func(&mut dag, fid);
            let (block_in, val_env) = match cached_solved[fi].take() {
                Some((solved_entry, block_in, val_env)) if solved_entry == init_state => {
                    (block_in, val_env)
                }
                _ => solve_intraprocedural(
                    &mut dag,
                    rpo,
                    func_exc_maps[fi].as_ref(),
                    func_has_ssa_env[fi],
                    init_state,
                ),
            };
            if dag.frame_count() > frame_lex_cache.len() {
                frame_lex_cache.resize(dag.frame_count(), None);
                frame_priv_cache.resize(dag.frame_count(), None);
            }

            for (bi, &b) in rpo.iter().enumerate() {
                let mut state = block_in[bi];
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::NewLexEnv {
                            parent: EnvBase::Current,
                            kind,
                            ..
                        } => {
                            let slot = state.chain_mut(*kind);
                            *slot = dag.push_key(*slot, StaticEnvKey::Inst(iid));
                            if dag.frame_count() > frame_lex_cache.len() {
                                frame_lex_cache.resize(dag.frame_count(), None);
                                frame_priv_cache.resize(dag.frame_count(), None);
                            }
                        }
                        Op::NewLexEnvWithName {
                            parent: EnvBase::Current,
                            ..
                        } => {
                            let slot = state.chain_mut(LexEnvKind::Plain);
                            *slot = dag.push_key(*slot, StaticEnvKey::Inst(iid));
                            if dag.frame_count() > frame_lex_cache.len() {
                                frame_lex_cache.resize(dag.frame_count(), None);
                                frame_priv_cache.resize(dag.frame_count(), None);
                            }
                        }
                        Op::PopLexEnv => {
                            let slot = state.chain_mut(LexEnvKind::Plain);
                            *slot = dag.pop_frame(*slot);
                        }
                        Op::GetLexVar {
                            env, level, kind, ..
                        }
                        | Op::PutLexVar {
                            env, level, kind, ..
                        } => {
                            let chain_id = match *env {
                                EnvBase::Current => state.chain(*kind),
                                EnvBase::Value(ev) => lookup_val_env(&val_env, ev),
                            };
                            let lvl = *level as usize;
                            let frames = &dag.chain(chain_id).frames;
                            if lvl < frames.len() {
                                let frame_id = frames[frames.len() - 1 - lvl];
                                let slices = if let Some(cached) = frame_lex_cache[frame_id.index()]
                                {
                                    cached
                                } else {
                                    let computed = if let Some(trie_root) = frame_id.trie_id() {
                                        ids_scratch.clear();
                                        sites_scratch.clear();
                                        let mut saw_saturated = false;
                                        dag.for_each_frame_key(trie_root, |k| {
                                            if let StaticEnvKey::Inst(s) = k {
                                                sites_scratch.push(s);
                                            }
                                            let eid = intern_env_key(k);
                                            if eid < u32::MAX - 1
                                                || !std::mem::replace(&mut saw_saturated, true)
                                            {
                                                ids_scratch.push(eid);
                                            }
                                        });
                                        LexInstSlices {
                                            env_ids: env_id_pool.intern(&ids_scratch),
                                            explicit_sites: explicit_site_pool
                                                .intern(&sites_scratch),
                                        }
                                    } else {
                                        LexInstSlices::default()
                                    };
                                    frame_lex_cache[frame_id.index()] = Some(computed);
                                    computed
                                };
                                if !slices.is_empty() {
                                    inst_entries.insert(iid, slices);
                                }
                            }
                        }
                        Op::LoadPrivate { level, .. }
                        | Op::StorePrivate { level, .. }
                        | Op::DefinePrivate { level, .. } => {
                            let chain_id = state.chain(LexEnvKind::Plain);
                            let lvl = *level as usize;
                            let frames = &dag.chain(chain_id).frames;
                            if lvl < frames.len() {
                                let frame_id = frames[frames.len() - 1 - lvl];
                                let explicit_sites =
                                    if let Some(cached) = frame_priv_cache[frame_id.index()] {
                                        cached
                                    } else {
                                        let computed = if let Some(trie_root) = frame_id.trie_id() {
                                            sites_scratch.clear();
                                            dag.for_each_frame_key(trie_root, |k| {
                                                if let StaticEnvKey::Inst(s) = k {
                                                    sites_scratch.push(s);
                                                }
                                            });
                                            explicit_site_pool.intern(&sites_scratch)
                                        } else {
                                            PoolSlice::EMPTY
                                        };
                                        frame_priv_cache[frame_id.index()] = Some(computed);
                                        computed
                                    };
                                if !explicit_sites.is_empty() {
                                    inst_entries.insert(
                                        iid,
                                        LexInstSlices {
                                            env_ids: PoolSlice::EMPTY,
                                            explicit_sites,
                                        },
                                    );
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        let stats = LexBuildStats {
            frame_count: dag.frame_count(),
            #[cfg(test)]
            env_trie_nodes: dag.retained_trie_node_count(),
            #[cfg(not(test))]
            env_trie_nodes: 0,
            #[cfg(test)]
            func_trie_nodes,
        };

        if inst_entries.is_empty() {
            return (Self::empty(), stats);
        }

        (
            Self {
                inst_entries,
                env_id_data: env_id_pool.into_boxed_slice(),
                explicit_site_data: explicit_site_pool.into_boxed_slice(),
            },
            stats,
        )
    }

    /// Canonical `u32` scope IDs resolved for a `GetLexVar` / `PutLexVar` at `inst`
    /// (`u32::MAX` is never emitted and may be used as a wildcard sentinel).
    #[must_use]
    #[inline]
    pub fn env_ids_at(&self, inst: InstId) -> &[u32] {
        self.inst_entries
            .get(&inst)
            .map_or(&[], |s| self.slice_env_ids(s.env_ids))
    }

    /// Explicit `NewLexEnv` / `NewLexEnvWithName` allocation sites resolved at `inst`.
    #[must_use]
    #[inline]
    pub fn explicit_sites_at(&self, inst: InstId) -> &[InstId] {
        self.inst_entries
            .get(&inst)
            .map_or(&[], |s| self.slice_explicit_sites(s.explicit_sites))
    }

    /// Approximate heap memory retained by this index in bytes (`0` when empty;
    /// 32/64-bit safe order-independent saturating estimate).
    #[must_use]
    pub fn approx_heap_bytes(&self) -> u64 {
        let entry_slot = (std::mem::size_of::<(InstId, LexInstSlices)>() + 1) as u128;
        let u32_bytes = std::mem::size_of::<u32>() as u128;
        let inst_bytes = std::mem::size_of::<InstId>() as u128;

        let total = (self.inst_entries.capacity() as u128)
            .saturating_mul(entry_slot)
            .saturating_add((self.env_id_data.len() as u128).saturating_mul(u32_bytes))
            .saturating_add((self.explicit_site_data.len() as u128).saturating_mul(inst_bytes));
        u64::try_from(total).unwrap_or(u64::MAX)
    }

    /// Check in `O(Δ)` whether a [`StaticLexEnvIndex`] built at watermarks
    /// `(prev_funcs, prev_insts)` remains bit-for-bit valid after tail-appending
    /// [`erek_ir::FuncRole::SyntheticHarness`] functions onto `module`.
    #[must_use]
    pub fn can_reuse_across_appended(
        module: &Module,
        prev_funcs: usize,
        prev_insts: usize,
    ) -> bool {
        let n_funcs = module.functions.len();
        let n_insts = module.insts.len();
        if prev_funcs > n_funcs || prev_insts > n_insts {
            return false;
        }
        if prev_funcs == n_funcs && prev_insts == n_insts {
            return true;
        }
        let delta_insts = n_insts - prev_insts;
        let mut seen_delta = vec![false; delta_insts];
        let mut unique_appended = 0usize;
        let mut visited_method_free_consts: HashSet<ConstId> = HashSet::new();
        let mut const_stack: Vec<ConstId> = Vec::new();

        for fd in &module.functions[prev_funcs..] {
            if fd.role != erek_ir::FuncRole::SyntheticHarness {
                return false;
            }
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else {
                    return false;
                };
                for &iid in &bb.insts {
                    let idx = iid.index();
                    if idx < prev_insts || idx >= n_insts {
                        return false;
                    }
                    let rel = idx - prev_insts;
                    if seen_delta[rel] {
                        return false;
                    }
                    seen_delta[rel] = true;
                    unique_appended = unique_appended.saturating_add(1);

                    let Some(inst) = module.inst(iid) else {
                        return false;
                    };
                    match &inst.op {
                        Op::NewLexEnv { .. }
                        | Op::NewLexEnvWithName { .. }
                        | Op::PopLexEnv
                        | Op::GetEnv { .. }
                        | Op::GetLexVar { .. }
                        | Op::PutLexVar { .. }
                        | Op::LoadPrivate { .. }
                        | Op::StorePrivate { .. }
                        | Op::DefinePrivate { .. }
                        | Op::TestPrivate { .. }
                        | Op::DefineFunc { .. }
                        | Op::AllocClosure { .. }
                        | Op::CreateGenerator { .. }
                        | Op::CreateAsyncGenerator { .. }
                        | Op::DefineMethod { .. }
                        | Op::DefineGetterSetterByValue { .. }
                        | Op::DefineClass(_)
                        | Op::DefineSendableClass(_) => return false,
                        Op::AllocObject { shape } | Op::AllocArray { shape: Some(shape) } => {
                            if shape_contains_method_ref_memo(
                                &module.consts,
                                *shape,
                                &mut visited_method_free_consts,
                                &mut const_stack,
                            ) {
                                return false;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        unique_appended == delta_insts
    }
}

/// Iteratively test whether `root` is or transitively references a
/// [`ConstView::MethodRef`], sharing `visited_method_free` across calls so
/// repeated or overlapping method-free composite DAGs are traversed at most
/// once (`O(Δ_insts + M)` total work, zero recursion).
fn shape_contains_method_ref_memo(
    consts: &erek_ir::ConstPool,
    root: ConstId,
    visited_method_free: &mut HashSet<ConstId>,
    workstack: &mut Vec<ConstId>,
) -> bool {
    if visited_method_free.contains(&root) {
        return false;
    }
    let Some(root_const) = consts.get(root) else {
        return false;
    };
    match root_const {
        ConstView::MethodRef { .. } => return true,
        ConstView::ArrayLiteral(_)
        | ConstView::TypedArrayLiteral { .. }
        | ConstView::ObjectLiteral(_) => {}
        ConstView::Undefined
        | ConstView::Hole
        | ConstView::Null
        | ConstView::Bool(_)
        | ConstView::Int32(_)
        | ConstView::Float32(_)
        | ConstView::Number(_)
        | ConstView::Int64(_)
        | ConstView::UInt64(_)
        | ConstView::AccessorPlaceholder
        | ConstView::MethodAffiliate(_)
        | ConstView::String(_)
        | ConstView::BigInt(_) => return false,
    }

    visited_method_free.insert(root);
    workstack.clear();
    workstack.push(root);

    while let Some(cid) = workstack.pop() {
        let Some(c) = consts.get(cid) else {
            continue;
        };
        let mut inspect_child = |child: ConstId| -> bool {
            if visited_method_free.contains(&child) {
                return false;
            }
            let Some(child_const) = consts.get(child) else {
                return false;
            };
            match child_const {
                ConstView::MethodRef { .. } => true,
                ConstView::ArrayLiteral(_)
                | ConstView::TypedArrayLiteral { .. }
                | ConstView::ObjectLiteral(_) => {
                    visited_method_free.insert(child);
                    workstack.push(child);
                    false
                }
                ConstView::Undefined
                | ConstView::Hole
                | ConstView::Null
                | ConstView::Bool(_)
                | ConstView::Int32(_)
                | ConstView::Float32(_)
                | ConstView::Number(_)
                | ConstView::Int64(_)
                | ConstView::UInt64(_)
                | ConstView::AccessorPlaceholder
                | ConstView::MethodAffiliate(_)
                | ConstView::String(_)
                | ConstView::BigInt(_) => false,
            }
        };
        match c {
            ConstView::MethodRef { .. } => return true,
            ConstView::ArrayLiteral(items) | ConstView::TypedArrayLiteral { items, .. } => {
                for &item in items {
                    if inspect_child(item) {
                        return true;
                    }
                }
            }
            ConstView::ObjectLiteral(entries) => {
                for entry in entries {
                    if inspect_child(entry.key) || inspect_child(entry.value) {
                        return true;
                    }
                }
            }
            ConstView::Undefined
            | ConstView::Hole
            | ConstView::Null
            | ConstView::Bool(_)
            | ConstView::Int32(_)
            | ConstView::Float32(_)
            | ConstView::Number(_)
            | ConstView::Int64(_)
            | ConstView::UInt64(_)
            | ConstView::AccessorPlaceholder
            | ConstView::MethodAffiliate(_)
            | ConstView::String(_)
            | ConstView::BigInt(_) => {}
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeSet, HashMap};

    use erek_ir::{CallKind, Edge, EdgeKind, PhiInput};

    use super::*;
    use crate::testutil::{
        add_block, add_exception_param, add_func_named, add_param, add_try, emit, emit_void,
        entry_of, link, load_number, mk_module,
    };

    fn inst_of(m: &Module, v: ValueId) -> InstId {
        match m.value(v).expect("value").def {
            ValueDef::Inst(i) => i,
            other => panic!("expected Inst, got {other:?}"),
        }
    }

    /// Reference un-interned `BTreeSet` solver used strictly in differential unit
    /// tests to prove 100% bit-for-bit output parity on `env_ids_at` and
    /// `explicit_sites_at` across all instructions in `module`.
    fn build_reference_slices(
        module: &Module,
    ) -> (HashMap<InstId, Vec<u32>>, HashMap<InstId, Vec<InstId>>) {
        #[derive(Clone, Debug, Default, PartialEq, Eq)]
        struct RefFrame {
            keys: BTreeSet<StaticEnvKey>,
            unknown: bool,
        }

        #[derive(Clone, Debug, Default, PartialEq, Eq)]
        struct RefChain {
            frames: Vec<RefFrame>,
            tail_unknown: bool,
        }

        impl RefChain {
            fn unknown() -> Self {
                Self {
                    frames: Vec::new(),
                    tail_unknown: true,
                }
            }
            fn is_bottom(&self) -> bool {
                self.frames.is_empty() && !self.tail_unknown
            }
            fn with_implicit_func(fid: FuncId) -> Self {
                Self {
                    frames: vec![RefFrame {
                        keys: BTreeSet::from([StaticEnvKey::ImplicitFunc(fid)]),
                        unknown: false,
                    }],
                    tail_unknown: false,
                }
            }
            fn push_key(&mut self, key: StaticEnvKey) {
                self.frames.push(RefFrame {
                    keys: BTreeSet::from([key]),
                    unknown: false,
                });
                if self.frames.len() > MAX_ENV_CHAIN_DEPTH {
                    let overflow = self.frames.len() - MAX_ENV_CHAIN_DEPTH;
                    let _ = self.frames.drain(0..overflow);
                    self.tail_unknown = true;
                }
            }
            fn with_pushed_key(&self, key: StaticEnvKey) -> Self {
                let mut out = self.clone();
                out.push_key(key);
                out
            }
            fn hopped(&self, level: usize) -> Self {
                if level == 0 {
                    return self.clone();
                }
                if level >= self.frames.len() {
                    return Self {
                        frames: Vec::new(),
                        tail_unknown: self.tail_unknown,
                    };
                }
                Self {
                    frames: self.frames[..self.frames.len() - level].to_vec(),
                    tail_unknown: self.tail_unknown,
                }
            }
            fn pop_frame(&mut self) {
                let _ = self.frames.pop();
            }
            fn join_into(&mut self, other: &Self) -> bool {
                if other.is_bottom() {
                    return false;
                }
                if self.is_bottom() {
                    *self = other.clone();
                    return true;
                }
                let max_len = self.frames.len().max(other.frames.len());
                let new_tail_unknown = self.tail_unknown || other.tail_unknown;
                if max_len == 0 {
                    if self.tail_unknown != new_tail_unknown {
                        self.tail_unknown = new_tail_unknown;
                        return true;
                    }
                    return false;
                }
                let mut merged = Vec::with_capacity(max_len);
                for from_top in (0..max_len).rev() {
                    let mut keys = BTreeSet::new();
                    let mut unknown = false;
                    if from_top < self.frames.len() {
                        let f = &self.frames[self.frames.len() - 1 - from_top];
                        keys.extend(&f.keys);
                        unknown |= f.unknown;
                    } else {
                        unknown |= self.tail_unknown;
                    }
                    if from_top < other.frames.len() {
                        let f = &other.frames[other.frames.len() - 1 - from_top];
                        keys.extend(&f.keys);
                        unknown |= f.unknown;
                    } else {
                        unknown |= other.tail_unknown;
                    }
                    if unknown || keys.len() > MAX_TRACKED_LEX_FRAME_KEYS as usize {
                        unknown = true;
                        keys.clear();
                    }
                    merged.push(RefFrame { keys, unknown });
                }
                if self.frames != merged || self.tail_unknown != new_tail_unknown {
                    self.frames = merged;
                    self.tail_unknown = new_tail_unknown;
                    true
                } else {
                    false
                }
            }
        }

        #[derive(Clone, Debug, Default, PartialEq, Eq)]
        struct RefState {
            plain: RefChain,
            sendable: RefChain,
            patch: RefChain,
        }

        impl RefState {
            fn root_for_func(fid: FuncId) -> Self {
                Self {
                    plain: RefChain::with_implicit_func(fid),
                    sendable: RefChain::with_implicit_func(fid),
                    patch: RefChain::with_implicit_func(fid),
                }
            }
            fn with_fallback_for_func(&self, fid: FuncId) -> Self {
                Self {
                    plain: if self.plain.is_bottom() {
                        RefChain::with_implicit_func(fid)
                    } else {
                        self.plain.clone()
                    },
                    sendable: if self.sendable.is_bottom() {
                        RefChain::with_implicit_func(fid)
                    } else {
                        self.sendable.clone()
                    },
                    patch: if self.patch.is_bottom() {
                        RefChain::with_implicit_func(fid)
                    } else {
                        self.patch.clone()
                    },
                }
            }
            fn chain(&self, kind: LexEnvKind) -> &RefChain {
                match kind {
                    LexEnvKind::Plain => &self.plain,
                    LexEnvKind::Sendable => &self.sendable,
                    LexEnvKind::Patch => &self.patch,
                }
            }
            fn chain_mut(&mut self, kind: LexEnvKind) -> &mut RefChain {
                match kind {
                    LexEnvKind::Plain => &mut self.plain,
                    LexEnvKind::Sendable => &mut self.sendable,
                    LexEnvKind::Patch => &mut self.patch,
                }
            }
            fn join_into(&mut self, other: &Self) -> bool {
                let c1 = self.plain.join_into(&other.plain);
                let c2 = self.sendable.join_into(&other.sendable);
                let c3 = self.patch.join_into(&other.patch);
                c1 || c2 || c3
            }
        }

        let n_funcs = module.functions.len();
        let mut val_funcs: Vec<BTreeSet<FuncId>> = vec![BTreeSet::new(); module.values.len()];
        let mut copy_edges: Vec<Vec<ValueId>> = vec![Vec::new(); module.values.len()];
        let mut val_queue: VecDeque<ValueId> = VecDeque::new();
        for (vi, val) in module.values.iter().enumerate() {
            if let ValueDef::Const(cid) = val.def
                && let Some(ConstView::MethodRef { func, .. }) = module.consts.get(cid)
            {
                let vid = ValueId::new(vi as u32);
                val_funcs[vi].insert(func);
                val_queue.push_back(vid);
            }
        }
        for fd in &module.functions {
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::DefineFunc {
                            body,
                            env: EnvBase::Current,
                            ..
                        } => {
                            if let Some(res) = inst.result
                                && let Some(set) = val_funcs.get_mut(res.index())
                                && set.insert(*body)
                            {
                                val_queue.push_back(res);
                            }
                        }
                        Op::LoadConst(cid) => {
                            if let Some(ConstView::MethodRef { func, .. }) = module.consts.get(*cid)
                                && let Some(res) = inst.result
                                && let Some(set) = val_funcs.get_mut(res.index())
                                && set.insert(func)
                            {
                                val_queue.push_back(res);
                            }
                        }
                        Op::Mov { src }
                        | Op::AllocClosure { func: src }
                        | Op::CreateGenerator { func: src }
                        | Op::CreateAsyncGenerator { func: src }
                        | Op::DefineMethod { func: src, .. } => {
                            if let Some(res) = inst.result
                                && let Some(outs) = copy_edges.get_mut(src.index())
                            {
                                outs.push(res);
                            }
                        }
                        Op::Phi { entries } => {
                            if let Some(res) = inst.result {
                                for entry in entries {
                                    if let Some(outs) = copy_edges.get_mut(entry.value.index()) {
                                        outs.push(res);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        while let Some(v) = val_queue.pop_front() {
            let cur = val_funcs.get(v.index()).cloned().unwrap_or_default();
            if cur.is_empty() {
                continue;
            }
            let outs = copy_edges.get(v.index()).cloned().unwrap_or_default();
            for dst in outs {
                if let Some(dst_set) = val_funcs.get_mut(dst.index()) {
                    let before = dst_set.len();
                    dst_set.extend(cur.iter().copied());
                    if dst_set.len() > before {
                        val_queue.push_back(dst);
                    }
                }
            }
        }

        let collect_captured_at = |op: &Op, out: &mut Vec<FuncId>| {
            out.clear();
            match op {
                Op::DefineFunc { body, .. } => out.push(*body),
                Op::AllocClosure { func }
                | Op::CreateGenerator { func }
                | Op::CreateAsyncGenerator { func }
                | Op::DefineMethod { func, .. } => {
                    if let Some(fset) = val_funcs.get(func.index()) {
                        out.extend(fset.iter().copied());
                    }
                }
                Op::DefineGetterSetterByValue { getter, setter, .. } => {
                    if let Some(fset) = val_funcs.get(getter.index()) {
                        out.extend(fset.iter().copied());
                    }
                    if let Some(fset) = val_funcs.get(setter.index()) {
                        out.extend(fset.iter().copied());
                    }
                }
                Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                    out.push(cls.ctor);
                    module.consts.collect_method_refs(cls.members, out);
                }
                Op::AllocObject { shape } => {
                    module.consts.collect_method_refs(*shape, out);
                }
                Op::AllocArray { shape: Some(shape) } => {
                    module.consts.collect_method_refs(*shape, out);
                }
                _ => {}
            }
        };

        let mut has_enclosing_creator = vec![false; n_funcs];
        let mut captured_buf = Vec::new();
        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    collect_captured_at(&inst.op, &mut captured_buf);
                    for &child_fid in &captured_buf {
                        let ci = child_fid.index();
                        if ci < n_funcs && child_fid != fid {
                            has_enclosing_creator[ci] = true;
                        }
                    }
                }
            }
        }

        let mut entry_env: Vec<RefState> = (0..n_funcs)
            .map(|fi| {
                if has_enclosing_creator[fi] {
                    RefState::default()
                } else {
                    RefState::root_for_func(FuncId::new(fi as u32))
                }
            })
            .collect();

        let mut func_exc_maps: Vec<Option<ExceptionHandlerMap>> = Vec::with_capacity(n_funcs);
        let mut func_rpos: Vec<Vec<BlockId>> = Vec::with_capacity(n_funcs);
        let mut func_block_idx: Vec<HashMap<BlockId, usize>> = Vec::with_capacity(n_funcs);
        let mut func_has_ssa_env: Vec<bool> = Vec::with_capacity(n_funcs);
        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if fd.blocks.is_empty() {
                func_exc_maps.push(None);
                func_rpos.push(Vec::new());
                func_block_idx.push(HashMap::new());
                func_has_ssa_env.push(false);
                continue;
            }
            let mut has_ssa_env = false;
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    if let Some(inst) = module.inst(iid)
                        && matches!(
                            inst.op,
                            Op::GetEnv { .. }
                                | Op::NewLexEnv {
                                    parent: EnvBase::Value(_),
                                    ..
                                }
                                | Op::NewLexEnvWithName {
                                    parent: EnvBase::Value(_),
                                    ..
                                }
                                | Op::GetLexVar {
                                    env: EnvBase::Value(_),
                                    ..
                                }
                                | Op::PutLexVar {
                                    env: EnvBase::Value(_),
                                    ..
                                }
                                | Op::DefineFunc {
                                    env: EnvBase::Value(_),
                                    ..
                                }
                        )
                    {
                        has_ssa_env = true;
                        break;
                    }
                }
                if has_ssa_env {
                    break;
                }
            }
            let exc_map = ExceptionHandlerMap::build(module, fid);
            let n_blocks = module.blocks.len();
            let valid_entry = fd.blocks.iter().copied().find(|b| b.index() < n_blocks);
            let mut rpo = match valid_entry {
                Some(entry) => compute_rpo_with(entry, &fd.blocks, |b| match &exc_map {
                    Some(em) => augmented_succs_throwing(module, em, b),
                    None => block_succs(module, b),
                }),
                None => Vec::new(),
            };
            rpo.retain(|b| b.index() < n_blocks);
            let mut bmap = HashMap::with_capacity(rpo.len());
            for (bi, &b) in rpo.iter().enumerate() {
                bmap.insert(b, bi);
            }
            func_exc_maps.push(exc_map);
            func_rpos.push(rpo);
            func_block_idx.push(bmap);
            func_has_ssa_env.push(has_ssa_env);
        }

        let lookup_val_env = |val_env: &HashMap<ValueId, RefChain>, v: ValueId| -> RefChain {
            if let Some(c) = val_env.get(&v) {
                return c.clone();
            }
            match module.value(v).map(|val| val.def) {
                Some(ValueDef::Inst(def_iid)) => match module.inst(def_iid).map(|i| &i.op) {
                    Some(
                        Op::NewLexEnv { .. }
                        | Op::NewLexEnvWithName { .. }
                        | Op::GetEnv { .. }
                        | Op::Mov { .. }
                        | Op::Phi { .. },
                    ) => RefChain::default(),
                    _ => RefChain::unknown(),
                },
                _ => RefChain::unknown(),
            }
        };

        let solve_intraprocedural = |rpo: &[BlockId],
                                     block_to_idx: &HashMap<BlockId, usize>,
                                     exc_map: Option<&ExceptionHandlerMap>,
                                     has_ssa_env: bool,
                                     init_entry: RefState|
         -> (Vec<RefState>, HashMap<ValueId, RefChain>) {
            let mut block_in = vec![RefState::default(); rpo.len()];
            let mut val_env: HashMap<ValueId, RefChain> = HashMap::new();
            if rpo.is_empty() {
                return (block_in, val_env);
            }
            block_in[0] = init_entry;
            let mut in_work = vec![true; rpo.len()];
            let mut work: VecDeque<usize> = (0..rpo.len()).collect();
            while let Some(bi) = work.pop_front() {
                in_work[bi] = false;
                let b = rpo[bi];
                let mut state = block_in[bi].clone();
                let mut val_changed = false;
                let handlers: &[BlockId] = match exc_map {
                    Some(em) => em.handlers_of(b),
                    None => &[],
                };
                if let Some(bb) = module.block(b) {
                    for &iid in &bb.insts {
                        let Some(inst) = module.inst(iid) else {
                            continue;
                        };
                        if !handlers.is_empty()
                            && !inst.op.is_phi()
                            && inst.op.effects_in(module).may_throw
                        {
                            for &hb in handlers {
                                if let Some(&hbi) = block_to_idx.get(&hb)
                                    && block_in[hbi].join_into(&state)
                                    && !in_work[hbi]
                                {
                                    in_work[hbi] = true;
                                    work.push_back(hbi);
                                }
                            }
                        }
                        match &inst.op {
                            Op::NewLexEnv { parent, kind, .. } => match *parent {
                                EnvBase::Current => {
                                    state.chain_mut(*kind).push_key(StaticEnvKey::Inst(iid));
                                    if has_ssa_env && let Some(res) = inst.result {
                                        let next = state.chain(*kind).clone();
                                        val_changed |=
                                            val_env.entry(res).or_default().join_into(&next);
                                    }
                                }
                                EnvBase::Value(pv) => {
                                    if has_ssa_env && let Some(res) = inst.result {
                                        let base = lookup_val_env(&val_env, pv);
                                        let next = base.with_pushed_key(StaticEnvKey::Inst(iid));
                                        val_changed |=
                                            val_env.entry(res).or_default().join_into(&next);
                                    }
                                }
                            },
                            Op::NewLexEnvWithName { parent, .. } => match *parent {
                                EnvBase::Current => {
                                    state
                                        .chain_mut(LexEnvKind::Plain)
                                        .push_key(StaticEnvKey::Inst(iid));
                                    if has_ssa_env && let Some(res) = inst.result {
                                        let next = state.chain(LexEnvKind::Plain).clone();
                                        val_changed |=
                                            val_env.entry(res).or_default().join_into(&next);
                                    }
                                }
                                EnvBase::Value(pv) => {
                                    if has_ssa_env && let Some(res) = inst.result {
                                        let base = lookup_val_env(&val_env, pv);
                                        let next = base.with_pushed_key(StaticEnvKey::Inst(iid));
                                        val_changed |=
                                            val_env.entry(res).or_default().join_into(&next);
                                    }
                                }
                            },
                            Op::PopLexEnv => {
                                state.chain_mut(LexEnvKind::Plain).pop_frame();
                            }
                            Op::GetEnv { env, level } if has_ssa_env => {
                                if let Some(res) = inst.result {
                                    let base = match *env {
                                        EnvBase::Current => state.chain(LexEnvKind::Plain).clone(),
                                        EnvBase::Value(ev) => lookup_val_env(&val_env, ev),
                                    };
                                    let hopped = base.hopped(*level as usize);
                                    val_changed |=
                                        val_env.entry(res).or_default().join_into(&hopped);
                                }
                            }
                            Op::Mov { src } if has_ssa_env => {
                                if let Some(res) = inst.result {
                                    let src_chain = lookup_val_env(&val_env, *src);
                                    val_changed |=
                                        val_env.entry(res).or_default().join_into(&src_chain);
                                }
                            }
                            Op::Phi { entries } if has_ssa_env => {
                                if let Some(res) = inst.result {
                                    if entries.is_empty() {
                                        val_changed |= val_env
                                            .entry(res)
                                            .or_default()
                                            .join_into(&RefChain::unknown());
                                    } else {
                                        for entry in entries {
                                            let inc_chain = lookup_val_env(&val_env, entry.value);
                                            val_changed |= val_env
                                                .entry(res)
                                                .or_default()
                                                .join_into(&inc_chain);
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                if val_changed {
                    for (other_bi, flag) in in_work.iter_mut().enumerate() {
                        if !*flag {
                            *flag = true;
                            work.push_back(other_bi);
                        }
                    }
                }
                for sb in block_succs(module, b) {
                    if let Some(&sbi) = block_to_idx.get(&sb)
                        && block_in[sbi].join_into(&state)
                        && !in_work[sbi]
                    {
                        in_work[sbi] = true;
                        work.push_back(sbi);
                    }
                }
            }
            (block_in, val_env)
        };

        let mut fn_queue: VecDeque<FuncId> = (0..n_funcs)
            .filter(|&fi| !has_enclosing_creator[fi])
            .map(|fi| FuncId::new(fi as u32))
            .collect();
        let mut in_fn_queue: Vec<bool> =
            (0..n_funcs).map(|fi| !has_enclosing_creator[fi]).collect();
        for (fi, queued) in in_fn_queue.iter_mut().enumerate() {
            if !*queued {
                *queued = true;
                fn_queue.push_back(FuncId::new(fi as u32));
            }
        }
        while let Some(fid) = fn_queue.pop_front() {
            let fi = fid.index();
            in_fn_queue[fi] = false;
            let rpo = &func_rpos[fi];
            if rpo.is_empty() {
                continue;
            }
            let (block_in, val_env) = solve_intraprocedural(
                rpo,
                &func_block_idx[fi],
                func_exc_maps[fi].as_ref(),
                func_has_ssa_env[fi],
                entry_env[fi].clone(),
            );
            for (bi, &b) in rpo.iter().enumerate() {
                let mut state = block_in[bi].clone();
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::NewLexEnv {
                            parent: EnvBase::Current,
                            kind,
                            ..
                        } => {
                            state.chain_mut(*kind).push_key(StaticEnvKey::Inst(iid));
                        }
                        Op::NewLexEnvWithName {
                            parent: EnvBase::Current,
                            ..
                        } => {
                            state
                                .chain_mut(LexEnvKind::Plain)
                                .push_key(StaticEnvKey::Inst(iid));
                        }
                        Op::PopLexEnv => {
                            state.chain_mut(LexEnvKind::Plain).pop_frame();
                        }
                        _ => {}
                    }
                    if let Op::DefineFunc {
                        body,
                        env: EnvBase::Value(ev),
                        ..
                    } = &inst.op
                    {
                        let ci = body.index();
                        if ci < n_funcs && *body != fid {
                            let ev_chain = lookup_val_env(&val_env, *ev);
                            let child_state = RefState {
                                plain: ev_chain.clone(),
                                sendable: ev_chain,
                                patch: RefChain::default(),
                            };
                            if entry_env[ci].join_into(&child_state) && !in_fn_queue[ci] {
                                in_fn_queue[ci] = true;
                                fn_queue.push_back(*body);
                            }
                        }
                        continue;
                    }
                    collect_captured_at(&inst.op, &mut captured_buf);
                    for &child_fid in &captured_buf {
                        let ci = child_fid.index();
                        if ci < n_funcs
                            && child_fid != fid
                            && entry_env[ci].join_into(&state)
                            && !in_fn_queue[ci]
                        {
                            in_fn_queue[ci] = true;
                            fn_queue.push_back(child_fid);
                        }
                    }
                }
            }
        }

        let mut key_to_id: BTreeMap<StaticEnvKey, u32> = BTreeMap::new();
        let mut intern_env_key = |key: StaticEnvKey| -> u32 {
            if let Some(&id) = key_to_id.get(&key) {
                return id;
            }
            let next = (key_to_id.len() as u64).min(u64::from(u32::MAX - 1)) as u32;
            key_to_id.insert(key, next);
            next
        };
        let mut inst_env_ids: HashMap<InstId, Vec<u32>> = HashMap::new();
        let mut inst_explicit_sites: HashMap<InstId, Vec<InstId>> = HashMap::new();
        for fi in 0..n_funcs {
            let rpo = &func_rpos[fi];
            if rpo.is_empty() {
                continue;
            }
            let fid = FuncId::new(fi as u32);
            let init_state = entry_env[fi].with_fallback_for_func(fid);
            let (block_in, val_env) = solve_intraprocedural(
                rpo,
                &func_block_idx[fi],
                func_exc_maps[fi].as_ref(),
                func_has_ssa_env[fi],
                init_state,
            );
            for (bi, &b) in rpo.iter().enumerate() {
                let mut state = block_in[bi].clone();
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::NewLexEnv {
                            parent: EnvBase::Current,
                            kind,
                            ..
                        } => {
                            state.chain_mut(*kind).push_key(StaticEnvKey::Inst(iid));
                        }
                        Op::NewLexEnvWithName {
                            parent: EnvBase::Current,
                            ..
                        } => {
                            state
                                .chain_mut(LexEnvKind::Plain)
                                .push_key(StaticEnvKey::Inst(iid));
                        }
                        Op::PopLexEnv => {
                            state.chain_mut(LexEnvKind::Plain).pop_frame();
                        }
                        Op::GetLexVar {
                            env, level, kind, ..
                        }
                        | Op::PutLexVar {
                            env, level, kind, ..
                        } => {
                            let val_chain;
                            let chain = match *env {
                                EnvBase::Current => state.chain(*kind),
                                EnvBase::Value(ev) => {
                                    val_chain = lookup_val_env(&val_env, ev);
                                    &val_chain
                                }
                            };
                            let lvl = *level as usize;
                            if lvl < chain.frames.len() {
                                let frame = &chain.frames[chain.frames.len() - 1 - lvl];
                                if !frame.unknown && !frame.keys.is_empty() {
                                    let mut ids = Vec::with_capacity(frame.keys.len());
                                    let mut ex = Vec::new();
                                    for &k in &frame.keys {
                                        if let StaticEnvKey::Inst(s) = k {
                                            ex.push(s);
                                        }
                                        let eid = intern_env_key(k);
                                        if !ids.contains(&eid) {
                                            ids.push(eid);
                                        }
                                    }
                                    if !ex.is_empty() {
                                        inst_explicit_sites.insert(iid, ex);
                                    }
                                    if !ids.is_empty() {
                                        inst_env_ids.insert(iid, ids);
                                    }
                                }
                            }
                        }
                        Op::LoadPrivate { level, .. }
                        | Op::StorePrivate { level, .. }
                        | Op::DefinePrivate { level, .. } => {
                            let chain = state.chain(LexEnvKind::Plain);
                            let lvl = *level as usize;
                            if lvl < chain.frames.len() {
                                let frame = &chain.frames[chain.frames.len() - 1 - lvl];
                                if !frame.unknown {
                                    let sites: Vec<InstId> = frame
                                        .keys
                                        .iter()
                                        .filter_map(|k| match *k {
                                            StaticEnvKey::Inst(s) => Some(s),
                                            StaticEnvKey::ImplicitFunc(_) => None,
                                        })
                                        .collect();
                                    if !sites.is_empty() {
                                        inst_explicit_sites.insert(iid, sites);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        (inst_env_ids, inst_explicit_sites)
    }

    fn assert_differential_parity(m: &Module) {
        let links = ModuleLinkTable::build(m);
        let idx = StaticLexEnvIndex::build(m, &links);
        let (ref_ids, ref_sites) = build_reference_slices(m);
        for i in 0..m.insts.len() {
            let iid = InstId::new(i as u32);
            let exp_ids = ref_ids.get(&iid).map_or(&[][..], Vec::as_slice);
            let exp_sites = ref_sites.get(&iid).map_or(&[][..], Vec::as_slice);
            assert_eq!(
                idx.env_ids_at(iid),
                exp_ids,
                "env_ids_at mismatch at {iid:?}"
            );
            assert_eq!(
                idx.explicit_sites_at(iid),
                exp_sites,
                "explicit_sites_at mismatch at {iid:?}"
            );
        }
    }

    #[test]
    fn empty_index_has_zero_heap_bytes() {
        let empty = StaticLexEnvIndex::empty();
        assert_eq!(empty.approx_heap_bytes(), 0);
        assert_eq!(empty, StaticLexEnvIndex::default());
        assert_eq!(empty.env_ids_at(InstId::new(0)), &[]);
        assert_eq!(empty.explicit_sites_at(InstId::new(0)), &[]);
    }

    #[test]
    fn pre_throw_catch_state_before_pop_lex_env_preserves_env_site() {
        let mut m = mk_module();
        let f = add_func_named(&mut m, "try_pop");
        let p_fn = add_param(&mut m, f, 0);
        let b_try = entry_of(&m, f);
        let b_catch = add_block(&mut m, f);
        let b_done = add_block(&mut m, f);

        let e1 = emit(
            &mut m,
            b_try,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let e1_iid = inst_of(&m, e1);
        let v = load_number(&mut m, b_try, 42.0);
        let put_iid = emit_void(
            &mut m,
            b_try,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: v,
                kind: LexEnvKind::Plain,
            },
        );
        // Throwing call BEFORE `PopLexEnv`!
        let _ = emit(
            &mut m,
            b_try,
            Op::Call {
                callee: p_fn,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_try, Op::PopLexEnv);
        emit_void(&mut m, b_try, Op::Branch { dest: b_done });

        let exc = add_exception_param(&mut m, b_catch);
        let get_v = emit(
            &mut m,
            b_catch,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let get_iid = inst_of(&m, get_v);
        emit_void(&mut m, b_catch, Op::Branch { dest: b_done });
        emit_void(&mut m, b_done, Op::Return { value: None });
        link(&mut m, b_try, b_done);
        link(&mut m, b_catch, b_done);
        add_try(&mut m, f, vec![b_try], b_catch, exc);

        let links = ModuleLinkTable::build(&m);
        let idx = StaticLexEnvIndex::build(&m, &links);
        assert_eq!(idx.explicit_sites_at(put_iid), &[e1_iid]);
        assert_eq!(idx.explicit_sites_at(get_iid), &[e1_iid]);
        assert_eq!(idx.env_ids_at(put_iid), idx.env_ids_at(get_iid));
        assert_differential_parity(&m);
    }

    #[test]
    fn implicit_outer_frame_plus_inner_new_lex_env_and_patch_separation() {
        let mut m = mk_module();
        let outer = add_func_named(&mut m, "outer");
        let inner = add_func_named(&mut m, "inner");

        let b_out = entry_of(&m, outer);
        let v_plain = load_number(&mut m, b_out, 1.0);
        let v_patch = load_number(&mut m, b_out, 2.0);
        let _ = emit(
            &mut m,
            b_out,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Patch,
            },
        );
        // `outer` has NO `Plain` `NewLexEnv`: writes `Plain` at `level: 0` (implicit frame),
        // and `Patch` at `level: 0` (explicit `Patch` frame — must NOT alias `Plain`!).
        let put_plain = emit_void(
            &mut m,
            b_out,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: v_plain,
                kind: LexEnvKind::Plain,
            },
        );
        let put_patch = emit_void(
            &mut m,
            b_out,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: v_patch,
                kind: LexEnvKind::Patch,
            },
        );
        let _ = emit(
            &mut m,
            b_out,
            Op::DefineFunc {
                body: inner,
                env: EnvBase::Current,
                length: 0,
                captures: Vec::new(),
            },
        );
        emit_void(&mut m, b_out, Op::Return { value: None });

        // `inner` pushes 1 local `Plain` `NewLexEnv(e_in)`, then reads `level: 1` -> `ImplicitFunc(outer)`!
        let b_in = entry_of(&m, inner);
        let e_in = emit(
            &mut m,
            b_in,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let get_local = emit(
            &mut m,
            b_in,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let get_outer = emit(
            &mut m,
            b_in,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 1,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut m, b_in, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let idx = StaticLexEnvIndex::build(&m, &links);
        assert!(!idx.env_ids_at(put_plain).is_empty());
        assert_eq!(
            idx.env_ids_at(inst_of(&m, get_outer)),
            idx.env_ids_at(put_plain)
        );
        assert_ne!(idx.env_ids_at(put_plain), idx.env_ids_at(put_patch));
        assert_eq!(
            idx.explicit_sites_at(inst_of(&m, get_local)),
            &[inst_of(&m, e_in)]
        );
        assert_differential_parity(&m);
    }

    #[test]
    fn six_deep_nested_closure_chain_converges_completely() {
        let mut m = mk_module();
        let mut fns = Vec::new();
        // Reverse arena order (`f6 .. f0`) so fixed-point requires > 4 interprocedural hops!
        for depth in (0..=6).rev() {
            fns.push(add_func_named(&mut m, &format!("depth_{depth}")));
        }
        fns.reverse(); // `fns[0]` is outermost, `fns[6]` is innermost leaf!

        let b0 = entry_of(&m, fns[0]);
        let root_env = emit(
            &mut m,
            b0,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let val = load_number(&mut m, b0, 99.0);
        let put0 = emit_void(
            &mut m,
            b0,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: val,
                kind: LexEnvKind::Plain,
            },
        );
        let _ = emit(
            &mut m,
            b0,
            Op::DefineFunc {
                body: fns[1],
                env: EnvBase::Current,
                length: 0,
                captures: Vec::new(),
            },
        );
        emit_void(&mut m, b0, Op::Return { value: None });

        for d in 1..6 {
            let bd = entry_of(&m, fns[d]);
            let _ = emit(
                &mut m,
                bd,
                Op::NewLexEnv {
                    parent: EnvBase::Current,
                    num_vars: 1,
                    kind: LexEnvKind::Plain,
                },
            );
            let _ = emit(
                &mut m,
                bd,
                Op::DefineFunc {
                    body: fns[d + 1],
                    env: EnvBase::Current,
                    length: 0,
                    captures: Vec::new(),
                },
            );
            emit_void(&mut m, bd, Op::Return { value: None });
        }

        let b6 = entry_of(&m, fns[6]);
        let leaf_get = emit(
            &mut m,
            b6,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 5,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut m, b6, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let idx = StaticLexEnvIndex::build(&m, &links);
        assert_eq!(
            idx.explicit_sites_at(inst_of(&m, leaf_get)),
            &[inst_of(&m, root_env)]
        );
        assert_eq!(idx.env_ids_at(inst_of(&m, leaf_get)), idx.env_ids_at(put0));
        assert_differential_parity(&m);
    }

    #[test]
    fn ssa_env_base_value_and_get_env_resolve_across_closures_and_degrade_unknown() {
        let mut m = mk_module();
        let outer = add_func_named(&mut m, "hermes_outer");
        let mid = add_func_named(&mut m, "hermes_mid");
        let leaf = add_func_named(&mut m, "hermes_leaf");
        let unk_param = add_param(&mut m, outer, 0);

        let b_out = entry_of(&m, outer);
        let e0 = emit(
            &mut m,
            b_out,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 2,
                kind: LexEnvKind::Plain,
            },
        );
        let e0_iid = inst_of(&m, e0);
        let v_sec = load_number(&mut m, b_out, 77.0);
        let put_e0 = emit_void(
            &mut m,
            b_out,
            Op::PutLexVar {
                env: EnvBase::Value(e0),
                level: 0,
                slot: 1,
                value: v_sec,
                kind: LexEnvKind::Plain,
            },
        );
        let get_unk = emit(
            &mut m,
            b_out,
            Op::GetLexVar {
                env: EnvBase::Value(unk_param),
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let _ = emit(
            &mut m,
            b_out,
            Op::DefineFunc {
                body: mid,
                env: EnvBase::Value(e0),
                captures: Vec::new(),
                length: 0,
            },
        );
        emit_void(&mut m, b_out, Op::Return { value: None });

        let b_mid = entry_of(&m, mid);
        let p0 = emit(
            &mut m,
            b_mid,
            Op::GetEnv {
                env: EnvBase::Current,
                level: 0,
            },
        );
        let e1 = emit(
            &mut m,
            b_mid,
            Op::NewLexEnv {
                parent: EnvBase::Value(p0),
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let e1_iid = inst_of(&m, e1);
        let put_e1 = emit_void(
            &mut m,
            b_mid,
            Op::PutLexVar {
                env: EnvBase::Value(e1),
                level: 0,
                slot: 0,
                value: v_sec,
                kind: LexEnvKind::Plain,
            },
        );
        let _ = emit(
            &mut m,
            b_mid,
            Op::DefineFunc {
                body: leaf,
                env: EnvBase::Value(e1),
                captures: Vec::new(),
                length: 0,
            },
        );
        emit_void(&mut m, b_mid, Op::Return { value: None });

        let b_leaf = entry_of(&m, leaf);
        let l0 = emit(
            &mut m,
            b_leaf,
            Op::GetEnv {
                env: EnvBase::Current,
                level: 0,
            },
        );
        let l0_mov = emit(&mut m, b_leaf, Op::Mov { src: l0 });
        let l1_via_cur = emit(
            &mut m,
            b_leaf,
            Op::GetEnv {
                env: EnvBase::Current,
                level: 1,
            },
        );
        let l1_via_val = emit(
            &mut m,
            b_leaf,
            Op::GetEnv {
                env: EnvBase::Value(l0_mov),
                level: 1,
            },
        );
        let get_mid_slot = emit(
            &mut m,
            b_leaf,
            Op::GetLexVar {
                env: EnvBase::Value(l0_mov),
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let get_outer_via_cur = emit(
            &mut m,
            b_leaf,
            Op::GetLexVar {
                env: EnvBase::Value(l1_via_cur),
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let get_outer_via_val = emit(
            &mut m,
            b_leaf,
            Op::GetLexVar {
                env: EnvBase::Value(l1_via_val),
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut m, b_leaf, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let idx = StaticLexEnvIndex::build(&m, &links);
        assert_eq!(idx.explicit_sites_at(put_e0), &[e0_iid]);
        assert_eq!(idx.explicit_sites_at(put_e1), &[e1_iid]);
        assert!(idx.env_ids_at(inst_of(&m, get_unk)).is_empty());
        assert_eq!(idx.explicit_sites_at(inst_of(&m, get_mid_slot)), &[e1_iid]);
        assert_eq!(
            idx.explicit_sites_at(inst_of(&m, get_outer_via_cur)),
            &[e0_iid]
        );
        assert_eq!(
            idx.explicit_sites_at(inst_of(&m, get_outer_via_val)),
            &[e0_iid]
        );
        assert_eq!(
            idx.env_ids_at(inst_of(&m, get_outer_via_val)),
            idx.env_ids_at(put_e0)
        );
        assert_differential_parity(&m);
    }

    #[test]
    fn differential_parity_across_multi_creator_loops_overflow_phi_sendable_patch_and_private() {
        let mut m = mk_module();
        let creator_a = add_func_named(&mut m, "creator_a");
        let creator_b = add_func_named(&mut m, "creator_b");
        let shared_child = add_func_named(&mut m, "shared_child");
        let overflow_fn = add_func_named(&mut m, "overflow_fn");
        let ssa_phi_fn = add_func_named(&mut m, "ssa_phi_fn");

        // 1. Multi-creator closure (`creator_a` pushes 2 `Plain` + 1 `Sendable` + 1 `Patch`,
        //    `creator_b` pushes 1 `Plain` + 1 `Sendable`, so `shared_child` joins uneven
        //    stack depths and multiple explicit sites per frame!).
        let ba = entry_of(&m, creator_a);
        let ea_p0 = emit(
            &mut m,
            ba,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let scope_cid = m.consts.push(erek_ir::consts::Const::Null);
        let ea_p1 = emit(
            &mut m,
            ba,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 1,
                scope_names: scope_cid,
            },
        );
        let ea_s0 = emit(
            &mut m,
            ba,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Sendable,
            },
        );
        let _ea_patch = emit(
            &mut m,
            ba,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Patch,
            },
        );
        let _ = emit(
            &mut m,
            ba,
            Op::DefineFunc {
                body: shared_child,
                env: EnvBase::Current,
                length: 0,
                captures: Vec::new(),
            },
        );
        emit_void(&mut m, ba, Op::Return { value: None });

        let bb_creator = entry_of(&m, creator_b);
        let eb_p1 = emit(
            &mut m,
            bb_creator,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let eb_s0 = emit(
            &mut m,
            bb_creator,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Sendable,
            },
        );
        let fn_ref = emit(
            &mut m,
            bb_creator,
            Op::DefineFunc {
                body: shared_child,
                env: EnvBase::Current,
                length: 0,
                captures: Vec::new(),
            },
        );
        let fn_mov = emit(&mut m, bb_creator, Op::Mov { src: fn_ref });
        let _ = emit(&mut m, bb_creator, Op::AllocClosure { func: fn_mov });
        emit_void(&mut m, bb_creator, Op::Return { value: None });

        // `shared_child` has a loop + private access + plain/sendable/patch reads + slice dedup.
        let bc_entry = entry_of(&m, shared_child);
        let bc_loop = add_block(&mut m, shared_child);
        let bc_exit = add_block(&mut m, shared_child);
        let cond_c = add_param(&mut m, shared_child, 0);
        emit_void(&mut m, bc_entry, Op::Branch { dest: bc_loop });
        link(&mut m, bc_entry, bc_loop);

        let ec_loop = emit(
            &mut m,
            bc_loop,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 2,
                kind: LexEnvKind::Plain,
            },
        );
        let get_child_top_1 = emit(
            &mut m,
            bc_loop,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let get_child_top_2 = emit(
            &mut m,
            bc_loop,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let get_shared_plain = emit(
            &mut m,
            bc_loop,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 1,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let get_shared_sendable = emit(
            &mut m,
            bc_loop,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Sendable,
            },
        );
        let get_shared_patch = emit(
            &mut m,
            bc_loop,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Patch,
            },
        );
        let priv_val = emit(
            &mut m,
            bc_loop,
            Op::LoadPrivate {
                level: 1,
                slot: 0,
                obj: cond_c,
            },
        );
        let priv_iid = inst_of(&m, priv_val);
        emit_void(&mut m, bc_loop, Op::PopLexEnv);
        emit_void(
            &mut m,
            bc_loop,
            Op::CondBranch {
                cond: cond_c,
                true_dest: bc_loop,
                false_dest: bc_exit,
            },
        );
        link(&mut m, bc_loop, bc_loop);
        link(&mut m, bc_loop, bc_exit);
        emit_void(&mut m, bc_exit, Op::Return { value: None });

        // 2. `MAX_DEPTH = 32` overflow + `tail_unknown` propagation when an uneven branch
        //    introduces an unknown outer frame and subsequent pushes drop it past 32 frames.
        let bo_entry = entry_of(&m, overflow_fn);
        let bo_left = add_block(&mut m, overflow_fn);
        let bo_right = add_block(&mut m, overflow_fn);
        let bo_merge = add_block(&mut m, overflow_fn);
        let unk_env_p = add_param(&mut m, overflow_fn, 0);
        emit_void(
            &mut m,
            bo_entry,
            Op::CondBranch {
                cond: unk_env_p,
                true_dest: bo_left,
                false_dest: bo_right,
            },
        );
        link(&mut m, bo_entry, bo_left);
        link(&mut m, bo_entry, bo_right);

        // `bo_left` pops the implicit root frame so `bo_left` has 0 frames (`tail_unknown: false`)
        // while `bo_right` keeps 1 frame (`ImplicitFunc(overflow_fn)`). Pushing 34 frames on both
        // `EnvBase::Current` and `EnvBase::Value(unk)` evicts outer frames (`tail_unknown: true`)
        // so hopping 32 levels yields unknown.
        emit_void(&mut m, bo_left, Op::PopLexEnv);
        emit_void(&mut m, bo_left, Op::Branch { dest: bo_merge });
        emit_void(&mut m, bo_right, Op::Branch { dest: bo_merge });
        link(&mut m, bo_left, bo_merge);
        link(&mut m, bo_right, bo_merge);

        let mut cur_ssa = unk_env_p;
        for _ in 0..34 {
            let _ = emit(
                &mut m,
                bo_merge,
                Op::NewLexEnv {
                    parent: EnvBase::Current,
                    num_vars: 1,
                    kind: LexEnvKind::Plain,
                },
            );
            cur_ssa = emit(
                &mut m,
                bo_merge,
                Op::NewLexEnv {
                    parent: EnvBase::Value(cur_ssa),
                    num_vars: 1,
                    kind: LexEnvKind::Plain,
                },
            );
        }
        let hopped_32 = emit(
            &mut m,
            bo_merge,
            Op::GetEnv {
                env: EnvBase::Value(cur_ssa),
                level: 32,
            },
        );
        let get_after_34 = emit(
            &mut m,
            bo_merge,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 31,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let get_hopped_unk = emit(
            &mut m,
            bo_merge,
            Op::GetLexVar {
                env: EnvBase::Value(hopped_32),
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut m, bo_merge, Op::Return { value: None });

        // 3. SSA `EnvBase::Value` across `Op::Phi` diamond.
        let bp_entry = entry_of(&m, ssa_phi_fn);
        let bp_t = add_block(&mut m, ssa_phi_fn);
        let bp_f = add_block(&mut m, ssa_phi_fn);
        let bp_join = add_block(&mut m, ssa_phi_fn);
        let cond_p = add_param(&mut m, ssa_phi_fn, 0);
        let base_e = emit(
            &mut m,
            bp_entry,
            Op::GetEnv {
                env: EnvBase::Current,
                level: 0,
            },
        );
        emit_void(
            &mut m,
            bp_entry,
            Op::CondBranch {
                cond: cond_p,
                true_dest: bp_t,
                false_dest: bp_f,
            },
        );
        link(&mut m, bp_entry, bp_t);
        link(&mut m, bp_entry, bp_f);

        let et = emit(
            &mut m,
            bp_t,
            Op::NewLexEnv {
                parent: EnvBase::Value(base_e),
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut m, bp_t, Op::Branch { dest: bp_join });
        link(&mut m, bp_t, bp_join);

        let ef = emit(
            &mut m,
            bp_f,
            Op::NewLexEnv {
                parent: EnvBase::Value(base_e),
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut m, bp_f, Op::Branch { dest: bp_join });
        link(&mut m, bp_f, bp_join);

        let phi_env = emit(
            &mut m,
            bp_join,
            Op::Phi {
                entries: vec![
                    PhiInput {
                        edge: Edge {
                            from: bp_t,
                            kind: EdgeKind::Normal,
                        },
                        value: et,
                    },
                    PhiInput {
                        edge: Edge {
                            from: bp_f,
                            kind: EdgeKind::Normal,
                        },
                        value: ef,
                    },
                ],
            },
        );
        let get_phi = emit(
            &mut m,
            bp_join,
            Op::GetLexVar {
                env: EnvBase::Value(phi_env),
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut m, bp_join, Op::Return { value: None });

        assert_differential_parity(&m);

        let links = ModuleLinkTable::build(&m);
        let idx = StaticLexEnvIndex::build(&m, &links);
        let _ = ea_p0;
        assert_eq!(
            idx.explicit_sites_at(inst_of(&m, get_child_top_1)),
            &[inst_of(&m, ec_loop)]
        );
        // Same scope frame shares identical deduplicated slice in the flat pool!
        assert_eq!(
            idx.env_ids_at(inst_of(&m, get_child_top_1)).as_ptr(),
            idx.env_ids_at(inst_of(&m, get_child_top_2)).as_ptr()
        );
        assert_eq!(
            idx.explicit_sites_at(inst_of(&m, get_shared_plain)),
            &[inst_of(&m, ea_p1), inst_of(&m, eb_p1)]
        );
        assert_eq!(
            idx.explicit_sites_at(priv_iid),
            &[inst_of(&m, ea_p1), inst_of(&m, eb_p1)]
        );
        assert_eq!(
            idx.explicit_sites_at(inst_of(&m, get_shared_sendable)),
            &[inst_of(&m, ea_s0), inst_of(&m, eb_s0)]
        );
        // `Patch` was only pushed in `creator_a` (depth 2) and left at implicit root in
        // `creator_b` (depth 1), so level 0 joins `[ea_patch, ImplicitFunc(creator_b)]` (both known)!
        assert_eq!(idx.env_ids_at(inst_of(&m, get_shared_patch)).len(), 2);
        assert!(!idx.explicit_sites_at(inst_of(&m, get_after_34)).is_empty());
        assert!(idx.env_ids_at(inst_of(&m, get_hopped_unk)).is_empty());
        assert_eq!(
            idx.explicit_sites_at(inst_of(&m, get_phi)),
            &[inst_of(&m, et), inst_of(&m, ef)]
        );
        assert!(idx.approx_heap_bytes() > 0);
    }

    #[test]
    fn out_of_bounds_u32_max_block_id_is_filtered_without_allocation_spike() {
        let mut m = mk_module();
        let f = add_func_named(&mut m, "malformed_oob_block_fn");
        let b0 = entry_of(&m, f);
        let env_v = emit(
            &mut m,
            b0,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let get_v = emit(
            &mut m,
            b0,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        // Malformed terminator jumping to `BlockId::new(u32::MAX)` AND bogus
        // `BlockId::new(u32::MAX)` appended directly to `fd.blocks`.
        emit_void(
            &mut m,
            b0,
            Op::Branch {
                dest: BlockId::new(u32::MAX),
            },
        );
        m.func_mut(f)
            .expect("func")
            .blocks
            .push(BlockId::new(u32::MAX));

        assert_differential_parity(&m);
        let links = ModuleLinkTable::build(&m);
        let idx = StaticLexEnvIndex::build(&m, &links);
        assert_eq!(
            idx.explicit_sites_at(inst_of(&m, get_v)),
            &[inst_of(&m, env_v)]
        );
        assert_eq!(idx.env_ids_at(inst_of(&m, get_v)).len(), 1);
        assert!(idx.approx_heap_bytes() < 4096);
    }

    #[test]
    fn repeated_260_child_captures_and_300_sequential_phi_diamonds_preserve_all_sites_linearly() {
        // 1. 260 (> 256!) repetitions of `NewLexEnv -> PutLexVar(0, 0, ...) -> DefineFunc(same_child) -> PopLexEnv`:
        //    must preserve ALL 260 scope IDs and explicit sites at `same_child`'s `GetLexVar`
        //    (zero widening to `&[]`) while `dag.frame_count()` stays strictly linear (`< 550`).
        let mut m = mk_module();
        let parent = add_func_named(&mut m, "parent_260");
        let same_child = add_func_named(&mut m, "same_child_260");

        let bp = entry_of(&m, parent);
        let init_val = load_number(&mut m, bp, 1.0);
        let mut expected_sites = Vec::with_capacity(260);
        let mut parent_put_eids = Vec::with_capacity(260);
        for _ in 0..260 {
            let ev = emit(
                &mut m,
                bp,
                Op::NewLexEnv {
                    parent: EnvBase::Current,
                    num_vars: 1,
                    kind: LexEnvKind::Plain,
                },
            );
            expected_sites.push(inst_of(&m, ev));
            let put_iid = InstId::new(m.insts.len() as u32);
            emit_void(
                &mut m,
                bp,
                Op::PutLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    value: init_val,
                    kind: LexEnvKind::Plain,
                },
            );
            parent_put_eids.push(put_iid);
            let _ = emit(
                &mut m,
                bp,
                Op::DefineFunc {
                    body: same_child,
                    env: EnvBase::Current,
                    length: 0,
                    captures: Vec::new(),
                },
            );
            emit_void(&mut m, bp, Op::PopLexEnv);
        }
        emit_void(&mut m, bp, Op::Return { value: None });

        let bc = entry_of(&m, same_child);
        let child_get = emit(
            &mut m,
            bc,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut m, bc, Op::Return { value: None });

        assert_differential_parity(&m);
        let (idx, frame_count, retained_trie_nodes) = StaticLexEnvIndex::build_inner(&m);
        assert_eq!(
            idx.explicit_sites_at(inst_of(&m, child_get)),
            expected_sites.as_slice()
        );
        let child_eids = idx.env_ids_at(inst_of(&m, child_get));
        assert_eq!(child_eids.len(), 260);
        for (k, &put_iid) in parent_put_eids.iter().enumerate() {
            assert_eq!(idx.env_ids_at(put_iid), &[child_eids[k]]);
        }
        assert!(
            frame_count < 550,
            "expected O(N) frame_count < 550, got {frame_count}"
        );
        assert!(
            retained_trie_nodes < 550,
            "expected O(N) retained_trie_nodes < 550, got {retained_trie_nodes}"
        );

        // 2. Sequential 300-step binary-diamond `EnvBase::Value` `Phi` chain:
        //    preserves all 301 explicit sites with zero widening to `&[]`, while
        //    persistent Patricia bit-tree sharing bounds `retained_trie_node_count()`
        //    to `< 2,000` nodes (instead of `1 + 2 + ... + 300 = 45,450` flat keys!).
        let mut m_wide = mk_module();
        let wide_fn = add_func_named(&mut m_wide, "wide_phi_chain_300");
        let cond = add_param(&mut m_wide, wide_fn, 0);
        let mut cur_block = entry_of(&m_wide, wide_fn);
        let base_env = emit(
            &mut m_wide,
            cur_block,
            Op::GetEnv {
                env: EnvBase::Current,
                level: 0,
            },
        );
        let mut acc_env = emit(
            &mut m_wide,
            cur_block,
            Op::NewLexEnv {
                parent: EnvBase::Value(base_env),
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        for _ in 0..300 {
            let bt = add_block(&mut m_wide, wide_fn);
            let bf = add_block(&mut m_wide, wide_fn);
            let bj = add_block(&mut m_wide, wide_fn);
            emit_void(
                &mut m_wide,
                cur_block,
                Op::CondBranch {
                    cond,
                    true_dest: bt,
                    false_dest: bf,
                },
            );
            link(&mut m_wide, cur_block, bt);
            link(&mut m_wide, cur_block, bf);

            let fresh = emit(
                &mut m_wide,
                bt,
                Op::NewLexEnv {
                    parent: EnvBase::Value(base_env),
                    num_vars: 1,
                    kind: LexEnvKind::Plain,
                },
            );
            emit_void(&mut m_wide, bt, Op::Branch { dest: bj });
            link(&mut m_wide, bt, bj);
            emit_void(&mut m_wide, bf, Op::Branch { dest: bj });
            link(&mut m_wide, bf, bj);

            acc_env = emit(
                &mut m_wide,
                bj,
                Op::Phi {
                    entries: vec![
                        PhiInput {
                            edge: Edge {
                                from: bt,
                                kind: EdgeKind::Normal,
                            },
                            value: fresh,
                        },
                        PhiInput {
                            edge: Edge {
                                from: bf,
                                kind: EdgeKind::Normal,
                            },
                            value: acc_env,
                        },
                    ],
                },
            );
            cur_block = bj;
        }
        let wide_get = emit(
            &mut m_wide,
            cur_block,
            Op::GetLexVar {
                env: EnvBase::Value(acc_env),
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut m_wide, cur_block, Op::Return { value: None });

        assert_differential_parity(&m_wide);
        let (wide_idx, wide_frames, wide_trie_nodes) = StaticLexEnvIndex::build_inner(&m_wide);
        assert_eq!(wide_idx.env_ids_at(inst_of(&m_wide, wide_get)).len(), 301);
        assert_eq!(
            wide_idx.explicit_sites_at(inst_of(&m_wide, wide_get)).len(),
            301
        );
        assert!(
            wide_frames < 2_000,
            "unexpected wide_frames = {wide_frames}"
        );
        assert!(
            wide_trie_nodes < 2_000,
            "expected < 2,000 Patricia trie nodes on 300-diamond chain, got {wide_trie_nodes}"
        );
    }

    #[test]
    fn linear_500_block_ssa_get_env_and_env_base_value_chain_wakes_only_dependent_blocks() {
        let mut m = mk_module();
        let f = add_func_named(&mut m, "ssa_env_500_blocks");
        let b0 = entry_of(&m, f);
        let env0 = emit(
            &mut m,
            b0,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let mut cur_val = emit(
            &mut m,
            b0,
            Op::GetEnv {
                env: EnvBase::Current,
                level: 0,
            },
        );
        let mut prev_blk = b0;
        for step in 1..500 {
            let nb = add_block(&mut m, f);
            emit_void(&mut m, prev_blk, Op::Branch { dest: nb });
            link(&mut m, prev_blk, nb);
            cur_val = if step % 2 == 0 {
                emit(&mut m, nb, Op::Mov { src: cur_val })
            } else {
                emit(
                    &mut m,
                    nb,
                    Op::GetEnv {
                        env: EnvBase::Value(cur_val),
                        level: 0,
                    },
                )
            };
            prev_blk = nb;
        }
        let get_tail = emit(
            &mut m,
            prev_blk,
            Op::GetLexVar {
                env: EnvBase::Value(cur_val),
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut m, prev_blk, Op::Return { value: None });

        assert_differential_parity(&m);
        let (idx, _frames, trie_nodes) = StaticLexEnvIndex::build_inner(&m);
        assert_eq!(
            idx.explicit_sites_at(inst_of(&m, get_tail)),
            &[inst_of(&m, env0)]
        );
        assert!(trie_nodes < 16, "unexpected trie_nodes = {trie_nodes}");
    }

    #[test]
    fn wide_512_switch_and_512_descending_define_func_phi_resolve_linearly() {
        let mut m = mk_module();
        let driver = add_func_named(&mut m, "wide_512_switch_driver");
        let mut leaves = Vec::with_capacity(512);
        let mut leaf_gets = Vec::with_capacity(512);
        for i in 0..512 {
            let lf = add_func_named(&mut m, &format!("leaf_fn_{i}"));
            let bl = entry_of(&m, lf);
            let gv = emit(
                &mut m,
                bl,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            emit_void(&mut m, bl, Op::Return { value: None });
            leaves.push(lf);
            leaf_gets.push(gv);
        }

        let disc = add_param(&mut m, driver, 0);
        let b_entry = entry_of(&m, driver);
        let shared_env = emit(
            &mut m,
            b_entry,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let b_join = add_block(&mut m, driver);
        let b_default = add_block(&mut m, driver);

        let mut cases = Vec::with_capacity(512);
        let mut phi_entries = Vec::with_capacity(513);
        // Feed 512 `DefineFunc` values into one `Phi` in strictly descending `FuncId`
        // order across a 512-case `Switch` block!
        for (case_idx, &lf) in leaves.iter().rev().enumerate() {
            let bc = add_block(&mut m, driver);
            let c_cid = m.consts.push(erek_ir::Const::Int32(case_idx as u32));
            cases.push(erek_ir::op::SwitchCase {
                value: c_cid,
                target: bc,
            });
            link(&mut m, b_entry, bc);

            let df = emit(
                &mut m,
                bc,
                Op::DefineFunc {
                    body: lf,
                    env: EnvBase::Current,
                    length: 0,
                    captures: Vec::new(),
                },
            );
            emit_void(&mut m, bc, Op::Branch { dest: b_join });
            link(&mut m, bc, b_join);
            phi_entries.push(PhiInput {
                edge: Edge {
                    from: bc,
                    kind: EdgeKind::Normal,
                },
                value: df,
            });
        }

        let df_def = emit(
            &mut m,
            b_default,
            Op::DefineFunc {
                body: leaves[0],
                env: EnvBase::Current,
                length: 0,
                captures: Vec::new(),
            },
        );
        emit_void(&mut m, b_default, Op::Branch { dest: b_join });
        link(&mut m, b_entry, b_default);
        link(&mut m, b_default, b_join);
        phi_entries.push(PhiInput {
            edge: Edge {
                from: b_default,
                kind: EdgeKind::Normal,
            },
            value: df_def,
        });

        emit_void(
            &mut m,
            b_entry,
            Op::Switch(Box::new(erek_ir::op::SwitchData {
                discriminant: disc,
                cases,
                default_dest: b_default,
            })),
        );

        let merged_fn = emit(
            &mut m,
            b_join,
            Op::Phi {
                entries: phi_entries,
            },
        );
        let _ = emit(&mut m, b_join, Op::AllocClosure { func: merged_fn });
        emit_void(&mut m, b_join, Op::Return { value: None });

        assert_differential_parity(&m);
        let links = ModuleLinkTable::build(&m);
        let idx = StaticLexEnvIndex::build(&m, &links);
        let expected_site = [inst_of(&m, shared_env)];
        for &gv in &leaf_gets {
            assert_eq!(idx.explicit_sites_at(inst_of(&m, gv)), &expected_site);
            assert_eq!(idx.env_ids_at(inst_of(&m, gv)).len(), 1);
        }
    }

    #[test]
    fn push_33_pop_32_overflow_sets_tail_unknown_and_preserves_unknown_across_join() {
        let mut m = mk_module();
        let f = add_func_named(&mut m, "overflow_33_pop_32_join");
        let cond = add_param(&mut m, f, 0);
        let b_entry = entry_of(&m, f);
        let b_overflow = add_block(&mut m, f);
        let b_sibling = add_block(&mut m, f);
        let b_merge = add_block(&mut m, f);

        // Start from 0 frames (`PopLexEnv` removes implicit entry frame) so pushing
        // 33 known frames evicts frame #1 at depth 33, and 32 `PopLexEnv`s leave
        // `frames: []` with `tail_unknown: true` (`ChainId::UNKNOWN`, NOT `BOTTOM`!).
        emit_void(&mut m, b_entry, Op::PopLexEnv);
        emit_void(
            &mut m,
            b_entry,
            Op::CondBranch {
                cond,
                true_dest: b_overflow,
                false_dest: b_sibling,
            },
        );
        link(&mut m, b_entry, b_overflow);
        link(&mut m, b_entry, b_sibling);

        for _ in 0..33 {
            let _ = emit(
                &mut m,
                b_overflow,
                Op::NewLexEnv {
                    parent: EnvBase::Current,
                    num_vars: 1,
                    kind: LexEnvKind::Plain,
                },
            );
        }
        for _ in 0..32 {
            emit_void(&mut m, b_overflow, Op::PopLexEnv);
        }
        emit_void(&mut m, b_overflow, Op::Branch { dest: b_merge });
        link(&mut m, b_overflow, b_merge);

        let _sib_env = emit(
            &mut m,
            b_sibling,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut m, b_sibling, Op::Branch { dest: b_merge });
        link(&mut m, b_sibling, b_merge);

        let merged_get = emit(
            &mut m,
            b_merge,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut m, b_merge, Op::Return { value: None });

        assert_differential_parity(&m);
        let links = ModuleLinkTable::build(&m);
        let idx = StaticLexEnvIndex::build(&m, &links);
        assert!(
            idx.env_ids_at(inst_of(&m, merged_get)).is_empty(),
            "overflowed 33-push / 32-pop branch must preserve unknown env across join"
        );
        assert!(idx.explicit_sites_at(inst_of(&m, merged_get)).is_empty());
    }

    #[test]
    fn three_way_600_diamond_phi_chain_caps_slice_pools_and_widens_private_brand() {
        let mut m = mk_module();
        let f = add_func_named(&mut m, "three_way_phi_600");
        let disc = add_param(&mut m, f, 0);
        let priv_child = add_func_named(&mut m, "widened_private_brand_child");
        let priv_obj = add_param(&mut m, priv_child, 0);

        let mut cur_b = entry_of(&m, f);
        let base_env = emit(
            &mut m,
            cur_b,
            Op::GetEnv {
                env: EnvBase::Current,
                level: 0,
            },
        );
        let mut acc = emit(
            &mut m,
            cur_b,
            Op::NewLexEnv {
                parent: EnvBase::Value(base_env),
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let c0 = m.consts.push(erek_ir::Const::Int32(0));
        let c1 = m.consts.push(erek_ir::Const::Int32(1));
        let mut reads = Vec::with_capacity(600);

        for _ in 0..600 {
            let b_acc = add_block(&mut m, f);
            let b_f1 = add_block(&mut m, f);
            let b_f2 = add_block(&mut m, f);
            let b_join = add_block(&mut m, f);
            emit_void(
                &mut m,
                cur_b,
                Op::Switch(Box::new(erek_ir::op::SwitchData {
                    discriminant: disc,
                    cases: vec![
                        erek_ir::op::SwitchCase {
                            value: c0,
                            target: b_f1,
                        },
                        erek_ir::op::SwitchCase {
                            value: c1,
                            target: b_f2,
                        },
                    ],
                    default_dest: b_acc,
                })),
            );
            link(&mut m, cur_b, b_acc);
            link(&mut m, cur_b, b_f1);
            link(&mut m, cur_b, b_f2);

            let fresh1 = emit(
                &mut m,
                b_f1,
                Op::NewLexEnv {
                    parent: EnvBase::Value(base_env),
                    num_vars: 1,
                    kind: LexEnvKind::Plain,
                },
            );
            let fresh2 = emit(
                &mut m,
                b_f2,
                Op::NewLexEnv {
                    parent: EnvBase::Value(base_env),
                    num_vars: 1,
                    kind: LexEnvKind::Plain,
                },
            );
            for b_pred in [b_acc, b_f1, b_f2] {
                emit_void(&mut m, b_pred, Op::Branch { dest: b_join });
                link(&mut m, b_pred, b_join);
            }
            acc = emit(
                &mut m,
                b_join,
                Op::Phi {
                    entries: vec![
                        PhiInput {
                            edge: Edge {
                                from: b_acc,
                                kind: EdgeKind::Normal,
                            },
                            value: acc,
                        },
                        PhiInput {
                            edge: Edge {
                                from: b_f1,
                                kind: EdgeKind::Normal,
                            },
                            value: fresh1,
                        },
                        PhiInput {
                            edge: Edge {
                                from: b_f2,
                                kind: EdgeKind::Normal,
                            },
                            value: fresh2,
                        },
                    ],
                },
            );
            let read_v = emit(
                &mut m,
                b_join,
                Op::GetLexVar {
                    env: EnvBase::Value(acc),
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            reads.push(inst_of(&m, read_v));
            cur_b = b_join;
        }
        let _ = emit(
            &mut m,
            cur_b,
            Op::DefineFunc {
                body: priv_child,
                env: EnvBase::Value(acc),
                length: 0,
                captures: Vec::new(),
            },
        );
        emit_void(&mut m, cur_b, Op::Return { value: None });

        let bp = entry_of(&m, priv_child);
        let def_priv_iid = emit_void(
            &mut m,
            bp,
            Op::DefinePrivate {
                level: 0,
                slot: 0,
                obj: priv_obj,
                value: priv_obj,
            },
        );
        let load_priv = emit(
            &mut m,
            bp,
            Op::LoadPrivate {
                level: 0,
                slot: 0,
                obj: priv_obj,
            },
        );
        emit_void(&mut m, bp, Op::Return { value: None });

        let t0 = std::time::Instant::now();
        let (idx, frames, trie_nodes) = StaticLexEnvIndex::build_inner(&m);
        let elapsed = t0.elapsed();
        assert!(
            elapsed < std::time::Duration::from_secs(30),
            "600-step 3-way Phi diamond took {elapsed:?}"
        );
        for (step, &riid) in reads.iter().enumerate() {
            let expected = 1 + 2 * (step + 1);
            if expected <= MAX_TRACKED_LEX_FRAME_KEYS as usize {
                assert_eq!(idx.explicit_sites_at(riid).len(), expected);
                assert_eq!(idx.env_ids_at(riid).len(), expected);
            } else {
                assert!(idx.explicit_sites_at(riid).is_empty());
                assert!(idx.env_ids_at(riid).is_empty());
            }
        }
        assert!(idx.explicit_sites_at(def_priv_iid).is_empty());
        assert!(idx.explicit_sites_at(inst_of(&m, load_priv)).is_empty());
        assert!(idx.env_id_data.len() <= 66_000);
        assert!(idx.explicit_site_data.len() <= 66_000);
        assert!(idx.approx_heap_bytes() < 1_000_000);
        assert!(frames < 3_500, "unexpected frames = {frames}");
        assert!(trie_nodes < 3_500, "unexpected trie_nodes = {trie_nodes}");
        assert_differential_parity(&m);
    }

    #[test]
    fn phi_512_define_funcs_with_512_chained_movs_and_alloc_closures_uses_linear_func_trie() {
        let mut m = mk_module();
        let driver = add_func_named(&mut m, "phi_512_mov_512_driver");
        let mut leaves = Vec::with_capacity(512);
        let mut leaf_gets = Vec::with_capacity(512);
        for i in 0..512 {
            let lf = add_func_named(&mut m, &format!("phi_mov_leaf_{i}"));
            let bl = entry_of(&m, lf);
            let gv = emit(
                &mut m,
                bl,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            emit_void(&mut m, bl, Op::Return { value: None });
            leaves.push(lf);
            leaf_gets.push(gv);
        }

        let disc = add_param(&mut m, driver, 0);
        let b_entry = entry_of(&m, driver);
        let shared_env = emit(
            &mut m,
            b_entry,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let val = load_number(&mut m, b_entry, 7.0);
        let put_iid = emit_void(
            &mut m,
            b_entry,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: val,
                kind: LexEnvKind::Plain,
            },
        );
        let b_join = add_block(&mut m, driver);
        let mut case_blocks = Vec::with_capacity(512);
        let mut cases = Vec::with_capacity(511);
        let mut phi_entries = Vec::with_capacity(512);
        for (idx_case, &lf) in leaves.iter().enumerate() {
            let bc = add_block(&mut m, driver);
            case_blocks.push(bc);
            if idx_case > 0 {
                let cid = m.consts.push(erek_ir::Const::Int32(idx_case as u32));
                cases.push(erek_ir::op::SwitchCase {
                    value: cid,
                    target: bc,
                });
            }
            link(&mut m, b_entry, bc);
            let df = emit(
                &mut m,
                bc,
                Op::DefineFunc {
                    body: lf,
                    env: EnvBase::Current,
                    length: 0,
                    captures: Vec::new(),
                },
            );
            emit_void(&mut m, bc, Op::Branch { dest: b_join });
            link(&mut m, bc, b_join);
            phi_entries.push(PhiInput {
                edge: Edge {
                    from: bc,
                    kind: EdgeKind::Normal,
                },
                value: df,
            });
        }
        emit_void(
            &mut m,
            b_entry,
            Op::Switch(Box::new(erek_ir::op::SwitchData {
                discriminant: disc,
                cases,
                default_dest: case_blocks[0],
            })),
        );

        let mut cur_fn_val = emit(
            &mut m,
            b_join,
            Op::Phi {
                entries: phi_entries,
            },
        );
        for _ in 0..512 {
            cur_fn_val = emit(&mut m, b_join, Op::Mov { src: cur_fn_val });
            let _ = emit(&mut m, b_join, Op::AllocClosure { func: cur_fn_val });
        }
        emit_void(&mut m, b_join, Op::Return { value: None });

        let (idx, stats) = StaticLexEnvIndex::build_with_stats(&m);
        assert!(
            stats.func_trie_nodes < 1_500,
            "expected O(N) func_dag trie nodes < 1,500, got {}",
            stats.func_trie_nodes
        );
        let exp_site = [inst_of(&m, shared_env)];
        let exp_eids = idx.env_ids_at(put_iid);
        assert_eq!(exp_eids.len(), 1);
        for &gv in &leaf_gets {
            let giid = inst_of(&m, gv);
            assert_eq!(idx.explicit_sites_at(giid), &exp_site);
            assert_eq!(idx.env_ids_at(giid), exp_eids);
        }
    }

    #[test]
    fn shared_512_method_object_literal_across_256_and_520_parents_resolves_and_widens_linearly() {
        let build_case = |n_parents: usize, n_methods: usize, self_instantiating: bool| {
            let mut m = mk_module();
            let mut methods = Vec::with_capacity(n_methods);
            let mut method_gets = Vec::with_capacity(n_methods);
            for j in 0..n_methods {
                let mf = add_func_named(&mut m, &format!("obj_method_{j}"));
                let bm = entry_of(&m, mf);
                let gv = emit(
                    &mut m,
                    bm,
                    Op::GetLexVar {
                        env: EnvBase::Current,
                        level: 0,
                        slot: 0,
                        kind: LexEnvKind::Plain,
                    },
                );
                methods.push(mf);
                method_gets.push(inst_of(&m, gv));
            }
            let mut entries = Vec::with_capacity(n_methods);
            for (j, &mf) in methods.iter().enumerate() {
                let k_sym = m.sym.intern(&format!("m_{j}"));
                let k_cid = m.consts.intern(erek_ir::Const::String(k_sym));
                let v_cid = m.consts.intern(erek_ir::Const::method_ref(mf));
                entries.push(erek_ir::ObjectEntry::new(k_cid, v_cid));
            }
            let shape = m.consts.push_object(entries);
            for (j, &mf) in methods.iter().enumerate() {
                let bm = entry_of(&m, mf);
                if self_instantiating && j < 2 {
                    let _ = emit(
                        &mut m,
                        bm,
                        Op::NewLexEnv {
                            parent: EnvBase::Current,
                            num_vars: 1,
                            kind: LexEnvKind::Plain,
                        },
                    );
                    let _ = emit(&mut m, bm, Op::AllocObject { shape });
                }
                emit_void(&mut m, bm, Op::Return { value: None });
            }

            let mut parent_sites = Vec::with_capacity(n_parents);
            let mut parent_puts = Vec::with_capacity(n_parents);
            for i in 0..n_parents {
                let pf = add_func_named(&mut m, &format!("obj_parent_{i}"));
                let bp = entry_of(&m, pf);
                let ev = emit(
                    &mut m,
                    bp,
                    Op::NewLexEnv {
                        parent: EnvBase::Current,
                        num_vars: 1,
                        kind: LexEnvKind::Plain,
                    },
                );
                parent_sites.push(inst_of(&m, ev));
                let val = load_number(&mut m, bp, i as f64);
                let put_iid = emit_void(
                    &mut m,
                    bp,
                    Op::PutLexVar {
                        env: EnvBase::Current,
                        level: 0,
                        slot: 0,
                        value: val,
                        kind: LexEnvKind::Plain,
                    },
                );
                parent_puts.push(put_iid);
                let _ = emit(&mut m, bp, Op::AllocObject { shape });
                emit_void(&mut m, bp, Op::Return { value: None });
            }
            (m, method_gets, parent_sites, parent_puts)
        };

        // Differential parity on self-referencing `ObjectLiteral` methods (`child_fid != fid`).
        let (m_self, _, _, _) = build_case(3, 6, true);
        assert_differential_parity(&m_self);

        // 1. `256` independent parents × `512` methods (`<= 512` keys): exact 256 scope IDs!
        let (m_256, gets_256, sites_256, puts_256) = build_case(256, 512, false);
        let (idx_256, stats_256) = StaticLexEnvIndex::build_with_stats(&m_256);
        let first_eids = idx_256.env_ids_at(gets_256[0]);
        assert_eq!(first_eids.len(), 256);
        for (p_idx, &put_iid) in puts_256.iter().enumerate() {
            assert_eq!(idx_256.env_ids_at(put_iid), &[first_eids[p_idx]]);
        }
        for &giid in &gets_256 {
            assert_eq!(idx_256.explicit_sites_at(giid), sites_256.as_slice());
            assert_eq!(idx_256.env_ids_at(giid).as_ptr(), first_eids.as_ptr());
        }
        assert_eq!(idx_256.env_id_data.len(), 256 + 256);
        assert_eq!(idx_256.explicit_site_data.len(), 256 + 256);
        assert!(stats_256.frame_count < 1_500);

        // 2. `520` independent parents × `512` methods (`> 512` keys): widens to `EMPTY_UNKNOWN`!
        let (m_520, gets_520, _, puts_520) = build_case(520, 512, false);
        let t0 = std::time::Instant::now();
        let (idx_520, stats_520) = StaticLexEnvIndex::build_with_stats(&m_520);
        let elapsed = t0.elapsed();
        assert!(
            elapsed < std::time::Duration::from_secs(30),
            "520-parent x 512-method ObjectLiteral took {elapsed:?}"
        );
        for &put_iid in &puts_520 {
            assert_eq!(idx_520.env_ids_at(put_iid).len(), 1);
        }
        for &giid in &gets_520 {
            assert!(idx_520.env_ids_at(giid).is_empty());
            assert!(idx_520.explicit_sites_at(giid).is_empty());
        }
        assert!(stats_520.frame_count < 3_000);
        assert!(idx_520.approx_heap_bytes() < 64_000);
    }

    #[test]
    fn chained_2048_movs_into_2048_phi_and_512_distinct_closures_into_512_phi_resolve_linearly() {
        let mut m = mk_module();

        // 1. `2,048` chained `Mov`s of a single closure all feeding one `2,048`-entry `Phi`:
        let chain_driver = add_func_named(&mut m, "chain_mov_phi_driver");
        let chain_leaf = add_func_named(&mut m, "chain_leaf");
        let bl = entry_of(&m, chain_leaf);
        let chain_get_val = emit(
            &mut m,
            bl,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut m, bl, Op::Return { value: None });
        let chain_get_iid = inst_of(&m, chain_get_val);

        let chain_disc = add_param(&mut m, chain_driver, 0);
        let c_entry = entry_of(&m, chain_driver);
        let chain_env = emit(
            &mut m,
            c_entry,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let chain_val = load_number(&mut m, c_entry, 11.0);
        let chain_put_iid = emit_void(
            &mut m,
            c_entry,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: chain_val,
                kind: LexEnvKind::Plain,
            },
        );
        let mut cur_mov = emit(
            &mut m,
            c_entry,
            Op::DefineFunc {
                body: chain_leaf,
                env: EnvBase::Current,
                length: 0,
                captures: Vec::new(),
            },
        );
        let mut mov_vals = Vec::with_capacity(2_048);
        for _ in 0..2_048 {
            cur_mov = emit(&mut m, c_entry, Op::Mov { src: cur_mov });
            mov_vals.push(cur_mov);
        }
        let c_join = add_block(&mut m, chain_driver);
        let mut c_case_blocks = Vec::with_capacity(2_048);
        let mut c_cases = Vec::with_capacity(2_047);
        let mut c_phi_entries = Vec::with_capacity(2_048);
        for (i, &mv) in mov_vals.iter().enumerate() {
            let bc = add_block(&mut m, chain_driver);
            c_case_blocks.push(bc);
            if i > 0 {
                let cid = m.consts.push(erek_ir::Const::Int32(i as u32));
                c_cases.push(erek_ir::op::SwitchCase {
                    value: cid,
                    target: bc,
                });
            }
            link(&mut m, c_entry, bc);
            emit_void(&mut m, bc, Op::Branch { dest: c_join });
            link(&mut m, bc, c_join);
            c_phi_entries.push(PhiInput {
                edge: Edge {
                    from: bc,
                    kind: EdgeKind::Normal,
                },
                value: mv,
            });
        }
        emit_void(
            &mut m,
            c_entry,
            Op::Switch(Box::new(erek_ir::op::SwitchData {
                discriminant: chain_disc,
                cases: c_cases,
                default_dest: c_case_blocks[0],
            })),
        );
        let chain_phi = emit(
            &mut m,
            c_join,
            Op::Phi {
                entries: c_phi_entries,
            },
        );
        let _ = emit(&mut m, c_join, Op::AllocClosure { func: chain_phi });
        emit_void(&mut m, c_join, Op::Return { value: None });

        // 2. `512` distinct closures (through per-branch `Mov`s) feeding one `512`-entry `Phi`:
        let wide_driver = add_func_named(&mut m, "wide_closure_phi_driver");
        let mut wide_leaves = Vec::with_capacity(512);
        let mut wide_gets = Vec::with_capacity(512);
        for i in 0..512 {
            let lf = add_func_named(&mut m, &format!("wide_delta_leaf_{i}"));
            let wb = entry_of(&m, lf);
            let gv = emit(
                &mut m,
                wb,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            emit_void(&mut m, wb, Op::Return { value: None });
            wide_leaves.push(lf);
            wide_gets.push(inst_of(&m, gv));
        }

        let wide_disc = add_param(&mut m, wide_driver, 0);
        let w_entry = entry_of(&m, wide_driver);
        let wide_env = emit(
            &mut m,
            w_entry,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let wide_val = load_number(&mut m, w_entry, 29.0);
        let wide_put_iid = emit_void(
            &mut m,
            w_entry,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: wide_val,
                kind: LexEnvKind::Plain,
            },
        );
        let w_join = add_block(&mut m, wide_driver);
        let mut w_case_blocks = Vec::with_capacity(512);
        let mut w_cases = Vec::with_capacity(511);
        let mut w_phi_entries = Vec::with_capacity(512);
        for (i, &lf) in wide_leaves.iter().enumerate() {
            let bc = add_block(&mut m, wide_driver);
            w_case_blocks.push(bc);
            if i > 0 {
                let cid = m.consts.push(erek_ir::Const::Int32(i as u32));
                w_cases.push(erek_ir::op::SwitchCase {
                    value: cid,
                    target: bc,
                });
            }
            link(&mut m, w_entry, bc);
            let df = emit(
                &mut m,
                bc,
                Op::DefineFunc {
                    body: lf,
                    env: EnvBase::Current,
                    length: 0,
                    captures: Vec::new(),
                },
            );
            let df_mov = emit(&mut m, bc, Op::Mov { src: df });
            emit_void(&mut m, bc, Op::Branch { dest: w_join });
            link(&mut m, bc, w_join);
            w_phi_entries.push(PhiInput {
                edge: Edge {
                    from: bc,
                    kind: EdgeKind::Normal,
                },
                value: df_mov,
            });
        }
        emit_void(
            &mut m,
            w_entry,
            Op::Switch(Box::new(erek_ir::op::SwitchData {
                discriminant: wide_disc,
                cases: w_cases,
                default_dest: w_case_blocks[0],
            })),
        );
        let wide_phi = emit(
            &mut m,
            w_join,
            Op::Phi {
                entries: w_phi_entries,
            },
        );
        let _ = emit(&mut m, w_join, Op::AllocClosure { func: wide_phi });
        emit_void(&mut m, w_join, Op::Return { value: None });

        let t0 = std::time::Instant::now();
        let (idx, stats) = StaticLexEnvIndex::build_with_stats(&m);
        let elapsed = t0.elapsed();
        assert!(
            elapsed < std::time::Duration::from_secs(30),
            "2048-Mov Phi + 512-closure Phi propagation took {elapsed:?}"
        );
        assert!(
            stats.func_trie_nodes < 1_500,
            "expected O(N) func_dag trie nodes < 1,500, got {}",
            stats.func_trie_nodes
        );

        let exp_chain_site = [inst_of(&m, chain_env)];
        let exp_chain_eids = idx.env_ids_at(chain_put_iid);
        assert_eq!(exp_chain_eids.len(), 1);
        assert_eq!(idx.explicit_sites_at(chain_get_iid), &exp_chain_site);
        assert_eq!(idx.env_ids_at(chain_get_iid), exp_chain_eids);

        let exp_wide_site = [inst_of(&m, wide_env)];
        let exp_wide_eids = idx.env_ids_at(wide_put_iid);
        assert_eq!(exp_wide_eids.len(), 1);
        for &giid in &wide_gets {
            assert_eq!(idx.explicit_sites_at(giid), &exp_wide_site);
            assert_eq!(idx.env_ids_at(giid), exp_wide_eids);
        }
    }

    #[test]
    fn reverse_512_closure_phi_chain_evaluates_in_topological_scc_order_without_quadratic_tries() {
        let mut m = mk_module();
        let n = 512usize;
        let driver = add_func_named(&mut m, "reverse_phi_chain_driver");
        let disc = add_param(&mut m, driver, 0);

        let mut leaves = Vec::with_capacity(n);
        let mut gets = Vec::with_capacity(n);
        for i in 0..n {
            let lf = add_func_named(&mut m, &format!("rev_phi_leaf_{i}"));
            let lb = entry_of(&m, lf);
            let gv = emit(
                &mut m,
                lb,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            emit_void(&mut m, lb, Op::Return { value: None });
            leaves.push(lf);
            gets.push(inst_of(&m, gv));
        }

        let b_entry = entry_of(&m, driver);
        let env_val = emit(
            &mut m,
            b_entry,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let init_v = load_number(&mut m, b_entry, 77.0);
        let put_iid = emit_void(
            &mut m,
            b_entry,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: init_v,
                kind: LexEnvKind::Plain,
            },
        );

        // Seed `f_0..f_{511}` strictly in ascending order `0..512` inside `b_entry`.
        let mut f_vals = Vec::with_capacity(n);
        for &lf in &leaves {
            let fv = emit(
                &mut m,
                b_entry,
                Op::DefineFunc {
                    body: lf,
                    env: EnvBase::Current,
                    length: 0,
                    captures: Vec::new(),
                },
            );
            f_vals.push(fv);
        }

        // Build reverse `Phi` chain `p_0 = phi(f_0, p_1), ..., p_{510} = phi(f_{510}, f_{511})`.
        let mut arm_blocks = Vec::with_capacity(n);
        let mut cases = Vec::with_capacity(n - 1);
        for i in 0..n {
            let b_arm = add_block(&mut m, driver);
            arm_blocks.push(b_arm);
            if i > 0 {
                let cid = m.consts.push(erek_ir::Const::Int32(i as u32));
                cases.push(erek_ir::op::SwitchCase {
                    value: cid,
                    target: b_arm,
                });
            }
            link(&mut m, b_entry, b_arm);
        }
        emit_void(
            &mut m,
            b_entry,
            Op::Switch(Box::new(erek_ir::op::SwitchData {
                discriminant: disc,
                cases,
                default_dest: arm_blocks[0],
            })),
        );

        let mut join_blocks = vec![BlockId::new(0); n - 1];
        for slot in join_blocks.iter_mut().rev() {
            *slot = add_block(&mut m, driver);
        }

        // `p_{510} = phi(f_{510}, f_{511})`
        let last_i = n - 2;
        emit_void(
            &mut m,
            arm_blocks[last_i],
            Op::Branch {
                dest: join_blocks[last_i],
            },
        );
        link(&mut m, arm_blocks[last_i], join_blocks[last_i]);
        emit_void(
            &mut m,
            arm_blocks[last_i + 1],
            Op::Branch {
                dest: join_blocks[last_i],
            },
        );
        link(&mut m, arm_blocks[last_i + 1], join_blocks[last_i]);
        let mut next_p = emit(
            &mut m,
            join_blocks[last_i],
            Op::Phi {
                entries: vec![
                    PhiInput {
                        edge: Edge {
                            from: arm_blocks[last_i],
                            kind: EdgeKind::Normal,
                        },
                        value: f_vals[last_i],
                    },
                    PhiInput {
                        edge: Edge {
                            from: arm_blocks[last_i + 1],
                            kind: EdgeKind::Normal,
                        },
                        value: f_vals[last_i + 1],
                    },
                ],
            },
        );

        // `p_i = phi(f_i, p_{i+1})` for `i = 509` down to `0`.
        for i in (0..last_i).rev() {
            emit_void(
                &mut m,
                arm_blocks[i],
                Op::Branch {
                    dest: join_blocks[i],
                },
            );
            link(&mut m, arm_blocks[i], join_blocks[i]);
            emit_void(
                &mut m,
                join_blocks[i + 1],
                Op::Branch {
                    dest: join_blocks[i],
                },
            );
            link(&mut m, join_blocks[i + 1], join_blocks[i]);
            next_p = emit(
                &mut m,
                join_blocks[i],
                Op::Phi {
                    entries: vec![
                        PhiInput {
                            edge: Edge {
                                from: arm_blocks[i],
                                kind: EdgeKind::Normal,
                            },
                            value: f_vals[i],
                        },
                        PhiInput {
                            edge: Edge {
                                from: join_blocks[i + 1],
                                kind: EdgeKind::Normal,
                            },
                            value: next_p,
                        },
                    ],
                },
            );
        }

        // Only `p_0` (`next_p`) is passed to `AllocClosure`, proving all `512`
        // closures reached `p_0` across the `511`-hop reverse `Phi` chain!
        let _ = emit(&mut m, join_blocks[0], Op::AllocClosure { func: next_p });
        emit_void(&mut m, join_blocks[0], Op::Return { value: None });

        let (idx, stats) = StaticLexEnvIndex::build_with_stats(&m);
        assert!(
            stats.func_trie_nodes < 4_096,
            "expected O(N log N) func_dag trie nodes < 4,096 on 512-closure reverse Phi chain, got {}",
            stats.func_trie_nodes
        );

        let exp_site = [inst_of(&m, env_val)];
        let exp_eids = idx.env_ids_at(put_iid);
        assert_eq!(exp_eids.len(), 1);
        for (i, &giid) in gets.iter().enumerate() {
            assert_eq!(
                idx.explicit_sites_at(giid),
                &exp_site,
                "leaf {i} failed to resolve explicit NewLexEnv site via p_0"
            );
            assert_eq!(
                idx.env_ids_at(giid),
                exp_eids,
                "leaf {i} failed to resolve env_ids via p_0"
            );
        }
    }
}
