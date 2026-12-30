//! Module, global, lexical, property, and heap-site reader/writer cones for [`TaintProblem`].

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;

use erek_analysis::callgraph::{
    ClosedDispatchBudget, ClosedDispatchIndex, ClosedDispatchStatus,
    DEFAULT_CLOSED_DISPATCH_STEP_BUDGET,
};
use erek_analysis::dataflow::heap::{AllocSiteSet, FieldKey, is_keyed_alloc};
use erek_analysis::dataflow::ifds::CallGraphOracle;
use erek_analysis::execution::{CancelToken, ExecutionError};
use erek_ir::collections::{DetHashMap, DetHashSet};
use erek_ir::op::{EtsAsyncKind, SuperKey};
use erek_ir::{CallKind, ClassId, FuncId, InstId, Op, Sym, ValueDef, ValueId};

use crate::names::{
    CallSiteView, canonical_static_field_slot, resolve_namespace_classes_cached,
    resolve_static_field_sym,
};
use crate::oracle::Oracle;
use crate::reactive::{
    CONTEXT_ANY_SYM, ChannelDomain, channel_any_sym, channel_domain_of_sym, is_context_sym,
    is_domain_sym, is_exact_channel_sym, is_storage_channel_sym,
};

use super::escape::LocalSiteEscape;
use super::indexes::{
    collect_class_static_method_sites, is_any_index_compatible_prop_str, is_global_object,
    is_plain_shallow_src, propagate_shallow_copy_store_edges,
};
use super::lex_env::DYN_GLOBAL_ANY_SYM;
use super::{FuncBitSet, InteropPropAccess, ParamBinding, SiteClass, TaintProblem, param_binding};

pub(super) use super::cones_prop::PropTouchIndex;

pub(super) struct GlobalReaderIndex {
    pub(super) by_sym: HashMap<Sym, Vec<FuncId>>,
    pub(super) dyn_global_readers: Vec<FuncId>,
}

const BASE_CHAN_SLOTS: usize = ChannelDomain::MAX_DOMAINS + 1;
const WILDCARD_CONTEXT_SLOT: usize = ChannelDomain::MAX_DOMAINS;
pub(super) const WILDCARD_CHAN_SLOTS: usize = BASE_CHAN_SLOTS * 2;

#[inline]
fn wildcard_channel_slot(csym: Sym) -> Option<usize> {
    if csym == CONTEXT_ANY_SYM {
        Some(WILDCARD_CONTEXT_SLOT)
    } else if let Some(dom) = channel_domain_of_sym(csym)
        && csym == channel_any_sym(dom)
    {
        Some(dom.idx())
    } else {
        None
    }
}

#[inline]
fn exact_channel_dyn_slot(csym: Sym) -> Option<(usize, Option<ChannelDomain>)> {
    if let Some(dom) = channel_domain_of_sym(csym) {
        (csym != channel_any_sym(dom)).then_some((BASE_CHAN_SLOTS + dom.idx(), Some(dom)))
    } else if is_context_sym(csym) && csym != CONTEXT_ANY_SYM {
        Some((BASE_CHAN_SLOTS + WILDCARD_CONTEXT_SLOT, None))
    } else {
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ConeNode {
    Empty,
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

enum ConeUnionFrame {
    OneChild {
        pair: (u32, u32),
        prefix: u32,
        branching_bit: u32,
        is_left: bool,
        fixed_sibling: u32,
    },
    TwoChildNeedRight {
        pair: (u32, u32),
        prefix: u32,
        branching_bit: u32,
        r0: u32,
        r1: u32,
    },
    TwoChildAssemble {
        pair: (u32, u32),
        prefix: u32,
        branching_bit: u32,
        new_left: u32,
    },
}

enum ConeUnionStep {
    Done(u32),
    OneChild {
        pair: (u32, u32),
        prefix: u32,
        branching_bit: u32,
        is_left: bool,
        fixed_sibling: u32,
        sub: (u32, u32),
    },
    TwoChildren {
        pair: (u32, u32),
        prefix: u32,
        branching_bit: u32,
        left: (u32, u32),
        right: (u32, u32),
    },
}

#[inline]
const fn cone_highest_diff_bit(p: u32, q: u32) -> u32 {
    let diff = p ^ q;
    1u32 << (31 - diff.leading_zeros())
}

#[inline]
const fn cone_mask_prefix(key: u32, branching_bit: u32) -> u32 {
    key & !(branching_bit | (branching_bit - 1))
}

#[inline]
const fn cone_matches_prefix(key: u32, prefix: u32, branching_bit: u32) -> bool {
    cone_mask_prefix(key, branching_bit) == prefix
}

#[inline]
const fn cone_canon_pair(a: u32, b: u32) -> (u32, u32) {
    if a <= b { (a, b) } else { (b, a) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ConeLeafKey {
    word_idx: u32,
    mask: u64,
}

impl erek_ir::collections::DetKey for ConeLeafKey {}

/// Persistent hash-consed 64-bit-leaf binary Patricia bit-tree DAG over `FuncId`s
/// (`0` = empty set; `N20` deterministic, zero recursion).
pub(super) struct FuncConeDag {
    nodes: Vec<ConeNode>,
    leaf_intern: DetHashMap<ConeLeafKey, u32>,
    branch_intern: DetHashMap<(u32, u32, u32, u32), u32>,
    union_memo: DetHashMap<(u32, u32), u32>,
    work_stack: Vec<ConeUnionFrame>,
}

impl Default for FuncConeDag {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl FuncConeDag {
    #[inline]
    pub(super) fn new() -> Self {
        Self {
            nodes: vec![ConeNode::Empty],
            leaf_intern: DetHashMap::default(),
            branch_intern: DetHashMap::default(),
            union_memo: DetHashMap::default(),
            work_stack: Vec::new(),
        }
    }

    /// Number of non-empty hash-consed Patricia trie nodes stored in this DAG.
    #[inline]
    #[cfg(test)]
    pub(super) fn node_count(&self) -> usize {
        self.nodes.len().saturating_sub(1)
    }

    /// Release hash-consing and union memoization tables once DAG construction finishes.
    pub(super) fn drop_build_caches(&mut self) {
        self.leaf_intern = DetHashMap::default();
        self.branch_intern = DetHashMap::default();
        self.union_memo = DetHashMap::default();
        self.work_stack = Vec::new();
        self.nodes.shrink_to_fit();
    }

    #[inline]
    pub(super) fn intern_leaf(&mut self, chunk: u32, mask: u64) -> u32 {
        if mask == 0 {
            return 0;
        }
        let key = ConeLeafKey {
            word_idx: chunk,
            mask,
        };
        if let Some(&id) = self.leaf_intern.get(&key) {
            return id;
        }
        let id = self.nodes.len() as u32;
        self.nodes.push(ConeNode::Leaf { chunk, mask });
        self.leaf_intern.insert(key, id);
        id
    }

    #[inline]
    fn intern_branch(&mut self, prefix: u32, branching_bit: u32, left: u32, right: u32) -> u32 {
        if left == 0 {
            return right;
        }
        if right == 0 {
            return left;
        }
        let key = (prefix, branching_bit, left, right);
        if let Some(&id) = self.branch_intern.get(&key) {
            return id;
        }
        let id = self.nodes.len() as u32;
        self.nodes.push(ConeNode::Branch {
            prefix,
            branching_bit,
            left,
            right,
        });
        self.branch_intern.insert(key, id);
        id
    }

    #[inline]
    fn join(&mut self, p0: u32, t0: u32, p1: u32, t1: u32) -> u32 {
        let b_bit = cone_highest_diff_bit(p0, p1);
        let prefix = cone_mask_prefix(p0, b_bit);
        if (p0 & b_bit) == 0 {
            self.intern_branch(prefix, b_bit, t0, t1)
        } else {
            self.intern_branch(prefix, b_bit, t1, t0)
        }
    }

    fn step_union(&mut self, a: u32, b: u32) -> ConeUnionStep {
        if a == 0 {
            return ConeUnionStep::Done(b);
        }
        if b == 0 || a == b {
            return ConeUnionStep::Done(a);
        }
        let pair = cone_canon_pair(a, b);
        if let Some(&cached) = self.union_memo.get(&pair) {
            return ConeUnionStep::Done(cached);
        }
        let na = self.nodes[a as usize];
        let nb = self.nodes[b as usize];
        match (na, nb) {
            (ConeNode::Empty, _) => ConeUnionStep::Done(b),
            (_, ConeNode::Empty) => ConeUnionStep::Done(a),
            (
                ConeNode::Leaf {
                    chunk: c0,
                    mask: m0,
                },
                ConeNode::Leaf {
                    chunk: c1,
                    mask: m1,
                },
            ) => {
                let res = if c0 == c1 {
                    self.intern_leaf(c0, m0 | m1)
                } else {
                    self.join(c0, a, c1, b)
                };
                self.union_memo.insert(pair, res);
                ConeUnionStep::Done(res)
            }
            (
                ConeNode::Leaf { chunk, .. },
                ConeNode::Branch {
                    prefix,
                    branching_bit,
                    left,
                    right,
                },
            ) => {
                if !cone_matches_prefix(chunk, prefix, branching_bit) {
                    let res = self.join(chunk, a, prefix, b);
                    self.union_memo.insert(pair, res);
                    ConeUnionStep::Done(res)
                } else if (chunk & branching_bit) == 0 {
                    ConeUnionStep::OneChild {
                        pair,
                        prefix,
                        branching_bit,
                        is_left: true,
                        fixed_sibling: right,
                        sub: (a, left),
                    }
                } else {
                    ConeUnionStep::OneChild {
                        pair,
                        prefix,
                        branching_bit,
                        is_left: false,
                        fixed_sibling: left,
                        sub: (a, right),
                    }
                }
            }
            (
                ConeNode::Branch {
                    prefix,
                    branching_bit,
                    left,
                    right,
                },
                ConeNode::Leaf { chunk, .. },
            ) => {
                if !cone_matches_prefix(chunk, prefix, branching_bit) {
                    let res = self.join(prefix, a, chunk, b);
                    self.union_memo.insert(pair, res);
                    ConeUnionStep::Done(res)
                } else if (chunk & branching_bit) == 0 {
                    ConeUnionStep::OneChild {
                        pair,
                        prefix,
                        branching_bit,
                        is_left: true,
                        fixed_sibling: right,
                        sub: (left, b),
                    }
                } else {
                    ConeUnionStep::OneChild {
                        pair,
                        prefix,
                        branching_bit,
                        is_left: false,
                        fixed_sibling: left,
                        sub: (right, b),
                    }
                }
            }
            (
                ConeNode::Branch {
                    prefix: p0,
                    branching_bit: b0,
                    left: l0,
                    right: r0,
                },
                ConeNode::Branch {
                    prefix: p1,
                    branching_bit: b1,
                    left: l1,
                    right: r1,
                },
            ) => {
                if b0 == b1 && p0 == p1 {
                    ConeUnionStep::TwoChildren {
                        pair,
                        prefix: p0,
                        branching_bit: b0,
                        left: (l0, l1),
                        right: (r0, r1),
                    }
                } else if b0 > b1 && cone_matches_prefix(p1, p0, b0) {
                    if (p1 & b0) == 0 {
                        ConeUnionStep::OneChild {
                            pair,
                            prefix: p0,
                            branching_bit: b0,
                            is_left: true,
                            fixed_sibling: r0,
                            sub: (l0, b),
                        }
                    } else {
                        ConeUnionStep::OneChild {
                            pair,
                            prefix: p0,
                            branching_bit: b0,
                            is_left: false,
                            fixed_sibling: l0,
                            sub: (r0, b),
                        }
                    }
                } else if b1 > b0 && cone_matches_prefix(p0, p1, b1) {
                    if (p0 & b1) == 0 {
                        ConeUnionStep::OneChild {
                            pair,
                            prefix: p1,
                            branching_bit: b1,
                            is_left: true,
                            fixed_sibling: r1,
                            sub: (a, l1),
                        }
                    } else {
                        ConeUnionStep::OneChild {
                            pair,
                            prefix: p1,
                            branching_bit: b1,
                            is_left: false,
                            fixed_sibling: l1,
                            sub: (a, r1),
                        }
                    }
                } else {
                    let res = self.join(p0, a, p1, b);
                    self.union_memo.insert(pair, res);
                    ConeUnionStep::Done(res)
                }
            }
        }
    }

    /// Memoized iterative Patricia trie union (`0` recursion).
    pub(super) fn union(&mut self, a: u32, b: u32) -> u32 {
        self.work_stack.clear();
        let mut cur_pair = Some((a, b));
        let mut last_res = 0u32;
        loop {
            if let Some((x, y)) = cur_pair.take() {
                match self.step_union(x, y) {
                    ConeUnionStep::Done(res) => {
                        last_res = res;
                    }
                    ConeUnionStep::OneChild {
                        pair,
                        prefix,
                        branching_bit,
                        is_left,
                        fixed_sibling,
                        sub,
                    } => {
                        self.work_stack.push(ConeUnionFrame::OneChild {
                            pair,
                            prefix,
                            branching_bit,
                            is_left,
                            fixed_sibling,
                        });
                        cur_pair = Some(sub);
                        continue;
                    }
                    ConeUnionStep::TwoChildren {
                        pair,
                        prefix,
                        branching_bit,
                        left,
                        right,
                    } => {
                        self.work_stack.push(ConeUnionFrame::TwoChildNeedRight {
                            pair,
                            prefix,
                            branching_bit,
                            r0: right.0,
                            r1: right.1,
                        });
                        cur_pair = Some(left);
                        continue;
                    }
                }
            }

            let Some(frame) = self.work_stack.pop() else {
                return last_res;
            };
            match frame {
                ConeUnionFrame::OneChild {
                    pair,
                    prefix,
                    branching_bit,
                    is_left,
                    fixed_sibling,
                } => {
                    let res = if is_left {
                        self.intern_branch(prefix, branching_bit, last_res, fixed_sibling)
                    } else {
                        self.intern_branch(prefix, branching_bit, fixed_sibling, last_res)
                    };
                    self.union_memo.insert(pair, res);
                    last_res = res;
                }
                ConeUnionFrame::TwoChildNeedRight {
                    pair,
                    prefix,
                    branching_bit,
                    r0,
                    r1,
                } => {
                    self.work_stack.push(ConeUnionFrame::TwoChildAssemble {
                        pair,
                        prefix,
                        branching_bit,
                        new_left: last_res,
                    });
                    cur_pair = Some((r0, r1));
                }
                ConeUnionFrame::TwoChildAssemble {
                    pair,
                    prefix,
                    branching_bit,
                    new_left,
                } => {
                    let res = self.intern_branch(prefix, branching_bit, new_left, last_res);
                    self.union_memo.insert(pair, res);
                    last_res = res;
                }
            }
        }
    }

    /// Balanced pairwise tournament union over `roots` (`0` recursion).
    pub(super) fn union_many(&mut self, roots: &[u32], scratch: &mut Vec<u32>) -> u32 {
        scratch.clear();
        for &r in roots {
            if r != 0 {
                scratch.push(r);
            }
        }
        if scratch.is_empty() {
            return 0;
        }
        scratch.sort_unstable();
        scratch.dedup();
        while scratch.len() > 1 {
            let n = scratch.len();
            let mut out_idx = 0usize;
            let mut i = 0usize;
            while i + 1 < n {
                let u = self.union(scratch[i], scratch[i + 1]);
                scratch[out_idx] = u;
                out_idx += 1;
                i += 2;
            }
            if i < n {
                scratch[out_idx] = scratch[i];
                out_idx += 1;
            }
            scratch.truncate(out_idx);
        }
        scratch[0]
    }

    /// Test membership of `fid` in `root` in `O(log(n_funcs / 64))` (`0` allocation, `0` recursion).
    #[inline]
    pub(super) fn contains(&self, root: u32, fid: FuncId) -> bool {
        if root == 0 {
            return false;
        }
        let chunk = fid.raw() >> 6;
        let bit = fid.raw() & 63;
        let mut cur = root;
        loop {
            match self.nodes.get(cur as usize).copied() {
                None | Some(ConeNode::Empty) => return false,
                Some(ConeNode::Leaf {
                    chunk: leaf_chunk,
                    mask,
                }) => return leaf_chunk == chunk && ((mask >> bit) & 1) != 0,
                Some(ConeNode::Branch {
                    prefix,
                    branching_bit,
                    left,
                    right,
                }) => {
                    if !cone_matches_prefix(chunk, prefix, branching_bit) {
                        return false;
                    }
                    cur = if (chunk & branching_bit) == 0 {
                        left
                    } else {
                        right
                    };
                }
            }
        }
    }

    /// Single-root zero-allocation iterative walk setting all bits of `root` in `dst`.
    pub(super) fn or_into_bitset(&self, root: u32, dst: &mut FuncBitSet) {
        if root == 0 {
            return;
        }
        let mut inline_stack = [0u32; 40];
        let mut sp = 1usize;
        inline_stack[0] = root;
        let mut spill: Vec<u32> = Vec::new();
        loop {
            let cur = if let Some(v) = spill.pop() {
                v
            } else if sp > 0 {
                sp -= 1;
                inline_stack[sp]
            } else {
                break;
            };
            match self.nodes.get(cur as usize).copied() {
                None | Some(ConeNode::Empty) => {}
                Some(ConeNode::Leaf { chunk, mask }) => {
                    let base = (chunk as usize) * 64;
                    let mut w = mask;
                    while w != 0 {
                        let tz = w.trailing_zeros() as usize;
                        let _ = dst.set(base + tz);
                        w &= w - 1;
                    }
                }
                Some(ConeNode::Branch { left, right, .. }) => {
                    if spill.is_empty() && sp + 2 <= inline_stack.len() {
                        inline_stack[sp] = right;
                        inline_stack[sp + 1] = left;
                        sp += 2;
                    } else {
                        spill.push(right);
                        spill.push(left);
                    }
                }
            }
        }
    }

    /// Multi-root iterative union into `dst`, deduplicating shared DAG nodes across `roots`.
    pub(super) fn or_roots_into_bitset(&self, roots: &[u32], dst: &mut FuncBitSet) {
        match roots {
            [] => {}
            [r] => self.or_into_bitset(*r, dst),
            _ => {
                let mut visited: DetHashSet<u32> = DetHashSet::default();
                let mut stack: Vec<u32> = Vec::with_capacity(roots.len() + 16);
                for &r in roots.iter().rev() {
                    if r != 0 && visited.insert(r) {
                        stack.push(r);
                    }
                }
                while let Some(cur) = stack.pop() {
                    match self.nodes.get(cur as usize).copied() {
                        None | Some(ConeNode::Empty) => {}
                        Some(ConeNode::Leaf { chunk, mask }) => {
                            let base = (chunk as usize) * 64;
                            let mut w = mask;
                            while w != 0 {
                                let tz = w.trailing_zeros() as usize;
                                let _ = dst.set(base + tz);
                                w &= w - 1;
                            }
                        }
                        Some(ConeNode::Branch { left, right, .. }) => {
                            if visited.insert(right) {
                                stack.push(right);
                            }
                            if visited.insert(left) {
                                stack.push(left);
                            }
                        }
                    }
                }
            }
        }
    }

    #[inline]
    fn intersects_single_bitset(&self, root: u32, target: &FuncBitSet) -> bool {
        if root == 0 {
            return false;
        }
        let mut inline_stack = [0u32; 40];
        let mut sp = 1usize;
        inline_stack[0] = root;
        let mut spill: Vec<u32> = Vec::new();
        loop {
            let cur = if let Some(v) = spill.pop() {
                v
            } else if sp > 0 {
                sp -= 1;
                inline_stack[sp]
            } else {
                return false;
            };
            match self.nodes.get(cur as usize).copied() {
                None | Some(ConeNode::Empty) => {}
                Some(ConeNode::Leaf { chunk, mask }) => {
                    let base = (chunk as usize) * 64;
                    let mut w = mask;
                    while w != 0 {
                        let tz = w.trailing_zeros() as usize;
                        if target.get(base + tz) {
                            return true;
                        }
                        w &= w - 1;
                    }
                }
                Some(ConeNode::Branch { left, right, .. }) => {
                    if spill.is_empty() && sp + 2 <= inline_stack.len() {
                        inline_stack[sp] = right;
                        inline_stack[sp + 1] = left;
                        sp += 2;
                    } else {
                        spill.push(right);
                        spill.push(left);
                    }
                }
            }
        }
    }

    /// Whether any `FuncId` in `roots` is set in `target`, deduplicating shared DAG nodes.
    pub(super) fn intersects_roots_bitset(&self, roots: &[u32], target: &FuncBitSet) -> bool {
        if roots.is_empty() || target.is_empty() {
            return false;
        }
        if let [r] = roots {
            return self.intersects_single_bitset(*r, target);
        }
        let mut visited: DetHashSet<u32> = DetHashSet::default();
        let mut stack: Vec<u32> = Vec::with_capacity(roots.len() + 16);
        for &r in roots.iter().rev() {
            if r != 0 && visited.insert(r) {
                stack.push(r);
            }
        }
        while let Some(cur) = stack.pop() {
            match self.nodes.get(cur as usize).copied() {
                None | Some(ConeNode::Empty) => {}
                Some(ConeNode::Leaf { chunk, mask }) => {
                    let base = (chunk as usize) * 64;
                    let mut w = mask;
                    while w != 0 {
                        let tz = w.trailing_zeros() as usize;
                        if target.get(base + tz) {
                            return true;
                        }
                        w &= w - 1;
                    }
                }
                Some(ConeNode::Branch { left, right, .. }) => {
                    if visited.insert(right) {
                        stack.push(right);
                    }
                    if visited.insert(left) {
                        stack.push(left);
                    }
                }
            }
        }
        false
    }

    /// Invoke `f(fi)` for every bit in `(⋃ roots) ∩ mask`, deduplicating shared DAG nodes.
    pub(super) fn for_each_roots_in_bitset(
        &self,
        roots: &[u32],
        mask: &FuncBitSet,
        mut f: impl FnMut(usize),
    ) {
        if roots.is_empty() || mask.is_empty() {
            return;
        }
        if let [root] = *roots {
            if root == 0 {
                return;
            }
            let mut inline_stack = [0u32; 40];
            let mut sp = 1usize;
            inline_stack[0] = root;
            let mut spill: Vec<u32> = Vec::new();
            loop {
                let cur = if let Some(v) = spill.pop() {
                    v
                } else if sp > 0 {
                    sp -= 1;
                    inline_stack[sp]
                } else {
                    break;
                };
                match self.nodes.get(cur as usize).copied() {
                    None | Some(ConeNode::Empty) => {}
                    Some(ConeNode::Leaf {
                        chunk,
                        mask: leaf_mask,
                    }) => {
                        let base = (chunk as usize) * 64;
                        let mut w = leaf_mask;
                        while w != 0 {
                            let tz = w.trailing_zeros() as usize;
                            let fi = base + tz;
                            if mask.get(fi) {
                                f(fi);
                            }
                            w &= w - 1;
                        }
                    }
                    Some(ConeNode::Branch { left, right, .. }) => {
                        if spill.is_empty() && sp + 2 <= inline_stack.len() {
                            inline_stack[sp] = right;
                            inline_stack[sp + 1] = left;
                            sp += 2;
                        } else {
                            spill.push(right);
                            spill.push(left);
                        }
                    }
                }
            }
            return;
        }

        let mut visited: DetHashSet<u32> = DetHashSet::default();
        let mut stack: Vec<u32> = Vec::with_capacity(roots.len() + 16);
        for &r in roots.iter().rev() {
            if r != 0 && visited.insert(r) {
                stack.push(r);
            }
        }
        while let Some(cur) = stack.pop() {
            match self.nodes.get(cur as usize).copied() {
                None | Some(ConeNode::Empty) => {}
                Some(ConeNode::Leaf {
                    chunk,
                    mask: leaf_mask,
                }) => {
                    let base = (chunk as usize) * 64;
                    let mut w = leaf_mask;
                    while w != 0 {
                        let tz = w.trailing_zeros() as usize;
                        let fi = base + tz;
                        if mask.get(fi) {
                            f(fi);
                        }
                        w &= w - 1;
                    }
                }
                Some(ConeNode::Branch { left, right, .. }) => {
                    if visited.insert(right) {
                        stack.push(right);
                    }
                    if visited.insert(left) {
                        stack.push(left);
                    }
                }
            }
        }
    }
}

pub(super) struct ChannelReaderGroup {
    pub(super) readers: Box<[FuncId]>,
    pub(super) caller_cone_trie: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ChanGroupList {
    Inline { len: u8, ids: [u32; 3] },
    Heap(Vec<u32>),
}

impl Default for ChanGroupList {
    #[inline]
    fn default() -> Self {
        Self::Inline {
            len: 0,
            ids: [0; 3],
        }
    }
}

impl ChanGroupList {
    #[inline]
    pub(super) fn as_slice(&self) -> &[u32] {
        match self {
            Self::Inline { len, ids } => &ids[..(*len as usize)],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.as_slice().len()
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(super) fn insert(&mut self, gid: u32) -> bool {
        let pos = match self.as_slice().binary_search(&gid) {
            Ok(_) => return false,
            Err(pos) => pos,
        };
        match self {
            Self::Inline { len, ids } => {
                let n = *len as usize;
                if n < 3 {
                    ids.copy_within(pos..n, pos + 1);
                    ids[pos] = gid;
                    *len = (n + 1) as u8;
                } else {
                    let mut v = Vec::with_capacity(4);
                    v.extend_from_slice(&ids[..pos]);
                    v.push(gid);
                    v.extend_from_slice(&ids[pos..3]);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.insert(pos, gid),
        }
        true
    }

    pub(super) fn merge_sorted(&mut self, other: &[u32]) -> bool {
        if other.is_empty() {
            return false;
        }
        if self.is_empty() {
            if other.len() <= 3 {
                let mut ids = [0u32; 3];
                ids[..other.len()].copy_from_slice(other);
                *self = Self::Inline {
                    len: other.len() as u8,
                    ids,
                };
            } else {
                *self = Self::Heap(other.to_vec());
            }
            return true;
        }
        if other.len() <= 3 {
            let mut changed = false;
            for &g in other {
                changed |= self.insert(g);
            }
            return changed;
        }
        let cur = self.as_slice();
        if other.iter().all(|g| cur.binary_search(g).is_ok()) {
            return false;
        }
        let mut merged = Vec::with_capacity(cur.len() + other.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < cur.len() && j < other.len() {
            match cur[i].cmp(&other[j]) {
                std::cmp::Ordering::Less => {
                    merged.push(cur[i]);
                    i += 1;
                }
                std::cmp::Ordering::Greater => {
                    merged.push(other[j]);
                    j += 1;
                }
                std::cmp::Ordering::Equal => {
                    merged.push(cur[i]);
                    i += 1;
                    j += 1;
                }
            }
        }
        if i < cur.len() {
            merged.extend_from_slice(&cur[i..]);
        }
        if j < other.len() {
            merged.extend_from_slice(&other[j..]);
        }
        *self = Self::Heap(merged);
        true
    }
}

pub(super) struct HeapSiteIndex {
    pub(super) by_site: HashMap<InstId, Vec<FuncId>>,
    pub(super) sink_or_sum_by_site: HashMap<InstId, Vec<FuncId>>,
    pub(super) cone_dag: FuncConeDag,
    pub(super) chan_groups: Box<[ChannelReaderGroup]>,
    pub(super) site_chan_groups: DetHashMap<InstId, ChanGroupList>,
    pub(super) site_sink_or_sum_chan_groups: DetHashMap<InstId, ChanGroupList>,
    /// Public container edges plus closure `[[Environment]]` capture edges for
    /// cross-phase lifecycle harness reachability (`HarnessHeapEscape`).
    pub(super) harness_store_edges: HashMap<InstId, Vec<InstId>>,
    pub(super) summary_elem_edges: HashMap<InstId, Box<[InstId]>>,
    pub(super) summary_elem_reach_memo: RefCell<HashMap<InstId, AllocSiteSet>>,
    pub(super) class_def_sites: HashMap<ClassId, Vec<InstId>>,
    pub(super) unknown_deref_cone: FuncBitSet,
    pub(super) unknown_index_deref_cone: FuncBitSet,
    pub(super) imprecise_lex_cone: FuncBitSet,
    pub(super) escaped_sites: HashSet<InstId>,
    pub(super) unknown_shallow_srcs: HashSet<InstId>,
    pub(super) shallow_copy_fwd: HashMap<InstId, Box<[InstId]>>,
    pub(super) is_rung2_oracle: bool,
}

impl HeapSiteIndex {
    #[inline]
    pub(super) fn has_any_sink_or_sum_reader(&self, site: InstId) -> bool {
        self.sink_or_sum_by_site.contains_key(&site)
            || self
                .site_sink_or_sum_chan_groups
                .get(&site)
                .is_some_and(|g| !g.is_empty())
    }

    #[inline]
    fn group_list_cone_has(&self, list: Option<&ChanGroupList>, callee: FuncId) -> bool {
        let Some(groups) = list else {
            return false;
        };
        groups.as_slice().iter().any(|&gid| {
            self.chan_groups
                .get(gid as usize)
                .is_some_and(|grp| self.cone_dag.contains(grp.caller_cone_trie, callee))
        })
    }

    #[inline]
    fn group_list_cone_intersects(
        &self,
        list: Option<&ChanGroupList>,
        target: &FuncBitSet,
    ) -> bool {
        let Some(groups) = list else {
            return false;
        };
        let slice = groups.as_slice();
        if slice.is_empty() {
            return false;
        }
        if let [gid] = *slice {
            return self.chan_groups.get(gid as usize).is_some_and(|grp| {
                self.cone_dag
                    .intersects_roots_bitset(&[grp.caller_cone_trie], target)
            });
        }
        let mut roots: Vec<u32> = Vec::with_capacity(slice.len());
        for &gid in slice {
            if let Some(grp) = self.chan_groups.get(gid as usize)
                && grp.caller_cone_trie != 0
            {
                roots.push(grp.caller_cone_trie);
            }
        }
        self.cone_dag.intersects_roots_bitset(&roots, target)
    }

    #[inline]
    fn or_group_list_cones(&self, list: Option<&ChanGroupList>, dst: &mut FuncBitSet) {
        let Some(groups) = list else {
            return;
        };
        let slice = groups.as_slice();
        if slice.is_empty() {
            return;
        }
        if let [gid] = *slice {
            if let Some(grp) = self.chan_groups.get(gid as usize) {
                self.cone_dag.or_into_bitset(grp.caller_cone_trie, dst);
            }
            return;
        }
        let mut roots: Vec<u32> = Vec::with_capacity(slice.len());
        for &gid in slice {
            if let Some(grp) = self.chan_groups.get(gid as usize)
                && grp.caller_cone_trie != 0
            {
                roots.push(grp.caller_cone_trie);
            }
        }
        self.cone_dag.or_roots_into_bitset(&roots, dst);
    }

    #[inline]
    pub(super) fn site_chan_group_cone_has(&self, site: InstId, callee: FuncId) -> bool {
        self.group_list_cone_has(self.site_chan_groups.get(&site), callee)
    }

    #[inline]
    pub(super) fn site_sink_or_sum_chan_group_cone_has(
        &self,
        site: InstId,
        callee: FuncId,
    ) -> bool {
        self.group_list_cone_has(self.site_sink_or_sum_chan_groups.get(&site), callee)
    }

    #[inline]
    pub(super) fn site_chan_group_cone_intersects(
        &self,
        site: InstId,
        target: &FuncBitSet,
    ) -> bool {
        self.group_list_cone_intersects(self.site_chan_groups.get(&site), target)
    }

    #[inline]
    pub(super) fn site_sink_or_sum_chan_group_cone_intersects(
        &self,
        site: InstId,
        target: &FuncBitSet,
    ) -> bool {
        self.group_list_cone_intersects(self.site_sink_or_sum_chan_groups.get(&site), target)
    }

    #[inline]
    pub(super) fn or_site_chan_group_cones(&self, site: InstId, dst: &mut FuncBitSet) {
        self.or_group_list_cones(self.site_chan_groups.get(&site), dst);
    }

    #[inline]
    pub(super) fn or_site_sink_or_sum_chan_group_cones(&self, site: InstId, dst: &mut FuncBitSet) {
        self.or_group_list_cones(self.site_sink_or_sum_chan_groups.get(&site), dst);
    }

    #[inline]
    pub(super) fn compute_cone_chan_groups(
        &self,
        cone: &FuncBitSet,
        out: &mut erek_ir::collections::BitSet,
    ) {
        *out = erek_ir::collections::BitSet::new(self.chan_groups.len());
        for (gid, grp) in self.chan_groups.iter().enumerate() {
            if grp.readers.iter().any(|f| cone.get(f.index())) {
                out.set(gid);
            }
        }
    }

    #[inline]
    pub(super) fn site_chan_groups_intersect(
        &self,
        site: InstId,
        active_groups: &erek_ir::collections::BitSet,
    ) -> bool {
        self.site_chan_groups.get(&site).is_some_and(|g| {
            g.as_slice()
                .iter()
                .any(|&gid| active_groups.contains(gid as usize))
        })
    }

    #[inline]
    pub(super) fn site_sink_or_sum_chan_groups_intersect(
        &self,
        site: InstId,
        active_groups: &erek_ir::collections::BitSet,
    ) -> bool {
        self.site_sink_or_sum_chan_groups
            .get(&site)
            .is_some_and(|g| {
                g.as_slice()
                    .iter()
                    .any(|&gid| active_groups.contains(gid as usize))
            })
    }
}

impl<'m> TaintProblem<'m> {
    #[inline]
    pub(super) fn is_harness_call(&self, call: InstId) -> bool {
        self.harness.calls.contains(&call)
    }

    pub(super) fn expand_backward_callers(
        &self,
        reach: &mut FuncBitSet,
        queue: &mut VecDeque<FuncId>,
    ) {
        let n_funcs = self.module.functions.len();
        while let Some(curr) = queue.pop_front() {
            for &call_iid in self.callgraph.callers_of(curr) {
                if let Some(inst) = self.module.inst(call_iid)
                    && let Some(caller_fid) = self.links.func_of_block(inst.block)
                    && caller_fid.index() < n_funcs
                    && Some(caller_fid) != self.harness.fid
                    && reach.set(caller_fid.index())
                {
                    queue.push_back(caller_fid);
                }
            }
            if let Some(gap_callers) = self.rev_gap_callers.get(&curr) {
                for &caller_fid in gap_callers {
                    if caller_fid.index() < n_funcs
                        && Some(caller_fid) != self.harness.fid
                        && reach.set(caller_fid.index())
                    {
                        queue.push_back(caller_fid);
                    }
                }
            }
            for (&req_iid, req_cals) in &self.require_module_edges {
                if req_cals.contains(&curr)
                    && let Some(inst) = self.module.inst(req_iid)
                    && let Some(caller_fid) = self.links.func_of_block(inst.block)
                    && caller_fid.index() < n_funcs
                    && Some(caller_fid) != self.harness.fid
                    && reach.set(caller_fid.index())
                {
                    queue.push_back(caller_fid);
                }
            }
        }
    }

    pub(super) fn can_callee_read_module_var(
        &self,
        src_cid: ClassId,
        src_slot: u32,
        callee: FuncId,
    ) -> bool {
        if let Some(reach) = self.module_var_readers.borrow().get(&(src_cid, src_slot)) {
            return reach.get(callee.index());
        }
        if self.module_slot_users.borrow().is_none() {
            let mut slot_to_funcs: HashMap<(ClassId, u32), Vec<FuncId>> = HashMap::new();
            let mut push_fn = |cid: ClassId, slot: u32, fid: FuncId| {
                let list = slot_to_funcs.entry((cid, slot)).or_default();
                if list.last() != Some(&fid) {
                    list.push(fid);
                }
            };
            for (fi, f) in self.module.functions.iter().enumerate() {
                let fid = FuncId::new(fi as u32);
                if Some(fid) == self.harness.fid || f.blocks.is_empty() {
                    continue;
                }
                for &b in &f.blocks {
                    let Some(bb) = self.module.block(b) else {
                        continue;
                    };
                    for &iid in &bb.insts {
                        let Some(inst) = self.module.inst(iid) else {
                            continue;
                        };
                        match &inst.op {
                            Op::LoadModuleVar { index, kind } => {
                                if kind.is_local() {
                                    push_fn(f.class_id, *index, fid);
                                } else if let Some(t) = self.links.external_load(f.class_id, *index)
                                {
                                    for sr in &t.slots {
                                        push_fn(sr.class_id, sr.slot, fid);
                                    }
                                }
                            }
                            Op::LoadStaticField { class, field } => {
                                if let Some((decl_cid, decl_slot)) = canonical_static_field_slot(
                                    self.module,
                                    &self.links,
                                    *class,
                                    *field,
                                ) {
                                    push_fn(decl_cid, decl_slot, fid);
                                }
                            }
                            Op::LoadProp { object, name } => {
                                for &ns_cid in resolve_namespace_classes_cached(
                                    self.module,
                                    &self.links,
                                    Some(&self.prop_stores),
                                    fid,
                                    *object,
                                )
                                .iter()
                                {
                                    if let Some(slots) = self
                                        .links
                                        .namespace_exports(ns_cid)
                                        .and_then(|m| m.get(name))
                                    {
                                        for sr in slots {
                                            push_fn(sr.class_id, sr.slot, fid);
                                        }
                                    }
                                }
                            }
                            Op::RequireModule { .. } => {
                                if let Some(info) = self.require_module_info_at(iid) {
                                    for target_cid in info.owner_classes {
                                        if let Some(ns_map) =
                                            self.links.namespace_exports(target_cid)
                                            && !ns_map.is_empty()
                                        {
                                            for slots in ns_map.values() {
                                                for sr in slots {
                                                    push_fn(sr.class_id, sr.slot, fid);
                                                }
                                            }
                                        } else if let Some(cls) = self.module.class(target_cid) {
                                            for &mfid in &cls.methods {
                                                if let Some(mfd) = self.module.func(mfid) {
                                                    for &mb in &mfd.blocks {
                                                        if let Some(mbb) = self.module.block(mb) {
                                                            for &miid in &mbb.insts {
                                                                if let Some(Op::StoreModuleVar {
                                                                    index,
                                                                    ..
                                                                }) = self
                                                                    .module
                                                                    .inst(miid)
                                                                    .map(|i| &i.op)
                                                                {
                                                                    push_fn(
                                                                        target_cid, *index, fid,
                                                                    );
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            *self.module_slot_users.borrow_mut() = Some(slot_to_funcs);
        }

        let n_funcs = self.module.functions.len();
        let mut reach = FuncBitSet::new(n_funcs);
        let mut fn_queue = VecDeque::new();
        {
            let users_borrow = self.module_slot_users.borrow();
            if let Some(funcs) = users_borrow
                .as_ref()
                .and_then(|m| m.get(&(src_cid, src_slot)))
            {
                for &fid in funcs {
                    if fid.index() < n_funcs && reach.set(fid.index()) {
                        fn_queue.push_back(fid);
                    }
                }
            }
        }
        self.expand_backward_callers(&mut reach, &mut fn_queue);
        let ans = reach.get(callee.index());
        self.module_var_readers
            .borrow_mut()
            .insert((src_cid, src_slot), reach);
        ans
    }

    pub(super) fn ensure_global_reader_index(&self) {
        if self.global_reader_index.borrow().is_some() {
            return;
        }
        let mut by_sym: HashMap<Sym, Vec<FuncId>> = HashMap::new();
        let mut dyn_global_readers: Vec<FuncId> = Vec::new();
        let push_sym_fn = |map: &mut HashMap<Sym, Vec<FuncId>>, sym: Sym, fid: FuncId| {
            let list = map.entry(sym).or_default();
            if list.last() != Some(&fid) {
                list.push(fid);
            }
        };
        for (fi, f) in self.module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == self.harness.fid || f.blocks.is_empty() || !self.active_funcs.get(fi) {
                continue;
            }
            let mut has_dyn = false;
            for &b in &f.blocks {
                let Some(bb) = self.module.block(b) else {
                    continue;
                };
                for &iid in &bb.insts {
                    match self.module.inst(iid).map(|i| &i.op) {
                        Some(Op::TryGetGlobal { name, .. }) => {
                            push_sym_fn(&mut by_sym, *name, fid);
                        }
                        Some(Op::LoadProp { object, name })
                            if is_global_object(self.module, *object) =>
                        {
                            push_sym_fn(&mut by_sym, *name, fid);
                        }
                        Some(
                            Op::LoadPropDyn { object, .. }
                            | Op::LoadPropIdx { object, .. }
                            | Op::CopyDataProps { src: object, .. }
                            | Op::CreateObjectWithExcludedKeys { obj: object, .. },
                        ) if is_global_object(self.module, *object) => {
                            has_dyn = true;
                        }
                        _ => {}
                    }
                }
            }
            if has_dyn {
                dyn_global_readers.push(fid);
            }
        }
        for &(psym, rfid) in self.reactive.channel_global_readers() {
            if Some(rfid) != self.harness.fid {
                push_sym_fn(&mut by_sym, psym, rfid);
            }
        }
        *self.global_reader_index.borrow_mut() = Some(GlobalReaderIndex {
            by_sym,
            dyn_global_readers,
        });
    }

    pub(super) fn can_callee_read_global(&self, sym: Sym, callee: FuncId) -> bool {
        if let Some(reach) = self.global_readers.borrow().get(&sym) {
            return reach.get(callee.index());
        }
        self.ensure_global_reader_index();
        let n_funcs = self.module.functions.len();
        let mut reach = FuncBitSet::new(n_funcs);
        let mut fn_queue = VecDeque::new();
        {
            let idx_borrow = self.global_reader_index.borrow();
            if let Some(idx) = idx_borrow.as_ref() {
                if sym == DYN_GLOBAL_ANY_SYM {
                    for (&ksym, funcs) in &idx.by_sym {
                        if is_exact_channel_sym(ksym)
                            || is_context_sym(ksym)
                            || is_storage_channel_sym(ksym)
                        {
                            continue;
                        }
                        for &fid in funcs {
                            if fid.index() < n_funcs && reach.set(fid.index()) {
                                fn_queue.push_back(fid);
                            }
                        }
                    }
                } else if let Some(funcs) = idx.by_sym.get(&sym) {
                    for &fid in funcs {
                        if fid.index() < n_funcs && reach.set(fid.index()) {
                            fn_queue.push_back(fid);
                        }
                    }
                }
                if is_exact_channel_sym(sym) {
                    // Exact match via `idx.by_sym.get(&sym)` only; no wildcard or dynamic global readers.
                } else if is_context_sym(sym) {
                    for &fid in self.reactive.dynamic_context_reader_funcs() {
                        if Some(fid) != self.harness.fid
                            && fid.index() < n_funcs
                            && reach.set(fid.index())
                        {
                            fn_queue.push_back(fid);
                        }
                    }
                    if sym == CONTEXT_ANY_SYM {
                        for &(rsym, rfid) in self.reactive.channel_global_readers() {
                            if is_context_sym(rsym)
                                && Some(rfid) != self.harness.fid
                                && rfid.index() < n_funcs
                                && reach.set(rfid.index())
                            {
                                fn_queue.push_back(rfid);
                            }
                        }
                    }
                } else if let Some(dom) = channel_domain_of_sym(sym) {
                    for &fid in self.reactive.dynamic_reader_funcs(dom) {
                        if Some(fid) != self.harness.fid
                            && fid.index() < n_funcs
                            && reach.set(fid.index())
                        {
                            fn_queue.push_back(fid);
                        }
                    }
                    if sym == channel_any_sym(dom) {
                        for &(rsym, rfid) in self.reactive.channel_global_readers() {
                            if is_domain_sym(dom, rsym)
                                && Some(rfid) != self.harness.fid
                                && rfid.index() < n_funcs
                                && reach.set(rfid.index())
                            {
                                fn_queue.push_back(rfid);
                            }
                        }
                    }
                } else {
                    for &fid in &idx.dyn_global_readers {
                        if fid.index() < n_funcs && reach.set(fid.index()) {
                            fn_queue.push_back(fid);
                        }
                    }
                }
            }
        }
        self.expand_backward_callers(&mut reach, &mut fn_queue);
        let ans = reach.get(callee.index());
        self.global_readers.borrow_mut().insert(sym, reach);
        ans
    }

    pub(super) fn can_callee_read_lex_var(&self, callee: FuncId) -> bool {
        if let Some(reach) = self.lex_var_readers.borrow().as_ref() {
            return reach.get(callee.index());
        }
        let n_funcs = self.module.functions.len();
        let mut reach = FuncBitSet::new(n_funcs);
        let mut fn_queue = VecDeque::new();
        for (fi, f) in self.module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == self.harness.fid || f.blocks.is_empty() || !self.active_funcs.get(fi) {
                continue;
            }
            'scan_l: for &b in &f.blocks {
                let Some(bb) = self.module.block(b) else {
                    continue;
                };
                for &iid in &bb.insts {
                    if matches!(
                        self.module.inst(iid).map(|i| &i.op),
                        Some(Op::GetLexVar { .. })
                    ) {
                        let _ = reach.set(fi);
                        fn_queue.push_back(fid);
                        break 'scan_l;
                    }
                }
            }
        }
        self.expand_backward_callers(&mut reach, &mut fn_queue);
        let ans = reach.get(callee.index());
        *self.lex_var_readers.borrow_mut() = Some(reach);
        ans
    }

    pub(crate) fn call_has_body_callee(&self, call: InstId) -> bool {
        self.callgraph
            .callees_of_call_at(call)
            .iter()
            .chain(self.require_module_edges.get(&call).into_iter().flatten())
            .any(|c| {
                self.module
                    .func(*c)
                    .is_some_and(|fd| !fd.is_external && !fd.blocks.is_empty())
            })
    }

    fn try_build_closed_dispatch_inner(
        &self,
        cancel: Option<&CancelToken>,
    ) -> Result<ClosedDispatchIndex, ExecutionError> {
        let budget = ClosedDispatchBudget {
            max_steps: Some(DEFAULT_CLOSED_DISPATCH_STEP_BUDGET),
        };
        let oracle_ref = self.oracle.borrow();
        if let Some(facts) = self.facts() {
            let res = ClosedDispatchIndex::try_build_with_facts(
                self.module,
                facts,
                self.reactive_model.as_deref(),
                self.callgraph,
                &*oracle_ref,
                self.harness.fid,
                self.has_dyn_global_store,
                budget,
                cancel,
            );
            facts.evict_uses();
            return res;
        }
        if let Some(reactive_idx) = self.reactive_model.as_deref() {
            ClosedDispatchIndex::try_build_with_reactive(
                self.module,
                &self.links,
                &self.static_lex_env,
                &self.coroutine_idx,
                reactive_idx,
                self.callgraph,
                &*oracle_ref,
                self.harness.fid,
                self.has_dyn_global_store,
                budget,
                cancel,
            )
        } else {
            ClosedDispatchIndex::try_build(
                self.module,
                &self.links,
                &self.static_lex_env,
                &self.coroutine_idx,
                self.callgraph,
                &*oracle_ref,
                self.harness.fid,
                self.has_dyn_global_store,
                budget,
                cancel,
            )
        }
    }

    pub(crate) fn try_ensure_closed_dispatch(
        &self,
        cancel: Option<&CancelToken>,
    ) -> Result<(), ExecutionError> {
        if self.closed_dispatch.borrow().is_some() {
            if let Some(f) = self.facts() {
                f.evict_uses();
            }
            return crate::driver::check_cancel(cancel);
        }
        if let Some(cd) = self.oracle.borrow().closed_dispatch() {
            crate::driver::check_cancel(cancel)?;
            *self.closed_dispatch.borrow_mut() = Some(cd);
            if let Some(f) = self.facts() {
                f.evict_uses();
            }
            return Ok(());
        }
        let mut needs_closed_dispatch = false;
        for (idx, (call, edge)) in self.callgraph.sites().enumerate() {
            if ((idx + 1) & 1023) == 0 {
                crate::driver::check_cancel(cancel)?;
            }
            if edge.resolution_complete {
                continue;
            }
            let callees = self.callgraph.callees_of_call_at(call);
            if !callees.is_empty()
                && callees.iter().all(|&f| {
                    self.module
                        .func(f)
                        .is_some_and(|fd| !fd.is_external && !fd.blocks.is_empty())
                })
            {
                needs_closed_dispatch = true;
                break;
            }
        }
        if !needs_closed_dispatch {
            if let Some(f) = self.facts() {
                f.evict_uses();
            }
            return crate::driver::check_cancel(cancel);
        }
        let built = self.try_build_closed_dispatch_inner(cancel)?;
        *self.closed_dispatch.borrow_mut() = Some(Arc::new(built));
        if let Some(f) = self.facts() {
            f.evict_uses();
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn closed_dispatch_status(&self) -> ClosedDispatchStatus {
        if let Some(cd) = self.closed_dispatch.borrow().as_ref() {
            return cd.status();
        }
        if let Some(cd) = self.oracle.borrow().closed_dispatch() {
            return cd.status();
        }
        ClosedDispatchStatus::NotBuilt
    }

    pub(super) fn ensure_closed_dispatch(&self) {
        if self.closed_dispatch.borrow().is_some() {
            return;
        }
        if let Some(cd) = self.oracle.borrow().closed_dispatch() {
            *self.closed_dispatch.borrow_mut() = Some(cd);
            return;
        }
        let built = match self.try_build_closed_dispatch_inner(None) {
            Ok(idx) => idx,
            Err(_) => unreachable!("uncancelled ClosedDispatchIndex build cannot fail"),
        };
        *self.closed_dispatch.borrow_mut() = Some(Arc::new(built));
    }

    pub(super) fn call_resolution_incomplete(&self, call: InstId) -> bool {
        let Some(edge) = self.callgraph.edge_at(call) else {
            if let Some(Op::RequireModule { specifier }) = self.module.inst(call).map(|i| &i.op) {
                let const_spec = super::indexes::const_string_sym(self.module, *specifier)
                    .is_some()
                    || super::indexes::const_uint_specifier(self.module, *specifier).is_some();
                return !(const_spec && self.require_module_edges.contains_key(&call));
            }
            return true;
        };
        let callees = self.callgraph.callees_of_call_at(call);
        if callees.iter().any(|&f| {
            self.module
                .func(f)
                .is_none_or(|fd| fd.is_external || fd.blocks.is_empty())
        }) {
            return true;
        }
        if edge.resolution_complete {
            return false;
        }
        if callees.is_empty() || self.in_path_replay {
            return true;
        }
        self.ensure_closed_dispatch();
        !self
            .closed_dispatch
            .borrow()
            .as_ref()
            .is_some_and(|idx| idx.is_call_closed(call))
    }

    pub(super) fn ensure_heap_site_index(&self) {
        if self.heap_site_index.borrow().is_some() {
            return;
        }
        let n_funcs = self.module.functions.len();
        let is_rung2_oracle = matches!(*self.oracle.borrow(), Oracle::Rung2(..));
        let mut by_site: HashMap<InstId, Vec<FuncId>> = HashMap::new();
        let mut sink_or_sum_by_site: HashMap<InstId, Vec<FuncId>> = HashMap::new();
        let mut raw_summary_elem_edges: HashMap<InstId, Vec<InstId>> = HashMap::new();
        let mut unknown_deref_cone = FuncBitSet::new(n_funcs);
        let mut unk_queue = VecDeque::new();
        let mut unknown_index_deref_cone = FuncBitSet::new(n_funcs);
        let mut unk_idx_queue = VecDeque::new();
        let mut imprecise_lex_cone = FuncBitSet::new(n_funcs);
        let mut lex_queue = VecDeque::new();
        let mut escaped_sites: HashSet<InstId> = HashSet::new();
        let mut esc_queue: VecDeque<InstId> = VecDeque::new();
        let mut deferred_closed_unk: Vec<(FuncId, bool, AllocSiteSet)> = Vec::new();
        let mut store_edges: HashMap<InstId, Vec<InstId>> = HashMap::new();
        let mut env_capture_edges: HashMap<InstId, Vec<InstId>> = HashMap::new();
        let mut json_stringify_roots: Vec<InstId> = Vec::new();
        let (to_json_sites, object_proto_has_to_json) = if is_rung2_oracle {
            self.ensure_to_json_hazard_sites();
            self.to_json_hazard
                .borrow()
                .as_ref()
                .cloned()
                .unwrap_or_else(|| (HashSet::new(), false))
        } else {
            (HashSet::new(), false)
        };
        let mut class_def_sites: HashMap<ClassId, Vec<InstId>> = HashMap::new();
        let mut static_method_class_sites: HashMap<FuncId, Vec<InstId>> = HashMap::new();
        let mut unk_module_slots: HashSet<(ClassId, u32)> = HashSet::new();
        let mut val_used_meaningfully: Vec<bool> = Vec::new();
        let non_plain_data_sites = if is_rung2_oracle {
            self.collect_non_plain_data_sites()
        } else {
            HashSet::new()
        };
        let mut shallow_copy_edges: Vec<(InstId, InstId)> = Vec::new();
        let mut unknown_shallow_srcs: Vec<InstId> = Vec::new();
        if is_rung2_oracle {
            for (fi, f) in self.module.functions.iter().enumerate() {
                let fid = FuncId::new(fi as u32);
                let skip_unk = Some(fid) == self.harness.fid
                    || f.blocks.is_empty()
                    || !self.active_funcs.get(fi);
                for &b in &f.blocks {
                    let Some(bb) = self.module.block(b) else {
                        continue;
                    };
                    for &iid in &bb.insts {
                        let Some(inst) = self.module.inst(iid) else {
                            continue;
                        };
                        match &inst.op {
                            Op::DefineClass(_) | Op::DefineSendableClass(_) => {
                                class_def_sites.entry(f.class_id).or_default().push(iid);
                                collect_class_static_method_sites(
                                    self.module,
                                    &inst.op,
                                    iid,
                                    &mut static_method_class_sites,
                                );
                            }
                            Op::LoadModuleVar { index, kind } if !skip_unk => {
                                let is_unk = inst.result.is_none_or(|rv| {
                                    self.oracle.borrow().site_info_at(rv, iid).has_unknown
                                });
                                if is_unk {
                                    if kind.is_local() {
                                        unk_module_slots.insert((f.class_id, *index));
                                    } else if let Some(t) =
                                        self.links.external_load(f.class_id, *index)
                                    {
                                        for sr in &t.slots {
                                            unk_module_slots.insert((sr.class_id, sr.slot));
                                        }
                                    }
                                }
                            }
                            Op::LoadStaticField { class, field } if !skip_unk => {
                                let is_unk = inst.result.is_none_or(|rv| {
                                    self.oracle.borrow().site_info_at(rv, iid).has_unknown
                                });
                                if is_unk
                                    && let Some(slot) = canonical_static_field_slot(
                                        self.module,
                                        &self.links,
                                        *class,
                                        *field,
                                    )
                                {
                                    unk_module_slots.insert(slot);
                                }
                            }
                            Op::GetModuleNamespace { index } if !skip_unk => {
                                self.collect_unk_namespace_slots(
                                    f,
                                    f.class_id,
                                    inst.result,
                                    *index,
                                    &mut unk_module_slots,
                                );
                            }
                            _ => {}
                        }
                    }
                }
            }
            for list in static_method_class_sites.values_mut() {
                list.sort_unstable();
                list.dedup();
            }
            let mut direct_uses = vec![false; self.module.values.len()];
            for inst in &self.module.insts {
                if !matches!(
                    inst.op,
                    Op::Await { .. } | Op::AwaitUncaught { .. } | Op::SuspendGenerator { .. }
                ) {
                    inst.op.for_each_operand(|v| {
                        if let Some(slot) = direct_uses.get_mut(v.index()) {
                            *slot = true;
                        }
                    });
                }
            }
            for (&res_iid, awaited_vals) in self.coroutine_idx.await_resume_map() {
                if self.is_truly_unused_await_resume(res_iid) {
                    continue;
                }
                if self
                    .module
                    .inst(res_iid)
                    .and_then(|i| i.result)
                    .is_some_and(|rv| direct_uses.get(rv.index()).copied().unwrap_or(false))
                {
                    for &av in awaited_vals {
                        if let Some(slot) = direct_uses.get_mut(av.index()) {
                            *slot = true;
                        }
                    }
                }
            }
            val_used_meaningfully = direct_uses;
        }

        fn push_fn(by_site: &mut HashMap<InstId, Vec<FuncId>>, s: InstId, fid: FuncId) {
            let list = by_site.entry(s).or_default();
            if list.last() != Some(&fid) {
                list.push(fid);
            }
        }
        let mark_val_escaped =
            |v: ValueId, at: InstId, esc: &mut HashSet<InstId>, q: &mut VecDeque<InstId>| {
                if !is_rung2_oracle {
                    return;
                }
                let known = self.oracle.borrow().known_sites_at(v, at);
                for s in known.iter() {
                    if esc.insert(s) {
                        q.push_back(s);
                    }
                }
            };
        let record_container_write =
            |dst: ValueId,
             val: ValueId,
             at: InstId,
             by_site: &mut HashMap<InstId, Vec<FuncId>>,
             fid: FuncId,
             f_cid: ClassId,
             f_is_main: bool,
             this_param: Option<ValueId>,
             static_cls_sites: Option<&[InstId]>,
             esc: &mut HashSet<InstId>,
             q: &mut VecDeque<InstId>,
             edges: &mut HashMap<InstId, Vec<InstId>>| {
                let (dst_info, dst_known, val_known) = {
                    let oracle = self.oracle.borrow();
                    (
                        oracle.site_info_at(dst, at),
                        oracle.known_sites_at(dst, at),
                        oracle.known_sites_at(val, at),
                    )
                };
                for s in dst_info.sites.iter() {
                    push_fn(by_site, s, fid);
                }
                for s in dst_known.iter() {
                    push_fn(by_site, s, fid);
                }
                for s in val_known.iter() {
                    push_fn(by_site, s, fid);
                }
                if is_rung2_oracle {
                    if dst_info.has_unknown {
                        for s in val_known.iter() {
                            if esc.insert(s) {
                                q.push_back(s);
                            }
                        }
                    }
                    for cs in dst_known.iter() {
                        let list = edges.entry(cs).or_default();
                        for vs in val_known.iter() {
                            if list.last() != Some(&vs) {
                                list.push(vs);
                            }
                        }
                    }
                    if dst_known.is_empty() && !val_known.is_empty() {
                        let peeled_dst = crate::names::peel_movs_fast(self.module, dst);
                        let mut static_cls_roots: Vec<InstId> = Vec::new();
                        match self.module.value(peeled_dst).map(|v| v.def) {
                            Some(ValueDef::Inst(diid)) => {
                                match self.module.inst(diid).map(|i| &i.op) {
                                    Some(Op::DefineClass(_) | Op::DefineSendableClass(_)) => {
                                        static_cls_roots.push(diid);
                                    }
                                    Some(Op::LoadModuleVar { .. } | Op::GetLexVar { .. }) => {
                                        if let Some(sc) = static_cls_sites {
                                            static_cls_roots.extend_from_slice(sc);
                                        } else if f_is_main
                                            && let Some(csites) = class_def_sites.get(&f_cid)
                                        {
                                            static_cls_roots.extend_from_slice(csites);
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            Some(ValueDef::Param(_)) if this_param == Some(peeled_dst) => {
                                if let Some(sc) = static_cls_sites {
                                    static_cls_roots.extend_from_slice(sc);
                                }
                            }
                            _ => {}
                        }
                        for cs in static_cls_roots {
                            let list = edges.entry(cs).or_default();
                            for vs in val_known.iter() {
                                if list.last() != Some(&vs) {
                                    list.push(vs);
                                }
                            }
                        }
                    }
                }
            };

        for (fi, f) in self.module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == self.harness.fid || f.blocks.is_empty() || !self.active_funcs.get(fi) {
                continue;
            }
            let f_is_main = self.func_is_main_0.get(fi);
            let this_param = match param_binding(self.module, fid) {
                ParamBinding::Precise {
                    this_slot: Some(ts),
                    ..
                } => f.params.get(ts).copied(),
                _ => None,
            };
            let static_cls_sites = static_method_class_sites.get(&fid).map(Vec::as_slice);
            let fn_ext_invocable = is_rung2_oracle
                && Some(fid) != self.harness.fid
                && self.oracle.borrow().is_func_externally_invocable(fid);
            let mut has_unknown_deref = false;
            let mut has_unknown_index_deref = false;
            let mut has_imprecise_lex = false;

            for &b in &f.blocks {
                let Some(bb) = self.module.block(b) else {
                    continue;
                };
                for &iid in &bb.insts {
                    let Some(inst) = self.module.inst(iid) else {
                        continue;
                    };
                    if is_rung2_oracle
                        && let Some(res_v) = inst.result
                        && (is_keyed_alloc(&inst.op)
                            || matches!(
                                inst.op,
                                Op::DefineClass(_)
                                    | Op::DefineSendableClass(_)
                                    | Op::Call {
                                        kind: CallKind::New | CallKind::NewSpread,
                                        ..
                                    }
                                    | Op::CreateObjectWithExcludedKeys { .. }
                            )
                            || self.is_interop_fresh_container_call(iid, inst))
                        && !self.reactive.is_scoped_handle_new_call(iid)
                        && !self.reactive.handle_new_inits.contains_key(&iid)
                        && !self.oracle.borrow().is_analyzed_alloc_site(iid, res_v)
                        && self.classify_local_site_escape(iid) != LocalSiteEscape::DirectOnly
                        && escaped_sites.insert(iid)
                    {
                        esc_queue.push_back(iid);
                    }
                    let mut record_deref =
                        |v: ValueId,
                         by_site: &mut HashMap<InstId, Vec<FuncId>>,
                         also_idx: bool,
                         unk: &mut bool| {
                            let (info, may) = {
                                let oracle = self.oracle.borrow();
                                (oracle.site_info_at(v, iid), oracle.may_sites_at(v, iid))
                            };
                            for s in info.sites.iter() {
                                push_fn(by_site, s, fid);
                            }
                            for s in may.iter() {
                                push_fn(by_site, s, fid);
                            }
                            if info.has_unknown {
                                for s in self.oracle.borrow().known_sites_at(v, iid).iter() {
                                    push_fn(by_site, s, fid);
                                }
                            }
                            if info.has_unknown && !self.cannot_be_user_heap_site(v) {
                                if let Some(fs) = self.fresh_result_site(v) {
                                    push_fn(by_site, fs, fid);
                                    if self.interop_fresh_container_site(v).is_none()
                                        && self.non_interop_fresh_site_escaped(fs)
                                    {
                                        *unk = true;
                                    }
                                } else if let Some(closed) = self.closed_param_sites(v) {
                                    for cs in closed.iter() {
                                        push_fn(by_site, cs, fid);
                                    }
                                    deferred_closed_unk.push((fid, also_idx, closed));
                                } else {
                                    *unk = true;
                                }
                            }
                        };
                    let record_val_sites =
                        |v: ValueId, by_site: &mut HashMap<InstId, Vec<FuncId>>| {
                            let (info_sites, may, known) = {
                                let oracle = self.oracle.borrow();
                                (
                                    oracle.site_info_at(v, iid).sites,
                                    oracle.may_sites_at(v, iid),
                                    oracle.known_sites_at(v, iid),
                                )
                            };
                            for s in info_sites.iter() {
                                push_fn(by_site, s, fid);
                            }
                            for s in may.iter() {
                                push_fn(by_site, s, fid);
                            }
                            for s in known.iter() {
                                push_fn(by_site, s, fid);
                            }
                            if let Some(fs) = self.fresh_result_site(v) {
                                push_fn(by_site, fs, fid);
                            } else if let Some(closed) = self.closed_param_sites(v) {
                                for cs in closed.iter() {
                                    push_fn(by_site, cs, fid);
                                }
                            }
                        };

                    match &inst.op {
                        Op::LoadProp { object, name } => {
                            if !self.is_immutable_builtin_numeric_load(iid) {
                                let is_num = self
                                    .module
                                    .sym
                                    .resolve(*name)
                                    .is_none_or(is_any_index_compatible_prop_str);
                                let mut u = false;
                                record_deref(*object, &mut by_site, is_num, &mut u);
                                if u {
                                    has_unknown_deref = true;
                                    if is_num {
                                        has_unknown_index_deref = true;
                                    }
                                }
                            }
                        }
                        Op::LoadField {
                            obj: object,
                            class,
                            field,
                        } => {
                            let is_num = resolve_static_field_sym(self.module, *class, *field)
                                .and_then(|s| self.module.sym.resolve(s))
                                .is_none_or(is_any_index_compatible_prop_str);
                            let mut u = false;
                            record_deref(*object, &mut by_site, is_num, &mut u);
                            if u {
                                has_unknown_deref = true;
                                if is_num {
                                    has_unknown_index_deref = true;
                                }
                            }
                        }
                        Op::EtsLoadByName {
                            obj: object,
                            field: name,
                        } => {
                            let is_num = self
                                .module
                                .sym
                                .resolve(*name)
                                .is_none_or(is_any_index_compatible_prop_str);
                            let mut u = false;
                            record_deref(*object, &mut by_site, is_num, &mut u);
                            if u {
                                has_unknown_deref = true;
                                if is_num {
                                    has_unknown_index_deref = true;
                                }
                            }
                        }
                        Op::LoadPrivate { obj: object, .. } => {
                            record_deref(*object, &mut by_site, false, &mut has_unknown_deref);
                        }
                        Op::LoadSuper {
                            key,
                            this_value: object,
                        } => {
                            let is_dyn = matches!(key, SuperKey::Dynamic(_));
                            let mut u = false;
                            record_deref(*object, &mut by_site, is_dyn, &mut u);
                            if u {
                                has_unknown_deref = true;
                                if is_dyn {
                                    has_unknown_index_deref = true;
                                }
                            }
                        }
                        Op::LoadPropDyn { object, key } => {
                            let fk = self.classify_dyn_prop_key_precise(*key);
                            let is_idx = match fk {
                                FieldKey::Named(name) => self
                                    .module
                                    .sym
                                    .resolve(name)
                                    .is_none_or(is_any_index_compatible_prop_str),
                                FieldKey::AnyIndex | FieldKey::AnyDynamic => true,
                            };
                            let mut u = false;
                            record_deref(*object, &mut by_site, is_idx, &mut u);
                            if u {
                                has_unknown_deref = true;
                                if is_idx {
                                    has_unknown_index_deref = true;
                                }
                            }
                        }
                        Op::LoadPropIdx { object, .. }
                        | Op::LoadElem { arr: object, .. }
                        | Op::GetIterator { obj: object } => {
                            let mut u = false;
                            record_deref(*object, &mut by_site, true, &mut u);
                            if u {
                                has_unknown_deref = true;
                                has_unknown_index_deref = true;
                            }
                        }
                        Op::CreateObjectWithExcludedKeys { obj: src, .. } => {
                            let mut u = false;
                            record_deref(*src, &mut by_site, true, &mut u);
                            if u {
                                has_unknown_deref = true;
                                has_unknown_index_deref = true;
                            }
                            if inst.result.is_some() {
                                push_fn(&mut by_site, iid, fid);
                                let src_known = self.oracle.borrow().known_sites_at(*src, iid);
                                for vs in src_known.iter() {
                                    push_fn(&mut by_site, vs, fid);
                                    if is_rung2_oracle {
                                        if is_plain_shallow_src(
                                            self.module,
                                            &non_plain_data_sites,
                                            vs,
                                            false,
                                        ) {
                                            shallow_copy_edges.push((iid, vs));
                                        } else {
                                            let list = store_edges.entry(iid).or_default();
                                            if list.last() != Some(&vs) {
                                                list.push(vs);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        Op::CopyDataProps { dst, src } | Op::ArraySpread { dst, src, .. } => {
                            let mut u = false;
                            record_deref(*src, &mut by_site, true, &mut u);
                            if u {
                                has_unknown_deref = true;
                                has_unknown_index_deref = true;
                            }
                            let array_only = matches!(inst.op, Op::ArraySpread { .. });
                            let (dst_info, dst_known, src_known) = {
                                let oracle = self.oracle.borrow();
                                (
                                    oracle.site_info_at(*dst, iid),
                                    oracle.known_sites_at(*dst, iid),
                                    oracle.known_sites_at(*src, iid),
                                )
                            };
                            for s in dst_info.sites.iter() {
                                push_fn(&mut by_site, s, fid);
                            }
                            for s in dst_known.iter() {
                                push_fn(&mut by_site, s, fid);
                            }
                            for s in src_known.iter() {
                                push_fn(&mut by_site, s, fid);
                            }
                            if is_rung2_oracle {
                                for vs in src_known.iter() {
                                    if is_plain_shallow_src(
                                        self.module,
                                        &non_plain_data_sites,
                                        vs,
                                        array_only,
                                    ) {
                                        for cs in dst_known.iter() {
                                            shallow_copy_edges.push((cs, vs));
                                        }
                                        if dst_info.has_unknown {
                                            unknown_shallow_srcs.push(vs);
                                        }
                                    } else {
                                        for cs in dst_known.iter() {
                                            let list = store_edges.entry(cs).or_default();
                                            if list.last() != Some(&vs) {
                                                list.push(vs);
                                            }
                                        }
                                        if dst_info.has_unknown && escaped_sites.insert(vs) {
                                            esc_queue.push_back(vs);
                                        }
                                    }
                                }
                            }
                        }
                        Op::StoreProp { object, value, .. }
                        | Op::StoreOwnPropName { object, value, .. }
                        | Op::StorePropIdx { object, value, .. }
                        | Op::StoreOwnPropIdx { object, value, .. }
                        | Op::StorePropDyn { object, value, .. }
                        | Op::StoreOwnPropDyn { object, value, .. }
                        | Op::StorePrivate {
                            obj: object, value, ..
                        }
                        | Op::DefinePrivate {
                            obj: object, value, ..
                        }
                        | Op::StoreSuper {
                            this_value: object,
                            value,
                            ..
                        }
                        | Op::StoreField {
                            obj: object,
                            val: value,
                            ..
                        }
                        | Op::EtsStoreByName {
                            obj: object,
                            val: value,
                            ..
                        }
                        | Op::StoreElem {
                            arr: object,
                            val: value,
                            ..
                        }
                        | Op::SetObjectWithProto {
                            proto: value,
                            obj: object,
                        } => {
                            record_container_write(
                                *object,
                                *value,
                                iid,
                                &mut by_site,
                                fid,
                                f.class_id,
                                f_is_main,
                                this_param,
                                static_cls_sites,
                                &mut escaped_sites,
                                &mut esc_queue,
                                &mut store_edges,
                            );
                        }
                        Op::DefineMethod {
                            object,
                            func: value,
                            ..
                        } => {
                            record_container_write(
                                *object,
                                *value,
                                iid,
                                &mut by_site,
                                fid,
                                f.class_id,
                                f_is_main,
                                this_param,
                                static_cls_sites,
                                &mut escaped_sites,
                                &mut esc_queue,
                                &mut store_edges,
                            );
                            if is_rung2_oracle {
                                crate::problem::transfer::record_active_env_store_edges(
                                    self,
                                    iid,
                                    Some(*object),
                                    &mut store_edges,
                                    &mut env_capture_edges,
                                );
                            }
                        }
                        Op::AllocClosure { .. }
                        | Op::DefineFunc { .. }
                        | Op::DefineClass(_)
                        | Op::DefineSendableClass(_)
                        | Op::CreateGenerator { .. }
                        | Op::CreateAsyncGenerator { .. } => {
                            if is_rung2_oracle {
                                crate::problem::transfer::record_active_env_store_edges(
                                    self,
                                    iid,
                                    None,
                                    &mut store_edges,
                                    &mut env_capture_edges,
                                );
                            }
                        }
                        Op::Return { value: Some(rv) }
                        | Op::AsyncResolve { value: rv, .. }
                        | Op::AsyncReject { value: rv, .. }
                        | Op::AsyncGeneratorResolve { value: rv, .. }
                        | Op::AsyncGeneratorReject { value: rv, .. }
                        | Op::SuspendGenerator { value: rv, .. }
                        | Op::CreateIterResultObj { value: rv, .. }
                        | Op::EtsAsyncOp {
                            kind: EtsAsyncKind::Resolve,
                            arg: Some(rv),
                        } => {
                            if fn_ext_invocable {
                                record_val_sites(*rv, &mut by_site);
                                mark_val_escaped(*rv, iid, &mut escaped_sites, &mut esc_queue);
                            }
                        }
                        Op::StoreGlobal { value, .. }
                        | Op::StoreGlobalRecord { value, .. }
                        | Op::TryStoreGlobal { value, .. } => {
                            record_val_sites(*value, &mut by_site);
                            mark_val_escaped(*value, iid, &mut escaped_sites, &mut esc_queue);
                        }
                        Op::StoreModuleVar { index, value } => {
                            record_val_sites(*value, &mut by_site);
                            if !is_rung2_oracle || unk_module_slots.contains(&(f.class_id, *index))
                            {
                                mark_val_escaped(*value, iid, &mut escaped_sites, &mut esc_queue);
                            }
                        }
                        Op::StoreStaticField { class, field, val } => {
                            record_val_sites(*val, &mut by_site);
                            let slot_opt = canonical_static_field_slot(
                                self.module,
                                &self.links,
                                *class,
                                *field,
                            );
                            if !is_rung2_oracle
                                || slot_opt.is_none_or(|slot| unk_module_slots.contains(&slot))
                            {
                                mark_val_escaped(*val, iid, &mut escaped_sites, &mut esc_queue);
                            }
                        }
                        Op::Throw { value }
                        | Op::EtsAsyncOp {
                            kind: EtsAsyncKind::Reject,
                            arg: Some(value),
                        } => {
                            record_val_sites(*value, &mut by_site);
                            mark_val_escaped(*value, iid, &mut escaped_sites, &mut esc_queue);
                        }
                        op if crate::names::is_call_op(op) => {
                            let Some(view) = CallSiteView::from_inst(self.module, inst) else {
                                continue;
                            };
                            let callee_opt = view.callee_val;
                            let this = view.this_arg;
                            let args = view.explicit_args;
                            let kind = view.kind;
                            let base_opt = view.base_value(self.module, inst);
                            if is_rung2_oracle {
                                self.record_reactive_call_store_edges(
                                    iid,
                                    &mut store_edges,
                                    &mut escaped_sites,
                                    &mut esc_queue,
                                );
                            }
                            if let Some(h_sites) = self.reactive.handle_get_sites_at(iid) {
                                let (bounded_hs, _) =
                                    self.reactive.collect_bounded_handle_set_sites(h_sites);
                                for hs in bounded_hs.iter() {
                                    push_fn(&mut by_site, hs, fid);
                                    push_fn(&mut sink_or_sum_by_site, hs, fid);
                                }
                            }
                            if let Some((h_sites, _)) = self.reactive.handle_set_call(iid) {
                                let (bounded_hs, _) =
                                    self.reactive.collect_bounded_handle_set_sites(h_sites);
                                for hs in bounded_hs.iter() {
                                    push_fn(&mut by_site, hs, fid);
                                }
                            }
                            if matches!(
                                kind,
                                CallKind::Apply | CallKind::NewSpread | CallKind::SuperSpread
                            ) && let Some(&arr) = args.first()
                            {
                                let mut u = false;
                                record_deref(arr, &mut by_site, true, &mut u);
                                if u {
                                    has_unknown_deref = true;
                                    has_unknown_index_deref = true;
                                }
                            }
                            if let Some(interop_access) = self.interop_prop_access(iid) {
                                match interop_access {
                                    InteropPropAccess::Load { object, key, .. } => {
                                        let is_idx = match key {
                                            FieldKey::Named(name) => self
                                                .module
                                                .sym
                                                .resolve(name)
                                                .is_none_or(is_any_index_compatible_prop_str),
                                            FieldKey::AnyIndex | FieldKey::AnyDynamic => true,
                                        };
                                        let mut u = false;
                                        record_deref(object, &mut by_site, is_idx, &mut u);
                                        if u {
                                            has_unknown_deref = true;
                                            if is_idx {
                                                has_unknown_index_deref = true;
                                            }
                                        }
                                        if self.call_matches_sink_leaf(fid, iid, inst) {
                                            record_val_sites(object, &mut sink_or_sum_by_site);
                                            for &a in args {
                                                record_val_sites(a, &mut sink_or_sum_by_site);
                                            }
                                        }
                                        continue;
                                    }
                                    InteropPropAccess::Store { object, value, .. } => {
                                        record_container_write(
                                            object,
                                            value,
                                            iid,
                                            &mut by_site,
                                            fid,
                                            f.class_id,
                                            f_is_main,
                                            this_param,
                                            static_cls_sites,
                                            &mut escaped_sites,
                                            &mut esc_queue,
                                            &mut store_edges,
                                        );
                                        if self.call_matches_sink_leaf(fid, iid, inst) {
                                            record_val_sites(object, &mut sink_or_sum_by_site);
                                            for &a in args {
                                                record_val_sites(a, &mut sink_or_sum_by_site);
                                            }
                                        }
                                        continue;
                                    }
                                }
                            }
                            let (
                                is_summary,
                                is_object_assign,
                                is_json_stringify,
                                is_prim_summary,
                                is_non_storing_ui_summary,
                                summary_has_transfer,
                                summary_mutates_elems,
                            ) = match self.compute_class(iid, true).0 {
                                SiteClass::Summary {
                                    name,
                                    returns_primitive,
                                    json_stringify_like,
                                    ..
                                } => {
                                    let is_obj_assign = name.as_ref() == "Object.assign";
                                    let is_jstr = json_stringify_like;
                                    let is_prim =
                                        returns_primitive || name.as_ref() == "Object.keys";
                                    let is_ui_non_store = self
                                        .name_rules()
                                        .is_some_and(|r| r.is_non_storing_ui_callee(&name))
                                        || self.reactive.is_non_storing_view_call(iid);
                                    let leaf = name.rsplit('.').next().unwrap_or(&name);
                                    let sum_opt = self.registry.peek(&name, args.len());
                                    let has_transfer = sum_opt.is_some_and(|s| {
                                        !s.flows.is_empty() || s.callback.is_some()
                                    });
                                    let mutates = !is_obj_assign
                                        && !is_prim
                                        && !is_ui_non_store
                                        && (matches!(
                                            leaf,
                                            "push" | "unshift" | "splice" | "fill" | "set" | "add"
                                        ) || sum_opt.is_some_and(|s| {
                                            s.flows.iter().any(|fl| {
                                                fl.is_alias
                                                    || matches!(
                                                        fl.to,
                                                        crate::summary::Endpoint::Base
                                                            | crate::summary::Endpoint::Field(_)
                                                            | crate::summary::Endpoint::Param(_)
                                                    )
                                            })
                                        }));
                                    (
                                        true,
                                        is_obj_assign,
                                        is_jstr,
                                        is_prim,
                                        is_ui_non_store,
                                        has_transfer,
                                        mutates,
                                    )
                                }
                                _ => (
                                    false,
                                    false,
                                    false,
                                    false,
                                    self.reactive.is_non_storing_view_call(iid),
                                    false,
                                    false,
                                ),
                            };
                            if is_json_stringify && is_rung2_oracle {
                                let has_callable_replacer = args.get(1).is_some_and(|&rep_v| {
                                    !crate::gap::definitely_not_callable(self.module, rep_v)
                                });
                                if has_callable_replacer {
                                    if let Some(&v0) = args.first() {
                                        mark_val_escaped(
                                            v0,
                                            iid,
                                            &mut escaped_sites,
                                            &mut esc_queue,
                                        );
                                    }
                                    mark_val_escaped(
                                        args[1],
                                        iid,
                                        &mut escaped_sites,
                                        &mut esc_queue,
                                    );
                                } else if let Some(&v0) = args.first() {
                                    if object_proto_has_to_json {
                                        mark_val_escaped(
                                            v0,
                                            iid,
                                            &mut escaped_sites,
                                            &mut esc_queue,
                                        );
                                    } else if !to_json_sites.is_empty() {
                                        let known = self.oracle.borrow().known_sites_at(v0, iid);
                                        for s in known.iter() {
                                            json_stringify_roots.push(s);
                                        }
                                    }
                                }
                            }
                            let unmodeled_ext = (!self.call_has_body_callee(iid)
                                || self.call_resolution_incomplete(iid))
                                && !is_summary
                                && !self.reactive.is_non_host_escaping_call(iid);
                            let has_variadic_callee = self
                                .callgraph
                                .callees_of_call_at(iid)
                                .iter()
                                .any(|c| self.variadic_ops.contains_key(c));
                            let matches_sink_leaf = self.call_matches_sink_leaf(fid, iid, inst);
                            let ext_void = is_rung2_oracle
                                && !self.call_has_body_callee(iid)
                                && !self.gap_edges.contains_key(&iid)
                                && !self.source_cb_edges.contains_key(&iid)
                                && self.is_known_non_escaping_void_call(fid, iid, inst)
                                && inst.result.is_none_or(|rv| {
                                    !val_used_meaningfully
                                        .get(rv.index())
                                        .copied()
                                        .unwrap_or(false)
                                });
                            let is_summary_elem_store = is_summary && summary_mutates_elems;
                            let may_store_in_container =
                                is_summary_elem_store || (unmodeled_ext && !ext_void);
                            if is_object_assign {
                                if args.len() >= 2 && is_rung2_oracle {
                                    let dst_v = args[0];
                                    let (c_known, c_info, res_unk) = {
                                        let oracle = self.oracle.borrow();
                                        let r_unk = inst.result.is_some_and(|rv| {
                                            val_used_meaningfully
                                                .get(rv.index())
                                                .copied()
                                                .unwrap_or(false)
                                                && oracle.site_info_at(rv, iid).has_unknown
                                        });
                                        (
                                            oracle.known_sites_at(dst_v, iid),
                                            oracle.site_info_at(dst_v, iid),
                                            r_unk,
                                        )
                                    };
                                    let dst_unk = res_unk
                                        || (c_info.has_unknown
                                            && !self.cannot_be_user_heap_site(dst_v)
                                            && self.fresh_result_site(dst_v).is_none());
                                    let mut val_sites = Vec::new();
                                    {
                                        let oracle = self.oracle.borrow();
                                        for &av in &args[1..] {
                                            val_sites.extend(oracle.known_sites_at(av, iid).iter());
                                        }
                                    }
                                    val_sites.sort_unstable();
                                    val_sites.dedup();
                                    for vs in val_sites {
                                        if is_plain_shallow_src(
                                            self.module,
                                            &non_plain_data_sites,
                                            vs,
                                            false,
                                        ) {
                                            for cs in c_known.iter() {
                                                shallow_copy_edges.push((cs, vs));
                                            }
                                            if dst_unk {
                                                unknown_shallow_srcs.push(vs);
                                            }
                                        } else {
                                            for cs in c_known.iter() {
                                                let list = store_edges.entry(cs).or_default();
                                                if list.last() != Some(&vs) {
                                                    list.push(vs);
                                                }
                                            }
                                            if dst_unk && escaped_sites.insert(vs) {
                                                esc_queue.push_back(vs);
                                            }
                                        }
                                    }
                                }
                            } else if ((is_summary
                                && !is_prim_summary
                                && !is_non_storing_ui_summary)
                                || may_store_in_container)
                                && !args.is_empty()
                                && is_rung2_oracle
                            {
                                let mut add_summary_edges =
                                    |container_v: ValueId, val_slice: &[ValueId]| {
                                        let (c_known, c_info) = {
                                            let oracle = self.oracle.borrow();
                                            (
                                                oracle.known_sites_at(container_v, iid),
                                                oracle.site_info_at(container_v, iid),
                                            )
                                        };
                                        if !c_known.is_empty() {
                                            let mut val_sites = Vec::new();
                                            {
                                                let oracle = self.oracle.borrow();
                                                for &av in val_slice {
                                                    val_sites.extend(
                                                        oracle.known_sites_at(av, iid).iter(),
                                                    );
                                                }
                                            }
                                            val_sites.sort_unstable();
                                            val_sites.dedup();
                                            if !val_sites.is_empty() {
                                                for cs in c_known.iter() {
                                                    let list = store_edges.entry(cs).or_default();
                                                    let mut elem_list = if is_summary_elem_store {
                                                        Some(
                                                            raw_summary_elem_edges
                                                                .entry(cs)
                                                                .or_default(),
                                                        )
                                                    } else {
                                                        None
                                                    };
                                                    for &vs in &val_sites {
                                                        if list.last() != Some(&vs) {
                                                            list.push(vs);
                                                        }
                                                        if vs != cs
                                                            && let Some(el) = elem_list.as_mut()
                                                            && el.last() != Some(&vs)
                                                        {
                                                            el.push(vs);
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        if (may_store_in_container && !c_known.is_empty())
                                            || (c_info.has_unknown
                                                && !self.cannot_be_user_heap_site(container_v)
                                                && self.fresh_result_site(container_v).is_none())
                                        {
                                            for &av in val_slice {
                                                mark_val_escaped(
                                                    av,
                                                    iid,
                                                    &mut escaped_sites,
                                                    &mut esc_queue,
                                                );
                                            }
                                        }
                                    };
                                if let Some(t) = this {
                                    add_summary_edges(t, args);
                                }
                                if let Some(bv) = base_opt
                                    && Some(bv) != this
                                {
                                    add_summary_edges(bv, args);
                                }
                                if args.len() >= 2 {
                                    add_summary_edges(args[0], &args[1..]);
                                }
                            }
                            if unmodeled_ext
                                || is_summary
                                || has_variadic_callee
                                || matches_sink_leaf
                                || self.gap_edges.contains_key(&iid)
                                || self.reactive.is_modeled_reactive_call(iid)
                            {
                                if let Some(cv) = callee_opt {
                                    record_val_sites(cv, &mut by_site);
                                }
                                if let Some(t) = this {
                                    record_val_sites(t, &mut by_site);
                                }
                                if let Some(bv) = base_opt {
                                    record_val_sites(bv, &mut by_site);
                                }
                                for &a in args {
                                    record_val_sites(a, &mut by_site);
                                }
                            }
                            if summary_has_transfer
                                || matches_sink_leaf
                                || has_variadic_callee
                                || self.gap_edges.contains_key(&iid)
                                || self.reactive.is_modeled_reactive_call(iid)
                            {
                                if let Some(cv) = callee_opt {
                                    record_val_sites(cv, &mut sink_or_sum_by_site);
                                }
                                if let Some(t) = this {
                                    record_val_sites(t, &mut sink_or_sum_by_site);
                                }
                                if let Some(bv) = base_opt {
                                    record_val_sites(bv, &mut sink_or_sum_by_site);
                                }
                                for &a in args {
                                    record_val_sites(a, &mut sink_or_sum_by_site);
                                }
                            }
                            if unmodeled_ext {
                                if ext_void {
                                    self.mark_closure_args_escaped(
                                        iid,
                                        args,
                                        &mut escaped_sites,
                                        &mut esc_queue,
                                    );
                                } else {
                                    if let Some(cv) = callee_opt {
                                        mark_val_escaped(
                                            cv,
                                            iid,
                                            &mut escaped_sites,
                                            &mut esc_queue,
                                        );
                                    }
                                    if let Some(t) = this {
                                        mark_val_escaped(
                                            t,
                                            iid,
                                            &mut escaped_sites,
                                            &mut esc_queue,
                                        );
                                    }
                                    if let Some(bv) = base_opt {
                                        mark_val_escaped(
                                            bv,
                                            iid,
                                            &mut escaped_sites,
                                            &mut esc_queue,
                                        );
                                    }
                                    if matches!(
                                        kind,
                                        CallKind::Apply
                                            | CallKind::NewSpread
                                            | CallKind::SuperSpread
                                    ) && args.len() == 1
                                    {
                                        // `Apply`/`*Spread` unpacks `args[0]` into positional args;
                                        // the temporary `AllocArray` buffer itself is not passed.
                                        if is_rung2_oracle {
                                            let known =
                                                self.oracle.borrow().known_sites_at(args[0], iid);
                                            for s in known.iter() {
                                                if matches!(
                                                    self.module.inst(s).map(|i| &i.op),
                                                    Some(
                                                        Op::AllocArray { .. }
                                                            | Op::CopyRestArgs { .. }
                                                            | Op::GetUnmappedArgs
                                                    )
                                                ) || escaped_sites.insert(s)
                                                {
                                                    esc_queue.push_back(s);
                                                }
                                            }
                                        }
                                    } else {
                                        for &a in args {
                                            mark_val_escaped(
                                                a,
                                                iid,
                                                &mut escaped_sites,
                                                &mut esc_queue,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        Op::GetLexVar { env, level, .. } => {
                            if !self.explicit_lex_env.has_explicit_ssa() && env.as_value().is_none()
                            {
                                if let Some(env_info) = self.oracle.borrow().lex_env_at(iid, *level)
                                {
                                    for s in env_info.sites.iter() {
                                        push_fn(&mut by_site, s, fid);
                                    }
                                    if env_info.has_unknown || env_info.sites.is_empty() {
                                        let static_sites =
                                            self.static_lex_env.explicit_sites_at(iid);
                                        if !static_sites.is_empty() {
                                            for &s in static_sites {
                                                push_fn(&mut by_site, s, fid);
                                            }
                                        } else {
                                            has_imprecise_lex = true;
                                        }
                                    }
                                }
                            } else {
                                let resolved = self.resolve_lex_env_sites(iid, *env, *level);
                                for s in resolved.sites.iter() {
                                    push_fn(&mut by_site, s, fid);
                                }
                                if resolved.has_unknown && resolved.sites.is_empty() {
                                    has_imprecise_lex = true;
                                }
                            }
                        }
                        Op::PutLexVar {
                            env, level, value, ..
                        } => {
                            record_val_sites(*value, &mut by_site);
                            if !self.explicit_lex_env.has_explicit_ssa() && env.as_value().is_none()
                            {
                                if let Some(env_info) = self.oracle.borrow().lex_env_at(iid, *level)
                                {
                                    for s in env_info.sites.iter() {
                                        push_fn(&mut by_site, s, fid);
                                    }
                                    if env_info.has_unknown || env_info.sites.is_empty() {
                                        let static_sites =
                                            self.static_lex_env.explicit_sites_at(iid);
                                        if !static_sites.is_empty() {
                                            for &cs in static_sites {
                                                push_fn(&mut by_site, cs, fid);
                                            }
                                            if is_rung2_oracle {
                                                let val_known = self
                                                    .oracle
                                                    .borrow()
                                                    .known_sites_at(*value, iid);
                                                for &cs in static_sites {
                                                    let list = store_edges.entry(cs).or_default();
                                                    for vs in val_known.iter() {
                                                        if list.last() != Some(&vs) {
                                                            list.push(vs);
                                                        }
                                                    }
                                                }
                                            }
                                        } else {
                                            mark_val_escaped(
                                                *value,
                                                iid,
                                                &mut escaped_sites,
                                                &mut esc_queue,
                                            );
                                        }
                                    } else if is_rung2_oracle {
                                        let val_known =
                                            self.oracle.borrow().known_sites_at(*value, iid);
                                        for cs in env_info.sites.iter() {
                                            let list = store_edges.entry(cs).or_default();
                                            for vs in val_known.iter() {
                                                if list.last() != Some(&vs) {
                                                    list.push(vs);
                                                }
                                            }
                                        }
                                    }
                                }
                            } else {
                                let resolved = self.resolve_lex_env_sites(iid, *env, *level);
                                for s in resolved.sites.iter() {
                                    push_fn(&mut by_site, s, fid);
                                }
                                if resolved.sites.is_empty() {
                                    mark_val_escaped(
                                        *value,
                                        iid,
                                        &mut escaped_sites,
                                        &mut esc_queue,
                                    );
                                } else if is_rung2_oracle {
                                    let val_known =
                                        self.oracle.borrow().known_sites_at(*value, iid);
                                    for cs in resolved.sites.iter() {
                                        let list = store_edges.entry(cs).or_default();
                                        for vs in val_known.iter() {
                                            if list.last() != Some(&vs) {
                                                list.push(vs);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }

            if has_unknown_deref {
                let _ = unknown_deref_cone.set(fi);
                unk_queue.push_back(fid);
            }
            if has_unknown_index_deref {
                let _ = unknown_index_deref_cone.set(fi);
                unk_idx_queue.push_back(fid);
            }
            if has_imprecise_lex {
                let _ = imprecise_lex_cone.set(fi);
                lex_queue.push_back(fid);
            }
        }

        let mut site_chan_groups: DetHashMap<InstId, ChanGroupList> = DetHashMap::default();
        let mut site_sink_or_sum_chan_groups: DetHashMap<InstId, ChanGroupList> =
            DetHashMap::default();
        let mut raw_chan_groups: Vec<Box<[FuncId]>> = Vec::new();
        let mut chan_group_by_readers: HashMap<Box<[FuncId]>, u32> = HashMap::new();
        let mut slot_group_id: [Option<Option<u32>>; WILDCARD_CHAN_SLOTS] =
            [None; WILDCARD_CHAN_SLOTS];
        let mut intern_chan_group = |mut active: Vec<FuncId>| -> Option<u32> {
            active.sort_unstable();
            active.dedup();
            if active.is_empty() {
                return None;
            }
            let boxed = active.into_boxed_slice();
            if let Some(&gid) = chan_group_by_readers.get(&boxed) {
                return Some(gid);
            }
            let gid = raw_chan_groups.len() as u32;
            chan_group_by_readers.insert(boxed.clone(), gid);
            raw_chan_groups.push(boxed);
            Some(gid)
        };
        let mut sites_by_csym: BTreeMap<Sym, Vec<InstId>> = BTreeMap::new();
        for w in self.reactive.channel_value_operands() {
            let csym = w.channel_sym;
            let wiid = w.inst;
            let wval = w.value;
            let mut w_sites = {
                let oracle = self.oracle.borrow();
                let mut s = oracle.known_sites_at(wval, wiid);
                s.union_with(&oracle.site_info_at(wval, wiid).sites);
                s.union_with(&oracle.may_sites_at(wval, wiid));
                s
            };
            if let Some(fs) = self.fresh_result_site(wval) {
                w_sites.insert(fs);
            } else if let Some(closed) = self.closed_param_sites(wval) {
                w_sites.union_with(&closed);
            }
            if w_sites.is_empty() {
                continue;
            }
            let dst = sites_by_csym.entry(csym).or_default();
            for ws in w_sites.iter() {
                dst.push(ws);
            }
        }
        for (csym, mut ws_list) in sites_by_csym {
            ws_list.sort_unstable();
            ws_list.dedup();
            if let Some(slot) = wildcard_channel_slot(csym) {
                let gid_opt = match slot_group_id[slot] {
                    Some(g) => g,
                    None => {
                        let raw_all = match channel_domain_of_sym(csym) {
                            Some(dom) => self.reactive.domain_all_readers(dom),
                            None => self.reactive.context_all_readers(),
                        };
                        let active: Vec<FuncId> = raw_all
                            .iter()
                            .copied()
                            .filter(|&rfid| {
                                Some(rfid) != self.harness.fid
                                    && self.active_funcs.get(rfid.index())
                            })
                            .collect();
                        let g = intern_chan_group(active);
                        slot_group_id[slot] = Some(g);
                        g
                    }
                };
                if let Some(gid) = gid_opt {
                    for &ws in &ws_list {
                        site_chan_groups.entry(ws).or_default().insert(gid);
                        site_sink_or_sum_chan_groups
                            .entry(ws)
                            .or_default()
                            .insert(gid);
                    }
                }
            } else {
                let active_exact: Vec<FuncId> = self
                    .reactive
                    .exact_readers_of_channel(csym)
                    .iter()
                    .copied()
                    .filter(|&rfid| {
                        Some(rfid) != self.harness.fid && self.active_funcs.get(rfid.index())
                    })
                    .collect();
                if let Some(gid) = intern_chan_group(active_exact) {
                    for &ws in &ws_list {
                        site_chan_groups.entry(ws).or_default().insert(gid);
                        site_sink_or_sum_chan_groups
                            .entry(ws)
                            .or_default()
                            .insert(gid);
                    }
                }
                if let Some((slot, dom_opt)) = exact_channel_dyn_slot(csym) {
                    let gid_opt = match slot_group_id[slot] {
                        Some(g) => g,
                        None => {
                            let raw_dyn = match dom_opt {
                                Some(dom) => self.reactive.dynamic_reader_funcs(dom),
                                None => self.reactive.dynamic_context_reader_funcs(),
                            };
                            let active: Vec<FuncId> = raw_dyn
                                .iter()
                                .copied()
                                .filter(|&rfid| {
                                    Some(rfid) != self.harness.fid
                                        && self.active_funcs.get(rfid.index())
                                })
                                .collect();
                            let g = intern_chan_group(active);
                            slot_group_id[slot] = Some(g);
                            g
                        }
                    };
                    if let Some(gid) = gid_opt {
                        for &ws in &ws_list {
                            site_chan_groups.entry(ws).or_default().insert(gid);
                            site_sink_or_sum_chan_groups
                                .entry(ws)
                                .or_default()
                                .insert(gid);
                        }
                    }
                }
            }
        }
        if is_rung2_oracle {
            self.record_reactive_handle_prop_store_edges(&mut store_edges);
        }

        let mut summary_elem_edges: HashMap<InstId, Box<[InstId]>> = HashMap::new();
        if is_rung2_oracle {
            for link in self.reactive.context_provider_links() {
                let cons_iid = link.consume_call;
                let prov_iid = link.provider_call;
                let prov_val = link.provider_value;
                let val_known = self.oracle.borrow().known_sites_at(prov_val, prov_iid);
                {
                    let clist = store_edges.entry(cons_iid).or_default();
                    if clist.last() != Some(&prov_iid) {
                        clist.push(prov_iid);
                    }
                    for vs in val_known.iter() {
                        if clist.last() != Some(&vs) {
                            clist.push(vs);
                        }
                    }
                }
                let plist = store_edges.entry(prov_iid).or_default();
                if plist.last() != Some(&cons_iid) {
                    plist.push(cons_iid);
                }
                for vs in val_known.iter() {
                    if plist.last() != Some(&vs) {
                        plist.push(vs);
                    }
                }
            }
            for &(child_w_site, init_v) in self.reactive.synched_two_way_inits() {
                let p_known = self.oracle.borrow().known_sites_at(init_v, child_w_site);
                for pw in p_known.iter() {
                    store_edges.entry(pw).or_default().push(child_w_site);
                    store_edges.entry(child_w_site).or_default().push(pw);
                }
            }
            for list in store_edges.values_mut() {
                list.sort_unstable();
                list.dedup();
            }
            propagate_shallow_copy_store_edges(
                &shallow_copy_edges,
                &unknown_shallow_srcs,
                &mut store_edges,
                &mut escaped_sites,
                &mut esc_queue,
            );
            if !raw_summary_elem_edges.is_empty() {
                summary_elem_edges.reserve(raw_summary_elem_edges.len());
                for (cs, mut list) in raw_summary_elem_edges {
                    list.sort_unstable();
                    list.dedup();
                    if !list.is_empty() {
                        summary_elem_edges.insert(cs, list.into_boxed_slice());
                    }
                }
                crate::problem::transfer::propagate_summary_elem_readers(
                    &summary_elem_edges,
                    &mut by_site,
                );
                propagate_summary_elem_chan_groups(&summary_elem_edges, &mut site_chan_groups);
            }
        }

        if !json_stringify_roots.is_empty() && !to_json_sites.is_empty() {
            let mut visited: HashSet<InstId> = HashSet::new();
            let mut q: VecDeque<InstId> = json_stringify_roots.into_iter().collect();
            while let Some(cur) = q.pop_front() {
                if !visited.insert(cur) {
                    continue;
                }
                if to_json_sites.contains(&cur) && escaped_sites.insert(cur) {
                    esc_queue.push_back(cur);
                }
                if let Some(children) = store_edges.get(&cur) {
                    for &ch in children {
                        if !visited.contains(&ch) {
                            q.push_back(ch);
                        }
                    }
                }
            }
        }

        let unwrap_callable_site_funcs = |site: InstId| -> Vec<FuncId> {
            let Some(inst) = self.module.inst(site) else {
                return Vec::new();
            };
            match &inst.op {
                Op::DefineFunc { body, .. } => vec![*body],
                Op::NewObject { class } => {
                    let mut out = std::collections::BTreeSet::new();
                    crate::gap::collect_static_lambda_methods(self.module, *class, &mut out);
                    out.into_iter().collect()
                }
                Op::AllocClosure { func }
                | Op::DefineMethod { func, .. }
                | Op::CreateGenerator { func }
                | Op::CreateAsyncGenerator { func } => {
                    erek_ir::query::peel_closure_func(self.module, *func)
                        .into_iter()
                        .collect()
                }
                _ => Vec::new(),
            }
        };

        let mut scanned_esc_funcs = FuncBitSet::new(n_funcs);
        let mut ext_fn_queue: VecDeque<(FuncId, bool)> = VecDeque::new();
        while let Some(cs) = esc_queue.pop_front() {
            if let Some(children) = store_edges.get(&cs).cloned() {
                for vs in children {
                    if escaped_sites.insert(vs) {
                        esc_queue.push_back(vs);
                    }
                }
            }
            if is_rung2_oracle {
                for cb_fid in unwrap_callable_site_funcs(cs) {
                    if cb_fid.index() < n_funcs
                        && Some(cb_fid) != self.harness.fid
                        && !self.active_funcs.get(cb_fid.index())
                        && scanned_esc_funcs.set(cb_fid.index())
                    {
                        ext_fn_queue.push_back((cb_fid, true));
                    }
                }
                while let Some((efid, ext_ret)) = ext_fn_queue.pop_front() {
                    let Some(ef) = self.module.func(efid) else {
                        continue;
                    };
                    for &eb in &ef.blocks {
                        let Some(ebb) = self.module.block(eb) else {
                            continue;
                        };
                        for &eiid in &ebb.insts {
                            let Some(einst) = self.module.inst(eiid) else {
                                continue;
                            };
                            match &einst.op {
                                Op::Return { value: Some(rv) }
                                | Op::AsyncResolve { value: rv, .. }
                                | Op::AsyncReject { value: rv, .. }
                                | Op::AsyncGeneratorResolve { value: rv, .. }
                                | Op::AsyncGeneratorReject { value: rv, .. }
                                | Op::SuspendGenerator { value: rv, .. }
                                | Op::CreateIterResultObj { value: rv, .. }
                                | Op::EtsAsyncOp {
                                    kind: EtsAsyncKind::Resolve,
                                    arg: Some(rv),
                                } => {
                                    if ext_ret {
                                        mark_val_escaped(
                                            *rv,
                                            eiid,
                                            &mut escaped_sites,
                                            &mut esc_queue,
                                        );
                                    }
                                }
                                Op::StoreGlobal { value, .. }
                                | Op::StoreGlobalRecord { value, .. }
                                | Op::TryStoreGlobal { value, .. }
                                | Op::Throw { value }
                                | Op::EtsAsyncOp {
                                    kind: EtsAsyncKind::Reject,
                                    arg: Some(value),
                                } => {
                                    mark_val_escaped(
                                        *value,
                                        eiid,
                                        &mut escaped_sites,
                                        &mut esc_queue,
                                    );
                                }
                                Op::StoreModuleVar { index, value } => {
                                    if unk_module_slots.contains(&(ef.class_id, *index)) {
                                        mark_val_escaped(
                                            *value,
                                            eiid,
                                            &mut escaped_sites,
                                            &mut esc_queue,
                                        );
                                    }
                                }
                                Op::StoreStaticField { class, field, val } => {
                                    let slot_opt = canonical_static_field_slot(
                                        self.module,
                                        &self.links,
                                        *class,
                                        *field,
                                    );
                                    if slot_opt.is_none_or(|slot| unk_module_slots.contains(&slot))
                                    {
                                        mark_val_escaped(
                                            *val,
                                            eiid,
                                            &mut escaped_sites,
                                            &mut esc_queue,
                                        );
                                    }
                                }
                                Op::StoreProp { object, value, .. }
                                | Op::StoreOwnPropName { object, value, .. }
                                | Op::StorePropIdx { object, value, .. }
                                | Op::StoreOwnPropIdx { object, value, .. }
                                | Op::StorePropDyn { object, value, .. }
                                | Op::StoreOwnPropDyn { object, value, .. }
                                | Op::StorePrivate {
                                    obj: object, value, ..
                                }
                                | Op::DefinePrivate {
                                    obj: object, value, ..
                                }
                                | Op::StoreSuper {
                                    this_value: object,
                                    value,
                                    ..
                                }
                                | Op::StoreField {
                                    obj: object,
                                    val: value,
                                    ..
                                }
                                | Op::EtsStoreByName {
                                    obj: object,
                                    val: value,
                                    ..
                                }
                                | Op::StoreElem {
                                    arr: object,
                                    val: value,
                                    ..
                                }
                                | Op::SetObjectWithProto {
                                    proto: value,
                                    obj: object,
                                }
                                | Op::DefineMethod {
                                    object,
                                    func: value,
                                    ..
                                } => {
                                    let (dst_unk, dst_known, val_known) = {
                                        let oracle = self.oracle.borrow();
                                        (
                                            oracle.site_info_at(*object, eiid).has_unknown,
                                            oracle.known_sites_at(*object, eiid),
                                            oracle.known_sites_at(*value, eiid),
                                        )
                                    };
                                    if dst_unk {
                                        for s in val_known.iter() {
                                            if escaped_sites.insert(s) {
                                                esc_queue.push_back(s);
                                            }
                                        }
                                    }
                                    for dcs in dst_known.iter() {
                                        let is_already_esc = escaped_sites.contains(&dcs);
                                        let list = store_edges.entry(dcs).or_default();
                                        for vs in val_known.iter() {
                                            if !list.contains(&vs) {
                                                list.push(vs);
                                            }
                                            if is_already_esc && escaped_sites.insert(vs) {
                                                esc_queue.push_back(vs);
                                            }
                                        }
                                    }
                                }
                                op if crate::names::is_call_op(op) => {
                                    let Some(view) = CallSiteView::from_inst(self.module, einst)
                                    else {
                                        continue;
                                    };
                                    for &cal in self.callgraph.callees_of_call_at(eiid) {
                                        if cal.index() < n_funcs
                                            && Some(cal) != self.harness.fid
                                            && !self.active_funcs.get(cal.index())
                                            && self.module.func(cal).is_some_and(|fd| {
                                                !fd.is_external && !fd.blocks.is_empty()
                                            })
                                            && scanned_esc_funcs.set(cal.index())
                                        {
                                            let cal_ext = self
                                                .oracle
                                                .borrow()
                                                .is_func_externally_invocable(cal);
                                            ext_fn_queue.push_back((cal, cal_ext));
                                        }
                                    }
                                    let is_sum = matches!(
                                        self.compute_class(eiid, true).0,
                                        SiteClass::Summary { .. }
                                    );
                                    let unmod_ext = (!self.call_has_body_callee(eiid)
                                        || self.call_resolution_incomplete(eiid))
                                        && !is_sum
                                        && !self.reactive.is_non_host_escaping_call(eiid);
                                    if unmod_ext {
                                        if let Some(cv) = view.callee_val {
                                            mark_val_escaped(
                                                cv,
                                                eiid,
                                                &mut escaped_sites,
                                                &mut esc_queue,
                                            );
                                        }
                                        if let Some(t) = view.this_arg {
                                            mark_val_escaped(
                                                t,
                                                eiid,
                                                &mut escaped_sites,
                                                &mut esc_queue,
                                            );
                                        }
                                        if let Some(bv) = view.base_value(self.module, einst) {
                                            mark_val_escaped(
                                                bv,
                                                eiid,
                                                &mut escaped_sites,
                                                &mut esc_queue,
                                            );
                                        }
                                        for &a in view.explicit_args {
                                            mark_val_escaped(
                                                a,
                                                eiid,
                                                &mut escaped_sites,
                                                &mut esc_queue,
                                            );
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }

        let mut harness_store_edges = store_edges;
        for (src_s, mut cap_envs) in env_capture_edges {
            if cap_envs.is_empty() {
                continue;
            }
            let list = harness_store_edges.entry(src_s).or_default();
            list.append(&mut cap_envs);
            list.sort_unstable();
            list.dedup();
        }

        let has_multi_esm = self.links.has_multi_record_esm();
        for (fid, also_idx, closed) in deferred_closed_unk {
            let any_unk = closed.iter().any(|cs| {
                self.classify_local_site_escape(cs) != LocalSiteEscape::DirectOnly
                    && (!is_rung2_oracle
                        || (!self.is_variadic_args_site(cs)
                            && (!has_multi_esm || escaped_sites.contains(&cs))))
            });
            if any_unk {
                if unknown_deref_cone.set(fid.index()) {
                    unk_queue.push_back(fid);
                }
                if also_idx && unknown_index_deref_cone.set(fid.index()) {
                    unk_idx_queue.push_back(fid);
                }
            }
        }

        self.expand_backward_callers(&mut unknown_deref_cone, &mut unk_queue);
        self.expand_backward_callers(&mut unknown_index_deref_cone, &mut unk_idx_queue);
        self.expand_backward_callers(&mut imprecise_lex_cone, &mut lex_queue);

        let mut raw_copy_fwd: HashMap<InstId, Vec<InstId>> = HashMap::new();
        for &(dst_s, src_s) in &shallow_copy_edges {
            if dst_s != src_s {
                raw_copy_fwd.entry(src_s).or_default().push(dst_s);
            }
        }
        let shallow_copy_fwd: HashMap<InstId, Box<[InstId]>> = raw_copy_fwd
            .into_iter()
            .map(|(src_s, mut dsts)| {
                dsts.sort_unstable();
                dsts.dedup();
                (src_s, dsts.into_boxed_slice())
            })
            .collect();
        let unknown_shallow_srcs_set: HashSet<InstId> = unknown_shallow_srcs.into_iter().collect();

        let (cone_dag, chan_groups) = self.build_chan_group_caller_cones(raw_chan_groups);

        *self.heap_site_index.borrow_mut() = Some(HeapSiteIndex {
            by_site,
            sink_or_sum_by_site,
            cone_dag,
            chan_groups,
            site_chan_groups,
            site_sink_or_sum_chan_groups,
            harness_store_edges,
            summary_elem_edges,
            summary_elem_reach_memo: RefCell::new(HashMap::new()),
            class_def_sites,
            unknown_deref_cone,
            unknown_index_deref_cone,
            imprecise_lex_cone,
            escaped_sites,
            unknown_shallow_srcs: unknown_shallow_srcs_set,
            shallow_copy_fwd,
            is_rung2_oracle,
        });
    }

    /// Build compact Patricia bit-tree caller cones (`FuncConeDag`) for all
    /// `ChannelReaderGroup`s in `O((|V_reach| + |E_reach|) log(|V_reach| / 64))` via a
    /// single backward caller BFS, iterative Tarjan SCC condensation, and balanced
    /// pairwise tournament union (`0` recursion, `N20` deterministic).
    fn build_chan_group_caller_cones(
        &self,
        raw_chan_groups: Vec<Box<[FuncId]>>,
    ) -> (FuncConeDag, Box<[ChannelReaderGroup]>) {
        if raw_chan_groups.is_empty() {
            return (FuncConeDag::new(), Box::new([]));
        }
        let n_funcs = self.module.functions.len();
        let mut seed_funcs: Vec<FuncId> = Vec::new();
        for readers in &raw_chan_groups {
            for &fid in readers.iter() {
                if fid.index() < n_funcs {
                    seed_funcs.push(fid);
                }
            }
        }
        seed_funcs.sort_unstable();
        seed_funcs.dedup();
        if seed_funcs.is_empty() {
            let groups = raw_chan_groups
                .into_iter()
                .map(|readers| ChannelReaderGroup {
                    readers,
                    caller_cone_trie: 0,
                })
                .collect::<Vec<_>>()
                .into_boxed_slice();
            return (FuncConeDag::new(), groups);
        }

        let mut rev_req: DetHashMap<FuncId, Vec<FuncId>> = DetHashMap::default();
        if !self.require_module_edges.is_empty() {
            for (&req_iid, req_cals) in &self.require_module_edges {
                if let Some(inst) = self.module.inst(req_iid)
                    && let Some(caller_fid) = self.links.func_of_block(inst.block)
                    && caller_fid.index() < n_funcs
                    && Some(caller_fid) != self.harness.fid
                {
                    for &cal in req_cals {
                        rev_req.entry(cal).or_default().push(caller_fid);
                    }
                }
            }
            for list in rev_req.values_mut() {
                list.sort_unstable();
                list.dedup();
            }
        }

        let mut reach_id: DetHashMap<FuncId, u32> = DetHashMap::default();
        let mut v_reach: Vec<FuncId> = Vec::with_capacity(seed_funcs.len());
        let mut bfs_q: VecDeque<u32> = VecDeque::with_capacity(seed_funcs.len());
        for fid in seed_funcs {
            let id = v_reach.len() as u32;
            reach_id.insert(fid, id);
            v_reach.push(fid);
            bfs_q.push_back(id);
        }

        let mut adj: Vec<Box<[u32]>> = Vec::with_capacity(v_reach.len());
        let mut caller_fids_buf: Vec<FuncId> = Vec::new();
        let mut neighbor_ids_buf: Vec<u32> = Vec::new();
        while let Some(u) = bfs_q.pop_front() {
            let curr = v_reach[u as usize];
            caller_fids_buf.clear();
            for &call_iid in self.callgraph.callers_of(curr) {
                if let Some(inst) = self.module.inst(call_iid)
                    && let Some(caller_fid) = self.links.func_of_block(inst.block)
                    && caller_fid.index() < n_funcs
                    && Some(caller_fid) != self.harness.fid
                {
                    caller_fids_buf.push(caller_fid);
                }
            }
            if let Some(gap_callers) = self.rev_gap_callers.get(&curr) {
                for &caller_fid in gap_callers {
                    if caller_fid.index() < n_funcs && Some(caller_fid) != self.harness.fid {
                        caller_fids_buf.push(caller_fid);
                    }
                }
            }
            if let Some(req_callers) = rev_req.get(&curr) {
                caller_fids_buf.extend_from_slice(req_callers);
            }
            caller_fids_buf.sort_unstable();
            caller_fids_buf.dedup();

            neighbor_ids_buf.clear();
            for &caller_fid in &caller_fids_buf {
                let v = match reach_id.get(&caller_fid) {
                    Some(&existing) => existing,
                    None => {
                        let next = v_reach.len() as u32;
                        reach_id.insert(caller_fid, next);
                        v_reach.push(caller_fid);
                        bfs_q.push_back(next);
                        next
                    }
                };
                if v != u {
                    neighbor_ids_buf.push(v);
                }
            }
            debug_assert_eq!(adj.len(), u as usize);
            adj.push(neighbor_ids_buf.as_slice().into());
        }

        let n_reach = v_reach.len();
        let sccs = erek_ir::tarjan_scc(n_reach, |u| adj[u as usize].iter().copied());
        let mut scc_of = vec![u32::MAX; n_reach];
        for (cid, comp) in sccs.iter().enumerate() {
            let cid_u32 = cid as u32;
            for &u in comp {
                scc_of[u as usize] = cid_u32;
            }
        }

        let mut cone_dag = FuncConeDag::new();
        let num_sccs = sccs.len();
        let mut scc_trie = vec![0u32; num_sccs];
        let mut comp_fids: Vec<FuncId> = Vec::new();
        let mut out_sccs: Vec<u32> = Vec::new();
        let mut to_union: Vec<u32> = Vec::new();
        let mut tournament_scratch: Vec<u32> = Vec::new();

        for (cid, comp) in sccs.iter().enumerate() {
            comp_fids.clear();
            out_sccs.clear();
            for &u in comp {
                comp_fids.push(v_reach[u as usize]);
                for &w in adj[u as usize].iter() {
                    let wc = scc_of[w as usize];
                    if wc != cid as u32 {
                        debug_assert!((wc as usize) < cid);
                        out_sccs.push(wc);
                    }
                }
            }
            comp_fids.sort_unstable();
            out_sccs.sort_unstable();
            out_sccs.dedup();

            to_union.clear();
            let mut i = 0usize;
            while i < comp_fids.len() {
                let chunk = comp_fids[i].raw() >> 6;
                let mut mask = 1u64 << (comp_fids[i].raw() & 63);
                i += 1;
                while i < comp_fids.len() && (comp_fids[i].raw() >> 6) == chunk {
                    mask |= 1u64 << (comp_fids[i].raw() & 63);
                    i += 1;
                }
                to_union.push(cone_dag.intern_leaf(chunk, mask));
            }
            for &wc in &out_sccs {
                let tr = scc_trie[wc as usize];
                if tr != 0 {
                    to_union.push(tr);
                }
            }
            scc_trie[cid] = cone_dag.union_many(&to_union, &mut tournament_scratch);
        }

        let mut chan_groups: Vec<ChannelReaderGroup> = Vec::with_capacity(raw_chan_groups.len());
        for readers in raw_chan_groups {
            to_union.clear();
            for &rfid in readers.iter() {
                if let Some(&u) = reach_id.get(&rfid) {
                    let tr = scc_trie[scc_of[u as usize] as usize];
                    if tr != 0 {
                        to_union.push(tr);
                    }
                }
            }
            let caller_cone_trie = cone_dag.union_many(&to_union, &mut tournament_scratch);
            chan_groups.push(ChannelReaderGroup {
                readers,
                caller_cone_trie,
            });
        }
        cone_dag.drop_build_caches();
        (cone_dag, chan_groups.into_boxed_slice())
    }

    fn ensure_direct_heap_site_cone(&self, site: InstId) -> bool {
        let has_direct = self
            .heap_site_index
            .borrow()
            .as_ref()
            .is_some_and(|idx| idx.by_site.contains_key(&site));
        if !has_direct {
            return false;
        }
        if self.heap_site_cone.borrow().contains_key(&site) {
            return true;
        }
        let n_funcs = self.module.functions.len();
        let mut reach = FuncBitSet::new(n_funcs);
        let mut fn_queue = VecDeque::new();
        {
            let idx_borrow = self.heap_site_index.borrow();
            if let Some(funcs) = idx_borrow.as_ref().and_then(|idx| idx.by_site.get(&site)) {
                for &fid in funcs {
                    if fid.index() < n_funcs && reach.set(fid.index()) {
                        fn_queue.push_back(fid);
                    }
                }
            }
        }
        self.expand_backward_callers(&mut reach, &mut fn_queue);
        self.heap_site_cone.borrow_mut().insert(site, reach);
        true
    }

    pub(super) fn explicit_callee_uses_heap_site(&self, site: InstId, callee: FuncId) -> bool {
        self.ensure_heap_site_index();
        if self
            .heap_site_index
            .borrow()
            .as_ref()
            .is_some_and(|idx| idx.site_chan_group_cone_has(site, callee))
        {
            return true;
        }
        if !self.ensure_direct_heap_site_cone(site) {
            return false;
        }
        self.heap_site_cone
            .borrow()
            .get(&site)
            .is_some_and(|r| r.get(callee.index()))
    }

    pub(super) fn heap_site_cone_intersects(&self, site: InstId, target: &FuncBitSet) -> bool {
        self.ensure_heap_site_index();
        if self
            .heap_site_index
            .borrow()
            .as_ref()
            .is_some_and(|idx| idx.site_chan_group_cone_intersects(site, target))
        {
            return true;
        }
        if !self.ensure_direct_heap_site_cone(site) {
            return false;
        }
        self.heap_site_cone
            .borrow()
            .get(&site)
            .is_some_and(|r| r.intersects(target))
    }

    pub(super) fn or_with_heap_site_cone(&self, site: InstId, dst: &mut FuncBitSet) {
        self.ensure_heap_site_index();
        {
            let idx_borrow = self.heap_site_index.borrow();
            if let Some(idx) = idx_borrow.as_ref() {
                idx.or_site_chan_group_cones(site, dst);
            }
        }
        if self.ensure_direct_heap_site_cone(site)
            && let Some(r) = self.heap_site_cone.borrow().get(&site)
        {
            dst.or_with(r);
        }
    }

    pub(super) fn for_each_heap_site_cone_in(
        &self,
        site: InstId,
        mask: &FuncBitSet,
        mut f: impl FnMut(usize),
    ) {
        if mask.is_empty() {
            return;
        }
        self.ensure_heap_site_index();
        {
            let idx_borrow = self.heap_site_index.borrow();
            if let Some(idx) = idx_borrow.as_ref()
                && let Some(groups) = idx.site_chan_groups.get(&site)
            {
                let slice = groups.as_slice();
                if let [gid] = *slice {
                    if let Some(grp) = idx.chan_groups.get(gid as usize) {
                        idx.cone_dag.for_each_roots_in_bitset(
                            &[grp.caller_cone_trie],
                            mask,
                            &mut f,
                        );
                    }
                } else if !slice.is_empty() {
                    let mut roots: Vec<u32> = Vec::with_capacity(slice.len());
                    for &gid in slice {
                        if let Some(grp) = idx.chan_groups.get(gid as usize)
                            && grp.caller_cone_trie != 0
                        {
                            roots.push(grp.caller_cone_trie);
                        }
                    }
                    idx.cone_dag.for_each_roots_in_bitset(&roots, mask, &mut f);
                }
            }
        }
        if self.ensure_direct_heap_site_cone(site) {
            let cone_borrow = self.heap_site_cone.borrow();
            if let Some(r) = cone_borrow.get(&site) {
                r.for_each_in(mask, &mut f);
            }
        }
    }

    fn ensure_direct_sink_or_sum_site_cone(&self, site: InstId) -> bool {
        let has_direct = self
            .heap_site_index
            .borrow()
            .as_ref()
            .is_some_and(|idx| idx.sink_or_sum_by_site.contains_key(&site));
        if !has_direct {
            return false;
        }
        if self.sink_or_sum_site_cone.borrow().contains_key(&site) {
            return true;
        }
        let n_funcs = self.module.functions.len();
        let mut reach = FuncBitSet::new(n_funcs);
        let mut fn_queue = VecDeque::new();
        {
            let idx_borrow = self.heap_site_index.borrow();
            if let Some(funcs) = idx_borrow
                .as_ref()
                .and_then(|idx| idx.sink_or_sum_by_site.get(&site))
            {
                for &fid in funcs {
                    if fid.index() < n_funcs && reach.set(fid.index()) {
                        fn_queue.push_back(fid);
                    }
                }
            }
        }
        self.expand_backward_callers(&mut reach, &mut fn_queue);
        self.sink_or_sum_site_cone.borrow_mut().insert(site, reach);
        true
    }

    pub(super) fn callee_passes_site_to_sink_or_summary(
        &self,
        site: InstId,
        callee: FuncId,
    ) -> bool {
        self.ensure_heap_site_index();
        if self
            .heap_site_index
            .borrow()
            .as_ref()
            .is_some_and(|idx| idx.site_sink_or_sum_chan_group_cone_has(site, callee))
        {
            return true;
        }
        if !self.ensure_direct_sink_or_sum_site_cone(site) {
            return false;
        }
        self.sink_or_sum_site_cone
            .borrow()
            .get(&site)
            .is_some_and(|r| r.get(callee.index()))
    }

    pub(super) fn sink_or_sum_site_cone_intersects(
        &self,
        site: InstId,
        target: &FuncBitSet,
    ) -> bool {
        self.ensure_heap_site_index();
        if self
            .heap_site_index
            .borrow()
            .as_ref()
            .is_some_and(|idx| idx.site_sink_or_sum_chan_group_cone_intersects(site, target))
        {
            return true;
        }
        if !self.ensure_direct_sink_or_sum_site_cone(site) {
            return false;
        }
        self.sink_or_sum_site_cone
            .borrow()
            .get(&site)
            .is_some_and(|r| r.intersects(target))
    }

    pub(super) fn or_with_sink_or_sum_site_cone(&self, site: InstId, dst: &mut FuncBitSet) {
        self.ensure_heap_site_index();
        {
            let idx_borrow = self.heap_site_index.borrow();
            if let Some(idx) = idx_borrow.as_ref() {
                idx.or_site_sink_or_sum_chan_group_cones(site, dst);
            }
        }
        if self.ensure_direct_sink_or_sum_site_cone(site)
            && let Some(r) = self.sink_or_sum_site_cone.borrow().get(&site)
        {
            dst.or_with(r);
        }
    }
}

fn merge_sorted_group_ids(dst: &mut Vec<u32>, src: &[u32]) {
    if src.is_empty() {
        return;
    }
    if dst.is_empty() {
        dst.extend_from_slice(src);
        return;
    }
    if src.iter().all(|g| dst.binary_search(g).is_ok()) {
        return;
    }
    let mut merged = Vec::with_capacity(dst.len() + src.len());
    let (mut di, mut si) = (0usize, 0usize);
    while di < dst.len() && si < src.len() {
        match dst[di].cmp(&src[si]) {
            std::cmp::Ordering::Less => {
                merged.push(dst[di]);
                di += 1;
            }
            std::cmp::Ordering::Greater => {
                merged.push(src[si]);
                si += 1;
            }
            std::cmp::Ordering::Equal => {
                merged.push(dst[di]);
                di += 1;
                si += 1;
            }
        }
    }
    if di < dst.len() {
        merged.extend_from_slice(&dst[di..]);
    }
    if si < src.len() {
        merged.extend_from_slice(&src[si..]);
    }
    *dst = merged;
}

/// Propagate container channel-reader group IDs (`site_chan_groups[container]`)
/// forward across `summary_elem_edges` (`container -> element`) in linear
/// condensed-DAG order via iterative Tarjan's SCC without expanding `FuncId`s.
pub(super) fn propagate_summary_elem_chan_groups(
    summary_elem_edges: &HashMap<InstId, Box<[InstId]>>,
    site_chan_groups: &mut DetHashMap<InstId, ChanGroupList>,
) {
    if summary_elem_edges.is_empty() || site_chan_groups.is_empty() {
        return;
    }
    let mut nodes: Vec<InstId> = Vec::with_capacity(summary_elem_edges.len() * 2);
    let mut any_seed = false;
    for (&u, targets) in summary_elem_edges {
        if !any_seed && site_chan_groups.contains_key(&u) {
            any_seed = true;
        }
        nodes.push(u);
        nodes.extend_from_slice(targets);
    }
    if !any_seed {
        return;
    }
    nodes.sort_unstable();
    nodes.dedup();
    let n = nodes.len();
    if n == 0 {
        return;
    }

    let mut adj: Vec<Box<[u32]>> = vec![Box::new([]); n];
    for (ui, &u) in nodes.iter().enumerate() {
        if let Some(targets) = summary_elem_edges.get(&u) {
            let mut mapped = Vec::with_capacity(targets.len());
            for &v in targets.iter() {
                if let Ok(vi) = nodes.binary_search(&v) {
                    mapped.push(vi as u32);
                }
            }
            adj[ui] = mapped.into_boxed_slice();
        }
    }

    let sccs = erek_ir::tarjan_scc(n, |u| adj[u as usize].iter().copied());
    let mut scc_of = vec![u32::MAX; n];
    for (cid, comp) in sccs.iter().enumerate() {
        let cid_u32 = cid as u32;
        for &w_u32 in comp {
            scc_of[w_u32 as usize] = cid_u32;
        }
    }

    let num_sccs = sccs.len();
    let mut scc_groups: Vec<Vec<u32>> = Vec::with_capacity(num_sccs);
    for comp in &sccs {
        let mut g = Vec::new();
        for &u_u32 in comp {
            if let Some(existing) = site_chan_groups.get(&nodes[u_u32 as usize]) {
                g.extend_from_slice(existing.as_slice());
            }
        }
        g.sort_unstable();
        g.dedup();
        scc_groups.push(g);
    }

    let mut out_sccs: Vec<u32> = Vec::new();
    for c in (0..num_sccs).rev() {
        if scc_groups[c].is_empty() {
            continue;
        }
        out_sccs.clear();
        for &u_u32 in &sccs[c] {
            for &w_u32 in adj[u_u32 as usize].iter() {
                let wc = scc_of[w_u32 as usize];
                if wc != c as u32 {
                    debug_assert!((wc as usize) < c);
                    out_sccs.push(wc);
                }
            }
        }
        out_sccs.sort_unstable();
        out_sccs.dedup();
        let (lower, upper) = scc_groups.split_at_mut(c);
        let src = &upper[0];
        for &wc in &out_sccs {
            merge_sorted_group_ids(&mut lower[wc as usize], src);
        }
    }

    for (comp, groups) in sccs.into_iter().zip(scc_groups) {
        if groups.is_empty() {
            continue;
        }
        for &u_u32 in &comp {
            site_chan_groups
                .entry(nodes[u_u32 as usize])
                .or_default()
                .merge_sorted(&groups);
        }
    }
}
