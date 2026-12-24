//! CFG-exact dominated static cast analysis ([`DominatedStaticCasts`]) and
//! compiler-synthesized type-erasure bridge verification
//! ([`verify_static_erasure_bridge`]) for [`crate::Dialect::StaticArkTS`] (`#146`).

use std::collections::HashMap;

use crate::cfg::{ExceptionHandlerMap, SplitValueDom};
use crate::collections::{DetHashMap, DetHashSet, det_hash_map_with_capacity};
use crate::consts::ConstView;
use crate::function::{FunctionData, ValueDef};
use crate::id::{BlockId, ClassId, FuncId, InstId, ValueId};
use crate::module::{Dialect, FunctionKind, Modifiers, Module, StaticCallableRole};
use crate::op::{Op, StaticScalarTy};
use crate::ty::{ArrayVariance, StaticTy, StaticTypeIndex, Ty};

/// Inline capacity of the minimal incomparable proven [`ClassId`] bound
/// antichain maintained per SSA root value (`0` heap allocations, `Copy` undo
/// log entries).
const MAX_PROVEN_BOUNDS: usize = 8;

/// Dominated static reference-cast and non-null fact proven along every
/// reaching path to a program point (`#146`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProvenStaticCast {
    /// Narrowest / most-recently strengthened proven reference [`ClassId`]
    /// established by a dominating [`Op::CheckCast`] (`None` when only
    /// non-nullness was established via [`Op::EtsNullCheck`]).
    ///
    /// When multiple incomparable interface bounds hold simultaneously, query
    /// [`DominatedStaticCasts::proves_class_at_block_entry`] to test against
    /// the bounded proven antichain.
    pub target: Option<ClassId>,
    /// Whether the value is proven non-`nullptr` (not `undefined`) along every
    /// reaching path.
    pub non_null: bool,
}

#[derive(Clone, Copy, Debug)]
struct ProvenBounds {
    items: [ClassId; MAX_PROVEN_BOUNDS],
    len: u8,
}

impl ProvenBounds {
    const EMPTY: Self = Self {
        items: [ClassId::new(0); MAX_PROVEN_BOUNDS],
        len: 0,
    };

    #[inline]
    fn as_slice(&self) -> &[ClassId] {
        &self.items[..self.len as usize]
    }

    /// Strengthen this antichain with a newly proven `target` bound, returning
    /// `(updated_bounds, next_primary_target)`.
    ///
    /// If `self` is full (`MAX_PROVEN_BOUNDS = 8`) and `target` is pairwise
    /// incomparable with all `8` active bounds, evicts the oldest bound at slot
    /// `0` and appends `target` (sound conservative cap with zero heap traffic).
    fn strengthen(&self, types: &StaticTypeIndex, target: ClassId) -> (Self, Option<ClassId>) {
        let cur = self.as_slice();
        if cur
            .iter()
            .any(|&b| types.is_class_subtype(b, target, ArrayVariance::Covariant))
        {
            return (*self, None);
        }

        let mut next = Self::EMPTY;
        for &b in cur {
            if !types.is_class_subtype(target, b, ArrayVariance::Covariant) {
                next.items[next.len as usize] = b;
                next.len += 1;
            }
        }
        if (next.len as usize) < MAX_PROVEN_BOUNDS {
            next.items[next.len as usize] = target;
            next.len += 1;
        } else {
            next.items.copy_within(1..MAX_PROVEN_BOUNDS, 0);
            next.items[MAX_PROVEN_BOUNDS - 1] = target;
        }
        (next, Some(target))
    }
}

impl PartialEq for ProvenBounds {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len && self.as_slice() == other.as_slice()
    }
}

impl Eq for ProvenBounds {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ActiveCastState {
    bounds: ProvenBounds,
    primary_target: Option<ClassId>,
    non_null: bool,
}

impl ActiveCastState {
    #[inline]
    const fn to_proven_cast(self) -> ProvenStaticCast {
        ProvenStaticCast {
            target: self.primary_target,
            non_null: self.non_null,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ProvenSegment {
    start_tin: u32,
    end_tin: u32,
    state: ActiveCastState,
}

struct DomWalkFrame {
    pt: usize,
    tout: u32,
    child_idx: usize,
    undo_mark: usize,
}

/// Exception-split-exact (`SplitValueDom`) dominated static cast and non-null
/// guard analysis for one function (`#146`).
///
/// Walks the pre-throw / post-normal-exit `SplitValueDom` immediate-dominator
/// tree iteratively with an undo log so facts established by [`Op::CheckCast`]
/// or [`Op::EtsNullCheck`] inside a protected `try` block at or after its first
/// potentially throwing instruction are **never** visible to exceptional catch
/// handlers, while remaining visible to subsequent instructions in the same
/// block and to post-normal-exit dominated blocks.
#[derive(Clone, Debug, Default)]
pub struct DominatedStaticCasts {
    redundant_casts: DetHashSet<InstId>,
    block_entry_tin: DetHashMap<BlockId, u32>,
    carrier_roots: DetHashMap<ValueId, ValueId>,
    val_segments: DetHashMap<ValueId, Box<[ProvenSegment]>>,
}

struct CompressedValueRoots {
    roots: DetHashMap<ValueId, ValueId>,
    saw_cycle: bool,
}

/// Path-compress a single-parent (`out-degree <= 1`) SSA value alias map in
/// strict `O(|keys|)` time with zero recursion and `O(chain_len)` scratch
/// cleanup (never calling `HashMap::clear()` inside per-key loops).
///
/// Any unreachable malformed cycle breaks deterministically at the minimum
/// [`ValueId`] on that cycle (`N20`).
fn compress_value_roots(
    keys: &[ValueId],
    parents: &DetHashMap<ValueId, ValueId>,
) -> CompressedValueRoots {
    let mut resolved: DetHashMap<ValueId, ValueId> = det_hash_map_with_capacity(keys.len());
    let mut chain: Vec<ValueId> = Vec::new();
    let mut in_chain: DetHashMap<ValueId, usize> = DetHashMap::default();
    let mut saw_cycle = false;

    for &start in keys {
        if resolved.contains_key(&start) {
            continue;
        }
        let mut cur = start;

        let root = loop {
            if let Some(&known) = resolved.get(&cur) {
                break known;
            }
            if let Some(&cyc_idx) = in_chain.get(&cur) {
                saw_cycle = true;
                let min_vid = chain[cyc_idx..].iter().copied().min().unwrap_or(cur);
                break min_vid;
            }
            if let Some(&next) = parents.get(&cur) {
                in_chain.insert(cur, chain.len());
                chain.push(cur);
                cur = next;
            } else {
                break cur;
            }
        };

        for &node in &chain {
            in_chain.remove(&node);
            resolved.insert(node, root);
        }
        chain.clear();
    }

    resolved.retain(|&k, &mut v| k != v);
    CompressedValueRoots {
        roots: resolved,
        saw_cycle,
    }
}

#[inline]
fn emit_proven_segment(
    segments: &mut Vec<ProvenSegment>,
    start_tin: u32,
    end_tin_excl: u32,
    state: ActiveCastState,
) {
    if start_tin >= end_tin_excl {
        return;
    }
    let end_incl = end_tin_excl - 1;
    if let Some(last) = segments.last_mut()
        && last.end_tin.saturating_add(1) == start_tin
        && last.state == state
    {
        last.end_tin = end_incl;
        return;
    }
    segments.push(ProvenSegment {
        start_tin,
        end_tin: end_incl,
        state,
    });
}

struct CastWalkState<'a> {
    module: &'a Module,
    types: &'a StaticTypeIndex,
    func_blocks: &'a [BlockId],
    vdom: &'a SplitValueDom,
    mov_roots: &'a DetHashMap<ValueId, ValueId>,
    carrier_roots: &'a DetHashMap<ValueId, ValueId>,
    active_map: DetHashMap<ValueId, (ActiveCastState, u32)>,
    undo_log: Vec<(ValueId, Option<ActiveCastState>)>,
    val_segments: DetHashMap<ValueId, Vec<ProvenSegment>>,
    redundant_casts: DetHashSet<InstId>,
}

impl CastWalkState<'_> {
    #[inline]
    fn mov_root_of(&self, val: ValueId) -> ValueId {
        self.mov_roots.get(&val).copied().unwrap_or(val)
    }

    #[inline]
    fn carrier_root_of(&self, val: ValueId) -> ValueId {
        self.carrier_roots.get(&val).copied().unwrap_or(val)
    }

    fn set_active_state(
        &mut self,
        root_val: ValueId,
        next_state_opt: Option<ActiveCastState>,
        at_tin: u32,
    ) {
        match next_state_opt {
            Some(next_state) => match self.active_map.get_mut(&root_val) {
                Some((cur_state, start_tin)) => {
                    if *cur_state != next_state {
                        emit_proven_segment(
                            self.val_segments.entry(root_val).or_default(),
                            *start_tin,
                            at_tin,
                            *cur_state,
                        );
                        *cur_state = next_state;
                        *start_tin = at_tin;
                    }
                }
                None => {
                    self.active_map.insert(root_val, (next_state, at_tin));
                }
            },
            None => {
                if let Some((old_state, start_tin)) = self.active_map.remove(&root_val) {
                    emit_proven_segment(
                        self.val_segments.entry(root_val).or_default(),
                        start_tin,
                        at_tin,
                        old_state,
                    );
                }
            }
        }
    }

    fn process_split_point_insts(&mut self, pt: usize, change_tin: u32) {
        let n = self.func_blocks.len();
        let (b_idx, is_norm_half) = if pt < n {
            (pt, false)
        } else {
            let Some(bi) = self.vdom.split_block_of_norm_pt(pt) else {
                return;
            };
            (bi, true)
        };
        let Some(block) = self.module.block(self.func_blocks[b_idx]) else {
            return;
        };
        let insts = block.insts.as_slice();
        let slice = if is_norm_half {
            let split_at = self.vdom.first_throw_pos[b_idx].min(insts.len());
            &insts[split_at..]
        } else if self.vdom.norm_pt(b_idx) != b_idx {
            let split_at = self.vdom.first_throw_pos[b_idx].min(insts.len());
            &insts[..split_at]
        } else {
            insts
        };

        for &inst_id in slice {
            let Some(inst) = self.module.inst(inst_id) else {
                continue;
            };
            match &inst.op {
                Op::CheckCast {
                    val,
                    target,
                    non_null,
                } => {
                    let mov_peeled = self.mov_root_of(*val);
                    let root_val = self.carrier_root_of(*val);
                    let cur_opt = self.active_map.get(&root_val).map(|(s, _)| *s);
                    let active_non_null = cur_opt.is_some_and(|s| s.non_null);

                    let target_ty = Ty::Static(StaticTy::Reference(*target));
                    let bound_proves = cur_opt.is_some_and(|s| {
                        s.bounds.as_slice().iter().any(|&b| {
                            self.types
                                .is_class_subtype(b, *target, ArrayVariance::Covariant)
                        })
                    });
                    let ty_proves = |v: ValueId| -> bool {
                        self.module.value(v).is_some_and(|vd| {
                            self.types
                                .is_ty_subtype(&vd.ty, &target_ty, ArrayVariance::Covariant)
                        })
                    };
                    let proves_target = bound_proves
                        || ty_proves(*val)
                        || ty_proves(mov_peeled)
                        || ty_proves(root_val);

                    if proves_target && (!*non_null || active_non_null) {
                        self.redundant_casts.insert(inst_id);
                    }

                    let prev_bounds = cur_opt.map_or(ProvenBounds::EMPTY, |s| s.bounds);
                    let (next_bounds, strengthened_primary) =
                        prev_bounds.strengthen(self.types, *target);
                    let next_primary = strengthened_primary
                        .or_else(|| cur_opt.and_then(|s| s.primary_target))
                        .or(Some(*target));
                    let next_state = ActiveCastState {
                        bounds: next_bounds,
                        primary_target: next_primary,
                        non_null: active_non_null || *non_null,
                    };
                    if cur_opt != Some(next_state) {
                        self.undo_log.push((root_val, cur_opt));
                        self.set_active_state(root_val, Some(next_state), change_tin);
                    }
                }
                Op::EtsNullCheck { val } => {
                    let root_val = self.carrier_root_of(*val);
                    let cur_opt = self.active_map.get(&root_val).map(|(s, _)| *s);
                    if cur_opt.is_some_and(|s| s.non_null) {
                        self.redundant_casts.insert(inst_id);
                    }
                    let next_state = match cur_opt {
                        Some(mut s) => {
                            s.non_null = true;
                            s
                        }
                        None => ActiveCastState {
                            bounds: ProvenBounds::EMPTY,
                            primary_target: None,
                            non_null: true,
                        },
                    };
                    if cur_opt != Some(next_state) {
                        self.undo_log.push((root_val, cur_opt));
                        self.set_active_state(root_val, Some(next_state), change_tin);
                    }
                }
                _ => {}
            }
        }
    }
}

impl DominatedStaticCasts {
    /// Analyze dominated [`Op::CheckCast`] and [`Op::EtsNullCheck`] facts across
    /// `func_id` using `SplitValueDom` (`O(B + I)` dominator-tree walk and
    /// memory, zero recursion; `ProvenBounds` stores at most `8`
    /// pairwise-incomparable bounds per SSA root value, performing up to `27`
    /// subtype checks per [`Op::CheckCast`]: `<= 3` SSA-type checks + `<= 8`
    /// redundancy checks + `<= 16` antichain insertion/pruning checks).
    #[must_use]
    pub fn analyze(module: &Module, types: &StaticTypeIndex, func_id: FuncId) -> Self {
        let Some(func) = module.func(func_id) else {
            return Self::default();
        };
        if func.blocks.is_empty() {
            return Self::default();
        }
        let Some(exc_map) = ExceptionHandlerMap::build(module, func_id) else {
            return Self::default();
        };

        let n = func.blocks.len();
        let mut block_to_idx: HashMap<BlockId, usize> = HashMap::with_capacity(n);
        let mut mov_keys: Vec<ValueId> = Vec::new();
        let mut mov_parents: DetHashMap<ValueId, ValueId> = DetHashMap::default();
        let mut carrier_keys: Vec<ValueId> = Vec::new();
        let mut carrier_parents: DetHashMap<ValueId, ValueId> = DetHashMap::default();

        for (idx, &bb) in func.blocks.iter().enumerate() {
            block_to_idx.entry(bb).or_insert(idx);
            if let Some(block) = module.block(bb) {
                for &iid in &block.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    let Some(res) = inst.result else {
                        continue;
                    };
                    match &inst.op {
                        Op::Mov { src } => {
                            if mov_parents.insert(res, *src).is_none() {
                                mov_keys.push(res);
                            }
                            if carrier_parents.insert(res, *src).is_none() {
                                carrier_keys.push(res);
                            }
                        }
                        Op::CheckCast { val, .. }
                            if carrier_parents.insert(res, *val).is_none() =>
                        {
                            carrier_keys.push(res);
                        }
                        _ => {}
                    }
                }
            }
        }

        let mov_roots = compress_value_roots(&mov_keys, &mov_parents).roots;
        drop(mov_keys);
        drop(mov_parents);
        let carrier_roots = compress_value_roots(&carrier_keys, &carrier_parents).roots;
        drop(carrier_keys);
        drop(carrier_parents);

        let vdom = SplitValueDom::compute(module, &func.blocks, &block_to_idx, &exc_map);
        let Some((root_tin, root_tout)) = vdom.pt_tin_tout(0) else {
            return Self::default();
        };

        let mut block_entry_tin: DetHashMap<BlockId, u32> = det_hash_map_with_capacity(n);
        for (bi, &bb) in func.blocks.iter().enumerate() {
            if let Some((tin, _)) = vdom.pt_tin_tout(vdom.entry_pt(bi)) {
                block_entry_tin.entry(bb).or_insert(tin);
            }
        }

        let mut state = CastWalkState {
            module,
            types,
            func_blocks: &func.blocks,
            vdom: &vdom,
            mov_roots: &mov_roots,
            carrier_roots: &carrier_roots,
            active_map: DetHashMap::default(),
            undo_log: Vec::new(),
            val_segments: DetHashMap::default(),
            redundant_casts: DetHashSet::default(),
        };

        state.process_split_point_insts(0, root_tin.saturating_add(1));
        let mut dom_stack: Vec<DomWalkFrame> = vec![DomWalkFrame {
            pt: 0,
            tout: root_tout,
            child_idx: 0,
            undo_mark: 0,
        }];

        while let Some(frame) = dom_stack.last_mut() {
            let children = vdom.dom_children(frame.pt);
            if frame.child_idx < children.len() {
                let child_pt = children[frame.child_idx] as usize;
                frame.child_idx += 1;
                let Some((c_tin, c_tout)) = vdom.pt_tin_tout(child_pt) else {
                    continue;
                };
                let undo_mark = state.undo_log.len();
                state.process_split_point_insts(child_pt, c_tin.saturating_add(1));
                dom_stack.push(DomWalkFrame {
                    pt: child_pt,
                    tout: c_tout,
                    child_idx: 0,
                    undo_mark,
                });
            } else {
                let Some(finished) = dom_stack.pop() else {
                    break;
                };
                let rollback_tin = finished.tout.saturating_add(1);
                while state.undo_log.len() > finished.undo_mark {
                    if let Some((root_val, prev_opt)) = state.undo_log.pop() {
                        state.set_active_state(root_val, prev_opt, rollback_tin);
                    }
                }
            }
        }

        let mut val_segments: DetHashMap<ValueId, Box<[ProvenSegment]>> =
            det_hash_map_with_capacity(state.val_segments.len());
        for (v, segs) in state.val_segments {
            if !segs.is_empty() {
                val_segments.insert(v, segs.into_boxed_slice());
            }
        }

        Self {
            redundant_casts: state.redundant_casts,
            block_entry_tin,
            carrier_roots,
            val_segments,
        }
    }

    /// Return `true` iff `inst_id` is an [`Op::CheckCast`] or [`Op::EtsNullCheck`]
    /// proven redundant at its program point.
    #[must_use]
    #[inline]
    pub fn is_redundant_check(&self, inst_id: InstId) -> bool {
        self.redundant_casts.contains(&inst_id)
    }

    fn segment_at(&self, block_id: BlockId, val: ValueId) -> Option<&ProvenSegment> {
        let &q_tin = self.block_entry_tin.get(&block_id)?;
        let root = self.carrier_roots.get(&val).copied().unwrap_or(val);
        let segs = self.val_segments.get(&root)?;
        let idx = segs.partition_point(|seg| seg.start_tin <= q_tin);
        let cand = segs.get(idx.checked_sub(1)?)?;
        (q_tin <= cand.end_tin).then_some(cand)
    }

    /// Dominated [`ProvenStaticCast`] proven for `val` (or its [`Op::Mov`] /
    /// [`Op::CheckCast`] root carrier) at the entry of `block_id`, or `None` if
    /// `block_id` is unreachable/foreign or no dominating cast/null-check holds.
    #[must_use]
    pub fn proven_at_block_entry(
        &self,
        block_id: BlockId,
        val: ValueId,
    ) -> Option<ProvenStaticCast> {
        self.segment_at(block_id, val)
            .map(|seg| seg.state.to_proven_cast())
    }

    /// Return `true` iff the dominated bound antichain proven for `val` at the
    /// entry of `block_id` covariantly proves `target` (preserving up to `8`
    /// simultaneously proven incomparable interface bounds).
    #[must_use]
    pub fn proves_class_at_block_entry(
        &self,
        types: &StaticTypeIndex,
        block_id: BlockId,
        val: ValueId,
        target: ClassId,
    ) -> bool {
        let Some(seg) = self.segment_at(block_id, val) else {
            return false;
        };
        seg.state
            .bounds
            .as_slice()
            .iter()
            .any(|&b| types.is_class_subtype(b, target, ArrayVariance::Covariant))
    }
}

/// Verified forwarding target of a compiler-synthesized [`Dialect::StaticArkTS`]
/// type-erasure bridge method (`#146`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifiedStaticErasureBridge {
    /// Underlying specialized target method forwarded to by the erasure bridge.
    pub target_func: FuncId,
}

#[inline]
fn is_ctor_or_static_init(module: &Module, fd: &FunctionData) -> bool {
    if fd.kind == FunctionKind::Constructor || fd.role.is_singleton_init() {
        return true;
    }
    let Some(name_bytes) = module
        .sym
        .as_str(fd.name)
        .map(str::as_bytes)
        .or_else(|| module.sym.raw_mutf8(fd.name))
    else {
        return false;
    };
    name_bytes == b"<ctor>"
        || name_bytes
            .strip_prefix(b"<c")
            .is_some_and(|rest| rest == b"ctor>")
}

fn resolve_func_param_tys(
    module: &Module,
    types: &StaticTypeIndex,
    fd: &FunctionData,
    expected_total_slots: usize,
    require_exact_sig: bool,
) -> Option<Vec<Ty>> {
    if !fd.params.is_empty() && fd.params.len() != expected_total_slots {
        return None;
    }

    if let Some(sig) = &fd.sig {
        sig.return_ty.as_ref()?;
        let param_tys = if sig.param_tys.len() == expected_total_slots {
            sig.param_tys.clone()
        } else if !require_exact_sig
            && fd.frame_abi.slots.implicit_count() == 1
            && fd.frame_abi.slots.this
            && sig.param_tys.len().saturating_add(1) == expected_total_slots
            && !matches!(
                sig.param_tys.first(),
                Some(Ty::Static(StaticTy::Reference(c)))
                    if is_exact_invariant_class(types, *c, fd.class_id)
            )
        {
            let mut tys = Vec::with_capacity(expected_total_slots);
            tys.push(Ty::Static(StaticTy::Reference(fd.class_id)));
            tys.extend(sig.param_tys.iter().cloned());
            tys
        } else {
            return None;
        };

        if !fd.params.is_empty() {
            for (vid, sig_ty) in fd.params.iter().zip(param_tys.iter()) {
                let param_ty = &module.value(*vid)?.ty;
                if !is_exact_invariant_ty(types, param_ty, sig_ty) {
                    return None;
                }
            }
        }
        return Some(param_tys);
    }

    if require_exact_sig || fd.params.is_empty() {
        return None;
    }

    let mut tys = Vec::with_capacity(expected_total_slots);
    for &vid in &fd.params {
        tys.push(module.value(vid)?.ty.clone());
    }
    Some(tys)
}

fn resolve_bridge_return_ty(
    module: &Module,
    fd: &FunctionData,
    ret_operand: Option<ValueId>,
) -> Option<Ty> {
    if let Some(sig) = &fd.sig {
        return sig.return_ty.clone();
    }
    match ret_operand {
        None => Some(Ty::Static(StaticTy::Void)),
        Some(vid) => Some(module.value(vid)?.ty.clone()),
    }
}

fn resolve_target_return_ty(
    module: &Module,
    target_fd: &FunctionData,
    call_result_vid: ValueId,
) -> Option<Ty> {
    if let Some(sig) = &target_fd.sig {
        return sig.return_ty.clone();
    }
    if target_fd.is_bodyless() {
        return None;
    }
    Some(module.value(call_result_vid)?.ty.clone())
}

#[inline]
fn is_exact_invariant_class(types: &StaticTypeIndex, a: ClassId, b: ClassId) -> bool {
    types.is_class_subtype(a, b, ArrayVariance::Invariant)
        && types.is_class_subtype(b, a, ArrayVariance::Invariant)
}

#[inline]
fn is_exact_invariant_ty(types: &StaticTypeIndex, a: &Ty, b: &Ty) -> bool {
    types.is_ty_subtype(a, b, ArrayVariance::Invariant)
        && types.is_ty_subtype(b, a, ArrayVariance::Invariant)
}

#[inline]
fn is_stdlib_unbox_method_name(name: &str, scalar: StaticScalarTy) -> bool {
    if name == "unboxed" {
        return true;
    }
    match scalar {
        StaticScalarTy::U1 => matches!(name, "toBoolean" | "booleanValue"),
        StaticScalarTy::I8 => matches!(name, "toByte" | "byteValue"),
        StaticScalarTy::U8 => matches!(name, "toUByte" | "ubyteValue"),
        StaticScalarTy::I16 => matches!(name, "toShort" | "shortValue"),
        StaticScalarTy::U16 => {
            matches!(name, "toChar" | "charValue" | "toUShort" | "ushortValue")
        }
        StaticScalarTy::I32 => matches!(name, "toInt" | "intValue"),
        StaticScalarTy::U32 => matches!(name, "toUInt" | "uintValue"),
        StaticScalarTy::I64 => matches!(name, "toLong" | "longValue"),
        StaticScalarTy::U64 => matches!(name, "toULong" | "ulongValue"),
        StaticScalarTy::F32 => matches!(name, "toFloat" | "floatValue"),
        StaticScalarTy::F64 => matches!(name, "toDouble" | "doubleValue"),
    }
}

/// Validate that `unbox_callee` is a non-`STATIC` `Dialect::StaticArkTS` stdlib
/// unboxing method on `box_cid` (`types.unboxed_primitive_of(box_cid) == Some(prim)`)
/// with formal signature `(Reference(box_cid)) -> Ty::Static(prim)`.
fn validate_stdlib_unbox_callee(
    module: &Module,
    types: &StaticTypeIndex,
    unbox_callee: FuncId,
    prim: StaticTy,
) -> Option<ClassId> {
    let scalar = StaticScalarTy::from_static_ty(prim)?;
    let unbox_fd = module.func(unbox_callee)?;
    if unbox_fd.dialect != Dialect::StaticArkTS
        || unbox_fd.modifiers.contains(Modifiers::STATIC)
        || !unbox_fd.frame_abi.slots.this
        || unbox_fd.frame_abi.slots.implicit_count() != 1
        || is_ctor_or_static_init(module, unbox_fd)
    {
        return None;
    }
    let name = module.sym.resolve(unbox_fd.name)?;
    if !is_stdlib_unbox_method_name(name, scalar) {
        return None;
    }
    let box_cid = unbox_fd.class_id;
    if types.unboxed_primitive_of(box_cid) != Some(prim) {
        return None;
    }
    let unbox_params = resolve_func_param_tys(module, types, unbox_fd, 1, true)?;
    let Ty::Static(StaticTy::Reference(p0_cid)) = unbox_params[0] else {
        return None;
    };
    if !is_exact_invariant_class(types, p0_cid, box_cid) {
        return None;
    }
    let ret_ty = unbox_fd.sig.as_ref()?.return_ty.as_ref()?;
    if *ret_ty != Ty::Static(prim) {
        return None;
    }
    Some(box_cid)
}

/// Validate that `box_callee` is a `STATIC` `Dialect::StaticArkTS`
/// `Box::valueOf(prim) -> Box` factory on `box_cid`
/// (`types.unboxed_primitive_of(box_cid) == Some(prim)`).
fn validate_stdlib_value_of_callee(
    module: &Module,
    types: &StaticTypeIndex,
    box_callee: FuncId,
    prim: StaticTy,
) -> Option<ClassId> {
    let _ = StaticScalarTy::from_static_ty(prim)?;
    let box_fd = module.func(box_callee)?;
    if box_fd.dialect != Dialect::StaticArkTS
        || !box_fd.modifiers.contains(Modifiers::STATIC)
        || box_fd.frame_abi.slots.implicit_count() != 0
        || is_ctor_or_static_init(module, box_fd)
        || module.sym.resolve(box_fd.name) != Some("valueOf")
    {
        return None;
    }
    let bcid = box_fd.class_id;
    if types.unboxed_primitive_of(bcid) != Some(prim) {
        return None;
    }
    let box_params = resolve_func_param_tys(module, types, box_fd, 1, true)?;
    if box_params[0] != Ty::Static(prim) {
        return None;
    }
    let sig_ret = box_fd.sig.as_ref()?.return_ty.as_ref()?;
    let Ty::Static(StaticTy::Reference(sig_rcid)) = sig_ret else {
        return None;
    };
    if !is_exact_invariant_class(types, *sig_rcid, bcid) {
        return None;
    }
    Some(bcid)
}

/// Validate that `ctor_callee` is a non-`STATIC` `Dialect::StaticArkTS`
/// `FunctionKind::Constructor` on `bcid` with exact formal signature
/// `(Reference(bcid), Ty::Static(prim)) -> Void`.
fn validate_stdlib_box_ctor_callee(
    module: &Module,
    types: &StaticTypeIndex,
    ctor_callee: FuncId,
    bcid: ClassId,
    prim: StaticTy,
) -> bool {
    let Some(ctor_fd) = module.func(ctor_callee) else {
        return false;
    };
    if ctor_fd.dialect != Dialect::StaticArkTS
        || ctor_fd.modifiers.contains(Modifiers::STATIC)
        || !ctor_fd.frame_abi.slots.this
        || ctor_fd.frame_abi.slots.implicit_count() != 1
        || ctor_fd.kind != FunctionKind::Constructor
        || ctor_fd.role.is_singleton_init()
        || !is_exact_invariant_class(types, ctor_fd.class_id, bcid)
    {
        return false;
    }
    let Some(ctor_params) = resolve_func_param_tys(module, types, ctor_fd, 2, true) else {
        return false;
    };
    let Ty::Static(StaticTy::Reference(p0_cid)) = ctor_params[0] else {
        return false;
    };
    if !is_exact_invariant_class(types, p0_cid, bcid) || ctor_params[1] != Ty::Static(prim) {
        return false;
    }
    ctor_fd
        .sig
        .as_ref()
        .and_then(|sig| sig.return_ty.as_ref())
        .is_some_and(|rty| *rty == Ty::Static(StaticTy::Void))
}

fn ancestor_method_matches_bridge_sig(
    types: &StaticTypeIndex,
    fd: &FunctionData,
    sup_fd: &FunctionData,
    bridge_param_tys: &[Ty],
) -> bool {
    if sup_fd.modifiers.contains(Modifiers::PRIVATE) {
        return false;
    }
    let Some(fd_sig) = &fd.sig else {
        return false;
    };
    let Some(fd_ret) = &fd_sig.return_ty else {
        return false;
    };
    let Some(anc_sig) = &sup_fd.sig else {
        return false;
    };
    let Some(anc_ret) = &anc_sig.return_ty else {
        return false;
    };

    let explicit_arity = bridge_param_tys.len().saturating_sub(1);
    let implicit_h = sup_fd.frame_abi.slots.implicit_count();
    let expected_total = implicit_h.saturating_add(explicit_arity);
    if !sup_fd.params.is_empty() && sup_fd.params.len() != expected_total {
        return false;
    }

    let anc_off = if anc_sig.param_tys.len() == expected_total {
        implicit_h
    } else if implicit_h == 1
        && sup_fd.frame_abi.slots.this
        && anc_sig.param_tys.len() == explicit_arity
        && !matches!(
            anc_sig.param_tys.first(),
            Some(Ty::Static(StaticTy::Reference(c)))
                if is_exact_invariant_class(types, *c, sup_fd.class_id)
        )
    {
        0
    } else {
        return false;
    };

    if anc_off.saturating_add(explicit_arity) != anc_sig.param_tys.len() {
        return false;
    }
    let anc_explicit = &anc_sig.param_tys[anc_off..];
    for (anc_pty, br_pty) in anc_explicit.iter().zip(&bridge_param_tys[1..]) {
        if !is_exact_invariant_ty(types, anc_pty, br_pty) {
            return false;
        }
    }

    types.is_ty_subtype(fd_ret, anc_ret, ArrayVariance::Covariant)
}

fn is_erased_top_narrowed_to_strict_subtype(
    types: &StaticTypeIndex,
    erased_ty: &Ty,
    specialized_ty: &Ty,
    allow_void_specialized: bool,
) -> bool {
    let is_erased_top = matches!(erased_ty, Ty::Any)
        || matches!(
            erased_ty,
            Ty::Static(StaticTy::Reference(c)) if types.is_object_root(*c)
        );
    if !is_erased_top || is_exact_invariant_ty(types, erased_ty, specialized_ty) {
        return false;
    }
    types.is_ty_subtype(specialized_ty, erased_ty, ArrayVariance::Covariant)
        || matches!(
            specialized_ty,
            Ty::Static(prim) if StaticScalarTy::from_static_ty(*prim).is_some()
        )
        || (allow_void_specialized && *specialized_ty == Ty::Static(StaticTy::Void))
}

/// Check positive compiler-bridge provenance for a same-name overload bridge
/// (`fd.name == target_fd.name`, non-`ClosureInvoke`) on `fd.class_id`:
/// 1. `fd.modifiers.contains(Modifiers::SYNTHETIC)`, OR
/// 2. A proper nominal supertype/interface `sup_cid` of `fd.class_id` declares
///    a non-`STATIC`, non-`PRIVATE`, non-constructor instance method with
///    `name == fd.name`, complete [`Signature`] (`Some(return_ty)` on both
///    `fd` and `sup_fd`), slot-for-slot canonically equivalent explicit formal
///    parameter types, and covariant-compatible return type (walked iteratively
///    over `super_class` + `interfaces` in `O(|ancestors|)` time without
///    scanning `Module::classes` or repeating `LargeDag` ancestor walks), OR
/// 3. Unresolved external-stub fallback (strictly for reachable proper
///    non-`ObjectRoot` supertypes/interfaces `sup_cid` where
///    `sup_cls.is_external() && sup_cls.methods.is_empty()` and its canonical
///    descriptor representative is also an empty external stub): at least one
///    erased parameter or return slot on `fd` is `ObjectRoot`
///    (`std.core.Object`) or [`Ty::Any`] narrowed to a strict subtype on
///    `target_fd`.
fn has_same_name_bridge_provenance(
    module: &Module,
    types: &StaticTypeIndex,
    fd: &FunctionData,
    bridge_param_tys: &[Ty],
    target_param_tys: &[Ty],
    bridge_ret_ty: &Ty,
    target_ret_ty: &Ty,
) -> bool {
    if fd.modifiers.contains(Modifiers::SYNTHETIC) {
        return true;
    }
    if types.nominal_role(fd.class_id).is_none() {
        return false;
    }

    let Some(owner_cls) = module.class(fd.class_id) else {
        return false;
    };

    let mut visited: DetHashSet<ClassId> = DetHashSet::default();
    let mut stack: Vec<ClassId> = Vec::new();
    visited.insert(fd.class_id);
    if let Some(canon_owner) = types.class_for_descriptor_sym(owner_cls.descriptor) {
        visited.insert(canon_owner);
    }

    let enqueue_anc =
        |anc_cid: ClassId, visited: &mut DetHashSet<ClassId>, stack: &mut Vec<ClassId>| {
            if types.nominal_role(anc_cid).is_none() {
                return;
            }
            if visited.insert(anc_cid) {
                stack.push(anc_cid);
            }
            if let Some(anc_cls) = module.class(anc_cid)
                && let Some(canon_anc) = types.class_for_descriptor_sym(anc_cls.descriptor)
                && types.nominal_role(canon_anc).is_some()
                && visited.insert(canon_anc)
            {
                stack.push(canon_anc);
            }
        };

    if let Some(sup) = owner_cls.super_class {
        enqueue_anc(sup, &mut visited, &mut stack);
    }
    for &iface in &owner_cls.interfaces {
        enqueue_anc(iface, &mut visited, &mut stack);
    }
    if let Some(canon_owner) = types.class_for_descriptor_sym(owner_cls.descriptor)
        && canon_owner != fd.class_id
        && let Some(canon_cls) = module.class(canon_owner)
    {
        if let Some(sup) = canon_cls.super_class {
            enqueue_anc(sup, &mut visited, &mut stack);
        }
        for &iface in &canon_cls.interfaces {
            enqueue_anc(iface, &mut visited, &mut stack);
        }
    }

    let mut saw_unresolved_external_ancestor_stub = false;

    while let Some(sup_cid) = stack.pop() {
        let Some(sup_cls) = module.class(sup_cid) else {
            continue;
        };
        // Every nominal `sup_cid` popped here was reached upward from nominal
        // `fd.class_id` along `super_class` / `interfaces` / `canon_class` edges,
        // so `scc(sup_cid) <= scc(fd.class_id)` holds unconditionally; checking
        // `!types.is_nominal_subtype(sup_cid, fd.class_id)` rejects same-SCC
        // aliases and malformed mutual inheritance cycles in `O(1)` (`scc_sub < scc_sup`
        // early return, zero `LargeDag` graph walks).
        if !types.is_nominal_subtype(sup_cid, fd.class_id) {
            if !types.is_object_root(sup_cid) && sup_cls.is_external() && sup_cls.methods.is_empty()
            {
                let canon_also_unresolved = types
                    .class_for_descriptor_sym(sup_cls.descriptor)
                    .and_then(|c| module.class(c))
                    .is_none_or(|c_cls| c_cls.is_external() && c_cls.methods.is_empty());
                if canon_also_unresolved {
                    saw_unresolved_external_ancestor_stub = true;
                }
            }

            for &mid in &sup_cls.methods {
                let Some(sup_fd) = module.func(mid) else {
                    continue;
                };
                if sup_fd.name == fd.name
                    && !sup_fd.modifiers.contains(Modifiers::STATIC)
                    && !sup_fd.modifiers.contains(Modifiers::PRIVATE)
                    && !is_ctor_or_static_init(module, sup_fd)
                    && ancestor_method_matches_bridge_sig(types, fd, sup_fd, bridge_param_tys)
                {
                    return true;
                }
            }
        }
        if let Some(next_sup) = sup_cls.super_class {
            enqueue_anc(next_sup, &mut visited, &mut stack);
        }
        for &next_iface in &sup_cls.interfaces {
            enqueue_anc(next_iface, &mut visited, &mut stack);
        }
    }

    if !saw_unresolved_external_ancestor_stub {
        return false;
    }

    (1..bridge_param_tys.len()).any(|k| {
        is_erased_top_narrowed_to_strict_subtype(
            types,
            &bridge_param_tys[k],
            &target_param_tys[k],
            false,
        )
    }) || is_erased_top_narrowed_to_strict_subtype(types, bridge_ret_ty, target_ret_ty, true)
}

/// Extract `(unbox_callee, boxed_receiver)` from a zero-extra-arg unboxing
/// [`Op::CallVirt`] or [`Op::CallStatic`].
#[inline]
fn extract_zero_arg_unbox_call(op: &Op) -> Option<(FuncId, ValueId)> {
    match op {
        Op::CallVirt {
            callee,
            receiver,
            args,
        } if args.is_empty() => Some((*callee, *receiver)),
        Op::CallStatic { callee, args } if args.len() == 1 => Some((*callee, args[0])),
        _ => None,
    }
}

/// Whether `inst` is a pure single-value copy (`Op::Mov` or identity
/// `Op::StaticCast` where `from == to` and `src.ty == res.ty == Ty::Static(..)`).
fn pure_copy_source(module: &Module, op: &Op, res_vid: ValueId) -> Option<ValueId> {
    match op {
        Op::Mov { src } => Some(*src),
        Op::StaticCast { from, to, src } if from == to => {
            let expected = Ty::Static(from.to_static_ty());
            let src_ty = &module.value(*src)?.ty;
            let res_ty = &module.value(res_vid)?.ty;
            (*src_ty == expected && *res_ty == expected).then_some(*src)
        }
        _ => None,
    }
}

#[derive(Clone, Copy)]
enum UnusedAccCast {
    Unique { pos: usize, target: ClassId },
    Ambiguous,
}

/// Verify that `bridge_func` is a single-block, zero-`try_regions`, pure
/// compiler-synthesized [`Dialect::StaticArkTS`] type-erasure forwarding bridge
/// on `this` (`params[0]`), returning [`VerifiedStaticErasureBridge`] on success
/// (`#146`).
///
/// Enforces:
/// - `bridge_func` is a non-bodyless, non-constructor, non-static-initializer
///   `Dialect::StaticArkTS` instance method, has `1` block with zero
///   predecessors and zero `try_regions`, `frame_abi.slots.implicit_count() == 1`
///   (`params[0] = this`), and ends in [`Op::Return`];
/// - Exactly one forwarding [`Op::CallVirt`] or devirtualized [`Op::CallStatic`]
///   passes copy-peeled `params[0]` as receiver / arg 0 and adapted parameters
///   `1..N` in exact order `1..N` to a distinct non-constructor
///   `Dialect::StaticArkTS` instance method `target_func` (`!STATIC`,
///   `implicit_count() == 1`) on the **exact same** class
///   (`fd.class_id == target_fd.class_id` under invariant identity), with
///   monotone erasure direction (invariant-equal direct parameter copies,
///   narrowing [`Op::CheckCast`]—either threaded via SSA result or guarding the
///   parameter in the Panda accumulator—or stdlib unboxing on erased parameters)
///   and positive compiler-bridge provenance
///   ([`StaticCallableRole::ClosureInvoke`], [`Modifiers::SYNTHETIC`], or
///   supertype/interface method erasure);
/// - **Every** non-copy instruction before the forwarding call is 1-to-1
///   consumed and semantically required by a formal parameter adaptation, with
///   zero dead/unconsumed `CheckCast`s, zero [`Op::EtsNullCheck`]s, and zero
///   side-effecting ops;
/// - Post-call instructions consist solely of pure copies (plus at most one
///   1-to-1 consumed exact-signature `STATIC` `valueOf` / `<ctor>` primitive
///   boxing adaptation, post-call return unboxing adaptation with optional
///   SSA-result or accumulator-only [`Op::CheckCast`], or `void -> ObjectRoot`
///   null/undefined sentinel load) and [`Op::Return`].
#[must_use]
pub fn verify_static_erasure_bridge(
    module: &Module,
    types: &StaticTypeIndex,
    bridge_func: FuncId,
) -> Option<VerifiedStaticErasureBridge> {
    let fd = module.func(bridge_func)?;
    if fd.is_bodyless()
        || fd.dialect != Dialect::StaticArkTS
        || fd.modifiers.contains(Modifiers::STATIC)
        || is_ctor_or_static_init(module, fd)
        || !fd.try_regions.is_empty()
        || fd.blocks.len() != 1
        || fd.frame_abi.slots.implicit_count() != 1
        || !fd.frame_abi.slots.this
        || fd.params.is_empty()
    {
        return None;
    }

    let bb = fd.blocks[0];
    let block = module.block(bb)?;
    if block.insts.len() < 2 || !block.preds.is_empty() {
        return None;
    }

    let num_insts = block.insts.len();
    let last_pos = num_insts - 1;
    let mut inst_to_pos: DetHashMap<InstId, usize> = det_hash_map_with_capacity(num_insts);
    let mut is_pure_copy = vec![false; num_insts];
    let mut copy_keys: Vec<ValueId> = Vec::new();
    let mut copy_parents: DetHashMap<ValueId, ValueId> = DetHashMap::default();
    let mut has_any_check_cast = false;

    for (pos, &iid) in block.insts.iter().enumerate() {
        let inst = module.inst(iid)?;
        if inst.op.is_phi() {
            return None;
        }
        inst_to_pos.insert(iid, pos);
        if let Some(res) = inst.result
            && let Some(src) = pure_copy_source(module, &inst.op, res)
        {
            is_pure_copy[pos] = true;
            if copy_parents.insert(res, src).is_none() {
                copy_keys.push(res);
            }
        } else if matches!(inst.op, Op::Mov { .. }) {
            return None;
        } else if matches!(inst.op, Op::CheckCast { .. }) {
            has_any_check_cast = true;
        }
    }

    let compressed = compress_value_roots(&copy_keys, &copy_parents);
    if compressed.saw_cycle {
        return None;
    }
    let copy_roots = compressed.roots;
    drop(copy_keys);
    drop(copy_parents);

    let copy_root_of = |v: ValueId| -> ValueId { copy_roots.get(&v).copied().unwrap_or(v) };

    let ret_inst = module.inst(block.insts[last_pos])?;
    let Op::Return { value: ret_operand } = ret_inst.op else {
        return None;
    };

    let this_param = fd.params[0];
    let total_params = fd.params.len();

    // Locate the unique forwarding `CallVirt` / `CallStatic` whose receiver /
    // first argument copy-peels directly to `params[0]` (`this`).
    let mut forward_call_pos: Option<usize> = None;
    for (pos, &iid) in block.insts[..last_pos].iter().enumerate() {
        if is_pure_copy[pos] {
            continue;
        }
        let inst = module.inst(iid)?;
        let recv_opt = match &inst.op {
            Op::CallVirt { receiver, .. } => Some(*receiver),
            Op::CallStatic { args, .. } => args.first().copied(),
            _ => None,
        };
        if let Some(recv) = recv_opt
            && copy_root_of(recv) == this_param
        {
            if forward_call_pos.is_some() {
                return None;
            }
            forward_call_pos = Some(pos);
        }
    }

    let call_pos = forward_call_pos?;
    let call_inst = module.inst(block.insts[call_pos])?;
    let call_res_vid = call_inst.result?;

    let mut non_copy_consumed = vec![false; num_insts];
    non_copy_consumed[call_pos] = true;
    non_copy_consumed[last_pos] = true;

    let (target_func, explicit_call_args): (FuncId, &[ValueId]) = match &call_inst.op {
        Op::CallVirt {
            callee,
            receiver: _,
            args,
        } => (*callee, args.as_ref()),
        Op::CallStatic { callee, args } => (*callee, args.get(1..)?),
        _ => return None,
    };

    if target_func == bridge_func || explicit_call_args.len() + 1 != total_params {
        return None;
    }

    let target_fd = module.func(target_func)?;
    if target_fd.dialect != Dialect::StaticArkTS
        || target_fd.modifiers.contains(Modifiers::STATIC)
        || is_ctor_or_static_init(module, target_fd)
        || !target_fd.frame_abi.slots.this
        || target_fd.frame_abi.slots.implicit_count() != 1
        || !is_exact_invariant_class(types, fd.class_id, target_fd.class_id)
    {
        return None;
    }

    let bridge_param_tys = resolve_func_param_tys(module, types, fd, total_params, false)?;
    let target_param_tys = resolve_func_param_tys(module, types, target_fd, total_params, false)?;
    let bridge_ret_ty = resolve_bridge_return_ty(module, fd, ret_operand)?;
    let target_ret_ty = resolve_target_return_ty(module, target_fd, call_res_vid)?;

    if !is_exact_invariant_ty(types, &bridge_param_tys[0], &target_param_tys[0]) {
        return None;
    }

    // Enforce genuine compiler-bridge identity and provenance (`#146`):
    // - Either a `StaticCallableRole::ClosureInvoke` entry on the same carrier class,
    // - Or a same-name overload where >= 1 explicit parameter or return slot
    //   differs under invariant type identity AND positive compiler-bridge
    //   provenance holds (`SYNTHETIC`, supertype method declaration, or
    //   unlinked supertype/interface stub with `std.core.Object`-erased slot).
    let is_closure_invoke_bridge =
        matches!(fd.static_role, StaticCallableRole::ClosureInvoke { .. });
    if !is_closure_invoke_bridge {
        if fd.name != target_fd.name {
            return None;
        }
        let has_erased_diff = (1..total_params)
            .any(|k| !is_exact_invariant_ty(types, &bridge_param_tys[k], &target_param_tys[k]))
            || !is_exact_invariant_ty(types, &bridge_ret_ty, &target_ret_ty);
        if !has_erased_diff
            || !has_same_name_bridge_provenance(
                module,
                types,
                fd,
                &bridge_param_tys,
                &target_param_tys,
                &bridge_ret_ty,
                &target_ret_ty,
            )
        {
            return None;
        }
    }

    let def_inst_pos = |val: ValueId| -> Option<(usize, InstId)> {
        let ValueDef::Inst(iid) = module.value(val)?.def else {
            return None;
        };
        let &pos = inst_to_pos.get(&iid)?;
        Some((pos, iid))
    };

    // Pre-index Panda accumulator-only `Op::CheckCast` guards whose SSA result
    // is never consumed by any non-copy instruction, keyed by `copy_root_of(val)`
    // in `O(N)` time (`N = block.insts.len()`).
    let mut unused_acc_casts: DetHashMap<ValueId, UnusedAccCast> = DetHashMap::default();
    if has_any_check_cast {
        let mut used_by_non_copy: DetHashSet<ValueId> = DetHashSet::default();
        for (pos, &iid) in block.insts.iter().enumerate() {
            if is_pure_copy[pos] {
                continue;
            }
            let inst = module.inst(iid)?;
            inst.op.for_each_operand(|op_vid| {
                used_by_non_copy.insert(copy_root_of(op_vid));
            });
        }
        for (pos, &iid) in block.insts.iter().enumerate() {
            if is_pure_copy[pos] {
                continue;
            }
            let inst = module.inst(iid)?;
            if let Op::CheckCast {
                val: cast_src,
                target: cast_cid,
                non_null: _,
            } = inst.op
                && inst
                    .result
                    .is_none_or(|res| !used_by_non_copy.contains(&res))
            {
                let src_root = copy_root_of(cast_src);
                unused_acc_casts
                    .entry(src_root)
                    .and_modify(|slot| *slot = UnusedAccCast::Ambiguous)
                    .or_insert(UnusedAccCast::Unique {
                        pos,
                        target: cast_cid,
                    });
            }
        }
    }

    let consume_unique_acc_check_cast = |expected_src_vid: ValueId,
                                         expected_target_cid: ClassId,
                                         lo_pos: usize,
                                         hi_pos: usize,
                                         non_copy_consumed: &mut [bool]|
     -> bool {
        let Some(&UnusedAccCast::Unique {
            pos: cast_pos,
            target: cast_cid,
        }) = unused_acc_casts.get(&expected_src_vid)
        else {
            return false;
        };
        if cast_pos < lo_pos
            || cast_pos >= hi_pos
            || is_pure_copy[cast_pos]
            || non_copy_consumed[cast_pos]
            || !is_exact_invariant_class(types, cast_cid, expected_target_cid)
        {
            return false;
        }
        non_copy_consumed[cast_pos] = true;
        true
    };

    // Verify each explicit formal parameter adaptation `k` in `1..total_params`.
    for k in 1..total_params {
        let param_vid = fd.params[k];
        let bridge_pty = &bridge_param_tys[k];
        let target_pty = &target_param_tys[k];
        let arg_vid = explicit_call_args[k - 1];
        let peeled_arg = copy_root_of(arg_vid);

        // 1. Direct parameter forwarding (`peeled_arg == param_vid`): either
        //    exact invariant type equivalence (rejecting narrow-to-wide
        //    parameter forwarding like `f(String) -> f(Object)`), or narrowing
        //    to `Reference(target_cid)` guarded by a preceding 1-to-1 consumed
        //    accumulator-only `Op::CheckCast`.
        if peeled_arg == param_vid {
            if is_exact_invariant_ty(types, bridge_pty, target_pty) {
                continue;
            }
            let Ty::Static(StaticTy::Reference(target_cid)) = target_pty else {
                return None;
            };
            if !types.is_ty_subtype(target_pty, bridge_pty, ArrayVariance::Covariant)
                || !consume_unique_acc_check_cast(
                    param_vid,
                    *target_cid,
                    0,
                    call_pos,
                    &mut non_copy_consumed,
                )
            {
                return None;
            }
            continue;
        }

        let (prod_pos, prod_iid) = def_inst_pos(peeled_arg)?;
        if prod_pos >= call_pos || is_pure_copy[prod_pos] || non_copy_consumed[prod_pos] {
            return None;
        }
        let prod_inst = module.inst(prod_iid)?;

        match &prod_inst.op {
            // 2. Single consumed `CheckCast` (`checkcast` or `checkcast.nonnull`) to exact `target_cid`.
            Op::CheckCast {
                val,
                target: cast_cid,
                non_null: _,
            } => {
                if copy_root_of(*val) != param_vid {
                    return None;
                }
                let Ty::Static(StaticTy::Reference(target_cid)) = target_pty else {
                    return None;
                };
                if !is_exact_invariant_class(types, *cast_cid, *target_cid) {
                    return None;
                }
                if is_exact_invariant_ty(types, bridge_pty, target_pty)
                    || !types.is_ty_subtype(target_pty, bridge_pty, ArrayVariance::Covariant)
                {
                    return None;
                }
                non_copy_consumed[prod_pos] = true;
            }

            // 3. Exact stdlib primitive unboxing call on `box_cid` (+ optional `CheckCast`).
            Op::CallVirt { .. } | Op::CallStatic { .. } => {
                let Ty::Static(prim) = *target_pty else {
                    return None;
                };
                if module.value(peeled_arg)?.ty != Ty::Static(prim) {
                    return None;
                }
                let (unbox_callee, boxed_in) = extract_zero_arg_unbox_call(&prod_inst.op)?;
                if unbox_callee == bridge_func || unbox_callee == target_func {
                    return None;
                }
                let box_cid = validate_stdlib_unbox_callee(module, types, unbox_callee, prim)?;
                let box_ref_ty = Ty::Static(StaticTy::Reference(box_cid));

                let peeled_box_in = copy_root_of(boxed_in);
                if peeled_box_in == param_vid {
                    if !is_exact_invariant_ty(types, bridge_pty, &box_ref_ty)
                        && (!types.is_ty_subtype(&box_ref_ty, bridge_pty, ArrayVariance::Covariant)
                            || !consume_unique_acc_check_cast(
                                param_vid,
                                box_cid,
                                0,
                                prod_pos,
                                &mut non_copy_consumed,
                            ))
                    {
                        return None;
                    }
                } else {
                    let (cast_pos, cast_iid) = def_inst_pos(peeled_box_in)?;
                    if cast_pos >= prod_pos || is_pure_copy[cast_pos] || non_copy_consumed[cast_pos]
                    {
                        return None;
                    }
                    let Op::CheckCast {
                        val: cast_src,
                        target: cast_cid,
                        non_null: _,
                    } = module.inst(cast_iid)?.op
                    else {
                        return None;
                    };
                    if copy_root_of(cast_src) != param_vid
                        || !is_exact_invariant_class(types, cast_cid, box_cid)
                        || is_exact_invariant_ty(types, bridge_pty, &box_ref_ty)
                        || !types.is_ty_subtype(&box_ref_ty, bridge_pty, ArrayVariance::Covariant)
                    {
                        return None;
                    }
                    non_copy_consumed[cast_pos] = true;
                }

                non_copy_consumed[prod_pos] = true;
            }

            _ => return None,
        }
    }

    // Verify return value / void parity and optional post-call return adaptations.
    match ret_operand {
        None => {
            if target_ret_ty != Ty::Static(StaticTy::Void)
                || bridge_ret_ty != Ty::Static(StaticTy::Void)
            {
                return None;
            }
        }
        Some(ret_vid) => {
            let peeled_ret = copy_root_of(ret_vid);

            if target_ret_ty == Ty::Static(StaticTy::Void) {
                let Ty::Static(StaticTy::Reference(bridge_ret_cid)) = bridge_ret_ty else {
                    return None;
                };
                if !types.is_object_root(bridge_ret_cid) {
                    return None;
                }
                match module.value(peeled_ret)?.def {
                    ValueDef::Const(cid) => {
                        if !matches!(
                            module.consts.get(cid),
                            Some(ConstView::Null | ConstView::Undefined)
                        ) {
                            return None;
                        }
                    }
                    ValueDef::Inst(null_iid) => {
                        let &null_pos = inst_to_pos.get(&null_iid)?;
                        if null_pos <= call_pos
                            || null_pos >= last_pos
                            || is_pure_copy[null_pos]
                            || non_copy_consumed[null_pos]
                        {
                            return None;
                        }
                        match module.inst(null_iid)?.op {
                            Op::EtsNullValue => {}
                            Op::LoadConst(cid)
                                if matches!(
                                    module.consts.get(cid),
                                    Some(ConstView::Null | ConstView::Undefined)
                                ) => {}
                            _ => return None,
                        }
                        non_copy_consumed[null_pos] = true;
                    }
                    ValueDef::Param(_) | ValueDef::ExceptionParam(_) => return None,
                }
            } else if bridge_ret_ty == Ty::Static(StaticTy::Void) {
                return None;
            } else if peeled_ret == call_res_vid {
                if !types.is_ty_subtype(&target_ret_ty, &bridge_ret_ty, ArrayVariance::Covariant) {
                    return None;
                }
            } else if let Ty::Static(prim) = target_ret_ty
                && StaticScalarTy::from_static_ty(prim).is_some()
            {
                // Post-call primitive boxing (`Ty::Static(prim)` -> `ObjectRoot` or `Reference(box_cid)`).
                let Ty::Static(StaticTy::Reference(bridge_ret_cid)) = bridge_ret_ty else {
                    return None;
                };
                let (ret_def_pos, ret_def_iid) = def_inst_pos(peeled_ret)?;
                if ret_def_pos <= call_pos
                    || ret_def_pos >= last_pos
                    || is_pure_copy[ret_def_pos]
                    || non_copy_consumed[ret_def_pos]
                {
                    return None;
                }
                let ret_def_inst = module.inst(ret_def_iid)?;

                let box_cid = match &ret_def_inst.op {
                    // Pattern A: 1-arg `STATIC` boxing factory `Box::valueOf(prim) -> Box`.
                    Op::CallStatic { callee, args } if args.len() == 1 => {
                        if *callee == bridge_func
                            || *callee == target_func
                            || copy_root_of(args[0]) != call_res_vid
                        {
                            return None;
                        }
                        let bcid = validate_stdlib_value_of_callee(module, types, *callee, prim)?;
                        let Ty::Static(StaticTy::Reference(res_cid)) = module.value(peeled_ret)?.ty
                        else {
                            return None;
                        };
                        if !is_exact_invariant_class(types, res_cid, bcid) {
                            return None;
                        }
                        non_copy_consumed[ret_def_pos] = true;
                        bcid
                    }

                    // Pattern B: `<ctor>` boxing `obj = NewObject { class: bcid }` +
                    // `CallStatic(ctor, [obj, call_res])` or `CallVirt(ctor, obj, [call_res])`.
                    Op::NewObject { class: bcid } => {
                        if types.unboxed_primitive_of(*bcid) != Some(prim) {
                            return None;
                        }
                        let mut found_ctor_pos: Option<usize> = None;
                        for (cpos, &ciid) in
                            block.insts[ret_def_pos + 1..last_pos].iter().enumerate()
                        {
                            let abs_pos = ret_def_pos + 1 + cpos;
                            if is_pure_copy[abs_pos] {
                                continue;
                            }
                            let cinst = module.inst(ciid)?;
                            let ctor_match = match &cinst.op {
                                Op::CallStatic { callee, args }
                                    if args.len() == 2
                                        && copy_root_of(args[0]) == peeled_ret
                                        && copy_root_of(args[1]) == call_res_vid =>
                                {
                                    Some(*callee)
                                }
                                Op::CallVirt {
                                    callee,
                                    receiver,
                                    args,
                                } if args.len() == 1
                                    && copy_root_of(*receiver) == peeled_ret
                                    && copy_root_of(args[0]) == call_res_vid =>
                                {
                                    Some(*callee)
                                }
                                _ => None,
                            };
                            if let Some(callee) = ctor_match {
                                if callee == bridge_func
                                    || callee == target_func
                                    || !validate_stdlib_box_ctor_callee(
                                        module, types, callee, *bcid, prim,
                                    )
                                {
                                    return None;
                                }
                                if found_ctor_pos.is_some() {
                                    return None;
                                }
                                found_ctor_pos = Some(abs_pos);
                            }
                        }
                        let ctor_pos = found_ctor_pos?;
                        if non_copy_consumed[ctor_pos] {
                            return None;
                        }
                        non_copy_consumed[ret_def_pos] = true;
                        non_copy_consumed[ctor_pos] = true;
                        *bcid
                    }

                    _ => return None,
                };

                let box_ref_ty = Ty::Static(StaticTy::Reference(box_cid));
                if !types.is_ty_subtype(
                    &box_ref_ty,
                    &Ty::Static(StaticTy::Reference(bridge_ret_cid)),
                    ArrayVariance::Covariant,
                ) {
                    return None;
                }
            } else if let Ty::Static(prim) = bridge_ret_ty
                && StaticScalarTy::from_static_ty(prim).is_some()
            {
                // Post-call return unboxing (`ObjectRoot` / supertype / `Reference(box_cid)` -> `Ty::Static(prim)`).
                if !matches!(target_ret_ty, Ty::Static(StaticTy::Reference(_)) | Ty::Any) {
                    return None;
                }
                if module.value(peeled_ret)?.ty != Ty::Static(prim) {
                    return None;
                }
                let (unbox_pos, unbox_iid) = def_inst_pos(peeled_ret)?;
                if unbox_pos <= call_pos
                    || unbox_pos >= last_pos
                    || is_pure_copy[unbox_pos]
                    || non_copy_consumed[unbox_pos]
                {
                    return None;
                }
                let unbox_inst = module.inst(unbox_iid)?;
                let (unbox_callee, boxed_in) = extract_zero_arg_unbox_call(&unbox_inst.op)?;
                if unbox_callee == bridge_func || unbox_callee == target_func {
                    return None;
                }
                let box_cid = validate_stdlib_unbox_callee(module, types, unbox_callee, prim)?;
                let box_ref_ty = Ty::Static(StaticTy::Reference(box_cid));

                let peeled_box_in = copy_root_of(boxed_in);
                if peeled_box_in == call_res_vid {
                    if !types.is_ty_subtype(&target_ret_ty, &box_ref_ty, ArrayVariance::Invariant)
                        && (!types.is_ty_subtype(
                            &box_ref_ty,
                            &target_ret_ty,
                            ArrayVariance::Covariant,
                        ) || !consume_unique_acc_check_cast(
                            call_res_vid,
                            box_cid,
                            call_pos + 1,
                            unbox_pos,
                            &mut non_copy_consumed,
                        ))
                    {
                        return None;
                    }
                } else {
                    if types.is_ty_subtype(&target_ret_ty, &box_ref_ty, ArrayVariance::Invariant)
                        || !types.is_ty_subtype(
                            &box_ref_ty,
                            &target_ret_ty,
                            ArrayVariance::Covariant,
                        )
                    {
                        return None;
                    }
                    let (cast_pos, cast_iid) = def_inst_pos(peeled_box_in)?;
                    if cast_pos <= call_pos
                        || cast_pos >= unbox_pos
                        || is_pure_copy[cast_pos]
                        || non_copy_consumed[cast_pos]
                    {
                        return None;
                    }
                    let Op::CheckCast {
                        val: cast_src,
                        target: cast_cid,
                        non_null: _,
                    } = module.inst(cast_iid)?.op
                    else {
                        return None;
                    };
                    if copy_root_of(cast_src) != call_res_vid
                        || !is_exact_invariant_class(types, cast_cid, box_cid)
                    {
                        return None;
                    }
                    non_copy_consumed[cast_pos] = true;
                }
                non_copy_consumed[unbox_pos] = true;
            } else {
                return None;
            }
        }
    }

    // Final exactness sweep: EVERY non-copy instruction in the block must have
    // been 1-to-1 consumed above!
    for (pos, &iid) in block.insts.iter().enumerate() {
        let inst = module.inst(iid)?;
        if is_pure_copy[pos] {
            inst.result?;
        } else if !non_copy_consumed[pos] {
            return None;
        }
    }

    Some(VerifiedStaticErasureBridge { target_func })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::FuncBuilder;
    use crate::frame::FrameAbi;
    use crate::module::{ClassData, Signature};
    use crate::verify::verify_module;

    fn push_arkts_class(module: &mut Module, descriptor: &str, name: &str) -> ClassId {
        let desc_sym = module.sym.intern(descriptor);
        let name_sym = module.sym.intern(name);
        let cid = ClassId::new(module.classes.len() as u32);
        module.classes.push(ClassData::new(desc_sym, name_sym));
        cid
    }

    fn push_ext_method(
        module: &mut Module,
        owner: ClassId,
        name: &str,
        kind: FunctionKind,
        is_static: bool,
        param_tys: Vec<Ty>,
        ret_ty: Ty,
    ) -> FuncId {
        let sym = module.sym.intern(name);
        let mods = if is_static {
            Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::EXTERNAL
        } else {
            Modifiers::PUBLIC | Modifiers::EXTERNAL
        };
        let mut fd =
            FunctionData::with_dialect_and_modifiers(owner, sym, kind, Dialect::StaticArkTS, mods);
        fd.sig = Some(Signature {
            return_ty: Some(ret_ty),
            param_tys,
        });
        let fid = FuncId::new(module.functions.len() as u32);
        module.functions.push(fd);
        module.classes[owner.index()].methods.push(fid);
        fid
    }

    #[test]
    fn verify_erasure_bridge_accepts_accumulator_only_checkcasts_and_rejects_extra_or_misordered() {
        let mut m = Module::with_dialect(Dialect::StaticArkTS);
        let obj_cid = push_arkts_class(&mut m, "Lstd/core/Object;", "Object");
        let byte_cid = push_arkts_class(&mut m, "Lstd/core/Byte;", "Byte");
        m.classes[byte_cid.index()].super_class = Some(obj_cid);
        let double_cid = push_arkts_class(&mut m, "Lstd/core/Double;", "Double");
        m.classes[double_cid.index()].super_class = Some(obj_cid);
        let item_cid = push_arkts_class(&mut m, "Lpkg/Item;", "Item");
        m.classes[item_cid.index()].super_class = Some(obj_cid);
        let sub_item_cid = push_arkts_class(&mut m, "Lpkg/SubItem;", "SubItem");
        m.classes[sub_item_cid.index()].super_class = Some(item_cid);

        let stage_iface = push_arkts_class(&mut m, "Lpkg/Stage;", "Stage");
        m.classes[stage_iface.index()].modifiers = Modifiers::PUBLIC | Modifiers::INTERFACE;
        let stage3_cid = push_arkts_class(&mut m, "Lpkg/Stage3;", "Stage3");
        m.classes[stage3_cid.index()].super_class = Some(obj_cid);
        m.classes[stage3_cid.index()].interfaces.push(stage_iface);

        let obj_ty = Ty::Static(StaticTy::Reference(obj_cid));
        let byte_ty = Ty::Static(StaticTy::Reference(byte_cid));
        let double_ty = Ty::Static(StaticTy::Reference(double_cid));
        let item_ty = Ty::Static(StaticTy::Reference(item_cid));
        let stage_ty = Ty::Static(StaticTy::Reference(stage_iface));
        let stage3_ty = Ty::Static(StaticTy::Reference(stage3_cid));
        let i8_ty = Ty::Static(StaticTy::I8);
        let f64_ty = Ty::Static(StaticTy::F64);
        let void_ty = Ty::Static(StaticTy::Void);

        // `Stage.process(Stage, Object) -> Object` superinterface declaration:
        {
            let sym = m.sym.intern("process");
            let mut fd = FunctionData::with_dialect_and_modifiers(
                stage_iface,
                sym,
                FunctionKind::Function,
                Dialect::StaticArkTS,
                Modifiers::PUBLIC | Modifiers::ABSTRACT,
            );
            fd.sig = Some(Signature {
                return_ty: Some(obj_ty.clone()),
                param_tys: vec![stage_ty, obj_ty.clone()],
            });
            let fid = FuncId::new(m.functions.len() as u32);
            m.functions.push(fd);
            m.classes[stage_iface.index()].methods.push(fid);
        }

        // Stdlib `Byte.toByte`, `Byte.<ctor>`, and `Double.toDouble`:
        let byte_to_byte = push_ext_method(
            &mut m,
            byte_cid,
            "toByte",
            FunctionKind::Function,
            false,
            vec![byte_ty.clone()],
            i8_ty.clone(),
        );
        let byte_ctor = push_ext_method(
            &mut m,
            byte_cid,
            "<ctor>",
            FunctionKind::Constructor,
            false,
            vec![byte_ty.clone(), i8_ty.clone()],
            void_ty.clone(),
        );
        let double_to_double = push_ext_method(
            &mut m,
            double_cid,
            "toDouble",
            FunctionKind::Function,
            false,
            vec![double_ty.clone()],
            f64_ty.clone(),
        );

        // Specialized targets on `Stage3`:
        let stage3_process_i8 = {
            let sym = m.sym.intern("process");
            let mut b = FuncBuilder::in_class(
                &mut m,
                stage3_cid,
                sym,
                FunctionKind::Function,
                Dialect::StaticArkTS,
                FrameAbi::for_static_arkts(false),
                &[stage3_ty.clone(), i8_ty.clone()],
            );
            b.set_modifiers(Modifiers::PUBLIC);
            b.set_sig(Some(Signature {
                return_ty: Some(i8_ty.clone()),
                param_tys: vec![stage3_ty.clone(), i8_ty.clone()],
            }));
            let p_val = b.param(1).unwrap();
            b.ret(Some(p_val));
            b.finish()
        };
        let target_accept_item = push_ext_method(
            &mut m,
            stage3_cid,
            "handleItem",
            FunctionKind::Function,
            false,
            vec![stage3_ty.clone(), item_ty.clone()],
            item_ty.clone(),
        );
        let target_accept_item_and_i8 = push_ext_method(
            &mut m,
            stage3_cid,
            "handlePair",
            FunctionKind::Function,
            false,
            vec![stage3_ty.clone(), item_ty.clone(), i8_ty.clone()],
            void_ty.clone(),
        );
        let target_produce_obj = push_ext_method(
            &mut m,
            stage3_cid,
            "produceMetric",
            FunctionKind::Function,
            false,
            vec![stage3_ty.clone()],
            obj_ty.clone(),
        );
        let target_produce_double = push_ext_method(
            &mut m,
            stage3_cid,
            "produceBoxedMetric",
            FunctionKind::Function,
            false,
            vec![stage3_ty.clone(), item_ty.clone()],
            double_ty.clone(),
        );

        // Positive 1 (`GenericBridges_05.Stage3.process` exact IR shape):
        // nonsynthetic `process(Stage3, Object) -> Object` with accumulator-only
        // `checkcast.nonnull Byte`, devirtualized `call.short Byte.toByte, a1`,
        // `call.virt Stage3.process:(Stage3, i8)`, and `NewObject(Byte) + Byte.<ctor>`.
        let pos_stage3_process = {
            let sym = m.sym.intern("process");
            let mut b = FuncBuilder::in_class(
                &mut m,
                stage3_cid,
                sym,
                FunctionKind::Function,
                Dialect::StaticArkTS,
                FrameAbi::for_static_arkts(false),
                &[stage3_ty.clone(), obj_ty.clone()],
            );
            b.set_modifiers(Modifiers::PUBLIC);
            b.set_sig(Some(Signature {
                return_ty: Some(obj_ty.clone()),
                param_tys: vec![stage3_ty.clone(), obj_ty.clone()],
            }));
            let p_this = b.param(0).unwrap();
            let p_a1 = b.param(1).unwrap();
            let _acc_cast = b.check_cast(p_a1, byte_cid, true);
            let unb = b.call_static(byte_to_byte, [p_a1]);
            let raw_res = b.call_virt(stage3_process_i8, p_this, [unb]);
            let box_obj = b.new_object(byte_cid);
            let _ = b.call_static(byte_ctor, [box_obj, raw_res]);
            b.ret(Some(box_obj));
            b.finish()
        };

        // Positive 2: Accumulator-only `Op::CheckCast` (even copied to a dead
        // accumulator `Op::Mov`) for direct reference parameter narrowing
        // (`Object -> Item` where `CallVirt` passes `a1` directly).
        let pos_acc_ref_narrow = {
            let sym = m.sym.intern("handleItem");
            let mut b = FuncBuilder::in_class(
                &mut m,
                stage3_cid,
                sym,
                FunctionKind::Function,
                Dialect::StaticArkTS,
                FrameAbi::for_static_arkts(false),
                &[stage3_ty.clone(), obj_ty.clone()],
            );
            b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
            b.set_sig(Some(Signature {
                return_ty: Some(obj_ty.clone()),
                param_tys: vec![stage3_ty.clone(), obj_ty.clone()],
            }));
            let p_this = b.param(0).unwrap();
            let p_a1 = b.param(1).unwrap();
            let acc_cast = b.check_cast(p_a1, item_cid, true);
            let _dead_acc_mov = b.emit_val(Op::Mov { src: acc_cast }, item_ty.clone());
            let res = b.call_virt(target_accept_item, p_this, [p_a1]);
            b.ret(Some(res));
            b.finish()
        };

        // Positive 3: Accumulator-only `Op::CheckCast` for post-call return
        // unboxing (`Object -> Double -> f64` where `Double.toDouble` passes
        // `call_res` directly).
        let pos_acc_return_unbox = {
            let sym = m.sym.intern("produceMetric");
            let mut b = FuncBuilder::in_class(
                &mut m,
                stage3_cid,
                sym,
                FunctionKind::Function,
                Dialect::StaticArkTS,
                FrameAbi::for_static_arkts(false),
                std::slice::from_ref(&stage3_ty),
            );
            b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
            b.set_sig(Some(Signature {
                return_ty: Some(f64_ty.clone()),
                param_tys: vec![stage3_ty.clone()],
            }));
            let p_this = b.param(0).unwrap();
            let call_res = b.call_virt(target_produce_obj, p_this, []);
            let _acc_cast = b.check_cast(call_res, double_cid, false);
            let unb = b.call_static(double_to_double, [call_res]);
            b.ret(Some(unb));
            b.finish()
        };

        // Negative 1: Accumulator-style `Op::CheckCast` PLUS a second duplicate
        // `Op::CheckCast(a1, Byte)` -> rejected (`None`).
        let neg_duplicate_acc_cast = {
            let sym = m.sym.intern("process");
            let mut b = FuncBuilder::in_class(
                &mut m,
                stage3_cid,
                sym,
                FunctionKind::Function,
                Dialect::StaticArkTS,
                FrameAbi::for_static_arkts(false),
                &[stage3_ty.clone(), obj_ty.clone()],
            );
            b.set_modifiers(Modifiers::PUBLIC);
            b.set_sig(Some(Signature {
                return_ty: Some(obj_ty.clone()),
                param_tys: vec![stage3_ty.clone(), obj_ty.clone()],
            }));
            let p_this = b.param(0).unwrap();
            let p_a1 = b.param(1).unwrap();
            let _acc_cast_1 = b.check_cast(p_a1, byte_cid, true);
            let _acc_cast_2 = b.check_cast(p_a1, byte_cid, false);
            let unb = b.call_static(byte_to_byte, [p_a1]);
            let raw_res = b.call_virt(stage3_process_i8, p_this, [unb]);
            let box_obj = b.new_object(byte_cid);
            let _ = b.call_static(byte_ctor, [box_obj, raw_res]);
            b.ret(Some(box_obj));
            b.finish()
        };

        // Negative 2: Accumulator-style `Op::CheckCast(a1, Item)` PLUS a second
        // dead narrowing `Op::CheckCast(a1, SubItem)` -> rejected (`None`).
        let neg_extra_subtype_acc_cast = {
            let sym = m.sym.intern("handleItem");
            let mut b = FuncBuilder::in_class(
                &mut m,
                stage3_cid,
                sym,
                FunctionKind::Function,
                Dialect::StaticArkTS,
                FrameAbi::for_static_arkts(false),
                &[stage3_ty.clone(), obj_ty.clone()],
            );
            b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
            b.set_sig(Some(Signature {
                return_ty: Some(obj_ty.clone()),
                param_tys: vec![stage3_ty.clone(), obj_ty.clone()],
            }));
            let p_this = b.param(0).unwrap();
            let p_a1 = b.param(1).unwrap();
            let _acc_cast_item = b.check_cast(p_a1, item_cid, true);
            let _dead_sub_cast = b.check_cast(p_a1, sub_item_cid, false);
            let res = b.call_virt(target_accept_item, p_this, [p_a1]);
            b.ret(Some(res));
            b.finish()
        };

        // Negative 3: Unnecessary accumulator `Op::CheckCast` on an already
        // invariant-equal parameter (`a1: Item -> Item` while `a2: Object -> i8`)
        // must remain unconsumed and fail the exactness sweep (`None`).
        let neg_redundant_invariant_param_cast = {
            let sym = m.sym.intern("handlePair");
            let mut b = FuncBuilder::in_class(
                &mut m,
                stage3_cid,
                sym,
                FunctionKind::Function,
                Dialect::StaticArkTS,
                FrameAbi::for_static_arkts(false),
                &[stage3_ty.clone(), item_ty.clone(), obj_ty.clone()],
            );
            b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
            b.set_sig(Some(Signature {
                return_ty: Some(void_ty.clone()),
                param_tys: vec![stage3_ty.clone(), item_ty.clone(), obj_ty.clone()],
            }));
            let p_this = b.param(0).unwrap();
            let p_a1 = b.param(1).unwrap();
            let p_a2 = b.param(2).unwrap();
            let _unneeded = b.check_cast(p_a1, item_cid, false);
            let _acc_a2 = b.check_cast(p_a2, byte_cid, true);
            let u2 = b.call_static(byte_to_byte, [p_a2]);
            let _ = b.call_virt(target_accept_item_and_i8, p_this, [p_a1, u2]);
            b.ret(None);
            b.finish()
        };

        // Negative 4: Unnecessary accumulator `Op::CheckCast` on an already
        // invariant-equal boxed parameter (`a2: Byte -> i8` while `a1: Object -> Item`)
        // must remain unconsumed and fail the exactness sweep (`None`).
        let neg_redundant_invariant_box_cast = {
            let sym = m.sym.intern("handlePair");
            let mut b = FuncBuilder::in_class(
                &mut m,
                stage3_cid,
                sym,
                FunctionKind::Function,
                Dialect::StaticArkTS,
                FrameAbi::for_static_arkts(false),
                &[stage3_ty.clone(), obj_ty.clone(), byte_ty.clone()],
            );
            b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
            b.set_sig(Some(Signature {
                return_ty: Some(void_ty),
                param_tys: vec![stage3_ty.clone(), obj_ty.clone(), byte_ty],
            }));
            let p_this = b.param(0).unwrap();
            let p_a1 = b.param(1).unwrap();
            let p_a2 = b.param(2).unwrap();
            let _acc_a1 = b.check_cast(p_a1, item_cid, true);
            let _unneeded_box = b.check_cast(p_a2, byte_cid, true);
            let u2 = b.call_static(byte_to_byte, [p_a2]);
            let _ = b.call_virt(target_accept_item_and_i8, p_this, [p_a1, u2]);
            b.ret(None);
            b.finish()
        };

        // Negative 5: Unnecessary post-call accumulator `Op::CheckCast` when
        // `target` already returns `std.core.Double` -> rejected (`None`).
        let neg_redundant_postcall_box_cast = {
            let sym = m.sym.intern("produceBoxedMetric");
            let mut b = FuncBuilder::in_class(
                &mut m,
                stage3_cid,
                sym,
                FunctionKind::Function,
                Dialect::StaticArkTS,
                FrameAbi::for_static_arkts(false),
                &[stage3_ty.clone(), obj_ty.clone()],
            );
            b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
            b.set_sig(Some(Signature {
                return_ty: Some(f64_ty.clone()),
                param_tys: vec![stage3_ty.clone(), obj_ty.clone()],
            }));
            let p_this = b.param(0).unwrap();
            let p_a1 = b.param(1).unwrap();
            let _acc_a1 = b.check_cast(p_a1, item_cid, true);
            let call_res = b.call_virt(target_produce_double, p_this, [p_a1]);
            let _unneeded_ret_cast = b.check_cast(call_res, double_cid, false);
            let unb = b.call_static(double_to_double, [call_res]);
            b.ret(Some(unb));
            b.finish()
        };

        // Negative 6: Misordered pre-call unboxing (`Byte.toByte(a1)` executed
        // BEFORE `CheckCast(a1, Byte)`) -> rejected (`None`).
        let neg_cast_after_unbox = {
            let sym = m.sym.intern("process");
            let mut b = FuncBuilder::in_class(
                &mut m,
                stage3_cid,
                sym,
                FunctionKind::Function,
                Dialect::StaticArkTS,
                FrameAbi::for_static_arkts(false),
                &[stage3_ty.clone(), obj_ty.clone()],
            );
            b.set_modifiers(Modifiers::PUBLIC);
            b.set_sig(Some(Signature {
                return_ty: Some(obj_ty.clone()),
                param_tys: vec![stage3_ty.clone(), obj_ty],
            }));
            let p_this = b.param(0).unwrap();
            let p_a1 = b.param(1).unwrap();
            let unb = b.call_static(byte_to_byte, [p_a1]);
            let _late_cast = b.check_cast(p_a1, byte_cid, true);
            let raw_res = b.call_virt(stage3_process_i8, p_this, [unb]);
            let box_obj = b.new_object(byte_cid);
            let _ = b.call_static(byte_ctor, [box_obj, raw_res]);
            b.ret(Some(box_obj));
            b.finish()
        };

        // Negative 7: Misordered post-call unboxing (`Double.toDouble(call_res)`
        // executed BEFORE `CheckCast(call_res, Double)`) -> rejected (`None`).
        let neg_postcall_cast_after_unbox = {
            let sym = m.sym.intern("produceMetric");
            let mut b = FuncBuilder::in_class(
                &mut m,
                stage3_cid,
                sym,
                FunctionKind::Function,
                Dialect::StaticArkTS,
                FrameAbi::for_static_arkts(false),
                std::slice::from_ref(&stage3_ty),
            );
            b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
            b.set_sig(Some(Signature {
                return_ty: Some(f64_ty),
                param_tys: vec![stage3_ty],
            }));
            let p_this = b.param(0).unwrap();
            let call_res = b.call_virt(target_produce_obj, p_this, []);
            let unb = b.call_static(double_to_double, [call_res]);
            let _late_cast = b.check_cast(call_res, double_cid, false);
            b.ret(Some(unb));
            b.finish()
        };

        let report = verify_module(&m);
        assert!(
            report.is_ok(),
            "accumulator-cast erasure-bridge test module must verify cleanly: {:?}",
            report.errors
        );

        let types = StaticTypeIndex::build(&m);
        assert_eq!(
            verify_static_erasure_bridge(&m, &types, pos_stage3_process),
            Some(VerifiedStaticErasureBridge {
                target_func: stage3_process_i8,
            })
        );
        assert_eq!(
            verify_static_erasure_bridge(&m, &types, pos_acc_ref_narrow),
            Some(VerifiedStaticErasureBridge {
                target_func: target_accept_item,
            })
        );
        assert_eq!(
            verify_static_erasure_bridge(&m, &types, pos_acc_return_unbox),
            Some(VerifiedStaticErasureBridge {
                target_func: target_produce_obj,
            })
        );

        for neg_fid in [
            neg_duplicate_acc_cast,
            neg_extra_subtype_acc_cast,
            neg_redundant_invariant_param_cast,
            neg_redundant_invariant_box_cast,
            neg_redundant_postcall_box_cast,
            neg_cast_after_unbox,
            neg_postcall_cast_after_unbox,
        ] {
            assert_eq!(
                verify_static_erasure_bridge(&m, &types, neg_fid),
                None,
                "expected None for unsound/dead-cast bridge {neg_fid}"
            );
        }
    }
}
