//! Canonical positive closed class-initialization and single-use
//! `Object.defineProperty` descriptor classifier (`#180`).
//!
//! Centralizes engine-neutral ECMAScript / ArkTS class-initialization dominance
//! facts ([`ClosedClassInitFacts`]) and closed single-use `Object.defineProperty`
//! descriptor analysis ([`ClosedDefinePropertyDescs`]) in linear
//! `O(|V| + |E| + |Insts|)` time over monotone CSR value-flow graphs (`0`
//! recursion, `0` cycle-resetting DFS, `N20` deterministic).

use erek_ir::collections::{BitSet, DetHashMap, DetHashSet};
use erek_ir::consts::LitMethodKind;
use erek_ir::function::Inst;
use erek_ir::query::{CarrierPolicy, ValueRoots, is_nullish_with_policy};
use erek_ir::{
    BlockId, CallKind, ClassId, CmpOp, ConstId, ConstView, EnvBase, FuncId, FuncRole, FunctionKind,
    InstId, LexEnvKind, Module, ModuleVarKind, Op, Sym, Ty, ValueDef, ValueId,
};

use crate::callgraph::reactive::peel_callable_func;
use crate::dataflow::{FieldKey, May, SlotFlow, StaticLexEnvIndex, classify_dyn_prop_key};
use crate::module_link::ModuleLinkTable;

/// Maximum bounded hops peeled across single-writer non-`Patch` lexical slots.
const MAX_SINGLE_LEX_PEEL_HOPS: usize = 8;

/// Maximum in-block pre-call property writes permitted on a closed single-use
/// `Object.defineProperty` descriptor object.
const MAX_CLOSED_DESC_WRITES: usize = 6;

#[inline]
const fn pack_lex_kind_slot(kind: LexEnvKind, slot: u16) -> u32 {
    let tag: u32 = match kind {
        LexEnvKind::Plain => 0,
        LexEnvKind::Sendable => 1,
        LexEnvKind::Patch => 2,
    };
    (tag << 16) | (slot as u32)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct RelBlockFrame {
    epoch: u32,
    depth: i32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct SinglePutInfo {
    peeled_val: ValueId,
    sole_put_loc: Option<InstLoc>,
    sole_put_frame: Option<RelBlockFrame>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LexSingleState {
    Single(SinglePutInfo),
    Conflicted,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AllocLattice {
    TopUnset,
    CleanSingle(ValueId),
    Poisoned,
}

struct SingleLexTables {
    may_lex_roots: Vec<ValueId>,
    may_single_lex_src: Vec<Option<ValueId>>,
    dom_lex_roots: Vec<ValueId>,
    dom_single_lex_src: Vec<Option<ValueId>>,
    may_clean_puts: BitSet,
}

#[derive(Clone, Copy)]
struct CandidateLexPut {
    iid: InstId,
    class_id: ClassId,
    kind: LexEnvKind,
    slot: u16,
    value: ValueId,
}

#[derive(Clone, Copy)]
struct CandidateLexGet {
    val: ValueId,
    iid: InstId,
    loc: InstLoc,
    rel_frame: Option<RelBlockFrame>,
    class_id: ClassId,
    kind: LexEnvKind,
    slot: u16,
}

struct CsrValueGraph {
    succ_off: Vec<u32>,
    succ_dst: Vec<ValueId>,
}

impl CsrValueGraph {
    fn build(
        module: &Module,
        num_values: usize,
        single_lex_src: Option<&[Option<ValueId>]>,
    ) -> Self {
        let mut succ_deg = vec![0u32; num_values];
        for vi in 0..num_values {
            let v = ValueId::new(vi as u32);
            if let Some(srcs) = single_lex_src
                && let Some(sv) = srcs.get(vi).copied().flatten()
                && sv != v
                && sv.index() < num_values
            {
                succ_deg[sv.index()] = succ_deg[sv.index()].saturating_add(1);
            }
            let Some(ValueDef::Inst(iid)) = module.value(v).map(|vd| vd.def) else {
                continue;
            };
            let Some(op) = module.inst(iid).map(|i| &i.op) else {
                continue;
            };
            match op {
                Op::Mov { src }
                | Op::CheckCast { val: src, .. }
                | Op::ThrowUndefinedIfHole { value: src, .. }
                | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                    if *src != v && src.index() < num_values {
                        succ_deg[src.index()] = succ_deg[src.index()].saturating_add(1);
                    }
                }
                Op::Phi { entries } => {
                    for e in entries {
                        if e.value.index() < num_values {
                            succ_deg[e.value.index()] = succ_deg[e.value.index()].saturating_add(1);
                        }
                    }
                }
                _ => {}
            }
        }

        let mut succ_off = vec![0u32; num_values + 1];
        for i in 0..num_values {
            succ_off[i + 1] = succ_off[i].saturating_add(succ_deg[i]);
        }
        let mut succ_dst = vec![ValueId::new(0); succ_off[num_values] as usize];
        let mut succ_cur = succ_off[..num_values].to_vec();

        for vi in 0..num_values {
            let v = ValueId::new(vi as u32);
            if let Some(srcs) = single_lex_src
                && let Some(sv) = srcs.get(vi).copied().flatten()
                && sv != v
                && sv.index() < num_values
            {
                let pos = succ_cur[sv.index()] as usize;
                succ_dst[pos] = v;
                succ_cur[sv.index()] += 1;
            }
            let Some(ValueDef::Inst(iid)) = module.value(v).map(|vd| vd.def) else {
                continue;
            };
            let Some(op) = module.inst(iid).map(|i| &i.op) else {
                continue;
            };
            match op {
                Op::Mov { src }
                | Op::CheckCast { val: src, .. }
                | Op::ThrowUndefinedIfHole { value: src, .. }
                | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                    if *src != v && src.index() < num_values {
                        let pos = succ_cur[src.index()] as usize;
                        succ_dst[pos] = v;
                        succ_cur[src.index()] += 1;
                    }
                }
                Op::Phi { entries } => {
                    for e in entries {
                        if e.value.index() < num_values {
                            let pos = succ_cur[e.value.index()] as usize;
                            succ_dst[pos] = v;
                            succ_cur[e.value.index()] += 1;
                        }
                    }
                }
                _ => {}
            }
        }

        Self { succ_off, succ_dst }
    }

    fn propagate_forward_bool(&self, bits: &mut [bool], queue: &mut Vec<ValueId>) {
        while let Some(u) = queue.pop() {
            let ui = u.index();
            let Some(&start_u32) = self.succ_off.get(ui) else {
                continue;
            };
            let Some(&end_u32) = self.succ_off.get(ui + 1) else {
                continue;
            };
            for &v in &self.succ_dst[start_u32 as usize..end_u32 as usize] {
                if let Some(slot) = bits.get_mut(v.index())
                    && !*slot
                {
                    *slot = true;
                    queue.push(v);
                }
            }
        }
    }
}

#[inline]
fn has_val_bit(bits: &[bool], v: ValueId) -> bool {
    bits.get(v.index()).copied().unwrap_or(false)
}

fn is_pure_prim_const(module: &Module, cid: ConstId) -> bool {
    matches!(
        module.consts.get(cid),
        Some(
            ConstView::Undefined
                | ConstView::Hole
                | ConstView::Null
                | ConstView::Bool(_)
                | ConstView::Int32(_)
                | ConstView::Float32(_)
                | ConstView::Number(_)
                | ConstView::Int64(_)
                | ConstView::UInt64(_)
                | ConstView::String(_)
                | ConstView::BigInt(_)
                | ConstView::AccessorPlaceholder
                | ConstView::MethodAffiliate(_)
        )
    )
}

fn is_standard_object_static_builtin(name: &str) -> bool {
    matches!(
        name,
        "defineProperty"
            | "defineProperties"
            | "getOwnPropertyDescriptor"
            | "getOwnPropertyDescriptors"
            | "getOwnPropertyNames"
            | "getOwnPropertySymbols"
            | "getPrototypeOf"
            | "setPrototypeOf"
            | "keys"
            | "values"
            | "entries"
            | "fromEntries"
            | "assign"
            | "create"
            | "freeze"
            | "seal"
            | "preventExtensions"
            | "isFrozen"
            | "isSealed"
            | "isExtensible"
            | "is"
            | "hasOwn"
    )
}

fn is_pure_object_proto_query_method(name: &str) -> bool {
    matches!(
        name,
        "hasOwnProperty"
            | "toString"
            | "toLocaleString"
            | "valueOf"
            | "isPrototypeOf"
            | "propertyIsEnumerable"
    )
}

fn alloc_shape_has_accessor_or_proto(module: &Module, shape: ConstId) -> bool {
    match module.consts.get(shape) {
        Some(ConstView::ObjectLiteral(entries)) => entries.iter().any(|entry| {
            let valid_non_proto_key = matches!(
                module.consts.get(entry.key),
                Some(ConstView::String(s)) if module.sym.resolve(s) != Some("__proto__")
            );
            let is_accessor_val = matches!(
                module.consts.get(entry.value),
                Some(
                    ConstView::AccessorPlaceholder
                        | ConstView::MethodRef {
                            kind: LitMethodKind::Getter | LitMethodKind::Setter,
                            ..
                        }
                )
            );
            !valid_non_proto_key || is_accessor_val
        }),
        Some(ConstView::ArrayLiteral(items)) => {
            if items.is_empty() {
                return false;
            }
            if items.len() % 2 != 0 {
                return true;
            }
            let mut idx = 0usize;
            while idx + 1 < items.len() {
                let k_cid = items[idx];
                let v_cid = items[idx + 1];
                let valid_non_proto_key = matches!(
                    module.consts.get(k_cid),
                    Some(ConstView::String(s)) if module.sym.resolve(s) != Some("__proto__")
                );
                let is_accessor_val = matches!(
                    module.consts.get(v_cid),
                    Some(
                        ConstView::AccessorPlaceholder
                            | ConstView::MethodRef {
                                kind: LitMethodKind::Getter | LitMethodKind::Setter,
                                ..
                            }
                    )
                );
                if !valid_non_proto_key || is_accessor_val {
                    return true;
                }
                idx += 2;
            }
            false
        }
        Some(ConstView::Undefined | ConstView::Null) => false,
        _ => true,
    }
}

fn compute_peeled_lex_roots(
    num_values: usize,
    roots: &ValueRoots,
    single_lex_src: &[Option<ValueId>],
    any_single_get: bool,
) -> (Vec<ValueId>, Vec<u8>) {
    let mut lex_roots: Vec<ValueId> = Vec::with_capacity(num_values);
    let mut hop_counts: Vec<u8> = vec![0u8; num_values];
    for (vi, hop_slot) in hop_counts.iter_mut().enumerate() {
        let start_v = ValueId::new(vi as u32);
        if !any_single_get {
            lex_roots.push(roots.peel(start_v));
            continue;
        }
        let mut cur = start_v;
        let mut hops = 0usize;
        while hops < MAX_SINGLE_LEX_PEEL_HOPS {
            let pv = roots.peel(cur);
            if let Some(sv) = single_lex_src.get(pv.index()).copied().flatten()
                && sv != pv
            {
                cur = sv;
                hops += 1;
                continue;
            }
            cur = pv;
            break;
        }
        lex_roots.push(roots.peel(cur));
        *hop_slot = hops as u8;
    }
    (lex_roots, hop_counts)
}

fn build_single_lex_tables(
    module: &Module,
    roots: &ValueRoots,
    links: &ModuleLinkTable,
    lex_env: &StaticLexEnvIndex,
) -> Option<SingleLexTables> {
    let mut lex_single_val: DetHashMap<(u32, u16), LexSingleState> = DetHashMap::default();
    let mut rec_lex_single_val: DetHashMap<(ClassId, u32), LexSingleState> = DetHashMap::default();
    let mut invalid_rec_lex_slots: DetHashSet<(ClassId, u32)> = DetHashSet::default();
    let mut invalid_patch_rec_slots: DetHashSet<(ClassId, u16)> = DetHashSet::default();
    let mut unsafe_get_lex_slots: DetHashSet<(ClassId, u32)> = DetHashSet::default();
    let mut candidate_puts: Vec<CandidateLexPut> = Vec::new();
    let mut candidate_gets: Vec<CandidateLexGet> = Vec::new();

    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.blocks.is_empty() || fd.role == FuncRole::SyntheticHarness {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            let mut env_epoch: u32 = 0;
            let mut cur_env_depth: i32 = 0;
            for (pos, &iid) in bb.insts.iter().enumerate() {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::NewLexEnv { parent, .. } | Op::NewLexEnvWithName { parent, .. } => {
                        if matches!(parent, EnvBase::Current) {
                            cur_env_depth = cur_env_depth.saturating_add(1);
                        } else {
                            env_epoch = env_epoch.saturating_add(1);
                            cur_env_depth = 0;
                        }
                    }
                    Op::PopLexEnv => {
                        cur_env_depth = cur_env_depth.saturating_sub(1);
                    }
                    Op::GetLexVar {
                        env,
                        level,
                        slot,
                        kind,
                    } if *kind != LexEnvKind::Patch => {
                        let eids = lex_env.env_ids_at(iid);
                        let rel_frame = matches!(env, EnvBase::Current).then(|| RelBlockFrame {
                            epoch: env_epoch,
                            depth: cur_env_depth.saturating_sub(i32::from(*level)),
                        });
                        if eids.len() != 1 {
                            unsafe_get_lex_slots.insert((f_cid, pack_lex_kind_slot(*kind, *slot)));
                        }
                        if (eids.len() == 1 || (eids.is_empty() && rel_frame.is_some()))
                            && let Some(val) = inst.result
                        {
                            let g_cid = links.inst_class(module, iid).unwrap_or(f_cid);
                            candidate_gets.push(CandidateLexGet {
                                val,
                                iid,
                                loc: InstLoc {
                                    func: fid,
                                    block: b,
                                    pos,
                                },
                                rel_frame,
                                class_id: g_cid,
                                kind: *kind,
                                slot: *slot,
                            });
                        }
                    }
                    Op::PutLexVar {
                        env,
                        level,
                        slot,
                        value,
                        kind,
                    } => {
                        let eids = lex_env.env_ids_at(iid);
                        let p_cid = links.inst_class(module, iid).unwrap_or(f_cid);
                        let rec_key = (p_cid, pack_lex_kind_slot(*kind, *slot));
                        let rel_frame = matches!(env, EnvBase::Current).then(|| RelBlockFrame {
                            epoch: env_epoch,
                            depth: cur_env_depth.saturating_sub(i32::from(*level)),
                        });
                        if *kind == LexEnvKind::Patch {
                            rec_lex_single_val.insert(rec_key, LexSingleState::Conflicted);
                        } else {
                            let pv = roots.peel(*value);
                            let rec_loc = (!eids.is_empty()).then_some(InstLoc {
                                func: fid,
                                block: b,
                                pos,
                            });
                            match rec_lex_single_val.get_mut(&rec_key) {
                                None => {
                                    rec_lex_single_val.insert(
                                        rec_key,
                                        LexSingleState::Single(SinglePutInfo {
                                            peeled_val: pv,
                                            sole_put_loc: rec_loc,
                                            sole_put_frame: rel_frame,
                                        }),
                                    );
                                }
                                Some(entry) => match entry {
                                    LexSingleState::Single(info) if info.peeled_val == pv => {
                                        info.sole_put_loc = None;
                                        info.sole_put_frame = None;
                                    }
                                    _ => {
                                        *entry = LexSingleState::Conflicted;
                                    }
                                },
                            }
                        }

                        if eids.is_empty() {
                            if *kind == LexEnvKind::Patch {
                                invalid_patch_rec_slots.insert((p_cid, *slot));
                            } else {
                                invalid_rec_lex_slots.insert(rec_key);
                            }
                        } else {
                            let sole_put_loc = (*kind != LexEnvKind::Patch && eids.len() == 1)
                                .then_some(InstLoc {
                                    func: fid,
                                    block: b,
                                    pos,
                                });
                            if sole_put_loc.is_some() {
                                candidate_puts.push(CandidateLexPut {
                                    iid,
                                    class_id: p_cid,
                                    kind: *kind,
                                    slot: *slot,
                                    value: *value,
                                });
                            }
                            for &eid in eids {
                                let key = (eid, *slot);
                                if *kind == LexEnvKind::Patch {
                                    lex_single_val.insert(key, LexSingleState::Conflicted);
                                } else {
                                    let pv = roots.peel(*value);
                                    match lex_single_val.get_mut(&key) {
                                        None => {
                                            lex_single_val.insert(
                                                key,
                                                LexSingleState::Single(SinglePutInfo {
                                                    peeled_val: pv,
                                                    sole_put_loc,
                                                    sole_put_frame: rel_frame,
                                                }),
                                            );
                                        }
                                        Some(entry) => match entry {
                                            LexSingleState::Single(info)
                                                if info.peeled_val == pv =>
                                            {
                                                // Multiple `PutLexVar` sites write the same peeled
                                                // value: still valid for MAY peeling, but no sole
                                                // dominating write site exists for MUST peeling.
                                                info.sole_put_loc = None;
                                                info.sole_put_frame = None;
                                            }
                                            _ => {
                                                *entry = LexSingleState::Conflicted;
                                            }
                                        },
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

    if lex_single_val.is_empty() && rec_lex_single_val.is_empty() {
        return None;
    }

    let num_values = module.values.len();
    let mut may_single_lex_src: Vec<Option<ValueId>> = vec![None; num_values];
    let mut dom_single_lex_src: Vec<Option<ValueId>> = vec![None; num_values];
    let mut any_may_get = false;
    let mut any_dom_get = false;

    for g in candidate_gets {
        if g.val.index() >= num_values {
            continue;
        }
        let rec_key = (g.class_id, pack_lex_kind_slot(g.kind, g.slot));
        if invalid_rec_lex_slots.contains(&rec_key)
            || invalid_patch_rec_slots.contains(&(g.class_id, g.slot))
        {
            continue;
        }
        let eids = lex_env.env_ids_at(g.iid);
        if let [eid] = eids {
            if let Some(&LexSingleState::Single(info)) = lex_single_val.get(&(*eid, g.slot))
                && info.peeled_val != g.val
            {
                may_single_lex_src[g.val.index()] = Some(info.peeled_val);
                any_may_get = true;
                if let Some(put_loc) = info.sole_put_loc
                    && put_loc.func == g.loc.func
                    && put_loc.block == g.loc.block
                    && put_loc.pos < g.loc.pos
                {
                    dom_single_lex_src[g.val.index()] = Some(info.peeled_val);
                    any_dom_get = true;
                }
            }
        } else if eids.is_empty()
            && let Some(&LexSingleState::Single(info)) = rec_lex_single_val.get(&rec_key)
            && info.peeled_val != g.val
            && let Some(put_loc) = info.sole_put_loc
            && put_loc.func == g.loc.func
            && put_loc.block == g.loc.block
            && put_loc.pos < g.loc.pos
            && info.sole_put_frame.is_some()
            && info.sole_put_frame == g.rel_frame
        {
            may_single_lex_src[g.val.index()] = Some(info.peeled_val);
            dom_single_lex_src[g.val.index()] = Some(info.peeled_val);
            any_may_get = true;
            any_dom_get = true;
        }
    }

    let (may_lex_roots, may_hop_counts) =
        compute_peeled_lex_roots(num_values, roots, &may_single_lex_src, any_may_get);
    let (dom_lex_roots, _) =
        compute_peeled_lex_roots(num_values, roots, &dom_single_lex_src, any_dom_get);

    let mut may_clean_puts = BitSet::new(module.insts.len());
    for put in candidate_puts {
        let rec_key = (put.class_id, pack_lex_kind_slot(put.kind, put.slot));
        if invalid_rec_lex_slots.contains(&rec_key)
            || invalid_patch_rec_slots.contains(&(put.class_id, put.slot))
            || unsafe_get_lex_slots.contains(&rec_key)
        {
            continue;
        }
        let pv = roots.peel(put.value);
        let hops = may_hop_counts.get(put.value.index()).copied().unwrap_or(0) as usize;
        if hops.saturating_add(1) >= MAX_SINGLE_LEX_PEEL_HOPS {
            continue;
        }
        if let [eid] = lex_env.env_ids_at(put.iid)
            && matches!(
                lex_single_val.get(&(*eid, put.slot)),
                Some(LexSingleState::Single(info)) if info.peeled_val == pv
            )
        {
            may_clean_puts.set(put.iid.index());
        }
    }

    Some(SingleLexTables {
        may_lex_roots,
        may_single_lex_src,
        dom_lex_roots,
        dom_single_lex_src,
        may_clean_puts,
    })
}

/// Whole-module linear-time closed class-initialization and dominance-interruption
/// facts (`O(|V| + |E| + |Insts|)`, zero recursion, `N20` deterministic).
///
/// Precomputes unary and optional single-writer lexical peeling, global `Object`
/// and `Object.prototype` cleanliness, pure-primitive carrier reachability, and
/// non-escaping accessor-free `Op::AllocObject` reachability for canonical
/// straight-line class-initialization dominance checks.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClosedClassInitFacts {
    peel_roots: Vec<ValueId>,
    lex_peel_roots: Vec<ValueId>,
    dom_lex_peel_roots: Vec<ValueId>,
    clean_single_lex_puts: BitSet,
    definite_class_vals: BitSet,
    pure_prim_vals: BitSet,
    clean_single_alloc_objs: BitSet,
    clean_object_global_vals: BitSet,
    may_alias_object_proto_bits: BitSet,
    known_non_obj_proto_vals: BitSet,
    object_builtin_unmutated: bool,
    object_proto_clean: bool,
    object_proto_escaped: bool,
}

impl ClosedClassInitFacts {
    /// Build [`ClosedClassInitFacts`] from solved class and prototype [`SlotFlow`]
    /// tables (without cross-function lexical slot peeling).
    #[must_use]
    pub fn build_from_slot_flows(
        module: &Module,
        val_cls: &SlotFlow<May<InstId>>,
        proto_to_cls: &SlotFlow<May<InstId>>,
    ) -> Self {
        let _ = val_cls;
        Self::build_with_carriers(
            module,
            None,
            |_| false,
            |v| {
                !is_undominated_slot_load_or_phi_val(module, v)
                    && proto_to_cls.value(v).is_some_and(|pf| {
                        !pf.has_overflow()
                            && !pf.has_escaped()
                            && !pf.has_external()
                            && !pf.known.is_empty()
                    })
            },
        )
    }

    /// Build [`ClosedClassInitFacts`] over caller-provided definite-class and
    /// non-`Object.prototype` carrier predicates, with optional single-writer
    /// non-`Patch` lexical slot peeling when `lex_env_opt` is `Some`.
    #[must_use]
    pub fn build_with_carriers(
        module: &Module,
        lex_env_opt: Option<(&ModuleLinkTable, &StaticLexEnvIndex)>,
        is_definite_class_val: impl Fn(ValueId) -> bool,
        is_known_non_obj_proto_carrier: impl Fn(ValueId) -> bool,
    ) -> Self {
        let num_values = module.values.len();
        let roots = ValueRoots::build(module, CarrierPolicy::CHECK_CAST_AND_HOLE_GUARDS);
        let peel_roots = roots.as_slice().to_vec();
        let single_lex = lex_env_opt
            .and_then(|(links, lex_env)| build_single_lex_tables(module, &roots, links, lex_env));

        let peel_fast = |v: ValueId| -> ValueId { peel_roots.get(v.index()).copied().unwrap_or(v) };
        let peel_may_lex_fast = |v: ValueId| -> ValueId {
            single_lex
                .as_ref()
                .and_then(|sl| sl.may_lex_roots.get(v.index()).copied())
                .unwrap_or_else(|| peel_fast(v))
        };
        let peel_dom_lex_fast = |v: ValueId| -> ValueId {
            single_lex
                .as_ref()
                .and_then(|sl| sl.dom_lex_roots.get(v.index()).copied())
                .unwrap_or_else(|| peel_fast(v))
        };

        let may_csr = CsrValueGraph::build(
            module,
            num_values,
            single_lex
                .as_ref()
                .map(|sl| sl.may_single_lex_src.as_slice()),
        );
        let dom_csr = CsrValueGraph::build(
            module,
            num_values,
            single_lex
                .as_ref()
                .map(|sl| sl.dom_single_lex_src.as_slice()),
        );
        let is_dom_single_lex_carrier = |vi: usize| -> bool {
            single_lex
                .as_ref()
                .and_then(|sl| sl.dom_single_lex_src.get(vi).copied().flatten())
                .is_some()
        };
        let is_dom_value_carrier = |vi: usize, v: ValueId| -> bool {
            if is_dom_single_lex_carrier(vi) {
                return true;
            }
            match module.value(v).map(|vd| vd.def) {
                Some(ValueDef::Inst(iid)) => match module.inst(iid).map(|i| &i.op) {
                    Some(
                        Op::Mov { src }
                        | Op::CheckCast { val: src, .. }
                        | Op::ThrowUndefinedIfHole { value: src, .. }
                        | Op::ThrowUndefinedIfHoleWithName { value: src, .. },
                    ) => *src != v,
                    Some(Op::Phi { entries }) => !entries.is_empty(),
                    _ => false,
                },
                _ => false,
            }
        };

        // Precompute `definite_class_vals` bitset in `O(|V| + |E|)` via 2-boolean
        // monotone forward propagation over `dom_csr`.
        let mut has_def_cls_seed = vec![false; num_values];
        let mut not_def_cls = vec![false; num_values];
        let mut q_def_cls_seed: Vec<ValueId> = Vec::new();
        let mut q_not_def_cls: Vec<ValueId> = Vec::new();
        for vi in 0..num_values {
            let v = ValueId::new(vi as u32);
            if is_dom_value_carrier(vi, v) {
                continue;
            }
            let is_seed = match module.value(v).and_then(|vd| match vd.def {
                ValueDef::Inst(iid) => module.inst(iid).map(|i| &i.op),
                _ => None,
            }) {
                Some(Op::DefineClass(_) | Op::DefineSendableClass(_)) => true,
                Some(Op::GetLexVar { .. }) => false,
                Some(Op::LoadModuleVar { kind, .. }) if kind.is_local() => false,
                Some(_) => is_definite_class_val(v),
                None => false,
            };
            if is_seed {
                has_def_cls_seed[vi] = true;
                q_def_cls_seed.push(v);
            } else {
                not_def_cls[vi] = true;
                q_not_def_cls.push(v);
            }
        }
        dom_csr.propagate_forward_bool(&mut has_def_cls_seed, &mut q_def_cls_seed);
        dom_csr.propagate_forward_bool(&mut not_def_cls, &mut q_not_def_cls);

        let mut definite_class_vals = BitSet::new(num_values);
        for vi in 0..num_values {
            if has_def_cls_seed[vi] && !not_def_cls[vi] {
                definite_class_vals.set(vi);
            }
        }
        drop((has_def_cls_seed, not_def_cls));
        let is_def_cls = |v: ValueId| -> bool {
            v.index() < num_values && definite_class_vals.contains(v.index())
        };

        let mut q: Vec<ValueId> = Vec::new();

        // 1(a). `may_alias_global_this` (MAY) & structural `clean_global_this` (MUST)
        let mut may_alias_global_this = vec![false; num_values];
        let mut has_clean_glob_this_seed = vec![false; num_values];
        let mut not_clean_glob_this = vec![false; num_values];
        let mut q_clean_gt: Vec<ValueId> = Vec::new();
        let mut q_not_gt: Vec<ValueId> = Vec::new();

        for vi in 0..num_values {
            let v = ValueId::new(vi as u32);
            let is_gt_seed = match module.value(v).and_then(|vd| match vd.def {
                ValueDef::Inst(iid) => module.inst(iid).map(|i| &i.op),
                _ => None,
            }) {
                Some(Op::LoadGlobalObject) => true,
                Some(Op::TryGetGlobal { name, .. }) => matches!(
                    module.sym.resolve(*name),
                    Some("globalThis" | "global" | "window" | "self")
                ),
                _ => false,
            };
            if is_gt_seed {
                may_alias_global_this[vi] = true;
                q.push(v);
                has_clean_glob_this_seed[vi] = true;
                q_clean_gt.push(v);
            } else if !is_dom_value_carrier(vi, v) {
                not_clean_glob_this[vi] = true;
                q_not_gt.push(v);
            }
        }
        may_csr.propagate_forward_bool(&mut may_alias_global_this, &mut q);
        dom_csr.propagate_forward_bool(&mut has_clean_glob_this_seed, &mut q_clean_gt);
        dom_csr.propagate_forward_bool(&mut not_clean_glob_this, &mut q_not_gt);
        let is_clean_global_this = |v: ValueId| -> bool {
            has_val_bit(&has_clean_glob_this_seed, v) && !has_val_bit(&not_clean_glob_this, v)
        };

        // 1(b). Structural `clean_object_global_vals` (MUST) over `dom_csr`.
        let mut has_obj_glob_seed = vec![false; num_values];
        let mut not_obj_glob = vec![false; num_values];
        let mut q_obj_seed: Vec<ValueId> = Vec::new();
        let mut q_not_obj: Vec<ValueId> = Vec::new();

        for vi in 0..num_values {
            let v = ValueId::new(vi as u32);
            let op_opt = module.value(v).and_then(|vd| match vd.def {
                ValueDef::Inst(iid) => module.inst(iid).map(|i| &i.op),
                _ => None,
            });
            let clean_seed = match op_opt {
                Some(Op::TryGetGlobal { name, .. }) => module.sym.resolve(*name) == Some("Object"),
                Some(Op::LoadProp { object, name }) => {
                    module.sym.resolve(*name) == Some("Object") && is_clean_global_this(*object)
                }
                Some(Op::LoadPropDyn { object, key }) => {
                    matches!(
                        classify_dyn_prop_key(module, peel_fast(*key)),
                        FieldKey::Named(s) if module.sym.resolve(s) == Some("Object")
                    ) && is_clean_global_this(*object)
                }
                _ => false,
            };
            if clean_seed {
                has_obj_glob_seed[vi] = true;
                q_obj_seed.push(v);
            } else if !is_dom_value_carrier(vi, v) {
                not_obj_glob[vi] = true;
                q_not_obj.push(v);
            }
        }
        dom_csr.propagate_forward_bool(&mut has_obj_glob_seed, &mut q_obj_seed);
        dom_csr.propagate_forward_bool(&mut not_obj_glob, &mut q_not_obj);

        let mut clean_object_global_vals = BitSet::new(num_values);
        for vi in 0..num_values {
            if has_obj_glob_seed[vi] && !not_obj_glob[vi] {
                clean_object_global_vals.set(vi);
            }
        }
        let is_clean_obj_glob = |v: ValueId| -> bool {
            v.index() < num_values && clean_object_global_vals.contains(v.index())
        };
        drop((
            has_clean_glob_this_seed,
            not_clean_glob_this,
            has_obj_glob_seed,
            not_obj_glob,
        ));

        // 1(c). Coupled 2-pass MAY reachability for `may_alias_object_global` and
        //       `may_alias_object_proto` (including `Object.prototype.constructor`,
        //       `({}).constructor`, `*.constructor.prototype`, and `*.getPrototypeOf(...)`).
        let mut may_be_plain_alloc = vec![false; num_values];
        let mut may_be_ctor_prop_load = vec![false; num_values];
        for (vi, slot) in may_be_plain_alloc.iter_mut().enumerate() {
            let v = ValueId::new(vi as u32);
            let op_opt = module.value(v).and_then(|vd| match vd.def {
                ValueDef::Inst(iid) => module.inst(iid).map(|i| &i.op),
                _ => None,
            });
            if matches!(op_opt, Some(Op::AllocObject { .. })) {
                *slot = true;
                q.push(v);
            }
        }
        may_csr.propagate_forward_bool(&mut may_be_plain_alloc, &mut q);

        for (vi, slot) in may_be_ctor_prop_load.iter_mut().enumerate() {
            let v = ValueId::new(vi as u32);
            let is_ctor_load = match module.value(v).and_then(|vd| match vd.def {
                ValueDef::Inst(iid) => module.inst(iid).map(|i| &i.op),
                _ => None,
            }) {
                Some(Op::LoadProp { name, .. }) => module.sym.resolve(*name) == Some("constructor"),
                Some(Op::LoadPropDyn { key, .. }) => !matches!(
                    classify_dyn_prop_key(module, peel_fast(*key)),
                    FieldKey::Named(s) if module.sym.resolve(s) != Some("constructor")
                ),
                _ => false,
            };
            if is_ctor_load {
                *slot = true;
                q.push(v);
            }
        }
        may_csr.propagate_forward_bool(&mut may_be_ctor_prop_load, &mut q);

        let mut may_alias_object_global = vec![false; num_values];
        let mut may_alias_object_proto = vec![false; num_values];
        let mut alias_pass = 0usize;
        while alias_pass < 2 {
            alias_pass += 1;

            for (vi, slot) in may_alias_object_global.iter_mut().enumerate() {
                if *slot {
                    continue;
                }
                let v = ValueId::new(vi as u32);
                let op_opt = module.value(v).and_then(|vd| match vd.def {
                    ValueDef::Inst(iid) => module.inst(iid).map(|i| &i.op),
                    _ => None,
                });
                let may_seed = match op_opt {
                    Some(Op::TryGetGlobal { name, .. }) => {
                        module.sym.resolve(*name) == Some("Object")
                    }
                    Some(Op::LoadProp { object, name }) => match module.sym.resolve(*name) {
                        Some("Object") => has_val_bit(&may_alias_global_this, *object),
                        Some("constructor") => {
                            has_val_bit(&may_alias_object_proto, *object)
                                || has_val_bit(&may_be_plain_alloc, *object)
                        }
                        _ => false,
                    },
                    Some(Op::LoadPropDyn { object, key }) => {
                        let key_cls = classify_dyn_prop_key(module, peel_fast(*key));
                        let may_obj = !matches!(
                            key_cls,
                            FieldKey::Named(s) if module.sym.resolve(s) != Some("Object")
                        );
                        let may_ctor = !matches!(
                            key_cls,
                            FieldKey::Named(s) if module.sym.resolve(s) != Some("constructor")
                        );
                        (may_obj && has_val_bit(&may_alias_global_this, *object))
                            || (may_ctor
                                && (has_val_bit(&may_alias_object_proto, *object)
                                    || has_val_bit(&may_be_plain_alloc, *object)))
                    }
                    _ => false,
                };
                if may_seed {
                    *slot = true;
                    q.push(v);
                }
            }
            may_csr.propagate_forward_bool(&mut may_alias_object_global, &mut q);

            for (vi, slot) in may_alias_object_proto.iter_mut().enumerate() {
                if *slot {
                    continue;
                }
                let v = ValueId::new(vi as u32);
                let may_hold_object_ctor = |obj: ValueId| -> bool {
                    has_val_bit(&may_alias_object_global, obj)
                        || has_val_bit(&may_be_ctor_prop_load, obj)
                        || has_val_bit(&may_be_ctor_prop_load, peel_may_lex_fast(obj))
                };
                let is_seed = match module.value(v).and_then(|vd| match vd.def {
                    ValueDef::Inst(iid) => module.inst(iid).map(|i| &i.op),
                    _ => None,
                }) {
                    Some(Op::LoadProp { object, name }) => match module.sym.resolve(*name) {
                        Some("__proto__") => true,
                        Some("prototype") => may_hold_object_ctor(*object),
                        _ => false,
                    },
                    Some(Op::LoadPropDyn { object, key }) => {
                        match classify_dyn_prop_key(module, peel_fast(*key)) {
                            FieldKey::Named(s) => match module.sym.resolve(s) {
                                Some("__proto__") => true,
                                Some("prototype") => may_hold_object_ctor(*object),
                                _ => false,
                            },
                            _ => may_hold_object_ctor(*object),
                        }
                    }
                    Some(Op::Call { callee, .. }) => {
                        resolve_callee_prop_load(module, &peel_fast, &peel_may_lex_fast, *callee)
                            .and_then(|(_, msym)| module.sym.resolve(msym))
                            == Some("getPrototypeOf")
                    }
                    _ => false,
                };
                if is_seed {
                    *slot = true;
                    q.push(v);
                }
            }
            may_csr.propagate_forward_bool(&mut may_alias_object_proto, &mut q);
        }
        drop((may_be_plain_alloc, may_be_ctor_prop_load));

        // 1(d). `pure_prim_vals` (MUST) & `is_known_non_obj_proto` (MUST)
        let mut has_prim_seed = vec![false; num_values];
        let mut not_pure_prim = vec![false; num_values];
        let mut has_non_obj_proto_seed = vec![false; num_values];
        let mut not_known_non_obj_proto = vec![false; num_values];
        let mut q_prim_seed: Vec<ValueId> = Vec::new();
        let mut q_not_prim: Vec<ValueId> = Vec::new();
        let mut q_non_obj_seed: Vec<ValueId> = Vec::new();
        let mut q_not_non_obj: Vec<ValueId> = Vec::new();

        for vi in 0..num_values {
            let v = ValueId::new(vi as u32);
            let Some(vd) = module.value(v) else {
                not_pure_prim[vi] = true;
                not_known_non_obj_proto[vi] = true;
                continue;
            };

            if matches!(vd.ty, Ty::DynPrim(_)) {
                has_prim_seed[vi] = true;
                q_prim_seed.push(v);
            } else if !is_dom_value_carrier(vi, v) {
                match vd.def {
                    ValueDef::Const(cid) => {
                        if is_pure_prim_const(module, cid) {
                            has_prim_seed[vi] = true;
                            q_prim_seed.push(v);
                        } else {
                            not_pure_prim[vi] = true;
                            q_not_prim.push(v);
                        }
                    }
                    ValueDef::Param(_) | ValueDef::ExceptionParam(_) => {
                        not_pure_prim[vi] = true;
                        q_not_prim.push(v);
                    }
                    ValueDef::Inst(iid) => match module.inst(iid).map(|i| &i.op) {
                        Some(Op::LoadConst(cid)) => {
                            if is_pure_prim_const(module, *cid) {
                                has_prim_seed[vi] = true;
                                q_prim_seed.push(v);
                            } else {
                                not_pure_prim[vi] = true;
                                q_not_prim.push(v);
                            }
                        }
                        Some(
                            Op::BinaryOp { .. }
                            | Op::UnaryOp { .. }
                            | Op::Compare { .. }
                            | Op::DeleteProp { .. }
                            | Op::TestProp { .. }
                            | Op::TestPrivate { .. }
                            | Op::NextPropName { .. }
                            | Op::GetResumeMode { .. },
                        ) => {
                            has_prim_seed[vi] = true;
                            q_prim_seed.push(v);
                        }
                        _ => {
                            not_pure_prim[vi] = true;
                            q_not_prim.push(v);
                        }
                    },
                }
            }

            if !is_dom_value_carrier(vi, v) {
                if is_def_cls(v) || is_known_non_obj_proto_carrier(v) {
                    has_non_obj_proto_seed[vi] = true;
                    q_non_obj_seed.push(v);
                } else {
                    match vd.def {
                        ValueDef::Inst(iid) => match module.inst(iid).map(|i| &i.op) {
                            Some(
                                Op::AllocObject { .. }
                                | Op::AllocArray { .. }
                                | Op::AllocClosure { .. }
                                | Op::AllocRegExp { .. }
                                | Op::DefineFunc { .. }
                                | Op::NewObject { .. }
                                | Op::NewArray { .. }
                                | Op::CreateObjectWithExcludedKeys { .. }
                                | Op::CreateIterResultObj { .. }
                                | Op::DefineClass(_)
                                | Op::DefineSendableClass(_),
                            ) => {
                                has_non_obj_proto_seed[vi] = true;
                                q_non_obj_seed.push(v);
                            }
                            Some(Op::LoadProp { object, name })
                                if module.sym.resolve(*name) == Some("prototype")
                                    && is_def_cls(*object) =>
                            {
                                has_non_obj_proto_seed[vi] = true;
                                q_non_obj_seed.push(v);
                            }
                            Some(Op::LoadPropDyn { object, key })
                                if is_def_cls(*object)
                                    && matches!(
                                        classify_dyn_prop_key(module, peel_fast(*key)),
                                        FieldKey::Named(s) if module.sym.resolve(s) == Some("prototype")
                                    ) =>
                            {
                                has_non_obj_proto_seed[vi] = true;
                                q_non_obj_seed.push(v);
                            }
                            Some(Op::Call {
                                callee,
                                this,
                                args,
                                kind: CallKind::New | CallKind::Direct | CallKind::Dynamic,
                            }) if args.is_empty()
                                && is_clean_obj_glob(*callee)
                                && this
                                    .is_none_or(|t| !has_val_bit(&may_alias_object_global, t)) =>
                            {
                                has_non_obj_proto_seed[vi] = true;
                                q_non_obj_seed.push(v);
                            }
                            _ => {
                                not_known_non_obj_proto[vi] = true;
                                q_not_non_obj.push(v);
                            }
                        },
                        _ => {
                            not_known_non_obj_proto[vi] = true;
                            q_not_non_obj.push(v);
                        }
                    }
                }
            }
        }

        dom_csr.propagate_forward_bool(&mut has_prim_seed, &mut q_prim_seed);
        dom_csr.propagate_forward_bool(&mut not_pure_prim, &mut q_not_prim);
        dom_csr.propagate_forward_bool(&mut has_non_obj_proto_seed, &mut q_non_obj_seed);
        dom_csr.propagate_forward_bool(&mut not_known_non_obj_proto, &mut q_not_non_obj);

        let mut pure_prim_vals = BitSet::new(num_values);
        for vi in 0..num_values {
            if has_prim_seed[vi] && !not_pure_prim[vi] {
                pure_prim_vals.set(vi);
            }
        }
        drop((has_prim_seed, not_pure_prim));

        let mut may_alias_object_proto_bits = BitSet::new(num_values);
        for (vi, &flag) in may_alias_object_proto.iter().enumerate() {
            if flag {
                may_alias_object_proto_bits.set(vi);
            }
        }

        let mut known_non_obj_proto_vals = BitSet::new(num_values);
        for vi in 0..num_values {
            if has_non_obj_proto_seed[vi] && !not_known_non_obj_proto[vi] {
                known_non_obj_proto_vals.set(vi);
            }
        }
        drop((has_non_obj_proto_seed, not_known_non_obj_proto));

        let is_known_non_obj_proto =
            |v: ValueId| -> bool { known_non_obj_proto_vals.contains(v.index()) };
        let is_fresh_alloc_val = |v: ValueId| -> bool {
            let pv = peel_fast(v);
            let pdom = peel_dom_lex_fast(v);
            let is_raw_fresh = |u: ValueId| -> bool {
                matches!(
                    module.value(u).and_then(|vd| match vd.def {
                        ValueDef::Inst(iid) => module.inst(iid).map(|i| &i.op),
                        _ => None,
                    }),
                    Some(Op::AllocObject { .. } | Op::AllocArray { .. })
                )
            };
            is_raw_fresh(pv) || (pdom != pv && is_raw_fresh(pdom))
        };
        let clean_single_lex_puts = single_lex
            .as_ref()
            .map_or_else(BitSet::default, |sl| sl.may_clean_puts.clone());

        // 2. Pass A (`O(|Insts|)`): finalize `object_builtin_unmutated`, `object_proto_clean`,
        //    and `object_proto_escaped` across the entire module before classifying clean
        //    `Object.defineProperty` calls.
        let clean_audit = audit_object_and_proto_cleanliness(
            module,
            &peel_fast,
            &peel_may_lex_fast,
            &peel_dom_lex_fast,
            &clean_single_lex_puts,
            &may_alias_global_this,
            &may_alias_object_global,
            &may_alias_object_proto,
            &is_clean_obj_glob,
            &is_known_non_obj_proto,
            &is_fresh_alloc_val,
        );
        let object_builtin_unmutated = clean_audit.object_builtin_unmutated;
        let object_proto_clean = clean_audit.object_proto_clean;
        let object_proto_escaped = clean_audit.object_proto_escaped;

        drop((
            may_csr,
            may_alias_global_this,
            may_alias_object_global,
            may_alias_object_proto,
        ));

        // 3. Pass B (`O(|Insts| + |V| + |E|)`): compute `clean_single_alloc_objs` using
        //    `may` backward hazard propagation and `dom` forward 3-state lattice propagation.
        let clean_single_alloc_objs = compute_clean_single_alloc_objs(
            module,
            num_values,
            &dom_csr,
            single_lex
                .as_ref()
                .map(|sl| sl.may_single_lex_src.as_slice()),
            single_lex
                .as_ref()
                .map(|sl| sl.dom_single_lex_src.as_slice()),
            &clean_single_lex_puts,
            &peel_fast,
            &peel_may_lex_fast,
            &peel_dom_lex_fast,
            &clean_object_global_vals,
            object_builtin_unmutated,
        );

        let (lex_peel_roots, dom_lex_peel_roots) = single_lex.map_or_else(
            || (Vec::new(), Vec::new()),
            |sl| (sl.may_lex_roots, sl.dom_lex_roots),
        );

        Self {
            peel_roots,
            lex_peel_roots,
            dom_lex_peel_roots,
            clean_single_lex_puts,
            definite_class_vals,
            pure_prim_vals,
            clean_single_alloc_objs,
            clean_object_global_vals,
            may_alias_object_proto_bits,
            known_non_obj_proto_vals,
            object_builtin_unmutated,
            object_proto_clean,
            object_proto_escaped,
        }
    }

    /// Peel unary `Mov`, `CheckCast`, and `ThrowUndefinedIfHole*` carriers in `O(1)`.
    #[must_use]
    #[inline]
    pub fn peel(&self, v: ValueId) -> ValueId {
        self.peel_roots.get(v.index()).copied().unwrap_or(v)
    }

    /// Peel unary carriers plus bounded (`<= 8` hops) single-writer non-`Patch`
    /// `GetLexVar` slots in `O(1)` when built with `lex_env_opt` (or fall back
    /// to [`Self::peel`] otherwise).
    #[must_use]
    #[inline]
    pub fn peel_with_single_lex(&self, v: ValueId) -> ValueId {
        self.lex_peel_roots
            .get(v.index())
            .copied()
            .unwrap_or_else(|| self.peel(v))
    }

    /// Whether global `Object` and `Object.{defineProperty, getOwnPropertyDescriptor}`
    /// are proven free of rebinding, deletion, mutation, or escaping uses.
    #[must_use]
    #[inline]
    pub const fn object_builtin_unmutated(&self) -> bool {
        self.object_builtin_unmutated
    }

    /// Whether [`Self::object_builtin_unmutated`] holds and `Object.prototype`
    /// has zero mutating or escaping uses across the module.
    #[must_use]
    #[inline]
    pub const fn object_proto_clean(&self) -> bool {
        self.object_proto_clean
    }

    /// Whether `v` is proven to hold a closed non-empty set of internal class
    /// constructor values (`DefineClass` / `DefineSendableClass`).
    #[must_use]
    #[inline]
    pub fn is_definite_class_val(&self, v: ValueId) -> bool {
        self.definite_class_vals.contains(v.index())
    }

    /// Whether `v` is proven to evaluate exclusively to primitive ECMAScript
    /// values (incapable of running user `valueOf` / `toString` / `@@toPrimitive` hooks).
    #[must_use]
    #[inline]
    pub fn is_pure_prim(&self, v: ValueId) -> bool {
        self.pure_prim_vals.contains(v.index())
    }

    /// Whether `v` resolves to a single concrete `Op::AllocObject` site free of
    /// own accessors, `__proto__` mutations, dynamic writes, and non-`defineProperty` escapes.
    #[must_use]
    #[inline]
    pub fn is_clean_single_alloc_obj(&self, v: ValueId) -> bool {
        self.clean_single_alloc_objs.contains(v.index())
    }

    /// Whether `v` resolves across unary guards, single-writer non-`Patch`
    /// lexical slots, and homogeneous `Phi` merges to a direct global `Object`
    /// load (`TryGetGlobal("Object")` or `globalThis.Object`).
    #[must_use]
    #[inline]
    pub fn is_clean_object_global_val(&self, v: ValueId) -> bool {
        self.clean_object_global_vals.contains(v.index())
    }

    /// Peel unary carriers plus bounded (`<= 8` hops) dominated same-block
    /// single-writer non-`Patch` `GetLexVar` slots in `O(1)` when built with
    /// `lex_env_opt` (or fall back to [`Self::peel`] otherwise).
    #[must_use]
    #[inline]
    pub fn peel_with_dom_single_lex(&self, v: ValueId) -> ValueId {
        self.dom_lex_peel_roots
            .get(v.index())
            .copied()
            .unwrap_or_else(|| self.peel(v))
    }

    fn is_proven_non_hole_val(&self, module: &Module, v: ValueId) -> bool {
        if self.is_definite_class_val(v)
            || self.is_clean_single_alloc_obj(v)
            || self.is_clean_object_global_val(v)
        {
            return true;
        }
        let pv = self.peel_with_dom_single_lex(v);
        if self.is_definite_class_val(pv)
            || self.is_clean_single_alloc_obj(pv)
            || self.is_clean_object_global_val(pv)
        {
            return true;
        }
        match module.value(pv).map(|vd| vd.def) {
            Some(ValueDef::Const(cid)) => module
                .consts
                .get(cid)
                .is_some_and(|cv| !matches!(cv, ConstView::Hole)),
            Some(ValueDef::Inst(iid)) => match module.inst(iid).map(|i| &i.op) {
                Some(Op::LoadConst(cid)) => module
                    .consts
                    .get(*cid)
                    .is_some_and(|cv| !matches!(cv, ConstView::Hole)),
                Some(
                    Op::AllocObject { .. }
                    | Op::AllocArray { .. }
                    | Op::AllocClosure { .. }
                    | Op::AllocRegExp { .. }
                    | Op::DefineFunc { .. }
                    | Op::DefineMethod { .. }
                    | Op::DefineClass(_)
                    | Op::DefineSendableClass(_)
                    | Op::LoadGlobalObject,
                ) => true,
                _ => false,
            },
            _ => false,
        }
    }

    /// Return `Some("defineProperty" | "getOwnPropertyDescriptor")` when
    /// [`Self::object_builtin_unmutated`] holds and `callee` peels to a direct
    /// property load of `"defineProperty"` or `"getOwnPropertyDescriptor"` on
    /// [`Self::is_clean_object_global_val`].
    #[must_use]
    pub fn is_clean_object_builtin_call<'m>(
        &self,
        module: &'m Module,
        callee: ValueId,
    ) -> Option<&'m str> {
        if !self.object_builtin_unmutated {
            return None;
        }
        resolve_clean_obj_builtin_callee(
            module,
            &|v| self.peel(v),
            &|v| self.peel_with_dom_single_lex(v),
            &self.clean_object_global_vals,
            callee,
        )
    }

    #[must_use]
    #[inline]
    pub(crate) fn is_clean_single_lex_put(&self, put_iid: InstId) -> bool {
        self.clean_single_lex_puts.contains(put_iid.index())
    }

    /// Single canonical dominance-interruption test for straight-line class
    /// initialization within a defining basic block.
    ///
    /// Returns `true` whenever executing `inst` may throw, branch/terminate,
    /// invoke user code or getters/setters/coercions, or mutate arbitrary
    /// prototypes before subsequent prototype/static member initializers execute.
    ///
    /// Callers walking a basic block in program order should evaluate this test
    /// **before** inserting `iid` for `Op::DefineClass` / `Op::DefineSendableClass`,
    /// so a derived class with uncertain `heritage` clears earlier classes'
    /// dominance while starting its own post-definition dominance window.
    #[must_use]
    pub fn inst_interrupts_class_init_dominance(&self, module: &Module, inst: &Inst) -> bool {
        if inst.op.is_terminator() {
            return true;
        }
        match &inst.op {
            Op::LoadConst(_)
            | Op::Mov { .. }
            | Op::CheckCast { .. }
            | Op::Phi { .. }
            | Op::DefineFunc { .. }
            | Op::AllocObject { .. }
            | Op::AllocArray { .. }
            | Op::AllocClosure { .. }
            | Op::AllocRegExp { .. }
            | Op::GetEnv { .. }
            | Op::NewLexEnv { .. }
            | Op::NewLexEnvWithName { .. }
            | Op::PopLexEnv
            | Op::GetLexVar { .. }
            | Op::PutLexVar { .. }
            | Op::LoadModuleVar {
                kind:
                    ModuleVarKind::Local | ModuleVarKind::SendableLocal | ModuleVarKind::SendableClass,
                ..
            }
            | Op::StoreModuleVar { .. }
            | Op::CreatePrivateNames { .. }
            | Op::DefineMethod { .. }
            | Op::StoreOwnPropName { .. }
            | Op::StoreOwnPropIdx { .. } => false,
            Op::DefineClass(cls) | Op::DefineSendableClass(cls) => cls.heritage.is_some_and(|hv| {
                !is_nullish_with_policy(module, hv, CarrierPolicy::CHECK_CAST_AND_HOLE_GUARDS)
                    && !self.is_definite_class_val(hv)
            }),
            Op::TryGetGlobal { name, .. } => {
                !((self.object_builtin_unmutated && module.sym.resolve(*name) == Some("Object"))
                    || inst.result.is_some_and(|r| self.is_definite_class_val(r)))
            }
            Op::ThrowUndefinedIfHole { value, .. }
            | Op::ThrowUndefinedIfHoleWithName { value, .. } => {
                !self.is_proven_non_hole_val(module, *value)
            }
            Op::LoadProp { object, name } => {
                let name_str = module.sym.resolve(*name);
                let is_cls_proto =
                    name_str == Some("prototype") && self.is_definite_class_val(*object);
                let is_clean_obj_builtin = self.object_builtin_unmutated
                    && matches!(
                        name_str,
                        Some("defineProperty" | "getOwnPropertyDescriptor")
                    )
                    && self.is_clean_object_global_val(*object);
                !(is_cls_proto || is_clean_obj_builtin)
            }
            Op::StoreProp { object, name, .. } => {
                !(self.object_proto_clean
                    && module.sym.resolve(*name) != Some("__proto__")
                    && self.is_clean_single_alloc_obj(*object))
            }
            Op::UnaryOp { operand, .. } => !self.is_pure_prim(*operand),
            Op::BinaryOp { lhs, rhs, .. } => !self.is_pure_prim(*lhs) || !self.is_pure_prim(*rhs),
            Op::Compare { op, lhs, rhs } => {
                if matches!(op, CmpOp::StrictEq | CmpOp::StrictNotEq) {
                    false
                } else {
                    !self.is_pure_prim(*lhs) || !self.is_pure_prim(*rhs)
                }
            }
            Op::StoreOwnPropDyn { key, .. } | Op::DefineGetterSetterByValue { key, .. } => {
                !self.is_pure_prim(*key)
            }
            _ => true,
        }
    }

    /// Approximate heap memory retained by `self` in bytes (32/64-bit safe).
    #[must_use]
    pub fn approx_heap_bytes(&self) -> u64 {
        let vec_val_bytes = |cap: usize| -> u128 {
            (cap as u128).saturating_mul(std::mem::size_of::<ValueId>() as u128)
        };
        let bitset_bytes = |len_bits: usize| -> u128 {
            let words = len_bits.div_ceil(64);
            (words as u128).saturating_mul(std::mem::size_of::<u64>() as u128)
        };
        let total = vec_val_bytes(self.peel_roots.capacity())
            .saturating_add(vec_val_bytes(self.lex_peel_roots.capacity()))
            .saturating_add(vec_val_bytes(self.dom_lex_peel_roots.capacity()))
            .saturating_add(bitset_bytes(self.clean_single_lex_puts.len_bits()))
            .saturating_add(bitset_bytes(self.definite_class_vals.len_bits()))
            .saturating_add(bitset_bytes(self.pure_prim_vals.len_bits()))
            .saturating_add(bitset_bytes(self.clean_single_alloc_objs.len_bits()))
            .saturating_add(bitset_bytes(self.clean_object_global_vals.len_bits()))
            .saturating_add(bitset_bytes(self.may_alias_object_proto_bits.len_bits()))
            .saturating_add(bitset_bytes(self.known_non_obj_proto_vals.len_bits()));
        u64::try_from(total).unwrap_or(u64::MAX)
    }
}

#[inline]
pub(crate) fn is_undominated_slot_load_or_phi_val(module: &Module, v: ValueId) -> bool {
    let Some(ValueDef::Inst(iid)) = module.value(v).map(|vd| vd.def) else {
        return false;
    };
    match module.inst(iid).map(|i| &i.op) {
        Some(Op::GetLexVar { .. } | Op::TryGetGlobal { .. } | Op::Phi { .. }) => true,
        Some(Op::LoadModuleVar { kind, .. }) => kind.is_local(),
        _ => false,
    }
}

fn resolve_callee_prop_load(
    module: &Module,
    peel: &dyn Fn(ValueId) -> ValueId,
    peel_lex: &dyn Fn(ValueId) -> ValueId,
    callee: ValueId,
) -> Option<(ValueId, Sym)> {
    let pcal = peel_lex(callee);
    let ValueDef::Inst(ciid) = module.value(pcal)?.def else {
        return None;
    };
    match &module.inst(ciid)?.op {
        Op::LoadProp { object, name } => Some((*object, *name)),
        Op::LoadPropDyn { object, key } => match classify_dyn_prop_key(module, peel(*key)) {
            FieldKey::Named(s) => Some((*object, s)),
            _ => None,
        },
        _ => None,
    }
}

fn resolve_clean_obj_builtin_callee<'m>(
    module: &'m Module,
    peel: &dyn Fn(ValueId) -> ValueId,
    peel_lex: &dyn Fn(ValueId) -> ValueId,
    clean_object_global_vals: &BitSet,
    callee: ValueId,
) -> Option<&'m str> {
    let (obj, sym) = resolve_callee_prop_load(module, peel, peel_lex, callee)?;
    if !clean_object_global_vals.contains(obj.index()) {
        return None;
    }
    match module.sym.resolve(sym) {
        Some(name @ ("defineProperty" | "getOwnPropertyDescriptor")) => Some(name),
        _ => None,
    }
}

struct ObjectCleanAudit {
    object_builtin_unmutated: bool,
    object_proto_clean: bool,
    object_proto_escaped: bool,
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal single-pass audit over pre-propagated temporary boolean slices"
)]
fn audit_object_and_proto_cleanliness(
    module: &Module,
    peel_fast: &dyn Fn(ValueId) -> ValueId,
    peel_may_lex_fast: &dyn Fn(ValueId) -> ValueId,
    peel_dom_lex_fast: &dyn Fn(ValueId) -> ValueId,
    clean_single_lex_puts: &BitSet,
    may_alias_global_this: &[bool],
    may_alias_object_global: &[bool],
    may_alias_object_proto: &[bool],
    is_clean_obj_glob: &dyn Fn(ValueId) -> bool,
    is_known_non_obj_proto: &dyn Fn(ValueId) -> bool,
    is_fresh_alloc_val: &dyn Fn(ValueId) -> bool,
) -> ObjectCleanAudit {
    let mut object_builtin_unmutated = true;
    let mut object_proto_clean = true;
    let mut object_proto_escaped = false;

    let key_may_be_object = |key: ValueId| -> bool {
        !matches!(
            classify_dyn_prop_key(module, peel_fast(key)),
            FieldKey::Named(s) if module.sym.resolve(s) != Some("Object")
        )
    };
    let key_may_clobber_obj_method = |obj: ValueId, key: ValueId| -> bool {
        match classify_dyn_prop_key(module, peel_fast(key)) {
            FieldKey::Named(ksym) => matches!(
                module.sym.resolve(ksym),
                Some("defineProperty" | "getOwnPropertyDescriptor")
            ),
            _ => has_val_bit(may_alias_object_global, obj),
        }
    };

    for fd in &module.functions {
        if fd.blocks.is_empty() || fd.role == FuncRole::SyntheticHarness {
            continue;
        }
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                if !object_builtin_unmutated && !object_proto_clean && object_proto_escaped {
                    return ObjectCleanAudit {
                        object_builtin_unmutated: false,
                        object_proto_clean: false,
                        object_proto_escaped: true,
                    };
                }
                let Some(inst) = module.inst(iid) else {
                    continue;
                };

                // 1. Instruction-level checks for `object_builtin_unmutated` and `object_proto_clean`.
                match &inst.op {
                    Op::StoreGlobal { name, .. }
                    | Op::StoreGlobalRecord { name, .. }
                    | Op::TryStoreGlobal { name, .. } => {
                        if module.sym.resolve(*name) == Some("Object") {
                            object_builtin_unmutated = false;
                            object_proto_clean = false;
                        }
                    }
                    Op::StoreProp { object, name, .. }
                    | Op::StoreOwnPropName { object, name, .. }
                    | Op::DefineMethod { object, name, .. } => {
                        let name_str = module.sym.resolve(*name);
                        if (has_val_bit(may_alias_global_this, *object)
                            && name_str == Some("Object"))
                            || (!is_fresh_alloc_val(*object)
                                && matches!(
                                    name_str,
                                    Some("defineProperty" | "getOwnPropertyDescriptor")
                                ))
                        {
                            object_builtin_unmutated = false;
                            object_proto_clean = false;
                        }
                        if object_proto_clean
                            && !matches!(inst.op, Op::DefineMethod { .. })
                            && name_str == Some("__proto__")
                            && !is_known_non_obj_proto(*object)
                        {
                            object_proto_clean = false;
                        }
                    }
                    Op::StorePropDyn { object, key, .. }
                    | Op::StoreOwnPropDyn { object, key, .. } => {
                        if (has_val_bit(may_alias_global_this, *object) && key_may_be_object(*key))
                            || (!is_fresh_alloc_val(*object)
                                && key_may_clobber_obj_method(*object, *key))
                        {
                            object_builtin_unmutated = false;
                            object_proto_clean = false;
                        }
                    }
                    Op::DefineGetterSetterByValue { obj, key, .. } => {
                        if (has_val_bit(may_alias_global_this, *obj) && key_may_be_object(*key))
                            || (!is_fresh_alloc_val(*obj) && key_may_clobber_obj_method(*obj, *key))
                        {
                            object_builtin_unmutated = false;
                            object_proto_clean = false;
                        }
                        if object_proto_clean && !is_known_non_obj_proto(*obj) {
                            object_proto_clean = false;
                        }
                    }
                    Op::DeleteProp { object, key } => {
                        if (has_val_bit(may_alias_global_this, *object) && key_may_be_object(*key))
                            || (!is_fresh_alloc_val(*object)
                                && key_may_clobber_obj_method(*object, *key))
                        {
                            object_builtin_unmutated = false;
                            object_proto_clean = false;
                        }
                    }
                    Op::StorePropIdx { object, .. }
                    | Op::StoreOwnPropIdx { object, .. }
                    | Op::StoreElem { arr: object, .. }
                    | Op::CopyDataProps { dst: object, .. } => {
                        if has_val_bit(may_alias_global_this, *object) {
                            object_builtin_unmutated = false;
                            object_proto_clean = false;
                        }
                    }
                    Op::SetObjectWithProto { obj, .. } => {
                        if has_val_bit(may_alias_global_this, *obj) {
                            object_builtin_unmutated = false;
                            object_proto_clean = false;
                        }
                        if object_proto_clean && !is_known_non_obj_proto(*obj) {
                            object_proto_clean = false;
                        }
                    }
                    Op::Call {
                        callee, this, args, ..
                    } => {
                        if let Some((cal_obj, mname)) =
                            resolve_callee_prop_load(module, peel_fast, peel_may_lex_fast, *callee)
                        {
                            match module.sym.resolve(mname) {
                                Some("defineProperty") => {
                                    if let Some(&target) = args.first() {
                                        if object_proto_clean && !is_known_non_obj_proto(target) {
                                            object_proto_clean = false;
                                        }
                                        let key_opt = args.get(1).copied();
                                        let may_hit_obj_on_glob =
                                            has_val_bit(may_alias_global_this, target)
                                                && key_opt.is_none_or(key_may_be_object);
                                        let may_hit_obj_method = !is_fresh_alloc_val(target)
                                            && key_opt.is_none_or(|k| {
                                                key_may_clobber_obj_method(target, k)
                                            });
                                        if may_hit_obj_on_glob || may_hit_obj_method {
                                            object_builtin_unmutated = false;
                                            object_proto_clean = false;
                                        }
                                    } else {
                                        object_proto_clean = false;
                                    }
                                }
                                Some("defineProperties") => {
                                    if let Some(&target) = args.first() {
                                        if has_val_bit(may_alias_global_this, target)
                                            || !is_fresh_alloc_val(target)
                                        {
                                            if has_val_bit(may_alias_global_this, target)
                                                || has_val_bit(may_alias_object_global, target)
                                            {
                                                object_builtin_unmutated = false;
                                            }
                                            object_proto_clean = false;
                                        }
                                        if object_proto_clean && !is_known_non_obj_proto(target) {
                                            object_proto_clean = false;
                                        }
                                    } else {
                                        object_proto_clean = false;
                                    }
                                }
                                Some("setPrototypeOf") => {
                                    if let Some(&target) = args.first() {
                                        if has_val_bit(may_alias_global_this, target)
                                            || has_val_bit(may_alias_object_global, target)
                                        {
                                            object_builtin_unmutated = false;
                                            object_proto_clean = false;
                                        }
                                        if object_proto_clean && !is_known_non_obj_proto(target) {
                                            object_proto_clean = false;
                                        }
                                    } else {
                                        object_proto_clean = false;
                                    }
                                }
                                Some("__defineGetter__" | "__defineSetter__") => {
                                    let recv = this.unwrap_or(cal_obj);
                                    let key_opt = args.first().copied();
                                    if (has_val_bit(may_alias_global_this, recv)
                                        && key_opt.is_none_or(key_may_be_object))
                                        || (!is_fresh_alloc_val(recv)
                                            && key_opt.is_none_or(|k| {
                                                key_may_clobber_obj_method(recv, k)
                                            }))
                                    {
                                        object_builtin_unmutated = false;
                                        object_proto_clean = false;
                                    }
                                    if object_proto_clean && !is_known_non_obj_proto(recv) {
                                        object_proto_clean = false;
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }

                // 2. Operand-level positive safe-use checks for `may_alias_object_global`
                //    and `may_alias_object_proto` (including `object_proto_escaped`).
                if object_builtin_unmutated || object_proto_clean || !object_proto_escaped {
                    inst.op.for_each_operand(|ov| {
                        if (object_builtin_unmutated || !object_proto_escaped)
                            && has_val_bit(may_alias_object_global, ov)
                        {
                            let safe_obj_use = match &inst.op {
                                Op::Mov { src }
                                | Op::CheckCast { val: src, .. }
                                | Op::ThrowUndefinedIfHole { value: src, .. }
                                | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => *src == ov,
                                Op::Phi { .. } => inst.result.is_some_and(is_clean_obj_glob),
                                Op::PutLexVar { value, .. } => {
                                    *value == ov && clean_single_lex_puts.contains(iid.index())
                                }
                                Op::LoadProp { object, .. } => *object == ov,
                                Op::LoadPropDyn { object, key } => {
                                    *object == ov
                                        && !has_val_bit(may_alias_object_global, *key)
                                        && matches!(
                                            classify_dyn_prop_key(module, peel_fast(*key)),
                                            FieldKey::Named(_)
                                        )
                                }
                                Op::Compare {
                                    op: CmpOp::InstanceOf,
                                    lhs,
                                    rhs,
                                } => *rhs == ov && !has_val_bit(may_alias_object_global, *lhs),
                                Op::Compare {
                                    op: CmpOp::StrictEq | CmpOp::StrictNotEq,
                                    lhs,
                                    rhs,
                                } => (*lhs == ov) != (*rhs == ov),
                                Op::Call {
                                    callee,
                                    this,
                                    args,
                                    kind: CallKind::New | CallKind::Direct | CallKind::Dynamic,
                                } if *callee == ov
                                    && args.is_empty()
                                    && this.is_none_or(|t| {
                                        !has_val_bit(may_alias_object_global, t)
                                    }) =>
                                {
                                    true
                                }
                                Op::Call {
                                    callee,
                                    this: Some(t),
                                    args,
                                    kind: CallKind::Direct | CallKind::Dynamic,
                                } if *t == ov
                                    && !has_val_bit(may_alias_object_global, *callee)
                                    && !args
                                        .iter()
                                        .any(|&a| has_val_bit(may_alias_object_global, a)) =>
                                {
                                    resolve_callee_prop_load(
                                        module,
                                        peel_fast,
                                        peel_dom_lex_fast,
                                        *callee,
                                    )
                                    .is_some_and(
                                        |(lo, msym)| {
                                            is_clean_obj_glob(lo)
                                                && module
                                                    .sym
                                                    .resolve(msym)
                                                    .is_some_and(is_standard_object_static_builtin)
                                        },
                                    )
                                }
                                _ => false,
                            };
                            if !safe_obj_use {
                                object_builtin_unmutated = false;
                                object_proto_clean = false;
                                object_proto_escaped = true;
                            }
                        }

                        if (object_proto_clean || !object_proto_escaped)
                            && has_val_bit(may_alias_object_proto, ov)
                        {
                            let safe_proto_use = match &inst.op {
                                Op::Mov { src }
                                | Op::CheckCast { val: src, .. }
                                | Op::ThrowUndefinedIfHole { value: src, .. }
                                | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => *src == ov,
                                Op::Phi { .. } => true,
                                Op::PutLexVar { value, .. } => {
                                    *value == ov && clean_single_lex_puts.contains(iid.index())
                                }
                                Op::LoadProp { object, name } => {
                                    *object == ov
                                        && module
                                            .sym
                                            .resolve(*name)
                                            .is_some_and(is_pure_object_proto_query_method)
                                }
                                Op::LoadPropDyn { object, key } => {
                                    *object == ov
                                        && !has_val_bit(may_alias_object_proto, *key)
                                        && matches!(
                                            classify_dyn_prop_key(module, peel_fast(*key)),
                                            FieldKey::Named(s)
                                                if module
                                                    .sym
                                                    .resolve(s)
                                                    .is_some_and(is_pure_object_proto_query_method)
                                        )
                                }
                                Op::Compare {
                                    op: CmpOp::StrictEq | CmpOp::StrictNotEq,
                                    ..
                                }
                                | Op::CondBranch { .. }
                                | Op::Branch { .. }
                                | Op::Switch(_) => true,
                                Op::Compare {
                                    op: CmpOp::InstanceOf,
                                    rhs,
                                    ..
                                } => !has_val_bit(may_alias_object_proto, *rhs),
                                Op::Call {
                                    callee,
                                    this: Some(recv),
                                    args,
                                    kind: CallKind::Direct | CallKind::Dynamic,
                                } if *recv == ov
                                    && !has_val_bit(may_alias_object_proto, *callee)
                                    && !args
                                        .iter()
                                        .any(|&a| has_val_bit(may_alias_object_proto, a)) =>
                                {
                                    resolve_callee_prop_load(
                                        module,
                                        peel_fast,
                                        peel_dom_lex_fast,
                                        *callee,
                                    )
                                    .and_then(|(_, n)| module.sym.resolve(n))
                                    .is_some_and(is_pure_object_proto_query_method)
                                }
                                _ => false,
                            };
                            if !safe_proto_use {
                                object_proto_clean = false;
                                if !object_proto_escaped {
                                    let non_escaping_direct_touch = match &inst.op {
                                        Op::LoadProp { object, name } => {
                                            *object == ov
                                                && module.sym.resolve(*name) != Some("constructor")
                                        }
                                        Op::LoadPropDyn { object, key } => {
                                            *object == ov
                                                && !has_val_bit(may_alias_object_proto, *key)
                                                && matches!(
                                                    classify_dyn_prop_key(module, peel_fast(*key)),
                                                    FieldKey::Named(s)
                                                        if module.sym.resolve(s) != Some("constructor")
                                                )
                                        }
                                        Op::StoreProp { object, value, .. }
                                        | Op::StoreOwnPropName { object, value, .. }
                                        | Op::StorePropIdx { object, value, .. }
                                        | Op::StoreOwnPropIdx { object, value, .. } => {
                                            *object == ov
                                                && *value != ov
                                                && !has_val_bit(may_alias_object_proto, *value)
                                        }
                                        Op::DefineMethod {
                                            object, func: mval, ..
                                        } => {
                                            *object == ov
                                                && *mval != ov
                                                && !has_val_bit(may_alias_object_proto, *mval)
                                        }
                                        Op::StorePropDyn { object, key, value }
                                        | Op::StoreOwnPropDyn {
                                            object, key, value, ..
                                        } => {
                                            *object == ov
                                                && *key != ov
                                                && *value != ov
                                                && !has_val_bit(may_alias_object_proto, *key)
                                                && !has_val_bit(may_alias_object_proto, *value)
                                        }
                                        Op::DefineGetterSetterByValue {
                                            obj,
                                            key,
                                            getter,
                                            setter,
                                            set_name,
                                        } => {
                                            *obj == ov
                                                && *key != ov
                                                && *getter != ov
                                                && *setter != ov
                                                && *set_name != ov
                                                && !has_val_bit(may_alias_object_proto, *key)
                                                && !has_val_bit(may_alias_object_proto, *getter)
                                                && !has_val_bit(may_alias_object_proto, *setter)
                                                && !has_val_bit(may_alias_object_proto, *set_name)
                                        }
                                        Op::DeleteProp { object, key } => {
                                            *object == ov
                                                && *key != ov
                                                && !has_val_bit(may_alias_object_proto, *key)
                                        }
                                        Op::SetObjectWithProto { obj, proto } => {
                                            *obj == ov
                                                && *proto != ov
                                                && !has_val_bit(may_alias_object_proto, *proto)
                                        }
                                        _ => false,
                                    };
                                    if !non_escaping_direct_touch {
                                        object_proto_escaped = true;
                                    }
                                }
                            }
                        }
                    });
                }
            }
        }
    }

    ObjectCleanAudit {
        object_builtin_unmutated,
        object_proto_clean,
        object_proto_escaped,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal single-pass AllocObject reachability classifier over pre-indexed CSR tables"
)]
fn compute_clean_single_alloc_objs(
    module: &Module,
    num_values: usize,
    dom_csr: &CsrValueGraph,
    may_single_lex_src: Option<&[Option<ValueId>]>,
    dom_single_lex_src: Option<&[Option<ValueId>]>,
    clean_single_lex_puts: &BitSet,
    peel_fast: &dyn Fn(ValueId) -> ValueId,
    peel_may_lex_fast: &dyn Fn(ValueId) -> ValueId,
    peel_dom_lex_fast: &dyn Fn(ValueId) -> ValueId,
    clean_object_global_vals: &BitSet,
    object_builtin_unmutated: bool,
) -> BitSet {
    let mut tainted_alloc_reach = vec![false; num_values];
    let mut back_q: Vec<ValueId> = Vec::new();
    let mut mark_hazard_target = |v: ValueId| {
        if let Some(slot) = tainted_alloc_reach.get_mut(v.index())
            && !*slot
        {
            *slot = true;
            back_q.push(v);
        }
    };

    let is_clean_obj_glob = |v: ValueId| -> bool { clean_object_global_vals.contains(v.index()) };

    for fd in &module.functions {
        if fd.blocks.is_empty() || fd.role == FuncRole::SyntheticHarness {
            continue;
        }
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Op::AllocObject { shape } = &inst.op
                    && let Some(r) = inst.result
                    && alloc_shape_has_accessor_or_proto(module, *shape)
                {
                    mark_hazard_target(r);
                }

                let is_clean_def_prop_call = match &inst.op {
                    Op::Call {
                        callee,
                        this,
                        args,
                        kind: CallKind::Direct | CallKind::Dynamic,
                    } if object_builtin_unmutated && args.len() >= 3 => {
                        this.is_none_or(is_clean_obj_glob)
                            && resolve_clean_obj_builtin_callee(
                                module,
                                peel_fast,
                                peel_dom_lex_fast,
                                clean_object_global_vals,
                                *callee,
                            ) == Some("defineProperty")
                    }
                    _ => false,
                };

                inst.op.for_each_operand(|ov| {
                    let pov = peel_may_lex_fast(ov);
                    let safe = match &inst.op {
                        Op::Mov { src }
                        | Op::CheckCast { val: src, .. }
                        | Op::ThrowUndefinedIfHole { value: src, .. }
                        | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => *src == ov,
                        Op::Phi { .. } => true,
                        Op::PutLexVar { value, .. } => {
                            *value == ov && clean_single_lex_puts.contains(iid.index())
                        }
                        Op::LoadProp { object, .. } => *object == ov,
                        Op::StoreProp {
                            object,
                            name,
                            value,
                        }
                        | Op::StoreOwnPropName {
                            object,
                            name,
                            value,
                            ..
                        } => {
                            *object == ov
                                && *value != ov
                                && peel_may_lex_fast(*value) != pov
                                && module.sym.resolve(*name) != Some("__proto__")
                        }
                        Op::DefineMethod {
                            object,
                            name,
                            func: mval,
                            ..
                        } => {
                            let is_gs = peel_callable_func(module, peel_fast(*mval))
                                .and_then(|mf| module.func(mf))
                                .is_some_and(|mfd| {
                                    matches!(mfd.kind, FunctionKind::Getter | FunctionKind::Setter)
                                });
                            !is_gs
                                && *object == ov
                                && *mval != ov
                                && peel_may_lex_fast(*mval) != pov
                                && module.sym.resolve(*name) != Some("__proto__")
                        }
                        Op::StorePropDyn { object, key, value }
                        | Op::StoreOwnPropDyn {
                            object, key, value, ..
                        } => {
                            *object == ov
                                && *key != ov
                                && *value != ov
                                && peel_may_lex_fast(*key) != pov
                                && peel_may_lex_fast(*value) != pov
                                && matches!(
                                    classify_dyn_prop_key(module, peel_fast(*key)),
                                    FieldKey::Named(ksym)
                                        if module.sym.resolve(ksym) != Some("__proto__")
                                )
                        }
                        Op::Compare {
                            op: CmpOp::StrictEq | CmpOp::StrictNotEq,
                            ..
                        }
                        | Op::CondBranch { .. }
                        | Op::Branch { .. }
                        | Op::Switch(_) => true,
                        Op::Call {
                            callee, this, args, ..
                        } if is_clean_def_prop_call => {
                            args.get(2) == Some(&ov)
                                && *callee != ov
                                && peel_may_lex_fast(*callee) != pov
                                && this.is_none_or(|t| t != ov && peel_may_lex_fast(t) != pov)
                                && args.iter().enumerate().all(|(ai, &a)| {
                                    ai == 2 || (a != ov && peel_may_lex_fast(a) != pov)
                                })
                        }
                        _ => false,
                    };
                    if !safe {
                        mark_hazard_target(ov);
                    }
                });
            }
        }
    }

    // Backward BFS over `Mov`/`CheckCast`/`ThrowUndefinedIfHole*`/`Phi` + MAY single-lex `GetLexVar`.
    while let Some(cur) = back_q.pop() {
        if let Some(srcs) = may_single_lex_src
            && let Some(sv) = srcs.get(cur.index()).copied().flatten()
            && let Some(slot) = tainted_alloc_reach.get_mut(sv.index())
            && !*slot
        {
            *slot = true;
            back_q.push(sv);
        }
        let Some(ValueDef::Inst(iid)) = module.value(cur).map(|vd| vd.def) else {
            continue;
        };
        let Some(op) = module.inst(iid).map(|i| &i.op) else {
            continue;
        };
        match op {
            Op::Mov { src }
            | Op::CheckCast { val: src, .. }
            | Op::ThrowUndefinedIfHole { value: src, .. }
            | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                if let Some(slot) = tainted_alloc_reach.get_mut(src.index())
                    && !*slot
                {
                    *slot = true;
                    back_q.push(*src);
                }
            }
            Op::Phi { entries } => {
                for e in entries {
                    if let Some(slot) = tainted_alloc_reach.get_mut(e.value.index())
                        && !*slot
                    {
                        *slot = true;
                        back_q.push(e.value);
                    }
                }
            }
            _ => {}
        }
    }

    // Monotone 3-state forward propagation (`TopUnset < CleanSingle(id) < Poisoned`) over `dom_csr`.
    let mut single_clean = vec![AllocLattice::TopUnset; num_values];
    let mut alloc_q: Vec<ValueId> = Vec::new();
    for vi in 0..num_values {
        let v = ValueId::new(vi as u32);
        let is_lex_carrier = dom_single_lex_src
            .and_then(|s| s.get(vi).copied().flatten())
            .is_some();
        let seed = if is_lex_carrier {
            AllocLattice::TopUnset
        } else {
            match module.value(v).map(|vd| vd.def) {
                Some(ValueDef::Inst(iid)) => match module.inst(iid).map(|i| &i.op) {
                    Some(Op::AllocObject { .. }) => {
                        if tainted_alloc_reach[vi] {
                            AllocLattice::Poisoned
                        } else {
                            AllocLattice::CleanSingle(v)
                        }
                    }
                    Some(
                        Op::Mov { src }
                        | Op::CheckCast { val: src, .. }
                        | Op::ThrowUndefinedIfHole { value: src, .. }
                        | Op::ThrowUndefinedIfHoleWithName { value: src, .. },
                    ) if *src != v => AllocLattice::TopUnset,
                    Some(Op::Phi { entries }) if !entries.is_empty() => AllocLattice::TopUnset,
                    _ => AllocLattice::Poisoned,
                },
                _ => AllocLattice::Poisoned,
            }
        };
        if seed != AllocLattice::TopUnset {
            single_clean[vi] = seed;
            alloc_q.push(v);
        }
    }

    while let Some(u) = alloc_q.pop() {
        let u_state = single_clean[u.index()];
        if u_state == AllocLattice::TopUnset {
            continue;
        }
        let start = dom_csr.succ_off[u.index()] as usize;
        let end = dom_csr.succ_off[u.index() + 1] as usize;
        for &v in &dom_csr.succ_dst[start..end] {
            let cur = single_clean[v.index()];
            let next = match (cur, u_state) {
                (AllocLattice::Poisoned, _) | (_, AllocLattice::Poisoned) => AllocLattice::Poisoned,
                (AllocLattice::TopUnset, s) | (s, AllocLattice::TopUnset) => s,
                (AllocLattice::CleanSingle(a), AllocLattice::CleanSingle(b)) => {
                    if a == b {
                        AllocLattice::CleanSingle(a)
                    } else {
                        AllocLattice::Poisoned
                    }
                }
            };
            if next != cur {
                single_clean[v.index()] = next;
                alloc_q.push(v);
            }
        }
    }

    let mut out = BitSet::new(num_values);
    for (vi, &st) in single_clean.iter().enumerate() {
        if matches!(st, AllocLattice::CleanSingle(_)) {
            out.set(vi);
        }
    }
    out
}

// ============================================================================
// Closed Single-Use `Object.defineProperty` Descriptor Table (`#180`)
// ============================================================================

/// Recorded `Object.defineProperty(target, key, desc)` call site passed to
/// [`ClosedDefinePropertyDescs::build`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DefinePropertyCallSite {
    /// Instruction ID of the `Op::Call`.
    pub call_iid: InstId,
    /// Enclosing function containing `call_iid`.
    pub func: FuncId,
    /// Enclosing basic block containing `call_iid`.
    pub block: BlockId,
    /// Zero-based instruction position of `call_iid` inside `block`.
    pub pos: usize,
    /// Descriptor argument (`args[2]`, raw or peeled via [`ClosedClassInitFacts::peel_with_single_lex`]).
    pub desc_root: ValueId,
}

/// Raw property value extracted from a literal `AllocObject` shape or SSA store
/// on an `Object.defineProperty` descriptor object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClosedDescRawVal {
    /// Constant-pool entry from an `Op::AllocObject` literal shape.
    StaticConst(ConstId),
    /// SSA value written by a named property store instruction.
    SsaVal(ValueId),
}

/// Certified closed single-use accessor or attribute-only `Object.defineProperty`
/// descriptor at a specific call site (`0` `"value"`, `0` `"writable"`, `0` other keys).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClosedSingleUseDesc {
    /// Effective `"get"` descriptor entry, if present.
    pub get: Option<ClosedDescRawVal>,
    /// Effective `"set"` descriptor entry, if present.
    pub set: Option<ClosedDescRawVal>,
    /// Effective `"configurable"` descriptor entry, if present.
    pub configurable: Option<ClosedDescRawVal>,
    /// Whether `"enumerable"` was specified on the descriptor.
    pub has_enumerable: bool,
}

impl ClosedSingleUseDesc {
    /// Whether neither `"get"` nor `"set"` is present (pure `{ enumerable?, configurable? }`).
    #[must_use]
    #[inline]
    pub const fn is_attr_only(&self) -> bool {
        self.get.is_none() && self.set.is_none()
    }

    /// Whether no descriptor attributes (`"get"`, `"set"`, `"enumerable"`, `"configurable"`) were set.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.is_attr_only() && !self.has_enumerable && self.configurable.is_none()
    }
}

/// Static literal property or module-wide named property write harvested on a
/// tracked `Object.defineProperty` descriptor root.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescCandidateWrite {
    /// Interned property key symbol.
    pub key: Sym,
    /// Constant-pool or SSA value written to `key`.
    pub raw: ClosedDescRawVal,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct InstLoc {
    func: FuncId,
    block: BlockId,
    pos: usize,
}

#[derive(Clone, Copy)]
struct RecordedDescWrite {
    loc: InstLoc,
    raw_obj: ValueId,
    key: Sym,
    val: ValueId,
    dom_target: bool,
}

#[derive(Default)]
struct TrackedDescBuilder {
    alloc_loc: Option<InstLoc>,
    not_alloc_object: bool,
    shape_has_accessor_or_proto: bool,
    escaped_or_mutated_proto: bool,
    site_ref_count: usize,
    def_prop_arg2_uses: usize,
    sole_site: Option<DefinePropertyCallSite>,
    static_entries: Vec<DescCandidateWrite>,
    writes: Vec<RecordedDescWrite>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct DescRootRecord {
    entries: Vec<DescCandidateWrite>,
    accessor_free_non_escaping: bool,
}

/// Linear-time `O(|Insts|)` analyzer classifying single-use closed
/// `Object.defineProperty` descriptors and harvesting all candidate descriptor
/// writes for conservative `May-Add + Unseal` fallback (`0` cursor replay).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClosedDefinePropertyDescs {
    by_desc_root: DetHashMap<ValueId, DescRootRecord>,
    alias_to_root: DetHashMap<ValueId, ValueId>,
    closed_by_call: DetHashMap<InstId, ClosedSingleUseDesc>,
    inherited_proto_entries: Vec<DescCandidateWrite>,
    proto_has_desc_key_accessor: bool,
}

impl ClosedDefinePropertyDescs {
    /// Analyze `def_prop_calls` across `module` in a single linear `O(|Insts|)` pass.
    #[must_use]
    pub fn build(
        module: &Module,
        facts: &ClosedClassInitFacts,
        def_prop_calls: &[DefinePropertyCallSite],
    ) -> Self {
        if def_prop_calls.is_empty() {
            return Self::default();
        }

        let mut builders: DetHashMap<ValueId, TrackedDescBuilder> = DetHashMap::default();
        let mut tracked_order: Vec<ValueId> = Vec::new();
        let mut alias_to_root: DetHashMap<ValueId, ValueId> = DetHashMap::default();
        let mut site_by_call: DetHashMap<InstId, DefinePropertyCallSite> = DetHashMap::default();
        let mut duplicate_call_iids: DetHashSet<InstId> = DetHashSet::default();

        for &site in def_prop_calls {
            let root = facts.peel_with_single_lex(site.desc_root);
            if site.desc_root != root {
                alias_to_root.insert(site.desc_root, root);
            }
            let normalized_site = DefinePropertyCallSite {
                desc_root: root,
                ..site
            };
            let entry = builders.entry(root).or_insert_with(|| {
                tracked_order.push(root);
                TrackedDescBuilder::default()
            });
            entry.site_ref_count += 1;
            if entry.site_ref_count == 1 {
                entry.sole_site = Some(normalized_site);
            } else {
                entry.sole_site = None;
            }
            if site_by_call
                .insert(site.call_iid, normalized_site)
                .is_some()
            {
                duplicate_call_iids.insert(site.call_iid);
            }
        }

        let mut verified_arg2_clean_calls: DetHashSet<InstId> = DetHashSet::default();
        let mut verified_dom_clean_calls: DetHashSet<InstId> = DetHashSet::default();
        let mut site_prior_interrupt_pos: DetHashMap<InstId, usize> = DetHashMap::default();
        let mut site_raw_arg2_peeled: DetHashMap<InstId, ValueId> = DetHashMap::default();

        for (fi, fd) in module.functions.iter().enumerate() {
            if fd.blocks.is_empty() || fd.role == FuncRole::SyntheticHarness {
                continue;
            }
            let fid = FuncId::new(fi as u32);
            for &bid in &fd.blocks {
                let Some(bb) = module.block(bid) else {
                    continue;
                };
                let mut last_dom_interrupt_pos: Option<usize> = None;
                for (pos, &iid) in bb.insts.iter().enumerate() {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };

                    if let Some(&site) = site_by_call.get(&iid)
                        && !duplicate_call_iids.contains(&iid)
                        && site.func == fid
                        && site.block == bid
                        && site.pos == pos
                        && let Op::Call {
                            callee,
                            this,
                            args,
                            kind: CallKind::Direct | CallKind::Dynamic,
                        } = &inst.op
                        && args.len() >= 3
                        && facts.is_clean_object_builtin_call(module, *callee)
                            == Some("defineProperty")
                        && this.is_none_or(|t| facts.is_clean_object_global_val(t))
                        && facts.peel_with_single_lex(args[2]) == site.desc_root
                    {
                        verified_arg2_clean_calls.insert(iid);
                        site_raw_arg2_peeled.insert(iid, facts.peel(args[2]));
                        if let Some(ipos) = last_dom_interrupt_pos {
                            site_prior_interrupt_pos.insert(iid, ipos);
                        }
                        if facts.peel_with_dom_single_lex(args[2]) == site.desc_root {
                            verified_dom_clean_calls.insert(iid);
                        }
                    }

                    if facts.inst_interrupts_class_init_dominance(module, inst) {
                        last_dom_interrupt_pos = Some(pos);
                    }

                    if let Some(r) = inst.result
                        && let Some(td) = builders.get_mut(&r)
                    {
                        if let Op::AllocObject { shape } = &inst.op {
                            td.alloc_loc = Some(InstLoc {
                                func: fid,
                                block: bid,
                                pos,
                            });
                            harvest_alloc_object_shape(
                                module,
                                *shape,
                                &mut td.static_entries,
                                &mut td.shape_has_accessor_or_proto,
                            );
                        } else {
                            td.not_alloc_object = true;
                        }
                    }

                    inst.op.for_each_operand(|ov| {
                        let root = facts.peel_with_single_lex(ov);
                        let Some(td) = builders.get_mut(&root) else {
                            return;
                        };
                        match &inst.op {
                            Op::Mov { src }
                            | Op::CheckCast { val: src, .. }
                            | Op::ThrowUndefinedIfHole { value: src, .. }
                            | Op::ThrowUndefinedIfHoleWithName { value: src, .. }
                                if *src == ov => {}
                            Op::PutLexVar { value, .. }
                                if *value == ov && facts.is_clean_single_lex_put(iid) => {}
                            Op::LoadProp { object, .. } if *object == ov => {}
                            Op::StoreProp {
                                object,
                                name,
                                value,
                            }
                            | Op::StoreOwnPropName {
                                object,
                                name,
                                value,
                                ..
                            } if *object == ov => {
                                if module.sym.resolve(*name) == Some("__proto__") {
                                    td.escaped_or_mutated_proto = true;
                                } else {
                                    td.writes.push(RecordedDescWrite {
                                        loc: InstLoc {
                                            func: fid,
                                            block: bid,
                                            pos,
                                        },
                                        raw_obj: *object,
                                        key: *name,
                                        val: *value,
                                        dom_target: facts.peel_with_dom_single_lex(*object) == root,
                                    });
                                    if *value == ov || facts.peel_with_single_lex(*value) == root {
                                        td.escaped_or_mutated_proto = true;
                                    }
                                }
                            }
                            Op::DefineMethod {
                                object,
                                name,
                                func: mval,
                                ..
                            } if *object == ov => {
                                let is_gs = peel_callable_func(module, facts.peel(*mval))
                                    .and_then(|mf| module.func(mf))
                                    .is_some_and(|mfd| {
                                        matches!(
                                            mfd.kind,
                                            FunctionKind::Getter | FunctionKind::Setter
                                        )
                                    });
                                if module.sym.resolve(*name) == Some("__proto__") {
                                    td.escaped_or_mutated_proto = true;
                                } else {
                                    td.writes.push(RecordedDescWrite {
                                        loc: InstLoc {
                                            func: fid,
                                            block: bid,
                                            pos,
                                        },
                                        raw_obj: *object,
                                        key: *name,
                                        val: *mval,
                                        dom_target: facts.peel_with_dom_single_lex(*object) == root,
                                    });
                                    if is_gs
                                        || *mval == ov
                                        || facts.peel_with_single_lex(*mval) == root
                                    {
                                        td.escaped_or_mutated_proto = true;
                                    }
                                }
                            }
                            Op::StorePropDyn { object, key, value }
                            | Op::StoreOwnPropDyn {
                                object, key, value, ..
                            } if *object == ov => {
                                match classify_dyn_prop_key(module, facts.peel(*key)) {
                                    FieldKey::Named(ksym)
                                        if module.sym.resolve(ksym) != Some("__proto__") =>
                                    {
                                        td.writes.push(RecordedDescWrite {
                                            loc: InstLoc {
                                                func: fid,
                                                block: bid,
                                                pos,
                                            },
                                            raw_obj: *object,
                                            key: ksym,
                                            val: *value,
                                            dom_target: facts.peel_with_dom_single_lex(*object)
                                                == root,
                                        });
                                        if *key == ov
                                            || *value == ov
                                            || facts.peel_with_single_lex(*key) == root
                                            || facts.peel_with_single_lex(*value) == root
                                        {
                                            td.escaped_or_mutated_proto = true;
                                        }
                                    }
                                    _ => {
                                        td.escaped_or_mutated_proto = true;
                                    }
                                }
                            }
                            Op::Call {
                                callee, this, args, ..
                            } if verified_arg2_clean_calls.contains(&iid)
                                && args.get(2) == Some(&ov)
                                && *callee != ov
                                && facts.peel_with_single_lex(*callee) != root
                                && this.is_none_or(|t| {
                                    t != ov && facts.peel_with_single_lex(t) != root
                                })
                                && args.iter().enumerate().all(|(ai, &a)| {
                                    ai == 2 || (a != ov && facts.peel_with_single_lex(a) != root)
                                }) =>
                            {
                                td.def_prop_arg2_uses += 1;
                            }
                            _ => {
                                td.escaped_or_mutated_proto = true;
                            }
                        }
                    });
                }
            }
        }

        let inherited_proto =
            harvest_inherited_proto_candidates(module, facts, &tracked_order, &builders);
        let proto_has_desc_key_accessor = inherited_proto.proto_has_desc_key_accessor;
        let inherited_proto_entries = inherited_proto.entries;

        let obj_unmutated = facts.object_builtin_unmutated();
        let clean_env = obj_unmutated && facts.object_proto_clean();
        let mut by_desc_root: DetHashMap<ValueId, DescRootRecord> = DetHashMap::default();
        by_desc_root.reserve(tracked_order.len());
        let mut closed_by_call: DetHashMap<InstId, ClosedSingleUseDesc> = DetHashMap::default();

        for root in tracked_order {
            let Some(td) = builders.remove(&root) else {
                continue;
            };
            let accessor_free_non_escaping = obj_unmutated
                && !facts.object_proto_escaped
                && !proto_has_desc_key_accessor
                && td.alloc_loc.is_some()
                && !td.not_alloc_object
                && !td.shape_has_accessor_or_proto
                && !td.escaped_or_mutated_proto;

            let mut entries: Vec<DescCandidateWrite> =
                Vec::with_capacity(td.static_entries.len().saturating_add(td.writes.len()));
            entries.extend_from_slice(&td.static_entries);
            for w in &td.writes {
                entries.push(DescCandidateWrite {
                    key: w.key,
                    raw: ClosedDescRawVal::SsaVal(w.val),
                });
            }

            if clean_env
                && accessor_free_non_escaping
                && td.site_ref_count == 1
                && td.def_prop_arg2_uses == 1
                && td.writes.len() <= MAX_CLOSED_DESC_WRITES
                && let Some(site) = td.sole_site
                && verified_dom_clean_calls.contains(&site.call_iid)
                && let Some(alloc) = td.alloc_loc
                && alloc.func == site.func
                && alloc.block == site.block
                && alloc.pos < site.pos
                && td.writes.iter().all(|w| {
                    w.dom_target
                        && w.loc.func == site.func
                        && w.loc.block == site.block
                        && alloc.pos < w.loc.pos
                        && w.loc.pos < site.pos
                })
            {
                let uses_lex = site_raw_arg2_peeled.get(&site.call_iid).copied() != Some(root)
                    || td.writes.iter().any(|w| facts.peel(w.raw_obj) != root);
                let has_intervening_interrupt = site_prior_interrupt_pos
                    .get(&site.call_iid)
                    .is_some_and(|&ipos| ipos > alloc.pos);
                if !(uses_lex && has_intervening_interrupt)
                    && let Some(closed) = fold_closed_single_use_desc(module, &entries)
                {
                    closed_by_call.insert(site.call_iid, closed);
                }
            }

            by_desc_root.insert(
                root,
                DescRootRecord {
                    entries,
                    accessor_free_non_escaping,
                },
            );
        }

        Self {
            by_desc_root,
            alias_to_root,
            closed_by_call,
            inherited_proto_entries,
            proto_has_desc_key_accessor,
        }
    }

    #[inline]
    fn canonical_root(&self, desc_root: ValueId) -> ValueId {
        self.alias_to_root
            .get(&desc_root)
            .copied()
            .unwrap_or(desc_root)
    }

    /// Return all static literal entries and module-wide named property writes
    /// harvested onto `desc_root` in deterministic scan order.
    #[must_use]
    #[inline]
    pub fn all_entries(&self, desc_root: ValueId) -> &[DescCandidateWrite] {
        let root = self.canonical_root(desc_root);
        self.by_desc_root
            .get(&root)
            .map_or(&[], |rec| rec.entries.as_slice())
    }

    /// Whether `desc_root` is an `Op::AllocObject` under unmutated `Object`
    /// and unescaped `Object.prototype` with zero literal/inherited
    /// descriptor-key accessors or `"__proto__"` entries and zero escaping or
    /// prototype-mutating uses across the module.
    #[must_use]
    #[inline]
    pub fn is_accessor_free_non_escaping(&self, desc_root: ValueId) -> bool {
        let root = self.canonical_root(desc_root);
        self.by_desc_root
            .get(&root)
            .is_some_and(|rec| rec.accessor_free_non_escaping)
    }

    /// Return the certified [`ClosedSingleUseDesc`] when `call_iid` consumes a
    /// single-use, same-block, accessor/attribute-only descriptor with zero
    /// post-call or cross-block writes.
    #[must_use]
    #[inline]
    pub fn closed_single_use_at(&self, call_iid: InstId) -> Option<&ClosedSingleUseDesc> {
        self.closed_by_call.get(&call_iid)
    }

    /// Candidate `"get"`, `"set"`, and `"value"` property writes harvested from
    /// `Object.prototype` (when mutated or escaped) and any custom descriptor
    /// prototypes (`Object.create(proto)`, `SetObjectWithProto`,
    /// `Object.setPrototypeOf`, or `"__proto__"`).
    #[must_use]
    #[inline]
    pub fn inherited_proto_entries(&self) -> &[DescCandidateWrite] {
        &self.inherited_proto_entries
    }

    /// Whether `Object.prototype` or any custom descriptor prototype may define
    /// an own getter/setter on a standard property-descriptor attribute
    /// (`"get"`, `"set"`, `"value"`, `"enumerable"`, `"configurable"`, `"writable"`).
    #[must_use]
    #[inline]
    pub const fn proto_has_desc_key_accessor(&self) -> bool {
        self.proto_has_desc_key_accessor
    }
}

struct InheritedProtoHarvest {
    entries: Vec<DescCandidateWrite>,
    proto_has_desc_key_accessor: bool,
}

#[inline]
fn is_desc_value_or_accessor_key(name: &str) -> bool {
    matches!(name, "get" | "set" | "value")
}

#[inline]
fn is_any_desc_attr_key(name: &str) -> bool {
    matches!(
        name,
        "get" | "set" | "value" | "enumerable" | "configurable" | "writable"
    )
}

fn key_may_hit_any_desc_attr(
    module: &Module,
    facts: &ClosedClassInitFacts,
    key_opt: Option<ValueId>,
) -> bool {
    let Some(key) = key_opt else {
        return true;
    };
    match classify_dyn_prop_key(module, facts.peel(key)) {
        FieldKey::Named(ksym) => module.sym.resolve(ksym).is_some_and(is_any_desc_attr_key),
        FieldKey::AnyIndex => false,
        FieldKey::AnyDynamic => true,
    }
}

fn collect_literal_dunder_proto_cids(module: &Module, shape: ConstId, out: &mut Vec<ConstId>) {
    let push_if_proto = |k_cid: ConstId, v_cid: ConstId, out: &mut Vec<ConstId>| {
        if let Some(ConstView::String(ksym)) = module.consts.get(k_cid)
            && module.sym.resolve(ksym) == Some("__proto__")
            && !matches!(
                module.consts.get(v_cid),
                Some(ConstView::Null | ConstView::Undefined)
            )
        {
            out.push(v_cid);
        }
    };
    match module.consts.get(shape) {
        Some(ConstView::ObjectLiteral(entries)) => {
            for entry in entries {
                push_if_proto(entry.key, entry.value, out);
            }
        }
        Some(ConstView::ArrayLiteral(items)) if items.len() % 2 == 0 => {
            let mut idx = 0usize;
            while idx + 1 < items.len() {
                push_if_proto(items[idx], items[idx + 1], out);
                idx += 2;
            }
        }
        _ => {}
    }
}

fn harvest_proto_const_shape(
    module: &Module,
    shape: ConstId,
    out_entries: &mut Vec<DescCandidateWrite>,
    has_desc_key_accessor: &mut bool,
    extra_proto_cids: &mut Vec<ConstId>,
) {
    let inspect_pair = |k_cid: ConstId,
                        v_cid: ConstId,
                        out: &mut Vec<DescCandidateWrite>,
                        has_acc: &mut bool,
                        proto_cids: &mut Vec<ConstId>| {
        let Some(ConstView::String(ksym)) = module.consts.get(k_cid) else {
            *has_acc = true;
            return;
        };
        let Some(kname) = module.sym.resolve(ksym) else {
            return;
        };
        if kname == "__proto__" {
            if !matches!(
                module.consts.get(v_cid),
                Some(ConstView::Null | ConstView::Undefined)
            ) {
                proto_cids.push(v_cid);
            }
            return;
        }
        let is_lit_acc = match module.consts.get(v_cid) {
            Some(ConstView::AccessorPlaceholder) => true,
            Some(ConstView::MethodRef { func, kind }) => {
                matches!(kind, LitMethodKind::Getter | LitMethodKind::Setter)
                    || module.func(func).is_some_and(|fd| {
                        matches!(fd.kind, FunctionKind::Getter | FunctionKind::Setter)
                    })
            }
            _ => false,
        };
        if is_lit_acc {
            if is_any_desc_attr_key(kname) {
                *has_acc = true;
            }
        } else if is_desc_value_or_accessor_key(kname) {
            out.push(DescCandidateWrite {
                key: ksym,
                raw: ClosedDescRawVal::StaticConst(v_cid),
            });
        }
    };

    match module.consts.get(shape) {
        Some(ConstView::ObjectLiteral(entries)) => {
            for entry in entries {
                inspect_pair(
                    entry.key,
                    entry.value,
                    out_entries,
                    has_desc_key_accessor,
                    extra_proto_cids,
                );
            }
        }
        Some(ConstView::ArrayLiteral(items)) => {
            if items.is_empty() {
                return;
            }
            if items.len() % 2 != 0 {
                *has_desc_key_accessor = true;
                return;
            }
            let mut idx = 0usize;
            while idx + 1 < items.len() {
                inspect_pair(
                    items[idx],
                    items[idx + 1],
                    out_entries,
                    has_desc_key_accessor,
                    extra_proto_cids,
                );
                idx += 2;
            }
        }
        Some(ConstView::Undefined | ConstView::Null) => {}
        _ => {
            *has_desc_key_accessor = true;
        }
    }
}

fn resolve_proto_clean_data_descs(
    module: &Module,
    facts: &ClosedClassInitFacts,
    sites: &[DefinePropertyCallSite],
) -> DetHashMap<InstId, Option<ClosedDescRawVal>> {
    let mut out: DetHashMap<InstId, Option<ClosedDescRawVal>> = DetHashMap::default();
    if sites.is_empty() || !facts.object_builtin_unmutated() {
        return out;
    }

    let mut builders: DetHashMap<ValueId, TrackedDescBuilder> = DetHashMap::default();
    let mut order: Vec<ValueId> = Vec::new();
    let mut site_by_call: DetHashMap<InstId, DefinePropertyCallSite> = DetHashMap::default();
    for &site in sites {
        let root = facts.peel_with_single_lex(site.desc_root);
        let norm = DefinePropertyCallSite {
            desc_root: root,
            ..site
        };
        let entry = builders.entry(root).or_insert_with(|| {
            order.push(root);
            TrackedDescBuilder::default()
        });
        entry.site_ref_count += 1;
        entry.sole_site = (entry.site_ref_count == 1).then_some(norm);
        site_by_call.insert(site.call_iid, norm);
    }

    let mut verified_dom_calls: DetHashSet<InstId> = DetHashSet::default();
    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.blocks.is_empty() || fd.role == FuncRole::SyntheticHarness {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        for &bid in &fd.blocks {
            let Some(bb) = module.block(bid) else {
                continue;
            };
            for (pos, &iid) in bb.insts.iter().enumerate() {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Some(&site) = site_by_call.get(&iid)
                    && site.func == fid
                    && site.block == bid
                    && site.pos == pos
                    && let Op::Call {
                        callee,
                        this,
                        args,
                        kind: CallKind::Direct | CallKind::Dynamic,
                    } = &inst.op
                    && args.len() >= 3
                    && facts.is_clean_object_builtin_call(module, *callee) == Some("defineProperty")
                    && this.is_none_or(|t| facts.is_clean_object_global_val(t))
                    && facts.peel_with_dom_single_lex(args[2]) == site.desc_root
                {
                    verified_dom_calls.insert(iid);
                }

                if let Some(r) = inst.result
                    && let Some(td) = builders.get_mut(&r)
                {
                    if let Op::AllocObject { shape } = &inst.op {
                        td.alloc_loc = Some(InstLoc {
                            func: fid,
                            block: bid,
                            pos,
                        });
                        harvest_alloc_object_shape(
                            module,
                            *shape,
                            &mut td.static_entries,
                            &mut td.shape_has_accessor_or_proto,
                        );
                    } else {
                        td.not_alloc_object = true;
                    }
                }

                inst.op.for_each_operand(|ov| {
                    let root = facts.peel_with_single_lex(ov);
                    let Some(td) = builders.get_mut(&root) else {
                        return;
                    };
                    match &inst.op {
                        Op::Mov { src }
                        | Op::CheckCast { val: src, .. }
                        | Op::ThrowUndefinedIfHole { value: src, .. }
                        | Op::ThrowUndefinedIfHoleWithName { value: src, .. }
                            if *src == ov => {}
                        Op::PutLexVar { value, .. }
                            if *value == ov && facts.is_clean_single_lex_put(iid) => {}
                        Op::LoadProp { object, .. } if *object == ov => {}
                        Op::StoreProp {
                            object,
                            name,
                            value,
                        }
                        | Op::StoreOwnPropName {
                            object,
                            name,
                            value,
                            ..
                        } if *object == ov => {
                            if module.sym.resolve(*name) == Some("__proto__")
                                || *value == ov
                                || facts.peel_with_single_lex(*value) == root
                            {
                                td.escaped_or_mutated_proto = true;
                            } else {
                                td.writes.push(RecordedDescWrite {
                                    loc: InstLoc {
                                        func: fid,
                                        block: bid,
                                        pos,
                                    },
                                    raw_obj: *object,
                                    key: *name,
                                    val: *value,
                                    dom_target: facts.peel_with_dom_single_lex(*object) == root,
                                });
                            }
                        }
                        Op::Call {
                            callee, this, args, ..
                        } if verified_dom_calls.contains(&iid)
                            && args.get(2) == Some(&ov)
                            && *callee != ov
                            && facts.peel_with_single_lex(*callee) != root
                            && this.is_none_or(|t| {
                                t != ov && facts.peel_with_single_lex(t) != root
                            })
                            && args.iter().enumerate().all(|(ai, &a)| {
                                ai == 2 || (a != ov && facts.peel_with_single_lex(a) != root)
                            }) =>
                        {
                            td.def_prop_arg2_uses += 1;
                        }
                        _ => {
                            td.escaped_or_mutated_proto = true;
                        }
                    }
                });
            }
        }
    }

    for root in order {
        let Some(td) = builders.remove(&root) else {
            continue;
        };
        if td.alloc_loc.is_none()
            || td.not_alloc_object
            || td.shape_has_accessor_or_proto
            || td.escaped_or_mutated_proto
            || td.site_ref_count != 1
            || td.def_prop_arg2_uses != 1
            || td.writes.len() > MAX_CLOSED_DESC_WRITES
        {
            continue;
        }
        let Some(site) = td.sole_site else { continue };
        let Some(alloc) = td.alloc_loc else { continue };
        if !verified_dom_calls.contains(&site.call_iid)
            || alloc.func != site.func
            || alloc.block != site.block
            || alloc.pos >= site.pos
            || !td.writes.iter().all(|w| {
                w.dom_target
                    && w.loc.func == site.func
                    && w.loc.block == site.block
                    && alloc.pos < w.loc.pos
                    && w.loc.pos < site.pos
            })
        {
            continue;
        }
        let mut val_opt: Option<ClosedDescRawVal> = None;
        let mut valid_data_only = true;
        for entry in &td.static_entries {
            match module.sym.resolve(entry.key) {
                Some("value") => val_opt = Some(entry.raw),
                Some("writable" | "enumerable" | "configurable") => {}
                _ => {
                    valid_data_only = false;
                    break;
                }
            }
        }
        if valid_data_only {
            for w in &td.writes {
                match module.sym.resolve(w.key) {
                    Some("value") => val_opt = Some(ClosedDescRawVal::SsaVal(w.val)),
                    Some("writable" | "enumerable" | "configurable") => {}
                    _ => {
                        valid_data_only = false;
                        break;
                    }
                }
            }
        }
        if valid_data_only {
            out.insert(site.call_iid, val_opt);
        }
    }

    out
}

fn harvest_inherited_proto_candidates(
    module: &Module,
    facts: &ClosedClassInitFacts,
    tracked_order: &[ValueId],
    builders: &DetHashMap<ValueId, TrackedDescBuilder>,
) -> InheritedProtoHarvest {
    let all_builders_clean_alloc = builders.values().all(|td| {
        td.alloc_loc.is_some()
            && !td.not_alloc_object
            && !td.shape_has_accessor_or_proto
            && !td.escaped_or_mutated_proto
    });
    if facts.object_proto_clean() && all_builders_clean_alloc {
        return InheritedProtoHarvest {
            entries: Vec::new(),
            proto_has_desc_key_accessor: false,
        };
    }

    let peel_fn = |v: ValueId| facts.peel(v);
    let peel_lex_fn = |v: ValueId| facts.peel_with_single_lex(v);

    let mut custom_desc_protos: DetHashSet<ValueId> = DetHashSet::default();
    let mut custom_desc_proto_owners: DetHashSet<ValueId> = DetHashSet::default();
    let mut literal_proto_cids: Vec<ConstId> = Vec::new();
    let mut proto_has_desc_key_accessor = false;

    if !all_builders_clean_alloc {
        let mut proto_edges: DetHashMap<ValueId, Vec<ValueId>> = DetHashMap::default();
        let mut create_with_non_null_props: DetHashSet<ValueId> = DetHashSet::default();

        for fd in &module.functions {
            if fd.blocks.is_empty() || fd.role == FuncRole::SyntheticHarness {
                continue;
            }
            for &bid in &fd.blocks {
                let Some(bb) = module.block(bid) else {
                    continue;
                };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::Call { callee, args, .. } => {
                            let Some((_, msym)) =
                                resolve_callee_prop_load(module, &peel_fn, &peel_lex_fn, *callee)
                            else {
                                continue;
                            };
                            match module.sym.resolve(msym) {
                                Some("create") => {
                                    if let Some(r) = inst.result {
                                        let cr = facts.peel_with_single_lex(r);
                                        if let Some(&proto) = args.first() {
                                            proto_edges.entry(cr).or_default().push(proto);
                                        }
                                        if args.get(1).is_some_and(|&props| {
                                            !is_nullish_with_policy(
                                                module,
                                                facts.peel_with_single_lex(props),
                                                CarrierPolicy::CHECK_CAST_AND_HOLE_GUARDS,
                                            )
                                        }) {
                                            create_with_non_null_props.insert(cr);
                                        }
                                    }
                                }
                                Some("setPrototypeOf") => {
                                    if let Some(&obj) = args.first() {
                                        let co = facts.peel_with_single_lex(obj);
                                        if let Some(&proto) = args.get(1) {
                                            proto_edges.entry(co).or_default().push(proto);
                                        }
                                        if let Some(r) = inst.result {
                                            let cr = facts.peel_with_single_lex(r);
                                            proto_edges.entry(cr).or_default().push(obj);
                                            if let Some(&proto) = args.get(1) {
                                                proto_edges.entry(cr).or_default().push(proto);
                                            }
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                        Op::SetObjectWithProto { obj, proto } => {
                            proto_edges
                                .entry(facts.peel_with_single_lex(*obj))
                                .or_default()
                                .push(*proto);
                            if let Some(r) = inst.result {
                                proto_edges
                                    .entry(facts.peel_with_single_lex(r))
                                    .or_default()
                                    .push(*proto);
                            }
                        }
                        Op::StoreProp {
                            object,
                            name,
                            value,
                        }
                        | Op::StoreOwnPropName {
                            object,
                            name,
                            value,
                            ..
                        } if module.sym.resolve(*name) == Some("__proto__") => {
                            proto_edges
                                .entry(facts.peel_with_single_lex(*object))
                                .or_default()
                                .push(*value);
                        }
                        Op::StorePropDyn { object, key, value }
                        | Op::StoreOwnPropDyn {
                            object, key, value, ..
                        } => {
                            if !matches!(
                                classify_dyn_prop_key(module, facts.peel(*key)),
                                FieldKey::Named(s) if module.sym.resolve(s) != Some("__proto__")
                            ) {
                                proto_edges
                                    .entry(facts.peel_with_single_lex(*object))
                                    .or_default()
                                    .push(*value);
                            }
                        }
                        Op::AllocObject { shape } => {
                            if let Some(r) = inst.result
                                && builders.contains_key(&facts.peel_with_single_lex(r))
                            {
                                collect_literal_dunder_proto_cids(
                                    module,
                                    *shape,
                                    &mut literal_proto_cids,
                                );
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        let mut work: Vec<ValueId> = Vec::new();
        for &desc_root in tracked_order {
            if create_with_non_null_props.contains(&desc_root) {
                proto_has_desc_key_accessor = true;
            }
            if let Some(parents) = proto_edges.get(&desc_root) {
                work.extend_from_slice(parents);
            }
            if let Some(ValueDef::Inst(def_iid)) = module.value(desc_root).map(|vd| vd.def)
                && let Some(Op::Phi { entries }) = module.inst(def_iid).map(|i| &i.op)
            {
                for e in entries {
                    let ev = facts.peel_with_single_lex(e.value);
                    if create_with_non_null_props.contains(&ev) {
                        proto_has_desc_key_accessor = true;
                    }
                    if let Some(parents) = proto_edges.get(&ev) {
                        work.extend_from_slice(parents);
                    }
                }
            }
        }

        while let Some(cur) = work.pop() {
            for cand in [cur, facts.peel(cur), facts.peel_with_single_lex(cur)] {
                if !custom_desc_protos.insert(cand) {
                    continue;
                }
                if create_with_non_null_props.contains(&cand) {
                    proto_has_desc_key_accessor = true;
                }
                if let Some(parents) = proto_edges.get(&cand) {
                    work.extend_from_slice(parents);
                }
                if let Some(ValueDef::Inst(def_iid)) = module.value(cand).map(|vd| vd.def)
                    && let Some(def_op) = module.inst(def_iid).map(|i| &i.op)
                {
                    match def_op {
                        Op::Phi { entries } => {
                            for e in entries {
                                work.push(e.value);
                            }
                        }
                        Op::LoadProp { object, name }
                            if module.sym.resolve(*name) == Some("prototype") =>
                        {
                            custom_desc_proto_owners.insert(facts.peel_with_single_lex(*object));
                        }
                        Op::LoadPropDyn { object, key }
                            if matches!(
                                classify_dyn_prop_key(module, facts.peel(*key)),
                                FieldKey::Named(s) if module.sym.resolve(s) == Some("prototype")
                            ) =>
                        {
                            custom_desc_proto_owners.insert(facts.peel_with_single_lex(*object));
                        }
                        Op::AllocObject { shape } => {
                            collect_literal_dunder_proto_cids(
                                module,
                                *shape,
                                &mut literal_proto_cids,
                            );
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    let mut entries: Vec<DescCandidateWrite> = Vec::new();
    if !literal_proto_cids.is_empty() {
        let mut seen_cids: DetHashSet<ConstId> = DetHashSet::default();
        while let Some(cid) = literal_proto_cids.pop() {
            if seen_cids.insert(cid) {
                harvest_proto_const_shape(
                    module,
                    cid,
                    &mut entries,
                    &mut proto_has_desc_key_accessor,
                    &mut literal_proto_cids,
                );
            }
        }
    }

    if facts.object_proto_clean() && custom_desc_protos.is_empty() {
        return InheritedProtoHarvest {
            entries,
            proto_has_desc_key_accessor,
        };
    }

    let is_custom_owner_proto_load = |v: ValueId| -> bool {
        if custom_desc_proto_owners.is_empty() {
            return false;
        }
        let Some(ValueDef::Inst(def_iid)) = module.value(v).map(|vd| vd.def) else {
            return false;
        };
        match module.inst(def_iid).map(|i| &i.op) {
            Some(Op::LoadProp { object, name })
                if module.sym.resolve(*name) == Some("prototype") =>
            {
                custom_desc_proto_owners.contains(&facts.peel_with_single_lex(*object))
            }
            Some(Op::LoadPropDyn { object, key })
                if matches!(
                    classify_dyn_prop_key(module, facts.peel(*key)),
                    FieldKey::Named(s) if module.sym.resolve(s) == Some("prototype")
                ) =>
            {
                custom_desc_proto_owners.contains(&facts.peel_with_single_lex(*object))
            }
            _ => false,
        }
    };

    let may_be_desc_proto_recv = |recv: ValueId| -> bool {
        let pr = facts.peel(recv);
        let pl = facts.peel_with_single_lex(recv);
        if facts.may_alias_object_proto_bits.contains(recv.index())
            || facts.may_alias_object_proto_bits.contains(pr.index())
            || facts.may_alias_object_proto_bits.contains(pl.index())
        {
            return true;
        }
        if !custom_desc_protos.is_empty()
            && (custom_desc_protos.contains(&recv)
                || custom_desc_protos.contains(&pr)
                || custom_desc_protos.contains(&pl)
                || is_custom_owner_proto_load(pl))
        {
            return true;
        }
        facts.object_proto_escaped
            && !facts.is_pure_prim(recv)
            && !facts.is_pure_prim(pr)
            && !(facts.object_builtin_unmutated()
                && (facts.is_clean_object_global_val(recv) || facts.is_clean_object_global_val(pr)))
            && !facts.known_non_obj_proto_vals.contains(recv.index())
            && !facts.known_non_obj_proto_vals.contains(pr.index())
            && !facts.is_clean_single_alloc_obj(recv)
            && !facts.is_clean_single_alloc_obj(pr)
    };

    // Pre-collect any `Object.defineProperty(proto, "get"|"set"|"value", cleanDataDesc)` sites
    // and any `AllocObject` sources copied onto `may_be_desc_proto_recv` via `CopyDataProps` / `"assign"`.
    let mut proto_dp_sites: Vec<DefinePropertyCallSite> = Vec::new();
    let mut assign_src_set: DetHashSet<ValueId> = DetHashSet::default();
    let record_assign_src = |raw_src: ValueId, out: &mut DetHashSet<ValueId>| {
        let ps = facts.peel_with_single_lex(raw_src);
        out.insert(ps);
        if let Some(ValueDef::Inst(def_iid)) = module.value(ps).map(|vd| vd.def)
            && let Some(Op::Phi { entries }) = module.inst(def_iid).map(|i| &i.op)
        {
            for e in entries {
                out.insert(facts.peel_with_single_lex(e.value));
            }
        }
    };
    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.blocks.is_empty() || fd.role == FuncRole::SyntheticHarness {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        for &bid in &fd.blocks {
            let Some(bb) = module.block(bid) else {
                continue;
            };
            for (pos, &iid) in bb.insts.iter().enumerate() {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::CopyDataProps { dst, src } if may_be_desc_proto_recv(*dst) => {
                        record_assign_src(*src, &mut assign_src_set);
                    }
                    Op::Call { callee, args, .. } => {
                        if args.first().is_some_and(|&dst| may_be_desc_proto_recv(dst))
                            && resolve_callee_prop_load(module, &peel_fn, &peel_lex_fn, *callee)
                                .and_then(|(_, msym)| module.sym.resolve(msym))
                                == Some("assign")
                        {
                            for &s in args.iter().skip(1) {
                                record_assign_src(s, &mut assign_src_set);
                            }
                        }
                        if args.len() >= 3
                            && may_be_desc_proto_recv(args[0])
                            && matches!(
                                classify_dyn_prop_key(module, facts.peel(args[1])),
                                FieldKey::Named(ksym)
                                    if module
                                        .sym
                                        .resolve(ksym)
                                        .is_some_and(is_desc_value_or_accessor_key)
                            )
                            && facts.is_clean_object_builtin_call(module, *callee)
                                == Some("defineProperty")
                        {
                            proto_dp_sites.push(DefinePropertyCallSite {
                                call_iid: iid,
                                func: fid,
                                block: bid,
                                pos,
                                desc_root: args[2],
                            });
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    let proto_clean_data_val_by_call =
        resolve_proto_clean_data_descs(module, facts, &proto_dp_sites);

    let known_desc_val_syms: [Option<Sym>; 3] = [
        module.sym.get("get"),
        module.sym.get("set"),
        module.sym.get("value"),
    ];

    let mut assign_src_entries: DetHashMap<ValueId, Vec<DescCandidateWrite>> =
        DetHashMap::default();
    if !assign_src_set.is_empty() {
        let mut ignored_acc = false;
        let mut ignored_proto_cids: Vec<ConstId> = Vec::new();
        for fd in &module.functions {
            if fd.blocks.is_empty() || fd.role == FuncRole::SyntheticHarness {
                continue;
            }
            for &bid in &fd.blocks {
                let Some(bb) = module.block(bid) else {
                    continue;
                };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    if let Some(r) = inst.result
                        && assign_src_set.contains(&r)
                        && let Op::AllocObject { shape } = &inst.op
                    {
                        harvest_proto_const_shape(
                            module,
                            *shape,
                            assign_src_entries.entry(r).or_default(),
                            &mut ignored_acc,
                            &mut ignored_proto_cids,
                        );
                    }
                    match &inst.op {
                        Op::StoreProp {
                            object,
                            name,
                            value,
                        }
                        | Op::StoreOwnPropName {
                            object,
                            name,
                            value,
                            ..
                        } => {
                            let root = facts.peel_with_single_lex(*object);
                            if assign_src_set.contains(&root)
                                && module
                                    .sym
                                    .resolve(*name)
                                    .is_some_and(is_desc_value_or_accessor_key)
                            {
                                assign_src_entries.entry(root).or_default().push(
                                    DescCandidateWrite {
                                        key: *name,
                                        raw: ClosedDescRawVal::SsaVal(*value),
                                    },
                                );
                            }
                        }
                        Op::DefineMethod {
                            object, name, func, ..
                        } => {
                            let root = facts.peel_with_single_lex(*object);
                            if assign_src_set.contains(&root)
                                && module
                                    .sym
                                    .resolve(*name)
                                    .is_some_and(is_desc_value_or_accessor_key)
                            {
                                let is_gs = peel_callable_func(module, facts.peel(*func))
                                    .and_then(|mf| module.func(mf))
                                    .is_some_and(|mfd| {
                                        matches!(
                                            mfd.kind,
                                            FunctionKind::Getter | FunctionKind::Setter
                                        )
                                    });
                                if !is_gs {
                                    assign_src_entries.entry(root).or_default().push(
                                        DescCandidateWrite {
                                            key: *name,
                                            raw: ClosedDescRawVal::SsaVal(*func),
                                        },
                                    );
                                }
                            }
                        }
                        Op::StorePropDyn { object, key, value }
                        | Op::StoreOwnPropDyn {
                            object, key, value, ..
                        } => {
                            let root = facts.peel_with_single_lex(*object);
                            if assign_src_set.contains(&root) {
                                match classify_dyn_prop_key(module, facts.peel(*key)) {
                                    FieldKey::Named(ksym)
                                        if module
                                            .sym
                                            .resolve(ksym)
                                            .is_some_and(is_desc_value_or_accessor_key) =>
                                    {
                                        assign_src_entries.entry(root).or_default().push(
                                            DescCandidateWrite {
                                                key: ksym,
                                                raw: ClosedDescRawVal::SsaVal(*value),
                                            },
                                        );
                                    }
                                    FieldKey::AnyDynamic => {
                                        let slot = assign_src_entries.entry(root).or_default();
                                        for ksym in known_desc_val_syms.into_iter().flatten() {
                                            slot.push(DescCandidateWrite {
                                                key: ksym,
                                                raw: ClosedDescRawVal::SsaVal(*value),
                                            });
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    let append_assign_src = |raw_src: ValueId, out: &mut Vec<DescCandidateWrite>| {
        let ps = facts.peel_with_single_lex(raw_src);
        if let Some(list) = assign_src_entries.get(&ps) {
            out.extend_from_slice(list);
        }
        if let Some(ValueDef::Inst(def_iid)) = module.value(ps).map(|vd| vd.def)
            && let Some(Op::Phi { entries: arms }) = module.inst(def_iid).map(|i| &i.op)
        {
            for e in arms {
                let ea = facts.peel_with_single_lex(e.value);
                if ea != ps
                    && let Some(list) = assign_src_entries.get(&ea)
                {
                    out.extend_from_slice(list);
                }
            }
        }
    };

    let mut nested_proto_cids: Vec<ConstId> = Vec::new();

    for fd in &module.functions {
        if fd.blocks.is_empty() || fd.role == FuncRole::SyntheticHarness {
            continue;
        }
        for &bid in &fd.blocks {
            let Some(bb) = module.block(bid) else {
                continue;
            };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::AllocObject { shape } => {
                        if let Some(r) = inst.result
                            && may_be_desc_proto_recv(r)
                        {
                            harvest_proto_const_shape(
                                module,
                                *shape,
                                &mut entries,
                                &mut proto_has_desc_key_accessor,
                                &mut nested_proto_cids,
                            );
                        }
                    }
                    Op::CopyDataProps { dst, src } => {
                        if may_be_desc_proto_recv(*dst) {
                            proto_has_desc_key_accessor = true;
                            append_assign_src(*src, &mut entries);
                        }
                    }
                    Op::StoreProp {
                        object,
                        name,
                        value,
                    }
                    | Op::StoreOwnPropName {
                        object,
                        name,
                        value,
                        ..
                    } => {
                        if may_be_desc_proto_recv(*object)
                            && module
                                .sym
                                .resolve(*name)
                                .is_some_and(is_desc_value_or_accessor_key)
                        {
                            entries.push(DescCandidateWrite {
                                key: *name,
                                raw: ClosedDescRawVal::SsaVal(*value),
                            });
                        }
                    }
                    Op::DefineMethod {
                        object, name, func, ..
                    } => {
                        if may_be_desc_proto_recv(*object) {
                            let is_gs = peel_callable_func(module, facts.peel(*func))
                                .and_then(|mf| module.func(mf))
                                .is_some_and(|mfd| {
                                    matches!(mfd.kind, FunctionKind::Getter | FunctionKind::Setter)
                                        || matches!(
                                            mfd.static_role,
                                            erek_ir::module::StaticCallableRole::AccessorGetter
                                                | erek_ir::module::StaticCallableRole::AccessorSetter
                                        )
                                });
                            if let Some(kname) = module.sym.resolve(*name) {
                                if is_gs {
                                    if is_any_desc_attr_key(kname) {
                                        proto_has_desc_key_accessor = true;
                                    }
                                } else if is_desc_value_or_accessor_key(kname) {
                                    entries.push(DescCandidateWrite {
                                        key: *name,
                                        raw: ClosedDescRawVal::SsaVal(*func),
                                    });
                                }
                            }
                        }
                    }
                    Op::StorePropDyn { object, key, value }
                    | Op::StoreOwnPropDyn {
                        object, key, value, ..
                    } => {
                        if may_be_desc_proto_recv(*object) {
                            match classify_dyn_prop_key(module, facts.peel(*key)) {
                                FieldKey::Named(ksym) => {
                                    if module
                                        .sym
                                        .resolve(ksym)
                                        .is_some_and(is_desc_value_or_accessor_key)
                                    {
                                        entries.push(DescCandidateWrite {
                                            key: ksym,
                                            raw: ClosedDescRawVal::SsaVal(*value),
                                        });
                                    }
                                }
                                FieldKey::AnyIndex => {}
                                FieldKey::AnyDynamic => {
                                    if known_desc_val_syms.iter().any(Option::is_none) {
                                        proto_has_desc_key_accessor = true;
                                    }
                                    for ksym in known_desc_val_syms.into_iter().flatten() {
                                        entries.push(DescCandidateWrite {
                                            key: ksym,
                                            raw: ClosedDescRawVal::SsaVal(*value),
                                        });
                                    }
                                }
                            }
                        }
                    }
                    Op::DefineGetterSetterByValue { obj, key, .. } => {
                        if may_be_desc_proto_recv(*obj)
                            && key_may_hit_any_desc_attr(module, facts, Some(*key))
                        {
                            proto_has_desc_key_accessor = true;
                        }
                    }
                    Op::Call {
                        callee, this, args, ..
                    } => {
                        let this_is_proto = this.is_some_and(may_be_desc_proto_recv);
                        let any_arg_is_proto = args.iter().any(|&a| may_be_desc_proto_recv(a));
                        let resolved_m =
                            resolve_callee_prop_load(module, &peel_fn, &peel_lex_fn, *callee);
                        let method_name = resolved_m.and_then(|(_, msym)| module.sym.resolve(msym));
                        let is_clean_obj_static = facts.object_builtin_unmutated()
                            && resolved_m.is_some_and(|(co, _)| {
                                facts.is_clean_object_global_val(co)
                                    || facts.is_clean_object_global_val(
                                        facts.peel_with_dom_single_lex(co),
                                    )
                            });

                        match method_name {
                            Some("assign") => {
                                if args.first().is_some_and(|&dst| may_be_desc_proto_recv(dst)) {
                                    proto_has_desc_key_accessor = true;
                                    for &s in args.iter().skip(1) {
                                        append_assign_src(s, &mut entries);
                                    }
                                } else if (this_is_proto || any_arg_is_proto)
                                    && !(is_clean_obj_static && !this_is_proto)
                                {
                                    proto_has_desc_key_accessor = true;
                                }
                            }
                            Some("__defineGetter__" | "__defineSetter__") => {
                                let recv = this.or_else(|| resolved_m.map(|(co, _)| co));
                                if recv.is_some_and(may_be_desc_proto_recv)
                                    && key_may_hit_any_desc_attr(
                                        module,
                                        facts,
                                        args.first().copied(),
                                    )
                                {
                                    proto_has_desc_key_accessor = true;
                                }
                                if any_arg_is_proto {
                                    proto_has_desc_key_accessor = true;
                                }
                            }
                            Some("defineProperties") => {
                                if this_is_proto || any_arg_is_proto {
                                    proto_has_desc_key_accessor = true;
                                }
                            }
                            Some("defineProperty") => {
                                let first_arg_is_proto =
                                    args.first().is_some_and(|&t| may_be_desc_proto_recv(t));
                                let other_arg_is_proto =
                                    args.iter().skip(1).any(|&a| may_be_desc_proto_recv(a));
                                if first_arg_is_proto {
                                    let key_opt = args.get(1).copied();
                                    if is_clean_obj_static
                                        && !this_is_proto
                                        && !other_arg_is_proto
                                        && let Some(k) = key_opt
                                        && let FieldKey::Named(ksym) =
                                            classify_dyn_prop_key(module, facts.peel(k))
                                        && module
                                            .sym
                                            .resolve(ksym)
                                            .is_some_and(is_desc_value_or_accessor_key)
                                        && let Some(&val_opt) =
                                            proto_clean_data_val_by_call.get(&iid)
                                    {
                                        if let Some(raw_val) = val_opt {
                                            entries.push(DescCandidateWrite {
                                                key: ksym,
                                                raw: raw_val,
                                            });
                                        }
                                    } else if !is_clean_obj_static
                                        || this_is_proto
                                        || other_arg_is_proto
                                        || key_may_hit_any_desc_attr(module, facts, key_opt)
                                    {
                                        proto_has_desc_key_accessor = true;
                                    }
                                } else if this_is_proto || other_arg_is_proto {
                                    proto_has_desc_key_accessor = true;
                                }
                            }
                            Some(mname)
                                if this_is_proto
                                    && !any_arg_is_proto
                                    && is_pure_object_proto_query_method(mname) => {}
                            Some("create")
                                if is_clean_obj_static
                                    && !this_is_proto
                                    && args.get(1).is_none_or(|&props| {
                                        is_nullish_with_policy(
                                            module,
                                            facts.peel_with_single_lex(props),
                                            CarrierPolicy::CHECK_CAST_AND_HOLE_GUARDS,
                                        )
                                    }) => {}
                            Some("setPrototypeOf")
                                if is_clean_obj_static
                                    && !this_is_proto
                                    && args
                                        .first()
                                        .is_some_and(|&t| !may_be_desc_proto_recv(t)) => {}
                            Some(
                                "getPrototypeOf"
                                | "getOwnPropertyDescriptor"
                                | "getOwnPropertyDescriptors"
                                | "getOwnPropertyNames"
                                | "getOwnPropertySymbols"
                                | "keys"
                                | "values"
                                | "entries"
                                | "is"
                                | "hasOwn"
                                | "isFrozen"
                                | "isSealed"
                                | "isExtensible"
                                | "freeze"
                                | "seal"
                                | "preventExtensions",
                            ) if is_clean_obj_static && !this_is_proto => {}
                            _ => {
                                if this_is_proto || any_arg_is_proto {
                                    proto_has_desc_key_accessor = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    if !nested_proto_cids.is_empty() {
        let mut seen_cids: DetHashSet<ConstId> = DetHashSet::default();
        while let Some(cid) = nested_proto_cids.pop() {
            if seen_cids.insert(cid) {
                harvest_proto_const_shape(
                    module,
                    cid,
                    &mut entries,
                    &mut proto_has_desc_key_accessor,
                    &mut nested_proto_cids,
                );
            }
        }
    }

    InheritedProtoHarvest {
        entries,
        proto_has_desc_key_accessor,
    }
}

fn harvest_alloc_object_shape(
    module: &Module,
    shape: ConstId,
    out_entries: &mut Vec<DescCandidateWrite>,
    has_accessor_or_proto: &mut bool,
) {
    let push_pair =
        |k_cid: ConstId, v_cid: ConstId, out: &mut Vec<DescCandidateWrite>, bad: &mut bool| {
            let Some(ConstView::String(ksym)) = module.consts.get(k_cid) else {
                *bad = true;
                return;
            };
            if module.sym.resolve(ksym) == Some("__proto__") {
                *bad = true;
                return;
            }
            if matches!(
                module.consts.get(v_cid),
                Some(
                    ConstView::AccessorPlaceholder
                        | ConstView::MethodRef {
                            kind: LitMethodKind::Getter | LitMethodKind::Setter,
                            ..
                        }
                )
            ) {
                *bad = true;
                return;
            }
            out.push(DescCandidateWrite {
                key: ksym,
                raw: ClosedDescRawVal::StaticConst(v_cid),
            });
        };

    match module.consts.get(shape) {
        Some(ConstView::ObjectLiteral(entries)) => {
            for entry in entries {
                push_pair(entry.key, entry.value, out_entries, has_accessor_or_proto);
            }
        }
        Some(ConstView::ArrayLiteral(items)) => {
            if items.is_empty() {
                return;
            }
            if items.len() % 2 != 0 {
                *has_accessor_or_proto = true;
                return;
            }
            let mut idx = 0usize;
            while idx + 1 < items.len() {
                push_pair(
                    items[idx],
                    items[idx + 1],
                    out_entries,
                    has_accessor_or_proto,
                );
                idx += 2;
            }
        }
        Some(ConstView::Undefined | ConstView::Null) => {}
        _ => {
            *has_accessor_or_proto = true;
        }
    }
}

fn fold_closed_single_use_desc(
    module: &Module,
    entries: &[DescCandidateWrite],
) -> Option<ClosedSingleUseDesc> {
    let mut out = ClosedSingleUseDesc::default();
    for entry in entries {
        match module.sym.resolve(entry.key)? {
            "get" => out.get = Some(entry.raw),
            "set" => out.set = Some(entry.raw),
            "configurable" => out.configurable = Some(entry.raw),
            "enumerable" => out.has_enumerable = true,
            _ => return None,
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::callgraph::reactive::ReactiveModelIndex;
    use crate::dataflow::const_strings::AccessorPair;
    use crate::testutil::{add_block, add_func_named, add_param, emit, emit_void, link, mk_module};
    use erek_ir::consts::{Const, ObjectEntry};
    use erek_ir::op::{DefineClassData, MemberAttrs, OwnStoreKind};
    use erek_ir::verify_module;

    fn entry_of(m: &Module, f: FuncId) -> BlockId {
        m.func(f).expect("func").blocks[0]
    }

    fn inst_of(m: &Module, v: ValueId) -> InstId {
        match m.value(v).expect("value").def {
            ValueDef::Inst(iid) => iid,
            other => panic!("expected ValueDef::Inst, got {other:?}"),
        }
    }

    fn add_empty_fn(m: &mut Module, name: &str, kind: FunctionKind) -> FuncId {
        let fid = add_func_named(m, name);
        m.func_mut(fid).expect("func").kind = kind;
        let b = entry_of(m, fid);
        emit_void(m, b, Op::Return { value: None });
        fid
    }

    #[test]
    fn unrelated_dyn_delete_instanceof_new_object_and_single_lex_keep_object_clean() {
        let mut m = mk_module();
        let ctor_fn = add_empty_fn(&mut m, "CleanCls", FunctionKind::Constructor);
        let getter_fn = add_empty_fn(&mut m, "get_p", FunctionKind::Getter);
        let driver = add_func_named(&mut m, "func_main_0");
        let other_map = add_param(&mut m, driver, 0);
        let dyn_key = add_param(&mut m, driver, 1);
        let probe_x = add_param(&mut m, driver, 2);
        let b = entry_of(&m, driver);

        let _ = emit(
            &mut m,
            b,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );

        // Unrelated `delete otherMap[dynKey]` must NOT poison `object_builtin_unmutated`
        // or `object_proto_clean`.
        let _ = emit(
            &mut m,
            b,
            Op::DeleteProp {
                object: other_map,
                key: dyn_key,
            },
        );

        let s_object = m.sym.intern("Object");
        let s_proto = m.sym.intern("prototype");
        let s_def_prop = m.sym.intern("defineProperty");
        let s_gopd = m.sym.intern("getOwnPropertyDescriptor");
        let s_get = m.sym.intern("get");
        let s_p = m.sym.intern("p");

        let obj_raw = emit(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: s_object,
                default: None,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: obj_raw,
                kind: LexEnvKind::Plain,
            },
        );
        let obj_lex = emit(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );

        // `probe_x instanceof Object`, `probe_x === Object`, and `new Object()` are safe uses.
        let _ = emit(
            &mut m,
            b,
            Op::Compare {
                op: CmpOp::InstanceOf,
                lhs: probe_x,
                rhs: obj_lex,
            },
        );
        let _ = emit(
            &mut m,
            b,
            Op::Compare {
                op: CmpOp::StrictEq,
                lhs: probe_x,
                rhs: obj_lex,
            },
        );
        let fresh_from_new_obj = emit(
            &mut m,
            b,
            Op::Call {
                callee: obj_lex,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );

        // Fresh `AllocObject` writing `"defineProperty"` own property must NOT clobber `Object`.
        let empty_obj_shape = m.consts.push_object([]);
        let fresh_mock = emit(
            &mut m,
            b,
            Op::AllocObject {
                shape: empty_obj_shape,
            },
        );
        let g_clos = emit(
            &mut m,
            b,
            Op::DefineFunc {
                body: getter_fn,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: fresh_mock,
                name: s_def_prop,
                value: g_clos,
            },
        );

        let empty_members = m.consts.push_array([]);
        let cls_val = emit(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_fn,
                heritage: None,
                members: empty_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let cls_proto = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: cls_val,
                name: s_proto,
            },
        );

        let desc = emit(
            &mut m,
            b,
            Op::AllocObject {
                shape: empty_obj_shape,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: desc,
                name: s_get,
                value: g_clos,
            },
        );
        let p_cid = m.consts.push(Const::String(s_p));
        let p_key = emit(&mut m, b, Op::LoadConst(p_cid));

        let def_prop_fn = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: obj_lex,
                name: s_def_prop,
            },
        );
        let _ = emit(
            &mut m,
            b,
            Op::Call {
                callee: def_prop_fn,
                this: Some(obj_lex),
                args: vec![cls_proto, p_key, desc],
                kind: CallKind::Direct,
            },
        );

        // `Object.defineProperty(new Object(), "p", ...)` also keeps `object_proto_clean` true.
        let desc2 = emit(
            &mut m,
            b,
            Op::AllocObject {
                shape: empty_obj_shape,
            },
        );
        let _ = emit(
            &mut m,
            b,
            Op::Call {
                callee: def_prop_fn,
                this: Some(obj_lex),
                args: vec![fresh_from_new_obj, p_key, desc2],
                kind: CallKind::Direct,
            },
        );

        let gopd_fn = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: obj_lex,
                name: s_gopd,
            },
        );
        let _ = emit(
            &mut m,
            b,
            Op::Call {
                callee: gopd_fn,
                this: Some(obj_lex),
                args: vec![cls_proto, p_key],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());

        let links = ModuleLinkTable::build(&m);
        let lex_env = StaticLexEnvIndex::build(&m, &links);
        let facts = ClosedClassInitFacts::build_with_carriers(
            &m,
            Some((&links, &lex_env)),
            |_| false,
            |_| false,
        );

        assert!(facts.object_builtin_unmutated());
        assert!(facts.object_proto_clean());
        assert_eq!(facts.peel_with_single_lex(obj_lex), obj_raw);
        assert!(facts.is_clean_object_global_val(obj_raw));
        assert!(facts.is_clean_object_global_val(obj_lex));
        assert_eq!(
            facts.is_clean_object_builtin_call(&m, def_prop_fn),
            Some("defineProperty")
        );
        assert_eq!(
            facts.is_clean_object_builtin_call(&m, gopd_fn),
            Some("getOwnPropertyDescriptor")
        );
        assert!(facts.is_clean_single_alloc_obj(desc));
        assert!(facts.approx_heap_bytes() > 0);

        // Negative contrast 1: `Object.prototype.extra = 1` keeps `object_builtin_unmutated`
        // true while flipping `object_proto_clean` to false.
        let mut m_proto_dirty = m.clone();
        let f_dirty = add_func_named(&mut m_proto_dirty, "dirty_proto");
        let bd = entry_of(&m_proto_dirty, f_dirty);
        let obj_d = emit(
            &mut m_proto_dirty,
            bd,
            Op::TryGetGlobal {
                name: s_object,
                default: None,
            },
        );
        let obj_proto = emit(
            &mut m_proto_dirty,
            bd,
            Op::LoadProp {
                object: obj_d,
                name: s_proto,
            },
        );
        let s_extra = m_proto_dirty.sym.intern("extra");
        let c_one = m_proto_dirty.consts.push(Const::Int32(1));
        let v_one = emit(&mut m_proto_dirty, bd, Op::LoadConst(c_one));
        emit_void(
            &mut m_proto_dirty,
            bd,
            Op::StoreProp {
                object: obj_proto,
                name: s_extra,
                value: v_one,
            },
        );
        emit_void(&mut m_proto_dirty, bd, Op::Return { value: None });
        let links_d = ModuleLinkTable::build(&m_proto_dirty);
        let lex_d = StaticLexEnvIndex::build(&m_proto_dirty, &links_d);
        let facts_d = ClosedClassInitFacts::build_with_carriers(
            &m_proto_dirty,
            Some((&links_d, &lex_d)),
            |_| false,
            |_| false,
        );
        assert!(facts_d.object_builtin_unmutated());
        assert!(!facts_d.object_proto_clean());

        // Negative contrast 2: `delete Object[dynKey]` flips BOTH `object_builtin_unmutated`
        // and `object_proto_clean` to false.
        let mut m_obj_del = m.clone();
        let f_del = add_func_named(&mut m_obj_del, "del_obj_dyn");
        let k_param = add_param(&mut m_obj_del, f_del, 0);
        let b_del = entry_of(&m_obj_del, f_del);
        let obj_del = emit(
            &mut m_obj_del,
            b_del,
            Op::TryGetGlobal {
                name: s_object,
                default: None,
            },
        );
        let _ = emit(
            &mut m_obj_del,
            b_del,
            Op::DeleteProp {
                object: obj_del,
                key: k_param,
            },
        );
        emit_void(&mut m_obj_del, b_del, Op::Return { value: None });
        let links_del = ModuleLinkTable::build(&m_obj_del);
        let lex_del = StaticLexEnvIndex::build(&m_obj_del, &links_del);
        let facts_del = ClosedClassInitFacts::build_with_carriers(
            &m_obj_del,
            Some((&links_del, &lex_del)),
            |_| false,
            |_| false,
        );
        assert!(!facts_del.object_builtin_unmutated());
        assert!(!facts_del.object_proto_clean());
        assert_eq!(
            facts_del.is_clean_object_builtin_call(&m_obj_del, def_prop_fn),
            None
        );
    }

    #[test]
    fn pre_call_descriptor_stores_preserve_dominance_while_hazards_interrupt() {
        let mut m = mk_module();
        let ctor_fn = add_empty_fn(&mut m, "DomCls", FunctionKind::Constructor);
        let getter_fn = add_empty_fn(&mut m, "dom_getter", FunctionKind::Getter);
        let sink_fn = add_empty_fn(&mut m, "escape_sink", FunctionKind::Function);

        let driver = add_func_named(&mut m, "func_main_0");
        let unk_a = add_param(&mut m, driver, 0);
        let unk_b = add_param(&mut m, driver, 1);
        let b = entry_of(&m, driver);

        let s_object = m.sym.intern("Object");
        let s_proto = m.sym.intern("prototype");
        let s_def_prop = m.sym.intern("defineProperty");
        let s_get = m.sym.intern("get");
        let s_enum = m.sym.intern("enumerable");
        let s_h = m.sym.intern("h");
        let s_dunder_proto = m.sym.intern("__proto__");

        let empty_members = m.consts.push_array([]);
        let cls_val = emit(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_fn,
                heritage: None,
                members: empty_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let load_cls_proto = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: cls_val,
                name: s_proto,
            },
        );
        let load_proto_h = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: load_cls_proto,
                name: s_h,
            },
        );

        let obj_val = emit(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: s_object,
                default: None,
            },
        );
        let load_def_prop = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: obj_val,
                name: s_def_prop,
            },
        );

        let empty_shape = m.consts.push_object([]);
        let clean_desc = emit(&mut m, b, Op::AllocObject { shape: empty_shape });
        let g_clos = emit(
            &mut m,
            b,
            Op::DefineFunc {
                body: getter_fn,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let store_desc_get = emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: clean_desc,
                name: s_get,
                value: g_clos,
            },
        );
        let c_false = m.consts.push(Const::Bool(false));
        let v_false = emit(&mut m, b, Op::LoadConst(c_false));
        let store_desc_enum = emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: clean_desc,
                name: s_enum,
                value: v_false,
            },
        );
        let c_h = m.consts.push(Const::String(s_h));
        let k_h = emit(&mut m, b, Op::LoadConst(c_h));
        let _ = emit(
            &mut m,
            b,
            Op::Call {
                callee: load_def_prop,
                this: Some(obj_val),
                args: vec![load_cls_proto, k_h, clean_desc],
                kind: CallKind::Direct,
            },
        );

        // Hazard AllocObject 1: literal getter in `ObjectLiteral` shape.
        let k_get_cid = m.consts.push(Const::String(s_get));
        let lit_getter_cid = m.consts.push(Const::method_ref_with_kind(
            getter_fn,
            LitMethodKind::Getter,
        ));
        let acc_shape = m
            .consts
            .push_object([ObjectEntry::new(k_get_cid, lit_getter_cid)]);
        let lit_acc_obj = emit(&mut m, b, Op::AllocObject { shape: acc_shape });
        let store_on_lit_acc = emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: lit_acc_obj,
                name: s_enum,
                value: v_false,
            },
        );

        // Hazard AllocObject 2: `__proto__` in `ObjectLiteral` shape.
        let k_proto_cid = m.consts.push(Const::String(s_dunder_proto));
        let c_null = m.consts.push(Const::Null);
        let proto_shape = m
            .consts
            .push_object([ObjectEntry::new(k_proto_cid, c_null)]);
        let lit_proto_obj = emit(&mut m, b, Op::AllocObject { shape: proto_shape });

        // Hazard AllocObject 3: escapes to non-`defineProperty` call.
        let escaped_obj = emit(&mut m, b, Op::AllocObject { shape: empty_shape });
        let store_on_escaped = emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: escaped_obj,
                name: s_enum,
                value: v_false,
            },
        );
        let sink_clos = emit(
            &mut m,
            b,
            Op::DefineFunc {
                body: sink_fn,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let _ = emit(
            &mut m,
            b,
            Op::Call {
                callee: sink_clos,
                this: None,
                args: vec![escaped_obj],
                kind: CallKind::Direct,
            },
        );

        // `StrictEq` on arbitrary unknown operands never coerces, while `Eq` may invoke `valueOf`.
        let strict_eq = emit(
            &mut m,
            b,
            Op::Compare {
                op: CmpOp::StrictEq,
                lhs: unk_a,
                rhs: unk_b,
            },
        );
        let loose_eq = emit(
            &mut m,
            b,
            Op::Compare {
                op: CmpOp::Eq,
                lhs: unk_a,
                rhs: unk_b,
            },
        );

        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(load_proto_h),
            },
        );
        assert!(verify_module(&m).is_ok());

        let facts = ClosedClassInitFacts::build_with_carriers(&m, None, |_| false, |_| false);
        assert!(facts.object_builtin_unmutated());
        assert!(facts.object_proto_clean());

        assert!(facts.is_clean_single_alloc_obj(clean_desc));
        assert!(!facts.is_clean_single_alloc_obj(lit_acc_obj));
        assert!(!facts.is_clean_single_alloc_obj(lit_proto_obj));
        assert!(!facts.is_clean_single_alloc_obj(escaped_obj));

        assert!(!facts.inst_interrupts_class_init_dominance(
            &m,
            m.inst(inst_of(&m, load_cls_proto)).expect("inst")
        ));
        assert!(!facts.inst_interrupts_class_init_dominance(
            &m,
            m.inst(inst_of(&m, load_def_prop)).expect("inst")
        ));
        assert!(
            facts.inst_interrupts_class_init_dominance(
                &m,
                m.inst(inst_of(&m, load_proto_h)).expect("inst")
            ),
            "`C.prototype.h` LoadProp must interrupt class-init dominance"
        );
        assert!(
            !facts.inst_interrupts_class_init_dominance(&m, m.inst(store_desc_get).expect("inst")),
            "pre-call `d.get = fn` on clean single-use descriptor must NOT interrupt dominance"
        );
        assert!(
            !facts.inst_interrupts_class_init_dominance(&m, m.inst(store_desc_enum).expect("inst")),
            "pre-call `d.enumerable = false` on clean single-use descriptor must NOT interrupt dominance"
        );
        assert!(
            facts.inst_interrupts_class_init_dominance(&m, m.inst(store_on_lit_acc).expect("inst"))
        );
        assert!(
            facts.inst_interrupts_class_init_dominance(&m, m.inst(store_on_escaped).expect("inst"))
        );
        assert!(!facts.inst_interrupts_class_init_dominance(
            &m,
            m.inst(inst_of(&m, strict_eq)).expect("inst")
        ));
        assert!(facts.inst_interrupts_class_init_dominance(
            &m,
            m.inst(inst_of(&m, loose_eq)).expect("inst")
        ));
    }

    #[test]
    fn closed_define_property_descs_single_use_vs_reused_post_call_data_and_cross_block() {
        let mut m = mk_module();
        let ctor_a = add_empty_fn(&mut m, "ClsA", FunctionKind::Constructor);
        let ctor_b = add_empty_fn(&mut m, "ClsB", FunctionKind::Constructor);
        let getter_1 = add_empty_fn(&mut m, "get_1", FunctionKind::Getter);
        let setter_1 = add_empty_fn(&mut m, "set_1", FunctionKind::Setter);
        let getter_shared = add_empty_fn(&mut m, "get_shared", FunctionKind::Getter);

        let driver = add_func_named(&mut m, "func_main_0");
        let cond = add_param(&mut m, driver, 0);
        let b0 = entry_of(&m, driver);
        let b1 = add_block(&mut m, driver);
        link(&mut m, b0, b1);

        let s_object = m.sym.intern("Object");
        let s_proto = m.sym.intern("prototype");
        let s_def_prop = m.sym.intern("defineProperty");
        let s_get = m.sym.intern("get");
        let s_set = m.sym.intern("set");
        let s_enum = m.sym.intern("enumerable");
        let s_cfg = m.sym.intern("configurable");
        let s_val = m.sym.intern("value");

        let obj_val = emit(
            &mut m,
            b0,
            Op::TryGetGlobal {
                name: s_object,
                default: None,
            },
        );
        let def_prop_fn = emit(
            &mut m,
            b0,
            Op::LoadProp {
                object: obj_val,
                name: s_def_prop,
            },
        );

        let empty_members = m.consts.push_array([]);
        let cls_a = emit(
            &mut m,
            b0,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_a,
                heritage: None,
                members: empty_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let proto_a = emit(
            &mut m,
            b0,
            Op::LoadProp {
                object: cls_a,
                name: s_proto,
            },
        );
        let cls_b = emit(
            &mut m,
            b0,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_b,
                heritage: None,
                members: empty_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let proto_b = emit(
            &mut m,
            b0,
            Op::LoadProp {
                object: cls_b,
                name: s_proto,
            },
        );

        let emit_def_prop = |m: &mut Module,
                             blk: BlockId,
                             target: ValueId,
                             prop_name: &str,
                             desc: ValueId|
         -> DefinePropertyCallSite {
            let psym = m.sym.intern(prop_name);
            let pcid = m.consts.push(Const::String(psym));
            let k_val = emit(m, blk, Op::LoadConst(pcid));
            let pos = m.block(blk).expect("blk").insts.len();
            let res = emit(
                m,
                blk,
                Op::Call {
                    callee: def_prop_fn,
                    this: Some(obj_val),
                    args: vec![target, k_val, desc],
                    kind: CallKind::Direct,
                },
            );
            DefinePropertyCallSite {
                call_iid: inst_of(m, res),
                func: driver,
                block: blk,
                pos,
                desc_root: desc,
            }
        };

        // 1. Positive single-use attribute-only `{ enumerable: true }`.
        let k_enum_cid = m.consts.push(Const::String(s_enum));
        let c_true = m.consts.push(Const::Bool(true));
        let attr_only_shape = m.consts.push_object([ObjectEntry::new(k_enum_cid, c_true)]);
        let desc_attr_only = emit(
            &mut m,
            b0,
            Op::AllocObject {
                shape: attr_only_shape,
            },
        );
        let site_attr_only = emit_def_prop(&mut m, b0, proto_a, "attrProp", desc_attr_only);

        // 2. Positive single-use `{ get: getter_1 }` + pre-call `d.set = setter_1; d.configurable = true`.
        let k_get_cid = m.consts.push(Const::String(s_get));
        let g1_mref = m.consts.push(Const::method_ref(getter_1));
        let get_lit_shape = m.consts.push_object([ObjectEntry::new(k_get_cid, g1_mref)]);
        let desc_acc = emit(
            &mut m,
            b0,
            Op::AllocObject {
                shape: get_lit_shape,
            },
        );
        let s1_clos = emit(
            &mut m,
            b0,
            Op::DefineFunc {
                body: setter_1,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let v_true = emit(&mut m, b0, Op::LoadConst(c_true));
        emit_void(
            &mut m,
            b0,
            Op::StoreProp {
                object: desc_acc,
                name: s_set,
                value: s1_clos,
            },
        );
        emit_void(
            &mut m,
            b0,
            Op::StoreProp {
                object: desc_acc,
                name: s_cfg,
                value: v_true,
            },
        );
        let desc_acc_mov = emit(&mut m, b0, Op::Mov { src: desc_acc });
        let site_acc = emit_def_prop(&mut m, b0, proto_a, "accProp", desc_acc_mov);

        // 3. Negative: reused descriptor across 2 `Object.defineProperty` calls.
        let gs_mref = m.consts.push(Const::method_ref(getter_shared));
        let shared_shape = m.consts.push_object([ObjectEntry::new(k_get_cid, gs_mref)]);
        let desc_reused = emit(
            &mut m,
            b0,
            Op::AllocObject {
                shape: shared_shape,
            },
        );
        let site_reused_1 = emit_def_prop(&mut m, b0, proto_a, "sharedA", desc_reused);
        let site_reused_2 = emit_def_prop(&mut m, b0, proto_b, "sharedB", desc_reused);

        // 4. Negative: post-call `d.value = 0` write on a single-use descriptor.
        let empty_shape = m.consts.push_object([]);
        let desc_post_write = emit(&mut m, b0, Op::AllocObject { shape: empty_shape });
        emit_void(
            &mut m,
            b0,
            Op::StoreProp {
                object: desc_post_write,
                name: s_get,
                value: s1_clos,
            },
        );
        let site_post_write = emit_def_prop(&mut m, b0, proto_a, "postMutated", desc_post_write);
        let c_zero = m.consts.push(Const::Int32(0));
        let v_zero = emit(&mut m, b0, Op::LoadConst(c_zero));
        emit_void(
            &mut m,
            b0,
            Op::StoreProp {
                object: desc_post_write,
                name: s_val,
                value: v_zero,
            },
        );

        // 5. Negative: `{ value: 0 }` data descriptor.
        let k_val_cid = m.consts.push(Const::String(s_val));
        let data_shape = m.consts.push_object([ObjectEntry::new(k_val_cid, c_zero)]);
        let desc_data = emit(&mut m, b0, Op::AllocObject { shape: data_shape });
        let site_data = emit_def_prop(&mut m, b0, proto_a, "dataProp", desc_data);

        // 6. Negative: cross-block `AllocObject` / write (`b0` -> `b1`).
        let desc_cross = emit(&mut m, b0, Op::AllocObject { shape: empty_shape });
        emit_void(
            &mut m,
            b0,
            Op::StoreProp {
                object: desc_cross,
                name: s_get,
                value: s1_clos,
            },
        );
        emit_void(&mut m, b0, Op::Branch { dest: b1 });

        let site_cross = emit_def_prop(&mut m, b1, proto_b, "crossProp", desc_cross);
        emit_void(&mut m, b1, Op::Return { value: Some(cond) });

        assert!(verify_module(&m).is_ok());

        let facts = ClosedClassInitFacts::build_with_carriers(&m, None, |_| false, |_| false);
        assert!(facts.object_builtin_unmutated());
        assert!(facts.object_proto_clean());

        let sites = [
            site_attr_only,
            site_acc,
            site_reused_1,
            site_reused_2,
            site_post_write,
            site_data,
            site_cross,
        ];
        let descs = ClosedDefinePropertyDescs::build(&m, &facts, &sites);

        // 1. `{ enumerable: true }` -> closed single-use `is_attr_only()`.
        let closed_attr = descs
            .closed_single_use_at(site_attr_only.call_iid)
            .expect("single-use `{ enumerable: true }` must be certified closed");
        assert!(closed_attr.is_attr_only());
        assert!(!closed_attr.is_empty());
        assert!(closed_attr.has_enumerable);
        assert_eq!(closed_attr.configurable, None);

        // 2. `{ get: getter_1 }` + pre-call `set` & `configurable` -> closed single-use accessor.
        let closed_acc = descs
            .closed_single_use_at(site_acc.call_iid)
            .expect("single-use pre-call accessor descriptor must be certified closed");
        assert!(!closed_acc.is_attr_only());
        assert_eq!(closed_acc.get, Some(ClosedDescRawVal::StaticConst(g1_mref)));
        assert_eq!(closed_acc.set, Some(ClosedDescRawVal::SsaVal(s1_clos)));
        assert_eq!(
            closed_acc.configurable,
            Some(ClosedDescRawVal::SsaVal(v_true))
        );
        assert!(!closed_acc.has_enumerable);
        assert!(descs.is_accessor_free_non_escaping(desc_acc));
        assert!(descs.is_accessor_free_non_escaping(desc_acc_mov));
        assert_eq!(descs.all_entries(desc_acc_mov).len(), 3);

        // 3. Reused descriptor -> `is_accessor_free_non_escaping == true`, `closed_single_use_at == None`.
        assert!(descs.is_accessor_free_non_escaping(desc_reused));
        assert_eq!(descs.closed_single_use_at(site_reused_1.call_iid), None);
        assert_eq!(descs.closed_single_use_at(site_reused_2.call_iid), None);
        assert_eq!(
            descs.all_entries(desc_reused),
            &[DescCandidateWrite {
                key: s_get,
                raw: ClosedDescRawVal::StaticConst(gs_mref),
            }]
        );

        // 4. Post-call `d.value = 0` -> rejected from `closed_single_use_at`, both writes harvested.
        assert_eq!(descs.closed_single_use_at(site_post_write.call_iid), None);
        assert_eq!(descs.all_entries(desc_post_write).len(), 2);

        // 5. `{ value: 0 }` -> rejected from `closed_single_use_at`, entry harvested.
        assert!(descs.is_accessor_free_non_escaping(desc_data));
        assert_eq!(descs.closed_single_use_at(site_data.call_iid), None);
        assert_eq!(
            descs.all_entries(desc_data),
            &[DescCandidateWrite {
                key: s_val,
                raw: ClosedDescRawVal::StaticConst(c_zero),
            }]
        );

        // 6. Cross-block write/alloc -> rejected from `closed_single_use_at`, entry harvested.
        assert!(descs.is_accessor_free_non_escaping(desc_cross));
        assert_eq!(descs.closed_single_use_at(site_cross.call_iid), None);
        assert_eq!(
            descs.all_entries(desc_cross),
            &[DescCandidateWrite {
                key: s_get,
                raw: ClosedDescRawVal::SsaVal(s1_clos),
            }]
        );
    }

    #[test]
    fn two_step_define_getter_setter_and_same_block_overwrites_work_without_seq_numbers() {
        let mut m = mk_module();
        let cls_ctor = add_empty_fn(&mut m, "TwoStepCls", FunctionKind::Constructor);
        let g_inline_stale = add_empty_fn(&mut m, "get_stale", FunctionKind::Getter);
        let g_x_fn = add_empty_fn(&mut m, "get_x", FunctionKind::Function);
        let s_x_fn = add_empty_fn(&mut m, "set_x", FunctionKind::Function);
        let g_rev = add_empty_fn(&mut m, "get_rev", FunctionKind::Getter);
        let plain_method = add_empty_fn(&mut m, "plain_m", FunctionKind::Function);

        let driver = add_func_named(&mut m, "func_main_0");
        let b = entry_of(&m, driver);

        let s_proto = m.sym.intern("prototype");
        let s_x = m.sym.intern("x");
        let s_to_data = m.sym.intern("toData");
        let s_to_acc = m.sym.intern("toAcc");

        // Inline getter on `toData` (which will be overwritten in-block by `StoreOwnPropName`).
        let k_to_data_cid = m.consts.push(Const::String(s_to_data));
        let stale_mref = m.consts.push(Const::method_ref(g_inline_stale));
        let c_aff = m.consts.push(Const::MethodAffiliate(0));
        let members = m.consts.push_array([k_to_data_cid, stale_mref, c_aff]);
        let cls_iid = InstId::new(m.insts.len() as u32);
        let cls_val = emit(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: cls_ctor,
                heritage: None,
                members,
                member_attrs: vec![MemberAttrs {
                    is_static: false,
                    kind: FunctionKind::Getter,
                }],
                count: 1,
            })),
        );
        let proto = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: cls_val,
                name: s_proto,
            },
        );
        let c_undef = m.consts.push(Const::Undefined);
        let undef_v = emit(&mut m, b, Op::LoadConst(c_undef));

        // 1. Two-step `DefineGetterSetterByValue` on `"x"` using `Op::DefineMethod` HomeObject
        //    closures (even when `FunctionData.kind == FunctionKind::Function`).
        let k_x_cid = m.consts.push(Const::String(s_x));
        let k_x_val = emit(&mut m, b, Op::LoadConst(k_x_cid));
        let gx_df = emit(
            &mut m,
            b,
            Op::DefineFunc {
                body: g_x_fn,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let gx_clos = emit(&mut m, b, Op::AllocClosure { func: gx_df });
        let gx_dm = emit(
            &mut m,
            b,
            Op::DefineMethod {
                object: proto,
                name: s_x,
                func: gx_clos,
                length: 0,
            },
        );
        let step1_iid = InstId::new(m.insts.len() as u32);
        let _ = emit(
            &mut m,
            b,
            Op::DefineGetterSetterByValue {
                obj: proto,
                key: k_x_val,
                getter: gx_dm,
                setter: undef_v,
                set_name: undef_v,
            },
        );

        let sx_df = emit(
            &mut m,
            b,
            Op::DefineFunc {
                body: s_x_fn,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let sx_clos = emit(&mut m, b, Op::AllocClosure { func: sx_df });
        let sx_dm = emit(
            &mut m,
            b,
            Op::DefineMethod {
                object: proto,
                name: s_x,
                func: sx_clos,
                length: 1,
            },
        );
        let step2_iid = InstId::new(m.insts.len() as u32);
        let _ = emit(
            &mut m,
            b,
            Op::DefineGetterSetterByValue {
                obj: proto,
                key: k_x_val,
                getter: undef_v,
                setter: sx_dm,
                set_name: undef_v,
            },
        );

        // 2. Same-defining-block `StoreOwnPropName` overwrites inline getter on `"toData"`.
        let pm_df = emit(
            &mut m,
            b,
            Op::DefineFunc {
                body: plain_method,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: proto,
                name: s_to_data,
                value: pm_df,
                kind: OwnStoreKind::OwnProp,
            },
        );

        // 3. Same-defining-block `StoreOwnPropName` on `"toAcc"` followed by uninterrupted
        //    `DefineGetterSetterByValue` stays sealed and clean.
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: proto,
                name: s_to_acc,
                value: pm_df,
                kind: OwnStoreKind::OwnProp,
            },
        );
        let k_to_acc_cid = m.consts.push(Const::String(s_to_acc));
        let k_to_acc_val = emit(&mut m, b, Op::LoadConst(k_to_acc_cid));
        let grev_df = emit(
            &mut m,
            b,
            Op::DefineFunc {
                body: g_rev,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let to_acc_iid = InstId::new(m.insts.len() as u32);
        let _ = emit(
            &mut m,
            b,
            Op::DefineGetterSetterByValue {
                obj: proto,
                key: k_to_acc_val,
                getter: grev_df,
                setter: undef_v,
                set_name: undef_v,
            },
        );

        emit_void(&mut m, b, Op::Return { value: None });
        assert!(verify_module(&m).is_ok());

        let links = ModuleLinkTable::build(&m);
        let lex_env = StaticLexEnvIndex::build(&m, &links);
        let model = ReactiveModelIndex::from_es_accessors_only(&m, &links, &lex_env);

        // 1. Two-step getter + setter pair on `"x"`: both attach instructions are sealed,
        //    combined into `(Some(g_x), Some(s_x))`, and `may_override_inst_member` is false.
        assert!(model.is_sealed_accessor_attach(step1_iid));
        assert!(model.is_sealed_accessor_attach(step2_iid));
        assert_eq!(
            model.non_bridge_accessor_on(cls_iid, false, s_x),
            Some(AccessorPair {
                getter: Some(g_x_fn),
                setter: Some(s_x_fn),
            })
        );
        assert!(model.has_definite_own_non_bridge_inst_member(cls_iid, s_x));
        assert!(!model.may_override_inst_member(cls_iid, s_x));

        // 2. `"toData"` inline getter was overwritten by `StoreOwnPropName`.
        assert_eq!(
            model.non_bridge_accessor_on(cls_iid, false, s_to_data),
            None
        );
        assert!(model.has_definite_own_non_bridge_inst_member(cls_iid, s_to_data));
        assert!(!model.may_override_inst_member(cls_iid, s_to_data));

        // 3. `"toAcc"` `StoreOwnPropName` was overwritten by `DefineGetterSetterByValue`,
        //    which remains sealed with zero spurious `may_override_inst_member`.
        assert!(model.is_sealed_accessor_attach(to_acc_iid));
        assert_eq!(
            model.non_bridge_accessor_on(cls_iid, false, s_to_acc),
            Some(AccessorPair {
                getter: Some(g_rev),
                setter: None,
            })
        );
        assert!(model.has_definite_own_non_bridge_inst_member(cls_iid, s_to_acc));
        assert!(!model.may_override_inst_member(cls_iid, s_to_acc));
    }

    #[test]
    fn object_proto_constructor_and_get_prototype_of_mutations_clear_object_proto_clean() {
        enum ProtoBypassKind {
            CleanQueryControl,
            ObjectProtoConstructor,
            PlainObjConstructor,
            ObjectGetPrototypeOf,
        }

        for kind in [
            ProtoBypassKind::CleanQueryControl,
            ProtoBypassKind::ObjectProtoConstructor,
            ProtoBypassKind::PlainObjConstructor,
            ProtoBypassKind::ObjectGetPrototypeOf,
        ] {
            let mut m = mk_module();
            let ctor_fn = add_empty_fn(&mut m, "Cls", FunctionKind::Constructor);
            let evil_getter = add_empty_fn(&mut m, "evil_get", FunctionKind::Getter);
            let driver = add_func_named(&mut m, "func_main_0");
            let b = entry_of(&m, driver);

            let s_object = m.sym.intern("Object");
            let s_proto = m.sym.intern("prototype");
            let s_ctor = m.sym.intern("constructor");
            let s_gpo = m.sym.intern("getPrototypeOf");
            let s_has_own = m.sym.intern("hasOwnProperty");
            let s_def_prop = m.sym.intern("defineProperty");
            let s_get = m.sym.intern("get");
            let s_enum = m.sym.intern("enumerable");
            let s_p = m.sym.intern("p");

            let obj_g = emit(
                &mut m,
                b,
                Op::TryGetGlobal {
                    name: s_object,
                    default: None,
                },
            );
            let empty_shape = m.consts.push_object([]);
            let evil_clos = emit(
                &mut m,
                b,
                Op::DefineFunc {
                    body: evil_getter,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
            );

            match kind {
                ProtoBypassKind::CleanQueryControl => {
                    // Safe read: `Object.prototype.hasOwnProperty` (pure query method).
                    let obj_proto = emit(
                        &mut m,
                        b,
                        Op::LoadProp {
                            object: obj_g,
                            name: s_proto,
                        },
                    );
                    let has_own_fn = emit(
                        &mut m,
                        b,
                        Op::LoadProp {
                            object: obj_proto,
                            name: s_has_own,
                        },
                    );
                    let p_cid = m.consts.push(Const::String(s_p));
                    let p_val = emit(&mut m, b, Op::LoadConst(p_cid));
                    let _ = emit(
                        &mut m,
                        b,
                        Op::Call {
                            callee: has_own_fn,
                            this: Some(obj_proto),
                            args: vec![p_val],
                            kind: CallKind::Direct,
                        },
                    );
                }
                ProtoBypassKind::ObjectProtoConstructor => {
                    // `Object.prototype.constructor.prototype.get = evil`
                    let obj_proto = emit(
                        &mut m,
                        b,
                        Op::LoadProp {
                            object: obj_g,
                            name: s_proto,
                        },
                    );
                    let ctor_val = emit(
                        &mut m,
                        b,
                        Op::LoadProp {
                            object: obj_proto,
                            name: s_ctor,
                        },
                    );
                    let proto2 = emit(
                        &mut m,
                        b,
                        Op::LoadProp {
                            object: ctor_val,
                            name: s_proto,
                        },
                    );
                    emit_void(
                        &mut m,
                        b,
                        Op::StoreProp {
                            object: proto2,
                            name: s_get,
                            value: evil_clos,
                        },
                    );
                }
                ProtoBypassKind::PlainObjConstructor => {
                    // `({}).constructor.prototype.get = evil`
                    let plain = emit(&mut m, b, Op::AllocObject { shape: empty_shape });
                    let ctor_val = emit(
                        &mut m,
                        b,
                        Op::LoadProp {
                            object: plain,
                            name: s_ctor,
                        },
                    );
                    let proto2 = emit(
                        &mut m,
                        b,
                        Op::LoadProp {
                            object: ctor_val,
                            name: s_proto,
                        },
                    );
                    emit_void(
                        &mut m,
                        b,
                        Op::StoreProp {
                            object: proto2,
                            name: s_get,
                            value: evil_clos,
                        },
                    );
                }
                ProtoBypassKind::ObjectGetPrototypeOf => {
                    // `Object.getPrototypeOf({}).get = evil`
                    let plain = emit(&mut m, b, Op::AllocObject { shape: empty_shape });
                    let gpo_fn = emit(
                        &mut m,
                        b,
                        Op::LoadProp {
                            object: obj_g,
                            name: s_gpo,
                        },
                    );
                    let proto2 = emit(
                        &mut m,
                        b,
                        Op::Call {
                            callee: gpo_fn,
                            this: Some(obj_g),
                            args: vec![plain],
                            kind: CallKind::Direct,
                        },
                    );
                    emit_void(
                        &mut m,
                        b,
                        Op::StoreProp {
                            object: proto2,
                            name: s_get,
                            value: evil_clos,
                        },
                    );
                }
            }

            let empty_members = m.consts.push_array([]);
            let cls_val = emit(
                &mut m,
                b,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: ctor_fn,
                    heritage: None,
                    members: empty_members,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let cls_proto = emit(
                &mut m,
                b,
                Op::LoadProp {
                    object: cls_val,
                    name: s_proto,
                },
            );
            let k_enum_cid = m.consts.push(Const::String(s_enum));
            let c_true = m.consts.push(Const::Bool(true));
            let desc_shape = m.consts.push_object([ObjectEntry::new(k_enum_cid, c_true)]);
            let desc = emit(&mut m, b, Op::AllocObject { shape: desc_shape });
            let p_cid = m.consts.push(Const::String(s_p));
            let p_key = emit(&mut m, b, Op::LoadConst(p_cid));
            let def_prop_fn = emit(
                &mut m,
                b,
                Op::LoadProp {
                    object: obj_g,
                    name: s_def_prop,
                },
            );
            let call_pos = m.block(b).expect("blk").insts.len();
            let call_res = emit(
                &mut m,
                b,
                Op::Call {
                    callee: def_prop_fn,
                    this: Some(obj_g),
                    args: vec![cls_proto, p_key, desc],
                    kind: CallKind::Direct,
                },
            );
            let call_iid = inst_of(&m, call_res);
            emit_void(&mut m, b, Op::Return { value: None });
            assert!(verify_module(&m).is_ok());

            let facts = ClosedClassInitFacts::build_with_carriers(&m, None, |_| false, |_| false);
            let descs = ClosedDefinePropertyDescs::build(
                &m,
                &facts,
                &[DefinePropertyCallSite {
                    call_iid,
                    func: driver,
                    block: b,
                    pos: call_pos,
                    desc_root: desc,
                }],
            );
            assert!(facts.object_builtin_unmutated());
            match kind {
                ProtoBypassKind::CleanQueryControl => {
                    assert!(facts.object_proto_clean());
                    assert!(descs.closed_single_use_at(call_iid).is_some());
                }
                ProtoBypassKind::ObjectProtoConstructor => {
                    assert!(!facts.object_proto_clean());
                    assert_eq!(descs.closed_single_use_at(call_iid), None);
                    assert!(!descs.is_accessor_free_non_escaping(desc));
                }
                ProtoBypassKind::PlainObjConstructor | ProtoBypassKind::ObjectGetPrototypeOf => {
                    assert!(!facts.object_proto_clean());
                    assert_eq!(descs.closed_single_use_at(call_iid), None);
                    assert!(descs.is_accessor_free_non_escaping(desc));
                }
            }
        }
    }

    #[test]
    fn pre_write_and_cross_func_lex_reads_do_not_certify_must_facts_while_dominated_same_block_does()
     {
        let mut m = mk_module();
        let ctor_fn = add_empty_fn(&mut m, "LexCls", FunctionKind::Constructor);
        let getter_fn = add_empty_fn(&mut m, "lex_get", FunctionKind::Getter);
        let helper_fn = add_func_named(&mut m, "cross_func_writer");
        let driver = add_func_named(&mut m, "func_main_0");
        let b = entry_of(&m, driver);
        let bh = entry_of(&m, helper_fn);

        let s_object = m.sym.intern("Object");
        let s_proto = m.sym.intern("prototype");
        let s_def_prop = m.sym.intern("defineProperty");
        let s_enum = m.sym.intern("enumerable");
        let s_get = m.sym.intern("get");
        let s_foo = m.sym.intern("foo");
        let s_p1 = m.sym.intern("pEarly");
        let s_p2 = m.sym.intern("pDom");
        let s_p3 = m.sym.intern("pCross");

        // Slot 0: pre-write `GetLexVar` BEFORE `PutLexVar` (even with `AllocObject` earlier!).
        // Slot 1: dominated same-block `PutLexVar` BEFORE `GetLexVar`.
        // Slot 2: cross-function `GetLexVar` + `d_cross.foo = 1` in `helper_fn`.
        let _ = emit(
            &mut m,
            b,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 3,
                kind: LexEnvKind::Plain,
            },
        );
        let _helper_clos = emit(
            &mut m,
            b,
            Op::DefineFunc {
                body: helper_fn,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );

        let obj_g = emit(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: s_object,
                default: None,
            },
        );
        let def_prop_fn = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: obj_g,
                name: s_def_prop,
            },
        );
        let empty_members = m.consts.push_array([]);
        let cls_val = emit(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_fn,
                heritage: None,
                members: empty_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let cls_proto = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: cls_val,
                name: s_proto,
            },
        );

        let k_enum_cid = m.consts.push(Const::String(s_enum));
        let c_true = m.consts.push(Const::Bool(true));
        let enum_shape = m.consts.push_object([ObjectEntry::new(k_enum_cid, c_true)]);
        let empty_shape = m.consts.push_object([]);

        // 1. Slot 0: `real_early` is allocated BEFORE `early_lex = GetLexVar(slot 0)` and
        //    `Object.defineProperty(cls_proto, "pEarly", early_lex)`, while `PutLexVar(slot 0, real_early)`
        //    happens AFTER the call!
        let real_early = emit(&mut m, b, Op::AllocObject { shape: enum_shape });
        let early_lex = emit(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let c_p1 = m.consts.push(Const::String(s_p1));
        let k_p1 = emit(&mut m, b, Op::LoadConst(c_p1));
        let early_call_pos = m.block(b).expect("blk").insts.len();
        let early_call_res = emit(
            &mut m,
            b,
            Op::Call {
                callee: def_prop_fn,
                this: Some(obj_g),
                args: vec![cls_proto, k_p1, early_lex],
                kind: CallKind::Direct,
            },
        );
        let early_call_iid = inst_of(&m, early_call_res);
        emit_void(
            &mut m,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: real_early,
                kind: LexEnvKind::Plain,
            },
        );

        // 2. Slot 1: `real_dom` is stored via `PutLexVar(slot 1, real_dom)` BEFORE `dom_lex = GetLexVar(slot 1)`.
        let real_dom = emit(&mut m, b, Op::AllocObject { shape: empty_shape });
        emit_void(
            &mut m,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                value: real_dom,
                kind: LexEnvKind::Plain,
            },
        );
        let dom_lex = emit(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let g_clos = emit(
            &mut m,
            b,
            Op::DefineFunc {
                body: getter_fn,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let dom_store_iid = emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: dom_lex,
                name: s_get,
                value: g_clos,
            },
        );
        let c_p2 = m.consts.push(Const::String(s_p2));
        let k_p2 = emit(&mut m, b, Op::LoadConst(c_p2));
        let dom_call_pos = m.block(b).expect("blk").insts.len();
        let dom_call_res = emit(
            &mut m,
            b,
            Op::Call {
                callee: def_prop_fn,
                this: Some(obj_g),
                args: vec![cls_proto, k_p2, dom_lex],
                kind: CallKind::Direct,
            },
        );
        let dom_call_iid = inst_of(&m, dom_call_res);

        // 3. Slot 2: `real_cross` stored in `driver`, read in `helper_fn` via `GetLexVar(slot 2)`.
        let real_cross = emit(&mut m, b, Op::AllocObject { shape: empty_shape });
        emit_void(
            &mut m,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 2,
                value: real_cross,
                kind: LexEnvKind::Plain,
            },
        );
        let c_p3 = m.consts.push(Const::String(s_p3));
        let k_p3 = emit(&mut m, b, Op::LoadConst(c_p3));
        let cross_call_pos = m.block(b).expect("blk").insts.len();
        let cross_call_res = emit(
            &mut m,
            b,
            Op::Call {
                callee: def_prop_fn,
                this: Some(obj_g),
                args: vec![cls_proto, k_p3, real_cross],
                kind: CallKind::Direct,
            },
        );
        let cross_call_iid = inst_of(&m, cross_call_res);
        emit_void(&mut m, b, Op::Return { value: None });

        // Populate `helper_fn`: `d_cross = GetLexVar(slot 2); d_cross.foo = 1;`
        let d_cross = emit(
            &mut m,
            bh,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 2,
                kind: LexEnvKind::Plain,
            },
        );
        let c_one = m.consts.push(Const::Int32(1));
        let v_one = emit(&mut m, bh, Op::LoadConst(c_one));
        let cross_store_iid = emit_void(
            &mut m,
            bh,
            Op::StoreProp {
                object: d_cross,
                name: s_foo,
                value: v_one,
            },
        );
        emit_void(&mut m, bh, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());

        let links = ModuleLinkTable::build(&m);
        let lex_env = StaticLexEnvIndex::build(&m, &links);
        assert_eq!(lex_env.env_ids_at(inst_of(&m, d_cross)).len(), 1);

        let facts = ClosedClassInitFacts::build_with_carriers(
            &m,
            Some((&links, &lex_env)),
            |_| false,
            |_| false,
        );
        assert!(facts.object_builtin_unmutated());
        assert!(facts.object_proto_clean());

        // MAY peeling resolves all 3 lexical reads, while MUST (`is_clean_single_alloc_obj`)
        // holds ONLY for dominated same-block `dom_lex` (never pre-write `early_lex` or cross-func `d_cross`).
        assert_eq!(facts.peel_with_single_lex(early_lex), real_early);
        assert_eq!(facts.peel_with_single_lex(dom_lex), real_dom);
        assert_eq!(facts.peel_with_single_lex(d_cross), real_cross);
        assert!(!facts.is_clean_single_alloc_obj(early_lex));
        assert!(facts.is_clean_single_alloc_obj(dom_lex));
        assert!(!facts.is_clean_single_alloc_obj(d_cross));

        assert!(
            !facts.inst_interrupts_class_init_dominance(&m, m.inst(dom_store_iid).expect("inst")),
            "dominated same-block `dom_lex.get = fn` must preserve class-init dominance"
        );
        assert!(
            facts.inst_interrupts_class_init_dominance(&m, m.inst(cross_store_iid).expect("inst")),
            "cross-function `d_cross.foo = 1` may throw on uninitialized `undefined` and MUST interrupt dominance"
        );

        let descs = ClosedDefinePropertyDescs::build(
            &m,
            &facts,
            &[
                DefinePropertyCallSite {
                    call_iid: early_call_iid,
                    func: driver,
                    block: b,
                    pos: early_call_pos,
                    desc_root: early_lex,
                },
                DefinePropertyCallSite {
                    call_iid: dom_call_iid,
                    func: driver,
                    block: b,
                    pos: dom_call_pos,
                    desc_root: dom_lex,
                },
                DefinePropertyCallSite {
                    call_iid: cross_call_iid,
                    func: driver,
                    block: b,
                    pos: cross_call_pos,
                    desc_root: real_cross,
                },
            ],
        );

        // 1. Pre-write `early_lex` still harvests `enumerable: true` into `all_entries` and
        //    is non-escaping, but MUST NOT be certified in `closed_single_use_at`.
        assert_eq!(descs.closed_single_use_at(early_call_iid), None);
        assert!(descs.is_accessor_free_non_escaping(early_lex));
        assert_eq!(
            descs.all_entries(early_lex),
            &[DescCandidateWrite {
                key: s_enum,
                raw: ClosedDescRawVal::StaticConst(c_true),
            }]
        );

        // 2. Dominated same-block `dom_lex` IS certified in `closed_single_use_at`.
        let closed_dom = descs
            .closed_single_use_at(dom_call_iid)
            .expect("dominated same-block lexical descriptor must be certified closed");
        assert_eq!(closed_dom.get, Some(ClosedDescRawVal::SsaVal(g_clos)));

        // 3. `real_cross` with cross-function write is rejected from `closed_single_use_at`
        //    while harvesting `foo: 1` into `all_entries`.
        assert_eq!(descs.closed_single_use_at(cross_call_iid), None);
        assert_eq!(descs.all_entries(real_cross).len(), 1);
    }

    #[test]
    fn unrelated_define_property_on_unknown_target_clears_proto_clean_without_clearing_accessor_free_non_escaping()
     {
        let mut m = mk_module();
        let ctor_fn = add_empty_fn(&mut m, "ExportedCls", FunctionKind::Constructor);
        let getter_fn = add_empty_fn(&mut m, "get_prop", FunctionKind::Getter);
        let driver = add_func_named(&mut m, "func_main_0");
        let exports_param = add_param(&mut m, driver, 0);
        let b = entry_of(&m, driver);

        let s_object = m.sym.intern("Object");
        let s_proto = m.sym.intern("prototype");
        let s_def_prop = m.sym.intern("defineProperty");
        let s_es_mod = m.sym.intern("__esModule");
        let s_val = m.sym.intern("value");
        let s_get = m.sym.intern("get");
        let s_p = m.sym.intern("p");

        let obj_g = emit(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: s_object,
                default: None,
            },
        );
        let def_prop_fn = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: obj_g,
                name: s_def_prop,
            },
        );

        // `Object.defineProperty(exports_param, "__esModule", { value: true })`
        let k_val_cid = m.consts.push(Const::String(s_val));
        let c_true = m.consts.push(Const::Bool(true));
        let esm_desc_shape = m.consts.push_object([ObjectEntry::new(k_val_cid, c_true)]);
        let esm_desc = emit(
            &mut m,
            b,
            Op::AllocObject {
                shape: esm_desc_shape,
            },
        );
        let c_esm = m.consts.push(Const::String(s_es_mod));
        let k_esm = emit(&mut m, b, Op::LoadConst(c_esm));
        let esm_pos = m.block(b).expect("blk").insts.len();
        let esm_res = emit(
            &mut m,
            b,
            Op::Call {
                callee: def_prop_fn,
                this: Some(obj_g),
                args: vec![exports_param, k_esm, esm_desc],
                kind: CallKind::Direct,
            },
        );
        let esm_call_iid = inst_of(&m, esm_res);

        // `Object.defineProperty(ExportedCls.prototype, "p", { get: getter_fn })`
        let empty_members = m.consts.push_array([]);
        let cls_val = emit(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_fn,
                heritage: None,
                members: empty_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let cls_proto = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: cls_val,
                name: s_proto,
            },
        );
        let empty_shape = m.consts.push_object([]);
        let cls_desc = emit(&mut m, b, Op::AllocObject { shape: empty_shape });
        let g_clos = emit(
            &mut m,
            b,
            Op::DefineFunc {
                body: getter_fn,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: cls_desc,
                name: s_get,
                value: g_clos,
            },
        );
        let c_p = m.consts.push(Const::String(s_p));
        let k_p = emit(&mut m, b, Op::LoadConst(c_p));
        let cls_pos = m.block(b).expect("blk").insts.len();
        let cls_res = emit(
            &mut m,
            b,
            Op::Call {
                callee: def_prop_fn,
                this: Some(obj_g),
                args: vec![cls_proto, k_p, cls_desc],
                kind: CallKind::Direct,
            },
        );
        let cls_call_iid = inst_of(&m, cls_res);
        emit_void(&mut m, b, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());

        let facts = ClosedClassInitFacts::build_with_carriers(&m, None, |_| false, |_| false);
        assert!(facts.object_builtin_unmutated());
        assert!(!facts.object_proto_clean());

        let descs = ClosedDefinePropertyDescs::build(
            &m,
            &facts,
            &[
                DefinePropertyCallSite {
                    call_iid: esm_call_iid,
                    func: driver,
                    block: b,
                    pos: esm_pos,
                    desc_root: esm_desc,
                },
                DefinePropertyCallSite {
                    call_iid: cls_call_iid,
                    func: driver,
                    block: b,
                    pos: cls_pos,
                    desc_root: cls_desc,
                },
            ],
        );

        assert!(descs.is_accessor_free_non_escaping(esm_desc));
        assert!(descs.is_accessor_free_non_escaping(cls_desc));
        assert_eq!(descs.closed_single_use_at(esm_call_iid), None);
        assert_eq!(descs.closed_single_use_at(cls_call_iid), None);
    }

    #[test]
    fn throwing_try_get_global_and_hole_guards_interrupt_dominance_and_non_dominating_static_accessor_unseals()
     {
        let mut m = mk_module();
        let ctor_fn = add_empty_fn(&mut m, "StatCls", FunctionKind::Constructor);
        let stat_g1 = add_empty_fn(&mut m, "stat_g1", FunctionKind::Getter);
        let stat_g2 = add_empty_fn(&mut m, "stat_g2", FunctionKind::Getter);
        let driver = add_func_named(&mut m, "func_main_0");
        let b = entry_of(&m, driver);

        let _ = emit(
            &mut m,
            b,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 2,
                kind: LexEnvKind::Plain,
            },
        );

        let s_object = m.sym.intern("Object");
        let s_undecl = m.sym.intern("undeclaredGlobal");
        let s_cls_name = m.sym.intern("StatCls");
        let s_uninit = m.sym.intern("uninitVar");
        let s_stat = m.sym.intern("statProp");

        let try_obj = emit(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: s_object,
                default: None,
            },
        );

        let empty_members = m.consts.push_array([]);
        let cls_iid = InstId::new(m.insts.len() as u32);
        let cls_val = emit(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_fn,
                heritage: None,
                members: empty_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        emit_void(
            &mut m,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: cls_val,
                kind: LexEnvKind::Plain,
            },
        );
        let dom_cls_lex = emit(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let c_cls_name = m.consts.push(Const::String(s_cls_name));
        let v_cls_name = emit(&mut m, b, Op::LoadConst(c_cls_name));
        let safe_hole_guard = emit_void(
            &mut m,
            b,
            Op::ThrowUndefinedIfHole {
                name: v_cls_name,
                value: dom_cls_lex,
            },
        );
        let c_seven = m.consts.push(Const::Int32(7));
        let v_seven = emit(&mut m, b, Op::LoadConst(c_seven));
        let safe_const_hole_guard = emit_void(
            &mut m,
            b,
            Op::ThrowUndefinedIfHoleWithName {
                name: s_cls_name,
                value: v_seven,
            },
        );

        // Dominating static `DefineGetterSetterByValue(StatCls, "statProp", stat_g1, undefined)`.
        let c_stat = m.consts.push(Const::String(s_stat));
        let k_stat = emit(&mut m, b, Op::LoadConst(c_stat));
        let c_undef = m.consts.push(Const::Undefined);
        let v_undef = emit(&mut m, b, Op::LoadConst(c_undef));
        let g1_clos = emit(
            &mut m,
            b,
            Op::DefineFunc {
                body: stat_g1,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let stat_att1_iid = InstId::new(m.insts.len() as u32);
        let _ = emit(
            &mut m,
            b,
            Op::DefineGetterSetterByValue {
                obj: cls_val,
                key: k_stat,
                getter: g1_clos,
                setter: v_undef,
                set_name: v_undef,
            },
        );

        // Throwing hazards that MUST interrupt dominance:
        let uninit_lex = emit(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let bad_uninit_guard = emit_void(
            &mut m,
            b,
            Op::ThrowUndefinedIfHoleWithName {
                name: s_uninit,
                value: uninit_lex,
            },
        );
        let c_hole = m.consts.push(Const::Hole);
        let v_hole = emit(&mut m, b, Op::LoadConst(c_hole));
        let bad_hole_const_guard = emit_void(
            &mut m,
            b,
            Op::ThrowUndefinedIfHole {
                name: v_cls_name,
                value: v_hole,
            },
        );
        let try_undecl = emit(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: s_undecl,
                default: None,
            },
        );

        // Non-dominating static `DefineGetterSetterByValue(StatCls, "statProp", stat_g2, undefined)`
        // after throwing instructions: must NOT be marked sealed, and must UNSEAL `stat_att1_iid`!
        let g2_clos = emit(
            &mut m,
            b,
            Op::DefineFunc {
                body: stat_g2,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let stat_att2_iid = InstId::new(m.insts.len() as u32);
        let _ = emit(
            &mut m,
            b,
            Op::DefineGetterSetterByValue {
                obj: cls_val,
                key: k_stat,
                getter: g2_clos,
                setter: v_undef,
                set_name: v_undef,
            },
        );

        emit_void(&mut m, b, Op::Return { value: None });
        assert!(verify_module(&m).is_ok());

        let links = ModuleLinkTable::build(&m);
        let lex_env = StaticLexEnvIndex::build(&m, &links);
        let facts = ClosedClassInitFacts::build_with_carriers(
            &m,
            Some((&links, &lex_env)),
            |_| false,
            |_| false,
        );
        assert!(facts.object_builtin_unmutated());

        assert!(
            !facts.inst_interrupts_class_init_dominance(
                &m,
                m.inst(inst_of(&m, try_obj)).expect("inst")
            ),
            "`TryGetGlobal(\"Object\")` under unmutated `Object` must not interrupt dominance"
        );
        assert!(
            !facts.inst_interrupts_class_init_dominance(&m, m.inst(safe_hole_guard).expect("inst")),
            "`ThrowUndefinedIfHole` on dominated same-block `DefineClass` lex slot must not interrupt dominance"
        );
        assert!(!facts.inst_interrupts_class_init_dominance(
            &m,
            m.inst(safe_const_hole_guard).expect("inst")
        ));

        assert!(
            facts.inst_interrupts_class_init_dominance(
                &m,
                m.inst(inst_of(&m, try_undecl)).expect("inst")
            ),
            "`TryGetGlobal(\"undeclaredGlobal\")` may throw ReferenceError and MUST interrupt dominance"
        );
        // When a platform model explicitly certifies a native engine global class
        // (e.g. unshadowed `ViewPU`) via `is_definite_class_val`, `TryGetGlobal` enters
        // `definite_class_vals` and preserves straight-line class-init dominance.
        let certified_global_facts = ClosedClassInitFacts::build_with_carriers(
            &m,
            Some((&links, &lex_env)),
            |v| v == try_undecl,
            |_| false,
        );
        assert!(certified_global_facts.is_definite_class_val(try_undecl));
        assert!(
            !certified_global_facts.inst_interrupts_class_init_dominance(
                &m,
                m.inst(inst_of(&m, try_undecl)).expect("inst")
            )
        );
        assert!(
            facts.inst_interrupts_class_init_dominance(&m, m.inst(bad_uninit_guard).expect("inst")),
            "`ThrowUndefinedIfHoleWithName` on uninitialized lex slot MUST interrupt dominance"
        );
        assert!(
            facts.inst_interrupts_class_init_dominance(
                &m,
                m.inst(bad_hole_const_guard).expect("inst")
            ),
            "`ThrowUndefinedIfHole` on `Const::Hole` MUST interrupt dominance"
        );

        let model = ReactiveModelIndex::from_es_accessors_only(&m, &links, &lex_env);
        assert!(
            !model.is_sealed_accessor_attach(stat_att1_iid),
            "non-dominating static DefineGetterSetterByValue must unseal prior static accessor"
        );
        assert!(
            !model.is_sealed_accessor_attach(stat_att2_iid),
            "non-dominating static DefineGetterSetterByValue must not be marked sealed"
        );
        let (gs, ss) = model.non_bridge_multi_accessors_on(cls_iid, true, s_stat);
        assert_eq!(gs, &[stat_g1, stat_g2]);
        assert!(ss.is_empty());
    }

    #[test]
    fn tslib_extends_and_esmodule_keep_inherited_proto_entries_empty_without_scanning_unrelated_params()
     {
        let mut m = mk_module();
        let ctor_fn = add_empty_fn(&mut m, "CleanBundleCls", FunctionKind::Constructor);
        let real_getter = add_empty_fn(&mut m, "real_get", FunctionKind::Getter);
        let unrelated_fn = add_empty_fn(&mut m, "unrelated_param_get", FunctionKind::Function);

        // `tslib.__extends(d, b)` calling `Object.setPrototypeOf(param_d, param_b)`
        let tslib_extends = add_func_named(&mut m, "__extends");
        let param_d = add_param(&mut m, tslib_extends, 0);
        let param_b = add_param(&mut m, tslib_extends, 1);
        let b_ext = entry_of(&m, tslib_extends);

        let s_object = m.sym.intern("Object");
        let s_set_proto = m.sym.intern("setPrototypeOf");
        let s_def_prop = m.sym.intern("defineProperty");
        let s_proto = m.sym.intern("prototype");
        let s_es_mod = m.sym.intern("__esModule");
        let s_val = m.sym.intern("value");
        let s_get = m.sym.intern("get");
        let s_p = m.sym.intern("p");

        let obj_ext = emit(
            &mut m,
            b_ext,
            Op::TryGetGlobal {
                name: s_object,
                default: None,
            },
        );
        let set_proto_fn = emit(
            &mut m,
            b_ext,
            Op::LoadProp {
                object: obj_ext,
                name: s_set_proto,
            },
        );
        let _ = emit(
            &mut m,
            b_ext,
            Op::Call {
                callee: set_proto_fn,
                this: Some(obj_ext),
                args: vec![param_d, param_b],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_ext, Op::Return { value: None });

        // Main bundle entry: `Object.defineProperty(param_exports, "__esModule", { value: true })`
        // + `param_other.get = unrelated_fn` + `Object.defineProperty(Cls.prototype, "p", { get: real_getter })`.
        let driver = add_func_named(&mut m, "func_main_0");
        let param_exports = add_param(&mut m, driver, 0);
        let param_other = add_param(&mut m, driver, 1);
        let b = entry_of(&m, driver);

        let obj_g = emit(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: s_object,
                default: None,
            },
        );
        let def_prop_fn = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: obj_g,
                name: s_def_prop,
            },
        );

        let k_val_cid = m.consts.push(Const::String(s_val));
        let c_true = m.consts.push(Const::Bool(true));
        let esm_shape = m.consts.push_object([ObjectEntry::new(k_val_cid, c_true)]);
        let esm_desc = emit(&mut m, b, Op::AllocObject { shape: esm_shape });
        let c_esm = m.consts.push(Const::String(s_es_mod));
        let k_esm = emit(&mut m, b, Op::LoadConst(c_esm));
        let esm_pos = m.block(b).expect("blk").insts.len();
        let esm_res = emit(
            &mut m,
            b,
            Op::Call {
                callee: def_prop_fn,
                this: Some(obj_g),
                args: vec![param_exports, k_esm, esm_desc],
                kind: CallKind::Direct,
            },
        );
        let esm_call_iid = inst_of(&m, esm_res);

        // Unrelated `param_other.get = unrelated_fn` MUST NOT be harvested because
        // `Object.prototype` never escaped (`object_proto_escaped == false`)!
        let unrelated_clos = emit(
            &mut m,
            b,
            Op::DefineFunc {
                body: unrelated_fn,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: param_other,
                name: s_get,
                value: unrelated_clos,
            },
        );

        let empty_members = m.consts.push_array([]);
        let cls_val = emit(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_fn,
                heritage: None,
                members: empty_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let cls_proto = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: cls_val,
                name: s_proto,
            },
        );
        let empty_shape = m.consts.push_object([]);
        let cls_desc = emit(&mut m, b, Op::AllocObject { shape: empty_shape });
        let real_clos = emit(
            &mut m,
            b,
            Op::DefineFunc {
                body: real_getter,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: cls_desc,
                name: s_get,
                value: real_clos,
            },
        );
        let c_p = m.consts.push(Const::String(s_p));
        let k_p = emit(&mut m, b, Op::LoadConst(c_p));
        let cls_pos = m.block(b).expect("blk").insts.len();
        let cls_res = emit(
            &mut m,
            b,
            Op::Call {
                callee: def_prop_fn,
                this: Some(obj_g),
                args: vec![cls_proto, k_p, cls_desc],
                kind: CallKind::Direct,
            },
        );
        let cls_call_iid = inst_of(&m, cls_res);
        emit_void(&mut m, b, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());

        let facts = ClosedClassInitFacts::build_with_carriers(&m, None, |_| false, |_| false);
        assert!(facts.object_builtin_unmutated());
        assert!(!facts.object_proto_clean());

        let descs = ClosedDefinePropertyDescs::build(
            &m,
            &facts,
            &[
                DefinePropertyCallSite {
                    call_iid: esm_call_iid,
                    func: driver,
                    block: b,
                    pos: esm_pos,
                    desc_root: esm_desc,
                },
                DefinePropertyCallSite {
                    call_iid: cls_call_iid,
                    func: driver,
                    block: b,
                    pos: cls_pos,
                    desc_root: cls_desc,
                },
            ],
        );

        assert!(
            descs.inherited_proto_entries().is_empty(),
            "non-escaped Object.prototype must not harvest unrelated param.get writes: {:?}",
            descs.inherited_proto_entries()
        );
        assert!(!descs.proto_has_desc_key_accessor());
        assert!(descs.is_accessor_free_non_escaping(cls_desc));
    }

    #[test]
    fn inherited_proto_entries_harvest_ctor_proto_escaped_object_proto_custom_create_and_proto_accessors()
     {
        enum InheritedCase {
            CtorProtoDirectWrite,
            EscapedObjectProtoParamWrite,
            ObjectCreateCustomProto,
            ObjectProtoDescKeyGetter,
        }

        for case in [
            InheritedCase::CtorProtoDirectWrite,
            InheritedCase::EscapedObjectProtoParamWrite,
            InheritedCase::ObjectCreateCustomProto,
            InheritedCase::ObjectProtoDescKeyGetter,
        ] {
            let mut m = mk_module();
            let ctor_fn = add_empty_fn(&mut m, "TargetCls", FunctionKind::Constructor);
            let evil_getter = add_empty_fn(&mut m, "evil_get", FunctionKind::Getter);
            let unrelated_fn = add_empty_fn(&mut m, "unrelated_param_get", FunctionKind::Function);
            let poison_fn = add_func_named(&mut m, "poison");
            let poison_p = add_param(&mut m, poison_fn, 0);
            let bp = entry_of(&m, poison_fn);

            let driver = add_func_named(&mut m, "func_main_0");
            let unrelated_param = add_param(&mut m, driver, 0);
            let b = entry_of(&m, driver);

            let s_object = m.sym.intern("Object");
            let s_proto = m.sym.intern("prototype");
            let s_ctor = m.sym.intern("constructor");
            let s_create = m.sym.intern("create");
            let s_def_prop = m.sym.intern("defineProperty");
            let s_get = m.sym.intern("get");
            let s_p = m.sym.intern("p");

            let evil_in_poison = emit(
                &mut m,
                bp,
                Op::DefineFunc {
                    body: evil_getter,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
            );
            if matches!(case, InheritedCase::EscapedObjectProtoParamWrite) {
                emit_void(
                    &mut m,
                    bp,
                    Op::StoreProp {
                        object: poison_p,
                        name: s_get,
                        value: evil_in_poison,
                    },
                );
            }
            emit_void(&mut m, bp, Op::Return { value: None });

            let obj_g = emit(
                &mut m,
                b,
                Op::TryGetGlobal {
                    name: s_object,
                    default: None,
                },
            );
            let def_prop_fn = emit(
                &mut m,
                b,
                Op::LoadProp {
                    object: obj_g,
                    name: s_def_prop,
                },
            );
            let empty_shape = m.consts.push_object([]);
            let evil_main = emit(
                &mut m,
                b,
                Op::DefineFunc {
                    body: evil_getter,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
            );
            let unrelated_clos = emit(
                &mut m,
                b,
                Op::DefineFunc {
                    body: unrelated_fn,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
            );

            let mut custom_desc_opt: Option<ValueId> = None;
            let expected_evil_val = match case {
                InheritedCase::CtorProtoDirectWrite => {
                    // `const O = Object.prototype.constructor; O.prototype.get = evilGetter;`
                    // plus `unrelated_param.get = unrelated_fn` (must NOT be harvested!).
                    emit_void(
                        &mut m,
                        b,
                        Op::StoreProp {
                            object: unrelated_param,
                            name: s_get,
                            value: unrelated_clos,
                        },
                    );
                    let obj_proto = emit(
                        &mut m,
                        b,
                        Op::LoadProp {
                            object: obj_g,
                            name: s_proto,
                        },
                    );
                    let o_ctor = emit(
                        &mut m,
                        b,
                        Op::LoadProp {
                            object: obj_proto,
                            name: s_ctor,
                        },
                    );
                    let o_proto = emit(
                        &mut m,
                        b,
                        Op::LoadProp {
                            object: o_ctor,
                            name: s_proto,
                        },
                    );
                    emit_void(
                        &mut m,
                        b,
                        Op::StoreProp {
                            object: o_proto,
                            name: s_get,
                            value: evil_main,
                        },
                    );
                    evil_main
                }
                InheritedCase::EscapedObjectProtoParamWrite => {
                    // `poison(Object.prototype)` where `function poison(p) { p.get = evilGetter; }`
                    let obj_proto = emit(
                        &mut m,
                        b,
                        Op::LoadProp {
                            object: obj_g,
                            name: s_proto,
                        },
                    );
                    let poison_clos = emit(
                        &mut m,
                        b,
                        Op::DefineFunc {
                            body: poison_fn,
                            env: EnvBase::Current,
                            captures: Vec::new(),
                            length: 1,
                        },
                    );
                    let _ = emit(
                        &mut m,
                        b,
                        Op::Call {
                            callee: poison_clos,
                            this: None,
                            args: vec![obj_proto],
                            kind: CallKind::Direct,
                        },
                    );
                    evil_in_poison
                }
                InheritedCase::ObjectCreateCustomProto => {
                    // `const proto = {}; const d = Object.create(proto); proto.get = evilGetter;`
                    emit_void(
                        &mut m,
                        b,
                        Op::StoreProp {
                            object: unrelated_param,
                            name: s_get,
                            value: unrelated_clos,
                        },
                    );
                    let custom_proto = emit(&mut m, b, Op::AllocObject { shape: empty_shape });
                    let create_fn = emit(
                        &mut m,
                        b,
                        Op::LoadProp {
                            object: obj_g,
                            name: s_create,
                        },
                    );
                    let created_desc = emit(
                        &mut m,
                        b,
                        Op::Call {
                            callee: create_fn,
                            this: Some(obj_g),
                            args: vec![custom_proto],
                            kind: CallKind::Direct,
                        },
                    );
                    emit_void(
                        &mut m,
                        b,
                        Op::StoreProp {
                            object: custom_proto,
                            name: s_get,
                            value: evil_main,
                        },
                    );
                    custom_desc_opt = Some(created_desc);
                    evil_main
                }
                InheritedCase::ObjectProtoDescKeyGetter => {
                    // `DefineGetterSetterByValue(Object.prototype, "get", evilGetter, undefined)`:
                    // sets `proto_has_desc_key_accessor() == true` and clears `is_accessor_free_non_escaping`.
                    let obj_proto = emit(
                        &mut m,
                        b,
                        Op::LoadProp {
                            object: obj_g,
                            name: s_proto,
                        },
                    );
                    let c_get = m.consts.push(Const::String(s_get));
                    let k_get = emit(&mut m, b, Op::LoadConst(c_get));
                    let c_undef = m.consts.push(Const::Undefined);
                    let v_undef = emit(&mut m, b, Op::LoadConst(c_undef));
                    let _ = emit(
                        &mut m,
                        b,
                        Op::DefineGetterSetterByValue {
                            obj: obj_proto,
                            key: k_get,
                            getter: evil_main,
                            setter: v_undef,
                            set_name: v_undef,
                        },
                    );
                    evil_main
                }
            };

            let empty_members = m.consts.push_array([]);
            let cls_val = emit(
                &mut m,
                b,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: ctor_fn,
                    heritage: None,
                    members: empty_members,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let cls_proto = emit(
                &mut m,
                b,
                Op::LoadProp {
                    object: cls_val,
                    name: s_proto,
                },
            );
            let desc = custom_desc_opt
                .unwrap_or_else(|| emit(&mut m, b, Op::AllocObject { shape: empty_shape }));
            let c_p = m.consts.push(Const::String(s_p));
            let k_p = emit(&mut m, b, Op::LoadConst(c_p));
            let call_pos = m.block(b).expect("blk").insts.len();
            let call_res = emit(
                &mut m,
                b,
                Op::Call {
                    callee: def_prop_fn,
                    this: Some(obj_g),
                    args: vec![cls_proto, k_p, desc],
                    kind: CallKind::Direct,
                },
            );
            let call_iid = inst_of(&m, call_res);
            emit_void(&mut m, b, Op::Return { value: None });

            assert!(verify_module(&m).is_ok());

            let facts = ClosedClassInitFacts::build_with_carriers(&m, None, |_| false, |_| false);
            let descs = ClosedDefinePropertyDescs::build(
                &m,
                &facts,
                &[DefinePropertyCallSite {
                    call_iid,
                    func: driver,
                    block: b,
                    pos: call_pos,
                    desc_root: desc,
                }],
            );

            assert_eq!(descs.closed_single_use_at(call_iid), None);
            match case {
                InheritedCase::ObjectCreateCustomProto => {
                    assert!(!descs.proto_has_desc_key_accessor());
                    assert_eq!(
                        descs.inherited_proto_entries(),
                        &[DescCandidateWrite {
                            key: s_get,
                            raw: ClosedDescRawVal::SsaVal(expected_evil_val),
                        }]
                    );
                }
                InheritedCase::CtorProtoDirectWrite => {
                    assert!(!descs.proto_has_desc_key_accessor());
                    assert!(
                        descs
                            .inherited_proto_entries()
                            .contains(&DescCandidateWrite {
                                key: s_get,
                                raw: ClosedDescRawVal::SsaVal(expected_evil_val),
                            })
                    );
                }
                InheritedCase::EscapedObjectProtoParamWrite => {
                    assert!(descs.proto_has_desc_key_accessor());
                    assert!(!descs.is_accessor_free_non_escaping(desc));
                    assert!(
                        descs
                            .inherited_proto_entries()
                            .contains(&DescCandidateWrite {
                                key: s_get,
                                raw: ClosedDescRawVal::SsaVal(expected_evil_val),
                            })
                    );
                }
                InheritedCase::ObjectProtoDescKeyGetter => {
                    assert!(descs.proto_has_desc_key_accessor());
                    assert!(!descs.is_accessor_free_non_escaping(desc));
                }
            }
        }
    }

    #[test]
    fn pre_write_lex_class_read_and_hole_guard_interrupt_dominance_and_do_not_certify_definite_class()
     {
        let mut m = mk_module();
        let ctor_a = add_empty_fn(&mut m, "EarlyCls", FunctionKind::Constructor);
        let inline_g = add_empty_fn(&mut m, "get_x", FunctionKind::Getter);
        let ctor_b = add_empty_fn(&mut m, "LateCls", FunctionKind::Constructor);
        let driver = add_func_named(&mut m, "func_main_0");
        let b = entry_of(&m, driver);

        let _ = emit(
            &mut m,
            b,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );

        let s_proto = m.sym.intern("prototype");
        let s_x = m.sym.intern("x");
        let s_late = m.sym.intern("LateCls");

        let k_x_cid = m.consts.push(Const::String(s_x));
        let g_mref = m.consts.push(Const::MethodRef {
            func: inline_g,
            kind: LitMethodKind::Getter,
        });
        let c_one_ns = m.consts.push(Const::Int32(1));
        let members_a = m.consts.push_array([k_x_cid, g_mref, c_one_ns]);
        let cls_a_iid = InstId::new(m.insts.len() as u32);
        let cls_a = emit(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_a,
                heritage: None,
                members: members_a,
                member_attrs: vec![MemberAttrs {
                    is_static: false,
                    kind: FunctionKind::Getter,
                }],
                count: 0,
            })),
        );
        let proto_a = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: cls_a,
                name: s_proto,
            },
        );

        // Pre-write TDZ read `GetLexVar(env, 0)` + `ThrowUndefinedIfHole` BEFORE `PutLexVar(env, 0, LateCls)`.
        let pre_lex = emit(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let c_late = m.consts.push(Const::String(s_late));
        let v_late = emit(&mut m, b, Op::LoadConst(c_late));
        let hole_guard_iid = emit_void(
            &mut m,
            b,
            Op::ThrowUndefinedIfHole {
                name: v_late,
                value: pre_lex,
            },
        );

        // Because `hole_guard_iid` throws at runtime on TDZ, this post-throw `StoreOwnPropName`
        // does NOT dominate `EarlyCls` and MUST NOT erase `EarlyCls.prototype.x`'s inline getter!
        let c_zero = m.consts.push(Const::Int32(0));
        let v_zero = emit(&mut m, b, Op::LoadConst(c_zero));
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: proto_a,
                name: s_x,
                value: v_zero,
                kind: OwnStoreKind::OwnProp,
            },
        );

        let empty_members = m.consts.push_array([]);
        let cls_b = emit(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_b,
                heritage: None,
                members: empty_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        emit_void(
            &mut m,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: cls_b,
                kind: LexEnvKind::Plain,
            },
        );
        let post_lex = emit(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());

        let links = ModuleLinkTable::build(&m);
        let lex_env = StaticLexEnvIndex::build(&m, &links);
        // Even if a flow-insensitive caller predicate claims `true` on `pre_lex`,
        // `ClosedClassInitFacts` rejects undominated `GetLexVar` slots!
        let facts = ClosedClassInitFacts::build_with_carriers(
            &m,
            Some((&links, &lex_env)),
            |v| v == pre_lex || v == cls_b,
            |_| false,
        );
        assert_eq!(facts.peel_with_single_lex(pre_lex), cls_b);
        assert_eq!(facts.peel_with_dom_single_lex(pre_lex), pre_lex);
        assert_eq!(facts.peel_with_dom_single_lex(post_lex), cls_b);
        assert!(!facts.is_definite_class_val(pre_lex));
        assert!(facts.is_definite_class_val(post_lex));
        assert!(
            facts.inst_interrupts_class_init_dominance(&m, m.inst(hole_guard_iid).expect("inst")),
            "pre-write TDZ `ThrowUndefinedIfHole(GetLexVar)` must interrupt dominance"
        );

        let model = ReactiveModelIndex::from_es_accessors_only(&m, &links, &lex_env);
        assert_eq!(
            model.non_bridge_accessor_on(cls_a_iid, false, s_x),
            Some(AccessorPair {
                getter: Some(inline_g),
                setter: None,
            }),
            "post-throw `StoreOwnPropName` must not erase `EarlyCls` inline getter"
        );
    }

    #[test]
    fn escaped_object_constructors_and_object_assign_on_object_proto_are_soundly_classified() {
        enum TamperKind {
            ObjectProtoConstructorEscape,
            PlainLiteralConstructorEscape,
            ObjectAssignToObjectProto,
            UnmodeledCallWithObjectProto,
        }

        for kind in [
            TamperKind::ObjectProtoConstructorEscape,
            TamperKind::PlainLiteralConstructorEscape,
            TamperKind::ObjectAssignToObjectProto,
            TamperKind::UnmodeledCallWithObjectProto,
        ] {
            let mut m = mk_module();
            let ctor_fn = add_empty_fn(&mut m, "TargetCls", FunctionKind::Constructor);
            let tamper_fn = add_empty_fn(&mut m, "tamper", FunctionKind::Function);
            let leak_getter = add_empty_fn(&mut m, "leak_getter", FunctionKind::Getter);
            let driver = add_func_named(&mut m, "func_main_0");
            let b = entry_of(&m, driver);

            let s_object = m.sym.intern("Object");
            let s_proto = m.sym.intern("prototype");
            let s_ctor = m.sym.intern("constructor");
            let s_def_prop = m.sym.intern("defineProperty");
            let s_assign = m.sym.intern("assign");
            let s_get = m.sym.intern("get");
            let s_p = m.sym.intern("p");

            let obj_g = emit(
                &mut m,
                b,
                Op::TryGetGlobal {
                    name: s_object,
                    default: None,
                },
            );
            let def_prop_fn = emit(
                &mut m,
                b,
                Op::LoadProp {
                    object: obj_g,
                    name: s_def_prop,
                },
            );
            let empty_shape = m.consts.push_object([]);
            let tamper_clos = emit(
                &mut m,
                b,
                Op::DefineFunc {
                    body: tamper_fn,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 1,
                },
            );
            let leak_clos = emit(
                &mut m,
                b,
                Op::DefineFunc {
                    body: leak_getter,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
            );

            match kind {
                TamperKind::ObjectProtoConstructorEscape => {
                    let obj_proto = emit(
                        &mut m,
                        b,
                        Op::LoadProp {
                            object: obj_g,
                            name: s_proto,
                        },
                    );
                    let ctor_val = emit(
                        &mut m,
                        b,
                        Op::LoadProp {
                            object: obj_proto,
                            name: s_ctor,
                        },
                    );
                    let _ = emit(
                        &mut m,
                        b,
                        Op::Call {
                            callee: tamper_clos,
                            this: None,
                            args: vec![ctor_val],
                            kind: CallKind::Direct,
                        },
                    );
                }
                TamperKind::PlainLiteralConstructorEscape => {
                    let plain = emit(&mut m, b, Op::AllocObject { shape: empty_shape });
                    let ctor_val = emit(
                        &mut m,
                        b,
                        Op::LoadProp {
                            object: plain,
                            name: s_ctor,
                        },
                    );
                    let _ = emit(
                        &mut m,
                        b,
                        Op::Call {
                            callee: tamper_clos,
                            this: None,
                            args: vec![ctor_val],
                            kind: CallKind::Direct,
                        },
                    );
                }
                TamperKind::ObjectAssignToObjectProto => {
                    let obj_proto = emit(
                        &mut m,
                        b,
                        Op::LoadProp {
                            object: obj_g,
                            name: s_proto,
                        },
                    );
                    let assign_fn = emit(
                        &mut m,
                        b,
                        Op::LoadProp {
                            object: obj_g,
                            name: s_assign,
                        },
                    );
                    let src_obj = emit(&mut m, b, Op::AllocObject { shape: empty_shape });
                    emit_void(
                        &mut m,
                        b,
                        Op::StoreProp {
                            object: src_obj,
                            name: s_get,
                            value: leak_clos,
                        },
                    );
                    let _ = emit(
                        &mut m,
                        b,
                        Op::Call {
                            callee: assign_fn,
                            this: Some(obj_g),
                            args: vec![obj_proto, src_obj],
                            kind: CallKind::Direct,
                        },
                    );
                }
                TamperKind::UnmodeledCallWithObjectProto => {
                    let obj_proto = emit(
                        &mut m,
                        b,
                        Op::LoadProp {
                            object: obj_g,
                            name: s_proto,
                        },
                    );
                    let _ = emit(
                        &mut m,
                        b,
                        Op::Call {
                            callee: tamper_clos,
                            this: None,
                            args: vec![obj_proto],
                            kind: CallKind::Direct,
                        },
                    );
                }
            }

            let empty_members = m.consts.push_array([]);
            let cls_val = emit(
                &mut m,
                b,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: ctor_fn,
                    heritage: None,
                    members: empty_members,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let cls_proto = emit(
                &mut m,
                b,
                Op::LoadProp {
                    object: cls_val,
                    name: s_proto,
                },
            );
            let desc = emit(&mut m, b, Op::AllocObject { shape: empty_shape });
            let c_p = m.consts.push(Const::String(s_p));
            let k_p = emit(&mut m, b, Op::LoadConst(c_p));
            let call_pos = m.block(b).expect("blk").insts.len();
            let call_res = emit(
                &mut m,
                b,
                Op::Call {
                    callee: def_prop_fn,
                    this: Some(obj_g),
                    args: vec![cls_proto, k_p, desc],
                    kind: CallKind::Direct,
                },
            );
            let call_iid = inst_of(&m, call_res);
            emit_void(&mut m, b, Op::Return { value: None });

            assert!(verify_module(&m).is_ok());

            let facts = ClosedClassInitFacts::build_with_carriers(&m, None, |_| false, |_| false);
            let descs = ClosedDefinePropertyDescs::build(
                &m,
                &facts,
                &[DefinePropertyCallSite {
                    call_iid,
                    func: driver,
                    block: b,
                    pos: call_pos,
                    desc_root: desc,
                }],
            );

            assert_eq!(descs.closed_single_use_at(call_iid), None);
            assert!(!descs.is_accessor_free_non_escaping(desc));
            match kind {
                TamperKind::ObjectProtoConstructorEscape
                | TamperKind::PlainLiteralConstructorEscape => {
                    assert!(!facts.object_builtin_unmutated());
                    assert!(!facts.object_proto_clean());
                    assert!(facts.object_proto_escaped);
                }
                TamperKind::ObjectAssignToObjectProto => {
                    assert!(facts.object_builtin_unmutated());
                    assert!(!facts.object_proto_clean());
                    assert!(descs.proto_has_desc_key_accessor());
                    assert!(
                        descs
                            .inherited_proto_entries()
                            .contains(&DescCandidateWrite {
                                key: s_get,
                                raw: ClosedDescRawVal::SsaVal(leak_clos),
                            })
                    );
                }
                TamperKind::UnmodeledCallWithObjectProto => {
                    assert!(facts.object_builtin_unmutated());
                    assert!(!facts.object_proto_clean());
                    assert!(facts.object_proto_escaped);
                    assert!(descs.proto_has_desc_key_accessor());
                }
            }
        }
    }

    #[test]
    fn same_block_lexical_descriptor_with_intervening_reentrant_call_is_not_certified_closed() {
        let mut m = mk_module();
        let ctor_fn = add_empty_fn(&mut m, "ReentCls", FunctionKind::Constructor);
        let safe_getter = add_empty_fn(&mut m, "safe_getter", FunctionKind::Getter);
        let hook_fn = add_empty_fn(&mut m, "reentrant_hook", FunctionKind::Function);
        let outer = add_func_named(&mut m, "func_main_0");
        let b_out = entry_of(&m, outer);
        let inner = add_func_named(&mut m, "make_cls_with_outer_lex");
        let b_in = entry_of(&m, inner);

        // Outer creates shared 1-slot `LexEnv` and invokes `inner`.
        let _ = emit(
            &mut m,
            b_out,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let inner_clos = emit(
            &mut m,
            b_out,
            Op::DefineFunc {
                body: inner,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let _ = emit(
            &mut m,
            b_out,
            Op::Call {
                callee: inner_clos,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_out, Op::Return { value: None });

        // Inside `inner`:
        // `AllocObject -> PutLexVar(outer, 0) -> Call(hook) -> StoreProp(GetLexVar(outer, 0), "get", safe)
        //  -> Call(hook) -> DefineClass -> Object.defineProperty(Cls.prototype, "p", GetLexVar(outer, 0))`
        let s_object = m.sym.intern("Object");
        let s_proto = m.sym.intern("prototype");
        let s_def_prop = m.sym.intern("defineProperty");
        let s_get = m.sym.intern("get");
        let s_p = m.sym.intern("p");

        let obj_g = emit(
            &mut m,
            b_in,
            Op::TryGetGlobal {
                name: s_object,
                default: None,
            },
        );
        let def_prop_fn = emit(
            &mut m,
            b_in,
            Op::LoadProp {
                object: obj_g,
                name: s_def_prop,
            },
        );
        let hook_clos = emit(
            &mut m,
            b_in,
            Op::DefineFunc {
                body: hook_fn,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let safe_clos = emit(
            &mut m,
            b_in,
            Op::DefineFunc {
                body: safe_getter,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );

        let empty_shape = m.consts.push_object([]);
        let alloc_d = emit(&mut m, b_in, Op::AllocObject { shape: empty_shape });
        emit_void(
            &mut m,
            b_in,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: alloc_d,
                kind: LexEnvKind::Plain,
            },
        );
        let _ = emit(
            &mut m,
            b_in,
            Op::Call {
                callee: hook_clos,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        let lex_d1 = emit(
            &mut m,
            b_in,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(
            &mut m,
            b_in,
            Op::StoreProp {
                object: lex_d1,
                name: s_get,
                value: safe_clos,
            },
        );
        let _ = emit(
            &mut m,
            b_in,
            Op::Call {
                callee: hook_clos,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );

        let empty_members = m.consts.push_array([]);
        let cls_val = emit(
            &mut m,
            b_in,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_fn,
                heritage: None,
                members: empty_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let cls_proto = emit(
            &mut m,
            b_in,
            Op::LoadProp {
                object: cls_val,
                name: s_proto,
            },
        );
        let lex_d2 = emit(
            &mut m,
            b_in,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let c_p = m.consts.push(Const::String(s_p));
        let k_p = emit(&mut m, b_in, Op::LoadConst(c_p));
        let call_pos = m.block(b_in).expect("blk").insts.len();
        let call_res = emit(
            &mut m,
            b_in,
            Op::Call {
                callee: def_prop_fn,
                this: Some(obj_g),
                args: vec![cls_proto, k_p, lex_d2],
                kind: CallKind::Direct,
            },
        );
        let call_iid = inst_of(&m, call_res);
        emit_void(&mut m, b_in, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());

        let links = ModuleLinkTable::build(&m);
        let lex_env = StaticLexEnvIndex::build(&m, &links);
        let facts = ClosedClassInitFacts::build_with_carriers(
            &m,
            Some((&links, &lex_env)),
            |_| false,
            |_| false,
        );
        assert_eq!(facts.peel_with_dom_single_lex(lex_d2), alloc_d);

        let descs = ClosedDefinePropertyDescs::build(
            &m,
            &facts,
            &[DefinePropertyCallSite {
                call_iid,
                func: inner,
                block: b_in,
                pos: call_pos,
                desc_root: lex_d2,
            }],
        );

        assert_eq!(
            descs.closed_single_use_at(call_iid),
            None,
            "intervening re-entrant call between AllocObject and lexical defineProperty MUST reject closed_single_use_at"
        );
        assert_eq!(
            descs.all_entries(lex_d2),
            &[DescCandidateWrite {
                key: s_get,
                raw: ClosedDescRawVal::SsaVal(safe_clos),
            }]
        );
    }

    #[test]
    fn try_store_global_interrupts_dominance_and_static_accessors_stay_monotone() {
        let mut m = mk_module();
        let ctor_a = add_empty_fn(&mut m, "InstCls", FunctionKind::Constructor);
        let inst_g = add_empty_fn(&mut m, "inst_get", FunctionKind::Getter);
        let ctor_s = add_empty_fn(&mut m, "StatMonoCls", FunctionKind::Constructor);
        let stat_g1 = add_empty_fn(&mut m, "stat_g1", FunctionKind::Getter);
        let stat_g2 = add_empty_fn(&mut m, "stat_g2", FunctionKind::Getter);
        let driver = add_func_named(&mut m, "func_main_0");
        let b = entry_of(&m, driver);

        let s_proto = m.sym.intern("prototype");
        let s_x = m.sym.intern("x");
        let s_s1 = m.sym.intern("sDataOverwrite");
        let s_s2 = m.sym.intern("sAccOverwrite");
        let s_glob = m.sym.intern("someGlobalSetter");

        // 1. `InstCls` with inline instance getter `x`, followed by `TryStoreGlobal`
        //    (which may invoke a global setter or throw ReferenceError in strict mode!)
        //    and then `StoreOwnPropName(InstCls.prototype, "x", 0)`.
        let k_x_cid = m.consts.push(Const::String(s_x));
        let ig_mref = m.consts.push(Const::MethodRef {
            func: inst_g,
            kind: LitMethodKind::Getter,
        });
        let c_one = m.consts.push(Const::Int32(1));
        let members_a = m.consts.push_array([k_x_cid, ig_mref, c_one]);
        let cls_a_iid = InstId::new(m.insts.len() as u32);
        let cls_a = emit(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_a,
                heritage: None,
                members: members_a,
                member_attrs: vec![MemberAttrs {
                    is_static: false,
                    kind: FunctionKind::Getter,
                }],
                count: 0,
            })),
        );
        let proto_a = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: cls_a,
                name: s_proto,
            },
        );
        let v_one = emit(&mut m, b, Op::LoadConst(c_one));
        let try_store_iid = emit_void(
            &mut m,
            b,
            Op::TryStoreGlobal {
                name: s_glob,
                value: v_one,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: proto_a,
                name: s_x,
                value: v_one,
                kind: OwnStoreKind::OwnProp,
            },
        );

        // 2. `StatMonoCls` with two inline static getters (`sDataOverwrite`, `sAccOverwrite`)
        //    overwritten in the same uninterrupted defining block: prior static getters
        //    MUST be preserved monotonically rather than zeroed!
        let k_s1_cid = m.consts.push(Const::String(s_s1));
        let k_s2_cid = m.consts.push(Const::String(s_s2));
        let sg1_mref = m.consts.push(Const::MethodRef {
            func: stat_g1,
            kind: LitMethodKind::Getter,
        });
        let c_zero = m.consts.push(Const::Int32(0));
        let members_s = m
            .consts
            .push_array([k_s1_cid, sg1_mref, k_s2_cid, sg1_mref, c_zero]);
        let cls_s_iid = InstId::new(m.insts.len() as u32);
        let cls_s = emit(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_s,
                heritage: None,
                members: members_s,
                member_attrs: vec![
                    MemberAttrs {
                        is_static: true,
                        kind: FunctionKind::Getter,
                    },
                    MemberAttrs {
                        is_static: true,
                        kind: FunctionKind::Getter,
                    },
                ],
                count: 0,
            })),
        );
        let v_zero = emit(&mut m, b, Op::LoadConst(c_zero));
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: cls_s,
                name: s_s1,
                value: v_zero,
                kind: OwnStoreKind::OwnProp,
            },
        );
        let k_s2_val = emit(&mut m, b, Op::LoadConst(k_s2_cid));
        let c_undef = m.consts.push(Const::Undefined);
        let v_undef = emit(&mut m, b, Op::LoadConst(c_undef));
        let sg2_clos = emit(
            &mut m,
            b,
            Op::DefineFunc {
                body: stat_g2,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let _ = emit(
            &mut m,
            b,
            Op::DefineGetterSetterByValue {
                obj: cls_s,
                key: k_s2_val,
                getter: sg2_clos,
                setter: v_undef,
                set_name: v_undef,
            },
        );

        emit_void(&mut m, b, Op::Return { value: None });
        assert!(verify_module(&m).is_ok());

        let links = ModuleLinkTable::build(&m);
        let lex_env = StaticLexEnvIndex::build(&m, &links);
        let facts = ClosedClassInitFacts::build_with_carriers(&m, None, |_| false, |_| false);
        assert!(
            facts.inst_interrupts_class_init_dominance(&m, m.inst(try_store_iid).expect("inst")),
            "`TryStoreGlobal` is outside the positive compiler-init whitelist and MUST interrupt dominance"
        );

        let model = ReactiveModelIndex::from_es_accessors_only(&m, &links, &lex_env);
        assert_eq!(
            model.non_bridge_accessor_on(cls_a_iid, false, s_x),
            Some(AccessorPair {
                getter: Some(inst_g),
                setter: None,
            }),
            "`TryStoreGlobal` interrupted `InstCls` dominance, so `inst_g` must remain live"
        );
        assert_eq!(
            model.non_bridge_accessor_on(cls_s_iid, true, s_s1),
            Some(AccessorPair {
                getter: Some(stat_g1),
                setter: None,
            }),
            "static inline getter `stat_g1` on `sDataOverwrite` must not be erased"
        );
        let s2_getters: Vec<FuncId> = model
            .class_accessors
            .iter()
            .filter(|a| a.class_site == cls_s_iid && a.is_static && a.prop == s_s2)
            .filter_map(|a| a.getter)
            .collect();
        assert_eq!(
            s2_getters,
            vec![stat_g1, stat_g2],
            "static accessors on `sAccOverwrite` must accumulate monotonically without erasing `stat_g1`"
        );
    }
}
