//! Bounded class, prototype, object-literal, field-provenance, and lexical-slot
//! call-resolution index (`Issue #34` Step 1B).
//!
//! Complements `CallGraph`'s backward SSA def-chain trace when a callee flows
//! through class method tables (`this.m()`, `super.m()`, `super()`, `Cls.m()`),
//! prototype/static property attachments, object-literal methods, bounded
//! constructor/method field provenance (`this.service.doWork()`,
//! `Repo.getInstance().fetch()`), lexical-environment slots (ArkTS `stlexvar`
//! class self-bindings and arrow-captured `this`), or cross-module ES imports.
//!
//! ## Engineering invariants
//! - **Zero input-depth recursion**: every value, CFG, capture, and class
//!   hierarchy traversal uses an explicit heap workstack with visited guards
//!   and hard step caps (`<= 64`).
//! - **Bit-exact determinism (`N20`)**: `ClassDefId`s are assigned in arena
//!   `(FuncId, BlockId, InstId)` scan order; provenance sets and resolved
//!   target lists use `BTreeSet` ordering; `HashMap`s are lookup-only and never
//!   iterated to emit output order.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::rc::Rc;
use std::sync::Arc;

use erek_ir::cfg::ExceptionHandlerMap;
use erek_ir::collections::{DetHashMap, DetKey, HybridBitSet};
use erek_ir::module::{AnnValue, StaticClassType};
use erek_ir::op::{DefineClassData, EtsAsyncKind, LexEnvKind, ModuleVarKind, SuperKey};
use erek_ir::query::{peel_closure_func, resolve_const_prop_key};
use erek_ir::ty::{ArrayVariance, DynPrim, StaticTy, StaticTypeIndex, Ty};
use erek_ir::{
    BlockId, CallKind, ClassId, ConstId, ConstView, FieldId, FuncId, FunctionData, FunctionKind,
    InstId, Modifiers, Module, Op, SourceLang, Sym, ValueDef, ValueId,
};

use crate::callgraph::reactive::{ReactiveModelIndex, ReactiveWrapperKind, WrapperMethodOp};
use crate::callgraph::{CallEdge, CallEdgeKind, CallTargets};
use crate::control::awaited_values_for_resume;
use crate::dataflow::const_strings::SharedAccessorGroup;
use crate::dataflow::heap::{CanonicalEtsNullSite, peel_movs};
use crate::frame::frame_slots_of;
use crate::module_link::{ModuleLinkTable, ModuleSlotRef};
use erek_ir::cfg::augmented_succs_throwing;

/// Maximum worklist/hierarchy steps per provenance or ancestor query.
const MAX_STEPS: usize = 64;

/// Maximum abstract provenance items retained in any `BTreeSet<Prov>`.
const MAX_PROV_SET: usize = 16;

/// Maximum lexical-environment nesting depth tracked per instruction.
const MAX_ENV_DEPTH: usize = 8;

/// Maximum alternative `NewLexEnv` sites retained at a single lexical level.
const MAX_ENV_SITES_PER_SLOT: usize = 4;

/// Maximum worklist pops per function for the dirty-function lexical capture worklist
/// (`DualEnvStack` has height `<= 2 * MAX_ENV_DEPTH * MAX_ENV_SITES_PER_SLOT = 64`).
const MAX_LEX_CAPTURE_POPS_PER_FUNC: usize = 64;

/// Number of monotone field/return provenance rounds.
const PROV_ROUNDS: usize = 8;

/// Maximum total `ClassId` arms retained across `expanded_union_cache`
/// (`<= 32,768` `ClassId`s = `128 KiB`), preventing `Θ(N²)` cache growth on
/// chained prefix-union towers while keeping union-arm expansion 100%
/// deterministic (`N20`, `#146`).
pub(crate) const MAX_CACHED_EXPANDED_UNION_ARMS: usize = 32_768;

/// Return the exact UTF-8 or raw lone-surrogate MUTF-8 bytes of `sym` in
/// `module.sym` (`#146`).
#[inline]
#[must_use]
pub(crate) fn sym_exact_bytes(module: &Module, sym: Sym) -> Option<&[u8]> {
    module
        .sym
        .as_str(sym)
        .map(str::as_bytes)
        .or_else(|| module.sym.raw_mutf8(sym))
}

/// Identify a static ArkTS getter method (`FunctionKind::Getter`,
/// `StaticCallableRole::AccessorGetter`, or `b"%%get-<prop>"`, `#146`).
#[inline]
#[must_use]
pub(crate) fn is_static_arkts_getter(module: &Module, fd: &FunctionData) -> bool {
    fd.kind == FunctionKind::Getter
        || fd.static_role == erek_ir::module::StaticCallableRole::AccessorGetter
        || sym_exact_bytes(module, fd.name).is_some_and(|b| b.starts_with(b"%%get-"))
}

/// Identify a static ArkTS setter method (`FunctionKind::Setter`,
/// `StaticCallableRole::AccessorSetter`, or `b"%%set-<prop>"`, `#146`).
#[inline]
#[must_use]
pub(crate) fn is_static_arkts_setter(module: &Module, fd: &FunctionData) -> bool {
    fd.kind == FunctionKind::Setter
        || fd.static_role == erek_ir::module::StaticCallableRole::AccessorSetter
        || sym_exact_bytes(module, fd.name).is_some_and(|b| b.starts_with(b"%%set-"))
}

/// Lazily constructed `O(|Module::sym|)` exact-byte reverse index (`&[u8] -> Sym`)
/// resolving stripped `b"%%get-"` / `b"%%set-"` property names in `O(1)` both
/// after [`erek_ir::symbol::SymbolTable::drop_index`] and on lone-surrogate raw
/// MUTF-8 symbols (`#146`).
struct ExactSymByteMap<'a> {
    by_bytes: Option<HashMap<&'a [u8], Sym>>,
}

impl<'a> ExactSymByteMap<'a> {
    #[inline]
    const fn new() -> Self {
        Self { by_bytes: None }
    }

    fn stripped_accessor_prop_sym(
        &mut self,
        module: &'a Module,
        name: Sym,
        prefix: &[u8],
    ) -> Option<Sym> {
        let bytes = sym_exact_bytes(module, name)?;
        let prop_bytes = bytes.strip_prefix(prefix)?;
        if prop_bytes.is_empty() {
            return None;
        }
        let map = self.by_bytes.get_or_insert_with(|| {
            let len = module.sym.len();
            let mut m = HashMap::with_capacity(len);
            for idx in 0..len {
                let sym = Sym::new(idx as u32);
                if let Some(b) = sym_exact_bytes(module, sym) {
                    m.entry(b).or_insert(sym);
                }
            }
            m
        });
        map.get(prop_bytes).copied()
    }
}

struct SecondSeedHasher(erek_ir::collections::DetIntHasher);

impl core::hash::Hasher for SecondSeedHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0.finish()
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        self.write_u64((bytes.len() as u64) ^ 0x94d0_49bb_1331_11eb);
        let (chunks, rem) = bytes.as_chunks::<8>();
        for chunk in chunks {
            self.write_u64(u64::from_le_bytes(*chunk) ^ 0xa5a5_a5a5_a5a5_a5a5);
        }
        if !rem.is_empty() {
            let mut arr = [0u8; 8];
            arr[..rem.len()].copy_from_slice(rem);
            self.write_u64(u64::from_le_bytes(arr) ^ 0x5a5a_5a5a_5a5a_5a5a);
        }
    }

    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.0
            .write_u64(i.rotate_left(29).wrapping_mul(0xbf58_476d_1ce4_e5b9));
    }
}

#[inline]
fn hash_dual<T: core::hash::Hash + ?Sized>(
    val: &T,
    h_lo: &mut erek_ir::collections::DetIntHasher,
    h_hi: &mut SecondSeedHasher,
) {
    val.hash(h_lo);
    val.hash(h_hi);
}

#[inline]
fn hash_sym_exact(
    module: &Module,
    sym: Sym,
    h_lo: &mut erek_ir::collections::DetIntHasher,
    h_hi: &mut SecondSeedHasher,
) {
    hash_dual(&sym, h_lo, h_hi);
    if let Some(s) = module.sym.as_str(sym) {
        hash_dual(&(0u8, s.as_bytes()), h_lo, h_hi);
    } else if let Some(raw) = module.sym.raw_mutf8(sym) {
        hash_dual(&(1u8, raw), h_lo, h_hi);
    } else {
        hash_dual(&2u8, h_lo, h_hi);
    }
}

fn hash_const_dag_exact(
    module: &Module,
    root: ConstId,
    h_lo: &mut erek_ir::collections::DetIntHasher,
    h_hi: &mut SecondSeedHasher,
) {
    let mut stack = vec![root];
    let mut visited = HybridBitSet::new();
    while let Some(cid) = stack.pop() {
        hash_dual(&cid, h_lo, h_hi);
        if !visited.insert(cid.raw()) {
            hash_dual(&0xFFu8, h_lo, h_hi);
            continue;
        }
        match module.consts.get(cid) {
            None => hash_dual(&0u8, h_lo, h_hi),
            Some(ConstView::Undefined) => hash_dual(&1u8, h_lo, h_hi),
            Some(ConstView::Hole) => hash_dual(&2u8, h_lo, h_hi),
            Some(ConstView::Null) => hash_dual(&3u8, h_lo, h_hi),
            Some(ConstView::Bool(v)) => hash_dual(&(4u8, v), h_lo, h_hi),
            Some(ConstView::Int32(v)) => hash_dual(&(5u8, v), h_lo, h_hi),
            Some(ConstView::Float32(v)) => hash_dual(&(6u8, v), h_lo, h_hi),
            Some(ConstView::Number(v)) => hash_dual(&(7u8, v), h_lo, h_hi),
            Some(ConstView::Int64(v)) => hash_dual(&(8u8, v), h_lo, h_hi),
            Some(ConstView::UInt64(v)) => hash_dual(&(9u8, v), h_lo, h_hi),
            Some(ConstView::AccessorPlaceholder) => hash_dual(&10u8, h_lo, h_hi),
            Some(ConstView::MethodAffiliate(v)) => hash_dual(&(11u8, v), h_lo, h_hi),
            Some(ConstView::String(s)) => {
                hash_dual(&12u8, h_lo, h_hi);
                hash_sym_exact(module, s, h_lo, h_hi);
            }
            Some(ConstView::BigInt(s)) => {
                hash_dual(&13u8, h_lo, h_hi);
                hash_sym_exact(module, s, h_lo, h_hi);
            }
            Some(ConstView::MethodRef { func, kind }) => {
                hash_dual(&(14u8, func, kind), h_lo, h_hi);
            }
            Some(ConstView::ArrayLiteral(items)) => {
                hash_dual(&(15u8, items.len()), h_lo, h_hi);
                for &ch in items.iter().rev() {
                    stack.push(ch);
                }
            }
            Some(ConstView::TypedArrayLiteral { tag, items }) => {
                hash_dual(&(16u8, tag, items.len()), h_lo, h_hi);
                for &ch in items.iter().rev() {
                    stack.push(ch);
                }
            }
            Some(ConstView::ObjectLiteral(entries)) => {
                hash_dual(&(17u8, entries.len()), h_lo, h_hi);
                for e in entries.iter().rev() {
                    stack.push(e.value);
                    stack.push(e.key);
                }
            }
        }
    }
}

fn hash_ann_value_exact(
    module: &Module,
    val: &AnnValue,
    h_lo: &mut erek_ir::collections::DetIntHasher,
    h_hi: &mut SecondSeedHasher,
) {
    match val {
        AnnValue::Const(cid) => {
            hash_dual(&0u8, h_lo, h_hi);
            hash_const_dag_exact(module, *cid, h_lo, h_hi);
        }
        AnnValue::Class(cid) => hash_dual(&(1u8, cid), h_lo, h_hi),
        AnnValue::Field(cid, fid) => hash_dual(&(2u8, cid, fid), h_lo, h_hi),
        AnnValue::Name(sym) => {
            hash_dual(&3u8, h_lo, h_hi);
            hash_sym_exact(module, *sym, h_lo, h_hi);
        }
    }
}

#[inline]
fn mix_static_digest_seed(seed: u64) -> u64 {
    use core::hash::Hasher as _;
    let mut h = erek_ir::collections::DetIntHasher::new();
    h.write_u64(seed);
    h.finish()
}

/// Compute a deterministic `u128` structural digest of all module state that
/// governs [`SharedStaticTypeTables`] using two independent seeded 64-bit
/// accumulators (`N20`, `#146`).
///
/// ### Hashed Components
/// - `module.sym.len()` and the exact UTF-8 or raw MUTF-8 bytes of every symbol
///   in `0..module.sym.len()` (invariant across [`erek_ir::symbol::SymbolTable::drop_index`],
///   while detecting in-place `intern*` additions or `module.sym` replacement);
/// - Every `ClassData`'s descriptor, `(role, source_lang, modifiers, super_class)`,
///   `interfaces`, `annotations` (including iterative cycle-guarded `ConstPool`
///   payloads), `fields` (`name`, `ty`, `modifiers`), `methods` (`name`,
///   `class_id`, `dialect`, `modifiers`, `is_external`, `blocks.is_empty()`,
///   `kind`, `role`, `static_role`, `params`, `sig`), and `static_type`;
/// - `module.insts.len()` and every [`Op::EtsNullValue`] instruction's
///   `(index, result, result_ty)`.
///
/// ### Intentionally Excluded Components
/// Non-[`Op::EtsNullValue`] method-body instructions, basic-block edges, debug
/// line tables, and non-null SSA operand wiring are excluded because
/// [`StaticTypeIndex`], canonical class redirects, inherited static accessors,
/// and [`CanonicalEtsNullSite`] depend strictly on the declaration and null-site
/// state above.
#[must_use]
pub(crate) fn compute_module_static_digest(module: &Module) -> u128 {
    use core::hash::Hasher;

    let mut h_lo = erek_ir::collections::DetIntHasher::new();
    h_lo.write_u64(mix_static_digest_seed(0x9e37_79b9_7f4a_7c15));
    let mut h_hi = SecondSeedHasher(erek_ir::collections::DetIntHasher::new());
    h_hi.write_u64(mix_static_digest_seed(0xc2b2_ae3d_27d4_eb4f));

    let sym_len = module.sym.len();
    hash_dual(&sym_len, &mut h_lo, &mut h_hi);
    for si in 0..sym_len {
        hash_sym_exact(module, Sym::new(si as u32), &mut h_lo, &mut h_hi);
    }

    hash_dual(&module.classes.len(), &mut h_lo, &mut h_hi);
    for cls in &module.classes {
        hash_sym_exact(module, cls.descriptor, &mut h_lo, &mut h_hi);
        hash_dual(
            &(cls.role, cls.source_lang, cls.modifiers, cls.super_class),
            &mut h_lo,
            &mut h_hi,
        );
        hash_dual(&cls.interfaces, &mut h_lo, &mut h_hi);
        hash_dual(&cls.annotations.len(), &mut h_lo, &mut h_hi);
        for ann in &cls.annotations {
            hash_dual(&(ann.class, ann.elements.len()), &mut h_lo, &mut h_hi);
            for (ename, eval) in &ann.elements {
                hash_sym_exact(module, *ename, &mut h_lo, &mut h_hi);
                hash_ann_value_exact(module, eval, &mut h_lo, &mut h_hi);
            }
        }
        hash_dual(&cls.fields.len(), &mut h_lo, &mut h_hi);
        for field in &cls.fields {
            hash_sym_exact(module, field.name, &mut h_lo, &mut h_hi);
            hash_dual(&(&field.ty, field.modifiers), &mut h_lo, &mut h_hi);
        }
        hash_dual(&cls.methods.len(), &mut h_lo, &mut h_hi);
        for &fid in &cls.methods {
            hash_dual(&fid, &mut h_lo, &mut h_hi);
            match module.func(fid) {
                Some(fd) => {
                    hash_dual(&1u8, &mut h_lo, &mut h_hi);
                    hash_sym_exact(module, fd.name, &mut h_lo, &mut h_hi);
                    hash_dual(
                        &(
                            fd.class_id,
                            fd.dialect,
                            fd.modifiers,
                            fd.is_external,
                            fd.blocks.is_empty(),
                            fd.kind,
                            fd.role,
                            fd.static_role,
                            &fd.params,
                        ),
                        &mut h_lo,
                        &mut h_hi,
                    );
                    match &fd.sig {
                        Some(sig) => {
                            hash_dual(&(1u8, &sig.param_tys, &sig.return_ty), &mut h_lo, &mut h_hi);
                        }
                        None => hash_dual(&0u8, &mut h_lo, &mut h_hi),
                    }
                }
                None => hash_dual(&0u8, &mut h_lo, &mut h_hi),
            }
        }
        match &cls.static_type {
            StaticClassType::Nominal(role) => hash_dual(&(0u8, role), &mut h_lo, &mut h_hi),
            StaticClassType::FixedArray { elem } => hash_dual(&(1u8, elem), &mut h_lo, &mut h_hi),
            StaticClassType::Union { members } => hash_dual(&(2u8, members), &mut h_lo, &mut h_hi),
            StaticClassType::PrimitiveReflect(ty) => hash_dual(&(3u8, ty), &mut h_lo, &mut h_hi),
        }
    }

    hash_dual(&module.insts.len(), &mut h_lo, &mut h_hi);
    for (idx, inst) in module.insts.iter().enumerate() {
        if matches!(inst.op, Op::EtsNullValue) {
            let res_ty = inst
                .result
                .and_then(|v| module.values.get(v.index()).map(|val| &val.ty));
            hash_dual(&(idx, inst.result, res_ty), &mut h_lo, &mut h_hi);
        }
    }

    ((u128::from(h_hi.finish())) << 64) | u128::from(h_lo.finish())
}

#[derive(Debug, Default)]
struct AccessorDeclEntry {
    decls: Box<[(ClassId, FuncId)]>,
    funcs: Box<[FuncId]>,
}

#[derive(Debug)]
struct AccessorDeclArena {
    entries: Vec<AccessorDeclEntry>,
    single_map: DetHashMap<(ClassId, FuncId), u32>,
}

impl AccessorDeclArena {
    fn new() -> Self {
        Self {
            entries: vec![AccessorDeclEntry::default()],
            single_map: DetHashMap::default(),
        }
    }

    fn intern_decls(&mut self, mut decls: Vec<(ClassId, FuncId)>) -> u32 {
        decls.sort_unstable();
        decls.dedup();
        if decls.is_empty() {
            return 0;
        }
        if decls.len() == 1 {
            let pair = decls[0];
            if let Some(&id) = self.single_map.get(&pair) {
                return id;
            }
            let id = self.entries.len() as u32;
            self.entries.push(AccessorDeclEntry {
                decls: Box::from([pair]),
                funcs: Box::from([pair.1]),
            });
            self.single_map.insert(pair, id);
            return id;
        }
        let mut funcs: Vec<FuncId> = decls.iter().map(|&(_, f)| f).collect();
        funcs.sort_unstable();
        funcs.dedup();
        let id = self.entries.len() as u32;
        self.entries.push(AccessorDeclEntry {
            decls: decls.into_boxed_slice(),
            funcs: funcs.into_boxed_slice(),
        });
        id
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PersPropNode {
    Empty,
    Leaf { block_idx: u32, vals: [u32; 8] },
    Branch { level: u8, left: u32, right: u32 },
}

enum PropOverrideStep {
    Eval(u32, u32),
    Combine {
        key: (u32, u32),
        level: u8,
        b: u32,
        lb: u32,
        rb: u32,
        o: u32,
        lo: u32,
        ro: u32,
    },
}

enum PropUnionStep {
    Eval {
        level: u8,
        roots: Vec<u32>,
    },
    Combine {
        level: u8,
        pair_key: Option<(u32, u32)>,
    },
}

/// Zero-recursion persistent binary radix trie over `0..num_accessor_props`
/// (`8`-slot leaves, `height <= 16`, mapping `prop_slot -> decl_entry_id`; `#146`).
#[derive(Debug)]
struct PersPropMapArena {
    height: u8,
    nodes: Vec<PersPropNode>,
    override_memo: DetHashMap<(u32, u32), u32>,
    union_pair_memo: DetHashMap<(u32, u32), u32>,
}

impl PersPropMapArena {
    fn new(num_props: usize) -> Self {
        let num_blocks = num_props.div_ceil(8);
        let cap = num_blocks.max(1).next_power_of_two();
        let height = cap.trailing_zeros() as u8;
        Self {
            height,
            nodes: vec![PersPropNode::Empty],
            override_memo: DetHashMap::default(),
            union_pair_memo: DetHashMap::default(),
        }
    }

    #[cfg(test)]
    #[inline]
    fn node_count(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    fn node_len_u32(&self) -> u32 {
        self.nodes.len() as u32
    }

    #[inline]
    fn push_leaf(&mut self, block_idx: u32, vals: [u32; 8]) -> u32 {
        if vals == [0u32; 8] {
            return 0;
        }
        let id = self.nodes.len() as u32;
        self.nodes.push(PersPropNode::Leaf { block_idx, vals });
        id
    }

    #[inline]
    fn push_branch(&mut self, level: u8, left: u32, right: u32) -> u32 {
        if left == 0 && right == 0 {
            return 0;
        }
        let id = self.nodes.len() as u32;
        self.nodes.push(PersPropNode::Branch { level, left, right });
        id
    }

    fn get(&self, mut cur: u32, prop_slot: u32) -> u32 {
        if cur == 0 {
            return 0;
        }
        let block_idx = prop_slot >> 3;
        let lane = (prop_slot & 7) as usize;
        loop {
            match self.nodes[cur as usize] {
                PersPropNode::Empty => return 0,
                PersPropNode::Leaf {
                    block_idx: leaf_b,
                    vals,
                } => {
                    return if leaf_b == block_idx { vals[lane] } else { 0 };
                }
                PersPropNode::Branch { level, left, right } => {
                    let half = 1u32 << (level - 1);
                    cur = if (block_idx & half) == 0 { left } else { right };
                    if cur == 0 {
                        return 0;
                    }
                }
            }
        }
    }

    fn insert(&mut self, root: u32, transient_floor: u32, prop_slot: u32, entry_id: u32) -> u32 {
        if entry_id == 0 {
            return root;
        }
        let block_idx = prop_slot >> 3;
        let lane = (prop_slot & 7) as usize;
        let mut path: [(u8, bool, u32, u32); 32] = [(0, false, 0, 0); 32];
        let mut path_len = 0usize;
        let mut cur = root;
        let mut lvl = self.height;
        while lvl >= 1 {
            let go_right = (block_idx & (1u32 << (lvl - 1))) != 0;
            let (sibling, next_cur) = match self.nodes[cur as usize] {
                PersPropNode::Branch { left, right, .. } => {
                    if go_right {
                        (left, right)
                    } else {
                        (right, left)
                    }
                }
                _ => (0, 0),
            };
            path[path_len] = (lvl, go_right, sibling, cur);
            path_len += 1;
            cur = next_cur;
            lvl -= 1;
        }
        let mut vals = match self.nodes[cur as usize] {
            PersPropNode::Leaf { vals, .. } => vals,
            _ => [0u32; 8],
        };
        if vals[lane] == entry_id {
            return root;
        }
        vals[lane] = entry_id;
        let mut child = if cur >= transient_floor && cur != 0 {
            self.nodes[cur as usize] = PersPropNode::Leaf { block_idx, vals };
            cur
        } else {
            self.push_leaf(block_idx, vals)
        };
        while path_len > 0 {
            path_len -= 1;
            let (b_lvl, go_right, sibling, orig_id) = path[path_len];
            let (left, right) = if go_right {
                (sibling, child)
            } else {
                (child, sibling)
            };
            if orig_id >= transient_floor && orig_id != 0 {
                self.nodes[orig_id as usize] = PersPropNode::Branch {
                    level: b_lvl,
                    left,
                    right,
                };
                child = orig_id;
            } else {
                child = self.push_branch(b_lvl, left, right);
            }
        }
        child
    }

    #[inline]
    fn try_override_fast(&self, base: u32, over: u32) -> Option<u32> {
        if base == 0 {
            return Some(over);
        }
        if over == 0 || base == over {
            return Some(base);
        }
        self.override_memo.get(&(base, over)).copied()
    }

    fn merge_override(&mut self, base_root: u32, over_root: u32) -> u32 {
        if let Some(fast) = self.try_override_fast(base_root, over_root) {
            return fast;
        }
        let mut stack = vec![PropOverrideStep::Eval(base_root, over_root)];
        let mut vals: Vec<u32> = Vec::new();
        while let Some(step) = stack.pop() {
            match step {
                PropOverrideStep::Eval(b, o) => {
                    if let Some(fast) = self.try_override_fast(b, o) {
                        vals.push(fast);
                        continue;
                    }
                    match (self.nodes[b as usize], self.nodes[o as usize]) {
                        (
                            PersPropNode::Leaf {
                                block_idx,
                                vals: vb,
                            },
                            PersPropNode::Leaf { vals: vo, .. },
                        ) => {
                            let mut out = [0u32; 8];
                            for k in 0..8 {
                                out[k] = if vo[k] != 0 { vo[k] } else { vb[k] };
                            }
                            let id = if out == vb {
                                b
                            } else if out == vo {
                                o
                            } else {
                                self.push_leaf(block_idx, out)
                            };
                            self.override_memo.insert((b, o), id);
                            vals.push(id);
                        }
                        (
                            PersPropNode::Branch {
                                level,
                                left: lb,
                                right: rb,
                            },
                            PersPropNode::Branch {
                                left: lo,
                                right: ro,
                                ..
                            },
                        ) => {
                            stack.push(PropOverrideStep::Combine {
                                key: (b, o),
                                level,
                                b,
                                lb,
                                rb,
                                o,
                                lo,
                                ro,
                            });
                            stack.push(PropOverrideStep::Eval(rb, ro));
                            stack.push(PropOverrideStep::Eval(lb, lo));
                        }
                        _ => vals.push(o),
                    }
                }
                PropOverrideStep::Combine {
                    key,
                    level,
                    b,
                    lb,
                    rb,
                    o,
                    lo,
                    ro,
                } => {
                    let right = vals.pop().unwrap_or(0);
                    let left = vals.pop().unwrap_or(0);
                    let id = if left == lb && right == rb {
                        b
                    } else if left == lo && right == ro {
                        o
                    } else {
                        self.push_branch(level, left, right)
                    };
                    self.override_memo.insert(key, id);
                    vals.push(id);
                }
            }
        }
        vals.pop().unwrap_or(0)
    }

    fn merge_union_many(
        &mut self,
        initial_roots: &[u32],
        filter_maximal: bool,
        decl_arena: &mut AccessorDeclArena,
        static_types: &StaticTypeIndex,
    ) -> u32 {
        let mut active: Vec<u32> = initial_roots.iter().copied().filter(|&r| r != 0).collect();
        active.sort_unstable();
        active.dedup();
        match active.as_slice() {
            [] => return 0,
            [only] => return *only,
            _ => {}
        }

        let mut stack = vec![PropUnionStep::Eval {
            level: self.height,
            roots: active,
        }];
        let mut vals: Vec<u32> = Vec::new();
        let mut lane_entries: Vec<u32> = Vec::new();
        let mut combined_decls: Vec<(ClassId, FuncId)> = Vec::new();

        while let Some(step) = stack.pop() {
            match step {
                PropUnionStep::Eval { level, mut roots } => {
                    roots.retain(|&r| r != 0);
                    roots.sort_unstable();
                    roots.dedup();
                    if roots.is_empty() {
                        vals.push(0);
                        continue;
                    }
                    if roots.len() == 1 {
                        vals.push(roots[0]);
                        continue;
                    }
                    let pair_key =
                        (filter_maximal && roots.len() == 2).then(|| (roots[0], roots[1]));
                    if let Some(pk) = pair_key
                        && let Some(&cached) = self.union_pair_memo.get(&pk)
                    {
                        vals.push(cached);
                        continue;
                    }
                    if level > 0 {
                        let mut left_roots = Vec::with_capacity(roots.len());
                        let mut right_roots = Vec::with_capacity(roots.len());
                        for &r in &roots {
                            if let PersPropNode::Branch { left, right, .. } = self.nodes[r as usize]
                            {
                                if left != 0 {
                                    left_roots.push(left);
                                }
                                if right != 0 {
                                    right_roots.push(right);
                                }
                            }
                        }
                        stack.push(PropUnionStep::Combine { level, pair_key });
                        stack.push(PropUnionStep::Eval {
                            level: level - 1,
                            roots: right_roots,
                        });
                        stack.push(PropUnionStep::Eval {
                            level: level - 1,
                            roots: left_roots,
                        });
                    } else {
                        let block_idx = match self.nodes[roots[0] as usize] {
                            PersPropNode::Leaf { block_idx, .. } => block_idx,
                            _ => 0,
                        };
                        let mut out_vals = [0u32; 8];
                        for (lane, dst_lane) in out_vals.iter_mut().enumerate() {
                            lane_entries.clear();
                            for &r in &roots {
                                if let PersPropNode::Leaf { vals: rv, .. } = self.nodes[r as usize]
                                    && rv[lane] != 0
                                {
                                    lane_entries.push(rv[lane]);
                                }
                            }
                            lane_entries.sort_unstable();
                            lane_entries.dedup();
                            *dst_lane = match lane_entries.as_slice() {
                                [] => 0,
                                [only] => *only,
                                many => {
                                    combined_decls.clear();
                                    for &eid in many {
                                        combined_decls.extend_from_slice(
                                            &decl_arena.entries[eid as usize].decls,
                                        );
                                    }
                                    combined_decls.sort_unstable();
                                    combined_decls.dedup();
                                    let kept = if filter_maximal && combined_decls.len() > 1 {
                                        static_types.retain_maximally_specific_candidates(
                                            &combined_decls,
                                            ArrayVariance::Covariant,
                                        )
                                    } else {
                                        combined_decls.clone()
                                    };
                                    decl_arena.intern_decls(kept)
                                }
                            };
                        }
                        let id = self.push_leaf(block_idx, out_vals);
                        if let Some(pk) = pair_key {
                            self.union_pair_memo.insert(pk, id);
                        }
                        vals.push(id);
                    }
                }
                PropUnionStep::Combine { level, pair_key } => {
                    let right = vals.pop().unwrap_or(0);
                    let left = vals.pop().unwrap_or(0);
                    let id = self.push_branch(level, left, right);
                    if let Some(pk) = pair_key {
                        self.union_pair_memo.insert(pk, id);
                    }
                    vals.push(id);
                }
            }
        }

        vals.pop().unwrap_or(0)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ClassAccessorRoots {
    getter_prop_root: u32,
    setter_prop_root: u32,
    all_getters_bit_root: u32,
    all_setters_bit_root: u32,
}

impl ClassAccessorRoots {
    #[inline]
    const fn is_empty(self) -> bool {
        self.getter_prop_root == 0
            && self.setter_prop_root == 0
            && self.all_getters_bit_root == 0
            && self.all_setters_bit_root == 0
    }
}

/// Module-wide structurally shared persistent static ArkTS accessor arena (`#146`).
#[derive(Debug)]
pub(crate) struct StaticAccessorArena {
    prop_sym_to_slot: DetHashMap<Sym, u32>,
    slot_to_func: Box<[FuncId]>,
    decl_entries: Box<[AccessorDeclEntry]>,
    prop_map_arena: PersPropMapArena,
    bit_arena: PersBitSetArena,
    class_roots: Box<[ClassAccessorRoots]>,
}

impl StaticAccessorArena {
    fn empty() -> Self {
        Self {
            prop_sym_to_slot: DetHashMap::default(),
            slot_to_func: Box::new([]),
            decl_entries: Box::new([]),
            prop_map_arena: PersPropMapArena::new(0),
            bit_arena: PersBitSetArena::new(0),
            class_roots: Box::new([]),
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn view_of(&self, canon_cid: ClassId) -> Option<StaticClassAccessorsView<'_>> {
        let roots = *self.class_roots.get(canon_cid.index())?;
        (!roots.is_empty()).then_some(StaticClassAccessorsView { arena: self, roots })
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn node_counts(&self) -> (usize, usize) {
        (
            self.prop_map_arena.node_count(),
            self.bit_arena.node_count(),
        )
    }
}

/// Zero-allocation borrowed view of a canonical [`ClassId`]'s inherited static
/// ArkTS getters and setters backed by [`StaticAccessorArena`] (`#146`).
#[derive(Clone, Copy)]
pub(crate) struct StaticClassAccessorsView<'a> {
    arena: &'a StaticAccessorArena,
    roots: ClassAccessorRoots,
}

impl<'a> StaticClassAccessorsView<'a> {
    #[inline]
    #[must_use]
    pub(crate) fn getters_for(self, prop: Sym) -> &'a [FuncId] {
        let Some(&prop_slot) = self.arena.prop_sym_to_slot.get(&prop) else {
            return &[];
        };
        let entry_id = self
            .arena
            .prop_map_arena
            .get(self.roots.getter_prop_root, prop_slot);
        if entry_id == 0 {
            &[]
        } else {
            &self.arena.decl_entries[entry_id as usize].funcs
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn setters_for(self, prop: Sym) -> &'a [FuncId] {
        let Some(&prop_slot) = self.arena.prop_sym_to_slot.get(&prop) else {
            return &[];
        };
        let entry_id = self
            .arena
            .prop_map_arena
            .get(self.roots.setter_prop_root, prop_slot);
        if entry_id == 0 {
            &[]
        } else {
            &self.arena.decl_entries[entry_id as usize].funcs
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn all_getters(self) -> Vec<FuncId> {
        self.arena
            .bit_arena
            .collect_mapped_funcs(self.roots.all_getters_bit_root, &self.arena.slot_to_func)
    }

    #[inline]
    #[must_use]
    pub(crate) fn all_setters(self) -> Vec<FuncId> {
        self.arena
            .bit_arena
            .collect_mapped_funcs(self.roots.all_setters_bit_root, &self.arena.slot_to_func)
    }
}

#[derive(Default)]
struct DirectStaticAccessors {
    getters: Vec<(u32, Vec<(ClassId, FuncId)>)>,
    setters: Vec<(u32, Vec<(ClassId, FuncId)>)>,
    all_getters: Vec<FuncId>,
    all_setters: Vec<FuncId>,
}

impl DirectStaticAccessors {
    #[inline]
    fn is_empty(&self) -> bool {
        self.all_getters.is_empty() && self.all_setters.is_empty()
    }

    fn push_getter(&mut self, prop_slot: u32, pair: (ClassId, FuncId)) {
        for (slot, list) in &mut self.getters {
            if *slot == prop_slot {
                list.push(pair);
                return;
            }
        }
        self.getters.push((prop_slot, vec![pair]));
    }

    fn push_setter(&mut self, prop_slot: u32, pair: (ClassId, FuncId)) {
        for (slot, list) in &mut self.setters {
            if *slot == prop_slot {
                list.push(pair);
                return;
            }
        }
        self.setters.push((prop_slot, vec![pair]));
    }
}

fn build_static_hierarchy_and_accessors(
    module: &Module,
    static_types: &StaticTypeIndex,
    canon_table: &[ClassId],
) -> (Box<[bool]>, StaticAccessorArena, bool, bool) {
    let n_classes = module.classes.len();
    if n_classes == 0 {
        return (Box::new([]), StaticAccessorArena::empty(), false, false);
    }

    let mut canon_parents: Vec<Vec<ClassId>> = vec![Vec::new(); n_classes];
    let mut direct_acc: Vec<DirectStaticAccessors> = (0..n_classes)
        .map(|_| DirectStaticAccessors::default())
        .collect();
    let mut prop_sym_to_slot: DetHashMap<Sym, u32> = DetHashMap::default();
    let mut accessor_funcs: Vec<FuncId> = Vec::new();
    let mut sym_byte_map = ExactSymByteMap::new();
    let mut any_direct_getter = false;
    let mut any_direct_setter = false;

    let mut alloc_prop_slot = |sym: Sym| -> u32 {
        let next = prop_sym_to_slot.len() as u32;
        *prop_sym_to_slot.entry(sym).or_insert(next)
    };

    for (ci, cls) in module.classes.iter().enumerate() {
        let cid = ClassId::new(ci as u32);
        let canon_owner = canonicalize_class_id_in(cid, canon_table);
        let parents = &mut canon_parents[canon_owner.index()];
        if let Some(raw_sup) = cls.super_class {
            let sup = canonicalize_class_id_in(raw_sup, canon_table);
            if sup != canon_owner && sup.index() < n_classes {
                parents.push(sup);
            }
        }
        for &raw_iface in &cls.interfaces {
            let icid = canonicalize_class_id_in(raw_iface, canon_table);
            if icid != canon_owner && icid.index() < n_classes {
                parents.push(icid);
            }
        }

        for &mfid in &cls.methods {
            let Some(fd) = module.func(mfid) else {
                continue;
            };
            if fd.modifiers.contains(Modifiers::STATIC)
                || fd.kind == FunctionKind::Constructor
                || module.sym.resolve(fd.name) == Some("<ctor>")
                || crate::module_link::is_singleton_init_func(module, fd)
            {
                continue;
            }
            if is_static_arkts_setter(module, fd) {
                any_direct_setter = true;
                accessor_funcs.push(mfid);
                let name_slot = alloc_prop_slot(fd.name);
                let stripped_slot = sym_byte_map
                    .stripped_accessor_prop_sym(module, fd.name, b"%%set-")
                    .filter(|&ps| ps != fd.name)
                    .map(&mut alloc_prop_slot);
                let dst = &mut direct_acc[canon_owner.index()];
                dst.all_setters.push(mfid);
                dst.push_setter(name_slot, (canon_owner, mfid));
                if let Some(ps_slot) = stripped_slot {
                    dst.push_setter(ps_slot, (canon_owner, mfid));
                }
            } else if is_static_arkts_getter(module, fd) {
                any_direct_getter = true;
                accessor_funcs.push(mfid);
                let name_slot = alloc_prop_slot(fd.name);
                let stripped_slot = sym_byte_map
                    .stripped_accessor_prop_sym(module, fd.name, b"%%get-")
                    .filter(|&ps| ps != fd.name)
                    .map(&mut alloc_prop_slot);
                let dst = &mut direct_acc[canon_owner.index()];
                dst.all_getters.push(mfid);
                dst.push_getter(name_slot, (canon_owner, mfid));
                if let Some(ps_slot) = stripped_slot {
                    dst.push_getter(ps_slot, (canon_owner, mfid));
                }
            }
        }
    }

    let mut seen_cls_stamp: Vec<u32> = vec![0u32; n_classes];
    let mut cur_cls_stamp: u32 = 0;
    for (co, parents) in canon_parents.iter_mut().enumerate() {
        if parents.len() > 1 {
            let stamp = next_seen_stamp(&mut seen_cls_stamp, &mut cur_cls_stamp);
            seen_cls_stamp[co] = stamp;
            parents.retain(|&p| {
                if seen_cls_stamp[p.index()] != stamp {
                    seen_cls_stamp[p.index()] = stamp;
                    true
                } else {
                    false
                }
            });
        }
    }

    let sccs = erek_ir::tarjan_scc(n_classes, |u| {
        canon_parents[u as usize].iter().map(|c| c.raw())
    });

    let mut open_ext = vec![false; n_classes];
    let mut any_open_ext_non_root = false;
    for comp in &sccs {
        let mut comp_open = false;
        for &u_raw in comp {
            let u = ClassId::new(u_raw);
            if module.class(u).is_none_or(|c| c.is_external()) {
                comp_open = true;
                if !static_types.is_object_root(u) {
                    any_open_ext_non_root = true;
                }
            } else {
                for &p in &canon_parents[u.index()] {
                    if !static_types.is_object_root(p) && open_ext[p.index()] {
                        comp_open = true;
                        any_open_ext_non_root = true;
                        break;
                    }
                }
            }
        }
        for &u_raw in comp {
            open_ext[u_raw as usize] = comp_open;
        }
    }

    // Ensure non-canonical stubs mirror their canonical representative's flag unless external themselves.
    for ci in 0..n_classes {
        let cid = ClassId::new(ci as u32);
        let canon = canonicalize_class_id_in(cid, canon_table);
        if canon.index() < n_classes && open_ext[canon.index()] {
            open_ext[ci] = true;
        }
    }

    if !any_direct_getter && !any_direct_setter {
        return (
            open_ext.into_boxed_slice(),
            StaticAccessorArena::empty(),
            any_open_ext_non_root,
            any_open_ext_non_root,
        );
    }

    accessor_funcs.sort_unstable();
    accessor_funcs.dedup();
    let mut func_to_slot: DetHashMap<FuncId, u32> =
        DetHashMap::with_capacity_and_hasher(accessor_funcs.len(), Default::default());
    for (slot_idx, &fid) in accessor_funcs.iter().enumerate() {
        func_to_slot.insert(fid, slot_idx as u32);
    }

    let num_props = prop_sym_to_slot.len();
    let mut decl_arena = AccessorDeclArena::new();
    let mut prop_map_arena = PersPropMapArena::new(num_props);
    let mut bit_arena = PersBitSetArena::new(accessor_funcs.len().div_ceil(64));
    let mut class_roots = vec![ClassAccessorRoots::default(); n_classes];
    let mut iface_parents: Vec<ClassId> = Vec::new();
    let mut iface_get_roots: Vec<u32> = Vec::new();
    let mut iface_set_roots: Vec<u32> = Vec::new();

    for comp in &sccs {
        if comp.len() == 1 {
            let ci = comp[0] as usize;
            let cid = ClassId::new(ci as u32);
            let Some(cls) = module.class(cid) else {
                continue;
            };
            let is_iface = cls.modifiers.contains(Modifiers::INTERFACE);
            let sup_cid = (!is_iface)
                .then_some(cls.super_class)
                .flatten()
                .map(|s| canonicalize_class_id_in(s, canon_table))
                .filter(|&s| s != cid && s.index() < n_classes);
            let sup_roots = sup_cid.map(|s| class_roots[s.index()]).unwrap_or_default();

            iface_parents.clear();
            let stamp = next_seen_stamp(&mut seen_cls_stamp, &mut cur_cls_stamp);
            seen_cls_stamp[ci] = stamp;
            if let Some(s) = sup_cid {
                seen_cls_stamp[s.index()] = stamp;
            }
            if is_iface && let Some(raw_isup) = cls.super_class {
                let isup = canonicalize_class_id_in(raw_isup, canon_table);
                if isup.index() < n_classes
                    && seen_cls_stamp[isup.index()] != stamp
                    && module
                        .class(isup)
                        .is_some_and(|c| c.modifiers.contains(Modifiers::INTERFACE))
                {
                    seen_cls_stamp[isup.index()] = stamp;
                    iface_parents.push(isup);
                }
            }
            for &p in &canon_parents[ci] {
                if seen_cls_stamp[p.index()] != stamp {
                    seen_cls_stamp[p.index()] = stamp;
                    iface_parents.push(p);
                }
            }

            let any_iface_acc = iface_parents
                .iter()
                .any(|&ip| !class_roots[ip.index()].is_empty());

            if direct_acc[ci].is_empty() && !any_iface_acc {
                class_roots[ci] = sup_roots;
                continue;
            }

            let (mut getter_prop_root, mut setter_prop_root, mut get_bits, mut set_bits) =
                if any_iface_acc {
                    iface_get_roots.clear();
                    iface_set_roots.clear();
                    let mut g_bits = sup_roots.all_getters_bit_root;
                    let mut s_bits = sup_roots.all_setters_bit_root;
                    for &ip in &iface_parents {
                        let ir = class_roots[ip.index()];
                        if ir.getter_prop_root != 0 {
                            iface_get_roots.push(ir.getter_prop_root);
                        }
                        if ir.setter_prop_root != 0 {
                            iface_set_roots.push(ir.setter_prop_root);
                        }
                        g_bits = bit_arena.or(g_bits, ir.all_getters_bit_root);
                        s_bits = bit_arena.or(s_bits, ir.all_setters_bit_root);
                    }
                    let iface_get = prop_map_arena.merge_union_many(
                        &iface_get_roots,
                        true,
                        &mut decl_arena,
                        static_types,
                    );
                    let iface_set = prop_map_arena.merge_union_many(
                        &iface_set_roots,
                        true,
                        &mut decl_arena,
                        static_types,
                    );
                    let g_root =
                        prop_map_arena.merge_override(iface_get, sup_roots.getter_prop_root);
                    let s_root =
                        prop_map_arena.merge_override(iface_set, sup_roots.setter_prop_root);
                    (g_root, s_root, g_bits, s_bits)
                } else {
                    (
                        sup_roots.getter_prop_root,
                        sup_roots.setter_prop_root,
                        sup_roots.all_getters_bit_root,
                        sup_roots.all_setters_bit_root,
                    )
                };

            let own = &mut direct_acc[ci];
            if !own.getters.is_empty() {
                let floor = prop_map_arena.node_len_u32();
                for (prop_slot, decls) in std::mem::take(&mut own.getters) {
                    let eid = decl_arena.intern_decls(decls);
                    getter_prop_root =
                        prop_map_arena.insert(getter_prop_root, floor, prop_slot, eid);
                }
            }
            if !own.setters.is_empty() {
                let floor = prop_map_arena.node_len_u32();
                for (prop_slot, decls) in std::mem::take(&mut own.setters) {
                    let eid = decl_arena.intern_decls(decls);
                    setter_prop_root =
                        prop_map_arena.insert(setter_prop_root, floor, prop_slot, eid);
                }
            }
            for &fid in &own.all_getters {
                if let Some(&f_slot) = func_to_slot.get(&fid) {
                    get_bits = bit_arena.set_bit(get_bits, f_slot);
                }
            }
            for &fid in &own.all_setters {
                if let Some(&f_slot) = func_to_slot.get(&fid) {
                    set_bits = bit_arena.set_bit(set_bits, f_slot);
                }
            }

            class_roots[ci] = ClassAccessorRoots {
                getter_prop_root,
                setter_prop_root,
                all_getters_bit_root: get_bits,
                all_setters_bit_root: set_bits,
            };
        } else {
            let stamp = next_seen_stamp(&mut seen_cls_stamp, &mut cur_cls_stamp);
            for &u_raw in comp {
                seen_cls_stamp[u_raw as usize] = stamp;
            }
            iface_get_roots.clear();
            iface_set_roots.clear();
            let mut get_bits = 0u32;
            let mut set_bits = 0u32;
            let mut own_get_root = 0u32;
            let mut own_set_root = 0u32;
            let own_get_floor = prop_map_arena.node_len_u32();
            let mut comp_own_getters: BTreeMap<u32, Vec<(ClassId, FuncId)>> = BTreeMap::new();
            let mut comp_own_setters: BTreeMap<u32, Vec<(ClassId, FuncId)>> = BTreeMap::new();

            for &u_raw in comp {
                let ui = u_raw as usize;
                for &p in &canon_parents[ui] {
                    if seen_cls_stamp[p.index()] != stamp {
                        let pr = class_roots[p.index()];
                        if pr.getter_prop_root != 0 {
                            iface_get_roots.push(pr.getter_prop_root);
                        }
                        if pr.setter_prop_root != 0 {
                            iface_set_roots.push(pr.setter_prop_root);
                        }
                        get_bits = bit_arena.or(get_bits, pr.all_getters_bit_root);
                        set_bits = bit_arena.or(set_bits, pr.all_setters_bit_root);
                    }
                }
                let own = &mut direct_acc[ui];
                for (prop_slot, decls) in std::mem::take(&mut own.getters) {
                    comp_own_getters.entry(prop_slot).or_default().extend(decls);
                }
                for (prop_slot, decls) in std::mem::take(&mut own.setters) {
                    comp_own_setters.entry(prop_slot).or_default().extend(decls);
                }
                for &fid in &own.all_getters {
                    if let Some(&f_slot) = func_to_slot.get(&fid) {
                        get_bits = bit_arena.set_bit(get_bits, f_slot);
                    }
                }
                for &fid in &own.all_setters {
                    if let Some(&f_slot) = func_to_slot.get(&fid) {
                        set_bits = bit_arena.set_bit(set_bits, f_slot);
                    }
                }
            }

            for (prop_slot, decls) in comp_own_getters {
                let eid = decl_arena.intern_decls(decls);
                own_get_root = prop_map_arena.insert(own_get_root, own_get_floor, prop_slot, eid);
            }
            let own_set_floor = prop_map_arena.node_len_u32();
            for (prop_slot, decls) in comp_own_setters {
                let eid = decl_arena.intern_decls(decls);
                own_set_root = prop_map_arena.insert(own_set_root, own_set_floor, prop_slot, eid);
            }
            if own_get_root != 0 {
                iface_get_roots.push(own_get_root);
            }
            if own_set_root != 0 {
                iface_set_roots.push(own_set_root);
            }
            let getter_prop_root = prop_map_arena.merge_union_many(
                &iface_get_roots,
                false,
                &mut decl_arena,
                static_types,
            );
            let setter_prop_root = prop_map_arena.merge_union_many(
                &iface_set_roots,
                false,
                &mut decl_arena,
                static_types,
            );
            let shared_roots = ClassAccessorRoots {
                getter_prop_root,
                setter_prop_root,
                all_getters_bit_root: get_bits,
                all_setters_bit_root: set_bits,
            };
            for &u_raw in comp {
                class_roots[u_raw as usize] = shared_roots;
            }
        }
    }

    for ci in 0..n_classes {
        if class_roots[ci].is_empty() {
            let canon = canonicalize_class_id_in(ClassId::new(ci as u32), canon_table);
            if canon.index() < n_classes {
                class_roots[ci] = class_roots[canon.index()];
            }
        }
    }

    let arena = StaticAccessorArena {
        prop_sym_to_slot,
        slot_to_func: accessor_funcs.into_boxed_slice(),
        decl_entries: decl_arena.entries.into_boxed_slice(),
        prop_map_arena,
        bit_arena,
        class_roots: class_roots.into_boxed_slice(),
    };

    (
        open_ext.into_boxed_slice(),
        arena,
        any_direct_getter || any_open_ext_non_root,
        any_direct_setter || any_open_ext_non_root,
    )
}

/// Pre-indexed [`StaticTypeIndex`], canonical static class-redirect table,
/// inherited static ArkTS accessor tables, structural `u128` module digest, and
/// `std.core.Null` (`StaticNominalRole::NullType`) [`ClassId`] shared across
/// [`crate::callgraph::CallGraph`], [`crate::dataflow::alias::Rung1AliasOracle`],
/// and [`crate::dataflow::pta`] so a full analysis pipeline builds
/// [`StaticTypeIndex`] once (`#146`).
#[derive(Debug)]
pub(crate) struct SharedStaticTypeTables {
    pub(crate) static_types: Arc<StaticTypeIndex>,
    pub(crate) canonical_static_record: Arc<[ClassId]>,
    pub(crate) null_type_class: Option<ClassId>,
    pub(crate) canonical_ets_null_site: CanonicalEtsNullSite,
    pub(crate) module_digest: u128,
    open_external_hierarchy: Box<[bool]>,
    static_accessors: StaticAccessorArena,
    pub(crate) any_static_getter_or_open_ext: bool,
    pub(crate) any_static_setter_or_open_ext: bool,
}

impl SharedStaticTypeTables {
    #[must_use]
    pub(crate) fn build(module: &Module) -> Arc<Self> {
        Self::build_with_digest(module, compute_module_static_digest(module))
    }

    #[must_use]
    pub(crate) fn build_with_digest(module: &Module, module_digest: u128) -> Arc<Self> {
        let static_types = Arc::new(StaticTypeIndex::build(module));
        let canonical_static_record: Arc<[ClassId]> = build_canonical_static_records(module).into();
        let mut null_type_class: Option<ClassId> = None;
        for ci in 0..module.classes.len() {
            let cid = ClassId::new(ci as u32);
            if static_types.is_null_type(cid) {
                let canon = canonical_static_record
                    .get(cid.index())
                    .copied()
                    .unwrap_or(cid);
                null_type_class = Some(canon);
                if module.class(canon).is_some_and(|c| !c.is_external()) {
                    break;
                }
            }
        }
        let canonical_ets_null_site = CanonicalEtsNullSite::of_module(module);
        let (
            open_external_hierarchy,
            static_accessors,
            any_static_getter_or_open_ext,
            any_static_setter_or_open_ext,
        ) = build_static_hierarchy_and_accessors(module, &static_types, &canonical_static_record);
        Arc::new(Self {
            static_types,
            canonical_static_record,
            null_type_class,
            canonical_ets_null_site,
            module_digest,
            open_external_hierarchy,
            static_accessors,
            any_static_getter_or_open_ext,
            any_static_setter_or_open_ext,
        })
    }

    #[inline]
    #[must_use]
    pub(crate) fn has_open_external_hierarchy(&self, canon_cid: ClassId) -> bool {
        self.open_external_hierarchy
            .get(canon_cid.index())
            .copied()
            .unwrap_or(true)
    }

    #[inline]
    #[must_use]
    pub(crate) fn static_accessors_of(
        &self,
        canon_cid: ClassId,
    ) -> Option<StaticClassAccessorsView<'_>> {
        self.static_accessors.view_of(canon_cid)
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn accessor_arena_node_counts(&self) -> (usize, usize) {
        self.static_accessors.node_counts()
    }
}

/// Resolve the canonical `std.core.Null` (`StaticNominalRole::NullType`) [`ClassId`]
/// materialized by an [`Op::EtsNullValue`] instruction (`#146`).
///
/// Honors `result_val`'s `Ty::Static(StaticTy::Reference(rcid))` annotation **only**
/// when `static_types.is_null_type(canon_rcid)` is `true` (preferring an internal
/// `null_type_class` when `canon_rcid` is external), and otherwise uses the
/// module's indexed `null_type_class` so widened SSA annotations (`Object` or a
/// union) never misclassify the `std.core.Null` singleton as an `Object` instance.
#[inline]
#[must_use]
pub(crate) fn resolve_ets_null_value_class(
    module: &Module,
    result_val: Option<ValueId>,
    static_types: &StaticTypeIndex,
    canon_table: &[ClassId],
    null_type_class: Option<ClassId>,
) -> Option<ClassId> {
    if let Some(vid) = result_val
        && let Some(Ty::Static(StaticTy::Reference(rcid))) = module.value(vid).map(|v| &v.ty)
    {
        let canon = canon_table.get(rcid.index()).copied().unwrap_or(*rcid);
        if static_types.is_null_type(canon) {
            if module.class(canon).is_some_and(|c| !c.is_external()) {
                return Some(canon);
            }
            return null_type_class.or(Some(canon));
        }
    }
    null_type_class
}

/// Deterministic identifier of an indexed `DefineClass` / `DefineSendableClass` site.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct ClassDefId(u32);

impl ClassDefId {
    fn index(self) -> usize {
        self.0 as usize
    }
}

/// Bounded value-provenance fact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Prov {
    /// Class constructor / static receiver object.
    ClassObj(ClassDefId),
    /// Exact constructed instance of a class (`NewObject`, `NewArray`, `new Cls()`).
    ClassInst(ClassDefId),
    /// Instance of `ClassDefId` or any transitive subtype/implementor (static-type cone).
    ConeInst(ClassDefId),
    /// Object literal allocated at `InstId` (`Op::AllocObject`).
    ObjLit(InstId),
    /// Direct callable function body.
    Callable(FuncId),
    /// ES module namespace object for internal record `ClassId`.
    ModuleNs(ClassId),
}

/// Indexed class metadata from `Op::DefineClass` / `Op::DefineSendableClass`,
/// static `ClassData` records, and same-function prototype/static attachments.
#[derive(Clone, Debug)]
struct ClassDef {
    ctor: Option<FuncId>,
    enclosing_func: Option<FuncId>,
    static_record: Option<ClassId>,
    heritage: Option<ValueId>,
    is_sendable: bool,
    super_classes: Vec<ClassDefId>,
    sub_classes: Vec<ClassDefId>,
    instance_methods: BTreeMap<Sym, Vec<FuncId>>,
    static_methods: BTreeMap<Sym, Vec<FuncId>>,
    instance_getters: BTreeMap<Sym, Vec<FuncId>>,
    static_getters: BTreeMap<Sym, Vec<FuncId>>,
    instance_setters: BTreeMap<Sym, Vec<FuncId>>,
    static_setters: BTreeMap<Sym, Vec<FuncId>>,
}

/// Indexed property entries on an `Op::AllocObject` literal.
#[derive(Clone, Debug, Default)]
struct ObjLitProp {
    /// Methods declared directly in `Const::ObjectLiteral`.
    methods: Vec<FuncId>,
    /// Values stored via `StoreProp` / `StoreOwnPropName` / `DefineMethod`.
    stores: Vec<(FuncId, ValueId)>,
}

type EnvStack = Vec<Vec<InstId>>;
type ClassSliceCacheMap = HashMap<ClassId, Rc<[ClassId]>>;
type ChaVirtualCacheMap = HashMap<(ClassId, FuncId), (Rc<[FuncId]>, bool)>;
type ChaNamedCacheMap = HashMap<(ClassId, Sym, Option<usize>), (Rc<[FuncId]>, bool)>;
type ExpandedUnionCacheMap = HashMap<ClassId, Rc<ExpandedUnionArms>>;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct DualEnvStack {
    plain: EnvStack,
    sendable: EnvStack,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct ClassSymKey {
    class_id: ClassDefId,
    prop: Sym,
}

impl DetKey for ClassSymKey {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ChaGroupOwner {
    class_id: ClassDefId,
    is_static: bool,
}

impl Default for ChaGroupOwner {
    fn default() -> Self {
        Self {
            class_id: ClassDefId(0),
            is_static: false,
        }
    }
}

const MAX_CHA_GROUP_OWNERS: usize = MAX_PROV_SET + 1;

#[derive(Clone, Copy, Debug, Default)]
struct ChaGroupOwnerSummary {
    owners: [ChaGroupOwner; MAX_CHA_GROUP_OWNERS],
    len: u8,
    overflow: bool,
    first_sendable: Option<ClassDefId>,
}

impl ChaGroupOwnerSummary {
    fn record(&mut self, class_id: ClassDefId, is_static: bool, is_sendable: bool) {
        if is_sendable && self.first_sendable.is_none() {
            self.first_sendable = Some(class_id);
        }
        let candidate = ChaGroupOwner {
            class_id,
            is_static,
        };
        if self.as_slice().contains(&candidate) {
            return;
        }
        if usize::from(self.len) < MAX_CHA_GROUP_OWNERS {
            self.owners[usize::from(self.len)] = candidate;
            self.len += 1;
        }
        if usize::from(self.len) > MAX_PROV_SET {
            self.overflow = true;
        }
    }

    #[inline]
    fn as_slice(&self) -> &[ChaGroupOwner] {
        &self.owners[..usize::from(self.len)]
    }
}

/// Whole-module class hierarchy, lexical-slot, and bounded field/return index.
pub(crate) struct ClassHierarchyIndex<'m> {
    module: &'m Module,
    links: &'m ModuleLinkTable,
    reactive: &'m ReactiveModelIndex,
    shared_static_tables: Arc<SharedStaticTypeTables>,
    static_types: Arc<StaticTypeIndex>,
    null_type_class: Option<ClassId>,
    classes: Vec<ClassDef>,
    shared_accessor_groups: Vec<SharedAccessorGroup>,
    shared_group_getter_returns: Vec<BTreeSet<Prov>>,
    shared_inst_getters: DetHashMap<ClassSymKey, Vec<u32>>,
    shared_static_getters: DetHashMap<ClassSymKey, Vec<u32>>,
    class_by_inst: Vec<Option<ClassDefId>>,
    class_def_inst: Vec<Option<InstId>>,
    record_to_class_def: Vec<Option<ClassDefId>>,
    canonical_static_record: Arc<[ClassId]>,
    ctor_to_classes: Vec<Vec<ClassDefId>>,
    method_owner: Vec<Vec<(ClassDefId, bool)>>,
    super_owner: Vec<Vec<(ClassDefId, bool)>>,
    this_param_of: Vec<Option<ValueId>>,
    func_obj_param_of: Vec<Option<ValueId>>,
    enclosing_sendable_class: Vec<Option<ClassDefId>>,
    obj_lits: BTreeMap<(InstId, Sym), ObjLitProp>,
    get_lex_sites: HashMap<InstId, Vec<InstId>>,
    lex_stores: HashMap<(InstId, u16), Vec<(FuncId, ValueId)>>,
    instance_fields: HashMap<(ClassDefId, Sym), BTreeSet<Prov>>,
    static_fields: HashMap<(ClassDefId, Sym), BTreeSet<Prov>>,
    static_class_fields: HashMap<(Sym, Sym), BTreeSet<Prov>>,
    unsealed_instance_field_names: HashSet<Sym>,
    unsealed_static_class_fields: HashSet<(Sym, Sym)>,
    func_returns: Vec<BTreeSet<Prov>>,
    func_returns_complete: Vec<bool>,
    prov_converged: bool,
    static_cone_cache: RefCell<ClassSliceCacheMap>,
    cha_virtual_cache: RefCell<ChaVirtualCacheMap>,
    cha_named_cache: RefCell<ChaNamedCacheMap>,
    expanded_union_cache: RefCell<ExpandedUnionCacheMap>,
    expanded_union_cached_arms: Cell<usize>,
}

enum LexAccessKind {
    Put {
        func: FuncId,
        level: u16,
        slot: u16,
        value: ValueId,
        sendable: bool,
    },
    Get {
        level: u16,
        sendable: bool,
    },
}

enum FrameCont {
    Root,
    LoadProp { name: Sym },
    Call { kind: CallKind },
    CheckCast { target: ClassId },
    CallVirt { callee: FuncId },
    EtsCallByName { method: Sym, explicit_arity: usize },
}

struct EvalFrame {
    origin: Option<(FuncId, ValueId)>,
    work: Vec<(FuncId, ValueId)>,
    visited: HashSet<(FuncId, ValueId)>,
    out: BTreeSet<Prov>,
    truncated: bool,
    incomplete: bool,
    cont: FrameCont,
}

impl<'m> ClassHierarchyIndex<'m> {
    /// Construct the class/prototype/field/lexical-slot index over `module`
    /// reusing a precomputed [`ReactiveModelIndex`].
    pub(crate) fn build_with_reactive(
        module: &'m Module,
        links: &'m ModuleLinkTable,
        reactive: &'m ReactiveModelIndex,
    ) -> Self {
        Self::build_with_reactive_and_prov_rounds(module, links, reactive, PROV_ROUNDS)
    }

    pub(crate) fn build_with_reactive_and_prov_rounds(
        module: &'m Module,
        links: &'m ModuleLinkTable,
        reactive: &'m ReactiveModelIndex,
        prov_rounds: usize,
    ) -> Self {
        let num_funcs = module.functions.len();
        let num_insts = module.insts.len();

        let mut this_param_of = vec![None; num_funcs];
        let mut func_obj_param_of = vec![None; num_funcs];
        for fi in 0..num_funcs {
            let fid = FuncId::new(fi as u32);
            if let (Some(fd), Some(slots)) = (module.func(fid), frame_slots_of(module, fid)) {
                if let Some(idx) = slots.this_index() {
                    this_param_of[fi] = fd.params.get(idx).copied();
                }
                if slots.func {
                    func_obj_param_of[fi] = fd.params.first().copied();
                }
            }
        }

        let mut classes: Vec<ClassDef> = Vec::new();
        let mut class_by_inst: Vec<Option<ClassDefId>> = vec![None; num_insts];
        let mut class_def_inst: Vec<Option<InstId>> = Vec::new();
        let mut record_to_class_def: Vec<Option<ClassDefId>> = vec![None; module.classes.len()];
        let mut ctor_to_classes: Vec<Vec<ClassDefId>> = vec![Vec::new(); num_funcs];
        let mut method_owner: Vec<Vec<(ClassDefId, bool)>> = vec![Vec::new(); num_funcs];
        let mut enclosing_sendable_class: Vec<Option<ClassDefId>> = vec![None; num_funcs];
        let mut obj_lits: BTreeMap<(InstId, Sym), ObjLitProp> = BTreeMap::new();

        // Index static `ClassData` records (`super_class`, `interfaces`, static ArkTS classes).
        let shared_static_tables = SharedStaticTypeTables::build(module);
        let static_types = Arc::clone(&shared_static_tables.static_types);
        let canonical_static_record = Arc::clone(&shared_static_tables.canonical_static_record);
        let null_type_class = shared_static_tables.null_type_class;
        let referenced_static = collect_referenced_static_classes(
            module,
            &static_types,
            &canonical_static_record,
            null_type_class,
        );
        let mut has_owner_module_record = vec![false; module.classes.len()];
        for rec in &module.module_records {
            if let Some(ocid) = rec.owner_class
                && let Some(slot) = has_owner_module_record.get_mut(ocid.index())
            {
                *slot = true;
            }
        }
        let mut sym_byte_map = ExactSymByteMap::new();
        for (ci, cls_data) in module.classes.iter().enumerate() {
            let rcid = ClassId::new(ci as u32);
            if should_index_static_class(
                module,
                &static_types,
                rcid,
                cls_data,
                referenced_static[ci],
                has_owner_module_record[ci],
            ) {
                let cdef_id = index_static_class_data(
                    module,
                    rcid,
                    cls_data,
                    &mut classes,
                    &mut ctor_to_classes,
                    &mut method_owner,
                    &mut sym_byte_map,
                );
                class_def_inst.push(None);
                record_to_class_def[ci] = Some(cdef_id);
            }
        }

        // Collected during the single Pass-1 scan for Pass 1B, 1C, and Pass 2.
        let mut prop_stores: Vec<(FuncId, ValueId, Sym, ValueId)> = Vec::new();
        let mut static_field_stores: Vec<(FuncId, (Sym, Sym), ValueId)> = Vec::new();
        let mut unsealed_instance_field_names: HashSet<Sym> = HashSet::new();
        let mut unsealed_static_class_fields: HashSet<(Sym, Sym)> = HashSet::new();
        let mut define_methods: Vec<(FuncId, ValueId, Sym, ValueId)> = Vec::new();
        let mut return_values: Vec<(FuncId, ValueId)> = Vec::new();
        let mut func_has_return_val = vec![false; num_funcs];
        let mut func_has_incomplete_exit = vec![false; num_funcs];
        for (fi, f) in module.functions.iter().enumerate() {
            if f.is_bodyless() || f.blocks.is_empty() {
                func_has_incomplete_exit[fi] = true;
            }
        }
        let mut capture_sites_by_parent: Vec<Vec<(InstId, FuncId)>> = vec![Vec::new(); num_funcs];
        let mut child_funcs_of: Vec<Vec<FuncId>> = vec![Vec::new(); num_funcs];
        let mut has_env_mut_ops = vec![false; num_funcs];
        let mut any_ssa_env = false;
        let mut is_lex_or_cap = vec![false; num_insts];
        let mut func_lex_or_cap_insts: Vec<Vec<InstId>> = vec![Vec::new(); num_funcs];
        let mut lex_accesses: Vec<(InstId, LexAccessKind)> = Vec::new();

        // ── Pass 1A: Linear `(FuncId, BlockId, InstId)` scan ─────────────
        for (fi, f) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            for &b in &f.blocks {
                let Some(bb) = module.block(b) else {
                    continue;
                };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    let mut mark_lex_or_cap = false;
                    match &inst.op {
                        Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                            let is_sendable = matches!(inst.op, Op::DefineSendableClass(_));
                            mark_lex_or_cap = true;
                            let cid = index_class_def(
                                module,
                                fid,
                                cls,
                                is_sendable,
                                &mut classes,
                                &mut ctor_to_classes,
                                &mut method_owner,
                                &mut enclosing_sendable_class,
                                &mut capture_sites_by_parent[fi],
                                &mut child_funcs_of[fi],
                                iid,
                            );
                            class_def_inst.push(Some(iid));
                            if let Some(slot) = class_by_inst.get_mut(iid.index()) {
                                *slot = Some(cid);
                            }
                        }
                        Op::AllocObject { shape } => {
                            if let Some(ConstView::ObjectLiteral(entries)) =
                                module.consts.get(*shape)
                            {
                                for entry in entries {
                                    if let (
                                        Some(ConstView::String(k_sym)),
                                        Some(ConstView::MethodRef { func: mfid, .. }),
                                    ) = (
                                        module.consts.get(entry.key),
                                        module.consts.get(entry.value),
                                    ) {
                                        obj_lits
                                            .entry((iid, k_sym))
                                            .or_default()
                                            .methods
                                            .push(mfid);
                                    }
                                }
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
                        }
                        | Op::EtsStoreByName {
                            obj: object,
                            field: name,
                            val: value,
                        } => {
                            prop_stores.push((fid, *object, *name, *value));
                        }
                        Op::StoreField {
                            obj,
                            class,
                            field,
                            val,
                        } => {
                            if let Some(fname) = resolve_field_sym(module, *class, *field) {
                                prop_stores.push((fid, *obj, fname, *val));
                            }
                        }
                        Op::StoreStaticField { class, field, val } => {
                            if let Some(key) = canonical_static_field_key_with(
                                module,
                                *class,
                                *field,
                                &canonical_static_record,
                            ) {
                                static_field_stores.push((fid, key, *val));
                            }
                        }
                        Op::DefineMethod {
                            object, name, func, ..
                        } => {
                            define_methods.push((fid, *object, *name, *func));
                            if let Some(body) = peel_closure_func(module, *func) {
                                mark_lex_or_cap = true;
                                capture_sites_by_parent[fi].push((iid, body));
                                push_unique_func(&mut child_funcs_of[fi], body);
                            }
                        }
                        Op::DefineGetterSetterByValue { getter, setter, .. } => {
                            for &inner in [getter, setter] {
                                if let Some(body) = peel_closure_func(module, inner) {
                                    mark_lex_or_cap = true;
                                    capture_sites_by_parent[fi].push((iid, body));
                                    push_unique_func(&mut child_funcs_of[fi], body);
                                }
                            }
                        }
                        Op::DefineFunc { body, env, .. } => {
                            if matches!(env, erek_ir::EnvBase::Value(_)) {
                                any_ssa_env = true;
                            }
                            mark_lex_or_cap = true;
                            capture_sites_by_parent[fi].push((iid, *body));
                            push_unique_func(&mut child_funcs_of[fi], *body);
                        }
                        Op::AllocClosure { func }
                        | Op::CreateGenerator { func }
                        | Op::CreateAsyncGenerator { func } => {
                            if let Some(body) = peel_closure_func(module, *func) {
                                mark_lex_or_cap = true;
                                capture_sites_by_parent[fi].push((iid, body));
                                push_unique_func(&mut child_funcs_of[fi], body);
                            }
                        }
                        Op::NewLexEnv { parent, .. } | Op::NewLexEnvWithName { parent, .. } => {
                            has_env_mut_ops[fi] = true;
                            if matches!(parent, erek_ir::EnvBase::Value(_)) {
                                any_ssa_env = true;
                            }
                        }
                        Op::PopLexEnv => {
                            has_env_mut_ops[fi] = true;
                        }
                        Op::GetEnv { .. } => {
                            any_ssa_env = true;
                        }
                        Op::PutLexVar {
                            env,
                            level,
                            slot,
                            value,
                            kind,
                        } if *kind != LexEnvKind::Patch => {
                            if matches!(env, erek_ir::EnvBase::Value(_)) {
                                any_ssa_env = true;
                            }
                            mark_lex_or_cap = true;
                            lex_accesses.push((
                                iid,
                                LexAccessKind::Put {
                                    func: fid,
                                    level: *level,
                                    slot: *slot,
                                    value: *value,
                                    sendable: *kind == LexEnvKind::Sendable,
                                },
                            ));
                        }
                        Op::GetLexVar {
                            env, level, kind, ..
                        } if *kind != LexEnvKind::Patch => {
                            if matches!(env, erek_ir::EnvBase::Value(_)) {
                                any_ssa_env = true;
                            }
                            mark_lex_or_cap = true;
                            lex_accesses.push((
                                iid,
                                LexAccessKind::Get {
                                    level: *level,
                                    sendable: *kind == LexEnvKind::Sendable,
                                },
                            ));
                        }
                        Op::Return { value: Some(v) }
                        | Op::AsyncResolve { value: v, .. }
                        | Op::EtsAsyncOp {
                            kind: EtsAsyncKind::Resolve,
                            arg: Some(v),
                        } => {
                            func_has_return_val[fi] = true;
                            return_values.push((fid, *v));
                        }
                        Op::Return { value: None } | Op::SuspendGenerator { .. } => {
                            func_has_incomplete_exit[fi] = true;
                        }
                        _ => {}
                    }
                    if mark_lex_or_cap {
                        if let Some(slot) = is_lex_or_cap.get_mut(iid.index()) {
                            *slot = true;
                        }
                        func_lex_or_cap_insts[fi].push(iid);
                    }
                }
            }
        }

        // ── Pass 1B: Prototype/static attachments & object-literal stores ─
        for &(func, object, name, val_or_func) in prop_stores.iter().chain(define_methods.iter()) {
            let root_obj = peel_movs(module, object);
            let Some(ValueDef::Inst(obj_iid)) = module.value(root_obj).map(|v| v.def) else {
                continue;
            };
            if let Some(cid) = class_by_inst.get(obj_iid.index()).copied().flatten() {
                if let Some(mfid) = peel_closure_func(module, val_or_func) {
                    attach_class_member(
                        module,
                        &mut classes[cid.index()],
                        cid,
                        name,
                        mfid,
                        true,
                        &mut method_owner,
                        &mut enclosing_sendable_class,
                    );
                }
                continue;
            }
            match module.inst(obj_iid).map(|i| &i.op) {
                Some(Op::LoadProp {
                    object: proto_base,
                    name: prop_name,
                }) if module.sym.resolve(*prop_name) == Some("prototype") => {
                    let cls_root = peel_movs(module, *proto_base);
                    if let Some(ValueDef::Inst(cls_iid)) = module.value(cls_root).map(|v| v.def)
                        && let Some(cid) = class_by_inst.get(cls_iid.index()).copied().flatten()
                        && let Some(mfid) = peel_closure_func(module, val_or_func)
                    {
                        attach_class_member(
                            module,
                            &mut classes[cid.index()],
                            cid,
                            name,
                            mfid,
                            false,
                            &mut method_owner,
                            &mut enclosing_sendable_class,
                        );
                    }
                }
                Some(Op::AllocObject { .. }) => {
                    obj_lits
                        .entry((obj_iid, name))
                        .or_default()
                        .stores
                        .push((func, val_or_func));
                }
                _ => {}
            }
        }

        // Attach `DefineGetterSetterByValue` accessors indexed on `Cls` / `Cls.prototype`.
        for acc in reactive.class_accessors() {
            if acc.attach_inst.is_none() {
                continue;
            }
            let Some(cid) = class_by_inst.get(acc.class_site.index()).copied().flatten() else {
                continue;
            };
            let cls = &mut classes[cid.index()];
            if let Some(gfid) = acc.getter {
                record_cha_method_owner(&mut method_owner, gfid, (cid, acc.is_static));
                if cls.is_sendable
                    && let Some(slot) = enclosing_sendable_class.get_mut(gfid.index())
                    && slot.is_none()
                {
                    *slot = Some(cid);
                }
                let map = if acc.is_static {
                    &mut cls.static_getters
                } else {
                    &mut cls.instance_getters
                };
                map.entry(acc.prop).or_default().push(gfid);
            }
            if let Some(sfid) = acc.setter {
                record_cha_method_owner(&mut method_owner, sfid, (cid, acc.is_static));
                if cls.is_sendable
                    && let Some(slot) = enclosing_sendable_class.get_mut(sfid.index())
                    && slot.is_none()
                {
                    *slot = Some(cid);
                }
                let map = if acc.is_static {
                    &mut cls.static_setters
                } else {
                    &mut cls.instance_setters
                };
                map.entry(acc.prop).or_default().push(sfid);
            }
        }

        let shared_accessor_groups = reactive.const_strings.shared_accessor_groups.clone();
        let mut shared_inst_getters: DetHashMap<ClassSymKey, Vec<u32>> = DetHashMap::default();
        let mut shared_static_getters: DetHashMap<ClassSymKey, Vec<u32>> = DetHashMap::default();
        if !shared_accessor_groups.is_empty() {
            let mut group_owners: Vec<ChaGroupOwnerSummary> =
                vec![ChaGroupOwnerSummary::default(); shared_accessor_groups.len()];
            for &akey in &reactive.const_strings.shared_accessor_keys_ordered {
                let Some(cid) = class_by_inst
                    .get(akey.class_site.index())
                    .copied()
                    .flatten()
                else {
                    continue;
                };
                let Some(gids) = reactive.const_strings.shared_accessor_key_groups.get(&akey)
                else {
                    continue;
                };
                let is_static = akey.placement.is_static();
                let is_sendable = classes[cid.index()].is_sendable;
                let ckey = ClassSymKey {
                    class_id: cid,
                    prop: akey.prop,
                };
                for &gid in gids {
                    let Some(grp) = shared_accessor_groups.get(gid as usize) else {
                        continue;
                    };
                    if let Some(summary) = group_owners.get_mut(gid as usize) {
                        summary.record(cid, is_static, is_sendable);
                    }
                    if !grp.getters.is_empty() {
                        let map = if is_static {
                            &mut shared_static_getters
                        } else {
                            &mut shared_inst_getters
                        };
                        let list = map.entry(ckey).or_default();
                        if !list.contains(&gid) {
                            list.push(gid);
                        }
                    }
                }
            }
            for (gi, grp) in shared_accessor_groups.iter().enumerate() {
                let summary = &group_owners[gi];
                for &fid in grp.getters.iter().chain(grp.setters.iter()) {
                    for owner in summary.as_slice() {
                        record_cha_method_owner(
                            &mut method_owner,
                            fid,
                            (owner.class_id, owner.is_static),
                        );
                    }
                    if summary.overflow
                        && let Some(inc) = func_has_incomplete_exit.get_mut(fid.index())
                    {
                        *inc = true;
                    }
                    if let Some(scid) = summary.first_sendable
                        && let Some(slot) = enclosing_sendable_class.get_mut(fid.index())
                        && slot.is_none()
                    {
                        *slot = Some(scid);
                    }
                }
            }
        }

        for cls in &mut classes {
            sort_dedup_method_map(&mut cls.instance_methods);
            sort_dedup_method_map(&mut cls.static_methods);
            sort_dedup_method_map(&mut cls.instance_getters);
            sort_dedup_method_map(&mut cls.static_getters);
            sort_dedup_method_map(&mut cls.instance_setters);
            sort_dedup_method_map(&mut cls.static_setters);
        }
        for prop in obj_lits.values_mut() {
            prop.methods.sort();
            prop.methods.dedup();
        }

        // Propagate `enclosing_sendable_class` and arrow `super_owner` with explicit stacks.
        let mut sendable_wl: Vec<FuncId> = enclosing_sendable_class
            .iter()
            .enumerate()
            .filter_map(|(fi, s)| s.map(|_| FuncId::new(fi as u32)))
            .collect();
        while let Some(parent) = sendable_wl.pop() {
            let Some(scid) = enclosing_sendable_class
                .get(parent.index())
                .copied()
                .flatten()
            else {
                continue;
            };
            if let Some(children) = child_funcs_of.get(parent.index()) {
                for &child in children {
                    if let Some(slot) = enclosing_sendable_class.get_mut(child.index())
                        && slot.is_none()
                    {
                        *slot = Some(scid);
                        sendable_wl.push(child);
                    }
                }
            }
        }

        let mut super_owner = method_owner.clone();
        let mut super_wl: Vec<FuncId> = super_owner
            .iter()
            .enumerate()
            .filter_map(|(fi, owners)| (!owners.is_empty()).then_some(FuncId::new(fi as u32)))
            .collect();
        while let Some(parent) = super_wl.pop() {
            let Some(parent_owners) = super_owner.get(parent.index()).cloned() else {
                continue;
            };
            if parent_owners.is_empty() {
                continue;
            }
            if let Some(children) = child_funcs_of.get(parent.index()) {
                for &child in children {
                    let is_arrow = module.func(child).is_some_and(|fd| {
                        matches!(fd.kind, FunctionKind::Arrow | FunctionKind::AsyncArrow)
                    });
                    if is_arrow && let Some(child_owners) = super_owner.get_mut(child.index()) {
                        let mut added = false;
                        for &owner in &parent_owners {
                            if !child_owners.contains(&owner) {
                                child_owners.push(owner);
                                added = true;
                            }
                        }
                        if added {
                            super_wl.push(child);
                        }
                    }
                }
            }
        }

        // ── Pass 1C: Fast lexical-slot index (monotonic RPO + dirty-function capture FIFO) ──
        let mut rpo_by_func: Vec<Option<(Vec<BlockId>, ExceptionHandlerMap)>> =
            Vec::with_capacity(num_funcs);
        for (fi, &has_mut) in has_env_mut_ops.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if has_mut && let Some(exc_map) = ExceptionHandlerMap::build(module, fid) {
                let rpo = compute_augmented_rpo(module, fid, &exc_map);
                rpo_by_func.push(Some((rpo, exc_map)));
            } else {
                rpo_by_func.push(None);
            }
        }

        let mut captured_entry: Vec<DualEnvStack> = vec![DualEnvStack::default(); num_funcs];
        let mut stack_at: HashMap<InstId, DualEnvStack> = HashMap::new();
        let mut dirty_wl: VecDeque<usize> = VecDeque::new();
        let mut in_dirty_wl = vec![false; num_funcs];

        for (fi, rpo_entry) in rpo_by_func.iter().enumerate() {
            if let Some((rpo, exc_map)) = rpo_entry {
                compute_func_env_stacks(
                    module,
                    rpo,
                    exc_map,
                    &captured_entry[fi],
                    &is_lex_or_cap,
                    &mut stack_at,
                );
                for &(cap_iid, child_fn) in &capture_sites_by_parent[fi] {
                    let ci = child_fn.index();
                    if ci < num_funcs
                        && let Some(cap_stack) = stack_at.get(&cap_iid)
                        && merge_dual_env_stacks(&mut captured_entry[ci], cap_stack)
                        && !in_dirty_wl[ci]
                    {
                        in_dirty_wl[ci] = true;
                        dirty_wl.push_back(ci);
                    }
                }
            }
        }

        let max_capture_pops = num_funcs
            .saturating_mul(MAX_LEX_CAPTURE_POPS_PER_FUNC)
            .max(256);
        let mut capture_pops = 0usize;
        while capture_pops < max_capture_pops {
            let Some(fi) = dirty_wl.pop_front() else {
                break;
            };
            in_dirty_wl[fi] = false;
            capture_pops += 1;
            if let Some((rpo, exc_map)) = &rpo_by_func[fi] {
                compute_func_env_stacks(
                    module,
                    rpo,
                    exc_map,
                    &captured_entry[fi],
                    &is_lex_or_cap,
                    &mut stack_at,
                );
            } else {
                let entry_stack = &captured_entry[fi];
                for &iid in &func_lex_or_cap_insts[fi] {
                    match stack_at.get_mut(&iid) {
                        Some(existing) => {
                            merge_dual_env_stacks(existing, entry_stack);
                        }
                        None => {
                            stack_at.insert(iid, entry_stack.clone());
                        }
                    }
                }
            }
            for &(cap_iid, child_fn) in &capture_sites_by_parent[fi] {
                let ci = child_fn.index();
                if ci < num_funcs
                    && let Some(cap_stack) = stack_at.get(&cap_iid)
                    && merge_dual_env_stacks(&mut captured_entry[ci], cap_stack)
                    && !in_dirty_wl[ci]
                {
                    in_dirty_wl[ci] = true;
                    dirty_wl.push_back(ci);
                }
            }
        }

        let mut get_lex_sites: HashMap<InstId, Vec<InstId>> = HashMap::new();
        let mut lex_stores: HashMap<(InstId, u16), Vec<(FuncId, ValueId)>> = HashMap::new();
        let ssa_lex =
            any_ssa_env.then(|| crate::dataflow::lex_env::StaticLexEnvIndex::build(module, links));
        for (iid, access) in lex_accesses {
            if let Some(ref ssa) = ssa_lex {
                let sites = ssa.explicit_sites_at(iid);
                match access {
                    LexAccessKind::Put {
                        func, slot, value, ..
                    } => {
                        for &env_site in sites {
                            lex_stores
                                .entry((env_site, slot))
                                .or_default()
                                .push((func, value));
                        }
                    }
                    LexAccessKind::Get { .. } => {
                        if !sites.is_empty() {
                            get_lex_sites.insert(iid, sites.to_vec());
                        }
                    }
                }
                continue;
            }
            let Some(dual) = stack_at.get(&iid) else {
                continue;
            };
            match access {
                LexAccessKind::Put {
                    func,
                    level,
                    slot,
                    value,
                    sendable,
                } => {
                    let stack = if sendable {
                        &dual.sendable
                    } else {
                        &dual.plain
                    };
                    let lvl = level as usize;
                    if lvl < stack.len() {
                        for &env_site in &stack[stack.len() - 1 - lvl] {
                            lex_stores
                                .entry((env_site, slot))
                                .or_default()
                                .push((func, value));
                        }
                    }
                }
                LexAccessKind::Get { level, sendable } => {
                    let stack = if sendable {
                        &dual.sendable
                    } else {
                        &dual.plain
                    };
                    let lvl = level as usize;
                    if lvl < stack.len() {
                        let sites = &stack[stack.len() - 1 - lvl];
                        if !sites.is_empty() {
                            get_lex_sites.insert(iid, sites.clone());
                        }
                    }
                }
            }
        }

        let num_shared_groups = shared_accessor_groups.len();
        let mut index = ClassHierarchyIndex {
            module,
            links,
            reactive,
            shared_static_tables,
            static_types,
            null_type_class,
            classes,
            shared_accessor_groups,
            shared_group_getter_returns: vec![BTreeSet::new(); num_shared_groups],
            shared_inst_getters,
            shared_static_getters,
            class_by_inst,
            class_def_inst,
            record_to_class_def,
            canonical_static_record,
            ctor_to_classes,
            method_owner,
            super_owner,
            this_param_of,
            func_obj_param_of,
            enclosing_sendable_class,
            obj_lits,
            get_lex_sites,
            lex_stores,
            instance_fields: HashMap::new(),
            static_fields: HashMap::new(),
            static_class_fields: HashMap::new(),
            unsealed_instance_field_names: HashSet::new(),
            unsealed_static_class_fields: HashSet::new(),
            func_returns: vec![BTreeSet::new(); num_funcs],
            func_returns_complete: vec![false; num_funcs],
            prov_converged: false,
            static_cone_cache: RefCell::new(HashMap::new()),
            cha_virtual_cache: RefCell::new(HashMap::new()),
            cha_named_cache: RefCell::new(HashMap::new()),
            expanded_union_cache: RefCell::new(HashMap::new()),
            expanded_union_cached_arms: Cell::new(0),
        };

        // Map static class descriptors (`L...;`) to defined vs `EXTERNAL` stub
        // `ClassDefId`s so cross-module merged `EXTERNAL` stub base/interface
        // records unify cleanly into a cycle-free hierarchy DAG (`#67`).
        let mut defined_desc_to_cdef: HashMap<Sym, Vec<ClassDefId>> = HashMap::new();
        let mut external_desc_to_cdef: HashMap<Sym, Vec<ClassDefId>> = HashMap::new();
        let mut std_object_cdef: Option<ClassDefId> = None;
        for (ci, cls) in index.classes.iter().enumerate() {
            if let Some(rcid) = cls.static_record
                && let Some(cd) = module.class(rcid)
                && is_static_type_descriptor(module, cd.descriptor)
            {
                if module.sym.resolve(cd.descriptor) == Some("Lstd/core/Object;")
                    && (std_object_cdef.is_none() || !cd.is_external())
                {
                    std_object_cdef = Some(ClassDefId(ci as u32));
                }
                if cd.is_external() {
                    external_desc_to_cdef
                        .entry(cd.descriptor)
                        .or_default()
                        .push(ClassDefId(ci as u32));
                } else {
                    defined_desc_to_cdef
                        .entry(cd.descriptor)
                        .or_default()
                        .push(ClassDefId(ci as u32));
                }
            }
        }

        // ── Pass 2A: Resolve `super_classes` & `sub_classes` ─────────────
        for ci in 0..index.classes.len() {
            let self_cid = ClassDefId(ci as u32);
            let mut supers = BTreeSet::new();
            if let Some(rcid) = index.classes[ci].static_record
                && let Some(cls_data) = module.class(rcid)
            {
                if !cls_data.is_external()
                    && let Some(stubs) = external_desc_to_cdef.get(&cls_data.descriptor)
                {
                    for &sc in stubs {
                        if sc != self_cid {
                            supers.insert(sc);
                        }
                    }
                }
                if let Some(sup_rcid) = cls_data.super_class {
                    if let Some(sc) = index
                        .record_to_class_def
                        .get(sup_rcid.index())
                        .copied()
                        .flatten()
                        && sc != self_cid
                    {
                        supers.insert(sc);
                    }
                    if let Some(sup_cd) = module.class(sup_rcid)
                        && sup_cd.is_external()
                        && let Some(defs) = defined_desc_to_cdef.get(&sup_cd.descriptor)
                    {
                        for &dc in defs {
                            if dc != self_cid {
                                supers.insert(dc);
                            }
                        }
                    }
                } else if let Some(obj_cdef) = std_object_cdef
                    && obj_cdef != self_cid
                    && is_static_type_descriptor(module, cls_data.descriptor)
                    && matches!(
                        index.static_types.class_type(rcid),
                        Some(StaticClassType::Nominal(_))
                    )
                    && !index.static_types.is_object_root(rcid)
                {
                    supers.insert(obj_cdef);
                }
                for &iface_rcid in &cls_data.interfaces {
                    if let Some(ic) = index
                        .record_to_class_def
                        .get(iface_rcid.index())
                        .copied()
                        .flatten()
                        && ic != self_cid
                    {
                        supers.insert(ic);
                    }
                    if let Some(iface_cd) = module.class(iface_rcid)
                        && iface_cd.is_external()
                        && let Some(defs) = defined_desc_to_cdef.get(&iface_cd.descriptor)
                    {
                        for &dc in defs {
                            if dc != self_cid {
                                supers.insert(dc);
                            }
                        }
                    }
                }
            }
            if let (Some(enclosing), Some(h)) =
                (index.classes[ci].enclosing_func, index.classes[ci].heritage)
            {
                for p in index.infer_prov(enclosing, h) {
                    if let Prov::ClassObj(sc) = p
                        && sc != self_cid
                    {
                        supers.insert(sc);
                    }
                }
            }
            index.classes[ci].super_classes = supers.into_iter().collect();
        }
        let mut subs_by_class = vec![BTreeSet::new(); index.classes.len()];
        for (ci, cls) in index.classes.iter().enumerate() {
            let sub_id = ClassDefId(ci as u32);
            for &sup_id in &cls.super_classes {
                if let Some(set) = subs_by_class.get_mut(sup_id.index()) {
                    set.insert(sub_id);
                }
            }
        }
        for (ci, subs) in subs_by_class.into_iter().enumerate() {
            index.classes[ci].sub_classes = subs.into_iter().collect();
        }

        // ── Pass 2B: Bounded monotone rounds of field/return provenance ──
        let mut prov_converged = prov_rounds > 0
            && prop_stores.is_empty()
            && static_field_stores.is_empty()
            && return_values.is_empty();
        for _ in 0..prov_rounds {
            let mut changed = false;
            for &(func, object, name, value) in &prop_stores {
                let obj_provs = index.infer_prov(func, object);
                if !obj_provs.iter().any(|p| {
                    matches!(
                        p,
                        Prov::ClassInst(_) | Prov::ConeInst(_) | Prov::ClassObj(_)
                    )
                }) {
                    continue;
                }
                let val_provs = index.infer_prov(func, value);
                if val_provs.is_empty() {
                    continue;
                }
                for p in obj_provs {
                    match p {
                        Prov::ClassInst(c) | Prov::ConeInst(c) => {
                            let set = index.instance_fields.entry((c, name)).or_default();
                            changed |= union_prov_set(set, &val_provs);
                            if let Some(cls_site) =
                                index.class_def_inst.get(c.index()).copied().flatten()
                                && let Some(bridge) = reactive.bridge_for(cls_site, name)
                            {
                                let bset = index
                                    .instance_fields
                                    .entry((c, bridge.backing_prop))
                                    .or_default();
                                changed |= union_prov_set(bset, &val_provs);
                            }
                        }
                        Prov::ClassObj(c) => {
                            let set = index.static_fields.entry((c, name)).or_default();
                            changed |= union_prov_set(set, &val_provs);
                        }
                        _ => {}
                    }
                }
            }
            for (_call_iid, wsite) in reactive.wrapper_method_calls_iter() {
                let WrapperMethodOp::Set(val_arg) = wsite.op else {
                    continue;
                };
                let Some(ValueDef::Inst(recv_iid)) = module.value(wsite.recv).map(|v| v.def) else {
                    continue;
                };
                let Some(Op::LoadProp {
                    object: base_obj,
                    name: backing_prop,
                }) = module.inst(recv_iid).map(|i| &i.op)
                else {
                    continue;
                };
                let base_provs = index.infer_prov(wsite.func, *base_obj);
                if !base_provs
                    .iter()
                    .any(|p| matches!(p, Prov::ClassInst(_) | Prov::ConeInst(_)))
                {
                    continue;
                }
                let val_provs = index.infer_prov(wsite.func, val_arg);
                if val_provs.is_empty() {
                    continue;
                }
                for p in base_provs {
                    if let Prov::ClassInst(c) | Prov::ConeInst(c) = p {
                        let bset = index.instance_fields.entry((c, *backing_prop)).or_default();
                        changed |= union_prov_set(bset, &val_provs);
                    }
                }
            }
            for &(func, key, value) in &static_field_stores {
                let val_provs = index.infer_prov(func, value);
                if val_provs.is_empty() {
                    continue;
                }
                let set = index.static_class_fields.entry(key).or_default();
                changed |= union_prov_set(set, &val_provs);
            }
            let mut round_ret_complete: Vec<bool> = (0..num_funcs)
                .map(|fi| func_has_return_val[fi] && !func_has_incomplete_exit[fi])
                .collect();
            for &(func, ret_val) in &return_values {
                let (ret_provs, ret_ok) = index.infer_prov_inner(func, ret_val);
                if !ret_ok && let Some(slot) = round_ret_complete.get_mut(func.index()) {
                    *slot = false;
                }
                if ret_provs.is_empty() {
                    continue;
                }
                if let Some(set) = index.func_returns.get_mut(func.index()) {
                    let mut overflow = false;
                    changed |= union_prov_set_checked(set, &ret_provs, &mut overflow);
                    if overflow && let Some(slot) = round_ret_complete.get_mut(func.index()) {
                        *slot = false;
                    }
                }
            }
            index.refresh_shared_group_getter_returns();
            if index.func_returns_complete != round_ret_complete {
                index.func_returns_complete = round_ret_complete;
                changed = true;
            }
            if !changed {
                prov_converged = true;
                break;
            }
        }

        // Conservative `!prov_converged` soundness floor: if field/return provenance
        // did not converge within `prov_rounds`, clear all `func_returns_complete`
        // flags and treat all static/instance fields as unsealed.
        index.prov_converged = prov_converged;
        if !prov_converged {
            index.func_returns_complete.fill(false);
        }

        // Certify which static/instance fields only ever receive closed concrete
        // `NewObject` values across closed non-external static receivers (with
        // zero dynamic property stores or external object escapes).
        let module_has_open_field_mutation = !prov_converged
            || has_open_static_field_mutation(
                module,
                &index.static_types,
                &index.canonical_static_record,
            );
        for &(func, object, name, value) in &prop_stores {
            if !index.is_sealed_instance_store(
                module_has_open_field_mutation,
                func,
                object,
                name,
                value,
            ) {
                unsealed_instance_field_names.insert(name);
            }
        }
        for (_call_iid, wsite) in reactive.wrapper_method_calls_iter() {
            let WrapperMethodOp::Set(val_arg) = wsite.op else {
                continue;
            };
            let Some(ValueDef::Inst(recv_iid)) = module.value(wsite.recv).map(|v| v.def) else {
                continue;
            };
            let Some(Op::LoadProp {
                object: base_obj,
                name: backing_prop,
            }) = module.inst(recv_iid).map(|i| &i.op)
            else {
                continue;
            };
            if !index.is_sealed_instance_store(
                module_has_open_field_mutation,
                wsite.func,
                *base_obj,
                *backing_prop,
                val_arg,
            ) {
                unsealed_instance_field_names.insert(*backing_prop);
            }
        }
        for &(func, key, value) in &static_field_stores {
            if !index.is_sealed_static_store(module_has_open_field_mutation, func, key, value) {
                unsealed_static_class_fields.insert(key);
            }
        }
        index.unsealed_instance_field_names = unsealed_instance_field_names;
        index.unsealed_static_class_fields = unsealed_static_class_fields;

        index
    }

    /// Resolve a call site that the base SSA def-chain trace could not resolve.
    /// Returns a sorted, deduplicated list of target [`FuncId`]s.
    pub(crate) fn resolve_call(
        &self,
        caller: FuncId,
        callee: ValueId,
        kind: CallKind,
    ) -> Vec<FuncId> {
        let mut targets = BTreeSet::new();
        match kind {
            CallKind::Super
            | CallKind::SuperArrow
            | CallKind::SuperSpread
            | CallKind::SuperForwardAllArgs => {
                let owned_ctors = self
                    .ctor_to_classes
                    .get(caller.index())
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                if !owned_ctors.is_empty() {
                    for &cid in owned_ctors {
                        if let Some(cls) = self.classes.get(cid.index()) {
                            for &sc in &cls.super_classes {
                                if let Some(ctor) =
                                    self.classes.get(sc.index()).and_then(|scls| scls.ctor)
                                {
                                    targets.insert(ctor);
                                }
                            }
                        }
                    }
                } else {
                    for p in self.infer_prov(caller, callee) {
                        match p {
                            Prov::Callable(f) if f != caller => {
                                let f_ctors = self
                                    .ctor_to_classes
                                    .get(f.index())
                                    .map(Vec::as_slice)
                                    .unwrap_or(&[]);
                                if !f_ctors.is_empty() {
                                    for &cid in f_ctors {
                                        if let Some(cls) = self.classes.get(cid.index()) {
                                            for &sc in &cls.super_classes {
                                                if let Some(ctor) = self
                                                    .classes
                                                    .get(sc.index())
                                                    .and_then(|scls| scls.ctor)
                                                    && ctor != caller
                                                {
                                                    targets.insert(ctor);
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    targets.insert(f);
                                }
                            }
                            Prov::ClassObj(sc) => {
                                let caller_owners = self
                                    .super_owner
                                    .get(caller.index())
                                    .map(Vec::as_slice)
                                    .unwrap_or(&[]);
                                let matches_caller_owner =
                                    caller_owners.iter().any(|&(c, _)| c == sc);
                                let has_other_owner = caller_owners.is_empty()
                                    || caller_owners.iter().any(|&(c, _)| c != sc);
                                if matches_caller_owner
                                    && let Some(cls) = self.classes.get(sc.index())
                                {
                                    for &sup in &cls.super_classes {
                                        if let Some(ctor) =
                                            self.classes.get(sup.index()).and_then(|s| s.ctor)
                                            && ctor != caller
                                        {
                                            targets.insert(ctor);
                                        }
                                    }
                                }
                                if has_other_owner
                                    && let Some(ctor) =
                                        self.classes.get(sc.index()).and_then(|scls| scls.ctor)
                                    && ctor != caller
                                {
                                    targets.insert(ctor);
                                }
                            }
                            _ => {}
                        }
                    }
                    if targets.is_empty()
                        && let Some(owners) = self.super_owner.get(caller.index())
                    {
                        for &(cid, _) in owners {
                            if let Some(cls) = self.classes.get(cid.index()) {
                                for &sc in &cls.super_classes {
                                    if let Some(ctor) =
                                        self.classes.get(sc.index()).and_then(|scls| scls.ctor)
                                        && ctor != caller
                                    {
                                        targets.insert(ctor);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            CallKind::New | CallKind::NewSpread => {
                for p in self.infer_prov(caller, callee) {
                    match p {
                        Prov::ClassObj(c) => {
                            if let Some(ctor) = self.classes.get(c.index()).and_then(|cls| cls.ctor)
                            {
                                targets.insert(ctor);
                            }
                        }
                        Prov::Callable(f) => {
                            targets.insert(f);
                        }
                        _ => {}
                    }
                }
            }
            _ => {
                for p in self.infer_prov(caller, callee) {
                    if let Prov::Callable(f) = p {
                        targets.insert(f);
                    }
                }
            }
        }
        targets.into_iter().collect()
    }

    #[inline]
    pub(crate) fn shared_static_tables(&self) -> &Arc<SharedStaticTypeTables> {
        &self.shared_static_tables
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn expanded_union_cached_arms(&self) -> usize {
        self.expanded_union_cached_arms.get()
    }

    #[inline]
    fn canonical_class_id(&self, cid: ClassId) -> ClassId {
        self.canonical_static_record
            .get(cid.index())
            .copied()
            .unwrap_or(cid)
    }

    #[inline]
    fn ets_null_value_class(&self, result_val: Option<ValueId>) -> Option<ClassId> {
        resolve_ets_null_value_class(
            self.module,
            result_val,
            &self.static_types,
            &self.canonical_static_record,
            self.null_type_class,
        )
    }

    #[inline]
    fn is_concrete_instantiable_static_class(&self, cid: ClassId) -> bool {
        is_concrete_instantiable_static_class_with(self.module, &self.static_types, cid)
    }

    #[inline]
    fn is_closed_field_value_static_class(&self, cid: ClassId) -> bool {
        self.is_concrete_instantiable_static_class(cid) || self.static_types.is_null_type(cid)
    }

    #[inline]
    fn is_subtype(&self, sub: ClassId, sup: ClassId) -> bool {
        self.static_types
            .is_class_subtype(sub, sup, ArrayVariance::Covariant)
    }

    fn is_sealed_instance_store(
        &self,
        module_has_open_field_mutation: bool,
        func: FuncId,
        object: ValueId,
        name: Sym,
        value: ValueId,
    ) -> bool {
        if module_has_open_field_mutation {
            return false;
        }
        let (obj_provs, obj_complete) = self.infer_prov_inner(func, object);
        if !obj_complete {
            return false;
        }
        if obj_provs.is_empty() {
            return is_static_nullptr_val(self.module, object);
        }
        for &p in &obj_provs {
            let (Prov::ClassInst(recv_cdef) | Prov::ConeInst(recv_cdef)) = p else {
                return false;
            };
            let Some(raw_rcid) = self
                .classes
                .get(recv_cdef.index())
                .and_then(|c| c.static_record)
            else {
                return false;
            };
            let canon_rcid = self.canonical_class_id(raw_rcid);
            if self
                .module
                .class(canon_rcid)
                .is_none_or(|cls| cls.is_external())
                || self
                    .shared_static_tables
                    .static_accessors_of(canon_rcid)
                    .is_some_and(|acc| !acc.setters_for(name).is_empty())
            {
                return false;
            }
            let mut anc_q = VecDeque::from([recv_cdef]);
            let mut vis_anc = HashSet::from([recv_cdef]);
            while let Some(cur_cdef) = anc_q.pop_front() {
                if let Some(cls) = self.classes.get(cur_cdef.index()) {
                    if cls
                        .instance_setters
                        .get(&name)
                        .is_some_and(|ss| !ss.is_empty())
                    {
                        return false;
                    }
                    for &sc in &cls.super_classes {
                        if vis_anc.insert(sc) {
                            anc_q.push_back(sc);
                        }
                    }
                }
            }
        }
        if is_static_nullptr_val(self.module, value) {
            return true;
        }
        let Some(val_rcids) = self.trace_closed_local_new_objects(func, value) else {
            return false;
        };
        for &val_rcid in &val_rcids {
            let canon_val = self.canonical_class_id(val_rcid);
            let Some(val_cdef) = self
                .record_to_class_def
                .get(canon_val.index())
                .copied()
                .flatten()
            else {
                return false;
            };
            for &p in &obj_provs {
                if let Prov::ClassInst(recv_cdef) | Prov::ConeInst(recv_cdef) = p {
                    let recorded = self
                        .instance_fields
                        .get(&(recv_cdef, name))
                        .is_some_and(|fset| fset.contains(&Prov::ClassInst(val_cdef)));
                    if !recorded {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn is_sealed_static_store(
        &self,
        module_has_open_field_mutation: bool,
        func: FuncId,
        key: (Sym, Sym),
        value: ValueId,
    ) -> bool {
        if module_has_open_field_mutation {
            return false;
        }
        if is_static_nullptr_val(self.module, value) {
            return true;
        }
        let Some(val_rcids) = self.trace_closed_local_new_objects(func, value) else {
            return false;
        };
        let Some(fset) = self.static_class_fields.get(&key) else {
            return false;
        };
        for &val_rcid in &val_rcids {
            let canon_val = self.canonical_class_id(val_rcid);
            let Some(val_cdef) = self
                .record_to_class_def
                .get(canon_val.index())
                .copied()
                .flatten()
            else {
                return false;
            };
            if !fset.contains(&Prov::ClassInst(val_cdef)) {
                return false;
            }
        }
        true
    }

    /// Iterative bounded provenance inference (`<= 64` pops, zero call-stack recursion).
    pub(crate) fn infer_prov(&self, root_func: FuncId, root_val: ValueId) -> BTreeSet<Prov> {
        self.infer_prov_inner(root_func, root_val).0
    }

    /// Iterative bounded provenance inference returning `(provs, is_complete)`.
    /// `is_complete` is `true` only when every reachable non-null value path is
    /// resolved without step/set-size truncation or open/untyped leaves.
    fn infer_prov_inner(&self, root_func: FuncId, root_val: ValueId) -> (BTreeSet<Prov>, bool) {
        let mut frames = vec![EvalFrame {
            origin: Some((root_func, root_val)),
            work: vec![(root_func, root_val)],
            visited: HashSet::new(),
            out: BTreeSet::new(),
            truncated: false,
            incomplete: false,
            cont: FrameCont::Root,
        }];
        let mut memo: HashMap<(FuncId, ValueId), (BTreeSet<Prov>, bool)> = HashMap::new();
        let mut steps = 0usize;

        while let Some(top_idx) = frames.len().checked_sub(1) {
            if let Some((func, val)) = frames[top_idx].work.pop() {
                if !frames[top_idx].visited.insert((func, val)) {
                    continue;
                }
                if frames[top_idx].out.len() >= MAX_PROV_SET || steps >= MAX_STEPS {
                    frames[top_idx].truncated = true;
                    frames[top_idx].work.clear();
                    continue;
                }
                if let Some((cached_out, cached_inc)) = memo.get(&(func, val)) {
                    let fr = &mut frames[top_idx];
                    union_prov_set_checked(&mut fr.out, cached_out, &mut fr.truncated);
                    fr.incomplete |= *cached_inc;
                    continue;
                }
                steps += 1;

                if is_static_nullptr_val(self.module, val) {
                    continue;
                }
                let Some(v) = self.module.value(val) else {
                    frames[top_idx].incomplete = true;
                    continue;
                };
                let mut add_static_ty_fallback = false;
                match v.def {
                    ValueDef::Param(_) => {
                        if self.this_param_of.get(func.index()).copied().flatten() == Some(val) {
                            if let Some(owners) = self.method_owner.get(func.index())
                                && !owners.is_empty()
                            {
                                let fr = &mut frames[top_idx];
                                for &(cid, is_static) in owners {
                                    let p = if is_static {
                                        Prov::ClassObj(cid)
                                    } else if self
                                        .classes
                                        .get(cid.index())
                                        .is_some_and(|c| c.static_record.is_some())
                                    {
                                        Prov::ConeInst(cid)
                                    } else {
                                        Prov::ClassInst(cid)
                                    };
                                    insert_prov_checked(&mut fr.out, p, &mut fr.truncated);
                                }
                            } else {
                                add_static_ty_fallback = true;
                            }
                        } else if self.func_obj_param_of.get(func.index()).copied().flatten()
                            == Some(val)
                        {
                            let fr = &mut frames[top_idx];
                            insert_prov_checked(
                                &mut fr.out,
                                Prov::Callable(func),
                                &mut fr.truncated,
                            );
                        } else {
                            add_static_ty_fallback = true;
                        }
                    }
                    ValueDef::ExceptionParam(_) => {
                        add_static_ty_fallback = true;
                    }
                    ValueDef::Const(c) => {
                        if let Some(ConstView::MethodRef { func: f, .. }) =
                            self.module.consts.get(c)
                        {
                            let fr = &mut frames[top_idx];
                            insert_prov_checked(&mut fr.out, Prov::Callable(f), &mut fr.truncated);
                        } else {
                            add_static_ty_fallback = true;
                        }
                    }
                    ValueDef::Inst(iid) => {
                        let Some(inst) = self.module.inst(iid) else {
                            frames[top_idx].incomplete = true;
                            continue;
                        };
                        match &inst.op {
                            Op::LoadFunction => {
                                let fr = &mut frames[top_idx];
                                insert_prov_checked(
                                    &mut fr.out,
                                    Prov::Callable(func),
                                    &mut fr.truncated,
                                );
                            }
                            Op::LoadConst(c) => {
                                if let Some(ConstView::MethodRef { func: f, .. }) =
                                    self.module.consts.get(*c)
                                {
                                    let fr = &mut frames[top_idx];
                                    insert_prov_checked(
                                        &mut fr.out,
                                        Prov::Callable(f),
                                        &mut fr.truncated,
                                    );
                                } else {
                                    frames[top_idx].incomplete = true;
                                }
                            }
                            Op::Mov { src }
                            | Op::EtsNullCheck { val: src }
                            | Op::ThrowUndefinedIfHole { value: src, .. }
                            | Op::ThrowUndefinedIfHoleWithName { value: src, .. }
                            | Op::ThrowIfNotObject { value: src, .. }
                            | Op::ThrowIfSuperNotCalled { value: src, .. } => {
                                frames[top_idx].work.push((func, *src));
                            }
                            Op::Await { value: src, .. } | Op::AwaitUncaught { value: src, .. } => {
                                frames[top_idx].incomplete = true;
                                frames[top_idx].work.push((func, *src));
                            }
                            Op::EtsAsyncOp {
                                kind:
                                    EtsAsyncKind::Await | EtsAsyncKind::Unpack | EtsAsyncKind::Resolve,
                                arg: Some(src),
                            } => {
                                frames[top_idx].work.push((func, *src));
                            }
                            Op::EtsNullValue => {
                                if let Some(null_cid) = self.ets_null_value_class(Some(val)) {
                                    if let Some(cid) = self
                                        .record_to_class_def
                                        .get(null_cid.index())
                                        .copied()
                                        .flatten()
                                    {
                                        let fr = &mut frames[top_idx];
                                        insert_prov_checked(
                                            &mut fr.out,
                                            Prov::ClassInst(cid),
                                            &mut fr.truncated,
                                        );
                                        if !self.is_concrete_instantiable_static_class(null_cid) {
                                            fr.incomplete = true;
                                        }
                                    } else {
                                        frames[top_idx].incomplete = true;
                                    }
                                } else {
                                    frames[top_idx].incomplete = true;
                                }
                            }
                            Op::NewObject { class }
                            | Op::NewArray {
                                array_class: class, ..
                            } => {
                                let canon = self.canonical_class_id(*class);
                                if let Some(cid) = self
                                    .record_to_class_def
                                    .get(canon.index())
                                    .copied()
                                    .flatten()
                                {
                                    let fr = &mut frames[top_idx];
                                    insert_prov_checked(
                                        &mut fr.out,
                                        Prov::ClassInst(cid),
                                        &mut fr.truncated,
                                    );
                                } else {
                                    frames[top_idx].incomplete = true;
                                }
                            }
                            Op::CheckCast {
                                val: src, target, ..
                            } => {
                                let sub = (func, *src);
                                if let Some((cached_out, cached_inc)) = memo.get(&sub).cloned() {
                                    self.apply_check_cast_frame(
                                        &cached_out,
                                        cached_inc,
                                        false,
                                        *target,
                                        &mut frames[top_idx],
                                    );
                                } else if !frames.iter().any(|fr| fr.origin == Some(sub)) {
                                    frames.push(EvalFrame {
                                        origin: Some(sub),
                                        work: vec![sub],
                                        visited: HashSet::new(),
                                        out: BTreeSet::new(),
                                        truncated: false,
                                        incomplete: false,
                                        cont: FrameCont::CheckCast { target: *target },
                                    });
                                } else {
                                    frames[top_idx].truncated = true;
                                }
                            }
                            Op::ResumeGenerator { genobj } => {
                                frames[top_idx].incomplete = true;
                                for awaited in
                                    awaited_values_for_resume(self.module, func, iid, *genobj)
                                {
                                    frames[top_idx].work.push((func, awaited));
                                }
                            }
                            Op::Phi { entries } => {
                                if entries.is_empty() {
                                    frames[top_idx].incomplete = true;
                                } else {
                                    for entry in entries {
                                        frames[top_idx].work.push((func, entry.value));
                                    }
                                }
                            }
                            Op::AllocClosure { func: inner }
                            | Op::CreateGenerator { func: inner }
                            | Op::CreateAsyncGenerator { func: inner }
                            | Op::DefineMethod { func: inner, .. } => {
                                frames[top_idx].work.push((func, *inner));
                            }
                            Op::DefineFunc { body, .. } => {
                                let fr = &mut frames[top_idx];
                                insert_prov_checked(
                                    &mut fr.out,
                                    Prov::Callable(*body),
                                    &mut fr.truncated,
                                );
                            }
                            Op::DefineClass(_) | Op::DefineSendableClass(_) => {
                                if let Some(cid) =
                                    self.class_by_inst.get(iid.index()).copied().flatten()
                                {
                                    let fr = &mut frames[top_idx];
                                    insert_prov_checked(
                                        &mut fr.out,
                                        Prov::ClassObj(cid),
                                        &mut fr.truncated,
                                    );
                                } else {
                                    frames[top_idx].incomplete = true;
                                }
                            }
                            Op::AllocObject { .. } => {
                                let fr = &mut frames[top_idx];
                                insert_prov_checked(
                                    &mut fr.out,
                                    Prov::ObjLit(iid),
                                    &mut fr.truncated,
                                );
                            }
                            Op::LoadModuleVar { index, kind } => {
                                frames[top_idx].incomplete = true;
                                if *kind == ModuleVarKind::SendableClass {
                                    if let Some(cid) = self
                                        .enclosing_sendable_class
                                        .get(func.index())
                                        .copied()
                                        .flatten()
                                    {
                                        let fr = &mut frames[top_idx];
                                        insert_prov_checked(
                                            &mut fr.out,
                                            Prov::ClassObj(cid),
                                            &mut fr.truncated,
                                        );
                                    } else if self.links.has_multi_record_esm()
                                        && let Some(record_cid) = self.links.func_class(func)
                                    {
                                        let sr = ModuleSlotRef {
                                            class_id: record_cid,
                                            slot: *index,
                                        };
                                        for &(def_fn, def_val) in self.links.stored_values(sr) {
                                            frames[top_idx].work.push((def_fn, def_val));
                                        }
                                    }
                                } else if kind.is_local() {
                                    if self.links.has_multi_record_esm()
                                        && let Some(record_cid) = self.links.func_class(func)
                                    {
                                        let sr = ModuleSlotRef {
                                            class_id: record_cid,
                                            slot: *index,
                                        };
                                        for &(def_fn, def_val) in self.links.stored_values(sr) {
                                            frames[top_idx].work.push((def_fn, def_val));
                                        }
                                    }
                                } else if let Some(record_cid) = self.links.func_class(func)
                                    && let Some(target) =
                                        self.links.external_load(record_cid, *index)
                                {
                                    for &slot_ref in &target.slots {
                                        for &(def_fn, def_val) in self.links.stored_values(slot_ref)
                                        {
                                            frames[top_idx].work.push((def_fn, def_val));
                                        }
                                    }
                                    for &ns_cid in &target.namespace_classes {
                                        let fr = &mut frames[top_idx];
                                        insert_prov_checked(
                                            &mut fr.out,
                                            Prov::ModuleNs(ns_cid),
                                            &mut fr.truncated,
                                        );
                                    }
                                }
                            }
                            Op::GetModuleNamespace { index } => {
                                frames[top_idx].incomplete = true;
                                if let Some(record_cid) = self.links.func_class(func)
                                    && let Some(target_cid) =
                                        self.links.namespace_target(record_cid, *index)
                                {
                                    let fr = &mut frames[top_idx];
                                    insert_prov_checked(
                                        &mut fr.out,
                                        Prov::ModuleNs(target_cid),
                                        &mut fr.truncated,
                                    );
                                }
                            }
                            Op::GetLexVar { slot, .. } => {
                                frames[top_idx].incomplete = true;
                                if let Some(env_sites) = self.get_lex_sites.get(&iid) {
                                    for &env_site in env_sites {
                                        if let Some(stores) =
                                            self.lex_stores.get(&(env_site, *slot))
                                        {
                                            for &(def_fn, def_val) in stores {
                                                frames[top_idx].work.push((def_fn, def_val));
                                            }
                                        }
                                    }
                                }
                            }
                            Op::LoadSuper {
                                key: SuperKey::Name(name),
                                ..
                            } => {
                                frames[top_idx].incomplete = true;
                                if let Some(owners) = self.super_owner.get(func.index()) {
                                    for &(cid, is_static) in owners {
                                        self.lookup_super_member(
                                            cid,
                                            is_static,
                                            *name,
                                            &mut frames[top_idx].out,
                                        );
                                    }
                                }
                            }
                            Op::LoadProp { object, name }
                            | Op::EtsLoadByName {
                                obj: object,
                                field: name,
                            } => {
                                frames[top_idx].incomplete = true;
                                let sub = (func, *object);
                                if let Some((cached_out, _)) = memo.get(&sub).cloned() {
                                    self.apply_load_prop(&cached_out, *name, &mut frames[top_idx]);
                                } else if !frames.iter().any(|fr| fr.origin == Some(sub)) {
                                    frames.push(EvalFrame {
                                        origin: Some(sub),
                                        work: vec![sub],
                                        visited: HashSet::new(),
                                        out: BTreeSet::new(),
                                        truncated: false,
                                        incomplete: false,
                                        cont: FrameCont::LoadProp { name: *name },
                                    });
                                } else {
                                    frames[top_idx].truncated = true;
                                }
                            }
                            Op::LoadField { obj, class, field } => {
                                frames[top_idx].incomplete = true;
                                if let Some(fname) = resolve_field_sym(self.module, *class, *field)
                                {
                                    let sub = (func, *obj);
                                    if let Some((cached_out, _)) = memo.get(&sub).cloned() {
                                        self.apply_load_prop(
                                            &cached_out,
                                            fname,
                                            &mut frames[top_idx],
                                        );
                                    } else if !frames.iter().any(|fr| fr.origin == Some(sub)) {
                                        frames.push(EvalFrame {
                                            origin: Some(sub),
                                            work: vec![sub],
                                            visited: HashSet::new(),
                                            out: BTreeSet::new(),
                                            truncated: false,
                                            incomplete: false,
                                            cont: FrameCont::LoadProp { name: fname },
                                        });
                                    } else {
                                        frames[top_idx].truncated = true;
                                    }
                                }
                            }
                            Op::LoadStaticField { class, field } => {
                                frames[top_idx].incomplete = true;
                                if let Some((decl_cid, key)) =
                                    canonical_static_field_decl_and_key_with(
                                        self.module,
                                        *class,
                                        *field,
                                        &self.canonical_static_record,
                                    )
                                {
                                    if let Some(fset) = self.static_class_fields.get(&key) {
                                        let fr = &mut frames[top_idx];
                                        union_prov_set_checked(
                                            &mut fr.out,
                                            fset,
                                            &mut fr.truncated,
                                        );
                                    }
                                    let canon_decl = self.canonical_class_id(decl_cid);
                                    if self
                                        .module
                                        .class(canon_decl)
                                        .is_none_or(|c| c.is_external())
                                    {
                                        add_static_ty_fallback = true;
                                    }
                                } else {
                                    add_static_ty_fallback = true;
                                }
                            }
                            Op::CallStatic { callee, .. } => {
                                let is_bodyless =
                                    self.module.func(*callee).is_none_or(|fd| fd.is_bodyless());
                                if is_bodyless {
                                    add_static_ty_fallback = true;
                                } else {
                                    if !self
                                        .func_returns_complete
                                        .get(callee.index())
                                        .copied()
                                        .unwrap_or(false)
                                    {
                                        frames[top_idx].incomplete = true;
                                    }
                                    if let Some(rets) = self.func_returns.get(callee.index()) {
                                        let fr = &mut frames[top_idx];
                                        union_prov_set_checked(
                                            &mut fr.out,
                                            rets,
                                            &mut fr.truncated,
                                        );
                                    }
                                }
                            }
                            Op::CallVirt {
                                callee, receiver, ..
                            } => {
                                frames[top_idx].incomplete = true;
                                let sub = (func, *receiver);
                                if let Some((cached_out, _)) = memo.get(&sub).cloned() {
                                    self.apply_call_virt_result(
                                        &cached_out,
                                        *callee,
                                        &mut frames[top_idx].out,
                                    );
                                } else if !frames.iter().any(|fr| fr.origin == Some(sub)) {
                                    frames.push(EvalFrame {
                                        origin: Some(sub),
                                        work: vec![sub],
                                        visited: HashSet::new(),
                                        out: BTreeSet::new(),
                                        truncated: false,
                                        incomplete: false,
                                        cont: FrameCont::CallVirt { callee: *callee },
                                    });
                                } else {
                                    frames[top_idx].truncated = true;
                                }
                            }
                            Op::EtsCallByName {
                                receiver,
                                method,
                                args,
                            } => {
                                frames[top_idx].incomplete = true;
                                let sub = (func, *receiver);
                                if let Some((cached_out, _)) = memo.get(&sub).cloned() {
                                    self.apply_ets_call_by_name_result(
                                        &cached_out,
                                        *method,
                                        args.len(),
                                        &mut frames[top_idx].out,
                                    );
                                } else if !frames.iter().any(|fr| fr.origin == Some(sub)) {
                                    frames.push(EvalFrame {
                                        origin: Some(sub),
                                        work: vec![sub],
                                        visited: HashSet::new(),
                                        out: BTreeSet::new(),
                                        truncated: false,
                                        incomplete: false,
                                        cont: FrameCont::EtsCallByName {
                                            method: *method,
                                            explicit_arity: args.len(),
                                        },
                                    });
                                } else {
                                    frames[top_idx].truncated = true;
                                }
                            }
                            Op::Call {
                                callee, args, kind, ..
                            } => {
                                frames[top_idx].incomplete = true;
                                if let Some(wcall) = self.reactive.wrapper_call(iid) {
                                    match wcall.kind {
                                        ReactiveWrapperKind::ObservedLocal
                                        | ReactiveWrapperKind::SynchedOneWay
                                        | ReactiveWrapperKind::SynchedTwoWay
                                        | ReactiveWrapperKind::SynchedObjectLink => {
                                            if let Some(init_v) = wcall.init_arg {
                                                frames[top_idx].work.push((func, init_v));
                                            }
                                        }
                                        ReactiveWrapperKind::ContextConsume { alias } => {
                                            for prov_site in self.reactive.providers_for(alias) {
                                                frames[top_idx]
                                                    .work
                                                    .push((prov_site.func, prov_site.value));
                                            }
                                        }
                                        ReactiveWrapperKind::ChannelBacked => {}
                                    }
                                    continue;
                                }
                                if let Some(raw_arg) = self.reactive.get_raw_object_arg(iid) {
                                    frames[top_idx].work.push((func, raw_arg));
                                    continue;
                                }
                                if self.reactive.is_observed_decorator_call(iid)
                                    && let [arg0] = args.as_slice()
                                {
                                    frames[top_idx].work.push((func, *arg0));
                                    continue;
                                }
                                if let Some(wsite) = self.reactive.wrapper_method_call(iid)
                                    && wsite.op == WrapperMethodOp::Get
                                {
                                    frames[top_idx].work.push((func, wsite.recv));
                                }
                                if matches!(
                                    kind,
                                    CallKind::Super
                                        | CallKind::SuperForwardAllArgs
                                        | CallKind::SuperSpread
                                        | CallKind::SuperArrow
                                ) {
                                    if let Some(cids) = self.ctor_to_classes.get(func.index())
                                        && !cids.is_empty()
                                    {
                                        for &cid in cids {
                                            insert_prov(
                                                &mut frames[top_idx].out,
                                                Prov::ClassInst(cid),
                                            );
                                            if let Some(cls) = self.classes.get(cid.index()) {
                                                for &sc in &cls.super_classes {
                                                    if let Some(sctor) = self
                                                        .classes
                                                        .get(sc.index())
                                                        .and_then(|s| s.ctor)
                                                        && let Some(srets) =
                                                            self.func_returns.get(sctor.index())
                                                    {
                                                        union_prov_set(
                                                            &mut frames[top_idx].out,
                                                            srets,
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                    } else if let Some(owners) = self.super_owner.get(func.index())
                                    {
                                        for &(cid, is_static) in owners {
                                            if !is_static {
                                                insert_prov(
                                                    &mut frames[top_idx].out,
                                                    Prov::ClassInst(cid),
                                                );
                                                if let Some(cls) = self.classes.get(cid.index()) {
                                                    for &sc in &cls.super_classes {
                                                        if let Some(sctor) = self
                                                            .classes
                                                            .get(sc.index())
                                                            .and_then(|s| s.ctor)
                                                            && let Some(srets) =
                                                                self.func_returns.get(sctor.index())
                                                        {
                                                            union_prov_set(
                                                                &mut frames[top_idx].out,
                                                                srets,
                                                            );
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    continue;
                                }
                                let sub = (func, *callee);
                                if let Some((cached_out, _)) = memo.get(&sub).cloned() {
                                    self.apply_call_result(
                                        &cached_out,
                                        *kind,
                                        &mut frames[top_idx].out,
                                    );
                                } else if !frames.iter().any(|fr| fr.origin == Some(sub)) {
                                    frames.push(EvalFrame {
                                        origin: Some(sub),
                                        work: vec![sub],
                                        visited: HashSet::new(),
                                        out: BTreeSet::new(),
                                        truncated: false,
                                        incomplete: false,
                                        cont: FrameCont::Call { kind: *kind },
                                    });
                                } else {
                                    frames[top_idx].truncated = true;
                                }
                            }
                            _ => {
                                add_static_ty_fallback = true;
                            }
                        }
                    }
                }
                if add_static_ty_fallback {
                    match &v.ty {
                        Ty::Static(StaticTy::Reference(rcid)) => {
                            let canon = self.canonical_class_id(*rcid);
                            if let Some(expanded) = self.expand_static_union_class_arms_full(canon)
                            {
                                let fr = &mut frames[top_idx];
                                if !expanded.sound_complete_arms || expanded.arms.is_empty() {
                                    fr.incomplete = true;
                                }
                                for &arm_cid in &expanded.arms {
                                    if let Some(cid) = self
                                        .record_to_class_def
                                        .get(arm_cid.index())
                                        .copied()
                                        .flatten()
                                    {
                                        insert_prov_checked(
                                            &mut fr.out,
                                            Prov::ConeInst(cid),
                                            &mut fr.truncated,
                                        );
                                    } else {
                                        fr.incomplete = true;
                                    }
                                }
                            } else if let Some(cid) = self
                                .record_to_class_def
                                .get(canon.index())
                                .copied()
                                .flatten()
                            {
                                let fr = &mut frames[top_idx];
                                insert_prov_checked(
                                    &mut fr.out,
                                    Prov::ConeInst(cid),
                                    &mut fr.truncated,
                                );
                            } else {
                                frames[top_idx].incomplete = true;
                            }
                        }
                        Ty::Union(arms) => {
                            let expanded =
                                self.expand_static_union_ty_arms_uncached(arms, HashSet::new());
                            let fr = &mut frames[top_idx];
                            if !expanded.sound_complete_arms || expanded.arms.is_empty() {
                                fr.incomplete = true;
                            }
                            for arm_cid in expanded.arms {
                                if let Some(cid) = self
                                    .record_to_class_def
                                    .get(arm_cid.index())
                                    .copied()
                                    .flatten()
                                {
                                    insert_prov_checked(
                                        &mut fr.out,
                                        Prov::ConeInst(cid),
                                        &mut fr.truncated,
                                    );
                                } else {
                                    fr.incomplete = true;
                                }
                            }
                        }
                        _ => {
                            frames[top_idx].incomplete = true;
                        }
                    }
                }
            } else {
                let Some(finished) = frames.pop() else {
                    break;
                };
                if !finished.truncated
                    && steps < MAX_STEPS
                    && let Some(origin) = finished.origin
                {
                    memo.insert(origin, (finished.out.clone(), finished.incomplete));
                }
                match finished.cont {
                    FrameCont::Root => {
                        let is_complete =
                            !finished.truncated && !finished.incomplete && steps < MAX_STEPS;
                        return (finished.out, is_complete);
                    }
                    FrameCont::LoadProp { name } => {
                        if let Some(parent) = frames.last_mut() {
                            parent.truncated |= finished.truncated;
                            parent.incomplete = true;
                            self.apply_load_prop(&finished.out, name, parent);
                        }
                    }
                    FrameCont::Call { kind } => {
                        if let Some(parent) = frames.last_mut() {
                            parent.truncated |= finished.truncated;
                            parent.incomplete = true;
                            self.apply_call_result(&finished.out, kind, &mut parent.out);
                        }
                    }
                    FrameCont::CheckCast { target } => {
                        if let Some(parent) = frames.last_mut() {
                            self.apply_check_cast_frame(
                                &finished.out,
                                finished.incomplete,
                                finished.truncated,
                                target,
                                parent,
                            );
                        }
                    }
                    FrameCont::CallVirt { callee } => {
                        if let Some(parent) = frames.last_mut() {
                            parent.truncated |= finished.truncated;
                            parent.incomplete = true;
                            self.apply_call_virt_result(&finished.out, callee, &mut parent.out);
                        }
                    }
                    FrameCont::EtsCallByName {
                        method,
                        explicit_arity,
                    } => {
                        if let Some(parent) = frames.last_mut() {
                            parent.truncated |= finished.truncated;
                            parent.incomplete = true;
                            self.apply_ets_call_by_name_result(
                                &finished.out,
                                method,
                                explicit_arity,
                                &mut parent.out,
                            );
                        }
                    }
                }
            }
        }

        (BTreeSet::new(), false)
    }

    fn apply_load_prop(&self, obj_provs: &BTreeSet<Prov>, name: Sym, frame: &mut EvalFrame) {
        for &p in obj_provs {
            if frame.out.len() >= MAX_PROV_SET {
                frame.truncated = true;
                break;
            }
            match p {
                Prov::ClassInst(c) => {
                    if self
                        .classes
                        .get(c.index())
                        .and_then(|cls| cls.static_record)
                        .is_some_and(|rcid| {
                            let canon = self.canonical_class_id(rcid);
                            self.module.class(canon).is_none_or(|cd| cd.is_external())
                        })
                    {
                        frame.incomplete = true;
                    }
                    self.lookup_class_member(c, false, name, false, &mut frame.out);
                }
                Prov::ConeInst(c) => {
                    if self
                        .classes
                        .get(c.index())
                        .and_then(|cls| cls.static_record)
                        .is_some_and(|rcid| {
                            let canon = self.canonical_class_id(rcid);
                            self.module.class(canon).is_none_or(|cd| cd.is_external())
                        })
                    {
                        frame.incomplete = true;
                    }
                    self.lookup_class_member(c, false, name, true, &mut frame.out);
                }
                Prov::ClassObj(c) => {
                    self.lookup_class_member(c, true, name, false, &mut frame.out);
                }
                Prov::ObjLit(alloc_iid) => {
                    if let Some(prop) = self.obj_lits.get(&(alloc_iid, name)) {
                        for &mfid in &prop.methods {
                            insert_prov_checked(
                                &mut frame.out,
                                Prov::Callable(mfid),
                                &mut frame.truncated,
                            );
                        }
                        for &(def_fn, def_val) in &prop.stores {
                            frame.work.push((def_fn, def_val));
                        }
                    }
                }
                Prov::ModuleNs(target_cid) => {
                    if let Some(exports) = self.links.namespace_exports(target_cid)
                        && let Some(slots) = exports.get(&name)
                    {
                        for &sr in slots {
                            for &(def_fn, def_val) in self.links.stored_values(sr) {
                                frame.work.push((def_fn, def_val));
                            }
                        }
                    }
                    if let Some(subs) = self.links.namespace_submodules(target_cid)
                        && let Some(sub_cids) = subs.get(&name)
                    {
                        for &scid in sub_cids {
                            insert_prov_checked(
                                &mut frame.out,
                                Prov::ModuleNs(scid),
                                &mut frame.truncated,
                            );
                        }
                    }
                }
                Prov::Callable(_) => {}
            }
        }
    }

    fn apply_call_result(
        &self,
        callee_provs: &BTreeSet<Prov>,
        kind: CallKind,
        out: &mut BTreeSet<Prov>,
    ) {
        if matches!(kind, CallKind::New | CallKind::NewSpread) {
            for &p in callee_provs {
                if let Prov::ClassObj(c) = p {
                    insert_prov(out, Prov::ClassInst(c));
                }
            }
        } else {
            for &p in callee_provs {
                if let Prov::Callable(f) = p
                    && let Some(rets) = self.func_returns.get(f.index())
                {
                    union_prov_set(out, rets);
                }
            }
        }
    }

    fn insert_check_cast_target_cone(&self, canon_target: ClassId, parent: &mut EvalFrame) {
        if let Some(union_target) = self.expand_static_union_class_arms_full(canon_target) {
            if !union_target.all_arms_nominal || union_target.arms.is_empty() {
                parent.incomplete = true;
            }
            for &arm_cid in &union_target.arms {
                if let Some(arm_cdef) = self
                    .record_to_class_def
                    .get(arm_cid.index())
                    .copied()
                    .flatten()
                {
                    insert_prov_checked(
                        &mut parent.out,
                        Prov::ConeInst(arm_cdef),
                        &mut parent.truncated,
                    );
                    if !parent.out.contains(&Prov::ConeInst(arm_cdef)) {
                        parent.incomplete = true;
                    }
                } else {
                    parent.incomplete = true;
                }
            }
        } else if let Some(tcdef) = self
            .record_to_class_def
            .get(canon_target.index())
            .copied()
            .flatten()
        {
            insert_prov_checked(
                &mut parent.out,
                Prov::ConeInst(tcdef),
                &mut parent.truncated,
            );
            if !parent.out.contains(&Prov::ConeInst(tcdef)) {
                parent.incomplete = true;
            }
        } else {
            parent.incomplete = true;
        }
    }

    fn apply_check_cast_frame(
        &self,
        val_provs: &BTreeSet<Prov>,
        child_incomplete: bool,
        child_truncated: bool,
        target: ClassId,
        parent: &mut EvalFrame,
    ) {
        let canon_target = self.canonical_class_id(target);
        for &p in val_provs {
            match p {
                Prov::ClassInst(cdef) => {
                    let keep = self
                        .classes
                        .get(cdef.index())
                        .and_then(|c| c.static_record)
                        .is_none_or(|rcid| self.is_subtype(rcid, canon_target));
                    if keep {
                        insert_prov_checked(&mut parent.out, p, &mut parent.truncated);
                    }
                }
                Prov::ConeInst(base_cdef) => {
                    let Some(raw_base) = self
                        .classes
                        .get(base_cdef.index())
                        .and_then(|c| c.static_record)
                    else {
                        self.insert_check_cast_target_cone(canon_target, parent);
                        continue;
                    };
                    let canon_base = self.canonical_class_id(raw_base);
                    if self.is_subtype(canon_base, canon_target) {
                        insert_prov_checked(
                            &mut parent.out,
                            Prov::ConeInst(base_cdef),
                            &mut parent.truncated,
                        );
                    } else if self.is_subtype(canon_target, canon_base) {
                        self.insert_check_cast_target_cone(canon_target, parent);
                    } else if let Some(union_target) =
                        self.expand_static_union_class_arms_full(canon_target)
                    {
                        if !union_target.all_arms_nominal {
                            parent.incomplete = true;
                        }
                        for &arm_cid in &union_target.arms {
                            if self.is_subtype(canon_base, arm_cid) {
                                insert_prov_checked(
                                    &mut parent.out,
                                    Prov::ConeInst(base_cdef),
                                    &mut parent.truncated,
                                );
                            } else if self.nominal_cones_may_overlap(canon_base, arm_cid) {
                                if let Some(arm_cdef) = self
                                    .record_to_class_def
                                    .get(arm_cid.index())
                                    .copied()
                                    .flatten()
                                {
                                    insert_prov_checked(
                                        &mut parent.out,
                                        Prov::ConeInst(arm_cdef),
                                        &mut parent.truncated,
                                    );
                                } else {
                                    parent.incomplete = true;
                                }
                            }
                        }
                    } else {
                        let base_is_iface = self
                            .module
                            .class(canon_base)
                            .is_some_and(|c| c.modifiers.contains(Modifiers::INTERFACE));
                        let target_is_iface = self
                            .module
                            .class(canon_target)
                            .is_some_and(|c| c.modifiers.contains(Modifiers::INTERFACE));
                        let base_is_ext = self
                            .module
                            .class(canon_base)
                            .is_none_or(|c| c.is_external());
                        let target_is_ext = self
                            .module
                            .class(canon_target)
                            .is_none_or(|c| c.is_external());
                        if base_is_iface || target_is_iface {
                            let cone = self.cached_static_subtype_cone(canon_base);
                            let keep_mask = self.static_types.filter_class_subtypes_of(
                                &cone,
                                canon_target,
                                ArrayVariance::Covariant,
                            );
                            for (&rcid, &keep) in cone.iter().zip(keep_mask.iter()) {
                                if keep {
                                    if let Some(cdef) = self
                                        .record_to_class_def
                                        .get(rcid.index())
                                        .copied()
                                        .flatten()
                                    {
                                        insert_prov_checked(
                                            &mut parent.out,
                                            Prov::ConeInst(cdef),
                                            &mut parent.truncated,
                                        );
                                    } else {
                                        parent.incomplete = true;
                                    }
                                }
                            }
                            if base_is_ext || target_is_ext {
                                self.insert_check_cast_target_cone(canon_target, parent);
                            }
                        } else if base_is_ext || target_is_ext {
                            self.insert_check_cast_target_cone(canon_target, parent);
                        }
                    }
                }
                _ => {
                    insert_prov_checked(&mut parent.out, p, &mut parent.truncated);
                }
            }
        }
        if child_incomplete || child_truncated {
            self.insert_check_cast_target_cone(canon_target, parent);
        }
    }

    fn apply_call_virt_result(
        &self,
        recv_provs: &BTreeSet<Prov>,
        callee: FuncId,
        out: &mut BTreeSet<Prov>,
    ) {
        for &p in recv_provs {
            let (cdef, exact_alloc) = match p {
                Prov::ClassInst(c) => (c, true),
                Prov::ConeInst(c) => (c, false),
                _ => continue,
            };
            let Some(raw_rcid) = self.classes.get(cdef.index()).and_then(|c| c.static_record)
            else {
                continue;
            };
            let rcid = self.canonical_class_id(raw_rcid);
            let is_exact_concrete = self.is_concrete_instantiable_static_class(rcid)
                && (exact_alloc
                    || self
                        .module
                        .class(rcid)
                        .is_some_and(|c| c.modifiers.contains(Modifiers::FINAL)));
            if is_exact_concrete {
                if let Some(tfid) = resolve_static_virtual_method_on_class_indexed(
                    self.module,
                    rcid,
                    callee,
                    &self.canonical_static_record,
                    &self.static_types,
                ) && let Some(rets) = self.func_returns.get(tfid.index())
                {
                    union_prov_set(out, rets);
                }
            } else {
                for &tfid in self.collect_static_cha_virtual_targets(rcid, callee).iter() {
                    if let Some(rets) = self.func_returns.get(tfid.index()) {
                        union_prov_set(out, rets);
                    }
                }
            }
        }
    }

    fn apply_ets_call_by_name_result(
        &self,
        recv_provs: &BTreeSet<Prov>,
        method: Sym,
        explicit_arity: usize,
        out: &mut BTreeSet<Prov>,
    ) {
        for &p in recv_provs {
            let (cdef, exact_alloc) = match p {
                Prov::ClassInst(c) => (c, true),
                Prov::ConeInst(c) => (c, false),
                _ => continue,
            };
            let Some(raw_rcid) = self.classes.get(cdef.index()).and_then(|c| c.static_record)
            else {
                continue;
            };
            let rcid = self.canonical_class_id(raw_rcid);
            let is_exact_concrete = self.is_concrete_instantiable_static_class(rcid)
                && (exact_alloc
                    || self
                        .module
                        .class(rcid)
                        .is_some_and(|c| c.modifiers.contains(Modifiers::FINAL)));
            if is_exact_concrete {
                if let Some(tfid) = resolve_static_named_method_on_class_indexed(
                    self.module,
                    rcid,
                    method,
                    Some(explicit_arity),
                    &self.canonical_static_record,
                    &self.static_types,
                ) && let Some(rets) = self.func_returns.get(tfid.index())
                {
                    union_prov_set(out, rets);
                }
            } else {
                for &tfid in self
                    .collect_static_cha_named_targets(rcid, method, Some(explicit_arity))
                    .iter()
                {
                    if let Some(rets) = self.func_returns.get(tfid.index()) {
                        union_prov_set(out, rets);
                    }
                }
            }
        }
    }

    /// Resolve a static [`Op::CallVirt`] site using bounded closed concrete
    /// receiver provenance first, falling back to full-cone static CHA over
    /// `effective_root_cid` (`#67`, `#146`).
    pub(crate) fn resolve_call_virt(
        &self,
        caller: FuncId,
        callee: FuncId,
        receiver: ValueId,
    ) -> CallEdge {
        let Some(callee_fd) = self.module.func(callee) else {
            return CallEdge {
                caller,
                kind: CallKind::Dynamic,
                edge_kind: CallEdgeKind::UnknownCallees,
                targets: CallTargets::UnknownCallees,
                resolution_complete: false,
            };
        };
        let decl_owner = self.canonical_class_id(callee_fd.class_id);

        if let Some(concrete_classes) = self.trace_closed_static_receivers(caller, receiver, true) {
            let mut targets = BTreeSet::new();
            let mut all_internal = true;
            let mut any_compatible = false;
            for ocid in concrete_classes {
                if self.static_types.is_null_type(ocid) && !self.is_subtype(ocid, decl_owner) {
                    continue;
                }
                any_compatible = true;
                if self.module.class(ocid).is_none_or(|c| c.is_external()) {
                    all_internal = false;
                    continue;
                }
                match resolve_static_virtual_method_on_class_indexed(
                    self.module,
                    ocid,
                    callee,
                    &self.canonical_static_record,
                    &self.static_types,
                ) {
                    Some(tfid) if self.module.func(tfid).is_some_and(|fd| !fd.is_bodyless()) => {
                        targets.insert(tfid);
                    }
                    _ => {
                        all_internal = false;
                    }
                }
            }
            if any_compatible {
                if targets.is_empty() {
                    return CallEdge {
                        caller,
                        kind: CallKind::Dynamic,
                        edge_kind: CallEdgeKind::UnknownCallees,
                        targets: CallTargets::UnknownCallees,
                        resolution_complete: false,
                    };
                }
                return CallEdge {
                    caller,
                    kind: CallKind::Dynamic,
                    edge_kind: CallEdgeKind::ResolvedValueFlow,
                    targets: CallTargets::Resolved(targets.into_iter().collect()),
                    resolution_complete: all_internal,
                };
            }
        }

        let decl_owner_is_final = self.module.class(decl_owner).is_some_and(|cls| {
            cls.modifiers.contains(Modifiers::FINAL)
                && self.is_concrete_instantiable_static_class(decl_owner)
        });
        if decl_owner_is_final {
            let (targets, complete) =
                self.collect_static_cha_virtual_with_completeness(decl_owner, callee);
            if targets.is_empty() {
                return CallEdge {
                    caller,
                    kind: CallKind::Dynamic,
                    edge_kind: CallEdgeKind::UnknownCallees,
                    targets: CallTargets::UnknownCallees,
                    resolution_complete: false,
                };
            }
            return CallEdge {
                caller,
                kind: CallKind::Dynamic,
                edge_kind: CallEdgeKind::ResolvedValueFlow,
                targets: CallTargets::Resolved(targets.to_vec()),
                resolution_complete: complete,
            };
        }

        let narrowed_opt = self.narrowed_receiver_static_class(receiver, Some(decl_owner));
        if narrowed_opt.is_none()
            && let Some(expanded) = self.receiver_direct_ty_union_arms_full(receiver)
        {
            let decl_owner_is_union = self.static_types.union_members(decl_owner).is_some();
            let compatible = decl_owner_is_union
                || (expanded.all_arms_nominal
                    && !expanded.arms.is_empty()
                    && expanded
                        .arms
                        .iter()
                        .any(|&arm| self.nominal_cones_may_overlap(arm, decl_owner)));
            if compatible {
                let filter_bound = (!decl_owner_is_union).then_some(decl_owner);
                let (targets, complete) = self.collect_multi_root_cha_virtual_with_completeness(
                    &expanded.arms,
                    expanded.sound_complete_arms,
                    callee,
                    filter_bound,
                );
                if targets.is_empty() {
                    return CallEdge {
                        caller,
                        kind: CallKind::Dynamic,
                        edge_kind: CallEdgeKind::UnknownCallees,
                        targets: CallTargets::UnknownCallees,
                        resolution_complete: false,
                    };
                }
                return CallEdge {
                    caller,
                    kind: CallKind::Dynamic,
                    edge_kind: CallEdgeKind::ResolvedValueFlow,
                    targets: CallTargets::Resolved(targets.to_vec()),
                    resolution_complete: complete,
                };
            }
        }

        let effective_root_cid = self.canonical_class_id(narrowed_opt.unwrap_or(decl_owner));
        let (targets, complete) =
            self.collect_static_cha_virtual_with_completeness(effective_root_cid, callee);
        if targets.is_empty() {
            return CallEdge {
                caller,
                kind: CallKind::Dynamic,
                edge_kind: CallEdgeKind::UnknownCallees,
                targets: CallTargets::UnknownCallees,
                resolution_complete: false,
            };
        }

        CallEdge {
            caller,
            kind: CallKind::Dynamic,
            edge_kind: CallEdgeKind::ResolvedValueFlow,
            targets: CallTargets::Resolved(targets.to_vec()),
            resolution_complete: complete,
        }
    }

    /// Resolve an [`Op::EtsCallByName`] site against concrete receiver
    /// provenance or static `Reference(cid)` / union CHA cone (`#67`, `#146`).
    pub(crate) fn resolve_ets_call_by_name(
        &self,
        caller: FuncId,
        receiver: ValueId,
        method: Sym,
        explicit_arity: usize,
    ) -> CallEdge {
        if let Some(concrete_classes) = self.trace_closed_static_receivers(caller, receiver, true) {
            let mut targets = BTreeSet::new();
            let mut all_internal = true;
            for ocid in concrete_classes {
                if self.module.class(ocid).is_none_or(|c| c.is_external()) {
                    all_internal = false;
                    continue;
                }
                match resolve_static_named_method_on_class_indexed(
                    self.module,
                    ocid,
                    method,
                    Some(explicit_arity),
                    &self.canonical_static_record,
                    &self.static_types,
                ) {
                    Some(tfid) if self.module.func(tfid).is_some_and(|fd| !fd.is_bodyless()) => {
                        targets.insert(tfid);
                    }
                    _ => {
                        all_internal = false;
                    }
                }
            }
            if targets.is_empty() {
                return CallEdge {
                    caller,
                    kind: CallKind::Dynamic,
                    edge_kind: CallEdgeKind::UnknownCallees,
                    targets: CallTargets::UnknownCallees,
                    resolution_complete: false,
                };
            }
            return CallEdge {
                caller,
                kind: CallKind::Dynamic,
                edge_kind: CallEdgeKind::ResolvedValueFlow,
                targets: CallTargets::Resolved(targets.into_iter().collect()),
                resolution_complete: all_internal,
            };
        }

        if let Some(raw_root_cid) = self.narrowed_receiver_static_class(receiver, None) {
            let effective_root_cid = self.canonical_class_id(raw_root_cid);
            let (targets, complete) = self.collect_static_cha_named_with_completeness(
                effective_root_cid,
                method,
                Some(explicit_arity),
            );
            if !targets.is_empty() {
                return CallEdge {
                    caller,
                    kind: CallKind::Dynamic,
                    edge_kind: CallEdgeKind::ResolvedValueFlow,
                    targets: CallTargets::Resolved(targets.to_vec()),
                    resolution_complete: complete,
                };
            }
        } else if let Some(expanded) = self.receiver_direct_ty_union_arms_full(receiver) {
            let (targets, complete) = self.collect_multi_root_cha_named_with_completeness(
                &expanded.arms,
                expanded.sound_complete_arms,
                method,
                Some(explicit_arity),
            );
            if !targets.is_empty() {
                return CallEdge {
                    caller,
                    kind: CallKind::Dynamic,
                    edge_kind: CallEdgeKind::ResolvedValueFlow,
                    targets: CallTargets::Resolved(targets.to_vec()),
                    resolution_complete: complete,
                };
            }
        }

        // Heuristic bounded provenance fallback when `receiver` carries `Ty::Any`.
        let mut fallback_targets = BTreeSet::new();
        for p in self.infer_prov(caller, receiver) {
            match p {
                Prov::ClassInst(cdef) => {
                    if let Some(raw_rcid) =
                        self.classes.get(cdef.index()).and_then(|c| c.static_record)
                    {
                        let rcid = self.canonical_class_id(raw_rcid);
                        if self.is_concrete_instantiable_static_class(rcid) {
                            if let Some(tfid) = resolve_static_named_method_on_class_indexed(
                                self.module,
                                rcid,
                                method,
                                Some(explicit_arity),
                                &self.canonical_static_record,
                                &self.static_types,
                            ) && self.module.func(tfid).is_some_and(|fd| !fd.is_bodyless())
                            {
                                fallback_targets.insert(tfid);
                            }
                        } else {
                            for &tfid in self
                                .collect_static_cha_named_targets(
                                    rcid,
                                    method,
                                    Some(explicit_arity),
                                )
                                .iter()
                            {
                                fallback_targets.insert(tfid);
                            }
                        }
                    } else {
                        let mut mprovs = BTreeSet::new();
                        self.lookup_class_member(cdef, false, method, true, &mut mprovs);
                        for mp in mprovs {
                            if let Prov::Callable(fid) = mp
                                && self.module.func(fid).is_some_and(|fd| !fd.is_bodyless())
                            {
                                fallback_targets.insert(fid);
                            }
                        }
                    }
                }
                Prov::ConeInst(cdef) => {
                    if let Some(rcid) = self.classes.get(cdef.index()).and_then(|c| c.static_record)
                    {
                        for &tfid in self
                            .collect_static_cha_named_targets(rcid, method, Some(explicit_arity))
                            .iter()
                        {
                            fallback_targets.insert(tfid);
                        }
                    } else {
                        let mut mprovs = BTreeSet::new();
                        self.lookup_class_member(cdef, false, method, true, &mut mprovs);
                        for mp in mprovs {
                            if let Prov::Callable(fid) = mp
                                && self.module.func(fid).is_some_and(|fd| !fd.is_bodyless())
                            {
                                fallback_targets.insert(fid);
                            }
                        }
                    }
                }
                Prov::ObjLit(alloc_iid) => {
                    if let Some(prop) = self.obj_lits.get(&(alloc_iid, method)) {
                        for &mfid in &prop.methods {
                            if self.module.func(mfid).is_some_and(|fd| !fd.is_bodyless()) {
                                fallback_targets.insert(mfid);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if fallback_targets.is_empty() {
            CallEdge {
                caller,
                kind: CallKind::Dynamic,
                edge_kind: CallEdgeKind::UnknownCallees,
                targets: CallTargets::UnknownCallees,
                resolution_complete: false,
            }
        } else {
            CallEdge {
                caller,
                kind: CallKind::Dynamic,
                edge_kind: CallEdgeKind::ResolvedValueFlow,
                targets: CallTargets::Resolved(fallback_targets.into_iter().collect()),
                resolution_complete: false,
            }
        }
    }

    /// Iteratively expand and cache a [`StaticClassType::Union`] class record
    /// `root_cid` into canonicalized nominal [`ClassId`] arms in deterministic
    /// encounter order (`N20`), returning `None` when `root_cid` is not a
    /// [`StaticClassType::Union`].
    fn expand_static_union_class_arms_full(
        &self,
        root_cid: ClassId,
    ) -> Option<Rc<ExpandedUnionArms>> {
        let canon_root = self.canonical_class_id(root_cid);
        let (u_cid, members) = match self.static_types.union_members(canon_root) {
            Some(members) => (canon_root, members),
            None => (root_cid, self.static_types.union_members(root_cid)?),
        };
        if let Some(hit) = self.expanded_union_cache.borrow().get(&u_cid).cloned() {
            return Some(hit);
        }
        let initial_active = HashSet::from([root_cid, canon_root, u_cid]);
        let expanded = Rc::new(self.expand_static_union_ty_arms_uncached(members, initial_active));
        let cur_arms = self.expanded_union_cached_arms.get();
        let next_arms = cur_arms.saturating_add(expanded.arms.len());
        if next_arms <= MAX_CACHED_EXPANDED_UNION_ARMS {
            let prev = self
                .expanded_union_cache
                .borrow_mut()
                .insert(u_cid, Rc::clone(&expanded));
            if prev.is_none() {
                self.expanded_union_cached_arms.set(next_arms);
            }
        }
        Some(expanded)
    }

    fn receiver_direct_ty_union_arms_full(&self, receiver: ValueId) -> Option<ExpandedUnionArms> {
        let mut cur = receiver;
        let mut vis = HashSet::new();
        while vis.len() < MAX_STEPS && vis.insert(cur) {
            if let Some(Ty::Union(arms)) = self.module.value(cur).map(|v| &v.ty) {
                return Some(self.expand_static_union_ty_arms_uncached(arms, HashSet::new()));
            }
            let Some(ValueDef::Inst(iid)) = self.module.value(cur).map(|v| v.def) else {
                break;
            };
            match self.module.inst(iid).map(|i| &i.op) {
                Some(Op::Mov { src } | Op::EtsNullCheck { val: src }) => cur = *src,
                _ => break,
            }
        }
        None
    }

    /// Zero-clone iterative union-arm expander over an explicit `Vec<&Ty>`
    /// workstack (`O(nodes)`), separating `active_unions` (true structural
    /// cycles on the current DFS spine) from `completed_unions` (shared diamond
    /// DAG union nodes).
    fn expand_static_union_ty_arms_uncached<'a>(
        &'a self,
        initial_members: &'a [Ty],
        mut active_unions: HashSet<ClassId>,
    ) -> ExpandedUnionArms {
        let mut ty_stack: Vec<&'a Ty> = Vec::with_capacity(initial_members.len());
        for member in initial_members.iter().rev() {
            ty_stack.push(member);
        }
        let mut frame_marks: Vec<(usize, ClassId, ClassId)> = Vec::new();
        let mut completed_unions: HashSet<ClassId> = HashSet::new();
        let mut arms: Vec<ClassId> = Vec::new();
        let mut seen_arms: HashSet<ClassId> = HashSet::new();
        let mut all_arms_nominal = true;
        let mut sound_complete_arms = true;

        let push_nominal_arm = |cid: ClassId,
                                arms: &mut Vec<ClassId>,
                                seen: &mut HashSet<ClassId>,
                                complete: &mut bool| {
            if seen.insert(cid) {
                arms.push(cid);
            }
            if !self.module.class(cid).is_some_and(|cls| {
                cls.modifiers.contains(Modifiers::FINAL)
                    && self.is_concrete_instantiable_static_class(cid)
            }) {
                *complete = false;
            }
        };

        loop {
            while let Some(&(mark_len, canon_u, raw_u)) = frame_marks.last() {
                if ty_stack.len() == mark_len {
                    frame_marks.pop();
                    active_unions.remove(&canon_u);
                    active_unions.remove(&raw_u);
                    completed_unions.insert(canon_u);
                    completed_unions.insert(raw_u);
                } else {
                    break;
                }
            }
            let Some(ty) = ty_stack.pop() else {
                break;
            };
            match ty {
                Ty::Never | Ty::DynPrim(DynPrim::Undefined) => {}
                Ty::DynPrim(DynPrim::Null) => {
                    if let Some(null_cid) = self.null_type_class {
                        push_nominal_arm(
                            null_cid,
                            &mut arms,
                            &mut seen_arms,
                            &mut sound_complete_arms,
                        );
                    } else {
                        all_arms_nominal = false;
                        sound_complete_arms = false;
                    }
                }
                Ty::Union(sub_members) => {
                    for member in sub_members.iter().rev() {
                        ty_stack.push(member);
                    }
                }
                Ty::Static(StaticTy::Reference(raw_cid)) => {
                    let raw_cid = *raw_cid;
                    let cid = self.canonical_class_id(raw_cid);
                    let Some(eff_ty) = self.static_types.class_type(cid) else {
                        all_arms_nominal = false;
                        sound_complete_arms = false;
                        continue;
                    };
                    match eff_ty {
                        StaticClassType::Union { members } => {
                            if completed_unions.contains(&cid) {
                                continue;
                            }
                            if active_unions.contains(&cid) || active_unions.contains(&raw_cid) {
                                all_arms_nominal = false;
                                sound_complete_arms = false;
                                continue;
                            }
                            if let Some(cached_sub) =
                                self.expanded_union_cache.borrow().get(&cid).cloned()
                            {
                                all_arms_nominal &= cached_sub.all_arms_nominal;
                                sound_complete_arms &= cached_sub.sound_complete_arms;
                                for &sub_arm in &cached_sub.arms {
                                    if seen_arms.insert(sub_arm) {
                                        arms.push(sub_arm);
                                    }
                                }
                                completed_unions.insert(cid);
                                completed_unions.insert(raw_cid);
                                continue;
                            }
                            frame_marks.push((ty_stack.len(), cid, raw_cid));
                            active_unions.insert(cid);
                            active_unions.insert(raw_cid);
                            for member in members.iter().rev() {
                                ty_stack.push(member);
                            }
                        }
                        StaticClassType::Nominal(_) => {
                            push_nominal_arm(
                                cid,
                                &mut arms,
                                &mut seen_arms,
                                &mut sound_complete_arms,
                            );
                        }
                        StaticClassType::FixedArray { .. }
                        | StaticClassType::PrimitiveReflect(_) => {
                            all_arms_nominal = false;
                            sound_complete_arms = false;
                        }
                    }
                }
                Ty::Any | Ty::Unknown | Ty::Static(_) | Ty::DynPrim(_) => {
                    all_arms_nominal = false;
                    sound_complete_arms = false;
                }
            }
        }

        ExpandedUnionArms {
            arms,
            all_arms_nominal,
            sound_complete_arms,
        }
    }

    #[inline]
    fn nominal_cones_may_overlap(&self, a: ClassId, b: ClassId) -> bool {
        if self.is_subtype(a, b) || self.is_subtype(b, a) {
            return true;
        }
        let a_iface = self
            .module
            .class(a)
            .is_some_and(|c| c.modifiers.contains(Modifiers::INTERFACE));
        let b_iface = self
            .module
            .class(b)
            .is_some_and(|c| c.modifiers.contains(Modifiers::INTERFACE));
        a_iface || b_iface
    }

    fn candidate_compatible_with_bound(&self, cand: ClassId, bound: ClassId) -> bool {
        if cand == bound || self.is_subtype(cand, bound) {
            return true;
        }
        if let Some(cand_u) = self.expand_static_union_class_arms_full(cand)
            && self.expand_static_union_class_arms_full(bound).is_none()
        {
            return cand_u.all_arms_nominal
                && !cand_u.arms.is_empty()
                && cand_u
                    .arms
                    .iter()
                    .any(|&arm| self.nominal_cones_may_overlap(arm, bound));
        }
        false
    }

    #[inline]
    fn is_narrower_receiver_class(&self, cand: ClassId, prev: ClassId) -> bool {
        cand != prev && self.is_subtype(cand, prev) && !self.is_subtype(prev, cand)
    }

    fn narrowed_receiver_static_class(
        &self,
        receiver: ValueId,
        must_subtype_of: Option<ClassId>,
    ) -> Option<ClassId> {
        let mut candidates = Vec::new();
        let mut cur = receiver;
        let mut vis = HashSet::new();
        while vis.len() < MAX_STEPS && vis.insert(cur) {
            if let Some(Ty::Static(StaticTy::Reference(rcid))) =
                self.module.value(cur).map(|v| &v.ty)
            {
                candidates.push(self.canonical_class_id(*rcid));
            }
            let Some(ValueDef::Inst(iid)) = self.module.value(cur).map(|v| v.def) else {
                break;
            };
            match self.module.inst(iid).map(|i| &i.op) {
                Some(Op::Mov { src } | Op::EtsNullCheck { val: src }) => cur = *src,
                Some(Op::CheckCast { target, .. }) => {
                    candidates.push(self.canonical_class_id(*target));
                    break;
                }
                _ => break,
            }
        }
        let bound_opt = must_subtype_of.map(|b| self.canonical_class_id(b));
        let mut best: Option<ClassId> = None;
        for cand in candidates {
            if self.module.class(cand).is_none() {
                continue;
            }
            if let Some(bound) = bound_opt
                && !self.candidate_compatible_with_bound(cand, bound)
            {
                continue;
            }
            match best {
                None => best = Some(cand),
                Some(prev) => {
                    if cand != prev && self.is_narrower_receiver_class(cand, prev) {
                        best = Some(cand);
                    }
                }
            }
        }
        best
    }

    fn trace_closed_local_new_objects(
        &self,
        root_func: FuncId,
        root_val: ValueId,
    ) -> Option<BTreeSet<ClassId>> {
        self.trace_closed_static_receivers(root_func, root_val, false)
    }

    /// Iterative closed static receiver tracer (`<= 64` steps, `#146`).
    ///
    /// Returns `Some(classes)` (non-empty) only when every feasible non-`nullptr`
    /// value path terminates at an internal, concrete [`Op::NewObject`] site or
    /// [`Op::EtsNullValue`] (`std.core.Null` `NullType`), and—when
    /// `allow_sealed_fields` traverses [`Op::LoadField`] / [`Op::EtsLoadByName`]—every
    /// field-load receiver class is internal (`!ClassData::is_external`).
    fn trace_closed_static_receivers(
        &self,
        root_func: FuncId,
        root_val: ValueId,
        allow_sealed_fields: bool,
    ) -> Option<BTreeSet<ClassId>> {
        let allow_sealed_fields = allow_sealed_fields && self.prov_converged;
        enum ClosedCont {
            Root,
            CheckCast { target: ClassId },
            LoadInstanceField { name: Sym, is_by_name: bool },
        }
        struct ClosedFrame {
            origin: (FuncId, ValueId),
            work: Vec<(FuncId, ValueId)>,
            visited: HashSet<(FuncId, ValueId)>,
            out: BTreeSet<ClassId>,
            cont: ClosedCont,
        }

        let mut frames = vec![ClosedFrame {
            origin: (root_func, root_val),
            work: vec![(root_func, root_val)],
            visited: HashSet::new(),
            out: BTreeSet::new(),
            cont: ClosedCont::Root,
        }];
        let mut steps = 0usize;

        while let Some(top_idx) = frames.len().checked_sub(1) {
            if let Some((func, val)) = frames[top_idx].work.pop() {
                if !frames[top_idx].visited.insert((func, val)) {
                    continue;
                }
                if steps >= MAX_STEPS || frames[top_idx].out.len() >= MAX_PROV_SET {
                    return None;
                }
                steps += 1;

                if is_static_nullptr_val(self.module, val) {
                    continue;
                }
                let v = self.module.value(val)?;
                let ValueDef::Inst(iid) = v.def else {
                    return None;
                };
                let inst = self.module.inst(iid)?;
                match &inst.op {
                    Op::EtsNullValue => {
                        let null_cid = self.ets_null_value_class(Some(val))?;
                        if !self.is_closed_field_value_static_class(null_cid) {
                            return None;
                        }
                        frames[top_idx].out.insert(null_cid);
                    }
                    Op::NewObject { class } => {
                        let canon_cls = self.canonical_class_id(*class);
                        if !self.is_concrete_instantiable_static_class(canon_cls) {
                            return None;
                        }
                        frames[top_idx].out.insert(canon_cls);
                    }
                    Op::Mov { src } | Op::EtsNullCheck { val: src } => {
                        frames[top_idx].work.push((func, *src));
                    }
                    Op::EtsAsyncOp {
                        kind: EtsAsyncKind::Await | EtsAsyncKind::Unpack | EtsAsyncKind::Resolve,
                        arg: Some(src),
                    } => {
                        frames[top_idx].work.push((func, *src));
                    }
                    Op::Phi { entries } => {
                        if entries.is_empty() {
                            return None;
                        }
                        for entry in entries {
                            frames[top_idx].work.push((func, entry.value));
                        }
                    }
                    Op::CheckCast {
                        val: src, target, ..
                    } => {
                        let sub = (func, *src);
                        if frames.iter().any(|fr| fr.origin == sub) {
                            return None;
                        }
                        frames.push(ClosedFrame {
                            origin: sub,
                            work: vec![sub],
                            visited: HashSet::new(),
                            out: BTreeSet::new(),
                            cont: ClosedCont::CheckCast { target: *target },
                        });
                    }
                    Op::CallStatic { callee, .. } => {
                        let cfd = self.module.func(*callee)?;
                        if cfd.is_bodyless() || cfd.blocks.is_empty() {
                            return None;
                        }
                        let mut ret_vals = Vec::new();
                        for &b in &cfd.blocks {
                            let Some(bb) = self.module.block(b) else {
                                continue;
                            };
                            for &ciid in &bb.insts {
                                let Some(cinst) = self.module.inst(ciid) else {
                                    continue;
                                };
                                match &cinst.op {
                                    Op::Return { value: Some(rv) } => ret_vals.push(*rv),
                                    Op::AsyncResolve { .. }
                                    | Op::SuspendGenerator { .. }
                                    | Op::EtsAsyncOp {
                                        kind: EtsAsyncKind::Resolve,
                                        ..
                                    } => return None,
                                    _ => {}
                                }
                            }
                        }
                        if ret_vals.is_empty() {
                            return None;
                        }
                        for rv in ret_vals {
                            frames[top_idx].work.push((*callee, rv));
                        }
                    }
                    Op::LoadStaticField { class, field } if allow_sealed_fields => {
                        let (decl_cid, key) = canonical_static_field_decl_and_key_with(
                            self.module,
                            *class,
                            *field,
                            &self.canonical_static_record,
                        )?;
                        let canon_decl = self.canonical_class_id(decl_cid);
                        if self
                            .module
                            .class(canon_decl)
                            .is_none_or(|c| c.is_external())
                        {
                            return None;
                        }
                        if self.unsealed_static_class_fields.contains(&key) {
                            return None;
                        }
                        let fset = self.static_class_fields.get(&key)?;
                        if fset.is_empty() {
                            return None;
                        }
                        for &p in fset {
                            let Prov::ClassInst(cdef) = p else {
                                return None;
                            };
                            let raw_rcid = self.classes.get(cdef.index())?.static_record?;
                            let rcid = self.canonical_class_id(raw_rcid);
                            if !self.is_closed_field_value_static_class(rcid) {
                                return None;
                            }
                            frames[top_idx].out.insert(rcid);
                        }
                    }
                    Op::LoadField { obj, class, field } if allow_sealed_fields => {
                        let canon_decl = self.canonical_class_id(*class);
                        if self
                            .module
                            .class(canon_decl)
                            .is_none_or(|c| c.is_external())
                        {
                            return None;
                        }
                        let fname = resolve_field_sym(self.module, *class, *field)?;
                        if self.unsealed_instance_field_names.contains(&fname) {
                            return None;
                        }
                        let sub = (func, *obj);
                        if frames.iter().any(|fr| fr.origin == sub) {
                            return None;
                        }
                        frames.push(ClosedFrame {
                            origin: sub,
                            work: vec![sub],
                            visited: HashSet::new(),
                            out: BTreeSet::new(),
                            cont: ClosedCont::LoadInstanceField {
                                name: fname,
                                is_by_name: false,
                            },
                        });
                    }
                    Op::EtsLoadByName { obj, field } if allow_sealed_fields => {
                        if self.unsealed_instance_field_names.contains(field) {
                            return None;
                        }
                        let sub = (func, *obj);
                        if frames.iter().any(|fr| fr.origin == sub) {
                            return None;
                        }
                        frames.push(ClosedFrame {
                            origin: sub,
                            work: vec![sub],
                            visited: HashSet::new(),
                            out: BTreeSet::new(),
                            cont: ClosedCont::LoadInstanceField {
                                name: *field,
                                is_by_name: true,
                            },
                        });
                    }
                    _ => return None,
                }
            } else {
                let finished = frames.pop()?;
                if finished.out.is_empty() {
                    return None;
                }
                match finished.cont {
                    ClosedCont::Root => return Some(finished.out),
                    ClosedCont::CheckCast { target } => {
                        let parent = frames.last_mut()?;
                        let canon_target = self.canonical_class_id(target);
                        let mut any_kept = false;
                        for rcid in finished.out {
                            if self.is_subtype(rcid, canon_target) {
                                parent.out.insert(rcid);
                                any_kept = true;
                            }
                        }
                        if !any_kept {
                            return None;
                        }
                    }
                    ClosedCont::LoadInstanceField { name, is_by_name } => {
                        let parent = frames.last_mut()?;
                        let mut any_loaded = false;
                        for recv_rcid in finished.out {
                            let canon_recv = self.canonical_class_id(recv_rcid);
                            if self
                                .module
                                .class(canon_recv)
                                .is_none_or(|c| c.is_external())
                            {
                                return None;
                            }
                            let cdef = self
                                .record_to_class_def
                                .get(canon_recv.index())
                                .copied()
                                .flatten()?;
                            let mut anc_q = VecDeque::from([cdef]);
                            let mut vis_anc = HashSet::from([cdef]);
                            let mut found_for_recv = false;
                            while let Some(cur_cdef) = anc_q.pop_front() {
                                if is_by_name && let Some(cls) = self.classes.get(cur_cdef.index())
                                {
                                    if let Some(raw_anc_rcid) = cls.static_record {
                                        let anc_rcid = self.canonical_class_id(raw_anc_rcid);
                                        if self.module.class(anc_rcid).is_none_or(|cd| {
                                            cd.is_external()
                                                && !self.static_types.is_object_root(anc_rcid)
                                        }) {
                                            return None;
                                        }
                                    }
                                    if cls
                                        .instance_getters
                                        .get(&name)
                                        .is_some_and(|gs| !gs.is_empty())
                                        || self
                                            .shared_inst_getters
                                            .get(&ClassSymKey {
                                                class_id: cur_cdef,
                                                prop: name,
                                            })
                                            .is_some_and(|gids| !gids.is_empty())
                                    {
                                        return None;
                                    }
                                }
                                if let Some(fset) = self.instance_fields.get(&(cur_cdef, name)) {
                                    for &p in fset {
                                        let Prov::ClassInst(val_cdef) = p else {
                                            return None;
                                        };
                                        let raw_val_rcid =
                                            self.classes.get(val_cdef.index())?.static_record?;
                                        let val_rcid = self.canonical_class_id(raw_val_rcid);
                                        if !self.is_closed_field_value_static_class(val_rcid) {
                                            return None;
                                        }
                                        parent.out.insert(val_rcid);
                                        found_for_recv = true;
                                        any_loaded = true;
                                    }
                                }
                                if let Some(cls) = self.classes.get(cur_cdef.index()) {
                                    for &sc in &cls.super_classes {
                                        if vis_anc.insert(sc) {
                                            anc_q.push_back(sc);
                                        }
                                    }
                                }
                            }
                            if !found_for_recv && !self.static_types.is_null_type(canon_recv) {
                                return None;
                            }
                        }
                        if !any_loaded {
                            return None;
                        }
                    }
                }
            }
        }
        None
    }

    /// Traverse the combined downward subtype cone across multiple `root_cids`
    /// in a single shared iterative worklist (`O(V_cone + E_cone)` total, zero
    /// per-arm `cached_static_subtype_cone` allocation), returning the sorted
    /// combined cone [`ClassId`]s and the bitset of [`ClassId`]s reachable via
    /// at least one strict downward `sub_classes` edge.
    fn collect_combined_static_subtype_cone(
        &self,
        root_cids: &[ClassId],
    ) -> (BTreeSet<ClassId>, HybridBitSet) {
        let mut out_rcids = BTreeSet::new();
        let mut strict_sub_rcids = HybridBitSet::new();
        let mut visited_cdefs = HybridBitSet::new();
        let mut work_cdefs: Vec<ClassDefId> = Vec::with_capacity(root_cids.len());

        for &raw_root in root_cids {
            let canon_root = self.canonical_class_id(raw_root);
            if self.module.class(canon_root).is_some() {
                out_rcids.insert(canon_root);
            }
            if let Some(root_cdef) = self
                .record_to_class_def
                .get(canon_root.index())
                .copied()
                .flatten()
                && visited_cdefs.insert(root_cdef.0)
            {
                work_cdefs.push(root_cdef);
            }
        }

        while let Some(cur) = work_cdefs.pop() {
            let Some(cls) = self.classes.get(cur.index()) else {
                continue;
            };
            if let Some(rcid) = cls.static_record {
                out_rcids.insert(self.canonical_class_id(rcid));
            }
            for &sub in &cls.sub_classes {
                if let Some(sub_cls) = self.classes.get(sub.index())
                    && let Some(sub_rcid) = sub_cls.static_record
                {
                    let _ = strict_sub_rcids.insert(self.canonical_class_id(sub_rcid).raw());
                }
                if visited_cdefs.insert(sub.0) {
                    work_cdefs.push(sub);
                }
            }
        }

        (out_rcids, strict_sub_rcids)
    }

    fn collect_multi_root_cha_virtual_with_completeness(
        &self,
        root_cids: &[ClassId],
        sound_complete_roots: bool,
        declared_callee: FuncId,
        filter_bound: Option<ClassId>,
    ) -> (Rc<[FuncId]>, bool) {
        let Some(decl_fd) = self.module.func(declared_callee) else {
            return (Rc::from([]), false);
        };
        if !is_virtual_candidate_func(self.module, decl_fd) || root_cids.is_empty() {
            return (Rc::from([]), false);
        }

        let (cone_rcids_set, strict_sub_rcids) =
            self.collect_combined_static_subtype_cone(root_cids);
        let cone_rcids: Vec<ClassId> = cone_rcids_set.into_iter().collect();
        let bound_mask = filter_bound.map(|b| {
            self.static_types
                .filter_class_subtypes_of(&cone_rcids, b, ArrayVariance::Covariant)
        });
        let mut targets = BTreeSet::new();
        let mut concrete_has_internal_target = HybridBitSet::new();
        let mut chain_memo: HashMap<ClassId, Option<Option<FuncId>>> = HashMap::new();
        let mut chain_stack: Vec<ClassId> = Vec::new();
        let mut chain_vis: HashSet<ClassId> = HashSet::new();
        let mut need_default_rcids: Vec<ClassId> = Vec::new();

        for (idx, &rcid) in cone_rcids.iter().enumerate() {
            if bound_mask.as_ref().is_some_and(|mask| !mask[idx]) {
                continue;
            }
            let Some(cls_data) = self.module.class(rcid) else {
                continue;
            };
            if strict_sub_rcids.contains(rcid.raw())
                && let Some(mfid) =
                    find_matching_virtual_method_on_single_class(self.module, cls_data, decl_fd)
                && self.module.func(mfid).is_some_and(|fd| !fd.is_bodyless())
            {
                targets.insert(mfid);
            }

            if cls_data
                .modifiers
                .intersects(Modifiers::INTERFACE.union(Modifiers::ABSTRACT))
            {
                continue;
            }

            let class_chain_res = eval_virtual_class_chain_memoized(
                self.module,
                rcid,
                decl_fd,
                &self.canonical_static_record,
                &mut chain_memo,
                &mut chain_stack,
                &mut chain_vis,
            );
            match class_chain_res {
                Some(Some(tfid)) if self.module.func(tfid).is_some_and(|fd| !fd.is_bodyless()) => {
                    targets.insert(tfid);
                    let _ = concrete_has_internal_target.insert(rcid.raw());
                }
                Some(_) => {}
                None => need_default_rcids.push(rcid),
            }
        }

        if !need_default_rcids.is_empty() {
            let iface_resolver = ConeDefaultInterfaceResolver::build(
                self.module,
                &self.canonical_static_record,
                &self.static_types,
                &need_default_rcids,
                |icls| {
                    let mfid =
                        find_matching_virtual_method_on_single_class(self.module, icls, decl_fd)?;
                    let fd = self.module.func(mfid)?;
                    (!fd.modifiers.contains(Modifiers::ABSTRACT)).then_some(mfid)
                },
            );
            for rcid in need_default_rcids {
                if let Some(tfid) = iface_resolver.resolve(rcid)
                    && self.module.func(tfid).is_some_and(|fd| !fd.is_bodyless())
                {
                    targets.insert(tfid);
                    let _ = concrete_has_internal_target.insert(rcid.raw());
                }
            }
        }

        let out: Rc<[FuncId]> = targets.into_iter().collect();
        let complete = if !out.is_empty() && sound_complete_roots {
            let root_bound_mask = filter_bound.map(|b| {
                self.static_types
                    .filter_class_subtypes_of(root_cids, b, ArrayVariance::Covariant)
            });
            root_cids.iter().enumerate().all(|(idx, &raw_arm)| {
                let arm = self.canonical_class_id(raw_arm);
                root_bound_mask.as_ref().is_none_or(|mask| mask[idx])
                    && concrete_has_internal_target.contains(arm.raw())
            })
        } else {
            false
        };
        (out, complete)
    }

    fn collect_multi_root_cha_named_with_completeness(
        &self,
        root_cids: &[ClassId],
        sound_complete_roots: bool,
        method_name: Sym,
        explicit_arity: Option<usize>,
    ) -> (Rc<[FuncId]>, bool) {
        if root_cids.is_empty() {
            return (Rc::from([]), false);
        }

        let (cone_rcids, strict_sub_rcids) = self.collect_combined_static_subtype_cone(root_cids);
        let mut targets = BTreeSet::new();
        let mut concrete_has_internal_target = HybridBitSet::new();
        let mut chain_memo: HashMap<ClassId, Option<Option<FuncId>>> = HashMap::new();
        let mut chain_stack: Vec<ClassId> = Vec::new();
        let mut chain_vis: HashSet<ClassId> = HashSet::new();
        let mut need_default_rcids: Vec<ClassId> = Vec::new();

        for &rcid in &cone_rcids {
            let Some(cls_data) = self.module.class(rcid) else {
                continue;
            };
            if strict_sub_rcids.contains(rcid.raw())
                && let Some(mfid) = find_matching_named_method_on_single_class(
                    self.module,
                    cls_data,
                    method_name,
                    explicit_arity,
                )
                && self.module.func(mfid).is_some_and(|fd| !fd.is_bodyless())
            {
                targets.insert(mfid);
            }

            if cls_data
                .modifiers
                .intersects(Modifiers::INTERFACE.union(Modifiers::ABSTRACT))
            {
                continue;
            }

            let class_chain_res = eval_named_class_chain_memoized(
                self.module,
                rcid,
                method_name,
                explicit_arity,
                &self.canonical_static_record,
                &mut chain_memo,
                &mut chain_stack,
                &mut chain_vis,
            );
            match class_chain_res {
                Some(Some(tfid)) if self.module.func(tfid).is_some_and(|fd| !fd.is_bodyless()) => {
                    targets.insert(tfid);
                    let _ = concrete_has_internal_target.insert(rcid.raw());
                }
                Some(_) => {}
                None => need_default_rcids.push(rcid),
            }
        }

        if !need_default_rcids.is_empty() {
            let iface_resolver = ConeDefaultInterfaceResolver::build(
                self.module,
                &self.canonical_static_record,
                &self.static_types,
                &need_default_rcids,
                |icls| {
                    let mfid = find_matching_named_method_on_single_class(
                        self.module,
                        icls,
                        method_name,
                        explicit_arity,
                    )?;
                    let fd = self.module.func(mfid)?;
                    (!fd.modifiers.contains(Modifiers::ABSTRACT)).then_some(mfid)
                },
            );
            for rcid in need_default_rcids {
                if let Some(tfid) = iface_resolver.resolve(rcid)
                    && self.module.func(tfid).is_some_and(|fd| !fd.is_bodyless())
                {
                    targets.insert(tfid);
                    let _ = concrete_has_internal_target.insert(rcid.raw());
                }
            }
        }

        let out: Rc<[FuncId]> = targets.into_iter().collect();
        let complete = !out.is_empty()
            && sound_complete_roots
            && root_cids.iter().all(|&raw_arm| {
                concrete_has_internal_target.contains(self.canonical_class_id(raw_arm).raw())
            });
        (out, complete)
    }

    /// Collect all concrete non-bodyless (`!fd.is_bodyless()`) targets across
    /// the full transitive subtype cone (or multi-arm union cone) of
    /// `effective_root_cid` for `declared_callee`, together with whether the
    /// target set is closed/complete (`#67`, `#146`).
    fn collect_static_cha_virtual_with_completeness(
        &self,
        effective_root_cid: ClassId,
        declared_callee: FuncId,
    ) -> (Rc<[FuncId]>, bool) {
        let canon_root = self.canonical_class_id(effective_root_cid);
        if let Some(hit) = self
            .cha_virtual_cache
            .borrow()
            .get(&(canon_root, declared_callee))
            .cloned()
        {
            return hit;
        }
        let Some(decl_fd) = self.module.func(declared_callee) else {
            return (Rc::from([]), false);
        };
        if !is_virtual_candidate_func(self.module, decl_fd) {
            return (Rc::from([]), false);
        }

        if let Some(expanded) = self.expand_static_union_class_arms_full(canon_root) {
            let decl_owner = self.canonical_class_id(decl_fd.class_id);
            let decl_owner_is_union = self.static_types.union_members(decl_owner).is_some();
            let filter_bound = (!decl_owner_is_union).then_some(decl_owner);
            let res = self.collect_multi_root_cha_virtual_with_completeness(
                &expanded.arms,
                expanded.sound_complete_arms,
                declared_callee,
                filter_bound,
            );
            self.cha_virtual_cache
                .borrow_mut()
                .insert((canon_root, declared_callee), (Rc::clone(&res.0), res.1));
            return res;
        }

        let mut targets = BTreeSet::new();
        let cone_rcids = self.cached_static_subtype_cone(canon_root);
        // Memoized class-chain lookup: `None` = not declared on class chain,
        // `Some(None)` = shadowed by `Modifiers::ABSTRACT`, `Some(Some(fid))` = resolved concrete `fid`.
        let mut chain_memo: HashMap<ClassId, Option<Option<FuncId>>> = HashMap::new();
        let mut chain_stack: Vec<ClassId> = Vec::new();
        let mut chain_vis: HashSet<ClassId> = HashSet::new();
        let mut need_default_rcids: Vec<ClassId> = Vec::new();

        for &rcid in cone_rcids.iter() {
            let Some(cls_data) = self.module.class(rcid) else {
                continue;
            };
            let is_strict_sub = rcid != canon_root;
            if is_strict_sub
                && let Some(mfid) =
                    find_matching_virtual_method_on_single_class(self.module, cls_data, decl_fd)
                && self.module.func(mfid).is_some_and(|fd| !fd.is_bodyless())
            {
                targets.insert(mfid);
            }

            if cls_data
                .modifiers
                .intersects(Modifiers::INTERFACE.union(Modifiers::ABSTRACT))
            {
                continue;
            }

            let class_chain_res = eval_virtual_class_chain_memoized(
                self.module,
                rcid,
                decl_fd,
                &self.canonical_static_record,
                &mut chain_memo,
                &mut chain_stack,
                &mut chain_vis,
            );
            match class_chain_res {
                Some(Some(tfid)) if self.module.func(tfid).is_some_and(|fd| !fd.is_bodyless()) => {
                    targets.insert(tfid);
                }
                Some(_) => {}
                None => need_default_rcids.push(rcid),
            }
        }
        if !need_default_rcids.is_empty() {
            let iface_resolver = ConeDefaultInterfaceResolver::build(
                self.module,
                &self.canonical_static_record,
                &self.static_types,
                &need_default_rcids,
                |icls| {
                    let mfid =
                        find_matching_virtual_method_on_single_class(self.module, icls, decl_fd)?;
                    let fd = self.module.func(mfid)?;
                    (!fd.modifiers.contains(Modifiers::ABSTRACT)).then_some(mfid)
                },
            );
            for rcid in need_default_rcids {
                if let Some(tfid) = iface_resolver.resolve(rcid)
                    && self.module.func(tfid).is_some_and(|fd| !fd.is_bodyless())
                {
                    targets.insert(tfid);
                }
            }
        }
        let out: Rc<[FuncId]> = targets.into_iter().collect();
        let complete = !out.is_empty()
            && self.module.class(canon_root).is_some_and(|cls| {
                cls.modifiers.contains(Modifiers::FINAL)
                    && self.is_concrete_instantiable_static_class(canon_root)
            });
        self.cha_virtual_cache
            .borrow_mut()
            .insert((canon_root, declared_callee), (Rc::clone(&out), complete));
        (out, complete)
    }

    fn collect_static_cha_virtual_targets(
        &self,
        effective_root_cid: ClassId,
        declared_callee: FuncId,
    ) -> Rc<[FuncId]> {
        self.collect_static_cha_virtual_with_completeness(effective_root_cid, declared_callee)
            .0
    }

    /// Collect all concrete non-bodyless (`!fd.is_bodyless()`) targets across
    /// the full transitive subtype cone (or multi-arm union cone) of
    /// `effective_root_cid` matching `(method_name, explicit_arity)`, together
    /// with whether the target set is closed/complete (`#67`, `#146`).
    fn collect_static_cha_named_with_completeness(
        &self,
        effective_root_cid: ClassId,
        method_name: Sym,
        explicit_arity: Option<usize>,
    ) -> (Rc<[FuncId]>, bool) {
        let canon_root = self.canonical_class_id(effective_root_cid);
        let cache_key = (canon_root, method_name, explicit_arity);
        if let Some(hit) = self.cha_named_cache.borrow().get(&cache_key).cloned() {
            return hit;
        }

        if let Some(expanded) = self.expand_static_union_class_arms_full(canon_root) {
            let res = self.collect_multi_root_cha_named_with_completeness(
                &expanded.arms,
                expanded.sound_complete_arms,
                method_name,
                explicit_arity,
            );
            self.cha_named_cache
                .borrow_mut()
                .insert(cache_key, (Rc::clone(&res.0), res.1));
            return res;
        }

        let mut targets = BTreeSet::new();
        let cone_rcids = self.cached_static_subtype_cone(canon_root);
        let mut chain_memo: HashMap<ClassId, Option<Option<FuncId>>> = HashMap::new();
        let mut chain_stack: Vec<ClassId> = Vec::new();
        let mut chain_vis: HashSet<ClassId> = HashSet::new();
        let mut need_default_rcids: Vec<ClassId> = Vec::new();

        for &rcid in cone_rcids.iter() {
            let Some(cls_data) = self.module.class(rcid) else {
                continue;
            };
            let is_strict_sub = rcid != canon_root;
            if is_strict_sub
                && let Some(mfid) = find_matching_named_method_on_single_class(
                    self.module,
                    cls_data,
                    method_name,
                    explicit_arity,
                )
                && self.module.func(mfid).is_some_and(|fd| !fd.is_bodyless())
            {
                targets.insert(mfid);
            }

            if cls_data
                .modifiers
                .intersects(Modifiers::INTERFACE.union(Modifiers::ABSTRACT))
            {
                continue;
            }

            let class_chain_res = eval_named_class_chain_memoized(
                self.module,
                rcid,
                method_name,
                explicit_arity,
                &self.canonical_static_record,
                &mut chain_memo,
                &mut chain_stack,
                &mut chain_vis,
            );
            match class_chain_res {
                Some(Some(tfid)) if self.module.func(tfid).is_some_and(|fd| !fd.is_bodyless()) => {
                    targets.insert(tfid);
                }
                Some(_) => {}
                None => need_default_rcids.push(rcid),
            }
        }
        if !need_default_rcids.is_empty() {
            let iface_resolver = ConeDefaultInterfaceResolver::build(
                self.module,
                &self.canonical_static_record,
                &self.static_types,
                &need_default_rcids,
                |icls| {
                    let mfid = find_matching_named_method_on_single_class(
                        self.module,
                        icls,
                        method_name,
                        explicit_arity,
                    )?;
                    let fd = self.module.func(mfid)?;
                    (!fd.modifiers.contains(Modifiers::ABSTRACT)).then_some(mfid)
                },
            );
            for rcid in need_default_rcids {
                if let Some(tfid) = iface_resolver.resolve(rcid)
                    && self.module.func(tfid).is_some_and(|fd| !fd.is_bodyless())
                {
                    targets.insert(tfid);
                }
            }
        }
        let out: Rc<[FuncId]> = targets.into_iter().collect();
        let complete = !out.is_empty()
            && self.module.class(canon_root).is_some_and(|cls| {
                cls.modifiers.contains(Modifiers::FINAL)
                    && self.is_concrete_instantiable_static_class(canon_root)
            });
        self.cha_named_cache
            .borrow_mut()
            .insert(cache_key, (Rc::clone(&out), complete));
        (out, complete)
    }

    fn collect_static_cha_named_targets(
        &self,
        effective_root_cid: ClassId,
        method_name: Sym,
        explicit_arity: Option<usize>,
    ) -> Rc<[FuncId]> {
        self.collect_static_cha_named_with_completeness(
            effective_root_cid,
            method_name,
            explicit_arity,
        )
        .0
    }

    fn cached_static_subtype_cone(&self, root_rcid: ClassId) -> Rc<[ClassId]> {
        let canon_root = self.canonical_class_id(root_rcid);
        if let Some(hit) = self.static_cone_cache.borrow().get(&canon_root).cloned() {
            return hit;
        }
        let mut out_rcids = BTreeSet::new();
        if self.module.class(canon_root).is_some() {
            out_rcids.insert(canon_root);
        }
        if let Some(root_cdef) = self
            .record_to_class_def
            .get(canon_root.index())
            .copied()
            .flatten()
        {
            let mut work = vec![root_cdef];
            let mut visited = HashSet::from([root_cdef]);
            while let Some(cur) = work.pop() {
                let Some(cls) = self.classes.get(cur.index()) else {
                    continue;
                };
                if let Some(rcid) = cls.static_record {
                    out_rcids.insert(self.canonical_class_id(rcid));
                }
                for &sub in &cls.sub_classes {
                    if visited.insert(sub) {
                        work.push(sub);
                    }
                }
            }
        }
        let out: Rc<[ClassId]> = out_rcids.into_iter().collect();
        self.static_cone_cache
            .borrow_mut()
            .insert(canon_root, Rc::clone(&out));
        out
    }

    /// Lookup `name` on `start_cid` (and `super_classes` ancestors — plus
    /// static-hierarchy `sub_classes` overrides/implementors — with cycle guard
    /// and `<= 64` step cap) for instance (`!is_static`) or static
    /// (`is_static`) methods, fields, and getters.
    fn lookup_class_member(
        &self,
        start_cid: ClassDefId,
        is_static: bool,
        name: Sym,
        include_sub_fields: bool,
        out: &mut BTreeSet<Prov>,
    ) {
        let mut concrete_methods = BTreeSet::new();
        let mut abstract_methods = BTreeSet::new();
        let record_method =
            |mfid: FuncId, concrete: &mut BTreeSet<FuncId>, abs: &mut BTreeSet<FuncId>| {
                let is_bodyless_abstract = self.module.func(mfid).is_some_and(|fd| {
                    fd.modifiers.contains(Modifiers::ABSTRACT)
                        && fd.blocks.is_empty()
                        && !fd.is_external
                });
                if is_bodyless_abstract {
                    abs.insert(mfid);
                } else {
                    concrete.insert(mfid);
                }
            };

        // 1a. Upward lookup on `start_cid`, falling back to `super_classes` on miss.
        let mut method_q = VecDeque::from([start_cid]);
        let mut visited_m = HashSet::from([start_cid]);
        let mut steps = 0usize;
        while let Some(cur) = method_q.pop_front() {
            if steps >= MAX_STEPS || concrete_methods.len() >= MAX_PROV_SET {
                break;
            }
            steps += 1;
            let Some(cls) = self.classes.get(cur.index()) else {
                continue;
            };
            let methods = if is_static {
                &cls.static_methods
            } else {
                &cls.instance_methods
            };
            if let Some(found) = methods.get(&name)
                && !found.is_empty()
            {
                for &m in found {
                    record_method(m, &mut concrete_methods, &mut abstract_methods);
                }
            } else {
                for &sc in &cls.super_classes {
                    if visited_m.insert(sc) {
                        method_q.push_back(sc);
                    }
                }
            }
        }

        // 1b. Subtype CHA (`ClassData` AND dynamic `DefineClass` / `DefineSendableClass`
        // `extends` hierarchies): collect subtype overrides/implementations (`#94`).
        if !is_static {
            let mut sub_q = VecDeque::new();
            let mut visited_sub = HashSet::from([start_cid]);
            if let Some(start_cls) = self.classes.get(start_cid.index()) {
                for &sub in &start_cls.sub_classes {
                    if visited_sub.insert(sub) {
                        sub_q.push_back(sub);
                    }
                }
            }
            let mut sub_steps = 0usize;
            while let Some(cur) = sub_q.pop_front() {
                if sub_steps >= MAX_STEPS || concrete_methods.len() >= MAX_PROV_SET {
                    break;
                }
                sub_steps += 1;
                let Some(cls) = self.classes.get(cur.index()) else {
                    continue;
                };
                if let Some(found) = cls.instance_methods.get(&name) {
                    for &m in found {
                        record_method(m, &mut concrete_methods, &mut abstract_methods);
                    }
                }
                for &sub in &cls.sub_classes {
                    if visited_sub.insert(sub) {
                        sub_q.push_back(sub);
                    }
                }
            }
        }

        let chosen = if !concrete_methods.is_empty() {
            &concrete_methods
        } else {
            &abstract_methods
        };
        for &m in chosen {
            insert_prov(out, Prov::Callable(m));
        }

        // 2. Fields & getters across `c` and ancestors (`c_or_anc`), plus
        // subtype cone when `start_cid` came from `Prov::ConeInst`.
        let mut anc_q = VecDeque::from([start_cid]);
        let mut visited_a = HashSet::from([start_cid]);
        let mut anc_steps = 0usize;
        let mut getter_resolved_on_branch = false;
        while let Some(cur) = anc_q.pop_front() {
            if anc_steps >= MAX_STEPS || out.len() >= MAX_PROV_SET {
                break;
            }
            anc_steps += 1;
            let fields_map = if is_static {
                &self.static_fields
            } else {
                &self.instance_fields
            };
            if let Some(fset) = fields_map.get(&(cur, name)) {
                union_prov_set(out, fset);
            }
            let Some(cls) = self.classes.get(cur.index()) else {
                continue;
            };
            let getters = if is_static {
                &cls.static_getters
            } else {
                &cls.instance_getters
            };
            if !getter_resolved_on_branch {
                if let Some(gs) = getters.get(&name)
                    && !gs.is_empty()
                {
                    getter_resolved_on_branch = true;
                    for &g in gs {
                        if let Some(rets) = self.func_returns.get(g.index()) {
                            union_prov_set(out, rets);
                        }
                    }
                }
                self.union_shared_getters(cur, is_static, name, out);
            }
            for &sc in &cls.super_classes {
                if visited_a.insert(sc) {
                    anc_q.push_back(sc);
                }
            }
        }
        if include_sub_fields && !is_static && out.len() < MAX_PROV_SET {
            let mut sub_f_q = VecDeque::new();
            let mut vis_sub_f = HashSet::from([start_cid]);
            if let Some(start_cls) = self.classes.get(start_cid.index()) {
                for &sub in &start_cls.sub_classes {
                    if vis_sub_f.insert(sub) {
                        sub_f_q.push_back(sub);
                    }
                }
            }
            let mut sub_f_steps = 0usize;
            while let Some(cur) = sub_f_q.pop_front() {
                if sub_f_steps >= MAX_STEPS || out.len() >= MAX_PROV_SET {
                    break;
                }
                sub_f_steps += 1;
                if let Some(fset) = self.instance_fields.get(&(cur, name)) {
                    union_prov_set(out, fset);
                }
                let Some(cls) = self.classes.get(cur.index()) else {
                    continue;
                };
                if let Some(gs) = cls.instance_getters.get(&name) {
                    for &g in gs {
                        if let Some(rets) = self.func_returns.get(g.index()) {
                            union_prov_set(out, rets);
                        }
                    }
                }
                self.union_shared_getters(cur, false, name, out);
                for &sub in &cls.sub_classes {
                    if vis_sub_f.insert(sub) {
                        sub_f_q.push_back(sub);
                    }
                }
            }
        }
    }

    fn refresh_shared_group_getter_returns(&mut self) {
        if self.shared_accessor_groups.is_empty() {
            return;
        }
        for (grp, cached) in self
            .shared_accessor_groups
            .iter()
            .zip(self.shared_group_getter_returns.iter_mut())
        {
            cached.clear();
            for &g in grp.getters.iter() {
                if let Some(rets) = self.func_returns.get(g.index())
                    && !rets.is_empty()
                {
                    union_prov_set(cached, rets);
                    if cached.len() >= MAX_PROV_SET {
                        break;
                    }
                }
            }
        }
    }

    fn union_shared_getters(
        &self,
        cid: ClassDefId,
        is_static: bool,
        name: Sym,
        out: &mut BTreeSet<Prov>,
    ) {
        if out.len() >= MAX_PROV_SET {
            return;
        }
        let map = if is_static {
            &self.shared_static_getters
        } else {
            &self.shared_inst_getters
        };
        let Some(gids) = map.get(&ClassSymKey {
            class_id: cid,
            prop: name,
        }) else {
            return;
        };
        for &gid in gids {
            if let Some(cached_rets) = self.shared_group_getter_returns.get(gid as usize)
                && !cached_rets.is_empty()
            {
                union_prov_set(out, cached_rets);
                if out.len() >= MAX_PROV_SET {
                    return;
                }
            }
        }
    }

    /// Lookup `super.name` across `super_classes` of `cid` (BFS with cycle guard & `<= 64` cap).
    fn lookup_super_member(
        &self,
        cid: ClassDefId,
        is_static: bool,
        name: Sym,
        out: &mut BTreeSet<Prov>,
    ) {
        let Some(start_cls) = self.classes.get(cid.index()) else {
            return;
        };
        let mut q = VecDeque::new();
        let mut visited = HashSet::from([cid]);
        for &sc in &start_cls.super_classes {
            if visited.insert(sc) {
                q.push_back(sc);
            }
        }
        let mut steps = 0usize;
        while let Some(cur) = q.pop_front() {
            if steps >= MAX_STEPS || out.len() >= MAX_PROV_SET {
                break;
            }
            steps += 1;
            let Some(cls) = self.classes.get(cur.index()) else {
                continue;
            };
            let methods = if is_static {
                &cls.static_methods
            } else {
                &cls.instance_methods
            };
            let getters = if is_static {
                &cls.static_getters
            } else {
                &cls.instance_getters
            };
            let mut hit = false;
            if let Some(found) = methods.get(&name)
                && !found.is_empty()
            {
                hit = true;
                for &m in found {
                    insert_prov(out, Prov::Callable(m));
                }
            }
            if let Some(gs) = getters.get(&name)
                && !gs.is_empty()
            {
                hit = true;
                for &g in gs {
                    if let Some(rets) = self.func_returns.get(g.index()) {
                        union_prov_set(out, rets);
                    }
                }
            }
            self.union_shared_getters(cur, is_static, name, out);
            let fields_map = if is_static {
                &self.static_fields
            } else {
                &self.instance_fields
            };
            if let Some(fset) = fields_map.get(&(cur, name)) {
                union_prov_set(out, fset);
            }
            if !hit {
                for &sc in &cls.super_classes {
                    if visited.insert(sc) {
                        q.push_back(sc);
                    }
                }
            }
        }
    }
}

fn build_canonical_static_records(module: &Module) -> Vec<ClassId> {
    let mut defined_by_desc: HashMap<Sym, ClassId> = HashMap::new();
    for (ci, cls) in module.classes.iter().enumerate() {
        if !cls.is_external() && is_static_type_descriptor(module, cls.descriptor) {
            defined_by_desc
                .entry(cls.descriptor)
                .or_insert_with(|| ClassId::new(ci as u32));
        }
    }
    module
        .classes
        .iter()
        .enumerate()
        .map(|(ci, cls)| {
            let cid = ClassId::new(ci as u32);
            if cls.is_external()
                && is_static_type_descriptor(module, cls.descriptor)
                && let Some(&def_cid) = defined_by_desc.get(&cls.descriptor)
            {
                def_cid
            } else {
                cid
            }
        })
        .collect()
}

#[inline]
pub(crate) fn canonicalize_class_id_in(cid: ClassId, canon_table: &[ClassId]) -> ClassId {
    canon_table.get(cid.index()).copied().unwrap_or(cid)
}

fn mark_class_and_canonical_referenced(
    cid: ClassId,
    canonical_static_record: &[ClassId],
    referenced: &mut [bool],
) {
    if let Some(slot) = referenced.get_mut(cid.index()) {
        *slot = true;
    }
    if let Some(&canon) = canonical_static_record.get(cid.index())
        && let Some(slot) = referenced.get_mut(canon.index())
    {
        *slot = true;
    }
}

fn mark_static_ty_references(
    ty: &Ty,
    canonical_static_record: &[ClassId],
    referenced: &mut [bool],
) {
    let mut stack = vec![ty];
    while let Some(cur) = stack.pop() {
        match cur {
            Ty::Static(StaticTy::Reference(rcid)) => {
                mark_class_and_canonical_referenced(*rcid, canonical_static_record, referenced);
            }
            Ty::Union(items) => {
                for item in items.iter() {
                    stack.push(item);
                }
            }
            _ => {}
        }
    }
}

fn collect_referenced_static_classes(
    module: &Module,
    static_types: &StaticTypeIndex,
    canonical_static_record: &[ClassId],
    null_type_class: Option<ClassId>,
) -> Vec<bool> {
    let n = module.classes.len();
    let mut referenced = vec![false; n];
    if let Some(null_cid) = null_type_class {
        mark_class_and_canonical_referenced(null_cid, canonical_static_record, &mut referenced);
    }
    for (ci, cls) in module.classes.iter().enumerate() {
        let cid = ClassId::new(ci as u32);
        if let Some(sup) = cls.super_class {
            mark_class_and_canonical_referenced(sup, canonical_static_record, &mut referenced);
        }
        for &iface in &cls.interfaces {
            mark_class_and_canonical_referenced(iface, canonical_static_record, &mut referenced);
        }
        match static_types.class_type(cid) {
            None | Some(StaticClassType::Nominal(_)) => {}
            Some(
                StaticClassType::FixedArray { elem } | StaticClassType::PrimitiveReflect(elem),
            ) => {
                mark_static_ty_references(elem, canonical_static_record, &mut referenced);
            }
            Some(StaticClassType::Union { members }) => {
                for member in members {
                    mark_static_ty_references(member, canonical_static_record, &mut referenced);
                }
            }
        }
    }
    for val in &module.values {
        mark_static_ty_references(&val.ty, canonical_static_record, &mut referenced);
    }
    for fd in &module.functions {
        if let Some(ref sig) = fd.sig {
            for pty in &sig.param_tys {
                mark_static_ty_references(pty, canonical_static_record, &mut referenced);
            }
            if let Some(ref rty) = sig.return_ty {
                mark_static_ty_references(rty, canonical_static_record, &mut referenced);
            }
        }
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else {
                continue;
            };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::EtsNullValue => {
                        if let Some(null_cid) = resolve_ets_null_value_class(
                            module,
                            inst.result,
                            static_types,
                            canonical_static_record,
                            null_type_class,
                        ) {
                            mark_class_and_canonical_referenced(
                                null_cid,
                                canonical_static_record,
                                &mut referenced,
                            );
                        }
                    }
                    Op::NewObject { class }
                    | Op::NewArray {
                        array_class: class, ..
                    }
                    | Op::LoadField { class, .. }
                    | Op::StoreField { class, .. }
                    | Op::LoadType { class }
                    | Op::CheckCast { target: class, .. }
                    | Op::StaticInstanceOf { target: class, .. } => {
                        mark_class_and_canonical_referenced(
                            *class,
                            canonical_static_record,
                            &mut referenced,
                        );
                    }
                    Op::CallVirt { callee, .. } => {
                        if let Some(cfd) = module.func(*callee) {
                            mark_class_and_canonical_referenced(
                                cfd.class_id,
                                canonical_static_record,
                                &mut referenced,
                            );
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    referenced
}

fn should_index_static_class(
    module: &Module,
    static_types: &StaticTypeIndex,
    rcid: ClassId,
    cls_data: &erek_ir::ClassData,
    is_referenced: bool,
    has_owner_module_record: bool,
) -> bool {
    if cls_data.modifiers.contains(Modifiers::ANNOTATION)
        || crate::module_link::is_metadata_class(module, cls_data)
    {
        return false;
    }
    let desc = module.sym.resolve(cls_data.descriptor).unwrap_or("");
    if cls_data.super_class.is_some() || !cls_data.interfaces.is_empty() || is_referenced {
        return true;
    }
    let is_etsglobal = desc == "LETSGLOBAL;" || desc.ends_with("/ETSGLOBAL;");
    let has_dynamic_method = cls_data.methods.iter().any(|&fid| {
        module.func(fid).is_some_and(|f| {
            f.dialect == erek_ir::Dialect::DynamicEcma
                && f.role != erek_ir::module::FuncRole::SyntheticHarness
        })
    });
    let has_non_default_static_shape = static_types
        .class_type(rcid)
        .is_some_and(|st| !st.is_default_regular());
    !has_owner_module_record
        && module.class_module_record(rcid).is_none()
        && !cls_data.role.is_module_record()
        && !crate::module_link::is_global_class(module, cls_data)
        && !is_etsglobal
        && !has_dynamic_method
        && (cls_data.source_lang == SourceLang::ArkTS
            || has_non_default_static_shape
            || cls_data.modifiers.intersects(
                Modifiers::INTERFACE
                    .union(Modifiers::ABSTRACT)
                    .union(Modifiers::EXTERNAL)
                    .union(Modifiers::FINAL)
                    .union(Modifiers::PUBLIC),
            )
            || desc.starts_with('[')
            || (desc.starts_with("{U") && desc.ends_with('}'))
            || cls_data
                .fields
                .iter()
                .any(|f| matches!(f.ty, Ty::Static(_)))
            || cls_data.methods.iter().any(|&fid| {
                module
                    .func(fid)
                    .is_some_and(|f| f.dialect == erek_ir::Dialect::StaticArkTS)
            }))
}

fn is_static_type_descriptor(module: &Module, desc_sym: Sym) -> bool {
    let Some(desc) = module.sym.resolve(desc_sym) else {
        return false;
    };
    if desc == "L_GLOBAL;" || desc == "LETSGLOBAL;" || desc.ends_with("/ETSGLOBAL;") {
        return false;
    }
    (desc.starts_with('L') && desc.ends_with(';'))
        || desc.starts_with('[')
        || (desc.starts_with("{U") && desc.ends_with('}'))
}

struct ExpandedUnionArms {
    arms: Vec<ClassId>,
    all_arms_nominal: bool,
    sound_complete_arms: bool,
}

fn is_concrete_instantiable_static_class_with(
    module: &Module,
    static_types: &StaticTypeIndex,
    cid: ClassId,
) -> bool {
    module.class(cid).is_some_and(|cls| {
        !cls.is_external()
            && !cls
                .modifiers
                .intersects(Modifiers::INTERFACE.union(Modifiers::ABSTRACT))
            && matches!(
                static_types.class_type(cid),
                Some(StaticClassType::Nominal(_))
            )
    })
}

fn is_static_nullptr_val(module: &Module, val: ValueId) -> bool {
    match module.value(val).map(|v| v.def) {
        Some(ValueDef::Const(cid)) => matches!(module.consts.get(cid), Some(ConstView::Null)),
        Some(ValueDef::Inst(iid)) => match module.inst(iid).map(|i| &i.op) {
            Some(Op::LoadConst(cid)) => matches!(module.consts.get(*cid), Some(ConstView::Null)),
            _ => false,
        },
        _ => false,
    }
}

fn has_open_static_field_mutation(
    module: &Module,
    static_types: &StaticTypeIndex,
    canon_table: &[ClassId],
) -> bool {
    for (fi, fd) in module.functions.iter().enumerate() {
        let caller = FuncId::new(fi as u32);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else {
                continue;
            };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::StorePropDyn { .. } | Op::StoreOwnPropDyn { .. } => return true,
                    Op::CallStatic { callee, args }
                        if module.func(*callee).is_some_and(|cfd| cfd.is_bodyless())
                            && !args.is_empty()
                            && !is_clean_external_static_super_ctor_call(
                                module,
                                caller,
                                *callee,
                                args,
                                static_types,
                                canon_table,
                            )
                            && args
                                .iter()
                                .any(|&a| !is_definitely_static_scalar_val(module, a)) =>
                    {
                        return true;
                    }
                    _ => {}
                }
            }
        }
    }
    false
}

fn is_definitely_static_scalar_val(module: &Module, val: ValueId) -> bool {
    matches!(
        module.value(val).map(|v| &v.ty),
        Some(Ty::Static(
            StaticTy::Void
                | StaticTy::U1
                | StaticTy::I8
                | StaticTy::U8
                | StaticTy::I16
                | StaticTy::U16
                | StaticTy::I32
                | StaticTy::U32
                | StaticTy::I64
                | StaticTy::U64
                | StaticTy::F32
                | StaticTy::F64
        ))
    )
}

/// Whether an [`Op::CallStatic`] from `caller` to `callee` is a clean constructor
/// delegation (`super(...)`) to an `EXTERNAL` proper canonical ancestor `<ctor>`
/// passing `caller`'s `this` at `args[0]` and only static scalar primitives in
/// `args[1..]`, which initializes base object header slots without escaping `this`
/// or any heap argument to external mutators (`#67`, `#146`).
pub(crate) fn is_clean_external_static_super_ctor_call(
    module: &Module,
    caller: FuncId,
    callee: FuncId,
    args: &[ValueId],
    static_types: &StaticTypeIndex,
    canon_table: &[ClassId],
) -> bool {
    let Some(&arg0) = args.first() else {
        return false;
    };
    if !args[1..]
        .iter()
        .all(|&a| is_definitely_static_scalar_val(module, a))
    {
        return false;
    }
    let (Some(caller_fd), Some(callee_fd)) = (module.func(caller), module.func(callee)) else {
        return false;
    };
    let is_instance_ctor = |fd: &FunctionData| {
        !fd.modifiers.contains(Modifiers::STATIC)
            && (fd.kind == FunctionKind::Constructor
                || module.sym.resolve(fd.name) == Some("<ctor>"))
    };
    if !is_instance_ctor(caller_fd) || !is_instance_ctor(callee_fd) {
        return false;
    }
    if !callee_fd.is_bodyless()
        || !callee_fd.is_external()
        || callee_fd.modifiers.contains(Modifiers::NATIVE)
    {
        return false;
    }
    let canon_caller = canonicalize_class_id_in(caller_fd.class_id, canon_table);
    let canon_callee = canonicalize_class_id_in(callee_fd.class_id, canon_table);
    if !module
        .class(callee_fd.class_id)
        .is_some_and(|c| c.is_external())
        || !module.class(canon_callee).is_some_and(|c| c.is_external())
    {
        return false;
    }
    let Some(caller_this) = frame_slots_of(module, caller)
        .and_then(|slots| slots.this_index())
        .and_then(|idx| caller_fd.params.get(idx).copied())
    else {
        return false;
    };
    peel_movs(module, arg0) == caller_this
        && canon_caller != canon_callee
        && static_types.is_class_subtype(canon_caller, canon_callee, ArrayVariance::Covariant)
        && !static_types.is_class_subtype(canon_callee, canon_caller, ArrayVariance::Covariant)
}

/// Resolve the field name [`Sym`] for `(class, field)` in `module`.
#[must_use]
pub(crate) fn resolve_field_sym(module: &Module, class: ClassId, field: FieldId) -> Option<Sym> {
    module
        .class(class)
        .and_then(|c| c.fields.get(field.index()))
        .map(|f| f.name)
}

/// Resolve both the canonical declaring [`ClassId`] (redirecting `EXTERNAL` stubs
/// to concrete merged-module definitions when present via `canon_table`) and the
/// canonical `(declaring_class_descriptor_sym, field_name_sym)` key for
/// [`Op::LoadStaticField`] / [`Op::StoreStaticField`] (`#67`, `#146`).
#[must_use]
pub(crate) fn canonical_static_field_decl_and_key_with(
    module: &Module,
    class: ClassId,
    field: FieldId,
    canon_table: &[ClassId],
) -> Option<(ClassId, (Sym, Sym))> {
    let field_name = resolve_field_sym(module, class, field)?;
    let canon_start = canonicalize_class_id_in(class, canon_table);
    let mut decl_cid = canon_start;
    let mut found_on_chain = false;
    let mut cur = Some(canon_start);
    let mut visited = HashSet::new();
    while let Some(cid) = cur {
        if !visited.insert(cid) {
            break;
        }
        let Some(cls) = module.class(cid) else {
            break;
        };
        if cls
            .fields
            .iter()
            .any(|f| f.name == field_name && f.modifiers.contains(Modifiers::STATIC))
        {
            decl_cid = cid;
            found_on_chain = true;
        }
        cur = cls
            .super_class
            .map(|sup| canonicalize_class_id_in(sup, canon_table));
    }
    if !found_on_chain {
        for icid in collect_transitive_interfaces_of_class_with(module, canon_start, canon_table) {
            if module.class(icid).is_some_and(|ic| {
                ic.fields
                    .iter()
                    .any(|f| f.name == field_name && f.modifiers.contains(Modifiers::STATIC))
            }) {
                decl_cid = icid;
                break;
            }
        }
    }
    let decl_desc = module.class(decl_cid)?.descriptor;
    Some((decl_cid, (decl_desc, field_name)))
}

/// Resolve the canonical `(declaring_class_descriptor_sym, field_name_sym)` key
/// for [`Op::LoadStaticField`] / [`Op::StoreStaticField`] using a prebuilt
/// `canon_table`, walking `super_class` and transitive `interfaces` iteratively
/// to the highest ancestor declaring `field_name_sym` so inherited static field
/// accesses alias identically (`#67`, `#146`).
#[must_use]
pub(crate) fn canonical_static_field_key_with(
    module: &Module,
    class: ClassId,
    field: FieldId,
    canon_table: &[ClassId],
) -> Option<(Sym, Sym)> {
    canonical_static_field_decl_and_key_with(module, class, field, canon_table).map(|(_, key)| key)
}

/// Whether `sub` is equal to or a static subtype of `sup` under covariant
/// reference-array assignability ([`StaticTypeIndex::is_class_subtype`] with
/// [`ArrayVariance::Covariant`]; `#67`, `#146`).
///
/// Handles nominal inheritance (`super_class` + `interfaces`), `std.core.Object`
/// universal object root, `std.core.Null`, covariant reference fixed arrays,
/// union types, and descriptor-classified shapes iteratively with zero recursion.
///
/// # Performance
///
/// Builds a transient [`StaticTypeIndex`] (`O(|Module::classes|)`) on every
/// invocation. **Never call this standalone helper inside per-call, per-block,
/// or per-class loops**; instead call
/// [`CallGraph::is_static_subtype_of`](crate::callgraph::CallGraph::is_static_subtype_of)
/// on a built [`CallGraph`](crate::callgraph::CallGraph) or precompute
/// [`StaticTypeIndex::build`] once per module.
#[must_use]
pub fn is_static_subtype_of(module: &Module, sub: ClassId, sup: ClassId) -> bool {
    StaticTypeIndex::build(module).is_class_subtype(sub, sup, ArrayVariance::Covariant)
}

type LazyDefinedClassMap = Option<HashMap<Sym, ClassId>>;

#[inline]
fn canonicalize_class_id_lazy(
    module: &Module,
    cid: ClassId,
    defined_by_desc: &mut LazyDefinedClassMap,
) -> ClassId {
    let Some(cls) = module.class(cid) else {
        return cid;
    };
    if !cls.is_external() || !is_static_type_descriptor(module, cls.descriptor) {
        return cid;
    }
    let map = defined_by_desc.get_or_insert_with(|| {
        let mut m = HashMap::new();
        for (ci, cand) in module.classes.iter().enumerate() {
            if !cand.is_external() && is_static_type_descriptor(module, cand.descriptor) {
                m.entry(cand.descriptor)
                    .or_insert_with(|| ClassId::new(ci as u32));
            }
        }
        m
    });
    map.get(&cls.descriptor).copied().unwrap_or(cid)
}

fn collect_transitive_interfaces_of_class_lazy(
    module: &Module,
    start_class: ClassId,
    defined_by_desc: &mut LazyDefinedClassMap,
) -> Vec<ClassId> {
    let mut all_ifaces = Vec::new();
    let mut iface_q = VecDeque::new();
    let mut vis_iface = HashSet::new();

    let mut cur = Some(canonicalize_class_id_lazy(
        module,
        start_class,
        defined_by_desc,
    ));
    let mut vis_cls = HashSet::new();
    while let Some(cid) = cur {
        if !vis_cls.insert(cid) {
            break;
        }
        let Some(cls) = module.class(cid) else {
            break;
        };
        if cls.modifiers.contains(Modifiers::INTERFACE) && vis_iface.insert(cid) {
            all_ifaces.push(cid);
            iface_q.push_back(cid);
        }
        for &raw_icid in &cls.interfaces {
            let icid = canonicalize_class_id_lazy(module, raw_icid, defined_by_desc);
            if vis_iface.insert(icid) {
                all_ifaces.push(icid);
                iface_q.push_back(icid);
            }
        }
        cur = cls
            .super_class
            .map(|sup| canonicalize_class_id_lazy(module, sup, defined_by_desc));
    }

    while let Some(icid) = iface_q.pop_front() {
        let Some(icls) = module.class(icid) else {
            continue;
        };
        if let Some(raw_isup) = icls.super_class {
            let isup = canonicalize_class_id_lazy(module, raw_isup, defined_by_desc);
            if module
                .class(isup)
                .is_some_and(|c| c.modifiers.contains(Modifiers::INTERFACE))
                && vis_iface.insert(isup)
            {
                all_ifaces.push(isup);
                iface_q.push_back(isup);
            }
        }
        for &raw_parent_iface in &icls.interfaces {
            let parent_iface =
                canonicalize_class_id_lazy(module, raw_parent_iface, defined_by_desc);
            if vis_iface.insert(parent_iface) {
                all_ifaces.push(parent_iface);
                iface_q.push_back(parent_iface);
            }
        }
    }
    all_ifaces
}

/// Resolve the concrete virtual or default-interface method dispatched when
/// invoking `declared_callee` on an instance of `concrete_class` (`#67`, `#146`).
///
/// Walks `concrete_class` → `super_class` iteratively to find the most-specific
/// non-static method matching `declared_callee`'s name and explicit parameter
/// signature (`&sig.param_tys[formal_offset..]`, never comparing `param_tys[0]`
/// receiver `ClassId`), falling back to maximally-specific default interface
/// methods across transitive `interfaces`. Returns `Some(fid)` only when the
/// winning declaration does not carry [`Modifiers::ABSTRACT`].
///
/// # Performance
///
/// - `O(depth)` (zero module-wide scan) when all visited ancestor [`ClassId`]s
///   are internal and `<= 1` default-interface candidate matches.
/// - `O(|Module::classes| + depth)` when canonicalizing external stubs (via a
///   single lazily constructed descriptor map) or ranking `>= 2` competing
///   default-interface candidates via [`StaticTypeIndex`].
/// - Multi-query loops should bind a [`crate::callgraph::StaticDispatchView`]
///   once via [`crate::callgraph::CallGraph::static_dispatch_for`] instead of
///   calling this standalone helper repeatedly.
#[must_use]
pub fn resolve_static_virtual_method_on_class(
    module: &Module,
    concrete_class: ClassId,
    declared_callee: FuncId,
) -> Option<FuncId> {
    let decl_fd = module.func(declared_callee)?;
    if !is_virtual_candidate_func(module, decl_fd) {
        return None;
    }
    let mut lazy_canon: LazyDefinedClassMap = None;
    let start_cid = canonicalize_class_id_lazy(module, concrete_class, &mut lazy_canon);
    module.class(start_cid)?;

    let mut cur = Some(start_cid);
    let mut visited = HashSet::new();
    while let Some(cid) = cur {
        if !visited.insert(cid) {
            break;
        }
        let Some(cls) = module.class(cid) else {
            break;
        };
        if !cls.modifiers.contains(Modifiers::INTERFACE)
            && let Some(mfid) = find_matching_virtual_method_on_single_class(module, cls, decl_fd)
        {
            let mfd = module.func(mfid)?;
            return (!mfd.modifiers.contains(Modifiers::ABSTRACT)).then_some(mfid);
        }
        cur = cls
            .super_class
            .map(|sup| canonicalize_class_id_lazy(module, sup, &mut lazy_canon));
    }

    let mut candidates = Vec::new();
    for icid in collect_transitive_interfaces_of_class_lazy(module, start_cid, &mut lazy_canon) {
        let Some(icls) = module.class(icid) else {
            continue;
        };
        if let Some(mfid) = find_matching_virtual_method_on_single_class(module, icls, decl_fd)
            && module
                .func(mfid)
                .is_some_and(|fd| !fd.modifiers.contains(Modifiers::ABSTRACT))
        {
            candidates.push((icid, mfid));
        }
    }
    if candidates.len() <= 1 {
        return candidates.first().map(|&(_, fid)| fid);
    }
    let static_types = StaticTypeIndex::build(module);
    pick_maximally_specific_interface_method(&candidates, &static_types)
}

#[must_use]
pub(crate) fn resolve_static_virtual_method_on_class_indexed(
    module: &Module,
    concrete_class: ClassId,
    declared_callee: FuncId,
    canon_table: &[ClassId],
    static_types: &StaticTypeIndex,
) -> Option<FuncId> {
    let decl_fd = module.func(declared_callee)?;
    if !is_virtual_candidate_func(module, decl_fd) {
        return None;
    }
    let start_cid = canonicalize_class_id_in(concrete_class, canon_table);
    module.class(start_cid)?;

    // Phase 1: Iterative `start_cid` -> `super_class` chain walk (redirecting external stubs).
    let mut cur = Some(start_cid);
    let mut visited = HashSet::new();
    while let Some(cid) = cur {
        if !visited.insert(cid) {
            break;
        }
        let Some(cls) = module.class(cid) else {
            break;
        };
        if !cls.modifiers.contains(Modifiers::INTERFACE)
            && let Some(mfid) = find_matching_virtual_method_on_single_class(module, cls, decl_fd)
        {
            let mfd = module.func(mfid)?;
            return (!mfd.modifiers.contains(Modifiers::ABSTRACT)).then_some(mfid);
        }
        cur = cls
            .super_class
            .map(|sup| canonicalize_class_id_in(sup, canon_table));
    }

    // Phase 2: Maximally-specific default interface method on transitive `interfaces`.
    resolve_default_interface_virtual_method_indexed(
        module,
        start_cid,
        decl_fd,
        canon_table,
        static_types,
    )
}

/// Name-based static instance method resolution on `concrete_class` for
/// [`Op::EtsCallByName`] (`#67`, `#146`).
///
/// Walks `concrete_class` → `super_class` iteratively and falls back to
/// maximally-specific default interface methods across transitive `interfaces`,
/// matching `method_name` and optional explicit source parameter count
/// `explicit_arity`. Returns `Some(fid)` only when
/// `!fd.modifiers.contains(Modifiers::ABSTRACT)`.
///
/// # Performance
///
/// - `O(depth)` (zero module-wide scan) when all visited ancestor [`ClassId`]s
///   are internal and `<= 1` default-interface candidate matches.
/// - `O(|Module::classes| + depth)` when canonicalizing external stubs (via a
///   single lazily constructed descriptor map) or ranking `>= 2` competing
///   default-interface candidates via [`StaticTypeIndex`].
/// - Multi-query loops should bind a [`crate::callgraph::StaticDispatchView`]
///   once via [`crate::callgraph::CallGraph::static_dispatch_for`] instead of
///   calling this standalone helper repeatedly.
#[must_use]
pub fn resolve_static_named_method_on_class(
    module: &Module,
    concrete_class: ClassId,
    method_name: Sym,
    explicit_arity: Option<usize>,
) -> Option<FuncId> {
    let mut lazy_canon: LazyDefinedClassMap = None;
    let start_cid = canonicalize_class_id_lazy(module, concrete_class, &mut lazy_canon);
    module.class(start_cid)?;

    let mut cur = Some(start_cid);
    let mut visited = HashSet::new();
    while let Some(cid) = cur {
        if !visited.insert(cid) {
            break;
        }
        let Some(cls) = module.class(cid) else {
            break;
        };
        if !cls.modifiers.contains(Modifiers::INTERFACE)
            && let Some(mfid) =
                find_matching_named_method_on_single_class(module, cls, method_name, explicit_arity)
        {
            let mfd = module.func(mfid)?;
            return (!mfd.modifiers.contains(Modifiers::ABSTRACT)).then_some(mfid);
        }
        cur = cls
            .super_class
            .map(|sup| canonicalize_class_id_lazy(module, sup, &mut lazy_canon));
    }

    let mut candidates = Vec::new();
    for icid in collect_transitive_interfaces_of_class_lazy(module, start_cid, &mut lazy_canon) {
        let Some(icls) = module.class(icid) else {
            continue;
        };
        if let Some(mfid) =
            find_matching_named_method_on_single_class(module, icls, method_name, explicit_arity)
            && module
                .func(mfid)
                .is_some_and(|fd| !fd.modifiers.contains(Modifiers::ABSTRACT))
        {
            candidates.push((icid, mfid));
        }
    }
    if candidates.len() <= 1 {
        return candidates.first().map(|&(_, fid)| fid);
    }
    let static_types = StaticTypeIndex::build(module);
    pick_maximally_specific_interface_method(&candidates, &static_types)
}

#[must_use]
pub(crate) fn resolve_static_named_method_on_class_indexed(
    module: &Module,
    concrete_class: ClassId,
    method_name: Sym,
    explicit_arity: Option<usize>,
    canon_table: &[ClassId],
    static_types: &StaticTypeIndex,
) -> Option<FuncId> {
    let start_cid = canonicalize_class_id_in(concrete_class, canon_table);
    module.class(start_cid)?;

    let mut cur = Some(start_cid);
    let mut visited = HashSet::new();
    while let Some(cid) = cur {
        if !visited.insert(cid) {
            break;
        }
        let Some(cls) = module.class(cid) else {
            break;
        };
        if !cls.modifiers.contains(Modifiers::INTERFACE)
            && let Some(mfid) =
                find_matching_named_method_on_single_class(module, cls, method_name, explicit_arity)
        {
            let mfd = module.func(mfid)?;
            return (!mfd.modifiers.contains(Modifiers::ABSTRACT)).then_some(mfid);
        }
        cur = cls
            .super_class
            .map(|sup| canonicalize_class_id_in(sup, canon_table));
    }

    resolve_default_interface_named_method_indexed(
        module,
        start_cid,
        method_name,
        explicit_arity,
        canon_table,
        static_types,
    )
}

fn static_formal_offset(fd: &FunctionData) -> usize {
    if fd.dialect == erek_ir::Dialect::StaticArkTS || fd.frame_abi.explicit {
        fd.frame_abi.slots.formal_offset()
    } else if fd.modifiers.contains(Modifiers::STATIC) {
        0
    } else {
        1
    }
}

fn static_explicit_arity(fd: &FunctionData) -> usize {
    let off = static_formal_offset(fd);
    fd.sig
        .as_ref()
        .and_then(|s| s.param_tys.len().checked_sub(off))
        .unwrap_or_else(|| fd.params.len().saturating_sub(off))
}

fn is_virtual_candidate_func(module: &Module, fd: &FunctionData) -> bool {
    !fd.modifiers.contains(Modifiers::STATIC)
        && fd.kind != FunctionKind::Constructor
        && module.sym.resolve(fd.name) != Some("<ctor>")
        && !crate::module_link::is_singleton_init_func(module, fd)
}

fn static_ty_equiv(module: &Module, lhs: &Ty, rhs: &Ty) -> bool {
    let mut stack = vec![(lhs, rhs)];
    while let Some((a, b)) = stack.pop() {
        if a == b {
            continue;
        }
        match (a, b) {
            (Ty::Static(StaticTy::Reference(ca)), Ty::Static(StaticTy::Reference(cb))) => {
                let same_desc = match (module.class(*ca), module.class(*cb)) {
                    (Some(da), Some(db)) => da.descriptor == db.descriptor,
                    _ => false,
                };
                if !same_desc {
                    return false;
                }
            }
            (Ty::Union(ua), Ty::Union(ub)) if ua.len() == ub.len() => {
                for (ea, eb) in ua.iter().zip(ub.iter()) {
                    stack.push((ea, eb));
                }
            }
            _ => return false,
        }
    }
    true
}

fn static_virtual_method_matches_declared(
    module: &Module,
    cand_fd: &FunctionData,
    decl_fd: &FunctionData,
) -> bool {
    if cand_fd.name != decl_fd.name || !is_virtual_candidate_func(module, cand_fd) {
        return false;
    }
    let cand_off = static_formal_offset(cand_fd);
    let decl_off = static_formal_offset(decl_fd);
    if let (Some(csig), Some(dsig)) = (&cand_fd.sig, &decl_fd.sig)
        && cand_off <= csig.param_tys.len()
        && decl_off <= dsig.param_tys.len()
    {
        let c_params = &csig.param_tys[cand_off..];
        let d_params = &dsig.param_tys[decl_off..];
        return c_params.len() == d_params.len()
            && c_params
                .iter()
                .zip(d_params.iter())
                .all(|(ct, dt)| static_ty_equiv(module, ct, dt));
    }
    static_explicit_arity(cand_fd) == static_explicit_arity(decl_fd)
}

fn static_named_method_matches(
    module: &Module,
    cand_fd: &FunctionData,
    method_name: Sym,
    explicit_arity: Option<usize>,
) -> bool {
    if cand_fd.name != method_name || !is_virtual_candidate_func(module, cand_fd) {
        return false;
    }
    let Some(req_arity) = explicit_arity else {
        return true;
    };
    let m_arity = static_explicit_arity(cand_fd);
    m_arity == req_arity
        || (cand_fd.modifiers.contains(Modifiers::VARARGS)
            && req_arity >= m_arity.saturating_sub(1))
}

fn find_matching_virtual_method_on_single_class(
    module: &Module,
    cls: &erek_ir::ClassData,
    decl_fd: &FunctionData,
) -> Option<FuncId> {
    let mut first_match: Option<FuncId> = None;
    for &mfid in &cls.methods {
        let Some(mfd) = module.func(mfid) else {
            continue;
        };
        if !static_virtual_method_matches_declared(module, mfd, decl_fd) {
            continue;
        }
        if first_match.is_none() {
            first_match = Some(mfid);
        }
        // Prefer non-synthetic or exact return-type match when covariant bridge
        // siblings coexist on the same class.
        if !mfd.is_synthetic() {
            let ret_exact = match (&mfd.sig, &decl_fd.sig) {
                (Some(cs), Some(ds)) => match (&cs.return_ty, &ds.return_ty) {
                    (Some(a), Some(b)) => static_ty_equiv(module, a, b),
                    (None, None) => true,
                    _ => false,
                },
                _ => true,
            };
            if ret_exact {
                return Some(mfid);
            }
            first_match = Some(mfid);
        }
    }
    first_match
}

fn find_matching_named_method_on_single_class(
    module: &Module,
    cls: &erek_ir::ClassData,
    method_name: Sym,
    explicit_arity: Option<usize>,
) -> Option<FuncId> {
    let mut first_match: Option<FuncId> = None;
    for &mfid in &cls.methods {
        let Some(mfd) = module.func(mfid) else {
            continue;
        };
        if !static_named_method_matches(module, mfd, method_name, explicit_arity) {
            continue;
        }
        if !mfd.is_synthetic() {
            return Some(mfid);
        }
        if first_match.is_none() {
            first_match = Some(mfid);
        }
    }
    first_match
}

fn collect_transitive_interfaces_of_class_with(
    module: &Module,
    start_class: ClassId,
    canon_table: &[ClassId],
) -> Vec<ClassId> {
    let mut all_ifaces = Vec::new();
    let mut iface_q = VecDeque::new();
    let mut vis_iface = HashSet::new();

    let mut cur = Some(canonicalize_class_id_in(start_class, canon_table));
    let mut vis_cls = HashSet::new();
    while let Some(cid) = cur {
        if !vis_cls.insert(cid) {
            break;
        }
        let Some(cls) = module.class(cid) else {
            break;
        };
        if cls.modifiers.contains(Modifiers::INTERFACE) && vis_iface.insert(cid) {
            all_ifaces.push(cid);
            iface_q.push_back(cid);
        }
        for &raw_icid in &cls.interfaces {
            let icid = canonicalize_class_id_in(raw_icid, canon_table);
            if vis_iface.insert(icid) {
                all_ifaces.push(icid);
                iface_q.push_back(icid);
            }
        }
        cur = cls
            .super_class
            .map(|sup| canonicalize_class_id_in(sup, canon_table));
    }

    while let Some(icid) = iface_q.pop_front() {
        let Some(icls) = module.class(icid) else {
            continue;
        };
        if let Some(raw_isup) = icls.super_class {
            let isup = canonicalize_class_id_in(raw_isup, canon_table);
            if module
                .class(isup)
                .is_some_and(|c| c.modifiers.contains(Modifiers::INTERFACE))
                && vis_iface.insert(isup)
            {
                all_ifaces.push(isup);
                iface_q.push_back(isup);
            }
        }
        for &raw_parent_iface in &icls.interfaces {
            let parent_iface = canonicalize_class_id_in(raw_parent_iface, canon_table);
            if vis_iface.insert(parent_iface) {
                all_ifaces.push(parent_iface);
                iface_q.push_back(parent_iface);
            }
        }
    }
    all_ifaces
}

#[inline]
fn pick_maximally_specific_interface_method(
    candidates: &[(ClassId, FuncId)],
    static_types: &StaticTypeIndex,
) -> Option<FuncId> {
    static_types.first_maximally_specific_candidate(candidates, ArrayVariance::Covariant)
}

fn resolve_default_interface_virtual_method_indexed(
    module: &Module,
    start_class: ClassId,
    decl_fd: &FunctionData,
    canon_table: &[ClassId],
    static_types: &StaticTypeIndex,
) -> Option<FuncId> {
    let mut candidates = Vec::new();
    for icid in collect_transitive_interfaces_of_class_with(module, start_class, canon_table) {
        let Some(icls) = module.class(icid) else {
            continue;
        };
        if let Some(mfid) = find_matching_virtual_method_on_single_class(module, icls, decl_fd)
            && module
                .func(mfid)
                .is_some_and(|fd| !fd.modifiers.contains(Modifiers::ABSTRACT))
        {
            candidates.push((icid, mfid));
        }
    }
    pick_maximally_specific_interface_method(&candidates, static_types)
}

fn resolve_default_interface_named_method_indexed(
    module: &Module,
    start_class: ClassId,
    method_name: Sym,
    explicit_arity: Option<usize>,
    canon_table: &[ClassId],
    static_types: &StaticTypeIndex,
) -> Option<FuncId> {
    let mut candidates = Vec::new();
    for icid in collect_transitive_interfaces_of_class_with(module, start_class, canon_table) {
        let Some(icls) = module.class(icid) else {
            continue;
        };
        if let Some(mfid) =
            find_matching_named_method_on_single_class(module, icls, method_name, explicit_arity)
            && module
                .func(mfid)
                .is_some_and(|fd| !fd.modifiers.contains(Modifiers::ABSTRACT))
        {
            candidates.push((icid, mfid));
        }
    }
    pick_maximally_specific_interface_method(&candidates, static_types)
}

#[cfg(test)]
thread_local! {
    static PEAK_PERS_BITSET_ARENA_NODES: Cell<usize> = const { Cell::new(0) };
    static PEAK_PERS_BITSET_MEMO_ENTRIES: Cell<usize> = const { Cell::new(0) };
    static PEAK_PERS_MIN_KEY_ARENA_NODES: Cell<usize> = const { Cell::new(0) };
    static PEAK_PERS_MIN_KEY_MEMO_ENTRIES: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_pers_bitset_arena_stats() {
    PEAK_PERS_BITSET_ARENA_NODES.with(|c| c.set(0));
    PEAK_PERS_BITSET_MEMO_ENTRIES.with(|c| c.set(0));
    PEAK_PERS_MIN_KEY_ARENA_NODES.with(|c| c.set(0));
    PEAK_PERS_MIN_KEY_MEMO_ENTRIES.with(|c| c.set(0));
}

#[cfg(test)]
pub(crate) fn peak_pers_bitset_arena_nodes() -> usize {
    PEAK_PERS_BITSET_ARENA_NODES.with(Cell::get)
}

#[cfg(test)]
pub(crate) fn peak_pers_bitset_memo_entries() -> usize {
    PEAK_PERS_BITSET_MEMO_ENTRIES.with(Cell::get)
}

#[cfg(test)]
pub(crate) fn peak_pers_min_key_arena_nodes() -> usize {
    PEAK_PERS_MIN_KEY_ARENA_NODES.with(Cell::get)
}

#[cfg(test)]
pub(crate) fn peak_pers_min_key_memo_entries() -> usize {
    PEAK_PERS_MIN_KEY_MEMO_ENTRIES.with(Cell::get)
}

#[cfg(test)]
fn record_pers_bitset_arena_stats(nodes: usize, memo_entries: usize) {
    PEAK_PERS_BITSET_ARENA_NODES.with(|c| {
        if nodes > c.get() {
            c.set(nodes);
        }
    });
    PEAK_PERS_BITSET_MEMO_ENTRIES.with(|c| {
        if memo_entries > c.get() {
            c.set(memo_entries);
        }
    });
}

#[cfg(test)]
fn record_pers_min_key_arena_stats(nodes: usize, memo_entries: usize) {
    PEAK_PERS_MIN_KEY_ARENA_NODES.with(|c| {
        if nodes > c.get() {
            c.set(nodes);
        }
    });
    PEAK_PERS_MIN_KEY_MEMO_ENTRIES.with(|c| {
        if memo_entries > c.get() {
            c.set(memo_entries);
        }
    });
}

#[inline]
fn next_seen_stamp(seen_stamp: &mut [u32], cur_stamp: &mut u32) -> u32 {
    *cur_stamp = cur_stamp.wrapping_add(1);
    if *cur_stamp == 0 {
        seen_stamp.fill(0);
        *cur_stamp = 1;
    }
    *cur_stamp
}

/// Hash-consed persistent binary radix bitset arena over `u64` leaf words
/// (`height H = ceil(log2(w_len.max(1)))`, `0` = canonical empty tree, `#146`).
///
/// Replaces `O(N * w_len)` dense `[u64]` matrices and `Box<[u64]>` tie keys
/// when `num_providers > 64` with `4`-byte `u32` root handles and `O((V + E) log P)`
/// structural sharing. Every binary operation (`or`, `and_not`,
/// `intersects_fixed_mask`) runs iteratively over an explicit heap workstack
/// with zero call-stack recursion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PersBitKind {
    Empty,
    Leaf { word_idx: u32, word: u64 },
    Branch { level: u8, left: u32, right: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PersBitNode {
    kind: PersBitKind,
    popcount: u32,
    first_bit: u32,
}

enum PersOrStep {
    Eval(u32, u32),
    Combine { key: (u32, u32), level: u8 },
}

enum PersAndNotStep {
    Eval(u32, u32),
    Combine { key: (u32, u32), level: u8 },
}

enum PersFixedIntersectStep {
    Eval(u32, u32),
    AfterLeft { root_x: u32, rx: u32, ry: u32 },
    FinishRight { root_x: u32 },
}

#[derive(Debug)]
struct PersBitSetArena {
    height: u8,
    nodes: Vec<PersBitNode>,
    leaf_map: HashMap<(u32, u64), u32>,
    branch_map: HashMap<(u8, u32, u32), u32>,
    or_memo: HashMap<(u32, u32), u32>,
    and_not_memo: HashMap<(u32, u32), u32>,
}

impl PersBitSetArena {
    fn new(w_len: usize) -> Self {
        let cap = w_len.max(1).next_power_of_two();
        let height = cap.trailing_zeros() as u8;
        let nodes = vec![PersBitNode {
            kind: PersBitKind::Empty,
            popcount: 0,
            first_bit: u32::MAX,
        }];
        Self {
            height,
            nodes,
            leaf_map: HashMap::new(),
            branch_map: HashMap::new(),
            or_memo: HashMap::new(),
            and_not_memo: HashMap::new(),
        }
    }

    #[cfg(test)]
    #[inline]
    fn node_count(&self) -> usize {
        self.nodes.len()
    }

    #[cfg(test)]
    #[inline]
    fn memo_entry_count(&self) -> usize {
        self.or_memo.len() + self.and_not_memo.len()
    }

    #[inline]
    fn popcount(&self, root: u32) -> u32 {
        self.nodes[root as usize].popcount
    }

    #[inline]
    fn first_bit(&self, root: u32) -> u32 {
        self.nodes[root as usize].first_bit
    }

    fn intern_leaf(&mut self, word_idx: u32, word: u64) -> u32 {
        if word == 0 {
            return 0;
        }
        if let Some(&id) = self.leaf_map.get(&(word_idx, word)) {
            return id;
        }
        let id = self.nodes.len() as u32;
        self.nodes.push(PersBitNode {
            kind: PersBitKind::Leaf { word_idx, word },
            popcount: word.count_ones(),
            first_bit: (word_idx << 6) + word.trailing_zeros(),
        });
        self.leaf_map.insert((word_idx, word), id);
        id
    }

    fn intern_branch(&mut self, level: u8, left: u32, right: u32) -> u32 {
        if left == 0 && right == 0 {
            return 0;
        }
        if let Some(&id) = self.branch_map.get(&(level, left, right)) {
            return id;
        }
        let popcount = self.nodes[left as usize]
            .popcount
            .saturating_add(self.nodes[right as usize].popcount);
        let first_bit = if left != 0 {
            self.nodes[left as usize].first_bit
        } else {
            self.nodes[right as usize].first_bit
        };
        let id = self.nodes.len() as u32;
        self.nodes.push(PersBitNode {
            kind: PersBitKind::Branch { level, left, right },
            popcount,
            first_bit,
        });
        self.branch_map.insert((level, left, right), id);
        id
    }

    fn contains_bit(&self, mut cur: u32, bit: u32) -> bool {
        if cur == 0 {
            return false;
        }
        let word_idx = bit >> 6;
        let mask = 1u64 << (bit & 63);
        loop {
            match self.nodes[cur as usize].kind {
                PersBitKind::Empty => return false,
                PersBitKind::Leaf {
                    word_idx: leaf_w,
                    word,
                } => return leaf_w == word_idx && (word & mask) != 0,
                PersBitKind::Branch { level, left, right } => {
                    let half = 1u32 << (level - 1);
                    cur = if (word_idx & half) == 0 { left } else { right };
                    if cur == 0 {
                        return false;
                    }
                }
            }
        }
    }

    fn set_bit(&mut self, root: u32, bit: u32) -> u32 {
        let word_idx = bit >> 6;
        let mask = 1u64 << (bit & 63);
        let mut path: [(u8, bool, u32); 24] = [(0, false, 0); 24];
        let mut path_len = 0usize;
        let mut cur = root;
        let mut lvl = self.height;
        while lvl >= 1 {
            let go_right = (word_idx & (1u32 << (lvl - 1))) != 0;
            let (sibling, next_cur) = match self.nodes[cur as usize].kind {
                PersBitKind::Branch { left, right, .. } => {
                    if go_right {
                        (left, right)
                    } else {
                        (right, left)
                    }
                }
                _ => (0, 0),
            };
            path[path_len] = (lvl, go_right, sibling);
            path_len += 1;
            cur = next_cur;
            lvl -= 1;
        }
        let old_word = match self.nodes[cur as usize].kind {
            PersBitKind::Leaf { word, .. } => word,
            _ => 0,
        };
        let new_word = old_word | mask;
        if new_word == old_word {
            return root;
        }
        let mut child = self.intern_leaf(word_idx, new_word);
        while path_len > 0 {
            path_len -= 1;
            let (b_lvl, go_right, sibling) = path[path_len];
            child = if go_right {
                self.intern_branch(b_lvl, sibling, child)
            } else {
                self.intern_branch(b_lvl, child, sibling)
            };
        }
        child
    }

    fn clear_bit(&mut self, root: u32, bit: u32) -> u32 {
        if root == 0 {
            return 0;
        }
        let word_idx = bit >> 6;
        let mask = 1u64 << (bit & 63);
        let mut path: [(u8, bool, u32); 24] = [(0, false, 0); 24];
        let mut path_len = 0usize;
        let mut cur = root;
        let mut lvl = self.height;
        while lvl >= 1 {
            let go_right = (word_idx & (1u32 << (lvl - 1))) != 0;
            let (sibling, next_cur) = match self.nodes[cur as usize].kind {
                PersBitKind::Branch { left, right, .. } => {
                    if go_right {
                        (left, right)
                    } else {
                        (right, left)
                    }
                }
                _ => return root,
            };
            if next_cur == 0 {
                return root;
            }
            path[path_len] = (lvl, go_right, sibling);
            path_len += 1;
            cur = next_cur;
            lvl -= 1;
        }
        let old_word = match self.nodes[cur as usize].kind {
            PersBitKind::Leaf { word, .. } => word,
            _ => return root,
        };
        let new_word = old_word & !mask;
        if new_word == old_word {
            return root;
        }
        let mut child = self.intern_leaf(word_idx, new_word);
        while path_len > 0 {
            path_len -= 1;
            let (b_lvl, go_right, sibling) = path[path_len];
            child = if go_right {
                self.intern_branch(b_lvl, sibling, child)
            } else {
                self.intern_branch(b_lvl, child, sibling)
            };
        }
        child
    }

    #[inline]
    fn try_or_fast(&self, a: u32, b: u32) -> Option<u32> {
        if a == 0 {
            return Some(b);
        }
        if b == 0 || a == b {
            return Some(a);
        }
        let key = if a <= b { (a, b) } else { (b, a) };
        self.or_memo.get(&key).copied()
    }

    fn or(&mut self, a: u32, b: u32) -> u32 {
        if let Some(fast) = self.try_or_fast(a, b) {
            return fast;
        }
        let mut stack: Vec<PersOrStep> = vec![PersOrStep::Eval(a, b)];
        let mut vals: Vec<u32> = Vec::new();
        while let Some(step) = stack.pop() {
            match step {
                PersOrStep::Eval(x, y) => {
                    if let Some(fast) = self.try_or_fast(x, y) {
                        vals.push(fast);
                        continue;
                    }
                    let key = if x <= y { (x, y) } else { (y, x) };
                    match (self.nodes[x as usize].kind, self.nodes[y as usize].kind) {
                        (
                            PersBitKind::Leaf { word_idx, word: wx },
                            PersBitKind::Leaf { word: wy, .. },
                        ) => {
                            let id = self.intern_leaf(word_idx, wx | wy);
                            self.or_memo.insert(key, id);
                            vals.push(id);
                        }
                        (
                            PersBitKind::Branch {
                                level,
                                left: lx,
                                right: rx,
                            },
                            PersBitKind::Branch {
                                left: ly,
                                right: ry,
                                ..
                            },
                        ) => {
                            stack.push(PersOrStep::Combine { key, level });
                            stack.push(PersOrStep::Eval(rx, ry));
                            stack.push(PersOrStep::Eval(lx, ly));
                        }
                        _ => vals.push(0),
                    }
                }
                PersOrStep::Combine { key, level } => {
                    let right = vals.pop().unwrap_or(0);
                    let left = vals.pop().unwrap_or(0);
                    let id = self.intern_branch(level, left, right);
                    self.or_memo.insert(key, id);
                    vals.push(id);
                }
            }
        }
        vals.pop().unwrap_or(0)
    }

    #[inline]
    fn try_and_not_fast(&self, a: u32, b: u32) -> Option<u32> {
        if a == 0 || a == b {
            return Some(0);
        }
        if b == 0 {
            return Some(a);
        }
        self.and_not_memo.get(&(a, b)).copied()
    }

    fn and_not(&mut self, a: u32, b: u32) -> u32 {
        if let Some(fast) = self.try_and_not_fast(a, b) {
            return fast;
        }
        let mut stack: Vec<PersAndNotStep> = vec![PersAndNotStep::Eval(a, b)];
        let mut vals: Vec<u32> = Vec::new();
        while let Some(step) = stack.pop() {
            match step {
                PersAndNotStep::Eval(x, y) => {
                    if let Some(fast) = self.try_and_not_fast(x, y) {
                        vals.push(fast);
                        continue;
                    }
                    let key = (x, y);
                    match (self.nodes[x as usize].kind, self.nodes[y as usize].kind) {
                        (
                            PersBitKind::Leaf { word_idx, word: wa },
                            PersBitKind::Leaf { word: wb, .. },
                        ) => {
                            let id = self.intern_leaf(word_idx, wa & !wb);
                            self.and_not_memo.insert(key, id);
                            vals.push(id);
                        }
                        (
                            PersBitKind::Branch {
                                level,
                                left: la,
                                right: ra,
                            },
                            PersBitKind::Branch {
                                left: lb,
                                right: rb,
                                ..
                            },
                        ) => {
                            stack.push(PersAndNotStep::Combine { key, level });
                            stack.push(PersAndNotStep::Eval(ra, rb));
                            stack.push(PersAndNotStep::Eval(la, lb));
                        }
                        _ => vals.push(0),
                    }
                }
                PersAndNotStep::Combine { key, level } => {
                    let right = vals.pop().unwrap_or(0);
                    let left = vals.pop().unwrap_or(0);
                    let id = self.intern_branch(level, left, right);
                    self.and_not_memo.insert(key, id);
                    vals.push(id);
                }
            }
        }
        vals.pop().unwrap_or(0)
    }

    /// Check whether `root` intersects a single fixed `fixed_mask` root using a
    /// 1D node-indexed `memo_1d` (`0 = unknown, 1 = false, 2 = true`,
    /// `O(|self.nodes|)` total memory & work across all queries; `#146`).
    ///
    /// Because every non-empty node in [`PersBitSetArena`] encodes a unique
    /// `(level, prefix)` span over `[0..cap)` (`word_idx` is part of each leaf
    /// key), any node `x` in `self.nodes` aligns with at most one node `y` in a
    /// fixed `fixed_mask` tree.
    fn intersects_fixed_mask(&self, root: u32, fixed_mask: u32, memo_1d: &mut Vec<u8>) -> bool {
        if root == 0 || fixed_mask == 0 {
            return false;
        }
        if root == fixed_mask {
            return true;
        }
        if memo_1d.len() < self.nodes.len() {
            memo_1d.resize(self.nodes.len(), 0);
        }
        match memo_1d[root as usize] {
            1 => return false,
            2 => return true,
            _ => {}
        }
        let mut stack: Vec<PersFixedIntersectStep> =
            vec![PersFixedIntersectStep::Eval(root, fixed_mask)];
        let mut vals: Vec<bool> = Vec::new();
        while let Some(step) = stack.pop() {
            match step {
                PersFixedIntersectStep::Eval(x, y) => {
                    if x == 0 || y == 0 {
                        vals.push(false);
                        continue;
                    }
                    if x == y {
                        memo_1d[x as usize] = 2;
                        vals.push(true);
                        continue;
                    }
                    match memo_1d[x as usize] {
                        1 => {
                            vals.push(false);
                            continue;
                        }
                        2 => {
                            vals.push(true);
                            continue;
                        }
                        _ => {}
                    }
                    match (self.nodes[x as usize].kind, self.nodes[y as usize].kind) {
                        (
                            PersBitKind::Leaf { word: wx, .. },
                            PersBitKind::Leaf { word: wy, .. },
                        ) => {
                            let hit = (wx & wy) != 0;
                            memo_1d[x as usize] = if hit { 2 } else { 1 };
                            vals.push(hit);
                        }
                        (
                            PersBitKind::Branch {
                                left: lx,
                                right: rx,
                                ..
                            },
                            PersBitKind::Branch {
                                left: ly,
                                right: ry,
                                ..
                            },
                        ) => {
                            stack.push(PersFixedIntersectStep::AfterLeft { root_x: x, rx, ry });
                            stack.push(PersFixedIntersectStep::Eval(lx, ly));
                        }
                        _ => vals.push(false),
                    }
                }
                PersFixedIntersectStep::AfterLeft { root_x, rx, ry } => {
                    let left_hit = vals.pop().unwrap_or(false);
                    if left_hit {
                        memo_1d[root_x as usize] = 2;
                        vals.push(true);
                    } else {
                        stack.push(PersFixedIntersectStep::FinishRight { root_x });
                        stack.push(PersFixedIntersectStep::Eval(rx, ry));
                    }
                }
                PersFixedIntersectStep::FinishRight { root_x } => {
                    let right_hit = vals.pop().unwrap_or(false);
                    memo_1d[root_x as usize] = if right_hit { 2 } else { 1 };
                    vals.push(right_hit);
                }
            }
        }
        vals.pop().unwrap_or(false)
    }

    fn collect_set_bits_into(&self, root: u32, flags: &mut [bool]) {
        if root == 0 {
            return;
        }
        let mut stack = vec![root];
        while let Some(cur) = stack.pop() {
            match self.nodes[cur as usize].kind {
                PersBitKind::Empty => {}
                PersBitKind::Leaf { word_idx, mut word } => {
                    let base = (word_idx as usize) << 6;
                    while word != 0 {
                        let bit = word.trailing_zeros() as usize;
                        word &= word - 1;
                        if let Some(slot) = flags.get_mut(base + bit) {
                            *slot = true;
                        }
                    }
                }
                PersBitKind::Branch { left, right, .. } => {
                    if right != 0 {
                        stack.push(right);
                    }
                    if left != 0 {
                        stack.push(left);
                    }
                }
            }
        }
    }

    fn collect_mapped_funcs(&self, root: u32, slot_to_func: &[FuncId]) -> Vec<FuncId> {
        if root == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(self.popcount(root) as usize);
        let mut stack = vec![root];
        while let Some(cur) = stack.pop() {
            match self.nodes[cur as usize].kind {
                PersBitKind::Empty => {}
                PersBitKind::Leaf { word_idx, mut word } => {
                    let base = (word_idx as usize) << 6;
                    while word != 0 {
                        let bit = word.trailing_zeros() as usize;
                        word &= word - 1;
                        if let Some(&fid) = slot_to_func.get(base + bit) {
                            out.push(fid);
                        }
                    }
                }
                PersBitKind::Branch { left, right, .. } => {
                    if right != 0 {
                        stack.push(right);
                    }
                    if left != 0 {
                        stack.push(left);
                    }
                }
            }
        }
        out
    }
}

#[inline]
fn merge_own_and_super_provider(
    own: Option<(u32, u32, FuncId)>,
    sup: Option<(u32, u32, FuncId)>,
) -> Option<(u32, u32, FuncId)> {
    match (own, sup) {
        (Some((d_own, s_own, f_own)), Some((d_sup, s_sup, f_sup))) => {
            if d_own <= d_sup {
                Some((d_own, s_own, f_own))
            } else {
                Some((d_sup, s_sup, f_sup))
            }
        }
        (a, b) => a.or(b),
    }
}

/// Linear / near-linear `O((V_up + E_up) log P)` per-query default-interface
/// method resolver across a CHA subtype cone (`#146`).
struct ConeDefaultInterfaceResolver {
    resolved: Option<HashMap<ClassId, FuncId>>,
}

struct ConeUpwardGraph {
    class_nodes: Vec<ClassId>,
    class_id_to_idx: HashMap<ClassId, u32>,
    class_super_idx: Vec<u32>,
    class_direct_ifaces: Vec<Vec<u32>>,
    iface_fwd: Vec<Vec<u32>>,
    rev_iface: Vec<Vec<u32>>,
    providers: Vec<(ClassId, u32, FuncId)>,
    iface_provider_slot: Vec<u32>,
    class_sccs: Vec<Vec<u32>>,
}

impl ConeUpwardGraph {
    /// Solve the exact first-encountered `(provider_slot, FuncId)`
    /// (`collect_transitive_interfaces_of_class_with` BFS order) for every class
    /// node in `0..self.class_nodes.len()` restricted to providers accepted by
    /// `allow_provider` (`O(V_up + E_up)` time & memory).
    fn solve_first_provider<P>(&self, mut allow_provider: P) -> Vec<Option<(u32, FuncId)>>
    where
        P: FnMut(u32) -> bool,
    {
        let num_ifaces = self.iface_fwd.len();
        let num_classes = self.class_nodes.len();
        let mut min_dist = vec![u32::MAX; num_ifaces];
        let mut best_prov: Vec<Option<(u32, FuncId)>> = vec![None; num_ifaces];
        let mut bfs_q = VecDeque::new();

        for (p_slot, &(_icid, i_idx, mfid)) in self.providers.iter().enumerate() {
            if allow_provider(p_slot as u32) {
                min_dist[i_idx as usize] = 0;
                best_prov[i_idx as usize] = Some((p_slot as u32, mfid));
                bfs_q.push_back(i_idx);
            }
        }
        if bfs_q.is_empty() {
            return vec![None; num_classes];
        }

        let mut max_d = 0u32;
        while let Some(u) = bfs_q.pop_front() {
            let next_d = min_dist[u as usize].saturating_add(1);
            for &pred in &self.rev_iface[u as usize] {
                if min_dist[pred as usize] == u32::MAX {
                    min_dist[pred as usize] = next_d;
                    if next_d > max_d {
                        max_d = next_d;
                    }
                    bfs_q.push_back(pred);
                }
            }
        }

        if max_d > 0 {
            let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); (max_d as usize) + 1];
            for (i_idx, &d) in min_dist.iter().enumerate() {
                if d >= 1 && d <= max_d {
                    buckets[d as usize].push(i_idx as u32);
                }
            }
            for d in 1..=max_d {
                for &u in &buckets[d as usize] {
                    for &parent_i in &self.iface_fwd[u as usize] {
                        if min_dist[parent_i as usize] == d - 1 {
                            best_prov[u as usize] = best_prov[parent_i as usize];
                            break;
                        }
                    }
                }
            }
        }

        let mut own_best: Vec<Option<(u32, u32, FuncId)>> = vec![None; num_classes];
        for (ci, direct) in self.class_direct_ifaces.iter().enumerate() {
            let mut best: Option<(u32, u32, FuncId)> = None;
            for &i_idx in direct {
                let d = min_dist[i_idx as usize];
                if d != u32::MAX
                    && best.is_none_or(|(prev_d, _, _)| d < prev_d)
                    && let Some((slot, fid)) = best_prov[i_idx as usize]
                {
                    best = Some((d, slot, fid));
                }
            }
            own_best[ci] = best;
        }

        let mut chain_best: Vec<Option<(u32, u32, FuncId)>> = vec![None; num_classes];
        for scc in &self.class_sccs {
            if scc.len() == 1 {
                let ci = scc[0] as usize;
                let sup_idx = self.class_super_idx[ci];
                let sup_best = (sup_idx != u32::MAX)
                    .then(|| chain_best.get(sup_idx as usize).copied().flatten())
                    .flatten();
                chain_best[ci] = merge_own_and_super_provider(own_best[ci], sup_best);
            } else {
                // `class_super_idx` has out-degree `<= 1`, so any multi-node SCC
                // is a simple directed cycle `[c_0..c_{k-1}]` with zero external tail;
                // `2 * k` backward merge steps evaluate every node's spine in `O(k)`.
                let k = scc.len();
                let mut cycle: Vec<usize> = Vec::with_capacity(k);
                let mut cur = scc[0] as usize;
                for _ in 0..k {
                    cycle.push(cur);
                    let sup_idx = self.class_super_idx[cur];
                    if sup_idx == u32::MAX {
                        break;
                    }
                    cur = sup_idx as usize;
                }
                let clen = cycle.len();
                let mut acc: Option<(u32, u32, FuncId)> = None;
                for step in (0..(2 * clen)).rev() {
                    let node_ci = cycle[step % clen];
                    acc = merge_own_and_super_provider(own_best[node_ci], acc);
                    if step < clen {
                        chain_best[node_ci] = acc;
                    }
                }
            }
        }

        chain_best
            .into_iter()
            .map(|opt| opt.map(|(_, slot, fid)| (slot, fid)))
            .collect()
    }
}

/// Exact `O(64 * (V_up + E_up))` residual tie solver for `num_providers <= 64`
/// when `global_first[ci]` was shadowed and `> 8` distinct residual tie masks exist.
fn solve_residual_64_ties_ranked(
    up_graph: &ConeUpwardGraph,
    residual_ties: &[(ClassId, usize, u64)],
    out: &mut HashMap<ClassId, FuncId>,
) {
    let mut union_mask = 0u64;
    for &(_, _, tm) in residual_ties {
        union_mask |= tm;
    }
    if union_mask == 0 {
        return;
    }
    let mut active_slots: Vec<u32> = Vec::with_capacity(union_mask.count_ones() as usize);
    let mut rem = union_mask;
    while rem != 0 {
        let p = rem.trailing_zeros();
        rem &= rem - 1;
        active_slots.push(p);
    }

    let b = active_slots.len();
    let num_ifaces = up_graph.iface_fwd.len();
    let num_classes = up_graph.class_nodes.len();
    let mut min_dist = vec![u32::MAX; b * num_ifaces];
    let mut bfs_q: VecDeque<u32> = VecDeque::new();
    let mut max_d = 0u32;

    for (bi, &p_slot) in active_slots.iter().enumerate() {
        let row = bi * num_ifaces;
        let start_i = up_graph.providers[p_slot as usize].1;
        min_dist[row + (start_i as usize)] = 0;
        bfs_q.push_back(start_i);
        while let Some(u) = bfs_q.pop_front() {
            let next_d = min_dist[row + (u as usize)].saturating_add(1);
            for &pred in &up_graph.rev_iface[u as usize] {
                let cell = row + (pred as usize);
                if min_dist[cell] == u32::MAX {
                    min_dist[cell] = next_d;
                    if next_d > max_d {
                        max_d = next_d;
                    }
                    bfs_q.push_back(pred);
                }
            }
        }
    }

    let mut lex_rank = vec![0u32; b * num_ifaces];
    for (bi, &p_slot) in active_slots.iter().enumerate() {
        let start_i = up_graph.providers[p_slot as usize].1 as usize;
        lex_rank[bi * num_ifaces + start_i] = bi as u32;
    }
    if max_d > 0 {
        let mut by_dist: Vec<Vec<(usize, u32)>> = vec![Vec::new(); (max_d as usize) + 1];
        for bi in 0..b {
            let row = bi * num_ifaces;
            for u in 0..num_ifaces {
                let d = min_dist[row + u];
                if d >= 1 && d <= max_d {
                    by_dist[d as usize].push((bi, u as u32));
                }
            }
        }
        let mut level_items: Vec<(u64, usize)> = Vec::new();
        for d in 1..=max_d {
            level_items.clear();
            for &(bi, u_u32) in &by_dist[d as usize] {
                let row = bi * num_ifaces;
                let u = u_u32 as usize;
                let mut key = u64::MAX;
                for (edge_pos, &parent_i) in up_graph.iface_fwd[u].iter().enumerate() {
                    let p_cell = row + (parent_i as usize);
                    if min_dist[p_cell] == d - 1 {
                        key = ((edge_pos as u64) << 32) | (lex_rank[p_cell] as u64);
                        break;
                    }
                }
                level_items.push((key, row + u));
            }
            level_items.sort_unstable_by_key(|&(k, _)| k);
            let mut cur_rank = 0u32;
            let mut prev_key: Option<u64> = None;
            for &(k, cell) in &level_items {
                if let Some(pk) = prev_key
                    && pk != k
                {
                    cur_rank = cur_rank.saturating_add(1);
                }
                prev_key = Some(k);
                lex_rank[cell] = cur_rank;
            }
        }
    }

    type FullRank = (u32, u32, u32, u32);
    let merge_rank = |own: Option<(u32, u32, u32)>, sup: Option<FullRank>| -> Option<FullRank> {
        let own_full = own.map(|(d, pos, lr)| (d, 0u32, pos, lr));
        let sup_full = sup.map(|(d, hops, pos, lr)| (d, hops.saturating_add(1), pos, lr));
        match (own_full, sup_full) {
            (Some(a), Some(b)) => Some(if a <= b { a } else { b }),
            (a, b) => a.or(b),
        }
    };

    let mut own_rank: Vec<Option<(u32, u32, u32)>> = vec![None; num_classes];
    let mut chain_rank: Vec<Option<FullRank>> = vec![None; num_classes];
    let mut best_for_tie: Vec<Option<(FullRank, FuncId)>> = vec![None; residual_ties.len()];

    for (bi, &p_slot) in active_slots.iter().enumerate() {
        let row = bi * num_ifaces;
        let p_fid = up_graph.providers[p_slot as usize].2;
        for (ci, direct) in up_graph.class_direct_ifaces.iter().enumerate() {
            let mut best: Option<(u32, u32, u32)> = None;
            for (direct_pos, &i_idx) in direct.iter().enumerate() {
                let cell = row + (i_idx as usize);
                let d = min_dist[cell];
                if d != u32::MAX {
                    let cand = (d, direct_pos as u32, lex_rank[cell]);
                    if best.is_none_or(|prev| cand < prev) {
                        best = Some(cand);
                    }
                }
            }
            own_rank[ci] = best;
        }
        chain_rank.fill(None);
        for scc in &up_graph.class_sccs {
            if scc.len() == 1 {
                let ci = scc[0] as usize;
                let sup = up_graph.class_super_idx[ci];
                let sup_r = (sup != u32::MAX)
                    .then(|| chain_rank.get(sup as usize).copied().flatten())
                    .flatten();
                chain_rank[ci] = merge_rank(own_rank[ci], sup_r);
            } else {
                let k = scc.len();
                let mut cycle: Vec<usize> = Vec::with_capacity(k);
                let mut cur = scc[0] as usize;
                for _ in 0..k {
                    cycle.push(cur);
                    let sup = up_graph.class_super_idx[cur];
                    if sup == u32::MAX {
                        break;
                    }
                    cur = sup as usize;
                }
                let clen = cycle.len();
                let mut acc: Option<FullRank> = None;
                for step in (0..(2 * clen)).rev() {
                    let node_ci = cycle[step % clen];
                    acc = merge_rank(own_rank[node_ci], acc);
                    if step < clen {
                        chain_rank[node_ci] = acc;
                    }
                }
            }
        }
        let bit_mask = 1u64 << p_slot;
        for (ti, &(_, ci, tm)) in residual_ties.iter().enumerate() {
            if (tm & bit_mask) != 0
                && let Some(r) = chain_rank[ci]
                && best_for_tie[ti].is_none_or(|(prev_r, _)| r < prev_r)
            {
                best_for_tie[ti] = Some((r, p_fid));
            }
        }
    }

    for (ti, &(rcid, _, _)) in residual_ties.iter().enumerate() {
        if let Some((_, fid)) = best_for_tie[ti] {
            out.insert(rcid, fid);
        }
    }
}

/// Zero-recursion persistent min-key radix trees (`IfaceMinArena` +
/// `ClassMinArena`, collectively `PersMinKeyArena`) over provider slots
/// `0..num_providers` (`total_bit_height = bit_arena.height + 6`) for `O(1)`
/// per-class residual tie lookup when `num_providers > 64` and `> 16` distinct
/// mixed-layer residual `target_root`s remain (`#146`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IfaceMinKind {
    Empty,
    Leaf { slot: u32, d: u32, tie: u64 },
    Branch { level: u8, left: u32, right: u32 },
    Shift { base: u32, add_d: u32, add_tie: u64 },
}

#[derive(Clone, Copy, Debug)]
struct IfaceMinNode {
    kind: IfaceMinKind,
    level: u8,
    best_d: u32,
    best_tie: u64,
    best_slot: u32,
    max_tie: u64,
}

enum IfaceMergeStep {
    Eval(u32, u32),
    Combine { key: (u32, u32), level: u8 },
}

struct IfaceMinArena {
    total_height: u8,
    nodes: Vec<IfaceMinNode>,
    leaf_map: HashMap<(u32, u32, u64), u32>,
    branch_map: HashMap<(u8, u32, u32), u32>,
    shift_map: HashMap<(u32, u32, u64), u32>,
    merge_memo: HashMap<(u32, u32), u32>,
}

impl IfaceMinArena {
    fn new(total_height: u8) -> Self {
        let nodes = vec![IfaceMinNode {
            kind: IfaceMinKind::Empty,
            level: 0,
            best_d: u32::MAX,
            best_tie: u64::MAX,
            best_slot: u32::MAX,
            max_tie: 0,
        }];
        Self {
            total_height,
            nodes,
            leaf_map: HashMap::new(),
            branch_map: HashMap::new(),
            shift_map: HashMap::new(),
            merge_memo: HashMap::new(),
        }
    }

    #[inline]
    fn max_tie(&self, id: u32) -> u64 {
        self.nodes[id as usize].max_tie
    }

    fn intern_leaf(&mut self, slot: u32, d: u32, tie: u64) -> u32 {
        if let Some(&id) = self.leaf_map.get(&(slot, d, tie)) {
            return id;
        }
        let id = self.nodes.len() as u32;
        self.nodes.push(IfaceMinNode {
            kind: IfaceMinKind::Leaf { slot, d, tie },
            level: 0,
            best_d: d,
            best_tie: tie,
            best_slot: slot,
            max_tie: tie,
        });
        self.leaf_map.insert((slot, d, tie), id);
        id
    }

    fn intern_branch(&mut self, level: u8, left: u32, right: u32) -> u32 {
        if left == 0 && right == 0 {
            return 0;
        }
        if let Some(&id) = self.branch_map.get(&(level, left, right)) {
            return id;
        }
        let (best_d, best_tie, best_slot, max_tie) = match (left != 0, right != 0) {
            (true, false) => {
                let ln = &self.nodes[left as usize];
                (ln.best_d, ln.best_tie, ln.best_slot, ln.max_tie)
            }
            (false, true) => {
                let rn = &self.nodes[right as usize];
                (rn.best_d, rn.best_tie, rn.best_slot, rn.max_tie)
            }
            (true, true) => {
                let ln = &self.nodes[left as usize];
                let rn = &self.nodes[right as usize];
                let max_t = ln.max_tie.max(rn.max_tie);
                if (ln.best_d, ln.best_tie, ln.best_slot) <= (rn.best_d, rn.best_tie, rn.best_slot)
                {
                    (ln.best_d, ln.best_tie, ln.best_slot, max_t)
                } else {
                    (rn.best_d, rn.best_tie, rn.best_slot, max_t)
                }
            }
            (false, false) => (u32::MAX, u64::MAX, u32::MAX, 0),
        };
        let id = self.nodes.len() as u32;
        self.nodes.push(IfaceMinNode {
            kind: IfaceMinKind::Branch { level, left, right },
            level,
            best_d,
            best_tie,
            best_slot,
            max_tie,
        });
        self.branch_map.insert((level, left, right), id);
        id
    }

    fn shift(&mut self, node: u32, add_d: u32, add_tie: u64) -> u32 {
        if node == 0 || (add_d == 0 && add_tie == 0) {
            return node;
        }
        let (base, tot_d, tot_tie) = match self.nodes[node as usize].kind {
            IfaceMinKind::Shift {
                base,
                add_d: d0,
                add_tie: t0,
            } => (base, d0.saturating_add(add_d), t0.saturating_add(add_tie)),
            IfaceMinKind::Empty => return 0,
            _ => (node, add_d, add_tie),
        };
        if tot_d == 0 && tot_tie == 0 {
            return base;
        }
        if let Some(&id) = self.shift_map.get(&(base, tot_d, tot_tie)) {
            return id;
        }
        let bn = self.nodes[base as usize];
        let id = self.nodes.len() as u32;
        self.nodes.push(IfaceMinNode {
            kind: IfaceMinKind::Shift {
                base,
                add_d: tot_d,
                add_tie: tot_tie,
            },
            level: bn.level,
            best_d: bn.best_d.saturating_add(tot_d),
            best_tie: bn.best_tie.saturating_add(tot_tie),
            best_slot: bn.best_slot,
            max_tie: bn.max_tie.saturating_add(tot_tie),
        });
        self.shift_map.insert((base, tot_d, tot_tie), id);
        id
    }

    fn single_slot_tree(&mut self, slot: u32, d: u32, tie: u64) -> u32 {
        let mut cur = self.intern_leaf(slot, d, tie);
        for lvl in 1..=self.total_height {
            let go_right = ((slot as u64) >> (lvl - 1)) & 1 != 0;
            cur = if go_right {
                self.intern_branch(lvl, 0, cur)
            } else {
                self.intern_branch(lvl, cur, 0)
            };
        }
        cur
    }

    fn unpack_branch(&mut self, node: u32) -> (u8, u32, u32) {
        match self.nodes[node as usize].kind {
            IfaceMinKind::Branch { level, left, right } => (level, left, right),
            IfaceMinKind::Shift {
                base,
                add_d,
                add_tie,
            } => match self.nodes[base as usize].kind {
                IfaceMinKind::Branch { level, left, right } => {
                    let sl = self.shift(left, add_d, add_tie);
                    let sr = self.shift(right, add_d, add_tie);
                    (level, sl, sr)
                }
                _ => (0, 0, 0),
            },
            _ => (0, 0, 0),
        }
    }

    #[inline]
    fn unwrap_shift(&self, node: u32) -> (u32, u32, u64) {
        match self.nodes[node as usize].kind {
            IfaceMinKind::Shift {
                base,
                add_d,
                add_tie,
            } => (base, add_d, add_tie),
            _ => (node, 0, 0),
        }
    }

    #[inline]
    fn try_merge_fast(&self, a: u32, b: u32) -> Option<u32> {
        if a == 0 {
            return Some(b);
        }
        if b == 0 || a == b {
            return Some(a);
        }
        let (ba, da, ta) = self.unwrap_shift(a);
        let (bb, db, tb) = self.unwrap_shift(b);
        if ba == bb {
            if (da, ta) <= (db, tb) {
                return Some(a);
            }
            return Some(b);
        }
        let key = if a <= b { (a, b) } else { (b, a) };
        self.merge_memo.get(&key).copied()
    }

    fn merge(&mut self, a: u32, b: u32) -> u32 {
        if let Some(fast) = self.try_merge_fast(a, b) {
            return fast;
        }
        let mut stack = vec![IfaceMergeStep::Eval(a, b)];
        let mut vals: Vec<u32> = Vec::new();
        while let Some(step) = stack.pop() {
            match step {
                IfaceMergeStep::Eval(x, y) => {
                    if let Some(fast) = self.try_merge_fast(x, y) {
                        vals.push(fast);
                        continue;
                    }
                    let key = if x <= y { (x, y) } else { (y, x) };
                    let lvl = self.nodes[x as usize].level;
                    if lvl == 0 {
                        let nx = &self.nodes[x as usize];
                        let ny = &self.nodes[y as usize];
                        let win = if (nx.best_d, nx.best_tie, nx.best_slot)
                            <= (ny.best_d, ny.best_tie, ny.best_slot)
                        {
                            if matches!(nx.kind, IfaceMinKind::Shift { .. }) {
                                self.intern_leaf(nx.best_slot, nx.best_d, nx.best_tie)
                            } else {
                                x
                            }
                        } else if matches!(ny.kind, IfaceMinKind::Shift { .. }) {
                            self.intern_leaf(ny.best_slot, ny.best_d, ny.best_tie)
                        } else {
                            y
                        };
                        self.merge_memo.insert(key, win);
                        vals.push(win);
                    } else {
                        let (_, lx, rx) = self.unpack_branch(x);
                        let (_, ly, ry) = self.unpack_branch(y);
                        stack.push(IfaceMergeStep::Combine { key, level: lvl });
                        stack.push(IfaceMergeStep::Eval(rx, ry));
                        stack.push(IfaceMergeStep::Eval(lx, ly));
                    }
                }
                IfaceMergeStep::Combine { key, level } => {
                    let right = vals.pop().unwrap_or(0);
                    let left = vals.pop().unwrap_or(0);
                    let id = self.intern_branch(level, left, right);
                    self.merge_memo.insert(key, id);
                    vals.push(id);
                }
            }
        }
        vals.pop().unwrap_or(0)
    }

    fn renormalize_ties(&mut self, root: u32) -> u32 {
        if root == 0 {
            return 0;
        }
        let mut leaves: Vec<(u32, u32, u64)> = Vec::new();
        let mut stack: Vec<(u32, u32, u64)> = vec![(root, 0, 0)];
        while let Some((cur, ad, at)) = stack.pop() {
            if cur == 0 {
                continue;
            }
            match self.nodes[cur as usize].kind {
                IfaceMinKind::Empty => {}
                IfaceMinKind::Leaf { slot, d, tie } => {
                    leaves.push((slot, d.saturating_add(ad), tie.saturating_add(at)));
                }
                IfaceMinKind::Shift {
                    base,
                    add_d,
                    add_tie,
                } => {
                    stack.push((base, ad.saturating_add(add_d), at.saturating_add(add_tie)));
                }
                IfaceMinKind::Branch { left, right, .. } => {
                    if right != 0 {
                        stack.push((right, ad, at));
                    }
                    if left != 0 {
                        stack.push((left, ad, at));
                    }
                }
            }
        }
        leaves.sort_unstable_by_key(|&(slot, _, tie)| (tie, slot));
        let mut out = 0u32;
        for (idx, (slot, d, _)) in leaves.into_iter().enumerate() {
            let single = self.single_slot_tree(slot, d, idx as u64);
            out = self.merge(out, single);
        }
        out
    }

    #[inline]
    fn append_shifted(&mut self, acc: u32, tree: u32, add_d: u32) -> u32 {
        if tree == 0 {
            return acc;
        }
        if acc == 0 {
            return self.shift(tree, add_d, 0);
        }
        let base_acc = if self.max_tie(acc) >= (1u64 << 60) {
            self.renormalize_ties(acc)
        } else {
            acc
        };
        let off = self.max_tie(base_acc).saturating_add(1);
        let shifted = self.shift(tree, add_d, off);
        self.merge(base_acc, shifted)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ClassMinKey {
    d: u32,
    neg_depth: u32,
    direct_pos: u32,
    tie: u64,
    slot: u32,
}

impl ClassMinKey {
    const MAX: Self = Self {
        d: u32::MAX,
        neg_depth: u32::MAX,
        direct_pos: u32::MAX,
        tie: u64::MAX,
        slot: u32::MAX,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClassMinKind {
    Empty,
    Leaf {
        key: ClassMinKey,
    },
    Branch {
        level: u8,
        left: u32,
        right: u32,
    },
    FromIface {
        iface_node: u32,
        neg_depth: u32,
        direct_pos: u32,
    },
    ShiftNegDepth {
        base: u32,
        add_neg_depth: u32,
    },
}

#[derive(Clone, Copy, Debug)]
struct ClassMinNode {
    kind: ClassMinKind,
    level: u8,
    best_key: ClassMinKey,
}

enum ClassMergeStep {
    Eval(u32, u32),
    Combine { key: (u32, u32), level: u8 },
}

enum ClassEraseStep {
    EvalBranch {
        tree: u32,
        mask: u32,
    },
    CombineBranch {
        key: (u32, u32),
        level: u8,
    },
    EvalWord {
        tree: u32,
        sub_mask: u64,
        lo_bit: u8,
    },
    CombineWord {
        key: (u32, u64),
        level: u8,
    },
}

struct ClassMinArena {
    nodes: Vec<ClassMinNode>,
    branch_map: HashMap<(u8, u32, u32), u32>,
    from_iface_map: HashMap<(u32, u32, u32), u32>,
    shift_map: HashMap<(u32, u32), u32>,
    merge_memo: HashMap<(u32, u32), u32>,
    erase_branch_memo: HashMap<(u32, u32), u32>,
    erase_word_memo: HashMap<(u32, u64), u32>,
}

impl ClassMinArena {
    fn new() -> Self {
        let nodes = vec![ClassMinNode {
            kind: ClassMinKind::Empty,
            level: 0,
            best_key: ClassMinKey::MAX,
        }];
        Self {
            nodes,
            branch_map: HashMap::new(),
            from_iface_map: HashMap::new(),
            shift_map: HashMap::new(),
            merge_memo: HashMap::new(),
            erase_branch_memo: HashMap::new(),
            erase_word_memo: HashMap::new(),
        }
    }

    #[inline]
    fn best_slot(&self, id: u32) -> u32 {
        self.nodes[id as usize].best_key.slot
    }

    fn intern_leaf(&mut self, key: ClassMinKey) -> u32 {
        let id = self.nodes.len() as u32;
        self.nodes.push(ClassMinNode {
            kind: ClassMinKind::Leaf { key },
            level: 0,
            best_key: key,
        });
        id
    }

    fn intern_from_iface(
        &mut self,
        iface_arena: &IfaceMinArena,
        iface_node: u32,
        neg_depth: u32,
        direct_pos: u32,
    ) -> u32 {
        if iface_node == 0 {
            return 0;
        }
        if let Some(&id) = self
            .from_iface_map
            .get(&(iface_node, neg_depth, direct_pos))
        {
            return id;
        }
        let ino = &iface_arena.nodes[iface_node as usize];
        let best_key = ClassMinKey {
            d: ino.best_d,
            neg_depth,
            direct_pos,
            tie: ino.best_tie,
            slot: ino.best_slot,
        };
        if ino.level == 0 {
            let id = self.intern_leaf(best_key);
            self.from_iface_map
                .insert((iface_node, neg_depth, direct_pos), id);
            return id;
        }
        let id = self.nodes.len() as u32;
        self.nodes.push(ClassMinNode {
            kind: ClassMinKind::FromIface {
                iface_node,
                neg_depth,
                direct_pos,
            },
            level: ino.level,
            best_key,
        });
        self.from_iface_map
            .insert((iface_node, neg_depth, direct_pos), id);
        id
    }

    fn shift_neg_depth(
        &mut self,
        iface_arena: &IfaceMinArena,
        node: u32,
        add_neg_depth: u32,
    ) -> u32 {
        if node == 0 || add_neg_depth == 0 {
            return node;
        }
        match self.nodes[node as usize].kind {
            ClassMinKind::Empty => return 0,
            ClassMinKind::FromIface {
                iface_node,
                neg_depth,
                direct_pos,
            } => {
                return self.intern_from_iface(
                    iface_arena,
                    iface_node,
                    neg_depth.saturating_add(add_neg_depth),
                    direct_pos,
                );
            }
            ClassMinKind::Leaf { mut key } => {
                key.neg_depth = key.neg_depth.saturating_add(add_neg_depth);
                return self.intern_leaf(key);
            }
            _ => {}
        }
        let (base, tot_add) = match self.nodes[node as usize].kind {
            ClassMinKind::ShiftNegDepth {
                base,
                add_neg_depth: d0,
            } => (base, d0.saturating_add(add_neg_depth)),
            _ => (node, add_neg_depth),
        };
        if let Some(&id) = self.shift_map.get(&(base, tot_add)) {
            return id;
        }
        let bn = self.nodes[base as usize];
        let mut best_key = bn.best_key;
        best_key.neg_depth = best_key.neg_depth.saturating_add(tot_add);
        let id = self.nodes.len() as u32;
        self.nodes.push(ClassMinNode {
            kind: ClassMinKind::ShiftNegDepth {
                base,
                add_neg_depth: tot_add,
            },
            level: bn.level,
            best_key,
        });
        self.shift_map.insert((base, tot_add), id);
        id
    }

    fn intern_branch(&mut self, level: u8, left: u32, right: u32) -> u32 {
        if left == 0 && right == 0 {
            return 0;
        }
        if let Some(&id) = self.branch_map.get(&(level, left, right)) {
            return id;
        }
        let best_key = match (left != 0, right != 0) {
            (true, false) => self.nodes[left as usize].best_key,
            (false, true) => self.nodes[right as usize].best_key,
            (true, true) => self.nodes[left as usize]
                .best_key
                .min(self.nodes[right as usize].best_key),
            (false, false) => ClassMinKey::MAX,
        };
        let id = self.nodes.len() as u32;
        self.nodes.push(ClassMinNode {
            kind: ClassMinKind::Branch { level, left, right },
            level,
            best_key,
        });
        self.branch_map.insert((level, left, right), id);
        id
    }

    fn unpack_branch(&mut self, iface_arena: &mut IfaceMinArena, node: u32) -> (u8, u32, u32) {
        match self.nodes[node as usize].kind {
            ClassMinKind::Branch { level, left, right } => (level, left, right),
            ClassMinKind::FromIface {
                iface_node,
                neg_depth,
                direct_pos,
            } => {
                let (lvl, il, ir) = iface_arena.unpack_branch(iface_node);
                let cl = self.intern_from_iface(iface_arena, il, neg_depth, direct_pos);
                let cr = self.intern_from_iface(iface_arena, ir, neg_depth, direct_pos);
                (lvl, cl, cr)
            }
            ClassMinKind::ShiftNegDepth {
                base,
                add_neg_depth,
            } => match self.nodes[base as usize].kind {
                ClassMinKind::Branch {
                    level: lvl,
                    left: bl,
                    right: br,
                } => {
                    let cl = self.shift_neg_depth(iface_arena, bl, add_neg_depth);
                    let cr = self.shift_neg_depth(iface_arena, br, add_neg_depth);
                    (lvl, cl, cr)
                }
                _ => (0, 0, 0),
            },
            _ => (0, 0, 0),
        }
    }

    #[inline]
    fn try_merge_fast(&self, a: u32, b: u32) -> Option<u32> {
        if a == 0 {
            return Some(b);
        }
        if b == 0 || a == b {
            return Some(a);
        }
        let key = if a <= b { (a, b) } else { (b, a) };
        self.merge_memo.get(&key).copied()
    }

    fn merge(&mut self, iface_arena: &mut IfaceMinArena, a: u32, b: u32) -> u32 {
        if let Some(fast) = self.try_merge_fast(a, b) {
            return fast;
        }
        let mut stack = vec![ClassMergeStep::Eval(a, b)];
        let mut vals: Vec<u32> = Vec::new();
        while let Some(step) = stack.pop() {
            match step {
                ClassMergeStep::Eval(x, y) => {
                    if let Some(fast) = self.try_merge_fast(x, y) {
                        vals.push(fast);
                        continue;
                    }
                    let key = if x <= y { (x, y) } else { (y, x) };
                    let lvl = self.nodes[x as usize].level;
                    if lvl == 0 {
                        let kx = self.nodes[x as usize].best_key;
                        let ky = self.nodes[y as usize].best_key;
                        let win = if kx <= ky { x } else { y };
                        self.merge_memo.insert(key, win);
                        vals.push(win);
                    } else {
                        let (_, lx, rx) = self.unpack_branch(iface_arena, x);
                        let (_, ly, ry) = self.unpack_branch(iface_arena, y);
                        stack.push(ClassMergeStep::Combine { key, level: lvl });
                        stack.push(ClassMergeStep::Eval(rx, ry));
                        stack.push(ClassMergeStep::Eval(lx, ly));
                    }
                }
                ClassMergeStep::Combine { key, level } => {
                    let right = vals.pop().unwrap_or(0);
                    let left = vals.pop().unwrap_or(0);
                    let id = self.intern_branch(level, left, right);
                    self.merge_memo.insert(key, id);
                    vals.push(id);
                }
            }
        }
        vals.pop().unwrap_or(0)
    }

    fn erase_mask(
        &mut self,
        tree_root: u32,
        mask_root: u32,
        bit_arena: &PersBitSetArena,
        iface_arena: &mut IfaceMinArena,
    ) -> u32 {
        if tree_root == 0 || mask_root == 0 {
            return tree_root;
        }
        if let Some(&cached) = self.erase_branch_memo.get(&(tree_root, mask_root)) {
            return cached;
        }
        let mut stack = vec![ClassEraseStep::EvalBranch {
            tree: tree_root,
            mask: mask_root,
        }];
        let mut vals: Vec<u32> = Vec::new();

        while let Some(step) = stack.pop() {
            match step {
                ClassEraseStep::EvalBranch { tree, mask } => {
                    if tree == 0 || mask == 0 {
                        vals.push(tree);
                        continue;
                    }
                    if let Some(&cached) = self.erase_branch_memo.get(&(tree, mask)) {
                        vals.push(cached);
                        continue;
                    }
                    match bit_arena.nodes[mask as usize].kind {
                        PersBitKind::Empty => {
                            vals.push(tree);
                        }
                        PersBitKind::Branch {
                            left: ml,
                            right: mr,
                            ..
                        } => {
                            let (lvl, tl, tr) = self.unpack_branch(iface_arena, tree);
                            stack.push(ClassEraseStep::CombineBranch {
                                key: (tree, mask),
                                level: lvl,
                            });
                            stack.push(ClassEraseStep::EvalBranch { tree: tr, mask: mr });
                            stack.push(ClassEraseStep::EvalBranch { tree: tl, mask: ml });
                        }
                        PersBitKind::Leaf { word, .. } => {
                            if word == 0 {
                                vals.push(tree);
                            } else if word == u64::MAX {
                                self.erase_branch_memo.insert((tree, mask), 0);
                                vals.push(0);
                            } else {
                                stack.push(ClassEraseStep::EvalWord {
                                    tree,
                                    sub_mask: word,
                                    lo_bit: 0,
                                });
                            }
                        }
                    }
                }
                ClassEraseStep::CombineBranch { key, level } => {
                    let right = vals.pop().unwrap_or(0);
                    let left = vals.pop().unwrap_or(0);
                    let id = self.intern_branch(level, left, right);
                    self.erase_branch_memo.insert(key, id);
                    vals.push(id);
                }
                ClassEraseStep::EvalWord {
                    tree,
                    sub_mask,
                    lo_bit,
                } => {
                    if tree == 0 || sub_mask == 0 {
                        vals.push(tree);
                        continue;
                    }
                    let lvl = self.nodes[tree as usize].level;
                    if lvl == 0 {
                        vals.push(0);
                        continue;
                    }
                    let full_range = if lvl >= 6 {
                        u64::MAX
                    } else {
                        ((1u64 << (1u32 << lvl)) - 1) << lo_bit
                    };
                    let masked = sub_mask & full_range;
                    if masked == 0 {
                        vals.push(tree);
                        continue;
                    }
                    if masked == full_range {
                        self.erase_word_memo.insert((tree, masked), 0);
                        vals.push(0);
                        continue;
                    }
                    if let Some(&cached) = self.erase_word_memo.get(&(tree, masked)) {
                        vals.push(cached);
                        continue;
                    }
                    let half = 1u8 << (lvl - 1);
                    let left_range = ((1u64 << half) - 1) << lo_bit;
                    let right_range = ((1u64 << half) - 1) << (lo_bit + half);
                    let (_, tl, tr) = self.unpack_branch(iface_arena, tree);
                    stack.push(ClassEraseStep::CombineWord {
                        key: (tree, masked),
                        level: lvl,
                    });
                    stack.push(ClassEraseStep::EvalWord {
                        tree: tr,
                        sub_mask: masked & right_range,
                        lo_bit: lo_bit + half,
                    });
                    stack.push(ClassEraseStep::EvalWord {
                        tree: tl,
                        sub_mask: masked & left_range,
                        lo_bit,
                    });
                }
                ClassEraseStep::CombineWord { key, level } => {
                    let right = vals.pop().unwrap_or(0);
                    let left = vals.pop().unwrap_or(0);
                    let id = self.intern_branch(level, left, right);
                    self.erase_word_memo.insert(key, id);
                    vals.push(id);
                }
            }
        }
        vals.pop().unwrap_or(0)
    }
}

fn solve_large_residual_ties_min_tree(
    up_graph: &ConeUpwardGraph,
    iface_sccs: &[Vec<u32>],
    bit_arena: &mut PersBitSetArena,
    class_shadowed: &[u32],
    ties_by_root: &BTreeMap<u32, Vec<(ClassId, usize, bool)>>,
    any_unshad_zero: bool,
    out: &mut HashMap<ClassId, FuncId>,
) {
    let total_height = bit_arena.height.saturating_add(6);
    let num_ifaces = up_graph.iface_fwd.len();
    let num_classes = up_graph.class_nodes.len();
    let mut iface_arena = IfaceMinArena::new(total_height);
    let mut iface_trees = vec![0u32; num_ifaces];
    let mut comp_stamp = vec![0u32; num_ifaces];
    let mut cur_comp_stamp = 0u32;
    let mut comp_local_idx = vec![0u32; num_ifaces];

    for comp in iface_sccs {
        if comp.len() == 1 {
            let u = comp[0] as usize;
            let mut acc = 0u32;
            let own_slot = up_graph.iface_provider_slot[u];
            if own_slot != u32::MAX {
                acc = iface_arena.single_slot_tree(own_slot, 0, 0);
            }
            for &p in &up_graph.iface_fwd[u] {
                acc = iface_arena.append_shifted(acc, iface_trees[p as usize], 1);
            }
            iface_trees[u] = acc;
        } else {
            let mut comp_nodes = comp.clone();
            comp_nodes.sort_unstable();
            let k = comp_nodes.len();
            let stamp = next_seen_stamp(&mut comp_stamp, &mut cur_comp_stamp);
            for (li, &u) in comp_nodes.iter().enumerate() {
                comp_stamp[u as usize] = stamp;
                comp_local_idx[u as usize] = li as u32;
            }

            let mut own_ext_tree = vec![0u32; k];
            let mut intra_deg = vec![0usize; k];
            let mut first_intra_succ = vec![0usize; k];
            for (li, &u) in comp_nodes.iter().enumerate() {
                let mut t = 0u32;
                let own_slot = up_graph.iface_provider_slot[u as usize];
                if own_slot != u32::MAX {
                    t = iface_arena.single_slot_tree(own_slot, 0, 0);
                }
                for &p in &up_graph.iface_fwd[u as usize] {
                    if comp_stamp[p as usize] == stamp {
                        if intra_deg[li] == 0 {
                            first_intra_succ[li] = comp_local_idx[p as usize] as usize;
                        }
                        intra_deg[li] += 1;
                    } else {
                        t = iface_arena.append_shifted(t, iface_trees[p as usize], 1);
                    }
                }
                own_ext_tree[li] = t;
            }

            let mut handled_simple_cycle = false;
            if intra_deg.iter().all(|&d| d == 1) {
                let mut cycle_li = Vec::with_capacity(k);
                let mut vis = vec![false; k];
                let mut cur = 0usize;
                for _ in 0..k {
                    if vis[cur] {
                        break;
                    }
                    vis[cur] = true;
                    cycle_li.push(cur);
                    cur = first_intra_succ[cur];
                }
                if cycle_li.len() == k {
                    handled_simple_cycle = true;
                    let mut acc = 0u32;
                    for step in (0..(2 * k)).rev() {
                        let li = cycle_li[step % k];
                        let own_t = own_ext_tree[li];
                        acc = if acc == 0 {
                            own_t
                        } else if own_t == 0 {
                            iface_arena.shift(acc, 1, 0)
                        } else {
                            if iface_arena.max_tie(acc) >= (1u64 << 59) {
                                acc = iface_arena.renormalize_ties(acc);
                            }
                            let base_own = if iface_arena.max_tie(own_t) >= (1u64 << 59) {
                                iface_arena.renormalize_ties(own_t)
                            } else {
                                own_t
                            };
                            let off = iface_arena.max_tie(base_own).saturating_add(1);
                            let shifted_acc = iface_arena.shift(acc, 1, off);
                            iface_arena.merge(base_own, shifted_acc)
                        };
                        if step < k {
                            iface_trees[comp_nodes[li] as usize] = acc;
                        }
                    }
                }
            }

            if !handled_simple_cycle {
                let exits: Vec<(usize, u32, u32)> = (0..k)
                    .filter_map(|li| {
                        let t = own_ext_tree[li];
                        (t != 0).then_some((li, comp_nodes[li], t))
                    })
                    .collect();
                if exits.is_empty() {
                    for &u in &comp_nodes {
                        iface_trees[u as usize] = 0;
                    }
                } else if exits.len() <= 8 {
                    let mut dists = vec![vec![u32::MAX; k]; exits.len()];
                    let mut q = VecDeque::with_capacity(k);
                    for (e_idx, &(exit_li, exit_u, _)) in exits.iter().enumerate() {
                        let row = &mut dists[e_idx];
                        row[exit_li] = 0;
                        q.clear();
                        q.push_back(exit_u);
                        while let Some(cur_u) = q.pop_front() {
                            let cur_li = comp_local_idx[cur_u as usize] as usize;
                            let next_d = row[cur_li].saturating_add(1);
                            for &pred_u in &up_graph.rev_iface[cur_u as usize] {
                                if comp_stamp[pred_u as usize] == stamp {
                                    let pred_li = comp_local_idx[pred_u as usize] as usize;
                                    if row[pred_li] == u32::MAX {
                                        row[pred_li] = next_d;
                                        q.push_back(pred_u);
                                    }
                                }
                            }
                        }
                    }
                    let mut member_exits: Vec<(u32, u32, u32)> = Vec::with_capacity(exits.len());
                    for (li, &u) in comp_nodes.iter().enumerate() {
                        member_exits.clear();
                        for (e_idx, &(_, exit_u, exit_tree)) in exits.iter().enumerate() {
                            let d = dists[e_idx][li];
                            if d != u32::MAX {
                                member_exits.push((d, exit_u, exit_tree));
                            }
                        }
                        member_exits.sort_unstable_by_key(|&(d, eu, _)| (d, eu));
                        let mut acc = 0u32;
                        for &(d, _, exit_tree) in &member_exits {
                            acc = iface_arena.append_shifted(acc, exit_tree, d);
                        }
                        iface_trees[u as usize] = acc;
                    }
                } else {
                    let mut summary = 0u32;
                    for &(_, _, exit_tree) in &exits {
                        summary = iface_arena.append_shifted(summary, exit_tree, 0);
                    }
                    for &u in &comp_nodes {
                        iface_trees[u as usize] = summary;
                    }
                }
            }
        }
    }

    let mut class_arena = ClassMinArena::new();
    let mut topo_depth = vec![0u32; num_classes];
    let mut active_min_tree = vec![0u32; num_classes];
    let mut full_min_tree = if any_unshad_zero {
        vec![0u32; num_classes]
    } else {
        Vec::new()
    };

    for comp in &up_graph.class_sccs {
        if comp.len() == 1 {
            let ci = comp[0] as usize;
            let sup = up_graph.class_super_idx[ci];
            let has_ext_sup = sup != u32::MAX && sup as usize != ci;
            let depth = if has_ext_sup {
                topo_depth[sup as usize].saturating_add(1)
            } else {
                0
            };
            topo_depth[ci] = depth;
            let neg_depth = u32::MAX - depth;

            let mut own_tree = 0u32;
            for (direct_pos, &i_idx) in up_graph.class_direct_ifaces[ci].iter().enumerate() {
                let itree = iface_trees[i_idx as usize];
                if itree != 0 {
                    let wrapped = class_arena.intern_from_iface(
                        &iface_arena,
                        itree,
                        neg_depth,
                        direct_pos as u32,
                    );
                    own_tree = class_arena.merge(&mut iface_arena, own_tree, wrapped);
                }
            }

            let sup_active = if has_ext_sup {
                let sup_idx = sup as usize;
                let newly_shadowed = bit_arena.and_not(class_shadowed[ci], class_shadowed[sup_idx]);
                class_arena.erase_mask(
                    active_min_tree[sup_idx],
                    newly_shadowed,
                    bit_arena,
                    &mut iface_arena,
                )
            } else {
                0
            };
            let own_unshad =
                class_arena.erase_mask(own_tree, class_shadowed[ci], bit_arena, &mut iface_arena);
            active_min_tree[ci] = class_arena.merge(&mut iface_arena, sup_active, own_unshad);

            if any_unshad_zero {
                let sup_full = if has_ext_sup {
                    full_min_tree[sup as usize]
                } else {
                    0
                };
                full_min_tree[ci] = class_arena.merge(&mut iface_arena, sup_full, own_tree);
            }
        } else {
            let k = comp.len();
            let mut cycle: Vec<usize> = Vec::with_capacity(k);
            let mut cur = comp[0] as usize;
            for _ in 0..k {
                cycle.push(cur);
                let sup = up_graph.class_super_idx[cur];
                if sup == u32::MAX {
                    break;
                }
                cur = sup as usize;
            }
            let clen = cycle.len();
            let base_depth = (clen.saturating_sub(1)) as u32;
            let base_neg_depth = u32::MAX - base_depth;

            let mut own_base_vec = vec![0u32; clen];
            let mut own_unshad_vec = vec![0u32; clen];
            for (idx, &node_ci) in cycle.iter().enumerate() {
                topo_depth[node_ci] = base_depth;
                let mut own_tree = 0u32;
                for (direct_pos, &i_idx) in up_graph.class_direct_ifaces[node_ci].iter().enumerate()
                {
                    let itree = iface_trees[i_idx as usize];
                    if itree != 0 {
                        let wrapped = class_arena.intern_from_iface(
                            &iface_arena,
                            itree,
                            base_neg_depth,
                            direct_pos as u32,
                        );
                        own_tree = class_arena.merge(&mut iface_arena, own_tree, wrapped);
                    }
                }
                own_base_vec[idx] = own_tree;
                own_unshad_vec[idx] = class_arena.erase_mask(
                    own_tree,
                    class_shadowed[node_ci],
                    bit_arena,
                    &mut iface_arena,
                );
            }

            let mut acc_active = 0u32;
            let mut acc_full = 0u32;
            for step in (0..(2 * clen)).rev() {
                let c_pos = step % clen;
                let node_ci = cycle[c_pos];
                acc_active = class_arena.shift_neg_depth(&iface_arena, acc_active, 1);
                acc_active = class_arena.merge(&mut iface_arena, own_unshad_vec[c_pos], acc_active);
                if any_unshad_zero {
                    acc_full = class_arena.shift_neg_depth(&iface_arena, acc_full, 1);
                    acc_full = class_arena.merge(&mut iface_arena, own_base_vec[c_pos], acc_full);
                }
                if step < clen {
                    active_min_tree[node_ci] = acc_active;
                    if any_unshad_zero {
                        full_min_tree[node_ci] = acc_full;
                    }
                }
            }
        }
    }

    for tied_list in ties_by_root.values() {
        for &(rcid, ci, is_unshad_zero) in tied_list {
            let tree_root = if is_unshad_zero {
                full_min_tree[ci]
            } else {
                active_min_tree[ci]
            };
            if tree_root != 0 {
                let win_slot = class_arena.best_slot(tree_root) as usize;
                out.insert(rcid, up_graph.providers[win_slot].2);
            }
        }
    }

    #[cfg(test)]
    record_pers_min_key_arena_stats(
        iface_arena.nodes.len() + class_arena.nodes.len(),
        iface_arena.merge_memo.len()
            + class_arena.merge_memo.len()
            + class_arena.erase_branch_memo.len()
            + class_arena.erase_word_memo.len(),
    );
}

fn any_large_provider_set_shadows(
    module: &Module,
    canon_table: &[ClassId],
    static_types: &StaticTypeIndex,
    providers: &[(ClassId, u32, FuncId)],
) -> bool {
    let mut provider_bits = HybridBitSet::new();
    for &(icid, _, _) in providers {
        if !matches!(
            static_types.class_type(icid),
            Some(StaticClassType::Nominal(role))
                if *role != erek_ir::module::StaticNominalRole::ObjectRoot
        ) {
            return true;
        }
        let _ = provider_bits.insert(icid.raw());
    }

    let mut vis = HybridBitSet::new();
    let mut stack: Vec<ClassId> = Vec::new();
    for &(icid, _, _) in providers {
        let Some(cls) = module.class(icid) else {
            continue;
        };
        if let Some(raw_sup) = cls.super_class {
            let sup = canonicalize_class_id_in(raw_sup, canon_table);
            if sup != icid && vis.insert(sup.raw()) {
                if provider_bits.contains(sup.raw()) {
                    return true;
                }
                stack.push(sup);
            }
        }
        for &raw_i in &cls.interfaces {
            let pi = canonicalize_class_id_in(raw_i, canon_table);
            if pi != icid && vis.insert(pi.raw()) {
                if provider_bits.contains(pi.raw()) {
                    return true;
                }
                stack.push(pi);
            }
        }
    }

    while let Some(cur) = stack.pop() {
        let Some(cls) = module.class(cur) else {
            continue;
        };
        if let Some(raw_sup) = cls.super_class {
            let sup = canonicalize_class_id_in(raw_sup, canon_table);
            if vis.insert(sup.raw()) {
                if provider_bits.contains(sup.raw()) {
                    return true;
                }
                stack.push(sup);
            }
        }
        for &raw_i in &cls.interfaces {
            let pi = canonicalize_class_id_in(raw_i, canon_table);
            if vis.insert(pi.raw()) {
                if provider_bits.contains(pi.raw()) {
                    return true;
                }
                stack.push(pi);
            }
        }
    }

    false
}

/// Compute `shadows_of: Vec<u32>` (`PersBitSetArena` root per provider `q in 0..P`,
/// where bit `p` is set in `shadows_of[q]` iff
/// `p != q && static_types.is_class_subtype(icid_q, icid_p, Covariant)`) in
/// `O((V_nom + E_nom) log P)` without `O(P²)` pairwise queries or `w_len` dense matrices (`#146`).
fn build_large_provider_shadows(
    module: &Module,
    canon_table: &[ClassId],
    static_types: &StaticTypeIndex,
    providers: &[(ClassId, u32, FuncId)],
    arena: &mut PersBitSetArena,
) -> Vec<u32> {
    let num_providers = providers.len();
    let mut nom_nodes: Vec<ClassId> = Vec::new();
    let mut nom_idx: HashMap<ClassId, u32> = HashMap::new();
    let mut object_root_set = 0u32;
    let mut non_nominal_providers: Vec<usize> = Vec::new();

    for (p_slot, &(icid, _, _)) in providers.iter().enumerate() {
        match static_types.class_type(icid) {
            Some(StaticClassType::Nominal(role)) => {
                if *role == erek_ir::module::StaticNominalRole::ObjectRoot {
                    object_root_set = arena.set_bit(object_root_set, p_slot as u32);
                }
                nom_idx.entry(icid).or_insert_with(|| {
                    let id = nom_nodes.len() as u32;
                    nom_nodes.push(icid);
                    id
                });
            }
            _ => non_nominal_providers.push(p_slot),
        }
    }

    let mut nom_fwd: Vec<Vec<u32>> = Vec::new();
    let mut seen_stamp: Vec<u32> = vec![0u32; nom_nodes.len()];
    let mut cur_stamp: u32 = 0;
    let mut cursor = 0usize;
    while cursor < nom_nodes.len() {
        let cid = nom_nodes[cursor];
        let mut parents: Vec<u32> = Vec::new();
        if seen_stamp.len() < nom_nodes.len() {
            seen_stamp.resize(nom_nodes.len(), 0);
        }
        let stamp = next_seen_stamp(&mut seen_stamp, &mut cur_stamp);
        if let Some(cls) = module.class(cid) {
            if let Some(raw_sup) = cls.super_class {
                let sup = canonicalize_class_id_in(raw_sup, canon_table);
                if matches!(
                    static_types.class_type(sup),
                    Some(StaticClassType::Nominal(_))
                ) {
                    let p_id = *nom_idx.entry(sup).or_insert_with(|| {
                        let next = nom_nodes.len() as u32;
                        nom_nodes.push(sup);
                        next
                    });
                    if p_id as usize >= seen_stamp.len() {
                        seen_stamp.resize(nom_nodes.len(), 0);
                    }
                    if p_id != cursor as u32 && seen_stamp[p_id as usize] != stamp {
                        seen_stamp[p_id as usize] = stamp;
                        parents.push(p_id);
                    }
                }
            }
            for &raw_i in &cls.interfaces {
                let pi = canonicalize_class_id_in(raw_i, canon_table);
                if matches!(
                    static_types.class_type(pi),
                    Some(StaticClassType::Nominal(_))
                ) {
                    let p_id = *nom_idx.entry(pi).or_insert_with(|| {
                        let next = nom_nodes.len() as u32;
                        nom_nodes.push(pi);
                        next
                    });
                    if p_id as usize >= seen_stamp.len() {
                        seen_stamp.resize(nom_nodes.len(), 0);
                    }
                    if p_id != cursor as u32 && seen_stamp[p_id as usize] != stamp {
                        seen_stamp[p_id as usize] = stamp;
                        parents.push(p_id);
                    }
                }
            }
        }
        nom_fwd.push(parents);
        cursor += 1;
    }

    let mut nom_own_provider: Vec<u32> = vec![u32::MAX; nom_nodes.len()];
    for (p_slot, &(icid, _, _)) in providers.iter().enumerate() {
        if let Some(&nid) = nom_idx.get(&icid) {
            nom_own_provider[nid as usize] = p_slot as u32;
        }
    }

    let sccs = erek_ir::tarjan_scc(nom_nodes.len(), |u| nom_fwd[u as usize].iter().copied());
    let num_sccs = sccs.len();
    let mut node_to_scc = vec![0u32; nom_nodes.len()];
    let mut scc_provider_count = vec![0u32; num_sccs];
    let mut scc_reach = vec![0u32; num_sccs];

    for (si, comp) in sccs.iter().enumerate() {
        let mut reach = object_root_set;
        for &u in comp {
            node_to_scc[u as usize] = si as u32;
            let own_p = nom_own_provider[u as usize];
            if own_p != u32::MAX {
                scc_provider_count[si] += 1;
                reach = arena.set_bit(reach, own_p);
            }
        }
        for &u in comp {
            for &v in &nom_fwd[u as usize] {
                let target_si = node_to_scc[v as usize] as usize;
                if target_si != si {
                    reach = arena.or(reach, scc_reach[target_si]);
                }
            }
        }
        scc_reach[si] = reach;
    }

    let mut shadows_of = vec![0u32; num_providers];
    for (q, &(icid_q, _, _)) in providers.iter().enumerate() {
        if let Some(&nid) = nom_idx.get(&icid_q) {
            let si = node_to_scc[nid as usize] as usize;
            let mut sh = scc_reach[si];
            if scc_provider_count[si] <= 1 {
                sh = arena.clear_bit(sh, q as u32);
            }
            shadows_of[q] = sh;
        }
    }
    if !non_nominal_providers.is_empty() {
        for (q, &(icid_q, _, _)) in providers.iter().enumerate() {
            for &np in &non_nominal_providers {
                if np != q
                    && static_types.is_class_subtype(
                        icid_q,
                        providers[np].0,
                        ArrayVariance::Covariant,
                    )
                {
                    shadows_of[q] = arena.set_bit(shadows_of[q], np as u32);
                }
                if np != q
                    && static_types.is_class_subtype(
                        providers[np].0,
                        icid_q,
                        ArrayVariance::Covariant,
                    )
                {
                    shadows_of[np] = arena.set_bit(shadows_of[np], q as u32);
                }
            }
        }
    }
    shadows_of
}

impl ConeDefaultInterfaceResolver {
    #[inline]
    fn resolve(&self, rcid: ClassId) -> Option<FuncId> {
        self.resolved.as_ref()?.get(&rcid).copied()
    }

    fn build<F>(
        module: &Module,
        canon_table: &[ClassId],
        static_types: &StaticTypeIndex,
        query_classes: &[ClassId],
        mut match_iface_method: F,
    ) -> Self
    where
        F: FnMut(&erek_ir::ClassData) -> Option<FuncId>,
    {
        if query_classes.is_empty() {
            return Self { resolved: None };
        }

        let mut class_nodes: Vec<ClassId> = Vec::with_capacity(query_classes.len());
        let mut class_id_to_idx: HashMap<ClassId, u32> =
            HashMap::with_capacity(query_classes.len());
        let mut class_work: Vec<u32> = Vec::with_capacity(query_classes.len());

        for &raw_rcid in query_classes {
            let rcid = canonicalize_class_id_in(raw_rcid, canon_table);
            if module.class(rcid).is_some()
                && let std::collections::hash_map::Entry::Vacant(entry) =
                    class_id_to_idx.entry(rcid)
            {
                let idx = class_nodes.len() as u32;
                class_nodes.push(rcid);
                entry.insert(idx);
                class_work.push(idx);
            }
        }

        let mut iface_nodes: Vec<ClassId> = Vec::new();
        let mut iface_id_to_idx: HashMap<ClassId, u32> = HashMap::new();

        while let Some(ci_u32) = class_work.pop() {
            let cid = class_nodes[ci_u32 as usize];
            let Some(cls) = module.class(cid) else {
                continue;
            };
            if cls.modifiers.contains(Modifiers::INTERFACE) {
                iface_id_to_idx.entry(cid).or_insert_with(|| {
                    let i_idx = iface_nodes.len() as u32;
                    iface_nodes.push(cid);
                    i_idx
                });
            }
            for &raw_i in &cls.interfaces {
                let icid = canonicalize_class_id_in(raw_i, canon_table);
                if module.class(icid).is_some() {
                    iface_id_to_idx.entry(icid).or_insert_with(|| {
                        let i_idx = iface_nodes.len() as u32;
                        iface_nodes.push(icid);
                        i_idx
                    });
                }
            }
            if let Some(raw_sup) = cls.super_class {
                let sup = canonicalize_class_id_in(raw_sup, canon_table);
                if module.class(sup).is_some()
                    && let std::collections::hash_map::Entry::Vacant(entry) =
                        class_id_to_idx.entry(sup)
                {
                    let s_idx = class_nodes.len() as u32;
                    class_nodes.push(sup);
                    entry.insert(s_idx);
                    class_work.push(s_idx);
                }
            }
        }

        let mut providers: Vec<(ClassId, u32, FuncId)> = Vec::new();
        let mut iface_provider_slot: Vec<u32> = Vec::new();
        let mut iface_fwd: Vec<Vec<u32>> = Vec::new();
        let mut seen_stamp: Vec<u32> = vec![0u32; iface_nodes.len()];
        let mut cur_stamp: u32 = 0;

        let mut i_cursor = 0usize;
        while i_cursor < iface_nodes.len() {
            let icid = iface_nodes[i_cursor];
            let mut parents: Vec<u32> = Vec::new();
            let mut own_slot = u32::MAX;
            if seen_stamp.len() < iface_nodes.len() {
                seen_stamp.resize(iface_nodes.len(), 0);
            }
            let stamp = next_seen_stamp(&mut seen_stamp, &mut cur_stamp);
            if let Some(icls) = module.class(icid) {
                if let Some(mfid) = match_iface_method(icls) {
                    own_slot = providers.len() as u32;
                    providers.push((icid, i_cursor as u32, mfid));
                }
                if let Some(raw_isup) = icls.super_class {
                    let isup = canonicalize_class_id_in(raw_isup, canon_table);
                    if module
                        .class(isup)
                        .is_some_and(|c| c.modifiers.contains(Modifiers::INTERFACE))
                    {
                        let p_idx = *iface_id_to_idx.entry(isup).or_insert_with(|| {
                            let next = iface_nodes.len() as u32;
                            iface_nodes.push(isup);
                            next
                        });
                        if p_idx as usize >= seen_stamp.len() {
                            seen_stamp.resize(iface_nodes.len(), 0);
                        }
                        if p_idx != i_cursor as u32 && seen_stamp[p_idx as usize] != stamp {
                            seen_stamp[p_idx as usize] = stamp;
                            parents.push(p_idx);
                        }
                    }
                }
                for &raw_pi in &icls.interfaces {
                    let pi = canonicalize_class_id_in(raw_pi, canon_table);
                    if module.class(pi).is_some() {
                        let p_idx = *iface_id_to_idx.entry(pi).or_insert_with(|| {
                            let next = iface_nodes.len() as u32;
                            iface_nodes.push(pi);
                            next
                        });
                        if p_idx as usize >= seen_stamp.len() {
                            seen_stamp.resize(iface_nodes.len(), 0);
                        }
                        if p_idx != i_cursor as u32 && seen_stamp[p_idx as usize] != stamp {
                            seen_stamp[p_idx as usize] = stamp;
                            parents.push(p_idx);
                        }
                    }
                }
            }
            iface_provider_slot.push(own_slot);
            iface_fwd.push(parents);
            i_cursor += 1;
        }

        let num_providers = providers.len();
        if num_providers == 0 {
            return Self { resolved: None };
        }

        let num_ifaces = iface_nodes.len();
        let num_classes = class_nodes.len();
        let mut rev_iface: Vec<Vec<u32>> = vec![Vec::new(); num_ifaces];
        for (u, parents) in iface_fwd.iter().enumerate() {
            for &p in parents {
                rev_iface[p as usize].push(u as u32);
            }
        }

        if seen_stamp.len() < num_ifaces {
            seen_stamp.resize(num_ifaces, 0);
        }
        let mut class_super_idx: Vec<u32> = vec![u32::MAX; num_classes];
        let mut class_direct_ifaces: Vec<Vec<u32>> = Vec::with_capacity(num_classes);
        for (ci, &cid) in class_nodes.iter().enumerate() {
            let mut direct: Vec<u32> = Vec::new();
            let stamp = next_seen_stamp(&mut seen_stamp, &mut cur_stamp);
            if let Some(cls) = module.class(cid) {
                if cls.modifiers.contains(Modifiers::INTERFACE)
                    && let Some(&i_idx) = iface_id_to_idx.get(&cid)
                {
                    seen_stamp[i_idx as usize] = stamp;
                    direct.push(i_idx);
                }
                for &raw_i in &cls.interfaces {
                    let icid = canonicalize_class_id_in(raw_i, canon_table);
                    if let Some(&i_idx) = iface_id_to_idx.get(&icid)
                        && seen_stamp[i_idx as usize] != stamp
                    {
                        seen_stamp[i_idx as usize] = stamp;
                        direct.push(i_idx);
                    }
                }
                if let Some(raw_sup) = cls.super_class {
                    let sup = canonicalize_class_id_in(raw_sup, canon_table);
                    if let Some(&s_idx) = class_id_to_idx.get(&sup) {
                        class_super_idx[ci] = s_idx;
                    }
                }
            }
            class_direct_ifaces.push(direct);
        }

        let class_sccs = erek_ir::tarjan_scc(num_classes, |ci| {
            let sup = class_super_idx[ci as usize];
            (sup != u32::MAX).then_some(sup).into_iter()
        });

        let up_graph = ConeUpwardGraph {
            class_nodes,
            class_id_to_idx,
            class_super_idx,
            class_direct_ifaces,
            iface_fwd,
            rev_iface,
            providers,
            iface_provider_slot,
            class_sccs,
        };

        if num_providers == 1 {
            let solved = up_graph.solve_first_provider(|_| true);
            let mut out = HashMap::new();
            for &raw_rcid in query_classes {
                let rcid = canonicalize_class_id_in(raw_rcid, canon_table);
                if let Some(&ci) = up_graph.class_id_to_idx.get(&rcid)
                    && let Some((_, fid)) = solved[ci as usize]
                {
                    out.insert(rcid, fid);
                }
            }
            return Self {
                resolved: (!out.is_empty()).then_some(out),
            };
        }

        if num_providers <= 64 {
            let mut shadows_of = [0u64; 64];
            let mut any_shadows = false;
            for q in 0..num_providers {
                let mut m = 0u64;
                for p in 0..num_providers {
                    if q != p
                        && static_types.is_class_subtype(
                            up_graph.providers[q].0,
                            up_graph.providers[p].0,
                            ArrayVariance::Covariant,
                        )
                    {
                        m |= 1u64 << p;
                    }
                }
                shadows_of[q] = m;
                if m != 0 {
                    any_shadows = true;
                }
            }

            if !any_shadows {
                let solved = up_graph.solve_first_provider(|_| true);
                let mut out = HashMap::new();
                for &raw_rcid in query_classes {
                    let rcid = canonicalize_class_id_in(raw_rcid, canon_table);
                    if let Some(&ci) = up_graph.class_id_to_idx.get(&rcid)
                        && let Some((_, fid)) = solved[ci as usize]
                    {
                        out.insert(rcid, fid);
                    }
                }
                return Self {
                    resolved: (!out.is_empty()).then_some(out),
                };
            }

            let iface_sccs = erek_ir::tarjan_scc(num_ifaces, |u| {
                up_graph.iface_fwd[u as usize].iter().copied()
            });
            let mut iface_mask = vec![0u64; num_ifaces];
            for comp in &iface_sccs {
                let mut m = 0u64;
                for &u in comp {
                    let slot = up_graph.iface_provider_slot[u as usize];
                    if slot != u32::MAX {
                        m |= 1u64 << slot;
                    }
                    for &p in &up_graph.iface_fwd[u as usize] {
                        m |= iface_mask[p as usize];
                    }
                }
                for &u in comp {
                    iface_mask[u as usize] = m;
                }
            }

            let mut class_mask = vec![0u64; num_classes];
            for comp in &up_graph.class_sccs {
                let mut m = 0u64;
                for &ci_u32 in comp {
                    let ci = ci_u32 as usize;
                    for &i_idx in &up_graph.class_direct_ifaces[ci] {
                        m |= iface_mask[i_idx as usize];
                    }
                    let sup = up_graph.class_super_idx[ci];
                    if sup != u32::MAX {
                        m |= class_mask[sup as usize];
                    }
                }
                for &ci_u32 in comp {
                    class_mask[ci_u32 as usize] = m;
                }
            }

            let mut out: HashMap<ClassId, FuncId> = HashMap::new();
            let mut global_first_opt: Option<Vec<Option<(u32, FuncId)>>> = None;
            let mut residual_ties: Vec<(ClassId, usize, u64)> = Vec::new();
            for &raw_rcid in query_classes {
                let rcid = canonicalize_class_id_in(raw_rcid, canon_table);
                if out.contains_key(&rcid) {
                    continue;
                }
                let Some(&ci_u32) = up_graph.class_id_to_idx.get(&rcid) else {
                    continue;
                };
                let ci = ci_u32 as usize;
                let m = class_mask[ci];
                if m == 0 {
                    continue;
                }
                let mut shadowed = 0u64;
                let mut rem = m;
                while rem != 0 {
                    let q = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    shadowed |= shadows_of[q];
                }
                let unshadowed = m & !shadowed;
                let target_mask = if unshadowed != 0 { unshadowed } else { m };
                if target_mask.count_ones() == 1 {
                    let win = target_mask.trailing_zeros() as usize;
                    out.insert(rcid, up_graph.providers[win].2);
                } else {
                    let global_first = global_first_opt
                        .get_or_insert_with(|| up_graph.solve_first_provider(|_| true));
                    if let Some((g_slot, g_fid)) = global_first[ci]
                        && ((target_mask >> g_slot) & 1) != 0
                    {
                        out.insert(rcid, g_fid);
                    } else {
                        residual_ties.push((rcid, ci, target_mask));
                    }
                }
            }

            if !residual_ties.is_empty() {
                let mut ties_by_mask: BTreeMap<u64, Vec<(ClassId, usize)>> = BTreeMap::new();
                for &(rcid, ci, target_mask) in &residual_ties {
                    ties_by_mask
                        .entry(target_mask)
                        .or_default()
                        .push((rcid, ci));
                }
                if ties_by_mask.len() <= 8 {
                    for (target_mask, tied_list) in ties_by_mask {
                        let solved =
                            up_graph.solve_first_provider(|p| ((target_mask >> p) & 1) != 0);
                        for (rcid, ci) in tied_list {
                            if let Some((_, fid)) = solved[ci] {
                                out.insert(rcid, fid);
                            }
                        }
                    }
                } else {
                    solve_residual_64_ties_ranked(&up_graph, &residual_ties, &mut out);
                }
            }

            return Self {
                resolved: (!out.is_empty()).then_some(out),
            };
        }

        // `num_providers > 64`: fast `O(V_up + E_up)` check for zero-shadowing first!
        if !any_large_provider_set_shadows(module, canon_table, static_types, &up_graph.providers) {
            let solved = up_graph.solve_first_provider(|_| true);
            let mut out = HashMap::new();
            for &raw_rcid in query_classes {
                let rcid = canonicalize_class_id_in(raw_rcid, canon_table);
                if let Some(&ci) = up_graph.class_id_to_idx.get(&rcid)
                    && let Some((_, fid)) = solved[ci as usize]
                {
                    out.insert(rcid, fid);
                }
            }
            return Self {
                resolved: (!out.is_empty()).then_some(out),
            };
        }

        let w_len = num_providers.div_ceil(64);
        let mut arena = PersBitSetArena::new(w_len);
        let shadows_of = build_large_provider_shadows(
            module,
            canon_table,
            static_types,
            &up_graph.providers,
            &mut arena,
        );

        let iface_sccs = erek_ir::tarjan_scc(num_ifaces, |u| {
            up_graph.iface_fwd[u as usize].iter().copied()
        });
        let mut iface_reach = vec![0u32; num_ifaces];
        let mut iface_shadowed = vec![0u32; num_ifaces];

        for comp in &iface_sccs {
            let mut r_root = 0u32;
            let mut s_root = 0u32;
            for &u in comp {
                let slot = up_graph.iface_provider_slot[u as usize];
                if slot != u32::MAX {
                    r_root = arena.set_bit(r_root, slot);
                    s_root = arena.or(s_root, shadows_of[slot as usize]);
                }
                for &p in &up_graph.iface_fwd[u as usize] {
                    r_root = arena.or(r_root, iface_reach[p as usize]);
                    s_root = arena.or(s_root, iface_shadowed[p as usize]);
                }
            }
            for &u in comp {
                iface_reach[u as usize] = r_root;
                iface_shadowed[u as usize] = s_root;
            }
        }

        let mut class_reach = vec![0u32; num_classes];
        let mut class_shadowed = vec![0u32; num_classes];
        for comp in &up_graph.class_sccs {
            let mut r_root = 0u32;
            let mut s_root = 0u32;
            for &ci_u32 in comp {
                let ci = ci_u32 as usize;
                for &i_idx in &up_graph.class_direct_ifaces[ci] {
                    r_root = arena.or(r_root, iface_reach[i_idx as usize]);
                    s_root = arena.or(s_root, iface_shadowed[i_idx as usize]);
                }
                let sup = up_graph.class_super_idx[ci];
                if sup != u32::MAX {
                    r_root = arena.or(r_root, class_reach[sup as usize]);
                    s_root = arena.or(s_root, class_shadowed[sup as usize]);
                }
            }
            for &ci_u32 in comp {
                class_reach[ci_u32 as usize] = r_root;
                class_shadowed[ci_u32 as usize] = s_root;
            }
        }

        let mut all_shadowable_root = 0u32;
        for &sh in &shadows_of {
            all_shadowable_root = arena.or(all_shadowable_root, sh);
        }
        let mut is_shadowable_provider = vec![false; num_providers];
        arena.collect_set_bits_into(all_shadowable_root, &mut is_shadowable_provider);

        let mut out: HashMap<ClassId, FuncId> = HashMap::new();
        let mut global_first_opt: Option<Vec<Option<(u32, FuncId)>>> = None;
        let mut unshad_only_first_opt: Option<Vec<Option<(u32, FuncId)>>> = None;
        let mut fixed_intersect_memo: Vec<u8> = vec![0u8; arena.nodes.len()];
        let mut ties_by_root: BTreeMap<u32, Vec<(ClassId, usize, bool)>> = BTreeMap::new();
        let mut any_unshad_zero = false;
        for &raw_rcid in query_classes {
            let rcid = canonicalize_class_id_in(raw_rcid, canon_table);
            if out.contains_key(&rcid) {
                continue;
            }
            let Some(&ci_u32) = up_graph.class_id_to_idx.get(&rcid) else {
                continue;
            };
            let ci = ci_u32 as usize;
            let reach_root = class_reach[ci];
            if reach_root == 0 {
                continue;
            }
            let unshad_root = arena.and_not(reach_root, class_shadowed[ci]);
            let is_unshad_zero = unshad_root == 0;
            let target_root = if !is_unshad_zero {
                unshad_root
            } else {
                reach_root
            };
            let pop = arena.popcount(target_root);
            if pop == 0 {
                continue;
            }
            if pop == 1 {
                let win = arena.first_bit(target_root) as usize;
                out.insert(rcid, up_graph.providers[win].2);
                continue;
            }
            let global_first =
                global_first_opt.get_or_insert_with(|| up_graph.solve_first_provider(|_| true));
            if let Some((g_slot, g_fid)) = global_first[ci]
                && arena.contains_bit(target_root, g_slot)
            {
                out.insert(rcid, g_fid);
            } else if !arena.intersects_fixed_mask(
                target_root,
                all_shadowable_root,
                &mut fixed_intersect_memo,
            ) {
                let unshad_first = unshad_only_first_opt.get_or_insert_with(|| {
                    up_graph.solve_first_provider(|p| !is_shadowable_provider[p as usize])
                });
                if let Some((_, u_fid)) = unshad_first[ci] {
                    out.insert(rcid, u_fid);
                }
            } else {
                any_unshad_zero |= is_unshad_zero;
                ties_by_root
                    .entry(target_root)
                    .or_default()
                    .push((rcid, ci, is_unshad_zero));
            }
        }

        if !ties_by_root.is_empty() {
            if ties_by_root.len() <= 16 {
                for (target_root, tied_list) in ties_by_root {
                    let solved =
                        up_graph.solve_first_provider(|p| arena.contains_bit(target_root, p));
                    for (rcid, ci, _) in tied_list {
                        if let Some((_, fid)) = solved[ci] {
                            out.insert(rcid, fid);
                        }
                    }
                }
            } else {
                solve_large_residual_ties_min_tree(
                    &up_graph,
                    &iface_sccs,
                    &mut arena,
                    &class_shadowed,
                    &ties_by_root,
                    any_unshad_zero,
                    &mut out,
                );
            }
        }

        #[cfg(test)]
        record_pers_bitset_arena_stats(arena.node_count(), arena.memo_entry_count());

        Self {
            resolved: (!out.is_empty()).then_some(out),
        }
    }
}

fn eval_virtual_class_chain_memoized(
    module: &Module,
    start_cid: ClassId,
    decl_fd: &FunctionData,
    canonical_static_record: &[ClassId],
    memo: &mut HashMap<ClassId, Option<Option<FuncId>>>,
    chain: &mut Vec<ClassId>,
    vis: &mut HashSet<ClassId>,
) -> Option<Option<FuncId>> {
    let canon_start = canonicalize_class_id_in(start_cid, canonical_static_record);
    if let Some(&cached) = memo.get(&canon_start) {
        return cached;
    }
    chain.clear();
    vis.clear();
    let mut cur = Some(canon_start);
    let mut base_res: Option<Option<FuncId>> = None;
    while let Some(cid) = cur {
        if let Some(&cached) = memo.get(&cid) {
            base_res = cached;
            break;
        }
        if !vis.insert(cid) {
            break;
        }
        let Some(cls) = module.class(cid) else {
            break;
        };
        if cls.modifiers.contains(Modifiers::INTERFACE) {
            break;
        }
        chain.push(cid);
        cur = cls
            .super_class
            .map(|sup| canonicalize_class_id_in(sup, canonical_static_record));
    }
    let mut acc = base_res;
    while let Some(cid) = chain.pop() {
        if let Some(cls) = module.class(cid)
            && let Some(mfid) = find_matching_virtual_method_on_single_class(module, cls, decl_fd)
        {
            let non_abs = module
                .func(mfid)
                .is_some_and(|fd| !fd.modifiers.contains(Modifiers::ABSTRACT));
            acc = Some(non_abs.then_some(mfid));
        }
        memo.insert(cid, acc);
    }
    acc
}

#[expect(
    clippy::too_many_arguments,
    reason = "reusable heap workstacks and memo table passed across CHA cone scan"
)]
fn eval_named_class_chain_memoized(
    module: &Module,
    start_cid: ClassId,
    method_name: Sym,
    explicit_arity: Option<usize>,
    canonical_static_record: &[ClassId],
    memo: &mut HashMap<ClassId, Option<Option<FuncId>>>,
    chain: &mut Vec<ClassId>,
    vis: &mut HashSet<ClassId>,
) -> Option<Option<FuncId>> {
    let canon_start = canonicalize_class_id_in(start_cid, canonical_static_record);
    if let Some(&cached) = memo.get(&canon_start) {
        return cached;
    }
    chain.clear();
    vis.clear();
    let mut cur = Some(canon_start);
    let mut base_res: Option<Option<FuncId>> = None;
    while let Some(cid) = cur {
        if let Some(&cached) = memo.get(&cid) {
            base_res = cached;
            break;
        }
        if !vis.insert(cid) {
            break;
        }
        let Some(cls) = module.class(cid) else {
            break;
        };
        if cls.modifiers.contains(Modifiers::INTERFACE) {
            break;
        }
        chain.push(cid);
        cur = cls
            .super_class
            .map(|sup| canonicalize_class_id_in(sup, canonical_static_record));
    }
    let mut acc = base_res;
    while let Some(cid) = chain.pop() {
        if let Some(cls) = module.class(cid)
            && let Some(mfid) =
                find_matching_named_method_on_single_class(module, cls, method_name, explicit_arity)
        {
            let non_abs = module
                .func(mfid)
                .is_some_and(|fd| !fd.modifiers.contains(Modifiers::ABSTRACT));
            acc = Some(non_abs.then_some(mfid));
        }
        memo.insert(cid, acc);
    }
    acc
}

#[inline]
fn record_cha_method_owner(
    method_owner: &mut [Vec<(ClassDefId, bool)>],
    mfid: FuncId,
    owner: (ClassDefId, bool),
) {
    if let Some(owners) = method_owner.get_mut(mfid.index())
        && !owners.contains(&owner)
    {
        owners.push(owner);
    }
}

fn index_static_class_data<'a>(
    module: &'a Module,
    rcid: ClassId,
    cls_data: &erek_ir::ClassData,
    classes: &mut Vec<ClassDef>,
    ctor_to_classes: &mut [Vec<ClassDefId>],
    method_owner: &mut [Vec<(ClassDefId, bool)>],
    sym_byte_map: &mut ExactSymByteMap<'a>,
) -> ClassDefId {
    let cid = ClassDefId(classes.len() as u32);
    let mut ctor: Option<FuncId> = None;
    let mut instance_methods: BTreeMap<Sym, Vec<FuncId>> = BTreeMap::new();
    let mut static_methods: BTreeMap<Sym, Vec<FuncId>> = BTreeMap::new();
    let mut instance_getters: BTreeMap<Sym, Vec<FuncId>> = BTreeMap::new();
    let mut static_getters: BTreeMap<Sym, Vec<FuncId>> = BTreeMap::new();
    let mut instance_setters: BTreeMap<Sym, Vec<FuncId>> = BTreeMap::new();
    let mut static_setters: BTreeMap<Sym, Vec<FuncId>> = BTreeMap::new();

    for &mfid in &cls_data.methods {
        let Some(fd) = module.func(mfid) else {
            continue;
        };
        let mname = module.sym.resolve(fd.name).unwrap_or("");
        if fd.kind == FunctionKind::Constructor || mname == "<ctor>" {
            if ctor.is_none() {
                ctor = Some(mfid);
            }
            if let Some(list) = ctor_to_classes.get_mut(mfid.index()) {
                list.push(cid);
            }
            record_cha_method_owner(method_owner, mfid, (cid, false));
            continue;
        }
        if crate::module_link::is_singleton_init_func(module, fd) {
            continue;
        }
        let is_static = fd.modifiers.contains(Modifiers::STATIC);
        record_cha_method_owner(method_owner, mfid, (cid, is_static));
        if is_static_arkts_setter(module, fd) {
            let map = if is_static {
                &mut static_setters
            } else {
                &mut instance_setters
            };
            map.entry(fd.name).or_default().push(mfid);
            if let Some(prop_sym) =
                sym_byte_map.stripped_accessor_prop_sym(module, fd.name, b"%%set-")
                && prop_sym != fd.name
            {
                map.entry(prop_sym).or_default().push(mfid);
            }
        } else if is_static_arkts_getter(module, fd) {
            let map = if is_static {
                &mut static_getters
            } else {
                &mut instance_getters
            };
            map.entry(fd.name).or_default().push(mfid);
            if let Some(prop_sym) =
                sym_byte_map.stripped_accessor_prop_sym(module, fd.name, b"%%get-")
                && prop_sym != fd.name
            {
                map.entry(prop_sym).or_default().push(mfid);
            }
        } else {
            let map = if is_static {
                &mut static_methods
            } else {
                &mut instance_methods
            };
            map.entry(fd.name).or_default().push(mfid);
        }
    }

    classes.push(ClassDef {
        ctor,
        enclosing_func: None,
        static_record: Some(rcid),
        heritage: None,
        is_sendable: false,
        super_classes: Vec::new(),
        sub_classes: Vec::new(),
        instance_methods,
        static_methods,
        instance_getters,
        static_getters,
        instance_setters,
        static_setters,
    });
    cid
}

#[expect(
    clippy::too_many_arguments,
    reason = "flat arena index tables passed directly during single-pass class scan"
)]
fn index_class_def(
    module: &Module,
    enclosing_func: FuncId,
    cls: &DefineClassData,
    is_sendable: bool,
    classes: &mut Vec<ClassDef>,
    ctor_to_classes: &mut [Vec<ClassDefId>],
    method_owner: &mut [Vec<(ClassDefId, bool)>],
    enclosing_sendable_class: &mut [Option<ClassDefId>],
    capture_sites: &mut Vec<(InstId, FuncId)>,
    parent_children: &mut Vec<FuncId>,
    def_iid: InstId,
) -> ClassDefId {
    let ctor = cls.ctor;
    let cid = ClassDefId(classes.len() as u32);
    if let Some(list) = ctor_to_classes.get_mut(ctor.index()) {
        list.push(cid);
    }
    record_cha_method_owner(method_owner, ctor, (cid, false));
    if is_sendable && let Some(slot) = enclosing_sendable_class.get_mut(ctor.index()) {
        *slot = Some(cid);
    }
    capture_sites.push((def_iid, ctor));
    push_unique_func(parent_children, ctor);
    let mut recorded_capture_funcs = HybridBitSet::new();
    let _ = recorded_capture_funcs.insert(ctor.raw());

    let mut instance_methods: BTreeMap<Sym, Vec<FuncId>> = BTreeMap::new();
    let mut static_methods: BTreeMap<Sym, Vec<FuncId>> = BTreeMap::new();
    let mut instance_getters: BTreeMap<Sym, Vec<FuncId>> = BTreeMap::new();
    let mut static_getters: BTreeMap<Sym, Vec<FuncId>> = BTreeMap::new();
    let mut instance_setters: BTreeMap<Sym, Vec<FuncId>> = BTreeMap::new();
    let mut static_setters: BTreeMap<Sym, Vec<FuncId>> = BTreeMap::new();

    cls.for_each_method_member(module, is_sendable, |m| {
        let mfid = m.func;
        record_cha_method_owner(method_owner, mfid, (cid, m.is_static));
        if is_sendable && let Some(slot) = enclosing_sendable_class.get_mut(mfid.index()) {
            *slot = Some(cid);
        }
        if recorded_capture_funcs.insert(mfid.raw()) {
            capture_sites.push((def_iid, mfid));
        }
        push_unique_func(parent_children, mfid);

        if let Some(name_sym) = m
            .key_sym
            .or_else(|| resolve_const_prop_key(module, m.key).as_sym())
        {
            let map = match m.kind {
                FunctionKind::Setter => {
                    if m.is_static {
                        &mut static_setters
                    } else {
                        &mut instance_setters
                    }
                }
                FunctionKind::Getter => {
                    if m.is_static {
                        &mut static_getters
                    } else {
                        &mut instance_getters
                    }
                }
                _ => {
                    if m.is_static {
                        &mut static_methods
                    } else {
                        &mut instance_methods
                    }
                }
            };
            map.entry(name_sym).or_default().push(mfid);
        }
    });

    // Preserve lexical-child / capture-site discovery for any unpaired or nested
    // `MethodRef` inside `cls.members` without duplicating paired method entries.
    module.consts.visit_method_refs(cls.members, |mfid, _kind| {
        if recorded_capture_funcs.insert(mfid.raw()) {
            capture_sites.push((def_iid, mfid));
        }
        push_unique_func(parent_children, mfid);
    });

    classes.push(ClassDef {
        ctor: Some(ctor),
        enclosing_func: Some(enclosing_func),
        static_record: None,
        heritage: cls.heritage,
        is_sendable,
        super_classes: Vec::new(),
        sub_classes: Vec::new(),
        instance_methods,
        static_methods,
        instance_getters,
        static_getters,
        instance_setters,
        static_setters,
    });
    cid
}

#[expect(
    clippy::too_many_arguments,
    reason = "flat arena index tables passed directly during prototype/static attachment"
)]
fn attach_class_member(
    module: &Module,
    cls: &mut ClassDef,
    cid: ClassDefId,
    name: Sym,
    mfid: FuncId,
    is_static: bool,
    method_owner: &mut [Vec<(ClassDefId, bool)>],
    enclosing_sendable_class: &mut [Option<ClassDefId>],
) {
    record_cha_method_owner(method_owner, mfid, (cid, is_static));
    if cls.is_sendable
        && let Some(slot) = enclosing_sendable_class.get_mut(mfid.index())
        && slot.is_none()
    {
        *slot = Some(cid);
    }
    match module.func(mfid).map(|f| f.kind) {
        Some(FunctionKind::Setter) => {
            let map = if is_static {
                &mut cls.static_setters
            } else {
                &mut cls.instance_setters
            };
            map.entry(name).or_default().push(mfid);
        }
        Some(FunctionKind::Getter) => {
            let map = if is_static {
                &mut cls.static_getters
            } else {
                &mut cls.instance_getters
            };
            map.entry(name).or_default().push(mfid);
        }
        _ => {
            let map = if is_static {
                &mut cls.static_methods
            } else {
                &mut cls.instance_methods
            };
            map.entry(name).or_default().push(mfid);
        }
    }
}

fn sort_dedup_method_map(map: &mut BTreeMap<Sym, Vec<FuncId>>) {
    for list in map.values_mut() {
        list.sort();
        list.dedup();
    }
}

fn push_unique_func(list: &mut Vec<FuncId>, f: FuncId) {
    if !list.contains(&f) {
        list.push(f);
    }
}

fn compute_augmented_rpo(
    module: &Module,
    func_id: FuncId,
    exc_map: &ExceptionHandlerMap,
) -> Vec<BlockId> {
    let Some(func) = module.func(func_id) else {
        return Vec::new();
    };
    let Some(entry) = func.entry() else {
        return Vec::new();
    };
    erek_ir::cfg::compute_rpo_with(entry, &func.blocks, |bb| {
        augmented_succs_throwing(module, exc_map, bb)
    })
}

fn compute_func_env_stacks(
    module: &Module,
    rpo: &[BlockId],
    exc_map: &ExceptionHandlerMap,
    entry_stack: &DualEnvStack,
    is_lex_or_cap: &[bool],
    stack_at: &mut HashMap<InstId, DualEnvStack>,
) {
    if rpo.is_empty() {
        return;
    }
    let mut block_to_rpo: HashMap<BlockId, usize> = HashMap::with_capacity(rpo.len());
    for (idx, &b) in rpo.iter().enumerate() {
        block_to_rpo.entry(b).or_insert(idx);
    }

    let mut in_stacks: Vec<Option<DualEnvStack>> = vec![None; rpo.len()];
    let mut wl: BTreeSet<usize> = BTreeSet::new();
    let mut next_seed = 0usize;

    loop {
        while next_seed < rpo.len() && in_stacks[next_seed].is_some() {
            next_seed += 1;
        }
        if next_seed >= rpo.len() {
            break;
        }
        in_stacks[next_seed] = Some(entry_stack.clone());
        wl.insert(next_seed);

        while let Some(rpo_idx) = wl.pop_first() {
            let b = rpo[rpo_idx];
            let Some(bb) = module.block(b) else {
                continue;
            };
            let mut cur = in_stacks[rpo_idx]
                .clone()
                .unwrap_or_else(|| entry_stack.clone());
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if is_lex_or_cap.get(iid.index()).copied().unwrap_or(false) {
                    match stack_at.get_mut(&iid) {
                        Some(existing) => {
                            merge_dual_env_stacks(existing, &cur);
                        }
                        None => {
                            stack_at.insert(iid, cur.clone());
                        }
                    }
                }
                match &inst.op {
                    Op::NewLexEnv {
                        kind: LexEnvKind::Sendable,
                        ..
                    } => {
                        push_env_site(&mut cur.sendable, iid);
                    }
                    Op::NewLexEnv { .. } | Op::NewLexEnvWithName { .. } => {
                        push_env_site(&mut cur.plain, iid);
                    }
                    Op::PopLexEnv => {
                        // `PopLexEnv` (`poplexenv`) pops only `Plain` lexical environments;
                        // `Sendable` environments are NOT popped by `PopLexEnv`.
                        cur.plain.pop();
                    }
                    _ => {}
                }
            }
            for succ in augmented_succs_throwing(module, exc_map, b) {
                let Some(&succ_idx) = block_to_rpo.get(&succ) else {
                    continue;
                };
                let changed = match &mut in_stacks[succ_idx] {
                    Some(dst) => merge_dual_env_stacks(dst, &cur),
                    slot @ None => {
                        *slot = Some(cur.clone());
                        true
                    }
                };
                if changed {
                    wl.insert(succ_idx);
                }
            }
        }
    }
}

fn push_env_site(stack: &mut EnvStack, site: InstId) {
    stack.push(vec![site]);
    if stack.len() > MAX_ENV_DEPTH {
        let overflow = stack.len() - MAX_ENV_DEPTH;
        stack.drain(0..overflow);
    }
}

fn merge_dual_env_stacks(dst: &mut DualEnvStack, src: &DualEnvStack) -> bool {
    let c_plain = merge_env_stacks(&mut dst.plain, &src.plain);
    let c_sendable = merge_env_stacks(&mut dst.sendable, &src.sendable);
    c_plain || c_sendable
}

fn merge_env_stacks(dst: &mut EnvStack, src: &[Vec<InstId>]) -> bool {
    let src = &src[src.len().saturating_sub(MAX_ENV_DEPTH)..];
    if src.is_empty() {
        return false;
    }
    let mut changed = false;
    if src.len() > dst.len() {
        let extra = src.len() - dst.len();
        let mut expanded = Vec::with_capacity(src.len());
        for slot in &src[..extra] {
            expanded.push(slot.clone());
        }
        expanded.append(dst);
        *dst = expanded;
        changed = true;
    }
    let d_len = dst.len();
    let s_len = src.len();
    for off in 0..s_len {
        let d_slot = &mut dst[d_len - 1 - off];
        let s_slot = &src[s_len - 1 - off];
        for &site in s_slot {
            if !d_slot.contains(&site) && d_slot.len() < MAX_ENV_SITES_PER_SLOT {
                d_slot.push(site);
                d_slot.sort();
                changed = true;
            }
        }
    }
    changed
}

fn insert_prov(set: &mut BTreeSet<Prov>, p: Prov) -> bool {
    if set.contains(&p) || set.len() >= MAX_PROV_SET {
        return false;
    }
    set.insert(p)
}

fn insert_prov_checked(set: &mut BTreeSet<Prov>, p: Prov, truncated: &mut bool) -> bool {
    if set.contains(&p) {
        return false;
    }
    if set.len() >= MAX_PROV_SET {
        *truncated = true;
        return false;
    }
    set.insert(p)
}

fn union_prov_set(dst: &mut BTreeSet<Prov>, src: &BTreeSet<Prov>) -> bool {
    let mut changed = false;
    for &p in src {
        if dst.len() >= MAX_PROV_SET {
            break;
        }
        if dst.insert(p) {
            changed = true;
        }
    }
    changed
}

fn union_prov_set_checked(
    dst: &mut BTreeSet<Prov>,
    src: &BTreeSet<Prov>,
    truncated: &mut bool,
) -> bool {
    let mut changed = false;
    for &p in src {
        if dst.contains(&p) {
            continue;
        }
        if dst.len() >= MAX_PROV_SET {
            *truncated = true;
            break;
        }
        dst.insert(p);
        changed = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{add_func_named, emit, emit_void, entry_of, mk_module};
    use erek_ir::module::{ClassData, FieldData, StaticNominalRole};
    use erek_ir::{Dialect, EnvBase};

    #[test]
    fn lex_capture_worklist_resolves_six_hop_closure_capture_chain() {
        let mut m = mk_module();
        let target_fn = add_func_named(&mut m, "target_leaf_callee");
        let bt = entry_of(&m, target_fn);
        emit_void(&mut m, bt, Op::Return { value: None });

        // Reverse arena order (`f5 .. f0`) so propagation requires 5 dirty-parent hops
        // (> legacy `LEX_CAPTURE_ROUNDS = 2` dense scan!).
        let mut chain = Vec::new();
        for depth in (0..6).rev() {
            chain.push(add_func_named(&mut m, &format!("capture_hop_{depth}")));
        }
        chain.reverse();

        let b0 = entry_of(&m, chain[0]);
        let _ = emit(
            &mut m,
            b0,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let target_clos = emit(
            &mut m,
            b0,
            Op::DefineFunc {
                body: target_fn,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        emit_void(
            &mut m,
            b0,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: target_clos,
                kind: LexEnvKind::Plain,
            },
        );
        let _ = emit(
            &mut m,
            b0,
            Op::DefineFunc {
                body: chain[1],
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        emit_void(&mut m, b0, Op::Return { value: None });

        for d in 1..5 {
            let bd = entry_of(&m, chain[d]);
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
                    body: chain[d + 1],
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
            );
            emit_void(&mut m, bd, Op::Return { value: None });
        }

        let b5 = entry_of(&m, chain[5]);
        let loaded_fn = emit(
            &mut m,
            b5,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 4,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut m, b5, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let lex_env = crate::dataflow::lex_env::StaticLexEnvIndex::build(&m, &links);
        let reactive =
            ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(&m, &links, &lex_env);
        let cha = ClassHierarchyIndex::build_with_reactive(&m, &links, &reactive);
        assert_eq!(
            cha.resolve_call(chain[5], loaded_fn, CallKind::Dynamic),
            vec![target_fn]
        );
    }

    #[test]
    fn unconverged_prov_rounds_degrade_func_returns_complete_and_field_sealing_conservatively() {
        let mut m = Module::new();

        let obj_desc = m.sym.intern("Lstd/core/Object;");
        let obj_cid = ClassId::new(m.classes.len() as u32);
        let mut obj_cd = ClassData::new(obj_desc, obj_desc);
        obj_cd.source_lang = SourceLang::ArkTS;
        obj_cd.static_type = StaticClassType::Nominal(StaticNominalRole::ObjectRoot);
        m.classes.push(obj_cd);

        let isvc_desc = m.sym.intern("Lpkg/ISvc;");
        let isvc_cid = ClassId::new(m.classes.len() as u32);
        let mut isvc_cd = ClassData::new(isvc_desc, isvc_desc);
        isvc_cd.source_lang = SourceLang::ArkTS;
        isvc_cd.modifiers = Modifiers::PUBLIC
            .union(Modifiers::ABSTRACT)
            .union(Modifiers::INTERFACE);
        isvc_cd.static_type = StaticClassType::Nominal(StaticNominalRole::Regular);
        m.classes.push(isvc_cd);

        let impl_desc = m.sym.intern("Lpkg/ImplA;");
        let impl_cid = ClassId::new(m.classes.len() as u32);
        let mut impl_cd = ClassData::new(impl_desc, impl_desc);
        impl_cd.source_lang = SourceLang::ArkTS;
        impl_cd.modifiers = Modifiers::PUBLIC;
        impl_cd.super_class = Some(obj_cid);
        impl_cd.interfaces = vec![isvc_cid];
        impl_cd.static_type = StaticClassType::Nominal(StaticNominalRole::Regular);
        m.classes.push(impl_cd);

        let holder_desc = m.sym.intern("Lpkg/Holder;");
        let svc_sym = m.sym.intern("svc");
        let g_svc_sym = m.sym.intern("g_svc");
        let holder_cid = ClassId::new(m.classes.len() as u32);
        let mut holder_cd = ClassData::new(holder_desc, holder_desc);
        holder_cd.source_lang = SourceLang::ArkTS;
        holder_cd.modifiers = Modifiers::PUBLIC;
        holder_cd.super_class = Some(obj_cid);
        holder_cd.static_type = StaticClassType::Nominal(StaticNominalRole::Regular);
        holder_cd.fields.push(FieldData {
            name: svc_sym,
            ty: Ty::Static(StaticTy::Reference(isvc_cid)),
            modifiers: Modifiers::PUBLIC,
            initial_value: None,
            annotations: Vec::new(),
        });
        holder_cd.fields.push(FieldData {
            name: g_svc_sym,
            ty: Ty::Static(StaticTy::Reference(isvc_cid)),
            modifiers: Modifiers::PUBLIC.union(Modifiers::STATIC),
            initial_value: None,
            annotations: Vec::new(),
        });
        m.classes.push(holder_cd);

        let mk_static_fn = |m: &mut Module, name: &str| -> FuncId {
            let sym = m.sym.intern(name);
            let fid = FuncId::new(m.functions.len() as u32);
            let mut fd = FunctionData::new(holder_cid, sym, FunctionKind::Function);
            fd.dialect = Dialect::StaticArkTS;
            fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
            m.functions.push(fd);
            m.classes[holder_cid.index()].methods.push(fid);
            let bid = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(erek_ir::function::Block::default());
            m.func_mut(fid).unwrap().blocks.push(bid);
            fid
        };

        // 4-hop `CallStatic` chain in forward `FuncId` order (`h0 -> h1 -> h2 -> h3 -> NewObject(ImplA)`)
        // so 2 provenance rounds leave `changed == true` (`!prov_converged`), whereas 8 rounds converge!
        let h0 = mk_static_fn(&mut m, "h0");
        let h1 = mk_static_fn(&mut m, "h1");
        let h2 = mk_static_fn(&mut m, "h2");
        let h3 = mk_static_fn(&mut m, "h3");
        let driver = mk_static_fn(&mut m, "driver");

        for (caller, callee) in [(h0, h1), (h1, h2), (h2, h3)] {
            let bb = entry_of(&m, caller);
            let r = emit(
                &mut m,
                bb,
                Op::CallStatic {
                    callee,
                    args: Box::new([]),
                },
            );
            m.values[r.index()].ty = Ty::Static(StaticTy::Reference(isvc_cid));
            emit_void(&mut m, bb, Op::Return { value: Some(r) });
        }
        {
            let bb = entry_of(&m, h3);
            let inst_v = emit(&mut m, bb, Op::NewObject { class: impl_cid });
            m.values[inst_v.index()].ty = Ty::Static(StaticTy::Reference(impl_cid));
            emit_void(
                &mut m,
                bb,
                Op::Return {
                    value: Some(inst_v),
                },
            );
        }

        let b_drv = entry_of(&m, driver);
        let holder_v = emit(&mut m, b_drv, Op::NewObject { class: holder_cid });
        m.values[holder_v.index()].ty = Ty::Static(StaticTy::Reference(holder_cid));
        let svc_v = emit(
            &mut m,
            b_drv,
            Op::CallStatic {
                callee: h0,
                args: Box::new([]),
            },
        );
        m.values[svc_v.index()].ty = Ty::Static(StaticTy::Reference(isvc_cid));
        emit_void(
            &mut m,
            b_drv,
            Op::StoreField {
                obj: holder_v,
                class: holder_cid,
                field: FieldId::new(0),
                val: svc_v,
            },
        );
        emit_void(
            &mut m,
            b_drv,
            Op::StoreStaticField {
                class: holder_cid,
                field: FieldId::new(1),
                val: svc_v,
            },
        );
        let ld_inst = emit(
            &mut m,
            b_drv,
            Op::LoadField {
                obj: holder_v,
                class: holder_cid,
                field: FieldId::new(0),
            },
        );
        m.values[ld_inst.index()].ty = Ty::Static(StaticTy::Reference(isvc_cid));
        let ld_stat = emit(
            &mut m,
            b_drv,
            Op::LoadStaticField {
                class: holder_cid,
                field: FieldId::new(1),
            },
        );
        m.values[ld_stat.index()].ty = Ty::Static(StaticTy::Reference(isvc_cid));
        emit_void(&mut m, b_drv, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let lex_env = crate::dataflow::lex_env::StaticLexEnvIndex::build(&m, &links);
        let reactive =
            ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(&m, &links, &lex_env);

        // 1. Forced non-convergence (`prov_rounds = 2`): conservative floor must clear
        //    all `func_returns_complete` flags and mark both fields unsealed!
        let unconverged =
            ClassHierarchyIndex::build_with_reactive_and_prov_rounds(&m, &links, &reactive, 2);
        assert!(!unconverged.prov_converged);
        assert!(unconverged.func_returns_complete.iter().all(|&c| !c));
        assert!(unconverged.unsealed_instance_field_names.contains(&svc_sym));
        assert!(
            unconverged
                .unsealed_static_class_fields
                .contains(&(holder_desc, g_svc_sym))
        );
        assert_eq!(
            unconverged.trace_closed_static_receivers(driver, ld_inst, true),
            None
        );
        assert_eq!(
            unconverged.trace_closed_static_receivers(driver, ld_stat, true),
            None
        );

        // 2. Default `PROV_ROUNDS` (`8`): converges completely and seals both fields!
        let converged = ClassHierarchyIndex::build_with_reactive(&m, &links, &reactive);
        assert!(converged.prov_converged);
        for f in [h0, h1, h2, h3] {
            assert!(converged.func_returns_complete[f.index()]);
        }
        assert!(converged.unsealed_instance_field_names.is_empty());
        assert!(converged.unsealed_static_class_fields.is_empty());
        assert_eq!(
            converged.trace_closed_static_receivers(driver, ld_inst, true),
            Some(BTreeSet::from([impl_cid]))
        );
        assert_eq!(
            converged.trace_closed_static_receivers(driver, ld_stat, true),
            Some(BTreeSet::from([impl_cid]))
        );
    }
}
