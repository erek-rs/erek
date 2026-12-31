//! Engine-neutral whole-module static constant-string carrier and pure-primitive
//! value analysis (`Constants.KEY`, TypeScript `export enum` IIFEs,
//! `#static_initializer`, cross-record `LoadModuleVar`, `GetModuleNamespace`,
//! `DynamicImport`, and `GetLexVar`) with zero platform or framework coupling.

mod init_cfg;
mod ns_imports;

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use erek_ir::collections::{DetHashMap, DetHashSet, DetKey, Worklist};
use erek_ir::query::resolve_const_prop_key;
use erek_ir::{
    BlockId, CallKind, ClassId, ConstId, ConstView, FuncId, InstId, LexEnvKind, Module, Op, Sym,
    Ty, ValueDef, ValueId,
};

use crate::dataflow::callable::const_string_sym;
use crate::dataflow::heap::peel_movs;
use crate::dataflow::lex_env::StaticLexEnvIndex;
use crate::frame::frame_slots_of;
use crate::module_link::{ModuleLinkTable, ModuleSlotRef};

use self::init_cfg::{
    ClosedIifeDiscovery, InitCfgInfo, compute_non_cyclic_esm_classes, discover_closed_iifes,
};
use self::ns_imports::NsImportIndex;

pub(super) const MAX_MAY_CARRIER_SITES: usize = 4;

/// Default maximum worklist pops per monotone phase in [`ConstStringAnalysis`],
/// generous enough for multi-million-instruction bundles while guaranteeing
/// bounded termination before engaging the conservative `!converged` floor.
const DEFAULT_MAX_CONST_STR_STEPS: usize = 16_000_000;

/// Linear-scan reader adjacency collector (`O(1)` consecutive-dedup `push`
/// followed by a single `finalize` pass sorting & deduplicating buckets with
/// `len > 1` in `O(N log d)` worst-case / `O(N)` ascending time).
struct SlotReaders<K> {
    map: DetHashMap<K, Vec<u32>>,
}

impl<K: DetKey> Default for SlotReaders<K> {
    #[inline]
    fn default() -> Self {
        Self {
            map: DetHashMap::default(),
        }
    }
}

impl<K: DetKey + Eq + std::hash::Hash> SlotReaders<K> {
    #[inline]
    fn push(&mut self, key: K, reader: u32) {
        let list = self.map.entry(key).or_default();
        if list.last() != Some(&reader) {
            list.push(reader);
        }
    }

    fn finalize(&mut self) {
        for list in self.map.values_mut() {
            if list.len() > 1 {
                list.sort_unstable();
                list.dedup();
            }
        }
    }

    #[inline]
    fn get(&self, key: &K) -> Option<&[u32]> {
        self.map.get(key).map(Vec::as_slice)
    }
}

/// Class-member placement (`Instance` prototype vs. `Static` constructor) for [`AccessorKey`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Placement {
    /// Prototype / instance member (`is_static == false`).
    Instance,
    /// Constructor / static member (`is_static == true`).
    Static,
}

impl Placement {
    /// Return `true` when `self` is [`Self::Static`].
    #[must_use]
    #[inline]
    pub const fn is_static(self) -> bool {
        matches!(self, Self::Static)
    }

    /// Construct [`Placement`] from a boolean `is_static` flag.
    #[must_use]
    #[inline]
    pub const fn from_is_static(is_static: bool) -> Self {
        if is_static {
            Self::Static
        } else {
            Self::Instance
        }
    }
}

/// Static class accessor lookup key `(class_site, placement, prop)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AccessorKey {
    /// Defining `Op::DefineClass` / `Op::DefineSendableClass` site.
    pub class_site: InstId,
    /// Instance vs. static placement.
    pub placement: Placement,
    /// Property name symbol.
    pub prop: Sym,
}

impl DetKey for AccessorKey {}

/// Static class accessor pair `(getter, setter)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct AccessorPair {
    /// Optional getter function body.
    pub getter: Option<FuncId>,
    /// Optional setter function body.
    pub setter: Option<FuncId>,
}

type PropInitSitesMap = HashMap<(InstId, Sym), Vec<(FuncId, BlockId, u32)>>;

/// Whether `v` (peeled across `Mov` chains) resolves to `undefined`, `null`, or `hole`.
#[must_use]
pub fn is_nullish_val(module: &Module, v: ValueId) -> bool {
    let pv = peel_movs(module, v);
    let cid = match module.value(pv).map(|val| val.def) {
        Some(ValueDef::Const(c)) => Some(c),
        Some(ValueDef::Inst(iid)) => match module.inst(iid).map(|i| &i.op) {
            Some(Op::LoadConst(c)) => Some(*c),
            Some(Op::EtsNullValue) => return true,
            _ => None,
        },
        _ => None,
    };
    cid.is_some_and(|c| {
        matches!(
            module.consts.get(c),
            Some(ConstView::Undefined | ConstView::Null | ConstView::Hole)
        )
    })
}

/// Peel `Op::Mov`, `Op::CheckCast`, and defensive TDZ `Op::ThrowUndefinedIfHole*`
/// guards in `O(1)` space via [`erek_ir::query::peel_value`].
///
/// Note: unlike [`erek_ir::query::peel_movs_and_hole_checks`] (which peels
/// [`erek_ir::query::CarrierPolicy::HOLE_GUARDS`] only), this analysis helper
/// peels `CarrierPolicy::CHECK_CAST | CarrierPolicy::HOLE_GUARDS` so static
/// reference casts on constant-string carriers are also transparent.
#[must_use]
#[inline]
pub fn peel_movs_and_hole_checks(module: &Module, cur: ValueId) -> ValueId {
    use erek_ir::query::CarrierPolicy;
    erek_ir::query::peel_value(
        module,
        cur,
        CarrierPolicy::HOLE_GUARDS | CarrierPolicy::CHECK_CAST,
    )
}

/// Factored unknown-constructor prototype override sets across escaped class sites
/// (`O(|C| + |W|)` storage instead of `O(|C| × |W|)` `(class_site, prop)` pairs).
#[derive(Clone, Debug, Default)]
pub(crate) struct EscapedUnknownProtoOverrides {
    pub(crate) escaped_cls_sites: HashSet<InstId>,
    pub(crate) escaped_unknown_proto_syms: HashSet<Sym>,
    pub(crate) escaped_unknown_proto_opaque: bool,
}

impl EscapedUnknownProtoOverrides {
    pub(crate) fn approx_heap_bytes(&self) -> u64 {
        let cls_slot = (std::mem::size_of::<InstId>() + 1) as u64;
        let sym_slot = (std::mem::size_of::<Sym>() + 1) as u64;
        (std::mem::size_of::<Self>() as u64)
            .saturating_add((self.escaped_cls_sites.capacity() as u64).saturating_mul(cls_slot))
            .saturating_add(
                (self.escaped_unknown_proto_syms.capacity() as u64).saturating_mul(sym_slot),
            )
    }
}

const SMALL_FUNC_SPILL_HASH_THRESHOLD: usize = 16;

/// Compact stack-inline deduplicated [`FuncId`] list storing up to `2` functions
/// inline (`0` heap allocations for `0`–`2` entries), spilling to a `Vec` at `3`
/// entries, and lazily indexing a [`DetHashSet`] at `16` entries so large
/// same-key multi-accessor lists deduplicate in `O(1)` amortized time per insert.
#[derive(Clone, Debug)]
pub(crate) struct SmallFuncVec {
    inline: [FuncId; 2],
    len: u8,
    spilled: Vec<FuncId>,
    seen: Option<Box<DetHashSet<FuncId>>>,
}

impl Default for SmallFuncVec {
    #[inline]
    fn default() -> Self {
        Self {
            inline: [FuncId::new(0); 2],
            len: 0,
            spilled: Vec::new(),
            seen: None,
        }
    }
}

impl PartialEq for SmallFuncVec {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for SmallFuncVec {}

impl SmallFuncVec {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[FuncId] {
        if self.len == u8::MAX {
            self.spilled.as_slice()
        } else {
            &self.inline[..usize::from(self.len)]
        }
    }

    pub(crate) fn push_unique(&mut self, func: FuncId) {
        match self.len {
            0 => {
                self.inline[0] = func;
                self.len = 1;
            }
            1 => {
                if self.inline[0] != func {
                    self.inline[1] = func;
                    self.len = 2;
                }
            }
            2 => {
                if self.inline[0] != func && self.inline[1] != func {
                    self.spilled = vec![self.inline[0], self.inline[1], func];
                    self.len = u8::MAX;
                }
            }
            _ => {
                if let Some(set) = &mut self.seen {
                    if set.insert(func) {
                        self.spilled.push(func);
                    }
                    return;
                }
                if self.spilled.contains(&func) {
                    return;
                }
                if self.spilled.len() >= SMALL_FUNC_SPILL_HASH_THRESHOLD {
                    let mut set = DetHashSet::default();
                    set.reserve(self.spilled.len() + 1);
                    for &prev in &self.spilled {
                        set.insert(prev);
                    }
                    set.insert(func);
                    self.seen = Some(Box::new(set));
                }
                self.spilled.push(func);
            }
        }
    }

    #[inline]
    pub(crate) fn spilled_heap_bytes(&self) -> u64 {
        let vec_bytes =
            (self.spilled.capacity() as u64).saturating_mul(std::mem::size_of::<FuncId>() as u64);
        let set_bytes = match &self.seen {
            Some(set) => (std::mem::size_of::<DetHashSet<FuncId>>() as u64).saturating_add(
                (set.capacity() as u64).saturating_mul((std::mem::size_of::<FuncId>() + 1) as u64),
            ),
            None => 0,
        };
        vec_bytes.saturating_add(set_bytes)
    }
}

/// Deduplicated non-bridge getter and setter lists for a single [`AccessorKey`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct MultiAccessorPair {
    pub(crate) getters: SmallFuncVec,
    pub(crate) setters: SmallFuncVec,
}

/// Deduplicated getter and setter lists shared across multiple [`AccessorKey`]s
/// in `O(W + C)` without materializing `W * C` pairs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct SharedAccessorGroup {
    pub(crate) getters: Arc<[FuncId]>,
    pub(crate) setters: Arc<[FuncId]>,
}

/// Whole-module constant-string carrier resolution table (`ValueId -> Sym`).
#[derive(Clone, Debug, Default)]
pub struct ConstStringAnalysis {
    const_str_vals: HashMap<ValueId, Sym>,
    pub(crate) escaped_proto_overrides: Option<Box<EscapedUnknownProtoOverrides>>,
    pub(crate) may_own_non_bridge_inst_members: HashSet<(InstId, Sym)>,
    pub(crate) uncertain_view_sdk_calls: HashSet<InstId>,
    pub(crate) multi_accessor_lookup: DetHashMap<AccessorKey, MultiAccessorPair>,
    pub(crate) shared_accessor_groups: Vec<SharedAccessorGroup>,
    pub(crate) shared_accessor_keys_ordered: Vec<AccessorKey>,
    pub(crate) shared_accessor_classes_ordered: Vec<InstId>,
    pub(crate) shared_accessor_key_groups: DetHashMap<AccessorKey, Vec<u32>>,
    pub(crate) shared_accessor_class_groups: DetHashMap<InstId, Vec<u32>>,
    pub(crate) shared_accessor_inst_props_by_class: DetHashMap<InstId, Vec<Sym>>,
    pub(crate) shared_accessor_static_props_by_class: DetHashMap<InstId, Vec<Sym>>,
}

impl ConstStringAnalysis {
    /// Wrap a precomputed `ValueId -> Sym` constant-string map.
    #[must_use]
    pub fn from_map(const_str_vals: HashMap<ValueId, Sym>) -> Self {
        Self {
            const_str_vals,
            escaped_proto_overrides: None,
            may_own_non_bridge_inst_members: HashSet::new(),
            uncertain_view_sdk_calls: HashSet::new(),
            multi_accessor_lookup: DetHashMap::default(),
            shared_accessor_groups: Vec::new(),
            shared_accessor_keys_ordered: Vec::new(),
            shared_accessor_classes_ordered: Vec::new(),
            shared_accessor_key_groups: DetHashMap::default(),
            shared_accessor_class_groups: DetHashMap::default(),
            shared_accessor_inst_props_by_class: DetHashMap::default(),
            shared_accessor_static_props_by_class: DetHashMap::default(),
        }
    }

    pub(crate) fn record_shared_key_group(&mut self, key: AccessorKey, gid: u32) {
        let key_gids = match self.shared_accessor_key_groups.get_mut(&key) {
            Some(existing) => existing,
            None => {
                self.shared_accessor_keys_ordered.push(key);
                let props = if key.placement.is_static() {
                    self.shared_accessor_static_props_by_class
                        .entry(key.class_site)
                        .or_default()
                } else {
                    self.shared_accessor_inst_props_by_class
                        .entry(key.class_site)
                        .or_default()
                };
                props.push(key.prop);
                self.shared_accessor_key_groups.entry(key).or_default()
            }
        };
        if !key_gids.contains(&gid) {
            key_gids.push(gid);
        }

        let cls_gids = match self.shared_accessor_class_groups.get_mut(&key.class_site) {
            Some(existing) => existing,
            None => {
                self.shared_accessor_classes_ordered.push(key.class_site);
                self.shared_accessor_class_groups
                    .entry(key.class_site)
                    .or_default()
            }
        };
        if !cls_gids.contains(&gid) {
            cls_gids.push(gid);
        }
    }

    /// Borrow the underlying `ValueId -> Sym` map of proven constant-string values.
    #[must_use]
    #[inline]
    pub fn map(&self) -> &HashMap<ValueId, Sym> {
        &self.const_str_vals
    }

    /// Merge non-conflicting proven constant-string entries from `other` into `self`.
    pub(crate) fn extend_from(&mut self, other: Self) {
        for (k, v) in other.const_str_vals {
            self.const_str_vals.entry(k).or_insert(v);
        }
        self.may_own_non_bridge_inst_members
            .extend(other.may_own_non_bridge_inst_members);
        self.uncertain_view_sdk_calls
            .extend(other.uncertain_view_sdk_calls);
        for (k, pair) in other.multi_accessor_lookup {
            let dst = self.multi_accessor_lookup.entry(k).or_default();
            for &g in pair.getters.as_slice() {
                dst.getters.push_unique(g);
            }
            for &s in pair.setters.as_slice() {
                dst.setters.push_unique(s);
            }
        }
        if !other.shared_accessor_groups.is_empty()
            && let Ok(base) = u32::try_from(self.shared_accessor_groups.len())
        {
            for grp in other.shared_accessor_groups {
                if u32::try_from(self.shared_accessor_groups.len()).is_err() {
                    break;
                }
                self.shared_accessor_groups.push(grp);
            }
            let total_groups = self.shared_accessor_groups.len();
            for key in other.shared_accessor_keys_ordered {
                if let Some(gids) = other.shared_accessor_key_groups.get(&key) {
                    for &gid in gids {
                        let Some(rebased) = base.checked_add(gid) else {
                            break;
                        };
                        if (rebased as usize) >= total_groups {
                            break;
                        }
                        self.record_shared_key_group(key, rebased);
                    }
                }
            }
        }
        if let Some(other_ov) = other.escaped_proto_overrides
            && !other_ov.escaped_cls_sites.is_empty()
        {
            match &mut self.escaped_proto_overrides {
                Some(cur_ov) if !cur_ov.escaped_cls_sites.is_empty() => {
                    cur_ov.escaped_cls_sites.extend(other_ov.escaped_cls_sites);
                    cur_ov
                        .escaped_unknown_proto_syms
                        .extend(other_ov.escaped_unknown_proto_syms);
                    cur_ov.escaped_unknown_proto_opaque |= other_ov.escaped_unknown_proto_opaque;
                }
                slot => {
                    *slot = Some(other_ov);
                }
            }
        }
    }

    /// Build the whole-module constant-string carrier table using standard
    /// ECMAScript class inheritance and accessor tables.
    #[must_use]
    pub fn build(module: &Module, links: &ModuleLinkTable) -> Self {
        let lex_env = StaticLexEnvIndex::build(module, links);
        let es_model =
            crate::callgraph::ReactiveModelIndex::from_es_accessors_only(module, links, &lex_env);
        Self::build_with_lex_env(
            module,
            links,
            &lex_env,
            &es_model.class_super_site,
            &es_model.accessor_lookup,
            &HashSet::new(),
        )
    }

    /// Build the whole-module constant-string carrier table reusing an existing
    /// [`StaticLexEnvIndex`], class inheritance map, accessor lookup table, and
    /// identity class-decorator call set.
    #[must_use]
    pub fn build_with_lex_env(
        module: &Module,
        links: &ModuleLinkTable,
        lex_env: &StaticLexEnvIndex,
        class_super_site: &HashMap<InstId, InstId>,
        accessor_lookup: &HashMap<AccessorKey, AccessorPair>,
        decorator_passthrough_calls: &HashSet<InstId>,
    ) -> Self {
        build_const_string_carriers(
            module,
            links,
            lex_env,
            class_super_site,
            accessor_lookup,
            decorator_passthrough_calls,
            DEFAULT_MAX_CONST_STR_STEPS,
        )
    }

    /// Resolve `k` to an interned constant string [`Sym`], checking whole-module
    /// constant-string carriers and `Mov` / TDZ hole-check guards before falling
    /// back to local `Const::String` / `LoadConst`.
    #[must_use]
    #[inline]
    pub fn const_string_sym(&self, module: &Module, k: ValueId) -> Option<Sym> {
        if let Some(&sym) = self.const_str_vals.get(&k) {
            return Some(sym);
        }
        let peeled = peel_movs_and_hole_checks(module, k);
        self.const_str_vals
            .get(&peeled)
            .copied()
            .or_else(|| const_string_sym(module, k))
            .or_else(|| const_string_sym(module, peeled))
    }

    /// Approximate heap memory retained by this constant-string table in bytes
    /// (`0` when empty; 32/64-bit safe saturating estimate).
    #[must_use]
    pub fn approx_heap_bytes(&self) -> u64 {
        let slot = (std::mem::size_of::<(ValueId, Sym)>() + 1) as u64;
        let may_own_slot = (std::mem::size_of::<(InstId, Sym)>() + 1) as u64;
        let unc_call_slot = (std::mem::size_of::<InstId>() + 1) as u64;
        let multi_acc_slot = (std::mem::size_of::<(AccessorKey, MultiAccessorPair)>() + 1) as u64;
        let mut base = (self.const_str_vals.capacity() as u64)
            .saturating_mul(slot)
            .saturating_add(
                (self.may_own_non_bridge_inst_members.capacity() as u64)
                    .saturating_mul(may_own_slot),
            )
            .saturating_add(
                (self.uncertain_view_sdk_calls.capacity() as u64).saturating_mul(unc_call_slot),
            )
            .saturating_add(
                (self.multi_accessor_lookup.capacity() as u64).saturating_mul(multi_acc_slot),
            );
        for pair in self.multi_accessor_lookup.values() {
            base = base
                .saturating_add(pair.getters.spilled_heap_bytes())
                .saturating_add(pair.setters.spilled_heap_bytes());
        }
        let shared_grp_elem = std::mem::size_of::<SharedAccessorGroup>() as u64;
        let shared_key_elem = std::mem::size_of::<AccessorKey>() as u64;
        let shared_cls_elem = std::mem::size_of::<InstId>() as u64;
        let shared_key_map_slot = (std::mem::size_of::<(AccessorKey, Vec<u32>)>() + 1) as u64;
        let shared_cls_map_slot = (std::mem::size_of::<(InstId, Vec<u32>)>() + 1) as u64;
        let shared_props_map_slot = (std::mem::size_of::<(InstId, Vec<Sym>)>() + 1) as u64;
        let u32_bytes = std::mem::size_of::<u32>() as u64;
        let sym_bytes = std::mem::size_of::<Sym>() as u64;
        let func_bytes = std::mem::size_of::<FuncId>() as u64;
        base = base
            .saturating_add(
                (self.shared_accessor_groups.capacity() as u64).saturating_mul(shared_grp_elem),
            )
            .saturating_add(
                (self.shared_accessor_keys_ordered.capacity() as u64)
                    .saturating_mul(shared_key_elem),
            )
            .saturating_add(
                (self.shared_accessor_classes_ordered.capacity() as u64)
                    .saturating_mul(shared_cls_elem),
            )
            .saturating_add(
                (self.shared_accessor_key_groups.capacity() as u64)
                    .saturating_mul(shared_key_map_slot),
            )
            .saturating_add(
                (self.shared_accessor_class_groups.capacity() as u64)
                    .saturating_mul(shared_cls_map_slot),
            )
            .saturating_add(
                (self.shared_accessor_inst_props_by_class.capacity() as u64)
                    .saturating_mul(shared_props_map_slot),
            )
            .saturating_add(
                (self.shared_accessor_static_props_by_class.capacity() as u64)
                    .saturating_mul(shared_props_map_slot),
            );
        for grp in &self.shared_accessor_groups {
            base = base
                .saturating_add((grp.getters.len() as u64).saturating_mul(func_bytes))
                .saturating_add((grp.setters.len() as u64).saturating_mul(func_bytes));
        }
        for key in &self.shared_accessor_keys_ordered {
            if let Some(v) = self.shared_accessor_key_groups.get(key) {
                base = base.saturating_add((v.capacity() as u64).saturating_mul(u32_bytes));
            }
        }
        for cls_site in &self.shared_accessor_classes_ordered {
            if let Some(v) = self.shared_accessor_class_groups.get(cls_site) {
                base = base.saturating_add((v.capacity() as u64).saturating_mul(u32_bytes));
            }
            if let Some(v) = self.shared_accessor_inst_props_by_class.get(cls_site) {
                base = base.saturating_add((v.capacity() as u64).saturating_mul(sym_bytes));
            }
            if let Some(v) = self.shared_accessor_static_props_by_class.get(cls_site) {
                base = base.saturating_add((v.capacity() as u64).saturating_mul(sym_bytes));
            }
        }
        match &self.escaped_proto_overrides {
            Some(ov) => base.saturating_add(ov.approx_heap_bytes()),
            None => base,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ValLat<T: Copy + Eq> {
    Unvisited,
    Const(T),
    Poisoned,
}

impl<T: Copy + Eq> ValLat<T> {
    #[inline]
    pub(super) fn join(&mut self, incoming: Self) -> bool {
        let next = match (*self, incoming) {
            (Self::Poisoned, _) | (_, Self::Poisoned) => Self::Poisoned,
            (Self::Unvisited, x) => x,
            (x, Self::Unvisited) => x,
            (Self::Const(a), Self::Const(b)) => {
                if a == b {
                    Self::Const(a)
                } else {
                    Self::Poisoned
                }
            }
        };
        if *self != next {
            *self = next;
            true
        } else {
            false
        }
    }
}

fn is_pure_primitive_const(module: &Module, cid: ConstId) -> bool {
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

fn is_definitely_numeric_const(module: &Module, val: ValueId) -> bool {
    let pv = peel_movs(module, val);
    let cid = match module.value(pv).map(|v| v.def) {
        Some(ValueDef::Const(c)) => Some(c),
        Some(ValueDef::Inst(iid)) => match module.inst(iid).map(|i| &i.op) {
            Some(Op::LoadConst(c)) => Some(*c),
            _ => None,
        },
        _ => None,
    };
    cid.is_some_and(|c| {
        matches!(
            module.consts.get(c),
            Some(
                ConstView::Int32(_)
                    | ConstView::Float32(_)
                    | ConstView::Number(_)
                    | ConstView::Int64(_)
                    | ConstView::UInt64(_)
            )
        )
    })
}

fn is_numeric_prop_sym(module: &Module, sym: Sym) -> bool {
    let Some(s) = module.sym.resolve(sym) else {
        return false;
    };
    if matches!(s, "NaN" | "Infinity" | "-Infinity") {
        return true;
    }
    matches!(s.as_bytes(), [b'0'..=b'9', ..] | [b'-', b'0'..=b'9', ..])
}

/// Whether every definition reaching `val` across `Mov` and `Phi` is provably a
/// primitive scalar/string value (never a heap object or callable).
#[must_use]
pub fn is_definitely_pure_primitive_val(module: &Module, val: ValueId) -> bool {
    let mut stack = vec![val];
    let mut visited = HashSet::new();
    let mut saw_leaf = false;
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        let Some(v) = module.value(cur) else {
            return false;
        };
        if matches!(v.ty, Ty::DynPrim(_)) {
            saw_leaf = true;
            continue;
        }
        match v.def {
            ValueDef::Const(cid) => {
                if is_pure_primitive_const(module, cid) {
                    saw_leaf = true;
                } else {
                    return false;
                }
            }
            ValueDef::Param(_) | ValueDef::ExceptionParam(_) => return false,
            ValueDef::Inst(iid) => {
                let Some(inst) = module.inst(iid) else {
                    return false;
                };
                match &inst.op {
                    Op::Mov { src } => stack.push(*src),
                    Op::Phi { entries } => {
                        if entries.is_empty() {
                            return false;
                        }
                        for entry in entries {
                            if entry.value != cur {
                                stack.push(entry.value);
                            }
                        }
                    }
                    Op::LoadConst(cid) => {
                        if is_pure_primitive_const(module, *cid) {
                            saw_leaf = true;
                        } else {
                            return false;
                        }
                    }
                    Op::BinaryOp { .. }
                    | Op::UnaryOp { .. }
                    | Op::Compare { .. }
                    | Op::DeleteProp { .. }
                    | Op::TestProp { .. }
                    | Op::TestPrivate { .. }
                    | Op::NextPropName { .. }
                    | Op::GetResumeMode { .. } => {
                        saw_leaf = true;
                    }
                    _ => return false,
                }
            }
        }
    }
    saw_leaf
}

fn lex_kind_tag(kind: LexEnvKind) -> u8 {
    match kind {
        LexEnvKind::Plain => 0,
        LexEnvKind::Sendable => 1,
        LexEnvKind::Patch => 2,
    }
}

fn extract_class_static_methods(module: &Module, op: &Op) -> Vec<(Sym, FuncId, bool)> {
    let mut out = Vec::new();
    op.for_each_class_method(module, |m| {
        if m.is_static
            && let Some(sym) = m
                .key_sym
                .or_else(|| resolve_const_prop_key(module, m.key).as_sym())
        {
            out.push((sym, m.func, m.is_accessor()));
        }
    });
    out
}

/// Build a whole-module sound constant-string table (`ValueId -> Sym`) resolving
/// direct string constants, `Mov` / `ThrowUndefinedIfHole*` / `Phi`, unmutated
/// `LexEnv` slots, unmutated `ModuleVar` exports/imports, and unmutated constant
/// carrier properties (`Constants.SELECT_PARAMS`, `ObjectLiteral`, `export enum` IIFEs).
fn build_const_string_carriers(
    module: &Module,
    links: &ModuleLinkTable,
    lex_env: &StaticLexEnvIndex,
    class_super_site: &HashMap<InstId, InstId>,
    accessor_lookup: &HashMap<AccessorKey, AccessorPair>,
    decorator_passthrough_calls: &HashSet<InstId>,
    max_worklist_steps: usize,
) -> ConstStringAnalysis {
    let uses = erek_ir::usedef::ModuleUses::build(module);
    let has_named_main = module
        .functions
        .iter()
        .any(|fd| crate::module_link::is_singleton_init_func(module, fd));
    let single_fn_module = !has_named_main && module.functions.len() == 1;
    let non_cyclic_esm_classes = compute_non_cyclic_esm_classes(module, links);

    let ClosedIifeDiscovery {
        calls_of: closed_iife_calls,
        fn_wrappers: closed_iife_wrappers,
        define_method_iife_carriers,
    } = discover_closed_iifes(module, &uses, decorator_passthrough_calls);
    let mut pure_non_ext_calls = decorator_passthrough_calls.clone();
    let mut iife_cfgs: HashMap<FuncId, InitCfgInfo> = HashMap::new();
    for (&iife_fid, call_iids) in &closed_iife_calls {
        if let Some(ifd) = module.func(iife_fid)
            && let Some(icfg) = InitCfgInfo::build(module, &ifd.blocks, decorator_passthrough_calls)
        {
            if !icfg.has_any_call {
                for &ciid in call_iids {
                    pure_non_ext_calls.insert(ciid);
                }
            }
            iife_cfgs.insert(iife_fid, icfg);
        }
    }

    // 1. Pre-index block/init positions, normal-exit post-dominator CFGs for
    //    `func_main_0` / `<cctor>`, TDZ guards, lex/module init status, and
    //    static methods on `DefineClass` sites.
    let mut init_cfgs: HashMap<FuncId, InitCfgInfo> = iife_cfgs;
    let mut init_func_ids: Vec<FuncId> = Vec::new();
    let mut inst_pos: Vec<Option<(FuncId, BlockId, u32, bool)>> = vec![None; module.insts.len()];
    let mut tdz_guarded: HashSet<ValueId> = HashSet::new();
    let mut unmapped_lex_puts: HashSet<(ClassId, u8, u16)> = HashSet::new();
    let mut init_lex_slots: HashSet<(u32, u16)> = HashSet::new();
    let mut same_block_lex_init: HashSet<InstId> = HashSet::new();
    let mut init_mod_slots: HashSet<ModuleSlotRef> = HashSet::new();
    let mut mod_store_sites: HashMap<ModuleSlotRef, Vec<(FuncId, BlockId, u32)>> = HashMap::new();
    let mut has_lex_put: HashSet<(u32, u16)> = HashSet::new();
    let mut has_mod_store: HashSet<ModuleSlotRef> = HashSet::new();
    let mut lex_readers_by_slot: HashMap<(u32, u16), Vec<FuncId>> = HashMap::new();
    let mut init_fn_pub_or_closure_insts: HashMap<FuncId, Vec<(BlockId, u32)>> = HashMap::new();
    let mut init_fn_ext_pubs: HashMap<FuncId, Vec<(BlockId, u32)>> = HashMap::new();

    let mut init_calls_before: HashMap<InstId, u32> = HashMap::new();
    let mut carrier_sites: HashSet<InstId> = HashSet::new();
    let mut subclassed_sites: HashSet<InstId> = HashSet::new();
    let mut static_methods_of_cls: HashMap<(InstId, Sym), Vec<FuncId>> = HashMap::new();
    let mut poisoned_carrier_props: HashSet<(InstId, Sym)> = HashSet::new();
    let mut non_exclusive_static_funcs: HashSet<FuncId> = HashSet::new();

    for &AccessorKey {
        class_site: cls_site,
        placement,
        prop,
    } in accessor_lookup.keys()
    {
        if placement.is_static() {
            poisoned_carrier_props.insert((cls_site, prop));
        }
    }

    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.is_external || fd.blocks.is_empty() {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        let is_init_fn = single_fn_module || crate::module_link::is_singleton_init_func(module, fd);
        if is_init_fn && let Some(cfg) = InitCfgInfo::build(module, &fd.blocks, &pure_non_ext_calls)
        {
            init_cfgs.insert(fid, cfg);
            init_func_ids.push(fid);
        }
        let entry_bb = fd.blocks[0];
        let entry_uncond = module.block(entry_bb).is_some_and(|bb| bb.preds.is_empty());

        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            let in_uncond_entry = b == entry_bb && entry_uncond;
            let in_uncond_init_entry = is_init_fn && in_uncond_entry;
            let is_postdom_init_block = is_init_fn
                && init_cfgs
                    .get(&fid)
                    .is_some_and(|cfg| cfg.is_postdom_nonloop(b));
            let mut used_before_tdz: HashSet<ValueId> = HashSet::new();
            let mut seen_closure_or_call = false;
            let mut call_counter = 0u32;
            let mut block_lex_puts: HashSet<(u32, u16)> = HashSet::new();

            for (ord, &iid) in bb.insts.iter().enumerate() {
                let ord_u32 = ord as u32;
                if let Some(slot) = inst_pos.get_mut(iid.index()) {
                    *slot = Some((fid, b, ord_u32, in_uncond_init_entry));
                }
                if in_uncond_init_entry {
                    init_calls_before.insert(iid, call_counter);
                }
                let Some(inst) = module.inst(iid) else {
                    continue;
                };

                // TDZ check tracking within `bb`.
                match &inst.op {
                    Op::ThrowUndefinedIfHole { value, .. }
                    | Op::ThrowUndefinedIfHoleWithName { value, .. } => {
                        let root = peel_movs(module, *value);
                        if !used_before_tdz.contains(&root) {
                            tdz_guarded.insert(root);
                            tdz_guarded.insert(*value);
                        }
                        if let Some(r) = inst.result {
                            tdz_guarded.insert(r);
                        }
                    }
                    Op::Mov { src } => {
                        if tdz_guarded.contains(src)
                            && let Some(r) = inst.result
                        {
                            tdz_guarded.insert(r);
                        }
                    }
                    _ => {
                        inst.op.for_each_operand(|ov| {
                            used_before_tdz.insert(ov);
                            used_before_tdz.insert(peel_movs(module, ov));
                        });
                    }
                }

                let mut is_pub_or_closure_in_init = false;
                match &inst.op {
                    Op::AllocObject { .. } => {
                        carrier_sites.insert(iid);
                    }
                    Op::DefineClass(_) | Op::DefineSendableClass(_) => {
                        carrier_sites.insert(iid);
                        if let Some(&sup_cs) = class_super_site.get(&iid) {
                            subclassed_sites.insert(sup_cs);
                        }
                        for (msym, mfid, is_acc) in extract_class_static_methods(module, &inst.op) {
                            poisoned_carrier_props.insert((iid, msym));
                            if is_acc {
                                non_exclusive_static_funcs.insert(mfid);
                            } else {
                                let list = static_methods_of_cls.entry((iid, msym)).or_default();
                                if !list.contains(&mfid) {
                                    list.push(mfid);
                                }
                            }
                        }
                    }
                    Op::NewLexEnv { .. } | Op::NewLexEnvWithName { .. } => {
                        seen_closure_or_call = false;
                    }
                    Op::DefineFunc { body, .. } => {
                        non_exclusive_static_funcs.insert(*body);
                        if !closed_iife_calls.contains_key(body) {
                            seen_closure_or_call = true;
                            is_pub_or_closure_in_init = true;
                        }
                    }
                    Op::LoadConst(cid) => {
                        if let Some(ConstView::MethodRef { func: mfid, .. }) =
                            module.consts.get(*cid)
                        {
                            non_exclusive_static_funcs.insert(mfid);
                            if !closed_iife_calls.contains_key(&mfid) {
                                is_pub_or_closure_in_init = true;
                            }
                        }
                    }
                    Op::PutLexVar { slot, kind, .. } => {
                        let eids = lex_env.env_ids_at(iid);
                        if *kind == LexEnvKind::Patch || eids.is_empty() {
                            unmapped_lex_puts.insert((fd.class_id, lex_kind_tag(*kind), *slot));
                        } else {
                            for &eid in eids {
                                has_lex_put.insert((eid, *slot));
                                if (in_uncond_entry
                                    || is_postdom_init_block
                                    || !seen_closure_or_call)
                                    && eids.len() == 1
                                {
                                    init_lex_slots.insert((eid, *slot));
                                }
                            }
                            if let [eid] = eids {
                                block_lex_puts.insert((*eid, *slot));
                            }
                        }
                    }
                    Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                        let eids = lex_env.env_ids_at(iid);
                        for &eid in eids {
                            let readers = lex_readers_by_slot.entry((eid, *slot)).or_default();
                            if readers.last() != Some(&fid) {
                                readers.push(fid);
                            }
                        }
                        if let [eid] = eids
                            && block_lex_puts.contains(&(*eid, *slot))
                        {
                            same_block_lex_init.insert(iid);
                        }
                    }
                    Op::StoreModuleVar { index, .. } => {
                        is_pub_or_closure_in_init = true;
                        if is_init_fn {
                            init_fn_ext_pubs.entry(fid).or_default().push((b, ord_u32));
                        }
                        let sr = ModuleSlotRef {
                            class_id: fd.class_id,
                            slot: *index,
                        };
                        has_mod_store.insert(sr);
                        mod_store_sites
                            .entry(sr)
                            .or_default()
                            .push((fid, b, ord_u32));
                        let postdom_mod_ok = is_init_fn
                            && init_cfgs.get(&fid).is_some_and(|cfg| {
                                cfg.is_postdom_nonloop(b)
                                    && cfg.no_call_after(b, ord_u32)
                                    && (cfg.no_call_before(b, ord_u32)
                                        || non_cyclic_esm_classes.contains(&fd.class_id))
                            });
                        if (in_uncond_init_entry && call_counter == 0) || postdom_mod_ok {
                            init_mod_slots.insert(sr);
                        }
                    }
                    Op::StoreGlobal { .. }
                    | Op::StoreGlobalRecord { .. }
                    | Op::TryStoreGlobal { .. } => {
                        if is_init_fn {
                            init_fn_ext_pubs.entry(fid).or_default().push((b, ord_u32));
                        }
                    }
                    Op::Call { .. } if !pure_non_ext_calls.contains(&iid) => {
                        seen_closure_or_call = true;
                        call_counter += 1;
                    }
                    Op::RequireModule { .. } => {
                        seen_closure_or_call = true;
                        call_counter += 1;
                    }
                    _ => {}
                }

                inst.op.for_each_operand(|ov| {
                    if let Some(ValueDef::Const(cid)) = module.value(ov).map(|v| v.def)
                        && let Some(ConstView::MethodRef { func: mfid, .. }) =
                            module.consts.get(cid)
                    {
                        non_exclusive_static_funcs.insert(mfid);
                        if !closed_iife_calls.contains_key(&mfid) {
                            is_pub_or_closure_in_init = true;
                        }
                    }
                });
                if is_init_fn && is_pub_or_closure_in_init {
                    init_fn_pub_or_closure_insts
                        .entry(fid)
                        .or_default()
                        .push((b, ord_u32));
                }
            }
        }
    }
    for readers in lex_readers_by_slot.values_mut() {
        if readers.len() > 1 {
            readers.sort_unstable();
            readers.dedup();
        }
    }

    let ns_imports = NsImportIndex::build(module, &uses, links);
    let poisoned_mod_classes = &ns_imports.poisoned_mod_classes;

    let local_mod_load_dominated = |sr: ModuleSlotRef, load_iid: InstId| -> bool {
        let Some((ld_fn, ld_bb, ld_ord, _)) = inst_pos.get(load_iid.index()).copied().flatten()
        else {
            return false;
        };
        let Some(stores) = mod_store_sites.get(&sr) else {
            return false;
        };
        for &(st_fn, st_bb, st_ord) in stores {
            if st_fn == ld_fn {
                let dom_ok = if st_bb == ld_bb {
                    ld_ord > st_ord
                } else {
                    init_cfgs
                        .get(&st_fn)
                        .is_some_and(|cfg| cfg.strictly_dominates_block(st_bb, ld_bb))
                };
                if !dom_ok {
                    return false;
                }
            }
        }
        true
    };

    // 2. Propagate carrier sites (`val_carriers` may-sets + `must_carrier` lattice)
    //    if at least one `AllocObject` / `DefineClass` exists.
    //
    //    Soundness invariant: `must_carrier` ONLY governs which allocation site `cs`
    //    can be dereferenced at `Op::LoadProp` / `Op::LoadPropDyn` (`eval_carrier_prop_load`).
    //    Because `undefined.K` / `null.K` / `hole.K` unconditionally throws `TypeError` /
    //    `ReferenceError` in ECMAScript/ArkTS (`RequireObjectCoercible`), nullish constants
    //    have zero normal-execution object-carrier contribution (`ValLat::Unvisited`).
    let mut val_carriers: HashMap<ValueId, Vec<InstId>> = HashMap::new();
    let mut disqualified_carriers: HashSet<InstId> = HashSet::new();
    let mut must_carrier: Vec<ValLat<InstId>> = vec![ValLat::Poisoned; module.values.len()];

    if !carrier_sites.is_empty() {
        for (vi, mc_slot) in must_carrier.iter_mut().enumerate() {
            if is_nullish_val(module, ValueId::new(vi as u32)) {
                *mc_slot = ValLat::Unvisited;
            }
        }

        let mut carrier_flow_insts: Vec<(ClassId, InstId)> = Vec::new();
        let mut static_method_owners: HashMap<FuncId, Vec<InstId>> = HashMap::new();
        for (&(cls_site, _), mfids) in &static_methods_of_cls {
            for &mfid in mfids {
                let list = static_method_owners.entry(mfid).or_default();
                if !list.contains(&cls_site) {
                    list.push(cls_site);
                }
            }
        }
        for (&mfid, owners) in &static_method_owners {
            if let Some(mfd) = module.func(mfid)
                && let Some(slots) = frame_slots_of(module, mfid)
                && mfd.params.len() >= slots.implicit_count()
                && let Some(this_idx) = slots.this_index()
                && let Some(&this_vid) = mfd.params.get(this_idx)
            {
                if owners.len() <= MAX_MAY_CARRIER_SITES {
                    val_carriers.insert(this_vid, owners.clone());
                } else {
                    for &cs in owners {
                        disqualified_carriers.insert(cs);
                    }
                }
                if let [only_cs] = owners.as_slice()
                    && !subclassed_sites.contains(only_cs)
                    && !non_exclusive_static_funcs.contains(&mfid)
                {
                    must_carrier[this_vid.index()] = ValLat::Const(*only_cs);
                }
            }
        }

        let mut sorted_iifes: Vec<(FuncId, Vec<InstId>)> = closed_iife_calls
            .iter()
            .map(|(&f, cs)| (f, cs.clone()))
            .collect();
        sorted_iifes.sort_unstable_by_key(|&(f, _)| f);
        for &(iife_fid, ref call_iids) in &sorted_iifes {
            if let Some(ifd) = module.func(iife_fid)
                && let Some(slots) = frame_slots_of(module, iife_fid)
            {
                if let Some(this_idx) = slots.this_index()
                    && let Some(&tv) = ifd.params.get(this_idx)
                {
                    must_carrier[tv.index()] = ValLat::Unvisited;
                }
                for &pv in ifd.params.iter().skip(slots.implicit_count()) {
                    must_carrier[pv.index()] = ValLat::Unvisited;
                }
            }
            for &ciid in call_iids {
                if let Some(r) = module.inst(ciid).and_then(|i| i.result) {
                    must_carrier[r.index()] = ValLat::Unvisited;
                }
            }
        }

        for fd in &module.functions {
            if fd.is_external || fd.blocks.is_empty() {
                continue;
            }
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::AllocObject { .. }
                        | Op::DefineClass(_)
                        | Op::DefineSendableClass(_) => {
                            if let Some(r) = inst.result {
                                val_carriers.insert(r, vec![iid]);
                                must_carrier[r.index()] = ValLat::Const(iid);
                            }
                        }
                        Op::Mov { .. }
                        | Op::ThrowUndefinedIfHole { .. }
                        | Op::ThrowUndefinedIfHoleWithName { .. }
                        | Op::Phi { .. }
                        | Op::GetLexVar { .. }
                        | Op::LoadModuleVar { .. } => {
                            if let Some(r) = inst.result {
                                must_carrier[r.index()] = ValLat::Unvisited;
                                carrier_flow_insts.push((fd.class_id, iid));
                            }
                        }
                        Op::PutLexVar { .. } | Op::StoreModuleVar { .. } => {
                            carrier_flow_insts.push((fd.class_id, iid));
                        }
                        Op::LoadProp { object, .. } if ns_imports.has_ns_base(*object) => {
                            if let Some(r) = inst.result {
                                must_carrier[r.index()] = ValLat::Unvisited;
                                carrier_flow_insts.push((fd.class_id, iid));
                            }
                        }
                        Op::Call { .. } if decorator_passthrough_calls.contains(&iid) => {
                            if let Some(r) = inst.result {
                                must_carrier[r.index()] = ValLat::Unvisited;
                                carrier_flow_insts.push((fd.class_id, iid));
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        let push_may = |dst: &mut Vec<InstId>, cs: InstId, disq: &mut HashSet<InstId>| -> bool {
            if dst.contains(&cs) {
                return false;
            }
            if dst.len() >= MAX_MAY_CARRIER_SITES {
                disq.insert(cs);
                for &existing in dst.iter() {
                    disq.insert(existing);
                }
                return false;
            }
            dst.push(cs);
            true
        };

        let resolve_mod_load_slots = |class_id: ClassId,
                                      index: u32,
                                      kind: erek_ir::op::ModuleVarKind|
         -> Vec<ModuleSlotRef> {
            if kind.is_local() {
                vec![ModuleSlotRef {
                    class_id,
                    slot: index,
                }]
            } else if let Some(t) = links.external_load(class_id, index)
                && !t.unresolved_external
                && t.namespace_classes.is_empty()
            {
                t.slots.clone()
            } else {
                Vec::new()
            }
        };

        let n_cinsts = carrier_flow_insts.len();
        let n_ciifes = sorted_iifes.len();
        let total_cnodes = n_cinsts + n_ciifes;

        let mut inst_to_cnode: DetHashMap<InstId, u32> = DetHashMap::default();
        let mut lex_readers_cnode: SlotReaders<(u32, u16)> = SlotReaders::default();
        let mut mod_readers_cnode: SlotReaders<ModuleSlotRef> = SlotReaders::default();
        let mut val_to_iife_cnodes: SlotReaders<ValueId> = SlotReaders::default();

        for (idx, &(class_id, iid)) in carrier_flow_insts.iter().enumerate() {
            let cn = idx as u32;
            inst_to_cnode.insert(iid, cn);
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                    for &eid in lex_env.env_ids_at(iid) {
                        lex_readers_cnode.push((eid, *slot), cn);
                    }
                }
                Op::LoadModuleVar { index, kind } => {
                    for sr in resolve_mod_load_slots(class_id, *index, *kind) {
                        mod_readers_cnode.push(sr, cn);
                    }
                }
                Op::LoadProp { object, name } => {
                    if let Some(cids) = ns_imports.ns_val_to_cids.get(object) {
                        for &tcid in cids {
                            if let Some(slots) =
                                links.namespace_exports(tcid).and_then(|m| m.get(name))
                            {
                                for &sr in slots {
                                    mod_readers_cnode.push(sr, cn);
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        for (iife_idx, &(iife_fid, ref call_iids)) in sorted_iifes.iter().enumerate() {
            let cn = (n_cinsts + iife_idx) as u32;
            for &ciid in call_iids {
                if let Some(Op::Call { this, args, .. }) = module.inst(ciid).map(|i| &i.op) {
                    if let Some(tv) = *this {
                        val_to_iife_cnodes.push(tv, cn);
                    }
                    for &av in args {
                        val_to_iife_cnodes.push(av, cn);
                    }
                }
            }
            if let Some(ifd) = module.func(iife_fid) {
                for &b in &ifd.blocks {
                    let Some(bb) = module.block(b) else { continue };
                    for &riid in &bb.insts {
                        if let Some(Op::Return { value: Some(rv) }) =
                            module.inst(riid).map(|i| &i.op)
                        {
                            val_to_iife_cnodes.push(*rv, cn);
                        }
                    }
                }
            }
        }
        lex_readers_cnode.finalize();
        mod_readers_cnode.finalize();
        val_to_iife_cnodes.finalize();

        let wake_carrier_val = |v: ValueId, wl: &mut Worklist<u32>| {
            for &ui in uses.all_user_insts(v) {
                if let Some(&cn) = inst_to_cnode.get(&ui) {
                    wl.push(cn);
                }
            }
            if let Some(icns) = val_to_iife_cnodes.get(&v) {
                for &cn in icns {
                    wl.push(cn);
                }
            }
        };

        let mut lex_may: HashMap<(u32, u16), Vec<InstId>> = HashMap::new();
        let mut mod_may: HashMap<ModuleSlotRef, Vec<InstId>> = HashMap::new();
        let mut lex_must: HashMap<(u32, u16), ValLat<InstId>> = HashMap::new();
        let mut mod_must: HashMap<ModuleSlotRef, ValLat<InstId>> = HashMap::new();

        let mut carrier_wl: Worklist<u32> = Worklist::with_domain(total_cnodes);
        for cn in 0..total_cnodes {
            carrier_wl.push(cn as u32);
        }

        let mut carrier_steps = 0usize;
        while carrier_steps < max_worklist_steps {
            let Some(cn) = carrier_wl.pop() else {
                break;
            };
            carrier_steps += 1;
            let cn_idx = cn as usize;
            if cn_idx < n_cinsts {
                let (class_id, iid) = carrier_flow_insts[cn_idx];
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::Mov { src }
                    | Op::ThrowUndefinedIfHole { value: src, .. }
                    | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                        if let Some(r) = inst.result {
                            let mut r_changed = false;
                            if let Some(src_cs) = val_carriers.get(src).cloned() {
                                let dst = val_carriers.entry(r).or_default();
                                for cs in src_cs {
                                    r_changed |= push_may(dst, cs, &mut disqualified_carriers);
                                }
                            }
                            let inc = must_carrier[src.index()];
                            r_changed |= must_carrier[r.index()].join(inc);
                            if r_changed {
                                wake_carrier_val(r, &mut carrier_wl);
                            }
                        }
                    }
                    Op::Phi { entries } => {
                        if let Some(r) = inst.result {
                            let mut r_changed = false;
                            if entries.is_empty() {
                                r_changed |= must_carrier[r.index()].join(ValLat::Poisoned);
                            } else {
                                for entry in entries {
                                    if let Some(src_cs) = val_carriers.get(&entry.value).cloned() {
                                        let dst = val_carriers.entry(r).or_default();
                                        for cs in src_cs {
                                            r_changed |=
                                                push_may(dst, cs, &mut disqualified_carriers);
                                        }
                                    }
                                    let inc = must_carrier[entry.value.index()];
                                    r_changed |= must_carrier[r.index()].join(inc);
                                }
                            }
                            if r_changed {
                                wake_carrier_val(r, &mut carrier_wl);
                            }
                        }
                    }
                    Op::Call { args, .. } if decorator_passthrough_calls.contains(&iid) => {
                        if let Some(r) = inst.result {
                            let mut r_changed = false;
                            if let [arg0] = args.as_slice() {
                                if let Some(src_cs) = val_carriers.get(arg0).cloned() {
                                    let dst = val_carriers.entry(r).or_default();
                                    for cs in src_cs {
                                        r_changed |= push_may(dst, cs, &mut disqualified_carriers);
                                    }
                                }
                                let inc = must_carrier[arg0.index()];
                                r_changed |= must_carrier[r.index()].join(inc);
                            } else {
                                r_changed |= must_carrier[r.index()].join(ValLat::Poisoned);
                            }
                            if r_changed {
                                wake_carrier_val(r, &mut carrier_wl);
                            }
                        }
                    }
                    Op::PutLexVar {
                        slot, value, kind, ..
                    } if *kind != LexEnvKind::Patch => {
                        if is_nullish_val(module, *value) {
                            continue;
                        }
                        let eids = lex_env.env_ids_at(iid);
                        let src_cs = val_carriers.get(value).cloned();
                        let v_lat = must_carrier[value.index()];
                        for &eid in eids {
                            let mut slot_changed = false;
                            if let Some(cs_list) = &src_cs {
                                let dst = lex_may.entry((eid, *slot)).or_default();
                                for &cs in cs_list {
                                    slot_changed |= push_may(dst, cs, &mut disqualified_carriers);
                                }
                            }
                            slot_changed |= lex_must
                                .entry((eid, *slot))
                                .or_insert(ValLat::Unvisited)
                                .join(v_lat);
                            if slot_changed
                                && let Some(readers) = lex_readers_cnode.get(&(eid, *slot))
                            {
                                for &rcn in readers {
                                    carrier_wl.push(rcn);
                                }
                            }
                        }
                    }
                    Op::GetLexVar { slot, kind, .. } => {
                        if let Some(r) = inst.result {
                            let eids = lex_env.env_ids_at(iid);
                            let mut r_changed = false;
                            if *kind == LexEnvKind::Patch
                                || unmapped_lex_puts.contains(&(
                                    class_id,
                                    lex_kind_tag(*kind),
                                    *slot,
                                ))
                                || eids.is_empty()
                                || eids.iter().any(|&eid| !has_lex_put.contains(&(eid, *slot)))
                            {
                                r_changed |= must_carrier[r.index()].join(ValLat::Poisoned);
                            } else {
                                for &eid in eids {
                                    if let Some(cs_list) = lex_may.get(&(eid, *slot)).cloned() {
                                        let dst = val_carriers.entry(r).or_default();
                                        for cs in cs_list {
                                            r_changed |=
                                                push_may(dst, cs, &mut disqualified_carriers);
                                        }
                                    }
                                    let inc = lex_must
                                        .get(&(eid, *slot))
                                        .copied()
                                        .unwrap_or(ValLat::Unvisited);
                                    r_changed |= must_carrier[r.index()].join(inc);
                                }
                            }
                            if r_changed {
                                wake_carrier_val(r, &mut carrier_wl);
                            }
                        }
                    }
                    Op::StoreModuleVar { index, value } => {
                        if is_nullish_val(module, *value) {
                            continue;
                        }
                        let sr = ModuleSlotRef {
                            class_id,
                            slot: *index,
                        };
                        let mut slot_changed = false;
                        if let Some(cs_list) = val_carriers.get(value).cloned() {
                            let dst = mod_may.entry(sr).or_default();
                            for cs in cs_list {
                                slot_changed |= push_may(dst, cs, &mut disqualified_carriers);
                            }
                        }
                        let v_lat = must_carrier[value.index()];
                        slot_changed |= mod_must.entry(sr).or_insert(ValLat::Unvisited).join(v_lat);
                        if slot_changed && let Some(readers) = mod_readers_cnode.get(&sr) {
                            for &rcn in readers {
                                carrier_wl.push(rcn);
                            }
                        }
                    }
                    Op::LoadModuleVar { index, kind } => {
                        if let Some(r) = inst.result {
                            let slots = resolve_mod_load_slots(class_id, *index, *kind);
                            let mut r_changed = false;
                            for &sr in &slots {
                                if let Some(cs_list) = mod_may.get(&sr).cloned() {
                                    let dst = val_carriers.entry(r).or_default();
                                    for cs in cs_list {
                                        r_changed |= push_may(dst, cs, &mut disqualified_carriers);
                                    }
                                }
                            }
                            if slots.is_empty()
                                || slots.iter().any(|sr| {
                                    !has_mod_store.contains(sr)
                                        || poisoned_mod_classes.contains(&sr.class_id)
                                })
                            {
                                r_changed |= must_carrier[r.index()].join(ValLat::Poisoned);
                            } else {
                                for sr in slots {
                                    let inc =
                                        mod_must.get(&sr).copied().unwrap_or(ValLat::Unvisited);
                                    r_changed |= must_carrier[r.index()].join(inc);
                                }
                            }
                            if r_changed {
                                wake_carrier_val(r, &mut carrier_wl);
                            }
                        }
                    }
                    Op::LoadProp { object, name } => {
                        if let Some(r) = inst.result
                            && ns_imports.eval_ns_carrier_load(
                                module,
                                links,
                                &has_mod_store,
                                &mod_may,
                                &mod_must,
                                &mut val_carriers,
                                &mut must_carrier,
                                &mut disqualified_carriers,
                                *object,
                                *name,
                                r,
                            )
                        {
                            wake_carrier_val(r, &mut carrier_wl);
                        }
                    }
                    _ => {}
                }
            } else {
                let (iife_fid, ref call_iids) = sorted_iifes[cn_idx - n_cinsts];
                let Some(ifd) = module.func(iife_fid) else {
                    continue;
                };
                let Some(slots) = frame_slots_of(module, iife_fid) else {
                    continue;
                };
                let formal_base = slots.implicit_count();
                let this_param = slots
                    .this_index()
                    .and_then(|ti| ifd.params.get(ti).copied());
                let formals: Vec<ValueId> = ifd.params.iter().skip(formal_base).copied().collect();

                for &ciid in call_iids {
                    let Some(Op::Call { this, args, .. }) = module.inst(ciid).map(|i| &i.op) else {
                        continue;
                    };
                    if let (Some(tp), Some(tv)) = (this_param, *this)
                        && !is_nullish_val(module, tv)
                    {
                        let mut tp_changed = false;
                        if let Some(src_cs) = val_carriers.get(&tv).cloned() {
                            let dst = val_carriers.entry(tp).or_default();
                            for cs in src_cs {
                                tp_changed |= push_may(dst, cs, &mut disqualified_carriers);
                            }
                        }
                        let inc = must_carrier[tv.index()];
                        tp_changed |= must_carrier[tp.index()].join(inc);
                        if tp_changed {
                            wake_carrier_val(tp, &mut carrier_wl);
                        }
                    }
                    for (k, &pv) in formals.iter().enumerate() {
                        if let Some(&av) = args.get(k)
                            && !is_nullish_val(module, av)
                        {
                            let mut pv_changed = false;
                            if let Some(src_cs) = val_carriers.get(&av).cloned() {
                                let dst = val_carriers.entry(pv).or_default();
                                for cs in src_cs {
                                    pv_changed |= push_may(dst, cs, &mut disqualified_carriers);
                                }
                            }
                            let inc = must_carrier[av.index()];
                            pv_changed |= must_carrier[pv.index()].join(inc);
                            if pv_changed {
                                wake_carrier_val(pv, &mut carrier_wl);
                            }
                        }
                    }
                }

                let has_result_caller = call_iids
                    .iter()
                    .any(|&ciid| module.inst(ciid).and_then(|i| i.result).is_some());
                if has_result_caller {
                    let mut ret_may: Vec<InstId> = Vec::new();
                    let mut ret_lat = ValLat::Unvisited;
                    for &b in &ifd.blocks {
                        let Some(bb) = module.block(b) else { continue };
                        for &riid in &bb.insts {
                            if let Some(Op::Return { value: Some(rv) }) =
                                module.inst(riid).map(|i| &i.op)
                                && !is_nullish_val(module, *rv)
                            {
                                if let Some(src_cs) = val_carriers.get(rv) {
                                    for &cs in src_cs {
                                        let _ =
                                            push_may(&mut ret_may, cs, &mut disqualified_carriers);
                                    }
                                }
                                let _ = ret_lat.join(must_carrier[rv.index()]);
                            }
                        }
                    }
                    for &ciid in call_iids {
                        if let Some(cr) = module.inst(ciid).and_then(|i| i.result) {
                            let mut cr_changed = false;
                            if !ret_may.is_empty() {
                                let dst = val_carriers.entry(cr).or_default();
                                for &cs in &ret_may {
                                    cr_changed |= push_may(dst, cs, &mut disqualified_carriers);
                                }
                            }
                            cr_changed |= must_carrier[cr.index()].join(ret_lat);
                            if cr_changed {
                                wake_carrier_val(cr, &mut carrier_wl);
                            }
                        }
                    }
                }
            }
        }

        // Conservative `!converged` soundness floor: if the carrier worklist hit
        // `max_worklist_steps` before draining, disqualify all carriers and poison
        // every optimistic `must_carrier` fact so no unpropagated mutation can escape.
        if !carrier_wl.is_empty() {
            disqualified_carriers.extend(carrier_sites.iter().copied());
            for cs_list in val_carriers.values() {
                disqualified_carriers.extend(cs_list.iter().copied());
            }
            must_carrier.fill(ValLat::Poisoned);
            for slot in lex_must.values_mut() {
                *slot = ValLat::Poisoned;
            }
            for slot in mod_must.values_mut() {
                *slot = ValLat::Poisoned;
            }
        }
    }

    // Identify `(iife_fid, cs)` pairs where `cs` never escapes `iife_fid`'s local
    // frame (never passed to any `Op::Call`, global/module store, or cross-function
    // `PutLexVar`), so helper calls like `Singleton.getInstance()` inside `#static_initializer`
    // cannot observe or mutate `cs`.
    let mut iife_non_escaping_carriers: HashSet<(FuncId, InstId)> = HashSet::new();
    if !val_carriers.is_empty() && !closed_iife_calls.is_empty() {
        for (&iife_fid, call_iids) in &closed_iife_calls {
            let Some(ifd) = module.func(iife_fid) else {
                continue;
            };
            let mut cand_cs: Vec<InstId> = Vec::new();
            for &ciid in call_iids {
                if let Some(Op::Call { this, args, .. }) = module.inst(ciid).map(|i| &i.op) {
                    for v in this.iter().chain(args.iter()) {
                        if let Some(cs_list) = val_carriers.get(v) {
                            for &cs in cs_list {
                                if !cand_cs.contains(&cs) {
                                    cand_cs.push(cs);
                                }
                            }
                        }
                    }
                }
            }
            for cs in cand_cs {
                let mut ok = true;
                'blk: for &b in &ifd.blocks {
                    let Some(bb) = module.block(b) else {
                        ok = false;
                        break;
                    };
                    for &iid in &bb.insts {
                        let Some(inst) = module.inst(iid) else {
                            continue;
                        };
                        let mut matching_ovs: Vec<ValueId> = Vec::new();
                        inst.op.for_each_operand(|ov| {
                            if val_carriers.get(&ov).is_some_and(|l| l.contains(&cs))
                                && !matching_ovs.contains(&ov)
                            {
                                matching_ovs.push(ov);
                            }
                        });
                        for ov in matching_ovs {
                            let use_ok = match &inst.op {
                                Op::Mov { .. }
                                | Op::Phi { .. }
                                | Op::ThrowUndefinedIfHole { .. }
                                | Op::ThrowUndefinedIfHoleWithName { .. }
                                | Op::ThrowIfNotObject { .. }
                                | Op::Compare { .. }
                                | Op::UnaryOp { .. }
                                | Op::BinaryOp { .. }
                                | Op::TestProp { .. }
                                | Op::CondBranch { .. }
                                | Op::Branch { .. }
                                | Op::Switch(_) => true,
                                Op::LoadProp { object, name } => {
                                    *object == ov && module.sym.resolve(*name) != Some("__proto__")
                                }
                                Op::LoadPropDyn { object, key } => *object == ov && *key != ov,
                                Op::LoadPropIdx { object, .. } => *object == ov,
                                Op::StoreProp { object, value, .. }
                                | Op::StoreOwnPropName { object, value, .. }
                                | Op::StorePropIdx { object, value, .. }
                                | Op::StoreOwnPropIdx { object, value, .. } => {
                                    *object == ov && *value != ov
                                }
                                Op::StorePropDyn { object, key, value }
                                | Op::StoreOwnPropDyn {
                                    object, key, value, ..
                                } => *object == ov && *value != ov && *key != ov,
                                Op::DefineMethod {
                                    object,
                                    name,
                                    func: mval,
                                    ..
                                } => {
                                    *object == ov
                                        && *mval != ov
                                        && module.sym.resolve(*name) != Some("__proto__")
                                }
                                Op::PutLexVar {
                                    slot, value, kind, ..
                                } => {
                                    *value == ov
                                        && *kind != LexEnvKind::Patch
                                        && !unmapped_lex_puts.contains(&(
                                            ifd.class_id,
                                            lex_kind_tag(*kind),
                                            *slot,
                                        ))
                                        && !lex_env.env_ids_at(iid).is_empty()
                                        && lex_env.env_ids_at(iid).iter().all(|&eid| {
                                            lex_readers_by_slot.get(&(eid, *slot)).is_none_or(
                                                |rs| rs.iter().all(|&rf| rf == iife_fid),
                                            )
                                        })
                                }
                                Op::Return { value: Some(rv) } => *rv == ov,
                                _ => false,
                            };
                            if !use_ok {
                                ok = false;
                                break 'blk;
                            }
                        }
                    }
                }
                if ok {
                    iife_non_escaping_carriers.insert((iife_fid, cs));
                }
            }
        }
    }

    // Pre-collect per-carrier external publication points inside `cs_fn` (`StoreModuleVar`,
    // cross-function `PutLexVar`, and non-pure `Op::Call` using `cs`) for post-dominating init validation.
    let mut cs_mod_pubs: HashMap<InstId, Vec<(BlockId, u32)>> = HashMap::new();
    let mut cs_cross_lex_pubs: HashMap<InstId, Vec<(BlockId, u32, bool)>> = HashMap::new();
    let mut cs_call_uses: HashMap<InstId, Vec<(BlockId, u32)>> = HashMap::new();

    if !val_carriers.is_empty() && !init_func_ids.is_empty() {
        for &fid in &init_func_ids {
            let Some(fd) = module.func(fid) else { continue };
            let f_cid = fd.class_id;
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for (ord, &iid) in bb.insts.iter().enumerate() {
                    let ord_u32 = ord as u32;
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::StoreModuleVar { value, .. } => {
                            if let Some(cs_list) = val_carriers.get(value) {
                                for &cs in cs_list {
                                    if inst_pos
                                        .get(cs.index())
                                        .copied()
                                        .flatten()
                                        .is_some_and(|(cf, ..)| cf == fid)
                                    {
                                        cs_mod_pubs.entry(cs).or_default().push((b, ord_u32));
                                    }
                                }
                            }
                        }
                        Op::PutLexVar {
                            slot, value, kind, ..
                        } if *kind != LexEnvKind::Patch => {
                            let Some(cs_list) = val_carriers.get(value) else {
                                continue;
                            };
                            let eids = lex_env.env_ids_at(iid);
                            let mut has_other_fn = false;
                            let mut all_same_cls = true;
                            for &eid in eids {
                                if let Some(readers) = lex_readers_by_slot.get(&(eid, *slot)) {
                                    for &rf in readers {
                                        if rf != fid && !closed_iife_calls.contains_key(&rf) {
                                            has_other_fn = true;
                                            if module.func(rf).map(|rfd| rfd.class_id)
                                                != Some(f_cid)
                                            {
                                                all_same_cls = false;
                                            }
                                        }
                                    }
                                }
                            }
                            if has_other_fn {
                                for &cs in cs_list {
                                    if inst_pos
                                        .get(cs.index())
                                        .copied()
                                        .flatten()
                                        .is_some_and(|(cf, ..)| cf == fid)
                                    {
                                        cs_cross_lex_pubs.entry(cs).or_default().push((
                                            b,
                                            ord_u32,
                                            all_same_cls,
                                        ));
                                    }
                                }
                            }
                        }
                        Op::Call { callee, .. } if !pure_non_ext_calls.contains(&iid) => {
                            let iife_callee = closed_iife_wrappers.get(callee).copied();
                            inst.op.for_each_operand(|ov| {
                                if let Some(cs_list) = val_carriers.get(&ov) {
                                    for &cs in cs_list {
                                        if iife_callee.is_some_and(|ifid| {
                                            iife_non_escaping_carriers.contains(&(ifid, cs))
                                        }) {
                                            continue;
                                        }
                                        if inst_pos
                                            .get(cs.index())
                                            .copied()
                                            .flatten()
                                            .is_some_and(|(cf, ..)| cf == fid)
                                        {
                                            let list = cs_call_uses.entry(cs).or_default();
                                            if list.last() != Some(&(b, ord_u32)) {
                                                list.push((b, ord_u32));
                                            }
                                        }
                                    }
                                }
                            });
                        }
                        _ => {}
                    }
                }
            }
        }
        for list in cs_call_uses.values_mut() {
            if list.len() > 1 {
                list.sort_unstable_by_key(|&(b, o)| (b.raw(), o));
                list.dedup();
            }
        }
    }

    let check_pubs_in_cs_fn = |cfg: &InitCfgInfo,
                               cs_fn: FuncId,
                               cs: InstId,
                               eff_bb: BlockId,
                               eff_ord: u32,
                               allow_early_pub: bool,
                               cs_isolated_in_iife: bool|
     -> bool {
        if let Some(mpubs) = cs_mod_pubs.get(&cs) {
            for &(pb, po) in mpubs {
                if cfg.strictly_dominates_inst(eff_bb, eff_ord, pb, po) {
                    continue;
                }
                if !(allow_early_pub && cfg.no_call_between(pb, po, eff_bb, eff_ord)) {
                    return false;
                }
            }
        }
        if let Some(lpubs) = cs_cross_lex_pubs.get(&cs) {
            for &(pb, po, all_same_cls) in lpubs {
                if cfg.strictly_dominates_inst(eff_bb, eff_ord, pb, po) {
                    continue;
                }
                if allow_early_pub && cfg.no_call_between(pb, po, eff_bb, eff_ord) {
                    continue;
                }
                if !all_same_cls {
                    return false;
                }
                let isolated_before_any_export_or_call = cs_isolated_in_iife
                    && cfg.no_call_before(eff_bb, eff_ord)
                    && init_fn_ext_pubs.get(&cs_fn).is_none_or(|ep| {
                        ep.iter()
                            .all(|&(eb, eo)| cfg.strictly_dominates_inst(eff_bb, eff_ord, eb, eo))
                    })
                    && cs_call_uses.get(&cs).is_none_or(|cu| {
                        cu.iter()
                            .all(|&(cb, co)| cfg.strictly_dominates_inst(eff_bb, eff_ord, cb, co))
                    });
                if isolated_before_any_export_or_call {
                    continue;
                }
                let hazards_after = init_fn_pub_or_closure_insts.get(&cs_fn).is_none_or(|hz| {
                    hz.iter()
                        .all(|&(hb, ho)| cfg.strictly_dominates_inst(eff_bb, eff_ord, hb, ho))
                }) && cs_call_uses.get(&cs).is_none_or(|cu| {
                    cu.iter()
                        .all(|&(cb, co)| cfg.strictly_dominates_inst(eff_bb, eff_ord, cb, co))
                });
                if !hazards_after {
                    return false;
                }
            }
        }
        true
    };

    let valid_carrier_init_sites = |cs: InstId,
                                    store_iid: InstId|
     -> Option<Vec<(FuncId, BlockId, u32)>> {
        let (cs_fn, cs_bb, cs_ord, _) = inst_pos.get(cs.index()).copied().flatten()?;
        let (st_fn, st_bb, st_ord, _) = inst_pos.get(store_iid.index()).copied().flatten()?;
        if is_valid_same_block_carrier_init(&inst_pos, &init_calls_before, cs, store_iid) {
            return Some(vec![(st_fn, st_bb, st_ord)]);
        }
        let cfg = init_cfgs.get(&cs_fn)?;
        if st_fn == cs_fn {
            if !cfg.must_reach_before_normal_exit(cs_bb, cs_ord, st_bb, st_ord) {
                return None;
            }
            if !check_pubs_in_cs_fn(cfg, cs_fn, cs, st_bb, st_ord, true, false) {
                return None;
            }
            return Some(vec![(st_fn, st_bb, st_ord)]);
        }

        // Store inside a single-call closed IIFE / `#static_initializer` invoked from `cs_fn`.
        let [call_iid] = closed_iife_calls.get(&st_fn)?.as_slice() else {
            return None;
        };
        let (call_fn, call_bb, call_ord, _) = inst_pos.get(call_iid.index()).copied().flatten()?;
        if call_fn != cs_fn {
            return None;
        }
        let iife_cfg = init_cfgs.get(&st_fn)?;
        if !iife_cfg.is_postdom_nonloop(st_bb) {
            return None;
        }
        let cs_isolated_in_iife = iife_non_escaping_carriers.contains(&(st_fn, cs));
        if !iife_cfg.no_call_before(st_bb, st_ord) && !cs_isolated_in_iife {
            return None;
        }
        if !cfg.must_reach_before_normal_exit(cs_bb, cs_ord, call_bb, call_ord) {
            return None;
        }
        let allow_early_pub = !iife_cfg.has_any_call
            || (iife_cfg.no_call_before(st_bb, st_ord) && iife_cfg.no_call_after(st_bb, st_ord));
        if !check_pubs_in_cs_fn(
            cfg,
            cs_fn,
            cs,
            call_bb,
            call_ord,
            allow_early_pub,
            cs_isolated_in_iife,
        ) {
            return None;
        }
        Some(vec![(cs_fn, call_bb, call_ord), (st_fn, st_bb, st_ord)])
    };

    // 3. Disqualify escaped/dynamically-mutated carrier sites and harvest valid
    //    unconditional static/own property stores onto `(carrier_site, prop)`.
    let mut valid_carrier_stores: Vec<(InstId, Sym, ValueId)> = Vec::new();
    let mut has_carrier_init: HashSet<(InstId, Sym)> = HashSet::new();
    let mut init_sites_of_prop: PropInitSitesMap = HashMap::new();
    let mut indexed_mutated_carriers: HashSet<InstId> = HashSet::new();

    for &cs in &carrier_sites {
        if let Some(Op::AllocObject { shape }) = module.inst(cs).map(|i| &i.op)
            && let Some(ConstView::ObjectLiteral(entries)) = module.consts.get(*shape)
        {
            for entry in entries {
                if let Some(ConstView::String(ksym)) = module.consts.get(entry.key) {
                    if matches!(module.consts.get(entry.value), Some(ConstView::String(_))) {
                        has_carrier_init.insert((cs, ksym));
                    } else {
                        poisoned_carrier_props.insert((cs, ksym));
                    }
                }
            }
        }
    }

    let heritage_chain_clean_for_static = |start_cs: InstId, prop: Sym| -> bool {
        let mut cur = start_cs;
        let mut steps = 0usize;
        loop {
            let Some(Op::DefineClass(cls) | Op::DefineSendableClass(cls)) =
                module.inst(cur).map(|i| &i.op)
            else {
                return false;
            };
            if accessor_lookup.contains_key(&AccessorKey {
                class_site: cur,
                placement: Placement::Static,
                prop,
            }) {
                return false;
            }
            if cls.heritage.is_none_or(|hv| is_nullish_val(module, hv)) {
                return true;
            }
            if steps >= 32 {
                return false;
            }
            match class_super_site.get(&cur) {
                Some(&sup) => {
                    cur = sup;
                    steps += 1;
                }
                None => return false,
            }
        }
    };

    if !val_carriers.is_empty() {
        for (fi, fd) in module.functions.iter().enumerate() {
            if fd.is_external || fd.blocks.is_empty() {
                continue;
            }
            let fid = FuncId::new(fi as u32);
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    let mut used_carriers: Vec<(ValueId, Vec<InstId>)> = Vec::new();
                    inst.op.for_each_operand(|ov| {
                        if let Some(cs_list) = val_carriers.get(&ov)
                            && !used_carriers.iter().any(|&(v, _)| v == ov)
                        {
                            used_carriers.push((ov, cs_list.clone()));
                        }
                    });
                    if used_carriers.is_empty() {
                        continue;
                    }

                    for (ov, cs_list) in used_carriers {
                        let safe = match &inst.op {
                            Op::Mov { .. }
                            | Op::Phi { .. }
                            | Op::ThrowUndefinedIfHole { .. }
                            | Op::ThrowUndefinedIfHoleWithName { .. }
                            | Op::ThrowIfNotObject { .. }
                            | Op::Compare { .. }
                            | Op::UnaryOp { .. }
                            | Op::BinaryOp { .. }
                            | Op::TestProp { .. }
                            | Op::CondBranch { .. }
                            | Op::Branch { .. }
                            | Op::Switch(_) => true,
                            Op::Return { value: Some(rv) } if *rv == ov => {
                                closed_iife_calls.contains_key(&fid)
                            }
                            Op::PutLexVar {
                                slot, value, kind, ..
                            } if *value == ov => {
                                *kind != LexEnvKind::Patch
                                    && !unmapped_lex_puts.contains(&(
                                        fd.class_id,
                                        lex_kind_tag(*kind),
                                        *slot,
                                    ))
                                    && !lex_env.env_ids_at(iid).is_empty()
                            }
                            Op::StoreModuleVar { index, value } if *value == ov => {
                                let sr = ModuleSlotRef {
                                    class_id: fd.class_id,
                                    slot: *index,
                                };
                                links.has_multi_record_esm()
                                    && !links.has_unknown_dynamic_import()
                                    && !ns_imports.untracked_dyn_import_slots.contains(&sr)
                            }
                            Op::LoadProp { object, name } if *object == ov => {
                                module.sym.resolve(*name) != Some("__proto__")
                            }
                            Op::LoadPropDyn { object, key } if *object == ov && *key != ov => {
                                if const_string_sym(module, *key).is_none() {
                                    for &cs in &cs_list {
                                        if define_method_iife_carriers.contains(&cs) {
                                            disqualified_carriers.insert(cs);
                                        }
                                    }
                                }
                                true
                            }
                            Op::LoadPropIdx { object, .. } if *object == ov => true,
                            Op::StorePropIdx { object, value, .. }
                            | Op::StoreOwnPropIdx { object, value, .. }
                                if *object == ov && *value != ov =>
                            {
                                for &cs in &cs_list {
                                    indexed_mutated_carriers.insert(cs);
                                }
                                true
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
                            } if *object == ov && *value != ov => {
                                let is_own_op = matches!(inst.op, Op::StoreOwnPropName { .. });
                                let meta_bad = matches!(
                                    module.sym.resolve(*name),
                                    Some("__proto__" | "prototype")
                                );
                                if meta_bad {
                                    false
                                } else {
                                    for &cs in &cs_list {
                                        let prop_ok = is_own_op
                                            || matches!(
                                                module.inst(cs).map(|i| &i.op),
                                                Some(Op::AllocObject { .. })
                                            )
                                            || heritage_chain_clean_for_static(cs, *name);
                                        if must_carrier[ov.index()] == ValLat::Const(cs)
                                            && prop_ok
                                            && let Some(sites) = valid_carrier_init_sites(cs, iid)
                                        {
                                            has_carrier_init.insert((cs, *name));
                                            valid_carrier_stores.push((cs, *name, *value));
                                            init_sites_of_prop
                                                .entry((cs, *name))
                                                .or_default()
                                                .extend(sites);
                                        } else {
                                            poisoned_carrier_props.insert((cs, *name));
                                        }
                                    }
                                    true
                                }
                            }
                            Op::DefineMethod {
                                object,
                                name,
                                func: mval,
                                ..
                            } if *object == ov && *mval != ov => {
                                if module.sym.resolve(*name) == Some("__proto__") {
                                    false
                                } else {
                                    for &cs in &cs_list {
                                        poisoned_carrier_props.insert((cs, *name));
                                    }
                                    true
                                }
                            }
                            Op::StorePropDyn { object, key, value }
                            | Op::StoreOwnPropDyn {
                                object, key, value, ..
                            } if *object == ov && *value != ov && *key != ov => {
                                if let Some(ksym) = const_string_sym(module, *key) {
                                    if matches!(
                                        module.sym.resolve(ksym),
                                        Some("__proto__" | "prototype")
                                    ) {
                                        false
                                    } else {
                                        let is_own_op =
                                            matches!(inst.op, Op::StoreOwnPropDyn { .. });
                                        for &cs in &cs_list {
                                            let prop_ok = is_own_op
                                                || matches!(
                                                    module.inst(cs).map(|i| &i.op),
                                                    Some(Op::AllocObject { .. })
                                                )
                                                || heritage_chain_clean_for_static(cs, ksym);
                                            if must_carrier[ov.index()] == ValLat::Const(cs)
                                                && prop_ok
                                                && let Some(sites) =
                                                    valid_carrier_init_sites(cs, iid)
                                            {
                                                has_carrier_init.insert((cs, ksym));
                                                valid_carrier_stores.push((cs, ksym, *value));
                                                init_sites_of_prop
                                                    .entry((cs, ksym))
                                                    .or_default()
                                                    .extend(sites);
                                            } else {
                                                poisoned_carrier_props.insert((cs, ksym));
                                            }
                                        }
                                        true
                                    }
                                } else if is_definitely_numeric_const(module, *key) {
                                    for &cs in &cs_list {
                                        indexed_mutated_carriers.insert(cs);
                                    }
                                    true
                                } else {
                                    false
                                }
                            }
                            Op::DeleteProp { object, key } if *object == ov && *key != ov => {
                                if let Some(ksym) = const_string_sym(module, *key) {
                                    for &cs in &cs_list {
                                        poisoned_carrier_props.insert((cs, ksym));
                                    }
                                    true
                                } else {
                                    false
                                }
                            }
                            Op::DefineGetterSetterByValue {
                                obj,
                                key,
                                getter,
                                setter,
                                ..
                            } if *obj == ov && *getter != ov && *setter != ov && *key != ov => {
                                if let Some(ksym) = const_string_sym(module, *key) {
                                    for &cs in &cs_list {
                                        poisoned_carrier_props.insert((cs, ksym));
                                    }
                                    true
                                } else {
                                    false
                                }
                            }
                            Op::DefineClass(sub) | Op::DefineSendableClass(sub)
                                if sub.heritage == Some(ov) =>
                            {
                                true
                            }
                            Op::Call {
                                callee,
                                this,
                                args,
                                kind: CallKind::New,
                            } => {
                                *callee == ov && this.is_none_or(|t| t != ov) && !args.contains(&ov)
                            }
                            Op::Call {
                                callee,
                                this,
                                args,
                                kind: CallKind::Direct | CallKind::Dynamic,
                            } if decorator_passthrough_calls.contains(&iid) => {
                                *callee != ov && *this != Some(ov) && args.as_slice() == [ov]
                            }
                            Op::Call {
                                callee,
                                this,
                                args,
                                kind: CallKind::Direct | CallKind::Dynamic,
                            } if closed_iife_wrappers.contains_key(callee) => {
                                let iife_fid = closed_iife_wrappers[callee];
                                if let Some(ifd) = module.func(iife_fid)
                                    && let Some(slots) = frame_slots_of(module, iife_fid)
                                {
                                    let formal_cap =
                                        ifd.params.len().saturating_sub(slots.implicit_count());
                                    let this_ok = *this != Some(ov) || slots.this_index().is_some();
                                    let args_ok = args
                                        .iter()
                                        .enumerate()
                                        .all(|(idx, &av)| av != ov || idx < formal_cap);
                                    *callee != ov && this_ok && args_ok
                                } else {
                                    false
                                }
                            }
                            Op::Call {
                                callee,
                                this: Some(this_arg),
                                args,
                                kind: CallKind::Direct | CallKind::Dynamic,
                            } if *this_arg == ov && *callee != ov && !args.contains(&ov) => {
                                let pcal = peel_movs_and_hole_checks(module, *callee);
                                if let Some(ValueDef::Inst(liid)) =
                                    module.value(pcal).map(|v| v.def)
                                    && let Some(Op::LoadProp { object: lobj, name }) =
                                        module.inst(liid).map(|i| &i.op)
                                {
                                    let plobj = peel_movs_and_hole_checks(module, *lobj);
                                    let pov = peel_movs_and_hole_checks(module, ov);
                                    let same_carrier_base = plobj == pov
                                        || (cs_list.len() == 1
                                            && must_carrier
                                                .get(plobj.index())
                                                .copied()
                                                .unwrap_or(ValLat::Poisoned)
                                                == ValLat::Const(cs_list[0]));
                                    same_carrier_base
                                        && cs_list.iter().all(|&cs| {
                                            static_methods_of_cls.get(&(cs, *name)).is_some_and(
                                                |mfids| {
                                                    !mfids.is_empty()
                                                        && mfids.iter().all(|&mfid| {
                                                            frame_slots_of(module, mfid).is_some()
                                                        })
                                                },
                                            )
                                        })
                                } else {
                                    false
                                }
                            }
                            _ => false,
                        };

                        if !safe {
                            for cs in cs_list {
                                disqualified_carriers.insert(cs);
                            }
                        }
                    }
                }
            }
        }
    }

    // 4. Solve constant-string values (`ValLat<Sym>`) to monotone fixed point.
    let mut str_state: Vec<ValLat<Sym>> = vec![ValLat::Poisoned; module.values.len()];
    for (vi, val) in module.values.iter().enumerate() {
        if let ValueDef::Const(cid) = val.def
            && let Some(ConstView::String(sym)) = module.consts.get(cid)
        {
            str_state[vi] = ValLat::Const(sym);
        }
    }

    let mut sorted_str_iifes: Vec<(FuncId, Vec<InstId>)> = closed_iife_calls
        .iter()
        .map(|(&f, cs)| (f, cs.clone()))
        .collect();
    sorted_str_iifes.sort_unstable_by_key(|&(f, _)| f);
    for &(iife_fid, ref call_iids) in &sorted_str_iifes {
        if let Some(ifd) = module.func(iife_fid)
            && let Some(slots) = frame_slots_of(module, iife_fid)
        {
            for &pv in ifd.params.iter().skip(slots.implicit_count()) {
                str_state[pv.index()] = ValLat::Unvisited;
            }
        }
        for &ciid in call_iids {
            if let Some(r) = module.inst(ciid).and_then(|i| i.result) {
                str_state[r.index()] = ValLat::Unvisited;
            }
        }
    }

    let mut str_insts: Vec<(ClassId, InstId)> = Vec::new();
    for fd in &module.functions {
        if fd.is_external || fd.blocks.is_empty() {
            continue;
        }
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::LoadConst(cid) => {
                        if let Some(r) = inst.result
                            && let Some(ConstView::String(sym)) = module.consts.get(*cid)
                        {
                            str_state[r.index()] = ValLat::Const(sym);
                        }
                    }
                    Op::Mov { .. }
                    | Op::CheckCast { .. }
                    | Op::ThrowUndefinedIfHole { .. }
                    | Op::ThrowUndefinedIfHoleWithName { .. }
                    | Op::Phi { .. }
                    | Op::GetLexVar { .. }
                    | Op::LoadModuleVar { .. }
                    | Op::LoadProp { .. }
                    | Op::LoadPropDyn { .. } => {
                        if let Some(r) = inst.result {
                            str_state[r.index()] = ValLat::Unvisited;
                            str_insts.push((fd.class_id, iid));
                        }
                    }
                    Op::PutLexVar { .. } | Op::StoreModuleVar { .. } => {
                        str_insts.push((fd.class_id, iid));
                    }
                    _ => {}
                }
            }
        }
    }

    let mut prop_str: HashMap<(InstId, Sym), ValLat<Sym>> = HashMap::new();
    for &cs in &carrier_sites {
        if disqualified_carriers.contains(&cs) {
            continue;
        }
        if let Some(Op::AllocObject { shape }) = module.inst(cs).map(|i| &i.op)
            && let Some(ConstView::ObjectLiteral(entries)) = module.consts.get(*shape)
        {
            for entry in entries {
                if let Some(ConstView::String(ksym)) = module.consts.get(entry.key) {
                    let inc = match module.consts.get(entry.value) {
                        Some(ConstView::String(vsym)) => ValLat::Const(vsym),
                        _ => ValLat::Poisoned,
                    };
                    prop_str
                        .entry((cs, ksym))
                        .or_insert(ValLat::Unvisited)
                        .join(inc);
                }
            }
        }
    }
    for &key in &poisoned_carrier_props {
        prop_str.insert(key, ValLat::Poisoned);
    }

    for &(cs, prop, _) in &valid_carrier_stores {
        if !disqualified_carriers.contains(&cs) && !poisoned_carrier_props.contains(&(cs, prop)) {
            prop_str.entry((cs, prop)).or_insert(ValLat::Unvisited);
        }
    }

    let mut lex_str: HashMap<(u32, u16), ValLat<Sym>> = HashMap::new();
    let mut mod_str: HashMap<ModuleSlotRef, ValLat<Sym>> = HashMap::new();

    let n_stores = valid_carrier_stores.len();
    let n_siifes = sorted_str_iifes.len();
    let n_sinsts = str_insts.len();
    let total_snodes = n_stores + n_siifes + n_sinsts;

    let mut inst_to_snode: DetHashMap<InstId, u32> = DetHashMap::default();
    let mut val_to_extra_snodes: SlotReaders<ValueId> = SlotReaders::default();
    let mut prop_readers_snode: SlotReaders<(InstId, Sym)> = SlotReaders::default();
    let mut str_lex_readers_snode: SlotReaders<(u32, u16)> = SlotReaders::default();
    let mut str_mod_readers_snode: SlotReaders<ModuleSlotRef> = SlotReaders::default();

    for (st_idx, &(cs, prop, val_id)) in valid_carrier_stores.iter().enumerate() {
        if !disqualified_carriers.contains(&cs) && !poisoned_carrier_props.contains(&(cs, prop)) {
            val_to_extra_snodes.push(val_id, st_idx as u32);
        }
    }
    for (iife_idx, &(iife_fid, ref call_iids)) in sorted_str_iifes.iter().enumerate() {
        let sn = (n_stores + iife_idx) as u32;
        for &ciid in call_iids {
            if let Some(Op::Call { args, .. }) = module.inst(ciid).map(|i| &i.op) {
                for &av in args {
                    val_to_extra_snodes.push(av, sn);
                }
            }
        }
        if let Some(ifd) = module.func(iife_fid) {
            for &b in &ifd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &riid in &bb.insts {
                    if let Some(Op::Return { value: Some(rv) }) = module.inst(riid).map(|i| &i.op) {
                        val_to_extra_snodes.push(*rv, sn);
                    }
                }
            }
        }
    }
    for (idx, &(class_id, iid)) in str_insts.iter().enumerate() {
        let sn = (n_stores + n_siifes + idx) as u32;
        inst_to_snode.insert(iid, sn);
        let Some(inst) = module.inst(iid) else {
            continue;
        };
        match &inst.op {
            Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                for &eid in lex_env.env_ids_at(iid) {
                    str_lex_readers_snode.push((eid, *slot), sn);
                }
            }
            Op::LoadModuleVar { index, kind } => {
                if kind.is_local() {
                    str_mod_readers_snode.push(
                        ModuleSlotRef {
                            class_id,
                            slot: *index,
                        },
                        sn,
                    );
                } else if let Some(t) = links.external_load(class_id, *index)
                    && !t.unresolved_external
                    && t.namespace_classes.is_empty()
                {
                    for &sr in &t.slots {
                        str_mod_readers_snode.push(sr, sn);
                    }
                }
            }
            Op::LoadProp { object, name } => {
                if let Some(cids) = ns_imports.ns_val_to_cids.get(object) {
                    for &tcid in cids {
                        if let Some(slots) = links.namespace_exports(tcid).and_then(|m| m.get(name))
                        {
                            for &sr in slots {
                                str_mod_readers_snode.push(sr, sn);
                            }
                        }
                    }
                } else if let ValLat::Const(cs) = must_carrier
                    .get(object.index())
                    .copied()
                    .unwrap_or(ValLat::Poisoned)
                {
                    prop_readers_snode.push((cs, *name), sn);
                }
            }
            Op::LoadPropDyn { object, key } => {
                if let Some(ksym) = const_string_sym(module, *key)
                    && let ValLat::Const(cs) = must_carrier
                        .get(object.index())
                        .copied()
                        .unwrap_or(ValLat::Poisoned)
                {
                    prop_readers_snode.push((cs, ksym), sn);
                }
            }
            _ => {}
        }
    }
    val_to_extra_snodes.finalize();
    prop_readers_snode.finalize();
    str_lex_readers_snode.finalize();
    str_mod_readers_snode.finalize();

    let wake_str_val = |v: ValueId, wl: &mut Worklist<u32>| {
        for &ui in uses.all_user_insts(v) {
            if let Some(&sn) = inst_to_snode.get(&ui) {
                wl.push(sn);
            }
        }
        if let Some(extra) = val_to_extra_snodes.get(&v) {
            for &sn in extra {
                wl.push(sn);
            }
        }
    };

    let mut str_wl: Worklist<u32> = Worklist::with_domain(total_snodes);
    for sn in 0..total_snodes {
        str_wl.push(sn as u32);
    }

    let mut str_steps = 0usize;
    while str_steps < max_worklist_steps {
        let Some(sn) = str_wl.pop() else {
            break;
        };
        str_steps += 1;
        let sn_idx = sn as usize;
        if sn_idx < n_stores {
            let (cs, prop, val_id) = valid_carrier_stores[sn_idx];
            if disqualified_carriers.contains(&cs) || poisoned_carrier_props.contains(&(cs, prop)) {
                continue;
            }
            let inc = str_state[val_id.index()];
            if prop_str
                .entry((cs, prop))
                .or_insert(ValLat::Unvisited)
                .join(inc)
                && let Some(readers) = prop_readers_snode.get(&(cs, prop))
            {
                for &rsn in readers {
                    str_wl.push(rsn);
                }
            }
        } else if sn_idx < n_stores + n_siifes {
            let (iife_fid, ref call_iids) = sorted_str_iifes[sn_idx - n_stores];
            let Some(ifd) = module.func(iife_fid) else {
                continue;
            };
            let Some(slots) = frame_slots_of(module, iife_fid) else {
                continue;
            };
            let formal_base = slots.implicit_count();
            for (k, &pv) in ifd.params.iter().skip(formal_base).enumerate() {
                let mut pv_changed = false;
                for &ciid in call_iids {
                    let inc = match module.inst(ciid).map(|i| &i.op) {
                        Some(Op::Call { args, .. }) => args
                            .get(k)
                            .map_or(ValLat::Poisoned, |&av| str_state[av.index()]),
                        _ => ValLat::Poisoned,
                    };
                    pv_changed |= str_state[pv.index()].join(inc);
                }
                if pv_changed {
                    wake_str_val(pv, &mut str_wl);
                }
            }
            let has_res = call_iids
                .iter()
                .any(|&ciid| module.inst(ciid).and_then(|i| i.result).is_some());
            if has_res {
                let mut ret_lat = ValLat::Unvisited;
                let mut saw_ret = false;
                for &b in &ifd.blocks {
                    let Some(bb) = module.block(b) else { continue };
                    for &riid in &bb.insts {
                        if let Some(Op::Return { value }) = module.inst(riid).map(|i| &i.op) {
                            saw_ret = true;
                            let inc = value.map_or(ValLat::Poisoned, |rv| str_state[rv.index()]);
                            let _ = ret_lat.join(inc);
                        }
                    }
                }
                if !saw_ret {
                    ret_lat = ValLat::Poisoned;
                }
                for &ciid in call_iids {
                    if let Some(cr) = module.inst(ciid).and_then(|i| i.result)
                        && str_state[cr.index()].join(ret_lat)
                    {
                        wake_str_val(cr, &mut str_wl);
                    }
                }
            }
        } else {
            let (class_id, iid) = str_insts[sn_idx - n_stores - n_siifes];
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::Mov { src }
                | Op::CheckCast { val: src, .. }
                | Op::ThrowUndefinedIfHole { value: src, .. }
                | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                    if let Some(r) = inst.result {
                        let inc = str_state[src.index()];
                        if str_state[r.index()].join(inc) {
                            wake_str_val(r, &mut str_wl);
                        }
                    }
                }
                Op::Phi { entries } => {
                    if let Some(r) = inst.result {
                        let mut r_changed = false;
                        if entries.is_empty() {
                            r_changed |= str_state[r.index()].join(ValLat::Poisoned);
                        } else {
                            for entry in entries {
                                let inc = str_state[entry.value.index()];
                                r_changed |= str_state[r.index()].join(inc);
                            }
                        }
                        if r_changed {
                            wake_str_val(r, &mut str_wl);
                        }
                    }
                }
                Op::PutLexVar {
                    slot, value, kind, ..
                } if *kind != LexEnvKind::Patch => {
                    let inc = str_state[value.index()];
                    for &eid in lex_env.env_ids_at(iid) {
                        if lex_str
                            .entry((eid, *slot))
                            .or_insert(ValLat::Unvisited)
                            .join(inc)
                            && let Some(readers) = str_lex_readers_snode.get(&(eid, *slot))
                        {
                            for &rsn in readers {
                                str_wl.push(rsn);
                            }
                        }
                    }
                }
                Op::GetLexVar { slot, kind, .. } => {
                    if let Some(r) = inst.result {
                        let eids = lex_env.env_ids_at(iid);
                        let init_ok = tdz_guarded.contains(&r)
                            || same_block_lex_init.contains(&iid)
                            || eids
                                .iter()
                                .all(|&eid| init_lex_slots.contains(&(eid, *slot)));
                        let mut r_changed = false;
                        if *kind == LexEnvKind::Patch
                            || unmapped_lex_puts.contains(&(class_id, lex_kind_tag(*kind), *slot))
                            || eids.is_empty()
                            || !init_ok
                            || eids.iter().any(|&eid| !has_lex_put.contains(&(eid, *slot)))
                        {
                            r_changed |= str_state[r.index()].join(ValLat::Poisoned);
                        } else {
                            for &eid in eids {
                                let inc = lex_str
                                    .get(&(eid, *slot))
                                    .copied()
                                    .unwrap_or(ValLat::Unvisited);
                                r_changed |= str_state[r.index()].join(inc);
                            }
                        }
                        if r_changed {
                            wake_str_val(r, &mut str_wl);
                        }
                    }
                }
                Op::StoreModuleVar { index, value } => {
                    let sr = ModuleSlotRef {
                        class_id,
                        slot: *index,
                    };
                    let inc = str_state[value.index()];
                    if mod_str.entry(sr).or_insert(ValLat::Unvisited).join(inc)
                        && let Some(readers) = str_mod_readers_snode.get(&sr)
                    {
                        for &rsn in readers {
                            str_wl.push(rsn);
                        }
                    }
                }
                Op::LoadModuleVar { index, kind } => {
                    if let Some(r) = inst.result {
                        let slots: Vec<ModuleSlotRef> = if kind.is_local() {
                            vec![ModuleSlotRef {
                                class_id,
                                slot: *index,
                            }]
                        } else if let Some(t) = links.external_load(class_id, *index)
                            && !t.unresolved_external
                            && t.namespace_classes.is_empty()
                        {
                            t.slots.clone()
                        } else {
                            Vec::new()
                        };
                        let init_ok = tdz_guarded.contains(&r)
                            || (slots.iter().all(|sr| init_mod_slots.contains(sr))
                                && (!kind.is_local()
                                    || slots.iter().all(|&sr| local_mod_load_dominated(sr, iid))));
                        let mut r_changed = false;
                        if slots.is_empty()
                            || !init_ok
                            || slots.iter().any(|sr| {
                                !has_mod_store.contains(sr)
                                    || poisoned_mod_classes.contains(&sr.class_id)
                            })
                        {
                            r_changed |= str_state[r.index()].join(ValLat::Poisoned);
                        } else {
                            for sr in slots {
                                let inc = mod_str.get(&sr).copied().unwrap_or(ValLat::Unvisited);
                                r_changed |= str_state[r.index()].join(inc);
                            }
                        }
                        if r_changed {
                            wake_str_val(r, &mut str_wl);
                        }
                    }
                }
                Op::LoadProp { object, name } => {
                    if let Some(r) = inst.result {
                        let inc = if let Some(ns_inc) = ns_imports.eval_ns_str_load(
                            module,
                            links,
                            class_id,
                            iid,
                            r,
                            *object,
                            *name,
                            &tdz_guarded,
                            &init_mod_slots,
                            &has_mod_store,
                            &mod_str,
                            local_mod_load_dominated,
                        ) {
                            ns_inc
                        } else {
                            eval_carrier_prop_load(
                                module,
                                &must_carrier,
                                &disqualified_carriers,
                                &poisoned_carrier_props,
                                &indexed_mutated_carriers,
                                &has_carrier_init,
                                &init_sites_of_prop,
                                &init_cfgs,
                                &inst_pos,
                                &prop_str,
                                *object,
                                *name,
                                iid,
                            )
                        };
                        if str_state[r.index()].join(inc) {
                            wake_str_val(r, &mut str_wl);
                        }
                    }
                }
                Op::LoadPropDyn { object, key } => {
                    if let Some(r) = inst.result {
                        let inc = match const_string_sym(module, *key) {
                            Some(ksym) => eval_carrier_prop_load(
                                module,
                                &must_carrier,
                                &disqualified_carriers,
                                &poisoned_carrier_props,
                                &indexed_mutated_carriers,
                                &has_carrier_init,
                                &init_sites_of_prop,
                                &init_cfgs,
                                &inst_pos,
                                &prop_str,
                                *object,
                                ksym,
                                iid,
                            ),
                            None => ValLat::Poisoned,
                        };
                        if str_state[r.index()].join(inc) {
                            wake_str_val(r, &mut str_wl);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let str_converged = str_wl.is_empty();
    let mut const_str_vals = HashMap::new();
    if str_converged {
        for (vi, lat) in str_state.into_iter().enumerate() {
            if let ValLat::Const(sym) = lat {
                const_str_vals.insert(ValueId::new(vi as u32), sym);
            }
        }
    } else {
        // Conservative `!converged` soundness floor: discard all non-trivial
        // derived string facts and retain strictly direct `Const::String` /
        // `Op::LoadConst(String)` seeds so an early `Const("alpha")` wave can
        // never survive ahead of an unpropagated `Poisoned` wave.
        for (vi, val) in module.values.iter().enumerate() {
            if let ValueDef::Const(cid) = val.def
                && let Some(ConstView::String(sym)) = module.consts.get(cid)
            {
                const_str_vals.insert(ValueId::new(vi as u32), sym);
            }
        }
        for fd in &module.functions {
            if fd.is_external || fd.blocks.is_empty() {
                continue;
            }
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    if let Some(inst) = module.inst(iid)
                        && let Op::LoadConst(cid) = &inst.op
                        && let Some(r) = inst.result
                        && let Some(ConstView::String(sym)) = module.consts.get(*cid)
                    {
                        const_str_vals.insert(r, sym);
                    }
                }
            }
        }
    }

    ConstStringAnalysis::from_map(const_str_vals)
}

fn is_valid_same_block_carrier_init(
    inst_pos: &[Option<(FuncId, BlockId, u32, bool)>],
    init_calls_before: &HashMap<InstId, u32>,
    cs: InstId,
    store_iid: InstId,
) -> bool {
    let Some((_, cs_bb, cs_ord, cs_in_init)) = inst_pos.get(cs.index()).copied().flatten() else {
        return false;
    };
    let Some((_, st_bb, st_ord, st_in_init)) = inst_pos.get(store_iid.index()).copied().flatten()
    else {
        return false;
    };
    cs_in_init
        && st_in_init
        && cs_bb == st_bb
        && st_ord > cs_ord
        && init_calls_before.get(&cs) == init_calls_before.get(&store_iid)
}

#[expect(
    clippy::too_many_arguments,
    reason = "evaluates one LoadProp/LoadPropDyn against precomputed carrier dominance and property lattices"
)]
fn eval_carrier_prop_load(
    module: &Module,
    must_carrier: &[ValLat<InstId>],
    disqualified_carriers: &HashSet<InstId>,
    poisoned_carrier_props: &HashSet<(InstId, Sym)>,
    indexed_mutated_carriers: &HashSet<InstId>,
    has_carrier_init: &HashSet<(InstId, Sym)>,
    init_sites_of_prop: &PropInitSitesMap,
    init_cfgs: &HashMap<FuncId, InitCfgInfo>,
    inst_pos: &[Option<(FuncId, BlockId, u32, bool)>],
    prop_str: &HashMap<(InstId, Sym), ValLat<Sym>>,
    object: ValueId,
    prop: Sym,
    load_iid: InstId,
) -> ValLat<Sym> {
    let ValLat::Const(cs) = must_carrier
        .get(object.index())
        .copied()
        .unwrap_or(ValLat::Poisoned)
    else {
        return ValLat::Poisoned;
    };
    if disqualified_carriers.contains(&cs)
        || poisoned_carrier_props.contains(&(cs, prop))
        || !has_carrier_init.contains(&(cs, prop))
        || matches!(
            module.sym.resolve(prop),
            Some("__proto__" | "prototype" | "constructor")
        )
        || (indexed_mutated_carriers.contains(&cs) && is_numeric_prop_sym(module, prop))
    {
        return ValLat::Poisoned;
    }
    if let Some(init_sites) = init_sites_of_prop.get(&(cs, prop))
        && let Some((ld_fn, ld_bb, ld_ord, _)) = inst_pos.get(load_iid.index()).copied().flatten()
    {
        for &(st_fn, st_bb, st_ord) in init_sites {
            if ld_fn == st_fn {
                let dom_ok = if ld_bb == st_bb {
                    ld_ord > st_ord
                } else {
                    init_cfgs
                        .get(&st_fn)
                        .is_some_and(|cfg| cfg.strictly_dominates_block(st_bb, ld_bb))
                };
                if !dom_ok {
                    return ValLat::Poisoned;
                }
            }
        }
    }
    prop_str
        .get(&(cs, prop))
        .copied()
        .unwrap_or(ValLat::Poisoned)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;
    use erek_ir::FunctionKind;
    use erek_ir::consts::Const;
    use erek_ir::verify_module;

    #[test]
    fn ets_null_value_is_nullish_not_numeric_and_disqualifies_dyn_prop_carrier() {
        let mut m = mk_module();
        let f = add_func_named(&mut m, "func_main_0");
        m.func_mut(f).unwrap().modifiers =
            erek_ir::Modifiers::PUBLIC.union(erek_ir::Modifiers::STATIC);
        m.func_mut(f).unwrap().role = erek_ir::module::FuncRole::ModuleInit;
        let b = entry_of(&m, f);

        let ets_null = emit(&mut m, b, Op::EtsNullValue);
        let mov_null = emit(&mut m, b, Op::Mov { src: ets_null });
        let num_c = m.consts.push(Const::Int32(7));
        let num_v = emit(&mut m, b, Op::LoadConst(num_c));
        let null_c = m.consts.push(Const::Null);
        let null_v = emit(&mut m, b, Op::LoadConst(null_c));

        assert!(is_nullish_val(&m, ets_null));
        assert!(is_nullish_val(&m, mov_null));
        assert!(!is_definitely_numeric_const(&m, ets_null));
        assert!(!is_definitely_numeric_const(&m, mov_null));
        assert!(!is_definitely_numeric_const(&m, null_v));
        assert!(is_definitely_numeric_const(&m, num_v));

        // End-to-end carrier soundness: `carrier.null = "safe"` followed by
        // `carrier[EtsNullValue] = "overwritten"` mutates property `"null"`,
        // so `carrier.null` must NOT fold to `"safe"`.
        let carrier = alloc_object(&mut m, b);
        let null_prop = m.sym.intern("null");
        let safe_sym = m.sym.intern("safe");
        let safe_c = m.consts.push(Const::String(safe_sym));
        let safe_v = emit(&mut m, b, Op::LoadConst(safe_c));
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: carrier,
                name: null_prop,
                value: safe_v,
            },
        );
        let over_sym = m.sym.intern("overwritten");
        let over_c = m.consts.push(Const::String(over_sym));
        let over_v = emit(&mut m, b, Op::LoadConst(over_c));
        emit_void(
            &mut m,
            b,
            Op::StorePropDyn {
                object: carrier,
                key: ets_null,
                value: over_v,
            },
        );
        let loaded = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: carrier,
                name: null_prop,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(loaded),
            },
        );

        assert!(verify_module(&m).is_ok());

        let links = ModuleLinkTable::build(&m);
        let cs = ConstStringAnalysis::build(&m, &links);
        assert_eq!(
            cs.const_string_sym(&m, loaded),
            None,
            "StorePropDyn with EtsNullValue key overwrites property 'null' and must disqualify folding"
        );
    }

    #[test]
    fn peel_movs_and_hole_checks_handles_deep_chains_beyond_legacy_16_hop_cap() {
        // 1. Positive 24-hop verifier-valid `Mov` + `CheckCast` carrier chain.
        let mut m = Module::new();
        let fn_sym = m.sym.intern("deep_peel");
        let cls_sym = m.sym.intern("Lpkg/Slot;");
        let cls = ClassId::new(m.classes.len() as u32);
        m.classes
            .push(erek_ir::module::ClassData::new(cls_sym, cls_sym));

        let mut b = erek_ir::FuncBuilder::new(
            &mut m,
            fn_sym,
            FunctionKind::Function,
            erek_ir::Dialect::DynamicEcma,
            erek_ir::FrameAbi::DYNAMIC_DEFAULT,
            &[Ty::Any, Ty::Any, Ty::Any],
        );
        let root = b.const_str("deep_const");
        let mut cur = root;
        for step in 0..24 {
            cur = if step % 2 == 0 {
                b.emit_val(Op::Mov { src: cur }, Ty::Any)
            } else {
                b.emit_val(
                    Op::CheckCast {
                        val: cur,
                        target: cls,
                        non_null: false,
                    },
                    Ty::Any,
                )
            };
        }
        b.ret(Some(cur));
        let _ = b.finish();

        let report = verify_module(&m);
        assert!(
            report.is_ok(),
            "positive deep-peel module must pass verify_module: {:?}",
            report.errors
        );
        assert_eq!(peel_movs_and_hole_checks(&m, cur), root);

        // 2. Separate unverified module exercising defensive void-guard tolerance:
        //    `ThrowUndefinedIfHoleWithName` is peeled (`HOLE_GUARDS`), whereas
        //    `EtsNullCheck` stops peeling (`NULL_CHECK` is excluded).
        let mut unverified = Module::new();
        let u_fn_sym = unverified.sym.intern("unverified_void_guards");
        let var_sym = unverified.sym.intern("slot");
        let mut ub = erek_ir::FuncBuilder::new(
            &mut unverified,
            u_fn_sym,
            FunctionKind::Function,
            erek_ir::Dialect::DynamicEcma,
            erek_ir::FrameAbi::DYNAMIC_DEFAULT,
            &[Ty::Any, Ty::Any, Ty::Any],
        );
        let u_root = ub.const_str("guarded_const");
        let hole_guarded = ub.emit_val(
            Op::ThrowUndefinedIfHoleWithName {
                name: var_sym,
                value: u_root,
            },
            Ty::Any,
        );
        let hole_mov = ub.emit_val(Op::Mov { src: hole_guarded }, Ty::Any);
        let null_checked = ub.emit_val(Op::EtsNullCheck { val: hole_mov }, Ty::Any);
        let after_mov = ub.emit_val(Op::Mov { src: null_checked }, Ty::Any);
        ub.ret(Some(after_mov));
        let _ = ub.finish();

        assert!(!verify_module(&unverified).is_ok());
        assert_eq!(peel_movs_and_hole_checks(&unverified, hole_mov), u_root);
        assert_eq!(
            peel_movs_and_hole_checks(&unverified, after_mov),
            null_checked
        );
    }

    #[test]
    fn deep_mov_chain_ns_import_mutation_poisons_beyond_legacy_8_round_cap() {
        use erek_ir::module::{
            ClassData, ClassRole, EsModule, ExportDecl, ImportDecl, Modifiers, ModuleRecord,
            ModuleRecordKind, ModuleRequest,
        };

        let mut m = Module::new();
        let d_lib = m.sym.intern("Lcom.app/ns_lib;");
        let n_lib = m.sym.intern("com.app/ns_lib");
        let c_lib = ClassId::new(0);
        let mut cd_lib = ClassData::new(d_lib, n_lib);
        cd_lib.role = ClassRole::ModuleRecord;
        m.classes.push(cd_lib);

        let d_app = m.sym.intern("Lcom.app/ns_app;");
        let n_app = m.sym.intern("com.app/ns_app");
        let c_app = ClassId::new(1);
        let mut cd_app = ClassData::new(d_app, n_app);
        cd_app.role = ClassRole::ModuleRecord;
        m.classes.push(cd_app);

        let s_tok = m.sym.intern("TOKEN");
        let s_rel_lib = m.sym.intern("./ns_lib");
        m.add_module_record(ModuleRecord {
            name: n_lib,
            owner_class: Some(c_lib),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: Vec::new(),
                exports: vec![ExportDecl::Local {
                    local_name: s_tok,
                    export_name: s_tok,
                }],
                module_requests: Vec::new(),
            }),
        });
        m.add_module_record(ModuleRecord {
            name: n_app,
            owner_class: Some(c_app),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: vec![ImportDecl::Namespace {
                    local_name: s_rel_lib,
                    module_request: s_rel_lib,
                }],
                exports: Vec::new(),
                module_requests: vec![ModuleRequest {
                    specifier: s_rel_lib,
                    lazy: false,
                }],
            }),
        });

        let main_sym = m.sym.intern("func_main_0");
        let f_lib = FuncId::new(m.functions.len() as u32);
        let mut fd_lib =
            erek_ir::function::FunctionData::new(c_lib, main_sym, FunctionKind::Function);
        fd_lib.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        fd_lib.role = erek_ir::module::FuncRole::ModuleInit;
        m.functions.push(fd_lib);
        m.classes[c_lib.index()].methods.push(f_lib);
        let b_lib = add_block(&mut m, f_lib);
        for i in 0..3 {
            let _ = add_param(&mut m, f_lib, i);
        }
        let orig_v = load_string(&mut m, b_lib, "original_token");
        emit_void(
            &mut m,
            b_lib,
            Op::StoreModuleVar {
                index: 0,
                value: orig_v,
            },
        );
        emit_void(&mut m, b_lib, Op::Return { value: None });

        let f_app = FuncId::new(m.functions.len() as u32);
        let mut fd_app =
            erek_ir::function::FunctionData::new(c_app, main_sym, FunctionKind::Function);
        fd_app.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        fd_app.role = erek_ir::module::FuncRole::ModuleInit;
        m.functions.push(fd_app);
        m.classes[c_app.index()].methods.push(f_app);
        let b_app = add_block(&mut m, f_app);
        let mut app_params = Vec::new();
        for i in 0..4 {
            app_params.push(add_param(&mut m, f_app, i));
        }

        let ns0 = emit(&mut m, b_app, Op::GetModuleNamespace { index: 0 });
        let mut ns_cur = ns0;
        // 16-hop Mov chain (> legacy 8-round namespace alias closure cap!).
        for _ in 0..16 {
            ns_cur = emit(&mut m, b_app, Op::Mov { src: ns_cur });
        }
        // Mutating `ns_cur.TOKEN = dynamic_param` after 16 hops must poison `c_lib`!
        emit_void(
            &mut m,
            b_app,
            Op::StoreProp {
                object: ns_cur,
                name: s_tok,
                value: app_params[3],
            },
        );
        let loaded_ns_tok = emit(
            &mut m,
            b_app,
            Op::LoadProp {
                object: ns_cur,
                name: s_tok,
            },
        );
        emit_void(
            &mut m,
            b_app,
            Op::Return {
                value: Some(loaded_ns_tok),
            },
        );

        assert!(verify_module(&m).is_ok());

        let links = ModuleLinkTable::build(&m);
        let cs = ConstStringAnalysis::build(&m, &links);
        assert_eq!(
            cs.const_string_sym(&m, loaded_ns_tok),
            None,
            "namespace property mutation after 16-hop Mov chain must poison folding"
        );
    }

    #[test]
    fn deep_mov_chain_init_cfg_disqualifies_dyn_read_carrier_and_folds_clean_deep_iife() {
        let run_case = |with_dyn_read: bool| -> Option<String> {
            let mut m = mk_module();

            let iife_fid = add_func_named(&mut m, "enum_iife");
            m.func_mut(iife_fid).unwrap().modifiers =
                erek_ir::Modifiers::PUBLIC.union(erek_ir::Modifiers::STATIC);
            let mut iife_params = Vec::new();
            for i in 0..4 {
                iife_params.push(add_param(&mut m, iife_fid, i));
            }
            let b_iife = entry_of(&m, iife_fid);
            emit_void(
                &mut m,
                b_iife,
                Op::Return {
                    value: Some(iife_params[3]),
                },
            );

            let main_fid = add_func_named(&mut m, "func_main_0");
            m.func_mut(main_fid).unwrap().modifiers =
                erek_ir::Modifiers::PUBLIC.union(erek_ir::Modifiers::STATIC);
            m.func_mut(main_fid).unwrap().role = erek_ir::module::FuncRole::ModuleInit;
            let mut main_params = Vec::new();
            for i in 0..4 {
                main_params.push(add_param(&mut m, main_fid, i));
            }
            let b_main = entry_of(&m, main_fid);

            let carrier0 = alloc_object(&mut m, b_main);
            let mut carrier_cur = carrier0;
            // 16-hop Mov chain on `AllocObject` (> legacy 4-round `local_carrier_of` cap).
            for _ in 0..16 {
                carrier_cur = emit(&mut m, b_main, Op::Mov { src: carrier_cur });
            }

            let def_fn = emit(
                &mut m,
                b_main,
                Op::DefineFunc {
                    body: iife_fid,
                    env: erek_ir::EnvBase::Current,
                    captures: Vec::new(),
                    length: 1,
                },
            );
            let mut fn_cur = emit(&mut m, b_main, Op::AllocClosure { func: def_fn });
            // 16-hop Mov chain on `DefineFunc`/`AllocClosure` (> legacy 4-round `fn_wrappers` cap).
            for _ in 0..16 {
                fn_cur = emit(&mut m, b_main, Op::Mov { src: fn_cur });
            }
            let helper_sym = m.sym.intern("__init_helper");
            let dm_fn = emit(
                &mut m,
                b_main,
                Op::DefineMethod {
                    object: carrier0,
                    name: helper_sym,
                    func: fn_cur,
                    length: 1,
                },
            );
            if with_dyn_read {
                // Dynamic read through the 16-hop carrier alias exposes `__init_helper`
                // to arbitrary callers and MUST disqualify `enum_iife` as a closed IIFE!
                let dyn_fn = emit(
                    &mut m,
                    b_main,
                    Op::LoadPropDyn {
                        object: carrier_cur,
                        key: main_params[3],
                    },
                );
                let bad_arg = load_string(&mut m, b_main, "attacker_override");
                let _ = emit(
                    &mut m,
                    b_main,
                    Op::Call {
                        callee: dyn_fn,
                        this: Some(carrier_cur),
                        args: vec![bad_arg],
                        kind: erek_ir::CallKind::Dynamic,
                    },
                );
            }

            let good_arg = load_string(&mut m, b_main, "folded_iife_str");
            let call_res = emit(
                &mut m,
                b_main,
                Op::Call {
                    callee: dm_fn,
                    this: None,
                    args: vec![good_arg],
                    kind: erek_ir::CallKind::Dynamic,
                },
            );
            emit_void(
                &mut m,
                b_main,
                Op::Return {
                    value: Some(call_res),
                },
            );

            assert!(verify_module(&m).is_ok());
            let links = ModuleLinkTable::build(&m);
            let cs = ConstStringAnalysis::build(&m, &links);
            cs.const_string_sym(&m, iife_params[3])
                .and_then(|s| m.sym.resolve(s))
                .map(str::to_owned)
        };

        assert_eq!(
            run_case(false).as_deref(),
            Some("folded_iife_str"),
            "clean 16-hop wrapper + DefineMethod IIFE must fold constant parameter"
        );
        assert_eq!(
            run_case(true),
            None,
            "dynamic LoadPropDyn on 16-hop Mov alias of DefineMethod carrier must disqualify IIFE folding"
        );
    }

    #[test]
    fn deep_28_hop_carrier_and_lex_string_chains_never_return_unsound_alpha_even_under_budget_cut()
    {
        // Build a 28-hop lexical-slot chain (> legacy 20-round cap!) in reverse
        // function order (`hop_27 .. hop_0`) so each naive forward sweep would only
        // advance 1 hop, where hop 0 seeds `"alpha"` + carrier `{ key: "alpha" }`,
        // and hop 27 writes `"beta"` to the shared lexical slot AND mutates the
        // 28-hop carrier alias (`carrier_27.key = "beta"`).
        let build_28_hop_module = |conflict_at_leaf: bool| -> (Module, ValueId, ValueId) {
            let mut m = mk_module();
            let hops = 28usize;

            let mut hop_fns = Vec::with_capacity(hops);
            for h in (0..hops).rev() {
                let fid = add_func_named(&mut m, &format!("hop_fn_{h}"));
                m.func_mut(fid).unwrap().modifiers =
                    erek_ir::Modifiers::PUBLIC.union(erek_ir::Modifiers::STATIC);
                for p in 0..3 {
                    let _ = add_param(&mut m, fid, p);
                }
                hop_fns.push(fid);
            }
            hop_fns.reverse(); // `hop_fns[0]` is last in arena; `hop_fns[27]` is first!

            let root_fid = add_func_named(&mut m, "func_main_0");
            m.func_mut(root_fid).unwrap().modifiers =
                erek_ir::Modifiers::PUBLIC.union(erek_ir::Modifiers::STATIC);
            m.func_mut(root_fid).unwrap().role = erek_ir::module::FuncRole::ModuleInit;
            let mut root_params = Vec::new();
            for p in 0..4 {
                root_params.push(add_param(&mut m, root_fid, p));
            }
            let b_root = entry_of(&m, root_fid);
            let _root_env = emit(
                &mut m,
                b_root,
                Op::NewLexEnv {
                    parent: erek_ir::EnvBase::Current,
                    num_vars: (hops * 2 + 2) as u16,
                    kind: LexEnvKind::Plain,
                },
            );

            let key_sym = m.sym.intern("key");
            let alpha_sym = m.sym.intern("alpha");
            let k_cid = m.consts.push(Const::String(key_sym));
            let a_cid = m.consts.push(Const::String(alpha_sym));
            let shape = m
                .consts
                .push_object([erek_ir::consts::ObjectEntry::new(k_cid, a_cid)]);
            let carrier0 = emit(&mut m, b_root, Op::AllocObject { shape });
            let alpha_val = emit(&mut m, b_root, Op::LoadConst(a_cid));

            // Slot 0..hops: string relay; Slot hops..2*hops: carrier relay;
            // Slot 2*hops: final shared string sink!
            let final_str_slot = (hops * 2) as u16;
            emit_void(
                &mut m,
                b_root,
                Op::PutLexVar {
                    env: erek_ir::EnvBase::Current,
                    level: 0,
                    slot: 0,
                    value: alpha_val,
                    kind: LexEnvKind::Plain,
                },
            );
            emit_void(
                &mut m,
                b_root,
                Op::PutLexVar {
                    env: erek_ir::EnvBase::Current,
                    level: 0,
                    slot: hops as u16,
                    value: carrier0,
                    kind: LexEnvKind::Plain,
                },
            );
            emit_void(
                &mut m,
                b_root,
                Op::PutLexVar {
                    env: erek_ir::EnvBase::Current,
                    level: 0,
                    slot: final_str_slot,
                    value: alpha_val,
                    kind: LexEnvKind::Plain,
                },
            );

            for &hf in &hop_fns {
                let df = emit(
                    &mut m,
                    b_root,
                    Op::DefineFunc {
                        body: hf,
                        env: erek_ir::EnvBase::Current,
                        captures: Vec::new(),
                        length: 0,
                    },
                );
                let _ = emit(
                    &mut m,
                    b_root,
                    Op::Call {
                        callee: df,
                        this: None,
                        args: Vec::new(),
                        kind: CallKind::Direct,
                    },
                );
            }

            for (h, &hop_fn) in hop_fns.iter().enumerate() {
                let bh = entry_of(&m, hop_fn);
                let s_in = emit(
                    &mut m,
                    bh,
                    Op::GetLexVar {
                        env: erek_ir::EnvBase::Current,
                        level: 0,
                        slot: h as u16,
                        kind: LexEnvKind::Plain,
                    },
                );
                emit_void(
                    &mut m,
                    bh,
                    Op::ThrowUndefinedIfHoleWithName {
                        name: key_sym,
                        value: s_in,
                    },
                );
                let s_guarded = emit(&mut m, bh, Op::Mov { src: s_in });
                let c_in = emit(
                    &mut m,
                    bh,
                    Op::GetLexVar {
                        env: erek_ir::EnvBase::Current,
                        level: 0,
                        slot: (hops + h) as u16,
                        kind: LexEnvKind::Plain,
                    },
                );
                emit_void(
                    &mut m,
                    bh,
                    Op::ThrowUndefinedIfHoleWithName {
                        name: key_sym,
                        value: c_in,
                    },
                );
                let c_guarded = emit(&mut m, bh, Op::Mov { src: c_in });
                if h + 1 < hops {
                    emit_void(
                        &mut m,
                        bh,
                        Op::PutLexVar {
                            env: erek_ir::EnvBase::Current,
                            level: 0,
                            slot: (h + 1) as u16,
                            value: s_guarded,
                            kind: LexEnvKind::Plain,
                        },
                    );
                    emit_void(
                        &mut m,
                        bh,
                        Op::PutLexVar {
                            env: erek_ir::EnvBase::Current,
                            level: 0,
                            slot: (hops + h + 1) as u16,
                            value: c_guarded,
                            kind: LexEnvKind::Plain,
                        },
                    );
                } else if conflict_at_leaf {
                    let beta_val = load_string(&mut m, bh, "beta");
                    // Hop 27 overwrites `final_str_slot` with `"beta"` and mutates
                    // the 28-hop carrier alias `c_guarded.key = "beta"`.
                    emit_void(
                        &mut m,
                        bh,
                        Op::PutLexVar {
                            env: erek_ir::EnvBase::Current,
                            level: 0,
                            slot: final_str_slot,
                            value: beta_val,
                            kind: LexEnvKind::Plain,
                        },
                    );
                    emit_void(
                        &mut m,
                        bh,
                        Op::StoreProp {
                            object: c_guarded,
                            name: key_sym,
                            value: beta_val,
                        },
                    );
                } else {
                    emit_void(
                        &mut m,
                        bh,
                        Op::PutLexVar {
                            env: erek_ir::EnvBase::Current,
                            level: 0,
                            slot: final_str_slot,
                            value: s_guarded,
                            kind: LexEnvKind::Plain,
                        },
                    );
                }
                emit_void(&mut m, bh, Op::Return { value: None });
            }

            let read_str_raw = emit(
                &mut m,
                b_root,
                Op::GetLexVar {
                    env: erek_ir::EnvBase::Current,
                    level: 0,
                    slot: final_str_slot,
                    kind: LexEnvKind::Plain,
                },
            );
            emit_void(
                &mut m,
                b_root,
                Op::ThrowUndefinedIfHoleWithName {
                    name: key_sym,
                    value: read_str_raw,
                },
            );
            let read_str = emit(&mut m, b_root, Op::Mov { src: read_str_raw });
            let read_carrier_prop = emit(
                &mut m,
                b_root,
                Op::LoadProp {
                    object: carrier0,
                    name: key_sym,
                },
            );
            emit_void(
                &mut m,
                b_root,
                Op::Return {
                    value: Some(read_carrier_prop),
                },
            );
            assert!(verify_module(&m).is_ok());
            (m, read_str, read_carrier_prop)
        };

        // 1. Conflicting 28-hop chain (`"alpha"` at hop 0, `"beta"` at hop 27):
        //    MUST return `None` both at full convergence AND when forced to hit
        //    `!converged` via a tiny step budget (`max_worklist_steps = 12`).
        let (m_conflict, str_conflict, prop_conflict) = build_28_hop_module(true);
        let links_conflict = ModuleLinkTable::build(&m_conflict);
        let cs_full = ConstStringAnalysis::build(&m_conflict, &links_conflict);
        assert_eq!(
            cs_full.const_string_sym(&m_conflict, str_conflict),
            None,
            "28-hop conflicting lexical string write must never fold to alpha"
        );
        assert_eq!(
            cs_full.const_string_sym(&m_conflict, prop_conflict),
            None,
            "28-hop carrier property mutation must disqualify carrier folding"
        );

        let lex_conflict = StaticLexEnvIndex::build(&m_conflict, &links_conflict);
        let cs_capped = build_const_string_carriers(
            &m_conflict,
            &links_conflict,
            &lex_conflict,
            &HashMap::new(),
            &HashMap::new(),
            &HashSet::new(),
            12,
        );
        assert_eq!(
            cs_capped.const_string_sym(&m_conflict, str_conflict),
            None,
            "conservative !converged floor must discard early optimistic Const(\"alpha\")"
        );
        assert_eq!(
            cs_capped.const_string_sym(&m_conflict, prop_conflict),
            None,
            "conservative !converged floor must disqualify unconverged carriers"
        );

        // 2. Clean 28-hop chain (no conflict): worklist converges cleanly past 20 hops!
        let (m_clean, str_clean, prop_clean) = build_28_hop_module(false);
        let links_clean = ModuleLinkTable::build(&m_clean);
        let cs_clean = ConstStringAnalysis::build(&m_clean, &links_clean);
        assert_eq!(
            cs_clean
                .const_string_sym(&m_clean, str_clean)
                .and_then(|s| m_clean.sym.resolve(s)),
            Some("alpha")
        );
        assert_eq!(
            cs_clean
                .const_string_sym(&m_clean, prop_clean)
                .and_then(|s| m_clean.sym.resolve(s)),
            Some("alpha")
        );
    }

    #[test]
    fn slot_readers_finalize_sorts_dedups_and_handles_high_fanout_shared_slot_loads() {
        let mut readers: SlotReaders<u32> = SlotReaders::default();
        for id in [9, 9, 3, 7, 3, 1, 1, 5, 9, 0] {
            readers.push(42, id);
        }
        readers.push(7, 11);
        readers.push(7, 11);
        readers.finalize();
        assert_eq!(readers.get(&42), Some(&[0, 1, 3, 5, 7, 9][..]));
        assert_eq!(readers.get(&7), Some(&[11][..]));
        assert_eq!(readers.get(&99), None);

        // End-to-end 512-reader fanout on a single shared lexical carrier + property slot.
        let mut m = mk_module();
        let root_fid = add_func_named(&mut m, "func_main_0");
        m.func_mut(root_fid).unwrap().modifiers =
            erek_ir::Modifiers::PUBLIC.union(erek_ir::Modifiers::STATIC);
        m.func_mut(root_fid).unwrap().role = erek_ir::module::FuncRole::ModuleInit;
        for p in 0..3 {
            let _ = add_param(&mut m, root_fid, p);
        }
        let b_root = entry_of(&m, root_fid);
        let _ = emit(
            &mut m,
            b_root,
            Op::NewLexEnv {
                parent: erek_ir::EnvBase::Current,
                num_vars: 2,
                kind: LexEnvKind::Plain,
            },
        );
        let key_sym = m.sym.intern("shared_token");
        let val_sym = m.sym.intern("fanout_const_512");
        let k_cid = m.consts.push(Const::String(key_sym));
        let v_cid = m.consts.push(Const::String(val_sym));
        let shape = m
            .consts
            .push_object([erek_ir::consts::ObjectEntry::new(k_cid, v_cid)]);
        let carrier = emit(&mut m, b_root, Op::AllocObject { shape });
        let str_seed = emit(&mut m, b_root, Op::LoadConst(v_cid));
        emit_void(
            &mut m,
            b_root,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                value: carrier,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(
            &mut m,
            b_root,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 1,
                value: str_seed,
                kind: LexEnvKind::Plain,
            },
        );

        let mut prop_reads = Vec::with_capacity(512);
        let mut lex_reads = Vec::with_capacity(512);
        for _ in 0..512 {
            let c_ld = emit(
                &mut m,
                b_root,
                Op::GetLexVar {
                    env: erek_ir::EnvBase::Current,
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            prop_reads.push(emit(
                &mut m,
                b_root,
                Op::LoadProp {
                    object: c_ld,
                    name: key_sym,
                },
            ));
            lex_reads.push(emit(
                &mut m,
                b_root,
                Op::GetLexVar {
                    env: erek_ir::EnvBase::Current,
                    level: 0,
                    slot: 1,
                    kind: LexEnvKind::Plain,
                },
            ));
        }
        emit_void(&mut m, b_root, Op::Return { value: None });
        assert!(verify_module(&m).is_ok());

        let links = ModuleLinkTable::build(&m);
        let cs = ConstStringAnalysis::build(&m, &links);
        for &pr in &prop_reads {
            assert_eq!(cs.const_string_sym(&m, pr), Some(val_sym));
        }
        for &lr in &lex_reads {
            assert_eq!(cs.const_string_sym(&m, lr), Some(val_sym));
        }
    }
}
