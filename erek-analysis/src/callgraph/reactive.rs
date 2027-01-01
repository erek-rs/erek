//! Engine-neutral pre-indexed reactive component, prototype accessor, wrapper
//! cell, context provider/consumer, and storage channel model.
//!
//! [`ReactiveModelIndex`] is a 100% monomorphic (`0` `dyn Trait`) dense lookup
//! table consumed by `ClassHierarchyIndex`, [`super::ClosedDispatchIndex`],
//! and Rung-2 PTA (`crate::dataflow::pta`).
//!
//! - By default, [`ReactiveModelIndex::from_es_accessors`] harvests standard
//!   ECMAScript `DefineClass` / `DefineSendableClass` inline getters/setters
//!   and `Cls.prototype` / `Cls` `DefineGetterSetterByValue` accessor attachments.
//! - External domain crates populate the reactive wrapper, context channel,
//!   and storage channel tables directly without introducing framework
//!   identifiers or virtual dispatch into `erek-analysis`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use erek_ir::collections::{BitSet, DetHashMap, DetHashSet, Worklist};
use erek_ir::op::ClassMemberValue;
use erek_ir::query::{CarrierPolicy, ConstPropKey, ValueRoots, resolve_const_prop_key};
use erek_ir::{
    BlockId, CallKind, ClassId, ConstId, ConstView, FuncId, FunctionKind, InstId, LexEnvKind,
    LitMethodKind, Module, Op, Sym, ValueDef, ValueId,
};

use crate::dataflow::callable::{ParamBinding, classify_dyn_prop_key, param_binding};
use crate::dataflow::const_strings::{
    AccessorKey, AccessorPair, ConstStringAnalysis, Placement, is_definitely_pure_primitive_val,
    is_nullish_val,
};
use crate::dataflow::heap::{FieldKey, peel_movs};
use crate::dataflow::lex_env::StaticLexEnvIndex;
use crate::dataflow::slot_flow::{May, MayDomain, SlotFlow, SlotFlowBuilder};
use crate::module_link::ModuleLinkTable;

/// Sentinel [`Sym`] representing dynamic (non-constant-string) context channel
/// provider aliases in Rung-2 PTA so dynamic providers flow through a dedicated
/// wildcard channel rather than collapsing unrelated consumers to `Obj::Unknown`.
pub const DYNAMIC_CONTEXT_CHANNEL_SYM: Sym = Sym::new(u32::MAX);

/// Dense identifier for an application-level or instance-scoped key-value
/// storage or event channel domain (`0..ChannelDomain::MAX_DOMAINS`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ChannelDomain(u8);

impl Default for ChannelDomain {
    #[inline]
    fn default() -> Self {
        Self::DOMAIN_0
    }
}

impl ChannelDomain {
    /// Maximum number of disjoint channel domains (`16`).
    pub const MAX_DOMAINS: usize = 16;

    /// Total number of pre-indexed disjoint channel domains (`16`).
    pub const COUNT: usize = Self::MAX_DOMAINS;

    /// Primary singleton/global storage channel domain (`0`).
    pub const DOMAIN_0: Self = Self(0);

    /// Secondary handle/scoped storage channel domain (`1`).
    pub const DOMAIN_1: Self = Self(1);

    /// Tertiary event/storage channel domain (`2`).
    pub const DOMAIN_2: Self = Self(2);

    /// Quaternary handle/scoped storage channel domain (`3`).
    pub const DOMAIN_3: Self = Self(3);

    /// Ordered array of all pre-indexed channel domains (`0..16`).
    pub const ALL: [Self; Self::MAX_DOMAINS] = [
        Self(0),
        Self(1),
        Self(2),
        Self(3),
        Self(4),
        Self(5),
        Self(6),
        Self(7),
        Self(8),
        Self(9),
        Self(10),
        Self(11),
        Self(12),
        Self(13),
        Self(14),
        Self(15),
    ];

    /// Construct a [`ChannelDomain`] if `(raw as usize) < Self::MAX_DOMAINS`.
    #[must_use]
    #[inline]
    pub const fn new(raw: u8) -> Option<Self> {
        if (raw as usize) < Self::MAX_DOMAINS {
            Some(Self(raw))
        } else {
            None
        }
    }

    /// Underlying dense `u8` domain identifier (`0..16`).
    #[must_use]
    #[inline]
    pub const fn raw(self) -> u8 {
        self.0
    }

    /// Zero-based dense array index (`0..ChannelDomain::COUNT`).
    #[must_use]
    #[inline]
    pub const fn idx(self) -> usize {
        self.0 as usize
    }
}

/// Deterministic dynamic allocator mapping named storage or event channels onto
/// [`ChannelDomain`] slots (`0..ChannelDomain::MAX_DOMAINS`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChannelRegistry {
    by_name: BTreeMap<String, ChannelDomain>,
    names: Vec<String>,
}

impl ChannelRegistry {
    /// Construct an empty [`ChannelRegistry`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            by_name: BTreeMap::new(),
            names: Vec::new(),
        }
    }

    /// Register `name` in the next free [`ChannelDomain`] slot (`0..16`), or
    /// return its existing [`ChannelDomain`] if `name` was already registered.
    ///
    /// Returns `None` only when `name` is not yet registered and all
    /// [`ChannelDomain::MAX_DOMAINS`] slots are already occupied.
    pub fn register(&mut self, name: &str) -> Option<ChannelDomain> {
        if let Some(&dom) = self.by_name.get(name) {
            return Some(dom);
        }
        if self.names.len() >= ChannelDomain::MAX_DOMAINS {
            return None;
        }
        let dom = ChannelDomain(self.names.len() as u8);
        self.names.push(name.to_owned());
        self.by_name.insert(name.to_owned(), dom);
        Some(dom)
    }

    /// Look up the [`ChannelDomain`] previously assigned to `name`.
    #[must_use]
    pub fn lookup(&self, name: &str) -> Option<ChannelDomain> {
        self.by_name.get(name).copied()
    }

    /// Look up the registered name of `domain`, if allocated in this registry.
    #[must_use]
    pub fn name_of(&self, domain: ChannelDomain) -> Option<&str> {
        self.names.get(domain.idx()).map(String::as_str)
    }

    /// Number of allocated [`ChannelDomain`] slots (`0..=ChannelDomain::MAX_DOMAINS`).
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.names.len()
    }

    /// Whether zero [`ChannelDomain`] slots have been allocated.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    /// Iterate over allocated `(name, domain)` pairs in deterministic registration order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, ChannelDomain)> {
        self.names
            .iter()
            .enumerate()
            .map(|(idx, name)| (name.as_str(), ChannelDomain(idx as u8)))
    }
}

/// Threshold policy controlling when Rung-2 PTA switches catch-all or dynamic-key
/// storage channel writes to O(1) lazy canary objects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChannelCanaryPolicy {
    /// Maximum exact catch-all write sites per domain before activating the catch-all canary.
    pub max_exact_catchall_writes: usize,
    /// Maximum exact dynamic-key write pressure per domain before activating the wildcard canary.
    pub max_exact_wildcard_writes: usize,
}

impl Default for ChannelCanaryPolicy {
    fn default() -> Self {
        Self {
            max_exact_catchall_writes: 64,
            max_exact_wildcard_writes: 8,
        }
    }
}

/// Classification of a reactive wrapper cell constructed at a call site.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReactiveWrapperKind {
    /// Component-local reactive state wrapper cell.
    ObservedLocal,
    /// One-way parent-to-child synced reactive wrapper cell.
    SynchedOneWay,
    /// Two-way bidirectional parent-child reactive wrapper cell.
    SynchedTwoWay,
    /// Nested observed-object reference wrapper cell.
    SynchedObjectLink,
    /// Context-provided reactive wrapper cell bound to `alias`.
    ContextConsume {
        /// Interned provider/consumer alias symbol.
        alias: Sym,
    },
    /// Storage-channel-backed reactive wrapper cell.
    ChannelBacked,
}

/// Prototype getter/setter bridge forwarding `this.<prop>` to
/// `this.<backing_prop>.get()` / `this.<backing_prop>.set(v)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReactiveAccessorBridge {
    /// Defining `Op::DefineClass` / `Op::DefineSendableClass` site.
    pub class_site: InstId,
    /// Public property name.
    pub prop: Sym,
    /// Backing wrapper field on `this`.
    pub backing_prop: Sym,
    /// Getter function body.
    pub getter: FuncId,
    /// Optional setter function body.
    pub setter: Option<FuncId>,
    /// Whether the getter unwraps raw proxy objects on read.
    pub unwraps_observed: bool,
}

/// Indexed reactive wrapper creation call site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WrapperCallSite {
    /// Enclosing function containing the call site.
    pub func: FuncId,
    /// Reactive wrapper category.
    pub kind: ReactiveWrapperKind,
    /// Optional initial value SSA operand.
    pub init_arg: Option<ValueId>,
    /// Optional backing [`ChannelDomain`] when `kind == ReactiveWrapperKind::ChannelBacked`.
    pub channel_domain: Option<ChannelDomain>,
    /// Optional raw key operand when backed by a storage channel.
    pub channel_key_val: Option<ValueId>,
    /// Optional resolved constant-string key symbol when backed by a storage channel.
    pub channel_key: Option<Sym>,
    /// Whether writes through the wrapper propagate back to its parent/channel.
    pub channel_two_way: bool,
}

/// Indexed context-channel provider registration site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextProvideSite {
    /// Call instruction site.
    pub call_inst: InstId,
    /// Enclosing function.
    pub func: FuncId,
    /// Resolved alias symbol (or [`DYNAMIC_CONTEXT_CHANNEL_SYM`] when dynamic).
    pub alias: Sym,
    /// Provided wrapper or value operand.
    pub value: ValueId,
}

/// Operation performed by a method call on a reactive wrapper cell (`w.get()`, `w.set(v)`, …).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WrapperMethodOp {
    /// Read the wrapped value (`get` / `getUnmonitored`).
    Get,
    /// Overwrite the wrapped value (`set(v)` / `reset(v)`).
    Set(ValueId),
    /// Pure bookkeeping lifecycle no-op returning `undefined`/primitive.
    LifecycleNoop,
}

/// Indexed candidate reactive wrapper method call (`recv.<op>(...)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WrapperMethodSite {
    /// Enclosing function.
    pub func: FuncId,
    /// Property-load instruction producing the callee.
    pub load_inst: InstId,
    /// Peeled receiver SSA value.
    pub recv: ValueId,
    /// Wrapper method operation.
    pub op: WrapperMethodOp,
}

/// Attached getter/setter record on a `DefineClass` / `DefineSendableClass` site.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AttachedClassAccessor {
    /// Explicit `Op::DefineGetterSetterByValue` instruction (`None` for inline `DefineClass` members).
    pub attach_inst: Option<InstId>,
    /// Defining class instruction site.
    pub class_site: InstId,
    /// `true` when attached to the constructor (`static`), `false` when attached to `prototype`.
    pub is_static: bool,
    /// Property name symbol.
    pub prop: Sym,
    /// Optional getter function body.
    pub getter: Option<FuncId>,
    /// Optional setter function body.
    pub setter: Option<FuncId>,
}

/// Indexed data-source iteration call site (`dataSource` + item/key generator callbacks).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataSourceIterCall {
    /// Data-source object operand.
    pub data_source: ValueId,
    /// Item/key generator callback operands.
    pub generators: Box<[ValueId]>,
}

/// Method role on a reactive data-source object consumed by [`DataSourceIterCall`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DataSourceMethodKind {
    /// Returns an element for a given index (`getData(idx)`).
    GetData,
    /// Returns an integer element count (`totalCount()`).
    TotalCount,
    /// Receives a framework data-change listener proxy (`registerDataChangeListener(listener)`).
    RegisterListener,
    /// Detaches a framework data-change listener proxy (`unregisterDataChangeListener(listener)`).
    UnregisterListener,
}

/// Indexed property-watch registration call (`recv.<watch>(prop, cb)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeclareWatchCall {
    /// Peeled component `this` receiver operand.
    pub recv: ValueId,
    /// Watch callback name or closure operand.
    pub cb: ValueId,
}

/// Indexed reactive component render-closure call site.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ViewRenderCall {
    /// Component creation render closure (`cb(elmtId, isInitialRender)`) with optional child class.
    ObserveComponent {
        /// Render callback operand.
        cb: ValueId,
        /// Optional child component constructor operand.
        view_class: Option<ValueId>,
    },
    /// Conditional branch update closure (`cb()`).
    IfElseBranch {
        /// Branch callback operand.
        cb: ValueId,
    },
    /// Multi-callback reactive lifecycle/event registration call (`cbs` invoked with primitive/event args).
    Callbacks {
        /// Registered callback operands invoked by the host runtime.
        cbs: Box<[ValueId]>,
    },
    /// Array iteration update call (`arr` elements passed to `generators`).
    ForEachUpdate {
        /// Source array operand.
        arr: ValueId,
        /// Item/key generator closures.
        generators: Box<[ValueId]>,
    },
    /// Array iteration update call passing a wrapper object `{ [wrap_field]: element }` to `generators`.
    ForEachWrappedUpdate {
        /// Source array operand.
        arr: ValueId,
        /// Wrapper property symbol holding the yielded array element.
        wrap_field: Sym,
        /// Generator closures receiving `{ [wrap_field]: element }` as formal `0`.
        generators: Box<[ValueId]>,
    },
}

/// Indexed reactive parameter synchronization call (`recv.initParam(prop, value)` / `updateParam`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ViewParamSyncCall {
    /// Component receiver operand.
    pub recv: ValueId,
    /// Resolved constant property symbol (`None` when dynamic).
    pub prop: Option<Sym>,
    /// Assigned parameter value operand.
    pub value: ValueId,
}

/// Statically classified storage-channel API call site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelApiCall {
    /// Write `value` into `(domain, key)` (`None` = dynamic wildcard key).
    Write {
        /// Target storage channel domain.
        domain: ChannelDomain,
        /// Optional resolved constant key symbol.
        key: Option<Sym>,
        /// Written value operand.
        value: ValueId,
    },
    /// Read from `(domain, key)` (`None` = catch-all read across all keys in `domain`).
    Read {
        /// Source storage channel domain.
        domain: ChannelDomain,
        /// Optional resolved constant key symbol.
        key: Option<Sym>,
    },
    /// Obtain a shared storage-handle object bound to `domain`.
    SharedHandle {
        /// Bound storage channel domain.
        domain: ChannelDomain,
    },
    /// Allocate a storage-handle instance bound to `domain` with optional initial property bag.
    NewHandle {
        /// Bound storage channel domain.
        domain: ChannelDomain,
        /// Optional initial object operand whose properties seed `domain`.
        init_obj: Option<ValueId>,
    },
    /// Returns an iterator/array of string keys without yielding user heap objects.
    Keys,
    /// Pure boolean/number/void query or deletion (`has`, `delete`, `clear`, `size`).
    PrimitiveNoop,
}

/// Operation performed by a candidate dynamic storage-handle method call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CandChannelOp {
    /// Write `value` into `key` (`None` = dynamic wildcard key).
    Write {
        /// Optional resolved constant key symbol.
        key: Option<Sym>,
        /// Written value operand.
        value: ValueId,
    },
    /// Read from `key` (`None` = catch-all read).
    Read {
        /// Optional resolved constant key symbol.
        key: Option<Sym>,
    },
    /// Create a storage-backed reactive wrapper cell for `key`.
    Wrapper {
        /// Optional resolved constant key symbol.
        key: Option<Sym>,
        /// Optional default/initial value operand.
        init_arg: Option<ValueId>,
        /// Whether wrapper mutations write back to the channel.
        two_way: bool,
    },
    /// Returns string keys only.
    Keys,
    /// Returns a primitive/void result without escaping heap arguments.
    PrimitiveNoop,
}

/// Candidate `recv.<method>(...)` call site resolved dynamically when `recv`
/// flows a storage-handle object in Rung-2 PTA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CandChannelHandleCall {
    /// Enclosing function.
    pub func: FuncId,
    /// Target storage channel domain when `recv` is a handle of this domain.
    pub domain: ChannelDomain,
    /// Property-load instruction producing the callee.
    pub load_inst: InstId,
    /// Peeled receiver SSA value.
    pub recv: ValueId,
    /// Invoked method symbol.
    pub method_sym: Sym,
    /// Storage operation kind.
    pub op: CandChannelOp,
}

/// Lifecycle method entry declared directly on a reactive component class site.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ViewLifecycleEntry {
    /// Method property symbol on the class prototype.
    pub prop: Sym,
    /// Lifecycle method function body.
    pub func: FuncId,
    /// Whether formal parameter `0` receives a component parameter bag object.
    pub takes_params_obj: bool,
}

/// Effective unshadowed lifecycle method resolved along a reactive component's
/// internal superclass chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LifecycleMethod {
    /// Lifecycle method function body.
    pub func: FuncId,
    /// Whether formal parameter `0` receives a component parameter bag object.
    pub takes_params_obj: bool,
}

/// Recognized reactive prototype getter body forwarding `this.<prop>` to
/// `this.<backing_prop>.get()` (or `.getUnmonitored()`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RecognizedReactiveGetter {
    /// Backing wrapper field symbol on `this`.
    pub backing_prop: Sym,
    /// Whether the getter unwraps raw proxy objects before returning.
    pub unwraps_observed: bool,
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

/// Internal reactive accessor, prototype-escape, and uncertain-call tables owned
/// by [`ReactiveModelIndex`].
#[derive(Clone, Debug, Default)]
pub struct ReactiveMemberIndex {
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

impl ReactiveMemberIndex {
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

    pub(crate) fn extend_from(&mut self, other: Self) {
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

    #[must_use]
    pub(crate) fn approx_heap_bytes(&self) -> u64 {
        let may_own_slot = (std::mem::size_of::<(InstId, Sym)>() + 1) as u64;
        let unc_call_slot = (std::mem::size_of::<InstId>() + 1) as u64;
        let multi_acc_slot = (std::mem::size_of::<(AccessorKey, MultiAccessorPair)>() + 1) as u64;
        let mut base = (self.may_own_non_bridge_inst_members.capacity() as u64)
            .saturating_mul(may_own_slot)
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

/// Whole-module pre-indexed reactive model consumed monomorphically (`0` `dyn Trait`)
/// by call-graph, closed-dispatch, and Rung-2 pointer analysis without
/// embedding framework-specific dispatch rules in solver hot loops.
#[derive(Clone, Debug, Default)]
pub struct ReactiveModelIndex {
    /// `DefineClass` / `DefineSendableClass` sites extending a reactive view base class.
    pub reactive_view_classes: HashSet<InstId>,
    /// `DefineClass` / `DefineSendableClass` sites extending an external host lifecycle base class.
    pub sdk_lifecycle_classes: HashSet<InstId>,
    /// `DefineClass` / `DefineSendableClass` sites decorated as reactive observed models.
    pub observed_classes: HashSet<InstId>,
    /// Constructors, methods, accessors, and nested closures belonging to `reactive_view_classes`.
    pub view_related_funcs: HashSet<FuncId>,
    /// Subset of `reactive_view_classes` whose constructor value escapes to unknown callers.
    pub escaped_view_classes: HashSet<InstId>,
    /// Constructor `FuncId` → defining `DefineClass` / `DefineSendableClass` site.
    pub ctor_to_class_site: HashMap<FuncId, InstId>,
    /// Internal subclass `DefineClass` site → internal superclass `DefineClass` site.
    pub class_super_site: HashMap<InstId, InstId>,
    /// `(class_site, public_prop)` → [`ReactiveAccessorBridge`].
    pub bridges_by_class_prop: HashMap<(InstId, Sym), ReactiveAccessorBridge>,
    /// `class_site` → ordered [`ReactiveAccessorBridge`] list.
    pub bridges_by_class: BTreeMap<InstId, Vec<ReactiveAccessorBridge>>,
    /// `(class_site, prop)` pairs defining an own non-bridge instance method or accessor.
    pub own_non_bridge_inst_members: HashSet<(InstId, Sym)>,
    /// Property symbols written to an uncertain/saturated prototype (`may_unknown || saturated`),
    /// shadowing inherited bridges across all classes in `O(1)`.
    pub global_own_non_bridge_inst_member_syms: HashSet<Sym>,
    /// `DefineClass` / `DefineSendableClass` sites with an opaque or dynamic non-static
    /// member/prototype property write that may shadow any interned [`Sym`].
    pub opaque_inst_member_classes: HashSet<InstId>,
    /// Whether an uncertain/saturated prototype (`may_unknown || saturated`) received an
    /// opaque or dynamic non-static property write, shadowing inherited bridges in `O(1)`.
    pub global_opaque_inst_members: bool,
    /// All inline and prototype/static `DefineGetterSetterByValue` class accessors.
    pub class_accessors: Vec<AttachedClassAccessor>,
    /// `class_site` → slice of [`AttachedClassAccessor`] entries.
    pub accessors_by_class: HashMap<InstId, Box<[AttachedClassAccessor]>>,
    /// `(class_site, is_static, prop)` → non-bridge `(getter, setter)` pair.
    pub accessor_lookup: HashMap<AccessorKey, AccessorPair>,
    /// `DefineGetterSetterByValue` instructions proven to attach sealed class accessors.
    pub sealed_accessor_attach_insts: HashSet<InstId>,
    /// Call site → [`WrapperCallSite`].
    pub wrapper_calls: BTreeMap<InstId, WrapperCallSite>,
    /// Call site → statically resolved [`ChannelApiCall`].
    pub channel_api_calls: BTreeMap<InstId, ChannelApiCall>,
    /// Call site → candidate dynamic [`CandChannelHandleCall`].
    pub cand_channel_handle_calls: BTreeMap<InstId, CandChannelHandleCall>,
    /// `LoadProp` site → peeled receiver `ValueId` for candidate handle method calls.
    pub cand_channel_handle_loads: HashMap<InstId, ValueId>,
    /// Method name symbols belonging to storage-handle APIs.
    pub channel_handle_method_syms: HashSet<Sym>,
    /// `LoadProp` sites loading an instance-bound storage handle on a reactive view (`InstId -> ChannelDomain`).
    pub view_channel_handle_loads: HashMap<InstId, ChannelDomain>,
    /// Per-domain list of functions performing any write (static or dynamic key) to that domain.
    pub all_channel_writer_funcs: [Box<[FuncId]>; ChannelDomain::COUNT],
    /// Per-domain list of functions performing dynamic-key writes to that domain.
    pub dyn_channel_writer_funcs: [Box<[FuncId]>; ChannelDomain::COUNT],
    /// Per-domain map `key_sym -> writer functions` for constant-key channel writes.
    pub channel_writer_funcs_by_key: [HashMap<Sym, Box<[FuncId]>>; ChannelDomain::COUNT],
    /// Per-domain flag indicating at least one dynamic/catch-all read exists in the module.
    pub has_any_dyn_channel_read: [bool; ChannelDomain::COUNT],
    /// Per-domain total static + dynamic write site count.
    pub channel_write_site_count: [usize; ChannelDomain::COUNT],
    /// Per-domain dynamic-key write site count.
    pub dyn_channel_write_site_count: [usize; ChannelDomain::COUNT],
    /// `Op::LoadSuper` instructions targeting known external SDK base methods.
    pub sdk_super_method_loads: HashSet<InstId>,
    /// `super.<method>(...)` call sites on known external SDK bases (`true` = returns `this`/primitive).
    pub sdk_super_calls: HashMap<InstId, bool>,
    /// Call site → [`ContextProvideSite`].
    pub provide_calls_by_inst: BTreeMap<InstId, ContextProvideSite>,
    /// Provider alias `Sym` → [`ContextProvideSite`] list.
    pub providers_by_alias: BTreeMap<Sym, Vec<ContextProvideSite>>,
    /// Whether any context provider registration had a non-constant alias.
    pub has_dynamic_provide_alias: bool,
    /// Call site → [`WrapperMethodSite`].
    pub wrapper_method_calls: BTreeMap<InstId, WrapperMethodSite>,
    /// `LoadProp` site → peeled receiver `ValueId` for candidate wrapper method calls.
    pub wrapper_method_loads: HashMap<InstId, ValueId>,
    /// Call site → inner argument `ValueId` for raw-proxy unwrapping helpers.
    pub get_raw_object_calls: BTreeMap<InstId, ValueId>,
    /// Identity class-decorator call sites (`Cls2 = Decorator(Cls)`).
    pub observed_decorator_calls: HashSet<InstId>,
    /// Root component registration call sites (`loadDocument(new Page(...))`, …).
    pub root_registration_calls: HashSet<InstId>,
    /// Zero-arg route factory functions invoked by router registrations.
    pub route_factory_funcs: HashSet<FuncId>,
    /// Harmless compiler-emitted prototype polyfill `Reflect.set` call sites.
    pub polyfill_reflect_set_calls: HashSet<InstId>,
    /// Immediate callback-invoking animation/transition helpers (`call_inst -> (param_obj, cb)`).
    pub animate_to_calls: HashMap<InstId, (ValueId, ValueId)>,
    /// Data-source iteration call sites (`call_inst -> DataSourceIterCall`).
    pub data_source_calls: HashMap<InstId, DataSourceIterCall>,
    /// Property-watch registration call sites (`call_inst -> DeclareWatchCall`).
    pub declare_watch_calls: HashMap<InstId, DeclareWatchCall>,
    /// Reactive render-closure call sites (`call_inst -> ViewRenderCall`).
    pub view_render_calls: HashMap<InstId, ViewRenderCall>,
    /// Reactive parameter-sync call sites (`call_inst -> ViewParamSyncCall`).
    pub view_param_sync_calls: HashMap<InstId, ViewParamSyncCall>,
    /// Confirmed void/primitive bookkeeping calls on reactive component `this`.
    pub bookkeeping_calls: HashSet<InstId>,
    /// Candidate dynamic bookkeeping calls resolved when the receiver is a reactive component.
    pub cand_bookkeeping_calls: HashSet<InstId>,
    /// `LoadProp` site → peeled receiver `ValueId` for reactive view SDK method loads.
    pub view_method_loads: HashMap<InstId, ValueId>,
    /// Method symbols recognized as pure reactive component bookkeeping no-ops.
    pub bookkeeping_syms: HashSet<Sym>,
    /// `class_site` → [`ViewLifecycleEntry`] lifecycle methods on reactive views.
    pub view_lifecycle_methods: HashMap<InstId, Vec<ViewLifecycleEntry>>,
    /// Call sites returning the singleton subscriber-registry object.
    pub subscriber_registry_get_calls: HashSet<InstId>,
    /// Pure no-op method symbols on the singleton subscriber-registry object.
    pub subscriber_registry_noop_syms: HashSet<Sym>,
    /// Interned `onFinish` callback property symbols for `animate_to_calls`.
    pub on_finish_syms: Box<[Sym]>,
    /// Interned `(method_sym, DataSourceMethodKind)` pairs for `data_source_calls`.
    pub data_source_method_syms: Box<[(Sym, DataSourceMethodKind)]>,
    /// Interned listener callback method symbols on data-change listener proxies.
    pub listener_method_syms: HashSet<Sym>,
    /// Host-injected instance property symbols excluded from closed-field provenance.
    pub host_injected_inst_props: HashSet<Sym>,
    /// Prototype/instance property symbols potentially defined by `sdk_lifecycle_classes` bases.
    pub host_lifecycle_base_props: HashSet<Sym>,
    /// Backing wrapper property symbols independently proven by the platform model
    /// to have zero inherited setters or non-writable descriptors on `ReactiveView`
    /// SDK base prototypes (so `Op::StoreProp` `[[Set]]` definitely creates an own
    /// data property on `ReactiveView` instances).
    pub reactive_view_setter_free_props: HashSet<Sym>,
    /// Additional unharnessed component entry functions marked externally invocable when no harness is present.
    pub lifecycle_entry_funcs: Vec<FuncId>,
    /// Dynamic named channel registry mapping logical channel names onto [`ChannelDomain`] slots.
    pub channel_registry: ChannelRegistry,
    /// Whole-module constant-string carrier table.
    pub const_strings: ConstStringAnalysis,
    /// Internal reactive accessor, prototype-escape, and uncertain-call tables.
    pub member_index: ReactiveMemberIndex,
}

const MAX_CARRIER_CLS_SITES: usize = 32;

fn index_inst_props_by_class(set: &HashSet<(InstId, Sym)>) -> DetHashMap<InstId, Box<[Sym]>> {
    if set.is_empty() {
        return DetHashMap::default();
    }
    let mut pairs: Vec<(InstId, Sym)> = set.iter().copied().collect();
    pairs.sort_unstable();
    let mut out: DetHashMap<InstId, Box<[Sym]>> = DetHashMap::default();
    let mut start = 0;
    while start < pairs.len() {
        let cls_site = pairs[start].0;
        let mut end = start + 1;
        while end < pairs.len() && pairs[end].0 == cls_site {
            end += 1;
        }
        let props: Box<[Sym]> = pairs[start..end].iter().map(|&(_, sym)| sym).collect();
        out.insert(cls_site, props);
        start = end;
    }
    out
}

fn dedup_arc_funcs(funcs: Arc<[FuncId]>) -> Arc<[FuncId]> {
    if funcs.len() <= 1 {
        return funcs;
    }
    let mut seen = DetHashSet::default();
    seen.reserve(funcs.len());
    if funcs.iter().all(|&f| seen.insert(f)) {
        return funcs;
    }
    seen.clear();
    let mut out = Vec::with_capacity(funcs.len());
    for &f in funcs.iter() {
        if seen.insert(f) {
            out.push(f);
        }
    }
    Arc::from(out)
}

#[inline]
fn first_distinct_func(deduped: &[FuncId], excluded: Option<FuncId>) -> Option<FuncId> {
    match deduped.first().copied() {
        Some(first) if Some(first) == excluded => deduped.get(1).copied(),
        other => other,
    }
}

#[derive(Default)]
struct SharedGroupFuncSets {
    getters: Vec<DetHashSet<FuncId>>,
    setters: Vec<DetHashSet<FuncId>>,
}

impl SharedGroupFuncSets {
    fn build(groups: &[SharedAccessorGroup]) -> Self {
        if groups.is_empty() {
            return Self::default();
        }
        let mut getters = Vec::with_capacity(groups.len());
        let mut setters = Vec::with_capacity(groups.len());
        for grp in groups {
            let mut gs = DetHashSet::default();
            gs.reserve(grp.getters.len());
            for &g in grp.getters.iter() {
                gs.insert(g);
            }
            getters.push(gs);

            let mut ss = DetHashSet::default();
            ss.reserve(grp.setters.len());
            for &s in grp.setters.iter() {
                ss.insert(s);
            }
            setters.push(ss);
        }
        Self { getters, setters }
    }

    #[inline]
    fn key_contains_getter(
        &self,
        key_groups: &DetHashMap<AccessorKey, Vec<u32>>,
        key: AccessorKey,
        func: FuncId,
    ) -> bool {
        key_groups.get(&key).is_some_and(|gids| {
            gids.iter().any(|&gid| {
                self.getters
                    .get(gid as usize)
                    .is_some_and(|s| s.contains(&func))
            })
        })
    }

    #[inline]
    fn key_contains_setter(
        &self,
        key_groups: &DetHashMap<AccessorKey, Vec<u32>>,
        key: AccessorKey,
        func: FuncId,
    ) -> bool {
        key_groups.get(&key).is_some_and(|gids| {
            gids.iter().any(|&gid| {
                self.setters
                    .get(gid as usize)
                    .is_some_and(|s| s.contains(&func))
            })
        })
    }
}

impl ReactiveModelIndex {
    /// Harvest standard ECMAScript `DefineClass` / `DefineSendableClass` inline
    /// getters/setters, `Cls.prototype` / `Cls` `DefineGetterSetterByValue`
    /// attachments, internal class inheritance, and [`ConstStringAnalysis`].
    #[must_use]
    pub fn from_es_accessors(module: &Module) -> Self {
        let links = ModuleLinkTable::build(module);
        let lex_env = StaticLexEnvIndex::build(module, &links);
        Self::from_es_accessors_with_links_and_lex_env(module, &links, &lex_env)
    }

    /// Approximate heap memory retained by this reactive model index in bytes
    /// (`0` when empty; 32/64-bit safe order-independent saturating estimate).
    #[must_use]
    pub fn approx_heap_bytes(&self) -> u64 {
        let node_ovh = (2 * std::mem::size_of::<usize>()) as u128;
        let btree_bytes = |len: usize, kv_size: usize| -> u128 {
            (len as u128).saturating_mul((kv_size as u128).saturating_add(node_ovh))
        };
        let hash_bytes = |cap: usize, kv_size: usize| -> u128 {
            (cap as u128).saturating_mul((kv_size + 1) as u128)
        };
        let vec_bytes = |cap: usize, elem_size: usize| -> u128 {
            (cap as u128).saturating_mul(elem_size as u128)
        };

        let mut total = hash_bytes(
            self.reactive_view_classes.capacity(),
            std::mem::size_of::<InstId>(),
        )
        .saturating_add(hash_bytes(
            self.sdk_lifecycle_classes.capacity(),
            std::mem::size_of::<InstId>(),
        ))
        .saturating_add(hash_bytes(
            self.observed_classes.capacity(),
            std::mem::size_of::<InstId>(),
        ))
        .saturating_add(hash_bytes(
            self.view_related_funcs.capacity(),
            std::mem::size_of::<FuncId>(),
        ))
        .saturating_add(hash_bytes(
            self.escaped_view_classes.capacity(),
            std::mem::size_of::<InstId>(),
        ))
        .saturating_add(hash_bytes(
            self.ctor_to_class_site.capacity(),
            std::mem::size_of::<(FuncId, InstId)>(),
        ))
        .saturating_add(hash_bytes(
            self.class_super_site.capacity(),
            std::mem::size_of::<(InstId, InstId)>(),
        ))
        .saturating_add(hash_bytes(
            self.bridges_by_class_prop.capacity(),
            std::mem::size_of::<((InstId, Sym), ReactiveAccessorBridge)>(),
        ))
        .saturating_add(btree_bytes(
            self.bridges_by_class.len(),
            std::mem::size_of::<(InstId, Vec<ReactiveAccessorBridge>)>(),
        ))
        .saturating_add(hash_bytes(
            self.own_non_bridge_inst_members.capacity(),
            std::mem::size_of::<(InstId, Sym)>(),
        ))
        .saturating_add(hash_bytes(
            self.global_own_non_bridge_inst_member_syms.capacity(),
            std::mem::size_of::<Sym>(),
        ))
        .saturating_add(hash_bytes(
            self.opaque_inst_member_classes.capacity(),
            std::mem::size_of::<InstId>(),
        ))
        .saturating_add(vec_bytes(
            self.class_accessors.capacity(),
            std::mem::size_of::<AttachedClassAccessor>(),
        ))
        .saturating_add(hash_bytes(
            self.accessors_by_class.capacity(),
            std::mem::size_of::<(InstId, Box<[AttachedClassAccessor]>)>(),
        ))
        .saturating_add(hash_bytes(
            self.accessor_lookup.capacity(),
            std::mem::size_of::<(AccessorKey, AccessorPair)>(),
        ))
        .saturating_add(hash_bytes(
            self.sealed_accessor_attach_insts.capacity(),
            std::mem::size_of::<InstId>(),
        ))
        .saturating_add(btree_bytes(
            self.wrapper_calls.len(),
            std::mem::size_of::<(InstId, WrapperCallSite)>(),
        ))
        .saturating_add(btree_bytes(
            self.channel_api_calls.len(),
            std::mem::size_of::<(InstId, ChannelApiCall)>(),
        ))
        .saturating_add(btree_bytes(
            self.cand_channel_handle_calls.len(),
            std::mem::size_of::<(InstId, CandChannelHandleCall)>(),
        ))
        .saturating_add(hash_bytes(
            self.cand_channel_handle_loads.capacity(),
            std::mem::size_of::<(InstId, ValueId)>(),
        ))
        .saturating_add(hash_bytes(
            self.channel_handle_method_syms.capacity(),
            std::mem::size_of::<Sym>(),
        ))
        .saturating_add(hash_bytes(
            self.view_channel_handle_loads.capacity(),
            std::mem::size_of::<(InstId, ChannelDomain)>(),
        ))
        .saturating_add(hash_bytes(
            self.sdk_super_method_loads.capacity(),
            std::mem::size_of::<InstId>(),
        ))
        .saturating_add(hash_bytes(
            self.sdk_super_calls.capacity(),
            std::mem::size_of::<(InstId, bool)>(),
        ))
        .saturating_add(btree_bytes(
            self.provide_calls_by_inst.len(),
            std::mem::size_of::<(InstId, ContextProvideSite)>(),
        ))
        .saturating_add(btree_bytes(
            self.providers_by_alias.len(),
            std::mem::size_of::<(Sym, Vec<ContextProvideSite>)>(),
        ))
        .saturating_add(btree_bytes(
            self.wrapper_method_calls.len(),
            std::mem::size_of::<(InstId, WrapperMethodSite)>(),
        ))
        .saturating_add(hash_bytes(
            self.wrapper_method_loads.capacity(),
            std::mem::size_of::<(InstId, ValueId)>(),
        ))
        .saturating_add(btree_bytes(
            self.get_raw_object_calls.len(),
            std::mem::size_of::<(InstId, ValueId)>(),
        ))
        .saturating_add(hash_bytes(
            self.observed_decorator_calls.capacity(),
            std::mem::size_of::<InstId>(),
        ))
        .saturating_add(hash_bytes(
            self.root_registration_calls.capacity(),
            std::mem::size_of::<InstId>(),
        ))
        .saturating_add(hash_bytes(
            self.route_factory_funcs.capacity(),
            std::mem::size_of::<FuncId>(),
        ))
        .saturating_add(hash_bytes(
            self.polyfill_reflect_set_calls.capacity(),
            std::mem::size_of::<InstId>(),
        ))
        .saturating_add(hash_bytes(
            self.animate_to_calls.capacity(),
            std::mem::size_of::<(InstId, (ValueId, ValueId))>(),
        ))
        .saturating_add(hash_bytes(
            self.data_source_calls.capacity(),
            std::mem::size_of::<(InstId, DataSourceIterCall)>(),
        ))
        .saturating_add(hash_bytes(
            self.declare_watch_calls.capacity(),
            std::mem::size_of::<(InstId, DeclareWatchCall)>(),
        ))
        .saturating_add(hash_bytes(
            self.view_render_calls.capacity(),
            std::mem::size_of::<(InstId, ViewRenderCall)>(),
        ))
        .saturating_add(hash_bytes(
            self.view_param_sync_calls.capacity(),
            std::mem::size_of::<(InstId, ViewParamSyncCall)>(),
        ))
        .saturating_add(hash_bytes(
            self.bookkeeping_calls.capacity(),
            std::mem::size_of::<InstId>(),
        ))
        .saturating_add(hash_bytes(
            self.cand_bookkeeping_calls.capacity(),
            std::mem::size_of::<InstId>(),
        ))
        .saturating_add(hash_bytes(
            self.view_method_loads.capacity(),
            std::mem::size_of::<(InstId, ValueId)>(),
        ))
        .saturating_add(hash_bytes(
            self.bookkeeping_syms.capacity(),
            std::mem::size_of::<Sym>(),
        ))
        .saturating_add(hash_bytes(
            self.view_lifecycle_methods.capacity(),
            std::mem::size_of::<(InstId, Vec<ViewLifecycleEntry>)>(),
        ))
        .saturating_add(hash_bytes(
            self.subscriber_registry_get_calls.capacity(),
            std::mem::size_of::<InstId>(),
        ))
        .saturating_add(hash_bytes(
            self.subscriber_registry_noop_syms.capacity(),
            std::mem::size_of::<Sym>(),
        ))
        .saturating_add(vec_bytes(
            self.on_finish_syms.len(),
            std::mem::size_of::<Sym>(),
        ))
        .saturating_add(vec_bytes(
            self.data_source_method_syms.len(),
            std::mem::size_of::<(Sym, DataSourceMethodKind)>(),
        ))
        .saturating_add(hash_bytes(
            self.listener_method_syms.capacity(),
            std::mem::size_of::<Sym>(),
        ))
        .saturating_add(hash_bytes(
            self.host_injected_inst_props.capacity(),
            std::mem::size_of::<Sym>(),
        ))
        .saturating_add(hash_bytes(
            self.host_lifecycle_base_props.capacity(),
            std::mem::size_of::<Sym>(),
        ))
        .saturating_add(hash_bytes(
            self.reactive_view_setter_free_props.capacity(),
            std::mem::size_of::<Sym>(),
        ))
        .saturating_add(vec_bytes(
            self.lifecycle_entry_funcs.capacity(),
            std::mem::size_of::<FuncId>(),
        ))
        .saturating_add(btree_bytes(
            self.channel_registry.by_name.len(),
            std::mem::size_of::<(String, ChannelDomain)>(),
        ))
        .saturating_add(vec_bytes(
            self.channel_registry.names.capacity(),
            std::mem::size_of::<String>(),
        ))
        .saturating_add(u128::from(self.const_strings.approx_heap_bytes()))
        .saturating_add(u128::from(self.member_index.approx_heap_bytes()));

        for bridges in self.bridges_by_class.values() {
            total = total.saturating_add(vec_bytes(
                bridges.capacity(),
                std::mem::size_of::<ReactiveAccessorBridge>(),
            ));
        }
        for accs in self.accessors_by_class.values() {
            total = total.saturating_add(vec_bytes(
                accs.len(),
                std::mem::size_of::<AttachedClassAccessor>(),
            ));
        }
        for writers in &self.all_channel_writer_funcs {
            total = total.saturating_add(vec_bytes(writers.len(), std::mem::size_of::<FuncId>()));
        }
        for writers in &self.dyn_channel_writer_funcs {
            total = total.saturating_add(vec_bytes(writers.len(), std::mem::size_of::<FuncId>()));
        }
        for by_key in &self.channel_writer_funcs_by_key {
            total = total.saturating_add(hash_bytes(
                by_key.capacity(),
                std::mem::size_of::<(Sym, Box<[FuncId]>)>(),
            ));
            for fids in by_key.values() {
                total = total.saturating_add(vec_bytes(fids.len(), std::mem::size_of::<FuncId>()));
            }
        }
        for sites in self.providers_by_alias.values() {
            total = total.saturating_add(vec_bytes(
                sites.capacity(),
                std::mem::size_of::<ContextProvideSite>(),
            ));
        }
        for call in self.data_source_calls.values() {
            total = total.saturating_add(vec_bytes(
                call.generators.len(),
                std::mem::size_of::<ValueId>(),
            ));
        }
        for call in self.view_render_calls.values() {
            match call {
                ViewRenderCall::ObserveComponent { .. } | ViewRenderCall::IfElseBranch { .. } => {}
                ViewRenderCall::Callbacks { cbs } => {
                    total =
                        total.saturating_add(vec_bytes(cbs.len(), std::mem::size_of::<ValueId>()));
                }
                ViewRenderCall::ForEachUpdate { generators, .. }
                | ViewRenderCall::ForEachWrappedUpdate { generators, .. } => {
                    total = total.saturating_add(vec_bytes(
                        generators.len(),
                        std::mem::size_of::<ValueId>(),
                    ));
                }
            }
        }
        for entries in self.view_lifecycle_methods.values() {
            total = total.saturating_add(vec_bytes(
                entries.capacity(),
                std::mem::size_of::<ViewLifecycleEntry>(),
            ));
        }
        for key in self.channel_registry.by_name.keys() {
            total = total.saturating_add(key.capacity() as u128);
        }
        for name in &self.channel_registry.names {
            total = total.saturating_add(name.capacity() as u128);
        }

        u64::try_from(total).unwrap_or(u64::MAX)
    }

    /// Harvest standard ECMAScript class inheritance, accessors, and
    /// [`ConstStringAnalysis`] reusing prebuilt `links` and `lex_env`.
    #[must_use]
    pub fn from_es_accessors_with_links_and_lex_env(
        module: &Module,
        links: &ModuleLinkTable,
        lex_env: &StaticLexEnvIndex,
    ) -> Self {
        let mut idx = Self::from_es_accessors_only(module, links, lex_env);
        let mut built_const_strings = ConstStringAnalysis::build_with_lex_env(
            module,
            links,
            lex_env,
            &idx.class_super_site,
            &idx.accessor_lookup,
            &idx.observed_decorator_calls,
        );
        built_const_strings.extend_from(std::mem::take(&mut idx.const_strings));
        idx.const_strings = built_const_strings;
        idx
    }

    /// Harvest standard ECMAScript class inheritance and accessors without
    /// running [`ConstStringAnalysis`] (used by [`ConstStringAnalysis::build`]
    /// and external model builders before running constant-string analysis).
    #[must_use]
    pub fn from_es_accessors_only(
        module: &Module,
        links: &ModuleLinkTable,
        lex_env: &StaticLexEnvIndex,
    ) -> Self {
        let mut class_sites_ordered: Vec<(InstId, FuncId, FuncId, Option<ValueId>)> = Vec::new();
        let mut cls_def_block: HashMap<InstId, BlockId> = HashMap::new();
        let mut ctor_to_class_site: HashMap<FuncId, InstId> = HashMap::new();
        let mut cls_seeds: Vec<(ValueId, InstId)> = Vec::new();
        let mut carrier_insts: Vec<(ClassId, InstId)> = Vec::new();
        let mut proto_load_insts: Vec<InstId> = Vec::new();
        let mut proto_phi_insts: Vec<InstId> = Vec::new();

        for (fi, fd) in module.functions.iter().enumerate() {
            if fd.blocks.is_empty() {
                continue;
            }
            let fid = FuncId::new(fi as u32);
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                            class_sites_ordered.push((iid, fid, cls.ctor, cls.heritage));
                            cls_def_block.insert(iid, b);
                            ctor_to_class_site.entry(cls.ctor).or_insert(iid);
                            if let Some(r) = inst.result {
                                cls_seeds.push((r, iid));
                            }
                        }
                        Op::Mov { .. }
                        | Op::CheckCast { .. }
                        | Op::ThrowUndefinedIfHole { .. }
                        | Op::ThrowUndefinedIfHoleWithName { .. } => {
                            carrier_insts.push((fd.class_id, iid));
                        }
                        Op::Phi { .. } => {
                            carrier_insts.push((fd.class_id, iid));
                            proto_phi_insts.push(iid);
                        }
                        Op::PutLexVar { kind, .. } if *kind != LexEnvKind::Patch => {
                            carrier_insts.push((fd.class_id, iid));
                        }
                        Op::GetLexVar { kind, .. } if *kind != LexEnvKind::Patch => {
                            carrier_insts.push((fd.class_id, iid));
                        }
                        Op::StoreModuleVar { .. } | Op::LoadModuleVar { .. } => {
                            carrier_insts.push((fd.class_id, iid));
                        }
                        Op::LoadProp { name, .. }
                            if module.sym.resolve(*name) == Some("prototype") =>
                        {
                            proto_load_insts.push(iid);
                        }
                        _ => {}
                    }
                }
            }
        }

        let roots = if class_sites_ordered.is_empty() {
            ValueRoots::build(&Module::new(), CarrierPolicy::CHECK_CAST_AND_HOLE_GUARDS)
        } else {
            ValueRoots::build(module, CarrierPolicy::CHECK_CAST_AND_HOLE_GUARDS)
        };
        let cls_domain: MayDomain<InstId> = MayDomain::closed_world(MAX_CARRIER_CLS_SITES);

        let val_cls: SlotFlow<May<InstId>> = if class_sites_ordered.is_empty() {
            SlotFlow::default()
        } else {
            let mut cls_builder = SlotFlowBuilder::new();
            for &(r, cls_site) in &cls_seeds {
                cls_builder.seed_base_value(r, May::singleton(cls_site));
            }
            for &(class_id, iid) in &carrier_insts {
                if let Some(inst) = module.inst(iid) {
                    let _ = cls_builder.add_standard_inst(
                        module, links, lex_env, &roots, class_id, iid, inst, false,
                    );
                }
            }
            cls_builder.solve(module, &roots, &cls_domain)
        };

        let lookup_cls_fact =
            |v: ValueId| -> Option<&May<InstId>> { val_cls.value_peeled(&roots, v) };

        let mut class_super_site: HashMap<InstId, InstId> = HashMap::new();
        for &(cls_site, _enc_fid, _ctor, heritage) in &class_sites_ordered {
            let Some(hv) = heritage else { continue };
            if let Some(sup_site) = val_cls.exact_value(&roots, hv)
                && sup_site != cls_site
            {
                class_super_site.insert(cls_site, sup_site);
            }
        }

        // `SlotFlow`-driven `proto_to_cls` propagation across peeled `Mov` /
        // `CheckCast` / `ThrowUndefinedIfHole*` carriers and forward-reachable
        // `Phi`s, preserving finite candidates and open flags.
        let proto_to_cls: SlotFlow<May<InstId>> =
            if class_sites_ordered.is_empty() || proto_load_insts.is_empty() {
                SlotFlow::default()
            } else {
                let mut proto_builder = SlotFlowBuilder::new();
                let mut proto_seed_roots: Vec<ValueId> = Vec::new();
                for &iid in &proto_load_insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    if let (Some(r), Op::LoadProp { object, .. }) = (inst.result, &inst.op)
                        && let Some(obj_fact) = lookup_cls_fact(*object)
                        && obj_fact.has_any_candidate()
                    {
                        proto_builder.seed_base_value(r, obj_fact.clone());
                        proto_seed_roots.push(roots.peel(r));
                    }
                }
                if proto_seed_roots.is_empty() {
                    SlotFlow::default()
                } else {
                    if !proto_phi_insts.is_empty() {
                        let num_values = module.values.len();
                        let mut readers: DetHashMap<ValueId, Vec<u32>> = DetHashMap::default();
                        for (phi_idx, &iid) in proto_phi_insts.iter().enumerate() {
                            let Ok(phi_u32) = u32::try_from(phi_idx) else {
                                break;
                            };
                            let Some(inst) = module.inst(iid) else {
                                continue;
                            };
                            if let (Some(_r), Op::Phi { entries }) = (inst.result, &inst.op) {
                                for entry in entries {
                                    readers
                                        .entry(roots.peel(entry.value))
                                        .or_default()
                                        .push(phi_u32);
                                }
                            }
                        }
                        let mut val_wl = Worklist::with_domain(num_values);
                        for r_root in proto_seed_roots {
                            if r_root.index() < num_values {
                                val_wl.push(r_root.raw());
                            }
                        }
                        let mut reachable_phis = BitSet::new(proto_phi_insts.len());
                        while let Some(v_raw) = val_wl.pop() {
                            if let Some(phi_indices) = readers.get(&ValueId::new(v_raw)) {
                                for &phi_u32 in phi_indices {
                                    let phi_idx = phi_u32 as usize;
                                    if reachable_phis.set(phi_idx)
                                        && let Some(&phi_iid) = proto_phi_insts.get(phi_idx)
                                        && let Some(inst) = module.inst(phi_iid)
                                        && let Some(r) = inst.result
                                    {
                                        let r_root = roots.peel(r);
                                        if r_root.index() < num_values {
                                            val_wl.push(r_root.raw());
                                        }
                                    }
                                }
                            }
                        }
                        for (phi_idx, &iid) in proto_phi_insts.iter().enumerate() {
                            if !reachable_phis.contains(phi_idx) {
                                continue;
                            }
                            let Some(inst) = module.inst(iid) else {
                                continue;
                            };
                            if let (Some(r), Op::Phi { entries }) = (inst.result, &inst.op) {
                                proto_builder.add_phi(entries, r);
                            }
                        }
                    }
                    proto_builder.solve(module, &roots, &cls_domain)
                }
            };

        let lookup_proto_fact = |v: ValueId| -> Option<&May<InstId>> {
            proto_to_cls
                .value_peeled(&roots, v)
                .filter(|f| f.has_any_candidate())
        };

        let mut class_accessors: Vec<AttachedClassAccessor> = Vec::new();
        let mut sealed_accessor_attach_insts: HashSet<InstId> = HashSet::new();
        let mut own_non_bridge_inst_members: HashSet<(InstId, Sym)> = HashSet::new();
        let mut opaque_inst_member_classes: HashSet<InstId> = HashSet::new();

        for &(cls_site, _enc_fid, _ctor, _heritage) in &class_sites_ordered {
            let Some(inst) = module.inst(cls_site) else {
                continue;
            };
            if !matches!(inst.op, Op::DefineClass(_) | Op::DefineSendableClass(_)) {
                continue;
            }
            let mut inline_getters: BTreeMap<(bool, Sym), FuncId> = BTreeMap::new();
            let mut inline_setters: BTreeMap<(bool, Sym), FuncId> = BTreeMap::new();
            inst.op.for_each_class_member(module, |m| {
                let resolved_key = m
                    .key_sym
                    .map_or_else(|| resolve_const_prop_key(module, m.key), ConstPropKey::Sym);
                let name_sym = match resolved_key {
                    ConstPropKey::UninternedScalar => return,
                    ConstPropKey::Opaque => {
                        inline_getters.retain(|&(is_st, _), _| is_st != m.is_static);
                        inline_setters.retain(|&(is_st, _), _| is_st != m.is_static);
                        if !m.is_static {
                            opaque_inst_member_classes.insert(cls_site);
                        }
                        return;
                    }
                    ConstPropKey::Sym(name_sym) => name_sym,
                };
                match m.value {
                    ClassMemberValue::Method { func, kind, .. } => match kind {
                        FunctionKind::Getter => {
                            inline_getters.insert((m.is_static, name_sym), func);
                        }
                        FunctionKind::Setter => {
                            inline_setters.insert((m.is_static, name_sym), func);
                        }
                        _ => {
                            inline_getters.remove(&(m.is_static, name_sym));
                            inline_setters.remove(&(m.is_static, name_sym));
                            if !m.is_static {
                                own_non_bridge_inst_members.insert((cls_site, name_sym));
                            }
                        }
                    },
                    ClassMemberValue::Value(val_cid) => {
                        if !matches!(
                            module.consts.get(val_cid),
                            Some(ConstView::AccessorPlaceholder)
                        ) {
                            inline_getters.remove(&(m.is_static, name_sym));
                            inline_setters.remove(&(m.is_static, name_sym));
                        }
                        if !m.is_static {
                            own_non_bridge_inst_members.insert((cls_site, name_sym));
                        }
                    }
                }
            });
            let mut all_keys: BTreeSet<(bool, Sym)> = BTreeSet::new();
            all_keys.extend(inline_getters.keys().copied());
            all_keys.extend(inline_setters.keys().copied());
            for (is_static, prop) in all_keys {
                class_accessors.push(AttachedClassAccessor {
                    attach_inst: None,
                    class_site: cls_site,
                    is_static,
                    prop,
                    getter: inline_getters.get(&(is_static, prop)).copied(),
                    setter: inline_setters.get(&(is_static, prop)).copied(),
                });
            }
        }

        let mut global_own_non_bridge_inst_member_syms: HashSet<Sym> = HashSet::new();
        let mut may_own_non_bridge_inst_members: HashSet<(InstId, Sym)> = HashSet::new();
        let mut definite_proto_own_props: HashSet<(InstId, Sym)> = HashSet::new();
        let mut global_opaque_inst_members = false;
        let mut unsealed_all_accessors = [false; 2];
        let mut unsealed_cls_accessors: HashSet<(InstId, bool)> = HashSet::new();
        let mut unsealed_all_named_accessors: [HashSet<Sym>; 2] =
            std::array::from_fn(|_| HashSet::new());
        let mut unsealed_cls_named_accessors: HashSet<(InstId, bool, Sym)> = HashSet::new();
        let mut uninterrupted_same_block_classes: HashSet<InstId> = HashSet::new();

        let record_cls_accessor_unsealing =
            |fact: &May<InstId>,
             is_static: bool,
             unsealed_all_accessors: &mut [bool; 2],
             unsealed_cls_accessors: &mut HashSet<(InstId, bool)>,
             global_opaque_inst_members: &mut bool,
             opaque_inst_member_classes: &mut HashSet<InstId>| {
                let uncertain_all = fact.has_overflow() || fact.has_escaped();
                if uncertain_all {
                    unsealed_all_accessors[usize::from(is_static)] = true;
                    if !is_static {
                        *global_opaque_inst_members = true;
                    }
                } else {
                    for &cls_site in fact.known.as_slice() {
                        unsealed_cls_accessors.insert((cls_site, is_static));
                        if !is_static {
                            opaque_inst_member_classes.insert(cls_site);
                        }
                    }
                }
            };

        if !class_sites_ordered.is_empty() {
            let dom_facts = EsDominanceFacts::build(module, &val_cls, &proto_to_cls);

            for fd in &module.functions {
                if fd.blocks.is_empty() {
                    continue;
                }
                for &b in &fd.blocks {
                    uninterrupted_same_block_classes.clear();
                    let Some(bb) = module.block(b) else { continue };
                    for &iid in &bb.insts {
                        let Some(inst) = module.inst(iid) else {
                            continue;
                        };
                        if let Op::DefineClass(cls) | Op::DefineSendableClass(cls) = &inst.op {
                            if cls.heritage.is_some_and(|hv| {
                                !is_nullish_val(module, hv)
                                    && !dom_facts.is_definite_class_val(module, &val_cls, hv)
                            }) {
                                uninterrupted_same_block_classes.clear();
                            }
                            if cls_def_block.get(&iid) == Some(&b) {
                                uninterrupted_same_block_classes.insert(iid);
                            }
                        } else if inst.op.is_terminator()
                            || es_op_interrupts_proto_dominance(
                                module, &inst.op, &val_cls, &dom_facts,
                            )
                        {
                            uninterrupted_same_block_classes.clear();
                        }
                        match &inst.op {
                            Op::DefineMethod { object, name, .. }
                            | Op::StoreOwnPropName { object, name, .. } => {
                                let is_non_accessor_own = match &inst.op {
                                Op::DefineMethod { func, .. } => peel_callable_func(module, *func)
                                    .and_then(|mfid| module.func(mfid))
                                    .is_some_and(|mfd| {
                                        !matches!(
                                            mfd.kind,
                                            FunctionKind::Getter | FunctionKind::Setter
                                        ) && !matches!(
                                            mfd.static_role,
                                            erek_ir::module::StaticCallableRole::AccessorGetter
                                                | erek_ir::module::StaticCallableRole::AccessorSetter
                                        )
                                    }),
                                _ => true,
                            };
                                if let Some(pf) = lookup_proto_fact(*object) {
                                    if let Some(cls_site) = pf.exact_copied()
                                        && is_non_accessor_own
                                        && cls_def_block.get(&cls_site) == Some(&b)
                                        && uninterrupted_same_block_classes.contains(&cls_site)
                                    {
                                        own_non_bridge_inst_members.insert((cls_site, *name));
                                        definite_proto_own_props.insert((cls_site, *name));
                                        unsealed_cls_named_accessors
                                            .insert((cls_site, false, *name));
                                    } else {
                                        if pf.has_overflow() || pf.has_escaped() {
                                            global_own_non_bridge_inst_member_syms.insert(*name);
                                            unsealed_all_named_accessors[0].insert(*name);
                                        }
                                        for &cls_site in pf.known.as_slice() {
                                            may_own_non_bridge_inst_members
                                                .insert((cls_site, *name));
                                            unsealed_cls_named_accessors
                                                .insert((cls_site, false, *name));
                                        }
                                    }
                                }
                                if let Some(vf) =
                                    lookup_cls_fact(*object).filter(|f| f.has_any_candidate())
                                {
                                    if vf.has_overflow() || vf.has_escaped() {
                                        unsealed_all_named_accessors[1].insert(*name);
                                    }
                                    for &cls_site in vf.known.as_slice() {
                                        unsealed_cls_named_accessors
                                            .insert((cls_site, true, *name));
                                    }
                                }
                            }
                            Op::StoreProp { object, name, .. } => {
                                if let Some(pf) = lookup_proto_fact(*object) {
                                    if pf.has_overflow() || pf.has_escaped() {
                                        global_own_non_bridge_inst_member_syms.insert(*name);
                                        unsealed_all_named_accessors[0].insert(*name);
                                    }
                                    for &cls_site in pf.known.as_slice() {
                                        may_own_non_bridge_inst_members.insert((cls_site, *name));
                                        unsealed_cls_named_accessors
                                            .insert((cls_site, false, *name));
                                    }
                                }
                                if let Some(vf) =
                                    lookup_cls_fact(*object).filter(|f| f.has_any_candidate())
                                {
                                    if vf.has_overflow() || vf.has_escaped() {
                                        unsealed_all_named_accessors[1].insert(*name);
                                    }
                                    for &cls_site in vf.known.as_slice() {
                                        unsealed_cls_named_accessors
                                            .insert((cls_site, true, *name));
                                    }
                                }
                            }
                            Op::StorePropDyn { object, .. }
                            | Op::StoreOwnPropDyn { object, .. }
                            | Op::StorePropIdx { object, .. }
                            | Op::StoreOwnPropIdx { object, .. }
                            | Op::CopyDataProps { dst: object, .. }
                            | Op::StoreElem { arr: object, .. } => {
                                if let Some(pf) = lookup_proto_fact(*object) {
                                    record_cls_accessor_unsealing(
                                        pf,
                                        false,
                                        &mut unsealed_all_accessors,
                                        &mut unsealed_cls_accessors,
                                        &mut global_opaque_inst_members,
                                        &mut opaque_inst_member_classes,
                                    );
                                }
                                if let Some(vf) =
                                    lookup_cls_fact(*object).filter(|f| f.has_any_candidate())
                                {
                                    record_cls_accessor_unsealing(
                                        vf,
                                        true,
                                        &mut unsealed_all_accessors,
                                        &mut unsealed_cls_accessors,
                                        &mut global_opaque_inst_members,
                                        &mut opaque_inst_member_classes,
                                    );
                                }
                            }
                            Op::DefineGetterSetterByValue {
                                obj,
                                key,
                                getter,
                                setter,
                                ..
                            } => {
                                let pf_opt = lookup_proto_fact(*obj);
                                let vf_opt =
                                    lookup_cls_fact(*obj).filter(|f| f.has_any_candidate());
                                if pf_opt.is_none() && vf_opt.is_none() {
                                    continue;
                                }
                                let FieldKey::Named(prop) = classify_dyn_prop_key(module, *key)
                                else {
                                    if let Some(pf) = pf_opt {
                                        record_cls_accessor_unsealing(
                                            pf,
                                            false,
                                            &mut unsealed_all_accessors,
                                            &mut unsealed_cls_accessors,
                                            &mut global_opaque_inst_members,
                                            &mut opaque_inst_member_classes,
                                        );
                                    }
                                    if let Some(vf) = vf_opt {
                                        record_cls_accessor_unsealing(
                                            vf,
                                            true,
                                            &mut unsealed_all_accessors,
                                            &mut unsealed_cls_accessors,
                                            &mut global_opaque_inst_members,
                                            &mut opaque_inst_member_classes,
                                        );
                                    }
                                    continue;
                                };
                                if matches!(
                                    module.sym.resolve(prop),
                                    Some("__proto__" | "constructor")
                                ) {
                                    continue;
                                }
                                let target_singleton = match (pf_opt, vf_opt) {
                                    (Some(pf), None) => pf.exact_copied().map(|cs| (cs, false)),
                                    (None, Some(vf)) => vf.exact_copied().map(|cs| (cs, true)),
                                    _ => None,
                                };
                                let Some((cls_site, is_static)) = target_singleton else {
                                    if let Some(pf) = pf_opt {
                                        if pf.has_overflow() || pf.has_escaped() {
                                            global_own_non_bridge_inst_member_syms.insert(prop);
                                            unsealed_all_named_accessors[0].insert(prop);
                                        }
                                        for &cls_site in pf.known.as_slice() {
                                            may_own_non_bridge_inst_members
                                                .insert((cls_site, prop));
                                            unsealed_cls_named_accessors
                                                .insert((cls_site, false, prop));
                                        }
                                    }
                                    if let Some(vf) = vf_opt {
                                        if vf.has_overflow() || vf.has_escaped() {
                                            unsealed_all_named_accessors[1].insert(prop);
                                        }
                                        for &cls_site in vf.known.as_slice() {
                                            unsealed_cls_named_accessors
                                                .insert((cls_site, true, prop));
                                        }
                                    }
                                    continue;
                                };
                                if is_static && module.sym.resolve(prop) == Some("prototype") {
                                    continue;
                                }
                                let is_dominating_same_block = cls_def_block.get(&cls_site)
                                    == Some(&b)
                                    && uninterrupted_same_block_classes.contains(&cls_site);
                                let g_opt = if is_nullish_val(module, *getter) {
                                    Some(None)
                                } else {
                                    peel_callable_func(module, *getter).map(Some)
                                };
                                let s_opt = if is_nullish_val(module, *setter) {
                                    Some(None)
                                } else {
                                    peel_callable_func(module, *setter).map(Some)
                                };
                                if let (Some(gf), Some(sf)) = (g_opt, s_opt) {
                                    sealed_accessor_attach_insts.insert(iid);
                                    class_accessors.push(AttachedClassAccessor {
                                        attach_inst: Some(iid),
                                        class_site: cls_site,
                                        is_static,
                                        prop,
                                        getter: gf,
                                        setter: sf,
                                    });
                                    if !is_static {
                                        if is_dominating_same_block {
                                            own_non_bridge_inst_members.insert((cls_site, prop));
                                        } else {
                                            may_own_non_bridge_inst_members
                                                .insert((cls_site, prop));
                                            unsealed_cls_named_accessors
                                                .insert((cls_site, false, prop));
                                        }
                                    }
                                } else if !is_static {
                                    may_own_non_bridge_inst_members.insert((cls_site, prop));
                                    unsealed_cls_named_accessors.insert((cls_site, false, prop));
                                } else {
                                    unsealed_cls_named_accessors.insert((cls_site, true, prop));
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }

        if !definite_proto_own_props.is_empty() {
            for a in &class_accessors {
                if !a.is_static
                    && a.attach_inst.is_some()
                    && definite_proto_own_props.contains(&(a.class_site, a.prop))
                {
                    may_own_non_bridge_inst_members.insert((a.class_site, a.prop));
                }
            }
            class_accessors.retain(|a| {
                !(!a.is_static
                    && a.attach_inst.is_none()
                    && definite_proto_own_props.contains(&(a.class_site, a.prop)))
            });
        }

        if unsealed_all_accessors[0]
            || unsealed_all_accessors[1]
            || !unsealed_cls_accessors.is_empty()
            || !unsealed_all_named_accessors[0].is_empty()
            || !unsealed_all_named_accessors[1].is_empty()
            || !unsealed_cls_named_accessors.is_empty()
        {
            for a in &class_accessors {
                let st = usize::from(a.is_static);
                let unseal = unsealed_all_accessors[st]
                    || unsealed_cls_accessors.contains(&(a.class_site, a.is_static))
                    || unsealed_all_named_accessors[st].contains(&a.prop)
                    || unsealed_cls_named_accessors.contains(&(a.class_site, a.is_static, a.prop));
                if unseal && let Some(att_iid) = a.attach_inst {
                    sealed_accessor_attach_insts.remove(&att_iid);
                }
            }
        }

        let member_index = ReactiveMemberIndex {
            may_own_non_bridge_inst_members,
            ..ReactiveMemberIndex::default()
        };

        let mut model = Self {
            ctor_to_class_site,
            class_super_site,
            own_non_bridge_inst_members,
            global_own_non_bridge_inst_member_syms,
            opaque_inst_member_classes,
            global_opaque_inst_members,
            class_accessors,
            sealed_accessor_attach_insts,
            channel_registry: ChannelRegistry::new(),
            member_index,
            ..Self::default()
        };
        model.rebuild_derived_tables();
        model
    }

    /// Synchronize derived lookup tables (`bridges_by_class_prop` ↔ `bridges_by_class`,
    /// `accessors_by_class`, `accessor_lookup`, `own_non_bridge_inst_members`,
    /// `providers_by_alias`, `has_dynamic_provide_alias`, `wrapper_method_loads`,
    /// and `cand_channel_handle_loads`) after populating primary fields.
    pub fn rebuild_derived_tables(&mut self) {
        for list in self.bridges_by_class.values() {
            for &bridge in list {
                self.bridges_by_class_prop
                    .entry((bridge.class_site, bridge.prop))
                    .or_insert(bridge);
            }
        }
        for &bridge in self.bridges_by_class_prop.values() {
            let list = self.bridges_by_class.entry(bridge.class_site).or_default();
            if !list.iter().any(|b| b.prop == bridge.prop) {
                list.push(bridge);
            }
        }
        for list in self.bridges_by_class.values_mut() {
            list.sort_by_key(|b| b.prop);
        }

        self.ensure_shared_may_own_inst_members();

        let mut by_cls_tmp: BTreeMap<InstId, Vec<AttachedClassAccessor>> = BTreeMap::new();
        let pre_accessor_lookup = std::mem::take(&mut self.accessor_lookup);
        let pre_multi_lookup = std::mem::take(&mut self.member_index.multi_accessor_lookup);
        let has_extra_lookup = !pre_multi_lookup.is_empty() || !pre_accessor_lookup.is_empty();
        let mut in_by_cls: DetHashSet<(AccessorKey, bool, FuncId)> = DetHashSet::default();
        if has_extra_lookup {
            in_by_cls.reserve(self.class_accessors.len().saturating_mul(2));
        }
        let mut multi_lookup: DetHashMap<AccessorKey, MultiAccessorPair> = DetHashMap::default();
        for &acc in &self.class_accessors {
            by_cls_tmp.entry(acc.class_site).or_default().push(acc);
            let key = AccessorKey {
                class_site: acc.class_site,
                placement: Placement::from_is_static(acc.is_static),
                prop: acc.prop,
            };
            if has_extra_lookup {
                if let Some(g) = acc.getter {
                    in_by_cls.insert((key, false, g));
                }
                if let Some(s) = acc.setter {
                    in_by_cls.insert((key, true, s));
                }
            }
            if !acc.is_static
                && let Some(b) = self.bridges_by_class_prop.get(&(acc.class_site, acc.prop))
            {
                let alt_g = acc.getter.filter(|&g| g != b.getter);
                let alt_s = acc.setter.filter(|&s| b.setter != Some(s));
                if alt_g.is_some() || alt_s.is_some() {
                    let entry = self.accessor_lookup.entry(key).or_default();
                    let multi = multi_lookup.entry(key).or_default();
                    if let Some(g) = alt_g {
                        entry.getter = Some(g);
                        multi.getters.push_unique(g);
                    }
                    if let Some(s) = alt_s {
                        entry.setter = Some(s);
                        multi.setters.push_unique(s);
                    }
                }
                continue;
            }
            if !acc.is_static
                && (acc.attach_inst.is_none()
                    || !self
                        .member_index
                        .may_own_non_bridge_inst_members
                        .contains(&(acc.class_site, acc.prop)))
            {
                self.own_non_bridge_inst_members
                    .insert((acc.class_site, acc.prop));
            }
            let entry = self.accessor_lookup.entry(key).or_default();
            let multi = multi_lookup.entry(key).or_default();
            if let Some(g) = acc.getter {
                entry.getter = Some(g);
                multi.getters.push_unique(g);
            }
            if let Some(s) = acc.setter {
                entry.setter = Some(s);
                multi.setters.push_unique(s);
            }
        }
        if has_extra_lookup {
            let mut extra_keys: Vec<AccessorKey> = Vec::with_capacity(
                pre_multi_lookup
                    .len()
                    .saturating_add(pre_accessor_lookup.len()),
            );
            let mut sorted_pre_multi: Vec<(AccessorKey, MultiAccessorPair)> =
                pre_multi_lookup.into_iter().collect();
            sorted_pre_multi.sort_unstable_by_key(|(k, _)| *k);
            let mut sorted_pre_single: Vec<(AccessorKey, AccessorPair)> =
                pre_accessor_lookup.into_iter().collect();
            sorted_pre_single.sort_unstable_by_key(|(k, _)| *k);

            let shared_sets = SharedGroupFuncSets::build(&self.member_index.shared_accessor_groups);
            let shared_key_groups = &self.member_index.shared_accessor_key_groups;
            let may_own = &self.member_index.may_own_non_bridge_inst_members;
            let bridges = &self.bridges_by_class_prop;
            let own_non_bridge = &mut self.own_non_bridge_inst_members;
            let acc_lookup = &mut self.accessor_lookup;
            let mut fold_existing_multi = |key: AccessorKey, gs: &[FuncId], ss: &[FuncId]| {
                let b = (!key.placement.is_static())
                    .then(|| bridges.get(&(key.class_site, key.prop)))
                    .flatten();
                let mut added_any = false;
                for &g in gs {
                    if b.is_none_or(|br| br.getter != g)
                        && !shared_sets.key_contains_getter(shared_key_groups, key, g)
                    {
                        let entry = acc_lookup.entry(key).or_default();
                        if entry.getter.is_none() {
                            entry.getter = Some(g);
                        }
                        multi_lookup.entry(key).or_default().getters.push_unique(g);
                        added_any = true;
                    }
                }
                for &s in ss {
                    if b.is_none_or(|br| br.setter != Some(s))
                        && !shared_sets.key_contains_setter(shared_key_groups, key, s)
                    {
                        let entry = acc_lookup.entry(key).or_default();
                        if entry.setter.is_none() {
                            entry.setter = Some(s);
                        }
                        multi_lookup.entry(key).or_default().setters.push_unique(s);
                        added_any = true;
                    }
                }
                if added_any {
                    extra_keys.push(key);
                    if !key.placement.is_static()
                        && b.is_none()
                        && !may_own.contains(&(key.class_site, key.prop))
                    {
                        own_non_bridge.insert((key.class_site, key.prop));
                    }
                }
            };
            for (key, pair) in sorted_pre_multi {
                fold_existing_multi(key, pair.getters.as_slice(), pair.setters.as_slice());
            }
            for (key, pair) in sorted_pre_single {
                fold_existing_multi(key, pair.getter.as_slice(), pair.setter.as_slice());
            }
            extra_keys.sort_unstable();
            extra_keys.dedup();
            synthesize_missing_class_accessors(
                &mut by_cls_tmp,
                &in_by_cls,
                &extra_keys,
                &multi_lookup,
            );
        }
        self.member_index.multi_accessor_lookup = multi_lookup;
        self.accessors_by_class = by_cls_tmp
            .into_iter()
            .map(|(k, v)| (k, v.into_boxed_slice()))
            .collect();
        self.repopulate_shared_accessor_lookup();

        if !self.provide_calls_by_inst.is_empty() {
            self.providers_by_alias.clear();
            self.has_dynamic_provide_alias = false;
            for &site in self.provide_calls_by_inst.values() {
                if site.alias == DYNAMIC_CONTEXT_CHANNEL_SYM {
                    self.has_dynamic_provide_alias = true;
                }
                self.providers_by_alias
                    .entry(site.alias)
                    .or_default()
                    .push(site);
            }
        }

        if !self.wrapper_method_calls.is_empty() {
            self.wrapper_method_loads.clear();
            for site in self.wrapper_method_calls.values() {
                self.wrapper_method_loads
                    .entry(site.load_inst)
                    .or_insert(site.recv);
            }
        }
        if !self.cand_channel_handle_calls.is_empty() {
            self.cand_channel_handle_loads.clear();
            for site in self.cand_channel_handle_calls.values() {
                self.cand_channel_handle_loads
                    .entry(site.load_inst)
                    .or_insert(site.recv);
                self.channel_handle_method_syms.insert(site.method_sym);
            }
        }

        let domain_needs_counts: [bool; ChannelDomain::COUNT] = std::array::from_fn(|di| {
            self.channel_write_site_count[di] == 0
                && self.dyn_channel_write_site_count[di] == 0
                && self.all_channel_writer_funcs[di].is_empty()
        });
        if domain_needs_counts.into_iter().any(|b| b)
            && (!self.channel_api_calls.is_empty()
                || !self.cand_channel_handle_calls.is_empty()
                || !self.wrapper_calls.is_empty())
        {
            for call in self.channel_api_calls.values() {
                match call {
                    ChannelApiCall::Write { domain, key, .. } => {
                        let di = domain.idx();
                        if domain_needs_counts[di] {
                            self.channel_write_site_count[di] += 1;
                            if key.is_none() {
                                self.dyn_channel_write_site_count[di] += 1;
                            }
                        }
                    }
                    ChannelApiCall::Read { domain, key: None } => {
                        let di = domain.idx();
                        if domain_needs_counts[di] {
                            self.has_any_dyn_channel_read[di] = true;
                        }
                    }
                    ChannelApiCall::NewHandle {
                        domain,
                        init_obj: Some(_),
                    } => {
                        let di = domain.idx();
                        if domain_needs_counts[di] {
                            self.channel_write_site_count[di] += 1;
                            self.dyn_channel_write_site_count[di] += 1;
                        }
                    }
                    _ => {}
                }
            }
            for cand in self.cand_channel_handle_calls.values() {
                let di = cand.domain.idx();
                if !domain_needs_counts[di] {
                    continue;
                }
                match cand.op {
                    CandChannelOp::Write { key, .. }
                    | CandChannelOp::Wrapper {
                        key,
                        init_arg: Some(_),
                        ..
                    } => {
                        self.channel_write_site_count[di] += 1;
                        if key.is_none() {
                            self.dyn_channel_write_site_count[di] += 1;
                        }
                    }
                    CandChannelOp::Read { key: None }
                    | CandChannelOp::Wrapper { key: None, .. } => {
                        self.has_any_dyn_channel_read[di] = true;
                    }
                    _ => {}
                }
            }
            for w in self.wrapper_calls.values() {
                if let Some(dom) = w.channel_domain {
                    let di = dom.idx();
                    if !domain_needs_counts[di] {
                        continue;
                    }
                    if w.init_arg.is_some() {
                        self.channel_write_site_count[di] += 1;
                        if w.channel_key.is_none() {
                            self.dyn_channel_write_site_count[di] += 1;
                        }
                    }
                    if w.channel_key.is_none() {
                        self.has_any_dyn_channel_read[di] = true;
                    }
                }
            }
        }
    }

    /// Synchronize derived lookup tables via [`Self::rebuild_derived_tables`] and,
    /// when per-domain channel writer tables are empty, derive
    /// `all_channel_writer_funcs`, `dyn_channel_writer_funcs`,
    /// `channel_writer_funcs_by_key`, `channel_write_site_count`,
    /// `dyn_channel_write_site_count`, and `has_any_dyn_channel_read` from
    /// `channel_api_calls` and `wrapper_calls` using `module` and `links`
    /// (matching the non-primitive writer semantics used by root-sliced PTA).
    pub fn rebuild_derived_tables_with_module(&mut self, module: &Module, links: &ModuleLinkTable) {
        let had_explicit_counts: [bool; ChannelDomain::COUNT] = std::array::from_fn(|di| {
            self.channel_write_site_count[di] != 0 || self.dyn_channel_write_site_count[di] != 0
        });
        let domain_needs_writers: [bool; ChannelDomain::COUNT] =
            std::array::from_fn(|di| self.all_channel_writer_funcs[di].is_empty());
        let pre_has_dyn_read = self.has_any_dyn_channel_read;
        self.rebuild_derived_tables();

        if domain_needs_writers.into_iter().any(|b| b)
            && (!self.channel_api_calls.is_empty() || !self.wrapper_calls.is_empty())
        {
            let mut all_writers: [Vec<FuncId>; ChannelDomain::COUNT] =
                std::array::from_fn(|_| Vec::new());
            let mut dyn_writers: [Vec<FuncId>; ChannelDomain::COUNT] =
                std::array::from_fn(|_| Vec::new());
            let mut by_key: [BTreeMap<Sym, Vec<FuncId>>; ChannelDomain::COUNT] =
                std::array::from_fn(|_| BTreeMap::new());
            let mut write_counts = [0usize; ChannelDomain::COUNT];
            let mut dyn_write_counts = [0usize; ChannelDomain::COUNT];
            let mut has_dyn_read = [false; ChannelDomain::COUNT];
            let mut saw_api_or_wrapper = [false; ChannelDomain::COUNT];

            let mut record_writer = |ch: ChannelDomain, fid: Option<FuncId>, key: Option<Sym>| {
                let ci = ch.idx();
                write_counts[ci] += 1;
                if key.is_none() {
                    dyn_write_counts[ci] += 1;
                }
                if let Some(f) = fid {
                    if !all_writers[ci].contains(&f) {
                        all_writers[ci].push(f);
                    }
                    match key {
                        Some(ksym) => {
                            let list = by_key[ci].entry(ksym).or_default();
                            if !list.contains(&f) {
                                list.push(f);
                            }
                        }
                        None => {
                            if !dyn_writers[ci].contains(&f) {
                                dyn_writers[ci].push(f);
                            }
                        }
                    }
                }
            };

            for (&iid, &call) in &self.channel_api_calls {
                match call {
                    ChannelApiCall::Write { domain, key, value } => {
                        saw_api_or_wrapper[domain.idx()] = true;
                        if !is_definitely_pure_primitive_val(module, value) {
                            record_writer(domain, links.inst_func(module, iid), key);
                        }
                    }
                    ChannelApiCall::NewHandle {
                        domain,
                        init_obj: Some(val),
                    } => {
                        saw_api_or_wrapper[domain.idx()] = true;
                        if !is_nullish_val(module, val)
                            && !is_definitely_pure_primitive_val(module, val)
                        {
                            record_writer(domain, links.inst_func(module, iid), None);
                        }
                    }
                    ChannelApiCall::Read { domain, key } => {
                        saw_api_or_wrapper[domain.idx()] = true;
                        if key.is_none() {
                            has_dyn_read[domain.idx()] = true;
                        }
                    }
                    ChannelApiCall::SharedHandle { domain }
                    | ChannelApiCall::NewHandle {
                        domain,
                        init_obj: None,
                    } => {
                        saw_api_or_wrapper[domain.idx()] = true;
                    }
                    _ => {}
                }
            }

            for (&iid, w) in &self.wrapper_calls {
                if let Some(ch) = w.channel_domain {
                    saw_api_or_wrapper[ch.idx()] = true;
                    if w.channel_two_way
                        || w.init_arg
                            .is_some_and(|iv| !is_definitely_pure_primitive_val(module, iv))
                    {
                        let wf = links.inst_func(module, iid).unwrap_or(w.func);
                        record_writer(ch, Some(wf), w.channel_key);
                    }
                    if w.channel_key.is_none() {
                        has_dyn_read[ch.idx()] = true;
                    }
                }
            }

            for di in 0..ChannelDomain::COUNT {
                if !domain_needs_writers[di] {
                    continue;
                }
                self.all_channel_writer_funcs[di] =
                    std::mem::take(&mut all_writers[di]).into_boxed_slice();
                self.dyn_channel_writer_funcs[di] =
                    std::mem::take(&mut dyn_writers[di]).into_boxed_slice();
                self.channel_writer_funcs_by_key[di] = std::mem::take(&mut by_key[di])
                    .into_iter()
                    .map(|(k, v)| (k, v.into_boxed_slice()))
                    .collect();
                if !had_explicit_counts[di] && saw_api_or_wrapper[di] {
                    self.channel_write_site_count[di] = write_counts[di];
                    self.dyn_channel_write_site_count[di] = dyn_write_counts[di];
                }
                if saw_api_or_wrapper[di] {
                    self.has_any_dyn_channel_read[di] = self.has_any_dyn_channel_read[di]
                        || pre_has_dyn_read[di]
                        || has_dyn_read[di];
                }
            }
        }
    }

    /// Deterministically merge all reactive component, wrapper, context, and
    /// storage-channel facts from `other` into `self` (`N20`).
    pub fn merge(&mut self, other: ReactiveModelIndex) {
        let ReactiveModelIndex {
            reactive_view_classes,
            sdk_lifecycle_classes,
            observed_classes,
            view_related_funcs,
            escaped_view_classes,
            ctor_to_class_site,
            class_super_site,
            bridges_by_class_prop,
            bridges_by_class,
            own_non_bridge_inst_members,
            global_own_non_bridge_inst_member_syms,
            opaque_inst_member_classes,
            global_opaque_inst_members,
            class_accessors,
            accessors_by_class: _,
            accessor_lookup,
            sealed_accessor_attach_insts,
            wrapper_calls,
            channel_api_calls,
            cand_channel_handle_calls,
            cand_channel_handle_loads,
            channel_handle_method_syms,
            view_channel_handle_loads,
            mut all_channel_writer_funcs,
            mut dyn_channel_writer_funcs,
            mut channel_writer_funcs_by_key,
            has_any_dyn_channel_read,
            channel_write_site_count,
            dyn_channel_write_site_count,
            sdk_super_method_loads,
            sdk_super_calls,
            provide_calls_by_inst,
            providers_by_alias,
            has_dynamic_provide_alias,
            wrapper_method_calls,
            wrapper_method_loads,
            get_raw_object_calls,
            observed_decorator_calls,
            root_registration_calls,
            route_factory_funcs,
            polyfill_reflect_set_calls,
            animate_to_calls,
            data_source_calls,
            declare_watch_calls,
            view_render_calls,
            view_param_sync_calls,
            bookkeeping_calls,
            cand_bookkeeping_calls,
            view_method_loads,
            bookkeeping_syms,
            view_lifecycle_methods,
            subscriber_registry_get_calls,
            subscriber_registry_noop_syms,
            on_finish_syms,
            data_source_method_syms,
            listener_method_syms,
            host_injected_inst_props,
            host_lifecycle_base_props,
            reactive_view_setter_free_props,
            lifecycle_entry_funcs,
            channel_registry,
            const_strings,
            member_index,
        } = other;

        self.reactive_view_classes.extend(reactive_view_classes);
        self.sdk_lifecycle_classes.extend(sdk_lifecycle_classes);
        self.observed_classes.extend(observed_classes);
        self.view_related_funcs.extend(view_related_funcs);
        self.escaped_view_classes.extend(escaped_view_classes);
        for (k, v) in ctor_to_class_site {
            self.ctor_to_class_site.entry(k).or_insert(v);
        }
        for (k, v) in class_super_site {
            self.class_super_site.entry(k).or_insert(v);
        }

        // Collect all bridges into a sorted `BTreeMap` so `bridges_by_class`
        // never depends on `HashMap` iteration order (`N20`).
        let mut sorted_bridges: BTreeMap<(InstId, Sym), ReactiveAccessorBridge> = BTreeMap::new();
        for list in self.bridges_by_class.values() {
            for &b in list {
                sorted_bridges.entry((b.class_site, b.prop)).or_insert(b);
            }
        }
        for (&k, &b) in &self.bridges_by_class_prop {
            sorted_bridges.entry(k).or_insert(b);
        }
        for list in bridges_by_class.values() {
            for &b in list {
                sorted_bridges.entry((b.class_site, b.prop)).or_insert(b);
            }
        }
        for (k, b) in bridges_by_class_prop {
            sorted_bridges.entry(k).or_insert(b);
        }
        self.bridges_by_class.clear();
        for (&k, &b) in &sorted_bridges {
            self.bridges_by_class_prop.entry(k).or_insert(b);
            self.bridges_by_class
                .entry(b.class_site)
                .or_default()
                .push(b);
        }

        self.own_non_bridge_inst_members
            .extend(own_non_bridge_inst_members);
        self.global_own_non_bridge_inst_member_syms
            .extend(global_own_non_bridge_inst_member_syms);
        self.opaque_inst_member_classes
            .extend(opaque_inst_member_classes);
        self.global_opaque_inst_members |= global_opaque_inst_members;
        self.sealed_accessor_attach_insts
            .extend(sealed_accessor_attach_insts);
        if !class_accessors.is_empty() {
            let mut seen_accessors: HashSet<AttachedClassAccessor> =
                self.class_accessors.iter().copied().collect();
            for acc in class_accessors {
                if seen_accessors.insert(acc) {
                    self.class_accessors.push(acc);
                }
            }
        }
        let self_pre_accessor_lookup = std::mem::take(&mut self.accessor_lookup);
        let self_pre_multi = std::mem::take(&mut self.member_index.multi_accessor_lookup);
        let mut other_member_index = member_index;
        let other_pre_multi = std::mem::take(&mut other_member_index.multi_accessor_lookup);
        self.member_index.extend_from(other_member_index);
        self.const_strings.extend_from(const_strings);
        self.ensure_shared_may_own_inst_members();
        for &(cls_site, prop) in sorted_bridges.keys() {
            self.own_non_bridge_inst_members.remove(&(cls_site, prop));
        }
        let has_extra_lookup = !self_pre_multi.is_empty()
            || !self_pre_accessor_lookup.is_empty()
            || !other_pre_multi.is_empty()
            || !accessor_lookup.is_empty();
        let mut in_by_cls: DetHashSet<(AccessorKey, bool, FuncId)> = DetHashSet::default();
        if has_extra_lookup {
            in_by_cls.reserve(self.class_accessors.len().saturating_mul(2));
        }
        let mut by_cls_tmp: BTreeMap<InstId, Vec<AttachedClassAccessor>> = BTreeMap::new();
        let mut multi_lookup: DetHashMap<AccessorKey, MultiAccessorPair> = DetHashMap::default();
        for &acc in &self.class_accessors {
            by_cls_tmp.entry(acc.class_site).or_default().push(acc);
            let key = AccessorKey {
                class_site: acc.class_site,
                placement: Placement::from_is_static(acc.is_static),
                prop: acc.prop,
            };
            if has_extra_lookup {
                if let Some(g) = acc.getter {
                    in_by_cls.insert((key, false, g));
                }
                if let Some(s) = acc.setter {
                    in_by_cls.insert((key, true, s));
                }
            }
            if !acc.is_static
                && let Some(b) = sorted_bridges.get(&(acc.class_site, acc.prop))
            {
                let alt_g = acc.getter.filter(|&g| g != b.getter);
                let alt_s = acc.setter.filter(|&s| b.setter != Some(s));
                if alt_g.is_some() || alt_s.is_some() {
                    let entry = self.accessor_lookup.entry(key).or_default();
                    let multi = multi_lookup.entry(key).or_default();
                    if entry.getter.is_none() {
                        entry.getter = alt_g;
                    }
                    if entry.setter.is_none() {
                        entry.setter = alt_s;
                    }
                    if let Some(g) = alt_g {
                        multi.getters.push_unique(g);
                    }
                    if let Some(s) = alt_s {
                        multi.setters.push_unique(s);
                    }
                }
                continue;
            }
            if !acc.is_static
                && (acc.attach_inst.is_none()
                    || !self
                        .member_index
                        .may_own_non_bridge_inst_members
                        .contains(&(acc.class_site, acc.prop)))
            {
                self.own_non_bridge_inst_members
                    .insert((acc.class_site, acc.prop));
            }
            let entry = self.accessor_lookup.entry(key).or_default();
            let multi = multi_lookup.entry(key).or_default();
            if entry.getter.is_none() {
                entry.getter = acc.getter;
            }
            if entry.setter.is_none() {
                entry.setter = acc.setter;
            }
            if let Some(g) = acc.getter {
                multi.getters.push_unique(g);
            }
            if let Some(s) = acc.setter {
                multi.setters.push_unique(s);
            }
        }
        if has_extra_lookup {
            let mut extra_keys: Vec<AccessorKey> = Vec::with_capacity(
                self_pre_multi
                    .len()
                    .saturating_add(self_pre_accessor_lookup.len())
                    .saturating_add(other_pre_multi.len())
                    .saturating_add(accessor_lookup.len()),
            );
            let mut s_pre_multi: Vec<(AccessorKey, MultiAccessorPair)> =
                self_pre_multi.into_iter().collect();
            s_pre_multi.sort_unstable_by_key(|(k, _)| *k);
            let mut s_pre_single: Vec<(AccessorKey, AccessorPair)> =
                self_pre_accessor_lookup.into_iter().collect();
            s_pre_single.sort_unstable_by_key(|(k, _)| *k);
            let mut o_pre_multi: Vec<(AccessorKey, MultiAccessorPair)> =
                other_pre_multi.into_iter().collect();
            o_pre_multi.sort_unstable_by_key(|(k, _)| *k);
            let mut o_pre_single: Vec<(AccessorKey, AccessorPair)> =
                accessor_lookup.into_iter().collect();
            o_pre_single.sort_unstable_by_key(|(k, _)| *k);

            let shared_sets = SharedGroupFuncSets::build(&self.member_index.shared_accessor_groups);
            let shared_key_groups = &self.member_index.shared_accessor_key_groups;
            let may_own = &self.member_index.may_own_non_bridge_inst_members;
            let own_non_bridge = &mut self.own_non_bridge_inst_members;
            let acc_lookup = &mut self.accessor_lookup;
            let mut push_filtered_multi = |key: AccessorKey, gs: &[FuncId], ss: &[FuncId]| {
                let b = (!key.placement.is_static())
                    .then(|| sorted_bridges.get(&(key.class_site, key.prop)))
                    .flatten();
                let mut added_any = false;
                for &g in gs {
                    if b.is_none_or(|br| br.getter != g)
                        && !shared_sets.key_contains_getter(shared_key_groups, key, g)
                    {
                        let entry = acc_lookup.entry(key).or_default();
                        if entry.getter.is_none() {
                            entry.getter = Some(g);
                        }
                        multi_lookup.entry(key).or_default().getters.push_unique(g);
                        added_any = true;
                    }
                }
                for &s in ss {
                    if b.is_none_or(|br| br.setter != Some(s))
                        && !shared_sets.key_contains_setter(shared_key_groups, key, s)
                    {
                        let entry = acc_lookup.entry(key).or_default();
                        if entry.setter.is_none() {
                            entry.setter = Some(s);
                        }
                        multi_lookup.entry(key).or_default().setters.push_unique(s);
                        added_any = true;
                    }
                }
                if added_any {
                    extra_keys.push(key);
                    if !key.placement.is_static()
                        && b.is_none()
                        && !may_own.contains(&(key.class_site, key.prop))
                    {
                        own_non_bridge.insert((key.class_site, key.prop));
                    }
                }
            };
            for (key, pair) in s_pre_multi {
                push_filtered_multi(key, pair.getters.as_slice(), pair.setters.as_slice());
            }
            for (key, pair) in s_pre_single {
                push_filtered_multi(key, pair.getter.as_slice(), pair.setter.as_slice());
            }
            for (key, pair) in o_pre_multi {
                push_filtered_multi(key, pair.getters.as_slice(), pair.setters.as_slice());
            }
            for (key, pair) in o_pre_single {
                push_filtered_multi(key, pair.getter.as_slice(), pair.setter.as_slice());
            }
            extra_keys.sort_unstable();
            extra_keys.dedup();
            synthesize_missing_class_accessors(
                &mut by_cls_tmp,
                &in_by_cls,
                &extra_keys,
                &multi_lookup,
            );
        }
        self.member_index.multi_accessor_lookup = multi_lookup;
        self.accessors_by_class = by_cls_tmp
            .into_iter()
            .map(|(k, v)| (k, v.into_boxed_slice()))
            .collect();
        self.repopulate_shared_accessor_lookup();

        for (k, v) in wrapper_calls {
            self.wrapper_calls.entry(k).or_insert(v);
        }
        for (k, v) in channel_api_calls {
            self.channel_api_calls.entry(k).or_insert(v);
        }
        for (k, v) in cand_channel_handle_calls {
            self.cand_channel_handle_calls.entry(k).or_insert(v);
        }
        for (k, v) in cand_channel_handle_loads {
            self.cand_channel_handle_loads.entry(k).or_insert(v);
        }
        self.channel_handle_method_syms
            .extend(channel_handle_method_syms);
        for site in self.cand_channel_handle_calls.values() {
            self.cand_channel_handle_loads
                .entry(site.load_inst)
                .or_insert(site.recv);
            self.channel_handle_method_syms.insert(site.method_sym);
        }
        for (k, v) in view_channel_handle_loads {
            self.view_channel_handle_loads.entry(k).or_insert(v);
        }

        for di in 0..ChannelDomain::MAX_DOMAINS {
            let other_all = std::mem::take(&mut all_channel_writer_funcs[di]);
            if !other_all.is_empty() {
                let mut set: BTreeSet<FuncId> =
                    self.all_channel_writer_funcs[di].iter().copied().collect();
                set.extend(other_all.iter().copied());
                self.all_channel_writer_funcs[di] =
                    set.into_iter().collect::<Vec<_>>().into_boxed_slice();
            }
            let other_dyn = std::mem::take(&mut dyn_channel_writer_funcs[di]);
            if !other_dyn.is_empty() {
                let mut set: BTreeSet<FuncId> =
                    self.dyn_channel_writer_funcs[di].iter().copied().collect();
                set.extend(other_dyn.iter().copied());
                self.dyn_channel_writer_funcs[di] =
                    set.into_iter().collect::<Vec<_>>().into_boxed_slice();
            }
            let other_by_key = std::mem::take(&mut channel_writer_funcs_by_key[di]);
            for (ksym, ofuncs) in other_by_key {
                let mut set: BTreeSet<FuncId> = self.channel_writer_funcs_by_key[di]
                    .get(&ksym)
                    .map_or_else(BTreeSet::new, |cur| cur.iter().copied().collect());
                set.extend(ofuncs.iter().copied());
                self.channel_writer_funcs_by_key[di]
                    .insert(ksym, set.into_iter().collect::<Vec<_>>().into_boxed_slice());
            }
            self.has_any_dyn_channel_read[di] |= has_any_dyn_channel_read[di];
            self.channel_write_site_count[di] =
                self.channel_write_site_count[di].saturating_add(channel_write_site_count[di]);
            self.dyn_channel_write_site_count[di] = self.dyn_channel_write_site_count[di]
                .saturating_add(dyn_channel_write_site_count[di]);
        }

        self.sdk_super_method_loads.extend(sdk_super_method_loads);
        for (k, v) in sdk_super_calls {
            self.sdk_super_calls
                .entry(k)
                .and_modify(|cur| *cur &= v)
                .or_insert(v);
        }

        for (k, v) in provide_calls_by_inst {
            self.provide_calls_by_inst.entry(k).or_insert(v);
        }
        for (alias, sites) in providers_by_alias {
            let dst = self.providers_by_alias.entry(alias).or_default();
            for s in sites {
                if !dst.iter().any(|es| es.call_inst == s.call_inst) {
                    dst.push(s);
                }
            }
            dst.sort_by_key(|s| s.call_inst);
        }
        for &s in self.provide_calls_by_inst.values() {
            let dst = self.providers_by_alias.entry(s.alias).or_default();
            if !dst.iter().any(|es| es.call_inst == s.call_inst) {
                dst.push(s);
                dst.sort_by_key(|es| es.call_inst);
            }
        }
        self.has_dynamic_provide_alias |= has_dynamic_provide_alias
            || self
                .providers_by_alias
                .contains_key(&DYNAMIC_CONTEXT_CHANNEL_SYM);

        for (k, v) in wrapper_method_calls {
            self.wrapper_method_calls.entry(k).or_insert(v);
        }
        for (k, v) in wrapper_method_loads {
            self.wrapper_method_loads.entry(k).or_insert(v);
        }
        for site in self.wrapper_method_calls.values() {
            self.wrapper_method_loads
                .entry(site.load_inst)
                .or_insert(site.recv);
        }
        for (k, v) in get_raw_object_calls {
            self.get_raw_object_calls.entry(k).or_insert(v);
        }

        self.observed_decorator_calls
            .extend(observed_decorator_calls);
        self.root_registration_calls.extend(root_registration_calls);
        self.route_factory_funcs.extend(route_factory_funcs);
        self.polyfill_reflect_set_calls
            .extend(polyfill_reflect_set_calls);
        for (k, v) in animate_to_calls {
            self.animate_to_calls.entry(k).or_insert(v);
        }
        for (k, v) in data_source_calls {
            self.data_source_calls.entry(k).or_insert(v);
        }
        for (k, v) in declare_watch_calls {
            self.declare_watch_calls.entry(k).or_insert(v);
        }
        for (k, v) in view_render_calls {
            self.view_render_calls.entry(k).or_insert(v);
        }
        for (k, v) in view_param_sync_calls {
            self.view_param_sync_calls.entry(k).or_insert(v);
        }
        self.bookkeeping_calls.extend(bookkeeping_calls);
        self.cand_bookkeeping_calls.extend(cand_bookkeeping_calls);
        for (k, v) in view_method_loads {
            self.view_method_loads.entry(k).or_insert(v);
        }
        self.bookkeeping_syms.extend(bookkeeping_syms);
        for (cls_site, methods) in view_lifecycle_methods {
            let dst = self.view_lifecycle_methods.entry(cls_site).or_default();
            for m in methods {
                if !dst.contains(&m) {
                    dst.push(m);
                }
            }
        }
        self.subscriber_registry_get_calls
            .extend(subscriber_registry_get_calls);
        self.subscriber_registry_noop_syms
            .extend(subscriber_registry_noop_syms);
        if !on_finish_syms.is_empty() {
            let mut merged: Vec<Sym> = self.on_finish_syms.to_vec();
            for &s in &on_finish_syms {
                if !merged.contains(&s) {
                    merged.push(s);
                }
            }
            self.on_finish_syms = merged.into_boxed_slice();
        }
        if !data_source_method_syms.is_empty() {
            let mut merged: Vec<(Sym, DataSourceMethodKind)> =
                self.data_source_method_syms.to_vec();
            for &pair in &data_source_method_syms {
                if !merged.contains(&pair) {
                    merged.push(pair);
                }
            }
            self.data_source_method_syms = merged.into_boxed_slice();
        }
        self.listener_method_syms.extend(listener_method_syms);
        self.host_injected_inst_props
            .extend(host_injected_inst_props);
        self.host_lifecycle_base_props
            .extend(host_lifecycle_base_props);
        self.reactive_view_setter_free_props
            .extend(reactive_view_setter_free_props);
        let mut seen_entries: HashSet<FuncId> =
            self.lifecycle_entry_funcs.iter().copied().collect();
        for fid in lifecycle_entry_funcs {
            if seen_entries.insert(fid) {
                self.lifecycle_entry_funcs.push(fid);
            }
        }
        for i in 0..channel_registry.len() {
            if let Some(dom) = ChannelDomain::new(i as u8)
                && let Some(name) = channel_registry.name_of(dom)
            {
                let _ = self.channel_registry.register(name);
            }
        }
    }

    /// Whether no reactive component, wrapper, context provider, or storage channel
    /// facts are registered in this index (ignoring standard ES accessors).
    #[must_use]
    pub fn is_empty_reactive(&self) -> bool {
        self.reactive_view_classes.is_empty()
            && self.sdk_lifecycle_classes.is_empty()
            && self.observed_classes.is_empty()
            && self.bridges_by_class_prop.is_empty()
            && self.wrapper_calls.is_empty()
            && self.channel_api_calls.is_empty()
            && self.cand_channel_handle_calls.is_empty()
            && self.view_channel_handle_loads.is_empty()
            && self.sdk_super_method_loads.is_empty()
            && self.sdk_super_calls.is_empty()
            && self.provide_calls_by_inst.is_empty()
            && self.wrapper_method_calls.is_empty()
            && self.get_raw_object_calls.is_empty()
            && self.observed_decorator_calls.is_empty()
            && self.root_registration_calls.is_empty()
            && self.route_factory_funcs.is_empty()
            && self.polyfill_reflect_set_calls.is_empty()
            && self.animate_to_calls.is_empty()
            && self.data_source_calls.is_empty()
            && self.declare_watch_calls.is_empty()
            && self.view_render_calls.is_empty()
            && self.view_param_sync_calls.is_empty()
            && self.bookkeeping_calls.is_empty()
            && self.cand_bookkeeping_calls.is_empty()
            && self.subscriber_registry_get_calls.is_empty()
    }

    /// Resolve `value` to an interned constant string [`Sym`] via [`Self::const_strings`].
    #[must_use]
    #[inline]
    pub fn resolve_const_string_sym(&self, module: &Module, value: ValueId) -> Option<Sym> {
        self.const_strings.const_string_sym(module, value)
    }

    /// Whether `class_site` is a reactive view component class.
    #[must_use]
    #[inline]
    pub fn is_view_class(&self, class_site: InstId) -> bool {
        self.reactive_view_classes.contains(&class_site)
    }

    /// Whether `func` belongs to a reactive view component class (or nested closure).
    #[must_use]
    #[inline]
    pub fn is_view_related_func(&self, func: FuncId) -> bool {
        self.view_related_funcs.contains(&func)
    }

    /// Whether `class_site` is a reactive view class whose constructor value escaped.
    #[must_use]
    #[inline]
    pub fn is_view_class_escaped(&self, class_site: InstId) -> bool {
        self.escaped_view_classes.contains(&class_site)
    }

    /// Look up the `DefineClass` / `DefineSendableClass` site of `ctor`.
    #[must_use]
    #[inline]
    pub fn class_site_of_ctor(&self, ctor: FuncId) -> Option<InstId> {
        self.ctor_to_class_site.get(&ctor).copied()
    }

    /// Look up a [`ReactiveAccessorBridge`] on `class_site` (walking internal
    /// superclasses, stopping only if a subclass definitely shadows `prop` with
    /// an own non-bridge member).
    #[must_use]
    pub fn bridge_on(&self, class_site: InstId, prop: Sym) -> Option<ReactiveAccessorBridge> {
        let mut cur = class_site;
        let mut visited = HashSet::new();
        while visited.insert(cur) {
            if let Some(&b) = self.bridges_by_class_prop.get(&(cur, prop)) {
                return Some(b);
            }
            if self.has_definite_own_non_bridge_inst_member(cur, prop) {
                return None;
            }
            match self.class_super_site.get(&cur) {
                Some(&sup) => cur = sup,
                None => break,
            }
        }
        None
    }

    /// Whether [`Self::may_override_inst_member`] holds on `class_site` or any
    /// internal superclass at or below a resolved [`ReactiveAccessorBridge`]
    /// for `prop`.
    #[must_use]
    pub(crate) fn bridge_may_be_overridden_on(&self, class_site: InstId, prop: Sym) -> bool {
        let mut cur = class_site;
        let mut visited = HashSet::new();
        while visited.insert(cur) {
            if self.may_override_inst_member(cur, prop) {
                return true;
            }
            if self.bridges_by_class_prop.contains_key(&(cur, prop))
                || self.has_definite_own_non_bridge_inst_member(cur, prop)
            {
                return false;
            }
            match self.class_super_site.get(&cur) {
                Some(&sup) => cur = sup,
                None => break,
            }
        }
        false
    }

    /// Alias for [`Self::bridge_on`].
    #[must_use]
    #[inline]
    pub fn bridge_for(&self, class_site: InstId, prop: Sym) -> Option<ReactiveAccessorBridge> {
        self.bridge_on(class_site, prop)
    }

    /// All [`ReactiveAccessorBridge`]s declared directly on `class_site`.
    #[must_use]
    pub fn bridges_of_class(&self, class_site: InstId) -> &[ReactiveAccessorBridge] {
        self.bridges_by_class
            .get(&class_site)
            .map_or(&[], Vec::as_slice)
    }

    /// Look up the [`ReactiveWrapperKind`] constructed at `call_inst`.
    #[must_use]
    #[inline]
    pub fn wrapper_kind(&self, call_inst: InstId) -> Option<ReactiveWrapperKind> {
        self.wrapper_calls.get(&call_inst).map(|w| w.kind)
    }

    /// Look up the full [`WrapperCallSite`] at `call_inst`.
    #[must_use]
    #[inline]
    pub fn wrapper_call(&self, call_inst: InstId) -> Option<WrapperCallSite> {
        self.wrapper_calls.get(&call_inst).copied()
    }

    /// Iterate over all indexed `(call_inst, WrapperCallSite)` entries in `InstId` order.
    pub fn wrapper_calls_iter(&self) -> impl Iterator<Item = (InstId, WrapperCallSite)> + '_ {
        self.wrapper_calls.iter().map(|(&k, &v)| (k, v))
    }

    /// Look up a [`ContextProvideSite`] at `call_inst`.
    #[must_use]
    #[inline]
    pub fn provide_call(&self, call_inst: InstId) -> Option<ContextProvideSite> {
        self.provide_calls_by_inst.get(&call_inst).copied()
    }

    /// Borrow all [`ContextProvideSite`]s registered under `alias`.
    #[must_use]
    #[inline]
    pub fn providers_for(&self, alias: Sym) -> &[ContextProvideSite] {
        self.providers_by_alias
            .get(&alias)
            .map_or(&[], Vec::as_slice)
    }

    /// Borrow the full `alias -> Vec<ContextProvideSite>` map.
    #[must_use]
    #[inline]
    pub fn all_providers(&self) -> &BTreeMap<Sym, Vec<ContextProvideSite>> {
        &self.providers_by_alias
    }

    /// Whether at least one [`ContextProvideSite`] exists for `alias`.
    #[must_use]
    #[inline]
    pub fn has_provider_for(&self, alias: Sym) -> bool {
        self.providers_by_alias
            .get(&alias)
            .is_some_and(|v| !v.is_empty())
    }

    /// Whether any context provider registration used a non-constant alias.
    #[must_use]
    #[inline]
    pub fn has_dynamic_provide_alias(&self) -> bool {
        self.has_dynamic_provide_alias
    }

    /// Look up a [`WrapperMethodSite`] at `call_inst`.
    #[must_use]
    #[inline]
    pub fn wrapper_method_call(&self, call_inst: InstId) -> Option<WrapperMethodSite> {
        self.wrapper_method_calls.get(&call_inst).copied()
    }

    /// Iterate over all indexed `(call_inst, WrapperMethodSite)` entries in `InstId` order.
    pub fn wrapper_method_calls_iter(
        &self,
    ) -> impl Iterator<Item = (InstId, WrapperMethodSite)> + '_ {
        self.wrapper_method_calls.iter().map(|(&k, &v)| (k, v))
    }

    /// Receiver `ValueId` of a `LoadProp` feeding a candidate wrapper method call.
    #[must_use]
    #[inline]
    pub fn wrapper_method_load_recv(&self, load_inst: InstId) -> Option<ValueId> {
        self.wrapper_method_loads.get(&load_inst).copied()
    }

    /// Inner argument `ValueId` of a raw-proxy unwrap call at `call_inst`.
    #[must_use]
    #[inline]
    pub fn get_raw_object_arg(&self, call_inst: InstId) -> Option<ValueId> {
        self.get_raw_object_calls.get(&call_inst).copied()
    }

    /// All harvested class accessors in deterministic scan order.
    #[must_use]
    #[inline]
    pub fn class_accessors(&self) -> &[AttachedClassAccessor] {
        &self.class_accessors
    }

    /// Harvested class accessors declared on `class_site`.
    #[must_use]
    #[inline]
    pub fn accessors_of_class(&self, class_site: InstId) -> &[AttachedClassAccessor] {
        self.accessors_by_class
            .get(&class_site)
            .map_or(&[], Box::as_ref)
    }

    /// Look up a non-bridge [`AccessorPair`] on `(class_site, is_static, prop)`.
    #[must_use]
    #[inline]
    pub fn non_bridge_accessor_on(
        &self,
        class_site: InstId,
        is_static: bool,
        prop: Sym,
    ) -> Option<AccessorPair> {
        self.accessor_lookup
            .get(&AccessorKey {
                class_site,
                placement: Placement::from_is_static(is_static),
                prop,
            })
            .copied()
    }

    /// Register a shared multi-getter / multi-setter group across `keys` in
    /// `O(|keys| + |getters| + |setters|)` without materializing
    /// `|keys| * (|getters| + |setters|)` entries in [`Self::class_accessors`]
    /// or [`Self::accessors_by_class`].
    ///
    /// Shared groups always represent conservative `May` attachments: non-static
    /// keys record [`Self::may_override_inst_member`] without setting
    /// [`Self::has_definite_own_non_bridge_inst_member`].
    pub fn register_shared_multi_accessor_group(
        &mut self,
        keys: &[AccessorKey],
        getters: Arc<[FuncId]>,
        setters: Arc<[FuncId]>,
    ) {
        if keys.is_empty() {
            return;
        }
        let getters = dedup_arc_funcs(getters);
        let setters = dedup_arc_funcs(setters);
        if getters.is_empty() && setters.is_empty() {
            return;
        }
        let Ok(gid) = u32::try_from(self.member_index.shared_accessor_groups.len()) else {
            return;
        };
        self.member_index
            .shared_accessor_groups
            .push(SharedAccessorGroup {
                getters: Arc::clone(&getters),
                setters: Arc::clone(&setters),
            });

        let mut seen_keys = (keys.len() > 1).then(|| {
            let mut s = DetHashSet::default();
            s.reserve(keys.len());
            s
        });
        for &key in keys {
            if let Some(seen) = &mut seen_keys
                && !seen.insert(key)
            {
                continue;
            }
            self.member_index.record_shared_key_group(key, gid);
            if !key.placement.is_static() {
                self.member_index
                    .may_own_non_bridge_inst_members
                    .insert((key.class_site, key.prop));
            }
            let bridge = (!key.placement.is_static())
                .then(|| self.bridges_by_class_prop.get(&(key.class_site, key.prop)))
                .flatten();
            let rep_g = first_distinct_func(&getters, bridge.map(|b| b.getter));
            let rep_s = first_distinct_func(&setters, bridge.and_then(|b| b.setter));
            if rep_g.is_some() || rep_s.is_some() {
                let entry = self.accessor_lookup.entry(key).or_default();
                if entry.getter.is_none() {
                    entry.getter = rep_g;
                }
                if entry.setter.is_none() {
                    entry.setter = rep_s;
                }
            }
        }
    }

    fn ensure_shared_may_own_inst_members(&mut self) {
        for &key in &self.member_index.shared_accessor_keys_ordered {
            if !key.placement.is_static() {
                self.member_index
                    .may_own_non_bridge_inst_members
                    .insert((key.class_site, key.prop));
            }
        }
    }

    fn repopulate_shared_accessor_lookup(&mut self) {
        if self.member_index.shared_accessor_keys_ordered.is_empty() {
            return;
        }
        for &key in &self.member_index.shared_accessor_keys_ordered {
            let Some(gids) = self.member_index.shared_accessor_key_groups.get(&key) else {
                continue;
            };
            let bridge = (!key.placement.is_static())
                .then(|| self.bridges_by_class_prop.get(&(key.class_site, key.prop)))
                .flatten();
            let excluded_g = bridge.map(|b| b.getter);
            let excluded_s = bridge.and_then(|b| b.setter);
            let mut rep_g = None;
            let mut rep_s = None;
            for &gid in gids {
                if let Some(grp) = self.member_index.shared_accessor_groups.get(gid as usize) {
                    if rep_g.is_none() {
                        rep_g = first_distinct_func(&grp.getters, excluded_g);
                    }
                    if rep_s.is_none() {
                        rep_s = first_distinct_func(&grp.setters, excluded_s);
                    }
                    if rep_g.is_some() && rep_s.is_some() {
                        break;
                    }
                }
            }
            if rep_g.is_some() || rep_s.is_some() {
                let entry = self.accessor_lookup.entry(key).or_default();
                if entry.getter.is_none() {
                    entry.getter = rep_g;
                }
                if entry.setter.is_none() {
                    entry.setter = rep_s;
                }
            }
        }
    }

    /// Look up all deduplicated non-bridge getter and setter [`FuncId`]s on
    /// `(class_site, is_static, prop)` in `O(1)`.
    #[must_use]
    #[inline]
    pub(crate) fn non_bridge_multi_accessors_on(
        &self,
        class_site: InstId,
        is_static: bool,
        prop: Sym,
    ) -> (&[FuncId], &[FuncId]) {
        let key = AccessorKey {
            class_site,
            placement: Placement::from_is_static(is_static),
            prop,
        };
        if let Some(&[gid]) = self
            .member_index
            .shared_accessor_key_groups
            .get(&key)
            .map(Vec::as_slice)
            && let Some(grp) = self.member_index.shared_accessor_groups.get(gid as usize)
            && (is_static || !self.bridges_by_class_prop.contains_key(&(class_site, prop)))
        {
            let covered = match self.member_index.multi_accessor_lookup.get(&key) {
                None => self.accessor_lookup.get(&key).is_none_or(|pair| {
                    pair.getter.is_none_or(|pg| grp.getters.contains(&pg))
                        && pair.setter.is_none_or(|ps| grp.setters.contains(&ps))
                }),
                Some(multi) => {
                    multi
                        .getters
                        .as_slice()
                        .iter()
                        .all(|g| grp.getters.contains(g))
                        && multi
                            .setters
                            .as_slice()
                            .iter()
                            .all(|s| grp.setters.contains(s))
                }
            };
            if covered {
                return (&grp.getters, &grp.setters);
            }
        }
        if let Some(multi) = self.member_index.multi_accessor_lookup.get(&key) {
            return (multi.getters.as_slice(), multi.setters.as_slice());
        }
        if let Some(pair) = self.accessor_lookup.get(&key) {
            let b = (!is_static)
                .then(|| self.bridges_by_class_prop.get(&(class_site, prop)))
                .flatten();
            let gs = match &pair.getter {
                Some(g) if b.is_none_or(|br| br.getter != *g) => std::slice::from_ref(g),
                _ => &[],
            };
            let ss = match &pair.setter {
                Some(s) if b.is_none_or(|br| br.setter != Some(*s)) => std::slice::from_ref(s),
                _ => &[],
            };
            return (gs, ss);
        }
        (&[], &[])
    }

    /// Visit all deduplicated non-bridge getters and setters on
    /// `(class_site, is_static, prop)` across direct lookup tables and any
    /// registered [`SharedAccessorGroup`]s.
    pub(crate) fn for_each_non_bridge_accessor_on(
        &self,
        class_site: InstId,
        is_static: bool,
        prop: Sym,
        mut on_getter: impl FnMut(FuncId),
        mut on_setter: impl FnMut(FuncId),
    ) {
        let key = AccessorKey {
            class_site,
            placement: Placement::from_is_static(is_static),
            prop,
        };
        let bridge = (!is_static)
            .then(|| self.bridges_by_class_prop.get(&(class_site, prop)))
            .flatten();
        let excluded_g = bridge.map(|b| b.getter);
        let excluded_s = bridge.and_then(|b| b.setter);
        let shared_gids = self
            .member_index
            .shared_accessor_key_groups
            .get(&key)
            .map_or(&[][..], Vec::as_slice);
        let multi_opt = self.member_index.multi_accessor_lookup.get(&key);

        if shared_gids.is_empty() {
            let (gs, ss) = self.non_bridge_multi_accessors_on(class_site, is_static, prop);
            for &g in gs {
                if Some(g) != excluded_g {
                    on_getter(g);
                }
            }
            for &s in ss {
                if Some(s) != excluded_s {
                    on_setter(s);
                }
            }
            return;
        }

        if let &[gid] = shared_gids
            && multi_opt.is_none()
            && let Some(grp) = self.member_index.shared_accessor_groups.get(gid as usize)
        {
            let rep_covered = self.accessor_lookup.get(&key).is_none_or(|pair| {
                pair.getter.is_none_or(|pg| grp.getters.contains(&pg))
                    && pair.setter.is_none_or(|ps| grp.setters.contains(&ps))
            });
            if rep_covered {
                let (gs, ss) = if is_static || bridge.is_none() {
                    self.non_bridge_multi_accessors_on(class_site, is_static, prop)
                } else {
                    (&grp.getters[..], &grp.setters[..])
                };
                for &g in gs {
                    if Some(g) != excluded_g {
                        on_getter(g);
                    }
                }
                for &s in ss {
                    if Some(s) != excluded_s {
                        on_setter(s);
                    }
                }
                return;
            }
        }

        let mut seen_g = DetHashSet::default();
        let mut seen_s = DetHashSet::default();
        if let Some(multi) = multi_opt {
            for &g in multi.getters.as_slice() {
                if Some(g) != excluded_g && seen_g.insert(g) {
                    on_getter(g);
                }
            }
            for &s in multi.setters.as_slice() {
                if Some(s) != excluded_s && seen_s.insert(s) {
                    on_setter(s);
                }
            }
        } else if let Some(pair) = self.accessor_lookup.get(&key) {
            if let Some(g) = pair.getter
                && Some(g) != excluded_g
                && seen_g.insert(g)
            {
                on_getter(g);
            }
            if let Some(s) = pair.setter
                && Some(s) != excluded_s
                && seen_s.insert(s)
            {
                on_setter(s);
            }
        }
        for &gid in shared_gids {
            let Some(grp) = self.member_index.shared_accessor_groups.get(gid as usize) else {
                continue;
            };
            for &g in grp.getters.iter() {
                if Some(g) != excluded_g && seen_g.insert(g) {
                    on_getter(g);
                }
            }
            for &s in grp.setters.iter() {
                if Some(s) != excluded_s && seen_s.insert(s) {
                    on_setter(s);
                }
            }
        }
    }

    #[must_use]
    #[inline]
    pub(crate) fn shared_accessor_group_count(&self) -> usize {
        self.member_index.shared_accessor_groups.len()
    }

    #[inline]
    pub(crate) fn shared_inst_accessor_props_of_class(&self, class_site: InstId) -> &[Sym] {
        self.member_index
            .shared_accessor_inst_props_by_class
            .get(&class_site)
            .map_or(&[], Vec::as_slice)
    }

    #[inline]
    pub(crate) fn shared_static_accessor_props_of_class(&self, class_site: InstId) -> &[Sym] {
        self.member_index
            .shared_accessor_static_props_by_class
            .get(&class_site)
            .map_or(&[], Vec::as_slice)
    }

    #[inline]
    pub(crate) fn shared_group_ids_on(
        &self,
        class_site: InstId,
        is_static: bool,
        prop: Sym,
    ) -> &[u32] {
        self.member_index
            .shared_accessor_key_groups
            .get(&AccessorKey {
                class_site,
                placement: Placement::from_is_static(is_static),
                prop,
            })
            .map_or(&[], Vec::as_slice)
    }

    #[inline]
    pub(crate) fn shared_accessor_group_getters(&self, gid: u32) -> &[FuncId] {
        self.member_index
            .shared_accessor_groups
            .get(gid as usize)
            .map_or(&[], |grp| &grp.getters)
    }

    pub(crate) fn for_each_shared_accessor_group_of_class(
        &self,
        class_site: InstId,
        mut on_group: impl FnMut(u32, &[FuncId], &[FuncId]),
    ) {
        let Some(gids) = self
            .member_index
            .shared_accessor_class_groups
            .get(&class_site)
        else {
            return;
        };
        for &gid in gids {
            if let Some(grp) = self.member_index.shared_accessor_groups.get(gid as usize) {
                on_group(gid, &grp.getters, &grp.setters);
            }
        }
    }

    /// Whether `inst` is a sealed class `DefineGetterSetterByValue` attachment.
    #[must_use]
    #[inline]
    pub fn is_sealed_accessor_attach(&self, inst: InstId) -> bool {
        self.sealed_accessor_attach_insts.contains(&inst)
    }

    /// Record that `class_site` may define or override an own non-bridge
    /// instance/prototype member named `prop` (for example via `Op::StoreProp`
    /// on `Cls.prototype` or a write to a multi-class uncertain prototype).
    pub fn add_may_own_non_bridge_inst_member(&mut self, class_site: InstId, prop: Sym) {
        self.member_index
            .may_own_non_bridge_inst_members
            .insert((class_site, prop));
    }

    /// Record multiple `(class_site, prop)` pairs that may define or override
    /// own non-bridge instance/prototype members.
    pub fn extend_may_own_non_bridge_inst_members<I: IntoIterator<Item = (InstId, Sym)>>(
        &mut self,
        iter: I,
    ) {
        self.member_index
            .may_own_non_bridge_inst_members
            .extend(iter);
    }

    /// Mark a modeled reactive view SDK call (`declare_watch_calls`,
    /// `view_render_calls`, `view_param_sync_calls`, or `bookkeeping_calls`)
    /// whose receiver may also dispatch to a user-defined method override.
    pub fn mark_uncertain_view_sdk_call(&mut self, call: InstId) {
        self.member_index.uncertain_view_sdk_calls.insert(call);
    }

    /// Whether `call` is a modeled reactive view SDK call whose receiver may
    /// also dispatch to a user-defined method override.
    #[must_use]
    #[inline]
    pub fn is_uncertain_view_sdk_call(&self, call: InstId) -> bool {
        self.member_index.uncertain_view_sdk_calls.contains(&call)
    }

    /// Whether `class_site` defines (or may define via named prototype writes)
    /// an own non-bridge instance member named `prop`.
    #[must_use]
    #[inline]
    pub fn has_own_non_bridge_inst_member(&self, class_site: InstId, prop: Sym) -> bool {
        self.has_definite_own_non_bridge_inst_member(class_site, prop)
            || self
                .member_index
                .may_own_non_bridge_inst_members
                .contains(&(class_site, prop))
            || self.global_own_non_bridge_inst_member_syms.contains(&prop)
            || (self.is_escaped_cls_site(class_site) && self.is_escaped_unknown_proto_sym(prop))
    }

    /// Whether `class_site` definitely defines an own non-bridge instance member named `prop`.
    #[must_use]
    #[inline]
    pub fn has_definite_own_non_bridge_inst_member(&self, class_site: InstId, prop: Sym) -> bool {
        self.own_non_bridge_inst_members
            .contains(&(class_site, prop))
    }

    /// Whether `class_site` may dynamically override instance or prototype member `prop`
    /// via uncertain prototype writes, opaque instance/prototype members, or factored
    /// escaped-class unknown-prototype overrides.
    #[must_use]
    #[inline]
    pub fn may_override_inst_member(&self, class_site: InstId, prop: Sym) -> bool {
        self.global_own_non_bridge_inst_member_syms.contains(&prop)
            || self.global_opaque_inst_members
            || self.opaque_inst_member_classes.contains(&class_site)
            || self
                .member_index
                .may_own_non_bridge_inst_members
                .contains(&(class_site, prop))
            || (self.is_escaped_cls_site(class_site)
                && (self.is_escaped_unknown_proto_sym(prop)
                    || self.has_escaped_unknown_proto_opaque()))
    }

    /// Build a deterministic (`N20`) per-class index of own non-bridge instance
    /// member [`Sym`]s from [`Self::own_non_bridge_inst_members`] so single-pass
    /// superclass walks can record all own shadowing members of `cls_site` in
    /// `O(own_members(cls_site))`.
    #[must_use]
    pub(crate) fn build_own_non_bridge_inst_props_by_class(
        &self,
    ) -> DetHashMap<InstId, Box<[Sym]>> {
        index_inst_props_by_class(&self.own_non_bridge_inst_members)
    }

    /// Build a deterministic (`N20`) per-class index of may-overridden non-bridge
    /// instance member [`Sym`]s from `member_index.may_own_non_bridge_inst_members`
    /// so single-pass superclass walks maintain `may_shadowed` in `O(1)` per getter.
    #[must_use]
    pub(crate) fn build_may_own_non_bridge_inst_props_by_class(
        &self,
    ) -> DetHashMap<InstId, Box<[Sym]>> {
        index_inst_props_by_class(&self.member_index.may_own_non_bridge_inst_members)
    }

    /// Whether `call_inst` is an identity class-decorator call.
    #[must_use]
    #[inline]
    pub fn is_observed_decorator_call(&self, call_inst: InstId) -> bool {
        self.observed_decorator_calls.contains(&call_inst)
    }

    /// Whether `call_inst` is a root component registration call.
    #[must_use]
    #[inline]
    pub fn is_root_registration_call(&self, call_inst: InstId) -> bool {
        self.root_registration_calls.contains(&call_inst)
    }

    /// Whether `func` is a zero-arg route factory closure.
    #[must_use]
    #[inline]
    pub fn is_route_factory_func(&self, func: FuncId) -> bool {
        self.route_factory_funcs.contains(&func)
    }

    /// Whether `call_inst` is a benign prototype polyfill `Reflect.set` call.
    #[must_use]
    #[inline]
    pub fn is_polyfill_reflect_set(&self, call_inst: InstId) -> bool {
        self.polyfill_reflect_set_calls.contains(&call_inst)
    }

    /// Look up `(param_obj, callback)` for an immediate animation/transition helper call.
    #[must_use]
    #[inline]
    pub fn animate_to_call(&self, call_inst: InstId) -> Option<(ValueId, ValueId)> {
        self.animate_to_calls.get(&call_inst).copied()
    }

    /// Look up a [`DataSourceIterCall`] at `call_inst`.
    #[must_use]
    #[inline]
    pub fn data_source_call(&self, call_inst: InstId) -> Option<&DataSourceIterCall> {
        self.data_source_calls.get(&call_inst)
    }

    /// Interned `onFinish` callback property symbols.
    #[must_use]
    #[inline]
    pub fn on_finish_syms(&self) -> &[Sym] {
        &self.on_finish_syms
    }

    /// Interned `(method_sym, DataSourceMethodKind)` pairs.
    #[must_use]
    #[inline]
    pub fn data_source_method_syms(&self) -> &[(Sym, DataSourceMethodKind)] {
        &self.data_source_method_syms
    }

    /// Whether `sym` is a data-change listener callback method symbol.
    #[must_use]
    #[inline]
    pub fn is_listener_method_sym(&self, sym: Sym) -> bool {
        self.listener_method_syms.contains(&sym)
    }

    /// Whether `class_site` directly extends an external reactive view base class.
    #[must_use]
    #[inline]
    pub fn is_direct_sdk_view_class(&self, class_site: InstId) -> bool {
        self.reactive_view_classes.contains(&class_site)
            && !self.class_super_site.contains_key(&class_site)
    }

    /// Whether `class_site` directly extends an external host lifecycle base class.
    #[must_use]
    #[inline]
    pub fn is_direct_sdk_lifecycle_class(&self, class_site: InstId) -> bool {
        self.sdk_lifecycle_classes.contains(&class_site)
            && !self.class_super_site.contains_key(&class_site)
    }

    /// Whether `class_site` directly extends either an external reactive view or host lifecycle base.
    #[must_use]
    #[inline]
    pub fn is_direct_sdk_base_class(&self, class_site: InstId) -> bool {
        self.is_direct_sdk_view_class(class_site) || self.is_direct_sdk_lifecycle_class(class_site)
    }

    /// Whether `class_site` (directly or transitively) extends an external reactive view or host lifecycle base.
    #[must_use]
    #[inline]
    pub fn is_sdk_base_subclass(&self, class_site: InstId) -> bool {
        self.reactive_view_classes.contains(&class_site)
            || self.sdk_lifecycle_classes.contains(&class_site)
    }

    /// Whether `load_inst` is an `Op::LoadSuper` targeting a known external SDK base method.
    #[must_use]
    #[inline]
    pub fn is_sdk_super_method_load(&self, load_inst: InstId) -> bool {
        self.sdk_super_method_loads.contains(&load_inst)
    }

    /// Look up `Some(returns_this_or_primitive)` for a `super.<method>(...)` call on an external SDK base.
    #[must_use]
    #[inline]
    pub fn sdk_super_method_call(&self, call_inst: InstId) -> Option<bool> {
        self.sdk_super_calls.get(&call_inst).copied()
    }

    /// Look up a statically resolved [`ChannelApiCall`] at `call_inst`.
    #[must_use]
    #[inline]
    pub fn channel_api_call(&self, call_inst: InstId) -> Option<ChannelApiCall> {
        self.channel_api_calls.get(&call_inst).copied()
    }

    /// Whether `call_inst` is a statically resolved [`ChannelApiCall`].
    #[must_use]
    #[inline]
    pub fn is_channel_api_call(&self, call_inst: InstId) -> bool {
        self.channel_api_calls.contains_key(&call_inst)
    }

    /// Whether `call_inst` constructs a new storage-handle instance (`ChannelApiCall::NewHandle`).
    #[must_use]
    #[inline]
    pub fn is_new_channel_handle_call(&self, call_inst: InstId) -> bool {
        matches!(
            self.channel_api_calls.get(&call_inst),
            Some(ChannelApiCall::NewHandle { .. })
        )
    }

    /// Look up a candidate dynamic [`CandChannelHandleCall`] at `call_inst`.
    #[must_use]
    #[inline]
    pub fn cand_channel_handle_call(&self, call_inst: InstId) -> Option<CandChannelHandleCall> {
        self.cand_channel_handle_calls.get(&call_inst).copied()
    }

    /// Receiver `ValueId` of a `LoadProp` feeding a candidate storage-handle call.
    #[must_use]
    #[inline]
    pub fn cand_channel_handle_load_recv(&self, load_inst: InstId) -> Option<ValueId> {
        self.cand_channel_handle_loads.get(&load_inst).copied()
    }

    /// Whether `sym` is a storage-handle method symbol.
    #[must_use]
    #[inline]
    pub fn is_channel_handle_method_sym(&self, sym: Sym) -> bool {
        self.channel_handle_method_syms.contains(&sym)
    }

    /// Look up the [`ChannelDomain`] when `load_inst` loads a component's bound storage handle.
    #[must_use]
    #[inline]
    pub fn view_channel_handle_load(&self, load_inst: InstId) -> Option<ChannelDomain> {
        self.view_channel_handle_loads.get(&load_inst).copied()
    }

    /// All functions performing writes to `domain`.
    #[must_use]
    #[inline]
    pub fn all_channel_writer_funcs(&self, domain: ChannelDomain) -> &[FuncId] {
        &self.all_channel_writer_funcs[domain.idx()]
    }

    /// Functions performing dynamic-key writes to `domain`.
    #[must_use]
    #[inline]
    pub fn dyn_channel_writer_funcs(&self, domain: ChannelDomain) -> &[FuncId] {
        &self.dyn_channel_writer_funcs[domain.idx()]
    }

    /// Functions performing constant-key writes to `(domain, key)`.
    #[must_use]
    #[inline]
    pub fn channel_writer_funcs_for_key(&self, domain: ChannelDomain, key: Sym) -> &[FuncId] {
        self.channel_writer_funcs_by_key[domain.idx()]
            .get(&key)
            .map_or(&[], Box::as_ref)
    }

    /// Whether any dynamic/catch-all read exists on `domain`.
    #[must_use]
    #[inline]
    pub fn has_any_dyn_channel_read(&self, domain: ChannelDomain) -> bool {
        self.has_any_dyn_channel_read[domain.idx()]
    }

    /// Total write site count on `domain`.
    #[must_use]
    #[inline]
    pub fn channel_write_site_count(&self, domain: ChannelDomain) -> usize {
        self.channel_write_site_count[domain.idx()]
    }

    /// Dynamic-key write site count on `domain`.
    #[must_use]
    #[inline]
    pub fn dyn_channel_write_site_count(&self, domain: ChannelDomain) -> usize {
        self.dyn_channel_write_site_count[domain.idx()]
    }

    /// Caller-weighted dynamic-key write pressure on `domain` for [`ChannelCanaryPolicy`].
    #[must_use]
    pub fn dyn_channel_write_pressure(
        &self,
        domain: ChannelDomain,
        base: &crate::callgraph::CallGraph,
    ) -> usize {
        use crate::dataflow::ifds::CallGraphOracle;
        let caller_sum: usize = self
            .dyn_channel_writer_funcs(domain)
            .iter()
            .map(|&wf| base.callers_of(wf).len().max(1))
            .sum();
        caller_sum.saturating_add(self.dyn_channel_write_site_count(domain))
    }

    /// Look up the internal superclass `DefineClass` site of `class_site`.
    #[must_use]
    #[inline]
    pub fn class_super_of(&self, class_site: InstId) -> Option<InstId> {
        self.class_super_site.get(&class_site).copied()
    }

    /// Look up a [`DeclareWatchCall`] at `call_inst`.
    #[must_use]
    #[inline]
    pub fn declare_watch_call(&self, call_inst: InstId) -> Option<DeclareWatchCall> {
        self.declare_watch_calls.get(&call_inst).copied()
    }

    /// Look up a [`ViewRenderCall`] at `call_inst`.
    #[must_use]
    #[inline]
    pub fn view_render_call(&self, call_inst: InstId) -> Option<&ViewRenderCall> {
        self.view_render_calls.get(&call_inst)
    }

    /// Look up a [`ViewParamSyncCall`] at `call_inst`.
    #[must_use]
    #[inline]
    pub fn view_param_sync_call(&self, call_inst: InstId) -> Option<ViewParamSyncCall> {
        self.view_param_sync_calls.get(&call_inst).copied()
    }

    /// Whether `call_inst` is a confirmed void/primitive bookkeeping call on a reactive view.
    #[must_use]
    #[inline]
    pub fn is_view_this_bookkeeping_call(&self, call_inst: InstId) -> bool {
        self.bookkeeping_calls.contains(&call_inst)
    }

    /// Whether `call_inst` is a candidate dynamic bookkeeping call on a reactive view.
    #[must_use]
    #[inline]
    pub fn is_view_cand_bookkeeping_call(&self, call_inst: InstId) -> bool {
        self.cand_bookkeeping_calls.contains(&call_inst)
    }

    /// Whether `sym` is a reactive view bookkeeping method name symbol.
    #[must_use]
    #[inline]
    pub fn is_view_bookkeeping_sym(&self, sym: Sym) -> bool {
        self.bookkeeping_syms.contains(&sym)
    }

    /// Whether `class_site` or any internal superclass defines an instance member named `prop`.
    #[must_use]
    pub fn view_hierarchy_defines_member(&self, class_site: InstId, prop: Sym) -> bool {
        if self.global_opaque_inst_members
            || self.global_own_non_bridge_inst_member_syms.contains(&prop)
        {
            return true;
        }
        let mut cur = class_site;
        let mut visited = HashSet::new();
        while visited.insert(cur) {
            if self.has_own_non_bridge_inst_member(cur, prop)
                || self.has_opaque_inst_member(cur)
                || self.bridges_by_class_prop.contains_key(&(cur, prop))
                || self.accessor_lookup.contains_key(&AccessorKey {
                    class_site: cur,
                    placement: Placement::Instance,
                    prop,
                })
            {
                return true;
            }
            match self.class_super_site.get(&cur) {
                Some(&sup) => cur = sup,
                None => break,
            }
        }
        false
    }

    /// Receiver `ValueId` of a `LoadProp` feeding a reactive view SDK method call.
    #[must_use]
    #[inline]
    pub fn view_method_load_recv(&self, load_inst: InstId) -> Option<ValueId> {
        self.view_method_loads.get(&load_inst).copied()
    }

    /// Whether `call_inst` returns the singleton subscriber-registry object.
    #[must_use]
    #[inline]
    pub fn is_subscriber_registry_get_call(&self, call_inst: InstId) -> bool {
        self.subscriber_registry_get_calls.contains(&call_inst)
    }

    /// Whether `sym` is a pure no-op method on the singleton subscriber-registry object.
    #[must_use]
    #[inline]
    pub fn is_subscriber_registry_noop_sym(&self, sym: Sym) -> bool {
        self.subscriber_registry_noop_syms.contains(&sym)
    }

    /// Whether `call_inst` invokes a callback indirectly via framework helpers
    /// (`animate_to_calls`, `data_source_calls`, `declare_watch_calls`, or `view_render_calls`).
    #[must_use]
    #[inline]
    pub fn is_indirect_callback_call(&self, call_inst: InstId) -> bool {
        self.animate_to_calls.contains_key(&call_inst)
            || self.data_source_calls.contains_key(&call_inst)
            || self.declare_watch_calls.contains_key(&call_inst)
            || self.view_render_calls.contains_key(&call_inst)
    }

    /// Unshadowed [`LifecycleMethod`] entries along `class_site`'s internal
    /// superclass chain.
    #[must_use]
    pub fn view_lifecycle_methods_of(&self, class_site: InstId) -> Vec<LifecycleMethod> {
        let mut out: Vec<LifecycleMethod> = Vec::new();
        let mut shadowed_syms: HashSet<Sym> = HashSet::new();
        let mut cur = class_site;
        let mut visited = HashSet::new();
        while visited.insert(cur) {
            if let Some(list) = self.view_lifecycle_methods.get(&cur) {
                for &ViewLifecycleEntry {
                    prop: sym,
                    func: mfid,
                    takes_params_obj: takes_params,
                } in list
                {
                    if !shadowed_syms.contains(&sym) && !out.iter().any(|m| m.func == mfid) {
                        out.push(LifecycleMethod {
                            func: mfid,
                            takes_params_obj: takes_params,
                        });
                    }
                }
                for entry in list {
                    shadowed_syms.insert(entry.prop);
                }
            }
            match self.class_super_site.get(&cur) {
                Some(&sup) => cur = sup,
                None => break,
            }
        }
        out
    }

    /// Whether `prop` is registered as a host-injected instance property.
    #[must_use]
    #[inline]
    pub fn is_host_injected_inst_prop(&self, prop: Sym) -> bool {
        self.host_injected_inst_props.contains(&prop)
    }

    /// Whether `prop` may be defined on an external host lifecycle base class.
    #[must_use]
    #[inline]
    pub fn is_host_lifecycle_base_prop(&self, prop: Sym) -> bool {
        self.host_lifecycle_base_props.contains(&prop)
    }

    /// Register factored unknown-constructor prototype overrides across
    /// `escaped_cls_sites` (`O(|C| + |W|)` storage without materializing
    /// `(escaped_cls, prop)` pairs into [`Self::own_non_bridge_inst_members`]).
    pub fn set_escaped_unknown_proto_overrides(
        &mut self,
        escaped_cls_sites: HashSet<InstId>,
        syms: HashSet<Sym>,
        opaque: bool,
    ) {
        if escaped_cls_sites.is_empty() && syms.is_empty() && !opaque {
            self.member_index.escaped_proto_overrides = None;
        } else {
            self.member_index.escaped_proto_overrides =
                Some(Box::new(EscapedUnknownProtoOverrides {
                    escaped_cls_sites,
                    escaped_unknown_proto_syms: syms,
                    escaped_unknown_proto_opaque: opaque,
                }));
        }
    }

    /// Whether `class_site` is registered in the factored escaped-class override set.
    #[must_use]
    #[inline]
    pub fn is_escaped_cls_site(&self, class_site: InstId) -> bool {
        self.member_index
            .escaped_proto_overrides
            .as_deref()
            .is_some_and(|ov| ov.escaped_cls_sites.contains(&class_site))
    }

    /// Whether `prop` is registered in the factored unknown-constructor prototype override set.
    #[must_use]
    #[inline]
    pub fn is_escaped_unknown_proto_sym(&self, prop: Sym) -> bool {
        self.member_index
            .escaped_proto_overrides
            .as_deref()
            .is_some_and(|ov| ov.escaped_unknown_proto_syms.contains(&prop))
    }

    /// Whether an opaque unknown-constructor prototype write applies to at least one escaped class.
    #[must_use]
    #[inline]
    pub fn has_escaped_unknown_proto_opaque(&self) -> bool {
        self.member_index
            .escaped_proto_overrides
            .as_deref()
            .is_some_and(|ov| ov.escaped_unknown_proto_opaque && !ov.escaped_cls_sites.is_empty())
    }

    /// Whether `class_site` defines an opaque or dynamic non-static member/prototype property.
    #[must_use]
    #[inline]
    pub fn has_opaque_inst_member(&self, class_site: InstId) -> bool {
        self.global_opaque_inst_members
            || self.opaque_inst_member_classes.contains(&class_site)
            || self
                .member_index
                .escaped_proto_overrides
                .as_deref()
                .is_some_and(|ov| {
                    ov.escaped_unknown_proto_opaque && ov.escaped_cls_sites.contains(&class_site)
                })
    }

    /// Whether `prop` is proven free of inherited setters or non-writable descriptors
    /// on `ReactiveView` SDK base prototypes.
    #[must_use]
    #[inline]
    pub fn is_reactive_view_setter_free_prop(&self, prop: Sym) -> bool {
        self.reactive_view_setter_free_props.contains(&prop)
    }
}

fn synthesize_missing_class_accessors(
    by_cls_tmp: &mut BTreeMap<InstId, Vec<AttachedClassAccessor>>,
    in_by_cls: &DetHashSet<(AccessorKey, bool, FuncId)>,
    sorted_extra_keys: &[AccessorKey],
    multi_lookup: &DetHashMap<AccessorKey, MultiAccessorPair>,
) {
    for &key in sorted_extra_keys {
        let Some(multi) = multi_lookup.get(&key) else {
            continue;
        };
        let gs = multi.getters.as_slice();
        let ss = multi.setters.as_slice();
        let has_missing_g = gs.iter().any(|&g| !in_by_cls.contains(&(key, false, g)));
        let has_missing_s = ss.iter().any(|&s| !in_by_cls.contains(&(key, true, s)));
        if !has_missing_g && !has_missing_s {
            continue;
        }
        let mut g_iter = gs
            .iter()
            .copied()
            .filter(|&g| !in_by_cls.contains(&(key, false, g)));
        let mut s_iter = ss
            .iter()
            .copied()
            .filter(|&s| !in_by_cls.contains(&(key, true, s)));
        let list = by_cls_tmp.entry(key.class_site).or_default();
        loop {
            let next_g = g_iter.next();
            let next_s = s_iter.next();
            if next_g.is_none() && next_s.is_none() {
                break;
            }
            list.push(AttachedClassAccessor {
                attach_inst: None,
                class_site: key.class_site,
                is_static: key.placement.is_static(),
                prop: key.prop,
                getter: next_g,
                setter: next_s,
            });
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AllocLattice {
    TopUnset,
    CleanSingle(ValueId),
    Poisoned,
}

struct EsDominanceFacts {
    peel_root: Vec<u32>,
    has_prim_seed: Vec<bool>,
    not_pure_prim: Vec<bool>,
    single_clean_alloc_obj: Vec<AllocLattice>,
    object_proto_clean: bool,
}

#[inline]
fn has_val_bit(bits: &[bool], v: ValueId) -> bool {
    bits.get(v.index()).copied().unwrap_or(false)
}

fn propagate_forward_bool(
    succ_off: &[u32],
    succ_dst: &[ValueId],
    bits: &mut [bool],
    queue: &mut Vec<ValueId>,
) {
    while let Some(u) = queue.pop() {
        let ui = u.index();
        let Some(&start_u32) = succ_off.get(ui) else {
            continue;
        };
        let Some(&end_u32) = succ_off.get(ui + 1) else {
            continue;
        };
        for &v in &succ_dst[start_u32 as usize..end_u32 as usize] {
            if let Some(slot) = bits.get_mut(v.index())
                && !*slot
            {
                *slot = true;
                queue.push(v);
            }
        }
    }
}

fn alloc_shape_has_accessor_or_proto(module: &Module, shape: ConstId) -> bool {
    match module.consts.get(shape) {
        Some(ConstView::ObjectLiteral(entries)) => entries.iter().any(|entry| {
            let is_proto_key = matches!(
                module.consts.get(entry.key),
                Some(ConstView::String(s)) if module.sym.resolve(s) == Some("__proto__")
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
            is_proto_key || is_accessor_val
        }),
        Some(ConstView::ArrayLiteral(items)) => items.iter().any(|&cid| {
            matches!(
                module.consts.get(cid),
                Some(ConstView::AccessorPlaceholder)
                    | Some(ConstView::MethodRef {
                        kind: LitMethodKind::Getter | LitMethodKind::Setter,
                        ..
                    })
            ) || matches!(
                module.consts.get(cid),
                Some(ConstView::String(s)) if module.sym.resolve(s) == Some("__proto__")
            )
        }),
        _ => false,
    }
}

fn is_pure_prim_const_es(module: &Module, cid: ConstId) -> bool {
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

impl EsDominanceFacts {
    #[inline]
    fn peel(&self, v: ValueId) -> ValueId {
        self.peel_root
            .get(v.index())
            .map_or(v, |&raw| ValueId::new(raw))
    }

    #[inline]
    fn is_definite_class_val(
        &self,
        module: &Module,
        val_cls: &SlotFlow<May<InstId>>,
        v: ValueId,
    ) -> bool {
        let pv = self.peel(v);
        if matches!(
            module.value(pv).and_then(|val| match val.def {
                ValueDef::Inst(iid) => module.inst(iid).map(|i| &i.op),
                _ => None,
            }),
            Some(Op::DefineClass(_) | Op::DefineSendableClass(_))
        ) {
            return true;
        }
        val_cls
            .value(v)
            .or_else(|| val_cls.value(pv))
            .is_some_and(|f| f.is_closed() && !f.known.is_empty())
    }

    #[inline]
    fn is_pure_prim(&self, v: ValueId) -> bool {
        has_val_bit(&self.has_prim_seed, v) && !has_val_bit(&self.not_pure_prim, v)
    }

    #[inline]
    fn is_clean_single_alloc_obj(&self, v: ValueId) -> bool {
        matches!(
            self.single_clean_alloc_obj.get(v.index()),
            Some(AllocLattice::CleanSingle(_))
        )
    }

    fn build(
        module: &Module,
        val_cls: &SlotFlow<May<InstId>>,
        proto_to_cls: &SlotFlow<May<InstId>>,
    ) -> Self {
        let num_values = module.values.len();

        // 1. Build forward CSR adjacency over `Mov` / `CheckCast` / `ThrowUndefinedIfHole*` / `Phi`
        //    edges (`src -> dst`) and unary carrier CSR (`src -> dst`) in `O(|V| + |E|)`.
        let mut succ_deg = vec![0u32; num_values];
        let mut carrier_deg = vec![0u32; num_values];
        for vi in 0..num_values {
            let v = ValueId::new(vi as u32);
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
                        carrier_deg[src.index()] = carrier_deg[src.index()].saturating_add(1);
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
        let mut carrier_off = vec![0u32; num_values + 1];
        for i in 0..num_values {
            succ_off[i + 1] = succ_off[i].saturating_add(succ_deg[i]);
            carrier_off[i + 1] = carrier_off[i].saturating_add(carrier_deg[i]);
        }
        let mut succ_dst = vec![ValueId::new(0); succ_off[num_values] as usize];
        let mut carrier_dst = vec![ValueId::new(0); carrier_off[num_values] as usize];
        let mut succ_cur = succ_off[..num_values].to_vec();
        let mut carrier_cur = carrier_off[..num_values].to_vec();

        let mut peel_root = vec![u32::MAX; num_values];
        let mut q: Vec<ValueId> = Vec::new();

        for (vi, root_slot) in peel_root.iter_mut().enumerate() {
            let v = ValueId::new(vi as u32);
            let mut is_unary_carrier = false;
            if let Some(ValueDef::Inst(iid)) = module.value(v).map(|vd| vd.def)
                && let Some(op) = module.inst(iid).map(|i| &i.op)
            {
                match op {
                    Op::Mov { src }
                    | Op::CheckCast { val: src, .. }
                    | Op::ThrowUndefinedIfHole { value: src, .. }
                    | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                        if *src != v && src.index() < num_values {
                            is_unary_carrier = true;
                            let pos = succ_cur[src.index()] as usize;
                            succ_dst[pos] = v;
                            succ_cur[src.index()] += 1;

                            let cpos = carrier_cur[src.index()] as usize;
                            carrier_dst[cpos] = v;
                            carrier_cur[src.index()] += 1;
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
            if !is_unary_carrier {
                *root_slot = v.raw();
                q.push(v);
            }
        }

        while let Some(u) = q.pop() {
            let root = peel_root[u.index()];
            let start = carrier_off[u.index()] as usize;
            let end = carrier_off[u.index() + 1] as usize;
            for &dst in &carrier_dst[start..end] {
                if peel_root[dst.index()] == u32::MAX {
                    peel_root[dst.index()] = root;
                    q.push(dst);
                }
            }
        }
        for (vi, slot) in peel_root.iter_mut().enumerate() {
            if *slot == u32::MAX {
                *slot = vi as u32;
            }
        }
        drop((
            succ_deg,
            carrier_deg,
            succ_cur,
            carrier_cur,
            carrier_off,
            carrier_dst,
        ));

        let peel_fast =
            |v: ValueId| -> ValueId { peel_root.get(v.index()).map_or(v, |&r| ValueId::new(r)) };
        let is_def_cls_fast = |v: ValueId| -> bool {
            let pv = peel_fast(v);
            if matches!(
                module.value(pv).and_then(|val| match val.def {
                    ValueDef::Inst(iid) => module.inst(iid).map(|i| &i.op),
                    _ => None,
                }),
                Some(Op::DefineClass(_) | Op::DefineSendableClass(_))
            ) {
                return true;
            }
            val_cls
                .value(v)
                .or_else(|| val_cls.value(pv))
                .is_some_and(|f| f.is_closed() && !f.known.is_empty())
        };

        // 2. Monotone forward boolean propagation (`O(|V| + |E|)` each, zero resets):
        //    (a) `may_alias_global_this`
        let mut may_alias_global_this = vec![false; num_values];
        for (vi, slot) in may_alias_global_this.iter_mut().enumerate() {
            let v = ValueId::new(vi as u32);
            let is_seed = match module.value(v).and_then(|vd| match vd.def {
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
            if is_seed {
                *slot = true;
                q.push(v);
            }
        }
        propagate_forward_bool(&succ_off, &succ_dst, &mut may_alias_global_this, &mut q);

        //    (b) `may_alias_object_global`
        let mut may_alias_object_global = vec![false; num_values];
        for (vi, slot) in may_alias_object_global.iter_mut().enumerate() {
            let v = ValueId::new(vi as u32);
            let is_seed = match module.value(v).and_then(|vd| match vd.def {
                ValueDef::Inst(iid) => module.inst(iid).map(|i| &i.op),
                _ => None,
            }) {
                Some(Op::TryGetGlobal { name, .. }) => module.sym.resolve(*name) == Some("Object"),
                Some(Op::LoadProp { object, name }) => {
                    has_val_bit(&may_alias_global_this, *object)
                        && module.sym.resolve(*name) == Some("Object")
                }
                Some(Op::LoadPropDyn { object, key }) => {
                    has_val_bit(&may_alias_global_this, *object)
                        && !matches!(
                            classify_dyn_prop_key(module, *key),
                            FieldKey::Named(s) if module.sym.resolve(s) != Some("Object")
                        )
                }
                _ => false,
            };
            if is_seed {
                *slot = true;
                q.push(v);
            }
        }
        propagate_forward_bool(&succ_off, &succ_dst, &mut may_alias_object_global, &mut q);

        //    (c) `may_alias_object_proto`
        let mut may_alias_object_proto = vec![false; num_values];
        for (vi, slot) in may_alias_object_proto.iter_mut().enumerate() {
            let v = ValueId::new(vi as u32);
            let is_seed = match module.value(v).and_then(|vd| match vd.def {
                ValueDef::Inst(iid) => module.inst(iid).map(|i| &i.op),
                _ => None,
            }) {
                Some(Op::LoadProp { object, name }) => match module.sym.resolve(*name) {
                    Some("__proto__") => true,
                    Some("prototype") => has_val_bit(&may_alias_object_global, *object),
                    _ => false,
                },
                Some(Op::LoadPropDyn { object, key }) => {
                    match classify_dyn_prop_key(module, *key) {
                        FieldKey::Named(s) => match module.sym.resolve(s) {
                            Some("__proto__") => true,
                            Some("prototype") => has_val_bit(&may_alias_object_global, *object),
                            _ => false,
                        },
                        _ => has_val_bit(&may_alias_object_global, *object),
                    }
                }
                _ => false,
            };
            if is_seed {
                *slot = true;
                q.push(v);
            }
        }
        propagate_forward_bool(&succ_off, &succ_dst, &mut may_alias_object_proto, &mut q);

        //    (d) `has_prim_seed` & `not_pure_prim`, plus `has_non_obj_proto_seed` & `not_known_non_obj_proto`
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

            // Pure-primitive seeding (`Mov` / `ThrowUndefinedIfHole*` / non-empty `Phi` start unset):
            if matches!(vd.ty, erek_ir::Ty::DynPrim(_)) {
                has_prim_seed[vi] = true;
                q_prim_seed.push(v);
            } else {
                match vd.def {
                    ValueDef::Const(cid) => {
                        if is_pure_prim_const_es(module, cid) {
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
                            if is_pure_prim_const_es(module, *cid) {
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
                        Some(
                            Op::Mov { src }
                            | Op::ThrowUndefinedIfHole { value: src, .. }
                            | Op::ThrowUndefinedIfHoleWithName { value: src, .. },
                        ) if *src != v => {}
                        Some(Op::Phi { entries }) if !entries.is_empty() => {}
                        _ => {
                            not_pure_prim[vi] = true;
                            q_not_prim.push(v);
                        }
                    },
                }
            }

            // Known non-`Object.prototype` target seeding:
            let pv = peel_fast(v);
            let known_cls_or_proto = proto_to_cls
                .value(v)
                .or_else(|| proto_to_cls.value(pv))
                .is_some_and(|pf| !pf.has_overflow() && !pf.has_escaped() && !pf.known.is_empty())
                || is_def_cls_fast(v);
            if known_cls_or_proto {
                has_non_obj_proto_seed[vi] = true;
                q_non_obj_seed.push(v);
            } else {
                match vd.def {
                    ValueDef::Inst(iid) => match module.inst(iid).map(|i| &i.op) {
                        Some(
                            Op::Mov { src }
                            | Op::CheckCast { val: src, .. }
                            | Op::ThrowUndefinedIfHole { value: src, .. }
                            | Op::ThrowUndefinedIfHoleWithName { value: src, .. },
                        ) if *src != v => {}
                        Some(Op::Phi { entries }) if !entries.is_empty() => {}
                        Some(
                            Op::AllocObject { .. }
                            | Op::AllocArray { .. }
                            | Op::AllocClosure { .. }
                            | Op::AllocRegExp { .. }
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
                                && is_def_cls_fast(*object) =>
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

        propagate_forward_bool(&succ_off, &succ_dst, &mut has_prim_seed, &mut q_prim_seed);
        propagate_forward_bool(&succ_off, &succ_dst, &mut not_pure_prim, &mut q_not_prim);
        propagate_forward_bool(
            &succ_off,
            &succ_dst,
            &mut has_non_obj_proto_seed,
            &mut q_non_obj_seed,
        );
        propagate_forward_bool(
            &succ_off,
            &succ_dst,
            &mut not_known_non_obj_proto,
            &mut q_not_non_obj,
        );

        let is_known_non_obj_proto = |v: ValueId| -> bool {
            has_val_bit(&has_non_obj_proto_seed, v) && !has_val_bit(&not_known_non_obj_proto, v)
        };
        let may_be_obj_or_proto = |v: ValueId| -> bool {
            has_val_bit(&may_alias_object_global, v) || has_val_bit(&may_alias_object_proto, v)
        };

        // 3. Scan instructions once in `O(|Insts|)` to check `object_proto_clean` and seed
        //    backward `tainted_alloc_reach` roots for `single_clean_alloc_obj`.
        let mut object_proto_clean = true;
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

        for fd in &module.functions {
            if fd.blocks.is_empty() {
                continue;
            }
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::AllocObject { shape } => {
                            if let Some(r) = inst.result
                                && alloc_shape_has_accessor_or_proto(module, *shape)
                            {
                                mark_hazard_target(r);
                            }
                        }
                        Op::DefineGetterSetterByValue { obj, .. }
                        | Op::SetObjectWithProto { obj, .. } => {
                            mark_hazard_target(*obj);
                            if object_proto_clean
                                && (!is_known_non_obj_proto(*obj) || may_be_obj_or_proto(*obj))
                            {
                                object_proto_clean = false;
                            }
                        }
                        Op::StoreGlobal { name, value }
                        | Op::StoreGlobalRecord { name, value, .. }
                        | Op::TryStoreGlobal { name, value } => {
                            if object_proto_clean
                                && (module.sym.resolve(*name) == Some("Object")
                                    || may_be_obj_or_proto(*value))
                            {
                                object_proto_clean = false;
                            }
                        }
                        Op::PutLexVar { value, .. }
                        | Op::StoreModuleVar { value, .. }
                        | Op::Return { value: Some(value) } => {
                            if object_proto_clean && may_be_obj_or_proto(*value) {
                                object_proto_clean = false;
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
                            if module.sym.resolve(*name) == Some("__proto__") {
                                mark_hazard_target(*object);
                                if object_proto_clean && !is_known_non_obj_proto(*object) {
                                    object_proto_clean = false;
                                }
                            }
                            if object_proto_clean
                                && (may_be_obj_or_proto(*object)
                                    || may_be_obj_or_proto(*value)
                                    || (has_val_bit(&may_alias_global_this, *object)
                                        && module.sym.resolve(*name) == Some("Object")))
                            {
                                object_proto_clean = false;
                            }
                        }
                        Op::DefineMethod { object, name, .. } => {
                            if module.sym.resolve(*name) == Some("__proto__") {
                                mark_hazard_target(*object);
                            }
                            if object_proto_clean
                                && (may_be_obj_or_proto(*object)
                                    || (has_val_bit(&may_alias_global_this, *object)
                                        && module.sym.resolve(*name) == Some("Object")))
                            {
                                object_proto_clean = false;
                            }
                        }
                        Op::StorePropDyn { object, key, value }
                        | Op::StoreOwnPropDyn {
                            object, key, value, ..
                        } => {
                            mark_hazard_target(*object);
                            if object_proto_clean
                                && (may_be_obj_or_proto(*object)
                                    || may_be_obj_or_proto(*value)
                                    || (has_val_bit(&may_alias_global_this, *object)
                                        && !matches!(
                                            classify_dyn_prop_key(module, *key),
                                            FieldKey::Named(s) if module.sym.resolve(s) != Some("Object")
                                        )))
                            {
                                object_proto_clean = false;
                            }
                        }
                        Op::StorePropIdx { object, value, .. }
                        | Op::StoreOwnPropIdx { object, value, .. }
                        | Op::StoreElem {
                            arr: object,
                            val: value,
                            ..
                        } => {
                            mark_hazard_target(*object);
                            if object_proto_clean
                                && (has_val_bit(&may_alias_global_this, *object)
                                    || may_be_obj_or_proto(*object)
                                    || may_be_obj_or_proto(*value))
                            {
                                object_proto_clean = false;
                            }
                        }
                        Op::DeleteProp { object, key } => {
                            if object_proto_clean
                                && (may_be_obj_or_proto(*object)
                                    || (has_val_bit(&may_alias_global_this, *object)
                                        && !matches!(
                                            classify_dyn_prop_key(module, *key),
                                            FieldKey::Named(s) if module.sym.resolve(s) != Some("Object")
                                        )))
                            {
                                object_proto_clean = false;
                            }
                        }
                        Op::CopyDataProps { dst, .. } => {
                            mark_hazard_target(*dst);
                            if object_proto_clean
                                && (has_val_bit(&may_alias_global_this, *dst)
                                    || may_be_obj_or_proto(*dst))
                            {
                                object_proto_clean = false;
                            }
                        }
                        Op::Call {
                            callee, this, args, ..
                        } => {
                            for &arg in args {
                                mark_hazard_target(arg);
                                if object_proto_clean && may_be_obj_or_proto(arg) {
                                    object_proto_clean = false;
                                }
                            }
                            if let Some(recv) = *this {
                                mark_hazard_target(recv);
                            }
                            let pcal = peel_fast(*callee);
                            let callee_load = module
                                .value(pcal)
                                .and_then(|v| match v.def {
                                    ValueDef::Inst(ciid) => module.inst(ciid).map(|i| &i.op),
                                    _ => None,
                                })
                                .and_then(|op| match op {
                                    Op::LoadProp {
                                        object: cal_obj,
                                        name,
                                    } => Some((*cal_obj, *name)),
                                    _ => None,
                                });
                            if let Some(recv) = *this
                                && object_proto_clean
                                && has_val_bit(&may_alias_object_proto, recv)
                            {
                                let is_pure_proto_query = callee_load
                                    .and_then(|(_, n)| module.sym.resolve(n))
                                    .is_some_and(|s| {
                                        matches!(
                                            s,
                                            "hasOwnProperty"
                                                | "toString"
                                                | "toLocaleString"
                                                | "valueOf"
                                                | "isPrototypeOf"
                                                | "propertyIsEnumerable"
                                        )
                                    });
                                if !is_pure_proto_query {
                                    object_proto_clean = false;
                                }
                            }
                            if let Some((cal_obj, mname)) = callee_load {
                                match module.sym.resolve(mname) {
                                    Some(
                                        "defineProperty" | "defineProperties" | "setPrototypeOf",
                                    ) => {
                                        if let Some(&target) = args.first() {
                                            mark_hazard_target(target);
                                            if object_proto_clean && !is_known_non_obj_proto(target)
                                            {
                                                object_proto_clean = false;
                                            }
                                        }
                                    }
                                    Some("__defineGetter__" | "__defineSetter__") => {
                                        let recv = this.unwrap_or(cal_obj);
                                        mark_hazard_target(recv);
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
                }
            }
        }

        // 4. Backward BFS over `Mov`/`CheckCast`/`ThrowUndefinedIfHole*`/`Phi` inputs to taint
        //    any `Op::AllocObject` reaching an accessor/proto/call hazard (`O(|V| + |E|)`).
        while let Some(cur) = back_q.pop() {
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

        // 5. Monotone 3-state forward propagation (`TopUnset < CleanSingle(id) < Poisoned`)
        //    for `single_clean_alloc_obj` (`O(|V| + |E|)`).
        let mut single_clean_alloc_obj = vec![AllocLattice::TopUnset; num_values];
        let mut alloc_q: Vec<ValueId> = Vec::new();
        for vi in 0..num_values {
            let v = ValueId::new(vi as u32);
            let seed = match module.value(v).map(|vd| vd.def) {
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
            };
            if seed != AllocLattice::TopUnset {
                single_clean_alloc_obj[vi] = seed;
                alloc_q.push(v);
            }
        }

        while let Some(u) = alloc_q.pop() {
            let u_state = single_clean_alloc_obj[u.index()];
            if u_state == AllocLattice::TopUnset {
                continue;
            }
            let start = succ_off[u.index()] as usize;
            let end = succ_off[u.index() + 1] as usize;
            for &v in &succ_dst[start..end] {
                let cur = single_clean_alloc_obj[v.index()];
                let next = match (cur, u_state) {
                    (AllocLattice::Poisoned, _) | (_, AllocLattice::Poisoned) => {
                        AllocLattice::Poisoned
                    }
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
                    single_clean_alloc_obj[v.index()] = next;
                    alloc_q.push(v);
                }
            }
        }

        Self {
            peel_root,
            has_prim_seed,
            not_pure_prim,
            single_clean_alloc_obj,
            object_proto_clean,
        }
    }
}

fn es_op_interrupts_proto_dominance(
    module: &Module,
    op: &Op,
    val_cls: &SlotFlow<May<InstId>>,
    dom_facts: &EsDominanceFacts,
) -> bool {
    match op {
        Op::Call { .. }
        | Op::CallStatic { .. }
        | Op::CallVirt { .. }
        | Op::EtsCallByName { .. }
        | Op::NewObject { .. }
        | Op::DynamicImport { .. }
        | Op::RequireModule { .. }
        | Op::Await { .. }
        | Op::AwaitUncaught { .. }
        | Op::SuspendGenerator { .. }
        | Op::ResumeGenerator { .. }
        | Op::Throw { .. }
        | Op::ThrowIfSuperNotCalled { .. }
        | Op::ThrowNotExists
        | Op::ThrowPatternNonCoercible
        | Op::ThrowDeleteSuperProperty
        | Op::ThrowConstAssignment { .. }
        | Op::ThrowIfNotObject { .. }
        | Op::LoadPropIdx { .. }
        | Op::LoadPropDyn { .. }
        | Op::LoadSuper { .. }
        | Op::TestProp { .. }
        | Op::DeleteProp { .. }
        | Op::GetPropIterator { .. }
        | Op::NextPropName { .. }
        | Op::GetIterator { .. }
        | Op::GetAsyncIterator { .. }
        | Op::IteratorNext { .. }
        | Op::IteratorReturn { .. }
        | Op::IteratorThrow { .. }
        | Op::ArraySpread { .. }
        | Op::CopyDataProps { .. }
        | Op::CreateObjectWithExcludedKeys { .. }
        | Op::SetObjectWithProto { .. }
        | Op::StorePropIdx { .. }
        | Op::StorePropDyn { .. }
        | Op::StoreSuper { .. } => true,
        Op::LoadModuleVar { kind, .. } => kind.is_lazy(),
        Op::LoadProp { object, name } => {
            !(module.sym.resolve(*name) == Some("prototype")
                && dom_facts.is_definite_class_val(module, val_cls, *object))
        }
        Op::StoreProp { object, name, .. } => {
            !(dom_facts.object_proto_clean
                && module.sym.resolve(*name) != Some("__proto__")
                && dom_facts.is_clean_single_alloc_obj(*object))
        }
        Op::UnaryOp { operand, .. } => !dom_facts.is_pure_prim(*operand),
        Op::BinaryOp { lhs, rhs, .. } | Op::Compare { lhs, rhs, .. } => {
            !dom_facts.is_pure_prim(*lhs) || !dom_facts.is_pure_prim(*rhs)
        }
        Op::StoreOwnPropDyn { key, .. } | Op::DefineGetterSetterByValue { key, .. } => {
            !dom_facts.is_pure_prim(*key)
        }
        _ => false,
    }
}

/// Resolve a direct callable `ValueId` (`DefineFunc`, `AllocClosure`, `MethodRef`, …) to its [`FuncId`].
#[must_use]
#[inline]
pub fn peel_callable_func(module: &Module, cur: ValueId) -> Option<FuncId> {
    erek_ir::query::peel_closure_func(module, cur)
}

/// Match `get <prop>() { return this.<backing_prop>.get(); }` (or `.getUnmonitored()`,
/// optionally wrapped in a `get_raw_object_calls` unwrap call), returning
/// [`RecognizedReactiveGetter`].
#[must_use]
pub fn recognize_reactive_getter_body(
    module: &Module,
    getter_fid: FuncId,
    get_raw_object_calls: &BTreeMap<InstId, ValueId>,
) -> Option<RecognizedReactiveGetter> {
    let fd = module.func(getter_fid)?;
    if fd.is_external || fd.blocks.is_empty() {
        return None;
    }
    let ParamBinding::Precise {
        this_slot: Some(ts),
        ..
    } = param_binding(module, getter_fid)
    else {
        return None;
    };
    let this_val = *fd.params.get(ts)?;

    let match_get_call = |call_iid: InstId| -> Option<Sym> {
        let Op::Call {
            callee,
            this,
            args,
            kind: CallKind::Direct | CallKind::Dynamic,
        } = &module.inst(call_iid)?.op
        else {
            return None;
        };
        if !args.is_empty() {
            return None;
        }
        let pcal = peel_movs(module, *callee);
        let ValueDef::Inst(load_m_iid) = module.value(pcal)?.def else {
            return None;
        };
        let Op::LoadProp {
            object: wrapper_val,
            name: m_sym,
        } = &module.inst(load_m_iid)?.op
        else {
            return None;
        };
        if !matches!(module.sym.resolve(*m_sym), Some("get" | "getUnmonitored")) {
            return None;
        }
        if !this.is_none_or(|t| peel_movs(module, t) == peel_movs(module, *wrapper_val)) {
            return None;
        }
        let pw = peel_movs(module, *wrapper_val);
        let ValueDef::Inst(load_b_iid) = module.value(pw)?.def else {
            return None;
        };
        let Op::LoadProp {
            object: base_this,
            name: backing_prop,
        } = &module.inst(load_b_iid)?.op
        else {
            return None;
        };
        (peel_movs(module, *base_this) == this_val).then_some(*backing_prop)
    };

    let mut found_backing: Option<Sym> = None;
    let mut unwraps_observed = false;
    let mut allowed_calls: HashSet<InstId> = HashSet::new();

    for &b in &fd.blocks {
        let bb = module.block(b)?;
        for &iid in &bb.insts {
            let inst = module.inst(iid)?;
            if let Op::Return { value: Some(rv) } = &inst.op {
                let prv = peel_movs(module, *rv);
                if is_nullish_val(module, prv) {
                    continue;
                }
                let ValueDef::Inst(ret_call_iid) = module.value(prv)?.def else {
                    return None;
                };
                let (bp, unwrapped) =
                    if let Some(&raw_arg) = get_raw_object_calls.get(&ret_call_iid) {
                        let praw = peel_movs(module, raw_arg);
                        let ValueDef::Inst(inner_iid) = module.value(praw)?.def else {
                            return None;
                        };
                        allowed_calls.insert(ret_call_iid);
                        allowed_calls.insert(inner_iid);
                        (match_get_call(inner_iid)?, true)
                    } else {
                        allowed_calls.insert(ret_call_iid);
                        (match_get_call(ret_call_iid)?, false)
                    };
                if let Some(prev) = found_backing
                    && prev != bp
                {
                    return None;
                }
                found_backing = Some(bp);
                unwraps_observed |= unwrapped;
            }
        }
    }

    let bp = found_backing?;
    for &b in &fd.blocks {
        let bb = module.block(b)?;
        for &iid in &bb.insts {
            let inst = module.inst(iid)?;
            match &inst.op {
                Op::Mov { .. }
                | Op::LoadConst(_)
                | Op::LoadGlobalObject
                | Op::TryGetGlobal { .. }
                | Op::LoadModuleVar { .. }
                | Op::GetModuleNamespace { .. }
                | Op::LoadProp { .. }
                | Op::Return { .. }
                | Op::Branch { .. }
                | Op::CondBranch { .. }
                | Op::Switch(_)
                | Op::GetEnv { .. }
                | Op::Unreachable => {}
                Op::Call { .. } if allowed_calls.contains(&iid) => {}
                _ => return None,
            }
        }
    }
    Some(RecognizedReactiveGetter {
        backing_prop: bp,
        unwraps_observed,
    })
}

/// Verify `set <prop>(newValue) { this.<backing_prop>.set(newValue); }` (allowing
/// optional nullish guards and `.reset(newValue)`).
#[must_use]
pub fn recognize_reactive_setter_body(
    module: &Module,
    setter_fid: FuncId,
    expected_backing: Sym,
) -> bool {
    let Some(fd) = module.func(setter_fid) else {
        return false;
    };
    if fd.is_external || fd.blocks.is_empty() {
        return false;
    }
    let ParamBinding::Precise {
        this_slot: Some(ts),
        formal_base,
    } = param_binding(module, setter_fid)
    else {
        return false;
    };
    let Some(&this_val) = fd.params.get(ts) else {
        return false;
    };
    let Some(&new_val_param) = fd.params.get(formal_base) else {
        return false;
    };

    let mut saw_set_call = false;
    for &b in &fd.blocks {
        let Some(bb) = module.block(b) else {
            return false;
        };
        for &iid in &bb.insts {
            let Some(inst) = module.inst(iid) else {
                return false;
            };
            match &inst.op {
                Op::Mov { .. }
                | Op::Phi { .. }
                | Op::LoadConst(_)
                | Op::LoadProp { .. }
                | Op::Compare { .. }
                | Op::UnaryOp { .. }
                | Op::CondBranch { .. }
                | Op::Branch { .. }
                | Op::Switch(_)
                | Op::GetEnv { .. }
                | Op::Unreachable => {}
                Op::Return { value } => {
                    if value.is_some_and(|rv| !is_nullish_val(module, rv)) {
                        return false;
                    }
                }
                Op::Call {
                    callee,
                    this,
                    args,
                    kind: CallKind::Direct | CallKind::Dynamic,
                } => {
                    if args.len() != 1 || peel_movs(module, args[0]) != new_val_param {
                        return false;
                    }
                    let pcal = peel_movs(module, *callee);
                    let Some(ValueDef::Inst(load_m_iid)) = module.value(pcal).map(|v| v.def) else {
                        return false;
                    };
                    let Some(Op::LoadProp {
                        object: wrapper_val,
                        name: m_sym,
                    }) = module.inst(load_m_iid).map(|i| &i.op)
                    else {
                        return false;
                    };
                    if !matches!(module.sym.resolve(*m_sym), Some("set" | "reset")) {
                        return false;
                    }
                    if !this.is_none_or(|t| peel_movs(module, t) == peel_movs(module, *wrapper_val))
                    {
                        return false;
                    }
                    let pw = peel_movs(module, *wrapper_val);
                    let Some(ValueDef::Inst(load_b_iid)) = module.value(pw).map(|v| v.def) else {
                        return false;
                    };
                    let Some(Op::LoadProp {
                        object: base_this,
                        name: backing_prop,
                    }) = module.inst(load_b_iid).map(|i| &i.op)
                    else {
                        return false;
                    };
                    if peel_movs(module, *base_this) != this_val
                        || *backing_prop != expected_backing
                    {
                        return false;
                    }
                    saw_set_call = true;
                }
                _ => return false,
            }
        }
    }
    saw_set_call
}

#[cfg(test)]
mod tests {
    use super::*;
    use erek_ir::module::ClassData;
    use erek_ir::{Const, Dialect, EnvBase, FrameAbi, FuncBuilder, Ty, verify_module};

    #[test]
    fn peel_callable_func_peels_deep_closure_and_guard_chains() {
        let mut m = Module::new();
        let cls_sym = m.sym.intern("Lpkg/CallableCarrier;");
        let cls_id = ClassId::new(m.classes.len() as u32);
        m.classes.push(ClassData::new(cls_sym, cls_sym));

        let target_sym = m.sym.intern("target");
        let target = {
            let mut b = FuncBuilder::new(
                &mut m,
                target_sym,
                FunctionKind::Function,
                Dialect::DynamicEcma,
                FrameAbi::DYNAMIC_DEFAULT,
                &[Ty::Any, Ty::Any, Ty::Any],
            );
            let u = b.const_undefined();
            b.ret(Some(u));
            b.finish()
        };

        let mref_sym = m.sym.intern("mref_target");
        let mref_target = {
            let mut b = FuncBuilder::new(
                &mut m,
                mref_sym,
                FunctionKind::Generator,
                Dialect::DynamicEcma,
                FrameAbi::DYNAMIC_DEFAULT,
                &[Ty::Any, Ty::Any, Ty::Any],
            );
            let u = b.const_undefined();
            b.ret(Some(u));
            b.finish()
        };

        let outer_sym = m.sym.intern("outer");
        let method_sym = m.sym.intern("cb");
        let mut b = FuncBuilder::new(
            &mut m,
            outer_sym,
            FunctionKind::Function,
            Dialect::DynamicEcma,
            FrameAbi::DYNAMIC_DEFAULT,
            &[Ty::Any, Ty::Any, Ty::Any],
        );
        let def_fn = b.emit_val(
            Op::DefineFunc {
                env: EnvBase::Current,
                body: target,
                captures: Vec::new(),
                length: 0,
            },
            Ty::Any,
        );
        let clos = b.emit_val(Op::AllocClosure { func: def_fn }, Ty::Any);
        let proto_obj = b.const_undefined();
        let mut cur = b.emit_val(
            Op::DefineMethod {
                object: proto_obj,
                name: method_sym,
                func: clos,
                length: 0,
            },
            Ty::Any,
        );
        for i in 0..24 {
            cur = if i % 2 == 0 {
                b.emit_val(Op::Mov { src: cur }, Ty::Any)
            } else {
                b.emit_val(
                    Op::CheckCast {
                        val: cur,
                        target: cls_id,
                        non_null: false,
                    },
                    Ty::Any,
                )
            };
        }
        let mref_val = b.const_val(Const::method_ref(mref_target));
        let gen_val = b.emit_val(Op::CreateGenerator { func: mref_val }, Ty::Any);
        b.ret(Some(gen_val));
        let _ = b.finish();

        let report = verify_module(&m);
        assert!(
            report.is_ok(),
            "test module must pass verify_module: {:?}",
            report.errors
        );
        assert_eq!(peel_callable_func(&m, cur), Some(target));
        assert_eq!(peel_callable_func(&m, gen_val), Some(mref_target));
    }

    #[test]
    fn depth_33_unknown_lex_frame_preserves_class_identity_and_blocks_partial_singleton() {
        use crate::testutil::{add_func_named, add_param, emit, emit_void, entry_of, mk_module};
        use erek_ir::DefineClassData;

        let build_depth33_case = |with_conflicting_unknown_write: bool| {
            let mut m = mk_module();
            let base_ctor = add_func_named(&mut m, "BaseCtor");
            let b_bc = entry_of(&m, base_ctor);
            emit_void(&mut m, b_bc, Op::Return { value: None });

            let sub_ctor = add_func_named(&mut m, "SubCtor");
            let b_sc = entry_of(&m, sub_ctor);
            emit_void(&mut m, b_sc, Op::Return { value: None });

            let getter_fn = add_func_named(&mut m, "get_val");
            let b_gf = entry_of(&m, getter_fn);
            emit_void(&mut m, b_gf, Op::Return { value: None });

            let driver = add_func_named(&mut m, "depth33_driver");
            let ext_param = add_param(&mut m, driver, 0);
            let dyn_key = add_param(&mut m, driver, 1);
            let b = entry_of(&m, driver);

            // Outer frame #0 + 32 inner frames = 33 explicit pushes, evicting frame #0
            // past `MAX_ENV_CHAIN_DEPTH = 32` so `level: 32` queries have `env_ids_at == &[]`.
            let _ = emit(
                &mut m,
                b,
                Op::NewLexEnv {
                    parent: EnvBase::Current,
                    num_vars: 1,
                    kind: LexEnvKind::Plain,
                },
            );
            let empty_members = m.consts.push_array([]);
            let base_cls_val = emit(
                &mut m,
                b,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: base_ctor,
                    heritage: None,
                    members: empty_members,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let base_cls_iid = match m.value(base_cls_val).expect("val").def {
                ValueDef::Inst(i) => i,
                other => panic!("expected inst, got {other:?}"),
            };
            // Store `BaseCls` in frame #0 (`level: 0` here, known `eid`).
            emit_void(
                &mut m,
                b,
                Op::PutLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    value: base_cls_val,
                    kind: LexEnvKind::Plain,
                },
            );

            for _ in 0..32 {
                let _ = emit(
                    &mut m,
                    b,
                    Op::NewLexEnv {
                        parent: EnvBase::Current,
                        num_vars: 1,
                        kind: LexEnvKind::Plain,
                    },
                );
            }

            if with_conflicting_unknown_write {
                // Unknown-env `PutLexVar` (`level: 32` -> `eids.is_empty()`) writing a
                // non-class value to `slot: 0`: must prevent partial singleton certification
                // while still keeping `BaseCls` for dynamic prototype mutation invalidation!
                emit_void(
                    &mut m,
                    b,
                    Op::PutLexVar {
                        env: EnvBase::Current,
                        level: 32,
                        slot: 0,
                        value: ext_param,
                        kind: LexEnvKind::Plain,
                    },
                );
            }

            // Unknown-env `GetLexVar` (`level: 32` -> `eids.is_empty()`).
            let loaded_base = emit(
                &mut m,
                b,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 32,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            assert!(
                StaticLexEnvIndex::build(&m, &ModuleLinkTable::build(&m))
                    .env_ids_at(match m.value(loaded_base).expect("val").def {
                        ValueDef::Inst(i) => i,
                        other => panic!("expected inst, got {other:?}"),
                    })
                    .is_empty()
            );

            let sub_cls_val = emit(
                &mut m,
                b,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: sub_ctor,
                    heritage: Some(loaded_base),
                    members: empty_members,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let sub_cls_iid = match m.value(sub_cls_val).expect("val").def {
                ValueDef::Inst(i) => i,
                other => panic!("expected inst, got {other:?}"),
            };

            let proto_sym = m.sym.intern("prototype");
            let prop_sym = m.sym.intern("val");
            let prop_cid = m.consts.push(Const::String(prop_sym));
            let prop_key = emit(&mut m, b, Op::LoadConst(prop_cid));
            let undef_cid = m.consts.push(Const::Undefined);
            let undef_val = emit(&mut m, b, Op::LoadConst(undef_cid));
            let getter_clos = emit(
                &mut m,
                b,
                Op::DefineFunc {
                    body: getter_fn,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
            );
            let proto_val = emit(
                &mut m,
                b,
                Op::LoadProp {
                    object: loaded_base,
                    name: proto_sym,
                },
            );
            let attach_iid = InstId::new(m.insts.len() as u32);
            let _ = emit(
                &mut m,
                b,
                Op::DefineGetterSetterByValue {
                    obj: proto_val,
                    key: prop_key,
                    getter: getter_clos,
                    setter: undef_val,
                    set_name: undef_val,
                },
            );
            if with_conflicting_unknown_write {
                // Dynamic store on `loaded_base.prototype` must STILL mark `BaseCls` opaque!
                emit_void(
                    &mut m,
                    b,
                    Op::StorePropDyn {
                        object: proto_val,
                        key: dyn_key,
                        value: ext_param,
                    },
                );
            }
            emit_void(&mut m, b, Op::Return { value: None });

            let links = ModuleLinkTable::build(&m);
            let lex_env = StaticLexEnvIndex::build(&m, &links);
            let model =
                ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(&m, &links, &lex_env);
            (model, base_cls_iid, sub_cls_iid, attach_iid)
        };

        // 1. Unambiguous depth-33 lexical slot (`0` conflicting writes): preserves `BaseCls`
        //    across `eids.is_empty()` for heritage and prototype accessor attachment.
        let (clean_model, base_clean, sub_clean, attach_clean) = build_depth33_case(false);
        assert_eq!(
            clean_model.class_super_site.get(&sub_clean).copied(),
            Some(base_clean)
        );
        assert!(clean_model.is_sealed_accessor_attach(attach_clean));

        // 2. Conflicting unknown write to `slot: 0`: refuses partial singleton certification
        //    (`class_super_site == None`, `!is_sealed_accessor_attach`) while STILL invalidating
        //    `BaseCls` as an opaque instance-member class under `StorePropDyn`!
        let (conflict_model, base_conf, sub_conf, attach_conf) = build_depth33_case(true);
        assert_eq!(
            conflict_model.class_super_site.get(&sub_conf).copied(),
            None
        );
        assert!(!conflict_model.is_sealed_accessor_attach(attach_conf));
        assert!(conflict_model.has_opaque_inst_member(base_conf));
    }

    #[test]
    fn phi_external_ctor_depth33_blocks_singleton_33_class_saturation_invalidates_and_70_hop_66_deep_hierarchy_resolves()
     {
        use crate::testutil::{
            add_block, add_func_named, add_param, emit, emit_void, entry_of, link, mk_module,
        };
        use erek_ir::module::{
            ClassRole, EsModule, ExportDecl, ImportDecl, ModuleRecord, ModuleRecordKind,
            ModuleRequest,
        };
        use erek_ir::op::{ModuleVarKind, PhiInput};
        use erek_ir::{DefineClassData, Edge, EdgeKind};

        // ── Part A: `Phi(Base, externalCtor)` stored into depth-33 lexical slot ──
        {
            let mut m = mk_module();
            let base_ctor = add_func_named(&mut m, "BaseCtorPhi");
            let b_bc = entry_of(&m, base_ctor);
            emit_void(&mut m, b_bc, Op::Return { value: None });
            let sub_ctor = add_func_named(&mut m, "SubCtorPhi");
            let b_sc = entry_of(&m, sub_ctor);
            emit_void(&mut m, b_sc, Op::Return { value: None });
            let getter_fn = add_func_named(&mut m, "get_phi_prop");
            let b_gf = entry_of(&m, getter_fn);
            emit_void(&mut m, b_gf, Op::Return { value: None });

            let driver = add_func_named(&mut m, "phi_depth33_driver");
            let cond = add_param(&mut m, driver, 0);
            let ext_ctor = add_param(&mut m, driver, 1);
            let b_entry = entry_of(&m, driver);
            let b_left = add_block(&mut m, driver);
            let b_right = add_block(&mut m, driver);
            let b_join = add_block(&mut m, driver);

            // Outer frame #0 pushed before branching; 32 inner frames pushed after `Phi`!
            let _ = emit(
                &mut m,
                b_entry,
                Op::NewLexEnv {
                    parent: EnvBase::Current,
                    num_vars: 1,
                    kind: LexEnvKind::Plain,
                },
            );
            let empty_members = m.consts.push_array([]);
            let base_cls = emit(
                &mut m,
                b_entry,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: base_ctor,
                    heritage: None,
                    members: empty_members,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            emit_void(
                &mut m,
                b_entry,
                Op::CondBranch {
                    cond,
                    true_dest: b_left,
                    false_dest: b_right,
                },
            );
            link(&mut m, b_entry, b_left);
            link(&mut m, b_entry, b_right);
            emit_void(&mut m, b_left, Op::Branch { dest: b_join });
            link(&mut m, b_left, b_join);
            emit_void(&mut m, b_right, Op::Branch { dest: b_join });
            link(&mut m, b_right, b_join);

            let phi_ctor = emit(
                &mut m,
                b_join,
                Op::Phi {
                    entries: vec![
                        PhiInput {
                            edge: Edge {
                                from: b_left,
                                kind: EdgeKind::Normal,
                            },
                            value: base_cls,
                        },
                        PhiInput {
                            edge: Edge {
                                from: b_right,
                                kind: EdgeKind::Normal,
                            },
                            value: ext_ctor,
                        },
                    ],
                },
            );
            for _ in 0..32 {
                let _ = emit(
                    &mut m,
                    b_join,
                    Op::NewLexEnv {
                        parent: EnvBase::Current,
                        num_vars: 1,
                        kind: LexEnvKind::Plain,
                    },
                );
            }
            emit_void(
                &mut m,
                b_join,
                Op::PutLexVar {
                    env: EnvBase::Current,
                    level: 32,
                    slot: 0,
                    value: phi_ctor,
                    kind: LexEnvKind::Plain,
                },
            );
            let loaded_ctor = emit(
                &mut m,
                b_join,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 32,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            let sub_cls = emit(
                &mut m,
                b_join,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: sub_ctor,
                    heritage: Some(loaded_ctor),
                    members: empty_members,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let sub_cls_iid = match m.value(sub_cls).expect("val").def {
                ValueDef::Inst(i) => i,
                other => panic!("expected inst, got {other:?}"),
            };
            let proto_sym = m.sym.intern("prototype");
            let prop_sym = m.sym.intern("prop");
            let prop_cid = m.consts.push(Const::String(prop_sym));
            let prop_key = emit(&mut m, b_join, Op::LoadConst(prop_cid));
            let undef_cid = m.consts.push(Const::Undefined);
            let undef_val = emit(&mut m, b_join, Op::LoadConst(undef_cid));
            let getter_clos = emit(
                &mut m,
                b_join,
                Op::DefineFunc {
                    body: getter_fn,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
            );
            let proto_val = emit(
                &mut m,
                b_join,
                Op::LoadProp {
                    object: loaded_ctor,
                    name: proto_sym,
                },
            );
            let proto_attach_iid = InstId::new(m.insts.len() as u32);
            let _ = emit(
                &mut m,
                b_join,
                Op::DefineGetterSetterByValue {
                    obj: proto_val,
                    key: prop_key,
                    getter: getter_clos,
                    setter: undef_val,
                    set_name: undef_val,
                },
            );
            let static_attach_iid = InstId::new(m.insts.len() as u32);
            let _ = emit(
                &mut m,
                b_join,
                Op::DefineGetterSetterByValue {
                    obj: loaded_ctor,
                    key: prop_key,
                    getter: getter_clos,
                    setter: undef_val,
                    set_name: undef_val,
                },
            );
            emit_void(&mut m, b_join, Op::Return { value: None });

            let links = ModuleLinkTable::build(&m);
            let lex_env = StaticLexEnvIndex::build(&m, &links);
            let model =
                ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(&m, &links, &lex_env);
            assert_eq!(model.class_super_site.get(&sub_cls_iid).copied(), None);
            assert!(!model.is_sealed_accessor_attach(proto_attach_iid));
            assert!(!model.is_sealed_accessor_attach(static_attach_iid));
        }

        // ── Part B: 33-class saturated `Phi` + dynamic `proto[k] = 1` invalidates 33rd class ──
        {
            let mut m = mk_module();
            let getter_fn = add_func_named(&mut m, "get_33");
            let bg = entry_of(&m, getter_fn);
            emit_void(&mut m, bg, Op::Return { value: None });

            let mut ctors = Vec::with_capacity(33);
            for i in 0..33 {
                let ct = add_func_named(&mut m, &format!("Cls33_{i}"));
                let bc = entry_of(&m, ct);
                emit_void(&mut m, bc, Op::Return { value: None });
                ctors.push(ct);
            }
            let driver = add_func_named(&mut m, "sat_33_driver");
            let disc = add_param(&mut m, driver, 0);
            let dyn_key = add_param(&mut m, driver, 1);
            let b_entry = entry_of(&m, driver);
            let empty_members = m.consts.push_array([]);
            let proto_sym = m.sym.intern("prototype");
            let prop_sym = m.sym.intern("sealed_prop");
            let prop_cid = m.consts.push(Const::String(prop_sym));
            let prop_key = emit(&mut m, b_entry, Op::LoadConst(prop_cid));
            let undef_cid = m.consts.push(Const::Undefined);
            let undef_val = emit(&mut m, b_entry, Op::LoadConst(undef_cid));
            let one_cid = m.consts.push(Const::Number(1.0f64.to_bits()));
            let one_val = emit(&mut m, b_entry, Op::LoadConst(one_cid));
            let getter_clos = emit(
                &mut m,
                b_entry,
                Op::DefineFunc {
                    body: getter_fn,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
            );

            let mut cls_vals = Vec::with_capacity(33);
            let mut cls_iids = Vec::with_capacity(33);
            let mut attach_iids = Vec::with_capacity(33);
            for &ct in &ctors {
                let cv = emit(
                    &mut m,
                    b_entry,
                    Op::DefineClass(Box::new(DefineClassData {
                        ctor: ct,
                        heritage: None,
                        members: empty_members,
                        member_attrs: Vec::new(),
                        count: 0,
                    })),
                );
                let ciid = match m.value(cv).expect("val").def {
                    ValueDef::Inst(i) => i,
                    other => panic!("expected inst, got {other:?}"),
                };
                let pv = emit(
                    &mut m,
                    b_entry,
                    Op::LoadProp {
                        object: cv,
                        name: proto_sym,
                    },
                );
                let att = InstId::new(m.insts.len() as u32);
                let _ = emit(
                    &mut m,
                    b_entry,
                    Op::DefineGetterSetterByValue {
                        obj: pv,
                        key: prop_key,
                        getter: getter_clos,
                        setter: undef_val,
                        set_name: undef_val,
                    },
                );
                cls_vals.push(cv);
                cls_iids.push(ciid);
                attach_iids.push(att);
            }

            let b_join = add_block(&mut m, driver);
            let b_def = add_block(&mut m, driver);
            let mut cases = Vec::with_capacity(32);
            let mut phi_entries = Vec::with_capacity(33);
            for (idx, &cv) in cls_vals[..32].iter().enumerate() {
                let arm = add_block(&mut m, driver);
                let c_cid = m.consts.push(Const::Int32(idx as u32));
                cases.push(erek_ir::op::SwitchCase {
                    value: c_cid,
                    target: arm,
                });
                link(&mut m, b_entry, arm);
                emit_void(&mut m, arm, Op::Branch { dest: b_join });
                link(&mut m, arm, b_join);
                phi_entries.push(PhiInput {
                    edge: Edge {
                        from: arm,
                        kind: EdgeKind::Normal,
                    },
                    value: cv,
                });
            }
            link(&mut m, b_entry, b_def);
            emit_void(&mut m, b_def, Op::Branch { dest: b_join });
            link(&mut m, b_def, b_join);
            phi_entries.push(PhiInput {
                edge: Edge {
                    from: b_def,
                    kind: EdgeKind::Normal,
                },
                value: cls_vals[32],
            });
            emit_void(
                &mut m,
                b_entry,
                Op::Switch(Box::new(erek_ir::op::SwitchData {
                    discriminant: disc,
                    cases,
                    default_dest: b_def,
                })),
            );

            let merged_33_cls = emit(
                &mut m,
                b_join,
                Op::Phi {
                    entries: phi_entries,
                },
            );
            let merged_proto = emit(
                &mut m,
                b_join,
                Op::LoadProp {
                    object: merged_33_cls,
                    name: proto_sym,
                },
            );
            emit_void(
                &mut m,
                b_join,
                Op::StorePropDyn {
                    object: merged_proto,
                    key: dyn_key,
                    value: one_val,
                },
            );
            emit_void(&mut m, b_join, Op::Return { value: None });

            let links = ModuleLinkTable::build(&m);
            let lex_env = StaticLexEnvIndex::build(&m, &links);
            let model =
                ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(&m, &links, &lex_env);
            assert!(
                !model.is_sealed_accessor_attach(attach_iids[32]),
                "33rd class prototype accessor must be unsealed under saturated StorePropDyn"
            );
            assert!(!model.accessors_of_class(cls_iids[32]).is_empty());
            assert!(model.has_opaque_inst_member(cls_iids[32]));
        }

        // ── Part C: 70-hop reverse ESM relay + 66-deep `C65 -> ... -> C0 -> ExternalBase` hierarchy ──
        {
            let mut m = Module::new();
            let hops = 70usize;
            let exp_sym = m.sym.intern("RootViewCls");
            let override_sym = m.sym.intern("customRenderHook");
            let ext_base_sym = m.sym.intern("ExternalComponentBase");

            // Create 70 ESM records in REVERSE order (`rec_69 .. rec_0`) so naive fixed-pass
            // forward iteration (< 70 passes) could never relay `C0` from `rec_0` to `rec_69`!
            let mut rec_classes = vec![ClassId::new(0); hops];
            let mut rec_inits = vec![FuncId::new(0); hops];
            for rev_idx in (0..hops).rev() {
                let spec_str = format!("com.app/relay_{rev_idx}");
                let desc_str = format!("L{spec_str};");
                let rec_sym = m.sym.intern(&spec_str);
                let desc_sym = m.sym.intern(&desc_str);
                let cid = ClassId::new(m.classes.len() as u32);
                let mut cd = ClassData::new(desc_sym, rec_sym);
                cd.role = ClassRole::ModuleRecord;
                m.classes.push(cd);

                let init_sym = m.sym.intern(&format!("init_{rev_idx}"));
                let fid = FuncId::new(m.functions.len() as u32);
                let mut fd =
                    erek_ir::function::FunctionData::new(cid, init_sym, FunctionKind::Function);
                let bid = erek_ir::BlockId::new(m.blocks.len() as u32);
                m.blocks.push(erek_ir::function::Block::default());
                fd.blocks.push(bid);
                m.functions.push(fd);
                m.classes[cid.index()].methods.push(fid);

                let esm = if rev_idx == 0 {
                    EsModule {
                        imports: Vec::new(),
                        exports: vec![ExportDecl::Local {
                            local_name: exp_sym,
                            export_name: exp_sym,
                        }],
                        module_requests: Vec::new(),
                    }
                } else {
                    let prev_spec = m.sym.intern(&format!("com.app/relay_{}", rev_idx - 1));
                    EsModule {
                        imports: vec![ImportDecl::Regular {
                            local_name: exp_sym,
                            import_name: exp_sym,
                            module_request: prev_spec,
                        }],
                        exports: if rev_idx + 1 < hops {
                            vec![ExportDecl::Local {
                                local_name: exp_sym,
                                export_name: exp_sym,
                            }]
                        } else {
                            Vec::new()
                        },
                        module_requests: vec![ModuleRequest {
                            specifier: prev_spec,
                            lazy: false,
                        }],
                    }
                };
                let _ = m.add_module_record(ModuleRecord {
                    name: rec_sym,
                    owner_class: Some(cid),
                    entry_func: Some(fid),
                    kind: ModuleRecordKind::Esm(esm),
                });
                rec_classes[rev_idx] = cid;
                rec_inits[rev_idx] = fid;
            }

            // Populate `rec_0`: defines `C0 extends ExternalComponentBase` + prototype method `customRenderHook`,
            // and stores `C0` into local module var `0`.
            let c0_ctor = add_func_named(&mut m, "C0_ctor");
            let bc0 = entry_of(&m, c0_ctor);
            emit_void(&mut m, bc0, Op::Return { value: None });
            let override_fn = add_func_named(&mut m, "c0_override_fn");
            let bof = entry_of(&m, override_fn);
            emit_void(&mut m, bof, Op::Return { value: None });

            let b0 = entry_of(&m, rec_inits[0]);
            let ext_base_val = emit(
                &mut m,
                b0,
                Op::TryGetGlobal {
                    name: ext_base_sym,
                    default: None,
                },
            );
            let empty_members = m.consts.push_array([]);
            let c0_val = emit(
                &mut m,
                b0,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: c0_ctor,
                    heritage: Some(ext_base_val),
                    members: empty_members,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let c0_iid = match m.value(c0_val).expect("val").def {
                ValueDef::Inst(i) => i,
                other => panic!("expected inst, got {other:?}"),
            };
            let proto_sym = m.sym.intern("prototype");
            let c0_proto = emit(
                &mut m,
                b0,
                Op::LoadProp {
                    object: c0_val,
                    name: proto_sym,
                },
            );
            let ov_clos = emit(
                &mut m,
                b0,
                Op::DefineFunc {
                    body: override_fn,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
            );
            let _ = emit(
                &mut m,
                b0,
                Op::DefineMethod {
                    object: c0_proto,
                    name: override_sym,
                    func: ov_clos,
                    length: 0,
                },
            );
            emit_void(
                &mut m,
                b0,
                Op::StoreModuleVar {
                    index: 0,
                    value: c0_val,
                },
            );
            emit_void(&mut m, b0, Op::Return { value: None });

            // Populate intermediate hops `rec_1 .. rec_68`: `LoadModuleVar(External, 0) -> Mov -> StoreModuleVar(0)`.
            for &hop_init in &rec_inits[1..(hops - 1)] {
                let bh = entry_of(&m, hop_init);
                let imp = emit(
                    &mut m,
                    bh,
                    Op::LoadModuleVar {
                        index: 0,
                        kind: ModuleVarKind::External,
                    },
                );
                let relayed = emit(&mut m, bh, Op::Mov { src: imp });
                emit_void(
                    &mut m,
                    bh,
                    Op::StoreModuleVar {
                        index: 0,
                        value: relayed,
                    },
                );
                emit_void(&mut m, bh, Op::Return { value: None });
            }

            // Populate `rec_69`: loads `C0` after 69 cross-record hops + 1 local hop = 70 module/Mov hops,
            // and builds `C1 -> C0`, `C2 -> C1`, ..., `C65 -> C64` (66 internal classes deep!).
            let mut chain_ctors = Vec::with_capacity(65);
            for d in 1..=65 {
                let ct = add_func_named(&mut m, &format!("C{d}_ctor"));
                let bct = entry_of(&m, ct);
                emit_void(&mut m, bct, Op::Return { value: None });
                chain_ctors.push(ct);
            }
            let b_last = entry_of(&m, rec_inits[hops - 1]);
            let mut prev_cls_val = emit(
                &mut m,
                b_last,
                Op::LoadModuleVar {
                    index: 0,
                    kind: ModuleVarKind::External,
                },
            );
            let mut c_iids = vec![c0_iid];
            for &ct in &chain_ctors {
                let cv = emit(
                    &mut m,
                    b_last,
                    Op::DefineClass(Box::new(DefineClassData {
                        ctor: ct,
                        heritage: Some(prev_cls_val),
                        members: empty_members,
                        member_attrs: Vec::new(),
                        count: 0,
                    })),
                );
                let ciid = match m.value(cv).expect("val").def {
                    ValueDef::Inst(i) => i,
                    other => panic!("expected inst, got {other:?}"),
                };
                c_iids.push(ciid);
                prev_cls_val = cv;
            }
            emit_void(&mut m, b_last, Op::Return { value: None });

            let links = ModuleLinkTable::build(&m);
            let lex_env = StaticLexEnvIndex::build(&m, &links);
            let model =
                ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(&m, &links, &lex_env);

            for d in 1..=65 {
                assert_eq!(
                    model.class_super_site.get(&c_iids[d]).copied(),
                    Some(c_iids[d - 1]),
                    "missing superclass link at depth {d}"
                );
            }
            let c65_iid = c_iids[65];
            assert!(
                model.view_hierarchy_defines_member(c65_iid, override_sym),
                "66-deep class chain must discover C0's override without hitting a 64-class cap"
            );
        }
    }

    #[test]
    fn phi_with_external_ctor_invalidates_unrelated_accessors_and_named_bridges_in_o1() {
        use crate::testutil::{
            add_block, add_func_named, add_param, emit, emit_void, entry_of, link, mk_module,
        };
        use erek_ir::op::PhiInput;
        use erek_ir::{DefineClassData, Edge, EdgeKind};

        // 1. Dynamic `StoreOwnPropDyn(K.prototype, key, val)` where `K = Phi(A, externalCtor)`
        //    (`may_unknown == true, saturated == false, sites == [A]`) must unseal
        //    unrelated class `B`'s prototype getter while preserving its positive
        //    accessor entry (`has_opaque_inst_member == true`) without touching
        //    static accessors or expanding `opaque_inst_member_classes` across all classes.
        {
            let mut m = mk_module();
            let a_ctor = add_func_named(&mut m, "ClsA");
            let ba = entry_of(&m, a_ctor);
            emit_void(&mut m, ba, Op::Return { value: None });
            let b_ctor = add_func_named(&mut m, "ClsB");
            let bb_ctor = entry_of(&m, b_ctor);
            emit_void(&mut m, bb_ctor, Op::Return { value: None });
            let getter_fn = add_func_named(&mut m, "get_x");
            let bg = entry_of(&m, getter_fn);
            emit_void(&mut m, bg, Op::Return { value: None });

            // Put the dynamic store in `fn_writer` BEFORE `fn_defs` defines `B` + attaches getter
            // so post-scan batch invalidation handles arbitrary function declaration order.
            let fn_writer = add_func_named(&mut m, "fn_writer");
            let cond = add_param(&mut m, fn_writer, 0);
            let ext_ctor = add_param(&mut m, fn_writer, 1);
            let dyn_key = add_param(&mut m, fn_writer, 2);
            let fn_defs = add_func_named(&mut m, "fn_defs");

            let empty_members = m.consts.push_array([]);
            let proto_sym = m.sym.intern("prototype");
            let prop_x = m.sym.intern("x");
            let prop_s = m.sym.intern("stat");

            let bw_entry = entry_of(&m, fn_writer);
            let bw_l = add_block(&mut m, fn_writer);
            let bw_r = add_block(&mut m, fn_writer);
            let bw_j = add_block(&mut m, fn_writer);
            let cls_a = emit(
                &mut m,
                bw_entry,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: a_ctor,
                    heritage: None,
                    members: empty_members,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            emit_void(
                &mut m,
                bw_entry,
                Op::CondBranch {
                    cond,
                    true_dest: bw_l,
                    false_dest: bw_r,
                },
            );
            link(&mut m, bw_entry, bw_l);
            link(&mut m, bw_entry, bw_r);
            emit_void(&mut m, bw_l, Op::Branch { dest: bw_j });
            link(&mut m, bw_l, bw_j);
            emit_void(&mut m, bw_r, Op::Branch { dest: bw_j });
            link(&mut m, bw_r, bw_j);

            let k_ctor = emit(
                &mut m,
                bw_j,
                Op::Phi {
                    entries: vec![
                        PhiInput {
                            edge: Edge {
                                from: bw_l,
                                kind: EdgeKind::Normal,
                            },
                            value: cls_a,
                        },
                        PhiInput {
                            edge: Edge {
                                from: bw_r,
                                kind: EdgeKind::Normal,
                            },
                            value: ext_ctor,
                        },
                    ],
                },
            );
            let k_proto = emit(
                &mut m,
                bw_j,
                Op::LoadProp {
                    object: k_ctor,
                    name: proto_sym,
                },
            );
            emit_void(
                &mut m,
                bw_j,
                Op::StoreOwnPropDyn {
                    object: k_proto,
                    key: dyn_key,
                    value: ext_ctor,
                    kind: erek_ir::op::OwnStoreKind::OwnProp,
                },
            );
            emit_void(&mut m, bw_j, Op::Return { value: None });

            let bd = entry_of(&m, fn_defs);
            let b_cls_iid = InstId::new(m.insts.len() as u32);
            let cls_b = emit(
                &mut m,
                bd,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: b_ctor,
                    heritage: None,
                    members: empty_members,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let b_proto = emit(
                &mut m,
                bd,
                Op::LoadProp {
                    object: cls_b,
                    name: proto_sym,
                },
            );
            let x_cid = m.consts.push(Const::String(prop_x));
            let x_key = emit(&mut m, bd, Op::LoadConst(x_cid));
            let s_cid = m.consts.push(Const::String(prop_s));
            let s_key = emit(&mut m, bd, Op::LoadConst(s_cid));
            let undef_cid = m.consts.push(Const::Undefined);
            let undef_val = emit(&mut m, bd, Op::LoadConst(undef_cid));
            let g_clos = emit(
                &mut m,
                bd,
                Op::DefineFunc {
                    body: getter_fn,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
            );
            let proto_att = InstId::new(m.insts.len() as u32);
            let _ = emit(
                &mut m,
                bd,
                Op::DefineGetterSetterByValue {
                    obj: b_proto,
                    key: x_key,
                    getter: g_clos,
                    setter: undef_val,
                    set_name: undef_val,
                },
            );
            let static_att = InstId::new(m.insts.len() as u32);
            let _ = emit(
                &mut m,
                bd,
                Op::DefineGetterSetterByValue {
                    obj: cls_b,
                    key: s_key,
                    getter: g_clos,
                    setter: undef_val,
                    set_name: undef_val,
                },
            );
            emit_void(&mut m, bd, Op::Return { value: None });

            let model = ReactiveModelIndex::from_es_accessors(&m);
            assert!(!model.is_sealed_accessor_attach(proto_att));
            assert!(
                model
                    .non_bridge_accessor_on(b_cls_iid, false, prop_x)
                    .is_some()
            );
            assert!(model.is_sealed_accessor_attach(static_att));
            assert!(
                model
                    .non_bridge_accessor_on(b_cls_iid, true, prop_s)
                    .is_some()
            );
            assert!(model.global_opaque_inst_members);
            assert!(model.opaque_inst_member_classes.is_empty());
            assert!(model.has_opaque_inst_member(b_cls_iid));
            assert!(model.view_hierarchy_defines_member(b_cls_iid, prop_x));
        }

        // 2. Named `StoreProp(K.prototype, "x", fn)` where `K = Phi(A, externalCtor)`
        //    records `x` in `global_own_non_bridge_inst_member_syms` in `O(1)` (`0` per-class
        //    entries) and shadows inherited reactive bridges on unrelated `SubB extends BaseB`.
        {
            let mut m = mk_module();
            let a_ctor = add_func_named(&mut m, "NamedA");
            let ba = entry_of(&m, a_ctor);
            emit_void(&mut m, ba, Op::Return { value: None });
            let base_b_ctor = add_func_named(&mut m, "BaseB");
            let b_base = entry_of(&m, base_b_ctor);
            emit_void(&mut m, b_base, Op::Return { value: None });
            let sub_b_ctor = add_func_named(&mut m, "SubB");
            let b_sub = entry_of(&m, sub_b_ctor);
            emit_void(&mut m, b_sub, Op::Return { value: None });
            let bridge_getter = add_func_named(&mut m, "bridge_get");
            let b_bg = entry_of(&m, bridge_getter);
            emit_void(&mut m, b_bg, Op::Return { value: None });

            let driver = add_func_named(&mut m, "named_uncertain_proto_driver");
            let cond = add_param(&mut m, driver, 0);
            let ext_ctor = add_param(&mut m, driver, 1);
            let b0 = entry_of(&m, driver);
            let bl = add_block(&mut m, driver);
            let br = add_block(&mut m, driver);
            let bj = add_block(&mut m, driver);

            let empty_members = m.consts.push_array([]);
            let cls_a = emit(
                &mut m,
                b0,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: a_ctor,
                    heritage: None,
                    members: empty_members,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let base_b_iid = InstId::new(m.insts.len() as u32);
            let base_b = emit(
                &mut m,
                b0,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: base_b_ctor,
                    heritage: None,
                    members: empty_members,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let sub_b_iid = InstId::new(m.insts.len() as u32);
            let _sub_b = emit(
                &mut m,
                b0,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: sub_b_ctor,
                    heritage: Some(base_b),
                    members: empty_members,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            emit_void(
                &mut m,
                b0,
                Op::CondBranch {
                    cond,
                    true_dest: bl,
                    false_dest: br,
                },
            );
            link(&mut m, b0, bl);
            link(&mut m, b0, br);
            emit_void(&mut m, bl, Op::Branch { dest: bj });
            link(&mut m, bl, bj);
            emit_void(&mut m, br, Op::Branch { dest: bj });
            link(&mut m, br, bj);

            let k_ctor = emit(
                &mut m,
                bj,
                Op::Phi {
                    entries: vec![
                        PhiInput {
                            edge: Edge {
                                from: bl,
                                kind: EdgeKind::Normal,
                            },
                            value: cls_a,
                        },
                        PhiInput {
                            edge: Edge {
                                from: br,
                                kind: EdgeKind::Normal,
                            },
                            value: ext_ctor,
                        },
                    ],
                },
            );
            let proto_sym = m.sym.intern("prototype");
            let prop_x = m.sym.intern("x");
            let prop_y = m.sym.intern("y");
            let backing_x = m.sym.intern("__x");
            let backing_y = m.sym.intern("__y");
            let k_proto = emit(
                &mut m,
                bj,
                Op::LoadProp {
                    object: k_ctor,
                    name: proto_sym,
                },
            );
            emit_void(
                &mut m,
                bj,
                Op::StoreProp {
                    object: k_proto,
                    name: prop_x,
                    value: ext_ctor,
                },
            );
            emit_void(&mut m, bj, Op::Return { value: None });

            let mut model = ReactiveModelIndex::from_es_accessors(&m);
            assert_eq!(model.global_own_non_bridge_inst_member_syms.len(), 1);
            assert!(model.own_non_bridge_inst_members.is_empty());
            assert!(model.has_own_non_bridge_inst_member(sub_b_iid, prop_x));
            assert!(!model.has_own_non_bridge_inst_member(sub_b_iid, prop_y));
            assert!(!model.has_definite_own_non_bridge_inst_member(sub_b_iid, prop_x));
            assert!(model.may_override_inst_member(sub_b_iid, prop_x));
            assert!(!model.may_override_inst_member(sub_b_iid, prop_y));
            assert!(model.view_hierarchy_defines_member(sub_b_iid, prop_x));

            model.bridges_by_class_prop.insert(
                (base_b_iid, prop_x),
                ReactiveAccessorBridge {
                    class_site: base_b_iid,
                    prop: prop_x,
                    backing_prop: backing_x,
                    getter: bridge_getter,
                    setter: None,
                    unwraps_observed: false,
                },
            );
            model.bridges_by_class_prop.insert(
                (base_b_iid, prop_y),
                ReactiveAccessorBridge {
                    class_site: base_b_iid,
                    prop: prop_y,
                    backing_prop: backing_y,
                    getter: bridge_getter,
                    setter: None,
                    unwraps_observed: false,
                },
            );
            model.rebuild_derived_tables();
            // Uncertain prototype writes (`may_override_inst_member`) must NOT erase
            // positive inherited bridges on `SubB`; only definite own members stop
            // `bridge_on` inheritance.
            assert!(model.bridge_on(sub_b_iid, prop_x).is_some());
            assert!(model.bridge_on(sub_b_iid, prop_y).is_some());
            assert!(model.bridge_may_be_overridden_on(sub_b_iid, prop_x));
            assert!(!model.bridge_may_be_overridden_on(sub_b_iid, prop_y));

            model
                .own_non_bridge_inst_members
                .insert((sub_b_iid, prop_x));
            assert!(model.has_definite_own_non_bridge_inst_member(sub_b_iid, prop_x));
            assert_eq!(model.bridge_on(sub_b_iid, prop_x), None);
        }
    }

    #[test]
    fn unmapped_put_lex_var_does_not_fabricate_exact_heritage_on_unrelated_uninitialized_env() {
        use crate::testutil::{add_func_named, emit, emit_void, entry_of, mk_module};
        use erek_ir::op::{DefineClassData, OwnStoreKind};

        let mut m = mk_module();
        let a_ctor = add_func_named(&mut m, "ClsACtor");
        let ba = entry_of(&m, a_ctor);
        emit_void(&mut m, ba, Op::Return { value: None });

        let first_ctor = add_func_named(&mut m, "FirstClsCtor");
        let bf = entry_of(&m, first_ctor);
        emit_void(&mut m, bf, Op::Return { value: None });

        let b_ctor = add_func_named(&mut m, "ClsBCtor");
        let bb = entry_of(&m, b_ctor);
        emit_void(&mut m, bb, Op::Return { value: None });

        let empty_members = m.consts.push_array([]);
        let proto_sym = m.sym.intern("prototype");
        let prop_p = m.sym.intern("definiteCandidate");
        let prop_x = m.sym.intern("mayCandidate");

        // `f_deep` pushes 34 lexical frames (`> MAX_ENV_CHAIN_DEPTH = 32`) and writes
        // `PutLexVar(Plain, level=33, slot=0, ClsA)`, which resolves to `eids = &[]` (unmapped).
        let f_deep = add_func_named(&mut m, "f_deep");
        let b_deep = entry_of(&m, f_deep);
        let mut depth = 0usize;
        while depth < 34 {
            let _ = emit(
                &mut m,
                b_deep,
                Op::NewLexEnv {
                    num_vars: 1,
                    parent: erek_ir::EnvBase::Current,
                    kind: LexEnvKind::Plain,
                },
            );
            depth += 1;
        }
        let cls_a_iid = InstId::new(m.insts.len() as u32);
        let cls_a = emit(
            &mut m,
            b_deep,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: a_ctor,
                heritage: None,
                members: empty_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let put_iid = InstId::new(m.insts.len() as u32);
        emit_void(
            &mut m,
            b_deep,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Current,
                level: 33,
                slot: 0,
                value: cls_a,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut m, b_deep, Op::Return { value: None });

        // Unrelated `f_other` in the same record allocates a fresh `NewLexEnv` (`eid`),
        // never stores to `slot = 0`, reads `hv = GetLexVar(Plain, slot=0)`, and
        // evaluates `ClsB extends hv`.
        let f_other = add_func_named(&mut m, "f_other");
        let b_other = entry_of(&m, f_other);
        let _env = emit(
            &mut m,
            b_other,
            Op::NewLexEnv {
                num_vars: 1,
                parent: erek_ir::EnvBase::Current,
                kind: LexEnvKind::Plain,
            },
        );
        let first_cls_iid = InstId::new(m.insts.len() as u32);
        let first_cls = emit(
            &mut m,
            b_other,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: first_ctor,
                heritage: None,
                members: empty_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let first_proto_raw = emit(
            &mut m,
            b_other,
            Op::LoadProp {
                object: first_cls,
                name: proto_sym,
            },
        );
        let first_proto = emit(
            &mut m,
            b_other,
            Op::Mov {
                src: first_proto_raw,
            },
        );
        let get_iid = InstId::new(m.insts.len() as u32);
        let hv = emit(
            &mut m,
            b_other,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let cls_b_iid = InstId::new(m.insts.len() as u32);
        let _cls_b = emit(
            &mut m,
            b_other,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: b_ctor,
                heritage: Some(hv),
                members: empty_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        // Because `hv` is NOT a definite class value (`is_definite_class_val == false`),
        // `DefineClass(ClsB extends hv)` may throw `TypeError` before this `StoreOwnPropName`
        // executes, so `FirstCls` must NOT record `prop_p` as a definite own member!
        emit_void(
            &mut m,
            b_other,
            Op::StoreOwnPropName {
                object: first_proto,
                name: prop_p,
                value: first_cls,
                kind: OwnStoreKind::OwnProp,
            },
        );
        // Meanwhile `May` candidate `[cls_a_iid]` IS preserved on `hv` alongside `Open(ESCAPED)`.
        let hv_proto = emit(
            &mut m,
            b_other,
            Op::LoadProp {
                object: hv,
                name: proto_sym,
            },
        );
        emit_void(
            &mut m,
            b_other,
            Op::StoreProp {
                object: hv_proto,
                name: prop_x,
                value: first_cls,
            },
        );
        emit_void(&mut m, b_other, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let lex_env = StaticLexEnvIndex::build(&m, &links);
        assert!(lex_env.env_ids_at(put_iid).is_empty());
        assert!(!lex_env.env_ids_at(get_iid).is_empty());

        let model =
            ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(&m, &links, &lex_env);
        // `class_super_site` must NOT link `ClsB` to `ClsA`.
        assert_eq!(model.class_super_of(cls_b_iid), None);
        // `is_definite_class_val(hv)` is `false`, so `ClsB extends hv` interrupted `FirstCls` dominance.
        assert!(!model.has_definite_own_non_bridge_inst_member(first_cls_iid, prop_p));
        assert!(model.may_override_inst_member(first_cls_iid, prop_p));
        // `May` candidate `[cls_a_iid]` is preserved alongside `Open(ESCAPED)` on `hv.prototype`.
        assert!(model.may_override_inst_member(cls_a_iid, prop_x));
        assert!(
            model
                .global_own_non_bridge_inst_member_syms
                .contains(&prop_x)
        );
    }
}
