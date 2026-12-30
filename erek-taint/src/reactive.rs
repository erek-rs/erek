//! Engine-neutral pre-indexed reactive component, wrapper, and cross-component
//! channel taint tables for zero-vtable hot-loop IFDS evaluation.
//!
//! [`ReactiveTaintIndex`] is a 100% monomorphic (`0` `dyn Trait`) dense lookup
//! structure consumed by [`crate::problem::TaintProblem`] during IFDS tabulation,
//! sparse intraprocedural jumping, channel-observer indexing, escape-cone
//! pruning, and witness-path replay. External platform models populate it in a
//! cold pre-indexing phase via [`crate::platform::TaintPlatformModel`].

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

pub use erek_analysis::callgraph::ChannelDomain;
use erek_analysis::callgraph::ReactiveModelIndex;
use erek_analysis::dataflow::heap::{AllocSiteSet, FieldKey};
use erek_analysis::dataflow::{FuncBitSet, StaticLexEnvIndex};
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::query::peel_movs;
use erek_ir::{CallKind, ClassId, FuncId, InstId, LexEnvKind, Module, Op, Sym, ValueId};

/// Scoped class property key `(record_class, class_site, prop)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ScopedPropKey {
    /// Enclosing IR record class identifier.
    pub record_class: ClassId,
    /// Enclosing `DefineClass` / `DefineSendableClass` site, when inside a class definition.
    pub class_site: Option<InstId>,
    /// Property symbol (or bridged reactive accessor peer symbol).
    pub prop: Sym,
}

impl ScopedPropKey {
    /// Construct a [`ScopedPropKey`].
    #[must_use]
    #[inline]
    pub const fn new(record_class: ClassId, class_site: Option<InstId>, prop: Sym) -> Self {
        Self {
            record_class,
            class_site,
            prop,
        }
    }
}

/// Property-store site recording where a reactive channel handle is stored onto
/// an owner object property.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandlePropStore {
    /// Property-store instruction (`Op::StoreProp` / `Op::StoreOwnPropName`).
    pub store_inst: InstId,
    /// Receiver object operand receiving the stored handle.
    pub owner_object: ValueId,
    /// Resolved channel-handle allocation sites flowing into the stored value.
    pub handle_sites: Vec<InstId>,
}

impl HandlePropStore {
    /// Construct a [`HandlePropStore`].
    #[must_use]
    #[inline]
    pub fn new(store_inst: InstId, owner_object: ValueId, handle_sites: Vec<InstId>) -> Self {
        Self {
            store_inst,
            owner_object,
            handle_sites,
        }
    }
}

/// Reactive wrapper `.set(val)` / `.reset(val)` call operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WrapperSetCall {
    /// Reactive wrapper cell receiver value.
    pub receiver: ValueId,
    /// Assigned value operand.
    pub value: ValueId,
}

impl WrapperSetCall {
    /// Construct a [`WrapperSetCall`].
    #[must_use]
    #[inline]
    pub const fn new(receiver: ValueId, value: ValueId) -> Self {
        Self { receiver, value }
    }
}

/// Imperative channel-handle `.set(val)` / `.reset(val)` call operands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandleSetCall {
    /// Resolved channel-handle allocation sites of the receiver.
    pub handle_sites: Vec<InstId>,
    /// Assigned value operand.
    pub value: ValueId,
}

impl HandleSetCall {
    /// Construct a [`HandleSetCall`].
    #[must_use]
    #[inline]
    pub fn new(handle_sites: Vec<InstId>, value: ValueId) -> Self {
        Self {
            handle_sites,
            value,
        }
    }
}

/// Context-provider registration call operand (`context_sym` + provided `value`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextProviderLink {
    /// Synthetic context channel symbol (`context_sym(alias)` or [`CONTEXT_ANY_SYM`]).
    pub context_sym: Sym,
    /// Provided value operand.
    pub value: ValueId,
}

impl ContextProviderLink {
    /// Construct a [`ContextProviderLink`].
    #[must_use]
    #[inline]
    pub const fn new(context_sym: Sym, value: ValueId) -> Self {
        Self { context_sym, value }
    }
}

/// Synthetic channel write operand pairing a target channel symbol with its
/// written value operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChannelValueOperand {
    /// Synthetic context, scoped-param, or storage [`ChannelDomain`] symbol.
    pub channel_sym: Sym,
    /// Written value operand.
    pub value: ValueId,
}

impl ChannelValueOperand {
    /// Construct a [`ChannelValueOperand`].
    #[must_use]
    #[inline]
    pub const fn new(channel_sym: Sym, value: ValueId) -> Self {
        Self { channel_sym, value }
    }
}

/// Candidate wrapper or handle-allocating call site inspected by
/// [`prune_pure_wrapper_channel_reads`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WrapperCandidateSite {
    /// Enclosing function containing `call_inst`.
    pub func: FuncId,
    /// Candidate wrapper/handle allocation call instruction.
    pub call_inst: InstId,
    /// SSA result of `call_inst`, if present.
    pub result: Option<ValueId>,
}

impl WrapperCandidateSite {
    /// Construct a [`WrapperCandidateSite`].
    #[must_use]
    #[inline]
    pub const fn new(func: FuncId, call_inst: InstId, result: Option<ValueId>) -> Self {
        Self {
            func,
            call_inst,
            result,
        }
    }
}

/// Bidirectional heap-store link connecting a context-consumer call site to a
/// matching context-provider call site and its provided value operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContextProviderEdge {
    /// Context-consumer call instruction.
    pub consume_call: InstId,
    /// Matching context-provider call instruction.
    pub provider_call: InstId,
    /// Provided value operand at `provider_call`.
    pub provider_value: ValueId,
}

impl ContextProviderEdge {
    /// Construct a [`ContextProviderEdge`].
    #[must_use]
    #[inline]
    pub const fn new(consume_call: InstId, provider_call: InstId, provider_value: ValueId) -> Self {
        Self {
            consume_call,
            provider_call,
            provider_value,
        }
    }
}

/// Recorded channel write site pairing a synthetic channel symbol with the
/// writing instruction and written value operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ChannelValueWrite {
    /// Synthetic channel symbol written by `inst`.
    pub channel_sym: Sym,
    /// Instruction performing the channel write.
    pub inst: InstId,
    /// Value operand written into `channel_sym`.
    pub value: ValueId,
}

impl ChannelValueWrite {
    /// Construct a [`ChannelValueWrite`].
    #[must_use]
    #[inline]
    pub const fn new(channel_sym: Sym, inst: InstId, value: ValueId) -> Self {
        Self {
            channel_sym,
            inst,
            value,
        }
    }
}

/// Property-store site attaching a reactive wrapper allocation site onto an
/// owner object property.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WrapperOwnerProp {
    /// Property-store instruction (`Op::StoreProp` / `Op::StoreOwnPropName`).
    pub store_inst: InstId,
    /// Receiver object operand receiving the stored wrapper cell.
    pub owner_object: ValueId,
    /// Stored property symbol (or bridged reactive accessor peer symbol).
    pub prop: Sym,
}

impl WrapperOwnerProp {
    /// Construct a [`WrapperOwnerProp`].
    #[must_use]
    #[inline]
    pub const fn new(store_inst: InstId, owner_object: ValueId, prop: Sym) -> Self {
        Self {
            store_inst,
            owner_object,
            prop,
        }
    }
}

/// Synthetic symbol tag for class-scoped one-way component parameter channels (`0x8000_0000..=0x9FFF_FFFE`).
pub const SCOPED_PARAM_SYM_TAG: u32 = 0x8000_0000;

/// Synthetic symbol tag for context channel aliases (`0xA000_0000..=0xBFFF_FFFF`).
pub const CONTEXT_SYM_TAG: u32 = 0xA000_0000;

/// Base synthetic symbol value (`0xE000_0000`) for the 16 dynamically allocated
/// [`ChannelDomain`] bands inside `0xE000_0000..=0xFFFF_FFFB`.
pub const DOMAIN_SYM_BASE: u32 = 0xE000_0000;

/// Bit shift (`25`, `0x0200_0000` stride) partitioning the 16 [`ChannelDomain`] bands.
pub const DOMAIN_SYM_SHIFT: u32 = 25;

/// Per-domain synthetic symbol stride (`1 << 25` = `0x0200_0000`).
pub const DOMAIN_SYM_STRIDE: u32 = 1u32 << DOMAIN_SYM_SHIFT;

/// Per-domain 25-bit payload mask (`0x01FF_FFFF`).
pub const DOMAIN_PAYLOAD_MASK: u32 = DOMAIN_SYM_STRIDE - 1;

/// Top-7-bit mask (`0xFE00_0000`, 25-bit payload per domain) partitioning the 16
/// [`ChannelDomain`] synthetic symbol bands inside `0xE000_0000..=0xFFFF_FFFB`.
pub const DOMAIN_SYM_MASK: u32 = !DOMAIN_PAYLOAD_MASK;

/// Compute the 25-bit-aligned base symbol tag for `domain`.
#[must_use]
#[inline]
pub const fn domain_sym_tag(domain: ChannelDomain) -> u32 {
    DOMAIN_SYM_BASE + (domain.raw() as u32) * DOMAIN_SYM_STRIDE
}

/// Synthetic 25-bit symbol tag for [`ChannelDomain::DOMAIN_0`] channels (`0xE000_0000..=0xE1FF_FFFF`).
pub const DOMAIN_0_SYM_TAG: u32 = domain_sym_tag(ChannelDomain::DOMAIN_0);

/// Synthetic 25-bit symbol tag for [`ChannelDomain::DOMAIN_1`] channels (`0xE200_0000..=0xE3FF_FFFF`).
pub const DOMAIN_1_SYM_TAG: u32 = domain_sym_tag(ChannelDomain::DOMAIN_1);

/// Synthetic 25-bit symbol tag for [`ChannelDomain::DOMAIN_2`] channels (`0xE400_0000..=0xE5FF_FFFF`).
pub const DOMAIN_2_SYM_TAG: u32 = domain_sym_tag(ChannelDomain::DOMAIN_2);

/// Synthetic 25-bit symbol tag for [`ChannelDomain::DOMAIN_3`] channels (`0xE600_0000..=0xE7FF_FFFF`).
pub const DOMAIN_3_SYM_TAG: u32 = domain_sym_tag(ChannelDomain::DOMAIN_3);

/// Wildcard synthetic global symbol for dynamic (non-constant-string) context channel aliases (`0xBFFF_FFFF`).
pub const CONTEXT_ANY_SYM: Sym = Sym::new(CONTEXT_SYM_TAG | 0x1FFF_FFFF);

/// Wildcard synthetic global symbol for dynamic-key [`ChannelDomain::DOMAIN_0`] accesses (`0xE1FF_FFFF`).
pub const DOMAIN_0_ANY_SYM: Sym = Sym::new(DOMAIN_0_SYM_TAG | DOMAIN_PAYLOAD_MASK);

/// Wildcard synthetic global symbol for dynamic-key [`ChannelDomain::DOMAIN_1`] accesses (`0xE3FF_FFFF`).
pub const DOMAIN_1_ANY_SYM: Sym = Sym::new(DOMAIN_1_SYM_TAG | DOMAIN_PAYLOAD_MASK);

/// Wildcard synthetic global symbol for dynamic-key [`ChannelDomain::DOMAIN_2`] accesses (`0xE5FF_FFFF`).
pub const DOMAIN_2_ANY_SYM: Sym = Sym::new(DOMAIN_2_SYM_TAG | DOMAIN_PAYLOAD_MASK);

/// Wildcard synthetic global symbol for dynamic-key [`ChannelDomain::DOMAIN_3`] accesses (`0xE7FF_FFFF`).
pub const DOMAIN_3_ANY_SYM: Sym = Sym::new(DOMAIN_3_SYM_TAG | DOMAIN_PAYLOAD_MASK);

/// Maximum raw `Sym` value occupied by any storage [`ChannelDomain`] symbol (`0xFFFF_FFFB`,
/// leaving `0xFFFF_FFFC..=0xFFFF_FFFF` reserved for sparse field sentinels).
const MAX_STORAGE_CHANNEL_SYM_RAW: u32 = 0xFFFF_FFFB;

/// Synthetic `ValueId` tag (`0x7FFF_0000..=0x7FFF_FFFE`) bridging void lazy-iterator
/// `create` `getData` returns to a paired `pop` call when `create` lacks `inst.result`.
pub const LAZY_BRIDGE_VAL_TAG: u32 = 0x7FFF_0000;

/// Conservative top-element sentinel (`InstId(u32::MAX)`) emitted by
/// [`ReactiveTaintIndex::propagate_channel_handle_vals`] when more than `16` distinct
/// reactive channel-handle creation sites merge into a single SSA, lexical, module, or
/// property carrier.
pub const SATURATED_CHANNEL_HANDLE: InstId = InstId::new(u32::MAX);

/// Exact-match synthetic global channel symbol (`0x9FFF_FFFF`, inside [`SCOPED_PARAM_SYM_TAG`]
/// above [`scoped_param_sym`]'s `0x1FFF_FFFE` clamp) summarizing writes through saturated or
/// `> 32`-site channel handles (including one-way handles) in `O(1)`.
pub(crate) const SATURATED_HANDLE_HEAP_SYM: Sym = Sym::new(SCOPED_PARAM_SYM_TAG | 0x1FFF_FFFF);

/// Exact-match synthetic global channel symbol (`0xDF00_0001`, inside the unused
/// `0xC001_0000..=0xDFFF_FFFE` band) summarizing concrete handle writes when at least one
/// saturated / `> 32`-site `h.get()` reader exists in the module.
pub(crate) const SATURATED_HANDLE_READ_SYM: Sym = Sym::new(0xDF00_0001);

/// Internal `ChannelObserverIndex` two-hop posting key (`0xDF00_0002`) representing the union
/// of all `saturated_all_channel_syms` read by a saturated `h.get()` call without `O(M * K)`
/// per-reader expansion.
pub(crate) const ANY_REGISTERED_HANDLE_CHANNEL_SYM: Sym = Sym::new(0xDF00_0002);

/// Whether `sym` is an exact-match-only synthetic reactive channel symbol
/// ([`is_scoped_param_sym`], [`SATURATED_HANDLE_HEAP_SYM`], or [`SATURATED_HANDLE_READ_SYM`]).
#[must_use]
#[inline]
pub(crate) const fn is_exact_channel_sym(sym: Sym) -> bool {
    is_scoped_param_sym(sym) || sym.raw() == SATURATED_HANDLE_READ_SYM.raw()
}

/// Map a sequential class-scoped component parameter channel index into the
/// collision-free synthetic [`SCOPED_PARAM_SYM_TAG`] namespace (`0x8000_0000..=0x9FFF_FFFE`).
#[must_use]
#[inline]
pub const fn scoped_param_sym(seq: u32) -> Sym {
    let payload = if seq > 0x1FFF_FFFE { 0x1FFF_FFFE } else { seq };
    Sym::new(SCOPED_PARAM_SYM_TAG | payload)
}

/// Whether `sym` belongs to the synthetic class-scoped component parameter
/// channel namespace (`0x8000_0000..=0x9FFF_FFFF`), which has no wildcard symbol.
#[must_use]
#[inline]
pub const fn is_scoped_param_sym(sym: Sym) -> bool {
    (sym.raw() & 0xE000_0000) == SCOPED_PARAM_SYM_TAG
}

/// Map an interned context-channel alias symbol into the collision-free synthetic
/// [`CONTEXT_SYM_TAG`] namespace (`0xA000_0000..=0xBFFF_FFFE`).
#[must_use]
#[inline]
pub const fn context_sym(alias: Sym) -> Sym {
    let raw = alias.raw();
    let payload = if raw > 0x1FFF_FFFE { 0x1FFF_FFFE } else { raw };
    Sym::new(CONTEXT_SYM_TAG | payload)
}

/// Whether `sym` belongs to the synthetic context-channel namespace (`0xA000_0000..=0xBFFF_FFFF`).
#[must_use]
#[inline]
pub const fn is_context_sym(sym: Sym) -> bool {
    (sym.raw() & 0xE000_0000) == CONTEXT_SYM_TAG
}

/// Map an interned storage key symbol into the collision-free 25-bit synthetic namespace
/// for `domain` (domains `0..15` clamp named payloads at `0x01FF_FFFE` below `tag | 0x01FF_FFFF`;
/// domain `15` clamps named payloads at `0x01FF_FFFA` below `0xFFFF_FFFB`).
#[must_use]
#[inline]
pub const fn channel_sym(domain: ChannelDomain, key: Sym) -> Sym {
    let raw = key.raw();
    let max_payload = if (domain.raw() as usize) == ChannelDomain::MAX_DOMAINS - 1 {
        0x01FF_FFFA
    } else {
        DOMAIN_PAYLOAD_MASK - 1
    };
    let payload = if raw > max_payload { max_payload } else { raw };
    Sym::new(domain_sym_tag(domain) | payload)
}

/// Return the dynamic-key wildcard symbol for `domain` (`0xFFFF_FFFB` for domain `15`,
/// `domain_sym_tag(domain) | 0x01FF_FFFF` for domains `0..15`).
#[must_use]
#[inline]
pub const fn channel_any_sym(domain: ChannelDomain) -> Sym {
    if (domain.raw() as usize) == ChannelDomain::MAX_DOMAINS - 1 {
        Sym::new(MAX_STORAGE_CHANNEL_SYM_RAW)
    } else {
        Sym::new(domain_sym_tag(domain) | DOMAIN_PAYLOAD_MASK)
    }
}

/// Resolve an optional constant key [`Sym`] into `domain`'s synthetic symbol,
/// falling back to [`channel_any_sym`] when dynamic (`None`).
#[must_use]
#[inline]
pub fn channel_sym_or_any(domain: ChannelDomain, key: Option<Sym>) -> Sym {
    key.map_or_else(|| channel_any_sym(domain), |k| channel_sym(domain, k))
}

/// Decode the [`ChannelDomain`] owning `sym` if `sym` lies in `0xE000_0000..=0xFFFF_FFFB`.
#[must_use]
#[inline]
pub const fn channel_domain_of_sym(sym: Sym) -> Option<ChannelDomain> {
    let raw = sym.raw();
    if raw < DOMAIN_SYM_BASE || raw > MAX_STORAGE_CHANNEL_SYM_RAW {
        None
    } else {
        ChannelDomain::new(((raw - DOMAIN_SYM_BASE) >> DOMAIN_SYM_SHIFT) as u8)
    }
}

/// Whether `sym` belongs to the given storage `domain` (named or wildcard).
#[must_use]
#[inline]
pub const fn is_domain_sym(domain: ChannelDomain, sym: Sym) -> bool {
    match channel_domain_of_sym(sym) {
        Some(d) => d.raw() == domain.raw(),
        None => false,
    }
}

/// Whether `sym` belongs to [`ChannelDomain::DOMAIN_0`] (`0xE000_0000..=0xE1FF_FFFF`).
#[must_use]
#[inline]
pub const fn is_domain_0_sym(sym: Sym) -> bool {
    is_domain_sym(ChannelDomain::DOMAIN_0, sym)
}

/// Whether `sym` belongs to [`ChannelDomain::DOMAIN_1`] (`0xE200_0000..=0xE3FF_FFFF`).
#[must_use]
#[inline]
pub const fn is_domain_1_sym(sym: Sym) -> bool {
    is_domain_sym(ChannelDomain::DOMAIN_1, sym)
}

/// Whether `sym` belongs to [`ChannelDomain::DOMAIN_2`] (`0xE400_0000..=0xE5FF_FFFF`).
#[must_use]
#[inline]
pub const fn is_domain_2_sym(sym: Sym) -> bool {
    is_domain_sym(ChannelDomain::DOMAIN_2, sym)
}

/// Whether `sym` belongs to [`ChannelDomain::DOMAIN_3`] (`0xE600_0000..=0xE7FF_FFFF`).
#[must_use]
#[inline]
pub const fn is_domain_3_sym(sym: Sym) -> bool {
    is_domain_sym(ChannelDomain::DOMAIN_3, sym)
}

/// Whether `sym` belongs to any storage [`ChannelDomain`] (`0xE000_0000..=0xFFFF_FFFB`).
#[must_use]
#[inline]
pub const fn is_storage_channel_sym(sym: Sym) -> bool {
    let raw = sym.raw();
    raw >= DOMAIN_SYM_BASE && raw <= MAX_STORAGE_CHANNEL_SYM_RAW
}

/// Whether synthetic channel global `gsym` matches a read of `want`.
#[must_use]
#[inline]
pub fn matches_channel_sym(want: Sym, gsym: Sym) -> bool {
    if is_exact_channel_sym(want) {
        gsym == want
    } else if want == CONTEXT_ANY_SYM {
        is_context_sym(gsym)
    } else if is_context_sym(want) {
        gsym == want || gsym == CONTEXT_ANY_SYM
    } else if let Some(dom) = channel_domain_of_sym(want) {
        let any = channel_any_sym(dom);
        if want == any {
            is_domain_sym(dom, gsym)
        } else {
            gsym == want || gsym == any
        }
    } else {
        false
    }
}

/// Metadata for an imperative reactive channel property handle (`get`/`set`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChannelHandleInfo {
    /// Synthetic storage channel symbol (`channel_sym(domain, k)` or `channel_any_sym(domain)`).
    pub channel_sym: Sym,
    /// `true` for two-way handles whose `.set(v)` writes back to `channel_sym`,
    /// `false` for one-way handles.
    pub is_two_way: bool,
}

/// Pre-indexed metadata for a lazy data-source iteration `create` call site.
#[derive(Clone, Debug)]
pub struct LazyIterCreateInfo {
    /// Data-source object operand.
    pub data_source: ValueId,
    /// Resolved `getData(index)` method bodies on `data_source`.
    pub get_data_funcs: Vec<FuncId>,
    /// Item/key generator closures invoked directly at `create` when unpaired with a `pop` call.
    pub unpaired_gen_funcs: Vec<FuncId>,
    /// Candidate heap allocation sites returned by `get_data_funcs` (when unpaired).
    pub get_data_ret_sites: AllocSiteSet,
    /// Optional paired `pop` call instruction in the same function.
    pub paired_pop: Option<InstId>,
    /// Synthetic or SSA bridge value connecting `getData` returns at `create` to `paired_pop`.
    pub bridge_val: Option<ValueId>,
}

/// Pre-indexed metadata for a lazy data-source iteration `pop` call site paired with [`LazyIterCreateInfo`].
#[derive(Clone, Debug)]
pub struct LazyIterPopInfo {
    /// Synthetic or SSA bridge value populated by `create`'s `getData` return flow.
    pub bridge_val: ValueId,
    /// Data-source object operand from the paired `create` call.
    pub data_source: ValueId,
    /// Whether `create` resolved at least one concrete `getData` body.
    pub has_resolved_get_data: bool,
    /// Item/key generator closures invoked at `pop`.
    pub gen_funcs: Vec<FuncId>,
}

/// Pre-indexed metadata for a property-watch registration call (`recv.<watch>(prop_arg, cb)`).
#[derive(Clone, Debug)]
pub struct DeclareWatchInfo {
    /// Component `this` receiver operand.
    pub recv_this: ValueId,
    /// Watched property name operand (forwarded to watch formal `0`).
    pub prop_arg: ValueId,
    /// Resolved watch callback/method bodies.
    pub watch_funcs: Vec<FuncId>,
}

/// Category of a declarative component render closure call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderClosureKind {
    /// Component creation closure (`cb(elmtId, isInitialRender)`).
    ObserveComponent,
    /// Conditional branch update closure (`cb()`).
    IfElseBranch,
}

/// Pre-indexed metadata for a declarative render closure call site.
#[derive(Clone, Debug)]
pub struct RenderClosureInfo {
    /// Render closure kind.
    pub kind: RenderClosureKind,
    /// Resolved render callback bodies.
    pub cb_funcs: Vec<FuncId>,
}

/// Pre-indexed metadata for an array iteration update call (`arr` elements passed to `gen_funcs`).
#[derive(Clone, Debug)]
pub struct ForEachUpdateInfo {
    /// Source array operand.
    pub arr: ValueId,
    /// Resolved element/key generator callback bodies.
    pub gen_funcs: Vec<FuncId>,
    /// Optional wrapper property holding each array element on callback formal `0`:
    /// - `None`: formal `0` of each callback in `gen_funcs` receives `arr[*]` directly.
    /// - `Some(field_sym)`: formal `0` of each callback in `gen_funcs` receives a wrapper
    ///   record `{ [field_sym]: arr[*] }`, so taint on `arr[*].rest` maps to
    ///   `formal0.<field_sym>.rest` while sibling properties on `formal0` (such as an
    ///   index field) remain untainted.
    pub wrap_field: Option<Sym>,
}

/// Pre-indexed metadata for a component parameter synchronization call (`recv[key] = val`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParamSyncCallInfo {
    /// Component receiver operand.
    pub recv_this: ValueId,
    /// Target property [`FieldKey`] (`Named(sym)` or `AnyDynamic`).
    pub key: FieldKey,
    /// Assigned parameter value operand.
    pub val: ValueId,
}

/// Borrowed inputs for [`prune_pure_wrapper_channel_reads`].
pub struct WrapperReadPruneCtx<'a> {
    /// Active IR module.
    pub module: &'a Module,
    /// Cross-module ES linkage table.
    pub links: &'a ModuleLinkTable,
    /// Enclosing `DefineClass` / `DefineSendableClass` site per `FuncId::index()`.
    pub func_class_sites: &'a [Option<InstId>],
    /// Readable channel properties `(ClassId, Option<DefineClass>, prop) -> [Sym]`.
    pub readable_channel_props: &'a HashMap<ScopedPropKey, Vec<Sym>>,
    /// Wrapper `.get()` call sites (`call_iid -> recv_val`).
    pub wrapper_get_calls: &'a HashMap<InstId, ValueId>,
    /// Wrapper `.set(val)` call sites (`call_iid -> WrapperSetCall`).
    pub wrapper_set_calls: &'a HashMap<InstId, WrapperSetCall>,
    /// Handle `.get()` call sites (`call_iid -> [handle_site]`).
    pub handle_get_calls: &'a HashMap<InstId, Vec<InstId>>,
    /// Handle `.set(val)` call sites (`call_iid -> HandleSetCall`).
    pub handle_set_calls: &'a HashMap<InstId, HandleSetCall>,
    /// Pure void/primitive bookkeeping call sites.
    pub bookkeeping_noop_calls: &'a HashSet<InstId>,
    /// Context-provider registration call sites (`call_iid -> ContextProviderLink`).
    pub context_provide_calls: &'a HashMap<InstId, ContextProviderLink>,
    /// Imperative channel handle allocation sites.
    pub channel_handles: &'a HashMap<InstId, ChannelHandleInfo>,
    /// Channel write call sites (`call_iid -> [ChannelValueOperand]`).
    pub channel_write_calls: &'a HashMap<InstId, Vec<ChannelValueOperand>>,
}

#[inline]
fn peel_from_table(module: &Module, peeled: &[ValueId], v: ValueId) -> ValueId {
    peeled
        .get(v.index())
        .copied()
        .unwrap_or_else(|| peel_movs(module, v))
}

fn build_peeled_mov_table(module: &Module) -> Vec<ValueId> {
    const UNCOMPUTED: ValueId = ValueId::new(u32::MAX);
    const IN_STACK: ValueId = ValueId::new(u32::MAX - 1);

    let n_vals = module.values.len().min((u32::MAX - 1) as usize);
    let mut peeled = vec![UNCOMPUTED; n_vals];
    let mut chain: Vec<ValueId> = Vec::new();
    for vi in 0..n_vals {
        if peeled[vi] != UNCOMPUTED {
            continue;
        }
        let mut cur = ValueId::new(vi as u32);
        let root = loop {
            let ci = cur.index();
            if ci >= n_vals {
                break peel_movs(module, cur);
            }
            let st = peeled[ci];
            if st == IN_STACK {
                let mut min_v = cur;
                let mut seen = false;
                for &cv in &chain {
                    if cv == cur {
                        seen = true;
                    }
                    if seen && cv < min_v {
                        min_v = cv;
                    }
                }
                break min_v;
            }
            if st != UNCOMPUTED {
                break st;
            }
            let next_opt = match module.value(cur).map(|val| val.def) {
                Some(erek_ir::ValueDef::Inst(iid)) => match module.inst(iid).map(|i| &i.op) {
                    Some(Op::Mov { src }) => Some(*src),
                    _ => None,
                },
                _ => None,
            };
            let Some(next) = next_opt else {
                peeled[ci] = cur;
                break cur;
            };
            peeled[ci] = IN_STACK;
            chain.push(cur);
            cur = next;
        };
        for cv in chain.drain(..) {
            peeled[cv.index()] = root;
        }
    }
    peeled
}

#[inline]
fn is_plausible_component_this_recv(module: &Module, peeled: &[ValueId], recv: ValueId) -> bool {
    let pv = peel_from_table(module, peeled, recv);
    match module.value(pv).map(|v| v.def) {
        Some(erek_ir::ValueDef::Param(_)) => true,
        Some(erek_ir::ValueDef::Inst(iid)) => matches!(
            module.inst(iid).map(|i| &i.op),
            Some(
                Op::GetLexVar { .. }
                    | Op::Phi { .. }
                    | Op::Call {
                        kind: CallKind::Super
                            | CallKind::SuperForwardAllArgs
                            | CallKind::SuperSpread
                            | CallKind::SuperArrow,
                        ..
                    }
            )
        ),
        _ => false,
    }
}

/// Prune wrapper/handle-allocating calls from `channel_read_calls` (and default-arg
/// `wrapper_init_args`) when their SSA result is used exclusively as a reactive
/// wrapper/handle cell rather than read directly as a raw value.
pub fn prune_pure_wrapper_channel_reads(
    ctx: &WrapperReadPruneCtx<'_>,
    candidates: &[WrapperCandidateSite],
    channel_read_calls: &mut HashMap<InstId, Sym>,
    wrapper_init_args: &mut HashMap<InstId, ValueId>,
) {
    if candidates.is_empty() {
        return;
    }
    let module = ctx.module;
    let peeled_vals = build_peeled_mov_table(module);
    let mut start = 0usize;
    while start < candidates.len() {
        let fid = candidates[start].func;
        let mut end = start + 1;
        while end < candidates.len() && candidates[end].func == fid {
            end += 1;
        }
        let Some(fd) = module.func(fid) else {
            start = end;
            continue;
        };
        let f_cid = ctx.links.func_class(fid).unwrap_or(fd.class_id);
        let cls_site = ctx.func_class_sites.get(fid.index()).copied().flatten();

        let mut mov_outs: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
        let mut uses_of: HashMap<ValueId, Vec<InstId>> = HashMap::new();
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &uiid in &bb.insts {
                let Some(uinst) = module.inst(uiid) else {
                    continue;
                };
                if let Op::Mov { src } = &uinst.op
                    && let Some(dst) = uinst.result
                {
                    mov_outs.entry(*src).or_default().push(dst);
                }
                uinst.op.for_each_operand(|ov| {
                    let list = uses_of.entry(ov).or_default();
                    if list.last() != Some(&uiid) {
                        list.push(uiid);
                    }
                });
            }
        }

        for cand in &candidates[start..end] {
            let cand_iid = cand.call_inst;
            let res_opt = cand.result;
            let mut pure = true;
            if let Some(v_wrap) = res_opt {
                let v_root = peel_from_table(module, &peeled_vals, v_wrap);
                let mut aliases: Vec<ValueId> = vec![v_wrap];
                let mut alias_set: HashSet<ValueId> = HashSet::from([v_wrap]);
                let mut q_idx = 0usize;
                while q_idx < aliases.len() {
                    let cur = aliases[q_idx];
                    q_idx += 1;
                    if let Some(outs) = mov_outs.get(&cur) {
                        for &dst in outs {
                            if alias_set.insert(dst) {
                                aliases.push(dst);
                            }
                        }
                    }
                }

                let is_wrap_val = |v: ValueId| -> bool {
                    alias_set.contains(&v) || peel_from_table(module, &peeled_vals, v) == v_root
                };

                'uses: for &av in &aliases {
                    let Some(use_list) = uses_of.get(&av) else {
                        continue;
                    };
                    for &use_iid in use_list {
                        let Some(uinst) = module.inst(use_iid) else {
                            pure = false;
                            break 'uses;
                        };
                        let ok = match &uinst.op {
                            Op::Mov { src } => alias_set.contains(src),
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
                                is_wrap_val(*value)
                                    && !is_wrap_val(*object)
                                    && is_plausible_component_this_recv(
                                        module,
                                        &peeled_vals,
                                        *object,
                                    )
                                    && ctx
                                        .readable_channel_props
                                        .contains_key(&ScopedPropKey::new(f_cid, cls_site, *name))
                            }
                            Op::Call {
                                callee, this, args, ..
                            } if use_iid != cand_iid => {
                                let no_arg_or_cal =
                                    !is_wrap_val(*callee) && args.iter().all(|&a| !is_wrap_val(a));
                                let modeled_recv = ctx
                                    .wrapper_get_calls
                                    .get(&use_iid)
                                    .is_some_and(|&r| is_wrap_val(r))
                                    || ctx.wrapper_set_calls.get(&use_iid).is_some_and(|ws| {
                                        is_wrap_val(ws.receiver) && !is_wrap_val(ws.value)
                                    })
                                    || (ctx.handle_get_calls.contains_key(&use_iid)
                                        && this.is_some_and(is_wrap_val))
                                    || (ctx
                                        .handle_set_calls
                                        .get(&use_iid)
                                        .is_some_and(|hs| !is_wrap_val(hs.value))
                                        && this.is_some_and(is_wrap_val));
                                (no_arg_or_cal && modeled_recv)
                                    || ctx.bookkeeping_noop_calls.contains(&use_iid)
                                    || ctx.context_provide_calls.contains_key(&use_iid)
                            }
                            _ => false,
                        };
                        if !ok {
                            pure = false;
                            break 'uses;
                        }
                    }
                }
            }
            if pure {
                channel_read_calls.remove(&cand_iid);
                if ctx.channel_handles.contains_key(&cand_iid)
                    && ctx.channel_write_calls.contains_key(&cand_iid)
                {
                    wrapper_init_args.remove(&cand_iid);
                }
            }
        }
        start = end;
    }
}

/// Compact pre-indexed monomorphic (`0` `dyn Trait`) reactive taint transfer
/// tables consumed by [`crate::problem::TaintProblem`].
#[derive(Clone, Debug, Default)]
pub struct ReactiveTaintIndex {
    /// Bidirectional `prop <-> backing_prop` peers from `ReactiveAccessorBridge`s.
    pub bridged_peers: HashMap<Sym, Vec<Sym>>,
    /// Backing wrapper property symbols (`__prop`) across reactive bridges and wrapper stores.
    pub backing_props: HashSet<Sym>,
    /// Enclosing `DefineClass` / `DefineSendableClass` site per `FuncId::index()`.
    pub func_class_sites: Vec<Option<InstId>>,
    /// Reactive wrapper creation instruction sites.
    pub wrapper_sites: HashSet<InstId>,
    /// Wrapper SSA values (`New` / consume / channel-handle results).
    pub wrapper_val_sites: HashSet<ValueId>,
    /// Wrapper constructor/factory call sites (`iid -> initial/synced arg`).
    pub wrapper_init_args: HashMap<InstId, ValueId>,
    /// Call sites reading a synthetic context or storage channel directly into `result`.
    pub channel_read_calls: HashMap<InstId, Sym>,
    /// Call sites writing operands into synthetic channels (`iid -> [ChannelValueOperand]`).
    pub channel_write_calls: HashMap<InstId, Vec<ChannelValueOperand>>,
    /// Confirmed unshadowed direct channel write calls (`iid -> domain`) eligible for thin-wrapper specialization.
    pub confirmed_channel_writes: HashMap<InstId, ChannelDomain>,
    /// Confirmed unshadowed direct channel read calls (`iid -> domain`) eligible for thin-wrapper specialization.
    pub confirmed_channel_reads: HashMap<InstId, ChannelDomain>,
    /// Confirmed unshadowed direct channel `.has(k)` / `.hasProp(k)` query calls allowed inside thin wrappers.
    pub confirmed_channel_has_calls: HashSet<InstId>,
    /// Post-read field-store load sites that induced a dynamic storage channel write (`(load_iid, sym)`).
    pub post_read_dyn_loads: Vec<(InstId, Sym)>,
    /// Call sites to thin channel forwarding wrappers specialized to constant keys.
    pub specialized_thin_channel_calls: HashSet<InstId>,
    /// Internal `inner_call`s of fully-specialized thin channel wrappers pruned from `*_ANY_SYM` tables.
    pub pruned_thin_channel_inner_calls: HashSet<InstId>,
    /// Whether any context-channel write used a dynamic alias ([`CONTEXT_ANY_SYM`]).
    pub has_dynamic_context_writer: bool,
    /// Per-[`ChannelDomain`] flag indicating whether any write used a dynamic key (`channel_any_sym`).
    pub has_dynamic_domain_writer: [bool; ChannelDomain::MAX_DOMAINS],
    /// Functions reading a dynamic context channel ([`CONTEXT_ANY_SYM`]).
    pub dynamic_context_reader_funcs: Vec<FuncId>,
    /// Per-[`ChannelDomain`] functions reading a dynamic key (`channel_any_sym`).
    pub dynamic_domain_reader_funcs: [Vec<FuncId>; ChannelDomain::MAX_DOMAINS],
    /// Context consumer-to-provider heap-store links for `HeapSiteIndex::store_edges`.
    pub context_provider_links: Vec<ContextProviderEdge>,
    /// All channel writes for seeding `raw_globals` and post-store heap reads.
    pub channel_value_operands: Vec<ChannelValueWrite>,
    /// Per-channel `(inst_id, stored_value)` writes for post-store heap-site matching.
    pub channel_writes_by_sym: HashMap<Sym, Vec<(InstId, ValueId)>>,
    /// `ScopedPropKey -> synthetic syms` readable at `LoadProp`.
    pub readable_channel_props: HashMap<ScopedPropKey, Vec<Sym>>,
    /// `ScopedPropKey -> synthetic syms` writable at `StoreProp`/`.set()`.
    pub writable_channel_props: HashMap<ScopedPropKey, Vec<Sym>>,
    /// Wrapper SSA values directly bound to readable synthetic channels (`w.get()`).
    pub readable_wrapper_vals: HashMap<ValueId, Vec<Sym>>,
    /// Wrapper SSA values directly bound to writable synthetic channels (`w.set(v)`).
    pub writable_wrapper_vals: HashMap<ValueId, Vec<Sym>>,
    /// `(synthetic_sym, reader_func)` entries seeded into `GlobalReaderIndex::by_sym`.
    pub channel_global_readers: Vec<(Sym, FuncId)>,
    /// `w.get()` / `w.getUnmonitored()` calls on reactive wrappers (`iid -> wrapper_recv`).
    pub wrapper_get_calls: HashMap<InstId, ValueId>,
    /// `w.set(val)` / `w.reset(val)` calls on reactive wrappers (`iid -> WrapperSetCall`).
    pub wrapper_set_calls: HashMap<InstId, WrapperSetCall>,
    /// Proxy-unwrapping helper calls (`iid -> arg`).
    pub get_raw_object_calls: HashMap<InstId, ValueId>,
    /// Two-way (`SynchedTwoWay`) wrapper creation sites `(child_wrapper_site, init_arg)`.
    pub synched_two_way_inits: Vec<(InstId, ValueId)>,
    /// Fast map `child_wrapper_site -> init_arg` for `.set(v)` reverse sync.
    pub synched_two_way_by_site: HashMap<InstId, ValueId>,
    /// Two-way synced component properties `ScopedPropKey -> [(child_w_site, init_arg)]`.
    pub synched_two_way_props: HashMap<ScopedPropKey, Vec<(InstId, ValueId)>>,
    /// Where each wrapper allocation site `w_site` is stored on an owner object
    /// (`w_site -> [WrapperOwnerProp]`).
    pub wrapper_owner_props: HashMap<InstId, Vec<WrapperOwnerProp>>,
    /// Modeled lazy-iterator `create` sites (`create_iid -> info`).
    pub lazy_creates: HashMap<InstId, LazyIterCreateInfo>,
    /// Modeled lazy-iterator `pop` sites (`pop_iid -> info`).
    pub lazy_pops: HashMap<InstId, LazyIterPopInfo>,
    /// Implicit liveness uses (`inst_id -> [value_id]`) for `LocalLiveness`.
    pub lazy_pop_uses: HashMap<InstId, Vec<ValueId>>,
    /// Synthetic [`LAZY_BRIDGE_VAL_TAG`] value -> paired `pop_iid` lifetime end.
    pub synthetic_lazy_bridge_end: HashMap<ValueId, InstId>,
    /// Unshadowed 1-arg component-mount `create(instance)` calls.
    pub view_create_calls: HashSet<InstId>,
    /// Unshadowed immediate transition/animation callback calls (`iid -> [cb_funcs]`).
    pub animate_to_calls: HashMap<InstId, Vec<FuncId>>,
    /// Modeled property-watch registration sites (`iid -> info`).
    pub declare_watch_calls: HashMap<InstId, DeclareWatchInfo>,
    /// Modeled declarative render-closure sites (`iid -> info`).
    pub render_closure_calls: HashMap<InstId, RenderClosureInfo>,
    /// Modeled array iteration update sites (`iid -> info`).
    pub foreach_update_calls: HashMap<InstId, ForEachUpdateInfo>,
    /// Modeled component parameter-sync sites (`iid -> info`).
    pub param_sync_calls: HashMap<InstId, ParamSyncCallInfo>,
    /// Imperative channel handle allocation sites (`iid -> info`).
    pub channel_handles: HashMap<InstId, ChannelHandleInfo>,
    /// `h.get()` calls resolved to channel handle sites (`iid -> [handle_site]`).
    pub handle_get_calls: HashMap<InstId, Vec<InstId>>,
    /// `h.set(val)` calls resolved to `HandleSetCall`.
    pub handle_set_calls: HashMap<InstId, HandleSetCall>,
    /// Handle property-store edges for `HeapSiteIndex::store_edges`.
    pub handle_prop_stores: Vec<HandlePropStore>,
    /// Per-[`ChannelDomain`] unshadowed `new ScopedChannelHandle(...)` constructor calls.
    pub domain_handle_new_calls: [HashSet<InstId>; ChannelDomain::MAX_DOMAINS],
    /// Unshadowed storage-handle constructor calls taking an initial property-bag object
    /// (`iid -> (domain, initObj)`).
    pub handle_new_inits: HashMap<InstId, (ChannelDomain, ValueId)>,
    /// Modeled direct external-SDK `super(...)` constructor calls (`iid -> own_this`).
    pub sdk_super_ctor_calls: HashMap<InstId, Option<ValueId>>,
    /// Pure void/primitive component, SDK `super`, wrapper, and channel bookkeeping calls.
    pub bookkeeping_noop_calls: HashSet<InstId>,
    /// Packed `InstId::index() -> bool` bitset of all modeled reactive call sites.
    pub(crate) modeled_call_bits: FuncBitSet,
    /// Packed `InstId::index() -> bool` bitset of reactive call sites with CTR transfers.
    pub(crate) ctr_call_bits: FuncBitSet,
    /// Packed `InstId::index() -> bool` bitset of unshadowed scoped channel-handle `new` calls.
    pub(crate) scoped_handle_new_call_bits: FuncBitSet,
    /// Whether `rebuild_call_bits` has finalized `modeled_call_bits`, `ctr_call_bits`, and
    /// `scoped_handle_new_call_bits`.
    pub(crate) call_bits_finalized: bool,
    /// Deterministically sorted `(handle_site, ChannelHandleInfo)` entries from `channel_handles`.
    pub(crate) sorted_channel_handles: Box<[(InstId, ChannelHandleInfo)]>,
    /// Precomputed two-way synthetic channel symbols emitted on [`SATURATED_CHANNEL_HANDLE`] writes.
    pub(crate) saturated_two_way_channel_syms: Box<[Sym]>,
    /// Precomputed synthetic channel symbols (folded above `32` handles) for [`SATURATED_CHANNEL_HANDLE`] reads.
    pub(crate) saturated_all_channel_syms: Box<[Sym]>,
    /// Carrier SSA values that reach at least one reactive channel handle *and* may
    /// also alias a non-handle runtime value.
    pub uncertain_handle_carriers: HashSet<ValueId>,
    /// Modeled reactive call sites whose receiver is not definitely confirmed,
    /// keeping conservative native call fallback active alongside positive channel flows.
    uncertain_reactive_calls: HashSet<InstId>,
    /// Whether any `handle_set_calls` or `handle_get_calls` site exceeds the 32-site `Heap` cap.
    pub(crate) has_saturated_handle_write: bool,
    /// Whether any `handle_get_calls` site exceeds the 32-site `Heap` cap.
    pub(crate) has_saturated_handle_read: bool,
    /// Precomputed up-to-32 prioritized concrete handle sites for `O(1)` saturated `.set()` lookup.
    pub(crate) precomputed_saturated_set_sites: AllocSiteSet,
    /// Pre-indexed exact-symbol -> sorted, deduped exact reader functions
    /// (excluding `*_ANY_SYM` dynamic reader fallbacks, which remain in
    /// `dynamic_domain_reader_funcs` and `dynamic_context_reader_funcs`).
    pub(crate) readers_by_sym: erek_ir::collections::DetHashMap<Sym, Box<[FuncId]>>,
    /// Pre-indexed per-[`ChannelDomain`] sorted, deduped union of all reader functions.
    pub(crate) domain_all_readers: [Box<[FuncId]>; ChannelDomain::MAX_DOMAINS],
    /// Pre-indexed sorted, deduped union of all context-channel reader functions.
    pub(crate) context_all_readers: Box<[FuncId]>,
}

impl ReactiveTaintIndex {
    /// Initialize `func_class_sites`, `bridged_peers`, and `backing_props` from
    /// `module`'s `DefineClass` / `DefineSendableClass` instructions and
    /// `reactive_model`'s [`erek_analysis::callgraph::ReactiveAccessorBridge`]s.
    #[must_use]
    pub fn from_reactive_model_bridges(
        module: &Module,
        reactive_model: &ReactiveModelIndex,
    ) -> Self {
        let mut idx = Self::default();
        idx.init_class_bridges(module, reactive_model);
        idx
    }

    /// Populate `func_class_sites`, `bridged_peers`, and `backing_props` in-place
    /// from `module` and `reactive_model` (iterative worklist, zero recursion).
    pub fn init_class_bridges(&mut self, module: &Module, reactive_model: &ReactiveModelIndex) {
        let mut bridged_map: BTreeMap<Sym, BTreeSet<Sym>> = BTreeMap::new();
        let mut backing_props: HashSet<Sym> = HashSet::new();
        let mut func_class_sites: Vec<Option<InstId>> = vec![None; module.functions.len()];
        let mut closure_work: VecDeque<FuncId> = VecDeque::new();

        for (raw_idx, inst) in module.insts.iter().enumerate() {
            if let Op::DefineClass(cls) | Op::DefineSendableClass(cls) = &inst.op {
                let def_iid = InstId::new(raw_idx as u32);
                if cls.ctor.index() < func_class_sites.len() {
                    func_class_sites[cls.ctor.index()] = Some(def_iid);
                    closure_work.push_back(cls.ctor);
                }
                inst.op.for_each_class_method(module, |m| {
                    if m.key_sym.is_some() && m.func.index() < func_class_sites.len() {
                        func_class_sites[m.func.index()] = Some(def_iid);
                        closure_work.push_back(m.func);
                    }
                });
                if let Some(csite) = reactive_model.class_site_of_ctor(cls.ctor) {
                    for bridge in reactive_model.bridges_of_class(csite) {
                        if bridge.getter.index() < func_class_sites.len() {
                            func_class_sites[bridge.getter.index()] = Some(csite);
                            closure_work.push_back(bridge.getter);
                        }
                        if let Some(sfid) = bridge.setter
                            && sfid.index() < func_class_sites.len()
                        {
                            func_class_sites[sfid.index()] = Some(csite);
                            closure_work.push_back(sfid);
                        }
                        if bridge.prop != bridge.backing_prop {
                            bridged_map
                                .entry(bridge.prop)
                                .or_default()
                                .insert(bridge.backing_prop);
                            bridged_map
                                .entry(bridge.backing_prop)
                                .or_default()
                                .insert(bridge.prop);
                        }
                        backing_props.insert(bridge.backing_prop);
                    }
                }
            }
        }
        while let Some(enc_fid) = closure_work.pop_front() {
            let Some(csite) = func_class_sites.get(enc_fid.index()).copied().flatten() else {
                continue;
            };
            let Some(fd) = module.func(enc_fid) else {
                continue;
            };
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    if let Some(Op::DefineFunc { body, .. }) = module.inst(iid).map(|i| &i.op)
                        && body.index() < func_class_sites.len()
                        && func_class_sites[body.index()].is_none()
                    {
                        func_class_sites[body.index()] = Some(csite);
                        closure_work.push_back(*body);
                    }
                }
            }
        }

        self.bridged_peers = bridged_map
            .into_iter()
            .map(|(k, set)| (k, set.into_iter().collect()))
            .collect();
        self.backing_props.extend(backing_props);
        self.func_class_sites = func_class_sites;
    }

    /// Propagate reactive `channel_handles` `InstId`s across `Mov`, `Phi`, `LexVar`,
    /// `ModuleVar`, and class properties via an exact deterministic sparse worklist
    /// so `.get()` / `.set(nv)` resolve cleanly across arbitrary hop depths (`N20`).
    ///
    /// Any carrier receiving more than `16` distinct handle sites (or an upstream
    /// [`SATURATED_CHANNEL_HANDLE`]) transitions monotonically to the `1`-element
    /// saturated state `vec![SATURATED_CHANNEL_HANDLE]` (`4` bytes).
    #[must_use]
    pub fn propagate_channel_handle_vals(
        &mut self,
        module: &Module,
        links: &ModuleLinkTable,
        static_lex_env: &StaticLexEnvIndex,
    ) -> (HashMap<ValueId, Vec<InstId>>, Vec<HandlePropStore>) {
        // Per-carrier handle-site cap (`#166`): carriers exceeding 16 distinct sites
        // saturate monotonically to `vec![SATURATED_CHANNEL_HANDLE]`, bounding lattice
        // height at 17 without dropping two-way reactive channel flows.
        const MAX_HANDLES_PER_CARRIER: usize = 16;

        #[derive(Clone, Copy)]
        struct UserNode {
            inst: InstId,
            next: u32,
        }

        #[derive(Clone, Copy)]
        enum CopiedHandles {
            Exact([InstId; MAX_HANDLES_PER_CARRIER], usize),
            Saturated,
        }

        #[inline]
        fn is_saturated_handles(hs: &[InstId]) -> bool {
            hs.first().copied() == Some(SATURATED_CHANNEL_HANDLE)
        }

        #[inline]
        fn saturate_handles(dst: &mut Vec<InstId>) -> bool {
            if is_saturated_handles(dst) {
                false
            } else {
                *dst = vec![SATURATED_CHANNEL_HANDLE];
                true
            }
        }

        #[inline]
        fn merge_handle_site(dst: &mut Vec<InstId>, s: InstId) -> bool {
            if is_saturated_handles(dst) {
                return false;
            }
            if s == SATURATED_CHANNEL_HANDLE {
                *dst = vec![SATURATED_CHANNEL_HANDLE];
                return true;
            }
            if dst.contains(&s) {
                return false;
            }
            if dst.len() >= MAX_HANDLES_PER_CARRIER {
                *dst = vec![SATURATED_CHANNEL_HANDLE];
                return true;
            }
            dst.push(s);
            true
        }

        #[inline]
        fn apply_copied_handles(dst: &mut Vec<InstId>, copied: &CopiedHandles) -> bool {
            match copied {
                CopiedHandles::Saturated => saturate_handles(dst),
                CopiedHandles::Exact(buf, n) => {
                    let mut changed = false;
                    for &s in &buf[..*n] {
                        changed |= merge_handle_site(dst, s);
                    }
                    changed
                }
            }
        }

        #[inline]
        fn copy_slice_handles(src: &[InstId]) -> CopiedHandles {
            if is_saturated_handles(src) || src.len() > MAX_HANDLES_PER_CARRIER {
                return CopiedHandles::Saturated;
            }
            let mut buf = [InstId::new(0); MAX_HANDLES_PER_CARRIER];
            let n = src.len();
            buf[..n].copy_from_slice(src);
            CopiedHandles::Exact(buf, n)
        }

        #[inline]
        fn accum_slice_into(
            acc: &mut [InstId; MAX_HANDLES_PER_CARRIER],
            acc_len: &mut usize,
            acc_sat: &mut bool,
            src: &[InstId],
        ) {
            if *acc_sat {
                return;
            }
            if is_saturated_handles(src) {
                *acc_sat = true;
                return;
            }
            for &s in src {
                if s == SATURATED_CHANNEL_HANDLE {
                    *acc_sat = true;
                    return;
                }
                if acc[..*acc_len].contains(&s) {
                    continue;
                }
                if *acc_len >= MAX_HANDLES_PER_CARRIER {
                    *acc_sat = true;
                    return;
                }
                acc[*acc_len] = s;
                *acc_len += 1;
            }
        }

        #[inline]
        fn enqueue_val_users(
            v: ValueId,
            val_head: &[u32],
            val_nodes: &[UserNode],
            worklist: &mut erek_ir::collections::Worklist<InstId>,
        ) {
            let Some(&first) = val_head.get(v.index()) else {
                return;
            };
            let mut cur = first;
            while cur != u32::MAX {
                let node = val_nodes[cur as usize];
                worklist.push(node.inst);
                cur = node.next;
            }
        }

        let mut val_handles: HashMap<ValueId, Vec<InstId>> = HashMap::new();
        if self.channel_handles.is_empty() {
            return (val_handles, Vec::new());
        }
        let mut sorted_hs: Vec<InstId> = self.channel_handles.keys().copied().collect();
        sorted_hs.sort_unstable();
        if sorted_hs.is_empty() {
            return (val_handles, Vec::new());
        }
        for hs in sorted_hs {
            if let Some(res) = module.inst(hs).and_then(|i| i.result) {
                let _ = merge_handle_site(val_handles.entry(res).or_default(), hs);
            }
        }
        if val_handles.is_empty() {
            return (val_handles, Vec::new());
        }

        let n_funcs = module.functions.len();
        let n_insts = module.insts.len();
        let n_vals = module.values.len();
        let peeled_vals = build_peeled_mov_table(module);
        let peel_fast = |v: ValueId| -> ValueId { peel_from_table(module, &peeled_vals, v) };

        let mut func_cids: Vec<ClassId> = Vec::with_capacity(n_funcs);
        let mut inst_func: Vec<u32> = vec![u32::MAX; n_insts];
        let mut val_head: Vec<u32> = vec![u32::MAX; n_vals];
        let mut val_tail: Vec<u32> = vec![u32::MAX; n_vals];
        let mut val_nodes: Vec<UserNode> = Vec::new();

        let mut add_val_user = |v: ValueId, iid: InstId| {
            let vi = v.index();
            if vi < n_vals {
                let prev = val_tail[vi];
                if prev == u32::MAX || val_nodes[prev as usize].inst != iid {
                    let idx = val_nodes.len() as u32;
                    val_nodes.push(UserNode {
                        inst: iid,
                        next: u32::MAX,
                    });
                    if prev == u32::MAX {
                        val_head[vi] = idx;
                    } else {
                        val_nodes[prev as usize].next = idx;
                    }
                    val_tail[vi] = idx;
                }
            }
        };

        let mut lex_readers: HashMap<(u32, u16), Vec<InstId>> = HashMap::new();
        type RecordLexSlotKey = (ClassId, u8, u16);

        #[inline]
        const fn lex_kind_tag(kind: LexEnvKind) -> u8 {
            match kind {
                LexEnvKind::Plain => 0,
                LexEnvKind::Sendable => 1,
                LexEnvKind::Patch => 2,
            }
        }

        let is_nullish_val = |v: ValueId| -> bool {
            let pv = peel_fast(v);
            let cid_opt = match module.value(pv).map(|val| val.def) {
                Some(erek_ir::ValueDef::Const(cid)) => Some(cid),
                Some(erek_ir::ValueDef::Inst(diid)) => match module.inst(diid).map(|i| &i.op) {
                    Some(Op::LoadConst(cid)) => Some(*cid),
                    _ => None,
                },
                _ => None,
            };
            matches!(
                cid_opt.and_then(|cid| module.consts.get(cid)),
                Some(
                    erek_ir::ConstView::Undefined
                        | erek_ir::ConstView::Null
                        | erek_ir::ConstView::Hole
                )
            )
        };

        let mut all_lex_gets: Vec<(RecordLexSlotKey, InstId)> = Vec::new();
        let mut lex_unknown_readers_by_record_slot: HashMap<RecordLexSlotKey, Vec<InstId>> =
            HashMap::new();
        let mut has_empty_eid_record_slots: HashSet<RecordLexSlotKey> = HashSet::new();
        let mut has_empty_eid_put_record_slots: HashSet<RecordLexSlotKey> = HashSet::new();
        let mut mod_readers: HashMap<(ClassId, u32), Vec<InstId>> = HashMap::new();
        let mut prop_readers: HashMap<ScopedPropKey, Vec<InstId>> = HashMap::new();
        let mut worklist = erek_ir::collections::Worklist::<InstId>::with_domain(n_insts);

        // Single linear pass (executed only when `!val_handles.is_empty()`) indexing
        // compact SSA value-consumer lists and lexical/module/property reader postings
        // in deterministic `(FuncId, block, inst)` program order (`N20`).
        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
            func_cids.push(f_cid);
            if fd.blocks.is_empty() {
                continue;
            }
            let fi_u32 = u32::try_from(fi).unwrap_or(u32::MAX);
            let cls_site = self.func_class_sites.get(fi).copied().flatten();
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    let ii = iid.index();
                    if ii < n_insts && inst_func[ii] == u32::MAX {
                        inst_func[ii] = fi_u32;
                    }
                    match &inst.op {
                        Op::Mov { src } if inst.result.is_some() => {
                            let pv = peel_fast(*src);
                            add_val_user(*src, iid);
                            if pv != *src {
                                add_val_user(pv, iid);
                            }
                            if val_handles.contains_key(src) || val_handles.contains_key(&pv) {
                                worklist.push(iid);
                            }
                        }
                        Op::Phi { entries } if inst.result.is_some() => {
                            let mut seeded = false;
                            for entry in entries {
                                let pv = peel_fast(entry.value);
                                add_val_user(entry.value, iid);
                                if pv != entry.value {
                                    add_val_user(pv, iid);
                                }
                                if !seeded
                                    && (val_handles.contains_key(&entry.value)
                                        || val_handles.contains_key(&pv))
                                {
                                    seeded = true;
                                }
                            }
                            if seeded {
                                worklist.push(iid);
                            }
                        }
                        Op::PutLexVar {
                            slot, value, kind, ..
                        } if *kind != LexEnvKind::Patch => {
                            let pv = peel_fast(*value);
                            add_val_user(*value, iid);
                            if pv != *value {
                                add_val_user(pv, iid);
                            }
                            if static_lex_env.env_ids_at(iid).is_empty() {
                                let rkey = (f_cid, lex_kind_tag(*kind), *slot);
                                has_empty_eid_record_slots.insert(rkey);
                                has_empty_eid_put_record_slots.insert(rkey);
                            }
                            if val_handles.contains_key(value) || val_handles.contains_key(&pv) {
                                worklist.push(iid);
                            }
                        }
                        Op::GetLexVar { slot, kind, .. }
                            if *kind != LexEnvKind::Patch && inst.result.is_some() =>
                        {
                            let rkey = (f_cid, lex_kind_tag(*kind), *slot);
                            all_lex_gets.push((rkey, iid));
                            let eids = static_lex_env.env_ids_at(iid);
                            if eids.is_empty() {
                                has_empty_eid_record_slots.insert(rkey);
                                let unk_list =
                                    lex_unknown_readers_by_record_slot.entry(rkey).or_default();
                                if unk_list.last() != Some(&iid) {
                                    unk_list.push(iid);
                                }
                            } else {
                                for &eid in eids {
                                    let list = lex_readers.entry((eid, *slot)).or_default();
                                    if list.last() != Some(&iid) {
                                        list.push(iid);
                                    }
                                }
                            }
                        }
                        Op::StoreModuleVar { value, .. } => {
                            let pv = peel_fast(*value);
                            add_val_user(*value, iid);
                            if pv != *value {
                                add_val_user(pv, iid);
                            }
                            if val_handles.contains_key(value) || val_handles.contains_key(&pv) {
                                worklist.push(iid);
                            }
                        }
                        Op::LoadModuleVar { index, kind } if inst.result.is_some() => {
                            if kind.is_local() {
                                let list = mod_readers.entry((f_cid, *index)).or_default();
                                if list.last() != Some(&iid) {
                                    list.push(iid);
                                }
                            } else if let Some(ext) = links.external_load(f_cid, *index) {
                                for sr in &ext.slots {
                                    let list =
                                        mod_readers.entry((sr.class_id, sr.slot)).or_default();
                                    if list.last() != Some(&iid) {
                                        list.push(iid);
                                    }
                                }
                            }
                        }
                        Op::StoreProp { value, .. } | Op::StoreOwnPropName { value, .. } => {
                            let pv = peel_fast(*value);
                            add_val_user(*value, iid);
                            if pv != *value {
                                add_val_user(pv, iid);
                            }
                            if val_handles.contains_key(value) || val_handles.contains_key(&pv) {
                                worklist.push(iid);
                            }
                        }
                        Op::LoadProp { name, .. } if inst.result.is_some() => {
                            let list = prop_readers
                                .entry(ScopedPropKey::new(f_cid, cls_site, *name))
                                .or_default();
                            if list.last() != Some(&iid) {
                                list.push(iid);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        drop(val_tail);

        let mut lex_all_readers_by_record_slot: HashMap<RecordLexSlotKey, Vec<InstId>> =
            HashMap::new();
        if !has_empty_eid_put_record_slots.is_empty() {
            for (rkey, iid) in all_lex_gets {
                if has_empty_eid_put_record_slots.contains(&rkey) {
                    lex_all_readers_by_record_slot
                        .entry(rkey)
                        .or_default()
                        .push(iid);
                }
            }
        } else {
            drop(all_lex_gets);
        }

        let mut lex_handles: HashMap<(u32, u16), Vec<InstId>> = HashMap::new();
        let mut all_handles_by_record_slot: HashMap<RecordLexSlotKey, Vec<InstId>> = HashMap::new();
        let mut unknown_put_handles_by_record_slot: HashMap<RecordLexSlotKey, Vec<InstId>> =
            HashMap::new();
        let mut mod_handles: HashMap<(ClassId, u32), Vec<InstId>> = HashMap::new();
        let mut prop_handles: HashMap<ScopedPropKey, Vec<InstId>> = HashMap::new();
        let mut matched_store_bits = erek_ir::collections::BitSet::new(n_insts);
        let mut touched_store_funcs = erek_ir::collections::BitSet::new(n_funcs);
        let mut any_prop_store_matched = false;

        while let Some(iid) = worklist.pop() {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            let fi = inst_func.get(iid.index()).copied().unwrap_or(u32::MAX) as usize;
            match &inst.op {
                Op::Mov { src } => {
                    let Some(r) = inst.result else {
                        continue;
                    };
                    let copied = match val_handles
                        .get(src)
                        .or_else(|| val_handles.get(&peel_fast(*src)))
                    {
                        Some(hs) => copy_slice_handles(hs),
                        None => continue,
                    };
                    let dst = val_handles.entry(r).or_default();
                    if apply_copied_handles(dst, &copied) {
                        enqueue_val_users(r, &val_head, &val_nodes, &mut worklist);
                    }
                }
                Op::Phi { entries } => {
                    let Some(r) = inst.result else {
                        continue;
                    };
                    let mut acc = [InstId::new(0); MAX_HANDLES_PER_CARRIER];
                    let mut acc_len = 0usize;
                    let mut acc_sat = false;
                    for entry in entries {
                        if let Some(hs) = val_handles.get(&entry.value) {
                            accum_slice_into(&mut acc, &mut acc_len, &mut acc_sat, hs);
                        }
                    }
                    if acc_sat || acc_len > 0 {
                        let copied = if acc_sat {
                            CopiedHandles::Saturated
                        } else {
                            CopiedHandles::Exact(acc, acc_len)
                        };
                        let dst = val_handles.entry(r).or_default();
                        if apply_copied_handles(dst, &copied) {
                            enqueue_val_users(r, &val_head, &val_nodes, &mut worklist);
                        }
                    }
                }
                Op::PutLexVar {
                    slot, value, kind, ..
                } if *kind != LexEnvKind::Patch => {
                    let Some(&f_cid) = func_cids.get(fi) else {
                        continue;
                    };
                    let pv = peel_fast(*value);
                    let copied = match (val_handles.get(value), val_handles.get(&pv)) {
                        (Some(hs), _) if is_saturated_handles(hs) => CopiedHandles::Saturated,
                        (_, Some(phs)) if is_saturated_handles(phs) => CopiedHandles::Saturated,
                        (Some(hs), Some(phs)) if *value != pv => {
                            let mut acc = [InstId::new(0); MAX_HANDLES_PER_CARRIER];
                            let mut acc_len = 0usize;
                            let mut acc_sat = false;
                            accum_slice_into(&mut acc, &mut acc_len, &mut acc_sat, hs);
                            accum_slice_into(&mut acc, &mut acc_len, &mut acc_sat, phs);
                            if acc_sat {
                                CopiedHandles::Saturated
                            } else {
                                CopiedHandles::Exact(acc, acc_len)
                            }
                        }
                        (Some(hs), _) => copy_slice_handles(hs),
                        (None, Some(phs)) => copy_slice_handles(phs),
                        (None, None) => continue,
                    };
                    let rkey = (f_cid, lex_kind_tag(*kind), *slot);
                    let allow_fallback = has_empty_eid_record_slots.contains(&rkey);
                    if allow_fallback {
                        let all_dst = all_handles_by_record_slot.entry(rkey).or_default();
                        if apply_copied_handles(all_dst, &copied)
                            && let Some(unk_readers) = lex_unknown_readers_by_record_slot.get(&rkey)
                        {
                            worklist.extend(unk_readers.iter().copied());
                        }
                    }
                    let eids = static_lex_env.env_ids_at(iid);
                    if eids.is_empty() {
                        if allow_fallback {
                            let unk_dst =
                                unknown_put_handles_by_record_slot.entry(rkey).or_default();
                            if apply_copied_handles(unk_dst, &copied)
                                && let Some(all_readers) = lex_all_readers_by_record_slot.get(&rkey)
                            {
                                worklist.extend(all_readers.iter().copied());
                            }
                        }
                    } else {
                        for &eid in eids {
                            let dst = lex_handles.entry((eid, *slot)).or_default();
                            if apply_copied_handles(dst, &copied)
                                && let Some(readers) = lex_readers.get(&(eid, *slot))
                            {
                                worklist.extend(readers.iter().copied());
                            }
                        }
                    }
                }
                Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                    let Some(r) = inst.result else {
                        continue;
                    };
                    let Some(&f_cid) = func_cids.get(fi) else {
                        continue;
                    };
                    let rkey = (f_cid, lex_kind_tag(*kind), *slot);
                    let allow_fallback = has_empty_eid_record_slots.contains(&rkey);
                    let mut acc = [InstId::new(0); MAX_HANDLES_PER_CARRIER];
                    let mut acc_len = 0usize;
                    let mut acc_sat = false;
                    let eids = static_lex_env.env_ids_at(iid);
                    if eids.is_empty() {
                        if allow_fallback && let Some(hs) = all_handles_by_record_slot.get(&rkey) {
                            accum_slice_into(&mut acc, &mut acc_len, &mut acc_sat, hs);
                        }
                    } else {
                        for &eid in eids {
                            if let Some(hs) = lex_handles.get(&(eid, *slot)) {
                                accum_slice_into(&mut acc, &mut acc_len, &mut acc_sat, hs);
                            }
                        }
                        if allow_fallback
                            && let Some(unk_hs) = unknown_put_handles_by_record_slot.get(&rkey)
                        {
                            accum_slice_into(&mut acc, &mut acc_len, &mut acc_sat, unk_hs);
                        }
                    }
                    if acc_sat || acc_len > 0 {
                        let copied = if acc_sat {
                            CopiedHandles::Saturated
                        } else {
                            CopiedHandles::Exact(acc, acc_len)
                        };
                        let dst = val_handles.entry(r).or_default();
                        if apply_copied_handles(dst, &copied) {
                            enqueue_val_users(r, &val_head, &val_nodes, &mut worklist);
                        }
                    }
                }
                Op::StoreModuleVar { index, value } => {
                    let Some(&f_cid) = func_cids.get(fi) else {
                        continue;
                    };
                    let pv = peel_fast(*value);
                    let copied = match (val_handles.get(value), val_handles.get(&pv)) {
                        (Some(hs), _) if is_saturated_handles(hs) => CopiedHandles::Saturated,
                        (_, Some(phs)) if is_saturated_handles(phs) => CopiedHandles::Saturated,
                        (Some(hs), Some(phs)) if *value != pv => {
                            let mut acc = [InstId::new(0); MAX_HANDLES_PER_CARRIER];
                            let mut acc_len = 0usize;
                            let mut acc_sat = false;
                            accum_slice_into(&mut acc, &mut acc_len, &mut acc_sat, hs);
                            accum_slice_into(&mut acc, &mut acc_len, &mut acc_sat, phs);
                            if acc_sat {
                                CopiedHandles::Saturated
                            } else {
                                CopiedHandles::Exact(acc, acc_len)
                            }
                        }
                        (Some(hs), _) => copy_slice_handles(hs),
                        (None, Some(phs)) => copy_slice_handles(phs),
                        (None, None) => continue,
                    };
                    let dst = mod_handles.entry((f_cid, *index)).or_default();
                    if apply_copied_handles(dst, &copied)
                        && let Some(readers) = mod_readers.get(&(f_cid, *index))
                    {
                        worklist.extend(readers.iter().copied());
                    }
                }
                Op::LoadModuleVar { index, kind } => {
                    let Some(r) = inst.result else {
                        continue;
                    };
                    let Some(&f_cid) = func_cids.get(fi) else {
                        continue;
                    };
                    let mut acc = [InstId::new(0); MAX_HANDLES_PER_CARRIER];
                    let mut acc_len = 0usize;
                    let mut acc_sat = false;
                    if kind.is_local() {
                        if let Some(hs) = mod_handles.get(&(f_cid, *index)) {
                            accum_slice_into(&mut acc, &mut acc_len, &mut acc_sat, hs);
                        }
                    } else if let Some(ext) = links.external_load(f_cid, *index) {
                        for sr in &ext.slots {
                            if let Some(hs) = mod_handles.get(&(sr.class_id, sr.slot)) {
                                accum_slice_into(&mut acc, &mut acc_len, &mut acc_sat, hs);
                            }
                        }
                    }
                    if acc_sat || acc_len > 0 {
                        let copied = if acc_sat {
                            CopiedHandles::Saturated
                        } else {
                            CopiedHandles::Exact(acc, acc_len)
                        };
                        let dst = val_handles.entry(r).or_default();
                        if apply_copied_handles(dst, &copied) {
                            enqueue_val_users(r, &val_head, &val_nodes, &mut worklist);
                        }
                    }
                }
                Op::StoreProp { name, value, .. } | Op::StoreOwnPropName { name, value, .. } => {
                    let Some(&f_cid) = func_cids.get(fi) else {
                        continue;
                    };
                    let cls_site = self.func_class_sites.get(fi).copied().flatten();
                    let pv = peel_fast(*value);
                    let copied = match (val_handles.get(value), val_handles.get(&pv)) {
                        (Some(hs), _) if is_saturated_handles(hs) => CopiedHandles::Saturated,
                        (_, Some(phs)) if is_saturated_handles(phs) => CopiedHandles::Saturated,
                        (Some(hs), Some(phs)) if *value != pv => {
                            let mut acc = [InstId::new(0); MAX_HANDLES_PER_CARRIER];
                            let mut acc_len = 0usize;
                            let mut acc_sat = false;
                            accum_slice_into(&mut acc, &mut acc_len, &mut acc_sat, hs);
                            accum_slice_into(&mut acc, &mut acc_len, &mut acc_sat, phs);
                            if acc_sat {
                                CopiedHandles::Saturated
                            } else {
                                CopiedHandles::Exact(acc, acc_len)
                            }
                        }
                        (Some(hs), _) => copy_slice_handles(hs),
                        (None, Some(phs)) => copy_slice_handles(phs),
                        (None, None) => continue,
                    };
                    matched_store_bits.set(iid.index());
                    touched_store_funcs.set(fi);
                    any_prop_store_matched = true;

                    let key = ScopedPropKey::new(f_cid, cls_site, *name);
                    let dst = prop_handles.entry(key).or_default();
                    if apply_copied_handles(dst, &copied)
                        && let Some(readers) = prop_readers.get(&key)
                    {
                        worklist.extend(readers.iter().copied());
                    }
                    if let Some(peers) = self.bridged_peers.get(name) {
                        for &peer in peers {
                            let pkey = ScopedPropKey::new(f_cid, cls_site, peer);
                            let pdst = prop_handles.entry(pkey).or_default();
                            if apply_copied_handles(pdst, &copied)
                                && let Some(readers) = prop_readers.get(&pkey)
                            {
                                worklist.extend(readers.iter().copied());
                            }
                        }
                    }
                }
                Op::LoadProp { name, .. } => {
                    let Some(r) = inst.result else {
                        continue;
                    };
                    let Some(&f_cid) = func_cids.get(fi) else {
                        continue;
                    };
                    let cls_site = self.func_class_sites.get(fi).copied().flatten();
                    let copied = match prop_handles.get(&ScopedPropKey::new(f_cid, cls_site, *name))
                    {
                        Some(hs) => copy_slice_handles(hs),
                        None => continue,
                    };
                    let dst = val_handles.entry(r).or_default();
                    if apply_copied_handles(dst, &copied) {
                        enqueue_val_users(r, &val_head, &val_nodes, &mut worklist);
                    }
                }
                _ => {}
            }
        }

        // Single module-wide linear forward pass computing `val_may_non_handle` across
        // all carrier edges (`O(V + I + E)`), separating positive handle reachability
        // (`val_handles`) from non-handle alias uncertainty (`uncertain_handle_carriers`).
        let mut val_may_non_handle = erek_ir::collections::BitSet::new(n_vals);
        let mut may_worklist = erek_ir::collections::Worklist::<InstId>::with_domain(n_insts);
        for (vi, val) in module.values.iter().enumerate() {
            let v = ValueId::new(vi as u32);
            let preseeded_uncertain = self.uncertain_handle_carriers.contains(&v)
                || self.uncertain_handle_carriers.contains(&peel_fast(v));
            if !preseeded_uncertain && is_nullish_val(v) {
                continue;
            }
            let starts_clean = if preseeded_uncertain {
                false
            } else {
                match val.def {
                    erek_ir::ValueDef::Param(_)
                    | erek_ir::ValueDef::ExceptionParam(_)
                    | erek_ir::ValueDef::Const(_) => false,
                    erek_ir::ValueDef::Inst(diid) => {
                        if self.channel_handles.contains_key(&diid) {
                            !self.uncertain_handle_carriers.contains(&v)
                                && !self.uncertain_reactive_calls.contains(&diid)
                        } else {
                            let dfi =
                                inst_func.get(diid.index()).copied().unwrap_or(u32::MAX) as usize;
                            match (module.inst(diid).map(|i| &i.op), func_cids.get(dfi)) {
                                (Some(Op::Mov { .. }), _) => true,
                                (Some(Op::Phi { entries }), Some(_)) => !entries.is_empty(),
                                (Some(Op::GetLexVar { slot, kind, .. }), Some(&dcid))
                                    if *kind != LexEnvKind::Patch =>
                                {
                                    let rkey = (dcid, lex_kind_tag(*kind), *slot);
                                    let eids = static_lex_env.env_ids_at(diid);
                                    if eids.is_empty() {
                                        false
                                    } else {
                                        eids.iter()
                                            .any(|&eid| lex_handles.contains_key(&(eid, *slot)))
                                            || (has_empty_eid_record_slots.contains(&rkey)
                                                && unknown_put_handles_by_record_slot
                                                    .contains_key(&rkey))
                                    }
                                }
                                (Some(Op::LoadModuleVar { index, kind }), Some(&dcid)) => {
                                    if kind.is_local() {
                                        mod_handles.contains_key(&(dcid, *index))
                                    } else {
                                        links.external_load(dcid, *index).is_some_and(|ext| {
                                            !ext.unresolved_external
                                                && ext.external_imports.is_empty()
                                                && ext.namespace_classes.is_empty()
                                                && ext.json_consts.is_empty()
                                                && ext.slots.iter().any(|sr| {
                                                    mod_handles
                                                        .contains_key(&(sr.class_id, sr.slot))
                                                })
                                        })
                                    }
                                }
                                // `Op::LoadProp` reads a mutable heap object property whose
                                // receiver may be an external argument, unsealed instance, or
                                // dynamically mutated object, so property-loaded handle carriers
                                // are always marked uncertain (`starts_clean = false`).
                                (Some(Op::LoadProp { .. }), _) => false,
                                _ => false,
                            }
                        }
                    }
                }
            };
            if !starts_clean {
                val_may_non_handle.set(vi);
                enqueue_val_users(v, &val_head, &val_nodes, &mut may_worklist);
            }
        }

        let is_val_non_handle = |ov: ValueId, bits: &erek_ir::collections::BitSet| -> bool {
            if is_nullish_val(ov) {
                return false;
            }
            let pov = peel_fast(ov);
            bits.contains(ov.index()) || bits.contains(pov.index())
        };
        let mut lex_may_non_handle: HashSet<(u32, u16)> = HashSet::new();
        let mut unk_put_may_non_handle: HashSet<RecordLexSlotKey> = HashSet::new();
        let mut mod_may_non_handle: HashSet<(ClassId, u32)> = HashSet::new();

        while let Some(iid) = may_worklist.pop() {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            let fi = inst_func.get(iid.index()).copied().unwrap_or(u32::MAX) as usize;
            match &inst.op {
                Op::Mov { src } => {
                    let Some(r) = inst.result else { continue };
                    if !val_may_non_handle.contains(r.index())
                        && is_val_non_handle(*src, &val_may_non_handle)
                    {
                        val_may_non_handle.set(r.index());
                        enqueue_val_users(r, &val_head, &val_nodes, &mut may_worklist);
                    }
                }
                Op::Phi { entries } => {
                    let Some(r) = inst.result else { continue };
                    if !val_may_non_handle.contains(r.index())
                        && entries
                            .iter()
                            .any(|entry| is_val_non_handle(entry.value, &val_may_non_handle))
                    {
                        val_may_non_handle.set(r.index());
                        enqueue_val_users(r, &val_head, &val_nodes, &mut may_worklist);
                    }
                }
                Op::PutLexVar {
                    slot, value, kind, ..
                } if *kind != LexEnvKind::Patch => {
                    let Some(&f_cid) = func_cids.get(fi) else {
                        continue;
                    };
                    if !is_val_non_handle(*value, &val_may_non_handle) {
                        continue;
                    }
                    let rkey = (f_cid, lex_kind_tag(*kind), *slot);
                    let eids = static_lex_env.env_ids_at(iid);
                    if eids.is_empty() {
                        if unk_put_may_non_handle.insert(rkey)
                            && let Some(all_readers) = lex_all_readers_by_record_slot.get(&rkey)
                        {
                            may_worklist.extend(all_readers.iter().copied());
                        }
                    } else {
                        for &eid in eids {
                            if lex_may_non_handle.insert((eid, *slot))
                                && let Some(readers) = lex_readers.get(&(eid, *slot))
                            {
                                may_worklist.extend(readers.iter().copied());
                            }
                        }
                    }
                }
                Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                    let Some(r) = inst.result else { continue };
                    if val_may_non_handle.contains(r.index()) {
                        continue;
                    }
                    let Some(&f_cid) = func_cids.get(fi) else {
                        continue;
                    };
                    let rkey = (f_cid, lex_kind_tag(*kind), *slot);
                    let eids = static_lex_env.env_ids_at(iid);
                    let is_non_h = eids.is_empty()
                        || unk_put_may_non_handle.contains(&rkey)
                        || eids
                            .iter()
                            .any(|&eid| lex_may_non_handle.contains(&(eid, *slot)));
                    if is_non_h {
                        val_may_non_handle.set(r.index());
                        enqueue_val_users(r, &val_head, &val_nodes, &mut may_worklist);
                    }
                }
                Op::StoreModuleVar { index, value } => {
                    let Some(&f_cid) = func_cids.get(fi) else {
                        continue;
                    };
                    if is_val_non_handle(*value, &val_may_non_handle)
                        && mod_may_non_handle.insert((f_cid, *index))
                        && let Some(readers) = mod_readers.get(&(f_cid, *index))
                    {
                        may_worklist.extend(readers.iter().copied());
                    }
                }
                Op::LoadModuleVar { index, kind } => {
                    let Some(r) = inst.result else { continue };
                    if val_may_non_handle.contains(r.index()) {
                        continue;
                    }
                    let Some(&f_cid) = func_cids.get(fi) else {
                        continue;
                    };
                    let is_non_h = if kind.is_local() {
                        mod_may_non_handle.contains(&(f_cid, *index))
                    } else {
                        links.external_load(f_cid, *index).is_none_or(|ext| {
                            ext.slots
                                .iter()
                                .any(|sr| mod_may_non_handle.contains(&(sr.class_id, sr.slot)))
                        })
                    };
                    if is_non_h {
                        val_may_non_handle.set(r.index());
                        enqueue_val_users(r, &val_head, &val_nodes, &mut may_worklist);
                    }
                }
                _ => {}
            }
        }

        for &v in val_handles.keys() {
            if is_val_non_handle(v, &val_may_non_handle) {
                self.uncertain_handle_carriers.insert(v);
                let pv = peel_fast(v);
                if val_handles.contains_key(&pv) {
                    self.uncertain_handle_carriers.insert(pv);
                }
            }
        }

        let mut handle_prop_stores: Vec<HandlePropStore> = Vec::new();
        if any_prop_store_matched {
            for fi in touched_store_funcs.iter_ones() {
                let Some(fd) = module.functions.get(fi) else {
                    continue;
                };
                for &b in &fd.blocks {
                    let Some(bb) = module.block(b) else { continue };
                    for &iid in &bb.insts {
                        if !matched_store_bits.contains(iid.index()) {
                            continue;
                        }
                        if let Some(
                            Op::StoreProp { object, value, .. }
                            | Op::StoreOwnPropName { object, value, .. },
                        ) = module.inst(iid).map(|i| &i.op)
                        {
                            let pv = peel_fast(*value);
                            let store_hs = match (val_handles.get(value), val_handles.get(&pv)) {
                                (Some(hs), _) if is_saturated_handles(hs) => {
                                    Some(vec![SATURATED_CHANNEL_HANDLE])
                                }
                                (_, Some(phs)) if is_saturated_handles(phs) => {
                                    Some(vec![SATURATED_CHANNEL_HANDLE])
                                }
                                (Some(hs), Some(phs)) if *value != pv => {
                                    let mut merged =
                                        Vec::with_capacity(hs.len().min(MAX_HANDLES_PER_CARRIER));
                                    for &s in hs.iter().chain(phs.iter()) {
                                        let _ = merge_handle_site(&mut merged, s);
                                    }
                                    Some(merged)
                                }
                                (Some(hs), _) => Some(hs.clone()),
                                (None, Some(phs)) => Some(phs.clone()),
                                (None, None) => None,
                            };
                            if let Some(hs) = store_hs {
                                handle_prop_stores.push(HandlePropStore::new(iid, *object, hs));
                            }
                        }
                    }
                }
            }
        }

        (val_handles, handle_prop_stores)
    }

    #[inline]
    pub(crate) fn handle_sites_overflow_heap_cap(h_sites: &[InstId]) -> bool {
        h_sites.contains(&SATURATED_CHANNEL_HANDLE) || h_sites.len() > 32
    }

    #[inline]
    pub(crate) const fn has_any_saturated_handle_write(&self) -> bool {
        self.has_saturated_handle_write
    }

    #[inline]
    pub(crate) const fn has_any_saturated_handle_read(&self) -> bool {
        self.has_saturated_handle_read
    }

    pub(crate) fn rebuild_saturated_handle_caches(&mut self) {
        const SATURATED_FOLD_THRESHOLD: usize = 32;

        let sat_read = self
            .handle_get_calls
            .values()
            .any(|hs| Self::handle_sites_overflow_heap_cap(hs));
        let sat_write = sat_read
            || self
                .handle_set_calls
                .values()
                .any(|hset| Self::handle_sites_overflow_heap_cap(&hset.handle_sites));
        self.has_saturated_handle_read = sat_read;
        self.has_saturated_handle_write = sat_write;

        if self.channel_handles.is_empty() {
            self.sorted_channel_handles = Box::new([]);
            self.saturated_two_way_channel_syms = Box::new([]);
            self.saturated_all_channel_syms = Box::new([]);
            self.precomputed_saturated_set_sites = AllocSiteSet::new();
            return;
        }

        let mut sorted: Vec<(InstId, ChannelHandleInfo)> = self
            .channel_handles
            .iter()
            .filter(|&(&hs, _)| hs != SATURATED_CHANNEL_HANDLE)
            .map(|(&hs, &info)| (hs, info))
            .collect();
        sorted.sort_unstable_by_key(|&(hs, _)| hs);

        let mut sat_sites = AllocSiteSet::new();
        for &(hs, info) in &sorted {
            if !info.is_two_way && sat_sites.len() < SATURATED_FOLD_THRESHOLD {
                sat_sites.insert(hs);
            }
        }
        for &(hs, info) in &sorted {
            if info.is_two_way && sat_sites.len() < SATURATED_FOLD_THRESHOLD {
                sat_sites.insert(hs);
            }
        }
        self.precomputed_saturated_set_sites = sat_sites;

        let fold = sorted.len() > SATURATED_FOLD_THRESHOLD;
        let map_sym = |csym: Sym| -> Sym {
            if !fold {
                csym
            } else if let Some(dom) = channel_domain_of_sym(csym) {
                channel_any_sym(dom)
            } else if is_context_sym(csym) {
                CONTEXT_ANY_SYM
            } else {
                csym
            }
        };

        let mut two_way_syms: Vec<Sym> = Vec::new();
        let mut all_syms: Vec<Sym> = Vec::new();
        for &(_, info) in &sorted {
            let mapped = map_sym(info.channel_sym);
            all_syms.push(mapped);
            if info.is_two_way {
                two_way_syms.push(mapped);
            }
        }
        two_way_syms.sort_unstable();
        two_way_syms.dedup();
        all_syms.sort_unstable();
        all_syms.dedup();

        self.sorted_channel_handles = sorted.into_boxed_slice();
        self.saturated_two_way_channel_syms = two_way_syms.into_boxed_slice();
        self.saturated_all_channel_syms = all_syms.into_boxed_slice();
    }

    /// Recompute derived lookup maps (`channel_writes_by_sym`, `dynamic_*_reader_funcs`,
    /// `has_dynamic_*_writer`, and `synched_two_way_by_site`) from primary channel tables
    /// in canonical `N20` order.
    pub fn rebuild_derived_channel_tables(&mut self) {
        self.rebuild_saturated_handle_caches();
        if !self.saturated_two_way_channel_syms.is_empty()
            || self.has_saturated_handle_write
            || self.has_saturated_handle_read
        {
            for (&set_iid, hset) in &self.handle_set_calls {
                if hset.handle_sites.contains(&SATURATED_CHANNEL_HANDLE) {
                    for &csym in &self.saturated_two_way_channel_syms {
                        self.channel_value_operands
                            .push(ChannelValueWrite::new(csym, set_iid, hset.value));
                    }
                }
                if Self::handle_sites_overflow_heap_cap(&hset.handle_sites) {
                    self.channel_value_operands.push(ChannelValueWrite::new(
                        SATURATED_HANDLE_HEAP_SYM,
                        set_iid,
                        hset.value,
                    ));
                } else if self.has_saturated_handle_read {
                    self.channel_value_operands.push(ChannelValueWrite::new(
                        SATURATED_HANDLE_READ_SYM,
                        set_iid,
                        hset.value,
                    ));
                }
            }
        }
        self.post_read_dyn_loads.sort_unstable();
        self.post_read_dyn_loads.dedup();
        self.channel_value_operands.sort_unstable();
        self.channel_value_operands.dedup();

        self.channel_writes_by_sym.clear();
        for w in &self.channel_value_operands {
            self.channel_writes_by_sym
                .entry(w.channel_sym)
                .or_default()
                .push((w.inst, w.value));
        }

        for &(w_site, init_v) in &self.synched_two_way_inits {
            self.synched_two_way_by_site.entry(w_site).or_insert(init_v);
        }

        self.channel_global_readers.sort_unstable();
        self.channel_global_readers.dedup();

        self.dynamic_context_reader_funcs = self
            .channel_global_readers
            .iter()
            .filter_map(|&(sym, fid)| (sym == CONTEXT_ANY_SYM).then_some(fid))
            .collect();
        for dom in ChannelDomain::ALL {
            let any = channel_any_sym(dom);
            self.dynamic_domain_reader_funcs[dom.idx()] = self
                .channel_global_readers
                .iter()
                .filter_map(|&(sym, fid)| (sym == any).then_some(fid))
                .collect();
        }
        self.rebuild_channel_reader_caches();

        let mut dyn_ctx = self.has_dynamic_context_writer;
        let mut dyn_dom = [false; ChannelDomain::MAX_DOMAINS];
        for &(dom, _) in self.handle_new_inits.values() {
            dyn_dom[dom.idx()] = true;
        }
        for w in &self.channel_value_operands {
            let csym = w.channel_sym;
            if csym == CONTEXT_ANY_SYM {
                dyn_ctx = true;
            } else if let Some(dom) = channel_domain_of_sym(csym)
                && csym == channel_any_sym(dom)
            {
                dyn_dom[dom.idx()] = true;
            }
        }
        for &(_, csym) in &self.post_read_dyn_loads {
            if csym == CONTEXT_ANY_SYM {
                dyn_ctx = true;
            } else if let Some(dom) = channel_domain_of_sym(csym)
                && csym == channel_any_sym(dom)
            {
                dyn_dom[dom.idx()] = true;
            }
        }
        self.has_dynamic_context_writer = dyn_ctx;
        self.has_dynamic_domain_writer = dyn_dom;
    }

    /// Deterministically (`N20`) merge `other` into `self` across all maps, vectors,
    /// sets, and all [`ChannelDomain::MAX_DOMAINS`] domain slots.
    pub fn merge(&mut self, other: ReactiveTaintIndex) {
        fn extend_unique_vec<T: PartialEq>(dst: &mut Vec<T>, src: Vec<T>) {
            for item in src {
                if !dst.contains(&item) {
                    dst.push(item);
                }
            }
        }

        fn merge_sorted_dedup_vec<T: Ord>(dst: &mut Vec<T>, src: Vec<T>) {
            if src.is_empty() {
                return;
            }
            dst.extend(src);
            dst.sort_unstable();
            dst.dedup();
        }

        let ReactiveTaintIndex {
            bridged_peers,
            backing_props,
            func_class_sites,
            wrapper_sites,
            wrapper_val_sites,
            wrapper_init_args,
            channel_read_calls,
            channel_write_calls,
            confirmed_channel_writes,
            confirmed_channel_reads,
            confirmed_channel_has_calls,
            post_read_dyn_loads,
            specialized_thin_channel_calls,
            pruned_thin_channel_inner_calls,
            has_dynamic_context_writer,
            has_dynamic_domain_writer,
            dynamic_context_reader_funcs,
            dynamic_domain_reader_funcs,
            context_provider_links,
            channel_value_operands,
            channel_writes_by_sym,
            readable_channel_props,
            writable_channel_props,
            readable_wrapper_vals,
            writable_wrapper_vals,
            channel_global_readers,
            wrapper_get_calls,
            wrapper_set_calls,
            get_raw_object_calls,
            synched_two_way_inits,
            synched_two_way_by_site,
            synched_two_way_props,
            wrapper_owner_props,
            lazy_creates,
            lazy_pops,
            lazy_pop_uses,
            synthetic_lazy_bridge_end,
            view_create_calls,
            animate_to_calls,
            declare_watch_calls,
            render_closure_calls,
            foreach_update_calls,
            param_sync_calls,
            channel_handles,
            handle_get_calls,
            handle_set_calls,
            handle_prop_stores,
            domain_handle_new_calls,
            handle_new_inits,
            sdk_super_ctor_calls,
            bookkeeping_noop_calls,
            modeled_call_bits,
            ctr_call_bits,
            scoped_handle_new_call_bits,
            call_bits_finalized,
            sorted_channel_handles: _,
            saturated_two_way_channel_syms: _,
            saturated_all_channel_syms: _,
            uncertain_handle_carriers,
            uncertain_reactive_calls,
            has_saturated_handle_write: _,
            has_saturated_handle_read: _,
            precomputed_saturated_set_sites: _,
            readers_by_sym: _,
            domain_all_readers: _,
            context_all_readers: _,
        } = other;

        for (k, vs) in bridged_peers {
            merge_sorted_dedup_vec(self.bridged_peers.entry(k).or_default(), vs);
        }
        self.backing_props.extend(backing_props);
        if self.func_class_sites.len() < func_class_sites.len() {
            self.func_class_sites.resize(func_class_sites.len(), None);
        }
        for (i, site_opt) in func_class_sites.into_iter().enumerate() {
            if self.func_class_sites[i].is_none() {
                self.func_class_sites[i] = site_opt;
            }
        }
        self.wrapper_sites.extend(wrapper_sites);
        self.wrapper_val_sites.extend(wrapper_val_sites);
        for (k, v) in wrapper_init_args {
            self.wrapper_init_args.entry(k).or_insert(v);
        }
        for (k, v) in channel_read_calls {
            self.channel_read_calls.entry(k).or_insert(v);
        }
        for (k, vs) in channel_write_calls {
            extend_unique_vec(self.channel_write_calls.entry(k).or_default(), vs);
        }
        for (k, v) in confirmed_channel_writes {
            self.confirmed_channel_writes.entry(k).or_insert(v);
        }
        for (k, v) in confirmed_channel_reads {
            self.confirmed_channel_reads.entry(k).or_insert(v);
        }
        self.confirmed_channel_has_calls
            .extend(confirmed_channel_has_calls);
        merge_sorted_dedup_vec(&mut self.post_read_dyn_loads, post_read_dyn_loads);
        self.specialized_thin_channel_calls
            .extend(specialized_thin_channel_calls);
        self.pruned_thin_channel_inner_calls
            .extend(pruned_thin_channel_inner_calls);
        self.has_dynamic_context_writer |= has_dynamic_context_writer;
        for (dst, src) in self
            .has_dynamic_domain_writer
            .iter_mut()
            .zip(has_dynamic_domain_writer)
        {
            *dst |= src;
        }
        merge_sorted_dedup_vec(
            &mut self.dynamic_context_reader_funcs,
            dynamic_context_reader_funcs,
        );
        for (dst, src) in self
            .dynamic_domain_reader_funcs
            .iter_mut()
            .zip(dynamic_domain_reader_funcs)
        {
            merge_sorted_dedup_vec(dst, src);
        }
        extend_unique_vec(&mut self.context_provider_links, context_provider_links);
        if !channel_value_operands.is_empty() {
            self.channel_value_operands.extend(channel_value_operands);
            self.channel_value_operands.sort_unstable();
            self.channel_value_operands.dedup();
        }
        for (k, vs) in channel_writes_by_sym {
            extend_unique_vec(self.channel_writes_by_sym.entry(k).or_default(), vs);
        }
        for w in &self.channel_value_operands {
            let dst = self.channel_writes_by_sym.entry(w.channel_sym).or_default();
            if !dst.contains(&(w.inst, w.value)) {
                dst.push((w.inst, w.value));
            }
        }
        for (k, vs) in readable_channel_props {
            extend_unique_vec(self.readable_channel_props.entry(k).or_default(), vs);
        }
        for (k, vs) in writable_channel_props {
            extend_unique_vec(self.writable_channel_props.entry(k).or_default(), vs);
        }
        for (k, vs) in readable_wrapper_vals {
            extend_unique_vec(self.readable_wrapper_vals.entry(k).or_default(), vs);
        }
        for (k, vs) in writable_wrapper_vals {
            extend_unique_vec(self.writable_wrapper_vals.entry(k).or_default(), vs);
        }
        merge_sorted_dedup_vec(&mut self.channel_global_readers, channel_global_readers);
        for (k, v) in wrapper_get_calls {
            self.wrapper_get_calls.entry(k).or_insert(v);
        }
        for (k, v) in wrapper_set_calls {
            self.wrapper_set_calls.entry(k).or_insert(v);
        }
        for (k, v) in get_raw_object_calls {
            self.get_raw_object_calls.entry(k).or_insert(v);
        }
        extend_unique_vec(&mut self.synched_two_way_inits, synched_two_way_inits);
        for (k, v) in synched_two_way_by_site {
            self.synched_two_way_by_site.entry(k).or_insert(v);
        }
        for &(w_site, init_v) in &self.synched_two_way_inits {
            self.synched_two_way_by_site.entry(w_site).or_insert(init_v);
        }
        for (k, vs) in synched_two_way_props {
            extend_unique_vec(self.synched_two_way_props.entry(k).or_default(), vs);
        }
        for (k, vs) in wrapper_owner_props {
            extend_unique_vec(self.wrapper_owner_props.entry(k).or_default(), vs);
        }
        for (k, v) in lazy_creates {
            self.lazy_creates.entry(k).or_insert(v);
        }
        for (k, v) in lazy_pops {
            self.lazy_pops.entry(k).or_insert(v);
        }
        for (k, vs) in lazy_pop_uses {
            extend_unique_vec(self.lazy_pop_uses.entry(k).or_default(), vs);
        }
        for (k, v) in synthetic_lazy_bridge_end {
            self.synthetic_lazy_bridge_end.entry(k).or_insert(v);
        }
        self.view_create_calls.extend(view_create_calls);
        for (k, vs) in animate_to_calls {
            extend_unique_vec(self.animate_to_calls.entry(k).or_default(), vs);
        }
        for (k, info) in declare_watch_calls {
            match self.declare_watch_calls.get_mut(&k) {
                Some(existing) => extend_unique_vec(&mut existing.watch_funcs, info.watch_funcs),
                None => {
                    self.declare_watch_calls.insert(k, info);
                }
            }
        }
        for (k, info) in render_closure_calls {
            match self.render_closure_calls.get_mut(&k) {
                Some(existing) => extend_unique_vec(&mut existing.cb_funcs, info.cb_funcs),
                None => {
                    self.render_closure_calls.insert(k, info);
                }
            }
        }
        for (k, info) in foreach_update_calls {
            match self.foreach_update_calls.get_mut(&k) {
                Some(existing) => {
                    if existing.gen_funcs.is_empty() {
                        existing.gen_funcs = info.gen_funcs;
                        existing.wrap_field = info.wrap_field;
                    } else if existing.wrap_field == info.wrap_field {
                        extend_unique_vec(&mut existing.gen_funcs, info.gen_funcs);
                    }
                }
                None => {
                    self.foreach_update_calls.insert(k, info);
                }
            }
        }
        for (k, v) in param_sync_calls {
            self.param_sync_calls.entry(k).or_insert(v);
        }
        for (k, v) in channel_handles {
            self.channel_handles.entry(k).or_insert(v);
        }
        let merge_handle_sites = |dst: &mut Vec<InstId>, src: Vec<InstId>| {
            if dst.first().copied() == Some(SATURATED_CHANNEL_HANDLE) {
                return;
            }
            if src.contains(&SATURATED_CHANNEL_HANDLE) {
                *dst = vec![SATURATED_CHANNEL_HANDLE];
                return;
            }
            for s in src {
                if dst.contains(&s) {
                    continue;
                }
                if dst.len() >= 16 {
                    *dst = vec![SATURATED_CHANNEL_HANDLE];
                    return;
                }
                dst.push(s);
            }
        };
        for (k, vs) in handle_get_calls {
            merge_handle_sites(self.handle_get_calls.entry(k).or_default(), vs);
        }
        for (k, hset) in handle_set_calls {
            match self.handle_set_calls.get_mut(&k) {
                Some(existing) => merge_handle_sites(&mut existing.handle_sites, hset.handle_sites),
                None => {
                    self.handle_set_calls.insert(k, hset);
                }
            }
        }
        extend_unique_vec(&mut self.handle_prop_stores, handle_prop_stores);
        self.rebuild_saturated_handle_caches();
        for (dst, src) in self
            .domain_handle_new_calls
            .iter_mut()
            .zip(domain_handle_new_calls)
        {
            dst.extend(src);
        }
        for (k, v) in handle_new_inits {
            self.handle_new_inits.entry(k).or_insert(v);
        }
        for (k, v) in sdk_super_ctor_calls {
            match self.sdk_super_ctor_calls.get_mut(&k) {
                Some(existing) => {
                    if existing.is_none() {
                        *existing = v;
                    }
                }
                None => {
                    self.sdk_super_ctor_calls.insert(k, v);
                }
            }
        }
        self.bookkeeping_noop_calls.extend(bookkeeping_noop_calls);
        self.uncertain_handle_carriers
            .extend(uncertain_handle_carriers);
        self.uncertain_reactive_calls
            .extend(uncertain_reactive_calls);
        self.rebuild_channel_reader_caches();
        if self.modeled_call_bits.is_empty() {
            self.modeled_call_bits = modeled_call_bits;
        } else if !modeled_call_bits.is_empty() {
            self.modeled_call_bits.or_with(&modeled_call_bits);
        }
        if self.ctr_call_bits.is_empty() {
            self.ctr_call_bits = ctr_call_bits;
        } else if !ctr_call_bits.is_empty() {
            self.ctr_call_bits.or_with(&ctr_call_bits);
        }
        if self.call_bits_finalized && call_bits_finalized {
            if self.scoped_handle_new_call_bits.is_empty() {
                self.scoped_handle_new_call_bits = scoped_handle_new_call_bits;
            } else if !scoped_handle_new_call_bits.is_empty() {
                self.scoped_handle_new_call_bits
                    .or_with(&scoped_handle_new_call_bits);
            }
        } else {
            self.call_bits_finalized = false;
            self.scoped_handle_new_call_bits = FuncBitSet::default();
        }
    }

    /// Prune modeled storage/channel/bookkeeping entries whose call site resolved
    /// to an internal user function body (`has_body_callee(iid) == true`).
    pub fn prune_body_resolved_calls(
        &mut self,
        reactive_model: Option<&ReactiveModelIndex>,
        has_body_callee: impl Fn(InstId) -> bool,
    ) {
        let mut to_drop: Vec<InstId> = Vec::new();
        for &iid in self
            .domain_handle_new_calls
            .iter()
            .flat_map(HashSet::iter)
            .chain(self.handle_new_inits.keys())
            .chain(self.handle_get_calls.keys())
            .chain(self.handle_set_calls.keys())
        {
            if has_body_callee(iid) {
                to_drop.push(iid);
            }
        }
        for &iid in self.channel_read_calls.keys() {
            if reactive_model.is_none_or(|rm| rm.wrapper_kind(iid).is_none())
                && has_body_callee(iid)
            {
                to_drop.push(iid);
            }
        }
        for &iid in self.channel_write_calls.keys() {
            if reactive_model.is_none_or(|rm| rm.wrapper_kind(iid).is_none())
                && has_body_callee(iid)
            {
                to_drop.push(iid);
            }
        }
        if !to_drop.is_empty() {
            self.call_bits_finalized = false;
            let drop_set: HashSet<InstId> = to_drop.iter().copied().collect();
            for iid in to_drop {
                for set in &mut self.domain_handle_new_calls {
                    set.remove(&iid);
                }
                self.handle_new_inits.remove(&iid);
                if self.handle_get_calls.remove(&iid).is_some() {
                    self.wrapper_get_calls.remove(&iid);
                }
                if self.handle_set_calls.remove(&iid).is_some() {
                    self.wrapper_set_calls.remove(&iid);
                }
                self.channel_handles.remove(&iid);
                self.channel_read_calls.remove(&iid);
                self.channel_write_calls.remove(&iid);
                self.confirmed_channel_writes.remove(&iid);
                self.confirmed_channel_reads.remove(&iid);
                self.wrapper_init_args.remove(&iid);
                self.uncertain_reactive_calls.remove(&iid);
            }
            self.channel_value_operands
                .retain(|w| !drop_set.contains(&w.inst));
            self.post_read_dyn_loads
                .retain(|&(iid, _)| !drop_set.contains(&iid));
            self.rebuild_saturated_handle_caches();
        }
        self.bookkeeping_noop_calls
            .retain(|&iid| !has_body_callee(iid));
    }

    pub(crate) fn shrink_for_path_replay(&mut self) {
        self.backing_props = HashSet::new();
        self.wrapper_sites = HashSet::new();
        self.confirmed_channel_writes = HashMap::new();
        self.confirmed_channel_reads = HashMap::new();
        self.confirmed_channel_has_calls = HashSet::new();
        self.post_read_dyn_loads = Vec::new();
        self.pruned_thin_channel_inner_calls = HashSet::new();
        self.dynamic_context_reader_funcs = Vec::new();
        self.dynamic_domain_reader_funcs = std::array::from_fn(|_| Vec::new());
        self.context_provider_links = Vec::new();
        self.channel_value_operands = Vec::new();
        self.channel_global_readers = Vec::new();
        self.readers_by_sym = erek_ir::collections::DetHashMap::default();
        self.domain_all_readers = std::array::from_fn(|_| Box::default());
        self.context_all_readers = Box::default();
        self.synched_two_way_inits = Vec::new();
        self.handle_prop_stores = Vec::new();
        self.domain_handle_new_calls = std::array::from_fn(|_| HashSet::new());
        self.lazy_pop_uses = HashMap::new();
        self.synthetic_lazy_bridge_end = HashMap::new();
    }

    /// Look up the enclosing `DefineClass` / `DefineSendableClass` site of `fid`.
    #[must_use]
    #[inline]
    pub fn func_class_site(&self, fid: FuncId) -> Option<InstId> {
        self.func_class_sites.get(fid.index()).copied().flatten()
    }

    #[inline]
    pub(crate) fn dynamic_context_reader_funcs(&self) -> &[FuncId] {
        &self.dynamic_context_reader_funcs
    }

    /// Whether `domain` has at least one dynamic-key channel write.
    #[must_use]
    #[inline]
    pub const fn has_dynamic_writer(&self, domain: ChannelDomain) -> bool {
        self.has_dynamic_domain_writer[domain.idx()]
    }

    /// Record that `domain` has a dynamic-key channel write.
    #[inline]
    pub fn set_dynamic_writer(&mut self, domain: ChannelDomain) {
        self.has_dynamic_domain_writer[domain.idx()] = true;
    }

    /// Borrow the slice of functions reading a dynamic key on `domain`.
    #[must_use]
    #[inline]
    pub fn dynamic_reader_funcs(&self, domain: ChannelDomain) -> &[FuncId] {
        &self.dynamic_domain_reader_funcs[domain.idx()]
    }

    /// Mutably borrow the vector of functions reading a dynamic key on `domain`.
    #[inline]
    pub fn dynamic_reader_funcs_mut(&mut self, domain: ChannelDomain) -> &mut Vec<FuncId> {
        &mut self.dynamic_domain_reader_funcs[domain.idx()]
    }

    /// Append `fid` as a dynamic-key reader on `domain`.
    #[inline]
    pub fn push_dynamic_reader(&mut self, domain: ChannelDomain, fid: FuncId) {
        self.dynamic_domain_reader_funcs[domain.idx()].push(fid);
    }

    /// Record an unshadowed `new ScopedChannelHandle(...)` constructor call on `domain`.
    #[inline]
    pub fn insert_scoped_handle_new(&mut self, domain: ChannelDomain, iid: InstId) {
        self.domain_handle_new_calls[domain.idx()].insert(iid);
        self.call_bits_finalized = false;
    }

    /// Whether `call` is an unshadowed scoped channel-handle `new` constructor call.
    #[must_use]
    #[inline]
    pub fn is_scoped_handle_new_call(&self, call: InstId) -> bool {
        if self.call_bits_finalized {
            self.scoped_handle_new_call_bits.get(call.index())
        } else {
            self.domain_handle_new_calls
                .iter()
                .any(|set| set.contains(&call))
        }
    }

    /// Borrow all reactive accessor peer symbols bridged to `prop`.
    #[must_use]
    #[inline]
    pub fn bridged_peers_of(&self, prop: Sym) -> &[Sym] {
        self.bridged_peers.get(&prop).map_or(&[], Vec::as_slice)
    }

    #[inline]
    pub(crate) fn wrapper_init_arg(&self, call: InstId) -> Option<ValueId> {
        self.wrapper_init_args.get(&call).copied()
    }

    #[inline]
    pub(crate) fn wrapper_set_call(&self, call: InstId) -> Option<(ValueId, ValueId)> {
        self.wrapper_set_calls
            .get(&call)
            .map(|ws| (ws.receiver, ws.value))
    }

    #[inline]
    pub(crate) fn context_provider_links(&self) -> &[ContextProviderEdge] {
        &self.context_provider_links
    }

    #[inline]
    pub(crate) fn synched_two_way_inits(&self) -> &[(InstId, ValueId)] {
        &self.synched_two_way_inits
    }

    #[inline]
    pub(crate) fn channel_value_operands(&self) -> &[ChannelValueWrite] {
        &self.channel_value_operands
    }

    #[inline]
    pub(crate) fn channel_global_readers(&self) -> &[(Sym, FuncId)] {
        &self.channel_global_readers
    }

    #[inline]
    pub(crate) fn is_wrapper_val(&self, module: &Module, value: ValueId) -> bool {
        self.wrapper_val_sites.contains(&peel_movs(module, value))
    }

    #[inline]
    pub(crate) fn writable_channel_props_of(&self, fid: FuncId, cid: ClassId, prop: Sym) -> &[Sym] {
        self.writable_channel_props
            .get(&ScopedPropKey::new(cid, self.func_class_site(fid), prop))
            .map_or(&[], Vec::as_slice)
    }

    #[inline]
    pub(crate) fn synched_two_way_props_of(
        &self,
        fid: FuncId,
        cid: ClassId,
        prop: Sym,
    ) -> &[(InstId, ValueId)] {
        self.synched_two_way_props
            .get(&ScopedPropKey::new(cid, self.func_class_site(fid), prop))
            .map_or(&[], Vec::as_slice)
    }

    #[inline]
    pub(crate) fn channel_write_calls_at(&self, call: InstId) -> &[ChannelValueOperand] {
        self.channel_write_calls
            .get(&call)
            .map_or(&[], Vec::as_slice)
    }

    #[inline]
    pub(crate) fn writable_wrapper_vals_of(&self, recv_w: ValueId) -> &[Sym] {
        self.writable_wrapper_vals
            .get(&recv_w)
            .map_or(&[], Vec::as_slice)
    }

    #[inline]
    pub(crate) fn synched_two_way_init_of(&self, w_site: InstId) -> Option<ValueId> {
        self.synched_two_way_by_site.get(&w_site).copied()
    }

    #[inline]
    pub(crate) fn wrapper_owner_props_of(&self, w_site: InstId) -> Option<&[WrapperOwnerProp]> {
        self.wrapper_owner_props.get(&w_site).map(Vec::as_slice)
    }

    #[inline]
    pub(crate) fn lazy_create_at(&self, call: InstId) -> Option<&LazyIterCreateInfo> {
        self.lazy_creates.get(&call)
    }

    #[inline]
    pub(crate) fn lazy_pop_at(&self, call: InstId) -> Option<&LazyIterPopInfo> {
        self.lazy_pops.get(&call)
    }

    #[inline]
    pub(crate) fn is_animate_to_call(&self, call: InstId) -> bool {
        self.animate_to_calls.contains_key(&call)
    }

    #[inline]
    pub(crate) fn animate_to_callbacks(&self, call: InstId) -> Option<&[FuncId]> {
        self.animate_to_calls.get(&call).map(Vec::as_slice)
    }

    #[inline]
    pub(crate) fn is_view_create_call(&self, call: InstId) -> bool {
        self.view_create_calls.contains(&call)
    }

    #[inline]
    pub(crate) fn lazy_pop_uses(&self) -> &HashMap<InstId, Vec<ValueId>> {
        &self.lazy_pop_uses
    }

    #[inline]
    pub(crate) fn synthetic_bridge_pop(&self, v: ValueId) -> Option<InstId> {
        self.synthetic_lazy_bridge_end.get(&v).copied()
    }

    #[inline]
    pub(crate) fn handle_get_sites_at(&self, call: InstId) -> Option<&[InstId]> {
        self.handle_get_calls.get(&call).map(Vec::as_slice)
    }

    #[inline]
    pub(crate) fn handle_set_call(&self, call: InstId) -> Option<(&[InstId], ValueId)> {
        self.handle_set_calls
            .get(&call)
            .map(|hs| (hs.handle_sites.as_slice(), hs.value))
    }

    #[inline]
    pub(crate) fn channel_handle_info(&self, hs: InstId) -> Option<ChannelHandleInfo> {
        self.channel_handles.get(&hs).copied()
    }

    #[inline]
    pub(crate) fn saturated_two_way_channel_syms(&self) -> &[Sym] {
        &self.saturated_two_way_channel_syms
    }

    #[inline]
    pub(crate) fn saturated_all_channel_syms(&self) -> &[Sym] {
        &self.saturated_all_channel_syms
    }

    /// Iterate synthetic channel symbols read by `h_sites` (folding above `32` handles
    /// when `h_sites` contains [`SATURATED_CHANNEL_HANDLE`]).
    pub(crate) fn for_each_expanded_handle_channel_sym(
        &self,
        h_sites: &[InstId],
        mut f: impl FnMut(Sym),
    ) {
        if h_sites.contains(&SATURATED_CHANNEL_HANDLE) {
            for &csym in &self.saturated_all_channel_syms {
                f(csym);
            }
        } else {
            for &hs in h_sites {
                if let Some(info) = self.channel_handle_info(hs) {
                    f(info.channel_sym);
                }
            }
        }
    }

    /// Whether a `h.get()` site with `h_sites` matches a heap predicate (`match_heap`)
    /// or channel predicate (`match_chan`), handling [`SATURATED_CHANNEL_HANDLE`] in
    /// `O(1)` (`<= 32` bounded steps) alongside [`SATURATED_HANDLE_HEAP_SYM`] and
    /// [`SATURATED_HANDLE_READ_SYM`].
    pub(crate) fn handle_get_matches(
        &self,
        h_sites: &[InstId],
        mut match_heap: impl FnMut(InstId) -> bool,
        mut match_chan: impl FnMut(Sym) -> bool,
    ) -> bool {
        if self.has_saturated_handle_write && match_chan(SATURATED_HANDLE_HEAP_SYM) {
            return true;
        }
        if Self::handle_sites_overflow_heap_cap(h_sites) {
            if match_chan(SATURATED_HANDLE_READ_SYM) {
                return true;
            }
            if h_sites.contains(&SATURATED_CHANNEL_HANDLE) {
                if self
                    .saturated_all_channel_syms
                    .iter()
                    .any(|&csym| match_chan(csym))
                {
                    return true;
                }
            } else if h_sites.iter().any(|&hs| {
                self.channel_handle_info(hs)
                    .is_some_and(|info| match_chan(info.channel_sym))
            }) {
                return true;
            }
            let (bounded_hs, _) = self.collect_bounded_handle_set_sites(h_sites);
            bounded_hs.iter().any(&mut match_heap)
        } else {
            h_sites.iter().any(|&hs| {
                match_heap(hs)
                    || self
                        .channel_handle_info(hs)
                        .is_some_and(|info| match_chan(info.channel_sym))
            })
        }
    }

    /// Collect up to `32` real non-sentinel handle sites (`AllocSiteSet`) plus whether
    /// `h_sites` overflowed or contained [`SATURATED_CHANNEL_HANDLE`] (requiring
    /// [`SATURATED_HANDLE_HEAP_SYM`] emission so one-way handles beyond site `32` stay sound).
    #[must_use]
    pub(crate) fn collect_bounded_handle_set_sites(
        &self,
        h_sites: &[InstId],
    ) -> (AllocSiteSet, bool) {
        const MAX_SATURATED_HEAP_HANDLE_SITES: usize = 32;
        if h_sites == [SATURATED_CHANNEL_HANDLE] {
            return (self.precomputed_saturated_set_sites.clone(), true);
        }
        let mut hs_set = AllocSiteSet::new();
        if h_sites.contains(&SATURATED_CHANNEL_HANDLE) {
            for &hs in h_sites {
                if hs != SATURATED_CHANNEL_HANDLE && hs_set.len() < MAX_SATURATED_HEAP_HANDLE_SITES
                {
                    hs_set.insert(hs);
                }
            }
            for hs in self.precomputed_saturated_set_sites.iter() {
                if hs_set.len() >= MAX_SATURATED_HEAP_HANDLE_SITES {
                    break;
                }
                hs_set.insert(hs);
            }
            (hs_set, true)
        } else {
            let mut overflowed = false;
            for &hs in h_sites {
                if hs_set.len() < MAX_SATURATED_HEAP_HANDLE_SITES || hs_set.contains(hs) {
                    hs_set.insert(hs);
                } else {
                    overflowed = true;
                }
            }
            (hs_set, overflowed)
        }
    }

    /// Mark `call` as a modeled reactive call whose receiver is not definitely
    /// confirmed, preserving positive reactive/channel transfers while keeping
    /// native call-argument-to-return fallback active.
    #[inline]
    pub fn mark_uncertain_reactive_call(&mut self, call: InstId) {
        self.uncertain_reactive_calls.insert(call);
    }

    /// Mark `val` as a reactive channel-handle carrier that may also hold a
    /// non-handle runtime value, preventing handle methods on `val` (or values
    /// derived from `val`) from suppressing native call fallback.
    #[inline]
    pub fn mark_uncertain_handle_carrier(&mut self, val: ValueId) {
        self.uncertain_handle_carriers.insert(val);
    }

    /// Returns `true` when `val` may reach a reactive channel handle *and* may also
    /// alias a non-handle runtime value (so handle-only bookkeeping methods such as
    /// `.info(...)` must not suppress conservative call fallback).
    #[must_use]
    #[inline]
    pub fn is_uncertain_handle_carrier(&self, val: ValueId) -> bool {
        self.uncertain_handle_carriers.contains(&val)
    }

    #[must_use]
    #[inline]
    pub(crate) fn is_uncertain_reactive_call(&self, call: InstId) -> bool {
        self.uncertain_reactive_calls.contains(&call)
    }

    #[inline]
    pub(crate) fn is_channel_handle_site(&self, iid: InstId) -> bool {
        self.channel_handles.contains_key(&iid)
    }

    #[inline]
    pub(crate) fn handle_prop_stores(&self) -> &[HandlePropStore] {
        &self.handle_prop_stores
    }

    #[inline]
    pub(crate) fn handle_new_init_at(&self, call: InstId) -> Option<(ChannelDomain, ValueId)> {
        self.handle_new_inits.get(&call).copied()
    }

    #[inline]
    pub(crate) fn sdk_super_ctor_this(&self, call: InstId) -> Option<ValueId> {
        self.sdk_super_ctor_calls.get(&call).copied().flatten()
    }

    #[inline]
    pub(crate) fn channel_read_sym_at(&self, call: InstId) -> Option<Sym> {
        self.channel_read_calls
            .get(&call)
            .copied()
            .filter(|_| !self.channel_handles.contains_key(&call))
    }

    #[inline]
    pub(crate) fn has_custom_call_flow(&self, call: InstId) -> bool {
        self.lazy_creates.contains_key(&call)
            || self.lazy_pops.contains_key(&call)
            || self.animate_to_calls.contains_key(&call)
            || self.declare_watch_calls.contains_key(&call)
            || self.render_closure_calls.contains_key(&call)
            || self.foreach_update_calls.contains_key(&call)
    }

    #[inline]
    pub(crate) fn is_uncertain_handle_call(&self, call: InstId) -> bool {
        (self.handle_set_calls.contains_key(&call)
            && self
                .wrapper_set_calls
                .get(&call)
                .is_some_and(|w| self.is_uncertain_handle_carrier(w.receiver)))
            || (self.handle_get_calls.contains_key(&call)
                && self
                    .wrapper_get_calls
                    .get(&call)
                    .is_some_and(|&r| self.is_uncertain_handle_carrier(r)))
    }

    #[inline]
    pub(crate) fn suppresses_native_identity(&self, call: InstId) -> bool {
        if self.uncertain_reactive_calls.contains(&call) || self.is_uncertain_handle_call(call) {
            return false;
        }
        self.is_modeled_reactive_call(call)
            || self.bookkeeping_noop_calls.contains(&call)
            || self.pruned_thin_channel_inner_calls.contains(&call)
    }

    #[inline]
    pub(crate) fn is_non_storing_view_call(&self, call: InstId) -> bool {
        if self.uncertain_reactive_calls.contains(&call) || self.is_uncertain_handle_call(call) {
            return false;
        }
        self.has_custom_call_flow(call)
            || self.view_create_calls.contains(&call)
            || self.bookkeeping_noop_calls.contains(&call)
    }

    #[inline]
    pub(crate) fn is_non_escaping_view_call(&self, call: InstId) -> bool {
        if self.uncertain_reactive_calls.contains(&call) || self.is_uncertain_handle_call(call) {
            return false;
        }
        self.is_non_storing_view_call(call) || self.param_sync_calls.contains_key(&call)
    }

    #[inline]
    pub(crate) fn is_non_host_escaping_call(&self, call: InstId) -> bool {
        if self.uncertain_reactive_calls.contains(&call) || self.is_uncertain_handle_call(call) {
            return false;
        }
        self.is_non_escaping_view_call(call)
            || self.is_modeled_reactive_call(call)
            || self.is_scoped_handle_new_call(call)
            || self.pruned_thin_channel_inner_calls.contains(&call)
    }

    #[inline]
    pub(crate) fn declare_watch_at(&self, call: InstId) -> Option<&DeclareWatchInfo> {
        self.declare_watch_calls.get(&call)
    }

    #[inline]
    pub(crate) fn render_closure_at(&self, call: InstId) -> Option<&RenderClosureInfo> {
        self.render_closure_calls.get(&call)
    }

    #[inline]
    pub(crate) fn foreach_update_at(&self, call: InstId) -> Option<&ForEachUpdateInfo> {
        self.foreach_update_calls.get(&call)
    }

    #[inline]
    pub(crate) fn param_sync_call(&self, call: InstId) -> Option<ParamSyncCallInfo> {
        self.param_sync_calls.get(&call).copied()
    }

    #[inline]
    pub(crate) fn is_bookkeeping_noop_call(&self, call: InstId) -> bool {
        self.bookkeeping_noop_calls.contains(&call)
    }

    pub(crate) fn record_prop_touch_at_call(
        &self,
        iid: InstId,
        fid: FuncId,
        by_prop: &mut HashMap<Sym, Vec<FuncId>>,
        writers_by_prop: &mut HashMap<Sym, Vec<FuncId>>,
        has_dyn: &mut bool,
    ) {
        if let Some(ps) = self.param_sync_calls.get(&iid) {
            match ps.key {
                FieldKey::Named(sym) => {
                    let b = by_prop.entry(sym).or_default();
                    if b.last() != Some(&fid) {
                        b.push(fid);
                    }
                    let w = writers_by_prop.entry(sym).or_default();
                    if w.last() != Some(&fid) {
                        w.push(fid);
                    }
                }
                FieldKey::AnyDynamic | FieldKey::AnyIndex => {
                    *has_dyn = true;
                }
            }
        }
    }

    fn rebuild_channel_reader_caches(&mut self) {
        self.readers_by_sym.clear();
        let mut raw_dom_all: [Vec<FuncId>; ChannelDomain::MAX_DOMAINS] =
            self.dynamic_domain_reader_funcs.clone();
        let mut raw_ctx_all: Vec<FuncId> = self.dynamic_context_reader_funcs.clone();

        let entries = self.channel_global_readers.as_slice();
        let mut start = 0usize;
        while start < entries.len() {
            let sym = entries[start].0;
            let mut end = start + 1;
            while end < entries.len() && entries[end].0 == sym {
                end += 1;
            }
            let run = &entries[start..end];
            if let Some(dom) = channel_domain_of_sym(sym) {
                let di = dom.idx();
                raw_dom_all[di].extend(run.iter().map(|&(_, fid)| fid));
                if sym != channel_any_sym(dom) {
                    let list: Vec<FuncId> = run.iter().map(|&(_, fid)| fid).collect();
                    self.readers_by_sym.insert(sym, list.into_boxed_slice());
                }
            } else if is_context_sym(sym) {
                raw_ctx_all.extend(run.iter().map(|&(_, fid)| fid));
                if sym != CONTEXT_ANY_SYM {
                    let list: Vec<FuncId> = run.iter().map(|&(_, fid)| fid).collect();
                    self.readers_by_sym.insert(sym, list.into_boxed_slice());
                }
            } else if is_exact_channel_sym(sym) {
                let list: Vec<FuncId> = run.iter().map(|&(_, fid)| fid).collect();
                self.readers_by_sym.insert(sym, list.into_boxed_slice());
            }
            start = end;
        }

        for (di, mut list) in raw_dom_all.into_iter().enumerate() {
            list.sort_unstable();
            list.dedup();
            self.domain_all_readers[di] = list.into_boxed_slice();
        }
        raw_ctx_all.sort_unstable();
        raw_ctx_all.dedup();
        self.context_all_readers = raw_ctx_all.into_boxed_slice();
    }

    #[inline]
    pub(crate) fn exact_readers_of_channel(&self, csym: Sym) -> &[FuncId] {
        self.readers_by_sym.get(&csym).map_or(&[], Box::as_ref)
    }

    #[inline]
    pub(crate) fn domain_all_readers(&self, domain: ChannelDomain) -> &[FuncId] {
        &self.domain_all_readers[domain.idx()]
    }

    #[inline]
    pub(crate) fn context_all_readers(&self) -> &[FuncId] {
        &self.context_all_readers
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn for_each_reader_of_channel(&self, csym: Sym, mut f: impl FnMut(FuncId)) {
        fn merge_sorted_slices(a: &[FuncId], b: &[FuncId], f: &mut impl FnMut(FuncId)) {
            let (mut i, mut j) = (0usize, 0usize);
            while i < a.len() && j < b.len() {
                match a[i].cmp(&b[j]) {
                    std::cmp::Ordering::Less => {
                        f(a[i]);
                        i += 1;
                    }
                    std::cmp::Ordering::Greater => {
                        f(b[j]);
                        j += 1;
                    }
                    std::cmp::Ordering::Equal => {
                        f(a[i]);
                        i += 1;
                        j += 1;
                    }
                }
            }
            for &fid in &a[i..] {
                f(fid);
            }
            for &fid in &b[j..] {
                f(fid);
            }
        }

        if let Some(dom) = channel_domain_of_sym(csym) {
            if csym == channel_any_sym(dom) {
                for &fid in &self.domain_all_readers[dom.idx()] {
                    f(fid);
                }
            } else {
                merge_sorted_slices(
                    self.exact_readers_of_channel(csym),
                    self.dynamic_reader_funcs(dom),
                    &mut f,
                );
            }
        } else if csym == CONTEXT_ANY_SYM {
            for &fid in &self.context_all_readers {
                f(fid);
            }
        } else if is_context_sym(csym) {
            merge_sorted_slices(
                self.exact_readers_of_channel(csym),
                self.dynamic_context_reader_funcs(),
                &mut f,
            );
        } else if is_exact_channel_sym(csym) {
            for &fid in self.exact_readers_of_channel(csym) {
                f(fid);
            }
        }
    }

    pub(crate) fn replay_operand_pairs(&self) -> Vec<(InstId, ValueId)> {
        let mut out: Vec<(InstId, ValueId)> = Vec::new();
        for w in &self.channel_value_operands {
            out.push((w.inst, w.value));
        }
        for (&iid, list) in &self.channel_write_calls {
            for op in list {
                out.push((iid, op.value));
            }
        }
        for (&iid, &val) in &self.wrapper_init_args {
            out.push((iid, val));
        }
        for (&iid, ws) in &self.wrapper_set_calls {
            out.push((iid, ws.receiver));
            out.push((iid, ws.value));
        }
        for (&iid, &recv_w) in &self.wrapper_get_calls {
            out.push((iid, recv_w));
        }
        for (&iid, &arg) in &self.get_raw_object_calls {
            out.push((iid, arg));
        }
        for (&iid, hs) in &self.handle_set_calls {
            out.push((iid, hs.value));
        }
        for (&iid, &(_, init_v)) in &self.handle_new_inits {
            out.push((iid, init_v));
        }
        for (&iid, &own_this) in &self.sdk_super_ctor_calls {
            if let Some(tv) = own_this {
                out.push((iid, tv));
            }
        }
        for (&w_site, &init_v) in &self.synched_two_way_by_site {
            out.push((w_site, init_v));
        }
        for owners in self.wrapper_owner_props.values() {
            for owner in owners {
                out.push((owner.store_inst, owner.owner_object));
            }
        }
        for (&iid, ps) in &self.param_sync_calls {
            out.push((iid, ps.recv_this));
            out.push((iid, ps.val));
        }
        for (&iid, dw) in &self.declare_watch_calls {
            out.push((iid, dw.recv_this));
            out.push((iid, dw.prop_arg));
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Recompute packed `ctr_call_bits`, `modeled_call_bits`, and `scoped_handle_new_call_bits`
    /// over `0..n_insts`.
    pub(crate) fn rebuild_call_bits(&mut self, n_insts: usize) {
        let mut ctr_bits = FuncBitSet::new(n_insts);
        let mark = |bits: &mut FuncBitSet, iter: &mut dyn Iterator<Item = InstId>| {
            for iid in iter {
                if iid.index() < n_insts {
                    let _ = bits.set(iid.index());
                }
            }
        };
        mark(
            &mut ctr_bits,
            &mut self
                .sdk_super_ctor_calls
                .iter()
                .filter_map(|(&iid, opt)| opt.map(|_| iid)),
        );
        mark(&mut ctr_bits, &mut self.handle_new_inits.keys().copied());
        mark(&mut ctr_bits, &mut self.handle_get_calls.keys().copied());
        mark(&mut ctr_bits, &mut self.handle_set_calls.keys().copied());
        mark(&mut ctr_bits, &mut self.wrapper_init_args.keys().copied());
        mark(
            &mut ctr_bits,
            &mut self.get_raw_object_calls.keys().copied(),
        );
        mark(&mut ctr_bits, &mut self.wrapper_get_calls.keys().copied());
        mark(&mut ctr_bits, &mut self.channel_read_calls.keys().copied());
        mark(&mut ctr_bits, &mut self.channel_write_calls.keys().copied());
        mark(&mut ctr_bits, &mut self.wrapper_set_calls.keys().copied());
        mark(&mut ctr_bits, &mut self.param_sync_calls.keys().copied());

        let mut bits = ctr_bits.clone();
        mark(
            &mut bits,
            &mut self.specialized_thin_channel_calls.iter().copied(),
        );
        mark(&mut bits, &mut self.sdk_super_ctor_calls.keys().copied());
        mark(&mut bits, &mut self.declare_watch_calls.keys().copied());
        mark(&mut bits, &mut self.render_closure_calls.keys().copied());
        mark(&mut bits, &mut self.foreach_update_calls.keys().copied());
        mark(&mut bits, &mut self.animate_to_calls.keys().copied());
        mark(&mut bits, &mut self.lazy_creates.keys().copied());
        mark(&mut bits, &mut self.lazy_pops.keys().copied());
        mark(&mut bits, &mut self.view_create_calls.iter().copied());

        let mut scoped_bits = FuncBitSet::new(n_insts);
        for set in &self.domain_handle_new_calls {
            mark(&mut scoped_bits, &mut set.iter().copied());
        }

        self.ctr_call_bits = ctr_bits;
        self.modeled_call_bits = bits;
        self.scoped_handle_new_call_bits = scoped_bits;
        self.call_bits_finalized = true;
    }

    #[inline]
    pub(crate) fn is_specialized_thin_channel_call(&self, call: InstId) -> bool {
        self.specialized_thin_channel_calls.contains(&call)
    }

    #[cfg(debug_assertions)]
    pub(crate) fn is_modeled_reactive_call_slow(&self, call: InstId) -> bool {
        self.channel_write_calls.contains_key(&call)
            || self.channel_read_calls.contains_key(&call)
            || self.specialized_thin_channel_calls.contains(&call)
            || self.wrapper_set_calls.contains_key(&call)
            || self.wrapper_get_calls.contains_key(&call)
            || self.handle_get_calls.contains_key(&call)
            || self.handle_set_calls.contains_key(&call)
            || self.handle_new_inits.contains_key(&call)
            || self.sdk_super_ctor_calls.contains_key(&call)
            || self.wrapper_init_args.contains_key(&call)
            || self.get_raw_object_calls.contains_key(&call)
            || self.has_custom_call_flow(call)
            || self.view_create_calls.contains(&call)
            || self.param_sync_calls.contains_key(&call)
    }

    /// Whether `call` has any modeled reactive transfer rule in [`Self`].
    #[must_use]
    #[inline]
    pub fn is_modeled_reactive_call(&self, call: InstId) -> bool {
        let ans = self.modeled_call_bits.get(call.index());
        #[cfg(debug_assertions)]
        {
            debug_assert_eq!(ans, self.is_modeled_reactive_call_slow(call));
        }
        ans
    }

    #[cfg(debug_assertions)]
    pub(crate) fn is_modeled_reactive_ctr_call_slow(&self, call: InstId) -> bool {
        self.sdk_super_ctor_calls
            .get(&call)
            .is_some_and(Option::is_some)
            || self.handle_new_inits.contains_key(&call)
            || self.handle_get_calls.contains_key(&call)
            || self.handle_set_calls.contains_key(&call)
            || self.wrapper_init_args.contains_key(&call)
            || self.get_raw_object_calls.contains_key(&call)
            || self.wrapper_get_calls.contains_key(&call)
            || self.channel_read_calls.contains_key(&call)
            || self.channel_write_calls.contains_key(&call)
            || self.wrapper_set_calls.contains_key(&call)
            || self.param_sync_calls.contains_key(&call)
    }

    /// Whether `call` has a modeled reactive call-to-return (`CTR`) transfer rule in [`Self`].
    #[must_use]
    #[inline]
    pub fn is_modeled_reactive_ctr_call(&self, call: InstId) -> bool {
        let ans = self.ctr_call_bits.get(call.index());
        #[cfg(debug_assertions)]
        {
            debug_assert_eq!(ans, self.is_modeled_reactive_ctr_call_slow(call));
        }
        ans
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sixteen_channel_domain_bit_layout_is_disjoint_and_preserves_sparse_sentinels() {
        assert_eq!(DOMAIN_SYM_BASE, 0xE000_0000);
        assert_eq!(DOMAIN_SYM_SHIFT, 25);
        assert_eq!(DOMAIN_SYM_STRIDE, 0x0200_0000);
        assert_eq!(DOMAIN_PAYLOAD_MASK, 0x01FF_FFFF);
        assert_eq!(DOMAIN_0_SYM_TAG, 0xE000_0000);
        assert_eq!(DOMAIN_1_SYM_TAG, 0xE200_0000);
        assert_eq!(DOMAIN_2_SYM_TAG, 0xE400_0000);
        assert_eq!(DOMAIN_3_SYM_TAG, 0xE600_0000);
        assert_eq!(DOMAIN_0_ANY_SYM.raw(), 0xE1FF_FFFF);
        assert_eq!(DOMAIN_1_ANY_SYM.raw(), 0xE3FF_FFFF);
        assert_eq!(DOMAIN_2_ANY_SYM.raw(), 0xE5FF_FFFF);
        assert_eq!(DOMAIN_3_ANY_SYM.raw(), 0xE7FF_FFFF);

        let dom15 = ChannelDomain::new(15).expect("domain 15");
        assert_eq!(domain_sym_tag(dom15), 0xFE00_0000);
        assert_eq!(channel_any_sym(dom15).raw(), 0xFFFF_FFFB);
        assert_eq!(channel_sym(dom15, Sym::new(0x7FFF_FFFF)).raw(), 0xFFFF_FFFA);

        let k0 = Sym::new(0);
        let k7 = Sym::new(7);
        let k_huge = Sym::new(0x7FFF_FFFF);

        for dom in ChannelDomain::ALL {
            let s0 = channel_sym(dom, k0);
            let s7 = channel_sym(dom, k7);
            let s_clamped = channel_sym(dom, k_huge);
            let s_any = channel_any_sym(dom);

            assert!(s0.raw() < 0xFFFF_FFFC);
            assert!(s7.raw() < 0xFFFF_FFFC);
            assert!(s_clamped.raw() < 0xFFFF_FFFC);
            assert!(s_any.raw() < 0xFFFF_FFFC);
            assert_ne!(
                s_clamped, s_any,
                "clamped named key must never collide with ANY"
            );

            for sym in [s0, s7, s_clamped, s_any] {
                assert!(is_storage_channel_sym(sym));
                assert!(!is_context_sym(sym));
                assert_eq!(channel_domain_of_sym(sym), Some(dom));
                assert!(is_domain_sym(dom, sym));
                assert_eq!(is_domain_0_sym(sym), dom == ChannelDomain::DOMAIN_0);
                assert_eq!(is_domain_1_sym(sym), dom == ChannelDomain::DOMAIN_1);
                assert_eq!(is_domain_2_sym(sym), dom == ChannelDomain::DOMAIN_2);
                assert_eq!(is_domain_3_sym(sym), dom == ChannelDomain::DOMAIN_3);
                for other in ChannelDomain::ALL {
                    if other != dom {
                        assert!(!is_domain_sym(other, sym));
                        assert!(!matches_channel_sym(channel_sym(other, k7), sym));
                        assert!(!matches_channel_sym(channel_any_sym(other), sym));
                    }
                }
            }

            assert!(matches_channel_sym(s7, s7));
            assert!(matches_channel_sym(s7, s_any));
            assert!(matches_channel_sym(s_any, s7));
            assert!(matches_channel_sym(s_any, s_any));
            assert!(!matches_channel_sym(s0, s7));
        }

        // Sparse field sentinels `0xFFFF_FFFC..=0xFFFF_FFFF` and `DYN_GLOBAL_ANY_SYM` (`0xDFFF_FFFF`)
        // must never be misclassified as storage channel symbols.
        for sentinel in [
            0xDFFF_FFFFu32,
            0xFFFF_FFFC,
            0xFFFF_FFFD,
            0xFFFF_FFFE,
            0xFFFF_FFFF,
        ] {
            let sym = Sym::new(sentinel);
            assert!(!is_storage_channel_sym(sym));
            assert_eq!(channel_domain_of_sym(sym), None);
            assert!(!is_domain_0_sym(sym));
            assert!(!is_domain_1_sym(sym));
            assert!(!is_domain_2_sym(sym));
            assert!(!is_domain_3_sym(sym));
            for dom in ChannelDomain::ALL {
                assert!(!is_domain_sym(dom, sym));
                assert!(!matches_channel_sym(channel_any_sym(dom), sym));
                assert!(!matches_channel_sym(sym, channel_any_sym(dom)));
            }
        }
    }

    #[test]
    fn reactive_taint_index_merge_preserves_all_16_domains_deterministically() {
        let mut a = ReactiveTaintIndex::default();
        let mut b = ReactiveTaintIndex::default();
        let d4 = ChannelDomain::new(4).expect("domain 4");
        let d15 = ChannelDomain::new(15).expect("domain 15");

        a.set_dynamic_writer(d4);
        a.push_dynamic_reader(d4, FuncId::new(9));
        a.insert_scoped_handle_new(d4, InstId::new(10));
        a.channel_value_operands.push(ChannelValueWrite::new(
            channel_sym(d4, Sym::new(1)),
            InstId::new(11),
            ValueId::new(2),
        ));

        a.foreach_update_calls.insert(
            InstId::new(12),
            ForEachUpdateInfo {
                arr: ValueId::new(1),
                gen_funcs: vec![FuncId::new(2)],
                wrap_field: Some(Sym::new(9)),
            },
        );

        b.set_dynamic_writer(d15);
        b.push_dynamic_reader(d4, FuncId::new(3));
        b.push_dynamic_reader(d15, FuncId::new(7));
        b.insert_scoped_handle_new(d15, InstId::new(20));
        b.channel_value_operands.push(ChannelValueWrite::new(
            channel_any_sym(d15),
            InstId::new(21),
            ValueId::new(5),
        ));
        b.foreach_update_calls.insert(
            InstId::new(12),
            ForEachUpdateInfo {
                arr: ValueId::new(1),
                gen_funcs: vec![FuncId::new(4)],
                wrap_field: Some(Sym::new(9)),
            },
        );

        a.merge(b);
        let merged_fe = a
            .foreach_update_at(InstId::new(12))
            .expect("merged foreach_update_calls entry");
        assert_eq!(merged_fe.gen_funcs, &[FuncId::new(2), FuncId::new(4)]);
        assert_eq!(merged_fe.wrap_field, Some(Sym::new(9)));
        assert!(a.has_dynamic_writer(d4));
        assert!(a.has_dynamic_writer(d15));
        assert_eq!(
            a.dynamic_reader_funcs(d4),
            &[FuncId::new(3), FuncId::new(9)]
        );
        assert_eq!(a.dynamic_reader_funcs(d15), &[FuncId::new(7)]);
        assert!(a.is_scoped_handle_new_call(InstId::new(10)));
        assert!(a.is_scoped_handle_new_call(InstId::new(20)));
        assert!(!a.is_scoped_handle_new_call(InstId::new(15)));
        assert_eq!(a.channel_value_operands.len(), 2);
        assert!(
            a.channel_writes_by_sym
                .contains_key(&channel_sym(d4, Sym::new(1)))
        );
        assert!(a.channel_writes_by_sym.contains_key(&channel_any_sym(d15)));

        // Finalizing call bits populates O(1) `scoped_handle_new_call_bits` and survives
        // `shrink_for_path_replay` (which drops `domain_handle_new_calls`).
        a.rebuild_call_bits(32);
        assert!(a.call_bits_finalized);
        a.shrink_for_path_replay();
        assert!(a.is_scoped_handle_new_call(InstId::new(10)));
        assert!(a.is_scoped_handle_new_call(InstId::new(20)));
        assert!(!a.is_scoped_handle_new_call(InstId::new(15)));
        assert!(!a.is_scoped_handle_new_call(InstId::new(99)));

        // Empty finalized bitsets return `false` in O(1) as well.
        let mut empty_idx = ReactiveTaintIndex::default();
        empty_idx.rebuild_call_bits(16);
        assert!(empty_idx.call_bits_finalized);
        assert!(!empty_idx.is_scoped_handle_new_call(InstId::new(0)));
    }

    #[test]
    fn scoped_param_sym_namespace_is_disjoint_and_exact_match_only() {
        assert_eq!(SCOPED_PARAM_SYM_TAG, 0x8000_0000);
        let p0 = scoped_param_sym(0);
        let p1 = scoped_param_sym(1);
        let p_clamped = scoped_param_sym(u32::MAX);
        assert_eq!(p0.raw(), 0x8000_0000);
        assert_eq!(p1.raw(), 0x8000_0001);
        assert_eq!(p_clamped.raw(), 0x9FFF_FFFE);

        for ps in [p0, p1, p_clamped] {
            assert!(is_scoped_param_sym(ps));
            assert!(!is_context_sym(ps));
            assert!(!is_storage_channel_sym(ps));
            assert_eq!(channel_domain_of_sym(ps), None);
            assert!(matches_channel_sym(ps, ps));
            assert!(!matches_channel_sym(CONTEXT_ANY_SYM, ps));
            assert!(!matches_channel_sym(ps, CONTEXT_ANY_SYM));
            assert!(!matches_channel_sym(context_sym(Sym::new(0)), ps));
            assert!(!matches_channel_sym(ps, context_sym(Sym::new(0))));
            for dom in ChannelDomain::ALL {
                assert!(!is_domain_sym(dom, ps));
                assert!(!matches_channel_sym(channel_any_sym(dom), ps));
                assert!(!matches_channel_sym(ps, channel_any_sym(dom)));
            }
        }
        assert!(!matches_channel_sym(p0, p1));
        assert!(!matches_channel_sym(p1, p0));
        assert!(!is_scoped_param_sym(Sym::new(0)));
        assert!(!is_scoped_param_sym(context_sym(Sym::new(0))));
        assert!(!is_scoped_param_sym(CONTEXT_ANY_SYM));
        assert!(!is_scoped_param_sym(Sym::new(0xDFFF_FFFF)));
        for dom in ChannelDomain::ALL {
            assert!(!is_scoped_param_sym(channel_sym(dom, Sym::new(0))));
            assert!(!is_scoped_param_sym(channel_any_sym(dom)));
        }

        let mut idx = ReactiveTaintIndex {
            channel_global_readers: vec![
                (p0, FuncId::new(10)),
                (p1, FuncId::new(11)),
                (context_sym(Sym::new(2)), FuncId::new(12)),
                (CONTEXT_ANY_SYM, FuncId::new(13)),
            ],
            ..ReactiveTaintIndex::default()
        };
        idx.rebuild_derived_channel_tables();
        assert_eq!(idx.exact_readers_of_channel(p0), &[FuncId::new(10)]);
        assert_eq!(idx.exact_readers_of_channel(p1), &[FuncId::new(11)]);
        let collect_readers = |csym: Sym| -> Vec<FuncId> {
            let mut out = Vec::new();
            idx.for_each_reader_of_channel(csym, |fid| out.push(fid));
            out
        };
        assert_eq!(
            collect_readers(context_sym(Sym::new(2))),
            vec![FuncId::new(12), FuncId::new(13)]
        );
        assert_eq!(
            collect_readers(CONTEXT_ANY_SYM),
            vec![FuncId::new(12), FuncId::new(13)]
        );
    }

    #[test]
    fn reactive_taint_index_merge_guards_foreach_update_wrap_field() {
        let mut a = ReactiveTaintIndex::default();
        let mut b = ReactiveTaintIndex::default();

        // Case 1: `existing.wrap_field == None` vs `info.wrap_field == Some(9)` -> must NOT merge.
        a.foreach_update_calls.insert(
            InstId::new(1),
            ForEachUpdateInfo {
                arr: ValueId::new(10),
                gen_funcs: vec![FuncId::new(2)],
                wrap_field: None,
            },
        );
        b.foreach_update_calls.insert(
            InstId::new(1),
            ForEachUpdateInfo {
                arr: ValueId::new(10),
                gen_funcs: vec![FuncId::new(4)],
                wrap_field: Some(Sym::new(9)),
            },
        );

        // Case 2: `Some(8)` vs `Some(9)` -> must NOT merge.
        a.foreach_update_calls.insert(
            InstId::new(2),
            ForEachUpdateInfo {
                arr: ValueId::new(11),
                gen_funcs: vec![FuncId::new(5)],
                wrap_field: Some(Sym::new(8)),
            },
        );
        b.foreach_update_calls.insert(
            InstId::new(2),
            ForEachUpdateInfo {
                arr: ValueId::new(11),
                gen_funcs: vec![FuncId::new(6)],
                wrap_field: Some(Sym::new(9)),
            },
        );

        // Case 3: `existing.gen_funcs.is_empty()` -> adopts `info.gen_funcs` and `info.wrap_field`.
        a.foreach_update_calls.insert(
            InstId::new(3),
            ForEachUpdateInfo {
                arr: ValueId::new(12),
                gen_funcs: Vec::new(),
                wrap_field: None,
            },
        );
        b.foreach_update_calls.insert(
            InstId::new(3),
            ForEachUpdateInfo {
                arr: ValueId::new(12),
                gen_funcs: vec![FuncId::new(7)],
                wrap_field: Some(Sym::new(9)),
            },
        );

        // Case 4: matching `wrap_field` -> merges `gen_funcs`.
        a.foreach_update_calls.insert(
            InstId::new(4),
            ForEachUpdateInfo {
                arr: ValueId::new(13),
                gen_funcs: vec![FuncId::new(8)],
                wrap_field: None,
            },
        );
        b.foreach_update_calls.insert(
            InstId::new(4),
            ForEachUpdateInfo {
                arr: ValueId::new(13),
                gen_funcs: vec![FuncId::new(9)],
                wrap_field: None,
            },
        );

        a.merge(b);

        let fe1 = a.foreach_update_at(InstId::new(1)).expect("fe1");
        assert_eq!(fe1.gen_funcs, &[FuncId::new(2)]);
        assert_eq!(fe1.wrap_field, None);

        let fe2 = a.foreach_update_at(InstId::new(2)).expect("fe2");
        assert_eq!(fe2.gen_funcs, &[FuncId::new(5)]);
        assert_eq!(fe2.wrap_field, Some(Sym::new(8)));

        let fe3 = a.foreach_update_at(InstId::new(3)).expect("fe3");
        assert_eq!(fe3.gen_funcs, &[FuncId::new(7)]);
        assert_eq!(fe3.wrap_field, Some(Sym::new(9)));

        let fe4 = a.foreach_update_at(InstId::new(4)).expect("fe4");
        assert_eq!(fe4.gen_funcs, &[FuncId::new(8), FuncId::new(9)]);
        assert_eq!(fe4.wrap_field, None);
    }

    #[test]
    fn empty_and_void_channel_handles_take_o1_fast_path() {
        use erek_ir::ValueDef;
        use erek_ir::function::{Block, FunctionData, Inst, Value};
        use erek_ir::id::BlockId;
        use erek_ir::module::{
            ClassData, ClassRole, EsModule, FunctionKind, ModuleRecord, ModuleRecordKind,
        };
        use erek_ir::ty::Ty;

        let mut m = Module::new();
        let d_rec = m.sym.intern("Lpkg/FastPath;");
        let cid = ClassId::new(0);
        let mut cls = ClassData::new(d_rec, d_rec);
        cls.role = ClassRole::ModuleRecord;
        m.classes.push(cls);
        m.add_module_record(ModuleRecord {
            name: d_rec,
            owner_class: Some(cid),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule::default()),
        });

        let fn_sym = m.sym.intern("worker");
        let fid = FuncId::new(0);
        let mut fd = FunctionData::new(cid, fn_sym, FunctionKind::Function);
        let bid = BlockId::new(0);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        let p0 = ValueId::new(0);
        m.values.push(Value {
            def: ValueDef::Param(0),
            ty: Ty::Any,
        });
        fd.params.push(p0);
        m.functions.push(fd);
        m.classes[0].methods.push(fid);

        let prop_sym = m.sym.intern("handleSlot");
        let store_iid = InstId::new(0);
        m.insts.push(Inst {
            op: Op::StoreProp {
                object: p0,
                name: prop_sym,
                value: p0,
            },
            result: None,
            block: bid,
            loc: None,
        });
        let ret_iid = InstId::new(1);
        m.insts.push(Inst {
            op: Op::Return { value: None },
            result: None,
            block: bid,
            loc: None,
        });
        m.blocks[0].insts.extend([store_iid, ret_iid]);

        let links = ModuleLinkTable::build(&m);
        let static_lex = StaticLexEnvIndex::build(&m, &links);

        // 1. Empty `channel_handles` (`sorted_hs.is_empty()`) exits immediately in O(1).
        let mut empty_idx = ReactiveTaintIndex::default();
        let (vh0, hps0) = empty_idx.propagate_channel_handle_vals(&m, &links, &static_lex);
        assert!(vh0.is_empty());
        assert!(hps0.is_empty());

        // 2. Non-empty `channel_handles` whose site has no SSA result (`val_handles.is_empty()`)
        //    also exits immediately in O(1).
        let mut void_idx = ReactiveTaintIndex::default();
        void_idx.channel_handles.insert(
            store_iid,
            ChannelHandleInfo {
                channel_sym: channel_sym(ChannelDomain::DOMAIN_0, prop_sym),
                is_two_way: true,
            },
        );
        let (vh1, hps1) = void_idx.propagate_channel_handle_vals(&m, &links, &static_lex);
        assert!(vh1.is_empty());
        assert!(hps1.is_empty());
    }

    #[test]
    fn sparse_worklist_propagates_eight_hop_handle_chain_across_mov_phi_lex_esm_and_bridged_props()
    {
        use erek_ir::ValueDef;
        use erek_ir::consts::Const;
        use erek_ir::function::{Block, Edge, EdgeKind, FunctionData, Inst, Value};
        use erek_ir::id::BlockId;
        use erek_ir::module::{
            ClassData, ClassRole, EsModule, ExportDecl, FunctionKind, ImportDecl, ModuleRecord,
            ModuleRecordKind, ModuleRequest,
        };
        use erek_ir::op::{DefineClassData, EnvBase, ModuleVarKind, OwnStoreKind, PhiInput};
        use erek_ir::ty::Ty;

        let mut m = Module::new();
        let sym_exported = m.sym.intern("sharedChannelHandle");
        let sym_prod_req = m.sym.intern("./Producer");

        // Record 0: `LProducer;` exports `sharedChannelHandle` at module slot 0.
        let prod_desc = m.sym.intern("LProducer;");
        let prod_cid = ClassId::new(0);
        let mut prod_cls = ClassData::new(prod_desc, prod_desc);
        prod_cls.role = ClassRole::ModuleRecord;
        m.classes.push(prod_cls);
        m.add_module_record(ModuleRecord {
            name: prod_desc,
            owner_class: Some(prod_cid),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: Vec::new(),
                exports: vec![ExportDecl::Local {
                    export_name: sym_exported,
                    local_name: sym_exported,
                }],
                module_requests: Vec::new(),
            }),
        });

        // Record 1: `LConsumer;` imports `sharedChannelHandle` from `./Producer`.
        let cons_desc = m.sym.intern("LConsumer;");
        let cons_cid = ClassId::new(1);
        let mut cons_cls = ClassData::new(cons_desc, cons_desc);
        cons_cls.role = ClassRole::ModuleRecord;
        m.classes.push(cons_cls);
        m.add_module_record(ModuleRecord {
            name: cons_desc,
            owner_class: Some(cons_cid),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: vec![ImportDecl::Regular {
                    local_name: sym_exported,
                    import_name: sym_exported,
                    module_request: sym_prod_req,
                }],
                exports: Vec::new(),
                module_requests: vec![ModuleRequest {
                    specifier: sym_prod_req,
                    lazy: false,
                }],
            }),
        });

        let add_fn = |m: &mut Module, cid: ClassId, name: &str, params: u16| -> (FuncId, BlockId) {
            let sym = m.sym.intern(name);
            let fid = FuncId::new(m.functions.len() as u32);
            let mut fd = FunctionData::new(cid, sym, FunctionKind::Function);
            for i in 0..params {
                let pv = ValueId::new(m.values.len() as u32);
                m.values.push(Value {
                    def: ValueDef::Param(i),
                    ty: Ty::Any,
                });
                fd.params.push(pv);
            }
            let bid = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            fd.blocks.push(bid);
            m.functions.push(fd);
            m.classes[cid.index()].methods.push(fid);
            (fid, bid)
        };
        let emit_val = |m: &mut Module, b: BlockId, op: Op| -> (InstId, ValueId) {
            let iid = InstId::new(m.insts.len() as u32);
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty: Ty::Any,
            });
            m.insts.push(Inst {
                op,
                result: Some(vid),
                block: b,
                loc: None,
            });
            m.blocks[b.index()].insts.push(iid);
            (iid, vid)
        };
        let emit_void = |m: &mut Module, b: BlockId, op: Op| -> InstId {
            let iid = InstId::new(m.insts.len() as u32);
            m.insts.push(Inst {
                op,
                result: None,
                block: b,
                loc: None,
            });
            m.blocks[b.index()].insts.push(iid);
            iid
        };

        // Producer functions: `prod_entry` creates handle -> Mov (hop 1) -> Phi (hop 2) ->
        // PutLexVar (hop 3), and nested `prod_export_cb` reads GetLexVar (hop 4) ->
        // StoreModuleVar (hop 5).
        let (f_prod, b_prod_entry) = add_fn(&mut m, prod_cid, "prodEntry", 3);
        let b_prod_then = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let b_prod_join = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.functions[f_prod.index()]
            .blocks
            .extend([b_prod_then, b_prod_join]);
        m.blocks[b_prod_then.index()].preds.push(Edge {
            from: b_prod_entry,
            kind: EdgeKind::Normal,
        });
        m.blocks[b_prod_join.index()].preds.extend([
            Edge {
                from: b_prod_entry,
                kind: EdgeKind::Normal,
            },
            Edge {
                from: b_prod_then,
                kind: EdgeKind::Normal,
            },
        ]);

        let (f_prod_cb, b_prod_cb) = add_fn(&mut m, prod_cid, "prodExportCb", 3);

        let factory_sym = m.sym.intern("makeHandle");
        let (_, v_factory) = emit_val(
            &mut m,
            b_prod_entry,
            Op::TryGetGlobal {
                name: factory_sym,
                default: None,
            },
        );
        let (handle_site, v0) = emit_val(
            &mut m,
            b_prod_entry,
            Op::Call {
                callee: v_factory,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        let (_, v1_mov) = emit_val(&mut m, b_prod_entry, Op::Mov { src: v0 });
        let _ = emit_void(
            &mut m,
            b_prod_entry,
            Op::NewLexEnv {
                num_vars: 1,
                parent: EnvBase::Current,
                kind: LexEnvKind::Plain,
            },
        );
        let cond_p = m.functions[f_prod.index()].params[2];
        let _ = emit_void(
            &mut m,
            b_prod_entry,
            Op::CondBranch {
                cond: cond_p,
                true_dest: b_prod_then,
                false_dest: b_prod_join,
            },
        );

        let c_null = m.consts.intern(Const::Null);
        let (_, v_alt) = emit_val(&mut m, b_prod_then, Op::LoadConst(c_null));
        let _ = emit_void(&mut m, b_prod_then, Op::Branch { dest: b_prod_join });

        let (_, v2_phi) = emit_val(
            &mut m,
            b_prod_join,
            Op::Phi {
                entries: vec![
                    PhiInput::normal(b_prod_entry, v1_mov),
                    PhiInput::normal(b_prod_then, v_alt),
                ],
            },
        );
        let _ = emit_void(
            &mut m,
            b_prod_join,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: v2_phi,
                kind: LexEnvKind::Plain,
            },
        );
        let (_, v_cb) = emit_val(
            &mut m,
            b_prod_join,
            Op::DefineFunc {
                body: f_prod_cb,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let _ = emit_void(
            &mut m,
            b_prod_join,
            Op::Call {
                callee: v_cb,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        let _ = emit_void(&mut m, b_prod_join, Op::Return { value: None });

        let (_, v3_lex) = emit_val(
            &mut m,
            b_prod_cb,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let _ = emit_void(
            &mut m,
            b_prod_cb,
            Op::StoreModuleVar {
                index: 0,
                value: v3_lex,
            },
        );
        let _ = emit_void(&mut m, b_prod_cb, Op::Return { value: None });

        // Consumer functions inside a `DefineClass` with bridged accessor peers:
        // cross-record LoadModuleVar (hop 6) -> StoreProp(backingProp) (hop 7) ->
        // bridged LoadProp(publicProp) (hop 8) -> Mov (hop 9) -> StoreOwnPropName(boxField) ->
        // LoadProp(boxField) (hop 10).
        let (_f_cons_init, b_cons_init) = add_fn(&mut m, cons_cid, "consInit", 3);
        let (f_cls_ctor, b_cls_ctor) = add_fn(&mut m, cons_cid, "WidgetCtor", 3);
        let (f_cls_read, b_cls_read) = add_fn(&mut m, cons_cid, "WidgetRead", 3);

        let prop_backing = m.sym.intern("__cellHandle");
        let prop_public = m.sym.intern("cellHandle");
        let prop_box = m.sym.intern("boxHandle");
        let mname_read = m.sym.intern("readHandle");
        let c_mname = m.consts.intern(Const::String(mname_read));
        let c_mref = m.consts.push(Const::method_ref(f_cls_read));
        let c_one = m.consts.intern(Const::Int32(1));
        let members_lit = m
            .consts
            .push(Const::ArrayLiteral(vec![c_mname, c_mref, c_one]));

        let (cls_def_iid, _) = emit_val(
            &mut m,
            b_cons_init,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_cls_ctor,
                heritage: None,
                members: members_lit,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );
        let _ = emit_void(&mut m, b_cons_init, Op::Return { value: None });

        let ctor_this = m.functions[f_cls_ctor.index()].params[2];
        let (_, v4_imp) = emit_val(
            &mut m,
            b_cls_ctor,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::External,
            },
        );
        let store_backing_iid = emit_void(
            &mut m,
            b_cls_ctor,
            Op::StoreProp {
                object: ctor_this,
                name: prop_backing,
                value: v4_imp,
            },
        );
        let _ = emit_void(
            &mut m,
            b_cls_ctor,
            Op::Return {
                value: Some(ctor_this),
            },
        );

        let read_this = m.functions[f_cls_read.index()].params[2];
        let (_, v5_bridged_load) = emit_val(
            &mut m,
            b_cls_read,
            Op::LoadProp {
                object: read_this,
                name: prop_public,
            },
        );
        let (_, v6_mov) = emit_val(
            &mut m,
            b_cls_read,
            Op::Mov {
                src: v5_bridged_load,
            },
        );
        let empty_shape = m.consts.push(Const::ObjectLiteral(Vec::new()));
        let (_, v_box) = emit_val(&mut m, b_cls_read, Op::AllocObject { shape: empty_shape });
        let store_box_iid = emit_void(
            &mut m,
            b_cls_read,
            Op::StoreOwnPropName {
                object: v_box,
                name: prop_box,
                value: v6_mov,
                kind: OwnStoreKind::OwnProp,
            },
        );
        let (_, v7_final) = emit_val(
            &mut m,
            b_cls_read,
            Op::LoadProp {
                object: v_box,
                name: prop_box,
            },
        );
        let _ = emit_void(
            &mut m,
            b_cls_read,
            Op::Return {
                value: Some(v7_final),
            },
        );

        let links = ModuleLinkTable::build(&m);
        let static_lex = StaticLexEnvIndex::build(&m, &links);
        let rm = ReactiveModelIndex::default();

        let mut idx = ReactiveTaintIndex::from_reactive_model_bridges(&m, &rm);
        assert_eq!(idx.func_class_site(f_cls_ctor), Some(cls_def_iid));
        assert_eq!(idx.func_class_site(f_cls_read), Some(cls_def_iid));
        idx.bridged_peers.insert(prop_backing, vec![prop_public]);
        idx.bridged_peers.insert(prop_public, vec![prop_backing]);

        let chan_key = m.sym.intern("sessionToken");
        idx.channel_handles.insert(
            handle_site,
            ChannelHandleInfo {
                channel_sym: channel_sym(ChannelDomain::DOMAIN_0, chan_key),
                is_two_way: true,
            },
        );

        let (val_handles, handle_prop_stores) =
            idx.propagate_channel_handle_vals(&m, &links, &static_lex);

        for expected_v in [
            v0,
            v1_mov,
            v2_phi,
            v3_lex,
            v4_imp,
            v5_bridged_load,
            v6_mov,
            v7_final,
        ] {
            assert_eq!(
                val_handles.get(&expected_v).map(Vec::as_slice),
                Some(&[handle_site][..]),
                "handle must propagate across all >6 hops to {expected_v:?}"
            );
        }
        assert!(!val_handles.contains_key(&v_alt));
        assert_eq!(
            handle_prop_stores,
            vec![
                HandlePropStore::new(store_backing_iid, ctor_this, vec![handle_site]),
                HandlePropStore::new(store_box_iid, v_box, vec![handle_site]),
            ]
        );
    }

    #[test]
    fn seventeen_handles_saturate_to_singleton_sentinel_and_orphan_mov_peel_seeds_cleanly() {
        use erek_ir::ValueDef;
        use erek_ir::consts::Const;
        use erek_ir::function::{Block, FunctionData, Inst, Value};
        use erek_ir::id::BlockId;
        use erek_ir::module::{
            ClassData, ClassRole, EsModule, FunctionKind, ModuleRecord, ModuleRecordKind,
        };
        use erek_ir::op::ModuleVarKind;
        use erek_ir::ty::Ty;

        let mut m = Module::new();
        let d_rec = m.sym.intern("LSaturatedHandles;");
        let cid = ClassId::new(0);
        let mut cls = ClassData::new(d_rec, d_rec);
        cls.role = ClassRole::ModuleRecord;
        m.classes.push(cls);
        m.add_module_record(ModuleRecord {
            name: d_rec,
            owner_class: Some(cid),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule::default()),
        });

        let sym_fn = m.sym.intern("run");
        let fid = FuncId::new(0);
        let mut fd = FunctionData::new(cid, sym_fn, FunctionKind::Function);
        for i in 0..3u16 {
            let pv = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(i),
                ty: Ty::Any,
            });
            fd.params.push(pv);
        }
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        // Unattached block holding a `Mov` to test `peel_movs` seeding when the `Mov` block
        // itself is bypassed during function block iteration.
        let orphan_bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.functions.push(fd);
        m.classes[0].methods.push(fid);

        let emit_val = |m: &mut Module, b: BlockId, op: Op| -> (InstId, ValueId) {
            let iid = InstId::new(m.insts.len() as u32);
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty: Ty::Any,
            });
            m.insts.push(Inst {
                op,
                result: Some(vid),
                block: b,
                loc: None,
            });
            m.blocks[b.index()].insts.push(iid);
            (iid, vid)
        };
        let emit_void = |m: &mut Module, b: BlockId, op: Op| -> InstId {
            let iid = InstId::new(m.insts.len() as u32);
            m.insts.push(Inst {
                op,
                result: None,
                block: b,
                loc: None,
            });
            m.blocks[b.index()].insts.push(iid);
            iid
        };

        let s_mk = m.sym.intern("openHandle");
        let (_, v_cal) = emit_val(
            &mut m,
            bid,
            Op::TryGetGlobal {
                name: s_mk,
                default: None,
            },
        );

        // Handle #1 ("secret") routed through an orphan-block `Mov` -> `StoreModuleVar(1)`
        // AND a live-block `Mov` -> `StoreModuleVar(0)`.
        let (secret_hs, v_secret) = emit_val(
            &mut m,
            bid,
            Op::Call {
                callee: v_cal,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        let (_, v_orphan_mov) = emit_val(&mut m, orphan_bid, Op::Mov { src: v_secret });
        let _ = emit_void(
            &mut m,
            bid,
            Op::StoreModuleVar {
                index: 1,
                value: v_orphan_mov,
            },
        );
        let (_, v_loaded_orphan) = emit_val(
            &mut m,
            bid,
            Op::LoadModuleVar {
                index: 1,
                kind: ModuleVarKind::Local,
            },
        );

        let (_, v_live_mov) = emit_val(&mut m, bid, Op::Mov { src: v_secret });

        // Handles #2..=#17 stored directly into `StoreModuleVar(0)` ahead of `v_live_mov`'s store.
        let mut idx = ReactiveTaintIndex::default();
        let s_secret = m.sym.intern("secret");
        idx.channel_handles.insert(
            secret_hs,
            ChannelHandleInfo {
                channel_sym: channel_sym(ChannelDomain::DOMAIN_0, s_secret),
                is_two_way: true,
            },
        );
        for k in 2..=17u32 {
            let (hs, vh) = emit_val(
                &mut m,
                bid,
                Op::Call {
                    callee: v_cal,
                    this: None,
                    args: Vec::new(),
                    kind: CallKind::Direct,
                },
            );
            let _ = emit_void(
                &mut m,
                bid,
                Op::StoreModuleVar {
                    index: 0,
                    value: vh,
                },
            );
            let ks = m.sym.intern(&format!("decoy_{k}"));
            idx.channel_handles.insert(
                hs,
                ChannelHandleInfo {
                    channel_sym: channel_sym(ChannelDomain::DOMAIN_0, ks),
                    is_two_way: true,
                },
            );
        }
        // Now store the 17th (`v_live_mov`) into slot 0.
        let _ = emit_void(
            &mut m,
            bid,
            Op::StoreModuleVar {
                index: 0,
                value: v_live_mov,
            },
        );
        let (_, v_merged) = emit_val(
            &mut m,
            bid,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::Local,
            },
        );
        let empty_shape = m.consts.push(Const::ObjectLiteral(Vec::new()));
        let (_, v_holder) = emit_val(&mut m, bid, Op::AllocObject { shape: empty_shape });
        let s_hprop = m.sym.intern("hProp");
        let store_iid = emit_void(
            &mut m,
            bid,
            Op::StoreProp {
                object: v_holder,
                name: s_hprop,
                value: v_merged,
            },
        );
        let (_, v_prop_read) = emit_val(
            &mut m,
            bid,
            Op::LoadProp {
                object: v_holder,
                name: s_hprop,
            },
        );
        let _ = emit_void(&mut m, bid, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let static_lex = StaticLexEnvIndex::build(&m, &links);
        let (val_handles, handle_prop_stores) =
            idx.propagate_channel_handle_vals(&m, &links, &static_lex);

        // Orphan-block `Mov` still seeds `StoreModuleVar(1)` via `peel_movs`.
        assert_eq!(
            val_handles.get(&v_loaded_orphan).map(Vec::as_slice),
            Some(&[secret_hs][..])
        );
        // 17-handle carrier saturates monotonically to `[SATURATED_CHANNEL_HANDLE]` (1 element).
        assert_eq!(
            val_handles.get(&v_merged).map(Vec::as_slice),
            Some(&[SATURATED_CHANNEL_HANDLE][..])
        );
        assert_eq!(
            val_handles.get(&v_prop_read).map(Vec::as_slice),
            Some(&[SATURATED_CHANNEL_HANDLE][..])
        );
        assert_eq!(
            handle_prop_stores,
            vec![HandlePropStore::new(
                store_iid,
                v_holder,
                vec![SATURATED_CHANNEL_HANDLE],
            )]
        );
    }

    #[test]
    fn propagate_channel_handle_vals_two_thousand_forty_eight_chained_movs_linear() {
        use erek_ir::ValueDef;
        use erek_ir::function::{Block, FunctionData, Inst, Value};
        use erek_ir::id::BlockId;
        use erek_ir::module::{
            ClassData, ClassRole, EsModule, FunctionKind, ModuleRecord, ModuleRecordKind,
        };
        use erek_ir::ty::Ty;

        const CHAIN_LEN: usize = 2_048;

        let mut m = Module::new();
        let rec_name = m.sym.intern("Lmov_chain_2048;");
        let cid = ClassId::new(0);
        let mut cls = ClassData::new(rec_name, rec_name);
        cls.role = ClassRole::ModuleRecord;
        m.classes.push(cls);
        m.add_module_record(ModuleRecord {
            name: rec_name,
            owner_class: Some(cid),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule::default()),
        });

        let sym_fn = m.sym.intern("chain2048");
        let fid = FuncId::new(0);
        let mut fd = FunctionData::new(cid, sym_fn, FunctionKind::Function);
        let bid = BlockId::new(0);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[0].methods.push(fid);

        let emit_val = |m: &mut Module, b: BlockId, op: Op| -> (InstId, ValueId) {
            let iid = InstId::new(m.insts.len() as u32);
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty: Ty::Any,
            });
            m.insts.push(Inst {
                op,
                result: Some(vid),
                block: b,
                loc: None,
            });
            m.blocks[b.index()].insts.push(iid);
            (iid, vid)
        };
        let emit_void = |m: &mut Module, b: BlockId, op: Op| -> InstId {
            let iid = InstId::new(m.insts.len() as u32);
            m.insts.push(Inst {
                op,
                result: None,
                block: b,
                loc: None,
            });
            m.blocks[b.index()].insts.push(iid);
            iid
        };

        let cal_sym = m.sym.intern("mkHandle");
        let (_, v_cal) = emit_val(
            &mut m,
            bid,
            Op::TryGetGlobal {
                name: cal_sym,
                default: None,
            },
        );
        let (handle_hs, v_root) = emit_val(
            &mut m,
            bid,
            Op::Call {
                callee: v_cal,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        let mut cur = v_root;
        let mut chain_vals = Vec::with_capacity(CHAIN_LEN);
        for _ in 0..CHAIN_LEN {
            let (_, v_next) = emit_val(&mut m, bid, Op::Mov { src: cur });
            chain_vals.push(v_next);
            cur = v_next;
        }
        let s_get = m.sym.intern("getHelper");
        let (_, v_get_fn) = emit_val(
            &mut m,
            bid,
            Op::TryGetGlobal {
                name: s_get,
                default: None,
            },
        );
        let (get_iid, v_got) = emit_val(
            &mut m,
            bid,
            Op::Call {
                callee: v_get_fn,
                this: Some(cur),
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        let _ = emit_void(&mut m, bid, Op::Return { value: Some(v_got) });

        let links = ModuleLinkTable::build(&m);
        let static_lex = StaticLexEnvIndex::build(&m, &links);
        let s_key = m.sym.intern("chainKey");
        let csym = channel_sym(ChannelDomain::DOMAIN_0, s_key);
        let mut idx = ReactiveTaintIndex::default();
        idx.channel_handles.insert(
            handle_hs,
            ChannelHandleInfo {
                channel_sym: csym,
                is_two_way: true,
            },
        );
        let (val_handles, _) = idx.propagate_channel_handle_vals(&m, &links, &static_lex);
        assert_eq!(
            val_handles.get(&cur).map(Vec::as_slice),
            Some(&[handle_hs][..])
        );
        assert_eq!(val_handles.len(), CHAIN_LEN + 1);
        assert!(!idx.is_uncertain_handle_carrier(v_root));
        assert!(!idx.is_uncertain_handle_carrier(cur));

        idx.wrapper_get_calls.insert(get_iid, v_root);
        idx.handle_get_calls.insert(get_iid, vec![handle_hs]);
        idx.rebuild_call_bits(m.insts.len());
        assert!(!idx.is_uncertain_handle_call(get_iid));
        assert!(idx.suppresses_native_identity(get_iid));
        assert!(idx.is_non_host_escaping_call(get_iid));

        let mut read_calls = HashMap::from([(handle_hs, csym)]);
        let mut init_args = HashMap::new();
        prune_pure_wrapper_channel_reads(
            &WrapperReadPruneCtx {
                module: &m,
                links: &links,
                func_class_sites: &idx.func_class_sites,
                readable_channel_props: &idx.readable_channel_props,
                wrapper_get_calls: &idx.wrapper_get_calls,
                wrapper_set_calls: &idx.wrapper_set_calls,
                handle_get_calls: &idx.handle_get_calls,
                handle_set_calls: &idx.handle_set_calls,
                bookkeeping_noop_calls: &idx.bookkeeping_noop_calls,
                context_provide_calls: &HashMap::new(),
                channel_handles: &idx.channel_handles,
                channel_write_calls: &idx.channel_write_calls,
            },
            &[WrapperCandidateSite::new(fid, handle_hs, Some(v_root))],
            &mut read_calls,
            &mut init_args,
        );
        assert!(
            !read_calls.contains_key(&handle_hs),
            "2,048-Mov pure handle chain must prune cleanly in linear time"
        );

        idx.uncertain_handle_carriers.insert(v_root);
        assert!(idx.is_uncertain_handle_call(get_iid));
        assert!(idx.is_modeled_reactive_call(get_iid));
        assert!(!idx.suppresses_native_identity(get_iid));
        assert!(!idx.is_non_host_escaping_call(get_iid));
    }

    #[test]
    fn uncertain_reactive_call_and_preseeded_handle_carrier_propagate_and_merge() {
        use erek_ir::ValueDef;
        use erek_ir::function::{Block, FunctionData, Inst, Value};
        use erek_ir::id::BlockId;
        use erek_ir::module::{
            ClassData, ClassRole, EsModule, FunctionKind, ModuleRecord, ModuleRecordKind,
        };
        use erek_ir::op::{EnvBase, ModuleVarKind};
        use erek_ir::ty::Ty;

        let mut m = Module::new();
        let rec_name = m.sym.intern("Luncertain_reactive_and_handle;");
        let cid = ClassId::new(0);
        let mut cls = ClassData::new(rec_name, rec_name);
        cls.role = ClassRole::ModuleRecord;
        m.classes.push(cls);
        m.add_module_record(ModuleRecord {
            name: rec_name,
            owner_class: Some(cid),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule::default()),
        });

        let add_fn = |m: &mut Module, name: &str| -> (FuncId, BlockId) {
            let fn_sym = m.sym.intern(name);
            let fid = FuncId::new(m.functions.len() as u32);
            let mut fd = FunctionData::new(cid, fn_sym, FunctionKind::Function);
            let bid = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            fd.blocks.push(bid);
            m.functions.push(fd);
            m.classes[cid.index()].methods.push(fid);
            (fid, bid)
        };
        let emit_val = |m: &mut Module, b: BlockId, op: Op| -> (InstId, ValueId) {
            let iid = InstId::new(m.insts.len() as u32);
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty: Ty::Any,
            });
            m.insts.push(Inst {
                op,
                result: Some(vid),
                block: b,
                loc: None,
            });
            m.blocks[b.index()].insts.push(iid);
            (iid, vid)
        };
        let emit_void = |m: &mut Module, b: BlockId, op: Op| -> InstId {
            let iid = InstId::new(m.insts.len() as u32);
            m.insts.push(Inst {
                op,
                result: None,
                block: b,
                loc: None,
            });
            m.blocks[b.index()].insts.push(iid);
            iid
        };

        let (_f_outer, b_outer) = add_fn(&mut m, "outer_fn");
        let (f_inner, b_inner) = add_fn(&mut m, "inner_fn");

        let _ = emit_val(
            &mut m,
            b_outer,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 3,
                kind: LexEnvKind::Plain,
            },
        );
        let s_store = m.sym.intern("SharedStore");
        let (_, v_store) = emit_val(
            &mut m,
            b_outer,
            Op::TryGetGlobal {
                name: s_store,
                default: None,
            },
        );
        let (direct_get_iid, _) = emit_val(
            &mut m,
            b_outer,
            Op::Call {
                callee: v_store,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        let (hs_call_unc, v_hs_call_unc) = emit_val(
            &mut m,
            b_outer,
            Op::Call {
                callee: v_store,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        let (hs_val_unc, v_hs_val_unc) = emit_val(
            &mut m,
            b_outer,
            Op::Call {
                callee: v_store,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        let (hs_clean, v_hs_clean) = emit_val(
            &mut m,
            b_outer,
            Op::Call {
                callee: v_store,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        let (_, v_mov_a) = emit_val(&mut m, b_outer, Op::Mov { src: v_hs_call_unc });
        let (_, v_mov_b) = emit_val(&mut m, b_outer, Op::Mov { src: v_hs_val_unc });
        let (_, v_mov_clean) = emit_val(&mut m, b_outer, Op::Mov { src: v_hs_clean });
        let _ = emit_void(
            &mut m,
            b_outer,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: v_mov_a,
                kind: LexEnvKind::Plain,
            },
        );
        let _ = emit_void(
            &mut m,
            b_outer,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                value: v_mov_b,
                kind: LexEnvKind::Plain,
            },
        );
        let _ = emit_void(
            &mut m,
            b_outer,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 2,
                value: v_mov_clean,
                kind: LexEnvKind::Plain,
            },
        );
        let _ = emit_void(
            &mut m,
            b_outer,
            Op::StoreModuleVar {
                index: 0,
                value: v_mov_b,
            },
        );
        let (_, v_closure) = emit_val(
            &mut m,
            b_outer,
            Op::DefineFunc {
                body: f_inner,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let _ = emit_void(
            &mut m,
            b_outer,
            Op::Call {
                callee: v_closure,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        let _ = emit_void(&mut m, b_outer, Op::Return { value: None });

        let (_, v_lex_a) = emit_val(
            &mut m,
            b_inner,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let (_, v_lex_b) = emit_val(
            &mut m,
            b_inner,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let (_, v_lex_clean) = emit_val(
            &mut m,
            b_inner,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 2,
                kind: LexEnvKind::Plain,
            },
        );
        let (_, v_mod_b) = emit_val(
            &mut m,
            b_inner,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::Local,
            },
        );
        let _ = emit_void(&mut m, b_inner, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let static_lex = StaticLexEnvIndex::build(&m, &links);
        let csym_a = channel_sym(ChannelDomain::DOMAIN_0, m.sym.intern("k_a"));
        let csym_b = channel_sym(ChannelDomain::DOMAIN_0, m.sym.intern("k_b"));
        let csym_c = channel_sym(ChannelDomain::DOMAIN_0, m.sym.intern("k_c"));

        let mut idx = ReactiveTaintIndex::default();
        idx.channel_read_calls.insert(direct_get_iid, csym_a);
        idx.mark_uncertain_reactive_call(direct_get_iid);

        let mut other = ReactiveTaintIndex::default();
        other.channel_handles.insert(
            hs_call_unc,
            ChannelHandleInfo {
                channel_sym: csym_a,
                is_two_way: true,
            },
        );
        other.mark_uncertain_reactive_call(hs_call_unc);
        other.channel_handles.insert(
            hs_val_unc,
            ChannelHandleInfo {
                channel_sym: csym_b,
                is_two_way: true,
            },
        );
        other.mark_uncertain_handle_carrier(v_hs_val_unc);
        other.channel_handles.insert(
            hs_clean,
            ChannelHandleInfo {
                channel_sym: csym_c,
                is_two_way: true,
            },
        );
        idx.merge(other);

        let (val_handles, _) = idx.propagate_channel_handle_vals(&m, &links, &static_lex);
        idx.rebuild_call_bits(m.insts.len());

        assert!(idx.is_modeled_reactive_call(direct_get_iid));
        assert!(!idx.suppresses_native_identity(direct_get_iid));
        assert!(!idx.is_non_host_escaping_call(direct_get_iid));

        for uv in [
            v_hs_call_unc,
            v_mov_a,
            v_lex_a,
            v_hs_val_unc,
            v_mov_b,
            v_lex_b,
            v_mod_b,
        ] {
            assert!(val_handles.contains_key(&uv));
            assert!(
                idx.is_uncertain_handle_carrier(uv),
                "expected {uv:?} to be marked as uncertain handle carrier"
            );
        }
        for cv in [v_hs_clean, v_mov_clean, v_lex_clean] {
            assert_eq!(
                val_handles.get(&cv).map(Vec::as_slice),
                Some(&[hs_clean][..])
            );
            assert!(
                !idx.is_uncertain_handle_carrier(cv),
                "confirmed handle carrier {cv:?} must remain definite"
            );
        }
    }
}
