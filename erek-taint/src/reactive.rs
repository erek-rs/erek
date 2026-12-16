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
    if is_scoped_param_sym(want) {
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
fn is_plausible_component_this_recv(module: &Module, recv: ValueId) -> bool {
    let pv = peel_movs(module, recv);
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
    let module = ctx.module;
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
                let v_root = peel_movs(module, v_wrap);
                let mut aliases: Vec<ValueId> = vec![v_wrap];
                let mut q_idx = 0usize;
                while q_idx < aliases.len() {
                    let cur = aliases[q_idx];
                    q_idx += 1;
                    if let Some(outs) = mov_outs.get(&cur) {
                        for &dst in outs {
                            if !aliases.contains(&dst) {
                                aliases.push(dst);
                            }
                        }
                    }
                }

                let is_wrap_val =
                    |v: ValueId| -> bool { aliases.contains(&v) || peel_movs(module, v) == v_root };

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
                            Op::Mov { src } => aliases.contains(src),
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
                                    && is_plausible_component_this_recv(module, *object)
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
    /// `ModuleVar`, and class properties so `.get()` / `.set(nv)` resolve cleanly.
    #[must_use]
    pub fn propagate_channel_handle_vals(
        &self,
        module: &Module,
        links: &ModuleLinkTable,
        static_lex_env: &StaticLexEnvIndex,
    ) -> (HashMap<ValueId, Vec<InstId>>, Vec<HandlePropStore>) {
        let mut val_handles: HashMap<ValueId, Vec<InstId>> = HashMap::new();
        if self.channel_handles.is_empty() {
            return (val_handles, Vec::new());
        }
        let mut sorted_hs: Vec<InstId> = self.channel_handles.keys().copied().collect();
        sorted_hs.sort_unstable();
        for hs in sorted_hs {
            if let Some(res) = module.inst(hs).and_then(|i| i.result) {
                val_handles.entry(res).or_default().push(hs);
            }
        }

        let push_uniq = |dst: &mut Vec<InstId>, s: InstId| -> bool {
            if dst.contains(&s) || dst.len() >= 16 {
                false
            } else {
                dst.push(s);
                true
            }
        };

        let mut lex_handles: HashMap<(u32, u16), Vec<InstId>> = HashMap::new();
        let mut mod_handles: HashMap<(ClassId, u32), Vec<InstId>> = HashMap::new();
        let mut prop_handles: HashMap<ScopedPropKey, Vec<InstId>> = HashMap::new();

        for _ in 0..4 {
            let mut changed = false;
            for (fi, fd) in module.functions.iter().enumerate() {
                if fd.blocks.is_empty() {
                    continue;
                }
                let fid = FuncId::new(fi as u32);
                let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
                let cls_site = self.func_class_sites.get(fi).copied().flatten();
                for &b in &fd.blocks {
                    let Some(bb) = module.block(b) else { continue };
                    for &iid in &bb.insts {
                        let Some(inst) = module.inst(iid) else {
                            continue;
                        };
                        match &inst.op {
                            Op::Mov { src } => {
                                if let Some(r) = inst.result
                                    && let Some(hs) = val_handles.get(src).cloned()
                                {
                                    let dst = val_handles.entry(r).or_default();
                                    for s in hs {
                                        changed |= push_uniq(dst, s);
                                    }
                                }
                            }
                            Op::Phi { entries } => {
                                if let Some(r) = inst.result {
                                    let mut acc = Vec::new();
                                    for entry in entries {
                                        if let Some(hs) = val_handles.get(&entry.value) {
                                            for &s in hs {
                                                let _ = push_uniq(&mut acc, s);
                                            }
                                        }
                                    }
                                    if !acc.is_empty() {
                                        let dst = val_handles.entry(r).or_default();
                                        for s in acc {
                                            changed |= push_uniq(dst, s);
                                        }
                                    }
                                }
                            }
                            Op::PutLexVar {
                                slot, value, kind, ..
                            } if *kind != LexEnvKind::Patch => {
                                let pv = peel_movs(module, *value);
                                if let Some(hs) = val_handles
                                    .get(value)
                                    .or_else(|| val_handles.get(&pv))
                                    .cloned()
                                {
                                    for &eid in static_lex_env.env_ids_at(iid) {
                                        let dst = lex_handles.entry((eid, *slot)).or_default();
                                        for s in &hs {
                                            changed |= push_uniq(dst, *s);
                                        }
                                    }
                                }
                            }
                            Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                                if let Some(r) = inst.result {
                                    for &eid in static_lex_env.env_ids_at(iid) {
                                        if let Some(hs) = lex_handles.get(&(eid, *slot)).cloned() {
                                            let dst = val_handles.entry(r).or_default();
                                            for s in hs {
                                                changed |= push_uniq(dst, s);
                                            }
                                        }
                                    }
                                }
                            }
                            Op::StoreModuleVar { index, value } => {
                                let pv = peel_movs(module, *value);
                                if let Some(hs) = val_handles
                                    .get(value)
                                    .or_else(|| val_handles.get(&pv))
                                    .cloned()
                                {
                                    let dst = mod_handles.entry((f_cid, *index)).or_default();
                                    for s in hs {
                                        changed |= push_uniq(dst, s);
                                    }
                                }
                            }
                            Op::LoadModuleVar { index, kind } => {
                                if let Some(r) = inst.result {
                                    if kind.is_local() {
                                        if let Some(hs) = mod_handles.get(&(f_cid, *index)).cloned()
                                        {
                                            let dst = val_handles.entry(r).or_default();
                                            for s in hs {
                                                changed |= push_uniq(dst, s);
                                            }
                                        }
                                    } else if let Some(ext) = links.external_load(f_cid, *index) {
                                        for sr in &ext.slots {
                                            if let Some(hs) =
                                                mod_handles.get(&(sr.class_id, sr.slot)).cloned()
                                            {
                                                let dst = val_handles.entry(r).or_default();
                                                for s in hs {
                                                    changed |= push_uniq(dst, s);
                                                }
                                            }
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
                            } => {
                                let pv = peel_movs(module, *value);
                                if let Some(hs) = val_handles
                                    .get(value)
                                    .or_else(|| val_handles.get(&pv))
                                    .cloned()
                                {
                                    let _ = object;
                                    let dst = prop_handles
                                        .entry(ScopedPropKey::new(f_cid, cls_site, *name))
                                        .or_default();
                                    for &s in &hs {
                                        changed |= push_uniq(dst, s);
                                    }
                                    if let Some(peers) = self.bridged_peers.get(name) {
                                        for &peer in peers {
                                            let pdst = prop_handles
                                                .entry(ScopedPropKey::new(f_cid, cls_site, peer))
                                                .or_default();
                                            for &s in &hs {
                                                changed |= push_uniq(pdst, s);
                                            }
                                        }
                                    }
                                }
                            }
                            Op::LoadProp { name, .. } => {
                                if let Some(r) = inst.result
                                    && let Some(hs) = prop_handles
                                        .get(&ScopedPropKey::new(f_cid, cls_site, *name))
                                        .cloned()
                                {
                                    let dst = val_handles.entry(r).or_default();
                                    for s in hs {
                                        changed |= push_uniq(dst, s);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let mut handle_prop_stores: Vec<HandlePropStore> = Vec::new();
        for fd in &module.functions {
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    if let Some(
                        Op::StoreProp { object, value, .. }
                        | Op::StoreOwnPropName { object, value, .. },
                    ) = module.inst(iid).map(|i| &i.op)
                    {
                        let pv = peel_movs(module, *value);
                        if let Some(hs) = val_handles.get(value).or_else(|| val_handles.get(&pv)) {
                            handle_prop_stores.push(HandlePropStore::new(iid, *object, hs.clone()));
                        }
                    }
                }
            }
        }

        (val_handles, handle_prop_stores)
    }

    /// Recompute derived lookup maps (`channel_writes_by_sym`, `dynamic_*_reader_funcs`,
    /// `has_dynamic_*_writer`, and `synched_two_way_by_site`) from primary channel tables
    /// in canonical `N20` order.
    pub fn rebuild_derived_channel_tables(&mut self) {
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
        for (k, vs) in handle_get_calls {
            extend_unique_vec(self.handle_get_calls.entry(k).or_default(), vs);
        }
        for (k, hset) in handle_set_calls {
            match self.handle_set_calls.get_mut(&k) {
                Some(existing) => extend_unique_vec(&mut existing.handle_sites, hset.handle_sites),
                None => {
                    self.handle_set_calls.insert(k, hset);
                }
            }
        }
        extend_unique_vec(&mut self.handle_prop_stores, handle_prop_stores);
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
            }
            self.channel_value_operands
                .retain(|w| !drop_set.contains(&w.inst));
            self.post_read_dyn_loads
                .retain(|&(iid, _)| !drop_set.contains(&iid));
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
    pub(crate) fn suppresses_native_identity(&self, call: InstId) -> bool {
        self.is_modeled_reactive_call(call)
            || self.bookkeeping_noop_calls.contains(&call)
            || self.pruned_thin_channel_inner_calls.contains(&call)
    }

    #[inline]
    pub(crate) fn is_non_storing_view_call(&self, call: InstId) -> bool {
        self.has_custom_call_flow(call)
            || self.view_create_calls.contains(&call)
            || self.bookkeeping_noop_calls.contains(&call)
    }

    #[inline]
    pub(crate) fn is_non_escaping_view_call(&self, call: InstId) -> bool {
        self.is_non_storing_view_call(call) || self.param_sync_calls.contains_key(&call)
    }

    #[inline]
    pub(crate) fn is_non_host_escaping_call(&self, call: InstId) -> bool {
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

    pub(crate) fn readers_of_channel(&self, csym: Sym) -> Vec<FuncId> {
        let mut out: BTreeSet<FuncId> = BTreeSet::new();
        if let Some(dom) = channel_domain_of_sym(csym) {
            let any = channel_any_sym(dom);
            if csym == any {
                for &(sym, fid) in &self.channel_global_readers {
                    if is_domain_sym(dom, sym) {
                        out.insert(fid);
                    }
                }
            } else {
                for &(sym, fid) in &self.channel_global_readers {
                    if sym == csym {
                        out.insert(fid);
                    }
                }
            }
            for &fid in self.dynamic_reader_funcs(dom) {
                out.insert(fid);
            }
        } else if csym == CONTEXT_ANY_SYM {
            for &(sym, fid) in &self.channel_global_readers {
                if is_context_sym(sym) {
                    out.insert(fid);
                }
            }
            for &fid in &self.dynamic_context_reader_funcs {
                out.insert(fid);
            }
        } else if is_context_sym(csym) {
            for &(sym, fid) in &self.channel_global_readers {
                if sym == csym {
                    out.insert(fid);
                }
            }
            for &fid in &self.dynamic_context_reader_funcs {
                out.insert(fid);
            }
        } else if is_scoped_param_sym(csym) {
            for &(sym, fid) in &self.channel_global_readers {
                if sym == csym {
                    out.insert(fid);
                }
            }
        }
        out.into_iter().collect()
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
        assert_eq!(idx.readers_of_channel(p0), vec![FuncId::new(10)]);
        assert_eq!(idx.readers_of_channel(p1), vec![FuncId::new(11)]);
        assert_eq!(
            idx.readers_of_channel(CONTEXT_ANY_SYM),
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
}
