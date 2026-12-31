//! Unified ArkUI V1/V2 decorator, `@Provider`/`@Consumer`, `@Monitor`/`@SyncMonitor`,
//! `@Computed` (`Object.defineProperty`), `UIUtils`, `AppStorageV2` / `PersistenceV2`,
//! and `Repeat` fluent-chain structural discovery and pre-analysis lowering (`#35`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use erek_analysis::callgraph::reactive::AttachedClassAccessor;
use erek_analysis::dataflow::const_strings::{
    AccessorKey, ConstStringAnalysis, Placement, peel_movs_and_hole_checks,
};
use erek_analysis::dataflow::{
    FieldKey, ParamBinding, StaticLexEnvIndex, classify_dyn_prop_key, const_string_sym,
    param_binding, peel_movs,
};
use erek_analysis::module_link::{ModuleLinkTable, ModuleSlotRef};
use erek_ir::collections::{DetHashMap, DetHashSet, Worklist};
use erek_ir::function::{Inst, Value};
use erek_ir::query::{CarrierPolicy, peel_closure_func_with_policy, peel_value};
use erek_ir::ty::Ty;
use erek_ir::{
    BlockId, CallKind, ClassId, CmpOp, Const, ConstId, ConstView, FuncId, FunctionKind, InstId,
    LexEnvKind, LitMethodKind, Module, Op, Sym, ValueDef, ValueId,
};

use crate::generated::arkui_tables::{
    ArkUiDecoratorKind, classify_arkui_decorator_ident, is_arkui_repeat_fluent_method,
    is_arkui_state_mgmt_v2_global,
};
use crate::ohmurl::OhmUrl;

use super::lex_kind_tag;

/// Synthetic global marker emitted by [`prepare_ohos_module`] to seed singleton
/// `AppStorageV2.connect` / `PersistenceV2.{connect, globalConnect}` store objects
/// into the `AppStorageV2` channel domain across PTA and IFDS.
pub(crate) const OHOS_V2_STORE_SEED_GLOBAL: &str = "__erek_ohos_v2_store_seed__";

/// Synthetic global marker passed as `args[0]` (`IMonitor` placeholder) on
/// legacy `@ObservedV2` `@Monitor` / `@SyncMonitor` dispatch calls.
pub(crate) const OHOS_V2_MONITOR_ARG_GLOBAL: &str = "__erek_ohos_v2_monitor_arg__";

/// Shared synthetic helper method name implementing `IMonitor.value(path?)` on
/// lowered `@Monitor` / `@SyncMonitor` arguments (`#35`).
pub(crate) const OHOS_V2_IMONITOR_VALUE_FUNC: &str = "__erek_ohos_v2_imonitor_value__";

const OHOS_V2_IMONITOR_VAL_PROP: &str = "__erek_imonitor_val__";
const OHOS_V2_SYNTH_MON_PREFIX: &str = "__erek_v2_mon$";

/// Normalize an ArkTS/Panda constructor function name (e.g. `"#=#StoreModel"` or
/// `"entry/src/main/ets/Model#StoreModel"`) to its clean class identifier (`"StoreModel"`).
pub(crate) fn clean_arkts_class_name(raw: &str) -> &str {
    let s = raw
        .strip_prefix('L')
        .and_then(|x| x.strip_suffix(';'))
        .unwrap_or(raw);
    let tail = s.rsplit(['#', '/', '.']).next().unwrap_or(s);
    let tail = tail.strip_prefix('=').unwrap_or(tail);
    tail.trim()
}

/// Resolve the default `Type.name` channel key `(Sym, clean_name)` for a
/// `DefineClass` / `DefineSendableClass` instruction site.
pub(crate) fn resolve_class_default_key_sym(
    module: &Module,
    cls_site: InstId,
) -> Option<(Sym, String)> {
    resolve_class_default_key_sym_tracking(module, cls_site, None)
}

fn resolve_class_default_key_sym_tracking(
    module: &Module,
    cls_site: InstId,
    unresolved_syms: Option<&mut BTreeSet<String>>,
) -> Option<(Sym, String)> {
    let (Op::DefineClass(cls) | Op::DefineSendableClass(cls)) = &module.inst(cls_site)?.op else {
        return None;
    };
    let cfd = module.func(cls.ctor)?;
    let raw = module.sym.resolve(cfd.name)?;
    let clean = clean_arkts_class_name(raw);
    if clean.is_empty() {
        return None;
    }
    let sym = match module.sym.get(clean) {
        Some(s) => s,
        None => {
            if let Some(unres) = unresolved_syms {
                unres.insert(clean.to_owned());
            }
            cfd.name
        }
    };
    Some((sym, clean.to_owned()))
}

#[derive(Clone, Debug)]
enum ExplicitKey {
    Omitted,
    Const(Sym, String),
    Dynamic,
}

/// Discovered ArkUI V2 `@Provider(alias?)` or `@Consumer(alias?)` property registration.
#[cfg_attr(
    not(feature = "taint"),
    allow(dead_code, reason = "consumed by taint::reactive_props")
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct V2ContextPropSpec {
    pub(crate) class_id: ClassId,
    pub(crate) cls_site: InstId,
    pub(crate) prop_sym: Sym,
    /// `Some(sym)` for explicit constant string alias or default property-name alias;
    /// `None` when a non-nullish dynamic alias expression was supplied.
    pub(crate) alias_sym: Option<Sym>,
}

/// Discovered `@Monitor(...)` / `@SyncMonitor(...)` method registration on a class.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct V2MonitorMethodSpec {
    pub(crate) method_sym: Sym,
    /// Watched property path segments (e.g. `vec![user_sym, name_sym]` from `@Monitor("user.name")`).
    pub(crate) watched_paths: Vec<Vec<Sym>>,
    /// `true` when at least one monitor path argument was dynamic/unresolvable.
    pub(crate) has_dynamic_path: bool,
}

/// Discovered `AppStorageV2.connect` or `PersistenceV2.{connect, globalConnect}` site.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct V2StoreConnectSpec {
    pub(crate) func: FuncId,
    pub(crate) block: BlockId,
    pub(crate) config_obj_val: Option<ValueId>,
    pub(crate) type_cls_site: Option<InstId>,
    pub(crate) key: Option<Sym>,
    pub(crate) key_name: Option<String>,
    pub(crate) default_creator_val: Option<ValueId>,
}

/// Classification of a fluent method step on an ArkUI V2 `Repeat(arr, ...)` builder chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RepeatChainStep {
    /// `.each(cb)` or `.template(type, cb, opts?)`: formal `0` receives `{ item: arr[*] }`.
    WrappedItem {
        arr: ValueId,
        cb: ValueId,
        #[cfg_attr(
            not(feature = "taint"),
            allow(dead_code, reason = "consumed by taint::view")
        )]
        cb_arg_idx: usize,
    },
    /// `.key(cb)` or `.templateId(cb)`: formal `0` receives unwrapped `arr[*]`.
    UnwrappedItem { arr: ValueId, cb: ValueId },
    /// `.onMove(onMoveCb, itemDragOpts?)`: optional drag/move callbacks without element flow.
    OnMove { cbs: Vec<ValueId> },
    /// `Repeat(arr, ...)` root or `.virtualScroll(...)` / `.totalCount(...)` / `.render(...)`.
    Bookkeeping,
}

/// Non-accessor `Object.defineProperty(Cls.prototype, prop, desc)` override metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DefinePropInstOverride {
    pub(crate) call_iid: InstId,
    pub(crate) class_site: InstId,
    pub(crate) prop: Sym,
    pub(crate) is_definite_data: bool,
}

/// Canonical `(class_site, prop)` target for prototype or static `Object.defineProperty`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ClassPropTarget {
    pub(crate) class_site: InstId,
    pub(crate) prop: Sym,
}

/// Maximum `(distinct_target_count * cands_total)` budget before factoring shared
/// uncertain `Object.defineProperty` descriptors or skipping `@Monitor` expansion.
const MAX_UNCERTAIN_PAIR_BUDGET: usize = 2048;

/// Factored `O(W + C)` representation for a shared uncertain `Object.defineProperty`
/// descriptor whose `(distinct_target_count * cands_total)` exceeds the pair budget.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct OverflowDefinePropertyGroup {
    pub(crate) accessor_keys: Box<[AccessorKey]>,
    pub(crate) inst_targets: Box<[ClassPropTarget]>,
    pub(crate) static_targets: Box<[ClassPropTarget]>,
    pub(crate) getters: std::sync::Arc<[FuncId]>,
    pub(crate) setters: std::sync::Arc<[FuncId]>,
    pub(crate) methods: std::sync::Arc<[FuncId]>,
    pub(crate) is_saturated_carrier_group: bool,
}

/// Pre-indexed `attach_inst -> define_property_accessors` slot(s) for `O(1)` lookup.
pub(crate) enum DefPropAccRef {
    Single(usize),
    Multi(Vec<usize>),
}

#[derive(Clone, Copy)]
struct PendingDefinePropertyCall {
    call_fid: FuncId,
    call_bid: BlockId,
    call_pos: usize,
    call_iid: InstId,
    cls_site: InstId,
    is_static: bool,
    prop: Sym,
    pdesc: ValueId,
}

#[derive(Clone, Copy)]
enum DescRawVal {
    StaticConst(ConstId),
    SsaVal(ValueId),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ResolvedDescVal {
    ResolvedMethod(FuncId),
    ExplicitUndefined,
    OtherVal,
}

#[derive(Clone, Copy)]
struct DescWrite {
    fid: FuncId,
    bid: BlockId,
    pos: usize,
    key: Sym,
    val: ValueId,
}

#[derive(Clone, Copy, Default)]
struct DescSymIds {
    enumerable: Option<Sym>,
    configurable: Option<Sym>,
    writable: Option<Sym>,
    value: Option<Sym>,
    get: Option<Sym>,
    set: Option<Sym>,
}

#[derive(Clone, Copy, Default)]
struct EffectiveDescState {
    get: Option<DescRawVal>,
    set: Option<DescRawVal>,
    value: Option<DescRawVal>,
    configurable: Option<DescRawVal>,
    has_enumerable: bool,
    has_writable: bool,
    has_other_non_attr: bool,
}

impl EffectiveDescState {
    #[inline]
    fn apply_key(&mut self, syms: &DescSymIds, key: Sym, raw: DescRawVal) {
        if Some(key) == syms.enumerable {
            self.has_enumerable = true;
        } else if Some(key) == syms.configurable {
            self.configurable = Some(raw);
        } else if Some(key) == syms.get {
            self.get = Some(raw);
        } else if Some(key) == syms.set {
            self.set = Some(raw);
        } else if Some(key) == syms.value {
            self.value = Some(raw);
        } else if Some(key) == syms.writable {
            self.has_writable = true;
        } else {
            self.has_other_non_attr = true;
        }
    }

    #[inline]
    const fn is_all_attr_only(&self) -> bool {
        self.get.is_none()
            && self.set.is_none()
            && self.value.is_none()
            && !self.has_writable
            && !self.has_other_non_attr
    }

    #[inline]
    const fn is_empty(&self) -> bool {
        self.is_all_attr_only() && !self.has_enumerable && self.configurable.is_none()
    }

    #[inline]
    const fn has_get_or_set(&self) -> bool {
        self.get.is_some() || self.set.is_some()
    }

    #[inline]
    const fn has_val_or_writable(&self) -> bool {
        self.value.is_some() || self.has_writable
    }
}

#[derive(Clone, Copy)]
struct SameBlockCfgDef {
    pos: usize,
    cls_site: InstId,
    is_static: bool,
    prop: Sym,
}

struct ExactCursorEpoch {
    write_cursor: usize,
    getters: std::sync::Arc<[FuncId]>,
    setters: std::sync::Arc<[FuncId]>,
    values: std::sync::Arc<[FuncId]>,
    uses_saturated_g: bool,
    uses_saturated_s: bool,
    uses_saturated_v: bool,
    get_single_clean: bool,
    set_single_clean: bool,
    val_single_clean: bool,
    overflow_builder_idx: Option<u32>,
}

struct ExactOverflowGroupBuilder {
    accessor_keys: Vec<AccessorKey>,
    inst_targets: Vec<ClassPropTarget>,
    static_targets: Vec<ClassPropTarget>,
    getters: std::sync::Arc<[FuncId]>,
    setters: std::sync::Arc<[FuncId]>,
    methods: std::sync::Arc<[FuncId]>,
}

#[derive(Default)]
struct TrackedDesc {
    alloc_loc: Option<(FuncId, BlockId, usize)>,
    static_props: Vec<(Sym, DescRawVal)>,
    writes: Vec<DescWrite>,
    escape_or_opaque: bool,
    single_write_block: Option<(FuncId, BlockId)>,
    running_state: EffectiveDescState,
    write_cursor: usize,
    cached_cursor_epoch: Option<ExactCursorEpoch>,
    distinct_target_count: usize,
    uncertain_cands_ready: bool,
    included_saturated_g: bool,
    included_saturated_s: bool,
    included_saturated_v: bool,
    uncertain_getters: Vec<FuncId>,
    uncertain_setters: Vec<FuncId>,
    uncertain_values: Vec<FuncId>,
    overflow_accessor_keys: Vec<AccessorKey>,
    overflow_inst_targets: Vec<ClassPropTarget>,
    overflow_static_targets: Vec<ClassPropTarget>,
}

struct ResolvedDescCallables {
    funcs: Vec<FuncId>,
    uses_saturated_all: bool,
    is_single_clean: bool,
}

/// Pre-indexed ArkUI V1/V2 decorator, store, accessor, and `Repeat` metadata.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct ArkUiV2Scan {
    pub(crate) val_cls: HashMap<ValueId, Vec<InstId>>,
    pub(crate) saturated_val_cls: HashSet<ValueId>,
    pub(crate) may_unknown_cls: HashSet<ValueId>,
    pub(crate) proto_to_cls: HashMap<ValueId, InstId>,
    /// Pre-indexed non-accessor prototype method attachments (`DefineMethod` /
    /// `StoreProp` / `StoreOwnPropName` on `Cls.prototype`) grouped by `cls_site`.
    pub(crate) proto_method_stores: HashMap<InstId, BTreeMap<Sym, Vec<FuncId>>>,
    /// 1-arg class decorator calls (`Cls2 = ObservedV2(Cls)`, `Entry(...)(Cls)`, etc.).
    pub(crate) class_decorator_1arg_calls: HashSet<InstId>,
    /// 2-arg `tslib` `__decorate([...], Cls)` calls -> `args[1]` (`Cls`).
    pub(crate) tslib_class_decorate_2arg_calls: BTreeMap<InstId, ValueId>,
    /// Subset of `tslib_class_decorate_2arg_calls` whose decorator array contains
    /// exclusively recognized ArkUI decorators and zero dynamic writes.
    pub(crate) clean_tslib_class_decorate_calls: BTreeMap<InstId, ValueId>,
    /// `DefineClass` sites decorated with `@Observed` or `@ObservedV2`.
    pub(crate) observed_model_classes: BTreeSet<InstId>,
    /// `DefineClass` sites decorated with `@Component`, `@ComponentV2`, `@CustomDialog`,
    /// `@Reusable`, `@ReusableV2` (`__ReusableV2_Inner_Decorator__`), or `@Entry`.
    pub(crate) view_decorated_classes: BTreeSet<InstId>,
    /// Non-escaping decorator factory/member/prototype calls and clean `Object.defineProperty` /
    /// `Object.getOwnPropertyDescriptor` calls on known classes/prototypes.
    pub(crate) decorator_bookkeeping_calls: HashSet<InstId>,
    /// `Object.defineProperty` calls in `decorator_bookkeeping_calls` that install non-generic
    /// descriptors (accessors, data values, or `writable`) rather than pure `{ enumerable, configurable }`.
    pub(crate) non_generic_define_property_calls: HashSet<InstId>,
    /// `Object.defineProperty(Cls.prototype | Cls, "prop", { get, set })` accessors.
    pub(crate) define_property_accessors: Vec<AttachedClassAccessor>,
    /// `Object.defineProperty(Cls.prototype, "method", { value: fn })` instance data methods.
    pub(crate) define_property_methods: BTreeMap<(InstId, Sym), Vec<FuncId>>,
    /// `Object.defineProperty(Cls.prototype, "prop", desc)` non-generic instance data/opaque descriptors.
    pub(crate) define_property_inst_data_props: Vec<DefinePropInstOverride>,
    /// `Object.defineProperty(Cls, "prop", desc)` static data/opaque overrides requiring unsealing.
    pub(crate) define_property_static_overrides: Vec<(InstId, Sym)>,
    /// Factored `O(W + C)` shared uncertain `Object.defineProperty` groups exceeding the pair budget.
    pub(crate) overflow_define_property_groups: Vec<OverflowDefinePropertyGroup>,
    /// Whether the global `Object` binding and `Object.{defineProperty, getOwnPropertyDescriptor}`
    /// are free of rebinding, deletion, or mutation across the module.
    pub(crate) object_builtin_unmutated: bool,
    /// Whether [`Self::object_builtin_unmutated`] holds and `Object.prototype` has zero mutating
    /// or escaping uses across the module.
    pub(crate) object_proto_clean: bool,
    /// Values (`AllocObject` / receivers) that may carry an own getter or setter accessor.
    pub(crate) objs_with_own_accessors: DetHashSet<ValueId>,
    /// `UIUtils.{makeObserved, getTarget, makeV1Observed}(x)` calls (`call_iid -> x`).
    pub(crate) ui_utils_identity_calls: BTreeMap<InstId, ValueId>,
    /// ArkUI V2 `@Provider` and `@Consumer` two-way context channel properties.
    #[cfg_attr(
        not(feature = "taint"),
        allow(dead_code, reason = "consumed by taint::reactive_props")
    )]
    pub(crate) v2_context_props: Vec<V2ContextPropSpec>,
    /// `cls_site` -> ordered `@Monitor` / `@SyncMonitor` method specs.
    pub(crate) monitor_methods_by_class: BTreeMap<InstId, Vec<V2MonitorMethodSpec>>,
    /// `AppStorageV2.connect` & `PersistenceV2.{connect, globalConnect}` call sites.
    pub(crate) v2_store_connects: BTreeMap<InstId, V2StoreConnectSpec>,
    /// `AppStorageV2.{keys, remove}` & `PersistenceV2.{keys, remove, save}` call sites (`true` = `keys`).
    pub(crate) v2_store_aux_calls: BTreeMap<InstId, bool>,
    /// Synthetic [`OHOS_V2_STORE_SEED_GLOBAL`] write calls (`call_iid -> (func, key, val)`).
    pub(crate) v2_synthetic_store_seeds: BTreeMap<InstId, (FuncId, Option<Sym>, ValueId)>,
    /// Synthetic `@ObservedV2` `@Monitor` dispatch calls carrying [`OHOS_V2_MONITOR_ARG_GLOBAL`].
    pub(crate) v2_synthetic_monitor_calls: HashSet<InstId>,
    /// `Repeat(arr, ...)` fluent chain call steps in deterministic `InstId` order.
    pub(crate) repeat_steps: BTreeMap<InstId, RepeatChainStep>,
    /// `module.functions.len()` watermark captured when this scan ran.
    pub(crate) scanned_func_len: usize,
    /// `module.sym.len()` watermark captured when this scan ran.
    pub(crate) scanned_sym_len: usize,
    /// Whether interprocedural [`ConstStringAnalysis`] was lazily initialized
    /// during this scan to resolve at least one non-literal string operand.
    pub(crate) used_const_string_analysis: bool,
    /// Sorted, deduplicated symbol strings probed via `module.sym.get(...)` during
    /// scanning that were uninterned (`None`) at `scanned_sym_len`.
    pub(crate) unresolved_sym_lookups: Vec<String>,
}

impl ArkUiV2Scan {
    /// Pre-index [`Self::define_property_accessors`] by `attach_inst` for `O(1)` lookup.
    #[must_use]
    pub(crate) fn index_define_property_accessors_by_inst(
        &self,
    ) -> DetHashMap<InstId, DefPropAccRef> {
        let mut out: DetHashMap<InstId, DefPropAccRef> = DetHashMap::default();
        for (idx, acc) in self.define_property_accessors.iter().enumerate() {
            let Some(iid) = acc.attach_inst else {
                continue;
            };
            match out.get_mut(&iid) {
                None => {
                    out.insert(iid, DefPropAccRef::Single(idx));
                }
                Some(entry) => match entry {
                    DefPropAccRef::Single(first) => {
                        *entry = DefPropAccRef::Multi(vec![*first, idx]);
                    }
                    DefPropAccRef::Multi(list) => {
                        list.push(idx);
                    }
                },
            }
        }
        out
    }

    /// Test whether any [`AttachedClassAccessor`] attached at `iid` satisfies `pred` in `O(1)`.
    #[inline]
    pub(crate) fn any_define_property_accessor_at(
        &self,
        index: &DetHashMap<InstId, DefPropAccRef>,
        iid: InstId,
        pred: impl Fn(&AttachedClassAccessor) -> bool,
    ) -> bool {
        match index.get(&iid) {
            None => false,
            Some(DefPropAccRef::Single(idx)) => {
                self.define_property_accessors.get(*idx).is_some_and(pred)
            }
            Some(DefPropAccRef::Multi(indices)) => indices
                .iter()
                .any(|&idx| self.define_property_accessors.get(idx).is_some_and(&pred)),
        }
    }

    /// Check whether this cached scan remains valid against `module`'s current
    /// function and symbol tables after tail-only
    /// [`erek_analysis::lifecycle::EntryPlan::append`] synthesis.
    #[must_use]
    pub(crate) fn is_valid_for_module(&self, module: &Module) -> bool {
        let cur_func_len = module.functions.len();
        let cur_sym_len = module.sym.len();
        if cur_func_len < self.scanned_func_len || cur_sym_len < self.scanned_sym_len {
            return false;
        }
        if self.used_const_string_analysis && cur_func_len != self.scanned_func_len {
            return false;
        }
        if cur_sym_len == self.scanned_sym_len || self.unresolved_sym_lookups.is_empty() {
            return true;
        }
        self.unresolved_sym_lookups
            .iter()
            .all(|s| module.sym.get(s).is_none())
    }

    /// Compare all semantic scan tables while ignoring function/symbol cache-validity
    /// watermarks (`scanned_func_len`, `scanned_sym_len`, `used_const_string_analysis`,
    /// and `unresolved_sym_lookups`).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn semantically_eq(&self, other: &Self) -> bool {
        self.val_cls == other.val_cls
            && self.saturated_val_cls == other.saturated_val_cls
            && self.may_unknown_cls == other.may_unknown_cls
            && self.proto_to_cls == other.proto_to_cls
            && self.proto_method_stores == other.proto_method_stores
            && self.class_decorator_1arg_calls == other.class_decorator_1arg_calls
            && self.tslib_class_decorate_2arg_calls == other.tslib_class_decorate_2arg_calls
            && self.clean_tslib_class_decorate_calls == other.clean_tslib_class_decorate_calls
            && self.observed_model_classes == other.observed_model_classes
            && self.view_decorated_classes == other.view_decorated_classes
            && self.decorator_bookkeeping_calls == other.decorator_bookkeeping_calls
            && self.non_generic_define_property_calls == other.non_generic_define_property_calls
            && self.define_property_accessors == other.define_property_accessors
            && self.define_property_methods == other.define_property_methods
            && self.define_property_inst_data_props == other.define_property_inst_data_props
            && self.define_property_static_overrides == other.define_property_static_overrides
            && self.overflow_define_property_groups == other.overflow_define_property_groups
            && self.object_builtin_unmutated == other.object_builtin_unmutated
            && self.object_proto_clean == other.object_proto_clean
            && self.objs_with_own_accessors == other.objs_with_own_accessors
            && self.ui_utils_identity_calls == other.ui_utils_identity_calls
            && self.v2_context_props == other.v2_context_props
            && self.monitor_methods_by_class == other.monitor_methods_by_class
            && self.v2_store_connects == other.v2_store_connects
            && self.v2_store_aux_calls == other.v2_store_aux_calls
            && self.v2_synthetic_store_seeds == other.v2_synthetic_store_seeds
            && self.v2_synthetic_monitor_calls == other.v2_synthetic_monitor_calls
            && self.repeat_steps == other.repeat_steps
    }

    /// Estimate the heap memory retained by all maps, sets, and vectors in `self`
    /// (32/64-bit safe saturating sum).
    #[must_use]
    pub(crate) fn approx_heap_bytes(&self) -> u64 {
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
            self.val_cls.capacity(),
            std::mem::size_of::<(ValueId, Vec<InstId>)>(),
        )
        .saturating_add(hash_bytes(
            self.saturated_val_cls.capacity(),
            std::mem::size_of::<ValueId>(),
        ))
        .saturating_add(hash_bytes(
            self.may_unknown_cls.capacity(),
            std::mem::size_of::<ValueId>(),
        ))
        .saturating_add(hash_bytes(
            self.proto_to_cls.capacity(),
            std::mem::size_of::<(ValueId, InstId)>(),
        ))
        .saturating_add(hash_bytes(
            self.proto_method_stores.capacity(),
            std::mem::size_of::<(InstId, BTreeMap<Sym, Vec<FuncId>>)>(),
        ))
        .saturating_add(hash_bytes(
            self.class_decorator_1arg_calls.capacity(),
            std::mem::size_of::<InstId>(),
        ))
        .saturating_add(btree_bytes(
            self.tslib_class_decorate_2arg_calls.len(),
            std::mem::size_of::<(InstId, ValueId)>(),
        ))
        .saturating_add(btree_bytes(
            self.clean_tslib_class_decorate_calls.len(),
            std::mem::size_of::<(InstId, ValueId)>(),
        ))
        .saturating_add(btree_bytes(
            self.observed_model_classes.len(),
            std::mem::size_of::<InstId>(),
        ))
        .saturating_add(btree_bytes(
            self.view_decorated_classes.len(),
            std::mem::size_of::<InstId>(),
        ))
        .saturating_add(hash_bytes(
            self.decorator_bookkeeping_calls.capacity(),
            std::mem::size_of::<InstId>(),
        ))
        .saturating_add(hash_bytes(
            self.non_generic_define_property_calls.capacity(),
            std::mem::size_of::<InstId>(),
        ))
        .saturating_add(vec_bytes(
            self.define_property_accessors.capacity(),
            std::mem::size_of::<AttachedClassAccessor>(),
        ))
        .saturating_add(btree_bytes(
            self.define_property_methods.len(),
            std::mem::size_of::<((InstId, Sym), Vec<FuncId>)>(),
        ))
        .saturating_add(vec_bytes(
            self.define_property_inst_data_props.capacity(),
            std::mem::size_of::<DefinePropInstOverride>(),
        ))
        .saturating_add(vec_bytes(
            self.define_property_static_overrides.capacity(),
            std::mem::size_of::<(InstId, Sym)>(),
        ))
        .saturating_add(vec_bytes(
            self.overflow_define_property_groups.capacity(),
            std::mem::size_of::<OverflowDefinePropertyGroup>(),
        ))
        .saturating_add(hash_bytes(
            self.objs_with_own_accessors.capacity(),
            std::mem::size_of::<ValueId>(),
        ))
        .saturating_add(btree_bytes(
            self.ui_utils_identity_calls.len(),
            std::mem::size_of::<(InstId, ValueId)>(),
        ))
        .saturating_add(vec_bytes(
            self.v2_context_props.capacity(),
            std::mem::size_of::<V2ContextPropSpec>(),
        ))
        .saturating_add(btree_bytes(
            self.monitor_methods_by_class.len(),
            std::mem::size_of::<(InstId, Vec<V2MonitorMethodSpec>)>(),
        ))
        .saturating_add(btree_bytes(
            self.v2_store_connects.len(),
            std::mem::size_of::<(InstId, V2StoreConnectSpec)>(),
        ))
        .saturating_add(btree_bytes(
            self.v2_store_aux_calls.len(),
            std::mem::size_of::<(InstId, bool)>(),
        ))
        .saturating_add(btree_bytes(
            self.v2_synthetic_store_seeds.len(),
            std::mem::size_of::<(InstId, (FuncId, Option<Sym>, ValueId))>(),
        ))
        .saturating_add(hash_bytes(
            self.v2_synthetic_monitor_calls.capacity(),
            std::mem::size_of::<InstId>(),
        ))
        .saturating_add(btree_bytes(
            self.repeat_steps.len(),
            std::mem::size_of::<(InstId, RepeatChainStep)>(),
        ))
        .saturating_add(vec_bytes(
            self.unresolved_sym_lookups.capacity(),
            std::mem::size_of::<String>(),
        ));

        for sites in self.val_cls.values() {
            total =
                total.saturating_add(vec_bytes(sites.capacity(), std::mem::size_of::<InstId>()));
        }
        for method_map in self.proto_method_stores.values() {
            total = total.saturating_add(btree_bytes(
                method_map.len(),
                std::mem::size_of::<(Sym, Vec<FuncId>)>(),
            ));
            for fids in method_map.values() {
                total =
                    total.saturating_add(vec_bytes(fids.capacity(), std::mem::size_of::<FuncId>()));
            }
        }
        for fids in self.define_property_methods.values() {
            total = total.saturating_add(vec_bytes(fids.capacity(), std::mem::size_of::<FuncId>()));
        }
        for grp in &self.overflow_define_property_groups {
            total = total
                .saturating_add(vec_bytes(
                    grp.accessor_keys.len(),
                    std::mem::size_of::<AccessorKey>(),
                ))
                .saturating_add(vec_bytes(
                    grp.inst_targets.len(),
                    std::mem::size_of::<ClassPropTarget>(),
                ))
                .saturating_add(vec_bytes(
                    grp.static_targets.len(),
                    std::mem::size_of::<ClassPropTarget>(),
                ))
                .saturating_add(vec_bytes(grp.getters.len(), std::mem::size_of::<FuncId>()))
                .saturating_add(vec_bytes(grp.setters.len(), std::mem::size_of::<FuncId>()))
                .saturating_add(vec_bytes(grp.methods.len(), std::mem::size_of::<FuncId>()));
        }
        for specs in self.monitor_methods_by_class.values() {
            total = total.saturating_add(vec_bytes(
                specs.capacity(),
                std::mem::size_of::<V2MonitorMethodSpec>(),
            ));
            for spec in specs {
                total = total.saturating_add(vec_bytes(
                    spec.watched_paths.capacity(),
                    std::mem::size_of::<Vec<Sym>>(),
                ));
                for path in &spec.watched_paths {
                    total = total
                        .saturating_add(vec_bytes(path.capacity(), std::mem::size_of::<Sym>()));
                }
            }
        }
        for spec in self.v2_store_connects.values() {
            if let Some(ref kname) = spec.key_name {
                total = total.saturating_add(vec_bytes(kname.capacity(), 1));
            }
        }
        for step in self.repeat_steps.values() {
            if let RepeatChainStep::OnMove { cbs } = step {
                total =
                    total.saturating_add(vec_bytes(cbs.capacity(), std::mem::size_of::<ValueId>()));
            }
        }
        for sym_name in &self.unresolved_sym_lookups {
            total = total.saturating_add(vec_bytes(sym_name.capacity(), 1));
        }

        u64::try_from(total).unwrap_or(u64::MAX)
    }

    /// Resolve `@Monitor` / `@SyncMonitor` method `FuncId`s for `cls_site` from inline
    /// `DefineClass` members and prototype stores/definitions.
    pub(crate) fn resolved_monitor_funcs(
        &self,
        module: &Module,
        cls_site: InstId,
    ) -> Vec<(Sym, FuncId)> {
        let Some(specs) = self.monitor_methods_by_class.get(&cls_site) else {
            return Vec::new();
        };
        if specs.is_empty() {
            return Vec::new();
        }
        let method_map =
            collect_class_instance_methods(module, cls_site, &self.proto_method_stores);
        let mut out: Vec<(Sym, FuncId)> = Vec::new();
        let mut seen: DetHashSet<(Sym, FuncId)> = DetHashSet::default();
        for spec in specs {
            if let Some(fids) = method_map.get(&spec.method_sym) {
                for &mfid in fids {
                    if seen.insert((spec.method_sym, mfid)) {
                        out.push((spec.method_sym, mfid));
                    }
                }
            }
            if let Some(fids) = self
                .define_property_methods
                .get(&(cls_site, spec.method_sym))
            {
                for &mfid in fids {
                    if seen.insert((spec.method_sym, mfid)) {
                        out.push((spec.method_sym, mfid));
                    }
                }
            }
            let target = ClassPropTarget {
                class_site: cls_site,
                prop: spec.method_sym,
            };
            for grp in &self.overflow_define_property_groups {
                if grp.is_saturated_carrier_group
                    || grp.methods.is_empty()
                    || self
                        .monitor_methods_by_class
                        .len()
                        .saturating_mul(grp.methods.len())
                        > MAX_UNCERTAIN_PAIR_BUDGET
                {
                    continue;
                }
                if grp.inst_targets.binary_search(&target).is_ok() {
                    for &mfid in grp.methods.iter() {
                        if seen.insert((spec.method_sym, mfid)) {
                            out.push((spec.method_sym, mfid));
                        }
                    }
                }
            }
        }
        out
    }
}

#[inline]
fn is_class_decorator_kind(kind: ArkUiDecoratorKind) -> bool {
    matches!(
        kind,
        ArkUiDecoratorKind::Component
            | ArkUiDecoratorKind::ComponentV2
            | ArkUiDecoratorKind::CustomDialog
            | ArkUiDecoratorKind::Entry
            | ArkUiDecoratorKind::Observed
            | ArkUiDecoratorKind::ObservedV2
            | ArkUiDecoratorKind::Preview
            | ArkUiDecoratorKind::Reusable
            | ArkUiDecoratorKind::ReusableV2
            | ArkUiDecoratorKind::Sendable
    )
}

#[inline]
fn is_view_decorator_kind(kind: ArkUiDecoratorKind) -> bool {
    matches!(
        kind,
        ArkUiDecoratorKind::Component
            | ArkUiDecoratorKind::ComponentV2
            | ArkUiDecoratorKind::CustomDialog
            | ArkUiDecoratorKind::Entry
            | ArkUiDecoratorKind::Reusable
            | ArkUiDecoratorKind::ReusableV2
    )
}

#[derive(Clone, Debug)]
struct AppliedDecorator {
    kind: ArkUiDecoratorKind,
    factory_args: Option<Vec<ValueId>>,
}

fn is_global_obj_val(module: &Module, v: ValueId) -> bool {
    let pv = peel_movs_and_hole_checks(module, v);
    let Some(ValueDef::Inst(iid)) = module.value(pv).map(|val| val.def) else {
        return false;
    };
    match module.inst(iid).map(|i| &i.op) {
        Some(Op::LoadGlobalObject) => true,
        Some(Op::TryGetGlobal { name, .. }) => matches!(
            module.sym.resolve(*name),
            Some("globalThis" | "global" | "window" | "self")
        ),
        _ => false,
    }
}

fn is_external_arkui_or_sdk_specifier(raw_spec: &str) -> bool {
    if OhmUrl::is_sdk_specifier(raw_spec) || raw_spec.starts_with("@arkoala/") {
        return true;
    }
    let s = raw_spec.trim();
    s.starts_with("@ohos.")
        || s.starts_with("@kit.")
        || s.starts_with("@system.")
        || s.starts_with("@arkts.")
        || s.starts_with("@hms.")
}

/// Resolve an unshadowed global or external SDK import identifier (e.g. `"ObservedV2"`,
/// `"Provider"`, `"UIUtils"`, `"AppStorageV2"`, `"PersistenceV2"`, `"Repeat"`, `"Object"`,
/// `"__decorate"`).
fn resolve_sdk_or_helper_ident<'m>(
    peeled: &super::accessors::PeeledVals,
    module: &'m Module,
    links: &ModuleLinkTable,
    explicit_global_written: &HashSet<Sym>,
    global_func_defs: &HashMap<Sym, FuncId>,
    in_func: FuncId,
    val: ValueId,
) -> Option<&'m str> {
    let mut cur = val;
    // Bounded 8-hop local/import peel (`#166`: cycle-safe; truncation returns `None`,
    // conservatively declining SDK/helper recognition rather than forging a trusted binding).
    for _ in 0..8 {
        let pv = peeled.get(cur);
        let ValueDef::Inst(iid) = module.value(pv)?.def else {
            return None;
        };
        let f_cid = links.func_class(in_func).unwrap_or_else(|| {
            module
                .func(in_func)
                .map_or(ClassId::new(0), |fd| fd.class_id)
        });
        match &module.inst(iid)?.op {
            Op::TryGetGlobal { name, .. } => {
                let s = module.sym.resolve(*name)?;
                if s == "__decorate" || s.ends_with("__decorate") {
                    return Some("__decorate");
                }
                if explicit_global_written.contains(name) && !global_func_defs.contains_key(name) {
                    return None;
                }
                if global_func_defs.contains_key(name)
                    && (classify_arkui_decorator_ident(s).is_some()
                        || is_arkui_state_mgmt_v2_global(s)
                        || s == "Object")
                {
                    return None;
                }
                return Some(s);
            }
            Op::LoadProp { object, name } => {
                let s = module.sym.resolve(*name)?;
                let po = peeled.get(*object);
                if is_global_obj_val(module, po) {
                    if s == "__decorate" || s.ends_with("__decorate") {
                        return Some("__decorate");
                    }
                    if explicit_global_written.contains(name) {
                        return None;
                    }
                    return Some(s);
                }
                let ValueDef::Inst(oiid) = module.value(po)?.def else {
                    return None;
                };
                match &module.inst(oiid)?.op {
                    Op::GetModuleNamespace { index } => {
                        if links.namespace_target(f_cid, *index).is_some() {
                            if s == "__decorate" {
                                return Some("__decorate");
                            }
                            return None;
                        }
                        if s == "__decorate" {
                            return Some("__decorate");
                        }
                        let spec_sym = links.namespace_external(f_cid, *index)?;
                        let raw_spec = module.sym.resolve(spec_sym)?;
                        if is_external_arkui_or_sdk_specifier(raw_spec) {
                            return Some(s);
                        }
                        return None;
                    }
                    Op::LoadModuleVar { index, kind } if !kind.is_local() => {
                        let ext = links.external_load(f_cid, *index)?;
                        if s == "__decorate" {
                            return Some("__decorate");
                        }
                        if !ext.slots.is_empty() || !ext.namespace_classes.is_empty() {
                            return None;
                        }
                        for &(spec_sym, _) in &ext.external_imports {
                            let raw_spec = module.sym.resolve(spec_sym)?;
                            if !is_external_arkui_or_sdk_specifier(raw_spec) {
                                return None;
                            }
                        }
                        return Some(s);
                    }
                    _ => return None,
                }
            }
            Op::LoadModuleVar { index, kind } => {
                if kind.is_local() {
                    let sr = ModuleSlotRef {
                        class_id: f_cid,
                        slot: *index,
                    };
                    let &(_, stored_v) = links.stored_values(sr).first()?;
                    cur = stored_v;
                    continue;
                }
                let ext = links.external_load(f_cid, *index)?;
                if !ext.slots.is_empty() {
                    if let [sr] = ext.slots.as_slice()
                        && let Some(&(_, stored_v)) = links.stored_values(*sr).first()
                    {
                        cur = stored_v;
                        continue;
                    }
                    return None;
                }
                if !ext.namespace_classes.is_empty() {
                    return None;
                }
                for &(spec_sym, imp_sym) in &ext.external_imports {
                    let imp_name = module.sym.resolve(imp_sym)?;
                    if imp_name == "__decorate" {
                        return Some("__decorate");
                    }
                    let raw_spec = module.sym.resolve(spec_sym)?;
                    if is_external_arkui_or_sdk_specifier(raw_spec) && imp_name != "default" {
                        return Some(imp_name);
                    }
                }
                return None;
            }
            Op::DefineFunc { body, .. } => {
                let fn_name = module
                    .func(*body)
                    .and_then(|f| module.sym.resolve(f.name))?;
                if fn_name == "__decorate" || fn_name.ends_with("#__decorate") {
                    return Some("__decorate");
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

#[cfg(test)]
thread_local! {
    static SCAN_ARKUI_V2_CALL_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_scan_arkui_v2_count() {
    SCAN_ARKUI_V2_CALL_COUNT.with(|c| c.set(0));
}

#[cfg(test)]
pub(crate) fn scan_arkui_v2_count() -> usize {
    SCAN_ARKUI_V2_CALL_COUNT.with(std::cell::Cell::get)
}

/// Return the cached [`ArkUiV2Scan`] stored in `ctx` for `module`, or build and
/// cache it once (marked `reusable_across_tail_harness = true`, refreshing if
/// tail-appended symbol interning resolved any previously absent symbol lookup).
pub(crate) fn ensure_arkui_v2_scan(
    module: &Module,
    ctx: &mut erek_analysis::bridge::PrepareCtx,
) -> std::sync::Arc<ArkUiV2Scan> {
    let _ = ctx.ensure_links_and_lex_env(module);
    if let Some(existing) = ctx
        .platform_ext::<ArkUiV2Scan>()
        .filter(|s| s.is_valid_for_module(module))
    {
        return std::sync::Arc::clone(existing);
    }
    let (links, lex_env) = match ctx.cached_links_and_lex_env() {
        Some(pair) => pair,
        None => ctx.ensure_links_and_lex_env(module),
    };
    let scan = std::sync::Arc::new(scan_arkui_v2(module, links, lex_env));
    let bytes = scan.approx_heap_bytes();
    ctx.set_platform_ext_sized(std::sync::Arc::clone(&scan), bytes, true);
    scan
}

/// Build the whole-module [`ArkUiV2Scan`] deterministically (`N20`, zero recursion).
pub(crate) fn scan_arkui_v2(
    module: &Module,
    links: &ModuleLinkTable,
    lex_env: &StaticLexEnvIndex,
) -> ArkUiV2Scan {
    #[cfg(test)]
    SCAN_ARKUI_V2_CALL_COUNT.with(|c| c.set(c.get().saturating_add(1)));

    let peeled = super::accessors::PeeledVals::build(module);
    let scanned_func_len = module.functions.len();
    let scanned_sym_len = module.sym.len();
    let mut unresolved_syms: BTreeSet<String> = BTreeSet::new();
    let mut explicit_global_written: HashSet<Sym> = HashSet::new();
    let mut global_func_defs: HashMap<Sym, FuncId> = HashMap::new();
    let mut lex_single_val: HashMap<(u32, u16), Option<ValueId>> = HashMap::new();
    let mut invalid_rec_lex_slots: HashSet<(ClassId, u8, u16)> = HashSet::new();
    let mut invalid_patch_rec_slots: HashSet<(ClassId, u16)> = HashSet::new();
    let mut unsafe_get_lex_slots: HashSet<(ClassId, u8, u16)> = HashSet::new();
    let mut global_this_dyn_mutated = false;

    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.blocks.is_empty() || fd.role == erek_ir::FuncRole::SyntheticHarness {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::StoreGlobal { name, value }
                    | Op::StoreGlobalRecord { name, value, .. }
                    | Op::TryStoreGlobal { name, value } => {
                        explicit_global_written.insert(*name);
                        if let Some(bfid) = peel_closure_func_with_policy(
                            module,
                            peeled.get(*value),
                            CarrierPolicy::CALLABLE_NO_GENERATORS,
                        ) {
                            global_func_defs.insert(*name, bfid);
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
                    } if is_global_obj_val(module, peeled.mov(*object)) => {
                        explicit_global_written.insert(*name);
                        if let Some(bfid) = peel_closure_func_with_policy(
                            module,
                            peeled.get(*value),
                            CarrierPolicy::CALLABLE_NO_GENERATORS,
                        ) {
                            global_func_defs.insert(*name, bfid);
                        }
                    }
                    Op::StorePropDyn { object: obj, .. }
                    | Op::StoreOwnPropDyn { object: obj, .. }
                    | Op::StorePropIdx { object: obj, .. }
                    | Op::StoreOwnPropIdx { object: obj, .. }
                    | Op::DefineGetterSetterByValue { obj, .. }
                    | Op::DeleteProp { object: obj, .. }
                    | Op::CopyDataProps { dst: obj, .. }
                    | Op::SetObjectWithProto { obj, .. }
                        if is_global_obj_val(module, peeled.mov(*obj)) =>
                    {
                        global_this_dyn_mutated = true;
                    }
                    Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                        if lex_env.env_ids_at(iid).len() != 1 {
                            unsafe_get_lex_slots.insert((f_cid, lex_kind_tag(*kind), *slot));
                        }
                    }
                    Op::PutLexVar {
                        slot, value, kind, ..
                    } => {
                        let eids = lex_env.env_ids_at(iid);
                        if eids.is_empty() {
                            if *kind == LexEnvKind::Patch {
                                invalid_patch_rec_slots.insert((f_cid, *slot));
                            } else {
                                invalid_rec_lex_slots.insert((f_cid, lex_kind_tag(*kind), *slot));
                            }
                        } else {
                            for &eid in eids {
                                if *kind == LexEnvKind::Patch {
                                    lex_single_val.insert((eid, *slot), None);
                                } else {
                                    let pv = peeled.get(*value);
                                    match lex_single_val.get_mut(&(eid, *slot)) {
                                        None => {
                                            lex_single_val.insert((eid, *slot), Some(pv));
                                        }
                                        Some(entry) => {
                                            if *entry != Some(pv) {
                                                *entry = None;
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

    let ns_carriers =
        super::accessors::NamespaceCarrierIndex::build(&peeled, module, links, lex_env, None, true);

    let peel_with_lex = |mut v: ValueId| -> ValueId {
        // Bounded 8-hop single-writer `GetLexVar` + `Mov`/hole-check peel (`#166`: cycle-safe;
        // truncation stops at the partially peeled `ValueId`, degrading conservatively).
        for _ in 0..8 {
            let pv = peeled.get(v);
            let Some(ValueDef::Inst(giid)) = module.value(pv).map(|val| val.def) else {
                return pv;
            };
            if let Some(Op::GetLexVar { slot, kind, .. }) = module.inst(giid).map(|i| &i.op)
                && *kind != LexEnvKind::Patch
            {
                let g_cid = links.inst_class(module, giid).unwrap_or(ClassId::new(0));
                if invalid_rec_lex_slots.contains(&(g_cid, lex_kind_tag(*kind), *slot))
                    || invalid_patch_rec_slots.contains(&(g_cid, *slot))
                {
                    return pv;
                }
                let eids = lex_env.env_ids_at(giid);
                if let [eid] = eids
                    && let Some(Some(sv)) = lex_single_val.get(&(*eid, *slot))
                    && *sv != pv
                {
                    v = *sv;
                    continue;
                }
            }
            return pv;
        }
        peeled.get(v)
    };

    // Pass 1: Collect `DefineClass` sites, decorator factory results, array elements
    // (for `__decorate([d1, d2], target, ...)`), object-literal property bags (for
    // `Object.defineProperty` descriptors and `PersistenceV2.globalConnect(cfg)`),
    // and class decorator calls.
    let mut val_cls: HashMap<ValueId, Vec<InstId>> = HashMap::new();
    let mut class_seeds: HashSet<ValueId> = HashSet::new();
    let mut saturated_val_cls: HashSet<ValueId> = HashSet::new();
    let mut may_unknown_cls: HashSet<ValueId> = HashSet::new();
    let mut lex_cls: HashMap<(u32, u16), Vec<InstId>> = HashMap::new();
    let mut saturated_lex_cls: HashSet<(u32, u16)> = HashSet::new();
    let mut lex_may_unknown_cls: HashSet<(u32, u16)> = HashSet::new();
    let mut mod_cls: HashMap<ModuleSlotRef, Vec<InstId>> = HashMap::new();
    let mut saturated_mod_cls: HashSet<ModuleSlotRef> = HashSet::new();
    let mut mod_may_unknown_cls: HashSet<ModuleSlotRef> = HashSet::new();
    let mut global_cls: HashMap<Sym, Vec<InstId>> = HashMap::new();
    let mut saturated_global_cls: HashSet<Sym> = HashSet::new();
    let mut global_may_unknown_cls: HashSet<Sym> = HashSet::new();
    let mut has_dyn_global_store = false;
    let mut carrier_insts: Vec<(FuncId, ClassId, InstId)> = Vec::new();

    let mut factory_call_results: HashMap<ValueId, (InstId, AppliedDecorator)> = HashMap::new();
    let mut array_elems: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
    let mut array_idx_overrides: HashMap<ValueId, BTreeMap<usize, ValueId>> = HashMap::new();
    let mut array_has_dyn_write: HashSet<ValueId> = HashSet::new();
    let mut obj_props: HashMap<ValueId, BTreeMap<Sym, ValueId>> = HashMap::new();

    let mut class_decorator_1arg_calls: HashSet<InstId> = HashSet::new();
    let mut class_decorator_1arg_kinds: BTreeMap<InstId, ArkUiDecoratorKind> = BTreeMap::new();
    let mut tslib_class_decorate_2arg_calls: BTreeMap<InstId, ValueId> = BTreeMap::new();
    let mut tslib_class_decorate_2arg_arrays: BTreeMap<InstId, ValueId> = BTreeMap::new();
    let mut decorator_bookkeeping_calls: HashSet<InstId> = HashSet::new();
    let mut non_generic_define_property_calls: HashSet<InstId> = HashSet::new();

    let is_raw_object_global_load = |u: ValueId| -> bool {
        let Some(ValueDef::Inst(di)) = module.value(u).map(|val| val.def) else {
            return false;
        };
        match module.inst(di).map(|i| &i.op) {
            Some(Op::TryGetGlobal { name, .. }) => module.sym.resolve(*name) == Some("Object"),
            Some(Op::LoadProp { object: go, name }) => {
                is_global_obj_val(module, peeled.mov(*go))
                    && module.sym.resolve(*name) == Some("Object")
            }
            Some(Op::LoadPropDyn { object: go, key }) => {
                is_global_obj_val(module, peeled.mov(*go))
                    && const_string_sym(module, peeled.mov(*key))
                        .and_then(|s| module.sym.resolve(s))
                        == Some("Object")
            }
            _ => false,
        }
    };
    let is_object_global_val = |v: ValueId| -> bool {
        is_raw_object_global_load(peeled.mov(v)) || is_raw_object_global_load(peel_with_lex(v))
    };
    let is_raw_object_proto_load = |u: ValueId| -> bool {
        let Some(ValueDef::Inst(di)) = module.value(u).map(|val| val.def) else {
            return false;
        };
        match module.inst(di).map(|i| &i.op) {
            Some(Op::LoadProp { object, name }) => {
                module.sym.resolve(*name) == Some("prototype") && is_object_global_val(*object)
            }
            Some(Op::LoadPropDyn { object, key }) => {
                const_string_sym(module, peeled.mov(*key)).and_then(|s| module.sym.resolve(s))
                    == Some("prototype")
                    && is_object_global_val(*object)
            }
            _ => false,
        }
    };
    let is_object_proto_val = |v: ValueId| -> bool {
        is_raw_object_proto_load(peeled.mov(v)) || is_raw_object_proto_load(peel_with_lex(v))
    };
    let is_fresh_alloc_val = |v: ValueId| -> bool {
        let pm = peeled.mov(v);
        matches!(
            module.value(pm).and_then(|val| match val.def {
                ValueDef::Inst(di) => module.inst(di).map(|i| &i.op),
                _ => None,
            }),
            Some(Op::AllocObject { .. } | Op::AllocArray { .. })
        )
    };
    let is_alloc_obj_val = |v: ValueId| -> bool {
        let pm = peeled.mov(v);
        let pl = peel_with_lex(v);
        matches!(
            module.value(pm).and_then(|val| match val.def {
                ValueDef::Inst(di) => module.inst(di).map(|i| &i.op),
                _ => None,
            }),
            Some(Op::AllocObject { .. })
        ) || matches!(
            module.value(pl).and_then(|val| match val.def {
                ValueDef::Inst(di) => module.inst(di).map(|i| &i.op),
                _ => None,
            }),
            Some(Op::AllocObject { .. })
        )
    };
    let mut object_builtin_unmutated = !global_this_dyn_mutated
        && !module
            .sym
            .get("Object")
            .is_some_and(|s| explicit_global_written.contains(&s));
    let mut object_proto_clean = object_builtin_unmutated;
    let mut objs_with_own_accessors: DetHashSet<ValueId> = DetHashSet::default();
    let mark_own_accessor_obj = |set: &mut DetHashSet<ValueId>, v: ValueId| {
        set.insert(v);
        set.insert(peeled.mov(v));
        set.insert(peel_with_lex(v));
    };

    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.blocks.is_empty() || fd.role == erek_ir::FuncRole::SyntheticHarness {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::AllocObject { shape } => {
                        if let Some(r) = inst.result {
                            let has_static_acc = match module.consts.get(*shape) {
                                Some(ConstView::ObjectLiteral(entries)) => {
                                    entries.iter().any(|e| {
                                        matches!(
                                            module.consts.get(e.value),
                                            Some(
                                                ConstView::AccessorPlaceholder
                                                    | ConstView::MethodRef {
                                                        kind: LitMethodKind::Getter
                                                            | LitMethodKind::Setter,
                                                        ..
                                                    }
                                            )
                                        )
                                    })
                                }
                                Some(ConstView::ArrayLiteral(items)) => items.iter().any(|&cid| {
                                    matches!(
                                        module.consts.get(cid),
                                        Some(
                                            ConstView::AccessorPlaceholder
                                                | ConstView::MethodRef {
                                                    kind: LitMethodKind::Getter
                                                        | LitMethodKind::Setter,
                                                    ..
                                                }
                                        )
                                    )
                                }),
                                Some(ConstView::Undefined | ConstView::Null) => false,
                                _ => true,
                            };
                            if has_static_acc {
                                objs_with_own_accessors.insert(r);
                            }
                        }
                    }
                    Op::DefineGetterSetterByValue { obj, .. }
                    | Op::SetObjectWithProto { obj, .. } => {
                        mark_own_accessor_obj(&mut objs_with_own_accessors, *obj);
                    }
                    Op::Call {
                        callee, this, args, ..
                    } => {
                        let pcal = peel_with_lex(*callee);
                        let mname_opt = match module.value(pcal).and_then(|val| match val.def {
                            ValueDef::Inst(li) => module.inst(li).map(|i| &i.op),
                            _ => None,
                        }) {
                            Some(Op::LoadProp { object: lo, name }) => {
                                Some((Some(*lo), module.sym.resolve(*name)))
                            }
                            Some(Op::LoadPropDyn { object: lo, key }) => Some((
                                Some(*lo),
                                const_string_sym(module, peeled.mov(*key))
                                    .and_then(|s| module.sym.resolve(s)),
                            )),
                            _ => None,
                        };
                        let mut clean_obj_builtin_call: Option<&str> = None;
                        if let Some((lo_opt, Some(mname))) = mname_opt {
                            if object_builtin_unmutated
                                && lo_opt.is_some_and(is_object_global_val)
                                && matches!(mname, "defineProperty" | "getOwnPropertyDescriptor")
                            {
                                clean_obj_builtin_call = Some(mname);
                            }
                            if matches!(mname, "defineProperty" | "defineProperties") {
                                if let Some(&a0) = args.first() {
                                    mark_own_accessor_obj(&mut objs_with_own_accessors, a0);
                                }
                            } else if matches!(mname, "__defineGetter__" | "__defineSetter__") {
                                if let Some(lo) = lo_opt {
                                    mark_own_accessor_obj(&mut objs_with_own_accessors, lo);
                                }
                                if let Some(t) = *this {
                                    mark_own_accessor_obj(&mut objs_with_own_accessors, t);
                                }
                                if let Some(&a0) = args.first() {
                                    mark_own_accessor_obj(&mut objs_with_own_accessors, a0);
                                }
                            }
                        }
                        match clean_obj_builtin_call {
                            Some("getOwnPropertyDescriptor") => {}
                            Some("defineProperty") => {
                                for &arg_v in args.iter().skip(3) {
                                    if is_alloc_obj_val(arg_v) {
                                        mark_own_accessor_obj(&mut objs_with_own_accessors, arg_v);
                                    }
                                }
                            }
                            _ => {
                                if let Some(t) = *this
                                    && is_alloc_obj_val(t)
                                {
                                    mark_own_accessor_obj(&mut objs_with_own_accessors, t);
                                }
                                for &arg_v in args {
                                    if is_alloc_obj_val(arg_v) {
                                        mark_own_accessor_obj(&mut objs_with_own_accessors, arg_v);
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
                if object_builtin_unmutated {
                    let writes_obj_method = match &inst.op {
                        Op::StoreProp { object, name, .. }
                        | Op::StoreOwnPropName { object, name, .. }
                        | Op::DefineMethod { object, name, .. } => {
                            (is_global_obj_val(module, peel_with_lex(*object))
                                && module.sym.resolve(*name) == Some("Object"))
                                || (!is_fresh_alloc_val(*object)
                                    && matches!(
                                        module.sym.resolve(*name),
                                        Some("defineProperty" | "getOwnPropertyDescriptor")
                                    ))
                        }
                        Op::StorePropDyn { object, key, .. }
                        | Op::StoreOwnPropDyn { object, key, .. } => {
                            is_global_obj_val(module, peel_with_lex(*object))
                                || (!is_fresh_alloc_val(*object)
                                    && match classify_dyn_prop_key(module, peeled.mov(*key)) {
                                        FieldKey::Named(ksym) => matches!(
                                            module.sym.resolve(ksym),
                                            Some("defineProperty" | "getOwnPropertyDescriptor")
                                        ),
                                        _ => is_object_global_val(*object),
                                    })
                        }
                        Op::DefineGetterSetterByValue { obj, key, .. }
                        | Op::DeleteProp { object: obj, key } => {
                            is_global_obj_val(module, peel_with_lex(*obj))
                                || (!is_fresh_alloc_val(*obj)
                                    && match classify_dyn_prop_key(module, peeled.mov(*key)) {
                                        FieldKey::Named(ksym) => matches!(
                                            module.sym.resolve(ksym),
                                            Some("defineProperty" | "getOwnPropertyDescriptor")
                                        ),
                                        _ => is_object_global_val(*obj),
                                    })
                        }
                        Op::CopyDataProps { dst: obj, .. } | Op::SetObjectWithProto { obj, .. } => {
                            is_global_obj_val(module, peel_with_lex(*obj))
                        }
                        _ => false,
                    };
                    if writes_obj_method {
                        object_builtin_unmutated = false;
                        object_proto_clean = false;
                    }
                }
                if object_builtin_unmutated || object_proto_clean {
                    inst.op.for_each_operand(|ov| {
                        if object_builtin_unmutated && is_object_global_val(ov) {
                            let pov = peel_with_lex(ov);
                            let safe_obj_use = match &inst.op {
                                Op::Mov { src }
                                | Op::CheckCast { val: src, .. }
                                | Op::ThrowUndefinedIfHole { value: src, .. }
                                | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => *src == ov,
                                Op::Compare {
                                    op: CmpOp::InstanceOf,
                                    lhs,
                                    rhs,
                                } => *rhs == ov && !is_object_global_val(*lhs),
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
                                    && this.is_none_or(|t| !is_object_global_val(t))
                                    && args.is_empty() =>
                                {
                                    true
                                }
                                Op::PutLexVar {
                                    slot, value, kind, ..
                                } if *value == ov && *kind != LexEnvKind::Patch => {
                                    let eids = lex_env.env_ids_at(iid);
                                    eids.len() == 1
                                        && !invalid_rec_lex_slots.contains(&(
                                            f_cid,
                                            lex_kind_tag(*kind),
                                            *slot,
                                        ))
                                        && !invalid_patch_rec_slots.contains(&(f_cid, *slot))
                                        && !unsafe_get_lex_slots.contains(&(
                                            f_cid,
                                            lex_kind_tag(*kind),
                                            *slot,
                                        ))
                                        && lex_single_val.get(&(eids[0], *slot)) == Some(&Some(pov))
                                }
                                Op::LoadProp { object, .. } => *object == ov,
                                Op::Call {
                                    callee,
                                    this: Some(t),
                                    args,
                                    kind: CallKind::Direct | CallKind::Dynamic,
                                } if *t == ov
                                    && !is_object_global_val(*callee)
                                    && !args.iter().any(|&a| is_object_global_val(a)) =>
                                {
                                    let pcal = peel_with_lex(*callee);
                                    matches!(
                                        module.value(pcal).and_then(|val| match val.def {
                                            ValueDef::Inst(li) => module.inst(li).map(|i| &i.op),
                                            _ => None,
                                        }),
                                        Some(Op::LoadProp {
                                            object: lo,
                                            name: msym,
                                        }) if is_object_global_val(*lo)
                                            && matches!(
                                                module.sym.resolve(*msym),
                                                Some(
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
                                            )
                                    )
                                }
                                _ => false,
                            };
                            if !safe_obj_use {
                                object_builtin_unmutated = false;
                                object_proto_clean = false;
                            }
                        }
                        if object_proto_clean && is_object_proto_val(ov) {
                            let safe_proto_use = matches!(
                                &inst.op,
                                Op::Mov { src }
                                    | Op::CheckCast { val: src, .. }
                                    | Op::ThrowUndefinedIfHole { value: src, .. }
                                    | Op::ThrowUndefinedIfHoleWithName { value: src, .. }
                                    if *src == ov
                            );
                            if !safe_proto_use {
                                object_proto_clean = false;
                            }
                        }
                    });
                }
                match &inst.op {
                    Op::DefineClass(_) | Op::DefineSendableClass(_) => {
                        if let Some(r) = inst.result {
                            class_seeds.insert(r);
                            val_cls.entry(r).or_default().push(iid);
                        }
                    }
                    Op::AllocArray { shape: _ } => {
                        if let Some(r) = inst.result {
                            array_elems.entry(r).or_default();
                        }
                    }
                    Op::AllocObject { shape } => {
                        if let Some(r) = inst.result {
                            let map = obj_props.entry(r).or_default();
                            if let Some(ConstView::ObjectLiteral(entries)) =
                                module.consts.get(*shape)
                            {
                                for entry in entries {
                                    let Some(ConstView::String(ksym)) =
                                        module.consts.get(entry.key)
                                    else {
                                        continue;
                                    };
                                    // Materialize constant `MethodRef` / `String` values if matched later via LoadConst,
                                    // or inspect `ConstView::ObjectLiteral` directly in helpers.
                                    let _ = (ksym, entry.value, &map);
                                }
                            }
                        }
                    }
                    Op::StorePropIdx {
                        object,
                        index,
                        value,
                    }
                    | Op::StoreOwnPropIdx {
                        object,
                        index,
                        value,
                        ..
                    } => {
                        let po = peel_with_lex(*object);
                        if let Some(elems) = array_elems.get_mut(&po) {
                            elems.push(*value);
                            if let Some(idx) =
                                const_array_index(module, *index).filter(|&i| i < 4096)
                            {
                                array_idx_overrides
                                    .entry(po)
                                    .or_default()
                                    .insert(idx, *value);
                            } else {
                                array_has_dyn_write.insert(po);
                            }
                            let pv = peel_with_lex(*value);
                            if let Some(&(fac_iid, _)) = factory_call_results.get(&pv)
                                && class_decorator_1arg_calls.remove(&fac_iid)
                            {
                                class_decorator_1arg_kinds.remove(&fac_iid);
                                decorator_bookkeeping_calls.insert(fac_iid);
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
                        let po = peel_with_lex(*object);
                        if let Some(elems) = array_elems.get_mut(&po)
                            && let Some(raw_idx) = module
                                .sym
                                .resolve(*name)
                                .filter(|s| !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit()))
                        {
                            elems.push(*value);
                            if let Some(idx) = raw_idx.parse::<usize>().ok().filter(|&i| i < 4096) {
                                array_idx_overrides
                                    .entry(po)
                                    .or_default()
                                    .insert(idx, *value);
                            } else {
                                array_has_dyn_write.insert(po);
                            }
                        }
                        if let Some(props) = obj_props.get_mut(&po) {
                            props.insert(*name, *value);
                        }
                        if is_global_obj_val(module, po) {
                            carrier_insts.push((fid, f_cid, iid));
                        }
                    }
                    Op::StorePropDyn { object, key, value }
                    | Op::StoreOwnPropDyn {
                        object, key, value, ..
                    } => {
                        let po = peel_with_lex(*object);
                        let pkey = peeled.mov(*key);
                        if let Some(elems) = array_elems.get_mut(&po) {
                            let const_idx = const_array_index(module, pkey)
                                .or_else(|| {
                                    const_string_sym(module, pkey)
                                        .and_then(|ks| module.sym.resolve(ks))
                                        .filter(|s| {
                                            !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit())
                                        })
                                        .and_then(|s| s.parse::<usize>().ok())
                                })
                                .filter(|&i| i < 4096);
                            if let Some(idx) = const_idx {
                                elems.push(*value);
                                array_idx_overrides
                                    .entry(po)
                                    .or_default()
                                    .insert(idx, *value);
                            } else {
                                array_has_dyn_write.insert(po);
                            }
                        }
                        if is_global_obj_val(module, po) {
                            if let Some(ksym) = const_string_sym(module, pkey) {
                                if !peeled.is_nullish(module, *value) {
                                    global_may_unknown_cls.insert(ksym);
                                }
                            } else {
                                has_dyn_global_store = true;
                            }
                        }
                    }
                    Op::ArraySpread { dst, .. } | Op::CopyDataProps { dst, .. } => {
                        let pdst = peel_with_lex(*dst);
                        if array_elems.contains_key(&pdst) {
                            array_has_dyn_write.insert(pdst);
                        }
                        if is_global_obj_val(module, pdst) {
                            has_dyn_global_store = true;
                        }
                    }
                    Op::SetObjectWithProto { obj, .. } | Op::DeleteProp { object: obj, .. }
                        if is_global_obj_val(module, peeled.get(*obj)) =>
                    {
                        has_dyn_global_store = true;
                    }
                    Op::DefineMethod {
                        object, name, func, ..
                    } => {
                        let po = peel_with_lex(*object);
                        if let Some(props) = obj_props.get_mut(&po) {
                            props.insert(*name, *func);
                        }
                    }
                    Op::StoreGlobal { .. }
                    | Op::StoreGlobalRecord { .. }
                    | Op::TryStoreGlobal { .. }
                    | Op::TryGetGlobal { .. }
                    | Op::Mov { .. }
                    | Op::ThrowUndefinedIfHole { .. }
                    | Op::ThrowUndefinedIfHoleWithName { .. }
                    | Op::Phi { .. }
                    | Op::LoadModuleVar { .. }
                    | Op::StoreModuleVar { .. } => {
                        carrier_insts.push((fid, f_cid, iid));
                    }
                    Op::LoadProp { .. } | Op::LoadPropDyn { .. } => {
                        if inst.result.is_some()
                            && ns_carriers
                                .resolve_export_lookup(&peeled, module, links, &inst.op)
                                .is_some()
                        {
                            carrier_insts.push((fid, f_cid, iid));
                        }
                    }
                    Op::PutLexVar { kind, .. } | Op::GetLexVar { kind, .. }
                        if *kind != LexEnvKind::Patch =>
                    {
                        carrier_insts.push((fid, f_cid, iid));
                    }
                    Op::Call {
                        callee,
                        this,
                        args,
                        kind: CallKind::Direct | CallKind::Dynamic,
                    } => {
                        let pcal = peel_with_lex(*callee);
                        // Case A: Direct call to an ArkUI decorator or `__decorate`.
                        if let Some(ident) = resolve_sdk_or_helper_ident(
                            &peeled,
                            module,
                            links,
                            &explicit_global_written,
                            &global_func_defs,
                            fid,
                            pcal,
                        ) {
                            if ident == "__decorate" {
                                if args.len() == 2 {
                                    tslib_class_decorate_2arg_calls.insert(iid, args[1]);
                                    tslib_class_decorate_2arg_arrays.insert(iid, args[0]);
                                    carrier_insts.push((fid, f_cid, iid));
                                } else if args.len() >= 3 {
                                    decorator_bookkeeping_calls.insert(iid);
                                }
                                continue;
                            }
                            if let Some((dkind, _)) = classify_arkui_decorator_ident(ident)
                                && this.is_none_or(|t| peeled.is_nullish(module, t))
                            {
                                if dkind == ArkUiDecoratorKind::Type {
                                    decorator_bookkeeping_calls.insert(iid);
                                    if let Some(r) = inst.result {
                                        factory_call_results.insert(
                                            r,
                                            (
                                                iid,
                                                AppliedDecorator {
                                                    kind: dkind,
                                                    factory_args: Some(args.clone()),
                                                },
                                            ),
                                        );
                                    }
                                    continue;
                                }
                                if is_class_decorator_kind(dkind) && args.len() == 1 {
                                    // Tentatively record as 1-arg class decoration (`ObservedV2(Cls)`),
                                    // while also indexing in `factory_call_results` so if `res` is
                                    // later invoked as `Entry(opts)(Cls)` or passed into `__decorate`,
                                    // `iid` demotes cleanly to a bookkeeping factory call.
                                    let a0_peeled = peel_with_lex(args[0]);
                                    let a0_is_plain_opts = matches!(
                                        module.value(a0_peeled).and_then(|v| match v.def {
                                            ValueDef::Inst(ai) => module.inst(ai).map(|i| &i.op),
                                            ValueDef::Const(_) => Some(&Op::LoadGlobalObject),
                                            _ => None,
                                        }),
                                        Some(
                                            Op::AllocObject { .. }
                                                | Op::LoadConst(_)
                                                | Op::LoadGlobalObject
                                        )
                                    );
                                    if a0_is_plain_opts {
                                        decorator_bookkeeping_calls.insert(iid);
                                    } else {
                                        class_decorator_1arg_calls.insert(iid);
                                        class_decorator_1arg_kinds.insert(iid, dkind);
                                        carrier_insts.push((fid, f_cid, iid));
                                    }
                                    if let Some(r) = inst.result {
                                        factory_call_results.insert(
                                            r,
                                            (
                                                iid,
                                                AppliedDecorator {
                                                    kind: dkind,
                                                    factory_args: Some(args.clone()),
                                                },
                                            ),
                                        );
                                    }
                                } else {
                                    // Decorator factory call (`Provider("k")`, `Monitor("a")`, `Entry()`, ...)
                                    // or direct prototype/member decorator call (`Local(Cls.prototype, "x")`).
                                    decorator_bookkeeping_calls.insert(iid);
                                    if let Some(r) = inst.result {
                                        factory_call_results.insert(
                                            r,
                                            (
                                                iid,
                                                AppliedDecorator {
                                                    kind: dkind,
                                                    factory_args: Some(args.clone()),
                                                },
                                            ),
                                        );
                                    }
                                }
                                continue;
                            }
                        }

                        // Case B: Call to a factory-returned decorator `Provider("k")(proto, "x")`
                        // or `Entry({ ... })(Cls)` or `Monitor("a")(proto, "onA", desc)`.
                        if let Some((fac_iid, app_dec)) = factory_call_results.get(&pcal).cloned() {
                            if class_decorator_1arg_calls.remove(&fac_iid) {
                                class_decorator_1arg_kinds.remove(&fac_iid);
                                decorator_bookkeeping_calls.insert(fac_iid);
                            }
                            if is_class_decorator_kind(app_dec.kind) && args.len() == 1 {
                                class_decorator_1arg_calls.insert(iid);
                                class_decorator_1arg_kinds.insert(iid, app_dec.kind);
                                carrier_insts.push((fid, f_cid, iid));
                            } else {
                                decorator_bookkeeping_calls.insert(iid);
                            }
                            continue;
                        }

                        if let Some(t) = this {
                            let pt = peel_with_lex(*t);
                            if array_elems.contains_key(&pt) {
                                array_has_dyn_write.insert(pt);
                            }
                        }
                        for &arg_v in args {
                            let pa = peel_with_lex(arg_v);
                            if array_elems.contains_key(&pa) {
                                array_has_dyn_write.insert(pa);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    const MAX_V2_CARRIER_CLASS_SITES: usize = 32;

    fn merge_v2_class_sites<K: Copy + Eq + std::hash::Hash>(
        map: &mut HashMap<K, Vec<InstId>>,
        saturated: &mut HashSet<K>,
        key: K,
        src_sites: &[InstId],
        src_sat: bool,
    ) -> bool {
        if src_sites.is_empty() && !src_sat {
            return false;
        }
        let dst = map.entry(key).or_default();
        let mut is_sat = saturated.contains(&key);
        let mut changed = false;
        for &s in src_sites {
            if dst.contains(&s) {
                continue;
            }
            if dst.len() < MAX_V2_CARRIER_CLASS_SITES {
                dst.push(s);
                changed = true;
            } else if !is_sat {
                is_sat = true;
                saturated.insert(key);
                changed = true;
            }
        }
        if src_sat && !is_sat {
            saturated.insert(key);
            changed = true;
        }
        changed
    }

    let mut callable_carriers_opt: Option<super::accessors::CallableCarrierIndex> = None;

    if !val_cls.is_empty() {
        let mut unknown_put_lex_cls: HashMap<(ClassId, u8, u16), Vec<InstId>> = HashMap::new();
        let mut saturated_unknown_put_lex_cls: HashSet<(ClassId, u8, u16)> = HashSet::new();
        let mut unknown_put_may_unknown_cls: HashSet<(ClassId, u8, u16)> = HashSet::new();
        let mut rec_slot_lex_cls: HashMap<(ClassId, u8, u16), Vec<InstId>> = HashMap::new();
        let mut saturated_rec_slot_lex_cls: HashSet<(ClassId, u8, u16)> = HashSet::new();
        let mut rec_slot_may_unknown_cls: HashSet<(ClassId, u8, u16)> = HashSet::new();

        let mut stored_lex_slots: HashSet<(u32, u16)> = HashSet::new();
        let mut stored_rec_slots: HashSet<(ClassId, u8, u16)> = HashSet::new();
        let mut unknown_put_rec_slots: HashSet<(ClassId, u8, u16)> = HashSet::new();
        let mut stored_mod_slots: HashSet<ModuleSlotRef> = HashSet::new();
        let mut stored_global_syms: HashSet<Sym> = HashSet::new();
        let mut derived_cls_vals: HashSet<ValueId> = HashSet::new();

        for &(_fid, class_id, iid) in &carrier_insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::PutLexVar {
                    slot, value, kind, ..
                } if *kind != LexEnvKind::Patch && !peeled.is_nullish(module, *value) => {
                    let slot_key = (class_id, lex_kind_tag(*kind), *slot);
                    stored_rec_slots.insert(slot_key);
                    let eids = lex_env.env_ids_at(iid);
                    if eids.is_empty() {
                        unknown_put_rec_slots.insert(slot_key);
                    } else {
                        for &eid in eids {
                            stored_lex_slots.insert((eid, *slot));
                        }
                    }
                }
                Op::StoreModuleVar { index, value } if !peeled.is_nullish(module, *value) => {
                    stored_mod_slots.insert(ModuleSlotRef {
                        class_id,
                        slot: *index,
                    });
                }
                Op::StoreGlobal { name, value }
                | Op::StoreGlobalRecord { name, value, .. }
                | Op::TryStoreGlobal { name, value }
                    if !peeled.is_nullish(module, *value) =>
                {
                    stored_global_syms.insert(*name);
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
                } if is_global_obj_val(module, peeled.get(*object))
                    && !peeled.is_nullish(module, *value) =>
                {
                    stored_global_syms.insert(*name);
                }
                _ => {}
            }
        }

        let mut val_readers: DetHashMap<ValueId, Vec<u32>> = DetHashMap::default();
        let mut lex_readers: DetHashMap<(u32, u16), Vec<u32>> = DetHashMap::default();
        let mut empty_eids_get_readers: DetHashMap<(ClassId, u8, u16), Vec<u32>> =
            DetHashMap::default();
        let mut known_eids_get_readers: DetHashMap<(ClassId, u8, u16), Vec<u32>> =
            DetHashMap::default();
        let mut mod_readers: DetHashMap<ModuleSlotRef, Vec<u32>> = DetHashMap::default();
        let mut global_readers: DetHashMap<Sym, Vec<u32>> = DetHashMap::default();

        let push_reader = |list: &mut Vec<u32>, ci: u32| {
            if list.last() != Some(&ci) {
                list.push(ci);
            }
        };
        let add_val_reader_with_peel =
            |val_readers: &mut DetHashMap<ValueId, Vec<u32>>, v: ValueId, ci: u32| {
                push_reader(val_readers.entry(v).or_default(), ci);
                let pv = peel_with_lex(v);
                if pv != v {
                    push_reader(val_readers.entry(pv).or_default(), ci);
                }
            };

        for (idx_u, &(_fid, class_id, iid)) in carrier_insts.iter().enumerate() {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            let Ok(ci) = u32::try_from(idx_u) else {
                continue;
            };
            match &inst.op {
                Op::Mov { src }
                | Op::ThrowUndefinedIfHole { value: src, .. }
                | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                    push_reader(val_readers.entry(*src).or_default(), ci);
                    if let Some(r) = inst.result
                        && !class_seeds.contains(&r)
                    {
                        derived_cls_vals.insert(r);
                    }
                }
                Op::Phi { entries } => {
                    if let Some(r) = inst.result {
                        for entry in entries {
                            if entry.value != r {
                                push_reader(val_readers.entry(entry.value).or_default(), ci);
                            }
                        }
                        if !class_seeds.contains(&r) {
                            if entries.is_empty() {
                                may_unknown_cls.insert(r);
                            } else {
                                derived_cls_vals.insert(r);
                            }
                        }
                    }
                }
                Op::PutLexVar { value, kind, .. } if *kind != LexEnvKind::Patch => {
                    add_val_reader_with_peel(&mut val_readers, *value, ci);
                }
                Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                    let eids = lex_env.env_ids_at(iid);
                    let slot_key = (class_id, lex_kind_tag(*kind), *slot);
                    if eids.is_empty() {
                        push_reader(empty_eids_get_readers.entry(slot_key).or_default(), ci);
                        if let Some(r) = inst.result
                            && !class_seeds.contains(&r)
                        {
                            derived_cls_vals.insert(r);
                            if !stored_rec_slots.contains(&slot_key) {
                                may_unknown_cls.insert(r);
                            }
                        }
                    } else {
                        for &eid in eids {
                            push_reader(lex_readers.entry((eid, *slot)).or_default(), ci);
                        }
                        push_reader(known_eids_get_readers.entry(slot_key).or_default(), ci);
                        if let Some(r) = inst.result
                            && !class_seeds.contains(&r)
                        {
                            derived_cls_vals.insert(r);
                            if eids
                                .iter()
                                .any(|&eid| !stored_lex_slots.contains(&(eid, *slot)))
                                && !unknown_put_rec_slots.contains(&slot_key)
                            {
                                may_unknown_cls.insert(r);
                            }
                        }
                    }
                }
                Op::StoreModuleVar { value, .. } => {
                    add_val_reader_with_peel(&mut val_readers, *value, ci);
                }
                Op::LoadModuleVar { index, kind } => {
                    if kind.is_local() {
                        let sr = ModuleSlotRef {
                            class_id,
                            slot: *index,
                        };
                        push_reader(mod_readers.entry(sr).or_default(), ci);
                        if let Some(r) = inst.result
                            && !class_seeds.contains(&r)
                        {
                            derived_cls_vals.insert(r);
                            if !stored_mod_slots.contains(&sr) {
                                may_unknown_cls.insert(r);
                            }
                        }
                    } else if let Some(t) = links.external_load(class_id, *index) {
                        for &sr in &t.slots {
                            push_reader(mod_readers.entry(sr).or_default(), ci);
                        }
                        if let Some(r) = inst.result
                            && !class_seeds.contains(&r)
                        {
                            if t.unresolved_external
                                || !t.external_imports.is_empty()
                                || !t.namespace_classes.is_empty()
                                || t.slots.is_empty()
                                || t.slots.iter().any(|sr| !stored_mod_slots.contains(sr))
                            {
                                may_unknown_cls.insert(r);
                            }
                            derived_cls_vals.insert(r);
                        }
                    } else if let Some(r) = inst.result
                        && !class_seeds.contains(&r)
                    {
                        may_unknown_cls.insert(r);
                    }
                }
                Op::LoadProp { .. } | Op::LoadPropDyn { .. } => {
                    if let Some(r) = inst.result {
                        if let Some(lu) =
                            ns_carriers.resolve_export_lookup(&peeled, module, links, &inst.op)
                        {
                            for &sr in lu.slots.as_slice() {
                                push_reader(mod_readers.entry(sr).or_default(), ci);
                            }
                            if !class_seeds.contains(&r) {
                                derived_cls_vals.insert(r);
                                if lu.ext_unresolved
                                    || lu.slots.iter().any(|sr| !stored_mod_slots.contains(sr))
                                {
                                    may_unknown_cls.insert(r);
                                }
                            }
                        } else if !class_seeds.contains(&r) {
                            may_unknown_cls.insert(r);
                        }
                    }
                }
                Op::StoreGlobal { value, .. }
                | Op::StoreGlobalRecord { value, .. }
                | Op::TryStoreGlobal { value, .. } => {
                    add_val_reader_with_peel(&mut val_readers, *value, ci);
                }
                Op::StoreProp { object, value, .. }
                | Op::StoreOwnPropName { object, value, .. }
                    if is_global_obj_val(module, peeled.get(*object)) =>
                {
                    add_val_reader_with_peel(&mut val_readers, *value, ci);
                }
                Op::TryGetGlobal { name, .. } => {
                    push_reader(global_readers.entry(*name).or_default(), ci);
                    if let Some(r) = inst.result
                        && !class_seeds.contains(&r)
                    {
                        derived_cls_vals.insert(r);
                        if has_dyn_global_store
                            || global_may_unknown_cls.contains(name)
                            || !stored_global_syms.contains(name)
                        {
                            may_unknown_cls.insert(r);
                        }
                    }
                }
                Op::Call { args, .. } if class_decorator_1arg_calls.contains(&iid) => {
                    if let [arg0] = args.as_slice() {
                        add_val_reader_with_peel(&mut val_readers, *arg0, ci);
                    }
                    if let Some(r) = inst.result
                        && !class_seeds.contains(&r)
                    {
                        derived_cls_vals.insert(r);
                    }
                }
                Op::Call { args, .. } => {
                    let dec_src =
                        tslib_class_decorate_2arg_calls
                            .get(&iid)
                            .copied()
                            .or_else(|| {
                                class_decorator_1arg_calls
                                    .contains(&iid)
                                    .then(|| args.first().copied())
                                    .flatten()
                            });
                    if let Some(cls_arg) = dec_src {
                        add_val_reader_with_peel(&mut val_readers, cls_arg, ci);
                        if let Some(r) = inst.result
                            && !class_seeds.contains(&r)
                        {
                            derived_cls_vals.insert(r);
                        }
                    }
                }
                _ => {}
            }
        }

        let callable_carriers = super::accessors::CallableCarrierIndex::build(
            &peeled,
            module,
            links,
            lex_env,
            &ns_carriers,
            None,
            true,
        );
        let mut ret_hub = super::accessors::CallReturnClassHub::build(
            &peeled,
            module,
            &callable_carriers,
            &|iid| {
                class_decorator_1arg_calls.contains(&iid)
                    || tslib_class_decorate_2arg_calls.contains_key(&iid)
            },
            None,
            true,
        );
        ret_hub.register_derived_calls(
            &class_seeds,
            &mut derived_cls_vals,
            None,
            &mut may_unknown_cls,
        );
        let mut call_wl = Worklist::<u32>::with_domain(ret_hub.call_nodes.len());

        let val_is_may_unknown_cls = |may_unk: &HashSet<ValueId>, v: ValueId| -> bool {
            if peeled.is_nullish(module, v) || class_seeds.contains(&v) {
                return false;
            }
            let pv = peeled.get(v);
            if peeled.is_nullish(module, pv) || class_seeds.contains(&pv) {
                return false;
            }
            if may_unk.contains(&v) || may_unk.contains(&pv) {
                return true;
            }
            !derived_cls_vals.contains(&v) && !derived_cls_vals.contains(&pv)
        };

        if !ret_hub.is_empty() {
            ret_hub.seed_initial_returns(
                &peeled,
                module,
                &val_cls,
                &saturated_val_cls,
                &|v| val_is_may_unknown_cls(&may_unknown_cls, v),
                &mut call_wl,
            );
        }

        let mut worklist = Worklist::<u32>::with_domain(carrier_insts.len());
        for idx_u in 0..carrier_insts.len() {
            if let Ok(ci) = u32::try_from(idx_u) {
                worklist.push(ci);
            }
        }

        let notify_val_changed =
            |v: ValueId,
             val_readers: &DetHashMap<ValueId, Vec<u32>>,
             wl: &mut Worklist<u32>,
             ret_hub: &mut super::accessors::CallReturnClassHub,
             call_wl: &mut Worklist<u32>,
             val_cls: &HashMap<ValueId, Vec<InstId>>,
             saturated_val_cls: &HashSet<ValueId>,
             may_unknown_cls: &HashSet<ValueId>| {
                if let Some(readers) = val_readers.get(&v) {
                    wl.extend(readers.iter().copied());
                }
                if !ret_hub.is_empty() {
                    ret_hub.on_val_changed(
                        &peeled,
                        module,
                        v,
                        val_cls,
                        saturated_val_cls,
                        &|u| val_is_may_unknown_cls(may_unknown_cls, u),
                        call_wl,
                    );
                }
            };

        for pass in 0..2u8 {
            if pass == 1 {
                let mut ungrounded: Vec<ValueId> = derived_cls_vals
                    .iter()
                    .copied()
                    .filter(|v| {
                        !val_cls.contains_key(v)
                            && !saturated_val_cls.contains(v)
                            && !may_unknown_cls.contains(v)
                    })
                    .collect();
                if ungrounded.is_empty() {
                    break;
                }
                ungrounded.sort_unstable_by_key(|v| v.raw());
                for v in ungrounded {
                    may_unknown_cls.insert(v);
                    notify_val_changed(
                        v,
                        &val_readers,
                        &mut worklist,
                        &mut ret_hub,
                        &mut call_wl,
                        &val_cls,
                        &saturated_val_cls,
                        &may_unknown_cls,
                    );
                }
                if worklist.is_empty() && call_wl.is_empty() {
                    break;
                }
            }
            loop {
                while let Some(ci) = worklist.pop() {
                    let Some(&(_fid, class_id, iid)) = carrier_insts.get(ci as usize) else {
                        continue;
                    };
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::Mov { src }
                        | Op::ThrowUndefinedIfHole { value: src, .. }
                        | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                            if let Some(r) = inst.result {
                                let src_sat = saturated_val_cls.contains(src);
                                let mut changed = if let Some(cs) = val_cls.get(src).cloned() {
                                    merge_v2_class_sites(
                                        &mut val_cls,
                                        &mut saturated_val_cls,
                                        r,
                                        &cs,
                                        src_sat,
                                    )
                                } else if src_sat {
                                    merge_v2_class_sites(
                                        &mut val_cls,
                                        &mut saturated_val_cls,
                                        r,
                                        &[],
                                        true,
                                    )
                                } else {
                                    false
                                };
                                if !class_seeds.contains(&r)
                                    && val_is_may_unknown_cls(&may_unknown_cls, *src)
                                {
                                    changed |= may_unknown_cls.insert(r);
                                }
                                if changed {
                                    notify_val_changed(
                                        r,
                                        &val_readers,
                                        &mut worklist,
                                        &mut ret_hub,
                                        &mut call_wl,
                                        &val_cls,
                                        &saturated_val_cls,
                                        &may_unknown_cls,
                                    );
                                }
                            }
                        }
                        Op::Phi { entries } => {
                            if let Some(r) = inst.result {
                                let mut acc = Vec::new();
                                let mut acc_sat = false;
                                let mut acc_unk = entries.is_empty();
                                for entry in entries {
                                    if entry.value == r {
                                        continue;
                                    }
                                    acc_sat |= saturated_val_cls.contains(&entry.value);
                                    acc_unk |=
                                        val_is_may_unknown_cls(&may_unknown_cls, entry.value);
                                    if let Some(cs) = val_cls.get(&entry.value) {
                                        for &c in cs {
                                            if acc.contains(&c) {
                                                continue;
                                            }
                                            if acc.len() < MAX_V2_CARRIER_CLASS_SITES {
                                                acc.push(c);
                                            } else {
                                                acc_sat = true;
                                            }
                                        }
                                    }
                                }
                                let mut changed = false;
                                if !acc.is_empty() || acc_sat {
                                    changed |= merge_v2_class_sites(
                                        &mut val_cls,
                                        &mut saturated_val_cls,
                                        r,
                                        &acc,
                                        acc_sat,
                                    );
                                }
                                if !class_seeds.contains(&r) && acc_unk {
                                    changed |= may_unknown_cls.insert(r);
                                }
                                if changed {
                                    notify_val_changed(
                                        r,
                                        &val_readers,
                                        &mut worklist,
                                        &mut ret_hub,
                                        &mut call_wl,
                                        &val_cls,
                                        &saturated_val_cls,
                                        &may_unknown_cls,
                                    );
                                }
                            }
                        }
                        Op::PutLexVar {
                            slot, value, kind, ..
                        } if *kind != LexEnvKind::Patch => {
                            if peeled.is_nullish(module, *value) {
                                continue;
                            }
                            let pv = peel_with_lex(*value);
                            let v_sat = saturated_val_cls.contains(value)
                                || saturated_val_cls.contains(&pv);
                            let v_unk = val_is_may_unknown_cls(&may_unknown_cls, *value)
                                || val_is_may_unknown_cls(&may_unknown_cls, pv);
                            let cs_opt = val_cls.get(value).or_else(|| val_cls.get(&pv)).cloned();
                            let eids = lex_env.env_ids_at(iid);
                            let slot_key = (class_id, lex_kind_tag(*kind), *slot);

                            let mut rec_changed = false;
                            if cs_opt.is_some() || v_sat {
                                rec_changed |= merge_v2_class_sites(
                                    &mut rec_slot_lex_cls,
                                    &mut saturated_rec_slot_lex_cls,
                                    slot_key,
                                    cs_opt.as_deref().unwrap_or(&[]),
                                    v_sat,
                                );
                            }
                            if v_unk {
                                rec_changed |= rec_slot_may_unknown_cls.insert(slot_key);
                            }
                            if rec_changed
                                && let Some(readers) = empty_eids_get_readers.get(&slot_key)
                            {
                                worklist.extend(readers.iter().copied());
                            }

                            if eids.is_empty() {
                                let mut u_changed = false;
                                if cs_opt.is_some() || v_sat {
                                    u_changed |= merge_v2_class_sites(
                                        &mut unknown_put_lex_cls,
                                        &mut saturated_unknown_put_lex_cls,
                                        slot_key,
                                        cs_opt.as_deref().unwrap_or(&[]),
                                        v_sat,
                                    );
                                }
                                if v_unk {
                                    u_changed |= unknown_put_may_unknown_cls.insert(slot_key);
                                }
                                if u_changed
                                    && let Some(readers) = known_eids_get_readers.get(&slot_key)
                                {
                                    worklist.extend(readers.iter().copied());
                                }
                            } else {
                                for &eid in eids {
                                    let key = (eid, *slot);
                                    let mut s_changed = false;
                                    if cs_opt.is_some() || v_sat {
                                        s_changed |= merge_v2_class_sites(
                                            &mut lex_cls,
                                            &mut saturated_lex_cls,
                                            key,
                                            cs_opt.as_deref().unwrap_or(&[]),
                                            v_sat,
                                        );
                                    }
                                    if v_unk {
                                        s_changed |= lex_may_unknown_cls.insert(key);
                                    }
                                    if s_changed && let Some(readers) = lex_readers.get(&key) {
                                        worklist.extend(readers.iter().copied());
                                    }
                                }
                            }
                        }
                        Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                            if let Some(r) = inst.result {
                                let eids = lex_env.env_ids_at(iid);
                                let slot_key = (class_id, lex_kind_tag(*kind), *slot);
                                let mut changed = false;
                                if eids.is_empty() {
                                    let a_sat = saturated_rec_slot_lex_cls.contains(&slot_key);
                                    if let Some(cs) = rec_slot_lex_cls.get(&slot_key).cloned() {
                                        changed |= merge_v2_class_sites(
                                            &mut val_cls,
                                            &mut saturated_val_cls,
                                            r,
                                            &cs,
                                            a_sat,
                                        );
                                    } else if a_sat {
                                        changed |= merge_v2_class_sites(
                                            &mut val_cls,
                                            &mut saturated_val_cls,
                                            r,
                                            &[],
                                            true,
                                        );
                                    }
                                    if !class_seeds.contains(&r)
                                        && (rec_slot_may_unknown_cls.contains(&slot_key)
                                            || !stored_rec_slots.contains(&slot_key))
                                    {
                                        changed |= may_unknown_cls.insert(r);
                                    }
                                } else {
                                    for &eid in eids {
                                        let key = (eid, *slot);
                                        let l_sat = saturated_lex_cls.contains(&key);
                                        if let Some(cs) = lex_cls.get(&key).cloned() {
                                            changed |= merge_v2_class_sites(
                                                &mut val_cls,
                                                &mut saturated_val_cls,
                                                r,
                                                &cs,
                                                l_sat,
                                            );
                                        } else if l_sat {
                                            changed |= merge_v2_class_sites(
                                                &mut val_cls,
                                                &mut saturated_val_cls,
                                                r,
                                                &[],
                                                true,
                                            );
                                        }
                                    }
                                    let u_sat = saturated_unknown_put_lex_cls.contains(&slot_key);
                                    if let Some(cs) = unknown_put_lex_cls.get(&slot_key).cloned() {
                                        changed |= merge_v2_class_sites(
                                            &mut val_cls,
                                            &mut saturated_val_cls,
                                            r,
                                            &cs,
                                            u_sat,
                                        );
                                    } else if u_sat {
                                        changed |= merge_v2_class_sites(
                                            &mut val_cls,
                                            &mut saturated_val_cls,
                                            r,
                                            &[],
                                            true,
                                        );
                                    }
                                    let unk_has_put = unknown_put_rec_slots.contains(&slot_key);
                                    if !class_seeds.contains(&r)
                                        && (unknown_put_may_unknown_cls.contains(&slot_key)
                                            || eids.iter().any(|&eid| {
                                                lex_may_unknown_cls.contains(&(eid, *slot))
                                                    || (!stored_lex_slots.contains(&(eid, *slot))
                                                        && !unk_has_put)
                                            }))
                                    {
                                        changed |= may_unknown_cls.insert(r);
                                    }
                                }
                                if changed {
                                    notify_val_changed(
                                        r,
                                        &val_readers,
                                        &mut worklist,
                                        &mut ret_hub,
                                        &mut call_wl,
                                        &val_cls,
                                        &saturated_val_cls,
                                        &may_unknown_cls,
                                    );
                                }
                            }
                        }
                        Op::StoreModuleVar { index, value } => {
                            if peeled.is_nullish(module, *value) {
                                continue;
                            }
                            let pv = peel_with_lex(*value);
                            let v_sat = saturated_val_cls.contains(value)
                                || saturated_val_cls.contains(&pv);
                            let v_unk = val_is_may_unknown_cls(&may_unknown_cls, *value)
                                || val_is_may_unknown_cls(&may_unknown_cls, pv);
                            let sr = ModuleSlotRef {
                                class_id,
                                slot: *index,
                            };
                            let mut changed = if let Some(cs) =
                                val_cls.get(value).or_else(|| val_cls.get(&pv)).cloned()
                            {
                                merge_v2_class_sites(
                                    &mut mod_cls,
                                    &mut saturated_mod_cls,
                                    sr,
                                    &cs,
                                    v_sat,
                                )
                            } else if v_sat {
                                merge_v2_class_sites(
                                    &mut mod_cls,
                                    &mut saturated_mod_cls,
                                    sr,
                                    &[],
                                    true,
                                )
                            } else {
                                false
                            };
                            if v_unk {
                                changed |= mod_may_unknown_cls.insert(sr);
                            }
                            if changed && let Some(readers) = mod_readers.get(&sr) {
                                worklist.extend(readers.iter().copied());
                            }
                        }
                        Op::LoadModuleVar { index, kind } => {
                            if let Some(r) = inst.result {
                                let mut changed = false;
                                if kind.is_local() {
                                    let sr = ModuleSlotRef {
                                        class_id,
                                        slot: *index,
                                    };
                                    let m_sat = saturated_mod_cls.contains(&sr);
                                    if let Some(cs) = mod_cls.get(&sr).cloned() {
                                        changed |= merge_v2_class_sites(
                                            &mut val_cls,
                                            &mut saturated_val_cls,
                                            r,
                                            &cs,
                                            m_sat,
                                        );
                                    } else if m_sat {
                                        changed |= merge_v2_class_sites(
                                            &mut val_cls,
                                            &mut saturated_val_cls,
                                            r,
                                            &[],
                                            true,
                                        );
                                    }
                                    if !class_seeds.contains(&r)
                                        && (mod_may_unknown_cls.contains(&sr)
                                            || !stored_mod_slots.contains(&sr))
                                    {
                                        changed |= may_unknown_cls.insert(r);
                                    }
                                } else if let Some(t) = links.external_load(class_id, *index) {
                                    for sr in &t.slots {
                                        let m_sat = saturated_mod_cls.contains(sr);
                                        if let Some(cs) = mod_cls.get(sr).cloned() {
                                            changed |= merge_v2_class_sites(
                                                &mut val_cls,
                                                &mut saturated_val_cls,
                                                r,
                                                &cs,
                                                m_sat,
                                            );
                                        } else if m_sat {
                                            changed |= merge_v2_class_sites(
                                                &mut val_cls,
                                                &mut saturated_val_cls,
                                                r,
                                                &[],
                                                true,
                                            );
                                        }
                                    }
                                    if !class_seeds.contains(&r)
                                        && (t.unresolved_external
                                            || !t.external_imports.is_empty()
                                            || !t.namespace_classes.is_empty()
                                            || t.slots.is_empty()
                                            || t.slots.iter().any(|sr| {
                                                mod_may_unknown_cls.contains(sr)
                                                    || !stored_mod_slots.contains(sr)
                                            }))
                                    {
                                        changed |= may_unknown_cls.insert(r);
                                    }
                                } else if !class_seeds.contains(&r) {
                                    changed |= may_unknown_cls.insert(r);
                                }
                                if changed {
                                    notify_val_changed(
                                        r,
                                        &val_readers,
                                        &mut worklist,
                                        &mut ret_hub,
                                        &mut call_wl,
                                        &val_cls,
                                        &saturated_val_cls,
                                        &may_unknown_cls,
                                    );
                                }
                            }
                        }
                        Op::LoadProp { .. } | Op::LoadPropDyn { .. } => {
                            if let Some(r) = inst.result {
                                let mut changed = false;
                                if let Some(lu) = ns_carriers
                                    .resolve_export_lookup(&peeled, module, links, &inst.op)
                                {
                                    for sr in lu.slots.as_slice() {
                                        let m_sat = saturated_mod_cls.contains(sr);
                                        if let Some(cs) = mod_cls.get(sr).cloned() {
                                            changed |= merge_v2_class_sites(
                                                &mut val_cls,
                                                &mut saturated_val_cls,
                                                r,
                                                &cs,
                                                m_sat,
                                            );
                                        } else if m_sat {
                                            changed |= merge_v2_class_sites(
                                                &mut val_cls,
                                                &mut saturated_val_cls,
                                                r,
                                                &[],
                                                true,
                                            );
                                        }
                                    }
                                    if !class_seeds.contains(&r)
                                        && (lu.ext_unresolved
                                            || lu.slots.iter().any(|sr| {
                                                mod_may_unknown_cls.contains(sr)
                                                    || !stored_mod_slots.contains(sr)
                                            }))
                                    {
                                        changed |= may_unknown_cls.insert(r);
                                    }
                                } else if !class_seeds.contains(&r) {
                                    changed |= may_unknown_cls.insert(r);
                                }
                                if changed {
                                    notify_val_changed(
                                        r,
                                        &val_readers,
                                        &mut worklist,
                                        &mut ret_hub,
                                        &mut call_wl,
                                        &val_cls,
                                        &saturated_val_cls,
                                        &may_unknown_cls,
                                    );
                                }
                            }
                        }
                        Op::StoreGlobal { name, value }
                        | Op::StoreGlobalRecord { name, value, .. }
                        | Op::TryStoreGlobal { name, value } => {
                            if peeled.is_nullish(module, *value) {
                                continue;
                            }
                            let pv = peel_with_lex(*value);
                            let v_sat = saturated_val_cls.contains(value)
                                || saturated_val_cls.contains(&pv);
                            let v_unk = val_is_may_unknown_cls(&may_unknown_cls, *value)
                                || val_is_may_unknown_cls(&may_unknown_cls, pv);
                            let mut changed = if let Some(cs) =
                                val_cls.get(value).or_else(|| val_cls.get(&pv)).cloned()
                            {
                                merge_v2_class_sites(
                                    &mut global_cls,
                                    &mut saturated_global_cls,
                                    *name,
                                    &cs,
                                    v_sat,
                                )
                            } else if v_sat {
                                merge_v2_class_sites(
                                    &mut global_cls,
                                    &mut saturated_global_cls,
                                    *name,
                                    &[],
                                    true,
                                )
                            } else {
                                false
                            };
                            if v_unk {
                                changed |= global_may_unknown_cls.insert(*name);
                            }
                            if changed && let Some(readers) = global_readers.get(name) {
                                worklist.extend(readers.iter().copied());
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
                        } if is_global_obj_val(module, peeled.get(*object)) => {
                            if peeled.is_nullish(module, *value) {
                                continue;
                            }
                            let pv = peel_with_lex(*value);
                            let v_sat = saturated_val_cls.contains(value)
                                || saturated_val_cls.contains(&pv);
                            let v_unk = val_is_may_unknown_cls(&may_unknown_cls, *value)
                                || val_is_may_unknown_cls(&may_unknown_cls, pv);
                            let mut changed = if let Some(cs) =
                                val_cls.get(value).or_else(|| val_cls.get(&pv)).cloned()
                            {
                                merge_v2_class_sites(
                                    &mut global_cls,
                                    &mut saturated_global_cls,
                                    *name,
                                    &cs,
                                    v_sat,
                                )
                            } else if v_sat {
                                merge_v2_class_sites(
                                    &mut global_cls,
                                    &mut saturated_global_cls,
                                    *name,
                                    &[],
                                    true,
                                )
                            } else {
                                false
                            };
                            if v_unk {
                                changed |= global_may_unknown_cls.insert(*name);
                            }
                            if changed && let Some(readers) = global_readers.get(name) {
                                worklist.extend(readers.iter().copied());
                            }
                        }
                        Op::TryGetGlobal { name, .. } => {
                            if let Some(r) = inst.result {
                                let g_sat = saturated_global_cls.contains(name);
                                let mut changed = if let Some(cs) = global_cls.get(name).cloned() {
                                    merge_v2_class_sites(
                                        &mut val_cls,
                                        &mut saturated_val_cls,
                                        r,
                                        &cs,
                                        g_sat,
                                    )
                                } else if g_sat {
                                    merge_v2_class_sites(
                                        &mut val_cls,
                                        &mut saturated_val_cls,
                                        r,
                                        &[],
                                        true,
                                    )
                                } else {
                                    false
                                };
                                if !class_seeds.contains(&r)
                                    && (has_dyn_global_store
                                        || global_may_unknown_cls.contains(name)
                                        || !stored_global_syms.contains(name))
                                {
                                    changed |= may_unknown_cls.insert(r);
                                }
                                if changed {
                                    notify_val_changed(
                                        r,
                                        &val_readers,
                                        &mut worklist,
                                        &mut ret_hub,
                                        &mut call_wl,
                                        &val_cls,
                                        &saturated_val_cls,
                                        &may_unknown_cls,
                                    );
                                }
                            }
                        }
                        Op::Call { args, .. } if class_decorator_1arg_calls.contains(&iid) => {
                            if let Some(r) = inst.result
                                && let [arg0] = args.as_slice()
                            {
                                let pa0 = peel_with_lex(*arg0);
                                let a_sat = saturated_val_cls.contains(arg0)
                                    || saturated_val_cls.contains(&pa0);
                                let mut changed = if let Some(cs) =
                                    val_cls.get(arg0).or_else(|| val_cls.get(&pa0)).cloned()
                                {
                                    merge_v2_class_sites(
                                        &mut val_cls,
                                        &mut saturated_val_cls,
                                        r,
                                        &cs,
                                        a_sat,
                                    )
                                } else if a_sat {
                                    merge_v2_class_sites(
                                        &mut val_cls,
                                        &mut saturated_val_cls,
                                        r,
                                        &[],
                                        true,
                                    )
                                } else {
                                    false
                                };
                                if !class_seeds.contains(&r)
                                    && (val_is_may_unknown_cls(&may_unknown_cls, *arg0)
                                        || val_is_may_unknown_cls(&may_unknown_cls, pa0))
                                {
                                    changed |= may_unknown_cls.insert(r);
                                }
                                if changed {
                                    notify_val_changed(
                                        r,
                                        &val_readers,
                                        &mut worklist,
                                        &mut ret_hub,
                                        &mut call_wl,
                                        &val_cls,
                                        &saturated_val_cls,
                                        &may_unknown_cls,
                                    );
                                }
                            }
                        }
                        Op::Call { args, .. } => {
                            let dec_src = tslib_class_decorate_2arg_calls
                                .get(&iid)
                                .copied()
                                .or_else(|| {
                                    class_decorator_1arg_calls
                                        .contains(&iid)
                                        .then(|| args.first().copied())
                                        .flatten()
                                });
                            if let Some(cls_arg) = dec_src
                                && let Some(r) = inst.result
                            {
                                let pca = peel_with_lex(cls_arg);
                                let a_sat = saturated_val_cls.contains(&cls_arg)
                                    || saturated_val_cls.contains(&pca);
                                let mut changed = if let Some(cs) =
                                    val_cls.get(&cls_arg).or_else(|| val_cls.get(&pca)).cloned()
                                {
                                    merge_v2_class_sites(
                                        &mut val_cls,
                                        &mut saturated_val_cls,
                                        r,
                                        &cs,
                                        a_sat,
                                    )
                                } else if a_sat {
                                    merge_v2_class_sites(
                                        &mut val_cls,
                                        &mut saturated_val_cls,
                                        r,
                                        &[],
                                        true,
                                    )
                                } else {
                                    false
                                };
                                if !class_seeds.contains(&r)
                                    && (val_is_may_unknown_cls(&may_unknown_cls, cls_arg)
                                        || val_is_may_unknown_cls(&may_unknown_cls, pca))
                                {
                                    changed |= may_unknown_cls.insert(r);
                                }
                                if changed {
                                    notify_val_changed(
                                        r,
                                        &val_readers,
                                        &mut worklist,
                                        &mut ret_hub,
                                        &mut call_wl,
                                        &val_cls,
                                        &saturated_val_cls,
                                        &may_unknown_cls,
                                    );
                                }
                            }
                        }
                        _ => {}
                    }
                }
                let Some(call_idx) = call_wl.pop() else {
                    break;
                };
                if let Some(call_res) = ret_hub.eval_call(
                    call_idx,
                    &class_seeds,
                    &mut val_cls,
                    &mut saturated_val_cls,
                    &mut may_unknown_cls,
                ) {
                    notify_val_changed(
                        call_res,
                        &val_readers,
                        &mut worklist,
                        &mut ret_hub,
                        &mut call_wl,
                        &val_cls,
                        &saturated_val_cls,
                        &may_unknown_cls,
                    );
                }
            }
        }
        callable_carriers_opt = Some(callable_carriers);
    }

    let is_v2_cls_uncertain = |v: ValueId, pv: ValueId| -> bool {
        saturated_val_cls.contains(&v)
            || saturated_val_cls.contains(&pv)
            || may_unknown_cls.contains(&v)
            || may_unknown_cls.contains(&pv)
    };

    // Build exact and conservative prototype carrier maps across SSA, lexical, and module slots.
    let proto_to_cls: HashMap<ValueId, InstId> = super::accessors::build_proto_maps(
        &peeled,
        module,
        links,
        lex_env,
        &ns_carriers,
        &val_cls,
        &saturated_val_cls,
        &may_unknown_cls,
        None,
        true,
    )
    .exact;

    // Pre-index prototype method attachments once in deterministic instruction order
    // so `resolved_monitor_funcs` merges literal + prototype methods in `O(|methods|)`
    // without rescanning all module functions per monitored class (`#166`).
    let mut proto_method_stores: HashMap<InstId, BTreeMap<Sym, Vec<FuncId>>> = HashMap::new();
    if !proto_to_cls.is_empty() {
        for fd in &module.functions {
            if fd.blocks.is_empty() || fd.role == erek_ir::FuncRole::SyntheticHarness {
                continue;
            }
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::DefineMethod {
                            object, name, func, ..
                        }
                        | Op::StoreProp {
                            object,
                            name,
                            value: func,
                        }
                        | Op::StoreOwnPropName {
                            object,
                            name,
                            value: func,
                            ..
                        } => {
                            let pobj = peeled.mov(*object);
                            if let Some(&cls_site) =
                                proto_to_cls.get(object).or_else(|| proto_to_cls.get(&pobj))
                                && !module
                                    .sym
                                    .resolve(*name)
                                    .is_some_and(|s| s.starts_with(OHOS_V2_SYNTH_MON_PREFIX))
                                && let Some(mfid) = peel_closure_func_with_policy(
                                    module,
                                    peeled.mov(*func),
                                    CarrierPolicy::METHOD_OR_CLOSURE,
                                )
                                && !matches!(
                                    module.func(mfid).map(|f| f.kind),
                                    Some(FunctionKind::Getter | FunctionKind::Setter)
                                )
                            {
                                let list = proto_method_stores
                                    .entry(cls_site)
                                    .or_default()
                                    .entry(*name)
                                    .or_default();
                                if !list.contains(&mfid) {
                                    list.push(mfid);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    let const_strings: std::cell::OnceCell<ConstStringAnalysis> = std::cell::OnceCell::new();
    let resolve_str_sym = |v: ValueId| -> Option<Sym> {
        let pv = peeled.mov(v);
        if let Some(s) = const_string_sym(module, pv) {
            return Some(s);
        }
        const_strings
            .get_or_init(|| {
                let empty_super = HashMap::new();
                let empty_acc = HashMap::new();
                ConstStringAnalysis::build_with_lex_env(
                    module,
                    links,
                    lex_env,
                    &empty_super,
                    &empty_acc,
                    &class_decorator_1arg_calls,
                )
            })
            .const_string_sym(module, pv)
    };

    let mut cls_owner_cid: HashMap<InstId, ClassId> = HashMap::new();
    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.blocks.is_empty() || fd.role == erek_ir::FuncRole::SyntheticHarness {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                if matches!(
                    module.inst(iid).map(|i| &i.op),
                    Some(Op::DefineClass(_) | Op::DefineSendableClass(_))
                ) {
                    cls_owner_cid.insert(iid, f_cid);
                }
            }
        }
    }

    let resolve_decorator_elem = |in_func: FuncId, elem_val: ValueId| -> Option<AppliedDecorator> {
        let pv = peel_with_lex(elem_val);
        if let Some((_, dec)) = factory_call_results.get(&pv) {
            return Some(dec.clone());
        }
        let ident = resolve_sdk_or_helper_ident(
            &peeled,
            module,
            links,
            &explicit_global_written,
            &global_func_defs,
            in_func,
            pv,
        )?;
        let (kind, _) = classify_arkui_decorator_ident(ident)?;
        Some(AppliedDecorator {
            kind,
            factory_args: None,
        })
    };

    // Classify decorated classes (`observed_model_classes`, `view_decorated_classes`).
    let mut observed_model_classes: BTreeSet<InstId> = BTreeSet::new();
    let mut view_decorated_classes: BTreeSet<InstId> = BTreeSet::new();
    let mut clean_tslib_class_decorate_calls: BTreeMap<InstId, ValueId> = BTreeMap::new();
    for (&dec_iid, &dkind) in &class_decorator_1arg_kinds {
        if let Some(Op::Call { args, .. }) = module.inst(dec_iid).map(|i| &i.op)
            && let [arg0] = args.as_slice()
        {
            let pa0 = peel_with_lex(*arg0);
            if let Some(cs) = val_cls.get(arg0).or_else(|| val_cls.get(&pa0)) {
                for &c in cs {
                    if matches!(
                        dkind,
                        ArkUiDecoratorKind::Observed | ArkUiDecoratorKind::ObservedV2
                    ) {
                        observed_model_classes.insert(c);
                    }
                    if is_view_decorator_kind(dkind) {
                        view_decorated_classes.insert(c);
                    }
                }
            }
        }
    }
    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.blocks.is_empty() || fd.role == erek_ir::FuncRole::SyntheticHarness {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(&arr_v) = tslib_class_decorate_2arg_arrays.get(&iid) else {
                    continue;
                };
                let Some(&cls_v) = tslib_class_decorate_2arg_calls.get(&iid) else {
                    continue;
                };
                let p_arr = peel_with_lex(arr_v);
                let p_cls = peel_with_lex(cls_v);
                let Some(cs) = val_cls.get(&cls_v).or_else(|| val_cls.get(&p_cls)) else {
                    continue;
                };
                if let Some(elems) = array_elems.get(&p_arr) {
                    let mut all_elems_recognized = !array_has_dyn_write.contains(&p_arr);
                    for &ev in elems {
                        if let Some(dec) = resolve_decorator_elem(fid, ev) {
                            for &c in cs {
                                if matches!(
                                    dec.kind,
                                    ArkUiDecoratorKind::Observed | ArkUiDecoratorKind::ObservedV2
                                ) {
                                    observed_model_classes.insert(c);
                                }
                                if is_view_decorator_kind(dec.kind) {
                                    view_decorated_classes.insert(c);
                                }
                            }
                        } else {
                            all_elems_recognized = false;
                        }
                    }
                    if all_elems_recognized {
                        clean_tslib_class_decorate_calls.insert(iid, cls_v);
                    }
                }
            }
        }
    }

    // Pass 2: Harvest prototype/member decorators (`@Provider`, `@Consumer`, `@Monitor`,
    // `@SyncMonitor`), `Object.defineProperty` getters/setters, `UIUtils`, `AppStorageV2` /
    // `PersistenceV2`, synthetic V2 markers, and `Repeat` fluent chains.
    let mut define_property_accessors: Vec<AttachedClassAccessor> = Vec::new();
    let mut define_property_methods: BTreeMap<(InstId, Sym), Vec<FuncId>> = BTreeMap::new();
    let mut pending_def_prop_calls: Vec<PendingDefinePropertyCall> = Vec::new();
    let mut def_prop_call_insts: DetHashSet<InstId> = DetHashSet::default();
    let mut ui_utils_identity_calls: BTreeMap<InstId, ValueId> = BTreeMap::new();
    let mut v2_context_props: Vec<V2ContextPropSpec> = Vec::new();
    let mut monitor_methods_by_class: BTreeMap<InstId, Vec<V2MonitorMethodSpec>> = BTreeMap::new();
    let mut v2_store_connects: BTreeMap<InstId, V2StoreConnectSpec> = BTreeMap::new();
    let mut v2_store_aux_calls: BTreeMap<InstId, bool> = BTreeMap::new();
    let mut v2_synthetic_store_seeds: BTreeMap<InstId, (FuncId, Option<Sym>, ValueId)> =
        BTreeMap::new();
    let mut v2_synthetic_monitor_calls: HashSet<InstId> = HashSet::new();
    let mut repeat_steps: BTreeMap<InstId, RepeatChainStep> = BTreeMap::new();

    let mut register_member_decorator =
        |cls_site: InstId,
         prop_sym: Sym,
         dec: &AppliedDecorator,
         unresolved_syms: &mut BTreeSet<String>| match dec.kind {
            ArkUiDecoratorKind::Provider | ArkUiDecoratorKind::Consumer => {
                let alias_sym = match dec.factory_args.as_deref() {
                    None | Some([]) => Some(prop_sym),
                    Some([a0, ..]) if peeled.is_nullish(module, *a0) => Some(prop_sym),
                    Some([a0, ..]) => resolve_str_sym(*a0),
                };
                let class_id = cls_owner_cid
                    .get(&cls_site)
                    .copied()
                    .unwrap_or(ClassId::new(0));
                let spec = V2ContextPropSpec {
                    class_id,
                    cls_site,
                    prop_sym,
                    alias_sym,
                };
                if !v2_context_props.contains(&spec) {
                    v2_context_props.push(spec);
                }
            }
            ArkUiDecoratorKind::Monitor | ArkUiDecoratorKind::SyncMonitor => {
                let mut watched_paths: Vec<Vec<Sym>> = Vec::new();
                let mut has_dynamic_path = false;
                if let Some(fargs) = dec.factory_args.as_deref()
                    && !fargs.is_empty()
                {
                    for &pa in fargs {
                        let mut peeled_arr = pa;
                        // Bounded 4-hop module-slot `@Monitor([...])` path-array peel (`#166`:
                        // truncation misses `array_elems`, setting `has_dynamic_path = true` at
                        // the `else` branch below so all monitored mutations fire conservatively).
                        for _ in 0..4 {
                            let pv = peel_with_lex(peeled_arr);
                            if array_elems.contains_key(&pv) {
                                peeled_arr = pv;
                                break;
                            }
                            if let Some(ValueDef::Inst(liid)) = module.value(pv).map(|v| v.def)
                                && let Some(Op::LoadModuleVar { index, kind }) =
                                    module.inst(liid).map(|i| &i.op)
                            {
                                let l_cid =
                                    links.inst_class(module, liid).unwrap_or(ClassId::new(0));
                                if kind.is_local() {
                                    let sr = ModuleSlotRef {
                                        class_id: l_cid,
                                        slot: *index,
                                    };
                                    if let [(_, sv)] = links.stored_values(sr) {
                                        peeled_arr = *sv;
                                        continue;
                                    }
                                } else if let Some(ext) = links.external_load(l_cid, *index)
                                    && let [sr] = ext.slots.as_slice()
                                    && let [(_, sv)] = links.stored_values(*sr)
                                {
                                    peeled_arr = *sv;
                                    continue;
                                }
                            }
                            peeled_arr = pv;
                            break;
                        }

                        if array_elems.contains_key(&pa) || array_elems.contains_key(&peeled_arr) {
                            let arr_v = if array_elems.contains_key(&pa) {
                                pa
                            } else {
                                peeled_arr
                            };
                            if array_has_dyn_write.contains(&arr_v) {
                                has_dynamic_path = true;
                            }
                            let shape_cids = module
                                .value(arr_v)
                                .and_then(|v| match v.def {
                                    ValueDef::Inst(aiid) => match &module.inst(aiid)?.op {
                                        Op::AllocArray { shape: Some(scid) } => {
                                            const_array_items(module, *scid)
                                        }
                                        _ => None,
                                    },
                                    _ => None,
                                })
                                .filter(|cids| !cids.is_empty());
                            let overrides = array_idx_overrides.get(&arr_v);
                            if let Some(cids) = shape_cids {
                                for (slot_idx, &elem_cid) in cids.iter().enumerate() {
                                    if let Some(&ov_val) = overrides.and_then(|m| m.get(&slot_idx))
                                    {
                                        if let Some(psym) = resolve_str_sym(ov_val) {
                                            record_monitor_path_sym(
                                                module,
                                                psym,
                                                &mut watched_paths,
                                                &mut has_dynamic_path,
                                                unresolved_syms,
                                            );
                                        } else {
                                            has_dynamic_path = true;
                                        }
                                    } else if let Some(ConstView::String(psym)) =
                                        module.consts.get(elem_cid)
                                    {
                                        record_monitor_path_sym(
                                            module,
                                            psym,
                                            &mut watched_paths,
                                            &mut has_dynamic_path,
                                            unresolved_syms,
                                        );
                                    } else {
                                        has_dynamic_path = true;
                                    }
                                }
                                if let Some(ov_map) = overrides {
                                    for (&ov_idx, &ov_val) in ov_map {
                                        if ov_idx >= cids.len() {
                                            if let Some(psym) = resolve_str_sym(ov_val) {
                                                record_monitor_path_sym(
                                                    module,
                                                    psym,
                                                    &mut watched_paths,
                                                    &mut has_dynamic_path,
                                                    unresolved_syms,
                                                );
                                            } else {
                                                has_dynamic_path = true;
                                            }
                                        }
                                    }
                                }
                            } else if let Some(ov_map) = overrides.filter(|m| !m.is_empty()) {
                                for &ov_val in ov_map.values() {
                                    if let Some(psym) = resolve_str_sym(ov_val) {
                                        record_monitor_path_sym(
                                            module,
                                            psym,
                                            &mut watched_paths,
                                            &mut has_dynamic_path,
                                            unresolved_syms,
                                        );
                                    } else {
                                        has_dynamic_path = true;
                                    }
                                }
                            } else if let Some(elems) = array_elems.get(&arr_v) {
                                for &ev in elems {
                                    if let Some(psym) = resolve_str_sym(ev) {
                                        record_monitor_path_sym(
                                            module,
                                            psym,
                                            &mut watched_paths,
                                            &mut has_dynamic_path,
                                            unresolved_syms,
                                        );
                                    } else {
                                        has_dynamic_path = true;
                                    }
                                }
                            }
                        } else if let Some(cids) = const_val_array_items(module, peeled_arr) {
                            for &elem_cid in cids {
                                if let Some(ConstView::String(psym)) = module.consts.get(elem_cid) {
                                    record_monitor_path_sym(
                                        module,
                                        psym,
                                        &mut watched_paths,
                                        &mut has_dynamic_path,
                                        unresolved_syms,
                                    );
                                } else {
                                    has_dynamic_path = true;
                                }
                            }
                        } else if let Some(psym) = resolve_str_sym(pa) {
                            record_monitor_path_sym(
                                module,
                                psym,
                                &mut watched_paths,
                                &mut has_dynamic_path,
                                unresolved_syms,
                            );
                        } else {
                            has_dynamic_path = true;
                        }
                    }
                }
                let list = monitor_methods_by_class.entry(cls_site).or_default();
                if let Some(existing) = list.iter_mut().find(|m| m.method_sym == prop_sym) {
                    for path in watched_paths {
                        if !existing.watched_paths.contains(&path) {
                            existing.watched_paths.push(path);
                        }
                    }
                    existing.has_dynamic_path |= has_dynamic_path;
                } else {
                    list.push(V2MonitorMethodSpec {
                        method_sym: prop_sym,
                        watched_paths,
                        has_dynamic_path,
                    });
                }
            }
            _ => {}
        };

    let resolve_proto_cls = |target: ValueId| -> Option<InstId> {
        let pt = peel_with_lex(target);
        proto_to_cls
            .get(&target)
            .copied()
            .or_else(|| proto_to_cls.get(&pt).copied())
    };

    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.blocks.is_empty() || fd.role == erek_ir::FuncRole::SyntheticHarness {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        let mut repeat_arr_by_val: HashMap<ValueId, ValueId> = HashMap::new();

        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for (pos, &iid) in bb.insts.iter().enumerate() {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::Mov { src }
                    | Op::ThrowUndefinedIfHole { value: src, .. }
                    | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                        if let Some(r) = inst.result
                            && let Some(&arr) = repeat_arr_by_val.get(src)
                        {
                            repeat_arr_by_val.insert(r, arr);
                        }
                        continue;
                    }
                    _ => {}
                }

                let Op::Call {
                    callee,
                    this,
                    args,
                    kind: CallKind::Direct | CallKind::Dynamic,
                } = &inst.op
                else {
                    continue;
                };

                // Synthetic `@Monitor` / `@SyncMonitor` dispatch call (`__erek_v2_mon$...`).
                if is_synthetic_monitor_call(module, peeled.get(*callee), args) {
                    v2_synthetic_monitor_calls.insert(iid);
                    continue;
                }

                // Synthetic store seed write `OHOS_V2_STORE_SEED_GLOBAL(key, seed_val)`.
                if args.len() == 2
                    && is_synthetic_global_load(
                        module,
                        peeled.get(*callee),
                        OHOS_V2_STORE_SEED_GLOBAL,
                    )
                {
                    let key_opt = if peeled.is_nullish(module, args[0]) {
                        None
                    } else {
                        resolve_str_sym(args[0])
                    };
                    v2_synthetic_store_seeds.insert(iid, (fid, key_opt, args[1]));
                    continue;
                }

                let pcal = peel_with_lex(*callee);

                // 1. Direct global/imported calls: `Repeat(arr, ...)`, `__decorate([...], proto, "prop", ...)`,
                //    direct `Provider(proto, "prop")` / `Consumer(proto, "prop")` / `Monitor(...)`.
                if let Some(ident) = resolve_sdk_or_helper_ident(
                    &peeled,
                    module,
                    links,
                    &explicit_global_written,
                    &global_func_defs,
                    fid,
                    pcal,
                ) {
                    if ident == "Repeat" && !args.is_empty() {
                        repeat_steps.insert(iid, RepeatChainStep::Bookkeeping);
                        decorator_bookkeeping_calls.insert(iid);
                        if let Some(r) = inst.result {
                            repeat_arr_by_val.insert(r, args[0]);
                        }
                        continue;
                    }
                    if ident == "__decorate" && args.len() >= 3 {
                        decorator_bookkeeping_calls.insert(iid);
                        if let Some(cls_site) = resolve_proto_cls(args[1])
                            && let Some(prop_sym) = resolve_str_sym(args[2])
                        {
                            let p_arr = peel_with_lex(args[0]);
                            if let Some(elems) = array_elems.get(&p_arr) {
                                for &ev in elems {
                                    if let Some(dec) = resolve_decorator_elem(fid, ev) {
                                        register_member_decorator(
                                            cls_site,
                                            prop_sym,
                                            &dec,
                                            &mut unresolved_syms,
                                        );
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    if let Some((dkind, _)) = classify_arkui_decorator_ident(ident)
                        && args.len() >= 2
                        && let Some(cls_site) = resolve_proto_cls(args[0])
                        && let Some(prop_sym) = resolve_str_sym(args[1])
                    {
                        decorator_bookkeeping_calls.insert(iid);
                        let dec = AppliedDecorator {
                            kind: dkind,
                            factory_args: None,
                        };
                        register_member_decorator(cls_site, prop_sym, &dec, &mut unresolved_syms);
                        continue;
                    }
                }

                // 2. Factory-returned decorator application: `Provider("k")(Cls.prototype, "prop")`
                //    or `Monitor("a")(Cls.prototype, "onA", desc)`.
                if let Some((_, app_dec)) = factory_call_results.get(&pcal)
                    && args.len() >= 2
                {
                    decorator_bookkeeping_calls.insert(iid);
                    if let Some(cls_site) = resolve_proto_cls(args[0])
                        && let Some(prop_sym) = resolve_str_sym(args[1])
                    {
                        register_member_decorator(
                            cls_site,
                            prop_sym,
                            app_dec,
                            &mut unresolved_syms,
                        );
                    }
                    continue;
                }

                // 3. Member calls (`recv.<mname>(...)`).
                let Some(ValueDef::Inst(load_iid)) = module.value(pcal).map(|v| v.def) else {
                    continue;
                };
                let Some(Op::LoadProp { object, name }) = module.inst(load_iid).map(|i| &i.op)
                else {
                    continue;
                };
                let Some(mname) = module.sym.resolve(*name) else {
                    continue;
                };
                let pobj = peel_with_lex(*object);
                if this.is_some_and(|t| peel_with_lex(t) != pobj) {
                    continue;
                }

                // 3a. `Repeat` fluent chain step (`repeat.each(cb)`, `.template(...)`, `.key(...)`, ...).
                if let Some(&arr) = repeat_arr_by_val
                    .get(object)
                    .or_else(|| repeat_arr_by_val.get(&pobj))
                    && is_arkui_repeat_fluent_method(mname)
                {
                    if let Some(r) = inst.result {
                        repeat_arr_by_val.insert(r, arr);
                    }
                    let step = match mname {
                        "each" if !args.is_empty() => RepeatChainStep::WrappedItem {
                            arr,
                            cb: args[0],
                            cb_arg_idx: 0,
                        },
                        "template" if args.len() >= 2 => RepeatChainStep::WrappedItem {
                            arr,
                            cb: args[1],
                            cb_arg_idx: 1,
                        },
                        "key" | "templateId" if !args.is_empty() => {
                            RepeatChainStep::UnwrappedItem { arr, cb: args[0] }
                        }
                        "onMove" if !args.is_empty() => {
                            let mut cbs = Vec::new();
                            if !peeled.is_nullish(module, args[0]) {
                                cbs.push(args[0]);
                            }
                            if let Some(&opts_v) = args.get(1) {
                                let popts = peel_with_lex(opts_v);
                                for cb_prop in
                                    ["onLongPress", "onDragStart", "onMoveThrough", "onDrop"]
                                {
                                    if let Some(v) =
                                        extract_object_prop_val(module, &obj_props, popts, cb_prop)
                                    {
                                        cbs.push(v);
                                    }
                                }
                            }
                            if cbs.is_empty() {
                                decorator_bookkeeping_calls.insert(iid);
                                RepeatChainStep::Bookkeeping
                            } else {
                                RepeatChainStep::OnMove { cbs }
                            }
                        }
                        _ => {
                            decorator_bookkeeping_calls.insert(iid);
                            RepeatChainStep::Bookkeeping
                        }
                    };
                    repeat_steps.insert(iid, step);
                    continue;
                }

                // 3b. SDK static/namespace object calls (`UIUtils`, `AppStorageV2`, `PersistenceV2`, `Object`).
                let recv_ident = match resolve_sdk_or_helper_ident(
                    &peeled,
                    module,
                    links,
                    &explicit_global_written,
                    &global_func_defs,
                    fid,
                    pobj,
                ) {
                    Some(id) => id,
                    None if matches!(mname, "defineProperty" | "getOwnPropertyDescriptor")
                        && is_object_global_val(pobj) =>
                    {
                        "Object"
                    }
                    None => continue,
                };

                match (recv_ident, mname) {
                    ("UIUtils", "makeObserved" | "getTarget" | "makeV1Observed")
                        if args.len() == 1 =>
                    {
                        ui_utils_identity_calls.insert(iid, args[0]);
                    }
                    ("Object", "getOwnPropertyDescriptor") if args.len() >= 2 => {
                        if object_builtin_unmutated
                            && (resolve_proto_cls(args[0]).is_some()
                                || val_cls.contains_key(&peel_with_lex(args[0])))
                        {
                            decorator_bookkeeping_calls.insert(iid);
                        }
                    }
                    ("Object", "defineProperty") if args.len() >= 3 => {
                        let target = args[0];
                        let pt = peel_with_lex(target);
                        let cls_target = if let Some(cs) = resolve_proto_cls(target) {
                            Some((cs, false))
                        } else if !is_v2_cls_uncertain(target, pt)
                            && let Some(cs) = val_cls.get(&target).or_else(|| val_cls.get(&pt))
                            && let [cls_site] = cs.as_slice()
                        {
                            Some((*cls_site, true))
                        } else {
                            None
                        };
                        if let Some((cls_site, is_static)) = cls_target
                            && let FieldKey::Named(prop) =
                                classify_dyn_prop_key(module, peeled.mov(args[1]))
                            && !matches!(
                                module.sym.resolve(prop),
                                Some("__proto__" | "constructor" | "prototype")
                            )
                        {
                            let pdesc = peel_with_lex(args[2]);
                            def_prop_call_insts.insert(iid);
                            pending_def_prop_calls.push(PendingDefinePropertyCall {
                                call_fid: fid,
                                call_bid: b,
                                call_pos: pos,
                                call_iid: iid,
                                cls_site,
                                is_static,
                                prop,
                                pdesc,
                            });
                        }
                    }
                    ("AppStorageV2" | "PersistenceV2", "connect") if !args.is_empty() => {
                        let type_val = args[0];
                        let ptype = peel_with_lex(type_val);
                        let type_cls_site = (!is_v2_cls_uncertain(type_val, ptype))
                            .then(|| val_cls.get(&type_val).or_else(|| val_cls.get(&ptype)))
                            .flatten()
                            .and_then(|cs| match cs.as_slice() {
                                [only] => Some(*only),
                                _ => None,
                            });
                        let (explicit_key, default_creator_val) = match args.get(1).copied() {
                            None => (ExplicitKey::Omitted, None),
                            Some(a1) => {
                                let pa1 = peel_with_lex(a1);
                                if is_callable_candidate_val(module, pa1) {
                                    (ExplicitKey::Omitted, Some(a1))
                                } else if peeled.is_nullish(module, pa1) {
                                    let dc = args.get(2).copied().filter(|&v| {
                                        !peeled.is_nullish(module, v)
                                            && !is_generator_object_val(module, peel_with_lex(v))
                                    });
                                    (ExplicitKey::Omitted, dc)
                                } else {
                                    let ek = match resolve_str_sym(a1) {
                                        Some(ksym) => {
                                            let kname =
                                                module.sym.resolve(ksym).unwrap_or("").to_owned();
                                            ExplicitKey::Const(ksym, kname)
                                        }
                                        None => ExplicitKey::Dynamic,
                                    };
                                    let dc = args.get(2).copied().filter(|&v| {
                                        !peeled.is_nullish(module, v)
                                            && !is_generator_object_val(module, peel_with_lex(v))
                                    });
                                    (ek, dc)
                                }
                            }
                        };
                        let (key, key_name) = resolve_store_connect_key(
                            module,
                            explicit_key,
                            type_cls_site,
                            &mut unresolved_syms,
                        );
                        v2_store_connects.insert(
                            iid,
                            V2StoreConnectSpec {
                                func: fid,
                                block: b,
                                config_obj_val: None,
                                type_cls_site,
                                key,
                                key_name,
                                default_creator_val,
                            },
                        );
                    }
                    ("PersistenceV2", "globalConnect") if !args.is_empty() => {
                        let cfg_arg = args[0];
                        let pcfg = peel_with_lex(cfg_arg);
                        let type_val = extract_object_prop_val(module, &obj_props, pcfg, "type");
                        let type_cls_site = type_val
                            .and_then(|tv| {
                                let ptv = peel_with_lex(tv);
                                (!is_v2_cls_uncertain(tv, ptv))
                                    .then(|| val_cls.get(&tv).or_else(|| val_cls.get(&ptv)))
                                    .flatten()
                                    .and_then(|cs| match cs.as_slice() {
                                        [only] => Some(*only),
                                        _ => None,
                                    })
                            })
                            .or_else(|| {
                                extract_object_prop_class_const(
                                    module,
                                    pcfg,
                                    "type",
                                    &val_cls,
                                    &saturated_val_cls,
                                )
                            });
                        let explicit_key = if let Some((ksym, kstr)) =
                            extract_object_const_string_prop(
                                module,
                                &obj_props,
                                &resolve_str_sym,
                                pcfg,
                                "key",
                            ) {
                            ExplicitKey::Const(ksym, kstr)
                        } else if let Some(kv) =
                            extract_object_prop_val(module, &obj_props, pcfg, "key")
                        {
                            if peeled.is_nullish(module, kv) {
                                ExplicitKey::Omitted
                            } else {
                                ExplicitKey::Dynamic
                            }
                        } else {
                            ExplicitKey::Omitted
                        };
                        let default_creator_val =
                            extract_object_prop_val(module, &obj_props, pcfg, "defaultCreator")
                                .filter(|&v| {
                                    !peeled.is_nullish(module, v)
                                        && !is_generator_object_val(module, peel_with_lex(v))
                                });
                        let has_literal_default_creator = default_creator_val.is_some()
                            || extract_object_method_func(
                                module,
                                &obj_props,
                                pcfg,
                                "defaultCreator",
                            )
                            .is_some();
                        let (key, key_name) = resolve_store_connect_key(
                            module,
                            explicit_key,
                            type_cls_site,
                            &mut unresolved_syms,
                        );
                        v2_store_connects.insert(
                            iid,
                            V2StoreConnectSpec {
                                func: fid,
                                block: b,
                                config_obj_val: has_literal_default_creator.then_some(cfg_arg),
                                type_cls_site,
                                key,
                                key_name,
                                default_creator_val,
                            },
                        );
                    }
                    ("AppStorageV2", "keys") | ("PersistenceV2", "keys") => {
                        v2_store_aux_calls.insert(iid, true);
                    }
                    ("AppStorageV2", "remove") | ("PersistenceV2", "remove" | "save") => {
                        v2_store_aux_calls.insert(iid, false);
                    }
                    _ => {}
                }
            }
        }
    }

    let mut define_property_inst_data_props: Vec<DefinePropInstOverride> = Vec::new();
    let mut define_property_static_overrides: Vec<(InstId, Sym)> = Vec::new();
    let mut overflow_define_property_groups: Vec<OverflowDefinePropertyGroup> = Vec::new();
    if !pending_def_prop_calls.is_empty() {
        if callable_carriers_opt.is_none() {
            callable_carriers_opt = Some(super::accessors::CallableCarrierIndex::build(
                &peeled,
                module,
                links,
                lex_env,
                &ns_carriers,
                None,
                true,
            ));
        }
        let mut tracked_descs: DetHashMap<ValueId, TrackedDesc> = DetHashMap::default();
        let mut tracked_pdescs: Vec<ValueId> = Vec::new();
        let mut seen_desc_targets: DetHashSet<(ValueId, InstId, bool, Sym)> = DetHashSet::default();
        let mut target_cls_sites: DetHashSet<InstId> = DetHashSet::default();
        for call in &pending_def_prop_calls {
            let td = tracked_descs.entry(call.pdesc).or_insert_with(|| {
                tracked_pdescs.push(call.pdesc);
                TrackedDesc::default()
            });
            if seen_desc_targets.insert((call.pdesc, call.cls_site, call.is_static, call.prop)) {
                td.distinct_target_count += 1;
            }
            target_cls_sites.insert(call.cls_site);
        }

        let mut known_configurable_own_props: DetHashSet<(InstId, bool, Sym)> =
            DetHashSet::default();
        for &cls_site in &target_cls_sites {
            if let Some(cls_inst) = module.inst(cls_site)
                && matches!(cls_inst.op, Op::DefineClass(_) | Op::DefineSendableClass(_))
            {
                cls_inst.op.for_each_class_member(module, |m| {
                    let sym_opt = m.key_sym.or_else(|| match module.consts.get(m.key) {
                        Some(ConstView::String(s)) => Some(s),
                        _ => None,
                    });
                    if let Some(ksym) = sym_opt {
                        known_configurable_own_props.insert((cls_site, m.is_static, ksym));
                    }
                });
            }
        }
        let mut cls_def_loc: DetHashMap<InstId, (FuncId, BlockId, usize)> = DetHashMap::default();
        let mut same_block_cfg_defs: DetHashMap<(FuncId, BlockId), Vec<SameBlockCfgDef>> =
            DetHashMap::default();

        for (fi, fd) in module.functions.iter().enumerate() {
            if fd.blocks.is_empty() || fd.role == erek_ir::FuncRole::SyntheticHarness {
                continue;
            }
            let fid = FuncId::new(fi as u32);
            let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for (pos, &iid) in bb.insts.iter().enumerate() {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    if target_cls_sites.contains(&iid)
                        && matches!(inst.op, Op::DefineClass(_) | Op::DefineSendableClass(_))
                    {
                        cls_def_loc.insert(iid, (fid, b, pos));
                    }
                    match &inst.op {
                        Op::DefineGetterSetterByValue { obj, key, .. } => {
                            let pt = peel_with_lex(*obj);
                            let ct = if let Some(cs) = resolve_proto_cls(*obj) {
                                Some((cs, false))
                            } else if !is_v2_cls_uncertain(*obj, pt)
                                && let Some(cs) = val_cls.get(obj).or_else(|| val_cls.get(&pt))
                                && let [cls_site] = cs.as_slice()
                            {
                                Some((*cls_site, true))
                            } else {
                                None
                            };
                            if let Some((cs, is_st)) = ct
                                && cls_def_loc.get(&cs).is_some_and(|&(cf, cb, cpos)| {
                                    cf == fid && cb == b && cpos < pos
                                })
                                && let FieldKey::Named(ksym) =
                                    classify_dyn_prop_key(module, peeled.mov(*key))
                            {
                                same_block_cfg_defs.entry((fid, b)).or_default().push(
                                    SameBlockCfgDef {
                                        pos,
                                        cls_site: cs,
                                        is_static: is_st,
                                        prop: ksym,
                                    },
                                );
                            }
                        }
                        Op::DefineMethod { object, name, .. }
                        | Op::StoreOwnPropName { object, name, .. } => {
                            let pt = peel_with_lex(*object);
                            let ct = if let Some(cs) = resolve_proto_cls(*object) {
                                Some((cs, false))
                            } else if !is_v2_cls_uncertain(*object, pt)
                                && let Some(cs) = val_cls.get(object).or_else(|| val_cls.get(&pt))
                                && let [cls_site] = cs.as_slice()
                            {
                                Some((*cls_site, true))
                            } else {
                                None
                            };
                            if let Some((cs, is_st)) = ct
                                && cls_def_loc.get(&cs).is_some_and(|&(cf, cb, cpos)| {
                                    cf == fid && cb == b && cpos < pos
                                })
                            {
                                same_block_cfg_defs.entry((fid, b)).or_default().push(
                                    SameBlockCfgDef {
                                        pos,
                                        cls_site: cs,
                                        is_static: is_st,
                                        prop: *name,
                                    },
                                );
                            }
                        }
                        _ => {}
                    }
                    if let Some(r) = inst.result
                        && let Some(td) = tracked_descs.get_mut(&r)
                    {
                        if let Op::AllocObject { shape } = &inst.op {
                            td.alloc_loc = Some((fid, b, pos));
                            match module.consts.get(*shape) {
                                Some(ConstView::ObjectLiteral(entries)) => {
                                    for entry in entries {
                                        if let Some(ConstView::String(ksym)) =
                                            module.consts.get(entry.key)
                                            && module.sym.resolve(ksym) != Some("__proto__")
                                            && !matches!(
                                                module.consts.get(entry.value),
                                                Some(
                                                    ConstView::AccessorPlaceholder
                                                        | ConstView::MethodRef {
                                                            kind: LitMethodKind::Getter
                                                                | LitMethodKind::Setter,
                                                            ..
                                                        }
                                                )
                                            )
                                        {
                                            td.static_props
                                                .push((ksym, DescRawVal::StaticConst(entry.value)));
                                        } else {
                                            td.escape_or_opaque = true;
                                        }
                                    }
                                }
                                Some(ConstView::ArrayLiteral(items)) => {
                                    if !items.is_empty() {
                                        if items.len() % 2 == 0 {
                                            let mut idx = 0usize;
                                            while idx + 1 < items.len() {
                                                let k_cid = items[idx];
                                                let v_cid = items[idx + 1];
                                                if let Some(ConstView::String(ksym)) =
                                                    module.consts.get(k_cid)
                                                    && module.sym.resolve(ksym) != Some("__proto__")
                                                    && !matches!(
                                                        module.consts.get(v_cid),
                                                        Some(
                                                            ConstView::AccessorPlaceholder
                                                                | ConstView::MethodRef {
                                                                    kind: LitMethodKind::Getter
                                                                        | LitMethodKind::Setter,
                                                                    ..
                                                                }
                                                        )
                                                    )
                                                {
                                                    td.static_props.push((
                                                        ksym,
                                                        DescRawVal::StaticConst(v_cid),
                                                    ));
                                                } else {
                                                    td.escape_or_opaque = true;
                                                }
                                                idx += 2;
                                            }
                                        } else {
                                            td.escape_or_opaque = true;
                                        }
                                    }
                                }
                                Some(ConstView::Undefined | ConstView::Null) => {}
                                _ => {
                                    td.escape_or_opaque = true;
                                }
                            }
                        } else {
                            td.escape_or_opaque = true;
                        }
                    }

                    inst.op.for_each_operand(|ov| {
                        let pov = peel_with_lex(ov);
                        if !tracked_descs.contains_key(&pov) {
                            return;
                        }
                        let mut add_write: Option<(Sym, ValueId)> = None;
                        let safe = match &inst.op {
                            Op::Mov { src }
                            | Op::CheckCast { val: src, .. }
                            | Op::ThrowUndefinedIfHole { value: src, .. }
                            | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => *src == ov,
                            Op::PutLexVar {
                                slot, value, kind, ..
                            } if *value == ov && *kind != LexEnvKind::Patch => {
                                let eids = lex_env.env_ids_at(iid);
                                eids.len() == 1
                                    && !invalid_rec_lex_slots.contains(&(
                                        f_cid,
                                        lex_kind_tag(*kind),
                                        *slot,
                                    ))
                                    && !invalid_patch_rec_slots.contains(&(f_cid, *slot))
                                    && !unsafe_get_lex_slots.contains(&(
                                        f_cid,
                                        lex_kind_tag(*kind),
                                        *slot,
                                    ))
                                    && lex_single_val.get(&(eids[0], *slot)) == Some(&Some(pov))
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
                            } if *object == ov && peel_with_lex(*value) != pov => {
                                if module.sym.resolve(*name) == Some("__proto__") {
                                    false
                                } else {
                                    add_write = Some((*name, *value));
                                    true
                                }
                            }
                            Op::DefineMethod {
                                object, name, func, ..
                            } if *object == ov && peel_with_lex(*func) != pov => {
                                if module.sym.resolve(*name) == Some("__proto__") {
                                    false
                                } else {
                                    add_write = Some((*name, *func));
                                    true
                                }
                            }
                            Op::StorePropDyn { object, key, value }
                            | Op::StoreOwnPropDyn {
                                object, key, value, ..
                            } if *object == ov
                                && peel_with_lex(*key) != pov
                                && peel_with_lex(*value) != pov =>
                            {
                                match classify_dyn_prop_key(module, peeled.mov(*key)) {
                                    FieldKey::Named(ksym)
                                        if module.sym.resolve(ksym) != Some("__proto__") =>
                                    {
                                        add_write = Some((ksym, *value));
                                        true
                                    }
                                    _ => false,
                                }
                            }
                            Op::Call {
                                callee, this, args, ..
                            } if def_prop_call_insts.contains(&iid)
                                && args.get(2) == Some(&ov)
                                && peel_with_lex(*callee) != pov
                                && this.is_none_or(|t| peel_with_lex(t) != pov)
                                && args
                                    .iter()
                                    .enumerate()
                                    .all(|(ai, &a)| ai == 2 || peel_with_lex(a) != pov) =>
                            {
                                true
                            }
                            _ => false,
                        };
                        if let Some(td) = tracked_descs.get_mut(&pov) {
                            if let Some((key, val)) = add_write {
                                td.writes.push(DescWrite {
                                    fid,
                                    bid: b,
                                    pos,
                                    key,
                                    val,
                                });
                            }
                            if !safe {
                                td.escape_or_opaque = true;
                            }
                        }
                    });
                }
            }
        }

        let desc_syms = DescSymIds {
            enumerable: module.sym.get("enumerable"),
            configurable: module.sym.get("configurable"),
            writable: module.sym.get("writable"),
            value: module.sym.get("value"),
            get: module.sym.get("get"),
            set: module.sym.get("set"),
        };

        for &pdesc_k in &tracked_pdescs {
            let Some(td) = tracked_descs.get_mut(&pdesc_k) else {
                continue;
            };
            if td.alloc_loc.is_none() {
                td.escape_or_opaque = true;
            }
            for &(k, rv) in &td.static_props {
                td.running_state.apply_key(&desc_syms, k, rv);
            }
            if let Some(first_w) = td.writes.first() {
                let first_loc = (first_w.fid, first_w.bid);
                if td.writes.iter().all(|w| (w.fid, w.bid) == first_loc) {
                    td.single_write_block = Some(first_loc);
                }
            }
        }

        let mut non_configurable_defined_props: DetHashSet<(InstId, bool, Sym)> =
            DetHashSet::default();
        let mut define_property_methods_seen: DetHashMap<(InstId, Sym), DetHashSet<FuncId>> =
            DetHashMap::default();
        let mut emitted_uncertain_desc_targets: DetHashSet<(ValueId, InstId, bool, Sym)> =
            DetHashSet::default();
        let mut exact_overflow_epochs: Vec<ExactOverflowGroupBuilder> = Vec::new();
        let mut overflowed_pdescs: Vec<ValueId> = Vec::new();
        let mut sat_getter_keys: Vec<AccessorKey> = Vec::new();
        let mut sat_setter_keys: Vec<AccessorKey> = Vec::new();
        let mut sat_method_inst_targets: Vec<ClassPropTarget> = Vec::new();
        let mut sat_method_static_targets: Vec<ClassPropTarget> = Vec::new();
        let mut cur_cfg_block: Option<(FuncId, BlockId)> = None;
        let mut cur_cfg_idx: usize = 0;

        let sorted_dedup_arc = |slice: &[FuncId]| -> std::sync::Arc<[FuncId]> {
            if slice.is_empty() {
                return std::sync::Arc::from([]);
            }
            let mut v: Vec<FuncId> = slice.to_vec();
            v.sort_unstable_by_key(|f| f.raw());
            v.dedup();
            std::sync::Arc::from(v)
        };
        let push_exact_overflow_target = |builders: &mut Vec<ExactOverflowGroupBuilder>,
                                          slot: &mut Option<u32>,
                                          getters: &[FuncId],
                                          setters: &[FuncId],
                                          methods: &[FuncId],
                                          cls_site: InstId,
                                          is_static: bool,
                                          prop: Sym|
         -> bool {
            let idx_opt = match *slot {
                Some(existing) => Some(existing as usize),
                None => u32::try_from(builders.len()).ok().map(|new_idx| {
                    builders.push(ExactOverflowGroupBuilder {
                        accessor_keys: Vec::new(),
                        inst_targets: Vec::new(),
                        static_targets: Vec::new(),
                        getters: sorted_dedup_arc(getters),
                        setters: sorted_dedup_arc(setters),
                        methods: sorted_dedup_arc(methods),
                    });
                    *slot = Some(new_idx);
                    new_idx as usize
                }),
            };
            let Some(b_idx) = idx_opt else {
                return false;
            };
            let eb = &mut builders[b_idx];
            eb.accessor_keys.push(AccessorKey {
                class_site: cls_site,
                placement: Placement::from_is_static(is_static),
                prop,
            });
            let target = ClassPropTarget {
                class_site: cls_site,
                prop,
            };
            if is_static {
                eb.static_targets.push(target);
            } else {
                eb.inst_targets.push(target);
            }
            true
        };

        for call in pending_def_prop_calls {
            let PendingDefinePropertyCall {
                call_fid,
                call_bid,
                call_pos,
                call_iid,
                cls_site,
                is_static,
                prop,
                pdesc,
            } = call;

            if cur_cfg_block != Some((call_fid, call_bid)) {
                cur_cfg_block = Some((call_fid, call_bid));
                cur_cfg_idx = 0;
            }
            if let Some(defs) = same_block_cfg_defs.get(&(call_fid, call_bid)) {
                while cur_cfg_idx < defs.len() && defs[cur_cfg_idx].pos < call_pos {
                    let d = defs[cur_cfg_idx];
                    let key = (d.cls_site, d.is_static, d.prop);
                    if !non_configurable_defined_props.contains(&key) {
                        known_configurable_own_props.insert(key);
                    }
                    cur_cfg_idx += 1;
                }
            }

            let same_block_exact_cursor = if let Some(td) = tracked_descs.get_mut(&pdesc) {
                if !td.escape_or_opaque
                    && let Some((afid, abid, apos)) = td.alloc_loc
                {
                    if td.writes.is_empty() {
                        true
                    } else if afid == call_fid
                        && abid == call_bid
                        && apos < call_pos
                        && td.single_write_block == Some((call_fid, call_bid))
                    {
                        while td.write_cursor < td.writes.len()
                            && td.writes[td.write_cursor].pos < call_pos
                        {
                            let w = td.writes[td.write_cursor];
                            if apos < w.pos {
                                td.running_state.apply_key(
                                    &desc_syms,
                                    w.key,
                                    DescRawVal::SsaVal(w.val),
                                );
                            }
                            td.write_cursor += 1;
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                false
            };

            let exact_state: Option<EffectiveDescState> =
                if object_builtin_unmutated && same_block_exact_cursor {
                    tracked_descs.get(&pdesc).map(|td| td.running_state)
                } else {
                    None
                };
            if same_block_exact_cursor
                && let Some(td) = tracked_descs.get_mut(&pdesc)
                && td
                    .cached_cursor_epoch
                    .as_ref()
                    .is_none_or(|e| e.write_cursor != td.write_cursor)
            {
                let eff = td.running_state;
                let get_info = eff.get.map(|rv| {
                    resolve_desc_callables(
                        module,
                        &peeled,
                        &peel_with_lex,
                        callable_carriers_opt.as_ref(),
                        rv,
                        false,
                    )
                });
                let set_info = eff.set.map(|rv| {
                    resolve_desc_callables(
                        module,
                        &peeled,
                        &peel_with_lex,
                        callable_carriers_opt.as_ref(),
                        rv,
                        false,
                    )
                });
                let val_info = eff.value.map(|rv| {
                    resolve_desc_callables(
                        module,
                        &peeled,
                        &peel_with_lex,
                        callable_carriers_opt.as_ref(),
                        rv,
                        true,
                    )
                });
                td.cached_cursor_epoch = Some(ExactCursorEpoch {
                    write_cursor: td.write_cursor,
                    getters: std::sync::Arc::from(
                        get_info.as_ref().map_or(&[][..], |i| i.funcs.as_slice()),
                    ),
                    setters: std::sync::Arc::from(
                        set_info.as_ref().map_or(&[][..], |i| i.funcs.as_slice()),
                    ),
                    values: std::sync::Arc::from(
                        val_info.as_ref().map_or(&[][..], |i| i.funcs.as_slice()),
                    ),
                    uses_saturated_g: get_info.as_ref().is_some_and(|i| i.uses_saturated_all),
                    uses_saturated_s: set_info.as_ref().is_some_and(|i| i.uses_saturated_all),
                    uses_saturated_v: val_info.as_ref().is_some_and(|i| i.uses_saturated_all),
                    get_single_clean: get_info.as_ref().is_none_or(|i| i.is_single_clean),
                    set_single_clean: set_info.as_ref().is_none_or(|i| i.is_single_clean),
                    val_single_clean: val_info.as_ref().is_none_or(|i| i.is_single_clean),
                    overflow_builder_idx: None,
                });
            }

            let prop_key = (cls_site, is_static, prop);
            let may_throw_non_configurable = non_configurable_defined_props.contains(&prop_key);

            match exact_state {
                Some(eff) => {
                    match eff.configurable {
                        Some(rv) if is_raw_val_bool_true(module, &peel_with_lex, rv) => {
                            if !may_throw_non_configurable
                                && cls_def_loc.get(&cls_site).is_some_and(|&(cf, cb, cpos)| {
                                    cf == call_fid && cb == call_bid && cpos < call_pos
                                })
                            {
                                known_configurable_own_props.insert(prop_key);
                            }
                        }
                        Some(_) => {
                            known_configurable_own_props.remove(&prop_key);
                            non_configurable_defined_props.insert(prop_key);
                        }
                        None => {
                            if !known_configurable_own_props.contains(&prop_key) {
                                non_configurable_defined_props.insert(prop_key);
                            }
                        }
                    }

                    if eff.is_all_attr_only() {
                        if !may_throw_non_configurable || eff.is_empty() {
                            decorator_bookkeeping_calls.insert(call_iid);
                        } else {
                            non_generic_define_property_calls.insert(call_iid);
                            if !is_static {
                                define_property_inst_data_props.push(DefinePropInstOverride {
                                    call_iid,
                                    class_site: cls_site,
                                    prop,
                                    is_definite_data: false,
                                });
                            } else {
                                define_property_static_overrides.push((cls_site, prop));
                            }
                        }
                        continue;
                    }

                    if eff.has_get_or_set() {
                        non_generic_define_property_calls.insert(call_iid);
                        let mut all_acc_halves_clean = false;
                        let mut has_any_local_acc = false;
                        if let Some(td) = tracked_descs.get_mut(&pdesc)
                            && let Some(ref mut epoch) = td.cached_cursor_epoch
                        {
                            if epoch.uses_saturated_g {
                                sat_getter_keys.push(AccessorKey {
                                    class_site: cls_site,
                                    placement: Placement::from_is_static(is_static),
                                    prop,
                                });
                            }
                            if epoch.uses_saturated_s {
                                sat_setter_keys.push(AccessorKey {
                                    class_site: cls_site,
                                    placement: Placement::from_is_static(is_static),
                                    prop,
                                });
                            }
                            let g_fids = &epoch.getters;
                            let s_fids = &epoch.setters;
                            has_any_local_acc = !g_fids.is_empty() || !s_fids.is_empty();
                            all_acc_halves_clean = !may_throw_non_configurable
                                && !eff.has_val_or_writable()
                                && epoch.get_single_clean
                                && epoch.set_single_clean;
                            let exact_multi = g_fids.len() > 1 || s_fids.len() > 1;
                            let exact_overflow = exact_multi
                                && td
                                    .distinct_target_count
                                    .saturating_mul(g_fids.len().saturating_add(s_fids.len()))
                                    > MAX_UNCERTAIN_PAIR_BUDGET
                                && push_exact_overflow_target(
                                    &mut exact_overflow_epochs,
                                    &mut epoch.overflow_builder_idx,
                                    g_fids,
                                    s_fids,
                                    &[],
                                    cls_site,
                                    is_static,
                                    prop,
                                );
                            if !exact_overflow {
                                if g_fids.len() <= 1 && s_fids.len() <= 1 {
                                    if has_any_local_acc {
                                        define_property_accessors.push(AttachedClassAccessor {
                                            attach_inst: Some(call_iid),
                                            class_site: cls_site,
                                            is_static,
                                            prop,
                                            getter: g_fids.first().copied(),
                                            setter: s_fids.first().copied(),
                                        });
                                    }
                                } else {
                                    for &gf in g_fids.iter() {
                                        define_property_accessors.push(AttachedClassAccessor {
                                            attach_inst: Some(call_iid),
                                            class_site: cls_site,
                                            is_static,
                                            prop,
                                            getter: Some(gf),
                                            setter: None,
                                        });
                                    }
                                    for &sf in s_fids.iter() {
                                        define_property_accessors.push(AttachedClassAccessor {
                                            attach_inst: Some(call_iid),
                                            class_site: cls_site,
                                            is_static,
                                            prop,
                                            getter: None,
                                            setter: Some(sf),
                                        });
                                    }
                                }
                            }
                        }
                        if all_acc_halves_clean && has_any_local_acc {
                            decorator_bookkeeping_calls.insert(call_iid);
                        } else if !is_static {
                            define_property_inst_data_props.push(DefinePropInstOverride {
                                call_iid,
                                class_site: cls_site,
                                prop,
                                is_definite_data: false,
                            });
                        } else {
                            define_property_static_overrides.push((cls_site, prop));
                        }
                    } else if eff.has_val_or_writable() {
                        let mut val_is_single_clean = false;
                        if let Some(td) = tracked_descs.get_mut(&pdesc)
                            && let Some(ref mut epoch) = td.cached_cursor_epoch
                        {
                            val_is_single_clean = epoch.val_single_clean;
                            if epoch.uses_saturated_v {
                                let target = ClassPropTarget {
                                    class_site: cls_site,
                                    prop,
                                };
                                if is_static {
                                    sat_method_static_targets.push(target);
                                } else {
                                    sat_method_inst_targets.push(target);
                                }
                            }
                            let v_fids = &epoch.values;
                            let exact_overflow = v_fids.len() > 1
                                && td.distinct_target_count.saturating_mul(v_fids.len())
                                    > MAX_UNCERTAIN_PAIR_BUDGET
                                && push_exact_overflow_target(
                                    &mut exact_overflow_epochs,
                                    &mut epoch.overflow_builder_idx,
                                    &[],
                                    &[],
                                    v_fids,
                                    cls_site,
                                    is_static,
                                    prop,
                                );
                            if !exact_overflow && !is_static && !v_fids.is_empty() {
                                let seen = define_property_methods_seen
                                    .entry((cls_site, prop))
                                    .or_default();
                                let list =
                                    define_property_methods.entry((cls_site, prop)).or_default();
                                for &v_fid in v_fids.iter() {
                                    if seen.insert(v_fid) {
                                        list.push(v_fid);
                                    }
                                }
                            }
                        }
                        if !may_throw_non_configurable {
                            decorator_bookkeeping_calls.insert(call_iid);
                        }
                        non_generic_define_property_calls.insert(call_iid);
                        if !is_static {
                            define_property_inst_data_props.push(DefinePropInstOverride {
                                call_iid,
                                class_site: cls_site,
                                prop,
                                is_definite_data: !may_throw_non_configurable
                                    && !eff.has_other_non_attr
                                    && val_is_single_clean,
                            });
                        } else {
                            define_property_static_overrides.push((cls_site, prop));
                        }
                    } else {
                        if !may_throw_non_configurable {
                            decorator_bookkeeping_calls.insert(call_iid);
                        }
                        non_generic_define_property_calls.insert(call_iid);
                        if !is_static {
                            define_property_inst_data_props.push(DefinePropInstOverride {
                                call_iid,
                                class_site: cls_site,
                                prop,
                                is_definite_data: false,
                            });
                        } else {
                            define_property_static_overrides.push((cls_site, prop));
                        }
                    }
                }
                None => {
                    known_configurable_own_props.remove(&prop_key);
                    non_configurable_defined_props.insert(prop_key);
                    decorator_bookkeeping_calls.remove(&call_iid);
                    non_generic_define_property_calls.insert(call_iid);

                    if same_block_exact_cursor {
                        if let Some(td) = tracked_descs.get_mut(&pdesc)
                            && let Some(ref mut epoch) = td.cached_cursor_epoch
                        {
                            if epoch.uses_saturated_g {
                                sat_getter_keys.push(AccessorKey {
                                    class_site: cls_site,
                                    placement: Placement::from_is_static(is_static),
                                    prop,
                                });
                            }
                            if epoch.uses_saturated_s {
                                sat_setter_keys.push(AccessorKey {
                                    class_site: cls_site,
                                    placement: Placement::from_is_static(is_static),
                                    prop,
                                });
                            }
                            if epoch.uses_saturated_v {
                                let target = ClassPropTarget {
                                    class_site: cls_site,
                                    prop,
                                };
                                if is_static {
                                    sat_method_static_targets.push(target);
                                } else {
                                    sat_method_inst_targets.push(target);
                                }
                            }
                            let g_fids = &epoch.getters;
                            let s_fids = &epoch.setters;
                            let v_fids = &epoch.values;
                            let cands_len = g_fids
                                .len()
                                .saturating_add(s_fids.len())
                                .saturating_add(v_fids.len());
                            let exact_multi =
                                g_fids.len() > 1 || s_fids.len() > 1 || v_fids.len() > 1;
                            let exact_overflow = exact_multi
                                && td.distinct_target_count.saturating_mul(cands_len)
                                    > MAX_UNCERTAIN_PAIR_BUDGET
                                && push_exact_overflow_target(
                                    &mut exact_overflow_epochs,
                                    &mut epoch.overflow_builder_idx,
                                    g_fids,
                                    s_fids,
                                    v_fids,
                                    cls_site,
                                    is_static,
                                    prop,
                                );
                            if !exact_overflow {
                                if g_fids.len() <= 1 && s_fids.len() <= 1 {
                                    if !g_fids.is_empty() || !s_fids.is_empty() {
                                        define_property_accessors.push(AttachedClassAccessor {
                                            attach_inst: Some(call_iid),
                                            class_site: cls_site,
                                            is_static,
                                            prop,
                                            getter: g_fids.first().copied(),
                                            setter: s_fids.first().copied(),
                                        });
                                    }
                                } else {
                                    for &gf in g_fids.iter() {
                                        define_property_accessors.push(AttachedClassAccessor {
                                            attach_inst: Some(call_iid),
                                            class_site: cls_site,
                                            is_static,
                                            prop,
                                            getter: Some(gf),
                                            setter: None,
                                        });
                                    }
                                    for &sf in s_fids.iter() {
                                        define_property_accessors.push(AttachedClassAccessor {
                                            attach_inst: Some(call_iid),
                                            class_site: cls_site,
                                            is_static,
                                            prop,
                                            getter: None,
                                            setter: Some(sf),
                                        });
                                    }
                                }
                                if !is_static && !v_fids.is_empty() {
                                    let seen = define_property_methods_seen
                                        .entry((cls_site, prop))
                                        .or_default();
                                    let list = define_property_methods
                                        .entry((cls_site, prop))
                                        .or_default();
                                    for &v_fid in v_fids.iter() {
                                        if seen.insert(v_fid) {
                                            list.push(v_fid);
                                        }
                                    }
                                }
                            }
                        }
                    } else if let Some(td) = tracked_descs.get_mut(&pdesc) {
                        if !td.uncertain_cands_ready {
                            let mut seen_g: DetHashSet<FuncId> = DetHashSet::default();
                            let mut seen_s: DetHashSet<FuncId> = DetHashSet::default();
                            let mut seen_v: DetHashSet<FuncId> = DetHashSet::default();
                            if let Some(f) =
                                extract_object_method_func(module, &obj_props, pdesc, "get")
                                && seen_g.insert(f)
                            {
                                td.uncertain_getters.push(f);
                            }
                            if let Some(f) =
                                extract_object_method_func(module, &obj_props, pdesc, "set")
                                && seen_s.insert(f)
                            {
                                td.uncertain_setters.push(f);
                            }
                            if let Some(f) =
                                extract_object_method_func(module, &obj_props, pdesc, "value")
                                && !matches!(
                                    module.func(f).map(|fd| fd.kind),
                                    Some(FunctionKind::Getter | FunctionKind::Setter)
                                )
                                && seen_v.insert(f)
                            {
                                td.uncertain_values.push(f);
                            }
                            let mut collect_desc_entry = |key: Sym, rv: DescRawVal| {
                                if Some(key) == desc_syms.get {
                                    let info = resolve_desc_callables(
                                        module,
                                        &peeled,
                                        &peel_with_lex,
                                        callable_carriers_opt.as_ref(),
                                        rv,
                                        false,
                                    );
                                    for f in info.funcs {
                                        if seen_g.insert(f) {
                                            td.uncertain_getters.push(f);
                                        }
                                    }
                                    td.included_saturated_g |= info.uses_saturated_all;
                                } else if Some(key) == desc_syms.set {
                                    let info = resolve_desc_callables(
                                        module,
                                        &peeled,
                                        &peel_with_lex,
                                        callable_carriers_opt.as_ref(),
                                        rv,
                                        false,
                                    );
                                    for f in info.funcs {
                                        if seen_s.insert(f) {
                                            td.uncertain_setters.push(f);
                                        }
                                    }
                                    td.included_saturated_s |= info.uses_saturated_all;
                                } else if Some(key) == desc_syms.value {
                                    let info = resolve_desc_callables(
                                        module,
                                        &peeled,
                                        &peel_with_lex,
                                        callable_carriers_opt.as_ref(),
                                        rv,
                                        true,
                                    );
                                    for f in info.funcs {
                                        if seen_v.insert(f) {
                                            td.uncertain_values.push(f);
                                        }
                                    }
                                    td.included_saturated_v |= info.uses_saturated_all;
                                }
                            };
                            for &(k, rv) in &td.static_props {
                                collect_desc_entry(k, rv);
                            }
                            for w in &td.writes {
                                collect_desc_entry(w.key, DescRawVal::SsaVal(w.val));
                            }
                            td.uncertain_cands_ready = true;
                        }
                        let cands_total = td
                            .uncertain_getters
                            .len()
                            .saturating_add(td.uncertain_setters.len())
                            .saturating_add(td.uncertain_values.len());
                        let pair_overflow = td.distinct_target_count.saturating_mul(cands_total)
                            > MAX_UNCERTAIN_PAIR_BUDGET;
                        if emitted_uncertain_desc_targets.insert((pdesc, cls_site, is_static, prop))
                        {
                            if td.included_saturated_g {
                                sat_getter_keys.push(AccessorKey {
                                    class_site: cls_site,
                                    placement: Placement::from_is_static(is_static),
                                    prop,
                                });
                            }
                            if td.included_saturated_s {
                                sat_setter_keys.push(AccessorKey {
                                    class_site: cls_site,
                                    placement: Placement::from_is_static(is_static),
                                    prop,
                                });
                            }
                            if td.included_saturated_v {
                                let target = ClassPropTarget {
                                    class_site: cls_site,
                                    prop,
                                };
                                if is_static {
                                    sat_method_static_targets.push(target);
                                } else {
                                    sat_method_inst_targets.push(target);
                                }
                            }
                            if pair_overflow {
                                if td.overflow_accessor_keys.is_empty() {
                                    overflowed_pdescs.push(pdesc);
                                }
                                td.overflow_accessor_keys.push(AccessorKey {
                                    class_site: cls_site,
                                    placement: Placement::from_is_static(is_static),
                                    prop,
                                });
                                let target = ClassPropTarget {
                                    class_site: cls_site,
                                    prop,
                                };
                                if is_static {
                                    td.overflow_static_targets.push(target);
                                } else {
                                    td.overflow_inst_targets.push(target);
                                }
                            } else {
                                if td.uncertain_getters.len() <= 1
                                    && td.uncertain_setters.len() <= 1
                                {
                                    if !td.uncertain_getters.is_empty()
                                        || !td.uncertain_setters.is_empty()
                                    {
                                        define_property_accessors.push(AttachedClassAccessor {
                                            attach_inst: Some(call_iid),
                                            class_site: cls_site,
                                            is_static,
                                            prop,
                                            getter: td.uncertain_getters.first().copied(),
                                            setter: td.uncertain_setters.first().copied(),
                                        });
                                    }
                                } else {
                                    for &gf in &td.uncertain_getters {
                                        define_property_accessors.push(AttachedClassAccessor {
                                            attach_inst: Some(call_iid),
                                            class_site: cls_site,
                                            is_static,
                                            prop,
                                            getter: Some(gf),
                                            setter: None,
                                        });
                                    }
                                    for &sf in &td.uncertain_setters {
                                        define_property_accessors.push(AttachedClassAccessor {
                                            attach_inst: Some(call_iid),
                                            class_site: cls_site,
                                            is_static,
                                            prop,
                                            getter: None,
                                            setter: Some(sf),
                                        });
                                    }
                                }
                                if !is_static && !td.uncertain_values.is_empty() {
                                    let seen = define_property_methods_seen
                                        .entry((cls_site, prop))
                                        .or_default();
                                    let list = define_property_methods
                                        .entry((cls_site, prop))
                                        .or_default();
                                    for &vf in &td.uncertain_values {
                                        if seen.insert(vf) {
                                            list.push(vf);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if !is_static {
                        define_property_inst_data_props.push(DefinePropInstOverride {
                            call_iid,
                            class_site: cls_site,
                            prop,
                            is_definite_data: false,
                        });
                    } else {
                        define_property_static_overrides.push((cls_site, prop));
                    }
                }
            }
        }
        for mut eb in exact_overflow_epochs {
            eb.accessor_keys
                .sort_unstable_by_key(|ak| (ak.class_site, ak.placement.is_static(), ak.prop));
            eb.accessor_keys.dedup();
            eb.inst_targets.sort_unstable();
            eb.inst_targets.dedup();
            eb.static_targets.sort_unstable();
            eb.static_targets.dedup();
            overflow_define_property_groups.push(OverflowDefinePropertyGroup {
                accessor_keys: eb.accessor_keys.into_boxed_slice(),
                inst_targets: eb.inst_targets.into_boxed_slice(),
                static_targets: eb.static_targets.into_boxed_slice(),
                getters: eb.getters,
                setters: eb.setters,
                methods: eb.methods,
                is_saturated_carrier_group: false,
            });
        }
        if !overflowed_pdescs.is_empty() {
            overflowed_pdescs.sort_unstable_by_key(|v| v.raw());
            overflowed_pdescs.dedup();
            for pdesc in overflowed_pdescs {
                let Some(mut td) = tracked_descs.remove(&pdesc) else {
                    continue;
                };
                td.overflow_accessor_keys
                    .sort_unstable_by_key(|ak| (ak.class_site, ak.placement.is_static(), ak.prop));
                td.overflow_accessor_keys.dedup();
                td.overflow_inst_targets.sort_unstable();
                td.overflow_inst_targets.dedup();
                td.overflow_static_targets.sort_unstable();
                td.overflow_static_targets.dedup();
                td.uncertain_getters.sort_unstable_by_key(|f| f.raw());
                td.uncertain_getters.dedup();
                td.uncertain_setters.sort_unstable_by_key(|f| f.raw());
                td.uncertain_setters.dedup();
                td.uncertain_values.sort_unstable_by_key(|f| f.raw());
                td.uncertain_values.dedup();
                overflow_define_property_groups.push(OverflowDefinePropertyGroup {
                    accessor_keys: td.overflow_accessor_keys.into_boxed_slice(),
                    inst_targets: td.overflow_inst_targets.into_boxed_slice(),
                    static_targets: td.overflow_static_targets.into_boxed_slice(),
                    getters: std::sync::Arc::from(td.uncertain_getters),
                    setters: std::sync::Arc::from(td.uncertain_setters),
                    methods: std::sync::Arc::from(td.uncertain_values),
                    is_saturated_carrier_group: false,
                });
            }
        }
        if let Some(ref cc) = callable_carriers_opt {
            let empty_funcs: std::sync::Arc<[FuncId]> = std::sync::Arc::from([]);
            let split_targets_from_keys =
                |keys: &[AccessorKey]| -> (Box<[ClassPropTarget]>, Box<[ClassPropTarget]>) {
                    let mut inst_ts: Vec<ClassPropTarget> = Vec::new();
                    let mut static_ts: Vec<ClassPropTarget> = Vec::new();
                    for ak in keys {
                        let t = ClassPropTarget {
                            class_site: ak.class_site,
                            prop: ak.prop,
                        };
                        if ak.placement.is_static() {
                            static_ts.push(t);
                        } else {
                            inst_ts.push(t);
                        }
                    }
                    inst_ts.sort_unstable();
                    inst_ts.dedup();
                    static_ts.sort_unstable();
                    static_ts.dedup();
                    (inst_ts.into_boxed_slice(), static_ts.into_boxed_slice())
                };
            if !sat_getter_keys.is_empty() && !cc.saturated_all_funcs_arc().is_empty() {
                sat_getter_keys
                    .sort_unstable_by_key(|ak| (ak.class_site, ak.placement.is_static(), ak.prop));
                sat_getter_keys.dedup();
                let (inst_targets, static_targets) = split_targets_from_keys(&sat_getter_keys);
                overflow_define_property_groups.push(OverflowDefinePropertyGroup {
                    accessor_keys: sat_getter_keys.into_boxed_slice(),
                    inst_targets,
                    static_targets,
                    getters: std::sync::Arc::clone(cc.saturated_all_funcs_arc()),
                    setters: std::sync::Arc::clone(&empty_funcs),
                    methods: std::sync::Arc::clone(&empty_funcs),
                    is_saturated_carrier_group: true,
                });
            }
            if !sat_setter_keys.is_empty() && !cc.saturated_all_funcs_arc().is_empty() {
                sat_setter_keys
                    .sort_unstable_by_key(|ak| (ak.class_site, ak.placement.is_static(), ak.prop));
                sat_setter_keys.dedup();
                let (inst_targets, static_targets) = split_targets_from_keys(&sat_setter_keys);
                overflow_define_property_groups.push(OverflowDefinePropertyGroup {
                    accessor_keys: sat_setter_keys.into_boxed_slice(),
                    inst_targets,
                    static_targets,
                    getters: std::sync::Arc::clone(&empty_funcs),
                    setters: std::sync::Arc::clone(cc.saturated_all_funcs_arc()),
                    methods: std::sync::Arc::clone(&empty_funcs),
                    is_saturated_carrier_group: true,
                });
            }
            if (!sat_method_inst_targets.is_empty() || !sat_method_static_targets.is_empty())
                && !cc.saturated_non_accessor_funcs_arc().is_empty()
            {
                sat_method_inst_targets.sort_unstable();
                sat_method_inst_targets.dedup();
                sat_method_static_targets.sort_unstable();
                sat_method_static_targets.dedup();
                let mut method_aks: Vec<AccessorKey> = Vec::with_capacity(
                    sat_method_inst_targets
                        .len()
                        .saturating_add(sat_method_static_targets.len()),
                );
                for &t in &sat_method_inst_targets {
                    method_aks.push(AccessorKey {
                        class_site: t.class_site,
                        placement: Placement::Instance,
                        prop: t.prop,
                    });
                }
                for &t in &sat_method_static_targets {
                    method_aks.push(AccessorKey {
                        class_site: t.class_site,
                        placement: Placement::Static,
                        prop: t.prop,
                    });
                }
                method_aks
                    .sort_unstable_by_key(|ak| (ak.class_site, ak.placement.is_static(), ak.prop));
                method_aks.dedup();
                overflow_define_property_groups.push(OverflowDefinePropertyGroup {
                    accessor_keys: method_aks.into_boxed_slice(),
                    inst_targets: sat_method_inst_targets.into_boxed_slice(),
                    static_targets: sat_method_static_targets.into_boxed_slice(),
                    getters: std::sync::Arc::clone(&empty_funcs),
                    setters: std::sync::Arc::clone(&empty_funcs),
                    methods: std::sync::Arc::clone(cc.saturated_non_accessor_funcs_arc()),
                    is_saturated_carrier_group: true,
                });
            }
        }
    }

    let used_const_string_analysis = const_strings.get().is_some();

    ArkUiV2Scan {
        val_cls,
        saturated_val_cls,
        may_unknown_cls,
        proto_to_cls,
        proto_method_stores,
        class_decorator_1arg_calls,
        tslib_class_decorate_2arg_calls,
        clean_tslib_class_decorate_calls,
        observed_model_classes,
        view_decorated_classes,
        decorator_bookkeeping_calls,
        non_generic_define_property_calls,
        define_property_accessors,
        define_property_methods,
        define_property_inst_data_props,
        define_property_static_overrides,
        overflow_define_property_groups,
        object_builtin_unmutated,
        object_proto_clean,
        objs_with_own_accessors,
        ui_utils_identity_calls,
        v2_context_props,
        monitor_methods_by_class,
        v2_store_connects,
        v2_store_aux_calls,
        v2_synthetic_store_seeds,
        v2_synthetic_monitor_calls,
        repeat_steps,
        scanned_func_len,
        scanned_sym_len,
        used_const_string_analysis,
        unresolved_sym_lookups: unresolved_syms.into_iter().collect(),
    }
}

fn resolve_store_connect_key(
    module: &Module,
    explicit_key: ExplicitKey,
    type_cls_site: Option<InstId>,
    unresolved_syms: &mut BTreeSet<String>,
) -> (Option<Sym>, Option<String>) {
    match explicit_key {
        ExplicitKey::Const(ksym, kname) => (Some(ksym), Some(kname)),
        ExplicitKey::Dynamic => (None, None),
        ExplicitKey::Omitted => match type_cls_site.and_then(|cs| {
            resolve_class_default_key_sym_tracking(module, cs, Some(unresolved_syms))
        }) {
            Some((sym, clean_name)) => (Some(sym), Some(clean_name)),
            None => (None, None),
        },
    }
}

fn is_generator_object_val(module: &Module, val: ValueId) -> bool {
    let root = peel_value(module, val, CarrierPolicy::VALUE_GUARDS);
    matches!(
        module.value(root).and_then(|v| match v.def {
            ValueDef::Inst(iid) => module.inst(iid).map(|i| &i.op),
            _ => None,
        }),
        Some(Op::CreateGenerator { .. } | Op::CreateAsyncGenerator { .. })
    )
}

fn is_callable_candidate_val(module: &Module, pv: ValueId) -> bool {
    if peel_closure_func_with_policy(module, pv, CarrierPolicy::CALLABLE_NO_GENERATORS).is_some() {
        return true;
    }
    match module.value(pv).map(|v| v.def) {
        Some(ValueDef::Inst(iid)) => matches!(
            module.inst(iid).map(|i| &i.op),
            Some(Op::DefineFunc { .. } | Op::AllocClosure { .. })
        ),
        Some(ValueDef::Const(cid)) => {
            matches!(module.consts.get(cid), Some(ConstView::MethodRef { .. }))
        }
        _ => false,
    }
}

fn is_synthetic_monitor_call(module: &Module, callee: ValueId, args: &[ValueId]) -> bool {
    if args.len() != 1 {
        return false;
    }
    if is_synthetic_global_load(module, args[0], OHOS_V2_MONITOR_ARG_GLOBAL) {
        return true;
    }
    let pcal = peel_movs_and_hole_checks(module, callee);
    let Some(ValueDef::Inst(liid)) = module.value(pcal).map(|v| v.def) else {
        return false;
    };
    matches!(
        module.inst(liid).map(|i| &i.op),
        Some(Op::LoadProp { name, .. })
            if module
                .sym
                .resolve(*name)
                .is_some_and(|s| s.starts_with(OHOS_V2_SYNTH_MON_PREFIX))
    )
}

fn is_synthetic_global_load(module: &Module, val: ValueId, target_name: &str) -> bool {
    let pv = peel_movs_and_hole_checks(module, val);
    let Some(ValueDef::Inst(iid)) = module.value(pv).map(|v| v.def) else {
        return false;
    };
    matches!(
        module.inst(iid).map(|i| &i.op),
        Some(Op::TryGetGlobal { name, .. }) if module.sym.resolve(*name) == Some(target_name)
    )
}

fn extract_object_prop_val(
    module: &Module,
    obj_props: &HashMap<ValueId, BTreeMap<Sym, ValueId>>,
    pobj: ValueId,
    prop_name: &str,
) -> Option<ValueId> {
    let prop_sym = module.sym.get(prop_name)?;
    obj_props.get(&pobj)?.get(&prop_sym).copied()
}

fn extract_object_const_string_prop(
    module: &Module,
    obj_props: &HashMap<ValueId, BTreeMap<Sym, ValueId>>,
    resolve_str_sym: &dyn Fn(ValueId) -> Option<Sym>,
    pobj: ValueId,
    prop_name: &str,
) -> Option<(Sym, String)> {
    if let Some(v) = extract_object_prop_val(module, obj_props, pobj, prop_name)
        && let Some(ksym) = resolve_str_sym(v)
    {
        let kstr = module.sym.resolve(ksym).unwrap_or("").to_owned();
        return Some((ksym, kstr));
    }
    let ValueDef::Inst(iid) = module.value(pobj)?.def else {
        return None;
    };
    let Op::AllocObject { shape } = &module.inst(iid)?.op else {
        return None;
    };
    let ConstView::ObjectLiteral(entries) = module.consts.get(*shape)? else {
        return None;
    };
    for entry in entries {
        if let Some(ConstView::String(ksym)) = module.consts.get(entry.key)
            && module.sym.resolve(ksym) == Some(prop_name)
            && let Some(ConstView::String(vsym)) = module.consts.get(entry.value)
        {
            let vstr = module.sym.resolve(vsym).unwrap_or("").to_owned();
            return Some((vsym, vstr));
        }
    }
    None
}

fn is_raw_val_bool_true(
    module: &Module,
    peel_with_lex: &dyn Fn(ValueId) -> ValueId,
    raw: DescRawVal,
) -> bool {
    match raw {
        DescRawVal::StaticConst(cid) => {
            matches!(module.consts.get(cid), Some(ConstView::Bool(true)))
        }
        DescRawVal::SsaVal(v) => {
            let pv = peel_with_lex(v);
            match module.value(pv).map(|val| val.def) {
                Some(ValueDef::Const(cid)) => {
                    matches!(module.consts.get(cid), Some(ConstView::Bool(true)))
                }
                Some(ValueDef::Inst(ciid)) => match module.inst(ciid).map(|i| &i.op) {
                    Some(Op::LoadConst(cid)) => {
                        matches!(module.consts.get(*cid), Some(ConstView::Bool(true)))
                    }
                    _ => false,
                },
                _ => false,
            }
        }
    }
}

fn is_definitely_non_callable_desc_data_val(
    module: &Module,
    peel_with_lex: &dyn Fn(ValueId) -> ValueId,
    raw: DescRawVal,
) -> bool {
    match raw {
        DescRawVal::StaticConst(cid) => !matches!(
            module.consts.get(cid),
            Some(ConstView::MethodRef { .. }) | None
        ),
        DescRawVal::SsaVal(v) => {
            let pv = peel_with_lex(v);
            erek_analysis::dataflow::definitely_not_callable(module, pv)
                || is_generator_object_val(module, pv)
        }
    }
}

fn resolve_desc_callables(
    module: &Module,
    peeled: &super::PeeledVals,
    peel_with_lex: &dyn Fn(ValueId) -> ValueId,
    callable_carriers: Option<&super::accessors::CallableCarrierIndex>,
    raw: DescRawVal,
    is_value_role: bool,
) -> ResolvedDescCallables {
    match resolve_desc_raw_val(module, peel_with_lex, raw, is_value_role) {
        ResolvedDescVal::ExplicitUndefined => ResolvedDescCallables {
            funcs: Vec::new(),
            uses_saturated_all: false,
            is_single_clean: true,
        },
        ResolvedDescVal::ResolvedMethod(f) => ResolvedDescCallables {
            funcs: vec![f],
            uses_saturated_all: false,
            is_single_clean: true,
        },
        ResolvedDescVal::OtherVal => {
            if is_value_role && is_definitely_non_callable_desc_data_val(module, peel_with_lex, raw)
            {
                return ResolvedDescCallables {
                    funcs: Vec::new(),
                    uses_saturated_all: false,
                    is_single_clean: true,
                };
            }
            if let (DescRawVal::SsaVal(v), Some(cc)) = (raw, callable_carriers) {
                let resolved = cc.resolve_any_callable(peeled, v).or_else(|| {
                    let pv = peel_with_lex(v);
                    (pv != v)
                        .then(|| cc.resolve_any_callable(peeled, pv))
                        .flatten()
                });
                if let Some(res) = resolved {
                    if res.saturated {
                        return ResolvedDescCallables {
                            funcs: Vec::new(),
                            uses_saturated_all: true,
                            is_single_clean: false,
                        };
                    }
                    let mut seen: DetHashSet<FuncId> = DetHashSet::default();
                    let mut funcs: Vec<FuncId> = Vec::new();
                    for &f in res.funcs {
                        if (!is_value_role
                            || !matches!(
                                module.func(f).map(|fd| fd.kind),
                                Some(FunctionKind::Getter | FunctionKind::Setter)
                            ))
                            && seen.insert(f)
                        {
                            funcs.push(f);
                        }
                    }
                    return ResolvedDescCallables {
                        funcs,
                        uses_saturated_all: false,
                        is_single_clean: false,
                    };
                }
            }
            ResolvedDescCallables {
                funcs: Vec::new(),
                uses_saturated_all: false,
                is_single_clean: false,
            }
        }
    }
}

fn resolve_desc_raw_val(
    module: &Module,
    peel_with_lex: &dyn Fn(ValueId) -> ValueId,
    raw: DescRawVal,
    reject_accessors: bool,
) -> ResolvedDescVal {
    match raw {
        DescRawVal::StaticConst(cid) => match module.consts.get(cid) {
            Some(ConstView::Undefined) => ResolvedDescVal::ExplicitUndefined,
            Some(ConstView::MethodRef { func, .. }) => {
                if reject_accessors
                    && matches!(
                        module.func(func).map(|fd| fd.kind),
                        Some(FunctionKind::Getter | FunctionKind::Setter)
                    )
                {
                    ResolvedDescVal::OtherVal
                } else {
                    ResolvedDescVal::ResolvedMethod(func)
                }
            }
            _ => ResolvedDescVal::OtherVal,
        },
        DescRawVal::SsaVal(v) => {
            let pv = peel_with_lex(v);
            let is_undef = match module.value(pv).map(|val| val.def) {
                Some(ValueDef::Const(cid)) => {
                    matches!(module.consts.get(cid), Some(ConstView::Undefined))
                }
                Some(ValueDef::Inst(ciid)) => match module.inst(ciid).map(|i| &i.op) {
                    Some(Op::LoadConst(cid)) => {
                        matches!(module.consts.get(*cid), Some(ConstView::Undefined))
                    }
                    _ => false,
                },
                _ => false,
            };
            if is_undef {
                return ResolvedDescVal::ExplicitUndefined;
            }
            if let Some(fid) =
                peel_closure_func_with_policy(module, pv, CarrierPolicy::CALLABLE_NO_GENERATORS)
            {
                if reject_accessors
                    && matches!(
                        module.func(fid).map(|fd| fd.kind),
                        Some(FunctionKind::Getter | FunctionKind::Setter)
                    )
                {
                    ResolvedDescVal::OtherVal
                } else {
                    ResolvedDescVal::ResolvedMethod(fid)
                }
            } else {
                ResolvedDescVal::OtherVal
            }
        }
    }
}

fn extract_object_method_func(
    module: &Module,
    obj_props: &HashMap<ValueId, BTreeMap<Sym, ValueId>>,
    pobj: ValueId,
    prop_name: &str,
) -> Option<FuncId> {
    if let Some(v) = extract_object_prop_val(module, obj_props, pobj, prop_name)
        && let Some(fid) =
            peel_closure_func_with_policy(module, v, CarrierPolicy::CALLABLE_NO_GENERATORS)
    {
        return Some(fid);
    }
    let ValueDef::Inst(iid) = module.value(pobj)?.def else {
        return None;
    };
    let Op::AllocObject { shape } = &module.inst(iid)?.op else {
        return None;
    };
    let ConstView::ObjectLiteral(entries) = module.consts.get(*shape)? else {
        return None;
    };
    for entry in entries {
        if let Some(ConstView::String(ksym)) = module.consts.get(entry.key)
            && module.sym.resolve(ksym) == Some(prop_name)
            && let Some(ConstView::MethodRef { func, .. }) = module.consts.get(entry.value)
        {
            return Some(func);
        }
    }
    None
}

fn extract_object_prop_class_const(
    module: &Module,
    pobj: ValueId,
    prop_name: &str,
    _val_cls: &HashMap<ValueId, Vec<InstId>>,
    _saturated_val_cls: &HashSet<ValueId>,
) -> Option<InstId> {
    let _ = (module, pobj, prop_name);
    None
}

fn collect_class_instance_methods(
    module: &Module,
    cls_site: InstId,
    proto_method_stores: &HashMap<InstId, BTreeMap<Sym, Vec<FuncId>>>,
) -> BTreeMap<Sym, Vec<FuncId>> {
    let mut out: BTreeMap<Sym, Vec<FuncId>> = BTreeMap::new();
    let Some(cls_inst) = module.inst(cls_site) else {
        return out;
    };
    if !matches!(cls_inst.op, Op::DefineClass(_) | Op::DefineSendableClass(_)) {
        return out;
    }
    cls_inst.op.for_each_class_method(module, |m| {
        if let Some(nsym) = m.key_sym
            && !m.is_static
            && !m.is_accessor()
        {
            let list = out.entry(nsym).or_default();
            if !list.contains(&m.func) {
                list.push(m.func);
            }
        }
    });
    if let Some(proto_methods) = proto_method_stores.get(&cls_site) {
        for (&name, fids) in proto_methods {
            let list = out.entry(name).or_default();
            for &mfid in fids {
                if !list.contains(&mfid) {
                    list.push(mfid);
                }
            }
        }
    }
    out
}

fn may_need_prepare_ohos_v2_fast(module: &Module) -> bool {
    if module.sym.get(OHOS_V2_STORE_SEED_GLOBAL).is_some()
        || module.sym.get(OHOS_V2_MONITOR_ARG_GLOBAL).is_some()
        || module.sym.get(OHOS_V2_IMONITOR_VALUE_FUNC).is_some()
    {
        return false;
    }
    let has_v2_sym = module.sym.get("AppStorageV2").is_some()
        || module.sym.get("PersistenceV2").is_some()
        || module.sym.get("Monitor").is_some()
        || module.sym.get("SyncMonitor").is_some();
    if !has_v2_sym {
        return false;
    }
    !(0..module.sym.len()).any(|si| {
        module
            .sym
            .resolve(Sym::new(si as u32))
            .is_some_and(|s| s.starts_with(OHOS_V2_SYNTH_MON_PREFIX))
    })
}

fn scan_needs_prepare_ohos_v2(module: &Module, scan: &ArkUiV2Scan) -> bool {
    let needs_store_seed = scan
        .v2_store_connects
        .values()
        .any(|c| store_connect_needs_seed(module, c));
    let needs_monitor_lowering = !needs_store_seed
        && scan.monitor_methods_by_class.iter().any(|(&cs, specs)| {
            let resolved = scan.resolved_monitor_funcs(module, cs);
            !resolved.is_empty()
                && specs.iter().any(|s| {
                    (s.has_dynamic_path || !s.watched_paths.is_empty())
                        && resolved.iter().any(|&(msym, _)| msym == s.method_sym)
                })
        });
    needs_store_seed || needs_monitor_lowering
}

fn try_plan_prepare_ohos_v2(
    module: &Module,
) -> Option<(ModuleLinkTable, StaticLexEnvIndex, ArkUiV2Scan)> {
    if !may_need_prepare_ohos_v2_fast(module) {
        return None;
    }
    let links = ModuleLinkTable::build_with_policy(module, None, crate::OHOS_SPECIFIER_POLICY);
    let lex_env = StaticLexEnvIndex::build(module, &links);
    let scan = scan_arkui_v2(module, &links, &lex_env);
    scan_needs_prepare_ohos_v2(module, &scan).then_some((links, lex_env, scan))
}

/// Fast idempotent check returning `true` iff `module` contains unlowered ArkUI V2
/// `AppStorageV2.connect` / `PersistenceV2.{connect, globalConnect}` store singletons
/// or `@ObservedV2` / `@ComponentV2` `@Monitor` / `@SyncMonitor` methods requiring
/// pre-analysis lowering.
pub(crate) fn needs_prepare_ohos_module(module: &Module) -> bool {
    try_plan_prepare_ohos_v2(module).is_some()
}

/// Copy-on-first-write counterpart to [`prepare_ohos_module`] that populates
/// and preserves `links`, `lex_env`, and `Arc<ArkUiV2Scan>` inside `ctx` when
/// no in-place ArkUI V2 lowering is needed (`0` `Module::clone()`), or mutates
/// `module.to_mut()` and invalidates `ctx` on first write.
pub(crate) fn prepare_ohos_module_cow(
    module: &mut std::borrow::Cow<'_, Module>,
    ctx: &mut erek_analysis::bridge::PrepareCtx,
) -> erek_analysis::bridge::PrepareStatus {
    if !may_need_prepare_ohos_v2_fast(module) {
        return erek_analysis::bridge::PrepareStatus::Unchanged;
    }
    let scan = ensure_arkui_v2_scan(module, ctx);
    if !scan_needs_prepare_ohos_v2(module, &scan) {
        return erek_analysis::bridge::PrepareStatus::Unchanged;
    }
    let links = match ctx.cached_links() {
        Some(links) => links,
        None => ctx.ensure_links(module),
    };
    apply_prepare_ohos_v2(module.to_mut(), links, &scan);
    ctx.invalidate_after_in_place_mutation();
    erek_analysis::bridge::PrepareStatus::Mutated
}

/// Idempotently lower ArkUI V2 `AppStorageV2` / `PersistenceV2` store seeding and
/// `@ObservedV2` `@Monitor` / `@SyncMonitor` reactive mutation dispatch in-place on `module`.
pub(crate) fn prepare_ohos_module(module: &mut Module) {
    let Some((links, _lex_env, scan)) = try_plan_prepare_ohos_v2(module) else {
        return;
    };
    apply_prepare_ohos_v2(module, &links, &scan);
}

fn apply_prepare_ohos_v2(module: &mut Module, links: &ModuleLinkTable, scan: &ArkUiV2Scan) {
    // Pre-intern clean `Type.name` symbols for any connected `DefineClass` so default
    // class-name keys and explicit string keys share identical `Sym` IDs.
    let mut class_seed_keys: BTreeMap<InstId, Vec<Option<String>>> = BTreeMap::new();
    for spec in scan.v2_store_connects.values() {
        let mut effective_name = spec.key_name.clone();
        if effective_name.is_none()
            && let Some(cs) = spec.type_cls_site
            && let Some((_, clean)) = resolve_class_default_key_sym(module, cs)
        {
            let _ = module.sym.intern(&clean);
            effective_name = Some(clean);
        } else if let Some(ref kname) = effective_name {
            let _ = module.sym.intern(kname);
        }
        if let Some(cs) = spec.type_cls_site {
            let list = class_seed_keys.entry(cs).or_default();
            if !list.contains(&effective_name) {
                list.push(effective_name);
            }
        }
    }

    let seed_global_sym = module.sym.intern(OHOS_V2_STORE_SEED_GLOBAL);
    let default_creator_prop_sym = module.sym.intern("defaultCreator");
    let undef_cid = module.consts.push(Const::Undefined);

    // 1. Emit per-key `new Type()` + `__erek_ohos_v2_store_seed__(key, inst)` at the
    //    end of each connected `Type`'s defining basic block (preserving SSA dominance
    //    and keeping distinct store keys on distinct heap allocation sites).
    for (cls_site, key_names) in class_seed_keys {
        let Some(cls_inst) = module.inst(cls_site).cloned() else {
            continue;
        };
        let Some(cls_val) = cls_inst.result else {
            continue;
        };
        let def_block = cls_inst.block;
        let insert_idx = block_before_terminator_pos(module, def_block);
        let mut new_insts = Vec::new();
        let undef_v =
            alloc_detached_inst_val(module, def_block, Op::LoadConst(undef_cid), &mut new_insts);
        let seed_fn = alloc_detached_inst_val(
            module,
            def_block,
            Op::TryGetGlobal {
                name: seed_global_sym,
                default: Some(undef_v),
            },
            &mut new_insts,
        );
        for key_opt in key_names {
            let seed_inst = alloc_detached_inst_val(
                module,
                def_block,
                Op::Call {
                    callee: cls_val,
                    this: None,
                    args: Vec::new(),
                    kind: CallKind::New,
                },
                &mut new_insts,
            );
            let key_val = match key_opt {
                Some(kstr) => {
                    let ksym = module.sym.intern(&kstr);
                    let kcid = module.consts.push(Const::String(ksym));
                    alloc_detached_inst_val(module, def_block, Op::LoadConst(kcid), &mut new_insts)
                }
                None => undef_v,
            };
            let _ = alloc_detached_inst_void(
                module,
                def_block,
                Op::Call {
                    callee: seed_fn,
                    this: None,
                    args: vec![key_val, seed_inst],
                    kind: CallKind::Direct,
                },
                &mut new_insts,
            );
        }
        if let Some(bb) = module.block_mut(def_block) {
            let pos = insert_idx.min(bb.insts.len());
            bb.insts.splice(pos..pos, new_insts);
        }
    }

    // 2. Emit `defaultCreator()` + `__erek_ohos_v2_store_seed__(key, val)` immediately
    //    before each `connect` / `globalConnect` call site carrying a `defaultCreator`.
    let mut dom_by_func: HashMap<FuncId, erek_ir::dom::Dominators> = HashMap::new();
    for (&connect_iid, spec) in &scan.v2_store_connects {
        if spec.default_creator_val.is_none() && spec.config_obj_val.is_none() {
            continue;
        }
        let b = spec.block;
        let Some(pos) = module
            .block(b)
            .and_then(|bb| bb.insts.iter().position(|&x| x == connect_iid))
        else {
            continue;
        };
        let creator_dominates =
            spec.default_creator_val
                .is_some_and(|cv| match module.value(cv).map(|v| v.def) {
                    Some(ValueDef::Const(_)) => true,
                    Some(ValueDef::Param(pidx)) => module
                        .func(spec.func)
                        .is_some_and(|fd| fd.params.get(pidx as usize) == Some(&cv)),
                    Some(ValueDef::Inst(ci)) => {
                        let Some(ci_inst) = module.inst(ci) else {
                            return false;
                        };
                        let ci_block = ci_inst.block;
                        if ci_block == b {
                            module
                                .block(b)
                                .is_some_and(|bb| bb.insts[..pos].contains(&ci))
                        } else {
                            let dom = dom_by_func.entry(spec.func).or_insert_with(|| {
                                erek_ir::dom::Dominators::compute(module, spec.func)
                            });
                            dom.dominates(ci_block, b)
                        }
                    }
                    Some(ValueDef::ExceptionParam(hb)) => {
                        if hb == b {
                            true
                        } else {
                            let dom = dom_by_func.entry(spec.func).or_insert_with(|| {
                                erek_ir::dom::Dominators::compute(module, spec.func)
                            });
                            dom.dominates(hb, b)
                        }
                    }
                    None => false,
                });
        let cfg_is_alloc_obj = spec
            .config_obj_val
            .is_some_and(|cv| is_alloc_object_val(module, cv));
        if spec.key_name.is_none() && spec.type_cls_site.is_none() {
            let direct_callable = creator_dominates
                && spec.default_creator_val.is_some_and(|v| {
                    peel_closure_func_with_policy(module, v, CarrierPolicy::CALLABLE_NO_GENERATORS)
                        .is_some()
                });
            if !direct_callable && !cfg_is_alloc_obj {
                continue;
            }
        }
        let mut new_insts = Vec::new();
        let creator_callee = if creator_dominates {
            match spec.default_creator_val {
                Some(v) => v,
                None => continue,
            }
        } else if let Some(cfg_v) = spec.config_obj_val {
            alloc_detached_inst_val(
                module,
                b,
                Op::LoadProp {
                    object: cfg_v,
                    name: default_creator_prop_sym,
                },
                &mut new_insts,
            )
        } else {
            continue;
        };
        let undef_v = alloc_detached_inst_val(module, b, Op::LoadConst(undef_cid), &mut new_insts);
        let created_v = alloc_detached_inst_val(
            module,
            b,
            Op::Call {
                callee: creator_callee,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
            &mut new_insts,
        );
        let key_val = match &spec.key_name {
            Some(kstr) => {
                let ksym = module.sym.intern(kstr);
                let kcid = module.consts.push(Const::String(ksym));
                alloc_detached_inst_val(module, b, Op::LoadConst(kcid), &mut new_insts)
            }
            None => undef_v,
        };
        let seed_fn = alloc_detached_inst_val(
            module,
            b,
            Op::TryGetGlobal {
                name: seed_global_sym,
                default: Some(undef_v),
            },
            &mut new_insts,
        );
        let _ = alloc_detached_inst_void(
            module,
            b,
            Op::Call {
                callee: seed_fn,
                this: None,
                args: vec![key_val, created_v],
                kind: CallKind::Direct,
            },
            &mut new_insts,
        );
        if let Some(bb) = module.block_mut(b)
            && let Some(cur_pos) = bb.insts.iter().position(|&x| x == connect_iid)
        {
            bb.insts.splice(cur_pos..cur_pos, new_insts);
        }
    }

    // 3. Lower `@ObservedV2` and `@ComponentV2` `@Monitor` / `@SyncMonitor` reactive mutation dispatch.
    scan.lower_v2_monitors(module, links);
}

fn const_array_index(module: &Module, v: ValueId) -> Option<usize> {
    let pv = peel_movs_and_hole_checks(module, v);
    let cid = match module.value(pv)?.def {
        ValueDef::Const(c) => c,
        ValueDef::Inst(iid) => match &module.inst(iid)?.op {
            Op::LoadConst(c) => *c,
            _ => return None,
        },
        _ => return None,
    };
    match module.consts.get(cid)? {
        ConstView::Int32(n) => ((n as i32) >= 0).then_some(n as usize),
        ConstView::Int64(n) => usize::try_from(n).ok(),
        ConstView::UInt64(n) => usize::try_from(n).ok(),
        ConstView::Number(bits) => {
            let f = f64::from_bits(bits);
            if f.is_finite() && f >= 0.0 && f.fract() == 0.0 && f <= (u32::MAX as f64) {
                Some(f as usize)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn const_array_items(module: &Module, cid: erek_ir::ConstId) -> Option<&[erek_ir::ConstId]> {
    match module.consts.get(cid)? {
        ConstView::ArrayLiteral(items) | ConstView::TypedArrayLiteral { items, .. } => Some(items),
        _ => None,
    }
}

fn const_val_array_items(module: &Module, v: ValueId) -> Option<&[erek_ir::ConstId]> {
    let pv = peel_movs_and_hole_checks(module, v);
    let cid = match module.value(pv)?.def {
        ValueDef::Const(c) => c,
        ValueDef::Inst(iid) => match &module.inst(iid)?.op {
            Op::LoadConst(c) => *c,
            _ => return None,
        },
        _ => return None,
    };
    const_array_items(module, cid)
}

fn record_monitor_path_sym(
    module: &Module,
    psym: Sym,
    watched_paths: &mut Vec<Vec<Sym>>,
    has_dynamic_path: &mut bool,
    unresolved_syms: &mut BTreeSet<String>,
) {
    let Some(pstr) = module.sym.resolve(psym) else {
        *has_dynamic_path = true;
        return;
    };
    let trimmed = pstr.trim();
    if trimmed.is_empty() {
        return;
    }
    let mut segs: Vec<Sym> = Vec::new();
    let mut all_present = true;
    let mut malformed = false;
    for raw_seg in trimmed.split('.') {
        let seg = raw_seg.trim();
        if seg.is_empty() {
            malformed = true;
            break;
        }
        match module.sym.get(seg) {
            Some(ssym) => {
                segs.push(ssym);
            }
            None => {
                unresolved_syms.insert(seg.to_owned());
                let ob_seg = format!("__ob_{seg}");
                if let Some(ob_sym) = module.sym.get(&ob_seg) {
                    segs.push(ob_sym);
                } else {
                    unresolved_syms.insert(ob_seg);
                    all_present = false;
                    break;
                }
            }
        }
    }
    if malformed {
        *has_dynamic_path = true;
    } else if all_present && !segs.is_empty() && !watched_paths.contains(&segs) {
        watched_paths.push(segs);
    }
}

fn is_alloc_object_val(module: &Module, val: ValueId) -> bool {
    let pv = peel_movs_and_hole_checks(module, val);
    matches!(
        module.value(pv).and_then(|v| match v.def {
            ValueDef::Inst(iid) => module.inst(iid).map(|i| &i.op),
            _ => None,
        }),
        Some(Op::AllocObject { .. })
    )
}

pub(crate) fn is_generic_param_wrapper_connect(
    module: &Module,
    call_iid: InstId,
    spec: &V2StoreConnectSpec,
) -> bool {
    if spec.key.is_some() || spec.type_cls_site.is_some() {
        return false;
    }
    let has_concrete_creator = spec.default_creator_val.is_some_and(|v| {
        peel_closure_func_with_policy(module, v, CarrierPolicy::CALLABLE_NO_GENERATORS).is_some()
    }) || spec
        .config_obj_val
        .is_some_and(|cv| is_alloc_object_val(module, cv));
    if has_concrete_creator {
        return false;
    }
    if spec.default_creator_val.is_none() && spec.config_obj_val.is_none() {
        return true;
    }
    match module.inst(call_iid).map(|i| &i.op) {
        Some(Op::Call { args, .. }) if !args.is_empty() => matches!(
            module
                .value(peel_movs_and_hole_checks(module, args[0]))
                .map(|v| v.def),
            Some(ValueDef::Param(_))
        ),
        _ => false,
    }
}

fn store_connect_needs_seed(module: &Module, spec: &V2StoreConnectSpec) -> bool {
    if spec.type_cls_site.is_some() {
        return true;
    }
    if spec.default_creator_val.is_none() && spec.config_obj_val.is_none() {
        return false;
    }
    if spec.key_name.is_none() {
        let direct_callable = spec.default_creator_val.is_some_and(|v| {
            peel_closure_func_with_policy(module, v, CarrierPolicy::CALLABLE_NO_GENERATORS)
                .is_some()
        });
        let cfg_is_alloc_obj = spec
            .config_obj_val
            .is_some_and(|cv| is_alloc_object_val(module, cv));
        return direct_callable || cfg_is_alloc_obj;
    }
    true
}

struct ResolvedClassMonitor {
    cls_site: InstId,
    cls_owner_cid: ClassId,
    cls_block: BlockId,
    cls_val: ValueId,
    ctor_fid: FuncId,
    monitor_fid: FuncId,
    synth_sym: Sym,
    watched_paths: Vec<Vec<Sym>>,
    has_dynamic_path: bool,
    allow_all_cids: bool,
    reachable_cids: HashSet<ClassId>,
}

impl ResolvedClassMonitor {
    #[inline]
    fn is_dyn_active_for(&self, caller_cid: ClassId) -> bool {
        self.has_dynamic_path && (self.allow_all_cids || self.reachable_cids.contains(&caller_cid))
    }
}

impl ArkUiV2Scan {
    fn lower_v2_monitors(&self, module: &mut Module, links: &ModuleLinkTable) {
        let mut class_monitors: Vec<ResolvedClassMonitor> = Vec::new();
        let mut monitor_idx_by_key: DetHashMap<(InstId, FuncId), usize> = DetHashMap::default();

        for (&cls_site, specs) in &self.monitor_methods_by_class {
            let resolved = self.resolved_monitor_funcs(module, cls_site);
            if resolved.is_empty() {
                continue;
            }
            let Some((cls_block, Some(cls_val), ctor_fid)) =
                module.inst(cls_site).and_then(|i| match &i.op {
                    Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                        Some((i.block, i.result, cls.ctor))
                    }
                    _ => None,
                })
            else {
                continue;
            };
            let cls_owner_cid = links
                .inst_class(module, cls_site)
                .or_else(|| module.func(ctor_fid).map(|fd| fd.class_id))
                .unwrap_or(ClassId::new(0));
            for spec in specs {
                for &(msym, mfid) in &resolved {
                    if msym != spec.method_sym {
                        continue;
                    }
                    if let Some(&idx) = monitor_idx_by_key.get(&(cls_site, mfid)) {
                        let existing = &mut class_monitors[idx];
                        existing.has_dynamic_path |= spec.has_dynamic_path;
                        for path in &spec.watched_paths {
                            if !existing.watched_paths.contains(path) {
                                existing.watched_paths.push(path.clone());
                            }
                        }
                    } else {
                        let idx = class_monitors.len();
                        monitor_idx_by_key.insert((cls_site, mfid), idx);
                        class_monitors.push(ResolvedClassMonitor {
                            cls_site,
                            cls_owner_cid,
                            cls_block,
                            cls_val,
                            ctor_fid,
                            monitor_fid: mfid,
                            synth_sym: msym,
                            watched_paths: spec.watched_paths.clone(),
                            has_dynamic_path: spec.has_dynamic_path,
                            allow_all_cids: false,
                            reachable_cids: HashSet::new(),
                        });
                    }
                }
            }
        }

        class_monitors.retain(|cm| cm.has_dynamic_path || !cm.watched_paths.is_empty());
        if class_monitors.is_empty() {
            return;
        }

        let mut all_monitor_fids: HashSet<FuncId> = HashSet::new();
        let mut ctor_monitors_by_fid: BTreeMap<FuncId, Vec<usize>> = BTreeMap::new();
        for (cm_idx, cm) in class_monitors.iter_mut().enumerate() {
            let synth_sym = module.sym.intern(&format!(
                "{OHOS_V2_SYNTH_MON_PREFIX}{}${}",
                cm.cls_site.index(),
                cm.monitor_fid.index()
            ));
            cm.synth_sym = synth_sym;
            all_monitor_fids.insert(cm.monitor_fid);
            let clist = ctor_monitors_by_fid.entry(cm.ctor_fid).or_default();
            if !clist.contains(&cm_idx) {
                clist.push(cm_idx);
            }
        }

        let (super_map, func_owner_classes) = self.collect_class_ownership_maps(module);
        let orig_func_count = module.functions.len();

        // Hoist O(1) `watched_leaf_syms` pre-filter across all explicit `watched_paths`
        // (`path[0]` root-replacement stores and `path.last()` nested-leaf stores, plus
        // stripped / `__ob_`-prefixed variants).
        let mut watched_leaf_syms: HashSet<Sym> = HashSet::new();
        let mut watched_base_names: HashSet<String> = HashSet::new();
        for cm in &class_monitors {
            for path in &cm.watched_paths {
                let Some(&first_seg) = path.first() else {
                    continue;
                };
                let last_seg = *path.last().unwrap_or(&first_seg);
                for seg_sym in [first_seg, last_seg] {
                    watched_leaf_syms.insert(seg_sym);
                    if let Some(raw) = module.sym.resolve(seg_sym) {
                        let base = raw.strip_prefix("__ob_").unwrap_or(raw);
                        if let Some(s) = module.sym.get(base) {
                            watched_leaf_syms.insert(s);
                        }
                        if let Some(s) = module.sym.get(&format!("__ob_{base}")) {
                            watched_leaf_syms.insert(s);
                        }
                        watched_base_names.insert(base.to_owned());
                    }
                }
            }
        }
        if !watched_base_names.is_empty() {
            for ls in module.sym.lossy_syms() {
                if let Some(raw) = module.sym.resolve(ls) {
                    let base = raw.strip_prefix("__ob_").unwrap_or(raw);
                    if watched_base_names.contains(base) {
                        watched_leaf_syms.insert(ls);
                    }
                }
            }
        }

        // Precompute cross-module reachability for any monitor with `has_dynamic_path`.
        if class_monitors.iter().any(|cm| cm.has_dynamic_path) {
            let mut globally_reachable_cls: HashSet<InstId> = HashSet::new();
            let mut mark_global_cls = |seed_cls: InstId| {
                let mut stack = vec![seed_cls];
                while let Some(cur) = stack.pop() {
                    if !globally_reachable_cls.insert(cur) {
                        continue;
                    }
                    if let Some(sups) = super_map.get(&cur) {
                        for &s in sups {
                            if !globally_reachable_cls.contains(&s) {
                                stack.push(s);
                            }
                        }
                    }
                }
            };
            for spec in self.v2_store_connects.values() {
                if let Some(cs) = spec.type_cls_site {
                    mark_global_cls(cs);
                } else if let Some(dc_fid) = spec.default_creator_val.and_then(|v| {
                    peel_closure_func_with_policy(module, v, CarrierPolicy::CALLABLE_NO_GENERATORS)
                }) && let Some(dc_fd) = module.func(dc_fid)
                {
                    for &b in &dc_fd.blocks {
                        let Some(bb) = module.block(b) else { continue };
                        for &iid in &bb.insts {
                            if let Some(Op::Call {
                                callee,
                                kind: CallKind::New | CallKind::NewSpread,
                                ..
                            }) = module.inst(iid).map(|i| &i.op)
                            {
                                let pcal = peel_movs_and_hole_checks(module, *callee);
                                if let Some(cs) =
                                    self.val_cls.get(callee).or_else(|| self.val_cls.get(&pcal))
                                {
                                    for &c in cs {
                                        mark_global_cls(c);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let mut rev_imports: HashMap<ClassId, Vec<ClassId>> = HashMap::new();
            let mut add_rev_edge = |target_cid: ClassId, importer_cid: ClassId| {
                if target_cid == importer_cid {
                    return;
                }
                let list = rev_imports.entry(target_cid).or_default();
                if !list.contains(&importer_cid) {
                    list.push(importer_cid);
                }
            };
            for ci in 0..module.classes.len() {
                let importer_cid = ClassId::new(ci as u32);
                let mut req_idx = 0u32;
                loop {
                    if let Some(target_cid) = links.namespace_target(importer_cid, req_idx) {
                        add_rev_edge(target_cid, importer_cid);
                    } else if links.namespace_external(importer_cid, req_idx).is_none() {
                        break;
                    }
                    req_idx += 1;
                }
                let mut ext_idx = 0u32;
                while let Some(ext) = links.external_load(importer_cid, ext_idx) {
                    for sr in &ext.slots {
                        add_rev_edge(sr.class_id, importer_cid);
                    }
                    for &ncid in &ext.namespace_classes {
                        add_rev_edge(ncid, importer_cid);
                    }
                    ext_idx += 1;
                }
                if let Some(exp_map) = links.namespace_exports(importer_cid) {
                    for slots in exp_map.values() {
                        for sr in slots {
                            add_rev_edge(sr.class_id, importer_cid);
                        }
                    }
                }
                if let Some(sub_map) = links.namespace_submodules(importer_cid) {
                    for cids in sub_map.values() {
                        for &tcid in cids {
                            add_rev_edge(tcid, importer_cid);
                        }
                    }
                }
            }

            for fi in 0..orig_func_count {
                let fid = FuncId::new(fi as u32);
                let Some(fd) = module.func(fid) else {
                    continue;
                };
                let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
                for &b in &fd.blocks {
                    let Some(bb) = module.block(b) else { continue };
                    for &iid in &bb.insts {
                        let Some(inst) = module.inst(iid) else {
                            continue;
                        };
                        match &inst.op {
                            Op::DynamicImport { .. } => {
                                if let Some(targets) = links.dynamic_import_targets(iid) {
                                    for &tcid in targets {
                                        add_rev_edge(tcid, f_cid);
                                    }
                                }
                            }
                            Op::RequireModule { specifier } => {
                                for efid in
                                    links.resolve_require_module(module, Some(fid), *specifier)
                                {
                                    let tcid = links
                                        .func_class(efid)
                                        .or_else(|| module.func(efid).map(|efd| efd.class_id))
                                        .unwrap_or(ClassId::new(0));
                                    add_rev_edge(tcid, f_cid);
                                }
                            }
                            Op::StoreGlobal { value, .. }
                            | Op::StoreGlobalRecord { value, .. }
                            | Op::TryStoreGlobal { value, .. } => {
                                self.mark_global_stored_classes(
                                    module,
                                    *value,
                                    &mut mark_global_cls,
                                );
                            }
                            Op::StoreProp { object, value, .. }
                            | Op::StoreOwnPropName { object, value, .. }
                            | Op::StorePropDyn { object, value, .. }
                            | Op::StoreOwnPropDyn { object, value, .. }
                                if is_global_obj_val(module, *object) =>
                            {
                                self.mark_global_stored_classes(
                                    module,
                                    *value,
                                    &mut mark_global_cls,
                                );
                            }
                            _ => {}
                        }
                    }
                }
            }

            for cm in &mut class_monitors {
                if !cm.has_dynamic_path {
                    continue;
                }
                if globally_reachable_cls.contains(&cm.cls_site) {
                    cm.allow_all_cids = true;
                    continue;
                }
                let mut reachable: HashSet<ClassId> = HashSet::new();
                let mut work = vec![cm.cls_owner_cid];
                reachable.insert(cm.cls_owner_cid);
                while let Some(cur_cid) = work.pop() {
                    if let Some(importers) = rev_imports.get(&cur_cid) {
                        for &imp_cid in importers {
                            if reachable.insert(imp_cid) {
                                work.push(imp_cid);
                            }
                        }
                    }
                }
                cm.reachable_cids = reachable;
            }
        }

        let mut imonitor_helper: Option<IMonitorSynthCtx> = None;

        for fi in 0..orig_func_count {
            let fid = FuncId::new(fi as u32);
            if all_monitor_fids.contains(&fid) {
                continue;
            }
            let caller_cid = links
                .func_class(fid)
                .or_else(|| module.func(fid).map(|fd| fd.class_id))
                .unwrap_or(ClassId::new(0));
            let any_dyn_active_for_caller = class_monitors
                .iter()
                .any(|cm| cm.is_dyn_active_for(caller_cid));
            let enclosing_this = match param_binding(module, fid) {
                ParamBinding::Precise {
                    this_slot: Some(ts),
                    ..
                } => module
                    .func(fid)
                    .and_then(|fd| fd.params.get(ts).copied())
                    .map(|tv| peel_movs_and_hole_checks(module, tv)),
                _ => None,
            };
            let enclosing_owners = func_owner_classes
                .get(&fid)
                .map(Vec::as_slice)
                .unwrap_or(&[]);

            let ctor_cm_indices: &[usize] = ctor_monitors_by_fid
                .get(&fid)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let ctor_self_this = (!ctor_cm_indices.is_empty())
                .then_some(enclosing_this)
                .flatten();
            let mut ctor_deferred_cms: Vec<usize> = Vec::new();
            if ctor_self_this.is_some() {
                for &cm_idx in ctor_cm_indices {
                    if class_monitors[cm_idx].has_dynamic_path
                        && !ctor_deferred_cms.contains(&cm_idx)
                    {
                        ctor_deferred_cms.push(cm_idx);
                    }
                }
            }

            let blocks = module
                .func(fid)
                .map(|fd| fd.blocks.clone())
                .unwrap_or_default();
            for b in &blocks {
                let b = *b;
                let orig_insts = module
                    .block(b)
                    .map(|bb| bb.insts.clone())
                    .unwrap_or_default();
                #[derive(Clone, Copy)]
                struct MonitorHookTarget {
                    root_v: ValueId,
                    cm_idx: usize,
                    prop_sym_opt: Option<Sym>,
                    stored_val: ValueId,
                }

                let mut hooks_to_emit: Vec<(InstId, Vec<MonitorHookTarget>)> = Vec::new();
                for &iid in &orig_insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::StoreProp {
                            object: obj_v,
                            name: prop_sym,
                            value: stored_val,
                        }
                        | Op::StoreOwnPropName {
                            object: obj_v,
                            name: prop_sym,
                            value: stored_val,
                            ..
                        } => {
                            let obj_v = *obj_v;
                            let prop_sym = *prop_sym;
                            let stored_val = *stored_val;

                            if !any_dyn_active_for_caller && !watched_leaf_syms.contains(&prop_sym)
                            {
                                continue;
                            }

                            let mut targets: Vec<MonitorHookTarget> = Vec::new();
                            for (cm_idx, cm) in class_monitors.iter().enumerate() {
                                let mut candidate_roots: Vec<ValueId> = Vec::new();
                                if cm.is_dyn_active_for(caller_cid) {
                                    candidate_roots.push(obj_v);
                                }
                                for path in &cm.watched_paths {
                                    if path.is_empty() {
                                        continue;
                                    }
                                    if monitor_seg_matches(module, prop_sym, path[0])
                                        && !candidate_roots.contains(&obj_v)
                                    {
                                        candidate_roots.push(obj_v);
                                    }
                                    if path.len() >= 2
                                        && let Some(&last_seg) = path.last()
                                        && monitor_seg_matches(module, prop_sym, last_seg)
                                        && let Some(root_v) = walk_load_prop_chain(
                                            module,
                                            obj_v,
                                            &path[..path.len() - 1],
                                        )
                                        && !candidate_roots.contains(&root_v)
                                    {
                                        candidate_roots.push(root_v);
                                    }
                                }

                                for root_v in candidate_roots {
                                    if cm.ctor_fid == fid
                                        && ctor_self_this.is_some_and(|tv| {
                                            peel_movs(module, root_v) == peel_movs(module, tv)
                                                || peel_movs_and_hole_checks(module, root_v) == tv
                                        })
                                    {
                                        if !is_const_primitive_val(module, stored_val)
                                            && !ctor_deferred_cms.contains(&cm_idx)
                                        {
                                            ctor_deferred_cms.push(cm_idx);
                                        }
                                        continue;
                                    }
                                    if self.receiver_is_unrelated_to_class(
                                        module,
                                        &super_map,
                                        enclosing_this,
                                        enclosing_owners,
                                        root_v,
                                        cm.cls_site,
                                    ) {
                                        continue;
                                    }
                                    if !targets
                                        .iter()
                                        .any(|t| t.root_v == root_v && t.cm_idx == cm_idx)
                                    {
                                        targets.push(MonitorHookTarget {
                                            root_v,
                                            cm_idx,
                                            prop_sym_opt: Some(prop_sym),
                                            stored_val,
                                        });
                                    }
                                }
                            }

                            if !targets.is_empty() {
                                hooks_to_emit.push((iid, targets));
                            }
                        }
                        Op::StorePropDyn { object: obj_v, .. }
                        | Op::StoreOwnPropDyn { object: obj_v, .. } => {
                            if let Some(tv) = ctor_self_this
                                && (peel_movs(module, *obj_v) == peel_movs(module, tv)
                                    || peel_movs_and_hole_checks(module, *obj_v) == tv)
                            {
                                for &cm_idx in ctor_cm_indices {
                                    if !ctor_deferred_cms.contains(&cm_idx) {
                                        ctor_deferred_cms.push(cm_idx);
                                    }
                                }
                            }
                        }
                        Op::Call {
                            callee,
                            this,
                            args,
                            kind: CallKind::Direct | CallKind::Dynamic,
                        } if args.len() >= 2 => {
                            let pcal = peel_movs_and_hole_checks(module, *callee);
                            let Some(ValueDef::Inst(liid)) = module.value(pcal).map(|v| v.def)
                            else {
                                continue;
                            };
                            let Some(Op::LoadProp {
                                object: recv_obj,
                                name: mname_sym,
                            }) = module.inst(liid).map(|i| &i.op)
                            else {
                                continue;
                            };
                            if !matches!(
                                module.sym.resolve(*mname_sym),
                                Some("initParam" | "updateParam")
                            ) {
                                continue;
                            }
                            if this.is_some_and(|t| {
                                peel_movs_and_hole_checks(module, t)
                                    != peel_movs_and_hole_checks(module, *recv_obj)
                            }) {
                                continue;
                            }
                            let root_v = this.unwrap_or(*recv_obj);
                            let key_arg = args[0];
                            let stored_val = args[1];
                            let key_sym_opt = const_string_sym(module, key_arg);
                            let mut targets: Vec<MonitorHookTarget> = Vec::new();
                            for (cm_idx, cm) in class_monitors.iter().enumerate() {
                                let matches_key = cm.is_dyn_active_for(caller_cid)
                                    || match key_sym_opt {
                                        Some(ks) => cm.watched_paths.iter().any(|p| {
                                            p.first().is_some_and(|&s0| {
                                                monitor_seg_matches(module, ks, s0)
                                            })
                                        }),
                                        None => !cm.watched_paths.is_empty(),
                                    };
                                if !matches_key {
                                    continue;
                                }
                                if self.receiver_is_unrelated_to_class(
                                    module,
                                    &super_map,
                                    enclosing_this,
                                    enclosing_owners,
                                    root_v,
                                    cm.cls_site,
                                ) {
                                    continue;
                                }
                                if !targets
                                    .iter()
                                    .any(|t| t.root_v == root_v && t.cm_idx == cm_idx)
                                {
                                    targets.push(MonitorHookTarget {
                                        root_v,
                                        cm_idx,
                                        prop_sym_opt: key_sym_opt,
                                        stored_val,
                                    });
                                }
                            }
                            if !targets.is_empty() {
                                hooks_to_emit.push((iid, targets));
                            }
                        }
                        _ => {}
                    }
                }

                for (hook_iid, targets) in hooks_to_emit {
                    let hctx = ensure_imonitor_synth_ctx(module, &mut imonitor_helper);
                    let mut new_insts = Vec::new();
                    for MonitorHookTarget {
                        root_v,
                        cm_idx,
                        prop_sym_opt,
                        stored_val,
                    } in targets
                    {
                        let cm = &class_monitors[cm_idx];
                        let mut val_inputs: Vec<ValueId> = Vec::new();
                        if let Some(prop_sym) = prop_sym_opt {
                            let matches_leaf = cm.has_dynamic_path
                                || cm.watched_paths.iter().any(|p| {
                                    p.last().is_some_and(|&ls| {
                                        monitor_seg_matches(module, prop_sym, ls)
                                    })
                                });
                            if matches_leaf {
                                val_inputs.push(stored_val);
                            }
                            for path in &cm.watched_paths {
                                if path.len() >= 2 && monitor_seg_matches(module, prop_sym, path[0])
                                {
                                    let leaves = load_watched_path_vals(
                                        module,
                                        b,
                                        stored_val,
                                        &path[1..],
                                        &mut new_insts,
                                    );
                                    for lv in leaves {
                                        if !val_inputs.contains(&lv) {
                                            val_inputs.push(lv);
                                        }
                                    }
                                }
                            }
                        }
                        if val_inputs.is_empty() {
                            val_inputs.push(stored_val);
                        }
                        let mon_arg = build_imonitor_arg_for_vals(
                            module,
                            b,
                            &val_inputs,
                            &hctx,
                            &mut new_insts,
                        );
                        emit_synth_monitor_call(
                            module,
                            b,
                            root_v,
                            cm.synth_sym,
                            mon_arg,
                            &mut new_insts,
                        );
                    }
                    if let Some(bb) = module.block_mut(b)
                        && let Some(pos) = bb.insts.iter().position(|&x| x == hook_iid)
                    {
                        bb.insts.splice((pos + 1)..(pos + 1), new_insts);
                    }
                }
            }

            if !ctor_deferred_cms.is_empty()
                && let Some(this_v) = ctor_self_this
            {
                // Inside a monitored class constructor, invoke its synthetic prototype monitor
                // hooks before `Op::Return` so all sibling fields are initialized first and
                // watched properties initialized on `this` populate `IMonitor.value()?.now`.
                for b in blocks {
                    let is_ret = module
                        .block(b)
                        .and_then(|bb| bb.insts.last().copied())
                        .and_then(|li| module.inst(li))
                        .is_some_and(|i| matches!(i.op, Op::Return { .. }));
                    if !is_ret {
                        continue;
                    }
                    let hctx = ensure_imonitor_synth_ctx(module, &mut imonitor_helper);
                    let insert_idx = block_before_terminator_pos(module, b);
                    let mut new_insts = Vec::new();
                    for &cm_idx in &ctor_deferred_cms {
                        let cm = &class_monitors[cm_idx];
                        let mut loaded_vals: Vec<ValueId> = Vec::new();
                        for path in &cm.watched_paths {
                            for lv in
                                load_watched_path_vals(module, b, this_v, path, &mut new_insts)
                            {
                                if !loaded_vals.contains(&lv) {
                                    loaded_vals.push(lv);
                                }
                            }
                        }
                        let mon_arg = build_imonitor_arg_for_vals(
                            module,
                            b,
                            &loaded_vals,
                            &hctx,
                            &mut new_insts,
                        );
                        emit_synth_monitor_call(
                            module,
                            b,
                            this_v,
                            cm.synth_sym,
                            mon_arg,
                            &mut new_insts,
                        );
                    }
                    if let Some(bb) = module.block_mut(b) {
                        let pos = insert_idx.min(bb.insts.len());
                        bb.insts.splice(pos..pos, new_insts);
                    }
                }
            }
        }

        // Attach unique synthetic prototype methods (`__erek_v2_mon$<cls>$<fid>`) onto
        // each `@ObservedV2` class's `prototype` right after `cls_site` so both
        // `ClassHierarchyIndex` and Rung-2 PTA filter monitor dispatches by receiver type.
        let proto_sym = module.sym.intern("prototype");
        let mut proto_attach_by_cls: BTreeMap<InstId, (BlockId, Vec<InstId>)> = BTreeMap::new();
        for cm in &class_monitors {
            let entry = proto_attach_by_cls
                .entry(cm.cls_site)
                .or_insert_with(|| (cm.cls_block, Vec::new()));
            let out = &mut entry.1;
            let proto_v = alloc_detached_inst_val(
                module,
                cm.cls_block,
                Op::LoadProp {
                    object: cm.cls_val,
                    name: proto_sym,
                },
                out,
            );
            let def_fn_v = alloc_detached_inst_val(
                module,
                cm.cls_block,
                Op::DefineFunc {
                    body: cm.monitor_fid,
                    env: erek_ir::EnvBase::Current,
                    captures: Vec::new(),
                    length: 1,
                },
                out,
            );
            let clos_v = alloc_detached_inst_val(
                module,
                cm.cls_block,
                Op::AllocClosure { func: def_fn_v },
                out,
            );
            let _ = alloc_detached_inst_void(
                module,
                cm.cls_block,
                Op::StoreProp {
                    object: proto_v,
                    name: cm.synth_sym,
                    value: clos_v,
                },
                out,
            );
        }
        for (cls_site, (cls_block, attach_insts)) in proto_attach_by_cls {
            if let Some(bb) = module.block_mut(cls_block)
                && let Some(pos) = bb.insts.iter().position(|&x| x == cls_site)
            {
                bb.insts.splice((pos + 1)..(pos + 1), attach_insts);
            }
        }
    }

    fn mark_global_stored_classes(
        &self,
        module: &Module,
        stored_val: ValueId,
        mark: &mut impl FnMut(InstId),
    ) {
        let pv = peel_movs_and_hole_checks(module, stored_val);
        if let Some(cs) = self
            .val_cls
            .get(&stored_val)
            .or_else(|| self.val_cls.get(&pv))
        {
            for &c in cs {
                mark(c);
            }
        }
        if let Some(ValueDef::Inst(def_iid)) = module.value(pv).map(|v| v.def)
            && let Some(Op::Call {
                callee,
                kind: CallKind::New | CallKind::NewSpread,
                ..
            }) = module.inst(def_iid).map(|i| &i.op)
        {
            let pcal = peel_movs_and_hole_checks(module, *callee);
            if let Some(cs) = self.val_cls.get(callee).or_else(|| self.val_cls.get(&pcal)) {
                for &c in cs {
                    mark(c);
                }
            }
        }
    }

    fn collect_class_ownership_maps(
        &self,
        module: &Module,
    ) -> (HashMap<InstId, Vec<InstId>>, HashMap<FuncId, Vec<InstId>>) {
        let mut super_map: HashMap<InstId, Vec<InstId>> = HashMap::new();
        let mut func_owners: HashMap<FuncId, Vec<InstId>> = HashMap::new();
        let push_owner = |map: &mut HashMap<FuncId, Vec<InstId>>, fid: FuncId, cls_site: InstId| {
            let list = map.entry(fid).or_default();
            if !list.contains(&cls_site) {
                list.push(cls_site);
            }
        };

        for fd in &module.functions {
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                            push_owner(&mut func_owners, cls.ctor, iid);
                            if let Some(hv) = cls.heritage {
                                let phv = peel_movs_and_hole_checks(module, hv);
                                if let Some(sups) =
                                    self.val_cls.get(&hv).or_else(|| self.val_cls.get(&phv))
                                {
                                    super_map.insert(iid, sups.clone());
                                }
                            }
                            inst.op.for_each_class_method(module, |m| {
                                push_owner(&mut func_owners, m.func, iid);
                            });
                            module.consts.visit_method_refs(cls.members, |mfid, _kind| {
                                push_owner(&mut func_owners, mfid, iid);
                            });
                        }
                        Op::DefineMethod { object, func, .. }
                        | Op::StoreProp {
                            object,
                            value: func,
                            ..
                        }
                        | Op::StoreOwnPropName {
                            object,
                            value: func,
                            ..
                        } => {
                            let pobj = peel_movs_and_hole_checks(module, *object);
                            if let Some(&owner_cls) = self
                                .proto_to_cls
                                .get(object)
                                .or_else(|| self.proto_to_cls.get(&pobj))
                                && let Some(mfid) = peel_closure_func_with_policy(
                                    module,
                                    *func,
                                    CarrierPolicy::METHOD_OR_CLOSURE,
                                )
                            {
                                push_owner(&mut func_owners, mfid, owner_cls);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        for acc in &self.define_property_accessors {
            for mfid in [acc.getter, acc.setter].into_iter().flatten() {
                push_owner(&mut func_owners, mfid, acc.class_site);
            }
        }
        for (&(cls_site, _), fids) in &self.define_property_methods {
            for &mfid in fids {
                push_owner(&mut func_owners, mfid, cls_site);
            }
        }
        let mut clear_owner_funcs: Vec<FuncId> = Vec::new();
        for grp in &self.overflow_define_property_groups {
            if let [first, rest @ ..] = grp.inst_targets.as_ref() {
                let grp_fids = grp
                    .getters
                    .iter()
                    .chain(grp.setters.iter())
                    .chain(grp.methods.iter())
                    .copied();
                if !grp.is_saturated_carrier_group
                    && rest.iter().all(|t| t.class_site == first.class_site)
                {
                    for mfid in grp_fids {
                        push_owner(&mut func_owners, mfid, first.class_site);
                    }
                } else {
                    clear_owner_funcs.extend(grp_fids);
                }
            }
        }
        for mfid in clear_owner_funcs {
            func_owners.remove(&mfid);
        }
        (super_map, func_owners)
    }

    fn receiver_is_unrelated_to_class(
        &self,
        module: &Module,
        super_map: &HashMap<InstId, Vec<InstId>>,
        enclosing_this: Option<ValueId>,
        enclosing_owners: &[InstId],
        root_v: ValueId,
        target_cls_site: InstId,
    ) -> bool {
        if is_global_obj_val(module, root_v) {
            return true;
        }
        let proot = peel_movs_and_hole_checks(module, root_v);
        match module.value(proot).map(|v| v.def) {
            Some(ValueDef::Const(_)) => true,
            Some(ValueDef::Param(_)) => {
                if enclosing_this == Some(proot) && !enclosing_owners.is_empty() {
                    !enclosing_owners
                        .iter()
                        .any(|&oc| cls_matches_or_subclasses(oc, target_cls_site, super_map))
                } else {
                    false
                }
            }
            Some(ValueDef::Inst(def_iid)) => match module.inst(def_iid).map(|i| &i.op) {
                Some(
                    Op::AllocObject { .. }
                    | Op::AllocArray { .. }
                    | Op::AllocRegExp { .. }
                    | Op::AllocClosure { .. }
                    | Op::DefineFunc { .. }
                    | Op::DefineClass(_)
                    | Op::DefineSendableClass(_)
                    | Op::LoadGlobalObject
                    | Op::LoadConst(_),
                ) => true,
                Some(Op::Call {
                    callee,
                    kind: CallKind::New | CallKind::NewSpread,
                    ..
                }) => {
                    let pcal = peel_movs_and_hole_checks(module, *callee);
                    if let Some(cs) = self.val_cls.get(callee).or_else(|| self.val_cls.get(&pcal))
                        && !cs.is_empty()
                    {
                        !cs.iter()
                            .any(|&c| cls_matches_or_subclasses(c, target_cls_site, super_map))
                    } else {
                        false
                    }
                }
                _ => false,
            },
            Some(ValueDef::ExceptionParam(_)) | None => false,
        }
    }
}

fn is_const_primitive_val(module: &Module, val: ValueId) -> bool {
    let pv = peel_movs_and_hole_checks(module, val);
    let cid = match module.value(pv).map(|v| v.def) {
        Some(ValueDef::Const(c)) => c,
        Some(ValueDef::Inst(iid)) => match module.inst(iid).map(|i| &i.op) {
            Some(Op::LoadConst(c)) => *c,
            _ => return false,
        },
        _ => return false,
    };
    matches!(
        module.consts.get(cid),
        Some(
            ConstView::Undefined
                | ConstView::Null
                | ConstView::Hole
                | ConstView::Bool(_)
                | ConstView::Int32(_)
                | ConstView::Int64(_)
                | ConstView::UInt64(_)
                | ConstView::Number(_)
                | ConstView::String(_)
                | ConstView::BigInt(_)
        )
    )
}

pub(crate) fn monitor_seg_matches(module: &Module, prop_sym: Sym, expected_sym: Sym) -> bool {
    if prop_sym == expected_sym {
        return true;
    }
    let (Some(ps), Some(es)) = (
        module.sym.resolve(prop_sym),
        module.sym.resolve(expected_sym),
    ) else {
        return false;
    };
    ps.strip_prefix("__ob_").unwrap_or(ps) == es.strip_prefix("__ob_").unwrap_or(es)
}

#[derive(Clone, Copy)]
struct IMonitorSynthCtx {
    helper_fid: FuncId,
    empty_shape: erek_ir::ConstId,
    now_sym: Sym,
    before_sym: Sym,
    imonitor_val_sym: Sym,
    value_sym: Sym,
}

fn ensure_imonitor_synth_ctx(
    module: &mut Module,
    cached: &mut Option<IMonitorSynthCtx>,
) -> IMonitorSynthCtx {
    if let Some(ctx) = *cached {
        return ctx;
    }
    if module.classes.is_empty() {
        let dsym = module.sym.intern("L_GLOBAL;");
        module
            .classes
            .push(erek_ir::module::ClassData::new(dsym, dsym));
    }
    let owner_cid = ClassId::new(0);
    let fname = module.sym.intern(OHOS_V2_IMONITOR_VALUE_FUNC);
    let imonitor_val_sym = module.sym.intern(OHOS_V2_IMONITOR_VAL_PROP);
    let now_sym = module.sym.intern("now");
    let before_sym = module.sym.intern("before");
    let value_sym = module.sym.intern("value");
    let empty_shape = module.consts.push_object([]);

    let helper_fid = FuncId::new(module.functions.len() as u32);
    let mut fd = erek_ir::FunctionData::new(owner_cid, fname, FunctionKind::Function);
    fd.modifiers |= erek_ir::Modifiers::STATIC;
    let bid = BlockId::new(module.blocks.len() as u32);
    module.blocks.push(erek_ir::Block::default());
    fd.blocks.push(bid);

    // Standard 4-slot JS frame: `(func, newTarget, this, path)`.
    let mut params = Vec::with_capacity(4);
    for idx in 0..4u16 {
        let vid = ValueId::new(module.values.len() as u32);
        module.values.push(Value {
            def: ValueDef::Param(idx),
            ty: Ty::Any,
        });
        params.push(vid);
    }
    let this_param = params[2];
    fd.params = params;
    module.functions.push(fd);
    module.classes[owner_cid.index()].methods.push(helper_fid);

    let mut body_insts = Vec::new();
    let val_v = alloc_detached_inst_val(
        module,
        bid,
        Op::LoadProp {
            object: this_param,
            name: imonitor_val_sym,
        },
        &mut body_insts,
    );
    let _ = alloc_detached_inst_void(
        module,
        bid,
        Op::Return { value: Some(val_v) },
        &mut body_insts,
    );
    if let Some(bb) = module.block_mut(bid) {
        bb.insts = body_insts;
    }

    let ctx = IMonitorSynthCtx {
        helper_fid,
        empty_shape,
        now_sym,
        before_sym,
        imonitor_val_sym,
        value_sym,
    };
    *cached = Some(ctx);
    ctx
}

fn load_watched_path_vals(
    module: &mut Module,
    b: BlockId,
    start_v: ValueId,
    path: &[Sym],
    out: &mut Vec<InstId>,
) -> Vec<ValueId> {
    if path.is_empty() {
        return Vec::new();
    }
    let mut cur_vals = vec![start_v];
    for &seg_sym in path {
        let mut cand_syms = vec![seg_sym];
        if let Some(raw) = module.sym.resolve(seg_sym) {
            let base = raw.strip_prefix("__ob_").unwrap_or(raw);
            if let Some(s) = module.sym.get(base)
                && !cand_syms.contains(&s)
            {
                cand_syms.push(s);
            }
            if let Some(s) = module.sym.get(&format!("__ob_{base}"))
                && !cand_syms.contains(&s)
            {
                cand_syms.push(s);
            }
        }
        let mut next_vals = Vec::with_capacity(cur_vals.len() * cand_syms.len());
        for &cv in &cur_vals {
            for &csym in &cand_syms {
                let lv = alloc_detached_inst_val(
                    module,
                    b,
                    Op::LoadProp {
                        object: cv,
                        name: csym,
                    },
                    out,
                );
                next_vals.push(lv);
            }
        }
        cur_vals = next_vals;
    }
    cur_vals
}

fn build_imonitor_arg_for_vals(
    module: &mut Module,
    b: BlockId,
    vals: &[ValueId],
    hctx: &IMonitorSynthCtx,
    out: &mut Vec<InstId>,
) -> ValueId {
    let val_obj = alloc_detached_inst_val(
        module,
        b,
        Op::AllocObject {
            shape: hctx.empty_shape,
        },
        out,
    );
    for &sv in vals {
        let _ = alloc_detached_inst_void(
            module,
            b,
            Op::StoreProp {
                object: val_obj,
                name: hctx.now_sym,
                value: sv,
            },
            out,
        );
        let _ = alloc_detached_inst_void(
            module,
            b,
            Op::StoreProp {
                object: val_obj,
                name: hctx.before_sym,
                value: sv,
            },
            out,
        );
    }
    let mon_arg = alloc_detached_inst_val(
        module,
        b,
        Op::AllocObject {
            shape: hctx.empty_shape,
        },
        out,
    );
    let _ = alloc_detached_inst_void(
        module,
        b,
        Op::StoreProp {
            object: mon_arg,
            name: hctx.imonitor_val_sym,
            value: val_obj,
        },
        out,
    );
    let fn_v = alloc_detached_inst_val(
        module,
        b,
        Op::DefineFunc {
            body: hctx.helper_fid,
            env: erek_ir::EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        out,
    );
    let _ = alloc_detached_inst_void(
        module,
        b,
        Op::StoreProp {
            object: mon_arg,
            name: hctx.value_sym,
            value: fn_v,
        },
        out,
    );
    mon_arg
}

fn walk_load_prop_chain(module: &Module, mut cur: ValueId, prefix_segs: &[Sym]) -> Option<ValueId> {
    for &seg in prefix_segs.iter().rev() {
        let pcur = peel_movs_and_hole_checks(module, cur);
        let ValueDef::Inst(liid) = module.value(pcur)?.def else {
            return None;
        };
        let Op::LoadProp { object, name } = &module.inst(liid)?.op else {
            return None;
        };
        if !monitor_seg_matches(module, *name, seg) {
            return None;
        }
        cur = *object;
    }
    Some(cur)
}

fn cls_matches_or_subclasses(
    candidate_cls: InstId,
    target_cls: InstId,
    super_map: &HashMap<InstId, Vec<InstId>>,
) -> bool {
    if candidate_cls == target_cls {
        return true;
    }
    let mut work = vec![candidate_cls];
    let mut visited = Vec::with_capacity(8);
    visited.push(candidate_cls);
    while let Some(cur) = work.pop() {
        if let Some(sups) = super_map.get(&cur) {
            for &s in sups {
                if s == target_cls {
                    return true;
                }
                if visited.len() < 32 && !visited.contains(&s) {
                    visited.push(s);
                    work.push(s);
                }
            }
        }
    }
    false
}

fn emit_synth_monitor_call(
    module: &mut Module,
    b: BlockId,
    root_v: ValueId,
    synth_sym: Sym,
    mon_arg: ValueId,
    out: &mut Vec<InstId>,
) {
    let mfn_v = alloc_detached_inst_val(
        module,
        b,
        Op::LoadProp {
            object: root_v,
            name: synth_sym,
        },
        out,
    );
    let _ = alloc_detached_inst_val_id(
        module,
        b,
        Op::Call {
            callee: mfn_v,
            this: Some(root_v),
            args: vec![mon_arg],
            kind: CallKind::Dynamic,
        },
        out,
    );
}

fn block_before_terminator_pos(module: &Module, b: BlockId) -> usize {
    let Some(bb) = module.block(b) else {
        return 0;
    };
    let Some(&last_iid) = bb.insts.last() else {
        return 0;
    };
    if module.inst(last_iid).is_some_and(|i| i.op.is_terminator()) {
        bb.insts.len().saturating_sub(1)
    } else {
        bb.insts.len()
    }
}

fn alloc_detached_inst_val_id(
    m: &mut Module,
    b: BlockId,
    op: Op,
    out: &mut Vec<InstId>,
) -> (InstId, ValueId) {
    let iid = InstId::new(m.insts.len() as u32);
    let vid = ValueId::new(m.values.len() as u32);
    m.insts.push(Inst {
        op,
        result: Some(vid),
        block: b,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(iid),
        ty: Ty::Any,
    });
    out.push(iid);
    (iid, vid)
}

fn alloc_detached_inst_val(m: &mut Module, b: BlockId, op: Op, out: &mut Vec<InstId>) -> ValueId {
    alloc_detached_inst_val_id(m, b, op, out).1
}

fn alloc_detached_inst_void(m: &mut Module, b: BlockId, op: Op, out: &mut Vec<InstId>) -> InstId {
    let iid = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op,
        result: None,
        block: b,
        loc: None,
    });
    out.push(iid);
    iid
}

#[cfg(test)]
mod tests {
    use erek_ir::function::{Block, FunctionData};
    use erek_ir::module::{ClassData, FuncRole};
    use erek_ir::op::{DefineClassData, EnvBase};
    use erek_ir::verify_module;

    use crate::ohmurl::OHOS_SPECIFIER_POLICY;
    use crate::reactive::build_ohos_reactive_index;

    use super::*;

    fn add_fn(
        m: &mut Module,
        cid: ClassId,
        name: &str,
        kind: FunctionKind,
        params: u16,
    ) -> (FuncId, BlockId) {
        let sym = m.sym.intern(name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::new(cid, sym, kind);
        if name == "func_main_0" {
            fd.role = FuncRole::ModuleInit;
        }
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        for idx in 0..params {
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(idx),
                ty: Ty::Any,
            });
            fd.params.push(vid);
        }
        m.functions.push(fd);
        m.classes[cid.index()].methods.push(fid);
        (fid, bid)
    }

    fn emit_val(m: &mut Module, b: BlockId, op: Op) -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op,
            result: Some(vid),
            block: b,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Any,
        });
        m.blocks[b.index()].insts.push(iid);
        (iid, vid)
    }

    fn emit_void(m: &mut Module, b: BlockId, op: Op) {
        let iid = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op,
            result: None,
            block: b,
            loc: None,
        });
        m.blocks[b.index()].insts.push(iid);
    }

    fn load_str(m: &mut Module, b: BlockId, s: &str) -> ValueId {
        let sym = m.sym.intern(s);
        let cid = m.consts.push(Const::String(sym));
        emit_val(m, b, Op::LoadConst(cid)).1
    }

    fn alloc_closure(m: &mut Module, b: BlockId, body: FuncId) -> ValueId {
        let df = emit_val(
            m,
            b,
            Op::DefineFunc {
                body,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        )
        .1;
        emit_val(m, b, Op::AllocClosure { func: df }).1
    }

    #[test]
    fn define_property_and_getter_setter_exclude_generator_objects_and_retain_closures() {
        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        let (ctor, b_ctor) = add_fn(&mut m, cid, "MyView", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_ctor, Op::Return { value: None });

        let (f_gen, b_gen) = add_fn(&mut m, cid, "genBody", FunctionKind::Generator, 3);
        emit_void(&mut m, b_gen, Op::Return { value: None });
        let (f_agen, b_agen) = add_fn(&mut m, cid, "agenBody", FunctionKind::AsyncGenerator, 3);
        emit_void(&mut m, b_agen, Op::Return { value: None });

        let (f_valid_get, b_vg) = add_fn(&mut m, cid, "validGet", FunctionKind::Getter, 3);
        emit_void(&mut m, b_vg, Op::Return { value: None });
        let (f_valid_set, b_vs) = add_fn(&mut m, cid, "validSet", FunctionKind::Setter, 4);
        emit_void(&mut m, b_vs, Op::Return { value: None });
        let (f_valid_method, b_vm) = add_fn(&mut m, cid, "validMethod", FunctionKind::Function, 3);
        emit_void(&mut m, b_vm, Op::Return { value: None });
        let (f_valid_gs_get, b_vgs) = add_fn(&mut m, cid, "validGsGet", FunctionKind::Getter, 3);
        emit_void(&mut m, b_vgs, Op::Return { value: None });

        let (_, b_main) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let s_view = m.sym.intern("ViewV2");
        let view_base = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_view,
                default: None,
            },
        )
        .1;
        let c_ns = m.consts.push(Const::Int32(0));
        let members = m.consts.push_array(vec![c_ns]);
        let (cls_site, cls_val) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor,
                heritage: Some(view_base),
                members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let s_proto = m.sym.intern("prototype");
        let proto = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: cls_val,
                name: s_proto,
            },
        )
        .1;

        let cl_gen = alloc_closure(&mut m, b_main, f_gen);
        let gen_obj = emit_val(&mut m, b_main, Op::CreateGenerator { func: cl_gen }).1;
        let gen_mov = emit_val(&mut m, b_main, Op::Mov { src: gen_obj }).1;

        let cl_agen = alloc_closure(&mut m, b_main, f_agen);
        let agen_obj = emit_val(&mut m, b_main, Op::CreateAsyncGenerator { func: cl_agen }).1;

        let s_obj = m.sym.intern("Object");
        let obj_glob = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_obj,
                default: None,
            },
        )
        .1;
        let s_def_prop = m.sym.intern("defineProperty");
        let def_prop_fn = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: obj_glob,
                name: s_def_prop,
            },
        )
        .1;

        let c_empty_obj = m.consts.push_object([]);
        let s_get = m.sym.intern("get");
        let s_set = m.sym.intern("set");
        let s_val = m.sym.intern("value");

        // 1. Negative: `Object.defineProperty(proto, "genComp", { get: genMov, set: agenObj })`
        let desc_gen_acc = emit_val(&mut m, b_main, Op::AllocObject { shape: c_empty_obj }).1;
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: desc_gen_acc,
                name: s_get,
                value: gen_mov,
            },
        );
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: desc_gen_acc,
                name: s_set,
                value: agen_obj,
            },
        );
        let k_gen_comp = load_str(&mut m, b_main, "genComp");
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: def_prop_fn,
                this: Some(obj_glob),
                args: vec![proto, k_gen_comp, desc_gen_acc],
                kind: CallKind::Direct,
            },
        );

        // 2. Negative: `Object.defineProperty(proto, "genMethod", { value: genMov })`
        let desc_gen_m = emit_val(&mut m, b_main, Op::AllocObject { shape: c_empty_obj }).1;
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: desc_gen_m,
                name: s_val,
                value: gen_mov,
            },
        );
        let k_gen_m = load_str(&mut m, b_main, "genMethod");
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: def_prop_fn,
                this: Some(obj_glob),
                args: vec![proto, k_gen_m, desc_gen_m],
                kind: CallKind::Direct,
            },
        );

        // 3. Negative: `DefineGetterSetterByValue { obj: proto, key: "genGs", getter: genMov, setter: agenObj }`
        let c_true = m.consts.push(Const::Bool(true));
        let v_true = emit_val(&mut m, b_main, Op::LoadConst(c_true)).1;
        let k_gen_gs = load_str(&mut m, b_main, "genGs");
        let _ = emit_val(
            &mut m,
            b_main,
            Op::DefineGetterSetterByValue {
                obj: proto,
                key: k_gen_gs,
                getter: gen_mov,
                setter: agen_obj,
                set_name: v_true,
            },
        );

        // 4. Positive controls: valid `AllocClosure` descriptors
        let cl_vg = alloc_closure(&mut m, b_main, f_valid_get);
        let cl_vs = alloc_closure(&mut m, b_main, f_valid_set);
        let desc_valid_acc = emit_val(&mut m, b_main, Op::AllocObject { shape: c_empty_obj }).1;
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: desc_valid_acc,
                name: s_get,
                value: cl_vg,
            },
        );
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: desc_valid_acc,
                name: s_set,
                value: cl_vs,
            },
        );
        let k_valid_comp = load_str(&mut m, b_main, "validComp");
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: def_prop_fn,
                this: Some(obj_glob),
                args: vec![proto, k_valid_comp, desc_valid_acc],
                kind: CallKind::Direct,
            },
        );

        let cl_vm = alloc_closure(&mut m, b_main, f_valid_method);
        let desc_valid_m = emit_val(&mut m, b_main, Op::AllocObject { shape: c_empty_obj }).1;
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: desc_valid_m,
                name: s_val,
                value: cl_vm,
            },
        );
        let k_valid_m = load_str(&mut m, b_main, "validMethod");
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: def_prop_fn,
                this: Some(obj_glob),
                args: vec![proto, k_valid_m, desc_valid_m],
                kind: CallKind::Direct,
            },
        );

        let cl_vgs = alloc_closure(&mut m, b_main, f_valid_gs_get);
        let c_undef = m.consts.push(Const::Undefined);
        let v_undef = emit_val(&mut m, b_main, Op::LoadConst(c_undef)).1;
        let k_valid_gs = load_str(&mut m, b_main, "validGs");
        let _ = emit_val(
            &mut m,
            b_main,
            Op::DefineGetterSetterByValue {
                obj: proto,
                key: k_valid_gs,
                getter: cl_vgs,
                setter: v_undef,
                set_name: v_true,
            },
        );

        emit_void(&mut m, b_main, Op::Return { value: None });
        assert!(verify_module(&m).is_ok());

        let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let lex = StaticLexEnvIndex::build(&m, &links);
        let v2 = scan_arkui_v2(&m, &links, &lex);

        let sym_gen_comp = m.sym.get("genComp").unwrap();
        let sym_gen_m = m.sym.get("genMethod").unwrap();
        let sym_gen_gs = m.sym.get("genGs").unwrap();
        let sym_valid_comp = m.sym.get("validComp").unwrap();
        let sym_valid_m = m.sym.get("validMethod").unwrap();
        let sym_valid_gs = m.sym.get("validGs").unwrap();

        assert!(
            !v2.define_property_accessors
                .iter()
                .any(|a| a.prop == sym_gen_comp
                    || a.getter == Some(f_gen)
                    || a.setter == Some(f_agen))
        );
        assert!(
            !v2.define_property_methods
                .contains_key(&(cls_site, sym_gen_m))
        );
        assert!(v2.define_property_accessors.iter().any(|a| {
            a.class_site == cls_site
                && a.prop == sym_valid_comp
                && a.getter == Some(f_valid_get)
                && a.setter == Some(f_valid_set)
        }));
        assert_eq!(
            v2.define_property_methods.get(&(cls_site, sym_valid_m)),
            Some(&vec![f_valid_method])
        );

        let ridx = build_ohos_reactive_index(&m, &links);
        assert!(
            !ridx
                .class_accessors
                .iter()
                .any(|a| a.prop == sym_gen_comp || a.prop == sym_gen_gs)
        );
        assert!(
            ridx.class_accessors
                .iter()
                .any(|a| a.prop == sym_valid_comp && a.getter == Some(f_valid_get))
        );
        assert!(
            ridx.class_accessors
                .iter()
                .any(|a| a.prop == sym_valid_gs && a.getter == Some(f_valid_gs_get))
        );
    }

    #[test]
    fn storage_connect_creators_exclude_generator_objects_and_retain_closures() {
        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        let (ctor, b_ctor) = add_fn(&mut m, cid, "StoreModel", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_ctor, Op::Return { value: None });

        let (f_gen, b_gen) = add_fn(&mut m, cid, "genCreator", FunctionKind::Generator, 3);
        emit_void(&mut m, b_gen, Op::Return { value: None });
        let (f_agen, b_agen) = add_fn(&mut m, cid, "agenCreator", FunctionKind::AsyncGenerator, 3);
        emit_void(&mut m, b_agen, Op::Return { value: None });
        let (f_valid, b_valid) = add_fn(&mut m, cid, "validCreator", FunctionKind::Function, 3);
        emit_void(&mut m, b_valid, Op::Return { value: None });

        let (_, b_main) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let c_ns = m.consts.push(Const::Int32(0));
        let members = m.consts.push_array(vec![c_ns]);
        let cls_val = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor,
                heritage: None,
                members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        )
        .1;

        let cl_gen = alloc_closure(&mut m, b_main, f_gen);
        let gen_obj = emit_val(&mut m, b_main, Op::CreateGenerator { func: cl_gen }).1;
        let gen_mov = emit_val(&mut m, b_main, Op::Mov { src: gen_obj }).1;

        let cl_agen = alloc_closure(&mut m, b_main, f_agen);
        let agen_obj = emit_val(&mut m, b_main, Op::CreateAsyncGenerator { func: cl_agen }).1;

        let valid_cl = alloc_closure(&mut m, b_main, f_valid);

        let s_asv2 = m.sym.intern("AppStorageV2");
        let asv2 = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_asv2,
                default: None,
            },
        )
        .1;
        let s_connect = m.sym.intern("connect");
        let connect_fn = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: asv2,
                name: s_connect,
            },
        )
        .1;

        let s_pv2 = m.sym.intern("PersistenceV2");
        let pv2 = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_pv2,
                default: None,
            },
        )
        .1;
        let s_gconnect = m.sym.intern("globalConnect");
        let gconnect_fn = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: pv2,
                name: s_gconnect,
            },
        )
        .1;

        // Negative 1: 2-arg `AppStorageV2.connect(StoreModel, genMov)`
        let (iid_gen_2arg, _) = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: connect_fn,
                this: Some(asv2),
                args: vec![cls_val, gen_mov],
                kind: CallKind::Direct,
            },
        );
        // Negative 2: 3-arg `AppStorageV2.connect(StoreModel, "genKey", agenObj)`
        let k_gen = load_str(&mut m, b_main, "genKey");
        let (iid_gen_3arg, _) = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: connect_fn,
                this: Some(asv2),
                args: vec![cls_val, k_gen, agen_obj],
                kind: CallKind::Direct,
            },
        );
        // Negative 3: `PersistenceV2.globalConnect({ type: StoreModel, key: "pGenKey", defaultCreator: genMov })`
        let c_empty_obj = m.consts.push_object([]);
        let s_type = m.sym.intern("type");
        let s_key = m.sym.intern("key");
        let s_dc = m.sym.intern("defaultCreator");
        let cfg_gen = emit_val(&mut m, b_main, Op::AllocObject { shape: c_empty_obj }).1;
        let k_pgen = load_str(&mut m, b_main, "pGenKey");
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: cfg_gen,
                name: s_type,
                value: cls_val,
            },
        );
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: cfg_gen,
                name: s_key,
                value: k_pgen,
            },
        );
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: cfg_gen,
                name: s_dc,
                value: gen_mov,
            },
        );
        let (iid_gen_gconnect, _) = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: gconnect_fn,
                this: Some(pv2),
                args: vec![cfg_gen],
                kind: CallKind::Direct,
            },
        );

        // Positive 1: 2-arg `AppStorageV2.connect(StoreModel, validCl)`
        let (iid_valid_2arg, _) = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: connect_fn,
                this: Some(asv2),
                args: vec![cls_val, valid_cl],
                kind: CallKind::Direct,
            },
        );
        // Positive 2: 3-arg `AppStorageV2.connect(StoreModel, "validKey", validCl)`
        let k_valid = load_str(&mut m, b_main, "validKey");
        let (iid_valid_3arg, _) = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: connect_fn,
                this: Some(asv2),
                args: vec![cls_val, k_valid, valid_cl],
                kind: CallKind::Direct,
            },
        );

        emit_void(&mut m, b_main, Op::Return { value: None });
        assert!(verify_module(&m).is_ok());

        assert!(!is_callable_candidate_val(&m, gen_obj));
        assert!(!is_callable_candidate_val(&m, agen_obj));
        assert!(is_callable_candidate_val(&m, valid_cl));

        let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let lex = StaticLexEnvIndex::build(&m, &links);
        let v2 = scan_arkui_v2(&m, &links, &lex);

        assert_eq!(
            v2.v2_store_connects[&iid_gen_2arg].default_creator_val,
            None
        );
        assert_eq!(
            v2.v2_store_connects[&iid_gen_3arg].default_creator_val,
            None
        );
        assert_eq!(
            v2.v2_store_connects[&iid_gen_gconnect].default_creator_val,
            None
        );
        assert_eq!(v2.v2_store_connects[&iid_gen_gconnect].config_obj_val, None);
        assert_eq!(
            v2.v2_store_connects[&iid_valid_2arg].default_creator_val,
            Some(valid_cl)
        );
        assert_eq!(
            v2.v2_store_connects[&iid_valid_3arg].default_creator_val,
            Some(valid_cl)
        );
    }

    #[test]
    fn deep_literal_buffer_ref_and_object_literal_classes_discover_reactive_and_v2_methods() {
        use erek_ir::consts::{LitMethodKind, ObjectEntry};
        use erek_ir::op::{MemberAttrs, SuperKey};

        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        // Class A: `DefineSendableClass` extending `ViewV2` with trailing `nonStaticNum = 3`
        // and a 20-hop nested `ArrayLiteral` sendable layout array (> 16 hops).
        let (ctor_a, b_ca) = add_fn(
            &mut m,
            cid,
            "DeepSendableView",
            FunctionKind::Constructor,
            3,
        );
        emit_void(&mut m, b_ca, Op::Return { value: None });

        let (f_appear, b_app) = add_fn(&mut m, cid, "aboutToAppear", FunctionKind::Function, 3);
        let p_app_this = m.functions[f_appear.index()].params[2];
        let s_appear = m.sym.intern("aboutToAppear");
        let (iid_super_inst, v_super_inst) = emit_val(
            &mut m,
            b_app,
            Op::LoadSuper {
                key: SuperKey::Name(s_appear),
                this_value: p_app_this,
            },
        );
        let _ = emit_val(
            &mut m,
            b_app,
            Op::Call {
                callee: v_super_inst,
                this: Some(p_app_this),
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_app, Op::Return { value: None });

        let (f_mon, b_mon) = add_fn(&mut m, cid, "onCountChange", FunctionKind::Function, 4);
        emit_void(&mut m, b_mon, Op::Return { value: None });

        let (f_get, b_get) = add_fn(&mut m, cid, "computedTitle", FunctionKind::Getter, 3);
        emit_void(&mut m, b_get, Op::Return { value: None });

        let (f_static, b_st) = add_fn(&mut m, cid, "staticHelper", FunctionKind::Function, 3);
        let p_st_this = m.functions[f_static.index()].params[2];
        let (iid_super_static, _) = emit_val(
            &mut m,
            b_st,
            Op::LoadSuper {
                key: SuperKey::Name(s_appear),
                this_value: p_st_this,
            },
        );
        emit_void(&mut m, b_st, Op::Return { value: None });

        let s_mon = m.sym.intern("onCountChange");
        let s_comp_title = m.sym.intern("computedTitle");
        let s_static_helper = m.sym.intern("staticHelper");

        let c_k_appear = m.consts.push(Const::String(s_appear));
        let c_m_appear = m.consts.push(Const::MethodRef {
            func: f_appear,
            kind: LitMethodKind::Method,
        });
        let c_aff0 = m.consts.push(Const::MethodAffiliate(0));
        let c_aff1 = m.consts.push(Const::MethodAffiliate(1));
        let c_k_mon = m.consts.push(Const::String(s_mon));
        let c_m_mon = m.consts.push(Const::MethodRef {
            func: f_mon,
            kind: LitMethodKind::Method,
        });
        let c_k_get = m.consts.push(Const::String(s_comp_title));
        let c_m_get = m.consts.push(Const::MethodRef {
            func: f_get,
            kind: LitMethodKind::Getter,
        });
        let c_k_static = m.consts.push(Const::String(s_static_helper));
        let c_m_static = m.consts.push(Const::MethodRef {
            func: f_static,
            kind: LitMethodKind::Method,
        });
        let c_non_static = m.consts.push(Const::Int32(3));
        let (f_nested_meta, b_nmeta) =
            add_fn(&mut m, cid, "nestedMetaCb", FunctionKind::Function, 3);
        emit_void(&mut m, b_nmeta, Op::Return { value: None });
        let c_m_nested_meta = m.consts.push(Const::MethodRef {
            func: f_nested_meta,
            kind: LitMethodKind::Method,
        });
        let mut c_layout_arr = m
            .consts
            .push_array(vec![c_k_mon, c_m_nested_meta, c_non_static]);
        for _ in 0..20 {
            c_layout_arr = m.consts.push_array(vec![c_layout_arr]);
        }

        let members_a = m.consts.push_array(vec![
            c_k_appear,
            c_m_appear,
            c_aff0,
            c_k_mon,
            c_m_mon,
            c_aff1,
            c_k_get,
            c_m_get,
            c_aff0,
            c_k_static,
            c_m_static,
            c_aff0,
            c_non_static,
            c_layout_arr,
        ]);

        // Class B: `DefineClass` extending `ViewV2` backed by an `ObjectLiteral`.
        let (ctor_b, b_cb) = add_fn(&mut m, cid, "ObjLiteralView", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_cb, Op::Return { value: None });

        let (f_disappear, b_dis) =
            add_fn(&mut m, cid, "aboutToDisappear", FunctionKind::Function, 3);
        emit_void(&mut m, b_dis, Op::Return { value: None });
        let (f_set_label, b_set) = add_fn(&mut m, cid, "setLabel", FunctionKind::Setter, 4);
        emit_void(&mut m, b_set, Op::Return { value: None });
        let (f_obj_static, b_ost) = add_fn(&mut m, cid, "makeDefault", FunctionKind::Function, 3);
        emit_void(&mut m, b_ost, Op::Return { value: None });

        let s_disappear = m.sym.intern("aboutToDisappear");
        let s_label = m.sym.intern("label");
        let s_make_default = m.sym.intern("makeDefault");

        let c_k_dis = m.consts.push(Const::String(s_disappear));
        let c_m_dis = m.consts.push(Const::MethodRef {
            func: f_disappear,
            kind: LitMethodKind::Method,
        });
        let c_k_lbl = m.consts.push(Const::String(s_label));
        let c_m_lbl = m.consts.push(Const::MethodRef {
            func: f_set_label,
            kind: LitMethodKind::Setter,
        });
        let c_k_mkd = m.consts.push(Const::String(s_make_default));
        let c_m_mkd = m.consts.push(Const::MethodRef {
            func: f_obj_static,
            kind: LitMethodKind::Method,
        });
        let members_b = m.consts.push_object([
            ObjectEntry::new(c_k_dis, c_m_dis),
            ObjectEntry::new(c_k_lbl, c_m_lbl),
            ObjectEntry::new(c_k_mkd, c_m_mkd),
        ]);

        let (_, b_main) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let s_view = m.sym.intern("ViewV2");
        let view_base = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_view,
                default: None,
            },
        )
        .1;

        let (cls_a_site, _) = emit_val(
            &mut m,
            b_main,
            Op::DefineSendableClass(Box::new(DefineClassData {
                ctor: ctor_a,
                heritage: Some(view_base),
                members: members_a,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let (cls_b_site, _) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_b,
                heritage: Some(view_base),
                members: members_b,
                member_attrs: vec![
                    MemberAttrs {
                        is_static: false,
                        kind: FunctionKind::Function,
                    },
                    MemberAttrs {
                        is_static: false,
                        kind: FunctionKind::Setter,
                    },
                    MemberAttrs {
                        is_static: true,
                        kind: FunctionKind::Function,
                    },
                ],
                count: 0,
            })),
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());

        // ArkUI V2 `collect_class_instance_methods` across sendable `ArrayLiteral` & `ObjectLiteral`.
        let inst_a = collect_class_instance_methods(&m, cls_a_site, &HashMap::new());
        assert_eq!(inst_a.get(&s_appear), Some(&vec![f_appear]));
        assert_eq!(inst_a.get(&s_mon), Some(&vec![f_mon]));
        assert!(!inst_a.contains_key(&s_comp_title));
        assert!(!inst_a.contains_key(&s_static_helper));

        let inst_b = collect_class_instance_methods(&m, cls_b_site, &HashMap::new());
        assert_eq!(inst_b.get(&s_disappear), Some(&vec![f_disappear]));
        assert!(!inst_b.contains_key(&s_label));
        assert!(!inst_b.contains_key(&s_make_default));

        // Reactive index (`reactive/accessors.rs`, `reactive/sdk.rs`, `lifecycle/mod.rs`).
        let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let lex = StaticLexEnvIndex::build(&m, &links);
        let v2 = scan_arkui_v2(&m, &links, &lex);
        let (_super_map, func_owners) = v2.collect_class_ownership_maps(&m);
        for f in [ctor_a, f_appear, f_mon, f_get, f_static, f_nested_meta] {
            assert_eq!(
                func_owners.get(&f),
                Some(&vec![cls_a_site]),
                "sendable class methods & 20-hop nested ArrayLiteral MethodRefs must populate func_owners"
            );
        }
        for f in [ctor_b, f_disappear, f_set_label, f_obj_static] {
            assert_eq!(
                func_owners.get(&f),
                Some(&vec![cls_b_site]),
                "ObjectLiteral class methods & accessors must populate func_owners"
            );
        }

        let reactive = build_ohos_reactive_index(&m, &links);

        for f in [
            f_appear,
            f_mon,
            f_get,
            f_static,
            f_disappear,
            f_set_label,
            f_obj_static,
        ] {
            assert!(reactive.view_related_funcs.contains(&f));
        }
        assert!(
            reactive
                .own_non_bridge_inst_members
                .contains(&(cls_a_site, s_appear))
        );
        assert!(
            reactive
                .own_non_bridge_inst_members
                .contains(&(cls_a_site, s_mon))
        );
        assert!(
            reactive
                .own_non_bridge_inst_members
                .contains(&(cls_a_site, s_comp_title))
        );
        assert!(
            !reactive
                .own_non_bridge_inst_members
                .contains(&(cls_a_site, s_static_helper))
        );
        assert!(
            reactive
                .own_non_bridge_inst_members
                .contains(&(cls_b_site, s_disappear))
        );
        assert!(
            reactive
                .own_non_bridge_inst_members
                .contains(&(cls_b_site, s_label))
        );
        assert!(
            !reactive
                .own_non_bridge_inst_members
                .contains(&(cls_b_site, s_make_default))
        );

        assert!(reactive.class_accessors.iter().any(|acc| {
            acc.class_site == cls_a_site
                && !acc.is_static
                && acc.prop == s_comp_title
                && acc.getter == Some(f_get)
                && acc.setter.is_none()
        }));
        assert!(reactive.class_accessors.iter().any(|acc| {
            acc.class_site == cls_b_site
                && !acc.is_static
                && acc.prop == s_label
                && acc.getter.is_none()
                && acc.setter == Some(f_set_label)
        }));

        assert!(reactive.sdk_super_method_loads.contains(&iid_super_inst));
        assert!(!reactive.sdk_super_method_loads.contains(&iid_super_static));

        let comps = crate::lifecycle::discover_components(&m, &links, None);
        assert_eq!(comps.len(), 2);
        assert!(comps[0].methods.contains_key("aboutToAppear"));
        assert!(comps[1].methods.contains_key("aboutToDisappear"));
    }

    #[test]
    fn proto_method_stores_and_prepare_ohos_module_preserve_dedup_order_and_exclusions() {
        use erek_ir::consts::LitMethodKind;

        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        let (ctor_a, b_ca) = add_fn(&mut m, cid, "StoreA", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_ca, Op::Return { value: None });
        let (ctor_b, b_cb) = add_fn(&mut m, cid, "StoreB", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_cb, Op::Return { value: None });

        let (f_lit_on_val, b_f1) = add_fn(&mut m, cid, "onValLit", FunctionKind::Function, 4);
        emit_void(&mut m, b_f1, Op::Return { value: None });
        let (f_proto_on_val_2, b_f2) =
            add_fn(&mut m, cid, "onValProto2", FunctionKind::Function, 4);
        emit_void(&mut m, b_f2, Op::Return { value: None });
        let (f_def_prop_on_val, b_f3) =
            add_fn(&mut m, cid, "onValDefProp", FunctionKind::Function, 4);
        emit_void(&mut m, b_f3, Op::Return { value: None });
        let (f_proto_extra, b_f4) = add_fn(&mut m, cid, "onExtraProto", FunctionKind::Function, 4);
        emit_void(&mut m, b_f4, Op::Return { value: None });
        let (f_proto_getter, b_fg) = add_fn(&mut m, cid, "onGetMon", FunctionKind::Getter, 3);
        emit_void(&mut m, b_fg, Op::Return { value: None });
        let (f_proto_setter, b_fs) = add_fn(&mut m, cid, "onSetMon", FunctionKind::Setter, 4);
        emit_void(&mut m, b_fs, Op::Return { value: None });
        let (f_on_token, b_ft) = add_fn(&mut m, cid, "onTokenProto", FunctionKind::Function, 4);
        emit_void(&mut m, b_ft, Op::Return { value: None });

        let s_val = m.sym.intern("val");
        let s_extra = m.sym.intern("extra");
        let s_token = m.sym.intern("token");
        let s_on_val = m.sym.intern("onVal");
        let s_on_extra = m.sym.intern("onExtra");
        let s_on_get = m.sym.intern("onGetterOnly");
        let s_on_set = m.sym.intern("onSetterOnly");
        let s_on_token = m.sym.intern("onToken");

        let c_k_on_val = m.consts.push(Const::String(s_on_val));
        let c_m_on_val = m.consts.push(Const::MethodRef {
            func: f_lit_on_val,
            kind: LitMethodKind::Method,
        });
        let c_aff1 = m.consts.push(Const::MethodAffiliate(1));
        let c_ns1 = m.consts.push(Const::Int32(1));
        let members_a = m
            .consts
            .push_array(vec![c_k_on_val, c_m_on_val, c_aff1, c_ns1]);

        let c_ns0 = m.consts.push(Const::Int32(0));
        let members_b = m.consts.push_array(vec![c_ns0]);

        let (_, b_main) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let (cls_a_site, cls_a_val) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_a,
                heritage: None,
                members: members_a,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );
        let (cls_b_site, cls_b_val) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_b,
                heritage: None,
                members: members_b,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );

        let s_obs_v2 = m.sym.intern("ObservedV2");
        let obs_v2_fn = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_obs_v2,
                default: None,
            },
        )
        .1;
        let dec_cls_a = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: obs_v2_fn,
                this: None,
                args: vec![cls_a_val],
                kind: CallKind::Direct,
            },
        )
        .1;
        let dec_cls_b = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: obs_v2_fn,
                this: None,
                args: vec![cls_b_val],
                kind: CallKind::Direct,
            },
        )
        .1;

        let s_proto = m.sym.intern("prototype");
        let proto_a_raw = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: dec_cls_a,
                name: s_proto,
            },
        )
        .1;
        let proto_a_mov = emit_val(&mut m, b_main, Op::Mov { src: proto_a_raw }).1;
        let proto_b = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: dec_cls_b,
                name: s_proto,
            },
        )
        .1;

        // Prototype method mounts on StoreA: duplicate literal `f_lit_on_val`, second `f_proto_on_val_2`
        // via `Mov` carrier, `DefineMethod` + duplicate `StoreOwnPropName` for `f_proto_extra`,
        // plus Getter and Setter functions that must be excluded.
        let cl_lit_dup = alloc_closure(&mut m, b_main, f_lit_on_val);
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: proto_a_raw,
                name: s_on_val,
                value: cl_lit_dup,
            },
        );
        let cl_proto_2 = alloc_closure(&mut m, b_main, f_proto_on_val_2);
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: proto_a_mov,
                name: s_on_val,
                value: cl_proto_2,
            },
        );
        let df_extra = emit_val(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: f_proto_extra,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        )
        .1;
        let _ = emit_val(
            &mut m,
            b_main,
            Op::DefineMethod {
                object: proto_a_raw,
                name: s_on_extra,
                func: df_extra,
                length: 1,
            },
        );
        let cl_extra_dup = alloc_closure(&mut m, b_main, f_proto_extra);
        emit_void(
            &mut m,
            b_main,
            Op::StoreOwnPropName {
                object: proto_a_mov,
                name: s_on_extra,
                value: cl_extra_dup,
                kind: erek_ir::op::OwnStoreKind::OwnProp,
            },
        );
        let cl_getter = alloc_closure(&mut m, b_main, f_proto_getter);
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: proto_a_raw,
                name: s_on_get,
                value: cl_getter,
            },
        );
        let cl_setter = alloc_closure(&mut m, b_main, f_proto_setter);
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: proto_a_raw,
                name: s_on_set,
                value: cl_setter,
            },
        );

        // `Object.defineProperty(StoreA.prototype, "onVal", { value: f_def_prop_on_val })`
        let s_obj = m.sym.intern("Object");
        let obj_glob = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_obj,
                default: None,
            },
        )
        .1;
        let s_def_prop = m.sym.intern("defineProperty");
        let def_prop_fn = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: obj_glob,
                name: s_def_prop,
            },
        )
        .1;
        let c_empty_obj = m.consts.push_object([]);
        let desc_on_val = emit_val(&mut m, b_main, Op::AllocObject { shape: c_empty_obj }).1;
        let s_value_key = m.sym.intern("value");
        let cl_def_prop = alloc_closure(&mut m, b_main, f_def_prop_on_val);
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: desc_on_val,
                name: s_value_key,
                value: cl_def_prop,
            },
        );
        let k_on_val = load_str(&mut m, b_main, "onVal");
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: def_prop_fn,
                this: Some(obj_glob),
                args: vec![proto_a_raw, k_on_val, desc_on_val],
                kind: CallKind::Direct,
            },
        );

        // Prototype method mount on StoreB via `StoreOwnPropName`.
        let cl_on_token = alloc_closure(&mut m, b_main, f_on_token);
        emit_void(
            &mut m,
            b_main,
            Op::StoreOwnPropName {
                object: proto_b,
                name: s_on_token,
                value: cl_on_token,
                kind: erek_ir::op::OwnStoreKind::OwnProp,
            },
        );

        // `@Monitor` registrations on StoreA (`onVal`, `onExtra`, `onGetterOnly`, `onSetterOnly`) and StoreB (`onToken`).
        let s_mon = m.sym.intern("Monitor");
        let mon_fn = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_mon,
                default: None,
            },
        )
        .1;
        for (target_proto, watched_prop, method_name) in [
            (proto_a_raw, "val", "onVal"),
            (proto_a_mov, "extra", "onExtra"),
            (proto_a_raw, "val", "onGetterOnly"),
            (proto_a_raw, "val", "onSetterOnly"),
            (proto_b, "token", "onToken"),
        ] {
            let p_str = load_str(&mut m, b_main, watched_prop);
            let fac = emit_val(
                &mut m,
                b_main,
                Op::Call {
                    callee: mon_fn,
                    this: None,
                    args: vec![p_str],
                    kind: CallKind::Direct,
                },
            )
            .1;
            let m_str = load_str(&mut m, b_main, method_name);
            let _ = emit_val(
                &mut m,
                b_main,
                Op::Call {
                    callee: fac,
                    this: None,
                    args: vec![target_proto, m_str],
                    kind: CallKind::Direct,
                },
            );
        }

        // `AppStorageV2.connect(StoreA, "store_a_key")` and `AppStorageV2.connect(StoreB)`.
        let s_asv2 = m.sym.intern("AppStorageV2");
        let asv2 = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_asv2,
                default: None,
            },
        )
        .1;
        let s_connect = m.sym.intern("connect");
        let connect_fn = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: asv2,
                name: s_connect,
            },
        )
        .1;
        let k_store_a = load_str(&mut m, b_main, "store_a_key");
        let inst_a = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: connect_fn,
                this: Some(asv2),
                args: vec![dec_cls_a, k_store_a],
                kind: CallKind::Direct,
            },
        )
        .1;
        let inst_b = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: connect_fn,
                this: Some(asv2),
                args: vec![dec_cls_b],
                kind: CallKind::Direct,
            },
        )
        .1;

        let new_val = load_str(&mut m, b_main, "updated");
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: inst_a,
                name: s_val,
                value: new_val,
            },
        );
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: inst_a,
                name: s_extra,
                value: new_val,
            },
        );
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: inst_b,
                name: s_token,
                value: new_val,
            },
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());

        // Verify synthetic `__erek_v2_mon$...` prototype stores are excluded from `proto_method_stores`.
        {
            let mut m_synth = m.clone();
            let (f_synth, b_syn) =
                add_fn(&mut m_synth, cid, "synthMonFn", FunctionKind::Function, 4);
            emit_void(&mut m_synth, b_syn, Op::Return { value: None });
            let s_synth = m_synth.sym.intern("__erek_v2_mon$99$99");
            let term = m_synth.blocks[b_main.index()].insts.pop().unwrap();
            let cl_synth = alloc_closure(&mut m_synth, b_main, f_synth);
            emit_void(
                &mut m_synth,
                b_main,
                Op::StoreProp {
                    object: proto_a_raw,
                    name: s_synth,
                    value: cl_synth,
                },
            );
            m_synth.blocks[b_main.index()].insts.push(term);
            assert!(verify_module(&m_synth).is_ok());

            let links_s = ModuleLinkTable::build_with_policy(&m_synth, None, OHOS_SPECIFIER_POLICY);
            let lex_s = StaticLexEnvIndex::build(&m_synth, &links_s);
            let scan_s = scan_arkui_v2(&m_synth, &links_s, &lex_s);
            assert!(
                !scan_s.proto_method_stores[&cls_a_site].contains_key(&s_synth),
                "synthetic monitor prefix must be excluded from proto_method_stores"
            );
        }

        let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let lex = StaticLexEnvIndex::build(&m, &links);
        let scan = scan_arkui_v2(&m, &links, &lex);

        // Literal `f_lit_on_val` comes first, followed by deduplicated prototype `f_proto_on_val_2`,
        // followed by `Object.defineProperty` `f_def_prop_on_val`; Getter/Setter are excluded.
        assert_eq!(
            scan.resolved_monitor_funcs(&m, cls_a_site),
            vec![
                (s_on_val, f_lit_on_val),
                (s_on_val, f_proto_on_val_2),
                (s_on_val, f_def_prop_on_val),
                (s_on_extra, f_proto_extra),
            ]
        );
        assert_eq!(
            scan.resolved_monitor_funcs(&m, cls_b_site),
            vec![(s_on_token, f_on_token)]
        );

        assert!(needs_prepare_ohos_module(&m));
        prepare_ohos_module(&mut m);
        assert!(!needs_prepare_ohos_module(&m));

        let inst_count_after_first = m.insts.len();
        let val_count_after_first = m.values.len();
        prepare_ohos_module(&mut m);
        assert_eq!(
            (m.insts.len(), m.values.len()),
            (inst_count_after_first, val_count_after_first),
            "prepare_ohos_module must be strictly idempotent"
        );

        let links_post = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let lex_post = StaticLexEnvIndex::build(&m, &links_post);
        let scan_post = scan_arkui_v2(&m, &links_post, &lex_post);
        assert_eq!(
            scan_post.v2_synthetic_store_seeds.len(),
            2,
            "both AppStorageV2.connect classes must emit synthetic store seeds"
        );
        assert_eq!(
            scan_post.v2_synthetic_monitor_calls.len(),
            5,
            "3 onVal + 1 onExtra + 1 onToken synthetic monitor dispatch calls must be emitted"
        );
    }

    #[test]
    fn arkui_v2_scan_is_invariant_across_lifecycle_tail_harness_append() {
        use erek_ir::consts::LitMethodKind;

        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        let s_proto = m.sym.intern("prototype");
        let s_token = m.sym.intern("token");
        let s_on_token = m.sym.intern("onToken");
        let s_build = m.sym.intern("build");
        let s_init_render = m.sym.intern("initialRender");
        let s_init_render_view = m.sym.intern("initialRenderView");
        let s_each = m.sym.intern("each");
        let s_make_observed = m.sym.intern("makeObserved");
        let s_def_prop = m.sym.intern("defineProperty");
        let s_get = m.sym.intern("get");

        // 1. `@ObservedV2` model class `UserStore` with `@Monitor("token")`.
        let (ctor_store, b_ctor_store) =
            add_fn(&mut m, cid, "UserStore", FunctionKind::Constructor, 3);
        let p_store_this = m.functions[ctor_store.index()].params[2];
        let v_init_tok = load_str(&mut m, b_ctor_store, "seed");
        emit_void(
            &mut m,
            b_ctor_store,
            Op::StoreProp {
                object: p_store_this,
                name: s_token,
                value: v_init_tok,
            },
        );
        emit_void(&mut m, b_ctor_store, Op::Return { value: None });

        let (f_on_token, b_on_tok) = add_fn(&mut m, cid, "onToken", FunctionKind::Function, 4);
        emit_void(&mut m, b_on_tok, Op::Return { value: None });

        // 2. `@Component` view class `HeaderCard` with `Repeat(...).each(...)` and `UIUtils.makeObserved(...)`.
        let (ctor_header, b_ctor_hdr) =
            add_fn(&mut m, cid, "HeaderCard", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_ctor_hdr, Op::Return { value: None });

        let (f_hdr_render, b_hdr_render) =
            add_fn(&mut m, cid, "initialRender", FunctionKind::Function, 3);
        emit_void(&mut m, b_hdr_render, Op::Return { value: None });

        let (f_each_cb, b_each_cb) = add_fn(&mut m, cid, "eachCb", FunctionKind::Function, 4);
        emit_void(&mut m, b_each_cb, Op::Return { value: None });

        let (f_hdr_build, b_hdr_build) = add_fn(&mut m, cid, "build", FunctionKind::Function, 3);
        let empty_arr = emit_val(&mut m, b_hdr_build, Op::AllocArray { shape: None }).1;
        let s_repeat = m.sym.intern("Repeat");
        let repeat_fn = emit_val(
            &mut m,
            b_hdr_build,
            Op::TryGetGlobal {
                name: s_repeat,
                default: None,
            },
        )
        .1;
        let rep_chain = emit_val(
            &mut m,
            b_hdr_build,
            Op::Call {
                callee: repeat_fn,
                this: None,
                args: vec![empty_arr],
                kind: CallKind::Direct,
            },
        )
        .1;
        let each_fn = emit_val(
            &mut m,
            b_hdr_build,
            Op::LoadProp {
                object: rep_chain,
                name: s_each,
            },
        )
        .1;
        let each_cl = alloc_closure(&mut m, b_hdr_build, f_each_cb);
        let _ = emit_val(
            &mut m,
            b_hdr_build,
            Op::Call {
                callee: each_fn,
                this: Some(rep_chain),
                args: vec![each_cl],
                kind: CallKind::Direct,
            },
        );
        let empty_obj_shape = m.consts.push_object([]);
        let raw_obj = emit_val(
            &mut m,
            b_hdr_build,
            Op::AllocObject {
                shape: empty_obj_shape,
            },
        )
        .1;
        let s_ui_utils = m.sym.intern("UIUtils");
        let ui_utils = emit_val(
            &mut m,
            b_hdr_build,
            Op::TryGetGlobal {
                name: s_ui_utils,
                default: None,
            },
        )
        .1;
        let make_obs_fn = emit_val(
            &mut m,
            b_hdr_build,
            Op::LoadProp {
                object: ui_utils,
                name: s_make_observed,
            },
        )
        .1;
        let _ = emit_val(
            &mut m,
            b_hdr_build,
            Op::Call {
                callee: make_obs_fn,
                this: Some(ui_utils),
                args: vec![raw_obj],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_hdr_build, Op::Return { value: None });

        // 3. `@Entry @ComponentV2` view class `MainPage` with `@Provider` and `@Computed` getter.
        let (ctor_page, b_ctor_page) =
            add_fn(&mut m, cid, "MainPage", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_ctor_page, Op::Return { value: None });

        let (f_page_render, b_page_render) =
            add_fn(&mut m, cid, "initialRenderView", FunctionKind::Function, 3);
        emit_void(&mut m, b_page_render, Op::Return { value: None });

        let (f_computed_get, b_comp_get) =
            add_fn(&mut m, cid, "computedVal", FunctionKind::Getter, 3);
        emit_void(&mut m, b_comp_get, Op::Return { value: None });

        // `func_main_0` wiring all classes and decorators.
        let (_, b_main) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let c_ns0 = m.consts.push(Const::Int32(0));
        let empty_members = m.consts.push_array(vec![c_ns0]);

        let cls_store = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_store,
                heritage: None,
                members: empty_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        )
        .1;
        let s_obs_v2 = m.sym.intern("ObservedV2");
        let obs_v2_fn = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_obs_v2,
                default: None,
            },
        )
        .1;
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: obs_v2_fn,
                this: None,
                args: vec![cls_store],
                kind: CallKind::Direct,
            },
        );
        let proto_store = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: cls_store,
                name: s_proto,
            },
        )
        .1;
        let cl_on_token = alloc_closure(&mut m, b_main, f_on_token);
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: proto_store,
                name: s_on_token,
                value: cl_on_token,
            },
        );
        let s_monitor = m.sym.intern("Monitor");
        let mon_fn = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_monitor,
                default: None,
            },
        )
        .1;
        let k_tok = load_str(&mut m, b_main, "token");
        let mon_dec = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: mon_fn,
                this: None,
                args: vec![k_tok],
                kind: CallKind::Direct,
            },
        )
        .1;
        let k_on_tok = load_str(&mut m, b_main, "onToken");
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: mon_dec,
                this: None,
                args: vec![proto_store, k_on_tok],
                kind: CallKind::Direct,
            },
        );

        let c_k_ir = m.consts.push(Const::String(s_init_render));
        let c_m_ir = m.consts.push(Const::MethodRef {
            func: f_hdr_render,
            kind: LitMethodKind::Method,
        });
        let c_aff0 = m.consts.push(Const::MethodAffiliate(0));
        let c_k_build = m.consts.push(Const::String(s_build));
        let c_m_build = m.consts.push(Const::MethodRef {
            func: f_hdr_build,
            kind: LitMethodKind::Method,
        });
        let c_ns2 = m.consts.push(Const::Int32(2));
        let hdr_members = m.consts.push_array(vec![
            c_k_ir, c_m_ir, c_aff0, c_k_build, c_m_build, c_aff0, c_ns2,
        ]);
        let cls_header = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_header,
                heritage: None,
                members: hdr_members,
                member_attrs: Vec::new(),
                count: 2,
            })),
        )
        .1;
        let s_comp = m.sym.intern("Component");
        let comp_fn = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_comp,
                default: None,
            },
        )
        .1;
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: comp_fn,
                this: None,
                args: vec![cls_header],
                kind: CallKind::Direct,
            },
        );

        let cls_page = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_page,
                heritage: None,
                members: empty_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        )
        .1;
        let proto_page = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: cls_page,
                name: s_proto,
            },
        )
        .1;
        let cl_page_render = alloc_closure(&mut m, b_main, f_page_render);
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: proto_page,
                name: s_init_render_view,
                value: cl_page_render,
            },
        );
        let s_provider = m.sym.intern("Provider");
        let prov_fn = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_provider,
                default: None,
            },
        )
        .1;
        let k_shared = load_str(&mut m, b_main, "sharedToken");
        let prov_dec = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: prov_fn,
                this: None,
                args: vec![k_shared],
                kind: CallKind::Direct,
            },
        )
        .1;
        let k_prop = load_str(&mut m, b_main, "tokenProp");
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: prov_dec,
                this: None,
                args: vec![proto_page, k_prop],
                kind: CallKind::Direct,
            },
        );

        let s_object = m.sym.intern("Object");
        let obj_global = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_object,
                default: None,
            },
        )
        .1;
        let def_prop_fn = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: obj_global,
                name: s_def_prop,
            },
        )
        .1;
        let desc_obj = emit_val(
            &mut m,
            b_main,
            Op::AllocObject {
                shape: empty_obj_shape,
            },
        )
        .1;
        let cl_get = alloc_closure(&mut m, b_main, f_computed_get);
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: desc_obj,
                name: s_get,
                value: cl_get,
            },
        );
        let k_comp_val = load_str(&mut m, b_main, "computedVal");
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: def_prop_fn,
                this: Some(obj_global),
                args: vec![proto_page, k_comp_val, desc_obj],
                kind: CallKind::Direct,
            },
        );

        let dec_arr = emit_val(&mut m, b_main, Op::AllocArray { shape: None }).1;
        let s_entry = m.sym.intern("Entry");
        let entry_fn = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_entry,
                default: None,
            },
        )
        .1;
        let s_comp_v2 = m.sym.intern("ComponentV2");
        let comp_v2_fn = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_comp_v2,
                default: None,
            },
        )
        .1;
        let c_i0 = m.consts.push(Const::Int32(0));
        let v_i0 = emit_val(&mut m, b_main, Op::LoadConst(c_i0)).1;
        let c_i1 = m.consts.push(Const::Int32(1));
        let v_i1 = emit_val(&mut m, b_main, Op::LoadConst(c_i1)).1;
        emit_void(
            &mut m,
            b_main,
            Op::StorePropIdx {
                object: dec_arr,
                index: v_i0,
                value: entry_fn,
            },
        );
        emit_void(
            &mut m,
            b_main,
            Op::StorePropIdx {
                object: dec_arr,
                index: v_i1,
                value: comp_v2_fn,
            },
        );
        let s_ts_dec = m.sym.intern("__decorate");
        let ts_dec_fn = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_ts_dec,
                default: None,
            },
        )
        .1;
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: ts_dec_fn,
                this: None,
                args: vec![dec_arr, cls_page],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());

        let links_before = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let lex_before = StaticLexEnvIndex::build(&m, &links_before);
        reset_scan_arkui_v2_count();
        let scan_before = scan_arkui_v2(&m, &links_before, &lex_before);
        assert_eq!(scan_arkui_v2_count(), 1);
        assert_eq!(scan_before.view_decorated_classes.len(), 2);
        assert_eq!(scan_before.observed_model_classes.len(), 1);
        assert_eq!(scan_before.v2_context_props.len(), 1);
        assert_eq!(scan_before.define_property_accessors.len(), 1);
        assert_eq!(scan_before.ui_utils_identity_calls.len(), 1);
        assert_eq!(scan_before.repeat_steps.len(), 2);
        assert_eq!(scan_before.monitor_methods_by_class.len(), 1);
        assert!(scan_before.approx_heap_bytes() > 0);

        let plan = crate::lifecycle::plan_ohos_entry_model(&m, &links_before, None);
        assert!(plan.needs_harness());
        let mut m_aug = m.clone();
        let harness = plan.append(&mut m_aug);
        let harness_fid = harness
            .func
            .expect("multi-component ArkUI module must append lifecycle harness");
        assert_eq!(
            m_aug.func(harness_fid).map(|f| f.role),
            Some(FuncRole::SyntheticHarness)
        );
        assert!(verify_module(&m_aug).is_ok());

        let links_after =
            ModuleLinkTable::build_with_policy(&m_aug, harness.func, OHOS_SPECIFIER_POLICY);
        let lex_after = StaticLexEnvIndex::build(&m_aug, &links_after);
        let scan_after = scan_arkui_v2(&m_aug, &links_after, &lex_after);
        assert!(scan_before.unresolved_sym_lookups.is_empty());
        assert!(scan_before.is_valid_for_module(&m_aug));
        assert!(
            scan_before.semantically_eq(&scan_after),
            "scan_arkui_v2 must produce semantically identical ArkUiV2Scan before and after EntryPlan::append"
        );
    }

    #[test]
    fn arkui_v2_scan_refreshes_when_tail_harness_interns_previously_absent_monitor_or_class_symbols()
     {
        use std::sync::Arc;

        use erek_analysis::bridge::{AnalysisPlatform, ModuleShape, PrepareCtx};
        use erek_ir::consts::LitMethodKind;

        use crate::bridge::OhosAnalysisModel;

        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        let s_proto = m.sym.intern("prototype");
        let s_name = m.sym.intern("name");
        let s_on_item_name = m.sym.intern("onItemName");
        let s_build = m.sym.intern("build");
        let s_each = m.sym.intern("each");

        // Constructor named `#=#PrefixedModel` where clean name `PrefixedModel` is NOT yet interned.
        let (ctor_prefixed, b_cp) = add_fn(
            &mut m,
            cid,
            "#=#PrefixedModel",
            FunctionKind::Constructor,
            3,
        );
        let p_cp_this = m.functions[ctor_prefixed.index()].params[2];
        let v_seed_name = load_str(&mut m, b_cp, "init");
        emit_void(
            &mut m,
            b_cp,
            Op::StoreProp {
                object: p_cp_this,
                name: s_name,
                value: v_seed_name,
            },
        );
        emit_void(&mut m, b_cp, Op::Return { value: None });

        // `@ComponentV2` view with `@Monitor("item.name")` and `Repeat(arr).each(cb)`, where
        // `"item.name"` and `"name"` are interned prior to `EntryPlan::append`, while `"item"`
        // is NOT interned until `EntryPlan::append` pre-interns `"item"` for `Repeat`.
        let (ctor_view, b_cv) = add_fn(
            &mut m,
            cid,
            "RepeatMonitorView",
            FunctionKind::Constructor,
            3,
        );
        emit_void(&mut m, b_cv, Op::Return { value: None });

        let (f_on_item_name, b_mon) = add_fn(&mut m, cid, "onItemName", FunctionKind::Function, 4);
        emit_void(&mut m, b_mon, Op::Return { value: None });

        let (f_each_cb, b_ecb) = add_fn(&mut m, cid, "eachCb", FunctionKind::Function, 4);
        emit_void(&mut m, b_ecb, Op::Return { value: None });

        let (f_build, b_build) = add_fn(&mut m, cid, "build", FunctionKind::Function, 3);
        let arr_v = emit_val(&mut m, b_build, Op::AllocArray { shape: None }).1;
        let s_repeat = m.sym.intern("Repeat");
        let repeat_fn = emit_val(
            &mut m,
            b_build,
            Op::TryGetGlobal {
                name: s_repeat,
                default: None,
            },
        )
        .1;
        let rep_v = emit_val(
            &mut m,
            b_build,
            Op::Call {
                callee: repeat_fn,
                this: None,
                args: vec![arr_v],
                kind: CallKind::Direct,
            },
        )
        .1;
        let each_fn = emit_val(
            &mut m,
            b_build,
            Op::LoadProp {
                object: rep_v,
                name: s_each,
            },
        )
        .1;
        let each_cl = alloc_closure(&mut m, b_build, f_each_cb);
        let _ = emit_val(
            &mut m,
            b_build,
            Op::Call {
                callee: each_fn,
                this: Some(rep_v),
                args: vec![each_cl],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_build, Op::Return { value: None });

        let (_, b_main) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let c_ns0 = m.consts.push(Const::Int32(0));
        let empty_members = m.consts.push_array(vec![c_ns0]);
        let cls_prefixed = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_prefixed,
                heritage: None,
                members: empty_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        )
        .1;
        let s_asv2 = m.sym.intern("AppStorageV2");
        let asv2_g = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_asv2,
                default: None,
            },
        )
        .1;
        let s_connect = m.sym.intern("connect");
        let connect_fn = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: asv2_g,
                name: s_connect,
            },
        )
        .1;
        let (connect_iid, _) = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: connect_fn,
                this: Some(asv2_g),
                args: vec![cls_prefixed],
                kind: CallKind::Direct,
            },
        );

        let c_aff0 = m.consts.push(Const::MethodAffiliate(0));
        let c_k_build = m.consts.push(Const::String(s_build));
        let c_m_build = m.consts.push(Const::MethodRef {
            func: f_build,
            kind: LitMethodKind::Method,
        });
        let c_ns1 = m.consts.push(Const::Int32(1));
        let view_members = m
            .consts
            .push_array(vec![c_k_build, c_m_build, c_aff0, c_ns1]);
        let (view_cls_site, cls_view) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_view,
                heritage: None,
                members: view_members,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );
        let s_comp_v2 = m.sym.intern("ComponentV2");
        let comp_v2_fn = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_comp_v2,
                default: None,
            },
        )
        .1;
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: comp_v2_fn,
                this: None,
                args: vec![cls_view],
                kind: CallKind::Direct,
            },
        );
        let proto_view = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: cls_view,
                name: s_proto,
            },
        )
        .1;
        let cl_mon = alloc_closure(&mut m, b_main, f_on_item_name);
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: proto_view,
                name: s_on_item_name,
                value: cl_mon,
            },
        );
        let s_monitor = m.sym.intern("Monitor");
        let mon_fn = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_monitor,
                default: None,
            },
        )
        .1;
        let k_item_name = load_str(&mut m, b_main, "item.name");
        let mon_dec = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: mon_fn,
                this: None,
                args: vec![k_item_name],
                kind: CallKind::Direct,
            },
        )
        .1;
        let k_on_item_name = load_str(&mut m, b_main, "onItemName");
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: mon_dec,
                this: None,
                args: vec![proto_view, k_on_item_name],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());
        assert!(m.sym.get("item").is_none());
        assert!(m.sym.get("__ob_item").is_none());
        assert!(m.sym.get("PrefixedModel").is_none());

        let model = OhosAnalysisModel::new();
        let mut ctx = PrepareCtx::new(model.specifier_policy_chain());
        let pre_scan = ensure_arkui_v2_scan(&m, &mut ctx);
        assert!(pre_scan.is_valid_for_module(&m));
        assert!(
            pre_scan.unresolved_sym_lookups.contains(&"item".to_owned())
                && pre_scan
                    .unresolved_sym_lookups
                    .contains(&"__ob_item".to_owned())
                && pre_scan
                    .unresolved_sym_lookups
                    .contains(&"PrefixedModel".to_owned()),
            "pre-append scan must record uninterned monitor path segments and clean class default keys"
        );
        assert!(
            pre_scan.monitor_methods_by_class[&view_cls_site][0]
                .watched_paths
                .is_empty(),
            "before \"item\" is interned, watched_paths for \"item.name\" is empty"
        );

        let plan = model.plan_entry_with_ctx(&m, &mut ctx, None);
        assert!(plan.needs_harness());
        let prev_shape = ModuleShape::of(&m);
        let mut m_post = m.clone();
        let harness = plan.append(&mut m_post);
        assert!(harness.func.is_some());
        let s_item = m_post
            .sym
            .get("item")
            .expect("EntryPlan::append must intern \"item\" when Repeat is present");
        ctx.extend_tail_appended(&m_post, prev_shape);

        assert!(
            !pre_scan.is_valid_for_module(&m_post),
            "interning \"item\" during EntryPlan::append must invalidate pre_scan"
        );

        let refreshed = ensure_arkui_v2_scan(&m_post, &mut ctx);
        assert!(!Arc::ptr_eq(&pre_scan, &refreshed));
        assert!(refreshed.is_valid_for_module(&m_post));
        assert_eq!(
            refreshed.monitor_methods_by_class[&view_cls_site][0].watched_paths,
            vec![vec![s_item, s_name]]
        );

        let links_fresh =
            ModuleLinkTable::build_with_policy(&m_post, harness.func, OHOS_SPECIFIER_POLICY);
        let lex_fresh = StaticLexEnvIndex::build(&m_post, &links_fresh);
        let fresh_post_harness_scan = scan_arkui_v2(&m_post, &links_fresh, &lex_fresh);
        assert!(refreshed.semantically_eq(&fresh_post_harness_scan));

        let reactive_ctx = model.build_reactive_model_with_ctx(&m_post, &mut ctx);
        let reactive_fresh = model.build_reactive_model(&m_post, &links_fresh);
        assert_eq!(
            reactive_ctx.view_lifecycle_methods,
            reactive_fresh.view_lifecycle_methods
        );
        assert_eq!(
            reactive_ctx.view_render_calls,
            reactive_fresh.view_render_calls
        );

        // Also verify clean class-name interning invalidates `resolve_class_default_key_sym` fallback.
        let s_prefixed = m_post.sym.intern("PrefixedModel");
        assert!(!refreshed.is_valid_for_module(&m_post));
        let refreshed_cls = ensure_arkui_v2_scan(&m_post, &mut ctx);
        assert_eq!(
            refreshed_cls.v2_store_connects[&connect_iid].key,
            Some(s_prefixed)
        );
        let fresh_after_cls = scan_arkui_v2(&m_post, &links_fresh, &lex_fresh);
        assert!(refreshed_cls.semantically_eq(&fresh_after_cls));
    }

    #[test]
    fn arkui_v2_scan_connect_helper_key_is_invariant_across_zero_arg_synthetic_harness_call() {
        use std::sync::Arc;

        use erek_analysis::bridge::{AnalysisPlatform, ModuleShape, PrepareCtx};

        use crate::bridge::OhosAnalysisModel;

        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        // `function connectHelper(k) { return AppStorageV2.connect(T, k); }`
        let (f_helper, b_helper) = add_fn(&mut m, cid, "connectHelper", FunctionKind::Function, 4);
        m.functions[f_helper.index()].modifiers =
            erek_ir::Modifiers::PUBLIC.union(erek_ir::Modifiers::STATIC);
        let p_k = m.functions[f_helper.index()].params[3];
        let s_t = m.sym.intern("UnresolvedStoreType");
        let t_val = emit_val(
            &mut m,
            b_helper,
            Op::TryGetGlobal {
                name: s_t,
                default: None,
            },
        )
        .1;
        let s_asv2 = m.sym.intern("AppStorageV2");
        let asv2_g = emit_val(
            &mut m,
            b_helper,
            Op::TryGetGlobal {
                name: s_asv2,
                default: None,
            },
        )
        .1;
        let s_connect = m.sym.intern("connect");
        let connect_fn = emit_val(
            &mut m,
            b_helper,
            Op::LoadProp {
                object: asv2_g,
                name: s_connect,
            },
        )
        .1;
        let (connect_iid, connected) = emit_val(
            &mut m,
            b_helper,
            Op::Call {
                callee: connect_fn,
                this: Some(asv2_g),
                args: vec![t_val, p_k],
                kind: CallKind::Direct,
            },
        );
        emit_void(
            &mut m,
            b_helper,
            Op::Return {
                value: Some(connected),
            },
        );

        // Normal caller `func_main_0` invoking `connectHelper("a")`.
        let (f_main, b_main) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        m.functions[f_main.index()].modifiers =
            erek_ir::Modifiers::PUBLIC.union(erek_ir::Modifiers::STATIC);
        let cl_helper = alloc_closure(&mut m, b_main, f_helper);
        let v_a = load_str(&mut m, b_main, "a");
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: cl_helper,
                this: None,
                args: vec![v_a],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());

        let model = OhosAnalysisModel::new();
        let mut ctx = PrepareCtx::new(model.specifier_policy_chain());
        let cached = ensure_arkui_v2_scan(&m, &mut ctx);
        assert!(cached.used_const_string_analysis);
        assert!(cached.is_valid_for_module(&m));
        assert_eq!(
            cached.v2_store_connects[&connect_iid].key_name.as_deref(),
            Some("a")
        );

        // Append a `FuncRole::SyntheticHarness` tail function calling `connectHelper()` with 0 args.
        let prev_shape = ModuleShape::of(&m);
        let (f_harness, b_harness) = add_fn(
            &mut m,
            cid,
            "__erek_zero_arg_harness__",
            FunctionKind::Function,
            0,
        );
        m.functions[f_harness.index()].modifiers =
            erek_ir::Modifiers::PUBLIC.union(erek_ir::Modifiers::STATIC);
        m.functions[f_harness.index()].role = FuncRole::SyntheticHarness;
        let cl_harness_target = alloc_closure(&mut m, b_harness, f_helper);
        let _ = emit_val(
            &mut m,
            b_harness,
            Op::Call {
                callee: cl_harness_target,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_harness, Op::Return { value: None });
        assert!(verify_module(&m).is_ok());

        ctx.extend_tail_appended(&m, prev_shape);
        assert!(
            !cached.is_valid_for_module(&m),
            "pre-harness scan that consulted ConstStringAnalysis must refresh after tail harness append"
        );
        let refreshed_after = ensure_arkui_v2_scan(&m, &mut ctx);
        assert!(!Arc::ptr_eq(&cached, &refreshed_after));
        assert!(refreshed_after.is_valid_for_module(&m));
        assert_eq!(refreshed_after.v2_store_connects[&connect_iid].key, None);
        assert_eq!(
            refreshed_after.v2_store_connects[&connect_iid].key_name,
            None
        );

        let links_post =
            ModuleLinkTable::build_with_policy(&m, Some(f_harness), OHOS_SPECIFIER_POLICY);
        let lex_post = StaticLexEnvIndex::build(&m, &links_post);
        let fresh_post_harness_scan = scan_arkui_v2(&m, &links_post, &lex_post);
        assert_eq!(
            fresh_post_harness_scan.v2_store_connects[&connect_iid].key,
            None
        );
        assert!(refreshed_after.semantically_eq(&fresh_post_harness_scan));
    }
}
