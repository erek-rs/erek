//! Closed-provenance lattice types, method/getter hierarchy lookup,
//! oracle site-to-provenance mapping, and iterative provenance evaluation (`#97`).

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashSet};

use erek_ir::collections::{BitSet, DetHashMap, DetHashSet};
use erek_ir::op::SuperKey;
use erek_ir::query::{ConstPropKey, resolve_const_prop_key};
use erek_ir::usedef::ModuleUses;
use erek_ir::{
    CallKind, ClassId, ConstView, EdgeKind, FuncId, InstId, LexEnvKind, Module, Op, Sym, ValueDef,
    ValueId,
};

use super::ClosedDispatchOracle;
use super::harvest::{ClosedHarvest, unique_home_owner, unique_inst_or_ctor_class};
use crate::callgraph::CallGraph;
use crate::callgraph::reactive::{ReactiveModelIndex, WrapperMethodOp};
use crate::control::CoroutineIndex;
use crate::dataflow::callable::{classify_dyn_prop_key, is_any_index_compatible_prop_str};
use crate::dataflow::heap::{FieldKey, peel_movs};
use crate::dataflow::ifds::CallGraphOracle;
use crate::dataflow::lex_env::StaticLexEnvIndex;
use crate::module_link::{ModuleLinkTable, ModuleSlotRef};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum ClosedProvItem {
    Callable(FuncId),
    ClassObj(u32),
    ClassInstExact(u32),
    ClassInstSubtree(u32),
    ObjLit(InstId),
    ModuleNs(ClassId),
    ReactiveWrapper(InstId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SdkBaseKind {
    ReactiveView,
    HostLifecycle,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ClosedSuperRef {
    Unresolved,
    Root,
    KnownSdkBase(SdkBaseKind),
    ExternalBase,
    Internal(u32),
}

pub(super) struct ClosedClassInfo {
    pub(super) def_inst: InstId,
    pub(super) ctor: FuncId,
    pub(super) enclosing_func: FuncId,
    pub(super) heritage: Option<ValueId>,
    pub(super) static_methods: BTreeMap<Sym, FuncId>,
    pub(super) instance_methods: BTreeMap<Sym, FuncId>,
    pub(super) static_getters: BTreeMap<Sym, FuncId>,
    pub(super) instance_getters: BTreeMap<Sym, FuncId>,
    pub(super) static_accessors: HashSet<Sym>,
    pub(super) instance_accessors: HashSet<Sym>,
    pub(super) ambiguous_static: HashSet<Sym>,
    pub(super) ambiguous_instance: HashSet<Sym>,
    pub(super) has_opaque_static_key: bool,
    pub(super) has_opaque_instance_key: bool,
    pub(super) ctor_self_well_behaved: bool,
    pub(super) ctor_chain_well_behaved: bool,
    pub(super) ctor_unconditionally_calls_super: bool,
    pub(super) ctor_clean_this_all_insts: bool,
    pub(super) ctor_defined_own_props: HashSet<Sym>,
    pub(super) ctor_assigned_props: HashSet<Sym>,
    pub(super) super_ref: ClosedSuperRef,
    pub(super) sub_classes: Vec<u32>,
    pub(super) heritage_carrier_classes: Vec<u32>,
    pub(super) class_obj_sealed: bool,
    pub(super) all_subclasses_sealed: bool,
    pub(super) class_inst_sealed: bool,
}

#[derive(Default)]
pub(super) struct ClosedObjLitInfo {
    pub(super) methods: BTreeMap<Sym, Vec<FuncId>>,
    pub(super) stores: BTreeMap<Sym, Vec<(FuncId, ValueId)>>,
    pub(super) invalid_props: HashSet<Sym>,
    pub(super) sealed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ClosedSelfSlot {
    Lex(u32, u16),
    Mod(ModuleSlotRef),
}

pub(super) type ClosedEvalMemo = DetHashMap<(FuncId, ValueId), Option<BTreeSet<ClosedProvItem>>>;

#[derive(Clone, Copy)]
pub(super) struct TrackedClosedCalls<'a> {
    map: &'a BTreeMap<InstId, Vec<FuncId>>,
    closed_bits: &'a BitSet,
    queried_unclosed: Option<&'a RefCell<BitSet>>,
}

impl<'a> TrackedClosedCalls<'a> {
    #[inline]
    pub(super) const fn new(
        map: &'a BTreeMap<InstId, Vec<FuncId>>,
        closed_bits: &'a BitSet,
        queried_unclosed: Option<&'a RefCell<BitSet>>,
    ) -> Self {
        Self {
            map,
            closed_bits,
            queried_unclosed,
        }
    }

    #[inline]
    pub(super) fn get(&self, iid: &InstId) -> Option<&'a Vec<FuncId>> {
        if !self.closed_bits.contains(iid.index()) {
            if let Some(q) = self.queried_unclosed {
                q.borrow_mut().set(iid.index());
            }
            return None;
        }
        self.map.get(iid)
    }

    #[inline]
    pub(super) fn contains_key(&self, iid: &InstId) -> bool {
        let has = self.closed_bits.contains(iid.index());
        if !has && let Some(q) = self.queried_unclosed {
            q.borrow_mut().set(iid.index());
        }
        has
    }
}

pub(super) struct ClosedEvalCtx<'a> {
    pub(super) module: &'a Module,
    pub(super) uses: &'a ModuleUses,
    pub(super) links: &'a ModuleLinkTable,
    pub(super) static_lex_env: &'a StaticLexEnvIndex,
    pub(super) coroutines: &'a CoroutineIndex,
    pub(super) reactive: &'a ReactiveModelIndex,
    pub(super) callgraph: &'a CallGraph,
    pub(super) static_tables: &'a std::sync::Arc<crate::callgraph::SharedStaticTypeTables>,
    pub(super) oracle: &'a dyn ClosedDispatchOracle,
    pub(super) harness_fid: Option<FuncId>,
    pub(super) harvest: &'a ClosedHarvest,
    pub(super) classes: &'a [ClosedClassInfo],
    pub(super) method_this_open: &'a [bool],
    pub(super) open_callable_written: &'a HashSet<Sym>,
    pub(super) inst_callable_written: &'a [HashSet<Sym>],
    pub(super) lex_slot_prov: &'a BTreeMap<(u32, u16), BTreeSet<ClosedProvItem>>,
    pub(super) mod_slot_prov: &'a BTreeMap<ModuleSlotRef, BTreeSet<ClosedProvItem>>,
    pub(super) static_field_prov: &'a BTreeMap<(u32, Sym), BTreeSet<ClosedProvItem>>,
    pub(super) inst_field_prov: &'a BTreeMap<(u32, Sym), BTreeSet<ClosedProvItem>>,
    pub(super) obj_lit_prop_prov: &'a BTreeMap<(InstId, Sym), BTreeSet<ClosedProvItem>>,
    pub(super) param_prov: &'a BTreeMap<ValueId, BTreeSet<ClosedProvItem>>,
    pub(super) wrapper_prov: &'a BTreeMap<InstId, BTreeSet<ClosedProvItem>>,
    pub(super) func_ret_prov: &'a [Option<BTreeSet<ClosedProvItem>>],
    pub(super) call_closed_callees: TrackedClosedCalls<'a>,
    pub(super) memo: &'a RefCell<ClosedEvalMemo>,
    pub(super) in_heritage_eval: bool,
}

enum ClosedEvalCont {
    Root,
    LoadProp(Sym),
    NewCall,
    WrapperGet,
}

enum ClosedEvalStep {
    EnterVal { func: FuncId, val: ValueId },
    FinishCont { cont: ClosedEvalCont },
}

pub(super) const MAX_CLOSED_PROV: usize = 64;
pub(super) const MAX_CLASS_HIERARCHY: usize = 128;

#[inline]
pub(super) fn edge_is_pruned_exceptional(module: &Module, edge: &erek_ir::Edge) -> bool {
    edge.kind == EdgeKind::Exceptional && !erek_ir::block_may_throw(module, edge.from)
}

fn is_nullish_const_peeled(module: &Module, pv: ValueId) -> bool {
    let cid = match module.value(pv).map(|val| val.def) {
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
            Some(ConstView::Undefined | ConstView::Null | ConstView::Hole)
        )
    })
}

pub(super) fn is_nullish_const_val(module: &Module, v: ValueId) -> bool {
    is_nullish_const_peeled(module, peel_movs(module, v))
}

fn is_null_const_peeled(module: &Module, pv: ValueId) -> bool {
    let cid = match module.value(pv).map(|val| val.def) {
        Some(ValueDef::Const(c)) => Some(c),
        Some(ValueDef::Inst(iid)) => match module.inst(iid).map(|i| &i.op) {
            Some(Op::LoadConst(c)) => Some(*c),
            _ => None,
        },
        _ => None,
    };
    cid.is_some_and(|c| matches!(module.consts.get(c), Some(ConstView::Null)))
}

pub(super) fn may_be_null_val(module: &Module, v: ValueId) -> bool {
    let mut stack: Vec<ValueId> = vec![v];
    let mut visited: HashSet<ValueId> = HashSet::new();
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        if is_null_const_peeled(module, cur) {
            return true;
        }
        let Some(ValueDef::Inst(iid)) = module.value(cur).map(|val| val.def) else {
            continue;
        };
        match module.inst(iid).map(|i| &i.op) {
            Some(Op::Mov { src }) => {
                stack.push(*src);
            }
            Some(Op::Phi { entries }) => {
                for entry in entries {
                    if !edge_is_pruned_exceptional(module, &entry.edge) {
                        stack.push(entry.value);
                    }
                }
            }
            _ => {}
        }
    }
    false
}

fn is_definitely_primitive_peeled(module: &Module, pv: ValueId) -> bool {
    let cid_opt = match module.value(pv).map(|val| val.def) {
        Some(ValueDef::Const(cid)) => Some(cid),
        Some(ValueDef::Inst(iid)) => match module.inst(iid).map(|i| &i.op) {
            Some(Op::LoadConst(cid)) => Some(*cid),
            Some(Op::UnaryOp { .. } | Op::BinaryOp { .. } | Op::Compare { .. }) => {
                return true;
            }
            _ => None,
        },
        _ => None,
    };
    cid_opt.is_some_and(|cid| {
        matches!(
            module.consts.get(cid),
            Some(
                ConstView::Undefined
                    | ConstView::Null
                    | ConstView::Hole
                    | ConstView::Bool(_)
                    | ConstView::Int32(_)
                    | ConstView::Float32(_)
                    | ConstView::Int64(_)
                    | ConstView::UInt64(_)
                    | ConstView::Number(_)
                    | ConstView::String(_)
                    | ConstView::BigInt(_)
            )
        )
    })
}

pub(super) fn is_definitely_primitive_val(module: &Module, v: ValueId) -> bool {
    is_definitely_primitive_peeled(module, peel_movs(module, v))
}

pub(super) fn plain_alloc_inst_id(module: &Module, v: ValueId) -> Option<InstId> {
    let pv = peel_movs(module, v);
    let ValueDef::Inst(iid) = module.value(pv)?.def else {
        return None;
    };
    matches!(
        module.inst(iid).map(|i| &i.op),
        Some(
            Op::AllocObject { .. }
                | Op::AllocArray { .. }
                | Op::CreateObjectWithExcludedKeys { .. }
        )
    )
    .then_some(iid)
}

pub(super) fn is_fresh_plain_alloc_val(module: &Module, v: ValueId) -> bool {
    plain_alloc_inst_id(module, v).is_some()
}

#[inline]
pub(super) fn peel_closure_func_val(module: &Module, val: ValueId) -> Option<FuncId> {
    erek_ir::query::peel_closure_func_with_policy(
        module,
        val,
        erek_ir::query::CarrierPolicy::ALLOC_CLOSURE,
    )
}

pub(super) fn is_numeric_or_obj_proto_sym(module: &Module, sym: Sym) -> bool {
    let Some(s) = module.sym.resolve(sym) else {
        return true;
    };
    if is_any_index_compatible_prop_str(s) {
        return true;
    }
    crate::builtins::is_object_proto_builtin_prop(s)
}

pub(super) fn is_clean_external_base_val(
    module: &Module,
    links: &ModuleLinkTable,
    global_written_syms: &HashSet<Sym>,
    enclosing_func: FuncId,
    hv: ValueId,
) -> bool {
    let pv = peel_movs(module, hv);
    let Some(ValueDef::Inst(iid)) = module.value(pv).map(|v| v.def) else {
        return false;
    };
    let f_cid = links.func_class(enclosing_func).unwrap_or_else(|| {
        module
            .func(enclosing_func)
            .map_or(ClassId::new(0), |fd| fd.class_id)
    });
    match module.inst(iid).map(|i| &i.op) {
        Some(Op::TryGetGlobal { name, .. }) => !global_written_syms.contains(name),
        Some(Op::LoadModuleVar { index, kind }) if !kind.is_local() => links
            .external_load(f_cid, *index)
            .is_some_and(|t| t.slots.is_empty() && t.namespace_classes.is_empty()),
        Some(Op::LoadProp { object, .. }) => {
            let po = peel_movs(module, *object);
            let Some(ValueDef::Inst(oiid)) = module.value(po).map(|v| v.def) else {
                return false;
            };
            match module.inst(oiid).map(|i| &i.op) {
                Some(Op::LoadModuleVar { index, kind }) if !kind.is_local() => links
                    .external_load(f_cid, *index)
                    .is_some_and(|t| t.slots.is_empty() && t.namespace_classes.is_empty()),
                Some(Op::GetModuleNamespace { index }) => {
                    links.namespace_target(f_cid, *index).is_none()
                }
                _ => false,
            }
        }
        _ => false,
    }
}

pub(super) fn callee_prop_load(module: &Module, val: ValueId) -> Option<(ValueId, Sym)> {
    let pv = peel_movs(module, val);
    let ValueDef::Inst(iid) = module.value(pv)?.def else {
        return None;
    };
    match &module.inst(iid)?.op {
        Op::LoadProp { object, name } => Some((*object, *name)),
        Op::LoadPropDyn { object, key } => match classify_dyn_prop_key(module, *key) {
            FieldKey::Named(name) => Some((*object, name)),
            FieldKey::AnyIndex | FieldKey::AnyDynamic => None,
        },
        _ => None,
    }
}

pub(super) fn is_object_or_reflect_global(module: &Module, val: ValueId) -> bool {
    let pv = peel_movs(module, val);
    let Some(ValueDef::Inst(iid)) = module.value(pv).map(|v| v.def) else {
        return false;
    };
    if let Some(Op::TryGetGlobal { name, .. }) = module.inst(iid).map(|i| &i.op) {
        return matches!(module.sym.resolve(*name), Some("Object" | "Reflect"));
    }
    if let Some((object, name)) = callee_prop_load(module, pv)
        && matches!(module.sym.resolve(name), Some("Object" | "Reflect"))
    {
        let pg = peel_movs(module, object);
        return matches!(
            module.value(pg).and_then(|v| match v.def {
                ValueDef::Inst(giid) => module.inst(giid).map(|gi| &gi.op),
                _ => None,
            }),
            Some(Op::LoadGlobalObject)
        );
    }
    false
}

pub(super) fn collect_func_global_obj_carriers(
    module: &Module,
    fd: &erek_ir::FunctionData,
) -> HashSet<ValueId> {
    let mut carriers: HashSet<ValueId> = HashSet::new();
    for &b in &fd.blocks {
        let Some(bb) = module.block(b) else { continue };
        for &iid in &bb.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            let Some(res) = inst.result else {
                continue;
            };
            let is_seed = match &inst.op {
                Op::LoadGlobalObject => true,
                Op::TryGetGlobal { name, .. } => matches!(
                    module.sym.resolve(*name),
                    Some("globalThis" | "window" | "global" | "self")
                ),
                _ => false,
            };
            if is_seed {
                carriers.insert(res);
            }
        }
    }
    if carriers.is_empty() {
        return carriers;
    }
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                let Some(res) = inst.result else {
                    continue;
                };
                if carriers.contains(&res) {
                    continue;
                }
                let prop = match &inst.op {
                    Op::Mov { src } => carriers.contains(src),
                    Op::Phi { entries } => entries.iter().any(|entry| {
                        !edge_is_pruned_exceptional(module, &entry.edge)
                            && carriers.contains(&entry.value)
                    }),
                    Op::LoadProp { object, name } => {
                        carriers.contains(object)
                            && matches!(
                                module.sym.resolve(*name),
                                Some("globalThis" | "window" | "global" | "self")
                            )
                    }
                    Op::LoadPropDyn { object, key } => {
                        carriers.contains(object)
                            && matches!(
                                classify_dyn_prop_key(module, *key),
                                FieldKey::Named(s)
                                    if matches!(
                                        module.sym.resolve(s),
                                        Some("globalThis" | "window" | "global" | "self")
                                    )
                            )
                    }
                    _ => false,
                };
                if prop && carriers.insert(res) {
                    changed = true;
                }
            }
        }
    }
    carriers
}

pub(super) fn scan_func_global_obj_carrier_writes(
    module: &Module,
    fd: &erek_ir::FunctionData,
    carriers: &HashSet<ValueId>,
    mut on_named_write: impl FnMut(Sym),
) -> bool {
    if carriers.is_empty() {
        return false;
    }
    let mut has_dyn = false;
    for &b in &fd.blocks {
        let Some(bb) = module.block(b) else { continue };
        for &iid in &bb.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::StoreGlobal { value, .. }
                | Op::StoreGlobalRecord { value, .. }
                | Op::TryStoreGlobal { value, .. }
                | Op::PutLexVar { value, .. }
                | Op::StoreModuleVar { value, .. }
                | Op::ArraySpread { src: value, .. }
                | Op::CreateObjectWithExcludedKeys { obj: value, .. }
                | Op::Return { value: Some(value) }
                | Op::AsyncResolve { value, .. } => {
                    if carriers.contains(value) {
                        has_dyn = true;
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
                    if carriers.contains(value) {
                        has_dyn = true;
                    }
                    if carriers.contains(object) {
                        if module.sym.resolve(*name) == Some("__proto__") {
                            has_dyn = true;
                        } else {
                            on_named_write(*name);
                        }
                    }
                }
                Op::DefineMethod { object, name, .. } => {
                    if carriers.contains(object) {
                        if module.sym.resolve(*name) == Some("__proto__") {
                            has_dyn = true;
                        } else {
                            on_named_write(*name);
                        }
                    }
                }
                Op::StorePropIdx { object, value, .. }
                | Op::StoreOwnPropIdx { object, value, .. } => {
                    if carriers.contains(value) || carriers.contains(object) {
                        has_dyn = true;
                    }
                }
                Op::StorePropDyn { object, key, value }
                | Op::StoreOwnPropDyn {
                    object, key, value, ..
                } => {
                    if carriers.contains(value) {
                        has_dyn = true;
                    }
                    if carriers.contains(object) {
                        match classify_dyn_prop_key(module, *key) {
                            FieldKey::Named(name)
                                if module.sym.resolve(name) != Some("__proto__") =>
                            {
                                on_named_write(name);
                            }
                            _ => {
                                has_dyn = true;
                            }
                        }
                    }
                }
                Op::DefineGetterSetterByValue { obj, key, .. } => {
                    if carriers.contains(obj) {
                        match classify_dyn_prop_key(module, *key) {
                            FieldKey::Named(name)
                                if module.sym.resolve(name) != Some("__proto__") =>
                            {
                                on_named_write(name);
                            }
                            _ => {
                                has_dyn = true;
                            }
                        }
                    }
                }
                Op::DeleteProp { object, key } => {
                    if carriers.contains(object) {
                        match classify_dyn_prop_key(module, *key) {
                            FieldKey::Named(name)
                                if module.sym.resolve(name) != Some("__proto__") =>
                            {
                                on_named_write(name);
                            }
                            _ => {
                                has_dyn = true;
                            }
                        }
                    }
                }
                Op::SetObjectWithProto { obj, .. } => {
                    if carriers.contains(obj) {
                        has_dyn = true;
                    }
                }
                Op::CopyDataProps { dst, src } => {
                    if carriers.contains(dst) || carriers.contains(src) {
                        has_dyn = true;
                    }
                }
                Op::Call {
                    callee, this, args, ..
                } => {
                    if carriers.contains(callee) || args.iter().any(|a| carriers.contains(a)) {
                        has_dyn = true;
                    } else if let Some(t) = *this
                        && carriers.contains(&t)
                    {
                        let pcal = peel_movs(module, *callee);
                        let safe_global_recv =
                            callee_prop_load(module, pcal).is_some_and(|(object, name)| {
                                (carriers.contains(&object)
                                    || carriers.contains(&peel_movs(module, object)))
                                    && !matches!(
                                        module.sym.resolve(name),
                                        Some("__defineGetter__" | "__defineSetter__")
                                    )
                            });
                        if !safe_global_recv {
                            has_dyn = true;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    has_dyn
}

pub(super) fn merge_closed_prov_set(
    acc: &mut Option<BTreeSet<ClosedProvItem>>,
    src: Option<&BTreeSet<ClosedProvItem>>,
) -> bool {
    let Some(next) = src else {
        *acc = None;
        return false;
    };
    if next.is_empty() {
        *acc = None;
        return false;
    }
    if let Some(cur) = acc.as_mut() {
        cur.extend(next.iter().copied());
        if cur.len() > MAX_CLOSED_PROV {
            *acc = None;
            return false;
        }
        true
    } else {
        false
    }
}

/// Whether `fd` defines or mutates property `prop` on any object or object literal.
#[must_use]
pub fn func_or_lit_defines_prop(module: &Module, fd: &erek_ir::FunctionData, prop: Sym) -> bool {
    for &b in &fd.blocks {
        let Some(bb) = module.block(b) else { continue };
        for &iid in &bb.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::StoreProp { name, .. }
                | Op::StoreOwnPropName { name, .. }
                | Op::DefineMethod { name, .. }
                | Op::StoreSuper {
                    key: SuperKey::Name(name),
                    ..
                } if *name == prop => {
                    return true;
                }
                Op::StorePropDyn { key, .. } | Op::StoreOwnPropDyn { key, .. } => {
                    match classify_dyn_prop_key(module, *key) {
                        FieldKey::Named(n) if n == prop => return true,
                        FieldKey::AnyDynamic => return true,
                        FieldKey::AnyIndex => {
                            if module
                                .sym
                                .resolve(prop)
                                .is_none_or(is_any_index_compatible_prop_str)
                            {
                                return true;
                            }
                        }
                        FieldKey::Named(_) => {}
                    }
                }
                Op::DefineGetterSetterByValue { .. } => return true,
                Op::AllocObject { shape } => {
                    if let Some(ConstView::ObjectLiteral(entries)) = module.consts.get(*shape)
                        && entries.iter().any(|entry| {
                            let key = resolve_const_prop_key(module, entry.key);
                            matches!(key, ConstPropKey::Sym(s) if s == prop)
                                || matches!(key, ConstPropKey::Opaque)
                        })
                    {
                        return true;
                    }
                }
                _ => {}
            }
        }
    }
    false
}

/// Whether `cb_val` traces exclusively through `Mov` / `Phi` / `AllocClosure`
/// to local callable definitions contained in `gap_callees`.
#[must_use]
pub fn is_closed_local_cb_arg(module: &Module, cb_val: ValueId, gap_callees: &[FuncId]) -> bool {
    let mut stack = vec![cb_val];
    let mut visited = HashSet::new();
    let mut any_leaf = false;
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        let Some(v) = module.value(cur) else {
            return false;
        };
        match v.def {
            ValueDef::Const(cid) => match module.consts.get(cid) {
                Some(ConstView::MethodRef { func, .. }) if gap_callees.contains(&func) => {
                    any_leaf = true;
                }
                _ => return false,
            },
            ValueDef::Param(_) | ValueDef::ExceptionParam(_) => return false,
            ValueDef::Inst(iid) => match module.inst(iid).map(|i| &i.op) {
                Some(Op::Mov { src } | Op::AllocClosure { func: src }) => stack.push(*src),
                Some(Op::Phi { entries }) => {
                    for entry in entries.iter().rev() {
                        stack.push(entry.value);
                    }
                }
                Some(Op::DefineFunc { body, .. }) if gap_callees.contains(body) => {
                    any_leaf = true;
                }
                Some(Op::LoadConst(cid)) => match module.consts.get(*cid) {
                    Some(ConstView::MethodRef { func, .. }) if gap_callees.contains(&func) => {
                        any_leaf = true;
                    }
                    _ => return false,
                },
                _ => return false,
            },
        }
    }
    any_leaf
}

pub(super) fn is_subclass_or_eq(classes: &[ClosedClassInfo], sub: u32, anc: u32) -> bool {
    let mut cur = sub;
    let mut visited = HashSet::new();
    while visited.len() < MAX_CLASS_HIERARCHY && visited.insert(cur) {
        if cur == anc {
            return true;
        }
        let Some(cls) = classes.get(cur as usize) else {
            return false;
        };
        match cls.super_ref {
            ClosedSuperRef::Internal(sup) => cur = sup,
            ClosedSuperRef::Root
            | ClosedSuperRef::KnownSdkBase(_)
            | ClosedSuperRef::ExternalBase
            | ClosedSuperRef::Unresolved => {
                return false;
            }
        }
    }
    false
}

pub(super) fn lookup_closed_static_method(
    module: &Module,
    classes: &[ClosedClassInfo],
    static_written: &[HashSet<Sym>],
    cidx: u32,
    prop: Sym,
) -> Option<FuncId> {
    if is_numeric_or_obj_proto_sym(module, prop) {
        return None;
    }
    let mut cur = cidx;
    let mut visited = HashSet::new();
    while visited.len() < MAX_CLASS_HIERARCHY && visited.insert(cur) {
        let cls = classes.get(cur as usize)?;
        if !cls.class_obj_sealed
            || cls.has_opaque_static_key
            || static_written
                .get(cur as usize)
                .is_some_and(|w| w.contains(&prop))
            || cls.static_accessors.contains(&prop)
            || cls.ambiguous_static.contains(&prop)
        {
            return None;
        }
        if let Some(&mfid) = cls.static_methods.get(&prop) {
            return Some(mfid);
        }
        match cls.super_ref {
            ClosedSuperRef::Internal(sup) => cur = sup,
            ClosedSuperRef::Root
            | ClosedSuperRef::KnownSdkBase(_)
            | ClosedSuperRef::ExternalBase
            | ClosedSuperRef::Unresolved => {
                return None;
            }
        }
    }
    None
}

fn sdk_base_may_define_prop(reactive: &ReactiveModelIndex, kind: SdkBaseKind, prop: Sym) -> bool {
    match kind {
        SdkBaseKind::ReactiveView => true,
        SdkBaseKind::HostLifecycle => reactive.is_host_lifecycle_base_prop(prop),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "borrows independent class/callable-write tables during pre-context and eval passes"
)]
pub(super) fn lookup_closed_inst_method(
    module: &Module,
    reactive: &ReactiveModelIndex,
    classes: &[ClosedClassInfo],
    open_callable_written: &HashSet<Sym>,
    inst_callable_written: &[HashSet<Sym>],
    cidx: u32,
    prop: Sym,
    include_subs: bool,
) -> Option<BTreeSet<ClosedProvItem>> {
    if is_numeric_or_obj_proto_sym(module, prop) || open_callable_written.contains(&prop) {
        return None;
    }
    let root_cls = classes.get(cidx as usize)?;
    if !root_cls.class_inst_sealed || (include_subs && !root_cls.all_subclasses_sealed) {
        return None;
    }
    let mut targets = vec![cidx];
    if include_subs {
        let mut q_idx = 0usize;
        while q_idx < targets.len() {
            if targets.len() > MAX_CLASS_HIERARCHY {
                return None;
            }
            let cur_t = targets[q_idx];
            q_idx += 1;
            let t_cls = classes.get(cur_t as usize)?;
            if !t_cls.class_inst_sealed {
                return None;
            }
            for &sub in &t_cls.sub_classes {
                if !targets.contains(&sub) {
                    targets.push(sub);
                }
            }
        }
    }
    let mut out = BTreeSet::new();
    for start in targets {
        let mut cur = start;
        let mut visited = HashSet::new();
        loop {
            if visited.len() >= MAX_CLASS_HIERARCHY || !visited.insert(cur) {
                return None;
            }
            let cls = classes.get(cur as usize)?;
            if !cls.class_obj_sealed
                || !cls.ctor_chain_well_behaved
                || cls.has_opaque_instance_key
                || inst_callable_written
                    .get(cur as usize)
                    .is_some_and(|w| w.contains(&prop))
                || cls.instance_accessors.contains(&prop)
                || cls.ambiguous_instance.contains(&prop)
            {
                return None;
            }
            if let Some(&mfid) = cls.instance_methods.get(&prop) {
                out.insert(ClosedProvItem::Callable(mfid));
                if out.len() > MAX_CLOSED_PROV {
                    return None;
                }
                break;
            }
            match cls.super_ref {
                ClosedSuperRef::Internal(sup) => cur = sup,
                ClosedSuperRef::Root => {
                    if !include_subs {
                        return None;
                    }
                    break;
                }
                ClosedSuperRef::KnownSdkBase(kind) => {
                    let _ = module.sym.resolve(prop)?;
                    if !include_subs || sdk_base_may_define_prop(reactive, kind, prop) {
                        return None;
                    }
                    break;
                }
                ClosedSuperRef::ExternalBase | ClosedSuperRef::Unresolved => return None,
            }
        }
    }
    (!out.is_empty()).then_some(out)
}

fn lookup_closed_static_getter(
    ctx: &ClosedEvalCtx<'_>,
    cidx: u32,
    prop: Sym,
) -> Option<BTreeSet<ClosedProvItem>> {
    if is_numeric_or_obj_proto_sym(ctx.module, prop) {
        return None;
    }
    let mut cur = cidx;
    let mut visited = HashSet::new();
    while visited.len() < MAX_CLASS_HIERARCHY && visited.insert(cur) {
        let cls = ctx.classes.get(cur as usize)?;
        if !cls.class_obj_sealed
            || cls.has_opaque_static_key
            || ctx
                .harvest
                .static_written
                .get(cur as usize)
                .is_some_and(|w| w.contains(&prop))
            || cls.ambiguous_static.contains(&prop)
        {
            return None;
        }
        if cls.static_methods.contains_key(&prop) {
            return None;
        }
        if let Some(&gfid) = cls.static_getters.get(&prop) {
            return ctx.func_ret_prov.get(gfid.index())?.clone();
        }
        if cls.static_accessors.contains(&prop) {
            return None;
        }
        match cls.super_ref {
            ClosedSuperRef::Internal(sup) => cur = sup,
            ClosedSuperRef::Root
            | ClosedSuperRef::KnownSdkBase(_)
            | ClosedSuperRef::ExternalBase
            | ClosedSuperRef::Unresolved => {
                return None;
            }
        }
    }
    None
}

fn lookup_closed_inst_getter(
    ctx: &ClosedEvalCtx<'_>,
    root_func: FuncId,
    cidx: u32,
    prop: Sym,
    include_subs: bool,
) -> Option<BTreeSet<ClosedProvItem>> {
    if is_numeric_or_obj_proto_sym(ctx.module, prop) || ctx.open_callable_written.contains(&prop) {
        return None;
    }
    let root_cls = ctx.classes.get(cidx as usize)?;
    if !root_cls.class_inst_sealed || (include_subs && !root_cls.all_subclasses_sealed) {
        return None;
    }
    let mut targets = vec![cidx];
    if include_subs {
        let mut q_idx = 0usize;
        while q_idx < targets.len() {
            if targets.len() > MAX_CLASS_HIERARCHY {
                return None;
            }
            let cur_t = targets[q_idx];
            q_idx += 1;
            let t_cls = ctx.classes.get(cur_t as usize)?;
            if !t_cls.class_inst_sealed {
                return None;
            }
            for &sub in &t_cls.sub_classes {
                if !targets.contains(&sub) {
                    targets.push(sub);
                }
            }
        }
    }

    let mut out = BTreeSet::new();
    for start in targets {
        let mut cur = start;
        let mut visited = HashSet::new();
        loop {
            if visited.len() >= MAX_CLASS_HIERARCHY || !visited.insert(cur) {
                return None;
            }
            let cls = ctx.classes.get(cur as usize)?;
            if !cls.class_obj_sealed
                || !cls.ctor_chain_well_behaved
                || cls.has_opaque_instance_key
                || ctx
                    .inst_callable_written
                    .get(cur as usize)
                    .is_some_and(|w| w.contains(&prop))
                || cls.ambiguous_instance.contains(&prop)
            {
                return None;
            }
            if cls.instance_methods.contains_key(&prop) {
                return None;
            }
            // Fast reactive-bridge resolution (`this.<backing_prop>` -> `wrapper_prov`)
            // plus general closed getter return provenance.
            if let Some(bridge) = ctx.reactive.bridge_for(cls.def_inst, prop)
                && bridge.class_site == cls.def_inst
            {
                if !can_fallback_to_inst_field(ctx, root_func, start, bridge.backing_prop, false) {
                    return None;
                }
                let backing_set = ctx.inst_field_prov.get(&(start, bridge.backing_prop))?;
                for bitem in backing_set {
                    let ClosedProvItem::ReactiveWrapper(w_iid) = *bitem else {
                        return None;
                    };
                    let wp = ctx.wrapper_prov.get(&w_iid)?;
                    out.extend(wp.iter().copied());
                    if out.len() > MAX_CLOSED_PROV {
                        return None;
                    }
                }
                break;
            }
            if let Some(&gfid) = cls.instance_getters.get(&prop) {
                let g_ret = ctx.func_ret_prov.get(gfid.index())?.as_ref()?;
                out.extend(g_ret.iter().copied());
                if out.len() > MAX_CLOSED_PROV {
                    return None;
                }
                break;
            }
            if cls.instance_accessors.contains(&prop) {
                return None;
            }
            match cls.super_ref {
                ClosedSuperRef::Internal(sup) => cur = sup,
                ClosedSuperRef::Root
                | ClosedSuperRef::KnownSdkBase(_)
                | ClosedSuperRef::ExternalBase
                | ClosedSuperRef::Unresolved => {
                    return None;
                }
            }
        }
    }
    (!out.is_empty()).then_some(out)
}

fn can_fallback_to_static_field(ctx: &ClosedEvalCtx<'_>, cidx: u32, prop: Sym) -> bool {
    if is_numeric_or_obj_proto_sym(ctx.module, prop) || ctx.open_callable_written.contains(&prop) {
        return false;
    }
    let mut cur = cidx;
    let mut visited = HashSet::new();
    while visited.len() < MAX_CLASS_HIERARCHY && visited.insert(cur) {
        let Some(cls) = ctx.classes.get(cur as usize) else {
            return false;
        };
        if !cls.class_obj_sealed
            || cls.has_opaque_static_key
            || cls.ambiguous_static.contains(&prop)
            || cls.static_methods.contains_key(&prop)
            || cls.static_accessors.contains(&prop)
            || (cur != cidx
                && ctx
                    .harvest
                    .static_written
                    .get(cur as usize)
                    .is_some_and(|w| w.contains(&prop)))
        {
            return false;
        }
        match cls.super_ref {
            ClosedSuperRef::Internal(sup) => cur = sup,
            ClosedSuperRef::Root => return true,
            ClosedSuperRef::KnownSdkBase(_)
            | ClosedSuperRef::ExternalBase
            | ClosedSuperRef::Unresolved => return false,
        }
    }
    false
}

fn can_fallback_to_inst_field(
    ctx: &ClosedEvalCtx<'_>,
    root_func: FuncId,
    cidx: u32,
    prop: Sym,
    include_subs: bool,
) -> bool {
    if is_numeric_or_obj_proto_sym(ctx.module, prop) || ctx.open_callable_written.contains(&prop) {
        return false;
    }
    let Some(fp) = ctx.inst_field_prov.get(&(cidx, prop)) else {
        return false;
    };
    if fp.is_empty() {
        return false;
    }
    let Some(root_cls) = ctx.classes.get(cidx as usize) else {
        return false;
    };
    if !root_cls.class_inst_sealed || (include_subs && !root_cls.all_subclasses_sealed) {
        return false;
    }
    let mut targets = vec![cidx];
    if include_subs {
        let mut q_idx = 0usize;
        while q_idx < targets.len() {
            if targets.len() > MAX_CLASS_HIERARCHY {
                return false;
            }
            let cur_t = targets[q_idx];
            q_idx += 1;
            let Some(t_cls) = ctx.classes.get(cur_t as usize) else {
                return false;
            };
            if !t_cls.class_inst_sealed {
                return false;
            }
            for &sub in &t_cls.sub_classes {
                if !targets.contains(&sub) {
                    targets.push(sub);
                }
            }
        }
    }
    for start in targets {
        let mut cur = start;
        let mut visited = HashSet::new();
        let mut chain_ctors: Vec<FuncId> = Vec::new();
        let mut chain_reaches_cur_ctor = true;
        let mut all_derived_call_super = true;
        let mut defined_own_owner: Option<u32> = None;
        let mut assigned_owner: Option<u32> = None;
        loop {
            if visited.len() >= MAX_CLASS_HIERARCHY || !visited.insert(cur) {
                return false;
            }
            let Some(cls) = ctx.classes.get(cur as usize) else {
                return false;
            };
            if cls.ctor == root_func
                || !cls.class_obj_sealed
                || !cls.class_inst_sealed
                || !cls.ctor_chain_well_behaved
                || cls.has_opaque_instance_key
                || cls.ambiguous_instance.contains(&prop)
                || cls.instance_methods.contains_key(&prop)
                || cls.instance_accessors.contains(&prop)
                || ctx.reactive.bridge_for(cls.def_inst, prop).is_some()
            {
                return false;
            }
            chain_ctors.push(cls.ctor);
            if defined_own_owner.is_some_and(|d| d != cur) && !cls.ctor_clean_this_all_insts {
                defined_own_owner = None;
            }
            if assigned_owner.is_some_and(|d| d != cur) && !cls.ctor_clean_this_all_insts {
                assigned_owner = None;
            }
            if chain_reaches_cur_ctor {
                if defined_own_owner.is_none() && cls.ctor_defined_own_props.contains(&prop) {
                    defined_own_owner = Some(cur);
                }
                if assigned_owner.is_none() && cls.ctor_assigned_props.contains(&prop) {
                    assigned_owner = Some(cur);
                }
            }
            if !matches!(cls.super_ref, ClosedSuperRef::Root)
                && !cls.ctor_unconditionally_calls_super
            {
                all_derived_call_super = false;
                chain_reaches_cur_ctor = false;
            }
            match cls.super_ref {
                ClosedSuperRef::Internal(sup) => {
                    cur = sup;
                }
                ClosedSuperRef::Root => break,
                ClosedSuperRef::KnownSdkBase(kind) => {
                    if ctx.module.sym.resolve(prop).is_none()
                        || ctx.reactive.is_host_injected_inst_prop(prop)
                    {
                        return false;
                    }
                    if sdk_base_may_define_prop(ctx.reactive, kind, prop) {
                        // On `ReactiveView`, compiler-synthesized reactive wrapper
                        // backing slots (`this.__stateVar = new ReactiveStateCell(...)` /
                        // `this.initializeConsume(...)`) must be unconditionally defined as
                        // own properties (either via `StoreOwnPropName` `[[DefineOwnProperty]]`
                        // or via `StoreProp` paired with an independent setter-free SDK base
                        // proof), with all derived constructors calling `super()`, evaluated
                        // outside `chain_ctors`, and carrying exclusively `ReactiveWrapper`
                        // provenance from `chain_ctors`.
                        let has_own_prop_proof = defined_own_owner.is_some()
                            || (assigned_owner.is_some()
                                && ctx.reactive.is_reactive_view_setter_free_prop(prop));
                        let is_ctor_owned_wrapper_slot = kind == SdkBaseKind::ReactiveView
                            && all_derived_call_super
                            && !chain_ctors.contains(&root_func)
                            && !ctx.reactive.is_view_bookkeeping_sym(prop)
                            && has_own_prop_proof
                            && fp.iter().all(|item| match *item {
                                ClosedProvItem::ReactiveWrapper(w_iid) => ctx
                                    .reactive
                                    .wrapper_call(w_iid)
                                    .is_some_and(|wc| chain_ctors.contains(&wc.func)),
                                _ => false,
                            });
                        if !is_ctor_owned_wrapper_slot {
                            return false;
                        }
                    }
                    break;
                }
                ClosedSuperRef::ExternalBase | ClosedSuperRef::Unresolved => return false,
            }
        }
    }
    true
}

fn map_precise_sites_to_closed_prov(
    ctx: &ClosedEvalCtx<'_>,
    pv: ValueId,
    query_at: InstId,
) -> Option<BTreeSet<ClosedProvItem>> {
    let sites = ctx.oracle.precise_sites_at(pv, query_at)?;
    if sites.is_empty() || sites.len() > MAX_CLOSED_PROV {
        return None;
    }
    let mut out = BTreeSet::new();
    for site_iid in sites.iter() {
        if ctx.reactive.wrapper_call(site_iid).is_some() {
            out.insert(ClosedProvItem::ReactiveWrapper(site_iid));
            continue;
        }
        if let Some(cidx) = ctx
            .harvest
            .class_by_inst
            .get(site_iid.index())
            .copied()
            .flatten()
        {
            out.insert(ClosedProvItem::ClassObj(cidx));
            continue;
        }
        if ctx
            .harvest
            .obj_lits
            .get(&site_iid)
            .is_some_and(|lit| lit.sealed)
        {
            out.insert(ClosedProvItem::ObjLit(site_iid));
            continue;
        }
        let sinst = ctx.module.inst(site_iid)?;
        match &sinst.op {
            Op::DefineFunc { body, .. } => {
                out.insert(ClosedProvItem::Callable(*body));
            }
            Op::AllocClosure { .. } => {
                let sres = sinst.result?;
                let mfid = peel_closure_func_val(ctx.module, sres)?;
                out.insert(ClosedProvItem::Callable(mfid));
            }
            Op::LoadConst(cid) => match ctx.module.consts.get(*cid) {
                Some(ConstView::MethodRef { func: mfid, .. }) => {
                    out.insert(ClosedProvItem::Callable(mfid));
                }
                _ => return None,
            },
            Op::GetModuleNamespace { index } => {
                if !ctx.links.has_multi_record_esm() {
                    return None;
                }
                let sfid = ctx.links.inst_func(ctx.module, site_iid)?;
                let scid = ctx.links.func_class(sfid).unwrap_or_else(|| {
                    ctx.module
                        .func(sfid)
                        .map_or(ClassId::new(0), |fd| fd.class_id)
                });
                let ncid = ctx.links.namespace_target(scid, *index)?;
                if ctx.links.has_unresolved_star(ncid) {
                    return None;
                }
                out.insert(ClosedProvItem::ModuleNs(ncid));
            }
            Op::Call {
                kind: CallKind::New,
                ..
            } => {
                let in_harness = ctx.links.inst_func(ctx.module, site_iid) == ctx.harness_fid;
                let cals = if let Some(closed_cals) = ctx.call_closed_callees.get(&site_iid) {
                    closed_cals.as_slice()
                } else if in_harness {
                    ctx.callgraph.callees_of_call_at(site_iid)
                } else {
                    return None;
                };
                if cals.is_empty() {
                    return None;
                }
                for &cf in cals {
                    let cidx = ctx
                        .harvest
                        .ctor_owner
                        .get(cf.index())
                        .and_then(|c| c.unique())?;
                    if unique_inst_or_ctor_class(
                        &ctx.harvest.ctor_owner,
                        &ctx.harvest.method_owner,
                        cf.index(),
                    ) != Some(cidx)
                    {
                        return None;
                    }
                    let cls = ctx.classes.get(cidx as usize)?;
                    if !cls.ctor_chain_well_behaved || (in_harness && !cls.class_obj_sealed) {
                        return None;
                    }
                    out.insert(ClosedProvItem::ClassInstExact(cidx));
                }
            }
            _ => return None,
        }
        if out.len() > MAX_CLOSED_PROV {
            return None;
        }
    }
    (!out.is_empty()).then_some(out)
}

pub(super) fn eval_closed_prov_iter(
    ctx: &ClosedEvalCtx<'_>,
    self_slot: Option<ClosedSelfSlot>,
    root_func: FuncId,
    root_val: ValueId,
) -> Option<BTreeSet<ClosedProvItem>> {
    let module = ctx.module;
    let root_pv = ctx.uses.mov_root(root_val);
    if is_nullish_const_peeled(module, root_pv) {
        return Some(BTreeSet::new());
    }
    if is_definitely_primitive_peeled(module, root_pv) {
        return None;
    }
    if self_slot.is_none()
        && let Some(cached) = ctx.memo.borrow().get(&(root_func, root_pv))
    {
        return cached.clone();
    }
    let res = eval_closed_prov_uncached(ctx, self_slot, root_func, root_pv);
    if self_slot.is_none() {
        ctx.memo
            .borrow_mut()
            .insert((root_func, root_pv), res.clone());
    }
    res
}

fn eval_closed_prov_uncached(
    ctx: &ClosedEvalCtx<'_>,
    self_slot: Option<ClosedSelfSlot>,
    root_func: FuncId,
    root_val: ValueId,
) -> Option<BTreeSet<ClosedProvItem>> {
    const MAX_EVAL_STEPS: usize = 128;
    let module = ctx.module;
    let links = ctx.links;
    let mut steps = vec![
        ClosedEvalStep::FinishCont {
            cont: ClosedEvalCont::Root,
        },
        ClosedEvalStep::EnterVal {
            func: root_func,
            val: root_val,
        },
    ];
    let mut accum_stack: Vec<BTreeSet<ClosedProvItem>> = vec![BTreeSet::new()];
    let mut vis_inline = [(FuncId::new(0), ValueId::new(0)); 16];
    let mut vis_len = 0usize;
    let mut vis_spill: Option<DetHashSet<(FuncId, ValueId)>> = None;
    let mut hit_self_slot = false;
    let mut hit_clean_nullish = false;
    let mut budget = 0usize;

    while let Some(step) = steps.pop() {
        budget += 1;
        if budget > MAX_EVAL_STEPS {
            return None;
        }
        match step {
            ClosedEvalStep::FinishCont { cont } => match cont {
                ClosedEvalCont::Root => {
                    let final_set = accum_stack.pop()?;
                    if final_set.len() > MAX_CLOSED_PROV {
                        return None;
                    }
                    if final_set.is_empty() {
                        return ((self_slot.is_some() && hit_self_slot) || hit_clean_nullish)
                            .then_some(final_set);
                    }
                    return Some(final_set);
                }
                ClosedEvalCont::NewCall => {
                    let callee_set = accum_stack.pop()?;
                    if callee_set.is_empty() {
                        return None;
                    }
                    let parent = accum_stack.last_mut()?;
                    for item in callee_set {
                        let ClosedProvItem::ClassObj(cidx) = item else {
                            return None;
                        };
                        let cls = ctx.classes.get(cidx as usize)?;
                        if !cls.ctor_chain_well_behaved {
                            return None;
                        }
                        parent.insert(ClosedProvItem::ClassInstExact(cidx));
                        if parent.len() > MAX_CLOSED_PROV {
                            return None;
                        }
                    }
                }
                ClosedEvalCont::WrapperGet => {
                    let w_set = accum_stack.pop()?;
                    if w_set.is_empty() {
                        return None;
                    }
                    let parent = accum_stack.last_mut()?;
                    for item in w_set {
                        let ClosedProvItem::ReactiveWrapper(w_iid) = item else {
                            return None;
                        };
                        let wp = ctx.wrapper_prov.get(&w_iid)?;
                        parent.extend(wp.iter().copied());
                        if parent.len() > MAX_CLOSED_PROV {
                            return None;
                        }
                    }
                }
                ClosedEvalCont::LoadProp(prop) => {
                    let obj_set = accum_stack.pop()?;
                    if obj_set.is_empty() {
                        return None;
                    }
                    let at_root = accum_stack.len() == 1;
                    let parent = accum_stack.last_mut()?;
                    for item in obj_set {
                        match item {
                            ClosedProvItem::ModuleNs(ns_cid) => {
                                if links.has_unresolved_star(ns_cid) {
                                    return None;
                                }
                                if let Some(slots) =
                                    links.namespace_exports(ns_cid).and_then(|m| m.get(&prop))
                                    && !slots.is_empty()
                                {
                                    for sr in slots {
                                        let sp = ctx.mod_slot_prov.get(sr)?;
                                        parent.extend(sp.iter().copied());
                                    }
                                } else if let Some(sub_cids) = links
                                    .namespace_submodules(ns_cid)
                                    .and_then(|m| m.get(&prop))
                                    && !sub_cids.is_empty()
                                {
                                    for &scid in sub_cids {
                                        if links.has_unresolved_star(scid) {
                                            return None;
                                        }
                                        parent.insert(ClosedProvItem::ModuleNs(scid));
                                    }
                                } else {
                                    return None;
                                }
                            }
                            ClosedProvItem::ClassObj(cidx) => {
                                if let Some(mfid) = lookup_closed_static_method(
                                    module,
                                    ctx.classes,
                                    &ctx.harvest.static_written,
                                    cidx,
                                    prop,
                                ) {
                                    parent.insert(ClosedProvItem::Callable(mfid));
                                } else if let Some(gset) =
                                    lookup_closed_static_getter(ctx, cidx, prop)
                                {
                                    parent.extend(gset);
                                } else if can_fallback_to_static_field(ctx, cidx, prop)
                                    && let Some(fp) = ctx.static_field_prov.get(&(cidx, prop))
                                {
                                    parent.extend(fp.iter().copied());
                                } else {
                                    return None;
                                }
                            }
                            ClosedProvItem::ClassInstExact(cidx) => {
                                if let Some(mset) = lookup_closed_inst_method(
                                    module,
                                    ctx.reactive,
                                    ctx.classes,
                                    ctx.open_callable_written,
                                    ctx.inst_callable_written,
                                    cidx,
                                    prop,
                                    false,
                                ) {
                                    parent.extend(mset);
                                } else if let Some(gset) =
                                    lookup_closed_inst_getter(ctx, root_func, cidx, prop, false)
                                {
                                    parent.extend(gset);
                                } else if can_fallback_to_inst_field(
                                    ctx, root_func, cidx, prop, false,
                                ) && let Some(fp) = ctx.inst_field_prov.get(&(cidx, prop))
                                {
                                    parent.extend(fp.iter().copied());
                                } else {
                                    return None;
                                }
                            }
                            ClosedProvItem::ClassInstSubtree(cidx) => {
                                if let Some(mset) = lookup_closed_inst_method(
                                    module,
                                    ctx.reactive,
                                    ctx.classes,
                                    ctx.open_callable_written,
                                    ctx.inst_callable_written,
                                    cidx,
                                    prop,
                                    true,
                                ) {
                                    parent.extend(mset);
                                } else if let Some(gset) =
                                    lookup_closed_inst_getter(ctx, root_func, cidx, prop, true)
                                {
                                    parent.extend(gset);
                                } else if can_fallback_to_inst_field(
                                    ctx, root_func, cidx, prop, true,
                                ) && let Some(fp) = ctx.inst_field_prov.get(&(cidx, prop))
                                {
                                    parent.extend(fp.iter().copied());
                                } else {
                                    return None;
                                }
                            }
                            ClosedProvItem::ObjLit(lit_iid) => {
                                if is_numeric_or_obj_proto_sym(module, prop) {
                                    return None;
                                }
                                let info = ctx.harvest.obj_lits.get(&lit_iid)?;
                                if !info.sealed || info.invalid_props.contains(&prop) {
                                    return None;
                                }
                                if let Some(p) = ctx.obj_lit_prop_prov.get(&(lit_iid, prop)) {
                                    parent.extend(p.iter().copied());
                                } else if info.methods.contains_key(&prop)
                                    || info.stores.get(&prop).is_some_and(|st| {
                                        st.iter().any(|&(_, sv)| !is_nullish_const_val(module, sv))
                                    })
                                {
                                    return None;
                                } else if at_root {
                                    hit_clean_nullish = true;
                                }
                            }
                            ClosedProvItem::Callable(_) | ClosedProvItem::ReactiveWrapper(_) => {
                                return None;
                            }
                        }
                        if parent.len() > MAX_CLOSED_PROV {
                            return None;
                        }
                    }
                }
            },
            ClosedEvalStep::EnterVal { func, val } => {
                let pv = ctx.uses.mov_root(val);
                if is_nullish_const_peeled(module, pv) {
                    if accum_stack.len() == 1 {
                        hit_clean_nullish = true;
                    }
                    continue;
                }
                let already_visited = if let Some(ref mut set) = vis_spill {
                    !set.insert((func, pv))
                } else if vis_inline[..vis_len].contains(&(func, pv)) {
                    true
                } else if vis_len < vis_inline.len() {
                    vis_inline[vis_len] = (func, pv);
                    vis_len += 1;
                    false
                } else {
                    let mut set = DetHashSet::default();
                    for &item in &vis_inline {
                        set.insert(item);
                    }
                    set.insert((func, pv));
                    vis_spill = Some(set);
                    false
                };
                if already_visited {
                    return None;
                }
                let f_cid = links
                    .func_class(func)
                    .unwrap_or_else(|| module.func(func).map_or(ClassId::new(0), |fd| fd.class_id));
                let v = module.value(pv)?;
                let query_at = match v.def {
                    ValueDef::Inst(diid) => Some(diid),
                    _ => ctx
                        .harvest
                        .func_entry_inst
                        .get(func.index())
                        .copied()
                        .flatten(),
                };
                if let Some(qat) = query_at
                    && let Some(r2_set) = map_precise_sites_to_closed_prov(ctx, pv, qat)
                {
                    let top = accum_stack.last_mut()?;
                    top.extend(r2_set);
                    if top.len() > MAX_CLOSED_PROV {
                        return None;
                    }
                    continue;
                }
                match v.def {
                    ValueDef::Const(cid) => match module.consts.get(cid) {
                        Some(ConstView::MethodRef { func: mfid, .. }) => {
                            accum_stack
                                .last_mut()?
                                .insert(ClosedProvItem::Callable(mfid));
                        }
                        _ => return None,
                    },
                    ValueDef::Param(_) => {
                        if ctx
                            .harvest
                            .this_param_of
                            .get(func.index())
                            .copied()
                            .flatten()
                            == Some(pv)
                        {
                            if ctx
                                .method_this_open
                                .get(func.index())
                                .copied()
                                .unwrap_or(false)
                            {
                                return None;
                            }
                            let top = accum_stack.last_mut()?;
                            if let Some((cidx, is_static)) = unique_home_owner(
                                &ctx.harvest.ctor_owner,
                                &ctx.harvest.method_owner,
                                func.index(),
                            ) {
                                if is_static {
                                    if ctx.in_heritage_eval {
                                        return None;
                                    }
                                    let cls = ctx.classes.get(cidx as usize)?;
                                    if !cls.class_obj_sealed {
                                        return None;
                                    }
                                    if cls.sub_classes.is_empty() {
                                        top.insert(ClosedProvItem::ClassObj(cidx));
                                    } else if cls.all_subclasses_sealed {
                                        let mut subs = vec![cidx];
                                        let mut qi = 0usize;
                                        while qi < subs.len() {
                                            if subs.len() > MAX_CLOSED_PROV {
                                                return None;
                                            }
                                            let cur_c = subs[qi];
                                            qi += 1;
                                            top.insert(ClosedProvItem::ClassObj(cur_c));
                                            for &sc in &ctx.classes.get(cur_c as usize)?.sub_classes
                                            {
                                                if !subs.contains(&sc) {
                                                    subs.push(sc);
                                                }
                                            }
                                        }
                                    } else {
                                        return None;
                                    }
                                } else {
                                    top.insert(ClosedProvItem::ClassInstSubtree(cidx));
                                }
                            } else if ctx
                                .harvest
                                .ctor_owner
                                .get(func.index())
                                .is_some_and(|c| c.is_any())
                                || ctx
                                    .harvest
                                    .method_owner
                                    .get(func.index())
                                    .is_some_and(|m| m.is_any())
                            {
                                return None;
                            } else {
                                let pp = ctx.param_prov.get(&pv)?;
                                top.extend(pp.iter().copied());
                                if top.len() > MAX_CLOSED_PROV {
                                    return None;
                                }
                            }
                        } else {
                            let pp = ctx.param_prov.get(&pv)?;
                            let top = accum_stack.last_mut()?;
                            top.extend(pp.iter().copied());
                            if top.len() > MAX_CLOSED_PROV {
                                return None;
                            }
                        }
                    }
                    ValueDef::ExceptionParam(_) => return None,
                    ValueDef::Inst(iid) => match module.inst(iid).map(|i| &i.op) {
                        Some(
                            Op::Mov { src }
                            | Op::AllocClosure { func: src }
                            | Op::Await { value: src }
                            | Op::AwaitUncaught { value: src, .. },
                        ) => {
                            steps.push(ClosedEvalStep::EnterVal { func, val: *src });
                        }
                        Some(Op::ResumeGenerator { .. }) => {
                            if ctx.coroutines.is_pairing_incomplete(iid) {
                                return None;
                            }
                            let awaited = ctx.coroutines.awaited_values(iid);
                            if awaited.is_empty() {
                                return None;
                            }
                            for &av in awaited.iter().rev() {
                                steps.push(ClosedEvalStep::EnterVal { func, val: av });
                            }
                        }
                        Some(Op::Phi { entries }) => {
                            for entry in entries.iter().rev() {
                                if !edge_is_pruned_exceptional(module, &entry.edge) {
                                    steps.push(ClosedEvalStep::EnterVal {
                                        func,
                                        val: entry.value,
                                    });
                                }
                            }
                        }
                        Some(Op::LoadConst(cid)) => match module.consts.get(*cid) {
                            Some(ConstView::MethodRef { func: mfid, .. }) => {
                                accum_stack
                                    .last_mut()?
                                    .insert(ClosedProvItem::Callable(mfid));
                            }
                            _ => return None,
                        },
                        Some(Op::DefineFunc { body, .. }) => {
                            accum_stack
                                .last_mut()?
                                .insert(ClosedProvItem::Callable(*body));
                        }
                        Some(Op::DefineClass(_) | Op::DefineSendableClass(_)) => {
                            let cidx = ctx
                                .harvest
                                .class_by_inst
                                .get(iid.index())
                                .copied()
                                .flatten()?;
                            accum_stack
                                .last_mut()?
                                .insert(ClosedProvItem::ClassObj(cidx));
                        }
                        Some(Op::AllocObject { .. }) => {
                            if ctx.harvest.obj_lits.get(&iid).is_some_and(|o| o.sealed) {
                                accum_stack.last_mut()?.insert(ClosedProvItem::ObjLit(iid));
                            } else {
                                return None;
                            }
                        }
                        Some(Op::GetLexVar { slot, kind, .. }) if *kind != LexEnvKind::Patch => {
                            if ctx.harvest.unmapped_lex_put_classes.contains(&f_cid) {
                                return None;
                            }
                            let eids = ctx.static_lex_env.env_ids_at(iid);
                            if eids.is_empty() {
                                return None;
                            }
                            let at_root = accum_stack.len() == 1;
                            let top = accum_stack.last_mut()?;
                            for &eid in eids {
                                if at_root && self_slot == Some(ClosedSelfSlot::Lex(eid, *slot)) {
                                    hit_self_slot = true;
                                    continue;
                                }
                                let sp = ctx.lex_slot_prov.get(&(eid, *slot))?;
                                top.extend(sp.iter().copied());
                                if top.len() > MAX_CLOSED_PROV {
                                    return None;
                                }
                            }
                        }
                        Some(Op::LoadModuleVar { index, kind }) => {
                            if !links.has_multi_record_esm() {
                                return None;
                            }
                            let at_root = accum_stack.len() == 1;
                            let top = accum_stack.last_mut()?;
                            if kind.is_local() {
                                let sr = ModuleSlotRef {
                                    class_id: f_cid,
                                    slot: *index,
                                };
                                if at_root && self_slot == Some(ClosedSelfSlot::Mod(sr)) {
                                    hit_self_slot = true;
                                    continue;
                                }
                                let sp = ctx.mod_slot_prov.get(&sr)?;
                                top.extend(sp.iter().copied());
                            } else {
                                let t = links.external_load(f_cid, *index)?;
                                if t.unresolved_external
                                    || !t.json_consts.is_empty()
                                    || (t.slots.is_empty() && t.namespace_classes.is_empty())
                                {
                                    return None;
                                }
                                for &sr in &t.slots {
                                    if at_root && self_slot == Some(ClosedSelfSlot::Mod(sr)) {
                                        hit_self_slot = true;
                                        continue;
                                    }
                                    let sp = ctx.mod_slot_prov.get(&sr)?;
                                    top.extend(sp.iter().copied());
                                }
                                for &ncid in &t.namespace_classes {
                                    if links.has_unresolved_star(ncid) {
                                        return None;
                                    }
                                    top.insert(ClosedProvItem::ModuleNs(ncid));
                                }
                            }
                            if top.len() > MAX_CLOSED_PROV {
                                return None;
                            }
                        }
                        Some(Op::GetModuleNamespace { index }) => {
                            if !links.has_multi_record_esm() {
                                return None;
                            }
                            let ncid = links.namespace_target(f_cid, *index)?;
                            if links.has_unresolved_star(ncid) {
                                return None;
                            }
                            accum_stack
                                .last_mut()?
                                .insert(ClosedProvItem::ModuleNs(ncid));
                        }
                        Some(Op::LoadProp { object, name }) => {
                            accum_stack.push(BTreeSet::new());
                            steps.push(ClosedEvalStep::FinishCont {
                                cont: ClosedEvalCont::LoadProp(*name),
                            });
                            steps.push(ClosedEvalStep::EnterVal { func, val: *object });
                        }
                        Some(Op::LoadSuper {
                            key: SuperKey::Name(name),
                            ..
                        }) => {
                            let (owner_cidx, is_static) = unique_home_owner(
                                &ctx.harvest.ctor_owner,
                                &ctx.harvest.method_owner,
                                func.index(),
                            )?;
                            let ClosedSuperRef::Internal(sup_cidx) =
                                ctx.classes.get(owner_cidx as usize)?.super_ref
                            else {
                                return None;
                            };
                            let top = accum_stack.last_mut()?;
                            if is_static {
                                let mfid = lookup_closed_static_method(
                                    module,
                                    ctx.classes,
                                    &ctx.harvest.static_written,
                                    sup_cidx,
                                    *name,
                                )?;
                                top.insert(ClosedProvItem::Callable(mfid));
                            } else {
                                let mset = lookup_closed_inst_method(
                                    module,
                                    ctx.reactive,
                                    ctx.classes,
                                    ctx.open_callable_written,
                                    ctx.inst_callable_written,
                                    sup_cidx,
                                    *name,
                                    false,
                                )?;
                                top.extend(mset);
                            }
                        }
                        Some(Op::Call {
                            kind, callee, args, ..
                        }) => {
                            if ctx.reactive.wrapper_call(iid).is_some() {
                                accum_stack
                                    .last_mut()?
                                    .insert(ClosedProvItem::ReactiveWrapper(iid));
                                continue;
                            }
                            if let Some(raw_arg) = ctx.reactive.get_raw_object_arg(iid) {
                                steps.push(ClosedEvalStep::EnterVal { func, val: raw_arg });
                                continue;
                            }
                            if ctx.reactive.is_observed_decorator_call(iid)
                                && let [arg0] = args.as_slice()
                            {
                                steps.push(ClosedEvalStep::EnterVal { func, val: *arg0 });
                                continue;
                            }
                            match kind {
                                CallKind::New => {
                                    accum_stack.push(BTreeSet::new());
                                    steps.push(ClosedEvalStep::FinishCont {
                                        cont: ClosedEvalCont::NewCall,
                                    });
                                    steps.push(ClosedEvalStep::EnterVal { func, val: *callee });
                                }
                                CallKind::Super
                                | CallKind::SuperForwardAllArgs
                                | CallKind::SuperSpread => {
                                    let cidx = unique_inst_or_ctor_class(
                                        &ctx.harvest.ctor_owner,
                                        &ctx.harvest.method_owner,
                                        func.index(),
                                    )?;
                                    if !ctx.classes.get(cidx as usize)?.ctor_chain_well_behaved {
                                        return None;
                                    }
                                    accum_stack
                                        .last_mut()?
                                        .insert(ClosedProvItem::ClassInstSubtree(cidx));
                                }
                                CallKind::Direct
                                | CallKind::Dynamic
                                | CallKind::SuperArrow
                                | CallKind::Apply => {
                                    if !ctx.reactive.is_indirect_callback_call(iid)
                                        && let Some(callees) = ctx.call_closed_callees.get(&iid)
                                    {
                                        if callees.is_empty() {
                                            return None;
                                        }
                                        let at_root = accum_stack.len() == 1;
                                        let top = accum_stack.last_mut()?;
                                        for &cf in callees {
                                            if ctx
                                                .harvest
                                                .func_ret_nullish_only
                                                .get(cf.index())
                                                .copied()
                                                .unwrap_or(false)
                                            {
                                                if at_root {
                                                    hit_clean_nullish = true;
                                                }
                                                continue;
                                            }
                                            let rp = ctx.func_ret_prov.get(cf.index())?.as_ref()?;
                                            top.extend(rp.iter().copied());
                                            if top.len() > MAX_CLOSED_PROV {
                                                return None;
                                            }
                                        }
                                    } else if let Some(wsite) =
                                        ctx.reactive.wrapper_method_call(iid)
                                        && wsite.op == WrapperMethodOp::Get
                                    {
                                        accum_stack.push(BTreeSet::new());
                                        steps.push(ClosedEvalStep::FinishCont {
                                            cont: ClosedEvalCont::WrapperGet,
                                        });
                                        steps.push(ClosedEvalStep::EnterVal {
                                            func,
                                            val: wsite.recv,
                                        });
                                    } else {
                                        return None;
                                    }
                                }
                                _ => return None,
                            }
                        }
                        _ => return None,
                    },
                }
            }
        }
    }
    None
}
