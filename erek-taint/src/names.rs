//! Callee-name resolution through the global-load and module-import def chain —
//! the matcher that makes summaries and sinks work when the call graph says
//! `UnknownCallees` (corpus reality: ~97% of call sites load their callee via
//! `TryGetGlobal`, mutable across scripts, so the edge is never resolved — but
//! the NAME is static).
//!
//! A call `print(x)` lifts to `%f = TryGetGlobal("print"); call %f`.
//! The callee value's def chain statically carries the global's name, so
//! name-keyed summaries/sinks fire independently of call-graph resolution.
//! Qualified names are built through property loads: `console.log(x)` lifts to
//! `%g = TryGetGlobal("console"); %f = LoadProp(%g, "log"); call %f` →
//! candidate `"console.log"`.
//!
//! Candidates are returned most-qualified first. Bare property names
//! (`"log"` alone) are deliberately NOT emitted: a bare-method registry key
//! would collide across every object with a same-named method. Resolved-callee
//! [`erek_ir::FunctionData`] names are matched by the driver on top of these
//! candidates (directly-resolved internal functions).

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt;
use std::ops::Deref;
use std::rc::Rc;
use std::sync::Arc;

use erek_analysis::callgraph::{
    StaticDispatchView, resolve_static_named_method_on_class,
    resolve_static_virtual_method_on_class,
};
pub use erek_analysis::dataflow::call_base_value;
use erek_analysis::dataflow::{ParamBinding, StaticLexEnvIndex, param_binding};
use erek_analysis::module_link::{ModuleLinkTable, ModuleSlotRef};
use erek_ir::module::{ClassRole, ExportDecl};
use erek_ir::ty::{StaticTy, Ty};
use erek_ir::{
    CallKind, ClassId, ConstId, ConstView, Dialect, FieldId, FuncId, Inst, InstId, LexEnvKind,
    Modifiers, Module, Op, Sym, ValueDef, ValueId,
};

use crate::platform::{CallbackPayloadSlot, PlatformNameRules};

/// Per-root safety step cap on `resolve_iterative` and `resolve_namespace_classes`
/// so cyclic cross-module `StoreModuleVar` / `Phi` webs where `had_cycle`
/// suppresses memoization always terminate in bounded `O(1)` work (`#78`, `#84`, `#166`).
/// Soundness: hitting `MAX_RESOLVE_STEPS` marks `had_cycle = true` (and `hit_step_cap = true`
/// on namespace queries), avoiding poisoned memo entries and letting unresolved callees fall
/// through the classification ladder to conservative `NamedNativeKeep` / `UnknownKeep`.
const MAX_RESOLVE_STEPS: usize = 8_192;

/// Bounded step cap when resolving `DefineClass` `extends` / `new` constructor def chains (`#70`, `#166`).
/// Soundness: must-complete resolvers return `SiteResolution::Incomplete` on cap, falling back
/// to whole-record `ClassPropStores`.
const MAX_CLASS_HERITAGE_STEPS: usize = 64;

/// Bounded step cap when peeling an object value to a `CallKind::New | CallKind::NewSpread` site (`#70`, `#166`).
/// Soundness: returns `SiteResolution::Incomplete` on cap, falling back to whole-record `ClassPropStores`.
const MAX_NEW_RECEIVER_STEPS: usize = 64;

/// Bounded `LoadProp(recv, f)` field-chain depth when resolving `new` instance receivers (`#70`, `#166`).
/// Soundness: returns `PropStepAction::Fail` -> `SiteResolution::Incomplete` on cap.
const MAX_NEW_PROP_CHAIN_DEPTH: usize = 4;

/// Maximum per-property store fan-out chased during `LoadProp` receiver resolution (`#70`, `#166`).
/// Soundness: returns `SiteResolution::Incomplete` when exceeded, falling back to whole-record stores.
const MAX_PROP_CHAIN_STORES: usize = 32;

/// Bounded step cap when checking strict `this` / `super()` / lexical-`this` receivers (`#70`, `#166`).
/// Soundness: returns `false` on cap, refusing single-class narrowing in favor of record-wide stores.
const MAX_STRICT_SELF_STEPS: usize = 64;

type CalleeMemoMap = HashMap<(FuncId, ValueId), Rc<[String]>>;
type NsMemoMap = HashMap<(FuncId, ValueId), Rc<[ClassId]>>;
type RulesCacheKey = Option<(std::any::TypeId, u64)>;
type LexFuncSlotKey = (FuncId, u16, LexEnvKind);
type LexFuncSlotEntry = (FuncId, u32, ValueId);

#[derive(Clone, Debug)]
struct LexStoreIndex {
    static_lex_env: Arc<StaticLexEnvIndex>,
    by_env_slot: HashMap<(u32, u16, LexEnvKind), Vec<(FuncId, ValueId)>>,
    by_func_slot: HashMap<LexFuncSlotKey, Vec<LexFuncSlotEntry>>,
    enclosing_parents: Vec<Vec<FuncId>>,
    plain_env_pushes: Vec<(u8, bool)>,
    sendable_env_pushes: Vec<(u8, bool)>,
    has_unindexed_put: bool,
}

impl Default for LexStoreIndex {
    fn default() -> Self {
        Self {
            static_lex_env: Arc::new(StaticLexEnvIndex::empty()),
            by_env_slot: HashMap::new(),
            by_func_slot: HashMap::new(),
            enclosing_parents: Vec::new(),
            plain_env_pushes: Vec::new(),
            sendable_env_pushes: Vec::new(),
            has_unindexed_put: false,
        }
    }
}

struct LexStoreLookup {
    stores: Vec<(FuncId, ValueId)>,
    truncated: bool,
}

impl LexStoreIndex {
    #[inline]
    fn env_pushes(&self, fid: FuncId, kind: LexEnvKind) -> (u8, bool) {
        match kind {
            LexEnvKind::Plain => self
                .plain_env_pushes
                .get(fid.index())
                .copied()
                .unwrap_or((0, false)),
            LexEnvKind::Sendable => self
                .sendable_env_pushes
                .get(fid.index())
                .copied()
                .unwrap_or((0, false)),
            LexEnvKind::Patch => (0, false),
        }
    }

    fn lookup_stores(
        &self,
        func: FuncId,
        get_iid: InstId,
        level: u32,
        slot: u16,
        kind: LexEnvKind,
    ) -> LexStoreLookup {
        if self.by_func_slot.is_empty() {
            return LexStoreLookup {
                stores: Vec::new(),
                truncated: false,
            };
        }
        let mut out = Vec::new();
        let mut out_seen: HashSet<(FuncId, ValueId)> = HashSet::new();
        if kind == LexEnvKind::Patch {
            if let Some(entries) = self.by_func_slot.get(&(func, slot, kind)) {
                for &(fid, put_lvl, val) in entries {
                    if put_lvl == level {
                        push_unique_store(&mut out, &mut out_seen, (fid, val));
                    }
                }
            }
            return LexStoreLookup {
                stores: out,
                truncated: false,
            };
        }
        let env_ids = self.static_lex_env.env_ids_at(get_iid);
        for &eid in env_ids {
            if let Some(pairs) = self.by_env_slot.get(&(eid, slot, kind)) {
                for &pair in pairs {
                    push_unique_store(&mut out, &mut out_seen, pair);
                }
            }
        }
        if !out.is_empty() || (!env_ids.is_empty() && !self.has_unindexed_put) {
            return LexStoreLookup {
                stores: out,
                truncated: false,
            };
        }
        // Soundness of bounded 32-step / 4-push unindexed lexical-parent walk (#166):
        // sets `truncated = true` whenever a bound is hit so must-complete class/self
        // receiver resolvers fall back conservatively to `SiteResolution::Incomplete` / `false`.
        let mut truncated = false;
        let mut visited: HashSet<(FuncId, u32)> = HashSet::new();
        let mut queue: VecDeque<(FuncId, u32)> = VecDeque::new();
        queue.push_back((func, level));
        let mut steps = 0usize;
        while let Some((cur_fid, rem_level)) = queue.pop_front() {
            if !visited.insert((cur_fid, rem_level)) {
                continue;
            }
            steps += 1;
            if steps > 32 {
                truncated = true;
                continue;
            }
            if let Some(entries) = self.by_func_slot.get(&(cur_fid, slot, kind)) {
                for &(store_fid, put_lvl, val) in entries {
                    if put_lvl == rem_level {
                        push_unique_store(&mut out, &mut out_seen, (store_fid, val));
                    }
                }
            }
            let (max_pushes, entry_pushes) = self.env_pushes(cur_fid, kind);
            if max_pushes > 4 {
                truncated = true;
            }
            let min_c = u32::from(entry_pushes);
            let max_c = u32::from(max_pushes.min(4));
            if let Some(parents) = self.enclosing_parents.get(cur_fid.index()) {
                for &p in parents {
                    for c in min_c..=max_c {
                        if rem_level >= c {
                            queue.push_back((p, rem_level - c));
                        }
                    }
                }
            }
        }
        LexStoreLookup {
            stores: out,
            truncated,
        }
    }
}

#[inline]
fn push_unique_store(
    out: &mut Vec<(FuncId, ValueId)>,
    seen: &mut HashSet<(FuncId, ValueId)>,
    pair: (FuncId, ValueId),
) {
    if seen.insert(pair) {
        out.push(pair);
    }
}

#[inline]
fn push_unique_site(out: &mut Vec<InstId>, seen: &mut HashSet<InstId>, site: InstId) {
    if seen.insert(site) {
        out.push(site);
    }
}

#[inline]
fn resolve_caller_cid(
    module: &Module,
    links: Option<&ModuleLinkTable>,
    caller: FuncId,
) -> Option<ClassId> {
    links
        .and_then(|l| l.func_class(caller))
        .or_else(|| module.func(caller).map(|f| f.class_id))
}

/// Allocation-free slice view over resolved internal ES module namespace [`ClassId`]s.
pub(crate) enum NsClasses {
    Empty,
    Shared(Rc<[ClassId]>),
    Owned(Vec<ClassId>),
}

impl Deref for NsClasses {
    type Target = [ClassId];

    #[inline]
    fn deref(&self) -> &[ClassId] {
        match self {
            Self::Empty => &[],
            Self::Shared(rc) => rc,
            Self::Owned(v) => v,
        }
    }
}

/// Pre-indexed JS-class-site (`DefineClass` / `DefineSendableClass`) and record-level
/// `(ClassId, prop_name)` -> `(method FuncId, stored ValueId)` property-store tables,
/// cross-record inheritance compatibility sets, and shared single-threaded `(FuncId, ValueId)`
/// callee-name and namespace-class memoization tables (`#70`, `#78`, `#84`, `#98`).
pub struct ClassPropStores {
    by_class_prop: HashMap<(ClassId, Sym), Vec<(FuncId, ValueId)>>,
    by_site_prop: HashMap<(InstId, Sym), Vec<(FuncId, ValueId)>>,
    by_external_prop: HashMap<(ClassId, Sym), Vec<(FuncId, ValueId)>>,
    stored_prop_syms: HashSet<Sym>,
    site_owner_cid: HashMap<InstId, ClassId>,
    func_class_sites: Vec<Vec<InstId>>,
    is_direct_class_member: Vec<bool>,
    compatible_sites: HashMap<InstId, Vec<InstId>>,
    func_store_sites: Vec<Vec<InstId>>,
    lex_stores: LexStoreIndex,
    callee_memo: RefCell<CalleeMemoMap>,
    callee_memo_by_func: RefCell<HashMap<FuncId, Vec<ValueId>>>,
    callee_memo_rules_id: Cell<Option<RulesCacheKey>>,
    initializing_param_sdk: Cell<bool>,
    init_param_sdk_scratch: RefCell<HashMap<(FuncId, ValueId), Vec<String>>>,
    param_sdk_receivers: RefCell<Option<CalleeMemoMap>>,
    ns_memo: RefCell<NsMemoMap>,
    empty_strings: Rc<[String]>,
    empty_classes: Rc<[ClassId]>,
}

impl Default for ClassPropStores {
    fn default() -> Self {
        Self {
            by_class_prop: HashMap::new(),
            by_site_prop: HashMap::new(),
            by_external_prop: HashMap::new(),
            stored_prop_syms: HashSet::new(),
            site_owner_cid: HashMap::new(),
            func_class_sites: Vec::new(),
            is_direct_class_member: Vec::new(),
            compatible_sites: HashMap::new(),
            func_store_sites: Vec::new(),
            lex_stores: LexStoreIndex::default(),
            callee_memo: RefCell::new(HashMap::new()),
            callee_memo_by_func: RefCell::new(HashMap::new()),
            callee_memo_rules_id: Cell::new(None),
            initializing_param_sdk: Cell::new(false),
            init_param_sdk_scratch: RefCell::new(HashMap::new()),
            param_sdk_receivers: RefCell::new(None),
            ns_memo: RefCell::new(HashMap::new()),
            empty_strings: Rc::from(&[][..]),
            empty_classes: Rc::from(&[][..]),
        }
    }
}

impl Clone for ClassPropStores {
    fn clone(&self) -> Self {
        Self {
            by_class_prop: self.by_class_prop.clone(),
            by_site_prop: self.by_site_prop.clone(),
            by_external_prop: self.by_external_prop.clone(),
            stored_prop_syms: self.stored_prop_syms.clone(),
            site_owner_cid: self.site_owner_cid.clone(),
            func_class_sites: self.func_class_sites.clone(),
            is_direct_class_member: self.is_direct_class_member.clone(),
            compatible_sites: self.compatible_sites.clone(),
            func_store_sites: self.func_store_sites.clone(),
            lex_stores: self.lex_stores.clone(),
            callee_memo: RefCell::new(self.callee_memo.borrow().clone()),
            callee_memo_by_func: RefCell::new(self.callee_memo_by_func.borrow().clone()),
            callee_memo_rules_id: Cell::new(self.callee_memo_rules_id.get()),
            initializing_param_sdk: Cell::new(self.initializing_param_sdk.get()),
            init_param_sdk_scratch: RefCell::new(self.init_param_sdk_scratch.borrow().clone()),
            param_sdk_receivers: RefCell::new(self.param_sdk_receivers.borrow().clone()),
            ns_memo: RefCell::new(self.ns_memo.borrow().clone()),
            empty_strings: Rc::clone(&self.empty_strings),
            empty_classes: Rc::clone(&self.empty_classes),
        }
    }
}

impl fmt::Debug for ClassPropStores {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClassPropStores")
            .field("class_props", &self.by_class_prop.len())
            .field("site_props", &self.by_site_prop.len())
            .field("external_props", &self.by_external_prop.len())
            .field("stored_prop_syms", &self.stored_prop_syms.len())
            .field("class_sites", &self.compatible_sites.len())
            .field("callee_memo_len", &self.callee_memo.borrow().len())
            .field(
                "param_sdk_receivers_len",
                &self.param_sdk_receivers.borrow().as_ref().map(HashMap::len),
            )
            .field("ns_memo_len", &self.ns_memo.borrow().len())
            .finish()
    }
}

impl ClassPropStores {
    /// Build the JS-class-site and `(ClassId, prop_name)` property-store index over `module`.
    #[must_use]
    pub fn build(module: &Module) -> Self {
        Self::build_with_links(module, &ModuleLinkTable::build(module))
    }

    /// Build the JS-class-site, cross-record `extends` inheritance, and `(ClassId, prop_name)`
    /// property-store index over `module` reusing a prebuilt [`ModuleLinkTable`] (`#70`).
    #[must_use]
    pub fn build_with_links(module: &Module, links: &ModuleLinkTable) -> Self {
        Self::build_with_links_and_lex_env(module, links, None)
    }

    /// Build the JS-class-site, cross-record `extends` inheritance, and `(ClassId, prop_name)`
    /// property-store index over `module` reusing a prebuilt [`ModuleLinkTable`] and an
    /// optional shared [`StaticLexEnvIndex`] (`#70`).
    #[must_use]
    pub fn build_with_links_and_lex_env(
        module: &Module,
        links: &ModuleLinkTable,
        static_lex_env: Option<Arc<StaticLexEnvIndex>>,
    ) -> Self {
        let n_funcs = module.functions.len();
        let mut class_sites_ordered: Vec<(InstId, FuncId, FuncId, Option<ValueId>, ConstId)> =
            Vec::new();
        let mut put_lex_sites: Vec<(FuncId, InstId, u16, u16, LexEnvKind, ValueId)> = Vec::new();
        let mut plain_env_pushes: Vec<(u8, bool)> = vec![(0, false); n_funcs];
        let mut sendable_env_pushes: Vec<(u8, bool)> = vec![(0, false); n_funcs];

        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            let mut plain_cnt = 0u8;
            let mut send_cnt = 0u8;
            let mut entry_plain = false;
            let mut entry_send = false;
            let mut saw_plain_barrier = false;
            let mut saw_send_barrier = false;
            for (bi, &bid) in fd.blocks.iter().enumerate() {
                let Some(bb) = module.block(bid) else {
                    continue;
                };
                let is_entry = bi == 0;
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                            class_sites_ordered.push((
                                iid,
                                fid,
                                cls.ctor,
                                cls.heritage,
                                cls.members,
                            ));
                            saw_plain_barrier = true;
                            saw_send_barrier = true;
                        }
                        Op::NewLexEnv { kind, .. } => match kind {
                            LexEnvKind::Plain => {
                                plain_cnt = plain_cnt.saturating_add(1);
                                if is_entry && !saw_plain_barrier {
                                    entry_plain = true;
                                }
                            }
                            LexEnvKind::Sendable => {
                                send_cnt = send_cnt.saturating_add(1);
                                if is_entry && !saw_send_barrier {
                                    entry_send = true;
                                }
                            }
                            LexEnvKind::Patch => {}
                        },
                        Op::NewLexEnvWithName { .. } => {
                            plain_cnt = plain_cnt.saturating_add(1);
                            if is_entry && !saw_plain_barrier {
                                entry_plain = true;
                            }
                        }
                        Op::PopLexEnv
                        | Op::DefineFunc { .. }
                        | Op::AllocClosure { .. }
                        | Op::CreateGenerator { .. }
                        | Op::CreateAsyncGenerator { .. } => {
                            saw_plain_barrier = true;
                            saw_send_barrier = true;
                        }
                        Op::GetLexVar { kind, .. } => match kind {
                            LexEnvKind::Plain => saw_plain_barrier = true,
                            LexEnvKind::Sendable => saw_send_barrier = true,
                            LexEnvKind::Patch => {}
                        },
                        Op::PutLexVar {
                            level,
                            slot,
                            value,
                            kind,
                            ..
                        } => {
                            put_lex_sites.push((fid, iid, *level, *slot, *kind, *value));
                        }
                        _ => {}
                    }
                }
            }
            plain_env_pushes[fi] = (plain_cnt, entry_plain);
            sendable_env_pushes[fi] = (send_cnt, entry_send);
        }

        let mut by_class_prop: HashMap<(ClassId, Sym), Vec<(FuncId, ValueId)>> = HashMap::new();
        let mut stored_prop_syms: HashSet<Sym> = HashSet::new();
        let mut seen_class_prop: HashSet<(ClassId, Sym, FuncId, ValueId)> = HashSet::new();

        if class_sites_ordered.is_empty() {
            let mut visited_funcs = vec![false; n_funcs];
            let mut record_only_func = |mfid: FuncId, cid: ClassId, fd: &erek_ir::FunctionData| {
                for &b in &fd.blocks {
                    let Some(bb) = module.block(b) else { continue };
                    for &iid in &bb.insts {
                        let Some(inst) = module.inst(iid) else {
                            continue;
                        };
                        if let Op::StoreProp { name, value, .. }
                        | Op::StoreOwnPropName { name, value, .. } = &inst.op
                        {
                            stored_prop_syms.insert(*name);
                            if seen_class_prop.insert((cid, *name, mfid, *value)) {
                                by_class_prop
                                    .entry((cid, *name))
                                    .or_default()
                                    .push((mfid, *value));
                            }
                        }
                    }
                }
            };
            for (ci, cls) in module.classes.iter().enumerate() {
                let cid = ClassId::new(ci as u32);
                for &mfid in &cls.methods {
                    if let Some(slot) = visited_funcs.get_mut(mfid.index()) {
                        *slot = true;
                    }
                    if let Some(fd) = module.func(mfid) {
                        record_only_func(mfid, cid, fd);
                    }
                }
            }
            for (fi, fd) in module.functions.iter().enumerate() {
                if visited_funcs[fi] {
                    continue;
                }
                let mfid = FuncId::new(fi as u32);
                let cid = links.func_class(mfid).unwrap_or(fd.class_id);
                record_only_func(mfid, cid, fd);
            }
            return Self {
                by_class_prop,
                stored_prop_syms,
                ..Self::default()
            };
        }

        let mut enclosing_parents: Vec<Vec<FuncId>> = vec![Vec::new(); n_funcs];
        let mut func_direct_children: Vec<Vec<FuncId>> = vec![Vec::new(); n_funcs];
        let mut seen_parent_edges: HashSet<(FuncId, FuncId)> = HashSet::new();
        let mut seen_child_edges: HashSet<(FuncId, FuncId)> = HashSet::new();
        let mut add_parent_edge = |parents: &mut [Vec<FuncId>], parent: FuncId, child: FuncId| {
            if parent != child
                && let Some(pvec) = parents.get_mut(child.index())
                && seen_parent_edges.insert((child, parent))
            {
                pvec.push(parent);
            }
        };
        let mut add_child_edge = |children: &mut [Vec<FuncId>], parent: FuncId, child: FuncId| {
            if child.index() < n_funcs
                && parent != child
                && let Some(cvec) = children.get_mut(parent.index())
                && seen_child_edges.insert((parent, child))
            {
                cvec.push(child);
            }
        };

        for (fi, fd) in module.functions.iter().enumerate() {
            let enc_fid = FuncId::new(fi as u32);
            for &bid in &fd.blocks {
                let Some(bb) = module.block(bid) else {
                    continue;
                };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    let mut nested = Vec::new();
                    match &inst.op {
                        Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                            add_parent_edge(&mut enclosing_parents, enc_fid, cls.ctor);
                            let mut mfuncs = Vec::new();
                            collect_const_funcs(module, cls.members, &mut mfuncs);
                            for mfid in mfuncs {
                                add_parent_edge(&mut enclosing_parents, enc_fid, mfid);
                            }
                            continue;
                        }
                        Op::DefineFunc { body, .. } => nested.push(*body),
                        Op::AllocClosure { func }
                        | Op::CreateGenerator { func }
                        | Op::CreateAsyncGenerator { func }
                        | Op::DefineMethod { func, .. } => {
                            peel_value_to_funcs(module, *func, &mut nested);
                        }
                        Op::DefineGetterSetterByValue { getter, setter, .. } => {
                            peel_value_to_funcs(module, *getter, &mut nested);
                            peel_value_to_funcs(module, *setter, &mut nested);
                        }
                        Op::LoadConst(cid)
                        | Op::AllocObject { shape: cid }
                        | Op::AllocArray { shape: Some(cid) } => {
                            collect_const_funcs(module, *cid, &mut nested);
                        }
                        _ => {}
                    }
                    inst.op.for_each_operand(|op_vid| {
                        if let Some(ValueDef::Const(cid)) = module.value(op_vid).map(|v| v.def) {
                            collect_const_funcs(module, cid, &mut nested);
                        }
                    });
                    for cfid in nested {
                        add_parent_edge(&mut enclosing_parents, enc_fid, cfid);
                        add_child_edge(&mut func_direct_children, enc_fid, cfid);
                    }
                }
            }
        }
        drop(seen_parent_edges);
        drop(seen_child_edges);

        let mut lex_stores = LexStoreIndex {
            enclosing_parents,
            plain_env_pushes,
            sendable_env_pushes,
            ..LexStoreIndex::default()
        };
        if !put_lex_sites.is_empty() {
            lex_stores.static_lex_env =
                static_lex_env.unwrap_or_else(|| Arc::new(StaticLexEnvIndex::build(module, links)));
            let mut seen_func_lex: HashSet<(FuncId, u16, LexEnvKind, u32, ValueId)> =
                HashSet::new();
            let mut seen_env_lex: HashSet<(u32, u16, LexEnvKind, FuncId, ValueId)> = HashSet::new();
            for (fid, put_iid, level, slot, kind, val) in put_lex_sites {
                let put_lvl = u32::from(level);
                if seen_func_lex.insert((fid, slot, kind, put_lvl, val)) {
                    lex_stores
                        .by_func_slot
                        .entry((fid, slot, kind))
                        .or_default()
                        .push((fid, put_lvl, val));
                }
                if kind != LexEnvKind::Patch {
                    let eids = lex_stores.static_lex_env.env_ids_at(put_iid);
                    if eids.is_empty() {
                        lex_stores.has_unindexed_put = true;
                    } else {
                        for &eid in eids {
                            if seen_env_lex.insert((eid, slot, kind, fid, val)) {
                                lex_stores
                                    .by_env_slot
                                    .entry((eid, slot, kind))
                                    .or_default()
                                    .push((fid, val));
                            }
                        }
                    }
                }
            }
        }

        let mut site_owner_cid: HashMap<InstId, ClassId> =
            HashMap::with_capacity(class_sites_ordered.len());
        for &(cls_site, enc_fid, ..) in &class_sites_ordered {
            if let Some(cid) = resolve_caller_cid(module, Some(links), enc_fid) {
                site_owner_cid.insert(cls_site, cid);
            }
        }

        // 1. Discover direct member functions of each `DefineClass` / `DefineSendableClass` site
        // (ctor, literal-buffer `MethodRef`s, and enclosing prototype/static overflow attachments),
        // then propagate `func_class_sites` to nested child closures stopping at inner class members.
        let mut func_class_sites: Vec<Vec<InstId>> = vec![Vec::new(); n_funcs];
        let mut seen_func_class_sites: HashSet<(FuncId, InstId)> = HashSet::new();
        let mut is_direct_class_member = vec![false; n_funcs];
        let mut work_queue: VecDeque<FuncId> = VecDeque::new();
        let mut mark_direct_member =
            |mfid: FuncId,
             cls_site: InstId,
             fcs: &mut [Vec<InstId>],
             direct: &mut [bool],
             q: &mut VecDeque<FuncId>| {
                if let Some(sites) = fcs.get_mut(mfid.index()) {
                    direct[mfid.index()] = true;
                    if seen_func_class_sites.insert((mfid, cls_site)) {
                        sites.push(cls_site);
                        q.push_back(mfid);
                    }
                }
            };

        let mut enclosing_funcs_with_classes: BTreeSet<FuncId> = BTreeSet::new();
        for &(cls_site, enc_fid, ctor_fid, _, members_cid) in &class_sites_ordered {
            enclosing_funcs_with_classes.insert(enc_fid);
            mark_direct_member(
                ctor_fid,
                cls_site,
                &mut func_class_sites,
                &mut is_direct_class_member,
                &mut work_queue,
            );
            let mut mfuncs = Vec::new();
            collect_const_funcs(module, members_cid, &mut mfuncs);
            for mfid in mfuncs {
                mark_direct_member(
                    mfid,
                    cls_site,
                    &mut func_class_sites,
                    &mut is_direct_class_member,
                    &mut work_queue,
                );
            }
        }

        for enc_fid in enclosing_funcs_with_classes {
            let Some(fd) = module.func(enc_fid) else {
                continue;
            };
            for &bid in &fd.blocks {
                let Some(bb) = module.block(bid) else {
                    continue;
                };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    let (target_obj, val_a, val_b) = match &inst.op {
                        Op::StoreProp { object, value, .. }
                        | Op::StoreOwnPropName { object, value, .. }
                        | Op::DefineMethod {
                            object,
                            func: value,
                            ..
                        } => (*object, Some(*value), None),
                        Op::DefineGetterSetterByValue {
                            obj,
                            getter,
                            setter,
                            ..
                        } => (*obj, Some(*getter), Some(*setter)),
                        _ => continue,
                    };
                    let mut owner_sites = resolve_proto_object_sites(
                        module,
                        Some(links),
                        &lex_stores,
                        None,
                        enc_fid,
                        target_obj,
                    );
                    if owner_sites.is_empty() {
                        owner_sites = resolve_value_to_class_sites(
                            module,
                            Some(links),
                            &lex_stores,
                            None,
                            enc_fid,
                            target_obj,
                            MAX_CLASS_HERITAGE_STEPS,
                        );
                    }
                    if owner_sites.is_empty() {
                        continue;
                    }
                    let mut attached_funcs = Vec::new();
                    if let Some(va) = val_a {
                        peel_value_to_funcs(module, va, &mut attached_funcs);
                    }
                    if let Some(vb) = val_b {
                        peel_value_to_funcs(module, vb, &mut attached_funcs);
                    }
                    for mfid in attached_funcs {
                        for &cs in &owner_sites {
                            mark_direct_member(
                                mfid,
                                cs,
                                &mut func_class_sites,
                                &mut is_direct_class_member,
                                &mut work_queue,
                            );
                        }
                    }
                }
            }
        }

        while let Some(enc_fid) = work_queue.pop_front() {
            let inherited = func_class_sites
                .get(enc_fid.index())
                .cloned()
                .unwrap_or_default();
            if inherited.is_empty() {
                continue;
            }
            let children = func_direct_children
                .get(enc_fid.index())
                .cloned()
                .unwrap_or_default();
            for cfid in children {
                if cfid.index() >= n_funcs || is_direct_class_member[cfid.index()] {
                    continue;
                }
                let dst = &mut func_class_sites[cfid.index()];
                let mut added = false;
                for &s in &inherited {
                    if seen_func_class_sites.insert((cfid, s)) {
                        dst.push(s);
                        added = true;
                    }
                }
                if added {
                    work_queue.push_back(cfid);
                }
            }
        }
        drop(seen_func_class_sites);
        for sites in &mut func_class_sites {
            if sites.len() > 1 {
                sites.sort_unstable();
                sites.dedup();
            }
        }

        // 2. Resolve `extends` inheritance across same-record and cross-record ES modules,
        // then precompute `[cls_site] + ancestors(closest first) + descendants(InstId order)`.
        let mut direct_supers: HashMap<InstId, Vec<InstId>> = HashMap::new();
        let mut direct_subs: HashMap<InstId, Vec<InstId>> = HashMap::new();
        let mut seen_super_edges: HashSet<(InstId, InstId)> = HashSet::new();
        for &(cls_site, enc_fid, _, heritage, _) in &class_sites_ordered {
            let Some(h_val) = heritage else {
                continue;
            };
            let supers = resolve_value_to_class_sites(
                module,
                Some(links),
                &lex_stores,
                None,
                enc_fid,
                h_val,
                MAX_CLASS_HERITAGE_STEPS,
            );
            for sup in supers {
                if sup != cls_site && seen_super_edges.insert((cls_site, sup)) {
                    direct_supers.entry(cls_site).or_default().push(sup);
                    direct_subs.entry(sup).or_default().push(cls_site);
                }
            }
        }
        drop(seen_super_edges);

        let mut compatible_sites: HashMap<InstId, Vec<InstId>> =
            HashMap::with_capacity(class_sites_ordered.len());
        for &(cls_site, ..) in &class_sites_ordered {
            let mut compat = vec![cls_site];
            let mut seen_compat: HashSet<InstId> = HashSet::from([cls_site]);

            let mut anc_queue: VecDeque<InstId> = VecDeque::new();
            if let Some(sups) = direct_supers.get(&cls_site) {
                for &sup in sups {
                    if seen_compat.insert(sup) {
                        anc_queue.push_back(sup);
                    }
                }
            }
            while let Some(anc) = anc_queue.pop_front() {
                compat.push(anc);
                if let Some(sups) = direct_supers.get(&anc) {
                    for &sup in sups {
                        if seen_compat.insert(sup) {
                            anc_queue.push_back(sup);
                        }
                    }
                }
            }

            let mut desc_sorted: BTreeSet<InstId> = BTreeSet::new();
            let mut desc_visited: HashSet<InstId> = HashSet::from([cls_site]);
            let mut desc_stack: Vec<InstId> =
                direct_subs.get(&cls_site).cloned().unwrap_or_default();
            while let Some(sub) = desc_stack.pop() {
                if !desc_visited.insert(sub) {
                    continue;
                }
                if !seen_compat.contains(&sub) {
                    desc_sorted.insert(sub);
                }
                if let Some(children) = direct_subs.get(&sub) {
                    for &ch in children {
                        desc_stack.push(ch);
                    }
                }
            }
            compat.extend(desc_sorted);
            compatible_sites.insert(cls_site, compat);
        }

        // 3. Attribute `StoreProp` / `StoreOwnPropName` stores to `by_site_prop`,
        // `by_external_prop`, `stored_prop_syms`, and record-wide `by_class_prop`.
        let mut by_site_prop: HashMap<(InstId, Sym), Vec<(FuncId, ValueId)>> = HashMap::new();
        let mut by_external_prop: HashMap<(ClassId, Sym), Vec<(FuncId, ValueId)>> = HashMap::new();
        let mut seen_site_prop: HashSet<(InstId, Sym, FuncId, ValueId)> = HashSet::new();
        let mut seen_external_prop: HashSet<(ClassId, Sym, FuncId, ValueId)> = HashSet::new();
        let mut func_store_sites: Vec<Vec<InstId>> = func_class_sites.clone();
        let mut seen_func_store_site: HashSet<(FuncId, InstId)> = HashSet::new();
        for (fi, sites) in func_store_sites.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            for &s in sites {
                seen_func_store_site.insert((fid, s));
            }
        }
        let mut visited_funcs = vec![false; n_funcs];

        let mut index_func_stores = |mfid: FuncId, cid: ClassId| {
            let Some(fd) = module.func(mfid) else {
                return;
            };
            let enclosing_sites = func_class_sites
                .get(mfid.index())
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    if let Op::StoreProp {
                        object,
                        name,
                        value,
                    }
                    | Op::StoreOwnPropName {
                        object,
                        name,
                        value,
                        ..
                    } = &inst.op
                    {
                        stored_prop_syms.insert(*name);
                        if seen_class_prop.insert((cid, *name, mfid, *value)) {
                            by_class_prop
                                .entry((cid, *name))
                                .or_default()
                                .push((mfid, *value));
                        }
                        if let SiteResolution::Complete(sites) = resolve_new_instance_sites_complete(
                            module,
                            Some(links),
                            &lex_stores,
                            None,
                            mfid,
                            *object,
                        ) && !sites.is_empty()
                        {
                            for s in sites {
                                if seen_site_prop.insert((s, *name, mfid, *value)) {
                                    by_site_prop
                                        .entry((s, *name))
                                        .or_default()
                                        .push((mfid, *value));
                                }
                                if seen_func_store_site.insert((mfid, s))
                                    && let Some(ss) = func_store_sites.get_mut(mfid.index())
                                {
                                    ss.push(s);
                                }
                            }
                        } else if let SiteResolution::Complete(sites) =
                            resolve_class_or_proto_sites_complete(
                                module,
                                Some(links),
                                &lex_stores,
                                None,
                                mfid,
                                *object,
                                true,
                            )
                            && !sites.is_empty()
                        {
                            for s in sites {
                                if seen_site_prop.insert((s, *name, mfid, *value)) {
                                    by_site_prop
                                        .entry((s, *name))
                                        .or_default()
                                        .push((mfid, *value));
                                }
                                if seen_func_store_site.insert((mfid, s))
                                    && let Some(ss) = func_store_sites.get_mut(mfid.index())
                                {
                                    ss.push(s);
                                }
                            }
                        } else if !enclosing_sites.is_empty()
                            && is_strict_class_self_receiver(
                                module,
                                &lex_stores,
                                &is_direct_class_member,
                                &func_class_sites,
                                enclosing_sites,
                                mfid,
                                *object,
                            )
                        {
                            for &s in enclosing_sites {
                                if seen_site_prop.insert((s, *name, mfid, *value)) {
                                    by_site_prop
                                        .entry((s, *name))
                                        .or_default()
                                        .push((mfid, *value));
                                }
                            }
                        } else if !is_fresh_plain_object(module, *object)
                            && seen_external_prop.insert((cid, *name, mfid, *value))
                        {
                            by_external_prop
                                .entry((cid, *name))
                                .or_default()
                                .push((mfid, *value));
                        }
                    }
                }
            }
        };

        for (ci, cls) in module.classes.iter().enumerate() {
            let cid = ClassId::new(ci as u32);
            for &mfid in &cls.methods {
                if let Some(slot) = visited_funcs.get_mut(mfid.index()) {
                    *slot = true;
                }
                index_func_stores(mfid, cid);
            }
        }
        for (fi, fd) in module.functions.iter().enumerate() {
            if visited_funcs[fi] {
                continue;
            }
            let mfid = FuncId::new(fi as u32);
            let cid = links.func_class(mfid).unwrap_or(fd.class_id);
            index_func_stores(mfid, cid);
        }

        Self {
            by_class_prop,
            by_site_prop,
            by_external_prop,
            stored_prop_syms,
            site_owner_cid,
            func_class_sites,
            is_direct_class_member,
            compatible_sites,
            func_store_sites,
            lex_stores,
            ..Self::default()
        }
    }

    /// Borrow all `(method_func, stored_value)` pairs stored to `(cid, prop_name)`.
    #[must_use]
    pub fn get(&self, cid: ClassId, prop_name: Sym) -> &[(FuncId, ValueId)] {
        self.by_class_prop
            .get(&(cid, prop_name))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Return all deduplicated `(store_func, stored_value)` pairs relevant to reading
    /// `object.prop_name` inside `caller`, scoping lookups by `DefineClass` instance/enclosing
    /// site and cross-record `extends` compatibility while keeping sibling classes disjoint (`#70`).
    #[must_use]
    pub fn stores_for_load<'a>(
        &'a self,
        module: &Module,
        links: Option<&ModuleLinkTable>,
        caller: FuncId,
        object: ValueId,
        prop_name: Sym,
    ) -> Cow<'a, [(FuncId, ValueId)]> {
        if !self.stored_prop_syms.contains(&prop_name) {
            return Cow::Borrowed(&[]);
        }
        let caller_cid = resolve_caller_cid(module, links, caller);
        if !self.compatible_sites.is_empty() {
            if let SiteResolution::Complete(sites) = resolve_new_instance_sites_complete(
                module,
                links,
                &self.lex_stores,
                Some(self),
                caller,
                object,
            ) && !sites.is_empty()
            {
                return self.collect_site_and_external_stores(caller_cid, &sites, prop_name);
            }

            if let SiteResolution::Complete(sites) = resolve_class_or_proto_sites_complete(
                module,
                links,
                &self.lex_stores,
                Some(self),
                caller,
                object,
                true,
            ) && !sites.is_empty()
            {
                return self.collect_site_and_external_stores(caller_cid, &sites, prop_name);
            }

            let caller_sites = self.func_class_sites_of(caller);
            if !caller_sites.is_empty()
                && is_strict_class_self_receiver(
                    module,
                    &self.lex_stores,
                    &self.is_direct_class_member,
                    &self.func_class_sites,
                    caller_sites,
                    caller,
                    object,
                )
            {
                return self.collect_self_and_external_stores(caller_cid, caller_sites, prop_name);
            }
        }

        let Some(cid) = caller_cid else {
            return Cow::Borrowed(&[]);
        };
        Cow::Borrowed(self.get(cid, prop_name))
    }

    /// Return `true` iff [`Self::stores_for_load`] would yield at least one property store
    /// for `object.prop_name` inside `caller` (`#70`).
    #[must_use]
    pub fn has_stores_for_load(
        &self,
        module: &Module,
        links: Option<&ModuleLinkTable>,
        caller: FuncId,
        object: ValueId,
        prop_name: Sym,
    ) -> bool {
        if !self.stored_prop_syms.contains(&prop_name) {
            return false;
        }
        let caller_cid = resolve_caller_cid(module, links, caller);
        if !self.compatible_sites.is_empty() {
            if let SiteResolution::Complete(sites) = resolve_new_instance_sites_complete(
                module,
                links,
                &self.lex_stores,
                Some(self),
                caller,
                object,
            ) && !sites.is_empty()
            {
                return self.has_site_and_external_stores(caller_cid, &sites, prop_name);
            }

            if let SiteResolution::Complete(sites) = resolve_class_or_proto_sites_complete(
                module,
                links,
                &self.lex_stores,
                Some(self),
                caller,
                object,
                true,
            ) && !sites.is_empty()
            {
                return self.has_site_and_external_stores(caller_cid, &sites, prop_name);
            }

            let caller_sites = self.func_class_sites_of(caller);
            if !caller_sites.is_empty()
                && is_strict_class_self_receiver(
                    module,
                    &self.lex_stores,
                    &self.is_direct_class_member,
                    &self.func_class_sites,
                    caller_sites,
                    caller,
                    object,
                )
            {
                return self.has_self_and_external_stores(caller_cid, caller_sites, prop_name);
            }
        }

        caller_cid.is_some_and(|cid| !self.get(cid, prop_name).is_empty())
    }

    fn collect_site_and_external_stores<'a>(
        &'a self,
        caller_cid: Option<ClassId>,
        sites: &[InstId],
        prop_name: Sym,
    ) -> Cow<'a, [(FuncId, ValueId)]> {
        let mut acc = StoreSliceAcc::default();
        for &r in sites {
            for &s in self.compatible_sites_of(r) {
                if let Some(slice) = self.by_site_prop.get(&(s, prop_name)) {
                    acc.push_slice(slice.as_slice());
                }
            }
        }
        let mut seen_cids: Vec<ClassId> = Vec::new();
        if let Some(ccid) = caller_cid {
            seen_cids.push(ccid);
            if let Some(ext) = self.by_external_prop.get(&(ccid, prop_name)) {
                acc.push_slice(ext.as_slice());
            }
        }
        for &s in sites {
            if let Some(&scid) = self.site_owner_cid.get(&s)
                && !seen_cids.contains(&scid)
            {
                seen_cids.push(scid);
                if let Some(ext) = self.by_external_prop.get(&(scid, prop_name)) {
                    acc.push_slice(ext.as_slice());
                }
            }
        }
        acc.finish()
    }

    fn collect_self_and_external_stores<'a>(
        &'a self,
        caller_cid: Option<ClassId>,
        caller_sites: &[InstId],
        prop_name: Sym,
    ) -> Cow<'a, [(FuncId, ValueId)]> {
        let mut acc = StoreSliceAcc::default();
        for &cs in caller_sites {
            for &s in self.compatible_sites_of(cs) {
                if let Some(slice) = self.by_site_prop.get(&(s, prop_name)) {
                    acc.push_slice(slice.as_slice());
                }
            }
        }
        if let Some(ccid) = caller_cid
            && let Some(ext) = self.by_external_prop.get(&(ccid, prop_name))
        {
            acc.push_slice(ext.as_slice());
        }
        acc.finish()
    }

    fn has_site_and_external_stores(
        &self,
        caller_cid: Option<ClassId>,
        sites: &[InstId],
        prop_name: Sym,
    ) -> bool {
        if sites.iter().any(|&r| {
            self.compatible_sites_of(r).iter().any(|&s| {
                self.by_site_prop
                    .get(&(s, prop_name))
                    .is_some_and(|v| !v.is_empty())
            })
        }) {
            return true;
        }
        if caller_cid.is_some_and(|ccid| {
            self.by_external_prop
                .get(&(ccid, prop_name))
                .is_some_and(|v| !v.is_empty())
        }) {
            return true;
        }
        sites.iter().any(|s| {
            self.site_owner_cid.get(s).is_some_and(|&scid| {
                Some(scid) != caller_cid
                    && self
                        .by_external_prop
                        .get(&(scid, prop_name))
                        .is_some_and(|v| !v.is_empty())
            })
        })
    }

    fn has_self_and_external_stores(
        &self,
        caller_cid: Option<ClassId>,
        caller_sites: &[InstId],
        prop_name: Sym,
    ) -> bool {
        caller_sites.iter().any(|&cs| {
            self.compatible_sites_of(cs).iter().any(|&s| {
                self.by_site_prop
                    .get(&(s, prop_name))
                    .is_some_and(|v| !v.is_empty())
            })
        }) || caller_cid.is_some_and(|ccid| {
            self.by_external_prop
                .get(&(ccid, prop_name))
                .is_some_and(|v| !v.is_empty())
        })
    }

    #[inline]
    fn compatible_sites_of(&self, site: InstId) -> &[InstId] {
        self.compatible_sites
            .get(&site)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    #[inline]
    fn func_class_sites_of(&self, fid: FuncId) -> &[InstId] {
        self.func_class_sites
            .get(fid.index())
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    #[inline]
    fn func_store_sites_of(&self, fid: FuncId) -> &[InstId] {
        self.func_store_sites
            .get(fid.index())
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    #[inline]
    fn sync_rules_memo(&self, rules_id: RulesCacheKey) {
        if self.callee_memo_rules_id.get() != Some(rules_id) {
            self.callee_memo.borrow_mut().clear();
            self.callee_memo_by_func.borrow_mut().clear();
            self.init_param_sdk_scratch.borrow_mut().clear();
            *self.param_sdk_receivers.borrow_mut() = None;
            self.callee_memo_rules_id.set(Some(rules_id));
        }
    }

    fn invalidate_func_callee_memo(&self, fid: FuncId) {
        if let Some(vals) = self.callee_memo_by_func.borrow_mut().remove(&fid) {
            let mut memo = self.callee_memo.borrow_mut();
            for v in vals {
                memo.remove(&(fid, v));
            }
        }
    }
}

fn peel_value_to_funcs(module: &Module, root_val: ValueId, out: &mut Vec<FuncId>) {
    let n_funcs = module.functions.len();
    let mut seen_out: Option<erek_ir::collections::HybridBitSet> = None;
    let mut push_fid = |dst: &mut Vec<FuncId>, fid: FuncId| {
        if fid.index() >= n_funcs {
            return;
        }
        if dst.len() <= 8 {
            if !dst.contains(&fid) {
                dst.push(fid);
            }
        } else {
            let set = seen_out.get_or_insert_with(|| {
                let mut s = erek_ir::collections::HybridBitSet::new();
                for &existing in dst.iter() {
                    s.insert(existing.raw());
                }
                s
            });
            if set.insert(fid.raw()) {
                dst.push(fid);
            }
        }
    };
    let mut visited_phis = erek_ir::collections::HybridBitSet::new();
    let mut stack: Vec<ValueId> = Vec::new();
    let mut next_cur = Some(root_val);
    while let Some(cur) = next_cur.take().or_else(|| stack.pop()) {
        let root = erek_ir::query::peel_value(
            module,
            cur,
            erek_ir::query::CarrierPolicy::CLOSURE_CARRIERS,
        );
        let Some(v) = module.value(root) else {
            continue;
        };
        match v.def {
            ValueDef::Const(c) => {
                if let Some(ConstView::MethodRef { func, .. }) = module.consts.get(c) {
                    push_fid(out, func);
                }
            }
            ValueDef::Inst(iid) => match module.inst(iid).map(|i| &i.op) {
                Some(Op::Phi { entries }) => {
                    if visited_phis.insert(root.raw()) {
                        for entry in entries.iter().rev() {
                            if !visited_phis.contains(entry.value.raw()) {
                                stack.push(entry.value);
                            }
                        }
                    }
                }
                Some(Op::DefineFunc { body, .. }) => {
                    push_fid(out, *body);
                }
                Some(Op::LoadConst(c)) => {
                    if let Some(ConstView::MethodRef { func, .. }) = module.consts.get(*c) {
                        push_fid(out, func);
                    }
                }
                _ => {}
            },
            ValueDef::Param(_) | ValueDef::ExceptionParam(_) => {}
        }
    }
}

fn collect_const_funcs(module: &Module, root_cid: ConstId, out: &mut Vec<FuncId>) {
    let start = out.len();
    module.consts.collect_method_refs(root_cid, out);
    let n_funcs = module.functions.len();
    if out[start..].iter().any(|f| f.index() >= n_funcs) {
        let mut write = start;
        for read in start..out.len() {
            if out[read].index() < n_funcs {
                out[write] = out[read];
                write += 1;
            }
        }
        out.truncate(write);
    }
}

fn resolve_proto_object_sites(
    module: &Module,
    links: Option<&ModuleLinkTable>,
    lex_stores: &LexStoreIndex,
    prop_stores: Option<&ClassPropStores>,
    func: FuncId,
    object: ValueId,
) -> Vec<InstId> {
    let peeled = peel_movs_fast(module, object);
    let Some(ValueDef::Inst(iid)) = module.value(peeled).map(|v| v.def) else {
        return Vec::new();
    };
    let Some(Op::LoadProp {
        object: cls_obj,
        name,
    }) = module.inst(iid).map(|i| &i.op)
    else {
        return Vec::new();
    };
    if module.sym.resolve(*name) != Some("prototype") {
        return Vec::new();
    }
    resolve_value_to_class_sites(
        module,
        links,
        lex_stores,
        prop_stores,
        func,
        *cls_obj,
        MAX_CLASS_HERITAGE_STEPS,
    )
}

fn resolve_value_to_class_sites(
    module: &Module,
    links: Option<&ModuleLinkTable>,
    lex_stores: &LexStoreIndex,
    prop_stores: Option<&ClassPropStores>,
    start_func: FuncId,
    start_val: ValueId,
    max_steps: usize,
) -> Vec<InstId> {
    let mut out = Vec::new();
    let mut out_seen: HashSet<InstId> = HashSet::new();
    let mut visited: HashSet<(FuncId, ValueId)> = HashSet::new();
    let mut stack = vec![(start_func, start_val)];
    let mut steps = 0usize;

    while let Some((func, val)) = stack.pop() {
        steps += 1;
        if steps > max_steps || !visited.insert((func, val)) {
            continue;
        }
        let Some(ValueDef::Inst(iid)) = module.value(val).map(|v| v.def) else {
            continue;
        };
        let Some(inst) = module.inst(iid) else {
            continue;
        };
        match &inst.op {
            Op::DefineClass(_) | Op::DefineSendableClass(_) => {
                push_unique_site(&mut out, &mut out_seen, iid);
            }
            Op::Mov { src }
            | Op::ThrowUndefinedIfHole { value: src, .. }
            | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                stack.push((func, *src));
            }
            Op::Phi { entries } => {
                for entry in entries.iter().rev() {
                    stack.push((func, entry.value));
                }
            }
            Op::GetLexVar {
                level, slot, kind, ..
            } => {
                let stores = lex_stores
                    .lookup_stores(func, iid, u32::from(*level), *slot, *kind)
                    .stores;
                for (def_fn, def_val) in stores.into_iter().rev() {
                    stack.push((def_fn, def_val));
                }
            }
            Op::LoadModuleVar { index, kind } => {
                let Some(links) = links else {
                    continue;
                };
                let Some(cid) = resolve_caller_cid(module, Some(links), func) else {
                    continue;
                };
                if kind.is_local() {
                    let stored = links.stored_values(ModuleSlotRef {
                        class_id: cid,
                        slot: *index,
                    });
                    for &(def_fn, def_val) in stored.iter().rev() {
                        stack.push((def_fn, def_val));
                    }
                } else if let Some(target) = links.external_load(cid, *index) {
                    let mut pending = Vec::new();
                    for &sr in &target.slots {
                        for &(def_fn, def_val) in links.stored_values(sr) {
                            pending.push((def_fn, def_val));
                        }
                    }
                    for (def_fn, def_val) in pending.into_iter().rev() {
                        stack.push((def_fn, def_val));
                    }
                }
            }
            Op::LoadProp { object, name } => {
                let Some(links) = links else {
                    continue;
                };
                let ns_classes =
                    resolve_namespace_classes_inner(module, links, prop_stores, func, *object).0;
                let mut ns_defs = Vec::new();
                for &ns_cid in ns_classes.iter() {
                    if let Some(slots) = links.namespace_exports(ns_cid).and_then(|m| m.get(name)) {
                        for &sr in slots {
                            for &(def_fn, def_val) in links.stored_values(sr) {
                                ns_defs.push((def_fn, def_val));
                            }
                        }
                    }
                }
                for (def_fn, def_val) in ns_defs.into_iter().rev() {
                    stack.push((def_fn, def_val));
                }
            }
            Op::Call {
                args,
                kind: CallKind::Direct | CallKind::Dynamic,
                ..
            } => {
                for &arg in args.iter().rev() {
                    stack.push((func, arg));
                }
            }
            _ => {}
        }
    }
    out
}

#[derive(Default)]
struct StoreSliceAcc<'a> {
    single: Option<&'a [(FuncId, ValueId)]>,
    merged: Vec<(FuncId, ValueId)>,
    seen: HashSet<(FuncId, ValueId)>,
}

impl<'a> StoreSliceAcc<'a> {
    fn push_slice(&mut self, slice: &'a [(FuncId, ValueId)]) {
        if slice.is_empty() {
            return;
        }
        match self.single {
            None if self.merged.is_empty() => self.single = Some(slice),
            Some(first) => {
                self.single = None;
                for &pair in first {
                    if self.seen.insert(pair) {
                        self.merged.push(pair);
                    }
                }
                for &pair in slice {
                    if self.seen.insert(pair) {
                        self.merged.push(pair);
                    }
                }
            }
            None => {
                for &pair in slice {
                    if self.seen.insert(pair) {
                        self.merged.push(pair);
                    }
                }
            }
        }
    }

    fn finish(self) -> Cow<'a, [(FuncId, ValueId)]> {
        if let Some(slice) = self.single {
            Cow::Borrowed(slice)
        } else if self.merged.is_empty() {
            Cow::Borrowed(&[])
        } else {
            Cow::Owned(self.merged)
        }
    }
}

enum SiteResolution {
    Complete(Vec<InstId>),
    Incomplete,
}

#[inline]
fn is_nullish_or_hole_cid(module: &Module, cid: ConstId) -> bool {
    matches!(
        module.consts.get(cid),
        Some(ConstView::Hole | ConstView::Undefined | ConstView::Null)
    )
}

fn is_fresh_plain_object(module: &Module, object: ValueId) -> bool {
    let object = erek_ir::query::peel_movs_and_hole_checks(module, object);
    match module.value(object).map(|v| v.def) {
        Some(ValueDef::Const(cid)) => {
            matches!(module.consts.get(cid), Some(ConstView::ObjectLiteral(_)))
        }
        Some(ValueDef::Inst(iid)) => match module.inst(iid).map(|i| &i.op) {
            Some(Op::AllocObject { .. }) => true,
            Some(Op::LoadConst(cid)) => {
                matches!(module.consts.get(*cid), Some(ConstView::ObjectLiteral(_)))
            }
            _ => false,
        },
        _ => false,
    }
}

fn collect_complete_module_var_defs(
    module: &Module,
    links: Option<&ModuleLinkTable>,
    func: FuncId,
    index: u32,
    is_local: bool,
) -> Option<Vec<(FuncId, ValueId)>> {
    let links = links?;
    let cid = resolve_caller_cid(module, Some(links), func)?;
    if is_local {
        let stored = links.stored_values(ModuleSlotRef {
            class_id: cid,
            slot: index,
        });
        return (!stored.is_empty()).then(|| stored.to_vec());
    }
    let target = links.external_load(cid, index)?;
    if !target.external_imports.is_empty() {
        return None;
    }
    let mut out = Vec::new();
    for &sr in &target.slots {
        out.extend_from_slice(links.stored_values(sr));
    }
    (!out.is_empty()).then_some(out)
}

fn resolve_class_or_proto_sites_complete(
    module: &Module,
    links: Option<&ModuleLinkTable>,
    lex_stores: &LexStoreIndex,
    prop_stores: Option<&ClassPropStores>,
    start_func: FuncId,
    start_val: ValueId,
    allow_proto: bool,
) -> SiteResolution {
    let mut out = Vec::new();
    let mut out_seen: HashSet<InstId> = HashSet::new();
    let mut visited: HashSet<(FuncId, ValueId, bool)> = HashSet::new();
    let mut stack = vec![(start_func, start_val, allow_proto)];
    let mut steps = 0usize;
    while let Some((func, val, can_proto)) = stack.pop() {
        steps += 1;
        if steps > MAX_CLASS_HERITAGE_STEPS {
            return SiteResolution::Incomplete;
        }
        if !visited.insert((func, val, can_proto)) {
            continue;
        }
        let Some(v) = module.value(val) else {
            return SiteResolution::Incomplete;
        };
        let ValueDef::Inst(iid) = v.def else {
            if let ValueDef::Const(cid) = v.def
                && is_nullish_or_hole_cid(module, cid)
            {
                continue;
            }
            return SiteResolution::Incomplete;
        };
        let Some(inst) = module.inst(iid) else {
            return SiteResolution::Incomplete;
        };
        match &inst.op {
            Op::LoadConst(cid) if is_nullish_or_hole_cid(module, *cid) => {}
            Op::DefineClass(_) | Op::DefineSendableClass(_) => {
                push_unique_site(&mut out, &mut out_seen, iid);
            }
            Op::Mov { src }
            | Op::ThrowUndefinedIfHole { value: src, .. }
            | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                stack.push((func, *src, can_proto));
            }
            Op::Phi { entries } => {
                if entries.is_empty() {
                    return SiteResolution::Incomplete;
                }
                for entry in entries.iter().rev() {
                    stack.push((func, entry.value, can_proto));
                }
            }
            Op::GetLexVar {
                level, slot, kind, ..
            } => {
                let lookup = lex_stores.lookup_stores(func, iid, u32::from(*level), *slot, *kind);
                if lookup.truncated || lookup.stores.is_empty() {
                    return SiteResolution::Incomplete;
                }
                for (df, dv) in lookup.stores.into_iter().rev() {
                    stack.push((df, dv, can_proto));
                }
            }
            Op::LoadModuleVar { index, kind } => {
                let Some(defs) =
                    collect_complete_module_var_defs(module, links, func, *index, kind.is_local())
                else {
                    return SiteResolution::Incomplete;
                };
                for (df, dv) in defs.into_iter().rev() {
                    stack.push((df, dv, can_proto));
                }
            }
            Op::LoadProp { object, name } => {
                if can_proto && module.sym.resolve(*name) == Some("prototype") {
                    stack.push((func, *object, false));
                } else if let Some(defs) =
                    collect_complete_ns_prop_defs(module, links, prop_stores, func, *object, *name)
                {
                    for (df, dv) in defs.into_iter().rev() {
                        stack.push((df, dv, can_proto));
                    }
                } else {
                    return SiteResolution::Incomplete;
                }
            }
            _ => return SiteResolution::Incomplete,
        }
    }
    SiteResolution::Complete(out)
}

fn collect_complete_ns_prop_defs(
    module: &Module,
    links: Option<&ModuleLinkTable>,
    prop_stores: Option<&ClassPropStores>,
    func: FuncId,
    object: ValueId,
    name: Sym,
) -> Option<Vec<(FuncId, ValueId)>> {
    let links = links?;
    let (ns_classes, hit_cap) =
        resolve_namespace_classes_inner(module, links, prop_stores, func, object);
    if hit_cap || ns_classes.is_empty() {
        return None;
    }
    let mut ns_defs = Vec::new();
    for &ns_cid in ns_classes.iter() {
        if links.has_unresolved_star(ns_cid) {
            return None;
        }
        let slots = links.namespace_exports(ns_cid)?.get(&name)?;
        for &sr in slots {
            ns_defs.extend_from_slice(links.stored_values(sr));
        }
    }
    (!ns_defs.is_empty()).then_some(ns_defs)
}

struct NewRecvFrame {
    work: Vec<(FuncId, ValueId, usize)>,
    visited: HashSet<(FuncId, ValueId)>,
    sites: Vec<InstId>,
    sites_seen: HashSet<InstId>,
    steps: usize,
    pending_prop: Option<(FuncId, Sym, usize)>,
}

fn unwind_failed_new_frame(
    module: &Module,
    links: Option<&ModuleLinkTable>,
    prop_stores: Option<&ClassPropStores>,
    frames: &mut Vec<NewRecvFrame>,
) -> bool {
    let Some(ps) = prop_stores else {
        return false;
    };
    while frames.len() > 1 {
        frames.pop();
        let Some(parent) = frames.last_mut() else {
            return false;
        };
        let Some((p_func, p_sym, next_depth)) = parent.pending_prop.take() else {
            return false;
        };
        let Some(ccid) = resolve_caller_cid(module, links, p_func) else {
            continue;
        };
        let stores = ps.get(ccid, p_sym);
        if stores.is_empty() || stores.len() > MAX_PROP_CHAIN_STORES {
            continue;
        }
        for &(sf, sv) in stores.iter().rev() {
            parent.work.push((sf, sv, next_depth));
        }
        return true;
    }
    false
}
enum PropStepAction {
    PushDefs(Vec<(FuncId, ValueId)>, usize),
    PushChildFrame(NewRecvFrame, (FuncId, Sym, usize)),
    Fail,
}

fn classify_new_prop_load(
    module: &Module,
    links: Option<&ModuleLinkTable>,
    lex_stores: &LexStoreIndex,
    prop_stores: Option<&ClassPropStores>,
    (func, inner_obj, prop_sym, prop_depth): (FuncId, ValueId, Sym, usize),
) -> PropStepAction {
    if let Some(defs) =
        collect_complete_ns_prop_defs(module, links, prop_stores, func, inner_obj, prop_sym)
    {
        return PropStepAction::PushDefs(defs, prop_depth);
    }
    let Some(ps) = prop_stores else {
        return PropStepAction::Fail;
    };
    if ps.compatible_sites.is_empty()
        || prop_depth >= MAX_NEW_PROP_CHAIN_DEPTH
        || !ps.stored_prop_syms.contains(&prop_sym)
    {
        return PropStepAction::Fail;
    }
    let next_depth = prop_depth + 1;
    let caller_cid = resolve_caller_cid(module, links, func);
    if let SiteResolution::Complete(sites) = resolve_class_or_proto_sites_complete(
        module,
        links,
        lex_stores,
        Some(ps),
        func,
        inner_obj,
        true,
    ) && !sites.is_empty()
    {
        let stores = ps.collect_site_and_external_stores(caller_cid, &sites, prop_sym);
        return if stores.is_empty() || stores.len() > MAX_PROP_CHAIN_STORES {
            PropStepAction::Fail
        } else {
            PropStepAction::PushDefs(stores.into_owned(), next_depth)
        };
    }
    let caller_sites = ps.func_class_sites_of(func);
    if !caller_sites.is_empty()
        && is_strict_class_self_receiver(
            module,
            lex_stores,
            &ps.is_direct_class_member,
            &ps.func_class_sites,
            caller_sites,
            func,
            inner_obj,
        )
    {
        let stores = ps.collect_self_and_external_stores(caller_cid, caller_sites, prop_sym);
        return if stores.is_empty() || stores.len() > MAX_PROP_CHAIN_STORES {
            PropStepAction::Fail
        } else {
            PropStepAction::PushDefs(stores.into_owned(), next_depth)
        };
    }
    PropStepAction::PushChildFrame(
        NewRecvFrame {
            work: vec![(func, inner_obj, next_depth)],
            visited: HashSet::new(),
            sites: Vec::new(),
            sites_seen: HashSet::new(),
            steps: 0,
            pending_prop: None,
        },
        (func, prop_sym, next_depth),
    )
}

fn resolve_new_instance_sites_complete(
    module: &Module,
    links: Option<&ModuleLinkTable>,
    lex_stores: &LexStoreIndex,
    prop_stores: Option<&ClassPropStores>,
    start_func: FuncId,
    start_val: ValueId,
) -> SiteResolution {
    let mut frames = vec![NewRecvFrame {
        work: vec![(start_func, start_val, 0)],
        visited: HashSet::new(),
        sites: Vec::new(),
        sites_seen: HashSet::new(),
        steps: 0,
        pending_prop: None,
    }];
    let mut total_steps = 0usize;

    while let Some(next_item) = frames.last_mut().map(|f| f.work.pop()) {
        let Some((func, val, prop_depth)) = next_item else {
            let Some(finished) = frames.pop() else {
                return SiteResolution::Incomplete;
            };
            if frames.is_empty() {
                return if finished.sites.is_empty() {
                    SiteResolution::Incomplete
                } else {
                    SiteResolution::Complete(finished.sites)
                };
            }
            let (Some(ps), Some(parent)) = (prop_stores, frames.last_mut()) else {
                return SiteResolution::Incomplete;
            };
            let Some((p_func, p_sym, next_depth)) = parent.pending_prop.take() else {
                return SiteResolution::Incomplete;
            };
            let p_cid = resolve_caller_cid(module, links, p_func);
            let stores: Cow<'_, [(FuncId, ValueId)]> = if !finished.sites.is_empty() {
                ps.collect_site_and_external_stores(p_cid, &finished.sites, p_sym)
            } else if let Some(ccid) = p_cid {
                Cow::Borrowed(ps.get(ccid, p_sym))
            } else {
                Cow::Borrowed(&[])
            };
            if stores.is_empty() || stores.len() > MAX_PROP_CHAIN_STORES {
                if !unwind_failed_new_frame(module, links, prop_stores, &mut frames) {
                    return SiteResolution::Incomplete;
                }
            } else {
                for &(sf, sv) in stores.iter().rev() {
                    parent.work.push((sf, sv, next_depth));
                }
            }
            continue;
        };

        total_steps += 1;
        if total_steps > 128 {
            return SiteResolution::Incomplete;
        }
        let step_ok = frames.last_mut().is_some_and(|top| {
            top.steps += 1;
            top.steps <= MAX_NEW_RECEIVER_STEPS
        });
        if !step_ok {
            if !unwind_failed_new_frame(module, links, prop_stores, &mut frames) {
                return SiteResolution::Incomplete;
            }
            continue;
        }
        if !frames
            .last_mut()
            .is_some_and(|top| top.visited.insert((func, val)))
        {
            continue;
        }

        let mut failed = false;
        match module.value(val).map(|v| v.def) {
            Some(ValueDef::Const(cid)) if is_nullish_or_hole_cid(module, cid) => {}
            Some(ValueDef::Inst(iid)) => match module.inst(iid).map(|i| &i.op) {
                Some(Op::LoadConst(cid)) if is_nullish_or_hole_cid(module, *cid) => {}
                Some(Op::Call {
                    callee,
                    kind: CallKind::New | CallKind::NewSpread,
                    ..
                }) => {
                    if let SiteResolution::Complete(csites) = resolve_class_or_proto_sites_complete(
                        module,
                        links,
                        lex_stores,
                        prop_stores,
                        func,
                        *callee,
                        false,
                    ) && !csites.is_empty()
                        && let Some(top) = frames.last_mut()
                    {
                        for s in csites {
                            push_unique_site(&mut top.sites, &mut top.sites_seen, s);
                        }
                    } else {
                        failed = true;
                    }
                }
                Some(
                    Op::Mov { src }
                    | Op::ThrowUndefinedIfHole { value: src, .. }
                    | Op::ThrowUndefinedIfHoleWithName { value: src, .. },
                ) => {
                    if let Some(top) = frames.last_mut() {
                        top.work.push((func, *src, prop_depth));
                    }
                }
                Some(Op::Phi { entries }) if !entries.is_empty() => {
                    if let Some(top) = frames.last_mut() {
                        for entry in entries.iter().rev() {
                            top.work.push((func, entry.value, prop_depth));
                        }
                    }
                }
                Some(Op::GetLexVar {
                    level, slot, kind, ..
                }) => {
                    let lookup =
                        lex_stores.lookup_stores(func, iid, u32::from(*level), *slot, *kind);
                    if lookup.truncated || lookup.stores.is_empty() {
                        failed = true;
                    } else if let Some(top) = frames.last_mut() {
                        for (df, dv) in lookup.stores.into_iter().rev() {
                            top.work.push((df, dv, prop_depth));
                        }
                    }
                }
                Some(Op::LoadModuleVar { index, kind }) => {
                    if let Some(defs) = collect_complete_module_var_defs(
                        module,
                        links,
                        func,
                        *index,
                        kind.is_local(),
                    ) && let Some(top) = frames.last_mut()
                    {
                        for (df, dv) in defs.into_iter().rev() {
                            top.work.push((df, dv, prop_depth));
                        }
                    } else {
                        failed = true;
                    }
                }
                Some(Op::LoadProp { object, name }) => {
                    match classify_new_prop_load(
                        module,
                        links,
                        lex_stores,
                        prop_stores,
                        (func, *object, *name, prop_depth),
                    ) {
                        PropStepAction::PushDefs(defs, d) => {
                            if let Some(top) = frames.last_mut() {
                                for (df, dv) in defs.into_iter().rev() {
                                    top.work.push((df, dv, d));
                                }
                            }
                        }
                        PropStepAction::PushChildFrame(child, pending) => {
                            if let Some(top) = frames.last_mut() {
                                top.pending_prop = Some(pending);
                            }
                            frames.push(child);
                        }
                        PropStepAction::Fail => failed = true,
                    }
                }
                _ => failed = true,
            },
            _ => failed = true,
        }
        if failed && !unwind_failed_new_frame(module, links, prop_stores, &mut frames) {
            return SiteResolution::Incomplete;
        }
    }
    SiteResolution::Incomplete
}

fn is_strict_class_self_receiver(
    module: &Module,
    lex_stores: &LexStoreIndex,
    is_direct_class_member: &[bool],
    func_class_sites: &[Vec<InstId>],
    target_sites: &[InstId],
    start_func: FuncId,
    object: ValueId,
) -> bool {
    if target_sites.is_empty() {
        return false;
    }
    let is_member_of_target = |fid: FuncId| -> bool {
        is_direct_class_member
            .get(fid.index())
            .copied()
            .unwrap_or(false)
            && func_class_sites
                .get(fid.index())
                .is_some_and(|cs| !cs.is_empty() && cs.iter().all(|s| target_sites.contains(s)))
    };
    let in_target_scope = |fid: FuncId| -> bool {
        func_class_sites
            .get(fid.index())
            .is_some_and(|cs| !cs.is_empty() && cs.iter().all(|s| target_sites.contains(s)))
    };

    let mut stack = vec![(start_func, object)];
    let mut visited: HashSet<(FuncId, ValueId)> = HashSet::new();
    let mut steps = 0usize;
    let mut saw_this = false;

    while let Some((cur_fid, cur_val)) = stack.pop() {
        steps += 1;
        if steps > MAX_STRICT_SELF_STEPS {
            return false;
        }
        let v = peel_movs_fast(module, cur_val);
        if !visited.insert((cur_fid, v)) {
            continue;
        }
        if is_member_of_target(cur_fid) {
            let Some(fd) = module.func(cur_fid) else {
                return false;
            };
            let this_idx = erek_ir::frame::this_param_index(module, fd);
            let this_vid = this_idx.and_then(|idx| fd.params.get(idx).copied());
            if this_vid == Some(v) {
                saw_this = true;
                continue;
            }
            if this_idx.is_none()
                && !fd.frame_abi.explicit
                && matches!(module.value(v).map(|val| val.def), Some(ValueDef::Param(0)))
            {
                saw_this = true;
                continue;
            }
        }
        let Some(val) = module.value(v) else {
            return false;
        };
        match val.def {
            ValueDef::Const(cid) if is_nullish_or_hole_cid(module, cid) => {}
            ValueDef::Inst(iid) => match module.inst(iid).map(|i| &i.op) {
                Some(Op::LoadConst(cid)) if is_nullish_or_hole_cid(module, *cid) => {}
                Some(Op::Call {
                    kind:
                        CallKind::Super
                        | CallKind::SuperForwardAllArgs
                        | CallKind::SuperSpread
                        | CallKind::SuperArrow,
                    ..
                }) if in_target_scope(cur_fid) => {
                    saw_this = true;
                }
                Some(
                    Op::ThrowUndefinedIfHole { value: inner, .. }
                    | Op::ThrowUndefinedIfHoleWithName { value: inner, .. },
                ) => {
                    stack.push((cur_fid, *inner));
                }
                Some(Op::Phi { entries }) if !entries.is_empty() => {
                    for entry in entries.iter().rev() {
                        stack.push((cur_fid, entry.value));
                    }
                }
                Some(Op::GetLexVar {
                    level, slot, kind, ..
                }) => {
                    let lookup =
                        lex_stores.lookup_stores(cur_fid, iid, u32::from(*level), *slot, *kind);
                    if lookup.truncated {
                        return false;
                    }
                    if lookup.stores.is_empty() {
                        if in_target_scope(cur_fid) && !is_member_of_target(cur_fid) {
                            saw_this = true;
                            continue;
                        }
                        return false;
                    }
                    for (df, dv) in lookup.stores.into_iter().rev() {
                        stack.push((df, dv));
                    }
                }
                _ => return false,
            },
            _ => return false,
        }
    }
    saw_this
}

#[inline]
fn rules_cache_id(name_rules: Option<&dyn PlatformNameRules>) -> RulesCacheKey {
    name_rules.map(|r| (r.cache_type_id(), r.cache_instance_id()))
}

/// Normalize a module specifier string using optional [`PlatformNameRules`],
/// borrowing `raw` unchanged when `name_rules` is `None`.
#[must_use]
#[inline]
pub fn normalize_specifier_with_rules<'a>(
    raw: &'a str,
    name_rules: Option<&dyn PlatformNameRules>,
) -> Cow<'a, str> {
    match name_rules {
        Some(rules) => rules.normalize_specifier(raw),
        None => Cow::Borrowed(raw),
    }
}

/// All candidate names for a callee value, most-qualified first, in
/// deterministic def-chain order. Iterative workstack with cycle guard.
pub fn callee_name_candidates(module: &Module, callee: ValueId) -> Vec<String> {
    callee_name_candidates_with_rules(module, callee, None)
}

/// Variant of [`callee_name_candidates`] applying optional [`PlatformNameRules`].
pub fn callee_name_candidates_with_rules(
    module: &Module,
    callee: ValueId,
    name_rules: Option<&dyn PlatformNameRules>,
) -> Vec<String> {
    let links = ModuleLinkTable::build(module);
    let caller = owner_func_of_value(module, &links, callee).unwrap_or(FuncId::new(0));
    callee_name_candidates_with_links_and_rules(module, &links, name_rules, caller, callee)
}

/// All candidate names for `callee` inside `caller`, resolving cross-module
/// ES `import`/`export` bindings with standard ECMAScript naming rules.
pub fn callee_name_candidates_with_links(
    module: &Module,
    links: &ModuleLinkTable,
    caller: FuncId,
    callee: ValueId,
) -> Vec<String> {
    callee_name_candidates_indexed_with_rules(module, links, None, None, caller, callee)
}

/// Variant of [`callee_name_candidates_with_links`] applying optional [`PlatformNameRules`].
pub fn callee_name_candidates_with_links_and_rules(
    module: &Module,
    links: &ModuleLinkTable,
    name_rules: Option<&dyn PlatformNameRules>,
    caller: FuncId,
    callee: ValueId,
) -> Vec<String> {
    if name_rules.is_some() {
        let ps = ClassPropStores::build_with_links(module, links);
        return callee_name_candidates_indexed_with_rules(
            module,
            links,
            Some(&ps),
            name_rules,
            caller,
            callee,
        );
    }
    callee_name_candidates_indexed_with_rules(module, links, None, name_rules, caller, callee)
}

/// Indexed variant of [`callee_name_candidates_with_links`] reusing a prebuilt
/// [`ClassPropStores`] table across call sites.
#[cfg(test)]
pub(crate) fn callee_name_candidates_indexed(
    module: &Module,
    links: &ModuleLinkTable,
    prop_stores: Option<&ClassPropStores>,
    caller: FuncId,
    callee: ValueId,
) -> Vec<String> {
    callee_name_candidates_indexed_with_rules(module, links, prop_stores, None, caller, callee)
}

/// Indexed variant of [`callee_name_candidates_with_links_and_rules`] reusing a
/// prebuilt [`ClassPropStores`] table and optional [`PlatformNameRules`].
pub fn callee_name_candidates_indexed_with_rules(
    module: &Module,
    links: &ModuleLinkTable,
    prop_stores: Option<&ClassPropStores>,
    name_rules: Option<&dyn PlatformNameRules>,
    caller: FuncId,
    callee: ValueId,
) -> Vec<String> {
    let (cands, needs_param_init) =
        resolve_iterative(module, Some(links), prop_stores, name_rules, caller, callee);
    if needs_param_init && let (Some(ps), Some(rules)) = (prop_stores, name_rules) {
        init_param_sdk_receivers(module, Some(links), ps, rules);
        return resolve_iterative(module, Some(links), Some(ps), Some(rules), caller, callee).0;
    }
    cands
}

/// Fast `O(1)` pre-check returning `Some(sym)` when every candidate name
/// produced by [`callee_name_candidates_indexed_with_rules`] (and [`call_method_leaf`])
/// for `callee` inside `caller` is guaranteed to end with `sym`'s final
/// `.`-segment. Returns `None` when full resolution is required.
#[cfg(test)]
pub(crate) fn quick_callee_leaf_sym(
    module: &Module,
    links: &ModuleLinkTable,
    prop_stores: &ClassPropStores,
    caller: FuncId,
    callee: ValueId,
) -> Option<Sym> {
    quick_callee_leaf_sym_with_rules(module, links, prop_stores, None, caller, callee)
}

/// Variant of `quick_callee_leaf_sym` consulting optional [`PlatformNameRules`].
pub fn quick_callee_leaf_sym_with_rules(
    module: &Module,
    links: &ModuleLinkTable,
    prop_stores: &ClassPropStores,
    name_rules: Option<&dyn PlatformNameRules>,
    caller: FuncId,
    callee: ValueId,
) -> Option<Sym> {
    let callee = peel_movs_fast(module, callee);
    let val = module.value(callee)?;
    match val.def {
        ValueDef::Const(c) => {
            let ConstView::MethodRef { func: body, .. } = module.consts.get(c)? else {
                return None;
            };
            Some(module.func(body)?.name)
        }
        ValueDef::Inst(iid) => match &module.inst(iid)?.op {
            Op::DefineFunc { body, .. } => Some(module.func(*body)?.name),
            Op::LoadConst(c) => {
                let ConstView::MethodRef { func: body, .. } = module.consts.get(*c)? else {
                    return None;
                };
                Some(module.func(body)?.name)
            }
            Op::TryGetGlobal { name, .. } => {
                if module
                    .sym
                    .resolve(*name)
                    .is_some_and(|g| name_rules.is_some_and(|r| r.global_alias_cow(g).is_some()))
                {
                    return None;
                }
                Some(*name)
            }
            Op::LoadProp { object, name } => {
                let leaf = module.sym.resolve(*name)?;
                if let Some(r) = name_rules {
                    if r.may_alias_class_prop_leaf(leaf) {
                        return None;
                    }
                    let peeled_obj = peel_movs_fast(module, *object);
                    if matches!(
                        module.value(peeled_obj).and_then(|v| match v.def {
                            ValueDef::Inst(gi) => module.inst(gi).map(|i| &i.op),
                            _ => None,
                        }),
                        Some(Op::LoadGlobalObject)
                    ) && r.global_alias_cow(leaf).is_some()
                    {
                        return None;
                    }
                }
                if may_be_module_namespace_object(module, links, prop_stores, caller, *object) {
                    return None;
                }
                if links.func_class(caller).is_none() && module.func(caller).is_none() {
                    return None;
                }
                if prop_stores.has_stores_for_load(module, Some(links), caller, *object, *name) {
                    return None;
                }
                Some(*name)
            }
            _ => None,
        },
        ValueDef::Param(_) | ValueDef::ExceptionParam(_) => None,
    }
}

enum ResolveStep {
    Enter {
        func: FuncId,
        value: ValueId,
    },
    Leave {
        func: FuncId,
        value: ValueId,
    },
    StartObjectPrefix {
        func: FuncId,
        object: ValueId,
        name: Sym,
    },
    FinishObjectPrefix {
        func: FuncId,
        object: ValueId,
        name: Sym,
    },
    StartSdkStore {
        func: FuncId,
        value: ValueId,
    },
    FinishSdkStore,
    FinishCall {
        kind: CallKind,
    },
}

#[derive(Default)]
struct CandBuf {
    items: Vec<String>,
    seen: Option<HashSet<String>>,
}

impl CandBuf {
    #[inline]
    fn push_unique(&mut self, s: String) {
        if s.is_empty() {
            return;
        }
        if let Some(set) = self.seen.as_mut() {
            if set.insert(s.clone()) {
                self.items.push(s);
            }
            return;
        }
        if self.items.contains(&s) {
            return;
        }
        if self.items.len() >= 16 {
            let mut set: HashSet<String> = HashSet::with_capacity(self.items.len() * 2 + 2);
            for existing in &self.items {
                set.insert(existing.clone());
            }
            set.insert(s.clone());
            self.seen = Some(set);
        }
        self.items.push(s);
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    #[inline]
    fn as_slice(&self) -> &[String] {
        self.items.as_slice()
    }

    #[inline]
    fn into_vec(self) -> Vec<String> {
        self.items
    }
}

/// Iterative def-chain name resolver (zero call-stack recursion), separating
/// active-path cycle detection (`visiting`) from shared DAG memoization
/// (`ClassPropStores::callee_memo` / `local_memo`) so diamond `Phi`/`LoadProp`
/// sharing runs in `O(1)` amortized across call sites while bounding cyclic
/// cross-module graphs via [`MAX_RESOLVE_STEPS`].
fn resolve_iterative(
    module: &Module,
    links: Option<&ModuleLinkTable>,
    prop_stores: Option<&ClassPropStores>,
    name_rules: Option<&dyn PlatformNameRules>,
    root_func: FuncId,
    root_value: ValueId,
) -> (Vec<String>, bool) {
    let share_memo = links.is_some();
    if let Some(ps) = prop_stores {
        ps.sync_rules_memo(rules_cache_id(name_rules));
        if share_memo && let Some(cached) = ps.callee_memo.borrow().get(&(root_func, root_value)) {
            return if cached.is_empty() {
                (Vec::new(), false)
            } else {
                (cached.to_vec(), false)
            };
        }
    }

    let track_param_dep = prop_stores.is_some_and(|ps| ps.initializing_param_sdk.get());
    let mut visiting: HashSet<(FuncId, ValueId)> = HashSet::new();
    let mut local_memo: CalleeMemoMap = HashMap::new();
    let mut local_param_dep: HashSet<(FuncId, ValueId)> = HashSet::new();
    let mut bufs: Vec<CandBuf> = vec![CandBuf::default()];
    let mut had_cycle: Vec<bool> = vec![false];
    let mut param_dep: Vec<bool> = vec![false];
    let mut needs_param_init = false;
    let mut steps = 0usize;
    let mut stack: Vec<ResolveStep> = vec![ResolveStep::Enter {
        func: root_func,
        value: root_value,
    }];

    while let Some(step) = stack.pop() {
        steps += 1;
        match step {
            ResolveStep::Enter { func, value } => {
                if share_memo
                    && let Some(ps) = prop_stores
                    && let Some(cached) = ps.callee_memo.borrow().get(&(func, value)).cloned()
                {
                    if let Some(out) = bufs.last_mut() {
                        for cand in cached.iter() {
                            out.push_unique(cand.clone());
                        }
                    }
                    continue;
                }
                if let Some(cached) = local_memo.get(&(func, value)) {
                    if let Some(out) = bufs.last_mut() {
                        for cand in cached.iter() {
                            out.push_unique(cand.clone());
                        }
                    }
                    if track_param_dep
                        && local_param_dep.contains(&(func, value))
                        && let Some(pd) = param_dep.last_mut()
                    {
                        *pd = true;
                    }
                    continue;
                }
                if steps > MAX_RESOLVE_STEPS || !visiting.insert((func, value)) {
                    if let Some(hc) = had_cycle.last_mut() {
                        *hc = true;
                    }
                    continue;
                }
                bufs.push(CandBuf::default());
                had_cycle.push(false);
                param_dep.push(false);
                stack.push(ResolveStep::Leave { func, value });

                let Some(v) = module.value(value) else {
                    continue;
                };
                let ValueDef::Inst(iid) = v.def else {
                    match v.def {
                        ValueDef::Const(c) => {
                            if let Some(ConstView::MethodRef { func: f, .. }) = module.consts.get(c)
                                && let Some(fd) = module.func(f)
                                && let Some(s) = module.sym.resolve(fd.name)
                                && let Some(out) = bufs.last_mut()
                            {
                                out.push_unique(s.to_owned());
                            }
                        }
                        ValueDef::Param(_) => {
                            if track_param_dep && let Some(pd) = param_dep.last_mut() {
                                *pd = true;
                            }
                            if let (Some(ps), Some(_)) = (prop_stores, name_rules) {
                                if ps.initializing_param_sdk.get() {
                                    let scratch = ps.init_param_sdk_scratch.borrow();
                                    if let Some(vec) = scratch.get(&(func, value))
                                        && let Some(out) = bufs.last_mut()
                                    {
                                        for cand in vec {
                                            out.push_unique(cand.clone());
                                        }
                                    }
                                } else {
                                    let guard = ps.param_sdk_receivers.borrow();
                                    match guard.as_ref() {
                                        Some(map) => {
                                            if let Some(rc) = map.get(&(func, value))
                                                && let Some(out) = bufs.last_mut()
                                            {
                                                for cand in rc.iter() {
                                                    out.push_unique(cand.clone());
                                                }
                                            }
                                        }
                                        None => {
                                            needs_param_init = true;
                                            if let Some(hc) = had_cycle.last_mut() {
                                                *hc = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        ValueDef::Inst(_) | ValueDef::ExceptionParam(_) => {}
                    }
                    continue;
                };
                match module.inst(iid).map(|i| &i.op) {
                    Some(Op::Mov { src })
                    | Some(Op::Await { value: src })
                    | Some(Op::AwaitUncaught { value: src, .. }) => {
                        stack.push(ResolveStep::Enter { func, value: *src });
                    }
                    Some(Op::ResumeGenerator { genobj }) => {
                        // Pair async-machine `AwaitUncaught` / `SuspendGenerator` ->
                        // `ResumeGenerator` across predecessor blocks so awaited
                        // factory calls preserve receiver provenance across multi-block `await`s.
                        let owner = links.and_then(|l| l.inst_func(module, iid)).unwrap_or(func);
                        let awaited_vals = erek_analysis::control::awaited_values_for_resume(
                            module, owner, iid, *genobj,
                        );
                        for val in awaited_vals.into_iter().rev() {
                            stack.push(ResolveStep::Enter {
                                func: owner,
                                value: val,
                            });
                        }
                    }
                    Some(Op::Phi { entries }) => {
                        for entry in entries.iter().rev() {
                            stack.push(ResolveStep::Enter {
                                func,
                                value: entry.value,
                            });
                        }
                    }
                    Some(Op::TryGetGlobal { name, .. }) => {
                        if let Some(s) = module.sym.resolve(*name)
                            && let Some(out) = bufs.last_mut()
                        {
                            if let Some(alias) = name_rules.and_then(|r| r.global_alias_cow(s)) {
                                out.push_unique(alias.into_owned());
                            } else {
                                out.push_unique(s.to_owned());
                            }
                        }
                    }
                    Some(Op::LoadModuleVar { index, kind }) => {
                        if let Some(links) = links
                            && let Some(cid) = links.func_class(func)
                        {
                            if kind.is_local() {
                                if links.has_multi_record_esm() {
                                    let stored = links.stored_values(ModuleSlotRef {
                                        class_id: cid,
                                        slot: *index,
                                    });
                                    for &(def_fn, def_val) in stored.iter().rev() {
                                        stack.push(ResolveStep::Enter {
                                            func: def_fn,
                                            value: def_val,
                                        });
                                    }
                                }
                            } else if let Some(target) = links.external_load(cid, *index) {
                                if let Some(out) = bufs.last_mut() {
                                    for &(spec_sym, imp_sym) in &target.external_imports {
                                        let raw_spec = module.sym.resolve(spec_sym).unwrap_or("");
                                        let imp = module.sym.resolve(imp_sym).unwrap_or("");
                                        emit_external_import_names(raw_spec, imp, name_rules, out);
                                    }
                                }
                                let mut pending = Vec::new();
                                for &slot_ref in &target.slots {
                                    for &(def_fn, def_val) in links.stored_values(slot_ref) {
                                        pending.push((def_fn, def_val));
                                    }
                                }
                                for (def_fn, def_val) in pending.into_iter().rev() {
                                    stack.push(ResolveStep::Enter {
                                        func: def_fn,
                                        value: def_val,
                                    });
                                }
                            }
                        }
                    }
                    Some(Op::GetModuleNamespace { index }) => {
                        if let Some(links) = links
                            && let Some(cid) = links.func_class(func)
                            && let Some(ext_sym) = links.namespace_external(cid, *index)
                            && let Some(out) = bufs.last_mut()
                        {
                            let raw_spec = module.sym.resolve(ext_sym).unwrap_or("");
                            let norm = normalize_specifier_with_rules(raw_spec, name_rules);
                            out.push_unique(norm.into_owned());
                        }
                    }
                    Some(Op::RequireModule { specifier }) => {
                        if let Some(out) = bufs.last_mut() {
                            if let Some(links) = links {
                                for rec_id in links.resolve_require_module_records(
                                    module,
                                    Some(func),
                                    *specifier,
                                ) {
                                    if let Some(rec) = module.module_records.get(rec_id.index()) {
                                        let raw_spec = module.sym.resolve(rec.name).unwrap_or("");
                                        let norm =
                                            normalize_specifier_with_rules(raw_spec, name_rules);
                                        out.push_unique(norm.into_owned());
                                    }
                                }
                            }
                            if let Some(sym) = erek_ir::query::const_string_sym_with_policy(
                                module,
                                *specifier,
                                erek_ir::query::CarrierPolicy::MOVS,
                            ) {
                                let raw_spec = module.sym.resolve(sym).unwrap_or("");
                                let norm = normalize_specifier_with_rules(raw_spec, name_rules);
                                out.push_unique(norm.into_owned());
                            }
                        }
                    }
                    Some(Op::LoadProp { object, name }) => {
                        if let Some(leaf) = module.sym.resolve(*name) {
                            if let Some(prefix) =
                                name_rules.and_then(|r| r.intrinsic_method_prefix(leaf))
                                && let Some(out) = bufs.last_mut()
                            {
                                out.push_unique(format!("{prefix}.{leaf}"));
                            }
                            stack.push(ResolveStep::StartObjectPrefix {
                                func,
                                object: *object,
                                name: *name,
                            });
                            if let Some(links) = links {
                                let ns_classes = resolve_namespace_classes_cached(
                                    module,
                                    links,
                                    prop_stores,
                                    func,
                                    *object,
                                );
                                let mut ns_defs = Vec::new();
                                for &ns_cid in ns_classes.iter() {
                                    if let Some(slots) =
                                        links.namespace_exports(ns_cid).and_then(|m| m.get(name))
                                    {
                                        for &sr in slots {
                                            for &(def_fn, def_val) in links.stored_values(sr) {
                                                ns_defs.push((def_fn, def_val));
                                            }
                                        }
                                    }
                                    if let Some(out) = bufs.last_mut() {
                                        emit_namespace_external_reexports(
                                            module, links, name_rules, ns_cid, *name, leaf, out,
                                        );
                                    }
                                }
                                for (def_fn, def_val) in ns_defs.into_iter().rev() {
                                    stack.push(ResolveStep::Enter {
                                        func: def_fn,
                                        value: def_val,
                                    });
                                }
                            }
                        }
                    }
                    Some(Op::Call { callee, kind, .. }) => {
                        if steps > MAX_RESOLVE_STEPS {
                            if let Some(hc) = had_cycle.last_mut() {
                                *hc = true;
                            }
                        } else {
                            bufs.push(CandBuf::default());
                            had_cycle.push(false);
                            param_dep.push(false);
                            stack.push(ResolveStep::FinishCall { kind: *kind });
                            stack.push(ResolveStep::Enter {
                                func,
                                value: *callee,
                            });
                        }
                    }
                    Some(Op::LoadConst(c)) => {
                        if let Some(ConstView::MethodRef { func: f, .. }) = module.consts.get(*c)
                            && let Some(fd) = module.func(f)
                            && let Some(s) = module.sym.resolve(fd.name)
                            && let Some(out) = bufs.last_mut()
                        {
                            out.push_unique(s.to_owned());
                        }
                    }
                    Some(Op::DefineFunc { body, .. }) => {
                        if let Some(fd) = module.func(*body)
                            && let Some(s) = module.sym.resolve(fd.name)
                            && let Some(out) = bufs.last_mut()
                        {
                            out.push_unique(s.to_owned());
                        }
                    }
                    Some(Op::AllocClosure { func: inner })
                    | Some(Op::CreateGenerator { func: inner })
                    | Some(Op::CreateAsyncGenerator { func: inner })
                    | Some(Op::DefineMethod { func: inner, .. }) => {
                        stack.push(ResolveStep::Enter {
                            func,
                            value: *inner,
                        });
                    }
                    _ => {}
                }
            }
            ResolveStep::Leave { func, value } => {
                visiting.remove(&(func, value));
                let node_cands = bufs.pop().unwrap_or_default().into_vec();
                let node_cycled = had_cycle.pop().unwrap_or(false);
                let node_param_dep = param_dep.pop().unwrap_or(false);
                if let Some(parent_hc) = had_cycle.last_mut()
                    && node_cycled
                {
                    *parent_hc = true;
                }
                if let Some(parent_pd) = param_dep.last_mut()
                    && node_param_dep
                {
                    *parent_pd = true;
                }
                if !node_cycled {
                    if share_memo
                        && !node_param_dep
                        && let Some(ps) = prop_stores
                    {
                        let rc = if node_cands.is_empty() {
                            Rc::clone(&ps.empty_strings)
                        } else {
                            Rc::<[String]>::from(node_cands.as_slice())
                        };
                        if ps
                            .callee_memo
                            .borrow_mut()
                            .insert((func, value), rc)
                            .is_none()
                        {
                            ps.callee_memo_by_func
                                .borrow_mut()
                                .entry(func)
                                .or_default()
                                .push(value);
                        }
                    } else {
                        let rc = Rc::<[String]>::from(node_cands.as_slice());
                        local_memo.insert((func, value), rc);
                        if node_param_dep {
                            local_param_dep.insert((func, value));
                        }
                    }
                }
                if let Some(out) = bufs.last_mut() {
                    for cand in node_cands {
                        out.push_unique(cand);
                    }
                }
            }
            ResolveStep::StartObjectPrefix { func, object, name } => {
                if steps > MAX_RESOLVE_STEPS {
                    if let Some(hc) = had_cycle.last_mut() {
                        *hc = true;
                    }
                    continue;
                }
                bufs.push(CandBuf::default());
                had_cycle.push(false);
                param_dep.push(false);
                stack.push(ResolveStep::FinishObjectPrefix { func, object, name });
                stack.push(ResolveStep::Enter {
                    func,
                    value: object,
                });
            }
            ResolveStep::FinishObjectPrefix { func, object, name } => {
                let prefix = bufs.pop().unwrap_or_default();
                let sub_cycled = had_cycle.pop().unwrap_or(false);
                let sub_param_dep = param_dep.pop().unwrap_or(false);
                if let Some(parent_hc) = had_cycle.last_mut()
                    && sub_cycled
                {
                    *parent_hc = true;
                }
                if let Some(parent_pd) = param_dep.last_mut()
                    && sub_param_dep
                {
                    *parent_pd = true;
                }
                let Some(leaf) = module.sym.resolve(name) else {
                    continue;
                };
                if prefix.is_empty() {
                    let peeled_obj = peel_movs_fast(module, object);
                    let is_glob_obj = matches!(
                        module.value(peeled_obj).and_then(|v| match v.def {
                            ValueDef::Inst(gi) => module.inst(gi).map(|i| &i.op),
                            _ => None,
                        }),
                        Some(Op::LoadGlobalObject)
                    );
                    if is_glob_obj {
                        if let Some(out) = bufs.last_mut() {
                            if let Some(alias) = name_rules.and_then(|r| r.global_alias_cow(leaf)) {
                                out.push_unique(alias.into_owned());
                            } else {
                                out.push_unique(leaf.to_owned());
                            }
                        }
                    } else if let Some(alias) =
                        name_rules.and_then(|r| r.this_prop_receiver_alias(leaf))
                        && is_this_or_lex_receiver(module, object)
                    {
                        if let Some(out) = bufs.last_mut() {
                            out.push_unique(alias.to_owned());
                            if let Some(prop_ty) =
                                name_rules.and_then(|r| r.property_return_type(alias))
                            {
                                out.push_unique(prop_ty.to_owned());
                            }
                        }
                    } else if name_rules.is_some() {
                        let stores: Vec<(FuncId, ValueId)> = match prop_stores {
                            Some(ps) => ps
                                .stores_for_load(module, links, func, object, name)
                                .into_owned(),
                            None => resolve_caller_cid(module, links, func)
                                .map(|cid| scan_class_prop_stores(module, cid, name))
                                .unwrap_or_default(),
                        };
                        for (mfid, val) in stores.into_iter().rev() {
                            stack.push(ResolveStep::StartSdkStore {
                                func: mfid,
                                value: val,
                            });
                        }
                    }
                } else if let Some(out) = bufs.last_mut() {
                    for base in prefix.as_slice() {
                        if let Some(canon) =
                            name_rules.and_then(|r| r.canonical_import_alias(base, leaf))
                        {
                            out.push_unique(canon.to_owned());
                        }
                        let joined = format!("{base}.{leaf}");
                        let prop_ty = name_rules.and_then(|r| r.property_return_type(&joined));
                        out.push_unique(joined);
                        if let Some(prop_ty) = prop_ty {
                            out.push_unique(prop_ty.to_owned());
                        }
                    }
                }
            }
            ResolveStep::StartSdkStore { func, value } => {
                if steps > MAX_RESOLVE_STEPS {
                    if let Some(hc) = had_cycle.last_mut() {
                        *hc = true;
                    }
                    continue;
                }
                bufs.push(CandBuf::default());
                had_cycle.push(false);
                param_dep.push(false);
                stack.push(ResolveStep::FinishSdkStore);
                stack.push(ResolveStep::Enter { func, value });
            }
            ResolveStep::FinishSdkStore => {
                let sub = bufs.pop().unwrap_or_default().into_vec();
                let sub_cycled = had_cycle.pop().unwrap_or(false);
                let sub_param_dep = param_dep.pop().unwrap_or(false);
                if let Some(parent_hc) = had_cycle.last_mut()
                    && sub_cycled
                {
                    *parent_hc = true;
                }
                if let Some(parent_pd) = param_dep.last_mut()
                    && sub_param_dep
                {
                    *parent_pd = true;
                }
                if let Some(out) = bufs.last_mut() {
                    for cand in sub {
                        if name_rules.is_some_and(|r| r.is_sdk_receiver_candidate(&cand)) {
                            out.push_unique(cand);
                        }
                    }
                }
            }
            ResolveStep::FinishCall { kind } => {
                let callee_names = bufs.pop().unwrap_or_default().into_vec();
                let sub_cycled = had_cycle.pop().unwrap_or(false);
                let sub_param_dep = param_dep.pop().unwrap_or(false);
                if let Some(parent_hc) = had_cycle.last_mut()
                    && sub_cycled
                {
                    *parent_hc = true;
                }
                if let Some(parent_pd) = param_dep.last_mut()
                    && sub_param_dep
                {
                    *parent_pd = true;
                }
                if let Some(out) = bufs.last_mut() {
                    if matches!(kind, CallKind::New | CallKind::NewSpread) {
                        for cn in callee_names {
                            if name_rules.is_some_and(|r| r.is_sdk_receiver_candidate(&cn)) {
                                out.push_unique(cn);
                            }
                        }
                    } else {
                        for cn in &callee_names {
                            if let Some(ret_ty) = name_rules.and_then(|r| r.factory_return_type(cn))
                            {
                                out.push_unique(ret_ty.to_owned());
                            }
                        }
                    }
                }
            }
        }
    }

    (bufs.pop().unwrap_or_default().into_vec(), needs_param_init)
}

// Soundness of bounded 256-step local callback peel (#166): peels intraprocedural
// `Mov` / `Phi` / closure wrappers when seeding SDK callback receiver hints; unresolved
// call sites inside callbacks fall through to conservative `NamedNativeKeep` / `UnknownKeep`.
const MAX_CB_PEEL_STEPS: usize = 256;

fn collect_local_callback_funcs(module: &Module, arg_val: ValueId) -> Vec<FuncId> {
    let mut out = Vec::new();
    let mut visited = HashSet::new();
    let mut stack = vec![arg_val];
    let mut steps = 0usize;
    let push_fid = |out: &mut Vec<FuncId>, fid: FuncId| {
        if module.func(fid).is_some_and(|fd| !fd.is_external) && !out.contains(&fid) {
            out.push(fid);
        }
    };
    while let Some(cur) = stack.pop() {
        steps += 1;
        if steps > MAX_CB_PEEL_STEPS || !visited.insert(cur) {
            continue;
        }
        let Some(v) = module.value(cur) else {
            continue;
        };
        match v.def {
            ValueDef::Const(c) => {
                if let Some(ConstView::MethodRef { func, .. }) = module.consts.get(c) {
                    push_fid(&mut out, func);
                }
            }
            ValueDef::Inst(iid) => match module.inst(iid).map(|i| &i.op) {
                Some(Op::Mov { src })
                | Some(Op::AllocClosure { func: src })
                | Some(Op::CreateGenerator { func: src })
                | Some(Op::CreateAsyncGenerator { func: src })
                | Some(Op::DefineMethod { func: src, .. }) => {
                    stack.push(*src);
                }
                Some(Op::Phi { entries }) => {
                    for entry in entries.iter().rev() {
                        stack.push(entry.value);
                    }
                }
                Some(Op::DefineFunc { body, .. }) => {
                    push_fid(&mut out, *body);
                }
                Some(Op::LoadConst(c)) => {
                    if let Some(ConstView::MethodRef { func, .. }) = module.consts.get(*c) {
                        push_fid(&mut out, func);
                    }
                }
                _ => {}
            },
            ValueDef::Param(_) | ValueDef::ExceptionParam(_) => {}
        }
    }
    out
}

struct ParamFactorySite {
    caller: FuncId,
    callee: ValueId,
    trailing_cbs: Vec<FuncId>,
    then_target: Option<(ValueId, Vec<FuncId>)>,
}

fn init_param_sdk_receivers(
    module: &Module,
    links: Option<&ModuleLinkTable>,
    ps: &ClassPropStores,
    rules: &dyn PlatformNameRules,
) {
    if ps.param_sdk_receivers.borrow().is_some() || ps.initializing_param_sdk.get() {
        return;
    }

    let mut sites: Vec<ParamFactorySite> = Vec::new();
    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.is_external || fd.blocks.is_empty() {
            continue;
        }
        let caller = FuncId::new(fi as u32);
        for &bid in &fd.blocks {
            let Some(bb) = module.block(bid) else {
                continue;
            };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                let Op::Call {
                    callee, args, kind, ..
                } = &inst.op
                else {
                    continue;
                };
                if matches!(kind, CallKind::New | CallKind::NewSpread) {
                    continue;
                }
                let trailing_cbs = args
                    .last()
                    .map(|&last| collect_local_callback_funcs(module, last))
                    .unwrap_or_default();
                let peeled_callee = peel_movs_fast(module, *callee);
                let then_target = match (
                    module.value(peeled_callee).and_then(|v| match v.def {
                        ValueDef::Inst(ciid) => module.inst(ciid).map(|i| &i.op),
                        _ => None,
                    }),
                    args.first(),
                ) {
                    (
                        Some(Op::LoadProp {
                            object: prom_val,
                            name,
                        }),
                        Some(&first_arg),
                    ) if module.sym.resolve(*name) == Some("then") => {
                        let cbs = collect_local_callback_funcs(module, first_arg);
                        (!cbs.is_empty()).then_some((*prom_val, cbs))
                    }
                    _ => None,
                };
                if !trailing_cbs.is_empty() || then_target.is_some() {
                    sites.push(ParamFactorySite {
                        caller,
                        callee: *callee,
                        trailing_cbs,
                        then_target,
                    });
                }
            }
        }
    }
    if sites.is_empty() {
        *ps.param_sdk_receivers.borrow_mut() = Some(HashMap::new());
        return;
    }

    #[derive(Default)]
    struct ParamCandEntry {
        seen: HashSet<String>,
        then_count: usize,
    }

    impl ParamCandEntry {
        #[inline]
        fn insert_factory(&mut self, dst: &mut Vec<String>, cand: String) -> bool {
            if self.seen.insert(cand.clone()) {
                dst.push(cand);
                true
            } else {
                false
            }
        }

        #[inline]
        fn insert_then_capped(&mut self, dst: &mut Vec<String>, cand: String, cap: usize) -> bool {
            if self.then_count >= cap || !self.seen.insert(cand.clone()) {
                false
            } else {
                self.then_count += 1;
                dst.push(cand);
                true
            }
        }
    }

    #[inline]
    fn push_last_dedup<T: Copy + PartialEq>(list: &mut Vec<T>, item: T) {
        if list.last() != Some(&item) {
            list.push(item);
        }
    }

    let func_cid = |fid: FuncId| -> Option<ClassId> {
        links
            .and_then(|l| l.func_class(fid))
            .or_else(|| module.func(fid).map(|f| f.class_id))
            .filter(|&cid| cid != ClassId::new(u32::MAX))
    };

    let n_funcs = module.functions.len();
    let n_sites = sites.len().min((u32::MAX - 1) as usize);
    let mut sites_by_caller: HashMap<FuncId, Vec<u32>> = HashMap::new();
    let mut worklist = erek_ir::collections::Worklist::<u32>::with_domain(n_sites);

    for (idx, site) in sites.iter().take(n_sites).enumerate() {
        let sid = idx as u32;
        push_last_dedup(sites_by_caller.entry(site.caller).or_default(), sid);
        worklist.push(sid);
    }

    // Pre-index outgoing cross-function carrier writes (`StoreModuleVar`, `StoreProp` /
    // `StoreOwnPropName`) and incoming cross-function carrier readers (`LoadModuleVar`,
    // namespace `LoadProp`, and stored-property `LoadProp`) once so callbacks with zero
    // outgoing carrier writes wake zero external sites (`O(|active_edges|)`; `#166`).
    let mut ns_exports_by_name: HashMap<Sym, Vec<(ClassId, u32)>> = HashMap::new();
    if let Some(l) = links {
        for ci in 0..module.classes.len() {
            let ns_cid = ClassId::new(ci as u32);
            if let Some(ns_map) = l.namespace_exports(ns_cid) {
                for (&ename, slots) in ns_map {
                    let dst = ns_exports_by_name.entry(ename).or_default();
                    for sr in slots {
                        dst.push((sr.class_id, sr.slot));
                    }
                }
            }
        }
        for dst in ns_exports_by_name.values_mut() {
            if dst.len() > 1 {
                dst.sort_unstable();
                dst.dedup();
            }
        }
    }

    let mut func_mod_writes: Vec<Vec<(ClassId, u32)>> = vec![Vec::new(); n_funcs];
    let mut func_prop_writes: Vec<Vec<Sym>> = vec![Vec::new(); n_funcs];
    let mut mod_readers_by_slot: HashMap<(ClassId, u32), Vec<FuncId>> = HashMap::new();
    let mut prop_readers_by_cid_sym: HashMap<(ClassId, Sym), Vec<FuncId>> = HashMap::new();
    let mut prop_readers_by_sym: HashMap<Sym, Vec<FuncId>> = HashMap::new();

    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.is_external || fd.blocks.is_empty() {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        let fcid_opt = func_cid(fid);
        for &bid in &fd.blocks {
            let Some(bb) = module.block(bid) else {
                continue;
            };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::StoreModuleVar { index, .. } => {
                        if let Some(cid) = fcid_opt {
                            func_mod_writes[fi].push((cid, *index));
                        }
                    }
                    Op::StoreProp { name, .. } | Op::StoreOwnPropName { name, .. } => {
                        func_prop_writes[fi].push(*name);
                    }
                    Op::LoadModuleVar { index, kind } => {
                        if let (Some(l), Some(cid)) = (links, fcid_opt) {
                            if kind.is_local() {
                                if l.has_multi_record_esm() {
                                    push_last_dedup(
                                        mod_readers_by_slot.entry((cid, *index)).or_default(),
                                        fid,
                                    );
                                }
                            } else if let Some(ext) = l.external_load(cid, *index) {
                                for sr in &ext.slots {
                                    push_last_dedup(
                                        mod_readers_by_slot
                                            .entry((sr.class_id, sr.slot))
                                            .or_default(),
                                        fid,
                                    );
                                }
                            }
                        }
                    }
                    Op::LoadProp { name, .. } => {
                        if let Some(slots) = ns_exports_by_name.get(name) {
                            for &slot_key in slots {
                                push_last_dedup(
                                    mod_readers_by_slot.entry(slot_key).or_default(),
                                    fid,
                                );
                            }
                        }
                        if ps.stored_prop_syms.contains(name) {
                            if let Some(cid) = fcid_opt {
                                push_last_dedup(
                                    prop_readers_by_cid_sym.entry((cid, *name)).or_default(),
                                    fid,
                                );
                            }
                            if !ps.compatible_sites.is_empty() {
                                push_last_dedup(prop_readers_by_sym.entry(*name).or_default(), fid);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if func_mod_writes[fi].len() > 1 {
            func_mod_writes[fi].sort_unstable();
            func_mod_writes[fi].dedup();
        }
        if func_prop_writes[fi].len() > 1 {
            func_prop_writes[fi].sort_unstable();
            func_prop_writes[fi].dedup();
        }
    }

    // Finite SDK factory return types (`rules.factory_return_type(cn)`) are never capped;
    // `.then` receiver propagation (`rules.is_sdk_receiver_candidate(&cand)`) enforces an
    // independent 256-candidate `.then` safety cap (`ParamCandEntry::then_count`) so direct
    // factory candidates never starve `.then` candidates (`#166`).
    const MAX_THEN_PARAM_SDK_CANDS: usize = 256;

    let mut raw_meta: HashMap<(FuncId, ValueId), ParamCandEntry> = HashMap::new();
    let mut changed_funcs: Vec<FuncId> = Vec::new();
    let mut dirty_queue: VecDeque<FuncId> = VecDeque::new();
    let mut dirty_stamp: Vec<u32> = vec![0; n_funcs];
    let mut cur_stamp: u32 = 0;
    let mut visited_mod_slots: HashSet<(ClassId, u32)> = HashSet::new();
    let mut visited_cross_props: HashSet<Sym> = HashSet::new();
    let mut visited_cid_props: HashSet<(ClassId, Sym)> = HashSet::new();

    ps.init_param_sdk_scratch.borrow_mut().clear();
    ps.initializing_param_sdk.set(true);

    while !worklist.is_empty() {
        changed_funcs.clear();

        while let Some(sid) = worklist.pop() {
            let site = &sites[sid as usize];

            if !site.trailing_cbs.is_empty() {
                let callee_cands = resolve_iterative(
                    module,
                    links,
                    Some(ps),
                    Some(rules),
                    site.caller,
                    site.callee,
                )
                .0;
                if !callee_cands.is_empty() {
                    let mut scratch = ps.init_param_sdk_scratch.borrow_mut();
                    for cn in &callee_cands {
                        let Some(ret_ty) = rules.factory_return_type(cn) else {
                            continue;
                        };
                        for &cb_fid in &site.trailing_cbs {
                            let Some(cb_fd) = module.func(cb_fid) else {
                                continue;
                            };
                            let implicit = cb_fd.frame_abi.slots.implicit_count();
                            let visible = cb_fd.params.len().saturating_sub(implicit);
                            let formal_idx =
                                match rules.factory_callback_payload_formal(cn, visible) {
                                    CallbackPayloadSlot::Formal(idx) => idx,
                                    CallbackPayloadSlot::None => continue,
                                    CallbackPayloadSlot::Unknown => {
                                        if visible >= 2 {
                                            1
                                        } else {
                                            0
                                        }
                                    }
                                };
                            if formal_idx < visible
                                && let Some(&p_vid) = cb_fd.params.get(implicit + formal_idx)
                            {
                                let key = (cb_fid, p_vid);
                                let dst = scratch.entry(key).or_default();
                                if raw_meta
                                    .entry(key)
                                    .or_default()
                                    .insert_factory(dst, ret_ty.to_owned())
                                {
                                    changed_funcs.push(cb_fid);
                                }
                            }
                        }
                    }
                }
            }

            if let Some((prom_val, ref then_cbs)) = site.then_target {
                let prom_cands =
                    resolve_iterative(module, links, Some(ps), Some(rules), site.caller, prom_val)
                        .0;
                if !prom_cands.is_empty() {
                    let mut scratch = ps.init_param_sdk_scratch.borrow_mut();
                    for cand in prom_cands {
                        if !rules.is_sdk_receiver_candidate(&cand) {
                            continue;
                        }
                        for &cb_fid in then_cbs {
                            let Some(cb_fd) = module.func(cb_fid) else {
                                continue;
                            };
                            let implicit = cb_fd.frame_abi.slots.implicit_count();
                            if let Some(&p_vid) = cb_fd.params.get(implicit) {
                                let key = (cb_fid, p_vid);
                                let dst = scratch.entry(key).or_default();
                                if raw_meta.entry(key).or_default().insert_then_capped(
                                    dst,
                                    cand.clone(),
                                    MAX_THEN_PARAM_SDK_CANDS,
                                ) {
                                    changed_funcs.push(cb_fid);
                                }
                            }
                        }
                    }
                }
            }
        }

        if changed_funcs.is_empty() {
            break;
        }
        if changed_funcs.len() > 1 {
            changed_funcs.sort_unstable();
            changed_funcs.dedup();
        }
        dirty_queue.clear();
        visited_mod_slots.clear();
        visited_cross_props.clear();
        visited_cid_props.clear();
        cur_stamp = cur_stamp.wrapping_add(1);
        if cur_stamp == 0 {
            dirty_stamp.fill(0);
            cur_stamp = 1;
        }
        for &cb_fid in &changed_funcs {
            if let Some(slot) = dirty_stamp.get_mut(cb_fid.index())
                && *slot != cur_stamp
            {
                *slot = cur_stamp;
                dirty_queue.push_back(cb_fid);
            }
        }
        while let Some(wf) = dirty_queue.pop_front() {
            ps.invalidate_func_callee_memo(wf);
            if let Some(sids) = sites_by_caller.get(&wf) {
                for &dep_sid in sids {
                    worklist.push(dep_sid);
                }
            }
            for &slot_key in &func_mod_writes[wf.index()] {
                if visited_mod_slots.insert(slot_key)
                    && let Some(rfs) = mod_readers_by_slot.get(&slot_key)
                {
                    for &rf in rfs {
                        if let Some(slot) = dirty_stamp.get_mut(rf.index())
                            && *slot != cur_stamp
                        {
                            *slot = cur_stamp;
                            dirty_queue.push_back(rf);
                        }
                    }
                }
            }
            let pwrites = &func_prop_writes[wf.index()];
            if !pwrites.is_empty() {
                let w_cid_opt = func_cid(wf);
                let has_cross_site = !ps.compatible_sites.is_empty()
                    && (!ps.func_store_sites_of(wf).is_empty()
                        || !ps.func_class_sites_of(wf).is_empty()
                        || w_cid_opt.is_some_and(|c| {
                            pwrites
                                .iter()
                                .any(|&p| ps.by_external_prop.contains_key(&(c, p)))
                        }));
                for &prop_sym in pwrites {
                    if has_cross_site
                        && visited_cross_props.insert(prop_sym)
                        && let Some(rfs) = prop_readers_by_sym.get(&prop_sym)
                    {
                        for &rf in rfs {
                            if let Some(slot) = dirty_stamp.get_mut(rf.index())
                                && *slot != cur_stamp
                            {
                                *slot = cur_stamp;
                                dirty_queue.push_back(rf);
                            }
                        }
                    }
                    if let Some(w_cid) = w_cid_opt
                        && visited_cid_props.insert((w_cid, prop_sym))
                        && let Some(rfs) = prop_readers_by_cid_sym.get(&(w_cid, prop_sym))
                    {
                        for &rf in rfs {
                            if let Some(slot) = dirty_stamp.get_mut(rf.index())
                                && *slot != cur_stamp
                            {
                                *slot = cur_stamp;
                                dirty_queue.push_back(rf);
                            }
                        }
                    }
                }
            }
        }
    }

    ps.initializing_param_sdk.set(false);
    let finalized: CalleeMemoMap = std::mem::take(&mut *ps.init_param_sdk_scratch.borrow_mut())
        .into_iter()
        .map(|(k, v)| (k, Rc::<[String]>::from(v)))
        .collect();
    *ps.param_sdk_receivers.borrow_mut() = Some(finalized);
}

fn owner_func_of_value(module: &Module, links: &ModuleLinkTable, val: ValueId) -> Option<FuncId> {
    match module.value(val)?.def {
        ValueDef::Inst(iid) => links.inst_func(module, iid),
        ValueDef::ExceptionParam(b) => module
            .block(b)
            .and_then(|bb| bb.insts.first())
            .and_then(|&iid| links.inst_func(module, iid))
            .or_else(|| {
                module
                    .functions
                    .iter()
                    .position(|f| f.blocks.contains(&b))
                    .map(|i| FuncId::new(i as u32))
            }),
        ValueDef::Param(_) | ValueDef::Const(_) => module
            .functions
            .iter()
            .position(|f| f.params.contains(&val))
            .map(|i| FuncId::new(i as u32)),
    }
}

fn scan_class_prop_stores(module: &Module, cid: ClassId, prop_name: Sym) -> Vec<(FuncId, ValueId)> {
    let mut stores = Vec::new();
    let Some(cls) = module.classes.get(cid.index()) else {
        return stores;
    };
    for &mfid in &cls.methods {
        let Some(fd) = module.func(mfid) else {
            continue;
        };
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Op::StoreProp { name, value, .. } | Op::StoreOwnPropName { name, value, .. } =
                    &inst.op
                    && *name == prop_name
                {
                    stores.push((mfid, *value));
                }
            }
        }
    }
    stores
}

fn may_be_module_namespace_object(
    module: &Module,
    links: &ModuleLinkTable,
    prop_stores: &ClassPropStores,
    caller: FuncId,
    v: ValueId,
) -> bool {
    let v = peel_movs_fast(module, v);
    let Some(ValueDef::Inst(iid)) = module.value(v).map(|val| val.def) else {
        return false;
    };
    let Some(op) = module.inst(iid).map(|i| &i.op) else {
        return false;
    };
    match op {
        Op::GetModuleNamespace { index } => links
            .func_class(caller)
            .and_then(|cid| links.namespace_target(cid, *index))
            .is_some(),
        Op::RequireModule { specifier } => links
            .resolve_require_module_records(module, Some(caller), *specifier)
            .into_iter()
            .any(|rec_id| {
                module
                    .module_records
                    .get(rec_id.index())
                    .is_some_and(|r| r.owner_class.is_some())
            }),
        Op::LoadModuleVar { index, kind } => {
            if !links.has_multi_record_esm() {
                return false;
            }
            let Some(cid) = links.func_class(caller) else {
                return false;
            };
            if !kind.is_local() {
                let Some(t) = links.external_load(cid, *index) else {
                    return false;
                };
                if t.namespace_classes.is_empty() && t.slots.is_empty() {
                    return false;
                }
            }
            let (classes, hit_cap) =
                resolve_namespace_classes_inner(module, links, Some(prop_stores), caller, v);
            !classes.is_empty() || hit_cap
        }
        Op::LoadProp { .. } | Op::Phi { .. } => {
            if !links.has_multi_record_esm() {
                return false;
            }
            let (classes, hit_cap) =
                resolve_namespace_classes_inner(module, links, Some(prop_stores), caller, v);
            !classes.is_empty() || hit_cap
        }
        _ => false,
    }
}

enum NsEvalStep {
    Enter { func: FuncId, value: ValueId },
    Leave { func: FuncId, value: ValueId },
    FinishSubProp { name: Sym },
}

/// Resolve all internal record [`ClassId`]s whose ES module namespace `value`
/// (in `func`) may denote via `GetModuleNamespace`, `export * as ns` external
/// imports (`ExternalSlotTarget::namespace_classes`), local module-slot copies,
/// or chained sub-namespace `LoadProp` reads (`ModuleLinkTable::namespace_submodules`),
/// sharing [`ClassPropStores::ns_memo`] across call sites (`#78`, `#84`).
pub(crate) fn resolve_namespace_classes_cached(
    module: &Module,
    links: &ModuleLinkTable,
    prop_stores: Option<&ClassPropStores>,
    root_func: FuncId,
    root_value: ValueId,
) -> NsClasses {
    resolve_namespace_classes_inner(module, links, prop_stores, root_func, root_value).0
}

fn resolve_namespace_classes_inner(
    module: &Module,
    links: &ModuleLinkTable,
    prop_stores: Option<&ClassPropStores>,
    root_func: FuncId,
    root_value: ValueId,
) -> (NsClasses, bool) {
    let peeled = peel_movs_fast(module, root_value);
    if let Some(ps) = prop_stores
        && let Some(cached) = ps.ns_memo.borrow().get(&(root_func, peeled)).cloned()
    {
        return if cached.is_empty() {
            (NsClasses::Empty, false)
        } else {
            (NsClasses::Shared(cached), false)
        };
    }
    let Some(ValueDef::Inst(root_iid)) = module.value(peeled).map(|v| v.def) else {
        return (NsClasses::Empty, false);
    };
    let Some(root_op) = module.inst(root_iid).map(|i| &i.op) else {
        return (NsClasses::Empty, false);
    };
    if !matches!(
        root_op,
        Op::GetModuleNamespace { .. }
            | Op::RequireModule { .. }
            | Op::LoadModuleVar { .. }
            | Op::LoadProp { .. }
            | Op::Phi { .. }
    ) {
        return (NsClasses::Empty, false);
    }

    let mut visiting: HashSet<(FuncId, ValueId)> = HashSet::new();
    let mut local_memo: NsMemoMap = HashMap::new();
    let mut frames: Vec<Vec<ClassId>> = vec![Vec::new()];
    let mut had_cycle: Vec<bool> = vec![false];
    let mut steps = 0usize;
    let mut hit_step_cap = false;
    let mut stack: Vec<NsEvalStep> = vec![NsEvalStep::Enter {
        func: root_func,
        value: peeled,
    }];

    let push_cid = |out: &mut Vec<ClassId>, cid: ClassId| {
        if !out.contains(&cid) {
            out.push(cid);
        }
    };

    while let Some(step) = stack.pop() {
        steps += 1;
        match step {
            NsEvalStep::Enter { func, value } => {
                if let Some(ps) = prop_stores
                    && let Some(cached) = ps.ns_memo.borrow().get(&(func, value)).cloned()
                {
                    if let Some(out) = frames.last_mut() {
                        for &cid in cached.iter() {
                            push_cid(out, cid);
                        }
                    }
                    continue;
                }
                if prop_stores.is_none()
                    && let Some(cached) = local_memo.get(&(func, value))
                {
                    if let Some(out) = frames.last_mut() {
                        for &cid in cached.iter() {
                            push_cid(out, cid);
                        }
                    }
                    continue;
                }
                let Some(ValueDef::Inst(iid)) = module.value(value).map(|v| v.def) else {
                    continue;
                };
                let Some(op) = module.inst(iid).map(|i| &i.op) else {
                    continue;
                };
                if !matches!(
                    op,
                    Op::Mov { .. }
                        | Op::Phi { .. }
                        | Op::GetModuleNamespace { .. }
                        | Op::RequireModule { .. }
                        | Op::LoadModuleVar { .. }
                        | Op::LoadProp { .. }
                ) {
                    continue;
                }
                if steps > MAX_RESOLVE_STEPS {
                    hit_step_cap = true;
                    if let Some(hc) = had_cycle.last_mut() {
                        *hc = true;
                    }
                    continue;
                }
                if !visiting.insert((func, value)) {
                    if let Some(hc) = had_cycle.last_mut() {
                        *hc = true;
                    }
                    continue;
                }
                frames.push(Vec::new());
                had_cycle.push(false);
                stack.push(NsEvalStep::Leave { func, value });

                match op {
                    Op::Mov { src } => stack.push(NsEvalStep::Enter { func, value: *src }),
                    Op::Phi { entries } => {
                        for entry in entries.iter().rev() {
                            stack.push(NsEvalStep::Enter {
                                func,
                                value: entry.value,
                            });
                        }
                    }
                    Op::GetModuleNamespace { index } => {
                        if let Some(cid) = links.func_class(func)
                            && let Some(target_cid) = links.namespace_target(cid, *index)
                            && let Some(out) = frames.last_mut()
                        {
                            push_cid(out, target_cid);
                        }
                    }
                    Op::RequireModule { specifier } => {
                        if let Some(out) = frames.last_mut() {
                            for rec_id in
                                links.resolve_require_module_records(module, Some(func), *specifier)
                            {
                                if let Some(target_cid) = module
                                    .module_records
                                    .get(rec_id.index())
                                    .and_then(|r| r.owner_class)
                                {
                                    push_cid(out, target_cid);
                                }
                            }
                        }
                    }
                    Op::LoadModuleVar { index, kind } => {
                        let Some(cid) = links.func_class(func) else {
                            continue;
                        };
                        if kind.is_local() {
                            let stored = links.stored_values(ModuleSlotRef {
                                class_id: cid,
                                slot: *index,
                            });
                            for &(def_fn, def_val) in stored.iter().rev() {
                                stack.push(NsEvalStep::Enter {
                                    func: def_fn,
                                    value: def_val,
                                });
                            }
                        } else if let Some(target) = links.external_load(cid, *index) {
                            if let Some(out) = frames.last_mut() {
                                for &ns_cid in &target.namespace_classes {
                                    push_cid(out, ns_cid);
                                }
                            }
                            let mut defs = Vec::new();
                            for &sr in &target.slots {
                                for &(def_fn, def_val) in links.stored_values(sr) {
                                    defs.push((def_fn, def_val));
                                }
                            }
                            for (def_fn, def_val) in defs.into_iter().rev() {
                                stack.push(NsEvalStep::Enter {
                                    func: def_fn,
                                    value: def_val,
                                });
                            }
                        }
                    }
                    Op::LoadProp { object, name } => {
                        if steps > MAX_RESOLVE_STEPS {
                            hit_step_cap = true;
                            if let Some(hc) = had_cycle.last_mut() {
                                *hc = true;
                            }
                        } else {
                            frames.push(Vec::new());
                            had_cycle.push(false);
                            stack.push(NsEvalStep::FinishSubProp { name: *name });
                            stack.push(NsEvalStep::Enter {
                                func,
                                value: *object,
                            });
                        }
                    }
                    _ => {}
                }
            }
            NsEvalStep::FinishSubProp { name } => {
                let parent_ns = frames.pop().unwrap_or_default();
                let sub_cycled = had_cycle.pop().unwrap_or(false);
                if let Some(parent_hc) = had_cycle.last_mut()
                    && sub_cycled
                {
                    *parent_hc = true;
                }
                let mut defs = Vec::new();
                for p_cid in parent_ns {
                    if let Some(sub_cids) =
                        links.namespace_submodules(p_cid).and_then(|m| m.get(&name))
                        && let Some(out) = frames.last_mut()
                    {
                        for &scid in sub_cids {
                            push_cid(out, scid);
                        }
                    }
                    if let Some(slots) = links.namespace_exports(p_cid).and_then(|m| m.get(&name)) {
                        for &sr in slots {
                            for &(def_fn, def_val) in links.stored_values(sr) {
                                defs.push((def_fn, def_val));
                            }
                        }
                    }
                }
                for (def_fn, def_val) in defs.into_iter().rev() {
                    stack.push(NsEvalStep::Enter {
                        func: def_fn,
                        value: def_val,
                    });
                }
            }
            NsEvalStep::Leave { func, value } => {
                visiting.remove(&(func, value));
                let node_cids = frames.pop().unwrap_or_default();
                let node_cycled = had_cycle.pop().unwrap_or(false);
                if let Some(parent_hc) = had_cycle.last_mut()
                    && node_cycled
                {
                    *parent_hc = true;
                }
                let exact = !hit_step_cap
                    && (!node_cycled || (visiting.is_empty() && node_cids.is_empty()));
                if exact {
                    if let Some(ps) = prop_stores {
                        let rc = if node_cids.is_empty() {
                            Rc::clone(&ps.empty_classes)
                        } else {
                            Rc::<[ClassId]>::from(node_cids.as_slice())
                        };
                        ps.ns_memo.borrow_mut().insert((func, value), rc);
                    } else {
                        let rc = Rc::<[ClassId]>::from(node_cids.as_slice());
                        local_memo.insert((func, value), rc);
                    }
                }
                if let Some(out) = frames.last_mut() {
                    for cid in node_cids {
                        push_cid(out, cid);
                    }
                }
            }
        }
    }

    let root_out = frames.pop().unwrap_or_default();
    if root_out.is_empty() {
        (NsClasses::Empty, hit_step_cap)
    } else {
        (NsClasses::Owned(root_out), hit_step_cap)
    }
}

/// Emit external SDK candidate names when an internal barrel namespace `ns_cid`
/// re-exports an external SDK binding (`export { ... } from '...'` or `export * from '...'`).
fn emit_namespace_external_reexports(
    module: &Module,
    links: &ModuleLinkTable,
    name_rules: Option<&dyn PlatformNameRules>,
    ns_cid: ClassId,
    prop_sym: Sym,
    prop_str: &str,
    out: &mut CandBuf,
) {
    let is_ext_sdk = |raw_spec: &str| -> bool {
        (links.policy().is_external_sdk)(raw_spec)
            || name_rules.is_some_and(|r| {
                let norm = r.normalize_specifier(raw_spec);
                r.is_sdk_receiver_candidate(&norm)
            })
    };
    let mut visited = HashSet::new();
    let mut stack = vec![ns_cid];
    while let Some(cur_cid) = stack.pop() {
        if !visited.insert(cur_cid) {
            continue;
        }
        if module.classes.get(cur_cid.index()).is_none() {
            continue;
        }
        let Some(esm) = module.class_es_module(cur_cid) else {
            continue;
        };
        for exp in &esm.exports {
            match exp {
                ExportDecl::Indirect {
                    export_name,
                    import_name,
                    module_request,
                } if *export_name == prop_sym => {
                    let raw_spec = module.sym.resolve(*module_request).unwrap_or("");
                    if is_ext_sdk(raw_spec) {
                        let imp = module.sym.resolve(*import_name).unwrap_or("");
                        emit_external_import_names(raw_spec, imp, name_rules, out);
                    }
                }
                ExportDecl::Star { module_request } => {
                    let raw_spec = module.sym.resolve(*module_request).unwrap_or("");
                    if is_ext_sdk(raw_spec) {
                        emit_external_import_names(raw_spec, prop_str, name_rules, out);
                    }
                }
                _ => {}
            }
        }
    }
}

/// Allocation-free `Op::Mov` def-chain peeler using Floyd's tortoise-and-hare
/// cycle guard (`O(steps)`, zero heap allocation).
#[inline]
pub(crate) fn peel_movs_fast(module: &Module, v: ValueId) -> ValueId {
    erek_ir::query::peel_movs(module, v)
}

fn is_this_or_lex_receiver(module: &Module, v: ValueId) -> bool {
    let v = peel_movs_fast(module, v);
    let Some(val) = module.value(v) else {
        return false;
    };
    match val.def {
        ValueDef::Param(_) => true,
        ValueDef::Inst(iid) => {
            matches!(module.inst(iid).map(|i| &i.op), Some(Op::GetLexVar { .. }))
        }
        _ => false,
    }
}

fn emit_external_import_names(
    raw_spec: &str,
    imp: &str,
    name_rules: Option<&dyn PlatformNameRules>,
    out: &mut CandBuf,
) {
    if raw_spec.is_empty() {
        return;
    }
    let spec = normalize_specifier_with_rules(raw_spec, name_rules);
    if imp.is_empty() || imp == "default" || imp == "*" {
        out.push_unique(spec.into_owned());
    } else {
        if let Some(canon) = name_rules.and_then(|r| r.canonical_import_alias(&spec, imp)) {
            out.push_unique(canon.to_owned());
        }
        out.push_unique(format!("{spec}.{imp}"));
    }
}

fn push_unique(out: &mut Vec<String>, s: String) {
    if !s.is_empty() && !out.contains(&s) {
        out.push(s);
    }
}

/// The method leaf of a call whose callee came through a `LoadProp`
/// chain: `a.pop(...)` → `"pop"`. This is the key the prototype
/// resolution path (`crate::prototype`) qualifies with the
/// receiver's family — `TryGetGlobal("a").pop` + receiver family
/// `Array` ⇒ candidate `Array.prototype.pop`. Returns `None` when the
/// callee is not a property load (bare global calls, direct calls).
pub fn call_method_leaf(module: &Module, call: &erek_ir::Inst) -> Option<Sym> {
    let Op::Call { callee, .. } = &call.op else {
        return None;
    };
    leaf_through_movs(module, *callee)
}

fn leaf_through_movs(module: &Module, value: ValueId) -> Option<Sym> {
    let v = module.value(value)?;
    let ValueDef::Inst(iid) = v.def else {
        return None;
    };
    match module.inst(iid).map(|i| &i.op)? {
        Op::LoadProp { name, .. } => return Some(*name),
        Op::Mov { .. } | Op::Phi { .. } => {}
        _ => return None,
    }
    let mut visiting = HashSet::new();
    let mut stack = vec![value];
    while let Some(cur) = stack.pop() {
        if !visiting.insert(cur) {
            continue;
        }
        let Some(cv) = module.value(cur) else {
            continue;
        };
        let ValueDef::Inst(ciid) = cv.def else {
            continue;
        };
        let Some(op) = module.inst(ciid).map(|i| &i.op) else {
            continue;
        };
        match op {
            Op::Mov { src } => stack.push(*src),
            Op::Phi { entries } => {
                for entry in entries.iter().rev() {
                    stack.push(entry.value);
                }
            }
            Op::LoadProp { name, .. } => return Some(*name),
            _ => {}
        }
    }
    None
}

/// Whether `op` is a dynamic or static call instruction (`Op::Call`, `Op::CallStatic`,
/// `Op::CallVirt`, or `Op::EtsCallByName`).
#[inline]
pub(crate) fn is_call_op(op: &Op) -> bool {
    matches!(
        op,
        Op::Call { .. } | Op::CallStatic { .. } | Op::CallVirt { .. } | Op::EtsCallByName { .. }
    )
}

/// Normalized call-site operand view across dynamic (`Op::Call`) and static
/// (`Op::CallStatic`, `Op::CallVirt`, `Op::EtsCallByName`) call instructions.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CallSiteView<'a> {
    /// Dynamic callee SSA value (`Some` for `Op::Call`, `None` for static call ops).
    pub(crate) callee_val: Option<ValueId>,
    /// Explicit receiver (`this`) operand at the call site:
    /// - `Op::Call`: `*this`
    /// - `Op::CallStatic`: `args.first()` when `!callee_fd.modifiers.contains(Modifiers::STATIC)`, else `None`
    /// - `Op::CallVirt` / `Op::EtsCallByName`: `Some(*receiver)`
    pub(crate) this_arg: Option<ValueId>,
    /// Visible source-level arguments (excluding `args[0]` implicit `this` on non-static `Op::CallStatic`).
    pub(crate) explicit_args: &'a [ValueId],
    /// Effective call kind (`Direct` for `CallStatic`/`CallVirt`, `Dynamic` for `EtsCallByName`).
    pub(crate) kind: CallKind,
    /// Whether this call instruction is a static-dialect op (`CallStatic`/`CallVirt`/`EtsCallByName`).
    pub(crate) is_static_op: bool,
}

impl<'a> CallSiteView<'a> {
    /// Project a call instruction into its normalized [`CallSiteView`].
    #[inline]
    pub(crate) fn from_inst(module: &Module, inst: &'a Inst) -> Option<Self> {
        match &inst.op {
            Op::Call {
                callee,
                this,
                args,
                kind,
            } => Some(Self {
                callee_val: Some(*callee),
                this_arg: *this,
                explicit_args: args.as_slice(),
                kind: *kind,
                is_static_op: false,
            }),
            Op::CallStatic { callee, args } => {
                let non_static = module.func(*callee).is_some_and(|fd| {
                    fd.dialect == Dialect::StaticArkTS && !fd.modifiers.contains(Modifiers::STATIC)
                });
                let (this_arg, explicit_args) = if non_static {
                    (args.first().copied(), args.get(1..).unwrap_or(&[]))
                } else {
                    (None, args.as_ref())
                };
                Some(Self {
                    callee_val: None,
                    this_arg,
                    explicit_args,
                    kind: CallKind::Direct,
                    is_static_op: true,
                })
            }
            Op::CallVirt { receiver, args, .. } => Some(Self {
                callee_val: None,
                this_arg: Some(*receiver),
                explicit_args: args.as_ref(),
                kind: CallKind::Direct,
                is_static_op: true,
            }),
            Op::EtsCallByName { receiver, args, .. } => Some(Self {
                callee_val: None,
                this_arg: Some(*receiver),
                explicit_args: args.as_ref(),
                kind: CallKind::Dynamic,
                is_static_op: true,
            }),
            _ => None,
        }
    }

    /// Receiver (`Endpoint::Base`) value at this call site, peeled through `Op::Mov`.
    #[inline]
    pub(crate) fn base_value(&self, module: &Module, inst: &Inst) -> Option<ValueId> {
        if self.is_static_op {
            self.this_arg.map(|v| peel_movs_fast(module, v))
        } else {
            call_base_value(module, inst)
        }
    }
}

/// Normalized receiver and payload arguments for an unlowered Static ArkTS 1.2
/// `std.interop` / `escompat` invocation (`#176`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct StaticInteropSpread<'a> {
    pub(crate) interop_this: Option<ValueId>,
    pub(crate) payload_args: &'a [ValueId],
    pub(crate) dual_jsruntime_invoke: bool,
}

/// Whether `arg_v` is a Static ArkTS varargs array carrier (`NewArray` or `[...` array reference).
#[inline]
pub(crate) fn is_static_interop_varargs_array(m: &Module, arg_v: ValueId) -> bool {
    let root = erek_ir::query::peel_static_carriers(m, arg_v);
    let desc = |c| m.class(c).and_then(|k| m.sym.resolve(k.descriptor));
    let arr_ty = |v| match m.value(v).map(|x| &x.ty) {
        Some(Ty::Static(StaticTy::Reference(c))) => desc(*c).is_some_and(|d| d.starts_with('[')),
        _ => false,
    };
    let is_new_arr = matches!(m.value(root).map(|v| v.def), Some(ValueDef::Inst(i))
        if matches!(m.inst(i).map(|x| &x.op), Some(Op::NewArray { .. } | Op::AllocArray { .. })));
    arr_ty(arg_v) || arr_ty(root) || is_new_arr
}

/// When `inst` is a static `std.interop` / `escompat` invocation (`ESValue.{invoke, invokeWithRecv, invokeMethod, instantiate}`,
/// `JSRuntime.{invoke, invokeDynamicFunction, instantiate}`, or `DynamicFunction.{invoke, invokeDynamic, invoke*, unsafeCall}`),
/// return its normalized [`StaticInteropSpread`].
pub(crate) fn static_interop_varargs_spread<'a>(
    module: &Module,
    inst: &'a Inst,
) -> Option<StaticInteropSpread<'a>> {
    let decl_fid = match &inst.op {
        Op::CallStatic { callee, .. } | Op::CallVirt { callee, .. } => *callee,
        _ => return None,
    };
    let decl_fd = module.func(decl_fid)?;
    if decl_fd.dialect != Dialect::StaticArkTS || !decl_fd.is_bodyless() {
        return None;
    }
    let view = CallSiteView::from_inst(module, inst)?;
    let args = view.explicit_args;
    let cls = module.class(decl_fd.class_id)?;
    let sym = |s| module.sym.resolve(s).filter(|x| !x.is_empty());
    let raw_desc = sym(cls.descriptor).or_else(|| sym(cls.name))?.trim();
    let desc = raw_desc
        .strip_prefix('L')
        .and_then(|s| s.strip_suffix(';'))
        .unwrap_or(raw_desc);
    let tail = desc
        .strip_prefix("std/interop/")
        .or_else(|| desc.strip_prefix("std.interop."))
        .or_else(|| desc.strip_prefix("escompat/"))
        .or_else(|| desc.strip_prefix("escompat."))?;
    let raw_mname = module.sym.resolve(decl_fd.name)?;
    let pre_sig = raw_mname.split(':').next().unwrap_or(raw_mname);
    let m_name = pre_sig.rsplit(['#', '.']).next().unwrap_or(pre_sig);
    let mut dual_jsruntime_invoke = false;
    let (interop_this, payload_args) = match tail.rsplit(['/', '.']).next()? {
        "ESValue" => match m_name {
            "invoke" | "instantiate" => (None, args),
            "invokeMethod" => (view.this_arg, args.get(1..).unwrap_or(&[])),
            "invokeWithRecv" => (args.first().copied(), args.get(1..).unwrap_or(&[])),
            _ => return None,
        },
        "JSRuntime" => match m_name {
            "invoke" if args.len() >= 2 => {
                dual_jsruntime_invoke = true;
                (args.first().copied(), &args[1..])
            }
            "invokeDynamicFunction" | "instantiate" => (None, args.get(1..).unwrap_or(&[])),
            _ => return None,
        },
        "DynamicFunction" if m_name == "unsafeCall" || m_name.starts_with("invoke") => (None, args),
        _ => return None,
    };
    Some(StaticInteropSpread {
        interop_this,
        payload_args,
        dual_jsruntime_invoke,
    })
}

/// Dialect-aware parameter binding layout for `callee`:
/// - `Dialect::StaticArkTS`: `STATIC` -> `(this_slot: None, formal_base: 0)`;
///   non-`STATIC` -> `(this_slot: Some(0), formal_base: 1)` when `!fd.params.is_empty()`.
/// - `Dialect::DynamicEcma`: delegates to [`erek_analysis::dataflow::param_binding`].
#[inline]
pub(crate) fn effective_param_binding(module: &Module, callee: FuncId) -> ParamBinding {
    let Some(fd) = module.func(callee) else {
        return ParamBinding::OverApproxAll;
    };
    if fd.dialect == Dialect::StaticArkTS {
        if fd.modifiers.contains(Modifiers::STATIC) {
            ParamBinding::Precise {
                this_slot: None,
                formal_base: 0,
            }
        } else if fd.params.is_empty() {
            ParamBinding::OverApproxAll
        } else {
            ParamBinding::Precise {
                this_slot: Some(0),
                formal_base: 1,
            }
        }
    } else {
        param_binding(module, callee)
    }
}

/// Resolve the interned field name [`Sym`] for `(class, field)`.
#[inline]
pub(crate) fn resolve_static_field_sym(
    module: &Module,
    class: ClassId,
    field: FieldId,
) -> Option<Sym> {
    module
        .class(class)
        .and_then(|c| c.fields.get(field.index()))
        .map(|f| f.name)
}

/// Canonicalize a static field reference `(class, field)` onto `(declaring_cid, decl_field_idx)`
/// for `TaintBase::ModuleVar(declaring_cid, decl_field_idx)` (`#67`):
/// - Walks iteratively up `super_class` (with cycle guard) and transitive `interfaces`
///   to the highest ancestor declaring `field_name` with `Modifiers::STATIC`;
/// - Unifies duplicate `EXTERNAL` stub classes against defined classes via
///   [`ModuleLinkTable::static_class_by_descriptor`].
pub(crate) fn canonical_static_field_slot(
    module: &Module,
    links: &ModuleLinkTable,
    class: ClassId,
    field: FieldId,
) -> Option<(ClassId, u32)> {
    const PARTIAL_EXT_FIELD_TAG: u32 = 0x0080_0000;
    let field_name = resolve_static_field_sym(module, class, field)?;
    let canonical_cid = |cid: ClassId| -> ClassId {
        module
            .class(cid)
            .and_then(|c| module.sym.resolve(c.descriptor))
            .and_then(|d| links.static_class_by_descriptor(d))
            .unwrap_or(cid)
    };
    let has_static_field = |cid: ClassId| -> bool {
        module.class(cid).is_some_and(|c| {
            c.fields
                .iter()
                .any(|f| f.name == field_name && f.modifiers.contains(Modifiers::STATIC))
        })
    };

    let mut decl_cid = canonical_cid(class);
    let mut found_static = has_static_field(decl_cid) || has_static_field(class);
    let mut cur = Some(class);
    let mut visited: Vec<ClassId> = Vec::new();
    while let Some(cid) = cur {
        if visited.contains(&cid) {
            break;
        }
        visited.push(cid);
        let canon = canonical_cid(cid);
        if has_static_field(canon) || has_static_field(cid) {
            decl_cid = canon;
            found_static = true;
        }
        cur = module
            .class(canon)
            .and_then(|c| c.super_class)
            .or_else(|| module.class(cid).and_then(|c| c.super_class));
    }

    if !found_static {
        let mut queue: VecDeque<ClassId> = VecDeque::new();
        let mut seen_ifaces: Vec<ClassId> = Vec::new();
        for &root_cid in &visited {
            for candidate_cid in [canonical_cid(root_cid), root_cid] {
                if let Some(cls) = module.class(candidate_cid) {
                    for &icid in &cls.interfaces {
                        if !seen_ifaces.contains(&icid) {
                            seen_ifaces.push(icid);
                            queue.push_back(icid);
                        }
                    }
                }
            }
        }
        while let Some(icid) = queue.pop_front() {
            let canon_i = canonical_cid(icid);
            if has_static_field(canon_i) || has_static_field(icid) {
                decl_cid = canon_i;
                break;
            }
            for expand_cid in [canon_i, icid] {
                if let Some(icls) = module.class(expand_cid) {
                    if let Some(sup) = icls.super_class
                        && !seen_ifaces.contains(&sup)
                    {
                        seen_ifaces.push(sup);
                        queue.push_back(sup);
                    }
                    for &sub_i in &icls.interfaces {
                        if !seen_ifaces.contains(&sub_i) {
                            seen_ifaces.push(sub_i);
                            queue.push_back(sub_i);
                        }
                    }
                }
            }
        }
    }

    let decl_cls = module.class(decl_cid)?;
    if let Some(idx) = decl_cls
        .fields
        .iter()
        .position(|f| f.name == field_name && f.modifiers.contains(Modifiers::STATIC))
        .or_else(|| decl_cls.fields.iter().position(|f| f.name == field_name))
    {
        Some((decl_cid, idx as u32))
    } else {
        Some((decl_cid, PARTIAL_EXT_FIELD_TAG | field_name.raw()))
    }
}

/// Append canonical callee name candidates for a static-dialect method
/// `(class_id, method_name, is_static, is_native)` in most-qualified-first
/// deterministic order (`N20`).
pub fn emit_static_class_method_candidates(
    module: &Module,
    class_id: ClassId,
    method_name: &str,
    is_static: bool,
    is_native: bool,
    name_rules: Option<&dyn PlatformNameRules>,
    out: &mut Vec<String>,
) {
    if method_name.is_empty() {
        return;
    }
    let Some(cls) = module.class(class_id) else {
        return;
    };
    let desc = module.sym.resolve(cls.descriptor).unwrap_or("");
    let internal = desc
        .strip_prefix('L')
        .and_then(|s| s.strip_suffix(';'))
        .unwrap_or(desc);

    if cls.role == ClassRole::Global || internal == "ETSGLOBAL" || internal.ends_with("/ETSGLOBAL")
    {
        let raw_pkg = if internal == "ETSGLOBAL" {
            ""
        } else {
            internal.strip_suffix("/ETSGLOBAL").unwrap_or(internal)
        };
        let pkg = raw_pkg.replace('/', ".");
        if !pkg.is_empty() {
            push_unique(out, format!("{pkg}.ETSGLOBAL.{method_name}"));
            push_unique(out, format!("{pkg}.{method_name}"));
        }
        push_unique(out, format!("ETSGLOBAL.{method_name}"));
        if let Some(rules) = name_rules {
            let mut scratch = Vec::new();
            rules.static_callee_candidates(desc, method_name, is_static, is_native, &mut scratch);
            for cand in scratch {
                push_unique(out, cand);
            }
        }
        push_unique(out, method_name.to_string());
    } else {
        let full = internal.replace('/', ".");
        let short = full.rsplit('.').next().unwrap_or(&full);
        if !full.is_empty() {
            push_unique(out, format!("{full}.{method_name}"));
            if short != full {
                push_unique(out, format!("{short}.{method_name}"));
            }
        }
        if let Some(rules) = name_rules {
            let mut scratch = Vec::new();
            rules.static_callee_candidates(desc, method_name, is_static, is_native, &mut scratch);
            for cand in scratch {
                push_unique(out, cand);
            }
        }
        if is_native || full.is_empty() {
            push_unique(out, method_name.to_string());
        }
    }
}

/// Fast method-leaf symbol extraction for static call ops (`Op::CallStatic`,
/// `Op::CallVirt`, `Op::EtsCallByName`).
#[inline]
pub(crate) fn static_call_method_leaf_sym(module: &Module, op: &Op) -> Option<Sym> {
    match op {
        Op::CallStatic { callee, .. } | Op::CallVirt { callee, .. } => {
            module.func(*callee).map(|fd| fd.name)
        }
        Op::EtsCallByName { method, .. } => Some(*method),
        _ => None,
    }
}

/// Resolve deterministic callee name candidates for a static call instruction
/// (`Op::CallStatic`, `Op::CallVirt`, `Op::EtsCallByName`), ordered most-qualified first.
///
/// # Performance
///
/// Standalone calls run without a pre-bound [`StaticDispatchView`], so resolving
/// virtual or named dispatch on a receiver whose static class differs from the
/// declared callee may scan `O(|Module::classes|)` when canonicalizing external
/// static record stubs and building static subtyping tables (`#146`). Full taint
/// passes ([`crate::TaintProblem`], [`crate::run_taint`]) bind
/// [`erek_analysis::callgraph::CallGraph::static_dispatch_for`] once per pass
/// instead.
pub fn static_call_name_candidates(
    module: &Module,
    inst: &Inst,
    resolved_callees: &[FuncId],
    name_rules: Option<&dyn PlatformNameRules>,
) -> Vec<String> {
    static_call_name_candidates_indexed(module, None, inst, resolved_callees, name_rules)
}

/// Indexed variant of [`static_call_name_candidates`] reusing an optional
/// [`StaticDispatchView`]'s pre-indexed [`erek_ir::ty::StaticTypeIndex`] and
/// canonical class-redirect table in `O(depth)` with zero module-wide scans (`#146`).
pub(crate) fn static_call_name_candidates_indexed(
    module: &Module,
    static_dispatch: Option<&StaticDispatchView<'_>>,
    inst: &Inst,
    resolved_callees: &[FuncId],
    name_rules: Option<&dyn PlatformNameRules>,
) -> Vec<String> {
    let mut out = Vec::new();
    match &inst.op {
        Op::CallStatic { callee, .. } => {
            let Some(fd) = module.func(*callee) else {
                return out;
            };
            let Some(method_name) = module.sym.resolve(fd.name) else {
                return out;
            };
            let is_static = fd.modifiers.contains(Modifiers::STATIC);
            let is_native = fd.modifiers.contains(Modifiers::NATIVE);
            emit_static_class_method_candidates(
                module,
                fd.class_id,
                method_name,
                is_static,
                is_native,
                name_rules,
                &mut out,
            );
        }
        Op::CallVirt {
            callee, receiver, ..
        } => {
            let Some(decl_fd) = module.func(*callee) else {
                return out;
            };
            let Some(method_name) = module.sym.resolve(decl_fd.name) else {
                return out;
            };
            let decl_cid = decl_fd.class_id;
            let decl_is_native = decl_fd.modifiers.contains(Modifiers::NATIVE);
            let recv_root = peel_movs_fast(module, *receiver);
            if let Some(Ty::Static(StaticTy::Reference(rcid))) =
                module.value(recv_root).map(|v| &v.ty)
                && *rcid != decl_cid
            {
                let r_native = decl_is_native || {
                    let resolved_on_recv = match static_dispatch {
                        Some(view) => view.resolve_virtual_method(*rcid, *callee),
                        None => resolve_static_virtual_method_on_class(module, *rcid, *callee),
                    };
                    resolved_on_recv
                        .and_then(|rf| module.func(rf))
                        .is_some_and(|rfd| rfd.modifiers.contains(Modifiers::NATIVE))
                };
                emit_static_class_method_candidates(
                    module,
                    *rcid,
                    method_name,
                    false,
                    r_native,
                    name_rules,
                    &mut out,
                );
            }
            emit_static_class_method_candidates(
                module,
                decl_cid,
                method_name,
                false,
                decl_is_native,
                name_rules,
                &mut out,
            );
        }
        Op::EtsCallByName {
            receiver,
            method,
            args,
        } => {
            let Some(method_name) = module.sym.resolve(*method) else {
                return out;
            };
            let recv_root = peel_movs_fast(module, *receiver);
            if let Some(Ty::Static(StaticTy::Reference(rcid))) =
                module.value(recv_root).map(|v| &v.ty)
            {
                let resolved_on_recv = match static_dispatch {
                    Some(view) => view.resolve_named_method(*rcid, *method, Some(args.len())),
                    None => resolve_static_named_method_on_class(
                        module,
                        *rcid,
                        *method,
                        Some(args.len()),
                    ),
                };
                let r_fd = resolved_on_recv.and_then(|rf| module.func(rf));
                let r_static = r_fd.is_some_and(|fd| fd.modifiers.contains(Modifiers::STATIC));
                let r_native = r_fd.is_some_and(|fd| fd.modifiers.contains(Modifiers::NATIVE));
                emit_static_class_method_candidates(
                    module,
                    *rcid,
                    method_name,
                    r_static,
                    r_native,
                    name_rules,
                    &mut out,
                );
            }
            for &cfid in resolved_callees {
                if let Some(cfd) = module.func(cfid) {
                    let c_static = cfd.modifiers.contains(Modifiers::STATIC);
                    let c_native = cfd.modifiers.contains(Modifiers::NATIVE);
                    emit_static_class_method_candidates(
                        module,
                        cfd.class_id,
                        method_name,
                        c_static,
                        c_native,
                        name_rules,
                        &mut out,
                    );
                }
            }
        }
        _ => {}
    }
    out
}

/// Borrowed module and pre-indexed analysis tables for unified call-site
/// candidate resolution (`#146`).
#[derive(Clone, Copy)]
pub(crate) struct CallInstCandidateCtx<'a> {
    pub(crate) module: &'a Module,
    pub(crate) links: &'a ModuleLinkTable,
    pub(crate) prop_stores: Option<&'a ClassPropStores>,
    pub(crate) static_dispatch: Option<&'a StaticDispatchView<'a>>,
    pub(crate) name_rules: Option<&'a dyn PlatformNameRules>,
}

/// Indexed variant of [`call_inst_name_candidates_with_rules`] threading an
/// optional [`StaticDispatchView`] into static-dialect virtual and named method
/// candidate resolution (`#146`).
pub(crate) fn call_inst_name_candidates_indexed(
    ctx: CallInstCandidateCtx<'_>,
    caller_func: FuncId,
    inst: &Inst,
    resolved_callees: &[FuncId],
) -> Vec<String> {
    match &inst.op {
        Op::Call { callee, .. } => callee_name_candidates_indexed_with_rules(
            ctx.module,
            ctx.links,
            ctx.prop_stores,
            ctx.name_rules,
            caller_func,
            *callee,
        ),
        Op::CallStatic { .. } | Op::CallVirt { .. } | Op::EtsCallByName { .. } => {
            static_call_name_candidates_indexed(
                ctx.module,
                ctx.static_dispatch,
                inst,
                resolved_callees,
                ctx.name_rules,
            )
        }
        _ => Vec::new(),
    }
}

/// Unified callee name candidate resolver across dynamic (`Op::Call`) and static
/// (`Op::CallStatic`, `Op::CallVirt`, `Op::EtsCallByName`) call instructions.
///
/// # Performance
///
/// Standalone calls run without a pre-bound [`StaticDispatchView`], so static
/// virtual or named call sites (`Op::CallVirt`, `Op::EtsCallByName`) may scan
/// `O(|Module::classes|)` when canonicalizing external static record stubs and
/// building static subtyping tables (`#146`). Full taint passes
/// ([`crate::TaintProblem`], [`crate::run_taint`]) bind
/// [`erek_analysis::callgraph::CallGraph::static_dispatch_for`] once per pass
/// instead.
pub fn call_inst_name_candidates_with_rules(
    module: &Module,
    links: &ModuleLinkTable,
    prop_stores: Option<&ClassPropStores>,
    name_rules: Option<&dyn PlatformNameRules>,
    caller_func: FuncId,
    inst: &Inst,
    resolved_callees: &[FuncId],
) -> Vec<String> {
    call_inst_name_candidates_indexed(
        CallInstCandidateCtx {
            module,
            links,
            prop_stores,
            static_dispatch: None,
            name_rules,
        },
        caller_func,
        inst,
        resolved_callees,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use erek_ir::function::{Block, FunctionData, Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, EsModule, ExportDecl, FuncRole, FunctionKind, ImportDecl, Modifiers,
        ModuleRecord, ModuleRecordKind, ModuleRequest,
    };
    use erek_ir::op::ModuleVarKind;
    use erek_ir::ty::Ty;
    use erek_ir::{BlockId, Const, EnvBase};

    fn emit_val(m: &mut Module, block: BlockId, op: Op) -> ValueId {
        let iid = erek_ir::InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op,
            result: Some(vid),
            block,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Any,
        });
        m.blocks[block.index()].insts.push(iid);
        vid
    }

    fn emit_void(m: &mut Module, block: BlockId, op: Op) {
        let iid = erek_ir::InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op,
            result: None,
            block,
            loc: None,
        });
        m.blocks[block.index()].insts.push(iid);
    }

    #[derive(Debug)]
    struct TestNameRules;

    impl PlatformNameRules for TestNameRules {
        fn normalize_specifier<'a>(&self, raw: &'a str) -> Cow<'a, str> {
            if let Some(rest) = raw.strip_prefix("@ext:") {
                Cow::Owned(format!("@ext.{rest}"))
            } else {
                Cow::Borrowed(raw)
            }
        }

        fn canonical_import_alias(&self, norm_spec: &str, binding: &str) -> Option<&'static str> {
            match (norm_spec, binding) {
                ("@ext.netSuite", "http") => Some("@ext.net.http"),
                _ => None,
            }
        }

        fn factory_return_type(&self, callee_cand: &str) -> Option<&'static str> {
            match callee_cand {
                "@ext.net.http.createClient" => Some("@ext.net.http.HttpClient"),
                _ => None,
            }
        }

        fn global_alias(&self, global_name: &str) -> Option<&'static str> {
            (global_name == "__erek_host_ctx__").then_some("HostContext")
        }

        fn this_prop_receiver_alias(&self, prop_leaf: &str) -> Option<&'static str> {
            (prop_leaf == "hostCtx").then_some("HostContext")
        }

        fn intrinsic_method_prefix(&self, method_leaf: &str) -> Option<&'static str> {
            (method_leaf == "observeRender").then_some("BaseView")
        }

        fn is_sdk_receiver_candidate(&self, cand: &str) -> bool {
            cand.starts_with("@ext.") || cand == "HostContext"
        }

        fn may_alias_class_prop_leaf(&self, leaf: &str) -> bool {
            leaf == "hostCtx"
        }
    }

    #[test]
    fn quick_callee_leaf_and_shared_memos_handle_multi_record_esm_and_aliased_namespaces() {
        let mut m = Module::new();

        // Class 0 (`./lib`): exports `realSecretFn` as `aliasedFn`.
        let d0 = m.sym.intern("Lapp/entry/src/lib;");
        let n0 = m.sym.intern("app/entry/src/lib");
        let s_real = m.sym.intern("realSecretFn");
        let s_alias = m.sym.intern("aliasedFn");
        let mut c0 = ClassData::new(d0, n0);
        c0.role = ClassRole::ModuleRecord;
        m.classes.push(c0);
        m.add_module_record(ModuleRecord {
            name: n0,
            owner_class: Some(ClassId::new(0)),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: Vec::new(),
                exports: vec![ExportDecl::Local {
                    export_name: s_alias,
                    local_name: s_real,
                }],
                module_requests: Vec::new(),
            }),
        });

        // Class 1 (`./entry`): `import * as libNs from './lib'` AND `import { http } from '@ext:netSuite'`.
        let d1 = m.sym.intern("Lapp/entry/src/entry;");
        let n1 = m.sym.intern("app/entry/src/entry");
        let s_req_lib = m.sym.intern("./lib");
        let s_req_http = m.sym.intern("@ext:netSuite");
        let s_http_local = m.sym.intern("http");
        let mut c1 = ClassData::new(d1, n1);
        c1.role = ClassRole::ModuleRecord;
        m.classes.push(c1);
        m.add_module_record(ModuleRecord {
            name: n1,
            owner_class: Some(ClassId::new(1)),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: vec![ImportDecl::Regular {
                    local_name: s_http_local,
                    import_name: s_http_local,
                    module_request: s_req_http,
                }],
                exports: Vec::new(),
                module_requests: vec![
                    ModuleRequest {
                        specifier: s_req_lib,
                        lazy: false,
                    },
                    ModuleRequest {
                        specifier: s_req_http,
                        lazy: false,
                    },
                ],
            }),
        });

        let b_real = erek_ir::BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let f_real = FuncId::new(m.functions.len() as u32);
        let mut fd_real = FunctionData::new(ClassId::new(0), s_real, FunctionKind::Function);
        fd_real.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        fd_real.blocks.push(b_real);
        m.functions.push(fd_real);
        m.classes[0].methods.push(f_real);
        emit_void(&mut m, b_real, Op::Return { value: None });

        let s_main = m.sym.intern("func_main_0");
        let b_m0 = erek_ir::BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let f_m0 = FuncId::new(m.functions.len() as u32);
        let mut fd_m0 = FunctionData::new(ClassId::new(0), s_main, FunctionKind::Function);
        fd_m0.role = FuncRole::ModuleInit;
        fd_m0.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        fd_m0.blocks.push(b_m0);
        m.functions.push(fd_m0);
        m.classes[0].methods.push(f_m0);
        m.module_records[0].entry_func = Some(f_m0);
        let df_real = emit_val(
            &mut m,
            b_m0,
            Op::DefineFunc {
                body: f_real,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        emit_void(
            &mut m,
            b_m0,
            Op::StoreModuleVar {
                index: 0,
                value: df_real,
            },
        );
        emit_void(&mut m, b_m0, Op::Return { value: None });

        let b_m1 = erek_ir::BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let f_m1 = FuncId::new(m.functions.len() as u32);
        let mut fd_m1 = FunctionData::new(ClassId::new(1), s_main, FunctionKind::Function);
        fd_m1.role = FuncRole::ModuleInit;
        fd_m1.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        fd_m1.blocks.push(b_m1);
        let p_this = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(2),
            ty: Ty::Any,
        });
        fd_m1.params.push(p_this);
        m.functions.push(fd_m1);
        m.classes[1].methods.push(f_m1);
        m.module_records[1].entry_func = Some(f_m1);

        let s_helper = m.sym.intern("helper");
        let s_do_work = m.sym.intern("doWork");
        let v_helper = emit_val(
            &mut m,
            b_m1,
            Op::LoadProp {
                object: p_this,
                name: s_helper,
            },
        );
        let v_do_work = emit_val(
            &mut m,
            b_m1,
            Op::LoadProp {
                object: v_helper,
                name: s_do_work,
            },
        );

        let s_create_client = m.sym.intern("createClient");
        let s_send = m.sym.intern("send");
        let v_http = emit_val(
            &mut m,
            b_m1,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::External,
            },
        );
        let v_create_client = emit_val(
            &mut m,
            b_m1,
            Op::LoadProp {
                object: v_http,
                name: s_create_client,
            },
        );
        let v_client = emit_val(
            &mut m,
            b_m1,
            Op::Call {
                callee: v_create_client,
                this: Some(v_http),
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        let v_send = emit_val(
            &mut m,
            b_m1,
            Op::LoadProp {
                object: v_client,
                name: s_send,
            },
        );

        let s_host_ctx = m.sym.intern("hostCtx");
        let v_ctx_prop = emit_val(
            &mut m,
            b_m1,
            Op::LoadProp {
                object: p_this,
                name: s_host_ctx,
            },
        );
        let s_open_session = m.sym.intern("openSession");
        let v_ctx_method = emit_val(
            &mut m,
            b_m1,
            Op::LoadProp {
                object: v_ctx_prop,
                name: s_open_session,
            },
        );

        let s_next = m.sym.intern("next");
        let phi_iid = erek_ir::InstId::new(m.insts.len() as u32);
        let phi_vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op: Op::Phi {
                entries: Vec::new(),
            },
            result: Some(phi_vid),
            block: b_m1,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(phi_iid),
            ty: Ty::Any,
        });
        m.blocks[b_m1.index()].insts.push(phi_iid);
        let v_phi_next = emit_val(
            &mut m,
            b_m1,
            Op::LoadProp {
                object: phi_vid,
                name: s_next,
            },
        );
        m.insts[phi_iid.index()].op = Op::Phi {
            entries: vec![
                erek_ir::PhiInput::normal(b_m1, v_helper),
                erek_ir::PhiInput::normal(b_m1, v_phi_next),
            ],
        };
        let v_phi_method = emit_val(
            &mut m,
            b_m1,
            Op::LoadProp {
                object: phi_vid,
                name: s_do_work,
            },
        );

        let v_lib_ns = emit_val(&mut m, b_m1, Op::GetModuleNamespace { index: 0 });
        let v_aliased_call = emit_val(
            &mut m,
            b_m1,
            Op::LoadProp {
                object: v_lib_ns,
                name: s_alias,
            },
        );
        emit_void(&mut m, b_m1, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        assert!(links.has_multi_record_esm());
        let ps = ClassPropStores::build(&m);
        let rules = TestNameRules;

        assert_eq!(
            quick_callee_leaf_sym(&m, &links, &ps, f_m1, v_do_work),
            Some(s_do_work)
        );
        assert_eq!(
            quick_callee_leaf_sym(&m, &links, &ps, f_m1, v_create_client),
            Some(s_create_client)
        );
        assert_eq!(
            quick_callee_leaf_sym(&m, &links, &ps, f_m1, v_phi_method),
            Some(s_do_work)
        );
        assert_eq!(
            quick_callee_leaf_sym_with_rules(&m, &links, &ps, Some(&rules), f_m1, v_ctx_prop),
            None
        );
        assert!(ps.ns_memo.borrow().contains_key(&(f_m1, phi_vid)));
        assert_eq!(
            quick_callee_leaf_sym(&m, &links, &ps, f_m1, v_aliased_call),
            None,
            "internal namespace member must defer to full resolution because aliasedFn -> realSecretFn"
        );

        let cands = callee_name_candidates_indexed(&m, &links, Some(&ps), f_m1, v_aliased_call);
        assert!(
            cands.iter().any(|c| c == "realSecretFn"),
            "cands: {cands:?}"
        );
        let cands_cached =
            callee_name_candidates_indexed(&m, &links, Some(&ps), f_m1, v_aliased_call);
        assert_eq!(cands, cands_cached);

        // Verify PlatformNameRules import normalization, canonical alias, factory return type,
        // and `this`-receiver alias resolution, including automatic memo invalidation on rules change.
        let send_cands = callee_name_candidates_indexed_with_rules(
            &m,
            &links,
            Some(&ps),
            Some(&rules),
            f_m1,
            v_send,
        );
        assert!(
            send_cands
                .iter()
                .any(|c| c == "@ext.net.http.HttpClient.send"),
            "send_cands: {send_cands:?}"
        );
        let ctx_cands = callee_name_candidates_indexed_with_rules(
            &m,
            &links,
            Some(&ps),
            Some(&rules),
            f_m1,
            v_ctx_method,
        );
        assert!(
            ctx_cands.iter().any(|c| c == "HostContext.openSession"),
            "ctx_cands: {ctx_cands:?}"
        );
    }

    #[test]
    fn zst_platform_name_rules_statics_never_collide_in_callee_memo() {
        #[derive(Debug)]
        struct RulesA;
        #[derive(Debug)]
        struct RulesB;

        impl PlatformNameRules for RulesA {
            fn global_alias(&self, global_name: &str) -> Option<&'static str> {
                (global_name == "HOST_G").then_some("SdkA.Service")
            }
        }

        impl PlatformNameRules for RulesB {
            fn global_alias(&self, global_name: &str) -> Option<&'static str> {
                (global_name == "HOST_G").then_some("SdkB.Service")
            }
        }

        static RULES_A: RulesA = RulesA;
        static RULES_B: RulesB = RulesB;

        let mut m = Module::new();
        let d0 = m.sym.intern("Lzst;");
        let n0 = m.sym.intern("zst");
        let s_main = m.sym.intern("func_main_0");
        let s_host_g = m.sym.intern("HOST_G");
        let s_invoke = m.sym.intern("invoke");
        m.classes.push(ClassData::new(d0, n0));
        let b0 = erek_ir::BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let f0 = FuncId::new(0);
        let mut fd = FunctionData::new(ClassId::new(0), s_main, FunctionKind::Function);
        fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        fd.blocks.push(b0);
        m.functions.push(fd);
        m.classes[0].methods.push(f0);

        let v_g = emit_val(
            &mut m,
            b0,
            Op::TryGetGlobal {
                name: s_host_g,
                default: None,
            },
        );
        let v_callee = emit_val(
            &mut m,
            b0,
            Op::LoadProp {
                object: v_g,
                name: s_invoke,
            },
        );
        emit_void(&mut m, b0, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let ps = ClassPropStores::build(&m);

        let cands_a = callee_name_candidates_indexed_with_rules(
            &m,
            &links,
            Some(&ps),
            Some(&RULES_A),
            f0,
            v_callee,
        );
        assert!(
            cands_a.iter().any(|c| c == "SdkA.Service.invoke"),
            "{cands_a:?}"
        );
        assert!(
            !cands_a.iter().any(|c| c == "SdkB.Service.invoke"),
            "{cands_a:?}"
        );

        let cands_b = callee_name_candidates_indexed_with_rules(
            &m,
            &links,
            Some(&ps),
            Some(&RULES_B),
            f0,
            v_callee,
        );
        assert!(
            cands_b.iter().any(|c| c == "SdkB.Service.invoke"),
            "{cands_b:?}"
        );
        assert!(
            !cands_b.iter().any(|c| c == "SdkA.Service.invoke"),
            "{cands_b:?}"
        );

        let cands_none =
            callee_name_candidates_indexed_with_rules(&m, &links, Some(&ps), None, f0, v_callee);
        assert_eq!(cands_none, vec!["HOST_G.invoke".to_owned()]);

        let cands_a_again = callee_name_candidates_indexed_with_rules(
            &m,
            &links,
            Some(&ps),
            Some(&RULES_A),
            f0,
            v_callee,
        );
        assert_eq!(cands_a_again, cands_a);
    }

    #[test]
    fn global_alias_cow_resolves_owned_synthetic_prefixes_on_try_get_global_and_global_object() {
        #[derive(Debug)]
        struct OwnedBridgeRules;

        impl PlatformNameRules for OwnedBridgeRules {
            fn global_alias_cow(&self, global_name: &str) -> Option<Cow<'static, str>> {
                global_name
                    .strip_prefix("__synth_tm_")
                    .map(|rest| Cow::Owned(format!("ExtBridge.{rest}")))
            }
        }

        static OWNED_RULES: OwnedBridgeRules = OwnedBridgeRules;

        let mut m = Module::new();
        let d0 = m.sym.intern("Lowned_alias;");
        let n0 = m.sym.intern("owned_alias");
        let s_entry = m.sym.intern("entry");
        let s_synth = m.sym.intern("__synth_tm_Foo");
        let s_open = m.sym.intern("openLink");
        m.classes.push(ClassData::new(d0, n0));
        let b0 = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let f0 = FuncId::new(0);
        let mut fd = FunctionData::new(ClassId::new(0), s_entry, FunctionKind::Function);
        fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        fd.blocks.push(b0);
        m.functions.push(fd);
        m.classes[0].methods.push(f0);

        let v_try = emit_val(
            &mut m,
            b0,
            Op::TryGetGlobal {
                name: s_synth,
                default: None,
            },
        );
        let v_try_method = emit_val(
            &mut m,
            b0,
            Op::LoadProp {
                object: v_try,
                name: s_open,
            },
        );
        let v_gobj = emit_val(&mut m, b0, Op::LoadGlobalObject);
        let v_gobj_prop = emit_val(
            &mut m,
            b0,
            Op::LoadProp {
                object: v_gobj,
                name: s_synth,
            },
        );
        let v_gobj_method = emit_val(
            &mut m,
            b0,
            Op::LoadProp {
                object: v_gobj_prop,
                name: s_open,
            },
        );
        emit_void(&mut m, b0, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let ps = ClassPropStores::build(&m);

        assert_eq!(
            quick_callee_leaf_sym_with_rules(&m, &links, &ps, Some(&OWNED_RULES), f0, v_try),
            None
        );
        assert_eq!(
            quick_callee_leaf_sym_with_rules(&m, &links, &ps, Some(&OWNED_RULES), f0, v_gobj_prop),
            None
        );
        assert_eq!(
            quick_callee_leaf_sym_with_rules(&m, &links, &ps, Some(&OWNED_RULES), f0, v_try_method),
            Some(s_open)
        );

        let cands_try = callee_name_candidates_indexed_with_rules(
            &m,
            &links,
            Some(&ps),
            Some(&OWNED_RULES),
            f0,
            v_try_method,
        );
        assert_eq!(cands_try, vec!["ExtBridge.Foo.openLink".to_owned()]);

        let cands_gobj = callee_name_candidates_indexed_with_rules(
            &m,
            &links,
            Some(&ps),
            Some(&OWNED_RULES),
            f0,
            v_gobj_method,
        );
        assert_eq!(cands_gobj, vec!["ExtBridge.Foo.openLink".to_owned()]);
    }

    #[test]
    fn property_return_type_resolves_direct_and_field_stored_sdk_handles() {
        #[derive(Debug)]
        struct PropHandleRules;

        impl PlatformNameRules for PropHandleRules {
            fn this_prop_receiver_alias(&self, prop_leaf: &str) -> Option<&'static str> {
                match prop_leaf {
                    "context" => Some("HostContext"),
                    "shortcutHub" => Some("HostContext.eventHub"),
                    _ => None,
                }
            }

            fn property_return_type(&self, qualified_prop: &str) -> Option<&'static str> {
                match qualified_prop {
                    "HostContext.eventHub" | "@sdk.app.HostContext.eventHub" => {
                        Some("@sdk.app.common.EventHub")
                    }
                    _ => None,
                }
            }

            fn is_sdk_receiver_candidate(&self, cand: &str) -> bool {
                cand.starts_with("@sdk.") || cand == "HostContext"
            }
        }

        static PROP_RULES: PropHandleRules = PropHandleRules;

        let mut m = Module::new();
        let d0 = m.sym.intern("LAbilityPage;");
        let n0 = m.sym.intern("AbilityPage");
        let s_init = m.sym.intern("onCreate");
        let s_send = m.sym.intern("sendTelemetry");
        let s_context = m.sym.intern("context");
        let s_shortcut = m.sym.intern("shortcutHub");
        let s_event_hub = m.sym.intern("eventHub");
        let s_hub = m.sym.intern("hub");
        let s_emit = m.sym.intern("emit");
        m.classes.push(ClassData::new(d0, n0));

        // Method 0 (`onCreate`): `this.context.eventHub.emit(...)` and `this.hub = this.context.eventHub`.
        let b_init = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let f_init = FuncId::new(m.functions.len() as u32);
        let mut fd_init = FunctionData::new(ClassId::new(0), s_init, FunctionKind::Function);
        fd_init.modifiers = Modifiers::PUBLIC;
        fd_init.blocks.push(b_init);
        for i in 0..3 {
            let pv = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(i),
                ty: Ty::Any,
            });
            fd_init.params.push(pv);
        }
        let this_init = fd_init.params[2];
        m.functions.push(fd_init);
        m.classes[0].methods.push(f_init);

        let v_ctx = emit_val(
            &mut m,
            b_init,
            Op::LoadProp {
                object: this_init,
                name: s_context,
            },
        );
        let v_event_hub = emit_val(
            &mut m,
            b_init,
            Op::LoadProp {
                object: v_ctx,
                name: s_event_hub,
            },
        );
        let v_direct_emit = emit_val(
            &mut m,
            b_init,
            Op::LoadProp {
                object: v_event_hub,
                name: s_emit,
            },
        );
        emit_void(
            &mut m,
            b_init,
            Op::StoreProp {
                object: this_init,
                name: s_hub,
                value: v_event_hub,
            },
        );
        let v_shortcut_hub = emit_val(
            &mut m,
            b_init,
            Op::LoadProp {
                object: this_init,
                name: s_shortcut,
            },
        );
        let v_shortcut_emit = emit_val(
            &mut m,
            b_init,
            Op::LoadProp {
                object: v_shortcut_hub,
                name: s_emit,
            },
        );
        emit_void(&mut m, b_init, Op::Return { value: None });

        // Method 1 (`sendTelemetry`): `this.hub.emit(...)`.
        let b_send = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let f_send = FuncId::new(m.functions.len() as u32);
        let mut fd_send = FunctionData::new(ClassId::new(0), s_send, FunctionKind::Function);
        fd_send.modifiers = Modifiers::PUBLIC;
        fd_send.blocks.push(b_send);
        for i in 0..3 {
            let pv = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(i),
                ty: Ty::Any,
            });
            fd_send.params.push(pv);
        }
        let this_send = fd_send.params[2];
        m.functions.push(fd_send);
        m.classes[0].methods.push(f_send);

        let v_stored_hub = emit_val(
            &mut m,
            b_send,
            Op::LoadProp {
                object: this_send,
                name: s_hub,
            },
        );
        let v_stored_emit = emit_val(
            &mut m,
            b_send,
            Op::LoadProp {
                object: v_stored_hub,
                name: s_emit,
            },
        );
        emit_void(&mut m, b_send, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let ps = ClassPropStores::build(&m);

        let direct_cands = callee_name_candidates_indexed_with_rules(
            &m,
            &links,
            Some(&ps),
            Some(&PROP_RULES),
            f_init,
            v_direct_emit,
        );
        assert!(
            direct_cands.contains(&"HostContext.eventHub.emit".to_owned()),
            "direct_cands must preserve existing qualified candidate: {direct_cands:?}"
        );
        assert!(
            direct_cands.contains(&"@sdk.app.common.EventHub.emit".to_owned()),
            "direct_cands must include property_return_type handle: {direct_cands:?}"
        );

        let shortcut_cands = callee_name_candidates_indexed_with_rules(
            &m,
            &links,
            Some(&ps),
            Some(&PROP_RULES),
            f_init,
            v_shortcut_emit,
        );
        assert!(
            shortcut_cands.contains(&"@sdk.app.common.EventHub.emit".to_owned()),
            "this_prop_receiver_alias + property_return_type must chain: {shortcut_cands:?}"
        );

        let stored_cands = callee_name_candidates_indexed_with_rules(
            &m,
            &links,
            Some(&ps),
            Some(&PROP_RULES),
            f_send,
            v_stored_emit,
        );
        assert!(
            stored_cands.contains(&"@sdk.app.common.EventHub.emit".to_owned()),
            "this.hub = this.context.eventHub must propagate SDK handle across methods: {stored_cands:?}"
        );
    }

    #[test]
    fn factory_return_type_propagates_to_callbacks_override_formals_and_promise_then() {
        #[derive(Debug)]
        struct FactoryHandleRules;

        impl PlatformNameRules for FactoryHandleRules {
            fn factory_return_type(&self, callee_cand: &str) -> Option<&'static str> {
                match callee_cand {
                    "@sdk.data.relationalStore.getRdbStore" => {
                        Some("@sdk.data.relationalStore.RdbStore")
                    }
                    "@sdk.custom.openWithMeta" => Some("@sdk.custom.Session"),
                    "@sdk.watcher.createWatcher" => Some("@sdk.watcher.Watcher"),
                    _ => None,
                }
            }

            fn factory_callback_payload_formal(
                &self,
                callee_cand: &str,
                declared_visible_formals: usize,
            ) -> CallbackPayloadSlot {
                if callee_cand == "@sdk.watcher.createWatcher" {
                    CallbackPayloadSlot::None
                } else if callee_cand == "@sdk.custom.openWithMeta" && declared_visible_formals == 2
                {
                    CallbackPayloadSlot::Formal(0)
                } else {
                    CallbackPayloadSlot::Unknown
                }
            }

            fn is_sdk_receiver_candidate(&self, cand: &str) -> bool {
                cand.starts_with("@sdk.")
            }
        }

        #[derive(Debug)]
        struct EmptyFactoryRules;
        impl PlatformNameRules for EmptyFactoryRules {}

        static FACTORY_RULES: FactoryHandleRules = FactoryHandleRules;
        static EMPTY_RULES: EmptyFactoryRules = EmptyFactoryRules;

        let mut m = Module::new();
        let d0 = m.sym.intern("Ldb_mod;");
        let n0 = m.sym.intern("db_mod");
        let s_req_rdb = m.sym.intern("@sdk.data.relationalStore");
        let s_req_cust = m.sym.intern("@sdk.custom");
        let s_get_store = m.sym.intern("getRdbStore");
        let s_open_meta = m.sym.intern("openWithMeta");
        let s_exec = m.sym.intern("exec");
        let s_then = m.sym.intern("then");
        let mut c0 = ClassData::new(d0, n0);
        c0.role = ClassRole::ModuleRecord;
        m.classes.push(c0);
        m.add_module_record(ModuleRecord {
            name: n0,
            owner_class: Some(ClassId::new(0)),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: vec![
                    ImportDecl::Regular {
                        local_name: s_get_store,
                        import_name: s_get_store,
                        module_request: s_req_rdb,
                    },
                    ImportDecl::Regular {
                        local_name: s_open_meta,
                        import_name: s_open_meta,
                        module_request: s_req_cust,
                    },
                ],
                exports: Vec::new(),
                module_requests: vec![
                    ModuleRequest {
                        specifier: s_req_rdb,
                        lazy: false,
                    },
                    ModuleRequest {
                        specifier: s_req_cust,
                        lazy: false,
                    },
                ],
            }),
        });

        let add_arrow = |m: &mut Module, name: &str, visible_formals: u16| -> (FuncId, BlockId) {
            let sym = m.sym.intern(name);
            let bid = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            let fid = FuncId::new(m.functions.len() as u32);
            let mut fd = FunctionData::new(ClassId::new(0), sym, FunctionKind::Arrow);
            fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
            fd.blocks.push(bid);
            for i in 0..(3 + visible_formals) {
                let pv = ValueId::new(m.values.len() as u32);
                m.values.push(Value {
                    def: ValueDef::Param(i),
                    ty: Ty::Any,
                });
                fd.params.push(pv);
            }
            m.functions.push(fd);
            m.classes[0].methods.push(fid);
            (fid, bid)
        };

        // 1. 2-arg AsyncCallback `(err, db) => db.exec(...)` (emitted BEFORE `func_main_0`).
        let (f_async_cb, b_async) = add_arrow(&mut m, "cb_async", 2);
        let p_async_err = m.functions[f_async_cb.index()].params[3];
        let p_async_db = m.functions[f_async_cb.index()].params[4];
        let v_err_exec = emit_val(
            &mut m,
            b_async,
            Op::LoadProp {
                object: p_async_err,
                name: s_exec,
            },
        );
        let v_async_db_exec = emit_val(
            &mut m,
            b_async,
            Op::LoadProp {
                object: p_async_db,
                name: s_exec,
            },
        );
        emit_void(&mut m, b_async, Op::Return { value: None });

        // 2. 1-arg callback `(db) => db.exec(...)`.
        let (f_one_cb, b_one) = add_arrow(&mut m, "cb_one", 1);
        let p_one_db = m.functions[f_one_cb.index()].params[3];
        let v_one_db_exec = emit_val(
            &mut m,
            b_one,
            Op::LoadProp {
                object: p_one_db,
                name: s_exec,
            },
        );
        emit_void(&mut m, b_one, Op::Return { value: None });

        // 3. Explicit `factory_callback_payload_formal -> Some(0)` override `(sess, meta) => sess.exec(...)`.
        let (f_ovr_cb, b_ovr) = add_arrow(&mut m, "cb_ovr", 2);
        let p_ovr_sess = m.functions[f_ovr_cb.index()].params[3];
        let p_ovr_meta = m.functions[f_ovr_cb.index()].params[4];
        let v_ovr_sess_exec = emit_val(
            &mut m,
            b_ovr,
            Op::LoadProp {
                object: p_ovr_sess,
                name: s_exec,
            },
        );
        let v_ovr_meta_exec = emit_val(
            &mut m,
            b_ovr,
            Op::LoadProp {
                object: p_ovr_meta,
                name: s_exec,
            },
        );
        emit_void(&mut m, b_ovr, Op::Return { value: None });

        // 4. Promise `.then(onFulfilled, onRejected)` callbacks.
        let (f_then_ok, b_tok) = add_arrow(&mut m, "cb_then_ok", 1);
        let p_then_db = m.functions[f_then_ok.index()].params[3];
        let v_then_db_exec = emit_val(
            &mut m,
            b_tok,
            Op::LoadProp {
                object: p_then_db,
                name: s_exec,
            },
        );
        emit_void(&mut m, b_tok, Op::Return { value: None });

        let (f_then_rej, b_trej) = add_arrow(&mut m, "cb_then_rej", 1);
        let p_then_err = m.functions[f_then_rej.index()].params[3];
        let v_then_err_exec = emit_val(
            &mut m,
            b_trej,
            Op::LoadProp {
                object: p_then_err,
                name: s_exec,
            },
        );
        emit_void(&mut m, b_trej, Op::Return { value: None });

        // 5. `func_main_0` invoking all 4 factory shapes.
        let (f_main, b_main) = add_arrow(&mut m, "func_main_0", 0);
        m.functions[f_main.index()].role = FuncRole::ModuleInit;
        m.module_records[0].entry_func = Some(f_main);
        let v_get_store = emit_val(
            &mut m,
            b_main,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::External,
            },
        );
        let v_open_meta = emit_val(
            &mut m,
            b_main,
            Op::LoadModuleVar {
                index: 1,
                kind: ModuleVarKind::External,
            },
        );
        let df_async = emit_val(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: f_async_cb,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 2,
            },
        );
        let cl_async = emit_val(&mut m, b_main, Op::AllocClosure { func: df_async });
        emit_void(
            &mut m,
            b_main,
            Op::Call {
                callee: v_get_store,
                this: None,
                args: vec![cl_async],
                kind: CallKind::Dynamic,
            },
        );

        let df_one = emit_val(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: f_one_cb,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        emit_void(
            &mut m,
            b_main,
            Op::Call {
                callee: v_get_store,
                this: None,
                args: vec![df_one],
                kind: CallKind::Dynamic,
            },
        );

        let df_ovr = emit_val(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: f_ovr_cb,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 2,
            },
        );
        emit_void(
            &mut m,
            b_main,
            Op::Call {
                callee: v_open_meta,
                this: None,
                args: vec![df_ovr],
                kind: CallKind::Dynamic,
            },
        );

        let v_prom = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: v_get_store,
                this: None,
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        let v_prom_then = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: v_prom,
                name: s_then,
            },
        );
        let v_prom_then_mov = emit_val(&mut m, b_main, Op::Mov { src: v_prom_then });
        let df_tok = emit_val(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: f_then_ok,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let df_trej = emit_val(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: f_then_rej,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        emit_void(
            &mut m,
            b_main,
            Op::Call {
                callee: v_prom_then_mov,
                this: Some(v_prom),
                args: vec![df_tok, df_trej],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let ps = ClassPropStores::build(&m);

        assert_eq!(
            callee_name_candidates_indexed_with_rules(
                &m,
                &links,
                Some(&ps),
                Some(&FACTORY_RULES),
                f_async_cb,
                v_async_db_exec,
            ),
            vec!["@sdk.data.relationalStore.RdbStore.exec".to_owned()],
        );
        assert!(
            callee_name_candidates_indexed_with_rules(
                &m,
                &links,
                Some(&ps),
                Some(&FACTORY_RULES),
                f_async_cb,
                v_err_exec,
            )
            .is_empty(),
            "AsyncCallback formal 0 (`err`) must not receive SDK handle"
        );
        assert_eq!(
            callee_name_candidates_indexed_with_rules(
                &m,
                &links,
                Some(&ps),
                Some(&FACTORY_RULES),
                f_one_cb,
                v_one_db_exec,
            ),
            vec!["@sdk.data.relationalStore.RdbStore.exec".to_owned()],
        );
        assert_eq!(
            callee_name_candidates_indexed_with_rules(
                &m,
                &links,
                Some(&ps),
                Some(&FACTORY_RULES),
                f_ovr_cb,
                v_ovr_sess_exec,
            ),
            vec!["@sdk.custom.Session.exec".to_owned()],
        );
        assert!(
            callee_name_candidates_indexed_with_rules(
                &m,
                &links,
                Some(&ps),
                Some(&FACTORY_RULES),
                f_ovr_cb,
                v_ovr_meta_exec,
            )
            .is_empty(),
            "overridden payload formal 0 must leave formal 1 unbound"
        );
        assert_eq!(
            callee_name_candidates_indexed_with_rules(
                &m,
                &links,
                Some(&ps),
                Some(&FACTORY_RULES),
                f_then_ok,
                v_then_db_exec,
            ),
            vec!["@sdk.data.relationalStore.RdbStore.exec".to_owned()],
        );
        assert!(
            callee_name_candidates_indexed_with_rules(
                &m,
                &links,
                Some(&ps),
                Some(&FACTORY_RULES),
                f_then_rej,
                v_then_err_exec,
            )
            .is_empty(),
            "Promise .then onRejected (`args[1]`) must not receive SDK handle"
        );

        // Unindexed convenience entry point also resolves callback handle params.
        assert_eq!(
            callee_name_candidates_with_rules(&m, v_then_db_exec, Some(&FACTORY_RULES)),
            vec!["@sdk.data.relationalStore.RdbStore.exec".to_owned()],
        );

        // Switching `PlatformNameRules` on the same `ClassPropStores` resets `param_sdk_receivers`.
        assert!(
            callee_name_candidates_indexed_with_rules(
                &m,
                &links,
                Some(&ps),
                Some(&EMPTY_RULES),
                f_then_ok,
                v_then_db_exec,
            )
            .is_empty(),
            "sync_rules_memo must reset param_sdk_receivers when rules change"
        );
    }

    #[test]
    fn callback_payload_slot_none_and_six_hop_dirty_caller_propagation() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct MultiHopRules;

        static BYSTANDER_QUERIES: AtomicUsize = AtomicUsize::new(0);

        impl PlatformNameRules for MultiHopRules {
            fn factory_return_type(&self, callee_cand: &str) -> Option<&'static str> {
                if callee_cand == "bystanderGlobal.noopFactory" {
                    BYSTANDER_QUERIES.fetch_add(1, Ordering::Relaxed);
                    return None;
                }
                match callee_cand {
                    "@sdk.hop.open0" => Some("@sdk.hop.H0"),
                    "@sdk.hop.H0.open1" => Some("@sdk.hop.H1"),
                    "@sdk.hop.H1.open2" => Some("@sdk.hop.H2"),
                    "@sdk.hop.H2.open3" => Some("@sdk.hop.H3"),
                    "@sdk.hop.H3.open4" => Some("@sdk.hop.H4"),
                    "@sdk.hop.H4.open5" => Some("@sdk.hop.H5"),
                    "@sdk.watcher.createWatcher" => Some("@sdk.watcher.Watcher"),
                    _ => None,
                }
            }

            fn factory_callback_payload_formal(
                &self,
                callee_cand: &str,
                declared_visible_formals: usize,
            ) -> CallbackPayloadSlot {
                if callee_cand == "@sdk.watcher.createWatcher" {
                    CallbackPayloadSlot::None
                } else if callee_cand == "@sdk.hop.H1.open2" && declared_visible_formals == 2 {
                    CallbackPayloadSlot::Formal(0)
                } else {
                    CallbackPayloadSlot::Unknown
                }
            }

            fn is_sdk_receiver_candidate(&self, cand: &str) -> bool {
                cand.starts_with("@sdk.")
            }
        }

        static MULTI_RULES: MultiHopRules = MultiHopRules;
        BYSTANDER_QUERIES.store(0, Ordering::Relaxed);

        let mut m = Module::new();
        let d_main = m.sym.intern("Lhop_mod;");
        let n_main = m.sym.intern("hop_mod");
        let mut c_main = ClassData::new(d_main, n_main);
        c_main.role = ClassRole::ModuleRecord;
        m.classes.push(c_main);

        // Separate bystander class so dirty-class invalidation on `ClassId(0)` leaves
        // `ClassId(1)` clean after round 0.
        let d_bys = m.sym.intern("Lbystander_mod;");
        let n_bys = m.sym.intern("bystander_mod");
        let mut c_bys = ClassData::new(d_bys, n_bys);
        c_bys.role = ClassRole::ModuleRecord;
        m.classes.push(c_bys);

        let s_req_hop = m.sym.intern("@sdk.hop");
        let s_req_watch = m.sym.intern("@sdk.watcher");
        let s_open0 = m.sym.intern("open0");
        let s_create_watcher = m.sym.intern("createWatcher");
        m.add_module_record(ModuleRecord {
            name: n_main,
            owner_class: Some(ClassId::new(0)),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: vec![
                    ImportDecl::Regular {
                        local_name: s_open0,
                        import_name: s_open0,
                        module_request: s_req_hop,
                    },
                    ImportDecl::Regular {
                        local_name: s_create_watcher,
                        import_name: s_create_watcher,
                        module_request: s_req_watch,
                    },
                ],
                exports: Vec::new(),
                module_requests: vec![
                    ModuleRequest {
                        specifier: s_req_hop,
                        lazy: false,
                    },
                    ModuleRequest {
                        specifier: s_req_watch,
                        lazy: false,
                    },
                ],
            }),
        });

        let add_fn_in =
            |m: &mut Module, cid: ClassId, name: &str, visible_formals: u16| -> (FuncId, BlockId) {
                let sym = m.sym.intern(name);
                let bid = BlockId::new(m.blocks.len() as u32);
                m.blocks.push(Block::default());
                let fid = FuncId::new(m.functions.len() as u32);
                let mut fd = FunctionData::new(cid, sym, FunctionKind::Arrow);
                fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
                fd.blocks.push(bid);
                for i in 0..(3 + visible_formals) {
                    let pv = ValueId::new(m.values.len() as u32);
                    m.values.push(Value {
                        def: ValueDef::Param(i),
                        ty: Ty::Any,
                    });
                    fd.params.push(pv);
                }
                m.functions.push(fd);
                m.classes[cid.index()].methods.push(fid);
                (fid, bid)
            };

        let s_open1 = m.sym.intern("open1");
        let s_open2 = m.sym.intern("open2");
        let s_open3 = m.sym.intern("open3");
        let s_open4 = m.sym.intern("open4");
        let s_open5 = m.sym.intern("open5");
        let s_finish = m.sym.intern("finish");
        let s_start = m.sym.intern("start");
        let s_bystander_glob = m.sym.intern("bystanderGlobal");
        let s_noop_factory = m.sym.intern("noopFactory");

        // Unrelated bystander function in `ClassId(1)` with a trailing callback site.
        let (f_bys_cb, b_bys_cb) = add_fn_in(&mut m, ClassId::new(1), "cb_bystander", 1);
        emit_void(&mut m, b_bys_cb, Op::Return { value: None });
        let (_f_bys_caller, b_bys) = add_fn_in(&mut m, ClassId::new(1), "bystander_caller", 0);
        let v_bg = emit_val(
            &mut m,
            b_bys,
            Op::TryGetGlobal {
                name: s_bystander_glob,
                default: None,
            },
        );
        let v_nf = emit_val(
            &mut m,
            b_bys,
            Op::LoadProp {
                object: v_bg,
                name: s_noop_factory,
            },
        );
        let df_bys_cb = emit_val(
            &mut m,
            b_bys,
            Op::DefineFunc {
                body: f_bys_cb,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        emit_void(
            &mut m,
            b_bys,
            Op::Call {
                callee: v_nf,
                this: Some(v_bg),
                args: vec![df_bys_cb],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b_bys, Op::Return { value: None });

        // Watcher listener callback `(evt, extra) => evt.start()` — `CallbackPayloadSlot::None`
        // must suppress binding `@sdk.watcher.Watcher` onto both `evt` and `extra`!
        let (f_watch_cb, b_watch_cb) = add_fn_in(&mut m, ClassId::new(0), "cb_watcher_evt", 2);
        let p_evt0 = m.functions[f_watch_cb.index()].params[3];
        let p_evt1 = m.functions[f_watch_cb.index()].params[4];
        let v_evt0_start = emit_val(
            &mut m,
            b_watch_cb,
            Op::LoadProp {
                object: p_evt0,
                name: s_start,
            },
        );
        let v_evt1_start = emit_val(
            &mut m,
            b_watch_cb,
            Op::LoadProp {
                object: p_evt1,
                name: s_start,
            },
        );
        emit_void(&mut m, b_watch_cb, Op::Return { value: None });

        // 6-hop callback chain: cb5 <- cb4 <- cb3 <- cb2 <- cb1 <- cb0 <- func_main_0
        // (emitted bottom-up so reverse order requires 6 fixed-point rounds > old cap 4).
        let (f_cb5, b_cb5) = add_fn_in(&mut m, ClassId::new(0), "cb5", 1);
        let p_h5 = m.functions[f_cb5.index()].params[3];
        let v_h5_finish = emit_val(
            &mut m,
            b_cb5,
            Op::LoadProp {
                object: p_h5,
                name: s_finish,
            },
        );
        emit_void(&mut m, b_cb5, Op::Return { value: None });

        let emit_hop = |m: &mut Module,
                        cb_name: &str,
                        visible: u16,
                        param_slot: usize,
                        method_sym: Sym,
                        next_cb: FuncId|
         -> FuncId {
            let (fid, bid) = add_fn_in(m, ClassId::new(0), cb_name, visible);
            let p_h = m.functions[fid.index()].params[3 + param_slot];
            let v_open = emit_val(
                m,
                bid,
                Op::LoadProp {
                    object: p_h,
                    name: method_sym,
                },
            );
            let df_next = emit_val(
                m,
                bid,
                Op::DefineFunc {
                    body: next_cb,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 1,
                },
            );
            emit_void(
                m,
                bid,
                Op::Call {
                    callee: v_open,
                    this: Some(p_h),
                    args: vec![df_next],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(m, bid, Op::Return { value: None });
            fid
        };

        let f_cb4 = emit_hop(&mut m, "cb4", 1, 0, s_open5, f_cb5);
        let f_cb3 = emit_hop(&mut m, "cb3", 2, 1, s_open4, f_cb4);
        // `H1.open2` uses `CallbackPayloadSlot::Formal(0)` on a 2-arg callback:
        let f_cb2 = emit_hop(&mut m, "cb2", 2, 0, s_open3, f_cb3);
        let f_cb1 = emit_hop(&mut m, "cb1", 1, 0, s_open2, f_cb2);
        let f_cb0 = emit_hop(&mut m, "cb0", 2, 1, s_open1, f_cb1);

        let (f_main, b_main) = add_fn_in(&mut m, ClassId::new(0), "func_main_0", 0);
        m.functions[f_main.index()].role = FuncRole::ModuleInit;
        m.module_records[0].entry_func = Some(f_main);

        let v_open0 = emit_val(
            &mut m,
            b_main,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::External,
            },
        );
        let df_cb0 = emit_val(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: f_cb0,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 2,
            },
        );
        emit_void(
            &mut m,
            b_main,
            Op::Call {
                callee: v_open0,
                this: None,
                args: vec![df_cb0],
                kind: CallKind::Dynamic,
            },
        );

        let v_cw = emit_val(
            &mut m,
            b_main,
            Op::LoadModuleVar {
                index: 1,
                kind: ModuleVarKind::External,
            },
        );
        let df_wcb = emit_val(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: f_watch_cb,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 2,
            },
        );
        let v_watcher = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: v_cw,
                this: None,
                args: vec![df_wcb],
                kind: CallKind::Dynamic,
            },
        );
        let v_watcher_start = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: v_watcher,
                name: s_start,
            },
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let ps = ClassPropStores::build(&m);

        // 1. Direct return value of `createWatcher(cb)` still resolves to `@sdk.watcher.Watcher`.
        assert_eq!(
            callee_name_candidates_indexed_with_rules(
                &m,
                &links,
                Some(&ps),
                Some(&MULTI_RULES),
                f_main,
                v_watcher_start,
            ),
            vec!["@sdk.watcher.Watcher.start".to_owned()],
        );

        // 2. `CallbackPayloadSlot::None` suppresses binding on trailing listener callback formals.
        assert!(
            callee_name_candidates_indexed_with_rules(
                &m,
                &links,
                Some(&ps),
                Some(&MULTI_RULES),
                f_watch_cb,
                v_evt0_start,
            )
            .is_empty(),
            "CallbackPayloadSlot::None must suppress binding on formal 0"
        );
        assert!(
            callee_name_candidates_indexed_with_rules(
                &m,
                &links,
                Some(&ps),
                Some(&MULTI_RULES),
                f_watch_cb,
                v_evt1_start,
            )
            .is_empty(),
            "CallbackPayloadSlot::None must suppress binding on formal 1"
        );

        // 3. 6-hop nested callback chain resolves cleanly across `Formal` and `Unknown` slots.
        assert_eq!(
            callee_name_candidates_indexed_with_rules(
                &m,
                &links,
                Some(&ps),
                Some(&MULTI_RULES),
                f_cb5,
                v_h5_finish,
            ),
            vec!["@sdk.hop.H5.finish".to_owned()],
        );

        // 4. Incremental dirty-caller tracking evaluated the clean bystander caller ONLY in round 0!
        assert_eq!(
            BYSTANDER_QUERIES.load(Ordering::Relaxed),
            1,
            "non-dirty bystander caller must be inspected only in round 0"
        );
    }

    #[test]
    fn same_record_sibling_define_class_disambiguation_and_non_this_param_isolation() {
        #[derive(Debug)]
        struct SiblingRules;

        impl PlatformNameRules for SiblingRules {
            fn factory_return_type(&self, callee_cand: &str) -> Option<&'static str> {
                match callee_cand {
                    "sdkA.createClient" => Some("@ext.net.ClientA"),
                    "sdkB.createClient" => Some("@ext.net.ClientB"),
                    _ => None,
                }
            }

            fn is_sdk_receiver_candidate(&self, cand: &str) -> bool {
                cand.starts_with("@ext.")
            }
        }

        static SIB_RULES: SiblingRules = SiblingRules;

        let mut m = Module::new();
        let d0 = m.sym.intern("Lsame_rec;");
        let n0 = m.sym.intern("same_rec");
        let mut c0 = ClassData::new(d0, n0);
        c0.role = ClassRole::ModuleRecord;
        m.classes.push(c0);

        let make_fn = |m: &mut Module, name: &str, visible_formals: u16| -> (FuncId, BlockId) {
            let sym = m.sym.intern(name);
            let bid = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            let fid = FuncId::new(m.functions.len() as u32);
            let mut fd = FunctionData::new(ClassId::new(0), sym, FunctionKind::Function);
            fd.modifiers = Modifiers::PUBLIC;
            fd.blocks.push(bid);
            for i in 0..(3 + visible_formals) {
                let pv = ValueId::new(m.values.len() as u32);
                m.values.push(Value {
                    def: ValueDef::Param(i),
                    ty: Ty::Any,
                });
                fd.params.push(pv);
            }
            m.functions.push(fd);
            m.classes[0].methods.push(fid);
            (fid, bid)
        };

        let s_sdk_a = m.sym.intern("sdkA");
        let s_sdk_b = m.sym.intern("sdkB");
        let s_create = m.sym.intern("createClient");
        let s_a = m.sym.intern("a");
        let s_f = m.sym.intern("f");
        let s_send = m.sym.intern("send");
        let s_method_a = m.sym.intern("runA");
        let s_method_b = m.sym.intern("runB");

        let (f_direct, b_direct) = make_fn(&mut m, "directCallable", 0);
        emit_void(&mut m, b_direct, Op::Return { value: None });

        // ClassA: stores `this.a = sdkA.createClient()` and `this.f = directCallable`.
        let (f_ctor_a, b_ctor_a) = make_fn(&mut m, "ClassA_ctor", 0);
        let this_ctor_a = m.functions[f_ctor_a.index()].params[2];
        let v_ga = emit_val(
            &mut m,
            b_ctor_a,
            Op::TryGetGlobal {
                name: s_sdk_a,
                default: None,
            },
        );
        let v_ca_fn = emit_val(
            &mut m,
            b_ctor_a,
            Op::LoadProp {
                object: v_ga,
                name: s_create,
            },
        );
        let v_client_a = emit_val(
            &mut m,
            b_ctor_a,
            Op::Call {
                callee: v_ca_fn,
                this: Some(v_ga),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        emit_void(
            &mut m,
            b_ctor_a,
            Op::StoreProp {
                object: this_ctor_a,
                name: s_a,
                value: v_client_a,
            },
        );
        let v_df_direct = emit_val(
            &mut m,
            b_ctor_a,
            Op::DefineFunc {
                body: f_direct,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        emit_void(
            &mut m,
            b_ctor_a,
            Op::StoreProp {
                object: this_ctor_a,
                name: s_f,
                value: v_df_direct,
            },
        );
        emit_void(&mut m, b_ctor_a, Op::Return { value: None });

        // ClassA.runA(cbObj): reads `this.a.send`, `this.f`, `cbObj.a.send`, and `cbObj.f`.
        let (f_run_a, b_run_a) = make_fn(&mut m, "ClassA_runA", 1);
        let this_run_a = m.functions[f_run_a.index()].params[2];
        let cb_obj_a = m.functions[f_run_a.index()].params[3];
        let v_this_a = emit_val(
            &mut m,
            b_run_a,
            Op::LoadProp {
                object: this_run_a,
                name: s_a,
            },
        );
        let v_this_a_send = emit_val(
            &mut m,
            b_run_a,
            Op::LoadProp {
                object: v_this_a,
                name: s_send,
            },
        );
        let v_this_a_f = emit_val(
            &mut m,
            b_run_a,
            Op::LoadProp {
                object: this_run_a,
                name: s_f,
            },
        );
        let v_cb_a = emit_val(
            &mut m,
            b_run_a,
            Op::LoadProp {
                object: cb_obj_a,
                name: s_a,
            },
        );
        let v_cb_a_send = emit_val(
            &mut m,
            b_run_a,
            Op::LoadProp {
                object: v_cb_a,
                name: s_send,
            },
        );
        let v_cb_a_f = emit_val(
            &mut m,
            b_run_a,
            Op::LoadProp {
                object: cb_obj_a,
                name: s_f,
            },
        );
        emit_void(&mut m, b_run_a, Op::Return { value: None });

        // ClassB: sibling class in `ClassId(0)` storing `this.a = sdkB.createClient()`.
        let (f_ctor_b, b_ctor_b) = make_fn(&mut m, "ClassB_ctor", 0);
        let this_ctor_b = m.functions[f_ctor_b.index()].params[2];
        let v_gb = emit_val(
            &mut m,
            b_ctor_b,
            Op::TryGetGlobal {
                name: s_sdk_b,
                default: None,
            },
        );
        let v_cb_fn = emit_val(
            &mut m,
            b_ctor_b,
            Op::LoadProp {
                object: v_gb,
                name: s_create,
            },
        );
        let v_client_b = emit_val(
            &mut m,
            b_ctor_b,
            Op::Call {
                callee: v_cb_fn,
                this: Some(v_gb),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        emit_void(
            &mut m,
            b_ctor_b,
            Op::StoreProp {
                object: this_ctor_b,
                name: s_a,
                value: v_client_b,
            },
        );
        emit_void(&mut m, b_ctor_b, Op::Return { value: None });

        let (f_run_b, b_run_b) = make_fn(&mut m, "ClassB_runB", 0);
        let this_run_b = m.functions[f_run_b.index()].params[2];
        let v_this_b = emit_val(
            &mut m,
            b_run_b,
            Op::LoadProp {
                object: this_run_b,
                name: s_a,
            },
        );
        let v_this_b_send = emit_val(
            &mut m,
            b_run_b,
            Op::LoadProp {
                object: v_this_b,
                name: s_send,
            },
        );
        let v_this_b_f = emit_val(
            &mut m,
            b_run_b,
            Op::LoadProp {
                object: this_run_b,
                name: s_f,
            },
        );
        emit_void(&mut m, b_run_b, Op::Return { value: None });

        // Standalone function in `ClassId(0)` outside both `DefineClass` sites.
        let (f_standalone, b_standalone) = make_fn(&mut m, "standaloneHelper", 1);
        let this_standalone = m.functions[f_standalone.index()].params[2];
        let cb_standalone = m.functions[f_standalone.index()].params[3];
        let v_st_this_a = emit_val(
            &mut m,
            b_standalone,
            Op::LoadProp {
                object: this_standalone,
                name: s_a,
            },
        );
        let v_st_this_send = emit_val(
            &mut m,
            b_standalone,
            Op::LoadProp {
                object: v_st_this_a,
                name: s_send,
            },
        );
        let v_st_cb_a = emit_val(
            &mut m,
            b_standalone,
            Op::LoadProp {
                object: cb_standalone,
                name: s_a,
            },
        );
        let v_st_cb_send = emit_val(
            &mut m,
            b_standalone,
            Op::LoadProp {
                object: v_st_cb_a,
                name: s_send,
            },
        );
        emit_void(&mut m, b_standalone, Op::Return { value: None });

        // Module init emitting `DefineClass` for `ClassA` and `ClassB`.
        let (f_main, b_main) = make_fn(&mut m, "func_main_0", 0);
        m.functions[f_main.index()].role = FuncRole::ModuleInit;
        let c_str_ma = m.consts.push(Const::String(s_method_a));
        let c_mref_ma = m.consts.push(Const::MethodRef {
            func: f_run_a,
            kind: erek_ir::LitMethodKind::Method,
        });
        let c_cnt_1 = m.consts.push(Const::Int32(1));
        let members_a = m
            .consts
            .push(Const::ArrayLiteral(vec![c_str_ma, c_mref_ma, c_cnt_1]));
        let _cls_a = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(erek_ir::op::DefineClassData {
                ctor: f_ctor_a,
                heritage: None,
                members: members_a,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );

        let c_str_mb = m.consts.push(Const::String(s_method_b));
        let c_mref_mb = m.consts.push(Const::MethodRef {
            func: f_run_b,
            kind: erek_ir::LitMethodKind::Method,
        });
        let members_b = m
            .consts
            .push(Const::ArrayLiteral(vec![c_str_mb, c_mref_mb, c_cnt_1]));
        let _cls_b = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(erek_ir::op::DefineClassData {
                ctor: f_ctor_b,
                heritage: None,
                members: members_b,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let ps = ClassPropStores::build_with_links(&m, &links);

        // Legacy raw record-level `get(ClassId(0), "a")` still reports both stores.
        assert_eq!(ps.get(ClassId::new(0), s_a).len(), 2);

        // `ClassA` sees ONLY `ClientA`; `ClassB` sees ONLY `ClientB`.
        assert_eq!(
            callee_name_candidates_indexed_with_rules(
                &m,
                &links,
                Some(&ps),
                Some(&SIB_RULES),
                f_run_a,
                v_this_a_send,
            ),
            vec!["@ext.net.ClientA.send".to_owned()]
        );
        assert_eq!(
            callee_name_candidates_indexed_with_rules(
                &m,
                &links,
                Some(&ps),
                Some(&SIB_RULES),
                f_run_b,
                v_this_b_send,
            ),
            vec!["@ext.net.ClientB.send".to_owned()]
        );

        // Non-`this` formal parameter `cbObj` (`Param(3)`) in `ClassA` soundly falls back
        // to the record-wide union (`by_class_prop`), while `ClassB`'s `this.f` stays disjoint.
        assert_eq!(
            callee_name_candidates_indexed_with_rules(
                &m,
                &links,
                Some(&ps),
                Some(&SIB_RULES),
                f_run_a,
                v_cb_a_send,
            ),
            vec![
                "@ext.net.ClientA.send".to_owned(),
                "@ext.net.ClientB.send".to_owned(),
            ]
        );
        assert_eq!(
            quick_callee_leaf_sym_with_rules(
                &m,
                &links,
                &ps,
                Some(&SIB_RULES),
                f_run_a,
                v_this_a_f
            ),
            None
        );
        assert_eq!(
            quick_callee_leaf_sym_with_rules(&m, &links, &ps, Some(&SIB_RULES), f_run_a, v_cb_a_f),
            None
        );
        assert_eq!(
            quick_callee_leaf_sym_with_rules(
                &m,
                &links,
                &ps,
                Some(&SIB_RULES),
                f_run_b,
                v_this_b_f
            ),
            Some(s_f)
        );

        // Standalone function outside `DefineClass` (Repro D) soundly falls back to `by_class_prop`.
        let both_cands = vec![
            "@ext.net.ClientA.send".to_owned(),
            "@ext.net.ClientB.send".to_owned(),
        ];
        assert_eq!(
            callee_name_candidates_indexed_with_rules(
                &m,
                &links,
                Some(&ps),
                Some(&SIB_RULES),
                f_standalone,
                v_st_this_send,
            ),
            both_cands
        );
        assert_eq!(
            callee_name_candidates_indexed_with_rules(
                &m,
                &links,
                Some(&ps),
                Some(&SIB_RULES),
                f_standalone,
                v_st_cb_send,
            ),
            both_cands
        );
    }

    #[test]
    fn cross_record_inheritance_disambiguates_siblings_resolves_new_and_propagates_callbacks() {
        #[derive(Debug)]
        struct CrossClassRules;

        impl PlatformNameRules for CrossClassRules {
            fn factory_return_type(&self, callee_cand: &str) -> Option<&'static str> {
                match callee_cand {
                    "baseSdk.createClient" => Some("@ext.net.BaseClient"),
                    "altSdk.createClient" => Some("@ext.net.AltClient"),
                    "subSdk.createClient" => Some("@ext.net.SubClient"),
                    "otherSdk.createClient" => Some("@ext.net.OtherSubClient"),
                    "@sdk.hop.open0" => Some("@sdk.hop.H0"),
                    "@sdk.hop.H0.open1" => Some("@sdk.hop.H1"),
                    _ => None,
                }
            }

            fn is_sdk_receiver_candidate(&self, cand: &str) -> bool {
                cand.starts_with("@ext.") || cand.starts_with("@sdk.")
            }
        }

        static CROSS_RULES: CrossClassRules = CrossClassRules;

        let mut m = Module::new();

        // Record 0 (`./base_mod`): exports `BaseWidget` and `ImportedService`.
        let d0 = m.sym.intern("Lapp/src/base_mod;");
        let n0 = m.sym.intern("app/src/base_mod");
        let s_base_cls = m.sym.intern("BaseWidget");
        let s_imp_svc = m.sym.intern("ImportedService");
        let s_req_hop = m.sym.intern("@sdk.hop");
        let s_open0 = m.sym.intern("open0");
        let mut c0 = ClassData::new(d0, n0);
        c0.role = ClassRole::ModuleRecord;
        m.classes.push(c0);
        m.add_module_record(ModuleRecord {
            name: n0,
            owner_class: Some(ClassId::new(0)),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: vec![ImportDecl::Regular {
                    local_name: s_open0,
                    import_name: s_open0,
                    module_request: s_req_hop,
                }],
                exports: vec![
                    ExportDecl::Local {
                        export_name: s_base_cls,
                        local_name: s_base_cls,
                    },
                    ExportDecl::Local {
                        export_name: s_imp_svc,
                        local_name: s_imp_svc,
                    },
                ],
                module_requests: vec![ModuleRequest {
                    specifier: s_req_hop,
                    lazy: false,
                }],
            }),
        });

        // Record 1 (`./sub_mod`): imports `BaseWidget` from `./base_mod`, defines `SubWidget` & `SubOther`.
        let d1 = m.sym.intern("Lapp/src/sub_mod;");
        let n1 = m.sym.intern("app/src/sub_mod");
        let s_req_base = m.sym.intern("./base_mod");
        let mut c1 = ClassData::new(d1, n1);
        c1.role = ClassRole::ModuleRecord;
        m.classes.push(c1);
        m.add_module_record(ModuleRecord {
            name: n1,
            owner_class: Some(ClassId::new(1)),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: vec![ImportDecl::Regular {
                    local_name: s_base_cls,
                    import_name: s_base_cls,
                    module_request: s_req_base,
                }],
                exports: Vec::new(),
                module_requests: vec![ModuleRequest {
                    specifier: s_req_base,
                    lazy: false,
                }],
            }),
        });

        // Record 2 (`./consumer_mod`): imports `ImportedService` from `./base_mod`, calls `new ImportedService().a.send()`.
        let d2 = m.sym.intern("Lapp/src/consumer_mod;");
        let n2 = m.sym.intern("app/src/consumer_mod");
        let mut c2 = ClassData::new(d2, n2);
        c2.role = ClassRole::ModuleRecord;
        m.classes.push(c2);
        m.add_module_record(ModuleRecord {
            name: n2,
            owner_class: Some(ClassId::new(2)),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: vec![ImportDecl::Regular {
                    local_name: s_imp_svc,
                    import_name: s_imp_svc,
                    module_request: s_req_base,
                }],
                exports: Vec::new(),
                module_requests: vec![ModuleRequest {
                    specifier: s_req_base,
                    lazy: false,
                }],
            }),
        });

        let make_fn_in =
            |m: &mut Module, cid: ClassId, name: &str, visible_formals: u16| -> (FuncId, BlockId) {
                let sym = m.sym.intern(name);
                let bid = BlockId::new(m.blocks.len() as u32);
                m.blocks.push(Block::default());
                let fid = FuncId::new(m.functions.len() as u32);
                let mut fd = FunctionData::new(cid, sym, FunctionKind::Function);
                fd.modifiers = Modifiers::PUBLIC;
                fd.blocks.push(bid);
                for i in 0..(3 + visible_formals) {
                    let pv = ValueId::new(m.values.len() as u32);
                    m.values.push(Value {
                        def: ValueDef::Param(i),
                        ty: Ty::Any,
                    });
                    fd.params.push(pv);
                }
                m.functions.push(fd);
                m.classes[cid.index()].methods.push(fid);
                (fid, bid)
            };

        let s_base_sdk = m.sym.intern("baseSdk");
        let s_alt_sdk = m.sym.intern("altSdk");
        let s_sub_sdk = m.sym.intern("subSdk");
        let s_other_sdk = m.sym.intern("otherSdk");
        let s_create = m.sym.intern("createClient");
        let s_a = m.sym.intern("a");
        let s_f = m.sym.intern("f");
        let s_sub_client = m.sym.intern("subClient");
        let s_cb_handle = m.sym.intern("cbHandle");
        let s_open1 = m.sym.intern("open1");
        let s_finish = m.sym.intern("finish");
        let s_send = m.sym.intern("send");
        let s_tmpl = m.sym.intern("templateRun");
        let s_sub_run = m.sym.intern("subRun");

        // --- Record 0 (`BaseWidget` & `ImportedService`) ---
        let (f_direct, b_direct) = make_fn_in(&mut m, ClassId::new(0), "directFn", 0);
        emit_void(&mut m, b_direct, Op::Return { value: None });

        // Callback inside `BaseWidget` ctor: `(err, h0) => { this.cbHandle = h0; }`
        let (f_base_cb, b_base_cb) = make_fn_in(&mut m, ClassId::new(0), "base_open0_cb", 2);
        let p_h0 = m.functions[f_base_cb.index()].params[4];
        let v_cb_lex_this = emit_val(
            &mut m,
            b_base_cb,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        emit_void(
            &mut m,
            b_base_cb,
            Op::StoreProp {
                object: v_cb_lex_this,
                name: s_cb_handle,
                value: p_h0,
            },
        );
        emit_void(&mut m, b_base_cb, Op::Return { value: None });

        let (f_base_ctor, b_base_ctor) = make_fn_in(&mut m, ClassId::new(0), "BaseWidget_ctor", 0);
        let this_base_ctor = m.functions[f_base_ctor.index()].params[2];
        let v_g_base = emit_val(
            &mut m,
            b_base_ctor,
            Op::TryGetGlobal {
                name: s_base_sdk,
                default: None,
            },
        );
        let v_create_base = emit_val(
            &mut m,
            b_base_ctor,
            Op::LoadProp {
                object: v_g_base,
                name: s_create,
            },
        );
        let v_base_client = emit_val(
            &mut m,
            b_base_ctor,
            Op::Call {
                callee: v_create_base,
                this: Some(v_g_base),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        emit_void(
            &mut m,
            b_base_ctor,
            Op::StoreProp {
                object: this_base_ctor,
                name: s_a,
                value: v_base_client,
            },
        );
        let df_direct = emit_val(
            &mut m,
            b_base_ctor,
            Op::DefineFunc {
                body: f_direct,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        emit_void(
            &mut m,
            b_base_ctor,
            Op::StoreProp {
                object: this_base_ctor,
                name: s_f,
                value: df_direct,
            },
        );
        let v_open0 = emit_val(
            &mut m,
            b_base_ctor,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::External,
            },
        );
        let df_base_cb = emit_val(
            &mut m,
            b_base_ctor,
            Op::DefineFunc {
                body: f_base_cb,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 2,
            },
        );
        emit_void(
            &mut m,
            b_base_ctor,
            Op::Call {
                callee: v_open0,
                this: None,
                args: vec![df_base_cb],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b_base_ctor, Op::Return { value: None });

        // Base template method reading subclass-stored `this.subClient.send()`.
        let (f_base_tmpl, b_base_tmpl) = make_fn_in(&mut m, ClassId::new(0), "templateRun", 0);
        let this_base_tmpl = m.functions[f_base_tmpl.index()].params[2];
        let v_tmpl_sc = emit_val(
            &mut m,
            b_base_tmpl,
            Op::LoadProp {
                object: this_base_tmpl,
                name: s_sub_client,
            },
        );
        let v_tmpl_send = emit_val(
            &mut m,
            b_base_tmpl,
            Op::LoadProp {
                object: v_tmpl_sc,
                name: s_send,
            },
        );
        emit_void(&mut m, b_base_tmpl, Op::Return { value: None });

        // `ImportedService` in Record 0: stores `this.a = altSdk.createClient()`.
        let (f_svc_ctor, b_svc_ctor) =
            make_fn_in(&mut m, ClassId::new(0), "ImportedService_ctor", 0);
        let this_svc = m.functions[f_svc_ctor.index()].params[2];
        let v_g_alt = emit_val(
            &mut m,
            b_svc_ctor,
            Op::TryGetGlobal {
                name: s_alt_sdk,
                default: None,
            },
        );
        let v_create_alt = emit_val(
            &mut m,
            b_svc_ctor,
            Op::LoadProp {
                object: v_g_alt,
                name: s_create,
            },
        );
        let v_alt_client = emit_val(
            &mut m,
            b_svc_ctor,
            Op::Call {
                callee: v_create_alt,
                this: Some(v_g_alt),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        emit_void(
            &mut m,
            b_svc_ctor,
            Op::StoreProp {
                object: this_svc,
                name: s_a,
                value: v_alt_client,
            },
        );
        emit_void(&mut m, b_svc_ctor, Op::Return { value: None });

        let (f_m0, b_m0) = make_fn_in(&mut m, ClassId::new(0), "func_main_0", 0);
        m.functions[f_m0.index()].role = FuncRole::ModuleInit;
        m.module_records[0].entry_func = Some(f_m0);

        let c_str_tmpl = m.consts.push(Const::String(s_tmpl));
        let c_mref_tmpl = m.consts.push(Const::MethodRef {
            func: f_base_tmpl,
            kind: erek_ir::LitMethodKind::Method,
        });
        let c_cnt_1 = m.consts.push(Const::Int32(1));
        let c_cnt_0 = m.consts.push(Const::Int32(0));
        let members_base =
            m.consts
                .push(Const::ArrayLiteral(vec![c_str_tmpl, c_mref_tmpl, c_cnt_1]));
        let members_empty = m.consts.push(Const::ArrayLiteral(vec![c_cnt_0]));

        let v_cls_base = emit_val(
            &mut m,
            b_m0,
            Op::DefineClass(Box::new(erek_ir::op::DefineClassData {
                ctor: f_base_ctor,
                heritage: None,
                members: members_base,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        emit_void(
            &mut m,
            b_m0,
            Op::StoreModuleVar {
                index: 0,
                value: v_cls_base,
            },
        );
        let v_cls_svc = emit_val(
            &mut m,
            b_m0,
            Op::DefineClass(Box::new(erek_ir::op::DefineClassData {
                ctor: f_svc_ctor,
                heritage: None,
                members: members_empty,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        emit_void(
            &mut m,
            b_m0,
            Op::StoreModuleVar {
                index: 1,
                value: v_cls_svc,
            },
        );
        emit_void(&mut m, b_m0, Op::Return { value: None });

        // --- Record 1 (`SubWidget extends BaseWidget` & `SubOther extends BaseWidget`) ---
        let (f_sub_ctor, b_sub_ctor) = make_fn_in(&mut m, ClassId::new(1), "SubWidget_ctor", 0);
        let f_sub_ctor_param0 = m.functions[f_sub_ctor.index()].params[0];
        let v_super_this = emit_val(
            &mut m,
            b_sub_ctor,
            Op::Call {
                callee: f_sub_ctor_param0,
                this: None,
                args: Vec::new(),
                kind: CallKind::Super,
            },
        );
        let v_g_sub = emit_val(
            &mut m,
            b_sub_ctor,
            Op::TryGetGlobal {
                name: s_sub_sdk,
                default: None,
            },
        );
        let v_create_sub = emit_val(
            &mut m,
            b_sub_ctor,
            Op::LoadProp {
                object: v_g_sub,
                name: s_create,
            },
        );
        let v_sub_client_val = emit_val(
            &mut m,
            b_sub_ctor,
            Op::Call {
                callee: v_create_sub,
                this: Some(v_g_sub),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        emit_void(
            &mut m,
            b_sub_ctor,
            Op::StoreProp {
                object: v_super_this,
                name: s_sub_client,
                value: v_sub_client_val,
            },
        );
        emit_void(
            &mut m,
            b_sub_ctor,
            Op::Return {
                value: Some(v_super_this),
            },
        );

        // Nested arrow inside `SubWidget.subRun` reading `lex_this.a.send()`.
        let (f_sub_arrow, b_sub_arrow) = make_fn_in(&mut m, ClassId::new(1), "sub_arrow", 0);
        let v_arrow_this = emit_val(
            &mut m,
            b_sub_arrow,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let v_arrow_a = emit_val(
            &mut m,
            b_sub_arrow,
            Op::LoadProp {
                object: v_arrow_this,
                name: s_a,
            },
        );
        let v_arrow_a_send = emit_val(
            &mut m,
            b_sub_arrow,
            Op::LoadProp {
                object: v_arrow_a,
                name: s_send,
            },
        );
        emit_void(&mut m, b_sub_arrow, Op::Return { value: None });

        // Callback in `SubWidget.subRun`: `this.cbHandle.open1((err, h1) => h1.finish())`.
        let (f_sub_cb, b_sub_cb) = make_fn_in(&mut m, ClassId::new(1), "sub_open1_cb", 2);
        let p_h1 = m.functions[f_sub_cb.index()].params[4];
        let v_h1_finish = emit_val(
            &mut m,
            b_sub_cb,
            Op::LoadProp {
                object: p_h1,
                name: s_finish,
            },
        );
        emit_void(&mut m, b_sub_cb, Op::Return { value: None });

        let (f_sub_run, b_sub_run) = make_fn_in(&mut m, ClassId::new(1), "subRun", 0);
        let this_sub_run = m.functions[f_sub_run.index()].params[2];
        let v_sub_a = emit_val(
            &mut m,
            b_sub_run,
            Op::LoadProp {
                object: this_sub_run,
                name: s_a,
            },
        );
        let v_sub_a_send = emit_val(
            &mut m,
            b_sub_run,
            Op::LoadProp {
                object: v_sub_a,
                name: s_send,
            },
        );
        let v_sub_f = emit_val(
            &mut m,
            b_sub_run,
            Op::LoadProp {
                object: this_sub_run,
                name: s_f,
            },
        );
        let v_sub_own_sc = emit_val(
            &mut m,
            b_sub_run,
            Op::LoadProp {
                object: this_sub_run,
                name: s_sub_client,
            },
        );
        let v_sub_own_sc_send = emit_val(
            &mut m,
            b_sub_run,
            Op::LoadProp {
                object: v_sub_own_sc,
                name: s_send,
            },
        );
        let _df_arrow = emit_val(
            &mut m,
            b_sub_run,
            Op::DefineFunc {
                body: f_sub_arrow,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let v_sub_cbh = emit_val(
            &mut m,
            b_sub_run,
            Op::LoadProp {
                object: this_sub_run,
                name: s_cb_handle,
            },
        );
        let v_sub_open1 = emit_val(
            &mut m,
            b_sub_run,
            Op::LoadProp {
                object: v_sub_cbh,
                name: s_open1,
            },
        );
        let df_sub_cb = emit_val(
            &mut m,
            b_sub_run,
            Op::DefineFunc {
                body: f_sub_cb,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 2,
            },
        );
        emit_void(
            &mut m,
            b_sub_run,
            Op::Call {
                callee: v_sub_open1,
                this: Some(v_sub_cbh),
                args: vec![df_sub_cb],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b_sub_run, Op::Return { value: None });

        // Sibling subclass `SubOther extends BaseWidget` storing `this.subClient = otherSdk.createClient()`.
        let (f_other_ctor, b_other_ctor) = make_fn_in(&mut m, ClassId::new(1), "SubOther_ctor", 0);
        let this_other = m.functions[f_other_ctor.index()].params[2];
        let v_g_other = emit_val(
            &mut m,
            b_other_ctor,
            Op::TryGetGlobal {
                name: s_other_sdk,
                default: None,
            },
        );
        let v_create_other = emit_val(
            &mut m,
            b_other_ctor,
            Op::LoadProp {
                object: v_g_other,
                name: s_create,
            },
        );
        let v_other_client = emit_val(
            &mut m,
            b_other_ctor,
            Op::Call {
                callee: v_create_other,
                this: Some(v_g_other),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        emit_void(
            &mut m,
            b_other_ctor,
            Op::StoreProp {
                object: this_other,
                name: s_sub_client,
                value: v_other_client,
            },
        );
        emit_void(&mut m, b_other_ctor, Op::Return { value: None });

        let (f_m1, b_m1) = make_fn_in(&mut m, ClassId::new(1), "func_main_0", 0);
        m.functions[f_m1.index()].role = FuncRole::ModuleInit;
        m.module_records[1].entry_func = Some(f_m1);
        let v_imp_base = emit_val(
            &mut m,
            b_m1,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::External,
            },
        );
        let c_str_sub_run = m.consts.push(Const::String(s_sub_run));
        let c_mref_sub_run = m.consts.push(Const::MethodRef {
            func: f_sub_run,
            kind: erek_ir::LitMethodKind::Method,
        });
        let members_sub = m.consts.push(Const::ArrayLiteral(vec![
            c_str_sub_run,
            c_mref_sub_run,
            c_cnt_1,
        ]));
        let _v_cls_sub = emit_val(
            &mut m,
            b_m1,
            Op::DefineClass(Box::new(erek_ir::op::DefineClassData {
                ctor: f_sub_ctor,
                heritage: Some(v_imp_base),
                members: members_sub,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let _v_cls_other = emit_val(
            &mut m,
            b_m1,
            Op::DefineClass(Box::new(erek_ir::op::DefineClassData {
                ctor: f_other_ctor,
                heritage: Some(v_imp_base),
                members: members_empty,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        emit_void(&mut m, b_m1, Op::Return { value: None });

        // --- Record 2 (`new ImportedService().a.send()`) ---
        let (f_m2, b_m2) = make_fn_in(&mut m, ClassId::new(2), "func_main_0", 0);
        m.functions[f_m2.index()].role = FuncRole::ModuleInit;
        m.module_records[2].entry_func = Some(f_m2);
        let v_imp_svc = emit_val(
            &mut m,
            b_m2,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::External,
            },
        );
        let v_new_svc = emit_val(
            &mut m,
            b_m2,
            Op::Call {
                callee: v_imp_svc,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let v_new_svc_a = emit_val(
            &mut m,
            b_m2,
            Op::LoadProp {
                object: v_new_svc,
                name: s_a,
            },
        );
        let v_new_svc_send = emit_val(
            &mut m,
            b_m2,
            Op::LoadProp {
                object: v_new_svc_a,
                name: s_send,
            },
        );
        emit_void(&mut m, b_m2, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let ps = ClassPropStores::build_with_links(&m, &links);

        // 1. `SubWidget` reads `BaseWidget`-stored `this.a.send()` in method AND nested arrow closure,
        //    without leaking `ImportedService`'s `AltClient`.
        assert_eq!(
            callee_name_candidates_indexed_with_rules(
                &m,
                &links,
                Some(&ps),
                Some(&CROSS_RULES),
                f_sub_run,
                v_sub_a_send,
            ),
            vec!["@ext.net.BaseClient.send".to_owned()]
        );
        assert_eq!(
            callee_name_candidates_indexed_with_rules(
                &m,
                &links,
                Some(&ps),
                Some(&CROSS_RULES),
                f_sub_arrow,
                v_arrow_a_send,
            ),
            vec!["@ext.net.BaseClient.send".to_owned()]
        );

        // 2. `quick_callee_leaf_sym_with_rules` returns `None` on `SubWidget`'s `this.f`
        //    because `BaseWidget` stored callable `this.f = directFn` in another record!
        assert_eq!(
            quick_callee_leaf_sym_with_rules(
                &m,
                &links,
                &ps,
                Some(&CROSS_RULES),
                f_sub_run,
                v_sub_f
            ),
            None
        );

        // 3. Sibling subclasses remain disjoint (`SubWidget` sees `SubClient`, never `OtherSubClient`),
        //    while `BaseWidget` template method sees both descendant stores!
        assert_eq!(
            callee_name_candidates_indexed_with_rules(
                &m,
                &links,
                Some(&ps),
                Some(&CROSS_RULES),
                f_sub_run,
                v_sub_own_sc_send,
            ),
            vec!["@ext.net.SubClient.send".to_owned()]
        );
        assert_eq!(
            callee_name_candidates_indexed_with_rules(
                &m,
                &links,
                Some(&ps),
                Some(&CROSS_RULES),
                f_base_tmpl,
                v_tmpl_send,
            ),
            vec![
                "@ext.net.SubClient.send".to_owned(),
                "@ext.net.OtherSubClient.send".to_owned(),
            ]
        );

        // 4. External `new ImportedService().a.send()` resolves across records strictly to `AltClient`.
        assert_eq!(
            callee_name_candidates_indexed_with_rules(
                &m,
                &links,
                Some(&ps),
                Some(&CROSS_RULES),
                f_m2,
                v_new_svc_send,
            ),
            vec!["@ext.net.AltClient.send".to_owned()]
        );

        // 5. Callback factory receiver propagates across records `BaseWidget -> SubWidget`.
        assert_eq!(
            callee_name_candidates_indexed_with_rules(
                &m,
                &links,
                Some(&ps),
                Some(&CROSS_RULES),
                f_sub_cb,
                v_h1_finish,
            ),
            vec!["@sdk.hop.H1.finish".to_owned()]
        );
    }

    #[derive(Debug)]
    struct T70Rules;

    impl PlatformNameRules for T70Rules {
        fn factory_return_type(&self, c: &str) -> Option<&'static str> {
            match c {
                "ClientA.create" => Some("@sdk.ClientA"),
                "ClientB.create" => Some("@sdk.ClientB"),
                "ClientC.create" => Some("@sdk.ClientC"),
                _ => None,
            }
        }

        fn is_sdk_receiver_candidate(&self, c: &str) -> bool {
            c.starts_with("@sdk.")
        }
    }

    static T70_RULES: T70Rules = T70Rules;

    fn t70_mod() -> Module {
        let mut m = Module::new();
        let (d0, n0) = (m.sym.intern("Lapp/t70;"), m.sym.intern("app/t70"));
        let mut c0 = ClassData::new(d0, n0);
        c0.role = ClassRole::ModuleRecord;
        m.classes.push(c0);
        m.add_module_record(ModuleRecord {
            name: n0,
            owner_class: Some(ClassId::new(0)),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: Vec::new(),
                exports: Vec::new(),
                module_requests: Vec::new(),
            }),
        });
        m
    }

    fn t70_fn(m: &mut Module, name: &str, formals: u16) -> (FuncId, BlockId) {
        let sym = m.sym.intern(name);
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::new(ClassId::new(0), sym, FunctionKind::Function);
        fd.modifiers = Modifiers::PUBLIC;
        fd.blocks.push(bid);
        for i in 0..(3 + formals) {
            let pv = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(i),
                ty: Ty::Any,
            });
            fd.params.push(pv);
        }
        m.functions.push(fd);
        m.classes[0].methods.push(fid);
        (fid, bid)
    }

    fn t70_cls(m: &mut Module, b: BlockId, ctor: FuncId, methods: &[FuncId]) -> ValueId {
        let items = methods
            .iter()
            .map(|&func| {
                m.consts.push(Const::MethodRef {
                    func,
                    kind: erek_ir::LitMethodKind::Method,
                })
            })
            .collect();
        let members = m.consts.push(Const::ArrayLiteral(items));
        emit_val(
            m,
            b,
            Op::DefineClass(Box::new(erek_ir::op::DefineClassData {
                ctor,
                heritage: None,
                members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        )
    }

    fn t70_load(m: &mut Module, b: BlockId, object: ValueId, prop: &str) -> ValueId {
        let name = m.sym.intern(prop);
        emit_val(m, b, Op::LoadProp { object, name })
    }

    fn t70_store(m: &mut Module, b: BlockId, object: ValueId, prop: &str, value: ValueId) {
        let name = m.sym.intern(prop);
        emit_void(
            m,
            b,
            Op::StoreProp {
                object,
                name,
                value,
            },
        );
    }

    fn t70_sdk(m: &mut Module, b: BlockId, sdk: &str) -> ValueId {
        let name = m.sym.intern(sdk);
        let g = emit_val(
            m,
            b,
            Op::TryGetGlobal {
                name,
                default: None,
            },
        );
        let cr = t70_load(m, b, g, "create");
        emit_val(
            m,
            b,
            Op::Call {
                callee: cr,
                this: Some(g),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        )
    }

    fn t70_cands(
        m: &Module,
        links: &ModuleLinkTable,
        ps: &ClassPropStores,
        f: FuncId,
        v: ValueId,
    ) -> Vec<String> {
        callee_name_candidates_indexed_with_rules(m, links, Some(ps), Some(&T70_RULES), f, v)
    }

    #[test]
    fn static_singleton_prefs_and_two_hop_field_chain_resolve_cleanly() {
        let mut m = t70_mod();
        let s_pu = m.sym.intern("PrefsUtil");
        let (f_pu_ctor, b_pu_ctor) = t70_fn(&mut m, "PrefsUtil_ctor", 0);
        emit_void(&mut m, b_pu_ctor, Op::Return { value: None });
        let (f_pu_use, b_pu_use) = t70_fn(&mut m, "pu_use", 0);
        let kind = ModuleVarKind::Local;
        let lmv_u = emit_val(&mut m, b_pu_use, Op::LoadModuleVar { index: 0, kind });
        let pu_u = emit_val(
            &mut m,
            b_pu_use,
            Op::ThrowUndefinedIfHoleWithName {
                value: lmv_u,
                name: s_pu,
            },
        );
        let pu_prefs = t70_load(&mut m, b_pu_use, pu_u, "prefs");
        let v_pu_send = t70_load(&mut m, b_pu_use, pu_prefs, "send");
        emit_void(&mut m, b_pu_use, Op::Return { value: None });

        let (f_nh_ctor, b_nh_ctor) = t70_fn(&mut m, "NetHelper_ctor", 0);
        let this_nh = m.functions[f_nh_ctor.index()].params[2];
        let (cb, cc_nh) = (
            t70_sdk(&mut m, b_nh_ctor, "ClientB"),
            t70_sdk(&mut m, b_nh_ctor, "ClientC"),
        );
        t70_store(&mut m, b_nh_ctor, this_nh, "req", cb);
        t70_store(&mut m, b_nh_ctor, this_nh, "prefs", cc_nh);
        emit_void(&mut m, b_nh_ctor, Op::Return { value: None });

        let (f_pg_ctor, b_pg_ctor) = t70_fn(&mut m, "Page_ctor", 0);
        let this_pg_c = m.functions[f_pg_ctor.index()].params[2];
        let nh_cls = emit_val(&mut m, b_pg_ctor, Op::LoadModuleVar { index: 1, kind });
        let nh_new = emit_val(
            &mut m,
            b_pg_ctor,
            Op::Call {
                callee: nh_cls,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let cc_pg = t70_sdk(&mut m, b_pg_ctor, "ClientC");
        t70_store(&mut m, b_pg_ctor, this_pg_c, "h", nh_new);
        t70_store(&mut m, b_pg_ctor, this_pg_c, "req", cc_pg);
        emit_void(&mut m, b_pg_ctor, Op::Return { value: None });

        let (f_pg_run, b_pg_run) = t70_fn(&mut m, "pg_run", 0);
        let this_pg_r = m.functions[f_pg_run.index()].params[2];
        let v_h = t70_load(&mut m, b_pg_run, this_pg_r, "h");
        let v_h_req = t70_load(&mut m, b_pg_run, v_h, "req");
        let v_h_req_send = t70_load(&mut m, b_pg_run, v_h_req, "send");
        emit_void(&mut m, b_pg_run, Op::Return { value: None });

        let (f_main, b_main) = t70_fn(&mut m, "func_main_0", 0);
        m.functions[f_main.index()].role = FuncRole::ModuleInit;
        m.module_records[0].entry_func = Some(f_main);
        let c_hole = m.consts.push(Const::Hole);
        let v_hole = emit_val(&mut m, b_main, Op::LoadConst(c_hole));
        let v_cls_pu = t70_cls(&mut m, b_main, f_pu_ctor, &[f_pu_use]);
        let v_cls_nh = t70_cls(&mut m, b_main, f_nh_ctor, &[]);
        let _v_cls_pg = t70_cls(&mut m, b_main, f_pg_ctor, &[f_pg_run]);
        emit_void(
            &mut m,
            b_main,
            Op::StoreModuleVar {
                index: 0,
                value: v_hole,
            },
        );
        emit_void(
            &mut m,
            b_main,
            Op::StoreModuleVar {
                index: 0,
                value: v_cls_pu,
            },
        );
        emit_void(
            &mut m,
            b_main,
            Op::StoreModuleVar {
                index: 1,
                value: v_cls_nh,
            },
        );
        let lmv0 = emit_val(&mut m, b_main, Op::LoadModuleVar { index: 0, kind });
        let pu0 = emit_val(
            &mut m,
            b_main,
            Op::ThrowUndefinedIfHoleWithName {
                value: lmv0,
                name: s_pu,
            },
        );
        let ca = t70_sdk(&mut m, b_main, "ClientA");
        t70_store(&mut m, b_main, pu0, "prefs", ca);
        emit_void(&mut m, b_main, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let ps = ClassPropStores::build_with_links(&m, &links);
        assert_eq!(
            t70_cands(&m, &links, &ps, f_pu_use, v_pu_send),
            vec!["@sdk.ClientA.send"]
        );
        assert_eq!(
            t70_cands(&m, &links, &ps, f_pg_run, v_h_req_send),
            vec!["@sdk.ClientB.send"]
        );
    }

    #[test]
    fn external_helper_mutation_phi_fallback_and_alloc_object_isolation() {
        let mut m = t70_mod();
        let (f_a_ctor, b_a_ctor) = t70_fn(&mut m, "ClassA_ctor", 0);
        emit_void(&mut m, b_a_ctor, Op::Return { value: None });
        let (f_a_bind, b_a_bind) = t70_fn(&mut m, "bind", 1);
        let p_v = m.functions[f_a_bind.index()].params[3];
        let ca1 = t70_sdk(&mut m, b_a_bind, "ClientA");
        let ca2 = t70_sdk(&mut m, b_a_bind, "ClientA");
        t70_store(&mut m, b_a_bind, p_v, "vclient", ca1);
        let shape = m.consts.push(Const::ObjectLiteral(Vec::new()));
        let opts = emit_val(&mut m, b_a_bind, Op::AllocObject { shape });
        t70_store(&mut m, b_a_bind, opts, "a", ca2);
        emit_void(&mut m, b_a_bind, Op::Return { value: None });

        let (f_b_ctor, b_b_ctor) = t70_fn(&mut m, "ClassB_ctor", 0);
        let this_b = m.functions[f_b_ctor.index()].params[2];
        let ca_web = t70_sdk(&mut m, b_b_ctor, "ClientA");
        let cb_a = t70_sdk(&mut m, b_b_ctor, "ClientB");
        let cc_pc = t70_sdk(&mut m, b_b_ctor, "ClientC");
        t70_store(&mut m, b_b_ctor, this_b, "web", ca_web);
        t70_store(&mut m, b_b_ctor, this_b, "a", cb_a);
        t70_store(&mut m, b_b_ctor, this_b, "pclient", cc_pc);
        emit_void(&mut m, b_b_ctor, Op::Return { value: None });

        let (f_b_run, b_b_run) = t70_fn(&mut m, "b_run", 0);
        let this_br = m.functions[f_b_run.index()].params[2];
        let br_vc = t70_load(&mut m, b_b_run, this_br, "vclient");
        let v_view_vc = t70_load(&mut m, b_b_run, br_vc, "send");
        let br_a = t70_load(&mut m, b_b_run, this_br, "a");
        let v_classb_a = t70_load(&mut m, b_b_run, br_a, "send");
        emit_void(&mut m, b_b_run, Op::Return { value: None });

        let (f_h_ctor, b_h_ctor) = t70_fn(&mut m, "Helper_ctor", 0);
        let this_h = m.functions[f_h_ctor.index()].params[2];
        let cb_h = t70_sdk(&mut m, b_h_ctor, "ClientB");
        t70_store(&mut m, b_h_ctor, this_h, "pclient", cb_h);
        emit_void(&mut m, b_h_ctor, Op::Return { value: None });

        let (f_init, b_init) = t70_fn(&mut m, "init_and_repro_d", 1);
        let p_h = m.functions[f_init.index()].params[3];
        let cb_init = t70_sdk(&mut m, b_init, "ClientB");
        t70_store(&mut m, b_init, p_h, "client", cb_init);
        let p_web = t70_load(&mut m, b_init, p_h, "web");
        let v_repro_d = t70_load(&mut m, b_init, p_web, "send");
        emit_void(&mut m, b_init, Op::Return { value: None });

        let (f_chk, b_chk) = t70_fn(&mut m, "chk", 1);
        let p_chk = m.functions[f_chk.index()].params[3];
        let kind = ModuleVarKind::Local;
        let h_cls = emit_val(&mut m, b_chk, Op::LoadModuleVar { index: 0, kind });
        let v_new_h = emit_val(
            &mut m,
            b_chk,
            Op::Call {
                callee: h_cls,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let (nh_c, nh_pc) = (
            t70_load(&mut m, b_chk, v_new_h, "client"),
            t70_load(&mut m, b_chk, v_new_h, "pclient"),
        );
        let (v_new_c_send, v_new_pc_send) = (
            t70_load(&mut m, b_chk, nh_c, "send"),
            t70_load(&mut m, b_chk, nh_pc, "send"),
        );
        let entries = [p_chk, v_new_h]
            .map(|v| erek_ir::PhiInput::normal(b_chk, v))
            .to_vec();
        let v_phi = emit_val(&mut m, b_chk, Op::Phi { entries });
        let phi_pc = t70_load(&mut m, b_chk, v_phi, "pclient");
        let v_phi_send = t70_load(&mut m, b_chk, phi_pc, "send");
        emit_void(&mut m, b_chk, Op::Return { value: None });

        let (f_main, b_main) = t70_fn(&mut m, "func_main_0", 0);
        m.functions[f_main.index()].role = FuncRole::ModuleInit;
        m.module_records[0].entry_func = Some(f_main);
        let _ = t70_cls(&mut m, b_main, f_a_ctor, &[f_a_bind]);
        let _ = t70_cls(&mut m, b_main, f_b_ctor, &[f_b_run]);
        let cls_h = t70_cls(&mut m, b_main, f_h_ctor, &[]);
        emit_void(
            &mut m,
            b_main,
            Op::StoreModuleVar {
                index: 0,
                value: cls_h,
            },
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let ps = ClassPropStores::build_with_links(&m, &links);
        assert_eq!(
            t70_cands(&m, &links, &ps, f_init, v_repro_d),
            vec!["@sdk.ClientA.send"]
        );
        assert_eq!(
            t70_cands(&m, &links, &ps, f_b_run, v_view_vc),
            vec!["@sdk.ClientA.send"]
        );
        assert_eq!(
            t70_cands(&m, &links, &ps, f_b_run, v_classb_a),
            vec!["@sdk.ClientB.send"]
        );
        assert_eq!(
            t70_cands(&m, &links, &ps, f_chk, v_new_c_send),
            vec!["@sdk.ClientB.send"]
        );
        assert_eq!(
            t70_cands(&m, &links, &ps, f_chk, v_new_pc_send),
            vec!["@sdk.ClientB.send"]
        );
        assert_eq!(
            t70_cands(&m, &links, &ps, f_chk, v_phi_send),
            vec!["@sdk.ClientC.send", "@sdk.ClientB.send"]
        );
    }

    #[test]
    fn func_obj_param0_is_not_treated_as_class_this_when_this_idx_present() {
        let mut m = t70_mod();
        let (f_a_ctor, b_a_ctor) = t70_fn(&mut m, "A_ctor", 0);
        let this_a = m.functions[f_a_ctor.index()].params[2];
        let ca = t70_sdk(&mut m, b_a_ctor, "ClientA");
        t70_store(&mut m, b_a_ctor, this_a, "x", ca);
        emit_void(&mut m, b_a_ctor, Op::Return { value: None });

        let (f_b_ctor, b_b_ctor) = t70_fn(&mut m, "B_ctor", 0);
        let this_b = m.functions[f_b_ctor.index()].params[2];
        let cb = t70_sdk(&mut m, b_b_ctor, "ClientB");
        t70_store(&mut m, b_b_ctor, this_b, "x", cb);
        emit_void(&mut m, b_b_ctor, Op::Return { value: None });

        let (f_b_m, b_b_m) = t70_fn(&mut m, "b_method", 0);
        let func_obj_p0 = m.functions[f_b_m.index()].params[0];
        let p0_x = t70_load(&mut m, b_b_m, func_obj_p0, "x");
        let v_p0_send = t70_load(&mut m, b_b_m, p0_x, "send");
        emit_void(&mut m, b_b_m, Op::Return { value: None });

        let (f_main, b_main) = t70_fn(&mut m, "func_main_0", 0);
        m.functions[f_main.index()].role = FuncRole::ModuleInit;
        m.module_records[0].entry_func = Some(f_main);
        let _ = emit_val(
            &mut m,
            b_main,
            Op::NewLexEnv {
                num_vars: 1,
                parent: erek_ir::EnvBase::Current,
                kind: LexEnvKind::Plain,
            },
        );
        let cls_a = t70_cls(&mut m, b_main, f_a_ctor, &[]);
        emit_void(
            &mut m,
            b_main,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                value: cls_a,
                kind: LexEnvKind::Plain,
            },
        );
        let _ = t70_cls(&mut m, b_main, f_b_ctor, &[f_b_m]);
        emit_void(&mut m, b_main, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let lex = Arc::new(StaticLexEnvIndex::build(&m, &links));
        let ps = ClassPropStores::build_with_links_and_lex_env(&m, &links, Some(Arc::clone(&lex)));
        assert_eq!(Arc::strong_count(&lex), 2);
        // `Param(0)` is `funcObj`, NOT `this` (`Param(2)`), so it falls back to record-wide stores.
        assert_eq!(
            t70_cands(&m, &links, &ps, f_b_m, v_p0_send),
            vec!["@sdk.ClientA.send", "@sdk.ClientB.send"]
        );
    }

    #[test]
    fn large_class_members_past_index_140_and_deep_mov_hole_chains_do_not_truncate() {
        let mut m = t70_mod();
        let (f_ctor, b_ctor) = t70_fn(&mut m, "BigCls_ctor", 0);
        emit_void(&mut m, b_ctor, Op::Return { value: None });

        let (f_late_m, b_late_m) = t70_fn(&mut m, "late_method_160", 0);
        emit_void(&mut m, b_late_m, Op::Return { value: None });

        let (f_main, b_main) = t70_fn(&mut m, "func_main_0", 0);
        m.functions[f_main.index()].role = FuncRole::ModuleInit;
        m.module_records[0].entry_func = Some(f_main);

        let mut items: Vec<ConstId> = (0..160u32)
            .map(|i| m.consts.intern(Const::Int32(i)))
            .collect();
        items.push(m.consts.intern(Const::method_ref(f_late_m)));
        let members = m.consts.push_array(items);
        let cls_v = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(erek_ir::op::DefineClassData {
                ctor: f_ctor,
                heritage: None,
                members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let ValueDef::Inst(cls_iid) = m.value(cls_v).expect("cls value").def else {
            panic!("expected DefineClass ValueDef::Inst");
        };

        let empty_obj_shape = m.consts.push_object([]);
        let mut obj_cur = emit_val(
            &mut m,
            b_main,
            Op::AllocObject {
                shape: empty_obj_shape,
            },
        );
        let var_sym = m.sym.intern("tmpObj");
        for _ in 0..20 {
            emit_void(
                &mut m,
                b_main,
                Op::ThrowUndefinedIfHoleWithName {
                    name: var_sym,
                    value: obj_cur,
                },
            );
            obj_cur = emit_val(&mut m, b_main, Op::Mov { src: obj_cur });
        }

        let sink_sym = m.sym.intern("deepGlobalSink");
        let mut callee_cur = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: sink_sym,
                default: None,
            },
        );
        for _ in 0..20 {
            callee_cur = emit_val(&mut m, b_main, Op::Mov { src: callee_cur });
        }
        emit_void(&mut m, b_main, Op::Return { value: None });

        let vrep = erek_ir::verify_module(&m);
        assert!(
            vrep.is_ok(),
            "positive fixture must verify cleanly: {vrep:?}"
        );

        let links = ModuleLinkTable::build(&m);
        let ps = ClassPropStores::build_with_links(&m, &links);
        assert_eq!(
            ps.func_class_sites_of(f_late_m),
            &[cls_iid],
            "ClassPropStores must discover class member MethodRef past index 140"
        );
        assert!(
            is_fresh_plain_object(&m, obj_cur),
            "is_fresh_plain_object must peel > 8-hop Mov chains via erek_ir::query"
        );
        assert_eq!(
            quick_callee_leaf_sym_with_rules(&m, &links, &ps, None, f_main, callee_cur),
            Some(sink_sym),
            "quick_callee_leaf_sym_with_rules must peel > 8-hop Mov chains via erek_ir::query"
        );

        // Isolated unverified sub-fixture exercising defensive synthetic ValueId results
        // on void `Op::ThrowUndefinedIfHoleWithName`:
        let mut unverified = m.clone();
        let ret_iid = unverified.blocks[b_main.index()]
            .insts
            .pop()
            .expect("terminator");
        let mut unverified_obj = obj_cur;
        for _ in 0..10 {
            unverified_obj = emit_val(
                &mut unverified,
                b_main,
                Op::ThrowUndefinedIfHoleWithName {
                    name: var_sym,
                    value: unverified_obj,
                },
            );
        }
        unverified.blocks[b_main.index()].insts.push(ret_iid);
        assert!(
            !erek_ir::verify_module(&unverified).is_ok(),
            "synthetic result on void ThrowUndefinedIfHoleWithName is intentionally unverified"
        );
        assert!(
            is_fresh_plain_object(&unverified, unverified_obj),
            "defensive peel_movs_and_hole_checks must peel unverified hole-guard results"
        );
    }

    #[test]
    fn peel_value_to_funcs_48_hop_phi_closure_chain_and_collect_const_funcs_prefix_preservation() {
        let mut m = Module::new();
        let (d0, n0) = (m.sym.intern("Lapp/phi48;"), m.sym.intern("app/phi48"));
        let mut c0 = ClassData::new(d0, n0);
        c0.role = ClassRole::ModuleRecord;
        m.classes.push(c0);
        let mrid = m.add_module_record(ModuleRecord {
            name: n0,
            owner_class: Some(ClassId::new(0)),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule::default()),
        });

        let dyn_params = [Ty::Any, Ty::Any, Ty::Any];
        let mut targets = Vec::with_capacity(48);
        for i in 0..48usize {
            let sym = m.sym.intern(&format!("phi_target_{i}"));
            let mut b = erek_ir::FuncBuilder::new(
                &mut m,
                sym,
                FunctionKind::Function,
                erek_ir::Dialect::DynamicEcma,
                erek_ir::FrameAbi::DYNAMIC_DEFAULT,
                &dyn_params,
            );
            b.ret(None);
            targets.push(b.finish());
        }

        let emit_wrapped_target = |b: &mut erek_ir::FuncBuilder<'_>,
                                   proto_obj: ValueId,
                                   method_sym: Sym,
                                   idx: usize,
                                   fid: FuncId|
         -> ValueId {
            let base = if idx.is_multiple_of(2) {
                b.emit_val(
                    Op::DefineFunc {
                        body: fid,
                        length: 0,
                        env: erek_ir::EnvBase::Current,
                        captures: Vec::new(),
                    },
                    Ty::Any,
                )
            } else {
                b.const_val(Const::method_ref(fid))
            };
            let wrapped = match idx % 4 {
                0 => b.emit_val(Op::AllocClosure { func: base }, Ty::Any),
                1 => b.emit_val(
                    Op::DefineMethod {
                        object: proto_obj,
                        name: method_sym,
                        func: base,
                        length: 0,
                    },
                    Ty::Any,
                ),
                2 => b.emit_val(Op::CreateGenerator { func: base }, Ty::Any),
                _ => b.emit_val(Op::CreateAsyncGenerator { func: base }, Ty::Any),
            };
            let m1 = b.emit_val(Op::Mov { src: wrapped }, Ty::Any);
            b.emit_val(Op::Mov { src: m1 }, Ty::Any)
        };

        let method_sym = m.sym.intern("cb");
        let main_sym = m.sym.intern("func_main_0");
        let (f_main, wide_root, chain_root) = {
            let mut b = erek_ir::FuncBuilder::new(
                &mut m,
                main_sym,
                FunctionKind::Function,
                erek_ir::Dialect::DynamicEcma,
                erek_ir::FrameAbi::DYNAMIC_DEFAULT,
                &dyn_params,
            );
            b.set_role(FuncRole::ModuleInit);

            let empty_obj_shape = b.module_mut().consts.push_object([]);
            let proto_obj = b.emit_val(
                Op::AllocObject {
                    shape: empty_obj_shape,
                },
                Ty::Any,
            );
            let discr = b.const_i32(0);
            let cond = b.const_bool(true);

            // 1) Verifier-valid 48-way `Op::Switch` -> 48 arm blocks -> `b_wide_merge` leading `Op::Phi`:
            let mut arm_blocks = Vec::with_capacity(48);
            for _ in 0..48 {
                arm_blocks.push(b.new_block());
            }
            let b_wide_merge = b.new_block();
            let mut cases = Vec::with_capacity(47);
            for (idx, &arm_bb) in arm_blocks[..47].iter().enumerate() {
                let case_cid = b.module_mut().consts.intern(Const::Int32(idx as u32));
                cases.push(erek_ir::SwitchCase::new(case_cid, arm_bb));
            }
            b.emit_void(Op::Switch(Box::new(erek_ir::SwitchData {
                discriminant: discr,
                cases,
                default_dest: arm_blocks[47],
            })));

            let mut wide_inputs = Vec::with_capacity(48);
            for (idx, (&arm_bb, &fid)) in arm_blocks.iter().zip(targets.iter()).enumerate() {
                b.switch_to_block(arm_bb);
                let val = emit_wrapped_target(&mut b, proto_obj, method_sym, idx, fid);
                b.emit_void(Op::Branch { dest: b_wide_merge });
                wide_inputs.push((arm_bb, val));
            }

            b.switch_to_block(b_wide_merge);
            let wide_phi = b.emit_phi(wide_inputs, Ty::Any);
            let wide_root = b.emit_val(Op::Mov { src: wide_phi }, Ty::Any);

            // 2) Verifier-valid 47-diamond chained binary `Op::Phi` ladder feeding a natural
            //    2-block CFG loop (`b_loop_hdr` <-> `b_loop_latch` -> `b_exit`):
            let mut chain_cur = emit_wrapped_target(&mut b, proto_obj, method_sym, 47, targets[47]);
            for idx in (0..47usize).rev() {
                let b_then = b.new_block();
                let b_else = b.new_block();
                let b_join = b.new_block();
                b.emit_void(Op::CondBranch {
                    cond,
                    true_dest: b_then,
                    false_dest: b_else,
                });

                b.switch_to_block(b_then);
                let bv = emit_wrapped_target(&mut b, proto_obj, method_sym, idx, targets[idx]);
                b.emit_void(Op::Branch { dest: b_join });

                b.switch_to_block(b_else);
                b.emit_void(Op::Branch { dest: b_join });

                b.switch_to_block(b_join);
                chain_cur = b.emit_phi(vec![(b_then, bv), (b_else, chain_cur)], Ty::Any);
            }

            let preheader_bb = b.current_block();
            let b_loop_hdr = b.new_block();
            let b_loop_latch = b.new_block();
            let b_exit = b.new_block();
            b.emit_void(Op::Branch { dest: b_loop_hdr });

            b.switch_to_block(b_loop_hdr);
            let (loop_phi_iid, loop_phi) = b.emit_val_with_id(
                Op::Phi {
                    entries: vec![
                        erek_ir::PhiInput::normal(preheader_bb, chain_cur),
                        erek_ir::PhiInput::normal(b_loop_latch, chain_cur),
                    ],
                },
                Ty::Any,
            );
            b.emit_void(Op::CondBranch {
                cond,
                true_dest: b_loop_latch,
                false_dest: b_exit,
            });

            b.switch_to_block(b_loop_latch);
            let latch_wrap = b.emit_val(Op::AllocClosure { func: loop_phi }, Ty::Any);
            let latch_mov = b.emit_val(Op::Mov { src: latch_wrap }, Ty::Any);
            b.emit_void(Op::Branch { dest: b_loop_hdr });
            if let Some(Op::Phi { entries }) =
                b.module_mut().inst_mut(loop_phi_iid).map(|i| &mut i.op)
            {
                entries[1].value = latch_mov;
            }

            b.switch_to_block(b_exit);
            let chain_root = b.emit_val(Op::Mov { src: loop_phi }, Ty::Any);
            b.ret(Some(chain_root));
            (b.finish(), wide_root, chain_root)
        };
        m.module_record_mut(mrid).expect("module record").entry_func = Some(f_main);

        let vrep = erek_ir::verify_module(&m);
        assert!(
            vrep.is_ok(),
            "positive 48-way switch + 48-hop cyclic loop Phi fixture must verify cleanly: {vrep:?}"
        );

        let mut wide_out = Vec::new();
        peel_value_to_funcs(&m, wide_root, &mut wide_out);
        assert_eq!(
            wide_out, targets,
            "wide 48-arm Phi + closure chain must preserve all 48 targets in order"
        );

        let mut chain_out = Vec::new();
        peel_value_to_funcs(&m, chain_root, &mut chain_out);
        assert_eq!(
            chain_out, targets,
            "48-hop cyclic loop Phi ladder must terminate cleanly and recover all 48 targets"
        );

        // 3) Isolated unverified sub-fixture exercising defensive `Op::LoadConst(MethodRef)`
        //    and out-of-range `FuncId` filtering without mutating `out[..start]`:
        let mut unverified = t70_mod();
        let (u_fn, u_bb) = t70_fn(&mut unverified, "unv_target", 0);
        emit_void(&mut unverified, u_bb, Op::Return { value: None });
        let (u_main, u_main_bb) = t70_fn(&mut unverified, "func_main_0", 0);
        unverified.functions[u_main.index()].role = FuncRole::ModuleInit;
        let unv_mref_cid = unverified.consts.intern(Const::method_ref(u_fn));
        let unv_load = emit_val(&mut unverified, u_main_bb, Op::LoadConst(unv_mref_cid));
        let unv_mov = emit_val(&mut unverified, u_main_bb, Op::Mov { src: unv_load });
        emit_void(&mut unverified, u_main_bb, Op::Return { value: None });

        let pre_oob_sentinel = FuncId::new(9_999);
        let new_oob_ref = unverified
            .consts
            .push(Const::method_ref(FuncId::new(8_888)));
        let mixed_arr = unverified
            .consts
            .push_array(vec![unv_mref_cid, new_oob_ref]);
        assert!(
            !erek_ir::verify_module(&unverified).is_ok(),
            "LoadConst(MethodRef) and out-of-range FuncId are intentionally unverified"
        );

        let mut unv_peel_out = Vec::new();
        peel_value_to_funcs(&unverified, unv_mov, &mut unv_peel_out);
        assert_eq!(unv_peel_out, vec![u_fn]);

        let mut const_out = vec![pre_oob_sentinel];
        collect_const_funcs(&unverified, mixed_arr, &mut const_out);
        assert_eq!(
            const_out,
            vec![pre_oob_sentinel, u_fn],
            "collect_const_funcs must filter newly pushed out-of-bounds FuncIds without mutating pre-existing prefix"
        );
    }

    #[test]
    fn static_call_name_candidates_indexed_resolves_multi_interface_default_overrides() {
        use erek_analysis::callgraph::CallGraph;
        use erek_analysis::dataflow::ifds::CallGraphOracle;
        use erek_ir::frame::FrameAbi;
        use erek_ir::module::{Signature, SourceLang};

        #[derive(Debug)]
        struct NativeOverrideRules;
        impl PlatformNameRules for NativeOverrideRules {
            fn static_callee_candidates(
                &self,
                class_descriptor: &str,
                method_name: &str,
                is_static: bool,
                is_native: bool,
                out: &mut Vec<String>,
            ) {
                if class_descriptor == "Lpkg/Impl;" && !is_static && is_native {
                    out.push(format!("platform.native.{method_name}"));
                }
            }
        }

        let mut m = Module::with_dialect(Dialect::StaticArkTS);
        let push_cls = |m: &mut Module,
                        desc: &str,
                        name: &str,
                        modifiers: Modifiers,
                        role: ClassRole,
                        interfaces: Vec<ClassId>|
         -> ClassId {
            let cid = ClassId::new(m.classes.len() as u32);
            let dsym = m.sym.intern(desc);
            let nsym = m.sym.intern(name);
            let mut cls = ClassData::new(dsym, nsym);
            cls.modifiers = modifiers;
            cls.source_lang = SourceLang::ArkTS;
            cls.role = role;
            cls.interfaces = interfaces;
            m.classes.push(cls);
            cid
        };
        let push_method = |m: &mut Module,
                           class_id: ClassId,
                           name: &str,
                           modifiers: Modifiers,
                           role: FuncRole,
                           explicit_params: Vec<Ty>|
         -> (FuncId, Vec<ValueId>, Option<BlockId>) {
            let fid = FuncId::new(m.functions.len() as u32);
            let nsym = m.sym.intern(name);
            let is_static = modifiers.contains(Modifiers::STATIC);
            let mut fd = FunctionData::with_dialect_and_modifiers(
                class_id,
                nsym,
                FunctionKind::Function,
                Dialect::StaticArkTS,
                modifiers,
            );
            fd.role = role;
            fd.frame_abi = FrameAbi::for_static_arkts(is_static);
            let mut full_params =
                Vec::with_capacity(usize::from(!is_static) + explicit_params.len());
            if !is_static {
                full_params.push(Ty::Static(StaticTy::Reference(class_id)));
            }
            full_params.extend(explicit_params);
            let mut pvals = Vec::with_capacity(full_params.len());
            for (idx, pty) in full_params.iter().enumerate() {
                let vid = ValueId::new(m.values.len() as u32);
                m.values.push(Value {
                    def: ValueDef::Param(idx as u16),
                    ty: pty.clone(),
                });
                pvals.push(vid);
            }
            fd.params = pvals.clone();
            fd.sig = Some(Signature {
                return_ty: Some(Ty::Static(StaticTy::Void)),
                param_tys: full_params,
            });
            let bodyless = fd.is_bodyless();
            m.functions.push(fd);
            m.classes[class_id.index()].methods.push(fid);
            let bb = (!bodyless).then(|| {
                let bid = BlockId::new(m.blocks.len() as u32);
                m.blocks.push(Block::default());
                m.functions[fid.index()].blocks.push(bid);
                bid
            });
            (fid, pvals, bb)
        };

        let glob_cid = push_cls(
            &mut m,
            "Lpkg/ETSGLOBAL;",
            "pkg.ETSGLOBAL",
            Modifiers::PUBLIC,
            ClassRole::Global,
            Vec::new(),
        );
        let str_cid = push_cls(
            &mut m,
            "Lstd/core/String;",
            "std.core.String",
            Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
            ClassRole::Normal,
            Vec::new(),
        );
        let str_ty = Ty::Static(StaticTy::Reference(str_cid));

        // `InterfaceA` defines non-native default methods (`!NATIVE`, `!ABSTRACT`).
        let iface_a = push_cls(
            &mut m,
            "Lpkg/InterfaceA;",
            "pkg.InterfaceA",
            Modifiers::PUBLIC.union(Modifiers::INTERFACE),
            ClassRole::Normal,
            Vec::new(),
        );
        let (ia_virt, _, b_ia_virt) = push_method(
            &mut m,
            iface_a,
            "sinkVirt",
            Modifiers::PUBLIC,
            FuncRole::Normal,
            vec![str_ty.clone()],
        );
        emit_void(&mut m, b_ia_virt.expect("body"), Op::Return { value: None });
        let (_, _, b_ia_named) = push_method(
            &mut m,
            iface_a,
            "sinkNamed",
            Modifiers::PUBLIC,
            FuncRole::Normal,
            vec![str_ty.clone()],
        );
        emit_void(
            &mut m,
            b_ia_named.expect("body"),
            Op::Return { value: None },
        );

        // `InterfaceB extends InterfaceA` overrides both as `NATIVE` default interface methods (`#146`).
        let iface_b = push_cls(
            &mut m,
            "Lpkg/InterfaceB;",
            "pkg.InterfaceB",
            Modifiers::PUBLIC.union(Modifiers::INTERFACE),
            ClassRole::Normal,
            vec![iface_a],
        );
        let (ib_virt_native, _, _) = push_method(
            &mut m,
            iface_b,
            "sinkVirt",
            Modifiers::PUBLIC.union(Modifiers::NATIVE),
            FuncRole::Normal,
            vec![str_ty.clone()],
        );
        let _ = push_method(
            &mut m,
            iface_b,
            "sinkNamed",
            Modifiers::PUBLIC.union(Modifiers::NATIVE),
            FuncRole::Normal,
            vec![str_ty.clone()],
        );

        // `Impl` lists `InterfaceA` first so maximally-specific subtyping (`InterfaceB <: InterfaceA`) is required.
        let impl_cid = push_cls(
            &mut m,
            "Lpkg/Impl;",
            "pkg.Impl",
            Modifiers::PUBLIC,
            ClassRole::Normal,
            vec![iface_a, iface_b],
        );

        let (caller_fid, _, b_caller_opt) = push_method(
            &mut m,
            glob_cid,
            "<cctor>",
            Modifiers::PUBLIC.union(Modifiers::STATIC),
            FuncRole::ModuleInit,
            Vec::new(),
        );
        let b_caller = b_caller_opt.expect("cctor body");
        let recv_iid = erek_ir::InstId::new(m.insts.len() as u32);
        let recv_vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op: Op::NewObject { class: impl_cid },
            result: Some(recv_vid),
            block: b_caller,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(recv_iid),
            ty: Ty::Static(StaticTy::Reference(impl_cid)),
        });
        m.blocks[b_caller.index()].insts.push(recv_iid);

        let msg_sym = m.sym.intern("payload");
        let msg_const = m.consts.push(Const::String(msg_sym));
        let msg_iid = erek_ir::InstId::new(m.insts.len() as u32);
        let msg_vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op: Op::LoadConst(msg_const),
            result: Some(msg_vid),
            block: b_caller,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(msg_iid),
            ty: str_ty,
        });
        m.blocks[b_caller.index()].insts.push(msg_iid);

        let virt_iid = erek_ir::InstId::new(m.insts.len() as u32);
        let virt_vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op: Op::CallVirt {
                callee: ia_virt,
                receiver: recv_vid,
                args: Box::new([msg_vid]),
            },
            result: Some(virt_vid),
            block: b_caller,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(virt_iid),
            ty: Ty::Static(StaticTy::Void),
        });
        m.blocks[b_caller.index()].insts.push(virt_iid);

        let direct_native_virt_iid = erek_ir::InstId::new(m.insts.len() as u32);
        let direct_native_virt_vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op: Op::CallVirt {
                callee: ib_virt_native,
                receiver: recv_vid,
                args: Box::new([msg_vid]),
            },
            result: Some(direct_native_virt_vid),
            block: b_caller,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(direct_native_virt_iid),
            ty: Ty::Static(StaticTy::Void),
        });
        m.blocks[b_caller.index()]
            .insts
            .push(direct_native_virt_iid);

        let named_sym = m.sym.intern("sinkNamed");
        let named_iid = erek_ir::InstId::new(m.insts.len() as u32);
        let named_vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op: Op::EtsCallByName {
                receiver: recv_vid,
                method: named_sym,
                args: Box::new([msg_vid]),
            },
            result: Some(named_vid),
            block: b_caller,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(named_iid),
            ty: Ty::Static(StaticTy::Void),
        });
        m.blocks[b_caller.index()].insts.push(named_iid);
        emit_void(&mut m, b_caller, Op::Return { value: None });

        let verify = erek_ir::verify_module(&m);
        assert!(verify.is_ok(), "fixture must verify cleanly: {verify:?}");

        let links = ModuleLinkTable::build(&m);
        let cg = CallGraph::build_with_links(&m, &links);
        let static_dispatch = cg.static_dispatch_for(&m);
        let ps = ClassPropStores::build_with_links(&m, &links);
        let rules = NativeOverrideRules;

        for iid in [virt_iid, direct_native_virt_iid, named_iid] {
            let inst = m.inst(iid).expect("call inst");
            let callees = cg.callees_of_call_at(iid);
            let indexed = call_inst_name_candidates_indexed(
                CallInstCandidateCtx {
                    module: &m,
                    links: &links,
                    prop_stores: Some(&ps),
                    static_dispatch: Some(&static_dispatch),
                    name_rules: Some(&rules),
                },
                caller_fid,
                inst,
                callees,
            );
            let unindexed = call_inst_name_candidates_with_rules(
                &m,
                &links,
                Some(&ps),
                Some(&rules),
                caller_fid,
                inst,
                callees,
            );
            assert_eq!(indexed, unindexed);
        }

        let virt_cands = static_call_name_candidates_indexed(
            &m,
            Some(&static_dispatch),
            m.inst(virt_iid).expect("virt"),
            cg.callees_of_call_at(virt_iid),
            Some(&rules),
        );
        assert!(
            virt_cands.contains(&"sinkVirt".to_owned())
                && virt_cands.contains(&"platform.native.sinkVirt".to_owned()),
            "CallVirt must observe InterfaceB's overriding NATIVE default method (#146): {virt_cands:?}"
        );

        let direct_native_cands = static_call_name_candidates_indexed(
            &m,
            Some(&static_dispatch),
            m.inst(direct_native_virt_iid).expect("direct native virt"),
            cg.callees_of_call_at(direct_native_virt_iid),
            Some(&rules),
        );
        assert!(
            direct_native_cands.contains(&"sinkVirt".to_owned())
                && direct_native_cands.contains(&"platform.native.sinkVirt".to_owned()),
            "CallVirt with decl_is_native=true must short-circuit receiver lookup while preserving native candidates (#146): {direct_native_cands:?}"
        );

        let named_cands = static_call_name_candidates_indexed(
            &m,
            Some(&static_dispatch),
            m.inst(named_iid).expect("named"),
            cg.callees_of_call_at(named_iid),
            Some(&rules),
        );
        assert!(
            named_cands.contains(&"sinkNamed".to_owned())
                && named_cands.contains(&"platform.native.sinkNamed".to_owned()),
            "EtsCallByName must observe InterfaceB's overriding NATIVE default method (#146): {named_cands:?}"
        );
    }

    #[test]
    fn param_sdk_receivers_converge_beyond_eight_callback_hops_and_cap_cyclic_then() {
        #[derive(Debug)]
        struct DeepSdkRules;

        impl PlatformNameRules for DeepSdkRules {
            fn factory_return_type(&self, callee_cand: &str) -> Option<&'static str> {
                match callee_cand {
                    "SdkRoot.step0" => Some("SdkH1"),
                    "SdkH1.next" => Some("SdkH2"),
                    "SdkH2.next" => Some("SdkH3"),
                    "SdkH3.next" => Some("SdkH4"),
                    "SdkH4.next" => Some("SdkH5"),
                    "SdkH5.next" => Some("SdkH6"),
                    "SdkH6.next" => Some("SdkH7"),
                    "SdkH7.next" => Some("SdkH8"),
                    "SdkH8.next" => Some("SdkH9"),
                    "SdkH9.next" => Some("SdkH10"),
                    "SdkH10.next" => Some("SdkH11"),
                    _ => None,
                }
            }

            fn factory_callback_payload_formal(
                &self,
                _callee_cand: &str,
                _declared_visible_formals: usize,
            ) -> CallbackPayloadSlot {
                CallbackPayloadSlot::Formal(0)
            }

            fn is_sdk_receiver_candidate(&self, cand: &str) -> bool {
                cand.starts_with("Sdk")
            }
        }

        let mut m = Module::new();
        let d_rec = m.sym.intern("LDeepSdkCallbacks;");
        let cid = ClassId::new(0);
        m.classes.push(ClassData::new(d_rec, d_rec));

        let mk_fn = |m: &mut Module, name: &str, visible_params: u16| -> (FuncId, BlockId) {
            let sym = m.sym.intern(name);
            let fid = FuncId::new(m.functions.len() as u32);
            let mut fd = FunctionData::new(cid, sym, FunctionKind::Function);
            for i in 0..(3 + visible_params) {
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
            m.classes[0].methods.push(fid);
            (fid, bid)
        };
        let emit_v = |m: &mut Module, b: BlockId, op: Op| -> ValueId {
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
            vid
        };
        let emit_none = |m: &mut Module, b: BlockId, op: Op| {
            let iid = InstId::new(m.insts.len() as u32);
            m.insts.push(Inst {
                op,
                result: None,
                block: b,
                loc: None,
            });
            m.blocks[b.index()].insts.push(iid);
        };

        let s_root = m.sym.intern("SdkRoot");
        let s_step0 = m.sym.intern("step0");
        let s_next = m.sym.intern("next");
        let s_finish = m.sym.intern("finishSink");
        let s_sub = m.sym.intern("sub");
        let s_then = m.sym.intern("then");

        let (_f_entry, b_entry) = mk_fn(&mut m, "entry", 0);
        let mut cbs = Vec::new();
        for idx in 1..=11usize {
            cbs.push(mk_fn(&mut m, &format!("cb{idx}"), 1));
        }
        let (f_cyc, b_cyc) = mk_fn(&mut m, "cyclicThenCb", 1);

        // `entry`: `SdkRoot.step0(cb1)` and `SdkH1_prom.then(cyclicThenCb)`.
        let v_root = emit_v(
            &mut m,
            b_entry,
            Op::TryGetGlobal {
                name: s_root,
                default: None,
            },
        );
        let v_step0 = emit_v(
            &mut m,
            b_entry,
            Op::LoadProp {
                object: v_root,
                name: s_step0,
            },
        );
        let v_cb1 = emit_v(
            &mut m,
            b_entry,
            Op::DefineFunc {
                body: cbs[0].0,
                env: erek_ir::op::EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let v_prom = emit_v(
            &mut m,
            b_entry,
            Op::Call {
                callee: v_step0,
                this: Some(v_root),
                args: vec![v_cb1],
                kind: CallKind::Dynamic,
            },
        );
        let v_prom_then = emit_v(
            &mut m,
            b_entry,
            Op::LoadProp {
                object: v_prom,
                name: s_then,
            },
        );
        let v_cyc_fn = emit_v(
            &mut m,
            b_entry,
            Op::DefineFunc {
                body: f_cyc,
                env: erek_ir::op::EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        emit_none(
            &mut m,
            b_entry,
            Op::Call {
                callee: v_prom_then,
                this: Some(v_prom),
                args: vec![v_cyc_fn],
                kind: CallKind::Dynamic,
            },
        );
        emit_none(&mut m, b_entry, Op::Return { value: None });

        // Self-cyclic `.then`: `cyclicThenCb(p) { p.sub.then(cyclicThenCb); }`
        let p_cyc = m.functions[f_cyc.index()].params[3];
        let v_psub = emit_v(
            &mut m,
            b_cyc,
            Op::LoadProp {
                object: p_cyc,
                name: s_sub,
            },
        );
        let v_psub_then = emit_v(
            &mut m,
            b_cyc,
            Op::LoadProp {
                object: v_psub,
                name: s_then,
            },
        );
        let v_self_fn = emit_v(
            &mut m,
            b_cyc,
            Op::DefineFunc {
                body: f_cyc,
                env: erek_ir::op::EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        emit_none(
            &mut m,
            b_cyc,
            Op::Call {
                callee: v_psub_then,
                this: Some(v_psub),
                args: vec![v_self_fn],
                kind: CallKind::Dynamic,
            },
        );
        emit_none(&mut m, b_cyc, Op::Return { value: None });

        // 11-hop callback chain (`cb1 -> cb2 -> ... -> cb11`), exceeding the old 8-round limit.
        for step in 0..10usize {
            let (cb_fid, cb_bid) = cbs[step];
            let next_cb_fid = cbs[step + 1].0;
            let p_h = m.functions[cb_fid.index()].params[3];
            let v_next_m = emit_v(
                &mut m,
                cb_bid,
                Op::LoadProp {
                    object: p_h,
                    name: s_next,
                },
            );
            let v_next_cb = emit_v(
                &mut m,
                cb_bid,
                Op::DefineFunc {
                    body: next_cb_fid,
                    env: erek_ir::op::EnvBase::Current,
                    captures: Vec::new(),
                    length: 1,
                },
            );
            emit_none(
                &mut m,
                cb_bid,
                Op::Call {
                    callee: v_next_m,
                    this: Some(p_h),
                    args: vec![v_next_cb],
                    kind: CallKind::Dynamic,
                },
            );
            emit_none(&mut m, cb_bid, Op::Return { value: None });
        }

        let (f_cb11, b_cb11) = cbs[10];
        let p_h11 = m.functions[f_cb11.index()].params[3];
        let v_leaf_callee = emit_v(
            &mut m,
            b_cb11,
            Op::LoadProp {
                object: p_h11,
                name: s_finish,
            },
        );
        emit_none(&mut m, b_cb11, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let ps = ClassPropStores::build_with_links(&m, &links);
        let rules = DeepSdkRules;

        let leaf_cands = callee_name_candidates_indexed_with_rules(
            &m,
            &links,
            Some(&ps),
            Some(&rules),
            f_cb11,
            v_leaf_callee,
        );
        assert_eq!(
            leaf_cands,
            vec!["SdkH11.finishSink".to_owned()],
            "11-hop SDK callback formal receiver chain must converge beyond 8 rounds"
        );
    }

    #[test]
    fn thirty_five_sdk_factories_sharing_one_callback_and_forty_level_chain_converge() {
        #[derive(Debug)]
        struct LargeCatalogSdkRules {
            factory_map: HashMap<String, &'static str>,
            chain_map: HashMap<String, &'static str>,
        }

        impl LargeCatalogSdkRules {
            fn build_catalog() -> Self {
                let mut factory_map = HashMap::new();
                for i in 1..=35usize {
                    let ret: &'static str = Box::leak(format!("Sdk{i}").into_boxed_str());
                    factory_map.insert(format!("SdkCatalog.open{i}"), ret);
                }
                let mut chain_map = HashMap::new();
                for step in 0..40usize {
                    let ret: &'static str =
                        Box::leak(format!("SdkChain{}", step + 1).into_boxed_str());
                    let key = if step == 0 {
                        "SdkChain0.start".to_owned()
                    } else {
                        format!("SdkChain{step}.next")
                    };
                    chain_map.insert(key, ret);
                }
                Self {
                    factory_map,
                    chain_map,
                }
            }
        }

        impl PlatformNameRules for LargeCatalogSdkRules {
            fn factory_return_type(&self, callee_cand: &str) -> Option<&'static str> {
                self.factory_map
                    .get(callee_cand)
                    .or_else(|| self.chain_map.get(callee_cand))
                    .copied()
            }

            fn factory_callback_payload_formal(
                &self,
                _callee_cand: &str,
                _declared_visible_formals: usize,
            ) -> CallbackPayloadSlot {
                CallbackPayloadSlot::Formal(0)
            }

            fn is_sdk_receiver_candidate(&self, cand: &str) -> bool {
                cand.starts_with("Sdk")
            }
        }

        let mut m = Module::new();
        let d_rec = m.sym.intern("LLargeSdkCatalog;");
        let cid = ClassId::new(0);
        m.classes.push(ClassData::new(d_rec, d_rec));

        let mk_fn = |m: &mut Module, name: &str, visible_params: u16| -> (FuncId, BlockId) {
            let sym = m.sym.intern(name);
            let fid = FuncId::new(m.functions.len() as u32);
            let mut fd = FunctionData::new(cid, sym, FunctionKind::Function);
            for i in 0..(3 + visible_params) {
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
            m.classes[0].methods.push(fid);
            (fid, bid)
        };
        let emit_v = |m: &mut Module, b: BlockId, op: Op| -> ValueId {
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
            vid
        };
        let emit_none = |m: &mut Module, b: BlockId, op: Op| {
            let iid = InstId::new(m.insts.len() as u32);
            m.insts.push(Inst {
                op,
                result: None,
                block: b,
                loc: None,
            });
            m.blocks[b.index()].insts.push(iid);
        };

        let s_read = m.sym.intern("read");
        let s_next = m.sym.intern("next");
        let s_start = m.sym.intern("start");
        let s_cat = m.sym.intern("SdkCatalog");
        let s_chain0 = m.sym.intern("SdkChain0");

        // Shared callback `sharedCb(p) { p.read(); }` passed to 35 distinct SDK factories.
        let (f_shared_cb, b_shared_cb) = mk_fn(&mut m, "sharedCb", 1);
        let p_shared = m.functions[f_shared_cb.index()].params[3];
        let v_shared_read = emit_v(
            &mut m,
            b_shared_cb,
            Op::LoadProp {
                object: p_shared,
                name: s_read,
            },
        );
        emit_none(&mut m, b_shared_cb, Op::Return { value: None });

        // Declare the 40 nested chain callbacks in REVERSE order (`chainCb40` .. `chainCb1`)
        // before `entry` so initial worklist order visits children before parents.
        let mut chain_cbs: Vec<(FuncId, BlockId)> =
            (0..40).map(|_| (FuncId::new(0), BlockId::new(0))).collect();
        for idx in (1..=40usize).rev() {
            chain_cbs[idx - 1] = mk_fn(&mut m, &format!("chainCb{idx}"), 1);
        }
        let (f_cb40, b_cb40) = chain_cbs[39];
        let p_cb40 = m.functions[f_cb40.index()].params[3];
        let v_cb40_read = emit_v(
            &mut m,
            b_cb40,
            Op::LoadProp {
                object: p_cb40,
                name: s_read,
            },
        );
        emit_none(&mut m, b_cb40, Op::Return { value: None });

        for step in (0..39usize).rev() {
            let (cb_fid, cb_bid) = chain_cbs[step];
            let next_fid = chain_cbs[step + 1].0;
            let p_h = m.functions[cb_fid.index()].params[3];
            let v_next = emit_v(
                &mut m,
                cb_bid,
                Op::LoadProp {
                    object: p_h,
                    name: s_next,
                },
            );
            let v_next_cb = emit_v(
                &mut m,
                cb_bid,
                Op::DefineFunc {
                    body: next_fid,
                    env: erek_ir::op::EnvBase::Current,
                    captures: Vec::new(),
                    length: 1,
                },
            );
            emit_none(
                &mut m,
                cb_bid,
                Op::Call {
                    callee: v_next,
                    this: Some(p_h),
                    args: vec![v_next_cb],
                    kind: CallKind::Dynamic,
                },
            );
            emit_none(&mut m, cb_bid, Op::Return { value: None });
        }

        let (_f_entry, b_entry) = mk_fn(&mut m, "entry", 0);
        let v_cat = emit_v(
            &mut m,
            b_entry,
            Op::TryGetGlobal {
                name: s_cat,
                default: None,
            },
        );
        let v_shared_fn = emit_v(
            &mut m,
            b_entry,
            Op::DefineFunc {
                body: f_shared_cb,
                env: erek_ir::op::EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        for i in 1..=35usize {
            let s_open = m.sym.intern(&format!("open{i}"));
            let v_open = emit_v(
                &mut m,
                b_entry,
                Op::LoadProp {
                    object: v_cat,
                    name: s_open,
                },
            );
            emit_none(
                &mut m,
                b_entry,
                Op::Call {
                    callee: v_open,
                    this: Some(v_cat),
                    args: vec![v_shared_fn],
                    kind: CallKind::Dynamic,
                },
            );
        }

        let v_chain0 = emit_v(
            &mut m,
            b_entry,
            Op::TryGetGlobal {
                name: s_chain0,
                default: None,
            },
        );
        let v_start = emit_v(
            &mut m,
            b_entry,
            Op::LoadProp {
                object: v_chain0,
                name: s_start,
            },
        );
        let v_cb1_fn = emit_v(
            &mut m,
            b_entry,
            Op::DefineFunc {
                body: chain_cbs[0].0,
                env: erek_ir::op::EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        emit_none(
            &mut m,
            b_entry,
            Op::Call {
                callee: v_start,
                this: Some(v_chain0),
                args: vec![v_cb1_fn],
                kind: CallKind::Dynamic,
            },
        );
        emit_none(&mut m, b_entry, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let ps = ClassPropStores::build_with_links(&m, &links);
        let rules = LargeCatalogSdkRules::build_catalog();

        let shared_cands = callee_name_candidates_indexed_with_rules(
            &m,
            &links,
            Some(&ps),
            Some(&rules),
            f_shared_cb,
            v_shared_read,
        );
        assert_eq!(shared_cands.len(), 35);
        for i in 1..=35usize {
            let expected = format!("Sdk{i}.read");
            assert!(
                shared_cands.contains(&expected),
                "missing factory candidate {expected} in {shared_cands:?}"
            );
        }

        let chain40_cands = callee_name_candidates_indexed_with_rules(
            &m,
            &links,
            Some(&ps),
            Some(&rules),
            f_cb40,
            v_cb40_read,
        );
        assert_eq!(chain40_cands, vec!["SdkChain40.read".to_owned()]);
    }

    #[test]
    fn two_hundred_sixty_sdk_factories_plus_then_preserve_sdk_secret_in_both_orders_linearly() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::platform::{CallbackPayloadSlot, PlatformNameRules};
        use erek_ir::ValueDef;
        use erek_ir::function::{Block, FunctionData, Inst, Value};
        use erek_ir::id::BlockId;
        use erek_ir::module::{ClassData, FunctionKind};
        use erek_ir::ty::Ty;

        #[derive(Debug)]
        struct TwoSixtyPlusThenRules {
            factories: HashMap<String, &'static str>,
            factory_queries: AtomicUsize,
        }

        impl TwoSixtyPlusThenRules {
            fn build_catalog() -> Self {
                let mut factories = HashMap::new();
                for i in 1..=260usize {
                    let ret: &'static str = Box::leak(format!("Sdk{i}").into_boxed_str());
                    factories.insert(format!("SdkCatalog.open{i}"), ret);
                }
                Self {
                    factories,
                    factory_queries: AtomicUsize::new(0),
                }
            }
        }

        impl PlatformNameRules for TwoSixtyPlusThenRules {
            fn factory_return_type(&self, callee_cand: &str) -> Option<&'static str> {
                self.factory_queries.fetch_add(1, Ordering::Relaxed);
                self.factories.get(callee_cand).copied()
            }

            fn factory_callback_payload_formal(
                &self,
                _callee_cand: &str,
                _declared_visible_formals: usize,
            ) -> CallbackPayloadSlot {
                CallbackPayloadSlot::Formal(0)
            }

            fn is_sdk_receiver_candidate(&self, cand: &str) -> bool {
                cand.starts_with("Sdk")
            }
        }

        for then_first in [false, true] {
            let mut m = Module::new();
            let d_rec = m.sym.intern("LTwoSixtyPlusThen;");
            let cid = ClassId::new(0);
            m.classes.push(ClassData::new(d_rec, d_rec));

            let mk_fn = |m: &mut Module, name: &str, visible_params: u16| -> (FuncId, BlockId) {
                let sym = m.sym.intern(name);
                let fid = FuncId::new(m.functions.len() as u32);
                let mut fd = FunctionData::new(cid, sym, FunctionKind::Function);
                for i in 0..(3 + visible_params) {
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
                m.classes[0].methods.push(fid);
                (fid, bid)
            };
            let emit_v = |m: &mut Module, b: BlockId, op: Op| -> ValueId {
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
                vid
            };
            let emit_none = |m: &mut Module, b: BlockId, op: Op| {
                let iid = InstId::new(m.insts.len() as u32);
                m.insts.push(Inst {
                    op,
                    result: None,
                    block: b,
                    loc: None,
                });
                m.blocks[b.index()].insts.push(iid);
            };

            let s_read = m.sym.intern("read");
            let s_then = m.sym.intern("then");
            let s_cat = m.sym.intern("SdkCatalog");
            let s_secret = m.sym.intern("SdkSecret");

            let (f_cb, b_cb) = mk_fn(&mut m, "sharedCb260", 1);
            let p0 = m.functions[f_cb.index()].params[3];
            let v_read = emit_v(
                &mut m,
                b_cb,
                Op::LoadProp {
                    object: p0,
                    name: s_read,
                },
            );
            emit_none(&mut m, b_cb, Op::Return { value: None });

            let (_f_entry, b_entry) = mk_fn(&mut m, "entry260", 0);
            let v_cat = emit_v(
                &mut m,
                b_entry,
                Op::TryGetGlobal {
                    name: s_cat,
                    default: None,
                },
            );
            let v_secret = emit_v(
                &mut m,
                b_entry,
                Op::TryGetGlobal {
                    name: s_secret,
                    default: None,
                },
            );
            let v_cb = emit_v(
                &mut m,
                b_entry,
                Op::DefineFunc {
                    body: f_cb,
                    env: erek_ir::op::EnvBase::Current,
                    captures: Vec::new(),
                    length: 1,
                },
            );

            let emit_then = |m: &mut Module| {
                let v_then = emit_v(
                    m,
                    b_entry,
                    Op::LoadProp {
                        object: v_secret,
                        name: s_then,
                    },
                );
                emit_none(
                    m,
                    b_entry,
                    Op::Call {
                        callee: v_then,
                        this: Some(v_secret),
                        args: vec![v_cb],
                        kind: CallKind::Dynamic,
                    },
                );
            };
            let emit_factories = |m: &mut Module| {
                for i in 1..=260usize {
                    let s_open = m.sym.intern(&format!("open{i}"));
                    let v_open = emit_v(
                        m,
                        b_entry,
                        Op::LoadProp {
                            object: v_cat,
                            name: s_open,
                        },
                    );
                    emit_none(
                        m,
                        b_entry,
                        Op::Call {
                            callee: v_open,
                            this: Some(v_cat),
                            args: vec![v_cb],
                            kind: CallKind::Dynamic,
                        },
                    );
                }
            };

            if then_first {
                emit_then(&mut m);
                emit_factories(&mut m);
            } else {
                emit_factories(&mut m);
                emit_then(&mut m);
            }
            emit_none(&mut m, b_entry, Op::Return { value: None });

            let links = ModuleLinkTable::build(&m);
            let ps = ClassPropStores::build_with_links(&m, &links);
            let rules = TwoSixtyPlusThenRules::build_catalog();

            let cands = callee_name_candidates_indexed_with_rules(
                &m,
                &links,
                Some(&ps),
                Some(&rules),
                f_cb,
                v_read,
            );
            assert_eq!(
                cands.len(),
                261,
                "then_first={then_first}: expected all 260 factory candidates + SdkSecret"
            );
            assert!(
                cands.contains(&"SdkSecret.read".to_owned()),
                "then_first={then_first}: SdkSecret.read must not be dropped by direct factories"
            );
            assert!(cands.contains(&"Sdk260.read".to_owned()));
            // Each of the 261 call sites (260 `open_i(cb)` + 1 `SdkSecret.then(cb)`) must be
            // evaluated exactly once (`261` total queries, zero O(N^2) sibling wakeups).
            let queries = rules.factory_queries.load(Ordering::Relaxed);
            assert_eq!(
                queries, 261,
                "then_first={then_first}: pure callback must wake 0 external sites (got {queries} factory queries)"
            );
        }
    }

    #[test]
    fn five_hundred_callbacks_and_one_thousand_this_data_methods_converge_linearly() {
        use crate::platform::{CallbackPayloadSlot, PlatformNameRules};
        use erek_ir::op::EnvBase;

        #[derive(Debug)]
        struct WaveBatchRules;
        impl PlatformNameRules for WaveBatchRules {
            fn factory_return_type(&self, callee_cand: &str) -> Option<&'static str> {
                callee_cand
                    .starts_with("SdkFactory.open")
                    .then_some("SdkPayload")
            }

            fn factory_callback_payload_formal(
                &self,
                _callee_cand: &str,
                _declared_visible_formals: usize,
            ) -> CallbackPayloadSlot {
                CallbackPayloadSlot::Formal(0)
            }

            fn is_sdk_receiver_candidate(&self, cand: &str) -> bool {
                cand.starts_with("Sdk")
            }
        }

        const N_CBS: usize = 500;
        const N_METHODS: usize = 1_000;

        let mut m = t70_mod();
        let s_fac = m.sym.intern("SdkFactory");

        let (f_ctor, b_ctor) = t70_fn(&mut m, "HubCtor", 0);
        emit_void(&mut m, b_ctor, Op::Return { value: None });

        let (f_final_cb, b_final_cb) = t70_fn(&mut m, "finalThenCb", 1);
        let p_final = m.functions[f_final_cb.index()].params[3];
        let v_final_read = t70_load(&mut m, b_final_cb, p_final, "read");
        emit_void(&mut m, b_final_cb, Op::Return { value: None });

        let c_null = m.consts.intern(Const::Null);
        let mut method_fids = Vec::with_capacity(N_METHODS);
        for k in 0..N_METHODS {
            let (mfid, mb) = t70_fn(&mut m, &format!("touchData_{k}"), 0);
            let m_this = m.functions[mfid.index()].params[2];
            let v_cur = t70_load(&mut m, mb, m_this, "data");
            let v_null = emit_val(&mut m, mb, Op::LoadConst(c_null));
            t70_store(&mut m, mb, m_this, "data", v_null);
            if k + 1 == N_METHODS {
                let v_then = t70_load(&mut m, mb, v_cur, "then");
                let v_fcb = emit_val(
                    &mut m,
                    mb,
                    Op::DefineFunc {
                        body: f_final_cb,
                        env: EnvBase::Current,
                        captures: Vec::new(),
                        length: 1,
                    },
                );
                emit_void(
                    &mut m,
                    mb,
                    Op::Call {
                        callee: v_then,
                        this: Some(v_cur),
                        args: vec![v_fcb],
                        kind: CallKind::Dynamic,
                    },
                );
            }
            emit_void(&mut m, mb, Op::Return { value: None });
            method_fids.push(mfid);
        }

        let mut cb_fids = Vec::with_capacity(N_CBS);
        for i in 0..N_CBS {
            let (cbf, cbb) = t70_fn(&mut m, &format!("sdkCb_{i}"), 1);
            let p_payload = m.functions[cbf.index()].params[3];
            let v_inst = emit_val(
                &mut m,
                cbb,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            t70_store(&mut m, cbb, v_inst, "data", p_payload);
            emit_void(&mut m, cbb, Op::Return { value: None });
            cb_fids.push(cbf);
        }

        let (f_main, b_main) = t70_fn(&mut m, "func_main_0", 0);
        m.functions[f_main.index()].role = FuncRole::ModuleInit;
        m.module_records[0].entry_func = Some(f_main);
        let _ = emit_val(
            &mut m,
            b_main,
            Op::NewLexEnv {
                num_vars: 1,
                parent: EnvBase::Current,
                kind: LexEnvKind::Plain,
            },
        );
        let v_cls = t70_cls(&mut m, b_main, f_ctor, &method_fids);
        let v_hub_inst = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: v_cls,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        emit_void(
            &mut m,
            b_main,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: v_hub_inst,
                kind: LexEnvKind::Plain,
            },
        );
        let v_fac = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_fac,
                default: None,
            },
        );
        for (i, &cbf) in cb_fids.iter().enumerate() {
            let v_open = t70_load(&mut m, b_main, v_fac, &format!("open{i}"));
            let v_cb = emit_val(
                &mut m,
                b_main,
                Op::DefineFunc {
                    body: cbf,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 1,
                },
            );
            emit_void(
                &mut m,
                b_main,
                Op::Call {
                    callee: v_open,
                    this: Some(v_fac),
                    args: vec![v_cb],
                    kind: CallKind::Dynamic,
                },
            );
        }
        emit_void(&mut m, b_main, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let ps = ClassPropStores::build_with_links(&m, &links);
        let rules = WaveBatchRules;
        let cands = callee_name_candidates_indexed_with_rules(
            &m,
            &links,
            Some(&ps),
            Some(&rules),
            f_final_cb,
            v_final_read,
        );
        assert!(
            cands.contains(&"SdkPayload.read".to_owned()),
            "expected wave-batched `this.data` propagation to resolve `SdkPayload.read`, got {cands:?}"
        );
    }

    #[test]
    fn require_module_resolves_indexed_metro_decimal_relative_and_external_records() {
        use erek_ir::consts::Const;
        use erek_ir::function::{Block, FunctionData, Inst, Value};
        use erek_ir::id::{BlockId, ModuleRecordId};
        use erek_ir::module::{
            ClassData, ClassRole, EsModule, ExportDecl, FunctionKind, ModuleRecord,
            ModuleRecordKind,
        };

        let mut m = Module::new();

        // Record 0: Numeric bundled module `42` named `"ext-ui-sdk"` (no owner_class needed for prefix).
        let s_ui_sdk = m.sym.intern("ext-ui-sdk");
        let bundled_rec_id = m.add_module_record(ModuleRecord {
            name: s_ui_sdk,
            owner_class: None,
            entry_func: None,
            kind: ModuleRecordKind::Metro { module_id: 42 },
        });
        assert_eq!(bundled_rec_id, ModuleRecordId::new(0));

        // Record 1: Internal module `"src/helper"` exporting `sendReq -> NativeHttp.request`.
        let s_helper_desc = m.sym.intern("Lsrc/helper;");
        let s_helper_name = m.sym.intern("src/helper");
        let s_send_req = m.sym.intern("sendReq");
        let cid_helper = ClassId::new(m.classes.len() as u32);
        let mut cls_helper = ClassData::new(s_helper_desc, s_helper_name);
        cls_helper.role = ClassRole::ModuleRecord;
        m.classes.push(cls_helper);
        let helper_rec_id = m.add_module_record(ModuleRecord {
            name: s_helper_name,
            owner_class: Some(cid_helper),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: Vec::new(),
                exports: vec![ExportDecl::Local {
                    export_name: s_send_req,
                    local_name: s_send_req,
                }],
                module_requests: Vec::new(),
            }),
        });
        m.classes[cid_helper.index()].module_record = Some(helper_rec_id);

        // Record 2: Caller module `"src/app"` requiring `42`, `"42"`, `"./helper"`, and `"@ext/net.http"`.
        let s_app_desc = m.sym.intern("Lsrc/app;");
        let s_app_name = m.sym.intern("src/app");
        let cid_app = ClassId::new(m.classes.len() as u32);
        let mut cls_app = ClassData::new(s_app_desc, s_app_name);
        cls_app.role = ClassRole::ModuleRecord;
        m.classes.push(cls_app);
        let app_rec_id = m.add_module_record(ModuleRecord {
            name: s_app_name,
            owner_class: Some(cid_app),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule::default()),
        });
        m.classes[cid_app.index()].module_record = Some(app_rec_id);

        let add_fn = |m: &mut Module, cid: ClassId, name: &str| -> (FuncId, BlockId) {
            let fid = FuncId::new(m.functions.len() as u32);
            let bid = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            let fn_sym = m.sym.intern(name);
            let mut fd = FunctionData::new(cid, fn_sym, FunctionKind::Function);
            fd.blocks.push(bid);
            m.functions.push(fd);
            m.classes[cid.index()].methods.push(fid);
            (fid, bid)
        };
        let push_val = |m: &mut Module, bid: BlockId, op: Op| -> ValueId {
            let iid = InstId::new(m.insts.len() as u32);
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty: Ty::Any,
            });
            m.insts.push(Inst {
                op,
                result: Some(vid),
                block: bid,
                loc: None,
            });
            m.blocks[bid.index()].insts.push(iid);
            vid
        };
        let push_void = |m: &mut Module, bid: BlockId, op: Op| {
            let iid = InstId::new(m.insts.len() as u32);
            m.insts.push(Inst {
                op,
                result: None,
                block: bid,
                loc: None,
            });
            m.blocks[bid.index()].insts.push(iid);
        };

        // Helper exports `NativeHttp.request` in slot 0.
        let (f_helper_init, b_helper) = add_fn(&mut m, cid_helper, "func_main_0");
        m.module_records[helper_rec_id.index()].entry_func = Some(f_helper_init);
        let s_native_http = m.sym.intern("NativeHttp");
        let s_request = m.sym.intern("request");
        let v_native = push_val(
            &mut m,
            b_helper,
            Op::TryGetGlobal {
                name: s_native_http,
                default: None,
            },
        );
        let v_req_fn = push_val(
            &mut m,
            b_helper,
            Op::LoadProp {
                object: v_native,
                name: s_request,
            },
        );
        push_void(
            &mut m,
            b_helper,
            Op::StoreModuleVar {
                index: 0,
                value: v_req_fn,
            },
        );
        push_void(&mut m, b_helper, Op::Return { value: None });

        // Caller `src/app` exercises all 4 `RequireModule` cases.
        let (f_app, b_app) = add_fn(&mut m, cid_app, "appEntry");
        let c_num42 = m.consts.intern(Const::Int32(42));
        let v_num42 = push_val(&mut m, b_app, Op::LoadConst(c_num42));
        let v_req_num = push_val(&mut m, b_app, Op::RequireModule { specifier: v_num42 });
        let s_linking = m.sym.intern("Linking");
        let s_open_url = m.sym.intern("openURL");
        let v_linking_num = push_val(
            &mut m,
            b_app,
            Op::LoadProp {
                object: v_req_num,
                name: s_linking,
            },
        );
        let v_open_num = push_val(
            &mut m,
            b_app,
            Op::LoadProp {
                object: v_linking_num,
                name: s_open_url,
            },
        );

        let s_str42 = m.sym.intern("42");
        let c_str42 = m.consts.intern(Const::String(s_str42));
        let v_str42 = push_val(&mut m, b_app, Op::LoadConst(c_str42));
        let v_req_dec = push_val(&mut m, b_app, Op::RequireModule { specifier: v_str42 });
        let v_open_dec = push_val(
            &mut m,
            b_app,
            Op::LoadProp {
                object: v_req_dec,
                name: s_open_url,
            },
        );

        let s_rel_helper = m.sym.intern("./helper");
        let c_rel_helper = m.consts.intern(Const::String(s_rel_helper));
        let v_rel_helper = push_val(&mut m, b_app, Op::LoadConst(c_rel_helper));
        let v_req_rel = push_val(
            &mut m,
            b_app,
            Op::RequireModule {
                specifier: v_rel_helper,
            },
        );
        let v_rel_send = push_val(
            &mut m,
            b_app,
            Op::LoadProp {
                object: v_req_rel,
                name: s_send_req,
            },
        );

        let s_ext_http = m.sym.intern("@ext/net.http");
        let c_ext_http = m.consts.intern(Const::String(s_ext_http));
        let v_ext_http = push_val(&mut m, b_app, Op::LoadConst(c_ext_http));
        let v_req_ext = push_val(
            &mut m,
            b_app,
            Op::RequireModule {
                specifier: v_ext_http,
            },
        );
        let s_create_http = m.sym.intern("createHttp");
        let v_ext_create = push_val(
            &mut m,
            b_app,
            Op::LoadProp {
                object: v_req_ext,
                name: s_create_http,
            },
        );
        push_void(&mut m, b_app, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let ps = ClassPropStores::build_with_links(&m, &links);

        assert_eq!(
            callee_name_candidates_indexed(&m, &links, Some(&ps), f_app, v_open_num),
            vec!["ext-ui-sdk.Linking.openURL".to_owned()],
        );
        let dec_cands = callee_name_candidates_indexed(&m, &links, Some(&ps), f_app, v_open_dec);
        assert!(dec_cands.contains(&"ext-ui-sdk.openURL".to_owned()));
        assert!(dec_cands.contains(&"42.openURL".to_owned()));

        // Caller-relative `require("./helper")` resolves to `cid_helper`'s namespace export!
        assert_eq!(
            quick_callee_leaf_sym(&m, &links, &ps, f_app, v_rel_send),
            None,
            "internal module namespace LoadProp must force full namespace export resolution"
        );
        let rel_cands = callee_name_candidates_indexed(&m, &links, Some(&ps), f_app, v_rel_send);
        assert!(
            rel_cands.contains(&"NativeHttp.request".to_owned()),
            "expected namespace export `NativeHttp.request`, got {rel_cands:?}"
        );
        assert!(rel_cands.contains(&"src/helper.sendReq".to_owned()));
        assert!(rel_cands.contains(&"./helper.sendReq".to_owned()));

        // External require without a `ModuleRecord` still emits its external specifier name.
        assert_eq!(
            callee_name_candidates_indexed(&m, &links, Some(&ps), f_app, v_ext_create),
            vec!["@ext/net.http.createHttp".to_owned()],
        );
    }
}
