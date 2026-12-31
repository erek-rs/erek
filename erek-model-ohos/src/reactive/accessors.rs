//! Prototype load tracking, `DefineClass` / `DefineGetterSetterByValue` accessor
//! extraction, and transitive `ViewPU` member-closure discovery.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use erek_analysis::callgraph::reactive::{
    AttachedClassAccessor, ViewLifecycleEntry, peel_callable_func,
};
use erek_analysis::dataflow::{
    FieldKey, StaticLexEnvIndex, classify_dyn_prop_key, const_string_sym,
};
use erek_analysis::module_link::{ModuleLinkTable, ModuleSlotRef};
use erek_ir::collections::{BitSet, DetHashMap, DetHashSet, Worklist};
use erek_ir::op::ClassMemberValue;
use erek_ir::query::{
    CarrierPolicy, ConstPropKey, peel_closure_func_with_policy, resolve_const_prop_key,
};
use erek_ir::{
    CallKind, ClassId, ConstId, ConstView, FuncId, FuncRole, FunctionKind, InstId, LexEnvKind,
    Module, Op, Sym, ValueDef, ValueId,
};

use super::lex_kind_tag;
use super::view_methods::classify_view_lifecycle_method_name;

/// Resolve a class member key [`ConstId`] (and optional pre-decoded [`Sym`])
/// to a three-state [`ConstPropKey`] via [`erek_ir::query::resolve_const_prop_key`].
#[must_use]
#[inline]
pub(crate) fn resolve_class_member_key(
    module: &Module,
    key_cid: ConstId,
    key_sym: Option<Sym>,
) -> ConstPropKey {
    key_sym.map_or_else(
        || resolve_const_prop_key(module, key_cid),
        ConstPropKey::Sym,
    )
}

const MAX_PROTO_MAY_SITES: usize = 32;
pub(super) const MAX_VIEW_FUNC_OWNERS: usize = 32;

/// Conservative may-target prototype set for a `ValueId` derived from `.prototype`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ProtoMayFact {
    pub(crate) sites: Vec<InstId>,
    /// `true` when `> 32` internal `DefineClass` sites merged into this prototype value.
    pub(crate) saturated_classes: bool,
    /// `true` when this prototype value may originate from an untracked/unknown constructor
    /// (which can alias any `DefineClass` in `escaped_cls_sites`, never non-escaping classes).
    pub(crate) may_escaped_or_unknown: bool,
}

impl ProtoMayFact {
    #[inline]
    pub(crate) fn is_active(&self) -> bool {
        !self.sites.is_empty() || self.saturated_classes || self.may_escaped_or_unknown
    }

    pub(crate) fn merge_from(
        &mut self,
        src_sites: &[InstId],
        src_sat: bool,
        src_may_unk: bool,
    ) -> bool {
        let mut changed = false;
        if src_sat && !self.saturated_classes {
            self.saturated_classes = true;
            changed = true;
        }
        if src_may_unk && !self.may_escaped_or_unknown {
            self.may_escaped_or_unknown = true;
            changed = true;
        }
        for &s in src_sites {
            if self.sites.contains(&s) {
                continue;
            }
            if self.sites.len() < MAX_PROTO_MAY_SITES {
                self.sites.push(s);
                changed = true;
            } else if !self.saturated_classes {
                self.saturated_classes = true;
                changed = true;
            }
        }
        changed
    }
}

pub(crate) struct ProtoMaps {
    pub(crate) exact: HashMap<ValueId, InstId>,
    pub(crate) may: DetHashMap<ValueId, ProtoMayFact>,
}

/// Iterative `O(V)` path-compressed SSA copy/guard peel table (`0` recursion, `N20`).
pub(crate) struct PeeledVals {
    movs: Box<[ValueId]>,
    guards: Box<[ValueId]>,
}

impl PeeledVals {
    #[must_use]
    pub(crate) fn build(module: &Module) -> Self {
        let movs = build_peel_vec(module, false);
        let guards = build_peel_vec(module, true);
        Self { movs, guards }
    }

    /// Peel `Mov`, `CheckCast`, `ThrowUndefinedIfHole`, and `ThrowUndefinedIfHoleWithName` in `O(1)`.
    #[must_use]
    #[inline]
    pub(crate) fn get(&self, v: ValueId) -> ValueId {
        self.guards.get(v.index()).copied().unwrap_or(v)
    }

    /// Peel `Op::Mov` copies only in `O(1)`.
    #[must_use]
    #[inline]
    pub(crate) fn mov(&self, v: ValueId) -> ValueId {
        self.movs.get(v.index()).copied().unwrap_or(v)
    }

    /// Check whether `v` (peeled via `Op::Mov`) is `undefined`, `null`, or `hole` in `O(1)`.
    #[must_use]
    #[inline]
    pub(crate) fn is_nullish(&self, module: &Module, v: ValueId) -> bool {
        let pv = self.mov(v);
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
}

fn build_peel_vec(module: &Module, include_guards: bool) -> Box<[ValueId]> {
    let n = module.values.len();
    let mut out: Vec<ValueId> = (0..n).map(|i| ValueId::new(i as u32)).collect();
    let mut state: Vec<u8> = vec![0; n];
    let mut path: Vec<u32> = Vec::new();
    for start in 0..n {
        if state[start] == 2 {
            continue;
        }
        path.clear();
        let mut cur = start as u32;
        let root = loop {
            let ci = cur as usize;
            if state[ci] == 2 {
                break out[ci];
            }
            if state[ci] == 1 {
                let min_raw = path
                    .iter()
                    .position(|&p| p == cur)
                    .and_then(|pos| path[pos..].iter().copied().min())
                    .unwrap_or(cur);
                break ValueId::new(min_raw);
            }
            state[ci] = 1;
            path.push(cur);
            let next_opt = match module.value(ValueId::new(cur)).map(|val| val.def) {
                Some(ValueDef::Inst(iid)) => match module.inst(iid).map(|i| &i.op) {
                    Some(Op::Mov { src }) => Some(*src),
                    Some(
                        Op::CheckCast { val: src, .. }
                        | Op::ThrowUndefinedIfHole { value: src, .. }
                        | Op::ThrowUndefinedIfHoleWithName { value: src, .. },
                    ) if include_guards => Some(*src),
                    _ => None,
                },
                _ => None,
            };
            if let Some(next) = next_opt
                && next.index() < n
            {
                cur = next.raw();
            } else {
                break ValueId::new(cur);
            }
        };
        for &u in &path {
            out[u as usize] = root;
            state[u as usize] = 2;
        }
    }
    out.into_boxed_slice()
}

/// Factored escaped internal `DefineClass` / `DefineSendableClass` set (`N20`).
#[derive(Clone, Debug, Default)]
pub(crate) struct EscapedClasses {
    pub(crate) sites: DetHashSet<InstId>,
    pub(crate) all_escaped: bool,
}

impl EscapedClasses {
    #[must_use]
    #[inline]
    pub(crate) fn contains(&self, cls_site: InstId) -> bool {
        self.all_escaped || self.sites.contains(&cls_site)
    }

    #[must_use]
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        !self.all_escaped && self.sites.is_empty()
    }
}

/// Factored unknown-constructor prototype writes (`O(1)` per store, zero Cartesian expansion).
#[derive(Clone, Debug, Default)]
pub(crate) struct EscapedProtoMutations {
    pub(crate) syms: DetHashSet<Sym>,
    pub(crate) opaque: bool,
}

/// Sort and coalesce half-open `[lo, hi)` (`lo < hi`) Euler intervals into disjoint ranges.
#[must_use]
pub(crate) fn coalesce_intervals(mut raw: Vec<(u32, u32)>) -> Box<[(u32, u32)]> {
    raw.retain(|&(lo, hi)| lo < hi);
    if raw.is_empty() {
        return Box::new([]);
    }
    raw.sort_unstable();
    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(raw.len());
    for (lo, hi) in raw {
        if let Some(last) = merged.last_mut()
            && lo <= last.1
        {
            last.1 = last.1.max(hi);
        } else {
            merged.push((lo, hi));
        }
    }
    merged.into_boxed_slice()
}

#[must_use]
pub(crate) fn is_confirmed_non_class_ctor(
    peeled: &PeeledVals,
    module: &Module,
    v: ValueId,
) -> bool {
    let pv = peeled.get(v);
    if peeled.is_nullish(module, pv) {
        return true;
    }
    match module.value(pv).map(|val| val.def) {
        Some(ValueDef::Const(_)) => true,
        Some(ValueDef::Inst(iid)) => matches!(
            module.inst(iid).map(|i| &i.op),
            Some(
                Op::DefineFunc { .. }
                    | Op::AllocClosure { .. }
                    | Op::CreateGenerator { .. }
                    | Op::CreateAsyncGenerator { .. }
                    | Op::AllocObject { .. }
                    | Op::AllocArray { .. }
                    | Op::CreateObjectWithExcludedKeys { .. }
                    | Op::LoadGlobalObject
                    | Op::GetModuleNamespace { .. }
            )
        ),
        _ => false,
    }
}

fn merge_proto_exact_slot<K: Copy + Eq + std::hash::Hash>(
    map: &mut HashMap<K, Option<InstId>>,
    key: K,
    inc: Option<InstId>,
) -> bool {
    match (map.get_mut(&key), inc) {
        (None, v) => {
            map.insert(key, v);
            true
        }
        (Some(Some(prev)), Some(c)) if *prev == c => false,
        (Some(cur @ Some(_)), _) => {
            *cur = None;
            true
        }
        (Some(None), _) => false,
    }
}

#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "builds exact + conservative prototype maps across SSA, lexical, and module slots"
)]
pub(crate) fn build_proto_maps(
    peeled: &PeeledVals,
    module: &Module,
    links: &ModuleLinkTable,
    lex_env: &StaticLexEnvIndex,
    ns_carriers: &NamespaceCarrierIndex,
    val_cls: &HashMap<ValueId, Vec<InstId>>,
    saturated_val_cls: &HashSet<ValueId>,
    may_unknown_cls: &HashSet<ValueId>,
    skip_func: Option<FuncId>,
    skip_harness: bool,
) -> ProtoMaps {
    let mut exact_state: HashMap<ValueId, Option<InstId>> = HashMap::new();
    let mut proto_seeds: HashSet<ValueId> = HashSet::new();
    let mut may: DetHashMap<ValueId, ProtoMayFact> = DetHashMap::default();
    let mut proto_carriers: Vec<(ClassId, InstId)> = Vec::new();

    let mut seed_proto_load = |r: ValueId, object: ValueId, force_unknown: bool| {
        let pobj = peeled.get(object);
        let sat = saturated_val_cls.contains(&object) || saturated_val_cls.contains(&pobj);
        let unk =
            force_unknown || may_unknown_cls.contains(&object) || may_unknown_cls.contains(&pobj);
        if let Some(cs) = val_cls
            .get(&object)
            .or_else(|| val_cls.get(&pobj))
            .filter(|v| !v.is_empty())
        {
            proto_seeds.insert(r);
            if !sat
                && !unk
                && let [cls_site] = cs.as_slice()
            {
                exact_state.insert(r, Some(*cls_site));
            } else {
                exact_state.insert(r, None);
            }
            let _ = may.entry(r).or_default().merge_from(cs, sat, unk);
        } else if sat {
            proto_seeds.insert(r);
            exact_state.insert(r, None);
            let _ = may.entry(r).or_default().merge_from(&[], true, unk);
        } else if force_unknown || !is_confirmed_non_class_ctor(peeled, module, object) {
            proto_seeds.insert(r);
            exact_state.insert(r, None);
            let _ = may.entry(r).or_default().merge_from(&[], false, true);
        }
    };

    for (fi, fd) in module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        if Some(fid) == skip_func
            || (skip_harness && fd.role == FuncRole::SyntheticHarness)
            || fd.blocks.is_empty()
        {
            continue;
        }
        let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::LoadProp { object, name } => {
                        if let Some(r) = inst.result {
                            if ns_carriers
                                .resolve_export_lookup(peeled, module, links, &inst.op)
                                .is_some()
                            {
                                proto_carriers.push((f_cid, iid));
                            } else if ns_carriers.is_external_ns_object(peeled, *object) {
                                if module.sym.resolve(*name) == Some("prototype") {
                                    seed_proto_load(r, *object, true);
                                }
                            } else if module.sym.resolve(*name) == Some("prototype") {
                                seed_proto_load(r, *object, false);
                            }
                        }
                    }
                    Op::LoadPropDyn { object, key } => {
                        if let Some(r) = inst.result
                            && let Some(ksym) = const_string_sym(module, peeled.mov(*key))
                        {
                            if ns_carriers
                                .resolve_export_lookup(peeled, module, links, &inst.op)
                                .is_some()
                            {
                                proto_carriers.push((f_cid, iid));
                            } else if ns_carriers.is_external_ns_object(peeled, *object) {
                                if module.sym.resolve(ksym) == Some("prototype") {
                                    seed_proto_load(r, *object, true);
                                }
                            } else if module.sym.resolve(ksym) == Some("prototype") {
                                seed_proto_load(r, *object, false);
                            }
                        }
                    }
                    Op::Mov { .. }
                    | Op::CheckCast { .. }
                    | Op::ThrowUndefinedIfHole { .. }
                    | Op::ThrowUndefinedIfHoleWithName { .. }
                    | Op::LoadModuleVar { .. } => {
                        if inst.result.is_some() {
                            proto_carriers.push((f_cid, iid));
                        }
                    }
                    Op::Phi { entries } if !entries.is_empty() && inst.result.is_some() => {
                        proto_carriers.push((f_cid, iid));
                    }
                    Op::PutLexVar { kind, .. } if *kind != LexEnvKind::Patch => {
                        proto_carriers.push((f_cid, iid));
                    }
                    Op::GetLexVar { kind, .. }
                        if *kind != LexEnvKind::Patch && inst.result.is_some() =>
                    {
                        proto_carriers.push((f_cid, iid));
                    }
                    Op::StoreModuleVar { .. } => {
                        proto_carriers.push((f_cid, iid));
                    }
                    _ => {}
                }
            }
        }
    }

    if !may.is_empty() && !proto_carriers.is_empty() {
        solve_proto_carriers(
            peeled,
            module,
            links,
            lex_env,
            ns_carriers,
            &proto_seeds,
            &proto_carriers,
            &mut exact_state,
            &mut may,
        );
    }

    let exact = exact_state
        .into_iter()
        .filter_map(|(v, opt)| opt.map(|c| (v, c)))
        .collect();
    ProtoMaps { exact, may }
}

pub(crate) enum NsExportSlots<'a> {
    Borrowed(&'a [ModuleSlotRef]),
    Combined(Vec<ModuleSlotRef>),
}

impl NsExportSlots<'_> {
    #[must_use]
    #[inline]
    pub(crate) fn as_slice(&self) -> &[ModuleSlotRef] {
        match self {
            Self::Borrowed(s) => s,
            Self::Combined(v) => v.as_slice(),
        }
    }
}

impl std::ops::Deref for NsExportSlots<'_> {
    type Target = [ModuleSlotRef];

    #[inline]
    fn deref(&self) -> &[ModuleSlotRef] {
        self.as_slice()
    }
}

pub(crate) struct NsExportLookup<'a> {
    pub(crate) slots: NsExportSlots<'a>,
    pub(crate) ext_unresolved: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct NsFact {
    cids: [Option<ClassId>; 2],
    saturated: bool,
    may_non_null_unk: bool,
    may_nullish_or_unstored: bool,
    may_ext_ns: bool,
}

impl NsFact {
    #[inline]
    fn single_internal(cid: ClassId, may_unk: bool) -> Self {
        Self {
            cids: [Some(cid), None],
            saturated: false,
            may_non_null_unk: may_unk,
            may_nullish_or_unstored: false,
            may_ext_ns: false,
        }
    }

    #[inline]
    fn external_ns() -> Self {
        Self {
            cids: [None, None],
            saturated: false,
            may_non_null_unk: false,
            may_nullish_or_unstored: false,
            may_ext_ns: true,
        }
    }

    #[inline]
    fn has_any_ns(&self) -> bool {
        self.saturated || self.cids[0].is_some() || self.may_ext_ns
    }

    #[inline]
    fn has_any_internal(&self) -> bool {
        self.saturated || self.cids[0].is_some()
    }

    #[inline]
    fn is_uncertain(&self) -> bool {
        self.saturated
            || self.cids[1].is_some()
            || self.may_non_null_unk
            || self.may_nullish_or_unstored
            || self.may_ext_ns
    }

    #[inline]
    fn is_clean_single_internal(&self, expected: ClassId) -> bool {
        !self.saturated
            && self.cids == [Some(expected), None]
            && !self.may_non_null_unk
            && !self.may_ext_ns
    }

    #[inline]
    fn has_conflict(&self) -> bool {
        self.saturated
            || self.cids[1].is_some()
            || (self.cids[0].is_some() && (self.may_non_null_unk || self.may_ext_ns))
    }

    #[inline]
    fn iter_cids(self) -> impl Iterator<Item = ClassId> {
        self.cids.into_iter().flatten()
    }

    fn merge_from(&mut self, src: Self, open_records: &mut HashSet<ClassId>) -> bool {
        let mut ch = false;
        for cid in src.iter_cids() {
            if self.cids[0] == Some(cid) || self.cids[1] == Some(cid) {
                if self.saturated {
                    open_records.insert(cid);
                }
                continue;
            }
            if !self.saturated {
                if self.cids[0].is_none() {
                    self.cids[0] = Some(cid);
                    ch = true;
                } else if self.cids[1].is_none() {
                    self.cids[1] = Some(cid);
                    ch = true;
                } else {
                    self.saturated = true;
                    ch = true;
                    for existing in self.iter_cids() {
                        open_records.insert(existing);
                    }
                    open_records.insert(cid);
                }
            } else {
                open_records.insert(cid);
            }
        }
        if src.saturated && !self.saturated {
            self.saturated = true;
            ch = true;
            for existing in self.iter_cids() {
                open_records.insert(existing);
            }
        }
        if src.may_non_null_unk && !self.may_non_null_unk {
            self.may_non_null_unk = true;
            ch = true;
        }
        if src.may_nullish_or_unstored && !self.may_nullish_or_unstored {
            self.may_nullish_or_unstored = true;
            ch = true;
        }
        if src.may_ext_ns && !self.may_ext_ns {
            self.may_ext_ns = true;
            ch = true;
        }
        ch
    }
}

/// Worklist-converged whole-module ESM namespace carrier and open-export escape index (`O(|Module|)`).
#[derive(Clone, Debug, Default)]
pub(crate) struct NamespaceCarrierIndex {
    val_ns: DetHashMap<ValueId, NsFact>,
    open_namespace_slots: HashSet<ModuleSlotRef>,
}

impl NamespaceCarrierIndex {
    #[must_use]
    pub(crate) fn build(
        peeled: &PeeledVals,
        module: &Module,
        links: &ModuleLinkTable,
        lex_env: &StaticLexEnvIndex,
        skip_func: Option<FuncId>,
        skip_harness: bool,
    ) -> Self {
        let mut has_any_ns_seed = false;
        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == skip_func
                || (skip_harness && fd.role == FuncRole::SyntheticHarness)
                || fd.blocks.is_empty()
            {
                continue;
            }
            let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::GetModuleNamespace { .. } => {
                            has_any_ns_seed = true;
                            break;
                        }
                        Op::LoadModuleVar { index, kind }
                            if !kind.is_local()
                                && links
                                    .external_load(f_cid, *index)
                                    .is_some_and(|e| !e.namespace_classes.is_empty()) =>
                        {
                            has_any_ns_seed = true;
                            break;
                        }
                        _ => {}
                    }
                }
                if has_any_ns_seed {
                    break;
                }
            }
            if has_any_ns_seed {
                break;
            }
        }
        if !has_any_ns_seed {
            return Self::default();
        }

        let mut val_ns: DetHashMap<ValueId, NsFact> = DetHashMap::default();
        let mut open_records: HashSet<ClassId> = HashSet::new();
        let mut ns_seeds: HashSet<ValueId> = HashSet::new();
        let mut derived_vals: HashSet<ValueId> = HashSet::new();
        let mut carriers: Vec<(ClassId, InstId)> = Vec::new();
        let mut stored_lex: HashSet<(u32, u16)> = HashSet::new();
        let mut stored_rec: HashSet<(ClassId, u8, u16)> = HashSet::new();
        let mut unk_put_rec: HashSet<(ClassId, u8, u16)> = HashSet::new();
        let mut patch_rec: HashSet<(ClassId, u16)> = HashSet::new();
        let mut patch_lex: HashSet<(u32, u16)> = HashSet::new();
        let mut stored_mod: HashSet<ModuleSlotRef> = HashSet::new();

        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == skip_func
                || (skip_harness && fd.role == FuncRole::SyntheticHarness)
                || fd.blocks.is_empty()
            {
                continue;
            }
            let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::GetModuleNamespace { index } => {
                            if let Some(r) = inst.result {
                                ns_seeds.insert(r);
                                let fact = match links.namespace_target(f_cid, *index) {
                                    Some(ns_cid) => NsFact::single_internal(ns_cid, false),
                                    None => NsFact::external_ns(),
                                };
                                val_ns.insert(r, fact);
                            }
                        }
                        Op::Mov { .. }
                        | Op::CheckCast { .. }
                        | Op::ThrowUndefinedIfHole { .. }
                        | Op::ThrowUndefinedIfHoleWithName { .. }
                        | Op::LoadModuleVar { .. } => {
                            if let Some(r) = inst.result {
                                carriers.push((f_cid, iid));
                                if !ns_seeds.contains(&r) {
                                    derived_vals.insert(r);
                                }
                            }
                        }
                        Op::Phi { entries } if !entries.is_empty() => {
                            if let Some(r) = inst.result {
                                carriers.push((f_cid, iid));
                                if !ns_seeds.contains(&r) {
                                    derived_vals.insert(r);
                                }
                            }
                        }
                        Op::LoadProp { .. } => {
                            if let Some(r) = inst.result {
                                carriers.push((f_cid, iid));
                                if !ns_seeds.contains(&r) {
                                    derived_vals.insert(r);
                                }
                            }
                        }
                        Op::LoadPropDyn { key, .. } => {
                            if let Some(r) = inst.result
                                && const_string_sym(module, peeled.mov(*key)).is_some()
                            {
                                carriers.push((f_cid, iid));
                                if !ns_seeds.contains(&r) {
                                    derived_vals.insert(r);
                                }
                            }
                        }
                        Op::PutLexVar {
                            slot, value, kind, ..
                        } => {
                            let eids = lex_env.env_ids_at(iid);
                            if *kind == LexEnvKind::Patch {
                                if eids.is_empty() {
                                    patch_rec.insert((f_cid, *slot));
                                } else {
                                    for &eid in eids {
                                        patch_lex.insert((eid, *slot));
                                    }
                                }
                            } else {
                                carriers.push((f_cid, iid));
                                if !peeled.is_nullish(module, *value) {
                                    let sk = (f_cid, lex_kind_tag(*kind), *slot);
                                    stored_rec.insert(sk);
                                    if eids.is_empty() {
                                        unk_put_rec.insert(sk);
                                    } else {
                                        for &eid in eids {
                                            stored_lex.insert((eid, *slot));
                                        }
                                    }
                                }
                            }
                        }
                        Op::GetLexVar { kind, .. } if *kind != LexEnvKind::Patch => {
                            if let Some(r) = inst.result {
                                carriers.push((f_cid, iid));
                                if !ns_seeds.contains(&r) {
                                    derived_vals.insert(r);
                                }
                            }
                        }
                        Op::StoreModuleVar { index, value } => {
                            carriers.push((f_cid, iid));
                            if !peeled.is_nullish(module, *value) {
                                stored_mod.insert(ModuleSlotRef {
                                    class_id: f_cid,
                                    slot: *index,
                                });
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        let mut lex_ns: DetHashMap<(u32, u16), NsFact> = DetHashMap::default();
        let mut rec_ns: DetHashMap<(ClassId, u8, u16), NsFact> = DetHashMap::default();
        let mut unk_ns: DetHashMap<(ClassId, u8, u16), NsFact> = DetHashMap::default();
        let mut mod_ns: DetHashMap<ModuleSlotRef, NsFact> = DetHashMap::default();

        if !carriers.is_empty() {
            let mut val_r: DetHashMap<ValueId, Vec<u32>> = DetHashMap::default();
            let mut lex_r: DetHashMap<(u32, u16), BTreeSet<u32>> = DetHashMap::default();
            let mut empty_get_r: DetHashMap<(ClassId, u8, u16), BTreeSet<u32>> =
                DetHashMap::default();
            let mut known_get_r: DetHashMap<(ClassId, u8, u16), BTreeSet<u32>> =
                DetHashMap::default();
            let mut mod_r: DetHashMap<ModuleSlotRef, BTreeSet<u32>> = DetHashMap::default();
            let push_r = |l: &mut Vec<u32>, ci: u32| {
                if l.last() != Some(&ci) {
                    l.push(ci);
                }
            };
            let mut add_vr = |v: ValueId, ci: u32| {
                push_r(val_r.entry(v).or_default(), ci);
                let pv = peeled.get(v);
                if pv != v {
                    push_r(val_r.entry(pv).or_default(), ci);
                }
            };
            for (idx_u, &(cid, iid)) in carriers.iter().enumerate() {
                let (Some(inst), Ok(ci)) = (module.inst(iid), u32::try_from(idx_u)) else {
                    continue;
                };
                match &inst.op {
                    Op::Mov { src }
                    | Op::CheckCast { val: src, .. }
                    | Op::ThrowUndefinedIfHole { value: src, .. }
                    | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => add_vr(*src, ci),
                    Op::Phi { entries } => {
                        for e in entries {
                            if Some(e.value) != inst.result {
                                add_vr(e.value, ci);
                            }
                        }
                    }
                    Op::LoadProp { object, .. } | Op::LoadPropDyn { object, .. } => {
                        add_vr(*object, ci);
                    }
                    Op::PutLexVar { value, .. } | Op::StoreModuleVar { value, .. } => {
                        add_vr(*value, ci);
                    }
                    Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                        let eids = lex_env.env_ids_at(iid);
                        let sk = (cid, lex_kind_tag(*kind), *slot);
                        if eids.is_empty() {
                            empty_get_r.entry(sk).or_default().insert(ci);
                        } else {
                            for &eid in eids {
                                lex_r.entry((eid, *slot)).or_default().insert(ci);
                            }
                            known_get_r.entry(sk).or_default().insert(ci);
                        }
                    }
                    Op::LoadModuleVar { index, kind } => {
                        if kind.is_local() {
                            mod_r
                                .entry(ModuleSlotRef {
                                    class_id: cid,
                                    slot: *index,
                                })
                                .or_default()
                                .insert(ci);
                        } else if let Some(t) = links.external_load(cid, *index) {
                            for &sr in &t.slots {
                                mod_r.entry(sr).or_default().insert(ci);
                            }
                        }
                    }
                    _ => {}
                }
            }

            let lookup_ns = |m: &DetHashMap<ValueId, NsFact>, v: ValueId| -> Option<NsFact> {
                let pv = peeled.get(v);
                m.get(&v)
                    .or_else(|| m.get(&pv))
                    .copied()
                    .filter(NsFact::has_any_ns)
            };
            let is_non_ns = |m: &DetHashMap<ValueId, NsFact>, pass: u8, v: ValueId| -> bool {
                let pv = peeled.get(v);
                if peeled.is_nullish(module, v)
                    || peeled.is_nullish(module, pv)
                    || m.get(&v)
                        .or_else(|| m.get(&pv))
                        .is_some_and(NsFact::has_any_ns)
                {
                    return false;
                }
                !(pass == 0 && (derived_vals.contains(&v) || derived_vals.contains(&pv)))
            };

            let mut wl = Worklist::<u32>::with_domain(carriers.len());
            for idx_u in 0..carriers.len() {
                if let Ok(ci) = u32::try_from(idx_u) {
                    wl.push(ci);
                }
            }

            for pass in 0..2u8 {
                if pass == 1 {
                    let mut ungrounded: Vec<ValueId> = derived_vals
                        .iter()
                        .copied()
                        .filter(|v| !val_ns.get(v).is_some_and(NsFact::has_any_ns))
                        .collect();
                    if ungrounded.is_empty() {
                        break;
                    }
                    ungrounded.sort_unstable_by_key(|v| v.raw());
                    for v in ungrounded {
                        if let Some(rs) = val_r.get(&v) {
                            wl.extend(rs.iter().copied());
                        }
                    }
                }
                while let Some(ci) = wl.pop() {
                    let Some(&(cid, iid)) = carriers.get(ci as usize) else {
                        continue;
                    };
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    let mut wake: Option<ValueId> = None;
                    match &inst.op {
                        Op::Mov { src }
                        | Op::CheckCast { val: src, .. }
                        | Op::ThrowUndefinedIfHole { value: src, .. }
                        | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                            if let Some(r) = inst.result.filter(|r| !ns_seeds.contains(r))
                                && let Some(f) = lookup_ns(&val_ns, *src)
                                && val_ns
                                    .entry(r)
                                    .or_default()
                                    .merge_from(f, &mut open_records)
                            {
                                wake = Some(r);
                            }
                        }
                        Op::Phi { entries } => {
                            if let Some(r) = inst.result.filter(|r| !ns_seeds.contains(r)) {
                                let mut acc = NsFact::default();
                                let mut non_null_unk = false;
                                let mut saw_nullish = false;
                                for e in entries {
                                    if e.value == r {
                                        continue;
                                    }
                                    if peeled.is_nullish(module, e.value) {
                                        saw_nullish = true;
                                        continue;
                                    }
                                    if let Some(f) = lookup_ns(&val_ns, e.value) {
                                        let _ = acc.merge_from(f, &mut open_records);
                                    } else if is_non_ns(&val_ns, pass, e.value) {
                                        non_null_unk = true;
                                    }
                                }
                                if acc.has_any_ns() {
                                    acc.may_non_null_unk |= non_null_unk;
                                    acc.may_nullish_or_unstored |= saw_nullish;
                                    if val_ns
                                        .entry(r)
                                        .or_default()
                                        .merge_from(acc, &mut open_records)
                                    {
                                        wake = Some(r);
                                    }
                                }
                            }
                        }
                        Op::PutLexVar {
                            slot, value, kind, ..
                        } if *kind != LexEnvKind::Patch && !peeled.is_nullish(module, *value) => {
                            let inc = lookup_ns(&val_ns, *value);
                            let bad = is_non_ns(&val_ns, pass, *value);
                            let sk = (cid, lex_kind_tag(*kind), *slot);
                            let mut rch = false;
                            if let Some(f) = inc {
                                rch |= rec_ns
                                    .entry(sk)
                                    .or_default()
                                    .merge_from(f, &mut open_records);
                            }
                            if bad {
                                let e = rec_ns.entry(sk).or_default();
                                if !e.may_non_null_unk {
                                    e.may_non_null_unk = true;
                                    rch = true;
                                }
                            }
                            if rch && let Some(rs) = empty_get_r.get(&sk) {
                                wl.extend(rs.iter().copied());
                            }
                            let eids = lex_env.env_ids_at(iid);
                            if eids.is_empty() {
                                let mut uch = false;
                                if let Some(f) = inc {
                                    uch |= unk_ns
                                        .entry(sk)
                                        .or_default()
                                        .merge_from(f, &mut open_records);
                                }
                                if bad {
                                    let e = unk_ns.entry(sk).or_default();
                                    if !e.may_non_null_unk {
                                        e.may_non_null_unk = true;
                                        uch = true;
                                    }
                                }
                                if uch && let Some(rs) = known_get_r.get(&sk) {
                                    wl.extend(rs.iter().copied());
                                }
                            } else {
                                for &eid in eids {
                                    let k = (eid, *slot);
                                    let mut sch = false;
                                    if let Some(f) = inc {
                                        sch |= lex_ns
                                            .entry(k)
                                            .or_default()
                                            .merge_from(f, &mut open_records);
                                    }
                                    if bad {
                                        let e = lex_ns.entry(k).or_default();
                                        if !e.may_non_null_unk {
                                            e.may_non_null_unk = true;
                                            sch = true;
                                        }
                                    }
                                    if sch && let Some(rs) = lex_r.get(&k) {
                                        wl.extend(rs.iter().copied());
                                    }
                                }
                            }
                        }
                        Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                            if let Some(r) = inst.result.filter(|r| !ns_seeds.contains(r)) {
                                let eids = lex_env.env_ids_at(iid);
                                let sk = (cid, lex_kind_tag(*kind), *slot);
                                let has_patch_rec = patch_rec.contains(&(cid, *slot));
                                if eids.is_empty() {
                                    if let Some(mut f) =
                                        rec_ns.get(&sk).copied().filter(NsFact::has_any_ns)
                                    {
                                        f.may_non_null_unk = true;
                                        f.may_nullish_or_unstored |= !stored_rec.contains(&sk);
                                        if val_ns
                                            .entry(r)
                                            .or_default()
                                            .merge_from(f, &mut open_records)
                                        {
                                            wake = Some(r);
                                        }
                                    }
                                } else {
                                    let mut acc = NsFact::default();
                                    let uput = unk_put_rec.contains(&sk);
                                    for &eid in eids {
                                        if let Some(f) = lex_ns.get(&(eid, *slot)).copied() {
                                            let _ = acc.merge_from(f, &mut open_records);
                                        }
                                        if patch_lex.contains(&(eid, *slot)) {
                                            acc.may_non_null_unk = true;
                                        }
                                        if !stored_lex.contains(&(eid, *slot)) && !uput {
                                            acc.may_nullish_or_unstored = true;
                                        }
                                    }
                                    if uput {
                                        if let Some(uf) = unk_ns.get(&sk).copied() {
                                            let _ = acc.merge_from(uf, &mut open_records);
                                        }
                                        acc.may_non_null_unk = true;
                                    }
                                    if has_patch_rec {
                                        acc.may_non_null_unk = true;
                                    }
                                    if acc.has_any_ns()
                                        && val_ns
                                            .entry(r)
                                            .or_default()
                                            .merge_from(acc, &mut open_records)
                                    {
                                        wake = Some(r);
                                    }
                                }
                            }
                        }
                        Op::StoreModuleVar { index, value }
                            if !peeled.is_nullish(module, *value) =>
                        {
                            let sr = ModuleSlotRef {
                                class_id: cid,
                                slot: *index,
                            };
                            let mut ch = false;
                            if let Some(f) = lookup_ns(&val_ns, *value) {
                                ch |= mod_ns
                                    .entry(sr)
                                    .or_default()
                                    .merge_from(f, &mut open_records);
                            }
                            if is_non_ns(&val_ns, pass, *value) {
                                let e = mod_ns.entry(sr).or_default();
                                if !e.may_non_null_unk {
                                    e.may_non_null_unk = true;
                                    ch = true;
                                }
                            }
                            if ch && let Some(rs) = mod_r.get(&sr) {
                                wl.extend(rs.iter().copied());
                            }
                        }
                        Op::LoadModuleVar { index, kind } => {
                            if let Some(r) = inst.result.filter(|r| !ns_seeds.contains(r)) {
                                let mut acc = NsFact::default();
                                if kind.is_local() {
                                    let sr = ModuleSlotRef {
                                        class_id: cid,
                                        slot: *index,
                                    };
                                    if let Some(f) = mod_ns.get(&sr).copied() {
                                        let _ = acc.merge_from(f, &mut open_records);
                                    }
                                    if !stored_mod.contains(&sr) {
                                        acc.may_nullish_or_unstored = true;
                                    }
                                } else if let Some(ext) = links.external_load(cid, *index) {
                                    for &ns_cid in &ext.namespace_classes {
                                        let _ = acc.merge_from(
                                            NsFact::single_internal(ns_cid, false),
                                            &mut open_records,
                                        );
                                    }
                                    for &sr in &ext.slots {
                                        if let Some(f) = mod_ns.get(&sr).copied() {
                                            let _ = acc.merge_from(f, &mut open_records);
                                        }
                                        if !stored_mod.contains(&sr) {
                                            acc.may_nullish_or_unstored = true;
                                        }
                                    }
                                    if ext.unresolved_external
                                        || !ext.external_imports.is_empty()
                                        || (ext.namespace_classes.is_empty()
                                            && ext.slots.is_empty())
                                        || (!ext.namespace_classes.is_empty()
                                            && !ext.slots.is_empty())
                                    {
                                        acc.may_non_null_unk = true;
                                    }
                                } else {
                                    acc.may_non_null_unk = true;
                                }
                                if acc.has_any_ns()
                                    && val_ns
                                        .entry(r)
                                        .or_default()
                                        .merge_from(acc, &mut open_records)
                                {
                                    wake = Some(r);
                                }
                            }
                        }
                        Op::LoadProp { object, name } => {
                            if let Some(r) = inst.result.filter(|r| !ns_seeds.contains(r))
                                && let Some(outer_f) = lookup_ns(&val_ns, *object)
                                && !outer_f.saturated
                            {
                                let mut acc = NsFact::default();
                                let outer_uncertain = outer_f.is_uncertain();
                                for outer_ns in outer_f.iter_cids() {
                                    let has_export = links
                                        .namespace_exports(outer_ns)
                                        .is_some_and(|m| m.contains_key(name));
                                    if let Some(subs) = links
                                        .namespace_submodules(outer_ns)
                                        .and_then(|m| m.get(name))
                                    {
                                        let ambig = outer_uncertain
                                            || subs.len() > 1
                                            || links.has_unresolved_star(outer_ns)
                                            || has_export;
                                        for &inner_ns in subs {
                                            let _ = acc.merge_from(
                                                NsFact::single_internal(inner_ns, ambig),
                                                &mut open_records,
                                            );
                                        }
                                    }
                                    if let Some(slots) =
                                        links.namespace_exports(outer_ns).and_then(|m| m.get(name))
                                    {
                                        for &sr in slots {
                                            mod_r.entry(sr).or_default().insert(ci);
                                            if let Some(mut sf) = mod_ns.get(&sr).copied() {
                                                if outer_uncertain
                                                    || links.has_unresolved_star(outer_ns)
                                                {
                                                    sf.may_non_null_unk = true;
                                                }
                                                let _ = acc.merge_from(sf, &mut open_records);
                                            }
                                            if !stored_mod.contains(&sr) {
                                                acc.may_nullish_or_unstored = true;
                                            }
                                        }
                                    }
                                }
                                if acc.has_any_ns()
                                    && val_ns
                                        .entry(r)
                                        .or_default()
                                        .merge_from(acc, &mut open_records)
                                {
                                    wake = Some(r);
                                }
                            }
                        }
                        Op::LoadPropDyn { object, key } => {
                            if let Some(r) = inst.result.filter(|r| !ns_seeds.contains(r))
                                && let Some(prop_sym) = const_string_sym(module, peeled.mov(*key))
                                && let Some(outer_f) = lookup_ns(&val_ns, *object)
                                && !outer_f.saturated
                            {
                                let mut acc = NsFact::default();
                                let outer_uncertain = outer_f.is_uncertain();
                                for outer_ns in outer_f.iter_cids() {
                                    let has_export = links
                                        .namespace_exports(outer_ns)
                                        .is_some_and(|m| m.contains_key(&prop_sym));
                                    if let Some(subs) = links
                                        .namespace_submodules(outer_ns)
                                        .and_then(|m| m.get(&prop_sym))
                                    {
                                        let ambig = outer_uncertain
                                            || subs.len() > 1
                                            || links.has_unresolved_star(outer_ns)
                                            || has_export;
                                        for &inner_ns in subs {
                                            let _ = acc.merge_from(
                                                NsFact::single_internal(inner_ns, ambig),
                                                &mut open_records,
                                            );
                                        }
                                    }
                                    if let Some(slots) = links
                                        .namespace_exports(outer_ns)
                                        .and_then(|m| m.get(&prop_sym))
                                    {
                                        for &sr in slots {
                                            mod_r.entry(sr).or_default().insert(ci);
                                            if let Some(mut sf) = mod_ns.get(&sr).copied() {
                                                if outer_uncertain
                                                    || links.has_unresolved_star(outer_ns)
                                                {
                                                    sf.may_non_null_unk = true;
                                                }
                                                let _ = acc.merge_from(sf, &mut open_records);
                                            }
                                            if !stored_mod.contains(&sr) {
                                                acc.may_nullish_or_unstored = true;
                                            }
                                        }
                                    }
                                }
                                if acc.has_any_ns()
                                    && val_ns
                                        .entry(r)
                                        .or_default()
                                        .merge_from(acc, &mut open_records)
                                {
                                    wake = Some(r);
                                }
                            }
                        }
                        _ => {}
                    }
                    if let Some(r) = wake
                        && let Some(rs) = val_r.get(&r)
                    {
                        wl.extend(rs.iter().copied());
                    }
                }
            }
        }

        for f in val_ns
            .values()
            .chain(lex_ns.values())
            .chain(rec_ns.values())
            .chain(unk_ns.values())
            .chain(mod_ns.values())
        {
            if f.has_conflict() {
                for cid in f.iter_cids() {
                    open_records.insert(cid);
                }
            }
        }

        let mut ns_stored_in_slot: DetHashMap<ModuleSlotRef, Vec<ClassId>> = DetHashMap::default();
        if val_ns.values().any(NsFact::has_any_internal) {
            for (fi, fd) in module.functions.iter().enumerate() {
                let fid = FuncId::new(fi as u32);
                if Some(fid) == skip_func
                    || (skip_harness && fd.role == FuncRole::SyntheticHarness)
                    || fd.blocks.is_empty()
                {
                    continue;
                }
                let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
                for &b in &fd.blocks {
                    let Some(bb) = module.block(b) else { continue };
                    for &iid in &bb.insts {
                        let Some(inst) = module.inst(iid) else {
                            continue;
                        };
                        inst.op.for_each_operand(|ov| {
                            let pov = peeled.get(ov);
                            let Some(fact) = val_ns
                                .get(&ov)
                                .or_else(|| val_ns.get(&pov))
                                .copied()
                                .filter(NsFact::has_any_internal)
                            else {
                                return;
                            };
                            for ns_cid in fact.iter_cids() {
                                if open_records.contains(&ns_cid) {
                                    continue;
                                }
                                let safe = match &inst.op {
                                    Op::Mov { .. }
                                    | Op::CheckCast { .. }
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
                                    Op::Phi { .. } => inst
                                        .result
                                        .and_then(|r| val_ns.get(&r))
                                        .is_some_and(|rf| rf.is_clean_single_internal(ns_cid)),
                                    Op::PutLexVar {
                                        slot, value, kind, ..
                                    } if *value == ov && *kind != LexEnvKind::Patch => {
                                        let eids = lex_env.env_ids_at(iid);
                                        let sk = (f_cid, lex_kind_tag(*kind), *slot);
                                        !eids.is_empty()
                                            && !unk_put_rec.contains(&sk)
                                            && !patch_rec.contains(&(f_cid, *slot))
                                            && eids.iter().all(|&eid| {
                                                !patch_lex.contains(&(eid, *slot))
                                                    && lex_ns.get(&(eid, *slot)).is_some_and(|lf| {
                                                        lf.is_clean_single_internal(ns_cid)
                                                    })
                                            })
                                    }
                                    Op::StoreModuleVar { index, value } if *value == ov => {
                                        let sr = ModuleSlotRef {
                                            class_id: f_cid,
                                            slot: *index,
                                        };
                                        let ok = links.has_multi_record_esm()
                                            && !links.is_module_slot_dynamically_imported(sr)
                                            && mod_ns.get(&sr).is_some_and(|mf| {
                                                mf.is_clean_single_internal(ns_cid)
                                            });
                                        if ok {
                                            let list = ns_stored_in_slot.entry(sr).or_default();
                                            if !list.contains(&ns_cid) {
                                                list.push(ns_cid);
                                            }
                                        }
                                        ok
                                    }
                                    Op::LoadProp { object, name } if *object == ov => !matches!(
                                        module.sym.resolve(*name),
                                        Some("__proto__" | "constructor")
                                    ),
                                    Op::LoadPropDyn { object, key }
                                        if *object == ov && *key != ov =>
                                    {
                                        const_string_sym(module, peeled.mov(*key)).is_some_and(
                                            |ksym| {
                                                !matches!(
                                                    module.sym.resolve(ksym),
                                                    Some("__proto__" | "constructor")
                                                )
                                            },
                                        )
                                    }
                                    _ => false,
                                };
                                if !safe {
                                    open_records.insert(ns_cid);
                                }
                            }
                        });
                    }
                }
            }
        }

        let mut open_namespace_slots: HashSet<ModuleSlotRef> = HashSet::new();
        if !open_records.is_empty() {
            let mut open_stack: Vec<ClassId> = open_records.iter().copied().collect();
            open_stack.sort_unstable_by_key(|c| c.raw());
            while let Some(cur_ns) = open_stack.pop() {
                if let Some(subs) = links.namespace_submodules(cur_ns) {
                    for sub_list in subs.values() {
                        for &sub_cid in sub_list {
                            if open_records.insert(sub_cid) {
                                open_stack.push(sub_cid);
                            }
                        }
                    }
                }
                if let Some(exps) = links.namespace_exports(cur_ns) {
                    for slot_list in exps.values() {
                        for &sr in slot_list {
                            if open_namespace_slots.insert(sr)
                                && let Some(stored_ns) = ns_stored_in_slot.get(&sr)
                            {
                                for &inner_ns in stored_ns {
                                    if open_records.insert(inner_ns) {
                                        open_stack.push(inner_ns);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        Self {
            val_ns,
            open_namespace_slots,
        }
    }

    #[must_use]
    #[inline]
    pub(crate) fn is_open_exported_slot(&self, slot: ModuleSlotRef) -> bool {
        self.open_namespace_slots.contains(&slot)
    }

    #[must_use]
    #[inline]
    pub(crate) fn is_external_ns_object(&self, peeled: &PeeledVals, object: ValueId) -> bool {
        if self.val_ns.is_empty() {
            return false;
        }
        let po = peeled.get(object);
        self.val_ns
            .get(&object)
            .or_else(|| self.val_ns.get(&po))
            .is_some_and(|f| f.may_ext_ns && !f.has_any_internal())
    }

    #[must_use]
    pub(crate) fn resolve_export_lookup<'a>(
        &self,
        peeled: &PeeledVals,
        module: &Module,
        links: &'a ModuleLinkTable,
        op: &Op,
    ) -> Option<NsExportLookup<'a>> {
        if self.val_ns.is_empty() {
            return None;
        }
        let (object, prop_sym) = match op {
            Op::LoadProp { object, name } => (*object, *name),
            Op::LoadPropDyn { object, key } => {
                (*object, const_string_sym(module, peeled.mov(*key))?)
            }
            _ => return None,
        };
        let po = peeled.get(object);
        let fact = self
            .val_ns
            .get(&object)
            .or_else(|| self.val_ns.get(&po))
            .copied()?;
        if fact.saturated {
            return Some(NsExportLookup {
                slots: NsExportSlots::Borrowed(&[]),
                ext_unresolved: true,
            });
        }
        match fact.cids {
            [Some(ns_cid), None] => {
                let slots: &[ModuleSlotRef] = links
                    .namespace_exports(ns_cid)
                    .and_then(|m| m.get(&prop_sym))
                    .map_or(&[], Vec::as_slice);
                let has_sub_ns = links
                    .namespace_submodules(ns_cid)
                    .is_some_and(|m| m.contains_key(&prop_sym));
                let star_ambig = links.has_unresolved_star(ns_cid)
                    && !slots.iter().any(|sr| sr.class_id == ns_cid);
                let ns_unk =
                    fact.may_non_null_unk || fact.may_nullish_or_unstored || fact.may_ext_ns;
                Some(NsExportLookup {
                    slots: NsExportSlots::Borrowed(slots),
                    ext_unresolved: ns_unk || has_sub_ns || star_ambig || slots.is_empty(),
                })
            }
            [Some(c0), Some(c1)] => {
                let mut combined: Vec<ModuleSlotRef> = Vec::new();
                let mut any_missing = false;
                for ns_cid in [c0, c1] {
                    let s = links
                        .namespace_exports(ns_cid)
                        .and_then(|m| m.get(&prop_sym))
                        .map_or(&[][..], Vec::as_slice);
                    if s.is_empty()
                        || links
                            .namespace_submodules(ns_cid)
                            .is_some_and(|m| m.contains_key(&prop_sym))
                        || (links.has_unresolved_star(ns_cid)
                            && !s.iter().any(|sr| sr.class_id == ns_cid))
                    {
                        any_missing = true;
                    }
                    for &sr in s {
                        if !combined.contains(&sr) {
                            combined.push(sr);
                        }
                    }
                }
                let ns_unk = fact.may_non_null_unk
                    || fact.may_nullish_or_unstored
                    || fact.may_ext_ns
                    || any_missing;
                Some(NsExportLookup {
                    slots: NsExportSlots::Combined(combined),
                    ext_unresolved: ns_unk,
                })
            }
            _ => None,
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper solving prototype carrier propagation with precomputed peel table"
)]
fn solve_proto_carriers(
    peeled: &PeeledVals,
    module: &Module,
    links: &ModuleLinkTable,
    lex_env: &StaticLexEnvIndex,
    ns_carriers: &NamespaceCarrierIndex,
    proto_seeds: &HashSet<ValueId>,
    proto_carriers: &[(ClassId, InstId)],
    exact_state: &mut HashMap<ValueId, Option<InstId>>,
    may: &mut DetHashMap<ValueId, ProtoMayFact>,
) {
    let mut stored_lex_slots: HashSet<(u32, u16)> = HashSet::new();
    let mut stored_rec_slots: HashSet<(ClassId, u8, u16)> = HashSet::new();
    let mut unknown_put_rec_slots: HashSet<(ClassId, u8, u16)> = HashSet::new();
    let mut stored_mod_slots: HashSet<ModuleSlotRef> = HashSet::new();
    let mut derived_vals: HashSet<ValueId> = HashSet::new();

    for &(class_id, iid) in proto_carriers {
        let Some(inst) = module.inst(iid) else {
            continue;
        };
        match &inst.op {
            Op::PutLexVar {
                slot, value, kind, ..
            } if *kind != LexEnvKind::Patch && !peeled.is_nullish(module, *value) => {
                let sk = (class_id, lex_kind_tag(*kind), *slot);
                stored_rec_slots.insert(sk);
                let eids = lex_env.env_ids_at(iid);
                if eids.is_empty() {
                    unknown_put_rec_slots.insert(sk);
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

    let push_r = |list: &mut Vec<u32>, ci: u32| {
        if list.last() != Some(&ci) {
            list.push(ci);
        }
    };
    let mut add_val_r = |v: ValueId, ci: u32| {
        push_r(val_readers.entry(v).or_default(), ci);
        let pv = peeled.get(v);
        if pv != v {
            push_r(val_readers.entry(pv).or_default(), ci);
        }
    };

    for (idx_u, &(class_id, iid)) in proto_carriers.iter().enumerate() {
        let (Some(inst), Ok(ci)) = (module.inst(iid), u32::try_from(idx_u)) else {
            continue;
        };
        if let Some(r) = inst.result
            && !proto_seeds.contains(&r)
        {
            derived_vals.insert(r);
        }
        match &inst.op {
            Op::Mov { src }
            | Op::CheckCast { val: src, .. }
            | Op::ThrowUndefinedIfHole { value: src, .. }
            | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => add_val_r(*src, ci),
            Op::Phi { entries } => {
                for e in entries {
                    if Some(e.value) != inst.result {
                        add_val_r(e.value, ci);
                    }
                }
            }
            Op::PutLexVar { value, kind, .. } if *kind != LexEnvKind::Patch => {
                add_val_r(*value, ci);
            }
            Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                let eids = lex_env.env_ids_at(iid);
                let sk = (class_id, lex_kind_tag(*kind), *slot);
                if eids.is_empty() {
                    push_r(empty_eids_get_readers.entry(sk).or_default(), ci);
                } else {
                    for &eid in eids {
                        push_r(lex_readers.entry((eid, *slot)).or_default(), ci);
                    }
                    push_r(known_eids_get_readers.entry(sk).or_default(), ci);
                }
            }
            Op::StoreModuleVar { value, .. } => add_val_r(*value, ci),
            Op::LoadModuleVar { index, kind } => {
                if kind.is_local() {
                    push_r(
                        mod_readers
                            .entry(ModuleSlotRef {
                                class_id,
                                slot: *index,
                            })
                            .or_default(),
                        ci,
                    );
                } else if let Some(t) = links.external_load(class_id, *index) {
                    for &sr in &t.slots {
                        push_r(mod_readers.entry(sr).or_default(), ci);
                    }
                }
            }
            Op::LoadProp { .. } | Op::LoadPropDyn { .. } => {
                if let Some(lu) = ns_carriers.resolve_export_lookup(peeled, module, links, &inst.op)
                {
                    for &sr in lu.slots.as_slice() {
                        push_r(mod_readers.entry(sr).or_default(), ci);
                    }
                }
            }
            _ => {}
        }
    }

    run_proto_worklist(
        peeled,
        module,
        links,
        lex_env,
        ns_carriers,
        proto_seeds,
        proto_carriers,
        &derived_vals,
        &stored_lex_slots,
        &stored_rec_slots,
        &unknown_put_rec_slots,
        &stored_mod_slots,
        &val_readers,
        &lex_readers,
        &empty_eids_get_readers,
        &known_eids_get_readers,
        &mod_readers,
        exact_state,
        may,
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal two-pass monotone fixed-point worklist for prototype carrier propagation"
)]
fn run_proto_worklist(
    peeled: &PeeledVals,
    module: &Module,
    links: &ModuleLinkTable,
    lex_env: &StaticLexEnvIndex,
    ns_carriers: &NamespaceCarrierIndex,
    proto_seeds: &HashSet<ValueId>,
    proto_carriers: &[(ClassId, InstId)],
    derived_vals: &HashSet<ValueId>,
    stored_lex_slots: &HashSet<(u32, u16)>,
    stored_rec_slots: &HashSet<(ClassId, u8, u16)>,
    unknown_put_rec_slots: &HashSet<(ClassId, u8, u16)>,
    stored_mod_slots: &HashSet<ModuleSlotRef>,
    val_readers: &DetHashMap<ValueId, Vec<u32>>,
    lex_readers: &DetHashMap<(u32, u16), Vec<u32>>,
    empty_eids_get_readers: &DetHashMap<(ClassId, u8, u16), Vec<u32>>,
    known_eids_get_readers: &DetHashMap<(ClassId, u8, u16), Vec<u32>>,
    mod_readers: &DetHashMap<ModuleSlotRef, Vec<u32>>,
    exact_state: &mut HashMap<ValueId, Option<InstId>>,
    may: &mut DetHashMap<ValueId, ProtoMayFact>,
) {
    let mut lex_exact: HashMap<(u32, u16), Option<InstId>> = HashMap::new();
    let mut rec_exact: HashMap<(ClassId, u8, u16), Option<InstId>> = HashMap::new();
    let mut unk_put_exact: HashMap<(ClassId, u8, u16), Option<InstId>> = HashMap::new();
    let mut mod_exact: HashMap<ModuleSlotRef, Option<InstId>> = HashMap::new();
    let mut lex_may: DetHashMap<(u32, u16), ProtoMayFact> = DetHashMap::default();
    let mut rec_may: DetHashMap<(ClassId, u8, u16), ProtoMayFact> = DetHashMap::default();
    let mut unk_put_may: DetHashMap<(ClassId, u8, u16), ProtoMayFact> = DetHashMap::default();
    let mut mod_may: DetHashMap<ModuleSlotRef, ProtoMayFact> = DetHashMap::default();
    let mut lex_non_proto: HashSet<(u32, u16)> = HashSet::new();
    let mut rec_non_proto: HashSet<(ClassId, u8, u16)> = HashSet::new();
    let mut unk_put_non_proto: HashSet<(ClassId, u8, u16)> = HashSet::new();
    let mut mod_non_proto: HashSet<ModuleSlotRef> = HashSet::new();

    let classify_exact =
        |exact_st: &HashMap<ValueId, Option<InstId>>, v: ValueId| -> Option<Option<InstId>> {
            let pv = peeled.get(v);
            if peeled.is_nullish(module, v) || peeled.is_nullish(module, pv) {
                return None;
            }
            if let Some(&st) = exact_st.get(&v).or_else(|| exact_st.get(&pv)) {
                return Some(st);
            }
            (!derived_vals.contains(&v) && !derived_vals.contains(&pv)).then_some(None)
        };
    let lookup_may =
        |may_map: &DetHashMap<ValueId, ProtoMayFact>, v: ValueId| -> Option<ProtoMayFact> {
            let pv = peeled.get(v);
            may_map
                .get(&v)
                .or_else(|| may_map.get(&pv))
                .cloned()
                .filter(ProtoMayFact::is_active)
        };
    let is_non_proto =
        |may_map: &DetHashMap<ValueId, ProtoMayFact>, pass: u8, v: ValueId| -> bool {
            let pv = peeled.get(v);
            if peeled.is_nullish(module, v)
                || peeled.is_nullish(module, pv)
                || may_map
                    .get(&v)
                    .or_else(|| may_map.get(&pv))
                    .is_some_and(ProtoMayFact::is_active)
            {
                return false;
            }
            !(pass == 0 && (derived_vals.contains(&v) || derived_vals.contains(&pv)))
        };

    let mut wl = Worklist::<u32>::with_domain(proto_carriers.len());
    for idx_u in 0..proto_carriers.len() {
        if let Ok(ci) = u32::try_from(idx_u) {
            wl.push(ci);
        }
    }

    for pass in 0..2u8 {
        if pass == 1 {
            let mut ungrounded: Vec<ValueId> = derived_vals
                .iter()
                .copied()
                .filter(|v| !exact_state.contains_key(v) || !may.contains_key(v))
                .collect();
            if ungrounded.is_empty() {
                break;
            }
            ungrounded.sort_unstable_by_key(|v| v.raw());
            for v in ungrounded {
                exact_state.entry(v).or_insert(None);
                if let Some(readers) = val_readers.get(&v) {
                    wl.extend(readers.iter().copied());
                }
            }
        }
        while let Some(ci) = wl.pop() {
            let Some(&(class_id, iid)) = proto_carriers.get(ci as usize) else {
                continue;
            };
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            let mut wake_r = None;
            match &inst.op {
                Op::Mov { src }
                | Op::CheckCast { val: src, .. }
                | Op::ThrowUndefinedIfHole { value: src, .. }
                | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                    if let Some(r) = inst.result
                        && !proto_seeds.contains(&r)
                    {
                        let mut ch = false;
                        if let Some(inc) = classify_exact(exact_state, *src) {
                            ch |= merge_proto_exact_slot(exact_state, r, inc);
                        }
                        if let Some(f) = lookup_may(may, *src) {
                            ch |= may.entry(r).or_default().merge_from(
                                &f.sites,
                                f.saturated_classes,
                                f.may_escaped_or_unknown,
                            );
                        }
                        if ch {
                            wake_r = Some(r);
                        }
                    }
                }
                Op::Phi { entries } => {
                    if let Some(r) = inst.result
                        && !proto_seeds.contains(&r)
                    {
                        let (mut unvis, mut conf, mut agreed) = (false, false, None);
                        let (mut acc, mut non_p) = (ProtoMayFact::default(), false);
                        for e in entries {
                            if e.value == r {
                                continue;
                            }
                            if peeled.is_nullish(module, e.value) {
                                conf = true;
                                continue;
                            }
                            match classify_exact(exact_state, e.value) {
                                None => unvis = true,
                                Some(None) => conf = true,
                                Some(Some(c)) => match agreed {
                                    None => agreed = Some(c),
                                    Some(p) if p == c => {}
                                    Some(_) => conf = true,
                                },
                            }
                            if let Some(f) = lookup_may(may, e.value) {
                                let _ = acc.merge_from(
                                    &f.sites,
                                    f.saturated_classes,
                                    f.may_escaped_or_unknown,
                                );
                            } else if is_non_proto(may, pass, e.value) {
                                non_p = true;
                            }
                        }
                        let mut ch = if conf {
                            merge_proto_exact_slot(exact_state, r, None)
                        } else if !unvis && let Some(c) = agreed {
                            merge_proto_exact_slot(exact_state, r, Some(c))
                        } else {
                            false
                        };
                        if acc.is_active() {
                            ch |= may.entry(r).or_default().merge_from(
                                &acc.sites,
                                acc.saturated_classes,
                                acc.may_escaped_or_unknown || non_p,
                            );
                        }
                        if ch {
                            wake_r = Some(r);
                        }
                    }
                }
                Op::PutLexVar {
                    slot, value, kind, ..
                } if *kind != LexEnvKind::Patch && !peeled.is_nullish(module, *value) => {
                    let inc_ex = classify_exact(exact_state, *value);
                    let inc_may = lookup_may(may, *value);
                    let non_p = is_non_proto(may, pass, *value);
                    let sk = (class_id, lex_kind_tag(*kind), *slot);
                    let mut rch =
                        inc_ex.is_some_and(|i| merge_proto_exact_slot(&mut rec_exact, sk, i));
                    if let Some(ref f) = inc_may {
                        rch |= rec_may.entry(sk).or_default().merge_from(
                            &f.sites,
                            f.saturated_classes,
                            f.may_escaped_or_unknown,
                        );
                    }
                    if non_p {
                        rch |= rec_non_proto.insert(sk);
                    }
                    if rch && let Some(rs) = empty_eids_get_readers.get(&sk) {
                        wl.extend(rs.iter().copied());
                    }
                    let eids = lex_env.env_ids_at(iid);
                    if eids.is_empty() {
                        let mut uch = inc_ex
                            .is_some_and(|i| merge_proto_exact_slot(&mut unk_put_exact, sk, i));
                        if let Some(ref f) = inc_may {
                            uch |= unk_put_may.entry(sk).or_default().merge_from(
                                &f.sites,
                                f.saturated_classes,
                                f.may_escaped_or_unknown,
                            );
                        }
                        if non_p {
                            uch |= unk_put_non_proto.insert(sk);
                        }
                        if uch && let Some(rs) = known_eids_get_readers.get(&sk) {
                            wl.extend(rs.iter().copied());
                        }
                    } else {
                        for &eid in eids {
                            let k = (eid, *slot);
                            let mut sch = inc_ex
                                .is_some_and(|i| merge_proto_exact_slot(&mut lex_exact, k, i));
                            if let Some(ref f) = inc_may {
                                sch |= lex_may.entry(k).or_default().merge_from(
                                    &f.sites,
                                    f.saturated_classes,
                                    f.may_escaped_or_unknown,
                                );
                            }
                            if non_p {
                                sch |= lex_non_proto.insert(k);
                            }
                            if sch && let Some(rs) = lex_readers.get(&k) {
                                wl.extend(rs.iter().copied());
                            }
                        }
                    }
                }
                _ => {
                    wake_r = eval_proto_slot_load_or_mod_store(
                        peeled,
                        module,
                        links,
                        lex_env,
                        ns_carriers,
                        proto_seeds,
                        stored_lex_slots,
                        stored_rec_slots,
                        unknown_put_rec_slots,
                        stored_mod_slots,
                        mod_readers,
                        &classify_exact,
                        &lookup_may,
                        &is_non_proto,
                        pass,
                        class_id,
                        iid,
                        inst,
                        &lex_exact,
                        &unk_put_exact,
                        &mut mod_exact,
                        &lex_may,
                        &rec_may,
                        &unk_put_may,
                        &mut mod_may,
                        &lex_non_proto,
                        &rec_non_proto,
                        &unk_put_non_proto,
                        &mut mod_non_proto,
                        exact_state,
                        may,
                        &mut wl,
                    );
                }
            }
            if let Some(r) = wake_r
                && let Some(rs) = val_readers.get(&r)
            {
                wl.extend(rs.iter().copied());
            }
        }
    }
}

type ClassifyProtoExactFn<'a> =
    &'a dyn Fn(&HashMap<ValueId, Option<InstId>>, ValueId) -> Option<Option<InstId>>;
type LookupProtoMayFn<'a> =
    &'a dyn Fn(&DetHashMap<ValueId, ProtoMayFact>, ValueId) -> Option<ProtoMayFact>;
type IsNonProtoFn<'a> = &'a dyn Fn(&DetHashMap<ValueId, ProtoMayFact>, u8, ValueId) -> bool;

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper evaluating lexical-load and module-slot steps in run_proto_worklist"
)]
fn eval_proto_slot_load_or_mod_store(
    peeled: &PeeledVals,
    module: &Module,
    links: &ModuleLinkTable,
    lex_env: &StaticLexEnvIndex,
    ns_carriers: &NamespaceCarrierIndex,
    proto_seeds: &HashSet<ValueId>,
    stored_lex_slots: &HashSet<(u32, u16)>,
    stored_rec_slots: &HashSet<(ClassId, u8, u16)>,
    unknown_put_rec_slots: &HashSet<(ClassId, u8, u16)>,
    stored_mod_slots: &HashSet<ModuleSlotRef>,
    mod_readers: &DetHashMap<ModuleSlotRef, Vec<u32>>,
    classify_exact: ClassifyProtoExactFn<'_>,
    lookup_may: LookupProtoMayFn<'_>,
    is_non_proto: IsNonProtoFn<'_>,
    pass: u8,
    class_id: ClassId,
    iid: InstId,
    inst: &erek_ir::function::Inst,
    lex_exact: &HashMap<(u32, u16), Option<InstId>>,
    unk_put_exact: &HashMap<(ClassId, u8, u16), Option<InstId>>,
    mod_exact: &mut HashMap<ModuleSlotRef, Option<InstId>>,
    lex_may: &DetHashMap<(u32, u16), ProtoMayFact>,
    rec_may: &DetHashMap<(ClassId, u8, u16), ProtoMayFact>,
    unk_put_may: &DetHashMap<(ClassId, u8, u16), ProtoMayFact>,
    mod_may: &mut DetHashMap<ModuleSlotRef, ProtoMayFact>,
    lex_non_proto: &HashSet<(u32, u16)>,
    rec_non_proto: &HashSet<(ClassId, u8, u16)>,
    unk_put_non_proto: &HashSet<(ClassId, u8, u16)>,
    mod_non_proto: &mut HashSet<ModuleSlotRef>,
    exact_state: &mut HashMap<ValueId, Option<InstId>>,
    may: &mut DetHashMap<ValueId, ProtoMayFact>,
    wl: &mut Worklist<u32>,
) -> Option<ValueId> {
    match &inst.op {
        Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
            let r = inst.result.filter(|r| !proto_seeds.contains(r))?;
            let eids = lex_env.env_ids_at(iid);
            let sk = (class_id, lex_kind_tag(*kind), *slot);
            let mut ch = false;
            if eids.is_empty() {
                ch |= merge_proto_exact_slot(exact_state, r, None);
                if let Some(f) = rec_may.get(&sk).filter(|f| f.is_active()) {
                    let unk = f.may_escaped_or_unknown
                        || rec_non_proto.contains(&sk)
                        || !stored_rec_slots.contains(&sk);
                    ch |= may
                        .entry(r)
                        .or_default()
                        .merge_from(&f.sites, f.saturated_classes, unk);
                }
            } else {
                let unk_put = unknown_put_rec_slots.contains(&sk);
                if eids
                    .iter()
                    .any(|&eid| !stored_lex_slots.contains(&(eid, *slot)) && !unk_put)
                {
                    ch |= merge_proto_exact_slot(exact_state, r, None);
                } else {
                    for &eid in eids {
                        if let Some(&inc) = lex_exact.get(&(eid, *slot)) {
                            ch |= merge_proto_exact_slot(exact_state, r, inc);
                        }
                    }
                    if unk_put && let Some(&inc) = unk_put_exact.get(&sk) {
                        ch |= merge_proto_exact_slot(exact_state, r, inc);
                    }
                }
                let mut acc = ProtoMayFact::default();
                for &eid in eids {
                    if let Some(f) = lex_may.get(&(eid, *slot)) {
                        let _ =
                            acc.merge_from(&f.sites, f.saturated_classes, f.may_escaped_or_unknown);
                    }
                }
                if let Some(f) = unk_put_may.get(&sk) {
                    let _ = acc.merge_from(&f.sites, f.saturated_classes, f.may_escaped_or_unknown);
                }
                if acc.is_active() {
                    let unk = acc.may_escaped_or_unknown
                        || unk_put_non_proto.contains(&sk)
                        || eids.iter().any(|&eid| {
                            lex_non_proto.contains(&(eid, *slot))
                                || (!stored_lex_slots.contains(&(eid, *slot)) && !unk_put)
                        });
                    ch |= may.entry(r).or_default().merge_from(
                        &acc.sites,
                        acc.saturated_classes,
                        unk,
                    );
                }
            }
            ch.then_some(r)
        }
        Op::StoreModuleVar { index, value } if !peeled.is_nullish(module, *value) => {
            let sr = ModuleSlotRef {
                class_id,
                slot: *index,
            };
            let mut mch = classify_exact(exact_state, *value)
                .is_some_and(|i| merge_proto_exact_slot(mod_exact, sr, i));
            if let Some(f) = lookup_may(may, *value) {
                mch |= mod_may.entry(sr).or_default().merge_from(
                    &f.sites,
                    f.saturated_classes,
                    f.may_escaped_or_unknown,
                );
            }
            if is_non_proto(may, pass, *value) {
                mch |= mod_non_proto.insert(sr);
            }
            if mch && let Some(rs) = mod_readers.get(&sr) {
                wl.extend(rs.iter().copied());
            }
            None
        }
        Op::LoadModuleVar { index, kind } => {
            let r = inst.result.filter(|r| !proto_seeds.contains(r))?;
            let local_sr = ModuleSlotRef {
                class_id,
                slot: *index,
            };
            let (slots, ext_poison): (&[ModuleSlotRef], bool) = if kind.is_local() {
                (std::slice::from_ref(&local_sr), false)
            } else if let Some(t) = links.external_load(class_id, *index) {
                (
                    t.slots.as_slice(),
                    t.unresolved_external
                        || !t.external_imports.is_empty()
                        || !t.namespace_classes.is_empty(),
                )
            } else {
                (&[], true)
            };
            apply_proto_mod_read(
                r,
                slots,
                ext_poison,
                stored_mod_slots,
                mod_exact,
                mod_may,
                mod_non_proto,
                exact_state,
                may,
            )
            .then_some(r)
        }
        Op::LoadProp { .. } | Op::LoadPropDyn { .. } => {
            let r = inst.result.filter(|r| !proto_seeds.contains(r))?;
            let lu_opt = ns_carriers.resolve_export_lookup(peeled, module, links, &inst.op);
            let (slots, ext_poison) = match lu_opt.as_ref() {
                Some(lu) => (lu.slots.as_slice(), lu.ext_unresolved),
                None => (&[][..], true),
            };
            apply_proto_mod_read(
                r,
                slots,
                ext_poison,
                stored_mod_slots,
                mod_exact,
                mod_may,
                mod_non_proto,
                exact_state,
                may,
            )
            .then_some(r)
        }
        _ => None,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper merging module-slot exact and may prototype facts into a load result"
)]
fn apply_proto_mod_read(
    r: ValueId,
    slots: &[ModuleSlotRef],
    ext_poison: bool,
    stored_mod_slots: &HashSet<ModuleSlotRef>,
    mod_exact: &HashMap<ModuleSlotRef, Option<InstId>>,
    mod_may: &DetHashMap<ModuleSlotRef, ProtoMayFact>,
    mod_non_proto: &HashSet<ModuleSlotRef>,
    exact_state: &mut HashMap<ValueId, Option<InstId>>,
    may: &mut DetHashMap<ValueId, ProtoMayFact>,
) -> bool {
    let mut ch = false;
    if ext_poison || slots.is_empty() || slots.iter().any(|sr| !stored_mod_slots.contains(sr)) {
        ch |= merge_proto_exact_slot(exact_state, r, None);
    } else {
        for sr in slots {
            if let Some(&inc) = mod_exact.get(sr) {
                ch |= merge_proto_exact_slot(exact_state, r, inc);
            }
        }
    }
    let mut acc = ProtoMayFact::default();
    for sr in slots {
        if let Some(f) = mod_may.get(sr) {
            let _ = acc.merge_from(&f.sites, f.saturated_classes, f.may_escaped_or_unknown);
        }
    }
    if acc.is_active() {
        let unk = acc.may_escaped_or_unknown
            || ext_poison
            || slots
                .iter()
                .any(|sr| mod_non_proto.contains(sr) || !stored_mod_slots.contains(sr));
        ch |= may
            .entry(r)
            .or_default()
            .merge_from(&acc.sites, acc.saturated_classes, unk);
    }
    ch
}

const MAX_CALLABLE_TARGETS: usize = 16;
const MAX_OVERFLOW_INST_SYMS: usize = 8;

#[derive(Clone, Debug, Default)]
pub(crate) struct FnCarrierFact {
    pub(crate) funcs: Vec<FuncId>,
    pub(crate) overflow_inst_syms: Vec<Sym>,
    pub(crate) overflow_all_inst_methods: bool,
    pub(crate) saturated: bool,
    pub(crate) may_unknown: bool,
}

impl FnCarrierFact {
    #[inline]
    pub(crate) fn has_any_func(&self) -> bool {
        !self.funcs.is_empty()
            || !self.overflow_inst_syms.is_empty()
            || self.overflow_all_inst_methods
            || self.saturated
    }

    fn merge_fact(
        &mut self,
        src: &Self,
        extra_unk: bool,
        sat_out: Option<&mut BTreeSet<FuncId>>,
    ) -> bool {
        let mut ch = self.merge_from(
            &src.funcs,
            src.saturated,
            src.may_unknown || extra_unk,
            sat_out,
        );
        if src.overflow_all_inst_methods && !self.overflow_all_inst_methods {
            self.overflow_all_inst_methods = true;
            ch = true;
        }
        if !self.overflow_all_inst_methods {
            for &s in &src.overflow_inst_syms {
                if self.overflow_inst_syms.contains(&s) {
                    continue;
                }
                if self.overflow_inst_syms.len() < MAX_OVERFLOW_INST_SYMS {
                    self.overflow_inst_syms.push(s);
                    ch = true;
                } else {
                    self.overflow_all_inst_methods = true;
                    ch = true;
                    break;
                }
            }
        }
        ch
    }

    fn merge_from(
        &mut self,
        src_fns: &[FuncId],
        src_sat: bool,
        src_unk: bool,
        sat_out: Option<&mut BTreeSet<FuncId>>,
    ) -> bool {
        let was_sat = self.saturated;
        let mut ch = false;
        if src_sat && !self.saturated {
            self.saturated = true;
            ch = true;
        }
        if src_unk && !self.may_unknown {
            self.may_unknown = true;
            ch = true;
        }
        for &f in src_fns {
            if self.funcs.contains(&f) {
                continue;
            }
            if self.funcs.len() < MAX_CALLABLE_TARGETS {
                self.funcs.push(f);
                ch = true;
            } else if !self.saturated {
                self.saturated = true;
                ch = true;
            }
        }
        if self.saturated
            && let Some(out) = sat_out
        {
            if !was_sat {
                for &ef in &self.funcs {
                    out.insert(ef);
                }
            }
            for &sf in src_fns {
                out.insert(sf);
            }
        }
        ch
    }
}

#[inline]
fn is_definitely_non_class_return_val(peeled: &PeeledVals, module: &Module, rv: ValueId) -> bool {
    if is_confirmed_non_class_ctor(peeled, module, rv) {
        return true;
    }
    let pv = peeled.get(rv);
    let Some(ValueDef::Inst(iid)) = module.value(pv).map(|v| v.def) else {
        return false;
    };
    matches!(
        module.inst(iid).map(|i| &i.op),
        Some(
            Op::LoadConst(_)
                | Op::Compare { .. }
                | Op::UnaryOp { .. }
                | Op::BinaryOp { .. }
                | Op::TestProp { .. }
        )
    )
}

#[inline]
fn can_return_cls_candidate(peeled: &PeeledVals, module: &Module, fid: FuncId) -> bool {
    if !is_sync_body_func(module, fid) {
        return false;
    }
    let Some(fd) = module.func(fid) else {
        return false;
    };
    for &b in &fd.blocks {
        let Some(bb) = module.block(b) else { continue };
        for &iid in &bb.insts {
            if let Some(Op::Return { value: Some(rv) }) = module.inst(iid).map(|i| &i.op)
                && !is_definitely_non_class_return_val(peeled, module, *rv)
            {
                return true;
            }
        }
    }
    false
}

#[inline]
fn is_sync_body_func(module: &Module, fid: FuncId) -> bool {
    module.func(fid).is_some_and(|fd| {
        !fd.is_external
            && !fd.blocks.is_empty()
            && !matches!(
                fd.kind,
                FunctionKind::Generator
                    | FunctionKind::Async
                    | FunctionKind::AsyncGenerator
                    | FunctionKind::AsyncArrow
            )
    })
}

#[inline]
fn ctor_may_return_non_self(peeled: &PeeledVals, module: &Module, ctor_fid: FuncId) -> bool {
    let Some(fd) = module.func(ctor_fid) else {
        return false;
    };
    let this_param = match erek_analysis::dataflow::param_binding(module, ctor_fid) {
        erek_analysis::dataflow::ParamBinding::Precise {
            this_slot: Some(ts),
            ..
        } => fd.params.get(ts).copied(),
        _ => None,
    };
    for &b in &fd.blocks {
        let Some(bb) = module.block(b) else { continue };
        for &iid in &bb.insts {
            let Some(Op::Return { value: Some(rv) }) = module.inst(iid).map(|i| &i.op) else {
                continue;
            };
            if peeled.is_nullish(module, *rv) {
                continue;
            }
            let prv = peeled.get(*rv);
            if Some(prv) == this_param || Some(*rv) == this_param {
                continue;
            }
            match module.value(prv).map(|v| v.def) {
                Some(ValueDef::Inst(riid)) => {
                    if !matches!(
                        module.inst(riid).map(|i| &i.op),
                        Some(Op::Call {
                            kind: CallKind::Super
                                | CallKind::SuperSpread
                                | CallKind::SuperForwardAllArgs
                                | CallKind::SuperArrow,
                            ..
                        })
                    ) {
                        return true;
                    }
                }
                Some(ValueDef::Param(_) | ValueDef::Const(_) | ValueDef::ExceptionParam(_)) => {
                    return true;
                }
                None => {}
            }
        }
    }
    false
}

#[must_use]
pub(crate) fn compute_non_self_return_class_sites(
    peeled: &PeeledVals,
    module: &Module,
    class_sites_ordered: &[(InstId, FuncId, FuncId, Option<ValueId>)],
    class_super_site: &HashMap<InstId, InstId>,
    precomputed: Option<&BitSet>,
) -> HashSet<InstId> {
    let num_funcs = module.functions.len();
    let mut out = HashSet::new();
    for &(cls_site, _, ctor, _) in class_sites_ordered {
        let is_non_self = match precomputed {
            Some(bits) => ctor.index() < num_funcs && bits.contains(ctor.index()),
            None => ctor_may_return_non_self(peeled, module, ctor),
        };
        if is_non_self {
            out.insert(cls_site);
        }
    }
    if !out.is_empty() && !class_super_site.is_empty() {
        let sub_sites = super::view_methods::build_class_sub_sites(class_super_site);
        let mut stack: Vec<InstId> = out.iter().copied().collect();
        stack.sort_unstable_by_key(|id| id.raw());
        while let Some(cur) = stack.pop() {
            if let Some(subs) = sub_sites.get(&cur) {
                for &sub in subs {
                    if out.insert(sub) {
                        stack.push(sub);
                    }
                }
            }
        }
    }
    out
}

#[must_use]
#[inline]
pub(crate) fn op_may_interrupt_class_init_dominance(op: &Op) -> bool {
    op.is_terminator()
        || matches!(
            op,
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
                | Op::Throw { .. }
                | Op::ThrowIfSuperNotCalled { .. }
                | Op::ThrowNotExists
                | Op::ThrowPatternNonCoercible
                | Op::ThrowDeleteSuperProperty
                | Op::ThrowConstAssignment { .. }
                | Op::ThrowIfNotObject { .. }
        )
        || matches!(op, Op::LoadModuleVar { kind, .. } if kind.is_lazy())
}

#[inline]
fn is_const_primitive_val(module: &Module, peeled: &PeeledVals, v: ValueId) -> bool {
    let pm = peeled.mov(v);
    let cid_opt = match module.value(pm).map(|val| val.def) {
        Some(ValueDef::Const(cid)) => Some(cid),
        Some(ValueDef::Inst(di)) => match module.inst(di).map(|i| &i.op) {
            Some(Op::LoadConst(cid)) => Some(*cid),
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
                    | ConstView::Bool(_)
                    | ConstView::Int32(_)
                    | ConstView::Float32(_)
                    | ConstView::Number(_)
                    | ConstView::Int64(_)
                    | ConstView::UInt64(_)
                    | ConstView::String(_)
                    | ConstView::BigInt(_)
            )
        )
    })
}

#[must_use]
pub(crate) fn inst_may_interrupt_class_init_dominance(
    module: &Module,
    peeled: &PeeledVals,
    inst: &erek_ir::Inst,
    object_builtin_unmutated: bool,
    object_proto_clean: bool,
    objs_with_own_accessors: &DetHashSet<ValueId>,
) -> bool {
    if op_may_interrupt_class_init_dominance(&inst.op) {
        return true;
    }
    match &inst.op {
        Op::LoadProp { object, name } => {
            let pm = peeled.mov(*object);
            let is_cls_proto = module.sym.resolve(*name) == Some("prototype")
                && matches!(
                    module.value(pm).and_then(|val| match val.def {
                        ValueDef::Inst(di) => module.inst(di).map(|i| &i.op),
                        _ => None,
                    }),
                    Some(Op::DefineClass(_) | Op::DefineSendableClass(_))
                );
            if is_cls_proto {
                return false;
            }
            let is_clean_obj_builtin_method = object_builtin_unmutated
                && matches!(
                    module.sym.resolve(*name),
                    Some("defineProperty" | "getOwnPropertyDescriptor")
                )
                && matches!(
                    module.value(pm).and_then(|val| match val.def {
                        ValueDef::Inst(di) => module.inst(di).map(|i| &i.op),
                        _ => None,
                    }),
                    Some(Op::TryGetGlobal { name: g, .. })
                        if module.sym.resolve(*g) == Some("Object")
                )
                || (object_builtin_unmutated
                    && matches!(
                        module.sym.resolve(*name),
                        Some("defineProperty" | "getOwnPropertyDescriptor")
                    )
                    && matches!(
                        module.value(pm).and_then(|val| match val.def {
                            ValueDef::Inst(di) => module.inst(di).map(|i| &i.op),
                            _ => None,
                        }),
                        Some(Op::LoadProp {
                            object: go,
                            name: g,
                        }) if super::is_global_obj_val(module, peeled.mov(*go))
                            && module.sym.resolve(*g) == Some("Object")
                    ));
            !is_clean_obj_builtin_method
        }
        Op::SetObjectWithProto { .. }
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
        | Op::CopyDataProps { .. }
        | Op::CreateObjectWithExcludedKeys { .. }
        | Op::ArraySpread { .. }
        | Op::StorePropIdx { .. }
        | Op::StorePropDyn { .. }
        | Op::StoreSuper { .. } => true,
        Op::UnaryOp { operand, .. } => !is_const_primitive_val(module, peeled, *operand),
        Op::BinaryOp { lhs, rhs, .. } => {
            !is_const_primitive_val(module, peeled, *lhs)
                || !is_const_primitive_val(module, peeled, *rhs)
        }
        Op::Compare { op, lhs, rhs }
            if !matches!(op, erek_ir::CmpOp::StrictEq | erek_ir::CmpOp::StrictNotEq) =>
        {
            !is_const_primitive_val(module, peeled, *lhs)
                || !is_const_primitive_val(module, peeled, *rhs)
        }
        Op::StoreProp { object, .. } => {
            if !object_proto_clean {
                return true;
            }
            let pm = peeled.mov(*object);
            if objs_with_own_accessors.contains(object) || objs_with_own_accessors.contains(&pm) {
                return true;
            }
            !matches!(
                module.value(pm).and_then(|val| match val.def {
                    ValueDef::Inst(di) => module.inst(di).map(|i| &i.op),
                    _ => None,
                }),
                Some(Op::AllocObject { .. })
            )
        }
        _ => false,
    }
}

/// Resolved synchronous callable targets for an SSA value in [`CallableCarrierIndex`].
pub(crate) struct ResolvedCallable<'a> {
    pub(crate) funcs: &'a [FuncId],
    pub(crate) saturated: bool,
}

/// Module-wide synchronous callable carrier & escaped-function index (`O(|Module|)`).
pub(crate) struct CallableCarrierIndex {
    val_fns: DetHashMap<ValueId, FnCarrierFact>,
    val_ret_fns: DetHashMap<ValueId, FnCarrierFact>,
    val_new_fns: DetHashMap<ValueId, FnCarrierFact>,
    pub(crate) ctor_may_ret_non_self: BitSet,
    pub(crate) can_ret_cls_cand: BitSet,
    saturated_all_carrier_funcs: std::sync::Arc<[FuncId]>,
    saturated_non_accessor_carrier_funcs: std::sync::Arc<[FuncId]>,
    pub(crate) saturated_ret_carrier_funcs: Vec<FuncId>,
    pub(crate) custom_ret_cls_ctors: Vec<FuncId>,
    pub(crate) has_custom_return_ctor: bool,
    pub(crate) escaped_funcs: HashSet<FuncId>,
    pub(crate) all_funcs_escaped: bool,
}

impl CallableCarrierIndex {
    #[must_use]
    pub(crate) fn resolve_any_callable(
        &self,
        peeled: &PeeledVals,
        val: ValueId,
    ) -> Option<ResolvedCallable<'_>> {
        let pval = peeled.get(val);
        let f = self
            .val_fns
            .get(&val)
            .or_else(|| self.val_fns.get(&pval))
            .filter(|f| f.has_any_func())?;
        Some(ResolvedCallable {
            funcs: &f.funcs,
            saturated: f.saturated,
        })
    }

    #[must_use]
    #[inline]
    pub(crate) fn saturated_all_funcs_arc(&self) -> &std::sync::Arc<[FuncId]> {
        &self.saturated_all_carrier_funcs
    }

    #[must_use]
    #[inline]
    pub(crate) fn saturated_non_accessor_funcs_arc(&self) -> &std::sync::Arc<[FuncId]> {
        &self.saturated_non_accessor_carrier_funcs
    }

    #[must_use]
    pub(crate) fn resolve_for_kind(
        &self,
        peeled: &PeeledVals,
        callee: ValueId,
        kind: CallKind,
    ) -> Option<(&[FuncId], bool, bool)> {
        let pcal = peeled.get(callee);
        let map =
            if self.has_custom_return_ctor && matches!(kind, CallKind::New | CallKind::NewSpread) {
                &self.val_new_fns
            } else {
                &self.val_ret_fns
            };
        let f = map
            .get(&callee)
            .or_else(|| map.get(&pcal))
            .filter(|f| f.has_any_func())?;
        Some((&f.funcs, f.saturated, f.may_unknown))
    }

    #[must_use]
    pub(crate) fn build(
        peeled: &PeeledVals,
        module: &Module,
        links: &ModuleLinkTable,
        lex_env: &StaticLexEnvIndex,
        ns_carriers: &NamespaceCarrierIndex,
        skip_func: Option<FuncId>,
        skip_harness: bool,
    ) -> Self {
        let num_funcs = module.functions.len();
        let mut ctor_may_ret_non_self = BitSet::new(num_funcs);
        let mut can_ret_cls_cand = BitSet::new(num_funcs);
        for fi in 0..num_funcs {
            let fid = FuncId::new(fi as u32);
            if can_return_cls_candidate(peeled, module, fid) {
                can_ret_cls_cand.set(fi);
            }
            if ctor_may_return_non_self(peeled, module, fid) {
                ctor_may_ret_non_self.set(fi);
            }
        }
        let is_cls_cand = |f: FuncId| -> bool {
            let idx = f.index();
            idx < num_funcs && can_ret_cls_cand.contains(idx)
        };
        let is_non_self_ctor = |f: FuncId| -> bool {
            let idx = f.index();
            idx < num_funcs && ctor_may_ret_non_self.contains(idx)
        };

        let mut val_fns: DetHashMap<ValueId, FnCarrierFact> = DetHashMap::default();
        let mut val_ret_fns: DetHashMap<ValueId, FnCarrierFact> = DetHashMap::default();
        let mut fn_seeds: HashSet<ValueId> = HashSet::new();
        let mut ret_seeds: HashSet<ValueId> = HashSet::new();
        let mut cls_ctor_seeds: Vec<(ValueId, FuncId)> = Vec::new();
        let mut custom_ret_cls_ctors: Vec<FuncId> = Vec::new();
        let mut seen_custom_ret_ctors = BitSet::new(num_funcs);
        let mut has_custom_return_ctor = false;
        let mut carriers: Vec<(ClassId, InstId)> = Vec::new();
        let mut derived_vals: HashSet<ValueId> = HashSet::new();
        let mut stored_lex: HashSet<(u32, u16)> = HashSet::new();
        let mut stored_rec: HashSet<(ClassId, u8, u16)> = HashSet::new();
        let mut unk_put_rec: HashSet<(ClassId, u8, u16)> = HashSet::new();
        let mut stored_mod: HashSet<ModuleSlotRef> = HashSet::new();
        let mut stored_glob: HashSet<Sym> = HashSet::new();
        let mut has_dyn_glob = false;

        for (vi, vdata) in module.values.iter().enumerate() {
            if let ValueDef::Const(cid) = vdata.def
                && let Some(ConstView::MethodRef { func, .. }) = module.consts.get(cid)
            {
                let vid = ValueId::new(vi as u32);
                fn_seeds.insert(vid);
                let mut fact = FnCarrierFact::default();
                if is_sync_body_func(module, func) {
                    fact.funcs.push(func);
                } else {
                    fact.may_unknown = true;
                }
                val_fns.insert(vid, fact);
                if is_cls_cand(func) {
                    ret_seeds.insert(vid);
                    let mut rfact = FnCarrierFact::default();
                    rfact.funcs.push(func);
                    val_ret_fns.insert(vid, rfact);
                }
            }
        }

        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == skip_func
                || (skip_harness && fd.role == FuncRole::SyntheticHarness)
                || fd.blocks.is_empty()
            {
                continue;
            }
            let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                            if is_non_self_ctor(cls.ctor) {
                                has_custom_return_ctor = true;
                                let cidx = cls.ctor.index();
                                if cidx < num_funcs
                                    && !seen_custom_ret_ctors.contains(cidx)
                                    && is_cls_cand(cls.ctor)
                                {
                                    seen_custom_ret_ctors.set(cidx);
                                    custom_ret_cls_ctors.push(cls.ctor);
                                }
                            }
                            if let Some(r) = inst.result {
                                cls_ctor_seeds.push((r, cls.ctor));
                            }
                        }
                        Op::DefineFunc { body, .. } => {
                            if let Some(r) = inst.result {
                                fn_seeds.insert(r);
                                let mut fact = FnCarrierFact::default();
                                if is_sync_body_func(module, *body) {
                                    fact.funcs.push(*body);
                                } else {
                                    fact.may_unknown = true;
                                }
                                val_fns.insert(r, fact);
                                if is_cls_cand(*body) {
                                    ret_seeds.insert(r);
                                    let mut rfact = FnCarrierFact::default();
                                    rfact.funcs.push(*body);
                                    val_ret_fns.insert(r, rfact);
                                }
                            }
                        }
                        Op::AllocClosure { func } => {
                            if let Some(r) = inst.result {
                                fn_seeds.insert(r);
                                let mut fact = FnCarrierFact::default();
                                if let Some(bf) = peel_callable_func(module, peeled.get(*func))
                                    && is_sync_body_func(module, bf)
                                {
                                    fact.funcs.push(bf);
                                    if is_cls_cand(bf) {
                                        ret_seeds.insert(r);
                                        let mut rfact = FnCarrierFact::default();
                                        rfact.funcs.push(bf);
                                        val_ret_fns.insert(r, rfact);
                                    }
                                } else {
                                    fact.may_unknown = true;
                                }
                                val_fns.insert(r, fact);
                            }
                        }
                        Op::LoadProp { .. } | Op::LoadPropDyn { .. } => {
                            if let Some(r) = inst.result
                                && ns_carriers
                                    .resolve_export_lookup(peeled, module, links, &inst.op)
                                    .is_some()
                            {
                                carriers.push((f_cid, iid));
                                if !fn_seeds.contains(&r) {
                                    derived_vals.insert(r);
                                }
                            }
                        }
                        Op::Mov { .. }
                        | Op::CheckCast { .. }
                        | Op::ThrowUndefinedIfHole { .. }
                        | Op::ThrowUndefinedIfHoleWithName { .. }
                        | Op::LoadModuleVar { .. }
                        | Op::TryGetGlobal { .. } => {
                            if let Some(r) = inst.result {
                                carriers.push((f_cid, iid));
                                if !fn_seeds.contains(&r) {
                                    derived_vals.insert(r);
                                }
                            }
                        }
                        Op::Phi { entries } if !entries.is_empty() => {
                            if let Some(r) = inst.result {
                                carriers.push((f_cid, iid));
                                if !fn_seeds.contains(&r) {
                                    derived_vals.insert(r);
                                }
                            }
                        }
                        Op::PutLexVar {
                            slot, value, kind, ..
                        } if *kind != LexEnvKind::Patch => {
                            carriers.push((f_cid, iid));
                            if !peeled.is_nullish(module, *value) {
                                let sk = (f_cid, lex_kind_tag(*kind), *slot);
                                stored_rec.insert(sk);
                                let eids = lex_env.env_ids_at(iid);
                                if eids.is_empty() {
                                    unk_put_rec.insert(sk);
                                } else {
                                    for &eid in eids {
                                        stored_lex.insert((eid, *slot));
                                    }
                                }
                            }
                        }
                        Op::GetLexVar { kind, .. } if *kind != LexEnvKind::Patch => {
                            if let Some(r) = inst.result {
                                carriers.push((f_cid, iid));
                                if !fn_seeds.contains(&r) {
                                    derived_vals.insert(r);
                                }
                            }
                        }
                        Op::StoreModuleVar { index, value } => {
                            carriers.push((f_cid, iid));
                            if !peeled.is_nullish(module, *value) {
                                stored_mod.insert(ModuleSlotRef {
                                    class_id: f_cid,
                                    slot: *index,
                                });
                            }
                        }
                        Op::StoreGlobal { name, value }
                        | Op::StoreGlobalRecord { name, value, .. }
                        | Op::TryStoreGlobal { name, value } => {
                            carriers.push((f_cid, iid));
                            if !peeled.is_nullish(module, *value) {
                                stored_glob.insert(*name);
                            }
                        }
                        Op::StorePropDyn { object, key, .. }
                        | Op::StoreOwnPropDyn { object, key, .. }
                            if super::view_methods::is_global_obj_val(
                                module,
                                peeled.mov(*object),
                            ) && const_string_sym(module, peeled.mov(*key)).is_none() =>
                        {
                            has_dyn_glob = true;
                        }
                        _ => {}
                    }
                }
            }
        }

        let mut saturated_all_funcs: BTreeSet<FuncId> = BTreeSet::new();
        let mut saturated_ret_set: BTreeSet<FuncId> = BTreeSet::new();

        let mut val_new_fns: DetHashMap<ValueId, FnCarrierFact> = if has_custom_return_ctor {
            val_ret_fns.clone()
        } else {
            DetHashMap::default()
        };

        if !val_fns.is_empty() && !carriers.is_empty() {
            solve_callable_carriers(
                peeled,
                module,
                links,
                lex_env,
                ns_carriers,
                &fn_seeds,
                &carriers,
                &derived_vals,
                &stored_lex,
                &stored_rec,
                &unk_put_rec,
                &stored_mod,
                &stored_glob,
                has_dyn_glob,
                &mut saturated_all_funcs,
                &mut val_fns,
            );
        }
        let saturated_all_vec: Vec<FuncId> = saturated_all_funcs.iter().copied().collect();
        let saturated_non_acc_vec: Vec<FuncId> = saturated_all_vec
            .iter()
            .copied()
            .filter(|&f| {
                !matches!(
                    module.func(f).map(|fd| fd.kind),
                    Some(FunctionKind::Getter | FunctionKind::Setter)
                )
            })
            .collect();
        let saturated_all_carrier_funcs: std::sync::Arc<[FuncId]> =
            std::sync::Arc::from(saturated_all_vec);
        let saturated_non_accessor_carrier_funcs: std::sync::Arc<[FuncId]> =
            std::sync::Arc::from(saturated_non_acc_vec);

        if !val_ret_fns.is_empty() && !carriers.is_empty() {
            solve_callable_carriers(
                peeled,
                module,
                links,
                lex_env,
                ns_carriers,
                &ret_seeds,
                &carriers,
                &derived_vals,
                &stored_lex,
                &stored_rec,
                &unk_put_rec,
                &stored_mod,
                &stored_glob,
                has_dyn_glob,
                &mut saturated_ret_set,
                &mut val_ret_fns,
            );
        }

        if has_custom_return_ctor {
            let mut new_seeds = ret_seeds.clone();
            let mut new_derived = derived_vals.clone();
            for (r, ctor_fid) in cls_ctor_seeds {
                new_derived.remove(&r);
                if is_non_self_ctor(ctor_fid) && is_cls_cand(ctor_fid) {
                    new_seeds.insert(r);
                    let mut fact = FnCarrierFact::default();
                    fact.funcs.push(ctor_fid);
                    val_new_fns.insert(r, fact);
                }
            }
            if !val_new_fns.is_empty() && !carriers.is_empty() {
                solve_callable_carriers(
                    peeled,
                    module,
                    links,
                    lex_env,
                    ns_carriers,
                    &new_seeds,
                    &carriers,
                    &new_derived,
                    &stored_lex,
                    &stored_rec,
                    &unk_put_rec,
                    &stored_mod,
                    &stored_glob,
                    has_dyn_glob,
                    &mut saturated_ret_set,
                    &mut val_new_fns,
                );
            }
        }
        saturated_all_funcs.extend(saturated_ret_set.iter().copied());
        let mut saturated_ret_carrier_funcs: Vec<FuncId> = saturated_ret_set.into_iter().collect();
        saturated_ret_carrier_funcs.sort_unstable_by_key(|f| f.raw());

        let (escaped_funcs, all_funcs_escaped) = collect_escaped_funcs(
            peeled,
            module,
            lex_env,
            &val_fns,
            saturated_all_funcs.into_iter().collect(),
            skip_func,
            skip_harness,
        );
        Self {
            val_fns,
            val_ret_fns,
            val_new_fns,
            ctor_may_ret_non_self,
            can_ret_cls_cand,
            saturated_all_carrier_funcs,
            saturated_non_accessor_carrier_funcs,
            saturated_ret_carrier_funcs,
            custom_ret_cls_ctors,
            has_custom_return_ctor,
            escaped_funcs,
            all_funcs_escaped,
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal fixed-point worklist propagating synchronous callable carriers across slots"
)]
fn solve_callable_carriers(
    peeled: &PeeledVals,
    module: &Module,
    links: &ModuleLinkTable,
    lex_env: &StaticLexEnvIndex,
    ns_carriers: &NamespaceCarrierIndex,
    fn_seeds: &HashSet<ValueId>,
    carriers: &[(ClassId, InstId)],
    derived_vals: &HashSet<ValueId>,
    stored_lex: &HashSet<(u32, u16)>,
    stored_rec: &HashSet<(ClassId, u8, u16)>,
    unk_put_rec: &HashSet<(ClassId, u8, u16)>,
    stored_mod: &HashSet<ModuleSlotRef>,
    stored_glob: &HashSet<Sym>,
    has_dyn_glob: bool,
    sat_out: &mut BTreeSet<FuncId>,
    val_fns: &mut DetHashMap<ValueId, FnCarrierFact>,
) {
    let mut val_r: DetHashMap<ValueId, Vec<u32>> = DetHashMap::default();
    let mut lex_r: DetHashMap<(u32, u16), Vec<u32>> = DetHashMap::default();
    let mut empty_get_r: DetHashMap<(ClassId, u8, u16), Vec<u32>> = DetHashMap::default();
    let mut known_get_r: DetHashMap<(ClassId, u8, u16), Vec<u32>> = DetHashMap::default();
    let mut mod_r: DetHashMap<ModuleSlotRef, Vec<u32>> = DetHashMap::default();
    let mut glob_r: DetHashMap<Sym, Vec<u32>> = DetHashMap::default();
    let push_r = |l: &mut Vec<u32>, ci: u32| {
        if l.last() != Some(&ci) {
            l.push(ci);
        }
    };
    let mut add_vr = |v: ValueId, ci: u32| {
        push_r(val_r.entry(v).or_default(), ci);
        let pv = peeled.get(v);
        if pv != v {
            push_r(val_r.entry(pv).or_default(), ci);
        }
    };
    for (idx_u, &(cid, iid)) in carriers.iter().enumerate() {
        let (Some(inst), Ok(ci)) = (module.inst(iid), u32::try_from(idx_u)) else {
            continue;
        };
        match &inst.op {
            Op::Mov { src }
            | Op::CheckCast { val: src, .. }
            | Op::ThrowUndefinedIfHole { value: src, .. }
            | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => add_vr(*src, ci),
            Op::Phi { entries } => {
                for e in entries {
                    if Some(e.value) != inst.result {
                        add_vr(e.value, ci);
                    }
                }
            }
            Op::PutLexVar { value, .. }
            | Op::StoreModuleVar { value, .. }
            | Op::StoreGlobal { value, .. }
            | Op::StoreGlobalRecord { value, .. }
            | Op::TryStoreGlobal { value, .. } => add_vr(*value, ci),
            Op::GetLexVar { slot, kind, .. } => {
                let eids = lex_env.env_ids_at(iid);
                let sk = (cid, lex_kind_tag(*kind), *slot);
                if eids.is_empty() {
                    push_r(empty_get_r.entry(sk).or_default(), ci);
                } else {
                    for &eid in eids {
                        push_r(lex_r.entry((eid, *slot)).or_default(), ci);
                    }
                    push_r(known_get_r.entry(sk).or_default(), ci);
                }
            }
            Op::LoadModuleVar { index, kind } => {
                if kind.is_local() {
                    push_r(
                        mod_r
                            .entry(ModuleSlotRef {
                                class_id: cid,
                                slot: *index,
                            })
                            .or_default(),
                        ci,
                    );
                } else if let Some(t) = links.external_load(cid, *index) {
                    for &sr in &t.slots {
                        push_r(mod_r.entry(sr).or_default(), ci);
                    }
                }
            }
            Op::TryGetGlobal { name, .. } => push_r(glob_r.entry(*name).or_default(), ci),
            Op::LoadProp { .. } | Op::LoadPropDyn { .. } => {
                if let Some(lu) = ns_carriers.resolve_export_lookup(peeled, module, links, &inst.op)
                {
                    for &sr in lu.slots.as_slice() {
                        push_r(mod_r.entry(sr).or_default(), ci);
                    }
                }
            }
            _ => {}
        }
    }

    let mut lex_fn: DetHashMap<(u32, u16), FnCarrierFact> = DetHashMap::default();
    let mut rec_fn: DetHashMap<(ClassId, u8, u16), FnCarrierFact> = DetHashMap::default();
    let mut unk_fn: DetHashMap<(ClassId, u8, u16), FnCarrierFact> = DetHashMap::default();
    let mut mod_fn: DetHashMap<ModuleSlotRef, FnCarrierFact> = DetHashMap::default();
    let mut glob_fn: DetHashMap<Sym, FnCarrierFact> = DetHashMap::default();
    let mut lex_bad: HashSet<(u32, u16)> = HashSet::new();
    let mut rec_bad: HashSet<(ClassId, u8, u16)> = HashSet::new();
    let mut unk_bad: HashSet<(ClassId, u8, u16)> = HashSet::new();
    let mut mod_bad: HashSet<ModuleSlotRef> = HashSet::new();
    let mut glob_bad: HashSet<Sym> = HashSet::new();

    let lookup_fn = |m: &DetHashMap<ValueId, FnCarrierFact>, v: ValueId| -> Option<FnCarrierFact> {
        let pv = peeled.get(v);
        m.get(&v)
            .or_else(|| m.get(&pv))
            .cloned()
            .filter(FnCarrierFact::has_any_func)
    };
    let is_non_fn = |m: &DetHashMap<ValueId, FnCarrierFact>, pass: u8, v: ValueId| -> bool {
        let pv = peeled.get(v);
        if peeled.is_nullish(module, v) || peeled.is_nullish(module, pv) {
            return false;
        }
        if let Some(f) = m.get(&v).or_else(|| m.get(&pv)) {
            return !f.has_any_func() || f.may_unknown;
        }
        !(pass == 0 && (derived_vals.contains(&v) || derived_vals.contains(&pv)))
    };

    let mut wl = Worklist::<u32>::with_domain(carriers.len());
    for i in 0..carriers.len() {
        if let Ok(ci) = u32::try_from(i) {
            wl.push(ci);
        }
    }
    for pass in 0..2u8 {
        if pass == 1 {
            let mut ung: Vec<ValueId> = derived_vals
                .iter()
                .copied()
                .filter(|v| !val_fns.contains_key(v))
                .collect();
            if ung.is_empty() {
                break;
            }
            ung.sort_unstable_by_key(|v| v.raw());
            for v in ung {
                if let Some(rs) = val_r.get(&v) {
                    wl.extend(rs.iter().copied());
                }
            }
        }
        while let Some(ci) = wl.pop() {
            let Some(&(cid, iid)) = carriers.get(ci as usize) else {
                continue;
            };
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            let mut wake = None;
            match &inst.op {
                Op::Mov { src }
                | Op::CheckCast { val: src, .. }
                | Op::ThrowUndefinedIfHole { value: src, .. }
                | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                    if let Some(r) = inst.result.filter(|r| !fn_seeds.contains(r))
                        && let Some(f) = lookup_fn(val_fns, *src)
                        && val_fns
                            .entry(r)
                            .or_default()
                            .merge_fact(&f, false, Some(sat_out))
                    {
                        wake = Some(r);
                    }
                }
                Op::Phi { entries } => {
                    if let Some(r) = inst.result.filter(|r| !fn_seeds.contains(r)) {
                        let (mut acc, mut bad) = (FnCarrierFact::default(), false);
                        for e in entries {
                            if e.value == r || peeled.is_nullish(module, e.value) {
                                continue;
                            }
                            if let Some(f) = lookup_fn(val_fns, e.value) {
                                let _ = acc.merge_fact(&f, false, Some(sat_out));
                            } else if is_non_fn(val_fns, pass, e.value) {
                                bad = true;
                            }
                        }
                        if acc.has_any_func()
                            && val_fns
                                .entry(r)
                                .or_default()
                                .merge_fact(&acc, bad, Some(sat_out))
                        {
                            wake = Some(r);
                        }
                    }
                }
                _ => {
                    wake = eval_callable_slot_step(
                        peeled,
                        module,
                        links,
                        lex_env,
                        ns_carriers,
                        fn_seeds,
                        stored_lex,
                        stored_rec,
                        unk_put_rec,
                        stored_mod,
                        stored_glob,
                        has_dyn_glob,
                        &lex_r,
                        &empty_get_r,
                        &known_get_r,
                        &mod_r,
                        &glob_r,
                        &lookup_fn,
                        &is_non_fn,
                        pass,
                        cid,
                        iid,
                        inst,
                        &mut lex_fn,
                        &mut rec_fn,
                        &mut unk_fn,
                        &mut mod_fn,
                        &mut glob_fn,
                        &mut lex_bad,
                        &mut rec_bad,
                        &mut unk_bad,
                        &mut mod_bad,
                        &mut glob_bad,
                        sat_out,
                        val_fns,
                        &mut wl,
                    );
                }
            }
            if let Some(r) = wake
                && let Some(rs) = val_r.get(&r)
            {
                wl.extend(rs.iter().copied());
            }
        }
    }
}

type LookupFnCarrierFn<'a> =
    &'a dyn Fn(&DetHashMap<ValueId, FnCarrierFact>, ValueId) -> Option<FnCarrierFact>;
type IsNonFnCarrierFn<'a> = &'a dyn Fn(&DetHashMap<ValueId, FnCarrierFact>, u8, ValueId) -> bool;

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper evaluating lexical, module, and global callable-slot steps"
)]
fn eval_callable_slot_step(
    peeled: &PeeledVals,
    module: &Module,
    links: &ModuleLinkTable,
    lex_env: &StaticLexEnvIndex,
    ns_carriers: &NamespaceCarrierIndex,
    fn_seeds: &HashSet<ValueId>,
    stored_lex: &HashSet<(u32, u16)>,
    stored_rec: &HashSet<(ClassId, u8, u16)>,
    unk_put_rec: &HashSet<(ClassId, u8, u16)>,
    stored_mod: &HashSet<ModuleSlotRef>,
    stored_glob: &HashSet<Sym>,
    has_dyn_glob: bool,
    lex_r: &DetHashMap<(u32, u16), Vec<u32>>,
    empty_get_r: &DetHashMap<(ClassId, u8, u16), Vec<u32>>,
    known_get_r: &DetHashMap<(ClassId, u8, u16), Vec<u32>>,
    mod_r: &DetHashMap<ModuleSlotRef, Vec<u32>>,
    glob_r: &DetHashMap<Sym, Vec<u32>>,
    lookup_fn: LookupFnCarrierFn<'_>,
    is_non_fn: IsNonFnCarrierFn<'_>,
    pass: u8,
    cid: ClassId,
    iid: InstId,
    inst: &erek_ir::function::Inst,
    lex_fn: &mut DetHashMap<(u32, u16), FnCarrierFact>,
    rec_fn: &mut DetHashMap<(ClassId, u8, u16), FnCarrierFact>,
    unk_fn: &mut DetHashMap<(ClassId, u8, u16), FnCarrierFact>,
    mod_fn: &mut DetHashMap<ModuleSlotRef, FnCarrierFact>,
    glob_fn: &mut DetHashMap<Sym, FnCarrierFact>,
    lex_bad: &mut HashSet<(u32, u16)>,
    rec_bad: &mut HashSet<(ClassId, u8, u16)>,
    unk_bad: &mut HashSet<(ClassId, u8, u16)>,
    mod_bad: &mut HashSet<ModuleSlotRef>,
    glob_bad: &mut HashSet<Sym>,
    sat_out: &mut BTreeSet<FuncId>,
    val_fns: &mut DetHashMap<ValueId, FnCarrierFact>,
    wl: &mut Worklist<u32>,
) -> Option<ValueId> {
    match &inst.op {
        Op::PutLexVar {
            slot, value, kind, ..
        } if *kind != LexEnvKind::Patch && !peeled.is_nullish(module, *value) => {
            let inc = lookup_fn(val_fns, *value);
            let bad = is_non_fn(val_fns, pass, *value);
            let sk = (cid, lex_kind_tag(*kind), *slot);
            let mut rch = false;
            if let Some(ref f) = inc {
                rch |= rec_fn
                    .entry(sk)
                    .or_default()
                    .merge_fact(f, false, Some(sat_out));
            }
            if bad {
                rch |= rec_bad.insert(sk);
            }
            if rch && let Some(rs) = empty_get_r.get(&sk) {
                wl.extend(rs.iter().copied());
            }
            let eids = lex_env.env_ids_at(iid);
            if eids.is_empty() {
                let mut uch = false;
                if let Some(ref f) = inc {
                    uch |= unk_fn
                        .entry(sk)
                        .or_default()
                        .merge_fact(f, false, Some(sat_out));
                }
                if bad {
                    uch |= unk_bad.insert(sk);
                }
                if uch && let Some(rs) = known_get_r.get(&sk) {
                    wl.extend(rs.iter().copied());
                }
            } else {
                for &eid in eids {
                    let k = (eid, *slot);
                    let mut sch = false;
                    if let Some(ref f) = inc {
                        sch |= lex_fn
                            .entry(k)
                            .or_default()
                            .merge_fact(f, false, Some(sat_out));
                    }
                    if bad {
                        sch |= lex_bad.insert(k);
                    }
                    if sch && let Some(rs) = lex_r.get(&k) {
                        wl.extend(rs.iter().copied());
                    }
                }
            }
            None
        }
        Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
            let r = inst.result.filter(|r| !fn_seeds.contains(r))?;
            let eids = lex_env.env_ids_at(iid);
            let sk = (cid, lex_kind_tag(*kind), *slot);
            if eids.is_empty() {
                let f = rec_fn.get(&sk).filter(|f| f.has_any_func())?;
                let unk = rec_bad.contains(&sk) || !stored_rec.contains(&sk);
                return val_fns
                    .entry(r)
                    .or_default()
                    .merge_fact(f, unk, Some(sat_out))
                    .then_some(r);
            }
            let mut acc = FnCarrierFact::default();
            for &eid in eids {
                if let Some(f) = lex_fn.get(&(eid, *slot)) {
                    let _ = acc.merge_fact(f, false, Some(sat_out));
                }
            }
            if let Some(f) = unk_fn.get(&sk) {
                let _ = acc.merge_fact(f, false, Some(sat_out));
            }
            if !acc.has_any_func() {
                return None;
            }
            let uput = unk_put_rec.contains(&sk);
            let unk = unk_bad.contains(&sk)
                || eids.iter().any(|&eid| {
                    lex_bad.contains(&(eid, *slot))
                        || (!stored_lex.contains(&(eid, *slot)) && !uput)
                });
            val_fns
                .entry(r)
                .or_default()
                .merge_fact(&acc, unk, Some(sat_out))
                .then_some(r)
        }
        Op::StoreModuleVar { index, value } if !peeled.is_nullish(module, *value) => {
            let sr = ModuleSlotRef {
                class_id: cid,
                slot: *index,
            };
            let mut ch = false;
            if let Some(f) = lookup_fn(val_fns, *value) {
                ch |= mod_fn
                    .entry(sr)
                    .or_default()
                    .merge_fact(&f, false, Some(sat_out));
            }
            if is_non_fn(val_fns, pass, *value) {
                ch |= mod_bad.insert(sr);
            }
            if ch && let Some(rs) = mod_r.get(&sr) {
                wl.extend(rs.iter().copied());
            }
            None
        }
        Op::LoadModuleVar { index, kind } => {
            let r = inst.result.filter(|r| !fn_seeds.contains(r))?;
            let local_sr = ModuleSlotRef {
                class_id: cid,
                slot: *index,
            };
            let (slots, ext_p): (&[ModuleSlotRef], bool) = if kind.is_local() {
                (std::slice::from_ref(&local_sr), false)
            } else if let Some(t) = links.external_load(cid, *index) {
                (
                    t.slots.as_slice(),
                    t.unresolved_external
                        || !t.external_imports.is_empty()
                        || !t.namespace_classes.is_empty(),
                )
            } else {
                (&[], true)
            };
            let mut acc = FnCarrierFact::default();
            for sr in slots {
                if let Some(f) = mod_fn.get(sr) {
                    let _ = acc.merge_fact(f, false, Some(sat_out));
                }
            }
            if !acc.has_any_func() {
                return None;
            }
            let unk = ext_p
                || slots
                    .iter()
                    .any(|sr| mod_bad.contains(sr) || !stored_mod.contains(sr));
            val_fns
                .entry(r)
                .or_default()
                .merge_fact(&acc, unk, Some(sat_out))
                .then_some(r)
        }
        Op::StoreGlobal { name, value }
        | Op::StoreGlobalRecord { name, value, .. }
        | Op::TryStoreGlobal { name, value }
            if !peeled.is_nullish(module, *value) =>
        {
            let mut ch = false;
            if let Some(f) = lookup_fn(val_fns, *value) {
                ch |= glob_fn
                    .entry(*name)
                    .or_default()
                    .merge_fact(&f, false, Some(sat_out));
            }
            if is_non_fn(val_fns, pass, *value) {
                ch |= glob_bad.insert(*name);
            }
            if ch && let Some(rs) = glob_r.get(name) {
                wl.extend(rs.iter().copied());
            }
            None
        }
        Op::TryGetGlobal { name, .. } => {
            let r = inst.result.filter(|r| !fn_seeds.contains(r))?;
            let f = glob_fn.get(name).filter(|f| f.has_any_func())?;
            let unk = has_dyn_glob || glob_bad.contains(name) || !stored_glob.contains(name);
            val_fns
                .entry(r)
                .or_default()
                .merge_fact(f, unk, Some(sat_out))
                .then_some(r)
        }
        Op::LoadProp { .. } | Op::LoadPropDyn { .. } => {
            let r = inst.result.filter(|r| !fn_seeds.contains(r))?;
            let lu = ns_carriers.resolve_export_lookup(peeled, module, links, &inst.op)?;
            let mut acc = FnCarrierFact::default();
            for sr in lu.slots.as_slice() {
                if let Some(f) = mod_fn.get(sr) {
                    let _ = acc.merge_fact(f, false, Some(sat_out));
                }
            }
            if !acc.has_any_func() {
                return None;
            }
            let unk = lu.ext_unresolved
                || lu
                    .slots
                    .iter()
                    .any(|sr| mod_bad.contains(sr) || !stored_mod.contains(sr));
            val_fns
                .entry(r)
                .or_default()
                .merge_fact(&acc, unk, Some(sat_out))
                .then_some(r)
        }
        _ => None,
    }
}

fn collect_escaped_funcs(
    peeled: &PeeledVals,
    module: &Module,
    lex_env: &StaticLexEnvIndex,
    val_fns: &DetHashMap<ValueId, FnCarrierFact>,
    mut escaped: HashSet<FuncId>,
    skip_func: Option<FuncId>,
    skip_harness: bool,
) -> (HashSet<FuncId>, bool) {
    let mut all_funcs_escaped = false;
    for rec in &module.module_records {
        if let Some(ef) = rec.entry_func {
            escaped.insert(ef);
        }
    }
    let const_methods = erek_ir::consts::ConstMethodIndex::build(&module.consts);
    let mut visited_consts = BitSet::new(module.consts.len());
    let mut expand_const_methods = |cid: ConstId, escaped: &mut HashSet<FuncId>| {
        let cidx = cid.index();
        if !visited_consts.contains(cidx) {
            visited_consts.set(cidx);
            for &mf in const_methods.get(cid) {
                escaped.insert(mf);
            }
        }
    };
    for (fi, fd) in module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        if Some(fid) == skip_func
            || (skip_harness && fd.role == FuncRole::SyntheticHarness)
            || fd.blocks.is_empty()
        {
            continue;
        }
        if fd.role == FuncRole::ModuleInit {
            escaped.insert(fid);
        }
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Op::DefineClass(cls) | Op::DefineSendableClass(cls) = &inst.op {
                    escaped.insert(cls.ctor);
                }
                inst.op.for_each_const_id(|cid| {
                    expand_const_methods(cid, &mut escaped);
                });
                inst.op.for_each_operand(|ov| {
                    if let Some(ValueDef::Const(cid)) = module.value(ov).map(|v| v.def)
                        && module.consts.is_composite(cid)
                    {
                        expand_const_methods(cid, &mut escaped);
                    }
                    let pov = peeled.get(ov);
                    let Some(fact) = val_fns
                        .get(&ov)
                        .or_else(|| val_fns.get(&pov))
                        .filter(|f| f.has_any_func())
                    else {
                        return;
                    };
                    let safe = match &inst.op {
                        Op::Mov { .. }
                        | Op::CheckCast { .. }
                        | Op::Phi { .. }
                        | Op::ThrowUndefinedIfHole { .. }
                        | Op::ThrowUndefinedIfHoleWithName { .. }
                        | Op::Compare { .. }
                        | Op::UnaryOp { .. }
                        | Op::CondBranch { .. }
                        | Op::Branch { .. }
                        | Op::Switch(_) => true,
                        Op::PutLexVar { kind, .. } => {
                            *kind != LexEnvKind::Patch && !lex_env.env_ids_at(iid).is_empty()
                        }
                        Op::Call {
                            callee,
                            this,
                            args,
                            kind:
                                CallKind::Direct
                                | CallKind::Dynamic
                                | CallKind::New
                                | CallKind::NewSpread,
                        } => *callee == ov && this.is_none_or(|t| t != ov) && !args.contains(&ov),
                        _ => false,
                    };
                    if !safe {
                        for &f in &fact.funcs {
                            escaped.insert(f);
                        }
                        if fact.saturated {
                            all_funcs_escaped = true;
                        }
                    }
                });
            }
        }
    }
    (escaped, all_funcs_escaped)
}

const MAX_RETURN_CLS_SITES: usize = 32;

pub(crate) struct CallReturnNode {
    pub(crate) call_res: ValueId,
    pub(crate) callees: Vec<FuncId>,
    pub(crate) callee_uncertain: bool,
    pub(crate) callee_saturated: bool,
    pub(crate) watches_overflow_pool: bool,
}

#[derive(Default)]
struct FnReturnClsState {
    sites: Vec<InstId>,
    saturated: bool,
    may_unknown: bool,
}

/// Purely event-driven bipartite `FuncId` return-hub propagating class carriers across
/// `Op::Return` -> `Op::Call` in `O(active_edges)` with zero full-target rescans.
pub(crate) struct CallReturnClassHub {
    pub(crate) call_nodes: Vec<CallReturnNode>,
    val_to_return_fns: DetHashMap<ValueId, BTreeSet<FuncId>>,
    calls_of_fn: DetHashMap<FuncId, Vec<u32>>,
    new_callee_to_calls: DetHashMap<ValueId, Vec<u32>>,
    registered_fns: DetHashSet<FuncId>,
    init_return_vals: Vec<ValueId>,
    init_return_val_set: DetHashSet<ValueId>,
    fn_ret: DetHashMap<FuncId, FnReturnClsState>,
    ctor_may_ret_non_self: BitSet,
    can_ret_cls_cand: BitSet,
    num_funcs: usize,
    custom_ret_cls_ctors: Vec<FuncId>,
    has_custom_ret_cls_ctors: bool,
    all_custom_ctors_in_overflow_pool: bool,
    overflow_pool_fns: DetHashSet<FuncId>,
    overflow_watched_calls: Vec<u32>,
    overflow_pool_has_cls_return: bool,
}

impl CallReturnClassHub {
    fn ensure_target_fn(&mut self, peeled: &PeeledVals, module: &Module, tf: FuncId) {
        if !self.registered_fns.insert(tf) {
            return;
        }
        let Some(tfd) = module.func(tf) else {
            self.fn_ret.entry(tf).or_default().may_unknown = true;
            return;
        };
        let mut has_empty_or_null = false;
        let mut saw_rv = false;
        for &b in &tfd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Op::Return { value } = &inst.op {
                    match value {
                        None => has_empty_or_null = true,
                        Some(rv) if peeled.is_nullish(module, *rv) => has_empty_or_null = true,
                        Some(rv) => {
                            saw_rv = true;
                            if self.init_return_val_set.insert(*rv) {
                                self.init_return_vals.push(*rv);
                            }
                            self.val_to_return_fns.entry(*rv).or_default().insert(tf);
                            let prv = peeled.get(*rv);
                            if prv != *rv {
                                self.val_to_return_fns.entry(prv).or_default().insert(tf);
                            }
                        }
                    }
                }
            }
        }
        if has_empty_or_null || !saw_rv {
            self.fn_ret.entry(tf).or_default().may_unknown = true;
        }
    }

    #[must_use]
    pub(crate) fn build(
        peeled: &PeeledVals,
        module: &Module,
        callable_carriers: &CallableCarrierIndex,
        is_excluded_call: &dyn Fn(InstId) -> bool,
        skip_func: Option<FuncId>,
        skip_harness: bool,
    ) -> Self {
        let mut hub = Self {
            call_nodes: Vec::new(),
            val_to_return_fns: DetHashMap::default(),
            calls_of_fn: DetHashMap::default(),
            new_callee_to_calls: DetHashMap::default(),
            registered_fns: DetHashSet::default(),
            init_return_vals: Vec::new(),
            init_return_val_set: DetHashSet::default(),
            fn_ret: DetHashMap::default(),
            ctor_may_ret_non_self: callable_carriers.ctor_may_ret_non_self.clone(),
            can_ret_cls_cand: callable_carriers.can_ret_cls_cand.clone(),
            num_funcs: module.functions.len(),
            custom_ret_cls_ctors: callable_carriers.custom_ret_cls_ctors.clone(),
            has_custom_ret_cls_ctors: !callable_carriers.custom_ret_cls_ctors.is_empty(),
            all_custom_ctors_in_overflow_pool: false,
            overflow_pool_fns: DetHashSet::default(),
            overflow_watched_calls: Vec::new(),
            overflow_pool_has_cls_return: false,
        };

        let mut target_fn_set: BTreeSet<FuncId> = BTreeSet::new();
        for &f in &callable_carriers.saturated_ret_carrier_funcs {
            hub.overflow_pool_fns.insert(f);
            target_fn_set.insert(f);
        }

        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == skip_func
                || (skip_harness && fd.role == FuncRole::SyntheticHarness)
                || fd.blocks.is_empty()
            {
                continue;
            }
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    let Some(call_res) = inst.result else {
                        continue;
                    };
                    if let Op::Call {
                        callee,
                        kind:
                            kind @ (CallKind::New
                            | CallKind::NewSpread
                            | CallKind::Direct
                            | CallKind::Dynamic),
                        ..
                    } = &inst.op
                        && !is_excluded_call(iid)
                    {
                        let is_new = matches!(kind, CallKind::New | CallKind::NewSpread);
                        let watch_new_cls = callable_carriers.has_custom_return_ctor
                            && is_new
                            && !is_confirmed_non_class_ctor(peeled, module, *callee);
                        if let Some((fns, sat, unk)) =
                            callable_carriers.resolve_for_kind(peeled, *callee, *kind)
                            && (!fns.is_empty() || sat)
                            && let Ok(cidx) = u32::try_from(hub.call_nodes.len())
                        {
                            let mut callees: Vec<FuncId> = Vec::with_capacity(fns.len());
                            for &f in fns {
                                if !callees.contains(&f) {
                                    callees.push(f);
                                    target_fn_set.insert(f);
                                    hub.calls_of_fn.entry(f).or_default().push(cidx);
                                }
                            }
                            if sat {
                                hub.overflow_watched_calls.push(cidx);
                            }
                            hub.call_nodes.push(CallReturnNode {
                                call_res,
                                callees,
                                callee_uncertain: sat || unk,
                                callee_saturated: false,
                                watches_overflow_pool: sat,
                            });
                            if watch_new_cls {
                                hub.add_new_callee_watch(peeled, *callee, cidx);
                            }
                        } else if watch_new_cls
                            && let Ok(cidx) = u32::try_from(hub.call_nodes.len())
                        {
                            hub.call_nodes.push(CallReturnNode {
                                call_res,
                                callees: Vec::new(),
                                callee_uncertain: false,
                                callee_saturated: false,
                                watches_overflow_pool: false,
                            });
                            hub.add_new_callee_watch(peeled, *callee, cidx);
                        }
                    }
                }
            }
        }

        for tf in target_fn_set {
            hub.ensure_target_fn(peeled, module, tf);
        }
        hub
    }

    fn add_new_callee_watch(&mut self, peeled: &PeeledVals, callee: ValueId, cidx: u32) {
        let list = self.new_callee_to_calls.entry(callee).or_default();
        if list.last() != Some(&cidx) {
            list.push(cidx);
        }
        let pcal = peeled.get(callee);
        if pcal != callee {
            let plist = self.new_callee_to_calls.entry(pcal).or_default();
            if plist.last() != Some(&cidx) {
                plist.push(cidx);
            }
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.call_nodes.is_empty()
    }

    pub(crate) fn register_derived_calls(
        &self,
        class_seeds: &HashSet<ValueId>,
        derived_cls_vals: &mut HashSet<ValueId>,
        mut clean_non_carrier: Option<&mut HashSet<ValueId>>,
        may_unknown_cls: &mut HashSet<ValueId>,
    ) {
        for node in &self.call_nodes {
            if !class_seeds.contains(&node.call_res) {
                derived_cls_vals.insert(node.call_res);
                if let Some(clean) = clean_non_carrier.as_deref_mut() {
                    clean.remove(&node.call_res);
                }
                if node.callee_uncertain {
                    may_unknown_cls.insert(node.call_res);
                }
            }
        }
    }

    pub(crate) fn seed_initial_returns(
        &mut self,
        peeled: &PeeledVals,
        module: &Module,
        val_cls: &HashMap<ValueId, Vec<InstId>>,
        saturated_val_cls: &HashSet<ValueId>,
        is_unk: &dyn Fn(ValueId) -> bool,
        call_wl: &mut Worklist<u32>,
    ) {
        if !self.new_callee_to_calls.is_empty() {
            let mut watched: Vec<ValueId> = self.new_callee_to_calls.keys().copied().collect();
            watched.sort_unstable_by_key(|v| v.raw());
            for v in watched {
                self.update_new_callee(
                    peeled,
                    module,
                    v,
                    val_cls,
                    saturated_val_cls,
                    is_unk,
                    call_wl,
                );
            }
        }
        self.drain_init_return_vals(peeled, module, val_cls, saturated_val_cls, is_unk, call_wl);
    }

    fn drain_init_return_vals(
        &mut self,
        peeled: &PeeledVals,
        module: &Module,
        val_cls: &HashMap<ValueId, Vec<InstId>>,
        saturated_val_cls: &HashSet<ValueId>,
        is_unk: &dyn Fn(ValueId) -> bool,
        call_wl: &mut Worklist<u32>,
    ) {
        while !self.init_return_vals.is_empty() {
            let batch = std::mem::take(&mut self.init_return_vals);
            for rv in batch {
                self.notify_return_val(
                    peeled,
                    module,
                    rv,
                    val_cls,
                    saturated_val_cls,
                    is_unk,
                    call_wl,
                );
            }
        }
    }

    fn register_overflow_pool_fn(
        &mut self,
        peeled: &PeeledVals,
        module: &Module,
        f: FuncId,
        call_wl: &mut Worklist<u32>,
    ) {
        self.ensure_target_fn(peeled, module, f);
        if self.overflow_pool_fns.insert(f)
            && !self.overflow_pool_has_cls_return
            && self
                .fn_ret
                .get(&f)
                .is_some_and(|st| !st.sites.is_empty() || st.saturated)
        {
            self.overflow_pool_has_cls_return = true;
            call_wl.extend(self.overflow_watched_calls.iter().copied());
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "incrementally attaches dynamic DefineClass constructors to watched `new` call nodes"
    )]
    fn update_new_callee(
        &mut self,
        peeled: &PeeledVals,
        module: &Module,
        v: ValueId,
        val_cls: &HashMap<ValueId, Vec<InstId>>,
        saturated_val_cls: &HashSet<ValueId>,
        is_unk: &dyn Fn(ValueId) -> bool,
        call_wl: &mut Worklist<u32>,
    ) {
        let Some(cidxs) = self.new_callee_to_calls.get(&v).cloned() else {
            return;
        };
        let pv = peeled.get(v);
        let sat = saturated_val_cls.contains(&v) || saturated_val_cls.contains(&pv);
        let unk = peeled.is_nullish(module, v) || peeled.is_nullish(module, pv) || is_unk(v);
        let mut ctors: Vec<FuncId> = Vec::new();
        let mut non_custom_or_non_sync = false;
        if let Some(cs_list) = val_cls.get(&v).or_else(|| val_cls.get(&pv)) {
            for &cs in cs_list {
                if let Some(Op::DefineClass(cls) | Op::DefineSendableClass(cls)) =
                    module.inst(cs).map(|i| &i.op)
                {
                    let cidx = cls.ctor.index();
                    if cidx < self.num_funcs
                        && self.ctor_may_ret_non_self.contains(cidx)
                        && self.can_ret_cls_cand.contains(cidx)
                    {
                        if !ctors.contains(&cls.ctor) {
                            ctors.push(cls.ctor);
                        }
                    } else {
                        non_custom_or_non_sync = true;
                    }
                }
            }
        }
        for &f in &ctors {
            self.ensure_target_fn(peeled, module, f);
        }
        if sat && !self.all_custom_ctors_in_overflow_pool {
            self.all_custom_ctors_in_overflow_pool = true;
            let all_custom = std::mem::take(&mut self.custom_ret_cls_ctors);
            for f in all_custom {
                self.register_overflow_pool_fn(peeled, module, f, call_wl);
            }
        }
        let mut newly_overflowed: Vec<FuncId> = Vec::new();
        for cidx in cidxs {
            let Some(node) = self.call_nodes.get_mut(cidx as usize) else {
                continue;
            };
            let mut ch = false;
            for &f in &ctors {
                if !node.callees.contains(&f) {
                    if node.callees.len() < MAX_CALLABLE_TARGETS {
                        node.callees.push(f);
                        self.calls_of_fn.entry(f).or_default().push(cidx);
                        ch = true;
                    } else {
                        if !newly_overflowed.contains(&f) {
                            newly_overflowed.push(f);
                        }
                        if !node.watches_overflow_pool {
                            node.watches_overflow_pool = true;
                            self.overflow_watched_calls.push(cidx);
                            ch = true;
                        }
                        if !node.callee_uncertain {
                            node.callee_uncertain = true;
                            ch = true;
                        }
                    }
                }
            }
            if sat && self.has_custom_ret_cls_ctors && !node.watches_overflow_pool {
                node.watches_overflow_pool = true;
                self.overflow_watched_calls.push(cidx);
                ch = true;
            }
            if (unk || non_custom_or_non_sync || sat) && !node.callee_uncertain {
                node.callee_uncertain = true;
                ch = true;
            }
            if ch {
                call_wl.push(cidx);
            }
        }
        for f in newly_overflowed {
            self.register_overflow_pool_fn(peeled, module, f, call_wl);
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "event-driven return-value notification across val_cls, saturation, and uncertainty"
    )]
    pub(crate) fn on_val_changed(
        &mut self,
        peeled: &PeeledVals,
        module: &Module,
        v: ValueId,
        val_cls: &HashMap<ValueId, Vec<InstId>>,
        saturated_val_cls: &HashSet<ValueId>,
        is_unk: &dyn Fn(ValueId) -> bool,
        call_wl: &mut Worklist<u32>,
    ) {
        if self.new_callee_to_calls.contains_key(&v) {
            self.update_new_callee(
                peeled,
                module,
                v,
                val_cls,
                saturated_val_cls,
                is_unk,
                call_wl,
            );
            self.drain_init_return_vals(
                peeled,
                module,
                val_cls,
                saturated_val_cls,
                is_unk,
                call_wl,
            );
        }
        self.notify_return_val(
            peeled,
            module,
            v,
            val_cls,
            saturated_val_cls,
            is_unk,
            call_wl,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "borrows val_to_return_fns and calls_of_fn immutably while updating fn_ret in O(1) allocs"
    )]
    fn notify_return_val(
        &mut self,
        peeled: &PeeledVals,
        module: &Module,
        v: ValueId,
        val_cls: &HashMap<ValueId, Vec<InstId>>,
        saturated_val_cls: &HashSet<ValueId>,
        is_unk: &dyn Fn(ValueId) -> bool,
        call_wl: &mut Worklist<u32>,
    ) {
        let Self {
            ref val_to_return_fns,
            ref calls_of_fn,
            ref mut fn_ret,
            ref overflow_pool_fns,
            ref overflow_watched_calls,
            ref mut overflow_pool_has_cls_return,
            ..
        } = *self;
        let Some(fids) = val_to_return_fns.get(&v) else {
            return;
        };
        let pv = peeled.get(v);
        let sat = saturated_val_cls.contains(&v) || saturated_val_cls.contains(&pv);
        let cs_opt = val_cls.get(&v).or_else(|| val_cls.get(&pv));
        let unk = peeled.is_nullish(module, v) || peeled.is_nullish(module, pv) || is_unk(v);
        for &fid in fids {
            let st = fn_ret.entry(fid).or_default();
            let mut cls_ch = false;
            let mut sat_ch = false;
            if let Some(cs) = cs_opt {
                for &s in cs {
                    if st.sites.contains(&s) {
                        continue;
                    }
                    if st.sites.len() < MAX_RETURN_CLS_SITES {
                        st.sites.push(s);
                        cls_ch = true;
                    } else if !st.saturated {
                        st.saturated = true;
                        sat_ch = true;
                    }
                }
            }
            if sat && !st.saturated {
                st.saturated = true;
                sat_ch = true;
            }
            let unk_ch = unk && !st.may_unknown;
            if unk_ch {
                st.may_unknown = true;
            }
            if (cls_ch || sat_ch || unk_ch)
                && let Some(calls) = calls_of_fn.get(&fid)
            {
                call_wl.extend(calls.iter().copied());
            }
            if (cls_ch || sat_ch)
                && !*overflow_pool_has_cls_return
                && (!st.sites.is_empty() || st.saturated)
                && overflow_pool_fns.contains(&fid)
            {
                *overflow_pool_has_cls_return = true;
                call_wl.extend(overflow_watched_calls.iter().copied());
            }
        }
    }

    pub(crate) fn eval_call(
        &self,
        call_idx: u32,
        class_seeds: &HashSet<ValueId>,
        val_cls: &mut HashMap<ValueId, Vec<InstId>>,
        saturated_val_cls: &mut HashSet<ValueId>,
        may_unknown_cls: &mut HashSet<ValueId>,
    ) -> Option<ValueId> {
        let node = self.call_nodes.get(call_idx as usize)?;
        let r = node.call_res;
        let mut acc: Vec<InstId> = Vec::new();
        let mut acc_sat = node.callee_saturated
            || (node.watches_overflow_pool && self.overflow_pool_has_cls_return);
        let mut acc_unk = node.callee_uncertain;
        for &f in &node.callees {
            if let Some(st) = self.fn_ret.get(&f) {
                acc_sat |= st.saturated;
                acc_unk |= st.may_unknown;
                for &c in &st.sites {
                    if acc.contains(&c) {
                        continue;
                    }
                    if acc.len() < MAX_RETURN_CLS_SITES {
                        acc.push(c);
                    } else {
                        acc_sat = true;
                    }
                }
            }
        }
        if acc.is_empty() && !acc_sat {
            return None;
        }
        let dst = val_cls.entry(r).or_default();
        let mut r_sat = saturated_val_cls.contains(&r);
        let mut ch = false;
        for c in acc {
            if dst.contains(&c) {
                continue;
            }
            if dst.len() < MAX_RETURN_CLS_SITES {
                dst.push(c);
                ch = true;
            } else if !r_sat {
                r_sat = true;
                saturated_val_cls.insert(r);
                ch = true;
            }
        }
        if acc_sat && !r_sat {
            saturated_val_cls.insert(r);
            ch = true;
        }
        if !class_seeds.contains(&r) && acc_unk {
            ch |= may_unknown_cls.insert(r);
        }
        ch.then_some(r)
    }
}

pub(crate) struct EscapedClsInputs<'a> {
    pub(crate) peeled: &'a PeeledVals,
    pub(crate) module: &'a Module,
    pub(crate) links: &'a ModuleLinkTable,
    pub(crate) lex_env: &'a StaticLexEnvIndex,
    pub(crate) ns_carriers: &'a NamespaceCarrierIndex,
    pub(crate) callable_carriers: &'a CallableCarrierIndex,
    pub(crate) val_cls: &'a HashMap<ValueId, Vec<InstId>>,
    pub(crate) saturated_val_cls: &'a HashSet<ValueId>,
    pub(crate) proto_may_cls: &'a DetHashMap<ValueId, ProtoMayFact>,
    pub(crate) safe_1arg_class_calls: &'a HashSet<InstId>,
    pub(crate) clean_tslib_2arg_calls: &'a BTreeMap<InstId, ValueId>,
    pub(crate) v2_bookkeeping_calls: &'a HashSet<InstId>,
    pub(crate) v2_store_connects: &'a BTreeMap<InstId, super::arkui_v2::V2StoreConnectSpec>,
    pub(crate) skip_func: Option<FuncId>,
    pub(crate) skip_harness: bool,
}

#[must_use]
pub(crate) fn compute_escaped_cls_sites(inp: &EscapedClsInputs<'_>) -> EscapedClasses {
    let module = inp.module;
    let peeled = inp.peeled;
    let mut out = EscapedClasses::default();
    if inp.val_cls.is_empty() && inp.saturated_val_cls.is_empty() && inp.proto_may_cls.is_empty() {
        return out;
    }

    let mut obs_creation_written = false;
    let mut raw_obj_written = false;
    let mut mark_written_sym = |sym: Sym| {
        if let Some(s) = module.sym.resolve(sym) {
            if matches!(s, "observeComponentCreation" | "observeComponentCreation2") {
                obs_creation_written = true;
            }
            if matches!(
                s,
                "GetRawObject" | "makeObserved" | "getTarget" | "makeV1Observed"
            ) {
                raw_obj_written = true;
            }
        }
    };

    for (fi, fd) in module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        if Some(fid) == inp.skip_func
            || (inp.skip_harness && fd.role == FuncRole::SyntheticHarness)
            || fd.blocks.is_empty()
        {
            continue;
        }
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::DefineClass(_) | Op::DefineSendableClass(_) => {
                        inst.op.for_each_class_member(module, |m| {
                            if let ConstPropKey::Sym(sym) =
                                resolve_class_member_key(module, m.key, m.key_sym)
                            {
                                mark_written_sym(sym);
                            }
                        });
                    }
                    Op::StoreProp { name, .. }
                    | Op::StoreOwnPropName { name, .. }
                    | Op::DefineMethod { name, .. } => mark_written_sym(*name),
                    Op::StorePropDyn { key, .. }
                    | Op::StoreOwnPropDyn { key, .. }
                    | Op::DefineGetterSetterByValue { key, .. } => {
                        if let Some(ks) = const_string_sym(module, peeled.mov(*key)) {
                            mark_written_sym(ks);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    for (fi, fd) in module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        if Some(fid) == inp.skip_func
            || (inp.skip_harness && fd.role == FuncRole::SyntheticHarness)
            || fd.blocks.is_empty()
        {
            continue;
        }
        let f_cid = inp.links.func_class(fid).unwrap_or(fd.class_id);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                inst.op.for_each_operand(|ov| {
                    let pov = peeled.get(ov);
                    let ov_sat =
                        inp.saturated_val_cls.contains(&ov) || inp.saturated_val_cls.contains(&pov);
                    let cs_opt = inp
                        .val_cls
                        .get(&ov)
                        .or_else(|| inp.val_cls.get(&pov))
                        .filter(|v| !v.is_empty());
                    if cs_opt.is_some() || ov_sat {
                        let safe = is_safe_cls_operand_use(
                            inp,
                            fid,
                            f_cid,
                            iid,
                            inst,
                            ov,
                            obs_creation_written,
                            raw_obj_written,
                        );
                        if !safe {
                            if let Some(cs_list) = cs_opt {
                                for &cs in cs_list {
                                    out.sites.insert(cs);
                                }
                            }
                            if ov_sat {
                                out.all_escaped = true;
                            }
                        }
                    }
                    if let Some(pf) = inp
                        .proto_may_cls
                        .get(&ov)
                        .or_else(|| inp.proto_may_cls.get(&pov))
                        .filter(|f| !f.sites.is_empty() || f.saturated_classes)
                    {
                        let safe = is_safe_proto_operand_use(inp, f_cid, iid, inst, ov);
                        if !safe {
                            for &cs in &pf.sites {
                                out.sites.insert(cs);
                            }
                            if pf.saturated_classes {
                                out.all_escaped = true;
                            }
                        }
                    }
                });
            }
        }
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "checks class-carrier operand safety with enclosing record and pre-indexed write flags"
)]
fn is_safe_cls_operand_use(
    inp: &EscapedClsInputs<'_>,
    fid: FuncId,
    f_cid: ClassId,
    iid: InstId,
    inst: &erek_ir::function::Inst,
    ov: ValueId,
    obs_creation_written: bool,
    raw_obj_written: bool,
) -> bool {
    let module = inp.module;
    match &inst.op {
        Op::Mov { .. }
        | Op::CheckCast { .. }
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
        Op::StoreModuleVar { index, .. } => {
            let sr = ModuleSlotRef {
                class_id: f_cid,
                slot: *index,
            };
            inp.links.has_multi_record_esm()
                && !inp.links.is_module_slot_dynamically_imported(sr)
                && !inp.ns_carriers.is_open_exported_slot(sr)
        }
        Op::PutLexVar { kind, .. } => {
            *kind != LexEnvKind::Patch && !inp.lex_env.env_ids_at(iid).is_empty()
        }
        Op::Return { value: Some(rv) } if *rv == ov => {
            !inp.callable_carriers.all_funcs_escaped
                && !inp.callable_carriers.escaped_funcs.contains(&fid)
        }
        Op::LoadProp { object, name } if *object == ov => {
            module.sym.resolve(*name) != Some("__proto__")
        }
        Op::LoadPropDyn { object, key } if *object == ov => {
            const_string_sym(module, inp.peeled.mov(*key)).and_then(|s| module.sym.resolve(s))
                == Some("prototype")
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
            !matches!(module.sym.resolve(*name), Some("prototype" | "__proto__"))
        }
        Op::DefineMethod {
            object,
            name,
            func: mval,
            ..
        } if *object == ov && *mval != ov => {
            !matches!(module.sym.resolve(*name), Some("prototype" | "__proto__"))
        }
        Op::DefineGetterSetterByValue {
            obj,
            key,
            getter,
            setter,
            ..
        } => *obj == ov && *key != ov && *getter != ov && *setter != ov,
        Op::DefineClass(sub) | Op::DefineSendableClass(sub) if sub.heritage == Some(ov) => true,
        Op::Call {
            callee,
            this,
            args,
            kind: CallKind::New,
        } => *callee == ov && this.is_none_or(|t| t != ov) && !args.contains(&ov),
        Op::Call {
            callee,
            this,
            args,
            kind: CallKind::Direct | CallKind::Dynamic,
        } => {
            if *callee == ov || *this == Some(ov) {
                return false;
            }
            if inp.safe_1arg_class_calls.contains(&iid) {
                return args.as_slice() == [ov];
            }
            if inp.clean_tslib_2arg_calls.get(&iid) == Some(&ov) {
                return args.first() != Some(&ov);
            }
            if inp.v2_bookkeeping_calls.contains(&iid) {
                return true;
            }
            if inp.v2_store_connects.contains_key(&iid) {
                return args.first() == Some(&ov) && args[1..].iter().all(|&a| a != ov);
            }
            let pcal = inp.peeled.mov(*callee);
            let Some(ValueDef::Inst(liid)) = module.value(pcal).map(|v| v.def) else {
                return false;
            };
            let Some(Op::LoadProp { name, .. }) = module.inst(liid).map(|i| &i.op) else {
                return false;
            };
            let Some(mname) = module.sym.resolve(*name) else {
                return false;
            };
            if !obs_creation_written
                && matches!(
                    mname,
                    "observeComponentCreation" | "observeComponentCreation2"
                )
                && args.len() == 2
                && args[0] != ov
                && args[1] == ov
            {
                return true;
            }
            !raw_obj_written
                && matches!(
                    mname,
                    "GetRawObject" | "makeObserved" | "getTarget" | "makeV1Observed"
                )
                && args.as_slice() == [ov]
        }
        _ => false,
    }
}

fn is_safe_proto_operand_use(
    inp: &EscapedClsInputs<'_>,
    f_cid: ClassId,
    iid: InstId,
    inst: &erek_ir::function::Inst,
    ov: ValueId,
) -> bool {
    let module = inp.module;
    match &inst.op {
        Op::Mov { .. }
        | Op::CheckCast { .. }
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
        Op::StoreModuleVar { index, .. } => {
            let sr = ModuleSlotRef {
                class_id: f_cid,
                slot: *index,
            };
            inp.links.has_multi_record_esm()
                && !inp.links.is_module_slot_dynamically_imported(sr)
                && !inp.ns_carriers.is_open_exported_slot(sr)
        }
        Op::PutLexVar { kind, .. } => {
            *kind != LexEnvKind::Patch && !inp.lex_env.env_ids_at(iid).is_empty()
        }
        Op::LoadProp { object, name } if *object == ov => {
            !matches!(module.sym.resolve(*name), Some("__proto__" | "constructor"))
        }
        Op::StoreProp { object, value, .. }
        | Op::StoreOwnPropName { object, value, .. }
        | Op::DefineMethod {
            object,
            func: value,
            ..
        } => *object == ov && *value != ov,
        Op::StorePropDyn {
            object, key, value, ..
        }
        | Op::StoreOwnPropDyn {
            object, key, value, ..
        } => *object == ov && *key != ov && *value != ov,
        Op::StorePropIdx { object, value, .. } | Op::StoreOwnPropIdx { object, value, .. } => {
            *object == ov && *value != ov
        }
        Op::StoreElem { arr, idx, val, .. } => *arr == ov && *idx != ov && *val != ov,
        Op::CopyDataProps { dst, src } => *dst == ov && *src != ov,
        Op::SetObjectWithProto { obj, proto } => *obj == ov && *proto != ov,
        Op::DefineGetterSetterByValue {
            obj,
            key,
            getter,
            setter,
            ..
        } => *obj == ov && *key != ov && *getter != ov && *setter != ov,
        Op::DeleteProp { object, key } => *object == ov && *key != ov,
        Op::Call { callee, this, .. } if inp.v2_bookkeeping_calls.contains(&iid) => {
            *callee != ov && *this != Some(ov)
        }
        _ => false,
    }
}

pub(super) fn record_view_inst_owner(
    map: &mut HashMap<FuncId, Vec<InstId>>,
    saturated: &mut HashSet<FuncId>,
    fn_id: FuncId,
    cls_site: InstId,
) {
    if saturated.contains(&fn_id) {
        return;
    }
    let list = map.entry(fn_id).or_default();
    if list.contains(&cls_site) {
        return;
    }
    if list.len() < MAX_VIEW_FUNC_OWNERS {
        list.push(cls_site);
    } else {
        saturated.insert(fn_id);
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct AccessorHalfSeq {
    pub(super) getter: u32,
    pub(super) setter: u32,
}

#[inline]
pub(super) fn record_data_invalidation_seq(
    half_map: &mut DetHashMap<(InstId, Sym), AccessorHalfSeq>,
    data_map: &mut DetHashMap<(InstId, Sym), u32>,
    key: (InstId, Sym),
    seq: u32,
) {
    let half = half_map.entry(key).or_default();
    half.getter = half.getter.max(seq);
    half.setter = half.setter.max(seq);
    data_map
        .entry(key)
        .and_modify(|cur| *cur = (*cur).max(seq))
        .or_insert(seq);
}

#[inline]
pub(super) fn record_accessor_half_invalidation_seq(
    half_map: &mut DetHashMap<(InstId, Sym), AccessorHalfSeq>,
    key: (InstId, Sym),
    seq: u32,
    inv_getter: bool,
    inv_setter: bool,
) {
    if !inv_getter && !inv_setter {
        return;
    }
    let half = half_map.entry(key).or_default();
    if inv_getter {
        half.getter = half.getter.max(seq);
    }
    if inv_setter {
        half.setter = half.setter.max(seq);
    }
}

pub(super) struct CollectedAccessors {
    pub(super) proto_to_cls: HashMap<ValueId, InstId>,
    pub(super) proto_may_cls: DetHashMap<ValueId, ProtoMayFact>,
    pub(super) class_accessors: Vec<AttachedClassAccessor>,
    pub(super) class_accessor_funcs: HashSet<(InstId, FuncId)>,
    pub(super) attach_birth_seq: DetHashMap<InstId, u32>,
    pub(super) sealed_accessor_attach_insts: HashSet<InstId>,
    pub(super) definite_accessor_attach_insts: HashSet<InstId>,
    pub(super) own_non_bridge_inst_members: HashSet<(InstId, Sym)>,
    pub(super) may_own_non_bridge_inst_members: HashSet<(InstId, Sym)>,
    pub(super) global_own_non_bridge_inst_member_syms: HashSet<Sym>,
    pub(super) opaque_inst_member_classes: HashSet<InstId>,
    pub(super) global_opaque_inst_members: bool,
    pub(super) escaped_proto: EscapedProtoMutations,
    pub(super) named_invalidated_seq_by_cls: DetHashMap<(InstId, Sym), AccessorHalfSeq>,
    pub(super) data_invalidated_seq_by_cls: DetHashMap<(InstId, Sym), u32>,
    pub(super) unsealed_named_by_cls: HashSet<(InstId, bool, Sym)>,
    pub(super) unsealed_all_named: [HashSet<Sym>; 2],
    pub(super) unsealed_dyn_by_cls: HashSet<(InstId, bool)>,
    pub(super) unsealed_all_dyn: [bool; 2],
    pub(super) unseal_attach_classes: HashSet<InstId>,
    pub(super) unseal_escaped_attach: bool,
    pub(super) view_related_funcs: HashSet<FuncId>,
    pub(super) view_inst_func_owners: HashMap<FuncId, Vec<InstId>>,
    pub(super) saturated_view_inst_funcs: HashSet<FuncId>,
    pub(super) non_view_owned_funcs: HashSet<FuncId>,
    pub(super) non_self_return_class_sites: HashSet<InstId>,
    pub(super) view_lifecycle_methods: HashMap<InstId, Vec<ViewLifecycleEntry>>,
}

impl CollectedAccessors {
    pub(super) fn apply_accessor_invalidations(&mut self, escaped_cls: &EscapedClasses) {
        if self.named_invalidated_seq_by_cls.is_empty()
            && self.data_invalidated_seq_by_cls.is_empty()
            && self.unsealed_named_by_cls.is_empty()
            && self.unsealed_all_named[0].is_empty()
            && self.unsealed_all_named[1].is_empty()
            && self.unsealed_dyn_by_cls.is_empty()
            && self.unsealed_all_dyn == [false, false]
            && self.unseal_attach_classes.is_empty()
            && !self.unseal_escaped_attach
        {
            return;
        }
        let inv_cls_named = &self.named_invalidated_seq_by_cls;
        let data_inv_cls_named = &self.data_invalidated_seq_by_cls;
        let birth_seqs = &self.attach_birth_seq;
        let definite_attaches = &self.definite_accessor_attach_insts;
        let unsealed_named = &self.unsealed_named_by_cls;
        let unsealed_all_named = &self.unsealed_all_named;
        let unsealed_dyn = &self.unsealed_dyn_by_cls;
        let unsealed_all_dyn = self.unsealed_all_dyn;
        let unseal_cls = &self.unseal_attach_classes;
        let unseal_esc = self.unseal_escaped_attach;
        let sealed = &mut self.sealed_accessor_attach_insts;
        self.class_accessors.retain_mut(|a| {
            let is_definite_entry = a.is_static
                || a.attach_inst
                    .is_none_or(|att| definite_attaches.contains(&att));
            let birth_seq = match a.attach_inst {
                None => 0,
                Some(att) => birth_seqs.get(&att).copied().unwrap_or(u32::MAX - 1),
            };
            let had_any_half = a.getter.is_some() || a.setter.is_some();
            let data_inv_seq = if !a.is_static && is_definite_entry {
                let half = inv_cls_named
                    .get(&(a.class_site, a.prop))
                    .copied()
                    .unwrap_or_default();
                if birth_seq < half.getter {
                    a.getter = None;
                }
                if birth_seq < half.setter {
                    a.setter = None;
                }
                data_inv_cls_named
                    .get(&(a.class_site, a.prop))
                    .copied()
                    .unwrap_or(0)
            } else {
                0
            };
            let remove = if !is_definite_entry {
                false
            } else if had_any_half {
                (a.getter.is_none() && a.setter.is_none()) || birth_seq < data_inv_seq
            } else {
                let max_inv = if !a.is_static {
                    let half = inv_cls_named
                        .get(&(a.class_site, a.prop))
                        .copied()
                        .unwrap_or_default();
                    data_inv_seq.max(half.getter).max(half.setter)
                } else {
                    0
                };
                birth_seq < max_inv
            };
            if let Some(att_iid) = a.attach_inst {
                let st_idx = usize::from(a.is_static);
                if !is_definite_entry
                    || remove
                    || birth_seq < data_inv_seq
                    || unsealed_all_dyn[st_idx]
                    || unsealed_dyn.contains(&(a.class_site, a.is_static))
                    || unsealed_all_named[st_idx].contains(&a.prop)
                    || unsealed_named.contains(&(a.class_site, a.is_static, a.prop))
                    || unseal_cls.contains(&a.class_site)
                    || (unseal_esc && escaped_cls.contains(a.class_site))
                {
                    sealed.remove(&att_iid);
                }
            }
            !remove
        });
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "collects inline/prototype accessors and member overrides from pre-indexed prototype and escape sets"
)]
pub(super) fn collect_prototypes_and_accessors(
    peeled: &PeeledVals,
    module: &Module,
    proto_maps: ProtoMaps,
    escaped_cls: &EscapedClasses,
    class_sites_ordered: &[(InstId, FuncId, FuncId, Option<ValueId>)],
    view_class_sites: &HashSet<InstId>,
    _class_super_site: &HashMap<InstId, InstId>,
    val_cls: &HashMap<ValueId, Vec<InstId>>,
    saturated_val_cls: &HashSet<ValueId>,
    may_unknown_cls: &HashSet<ValueId>,
    v2_decorator_bookkeeping_calls: &HashSet<InstId>,
    v2_define_property_accessors: &[AttachedClassAccessor],
    v2_define_property_inst_data_props: &[super::arkui_v2::DefinePropInstOverride],
    v2_define_property_static_overrides: &[(InstId, Sym)],
    v2_object_builtin_unmutated: bool,
    v2_object_proto_clean: bool,
    v2_objs_with_own_accessors: &DetHashSet<ValueId>,
) -> CollectedAccessors {
    let is_cls_uncertain = |v: ValueId, pv: ValueId| -> bool {
        saturated_val_cls.contains(&v)
            || saturated_val_cls.contains(&pv)
            || may_unknown_cls.contains(&v)
            || may_unknown_cls.contains(&pv)
    };
    let ProtoMaps {
        exact: proto_to_cls,
        may: proto_may_cls,
    } = proto_maps;

    let mut class_accessors: Vec<AttachedClassAccessor> = Vec::new();
    let mut class_accessor_funcs: HashSet<(InstId, FuncId)> = HashSet::new();
    let sealed_accessor_attach_insts: HashSet<InstId> = HashSet::new();
    let mut definite_accessor_attach_insts: HashSet<InstId> = HashSet::new();
    let mut own_non_bridge_inst_members: HashSet<(InstId, Sym)> = HashSet::new();
    let mut may_own_non_bridge_inst_members: HashSet<(InstId, Sym)> = HashSet::new();
    let mut global_own_non_bridge_inst_member_syms: HashSet<Sym> = HashSet::new();
    let mut opaque_inst_member_classes: HashSet<InstId> = HashSet::new();
    let mut global_opaque_inst_members = false;
    let mut escaped_proto = EscapedProtoMutations::default();
    let mut named_invalidated_seq_by_cls: DetHashMap<(InstId, Sym), AccessorHalfSeq> =
        DetHashMap::default();
    let mut data_invalidated_seq_by_cls: DetHashMap<(InstId, Sym), u32> = DetHashMap::default();
    let mut unsealed_named_by_cls: HashSet<(InstId, bool, Sym)> = HashSet::new();
    let mut unsealed_all_named: [HashSet<Sym>; 2] = [HashSet::new(), HashSet::new()];
    let mut unsealed_dyn_by_cls: HashSet<(InstId, bool)> = HashSet::new();
    let mut unsealed_all_dyn = [false; 2];
    let unseal_attach_classes: HashSet<InstId> = HashSet::new();
    let mut unseal_escaped_attach = false;
    let mut view_related_funcs: HashSet<FuncId> = HashSet::new();
    let mut view_inst_func_owners: HashMap<FuncId, Vec<InstId>> = HashMap::new();
    let mut saturated_view_inst_funcs: HashSet<FuncId> = HashSet::new();
    let mut view_lifecycle_methods: HashMap<InstId, Vec<ViewLifecycleEntry>> = HashMap::new();
    let record_view_lifecycle = |map: &mut HashMap<InstId, Vec<ViewLifecycleEntry>>,
                                 cls_site: InstId,
                                 sym: Sym,
                                 mfid: FuncId| {
        if let Some(takes_params) = module
            .sym
            .resolve(sym)
            .and_then(classify_view_lifecycle_method_name)
        {
            let list = map.entry(cls_site).or_default();
            if !list.iter().any(|e| e.prop == sym && e.func == mfid) {
                list.push(ViewLifecycleEntry {
                    prop: sym,
                    func: mfid,
                    takes_params_obj: takes_params,
                });
            }
        }
    };

    // Accessors and own methods declared inside `DefineClass` / `DefineSendableClass` member arrays.
    for &(cls_site, _enc_fid, ctor, _heritage) in class_sites_ordered {
        let is_view_cls = view_class_sites.contains(&cls_site);
        if is_view_cls {
            view_related_funcs.insert(ctor);
            record_view_inst_owner(
                &mut view_inst_func_owners,
                &mut saturated_view_inst_funcs,
                ctor,
                cls_site,
            );
        }
        let Some(cls_inst) = module.inst(cls_site) else {
            continue;
        };
        if !matches!(cls_inst.op, Op::DefineClass(_) | Op::DefineSendableClass(_)) {
            continue;
        }
        let mut inline_getters: BTreeMap<(bool, Sym), FuncId> = BTreeMap::new();
        let mut inline_setters: BTreeMap<(bool, Sym), FuncId> = BTreeMap::new();
        cls_inst.op.for_each_class_member(module, |m| {
            if let ClassMemberValue::Method { func, .. } = m.value {
                if is_view_cls {
                    view_related_funcs.insert(func);
                }
                if is_view_cls && !m.is_static {
                    record_view_inst_owner(
                        &mut view_inst_func_owners,
                        &mut saturated_view_inst_funcs,
                        func,
                        cls_site,
                    );
                }
            }
            let name_sym = match resolve_class_member_key(module, m.key, m.key_sym) {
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
                        if !m.is_static
                            && is_view_cls
                            && let Some(list) = view_lifecycle_methods.get_mut(&cls_site)
                        {
                            list.retain(|e| e.prop != name_sym);
                        }
                    }
                    FunctionKind::Setter => {
                        inline_setters.insert((m.is_static, name_sym), func);
                        if !m.is_static
                            && is_view_cls
                            && let Some(list) = view_lifecycle_methods.get_mut(&cls_site)
                        {
                            list.retain(|e| e.prop != name_sym);
                        }
                    }
                    _ => {
                        inline_getters.remove(&(m.is_static, name_sym));
                        inline_setters.remove(&(m.is_static, name_sym));
                        if !m.is_static {
                            own_non_bridge_inst_members.insert((cls_site, name_sym));
                            if is_view_cls {
                                if let Some(list) = view_lifecycle_methods.get_mut(&cls_site) {
                                    list.retain(|e| e.prop != name_sym);
                                }
                                record_view_lifecycle(
                                    &mut view_lifecycle_methods,
                                    cls_site,
                                    name_sym,
                                    func,
                                );
                            }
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
                        if !m.is_static
                            && is_view_cls
                            && let Some(list) = view_lifecycle_methods.get_mut(&cls_site)
                        {
                            list.retain(|e| e.prop != name_sym);
                        }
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
            let gf = inline_getters.get(&(is_static, prop)).copied();
            let sf = inline_setters.get(&(is_static, prop)).copied();
            for fn_id in [gf, sf].into_iter().flatten() {
                class_accessor_funcs.insert((cls_site, fn_id));
            }
            class_accessors.push(AttachedClassAccessor {
                attach_inst: None,
                class_site: cls_site,
                is_static,
                prop,
                getter: gf,
                setter: sf,
            });
        }
    }

    for &(cs, prop) in v2_define_property_static_overrides {
        unsealed_named_by_cls.insert((cs, true, prop));
    }
    let mut v2_def_prop_by_inst: DetHashMap<InstId, Vec<InstId>> = DetHashMap::default();
    for acc in v2_define_property_accessors {
        for fn_id in [acc.getter, acc.setter].into_iter().flatten() {
            class_accessor_funcs.insert((acc.class_site, fn_id));
        }
        if let Some(att_iid) = acc.attach_inst {
            v2_def_prop_by_inst
                .entry(att_iid)
                .or_default()
                .push(acc.class_site);
        }
    }
    let mut v2_def_prop_data_by_inst: DetHashMap<InstId, Vec<(InstId, Sym, bool)>> =
        DetHashMap::default();
    for ov in v2_define_property_inst_data_props {
        v2_def_prop_data_by_inst
            .entry(ov.call_iid)
            .or_default()
            .push((ov.class_site, ov.prop, ov.is_definite_data));
    }
    for fd in &module.functions {
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                if let Some(Op::DefineGetterSetterByValue {
                    obj,
                    key,
                    getter,
                    setter,
                    ..
                }) = module.inst(iid).map(|i| &i.op)
                {
                    let pobj = peeled.get(*obj);
                    let cls_opt = proto_to_cls
                        .get(obj)
                        .copied()
                        .or_else(|| proto_to_cls.get(&pobj).copied())
                        .or_else(|| {
                            (!is_cls_uncertain(*obj, pobj))
                                .then(|| val_cls.get(obj).or_else(|| val_cls.get(&pobj)))
                                .flatten()
                                .and_then(|cs| match cs.as_slice() {
                                    [c] => Some(*c),
                                    _ => None,
                                })
                        });
                    if let Some(cls_site) = cls_opt
                        && let FieldKey::Named(ksym) =
                            classify_dyn_prop_key(module, peeled.mov(*key))
                        && !matches!(module.sym.resolve(ksym), Some("__proto__" | "constructor"))
                    {
                        for &v in [getter, setter] {
                            if let Some(mfid) = peel_closure_func_with_policy(
                                module,
                                peeled.get(v),
                                CarrierPolicy::CALLABLE_NO_GENERATORS,
                            ) {
                                class_accessor_funcs.insert((cls_site, mfid));
                            }
                        }
                    }
                }
            }
        }
    }

    // Pre-scan prototype method/accessor attachments onto `view_class_sites` (and
    // non-bridge prototype member overrides across all classes), then close
    // `view_related_funcs` over lexically nested closures (`DefineFunc` / `AllocClosure`).
    let mut uninterrupted_same_block_classes: HashSet<InstId> = HashSet::new();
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
                if matches!(inst.op, Op::DefineClass(_) | Op::DefineSendableClass(_)) {
                    uninterrupted_same_block_classes.insert(iid);
                    continue;
                }
                if !v2_decorator_bookkeeping_calls.contains(&iid)
                    && inst_may_interrupt_class_init_dominance(
                        module,
                        peeled,
                        inst,
                        v2_object_builtin_unmutated,
                        v2_object_proto_clean,
                        v2_objs_with_own_accessors,
                    )
                {
                    uninterrupted_same_block_classes.clear();
                }
                if let Some(cls_sites) = v2_def_prop_by_inst.get(&iid) {
                    if v2_decorator_bookkeeping_calls.contains(&iid)
                        && !v2_def_prop_data_by_inst.contains_key(&iid)
                        && cls_sites
                            .iter()
                            .all(|cs| uninterrupted_same_block_classes.contains(cs))
                    {
                        definite_accessor_attach_insts.insert(iid);
                    }
                    if let Some(entries) = v2_def_prop_data_by_inst.get(&iid) {
                        for &(cs, prop, _) in entries {
                            may_own_non_bridge_inst_members.insert((cs, prop));
                            unsealed_named_by_cls.insert((cs, false, prop));
                        }
                    }
                    continue;
                }
                if let Some(entries) = v2_def_prop_data_by_inst.get(&iid) {
                    for &(cs, prop, is_definite_data) in entries {
                        if is_definite_data && uninterrupted_same_block_classes.contains(&cs) {
                            own_non_bridge_inst_members.insert((cs, prop));
                            record_data_invalidation_seq(
                                &mut named_invalidated_seq_by_cls,
                                &mut data_invalidated_seq_by_cls,
                                (cs, prop),
                                1,
                            );
                        } else {
                            may_own_non_bridge_inst_members.insert((cs, prop));
                        }
                        unsealed_named_by_cls.insert((cs, false, prop));
                    }
                    continue;
                }
                match &inst.op {
                    Op::DefineMethod {
                        object,
                        name,
                        func: mval,
                        ..
                    }
                    | Op::StoreProp {
                        object,
                        name,
                        value: mval,
                    }
                    | Op::StoreOwnPropName {
                        object,
                        name,
                        value: mval,
                        ..
                    } => {
                        let is_own_def = matches!(
                            inst.op,
                            Op::DefineMethod { .. } | Op::StoreOwnPropName { .. }
                        );
                        let pobj = peeled.get(*object);
                        let exact_cls = proto_to_cls
                            .get(object)
                            .or_else(|| proto_to_cls.get(&pobj))
                            .copied();
                        let peeled_mfid = peel_closure_func_with_policy(
                            module,
                            peeled.get(*mval),
                            CarrierPolicy::CALLABLE_NO_GENERATORS,
                        );
                        let is_accessor_closure_def = matches!(inst.op, Op::DefineMethod { .. })
                            && exact_cls.is_some_and(|cls_site| {
                                peeled_mfid.is_some_and(|mfid| {
                                    class_accessor_funcs.contains(&(cls_site, mfid))
                                })
                            });
                        if let Some(cls_site) = exact_cls {
                            if is_accessor_closure_def {
                                if view_class_sites.contains(&cls_site)
                                    && let Some(mfid) = peeled_mfid
                                {
                                    view_related_funcs.insert(mfid);
                                    record_view_inst_owner(
                                        &mut view_inst_func_owners,
                                        &mut saturated_view_inst_funcs,
                                        mfid,
                                        cls_site,
                                    );
                                }
                                continue;
                            }
                            let is_dominating_own_def =
                                is_own_def && uninterrupted_same_block_classes.contains(&cls_site);
                            if is_dominating_own_def {
                                own_non_bridge_inst_members.insert((cls_site, *name));
                                record_data_invalidation_seq(
                                    &mut named_invalidated_seq_by_cls,
                                    &mut data_invalidated_seq_by_cls,
                                    (cls_site, *name),
                                    1,
                                );
                            } else {
                                may_own_non_bridge_inst_members.insert((cls_site, *name));
                            }
                            unsealed_named_by_cls.insert((cls_site, false, *name));
                            if view_class_sites.contains(&cls_site)
                                && let Some(mfid) = peeled_mfid
                            {
                                view_related_funcs.insert(mfid);
                                record_view_inst_owner(
                                    &mut view_inst_func_owners,
                                    &mut saturated_view_inst_funcs,
                                    mfid,
                                    cls_site,
                                );
                                if !matches!(
                                    module.func(mfid).map(|f| f.kind),
                                    Some(FunctionKind::Getter | FunctionKind::Setter)
                                ) {
                                    record_view_lifecycle(
                                        &mut view_lifecycle_methods,
                                        cls_site,
                                        *name,
                                        mfid,
                                    );
                                }
                            }
                        } else {
                            if let Some(cs_list) =
                                val_cls.get(object).or_else(|| val_cls.get(&pobj))
                            {
                                for &cs in cs_list {
                                    unsealed_named_by_cls.insert((cs, true, *name));
                                }
                                if !is_cls_uncertain(*object, pobj)
                                    && let [cls_site] = cs_list.as_slice()
                                    && view_class_sites.contains(cls_site)
                                    && let Some(mfid) = peeled_mfid
                                {
                                    view_related_funcs.insert(mfid);
                                }
                            }
                            if saturated_val_cls.contains(object)
                                || saturated_val_cls.contains(&pobj)
                            {
                                unsealed_all_named[1].insert(*name);
                            }
                            if (may_unknown_cls.contains(object) || may_unknown_cls.contains(&pobj))
                                && !is_confirmed_non_class_ctor(peeled, module, *object)
                            {
                                unseal_escaped_attach = true;
                            }
                        }
                        if let Some(pf) = proto_may_cls
                            .get(object)
                            .or_else(|| proto_may_cls.get(&pobj))
                        {
                            let is_dunder_proto = module.sym.resolve(*name) == Some("__proto__");
                            for &cs in &pf.sites {
                                let is_dom_exact = is_own_def
                                    && exact_cls == Some(cs)
                                    && uninterrupted_same_block_classes.contains(&cs);
                                if !is_dom_exact {
                                    may_own_non_bridge_inst_members.insert((cs, *name));
                                }
                                unsealed_named_by_cls.insert((cs, false, *name));
                                if is_dunder_proto {
                                    opaque_inst_member_classes.insert(cs);
                                    unsealed_dyn_by_cls.insert((cs, false));
                                }
                            }
                            if pf.may_escaped_or_unknown {
                                if escaped_cls.all_escaped {
                                    global_own_non_bridge_inst_member_syms.insert(*name);
                                    if is_dunder_proto {
                                        global_opaque_inst_members = true;
                                    }
                                } else if !escaped_cls.is_empty() {
                                    escaped_proto.syms.insert(*name);
                                    if is_dunder_proto {
                                        escaped_proto.opaque = true;
                                    }
                                }
                                if !pf.sites.is_empty() {
                                    global_own_non_bridge_inst_member_syms.insert(*name);
                                    if is_dunder_proto {
                                        global_opaque_inst_members = true;
                                    }
                                    unseal_escaped_attach = true;
                                } else if is_dunder_proto {
                                    unseal_escaped_attach = true;
                                }
                            }
                            if pf.saturated_classes {
                                global_own_non_bridge_inst_member_syms.insert(*name);
                                unsealed_all_named[0].insert(*name);
                                if is_dunder_proto {
                                    global_opaque_inst_members = true;
                                    unsealed_all_dyn[0] = true;
                                }
                            }
                        }
                        let prop_s = module.sym.resolve(*name);
                        if matches!(prop_s, Some("prototype" | "__proto__")) {
                            let sat = saturated_val_cls.contains(object)
                                || saturated_val_cls.contains(&pobj);
                            let unk =
                                may_unknown_cls.contains(object) || may_unknown_cls.contains(&pobj);
                            if let Some(cs_list) = val_cls
                                .get(object)
                                .or_else(|| val_cls.get(&pobj))
                                .filter(|v| !v.is_empty())
                            {
                                for &cs in cs_list {
                                    opaque_inst_member_classes.insert(cs);
                                    unsealed_dyn_by_cls.insert((cs, false));
                                }
                                if sat {
                                    global_opaque_inst_members = true;
                                    unsealed_all_dyn[0] = true;
                                } else if unk {
                                    global_opaque_inst_members = true;
                                    if !escaped_cls.is_empty() {
                                        escaped_proto.opaque = true;
                                    }
                                    unseal_escaped_attach = true;
                                }
                            } else if sat {
                                global_opaque_inst_members = true;
                                unsealed_all_dyn[0] = true;
                            } else if prop_s == Some("prototype")
                                && !is_confirmed_non_class_ctor(peeled, module, *object)
                            {
                                if escaped_cls.all_escaped {
                                    global_opaque_inst_members = true;
                                } else if !escaped_cls.is_empty() {
                                    escaped_proto.opaque = true;
                                }
                                unseal_escaped_attach = true;
                            }
                        }
                    }
                    Op::StorePropDyn { object, key, .. }
                    | Op::StoreOwnPropDyn { object, key, .. } => {
                        let pobj = peeled.get(*object);
                        let named_key_opt = match classify_dyn_prop_key(module, peeled.mov(*key)) {
                            FieldKey::Named(ksym) => Some(ksym),
                            _ => None,
                        };
                        if let Some(pf) = proto_may_cls
                            .get(object)
                            .or_else(|| proto_may_cls.get(&pobj))
                        {
                            if let Some(ksym) = named_key_opt {
                                let is_dunder_proto = module.sym.resolve(ksym) == Some("__proto__");
                                for &cs in &pf.sites {
                                    may_own_non_bridge_inst_members.insert((cs, ksym));
                                    unsealed_named_by_cls.insert((cs, false, ksym));
                                    if is_dunder_proto {
                                        opaque_inst_member_classes.insert(cs);
                                        unsealed_dyn_by_cls.insert((cs, false));
                                    }
                                }
                                if pf.may_escaped_or_unknown {
                                    if escaped_cls.all_escaped {
                                        global_own_non_bridge_inst_member_syms.insert(ksym);
                                        if is_dunder_proto {
                                            global_opaque_inst_members = true;
                                        }
                                    } else if !escaped_cls.is_empty() {
                                        escaped_proto.syms.insert(ksym);
                                        if is_dunder_proto {
                                            escaped_proto.opaque = true;
                                        }
                                    }
                                    if !pf.sites.is_empty() {
                                        global_own_non_bridge_inst_member_syms.insert(ksym);
                                        if is_dunder_proto {
                                            global_opaque_inst_members = true;
                                        }
                                        unseal_escaped_attach = true;
                                    } else if is_dunder_proto {
                                        unseal_escaped_attach = true;
                                    }
                                }
                                if pf.saturated_classes {
                                    global_own_non_bridge_inst_member_syms.insert(ksym);
                                    unsealed_all_named[0].insert(ksym);
                                    if is_dunder_proto {
                                        global_opaque_inst_members = true;
                                        unsealed_all_dyn[0] = true;
                                    }
                                }
                            } else {
                                for &cs in &pf.sites {
                                    opaque_inst_member_classes.insert(cs);
                                    unsealed_dyn_by_cls.insert((cs, false));
                                }
                                if pf.may_escaped_or_unknown {
                                    if escaped_cls.all_escaped || !pf.sites.is_empty() {
                                        global_opaque_inst_members = true;
                                    }
                                    if !escaped_cls.is_empty() {
                                        escaped_proto.opaque = true;
                                    }
                                    unseal_escaped_attach = true;
                                }
                                if pf.saturated_classes {
                                    global_opaque_inst_members = true;
                                    unsealed_all_dyn[0] = true;
                                }
                            }
                        }
                        if let Some(cs) = val_cls.get(object).or_else(|| val_cls.get(&pobj)) {
                            for &cls_site in cs {
                                match named_key_opt {
                                    Some(ksym) => {
                                        unsealed_named_by_cls.insert((cls_site, true, ksym));
                                    }
                                    None => {
                                        unsealed_dyn_by_cls.insert((cls_site, true));
                                    }
                                }
                            }
                        }
                        if saturated_val_cls.contains(object) || saturated_val_cls.contains(&pobj) {
                            match named_key_opt {
                                Some(ksym) => {
                                    unsealed_all_named[1].insert(ksym);
                                }
                                None => {
                                    unsealed_all_dyn[1] = true;
                                }
                            }
                        }
                        if (may_unknown_cls.contains(object) || may_unknown_cls.contains(&pobj))
                            && !is_confirmed_non_class_ctor(peeled, module, *object)
                        {
                            unseal_escaped_attach = true;
                        }
                    }
                    Op::StorePropIdx { object, .. }
                    | Op::StoreOwnPropIdx { object, .. }
                    | Op::CopyDataProps { dst: object, .. }
                    | Op::StoreElem { arr: object, .. }
                    | Op::SetObjectWithProto { obj: object, .. } => {
                        let pobj = peeled.get(*object);
                        if let Some(pf) = proto_may_cls
                            .get(object)
                            .or_else(|| proto_may_cls.get(&pobj))
                        {
                            for &cs in &pf.sites {
                                opaque_inst_member_classes.insert(cs);
                                unsealed_dyn_by_cls.insert((cs, false));
                            }
                            if pf.may_escaped_or_unknown {
                                if escaped_cls.all_escaped || !pf.sites.is_empty() {
                                    global_opaque_inst_members = true;
                                }
                                if !escaped_cls.is_empty() {
                                    escaped_proto.opaque = true;
                                }
                                unseal_escaped_attach = true;
                            }
                            if pf.saturated_classes {
                                global_opaque_inst_members = true;
                                unsealed_all_dyn[0] = true;
                            }
                        }
                        if let Some(cs) = val_cls.get(object).or_else(|| val_cls.get(&pobj)) {
                            for &cls_site in cs {
                                unsealed_dyn_by_cls.insert((cls_site, true));
                            }
                        }
                        if saturated_val_cls.contains(object) || saturated_val_cls.contains(&pobj) {
                            unsealed_all_dyn[1] = true;
                        }
                        if (may_unknown_cls.contains(object) || may_unknown_cls.contains(&pobj))
                            && !is_confirmed_non_class_ctor(peeled, module, *object)
                        {
                            unseal_escaped_attach = true;
                        }
                    }
                    Op::DefineGetterSetterByValue {
                        obj,
                        key,
                        getter,
                        setter,
                        ..
                    } => {
                        let pobj = peeled.get(*obj);
                        let proto_cls_opt = proto_to_cls
                            .get(obj)
                            .copied()
                            .or_else(|| proto_to_cls.get(&pobj).copied());
                        let cls_opt = proto_cls_opt.or_else(|| {
                            (!is_cls_uncertain(*obj, pobj))
                                .then(|| val_cls.get(obj).or_else(|| val_cls.get(&pobj)))
                                .flatten()
                                .and_then(|cs| match cs.as_slice() {
                                    [c] => Some(*c),
                                    _ => None,
                                })
                        });
                        if let FieldKey::Named(ksym) =
                            classify_dyn_prop_key(module, peeled.mov(*key))
                        {
                            let g_clean = peeled.is_nullish(module, *getter)
                                || peel_closure_func_with_policy(
                                    module,
                                    peeled.get(*getter),
                                    CarrierPolicy::CALLABLE_NO_GENERATORS,
                                )
                                .is_some();
                            let s_clean = peeled.is_nullish(module, *setter)
                                || peel_closure_func_with_policy(
                                    module,
                                    peeled.get(*setter),
                                    CarrierPolicy::CALLABLE_NO_GENERATORS,
                                )
                                .is_some();
                            if let Some(cls_site) = proto_cls_opt {
                                let ks_str = module.sym.resolve(ksym);
                                if ks_str == Some("__proto__") {
                                    opaque_inst_member_classes.insert(cls_site);
                                    unsealed_dyn_by_cls.insert((cls_site, false));
                                } else if ks_str != Some("constructor") {
                                    if uninterrupted_same_block_classes.contains(&cls_site) {
                                        definite_accessor_attach_insts.insert(iid);
                                        own_non_bridge_inst_members.insert((cls_site, ksym));
                                        record_accessor_half_invalidation_seq(
                                            &mut named_invalidated_seq_by_cls,
                                            (cls_site, ksym),
                                            1,
                                            !peeled.is_nullish(module, *getter),
                                            !peeled.is_nullish(module, *setter),
                                        );
                                        if !g_clean || !s_clean {
                                            unsealed_named_by_cls.insert((cls_site, false, ksym));
                                        }
                                    } else {
                                        may_own_non_bridge_inst_members.insert((cls_site, ksym));
                                        unsealed_named_by_cls.insert((cls_site, false, ksym));
                                    }
                                }
                            } else {
                                if let Some(pf) =
                                    proto_may_cls.get(obj).or_else(|| proto_may_cls.get(&pobj))
                                {
                                    for &cs in &pf.sites {
                                        may_own_non_bridge_inst_members.insert((cs, ksym));
                                        unsealed_named_by_cls.insert((cs, false, ksym));
                                    }
                                    if pf.may_escaped_or_unknown {
                                        if escaped_cls.all_escaped {
                                            global_own_non_bridge_inst_member_syms.insert(ksym);
                                        } else if !escaped_cls.is_empty() {
                                            escaped_proto.syms.insert(ksym);
                                        }
                                        if !pf.sites.is_empty() {
                                            global_own_non_bridge_inst_member_syms.insert(ksym);
                                            unseal_escaped_attach = true;
                                        }
                                    }
                                    if pf.saturated_classes {
                                        global_own_non_bridge_inst_member_syms.insert(ksym);
                                        unsealed_all_named[0].insert(ksym);
                                    }
                                }
                                if let Some(cls_site) = cls_opt {
                                    if !g_clean || !s_clean {
                                        unsealed_named_by_cls.insert((cls_site, true, ksym));
                                    }
                                } else {
                                    if let Some(cs) =
                                        val_cls.get(obj).or_else(|| val_cls.get(&pobj))
                                    {
                                        for &cls_site in cs {
                                            unsealed_named_by_cls.insert((cls_site, true, ksym));
                                        }
                                    }
                                    if saturated_val_cls.contains(obj)
                                        || saturated_val_cls.contains(&pobj)
                                    {
                                        unsealed_all_named[1].insert(ksym);
                                    }
                                    if (may_unknown_cls.contains(obj)
                                        || may_unknown_cls.contains(&pobj))
                                        && !is_confirmed_non_class_ctor(peeled, module, *obj)
                                    {
                                        unseal_escaped_attach = true;
                                    }
                                }
                            }
                        } else {
                            if let Some(pf) =
                                proto_may_cls.get(obj).or_else(|| proto_may_cls.get(&pobj))
                            {
                                for &cs in &pf.sites {
                                    opaque_inst_member_classes.insert(cs);
                                    unsealed_dyn_by_cls.insert((cs, false));
                                }
                                if pf.may_escaped_or_unknown {
                                    if escaped_cls.all_escaped || !pf.sites.is_empty() {
                                        global_opaque_inst_members = true;
                                    }
                                    if !escaped_cls.is_empty() {
                                        escaped_proto.opaque = true;
                                    }
                                    unseal_escaped_attach = true;
                                }
                                if pf.saturated_classes {
                                    global_opaque_inst_members = true;
                                    unsealed_all_dyn[0] = true;
                                }
                            }
                            if let Some(cs) = val_cls.get(obj).or_else(|| val_cls.get(&pobj)) {
                                for &cls_site in cs {
                                    unsealed_dyn_by_cls.insert((cls_site, true));
                                }
                            }
                            if saturated_val_cls.contains(obj) || saturated_val_cls.contains(&pobj)
                            {
                                unsealed_all_dyn[1] = true;
                            }
                            if (may_unknown_cls.contains(obj) || may_unknown_cls.contains(&pobj))
                                && !is_confirmed_non_class_ctor(peeled, module, *obj)
                            {
                                unseal_escaped_attach = true;
                            }
                        }
                        if let Some(cls_site) = cls_opt
                            && view_class_sites.contains(&cls_site)
                        {
                            let is_static = proto_cls_opt.is_none();
                            for &v in [getter, setter] {
                                if let Some(mfid) = peel_closure_func_with_policy(
                                    module,
                                    peeled.mov(v),
                                    CarrierPolicy::METHOD_OR_CLOSURE,
                                ) {
                                    view_related_funcs.insert(mfid);
                                    if !is_static {
                                        record_view_inst_owner(
                                            &mut view_inst_func_owners,
                                            &mut saturated_view_inst_funcs,
                                            mfid,
                                            cls_site,
                                        );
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
    let mut view_fn_work: Vec<FuncId> = view_related_funcs.iter().copied().collect();
    view_fn_work.sort_unstable_by_key(|f| f.raw());
    close_view_related_funcs(peeled, module, &mut view_related_funcs, view_fn_work);

    CollectedAccessors {
        proto_to_cls,
        proto_may_cls,
        class_accessors,
        class_accessor_funcs,
        attach_birth_seq: DetHashMap::default(),
        sealed_accessor_attach_insts,
        definite_accessor_attach_insts,
        own_non_bridge_inst_members,
        may_own_non_bridge_inst_members,
        global_own_non_bridge_inst_member_syms,
        opaque_inst_member_classes,
        global_opaque_inst_members,
        escaped_proto,
        named_invalidated_seq_by_cls,
        data_invalidated_seq_by_cls,
        unsealed_named_by_cls,
        unsealed_all_named,
        unsealed_dyn_by_cls,
        unsealed_all_dyn,
        unseal_attach_classes,
        unseal_escaped_attach,
        view_related_funcs,
        view_inst_func_owners,
        saturated_view_inst_funcs,
        non_view_owned_funcs: HashSet::new(),
        non_self_return_class_sites: HashSet::new(),
        view_lifecycle_methods,
    }
}

pub(crate) struct NonViewOwnerInputs<'a> {
    pub(crate) peeled: &'a PeeledVals,
    pub(crate) module: &'a Module,
    pub(crate) links: &'a ModuleLinkTable,
    pub(crate) lex_env: &'a StaticLexEnvIndex,
    pub(crate) ns_carriers: &'a NamespaceCarrierIndex,
    pub(crate) class_sites_ordered: &'a [(InstId, FuncId, FuncId, Option<ValueId>)],
    pub(crate) view_class_sites: &'a HashSet<InstId>,
    pub(crate) escaped_cls: &'a EscapedClasses,
    pub(crate) proto_to_cls: &'a HashMap<ValueId, InstId>,
    pub(crate) proto_may_cls: &'a DetHashMap<ValueId, ProtoMayFact>,
    pub(crate) val_cls: &'a HashMap<ValueId, Vec<InstId>>,
    pub(crate) v2_scan: &'a super::arkui_v2::ArkUiV2Scan,
    pub(crate) skip_func: Option<FuncId>,
}

/// Compute all View-attached [`FuncId`]s (and their nested lexical closures) that are
/// **also** attached to a non-View class/prototype/receiver or escape as a standalone
/// non-method callable (`O(|Module|)`, `0` recursion, `N20` deterministic).
#[must_use]
pub(crate) fn compute_non_view_owned_funcs(
    inp: &NonViewOwnerInputs<'_>,
) -> (HashSet<FuncId>, HashSet<FuncId>) {
    if inp.view_class_sites.is_empty() {
        return (HashSet::new(), HashSet::new());
    }
    let module = inp.module;
    let peeled = inp.peeled;
    let links = inp.links;
    let lex_env = inp.lex_env;
    let ns_carriers = inp.ns_carriers;
    let view_class_sites = inp.view_class_sites;
    let proto_to_cls = inp.proto_to_cls;
    let proto_may_cls = inp.proto_may_cls;
    let has_any_escaped_view = inp.escaped_cls.all_escaped
        || inp
            .escaped_cls
            .sites
            .iter()
            .any(|cs| view_class_sites.contains(cs));

    let is_dynamic_this_body_func = |fid: FuncId| -> bool {
        module.func(fid).is_some_and(|fd| {
            !fd.is_external
                && !fd.blocks.is_empty()
                && !matches!(fd.kind, FunctionKind::Arrow | FunctionKind::AsyncArrow)
        })
    };
    let is_strict_view_proto = |obj: ValueId| -> bool {
        let pobj = peeled.get(obj);
        let exact_view = proto_to_cls
            .get(&obj)
            .or_else(|| proto_to_cls.get(&pobj))
            .is_some_and(|cs| view_class_sites.contains(cs));
        exact_view
            && proto_may_cls
                .get(&obj)
                .or_else(|| proto_may_cls.get(&pobj))
                .is_none_or(|pf| {
                    !pf.may_escaped_or_unknown
                        && !pf.saturated_classes
                        && pf.sites.iter().all(|s| view_class_sites.contains(s))
                })
    };
    let may_touch_view_proto = |obj: ValueId| -> bool {
        let pobj = peeled.get(obj);
        if proto_to_cls
            .get(&obj)
            .or_else(|| proto_to_cls.get(&pobj))
            .is_some_and(|cs| view_class_sites.contains(cs))
        {
            return true;
        }
        if let Some(pf) = proto_may_cls.get(&obj).or_else(|| proto_may_cls.get(&pobj))
            && (pf.saturated_classes
                || (pf.may_escaped_or_unknown && has_any_escaped_view)
                || pf.sites.iter().any(|s| view_class_sites.contains(s)))
        {
            return true;
        }
        inp.val_cls
            .get(&obj)
            .or_else(|| inp.val_cls.get(&pobj))
            .is_some_and(|cs| cs.iter().any(|s| view_class_sites.contains(s)))
    };

    let mut direct_or_proto_view_funcs: HashSet<FuncId> = HashSet::new();
    let mut raw_non_view_funcs: HashSet<FuncId> = HashSet::new();
    let mut view_proto_methods: DetHashMap<(InstId, Sym), Vec<FuncId>> = DetHashMap::default();

    for &(cls_site, _enc_fid, ctor, _heritage) in inp.class_sites_ordered {
        let is_view_cls = view_class_sites.contains(&cls_site);
        if is_view_cls {
            direct_or_proto_view_funcs.insert(ctor);
        } else {
            raw_non_view_funcs.insert(ctor);
        }
        let Some(cls_inst) = module.inst(cls_site) else {
            continue;
        };
        cls_inst.op.for_each_class_member(module, |m| {
            let member_fid = match m.value {
                ClassMemberValue::Method { func, .. } => Some(func),
                ClassMemberValue::Value(cid) => match module.consts.get(cid) {
                    Some(ConstView::MethodRef { func, .. }) => Some(func),
                    _ => None,
                },
            };
            let Some(func) = member_fid else {
                return;
            };
            if is_view_cls && !m.is_static {
                direct_or_proto_view_funcs.insert(func);
                if let ConstPropKey::Sym(msym) = resolve_class_member_key(module, m.key, m.key_sym)
                {
                    view_proto_methods
                        .entry((cls_site, msym))
                        .or_default()
                        .push(func);
                }
            } else {
                if is_view_cls {
                    direct_or_proto_view_funcs.insert(func);
                }
                raw_non_view_funcs.insert(func);
            }
        });
    }

    for acc in &inp.v2_scan.define_property_accessors {
        let is_view_inst = view_class_sites.contains(&acc.class_site) && !acc.is_static;
        for fn_id in [acc.getter, acc.setter].into_iter().flatten() {
            if is_view_inst {
                direct_or_proto_view_funcs.insert(fn_id);
            } else {
                if view_class_sites.contains(&acc.class_site) {
                    direct_or_proto_view_funcs.insert(fn_id);
                }
                raw_non_view_funcs.insert(fn_id);
            }
        }
    }
    for (&(cls_site, msym), fids) in &inp.v2_scan.define_property_methods {
        let is_view_cls = view_class_sites.contains(&cls_site);
        for &fn_id in fids {
            if is_view_cls {
                direct_or_proto_view_funcs.insert(fn_id);
                view_proto_methods
                    .entry((cls_site, msym))
                    .or_default()
                    .push(fn_id);
            } else {
                raw_non_view_funcs.insert(fn_id);
            }
        }
    }
    let mut ov_dyn_methods: Vec<Box<[FuncId]>> =
        Vec::with_capacity(inp.v2_scan.overflow_define_property_groups.len());
    let mut ov_view_groups_by_sym: DetHashMap<Sym, Vec<usize>> = DetHashMap::default();
    for (gi, grp) in inp
        .v2_scan
        .overflow_define_property_groups
        .iter()
        .enumerate()
    {
        let mut has_view_inst = false;
        let mut has_non_view_inst = false;
        for t in &grp.inst_targets {
            if view_class_sites.contains(&t.class_site) {
                has_view_inst = true;
            } else {
                has_non_view_inst = true;
            }
        }
        let has_view_static = grp
            .static_targets
            .iter()
            .any(|t| view_class_sites.contains(&t.class_site));
        let has_any_static = !grp.static_targets.is_empty();
        if has_view_inst || has_view_static {
            for &fn_id in grp.getters.iter().chain(grp.setters.iter()) {
                direct_or_proto_view_funcs.insert(fn_id);
            }
        }
        if has_non_view_inst || has_any_static {
            for &fn_id in grp.getters.iter().chain(grp.setters.iter()) {
                raw_non_view_funcs.insert(fn_id);
            }
        }
        if has_view_inst {
            for &fn_id in grp.methods.iter() {
                direct_or_proto_view_funcs.insert(fn_id);
            }
        }
        if has_non_view_inst || has_any_static {
            for &fn_id in grp.methods.iter() {
                raw_non_view_funcs.insert(fn_id);
            }
        }
        let dyn_ms: Box<[FuncId]> = if has_view_inst && !grp.methods.is_empty() {
            grp.methods
                .iter()
                .copied()
                .filter(|&f| is_dynamic_this_body_func(f))
                .collect::<Vec<FuncId>>()
                .into_boxed_slice()
        } else {
            Box::new([])
        };
        let active_view_methods = !dyn_ms.is_empty();
        if active_view_methods {
            for t in &grp.inst_targets {
                if view_class_sites.contains(&t.class_site) {
                    let list = ov_view_groups_by_sym.entry(t.prop).or_default();
                    if list.last() != Some(&gi) {
                        list.push(gi);
                    }
                }
            }
        }
        ov_dyn_methods.push(dyn_ms);
    }

    // Identify clean `Object.defineProperty(StrictView.prototype, "prop", desc)` descriptor objects.
    let mut clean_view_desc_objs: HashSet<ValueId> = HashSet::new();
    let mut clean_def_prop_calls: HashSet<InstId> = HashSet::new();
    for &iid in &inp.v2_scan.decorator_bookkeeping_calls {
        if let Some(Op::Call { args, .. }) = module.inst(iid).map(|i| &i.op)
            && args.len() >= 3
            && is_strict_view_proto(args[0])
        {
            let pdesc = peeled.get(args[2]);
            if matches!(
                module.value(pdesc).and_then(|v| match v.def {
                    ValueDef::Inst(di) => module.inst(di).map(|i| &i.op),
                    _ => None,
                }),
                Some(Op::AllocObject { .. })
            ) {
                clean_view_desc_objs.insert(pdesc);
                clean_def_prop_calls.insert(iid);
            }
        }
    }
    if !clean_view_desc_objs.is_empty() {
        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == inp.skip_func
                || fd.role == FuncRole::SyntheticHarness
                || fd.blocks.is_empty()
            {
                continue;
            }
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    inst.op.for_each_operand(|ov| {
                        let pov = peeled.get(ov);
                        if !clean_view_desc_objs.contains(&pov) {
                            return;
                        }
                        let desc_ok = match &inst.op {
                            Op::Mov { .. }
                            | Op::CheckCast { .. }
                            | Op::ThrowUndefinedIfHole { .. }
                            | Op::ThrowUndefinedIfHoleWithName { .. } => true,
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
                            | Op::DefineMethod {
                                object,
                                name,
                                func: value,
                                ..
                            } => {
                                peeled.get(*object) == pov
                                    && peeled.get(*value) != pov
                                    && matches!(
                                        module.sym.resolve(*name),
                                        Some(
                                            "get"
                                                | "set"
                                                | "value"
                                                | "enumerable"
                                                | "configurable"
                                                | "writable"
                                        )
                                    )
                            }
                            Op::Call {
                                callee, this, args, ..
                            } if clean_def_prop_calls.contains(&iid) => {
                                peeled.get(*callee) != pov
                                    && this.is_none_or(|t| peeled.get(t) != pov)
                                    && args
                                        .iter()
                                        .enumerate()
                                        .all(|(idx, &a)| idx == 2 || peeled.get(a) != pov)
                            }
                            _ => false,
                        };
                        if !desc_ok {
                            clean_view_desc_objs.remove(&pov);
                        }
                    });
                }
            }
        }
    }

    // Seed and propagate all dynamic-`this` callable carriers across the module (`O(|Module|)`).
    let mut val_fns: DetHashMap<ValueId, FnCarrierFact> = DetHashMap::default();
    let mut fn_seeds: HashSet<ValueId> = HashSet::new();
    let mut carriers: Vec<(ClassId, InstId)> = Vec::new();
    let mut derived_vals: HashSet<ValueId> = HashSet::new();
    let mut stored_lex: HashSet<(u32, u16)> = HashSet::new();
    let mut stored_rec: HashSet<(ClassId, u8, u16)> = HashSet::new();
    let mut unk_put_rec: HashSet<(ClassId, u8, u16)> = HashSet::new();
    let mut stored_mod: HashSet<ModuleSlotRef> = HashSet::new();
    let mut stored_glob: HashSet<Sym> = HashSet::new();
    let mut has_dyn_glob = false;

    for (vi, vdata) in module.values.iter().enumerate() {
        if let ValueDef::Const(cid) = vdata.def
            && let Some(ConstView::MethodRef { func, .. }) = module.consts.get(cid)
            && is_dynamic_this_body_func(func)
        {
            let vid = ValueId::new(vi as u32);
            fn_seeds.insert(vid);
            let mut fact = FnCarrierFact::default();
            fact.funcs.push(func);
            val_fns.insert(vid, fact);
        }
    }

    // Pre-collect direct prototype method stores into `view_proto_methods` so `Plain.prototype.m = View.prototype.m`
    // is also tracked through `LoadProp(View.prototype, "m")`.
    for (fi, fd) in module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        if Some(fid) == inp.skip_func
            || fd.role == FuncRole::SyntheticHarness
            || fd.blocks.is_empty()
        {
            continue;
        }
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                let prop_and_val = match &inst.op {
                    Op::DefineMethod {
                        object,
                        name,
                        func: mval,
                        ..
                    }
                    | Op::StoreProp {
                        object,
                        name,
                        value: mval,
                    }
                    | Op::StoreOwnPropName {
                        object,
                        name,
                        value: mval,
                        ..
                    } => Some((*object, *name, *mval)),
                    Op::StorePropDyn {
                        object,
                        key,
                        value: mval,
                    }
                    | Op::StoreOwnPropDyn {
                        object,
                        key,
                        value: mval,
                        ..
                    } => const_string_sym(module, peeled.mov(*key))
                        .map(|ksym| (*object, ksym, *mval)),
                    _ => None,
                };
                if let Some((object, name, mval)) = prop_and_val
                    && let Some(mfid) = peel_closure_func_with_policy(
                        module,
                        peeled.get(mval),
                        CarrierPolicy::METHOD_OR_CLOSURE,
                    )
                {
                    let pobj = peeled.get(object);
                    if let Some(&cs) = proto_to_cls
                        .get(&object)
                        .or_else(|| proto_to_cls.get(&pobj))
                        && view_class_sites.contains(&cs)
                    {
                        view_proto_methods.entry((cs, name)).or_default().push(mfid);
                    }
                    if let Some(pf) = proto_may_cls
                        .get(&object)
                        .or_else(|| proto_may_cls.get(&pobj))
                    {
                        for &cs in &pf.sites {
                            if view_class_sites.contains(&cs) {
                                view_proto_methods.entry((cs, name)).or_default().push(mfid);
                            }
                        }
                    }
                }
            }
        }
    }
    for list in view_proto_methods.values_mut() {
        list.retain(|&f| is_dynamic_this_body_func(f));
        list.sort_unstable_by_key(|f| f.raw());
        list.dedup();
    }
    let mut view_inst_methods_by_sym: DetHashMap<Sym, Vec<FuncId>> = DetHashMap::default();
    for (&(_, msym), fids) in &view_proto_methods {
        if !fids.is_empty() {
            view_inst_methods_by_sym
                .entry(msym)
                .or_default()
                .extend_from_slice(fids);
        }
    }
    for list in view_inst_methods_by_sym.values_mut() {
        list.sort_unstable_by_key(|f| f.raw());
        list.dedup();
    }
    let mut direct_inst_method_load_recv: DetHashMap<ValueId, ValueId> = DetHashMap::default();

    for (fi, fd) in module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        if Some(fid) == inp.skip_func
            || fd.role == FuncRole::SyntheticHarness
            || fd.blocks.is_empty()
        {
            continue;
        }
        let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::DefineFunc { body, .. } => {
                        if let Some(r) = inst.result
                            && is_dynamic_this_body_func(*body)
                        {
                            fn_seeds.insert(r);
                            let mut fact = FnCarrierFact::default();
                            fact.funcs.push(*body);
                            val_fns.insert(r, fact);
                        }
                    }
                    Op::AllocClosure { func }
                    | Op::CreateGenerator { func }
                    | Op::CreateAsyncGenerator { func } => {
                        if let Some(r) = inst.result
                            && let Some(bf) = peel_callable_func(module, peeled.get(*func))
                            && is_dynamic_this_body_func(bf)
                        {
                            fn_seeds.insert(r);
                            let mut fact = FnCarrierFact::default();
                            fact.funcs.push(bf);
                            val_fns.insert(r, fact);
                        }
                    }
                    Op::DefineMethod { func, .. } => {
                        if let Some(r) = inst.result
                            && let Some(bf) = peel_closure_func_with_policy(
                                module,
                                peeled.get(*func),
                                CarrierPolicy::METHOD_OR_CLOSURE,
                            )
                            && is_dynamic_this_body_func(bf)
                        {
                            fn_seeds.insert(r);
                            let mut fact = FnCarrierFact::default();
                            fact.funcs.push(bf);
                            val_fns.insert(r, fact);
                        }
                    }
                    Op::LoadProp { object, name } => {
                        if let Some(r) = inst.result {
                            let pobj = peeled.get(*object);
                            let pf_opt = proto_may_cls
                                .get(object)
                                .or_else(|| proto_may_cls.get(&pobj));
                            let ov_gis = ov_view_groups_by_sym
                                .get(name)
                                .map_or(&[][..], Vec::as_slice);
                            let mut fact = FnCarrierFact::default();
                            if let Some(pf) = pf_opt {
                                'pf_prop_loop: for &cs in &pf.sites {
                                    if let Some(fids) = view_proto_methods.get(&(cs, *name)) {
                                        for &f in fids {
                                            if fact.funcs.contains(&f) {
                                                continue;
                                            }
                                            if fact.funcs.len() < MAX_CALLABLE_TARGETS {
                                                fact.funcs.push(f);
                                            } else {
                                                if !fact.overflow_inst_syms.contains(name) {
                                                    fact.overflow_inst_syms.push(*name);
                                                }
                                                break 'pf_prop_loop;
                                            }
                                        }
                                    }
                                    if !ov_gis.is_empty() && view_class_sites.contains(&cs) {
                                        let target = super::arkui_v2::ClassPropTarget {
                                            class_site: cs,
                                            prop: *name,
                                        };
                                        for &gi in ov_gis {
                                            if inp.v2_scan.overflow_define_property_groups[gi]
                                                .inst_targets
                                                .binary_search(&target)
                                                .is_ok()
                                            {
                                                for &f in &ov_dyn_methods[gi] {
                                                    if fact.funcs.contains(&f) {
                                                        continue;
                                                    }
                                                    if fact.funcs.len() < MAX_CALLABLE_TARGETS {
                                                        fact.funcs.push(f);
                                                    } else {
                                                        if !fact.overflow_inst_syms.contains(name) {
                                                            fact.overflow_inst_syms.push(*name);
                                                        }
                                                        break 'pf_prop_loop;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            let is_strict_proto_only = (proto_to_cls.contains_key(object)
                                || proto_to_cls.contains_key(&pobj))
                                && pf_opt.is_none_or(|pf| {
                                    !pf.may_escaped_or_unknown && !pf.saturated_classes
                                });
                            let inst_fids = view_inst_methods_by_sym
                                .get(name)
                                .map_or(&[][..], Vec::as_slice);
                            if !is_strict_proto_only
                                && !fact.has_any_func()
                                && ns_carriers
                                    .resolve_export_lookup(peeled, module, links, &inst.op)
                                    .is_some()
                            {
                                carriers.push((f_cid, iid));
                                if !fn_seeds.contains(&r) {
                                    derived_vals.insert(r);
                                }
                            } else if !inst_fids.is_empty() || !ov_gis.is_empty() {
                                if pf_opt.is_none() {
                                    direct_inst_method_load_recv.insert(r, pobj);
                                }
                                if !(fact.funcs.len() >= MAX_CALLABLE_TARGETS
                                    && fact.overflow_inst_syms.contains(name))
                                {
                                    'inst_prop_loop: for f in inst_fids.iter().copied().chain(
                                        ov_gis
                                            .iter()
                                            .flat_map(|&gi| ov_dyn_methods[gi].iter().copied()),
                                    ) {
                                        if fact.funcs.contains(&f) {
                                            continue;
                                        }
                                        if fact.funcs.len() < MAX_CALLABLE_TARGETS {
                                            fact.funcs.push(f);
                                        } else {
                                            if !fact.overflow_inst_syms.contains(name) {
                                                fact.overflow_inst_syms.push(*name);
                                            }
                                            break 'inst_prop_loop;
                                        }
                                    }
                                }
                            }
                            if fact.has_any_func() {
                                fn_seeds.insert(r);
                                val_fns.insert(r, fact);
                            }
                        }
                    }
                    Op::LoadPropDyn { object, key } => {
                        if let Some(r) = inst.result {
                            let pobj = peeled.get(*object);
                            let ksym_opt = const_string_sym(module, peeled.mov(*key));
                            let pf_opt = proto_may_cls
                                .get(object)
                                .or_else(|| proto_may_cls.get(&pobj));
                            let mut fact = FnCarrierFact::default();
                            if let (Some(ksym), Some(pf)) = (ksym_opt, pf_opt) {
                                let ov_gis = ov_view_groups_by_sym
                                    .get(&ksym)
                                    .map_or(&[][..], Vec::as_slice);
                                'pf_dyn_loop: for &cs in &pf.sites {
                                    if let Some(fids) = view_proto_methods.get(&(cs, ksym)) {
                                        for &f in fids {
                                            if fact.funcs.contains(&f) {
                                                continue;
                                            }
                                            if fact.funcs.len() < MAX_CALLABLE_TARGETS {
                                                fact.funcs.push(f);
                                            } else {
                                                if !fact.overflow_inst_syms.contains(&ksym) {
                                                    fact.overflow_inst_syms.push(ksym);
                                                }
                                                break 'pf_dyn_loop;
                                            }
                                        }
                                    }
                                    if !ov_gis.is_empty() && view_class_sites.contains(&cs) {
                                        let target = super::arkui_v2::ClassPropTarget {
                                            class_site: cs,
                                            prop: ksym,
                                        };
                                        for &gi in ov_gis {
                                            if inp.v2_scan.overflow_define_property_groups[gi]
                                                .inst_targets
                                                .binary_search(&target)
                                                .is_ok()
                                            {
                                                for &f in &ov_dyn_methods[gi] {
                                                    if fact.funcs.contains(&f) {
                                                        continue;
                                                    }
                                                    if fact.funcs.len() < MAX_CALLABLE_TARGETS {
                                                        fact.funcs.push(f);
                                                    } else {
                                                        if !fact.overflow_inst_syms.contains(&ksym)
                                                        {
                                                            fact.overflow_inst_syms.push(ksym);
                                                        }
                                                        break 'pf_dyn_loop;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            let is_strict_proto_only = ksym_opt.is_some()
                                && (proto_to_cls.contains_key(object)
                                    || proto_to_cls.contains_key(&pobj))
                                && pf_opt.is_none_or(|pf| {
                                    !pf.may_escaped_or_unknown && !pf.saturated_classes
                                });
                            if !is_strict_proto_only
                                && !fact.has_any_func()
                                && ns_carriers
                                    .resolve_export_lookup(peeled, module, links, &inst.op)
                                    .is_some()
                            {
                                carriers.push((f_cid, iid));
                                if !fn_seeds.contains(&r) {
                                    derived_vals.insert(r);
                                }
                            } else if let Some(ksym) = ksym_opt {
                                let inst_fids = view_inst_methods_by_sym
                                    .get(&ksym)
                                    .map_or(&[][..], Vec::as_slice);
                                let ov_gis = ov_view_groups_by_sym
                                    .get(&ksym)
                                    .map_or(&[][..], Vec::as_slice);
                                if !inst_fids.is_empty() || !ov_gis.is_empty() {
                                    if pf_opt.is_none() {
                                        direct_inst_method_load_recv.insert(r, pobj);
                                    }
                                    if !(fact.funcs.len() >= MAX_CALLABLE_TARGETS
                                        && fact.overflow_inst_syms.contains(&ksym))
                                    {
                                        'inst_dyn_loop: for f in inst_fids.iter().copied().chain(
                                            ov_gis
                                                .iter()
                                                .flat_map(|&gi| ov_dyn_methods[gi].iter().copied()),
                                        ) {
                                            if fact.funcs.contains(&f) {
                                                continue;
                                            }
                                            if fact.funcs.len() < MAX_CALLABLE_TARGETS {
                                                fact.funcs.push(f);
                                            } else {
                                                if !fact.overflow_inst_syms.contains(&ksym) {
                                                    fact.overflow_inst_syms.push(ksym);
                                                }
                                                break 'inst_dyn_loop;
                                            }
                                        }
                                    }
                                }
                            }
                            if fact.has_any_func() {
                                fn_seeds.insert(r);
                                val_fns.insert(r, fact);
                            }
                        }
                    }
                    Op::Mov { .. }
                    | Op::CheckCast { .. }
                    | Op::ThrowUndefinedIfHole { .. }
                    | Op::ThrowUndefinedIfHoleWithName { .. }
                    | Op::LoadModuleVar { .. }
                    | Op::TryGetGlobal { .. } => {
                        if let Some(r) = inst.result {
                            carriers.push((f_cid, iid));
                            if !fn_seeds.contains(&r) {
                                derived_vals.insert(r);
                            }
                        }
                    }
                    Op::Phi { entries } if !entries.is_empty() => {
                        if let Some(r) = inst.result {
                            carriers.push((f_cid, iid));
                            if !fn_seeds.contains(&r) {
                                derived_vals.insert(r);
                            }
                        }
                    }
                    Op::PutLexVar {
                        slot, value, kind, ..
                    } if *kind != LexEnvKind::Patch => {
                        carriers.push((f_cid, iid));
                        if !peeled.is_nullish(module, *value) {
                            let sk = (f_cid, lex_kind_tag(*kind), *slot);
                            stored_rec.insert(sk);
                            let eids = lex_env.env_ids_at(iid);
                            if eids.is_empty() {
                                unk_put_rec.insert(sk);
                            } else {
                                for &eid in eids {
                                    stored_lex.insert((eid, *slot));
                                }
                            }
                        }
                    }
                    Op::GetLexVar { kind, .. } if *kind != LexEnvKind::Patch => {
                        if let Some(r) = inst.result {
                            carriers.push((f_cid, iid));
                            if !fn_seeds.contains(&r) {
                                derived_vals.insert(r);
                            }
                        }
                    }
                    Op::StoreModuleVar { index, value } => {
                        carriers.push((f_cid, iid));
                        if !peeled.is_nullish(module, *value) {
                            stored_mod.insert(ModuleSlotRef {
                                class_id: f_cid,
                                slot: *index,
                            });
                        }
                    }
                    Op::StoreGlobal { name, value }
                    | Op::StoreGlobalRecord { name, value, .. }
                    | Op::TryStoreGlobal { name, value } => {
                        carriers.push((f_cid, iid));
                        if !peeled.is_nullish(module, *value) {
                            stored_glob.insert(*name);
                        }
                    }
                    Op::StorePropDyn { object, key, .. }
                    | Op::StoreOwnPropDyn { object, key, .. }
                        if super::view_methods::is_global_obj_val(module, peeled.mov(*object))
                            && const_string_sym(module, peeled.mov(*key)).is_none() =>
                    {
                        has_dyn_glob = true;
                    }
                    _ => {}
                }
            }
        }
    }

    let mut saturated_all_funcs: BTreeSet<FuncId> = BTreeSet::new();
    if !val_fns.is_empty() && !carriers.is_empty() {
        solve_callable_carriers(
            peeled,
            module,
            links,
            lex_env,
            ns_carriers,
            &fn_seeds,
            &carriers,
            &derived_vals,
            &stored_lex,
            &stored_rec,
            &unk_put_rec,
            &stored_mod,
            &stored_glob,
            has_dyn_glob,
            &mut saturated_all_funcs,
            &mut val_fns,
        );
    }
    raw_non_view_funcs.extend(saturated_all_funcs);

    let const_methods = erek_ir::consts::ConstMethodIndex::build(&module.consts);
    let mut visited_consts = BitSet::new(module.consts.len());
    let mut expand_const_methods = |cid: ConstId, non_view: &mut HashSet<FuncId>| {
        let cidx = cid.index();
        if !visited_consts.contains(cidx) {
            visited_consts.set(cidx);
            for &mf in const_methods.get(cid) {
                if is_dynamic_this_body_func(mf) {
                    non_view.insert(mf);
                }
            }
        }
    };

    let mut expanded_overflow_syms: DetHashSet<Sym> = DetHashSet::default();
    let mut expanded_ov_groups = BitSet::new(ov_dyn_methods.len());
    let mut expanded_all_overflow_inst_methods = false;

    for (fi, fd) in module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        if Some(fid) == inp.skip_func
            || fd.role == FuncRole::SyntheticHarness
            || fd.blocks.is_empty()
        {
            continue;
        }
        let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if matches!(inst.op, Op::DefineClass(_) | Op::DefineSendableClass(_)) {
                    continue;
                }
                let is_clean_desc_alloc = matches!(inst.op, Op::AllocObject { .. })
                    && inst
                        .result
                        .is_some_and(|r| clean_view_desc_objs.contains(&peeled.get(r)));
                if !is_clean_desc_alloc {
                    inst.op.for_each_const_id(|cid| {
                        expand_const_methods(cid, &mut raw_non_view_funcs);
                    });
                }
                inst.op.for_each_operand(|ov| {
                    if !is_clean_desc_alloc
                        && let Some(ValueDef::Const(cid)) = module.value(ov).map(|v| v.def)
                        && module.consts.is_composite(cid)
                    {
                        expand_const_methods(cid, &mut raw_non_view_funcs);
                    }
                    let pov = peeled.get(ov);
                    let Some(fact) = val_fns
                        .get(&ov)
                        .or_else(|| val_fns.get(&pov))
                        .filter(|f| f.has_any_func())
                    else {
                        return;
                    };
                    match &inst.op {
                        Op::DefineMethod {
                            object, func: mval, ..
                        }
                        | Op::StoreProp {
                            object,
                            value: mval,
                            ..
                        }
                        | Op::StoreOwnPropName {
                            object,
                            value: mval,
                            ..
                        } if *mval == ov && *object != ov && may_touch_view_proto(*object) => {
                            for &f in &fact.funcs {
                                direct_or_proto_view_funcs.insert(f);
                            }
                        }
                        Op::StorePropDyn {
                            object,
                            key,
                            value: mval,
                        }
                        | Op::StoreOwnPropDyn {
                            object,
                            key,
                            value: mval,
                            ..
                        } if *mval == ov
                            && *object != ov
                            && *key != ov
                            && may_touch_view_proto(*object) =>
                        {
                            for &f in &fact.funcs {
                                direct_or_proto_view_funcs.insert(f);
                            }
                        }
                        Op::DefineGetterSetterByValue {
                            obj,
                            key,
                            getter,
                            setter,
                            ..
                        } if *obj != ov
                            && *key != ov
                            && (*getter == ov || *setter == ov)
                            && may_touch_view_proto(*obj) =>
                        {
                            for &f in &fact.funcs {
                                direct_or_proto_view_funcs.insert(f);
                            }
                        }
                        _ => {}
                    }
                    let safe =
                        match &inst.op {
                            Op::Mov { .. }
                            | Op::CheckCast { .. }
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
                            Op::AllocClosure { func }
                            | Op::CreateGenerator { func }
                            | Op::CreateAsyncGenerator { func } => *func == ov,
                            Op::PutLexVar { value, kind, .. } => {
                                *value == ov && *kind != LexEnvKind::Patch
                            }
                            Op::StoreModuleVar { index, value } if *value == ov => {
                                let sr = ModuleSlotRef {
                                    class_id: f_cid,
                                    slot: *index,
                                };
                                links.has_multi_record_esm()
                                    && !links.is_module_slot_dynamically_imported(sr)
                                    && !ns_carriers.is_open_exported_slot(sr)
                            }
                            Op::DefineMethod {
                                object,
                                name,
                                func: mval,
                                ..
                            }
                            | Op::StoreProp {
                                object,
                                name,
                                value: mval,
                            }
                            | Op::StoreOwnPropName {
                                object,
                                name,
                                value: mval,
                                ..
                            } if *mval == ov && *object != ov => {
                                module.sym.resolve(*name) != Some("__proto__")
                                    && (is_strict_view_proto(*object)
                                        || clean_view_desc_objs.contains(&peeled.get(*object)))
                            }
                            Op::StorePropDyn {
                                object,
                                key,
                                value: mval,
                            }
                            | Op::StoreOwnPropDyn {
                                object,
                                key,
                                value: mval,
                                ..
                            } if *mval == ov && *object != ov && *key != ov => {
                                const_string_sym(module, peeled.mov(*key))
                                    .is_some_and(|ks| module.sym.resolve(ks) != Some("__proto__"))
                                    && is_strict_view_proto(*object)
                            }
                            Op::DefineGetterSetterByValue {
                                obj,
                                key,
                                getter,
                                setter,
                                ..
                            } if *obj != ov && *key != ov && (*getter == ov || *setter == ov) => {
                                const_string_sym(module, peeled.mov(*key))
                                    .is_some_and(|ks| module.sym.resolve(ks) != Some("__proto__"))
                                    && is_strict_view_proto(*obj)
                            }
                            Op::Call {
                                callee,
                                this: Some(t),
                                args,
                                kind: CallKind::Direct | CallKind::Dynamic | CallKind::Apply,
                            } if *callee == ov => direct_inst_method_load_recv
                                .get(&pov)
                                .is_some_and(|&expected_recv| {
                                    peeled.get(*t) == expected_recv
                                        && !args.iter().any(|&a| peeled.get(a) == pov)
                                }),
                            _ => false,
                        };
                    if !safe {
                        for &f in &fact.funcs {
                            raw_non_view_funcs.insert(f);
                        }
                        if fact.overflow_all_inst_methods {
                            if !expanded_all_overflow_inst_methods {
                                expanded_all_overflow_inst_methods = true;
                                for (&osym, fids) in &view_inst_methods_by_sym {
                                    if expanded_overflow_syms.insert(osym) {
                                        raw_non_view_funcs.extend(fids.iter().copied());
                                    }
                                }
                                for (gi, fids) in ov_dyn_methods.iter().enumerate() {
                                    if !fids.is_empty() && !expanded_ov_groups.contains(gi) {
                                        expanded_ov_groups.set(gi);
                                        raw_non_view_funcs.extend(fids.iter().copied());
                                    }
                                }
                            }
                        } else {
                            for &osym in &fact.overflow_inst_syms {
                                if expanded_overflow_syms.insert(osym) {
                                    if let Some(fids) = view_inst_methods_by_sym.get(&osym) {
                                        raw_non_view_funcs.extend(fids.iter().copied());
                                    }
                                    if let Some(gis) = ov_view_groups_by_sym.get(&osym) {
                                        for &gi in gis {
                                            if !expanded_ov_groups.contains(gi) {
                                                expanded_ov_groups.set(gi);
                                                raw_non_view_funcs
                                                    .extend(ov_dyn_methods[gi].iter().copied());
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                });
            }
        }
    }

    let mut non_view_owned_funcs: HashSet<FuncId> = raw_non_view_funcs
        .iter()
        .copied()
        .filter(|f| direct_or_proto_view_funcs.contains(f))
        .collect();
    if !non_view_owned_funcs.is_empty() {
        let mut visited_closure_consts = BitSet::new(module.consts.len());
        let mut work: Vec<FuncId> = non_view_owned_funcs.iter().copied().collect();
        work.sort_unstable_by_key(|f| f.raw());
        let propagate_child =
            |nf: FuncId, non_view: &mut HashSet<FuncId>, work: &mut Vec<FuncId>| {
                let inherits_this = !direct_or_proto_view_funcs.contains(&nf)
                    || matches!(
                        module.func(nf).map(|f| f.kind),
                        Some(FunctionKind::Arrow | FunctionKind::AsyncArrow)
                    );
                if inherits_this && non_view.insert(nf) {
                    work.push(nf);
                }
            };
        let visit_const_children = |cid: ConstId,
                                    visited: &mut BitSet,
                                    non_view: &mut HashSet<FuncId>,
                                    work: &mut Vec<FuncId>| {
            let cidx = cid.index();
            if !visited.contains(cidx) {
                visited.set(cidx);
                for &nf in const_methods.get(cid) {
                    propagate_child(nf, non_view, work);
                }
            }
        };
        while let Some(pf) = work.pop() {
            let Some(pfd) = module.func(pf) else { continue };
            for &b in &pfd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    if !matches!(inst.op, Op::DefineClass(_) | Op::DefineSendableClass(_)) {
                        inst.op.for_each_const_id(|cid| {
                            visit_const_children(
                                cid,
                                &mut visited_closure_consts,
                                &mut non_view_owned_funcs,
                                &mut work,
                            );
                        });
                        inst.op.for_each_operand(|ov| {
                            if let Some(ValueDef::Const(cid)) = module.value(ov).map(|v| v.def) {
                                visit_const_children(
                                    cid,
                                    &mut visited_closure_consts,
                                    &mut non_view_owned_funcs,
                                    &mut work,
                                );
                            }
                        });
                    }
                    let inner_fid = match &inst.op {
                        Op::DefineFunc { body, .. } => Some(*body),
                        Op::AllocClosure { func }
                        | Op::CreateGenerator { func }
                        | Op::CreateAsyncGenerator { func } => {
                            peel_callable_func(module, peeled.get(*func))
                        }
                        _ => None,
                    };
                    if let Some(nf) = inner_fid {
                        propagate_child(nf, &mut non_view_owned_funcs, &mut work);
                    }
                }
            }
        }
    }

    (non_view_owned_funcs, raw_non_view_funcs)
}

pub(super) fn close_view_related_funcs(
    peeled: &PeeledVals,
    module: &Module,
    view_related_funcs: &mut HashSet<FuncId>,
    mut view_fn_work: Vec<FuncId>,
) {
    while let Some(vf) = view_fn_work.pop() {
        let Some(vfd) = module.func(vf) else { continue };
        for &b in &vfd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                let inner_fid = match &inst.op {
                    Op::DefineFunc { body, .. } => Some(*body),
                    Op::AllocClosure { func }
                    | Op::CreateGenerator { func }
                    | Op::CreateAsyncGenerator { func } => {
                        peel_callable_func(module, peeled.get(*func))
                    }
                    _ => None,
                };
                if let Some(cfid) = inner_fid
                    && view_related_funcs.insert(cfid)
                {
                    view_fn_work.push(cfid);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use erek_analysis::callgraph::CallGraph;
    use erek_analysis::dataflow::const_strings::AccessorPair;
    use erek_analysis::dataflow::pta::{
        PtaConfig, PtaParts, Rung2AliasOracle, analyze_with_links_and_roots,
    };
    use erek_analysis::module_link::ModuleLinkTable;
    use erek_ir::consts::{Const, LitMethodKind};
    use erek_ir::function::{Block, FunctionData, Inst, Value};
    use erek_ir::id::{BlockId, ClassId};
    use erek_ir::module::{ClassData, FuncRole, Modifiers};
    use erek_ir::op::{CallKind, DefineClassData, StaticElemTy};
    use erek_ir::ty::Ty;
    use erek_ir::{ValueDef, verify_module};

    use crate::ohmurl::OHOS_SPECIFIER_POLICY;
    use crate::reactive::{OhosChannels, build_ohos_reactive_index};

    use super::*;

    fn add_js_fn(
        m: &mut Module,
        cid: ClassId,
        name: &str,
        kind: FunctionKind,
        params: u16,
    ) -> (FuncId, BlockId) {
        let sym = m.sym.intern(name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::new(cid, sym, kind);
        fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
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

    #[test]
    fn subclass_own_instance_data_members_shadow_inherited_accessors_and_bridges() {
        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        let s_bridged = m.sym.intern("bridgedTitle");
        let s_backing = m.sym.intern("__bridgedTitle");
        let s_cons_sh = m.sym.intern("__cons_sh");
        let s_random_dunder = m.sym.intern("__randomArbitrarySlot");
        let s_unwrapped_dunder = m.sym.intern("__unwrappedSlot");
        let s_declare_watch = m.sym.intern("declareWatch");
        let s_dunder_proto = m.sym.intern("__proto__");
        let s_local_storage_slot = m.sym.intern("__localStorage_");
        let s_shared_internal = m.sym.intern("__useSharedStorage__Internal");
        let s_obs_simple = m.sym.intern("ObservedPropertySimplePU");
        let s_get = m.sym.intern("get");
        let s_set = m.sym.intern("set");
        let s_named = m.sym.intern("namedProp");
        let s_zero = m.sym.intern("0");
        let s_unshadowed = m.sym.intern("unshadowedProp");
        let c_empty_obj = m.consts.push_object([]);

        // BaseView:
        // - `ReactiveAccessorBridge` on `bridgedTitle` (`this.__bridgedTitle.get()` / `.set(v)`)
        //   plus an `AccessorPlaceholder` in the literal buffer (ensuring `AccessorPlaceholder`
        //   on the defining class itself does not block its own bridge),
        // - non-bridge getter on `namedProp` (allocates `site_named`),
        // - non-bridge getter on `"0"` (allocates `site_zero`),
        // - non-bridge getter on `unshadowedProp` (allocates `site_unsh`).
        let (ctor_base, b_cbase) = add_js_fn(&mut m, cid, "BaseView", FunctionKind::Constructor, 3);
        let p_cbase_this = m.functions[ctor_base.index()].params[2];
        let v_obs_ctor = emit_val(
            &mut m,
            b_cbase,
            Op::TryGetGlobal {
                name: s_obs_simple,
                default: None,
            },
        )
        .1;
        let v_cons_wrap = emit_val(
            &mut m,
            b_cbase,
            Op::Call {
                callee: v_obs_ctor,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        )
        .1;
        let v_cons_wrap_mov = emit_val(&mut m, b_cbase, Op::Mov { src: v_cons_wrap }).1;
        emit_void(
            &mut m,
            b_cbase,
            Op::StoreProp {
                object: p_cbase_this,
                name: s_cons_sh,
                value: v_cons_wrap_mov,
            },
        );
        let v_plain_slot_obj = emit_val(&mut m, b_cbase, Op::AllocObject { shape: c_empty_obj }).1;
        emit_void(
            &mut m,
            b_cbase,
            Op::StoreProp {
                object: p_cbase_this,
                name: s_unwrapped_dunder,
                value: v_plain_slot_obj,
            },
        );
        emit_void(&mut m, b_cbase, Op::Return { value: None });

        let (f_br_get, b_bg) = add_js_fn(&mut m, cid, "get_bridgedTitle", FunctionKind::Getter, 3);
        let p_bg_this = m.functions[f_br_get.index()].params[2];
        let v_bg_back = emit_val(
            &mut m,
            b_bg,
            Op::LoadProp {
                object: p_bg_this,
                name: s_backing,
            },
        )
        .1;
        let v_bg_fn = emit_val(
            &mut m,
            b_bg,
            Op::LoadProp {
                object: v_bg_back,
                name: s_get,
            },
        )
        .1;
        let v_bg_ret = emit_val(
            &mut m,
            b_bg,
            Op::Call {
                callee: v_bg_fn,
                this: Some(v_bg_back),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        )
        .1;
        emit_void(
            &mut m,
            b_bg,
            Op::Return {
                value: Some(v_bg_ret),
            },
        );

        let (f_br_set, b_bs) = add_js_fn(&mut m, cid, "set_bridgedTitle", FunctionKind::Setter, 4);
        let p_bs_this = m.functions[f_br_set.index()].params[2];
        let p_bs_val = m.functions[f_br_set.index()].params[3];
        let v_bs_back = emit_val(
            &mut m,
            b_bs,
            Op::LoadProp {
                object: p_bs_this,
                name: s_backing,
            },
        )
        .1;
        let v_bs_fn = emit_val(
            &mut m,
            b_bs,
            Op::LoadProp {
                object: v_bs_back,
                name: s_set,
            },
        )
        .1;
        let _ = emit_val(
            &mut m,
            b_bs,
            Op::Call {
                callee: v_bs_fn,
                this: Some(v_bs_back),
                args: vec![p_bs_val],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b_bs, Op::Return { value: None });

        let (f_named_get, b_ng) = add_js_fn(&mut m, cid, "get_namedProp", FunctionKind::Getter, 3);
        let (site_named, v_named_obj) =
            emit_val(&mut m, b_ng, Op::AllocObject { shape: c_empty_obj });
        emit_void(
            &mut m,
            b_ng,
            Op::Return {
                value: Some(v_named_obj),
            },
        );

        let (f_zero_get, b_zg) = add_js_fn(&mut m, cid, "get_zeroProp", FunctionKind::Getter, 3);
        let (site_zero, v_zero_obj) =
            emit_val(&mut m, b_zg, Op::AllocObject { shape: c_empty_obj });
        emit_void(
            &mut m,
            b_zg,
            Op::Return {
                value: Some(v_zero_obj),
            },
        );

        let (f_unsh_get, b_ug) =
            add_js_fn(&mut m, cid, "get_unshadowedProp", FunctionKind::Getter, 3);
        let (site_unsh, v_unsh_obj) =
            emit_val(&mut m, b_ug, Op::AllocObject { shape: c_empty_obj });
        emit_void(
            &mut m,
            b_ug,
            Op::Return {
                value: Some(v_unsh_obj),
            },
        );

        let c_k_bridged = m.consts.push(Const::String(s_bridged));
        let c_acc_placeholder = m.consts.push(Const::AccessorPlaceholder);
        let c_m_br_get = m.consts.push(Const::MethodRef {
            func: f_br_get,
            kind: LitMethodKind::Getter,
        });
        let c_m_br_set = m.consts.push(Const::MethodRef {
            func: f_br_set,
            kind: LitMethodKind::Setter,
        });
        let c_aff0 = m.consts.push(Const::MethodAffiliate(0));
        let c_aff1 = m.consts.push(Const::MethodAffiliate(1));
        let c_k_named = m.consts.push(Const::String(s_named));
        let c_m_named_get = m.consts.push(Const::MethodRef {
            func: f_named_get,
            kind: LitMethodKind::Getter,
        });
        let c_k_zero_str = m.consts.push(Const::String(s_zero));
        let c_m_zero_get = m.consts.push(Const::MethodRef {
            func: f_zero_get,
            kind: LitMethodKind::Getter,
        });
        let c_k_unsh = m.consts.push(Const::String(s_unshadowed));
        let c_m_unsh_get = m.consts.push(Const::MethodRef {
            func: f_unsh_get,
            kind: LitMethodKind::Getter,
        });
        let c_ns_base = m.consts.push(Const::Int32(6));
        let base_members = m.consts.push_array(vec![
            c_k_bridged,
            c_acc_placeholder,
            c_k_bridged,
            c_m_br_get,
            c_aff0,
            c_k_bridged,
            c_m_br_set,
            c_aff1,
            c_k_named,
            c_m_named_get,
            c_aff0,
            c_k_zero_str,
            c_m_zero_get,
            c_aff0,
            c_k_unsh,
            c_m_unsh_get,
            c_aff0,
            c_ns_base,
        ]);

        // SubView extends BaseView (`DefineSendableClass`):
        // - Pair 0 (instance data): `("bridgedTitle", String("ownTitle"))` -> shadows inherited bridge!
        // - Pair 1 (instance data): `("namedProp", Int32(7))` -> shadows inherited getter!
        // - Pair 2 (instance data, canonical scalar `Int32(0)` key): `(Int32(0), Int32(42))` -> shadows `"0"` getter!
        // - Pair 3 (STATIC data, `pair_index = 3 >= nonStaticNum = 3`): `("unshadowedProp", Int32(99))` -> MUST NOT shadow instance getter!
        let (ctor_sub, b_csub) = add_js_fn(&mut m, cid, "SubView", FunctionKind::Constructor, 3);
        let p_csub_fn = m.functions[ctor_sub.index()].params[0];
        let v_csub_this = emit_val(
            &mut m,
            b_csub,
            Op::Call {
                callee: p_csub_fn,
                this: None,
                args: Vec::new(),
                kind: CallKind::Super,
            },
        )
        .1;
        emit_void(
            &mut m,
            b_csub,
            Op::Return {
                value: Some(v_csub_this),
            },
        );

        let c_v_own_title = m.consts.push(Const::String(m.sym.intern("ownTitle")));
        let c_v_seven = m.consts.push(Const::Int32(7));
        let c_k_zero_i32 = m.consts.push(Const::Int32(0));
        let c_v_forty_two = m.consts.push(Const::Int32(42));
        let c_v_ninety_nine = m.consts.push(Const::Int32(99));
        let c_ns_sub = m.consts.push(Const::Int32(3));
        let c_layout = m.consts.push_array(vec![c_k_named, c_v_seven]);
        let sub_members = m.consts.push_array(vec![
            c_k_bridged,
            c_v_own_title,
            c_k_named,
            c_v_seven,
            c_k_zero_i32,
            c_v_forty_two,
            c_k_unsh,
            c_v_ninety_nine,
            c_ns_sub,
            c_layout,
        ]);

        let (_, b_main) = add_js_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let s_view_pu = m.sym.intern("ViewPU");
        let view_pu = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_view_pu,
                default: None,
            },
        )
        .1;
        let (base_cls_site, base_cls_val) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_base,
                heritage: Some(view_pu),
                members: base_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let (sub_cls_site, sub_cls_val) = emit_val(
            &mut m,
            b_main,
            Op::DefineSendableClass(Box::new(DefineClassData {
                ctor: ctor_sub,
                heritage: Some(base_cls_val),
                members: sub_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );

        let sub_inst = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: sub_cls_val,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        )
        .1;
        let (load_named_iid, v_sub_named) = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: sub_inst,
                name: s_named,
            },
        );
        let (load_zero_iid, v_sub_zero) = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: sub_inst,
                name: s_zero,
            },
        );
        let (load_unsh_iid, v_sub_unsh) = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: sub_inst,
                name: s_unshadowed,
            },
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());

        let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let reactive = build_ohos_reactive_index(&m, &links);

        // `BaseView` retains its own `ReactiveAccessorBridge` despite the `AccessorPlaceholder` slot.
        assert!(reactive.bridge_on(base_cls_site, s_bridged).is_some());
        assert!(!reactive.has_own_non_bridge_inst_member(base_cls_site, s_bridged));
        assert!(reactive.is_reactive_view_setter_free_prop(s_backing));
        assert!(reactive.is_reactive_view_setter_free_prop(s_cons_sh));
        assert!(!reactive.is_reactive_view_setter_free_prop(s_random_dunder));
        assert!(!reactive.is_reactive_view_setter_free_prop(s_unwrapped_dunder));
        assert!(!reactive.is_reactive_view_setter_free_prop(s_declare_watch));
        assert!(!reactive.is_reactive_view_setter_free_prop(s_dunder_proto));
        assert!(!reactive.is_reactive_view_setter_free_prop(s_local_storage_slot));
        assert!(!reactive.is_reactive_view_setter_free_prop(s_shared_internal));

        // `SubView`'s own non-static data pairs (`"bridgedTitle"`, `"namedProp"`, `Int32(0)` -> `"0"`)
        // record own-member shadowing and stop `bridge_on` from walking up to `BaseView`,
        // whereas `SubView`'s static `"unshadowedProp"` data pair does not shadow instance lookup.
        assert!(reactive.has_own_non_bridge_inst_member(sub_cls_site, s_bridged));
        assert!(reactive.bridge_on(sub_cls_site, s_bridged).is_none());
        assert!(reactive.has_own_non_bridge_inst_member(sub_cls_site, s_named));
        assert!(reactive.has_own_non_bridge_inst_member(sub_cls_site, s_zero));
        assert!(!reactive.has_own_non_bridge_inst_member(sub_cls_site, s_unshadowed));

        // Verify Rung-2 PTA suppresses inherited getters on `sub.namedProp` and `sub["0"]`
        // while still firing the unshadowed inherited getter on `sub.unshadowedProp`.
        let pta_cfg = PtaConfig {
            reactive_model: Some(Arc::new(reactive)),
            canary_policy: OhosChannels::CANARY_POLICY,
            ..PtaConfig::default()
        };
        let base_cg =
            CallGraph::build_with_reactive(&m, &links, pta_cfg.reactive_model.as_ref().unwrap());
        let pta = analyze_with_links_and_roots(&m, &links, &base_cg, &pta_cfg, None);
        let PtaParts { tables, stats, .. } = pta.into_parts();
        assert!(!stats.capped);
        let oracle = Rung2AliasOracle::new(&m, tables, stats);

        assert!(
            !oracle
                .query(v_sub_named, load_named_iid)
                .sites
                .contains(site_named),
            "subclass own instance data member `namedProp` must shadow BaseView getter in PTA"
        );
        assert!(
            !oracle
                .query(v_sub_zero, load_zero_iid)
                .sites
                .contains(site_zero),
            "subclass own scalar-keyed instance data member `0` must shadow BaseView getter in PTA"
        );
        assert!(
            oracle
                .query(v_sub_unsh, load_unsh_iid)
                .sites
                .contains(site_unsh),
            "static subclass data member must not shadow inherited instance getter `unshadowedProp`"
        );
    }

    fn add_bridge_getter_setter(
        m: &mut Module,
        cid: ClassId,
        prefix: &str,
        backing_sym: Sym,
        get_sym: Sym,
        set_sym: Sym,
    ) -> (FuncId, FuncId) {
        let (fg, bg) = add_js_fn(m, cid, &format!("get_{prefix}"), FunctionKind::Getter, 3);
        let pg_this = m.functions[fg.index()].params[2];
        let vg_back = emit_val(
            m,
            bg,
            Op::LoadProp {
                object: pg_this,
                name: backing_sym,
            },
        )
        .1;
        let vg_fn = emit_val(
            m,
            bg,
            Op::LoadProp {
                object: vg_back,
                name: get_sym,
            },
        )
        .1;
        let vg_ret = emit_val(
            m,
            bg,
            Op::Call {
                callee: vg_fn,
                this: Some(vg_back),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        )
        .1;
        emit_void(
            m,
            bg,
            Op::Return {
                value: Some(vg_ret),
            },
        );

        let (fs, bs) = add_js_fn(m, cid, &format!("set_{prefix}"), FunctionKind::Setter, 4);
        let ps_this = m.functions[fs.index()].params[2];
        let ps_val = m.functions[fs.index()].params[3];
        let vs_back = emit_val(
            m,
            bs,
            Op::LoadProp {
                object: ps_this,
                name: backing_sym,
            },
        )
        .1;
        let vs_fn = emit_val(
            m,
            bs,
            Op::LoadProp {
                object: vs_back,
                name: set_sym,
            },
        )
        .1;
        let _ = emit_val(
            m,
            bs,
            Op::Call {
                callee: vs_fn,
                this: Some(vs_back),
                args: vec![ps_val],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(m, bs, Op::Return { value: None });
        (fg, fs)
    }

    #[test]
    fn same_class_later_data_or_method_overwrites_inline_reactive_accessors_and_resolves_lit_null()
    {
        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        let s_get = m.sym.intern("get");
        let s_set = m.sym.intern("set");
        let s_data_prop = m.sym.intern("dataShadowed");
        let s_method_prop = m.sym.intern("methodShadowed");
        let s_null = m.sym.intern("null");
        let s_base_back_data = m.sym.intern("__baseDataShadowed");
        let s_base_back_method = m.sym.intern("__baseMethodShadowed");
        let s_sub_back_data = m.sym.intern("__subDataShadowed");
        let s_sub_back_method = m.sym.intern("__subMethodShadowed");
        let c_empty_obj = m.consts.push_object([]);
        let c_aff0 = m.consts.push(Const::MethodAffiliate(0));
        let c_aff1 = m.consts.push(Const::MethodAffiliate(1));

        // `BaseView extends ViewPU` defines reactive bridges on `dataShadowed` and
        // `methodShadowed`, plus a non-bridge getter on `"null"`.
        let (ctor_base, b_cbase) = add_js_fn(&mut m, cid, "BaseView", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_cbase, Op::Return { value: None });

        let (f_base_dg, f_base_ds) =
            add_bridge_getter_setter(&mut m, cid, "base_data", s_base_back_data, s_get, s_set);
        let (f_base_mg, f_base_ms) =
            add_bridge_getter_setter(&mut m, cid, "base_method", s_base_back_method, s_get, s_set);
        let (f_null_get, b_ng) = add_js_fn(&mut m, cid, "get_nullProp", FunctionKind::Getter, 3);
        let (site_null_obj, v_null_obj) =
            emit_val(&mut m, b_ng, Op::AllocObject { shape: c_empty_obj });
        emit_void(
            &mut m,
            b_ng,
            Op::Return {
                value: Some(v_null_obj),
            },
        );

        let c_k_data = m.consts.push(Const::String(s_data_prop));
        let c_k_method = m.consts.push(Const::String(s_method_prop));
        let c_k_null_str = m.consts.push(Const::String(s_null));
        let c_m_base_dg = m.consts.push(Const::MethodRef {
            func: f_base_dg,
            kind: LitMethodKind::Getter,
        });
        let c_m_base_ds = m.consts.push(Const::MethodRef {
            func: f_base_ds,
            kind: LitMethodKind::Setter,
        });
        let c_m_base_mg = m.consts.push(Const::MethodRef {
            func: f_base_mg,
            kind: LitMethodKind::Getter,
        });
        let c_m_base_ms = m.consts.push(Const::MethodRef {
            func: f_base_ms,
            kind: LitMethodKind::Setter,
        });
        let c_m_null_get = m.consts.push(Const::MethodRef {
            func: f_null_get,
            kind: LitMethodKind::Getter,
        });
        let c_ns_base = m.consts.push(Const::Int32(5));
        let base_members = m.consts.push_array(vec![
            c_k_data,
            c_m_base_dg,
            c_aff0,
            c_k_data,
            c_m_base_ds,
            c_aff1,
            c_k_method,
            c_m_base_mg,
            c_aff0,
            c_k_method,
            c_m_base_ms,
            c_aff1,
            c_k_null_str,
            c_m_null_get,
            c_aff0,
            c_ns_base,
        ]);

        // `SubView extends BaseView`:
        // 1) Declares reactive-bridge-shaped `getter` + `setter` on `dataShadowed`, then
        //    overwrites `dataShadowed` in the SAME buffer with `Const::Int32(7)`.
        // 2) Declares reactive-bridge-shaped `getter` on `methodShadowed`, then overwrites
        //    `methodShadowed` in the SAME buffer with a plain method `f_plain_override`.
        // 3) Declares `(Const::Null, Const::Int32(42))` which resolves via
        //    `erek_ir::query::resolve_const_prop_key` to `"null"` and shadows `BaseView`'s getter.
        let (ctor_sub, b_csub) = add_js_fn(&mut m, cid, "SubView", FunctionKind::Constructor, 3);
        let p_csub_fn = m.functions[ctor_sub.index()].params[0];
        let v_csub_this = emit_val(
            &mut m,
            b_csub,
            Op::Call {
                callee: p_csub_fn,
                this: None,
                args: Vec::new(),
                kind: CallKind::Super,
            },
        )
        .1;
        emit_void(
            &mut m,
            b_csub,
            Op::Return {
                value: Some(v_csub_this),
            },
        );

        let (f_sub_dg, f_sub_ds) =
            add_bridge_getter_setter(&mut m, cid, "sub_data", s_sub_back_data, s_get, s_set);
        let (f_sub_mg, _f_sub_ms) =
            add_bridge_getter_setter(&mut m, cid, "sub_method", s_sub_back_method, s_get, s_set);
        let (f_plain_override, b_po) =
            add_js_fn(&mut m, cid, "methodShadowed", FunctionKind::Function, 3);
        emit_void(&mut m, b_po, Op::Return { value: None });

        let c_m_sub_dg = m.consts.push(Const::MethodRef {
            func: f_sub_dg,
            kind: LitMethodKind::Getter,
        });
        let c_m_sub_ds = m.consts.push(Const::MethodRef {
            func: f_sub_ds,
            kind: LitMethodKind::Setter,
        });
        let c_v_seven = m.consts.push(Const::Int32(7));
        let c_m_sub_mg = m.consts.push(Const::MethodRef {
            func: f_sub_mg,
            kind: LitMethodKind::Getter,
        });
        let c_m_plain = m.consts.push(Const::MethodRef {
            func: f_plain_override,
            kind: LitMethodKind::Method,
        });
        let c_k_lit_null = m.consts.push(Const::Null);
        let c_v_forty_two = m.consts.push(Const::Int32(42));
        let c_ns_sub = m.consts.push(Const::Int32(6));

        let sub_members = m.consts.push_array(vec![
            c_k_data,
            c_m_sub_dg,
            c_aff0,
            c_k_data,
            c_m_sub_ds,
            c_aff1,
            c_k_data,
            c_v_seven,
            c_k_method,
            c_m_sub_mg,
            c_aff0,
            c_k_method,
            c_m_plain,
            c_aff0,
            c_k_lit_null,
            c_v_forty_two,
            c_ns_sub,
        ]);

        let (_, b_main) = add_js_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let s_view_pu = m.sym.intern("ViewPU");
        let view_pu = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_view_pu,
                default: None,
            },
        )
        .1;
        let (base_cls_site, base_cls_val) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_base,
                heritage: Some(view_pu),
                members: base_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let (sub_cls_site, sub_cls_val) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_sub,
                heritage: Some(base_cls_val),
                members: sub_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let sub_inst = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: sub_cls_val,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        )
        .1;
        let (load_null_iid, v_sub_null) = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: sub_inst,
                name: s_null,
            },
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());

        let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let reactive = build_ohos_reactive_index(&m, &links);

        // `BaseView` has active bridges on both properties and a non-bridge getter on `"null"`.
        assert!(reactive.bridge_for(base_cls_site, s_data_prop).is_some());
        assert!(reactive.bridge_for(base_cls_site, s_method_prop).is_some());
        assert_eq!(
            reactive.non_bridge_accessor_on(base_cls_site, false, s_null),
            Some(AccessorPair {
                getter: Some(f_null_get),
                setter: None,
            })
        );

        // `SubView` must expose zero stale `AttachedClassAccessor`s or `ReactiveAccessorBridge`s
        // for the overwritten properties, retain `own_non_bridge_inst_members` shadowing markers
        // so `BaseView`'s bridges do not leak through `bridge_for(sub_cls_site, ...)`, and
        // resolve `Const::Null` to `"null"`.
        assert!(
            reactive.accessors_of_class(sub_cls_site).is_empty(),
            "overwritten inline getters/setters must not emit stale AttachedClassAccessors"
        );
        assert!(
            !reactive
                .class_accessors
                .iter()
                .any(|a| a.class_site == sub_cls_site)
        );
        assert!(reactive.bridges_of_class(sub_cls_site).is_empty());
        assert!(reactive.bridge_for(sub_cls_site, s_data_prop).is_none());
        assert!(reactive.bridge_for(sub_cls_site, s_method_prop).is_none());
        assert!(reactive.has_own_non_bridge_inst_member(sub_cls_site, s_data_prop));
        assert!(reactive.has_own_non_bridge_inst_member(sub_cls_site, s_method_prop));
        assert!(reactive.has_own_non_bridge_inst_member(sub_cls_site, s_null));
        assert_eq!(
            resolve_class_member_key(&m, c_k_lit_null, None),
            ConstPropKey::Sym(s_null)
        );

        // Rung-2 PTA confirms `sub["null"]` does not invoke `BaseView`'s shadowed `"null"` getter.
        let pta_cfg = PtaConfig {
            reactive_model: Some(Arc::new(reactive)),
            canary_policy: OhosChannels::CANARY_POLICY,
            ..PtaConfig::default()
        };
        let base_cg =
            CallGraph::build_with_reactive(&m, &links, pta_cfg.reactive_model.as_ref().unwrap());
        let pta = analyze_with_links_and_roots(&m, &links, &base_cg, &pta_cfg, None);
        let PtaParts { tables, stats, .. } = pta.into_parts();
        assert!(!stats.capped);
        let oracle = Rung2AliasOracle::new(&m, tables, stats);
        assert!(
            !oracle
                .query(v_sub_null, load_null_iid)
                .sites
                .contains(site_null_obj),
            "Const::Null own instance data member must shadow BaseView `null` getter in PTA"
        );
    }

    #[test]
    fn opaque_vs_uninterned_scalar_keys_and_accessor_placeholder_preserve_soundness() {
        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        let s_get = m.sym.intern("get");
        let s_set = m.sym.intern("set");
        let s_one_dot_five = m.sym.intern("1.5");
        let s_kept = m.sym.intern("kept");
        let s_placeholder = m.sym.intern("withAccessorPlaceholder");
        let s_base_only = m.sym.intern("baseBridged");
        let s_back_15 = m.sym.intern("__back15");
        let s_back_kept = m.sym.intern("__backKept");
        let s_back_ph = m.sym.intern("__backPh");
        let s_back_base = m.sym.intern("__backBase");
        assert!(
            m.sym.lookup("88888").is_none(),
            "88888 must remain uninterned to exercise ConstPropKey::UninternedScalar"
        );

        let c_aff0 = m.consts.push(Const::MethodAffiliate(0));
        let c_aff1 = m.consts.push(Const::MethodAffiliate(1));
        let c_seven = m.consts.push(Const::Int32(7));
        let c_accessor_placeholder = m.consts.push(Const::AccessorPlaceholder);

        // 1. `StandaloneView extends ViewPU`:
        //    - `[String("1.5") -> bridge getter/setter, Number(1.5) -> Int32(7)]`
        //      (`Opaque` invalidates `"1.5"`'s earlier inline getter/setter and bridge)
        //    - `[String("kept") -> bridge getter/setter, Int32(88888) -> Int32(7)]`
        //      (`UninternedScalar` does NOT invalidate `"kept"`'s bridge)
        //    - `[String("withAccessorPlaceholder") -> bridge getter, AccessorPlaceholder]`
        //      (`AccessorPlaceholder` does NOT clear the preceding getter/bridge)
        let (ctor_standalone, b_cst) =
            add_js_fn(&mut m, cid, "StandaloneView", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_cst, Op::Return { value: None });

        let (f_15_g, f_15_s) =
            add_bridge_getter_setter(&mut m, cid, "p15", s_back_15, s_get, s_set);
        let (f_kept_g, f_kept_s) =
            add_bridge_getter_setter(&mut m, cid, "kept", s_back_kept, s_get, s_set);
        let (f_ph_g, _f_ph_s) =
            add_bridge_getter_setter(&mut m, cid, "ph", s_back_ph, s_get, s_set);

        let c_k_str_15 = m.consts.push(Const::String(s_one_dot_five));
        let c_k_num_15 = m.consts.push(Const::number(1.5));
        let c_k_kept = m.consts.push(Const::String(s_kept));
        let c_k_uninterned = m.consts.push(Const::Int32(88_888));
        let c_k_ph = m.consts.push(Const::String(s_placeholder));

        let c_m_15_g = m.consts.push(Const::MethodRef {
            func: f_15_g,
            kind: LitMethodKind::Getter,
        });
        let c_m_15_s = m.consts.push(Const::MethodRef {
            func: f_15_s,
            kind: LitMethodKind::Setter,
        });
        let c_m_kept_g = m.consts.push(Const::MethodRef {
            func: f_kept_g,
            kind: LitMethodKind::Getter,
        });
        let c_m_kept_s = m.consts.push(Const::MethodRef {
            func: f_kept_s,
            kind: LitMethodKind::Setter,
        });
        let c_m_ph_g = m.consts.push(Const::MethodRef {
            func: f_ph_g,
            kind: LitMethodKind::Getter,
        });
        let c_ns_standalone = m.consts.push(Const::Int32(8));
        let standalone_members = m.consts.push_array(vec![
            c_k_str_15,
            c_m_15_g,
            c_aff0,
            c_k_str_15,
            c_m_15_s,
            c_aff1,
            c_k_num_15,
            c_seven,
            c_k_kept,
            c_m_kept_g,
            c_aff0,
            c_k_kept,
            c_m_kept_s,
            c_aff1,
            c_k_uninterned,
            c_seven,
            c_k_ph,
            c_m_ph_g,
            c_aff0,
            c_k_ph,
            c_accessor_placeholder,
            c_ns_standalone,
        ]);

        // 2. `BaseView extends ViewPU` + `SubView extends BaseView`:
        //    `SubView` contains `Number(1.5) -> Int32(7)` (`ConstPropKey::Opaque`),
        //    which must populate `opaque_inst_member_classes` and block inheritance
        //    of `BaseView`'s `baseBridged` bridge via `bridge_for(sub_cls_site, s_base_only)`.
        let (ctor_base, b_cbase) = add_js_fn(&mut m, cid, "BaseView", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_cbase, Op::Return { value: None });
        let (f_base_g, f_base_s) =
            add_bridge_getter_setter(&mut m, cid, "baseOnly", s_back_base, s_get, s_set);
        let c_k_base_only = m.consts.push(Const::String(s_base_only));
        let c_m_base_g = m.consts.push(Const::MethodRef {
            func: f_base_g,
            kind: LitMethodKind::Getter,
        });
        let c_m_base_s = m.consts.push(Const::MethodRef {
            func: f_base_s,
            kind: LitMethodKind::Setter,
        });
        let c_ns_base = m.consts.push(Const::Int32(2));
        let base_members = m.consts.push_array(vec![
            c_k_base_only,
            c_m_base_g,
            c_aff0,
            c_k_base_only,
            c_m_base_s,
            c_aff1,
            c_ns_base,
        ]);

        let (ctor_sub, b_csub) = add_js_fn(&mut m, cid, "SubView", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_csub, Op::Return { value: None });
        let c_ns_sub = m.consts.push(Const::Int32(1));
        let sub_members = m.consts.push_array(vec![c_k_num_15, c_seven, c_ns_sub]);

        let (_, b_main) = add_js_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let s_view_pu = m.sym.intern("ViewPU");
        let view_pu = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_view_pu,
                default: None,
            },
        )
        .1;
        let (standalone_cls_site, _) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_standalone,
                heritage: Some(view_pu),
                members: standalone_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let (base_cls_site, base_cls_val) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_base,
                heritage: Some(view_pu),
                members: base_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let (sub_cls_site, _) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_sub,
                heritage: Some(base_cls_val),
                members: sub_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );

        // 3. `DynProtoView` & `CleanProtoView`:
        //    Attach a named accessor on `DynProtoView.prototype` via `DefineGetterSetterByValue`
        //    (`att_iid`), then execute `Op::StoreElem` on `DynProtoView.prototype`, verifying
        //    both `accessors_of_class(dyn_cls_site)` and `is_sealed_accessor_attach(att_iid)`
        //    are invalidated (whereas `CleanProtoView`'s `clean_att_iid` stays sealed).
        let (ctor_dyn, b_cdyn) =
            add_js_fn(&mut m, cid, "DynProtoView", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_cdyn, Op::Return { value: None });
        let (ctor_clean, b_cclean) =
            add_js_fn(&mut m, cid, "CleanProtoView", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_cclean, Op::Return { value: None });
        let (f_att_get, b_attg) = add_js_fn(&mut m, cid, "get_attProp", FunctionKind::Getter, 3);
        emit_void(&mut m, b_attg, Op::Return { value: None });

        let c_ns_zero = m.consts.push(Const::Int32(0));
        let empty_cls_members = m.consts.push_array(vec![c_ns_zero]);
        let s_prototype = m.sym.intern("prototype");
        let s_att_prop = m.sym.intern("attProp");
        let s_dyn_idx_global = m.sym.intern("dynIdxGlobal");
        let c_att_key = m.consts.push(Const::String(s_att_prop));
        let c_null = m.consts.push(Const::Null);
        let c_false = m.consts.push(Const::Bool(false));

        let (dyn_cls_site, dyn_cls_val) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_dyn,
                heritage: Some(view_pu),
                members: empty_cls_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let (_, clean_cls_val) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_clean,
                heritage: Some(view_pu),
                members: empty_cls_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let dyn_proto = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: dyn_cls_val,
                name: s_prototype,
            },
        )
        .1;
        let clean_proto = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: clean_cls_val,
                name: s_prototype,
            },
        )
        .1;
        let v_att_key = emit_val(&mut m, b_main, Op::LoadConst(c_att_key)).1;
        let v_null = emit_val(&mut m, b_main, Op::LoadConst(c_null)).1;
        let v_false = emit_val(&mut m, b_main, Op::LoadConst(c_false)).1;
        let v_att_getter = emit_val(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: f_att_get,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        )
        .1;
        let (clean_att_iid, _) = emit_val(
            &mut m,
            b_main,
            Op::DefineGetterSetterByValue {
                obj: clean_proto,
                key: v_att_key,
                getter: v_att_getter,
                setter: v_null,
                set_name: v_false,
            },
        );
        let (att_iid, _) = emit_val(
            &mut m,
            b_main,
            Op::DefineGetterSetterByValue {
                obj: dyn_proto,
                key: v_att_key,
                getter: v_att_getter,
                setter: v_null,
                set_name: v_false,
            },
        );
        let v_dyn_idx = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_dyn_idx_global,
                default: None,
            },
        )
        .1;
        emit_void(
            &mut m,
            b_main,
            Op::StoreElem {
                arr: dyn_proto,
                idx: v_dyn_idx,
                val: v_null,
                elem_ty: StaticElemTy::I32,
            },
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());
        assert_eq!(
            resolve_class_member_key(&m, c_k_num_15, None),
            ConstPropKey::Opaque
        );
        assert_eq!(
            resolve_class_member_key(&m, c_k_uninterned, None),
            ConstPropKey::UninternedScalar
        );

        let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let reactive = build_ohos_reactive_index(&m, &links);

        // `"1.5"` was declared before `Number(1.5)` (`Opaque`), so both its
        // `ReactiveAccessorBridge` and `AttachedClassAccessor` must be invalidated.
        assert!(
            reactive
                .bridge_for(standalone_cls_site, s_one_dot_five)
                .is_none()
        );
        assert!(
            !reactive
                .accessors_of_class(standalone_cls_site)
                .iter()
                .any(|a| a.prop == s_one_dot_five),
            "ConstPropKey::Opaque must invalidate earlier inline accessors on the same placement"
        );

        // `"kept"` was declared after `Number(1.5)` and followed by `Int32(88888)`
        // (`UninternedScalar`), so its bridge and accessor must remain intact.
        assert!(
            reactive.bridge_for(standalone_cls_site, s_kept).is_some(),
            "ConstPropKey::UninternedScalar must not invalidate preceding inline bridge"
        );
        assert!(
            reactive
                .accessors_of_class(standalone_cls_site)
                .iter()
                .any(|a| {
                    a.prop == s_kept && a.getter == Some(f_kept_g) && a.setter == Some(f_kept_s)
                })
        );

        // `[Getter, AccessorPlaceholder]` order must preserve the preceding getter and its bridge.
        assert!(
            reactive
                .bridge_for(standalone_cls_site, s_placeholder)
                .is_some(),
            "Const::AccessorPlaceholder must not wipe out preceding inline getter/bridge"
        );
        assert!(
            reactive
                .accessors_of_class(standalone_cls_site)
                .iter()
                .any(|a| a.prop == s_placeholder && a.getter == Some(f_ph_g))
        );

        // `SubView` is recorded in `opaque_inst_member_classes` (widening PTA via
        // `has_opaque_inst_member` / `may_override_inst_member`) while preserving
        // positive inherited `BaseView` bridge lookup.
        assert!(
            reactive
                .opaque_inst_member_classes
                .contains(&standalone_cls_site)
        );
        assert!(reactive.opaque_inst_member_classes.contains(&sub_cls_site));
        assert!(reactive.has_opaque_inst_member(sub_cls_site));
        assert!(reactive.may_override_inst_member(sub_cls_site, s_base_only));
        assert!(reactive.bridge_for(base_cls_site, s_base_only).is_some());
        assert!(
            reactive.bridge_for(sub_cls_site, s_base_only).is_some(),
            "opaque_inst_member_classes on SubView must preserve positive inherited bridge lookup while widening may_override_inst_member"
        );
        assert!(reactive.is_sealed_accessor_attach(clean_att_iid));
        assert!(
            !reactive.is_sealed_accessor_attach(att_iid),
            "dynamic write on Cls.prototype must unseal DefineGetterSetterByValue attach_inst without deleting AttachedClassAccessor"
        );
        assert_eq!(reactive.accessors_of_class(dyn_cls_site).len(), 1);
        assert!(reactive.has_opaque_inst_member(dyn_cls_site));
    }
}
