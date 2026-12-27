//! Differential equivalence (`dense` vs. `sparse`), budget-fallback, cooperative
//! cancellation, and 32-round `must_cls_carriers` truncation soundness tests for
//! [`super::compute_pta_unmodeled_reopened_calls`] and [`ClosedDispatchIndex`] (`#166`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use erek_ir::collections::BitSet;
use erek_ir::consts::{Const, ConstView};
use erek_ir::function::{Block, FunctionData, Inst, Value};
use erek_ir::module::{
    ClassData, ClassRole, EsModule, ExportDecl, FuncRole, FunctionKind, ImportDecl, Modifiers,
    ModuleRecord, ModuleRecordKind, ModuleRequest,
};
use erek_ir::op::{BinOp, CallKind, LexEnvKind, MemberAttrs, ModuleVarKind, PhiInput};
use erek_ir::ty::Ty;
use erek_ir::usedef::ModuleUses;
use erek_ir::verify::verify_module;
use erek_ir::{
    BlockId, ClassId, DefineClassData, EnvBase, FuncId, InstId, Module, Op, Sym, ValueDef, ValueId,
};

use super::{
    AffixTable, MAX_TRACKED_CONTAINER_ELEMS, SiteCalField, StaticDynKeyClassifier,
    callee_prop_load_with_uses, collect_excluded_key_syms, compute_pta_unmodeled_reopened_calls,
    correlated_dyn_prop_copy_src, inst_defined_func, inst_is_container_alloc_with_uses,
    inst_is_proto_owner, is_canonical_array_index_str, is_definitely_primitive_prop_key,
    is_initial_unsited_container_leaf, is_non_container_global_const_name,
    site_is_pta_unmodeled_unsealed_new, value_may_be_mutable_container_in,
};
use crate::callgraph::closed_dispatch::eval::{
    collect_func_global_obj_carriers, edge_is_pruned_exceptional, is_object_or_reflect_global,
    peel_closure_func_val,
};
use crate::callgraph::{
    CallGraph, ClosedDispatchBudget, ClosedDispatchIndex, ClosedDispatchOracle,
    ClosedDispatchStatus, NoAliasOracle,
};
use crate::control::CoroutineIndex;
use crate::dataflow::callable::{FuncBitSet, ParamBinding, classify_dyn_prop_key, param_binding};
use crate::dataflow::heap::{AllocSiteSet, FieldKey};
use crate::dataflow::ifds::CallGraphOracle;
use crate::dataflow::lex_env::StaticLexEnvIndex;
use crate::dataflow::pta::{
    PtaConfig, Rung2AliasOracle, analyze_with_links_and_roots, try_analyze_with_links_and_roots,
};
use crate::execution::{CancelToken, ExecutionError, SolverBudget};
use crate::module_link::{ModuleLinkTable, ModuleSlotRef};

type CallableSet = BTreeSet<(FuncId, bool)>;
type CsiteSet = BTreeSet<u32>;

#[derive(Clone, Default)]
struct DenseExcessArgTaint {
    tv: bool,
    ti: bool,
    tvc: bool,
    tic: bool,
    may_unsited_cont: bool,
    ns: BTreeSet<ClassId>,
    ns_conts: BTreeSet<ClassId>,
    elems: BTreeSet<ValueId>,
    callables: CallableSet,
    csites: CsiteSet,
    unsited_subsites: CsiteSet,
}

#[derive(Clone, Default)]
struct DenseValFacts {
    tv: bool,
    ti: bool,
    tvc: bool,
    tic: bool,
    may_unsited_cont: bool,
    ns: BTreeSet<ClassId>,
    nsc: BTreeSet<ClassId>,
    cals: CallableSet,
    ccals: CallableSet,
    csites_non_pta: CsiteSet,
    csites_pta: CsiteSet,
    unsited_subsites: CsiteSet,
    els: BTreeSet<ValueId>,
}

impl DenseValFacts {
    fn has_any(&self) -> bool {
        self.tv
            || self.ti
            || self.tvc
            || self.tic
            || self.may_unsited_cont
            || !self.ns.is_empty()
            || !self.nsc.is_empty()
            || !self.cals.is_empty()
            || !self.ccals.is_empty()
            || !self.csites_non_pta.is_empty()
            || !self.csites_pta.is_empty()
            || !self.unsited_subsites.is_empty()
            || !self.els.is_empty()
    }

    fn all_csites(&self) -> CsiteSet {
        let mut out = self.csites_non_pta.clone();
        out.extend(self.csites_pta.iter().copied());
        out
    }

    fn merge_from(&mut self, other: &Self) {
        self.tv |= other.tv;
        self.ti |= other.ti;
        self.tvc |= other.tvc;
        self.tic |= other.tic;
        self.may_unsited_cont |= other.may_unsited_cont;
        self.ns.extend(other.ns.iter().copied());
        self.nsc.extend(other.nsc.iter().copied());
        self.cals.extend(other.cals.iter().copied());
        self.ccals.extend(other.ccals.iter().copied());
        self.csites_non_pta
            .extend(other.csites_non_pta.iter().copied());
        self.csites_pta.extend(other.csites_pta.iter().copied());
        self.unsited_subsites
            .extend(other.unsited_subsites.iter().copied());
        self.els.extend(other.els.iter().copied());
    }
}

#[derive(Clone, Default)]
struct DenseDerefOut {
    cals: CallableSet,
    ccals: CallableSet,
    subsites: CsiteSet,
    unsited_subsites: CsiteSet,
}

fn extend_set<T: Ord + Copy>(dst: &mut BTreeSet<T>, src: &BTreeSet<T>) -> bool {
    let before = dst.len();
    dst.extend(src.iter().copied());
    dst.len() != before
}

#[inline]
fn dense_oracle_sites(
    oracle: &dyn ClosedDispatchOracle,
    v: ValueId,
    at_iid: InstId,
) -> Option<AllocSiteSet> {
    oracle
        .known_sites_ignoring_unknown(v, at_iid)
        .or_else(|| oracle.may_sites_at(v, at_iid))
        .filter(|sites| !sites.is_empty())
}

#[derive(Default)]
struct DenseLexBucket {
    tv: bool,
    ti: bool,
    tvc: bool,
    tic: bool,
    may_unsited_cont: bool,
    ns: BTreeSet<ClassId>,
    ns_conts: BTreeSet<ClassId>,
    callables: CallableSet,
    callable_conts: CallableSet,
    sites: CsiteSet,
    pta_sites: CsiteSet,
    unsited_subsites: CsiteSet,
    elems: BTreeSet<ValueId>,
}

impl DenseLexBucket {
    fn merge_from(&mut self, f: &DenseValFacts, fold_pta_into_sites: bool) -> bool {
        let mut ch = false;
        if f.tv && !self.tv {
            self.tv = true;
            ch = true;
        }
        if f.ti && !self.ti {
            self.ti = true;
            ch = true;
        }
        if f.tvc && !self.tvc {
            self.tvc = true;
            ch = true;
        }
        if f.tic && !self.tic {
            self.tic = true;
            ch = true;
        }
        if f.may_unsited_cont && !self.may_unsited_cont {
            self.may_unsited_cont = true;
            ch = true;
        }
        if !f.ns.is_empty() {
            ch |= extend_set(&mut self.ns, &f.ns);
        }
        if !f.nsc.is_empty() {
            ch |= extend_set(&mut self.ns_conts, &f.nsc);
        }
        if !f.cals.is_empty() {
            ch |= extend_set(&mut self.callables, &f.cals);
        }
        if !f.ccals.is_empty() {
            ch |= extend_set(&mut self.callable_conts, &f.ccals);
        }
        if !f.csites_non_pta.is_empty() {
            ch |= extend_set(&mut self.sites, &f.csites_non_pta);
        }
        if !f.csites_pta.is_empty() {
            let dst = if fold_pta_into_sites {
                &mut self.sites
            } else {
                &mut self.pta_sites
            };
            ch |= extend_set(dst, &f.csites_pta);
        }
        if !f.unsited_subsites.is_empty() {
            ch |= extend_set(&mut self.unsited_subsites, &f.unsited_subsites);
        }
        if !f.els.is_empty() {
            ch |= extend_set(&mut self.elems, &f.els);
        }
        ch
    }
}

struct DenseSiteState {
    is_whole_module_rung2: bool,
    b_internal: u32,
    internal_changed: bool,
    inst_to_direct_csite: Box<[u32]>,
    inst_to_proto_csite: Box<[u32]>,
    inst_to_lazy_ext_csite: Box<[u32]>,
    val_to_leaf_csite: HashMap<ValueId, u32>,
    direct_csite_to_proto_csite: Box<[u32]>,
    is_external_origin_csite: BitSet,
    ctor_proto_csites: Vec<CsiteSet>,
    proto_parents: Vec<CsiteSet>,
    own_copy_ancestors: Vec<CsiteSet>,
    unmodeled_copy_ancestors: Vec<CsiteSet>,
    csite_escaped_pta: BitSet,
    is_unsealed_new_site: BitSet,
    is_unsealed_new_csite: BitSet,
    val_rung2_may_complete: BitSet,
    val_rung2_pta_complete: BitSet,
    val_only_used_as_callee: BitSet,
    dead_param_vals: BitSet,
    dead_result_vals: BitSet,
    affix_table: AffixTable,
    may_be_unsited_container: BitSet,
    unsited_cont_carriers: HashSet<ValueId>,
    named_unsited_cont: HashSet<(u32, Sym)>,
    affix_unsited_cont: HashSet<(u32, u32)>,
    canonical_idx_unsited_cont: HashSet<u32>,
    idx_unsited_cont: HashSet<u32>,
    any_unsited_cont: HashSet<u32>,
    all_unsited_cont: HashSet<u32>,
    val_extra_sites: HashMap<ValueId, CsiteSet>,
    unsited_subsites: HashMap<ValueId, CsiteSet>,
    unsited_cals: HashMap<ValueId, CallableSet>,
    named_cals: HashMap<(u32, Sym), CallableSet>,
    named_ccals: HashMap<(u32, Sym), CallableSet>,
    named_subsites: HashMap<(u32, Sym), CsiteSet>,
    named_pta_subsites: HashMap<(u32, Sym), CsiteSet>,
    named_unsited_subsites: HashMap<(u32, Sym), CsiteSet>,
    affix_cals: HashMap<(u32, u32), CallableSet>,
    affix_ccals: HashMap<(u32, u32), CallableSet>,
    affix_subsites: HashMap<(u32, u32), CsiteSet>,
    affix_pta_subsites: HashMap<(u32, u32), CsiteSet>,
    affix_unsited_subsites: HashMap<(u32, u32), CsiteSet>,
    canonical_idx_cals: HashMap<u32, CallableSet>,
    canonical_idx_ccals: HashMap<u32, CallableSet>,
    canonical_idx_subsites: HashMap<u32, CsiteSet>,
    canonical_idx_pta_subsites: HashMap<u32, CsiteSet>,
    canonical_idx_unsited_subsites: HashMap<u32, CsiteSet>,
    idx_cals: HashMap<u32, CallableSet>,
    idx_ccals: HashMap<u32, CallableSet>,
    idx_subsites: HashMap<u32, CsiteSet>,
    idx_pta_subsites: HashMap<u32, CsiteSet>,
    idx_unsited_subsites: HashMap<u32, CsiteSet>,
    any_cals: HashMap<u32, CallableSet>,
    any_ccals: HashMap<u32, CallableSet>,
    any_subsites: HashMap<u32, CsiteSet>,
    any_pta_subsites: HashMap<u32, CsiteSet>,
    any_unsited_subsites: HashMap<u32, CsiteSet>,
    all_direct_cals: HashMap<u32, CallableSet>,
    all_direct_ccals: HashMap<u32, CallableSet>,
    all_subsites: HashMap<u32, CsiteSet>,
    all_pta_subsites: HashMap<u32, CsiteSet>,
    all_unsited_subsites: HashMap<u32, CsiteSet>,
}

impl DenseSiteState {
    fn mark_csites_escaped_pta(&mut self, csites: &CsiteSet) {
        let mut stack: Vec<u32> = csites
            .iter()
            .copied()
            .filter(|&cs| !self.csite_escaped_pta.contains(cs as usize))
            .collect();
        while let Some(cs) = stack.pop() {
            let idx = cs as usize;
            if !self.csite_escaped_pta.set(idx) {
                continue;
            }
            self.internal_changed = true;
            for &anc in &self.proto_parents[idx] {
                if !self.csite_escaped_pta.contains(anc as usize) {
                    stack.push(anc);
                }
            }
            for &anc in &self.own_copy_ancestors[idx] {
                if !self.csite_escaped_pta.contains(anc as usize) {
                    stack.push(anc);
                }
            }
        }
    }

    fn collect_all_child_descs(&self, seeds: &CsiteSet) -> CsiteSet {
        let mut out = seeds.clone();
        let mut stack: Vec<u32> = seeds.iter().copied().collect();
        while let Some(cur) = stack.pop() {
            for (ci, parents) in self.proto_parents.iter().enumerate() {
                let c = ci as u32;
                if parents.contains(&cur) && out.insert(c) {
                    stack.push(c);
                }
            }
            for (ci, ancs) in self.own_copy_ancestors.iter().enumerate() {
                let c = ci as u32;
                if ancs.contains(&cur) && out.insert(c) {
                    stack.push(c);
                }
            }
        }
        out
    }

    fn add_unmodeled_copy_ancestors(
        &mut self,
        dst_own: &CsiteSet,
        unmodeled_src: &CsiteSet,
    ) -> bool {
        if dst_own.is_empty() || unmodeled_src.is_empty() {
            return false;
        }
        let descs = self.collect_all_child_descs(dst_own);
        let mut ch = false;
        for desc in descs {
            for &anc in unmodeled_src {
                if desc != anc && self.unmodeled_copy_ancestors[desc as usize].insert(anc) {
                    ch = true;
                }
            }
        }
        ch
    }

    fn expand_unmodeled_copy_ancestors(&self, base: &CsiteSet) -> CsiteSet {
        let mut raw = CsiteSet::new();
        for &cs in base {
            raw.extend(self.unmodeled_copy_ancestors[cs as usize].iter().copied());
        }
        if raw.is_empty() {
            raw
        } else {
            self.expand_full_readable(&raw)
        }
    }

    fn add_proto_parent(&mut self, child_cs: u32, parent_cs: u32) -> bool {
        if child_cs == parent_cs {
            return false;
        }
        let mut ancs = self.proto_parents[parent_cs as usize].clone();
        ancs.insert(parent_cs);
        let mut descs = CsiteSet::from([child_cs]);
        for (ci, parents) in self.proto_parents.iter().enumerate() {
            if parents.contains(&child_cs) {
                descs.insert(ci as u32);
            }
        }
        let mut any_desc_escaped = false;
        let mut ch = false;
        for &desc in &descs {
            if self.csite_escaped_pta.contains(desc as usize) {
                any_desc_escaped = true;
            }
            for &anc in &ancs {
                if desc != anc && self.proto_parents[desc as usize].insert(anc) {
                    ch = true;
                }
            }
        }
        if any_desc_escaped {
            self.mark_csites_escaped_pta(&ancs);
        }
        if self.is_whole_module_rung2 {
            let mut direct_ancs = CsiteSet::new();
            for &anc in &ancs {
                if anc < self.b_internal {
                    direct_ancs.insert(anc);
                }
                direct_ancs.extend(self.unmodeled_copy_ancestors[anc as usize].iter().copied());
            }
            if !direct_ancs.is_empty() {
                let expanded_direct = self.expand_full_readable(&direct_ancs);
                ch |= self.add_unmodeled_copy_ancestors(&descs, &expanded_direct);
            }
        }
        ch
    }

    fn add_own_copy_parents(&mut self, dst_own: &CsiteSet, src_readable: &CsiteSet) -> bool {
        if dst_own.is_empty() || src_readable.is_empty() {
            return false;
        }
        let mut descs = dst_own.clone();
        for (ci, ancs) in self.own_copy_ancestors.iter().enumerate() {
            if dst_own.iter().any(|d| ancs.contains(d)) {
                descs.insert(ci as u32);
            }
        }
        let mut any_desc_escaped = false;
        let mut ch = false;
        for &desc in &descs {
            if self.csite_escaped_pta.contains(desc as usize) {
                any_desc_escaped = true;
            }
            for &anc in src_readable {
                if desc != anc && self.own_copy_ancestors[desc as usize].insert(anc) {
                    ch = true;
                }
            }
        }
        if any_desc_escaped {
            self.mark_csites_escaped_pta(src_readable);
        }
        let inherited = self.expand_unmodeled_copy_ancestors(src_readable);
        if !inherited.is_empty() {
            ch |= self.add_unmodeled_copy_ancestors(&descs, &inherited);
        }
        ch
    }

    fn local_direct_csite_of_root(&self, module: &Module, pv: ValueId) -> Option<u32> {
        match module.value(pv).map(|val| val.def) {
            Some(ValueDef::Inst(di)) => {
                let cs = self.inst_to_direct_csite[di.index()];
                (cs != u32::MAX).then_some(cs)
            }
            Some(ValueDef::Param(_) | ValueDef::ExceptionParam(_)) => {
                self.val_to_leaf_csite.get(&pv).copied()
            }
            _ => None,
        }
    }

    fn map_alloc_sites_to_csites(&self, sites: Option<&AllocSiteSet>) -> CsiteSet {
        let mut out = CsiteSet::new();
        if let Some(ss) = sites {
            for s in ss.iter() {
                let cs = self.inst_to_direct_csite[s.index()];
                if cs != u32::MAX {
                    out.insert(cs);
                }
            }
        }
        out
    }

    fn own_csites_split(
        &self,
        module: &Module,
        uses: &ModuleUses,
        oracle: &dyn ClosedDispatchOracle,
        v: ValueId,
        at_iid: InstId,
    ) -> (CsiteSet, CsiteSet) {
        let pv = uses.mov_root(v);
        let mut non_pta = CsiteSet::new();
        let mut pta = CsiteSet::new();
        let ora = dense_oracle_sites(oracle, v, at_iid);
        let ora_mapped = self.map_alloc_sites_to_csites(ora.as_ref());
        if let Some(ex) = self.val_extra_sites.get(&v) {
            non_pta.extend(ex.iter().copied());
        }
        if pv != v
            && let Some(ex) = self.val_extra_sites.get(&pv)
        {
            non_pta.extend(ex.iter().copied());
        }
        if let Some(cs) = self.local_direct_csite_of_root(module, pv)
            && !ora_mapped.contains(&cs)
        {
            non_pta.insert(cs);
        }
        if self.is_whole_module_rung2 && !self.val_rung2_pta_complete.contains(v.index()) {
            non_pta.extend(ora_mapped);
        } else {
            for cs in ora_mapped {
                if !non_pta.contains(&cs) {
                    pta.insert(cs);
                }
            }
        }
        (non_pta, pta)
    }

    fn own_csites(
        &self,
        module: &Module,
        uses: &ModuleUses,
        oracle: &dyn ClosedDispatchOracle,
        v: ValueId,
        at_iid: InstId,
    ) -> CsiteSet {
        let (mut non_pta, pta) = self.own_csites_split(module, uses, oracle, v, at_iid);
        non_pta.extend(pta);
        non_pta
    }

    fn expand_with_proto(&self, own: &CsiteSet) -> CsiteSet {
        let mut out = own.clone();
        for &cs in own {
            out.extend(self.proto_parents[cs as usize].iter().copied());
        }
        out
    }

    fn expand_own_readable(&self, base: &CsiteSet) -> CsiteSet {
        let mut out = base.clone();
        for &cs in base {
            out.extend(self.own_copy_ancestors[cs as usize].iter().copied());
        }
        out
    }

    fn expand_full_readable(&self, own: &CsiteSet) -> CsiteSet {
        let with_proto = self.expand_with_proto(own);
        self.expand_own_readable(&with_proto)
    }

    fn own_readable_csites(
        &self,
        module: &Module,
        uses: &ModuleUses,
        oracle: &dyn ClosedDispatchOracle,
        v: ValueId,
        at_iid: InstId,
    ) -> CsiteSet {
        let own = self.own_csites(module, uses, oracle, v, at_iid);
        self.expand_own_readable(&own)
    }

    fn read_csites(
        &self,
        module: &Module,
        uses: &ModuleUses,
        oracle: &dyn ClosedDispatchOracle,
        v: ValueId,
        at_iid: InstId,
    ) -> CsiteSet {
        let own = self.own_csites(module, uses, oracle, v, at_iid);
        self.expand_full_readable(&own)
    }

    fn has_may_unsited_cont(&self, uses: &ModuleUses, v: ValueId) -> bool {
        let pv = uses.mov_root(v);
        self.may_be_unsited_container.contains(v.index())
            || self.may_be_unsited_container.contains(pv.index())
    }

    fn mark_may_unsited_cont(&mut self, v: ValueId) -> bool {
        if self.val_only_used_as_callee.contains(v.index()) {
            return false;
        }
        self.may_be_unsited_container.set(v.index())
    }

    fn mark_may_unsited_cont_with_root(&mut self, uses: &ModuleUses, v: ValueId) -> bool {
        let mut ch = self.mark_may_unsited_cont(v);
        let pv = uses.mov_root(v);
        if pv != v {
            ch |= self.mark_may_unsited_cont(pv);
        }
        ch
    }

    fn extend_csite_unsited_cont(&mut self, module: &Module, cs: u32, field: SiteCalField) -> bool {
        let mut ch = false;
        match field {
            SiteCalField::Named(sym) => {
                ch |= self.named_unsited_cont.insert((cs, sym));
                if module
                    .sym
                    .resolve(sym)
                    .is_some_and(is_canonical_array_index_str)
                {
                    ch |= self.canonical_idx_unsited_cont.insert(cs);
                }
                ch |= self.all_unsited_cont.insert(cs);
            }
            SiteCalField::Affix(aid) => {
                ch |= self.affix_unsited_cont.insert((cs, aid));
                if self.affix_table.may_be_canonical_index(aid) {
                    ch |= self.canonical_idx_unsited_cont.insert(cs);
                }
                ch |= self.all_unsited_cont.insert(cs);
            }
            SiteCalField::Index => {
                ch |= self.idx_unsited_cont.insert(cs);
                ch |= self.all_unsited_cont.insert(cs);
            }
            SiteCalField::Any => {
                ch |= self.any_unsited_cont.insert(cs);
                ch |= self.all_unsited_cont.insert(cs);
            }
        }
        ch
    }

    fn mark_unsited_cont_in_container_field(
        &mut self,
        module: &Module,
        uses: &ModuleUses,
        oracle: &dyn ClosedDispatchOracle,
        v: ValueId,
        field: SiteCalField,
        at_iid: InstId,
    ) -> bool {
        let mut ch = false;
        for cs in self.own_csites(module, uses, oracle, v, at_iid) {
            ch |= self.extend_csite_unsited_cont(module, cs, field);
        }
        if self.has_may_unsited_cont(uses, v) {
            ch |= self.unsited_cont_carriers.insert(v);
            ch |= self.unsited_cont_carriers.insert(uses.mov_root(v));
        }
        ch
    }

    fn csite_has_unsited_cont(&mut self, module: &Module, cs: u32, field: SiteCalField) -> bool {
        match field {
            SiteCalField::Named(sym) => {
                if self.named_unsited_cont.contains(&(cs, sym))
                    || self.any_unsited_cont.contains(&cs)
                    || (module
                        .sym
                        .resolve(sym)
                        .is_some_and(is_canonical_array_index_str)
                        && self.idx_unsited_cont.contains(&cs))
                {
                    return true;
                }
                self.affix_table
                    .matching_affixes_for_sym(module, sym)
                    .iter()
                    .any(|&aid| self.affix_unsited_cont.contains(&(cs, aid)))
            }
            SiteCalField::Affix(aid) => {
                if self.any_unsited_cont.contains(&cs)
                    || (self.affix_table.may_be_canonical_index(aid)
                        && self.idx_unsited_cont.contains(&cs))
                    || self
                        .affix_table
                        .compatible_with(aid)
                        .iter()
                        .any(|&caid| self.affix_unsited_cont.contains(&(cs, caid)))
                {
                    return true;
                }
                let syms: Vec<Sym> = self
                    .named_unsited_cont
                    .iter()
                    .filter_map(|&(c, s)| (c == cs).then_some(s))
                    .collect();
                syms.into_iter().any(|sym| {
                    self.affix_table
                        .matching_affixes_for_sym(module, sym)
                        .contains(&aid)
                })
            }
            SiteCalField::Index => {
                self.idx_unsited_cont.contains(&cs)
                    || self.canonical_idx_unsited_cont.contains(&cs)
                    || self.any_unsited_cont.contains(&cs)
            }
            SiteCalField::Any => self.all_unsited_cont.contains(&cs),
        }
    }

    fn is_unsited_cont_in_container_field(
        &mut self,
        module: &Module,
        uses: &ModuleUses,
        oracle: &dyn ClosedDispatchOracle,
        v: ValueId,
        field: SiteCalField,
        at_iid: InstId,
    ) -> bool {
        let pv = uses.mov_root(v);
        if self.unsited_cont_carriers.contains(&v) || self.unsited_cont_carriers.contains(&pv) {
            return true;
        }
        let csites = self.read_csites(module, uses, oracle, v, at_iid);
        csites
            .into_iter()
            .any(|cs| self.csite_has_unsited_cont(module, cs, field))
    }

    fn extend_val_extra_sites_filtered(
        &mut self,
        module: &Module,
        uses: &ModuleUses,
        oracle: &dyn ClosedDispatchOracle,
        dst: ValueId,
        incoming: &CsiteSet,
    ) -> bool {
        if incoming.is_empty()
            || self.dead_param_vals.contains(dst.index())
            || self.dead_result_vals.contains(dst.index())
            || self.val_only_used_as_callee.contains(dst.index())
        {
            return false;
        }
        let pd = uses.mov_root(dst);
        let dst_lcs = self.local_direct_csite_of_root(module, pd);
        let probe = uses
            .all_user_insts(dst)
            .first()
            .copied()
            .unwrap_or(InstId::new(0));
        let dst_ora = dense_oracle_sites(oracle, dst, probe);
        let dst_ora_csites = self.map_alloc_sites_to_csites(dst_ora.as_ref());
        let mut ch = false;
        for &cs in incoming {
            if Some(cs) == dst_lcs || dst_ora_csites.contains(&cs) {
                continue;
            }
            ch |= self.val_extra_sites.entry(dst).or_default().insert(cs);
        }
        ch
    }

    fn mark_single_ccals(&mut self, x: ValueId, cals: &CallableSet) -> bool {
        if cals.is_empty() {
            return false;
        }
        extend_set(self.unsited_cals.entry(x).or_default(), cals)
    }

    fn mark_ccals_carrier(&mut self, uses: &ModuleUses, v: ValueId, cals: &CallableSet) -> bool {
        if cals.is_empty() {
            return false;
        }
        let mut ch = self.mark_single_ccals(v, cals);
        let pv = uses.mov_root(v);
        if pv != v {
            ch |= self.mark_single_ccals(pv, cals);
        }
        ch
    }

    fn mark_single_unsited_subsites(&mut self, x: ValueId, subs: &CsiteSet) -> bool {
        if subs.is_empty() {
            return false;
        }
        extend_set(self.unsited_subsites.entry(x).or_default(), subs)
    }

    fn mark_unsited_subsites_carrier(
        &mut self,
        uses: &ModuleUses,
        v: ValueId,
        subs: &CsiteSet,
    ) -> bool {
        if subs.is_empty() {
            return false;
        }
        let mut ch = self.mark_single_unsited_subsites(v, subs);
        let pv = uses.mov_root(v);
        if pv != v {
            ch |= self.mark_single_unsited_subsites(pv, subs);
        }
        ch
    }

    fn unsited_cals_of(&self, uses: &ModuleUses, v: ValueId) -> CallableSet {
        let mut out = CallableSet::new();
        if let Some(s) = self.unsited_cals.get(&v) {
            out.extend(s.iter().copied());
        }
        let pv = uses.mov_root(v);
        if pv != v
            && let Some(s) = self.unsited_cals.get(&pv)
        {
            out.extend(s.iter().copied());
        }
        out
    }

    fn unsited_subsites_of(&self, uses: &ModuleUses, v: ValueId) -> CsiteSet {
        let mut out = CsiteSet::new();
        if let Some(s) = self.unsited_subsites.get(&v) {
            out.extend(s.iter().copied());
        }
        let pv = uses.mov_root(v);
        if pv != v
            && let Some(s) = self.unsited_subsites.get(&pv)
        {
            out.extend(s.iter().copied());
        }
        out
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dense test reference mirrors FieldPayload components explicitly"
    )]
    fn extend_csite_field(
        &mut self,
        module: &Module,
        cs: u32,
        field: SiteCalField,
        cals: &CallableSet,
        ccals: &CallableSet,
        subsites: &CsiteSet,
        unsited_subsites: &CsiteSet,
    ) -> bool {
        if cals.is_empty() && ccals.is_empty() && subsites.is_empty() && unsited_subsites.is_empty()
        {
            return false;
        }
        let mut ch = false;
        match field {
            SiteCalField::Named(sym) => {
                let is_canon_idx = module
                    .sym
                    .resolve(sym)
                    .is_some_and(is_canonical_array_index_str);
                if !cals.is_empty() {
                    ch |= extend_set(self.named_cals.entry((cs, sym)).or_default(), cals);
                    if is_canon_idx {
                        ch |= extend_set(self.canonical_idx_cals.entry(cs).or_default(), cals);
                    }
                    ch |= extend_set(self.all_direct_cals.entry(cs).or_default(), cals);
                }
                if !ccals.is_empty() {
                    ch |= extend_set(self.named_ccals.entry((cs, sym)).or_default(), ccals);
                    if is_canon_idx {
                        ch |= extend_set(self.canonical_idx_ccals.entry(cs).or_default(), ccals);
                    }
                    ch |= extend_set(self.all_direct_cals.entry(cs).or_default(), ccals);
                    ch |= extend_set(self.all_direct_ccals.entry(cs).or_default(), ccals);
                }
                if !subsites.is_empty() {
                    ch |= extend_set(self.named_subsites.entry((cs, sym)).or_default(), subsites);
                    if is_canon_idx {
                        ch |= extend_set(
                            self.canonical_idx_subsites.entry(cs).or_default(),
                            subsites,
                        );
                    }
                    ch |= extend_set(self.all_subsites.entry(cs).or_default(), subsites);
                }
                if !unsited_subsites.is_empty() {
                    ch |= extend_set(
                        self.named_unsited_subsites.entry((cs, sym)).or_default(),
                        unsited_subsites,
                    );
                    if is_canon_idx {
                        ch |= extend_set(
                            self.canonical_idx_unsited_subsites.entry(cs).or_default(),
                            unsited_subsites,
                        );
                    }
                    ch |= extend_set(
                        self.all_unsited_subsites.entry(cs).or_default(),
                        unsited_subsites,
                    );
                }
            }
            SiteCalField::Affix(aid) => {
                let may_idx = self.affix_table.may_be_canonical_index(aid);
                if !cals.is_empty() {
                    ch |= extend_set(self.affix_cals.entry((cs, aid)).or_default(), cals);
                    if may_idx {
                        ch |= extend_set(self.canonical_idx_cals.entry(cs).or_default(), cals);
                    }
                    ch |= extend_set(self.all_direct_cals.entry(cs).or_default(), cals);
                }
                if !ccals.is_empty() {
                    ch |= extend_set(self.affix_ccals.entry((cs, aid)).or_default(), ccals);
                    if may_idx {
                        ch |= extend_set(self.canonical_idx_cals.entry(cs).or_default(), ccals);
                        ch |= extend_set(self.canonical_idx_ccals.entry(cs).or_default(), ccals);
                    }
                    ch |= extend_set(self.all_direct_cals.entry(cs).or_default(), ccals);
                    ch |= extend_set(self.all_direct_ccals.entry(cs).or_default(), ccals);
                }
                if !subsites.is_empty() {
                    ch |= extend_set(self.affix_subsites.entry((cs, aid)).or_default(), subsites);
                    if may_idx {
                        ch |= extend_set(
                            self.canonical_idx_subsites.entry(cs).or_default(),
                            subsites,
                        );
                    }
                    ch |= extend_set(self.all_subsites.entry(cs).or_default(), subsites);
                }
                if !unsited_subsites.is_empty() {
                    ch |= extend_set(
                        self.affix_unsited_subsites.entry((cs, aid)).or_default(),
                        unsited_subsites,
                    );
                    if may_idx {
                        ch |= extend_set(
                            self.canonical_idx_unsited_subsites.entry(cs).or_default(),
                            unsited_subsites,
                        );
                    }
                    ch |= extend_set(
                        self.all_unsited_subsites.entry(cs).or_default(),
                        unsited_subsites,
                    );
                }
            }
            SiteCalField::Index => {
                if !cals.is_empty() {
                    ch |= extend_set(self.idx_cals.entry(cs).or_default(), cals);
                    ch |= extend_set(self.all_direct_cals.entry(cs).or_default(), cals);
                }
                if !ccals.is_empty() {
                    ch |= extend_set(self.idx_ccals.entry(cs).or_default(), ccals);
                    ch |= extend_set(self.all_direct_cals.entry(cs).or_default(), ccals);
                    ch |= extend_set(self.all_direct_ccals.entry(cs).or_default(), ccals);
                }
                if !subsites.is_empty() {
                    ch |= extend_set(self.idx_subsites.entry(cs).or_default(), subsites);
                    ch |= extend_set(self.all_subsites.entry(cs).or_default(), subsites);
                }
                if !unsited_subsites.is_empty() {
                    ch |= extend_set(
                        self.idx_unsited_subsites.entry(cs).or_default(),
                        unsited_subsites,
                    );
                    ch |= extend_set(
                        self.all_unsited_subsites.entry(cs).or_default(),
                        unsited_subsites,
                    );
                }
            }
            SiteCalField::Any => {
                if !cals.is_empty() {
                    ch |= extend_set(self.any_cals.entry(cs).or_default(), cals);
                    ch |= extend_set(self.all_direct_cals.entry(cs).or_default(), cals);
                }
                if !ccals.is_empty() {
                    ch |= extend_set(self.any_ccals.entry(cs).or_default(), ccals);
                    ch |= extend_set(self.all_direct_cals.entry(cs).or_default(), ccals);
                    ch |= extend_set(self.all_direct_ccals.entry(cs).or_default(), ccals);
                }
                if !subsites.is_empty() {
                    ch |= extend_set(self.any_subsites.entry(cs).or_default(), subsites);
                    ch |= extend_set(self.all_subsites.entry(cs).or_default(), subsites);
                }
                if !unsited_subsites.is_empty() {
                    ch |= extend_set(
                        self.any_unsited_subsites.entry(cs).or_default(),
                        unsited_subsites,
                    );
                    ch |= extend_set(
                        self.all_unsited_subsites.entry(cs).or_default(),
                        unsited_subsites,
                    );
                }
            }
        }
        ch
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors ReopenSolver::write_container_field directly in dense reference"
    )]
    fn write_container_field(
        &mut self,
        module: &Module,
        uses: &ModuleUses,
        oracle: &dyn ClosedDispatchOracle,
        obj: ValueId,
        at_iid: InstId,
        field: SiteCalField,
        cals: &CallableSet,
        ccals: &CallableSet,
        subsites: &CsiteSet,
        unsited_subsites: &CsiteSet,
    ) -> bool {
        let mut ch = false;
        if let SiteCalField::Named(sym) = field
            && module.sym.resolve(sym) == Some("prototype")
            && !subsites.is_empty()
        {
            for cs_cls in self.own_csites(module, uses, oracle, obj, at_iid) {
                let ps = self.direct_csite_to_proto_csite[cs_cls as usize];
                if ps != u32::MAX {
                    for &cs_proto_val in subsites {
                        ch |= self.add_proto_parent(ps, cs_proto_val);
                    }
                }
            }
        }
        if cals.is_empty() && ccals.is_empty() && subsites.is_empty() && unsited_subsites.is_empty()
        {
            return ch;
        }
        for cs in self.own_csites(module, uses, oracle, obj, at_iid) {
            ch |=
                self.extend_csite_field(module, cs, field, cals, ccals, subsites, unsited_subsites);
        }
        if self.has_may_unsited_cont(uses, obj) {
            ch |= self.mark_ccals_carrier(uses, obj, cals);
            ch |= self.mark_ccals_carrier(uses, obj, ccals);
            ch |= self.mark_unsited_subsites_carrier(uses, obj, subsites);
            ch |= self.mark_unsited_subsites_carrier(uses, obj, unsited_subsites);
        }
        ch
    }

    fn extend_csite_pta_subsites(
        &mut self,
        module: &Module,
        cs: u32,
        field: SiteCalField,
        subsites: &CsiteSet,
    ) -> bool {
        if subsites.is_empty() {
            return false;
        }
        let mut ch = false;
        match field {
            SiteCalField::Named(sym) => {
                let is_canon_idx = module
                    .sym
                    .resolve(sym)
                    .is_some_and(is_canonical_array_index_str);
                ch |= extend_set(
                    self.named_pta_subsites.entry((cs, sym)).or_default(),
                    subsites,
                );
                if is_canon_idx {
                    ch |= extend_set(
                        self.canonical_idx_pta_subsites.entry(cs).or_default(),
                        subsites,
                    );
                }
                ch |= extend_set(self.all_pta_subsites.entry(cs).or_default(), subsites);
            }
            SiteCalField::Affix(aid) => {
                let may_idx = self.affix_table.may_be_canonical_index(aid);
                ch |= extend_set(
                    self.affix_pta_subsites.entry((cs, aid)).or_default(),
                    subsites,
                );
                if may_idx {
                    ch |= extend_set(
                        self.canonical_idx_pta_subsites.entry(cs).or_default(),
                        subsites,
                    );
                }
                ch |= extend_set(self.all_pta_subsites.entry(cs).or_default(), subsites);
            }
            SiteCalField::Index => {
                ch |= extend_set(self.idx_pta_subsites.entry(cs).or_default(), subsites);
                ch |= extend_set(self.all_pta_subsites.entry(cs).or_default(), subsites);
            }
            SiteCalField::Any => {
                ch |= extend_set(self.any_pta_subsites.entry(cs).or_default(), subsites);
                ch |= extend_set(self.all_pta_subsites.entry(cs).or_default(), subsites);
            }
        }
        ch
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors ReopenSolver::write_container_field_split in dense reference"
    )]
    fn write_container_field_split(
        &mut self,
        module: &Module,
        uses: &ModuleUses,
        oracle: &dyn ClosedDispatchOracle,
        obj: ValueId,
        val: ValueId,
        at_iid: InstId,
        field: SiteCalField,
        f: &DenseValFacts,
    ) -> bool {
        let is_proto_field = matches!(field, SiteCalField::Named(sym) if module.sym.resolve(sym) == Some("prototype"));
        if is_proto_field
            || !self.is_whole_module_rung2
            || !self.val_rung2_pta_complete.contains(obj.index())
            || !self.val_rung2_pta_complete.contains(val.index())
        {
            let val_cs = f.all_csites();
            return self.write_container_field(
                module,
                uses,
                oracle,
                obj,
                at_iid,
                field,
                &f.cals,
                &f.ccals,
                &val_cs,
                &f.unsited_subsites,
            );
        }
        let mut ch = false;
        let (obj_non_pta, obj_pta) = self.own_csites_split(module, uses, oracle, obj, at_iid);
        let has_unsited_obj = self.has_may_unsited_cont(uses, obj);
        if !obj_non_pta.is_empty() || has_unsited_obj {
            let all_cs = f.all_csites();
            for &cs in &obj_non_pta {
                ch |= self.extend_csite_field(
                    module,
                    cs,
                    field,
                    &f.cals,
                    &f.ccals,
                    &all_cs,
                    &f.unsited_subsites,
                );
            }
            if has_unsited_obj {
                ch |= self.mark_ccals_carrier(uses, obj, &f.cals);
                ch |= self.mark_ccals_carrier(uses, obj, &f.ccals);
                ch |= self.mark_unsited_subsites_carrier(uses, obj, &all_cs);
                ch |= self.mark_unsited_subsites_carrier(uses, obj, &f.unsited_subsites);
            }
        }
        for &cs in &obj_pta {
            ch |= self.extend_csite_field(
                module,
                cs,
                field,
                &f.cals,
                &f.ccals,
                &f.csites_non_pta,
                &f.unsited_subsites,
            );
            if !f.csites_pta.is_empty() && self.csite_escaped_pta.contains(cs as usize) {
                ch |= self.extend_csite_pta_subsites(module, cs, field, &f.csites_pta);
            }
        }
        ch
    }

    fn deref_csites(
        &mut self,
        module: &Module,
        csites: &CsiteSet,
        field: SiteCalField,
        out: DenseDerefOut,
    ) -> DenseDerefOut {
        self.deref_csites_with_pta(module, csites, true, Some(csites), field, out)
    }

    fn deref_csites_with_pta(
        &mut self,
        module: &Module,
        csites: &CsiteSet,
        need_subsites: bool,
        pta_subsite_csites: Option<&CsiteSet>,
        field: SiteCalField,
        mut out: DenseDerefOut,
    ) -> DenseDerefOut {
        if csites.is_empty() {
            return out;
        }
        let pta_esc_opt = pta_subsite_csites
            .filter(|_| need_subsites)
            .filter(|s| !s.is_empty());
        if let Some(esc) = pta_esc_opt {
            self.mark_csites_escaped_pta(esc);
        }
        let is_canon_idx = match field {
            SiteCalField::Named(sym) => module
                .sym
                .resolve(sym)
                .is_some_and(is_canonical_array_index_str),
            SiteCalField::Affix(aid) => self.affix_table.may_be_canonical_index(aid),
            SiteCalField::Index | SiteCalField::Any => false,
        };
        let sym_affixes: Vec<u32> = match field {
            SiteCalField::Named(sym) => self
                .affix_table
                .matching_affixes_for_sym(module, sym)
                .to_vec(),
            _ => Vec::new(),
        };
        let compat_affixes: Vec<u32> = match field {
            SiteCalField::Affix(aid) => self.affix_table.compatible_with(aid).to_vec(),
            _ => Vec::new(),
        };
        let mut written_syms: BTreeSet<Sym> = BTreeSet::new();
        if let SiteCalField::Affix(aid) = field {
            let mut cand_syms: BTreeSet<Sym> = BTreeSet::new();
            for &(cs, s) in self.named_cals.keys() {
                if csites.contains(&cs) {
                    cand_syms.insert(s);
                }
            }
            for &(cs, s) in self.named_ccals.keys() {
                if csites.contains(&cs) {
                    cand_syms.insert(s);
                }
            }
            for &(cs, s) in self.named_subsites.keys() {
                if csites.contains(&cs) {
                    cand_syms.insert(s);
                }
            }
            for &(cs, s) in self.named_pta_subsites.keys() {
                if csites.contains(&cs) {
                    cand_syms.insert(s);
                }
            }
            for &(cs, s) in self.named_unsited_subsites.keys() {
                if csites.contains(&cs) {
                    cand_syms.insert(s);
                }
            }
            for sym in cand_syms {
                if self
                    .affix_table
                    .matching_affixes_for_sym(module, sym)
                    .contains(&aid)
                {
                    written_syms.insert(sym);
                }
            }
        }
        for &cs in csites {
            match field {
                SiteCalField::Named(sym) => {
                    if let Some(c) = self.named_cals.get(&(cs, sym)) {
                        out.cals.extend(c.iter().copied());
                    }
                    if let Some(c) = self.named_ccals.get(&(cs, sym)) {
                        out.cals.extend(c.iter().copied());
                        out.ccals.extend(c.iter().copied());
                    }
                    if let Some(s) = self.named_subsites.get(&(cs, sym)) {
                        out.subsites.extend(s.iter().copied());
                    }
                    if let Some(s) = self.named_unsited_subsites.get(&(cs, sym)) {
                        out.unsited_subsites.extend(s.iter().copied());
                    }
                    for &aid in &sym_affixes {
                        if let Some(c) = self.affix_cals.get(&(cs, aid)) {
                            out.cals.extend(c.iter().copied());
                        }
                        if let Some(c) = self.affix_ccals.get(&(cs, aid)) {
                            out.cals.extend(c.iter().copied());
                            out.ccals.extend(c.iter().copied());
                        }
                        if let Some(s) = self.affix_subsites.get(&(cs, aid)) {
                            out.subsites.extend(s.iter().copied());
                        }
                        if let Some(s) = self.affix_unsited_subsites.get(&(cs, aid)) {
                            out.unsited_subsites.extend(s.iter().copied());
                        }
                    }
                    if let Some(c) = self.any_cals.get(&cs) {
                        out.cals.extend(c.iter().copied());
                    }
                    if let Some(c) = self.any_ccals.get(&cs) {
                        out.cals.extend(c.iter().copied());
                        out.ccals.extend(c.iter().copied());
                    }
                    if let Some(s) = self.any_subsites.get(&cs) {
                        out.subsites.extend(s.iter().copied());
                    }
                    if let Some(s) = self.any_unsited_subsites.get(&cs) {
                        out.unsited_subsites.extend(s.iter().copied());
                    }
                    if is_canon_idx {
                        if let Some(c) = self.idx_cals.get(&cs) {
                            out.cals.extend(c.iter().copied());
                        }
                        if let Some(c) = self.idx_ccals.get(&cs) {
                            out.cals.extend(c.iter().copied());
                            out.ccals.extend(c.iter().copied());
                        }
                        if let Some(s) = self.idx_subsites.get(&cs) {
                            out.subsites.extend(s.iter().copied());
                        }
                        if let Some(s) = self.idx_unsited_subsites.get(&cs) {
                            out.unsited_subsites.extend(s.iter().copied());
                        }
                    }
                }
                SiteCalField::Affix(_) => {
                    for &sym in &written_syms {
                        if let Some(c) = self.named_cals.get(&(cs, sym)) {
                            out.cals.extend(c.iter().copied());
                        }
                        if let Some(c) = self.named_ccals.get(&(cs, sym)) {
                            out.cals.extend(c.iter().copied());
                            out.ccals.extend(c.iter().copied());
                        }
                        if let Some(s) = self.named_subsites.get(&(cs, sym)) {
                            out.subsites.extend(s.iter().copied());
                        }
                        if let Some(s) = self.named_unsited_subsites.get(&(cs, sym)) {
                            out.unsited_subsites.extend(s.iter().copied());
                        }
                    }
                    for &caid in &compat_affixes {
                        if let Some(c) = self.affix_cals.get(&(cs, caid)) {
                            out.cals.extend(c.iter().copied());
                        }
                        if let Some(c) = self.affix_ccals.get(&(cs, caid)) {
                            out.cals.extend(c.iter().copied());
                            out.ccals.extend(c.iter().copied());
                        }
                        if let Some(s) = self.affix_subsites.get(&(cs, caid)) {
                            out.subsites.extend(s.iter().copied());
                        }
                        if let Some(s) = self.affix_unsited_subsites.get(&(cs, caid)) {
                            out.unsited_subsites.extend(s.iter().copied());
                        }
                    }
                    if let Some(c) = self.any_cals.get(&cs) {
                        out.cals.extend(c.iter().copied());
                    }
                    if let Some(c) = self.any_ccals.get(&cs) {
                        out.cals.extend(c.iter().copied());
                        out.ccals.extend(c.iter().copied());
                    }
                    if let Some(s) = self.any_subsites.get(&cs) {
                        out.subsites.extend(s.iter().copied());
                    }
                    if let Some(s) = self.any_unsited_subsites.get(&cs) {
                        out.unsited_subsites.extend(s.iter().copied());
                    }
                    if is_canon_idx {
                        if let Some(c) = self.idx_cals.get(&cs) {
                            out.cals.extend(c.iter().copied());
                        }
                        if let Some(c) = self.idx_ccals.get(&cs) {
                            out.cals.extend(c.iter().copied());
                            out.ccals.extend(c.iter().copied());
                        }
                        if let Some(s) = self.idx_subsites.get(&cs) {
                            out.subsites.extend(s.iter().copied());
                        }
                        if let Some(s) = self.idx_unsited_subsites.get(&cs) {
                            out.unsited_subsites.extend(s.iter().copied());
                        }
                    }
                }
                SiteCalField::Index => {
                    if let Some(c) = self.idx_cals.get(&cs) {
                        out.cals.extend(c.iter().copied());
                    }
                    if let Some(c) = self.idx_ccals.get(&cs) {
                        out.cals.extend(c.iter().copied());
                        out.ccals.extend(c.iter().copied());
                    }
                    if let Some(s) = self.idx_subsites.get(&cs) {
                        out.subsites.extend(s.iter().copied());
                    }
                    if let Some(s) = self.idx_unsited_subsites.get(&cs) {
                        out.unsited_subsites.extend(s.iter().copied());
                    }
                    if let Some(c) = self.canonical_idx_cals.get(&cs) {
                        out.cals.extend(c.iter().copied());
                    }
                    if let Some(c) = self.canonical_idx_ccals.get(&cs) {
                        out.cals.extend(c.iter().copied());
                        out.ccals.extend(c.iter().copied());
                    }
                    if let Some(s) = self.canonical_idx_subsites.get(&cs) {
                        out.subsites.extend(s.iter().copied());
                    }
                    if let Some(s) = self.canonical_idx_unsited_subsites.get(&cs) {
                        out.unsited_subsites.extend(s.iter().copied());
                    }
                    if let Some(c) = self.any_cals.get(&cs) {
                        out.cals.extend(c.iter().copied());
                    }
                    if let Some(c) = self.any_ccals.get(&cs) {
                        out.cals.extend(c.iter().copied());
                        out.ccals.extend(c.iter().copied());
                    }
                    if let Some(s) = self.any_subsites.get(&cs) {
                        out.subsites.extend(s.iter().copied());
                    }
                    if let Some(s) = self.any_unsited_subsites.get(&cs) {
                        out.unsited_subsites.extend(s.iter().copied());
                    }
                }
                SiteCalField::Any => {
                    if let Some(c) = self.all_direct_cals.get(&cs) {
                        out.cals.extend(c.iter().copied());
                    }
                    if let Some(c) = self.all_direct_ccals.get(&cs) {
                        out.ccals.extend(c.iter().copied());
                    }
                    if let Some(s) = self.all_subsites.get(&cs) {
                        out.subsites.extend(s.iter().copied());
                    }
                    if let Some(s) = self.all_unsited_subsites.get(&cs) {
                        out.unsited_subsites.extend(s.iter().copied());
                    }
                }
            }
        }
        if !need_subsites {
            out.subsites.clear();
            out.unsited_subsites.clear();
            return out;
        }
        if let Some(esc) = pta_esc_opt {
            for &cs in esc {
                match field {
                    SiteCalField::Named(sym) => {
                        if let Some(s) = self.named_pta_subsites.get(&(cs, sym)) {
                            out.subsites.extend(s.iter().copied());
                        }
                        for &aid in &sym_affixes {
                            if let Some(s) = self.affix_pta_subsites.get(&(cs, aid)) {
                                out.subsites.extend(s.iter().copied());
                            }
                        }
                        if let Some(s) = self.any_pta_subsites.get(&cs) {
                            out.subsites.extend(s.iter().copied());
                        }
                        if is_canon_idx && let Some(s) = self.idx_pta_subsites.get(&cs) {
                            out.subsites.extend(s.iter().copied());
                        }
                    }
                    SiteCalField::Affix(_) => {
                        for &sym in &written_syms {
                            if let Some(s) = self.named_pta_subsites.get(&(cs, sym)) {
                                out.subsites.extend(s.iter().copied());
                            }
                        }
                        for &caid in &compat_affixes {
                            if let Some(s) = self.affix_pta_subsites.get(&(cs, caid)) {
                                out.subsites.extend(s.iter().copied());
                            }
                        }
                        if let Some(s) = self.any_pta_subsites.get(&cs) {
                            out.subsites.extend(s.iter().copied());
                        }
                        if is_canon_idx && let Some(s) = self.idx_pta_subsites.get(&cs) {
                            out.subsites.extend(s.iter().copied());
                        }
                    }
                    SiteCalField::Index => {
                        if let Some(s) = self.idx_pta_subsites.get(&cs) {
                            out.subsites.extend(s.iter().copied());
                        }
                        if let Some(s) = self.canonical_idx_pta_subsites.get(&cs) {
                            out.subsites.extend(s.iter().copied());
                        }
                        if let Some(s) = self.any_pta_subsites.get(&cs) {
                            out.subsites.extend(s.iter().copied());
                        }
                    }
                    SiteCalField::Any => {
                        if let Some(s) = self.all_pta_subsites.get(&cs) {
                            out.subsites.extend(s.iter().copied());
                        }
                    }
                }
            }
        }
        out
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dense test reference passes module/uses/oracle borrows explicitly"
    )]
    fn deref_field(
        &mut self,
        module: &Module,
        uses: &ModuleUses,
        oracle: &dyn ClosedDispatchOracle,
        v: ValueId,
        at_iid: InstId,
        field: SiteCalField,
        include_proto_chain: bool,
    ) -> DenseDerefOut {
        let csites = if include_proto_chain {
            self.read_csites(module, uses, oracle, v, at_iid)
        } else {
            self.own_readable_csites(module, uses, oracle, v, at_iid)
        };
        let u_ccals = self.unsited_cals_of(uses, v);
        let u_subs = self.unsited_subsites_of(uses, v);
        let init = DenseDerefOut {
            cals: u_ccals.clone(),
            ccals: u_ccals,
            subsites: u_subs.clone(),
            unsited_subsites: u_subs,
        };
        self.deref_csites(module, &csites, field, init)
    }
}

/// Self-contained `BTreeSet`-backed whole-module dense fixed-point reference for
/// [`compute_pta_unmodeled_reopened_calls`] (compiled under `#[cfg(test)]` only).
///
/// Iterates whole-module instruction scans until fixed point with zero worklist,
/// zero `HybridBitSet`, and zero reverse-wakeup indexing so any missing wakeup
/// edge or bitset encoding bug in `ReopenSolver` surfaces as a set mismatch.
#[expect(
    clippy::too_many_lines,
    reason = "self-contained dense fixed-point specification kept unified for 1-to-1 differential verification"
)]
fn dense_reference_pta_unmodeled_reopened_calls(
    module: &Module,
    uses: &ModuleUses,
    links: &ModuleLinkTable,
    static_lex_env: &StaticLexEnvIndex,
    callgraph: &CallGraph,
    oracle: &dyn ClosedDispatchOracle,
    unsealed_ctors: &FuncBitSet,
) -> BitSet {
    let n_insts = module.insts.len();
    if unsealed_ctors.is_empty() {
        return BitSet::new(n_insts);
    }

    let n_funcs = module.functions.len();
    let n_vals = module.values.len();
    let is_whole_module_rung2 =
        n_insts > 0 && oracle.site_may_escape_to_host(InstId::new(0)).is_some();

    let mut const_method_refs: HashMap<ValueId, FuncId> = HashMap::new();
    for (vi, val) in module.values.iter().enumerate() {
        if let ValueDef::Const(mcid) = val.def
            && let Some(ConstView::MethodRef { func, .. }) = module.consts.get(mcid)
        {
            const_method_refs.insert(ValueId::new(vi as u32), func);
        }
    }

    let mut val_owner_func: Vec<Option<FuncId>> = vec![None; n_vals];
    let mut written_global_syms: HashSet<Sym> = HashSet::new();
    let mut func_global_carriers: Vec<HashSet<ValueId>> = Vec::with_capacity(n_funcs);
    let mut func_rest_insts: Vec<Vec<(ValueId, usize)>> = Vec::with_capacity(n_funcs);
    let mut func_has_super_fwd = vec![false; n_funcs];
    let mut func_bindings: Vec<ParamBinding> = Vec::with_capacity(n_funcs);
    let mut host_global_read_insts: Vec<(usize, Sym)> = Vec::new();
    let mut host_global_syms: Vec<Sym> = Vec::new();
    let mut dyn_global_read_insts: Vec<usize> = Vec::new();
    for (fi, fd) in module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        for &pv in &fd.params {
            val_owner_func[pv.index()] = Some(fid);
        }
        func_bindings.push(param_binding(module, fid));
        if fd.is_bodyless() || fd.blocks.is_empty() {
            func_global_carriers.push(HashSet::new());
            func_rest_insts.push(Vec::new());
            continue;
        }
        let gset: HashSet<ValueId> = collect_func_global_obj_carriers(module, fd)
            .into_iter()
            .collect();
        let mut rests = Vec::new();
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Some(r) = inst.result {
                    val_owner_func[r.index()] = Some(fid);
                    match &inst.op {
                        Op::GetUnmappedArgs => rests.push((r, 0)),
                        Op::CopyRestArgs { start_index } => {
                            rests.push((r, *start_index as usize));
                        }
                        _ => {}
                    }
                }
                match &inst.op {
                    Op::Call {
                        kind: CallKind::SuperForwardAllArgs,
                        ..
                    } => {
                        func_has_super_fwd[fi] = true;
                    }
                    Op::TryGetGlobal { name, .. } => {
                        if !module
                            .sym
                            .resolve(*name)
                            .is_some_and(is_non_container_global_const_name)
                        {
                            host_global_read_insts.push((iid.index(), *name));
                            host_global_syms.push(*name);
                        }
                    }
                    Op::LoadProp { object, name }
                        if !gset.is_empty()
                            && (gset.contains(object)
                                || gset.contains(&uses.mov_root(*object))) =>
                    {
                        if !module
                            .sym
                            .resolve(*name)
                            .is_some_and(is_non_container_global_const_name)
                        {
                            host_global_read_insts.push((iid.index(), *name));
                            host_global_syms.push(*name);
                        }
                    }
                    Op::LoadPropDyn { object, key }
                        if !gset.is_empty()
                            && (gset.contains(object)
                                || gset.contains(&uses.mov_root(*object))) =>
                    {
                        match classify_dyn_prop_key(module, *key) {
                            FieldKey::Named(s) => {
                                if !module
                                    .sym
                                    .resolve(s)
                                    .is_some_and(is_non_container_global_const_name)
                                {
                                    host_global_read_insts.push((iid.index(), s));
                                    host_global_syms.push(s);
                                }
                            }
                            FieldKey::AnyIndex | FieldKey::AnyDynamic => {
                                dyn_global_read_insts.push(iid.index());
                            }
                        }
                    }
                    Op::StoreGlobal { name, .. }
                    | Op::StoreGlobalRecord { name, .. }
                    | Op::TryStoreGlobal { name, .. } => {
                        written_global_syms.insert(*name);
                    }
                    Op::StoreProp { object, name, .. }
                    | Op::StoreOwnPropName { object, name, .. }
                        if !gset.is_empty()
                            && (gset.contains(object)
                                || gset.contains(&uses.mov_root(*object))) =>
                    {
                        written_global_syms.insert(*name);
                    }
                    Op::StorePropDyn { object, key, .. }
                    | Op::StoreOwnPropDyn { object, key, .. }
                        if !gset.is_empty()
                            && (gset.contains(object)
                                || gset.contains(&uses.mov_root(*object))) =>
                    {
                        if let FieldKey::Named(s) = classify_dyn_prop_key(module, *key) {
                            written_global_syms.insert(s);
                        }
                    }
                    _ => {}
                }
            }
        }
        func_global_carriers.push(gset);
        func_rest_insts.push(rests);
    }

    let mut inst_to_direct_csite = vec![u32::MAX; n_insts];
    let mut inst_to_proto_csite = vec![u32::MAX; n_insts];
    let mut n_direct_csites = 0usize;
    let mut proto_owners: Vec<(usize, u32)> = Vec::new();
    let mut is_unsealed_new_site = BitSet::new(n_insts);

    for (ii, inst) in module.insts.iter().enumerate() {
        let iid = InstId::new(ii as u32);
        let mut direct_cs = u32::MAX;
        if inst_is_container_alloc_with_uses(module, uses, callgraph, iid, inst) {
            direct_cs = n_direct_csites as u32;
            inst_to_direct_csite[ii] = direct_cs;
            n_direct_csites += 1;
        }
        if inst_is_proto_owner(module, inst) {
            proto_owners.push((ii, direct_cs));
        }
        if site_is_pta_unmodeled_unsealed_new(module, uses, callgraph, unsealed_ctors, iid) {
            is_unsealed_new_site.set(ii);
        }
    }

    let b_internal = n_direct_csites;
    let mut ext_csite_indices: Vec<u32> = Vec::new();
    host_global_syms.sort_unstable_by_key(|s| s.raw());
    host_global_syms.dedup();
    let mut host_global_csites: HashMap<Sym, u32> = HashMap::with_capacity(host_global_syms.len());
    for sym in host_global_syms {
        let cs = n_direct_csites as u32;
        n_direct_csites += 1;
        host_global_csites.insert(sym, cs);
        if !written_global_syms.contains(&sym) {
            ext_csite_indices.push(cs);
        }
    }
    for (ii, sym) in host_global_read_insts {
        if inst_to_direct_csite[ii] == u32::MAX
            && let Some(&cs) = host_global_csites.get(&sym)
        {
            inst_to_direct_csite[ii] = cs;
        }
    }
    for ii in dyn_global_read_insts {
        if inst_to_direct_csite[ii] == u32::MAX {
            let cs = n_direct_csites as u32;
            n_direct_csites += 1;
            inst_to_direct_csite[ii] = cs;
            ext_csite_indices.push(cs);
        }
    }

    let mut val_rung2_may_complete = BitSet::new(n_vals);
    let mut val_rung2_pta_complete = BitSet::new(n_vals);
    if is_whole_module_rung2 {
        for vi in 0..n_vals {
            let v = ValueId::new(vi as u32);
            let known_opt = oracle.known_sites_ignoring_unknown(v, InstId::new(0));
            if !matches!(
                module.value(v).map(|val| val.def),
                Some(ValueDef::ExceptionParam(_))
            ) && known_opt.is_some()
            {
                val_rung2_pta_complete.set(vi);
            }
            if oracle.may_sites_at(v, InstId::new(0)).is_some()
                || known_opt.is_some_and(|sites| {
                    sites
                        .iter()
                        .any(|s| inst_to_direct_csite[s.index()] != u32::MAX)
                })
            {
                val_rung2_may_complete.set(vi);
            }
        }
    }

    let mut val_only_used_as_callee = BitSet::new(n_vals);
    for vi in 0..n_vals {
        let v = ValueId::new(vi as u32);
        let uinsts = uses.all_user_insts(v);
        if !uinsts.is_empty()
            && uinsts.iter().all(|&ui| {
                matches!(
                    module.inst(ui).map(|i| &i.op),
                    Some(Op::Call {
                        kind,
                        callee,
                        this,
                        args,
                    }) if !matches!(kind, CallKind::New | CallKind::NewSpread)
                        && *callee == v
                        && *this != Some(v)
                        && !args.contains(&v)
                )
            })
        {
            val_only_used_as_callee.set(vi);
        }
    }

    let mut val_to_leaf_csite: HashMap<ValueId, u32> = HashMap::new();
    for vi in 0..n_vals {
        let v = ValueId::new(vi as u32);
        if is_initial_unsited_container_leaf(
            module,
            uses,
            callgraph,
            oracle,
            None,
            &val_owner_func,
            &inst_to_direct_csite,
            v,
        ) {
            match module.value(v).map(|val| val.def) {
                Some(ValueDef::Inst(di)) => {
                    if inst_to_direct_csite[di.index()] == u32::MAX {
                        let cs = n_direct_csites as u32;
                        n_direct_csites += 1;
                        inst_to_direct_csite[di.index()] = cs;
                        ext_csite_indices.push(cs);
                    }
                }
                Some(ValueDef::Param(_) | ValueDef::ExceptionParam(_)) => {
                    let cs = n_direct_csites as u32;
                    n_direct_csites += 1;
                    val_to_leaf_csite.insert(v, cs);
                    ext_csite_indices.push(cs);
                }
                _ => {}
            }
        }
    }

    let mut inst_to_lazy_ext_csite = vec![u32::MAX; n_insts];
    for (ii, inst) in module.insts.iter().enumerate() {
        if inst_to_direct_csite[ii] == u32::MAX
            && matches!(
                inst.op,
                Op::LoadProp { .. } | Op::LoadPropDyn { .. } | Op::LoadPropIdx { .. }
            )
            && let Some(r) = inst.result
            && !uses.all_user_insts(r).is_empty()
            && !val_only_used_as_callee.contains(r.index())
            && !val_rung2_may_complete.contains(r.index())
        {
            let cs = n_direct_csites as u32;
            n_direct_csites += 1;
            inst_to_lazy_ext_csite[ii] = cs;
        }
    }

    let n_csites = n_direct_csites + proto_owners.len();
    let mut csite_escaped_pta = BitSet::new(n_csites);
    if !is_whole_module_rung2 {
        for cs in 0..n_csites {
            csite_escaped_pta.set(cs);
        }
    } else {
        for cs in b_internal..n_csites {
            csite_escaped_pta.set(cs);
        }
        for (ii, &cs) in inst_to_direct_csite.iter().enumerate() {
            if cs != u32::MAX && (cs as usize) < b_internal {
                let iid = InstId::new(ii as u32);
                let keyed_in_pta = module.inst(iid).and_then(|i| i.result).is_some_and(|r| {
                    val_rung2_pta_complete.contains(r.index())
                        && oracle
                            .known_sites_ignoring_unknown(r, InstId::new(0))
                            .is_some_and(|ss| ss.contains(iid))
                });
                if !keyed_in_pta {
                    csite_escaped_pta.set(cs as usize);
                }
            }
        }
    }
    let mut is_external_origin_csite = BitSet::new(n_csites);
    for cs in ext_csite_indices {
        is_external_origin_csite.set(cs as usize);
    }
    let mut direct_csite_to_proto_csite = vec![u32::MAX; n_csites];
    let mut ctor_proto_csites: Vec<CsiteSet> = vec![CsiteSet::new(); n_funcs];
    for (k, &(ii, direct_cs)) in proto_owners.iter().enumerate() {
        let ps = (n_direct_csites + k) as u32;
        inst_to_proto_csite[ii] = ps;
        if direct_cs != u32::MAX {
            direct_csite_to_proto_csite[direct_cs as usize] = ps;
        }
        let iid = InstId::new(ii as u32);
        if let Some(dfid) = inst_defined_func(module, iid) {
            ctor_proto_csites[dfid.index()].insert(ps);
        } else if let Some(Op::LoadConst(cid)) = module.inst(iid).map(|i| &i.op)
            && let Some(ConstView::MethodRef { func, .. }) = module.consts.get(*cid)
        {
            ctor_proto_csites[func.index()].insert(ps);
        }
    }

    let mut is_unsealed_new_csite = BitSet::new(n_csites);
    for ii in is_unsealed_new_site.iter_ones() {
        let cs = inst_to_direct_csite[ii];
        if cs != u32::MAX {
            is_unsealed_new_csite.set(cs as usize);
        }
    }

    let mut dead_param_vals = BitSet::new(n_vals);
    for (cfi, fd) in module.functions.iter().enumerate() {
        if !func_has_super_fwd[cfi] {
            for &pv in &fd.params {
                if uses.all_user_insts(pv).is_empty() {
                    dead_param_vals.set(pv.index());
                }
            }
        }
    }

    let mut dead_result_vals = BitSet::new(n_vals);
    let mut dead_correlated_load_vals = BitSet::new(n_vals);
    for (ii, inst) in module.insts.iter().enumerate() {
        let iid = InstId::new(ii as u32);
        if let Op::Call { .. } = &inst.op
            && inst_to_direct_csite[ii] == u32::MAX
            && let Some(r) = inst.result
            && uses.all_user_insts(r).is_empty()
        {
            dead_result_vals.set(r.index());
        }
        if let Op::LoadPropDyn {
            object: src_obj,
            key: k_src,
        } = &inst.op
            && let Some(r) = inst.result
            && let Some(owner_fid) = uses.inst_owner(iid)
        {
            let fi = owner_fid.index();
            let is_g = |v: ValueId| {
                func_global_carriers[fi].contains(&v)
                    || func_global_carriers[fi].contains(&uses.mov_root(v))
            };
            let uinsts = uses.all_user_insts(r);
            if !uinsts.is_empty()
                && !is_g(*src_obj)
                && matches!(classify_dyn_prop_key(module, *k_src), FieldKey::AnyDynamic)
                && is_definitely_primitive_prop_key(module, uses, *k_src)
                && uinsts.iter().all(|&ui| {
                    uses.inst_owner(ui) == Some(owner_fid)
                        && match module.inst(ui).map(|i| &i.op) {
                            Some(
                                Op::StorePropDyn {
                                    object: dst,
                                    key: kd,
                                    value,
                                }
                                | Op::StoreOwnPropDyn {
                                    object: dst,
                                    key: kd,
                                    value,
                                    ..
                                },
                            ) => {
                                *value == r
                                    && *dst != r
                                    && *kd != r
                                    && !is_g(*dst)
                                    && uses.mov_root(*kd) == uses.mov_root(*k_src)
                            }
                            Some(
                                Op::Compare { .. }
                                | Op::Branch { .. }
                                | Op::EtsIsTrue { .. }
                                | Op::EtsIsNullValue { .. }
                                | Op::EtsEquals { .. },
                            ) => true,
                            _ => false,
                        }
                })
            {
                dead_correlated_load_vals.set(r.index());
            }
        }
    }

    let may_be_unsited_container = BitSet::new(n_vals);

    let oracle_sites = |v: ValueId, at_iid: InstId| -> Option<AllocSiteSet> {
        dense_oracle_sites(oracle, v, at_iid)
    };
    let is_gobj = |fi: usize, v: ValueId| -> bool {
        let g = &func_global_carriers[fi];
        !g.is_empty() && (g.contains(&v) || g.contains(&uses.mov_root(v)))
    };

    let func_global_carriers_det: Vec<erek_ir::collections::DetHashSet<ValueId>> =
        func_global_carriers
            .iter()
            .map(|g| g.iter().copied().collect())
            .collect();
    let harness_fid = (0..module.functions.len())
        .map(|fi| FuncId::new(fi as u32))
        .find(|&fid| crate::module_link::is_synthetic_harness_func(module, fid, None));
    let mut affix_table = AffixTable::default();
    let dyn_key_classifier = StaticDynKeyClassifier::build(
        module,
        uses,
        links,
        static_lex_env,
        callgraph,
        oracle,
        harness_fid,
        &val_owner_func,
        &func_global_carriers_det,
        unsealed_ctors,
        is_whole_module_rung2,
        &mut affix_table,
    );
    let mut widened_dyn_key_funcs = BitSet::new(n_funcs);

    let mut tainted_vals: HashSet<ValueId> = HashSet::new();
    let mut tainted_inst_vals: HashSet<ValueId> = HashSet::new();
    let mut val_containers: HashSet<ValueId> = HashSet::new();
    let mut inst_containers: HashSet<ValueId> = HashSet::new();
    let mut val_pta_sites: HashSet<u32> = HashSet::new();
    let mut inst_pta_sites: HashSet<u32> = HashSet::new();
    let mut ns_vals: HashMap<ValueId, BTreeSet<ClassId>> = HashMap::new();
    let mut ns_containers: HashMap<ValueId, BTreeSet<ClassId>> = HashMap::new();
    let mut ns_pta_sites: HashMap<u32, BTreeSet<ClassId>> = HashMap::new();
    let mut container_elems: HashMap<ValueId, BTreeSet<ValueId>> = HashMap::new();
    let mut site_elems: HashMap<u32, BTreeSet<ValueId>> = HashMap::new();
    let mut callable_vals: HashMap<ValueId, CallableSet> = HashMap::new();
    let mut site_state = DenseSiteState {
        is_whole_module_rung2,
        b_internal: b_internal as u32,
        internal_changed: false,
        inst_to_direct_csite: inst_to_direct_csite.into_boxed_slice(),
        inst_to_proto_csite: inst_to_proto_csite.into_boxed_slice(),
        inst_to_lazy_ext_csite: inst_to_lazy_ext_csite.into_boxed_slice(),
        val_to_leaf_csite,
        direct_csite_to_proto_csite: direct_csite_to_proto_csite.into_boxed_slice(),
        is_external_origin_csite,
        ctor_proto_csites,
        proto_parents: vec![CsiteSet::new(); n_csites],
        own_copy_ancestors: vec![CsiteSet::new(); n_csites],
        unmodeled_copy_ancestors: vec![CsiteSet::new(); n_csites],
        csite_escaped_pta,
        is_unsealed_new_site,
        is_unsealed_new_csite,
        val_rung2_may_complete,
        val_rung2_pta_complete,
        val_only_used_as_callee,
        dead_param_vals,
        dead_result_vals,
        affix_table,
        may_be_unsited_container,
        unsited_cont_carriers: HashSet::new(),
        named_unsited_cont: HashSet::new(),
        affix_unsited_cont: HashSet::new(),
        canonical_idx_unsited_cont: HashSet::new(),
        idx_unsited_cont: HashSet::new(),
        any_unsited_cont: HashSet::new(),
        all_unsited_cont: HashSet::new(),
        val_extra_sites: HashMap::new(),
        unsited_subsites: HashMap::new(),
        unsited_cals: HashMap::new(),
        named_cals: HashMap::new(),
        named_ccals: HashMap::new(),
        named_subsites: HashMap::new(),
        named_pta_subsites: HashMap::new(),
        named_unsited_subsites: HashMap::new(),
        affix_cals: HashMap::new(),
        affix_ccals: HashMap::new(),
        affix_subsites: HashMap::new(),
        affix_pta_subsites: HashMap::new(),
        affix_unsited_subsites: HashMap::new(),
        canonical_idx_cals: HashMap::new(),
        canonical_idx_ccals: HashMap::new(),
        canonical_idx_subsites: HashMap::new(),
        canonical_idx_pta_subsites: HashMap::new(),
        canonical_idx_unsited_subsites: HashMap::new(),
        idx_cals: HashMap::new(),
        idx_ccals: HashMap::new(),
        idx_subsites: HashMap::new(),
        idx_pta_subsites: HashMap::new(),
        idx_unsited_subsites: HashMap::new(),
        any_cals: HashMap::new(),
        any_ccals: HashMap::new(),
        any_subsites: HashMap::new(),
        any_pta_subsites: HashMap::new(),
        any_unsited_subsites: HashMap::new(),
        all_direct_cals: HashMap::new(),
        all_direct_ccals: HashMap::new(),
        all_subsites: HashMap::new(),
        all_pta_subsites: HashMap::new(),
        all_unsited_subsites: HashMap::new(),
    };

    let mut lex_pta_sites: HashMap<(u32, u16), CsiteSet> = HashMap::new();
    let mut class_any_env_lex: HashMap<(ClassId, u16), DenseLexBucket> = HashMap::new();
    let mut patch_any_env_lex: HashMap<u16, DenseLexBucket> = HashMap::new();
    let mut mod_pta_sites: HashMap<ModuleSlotRef, CsiteSet> = HashMap::new();

    let mut tainted_lex_vals: HashSet<(u32, u16)> = HashSet::new();
    let mut tainted_lex_insts: HashSet<(u32, u16)> = HashSet::new();
    let mut tainted_lex_val_conts: HashSet<(u32, u16)> = HashSet::new();
    let mut tainted_lex_inst_conts: HashSet<(u32, u16)> = HashSet::new();
    let mut unsited_cont_lex_slots: HashSet<(u32, u16)> = HashSet::new();
    let mut lex_ns: HashMap<(u32, u16), BTreeSet<ClassId>> = HashMap::new();
    let mut lex_ns_conts: HashMap<(u32, u16), BTreeSet<ClassId>> = HashMap::new();
    let mut lex_callables: HashMap<(u32, u16), CallableSet> = HashMap::new();
    let mut lex_callable_conts: HashMap<(u32, u16), CallableSet> = HashMap::new();
    let mut lex_sites: HashMap<(u32, u16), CsiteSet> = HashMap::new();
    let mut lex_unsited_subsites: HashMap<(u32, u16), CsiteSet> = HashMap::new();
    let mut lex_elems: HashMap<(u32, u16), BTreeSet<ValueId>> = HashMap::new();

    let mut tainted_unmapped_lex_vals: HashSet<(ClassId, u16)> = HashSet::new();
    let mut tainted_unmapped_lex_insts: HashSet<(ClassId, u16)> = HashSet::new();
    let mut tainted_unmapped_lex_val_conts: HashSet<(ClassId, u16)> = HashSet::new();
    let mut tainted_unmapped_lex_inst_conts: HashSet<(ClassId, u16)> = HashSet::new();
    let mut unsited_cont_unmapped_lex_slots: HashSet<(ClassId, u16)> = HashSet::new();
    let mut unmapped_lex_ns: HashMap<(ClassId, u16), BTreeSet<ClassId>> = HashMap::new();
    let mut unmapped_lex_ns_conts: HashMap<(ClassId, u16), BTreeSet<ClassId>> = HashMap::new();
    let mut unmapped_lex_callables: HashMap<(ClassId, u16), CallableSet> = HashMap::new();
    let mut unmapped_lex_callable_conts: HashMap<(ClassId, u16), CallableSet> = HashMap::new();
    let mut unmapped_lex_sites: HashMap<(ClassId, u16), CsiteSet> = HashMap::new();
    let mut unmapped_lex_unsited_subsites: HashMap<(ClassId, u16), CsiteSet> = HashMap::new();
    let mut unmapped_lex_elems: HashMap<(ClassId, u16), BTreeSet<ValueId>> = HashMap::new();

    let mut tainted_mod_vals: HashSet<ModuleSlotRef> = HashSet::new();
    let mut tainted_mod_insts: HashSet<ModuleSlotRef> = HashSet::new();
    let mut tainted_mod_val_conts: HashSet<ModuleSlotRef> = HashSet::new();
    let mut tainted_mod_inst_conts: HashSet<ModuleSlotRef> = HashSet::new();
    let mut unsited_cont_mod_slots: HashSet<ModuleSlotRef> = HashSet::new();
    let mut mod_ns: HashMap<ModuleSlotRef, BTreeSet<ClassId>> = HashMap::new();
    let mut mod_ns_conts: HashMap<ModuleSlotRef, BTreeSet<ClassId>> = HashMap::new();
    let mut mod_callables: HashMap<ModuleSlotRef, CallableSet> = HashMap::new();
    let mut mod_callable_conts: HashMap<ModuleSlotRef, CallableSet> = HashMap::new();
    let mut mod_sites: HashMap<ModuleSlotRef, CsiteSet> = HashMap::new();
    let mut mod_unsited_subsites: HashMap<ModuleSlotRef, CsiteSet> = HashMap::new();
    let mut mod_elems: HashMap<ModuleSlotRef, BTreeSet<ValueId>> = HashMap::new();

    let mut tainted_global_vals: HashSet<Sym> = HashSet::new();
    let mut tainted_global_insts: HashSet<Sym> = HashSet::new();
    let mut tainted_global_val_conts: HashSet<Sym> = HashSet::new();
    let mut tainted_global_inst_conts: HashSet<Sym> = HashSet::new();
    let mut unsited_cont_global_slots: HashSet<Sym> = HashSet::new();
    let mut global_ns: HashMap<Sym, BTreeSet<ClassId>> = HashMap::new();
    let mut global_ns_conts: HashMap<Sym, BTreeSet<ClassId>> = HashMap::new();
    let mut global_callables: HashMap<Sym, CallableSet> = HashMap::new();
    let mut global_callable_conts: HashMap<Sym, CallableSet> = HashMap::new();
    let mut global_sites: HashMap<Sym, CsiteSet> = HashMap::new();
    let mut global_unsited_subsites: HashMap<Sym, CsiteSet> = HashMap::new();
    let mut global_elems: HashMap<Sym, BTreeSet<ValueId>> = HashMap::new();

    let mut all_globals_val_tainted = false;
    let mut all_globals_inst_tainted = false;
    let mut all_globals_val_cont_tainted = false;
    let mut all_globals_inst_cont_tainted = false;
    let mut all_globals_unsited_cont = false;
    let mut all_globals_ns: BTreeSet<ClassId> = BTreeSet::new();
    let mut all_globals_ns_cont: BTreeSet<ClassId> = BTreeSet::new();
    let mut all_globals_callables: CallableSet = BTreeSet::new();
    let mut all_globals_callable_cont: CallableSet = BTreeSet::new();
    let mut all_globals_sites: CsiteSet = BTreeSet::new();
    let mut all_globals_unsited_subsites: CsiteSet = BTreeSet::new();
    let mut all_globals_elems: BTreeSet<ValueId> = BTreeSet::new();

    let mut extra_callers: Vec<BTreeSet<InstId>> = vec![BTreeSet::new(); n_funcs];
    let mut func_excess_taint: Vec<DenseExcessArgTaint> =
        vec![DenseExcessArgTaint::default(); n_funcs];
    let mut spread_assign_elem_overflow_fallback = false;
    let mut reopened_calls = BitSet::new(n_insts);

    let receiver_hits_unsealed = |recv: ValueId,
                                  at_iid: InstId,
                                  tainted_inst_vals: &HashSet<ValueId>,
                                  ss: &DenseSiteState|
     -> bool {
        let pv = uses.mov_root(recv);
        if tainted_inst_vals.contains(&recv) || tainted_inst_vals.contains(&pv) {
            return true;
        }
        if ss.val_extra_sites.get(&recv).is_some_and(|ex| {
            ex.iter()
                .any(|&cs| ss.is_unsealed_new_csite.contains(cs as usize))
        }) || (pv != recv
            && ss.val_extra_sites.get(&pv).is_some_and(|ex| {
                ex.iter()
                    .any(|&cs| ss.is_unsealed_new_csite.contains(cs as usize))
            }))
        {
            return true;
        }
        let mut stack = vec![recv];
        let mut visited = HashSet::new();
        while let Some(cur) = stack.pop() {
            if !visited.insert(cur) {
                continue;
            }
            if let Some(ValueDef::Inst(si)) = module.value(cur).map(|v| v.def)
                && ss.is_unsealed_new_site.contains(si.index())
            {
                return true;
            }
            if let Some(sites) = oracle_sites(cur, at_iid)
                && sites
                    .iter()
                    .any(|s| ss.is_unsealed_new_site.contains(s.index()))
            {
                return true;
            }
            let Some(ValueDef::Inst(di)) = module.value(cur).map(|v| v.def) else {
                continue;
            };
            match module.inst(di).map(|i| &i.op) {
                Some(
                    Op::Mov { src }
                    | Op::ThrowUndefinedIfHole { value: src, .. }
                    | Op::ThrowUndefinedIfHoleWithName { value: src, .. },
                ) => stack.push(*src),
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
    };

    let mut converged = false;
    for _round in 0..512 {
        let mut changed = false;

        for (fi, fd) in module.functions.iter().enumerate() {
            if fd.is_bodyless() || fd.blocks.is_empty() {
                continue;
            }
            let fid = FuncId::new(fi as u32);
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    if site_state.is_unsealed_new_site.contains(iid.index())
                        && let Some(r) = inst.result
                    {
                        changed |= tainted_inst_vals.insert(r);
                    }

                    let is_val_cont = |v: ValueId,
                                       at: InstId,
                                       ovf_fb: bool,
                                       vc: &HashSet<ValueId>,
                                       vps: &HashSet<u32>,
                                       ss: &DenseSiteState|
                     -> bool {
                        if ovf_fb && value_may_be_mutable_container_in(module, uses, v) {
                            return true;
                        }
                        let pv = uses.mov_root(v);
                        if vc.contains(&v) || vc.contains(&pv) {
                            return true;
                        }
                        ss.read_csites(module, uses, oracle, v, at)
                            .iter()
                            .any(|cs| vps.contains(cs))
                    };
                    let is_inst_cont = |v: ValueId,
                                        at: InstId,
                                        ovf_fb: bool,
                                        ic: &HashSet<ValueId>,
                                        ips: &HashSet<u32>,
                                        ss: &DenseSiteState|
                     -> bool {
                        if ovf_fb && value_may_be_mutable_container_in(module, uses, v) {
                            return true;
                        }
                        let pv = uses.mov_root(v);
                        if ic.contains(&v) || ic.contains(&pv) {
                            return true;
                        }
                        ss.read_csites(module, uses, oracle, v, at)
                            .iter()
                            .any(|cs| ips.contains(cs))
                    };
                    let lookup_ns = |v: ValueId,
                                     ns_v: &HashMap<ValueId, BTreeSet<ClassId>>|
                     -> BTreeSet<ClassId> {
                        let mut out = BTreeSet::new();
                        if let Some(s) = ns_v.get(&v) {
                            out.extend(s.iter().copied());
                        }
                        let pv = uses.mov_root(v);
                        if let Some(s) = ns_v.get(&pv) {
                            out.extend(s.iter().copied());
                        }
                        out
                    };
                    let lookup_ns_cont = |v: ValueId,
                                          at: InstId,
                                          ns_c: &HashMap<ValueId, BTreeSet<ClassId>>,
                                          ns_ps: &HashMap<u32, BTreeSet<ClassId>>,
                                          ss: &DenseSiteState|
                     -> BTreeSet<ClassId> {
                        let mut out = BTreeSet::new();
                        let pv = uses.mov_root(v);
                        if let Some(s) = ns_c.get(&v) {
                            out.extend(s.iter().copied());
                        }
                        if let Some(s) = ns_c.get(&pv) {
                            out.extend(s.iter().copied());
                        }
                        for cs in ss.read_csites(module, uses, oracle, v, at) {
                            if let Some(s) = ns_ps.get(&cs) {
                                out.extend(s.iter().copied());
                            }
                        }
                        out
                    };
                    let lookup_cals = |v: ValueId,
                                       at: InstId,
                                       cv: &HashMap<ValueId, CallableSet>|
                     -> CallableSet {
                        let mut out = CallableSet::new();
                        let pv = uses.mov_root(v);
                        if let Some(s) = cv.get(&v) {
                            out.extend(s.iter().copied());
                        }
                        if let Some(s) = cv.get(&pv) {
                            out.extend(s.iter().copied());
                        }
                        if let Some(cf) = peel_closure_func_val(module, v) {
                            out.insert((cf, false));
                        }
                        match module.value(pv).map(|val| val.def) {
                            Some(ValueDef::Inst(di)) => {
                                if let Some(cf) = inst_defined_func(module, di) {
                                    out.insert((cf, false));
                                }
                            }
                            Some(ValueDef::Const(_)) => {
                                if let Some(&cf) = const_method_refs.get(&pv) {
                                    out.insert((cf, false));
                                }
                            }
                            _ => {}
                        }
                        if let Some(ss) = oracle_sites(v, at) {
                            for site in ss.iter() {
                                if let Some(cf) = inst_defined_func(module, site) {
                                    out.insert((cf, false));
                                }
                                if let Some(sr) = module.inst(site).and_then(|i| i.result)
                                    && let Some(s) = cv.get(&sr)
                                {
                                    out.extend(s.iter().copied());
                                }
                            }
                        }
                        out
                    };
                    let lookup_elems = |v: ValueId,
                                        at: InstId,
                                        ce: &HashMap<ValueId, BTreeSet<ValueId>>,
                                        se: &HashMap<u32, BTreeSet<ValueId>>,
                                        ss: &DenseSiteState|
                     -> BTreeSet<ValueId> {
                        let mut out = BTreeSet::new();
                        let pv = uses.mov_root(v);
                        if let Some(s) = ce.get(&v) {
                            out.extend(s.iter().copied());
                        }
                        if let Some(s) = ce.get(&pv) {
                            out.extend(s.iter().copied());
                        }
                        for cs in ss.read_csites(module, uses, oracle, v, at) {
                            if let Some(s) = se.get(&cs) {
                                out.extend(s.iter().copied());
                            }
                        }
                        out
                    };

                    macro_rules! read_facts {
                        ($v:expr, $at:expr) => {{
                            let v0 = $v;
                            let at0 = $at;
                            let (csites_non_pta, csites_pta) =
                                site_state.own_csites_split(module, uses, oracle, v0, at0);
                            DenseValFacts {
                                tv: tainted_vals.contains(&v0),
                                ti: tainted_inst_vals.contains(&v0),
                                tvc: is_val_cont(
                                    v0,
                                    at0,
                                    spread_assign_elem_overflow_fallback,
                                    &val_containers,
                                    &val_pta_sites,
                                    &site_state,
                                ),
                                tic: is_inst_cont(
                                    v0,
                                    at0,
                                    spread_assign_elem_overflow_fallback,
                                    &inst_containers,
                                    &inst_pta_sites,
                                    &site_state,
                                ),
                                may_unsited_cont: site_state.has_may_unsited_cont(uses, v0),
                                ns: lookup_ns(v0, &ns_vals),
                                nsc: lookup_ns_cont(
                                    v0,
                                    at0,
                                    &ns_containers,
                                    &ns_pta_sites,
                                    &site_state,
                                ),
                                cals: lookup_cals(v0, at0, &callable_vals),
                                ccals: site_state.unsited_cals_of(uses, v0),
                                csites_non_pta,
                                csites_pta,
                                unsited_subsites: site_state.unsited_subsites_of(uses, v0),
                                els: lookup_elems(
                                    v0,
                                    at0,
                                    &container_elems,
                                    &site_elems,
                                    &site_state,
                                ),
                            }
                        }};
                    }

                    macro_rules! mark_val_cont {
                        ($v:expr, $at:expr) => {{
                            let v0 = $v;
                            for cs in site_state.own_csites(module, uses, oracle, v0, $at) {
                                changed |= val_pta_sites.insert(cs);
                            }
                            if site_state.has_may_unsited_cont(uses, v0) {
                                changed |= val_containers.insert(v0);
                                changed |= val_containers.insert(uses.mov_root(v0));
                            }
                        }};
                    }
                    macro_rules! mark_inst_cont {
                        ($v:expr, $at:expr) => {{
                            let v0 = $v;
                            for cs in site_state.own_csites(module, uses, oracle, v0, $at) {
                                changed |= inst_pta_sites.insert(cs);
                            }
                            if site_state.has_may_unsited_cont(uses, v0) {
                                changed |= inst_containers.insert(v0);
                                changed |= inst_containers.insert(uses.mov_root(v0));
                            }
                        }};
                    }
                    macro_rules! mark_unsited_cont_in_cont {
                        ($v:expr, $field:expr, $at:expr) => {{
                            changed |= site_state.mark_unsited_cont_in_container_field(
                                module, uses, oracle, $v, $field, $at,
                            );
                        }};
                        ($v:expr, $at:expr) => {{
                            changed |= site_state.mark_unsited_cont_in_container_field(
                                module,
                                uses,
                                oracle,
                                $v,
                                SiteCalField::Index,
                                $at,
                            );
                        }};
                    }
                    macro_rules! mark_ns_cont {
                        ($v:expr, $at:expr, $cids:expr) => {{
                            let v0 = $v;
                            let cids_ref: &BTreeSet<ClassId> = $cids;
                            if !cids_ref.is_empty() {
                                for cs in site_state.own_csites(module, uses, oracle, v0, $at) {
                                    changed |=
                                        extend_set(ns_pta_sites.entry(cs).or_default(), cids_ref);
                                }
                                if site_state.has_may_unsited_cont(uses, v0) {
                                    let pv = uses.mov_root(v0);
                                    changed |=
                                        extend_set(ns_containers.entry(v0).or_default(), cids_ref);
                                    changed |=
                                        extend_set(ns_containers.entry(pv).or_default(), cids_ref);
                                }
                            }
                        }};
                    }
                    macro_rules! write_cal_field {
                        ($v:expr, $at:expr, $field:expr, $cals:expr, $ccals:expr, $subs:expr, $usubs:expr) => {{
                            changed |= site_state.write_container_field(
                                module, uses, oracle, $v, $at, $field, $cals, $ccals, $subs, $usubs,
                            );
                        }};
                    }
                    macro_rules! write_cal_only {
                        ($v:expr, $at:expr, $field:expr, $cals:expr, $ccals:expr) => {{
                            let empty_s = CsiteSet::new();
                            changed |= site_state.write_container_field(
                                module, uses, oracle, $v, $at, $field, $cals, $ccals, &empty_s,
                                &empty_s,
                            );
                        }};
                    }
                    macro_rules! mark_elem_cont {
                        ($v:expr, $at:expr, $els:expr) => {{
                            let v0 = $v;
                            let els_in: &BTreeSet<ValueId> = $els;
                            let filtered: BTreeSet<ValueId> = els_in
                                .iter()
                                .copied()
                                .filter(|&ev| value_may_be_mutable_container_in(module, uses, ev))
                                .collect();
                            let els_ref = &filtered;
                            if !els_ref.is_empty() {
                                for cs in site_state.own_csites(module, uses, oracle, v0, $at) {
                                    changed |=
                                        extend_set(site_elems.entry(cs).or_default(), els_ref);
                                }
                                if site_state.has_may_unsited_cont(uses, v0) {
                                    let pv = uses.mov_root(v0);
                                    changed |=
                                        extend_set(container_elems.entry(v0).or_default(), els_ref);
                                    changed |=
                                        extend_set(container_elems.entry(pv).or_default(), els_ref);
                                }
                            }
                        }};
                    }
                    macro_rules! apply_carrier {
                        ($dst:expr, $f:expr, $pta_edge:expr, $mark_root:expr) => {{
                            let d0: ValueId = $dst;
                            let fr: &DenseValFacts = $f;
                            let pta_edge: bool = $pta_edge;
                            let mark_root: bool = $mark_root;
                            if !site_state.dead_param_vals.contains(d0.index())
                                && !site_state.dead_result_vals.contains(d0.index())
                            {
                                let pd = uses.mov_root(d0);
                                if !fr.csites_non_pta.is_empty() {
                                    changed |= site_state.extend_val_extra_sites_filtered(
                                        module,
                                        uses,
                                        oracle,
                                        d0,
                                        &fr.csites_non_pta,
                                    );
                                }
                                if !fr.csites_pta.is_empty()
                                    && (!pta_edge
                                        || !site_state.val_rung2_pta_complete.contains(d0.index()))
                                {
                                    changed |= site_state.extend_val_extra_sites_filtered(
                                        module,
                                        uses,
                                        oracle,
                                        d0,
                                        &fr.csites_pta,
                                    );
                                }
                                if fr.may_unsited_cont {
                                    if mark_root {
                                        changed |=
                                            site_state.mark_may_unsited_cont_with_root(uses, d0);
                                    } else {
                                        changed |= site_state.mark_may_unsited_cont(d0);
                                    }
                                }
                                if fr.tv {
                                    changed |= tainted_vals.insert(d0);
                                }
                                if fr.ti {
                                    changed |= tainted_inst_vals.insert(d0);
                                }
                                if fr.tvc {
                                    changed |= val_containers.insert(d0);
                                    if mark_root {
                                        changed |= val_containers.insert(pd);
                                    }
                                }
                                if fr.tic {
                                    changed |= inst_containers.insert(d0);
                                    if mark_root {
                                        changed |= inst_containers.insert(pd);
                                    }
                                }
                                if !fr.ns.is_empty() {
                                    changed |= extend_set(ns_vals.entry(d0).or_default(), &fr.ns);
                                }
                                if !fr.nsc.is_empty() {
                                    changed |=
                                        extend_set(ns_containers.entry(d0).or_default(), &fr.nsc);
                                    if mark_root {
                                        changed |= extend_set(
                                            ns_containers.entry(pd).or_default(),
                                            &fr.nsc,
                                        );
                                    }
                                }
                                if !fr.cals.is_empty() {
                                    changed |=
                                        extend_set(callable_vals.entry(d0).or_default(), &fr.cals);
                                }
                                if !fr.ccals.is_empty() {
                                    if mark_root {
                                        changed |=
                                            site_state.mark_ccals_carrier(uses, d0, &fr.ccals);
                                    } else {
                                        changed |= site_state.mark_single_ccals(d0, &fr.ccals);
                                    }
                                }
                                if !fr.unsited_subsites.is_empty() {
                                    if mark_root {
                                        changed |= site_state.mark_unsited_subsites_carrier(
                                            uses,
                                            d0,
                                            &fr.unsited_subsites,
                                        );
                                    } else {
                                        changed |= site_state
                                            .mark_single_unsited_subsites(d0, &fr.unsited_subsites);
                                    }
                                }
                                if !fr.els.is_empty() {
                                    changed |=
                                        extend_set(container_elems.entry(d0).or_default(), &fr.els);
                                    changed |=
                                        extend_set(container_elems.entry(pd).or_default(), &fr.els);
                                }
                            }
                        }};
                    }
                    macro_rules! expand_ns {
                        ($cids:expr) => {{
                            let mut any_v = false;
                            let mut any_i = false;
                            let mut any_u = false;
                            let mut sub = BTreeSet::new();
                            let mut cals = CallableSet::new();
                            let mut ccals = CallableSet::new();
                            let mut subsites = CsiteSet::new();
                            let mut usubs = CsiteSet::new();
                            let mut els = BTreeSet::new();
                            for &ncid in $cids {
                                if let Some(exp_map) = links.namespace_exports(ncid) {
                                    for &sr in exp_map.values().flatten() {
                                        any_v |= tainted_mod_vals.contains(&sr)
                                            || tainted_mod_val_conts.contains(&sr);
                                        any_i |= tainted_mod_insts.contains(&sr)
                                            || tainted_mod_inst_conts.contains(&sr);
                                        any_u |= unsited_cont_mod_slots.contains(&sr);
                                        if let Some(s) = mod_ns.get(&sr) {
                                            sub.extend(s.iter().copied());
                                        }
                                        if let Some(s) = mod_ns_conts.get(&sr) {
                                            sub.extend(s.iter().copied());
                                        }
                                        if let Some(s) = mod_callables.get(&sr) {
                                            cals.extend(s.iter().copied());
                                        }
                                        if let Some(s) = mod_callable_conts.get(&sr) {
                                            cals.extend(s.iter().copied());
                                            ccals.extend(s.iter().copied());
                                        }
                                        for ms_opt in [mod_sites.get(&sr), mod_pta_sites.get(&sr)] {
                                            if let Some(ms) = ms_opt {
                                                subsites.extend(ms.iter().copied());
                                                for &cs in ms {
                                                    any_v |= val_pta_sites.contains(&cs);
                                                    any_i |= inst_pta_sites.contains(&cs);
                                                    if let Some(sns) = ns_pta_sites.get(&cs) {
                                                        sub.extend(sns.iter().copied());
                                                    }
                                                    if let Some(sels) = site_elems.get(&cs) {
                                                        els.extend(sels.iter().copied());
                                                    }
                                                }
                                            }
                                        }
                                        if let Some(mus) = mod_unsited_subsites.get(&sr) {
                                            usubs.extend(mus.iter().copied());
                                        }
                                        if let Some(s) = mod_elems.get(&sr) {
                                            els.extend(s.iter().copied());
                                        }
                                    }
                                }
                                if let Some(sub_map) = links.namespace_submodules(ncid) {
                                    for &scid in sub_map.values().flatten() {
                                        sub.insert(scid);
                                    }
                                }
                            }
                            (any_v, any_i, any_u, sub, cals, ccals, subsites, usubs, els)
                        }};
                    }
                    macro_rules! apply_mod_slot {
                        ($sr:expr, $r:expr) => {{
                            apply_mod_slot!($sr, $r, true);
                        }};
                        ($sr:expr, $r:expr, $inc_pta:expr) => {{
                            let sr0 = $sr;
                            let r0 = $r;
                            let inc_pta: bool = $inc_pta;
                            if let Some(ms) = mod_sites.get(&sr0).cloned() {
                                changed |= site_state
                                    .extend_val_extra_sites_filtered(module, uses, oracle, r0, &ms);
                            }
                            if inc_pta && let Some(mps) = mod_pta_sites.get(&sr0).cloned() {
                                changed |= site_state.extend_val_extra_sites_filtered(
                                    module, uses, oracle, r0, &mps,
                                );
                            }
                            if let Some(mus) = mod_unsited_subsites.get(&sr0).cloned() {
                                changed |= site_state.mark_unsited_subsites_carrier(uses, r0, &mus);
                            }
                            if unsited_cont_mod_slots.contains(&sr0) {
                                changed |= site_state.mark_may_unsited_cont(r0);
                            }
                            if tainted_mod_vals.contains(&sr0) {
                                changed |= tainted_vals.insert(r0);
                            }
                            if tainted_mod_insts.contains(&sr0) {
                                changed |= tainted_inst_vals.insert(r0);
                            }
                            if tainted_mod_val_conts.contains(&sr0) {
                                mark_val_cont!(r0, iid);
                            }
                            if tainted_mod_inst_conts.contains(&sr0) {
                                mark_inst_cont!(r0, iid);
                            }
                            if let Some(s) = mod_ns.get(&sr0).cloned() {
                                changed |= extend_set(ns_vals.entry(r0).or_default(), &s);
                            }
                            if let Some(s) = mod_ns_conts.get(&sr0).cloned() {
                                mark_ns_cont!(r0, iid, &s);
                            }
                            if let Some(s) = mod_callables.get(&sr0).cloned() {
                                changed |= extend_set(callable_vals.entry(r0).or_default(), &s);
                            }
                            if let Some(s) = mod_callable_conts.get(&sr0).cloned() {
                                changed |= site_state.mark_ccals_carrier(uses, r0, &s);
                            }
                            if let Some(s) = mod_elems.get(&sr0).cloned() {
                                mark_elem_cont!(r0, iid, &s);
                            }
                        }};
                    }
                    macro_rules! store_named_global {
                        ($name:expr, $f:expr) => {{
                            let nm: Sym = $name;
                            let fr: &DenseValFacts = $f;
                            if fr.tv {
                                changed |= tainted_global_vals.insert(nm);
                            }
                            if fr.ti {
                                changed |= tainted_global_insts.insert(nm);
                            }
                            if fr.tvc {
                                changed |= tainted_global_val_conts.insert(nm);
                            }
                            if fr.tic {
                                changed |= tainted_global_inst_conts.insert(nm);
                            }
                            if fr.may_unsited_cont {
                                changed |= unsited_cont_global_slots.insert(nm);
                            }
                            if !fr.ns.is_empty() {
                                changed |= extend_set(global_ns.entry(nm).or_default(), &fr.ns);
                            }
                            if !fr.nsc.is_empty() {
                                changed |=
                                    extend_set(global_ns_conts.entry(nm).or_default(), &fr.nsc);
                            }
                            if !fr.cals.is_empty() {
                                changed |=
                                    extend_set(global_callables.entry(nm).or_default(), &fr.cals);
                            }
                            if !fr.ccals.is_empty() {
                                changed |= extend_set(
                                    global_callable_conts.entry(nm).or_default(),
                                    &fr.ccals,
                                );
                            }
                            let all_cs = fr.all_csites();
                            if !all_cs.is_empty() {
                                changed |= extend_set(global_sites.entry(nm).or_default(), &all_cs);
                            }
                            if !fr.unsited_subsites.is_empty() {
                                changed |= extend_set(
                                    global_unsited_subsites.entry(nm).or_default(),
                                    &fr.unsited_subsites,
                                );
                            }
                            if !fr.els.is_empty() {
                                changed |= extend_set(global_elems.entry(nm).or_default(), &fr.els);
                            }
                        }};
                    }
                    macro_rules! apply_named_global {
                        ($name:expr, $r:expr) => {{
                            let nm: Sym = $name;
                            let r0: ValueId = $r;
                            let is_non_const = !module
                                .sym
                                .resolve(nm)
                                .is_some_and(is_non_container_global_const_name);
                            if is_non_const && !all_globals_sites.is_empty() {
                                changed |= site_state.extend_val_extra_sites_filtered(
                                    module,
                                    uses,
                                    oracle,
                                    r0,
                                    &all_globals_sites,
                                );
                            }
                            if let Some(s) = global_sites.get(&nm).cloned() {
                                changed |= site_state
                                    .extend_val_extra_sites_filtered(module, uses, oracle, r0, &s);
                            }
                            if is_non_const && !all_globals_unsited_subsites.is_empty() {
                                changed |= site_state.mark_unsited_subsites_carrier(
                                    uses,
                                    r0,
                                    &all_globals_unsited_subsites,
                                );
                            }
                            if let Some(s) = global_unsited_subsites.get(&nm).cloned() {
                                changed |= site_state.mark_unsited_subsites_carrier(uses, r0, &s);
                            }
                            if (is_non_const && all_globals_unsited_cont)
                                || unsited_cont_global_slots.contains(&nm)
                            {
                                changed |= site_state.mark_may_unsited_cont(r0);
                            }
                            if (is_non_const && all_globals_val_tainted)
                                || tainted_global_vals.contains(&nm)
                            {
                                changed |= tainted_vals.insert(r0);
                            }
                            if (is_non_const && all_globals_inst_tainted)
                                || tainted_global_insts.contains(&nm)
                            {
                                changed |= tainted_inst_vals.insert(r0);
                            }
                            if (is_non_const && all_globals_val_cont_tainted)
                                || tainted_global_val_conts.contains(&nm)
                            {
                                mark_val_cont!(r0, iid);
                            }
                            if (is_non_const && all_globals_inst_cont_tainted)
                                || tainted_global_inst_conts.contains(&nm)
                            {
                                mark_inst_cont!(r0, iid);
                            }
                            if is_non_const && !all_globals_ns.is_empty() {
                                changed |=
                                    extend_set(ns_vals.entry(r0).or_default(), &all_globals_ns);
                            }
                            if let Some(s) = global_ns.get(&nm).cloned() {
                                changed |= extend_set(ns_vals.entry(r0).or_default(), &s);
                            }
                            if is_non_const && !all_globals_ns_cont.is_empty() {
                                mark_ns_cont!(r0, iid, &all_globals_ns_cont);
                            }
                            if let Some(s) = global_ns_conts.get(&nm).cloned() {
                                mark_ns_cont!(r0, iid, &s);
                            }
                            if is_non_const && !all_globals_callables.is_empty() {
                                changed |= extend_set(
                                    callable_vals.entry(r0).or_default(),
                                    &all_globals_callables,
                                );
                            }
                            if let Some(s) = global_callables.get(&nm).cloned() {
                                changed |= extend_set(callable_vals.entry(r0).or_default(), &s);
                            }
                            if is_non_const && !all_globals_callable_cont.is_empty() {
                                changed |= site_state.mark_ccals_carrier(
                                    uses,
                                    r0,
                                    &all_globals_callable_cont,
                                );
                            }
                            if let Some(s) = global_callable_conts.get(&nm).cloned() {
                                changed |= site_state.mark_ccals_carrier(uses, r0, &s);
                            }
                            if is_non_const && !all_globals_elems.is_empty() {
                                mark_elem_cont!(r0, iid, &all_globals_elems);
                            }
                            if let Some(s) = global_elems.get(&nm).cloned() {
                                mark_elem_cont!(r0, iid, &s);
                            }
                        }};
                    }
                    macro_rules! copy_props_field_sensitive {
                        ($dst:expr, $src:expr, $inc_proto:expr, $excl_opt:expr, $src_ns:expr, $sels:expr, $at:expr) => {{
                            let dst_v: ValueId = $dst;
                            let src_v: ValueId = $src;
                            let inc_proto: bool = $inc_proto;
                            let excl_opt: Option<&erek_ir::collections::DetHashSet<Sym>> =
                                $excl_opt;
                            let src_ns_ref: &BTreeSet<ClassId> = $src_ns;
                            let sels_ref: &BTreeSet<ValueId> = $sels;
                            let copy_iid: InstId = $at;

                            let src_csites = if inc_proto {
                                site_state.read_csites(module, uses, oracle, src_v, copy_iid)
                            } else {
                                site_state
                                    .own_readable_csites(module, uses, oracle, src_v, copy_iid)
                            };
                            let dst_own =
                                site_state.own_csites(module, uses, oracle, dst_v, copy_iid);
                            let dst_unsited = site_state.has_may_unsited_cont(uses, dst_v);

                            for &ncid in src_ns_ref {
                                if let Some(exp_map) = links.namespace_exports(ncid) {
                                    for (&esym, slots) in exp_map {
                                        if excl_opt.is_some_and(|ex| ex.contains(&esym)) {
                                            continue;
                                        }
                                        let mut ecals = CallableSet::new();
                                        let mut eccals = CallableSet::new();
                                        let mut esubs = CsiteSet::new();
                                        let mut eusubs = CsiteSet::new();
                                        let mut eucont = false;
                                        for &sr in slots {
                                            eucont |= unsited_cont_mod_slots.contains(&sr);
                                            if let Some(s) = mod_callables.get(&sr) {
                                                ecals.extend(s.iter().copied());
                                            }
                                            if let Some(s) = mod_callable_conts.get(&sr) {
                                                ecals.extend(s.iter().copied());
                                                eccals.extend(s.iter().copied());
                                            }
                                            if let Some(s) = mod_sites.get(&sr) {
                                                esubs.extend(s.iter().copied());
                                            }
                                            if let Some(s) = mod_pta_sites.get(&sr) {
                                                esubs.extend(s.iter().copied());
                                            }
                                            if let Some(s) = mod_unsited_subsites.get(&sr) {
                                                eusubs.extend(s.iter().copied());
                                            }
                                        }
                                        write_cal_field!(
                                            dst_v,
                                            copy_iid,
                                            SiteCalField::Named(esym),
                                            &ecals,
                                            &eccals,
                                            &esubs,
                                            &eusubs
                                        );
                                        if eucont {
                                            mark_unsited_cont_in_cont!(
                                                dst_v,
                                                SiteCalField::Named(esym),
                                                copy_iid
                                            );
                                        }
                                    }
                                }
                            }

                            if excl_opt.is_none() {
                                if !dst_own.is_empty() && !src_csites.is_empty() {
                                    if site_state.is_whole_module_rung2 {
                                        let unmodeled_src = if !site_state
                                            .val_rung2_pta_complete
                                            .contains(dst_v.index())
                                            || !site_state
                                                .val_rung2_pta_complete
                                                .contains(src_v.index())
                                        {
                                            src_csites.clone()
                                        } else {
                                            let (src_non_pta, src_pta) = site_state
                                                .own_csites_split(
                                                    module, uses, oracle, src_v, copy_iid,
                                                );
                                            let mut u = if src_non_pta.is_empty() {
                                                CsiteSet::new()
                                            } else if inc_proto {
                                                site_state.expand_full_readable(&src_non_pta)
                                            } else {
                                                site_state.expand_own_readable(&src_non_pta)
                                            };
                                            if !src_pta.is_empty() {
                                                let pta_base = if inc_proto {
                                                    site_state.expand_with_proto(&src_pta)
                                                } else {
                                                    src_pta
                                                };
                                                u.extend(
                                                    site_state
                                                        .expand_unmodeled_copy_ancestors(&pta_base),
                                                );
                                            }
                                            u
                                        };
                                        if !unmodeled_src.is_empty() {
                                            changed |= site_state.add_unmodeled_copy_ancestors(
                                                &dst_own,
                                                &unmodeled_src,
                                            );
                                        }
                                    }
                                    changed |=
                                        site_state.add_own_copy_parents(&dst_own, &src_csites);
                                }
                                if let Some(psym) = module.sym.lookup("prototype")
                                    && !src_csites.is_empty()
                                    && dst_own.iter().any(|&cs| {
                                        site_state.direct_csite_to_proto_csite[cs as usize]
                                            != u32::MAX
                                    })
                                {
                                    let d_proto = site_state.deref_csites(
                                        module,
                                        &src_csites,
                                        SiteCalField::Named(psym),
                                        DenseDerefOut::default(),
                                    );
                                    for &cs_cls in &dst_own {
                                        let ps =
                                            site_state.direct_csite_to_proto_csite[cs_cls as usize];
                                        if ps != u32::MAX {
                                            for &cs_proto_val in &d_proto.subsites {
                                                changed |=
                                                    site_state.add_proto_parent(ps, cs_proto_val);
                                            }
                                        }
                                    }
                                }
                                if dst_unsited && !src_csites.is_empty() {
                                    let d_any = site_state.deref_csites(
                                        module,
                                        &src_csites,
                                        SiteCalField::Any,
                                        DenseDerefOut::default(),
                                    );
                                    changed |=
                                        site_state.mark_ccals_carrier(uses, dst_v, &d_any.cals);
                                    changed |=
                                        site_state.mark_ccals_carrier(uses, dst_v, &d_any.ccals);
                                    changed |= site_state.mark_unsited_subsites_carrier(
                                        uses,
                                        dst_v,
                                        &d_any.subsites,
                                    );
                                    changed |= site_state.mark_unsited_subsites_carrier(
                                        uses,
                                        dst_v,
                                        &d_any.unsited_subsites,
                                    );
                                    if src_csites
                                        .iter()
                                        .any(|cs| site_state.all_unsited_cont.contains(cs))
                                    {
                                        changed |= site_state.unsited_cont_carriers.insert(dst_v);
                                        changed |= site_state
                                            .unsited_cont_carriers
                                            .insert(uses.mov_root(dst_v));
                                    }
                                }
                                if !sels_ref.is_empty() {
                                    let mut icals = CallableSet::new();
                                    let mut iccals = CallableSet::new();
                                    let mut isubs = CsiteSet::new();
                                    let mut iusubs = CsiteSet::new();
                                    let mut iucont = false;
                                    for &el in sels_ref {
                                        let el_f = read_facts!(el, copy_iid);
                                        icals.extend(el_f.cals.iter().copied());
                                        iccals.extend(el_f.ccals.iter().copied());
                                        isubs.extend(el_f.all_csites());
                                        iusubs.extend(el_f.unsited_subsites);
                                        iucont |= el_f.may_unsited_cont;
                                    }
                                    write_cal_field!(
                                        dst_v,
                                        copy_iid,
                                        SiteCalField::Index,
                                        &icals,
                                        &iccals,
                                        &isubs,
                                        &iusubs
                                    );
                                    if iucont {
                                        mark_unsited_cont_in_cont!(
                                            dst_v,
                                            SiteCalField::Index,
                                            copy_iid
                                        );
                                    }
                                }
                                let pv_src = uses.mov_root(src_v);
                                let ucals = site_state.unsited_cals_of(uses, src_v);
                                let usubs = site_state.unsited_subsites_of(uses, src_v);
                                let src_ucont = site_state.has_may_unsited_cont(uses, src_v)
                                    || site_state.unsited_cont_carriers.contains(&src_v)
                                    || site_state.unsited_cont_carriers.contains(&pv_src);
                                if !ucals.is_empty() || !usubs.is_empty() {
                                    write_cal_field!(
                                        dst_v,
                                        copy_iid,
                                        SiteCalField::Any,
                                        &ucals,
                                        &ucals,
                                        &usubs,
                                        &usubs
                                    );
                                }
                                if src_ucont {
                                    mark_unsited_cont_in_cont!(dst_v, SiteCalField::Any, copy_iid);
                                }
                            } else {
                                site_state.mark_csites_escaped_pta(&src_csites);
                                let mut copied_syms: BTreeSet<Sym> = BTreeSet::new();
                                for &(cs, sym) in site_state.named_cals.keys() {
                                    if src_csites.contains(&cs) {
                                        copied_syms.insert(sym);
                                    }
                                }
                                for &(cs, sym) in site_state.named_ccals.keys() {
                                    if src_csites.contains(&cs) {
                                        copied_syms.insert(sym);
                                    }
                                }
                                for &(cs, sym) in site_state.named_subsites.keys() {
                                    if src_csites.contains(&cs) {
                                        copied_syms.insert(sym);
                                    }
                                }
                                for &(cs, sym) in site_state.named_pta_subsites.keys() {
                                    if src_csites.contains(&cs) {
                                        copied_syms.insert(sym);
                                    }
                                }
                                for &(cs, sym) in site_state.named_unsited_subsites.keys() {
                                    if src_csites.contains(&cs) {
                                        copied_syms.insert(sym);
                                    }
                                }
                                for &(cs, sym) in &site_state.named_unsited_cont {
                                    if src_csites.contains(&cs) {
                                        copied_syms.insert(sym);
                                    }
                                }
                                for sym in copied_syms {
                                    if excl_opt.is_some_and(|ex| ex.contains(&sym)) {
                                        continue;
                                    }
                                    let mut ncals = CallableSet::new();
                                    let mut nccals = CallableSet::new();
                                    let mut nsubs = CsiteSet::new();
                                    let mut nusubs = CsiteSet::new();
                                    let mut nucont = false;
                                    for &cs in &src_csites {
                                        nucont |=
                                            site_state.named_unsited_cont.contains(&(cs, sym));
                                        if let Some(c) = site_state.named_cals.get(&(cs, sym)) {
                                            ncals.extend(c.iter().copied());
                                        }
                                        if let Some(c) = site_state.named_ccals.get(&(cs, sym)) {
                                            ncals.extend(c.iter().copied());
                                            nccals.extend(c.iter().copied());
                                        }
                                        if let Some(s) = site_state.named_subsites.get(&(cs, sym)) {
                                            nsubs.extend(s.iter().copied());
                                        }
                                        if let Some(s) =
                                            site_state.named_pta_subsites.get(&(cs, sym))
                                        {
                                            nsubs.extend(s.iter().copied());
                                        }
                                        if let Some(s) =
                                            site_state.named_unsited_subsites.get(&(cs, sym))
                                        {
                                            nusubs.extend(s.iter().copied());
                                        }
                                    }
                                    write_cal_field!(
                                        dst_v,
                                        copy_iid,
                                        SiteCalField::Named(sym),
                                        &ncals,
                                        &nccals,
                                        &nsubs,
                                        &nusubs
                                    );
                                    if nucont {
                                        mark_unsited_cont_in_cont!(
                                            dst_v,
                                            SiteCalField::Named(sym),
                                            copy_iid
                                        );
                                    }
                                }

                                let mut copied_affs: BTreeSet<u32> = BTreeSet::new();
                                for &(cs, aid) in site_state.affix_cals.keys() {
                                    if src_csites.contains(&cs) {
                                        copied_affs.insert(aid);
                                    }
                                }
                                for &(cs, aid) in site_state.affix_ccals.keys() {
                                    if src_csites.contains(&cs) {
                                        copied_affs.insert(aid);
                                    }
                                }
                                for &(cs, aid) in site_state.affix_subsites.keys() {
                                    if src_csites.contains(&cs) {
                                        copied_affs.insert(aid);
                                    }
                                }
                                for &(cs, aid) in site_state.affix_pta_subsites.keys() {
                                    if src_csites.contains(&cs) {
                                        copied_affs.insert(aid);
                                    }
                                }
                                for &(cs, aid) in site_state.affix_unsited_subsites.keys() {
                                    if src_csites.contains(&cs) {
                                        copied_affs.insert(aid);
                                    }
                                }
                                for &(cs, aid) in &site_state.affix_unsited_cont {
                                    if src_csites.contains(&cs) {
                                        copied_affs.insert(aid);
                                    }
                                }
                                for aid in copied_affs {
                                    let mut acals = CallableSet::new();
                                    let mut accals = CallableSet::new();
                                    let mut asubs = CsiteSet::new();
                                    let mut ausubs = CsiteSet::new();
                                    let mut aucont = false;
                                    for &cs in &src_csites {
                                        aucont |=
                                            site_state.affix_unsited_cont.contains(&(cs, aid));
                                        if let Some(c) = site_state.affix_cals.get(&(cs, aid)) {
                                            acals.extend(c.iter().copied());
                                        }
                                        if let Some(c) = site_state.affix_ccals.get(&(cs, aid)) {
                                            acals.extend(c.iter().copied());
                                            accals.extend(c.iter().copied());
                                        }
                                        if let Some(s) = site_state.affix_subsites.get(&(cs, aid)) {
                                            asubs.extend(s.iter().copied());
                                        }
                                        if let Some(s) =
                                            site_state.affix_pta_subsites.get(&(cs, aid))
                                        {
                                            asubs.extend(s.iter().copied());
                                        }
                                        if let Some(s) =
                                            site_state.affix_unsited_subsites.get(&(cs, aid))
                                        {
                                            ausubs.extend(s.iter().copied());
                                        }
                                    }
                                    write_cal_field!(
                                        dst_v,
                                        copy_iid,
                                        SiteCalField::Affix(aid),
                                        &acals,
                                        &accals,
                                        &asubs,
                                        &ausubs
                                    );
                                    if aucont {
                                        mark_unsited_cont_in_cont!(
                                            dst_v,
                                            SiteCalField::Affix(aid),
                                            copy_iid
                                        );
                                    }
                                }

                                let mut icals = CallableSet::new();
                                let mut iccals = CallableSet::new();
                                let mut isubs = CsiteSet::new();
                                let mut iusubs = CsiteSet::new();
                                let mut iucont = false;
                                for &cs in &src_csites {
                                    iucont |= site_state.idx_unsited_cont.contains(&cs);
                                    if let Some(c) = site_state.idx_cals.get(&cs) {
                                        icals.extend(c.iter().copied());
                                    }
                                    if let Some(c) = site_state.idx_ccals.get(&cs) {
                                        icals.extend(c.iter().copied());
                                        iccals.extend(c.iter().copied());
                                    }
                                    if let Some(s) = site_state.idx_subsites.get(&cs) {
                                        isubs.extend(s.iter().copied());
                                    }
                                    if let Some(s) = site_state.idx_pta_subsites.get(&cs) {
                                        isubs.extend(s.iter().copied());
                                    }
                                    if let Some(s) = site_state.idx_unsited_subsites.get(&cs) {
                                        iusubs.extend(s.iter().copied());
                                    }
                                }
                                for &el in sels_ref {
                                    let el_f = read_facts!(el, copy_iid);
                                    icals.extend(el_f.cals.iter().copied());
                                    iccals.extend(el_f.ccals.iter().copied());
                                    isubs.extend(el_f.all_csites());
                                    iusubs.extend(el_f.unsited_subsites);
                                    iucont |= el_f.may_unsited_cont;
                                }
                                write_cal_field!(
                                    dst_v,
                                    copy_iid,
                                    SiteCalField::Index,
                                    &icals,
                                    &iccals,
                                    &isubs,
                                    &iusubs
                                );
                                if iucont {
                                    mark_unsited_cont_in_cont!(
                                        dst_v,
                                        SiteCalField::Index,
                                        copy_iid
                                    );
                                }

                                let pv_src = uses.mov_root(src_v);
                                let mut acals = site_state.unsited_cals_of(uses, src_v);
                                let mut accals = acals.clone();
                                let mut ausubs = site_state.unsited_subsites_of(uses, src_v);
                                let mut asubs = ausubs.clone();
                                let mut aucont = site_state.has_may_unsited_cont(uses, src_v)
                                    || site_state.unsited_cont_carriers.contains(&src_v)
                                    || site_state.unsited_cont_carriers.contains(&pv_src);
                                for &cs in &src_csites {
                                    aucont |= site_state.any_unsited_cont.contains(&cs);
                                    if let Some(c) = site_state.any_cals.get(&cs) {
                                        acals.extend(c.iter().copied());
                                    }
                                    if let Some(c) = site_state.any_ccals.get(&cs) {
                                        acals.extend(c.iter().copied());
                                        accals.extend(c.iter().copied());
                                    }
                                    if let Some(s) = site_state.any_subsites.get(&cs) {
                                        asubs.extend(s.iter().copied());
                                    }
                                    if let Some(s) = site_state.any_pta_subsites.get(&cs) {
                                        asubs.extend(s.iter().copied());
                                    }
                                    if let Some(s) = site_state.any_unsited_subsites.get(&cs) {
                                        ausubs.extend(s.iter().copied());
                                    }
                                }
                                write_cal_field!(
                                    dst_v,
                                    copy_iid,
                                    SiteCalField::Any,
                                    &acals,
                                    &accals,
                                    &asubs,
                                    &ausubs
                                );
                                if aucont {
                                    mark_unsited_cont_in_cont!(dst_v, SiteCalField::Any, copy_iid);
                                }
                            }
                        }};
                    }
                    macro_rules! apply_deref {
                        ($obj:expr, $r:expr, $field:expr) => {{
                            let o0 = $obj;
                            let r0 = $r;
                            let fld = $field;
                            let (o0_non_pta, o0_pta) =
                                site_state.own_csites_split(module, uses, oracle, o0, iid);
                            let mut o0_own = o0_non_pta.clone();
                            o0_own.extend(o0_pta.iter().copied());
                            let csites = site_state.expand_full_readable(&o0_own);
                            if let SiteCalField::Named(sym) = fld
                                && module.sym.resolve(sym) == Some("prototype")
                            {
                                let mut proto_csites = CsiteSet::new();
                                for &cs_cls in &o0_own {
                                    let ps =
                                        site_state.direct_csite_to_proto_csite[cs_cls as usize];
                                    if ps != u32::MAX {
                                        proto_csites.insert(ps);
                                    }
                                }
                                if !proto_csites.is_empty() {
                                    changed |= site_state.extend_val_extra_sites_filtered(
                                        module,
                                        uses,
                                        oracle,
                                        r0,
                                        &proto_csites,
                                    );
                                }
                            }
                            let need_subsites =
                                !site_state.val_only_used_as_callee.contains(r0.index())
                                    && !uses.all_user_insts(r0).is_empty();
                            if need_subsites {
                                let cs_lazy = site_state.inst_to_lazy_ext_csite[iid.index()];
                                if cs_lazy != u32::MAX
                                    && !site_state.val_rung2_may_complete.contains(r0.index())
                                    && oracle.may_sites_at(r0, iid).is_none()
                                    && o0_own.iter().any(|&cs| {
                                        site_state.is_external_origin_csite.contains(cs as usize)
                                    })
                                {
                                    let lazy_set = CsiteSet::from([cs_lazy]);
                                    changed |= site_state.extend_val_extra_sites_filtered(
                                        module, uses, oracle, r0, &lazy_set,
                                    );
                                }
                                if !site_state.val_rung2_may_complete.contains(r0.index())
                                    && (site_state.has_may_unsited_cont(uses, o0)
                                        || site_state.is_unsited_cont_in_container_field(
                                            module, uses, oracle, o0, fld, iid,
                                        ))
                                {
                                    changed |= site_state.mark_may_unsited_cont(r0);
                                }
                            }
                            if is_val_cont(
                                o0,
                                iid,
                                spread_assign_elem_overflow_fallback,
                                &val_containers,
                                &val_pta_sites,
                                &site_state,
                            ) {
                                changed |= tainted_vals.insert(r0);
                                changed |= val_containers.insert(r0);
                            }
                            if is_inst_cont(
                                o0,
                                iid,
                                spread_assign_elem_overflow_fallback,
                                &inst_containers,
                                &inst_pta_sites,
                                &site_state,
                            ) {
                                changed |= tainted_inst_vals.insert(r0);
                                changed |= inst_containers.insert(r0);
                            }
                            let c_ns =
                                lookup_ns_cont(o0, iid, &ns_containers, &ns_pta_sites, &site_state);
                            if !c_ns.is_empty() {
                                changed |= extend_set(ns_vals.entry(r0).or_default(), &c_ns);
                                changed |= extend_set(ns_containers.entry(r0).or_default(), &c_ns);
                            }
                            let u_ccals = site_state.unsited_cals_of(uses, o0);
                            let u_subs = if need_subsites {
                                site_state.unsited_subsites_of(uses, o0)
                            } else {
                                CsiteSet::new()
                            };
                            let init = DenseDerefOut {
                                cals: u_ccals.clone(),
                                ccals: u_ccals,
                                subsites: u_subs.clone(),
                                unsited_subsites: u_subs,
                            };
                            let esc_owned;
                            let pta_esc_opt = if !need_subsites {
                                None
                            } else if !site_state.is_whole_module_rung2
                                || !site_state.val_rung2_pta_complete.contains(o0.index())
                                || !site_state.val_rung2_pta_complete.contains(r0.index())
                            {
                                Some(&csites)
                            } else {
                                let mut esc = if o0_non_pta.is_empty() {
                                    CsiteSet::new()
                                } else {
                                    site_state.expand_full_readable(&o0_non_pta)
                                };
                                if !o0_pta.is_empty() {
                                    let pta_proto = site_state.expand_with_proto(&o0_pta);
                                    esc.extend(
                                        site_state.expand_unmodeled_copy_ancestors(&pta_proto),
                                    );
                                }
                                if esc.is_empty() {
                                    None
                                } else {
                                    esc_owned = esc;
                                    Some(&esc_owned)
                                }
                            };
                            let d = site_state.deref_csites_with_pta(
                                module,
                                &csites,
                                need_subsites,
                                pta_esc_opt,
                                fld,
                                init,
                            );
                            if need_subsites {
                                if !d.subsites.is_empty() {
                                    changed |= site_state.extend_val_extra_sites_filtered(
                                        module,
                                        uses,
                                        oracle,
                                        r0,
                                        &d.subsites,
                                    );
                                }
                                if !d.unsited_subsites.is_empty() {
                                    changed |= site_state
                                        .mark_single_unsited_subsites(r0, &d.unsited_subsites);
                                }
                            }
                            if !d.cals.is_empty() {
                                changed |=
                                    extend_set(callable_vals.entry(r0).or_default(), &d.cals);
                            }
                            if !d.ccals.is_empty() {
                                changed |= site_state.mark_single_ccals(r0, &d.ccals);
                            }
                            let obj_els =
                                lookup_elems(o0, iid, &container_elems, &site_elems, &site_state);
                            let mut nested = BTreeSet::new();
                            for ev in obj_els {
                                if value_may_be_mutable_container_in(module, uses, ev) {
                                    nested.extend(lookup_elems(
                                        ev,
                                        iid,
                                        &container_elems,
                                        &site_elems,
                                        &site_state,
                                    ));
                                }
                            }
                            if !nested.is_empty() {
                                changed |=
                                    extend_set(container_elems.entry(r0).or_default(), &nested);
                            }
                        }};
                    }

                    match &inst.op {
                        Op::DefineFunc { body, .. } => {
                            if let Some(r) = inst.result {
                                changed |=
                                    callable_vals.entry(r).or_default().insert((*body, false));
                            }
                        }
                        Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                            if let Some(r) = inst.result {
                                changed |= callable_vals
                                    .entry(r)
                                    .or_default()
                                    .insert((cls.ctor, false));
                            }
                            if let Some(h_val) = cls.heritage {
                                let cs_sub = site_state.inst_to_direct_csite[iid.index()];
                                let ps_sub = site_state.inst_to_proto_csite[iid.index()];
                                for cs_super in
                                    site_state.own_csites(module, uses, oracle, h_val, iid)
                                {
                                    if cs_sub != u32::MAX {
                                        changed |= site_state.add_proto_parent(cs_sub, cs_super);
                                    }
                                    let ps_super =
                                        site_state.direct_csite_to_proto_csite[cs_super as usize];
                                    if ps_sub != u32::MAX && ps_super != u32::MAX {
                                        changed |= site_state.add_proto_parent(ps_sub, ps_super);
                                    }
                                }
                            }
                        }
                        Op::LoadConst(cid) => {
                            if let Some(r) = inst.result
                                && let Some(ConstView::MethodRef { func, .. }) =
                                    module.consts.get(*cid)
                            {
                                changed |=
                                    callable_vals.entry(r).or_default().insert((func, false));
                            }
                        }
                        Op::AllocObject { shape } => {
                            if let Some(r) = inst.result {
                                let empty = CallableSet::new();
                                let mut mrefs = Vec::new();
                                match module.consts.get(*shape) {
                                    Some(ConstView::ObjectLiteral(entries)) => {
                                        for entry in entries {
                                            let field = match module.consts.get(entry.key) {
                                                Some(ConstView::String(sym)) => {
                                                    SiteCalField::Named(sym)
                                                }
                                                _ => SiteCalField::Any,
                                            };
                                            match module.consts.get(entry.value) {
                                                Some(ConstView::MethodRef { func, .. }) => {
                                                    let cals = CallableSet::from([(func, false)]);
                                                    write_cal_only!(r, iid, field, &cals, &empty);
                                                }
                                                _ => {
                                                    mrefs.clear();
                                                    module.consts.collect_method_refs(
                                                        entry.value,
                                                        &mut mrefs,
                                                    );
                                                    if !mrefs.is_empty() {
                                                        let ccals: CallableSet = mrefs
                                                            .iter()
                                                            .map(|&mf| (mf, false))
                                                            .collect();
                                                        write_cal_only!(
                                                            r, iid, field, &empty, &ccals
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    _ => {
                                        module.consts.collect_method_refs(*shape, &mut mrefs);
                                        if !mrefs.is_empty() {
                                            let cals: CallableSet =
                                                mrefs.into_iter().map(|mf| (mf, false)).collect();
                                            write_cal_only!(
                                                r,
                                                iid,
                                                SiteCalField::Any,
                                                &cals,
                                                &cals
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        Op::AllocArray {
                            shape: Some(shape), ..
                        } => {
                            if let Some(r) = inst.result {
                                let mut mrefs = Vec::new();
                                match module.consts.get(*shape) {
                                    Some(ConstView::ArrayLiteral(elems)) => {
                                        let mut cals = CallableSet::new();
                                        let mut ccals = CallableSet::new();
                                        for &el_cid in elems {
                                            match module.consts.get(el_cid) {
                                                Some(ConstView::MethodRef { func, .. }) => {
                                                    cals.insert((func, false));
                                                }
                                                _ => {
                                                    mrefs.clear();
                                                    module
                                                        .consts
                                                        .collect_method_refs(el_cid, &mut mrefs);
                                                    for &mf in &mrefs {
                                                        ccals.insert((mf, false));
                                                    }
                                                }
                                            }
                                        }
                                        write_cal_only!(r, iid, SiteCalField::Index, &cals, &ccals);
                                    }
                                    _ => {
                                        module.consts.collect_method_refs(*shape, &mut mrefs);
                                        if !mrefs.is_empty() {
                                            let cals: CallableSet =
                                                mrefs.into_iter().map(|mf| (mf, false)).collect();
                                            write_cal_only!(
                                                r,
                                                iid,
                                                SiteCalField::Index,
                                                &cals,
                                                &cals
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        Op::GetModuleNamespace { index } => {
                            if let Some(r) = inst.result
                                && let Some(ncid) = links.namespace_target(fd.class_id, *index)
                            {
                                changed |= ns_vals.entry(r).or_default().insert(ncid);
                            }
                        }
                        Op::AllocClosure { func } => {
                            if let Some(r) = inst.result {
                                let mut cals = lookup_cals(*func, iid, &callable_vals);
                                if let Some(cf) = peel_closure_func_val(module, r) {
                                    cals.insert((cf, false));
                                }
                                if !cals.is_empty() {
                                    changed |=
                                        extend_set(callable_vals.entry(r).or_default(), &cals);
                                }
                            }
                        }
                        Op::DefineMethod {
                            object, name, func, ..
                        } => {
                            let f = read_facts!(*func, iid);
                            if !f.cals.is_empty()
                                && let Some(r) = inst.result
                            {
                                changed |= extend_set(callable_vals.entry(r).or_default(), &f.cals);
                            }
                            let val_cs = f.all_csites();
                            write_cal_field!(
                                *object,
                                iid,
                                SiteCalField::Named(*name),
                                &f.cals,
                                &f.ccals,
                                &val_cs,
                                &f.unsited_subsites
                            );
                            if f.may_unsited_cont {
                                mark_unsited_cont_in_cont!(
                                    *object,
                                    SiteCalField::Named(*name),
                                    iid
                                );
                            }
                            let els = BTreeSet::from([*func, uses.mov_root(*func)]);
                            mark_elem_cont!(*object, iid, &els);
                        }
                        Op::Mov { src }
                        | Op::ThrowUndefinedIfHole { value: src, .. }
                        | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                            if let Some(r) = inst.result {
                                let is_mov = matches!(inst.op, Op::Mov { .. });
                                let f = read_facts!(*src, iid);
                                apply_carrier!(r, &f, is_mov, false);
                            }
                        }
                        Op::Phi { entries } => {
                            if let Some(r) = inst.result {
                                let mut pf = DenseValFacts::default();
                                for entry in entries {
                                    if edge_is_pruned_exceptional(module, &entry.edge) {
                                        continue;
                                    }
                                    let ef = read_facts!(entry.value, iid);
                                    pf.merge_from(&ef);
                                }
                                apply_carrier!(r, &pf, true, false);
                            }
                        }
                        Op::LoadProp { object, name } => {
                            if let Some(r) = inst.result {
                                let obj_ns = lookup_ns(*object, &ns_vals);
                                for ncid in obj_ns {
                                    if let Some(slots) =
                                        links.namespace_exports(ncid).and_then(|m| m.get(name))
                                    {
                                        for &sr in slots {
                                            apply_mod_slot!(sr, r);
                                        }
                                    }
                                    if let Some(subs) =
                                        links.namespace_submodules(ncid).and_then(|m| m.get(name))
                                    {
                                        for &scid in subs {
                                            changed |= ns_vals.entry(r).or_default().insert(scid);
                                        }
                                    }
                                }
                                if receiver_hits_unsealed(
                                    *object,
                                    iid,
                                    &tainted_inst_vals,
                                    &site_state,
                                ) {
                                    changed |= tainted_vals.insert(r);
                                }
                                if is_gobj(fi, *object) {
                                    apply_named_global!(*name, r);
                                }
                                apply_deref!(*object, r, SiteCalField::Named(*name));
                            }
                        }
                        Op::LoadPropDyn { object, key } => {
                            if let Some(r) = inst.result
                                && !dead_correlated_load_vals.contains(r.index())
                            {
                                let fk = classify_dyn_prop_key(module, *key);
                                let resolved_fields: Vec<SiteCalField> = match fk {
                                    FieldKey::Named(_) | FieldKey::AnyIndex => {
                                        vec![SiteCalField::from_field_key(fk)]
                                    }
                                    FieldKey::AnyDynamic => dyn_key_classifier
                                        .resolve_fields(module, uses, *key, &widened_dyn_key_funcs)
                                        .to_vec(),
                                };
                                let all_named = resolved_fields
                                    .iter()
                                    .all(|rf| matches!(rf, SiteCalField::Named(_)));
                                let obj_ns = lookup_ns(*object, &ns_vals);
                                for ncid in obj_ns {
                                    if all_named {
                                        for &rf in &resolved_fields {
                                            if let SiteCalField::Named(s) = rf {
                                                if let Some(slots) = links
                                                    .namespace_exports(ncid)
                                                    .and_then(|m| m.get(&s))
                                                {
                                                    for &sr in slots {
                                                        apply_mod_slot!(sr, r);
                                                    }
                                                }
                                                if let Some(subs) = links
                                                    .namespace_submodules(ncid)
                                                    .and_then(|m| m.get(&s))
                                                {
                                                    for &scid in subs {
                                                        changed |= ns_vals
                                                            .entry(r)
                                                            .or_default()
                                                            .insert(scid);
                                                    }
                                                }
                                            }
                                        }
                                    } else {
                                        if let Some(exp_map) = links.namespace_exports(ncid) {
                                            for &sr in exp_map.values().flatten() {
                                                apply_mod_slot!(sr, r);
                                            }
                                        }
                                        if let Some(sub_map) = links.namespace_submodules(ncid) {
                                            for &scid in sub_map.values().flatten() {
                                                changed |=
                                                    ns_vals.entry(r).or_default().insert(scid);
                                            }
                                        }
                                    }
                                }
                                if receiver_hits_unsealed(
                                    *object,
                                    iid,
                                    &tainted_inst_vals,
                                    &site_state,
                                ) {
                                    changed |= tainted_vals.insert(r);
                                }
                                if is_gobj(fi, *object) {
                                    if all_named {
                                        for &rf in &resolved_fields {
                                            if let SiteCalField::Named(s) = rf {
                                                apply_named_global!(s, r);
                                            }
                                        }
                                    } else {
                                        let mut u_sites = all_globals_sites.clone();
                                        for gs in global_sites.values() {
                                            u_sites.extend(gs.iter().copied());
                                        }
                                        if !u_sites.is_empty() {
                                            changed |= site_state.extend_val_extra_sites_filtered(
                                                module, uses, oracle, r, &u_sites,
                                            );
                                        }
                                        let mut u_usubs = all_globals_unsited_subsites.clone();
                                        for gs in global_unsited_subsites.values() {
                                            u_usubs.extend(gs.iter().copied());
                                        }
                                        if !u_usubs.is_empty() {
                                            changed |= site_state
                                                .mark_unsited_subsites_carrier(uses, r, &u_usubs);
                                        }
                                        if all_globals_unsited_cont
                                            || !unsited_cont_global_slots.is_empty()
                                        {
                                            changed |= site_state.mark_may_unsited_cont(r);
                                        }
                                        if all_globals_val_tainted
                                            || !tainted_global_vals.is_empty()
                                        {
                                            changed |= tainted_vals.insert(r);
                                        }
                                        if all_globals_inst_tainted
                                            || !tainted_global_insts.is_empty()
                                        {
                                            changed |= tainted_inst_vals.insert(r);
                                        }
                                        if all_globals_val_cont_tainted
                                            || !tainted_global_val_conts.is_empty()
                                        {
                                            mark_val_cont!(r, iid);
                                        }
                                        if all_globals_inst_cont_tainted
                                            || !tainted_global_inst_conts.is_empty()
                                        {
                                            mark_inst_cont!(r, iid);
                                        }
                                        let mut u_ns = all_globals_ns.clone();
                                        for gs in global_ns.values() {
                                            u_ns.extend(gs.iter().copied());
                                        }
                                        if !u_ns.is_empty() {
                                            changed |=
                                                extend_set(ns_vals.entry(r).or_default(), &u_ns);
                                        }
                                        let mut u_nsc = all_globals_ns_cont.clone();
                                        for gs in global_ns_conts.values() {
                                            u_nsc.extend(gs.iter().copied());
                                        }
                                        if !u_nsc.is_empty() {
                                            mark_ns_cont!(r, iid, &u_nsc);
                                        }
                                        let mut u_cals = all_globals_callables.clone();
                                        for gs in global_callables.values() {
                                            u_cals.extend(gs.iter().copied());
                                        }
                                        if !u_cals.is_empty() {
                                            changed |= extend_set(
                                                callable_vals.entry(r).or_default(),
                                                &u_cals,
                                            );
                                        }
                                        let mut u_ccals = all_globals_callable_cont.clone();
                                        for gs in global_callable_conts.values() {
                                            u_ccals.extend(gs.iter().copied());
                                        }
                                        changed |= site_state.mark_ccals_carrier(uses, r, &u_ccals);
                                        let mut u_els = all_globals_elems.clone();
                                        for gs in global_elems.values() {
                                            u_els.extend(gs.iter().copied());
                                        }
                                        if !u_els.is_empty() {
                                            mark_elem_cont!(r, iid, &u_els);
                                        }
                                    }
                                }
                                for rf in resolved_fields {
                                    apply_deref!(*object, r, rf);
                                }
                            }
                        }
                        Op::LoadPropIdx { object, .. } => {
                            if let Some(r) = inst.result {
                                let obj_ns = lookup_ns(*object, &ns_vals);
                                for ncid in obj_ns {
                                    if let Some(exp_map) = links.namespace_exports(ncid) {
                                        for &sr in exp_map.values().flatten() {
                                            apply_mod_slot!(sr, r);
                                        }
                                    }
                                    if let Some(sub_map) = links.namespace_submodules(ncid) {
                                        for &scid in sub_map.values().flatten() {
                                            changed |= ns_vals.entry(r).or_default().insert(scid);
                                        }
                                    }
                                }
                                if receiver_hits_unsealed(
                                    *object,
                                    iid,
                                    &tainted_inst_vals,
                                    &site_state,
                                ) {
                                    changed |= tainted_vals.insert(r);
                                }
                                apply_deref!(*object, r, SiteCalField::Index);
                            }
                        }
                        Op::LoadSuper { this_value, .. } => {
                            if let Some(r) = inst.result {
                                if receiver_hits_unsealed(
                                    *this_value,
                                    iid,
                                    &tainted_inst_vals,
                                    &site_state,
                                ) {
                                    changed |= tainted_vals.insert(r);
                                }
                                if spread_assign_elem_overflow_fallback
                                    && value_may_be_mutable_container_in(module, uses, *this_value)
                                {
                                    changed |= tainted_vals.insert(r);
                                    changed |= tainted_inst_vals.insert(r);
                                    mark_val_cont!(r, iid);
                                    mark_inst_cont!(r, iid);
                                }
                            }
                        }
                        Op::PutLexVar {
                            slot, value, kind, ..
                        } => {
                            let f = read_facts!(*value, iid);
                            let all_cs = f.all_csites();
                            let eids = static_lex_env.env_ids_at(iid);
                            if *kind == LexEnvKind::Patch || eids.is_empty() {
                                let key = (fd.class_id, *slot);
                                if f.tv {
                                    changed |= tainted_unmapped_lex_vals.insert(key);
                                }
                                if f.ti {
                                    changed |= tainted_unmapped_lex_insts.insert(key);
                                }
                                if f.tvc {
                                    changed |= tainted_unmapped_lex_val_conts.insert(key);
                                }
                                if f.tic {
                                    changed |= tainted_unmapped_lex_inst_conts.insert(key);
                                }
                                if f.may_unsited_cont {
                                    changed |= unsited_cont_unmapped_lex_slots.insert(key);
                                }
                                if !f.ns.is_empty() {
                                    changed |=
                                        extend_set(unmapped_lex_ns.entry(key).or_default(), &f.ns);
                                }
                                if !f.nsc.is_empty() {
                                    changed |= extend_set(
                                        unmapped_lex_ns_conts.entry(key).or_default(),
                                        &f.nsc,
                                    );
                                }
                                if !f.cals.is_empty() {
                                    changed |= extend_set(
                                        unmapped_lex_callables.entry(key).or_default(),
                                        &f.cals,
                                    );
                                }
                                if !f.ccals.is_empty() {
                                    changed |= extend_set(
                                        unmapped_lex_callable_conts.entry(key).or_default(),
                                        &f.ccals,
                                    );
                                }
                                if !all_cs.is_empty() {
                                    changed |= extend_set(
                                        unmapped_lex_sites.entry(key).or_default(),
                                        &all_cs,
                                    );
                                }
                                if !f.unsited_subsites.is_empty() {
                                    changed |= extend_set(
                                        unmapped_lex_unsited_subsites.entry(key).or_default(),
                                        &f.unsited_subsites,
                                    );
                                }
                                if !f.els.is_empty() {
                                    changed |= extend_set(
                                        unmapped_lex_elems.entry(key).or_default(),
                                        &f.els,
                                    );
                                }
                            } else {
                                let pta_val_complete = site_state.is_whole_module_rung2
                                    && site_state.val_rung2_pta_complete.contains(value.index());
                                changed |= class_any_env_lex
                                    .entry((fd.class_id, *slot))
                                    .or_default()
                                    .merge_from(&f, !pta_val_complete);
                                changed |= patch_any_env_lex
                                    .entry(*slot)
                                    .or_default()
                                    .merge_from(&f, !pta_val_complete);
                                for &eid in eids {
                                    let key = (eid, *slot);
                                    if f.tv {
                                        changed |= tainted_lex_vals.insert(key);
                                    }
                                    if f.ti {
                                        changed |= tainted_lex_insts.insert(key);
                                    }
                                    if f.tvc {
                                        changed |= tainted_lex_val_conts.insert(key);
                                    }
                                    if f.tic {
                                        changed |= tainted_lex_inst_conts.insert(key);
                                    }
                                    if f.may_unsited_cont {
                                        changed |= unsited_cont_lex_slots.insert(key);
                                    }
                                    if !f.ns.is_empty() {
                                        changed |=
                                            extend_set(lex_ns.entry(key).or_default(), &f.ns);
                                    }
                                    if !f.nsc.is_empty() {
                                        changed |= extend_set(
                                            lex_ns_conts.entry(key).or_default(),
                                            &f.nsc,
                                        );
                                    }
                                    if !f.cals.is_empty() {
                                        changed |= extend_set(
                                            lex_callables.entry(key).or_default(),
                                            &f.cals,
                                        );
                                    }
                                    if !f.ccals.is_empty() {
                                        changed |= extend_set(
                                            lex_callable_conts.entry(key).or_default(),
                                            &f.ccals,
                                        );
                                    }
                                    if !f.csites_non_pta.is_empty() {
                                        changed |= extend_set(
                                            lex_sites.entry(key).or_default(),
                                            &f.csites_non_pta,
                                        );
                                    }
                                    if !f.csites_pta.is_empty() {
                                        let dst_map = if pta_val_complete {
                                            &mut lex_pta_sites
                                        } else {
                                            &mut lex_sites
                                        };
                                        changed |= extend_set(
                                            dst_map.entry(key).or_default(),
                                            &f.csites_pta,
                                        );
                                    }
                                    if !f.unsited_subsites.is_empty() {
                                        changed |= extend_set(
                                            lex_unsited_subsites.entry(key).or_default(),
                                            &f.unsited_subsites,
                                        );
                                    }
                                    if !f.els.is_empty() {
                                        changed |=
                                            extend_set(lex_elems.entry(key).or_default(), &f.els);
                                    }
                                }
                            }
                        }
                        Op::GetLexVar { slot, kind, .. } => {
                            if let Some(r) = inst.result {
                                let s = *slot;
                                let is_patch = *kind == LexEnvKind::Patch;
                                let eids = static_lex_env.env_ids_at(iid);
                                let unmapped = is_patch || eids.is_empty();
                                let ukey = (fd.class_id, s);
                                let pta_lex_closed = site_state.is_whole_module_rung2
                                    && oracle.may_sites_at(r, iid).is_some();
                                let need_pta_lex_sites = if unmapped {
                                    !pta_lex_closed
                                } else {
                                    !site_state.is_whole_module_rung2
                                        || !site_state.val_rung2_pta_complete.contains(r.index())
                                };
                                let any_bucket = if unmapped {
                                    if is_patch {
                                        patch_any_env_lex.get(&s)
                                    } else {
                                        class_any_env_lex.get(&ukey)
                                    }
                                } else {
                                    None
                                };

                                let mut h_sites = CsiteSet::new();
                                if !pta_lex_closed && let Some(cs) = unmapped_lex_sites.get(&ukey) {
                                    h_sites.extend(cs.iter().copied());
                                }
                                if let Some(b) = any_bucket {
                                    h_sites.extend(b.sites.iter().copied());
                                    if need_pta_lex_sites {
                                        h_sites.extend(b.pta_sites.iter().copied());
                                    }
                                }
                                for &eid in eids {
                                    if let Some(cs) = lex_sites.get(&(eid, s)) {
                                        h_sites.extend(cs.iter().copied());
                                    }
                                    if need_pta_lex_sites
                                        && let Some(cs) = lex_pta_sites.get(&(eid, s))
                                    {
                                        h_sites.extend(cs.iter().copied());
                                    }
                                }
                                if !h_sites.is_empty() {
                                    changed |= site_state.extend_val_extra_sites_filtered(
                                        module, uses, oracle, r, &h_sites,
                                    );
                                }

                                let mut h_usubs = CsiteSet::new();
                                if let Some(cs) = unmapped_lex_unsited_subsites.get(&ukey) {
                                    h_usubs.extend(cs.iter().copied());
                                }
                                if let Some(b) = any_bucket {
                                    h_usubs.extend(b.unsited_subsites.iter().copied());
                                }
                                for &eid in eids {
                                    if let Some(cs) = lex_unsited_subsites.get(&(eid, s)) {
                                        h_usubs.extend(cs.iter().copied());
                                    }
                                }
                                if !h_usubs.is_empty() {
                                    changed |=
                                        site_state.mark_unsited_subsites_carrier(uses, r, &h_usubs);
                                }

                                if unsited_cont_unmapped_lex_slots.contains(&ukey)
                                    || any_bucket.is_some_and(|b| b.may_unsited_cont)
                                    || eids
                                        .iter()
                                        .any(|&eid| unsited_cont_lex_slots.contains(&(eid, s)))
                                {
                                    changed |= site_state.mark_may_unsited_cont(r);
                                }
                                if tainted_unmapped_lex_vals.contains(&ukey)
                                    || any_bucket.is_some_and(|b| b.tv)
                                    || eids.iter().any(|&eid| tainted_lex_vals.contains(&(eid, s)))
                                {
                                    changed |= tainted_vals.insert(r);
                                }
                                if tainted_unmapped_lex_insts.contains(&ukey)
                                    || any_bucket.is_some_and(|b| b.ti)
                                    || eids
                                        .iter()
                                        .any(|&eid| tainted_lex_insts.contains(&(eid, s)))
                                {
                                    changed |= tainted_inst_vals.insert(r);
                                }
                                if tainted_unmapped_lex_val_conts.contains(&ukey)
                                    || any_bucket.is_some_and(|b| b.tvc)
                                    || eids
                                        .iter()
                                        .any(|&eid| tainted_lex_val_conts.contains(&(eid, s)))
                                {
                                    mark_val_cont!(r, iid);
                                }
                                if tainted_unmapped_lex_inst_conts.contains(&ukey)
                                    || any_bucket.is_some_and(|b| b.tic)
                                    || eids
                                        .iter()
                                        .any(|&eid| tainted_lex_inst_conts.contains(&(eid, s)))
                                {
                                    mark_inst_cont!(r, iid);
                                }
                                let mut h_ns = BTreeSet::new();
                                if let Some(cs) = unmapped_lex_ns.get(&ukey) {
                                    h_ns.extend(cs.iter().copied());
                                }
                                if let Some(b) = any_bucket {
                                    h_ns.extend(b.ns.iter().copied());
                                }
                                for &eid in eids {
                                    if let Some(cs) = lex_ns.get(&(eid, s)) {
                                        h_ns.extend(cs.iter().copied());
                                    }
                                }
                                if !h_ns.is_empty() {
                                    changed |= extend_set(ns_vals.entry(r).or_default(), &h_ns);
                                }

                                let mut h_nsc = BTreeSet::new();
                                if let Some(cs) = unmapped_lex_ns_conts.get(&ukey) {
                                    h_nsc.extend(cs.iter().copied());
                                }
                                if let Some(b) = any_bucket {
                                    h_nsc.extend(b.ns_conts.iter().copied());
                                }
                                for &eid in eids {
                                    if let Some(cs) = lex_ns_conts.get(&(eid, s)) {
                                        h_nsc.extend(cs.iter().copied());
                                    }
                                }
                                mark_ns_cont!(r, iid, &h_nsc);

                                let mut h_cals = CallableSet::new();
                                if let Some(cs) = unmapped_lex_callables.get(&ukey) {
                                    h_cals.extend(cs.iter().copied());
                                }
                                if let Some(b) = any_bucket {
                                    h_cals.extend(b.callables.iter().copied());
                                }
                                for &eid in eids {
                                    if let Some(cs) = lex_callables.get(&(eid, s)) {
                                        h_cals.extend(cs.iter().copied());
                                    }
                                }
                                if !h_cals.is_empty() {
                                    changed |=
                                        extend_set(callable_vals.entry(r).or_default(), &h_cals);
                                }

                                let mut h_ccals = CallableSet::new();
                                if let Some(cs) = unmapped_lex_callable_conts.get(&ukey) {
                                    h_ccals.extend(cs.iter().copied());
                                }
                                if let Some(b) = any_bucket {
                                    h_ccals.extend(b.callable_conts.iter().copied());
                                }
                                for &eid in eids {
                                    if let Some(cs) = lex_callable_conts.get(&(eid, s)) {
                                        h_ccals.extend(cs.iter().copied());
                                    }
                                }
                                changed |= site_state.mark_ccals_carrier(uses, r, &h_ccals);

                                let mut h_els = BTreeSet::new();
                                if let Some(cs) = unmapped_lex_elems.get(&ukey) {
                                    h_els.extend(cs.iter().copied());
                                }
                                if let Some(b) = any_bucket {
                                    h_els.extend(b.elems.iter().copied());
                                }
                                for &eid in eids {
                                    if let Some(cs) = lex_elems.get(&(eid, s)) {
                                        h_els.extend(cs.iter().copied());
                                    }
                                }
                                mark_elem_cont!(r, iid, &h_els);
                            }
                        }
                        Op::StoreModuleVar { index, value } => {
                            let sr = ModuleSlotRef {
                                class_id: fd.class_id,
                                slot: *index,
                            };
                            let f = read_facts!(*value, iid);
                            let pta_val_complete = site_state.is_whole_module_rung2
                                && site_state.val_rung2_pta_complete.contains(value.index());
                            if f.tv {
                                changed |= tainted_mod_vals.insert(sr);
                            }
                            if f.ti {
                                changed |= tainted_mod_insts.insert(sr);
                            }
                            if f.tvc {
                                changed |= tainted_mod_val_conts.insert(sr);
                            }
                            if f.tic {
                                changed |= tainted_mod_inst_conts.insert(sr);
                            }
                            if f.may_unsited_cont {
                                changed |= unsited_cont_mod_slots.insert(sr);
                            }
                            if !f.ns.is_empty() {
                                changed |= extend_set(mod_ns.entry(sr).or_default(), &f.ns);
                            }
                            if !f.nsc.is_empty() {
                                changed |= extend_set(mod_ns_conts.entry(sr).or_default(), &f.nsc);
                            }
                            if !f.cals.is_empty() {
                                changed |=
                                    extend_set(mod_callables.entry(sr).or_default(), &f.cals);
                            }
                            if !f.ccals.is_empty() {
                                changed |=
                                    extend_set(mod_callable_conts.entry(sr).or_default(), &f.ccals);
                            }
                            if !f.csites_non_pta.is_empty() {
                                changed |=
                                    extend_set(mod_sites.entry(sr).or_default(), &f.csites_non_pta);
                            }
                            if !f.csites_pta.is_empty() {
                                let dst_map = if pta_val_complete {
                                    &mut mod_pta_sites
                                } else {
                                    &mut mod_sites
                                };
                                changed |=
                                    extend_set(dst_map.entry(sr).or_default(), &f.csites_pta);
                            }
                            if !f.unsited_subsites.is_empty() {
                                changed |= extend_set(
                                    mod_unsited_subsites.entry(sr).or_default(),
                                    &f.unsited_subsites,
                                );
                            }
                            if !f.els.is_empty() {
                                changed |= extend_set(mod_elems.entry(sr).or_default(), &f.els);
                            }
                        }
                        Op::LoadModuleVar { index, kind } => {
                            if let Some(r) = inst.result {
                                let inc_pta = !site_state.is_whole_module_rung2
                                    || !site_state.val_rung2_pta_complete.contains(r.index());
                                if kind.is_local() {
                                    let sr = ModuleSlotRef {
                                        class_id: fd.class_id,
                                        slot: *index,
                                    };
                                    apply_mod_slot!(sr, r, inc_pta);
                                } else if let Some(t) = links.external_load(fd.class_id, *index) {
                                    for &ncid in &t.namespace_classes {
                                        changed |= ns_vals.entry(r).or_default().insert(ncid);
                                    }
                                    for &sr in &t.slots {
                                        apply_mod_slot!(sr, r, inc_pta);
                                    }
                                }
                            }
                        }
                        Op::StoreGlobal { name, value }
                        | Op::StoreGlobalRecord { name, value, .. }
                        | Op::TryStoreGlobal { name, value } => {
                            let f = read_facts!(*value, iid);
                            store_named_global!(*name, &f);
                        }
                        Op::TryGetGlobal { name, .. } => {
                            if let Some(r) = inst.result {
                                apply_named_global!(*name, r);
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
                            let f = read_facts!(*value, iid);
                            let mut vns = f.ns.clone();
                            vns.extend(f.nsc.iter().copied());
                            if is_gobj(fi, *object) {
                                store_named_global!(*name, &f);
                            }
                            let els = BTreeSet::from([*value, uses.mov_root(*value)]);
                            mark_elem_cont!(*object, iid, &els);
                            changed |= site_state.write_container_field_split(
                                module,
                                uses,
                                oracle,
                                *object,
                                *value,
                                iid,
                                SiteCalField::Named(*name),
                                &f,
                            );
                            if f.tv || f.tvc {
                                mark_val_cont!(*object, iid);
                            }
                            if f.ti || f.tic {
                                mark_inst_cont!(*object, iid);
                            }
                            if f.may_unsited_cont {
                                mark_unsited_cont_in_cont!(
                                    *object,
                                    SiteCalField::Named(*name),
                                    iid
                                );
                            }
                            mark_ns_cont!(*object, iid, &vns);
                        }
                        Op::StorePropIdx { object, value, .. }
                        | Op::StoreOwnPropIdx { object, value, .. } => {
                            let f = read_facts!(*value, iid);
                            if is_gobj(fi, *object) {
                                if f.tv && !all_globals_val_tainted {
                                    all_globals_val_tainted = true;
                                    changed = true;
                                }
                                if f.ti && !all_globals_inst_tainted {
                                    all_globals_inst_tainted = true;
                                    changed = true;
                                }
                                if f.tvc && !all_globals_val_cont_tainted {
                                    all_globals_val_cont_tainted = true;
                                    changed = true;
                                }
                                if f.tic && !all_globals_inst_cont_tainted {
                                    all_globals_inst_cont_tainted = true;
                                    changed = true;
                                }
                                if f.may_unsited_cont && !all_globals_unsited_cont {
                                    all_globals_unsited_cont = true;
                                    changed = true;
                                }
                                changed |= extend_set(&mut all_globals_ns, &f.ns);
                                changed |= extend_set(&mut all_globals_ns_cont, &f.nsc);
                                changed |= extend_set(&mut all_globals_callables, &f.cals);
                                changed |= extend_set(&mut all_globals_callable_cont, &f.ccals);
                                changed |= extend_set(&mut all_globals_sites, &f.all_csites());
                                changed |= extend_set(
                                    &mut all_globals_unsited_subsites,
                                    &f.unsited_subsites,
                                );
                                changed |= extend_set(&mut all_globals_elems, &f.els);
                            }
                            if f.tv || f.tvc {
                                mark_val_cont!(*object, iid);
                            }
                            if f.ti || f.tic {
                                mark_inst_cont!(*object, iid);
                            }
                            if f.may_unsited_cont {
                                mark_unsited_cont_in_cont!(*object, SiteCalField::Index, iid);
                            }
                            let mut vns = f.ns.clone();
                            vns.extend(f.nsc.iter().copied());
                            mark_ns_cont!(*object, iid, &vns);
                            changed |= site_state.write_container_field_split(
                                module,
                                uses,
                                oracle,
                                *object,
                                *value,
                                iid,
                                SiteCalField::Index,
                                &f,
                            );
                            let els = BTreeSet::from([*value, uses.mov_root(*value)]);
                            mark_elem_cont!(*object, iid, &els);
                        }
                        Op::ArraySpread { dst, src, .. } => {
                            let src_ns = lookup_ns(*src, &ns_vals);
                            let (
                                exp_v,
                                exp_i,
                                exp_u,
                                exp_sub,
                                mut scals,
                                mut sccals,
                                mut ssubs,
                                mut susubs,
                                mut all_els,
                            ) = expand_ns!(&src_ns);
                            if site_state.has_may_unsited_cont(uses, *src)
                                || exp_u
                                || site_state.is_unsited_cont_in_container_field(
                                    module,
                                    uses,
                                    oracle,
                                    *src,
                                    SiteCalField::Any,
                                    iid,
                                )
                            {
                                mark_unsited_cont_in_cont!(*dst, SiteCalField::Index, iid);
                            }
                            if exp_v
                                || tainted_vals.contains(src)
                                || is_val_cont(
                                    *src,
                                    iid,
                                    spread_assign_elem_overflow_fallback,
                                    &val_containers,
                                    &val_pta_sites,
                                    &site_state,
                                )
                                || receiver_hits_unsealed(
                                    *src,
                                    iid,
                                    &tainted_inst_vals,
                                    &site_state,
                                )
                            {
                                mark_val_cont!(*dst, iid);
                            }
                            if exp_i
                                || tainted_inst_vals.contains(src)
                                || is_inst_cont(
                                    *src,
                                    iid,
                                    spread_assign_elem_overflow_fallback,
                                    &inst_containers,
                                    &inst_pta_sites,
                                    &site_state,
                                )
                            {
                                mark_inst_cont!(*dst, iid);
                            }
                            let mut sns = src_ns;
                            sns.extend(exp_sub);
                            sns.extend(lookup_ns_cont(
                                *src,
                                iid,
                                &ns_containers,
                                &ns_pta_sites,
                                &site_state,
                            ));
                            mark_ns_cont!(*dst, iid, &sns);
                            let src_d = site_state.deref_field(
                                module,
                                uses,
                                oracle,
                                *src,
                                iid,
                                SiteCalField::Any,
                                true,
                            );
                            scals.extend(src_d.cals);
                            sccals.extend(src_d.ccals);
                            ssubs.extend(src_d.subsites);
                            susubs.extend(src_d.unsited_subsites);
                            let sels =
                                lookup_elems(*src, iid, &container_elems, &site_elems, &site_state);
                            for &el in &sels {
                                let el_f = read_facts!(el, iid);
                                scals.extend(el_f.cals.iter().copied());
                                sccals.extend(el_f.ccals.iter().copied());
                                ssubs.extend(el_f.all_csites());
                                susubs.extend(el_f.unsited_subsites);
                            }
                            write_cal_field!(
                                *dst,
                                iid,
                                SiteCalField::Index,
                                &scals,
                                &sccals,
                                &ssubs,
                                &susubs
                            );
                            all_els.extend(sels);
                            mark_elem_cont!(*dst, iid, &all_els);
                        }
                        Op::StorePropDyn { object, key, value }
                        | Op::StoreOwnPropDyn {
                            object, key, value, ..
                        } => {
                            if let Some(copy_src) = correlated_dyn_prop_copy_src(
                                module,
                                uses,
                                FuncId::new(fi as u32),
                                |v| is_gobj(fi, v),
                                *object,
                                *key,
                                *value,
                            ) {
                                let src_ns = lookup_ns(copy_src, &ns_vals);
                                let (exp_v, exp_i, _, mut sub_ns, _, _, _, _, mut all_els) =
                                    expand_ns!(&src_ns);
                                if exp_v
                                    || is_val_cont(
                                        copy_src,
                                        iid,
                                        spread_assign_elem_overflow_fallback,
                                        &val_containers,
                                        &val_pta_sites,
                                        &site_state,
                                    )
                                    || receiver_hits_unsealed(
                                        copy_src,
                                        iid,
                                        &tainted_inst_vals,
                                        &site_state,
                                    )
                                {
                                    mark_val_cont!(*object, iid);
                                }
                                if exp_i
                                    || is_inst_cont(
                                        copy_src,
                                        iid,
                                        spread_assign_elem_overflow_fallback,
                                        &inst_containers,
                                        &inst_pta_sites,
                                        &site_state,
                                    )
                                {
                                    mark_inst_cont!(*object, iid);
                                }
                                sub_ns.extend(lookup_ns_cont(
                                    copy_src,
                                    iid,
                                    &ns_containers,
                                    &ns_pta_sites,
                                    &site_state,
                                ));
                                mark_ns_cont!(*object, iid, &sub_ns);
                                let sels = lookup_elems(
                                    copy_src,
                                    iid,
                                    &container_elems,
                                    &site_elems,
                                    &site_state,
                                );
                                copy_props_field_sensitive!(
                                    *object, copy_src, true, None, &src_ns, &sels, iid
                                );
                                all_els.extend(sels);
                                mark_elem_cont!(*object, iid, &all_els);
                            } else {
                                let fk = classify_dyn_prop_key(module, *key);
                                let resolved_fields: Vec<SiteCalField> = match fk {
                                    FieldKey::Named(_) | FieldKey::AnyIndex => {
                                        vec![SiteCalField::from_field_key(fk)]
                                    }
                                    FieldKey::AnyDynamic => dyn_key_classifier
                                        .resolve_fields(module, uses, *key, &widened_dyn_key_funcs)
                                        .to_vec(),
                                };
                                let all_named = resolved_fields
                                    .iter()
                                    .all(|rf| matches!(rf, SiteCalField::Named(_)));
                                let f = read_facts!(*value, iid);
                                let mut vns = f.ns.clone();
                                vns.extend(f.nsc.iter().copied());
                                let is_g = is_gobj(fi, *object);
                                if is_g {
                                    if all_named {
                                        for &rf in &resolved_fields {
                                            if let SiteCalField::Named(s) = rf {
                                                store_named_global!(s, &f);
                                            }
                                        }
                                    } else {
                                        if f.tv && !all_globals_val_tainted {
                                            all_globals_val_tainted = true;
                                            changed = true;
                                        }
                                        if f.ti && !all_globals_inst_tainted {
                                            all_globals_inst_tainted = true;
                                            changed = true;
                                        }
                                        if f.tvc && !all_globals_val_cont_tainted {
                                            all_globals_val_cont_tainted = true;
                                            changed = true;
                                        }
                                        if f.tic && !all_globals_inst_cont_tainted {
                                            all_globals_inst_cont_tainted = true;
                                            changed = true;
                                        }
                                        if f.may_unsited_cont && !all_globals_unsited_cont {
                                            all_globals_unsited_cont = true;
                                            changed = true;
                                        }
                                        changed |= extend_set(&mut all_globals_ns, &f.ns);
                                        changed |= extend_set(&mut all_globals_ns_cont, &f.nsc);
                                        changed |= extend_set(&mut all_globals_callables, &f.cals);
                                        changed |=
                                            extend_set(&mut all_globals_callable_cont, &f.ccals);
                                        changed |=
                                            extend_set(&mut all_globals_sites, &f.all_csites());
                                        changed |= extend_set(
                                            &mut all_globals_unsited_subsites,
                                            &f.unsited_subsites,
                                        );
                                        changed |= extend_set(&mut all_globals_elems, &f.els);
                                    }
                                }
                                let els = BTreeSet::from([*value, uses.mov_root(*value)]);
                                mark_elem_cont!(*object, iid, &els);
                                for &rf in &resolved_fields {
                                    changed |= site_state.write_container_field_split(
                                        module, uses, oracle, *object, *value, iid, rf, &f,
                                    );
                                }
                                if f.tv || f.tvc {
                                    mark_val_cont!(*object, iid);
                                }
                                if f.ti || f.tic {
                                    mark_inst_cont!(*object, iid);
                                }
                                if f.may_unsited_cont {
                                    for &rf in &resolved_fields {
                                        mark_unsited_cont_in_cont!(*object, rf, iid);
                                    }
                                }
                                mark_ns_cont!(*object, iid, &vns);
                            }
                        }
                        Op::CopyDataProps { dst, src } => {
                            let src_ns = lookup_ns(*src, &ns_vals);
                            let (exp_v, exp_i, _, mut sub_ns, _, _, _, _, mut all_els) =
                                expand_ns!(&src_ns);
                            if exp_v
                                || is_val_cont(
                                    *src,
                                    iid,
                                    spread_assign_elem_overflow_fallback,
                                    &val_containers,
                                    &val_pta_sites,
                                    &site_state,
                                )
                                || receiver_hits_unsealed(
                                    *src,
                                    iid,
                                    &tainted_inst_vals,
                                    &site_state,
                                )
                            {
                                mark_val_cont!(*dst, iid);
                            }
                            if exp_i
                                || is_inst_cont(
                                    *src,
                                    iid,
                                    spread_assign_elem_overflow_fallback,
                                    &inst_containers,
                                    &inst_pta_sites,
                                    &site_state,
                                )
                            {
                                mark_inst_cont!(*dst, iid);
                            }
                            sub_ns.extend(lookup_ns_cont(
                                *src,
                                iid,
                                &ns_containers,
                                &ns_pta_sites,
                                &site_state,
                            ));
                            mark_ns_cont!(*dst, iid, &sub_ns);
                            let sels =
                                lookup_elems(*src, iid, &container_elems, &site_elems, &site_state);
                            copy_props_field_sensitive!(
                                *dst, *src, false, None, &src_ns, &sels, iid
                            );
                            all_els.extend(sels);
                            mark_elem_cont!(*dst, iid, &all_els);
                        }
                        Op::CreateObjectWithExcludedKeys { obj, keys } => {
                            if let Some(r) = inst.result {
                                let excl = collect_excluded_key_syms(module, keys);
                                let obj_ns = lookup_ns(*obj, &ns_vals);
                                let (exp_v, exp_i, _, mut sub_ns, _, _, _, _, mut all_els) =
                                    expand_ns!(&obj_ns);
                                if exp_v
                                    || is_val_cont(
                                        *obj,
                                        iid,
                                        spread_assign_elem_overflow_fallback,
                                        &val_containers,
                                        &val_pta_sites,
                                        &site_state,
                                    )
                                    || receiver_hits_unsealed(
                                        *obj,
                                        iid,
                                        &tainted_inst_vals,
                                        &site_state,
                                    )
                                {
                                    mark_val_cont!(r, iid);
                                }
                                if exp_i
                                    || is_inst_cont(
                                        *obj,
                                        iid,
                                        spread_assign_elem_overflow_fallback,
                                        &inst_containers,
                                        &inst_pta_sites,
                                        &site_state,
                                    )
                                {
                                    mark_inst_cont!(r, iid);
                                }
                                sub_ns.extend(lookup_ns_cont(
                                    *obj,
                                    iid,
                                    &ns_containers,
                                    &ns_pta_sites,
                                    &site_state,
                                ));
                                mark_ns_cont!(r, iid, &sub_ns);
                                let oels = lookup_elems(
                                    *obj,
                                    iid,
                                    &container_elems,
                                    &site_elems,
                                    &site_state,
                                );
                                copy_props_field_sensitive!(
                                    r,
                                    *obj,
                                    false,
                                    (!excl.is_empty()).then_some(&excl),
                                    &obj_ns,
                                    &oels,
                                    iid
                                );
                                all_els.extend(oels);
                                mark_elem_cont!(r, iid, &all_els);
                            }
                        }
                        Op::Call {
                            callee,
                            this,
                            args,
                            kind,
                        } => {
                            if tainted_vals.contains(callee) && reopened_calls.set(iid.index()) {
                                changed = true;
                            }
                            let mut is_handled_builtin = false;
                            if let Some((fn_obj, m_sym)) =
                                callee_prop_load_with_uses(module, uses, *callee)
                            {
                                let fn_tainted = tainted_vals.contains(&fn_obj)
                                    || this.is_some_and(|t| tainted_vals.contains(&t));
                                let mut extra_targets = CallableSet::new();
                                let mut extra_this: Option<ValueId> = None;
                                let mut extra_args_list: Option<ValueId> = None;
                                let mut extra_pos_args: Option<&[ValueId]> = None;
                                let mut extra_spread_unpack_all: Vec<ValueId> = Vec::new();
                                let mut extra_spread_taints_this = false;
                                let mut is_reflect_construct = false;
                                let mut record_extra = true;

                                match module.sym.resolve(m_sym) {
                                    Some("call" | "apply") => {
                                        is_handled_builtin = true;
                                        let is_apply = module.sym.resolve(m_sym) == Some("apply");
                                        let is_refl =
                                            is_apply && is_object_or_reflect_global(module, fn_obj);
                                        let refl_tainted = if is_refl {
                                            if *kind == CallKind::Apply {
                                                let mut any_arg_tainted = false;
                                                for &a in args {
                                                    let d1 = site_state.deref_field(
                                                        module,
                                                        uses,
                                                        oracle,
                                                        a,
                                                        iid,
                                                        SiteCalField::Any,
                                                        true,
                                                    );
                                                    extra_targets.extend(d1.cals);
                                                    for el in lookup_elems(
                                                        a,
                                                        iid,
                                                        &container_elems,
                                                        &site_elems,
                                                        &site_state,
                                                    ) {
                                                        extra_targets.extend(lookup_cals(
                                                            el,
                                                            iid,
                                                            &callable_vals,
                                                        ));
                                                    }
                                                    let mut a_ns = lookup_ns(a, &ns_vals);
                                                    a_ns.extend(lookup_ns_cont(
                                                        a,
                                                        iid,
                                                        &ns_containers,
                                                        &ns_pta_sites,
                                                        &site_state,
                                                    ));
                                                    let (exp_v, _, _, _, exp_cals, _, _, _, _) =
                                                        expand_ns!(&a_ns);
                                                    extra_targets.extend(exp_cals);
                                                    if tainted_vals.contains(&a)
                                                        || is_val_cont(
                                                            a,
                                                            iid,
                                                            spread_assign_elem_overflow_fallback,
                                                            &val_containers,
                                                            &val_pta_sites,
                                                            &site_state,
                                                        )
                                                        || receiver_hits_unsealed(
                                                            a,
                                                            iid,
                                                            &tainted_inst_vals,
                                                            &site_state,
                                                        )
                                                        || exp_v
                                                    {
                                                        any_arg_tainted = true;
                                                    }
                                                }
                                                extra_spread_unpack_all.extend_from_slice(args);
                                                extra_spread_taints_this = true;
                                                any_arg_tainted
                                            } else {
                                                if let Some(&tv) = args.first() {
                                                    extra_targets.extend(lookup_cals(
                                                        tv,
                                                        iid,
                                                        &callable_vals,
                                                    ));
                                                }
                                                extra_this = args.get(1).copied();
                                                extra_args_list = args.get(2).copied();
                                                args.first()
                                                    .is_some_and(|a0| tainted_vals.contains(a0))
                                            }
                                        } else {
                                            extra_targets.extend(lookup_cals(
                                                fn_obj,
                                                iid,
                                                &callable_vals,
                                            ));
                                            if let Some(t) = *this {
                                                extra_targets.extend(lookup_cals(
                                                    t,
                                                    iid,
                                                    &callable_vals,
                                                ));
                                            }
                                            if *kind == CallKind::Apply {
                                                extra_spread_unpack_all.extend_from_slice(args);
                                                extra_spread_taints_this = true;
                                            } else {
                                                extra_this = args.first().copied();
                                                if is_apply {
                                                    extra_args_list = args.get(1).copied();
                                                } else {
                                                    extra_pos_args = args.get(1..);
                                                }
                                            }
                                            false
                                        };
                                        if (fn_tainted || refl_tainted)
                                            && reopened_calls.set(iid.index())
                                        {
                                            changed = true;
                                        }
                                    }
                                    Some("construct") => {
                                        if is_object_or_reflect_global(module, fn_obj) {
                                            is_handled_builtin = true;
                                            is_reflect_construct = true;
                                            if *kind == CallKind::Apply {
                                                let mut spread_tainted = false;
                                                for &a in args {
                                                    let d1 = site_state.deref_field(
                                                        module,
                                                        uses,
                                                        oracle,
                                                        a,
                                                        iid,
                                                        SiteCalField::Any,
                                                        true,
                                                    );
                                                    extra_targets.extend(d1.cals);
                                                    for el in lookup_elems(
                                                        a,
                                                        iid,
                                                        &container_elems,
                                                        &site_elems,
                                                        &site_state,
                                                    ) {
                                                        extra_targets.extend(lookup_cals(
                                                            el,
                                                            iid,
                                                            &callable_vals,
                                                        ));
                                                    }
                                                    let mut a_ns = lookup_ns(a, &ns_vals);
                                                    a_ns.extend(lookup_ns_cont(
                                                        a,
                                                        iid,
                                                        &ns_containers,
                                                        &ns_pta_sites,
                                                        &site_state,
                                                    ));
                                                    let (exp_v, _, _, _, exp_cals, _, _, _, _) =
                                                        expand_ns!(&a_ns);
                                                    extra_targets.extend(exp_cals);
                                                    if tainted_vals.contains(&a)
                                                        || is_val_cont(
                                                            a,
                                                            iid,
                                                            spread_assign_elem_overflow_fallback,
                                                            &val_containers,
                                                            &val_pta_sites,
                                                            &site_state,
                                                        )
                                                        || receiver_hits_unsealed(
                                                            a,
                                                            iid,
                                                            &tainted_inst_vals,
                                                            &site_state,
                                                        )
                                                        || exp_v
                                                    {
                                                        spread_tainted = true;
                                                    }
                                                }
                                                extra_spread_unpack_all.extend_from_slice(args);
                                                if spread_tainted && reopened_calls.set(iid.index())
                                                {
                                                    changed = true;
                                                }
                                            } else {
                                                if let Some(&tv) = args.first() {
                                                    extra_targets.extend(lookup_cals(
                                                        tv,
                                                        iid,
                                                        &callable_vals,
                                                    ));
                                                }
                                                if let Some(&nt_v) = args.get(2)
                                                    && let Some(r) = inst.result
                                                    && lookup_cals(nt_v, iid, &callable_vals)
                                                        .iter()
                                                        .any(|&(nf, _)| {
                                                            unsealed_ctors.get(nf.index())
                                                        })
                                                {
                                                    changed |= tainted_inst_vals.insert(r);
                                                }
                                                if (args
                                                    .first()
                                                    .is_some_and(|a0| tainted_vals.contains(a0))
                                                    || args.get(2).is_some_and(|a2| {
                                                        tainted_vals.contains(a2)
                                                    }))
                                                    && reopened_calls.set(iid.index())
                                                {
                                                    changed = true;
                                                }
                                                extra_args_list = args.get(1).copied();
                                            }
                                        }
                                    }
                                    Some("bind") => {
                                        is_handled_builtin = true;
                                        record_extra = false;
                                        let mut btargets = lookup_cals(fn_obj, iid, &callable_vals);
                                        if let Some(t) = *this {
                                            btargets.extend(lookup_cals(t, iid, &callable_vals));
                                        }
                                        if !btargets.is_empty()
                                            && let Some(r) = inst.result
                                        {
                                            for &(cf, _) in &btargets {
                                                changed |= callable_vals
                                                    .entry(r)
                                                    .or_default()
                                                    .insert((cf, true));
                                            }
                                        }
                                        extra_targets.extend(btargets);
                                        if *kind == CallKind::Apply {
                                            extra_spread_unpack_all.extend_from_slice(args);
                                            extra_spread_taints_this = true;
                                        } else {
                                            extra_this = args.first().copied();
                                            extra_pos_args = args.get(1..);
                                        }
                                        let any_arg_tainted = args.iter().any(|&a| {
                                            let mut a_ns = lookup_ns(a, &ns_vals);
                                            a_ns.extend(lookup_ns_cont(
                                                a,
                                                iid,
                                                &ns_containers,
                                                &ns_pta_sites,
                                                &site_state,
                                            ));
                                            let (exp_v, _, _, _, _, _, _, _, _) = expand_ns!(&a_ns);
                                            tainted_vals.contains(&a)
                                                || is_val_cont(
                                                    a,
                                                    iid,
                                                    spread_assign_elem_overflow_fallback,
                                                    &val_containers,
                                                    &val_pta_sites,
                                                    &site_state,
                                                )
                                                || receiver_hits_unsealed(
                                                    a,
                                                    iid,
                                                    &tainted_inst_vals,
                                                    &site_state,
                                                )
                                                || exp_v
                                        });
                                        if (fn_tainted || any_arg_tainted)
                                            && let Some(r) = inst.result
                                        {
                                            changed |= tainted_vals.insert(r);
                                        }
                                    }
                                    Some("assign") => {
                                        if is_object_or_reflect_global(module, fn_obj) {
                                            is_handled_builtin = true;
                                            if *kind == CallKind::Apply {
                                                let mut any_val = false;
                                                let mut any_inst = false;
                                                let mut any_unsited_cont = false;
                                                let mut arg_list_ovf = false;
                                                let mut any_nested_ovf = false;
                                                let mut any_ns_sub = BTreeSet::new();
                                                let mut any_cals = CallableSet::new();
                                                let mut any_ccals = CallableSet::new();
                                                let mut any_subsites = CsiteSet::new();
                                                let mut any_usubs = CsiteSet::new();
                                                let mut any_nested_elems = BTreeSet::new();
                                                let mut inner_dsts = BTreeSet::new();
                                                let mut elem_csites = CsiteSet::new();
                                                for &a0 in args {
                                                    if site_state.has_may_unsited_cont(uses, a0)
                                                        || site_state
                                                            .is_unsited_cont_in_container_field(
                                                                module,
                                                                uses,
                                                                oracle,
                                                                a0,
                                                                SiteCalField::Any,
                                                                iid,
                                                            )
                                                    {
                                                        any_unsited_cont = true;
                                                    }
                                                    let d1 = site_state.deref_field(
                                                        module,
                                                        uses,
                                                        oracle,
                                                        a0,
                                                        iid,
                                                        SiteCalField::Any,
                                                        true,
                                                    );
                                                    elem_csites.extend(d1.subsites);
                                                    let a_elems = lookup_elems(
                                                        a0,
                                                        iid,
                                                        &container_elems,
                                                        &site_elems,
                                                        &site_state,
                                                    );
                                                    if a_elems.len() > MAX_TRACKED_CONTAINER_ELEMS {
                                                        arg_list_ovf = true;
                                                    }
                                                    let mut c_ns = lookup_ns_cont(
                                                        a0,
                                                        iid,
                                                        &ns_containers,
                                                        &ns_pta_sites,
                                                        &site_state,
                                                    );
                                                    for &ev in &a_elems {
                                                        if site_state.has_may_unsited_cont(uses, ev)
                                                            || site_state
                                                                .is_unsited_cont_in_container_field(
                                                                    module,
                                                                    uses,
                                                                    oracle,
                                                                    ev,
                                                                    SiteCalField::Any,
                                                                    iid,
                                                                )
                                                        {
                                                            any_unsited_cont = true;
                                                        }
                                                        c_ns.extend(lookup_ns(ev, &ns_vals));
                                                        c_ns.extend(lookup_ns_cont(
                                                            ev,
                                                            iid,
                                                            &ns_containers,
                                                            &ns_pta_sites,
                                                            &site_state,
                                                        ));
                                                        let ev_d = site_state.deref_field(
                                                            module,
                                                            uses,
                                                            oracle,
                                                            ev,
                                                            iid,
                                                            SiteCalField::Any,
                                                            false,
                                                        );
                                                        any_cals.extend(ev_d.cals);
                                                        any_ccals.extend(ev_d.ccals);
                                                        any_subsites.extend(ev_d.subsites);
                                                        any_usubs.extend(ev_d.unsited_subsites);
                                                        let ev_els = lookup_elems(
                                                            ev,
                                                            iid,
                                                            &container_elems,
                                                            &site_elems,
                                                            &site_state,
                                                        );
                                                        if ev_els.len()
                                                            > MAX_TRACKED_CONTAINER_ELEMS
                                                        {
                                                            any_nested_ovf = true;
                                                        }
                                                        for &el in &ev_els {
                                                            let el_f = read_facts!(el, iid);
                                                            any_cals
                                                                .extend(el_f.cals.iter().copied());
                                                            any_ccals
                                                                .extend(el_f.ccals.iter().copied());
                                                            any_subsites.extend(el_f.all_csites());
                                                            any_usubs.extend(el_f.unsited_subsites);
                                                            any_unsited_cont |=
                                                                el_f.may_unsited_cont;
                                                        }
                                                        any_nested_elems.extend(ev_els);
                                                        if is_val_cont(
                                                            ev,
                                                            iid,
                                                            spread_assign_elem_overflow_fallback,
                                                            &val_containers,
                                                            &val_pta_sites,
                                                            &site_state,
                                                        ) || receiver_hits_unsealed(
                                                            ev,
                                                            iid,
                                                            &tainted_inst_vals,
                                                            &site_state,
                                                        ) {
                                                            any_val = true;
                                                        }
                                                        if is_inst_cont(
                                                            ev,
                                                            iid,
                                                            spread_assign_elem_overflow_fallback,
                                                            &inst_containers,
                                                            &inst_pta_sites,
                                                            &site_state,
                                                        ) {
                                                            any_val = true;
                                                            any_inst = true;
                                                        }
                                                    }
                                                    inner_dsts.extend(a_elems);
                                                    if inner_dsts.len()
                                                        > MAX_TRACKED_CONTAINER_ELEMS
                                                    {
                                                        arg_list_ovf = true;
                                                    }
                                                    let a0_only_ns = lookup_ns(a0, &ns_vals);
                                                    if !a0_only_ns.is_empty() {
                                                        let (
                                                            _,
                                                            _,
                                                            _,
                                                            _,
                                                            _,
                                                            _,
                                                            exp0_subs,
                                                            _,
                                                            a0_exp_els,
                                                        ) = expand_ns!(&a0_only_ns);
                                                        elem_csites.extend(exp0_subs);
                                                        if a0_exp_els
                                                            .iter()
                                                            .copied()
                                                            .filter(|&ev| {
                                                                value_may_be_mutable_container_in(
                                                                    module, uses, ev,
                                                                )
                                                            })
                                                            .count()
                                                            > MAX_TRACKED_CONTAINER_ELEMS
                                                        {
                                                            arg_list_ovf = true;
                                                        }
                                                    }
                                                    let mut a_ns = a0_only_ns;
                                                    a_ns.extend(c_ns.iter().copied());
                                                    let (
                                                        exp_v,
                                                        exp_i,
                                                        exp_u,
                                                        exp_sub,
                                                        exp_cals,
                                                        exp_ccals,
                                                        exp_subs,
                                                        exp_usubs,
                                                        exp_els,
                                                    ) = expand_ns!(&a_ns);
                                                    any_unsited_cont |= exp_u;
                                                    if exp_els
                                                        .iter()
                                                        .copied()
                                                        .filter(|&ev| {
                                                            value_may_be_mutable_container_in(
                                                                module, uses, ev,
                                                            )
                                                        })
                                                        .count()
                                                        > MAX_TRACKED_CONTAINER_ELEMS
                                                    {
                                                        any_nested_ovf = true;
                                                    }
                                                    let a_ic = is_inst_cont(
                                                        a0,
                                                        iid,
                                                        spread_assign_elem_overflow_fallback,
                                                        &inst_containers,
                                                        &inst_pta_sites,
                                                        &site_state,
                                                    );
                                                    let a_vc = is_val_cont(
                                                        a0,
                                                        iid,
                                                        spread_assign_elem_overflow_fallback,
                                                        &val_containers,
                                                        &val_pta_sites,
                                                        &site_state,
                                                    );
                                                    let a_unsealed = receiver_hits_unsealed(
                                                        a0,
                                                        iid,
                                                        &tainted_inst_vals,
                                                        &site_state,
                                                    );
                                                    any_val |= exp_v || a_ic || a_vc || a_unsealed;
                                                    any_inst |= exp_i || a_ic;
                                                    any_ns_sub.extend(exp_sub);
                                                    any_ns_sub.extend(c_ns);
                                                    any_cals.extend(exp_cals);
                                                    any_ccals.extend(exp_ccals);
                                                    any_subsites.extend(exp_subs);
                                                    any_usubs.extend(exp_usubs);
                                                    any_nested_elems.extend(exp_els);
                                                }
                                                if !elem_csites.is_empty() {
                                                    for &cs in &elem_csites {
                                                        if val_pta_sites.contains(&cs)
                                                            || site_state
                                                                .is_unsealed_new_csite
                                                                .contains(cs as usize)
                                                        {
                                                            any_val = true;
                                                        }
                                                        if inst_pta_sites.contains(&cs) {
                                                            any_val = true;
                                                            any_inst = true;
                                                        }
                                                        if site_state.all_unsited_cont.contains(&cs)
                                                        {
                                                            any_unsited_cont = true;
                                                        }
                                                        if let Some(sns) =
                                                            ns_pta_sites.get(&cs).cloned()
                                                        {
                                                            let (
                                                                sv,
                                                                si,
                                                                su,
                                                                ssub,
                                                                scals,
                                                                sccals,
                                                                ssubs,
                                                                susubs,
                                                                sels,
                                                            ) = expand_ns!(&sns);
                                                            any_val |= sv;
                                                            any_inst |= si;
                                                            any_unsited_cont |= su;
                                                            any_ns_sub.extend(sns);
                                                            any_ns_sub.extend(ssub);
                                                            any_cals.extend(scals);
                                                            any_ccals.extend(sccals);
                                                            any_subsites.extend(ssubs);
                                                            any_usubs.extend(susubs);
                                                            any_nested_elems.extend(sels);
                                                        }
                                                        if let Some(sels) =
                                                            site_elems.get(&cs).cloned()
                                                        {
                                                            if sels.len()
                                                                > MAX_TRACKED_CONTAINER_ELEMS
                                                            {
                                                                any_nested_ovf = true;
                                                            }
                                                            for &el_v in &sels {
                                                                let el_f = read_facts!(el_v, iid);
                                                                any_cals.extend(
                                                                    el_f.cals.iter().copied(),
                                                                );
                                                                any_ccals.extend(
                                                                    el_f.ccals.iter().copied(),
                                                                );
                                                                any_subsites
                                                                    .extend(el_f.all_csites());
                                                                any_usubs
                                                                    .extend(el_f.unsited_subsites);
                                                                any_unsited_cont |=
                                                                    el_f.may_unsited_cont;
                                                            }
                                                            any_nested_elems.extend(sels);
                                                        }
                                                    }
                                                    let d_cs = site_state.deref_csites(
                                                        module,
                                                        &elem_csites,
                                                        SiteCalField::Any,
                                                        DenseDerefOut::default(),
                                                    );
                                                    any_cals.extend(d_cs.cals);
                                                    any_ccals.extend(d_cs.ccals);
                                                    any_subsites.extend(d_cs.subsites);
                                                    any_usubs.extend(d_cs.unsited_subsites);
                                                }
                                                if any_nested_elems
                                                    .iter()
                                                    .copied()
                                                    .filter(|&ev| {
                                                        value_may_be_mutable_container_in(
                                                            module, uses, ev,
                                                        )
                                                    })
                                                    .count()
                                                    > MAX_TRACKED_CONTAINER_ELEMS
                                                {
                                                    any_nested_ovf = true;
                                                }
                                                let any_ovf = arg_list_ovf || any_nested_ovf;
                                                if arg_list_ovf {
                                                    if reopened_calls.set(iid.index()) {
                                                        changed = true;
                                                    }
                                                    if !spread_assign_elem_overflow_fallback {
                                                        spread_assign_elem_overflow_fallback = true;
                                                        all_globals_val_tainted = true;
                                                        all_globals_inst_tainted = true;
                                                        all_globals_val_cont_tainted = true;
                                                        all_globals_inst_cont_tainted = true;
                                                        changed = true;
                                                    }
                                                } else if any_ovf
                                                    && (any_val
                                                        || any_inst
                                                        || !any_ns_sub.is_empty()
                                                        || !any_cals.is_empty()
                                                        || !any_ccals.is_empty()
                                                        || !any_subsites.is_empty()
                                                        || !any_usubs.is_empty())
                                                    && reopened_calls.set(iid.index())
                                                {
                                                    changed = true;
                                                }
                                                let a0_unsited: Vec<ValueId> = args
                                                    .iter()
                                                    .copied()
                                                    .filter(|&a0| {
                                                        site_state.has_may_unsited_cont(uses, a0)
                                                            || site_state
                                                                .is_unsited_cont_in_container_field(
                                                                    module,
                                                                    uses,
                                                                    oracle,
                                                                    a0,
                                                                    SiteCalField::Any,
                                                                    iid,
                                                                )
                                                    })
                                                    .collect();
                                                if let Some(r) = inst.result {
                                                    if !elem_csites.is_empty() {
                                                        changed |= site_state
                                                            .extend_val_extra_sites_filtered(
                                                                module,
                                                                uses,
                                                                oracle,
                                                                r,
                                                                &elem_csites,
                                                            );
                                                    }
                                                    if any_unsited_cont {
                                                        changed |=
                                                            site_state.mark_may_unsited_cont(r);
                                                    }
                                                }
                                                if any_val {
                                                    for &a0 in &a0_unsited {
                                                        mark_val_cont!(a0, iid);
                                                    }
                                                    for &dst in &inner_dsts {
                                                        mark_val_cont!(dst, iid);
                                                    }
                                                    for &cs in &elem_csites {
                                                        changed |= val_pta_sites.insert(cs);
                                                    }
                                                    if let Some(r) = inst.result {
                                                        mark_val_cont!(r, iid);
                                                    }
                                                }
                                                if any_inst {
                                                    for &a0 in &a0_unsited {
                                                        mark_inst_cont!(a0, iid);
                                                    }
                                                    for &dst in &inner_dsts {
                                                        mark_inst_cont!(dst, iid);
                                                    }
                                                    for &cs in &elem_csites {
                                                        changed |= inst_pta_sites.insert(cs);
                                                    }
                                                    if let Some(r) = inst.result {
                                                        mark_inst_cont!(r, iid);
                                                    }
                                                }
                                                if any_unsited_cont {
                                                    for &a0 in &a0_unsited {
                                                        mark_unsited_cont_in_cont!(
                                                            a0,
                                                            SiteCalField::Any,
                                                            iid
                                                        );
                                                    }
                                                    for &dst in &inner_dsts {
                                                        mark_unsited_cont_in_cont!(
                                                            dst,
                                                            SiteCalField::Any,
                                                            iid
                                                        );
                                                    }
                                                    for &cs in &elem_csites {
                                                        changed |= site_state
                                                            .extend_csite_unsited_cont(
                                                                module,
                                                                cs,
                                                                SiteCalField::Any,
                                                            );
                                                    }
                                                    if let Some(r) = inst.result {
                                                        mark_unsited_cont_in_cont!(
                                                            r,
                                                            SiteCalField::Any,
                                                            iid
                                                        );
                                                    }
                                                }
                                                if !any_ns_sub.is_empty() {
                                                    for &a0 in &a0_unsited {
                                                        mark_ns_cont!(a0, iid, &any_ns_sub);
                                                    }
                                                    for &dst in &inner_dsts {
                                                        mark_ns_cont!(dst, iid, &any_ns_sub);
                                                    }
                                                    for &cs in &elem_csites {
                                                        changed |= extend_set(
                                                            ns_pta_sites.entry(cs).or_default(),
                                                            &any_ns_sub,
                                                        );
                                                    }
                                                    if let Some(r) = inst.result {
                                                        mark_ns_cont!(r, iid, &any_ns_sub);
                                                    }
                                                }
                                                if !any_cals.is_empty()
                                                    || !any_ccals.is_empty()
                                                    || !any_subsites.is_empty()
                                                    || !any_usubs.is_empty()
                                                {
                                                    if !a0_unsited.is_empty() {
                                                        let mut a0_ccals = any_cals.clone();
                                                        a0_ccals.extend(any_ccals.iter().copied());
                                                        let mut a0_usubs = any_subsites.clone();
                                                        a0_usubs.extend(any_usubs.iter().copied());
                                                        let empty_cals = CallableSet::new();
                                                        let empty_subs = CsiteSet::new();
                                                        for &a0 in &a0_unsited {
                                                            write_cal_field!(
                                                                a0,
                                                                iid,
                                                                SiteCalField::Any,
                                                                &empty_cals,
                                                                &a0_ccals,
                                                                &empty_subs,
                                                                &a0_usubs
                                                            );
                                                        }
                                                    }
                                                    for &dst in &inner_dsts {
                                                        write_cal_field!(
                                                            dst,
                                                            iid,
                                                            SiteCalField::Any,
                                                            &any_cals,
                                                            &any_ccals,
                                                            &any_subsites,
                                                            &any_usubs
                                                        );
                                                    }
                                                    for &cs in &elem_csites {
                                                        changed |= site_state.extend_csite_field(
                                                            module,
                                                            cs,
                                                            SiteCalField::Any,
                                                            &any_cals,
                                                            &any_ccals,
                                                            &any_subsites,
                                                            &any_usubs,
                                                        );
                                                    }
                                                    if let Some(r) = inst.result {
                                                        write_cal_field!(
                                                            r,
                                                            iid,
                                                            SiteCalField::Any,
                                                            &any_cals,
                                                            &any_ccals,
                                                            &any_subsites,
                                                            &any_usubs
                                                        );
                                                    }
                                                }
                                                if !any_nested_elems.is_empty() {
                                                    let filt: BTreeSet<ValueId> = any_nested_elems
                                                        .iter()
                                                        .copied()
                                                        .filter(|&ev| {
                                                            value_may_be_mutable_container_in(
                                                                module, uses, ev,
                                                            )
                                                        })
                                                        .collect();
                                                    for &dst in &inner_dsts {
                                                        mark_elem_cont!(dst, iid, &filt);
                                                    }
                                                    if !filt.is_empty() {
                                                        for &cs in &elem_csites {
                                                            changed |= extend_set(
                                                                site_elems.entry(cs).or_default(),
                                                                &filt,
                                                            );
                                                        }
                                                    }
                                                    if let Some(r) = inst.result {
                                                        mark_elem_cont!(r, iid, &filt);
                                                    }
                                                }
                                            } else {
                                                if let Some(&dst) = args.first()
                                                    && let Some(r) = inst.result
                                                {
                                                    let dst_f = read_facts!(dst, iid);
                                                    apply_carrier!(r, &dst_f, false, true);
                                                }
                                                let mut any_src_val = false;
                                                let mut any_src_inst = false;
                                                let mut any_src_ns_sub = BTreeSet::new();
                                                let mut any_src_elems = BTreeSet::new();
                                                for &a in args.iter().skip(1) {
                                                    let a_ns = lookup_ns(a, &ns_vals);
                                                    let (
                                                        exp_v,
                                                        exp_i,
                                                        _,
                                                        exp_sub,
                                                        _,
                                                        _,
                                                        _,
                                                        _,
                                                        exp_els,
                                                    ) = expand_ns!(&a_ns);
                                                    any_src_val |= exp_v
                                                        || is_val_cont(
                                                            a,
                                                            iid,
                                                            spread_assign_elem_overflow_fallback,
                                                            &val_containers,
                                                            &val_pta_sites,
                                                            &site_state,
                                                        )
                                                        || receiver_hits_unsealed(
                                                            a,
                                                            iid,
                                                            &tainted_inst_vals,
                                                            &site_state,
                                                        );
                                                    any_src_inst |= exp_i
                                                        || is_inst_cont(
                                                            a,
                                                            iid,
                                                            spread_assign_elem_overflow_fallback,
                                                            &inst_containers,
                                                            &inst_pta_sites,
                                                            &site_state,
                                                        );
                                                    any_src_ns_sub.extend(exp_sub);
                                                    any_src_ns_sub.extend(lookup_ns_cont(
                                                        a,
                                                        iid,
                                                        &ns_containers,
                                                        &ns_pta_sites,
                                                        &site_state,
                                                    ));
                                                    let a_els = lookup_elems(
                                                        a,
                                                        iid,
                                                        &container_elems,
                                                        &site_elems,
                                                        &site_state,
                                                    );
                                                    if let Some(&dst) = args.first() {
                                                        copy_props_field_sensitive!(
                                                            dst, a, false, None, &a_ns, &a_els, iid
                                                        );
                                                    }
                                                    if let Some(r) = inst.result {
                                                        copy_props_field_sensitive!(
                                                            r, a, false, None, &a_ns, &a_els, iid
                                                        );
                                                    }
                                                    any_src_elems.extend(exp_els);
                                                    any_src_elems.extend(a_els);
                                                }
                                                if any_src_val {
                                                    if let Some(&dst) = args.first() {
                                                        mark_val_cont!(dst, iid);
                                                    }
                                                    if let Some(r) = inst.result {
                                                        mark_val_cont!(r, iid);
                                                    }
                                                }
                                                if any_src_inst {
                                                    if let Some(&dst) = args.first() {
                                                        mark_inst_cont!(dst, iid);
                                                    }
                                                    if let Some(r) = inst.result {
                                                        mark_inst_cont!(r, iid);
                                                    }
                                                }
                                                if !any_src_ns_sub.is_empty() {
                                                    if let Some(&dst) = args.first() {
                                                        mark_ns_cont!(dst, iid, &any_src_ns_sub);
                                                    }
                                                    if let Some(r) = inst.result {
                                                        mark_ns_cont!(r, iid, &any_src_ns_sub);
                                                    }
                                                }
                                                if !any_src_elems.is_empty() {
                                                    if let Some(&dst) = args.first() {
                                                        mark_elem_cont!(dst, iid, &any_src_elems);
                                                    }
                                                    if let Some(r) = inst.result {
                                                        mark_elem_cont!(r, iid, &any_src_elems);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    Some("push" | "unshift" | "splice") => {
                                        if let Some(t) = *this {
                                            if callgraph.callees_of_call_at(iid).is_empty() {
                                                is_handled_builtin = true;
                                            }
                                            let mut any_vc = false;
                                            let mut any_ic = false;
                                            let mut any_u = false;
                                            let mut p_ns = BTreeSet::new();
                                            let mut p_cals = CallableSet::new();
                                            let mut p_ccals = CallableSet::new();
                                            let mut p_subs = CsiteSet::new();
                                            let mut p_usubs = CsiteSet::new();
                                            for &a in args {
                                                let af = read_facts!(a, iid);
                                                if af.tv || af.tvc {
                                                    any_vc = true;
                                                }
                                                if af.ti || af.tic {
                                                    any_ic = true;
                                                }
                                                p_ns.extend(af.ns.iter().copied());
                                                p_ns.extend(af.nsc.iter().copied());
                                                if *kind == CallKind::Apply {
                                                    any_u |= af.may_unsited_cont
                                                        || site_state
                                                            .is_unsited_cont_in_container_field(
                                                                module,
                                                                uses,
                                                                oracle,
                                                                a,
                                                                SiteCalField::Any,
                                                                iid,
                                                            );
                                                    let a_d = site_state.deref_field(
                                                        module,
                                                        uses,
                                                        oracle,
                                                        a,
                                                        iid,
                                                        SiteCalField::Any,
                                                        true,
                                                    );
                                                    p_cals.extend(a_d.cals);
                                                    p_ccals.extend(a_d.ccals);
                                                    p_subs.extend(a_d.subsites);
                                                    p_usubs.extend(a_d.unsited_subsites);
                                                    for &el in &af.els {
                                                        let el_f = read_facts!(el, iid);
                                                        p_cals.extend(el_f.cals.iter().copied());
                                                        p_ccals.extend(el_f.ccals.iter().copied());
                                                        p_subs.extend(el_f.all_csites());
                                                        p_usubs.extend(el_f.unsited_subsites);
                                                        any_u |= el_f.may_unsited_cont;
                                                    }
                                                    mark_elem_cont!(t, iid, &af.els);
                                                } else {
                                                    any_u |= af.may_unsited_cont;
                                                    p_cals.extend(af.cals.iter().copied());
                                                    p_ccals.extend(af.ccals.iter().copied());
                                                    p_subs.extend(af.all_csites());
                                                    p_usubs.extend(af.unsited_subsites);
                                                    let els = BTreeSet::from([a, uses.mov_root(a)]);
                                                    mark_elem_cont!(t, iid, &els);
                                                }
                                            }
                                            if any_vc {
                                                mark_val_cont!(t, iid);
                                            }
                                            if any_ic {
                                                mark_inst_cont!(t, iid);
                                            }
                                            if any_u {
                                                mark_unsited_cont_in_cont!(t, iid);
                                            }
                                            mark_ns_cont!(t, iid, &p_ns);
                                            write_cal_field!(
                                                t,
                                                iid,
                                                SiteCalField::Index,
                                                &p_cals,
                                                &p_ccals,
                                                &p_subs,
                                                &p_usubs
                                            );
                                            if module.sym.resolve(m_sym) == Some("splice")
                                                && let Some(r) = inst.result
                                            {
                                                if is_val_cont(
                                                    t,
                                                    iid,
                                                    spread_assign_elem_overflow_fallback,
                                                    &val_containers,
                                                    &val_pta_sites,
                                                    &site_state,
                                                ) {
                                                    mark_val_cont!(r, iid);
                                                }
                                                if is_inst_cont(
                                                    t,
                                                    iid,
                                                    spread_assign_elem_overflow_fallback,
                                                    &inst_containers,
                                                    &inst_pta_sites,
                                                    &site_state,
                                                ) {
                                                    mark_inst_cont!(r, iid);
                                                }
                                                if site_state.has_may_unsited_cont(uses, t)
                                                    || site_state
                                                        .is_unsited_cont_in_container_field(
                                                            module,
                                                            uses,
                                                            oracle,
                                                            t,
                                                            SiteCalField::Index,
                                                            iid,
                                                        )
                                                {
                                                    mark_unsited_cont_in_cont!(r, iid);
                                                }
                                                let t_ns = lookup_ns_cont(
                                                    t,
                                                    iid,
                                                    &ns_containers,
                                                    &ns_pta_sites,
                                                    &site_state,
                                                );
                                                mark_ns_cont!(r, iid, &t_ns);
                                                let t_d = site_state.deref_field(
                                                    module,
                                                    uses,
                                                    oracle,
                                                    t,
                                                    iid,
                                                    SiteCalField::Index,
                                                    true,
                                                );
                                                write_cal_field!(
                                                    r,
                                                    iid,
                                                    SiteCalField::Index,
                                                    &t_d.cals,
                                                    &t_d.ccals,
                                                    &t_d.subsites,
                                                    &t_d.unsited_subsites
                                                );
                                                let t_els = lookup_elems(
                                                    t,
                                                    iid,
                                                    &container_elems,
                                                    &site_elems,
                                                    &site_state,
                                                );
                                                mark_elem_cont!(r, iid, &t_els);
                                            }
                                        }
                                    }
                                    Some("pop" | "shift") => {
                                        if let Some(t) = *this {
                                            if callgraph.callees_of_call_at(iid).is_empty() {
                                                is_handled_builtin = true;
                                            }
                                            if let Some(r) = inst.result {
                                                apply_deref!(t, r, SiteCalField::Index);
                                            }
                                        }
                                    }
                                    Some("slice" | "concat") => {
                                        if this.is_some()
                                            && callgraph.callees_of_call_at(iid).is_empty()
                                        {
                                            is_handled_builtin = true;
                                        }
                                        if let Some(r) = inst.result {
                                            let is_concat =
                                                module.sym.resolve(m_sym) == Some("concat");
                                            let mut hit_vc = this.is_some_and(|t| {
                                                is_val_cont(
                                                    t,
                                                    iid,
                                                    spread_assign_elem_overflow_fallback,
                                                    &val_containers,
                                                    &val_pta_sites,
                                                    &site_state,
                                                )
                                            });
                                            let mut hit_ic = this.is_some_and(|t| {
                                                is_inst_cont(
                                                    t,
                                                    iid,
                                                    spread_assign_elem_overflow_fallback,
                                                    &inst_containers,
                                                    &inst_pta_sites,
                                                    &site_state,
                                                )
                                            });
                                            let mut hit_u = false;
                                            let mut res_ns = BTreeSet::new();
                                            let mut res_cals = CallableSet::new();
                                            let mut res_ccals = CallableSet::new();
                                            let mut res_subs = CsiteSet::new();
                                            let mut res_usubs = CsiteSet::new();
                                            let mut res_els = BTreeSet::new();
                                            if let Some(t) = *this {
                                                hit_u |= site_state.has_may_unsited_cont(uses, t)
                                                    || site_state
                                                        .is_unsited_cont_in_container_field(
                                                            module,
                                                            uses,
                                                            oracle,
                                                            t,
                                                            SiteCalField::Index,
                                                            iid,
                                                        );
                                                res_ns.extend(lookup_ns_cont(
                                                    t,
                                                    iid,
                                                    &ns_containers,
                                                    &ns_pta_sites,
                                                    &site_state,
                                                ));
                                                let t_d = site_state.deref_field(
                                                    module,
                                                    uses,
                                                    oracle,
                                                    t,
                                                    iid,
                                                    SiteCalField::Index,
                                                    true,
                                                );
                                                res_cals.extend(t_d.cals);
                                                res_ccals.extend(t_d.ccals);
                                                res_subs.extend(t_d.subsites);
                                                res_usubs.extend(t_d.unsited_subsites);
                                                res_els.extend(lookup_elems(
                                                    t,
                                                    iid,
                                                    &container_elems,
                                                    &site_elems,
                                                    &site_state,
                                                ));
                                            }
                                            for &a in args {
                                                let af = read_facts!(a, iid);
                                                if (is_concat && af.tv) || af.tvc {
                                                    hit_vc = true;
                                                }
                                                if (is_concat && af.ti) || af.tic {
                                                    hit_ic = true;
                                                }
                                                res_ns.extend(af.nsc.iter().copied());
                                                if is_concat {
                                                    hit_u |= af.may_unsited_cont
                                                        || site_state
                                                            .is_unsited_cont_in_container_field(
                                                                module,
                                                                uses,
                                                                oracle,
                                                                a,
                                                                SiteCalField::Index,
                                                                iid,
                                                            );
                                                    let a_d = site_state.deref_field(
                                                        module,
                                                        uses,
                                                        oracle,
                                                        a,
                                                        iid,
                                                        SiteCalField::Index,
                                                        true,
                                                    );
                                                    res_cals.extend(a_d.cals);
                                                    res_ccals.extend(a_d.ccals);
                                                    res_subs.extend(a_d.subsites);
                                                    res_usubs.extend(a_d.unsited_subsites);
                                                    res_ns.extend(af.ns.iter().copied());
                                                    res_cals.extend(af.cals.iter().copied());
                                                    res_ccals.extend(af.ccals.iter().copied());
                                                    res_subs.extend(af.all_csites());
                                                    res_usubs.extend(af.unsited_subsites);
                                                    res_els.insert(a);
                                                    res_els.insert(uses.mov_root(a));
                                                } else if *kind == CallKind::Apply {
                                                    hit_u |= af.may_unsited_cont
                                                        || site_state
                                                            .is_unsited_cont_in_container_field(
                                                                module,
                                                                uses,
                                                                oracle,
                                                                a,
                                                                SiteCalField::Any,
                                                                iid,
                                                            );
                                                }
                                                if is_concat || *kind == CallKind::Apply {
                                                    res_els.extend(af.els);
                                                }
                                            }
                                            if hit_vc {
                                                mark_val_cont!(r, iid);
                                            }
                                            if hit_ic {
                                                mark_inst_cont!(r, iid);
                                            }
                                            if hit_u {
                                                mark_unsited_cont_in_cont!(r, iid);
                                            }
                                            mark_ns_cont!(r, iid, &res_ns);
                                            write_cal_field!(
                                                r,
                                                iid,
                                                SiteCalField::Index,
                                                &res_cals,
                                                &res_ccals,
                                                &res_subs,
                                                &res_usubs
                                            );
                                            mark_elem_cont!(r, iid, &res_els);
                                        }
                                    }
                                    _ => {}
                                }

                                if !extra_targets.is_empty()
                                    || extra_this.is_some()
                                    || extra_args_list.is_some()
                                    || extra_pos_args.is_some()
                                    || !extra_spread_unpack_all.is_empty()
                                {
                                    let cg_cals = callgraph.callees_of_call_at(iid);
                                    for &cg_cf in cg_cals {
                                        if !extra_targets.contains(&(cg_cf, false))
                                            && !extra_targets.contains(&(cg_cf, true))
                                        {
                                            extra_targets.insert((cg_cf, false));
                                        }
                                    }
                                    let ta_f = extra_this.map(|ta| read_facts!(ta, iid));
                                    let al_payload = extra_args_list.map(|al| {
                                        let al_ns = lookup_ns(al, &ns_vals);
                                        let (
                                            exp_v,
                                            exp_i,
                                            exp_u,
                                            exp_sub,
                                            exp_cals,
                                            exp_ccals,
                                            exp_subs,
                                            exp_usubs,
                                            mut al_els,
                                        ) = expand_ns!(&al_ns);
                                        let mut al_u = site_state.has_may_unsited_cont(uses, al)
                                            || exp_u
                                            || site_state.is_unsited_cont_in_container_field(
                                                module,
                                                uses,
                                                oracle,
                                                al,
                                                SiteCalField::Index,
                                                iid,
                                            );
                                        let al_vc = tainted_vals.contains(&al)
                                            || is_val_cont(
                                                al,
                                                iid,
                                                spread_assign_elem_overflow_fallback,
                                                &val_containers,
                                                &val_pta_sites,
                                                &site_state,
                                            )
                                            || receiver_hits_unsealed(
                                                al,
                                                iid,
                                                &tainted_inst_vals,
                                                &site_state,
                                            )
                                            || exp_v;
                                        let al_ic = tainted_inst_vals.contains(&al)
                                            || is_inst_cont(
                                                al,
                                                iid,
                                                spread_assign_elem_overflow_fallback,
                                                &inst_containers,
                                                &inst_pta_sites,
                                                &site_state,
                                            )
                                            || exp_i;
                                        let mut al_nsc = lookup_ns_cont(
                                            al,
                                            iid,
                                            &ns_containers,
                                            &ns_pta_sites,
                                            &site_state,
                                        );
                                        al_nsc.extend(exp_sub);
                                        let al_d = site_state.deref_field(
                                            module,
                                            uses,
                                            oracle,
                                            al,
                                            iid,
                                            SiteCalField::Index,
                                            true,
                                        );
                                        let mut al_cals = al_d.cals;
                                        al_cals.extend(exp_cals);
                                        let mut al_ccals = al_d.ccals;
                                        al_ccals.extend(exp_ccals);
                                        let mut al_subs = al_d.subsites;
                                        al_subs.extend(exp_subs);
                                        let mut al_usubs = al_d.unsited_subsites;
                                        al_usubs.extend(exp_usubs);
                                        al_els.extend(lookup_elems(
                                            al,
                                            iid,
                                            &container_elems,
                                            &site_elems,
                                            &site_state,
                                        ));
                                        let mut al_nested = BTreeSet::new();
                                        for &el in &al_els {
                                            let el_f = read_facts!(el, iid);
                                            al_u |= el_f.may_unsited_cont;
                                            al_cals.extend(el_f.cals.iter().copied());
                                            al_ccals.extend(el_f.ccals.iter().copied());
                                            al_subs.extend(el_f.all_csites());
                                            al_usubs.extend(el_f.unsited_subsites);
                                            al_nested.extend(el_f.els);
                                        }
                                        (
                                            al_vc, al_ic, al_u, al_nsc, al_cals, al_ccals, al_subs,
                                            al_usubs, al_els, al_nested,
                                        )
                                    });
                                    let sp_payload =
                                        (!extra_spread_unpack_all.is_empty()).then(|| {
                                            let mut sp_vc = false;
                                            let mut sp_ic = false;
                                            let mut sp_u = false;
                                            let mut sp_nsc = BTreeSet::new();
                                            let mut sp_cals = CallableSet::new();
                                            let mut sp_ccals = CallableSet::new();
                                            let mut sp_subs = CsiteSet::new();
                                            let mut sp_usubs = CsiteSet::new();
                                            let mut sp_els_all = BTreeSet::new();
                                            for &sp_arr in &extra_spread_unpack_all {
                                                let sp_ns = lookup_ns(sp_arr, &ns_vals);
                                                let (
                                                    exp_v,
                                                    exp_i,
                                                    exp_u,
                                                    exp_sub,
                                                    exp_cals,
                                                    exp_ccals,
                                                    exp_subs,
                                                    exp_usubs,
                                                    mut sp_els,
                                                ) = expand_ns!(&sp_ns);
                                                sp_u |= site_state
                                                    .has_may_unsited_cont(uses, sp_arr)
                                                    || exp_u
                                                    || site_state
                                                        .is_unsited_cont_in_container_field(
                                                            module,
                                                            uses,
                                                            oracle,
                                                            sp_arr,
                                                            SiteCalField::Any,
                                                            iid,
                                                        );
                                                sp_vc |= tainted_vals.contains(&sp_arr)
                                                    || is_val_cont(
                                                        sp_arr,
                                                        iid,
                                                        spread_assign_elem_overflow_fallback,
                                                        &val_containers,
                                                        &val_pta_sites,
                                                        &site_state,
                                                    )
                                                    || receiver_hits_unsealed(
                                                        sp_arr,
                                                        iid,
                                                        &tainted_inst_vals,
                                                        &site_state,
                                                    )
                                                    || exp_v;
                                                sp_ic |= tainted_inst_vals.contains(&sp_arr)
                                                    || is_inst_cont(
                                                        sp_arr,
                                                        iid,
                                                        spread_assign_elem_overflow_fallback,
                                                        &inst_containers,
                                                        &inst_pta_sites,
                                                        &site_state,
                                                    )
                                                    || exp_i;
                                                sp_nsc.extend(lookup_ns_cont(
                                                    sp_arr,
                                                    iid,
                                                    &ns_containers,
                                                    &ns_pta_sites,
                                                    &site_state,
                                                ));
                                                sp_nsc.extend(exp_sub);
                                                let d1 = site_state.deref_field(
                                                    module,
                                                    uses,
                                                    oracle,
                                                    sp_arr,
                                                    iid,
                                                    SiteCalField::Any,
                                                    true,
                                                );
                                                sp_cals.extend(d1.cals);
                                                sp_cals.extend(exp_cals);
                                                sp_ccals.extend(d1.ccals);
                                                sp_ccals.extend(exp_ccals);
                                                sp_subs.extend(d1.subsites.iter().copied());
                                                sp_subs.extend(exp_subs.iter().copied());
                                                sp_usubs
                                                    .extend(d1.unsited_subsites.iter().copied());
                                                sp_usubs.extend(exp_usubs.iter().copied());

                                                let mut lvl1_own = d1.subsites;
                                                lvl1_own.extend(d1.unsited_subsites);
                                                lvl1_own.extend(exp_subs);
                                                lvl1_own.extend(exp_usubs);
                                                if !lvl1_own.is_empty() {
                                                    let lvl1_read =
                                                        site_state.expand_with_proto(&lvl1_own);
                                                    for &cs1 in &lvl1_read {
                                                        sp_vc |= val_pta_sites.contains(&cs1)
                                                            || site_state
                                                                .is_unsealed_new_csite
                                                                .contains(cs1 as usize);
                                                        sp_ic |= inst_pta_sites.contains(&cs1);
                                                        sp_u |= site_state
                                                            .all_unsited_cont
                                                            .contains(&cs1);
                                                        if let Some(sns) = ns_pta_sites.get(&cs1) {
                                                            sp_nsc.extend(sns.iter().copied());
                                                        }
                                                        if let Some(sels) = site_elems.get(&cs1) {
                                                            sp_els_all.extend(sels.iter().copied());
                                                        }
                                                    }
                                                    let d2 = site_state.deref_csites(
                                                        module,
                                                        &lvl1_read,
                                                        SiteCalField::Any,
                                                        DenseDerefOut::default(),
                                                    );
                                                    sp_cals.extend(d2.cals);
                                                    sp_ccals.extend(d2.ccals);
                                                    sp_subs.extend(d2.subsites);
                                                    sp_usubs.extend(d2.unsited_subsites);
                                                }

                                                sp_els.extend(lookup_elems(
                                                    sp_arr,
                                                    iid,
                                                    &container_elems,
                                                    &site_elems,
                                                    &site_state,
                                                ));
                                                for &el in &sp_els {
                                                    let el_f = read_facts!(el, iid);
                                                    let el_d = site_state.deref_field(
                                                        module,
                                                        uses,
                                                        oracle,
                                                        el,
                                                        iid,
                                                        SiteCalField::Any,
                                                        true,
                                                    );
                                                    sp_vc |= el_f.tv
                                                        || el_f.tvc
                                                        || receiver_hits_unsealed(
                                                            el,
                                                            iid,
                                                            &tainted_inst_vals,
                                                            &site_state,
                                                        );
                                                    sp_ic |= el_f.ti || el_f.tic;
                                                    sp_u |= el_f.may_unsited_cont
                                                        || site_state
                                                            .is_unsited_cont_in_container_field(
                                                                module,
                                                                uses,
                                                                oracle,
                                                                el,
                                                                SiteCalField::Any,
                                                                iid,
                                                            );
                                                    sp_nsc.extend(el_f.ns.iter().copied());
                                                    sp_nsc.extend(el_f.nsc.iter().copied());
                                                    sp_cals.extend(el_f.cals.iter().copied());
                                                    sp_cals.extend(el_d.cals);
                                                    sp_ccals.extend(el_f.ccals.iter().copied());
                                                    sp_ccals.extend(el_d.ccals);
                                                    sp_subs.extend(el_f.all_csites());
                                                    sp_subs.extend(el_d.subsites);
                                                    sp_usubs.extend(el_f.unsited_subsites);
                                                    sp_usubs.extend(el_d.unsited_subsites);
                                                    sp_els_all.extend(el_f.els);
                                                }
                                                sp_els_all.extend(sp_els);
                                            }
                                            if !sp_nsc.is_empty() {
                                                let (
                                                    iv,
                                                    ii,
                                                    iu,
                                                    isub,
                                                    icals,
                                                    iccals,
                                                    isubs,
                                                    iusubs,
                                                    iels,
                                                ) = expand_ns!(&sp_nsc);
                                                sp_vc |= iv;
                                                sp_ic |= ii;
                                                sp_u |= iu;
                                                sp_nsc.extend(isub);
                                                sp_cals.extend(icals);
                                                sp_ccals.extend(iccals);
                                                sp_subs.extend(isubs);
                                                sp_usubs.extend(iusubs);
                                                sp_els_all.extend(iels);
                                            }
                                            (
                                                sp_vc, sp_ic, sp_u, sp_nsc, sp_cals, sp_ccals,
                                                sp_subs, sp_usubs, sp_els_all,
                                            )
                                        });
                                    let pargs_f: Option<Vec<(ValueId, DenseValFacts)>> =
                                        extra_pos_args.map(|pargs| {
                                            pargs
                                                .iter()
                                                .map(|&av| (av, read_facts!(av, iid)))
                                                .collect()
                                        });

                                    for (cf, cf_is_bound) in extra_targets {
                                        if record_extra && !cg_cals.contains(&cf) {
                                            changed |= extra_callers[cf.index()].insert(iid);
                                        }
                                        if is_reflect_construct {
                                            let cs_new =
                                                site_state.inst_to_direct_csite[iid.index()];
                                            if cs_new != u32::MAX {
                                                let ctor_ps = site_state.ctor_proto_csites
                                                    [cf.index()]
                                                .clone();
                                                for ps in ctor_ps {
                                                    changed |=
                                                        site_state.add_proto_parent(cs_new, ps);
                                                }
                                            }
                                            if unsealed_ctors.get(cf.index())
                                                && let Some(r) = inst.result
                                            {
                                                changed |= tainted_inst_vals.insert(r);
                                            }
                                        }
                                        let Some(cfd) = module.func(cf) else { continue };
                                        let cfi = cf.index();
                                        let (this_slot, formal_base, is_over_approx) =
                                            match func_bindings[cfi] {
                                                ParamBinding::Precise {
                                                    this_slot,
                                                    formal_base,
                                                } => (this_slot, formal_base, false),
                                                ParamBinding::OverApproxAll => (None, 0, true),
                                            };
                                        if is_reflect_construct && !cf_is_bound {
                                            let cs_new =
                                                site_state.inst_to_direct_csite[iid.index()];
                                            if cs_new != u32::MAX {
                                                let single_new = CsiteSet::from([cs_new]);
                                                if is_over_approx {
                                                    for &pv in &cfd.params {
                                                        changed |= site_state
                                                            .extend_val_extra_sites_filtered(
                                                                module,
                                                                uses,
                                                                oracle,
                                                                pv,
                                                                &single_new,
                                                            );
                                                    }
                                                } else if let Some(ts) = this_slot
                                                    && let Some(&pv) = cfd.params.get(ts)
                                                {
                                                    changed |= site_state
                                                        .extend_val_extra_sites_filtered(
                                                            module,
                                                            uses,
                                                            oracle,
                                                            pv,
                                                            &single_new,
                                                        );
                                                }
                                            }
                                        }
                                        if !cf_is_bound
                                            && let Some(ref tf) = ta_f
                                            && tf.has_any()
                                        {
                                            if is_over_approx {
                                                for &pv in &cfd.params {
                                                    apply_carrier!(pv, tf, false, true);
                                                }
                                            } else if let Some(ts) = this_slot
                                                && let Some(&pv) = cfd.params.get(ts)
                                            {
                                                apply_carrier!(pv, tf, false, true);
                                            }
                                        }
                                        if let Some((
                                            al_vc,
                                            al_ic,
                                            al_u,
                                            ref al_nsc,
                                            ref al_cals,
                                            ref al_ccals,
                                            ref al_subs,
                                            ref al_usubs,
                                            ref al_els,
                                            ref al_nested,
                                        )) = al_payload
                                            && (al_vc
                                                || al_ic
                                                || al_u
                                                || !al_nsc.is_empty()
                                                || !al_cals.is_empty()
                                                || !al_ccals.is_empty()
                                                || !al_subs.is_empty()
                                                || !al_usubs.is_empty()
                                                || !al_els.is_empty()
                                                || !al_nested.is_empty())
                                        {
                                            let pf = DenseValFacts {
                                                tv: al_vc,
                                                ti: al_ic,
                                                tvc: al_vc,
                                                tic: al_ic,
                                                may_unsited_cont: al_u,
                                                ns: al_nsc.clone(),
                                                nsc: al_nsc.clone(),
                                                cals: al_cals.clone(),
                                                ccals: al_ccals.clone(),
                                                csites_non_pta: al_subs.clone(),
                                                csites_pta: CsiteSet::new(),
                                                unsited_subsites: al_usubs.clone(),
                                                els: al_nested.clone(),
                                            };
                                            let formals = if is_over_approx {
                                                &cfd.params[..]
                                            } else {
                                                cfd.params.get(formal_base..).unwrap_or(&[])
                                            };
                                            for &pv in formals {
                                                apply_carrier!(pv, &pf, false, true);
                                            }
                                            for &(rv, _) in &func_rest_insts[cfi] {
                                                if al_vc {
                                                    mark_val_cont!(rv, iid);
                                                }
                                                if al_ic {
                                                    mark_inst_cont!(rv, iid);
                                                }
                                                if al_u {
                                                    mark_unsited_cont_in_cont!(rv, iid);
                                                }
                                                mark_ns_cont!(rv, iid, al_nsc);
                                                write_cal_field!(
                                                    rv,
                                                    iid,
                                                    SiteCalField::Index,
                                                    al_cals,
                                                    al_ccals,
                                                    al_subs,
                                                    al_usubs
                                                );
                                                mark_elem_cont!(rv, iid, al_els);
                                            }
                                            let mut al_all_cals = al_cals.clone();
                                            al_all_cals.extend(al_ccals.iter().copied());
                                            let ex = &mut func_excess_taint[cfi];
                                            if al_vc && !ex.tv {
                                                ex.tv = true;
                                                changed = true;
                                            }
                                            if al_ic && !ex.ti {
                                                ex.ti = true;
                                                changed = true;
                                            }
                                            if al_vc && !ex.tvc {
                                                ex.tvc = true;
                                                changed = true;
                                            }
                                            if al_ic && !ex.tic {
                                                ex.tic = true;
                                                changed = true;
                                            }
                                            if al_u && !ex.may_unsited_cont {
                                                ex.may_unsited_cont = true;
                                                changed = true;
                                            }
                                            changed |= extend_set(&mut ex.ns, al_nsc);
                                            changed |= extend_set(&mut ex.ns_conts, al_nsc);
                                            changed |= extend_set(&mut ex.callables, &al_all_cals);
                                            changed |= extend_set(&mut ex.csites, al_subs);
                                            changed |=
                                                extend_set(&mut ex.unsited_subsites, al_usubs);
                                            changed |= extend_set(&mut ex.elems, al_els);
                                        }
                                        if let Some((
                                            sp_vc,
                                            sp_ic,
                                            sp_u,
                                            ref sp_nsc,
                                            ref sp_cals,
                                            ref sp_ccals,
                                            ref sp_subs,
                                            ref sp_usubs,
                                            ref sp_els_all,
                                        )) = sp_payload
                                            && (sp_vc
                                                || sp_ic
                                                || sp_u
                                                || !sp_nsc.is_empty()
                                                || !sp_cals.is_empty()
                                                || !sp_ccals.is_empty()
                                                || !sp_subs.is_empty()
                                                || !sp_usubs.is_empty()
                                                || !sp_els_all.is_empty())
                                        {
                                            let pf = DenseValFacts {
                                                tv: sp_vc,
                                                ti: sp_ic,
                                                tvc: sp_vc,
                                                tic: sp_ic,
                                                may_unsited_cont: sp_u,
                                                ns: sp_nsc.clone(),
                                                nsc: sp_nsc.clone(),
                                                cals: sp_cals.clone(),
                                                ccals: sp_ccals.clone(),
                                                csites_non_pta: sp_subs.clone(),
                                                csites_pta: CsiteSet::new(),
                                                unsited_subsites: sp_usubs.clone(),
                                                els: sp_els_all.clone(),
                                            };
                                            if is_over_approx {
                                                for &pv in &cfd.params {
                                                    apply_carrier!(pv, &pf, false, true);
                                                }
                                            } else {
                                                if extra_spread_taints_this
                                                    && !cf_is_bound
                                                    && let Some(ts) = this_slot
                                                    && let Some(&tpv) = cfd.params.get(ts)
                                                {
                                                    apply_carrier!(tpv, &pf, false, true);
                                                }
                                                for &pv in cfd.params.iter().skip(formal_base) {
                                                    apply_carrier!(pv, &pf, false, true);
                                                }
                                            }
                                            for &(rv, _) in &func_rest_insts[cfi] {
                                                if sp_vc {
                                                    mark_val_cont!(rv, iid);
                                                }
                                                if sp_ic {
                                                    mark_inst_cont!(rv, iid);
                                                }
                                                if sp_u {
                                                    mark_unsited_cont_in_cont!(rv, iid);
                                                }
                                                mark_ns_cont!(rv, iid, sp_nsc);
                                                write_cal_field!(
                                                    rv,
                                                    iid,
                                                    SiteCalField::Index,
                                                    sp_cals,
                                                    sp_ccals,
                                                    sp_subs,
                                                    sp_usubs
                                                );
                                                mark_elem_cont!(rv, iid, sp_els_all);
                                            }
                                            let mut sp_all_cals = sp_cals.clone();
                                            sp_all_cals.extend(sp_ccals.iter().copied());
                                            let ex = &mut func_excess_taint[cfi];
                                            if sp_vc && !ex.tv {
                                                ex.tv = true;
                                                changed = true;
                                            }
                                            if sp_ic && !ex.ti {
                                                ex.ti = true;
                                                changed = true;
                                            }
                                            if sp_vc && !ex.tvc {
                                                ex.tvc = true;
                                                changed = true;
                                            }
                                            if sp_ic && !ex.tic {
                                                ex.tic = true;
                                                changed = true;
                                            }
                                            if sp_u && !ex.may_unsited_cont {
                                                ex.may_unsited_cont = true;
                                                changed = true;
                                            }
                                            changed |= extend_set(&mut ex.ns, sp_nsc);
                                            changed |= extend_set(&mut ex.ns_conts, sp_nsc);
                                            changed |= extend_set(&mut ex.callables, &sp_all_cals);
                                            changed |= extend_set(&mut ex.csites, sp_subs);
                                            changed |=
                                                extend_set(&mut ex.unsited_subsites, sp_usubs);
                                            changed |= extend_set(&mut ex.elems, sp_els_all);
                                        }
                                        if let Some(ref pfacts) = pargs_f {
                                            let callee_nf =
                                                cfd.params.len().saturating_sub(formal_base);
                                            for (k, &(av, ref af)) in pfacts.iter().enumerate() {
                                                let single_av: BTreeSet<ValueId> =
                                                    [av, uses.mov_root(av)]
                                                        .into_iter()
                                                        .filter(|&ev| {
                                                            value_may_be_mutable_container_in(
                                                                module, uses, ev,
                                                            )
                                                        })
                                                        .collect();
                                                let av_cs = af.all_csites();
                                                let mut all_cals = af.cals.clone();
                                                all_cals.extend(af.ccals.iter().copied());
                                                if is_over_approx || cf_is_bound {
                                                    let targets = if is_over_approx {
                                                        &cfd.params[..]
                                                    } else {
                                                        cfd.params.get(formal_base..).unwrap_or(&[])
                                                    };
                                                    for &pv in targets {
                                                        if af.has_any() {
                                                            apply_carrier!(pv, af, false, true);
                                                        }
                                                    }
                                                    let ex = &mut func_excess_taint[cfi];
                                                    if af.tv && !ex.tv {
                                                        ex.tv = true;
                                                        changed = true;
                                                    }
                                                    if af.ti && !ex.ti {
                                                        ex.ti = true;
                                                        changed = true;
                                                    }
                                                    if af.tvc && !ex.tvc {
                                                        ex.tvc = true;
                                                        changed = true;
                                                    }
                                                    if af.tic && !ex.tic {
                                                        ex.tic = true;
                                                        changed = true;
                                                    }
                                                    if af.may_unsited_cont && !ex.may_unsited_cont {
                                                        ex.may_unsited_cont = true;
                                                        changed = true;
                                                    }
                                                    changed |= extend_set(&mut ex.ns, &af.ns);
                                                    changed |=
                                                        extend_set(&mut ex.ns_conts, &af.nsc);
                                                    changed |=
                                                        extend_set(&mut ex.callables, &all_cals);
                                                    changed |= extend_set(&mut ex.csites, &av_cs);
                                                    changed |= extend_set(
                                                        &mut ex.unsited_subsites,
                                                        &af.unsited_subsites,
                                                    );
                                                    changed |=
                                                        extend_set(&mut ex.elems, &single_av);
                                                } else if let Some(&pv) =
                                                    cfd.params.get(formal_base + k)
                                                {
                                                    if af.has_any() {
                                                        apply_carrier!(pv, af, false, true);
                                                    }
                                                } else if k >= callee_nf {
                                                    let ex = &mut func_excess_taint[cfi];
                                                    if af.tv && !ex.tv {
                                                        ex.tv = true;
                                                        changed = true;
                                                    }
                                                    if af.ti && !ex.ti {
                                                        ex.ti = true;
                                                        changed = true;
                                                    }
                                                    if af.tvc && !ex.tvc {
                                                        ex.tvc = true;
                                                        changed = true;
                                                    }
                                                    if af.tic && !ex.tic {
                                                        ex.tic = true;
                                                        changed = true;
                                                    }
                                                    if af.may_unsited_cont && !ex.may_unsited_cont {
                                                        ex.may_unsited_cont = true;
                                                        changed = true;
                                                    }
                                                    changed |= extend_set(&mut ex.ns, &af.ns);
                                                    changed |=
                                                        extend_set(&mut ex.ns_conts, &af.nsc);
                                                    changed |=
                                                        extend_set(&mut ex.callables, &all_cals);
                                                    changed |= extend_set(&mut ex.csites, &av_cs);
                                                    changed |= extend_set(
                                                        &mut ex.unsited_subsites,
                                                        &af.unsited_subsites,
                                                    );
                                                    changed |=
                                                        extend_set(&mut ex.elems, &single_av);
                                                }
                                                for &(rv, start) in &func_rest_insts[cfi] {
                                                    if is_over_approx || cf_is_bound || k >= start {
                                                        if af.tv || af.tvc {
                                                            mark_val_cont!(rv, iid);
                                                        }
                                                        if af.ti || af.tic {
                                                            mark_inst_cont!(rv, iid);
                                                        }
                                                        if af.may_unsited_cont {
                                                            mark_unsited_cont_in_cont!(rv, iid);
                                                        }
                                                        let mut all_ns = af.ns.clone();
                                                        all_ns.extend(af.nsc.iter().copied());
                                                        mark_ns_cont!(rv, iid, &all_ns);
                                                        write_cal_field!(
                                                            rv,
                                                            iid,
                                                            SiteCalField::Index,
                                                            &af.cals,
                                                            &af.ccals,
                                                            &av_cs,
                                                            &af.unsited_subsites
                                                        );
                                                        mark_elem_cont!(rv, iid, &single_av);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            if reopened_calls.contains(iid.index())
                                && let Some(r) = inst.result
                            {
                                if site_state.inst_to_direct_csite[iid.index()] == u32::MAX
                                    && !site_state.val_rung2_may_complete.contains(r.index())
                                    && oracle.may_sites_at(r, iid).is_none()
                                {
                                    changed |= site_state.mark_may_unsited_cont_with_root(uses, r);
                                }
                                changed |= tainted_vals.insert(r);
                                changed |= tainted_inst_vals.insert(r);
                                mark_val_cont!(r, iid);
                                mark_inst_cont!(r, iid);
                                changed |= val_containers.insert(r);
                                changed |= inst_containers.insert(r);
                            }

                            let new_inst_csite =
                                if matches!(kind, CallKind::New | CallKind::NewSpread) {
                                    let cs_new = site_state.inst_to_direct_csite[iid.index()];
                                    if cs_new != u32::MAX {
                                        for cs_cls in site_state
                                            .own_csites(module, uses, oracle, *callee, iid)
                                        {
                                            let ps = site_state.direct_csite_to_proto_csite
                                                [cs_cls as usize];
                                            if ps != u32::MAX {
                                                changed |= site_state.add_proto_parent(cs_new, ps);
                                            }
                                        }
                                        Some(cs_new)
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                };

                            let cg_cals = callgraph.callees_of_call_at(iid);
                            let mut direct_targets = if !is_handled_builtin {
                                lookup_cals(*callee, iid, &callable_vals)
                            } else {
                                CallableSet::new()
                            };
                            for &cg_cf in cg_cals {
                                if !direct_targets.contains(&(cg_cf, false))
                                    && !direct_targets.contains(&(cg_cf, true))
                                {
                                    direct_targets.insert((cg_cf, false));
                                }
                            }

                            let effective_this = match *this {
                                Some(t) => Some(t),
                                None if matches!(
                                    kind,
                                    CallKind::Super
                                        | CallKind::SuperSpread
                                        | CallKind::SuperForwardAllArgs
                                ) =>
                                {
                                    match func_bindings[fi] {
                                        ParamBinding::Precise {
                                            this_slot: Some(ts),
                                            ..
                                        } => fd.params.get(ts).copied(),
                                        _ => None,
                                    }
                                }
                                None => None,
                            };

                            if *kind == CallKind::SuperForwardAllArgs {
                                let caller_formals: Vec<ValueId> = match func_bindings[fi] {
                                    ParamBinding::Precise {
                                        formal_base: c_base,
                                        ..
                                    } => fd.params.get(c_base..).unwrap_or(&[]).to_vec(),
                                    ParamBinding::OverApproxAll => fd.params.clone(),
                                };
                                let ex_fi = func_excess_taint[fi].clone();
                                let this_and_arg0: Vec<DenseValFacts> = effective_this
                                    .into_iter()
                                    .chain(args.first().copied())
                                    .map(|ov| read_facts!(ov, iid))
                                    .collect();
                                let formal_f: Vec<(ValueId, DenseValFacts)> = caller_formals
                                    .iter()
                                    .map(|&ov| (ov, read_facts!(ov, iid)))
                                    .collect();
                                let mut rest_payloads = Vec::new();
                                for &(c_rv, c_skip) in &func_rest_insts[fi] {
                                    let mut rv_u = site_state.has_may_unsited_cont(uses, c_rv)
                                        || site_state.is_unsited_cont_in_container_field(
                                            module,
                                            uses,
                                            oracle,
                                            c_rv,
                                            SiteCalField::Index,
                                            iid,
                                        );
                                    let rv_vc = is_val_cont(
                                        c_rv,
                                        iid,
                                        spread_assign_elem_overflow_fallback,
                                        &val_containers,
                                        &val_pta_sites,
                                        &site_state,
                                    );
                                    let rv_ic = is_inst_cont(
                                        c_rv,
                                        iid,
                                        spread_assign_elem_overflow_fallback,
                                        &inst_containers,
                                        &inst_pta_sites,
                                        &site_state,
                                    );
                                    let rv_nsc = lookup_ns_cont(
                                        c_rv,
                                        iid,
                                        &ns_containers,
                                        &ns_pta_sites,
                                        &site_state,
                                    );
                                    let rv_d = site_state.deref_field(
                                        module,
                                        uses,
                                        oracle,
                                        c_rv,
                                        iid,
                                        SiteCalField::Index,
                                        true,
                                    );
                                    let rv_els = lookup_elems(
                                        c_rv,
                                        iid,
                                        &container_elems,
                                        &site_elems,
                                        &site_state,
                                    );
                                    let mut rv_nested = BTreeSet::new();
                                    for &ev in &rv_els {
                                        rv_u |= site_state.has_may_unsited_cont(uses, ev);
                                        rv_nested.extend(lookup_elems(
                                            ev,
                                            iid,
                                            &container_elems,
                                            &site_elems,
                                            &site_state,
                                        ));
                                    }
                                    rest_payloads.push((
                                        c_skip,
                                        rv_vc,
                                        rv_ic,
                                        rv_u,
                                        rv_nsc,
                                        rv_d.cals,
                                        rv_d.ccals,
                                        rv_d.subsites,
                                        rv_d.unsited_subsites,
                                        rv_els,
                                        rv_nested,
                                    ));
                                }
                                let mut nested_ex_els = BTreeSet::new();
                                let mut ex_may_unsited = ex_fi.may_unsited_cont;
                                for &ev in &ex_fi.elems {
                                    ex_may_unsited |= site_state.has_may_unsited_cont(uses, ev);
                                    nested_ex_els.extend(lookup_elems(
                                        ev,
                                        iid,
                                        &container_elems,
                                        &site_elems,
                                        &site_state,
                                    ));
                                }

                                for (cf, _) in direct_targets {
                                    if !cg_cals.contains(&cf) {
                                        changed |= extra_callers[cf.index()].insert(iid);
                                    }
                                    let Some(cfd) = module.func(cf) else { continue };
                                    let cfi = cf.index();
                                    match func_bindings[cfi] {
                                        ParamBinding::OverApproxAll => {
                                            let mut agg = DenseValFacts {
                                                tv: ex_fi.tv,
                                                ti: ex_fi.ti,
                                                tvc: ex_fi.tvc,
                                                tic: ex_fi.tic,
                                                may_unsited_cont: ex_may_unsited,
                                                ns: ex_fi.ns.clone(),
                                                nsc: ex_fi.ns_conts.clone(),
                                                cals: ex_fi.callables.clone(),
                                                ccals: ex_fi.callables.clone(),
                                                csites_non_pta: ex_fi.csites.clone(),
                                                csites_pta: CsiteSet::new(),
                                                unsited_subsites: ex_fi.unsited_subsites.clone(),
                                                els: ex_fi.elems.clone(),
                                            };
                                            for tf in &this_and_arg0 {
                                                agg.merge_from(tf);
                                            }
                                            for &(ov, ref tf) in &formal_f {
                                                agg.merge_from(tf);
                                                if value_may_be_mutable_container_in(
                                                    module, uses, ov,
                                                ) {
                                                    agg.els.insert(ov);
                                                    agg.els.insert(uses.mov_root(ov));
                                                }
                                            }
                                            for &(
                                                _,
                                                rv_vc,
                                                rv_ic,
                                                rv_u,
                                                ref rv_nsc,
                                                ref rv_cals,
                                                ref rv_ccals,
                                                ref rv_subs,
                                                ref rv_usubs,
                                                ref rv_els,
                                                _,
                                            ) in &rest_payloads
                                            {
                                                agg.tv |= rv_vc;
                                                agg.ti |= rv_ic;
                                                agg.tvc |= rv_vc;
                                                agg.tic |= rv_ic;
                                                agg.may_unsited_cont |= rv_u;
                                                agg.ns.extend(rv_nsc.iter().copied());
                                                agg.nsc.extend(rv_nsc.iter().copied());
                                                agg.cals.extend(rv_cals.iter().copied());
                                                agg.ccals.extend(rv_ccals.iter().copied());
                                                agg.csites_non_pta.extend(rv_subs.iter().copied());
                                                agg.unsited_subsites
                                                    .extend(rv_usubs.iter().copied());
                                                agg.els.extend(rv_els.iter().copied());
                                            }
                                            if agg.has_any() {
                                                for &pv in &cfd.params {
                                                    apply_carrier!(pv, &agg, false, true);
                                                }
                                                let agg_cs = agg.all_csites();
                                                let mut all_cals = agg.cals.clone();
                                                all_cals.extend(agg.ccals.iter().copied());
                                                let mut all_ns = agg.ns.clone();
                                                all_ns.extend(agg.nsc.iter().copied());
                                                for &(rv, _) in &func_rest_insts[cfi] {
                                                    if agg.tv || agg.tvc {
                                                        mark_val_cont!(rv, iid);
                                                    }
                                                    if agg.ti || agg.tic {
                                                        mark_inst_cont!(rv, iid);
                                                    }
                                                    if agg.may_unsited_cont {
                                                        mark_unsited_cont_in_cont!(rv, iid);
                                                    }
                                                    mark_ns_cont!(rv, iid, &all_ns);
                                                    write_cal_field!(
                                                        rv,
                                                        iid,
                                                        SiteCalField::Index,
                                                        &agg.cals,
                                                        &agg.ccals,
                                                        &agg_cs,
                                                        &agg.unsited_subsites
                                                    );
                                                    mark_elem_cont!(rv, iid, &agg.els);
                                                }
                                                let ex = &mut func_excess_taint[cfi];
                                                if agg.tv && !ex.tv {
                                                    ex.tv = true;
                                                    changed = true;
                                                }
                                                if agg.ti && !ex.ti {
                                                    ex.ti = true;
                                                    changed = true;
                                                }
                                                if agg.tvc && !ex.tvc {
                                                    ex.tvc = true;
                                                    changed = true;
                                                }
                                                if agg.tic && !ex.tic {
                                                    ex.tic = true;
                                                    changed = true;
                                                }
                                                if agg.may_unsited_cont && !ex.may_unsited_cont {
                                                    ex.may_unsited_cont = true;
                                                    changed = true;
                                                }
                                                changed |= extend_set(&mut ex.ns, &agg.ns);
                                                changed |= extend_set(&mut ex.ns_conts, &agg.nsc);
                                                changed |= extend_set(&mut ex.callables, &all_cals);
                                                changed |= extend_set(&mut ex.csites, &agg_cs);
                                                changed |= extend_set(
                                                    &mut ex.unsited_subsites,
                                                    &agg.unsited_subsites,
                                                );
                                                changed |= extend_set(&mut ex.elems, &agg.els);
                                            }
                                        }
                                        ParamBinding::Precise {
                                            this_slot,
                                            formal_base,
                                        } => {
                                            if let Some(ts) = this_slot
                                                && let Some(&pv) = cfd.params.get(ts)
                                            {
                                                for tf in &this_and_arg0 {
                                                    if tf.has_any() {
                                                        apply_carrier!(pv, tf, false, true);
                                                    }
                                                }
                                            }
                                            let callee_nf =
                                                cfd.params.len().saturating_sub(formal_base);
                                            if matches!(
                                                func_bindings[fi],
                                                ParamBinding::OverApproxAll
                                            ) {
                                                let mut agg = DenseValFacts {
                                                    tv: ex_fi.tv,
                                                    ti: ex_fi.ti,
                                                    tvc: ex_fi.tvc,
                                                    tic: ex_fi.tic,
                                                    may_unsited_cont: ex_may_unsited,
                                                    ns: ex_fi.ns.clone(),
                                                    nsc: ex_fi.ns_conts.clone(),
                                                    cals: ex_fi.callables.clone(),
                                                    ccals: ex_fi.callables.clone(),
                                                    csites_non_pta: ex_fi.csites.clone(),
                                                    csites_pta: CsiteSet::new(),
                                                    unsited_subsites: ex_fi
                                                        .unsited_subsites
                                                        .clone(),
                                                    els: ex_fi.elems.clone(),
                                                };
                                                for (_, tf) in &formal_f {
                                                    agg.merge_from(tf);
                                                }
                                                if agg.has_any() {
                                                    for &pv in cfd.params.iter().skip(formal_base) {
                                                        apply_carrier!(pv, &agg, false, true);
                                                    }
                                                    let agg_cs = agg.all_csites();
                                                    let mut all_cals = agg.cals.clone();
                                                    all_cals.extend(agg.ccals.iter().copied());
                                                    let mut all_ns = agg.ns.clone();
                                                    all_ns.extend(agg.nsc.iter().copied());
                                                    for &(rv, _) in &func_rest_insts[cfi] {
                                                        if agg.tv || agg.tvc {
                                                            mark_val_cont!(rv, iid);
                                                        }
                                                        if agg.ti || agg.tic {
                                                            mark_inst_cont!(rv, iid);
                                                        }
                                                        if agg.may_unsited_cont {
                                                            mark_unsited_cont_in_cont!(rv, iid);
                                                        }
                                                        mark_ns_cont!(rv, iid, &all_ns);
                                                        write_cal_field!(
                                                            rv,
                                                            iid,
                                                            SiteCalField::Index,
                                                            &agg.cals,
                                                            &agg.ccals,
                                                            &agg_cs,
                                                            &agg.unsited_subsites
                                                        );
                                                        mark_elem_cont!(rv, iid, &agg.els);
                                                    }
                                                    let ex = &mut func_excess_taint[cfi];
                                                    if agg.tv && !ex.tv {
                                                        ex.tv = true;
                                                        changed = true;
                                                    }
                                                    if agg.ti && !ex.ti {
                                                        ex.ti = true;
                                                        changed = true;
                                                    }
                                                    if agg.tvc && !ex.tvc {
                                                        ex.tvc = true;
                                                        changed = true;
                                                    }
                                                    if agg.tic && !ex.tic {
                                                        ex.tic = true;
                                                        changed = true;
                                                    }
                                                    if agg.may_unsited_cont && !ex.may_unsited_cont
                                                    {
                                                        ex.may_unsited_cont = true;
                                                        changed = true;
                                                    }
                                                    changed |= extend_set(&mut ex.ns, &agg.ns);
                                                    changed |=
                                                        extend_set(&mut ex.ns_conts, &agg.nsc);
                                                    changed |=
                                                        extend_set(&mut ex.callables, &all_cals);
                                                    changed |= extend_set(&mut ex.csites, &agg_cs);
                                                    changed |= extend_set(
                                                        &mut ex.unsited_subsites,
                                                        &agg.unsited_subsites,
                                                    );
                                                    changed |= extend_set(&mut ex.elems, &agg.els);
                                                }
                                            } else {
                                                for (i, &(av, ref af)) in
                                                    formal_f.iter().enumerate()
                                                {
                                                    let single_av: BTreeSet<ValueId> =
                                                        [av, uses.mov_root(av)]
                                                            .into_iter()
                                                            .filter(|&ev| {
                                                                value_may_be_mutable_container_in(
                                                                    module, uses, ev,
                                                                )
                                                            })
                                                            .collect();
                                                    let av_cs = af.all_csites();
                                                    let mut all_cals = af.cals.clone();
                                                    all_cals.extend(af.ccals.iter().copied());
                                                    if let Some(&pv) =
                                                        cfd.params.get(formal_base + i)
                                                    {
                                                        if af.has_any() {
                                                            apply_carrier!(pv, af, false, true);
                                                        }
                                                    } else if i >= callee_nf {
                                                        let ex = &mut func_excess_taint[cfi];
                                                        if af.tv && !ex.tv {
                                                            ex.tv = true;
                                                            changed = true;
                                                        }
                                                        if af.ti && !ex.ti {
                                                            ex.ti = true;
                                                            changed = true;
                                                        }
                                                        if af.tvc && !ex.tvc {
                                                            ex.tvc = true;
                                                            changed = true;
                                                        }
                                                        if af.tic && !ex.tic {
                                                            ex.tic = true;
                                                            changed = true;
                                                        }
                                                        if af.may_unsited_cont
                                                            && !ex.may_unsited_cont
                                                        {
                                                            ex.may_unsited_cont = true;
                                                            changed = true;
                                                        }
                                                        changed |= extend_set(&mut ex.ns, &af.ns);
                                                        changed |=
                                                            extend_set(&mut ex.ns_conts, &af.nsc);
                                                        changed |= extend_set(
                                                            &mut ex.callables,
                                                            &all_cals,
                                                        );
                                                        changed |=
                                                            extend_set(&mut ex.csites, &av_cs);
                                                        changed |= extend_set(
                                                            &mut ex.unsited_subsites,
                                                            &af.unsited_subsites,
                                                        );
                                                        changed |=
                                                            extend_set(&mut ex.elems, &single_av);
                                                    }
                                                    let mut all_ns = af.ns.clone();
                                                    all_ns.extend(af.nsc.iter().copied());
                                                    for &(rv, start) in &func_rest_insts[cfi] {
                                                        if i >= start {
                                                            if af.tv || af.tvc {
                                                                mark_val_cont!(rv, iid);
                                                            }
                                                            if af.ti || af.tic {
                                                                mark_inst_cont!(rv, iid);
                                                            }
                                                            if af.may_unsited_cont {
                                                                mark_unsited_cont_in_cont!(rv, iid);
                                                            }
                                                            mark_ns_cont!(rv, iid, &all_ns);
                                                            write_cal_field!(
                                                                rv,
                                                                iid,
                                                                SiteCalField::Index,
                                                                &af.cals,
                                                                &af.ccals,
                                                                &av_cs,
                                                                &af.unsited_subsites
                                                            );
                                                            mark_elem_cont!(rv, iid, &single_av);
                                                        }
                                                    }
                                                }
                                                if ex_fi.tv
                                                    || ex_fi.ti
                                                    || ex_fi.tvc
                                                    || ex_fi.tic
                                                    || ex_may_unsited
                                                    || !ex_fi.ns.is_empty()
                                                    || !ex_fi.ns_conts.is_empty()
                                                    || !ex_fi.callables.is_empty()
                                                    || !ex_fi.csites.is_empty()
                                                    || !ex_fi.unsited_subsites.is_empty()
                                                    || !ex_fi.elems.is_empty()
                                                {
                                                    let c_nf = caller_formals.len();
                                                    let ex_pf = DenseValFacts {
                                                        tv: ex_fi.tv,
                                                        ti: ex_fi.ti,
                                                        tvc: ex_fi.tvc,
                                                        tic: ex_fi.tic,
                                                        may_unsited_cont: ex_may_unsited,
                                                        ns: ex_fi.ns.clone(),
                                                        nsc: ex_fi.ns_conts.clone(),
                                                        cals: ex_fi.callables.clone(),
                                                        ccals: ex_fi.callables.clone(),
                                                        csites_non_pta: ex_fi.csites.clone(),
                                                        csites_pta: CsiteSet::new(),
                                                        unsited_subsites: ex_fi
                                                            .unsited_subsites
                                                            .clone(),
                                                        els: nested_ex_els.clone(),
                                                    };
                                                    for &pv in
                                                        cfd.params.iter().skip(formal_base + c_nf)
                                                    {
                                                        apply_carrier!(pv, &ex_pf, false, true);
                                                    }
                                                    let mut all_ex_ns = ex_fi.ns.clone();
                                                    all_ex_ns
                                                        .extend(ex_fi.ns_conts.iter().copied());
                                                    for &(rv, _) in &func_rest_insts[cfi] {
                                                        if ex_fi.tv || ex_fi.tvc {
                                                            mark_val_cont!(rv, iid);
                                                        }
                                                        if ex_fi.ti || ex_fi.tic {
                                                            mark_inst_cont!(rv, iid);
                                                        }
                                                        if ex_may_unsited {
                                                            mark_unsited_cont_in_cont!(rv, iid);
                                                        }
                                                        mark_ns_cont!(rv, iid, &all_ex_ns);
                                                        write_cal_field!(
                                                            rv,
                                                            iid,
                                                            SiteCalField::Index,
                                                            &ex_fi.callables,
                                                            &ex_fi.callables,
                                                            &ex_fi.csites,
                                                            &ex_fi.unsited_subsites
                                                        );
                                                        mark_elem_cont!(rv, iid, &ex_fi.elems);
                                                    }
                                                    let ex = &mut func_excess_taint[cfi];
                                                    if ex_fi.tv && !ex.tv {
                                                        ex.tv = true;
                                                        changed = true;
                                                    }
                                                    if ex_fi.ti && !ex.ti {
                                                        ex.ti = true;
                                                        changed = true;
                                                    }
                                                    if ex_fi.tvc && !ex.tvc {
                                                        ex.tvc = true;
                                                        changed = true;
                                                    }
                                                    if ex_fi.tic && !ex.tic {
                                                        ex.tic = true;
                                                        changed = true;
                                                    }
                                                    if ex_may_unsited && !ex.may_unsited_cont {
                                                        ex.may_unsited_cont = true;
                                                        changed = true;
                                                    }
                                                    changed |= extend_set(&mut ex.ns, &ex_fi.ns);
                                                    changed |= extend_set(
                                                        &mut ex.ns_conts,
                                                        &ex_fi.ns_conts,
                                                    );
                                                    changed |= extend_set(
                                                        &mut ex.callables,
                                                        &ex_fi.callables,
                                                    );
                                                    changed |=
                                                        extend_set(&mut ex.csites, &ex_fi.csites);
                                                    changed |= extend_set(
                                                        &mut ex.unsited_subsites,
                                                        &ex_fi.unsited_subsites,
                                                    );
                                                    changed |=
                                                        extend_set(&mut ex.elems, &ex_fi.elems);
                                                }
                                            }
                                            for &(
                                                c_skip,
                                                rv_vc,
                                                rv_ic,
                                                rv_u,
                                                ref rv_nsc,
                                                ref rv_cals,
                                                ref rv_ccals,
                                                ref rv_subs,
                                                ref rv_usubs,
                                                ref rv_els,
                                                ref rv_nested,
                                            ) in &rest_payloads
                                            {
                                                if !rv_vc
                                                    && !rv_ic
                                                    && !rv_u
                                                    && rv_nsc.is_empty()
                                                    && rv_cals.is_empty()
                                                    && rv_ccals.is_empty()
                                                    && rv_subs.is_empty()
                                                    && rv_usubs.is_empty()
                                                    && rv_els.is_empty()
                                                {
                                                    continue;
                                                }
                                                let rv_pf = DenseValFacts {
                                                    tv: rv_vc,
                                                    ti: rv_ic,
                                                    tvc: rv_vc,
                                                    tic: rv_ic,
                                                    may_unsited_cont: rv_u,
                                                    ns: rv_nsc.clone(),
                                                    nsc: rv_nsc.clone(),
                                                    cals: rv_cals.clone(),
                                                    ccals: rv_ccals.clone(),
                                                    csites_non_pta: rv_subs.clone(),
                                                    csites_pta: CsiteSet::new(),
                                                    unsited_subsites: rv_usubs.clone(),
                                                    els: rv_nested.clone(),
                                                };
                                                for &pv in
                                                    cfd.params.iter().skip(formal_base + c_skip)
                                                {
                                                    apply_carrier!(pv, &rv_pf, false, true);
                                                }
                                                for &(rv, _) in &func_rest_insts[cfi] {
                                                    if rv_vc {
                                                        mark_val_cont!(rv, iid);
                                                    }
                                                    if rv_ic {
                                                        mark_inst_cont!(rv, iid);
                                                    }
                                                    if rv_u {
                                                        mark_unsited_cont_in_cont!(rv, iid);
                                                    }
                                                    mark_ns_cont!(rv, iid, rv_nsc);
                                                    write_cal_field!(
                                                        rv,
                                                        iid,
                                                        SiteCalField::Index,
                                                        rv_cals,
                                                        rv_ccals,
                                                        rv_subs,
                                                        rv_usubs
                                                    );
                                                    mark_elem_cont!(rv, iid, rv_els);
                                                }
                                                let mut rv_all_cals = rv_cals.clone();
                                                rv_all_cals.extend(rv_ccals.iter().copied());
                                                let ex = &mut func_excess_taint[cfi];
                                                if rv_vc && !ex.tv {
                                                    ex.tv = true;
                                                    changed = true;
                                                }
                                                if rv_ic && !ex.ti {
                                                    ex.ti = true;
                                                    changed = true;
                                                }
                                                if rv_vc && !ex.tvc {
                                                    ex.tvc = true;
                                                    changed = true;
                                                }
                                                if rv_ic && !ex.tic {
                                                    ex.tic = true;
                                                    changed = true;
                                                }
                                                if rv_u && !ex.may_unsited_cont {
                                                    ex.may_unsited_cont = true;
                                                    changed = true;
                                                }
                                                changed |= extend_set(&mut ex.ns, rv_nsc);
                                                changed |= extend_set(&mut ex.ns_conts, rv_nsc);
                                                changed |=
                                                    extend_set(&mut ex.callables, &rv_all_cals);
                                                changed |= extend_set(&mut ex.csites, rv_subs);
                                                changed |=
                                                    extend_set(&mut ex.unsited_subsites, rv_usubs);
                                                changed |= extend_set(&mut ex.elems, rv_els);
                                            }
                                        }
                                    }
                                }
                                continue;
                            }

                            let this_f = if let Some(t) = effective_this {
                                Some(read_facts!(t, iid))
                            } else if let Some(cs_new) = new_inst_csite {
                                let mut vf = DenseValFacts::default();
                                vf.csites_non_pta.insert(cs_new);
                                Some(vf)
                            } else {
                                None
                            };
                            let explicit_this_arg = this.is_some();
                            let call_complete = callgraph
                                .edge_at(iid)
                                .is_some_and(|e| e.resolution_complete);
                            let arg_f: Vec<(ValueId, DenseValFacts)> =
                                args.iter().map(|&a| (a, read_facts!(a, iid))).collect();
                            let is_spread = matches!(
                                kind,
                                CallKind::Apply | CallKind::NewSpread | CallKind::SuperSpread
                            );

                            for (cf, cf_is_bound) in direct_targets {
                                let in_cg = cg_cals.contains(&cf);
                                if !in_cg {
                                    changed |= extra_callers[cf.index()].insert(iid);
                                }
                                if let Some(cs_new) = new_inst_csite {
                                    let ctor_ps = site_state.ctor_proto_csites[cf.index()].clone();
                                    for ps in ctor_ps {
                                        changed |= site_state.add_proto_parent(cs_new, ps);
                                    }
                                }
                                if matches!(kind, CallKind::New | CallKind::NewSpread)
                                    && unsealed_ctors.get(cf.index())
                                    && let Some(r) = inst.result
                                {
                                    changed |= tainted_inst_vals.insert(r);
                                }
                                let Some(cfd) = module.func(cf) else { continue };
                                let cfi = cf.index();
                                match func_bindings[cfi] {
                                    ParamBinding::OverApproxAll => {
                                        if is_spread {
                                            let mut agg = DenseValFacts::default();
                                            let mut rest_els = BTreeSet::new();
                                            let mut s_tvc = false;
                                            let mut s_tic = false;
                                            let mut s_u = false;
                                            let mut sp_ns = BTreeSet::new();
                                            let mut sp_cals = CallableSet::new();
                                            let mut sp_ccals_extra = CallableSet::new();
                                            let mut sp_subs = CsiteSet::new();
                                            let mut sp_usubs = CsiteSet::new();
                                            let mut sp_els = BTreeSet::new();
                                            let mut sp_nested = BTreeSet::new();
                                            if let Some(ref tf) = this_f {
                                                agg.merge_from(tf);
                                            }
                                            for &(a, ref af) in &arg_f {
                                                let a_u = af.may_unsited_cont
                                                    || site_state
                                                        .is_unsited_cont_in_container_field(
                                                            module,
                                                            uses,
                                                            oracle,
                                                            a,
                                                            SiteCalField::Any,
                                                            iid,
                                                        );
                                                let a_d = site_state.deref_field(
                                                    module,
                                                    uses,
                                                    oracle,
                                                    a,
                                                    iid,
                                                    SiteCalField::Any,
                                                    true,
                                                );
                                                agg.merge_from(af);
                                                agg.ccals.extend(a_d.cals.iter().copied());

                                                let (
                                                    exp_v,
                                                    exp_i,
                                                    exp_u,
                                                    exp_sub,
                                                    exp_cals,
                                                    exp_ccals,
                                                    exp_subs,
                                                    exp_usubs,
                                                    exp_els,
                                                ) = expand_ns!(&af.ns);
                                                s_tvc |= exp_v
                                                    || af.tvc
                                                    || receiver_hits_unsealed(
                                                        a,
                                                        iid,
                                                        &tainted_inst_vals,
                                                        &site_state,
                                                    );
                                                s_tic |= exp_i || af.tic;
                                                s_u |= a_u || exp_u;
                                                sp_ns.extend(af.nsc.iter().copied());
                                                sp_ns.extend(exp_sub);
                                                sp_cals.extend(a_d.cals);
                                                sp_cals.extend(exp_cals);
                                                sp_ccals_extra.extend(exp_ccals);
                                                sp_subs.extend(a_d.subsites);
                                                sp_subs.extend(exp_subs);
                                                sp_usubs.extend(a_d.unsited_subsites);
                                                sp_usubs.extend(exp_usubs);
                                                let mut a_els = af.els.clone();
                                                a_els.extend(exp_els);
                                                for &el in &a_els {
                                                    let el_f = read_facts!(el, iid);
                                                    s_u |= el_f.may_unsited_cont;
                                                    sp_cals.extend(el_f.cals.iter().copied());
                                                    sp_ccals_extra
                                                        .extend(el_f.ccals.iter().copied());
                                                    sp_subs.extend(el_f.all_csites());
                                                    sp_usubs.extend(el_f.unsited_subsites);
                                                    sp_nested.extend(el_f.els);
                                                }
                                                sp_els.extend(a_els);
                                            }
                                            agg.tvc |= s_tvc;
                                            agg.tic |= s_tic;
                                            agg.may_unsited_cont |= s_u;
                                            agg.ns.extend(sp_ns);
                                            agg.cals.extend(sp_cals);
                                            agg.ccals.extend(sp_ccals_extra);
                                            agg.csites_non_pta.extend(sp_subs);
                                            agg.unsited_subsites.extend(sp_usubs);
                                            agg.els.extend(sp_nested);
                                            rest_els.extend(sp_els.into_iter().filter(|&ev| {
                                                value_may_be_mutable_container_in(module, uses, ev)
                                            }));
                                            if agg.has_any() || !rest_els.is_empty() {
                                                let agg_cs = agg.all_csites();
                                                let pf = DenseValFacts {
                                                    tv: agg.tv || agg.tvc,
                                                    ti: agg.ti || agg.tic,
                                                    tvc: agg.tvc,
                                                    tic: agg.tic,
                                                    may_unsited_cont: agg.may_unsited_cont,
                                                    ns: agg.ns.clone(),
                                                    nsc: agg.nsc.clone(),
                                                    cals: agg.cals.clone(),
                                                    ccals: agg.ccals.clone(),
                                                    csites_non_pta: agg_cs.clone(),
                                                    csites_pta: CsiteSet::new(),
                                                    unsited_subsites: agg.unsited_subsites.clone(),
                                                    els: agg.els.clone(),
                                                };
                                                for &pv in &cfd.params {
                                                    if pf.has_any() {
                                                        apply_carrier!(pv, &pf, false, true);
                                                    }
                                                }
                                                let mut all_cals = agg.cals.clone();
                                                all_cals.extend(agg.ccals.iter().copied());
                                                let mut all_ns = agg.ns.clone();
                                                all_ns.extend(agg.nsc.iter().copied());
                                                for &(rv, _) in &func_rest_insts[cfi] {
                                                    if agg.tv || agg.tvc {
                                                        mark_val_cont!(rv, iid);
                                                    }
                                                    if agg.ti || agg.tic {
                                                        mark_inst_cont!(rv, iid);
                                                    }
                                                    if agg.may_unsited_cont {
                                                        mark_unsited_cont_in_cont!(rv, iid);
                                                    }
                                                    mark_ns_cont!(rv, iid, &all_ns);
                                                    write_cal_field!(
                                                        rv,
                                                        iid,
                                                        SiteCalField::Index,
                                                        &agg.cals,
                                                        &agg.ccals,
                                                        &agg_cs,
                                                        &agg.unsited_subsites
                                                    );
                                                    mark_elem_cont!(rv, iid, &rest_els);
                                                }
                                                let ex = &mut func_excess_taint[cfi];
                                                if (agg.tv || agg.tvc) && !ex.tv {
                                                    ex.tv = true;
                                                    changed = true;
                                                }
                                                if (agg.ti || agg.tic) && !ex.ti {
                                                    ex.ti = true;
                                                    changed = true;
                                                }
                                                if agg.tvc && !ex.tvc {
                                                    ex.tvc = true;
                                                    changed = true;
                                                }
                                                if agg.tic && !ex.tic {
                                                    ex.tic = true;
                                                    changed = true;
                                                }
                                                if agg.may_unsited_cont && !ex.may_unsited_cont {
                                                    ex.may_unsited_cont = true;
                                                    changed = true;
                                                }
                                                changed |= extend_set(&mut ex.ns, &agg.ns);
                                                changed |= extend_set(&mut ex.ns_conts, &agg.nsc);
                                                changed |= extend_set(&mut ex.callables, &all_cals);
                                                changed |= extend_set(&mut ex.csites, &agg_cs);
                                                changed |= extend_set(
                                                    &mut ex.unsited_subsites,
                                                    &agg.unsited_subsites,
                                                );
                                                changed |= extend_set(&mut ex.elems, &rest_els);
                                            }
                                        } else {
                                            let mut agg = DenseValFacts::default();
                                            let mut rest_els = BTreeSet::new();
                                            if let Some(ref tf) = this_f {
                                                agg.merge_from(tf);
                                            }
                                            for &(a, ref af) in &arg_f {
                                                agg.merge_from(af);
                                                if value_may_be_mutable_container_in(
                                                    module, uses, a,
                                                ) {
                                                    rest_els.insert(a);
                                                    rest_els.insert(uses.mov_root(a));
                                                }
                                            }
                                            if agg.has_any() || !rest_els.is_empty() {
                                                for &pv in &cfd.params {
                                                    if agg.has_any() {
                                                        apply_carrier!(pv, &agg, false, true);
                                                    }
                                                }
                                                let agg_cs = agg.all_csites();
                                                let mut all_cals = agg.cals.clone();
                                                all_cals.extend(agg.ccals.iter().copied());
                                                let mut all_ns = agg.ns.clone();
                                                all_ns.extend(agg.nsc.iter().copied());
                                                for &(rv, _) in &func_rest_insts[cfi] {
                                                    if agg.tv || agg.tvc {
                                                        mark_val_cont!(rv, iid);
                                                    }
                                                    if agg.ti || agg.tic {
                                                        mark_inst_cont!(rv, iid);
                                                    }
                                                    if agg.may_unsited_cont {
                                                        mark_unsited_cont_in_cont!(rv, iid);
                                                    }
                                                    mark_ns_cont!(rv, iid, &all_ns);
                                                    write_cal_field!(
                                                        rv,
                                                        iid,
                                                        SiteCalField::Index,
                                                        &agg.cals,
                                                        &agg.ccals,
                                                        &agg_cs,
                                                        &agg.unsited_subsites
                                                    );
                                                    mark_elem_cont!(rv, iid, &rest_els);
                                                }
                                                let ex = &mut func_excess_taint[cfi];
                                                if agg.tv && !ex.tv {
                                                    ex.tv = true;
                                                    changed = true;
                                                }
                                                if agg.ti && !ex.ti {
                                                    ex.ti = true;
                                                    changed = true;
                                                }
                                                if agg.tvc && !ex.tvc {
                                                    ex.tvc = true;
                                                    changed = true;
                                                }
                                                if agg.tic && !ex.tic {
                                                    ex.tic = true;
                                                    changed = true;
                                                }
                                                if agg.may_unsited_cont && !ex.may_unsited_cont {
                                                    ex.may_unsited_cont = true;
                                                    changed = true;
                                                }
                                                changed |= extend_set(&mut ex.ns, &agg.ns);
                                                changed |= extend_set(&mut ex.ns_conts, &agg.nsc);
                                                changed |= extend_set(&mut ex.callables, &all_cals);
                                                changed |= extend_set(&mut ex.csites, &agg_cs);
                                                changed |= extend_set(
                                                    &mut ex.unsited_subsites,
                                                    &agg.unsited_subsites,
                                                );
                                                changed |= extend_set(&mut ex.elems, &rest_els);
                                            }
                                        }
                                    }
                                    ParamBinding::Precise {
                                        this_slot,
                                        formal_base,
                                    } => {
                                        let pta_arg_edge = !cf_is_bound && in_cg && call_complete;
                                        let pta_this_edge = explicit_this_arg && pta_arg_edge;
                                        if !cf_is_bound
                                            && let Some(ref tf) = this_f
                                            && let Some(ts) = this_slot
                                            && let Some(&pv) = cfd.params.get(ts)
                                            && tf.has_any()
                                        {
                                            apply_carrier!(pv, tf, pta_this_edge, true);
                                        }
                                        if is_spread {
                                            let mut s_tv = false;
                                            let mut s_ti = false;
                                            let mut s_tvc = false;
                                            let mut s_tic = false;
                                            let mut s_u = false;
                                            let mut sp_ns = BTreeSet::new();
                                            let mut sp_cals = CallableSet::new();
                                            let mut sp_ccals = CallableSet::new();
                                            let mut sp_subs = CsiteSet::new();
                                            let mut sp_usubs = CsiteSet::new();
                                            let mut sp_els = BTreeSet::new();
                                            let mut sp_nested = BTreeSet::new();
                                            for &(a, ref af) in &arg_f {
                                                let a_u = af.may_unsited_cont
                                                    || site_state
                                                        .is_unsited_cont_in_container_field(
                                                            module,
                                                            uses,
                                                            oracle,
                                                            a,
                                                            SiteCalField::Any,
                                                            iid,
                                                        );
                                                let a_d = site_state.deref_field(
                                                    module,
                                                    uses,
                                                    oracle,
                                                    a,
                                                    iid,
                                                    SiteCalField::Any,
                                                    true,
                                                );
                                                s_tv |= af.tv;
                                                s_ti |= af.ti;
                                                let (
                                                    exp_v,
                                                    exp_i,
                                                    exp_u,
                                                    exp_sub,
                                                    exp_cals,
                                                    exp_ccals,
                                                    exp_subs,
                                                    exp_usubs,
                                                    exp_els,
                                                ) = expand_ns!(&af.ns);
                                                s_tvc |= exp_v
                                                    || af.tvc
                                                    || receiver_hits_unsealed(
                                                        a,
                                                        iid,
                                                        &tainted_inst_vals,
                                                        &site_state,
                                                    );
                                                s_tic |= exp_i || af.tic;
                                                s_u |= a_u || exp_u;
                                                sp_ns.extend(af.nsc.iter().copied());
                                                sp_ns.extend(exp_sub);
                                                sp_cals.extend(a_d.cals);
                                                sp_cals.extend(exp_cals);
                                                sp_ccals.extend(a_d.ccals);
                                                sp_ccals.extend(exp_ccals);
                                                sp_subs.extend(a_d.subsites);
                                                sp_subs.extend(exp_subs);
                                                sp_usubs.extend(a_d.unsited_subsites);
                                                sp_usubs.extend(exp_usubs);
                                                let mut a_els = af.els.clone();
                                                a_els.extend(exp_els);
                                                for &el in &a_els {
                                                    let el_f = read_facts!(el, iid);
                                                    s_u |= el_f.may_unsited_cont;
                                                    sp_cals.extend(el_f.cals.iter().copied());
                                                    sp_ccals.extend(el_f.ccals.iter().copied());
                                                    sp_subs.extend(el_f.all_csites());
                                                    sp_usubs.extend(el_f.unsited_subsites);
                                                    sp_nested.extend(el_f.els);
                                                }
                                                sp_els.extend(a_els);
                                            }
                                            if s_tv
                                                || s_ti
                                                || s_tvc
                                                || s_tic
                                                || s_u
                                                || !sp_ns.is_empty()
                                                || !sp_cals.is_empty()
                                                || !sp_ccals.is_empty()
                                                || !sp_subs.is_empty()
                                                || !sp_usubs.is_empty()
                                                || !sp_els.is_empty()
                                                || !sp_nested.is_empty()
                                            {
                                                let pf = DenseValFacts {
                                                    tv: s_tv || s_tvc,
                                                    ti: s_ti || s_tic,
                                                    tvc: s_tvc,
                                                    tic: s_tic,
                                                    may_unsited_cont: s_u,
                                                    ns: sp_ns.clone(),
                                                    nsc: sp_ns.clone(),
                                                    cals: sp_cals.clone(),
                                                    ccals: sp_ccals.clone(),
                                                    csites_non_pta: sp_subs.clone(),
                                                    csites_pta: CsiteSet::new(),
                                                    unsited_subsites: sp_usubs.clone(),
                                                    els: sp_nested,
                                                };
                                                for &pv in cfd.params.iter().skip(formal_base) {
                                                    apply_carrier!(pv, &pf, false, true);
                                                }
                                                for &(rv, _) in &func_rest_insts[cfi] {
                                                    if s_tv || s_tvc {
                                                        mark_val_cont!(rv, iid);
                                                    }
                                                    if s_ti || s_tic {
                                                        mark_inst_cont!(rv, iid);
                                                    }
                                                    if s_u {
                                                        mark_unsited_cont_in_cont!(rv, iid);
                                                    }
                                                    mark_ns_cont!(rv, iid, &sp_ns);
                                                    write_cal_field!(
                                                        rv,
                                                        iid,
                                                        SiteCalField::Index,
                                                        &sp_cals,
                                                        &sp_ccals,
                                                        &sp_subs,
                                                        &sp_usubs
                                                    );
                                                    mark_elem_cont!(rv, iid, &sp_els);
                                                }
                                                let mut sp_all_cals = sp_cals;
                                                sp_all_cals.extend(sp_ccals);
                                                let ex = &mut func_excess_taint[cfi];
                                                if (s_tv || s_tvc) && !ex.tv {
                                                    ex.tv = true;
                                                    changed = true;
                                                }
                                                if (s_ti || s_tic) && !ex.ti {
                                                    ex.ti = true;
                                                    changed = true;
                                                }
                                                if s_tvc && !ex.tvc {
                                                    ex.tvc = true;
                                                    changed = true;
                                                }
                                                if s_tic && !ex.tic {
                                                    ex.tic = true;
                                                    changed = true;
                                                }
                                                if s_u && !ex.may_unsited_cont {
                                                    ex.may_unsited_cont = true;
                                                    changed = true;
                                                }
                                                changed |= extend_set(&mut ex.ns, &sp_ns);
                                                changed |= extend_set(&mut ex.ns_conts, &sp_ns);
                                                changed |=
                                                    extend_set(&mut ex.callables, &sp_all_cals);
                                                changed |= extend_set(&mut ex.csites, &sp_subs);
                                                changed |=
                                                    extend_set(&mut ex.unsited_subsites, &sp_usubs);
                                                changed |= extend_set(&mut ex.elems, &sp_els);
                                            }
                                        } else {
                                            let callee_nf =
                                                cfd.params.len().saturating_sub(formal_base);
                                            for (k, &(av, ref af)) in arg_f.iter().enumerate() {
                                                let single_av: BTreeSet<ValueId> =
                                                    [av, uses.mov_root(av)]
                                                        .into_iter()
                                                        .filter(|&ev| {
                                                            value_may_be_mutable_container_in(
                                                                module, uses, ev,
                                                            )
                                                        })
                                                        .collect();
                                                let av_cs = af.all_csites();
                                                let mut all_cals = af.cals.clone();
                                                all_cals.extend(af.ccals.iter().copied());
                                                if cf_is_bound {
                                                    for &pv in cfd.params.iter().skip(formal_base) {
                                                        if af.has_any() {
                                                            apply_carrier!(pv, af, false, true);
                                                        }
                                                    }
                                                    let ex = &mut func_excess_taint[cfi];
                                                    if af.tv && !ex.tv {
                                                        ex.tv = true;
                                                        changed = true;
                                                    }
                                                    if af.ti && !ex.ti {
                                                        ex.ti = true;
                                                        changed = true;
                                                    }
                                                    if af.tvc && !ex.tvc {
                                                        ex.tvc = true;
                                                        changed = true;
                                                    }
                                                    if af.tic && !ex.tic {
                                                        ex.tic = true;
                                                        changed = true;
                                                    }
                                                    if af.may_unsited_cont && !ex.may_unsited_cont {
                                                        ex.may_unsited_cont = true;
                                                        changed = true;
                                                    }
                                                    changed |= extend_set(&mut ex.ns, &af.ns);
                                                    changed |=
                                                        extend_set(&mut ex.ns_conts, &af.nsc);
                                                    changed |=
                                                        extend_set(&mut ex.callables, &all_cals);
                                                    changed |= extend_set(&mut ex.csites, &av_cs);
                                                    changed |= extend_set(
                                                        &mut ex.unsited_subsites,
                                                        &af.unsited_subsites,
                                                    );
                                                    changed |=
                                                        extend_set(&mut ex.elems, &single_av);
                                                } else if let Some(&pv) =
                                                    cfd.params.get(formal_base + k)
                                                {
                                                    if af.has_any() {
                                                        apply_carrier!(pv, af, pta_arg_edge, true);
                                                    }
                                                } else if k >= callee_nf {
                                                    let ex = &mut func_excess_taint[cfi];
                                                    if af.tv && !ex.tv {
                                                        ex.tv = true;
                                                        changed = true;
                                                    }
                                                    if af.ti && !ex.ti {
                                                        ex.ti = true;
                                                        changed = true;
                                                    }
                                                    if af.tvc && !ex.tvc {
                                                        ex.tvc = true;
                                                        changed = true;
                                                    }
                                                    if af.tic && !ex.tic {
                                                        ex.tic = true;
                                                        changed = true;
                                                    }
                                                    if af.may_unsited_cont && !ex.may_unsited_cont {
                                                        ex.may_unsited_cont = true;
                                                        changed = true;
                                                    }
                                                    changed |= extend_set(&mut ex.ns, &af.ns);
                                                    changed |=
                                                        extend_set(&mut ex.ns_conts, &af.nsc);
                                                    changed |=
                                                        extend_set(&mut ex.callables, &all_cals);
                                                    changed |= extend_set(&mut ex.csites, &av_cs);
                                                    changed |= extend_set(
                                                        &mut ex.unsited_subsites,
                                                        &af.unsited_subsites,
                                                    );
                                                    changed |=
                                                        extend_set(&mut ex.elems, &single_av);
                                                }
                                                for &(rv, start) in &func_rest_insts[cfi] {
                                                    if cf_is_bound || k >= start {
                                                        if af.tv || af.tvc {
                                                            mark_val_cont!(rv, iid);
                                                        }
                                                        if af.ti || af.tic {
                                                            mark_inst_cont!(rv, iid);
                                                        }
                                                        if af.may_unsited_cont {
                                                            mark_unsited_cont_in_cont!(rv, iid);
                                                        }
                                                        let mut all_ns = af.ns.clone();
                                                        all_ns.extend(af.nsc.iter().copied());
                                                        mark_ns_cont!(rv, iid, &all_ns);
                                                        write_cal_field!(
                                                            rv,
                                                            iid,
                                                            SiteCalField::Index,
                                                            &af.cals,
                                                            &af.ccals,
                                                            &av_cs,
                                                            &af.unsited_subsites
                                                        );
                                                        mark_elem_cont!(rv, iid, &single_av);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        Op::Return { value: Some(rv) } | Op::AsyncResolve { value: rv, .. } => {
                            let is_sync_ret = matches!(inst.op, Op::Return { .. });
                            let f = read_facts!(*rv, iid);
                            if f.has_any() {
                                for &caller_iid in callgraph.callers_of(fid) {
                                    let Some(ci) = module.inst(caller_iid) else {
                                        continue;
                                    };
                                    if let Some(cres) = ci.result {
                                        let caller_is_new = matches!(
                                            ci.op,
                                            Op::Call {
                                                kind: CallKind::New | CallKind::NewSpread,
                                                ..
                                            }
                                        );
                                        let caller_complete = callgraph
                                            .edge_at(caller_iid)
                                            .is_some_and(|e| e.resolution_complete);
                                        apply_carrier!(
                                            cres,
                                            &f,
                                            is_sync_ret && !caller_is_new && caller_complete,
                                            true
                                        );
                                    }
                                }
                                for &caller_iid in &extra_callers[fi] {
                                    if let Some(cres) =
                                        module.inst(caller_iid).and_then(|i| i.result)
                                    {
                                        apply_carrier!(cres, &f, false, true);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        for (cfi, ecs) in extra_callers.iter().enumerate() {
            if !ecs.is_empty() && widened_dyn_key_funcs.set(cfi) {
                changed = true;
            }
        }
        if site_state.internal_changed {
            site_state.internal_changed = false;
            changed = true;
        }

        if !changed {
            converged = true;
            break;
        }
    }
    assert!(
        converged,
        "dense reference solver must converge within 512 rounds"
    );

    reopened_calls
}

// ── IR Test Construction Helpers ─────────────────────────────────────────────

fn add_record_class(
    m: &mut Module,
    descriptor: &str,
    logical_name: &str,
    esm: EsModule,
) -> ClassId {
    let d_sym = m.sym.intern(descriptor);
    let n_sym = m.sym.intern(logical_name);
    let cid = ClassId::new(m.classes.len() as u32);
    let mut cd = ClassData::new(d_sym, n_sym);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);
    m.add_module_record(ModuleRecord {
        name: n_sym,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(esm),
    });
    cid
}

fn add_fn_in_class(
    m: &mut Module,
    cid: ClassId,
    name: &str,
    kind: FunctionKind,
    formals: u16,
) -> (FuncId, BlockId, Vec<ValueId>) {
    let role = match name {
        "func_main_0" => FuncRole::ModuleInit,
        "<cctor>" => FuncRole::ClassStaticInit,
        _ => FuncRole::Normal,
    };
    let sym = m.sym.intern(name);
    let fid = FuncId::new(m.functions.len() as u32);
    let mut fd = FunctionData::new(cid, sym, kind);
    fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
    fd.role = role;
    let bid = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    fd.blocks.push(bid);
    let mut params = Vec::with_capacity((3 + formals) as usize);
    for i in 0..(3 + formals) {
        let vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(i),
            ty: Ty::Any,
        });
        fd.params.push(vid);
        params.push(vid);
    }
    m.functions.push(fd);
    m.classes[cid.index()].methods.push(fid);
    (fid, bid, params)
}

fn add_bb(m: &mut Module, fid: FuncId) -> BlockId {
    let bid = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[fid.index()].blocks.push(bid);
    bid
}

fn emit_v(m: &mut Module, b: BlockId, op: Op) -> (InstId, ValueId) {
    assert!(op.has_result());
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

fn emit_no_res(m: &mut Module, b: BlockId, op: Op) -> InstId {
    assert!(!op.has_result());
    let iid = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op,
        result: None,
        block: b,
        loc: None,
    });
    m.blocks[b.index()].insts.push(iid);
    iid
}

fn const_undef_v(m: &mut Module, b: BlockId) -> ValueId {
    let c = m.consts.intern(Const::Undefined);
    emit_v(m, b, Op::LoadConst(c)).1
}

fn const_str_v(m: &mut Module, b: BlockId, s: &str) -> ValueId {
    let sym = m.sym.intern(s);
    let c = m.consts.intern(Const::String(sym));
    emit_v(m, b, Op::LoadConst(c)).1
}

fn const_num_v(m: &mut Module, b: BlockId, n: f64) -> ValueId {
    let c = m.consts.intern(Const::number(n));
    emit_v(m, b, Op::LoadConst(c)).1
}

fn mk_closure(m: &mut Module, b: BlockId, body: FuncId, length: u16) -> (InstId, ValueId) {
    let (_, def_v) = emit_v(
        m,
        b,
        Op::DefineFunc {
            body,
            env: EnvBase::Current,
            captures: Vec::new(),
            length,
        },
    );
    emit_v(m, b, Op::AllocClosure { func: def_v })
}

fn mk_class(
    m: &mut Module,
    b: BlockId,
    ctor: FuncId,
    methods: &[(&str, FuncId, FunctionKind, bool)],
) -> ValueId {
    let mut items = Vec::new();
    let mut attrs = Vec::new();
    let mut non_static = 0usize;
    for &(mname, mfid, fkind, is_static) in methods {
        if !is_static {
            non_static += 1;
        }
        let msym = m.sym.intern(mname);
        items.push(m.consts.intern(Const::String(msym)));
        items.push(m.consts.intern(Const::method_ref(mfid)));
        attrs.push(MemberAttrs {
            is_static,
            kind: fkind,
        });
    }
    items.push(m.consts.intern(Const::number(non_static as f64)));
    let members = m.consts.push_array(items);
    emit_v(
        m,
        b,
        Op::DefineClass(Box::new(DefineClassData {
            ctor,
            heritage: None,
            members,
            member_attrs: attrs,
            count: 0,
        })),
    )
    .1
}

fn mk_plain_obj(m: &mut Module, b: BlockId) -> (InstId, ValueId) {
    let shape = m.consts.push_object([]);
    emit_v(m, b, Op::AllocObject { shape })
}

fn mk_plain_arr(m: &mut Module, b: BlockId) -> (InstId, ValueId) {
    emit_v(m, b, Op::AllocArray { shape: None })
}

/// Emit `Object.defineProperty(target, prop_name, {})` so `target`'s constructor
/// is genuinely marked PTA-unmodeled unsealed in `ClosedHarvest`.
fn emit_object_define_property(m: &mut Module, b: BlockId, target: ValueId, prop_name: &str) {
    let obj_sym = m.sym.intern("Object");
    let def_prop_sym = m.sym.intern("defineProperty");
    let (_, obj_global) = emit_v(
        m,
        b,
        Op::TryGetGlobal {
            name: obj_sym,
            default: None,
        },
    );
    let (_, def_prop_fn) = emit_v(
        m,
        b,
        Op::LoadProp {
            object: obj_global,
            name: def_prop_sym,
        },
    );
    let key_v = const_str_v(m, b, prop_name);
    let (_, desc_v) = mk_plain_obj(m, b);
    let _ = emit_v(
        m,
        b,
        Op::Call {
            callee: def_prop_fn,
            this: Some(obj_global),
            args: vec![target, key_v, desc_v],
            kind: CallKind::Dynamic,
        },
    );
}

fn assert_sparse_matches_dense(
    m: &Module,
    links: &ModuleLinkTable,
    cg: &CallGraph,
    oracle: &dyn ClosedDispatchOracle,
    unsealed_ctors: &FuncBitSet,
) -> BitSet {
    let uses = ModuleUses::build(m);
    let lex = StaticLexEnvIndex::build(m, links);
    let mut budget = SolverBudget::unbounded();
    let sparse = compute_pta_unmodeled_reopened_calls(
        m,
        &uses,
        links,
        &lex,
        cg,
        oracle,
        None,
        unsealed_ctors,
        &mut budget,
    )
    .expect("unbounded uncancelled sparse solver must succeed");
    let dense = dense_reference_pta_unmodeled_reopened_calls(
        m,
        &uses,
        links,
        &lex,
        cg,
        oracle,
        unsealed_ctors,
    );
    assert_eq!(
        sparse, dense,
        "sparse incremental reopened_calls diverged from dense reference"
    );
    let is_no_alias = oracle.is_location_independent()
        && (0..m.values.len()).all(|vi| {
            let v = ValueId::new(vi as u32);
            oracle.may_sites_at(v, InstId::new(0)).is_none()
                && oracle
                    .known_sites_ignoring_unknown(v, InstId::new(0))
                    .is_none()
        });
    if is_no_alias {
        let fi_oracle = independent_field_insensitive_reopened_oracle(m, links, cg, unsealed_ctors);
        for iid_idx in sparse.iter_ones() {
            assert!(
                fi_oracle.contains(iid_idx),
                "sparse solver reopened InstId({iid_idx}) outside independent field-insensitive superset"
            );
        }
    }
    sparse
}

// ── Test 1: 63 / 64 / 65 Object Routing Table (Zero `K=64` Cliff) ────────────

#[test]
fn routing_table_63_64_65_entries_exact_dense_sparse_equivalence() {
    for entry_count in [63usize, 64, 65] {
        let mut m = Module::new();
        let cid = add_record_class(
            &mut m,
            "Lcom.app/router;",
            "com.app/router",
            EsModule {
                imports: Vec::new(),
                exports: Vec::new(),
                module_requests: Vec::new(),
            },
        );

        let (unsealed_ctor, b_ctor, ctor_params) =
            add_fn_in_class(&mut m, cid, "Unsealed", FunctionKind::Constructor, 0);
        emit_no_res(
            &mut m,
            b_ctor,
            Op::Return {
                value: Some(ctor_params[2]),
            },
        );

        let (clean_leaf, b_leaf, _) =
            add_fn_in_class(&mut m, cid, "clean_leaf", FunctionKind::Function, 0);
        let c1 = const_num_v(&mut m, b_leaf, 1.0);
        emit_no_res(&mut m, b_leaf, Op::Return { value: Some(c1) });

        // Create `entry_count` distinct handler methods on a shared routing table object.
        // Entry `0` calls `clean_leaf` (must stay closed); entry `entry_count - 1`
        // calls its formal parameter `cb()` (reopened when `u.hook` flows into it).
        let mut entry_funcs = Vec::with_capacity(entry_count);
        let mut entry_inner_calls = Vec::with_capacity(entry_count);
        for idx in 0..entry_count {
            let fname = format!("route_{idx}");
            let (efid, ebb, eparams) =
                add_fn_in_class(&mut m, cid, &fname, FunctionKind::Function, 1);
            let inner_call_iid = if idx + 1 == entry_count {
                let (ciid, r) = emit_v(
                    &mut m,
                    ebb,
                    Op::Call {
                        callee: eparams[3],
                        this: None,
                        args: Vec::new(),
                        kind: CallKind::Dynamic,
                    },
                );
                emit_no_res(&mut m, ebb, Op::Return { value: Some(r) });
                ciid
            } else {
                let (_, cl) = mk_closure(&mut m, ebb, clean_leaf, 0);
                let (ciid, r) = emit_v(
                    &mut m,
                    ebb,
                    Op::Call {
                        callee: cl,
                        this: None,
                        args: Vec::new(),
                        kind: CallKind::Dynamic,
                    },
                );
                emit_no_res(&mut m, ebb, Op::Return { value: Some(r) });
                ciid
            };
            entry_funcs.push(efid);
            entry_inner_calls.push(inner_call_iid);
        }

        let (_, b_main, _) = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
        let cls_v = mk_class(&mut m, b_main, unsealed_ctor, &[]);
        let (_, u_inst) = emit_v(
            &mut m,
            b_main,
            Op::Call {
                callee: cls_v,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        emit_object_define_property(&mut m, b_main, u_inst, "hook");

        let (_, router_obj) = mk_plain_obj(&mut m, b_main);
        let (_, elem_bag) = mk_plain_arr(&mut m, b_main);
        let push_sym = m.sym.intern("push");
        for (idx, &efid) in entry_funcs.iter().enumerate() {
            let (_, clos) = mk_closure(&mut m, b_main, efid, 1);
            let m_sym = m.sym.intern(&format!("m_{idx}"));
            emit_no_res(
                &mut m,
                b_main,
                Op::StoreProp {
                    object: router_obj,
                    name: m_sym,
                    value: clos,
                },
            );
            let (_, push_fn) = emit_v(
                &mut m,
                b_main,
                Op::LoadProp {
                    object: elem_bag,
                    name: push_sym,
                },
            );
            let _ = emit_v(
                &mut m,
                b_main,
                Op::Call {
                    callee: push_fn,
                    this: Some(elem_bag),
                    args: vec![clos],
                    kind: CallKind::Dynamic,
                },
            );
        }

        // Invoke entry 0 with `undefined` (clean), and invoke entry `entry_count - 1`
        // via `Reflect.apply` unpacking `[tainted_hook]` over the `entry_count`-element
        // container so >64 `site_elems` / `site_callables` are exercised!
        let m0_sym = m.sym.intern("m_0");
        let (_, m0_fn) = emit_v(
            &mut m,
            b_main,
            Op::LoadProp {
                object: router_obj,
                name: m0_sym,
            },
        );
        let undef_v = const_undef_v(&mut m, b_main);
        let _ = emit_v(
            &mut m,
            b_main,
            Op::Call {
                callee: m0_fn,
                this: Some(router_obj),
                args: vec![undef_v],
                kind: CallKind::Dynamic,
            },
        );

        let hook_sym = m.sym.intern("hook");
        let (_, tainted_hook) = emit_v(
            &mut m,
            b_main,
            Op::LoadProp {
                object: u_inst,
                name: hook_sym,
            },
        );
        let last_sym = m.sym.intern(&format!("m_{}", entry_count - 1));
        let (_, last_fn) = emit_v(
            &mut m,
            b_main,
            Op::LoadProp {
                object: router_obj,
                name: last_sym,
            },
        );
        // Also spread `elem_bag` (with `entry_count` closures) into `copied_bag` via `ArraySpread`
        // to exercise >64 element sets through `HybridBitSet`.
        let (_, copied_bag) = mk_plain_arr(&mut m, b_main);
        let zero_v = const_num_v(&mut m, b_main, 0.0);
        let _ = emit_v(
            &mut m,
            b_main,
            Op::ArraySpread {
                dst: copied_bag,
                index: zero_v,
                src: elem_bag,
            },
        );
        let _ = emit_v(
            &mut m,
            b_main,
            Op::Call {
                callee: last_fn,
                this: Some(router_obj),
                args: vec![tainted_hook],
                kind: CallKind::Dynamic,
            },
        );
        emit_no_res(&mut m, b_main, Op::Return { value: None });

        assert!(
            verify_module(&m).errors.is_empty(),
            "verifier errors on {entry_count}-entry routing module"
        );

        let links = ModuleLinkTable::build(&m);
        let base_cg = CallGraph::build_with_links(&m, &links);
        let pta_parts =
            analyze_with_links_and_roots(&m, &links, &base_cg, &PtaConfig::default(), None)
                .into_parts();
        let oracle = Rung2AliasOracle::new(&m, pta_parts.tables, pta_parts.stats);
        let closed = oracle
            .closed_dispatch()
            .expect("uncapped whole-module Rung-2 PTA must build ClosedDispatchIndex");
        assert_eq!(
            closed.status(),
            ClosedDispatchStatus::Converged,
            "entry_count={entry_count} must converge cleanly"
        );
        assert!(closed.has_pta_unmodeled_hazard());

        let mut unsealed = FuncBitSet::new(m.functions.len());
        unsealed.set(unsealed_ctor.index());
        let sparse = assert_sparse_matches_dense(&m, &links, &pta_parts.graph, &oracle, &unsealed);

        let last_inner = entry_inner_calls[entry_count - 1];
        let clean_inner = entry_inner_calls[0];
        assert!(
            sparse.contains(last_inner.index()),
            "entry #{entry_count} inner callback call must be reopened"
        );
        assert!(
            !sparse.contains(clean_inner.index()),
            "entry #0 clean call must NOT be spuriously reopened at entry_count={entry_count}"
        );
        assert!(closed.should_reopen_pta_prop_call(last_inner));
        assert!(!closed.should_reopen_pta_prop_call(clean_inner));
    }
}

// ── Test 2: Mid-Solve Dynamic Closures + Reflective Calls + Late Return Replay ─

#[test]
fn mid_solve_dynamic_closures_reflective_calls_and_late_return_replay_match_dense() {
    let mut m = Module::new();

    let s_prod = m.sym.intern("exportedProducer");
    let s_box = m.sym.intern("exportedBox");
    let s_rel_lib = m.sym.intern("./lib");

    let c_lib = add_record_class(
        &mut m,
        "Lcom.app/lib;",
        "com.app/lib",
        EsModule {
            imports: Vec::new(),
            exports: vec![
                ExportDecl::Local {
                    local_name: s_prod,
                    export_name: s_prod,
                },
                ExportDecl::Local {
                    local_name: s_box,
                    export_name: s_box,
                },
            ],
            module_requests: Vec::new(),
        },
    );
    let c_app = add_record_class(
        &mut m,
        "Lcom.app/app;",
        "com.app/app",
        EsModule {
            imports: vec![ImportDecl::Namespace {
                local_name: s_rel_lib,
                module_request: s_rel_lib,
            }],
            exports: Vec::new(),
            module_requests: vec![ModuleRequest {
                specifier: s_rel_lib,
                lazy: false,
            }],
        },
    );

    // Function 0: `Unsealed` constructor.
    let (unsealed_ctor, b_unsealed, unsealed_params) =
        add_fn_in_class(&mut m, c_lib, "Unsealed", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m,
        b_unsealed,
        Op::Return {
            value: Some(unsealed_params[2]),
        },
    );

    // Function 1: `early_producer` — placed BEFORE `c_lib::func_main_0` and `c_app::func_main_0`
    // with ZERO static CallGraph callers! It reads `u` from `TryGetGlobal("gUnsealed")`,
    // loads `u.hook`, and `Return`s it. Only mid-solve dynamic closure discovery via
    // `Lex -> ModuleExport -> Namespace -> Array.push/pop -> Reflect.apply` discovers its caller!
    let (early_producer, b_early, _) =
        add_fn_in_class(&mut m, c_lib, "early_producer", FunctionKind::Function, 0);
    let g_unsealed_sym = m.sym.intern("gUnsealed");
    let (_, u_from_g) = emit_v(
        &mut m,
        b_early,
        Op::TryGetGlobal {
            name: g_unsealed_sym,
            default: None,
        },
    );
    let hook_sym = m.sym.intern("hook");
    let (_, early_tainted) = emit_v(
        &mut m,
        b_early,
        Op::LoadProp {
            object: u_from_g,
            name: hook_sym,
        },
    );
    emit_no_res(
        &mut m,
        b_early,
        Op::Return {
            value: Some(early_tainted),
        },
    );

    // Targets invoked exclusively via reflective `call`, `apply`, and `bind`:
    let (call_sink_fn, b_csink, csink_params) =
        add_fn_in_class(&mut m, c_app, "call_sink", FunctionKind::Function, 1);
    let (reopened_torn_off_call, csink_r) = emit_v(
        &mut m,
        b_csink,
        Op::Call {
            callee: csink_params[3],
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(
        &mut m,
        b_csink,
        Op::Return {
            value: Some(csink_r),
        },
    );

    let (apply_sink_fn, b_asink, asink_params) =
        add_fn_in_class(&mut m, c_lib, "apply_sink", FunctionKind::Function, 1);
    let (reopened_apply_call, asink_r) = emit_v(
        &mut m,
        b_asink,
        Op::Call {
            callee: asink_params[3],
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(
        &mut m,
        b_asink,
        Op::Return {
            value: Some(asink_r),
        },
    );

    let (bind_sink_fn, b_bsink, bsink_params) =
        add_fn_in_class(&mut m, c_app, "bind_sink", FunctionKind::Function, 1);
    let (reopened_bind_call, bsink_r) = emit_v(
        &mut m,
        b_bsink,
        Op::Call {
            callee: bsink_params[3],
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(
        &mut m,
        b_bsink,
        Op::Return {
            value: Some(bsink_r),
        },
    );

    let (clean_fn, b_clean, _) =
        add_fn_in_class(&mut m, c_app, "clean_fn", FunctionKind::Function, 0);
    let c7 = const_num_v(&mut m, b_clean, 7.0);
    emit_no_res(&mut m, b_clean, Op::Return { value: Some(c7) });

    // `c_lib::func_main_0`: instantiate `new Unsealed()`, `Object.defineProperty`, store to
    // `gUnsealed`, funnel `early_producer` through `NewLexEnv` -> `PutLexVar` -> `GetLexVar` ->
    // `StoreModuleVar(0)`, and store `{ fn: apply_sink }` to `StoreModuleVar(1)`.
    let (_, b_lib_main, _) =
        add_fn_in_class(&mut m, c_lib, "func_main_0", FunctionKind::Function, 0);
    let cls_v = mk_class(&mut m, b_lib_main, unsealed_ctor, &[]);
    let (_, u_inst) = emit_v(
        &mut m,
        b_lib_main,
        Op::Call {
            callee: cls_v,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_object_define_property(&mut m, b_lib_main, u_inst, "hook");
    emit_no_res(
        &mut m,
        b_lib_main,
        Op::StoreGlobal {
            name: g_unsealed_sym,
            value: u_inst,
        },
    );

    let _ = emit_v(
        &mut m,
        b_lib_main,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 1,
            kind: LexEnvKind::Plain,
        },
    );
    let (_, prod_clos) = mk_closure(&mut m, b_lib_main, early_producer, 0);
    emit_no_res(
        &mut m,
        b_lib_main,
        Op::PutLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            value: prod_clos,
            kind: LexEnvKind::Plain,
        },
    );
    let (_, prod_from_lex) = emit_v(
        &mut m,
        b_lib_main,
        Op::GetLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    emit_no_res(&mut m, b_lib_main, Op::PopLexEnv);
    emit_no_res(
        &mut m,
        b_lib_main,
        Op::StoreModuleVar {
            index: 0,
            value: prod_from_lex,
        },
    );

    let (_, box_obj) = mk_plain_obj(&mut m, b_lib_main);
    let (_, apply_clos) = mk_closure(&mut m, b_lib_main, apply_sink_fn, 1);
    let fn_sym = m.sym.intern("fn");
    emit_no_res(
        &mut m,
        b_lib_main,
        Op::StoreProp {
            object: box_obj,
            name: fn_sym,
            value: apply_clos,
        },
    );
    emit_no_res(
        &mut m,
        b_lib_main,
        Op::StoreModuleVar {
            index: 1,
            value: box_obj,
        },
    );
    emit_no_res(&mut m, b_lib_main, Op::Return { value: None });

    // `c_app::func_main_0`: import namespace `./lib`, push/pop `ns.exportedProducer`,
    // invoke via `Reflect.apply`, and fan the returned tainted value across torn-off
    // `fn.call`, `fn.apply`, `fn.bind` + global slot, and `globalThis[dynKey]`.
    let (_, b_app_main, app_params) =
        add_fn_in_class(&mut m, c_app, "func_main_0", FunctionKind::Function, 1);
    let (_, ns_lib) = emit_v(&mut m, b_app_main, Op::GetModuleNamespace { index: 0 });
    let (_, ns_prod) = emit_v(
        &mut m,
        b_app_main,
        Op::LoadProp {
            object: ns_lib,
            name: s_prod,
        },
    );
    let (_, q_arr) = mk_plain_arr(&mut m, b_app_main);
    let push_sym = m.sym.intern("push");
    let pop_sym = m.sym.intern("pop");
    let (_, push_fn) = emit_v(
        &mut m,
        b_app_main,
        Op::LoadProp {
            object: q_arr,
            name: push_sym,
        },
    );
    let _ = emit_v(
        &mut m,
        b_app_main,
        Op::Call {
            callee: push_fn,
            this: Some(q_arr),
            args: vec![ns_prod],
            kind: CallKind::Dynamic,
        },
    );
    let (_, pop_fn) = emit_v(
        &mut m,
        b_app_main,
        Op::LoadProp {
            object: q_arr,
            name: pop_sym,
        },
    );
    let (_, popped_prod) = emit_v(
        &mut m,
        b_app_main,
        Op::Call {
            callee: pop_fn,
            this: Some(q_arr),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    let refl_sym = m.sym.intern("Reflect");
    let apply_sym = m.sym.intern("apply");
    let call_sym = m.sym.intern("call");
    let bind_sym = m.sym.intern("bind");
    let (_, refl_g) = emit_v(
        &mut m,
        b_app_main,
        Op::TryGetGlobal {
            name: refl_sym,
            default: None,
        },
    );
    let (_, refl_apply) = emit_v(
        &mut m,
        b_app_main,
        Op::LoadProp {
            object: refl_g,
            name: apply_sym,
        },
    );
    let undef_v = const_undef_v(&mut m, b_app_main);
    let (_, empty_args) = mk_plain_arr(&mut m, b_app_main);
    let (_, leaked_from_early) = emit_v(
        &mut m,
        b_app_main,
        Op::Call {
            callee: refl_apply,
            this: Some(refl_g),
            args: vec![popped_prod, undef_v, empty_args],
            kind: CallKind::Dynamic,
        },
    );
    // Calling `leaked_from_early()` directly MUST reopen via late return replay from `early_producer`!
    let (reopened_late_replay_call, _) = emit_v(
        &mut m,
        b_app_main,
        Op::Call {
            callee: leaked_from_early,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    // Torn-off `const c = call_sink.call; c(undefined, leaked_from_early)` (`this: None` on `c(...)`
    // so only `fn_obj` of `LoadProp(call_sink, "call")` identifies the target!).
    let (_, csink_clos) = mk_closure(&mut m, b_app_main, call_sink_fn, 1);
    let (_, torn_off_call_m) = emit_v(
        &mut m,
        b_app_main,
        Op::LoadProp {
            object: csink_clos,
            name: call_sym,
        },
    );
    let _ = emit_v(
        &mut m,
        b_app_main,
        Op::Call {
            callee: torn_off_call_m,
            this: Some(csink_clos),
            args: vec![undef_v, leaked_from_early],
            kind: CallKind::Dynamic,
        },
    );

    // `ns.exportedBox.fn.apply(undefined, [leaked_from_early])`
    let (_, exp_box) = emit_v(
        &mut m,
        b_app_main,
        Op::LoadProp {
            object: ns_lib,
            name: s_box,
        },
    );
    let (_, box_fn) = emit_v(
        &mut m,
        b_app_main,
        Op::LoadProp {
            object: exp_box,
            name: fn_sym,
        },
    );
    let (_, box_fn_apply) = emit_v(
        &mut m,
        b_app_main,
        Op::LoadProp {
            object: box_fn,
            name: apply_sym,
        },
    );
    let (_, arg_arr) = mk_plain_arr(&mut m, b_app_main);
    let zero_v = const_num_v(&mut m, b_app_main, 0.0);
    emit_no_res(
        &mut m,
        b_app_main,
        Op::StorePropIdx {
            object: arg_arr,
            index: zero_v,
            value: leaked_from_early,
        },
    );
    let _ = emit_v(
        &mut m,
        b_app_main,
        Op::Call {
            callee: box_fn_apply,
            this: Some(box_fn),
            args: vec![undef_v, arg_arr],
            kind: CallKind::Dynamic,
        },
    );

    // `bound = bind_sink.bind(undefined, leaked_from_early); StoreGlobal("gBound", bound); g = TryGetGlobal("gBound"); g()`
    let (_, bsink_clos) = mk_closure(&mut m, b_app_main, bind_sink_fn, 1);
    let (_, bind_m) = emit_v(
        &mut m,
        b_app_main,
        Op::LoadProp {
            object: bsink_clos,
            name: bind_sym,
        },
    );
    let (_, bound_fn) = emit_v(
        &mut m,
        b_app_main,
        Op::Call {
            callee: bind_m,
            this: Some(bsink_clos),
            args: vec![undef_v, leaked_from_early],
            kind: CallKind::Dynamic,
        },
    );
    let g_bound_sym = m.sym.intern("gBound");
    emit_no_res(
        &mut m,
        b_app_main,
        Op::StoreGlobal {
            name: g_bound_sym,
            value: bound_fn,
        },
    );
    let (_, loaded_bound) = emit_v(
        &mut m,
        b_app_main,
        Op::TryGetGlobal {
            name: g_bound_sym,
            default: None,
        },
    );
    let _ = emit_v(
        &mut m,
        b_app_main,
        Op::Call {
            callee: loaded_bound,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    // Dynamic global property read `globalThis[dynKey]()` after named `globalThis.leakedCb = leaked_from_early`.
    let (_, gobj) = emit_v(&mut m, b_app_main, Op::LoadGlobalObject);
    let leaked_cb_sym = m.sym.intern("leakedCb");
    emit_no_res(
        &mut m,
        b_app_main,
        Op::StoreProp {
            object: gobj,
            name: leaked_cb_sym,
            value: leaked_from_early,
        },
    );
    let (_, dyn_g_val) = emit_v(
        &mut m,
        b_app_main,
        Op::LoadPropDyn {
            object: gobj,
            key: app_params[3],
        },
    );
    let (reopened_dyn_global_call, _) = emit_v(
        &mut m,
        b_app_main,
        Op::Call {
            callee: dyn_g_val,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    // Clean sibling call that must remain closed.
    let (_, clean_clos) = mk_closure(&mut m, b_app_main, clean_fn, 0);
    let (clean_call_iid, _) = emit_v(
        &mut m,
        b_app_main,
        Op::Call {
            callee: clean_clos,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_app_main, Op::Return { value: None });

    assert!(verify_module(&m).errors.is_empty());

    let links = ModuleLinkTable::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);
    // Verify `early_producer` indeed has ZERO static callers in `base_cg` so late return replay is genuinely tested!
    assert!(
        base_cg.callers_of(early_producer).is_empty(),
        "early_producer must have zero static CallGraph callers to exercise late return replay"
    );

    let mut unsealed = FuncBitSet::new(m.functions.len());
    unsealed.set(unsealed_ctor.index());
    // 1. Differential equivalence under `NoAliasOracle` (pure non-PTA closure discovery):
    let sparse_no_pta =
        assert_sparse_matches_dense(&m, &links, &base_cg, &NoAliasOracle, &unsealed);
    for expected in [
        reopened_late_replay_call,
        reopened_torn_off_call,
        reopened_bind_call,
        reopened_dyn_global_call,
    ] {
        assert!(
            sparse_no_pta.contains(expected.index()),
            "expected non-PTA dynamic/reflective/late-return call {expected:?} to be reopened"
        );
    }
    assert!(!sparse_no_pta.contains(clean_call_iid.index()));

    // 2. Differential equivalence under full Rung-2 PTA `Rung2AliasOracle` (resolving
    //    cross-module heap property `ns.exportedBox.fn` via `site_callables` as well):
    let pta_parts = analyze_with_links_and_roots(&m, &links, &base_cg, &PtaConfig::default(), None)
        .into_parts();
    let r2_oracle = Rung2AliasOracle::new(&m, pta_parts.tables, pta_parts.stats);
    let closed = r2_oracle.closed_dispatch().expect("closed dispatch");
    assert_eq!(closed.status(), ClosedDispatchStatus::Converged);
    let sparse_r2 =
        assert_sparse_matches_dense(&m, &links, &pta_parts.graph, &r2_oracle, &unsealed);
    for expected in [
        reopened_late_replay_call,
        reopened_torn_off_call,
        reopened_apply_call,
        reopened_bind_call,
        reopened_dyn_global_call,
    ] {
        assert!(
            sparse_r2.contains(expected.index()),
            "expected Rung-2 dynamic/reflective/late-return call {expected:?} to be reopened"
        );
    }
    assert!(!sparse_r2.contains(clean_call_iid.index()));
}

// ── Test 3: Cyclic Multi-Function Phi + Lex + ModuleSlot + Shared PTA Site ───

struct SharedSiteTestOracle {
    by_val: BTreeMap<ValueId, AllocSiteSet>,
}

impl ClosedDispatchOracle for SharedSiteTestOracle {
    fn precise_sites_at(&self, _value: ValueId, _at: InstId) -> Option<AllocSiteSet> {
        None
    }

    fn may_sites_at(&self, value: ValueId, _at: InstId) -> Option<AllocSiteSet> {
        self.by_val.get(&value).cloned()
    }

    fn known_sites_ignoring_unknown(&self, value: ValueId, _at: InstId) -> Option<AllocSiteSet> {
        self.by_val.get(&value).cloned()
    }
}

#[test]
fn cyclic_phi_lex_module_slot_and_shared_pta_site_match_dense() {
    let mut m = Module::new();
    let s_ab = m.sym.intern("ab");
    let s_ba = m.sym.intern("ba");
    let req_a = m.sym.intern("./a");
    let req_b = m.sym.intern("./b");

    let c_a = add_record_class(
        &mut m,
        "Lcom.app/a;",
        "com.app/a",
        EsModule {
            imports: vec![ImportDecl::Regular {
                local_name: s_ba,
                import_name: s_ba,
                module_request: req_b,
            }],
            exports: vec![ExportDecl::Local {
                local_name: s_ab,
                export_name: s_ab,
            }],
            module_requests: vec![ModuleRequest {
                specifier: req_b,
                lazy: false,
            }],
        },
    );
    let c_b = add_record_class(
        &mut m,
        "Lcom.app/b;",
        "com.app/b",
        EsModule {
            imports: vec![ImportDecl::Regular {
                local_name: s_ab,
                import_name: s_ab,
                module_request: req_a,
            }],
            exports: vec![ExportDecl::Local {
                local_name: s_ba,
                export_name: s_ba,
            }],
            module_requests: vec![ModuleRequest {
                specifier: req_a,
                lazy: false,
            }],
        },
    );

    let (unsealed_ctor, b_ctor, ctor_params) =
        add_fn_in_class(&mut m, c_a, "Unsealed", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m,
        b_ctor,
        Op::Return {
            value: Some(ctor_params[2]),
        },
    );

    // `f_reader` runs BEFORE `f_writer` in function order! It loads `nested = shared_box_param.inner`
    // and calls `cb = nested.fn; cb()`, AND reads unmapped `GetLexVar(Patch, slot 2)` which is
    // written later in `f_writer`'s mapped `NewLexEnv`!
    let (f_reader, b_reader_entry, reader_params) =
        add_fn_in_class(&mut m, c_b, "f_reader", FunctionKind::Function, 2);
    let b_reader_loop = add_bb(&mut m, f_reader);
    let b_reader_exit = add_bb(&mut m, f_reader);

    let (_, ext_from_a) = emit_v(
        &mut m,
        b_reader_entry,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
    );
    emit_no_res(
        &mut m,
        b_reader_entry,
        Op::Branch {
            dest: b_reader_loop,
        },
    );
    m.blocks[b_reader_loop.index()].preds.push(erek_ir::Edge {
        from: b_reader_entry,
        kind: erek_ir::EdgeKind::Normal,
    });
    m.blocks[b_reader_loop.index()].preds.push(erek_ir::Edge {
        from: b_reader_loop,
        kind: erek_ir::EdgeKind::Normal,
    });

    // Self-referential loop `Phi` cycling `ext_from_a` and `phi_back_mov`.
    let (phi_iid, phi_v) = emit_v(
        &mut m,
        b_reader_loop,
        Op::Phi {
            entries: vec![PhiInput::normal(b_reader_entry, ext_from_a)],
        },
    );
    let (_, phi_back_mov) = emit_v(&mut m, b_reader_loop, Op::Mov { src: phi_v });
    if let Op::Phi { entries } = &mut m.insts[phi_iid.index()].op {
        entries.push(PhiInput::normal(b_reader_loop, phi_back_mov));
    }
    emit_no_res(
        &mut m,
        b_reader_loop,
        Op::StoreModuleVar {
            index: 0,
            value: phi_back_mov,
        },
    );
    emit_no_res(
        &mut m,
        b_reader_loop,
        Op::CondBranch {
            cond: reader_params[4],
            true_dest: b_reader_loop,
            false_dest: b_reader_exit,
        },
    );
    m.blocks[b_reader_exit.index()].preds.push(erek_ir::Edge {
        from: b_reader_loop,
        kind: erek_ir::EdgeKind::Normal,
    });

    // Read from shared PTA container site via `reader_params[3]` (aliased via `SharedSiteTestOracle`
    // to `shared_outer_site` allocated in `c_a::func_main_0`), plus unmapped `GetLexVar(Patch, slot 2)`.
    let inner_sym = m.sym.intern("inner");
    let fn_sym = m.sym.intern("fn");
    let (_, loaded_inner) = emit_v(
        &mut m,
        b_reader_exit,
        Op::LoadProp {
            object: reader_params[3],
            name: inner_sym,
        },
    );
    let (_, loaded_cb) = emit_v(
        &mut m,
        b_reader_exit,
        Op::LoadProp {
            object: loaded_inner,
            name: fn_sym,
        },
    );
    let (reopened_shared_site_call, _) = emit_v(
        &mut m,
        b_reader_exit,
        Op::Call {
            callee: loaded_cb,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (reopened_cycle_phi_call, _) = emit_v(
        &mut m,
        b_reader_exit,
        Op::Call {
            callee: phi_back_mov,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, patch_lex_v) = emit_v(
        &mut m,
        b_reader_exit,
        Op::GetLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 2,
            kind: LexEnvKind::Patch,
        },
    );
    let (reopened_patch_lex_call, _) = emit_v(
        &mut m,
        b_reader_exit,
        Op::Call {
            callee: patch_lex_v,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_reader_exit, Op::Return { value: None });

    let (clean_fn, b_clean, _) =
        add_fn_in_class(&mut m, c_a, "clean_fn", FunctionKind::Function, 0);
    let c0 = const_num_v(&mut m, b_clean, 0.0);
    emit_no_res(&mut m, b_clean, Op::Return { value: Some(c0) });

    // `c_a::func_main_0` (`f_writer`): allocates `shared_outer_site`, stores `inner` into it
    // FIRST, and only AFTERWARDS mutates `inner.fn = u.hook`, stores `u.hook` into cyclic
    // `StoreModuleVar(0)` (after mixing with `LoadModuleVar(External, 0)` from `c_b`), and
    // writes mapped `PutLexVar(slot 2)`.
    let (_, b_a_main, a_params) =
        add_fn_in_class(&mut m, c_a, "func_main_0", FunctionKind::Function, 1);
    let cls_v = mk_class(&mut m, b_a_main, unsealed_ctor, &[]);
    let (_, u_inst) = emit_v(
        &mut m,
        b_a_main,
        Op::Call {
            callee: cls_v,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let (shared_outer_site, shared_outer_v) = mk_plain_obj(&mut m, b_a_main);
    let (_, inner_obj_v) = mk_plain_obj(&mut m, b_a_main);
    // Store `outer.inner = inner` via `a_params[3]` (mapped to `shared_outer_site` by oracle)
    // BEFORE `inner.fn` is tainted!
    emit_no_res(
        &mut m,
        b_a_main,
        Op::StoreProp {
            object: a_params[3],
            name: inner_sym,
            value: inner_obj_v,
        },
    );
    let hook_sym = m.sym.intern("hook");
    let (_, tainted_hook) = emit_v(
        &mut m,
        b_a_main,
        Op::LoadProp {
            object: u_inst,
            name: hook_sym,
        },
    );
    // Mutate `inner_obj_v.fn = tainted_hook` AFTER `outer.inner = inner`!
    emit_no_res(
        &mut m,
        b_a_main,
        Op::StoreProp {
            object: inner_obj_v,
            name: fn_sym,
            value: tainted_hook,
        },
    );

    // Cyclic cross-module slot feedback `c_b -> c_a -> c_b`.
    let (_, back_from_b) = emit_v(
        &mut m,
        b_a_main,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
    );
    let b_a_merge = add_bb(&mut m, FuncId::new(3));
    let b_a_alt = add_bb(&mut m, FuncId::new(3));
    emit_no_res(
        &mut m,
        b_a_main,
        Op::CondBranch {
            cond: shared_outer_v,
            true_dest: b_a_merge,
            false_dest: b_a_alt,
        },
    );
    m.blocks[b_a_alt.index()].preds.push(erek_ir::Edge {
        from: b_a_main,
        kind: erek_ir::EdgeKind::Normal,
    });
    emit_no_res(&mut m, b_a_alt, Op::Branch { dest: b_a_merge });
    m.blocks[b_a_merge.index()].preds.push(erek_ir::Edge {
        from: b_a_main,
        kind: erek_ir::EdgeKind::Normal,
    });
    m.blocks[b_a_merge.index()].preds.push(erek_ir::Edge {
        from: b_a_alt,
        kind: erek_ir::EdgeKind::Normal,
    });
    let (_, merged_cycle_v) = emit_v(
        &mut m,
        b_a_merge,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_a_main, tainted_hook),
                PhiInput::normal(b_a_alt, back_from_b),
            ],
        },
    );
    emit_no_res(
        &mut m,
        b_a_merge,
        Op::StoreModuleVar {
            index: 0,
            value: merged_cycle_v,
        },
    );

    // Mapped lexical write to slot 2 (must wake unmapped `LexEnvKind::Patch` reader in `f_reader`!).
    let _ = emit_v(
        &mut m,
        b_a_merge,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 3,
            kind: LexEnvKind::Plain,
        },
    );
    emit_no_res(
        &mut m,
        b_a_merge,
        Op::PutLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 2,
            value: tainted_hook,
            kind: LexEnvKind::Plain,
        },
    );
    emit_no_res(&mut m, b_a_merge, Op::PopLexEnv);

    let (_, clean_clos) = mk_closure(&mut m, b_a_merge, clean_fn, 0);
    let (clean_call_iid, _) = emit_v(
        &mut m,
        b_a_merge,
        Op::Call {
            callee: clean_clos,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_a_merge, Op::Return { value: None });

    let (_, b_b_main, _) = add_fn_in_class(&mut m, c_b, "func_main_0", FunctionKind::Function, 0);
    let (_, reader_clos) = mk_closure(&mut m, b_b_main, f_reader, 2);
    let undef_v = const_undef_v(&mut m, b_b_main);
    let _ = emit_v(
        &mut m,
        b_b_main,
        Op::Call {
            callee: reader_clos,
            this: None,
            args: vec![undef_v, undef_v],
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_b_main, Op::Return { value: None });

    assert!(verify_module(&m).errors.is_empty());

    let shared_sites = AllocSiteSet::one(shared_outer_site);
    let oracle = SharedSiteTestOracle {
        by_val: BTreeMap::from([
            (reader_params[3], shared_sites.clone()),
            (a_params[3], shared_sites),
        ]),
    };

    let links = ModuleLinkTable::build(&m);
    let cg = CallGraph::build_with_links(&m, &links);
    let mut unsealed = FuncBitSet::new(m.functions.len());
    unsealed.set(unsealed_ctor.index());

    let sparse = assert_sparse_matches_dense(&m, &links, &cg, &oracle, &unsealed);
    assert!(sparse.contains(reopened_shared_site_call.index()));
    assert!(sparse.contains(reopened_cycle_phi_call.index()));
    assert!(sparse.contains(reopened_patch_lex_call.index()));
    assert!(!sparse.contains(clean_call_iid.index()));

    let lex = StaticLexEnvIndex::build(&m, &links);
    let coro = CoroutineIndex::build(&m);
    let closed = ClosedDispatchIndex::try_build(
        &m,
        &links,
        &lex,
        &coro,
        &cg,
        &oracle,
        None,
        false,
        ClosedDispatchBudget::default(),
        None,
    )
    .expect("converged ClosedDispatchIndex");
    assert_eq!(closed.status(), ClosedDispatchStatus::Converged);
}

// ── Test 4: CancelToken Cancellation & Tiny Step-Budget Fallback ─────────────

#[test]
fn cancel_token_and_step_budget_fallback_on_closed_dispatch_and_pta() {
    let mut m = Module::new();
    let cid = add_record_class(
        &mut m,
        "Lcom.app/budget;",
        "com.app/budget",
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );

    let (unsealed_ctor, b_ctor, ctor_params) =
        add_fn_in_class(&mut m, cid, "Unsealed", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m,
        b_ctor,
        Op::Return {
            value: Some(ctor_params[2]),
        },
    );

    let (helper_fn, b_helper, _) =
        add_fn_in_class(&mut m, cid, "helper", FunctionKind::Function, 0);
    let c1 = const_num_v(&mut m, b_helper, 1.0);
    emit_no_res(&mut m, b_helper, Op::Return { value: Some(c1) });

    let (_, b_main, _) = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let cls_v = mk_class(&mut m, b_main, unsealed_ctor, &[]);
    let (_, u_inst) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: cls_v,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_object_define_property(&mut m, b_main, u_inst, "hook");

    let hook_sym = m.sym.intern("hook");
    let (_, mut cur_v) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: u_inst,
            name: hook_sym,
        },
    );
    // Build a 1,500-hop Mov chain so `SolverBudget`'s 1024-step cancellation poll
    // boundary fires mid-way through `ReopenSolver`'s worklist!
    for _ in 0..1500 {
        cur_v = emit_v(&mut m, b_main, Op::Mov { src: cur_v }).1;
    }
    let (_, _tainted_res) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: cur_v,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, helper_clos) = mk_closure(&mut m, b_main, helper_fn, 0);
    let (clean_call_iid, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: helper_clos,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_main, Op::Return { value: None });

    // Count all non-harness `Op::Call` sites in `m`.
    let total_calls = m
        .insts
        .iter()
        .filter(|inst| matches!(inst.op, Op::Call { .. }))
        .count();
    assert_eq!(total_calls, 4);

    assert!(verify_module(&m).errors.is_empty());

    let links = ModuleLinkTable::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);
    let pta_parts = analyze_with_links_and_roots(&m, &links, &base_cg, &PtaConfig::default(), None)
        .into_parts();
    let r2_oracle = Rung2AliasOracle::new(&m, pta_parts.tables, pta_parts.stats);
    let lex = StaticLexEnvIndex::build(&m, &links);
    let coro = CoroutineIndex::build(&m);

    // 1. Pre-cancelled token returns `Err(ExecutionError::Cancelled)` immediately.
    let pre_cancelled = CancelToken::new();
    pre_cancelled.cancel();
    assert_eq!(
        ClosedDispatchIndex::try_build(
            &m,
            &links,
            &lex,
            &coro,
            &pta_parts.graph,
            &r2_oracle,
            None,
            false,
            ClosedDispatchBudget::default(),
            Some(&pre_cancelled),
        ),
        Err(ExecutionError::Cancelled)
    );

    // 2. Mid-solve cancellation across poll boundaries in `ClosedDispatchIndex::try_build`
    //    (including the 1024-step periodic `SolverBudget` poll inside `ReopenSolver`)!
    let mut converged_at_poll = None;
    for ok_polls in 0..32 {
        let tok = CancelToken::cancel_after_ok_polls(ok_polls);
        match ClosedDispatchIndex::try_build(
            &m,
            &links,
            &lex,
            &coro,
            &pta_parts.graph,
            &r2_oracle,
            None,
            false,
            ClosedDispatchBudget::default(),
            Some(&tok),
        ) {
            Err(ExecutionError::Cancelled) => {}
            Ok(idx) => {
                assert_eq!(idx.status(), ClosedDispatchStatus::Converged);
                assert!(!idx.should_reopen_pta_prop_call(clean_call_iid));
                converged_at_poll = Some(ok_polls);
                break;
            }
            Err(other) => panic!("unexpected ExecutionError: {other}"),
        }
    }
    let min_polls = converged_at_poll.expect("try_build must converge within 32 poll checkpoints");
    assert!(
        min_polls >= 4,
        "1500-hop ReopenSolver chain must cross multiple CancelToken poll checkpoints (got {min_polls})"
    );

    // 3. Cancellation during Rung-2 PTA finalization (`ClosedDispatchIndex::try_build_with_reactive_and_static_tables`
    //    inside `PtaSession::try_finish`) propagates `Err(ExecutionError::Cancelled)`!
    let mut pta_converged_poll = None;
    for ok_polls in 0..256 {
        let tok = CancelToken::cancel_after_ok_polls(ok_polls);
        let cfg = PtaConfig {
            cancel: Some(tok),
            ..PtaConfig::default()
        };
        match try_analyze_with_links_and_roots(&m, &links, &base_cg, &cfg, None) {
            Err(ExecutionError::Cancelled) => {}
            Ok(out) => {
                let parts = out.into_value().into_parts();
                let orc = Rung2AliasOracle::new(&m, parts.tables, parts.stats);
                let cd = orc.closed_dispatch().expect("Rung-2 ClosedDispatchIndex");
                assert_eq!(cd.status(), ClosedDispatchStatus::Converged);
                pta_converged_poll = Some(ok_polls);
                break;
            }
            Err(other) => panic!("unexpected PTA ExecutionError: {other}"),
        }
    }
    let pta_total_polls = pta_converged_poll.expect("PTA must converge within 256 poll points");
    // Specifically test `pta_total_polls - 1` (which triggers inside Rung-2's trailing `ClosedDispatchIndex` stage!).
    let last_stage_tok = CancelToken::cancel_after_ok_polls(pta_total_polls - 1);
    let last_stage_cfg = PtaConfig {
        cancel: Some(last_stage_tok),
        ..PtaConfig::default()
    };
    assert!(matches!(
        try_analyze_with_links_and_roots(&m, &links, &base_cg, &last_stage_cfg, None),
        Err(ExecutionError::Cancelled)
    ));

    // 4. Tiny `ClosedDispatchBudget { max_steps: Some(3) }` triggers `BudgetFallback`
    //    and conservatively reopens ALL non-harness `Op::Call` sites (including `clean_call_iid`)!
    let fallback_idx = ClosedDispatchIndex::try_build(
        &m,
        &links,
        &lex,
        &coro,
        &pta_parts.graph,
        &r2_oracle,
        None,
        false,
        ClosedDispatchBudget { max_steps: Some(3) },
        None,
    )
    .expect("uncancelled budget-capped try_build must degrade cleanly");
    assert!(fallback_idx.status().is_budget_fallback());
    assert!(!fallback_idx.status().is_converged());
    assert!(
        fallback_idx
            .status()
            .fallback_steps()
            .is_some_and(|s| s > 3)
    );
    assert_eq!(fallback_idx.reopened_call_count(), total_calls);
    assert!(
        fallback_idx.should_reopen_pta_prop_call(clean_call_iid),
        "BudgetFallback must conservatively reopen clean_call_iid"
    );
}

// ── Test 5: `sealing.rs` 32-Round `must_cls_carriers` Conservative Subset ────

fn build_reverse_class_carrier_chain_module(hops: usize) -> Module {
    let mut m = Module::new();
    let cid = add_record_class(
        &mut m,
        "Lcom.app/cls_chain;",
        "com.app/cls_chain",
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );

    // Emit `hop_0 .. hop_{hops - 1}` BEFORE `func_main_0` in `m.functions` so each
    // outer round of `MAX_MUST_CLS_ROUNDS = 32` can advance `must_cls_carriers` by at
    // most 1 slot backward (`slot[hops - 1] -> slot[hops - 2] -> ... -> slot[0]`).
    let mut hop_fns = Vec::with_capacity(hops);
    for idx in 0..hops {
        let fname = format!("hop_{idx}");
        let (hfid, hbb, _) = add_fn_in_class(&mut m, cid, &fname, FunctionKind::Function, 0);
        let (_, loaded_cls) = emit_v(
            &mut m,
            hbb,
            Op::LoadModuleVar {
                index: idx as u32,
                kind: ModuleVarKind::Local,
            },
        );
        if idx == 0 {
            // `Object.assign(loaded_cls, { tag: 1 })`: safe from PTA-unmodeled hazard
            // ONLY when `loaded_cls` is proven to be in `must_cls_carriers`!
            let obj_sym = m.sym.intern("Object");
            let assign_sym = m.sym.intern("assign");
            let tag_sym = m.sym.intern("tag");
            let (_, obj_g) = emit_v(
                &mut m,
                hbb,
                Op::TryGetGlobal {
                    name: obj_sym,
                    default: None,
                },
            );
            let (_, assign_fn) = emit_v(
                &mut m,
                hbb,
                Op::LoadProp {
                    object: obj_g,
                    name: assign_sym,
                },
            );
            let (_, src_obj) = mk_plain_obj(&mut m, hbb);
            let one_v = const_num_v(&mut m, hbb, 1.0);
            emit_no_res(
                &mut m,
                hbb,
                Op::StoreProp {
                    object: src_obj,
                    name: tag_sym,
                    value: one_v,
                },
            );
            let _ = emit_v(
                &mut m,
                hbb,
                Op::Call {
                    callee: assign_fn,
                    this: Some(obj_g),
                    args: vec![loaded_cls, src_obj],
                    kind: CallKind::Dynamic,
                },
            );
        } else {
            emit_no_res(
                &mut m,
                hbb,
                Op::StoreModuleVar {
                    index: (idx - 1) as u32,
                    value: loaded_cls,
                },
            );
        }
        emit_no_res(&mut m, hbb, Op::Return { value: None });
        hop_fns.push(hfid);
    }

    let (sealed_ctor, b_ctor, ctor_params) =
        add_fn_in_class(&mut m, cid, "SealedCls", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m,
        b_ctor,
        Op::Return {
            value: Some(ctor_params[2]),
        },
    );

    let (_, b_main, _) = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let cls_v = mk_class(&mut m, b_main, sealed_ctor, &[]);
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreModuleVar {
            index: (hops - 1) as u32,
            value: cls_v,
        },
    );
    for &hfid in hop_fns.iter().rev() {
        let (_, hclos) = mk_closure(&mut m, b_main, hfid, 0);
        let _ = emit_v(
            &mut m,
            b_main,
            Op::Call {
                callee: hclos,
                this: None,
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
    }
    emit_no_res(&mut m, b_main, Op::Return { value: None });

    assert!(verify_module(&m).errors.is_empty());
    m
}

#[test]
fn must_cls_carriers_32_round_truncation_is_strictly_conservative() {
    // 10 reverse-ordered hops (<= 32 rounds): `must_cls_carriers` reaches `hop_0`
    // and proves `Object.assign(cls_carrier, src)` targets a user class rather than
    // an open object (`has_pta_unmodeled_hazard() == false`).
    let m_short = build_reverse_class_carrier_chain_module(10);
    let links_short = ModuleLinkTable::build(&m_short);
    let cg_short = CallGraph::build_with_links(&m_short, &links_short);
    let idx_short =
        ClosedDispatchIndex::build_default(&m_short, &links_short, &cg_short, &NoAliasOracle, None);
    assert_eq!(idx_short.status(), ClosedDispatchStatus::Converged);
    assert!(
        !idx_short.has_pta_unmodeled_hazard(),
        "10-hop user-class carrier chain within 32-round cap must prove target is a user class"
    );

    // 38 reverse-ordered hops (> 32 rounds, and > 16 `stabilize_provenance` rounds):
    // early truncation yields a sound grounded subset omitting `hop_0`'s load, degrading
    // strictly in the conservative direction (`is_non_fresh_open_target == true` ->
    // `has_pta_unmodeled_hazard() == true`) and honestly reporting `RoundLimitFallback`.
    let m_deep = build_reverse_class_carrier_chain_module(38);
    let links_deep = ModuleLinkTable::build(&m_deep);
    let cg_deep = CallGraph::build_with_links(&m_deep, &links_deep);
    let idx_deep =
        ClosedDispatchIndex::build_default(&m_deep, &links_deep, &cg_deep, &NoAliasOracle, None);
    assert_eq!(idx_deep.status(), ClosedDispatchStatus::RoundLimitFallback);
    assert!(
        idx_deep.has_pta_unmodeled_hazard(),
        "38-hop user-class carrier chain beyond 32-round cap must degrade conservatively to open hazard"
    );
}

// ── Test 6: High-Fanout Clean Stores & OverApproxAll Calls Under Tiny Budget ─

#[test]
fn high_fanout_clean_stores_and_calls_converge_within_tiny_step_budget() {
    let mut m = Module::new();
    let cid = add_record_class(
        &mut m,
        "Lcom.app/high_fanout;",
        "com.app/high_fanout",
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );

    // 1. Single unsealed constructor instantiated & mutated in 1 isolated function.
    let (unsealed_ctor, b_ctor, ctor_params) =
        add_fn_in_class(&mut m, cid, "Unsealed", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m,
        b_ctor,
        Op::Return {
            value: Some(ctor_params[2]),
        },
    );

    let (isolated_fn, b_iso, _) = add_fn_in_class(
        &mut m,
        cid,
        "isolated_unsealed_user",
        FunctionKind::Function,
        0,
    );
    let cls_v = mk_class(&mut m, b_iso, unsealed_ctor, &[]);
    let (_, u_inst) = emit_v(
        &mut m,
        b_iso,
        Op::Call {
            callee: cls_v,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_object_define_property(&mut m, b_iso, u_inst, "hook");
    let hook_sym = m.sym.intern("hook");
    let (_, tainted_hook) = emit_v(
        &mut m,
        b_iso,
        Op::LoadProp {
            object: u_inst,
            name: hook_sym,
        },
    );
    let (isolated_reopened_call, iso_res) = emit_v(
        &mut m,
        b_iso,
        Op::Call {
            callee: tainted_hook,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(
        &mut m,
        b_iso,
        Op::Return {
            value: Some(iso_res),
        },
    );

    // 2. An `OverApproxAll` (`!STATIC`, unannotated dynamic ABI) sink with `Op::GetUnmappedArgs`.
    let (sink_fn, b_sink, _) =
        add_fn_in_class(&mut m, cid, "overapprox_sink", FunctionKind::Function, 1);
    m.functions[sink_fn.index()].modifiers = Modifiers::PUBLIC;
    assert_eq!(param_binding(&m, sink_fn), ParamBinding::OverApproxAll);
    let (_, unmapped_args) = emit_v(&mut m, b_sink, Op::GetUnmappedArgs);
    let zero_idx = const_num_v(&mut m, b_sink, 0.0);
    let (_, first_unmapped) = emit_v(
        &mut m,
        b_sink,
        Op::LoadPropIdx {
            object: unmapped_args,
            index: zero_idx,
        },
    );
    emit_no_res(
        &mut m,
        b_sink,
        Op::Return {
            value: Some(first_unmapped),
        },
    );

    // 3. 200 clean helper functions, a shared object with 150 clean `StoreProp`s
    //    and 150 clean `LoadProp`s, and 200 clean `Op::Call`s to `overapprox_sink`.
    let mut helpers = Vec::with_capacity(200);
    for idx in 0..200 {
        let fname = format!("clean_helper_{idx}");
        let (hfid, b_h, h_params) = add_fn_in_class(&mut m, cid, &fname, FunctionKind::Function, 1);
        emit_no_res(
            &mut m,
            b_h,
            Op::Return {
                value: Some(h_params[3]),
            },
        );
        helpers.push(hfid);
    }

    let (_, b_main, _) = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let (_, iso_clos) = mk_closure(&mut m, b_main, isolated_fn, 0);
    let (call_iso_iid, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: iso_clos,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    let (_, shared_obj) = mk_plain_obj(&mut m, b_main);
    let mut prop_syms = Vec::with_capacity(150);
    for i in 0..150 {
        let psym = m.sym.intern(&format!("clean_prop_{i}"));
        let num_v = const_num_v(&mut m, b_main, i as f64);
        emit_no_res(
            &mut m,
            b_main,
            Op::StoreProp {
                object: shared_obj,
                name: psym,
                value: num_v,
            },
        );
        prop_syms.push(psym);
    }

    let mut loaded_vals = Vec::with_capacity(150);
    for &psym in &prop_syms {
        let (_, lv) = emit_v(
            &mut m,
            b_main,
            Op::LoadProp {
                object: shared_obj,
                name: psym,
            },
        );
        loaded_vals.push(lv);
    }

    let (_, sink_clos) = mk_closure(&mut m, b_main, sink_fn, 1);
    let mut clean_call_iids = Vec::with_capacity(200);
    for (idx, &hfid) in helpers.iter().enumerate() {
        let arg_v = loaded_vals[idx % loaded_vals.len()];
        let (_, h_clos) = mk_closure(&mut m, b_main, hfid, 1);
        let (h_call_iid, h_res) = emit_v(
            &mut m,
            b_main,
            Op::Call {
                callee: h_clos,
                this: None,
                args: vec![arg_v],
                kind: CallKind::Dynamic,
            },
        );
        let (sink_call_iid, _) = emit_v(
            &mut m,
            b_main,
            Op::Call {
                callee: sink_clos,
                this: None,
                args: vec![h_res],
                kind: CallKind::Dynamic,
            },
        );
        clean_call_iids.push(h_call_iid);
        clean_call_iids.push(sink_call_iid);
    }
    emit_no_res(&mut m, b_main, Op::Return { value: None });

    assert!(verify_module(&m).errors.is_empty());

    let links = ModuleLinkTable::build(&m);
    let cg = CallGraph::build_with_links(&m, &links);
    let lex = StaticLexEnvIndex::build(&m, &links);
    let coro = CoroutineIndex::build(&m);

    let closed = ClosedDispatchIndex::try_build(
        &m,
        &links,
        &lex,
        &coro,
        &cg,
        &NoAliasOracle,
        None,
        false,
        ClosedDispatchBudget {
            max_steps: Some(2_000),
        },
        None,
    )
    .expect("uncancelled try_build must succeed");
    assert_eq!(
        closed.status(),
        ClosedDispatchStatus::Converged,
        "high-fanout clean stores & OverApproxAll calls must converge within 2,000 steps"
    );
    assert!(closed.has_pta_unmodeled_hazard());
    assert!(closed.should_reopen_pta_prop_call(isolated_reopened_call));
    assert!(!closed.should_reopen_pta_prop_call(call_iso_iid));
    for &clean_iid in &clean_call_iids {
        assert!(
            !closed.should_reopen_pta_prop_call(clean_iid),
            "clean call {clean_iid:?} must not be reopened"
        );
    }

    let mut unsealed = FuncBitSet::new(m.functions.len());
    unsealed.set(unsealed_ctor.index());
    let sparse = assert_sparse_matches_dense(&m, &links, &cg, &NoAliasOracle, &unsealed);
    assert!(sparse.contains(isolated_reopened_call.index()));
    assert_eq!(sparse.count_ones(), 1);

    // Direct `ReopenSolver` step check: despite 200 helpers, 150 StoreProps,
    // 150 LoadProps, and 400+ clean Op::Calls, demand-driven seeding touches
    // only the isolated unsealed chain (`<= 16` solver steps total!).
    let uses = ModuleUses::build(&m);
    let mut reopen_budget = SolverBudget::new(Some(16), None);
    let direct_reopened = compute_pta_unmodeled_reopened_calls(
        &m,
        &uses,
        &links,
        &lex,
        &cg,
        &NoAliasOracle,
        None,
        &unsealed,
        &mut reopen_budget,
    )
    .expect("tiny 16-step ReopenSolver budget must succeed");
    assert!(!reopen_budget.is_exhausted());
    assert_eq!(direct_reopened, sparse);

    // Zero-unsealed-source short-circuit: when `unsealed_ctors` marks only a
    // dead/unused constructor with zero instantiations or references, zero
    // steps are charged and an empty bitset is returned immediately.
    let mut m_dead = m.clone();
    let (dead_ctor, b_dead, dead_params) = add_fn_in_class(
        &mut m_dead,
        cid,
        "DeadUnsealed",
        FunctionKind::Constructor,
        0,
    );
    emit_no_res(
        &mut m_dead,
        b_dead,
        Op::Return {
            value: Some(dead_params[2]),
        },
    );
    let links_dead = ModuleLinkTable::build(&m_dead);
    let cg_dead = CallGraph::build_with_links(&m_dead, &links_dead);
    let lex_dead = StaticLexEnvIndex::build(&m_dead, &links_dead);
    let uses_dead = ModuleUses::build(&m_dead);
    let mut only_dead = FuncBitSet::new(m_dead.functions.len());
    only_dead.set(dead_ctor.index());
    let mut zero_step_budget = SolverBudget::new(Some(0), None);
    let dead_reopened = compute_pta_unmodeled_reopened_calls(
        &m_dead,
        &uses_dead,
        &links_dead,
        &lex_dead,
        &cg_dead,
        &NoAliasOracle,
        None,
        &only_dead,
        &mut zero_step_budget,
    )
    .expect("zero-unsealed-source short-circuit must succeed with 0 steps");
    assert_eq!(zero_step_budget.steps_taken(), 0);
    assert_eq!(dead_reopened.count_ones(), 0);

    // 300-closure (`> MAX_TRACKED_CONTAINER_ELEMS = 256`) clean router/registry
    // object (plus an unrelated `Object.assign(...local_arr)` utility): storing
    // 300 clean closures into a shared object/array must NOT populate
    // `container_elems` or fabricate overflow taint (`sparse == dense == empty`),
    // converging within a tiny budget!
    let mut m_reg = Module::new();
    let cid_reg = add_record_class(
        &mut m_reg,
        "Lcom.app/clean_registry_300;",
        "com.app/clean_registry_300",
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );
    let (reg_unsealed_ctor, b_reg_ctor, reg_ctor_params) = add_fn_in_class(
        &mut m_reg,
        cid_reg,
        "Unsealed",
        FunctionKind::Constructor,
        0,
    );
    emit_no_res(
        &mut m_reg,
        b_reg_ctor,
        Op::Return {
            value: Some(reg_ctor_params[2]),
        },
    );
    let mut reg_handlers = Vec::with_capacity(300);
    for idx in 0..300 {
        let fname = format!("handler_{idx}");
        let (hfid, b_h, _) =
            add_fn_in_class(&mut m_reg, cid_reg, &fname, FunctionKind::Function, 0);
        let c = const_num_v(&mut m_reg, b_h, idx as f64);
        emit_no_res(&mut m_reg, b_h, Op::Return { value: Some(c) });
        reg_handlers.push(hfid);
    }

    let (_, b_reg_main, _) = add_fn_in_class(
        &mut m_reg,
        cid_reg,
        "func_main_0",
        FunctionKind::Function,
        0,
    );
    let reg_cls_v = mk_class(&mut m_reg, b_reg_main, reg_unsealed_ctor, &[]);
    let (_, reg_u_inst) = emit_v(
        &mut m_reg,
        b_reg_main,
        Op::Call {
            callee: reg_cls_v,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_object_define_property(&mut m_reg, b_reg_main, reg_u_inst, "unusedHook");

    // Unrelated local `Object.assign(...local_spread)` so `has_any_spread_assign`
    // is `true`, proving the localized cone does not drag `registry_obj` into
    // `container_elems`.
    let obj_sym = m_reg.sym.intern("Object");
    let assign_sym = m_reg.sym.intern("assign");
    let (_, obj_g) = emit_v(
        &mut m_reg,
        b_reg_main,
        Op::TryGetGlobal {
            name: obj_sym,
            default: None,
        },
    );
    let (_, assign_fn) = emit_v(
        &mut m_reg,
        b_reg_main,
        Op::LoadProp {
            object: obj_g,
            name: assign_sym,
        },
    );
    let (_, local_spread_arr) = mk_plain_arr(&mut m_reg, b_reg_main);
    let _ = emit_v(
        &mut m_reg,
        b_reg_main,
        Op::Call {
            callee: assign_fn,
            this: Some(obj_g),
            args: vec![local_spread_arr],
            kind: CallKind::Apply,
        },
    );

    let (_, registry_obj) = mk_plain_obj(&mut m_reg, b_reg_main);
    for (idx, &hfid) in reg_handlers.iter().enumerate() {
        let (_, clos) = mk_closure(&mut m_reg, b_reg_main, hfid, 0);
        let hsym = m_reg.sym.intern(&format!("h_{idx}"));
        emit_no_res(
            &mut m_reg,
            b_reg_main,
            Op::StoreProp {
                object: registry_obj,
                name: hsym,
                value: clos,
            },
        );
    }
    let h0_sym = m_reg.sym.intern("h_0");
    let h299_sym = m_reg.sym.intern("h_299");
    let (_, loaded_h0) = emit_v(
        &mut m_reg,
        b_reg_main,
        Op::LoadProp {
            object: registry_obj,
            name: h0_sym,
        },
    );
    let (call_h0_iid, _) = emit_v(
        &mut m_reg,
        b_reg_main,
        Op::Call {
            callee: loaded_h0,
            this: Some(registry_obj),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, loaded_h299) = emit_v(
        &mut m_reg,
        b_reg_main,
        Op::LoadProp {
            object: registry_obj,
            name: h299_sym,
        },
    );
    let (call_h299_iid, _) = emit_v(
        &mut m_reg,
        b_reg_main,
        Op::Call {
            callee: loaded_h299,
            this: Some(registry_obj),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m_reg, b_reg_main, Op::Return { value: None });
    assert!(verify_module(&m_reg).errors.is_empty());

    let links_reg = ModuleLinkTable::build(&m_reg);
    let cg_reg = CallGraph::build_with_links(&m_reg, &links_reg);
    let lex_reg = StaticLexEnvIndex::build(&m_reg, &links_reg);
    let coro_reg = CoroutineIndex::build(&m_reg);
    let closed_reg = ClosedDispatchIndex::try_build(
        &m_reg,
        &links_reg,
        &lex_reg,
        &coro_reg,
        &cg_reg,
        &NoAliasOracle,
        None,
        false,
        ClosedDispatchBudget {
            max_steps: Some(2_000),
        },
        None,
    )
    .expect("300-closure clean registry try_build must succeed");
    assert_eq!(closed_reg.status(), ClosedDispatchStatus::Converged);
    assert_eq!(closed_reg.reopened_call_count(), 0);
    assert!(!closed_reg.should_reopen_pta_prop_call(call_h0_iid));
    assert!(!closed_reg.should_reopen_pta_prop_call(call_h299_iid));

    let mut reg_unsealed = FuncBitSet::new(m_reg.functions.len());
    reg_unsealed.set(reg_unsealed_ctor.index());
    let sparse_reg =
        assert_sparse_matches_dense(&m_reg, &links_reg, &cg_reg, &NoAliasOracle, &reg_unsealed);
    assert_eq!(sparse_reg.count_ones(), 0);

    let uses_reg = ModuleUses::build(&m_reg);
    let mut reg_reopen_budget = SolverBudget::new(Some(1_000), None);
    let direct_reg = compute_pta_unmodeled_reopened_calls(
        &m_reg,
        &uses_reg,
        &links_reg,
        &lex_reg,
        &cg_reg,
        &NoAliasOracle,
        None,
        &reg_unsealed,
        &mut reg_reopen_budget,
    )
    .expect("300-closure clean registry ReopenSolver must finish under 1,000 steps");
    assert!(!reg_reopen_budget.is_exhausted());
    assert_eq!(direct_reg.count_ones(), 0);

    // (A) 300 clean ESM namespace stores (`> MAX_TRACKED_CONTAINER_ELEMS = 256`)
    // into a barrel object: must NOT insert clean namespaces into `container_elems`
    // or fabricate overflow taint (`0` reopened calls, `sparse == dense == empty`).
    let mut m_ns = Module::new();
    let leaf_exp_sym = m_ns.sym.intern("leafFn");
    let mut ns_imports = Vec::with_capacity(300);
    let mut ns_requests = Vec::with_capacity(300);
    for idx in 0..300 {
        let spec = m_ns.sym.intern(&format!("./ns_leaf_{idx}"));
        let local = m_ns.sym.intern(&format!("ns_local_{idx}"));
        ns_imports.push(ImportDecl::Namespace {
            local_name: local,
            module_request: spec,
        });
        ns_requests.push(ModuleRequest {
            specifier: spec,
            lazy: false,
        });
        let leaf_cid = add_record_class(
            &mut m_ns,
            &format!("Lcom.app/ns_leaf_{idx};"),
            &format!("com.app/ns_leaf_{idx}"),
            EsModule {
                imports: Vec::new(),
                exports: vec![ExportDecl::Local {
                    local_name: leaf_exp_sym,
                    export_name: leaf_exp_sym,
                }],
                module_requests: Vec::new(),
            },
        );
        if idx == 299 {
            let (lfid, b_lf, _) =
                add_fn_in_class(&mut m_ns, leaf_cid, "leaf_fn", FunctionKind::Function, 0);
            let lc = const_num_v(&mut m_ns, b_lf, idx as f64);
            emit_no_res(&mut m_ns, b_lf, Op::Return { value: Some(lc) });
            let (_, b_lmain, _) = add_fn_in_class(
                &mut m_ns,
                leaf_cid,
                "func_main_0",
                FunctionKind::Function,
                0,
            );
            let (_, lclos) = mk_closure(&mut m_ns, b_lmain, lfid, 0);
            emit_no_res(
                &mut m_ns,
                b_lmain,
                Op::StoreModuleVar {
                    index: 0,
                    value: lclos,
                },
            );
            emit_no_res(&mut m_ns, b_lmain, Op::Return { value: None });
        } else {
            let (_, b_lmain, _) = add_fn_in_class(
                &mut m_ns,
                leaf_cid,
                "func_main_0",
                FunctionKind::Function,
                0,
            );
            let lc = const_num_v(&mut m_ns, b_lmain, idx as f64);
            emit_no_res(
                &mut m_ns,
                b_lmain,
                Op::StoreModuleVar {
                    index: 0,
                    value: lc,
                },
            );
            emit_no_res(&mut m_ns, b_lmain, Op::Return { value: None });
        }
    }

    let barrel_cid = add_record_class(
        &mut m_ns,
        "Lcom.app/barrel_300;",
        "com.app/barrel_300",
        EsModule {
            imports: ns_imports,
            exports: Vec::new(),
            module_requests: ns_requests,
        },
    );
    let (ns_unsealed_ctor, b_ns_ctor, ns_ctor_params) = add_fn_in_class(
        &mut m_ns,
        barrel_cid,
        "Unsealed",
        FunctionKind::Constructor,
        0,
    );
    emit_no_res(
        &mut m_ns,
        b_ns_ctor,
        Op::Return {
            value: Some(ns_ctor_params[2]),
        },
    );

    let (_, b_bmain, _) = add_fn_in_class(
        &mut m_ns,
        barrel_cid,
        "func_main_0",
        FunctionKind::Function,
        0,
    );
    let ns_cls_v = mk_class(&mut m_ns, b_bmain, ns_unsealed_ctor, &[]);
    let (_, ns_u_inst) = emit_v(
        &mut m_ns,
        b_bmain,
        Op::Call {
            callee: ns_cls_v,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_object_define_property(&mut m_ns, b_bmain, ns_u_inst, "unusedHook");

    let (_, barrel_obj) = mk_plain_obj(&mut m_ns, b_bmain);
    for idx in 0..300 {
        let (_, ns_v) = emit_v(
            &mut m_ns,
            b_bmain,
            Op::GetModuleNamespace { index: idx as u32 },
        );
        let nsym = m_ns.sym.intern(&format!("ns_{idx}"));
        emit_no_res(
            &mut m_ns,
            b_bmain,
            Op::StoreProp {
                object: barrel_obj,
                name: nsym,
                value: ns_v,
            },
        );
    }
    let ns299_sym = m_ns.sym.intern("ns_299");
    let (_, loaded_ns299) = emit_v(
        &mut m_ns,
        b_bmain,
        Op::LoadProp {
            object: barrel_obj,
            name: ns299_sym,
        },
    );
    let (_, loaded_leaf_fn) = emit_v(
        &mut m_ns,
        b_bmain,
        Op::LoadProp {
            object: loaded_ns299,
            name: leaf_exp_sym,
        },
    );
    let (barrel_leaf_call, _) = emit_v(
        &mut m_ns,
        b_bmain,
        Op::Call {
            callee: loaded_leaf_fn,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m_ns, b_bmain, Op::Return { value: None });
    assert!(verify_module(&m_ns).errors.is_empty());

    let links_ns = ModuleLinkTable::build(&m_ns);
    let cg_ns = CallGraph::build_with_links(&m_ns, &links_ns);
    let lex_ns = StaticLexEnvIndex::build(&m_ns, &links_ns);
    let coro_ns = CoroutineIndex::build(&m_ns);
    let closed_ns = ClosedDispatchIndex::try_build(
        &m_ns,
        &links_ns,
        &lex_ns,
        &coro_ns,
        &cg_ns,
        &NoAliasOracle,
        None,
        false,
        ClosedDispatchBudget {
            max_steps: Some(3_000),
        },
        None,
    )
    .expect("300-ESM-namespace barrel try_build must succeed");
    assert_eq!(closed_ns.status(), ClosedDispatchStatus::Converged);
    assert_eq!(closed_ns.reopened_call_count(), 0);
    assert!(!closed_ns.should_reopen_pta_prop_call(barrel_leaf_call));

    let mut ns_unsealed = FuncBitSet::new(m_ns.functions.len());
    ns_unsealed.set(ns_unsealed_ctor.index());
    let sparse_ns =
        assert_sparse_matches_dense(&m_ns, &links_ns, &cg_ns, &NoAliasOracle, &ns_unsealed);
    assert_eq!(sparse_ns.count_ones(), 0);

    let uses_ns = ModuleUses::build(&m_ns);
    let mut ns_reopen_budget = SolverBudget::new(Some(600), None);
    let direct_ns = compute_pta_unmodeled_reopened_calls(
        &m_ns,
        &uses_ns,
        &links_ns,
        &lex_ns,
        &cg_ns,
        &NoAliasOracle,
        None,
        &ns_unsealed,
        &mut ns_reopen_budget,
    )
    .expect("300-namespace barrel ReopenSolver must finish under 600 steps");
    assert!(!ns_reopen_budget.is_exhausted());
    assert_eq!(direct_ns.count_ones(), 0);

    // (B) 200 callers passing 200 distinct callbacks `cb_0..cb_199` into a shared
    // `dispatch(cb)` function (`cb()` inside `dispatch`, each `cb_i` returning a
    // clean constant): must converge in `O(K)` incremental steps well within a
    // tight `4_000`-step budget (instead of `O(K^2)` = `40,000+` steps)!
    let mut m_cb = Module::new();
    let cb_cid = add_record_class(
        &mut m_cb,
        "Lcom.app/poly_dispatch_200;",
        "com.app/poly_dispatch_200",
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );
    let (cb_unsealed_ctor, b_cb_ctor, cb_ctor_params) =
        add_fn_in_class(&mut m_cb, cb_cid, "Unsealed", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m_cb,
        b_cb_ctor,
        Op::Return {
            value: Some(cb_ctor_params[2]),
        },
    );

    let (dispatch_fn, b_disp, disp_params) =
        add_fn_in_class(&mut m_cb, cb_cid, "dispatch", FunctionKind::Function, 1);
    let (dispatch_inner_call, disp_res) = emit_v(
        &mut m_cb,
        b_disp,
        Op::Call {
            callee: disp_params[3],
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(
        &mut m_cb,
        b_disp,
        Op::Return {
            value: Some(disp_res),
        },
    );

    let mut caller_fns = Vec::with_capacity(200);
    for idx in 0..200 {
        let (cb_fid, b_cb, _) = add_fn_in_class(
            &mut m_cb,
            cb_cid,
            &format!("cb_{idx}"),
            FunctionKind::Function,
            0,
        );
        let c_val = const_num_v(&mut m_cb, b_cb, (idx + 1) as f64);
        emit_no_res(&mut m_cb, b_cb, Op::Return { value: Some(c_val) });

        let (caller_fid, b_caller, _) = add_fn_in_class(
            &mut m_cb,
            cb_cid,
            &format!("caller_{idx}"),
            FunctionKind::Function,
            0,
        );
        let (_, disp_clos) = mk_closure(&mut m_cb, b_caller, dispatch_fn, 1);
        let (_, mut cb_v) = mk_closure(&mut m_cb, b_caller, cb_fid, 0);
        // Stagger arrival across FIFO waves so `dispatch_inner_call` pops repeatedly
        // as `direct_targets` grows monotonically up to 200 targets.
        for _ in 0..(idx % 4) {
            let (_, next_v) = emit_v(&mut m_cb, b_caller, Op::Mov { src: cb_v });
            cb_v = next_v;
        }
        let (_, cr) = emit_v(
            &mut m_cb,
            b_caller,
            Op::Call {
                callee: disp_clos,
                this: None,
                args: vec![cb_v],
                kind: CallKind::Dynamic,
            },
        );
        emit_no_res(&mut m_cb, b_caller, Op::Return { value: Some(cr) });
        caller_fns.push(caller_fid);
    }

    let (_, b_cb_main, _) =
        add_fn_in_class(&mut m_cb, cb_cid, "func_main_0", FunctionKind::Function, 0);
    let cb_cls_v = mk_class(&mut m_cb, b_cb_main, cb_unsealed_ctor, &[]);
    let (_, cb_u_inst) = emit_v(
        &mut m_cb,
        b_cb_main,
        Op::Call {
            callee: cb_cls_v,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_object_define_property(&mut m_cb, b_cb_main, cb_u_inst, "unusedHook");
    for &cfid in &caller_fns {
        let (_, c_clos) = mk_closure(&mut m_cb, b_cb_main, cfid, 0);
        let _ = emit_v(
            &mut m_cb,
            b_cb_main,
            Op::Call {
                callee: c_clos,
                this: None,
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
    }
    emit_no_res(&mut m_cb, b_cb_main, Op::Return { value: None });
    assert!(verify_module(&m_cb).errors.is_empty());

    let links_cb = ModuleLinkTable::build(&m_cb);
    let cg_cb = CallGraph::build_with_links(&m_cb, &links_cb);
    let lex_cb = StaticLexEnvIndex::build(&m_cb, &links_cb);
    let coro_cb = CoroutineIndex::build(&m_cb);
    let closed_cb = ClosedDispatchIndex::try_build(
        &m_cb,
        &links_cb,
        &lex_cb,
        &coro_cb,
        &cg_cb,
        &NoAliasOracle,
        None,
        false,
        ClosedDispatchBudget {
            max_steps: Some(4_000),
        },
        None,
    )
    .expect("200-callback polymorphic dispatch try_build must succeed");
    assert_eq!(closed_cb.status(), ClosedDispatchStatus::Converged);
    assert_eq!(closed_cb.reopened_call_count(), 0);
    assert!(!closed_cb.should_reopen_pta_prop_call(dispatch_inner_call));

    let mut cb_unsealed = FuncBitSet::new(m_cb.functions.len());
    cb_unsealed.set(cb_unsealed_ctor.index());
    let sparse_cb =
        assert_sparse_matches_dense(&m_cb, &links_cb, &cg_cb, &NoAliasOracle, &cb_unsealed);
    assert_eq!(sparse_cb.count_ones(), 0);

    let uses_cb = ModuleUses::build(&m_cb);
    let mut cb_reopen_budget = SolverBudget::new(Some(1_200), None);
    let direct_cb = compute_pta_unmodeled_reopened_calls(
        &m_cb,
        &uses_cb,
        &links_cb,
        &lex_cb,
        &cg_cb,
        &NoAliasOracle,
        None,
        &cb_unsealed,
        &mut cb_reopen_budget,
    )
    .expect(
        "200-callback polymorphic dispatch ReopenSolver must converge in O(K) under 1,200 steps",
    );
    assert!(
        !cb_reopen_budget.is_exhausted(),
        "expected O(K) steps << 1,200 (not O(K^2)), took {}",
        cb_reopen_budget.steps_taken()
    );
    assert_eq!(direct_cb.count_ones(), 0);

    // (C) Genuinely reopened call result `r` (`tv=true, ti=true, tvc=true, tic=true`)
    // coexisting with `fn.apply(...spread)` + `fn.call(...[u])` (`has_any_reflective_spread == true`)
    // and 300 stores + 300 loads of `r`-tainted values across a shared hub object:
    // `(ti && !tv)` filtering + saturation short-circuit must avoid flooding
    // `container_elems`, converging in `< 3,000` steps with exact `sparse == dense` parity!
    let mut m_hub = Module::new();
    let hub_cid = add_record_class(
        &mut m_hub,
        "Lcom.app/tainted_hub_300;",
        "com.app/tainted_hub_300",
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );
    let (hub_unsealed_ctor, b_hub_ctor, hub_ctor_params) = add_fn_in_class(
        &mut m_hub,
        hub_cid,
        "Unsealed",
        FunctionKind::Constructor,
        0,
    );
    emit_no_res(
        &mut m_hub,
        b_hub_ctor,
        Op::Return {
            value: Some(hub_ctor_params[2]),
        },
    );

    let (refl_clean_fn, b_rclean, _) = add_fn_in_class(
        &mut m_hub,
        hub_cid,
        "refl_clean_target",
        FunctionKind::Function,
        0,
    );
    let rc_num = const_num_v(&mut m_hub, b_rclean, 42.0);
    emit_no_res(
        &mut m_hub,
        b_rclean,
        Op::Return {
            value: Some(rc_num),
        },
    );

    let (refl_arg_sink, b_rasink, rasink_params) = add_fn_in_class(
        &mut m_hub,
        hub_cid,
        "refl_arg_sink",
        FunctionKind::Function,
        1,
    );
    let hook_sym = m_hub.sym.intern("hook");
    let (_, arg_hook) = emit_v(
        &mut m_hub,
        b_rasink,
        Op::LoadProp {
            object: rasink_params[3],
            name: hook_sym,
        },
    );
    let (refl_apply_arg_reopened, ras_res) = emit_v(
        &mut m_hub,
        b_rasink,
        Op::Call {
            callee: arg_hook,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(
        &mut m_hub,
        b_rasink,
        Op::Return {
            value: Some(ras_res),
        },
    );

    let (_, b_hub_main, _) = add_fn_in_class(
        &mut m_hub,
        hub_cid,
        "func_main_0",
        FunctionKind::Function,
        0,
    );
    let hub_cls_v = mk_class(&mut m_hub, b_hub_main, hub_unsealed_ctor, &[]);
    let (_, hub_u_inst) = emit_v(
        &mut m_hub,
        b_hub_main,
        Op::Call {
            callee: hub_cls_v,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_object_define_property(&mut m_hub, b_hub_main, hub_u_inst, "hook");
    let (_, root_hook) = emit_v(
        &mut m_hub,
        b_hub_main,
        Op::LoadProp {
            object: hub_u_inst,
            name: hook_sym,
        },
    );
    let (reopened_root_call, r_root) = emit_v(
        &mut m_hub,
        b_hub_main,
        Op::Call {
            callee: root_hook,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    // Elsewhere in module: `fn.apply(...clean_spread)` (`has_any_reflective_spread == true`)
    // AND `refl_arg_sink.apply(undefined, [hub_u_inst])`.
    let apply_sym = m_hub.sym.intern("apply");
    let push_sym = m_hub.sym.intern("push");
    let (_, rclean_clos) = mk_closure(&mut m_hub, b_hub_main, refl_clean_fn, 0);
    let (_, rclean_apply) = emit_v(
        &mut m_hub,
        b_hub_main,
        Op::LoadProp {
            object: rclean_clos,
            name: apply_sym,
        },
    );
    let (_, clean_spread_arr) = mk_plain_arr(&mut m_hub, b_hub_main);
    let _ = emit_v(
        &mut m_hub,
        b_hub_main,
        Op::Call {
            callee: rclean_apply,
            this: Some(rclean_clos),
            args: vec![clean_spread_arr],
            kind: CallKind::Apply,
        },
    );

    let (_, u_spread_arr) = mk_plain_arr(&mut m_hub, b_hub_main);
    let (_, u_push_fn) = emit_v(
        &mut m_hub,
        b_hub_main,
        Op::LoadProp {
            object: u_spread_arr,
            name: push_sym,
        },
    );
    let _ = emit_v(
        &mut m_hub,
        b_hub_main,
        Op::Call {
            callee: u_push_fn,
            this: Some(u_spread_arr),
            args: vec![hub_u_inst],
            kind: CallKind::Dynamic,
        },
    );
    let undef_hub = const_undef_v(&mut m_hub, b_hub_main);
    let (_, rasink_clos) = mk_closure(&mut m_hub, b_hub_main, refl_arg_sink, 1);
    let (_, rasink_apply) = emit_v(
        &mut m_hub,
        b_hub_main,
        Op::LoadProp {
            object: rasink_clos,
            name: apply_sym,
        },
    );
    let _ = emit_v(
        &mut m_hub,
        b_hub_main,
        Op::Call {
            callee: rasink_apply,
            this: Some(rasink_clos),
            args: vec![undef_hub, u_spread_arr],
            kind: CallKind::Dynamic,
        },
    );

    // 300 stores & 300 loads of distinct `r_root`-derived tainted values across `hub_obj`:
    let (_, hub_obj) = mk_plain_obj(&mut m_hub, b_hub_main);
    let mut hub_syms = Vec::with_capacity(300);
    for idx in 0..300 {
        let ssym = m_hub.sym.intern(&format!("tainted_slot_{idx}"));
        let (_, derived_r) = emit_v(
            &mut m_hub,
            b_hub_main,
            Op::LoadProp {
                object: r_root,
                name: ssym,
            },
        );
        emit_no_res(
            &mut m_hub,
            b_hub_main,
            Op::StoreProp {
                object: hub_obj,
                name: ssym,
                value: derived_r,
            },
        );
        hub_syms.push(ssym);
    }
    let mut last_loaded = r_root;
    for &ssym in &hub_syms {
        let (_, lv) = emit_v(
            &mut m_hub,
            b_hub_main,
            Op::LoadProp {
                object: hub_obj,
                name: ssym,
            },
        );
        last_loaded = lv;
    }
    let (hub_downstream_reopened, _) = emit_v(
        &mut m_hub,
        b_hub_main,
        Op::Call {
            callee: last_loaded,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m_hub, b_hub_main, Op::Return { value: None });
    assert!(verify_module(&m_hub).errors.is_empty());

    let links_hub = ModuleLinkTable::build(&m_hub);
    let cg_hub = CallGraph::build_with_links(&m_hub, &links_hub);
    let lex_hub = StaticLexEnvIndex::build(&m_hub, &links_hub);
    let coro_hub = CoroutineIndex::build(&m_hub);
    let closed_hub = ClosedDispatchIndex::try_build(
        &m_hub,
        &links_hub,
        &lex_hub,
        &coro_hub,
        &cg_hub,
        &NoAliasOracle,
        None,
        false,
        ClosedDispatchBudget {
            max_steps: Some(3_000),
        },
        None,
    )
    .expect("300-store/300-load tainted hub + reflective spread try_build must succeed");
    assert_eq!(closed_hub.status(), ClosedDispatchStatus::Converged);
    assert!(closed_hub.should_reopen_pta_prop_call(reopened_root_call));
    assert!(closed_hub.should_reopen_pta_prop_call(hub_downstream_reopened));
    assert!(closed_hub.should_reopen_pta_prop_call(refl_apply_arg_reopened));

    let mut hub_unsealed = FuncBitSet::new(m_hub.functions.len());
    hub_unsealed.set(hub_unsealed_ctor.index());
    let sparse_hub =
        assert_sparse_matches_dense(&m_hub, &links_hub, &cg_hub, &NoAliasOracle, &hub_unsealed);
    assert!(sparse_hub.contains(reopened_root_call.index()));
    assert!(sparse_hub.contains(hub_downstream_reopened.index()));
    assert!(sparse_hub.contains(refl_apply_arg_reopened.index()));

    let uses_hub = ModuleUses::build(&m_hub);
    let mut hub_reopen_budget = SolverBudget::new(Some(1_500), None);
    let direct_hub = compute_pta_unmodeled_reopened_calls(
        &m_hub,
        &uses_hub,
        &links_hub,
        &lex_hub,
        &cg_hub,
        &NoAliasOracle,
        None,
        &hub_unsealed,
        &mut hub_reopen_budget,
    )
    .expect("tainted 300x300 hub ReopenSolver must finish under 1,500 steps");
    assert!(!hub_reopen_budget.is_exhausted());
    assert_eq!(direct_hub, sparse_hub);
}

// ── Test 7: Megamorphic `__decorate` Clique Exact Uncapped Delta Broadcast ──

#[test]
fn megamorphic_decorator_passthrough_clique_converges_linearly_without_false_reopen() {
    let mut m = Module::new();
    let cid = add_record_class(
        &mut m,
        "Lcom.app/decorate_clique;",
        "com.app/decorate_clique",
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );

    let (unsealed_ctor, b_uct, uct_params) =
        add_fn_in_class(&mut m, cid, "Unsealed", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m,
        b_uct,
        Op::Return {
            value: Some(uct_params[2]),
        },
    );

    let (sealed_leaf, b_sleaf, _) =
        add_fn_in_class(&mut m, cid, "sealed_leaf", FunctionKind::Function, 0);
    let leaf_num = const_num_v(&mut m, b_sleaf, 7.0);
    emit_no_res(
        &mut m,
        b_sleaf,
        Op::Return {
            value: Some(leaf_num),
        },
    );

    // Shared passthrough helper: `decorate(dec_arr, target) { let d = dec_arr[0]; return d(target); }`
    let (decorate_fid, b_dec, dec_params) =
        add_fn_in_class(&mut m, cid, "decorate", FunctionKind::Function, 2);
    let idx0_dec = const_num_v(&mut m, b_dec, 0.0);
    let (_, d_loaded) = emit_v(
        &mut m,
        b_dec,
        Op::LoadPropIdx {
            object: dec_params[3],
            index: idx0_dec,
        },
    );
    let (decorate_inner_call, dec_res) = emit_v(
        &mut m,
        b_dec,
        Op::Call {
            callee: d_loaded,
            this: None,
            args: vec![dec_params[4]],
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(
        &mut m,
        b_dec,
        Op::Return {
            value: Some(dec_res),
        },
    );

    // 250 decorator closures `d_0..d_249` returning `target`, plus 250 objects × 3 methods (`750` methods).
    let m0_sym = m.sym.intern("m0");
    let m1_sym = m.sym.intern("m1");
    let m2_sym = m.sym.intern("m2");
    let mut dec_funcs = Vec::with_capacity(250);
    let mut obj_methods = Vec::with_capacity(250);
    let mut clean_call_opt = None;
    let mut clean_this_dyn_call_opt = None;

    for i in 0..250usize {
        let (dfid, b_df, df_params) =
            add_fn_in_class(&mut m, cid, &format!("dec_{i}"), FunctionKind::Function, 1);
        emit_no_res(
            &mut m,
            b_df,
            Op::Return {
                value: Some(df_params[3]),
            },
        );
        dec_funcs.push(dfid);

        let mut triple = [FuncId::new(0); 3];
        for (k, slot) in triple.iter_mut().enumerate() {
            let (mfid, b_mf, mf_params) = add_fn_in_class(
                &mut m,
                cid,
                &format!("cls_{i}_m{k}"),
                FunctionKind::Function,
                0,
            );
            if i == 0 && k == 0 {
                let (_, sl_clos) = mk_closure(&mut m, b_mf, sealed_leaf, 0);
                let (cc_iid, cc_res) = emit_v(
                    &mut m,
                    b_mf,
                    Op::Call {
                        callee: sl_clos,
                        this: None,
                        args: Vec::new(),
                        kind: CallKind::Dynamic,
                    },
                );
                clean_call_opt = Some(cc_iid);
                let (_, sib_fn) = emit_v(
                    &mut m,
                    b_mf,
                    Op::LoadProp {
                        object: mf_params[2],
                        name: m1_sym,
                    },
                );
                let (td_iid, _) = emit_v(
                    &mut m,
                    b_mf,
                    Op::Call {
                        callee: sib_fn,
                        this: Some(mf_params[2]),
                        args: Vec::new(),
                        kind: CallKind::Dynamic,
                    },
                );
                clean_this_dyn_call_opt = Some(td_iid);
                emit_no_res(
                    &mut m,
                    b_mf,
                    Op::Return {
                        value: Some(cc_res),
                    },
                );
            } else {
                let n = const_num_v(&mut m, b_mf, (i * 3 + k) as f64);
                emit_no_res(&mut m, b_mf, Op::Return { value: Some(n) });
            }
            *slot = mfid;
        }
        obj_methods.push(triple);
    }

    let (_, b_main, _) = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let (_, decorate_clos) = mk_closure(&mut m, b_main, decorate_fid, 2);

    for i in 0..250usize {
        let (_, obj_v) = mk_plain_obj(&mut m, b_main);
        for (k, &msym) in [m0_sym, m1_sym, m2_sym].iter().enumerate() {
            let (_, m_clos) = mk_closure(&mut m, b_main, obj_methods[i][k], 0);
            emit_no_res(
                &mut m,
                b_main,
                Op::StoreProp {
                    object: obj_v,
                    name: msym,
                    value: m_clos,
                },
            );
        }
        let (_, dec_arr) = mk_plain_arr(&mut m, b_main);
        let (_, d_clos) = mk_closure(&mut m, b_main, dec_funcs[i], 1);
        let idx0_main = const_num_v(&mut m, b_main, 0.0);
        emit_no_res(
            &mut m,
            b_main,
            Op::StorePropIdx {
                object: dec_arr,
                index: idx0_main,
                value: d_clos,
            },
        );
        let (_, decorated_obj) = emit_v(
            &mut m,
            b_main,
            Op::Call {
                callee: decorate_clos,
                this: None,
                args: vec![dec_arr, obj_v],
                kind: CallKind::Dynamic,
            },
        );
        if i == 0 {
            let (_, m0_fn) = emit_v(
                &mut m,
                b_main,
                Op::LoadProp {
                    object: decorated_obj,
                    name: m0_sym,
                },
            );
            let _ = emit_v(
                &mut m,
                b_main,
                Op::Call {
                    callee: m0_fn,
                    this: Some(decorated_obj),
                    args: Vec::new(),
                    kind: CallKind::Dynamic,
                },
            );
        }
    }

    // Separate genuine unsealed constructor flowing into `leaked_call`.
    let hook_sym = m.sym.intern("hook");
    let u_cls_v = mk_class(&mut m, b_main, unsealed_ctor, &[]);
    let (_, u_inst) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: u_cls_v,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_object_define_property(&mut m, b_main, u_inst, "hook");
    let (_, leaked_fn) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: u_inst,
            name: hook_sym,
        },
    );
    let (leaked_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: leaked_fn,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_main, Op::Return { value: None });
    assert!(verify_module(&m).errors.is_empty());

    let clean_call = clean_call_opt.expect("clean_call emitted");
    let clean_this_dyn_call = clean_this_dyn_call_opt.expect("clean_this_dyn_call emitted");

    let links = ModuleLinkTable::build(&m);
    let cg = CallGraph::build_with_links(&m, &links);
    let lex = StaticLexEnvIndex::build(&m, &links);
    let coro = CoroutineIndex::build(&m);
    let closed = ClosedDispatchIndex::try_build(
        &m,
        &links,
        &lex,
        &coro,
        &cg,
        &NoAliasOracle,
        None,
        false,
        ClosedDispatchBudget {
            max_steps: Some(50_000),
        },
        None,
    )
    .expect("250-site x 750-method decorate clique try_build must succeed");
    assert_eq!(closed.status(), ClosedDispatchStatus::Converged);
    assert!(!closed.is_call_closed(leaked_call));
    assert!(closed.should_reopen_pta_prop_call(leaked_call));
    assert!(closed.is_call_closed(clean_call));
    assert!(!closed.should_reopen_pta_prop_call(clean_call));
    assert!(!closed.should_reopen_pta_prop_call(clean_this_dyn_call));
    assert!(!closed.should_reopen_pta_prop_call(decorate_inner_call));

    let mut unsealed = FuncBitSet::new(m.functions.len());
    unsealed.set(unsealed_ctor.index());
    let reopened = assert_sparse_matches_dense(&m, &links, &cg, &NoAliasOracle, &unsealed);
    assert!(reopened.contains(leaked_call.index()));
    assert!(!reopened.contains(clean_call.index()));
    assert!(!reopened.contains(clean_this_dyn_call.index()));
    assert!(!reopened.contains(decorate_inner_call.index()));

    let uses = ModuleUses::build(&m);
    let mut tight_reopen_budget = SolverBudget::new(Some(5_000), None);
    let direct_reopened = compute_pta_unmodeled_reopened_calls(
        &m,
        &uses,
        &links,
        &lex,
        &cg,
        &NoAliasOracle,
        None,
        &unsealed,
        &mut tight_reopen_budget,
    )
    .expect("250x750 decorate clique ReopenSolver must converge under 5,000 steps");
    assert!(!tight_reopen_budget.is_exhausted());
    assert_eq!(direct_reopened, reopened);

    // Sub-case 2: One decorated site (`i == 5`) passes an unsealed constructor instance
    // directly through shared `decorate(dec_arr, target)` alongside 200 clean sibling
    // objects (`600` sealed methods, `> 128`). Clean sibling methods must NOT have their
    // `this`/formal parameters cross-contaminated by `u_inst`!
    let mut m_mixed = Module::new();
    let mx_cid = add_record_class(
        &mut m_mixed,
        "Lcom.app/mixed_decorate_clique;",
        "com.app/mixed_decorate_clique",
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );
    let (mx_unsealed_ctor, b_mx_uct, mx_uct_params) = add_fn_in_class(
        &mut m_mixed,
        mx_cid,
        "Unsealed",
        FunctionKind::Constructor,
        0,
    );
    emit_no_res(
        &mut m_mixed,
        b_mx_uct,
        Op::Return {
            value: Some(mx_uct_params[2]),
        },
    );
    let (mx_sleaf, b_mx_sleaf, _) = add_fn_in_class(
        &mut m_mixed,
        mx_cid,
        "sealed_leaf",
        FunctionKind::Function,
        0,
    );
    let mx_leaf_n = const_num_v(&mut m_mixed, b_mx_sleaf, 11.0);
    emit_no_res(
        &mut m_mixed,
        b_mx_sleaf,
        Op::Return {
            value: Some(mx_leaf_n),
        },
    );

    let (mx_dec_fid, b_mx_dec, mx_dec_params) =
        add_fn_in_class(&mut m_mixed, mx_cid, "decorate", FunctionKind::Function, 2);
    let mx_idx0 = const_num_v(&mut m_mixed, b_mx_dec, 0.0);
    let (_, mx_d_fn) = emit_v(
        &mut m_mixed,
        b_mx_dec,
        Op::LoadPropIdx {
            object: mx_dec_params[3],
            index: mx_idx0,
        },
    );
    let (mx_dec_inner_call, mx_dec_res) = emit_v(
        &mut m_mixed,
        b_mx_dec,
        Op::Call {
            callee: mx_d_fn,
            this: None,
            args: vec![mx_dec_params[4]],
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(
        &mut m_mixed,
        b_mx_dec,
        Op::Return {
            value: Some(mx_dec_res),
        },
    );

    let mx_m0 = m_mixed.sym.intern("m0");
    let mx_m1 = m_mixed.sym.intern("m1");
    let mx_m2 = m_mixed.sym.intern("m2");
    let mx_hook = m_mixed.sym.intern("hook");
    let mut mx_decs = Vec::with_capacity(200);
    let mut mx_methods = Vec::with_capacity(200);
    let mut sib_clean_call_opt = None;
    let mut sib_this_dyn_call_opt = None;

    for i in 0..200usize {
        let (dfid, b_df, df_p) = add_fn_in_class(
            &mut m_mixed,
            mx_cid,
            &format!("sib_dec_{i}"),
            FunctionKind::Function,
            1,
        );
        emit_no_res(
            &mut m_mixed,
            b_df,
            Op::Return {
                value: Some(df_p[3]),
            },
        );
        mx_decs.push(dfid);

        let mut triple = [FuncId::new(0); 3];
        for (k, slot) in triple.iter_mut().enumerate() {
            let (mfid, b_mf, mf_p) = add_fn_in_class(
                &mut m_mixed,
                mx_cid,
                &format!("sib_cls_{i}_m{k}"),
                FunctionKind::Function,
                0,
            );
            if i == 0 && k == 0 {
                let (_, sl_c) = mk_closure(&mut m_mixed, b_mf, mx_sleaf, 0);
                let (cc_iid, cc_r) = emit_v(
                    &mut m_mixed,
                    b_mf,
                    Op::Call {
                        callee: sl_c,
                        this: None,
                        args: Vec::new(),
                        kind: CallKind::Dynamic,
                    },
                );
                sib_clean_call_opt = Some(cc_iid);
                let (_, sib_m1) = emit_v(
                    &mut m_mixed,
                    b_mf,
                    Op::LoadProp {
                        object: mf_p[2],
                        name: mx_m1,
                    },
                );
                let (td_iid, _) = emit_v(
                    &mut m_mixed,
                    b_mf,
                    Op::Call {
                        callee: sib_m1,
                        this: Some(mf_p[2]),
                        args: Vec::new(),
                        kind: CallKind::Dynamic,
                    },
                );
                sib_this_dyn_call_opt = Some(td_iid);
                emit_no_res(&mut m_mixed, b_mf, Op::Return { value: Some(cc_r) });
            } else {
                let n = const_num_v(&mut m_mixed, b_mf, (i * 3 + k) as f64);
                emit_no_res(&mut m_mixed, b_mf, Op::Return { value: Some(n) });
            }
            *slot = mfid;
        }
        mx_methods.push(triple);
    }

    let (_, b_mx_main, _) = add_fn_in_class(
        &mut m_mixed,
        mx_cid,
        "func_main_0",
        FunctionKind::Function,
        0,
    );
    let (_, mx_dec_clos) = mk_closure(&mut m_mixed, b_mx_main, mx_dec_fid, 2);
    let mx_u_cls = mk_class(&mut m_mixed, b_mx_main, mx_unsealed_ctor, &[]);
    let (_, mx_u_inst) = emit_v(
        &mut m_mixed,
        b_mx_main,
        Op::Call {
            callee: mx_u_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_object_define_property(&mut m_mixed, b_mx_main, mx_u_inst, "hook");

    let mut sib_entry_call_opt = None;
    let mut u_decorated_hook_call_opt = None;
    for i in 0..200usize {
        let (_, dec_arr) = mk_plain_arr(&mut m_mixed, b_mx_main);
        let (_, d_clos) = mk_closure(&mut m_mixed, b_mx_main, mx_decs[i], 1);
        let idx0_m = const_num_v(&mut m_mixed, b_mx_main, 0.0);
        emit_no_res(
            &mut m_mixed,
            b_mx_main,
            Op::StorePropIdx {
                object: dec_arr,
                index: idx0_m,
                value: d_clos,
            },
        );
        if i == 5 {
            let (_, u_dec) = emit_v(
                &mut m_mixed,
                b_mx_main,
                Op::Call {
                    callee: mx_dec_clos,
                    this: None,
                    args: vec![dec_arr, mx_u_inst],
                    kind: CallKind::Dynamic,
                },
            );
            let (_, h_fn) = emit_v(
                &mut m_mixed,
                b_mx_main,
                Op::LoadProp {
                    object: u_dec,
                    name: mx_hook,
                },
            );
            let (uh_iid, _) = emit_v(
                &mut m_mixed,
                b_mx_main,
                Op::Call {
                    callee: h_fn,
                    this: None,
                    args: Vec::new(),
                    kind: CallKind::Dynamic,
                },
            );
            u_decorated_hook_call_opt = Some(uh_iid);
        } else {
            let (_, obj_v) = mk_plain_obj(&mut m_mixed, b_mx_main);
            for (k, &msym) in [mx_m0, mx_m1, mx_m2].iter().enumerate() {
                let (_, m_clos) = mk_closure(&mut m_mixed, b_mx_main, mx_methods[i][k], 0);
                emit_no_res(
                    &mut m_mixed,
                    b_mx_main,
                    Op::StoreProp {
                        object: obj_v,
                        name: msym,
                        value: m_clos,
                    },
                );
            }
            let _ = emit_v(
                &mut m_mixed,
                b_mx_main,
                Op::Call {
                    callee: mx_dec_clos,
                    this: None,
                    args: vec![dec_arr, obj_v],
                    kind: CallKind::Dynamic,
                },
            );
            if i == 0 {
                let (_, m0_fn) = emit_v(
                    &mut m_mixed,
                    b_mx_main,
                    Op::LoadProp {
                        object: obj_v,
                        name: mx_m0,
                    },
                );
                let (ec_iid, _) = emit_v(
                    &mut m_mixed,
                    b_mx_main,
                    Op::Call {
                        callee: m0_fn,
                        this: Some(obj_v),
                        args: Vec::new(),
                        kind: CallKind::Dynamic,
                    },
                );
                sib_entry_call_opt = Some(ec_iid);
            }
        }
    }
    emit_no_res(&mut m_mixed, b_mx_main, Op::Return { value: None });
    assert!(verify_module(&m_mixed).errors.is_empty());

    let sib_clean_call = sib_clean_call_opt.expect("sib_clean_call");
    let sib_this_dyn_call = sib_this_dyn_call_opt.expect("sib_this_dyn_call");
    let sib_entry_call = sib_entry_call_opt.expect("sib_entry_call");
    let u_decorated_hook_call = u_decorated_hook_call_opt.expect("u_decorated_hook_call");

    let mx_links = ModuleLinkTable::build(&m_mixed);
    let mx_cg = CallGraph::build_with_links(&m_mixed, &mx_links);
    let mx_lex = StaticLexEnvIndex::build(&m_mixed, &mx_links);
    let mx_coro = CoroutineIndex::build(&m_mixed);
    let mx_closed = ClosedDispatchIndex::try_build(
        &m_mixed,
        &mx_links,
        &mx_lex,
        &mx_coro,
        &mx_cg,
        &NoAliasOracle,
        None,
        false,
        ClosedDispatchBudget {
            max_steps: Some(50_000),
        },
        None,
    )
    .expect("mixed 200-site decorate clique try_build must succeed");
    assert_eq!(mx_closed.status(), ClosedDispatchStatus::Converged);
    assert!(!mx_closed.is_call_closed(u_decorated_hook_call));
    assert!(mx_closed.should_reopen_pta_prop_call(u_decorated_hook_call));
    assert!(mx_closed.is_call_closed(sib_clean_call));
    assert!(!mx_closed.should_reopen_pta_prop_call(sib_clean_call));
    assert!(!mx_closed.should_reopen_pta_prop_call(sib_this_dyn_call));
    assert!(!mx_closed.should_reopen_pta_prop_call(sib_entry_call));
    assert!(!mx_closed.should_reopen_pta_prop_call(mx_dec_inner_call));

    let mut mx_unsealed = FuncBitSet::new(m_mixed.functions.len());
    mx_unsealed.set(mx_unsealed_ctor.index());
    let mx_reopened =
        assert_sparse_matches_dense(&m_mixed, &mx_links, &mx_cg, &NoAliasOracle, &mx_unsealed);
    assert!(mx_reopened.contains(u_decorated_hook_call.index()));
    assert!(!mx_reopened.contains(sib_clean_call.index()));
    assert!(!mx_reopened.contains(sib_this_dyn_call.index()));
    assert!(!mx_reopened.contains(sib_entry_call.index()));
    assert!(!mx_reopened.contains(mx_dec_inner_call.index()));

    // Sub-case 3: Soundness check when taint enters a 140-handler dispatch hub:
    // handler #139 invokes `arg.hook()` and returns `arg`, and caller #0 invokes `res.hook()`.
    let mut m_tainted_hub = Module::new();
    let th_cid = add_record_class(
        &mut m_tainted_hub,
        "Lcom.app/tainted_overflow_hub;",
        "com.app/tainted_overflow_hub",
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );
    let (th_unsealed_ctor, b_th_uct, th_uct_params) = add_fn_in_class(
        &mut m_tainted_hub,
        th_cid,
        "UnsealedHub",
        FunctionKind::Constructor,
        0,
    );
    emit_no_res(
        &mut m_tainted_hub,
        b_th_uct,
        Op::Return {
            value: Some(th_uct_params[2]),
        },
    );
    let th_hook_sym = m_tainted_hub.sym.intern("hook");
    let (th_disp, b_th_disp, th_disp_params) = add_fn_in_class(
        &mut m_tainted_hub,
        th_cid,
        "dispatch_hub",
        FunctionKind::Function,
        2,
    );
    let th_idx0 = const_num_v(&mut m_tainted_hub, b_th_disp, 0.0);
    let (_, th_fn) = emit_v(
        &mut m_tainted_hub,
        b_th_disp,
        Op::LoadPropIdx {
            object: th_disp_params[3],
            index: th_idx0,
        },
    );
    let (_, th_res) = emit_v(
        &mut m_tainted_hub,
        b_th_disp,
        Op::Call {
            callee: th_fn,
            this: None,
            args: vec![th_disp_params[4]],
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(
        &mut m_tainted_hub,
        b_th_disp,
        Op::Return {
            value: Some(th_res),
        },
    );

    let mut th_handlers = Vec::with_capacity(140);
    let mut handler_139_call = None;
    for i in 0..140usize {
        let (hfid, b_hf, hf_params) = add_fn_in_class(
            &mut m_tainted_hub,
            th_cid,
            &format!("hub_h_{i}"),
            FunctionKind::Function,
            1,
        );
        if i == 139 {
            let (_, h_hook) = emit_v(
                &mut m_tainted_hub,
                b_hf,
                Op::LoadProp {
                    object: hf_params[3],
                    name: th_hook_sym,
                },
            );
            let (hc_iid, _) = emit_v(
                &mut m_tainted_hub,
                b_hf,
                Op::Call {
                    callee: h_hook,
                    this: None,
                    args: Vec::new(),
                    kind: CallKind::Dynamic,
                },
            );
            handler_139_call = Some(hc_iid);
        }
        emit_no_res(
            &mut m_tainted_hub,
            b_hf,
            Op::Return {
                value: Some(hf_params[3]),
            },
        );
        th_handlers.push(hfid);
    }

    let (_, b_th_main, _) = add_fn_in_class(
        &mut m_tainted_hub,
        th_cid,
        "func_main_0",
        FunctionKind::Function,
        0,
    );
    let (_, th_disp_clos) = mk_closure(&mut m_tainted_hub, b_th_main, th_disp, 2);
    let th_u_cls = mk_class(&mut m_tainted_hub, b_th_main, th_unsealed_ctor, &[]);
    let (_, th_u_inst) = emit_v(
        &mut m_tainted_hub,
        b_th_main,
        Op::Call {
            callee: th_u_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_object_define_property(&mut m_tainted_hub, b_th_main, th_u_inst, "hook");
    let mut caller0_ret_call = None;
    for (i, &hfid) in th_handlers.iter().enumerate() {
        let (_, arr) = mk_plain_arr(&mut m_tainted_hub, b_th_main);
        let (_, h_clos) = mk_closure(&mut m_tainted_hub, b_th_main, hfid, 1);
        let idx0_m = const_num_v(&mut m_tainted_hub, b_th_main, 0.0);
        emit_no_res(
            &mut m_tainted_hub,
            b_th_main,
            Op::StorePropIdx {
                object: arr,
                index: idx0_m,
                value: h_clos,
            },
        );
        let arg_v = if i == 5 {
            th_u_inst
        } else {
            mk_plain_obj(&mut m_tainted_hub, b_th_main).1
        };
        let (_, call_ret) = emit_v(
            &mut m_tainted_hub,
            b_th_main,
            Op::Call {
                callee: th_disp_clos,
                this: None,
                args: vec![arr, arg_v],
                kind: CallKind::Dynamic,
            },
        );
        if i == 0 {
            let (_, ret_hook) = emit_v(
                &mut m_tainted_hub,
                b_th_main,
                Op::LoadProp {
                    object: call_ret,
                    name: th_hook_sym,
                },
            );
            let (rc_iid, _) = emit_v(
                &mut m_tainted_hub,
                b_th_main,
                Op::Call {
                    callee: ret_hook,
                    this: None,
                    args: Vec::new(),
                    kind: CallKind::Dynamic,
                },
            );
            caller0_ret_call = Some(rc_iid);
        }
    }
    emit_no_res(&mut m_tainted_hub, b_th_main, Op::Return { value: None });
    assert!(verify_module(&m_tainted_hub).errors.is_empty());

    let links_th = ModuleLinkTable::build(&m_tainted_hub);
    let cg_th = CallGraph::build_with_links(&m_tainted_hub, &links_th);
    let mut th_unsealed = FuncBitSet::new(m_tainted_hub.functions.len());
    th_unsealed.set(th_unsealed_ctor.index());
    let th_reopened = assert_sparse_matches_dense(
        &m_tainted_hub,
        &links_th,
        &cg_th,
        &NoAliasOracle,
        &th_unsealed,
    );
    assert!(th_reopened.contains(handler_139_call.expect("handler 139 call").index()));
    assert!(th_reopened.contains(caller0_ret_call.expect("caller 0 ret call").index()));
}

#[test]
fn rung2_multi_site_word_acc_and_incremental_arg_delta_match_dense() {
    let mut m = Module::new();
    let cid = add_record_class(
        &mut m,
        "Lcom.app/word_acc_delta;",
        "com.app/word_acc_delta",
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );

    let (unsealed_ctor, b_ctor, ctor_params) =
        add_fn_in_class(&mut m, cid, "Unsealed", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m,
        b_ctor,
        Op::Return {
            value: Some(ctor_params[2]),
        },
    );

    let fn_sym = m.sym.intern("cb");
    let hook_sym = m.sym.intern("hook");

    // 10 distinct callback functions (`> 4` so `site_callables` spills past inline `[u32; 4]`),
    // where callback #9 invokes `payload.hook()` (reopened once tainted `payload` arrives).
    let mut callbacks = Vec::new();
    let mut target_reopen_call = None;
    for i in 0..10usize {
        let (cb_f, b_cb, cb_p) =
            add_fn_in_class(&mut m, cid, &format!("cb_{i}"), FunctionKind::Function, 2);
        if i == 9 {
            let (_, hook_v) = emit_v(
                &mut m,
                b_cb,
                Op::LoadProp {
                    object: cb_p[4],
                    name: hook_sym,
                },
            );
            let (call_iid, _) = emit_v(
                &mut m,
                b_cb,
                Op::Call {
                    callee: hook_v,
                    this: Some(cb_p[2]),
                    args: Vec::new(),
                    kind: CallKind::Dynamic,
                },
            );
            target_reopen_call = Some(call_iid);
        }
        emit_no_res(&mut m, b_cb, Op::Return { value: None });
        callbacks.push(cb_f);
    }

    // Two existing callees (`sink_a` with formal + rest, `sink_b` with 1 formal so arg1 is excess)
    // plus a late-discovered `sink_late` arriving via a 3-hop Mov chain!
    let (sink_a, b_sa, sa_p) = add_fn_in_class(&mut m, cid, "sink_a", FunctionKind::Function, 2);
    let (_, rest_arr) = emit_v(&mut m, b_sa, Op::CopyRestArgs { start_index: 1 });
    let idx0 = const_num_v(&mut m, b_sa, 0.0);
    let (_, unpacked_p) = emit_v(
        &mut m,
        b_sa,
        Op::LoadPropIdx {
            object: rest_arr,
            index: idx0,
        },
    );
    let (_, loaded_cb) = emit_v(
        &mut m,
        b_sa,
        Op::LoadProp {
            object: sa_p[3],
            name: fn_sym,
        },
    );
    let _ = emit_v(
        &mut m,
        b_sa,
        Op::Call {
            callee: loaded_cb,
            this: Some(sa_p[2]),
            args: vec![sa_p[3], unpacked_p],
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_sa, Op::Return { value: None });

    let (sink_b, b_sb, _) = add_fn_in_class(&mut m, cid, "sink_b", FunctionKind::Function, 1);
    emit_no_res(&mut m, b_sb, Op::Return { value: None });

    let (sink_late, b_sl, sl_p) =
        add_fn_in_class(&mut m, cid, "sink_late", FunctionKind::Function, 2);
    let (_, sl_cb) = emit_v(
        &mut m,
        b_sl,
        Op::LoadProp {
            object: sl_p[3],
            name: fn_sym,
        },
    );
    let (late_inner_call, _) = emit_v(
        &mut m,
        b_sl,
        Op::Call {
            callee: sl_cb,
            this: Some(sl_p[2]),
            args: vec![sl_p[3], sl_p[4]],
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_sl, Op::Return { value: None });

    // `hub(callee_box, multi_site_container, delayed_tainted_arg)` has `multi_site_container`
    // pointing to `12` (`> 2`) PTA `AllocObject` sites (some empty, some with 1 callable,
    // some with 6+ spilled callables -> exercising `WordAcc` 0/1/>=2 paths).
    let (hub, b_hub, hub_p) = add_fn_in_class(&mut m, cid, "hub", FunctionKind::Function, 3);
    let (_, dyn_callee) = emit_v(
        &mut m,
        b_hub,
        Op::LoadProp {
            object: hub_p[3],
            name: fn_sym,
        },
    );
    let _ = emit_v(
        &mut m,
        b_hub,
        Op::Call {
            callee: dyn_callee,
            this: Some(hub_p[2]),
            args: vec![hub_p[4], hub_p[5]],
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_hub, Op::Return { value: None });

    let (_, b_main, _) = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let unsealed_cls = mk_class(&mut m, b_main, unsealed_ctor, &[]);
    let (_, u_inst) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: unsealed_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_object_define_property(&mut m, b_main, u_inst, "hook");
    // Delay taint through Mov chain so `hub`'s call wakes across multiple incremental rounds.
    let (_, t1) = emit_v(&mut m, b_main, Op::Mov { src: u_inst });
    let (_, t2) = emit_v(&mut m, b_main, Op::Mov { src: t1 });
    let (_, t3) = emit_v(&mut m, b_main, Op::Mov { src: t2 });

    let (_, callee_box) = mk_plain_obj(&mut m, b_main);
    let (_, sa_clos) = mk_closure(&mut m, b_main, sink_a, 2);
    let (_, sb_clos) = mk_closure(&mut m, b_main, sink_b, 1);
    let (_, sl_clos0) = mk_closure(&mut m, b_main, sink_late, 2);
    let (_, sl_clos1) = emit_v(&mut m, b_main, Op::Mov { src: sl_clos0 });
    for c in [sa_clos, sb_clos, sl_clos1] {
        emit_no_res(
            &mut m,
            b_main,
            Op::StoreProp {
                object: callee_box,
                name: fn_sym,
                value: c,
            },
        );
    }

    let (_, hub_clos) = mk_closure(&mut m, b_main, hub, 3);
    let (_, clean_obj) = mk_plain_obj(&mut m, b_main);
    for site_idx in 0..12usize {
        let (_, cont) = mk_plain_obj(&mut m, b_main);
        if site_idx == 2 {
            let (_, cb0) = mk_closure(&mut m, b_main, callbacks[0], 2);
            emit_no_res(
                &mut m,
                b_main,
                Op::StoreProp {
                    object: cont,
                    name: fn_sym,
                    value: cb0,
                },
            );
        } else if site_idx >= 6 {
            for &cbf in &callbacks[(site_idx - 6)..] {
                let (_, cbc) = mk_closure(&mut m, b_main, cbf, 2);
                emit_no_res(
                    &mut m,
                    b_main,
                    Op::StoreProp {
                        object: cont,
                        name: fn_sym,
                        value: cbc,
                    },
                );
            }
        }
        let arg2 = if site_idx == 11 { t3 } else { clean_obj };
        let _ = emit_v(
            &mut m,
            b_main,
            Op::Call {
                callee: hub_clos,
                this: Some(cont),
                args: vec![callee_box, cont, arg2],
                kind: CallKind::Dynamic,
            },
        );
    }
    emit_no_res(&mut m, b_main, Op::Return { value: None });
    assert!(verify_module(&m).errors.is_empty());

    let links = ModuleLinkTable::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);
    let pta_parts = analyze_with_links_and_roots(&m, &links, &base_cg, &PtaConfig::default(), None)
        .into_parts();
    let oracle = Rung2AliasOracle::new(&m, pta_parts.tables, pta_parts.stats);
    let mut unsealed = FuncBitSet::new(m.functions.len());
    unsealed.set(unsealed_ctor.index());

    let reopened = assert_sparse_matches_dense(&m, &links, &pta_parts.graph, &oracle, &unsealed);
    assert!(reopened.contains(target_reopen_call.expect("cb_9 hook call").index()));
    assert!(!reopened.contains(late_inner_call.index()));
}

#[test]
fn delayed_ti_to_tv_upgrade_replays_reflective_and_super_forward_calls() {
    let mut m = Module::new();
    let cid = add_record_class(
        &mut m,
        "Lcom.app/delayed_ti_to_tv;",
        "com.app/delayed_ti_to_tv",
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );

    let (unsealed_ctor, b_uct, uct_params) =
        add_fn_in_class(&mut m, cid, "Unsealed", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m,
        b_uct,
        Op::Return {
            value: Some(uct_params[2]),
        },
    );

    let (noop_fn, b_noop, _) = add_fn_in_class(&mut m, cid, "noop", FunctionKind::Function, 0);
    let c0 = const_num_v(&mut m, b_noop, 0.0);
    emit_no_res(&mut m, b_noop, Op::Return { value: Some(c0) });

    // `call_sink(x)` calls `x()` directly (`tv` required; `ti` alone does NOT reopen `x()`!).
    let (call_sink, b_cs, cs_p) =
        add_fn_in_class(&mut m, cid, "call_sink", FunctionKind::Function, 1);
    let (call_sink_invoke, cs_r) = emit_v(
        &mut m,
        b_cs,
        Op::Call {
            callee: cs_p[3],
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_cs, Op::Return { value: Some(cs_r) });

    // `apply_sink(x)` invoked via `fn.apply(undefined, arr)`.
    let (apply_sink, b_as, as_p) =
        add_fn_in_class(&mut m, cid, "apply_sink", FunctionKind::Function, 1);
    let (apply_sink_invoke, as_r) = emit_v(
        &mut m,
        b_as,
        Op::Call {
            callee: as_p[3],
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_as, Op::Return { value: Some(as_r) });

    // `refl_sink(x)` invoked via `Reflect.apply(refl_sink, undefined, arr)`.
    let (refl_sink, b_rs, rs_p) =
        add_fn_in_class(&mut m, cid, "refl_sink", FunctionKind::Function, 1);
    let (refl_sink_invoke, rs_r) = emit_v(
        &mut m,
        b_rs,
        Op::Call {
            callee: rs_p[3],
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_rs, Op::Return { value: Some(rs_r) });

    // `BaseCtor(x, y)` invoked via `SuperForwardAllArgs` from `ChildCtor(x)`:
    // `x` is a formal parameter of `ChildCtor`, `y` is an excess argument forwarded via `func_excess_taint`.
    let (base_ctor, b_base, base_p) =
        add_fn_in_class(&mut m, cid, "BaseCtor", FunctionKind::Constructor, 2);
    let (base_formal_invoke, _) = emit_v(
        &mut m,
        b_base,
        Op::Call {
            callee: base_p[3],
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (base_excess_invoke, _) = emit_v(
        &mut m,
        b_base,
        Op::Call {
            callee: base_p[4],
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(
        &mut m,
        b_base,
        Op::Return {
            value: Some(base_p[2]),
        },
    );

    let (child_ctor, b_child, child_p) =
        add_fn_in_class(&mut m, cid, "ChildCtor", FunctionKind::Constructor, 1);
    let (_, base_ref_in_child) = mk_closure(&mut m, b_child, base_ctor, 2);
    let (_, super_this) = emit_v(
        &mut m,
        b_child,
        Op::Call {
            callee: base_ref_in_child,
            this: None,
            args: vec![child_p[2]],
            kind: CallKind::SuperForwardAllArgs,
        },
    );
    emit_no_res(
        &mut m,
        b_child,
        Op::Return {
            value: Some(super_this),
        },
    );

    let (_, b_main_entry, main_p) =
        add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function, 1);
    let main_fid = FuncId::new((m.functions.len() - 1) as u32);
    let b_left = add_bb(&mut m, main_fid);
    let b_right = add_bb(&mut m, main_fid);
    let b_join = add_bb(&mut m, main_fid);

    // Enable `has_any_reflective_spread` via a clean `noop.apply(...empty_arr)` so
    // `elem_worth_tracking` (`(ti && !tv)`) is active during the solve!
    let apply_sym = m.sym.intern("apply");
    let call_sym = m.sym.intern("call");
    let refl_sym = m.sym.intern("Reflect");
    let hook_sym = m.sym.intern("hook");
    let (_, noop_clos) = mk_closure(&mut m, b_main_entry, noop_fn, 0);
    let (_, noop_apply) = emit_v(
        &mut m,
        b_main_entry,
        Op::LoadProp {
            object: noop_clos,
            name: apply_sym,
        },
    );
    let (_, empty_spread) = mk_plain_arr(&mut m, b_main_entry);
    let (clean_noop_call, _) = emit_v(
        &mut m,
        b_main_entry,
        Op::Call {
            callee: noop_apply,
            this: Some(noop_clos),
            args: vec![empty_spread],
            kind: CallKind::Apply,
        },
    );

    let u_cls = mk_class(&mut m, b_main_entry, unsealed_ctor, &[]);
    let (_, u_inst) = emit_v(
        &mut m,
        b_main_entry,
        Op::Call {
            callee: u_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_object_define_property(&mut m, b_main_entry, u_inst, "hook");

    emit_no_res(
        &mut m,
        b_main_entry,
        Op::CondBranch {
            cond: main_p[3],
            true_dest: b_left,
            false_dest: b_right,
        },
    );
    m.blocks[b_left.index()].preds.push(erek_ir::Edge {
        from: b_main_entry,
        kind: erek_ir::EdgeKind::Normal,
    });
    m.blocks[b_right.index()].preds.push(erek_ir::Edge {
        from: b_main_entry,
        kind: erek_ir::EdgeKind::Normal,
    });

    // Fast branch `b_left` delivers `ti = true, tv = false` immediately on wave 1.
    let (_, fast_ti) = emit_v(&mut m, b_left, Op::Mov { src: u_inst });
    emit_no_res(&mut m, b_left, Op::Branch { dest: b_join });

    // Slow branch `b_right` delivers `tv = true` (`u_inst.hook`) across 6 FIFO `Mov` hops
    // so `arg_phi` transitions from `(ti=true, tv=false)` -> `(ti=true, tv=true)` AFTER
    // the reflective and `SuperForwardAllArgs` calls have already evaluated wave 1!
    let (_, raw_tv) = emit_v(
        &mut m,
        b_right,
        Op::LoadProp {
            object: u_inst,
            name: hook_sym,
        },
    );
    let mut delayed_tv = raw_tv;
    for _ in 0..6 {
        delayed_tv = emit_v(&mut m, b_right, Op::Mov { src: delayed_tv }).1;
    }
    emit_no_res(&mut m, b_right, Op::Branch { dest: b_join });

    m.blocks[b_join.index()].preds.push(erek_ir::Edge {
        from: b_left,
        kind: erek_ir::EdgeKind::Normal,
    });
    m.blocks[b_join.index()].preds.push(erek_ir::Edge {
        from: b_right,
        kind: erek_ir::EdgeKind::Normal,
    });
    let (_, arg_phi) = emit_v(
        &mut m,
        b_join,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_left, fast_ti),
                PhiInput::normal(b_right, delayed_tv),
            ],
        },
    );

    let undef_v = const_undef_v(&mut m, b_join);

    // 1. `call_sink.call(undefined, arg_phi)`
    let (_, cs_clos) = mk_closure(&mut m, b_join, call_sink, 1);
    let (_, cs_call_m) = emit_v(
        &mut m,
        b_join,
        Op::LoadProp {
            object: cs_clos,
            name: call_sym,
        },
    );
    let _ = emit_v(
        &mut m,
        b_join,
        Op::Call {
            callee: cs_call_m,
            this: Some(cs_clos),
            args: vec![undef_v, arg_phi],
            kind: CallKind::Dynamic,
        },
    );

    // 2. `apply_sink.apply(undefined, args_arr)` & `Reflect.apply(refl_sink, undefined, args_arr)`
    let (_, args_arr) = mk_plain_arr(&mut m, b_join);
    let idx0 = const_num_v(&mut m, b_join, 0.0);
    emit_no_res(
        &mut m,
        b_join,
        Op::StorePropIdx {
            object: args_arr,
            index: idx0,
            value: arg_phi,
        },
    );
    let (_, as_clos) = mk_closure(&mut m, b_join, apply_sink, 1);
    let (_, as_apply_m) = emit_v(
        &mut m,
        b_join,
        Op::LoadProp {
            object: as_clos,
            name: apply_sym,
        },
    );
    let _ = emit_v(
        &mut m,
        b_join,
        Op::Call {
            callee: as_apply_m,
            this: Some(as_clos),
            args: vec![undef_v, args_arr],
            kind: CallKind::Dynamic,
        },
    );

    let (_, refl_g) = emit_v(
        &mut m,
        b_join,
        Op::TryGetGlobal {
            name: refl_sym,
            default: None,
        },
    );
    let (_, refl_apply_m) = emit_v(
        &mut m,
        b_join,
        Op::LoadProp {
            object: refl_g,
            name: apply_sym,
        },
    );
    let (_, rs_clos) = mk_closure(&mut m, b_join, refl_sink, 1);
    let _ = emit_v(
        &mut m,
        b_join,
        Op::Call {
            callee: refl_apply_m,
            this: Some(refl_g),
            args: vec![rs_clos, undef_v, args_arr],
            kind: CallKind::Dynamic,
        },
    );

    // 3. `new ChildCtor(arg_phi, arg_phi)` -> `SuperForwardAllArgs` -> `BaseCtor(x, y)`
    let child_cls = mk_class(&mut m, b_join, child_ctor, &[]);
    let _ = emit_v(
        &mut m,
        b_join,
        Op::Call {
            callee: child_cls,
            this: None,
            args: vec![arg_phi, arg_phi],
            kind: CallKind::New,
        },
    );
    emit_no_res(&mut m, b_join, Op::Return { value: None });

    assert!(verify_module(&m).errors.is_empty());

    let links = ModuleLinkTable::build(&m);
    let cg = CallGraph::build_with_links(&m, &links);
    let mut unsealed = FuncBitSet::new(m.functions.len());
    unsealed.set(unsealed_ctor.index());

    let reopened = assert_sparse_matches_dense(&m, &links, &cg, &NoAliasOracle, &unsealed);
    for expected in [
        call_sink_invoke,
        apply_sink_invoke,
        refl_sink_invoke,
        base_formal_invoke,
        base_excess_invoke,
    ] {
        assert!(
            reopened.contains(expected.index()),
            "delayed ti -> ti | tv upgrade must reopen {expected:?}"
        );
    }
    assert!(!reopened.contains(clean_noop_call.index()));
}

fn build_spread_assign_elem_count_module(
    elem_count: usize,
) -> (Module, FuncId, InstId, InstId, InstId) {
    assert!(elem_count >= 2);
    let mut m = Module::new();
    let cid = add_record_class(
        &mut m,
        "Lcom.app/spread_assign_bounds;",
        "com.app/spread_assign_bounds",
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );

    let (unsealed_ctor, b_uct, uct_p) =
        add_fn_in_class(&mut m, cid, "Unsealed", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m,
        b_uct,
        Op::Return {
            value: Some(uct_p[2]),
        },
    );

    let (clean_leaf, b_leaf, _) =
        add_fn_in_class(&mut m, cid, "clean_leaf", FunctionKind::Function, 0);
    let c1 = const_num_v(&mut m, b_leaf, 1.0);
    emit_no_res(&mut m, b_leaf, Op::Return { value: Some(c1) });

    let (_, b_main, _) = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let u_cls = mk_class(&mut m, b_main, unsealed_ctor, &[]);
    let (_, u_inst) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: u_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_object_define_property(&mut m, b_main, u_inst, "hook");

    let (_, dst_obj) = mk_plain_obj(&mut m, b_main);
    let (_, other_clean_obj) = mk_plain_obj(&mut m, b_main);
    let (_, spread_arr) = mk_plain_arr(&mut m, b_main);
    let push_sym = m.sym.intern("push");
    let (_, push_fn) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: spread_arr,
            name: push_sym,
        },
    );

    // Element #0: `dst_obj`
    let _ = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: push_fn,
            this: Some(spread_arr),
            args: vec![dst_obj],
            kind: CallKind::Dynamic,
        },
    );
    // Elements #1 .. #(elem_count - 2): distinct clean objects
    for _ in 0..(elem_count - 2) {
        let (_, filler) = mk_plain_obj(&mut m, b_main);
        let _ = emit_v(
            &mut m,
            b_main,
            Op::Call {
                callee: push_fn,
                this: Some(spread_arr),
                args: vec![filler],
                kind: CallKind::Dynamic,
            },
        );
    }
    // Element #(elem_count - 1): source container tainted via `Object.assign(src_tail, u_inst)`
    // AFTER being pushed into `spread_arr` so `spread_arr.push(src_tail)` does NOT directly
    // taint `spread_arr` at push time!
    let (_, src_tail) = mk_plain_obj(&mut m, b_main);
    let _ = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: push_fn,
            this: Some(spread_arr),
            args: vec![src_tail],
            kind: CallKind::Dynamic,
        },
    );

    let obj_sym = m.sym.intern("Object");
    let assign_sym = m.sym.intern("assign");
    let hook_sym = m.sym.intern("hook");
    let (_, obj_g) = emit_v(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: obj_sym,
            default: None,
        },
    );
    let (_, assign_fn) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: obj_g,
            name: assign_sym,
        },
    );
    let _ = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: assign_fn,
            this: Some(obj_g),
            args: vec![src_tail, u_inst],
            kind: CallKind::Dynamic,
        },
    );

    // `Object.assign(...spread_arr)`
    let _ = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: assign_fn,
            this: Some(obj_g),
            args: vec![spread_arr],
            kind: CallKind::Apply,
        },
    );

    let (_, dst_hook) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: dst_obj,
            name: hook_sym,
        },
    );
    let (dst_hook_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: dst_hook,
            this: Some(dst_obj),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    let (_, other_hook) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: other_clean_obj,
            name: hook_sym,
        },
    );
    let (other_clean_hook_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: other_hook,
            this: Some(other_clean_obj),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    let (_, leaf_clos) = mk_closure(&mut m, b_main, clean_leaf, 0);
    let (static_leaf_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: leaf_clos,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_main, Op::Return { value: None });

    assert!(verify_module(&m).errors.is_empty());
    (
        m,
        unsealed_ctor,
        dst_hook_call,
        other_clean_hook_call,
        static_leaf_call,
    )
}

#[test]
fn spread_object_assign_property_load_and_overflow_bounds_match_dense() {
    // Sub-case (a): `const a = [dst, u]; box.args = a; Object.assign(...box.args)`
    // AND `box[dynKey] = a2; Object.assign(...box[dynKey])` under `NoAliasOracle`!
    let mut m_prop = Module::new();
    let cid = add_record_class(
        &mut m_prop,
        "Lcom.app/spread_assign_box_prop;",
        "com.app/spread_assign_box_prop",
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );
    let (unsealed_ctor, b_uct, uct_p) =
        add_fn_in_class(&mut m_prop, cid, "Unsealed", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m_prop,
        b_uct,
        Op::Return {
            value: Some(uct_p[2]),
        },
    );

    let (clean_method, b_cm, _) =
        add_fn_in_class(&mut m_prop, cid, "clean_method", FunctionKind::Function, 0);
    let c9 = const_num_v(&mut m_prop, b_cm, 9.0);
    emit_no_res(&mut m_prop, b_cm, Op::Return { value: Some(c9) });

    let (_, b_main, main_p) =
        add_fn_in_class(&mut m_prop, cid, "func_main_0", FunctionKind::Function, 1);
    let u_cls = mk_class(&mut m_prop, b_main, unsealed_ctor, &[]);
    let (_, u_inst) = emit_v(
        &mut m_prop,
        b_main,
        Op::Call {
            callee: u_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_object_define_property(&mut m_prop, b_main, u_inst, "hook");

    let hook_sym = m_prop.sym.intern("hook");
    let args_sym = m_prop.sym.intern("args");
    let push_sym = m_prop.sym.intern("push");
    let obj_sym = m_prop.sym.intern("Object");
    let assign_sym = m_prop.sym.intern("assign");

    let (_, dst_named) = mk_plain_obj(&mut m_prop, b_main);
    let (_, dst_dyn) = mk_plain_obj(&mut m_prop, b_main);
    let (_, untouched_obj) = mk_plain_obj(&mut m_prop, b_main);
    let (_, cm_clos) = mk_closure(&mut m_prop, b_main, clean_method, 0);
    emit_no_res(
        &mut m_prop,
        b_main,
        Op::StoreProp {
            object: untouched_obj,
            name: hook_sym,
            value: cm_clos,
        },
    );

    let (_, arr_named) = mk_plain_arr(&mut m_prop, b_main);
    let (_, push_named) = emit_v(
        &mut m_prop,
        b_main,
        Op::LoadProp {
            object: arr_named,
            name: push_sym,
        },
    );
    for elem in [dst_named, u_inst] {
        let _ = emit_v(
            &mut m_prop,
            b_main,
            Op::Call {
                callee: push_named,
                this: Some(arr_named),
                args: vec![elem],
                kind: CallKind::Dynamic,
            },
        );
    }

    let (_, box_named) = mk_plain_obj(&mut m_prop, b_main);
    emit_no_res(
        &mut m_prop,
        b_main,
        Op::StoreProp {
            object: box_named,
            name: args_sym,
            value: arr_named,
        },
    );
    let (_, loaded_named) = emit_v(
        &mut m_prop,
        b_main,
        Op::LoadProp {
            object: box_named,
            name: args_sym,
        },
    );

    let (_, arr_dyn) = mk_plain_arr(&mut m_prop, b_main);
    let idx0 = const_num_v(&mut m_prop, b_main, 0.0);
    let idx1 = const_num_v(&mut m_prop, b_main, 1.0);
    emit_no_res(
        &mut m_prop,
        b_main,
        Op::StorePropIdx {
            object: arr_dyn,
            index: idx0,
            value: dst_dyn,
        },
    );
    emit_no_res(
        &mut m_prop,
        b_main,
        Op::StorePropIdx {
            object: arr_dyn,
            index: idx1,
            value: u_inst,
        },
    );
    let (_, box_dyn) = mk_plain_obj(&mut m_prop, b_main);
    emit_no_res(
        &mut m_prop,
        b_main,
        Op::StorePropDyn {
            object: box_dyn,
            key: main_p[3],
            value: arr_dyn,
        },
    );
    let (_, loaded_dyn) = emit_v(
        &mut m_prop,
        b_main,
        Op::LoadPropDyn {
            object: box_dyn,
            key: main_p[3],
        },
    );

    let (_, obj_g) = emit_v(
        &mut m_prop,
        b_main,
        Op::TryGetGlobal {
            name: obj_sym,
            default: None,
        },
    );
    let (_, assign_fn) = emit_v(
        &mut m_prop,
        b_main,
        Op::LoadProp {
            object: obj_g,
            name: assign_sym,
        },
    );
    let _ = emit_v(
        &mut m_prop,
        b_main,
        Op::Call {
            callee: assign_fn,
            this: Some(obj_g),
            args: vec![loaded_named],
            kind: CallKind::Apply,
        },
    );
    let _ = emit_v(
        &mut m_prop,
        b_main,
        Op::Call {
            callee: assign_fn,
            this: Some(obj_g),
            args: vec![loaded_dyn],
            kind: CallKind::Apply,
        },
    );

    let (_, h_named) = emit_v(
        &mut m_prop,
        b_main,
        Op::LoadProp {
            object: dst_named,
            name: hook_sym,
        },
    );
    let (dst_named_call, _) = emit_v(
        &mut m_prop,
        b_main,
        Op::Call {
            callee: h_named,
            this: Some(dst_named),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, h_dyn) = emit_v(
        &mut m_prop,
        b_main,
        Op::LoadProp {
            object: dst_dyn,
            name: hook_sym,
        },
    );
    let (dst_dyn_call, _) = emit_v(
        &mut m_prop,
        b_main,
        Op::Call {
            callee: h_dyn,
            this: Some(dst_dyn),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, h_untouched) = emit_v(
        &mut m_prop,
        b_main,
        Op::LoadProp {
            object: untouched_obj,
            name: hook_sym,
        },
    );
    let (untouched_call, _) = emit_v(
        &mut m_prop,
        b_main,
        Op::Call {
            callee: h_untouched,
            this: Some(untouched_obj),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m_prop, b_main, Op::Return { value: None });
    assert!(verify_module(&m_prop).errors.is_empty());

    let links_prop = ModuleLinkTable::build(&m_prop);
    let cg_prop = CallGraph::build_with_links(&m_prop, &links_prop);
    let mut unsealed_prop = FuncBitSet::new(m_prop.functions.len());
    unsealed_prop.set(unsealed_ctor.index());
    let reopened_prop = assert_sparse_matches_dense(
        &m_prop,
        &links_prop,
        &cg_prop,
        &NoAliasOracle,
        &unsealed_prop,
    );
    assert!(reopened_prop.contains(dst_named_call.index()));
    assert!(reopened_prop.contains(dst_dyn_call.index()));
    assert!(!reopened_prop.contains(untouched_call.index()));

    let closed_prop =
        ClosedDispatchIndex::build_default(&m_prop, &links_prop, &cg_prop, &NoAliasOracle, None);
    assert_eq!(closed_prop.status(), ClosedDispatchStatus::Converged);
    assert!(closed_prop.should_reopen_pta_prop_call(dst_named_call));
    assert!(closed_prop.should_reopen_pta_prop_call(dst_dyn_call));
    assert!(!closed_prop.should_reopen_pta_prop_call(untouched_call));

    // Sub-case (b1): Exact 256 elements (`<= MAX_TRACKED_CONTAINER_ELEMS`):
    // `dst.hook()` is reopened precisely while unrelated `other_clean.hook()` stays closed!
    let (m_256, u_256, dst_256, other_256, leaf_256) = build_spread_assign_elem_count_module(256);
    let links_256 = ModuleLinkTable::build(&m_256);
    let cg_256 = CallGraph::build_with_links(&m_256, &links_256);
    let mut unsealed_256 = FuncBitSet::new(m_256.functions.len());
    unsealed_256.set(u_256.index());
    let reopened_256 =
        assert_sparse_matches_dense(&m_256, &links_256, &cg_256, &NoAliasOracle, &unsealed_256);
    assert!(reopened_256.contains(dst_256.index()));
    assert!(!reopened_256.contains(other_256.index()));
    assert!(!reopened_256.contains(leaf_256.index()));

    // Sub-case (b2): Overflow 257 and 258 elements (`> MAX_TRACKED_CONTAINER_ELEMS`):
    // conservative fallback reopens `dst.hook()` soundly while matching dense 1-for-1!
    for ovf_count in [257usize, 258] {
        let (m_ovf, u_ovf, dst_ovf, other_ovf, leaf_ovf) =
            build_spread_assign_elem_count_module(ovf_count);
        let links_ovf = ModuleLinkTable::build(&m_ovf);
        let cg_ovf = CallGraph::build_with_links(&m_ovf, &links_ovf);
        let mut unsealed_ovf = FuncBitSet::new(m_ovf.functions.len());
        unsealed_ovf.set(u_ovf.index());
        let reopened_ovf =
            assert_sparse_matches_dense(&m_ovf, &links_ovf, &cg_ovf, &NoAliasOracle, &unsealed_ovf);
        assert!(
            reopened_ovf.contains(dst_ovf.index()),
            "overflow count {ovf_count} must conservatively reopen dst.hook()"
        );
        assert!(reopened_ovf.contains(other_ovf.index()));
        assert!(!reopened_ovf.contains(leaf_ovf.index()));
    }
}

#[test]
fn alloc_closure_pta_site_result_wakeup_matches_dense() {
    let mut m = Module::new();
    let cid = add_record_class(
        &mut m,
        "Lcom.app/alloc_closure_pta_wakeup;",
        "com.app/alloc_closure_pta_wakeup",
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );

    let (unsealed_ctor, b_uct, uct_p) =
        add_fn_in_class(&mut m, cid, "Unsealed", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m,
        b_uct,
        Op::Return {
            value: Some(uct_p[2]),
        },
    );

    let g_unsealed_sym = m.sym.intern("gUnsealedForClosureSite");
    let hook_sym = m.sym.intern("hook");
    let fn_sym = m.sym.intern("fn");

    // `target_fn` has zero static callers and returns `gUnsealed.hook`.
    let (target_fn, b_tf, _) = add_fn_in_class(&mut m, cid, "target_fn", FunctionKind::Function, 0);
    let (_, g_u) = emit_v(
        &mut m,
        b_tf,
        Op::TryGetGlobal {
            name: g_unsealed_sym,
            default: None,
        },
    );
    let (_, u_hook) = emit_v(
        &mut m,
        b_tf,
        Op::LoadProp {
            object: g_u,
            name: hook_sym,
        },
    );
    emit_no_res(
        &mut m,
        b_tf,
        Op::Return {
            value: Some(u_hook),
        },
    );

    let (clean_fn, b_cf, _) = add_fn_in_class(&mut m, cid, "clean_fn", FunctionKind::Function, 0);
    let c5 = const_num_v(&mut m, b_cf, 5.0);
    emit_no_res(&mut m, b_cf, Op::Return { value: Some(c5) });

    // `caller_via_pta(alias_cb)` invokes `r = alias_cb()` (`0` args, unseeded in Pass 0b!)
    // and then `r()`. `alias_cb` reaches `alloc_clos_site` exclusively via `SharedSiteTestOracle`!
    let (caller_fn, b_caller, caller_p) =
        add_fn_in_class(&mut m, cid, "caller_via_pta", FunctionKind::Function, 1);
    let (_, cb_ret) = emit_v(
        &mut m,
        b_caller,
        Op::Call {
            callee: caller_p[3],
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (reopened_via_closure_site, _) = emit_v(
        &mut m,
        b_caller,
        Op::Call {
            callee: cb_ret,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_caller, Op::Return { value: None });

    // `func_main_0`: creates `alloc_clos_site = AllocClosure { func: loaded_def }` where
    // `loaded_def` is loaded from `def_box.fn` (so `sr` has empty `callable_vals` in Pass 0a/0b
    // and acquires `{target_fn}` only on a later worklist turn!).
    let (_, b_main, _) = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let u_cls = mk_class(&mut m, b_main, unsealed_ctor, &[]);
    let (_, u_inst) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: u_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_object_define_property(&mut m, b_main, u_inst, "hook");
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreGlobal {
            name: g_unsealed_sym,
            value: u_inst,
        },
    );

    let (_, def_box) = mk_plain_obj(&mut m, b_main);
    let (_, raw_def) = emit_v(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: target_fn,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
    );
    let (_, delayed_def) = emit_v(&mut m, b_main, Op::Mov { src: raw_def });
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreProp {
            object: def_box,
            name: fn_sym,
            value: delayed_def,
        },
    );
    let (_, loaded_def) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: def_box,
            name: fn_sym,
        },
    );
    let (alloc_clos_site, _sr) = emit_v(&mut m, b_main, Op::AllocClosure { func: loaded_def });

    // Invoke `caller_via_pta(undefined)` so SSA value flow does NOT link `_sr` to `caller_p[3]`;
    // ONLY `oracle` connects `caller_p[3] -> alloc_clos_site`!
    let (_, caller_clos) = mk_closure(&mut m, b_main, caller_fn, 1);
    let undef_v = const_undef_v(&mut m, b_main);
    let _ = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: caller_clos,
            this: None,
            args: vec![undef_v],
            kind: CallKind::Dynamic,
        },
    );

    let (_, clean_clos) = mk_closure(&mut m, b_main, clean_fn, 0);
    let (clean_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: clean_clos,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_main, Op::Return { value: None });

    assert!(verify_module(&m).errors.is_empty());

    let oracle = SharedSiteTestOracle {
        by_val: BTreeMap::from([(caller_p[3], AllocSiteSet::one(alloc_clos_site))]),
    };
    let links = ModuleLinkTable::build(&m);
    let cg = CallGraph::build_with_links(&m, &links);
    let mut unsealed = FuncBitSet::new(m.functions.len());
    unsealed.set(unsealed_ctor.index());

    let reopened = assert_sparse_matches_dense(&m, &links, &cg, &oracle, &unsealed);
    assert!(reopened.contains(reopened_via_closure_site.index()));
    assert!(!reopened.contains(clean_call.index()));
}

#[test]
fn closed_dispatch_status_round_limit_fallback_reports_honestly() {
    let not_built = ClosedDispatchStatus::NotBuilt;
    assert!(!not_built.is_converged());
    assert!(!not_built.is_budget_fallback());
    assert!(!not_built.is_round_limit_fallback());
    assert!(!not_built.is_fallback());
    assert_eq!(not_built.fallback_steps(), None);

    let converged = ClosedDispatchStatus::Converged;
    assert!(converged.is_converged());
    assert!(!converged.is_budget_fallback());
    assert!(!converged.is_round_limit_fallback());
    assert!(!converged.is_fallback());
    assert_eq!(converged.fallback_steps(), None);

    let budget_fb = ClosedDispatchStatus::BudgetFallback { steps: 123 };
    assert!(!budget_fb.is_converged());
    assert!(budget_fb.is_budget_fallback());
    assert!(!budget_fb.is_round_limit_fallback());
    assert!(budget_fb.is_fallback());
    assert_eq!(budget_fb.fallback_steps(), Some(123));

    let round_fb = ClosedDispatchStatus::RoundLimitFallback;
    assert!(!round_fb.is_converged());
    assert!(!round_fb.is_budget_fallback());
    assert!(round_fb.is_round_limit_fallback());
    assert!(round_fb.is_fallback());
    assert_eq!(round_fb.fallback_steps(), None);

    // End-to-end verification: 18 reverse-ordered lexical provenance hops (`> 16`-round
    // `stabilize_provenance` cap) hit `!verified` without exhausting `ClosedDispatchBudget`,
    // reporting `ClosedDispatchStatus::RoundLimitFallback` and falling back conservatively
    // to `base_closed_callees`.
    let mut m = Module::new();
    let cid = add_record_class(
        &mut m,
        "Lcom.app/round_limit_lex_chain;",
        "com.app/round_limit_lex_chain",
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );
    let (leaf_fn, b_leaf, _) = add_fn_in_class(&mut m, cid, "leaf", FunctionKind::Function, 0);
    let c42 = const_num_v(&mut m, b_leaf, 42.0);
    emit_no_res(&mut m, b_leaf, Op::Return { value: Some(c42) });

    let (_, b_main, _) = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let hops = 18u16;
    let _ = emit_v(
        &mut m,
        b_main,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: hops + 1,
            kind: LexEnvKind::Plain,
        },
    );
    // Emit `PutLexVar(slot_i)` reading `GetLexVar(slot_{i+1})` in ascending slot order `0..hops`
    // before seeding `slot_{hops}` so each provenance round advances by 1 slot (`18 > 16`).
    let mut slot0_call = None;
    for slot in 0..hops {
        let (_, loaded_next) = emit_v(
            &mut m,
            b_main,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: slot + 1,
                kind: LexEnvKind::Plain,
            },
        );
        emit_no_res(
            &mut m,
            b_main,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot,
                value: loaded_next,
                kind: LexEnvKind::Plain,
            },
        );
        if slot == 0 {
            let (_, v0) = emit_v(
                &mut m,
                b_main,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            let (ciid, _) = emit_v(
                &mut m,
                b_main,
                Op::Call {
                    callee: v0,
                    this: None,
                    args: Vec::new(),
                    kind: CallKind::Dynamic,
                },
            );
            slot0_call = Some(ciid);
        }
    }
    let (_, leaf_clos) = mk_closure(&mut m, b_main, leaf_fn, 0);
    emit_no_res(
        &mut m,
        b_main,
        Op::PutLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: hops,
            value: leaf_clos,
            kind: LexEnvKind::Plain,
        },
    );
    let (direct_base_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: leaf_clos,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_main, Op::PopLexEnv);
    emit_no_res(&mut m, b_main, Op::Return { value: None });

    assert!(verify_module(&m).errors.is_empty());

    let links = ModuleLinkTable::build(&m);
    let cg = CallGraph::build_with_links(&m, &links);
    let idx = ClosedDispatchIndex::build_default(&m, &links, &cg, &NoAliasOracle, None);
    assert_eq!(idx.status(), ClosedDispatchStatus::RoundLimitFallback);
    assert!(idx.status().is_round_limit_fallback());
    assert!(idx.status().is_fallback());
    assert!(!idx.status().is_converged());
    assert!(idx.is_call_closed(direct_base_call));
    assert!(!idx.is_call_closed(slot0_call.expect("slot0 call")));
}

#[test]
fn overapprox_all_callees_across_call_kinds_match_dense() {
    let mut m = Module::new();
    let cid = add_record_class(
        &mut m,
        "Lcom.app/overapprox_all_diff;",
        "com.app/overapprox_all_diff",
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );

    let (unsealed_ctor, b_uct, uct_p) =
        add_fn_in_class(&mut m, cid, "Unsealed", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m,
        b_uct,
        Op::Return {
            value: Some(uct_p[2]),
        },
    );

    let mk_overapprox_sink = |m: &mut Module, name: &str| -> (FuncId, InstId) {
        let (fid, b, params) = add_fn_in_class(m, cid, name, FunctionKind::Function, 1);
        m.functions[fid.index()].modifiers = Modifiers::PUBLIC;
        assert_eq!(param_binding(m, fid), ParamBinding::OverApproxAll);
        let (call_iid, r) = emit_v(
            m,
            b,
            Op::Call {
                callee: params[3],
                this: None,
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        emit_no_res(m, b, Op::Return { value: Some(r) });
        (fid, call_iid)
    };

    let (oa_direct, oa_direct_call) = mk_overapprox_sink(&mut m, "oa_direct");
    let (oa_spread, oa_spread_call) = mk_overapprox_sink(&mut m, "oa_spread");
    let (oa_refl, oa_refl_call) = mk_overapprox_sink(&mut m, "oa_refl");
    let (oa_base, oa_base_call) = mk_overapprox_sink(&mut m, "oa_base");

    let (oa_child, b_child, child_p) =
        add_fn_in_class(&mut m, cid, "oa_child", FunctionKind::Constructor, 1);
    m.functions[oa_child.index()].modifiers = Modifiers::PUBLIC;
    let (_, oa_base_clos) = mk_closure(&mut m, b_child, oa_base, 1);
    let (_, st) = emit_v(
        &mut m,
        b_child,
        Op::Call {
            callee: oa_base_clos,
            this: None,
            args: vec![child_p[2]],
            kind: CallKind::SuperForwardAllArgs,
        },
    );
    emit_no_res(&mut m, b_child, Op::Return { value: Some(st) });

    let (_, b_main, _) = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let u_cls = mk_class(&mut m, b_main, unsealed_ctor, &[]);
    let (_, u_inst) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: u_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_object_define_property(&mut m, b_main, u_inst, "hook");
    let hook_sym = m.sym.intern("hook");
    let call_sym = m.sym.intern("call");
    let (_, tainted_fn) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: u_inst,
            name: hook_sym,
        },
    );

    let (_, d_clos) = mk_closure(&mut m, b_main, oa_direct, 1);
    let _ = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: d_clos,
            this: None,
            args: vec![tainted_fn],
            kind: CallKind::Dynamic,
        },
    );

    let (_, arr) = mk_plain_arr(&mut m, b_main);
    let idx0 = const_num_v(&mut m, b_main, 0.0);
    emit_no_res(
        &mut m,
        b_main,
        Op::StorePropIdx {
            object: arr,
            index: idx0,
            value: tainted_fn,
        },
    );
    let undef_v = const_undef_v(&mut m, b_main);
    let (_, s_clos) = mk_closure(&mut m, b_main, oa_spread, 1);
    let _ = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: s_clos,
            this: Some(undef_v),
            args: vec![arr],
            kind: CallKind::Apply,
        },
    );

    let (_, r_clos) = mk_closure(&mut m, b_main, oa_refl, 1);
    let (_, r_call_m) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: r_clos,
            name: call_sym,
        },
    );
    let _ = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: r_call_m,
            this: Some(r_clos),
            args: vec![undef_v, tainted_fn],
            kind: CallKind::Dynamic,
        },
    );

    let child_cls = mk_class(&mut m, b_main, oa_child, &[]);
    let _ = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: child_cls,
            this: None,
            args: vec![tainted_fn],
            kind: CallKind::New,
        },
    );
    emit_no_res(&mut m, b_main, Op::Return { value: None });
    assert!(verify_module(&m).errors.is_empty());

    let links = ModuleLinkTable::build(&m);
    let cg = CallGraph::build_with_links(&m, &links);
    let mut unsealed = FuncBitSet::new(m.functions.len());
    unsealed.set(unsealed_ctor.index());

    let reopened = assert_sparse_matches_dense(&m, &links, &cg, &NoAliasOracle, &unsealed);
    for expected in [oa_direct_call, oa_spread_call, oa_refl_call, oa_base_call] {
        assert!(reopened.contains(expected.index()));
    }
}

#[test]
fn spread_object_assign_cone_isolates_holders_array_pushes_and_disjoint_rung2_sites() {
    let mut m = Module::new();
    let cid = add_record_class(
        &mut m,
        "Lcom.app/spread_cone_rung2_isolation;",
        "com.app/spread_cone_rung2_isolation",
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );

    let (unsealed_ctor, b_uct, uct_p) =
        add_fn_in_class(&mut m, cid, "Unsealed", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m,
        b_uct,
        Op::Return {
            value: Some(uct_p[2]),
        },
    );

    let (clean_ctor, b_cct, cct_p) =
        add_fn_in_class(&mut m, cid, "Clean", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m,
        b_cct,
        Op::Return {
            value: Some(cct_p[2]),
        },
    );
    let (clean_hook_fn, b_chk, _) =
        add_fn_in_class(&mut m, cid, "CleanHook", FunctionKind::Function, 0);
    let ok_v = const_num_v(&mut m, b_chk, 1.0);
    emit_no_res(&mut m, b_chk, Op::Return { value: Some(ok_v) });

    let (sealed_ctor, b_sct, sct_p) =
        add_fn_in_class(&mut m, cid, "SealedClean", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m,
        b_sct,
        Op::Return {
            value: Some(sct_p[2]),
        },
    );
    let (sealed_hook_fn, b_shk, _) =
        add_fn_in_class(&mut m, cid, "SealedHook", FunctionKind::Function, 0);
    let ok_s = const_num_v(&mut m, b_shk, 2.0);
    emit_no_res(&mut m, b_shk, Op::Return { value: Some(ok_s) });

    // An unrelated exported `Object.assign(target, source)` helper with open parameters
    // (`may_sites_at == None`) must NOT degrade Rung-2 holder-site precision on non-escaping
    // local objects.
    let (open_merge_fn, b_merge, merge_p) =
        add_fn_in_class(&mut m, cid, "exportedMerge", FunctionKind::Function, 2);
    m.functions[open_merge_fn.index()].modifiers = Modifiers::PUBLIC;
    let obj_sym = m.sym.intern("Object");
    let assign_sym = m.sym.intern("assign");
    let (_, g_obj_merge) = emit_v(
        &mut m,
        b_merge,
        Op::TryGetGlobal {
            name: obj_sym,
            default: None,
        },
    );
    let (_, assign_m_merge) = emit_v(
        &mut m,
        b_merge,
        Op::LoadProp {
            object: g_obj_merge,
            name: assign_sym,
        },
    );
    let (_, merged_r) = emit_v(
        &mut m,
        b_merge,
        Op::Call {
            callee: assign_m_merge,
            this: Some(g_obj_merge),
            args: vec![merge_p[3], merge_p[4]],
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(
        &mut m,
        b_merge,
        Op::Return {
            value: Some(merged_r),
        },
    );

    let (_, b_main, _) = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let u_cls = mk_class(&mut m, b_main, unsealed_ctor, &[]);
    let c_cls = mk_class(
        &mut m,
        b_main,
        clean_ctor,
        &[("hook", clean_hook_fn, FunctionKind::Function, false)],
    );
    let s_cls = mk_class(
        &mut m,
        b_main,
        sealed_ctor,
        &[("hook", sealed_hook_fn, FunctionKind::Function, false)],
    );
    let (_, u_inst) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: u_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_object_define_property(&mut m, b_main, u_inst, "hook");

    let mk_clean_inst = |m: &mut Module| -> ValueId {
        emit_v(
            m,
            b_main,
            Op::Call {
                callee: c_cls,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        )
        .1
    };

    let dst_a = mk_clean_inst(&mut m);
    let dst_copy = mk_clean_inst(&mut m);
    let (_, unrelated_clean) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: s_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );

    let args_sym = m.sym.intern("args");
    let items_sym = m.sym.intern("items");
    let push_sym = m.sym.intern("push");
    let hook_sym = m.sym.intern("hook");

    // 1. Holder `box_a` has 300 unrelated mutable properties `p_0 .. p_299` PLUS `.args = [dst_a, u_inst]`.
    //    `box_a` itself must NOT enter `spread_assign_vals` (otherwise its 300 unrelated properties
    //    would overflow 256 tracked elements and trigger global spread-assign overflow fallback).
    let (_, box_a) = mk_plain_obj(&mut m, b_main);
    for k in 0..300usize {
        let p_sym = m.sym.intern(&format!("p_{k}"));
        let (_, filler) = mk_plain_obj(&mut m, b_main);
        emit_no_res(
            &mut m,
            b_main,
            Op::StoreProp {
                object: box_a,
                name: p_sym,
                value: filler,
            },
        );
    }
    let (_, arr_a) = mk_plain_arr(&mut m, b_main);
    let idx0 = const_num_v(&mut m, b_main, 0.0);
    let idx1 = const_num_v(&mut m, b_main, 1.0);
    emit_no_res(
        &mut m,
        b_main,
        Op::StorePropIdx {
            object: arr_a,
            index: idx0,
            value: dst_a,
        },
    );
    emit_no_res(
        &mut m,
        b_main,
        Op::StorePropIdx {
            object: arr_a,
            index: idx1,
            value: u_inst,
        },
    );
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreProp {
            object: box_a,
            name: args_sym,
            value: arr_a,
        },
    );

    // 2. Disjoint `other_box.args = huge_300_arr` AND `unrelated_push_list.push(huge_300_arr)`:
    //    Neither named `LoadProp(box_a, "args")` under Rung-2 PTA nor array `.push` writers may
    //    pull `huge_300_arr` into `spread_assign_vals`.
    let (_, huge_300_arr) = mk_plain_arr(&mut m, b_main);
    for k in 0..300usize {
        let idx_k = const_num_v(&mut m, b_main, k as f64);
        let (_, elem_k) = mk_plain_obj(&mut m, b_main);
        emit_no_res(
            &mut m,
            b_main,
            Op::StorePropIdx {
                object: huge_300_arr,
                index: idx_k,
                value: elem_k,
            },
        );
    }
    let (_, other_box) = mk_plain_obj(&mut m, b_main);
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreProp {
            object: other_box,
            name: args_sym,
            value: huge_300_arr,
        },
    );
    let (_, unrelated_push_list) = mk_plain_arr(&mut m, b_main);
    let (_, push_m) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: unrelated_push_list,
            name: push_sym,
        },
    );
    let _ = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: push_m,
            this: Some(unrelated_push_list),
            args: vec![huge_300_arr],
            kind: CallKind::Dynamic,
        },
    );

    // 3. Shallow holder copy `box_src.items = [dst_copy, u_inst]; box_copy = { ...box_src }`:
    //    `holder_wl` must step across `CopyDataProps` to find `[dst_copy, u_inst]` without
    //    marking `box_copy` or `box_src` in `spread_assign_vals`.
    let (_, box_src) = mk_plain_obj(&mut m, b_main);
    for k in 0..300usize {
        let p_sym = m.sym.intern(&format!("q_{k}"));
        let (_, filler) = mk_plain_obj(&mut m, b_main);
        emit_no_res(
            &mut m,
            b_main,
            Op::StoreProp {
                object: box_src,
                name: p_sym,
                value: filler,
            },
        );
    }
    let (_, arr_copy) = mk_plain_arr(&mut m, b_main);
    emit_no_res(
        &mut m,
        b_main,
        Op::StorePropIdx {
            object: arr_copy,
            index: idx0,
            value: dst_copy,
        },
    );
    emit_no_res(
        &mut m,
        b_main,
        Op::StorePropIdx {
            object: arr_copy,
            index: idx1,
            value: u_inst,
        },
    );
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreProp {
            object: box_src,
            name: items_sym,
            value: arr_copy,
        },
    );
    let (_, box_copy) = mk_plain_obj(&mut m, b_main);
    emit_no_res(
        &mut m,
        b_main,
        Op::CopyDataProps {
            dst: box_copy,
            src: box_src,
        },
    );

    let (_, g_obj) = emit_v(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: obj_sym,
            default: None,
        },
    );
    let (_, assign_m) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: g_obj,
            name: assign_sym,
        },
    );
    let (_, loaded_a) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: box_a,
            name: args_sym,
        },
    );
    let _ = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: assign_m,
            this: Some(g_obj),
            args: vec![loaded_a],
            kind: CallKind::Apply,
        },
    );
    let (_, loaded_copy) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: box_copy,
            name: items_sym,
        },
    );
    let _ = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: assign_m,
            this: Some(g_obj),
            args: vec![loaded_copy],
            kind: CallKind::Apply,
        },
    );

    let (_, dst_a_hook_m) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: dst_a,
            name: hook_sym,
        },
    );
    let (dst_a_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: dst_a_hook_m,
            this: Some(dst_a),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, dst_copy_hook_m) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: dst_copy,
            name: hook_sym,
        },
    );
    let (dst_copy_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: dst_copy_hook_m,
            this: Some(dst_copy),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, unrelated_hook_m) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: unrelated_clean,
            name: hook_sym,
        },
    );
    let (unrelated_clean_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: unrelated_hook_m,
            this: Some(unrelated_clean),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_main, Op::Return { value: None });
    assert!(verify_module(&m).errors.is_empty());

    let links = ModuleLinkTable::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);
    let pta_parts = analyze_with_links_and_roots(&m, &links, &base_cg, &PtaConfig::default(), None)
        .into_parts();
    let r2_oracle = Rung2AliasOracle::new(&m, pta_parts.tables, pta_parts.stats);
    let closed = r2_oracle
        .closed_dispatch()
        .expect("uncapped Rung-2 PTA must build ClosedDispatchIndex");
    assert_eq!(closed.status(), ClosedDispatchStatus::Converged);

    let mut unsealed = FuncBitSet::new(m.functions.len());
    unsealed.set(unsealed_ctor.index());
    let reopened = assert_sparse_matches_dense(&m, &links, &pta_parts.graph, &r2_oracle, &unsealed);
    assert!(
        reopened.contains(dst_a_call.index()),
        "dst_a.hook() must reopen via box_a.args spread Object.assign"
    );
    assert!(
        reopened.contains(dst_copy_call.index()),
        "dst_copy.hook() must reopen via CopyDataProps holder closure"
    );
    assert!(
        !reopened.contains(unrelated_clean_call.index()),
        "unrelated_clean.hook() must remain closed without false overflow fallback"
    );
    assert!(!closed.is_call_closed(dst_a_call));
    assert!(!closed.is_call_closed(dst_copy_call));
    assert!(closed.is_call_closed(unrelated_clean_call));
}

#[test]
fn megamorphic_two_arg_decorators_skip_dead_this_and_excess_desc_replays_matching_dense() {
    let mut m = Module::new();
    let cid = add_record_class(
        &mut m,
        "Lcom.app/megamorphic_two_arg_decorators;",
        "com.app/megamorphic_two_arg_decorators",
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );

    let (unsealed_ctor, b_uct, uct_p) =
        add_fn_in_class(&mut m, cid, "Unsealed", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m,
        b_uct,
        Op::Return {
            value: Some(uct_p[2]),
        },
    );

    let (sealed_ctor, b_sct, sct_p) =
        add_fn_in_class(&mut m, cid, "SealedTarget", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m,
        b_sct,
        Op::Return {
            value: Some(sct_p[2]),
        },
    );
    let (sealed_hook_fn, b_shk, _) =
        add_fn_in_class(&mut m, cid, "SealedHook", FunctionKind::Function, 0);
    let ok_v = const_num_v(&mut m, b_shk, 1.0);
    emit_no_res(&mut m, b_shk, Op::Return { value: Some(ok_v) });

    // 192 two-parameter `(target, key)` decorators with unused `this` (`params[2]`)
    // and no `super(...args)` / `...rest`, plus 1 sink decorator that actually calls `target()`
    // if `target` were tainted, and 1 3-arg decorator that reads `desc` (`params[5]`).
    let mut dec_fids = Vec::new();
    for idx in 0..192usize {
        let (dfid, db, dp) = add_fn_in_class(
            &mut m,
            cid,
            &format!("dec_{idx}"),
            FunctionKind::Function,
            2,
        );
        // `dp[3]` (`target`) and `dp[4]` (`key`) are returned/combined; `dp[2]` (`this`) has 0 users
        // and `arg 2` (`desc`) is an excess argument.
        let ret_v = if idx & 1 == 0 { dp[3] } else { dp[4] };
        emit_no_res(&mut m, db, Op::Return { value: Some(ret_v) });
        dec_fids.push(dfid);
    }
    let (dec3_fid, b_dec3, dp3) =
        add_fn_in_class(&mut m, cid, "dec_three_arg", FunctionKind::Function, 3);
    let (dec3_sink_call, dec3_r) = emit_v(
        &mut m,
        b_dec3,
        Op::Call {
            callee: dp3[5],
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(
        &mut m,
        b_dec3,
        Op::Return {
            value: Some(dec3_r),
        },
    );
    dec_fids.push(dec3_fid);

    // Multi-hop delayed taint chain feeding ONLY `this` and `desc` (`arg 2`) across 8 rounds
    // after the megamorphic decorator call site has already seen all 193 decorators.
    let (_, b_main, _) = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let u_cls = mk_class(&mut m, b_main, unsealed_ctor, &[]);
    let s_cls = mk_class(
        &mut m,
        b_main,
        sealed_ctor,
        &[("hook", sealed_hook_fn, FunctionKind::Function, false)],
    );
    let (_, u_inst) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: u_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_object_define_property(&mut m, b_main, u_inst, "hook");
    let (_, sealed_inst) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: s_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );

    let (_, dec_table) = mk_plain_arr(&mut m, b_main);
    for (i, &dfid) in dec_fids.iter().enumerate() {
        let idx_v = const_num_v(&mut m, b_main, i as f64);
        let (_, clos_v) = mk_closure(&mut m, b_main, dfid, 2);
        emit_no_res(
            &mut m,
            b_main,
            Op::StorePropIdx {
                object: dec_table,
                index: idx_v,
                value: clos_v,
            },
        );
    }
    let dyn_idx = const_num_v(&mut m, b_main, 0.0);
    let (_, mega_dec) = emit_v(
        &mut m,
        b_main,
        Op::LoadPropIdx {
            object: dec_table,
            index: dyn_idx,
        },
    );

    let hook_sym = m.sym.intern("hook");
    let mut delayed_desc = mega_dec;
    let mut delayed_this = u_inst;
    for hop in 0..8usize {
        let hop_sym = m.sym.intern(&format!("hop_{hop}"));
        let (_, box_v) = mk_plain_obj(&mut m, b_main);
        emit_no_res(
            &mut m,
            b_main,
            Op::StoreProp {
                object: box_v,
                name: hop_sym,
                value: delayed_this,
            },
        );
        let (_, next_v) = emit_v(
            &mut m,
            b_main,
            Op::LoadProp {
                object: box_v,
                name: hop_sym,
            },
        );
        delayed_this = next_v;
        if hop == 7 {
            let (_, tainted_hook) = emit_v(
                &mut m,
                b_main,
                Op::LoadProp {
                    object: delayed_this,
                    name: hook_sym,
                },
            );
            let (_, desc_box) = mk_plain_obj(&mut m, b_main);
            emit_no_res(
                &mut m,
                b_main,
                Op::StoreProp {
                    object: desc_box,
                    name: hop_sym,
                    value: delayed_desc,
                },
            );
            emit_no_res(
                &mut m,
                b_main,
                Op::StoreProp {
                    object: desc_box,
                    name: hook_sym,
                    value: tainted_hook,
                },
            );
            let (_, merged_desc) = emit_v(
                &mut m,
                b_main,
                Op::LoadProp {
                    object: desc_box,
                    name: hook_sym,
                },
            );
            delayed_desc = merged_desc;
        }
    }

    let clean_target = const_num_v(&mut m, b_main, 42.0);
    let clean_key = const_str_v(&mut m, b_main, "prop");
    let _ = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: mega_dec,
            this: Some(delayed_this),
            args: vec![clean_target, clean_key, delayed_desc],
            kind: CallKind::Dynamic,
        },
    );
    let (_, sealed_m) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: sealed_inst,
            name: hook_sym,
        },
    );
    let (sealed_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: sealed_m,
            this: Some(sealed_inst),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_main, Op::Return { value: None });
    assert!(verify_module(&m).errors.is_empty());

    let links = ModuleLinkTable::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);
    let mut unsealed = FuncBitSet::new(m.functions.len());
    unsealed.set(unsealed_ctor.index());

    let reopened_no_pta =
        assert_sparse_matches_dense(&m, &links, &base_cg, &NoAliasOracle, &unsealed);
    assert!(reopened_no_pta.contains(dec3_sink_call.index()));
    assert!(!reopened_no_pta.contains(sealed_call.index()));

    let pta_parts = analyze_with_links_and_roots(&m, &links, &base_cg, &PtaConfig::default(), None)
        .into_parts();
    let r2_oracle = Rung2AliasOracle::new(&m, pta_parts.tables, pta_parts.stats);
    let closed = r2_oracle
        .closed_dispatch()
        .expect("uncapped Rung-2 PTA must build ClosedDispatchIndex");
    assert_eq!(closed.status(), ClosedDispatchStatus::Converged);
    assert!(closed.steps_taken() > 0);
    assert!(
        closed.steps_taken() < 15_000,
        "expected dead-this and dead-excess-arg pruning to keep steps_taken bounded, got {}",
        closed.steps_taken()
    );
    assert!(closed.is_call_closed(sealed_call));

    let reopened_r2 =
        assert_sparse_matches_dense(&m, &links, &pta_parts.graph, &r2_oracle, &unsealed);
    assert!(reopened_r2.contains(dec3_sink_call.index()));
    assert!(!reopened_r2.contains(sealed_call.index()));
}

#[test]
fn field_sensitive_site_callables_isolate_disjoint_named_props_and_primitive_loads_under_rung2_0cfa()
 {
    let mut m = Module::new();
    let cid = add_record_class(
        &mut m,
        "Lcom.app/field_sens_0cfa;",
        "com.app/field_sens_0cfa",
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );

    let (unsealed_ctor, b_unsealed, unsealed_params) =
        add_fn_in_class(&mut m, cid, "Unsealed", FunctionKind::Constructor, 0);
    emit_object_define_property(&mut m, b_unsealed, unsealed_params[2], "hook");
    emit_no_res(
        &mut m,
        b_unsealed,
        Op::Return {
            value: Some(unsealed_params[2]),
        },
    );

    let (clean_fn, b_clean, _) =
        add_fn_in_class(&mut m, cid, "clean_fn", FunctionKind::Function, 0);
    let (_, clean_ret_obj) = mk_plain_obj(&mut m, b_clean);
    emit_no_res(
        &mut m,
        b_clean,
        Op::Return {
            value: Some(clean_ret_obj),
        },
    );

    let (make_unsealed_fn, b_make, _) =
        add_fn_in_class(&mut m, cid, "make_unsealed", FunctionKind::Function, 0);
    let unsealed_cls_in_make = mk_class(&mut m, b_make, unsealed_ctor, &[]);
    let (_, made_unsealed) = emit_v(
        &mut m,
        b_make,
        Op::Call {
            callee: unsealed_cls_in_make,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_no_res(
        &mut m,
        b_make,
        Op::Return {
            value: Some(made_unsealed),
        },
    );

    // Constructor storing `this.cb = make_unsealed`, `this.ok = clean_fn`, and `this.id = 7`
    // onto `Op::Call { kind: CallKind::New }` instance site `s_new`.
    let cb_sym = m.sym.intern("cb");
    let ok_sym = m.sym.intern("ok");
    let id_sym = m.sym.intern("id");
    let (widget_ctor, b_wctor, wctor_params) =
        add_fn_in_class(&mut m, cid, "Widget", FunctionKind::Constructor, 0);
    let (_, w_make_clos) = mk_closure(&mut m, b_wctor, make_unsealed_fn, 0);
    let (_, w_clean_clos) = mk_closure(&mut m, b_wctor, clean_fn, 0);
    let w_id_val = const_num_v(&mut m, b_wctor, 7.0);
    emit_no_res(
        &mut m,
        b_wctor,
        Op::StoreProp {
            object: wctor_params[2],
            name: cb_sym,
            value: w_make_clos,
        },
    );
    emit_no_res(
        &mut m,
        b_wctor,
        Op::StoreProp {
            object: wctor_params[2],
            name: ok_sym,
            value: w_clean_clos,
        },
    );
    emit_no_res(
        &mut m,
        b_wctor,
        Op::StoreProp {
            object: wctor_params[2],
            name: id_sym,
            value: w_id_val,
        },
    );
    emit_no_res(
        &mut m,
        b_wctor,
        Op::Return {
            value: Some(wctor_params[2]),
        },
    );

    // Shared `__decorate`-style helper called at 200 distinct sites (> 16 -> Rung-2 0-CFA collapse).
    // Reads `target.__meta__` and calls `d(target, key, desc)`.
    let meta_sym = m.sym.intern("__meta__");
    let hook_sym = m.sym.intern("hook");
    let (decorate_fn, b_dec_helper, dec_helper_params) =
        add_fn_in_class(&mut m, cid, "__decorate_helper", FunctionKind::Function, 4);
    let decs_param = dec_helper_params[3];
    let target_param = dec_helper_params[4];
    let key_param = dec_helper_params[5];
    let desc_param = dec_helper_params[6];
    let (_, loaded_meta) = emit_v(
        &mut m,
        b_dec_helper,
        Op::LoadProp {
            object: target_param,
            name: meta_sym,
        },
    );
    let (_, meta_res) = emit_v(
        &mut m,
        b_dec_helper,
        Op::Call {
            callee: loaded_meta,
            this: Some(target_param),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, meta_hook) = emit_v(
        &mut m,
        b_dec_helper,
        Op::LoadProp {
            object: meta_res,
            name: hook_sym,
        },
    );
    let (meta_hook_call, _) = emit_v(
        &mut m,
        b_dec_helper,
        Op::Call {
            callee: meta_hook,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let zero_idx = const_num_v(&mut m, b_dec_helper, 0.0);
    let (_, d_fn) = emit_v(
        &mut m,
        b_dec_helper,
        Op::LoadPropIdx {
            object: decs_param,
            index: zero_idx,
        },
    );
    let (_, d_res) = emit_v(
        &mut m,
        b_dec_helper,
        Op::Call {
            callee: d_fn,
            this: None,
            args: vec![target_param, key_param, desc_param],
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_dec_helper, Op::Return { value: Some(d_res) });

    let (clean_dec_fn, b_cdec, cdec_params) =
        add_fn_in_class(&mut m, cid, "clean_decorator", FunctionKind::Function, 3);
    emit_no_res(
        &mut m,
        b_cdec,
        Op::Return {
            value: Some(cdec_params[5]),
        },
    );

    // Pre-create 200 per-prototype method bodies (`proto_0` gets `make_unsealed` on `"danger"`).
    let mut proto_methods: Vec<(FuncId, FuncId)> = Vec::with_capacity(200);
    for idx in 0..200usize {
        let (rf, br, _) = add_fn_in_class(
            &mut m,
            cid,
            &format!("render_{idx}"),
            FunctionKind::Function,
            0,
        );
        let rv = const_num_v(&mut m, br, idx as f64);
        emit_no_res(&mut m, br, Op::Return { value: Some(rv) });

        let (uf, bu, _) = add_fn_in_class(
            &mut m,
            cid,
            &format!("update_{idx}"),
            FunctionKind::Function,
            0,
        );
        let uv = const_num_v(&mut m, bu, (idx + 1) as f64);
        emit_no_res(&mut m, bu, Op::Return { value: Some(uv) });
        proto_methods.push((rf, uf));
    }

    let (_, b_main, _) = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function, 0);

    // 1(a). `proto.m1 = make_unsealed; proto.count = 0; const n = proto.count; packet.num = n; packet.m1()`
    let m1_sym = m.sym.intern("m1");
    let m2_sym = m.sym.intern("m2");
    let count_sym = m.sym.intern("count");
    let num_sym = m.sym.intern("num");
    let (_, proto_obj) = mk_plain_obj(&mut m, b_main);
    let (_, make_clos) = mk_closure(&mut m, b_main, make_unsealed_fn, 0);
    let (_, clean_clos) = mk_closure(&mut m, b_main, clean_fn, 0);
    let zero_main = const_num_v(&mut m, b_main, 0.0);
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreProp {
            object: proto_obj,
            name: m1_sym,
            value: make_clos,
        },
    );
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreProp {
            object: proto_obj,
            name: m2_sym,
            value: clean_clos,
        },
    );
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreProp {
            object: proto_obj,
            name: count_sym,
            value: zero_main,
        },
    );

    let (_, n_loaded) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: proto_obj,
            name: count_sym,
        },
    );
    let (_, packet_obj) = mk_plain_obj(&mut m, b_main);
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreProp {
            object: packet_obj,
            name: num_sym,
            value: n_loaded,
        },
    );
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreProp {
            object: packet_obj,
            name: m2_sym,
            value: clean_clos,
        },
    );

    let (_, packet_m1) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: packet_obj,
            name: m1_sym,
        },
    );
    let (_, packet_m1_res) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: packet_m1,
            this: Some(packet_obj),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, packet_hook) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: packet_m1_res,
            name: hook_sym,
        },
    );
    let (packet_hook_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: packet_hook,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    let (_, packet_m2) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: packet_obj,
            name: m2_sym,
        },
    );
    let (packet_m2_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: packet_m2,
            this: Some(packet_obj),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    // Direct `proto.m1()` DOES call `make_unsealed` and reopens downstream `res.hook()`.
    let (_, proto_m1) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: proto_obj,
            name: m1_sym,
        },
    );
    let (_, proto_m1_call_res) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: proto_m1,
            this: Some(proto_obj),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, proto_hook) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: proto_m1_call_res,
            name: hook_sym,
        },
    );
    let (proto_hook_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: proto_hook,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    // 1(b). `new Widget()` constructor `this` field-sensitivity (`this.id` vs `this.cb` / `this.ok`).
    let widget_cls_v = mk_class(&mut m, b_main, widget_ctor, &[]);
    let (_, w_inst) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: widget_cls_v,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let (_, w_id_loaded) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: w_inst,
            name: id_sym,
        },
    );
    let (_, other_packet) = mk_plain_obj(&mut m, b_main);
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreProp {
            object: other_packet,
            name: num_sym,
            value: w_id_loaded,
        },
    );
    let (_, other_cb) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: other_packet,
            name: cb_sym,
        },
    );
    let (_, other_cb_res) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: other_cb,
            this: Some(other_packet),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, other_cb_hook) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: other_cb_res,
            name: hook_sym,
        },
    );
    let (widget_false_hook_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: other_cb_hook,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, w_ok_loaded) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: w_inst,
            name: ok_sym,
        },
    );
    let (widget_ok_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: w_ok_loaded,
            this: Some(w_inst),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, w_cb_loaded) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: w_inst,
            name: cb_sym,
        },
    );
    let (_, w_cb_res) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: w_cb_loaded,
            this: Some(w_inst),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, w_cb_hook) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: w_cb_res,
            name: hook_sym,
        },
    );
    let (widget_true_hook_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: w_cb_hook,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    // 1(c). 2-hop sub-container field-sensitivity (`child.parent_ = sub_view;
    // const p = child.parent_; const p_id = p.id; third_packet.num = p_id; third_packet.cb()`).
    let parent_sym = m.sym.intern("parent_");
    let (_, sub_view) = mk_plain_obj(&mut m, b_main);
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreProp {
            object: sub_view,
            name: id_sym,
            value: zero_main,
        },
    );
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreProp {
            object: sub_view,
            name: cb_sym,
            value: make_clos,
        },
    );
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreProp {
            object: sub_view,
            name: ok_sym,
            value: clean_clos,
        },
    );
    let (_, child_view) = mk_plain_obj(&mut m, b_main);
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreProp {
            object: child_view,
            name: parent_sym,
            value: sub_view,
        },
    );
    let (_, loaded_parent) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: child_view,
            name: parent_sym,
        },
    );
    let (_, loaded_parent_id) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: loaded_parent,
            name: id_sym,
        },
    );
    let (_, third_packet) = mk_plain_obj(&mut m, b_main);
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreProp {
            object: third_packet,
            name: num_sym,
            value: loaded_parent_id,
        },
    );
    let (_, third_cb) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: third_packet,
            name: cb_sym,
        },
    );
    let (_, third_cb_res) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: third_cb,
            this: Some(third_packet),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, third_cb_hook) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: third_cb_res,
            name: hook_sym,
        },
    );
    let (parent_false_hook_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: third_cb_hook,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, loaded_parent_ok) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: loaded_parent,
            name: ok_sym,
        },
    );
    let (parent_ok_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: loaded_parent_ok,
            this: Some(loaded_parent),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, loaded_parent_cb) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: loaded_parent,
            name: cb_sym,
        },
    );
    let (_, loaded_parent_cb_res) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: loaded_parent_cb,
            this: Some(loaded_parent),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, loaded_parent_cb_hook) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: loaded_parent_cb_res,
            name: hook_sym,
        },
    );
    let (parent_true_hook_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: loaded_parent_cb_hook,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    // 2. Pass 200 distinct class prototypes with methods into shared `__decorate_helper`
    // (`0-CFA`-collapsed in Rung-2 PTA). `target.__meta__` stays empty under Rung-2!
    let render_sym = m.sym.intern("render");
    let update_sym = m.sym.intern("update");
    let danger_sym = m.sym.intern("danger");
    let (_, decorate_clos) = mk_closure(&mut m, b_main, decorate_fn, 4);
    let (_, clean_dec_clos) = mk_closure(&mut m, b_main, clean_dec_fn, 3);
    let prop_key_str = const_str_v(&mut m, b_main, "prop");
    let undef_desc = const_undef_v(&mut m, b_main);

    for (idx, &(rf, uf)) in proto_methods.iter().enumerate() {
        let (_, p_obj) = mk_plain_obj(&mut m, b_main);
        let (_, r_clos) = mk_closure(&mut m, b_main, rf, 0);
        let (_, u_clos) = mk_closure(&mut m, b_main, uf, 0);
        let _ = emit_v(
            &mut m,
            b_main,
            Op::DefineMethod {
                object: p_obj,
                name: render_sym,
                func: r_clos,
                length: 0,
            },
        );
        emit_no_res(
            &mut m,
            b_main,
            Op::StoreProp {
                object: p_obj,
                name: update_sym,
                value: u_clos,
            },
        );
        if idx == 0 {
            let _ = emit_v(
                &mut m,
                b_main,
                Op::DefineMethod {
                    object: p_obj,
                    name: danger_sym,
                    func: make_clos,
                    length: 0,
                },
            );
        }
        let (_, dec_arr) = mk_plain_arr(&mut m, b_main);
        emit_no_res(
            &mut m,
            b_main,
            Op::StorePropIdx {
                object: dec_arr,
                index: zero_main,
                value: clean_dec_clos,
            },
        );
        let _ = emit_v(
            &mut m,
            b_main,
            Op::Call {
                callee: decorate_clos,
                this: None,
                args: vec![dec_arr, p_obj, prop_key_str, undef_desc],
                kind: CallKind::Dynamic,
            },
        );
    }

    emit_no_res(&mut m, b_main, Op::Return { value: None });
    assert!(verify_module(&m).errors.is_empty());

    let links = ModuleLinkTable::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);
    let mut unsealed = FuncBitSet::new(m.functions.len());
    unsealed.set(unsealed_ctor.index());

    // Under `NoAliasOracle`: propagated container sites (`val_extra_sites`) ALSO carry
    // `p_obj`'s exact site across `__decorate_helper`, keeping `target.__meta__` and
    // unrelated `Widget` / `parent_` fields isolated while reopening true unsealed flows!
    let reopened_no_pta =
        assert_sparse_matches_dense(&m, &links, &base_cg, &NoAliasOracle, &unsealed);
    assert!(!reopened_no_pta.contains(packet_hook_call.index()));
    assert!(!reopened_no_pta.contains(meta_hook_call.index()));
    assert!(reopened_no_pta.contains(proto_hook_call.index()));
    assert!(reopened_no_pta.contains(widget_true_hook_call.index()));
    assert!(reopened_no_pta.contains(parent_true_hook_call.index()));

    // Under Rung-2 PTA (`0-CFA`-collapsed `__decorate_helper` across 200 prototypes):
    // `s ∈ dst_sites(target_param)` holds for every `p_obj`, keeping `target.__meta__` empty,
    // isolating `Widget` `this.id` from `this.cb`, keeping `steps_taken()` small & linear,
    // and matching `dense_reference_pta_unmodeled_reopened_calls` bit-for-bit!
    let pta_parts = analyze_with_links_and_roots(&m, &links, &base_cg, &PtaConfig::default(), None)
        .into_parts();
    let r2_oracle = Rung2AliasOracle::new(&m, pta_parts.tables, pta_parts.stats);
    let closed = r2_oracle
        .closed_dispatch()
        .expect("uncapped Rung-2 PTA must build ClosedDispatchIndex");
    assert_eq!(closed.status(), ClosedDispatchStatus::Converged);
    assert!(closed.steps_taken() > 0);
    assert!(
        closed.steps_taken() < 25_000,
        "expected field-sensitive site callables + s-in-dst_sites tautology to keep 200-proto 0-CFA steps linear, got {}",
        closed.steps_taken()
    );
    assert!(closed.is_call_closed(packet_m2_call));
    assert!(closed.is_call_closed(widget_ok_call));
    assert!(closed.is_call_closed(parent_ok_call));
    assert!(!closed.is_call_closed(proto_hook_call));
    assert!(!closed.is_call_closed(widget_true_hook_call));
    assert!(!closed.is_call_closed(parent_true_hook_call));

    let reopened_r2 =
        assert_sparse_matches_dense(&m, &links, &pta_parts.graph, &r2_oracle, &unsealed);
    assert!(!reopened_r2.contains(packet_hook_call.index()));
    assert!(!reopened_r2.contains(widget_false_hook_call.index()));
    assert!(!reopened_r2.contains(parent_false_hook_call.index()));
    assert!(!reopened_r2.contains(meta_hook_call.index()));
    assert!(reopened_r2.contains(proto_hook_call.index()));
    assert!(reopened_r2.contains(widget_true_hook_call.index()));
    assert!(reopened_r2.contains(parent_true_hook_call.index()));
}

#[test]
fn define_class_load_prototype_define_method_0cfa_decorate_isolation_and_soundness() {
    let mut m = Module::new();
    let cid = add_record_class(
        &mut m,
        "Lcom.app/class_proto_decorate;",
        "com.app/class_proto_decorate",
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );

    let hook_sym = m.sym.intern("hook");
    let proto_sym = m.sym.intern("prototype");
    let len_sym = m.sym.intern("length");
    let meta_sym = m.sym.intern("__meta__");
    let live_hook_sym = m.sym.intern("liveHook");
    let make_unsealed_sym = m.sym.intern("makeUnsealed");
    let render_sym = m.sym.intern("render");
    let update_sym = m.sym.intern("update");
    let cb_sym = m.sym.intern("cb");
    let other_sym = m.sym.intern("other");

    let (unsealed_ctor, b_uct, uct_p) =
        add_fn_in_class(&mut m, cid, "Unsealed", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m,
        b_uct,
        Op::Return {
            value: Some(uct_p[2]),
        },
    );

    let (clean_leaf, b_leaf, _) =
        add_fn_in_class(&mut m, cid, "clean_leaf", FunctionKind::Function, 0);
    let (_, clean_box) = mk_plain_obj(&mut m, b_leaf);
    emit_no_res(
        &mut m,
        b_leaf,
        Op::Return {
            value: Some(clean_box),
        },
    );

    // `make_unsealed()` allocates `new Unsealed()`, marks it unsealed via
    // `Object.defineProperty`, and returns the unsealed instance.
    let (make_unsealed_fn, b_mu, _) =
        add_fn_in_class(&mut m, cid, "make_unsealed", FunctionKind::Function, 0);
    let u_cls_in_mu = mk_class(&mut m, b_mu, unsealed_ctor, &[]);
    let (_, u_inst_mu) = emit_v(
        &mut m,
        b_mu,
        Op::Call {
            callee: u_cls_in_mu,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_object_define_property(&mut m, b_mu, u_inst_mu, "hook");
    emit_no_res(
        &mut m,
        b_mu,
        Op::Return {
            value: Some(u_inst_mu),
        },
    );

    // Clean decorator `clean_dec(target, key, desc)`: reads `target.__meta__` (never written on
    // any `Cls.prototype`), calls it, and invokes `.hook()` — must stay CLOSED!
    let (clean_dec_fn, b_cdec, cdec_p) =
        add_fn_in_class(&mut m, cid, "clean_dec", FunctionKind::Function, 3);
    let (_, meta_fn_v) = emit_v(
        &mut m,
        b_cdec,
        Op::LoadProp {
            object: cdec_p[3],
            name: meta_sym,
        },
    );
    let (_, meta_res_v) = emit_v(
        &mut m,
        b_cdec,
        Op::Call {
            callee: meta_fn_v,
            this: Some(cdec_p[3]),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, meta_hook_v) = emit_v(
        &mut m,
        b_cdec,
        Op::LoadProp {
            object: meta_res_v,
            name: hook_sym,
        },
    );
    let (clean_dec_meta_hook_call, _) = emit_v(
        &mut m,
        b_cdec,
        Op::Call {
            callee: meta_hook_v,
            this: Some(meta_res_v),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let cdec_undef = const_undef_v(&mut m, b_cdec);
    emit_no_res(
        &mut m,
        b_cdec,
        Op::Return {
            value: Some(cdec_undef),
        },
    );

    // Live decorator `live_dec(target, key, desc)`: reads `target.liveHook` (attached via
    // `DefineMethod` on `Cls_1.prototype`), invokes it, and calls `.hook()` — must REOPEN!
    let (live_dec_fn, b_ldec, ldec_p) =
        add_fn_in_class(&mut m, cid, "live_dec", FunctionKind::Function, 3);
    let (_, live_fn_v) = emit_v(
        &mut m,
        b_ldec,
        Op::LoadProp {
            object: ldec_p[3],
            name: live_hook_sym,
        },
    );
    let (_, live_res_v) = emit_v(
        &mut m,
        b_ldec,
        Op::Call {
            callee: live_fn_v,
            this: Some(ldec_p[3]),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, live_hook_v) = emit_v(
        &mut m,
        b_ldec,
        Op::LoadProp {
            object: live_res_v,
            name: hook_sym,
        },
    );
    let (live_dec_hook_call, _) = emit_v(
        &mut m,
        b_ldec,
        Op::Call {
            callee: live_hook_v,
            this: Some(live_res_v),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let ldec_undef = const_undef_v(&mut m, b_ldec);
    emit_no_res(
        &mut m,
        b_ldec,
        Op::Return {
            value: Some(ldec_undef),
        },
    );

    // Shared `0-CFA` TypeScript/ArkUI `__decorate(decorators, target, key, desc)`:
    // inspects `GetUnmappedArgs` + `LoadProp(args, "length")`, loads `d = decorators[0]`,
    // calls `d(target, key, desc)`, and returns `target`.
    let (decorate_fn, b_dec, dec_p) =
        add_fn_in_class(&mut m, cid, "__decorate", FunctionKind::Function, 4);
    let (_, unmapped_args) = emit_v(&mut m, b_dec, Op::GetUnmappedArgs);
    let _ = emit_v(
        &mut m,
        b_dec,
        Op::LoadProp {
            object: unmapped_args,
            name: len_sym,
        },
    );
    let zero_dec = const_num_v(&mut m, b_dec, 0.0);
    let (_, d_callee) = emit_v(
        &mut m,
        b_dec,
        Op::LoadPropIdx {
            object: dec_p[3],
            index: zero_dec,
        },
    );
    let _ = emit_v(
        &mut m,
        b_dec,
        Op::Call {
            callee: d_callee,
            this: None,
            args: vec![dec_p[4], dec_p[5], dec_p[6]],
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(
        &mut m,
        b_dec,
        Op::Return {
            value: Some(dec_p[4]),
        },
    );

    // Helper `attach_cb(o, fn_val)` mutating a parameter property (`o.cb = fn_val`)
    // to verify propagated `val_extra_sites` soundness on mutated formal parameters!
    let (attach_fn, b_att, att_p) =
        add_fn_in_class(&mut m, cid, "attach_cb", FunctionKind::Function, 2);
    emit_no_res(
        &mut m,
        b_att,
        Op::StoreProp {
            object: att_p[3],
            name: cb_sym,
            value: att_p[4],
        },
    );
    let att_undef = const_undef_v(&mut m, b_att);
    emit_no_res(
        &mut m,
        b_att,
        Op::Return {
            value: Some(att_undef),
        },
    );

    // Create 80 classes (`Cls_0 .. Cls_79`) with constructors + `render_i` / `update_i` methods.
    let mut class_defs = Vec::with_capacity(80);
    for idx in 0..80 {
        let ctor_name = format!("ClsCtor_{idx}");
        let (cfid, b_c, cp) =
            add_fn_in_class(&mut m, cid, &ctor_name, FunctionKind::Constructor, 0);
        emit_no_res(&mut m, b_c, Op::Return { value: Some(cp[2]) });

        let r_name = format!("cls_render_{idx}");
        let (rfid, b_r, _) = add_fn_in_class(&mut m, cid, &r_name, FunctionKind::Function, 0);
        let (_, r_box) = mk_plain_obj(&mut m, b_r);
        emit_no_res(&mut m, b_r, Op::Return { value: Some(r_box) });

        let u_name = format!("cls_update_{idx}");
        let (ufid, b_u, _) = add_fn_in_class(&mut m, cid, &u_name, FunctionKind::Function, 0);
        let u_num = const_num_v(&mut m, b_u, idx as f64);
        emit_no_res(&mut m, b_u, Op::Return { value: Some(u_num) });

        class_defs.push((cfid, rfid, ufid));
    }

    let (_, b_main, _) = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let (_, make_unsealed_clos) = mk_closure(&mut m, b_main, make_unsealed_fn, 0);
    let (_, clean_leaf_clos) = mk_closure(&mut m, b_main, clean_leaf, 0);
    let (_, decorate_clos) = mk_closure(&mut m, b_main, decorate_fn, 4);
    let (_, clean_dec_clos) = mk_closure(&mut m, b_main, clean_dec_fn, 3);
    let (_, live_dec_clos) = mk_closure(&mut m, b_main, live_dec_fn, 3);
    let (_, attach_clos) = mk_closure(&mut m, b_main, attach_fn, 2);
    let zero_main = const_num_v(&mut m, b_main, 0.0);
    let prop_key = const_str_v(&mut m, b_main, "field");
    let undef_main = const_undef_v(&mut m, b_main);

    let mut cls_vals = Vec::with_capacity(class_defs.len());
    for (idx, &(cfid, rfid, ufid)) in class_defs.iter().enumerate() {
        let cls_v = mk_class(&mut m, b_main, cfid, &[]);
        let (_, proto_v) = emit_v(
            &mut m,
            b_main,
            Op::LoadProp {
                object: cls_v,
                name: proto_sym,
            },
        );
        let (_, r_clos) = mk_closure(&mut m, b_main, rfid, 0);
        let (_, u_clos) = mk_closure(&mut m, b_main, ufid, 0);
        let _ = emit_v(
            &mut m,
            b_main,
            Op::DefineMethod {
                object: proto_v,
                name: render_sym,
                func: r_clos,
                length: 0,
            },
        );
        emit_no_res(
            &mut m,
            b_main,
            Op::StoreProp {
                object: proto_v,
                name: update_sym,
                value: u_clos,
            },
        );
        if idx == 0 {
            let _ = emit_v(
                &mut m,
                b_main,
                Op::DefineMethod {
                    object: proto_v,
                    name: make_unsealed_sym,
                    func: make_unsealed_clos,
                    length: 0,
                },
            );
        }
        if idx == 1 {
            let _ = emit_v(
                &mut m,
                b_main,
                Op::DefineMethod {
                    object: proto_v,
                    name: live_hook_sym,
                    func: make_unsealed_clos,
                    length: 0,
                },
            );
        }
        let (_, dec_arr) = mk_plain_arr(&mut m, b_main);
        let chosen_dec = if idx == 1 {
            live_dec_clos
        } else {
            clean_dec_clos
        };
        emit_no_res(
            &mut m,
            b_main,
            Op::StorePropIdx {
                object: dec_arr,
                index: zero_main,
                value: chosen_dec,
            },
        );
        let _ = emit_v(
            &mut m,
            b_main,
            Op::Call {
                callee: decorate_clos,
                this: None,
                args: vec![dec_arr, proto_v, prop_key, undef_main],
                kind: CallKind::Dynamic,
            },
        );
        cls_vals.push(cls_v);
    }

    // Prototype inheritance lookup on `new Cls_0().makeUnsealed().hook()` (must REOPEN)
    // vs `new Cls_2().render().hook()` (must stay CLOSED).
    let (_, inst_0) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: cls_vals[0],
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let (_, inst0_mu) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: inst_0,
            name: make_unsealed_sym,
        },
    );
    let (_, inst0_u) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: inst0_mu,
            this: Some(inst_0),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, inst0_hook) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: inst0_u,
            name: hook_sym,
        },
    );
    let (inst_proto_true_hook_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: inst0_hook,
            this: Some(inst0_u),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    let (_, inst_2) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: cls_vals[2],
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let (_, inst2_render) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: inst_2,
            name: render_sym,
        },
    );
    let (_, inst2_res) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: inst2_render,
            this: Some(inst_2),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, inst2_hook) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: inst2_res,
            name: hook_sym,
        },
    );
    let (inst_proto_clean_hook_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: inst2_hook,
            this: Some(inst2_res),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    // Mutated formal parameter `attach_cb(box, make_unsealed)`: `box.cb().hook()` must REOPEN
    // while `box.other().hook()` stays CLOSED!
    let (_, param_box) = mk_plain_obj(&mut m, b_main);
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreProp {
            object: param_box,
            name: other_sym,
            value: clean_leaf_clos,
        },
    );
    let _ = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: attach_clos,
            this: None,
            args: vec![param_box, make_unsealed_clos],
            kind: CallKind::Dynamic,
        },
    );
    let (_, box_cb_fn) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: param_box,
            name: cb_sym,
        },
    );
    let (_, box_cb_res) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: box_cb_fn,
            this: Some(param_box),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, box_cb_hook) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: box_cb_res,
            name: hook_sym,
        },
    );
    let (mutated_param_true_hook_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: box_cb_hook,
            this: Some(box_cb_res),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    let (_, box_other_fn) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: param_box,
            name: other_sym,
        },
    );
    let (_, box_other_res) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: box_other_fn,
            this: Some(param_box),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, box_other_hook) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: box_other_res,
            name: hook_sym,
        },
    );
    let (mutated_param_clean_hook_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: box_other_hook,
            this: Some(box_other_res),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    emit_no_res(&mut m, b_main, Op::Return { value: None });
    assert!(verify_module(&m).errors.is_empty());

    let links = ModuleLinkTable::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);
    let mut unsealed = FuncBitSet::new(m.functions.len());
    unsealed.set(unsealed_ctor.index());

    // 1. Differential equivalence & field-sensitive prototype isolation under `NoAliasOracle`.
    let reopened_no_pta =
        assert_sparse_matches_dense(&m, &links, &base_cg, &NoAliasOracle, &unsealed);
    assert!(!reopened_no_pta.contains(clean_dec_meta_hook_call.index()));
    assert!(!reopened_no_pta.contains(inst_proto_clean_hook_call.index()));
    assert!(!reopened_no_pta.contains(mutated_param_clean_hook_call.index()));
    assert!(reopened_no_pta.contains(live_dec_hook_call.index()));
    assert!(reopened_no_pta.contains(inst_proto_true_hook_call.index()));
    assert!(reopened_no_pta.contains(mutated_param_true_hook_call.index()));

    // 2. Differential equivalence & `ClosedDispatchIndex` convergence under `Rung2AliasOracle`
    // (where `LoadProp(%cls, "prototype")` has `Obj::Proto` stripped from `Rung2Tables`!).
    let pta_parts = analyze_with_links_and_roots(&m, &links, &base_cg, &PtaConfig::default(), None)
        .into_parts();
    let r2_oracle = Rung2AliasOracle::new(&m, pta_parts.tables, pta_parts.stats);
    let closed = r2_oracle
        .closed_dispatch()
        .expect("uncapped Rung-2 PTA must build ClosedDispatchIndex");
    assert_eq!(closed.status(), ClosedDispatchStatus::Converged);
    assert!(
        closed.steps_taken() < 15_000,
        "expected virtual prototype sites + propagated container sites to keep 0-CFA __decorate steps linear, got {}",
        closed.steps_taken()
    );
    assert!(!closed.is_call_closed(live_dec_hook_call));
    assert!(!closed.is_call_closed(inst_proto_true_hook_call));
    assert!(!closed.is_call_closed(mutated_param_true_hook_call));

    let reopened_r2 =
        assert_sparse_matches_dense(&m, &links, &pta_parts.graph, &r2_oracle, &unsealed);
    assert!(!reopened_r2.contains(clean_dec_meta_hook_call.index()));
    assert!(!reopened_r2.contains(inst_proto_clean_hook_call.index()));
    assert!(!reopened_r2.contains(mutated_param_clean_hook_call.index()));
    assert!(reopened_r2.contains(live_dec_hook_call.index()));
    assert!(reopened_r2.contains(inst_proto_true_hook_call.index()));
    assert!(reopened_r2.contains(mutated_param_true_hook_call.index()));
}

#[test]
fn correlated_for_in_and_object_assign_preserve_field_sensitivity_and_match_dense() {
    let mut m = Module::new();
    let cid = add_record_class(
        &mut m,
        "Lcom.app/correlated_for_in;",
        "com.app/correlated_for_in",
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );
    let hook_sym = m.sym.intern("hook");
    let clean_sym = m.sym.intern("clean");
    let hazard_sym = m.sym.intern("hazard");

    let (unsealed_ctor, b_uc, uc_p) =
        add_fn_in_class(&mut m, cid, "UnsealedCtor", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m,
        b_uc,
        Op::Return {
            value: Some(uc_p[2]),
        },
    );

    let (clean_box_fn, b_cb, _) =
        add_fn_in_class(&mut m, cid, "make_clean_box", FunctionKind::Function, 0);
    let (_, cbox) = mk_plain_obj(&mut m, b_cb);
    let (noop_fn, b_noop, _) = add_fn_in_class(&mut m, cid, "noop", FunctionKind::Function, 0);
    let noop_u = const_undef_v(&mut m, b_noop);
    emit_no_res(
        &mut m,
        b_noop,
        Op::Return {
            value: Some(noop_u),
        },
    );
    let (_, noop_clos) = mk_closure(&mut m, b_cb, noop_fn, 0);
    emit_no_res(
        &mut m,
        b_cb,
        Op::StoreProp {
            object: cbox,
            name: hook_sym,
            value: noop_clos,
        },
    );
    emit_no_res(&mut m, b_cb, Op::Return { value: Some(cbox) });

    let (hazard_box_fn, b_hb, _) =
        add_fn_in_class(&mut m, cid, "make_hazard_box", FunctionKind::Function, 0);
    let uc_cls_hb = mk_class(&mut m, b_hb, unsealed_ctor, &[]);
    let (_, uinst) = emit_v(
        &mut m,
        b_hb,
        Op::Call {
            callee: uc_cls_hb,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_object_define_property(&mut m, b_hb, uinst, "hook");
    emit_no_res(&mut m, b_hb, Op::Return { value: Some(uinst) });

    // Shared `0-CFA` `__assign_for_in(dst, src)`: `for (var p in src) dst[p] = src[p]; return dst;`
    let (for_in_copy_fn, b_fi, fi_p) =
        add_fn_in_class(&mut m, cid, "__assign_for_in", FunctionKind::Function, 2);
    let (_, prop_it) = emit_v(&mut m, b_fi, Op::GetPropIterator { obj: fi_p[4] });
    let (_, p_key) = emit_v(&mut m, b_fi, Op::NextPropName { iterator: prop_it });
    let (_, p_val) = emit_v(
        &mut m,
        b_fi,
        Op::LoadPropDyn {
            object: fi_p[4],
            key: p_key,
        },
    );
    emit_no_res(
        &mut m,
        b_fi,
        Op::StorePropDyn {
            object: fi_p[3],
            key: p_key,
            value: p_val,
        },
    );
    emit_no_res(
        &mut m,
        b_fi,
        Op::Return {
            value: Some(fi_p[3]),
        },
    );

    let (_, b_main, _) = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let (_, clean_fn_clos) = mk_closure(&mut m, b_main, clean_box_fn, 0);
    let (_, hazard_fn_clos) = mk_closure(&mut m, b_main, hazard_box_fn, 0);
    let (_, for_in_clos) = mk_closure(&mut m, b_main, for_in_copy_fn, 2);

    let (_, src_obj) = mk_plain_obj(&mut m, b_main);
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreProp {
            object: src_obj,
            name: clean_sym,
            value: clean_fn_clos,
        },
    );
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreProp {
            object: src_obj,
            name: hazard_sym,
            value: hazard_fn_clos,
        },
    );

    let (_, dst_for_in) = mk_plain_obj(&mut m, b_main);
    let _ = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: for_in_clos,
            this: None,
            args: vec![dst_for_in, src_obj],
            kind: CallKind::Dynamic,
        },
    );

    // `dst_for_in.clean().hook()` must remain CLOSED (not cross-polluted by `src_obj.hazard`),
    // whereas `dst_for_in.hazard().hook()` must REOPEN!
    let (_, c_callee) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: dst_for_in,
            name: clean_sym,
        },
    );
    let (_, c_res) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: c_callee,
            this: Some(dst_for_in),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, c_hook) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: c_res,
            name: hook_sym,
        },
    );
    let (clean_hook_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: c_hook,
            this: Some(c_res),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    let (_, h_callee) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: dst_for_in,
            name: hazard_sym,
        },
    );
    let (_, h_res) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: h_callee,
            this: Some(dst_for_in),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, h_hook) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: h_res,
            name: hook_sym,
        },
    );
    let (hazard_hook_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: h_hook,
            this: Some(h_res),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    emit_no_res(&mut m, b_main, Op::Return { value: None });
    assert!(verify_module(&m).errors.is_empty());

    let links = ModuleLinkTable::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);
    let mut unsealed = FuncBitSet::new(m.functions.len());
    unsealed.set(unsealed_ctor.index());

    let reopened_no_pta =
        assert_sparse_matches_dense(&m, &links, &base_cg, &NoAliasOracle, &unsealed);
    assert!(!reopened_no_pta.contains(clean_hook_call.index()));
    assert!(reopened_no_pta.contains(hazard_hook_call.index()));

    let pta_parts = analyze_with_links_and_roots(&m, &links, &base_cg, &PtaConfig::default(), None)
        .into_parts();
    let r2_oracle = Rung2AliasOracle::new(&m, pta_parts.tables, pta_parts.stats);
    let reopened_r2 =
        assert_sparse_matches_dense(&m, &links, &pta_parts.graph, &r2_oracle, &unsealed);
    assert!(!reopened_r2.contains(clean_hook_call.index()));
    assert!(reopened_r2.contains(hazard_hook_call.index()));
}

#[test]
fn affix_concat_and_sealed_enum_dyn_keys_preserve_field_sensitivity_and_match_dense() {
    let mut m = Module::new();
    let cid = add_record_class(
        &mut m,
        "Lcom.app/affix_enum_keys;",
        "com.app/affix_enum_keys",
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );
    let hook_sym = m.sym.intern("hook");
    let render_sym = m.sym.intern("render");
    let dunder_sym = m.sym.intern("__");
    let dunder_state_sym = m.sym.intern("__state");
    let ready_member_sym = m.sym.intern("READY");
    let on_ready_sym = m.sym.intern("onReady");

    let (unsealed_ctor, b_uc, uc_p) =
        add_fn_in_class(&mut m, cid, "Unsealed", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m,
        b_uc,
        Op::Return {
            value: Some(uc_p[2]),
        },
    );

    let (clean_box_fn, b_cb, _) =
        add_fn_in_class(&mut m, cid, "make_clean_box", FunctionKind::Function, 0);
    let (_, cbox) = mk_plain_obj(&mut m, b_cb);
    let (noop_fn, b_noop, _) = add_fn_in_class(&mut m, cid, "noop", FunctionKind::Function, 0);
    let noop_u = const_undef_v(&mut m, b_noop);
    emit_no_res(
        &mut m,
        b_noop,
        Op::Return {
            value: Some(noop_u),
        },
    );
    let (_, noop_clos) = mk_closure(&mut m, b_cb, noop_fn, 0);
    emit_no_res(
        &mut m,
        b_cb,
        Op::StoreProp {
            object: cbox,
            name: hook_sym,
            value: noop_clos,
        },
    );
    emit_no_res(&mut m, b_cb, Op::Return { value: Some(cbox) });

    let (hazard_box_fn, b_hb, _) =
        add_fn_in_class(&mut m, cid, "make_hazard_box", FunctionKind::Function, 0);
    let uc_cls_hb = mk_class(&mut m, b_hb, unsealed_ctor, &[]);
    let (_, uinst) = emit_v(
        &mut m,
        b_hb,
        Op::Call {
            callee: uc_cls_hb,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_object_define_property(&mut m, b_hb, uinst, "hook");
    emit_no_res(&mut m, b_hb, Op::Return { value: Some(uinst) });

    // Non-escaping decorator-style helper `attachPrefixed(target, prop, fn) { target["__" + prop] = fn; }`
    let (attach_fn, b_att, att_p) =
        add_fn_in_class(&mut m, cid, "attachPrefixed", FunctionKind::Function, 3);
    let dunder_cid = m.consts.intern(Const::String(dunder_sym));
    let (_, dunder_v) = emit_v(&mut m, b_att, Op::LoadConst(dunder_cid));
    let (_, prefixed_key) = emit_v(
        &mut m,
        b_att,
        Op::BinaryOp {
            op: BinOp::Add,
            lhs: dunder_v,
            rhs: att_p[4],
        },
    );
    emit_no_res(
        &mut m,
        b_att,
        Op::StorePropDyn {
            object: att_p[3],
            key: prefixed_key,
            value: att_p[5],
        },
    );
    emit_no_res(&mut m, b_att, Op::Return { value: None });

    let (_, b_main, main_p) =
        add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let obj_affix = main_p[3];
    let obj_enum = main_p[4];
    let ext_key = main_p[5];
    let (_, ev_enum) = mk_plain_obj(&mut m, b_main);
    let on_ready_cid = m.consts.intern(Const::String(on_ready_sym));
    let (_, on_ready_v) = emit_v(&mut m, b_main, Op::LoadConst(on_ready_cid));
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreProp {
            object: ev_enum,
            name: ready_member_sym,
            value: on_ready_v,
        },
    );

    let (_, clean_fn_clos) = mk_closure(&mut m, b_main, clean_box_fn, 0);
    let (_, hazard_fn_clos) = mk_closure(&mut m, b_main, hazard_box_fn, 0);
    let (_, attach_clos) = mk_closure(&mut m, b_main, attach_fn, 3);

    emit_no_res(
        &mut m,
        b_main,
        Op::StoreProp {
            object: obj_affix,
            name: render_sym,
            value: clean_fn_clos,
        },
    );
    let _ = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: attach_clos,
            this: None,
            args: vec![obj_affix, ext_key, hazard_fn_clos],
            kind: CallKind::Dynamic,
        },
    );

    emit_no_res(
        &mut m,
        b_main,
        Op::StoreProp {
            object: obj_enum,
            name: render_sym,
            value: clean_fn_clos,
        },
    );
    let (_, ev_key) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: ev_enum,
            name: ready_member_sym,
        },
    );
    emit_no_res(
        &mut m,
        b_main,
        Op::StorePropDyn {
            object: obj_enum,
            key: ev_key,
            value: hazard_fn_clos,
        },
    );

    // 1a. `obj_affix.render().hook()` -> clean (`"render"` does not match `"__*"`).
    let (_, render_cal_a) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: obj_affix,
            name: render_sym,
        },
    );
    let (_, render_res_a) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: render_cal_a,
            this: Some(obj_affix),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, r_hook_a) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: render_res_a,
            name: hook_sym,
        },
    );
    let (clean_affix_render_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: r_hook_a,
            this: Some(render_res_a),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    // 1b. `obj_enum.render().hook()` -> clean (`"render"` != `"onReady"`).
    let (_, render_cal_e) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: obj_enum,
            name: render_sym,
        },
    );
    let (_, render_res_e) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: render_cal_e,
            this: Some(obj_enum),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, r_hook_e) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: render_res_e,
            name: hook_sym,
        },
    );
    let (clean_enum_render_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: r_hook_e,
            this: Some(render_res_e),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    // 2. `obj_affix.__state().hook()` -> matches `Affix("__")`, must reopen!
    let (_, state_cal) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: obj_affix,
            name: dunder_state_sym,
        },
    );
    let (_, state_res) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: state_cal,
            this: Some(obj_affix),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, s_hook) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: state_res,
            name: hook_sym,
        },
    );
    let (affix_hazard_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: s_hook,
            this: Some(state_res),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    // 3. `obj_enum.onReady().hook()` -> matches sealed enum key `"onReady"`, must reopen!
    let (_, ready_cal) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: obj_enum,
            name: on_ready_sym,
        },
    );
    let (_, ready_res) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: ready_cal,
            this: Some(obj_enum),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, e_hook) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: ready_res,
            name: hook_sym,
        },
    );
    let (enum_hazard_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: e_hook,
            this: Some(ready_res),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    emit_no_res(&mut m, b_main, Op::Return { value: None });
    assert!(verify_module(&m).errors.is_empty());

    let links = ModuleLinkTable::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);
    let mut unsealed = FuncBitSet::new(m.functions.len());
    unsealed.set(unsealed_ctor.index());

    // Under `NoAliasOracle`: `"__" + extKey` isolates `obj_affix.render()` via `Affix("__")`.
    let reopened_no_pta =
        assert_sparse_matches_dense(&m, &links, &base_cg, &NoAliasOracle, &unsealed);
    assert!(!reopened_no_pta.contains(clean_affix_render_call.index()));
    assert!(reopened_no_pta.contains(affix_hazard_call.index()));
    assert!(reopened_no_pta.contains(enum_hazard_call.index()));

    // Under `Rung2AliasOracle` + `base_cg`: BOTH `Affix("__")` AND sealed `Ev.READY -> "onReady"`
    // resolve field-sensitively in `ReopenSolver`, keeping both `render()` calls closed!
    let pta_parts = analyze_with_links_and_roots(&m, &links, &base_cg, &PtaConfig::default(), None)
        .into_parts();
    let r2_oracle = Rung2AliasOracle::new(&m, pta_parts.tables, pta_parts.stats);
    let reopened_r2_base = assert_sparse_matches_dense(&m, &links, &base_cg, &r2_oracle, &unsealed);
    assert!(!reopened_r2_base.contains(clean_affix_render_call.index()));
    assert!(!reopened_r2_base.contains(clean_enum_render_call.index()));
    assert!(reopened_r2_base.contains(affix_hazard_call.index()));
    assert!(reopened_r2_base.contains(enum_hazard_call.index()));

    // Also verify exact sparse == dense equivalence with `pta_parts.graph`.
    let reopened_r2_pta_cg =
        assert_sparse_matches_dense(&m, &links, &pta_parts.graph, &r2_oracle, &unsealed);
    assert!(reopened_r2_pta_cg.contains(affix_hazard_call.index()));
    assert!(reopened_r2_pta_cg.contains(enum_hazard_call.index()));
}

// ── Independent Unbiased Field-Insensitive Conservative Superset Oracle ──────

#[derive(Clone, Default, PartialEq, Eq)]
struct FiOracleFacts {
    tainted: bool,
    inst_tainted: bool,
    cals: BTreeSet<(FuncId, bool)>,
    sites: BTreeSet<u32>,
}

impl FiOracleFacts {
    fn merge_from(&mut self, other: &Self) -> bool {
        let mut ch = false;
        if other.tainted && !self.tainted {
            self.tainted = true;
            ch = true;
        }
        if other.inst_tainted && !self.inst_tainted {
            self.inst_tainted = true;
            ch = true;
        }
        let prev_c = self.cals.len();
        self.cals.extend(other.cals.iter().copied());
        ch |= self.cals.len() != prev_c;
        let prev_s = self.sites.len();
        self.sites.extend(other.sites.iter().copied());
        ch |= self.sites.len() != prev_s;
        ch
    }
}

/// Self-contained (`~110`-line) zero-pruning field-insensitive conservative superset
/// oracle that shares **no** pruning cones, batching structures, or field classifiers
/// with `param_flow.rs` or `DenseSiteState`.
fn independent_field_insensitive_reopened_oracle(
    m: &Module,
    links: &ModuleLinkTable,
    cg: &CallGraph,
    unsealed_ctors: &FuncBitSet,
) -> BitSet {
    let n_vals = m.values.len();
    let n_insts = m.insts.len();
    let n_funcs = m.functions.len();
    let mut vals = vec![FiOracleFacts::default(); n_vals];
    let mut heap = vec![FiOracleFacts::default(); n_insts];
    let mut global_heap = FiOracleFacts::default();
    let mut lex_slots: BTreeMap<(ClassId, u16), FiOracleFacts> = BTreeMap::new();
    let mut patch_lex = FiOracleFacts::default();
    let mut mod_slots: BTreeMap<ModuleSlotRef, FiOracleFacts> = BTreeMap::new();
    let mut func_rets = vec![FiOracleFacts::default(); n_funcs];
    let mut func_excess = vec![FiOracleFacts::default(); n_funcs];
    let mut reopened = BitSet::new(n_insts);

    // Give every value-producing instruction (plus each formal/exception param) its own
    // abstract heap cell `0 .. n_insts + n_vals`, collapsing all properties/elements
    // on a cell into a single field-insensitive summary.
    let total_cells = n_insts + n_vals;
    heap.resize_with(total_cells, FiOracleFacts::default);
    for (vi, vdata) in m.values.iter().enumerate() {
        match vdata.def {
            ValueDef::Inst(di) => {
                let op = &m.insts[di.index()].op;
                if !matches!(
                    op,
                    Op::LoadConst(_)
                        | Op::UnaryOp { .. }
                        | Op::BinaryOp { .. }
                        | Op::Compare { .. }
                ) {
                    vals[vi].sites.insert(di.raw());
                }
                if let Op::DefineFunc { body, .. } = op {
                    vals[vi].cals.insert((*body, false));
                } else if let Op::DefineClass(cls) | Op::DefineSendableClass(cls) = op {
                    vals[vi].cals.insert((cls.ctor, false));
                } else if let Op::LoadConst(cid) = op
                    && let Some(ConstView::MethodRef { func, .. }) = m.consts.get(*cid)
                {
                    vals[vi].cals.insert((func, false));
                } else if matches!(op, Op::LoadGlobalObject | Op::TryGetGlobal { .. }) {
                    vals[vi].sites.insert((n_insts + vi) as u32);
                }
            }
            ValueDef::Param(_) | ValueDef::ExceptionParam(_) => {
                vals[vi].sites.insert((n_insts + vi) as u32);
            }
            ValueDef::Const(cid) => {
                if let Some(ConstView::MethodRef { func, .. }) = m.consts.get(cid) {
                    vals[vi].cals.insert((func, false));
                }
            }
        }
    }
    for (fi, fd) in m.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        if !fd.is_bodyless() && cg.callers_of(fid).is_empty() && fd.role != FuncRole::ModuleInit {
            for &pv in &fd.params {
                vals[pv.index()].tainted = true;
            }
        }
    }

    let write_to_holder = |holder: ValueId,
                           payload: &FiOracleFacts,
                           vals: &[FiOracleFacts],
                           heap: &mut [FiOracleFacts],
                           gheap: &mut FiOracleFacts|
     -> bool {
        let mut ch = false;
        for &sid in &vals[holder.index()].sites {
            ch |= heap[sid as usize].merge_from(payload);
        }
        if vals[holder.index()].tainted {
            ch |= gheap.merge_from(payload);
        }
        ch
    };
    let read_from_holder = |holder: ValueId,
                            vals: &[FiOracleFacts],
                            heap: &[FiOracleFacts],
                            gheap: &FiOracleFacts|
     -> FiOracleFacts {
        let mut out = FiOracleFacts::default();
        if vals[holder.index()].tainted || vals[holder.index()].inst_tainted {
            out.tainted = true;
        }
        if vals[holder.index()].tainted {
            let _ = out.merge_from(gheap);
        }
        for &sid in &vals[holder.index()].sites {
            let _ = out.merge_from(&heap[sid as usize]);
        }
        out
    };

    let mut method_refs = Vec::new();
    for _round in 0..512 {
        let mut ch = false;
        for (fi, fd) in m.functions.iter().enumerate() {
            let cid = fd.class_id;
            for &b in &fd.blocks {
                let Some(bb) = m.block(b) else { continue };
                for &iid in &bb.insts {
                    let inst = &m.insts[iid.index()];
                    let res = inst.result;
                    match &inst.op {
                        Op::Mov { src }
                        | Op::ThrowUndefinedIfHole { value: src, .. }
                        | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                            if let Some(r) = res {
                                let sf = vals[src.index()].clone();
                                ch |= vals[r.index()].merge_from(&sf);
                            }
                        }
                        Op::Phi { entries } => {
                            if let Some(r) = res {
                                for e in entries {
                                    let sf = vals[e.value.index()].clone();
                                    ch |= vals[r.index()].merge_from(&sf);
                                }
                            }
                        }
                        Op::AllocClosure { func } => {
                            if let Some(r) = res {
                                let fc = vals[func.index()].cals.clone();
                                for cal in fc {
                                    ch |= vals[r.index()].cals.insert(cal);
                                }
                            }
                        }
                        Op::AllocObject { shape }
                        | Op::AllocArray {
                            shape: Some(shape), ..
                        } => {
                            if let Some(r) = res {
                                method_refs.clear();
                                m.consts.collect_method_refs(*shape, &mut method_refs);
                                let mut lit = FiOracleFacts::default();
                                for &mf in &method_refs {
                                    lit.cals.insert((mf, false));
                                }
                                ch |= write_to_holder(r, &lit, &vals, &mut heap, &mut global_heap);
                            }
                        }
                        Op::LoadGlobalObject => {
                            if res.is_some() {
                                let gf = global_heap.clone();
                                ch |= heap[iid.index()].merge_from(&gf);
                            }
                        }
                        Op::StoreGlobal { value, .. }
                        | Op::StoreGlobalRecord { value, .. }
                        | Op::TryStoreGlobal { value, .. } => {
                            let vf = vals[value.index()].clone();
                            ch |= global_heap.merge_from(&vf);
                        }
                        Op::TryGetGlobal { name, .. } => {
                            if let Some(r) = res {
                                let s = m.sym.resolve(*name).unwrap_or("");
                                if !matches!(
                                    s,
                                    "Object"
                                        | "Reflect"
                                        | "Function"
                                        | "Array"
                                        | "undefined"
                                        | "NaN"
                                        | "Infinity"
                                ) {
                                    let gf = global_heap.clone();
                                    ch |= vals[r.index()].merge_from(&gf);
                                }
                            }
                        }
                        Op::PutLexVar {
                            slot, value, kind, ..
                        } => {
                            let vf = vals[value.index()].clone();
                            ch |= lex_slots.entry((cid, *slot)).or_default().merge_from(&vf);
                            if *kind == LexEnvKind::Patch {
                                ch |= patch_lex.merge_from(&vf);
                            }
                        }
                        Op::GetLexVar { slot, kind, .. } => {
                            if let Some(r) = res {
                                if let Some(lf) = lex_slots.get(&(cid, *slot)).cloned() {
                                    ch |= vals[r.index()].merge_from(&lf);
                                }
                                if *kind == LexEnvKind::Patch {
                                    ch |= vals[r.index()].merge_from(&patch_lex);
                                }
                            }
                        }
                        Op::GetModuleNamespace { index } => {
                            if let Some(r) = res
                                && let Some(root_ncid) = links.namespace_target(cid, *index)
                            {
                                let mut ns_wl = vec![root_ncid];
                                let mut seen_ns = BTreeSet::new();
                                let mut ns_facts = FiOracleFacts::default();
                                while let Some(ncid) = ns_wl.pop() {
                                    if !seen_ns.insert(ncid) {
                                        continue;
                                    }
                                    if let Some(exps) = links.namespace_exports(ncid) {
                                        for &sr in exps.values().flatten() {
                                            if let Some(mf) = mod_slots.get(&sr) {
                                                let _ = ns_facts.merge_from(mf);
                                            }
                                        }
                                    }
                                    if let Some(subs) = links.namespace_submodules(ncid) {
                                        for &sub_cid in subs.values().flatten() {
                                            ns_wl.push(sub_cid);
                                        }
                                    }
                                }
                                ch |= write_to_holder(
                                    r,
                                    &ns_facts,
                                    &vals,
                                    &mut heap,
                                    &mut global_heap,
                                );
                            }
                        }
                        Op::StoreModuleVar { index, value } => {
                            let vf = vals[value.index()].clone();
                            ch |= mod_slots
                                .entry(ModuleSlotRef {
                                    class_id: cid,
                                    slot: *index,
                                })
                                .or_default()
                                .merge_from(&vf);
                        }
                        Op::LoadModuleVar { index, kind } => {
                            if let Some(r) = res {
                                if kind.is_local() {
                                    if let Some(mf) = mod_slots
                                        .get(&ModuleSlotRef {
                                            class_id: cid,
                                            slot: *index,
                                        })
                                        .cloned()
                                    {
                                        ch |= vals[r.index()].merge_from(&mf);
                                    }
                                } else if let Some(ext) = links.external_load(cid, *index) {
                                    for &sr in &ext.slots {
                                        if let Some(mf) = mod_slots.get(&sr).cloned() {
                                            ch |= vals[r.index()].merge_from(&mf);
                                        }
                                    }
                                }
                            }
                        }
                        Op::StoreProp { object, value, .. }
                        | Op::StoreOwnPropName { object, value, .. }
                        | Op::StorePropIdx { object, value, .. }
                        | Op::StoreOwnPropIdx { object, value, .. }
                        | Op::StorePropDyn { object, value, .. }
                        | Op::StoreOwnPropDyn { object, value, .. }
                        | Op::DefineMethod {
                            object,
                            func: value,
                            ..
                        } => {
                            let vf = vals[value.index()].clone();
                            let is_g = matches!(
                                m.value(*object).map(|v| v.def),
                                Some(ValueDef::Inst(di)) if matches!(m.inst(di).map(|i| &i.op), Some(Op::LoadGlobalObject))
                            );
                            if is_g {
                                ch |= global_heap.merge_from(&vf);
                            }
                            ch |= write_to_holder(*object, &vf, &vals, &mut heap, &mut global_heap);
                        }
                        Op::CopyDataProps { dst, src }
                        | Op::ArraySpread { dst, src, .. }
                        | Op::SetObjectWithProto {
                            obj: dst,
                            proto: src,
                        } => {
                            let sf = read_from_holder(*src, &vals, &heap, &global_heap);
                            ch |= write_to_holder(*dst, &sf, &vals, &mut heap, &mut global_heap);
                        }
                        Op::CreateObjectWithExcludedKeys { obj, .. } => {
                            if let Some(r) = res {
                                let sf = read_from_holder(*obj, &vals, &heap, &global_heap);
                                ch |= write_to_holder(r, &sf, &vals, &mut heap, &mut global_heap);
                            }
                        }
                        Op::LoadProp { object, .. }
                        | Op::LoadPropIdx { object, .. }
                        | Op::LoadPropDyn { object, .. }
                        | Op::LoadSuper {
                            this_value: object, ..
                        } => {
                            if let Some(r) = res {
                                let is_g = matches!(
                                    m.value(*object).map(|v| v.def),
                                    Some(ValueDef::Inst(di)) if matches!(m.inst(di).map(|i| &i.op), Some(Op::LoadGlobalObject))
                                );
                                if is_g {
                                    let gf = global_heap.clone();
                                    ch |= vals[r.index()].merge_from(&gf);
                                }
                                let lf = read_from_holder(*object, &vals, &heap, &global_heap);
                                ch |= vals[r.index()].merge_from(&lf);
                            }
                        }
                        Op::GetUnmappedArgs | Op::CopyRestArgs { .. } => {
                            if let Some(r) = res {
                                let ex = func_excess[fi].clone();
                                ch |= write_to_holder(r, &ex, &vals, &mut heap, &mut global_heap);
                            }
                        }
                        Op::Return { value: Some(rv) } | Op::AsyncResolve { value: rv, .. } => {
                            let rf = vals[rv.index()].clone();
                            ch |= func_rets[fi].merge_from(&rf);
                        }
                        Op::Call {
                            callee,
                            this,
                            args,
                            kind,
                        } => {
                            let prop_m = match m.value(*callee).map(|v| v.def) {
                                Some(ValueDef::Inst(li)) => match &m.insts[li.index()].op {
                                    Op::LoadProp { object, name } => {
                                        Some((*object, m.sym.resolve(*name).unwrap_or("")))
                                    }
                                    _ => None,
                                },
                                _ => None,
                            };
                            let mut targets = vals[callee.index()].cals.clone();
                            for &cf in cg.callees_of_call_at(iid) {
                                if !targets.contains(&(cf, true)) {
                                    targets.insert((cf, false));
                                }
                            }
                            if vals[callee.index()].tainted {
                                reopened.set(iid.index());
                                if let Some(r) = res
                                    && !vals[r.index()].tainted
                                {
                                    vals[r.index()].tainted = true;
                                    ch = true;
                                }
                            }
                            if matches!(kind, CallKind::New | CallKind::NewSpread)
                                && let Some(r) = res
                            {
                                let ctor_props =
                                    read_from_holder(*callee, &vals, &heap, &global_heap);
                                for psid in ctor_props.sites {
                                    ch |= vals[r.index()].sites.insert(psid);
                                }
                                let incomplete_new =
                                    !cg.edge_at(iid).is_some_and(|e| e.resolution_complete);
                                let hits_unsealed = incomplete_new
                                    || targets
                                        .iter()
                                        .any(|&(cf, _)| unsealed_ctors.get(cf.index()));
                                if hits_unsealed && !vals[r.index()].inst_tainted {
                                    vals[r.index()].inst_tainted = true;
                                    ch = true;
                                }
                            }
                            // Reflective `.bind` / `.call` / `.apply` / `Reflect.*` / `Object.assign` / Array mutators
                            if let Some((fn_obj, mname)) = prop_m {
                                match mname {
                                    "bind" => {
                                        if let Some(r) = res
                                            && let Some(t) = *this
                                        {
                                            if vals[t.index()].tainted {
                                                reopened.set(iid.index());
                                                ch |= !vals[r.index()].tainted;
                                                vals[r.index()].tainted = true;
                                            }
                                            let tc = vals[t.index()].cals.clone();
                                            for (cf, _) in tc {
                                                ch |= vals[r.index()].cals.insert((cf, true));
                                                if let Some(cfd) = m.func(cf) {
                                                    for &a in args {
                                                        let af = vals[a.index()].clone();
                                                        for &pv in &cfd.params {
                                                            ch |= vals[pv.index()].merge_from(&af);
                                                        }
                                                        ch |=
                                                            func_excess[cf.index()].merge_from(&af);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    "call" | "apply" | "construct" => {
                                        let is_reflect = matches!(
                                            m.value(fn_obj).map(|v| v.def),
                                            Some(ValueDef::Inst(gi))
                                                if matches!(
                                                    &m.insts[gi.index()].op,
                                                    Op::TryGetGlobal { name, .. }
                                                        if m.sym.resolve(*name) == Some("Reflect")
                                                )
                                        );
                                        let target_v = if mname == "construct" || is_reflect {
                                            args.first().copied()
                                        } else {
                                            *this
                                        };
                                        if let Some(tv) = target_v {
                                            if vals[tv.index()].tainted {
                                                reopened.set(iid.index());
                                                if let Some(r) = res {
                                                    ch |= !vals[r.index()].tainted;
                                                    vals[r.index()].tainted = true;
                                                }
                                            }
                                            let rtargets = vals[tv.index()].cals.clone();
                                            let mut merged_arg = FiOracleFacts::default();
                                            if mname == "apply" || mname == "construct" {
                                                let arr_opt = if mname == "construct" {
                                                    args.get(1).copied()
                                                } else if is_reflect {
                                                    args.get(2).copied()
                                                } else {
                                                    args.get(1).copied()
                                                };
                                                if let Some(arr) = arr_opt {
                                                    if vals[arr.index()].tainted {
                                                        reopened.set(iid.index());
                                                    }
                                                    let unpacked = read_from_holder(
                                                        arr,
                                                        &vals,
                                                        &heap,
                                                        &global_heap,
                                                    );
                                                    let _ = merged_arg.merge_from(&unpacked);
                                                }
                                                if mname == "apply"
                                                    && let Some(ta) = if is_reflect {
                                                        args.get(1).copied()
                                                    } else {
                                                        args.first().copied()
                                                    }
                                                {
                                                    let _ =
                                                        merged_arg.merge_from(&vals[ta.index()]);
                                                }
                                            } else {
                                                for &a in args {
                                                    let _ = merged_arg.merge_from(&vals[a.index()]);
                                                }
                                            }
                                            if mname == "construct"
                                                && let Some(r) = res
                                            {
                                                let ctor_props = read_from_holder(
                                                    tv,
                                                    &vals,
                                                    &heap,
                                                    &global_heap,
                                                );
                                                for psid in ctor_props.sites {
                                                    ch |= vals[r.index()].sites.insert(psid);
                                                }
                                            }
                                            for (cf, _) in rtargets {
                                                if mname == "construct"
                                                    && unsealed_ctors.get(cf.index())
                                                    && let Some(r) = res
                                                    && !vals[r.index()].inst_tainted
                                                {
                                                    vals[r.index()].inst_tainted = true;
                                                    ch = true;
                                                }
                                                if let Some(cfd) = m.func(cf) {
                                                    for &pv in &cfd.params {
                                                        ch |= vals[pv.index()]
                                                            .merge_from(&merged_arg);
                                                    }
                                                }
                                                ch |=
                                                    func_excess[cf.index()].merge_from(&merged_arg);
                                                if mname != "construct"
                                                    && let Some(r) = res
                                                {
                                                    let rf = func_rets[cf.index()].clone();
                                                    ch |= vals[r.index()].merge_from(&rf);
                                                }
                                            }
                                        }
                                    }
                                    "assign" => {
                                        if *kind == CallKind::Apply {
                                            reopened.set(iid.index());
                                            let mut sp = FiOracleFacts::default();
                                            for &a in args {
                                                let unpacked =
                                                    read_from_holder(a, &vals, &heap, &global_heap);
                                                for sid in unpacked.sites.clone() {
                                                    let _ = sp.merge_from(&heap[sid as usize]);
                                                }
                                                let _ = sp.merge_from(&unpacked);
                                            }
                                            ch |= global_heap.merge_from(&sp);
                                            for cell in &mut heap {
                                                ch |= cell.merge_from(&sp);
                                            }
                                            if let Some(r) = res {
                                                ch |= write_to_holder(
                                                    r,
                                                    &sp,
                                                    &vals,
                                                    &mut heap,
                                                    &mut global_heap,
                                                );
                                            }
                                        } else if let Some(&dst) = args.first() {
                                            for &src in args.iter().skip(1) {
                                                let sf = read_from_holder(
                                                    src,
                                                    &vals,
                                                    &heap,
                                                    &global_heap,
                                                );
                                                ch |= write_to_holder(
                                                    dst,
                                                    &sf,
                                                    &vals,
                                                    &mut heap,
                                                    &mut global_heap,
                                                );
                                                if let Some(r) = res {
                                                    ch |= write_to_holder(
                                                        r,
                                                        &sf,
                                                        &vals,
                                                        &mut heap,
                                                        &mut global_heap,
                                                    );
                                                }
                                            }
                                            if let Some(r) = res {
                                                let df = vals[dst.index()].clone();
                                                ch |= vals[r.index()].merge_from(&df);
                                            }
                                        }
                                    }
                                    "push" | "unshift" | "splice" => {
                                        if let Some(t) = *this {
                                            for &a in args {
                                                let mut af = vals[a.index()].clone();
                                                if *kind == CallKind::Apply {
                                                    let u = read_from_holder(
                                                        a,
                                                        &vals,
                                                        &heap,
                                                        &global_heap,
                                                    );
                                                    let _ = af.merge_from(&u);
                                                }
                                                ch |= write_to_holder(
                                                    t,
                                                    &af,
                                                    &vals,
                                                    &mut heap,
                                                    &mut global_heap,
                                                );
                                            }
                                            if mname == "splice"
                                                && let Some(r) = res
                                            {
                                                let tf =
                                                    read_from_holder(t, &vals, &heap, &global_heap);
                                                ch |= write_to_holder(
                                                    r,
                                                    &tf,
                                                    &vals,
                                                    &mut heap,
                                                    &mut global_heap,
                                                );
                                            }
                                        }
                                    }
                                    "slice" | "concat" => {
                                        if let Some(r) = res {
                                            if let Some(t) = *this {
                                                let tf =
                                                    read_from_holder(t, &vals, &heap, &global_heap);
                                                ch |= write_to_holder(
                                                    r,
                                                    &tf,
                                                    &vals,
                                                    &mut heap,
                                                    &mut global_heap,
                                                );
                                            }
                                            for &a in args {
                                                let mut af = vals[a.index()].clone();
                                                let u =
                                                    read_from_holder(a, &vals, &heap, &global_heap);
                                                let _ = af.merge_from(&u);
                                                ch |= write_to_holder(
                                                    r,
                                                    &af,
                                                    &vals,
                                                    &mut heap,
                                                    &mut global_heap,
                                                );
                                            }
                                        }
                                    }
                                    "pop" | "shift" => {
                                        if let Some(r) = res
                                            && let Some(t) = *this
                                        {
                                            let tf =
                                                read_from_holder(t, &vals, &heap, &global_heap);
                                            ch |= vals[r.index()].merge_from(&tf);
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            // Direct / spread / super argument & return propagation
                            let is_sp = matches!(
                                kind,
                                CallKind::Apply | CallKind::NewSpread | CallKind::SuperSpread
                            );
                            let mut spread_union = FiOracleFacts::default();
                            if is_sp {
                                for &a in args {
                                    if vals[a.index()].tainted {
                                        reopened.set(iid.index());
                                    }
                                    let _ = spread_union.merge_from(&vals[a.index()]);
                                    let unpacked = read_from_holder(a, &vals, &heap, &global_heap);
                                    let _ = spread_union.merge_from(&unpacked);
                                }
                            }
                            let eff_this = this.or_else(|| {
                                matches!(
                                    kind,
                                    CallKind::Super
                                        | CallKind::SuperSpread
                                        | CallKind::SuperForwardAllArgs
                                )
                                .then(|| m.functions[fi].params.get(2).copied())
                                .flatten()
                            });
                            for (cf, is_bound) in targets {
                                let Some(cfd) = m.func(cf) else { continue };
                                let over_approx_callee = cfd.params.len() < 3;
                                if let Some(t) = eff_this
                                    && !is_bound
                                {
                                    let tf = vals[t.index()].clone();
                                    if over_approx_callee {
                                        for &tpv in &cfd.params {
                                            ch |= vals[tpv.index()].merge_from(&tf);
                                        }
                                    } else if let Some(&tp) = cfd.params.get(2) {
                                        ch |= vals[tp.index()].merge_from(&tf);
                                    }
                                }
                                if *kind == CallKind::SuperForwardAllArgs {
                                    for &cpv in &m.functions[fi].params {
                                        let pf = vals[cpv.index()].clone();
                                        for &tpv in &cfd.params {
                                            ch |= vals[tpv.index()].merge_from(&pf);
                                        }
                                        ch |= func_excess[cf.index()].merge_from(&pf);
                                    }
                                    let exf = func_excess[fi].clone();
                                    for &tpv in &cfd.params {
                                        ch |= vals[tpv.index()].merge_from(&exf);
                                    }
                                    ch |= func_excess[cf.index()].merge_from(&exf);
                                } else if is_sp {
                                    let skip_n = if over_approx_callee { 0 } else { 3 };
                                    for &tpv in cfd.params.iter().skip(skip_n) {
                                        ch |= vals[tpv.index()].merge_from(&spread_union);
                                    }
                                    ch |= func_excess[cf.index()].merge_from(&spread_union);
                                } else if is_bound || over_approx_callee {
                                    let skip_n = if over_approx_callee { 0 } else { 3 };
                                    for &a in args {
                                        let af = vals[a.index()].clone();
                                        for &tpv in cfd.params.iter().skip(skip_n) {
                                            ch |= vals[tpv.index()].merge_from(&af);
                                        }
                                        ch |= func_excess[cf.index()].merge_from(&af);
                                    }
                                } else {
                                    for (k, &a) in args.iter().enumerate() {
                                        let af = vals[a.index()].clone();
                                        if let Some(&tpv) = cfd.params.get(3 + k) {
                                            ch |= vals[tpv.index()].merge_from(&af);
                                        }
                                        ch |= func_excess[cf.index()].merge_from(&af);
                                    }
                                }
                                if let Some(r) = res
                                    && !matches!(kind, CallKind::New | CallKind::NewSpread)
                                {
                                    let rf = func_rets[cf.index()].clone();
                                    ch |= vals[r.index()].merge_from(&rf);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        if !ch {
            break;
        }
    }
    reopened
}

fn assert_sparse_sound_against_fi_oracle(
    m: &Module,
    links: &ModuleLinkTable,
    cg: &CallGraph,
    unsealed_ctors: &FuncBitSet,
    expect_exact_equality: bool,
) -> BitSet {
    let sparse = assert_sparse_matches_dense(m, links, cg, &NoAliasOracle, unsealed_ctors);
    let fi_oracle = independent_field_insensitive_reopened_oracle(m, links, cg, unsealed_ctors);
    for iid_idx in sparse.iter_ones() {
        assert!(
            fi_oracle.contains(iid_idx),
            "sparse solver reopened InstId({iid_idx}) outside independent field-insensitive superset"
        );
    }
    if expect_exact_equality {
        assert_eq!(
            sparse, fi_oracle,
            "non-field-isolated taint scenario must exactly equal independent field-insensitive oracle"
        );
    }
    sparse
}

// ── Reflective Dispatch, Heritage Memo, & Sparse Batch Lane Regressions ──────

#[test]
fn user_defined_call_and_apply_named_methods_propagate_cg_callees_and_reopen() {
    for with_clean_sibling in [false, true] {
        let mut m = Module::new();
        let cid = add_record_class(
            &mut m,
            "Lcom.app/custom_call_methods;",
            "com.app/custom_call_methods",
            EsModule {
                imports: Vec::new(),
                exports: Vec::new(),
                module_requests: Vec::new(),
            },
        );
        let (unsealed_ctor, b_uct, uct_p) =
            add_fn_in_class(&mut m, cid, "Unsealed", FunctionKind::Constructor, 0);
        emit_no_res(
            &mut m,
            b_uct,
            Op::Return {
                value: Some(uct_p[2]),
            },
        );
        let (inv_ctor, b_ict, ict_p) =
            add_fn_in_class(&mut m, cid, "CustomInvoker", FunctionKind::Constructor, 0);
        emit_no_res(
            &mut m,
            b_ict,
            Op::Return {
                value: Some(ict_p[2]),
            },
        );
        let (clean_fn, b_cf, _) =
            add_fn_in_class(&mut m, cid, "clean_fn", FunctionKind::Function, 0);
        let c1 = const_num_v(&mut m, b_cf, 1.0);
        emit_no_res(&mut m, b_cf, Op::Return { value: Some(c1) });

        // User-defined methods literally named `"call"` and `"apply"`: `call(x) { return x(); }`.
        let (custom_call_m, b_ccm, ccm_p) =
            add_fn_in_class(&mut m, cid, "call", FunctionKind::Function, 1);
        let (inner_call_x, r_cx) = emit_v(
            &mut m,
            b_ccm,
            Op::Call {
                callee: ccm_p[3],
                this: None,
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        emit_no_res(&mut m, b_ccm, Op::Return { value: Some(r_cx) });

        let (custom_apply_m, b_cam, cam_p) =
            add_fn_in_class(&mut m, cid, "apply", FunctionKind::Function, 1);
        let (inner_apply_x, r_ax) = emit_v(
            &mut m,
            b_cam,
            Op::Call {
                callee: cam_p[3],
                this: None,
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        emit_no_res(&mut m, b_cam, Op::Return { value: Some(r_ax) });

        let mut methods = vec![
            ("call", custom_call_m, FunctionKind::Function, false),
            ("apply", custom_apply_m, FunctionKind::Function, false),
        ];
        let mut clean_sibling_call = None;
        let mut safe_m_opt = None;
        if with_clean_sibling {
            let (safe_m, b_sm, sm_p) =
                add_fn_in_class(&mut m, cid, "safe", FunctionKind::Function, 1);
            let (sc, sr) = emit_v(
                &mut m,
                b_sm,
                Op::Call {
                    callee: sm_p[3],
                    this: None,
                    args: Vec::new(),
                    kind: CallKind::Dynamic,
                },
            );
            emit_no_res(&mut m, b_sm, Op::Return { value: Some(sr) });
            methods.push(("safe", safe_m, FunctionKind::Function, false));
            clean_sibling_call = Some(sc);
            safe_m_opt = Some(safe_m);
        }

        let (_, b_main, _) = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
        let u_cls = mk_class(&mut m, b_main, unsealed_ctor, &[]);
        let (_, u_inst) = emit_v(
            &mut m,
            b_main,
            Op::Call {
                callee: u_cls,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        emit_object_define_property(&mut m, b_main, u_inst, "hook");
        let hook_sym = m.sym.intern("hook");
        let (_, tainted_cb) = emit_v(
            &mut m,
            b_main,
            Op::LoadProp {
                object: u_inst,
                name: hook_sym,
            },
        );

        let inv_cls = mk_class(&mut m, b_main, inv_ctor, &methods);
        let (_, inv) = emit_v(
            &mut m,
            b_main,
            Op::Call {
                callee: inv_cls,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let (_, clean_clos) = mk_closure(&mut m, b_main, clean_fn, 0);
        let call_sym = m.sym.intern("call");
        let apply_sym = m.sym.intern("apply");

        // Clean calls establish initial closed provenance `[clean_fn]` on `x` if un-reopened.
        let (_, m_call_0) = emit_v(
            &mut m,
            b_main,
            Op::LoadProp {
                object: inv,
                name: call_sym,
            },
        );
        let _ = emit_v(
            &mut m,
            b_main,
            Op::Call {
                callee: m_call_0,
                this: Some(inv),
                args: vec![clean_clos],
                kind: CallKind::Dynamic,
            },
        );
        // Tainted calls through user-defined `.call(tainted_cb)` and `.apply(tainted_cb)`.
        let (_, m_call_1) = emit_v(
            &mut m,
            b_main,
            Op::LoadProp {
                object: inv,
                name: call_sym,
            },
        );
        let _ = emit_v(
            &mut m,
            b_main,
            Op::Call {
                callee: m_call_1,
                this: Some(inv),
                args: vec![tainted_cb],
                kind: CallKind::Dynamic,
            },
        );
        let (_, m_apply_0) = emit_v(
            &mut m,
            b_main,
            Op::LoadProp {
                object: inv,
                name: apply_sym,
            },
        );
        let _ = emit_v(
            &mut m,
            b_main,
            Op::Call {
                callee: m_apply_0,
                this: Some(inv),
                args: vec![clean_clos],
                kind: CallKind::Dynamic,
            },
        );
        let (_, m_apply_1) = emit_v(
            &mut m,
            b_main,
            Op::LoadProp {
                object: inv,
                name: apply_sym,
            },
        );
        let _ = emit_v(
            &mut m,
            b_main,
            Op::Call {
                callee: m_apply_1,
                this: Some(inv),
                args: vec![tainted_cb],
                kind: CallKind::Dynamic,
            },
        );

        if safe_m_opt.is_some() {
            let safe_sym = m.sym.intern("safe");
            let (_, m_safe) = emit_v(
                &mut m,
                b_main,
                Op::LoadProp {
                    object: inv,
                    name: safe_sym,
                },
            );
            let _ = emit_v(
                &mut m,
                b_main,
                Op::Call {
                    callee: m_safe,
                    this: Some(inv),
                    args: vec![clean_clos],
                    kind: CallKind::Dynamic,
                },
            );
        }
        emit_no_res(&mut m, b_main, Op::Return { value: None });
        assert!(verify_module(&m).errors.is_empty());

        let links = ModuleLinkTable::build(&m);
        let cg = CallGraph::build_with_links(&m, &links);
        let mut unsealed = FuncBitSet::new(m.functions.len());
        unsealed.set(unsealed_ctor.index());

        let reopened = assert_sparse_sound_against_fi_oracle(&m, &links, &cg, &unsealed, true);
        assert!(reopened.contains(inner_call_x.index()));
        assert!(reopened.contains(inner_apply_x.index()));
        if let Some(sc) = clean_sibling_call {
            assert!(!reopened.contains(sc.index()));
        }

        let closed = ClosedDispatchIndex::build_default(&m, &links, &cg, &NoAliasOracle, None);
        assert!(closed.status().is_converged());
        assert!(!closed.is_call_closed(inner_call_x));
        assert!(!closed.is_call_closed(inner_apply_x));
        if let Some(sc) = clean_sibling_call {
            assert!(closed.is_call_closed(sc));
            assert_eq!(closed.resolved_callees(sc), Some(&[clean_fn][..]));
        }
    }
}

#[test]
fn same_func_alloc_closure_site_result_as_direct_arg_wakes_indirect_callee() {
    let mut m = Module::new();
    let cid = add_record_class(
        &mut m,
        "Lcom.app/same_func_sr_arg;",
        "com.app/same_func_sr_arg",
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );
    let (unsealed_ctor, b_uct, uct_p) =
        add_fn_in_class(&mut m, cid, "Unsealed", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m,
        b_uct,
        Op::Return {
            value: Some(uct_p[2]),
        },
    );
    let g_unsealed_sym = m.sym.intern("gUnsealedSameFuncArg");
    let hook_sym = m.sym.intern("hook");

    // `target_fn(_self_cb, _clean)` has zero static callers and returns `gUnsealedSameFuncArg.hook`.
    let (target_fn, b_tf, _) = add_fn_in_class(&mut m, cid, "target_fn", FunctionKind::Function, 2);
    let (_, g_u) = emit_v(
        &mut m,
        b_tf,
        Op::TryGetGlobal {
            name: g_unsealed_sym,
            default: None,
        },
    );
    let (_, u_hook) = emit_v(
        &mut m,
        b_tf,
        Op::LoadProp {
            object: g_u,
            name: hook_sym,
        },
    );
    emit_no_res(
        &mut m,
        b_tf,
        Op::Return {
            value: Some(u_hook),
        },
    );

    // `fetch_def()` delays `DefineFunc(target_fn)` by one call wave so `sr` has empty
    // `callable_vals` when `alias(sr, clean_clos)` first evaluates in Wave 1!
    let (fetch_def, b_fd, _) = add_fn_in_class(&mut m, cid, "fetch_def", FunctionKind::Function, 0);
    let (_, raw_def) = emit_v(
        &mut m,
        b_fd,
        Op::DefineFunc {
            body: target_fn,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 2,
        },
    );
    emit_no_res(
        &mut m,
        b_fd,
        Op::Return {
            value: Some(raw_def),
        },
    );

    let (clean_fn, b_cf, _) = add_fn_in_class(&mut m, cid, "clean_fn", FunctionKind::Function, 0);
    let c7 = const_num_v(&mut m, b_cf, 7.0);
    emit_no_res(&mut m, b_cf, Op::Return { value: Some(c7) });

    // `same_func(alias1, alias2)` holds BOTH `alloc_clos_site` (`sr`) AND `alias1(sr, clean_clos)`!
    let (same_fn, b_sf, sf_p) =
        add_fn_in_class(&mut m, cid, "same_func", FunctionKind::Function, 2);
    let (_, fetch_clos) = mk_closure(&mut m, b_sf, fetch_def, 0);
    let (_, delayed_def) = emit_v(
        &mut m,
        b_sf,
        Op::Call {
            callee: fetch_clos,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (alloc_clos_site, sr) = emit_v(&mut m, b_sf, Op::AllocClosure { func: delayed_def });
    let (_, mov_sr) = emit_v(&mut m, b_sf, Op::Mov { src: sr });
    let (_, clean_clos) = mk_closure(&mut m, b_sf, clean_fn, 0);

    // `sr` is a direct argument operand of `alias1(sr, clean_clos)` while `alias1` resolves
    // to `alloc_clos_site` only via PTA oracle (`sr != alias1`)!
    let (_, r1) = emit_v(
        &mut m,
        b_sf,
        Op::Call {
            callee: sf_p[3],
            this: None,
            args: vec![sr, clean_clos],
            kind: CallKind::Dynamic,
        },
    );
    let (reopened_r1_call, _) = emit_v(
        &mut m,
        b_sf,
        Op::Call {
            callee: r1,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    // Also exercise `mov_sr` (`psr = uses.mov_root(sr)` / direct `Mov` operand).
    let (_, r2) = emit_v(
        &mut m,
        b_sf,
        Op::Call {
            callee: sf_p[4],
            this: None,
            args: vec![mov_sr, clean_clos],
            kind: CallKind::Dynamic,
        },
    );
    let (reopened_r2_call, _) = emit_v(
        &mut m,
        b_sf,
        Op::Call {
            callee: r2,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (clean_call, _) = emit_v(
        &mut m,
        b_sf,
        Op::Call {
            callee: clean_clos,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_sf, Op::Return { value: None });

    let (_, b_main, _) = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let u_cls = mk_class(&mut m, b_main, unsealed_ctor, &[]);
    let (_, u_inst) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: u_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_object_define_property(&mut m, b_main, u_inst, "hook");
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreGlobal {
            name: g_unsealed_sym,
            value: u_inst,
        },
    );
    let (_, same_clos) = mk_closure(&mut m, b_main, same_fn, 2);
    let undef_v = const_undef_v(&mut m, b_main);
    let _ = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: same_clos,
            this: None,
            args: vec![undef_v, undef_v],
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_main, Op::Return { value: None });
    assert!(verify_module(&m).errors.is_empty());

    let oracle = SharedSiteTestOracle {
        by_val: BTreeMap::from([
            (sf_p[3], AllocSiteSet::one(alloc_clos_site)),
            (sf_p[4], AllocSiteSet::one(alloc_clos_site)),
        ]),
    };
    let links = ModuleLinkTable::build(&m);
    let cg = CallGraph::build_with_links(&m, &links);
    let mut unsealed = FuncBitSet::new(m.functions.len());
    unsealed.set(unsealed_ctor.index());

    let reopened = assert_sparse_matches_dense(&m, &links, &cg, &oracle, &unsealed);
    assert!(reopened.contains(reopened_r1_call.index()));
    assert!(reopened.contains(reopened_r2_call.index()));
    assert!(!reopened.contains(clean_call.index()));

    let closed = ClosedDispatchIndex::build_default(&m, &links, &cg, &oracle, None);
    assert!(closed.status().is_converged());
    assert!(!closed.is_call_closed(reopened_r1_call));
    assert!(!closed.is_call_closed(reopened_r2_call));
    assert!(closed.is_call_closed(clean_call));
}

#[test]
fn equal_cardinality_unbound_to_bound_replacement_replays_shifted_formals() {
    let mut m = Module::new();
    let cid = add_record_class(
        &mut m,
        "Lcom.app/bound_replace;",
        "com.app/bound_replace",
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );
    let (unsealed_ctor, b_uct, uct_p) =
        add_fn_in_class(&mut m, cid, "Unsealed", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m,
        b_uct,
        Op::Return {
            value: Some(uct_p[2]),
        },
    );
    let (clean_fn, b_cf, _) = add_fn_in_class(&mut m, cid, "clean_fn", FunctionKind::Function, 0);
    let c3 = const_num_v(&mut m, b_cf, 3.0);
    emit_no_res(&mut m, b_cf, Op::Return { value: Some(c3) });

    // `target_f(unused_a, cb_b)`: `unused_a` is dead (`used_formal_mask` bit 0 == 0!),
    // while `cb_b` (`params[4]`, bit 1 == 1) is invoked at `b_call`.
    let (target_f, b_tf, tf_p) =
        add_fn_in_class(&mut m, cid, "target_f", FunctionKind::Function, 2);
    let (b_call, b_ret) = emit_v(
        &mut m,
        b_tf,
        Op::Call {
            callee: tf_p[4],
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_tf, Op::Return { value: Some(b_ret) });

    // `make_bound()` returns `target_f.bind(undefined, clean_fn)` (`(target_f, true)`) in Wave 2.
    let (make_bound, b_mb, _) =
        add_fn_in_class(&mut m, cid, "make_bound", FunctionKind::Function, 0);
    let (_, tf_clos_mb) = mk_closure(&mut m, b_mb, target_f, 2);
    let bind_sym = m.sym.intern("bind");
    let (_, bind_m) = emit_v(
        &mut m,
        b_mb,
        Op::LoadProp {
            object: tf_clos_mb,
            name: bind_sym,
        },
    );
    let undef_mb = const_undef_v(&mut m, b_mb);
    let (_, clean_mb) = mk_closure(&mut m, b_mb, clean_fn, 0);
    let (_, bound_tf) = emit_v(
        &mut m,
        b_mb,
        Op::Call {
            callee: bind_m,
            this: Some(tf_clos_mb),
            args: vec![undef_mb, clean_mb],
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(
        &mut m,
        b_mb,
        Op::Return {
            value: Some(bound_tf),
        },
    );

    let (_, b_entry, main_p) =
        add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function, 1);
    let main_fid = FuncId::new((m.functions.len() - 1) as u32);
    let b_left = add_bb(&mut m, main_fid);
    let b_right = add_bb(&mut m, main_fid);
    let b_join = add_bb(&mut m, main_fid);

    let u_cls = mk_class(&mut m, b_entry, unsealed_ctor, &[]);
    let (_, u_inst) = emit_v(
        &mut m,
        b_entry,
        Op::Call {
            callee: u_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_object_define_property(&mut m, b_entry, u_inst, "hook");
    let hook_sym = m.sym.intern("hook");
    let (_, tainted_hook) = emit_v(
        &mut m,
        b_entry,
        Op::LoadProp {
            object: u_inst,
            name: hook_sym,
        },
    );
    // Clean 2-arg call `target_f(clean, clean)` so `b_call` starts with closed provenance `[clean_fn]`.
    let (_, tf_init) = mk_closure(&mut m, b_entry, target_f, 2);
    let (_, clean_init) = mk_closure(&mut m, b_entry, clean_fn, 0);
    let _ = emit_v(
        &mut m,
        b_entry,
        Op::Call {
            callee: tf_init,
            this: None,
            args: vec![clean_init, clean_init],
            kind: CallKind::Dynamic,
        },
    );

    emit_no_res(
        &mut m,
        b_entry,
        Op::CondBranch {
            cond: main_p[3],
            true_dest: b_left,
            false_dest: b_right,
        },
    );
    m.blocks[b_left.index()].preds.push(erek_ir::Edge {
        from: b_entry,
        kind: erek_ir::EdgeKind::Normal,
    });
    m.blocks[b_right.index()].preds.push(erek_ir::Edge {
        from: b_entry,
        kind: erek_ir::EdgeKind::Normal,
    });

    // Left branch has static `AllocClosure(target_f)` so `CallGraph` sets `cg_callees = [target_f]`,
    // making Wave 1 `direct_targets = {(target_f, false)}` (`len == 1`).
    let (_, unbound_tf) = mk_closure(&mut m, b_left, target_f, 2);
    emit_no_res(&mut m, b_left, Op::Branch { dest: b_join });

    // Right branch calls `make_bound()`, delivering `(target_f, true)` in Wave 2 so
    // `direct_targets` transitions `{(target_f, false)} -> {(target_f, true)}` (still `len == 1`!).
    let (_, mb_clos) = mk_closure(&mut m, b_right, make_bound, 0);
    let (_, delayed_bound) = emit_v(
        &mut m,
        b_right,
        Op::Call {
            callee: mb_clos,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_right, Op::Branch { dest: b_join });

    m.blocks[b_join.index()].preds.push(erek_ir::Edge {
        from: b_left,
        kind: erek_ir::EdgeKind::Normal,
    });
    m.blocks[b_join.index()].preds.push(erek_ir::Edge {
        from: b_right,
        kind: erek_ir::EdgeKind::Normal,
    });
    let (_, cal_phi) = emit_v(
        &mut m,
        b_join,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_left, unbound_tf),
                PhiInput::normal(b_right, delayed_bound),
            ],
        },
    );
    let _ = emit_v(
        &mut m,
        b_join,
        Op::Call {
            callee: cal_phi,
            this: None,
            args: vec![tainted_hook],
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_join, Op::Return { value: None });
    assert!(verify_module(&m).errors.is_empty());

    let links = ModuleLinkTable::build(&m);
    let cg = CallGraph::build_with_links(&m, &links);
    let mut unsealed = FuncBitSet::new(m.functions.len());
    unsealed.set(unsealed_ctor.index());

    let reopened = assert_sparse_sound_against_fi_oracle(&m, &links, &cg, &unsealed, true);
    assert!(reopened.contains(b_call.index()));

    let closed = ClosedDispatchIndex::build_default(&m, &links, &cg, &NoAliasOracle, None);
    assert!(closed.status().is_converged());
    assert!(!closed.is_call_closed(b_call));
}

#[test]
fn step_4a_heritage_eval_isolates_memo_for_subclass_new_this_dispatch() {
    for unseal_subclass_c in [false, true] {
        let mut m = Module::new();
        let cid = add_record_class(
            &mut m,
            "Lcom.app/heritage_memo;",
            "com.app/heritage_memo",
            EsModule {
                imports: Vec::new(),
                exports: Vec::new(),
                module_requests: Vec::new(),
            },
        );
        let (leaf_a, b_la, _) = add_fn_in_class(&mut m, cid, "leaf_a", FunctionKind::Function, 0);
        let c1 = const_num_v(&mut m, b_la, 1.0);
        emit_no_res(&mut m, b_la, Op::Return { value: Some(c1) });
        let (leaf_c, b_lc, _) = add_fn_in_class(&mut m, cid, "leaf_c", FunctionKind::Function, 0);
        let c2 = const_num_v(&mut m, b_lc, 2.0);
        emit_no_res(&mut m, b_lc, Op::Return { value: Some(c2) });

        let (a_ctor, b_act, act_p) =
            add_fn_in_class(&mut m, cid, "A", FunctionKind::Constructor, 0);
        emit_no_res(
            &mut m,
            b_act,
            Op::Return {
                value: Some(act_p[2]),
            },
        );
        let (a_run, b_ar, _) = add_fn_in_class(&mut m, cid, "A_run", FunctionKind::Function, 0);
        let (_, la_clos) = mk_closure(&mut m, b_ar, leaf_a, 0);
        let (_, ar_ret) = emit_v(
            &mut m,
            b_ar,
            Op::Call {
                callee: la_clos,
                this: None,
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        emit_no_res(
            &mut m,
            b_ar,
            Op::Return {
                value: Some(ar_ret),
            },
        );

        // `K` is nested inside `static mk() { class K extends this.helperCls {} return new this(); }`
        // so Step 4a evaluates `mk`'s `this` (`mk_p[2]`) inside `heritage_memo` without unsealing `A`.
        let (k_ctor, b_kct, kct_p) =
            add_fn_in_class(&mut m, cid, "K", FunctionKind::Constructor, 0);
        let (_, k_sup) = emit_v(
            &mut m,
            b_kct,
            Op::Call {
                callee: kct_p[0],
                this: None,
                args: vec![kct_p[2]],
                kind: CallKind::Super,
            },
        );
        emit_no_res(&mut m, b_kct, Op::Return { value: Some(k_sup) });

        let (a_mk, b_mk, mk_p) = add_fn_in_class(&mut m, cid, "mk", FunctionKind::Function, 0);
        let helper_cls_sym = m.sym.intern("helperCls");
        let (_, mk_helper_cls) = emit_v(
            &mut m,
            b_mk,
            Op::LoadProp {
                object: mk_p[2],
                name: helper_cls_sym,
            },
        );
        let zero_cid = m.consts.intern(Const::number(0.0));
        let empty_k_members = m.consts.push_array([zero_cid]);
        let _ = emit_v(
            &mut m,
            b_mk,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: k_ctor,
                heritage: Some(mk_helper_cls),
                members: empty_k_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let (new_this_call, new_this_inst) = emit_v(
            &mut m,
            b_mk,
            Op::Call {
                callee: mk_p[2],
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        emit_no_res(
            &mut m,
            b_mk,
            Op::Return {
                value: Some(new_this_inst),
            },
        );

        let (c_ctor, b_cct, cct_p) =
            add_fn_in_class(&mut m, cid, "C", FunctionKind::Constructor, 0);
        let (_, c_sup) = emit_v(
            &mut m,
            b_cct,
            Op::Call {
                callee: cct_p[0],
                this: None,
                args: vec![cct_p[2]],
                kind: CallKind::Super,
            },
        );
        if unseal_subclass_c {
            emit_object_define_property(&mut m, b_cct, c_sup, "dyn");
        }
        emit_no_res(&mut m, b_cct, Op::Return { value: Some(c_sup) });

        let (c_run, b_cr, _) = add_fn_in_class(&mut m, cid, "C_run", FunctionKind::Function, 0);
        let (_, lc_clos) = mk_closure(&mut m, b_cr, leaf_c, 0);
        let (_, cr_ret) = emit_v(
            &mut m,
            b_cr,
            Op::Call {
                callee: lc_clos,
                this: None,
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        emit_no_res(
            &mut m,
            b_cr,
            Op::Return {
                value: Some(cr_ret),
            },
        );

        let (_, b_main, _) = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
        let a_cls = mk_class(
            &mut m,
            b_main,
            a_ctor,
            &[
                ("run", a_run, FunctionKind::Function, false),
                ("mk", a_mk, FunctionKind::Function, true),
            ],
        );
        let run_sym = m.sym.intern("run");
        let run_str_cid = m.consts.intern(Const::String(run_sym));
        let run_mref_cid = m.consts.intern(Const::method_ref(c_run));
        let one_cid = m.consts.intern(Const::number(1.0));
        let c_members = m.consts.push_array([run_str_cid, run_mref_cid, one_cid]);
        let (_, c_cls) = emit_v(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: c_ctor,
                heritage: Some(a_cls),
                members: c_members,
                member_attrs: vec![MemberAttrs {
                    is_static: false,
                    kind: FunctionKind::Function,
                }],
                count: 0,
            })),
        );

        let mk_sym = m.sym.intern("mk");
        let (_, c_mk_fn) = emit_v(
            &mut m,
            b_main,
            Op::LoadProp {
                object: c_cls,
                name: mk_sym,
            },
        );
        let (_, made_inst) = emit_v(
            &mut m,
            b_main,
            Op::Call {
                callee: c_mk_fn,
                this: Some(c_cls),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        let (_, made_run_fn) = emit_v(
            &mut m,
            b_main,
            Op::LoadProp {
                object: made_inst,
                name: run_sym,
            },
        );
        let (made_run_call, _) = emit_v(
            &mut m,
            b_main,
            Op::Call {
                callee: made_run_fn,
                this: Some(made_inst),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        emit_no_res(&mut m, b_main, Op::Return { value: None });
        assert!(verify_module(&m).errors.is_empty());

        let links = ModuleLinkTable::build(&m);
        let cg = CallGraph::build_with_links(&m, &links);
        let closed = ClosedDispatchIndex::build_default(&m, &links, &cg, &NoAliasOracle, None);
        assert!(closed.status().is_converged());

        if unseal_subclass_c {
            assert!(!closed.is_call_closed(new_this_call));
            assert!(!closed.is_call_closed(made_run_call));
        } else {
            let new_cals = closed
                .resolved_callees(new_this_call)
                .expect("sealed hierarchy `new this()` must certify");
            assert!(
                new_cals.contains(&a_ctor) && new_cals.contains(&c_ctor),
                "`new this()` must include all subclasses [A, C], got {new_cals:?}"
            );
            let run_cals = closed
                .resolved_callees(made_run_call)
                .expect("sealed hierarchy `C.mk().run()` must certify");
            assert!(
                run_cals.contains(&a_run) && run_cals.contains(&c_run),
                "`C.mk().run()` must include subclass override `c_run`, got {run_cals:?}"
            );
        }
    }

    // `class A { static mk() { class K extends this { constructor() { super(); } } return new K(); } } class C extends A {} C.mk();`
    // must NOT falsely certify `K`'s `CallKind::Super` to `[A]` (omitting `C`) and must unseal `[A, C]`.
    {
        let mut m = Module::new();
        let cid = add_record_class(
            &mut m,
            "Lcom.app/static_this_heritage;",
            "com.app/static_this_heritage",
            EsModule {
                imports: Vec::new(),
                exports: Vec::new(),
                module_requests: Vec::new(),
            },
        );
        let (a_ctor, b_act, act_p) =
            add_fn_in_class(&mut m, cid, "A", FunctionKind::Constructor, 0);
        emit_no_res(
            &mut m,
            b_act,
            Op::Return {
                value: Some(act_p[2]),
            },
        );
        let (a_run, b_ar, _) = add_fn_in_class(&mut m, cid, "A_run", FunctionKind::Function, 0);
        let c1 = const_num_v(&mut m, b_ar, 1.0);
        emit_no_res(&mut m, b_ar, Op::Return { value: Some(c1) });

        let (k_ctor, b_kct, kct_p) =
            add_fn_in_class(&mut m, cid, "K", FunctionKind::Constructor, 0);
        let (k_super_call, k_sup) = emit_v(
            &mut m,
            b_kct,
            Op::Call {
                callee: kct_p[0],
                this: None,
                args: vec![kct_p[2]],
                kind: CallKind::Super,
            },
        );
        emit_no_res(&mut m, b_kct, Op::Return { value: Some(k_sup) });

        let (a_mk, b_mk, mk_p) = add_fn_in_class(&mut m, cid, "mk", FunctionKind::Function, 0);
        let zero_cid = m.consts.intern(Const::number(0.0));
        let empty_k_members = m.consts.push_array([zero_cid]);
        let (_, k_cls) = emit_v(
            &mut m,
            b_mk,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: k_ctor,
                heritage: Some(mk_p[2]),
                members: empty_k_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let (_, new_k_inst) = emit_v(
            &mut m,
            b_mk,
            Op::Call {
                callee: k_cls,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        emit_no_res(
            &mut m,
            b_mk,
            Op::Return {
                value: Some(new_k_inst),
            },
        );

        let (c_ctor, b_cct, cct_p) =
            add_fn_in_class(&mut m, cid, "C", FunctionKind::Constructor, 0);
        let (_, c_sup) = emit_v(
            &mut m,
            b_cct,
            Op::Call {
                callee: cct_p[0],
                this: None,
                args: vec![cct_p[2]],
                kind: CallKind::Super,
            },
        );
        emit_no_res(&mut m, b_cct, Op::Return { value: Some(c_sup) });

        let (c_run, b_cr, _) = add_fn_in_class(&mut m, cid, "C_run", FunctionKind::Function, 0);
        let c2 = const_num_v(&mut m, b_cr, 2.0);
        emit_no_res(&mut m, b_cr, Op::Return { value: Some(c2) });

        let (_, b_main, _) = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
        let a_cls = mk_class(
            &mut m,
            b_main,
            a_ctor,
            &[
                ("run", a_run, FunctionKind::Function, false),
                ("mk", a_mk, FunctionKind::Function, true),
            ],
        );
        let run_sym = m.sym.intern("run");
        let run_str_cid = m.consts.intern(Const::String(run_sym));
        let run_mref_cid = m.consts.intern(Const::method_ref(c_run));
        let one_cid = m.consts.intern(Const::number(1.0));
        let c_members = m.consts.push_array([run_str_cid, run_mref_cid, one_cid]);
        let (_, c_cls) = emit_v(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: c_ctor,
                heritage: Some(a_cls),
                members: c_members,
                member_attrs: vec![MemberAttrs {
                    is_static: false,
                    kind: FunctionKind::Function,
                }],
                count: 0,
            })),
        );
        let mk_sym = m.sym.intern("mk");
        let (_, c_mk_fn) = emit_v(
            &mut m,
            b_main,
            Op::LoadProp {
                object: c_cls,
                name: mk_sym,
            },
        );
        let (_, made_k) = emit_v(
            &mut m,
            b_main,
            Op::Call {
                callee: c_mk_fn,
                this: Some(c_cls),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        let (_, made_k_run) = emit_v(
            &mut m,
            b_main,
            Op::LoadProp {
                object: made_k,
                name: run_sym,
            },
        );
        let (k_run_call, _) = emit_v(
            &mut m,
            b_main,
            Op::Call {
                callee: made_k_run,
                this: Some(made_k),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        emit_no_res(&mut m, b_main, Op::Return { value: None });
        assert!(verify_module(&m).errors.is_empty());

        let links = ModuleLinkTable::build(&m);
        let cg = CallGraph::build_with_links(&m, &links);
        let closed = ClosedDispatchIndex::build_default(&m, &links, &cg, &NoAliasOracle, None);
        assert!(closed.status().is_converged());
        assert!(
            !closed.is_call_closed(k_super_call),
            "`class K extends this` must NOT falsely certify `K`'s `super()` to [A]"
        );
        assert!(
            !closed.is_call_closed(k_run_call),
            "dynamic `class K extends this` must unseal carrier hierarchy [A, C]"
        );
    }
}

#[test]
fn global_object_carrier_stores_propagate_through_passed_container_site() {
    let mut m = Module::new();
    let cid = add_record_class(
        &mut m,
        "Lcom.app/gobj_param;",
        "com.app/gobj_param",
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );
    let (unsealed_ctor, b_uct, uct_p) =
        add_fn_in_class(&mut m, cid, "Unsealed", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m,
        b_uct,
        Op::Return {
            value: Some(uct_p[2]),
        },
    );
    let (clean_fn, b_cf, _) = add_fn_in_class(&mut m, cid, "clean_fn", FunctionKind::Function, 0);
    let c9 = const_num_v(&mut m, b_cf, 9.0);
    emit_no_res(&mut m, b_cf, Op::Return { value: Some(c9) });

    // `foo_idx(p)` loads `p[0]()` where `p` is NOT locally recognized as `is_gobj`!
    let (foo_idx, b_fi, fi_p) = add_fn_in_class(&mut m, cid, "foo_idx", FunctionKind::Function, 1);
    let idx0_fi = const_num_v(&mut m, b_fi, 0.0);
    let (_, loaded_idx) = emit_v(
        &mut m,
        b_fi,
        Op::LoadPropIdx {
            object: fi_p[3],
            index: idx0_fi,
        },
    );
    let (p_idx_call, r_fi) = emit_v(
        &mut m,
        b_fi,
        Op::Call {
            callee: loaded_idx,
            this: Some(fi_p[3]),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_fi, Op::Return { value: Some(r_fi) });

    // `foo_named(p)` loads `p.cb()` where `p` receives `g = LoadGlobalObject`.
    let cb_sym = m.sym.intern("cb");
    let (foo_named, b_fnm, fnm_p) =
        add_fn_in_class(&mut m, cid, "foo_named", FunctionKind::Function, 1);
    let (_, loaded_cb) = emit_v(
        &mut m,
        b_fnm,
        Op::LoadProp {
            object: fnm_p[3],
            name: cb_sym,
        },
    );
    let (p_named_call, r_fnm) = emit_v(
        &mut m,
        b_fnm,
        Op::Call {
            callee: loaded_cb,
            this: Some(fnm_p[3]),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_fnm, Op::Return { value: Some(r_fnm) });

    let (_, b_main, main_p) =
        add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function, 1);
    let u_cls = mk_class(&mut m, b_main, unsealed_ctor, &[]);
    let (_, u_inst) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: u_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_object_define_property(&mut m, b_main, u_inst, "hook");
    let hook_sym = m.sym.intern("hook");
    let (_, tainted_hook) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: u_inst,
            name: hook_sym,
        },
    );

    // Clean calls to establish baseline closed candidates if `g` failed to reopen them.
    let (_, clean_box) = mk_plain_obj(&mut m, b_main);
    let (_, clean_clos) = mk_closure(&mut m, b_main, clean_fn, 0);
    let idx0_main = const_num_v(&mut m, b_main, 0.0);
    emit_no_res(
        &mut m,
        b_main,
        Op::StorePropIdx {
            object: clean_box,
            index: idx0_main,
            value: clean_clos,
        },
    );
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreProp {
            object: clean_box,
            name: cb_sym,
            value: clean_clos,
        },
    );
    let (_, fi_clos) = mk_closure(&mut m, b_main, foo_idx, 1);
    let (_, fnm_clos) = mk_closure(&mut m, b_main, foo_named, 1);
    let _ = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: fi_clos,
            this: None,
            args: vec![clean_box],
            kind: CallKind::Dynamic,
        },
    );
    let _ = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: fnm_clos,
            this: None,
            args: vec![clean_box],
            kind: CallKind::Dynamic,
        },
    );

    // `let g = LoadGlobalObject; g[k] = tainted_hook; g.cb = tainted_hook; foo_idx(g); foo_named(g);`
    let (_, g) = emit_v(&mut m, b_main, Op::LoadGlobalObject);
    emit_no_res(
        &mut m,
        b_main,
        Op::StorePropDyn {
            object: g,
            key: main_p[3],
            value: tainted_hook,
        },
    );
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreProp {
            object: g,
            name: cb_sym,
            value: tainted_hook,
        },
    );
    let _ = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: fi_clos,
            this: None,
            args: vec![g],
            kind: CallKind::Dynamic,
        },
    );
    let _ = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: fnm_clos,
            this: None,
            args: vec![g],
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_main, Op::Return { value: None });
    assert!(verify_module(&m).errors.is_empty());

    let links = ModuleLinkTable::build(&m);
    let cg = CallGraph::build_with_links(&m, &links);
    let mut unsealed = FuncBitSet::new(m.functions.len());
    unsealed.set(unsealed_ctor.index());

    let reopened = assert_sparse_sound_against_fi_oracle(&m, &links, &cg, &unsealed, true);
    assert!(reopened.contains(p_idx_call.index()));
    assert!(reopened.contains(p_named_call.index()));

    let closed = ClosedDispatchIndex::build_default(&m, &links, &cg, &NoAliasOracle, None);
    assert!(closed.status().is_converged());
    assert!(!closed.is_call_closed(p_idx_call));
    assert!(!closed.is_call_closed(p_named_call));
}

#[test]
fn rung2_escape_only_subsite_late_wakeup_and_multi_wave_ti_to_tv_reflective_replay() {
    let mut m = Module::new();
    let cid = add_record_class(
        &mut m,
        "Lcom.app/esc_and_multiwave;",
        "com.app/esc_and_multiwave",
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );
    let (unsealed_ctor, b_uct, uct_p) =
        add_fn_in_class(&mut m, cid, "Unsealed", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m,
        b_uct,
        Op::Return {
            value: Some(uct_p[2]),
        },
    );
    let (clean_fn, b_cf, _) = add_fn_in_class(&mut m, cid, "clean_fn", FunctionKind::Function, 0);
    let c1 = const_num_v(&mut m, b_cf, 1.0);
    emit_no_res(&mut m, b_cf, Op::Return { value: Some(c1) });

    // Dedicated 2-call-wave delay chains so `0-CFA` return merging never conflates
    // `subsite`-only, `tvc`-proto, and `tv` payloads across distinct test legs.
    let mut mk_two_wave_hop = |tag: &str| -> FuncId {
        let n1 = format!("hop1_{tag}");
        let n2 = format!("hop2_{tag}");
        let (h1, bh1, p1) = add_fn_in_class(&mut m, cid, &n1, FunctionKind::Function, 1);
        emit_no_res(&mut m, bh1, Op::Return { value: Some(p1[3]) });
        let (h2, bh2, p2) = add_fn_in_class(&mut m, cid, &n2, FunctionKind::Function, 1);
        let (_, h1_c) = mk_closure(&mut m, bh2, h1, 1);
        let (_, r2) = emit_v(
            &mut m,
            bh2,
            Op::Call {
                callee: h1_c,
                this: None,
                args: vec![p2[3]],
                kind: CallKind::Dynamic,
            },
        );
        emit_no_res(&mut m, bh2, Op::Return { value: Some(r2) });
        h2
    };
    let hop2_sub = mk_two_wave_hop("sub");
    let hop2_proto = mk_two_wave_hop("proto");
    let hop2_tv = mk_two_wave_hop("tv");

    // `reopen_helper()` has zero static callers (discovered only when `proto_obj.sub` subsite
    // propagates to `dst_obj.sub.fn()`) and returns `gUnsealedMultiwave.hook`.
    let g_unsealed_mw = m.sym.intern("gUnsealedMultiwave");
    let hook_mw = m.sym.intern("hook");
    let (reopen_helper, b_rh, _) =
        add_fn_in_class(&mut m, cid, "reopen_helper", FunctionKind::Function, 0);
    let (_, gu_rh) = emit_v(
        &mut m,
        b_rh,
        Op::TryGetGlobal {
            name: g_unsealed_mw,
            default: None,
        },
    );
    let (_, uh_rh) = emit_v(
        &mut m,
        b_rh,
        Op::LoadProp {
            object: gu_rh,
            name: hook_mw,
        },
    );
    emit_no_res(&mut m, b_rh, Op::Return { value: Some(uh_rh) });

    // `dyn_provide_src()` has zero static callers (invoked only via dynamic property dispatch)
    // and constructs `new SrcProtoCtor()` (whose `.prototype` is `proto_obj`), so under Rung-2 PTA
    // `src_v` carries `csites_non_pta = {src_obj}` whose prototype `{proto_obj}` lands exclusively
    // in `dst_obj`'s `delta_esc \ delta_csites`!
    let (src_proto_ctor, b_spc, spc_p) =
        add_fn_in_class(&mut m, cid, "SrcProtoCtor", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m,
        b_spc,
        Op::Return {
            value: Some(spc_p[2]),
        },
    );
    let (elem_proto_ctor, b_epc, epc_p) =
        add_fn_in_class(&mut m, cid, "ElemProtoCtor", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m,
        b_epc,
        Op::Return {
            value: Some(epc_p[2]),
        },
    );

    let g_ctor_sym = m.sym.intern("gEscCtorMultiwave");
    let (dyn_src_fn, b_ds, _) =
        add_fn_in_class(&mut m, cid, "dyn_provide_src", FunctionKind::Function, 0);
    let (_, ctor_g) = emit_v(
        &mut m,
        b_ds,
        Op::TryGetGlobal {
            name: g_ctor_sym,
            default: None,
        },
    );
    let (_, src_obj) = emit_v(
        &mut m,
        b_ds,
        Op::Call {
            callee: ctor_g,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_no_res(
        &mut m,
        b_ds,
        Op::Return {
            value: Some(src_obj),
        },
    );

    // Reflective sinks (`call_sink`, `apply_sink`, `refl_sink`) for genuine multi-wave `ti -> ti | tv`.
    let (call_sink, b_cs, cs_p) =
        add_fn_in_class(&mut m, cid, "call_sink", FunctionKind::Function, 1);
    let (refl_call_invoke, cs_r) = emit_v(
        &mut m,
        b_cs,
        Op::Call {
            callee: cs_p[3],
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_cs, Op::Return { value: Some(cs_r) });

    let (apply_sink, b_as, as_p) =
        add_fn_in_class(&mut m, cid, "apply_sink", FunctionKind::Function, 1);
    let (refl_apply_invoke, as_r) = emit_v(
        &mut m,
        b_as,
        Op::Call {
            callee: as_p[3],
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_as, Op::Return { value: Some(as_r) });

    let (_, b_entry, main_p) =
        add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function, 1);
    let main_fid = FuncId::new((m.functions.len() - 1) as u32);
    let b_left = add_bb(&mut m, main_fid);
    let b_right = add_bb(&mut m, main_fid);
    let b_join = add_bb(&mut m, main_fid);

    let sub_sym = m.sym.intern("sub");
    let clean_sub_sym = m.sym.intern("cleanSub");
    let fn_sym = m.sym.intern("fn");
    let hook_sym = m.sym.intern("hook");
    let call_sym = m.sym.intern("call");
    let apply_sym = m.sym.intern("apply");

    let u_cls = mk_class(&mut m, b_entry, unsealed_ctor, &[]);
    let (_, u_inst) = emit_v(
        &mut m,
        b_entry,
        Op::Call {
            callee: u_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_object_define_property(&mut m, b_entry, u_inst, "hook");
    emit_no_res(
        &mut m,
        b_entry,
        Op::StoreGlobal {
            name: g_unsealed_mw,
            value: u_inst,
        },
    );
    let (_, raw_hook) = emit_v(
        &mut m,
        b_entry,
        Op::LoadProp {
            object: u_inst,
            name: hook_sym,
        },
    );

    // Part A: `SrcProtoCtor.prototype = proto_obj`; `dyn_provide_src` is invoked via an
    // unmodeled dynamic key so `src_v` has `non_pta` site `{src_obj}` with proto `{proto_obj}`.
    let prototype_sym = m.sym.intern("prototype");
    let (_, proto_obj) = mk_plain_obj(&mut m, b_entry);
    let (_, src_proto_cls) = mk_closure(&mut m, b_entry, src_proto_ctor, 0);
    emit_no_res(
        &mut m,
        b_entry,
        Op::StoreProp {
            object: src_proto_cls,
            name: prototype_sym,
            value: proto_obj,
        },
    );
    emit_no_res(
        &mut m,
        b_entry,
        Op::StoreGlobal {
            name: g_ctor_sym,
            value: src_proto_cls,
        },
    );
    let (_, fn_table) = mk_plain_obj(&mut m, b_entry);
    let (_, ds_clos) = mk_closure(&mut m, b_entry, dyn_src_fn, 0);
    emit_no_res(
        &mut m,
        b_entry,
        Op::StorePropDyn {
            object: fn_table,
            key: main_p[3],
            value: ds_clos,
        },
    );
    let (_, loaded_ds) = emit_v(
        &mut m,
        b_entry,
        Op::LoadPropDyn {
            object: fn_table,
            key: main_p[3],
        },
    );
    let (_, src_v) = emit_v(
        &mut m,
        b_entry,
        Op::Call {
            callee: loaded_ds,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    // `clean_fn` returns `clean_fn` closure so `r_sub()` / `r_clean()` stay closed unless
    // `reopen_helper` (returning `u_inst.hook`) arrives through `proto_obj.sub`!
    let (clean_ret_fn, b_crf, _) =
        add_fn_in_class(&mut m, cid, "clean_ret_fn", FunctionKind::Function, 0);
    let (_, cf_in_crf) = mk_closure(&mut m, b_crf, clean_fn, 0);
    emit_no_res(
        &mut m,
        b_crf,
        Op::Return {
            value: Some(cf_in_crf),
        },
    );

    // Correlated `for..in` copy `dst_obj[k] = src_v[k]` puts `proto_obj` into
    // `dst_obj`'s `unmodeled_copy_ancestors` (`delta_esc \ delta_csites` under Rung-2!).
    let (_, dst_obj) = mk_plain_obj(&mut m, b_entry);
    let (_, clean_inner) = mk_plain_obj(&mut m, b_entry);
    let (_, clean_clos) = mk_closure(&mut m, b_entry, clean_ret_fn, 0);
    emit_no_res(
        &mut m,
        b_entry,
        Op::StoreProp {
            object: clean_inner,
            name: fn_sym,
            value: clean_clos,
        },
    );
    emit_no_res(
        &mut m,
        b_entry,
        Op::StoreProp {
            object: dst_obj,
            name: sub_sym,
            value: clean_inner,
        },
    );
    emit_no_res(
        &mut m,
        b_entry,
        Op::StoreProp {
            object: dst_obj,
            name: clean_sub_sym,
            value: clean_inner,
        },
    );
    let (_, prop_it) = emit_v(&mut m, b_entry, Op::GetPropIterator { obj: src_v });
    let (_, for_in_key) = emit_v(&mut m, b_entry, Op::NextPropName { iterator: prop_it });
    let (_, corr_val) = emit_v(
        &mut m,
        b_entry,
        Op::LoadPropDyn {
            object: src_v,
            key: for_in_key,
        },
    );
    emit_no_res(
        &mut m,
        b_entry,
        Op::StorePropDyn {
            object: dst_obj,
            key: for_in_key,
            value: corr_val,
        },
    );

    // `LoadProp(dst_obj, "sub")` runs BEFORE `proto_obj.sub` receives `delayed_sub` in Wave 3!
    let (_, loaded_sub) = emit_v(
        &mut m,
        b_entry,
        Op::LoadProp {
            object: dst_obj,
            name: sub_sym,
        },
    );
    let (_, loaded_sub_fn) = emit_v(
        &mut m,
        b_entry,
        Op::LoadProp {
            object: loaded_sub,
            name: fn_sym,
        },
    );
    let (esc_sink_fn, b_esf, esf_p) =
        add_fn_in_class(&mut m, cid, "esc_sink_fn", FunctionKind::Function, 1);
    let (esc_subsite_call, esf_r) = emit_v(
        &mut m,
        b_esf,
        Op::Call {
            callee: esf_p[3],
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_esf, Op::Return { value: Some(esf_r) });

    let (clean_sink_fn, b_csf, csf_p) =
        add_fn_in_class(&mut m, cid, "clean_sink_fn", FunctionKind::Function, 1);
    let (sealed_clean_call, csf_r) = emit_v(
        &mut m,
        b_csf,
        Op::Call {
            callee: csf_p[3],
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_csf, Op::Return { value: Some(csf_r) });

    let (_, sub_fn_res) = emit_v(
        &mut m,
        b_entry,
        Op::Call {
            callee: loaded_sub_fn,
            this: Some(loaded_sub),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (_, esc_sink_clos) = mk_closure(&mut m, b_entry, esc_sink_fn, 1);
    let (_, cf_leaf_clos) = mk_closure(&mut m, b_entry, clean_fn, 0);
    let _ = emit_v(
        &mut m,
        b_entry,
        Op::Call {
            callee: esc_sink_clos,
            this: None,
            args: vec![cf_leaf_clos],
            kind: CallKind::Dynamic,
        },
    );
    let _ = emit_v(
        &mut m,
        b_entry,
        Op::Call {
            callee: esc_sink_clos,
            this: None,
            args: vec![sub_fn_res],
            kind: CallKind::Dynamic,
        },
    );
    let (_, clean_sink_clos) = mk_closure(&mut m, b_entry, clean_sink_fn, 1);
    let _ = emit_v(
        &mut m,
        b_entry,
        Op::Call {
            callee: clean_sink_clos,
            this: None,
            args: vec![cf_leaf_clos],
            kind: CallKind::Dynamic,
        },
    );

    let (_, loaded_clean_sub) = emit_v(
        &mut m,
        b_entry,
        Op::LoadProp {
            object: dst_obj,
            name: clean_sub_sym,
        },
    );
    let (_, loaded_clean_fn) = emit_v(
        &mut m,
        b_entry,
        Op::LoadProp {
            object: loaded_clean_sub,
            name: fn_sym,
        },
    );
    let (_, clean_fn_res) = emit_v(
        &mut m,
        b_entry,
        Op::Call {
            callee: loaded_clean_fn,
            this: Some(loaded_clean_sub),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let (clean_subsite_call, _) = emit_v(
        &mut m,
        b_entry,
        Op::Call {
            callee: clean_fn_res,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    // Delay pure subsite `{ fn: reopen_helper }` (`tv = false, tvc = false`!) across 2 call waves
    // (`hop2_sub`) before writing `proto_obj.sub`!
    let (_, hazard_sub) = mk_plain_obj(&mut m, b_entry);
    let (_, rh_clos) = mk_closure(&mut m, b_entry, reopen_helper, 0);
    emit_no_res(
        &mut m,
        b_entry,
        Op::StoreProp {
            object: hazard_sub,
            name: fn_sym,
            value: rh_clos,
        },
    );
    let (_, h2_sub_clos) = mk_closure(&mut m, b_entry, hop2_sub, 1);
    let (_, delayed_hazard_sub) = emit_v(
        &mut m,
        b_entry,
        Op::Call {
            callee: h2_sub_clos,
            this: None,
            args: vec![hazard_sub],
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(
        &mut m,
        b_entry,
        Op::StoreProp {
            object: proto_obj,
            name: sub_sym,
            value: delayed_hazard_sub,
        },
    );

    // Part B: Genuine 2-call-wave `ti` (Wave 1) -> `ti | tv` (Wave 3) upgrade across `.call` & `.apply`,
    // plus `sole_inst_cache == false` nested element prototype wakeup on `LoadProp(outer_box, "arr")`.
    let (_, outer_box) = mk_plain_obj(&mut m, b_entry);
    let (_, nested_arr) = mk_plain_arr(&mut m, b_entry);
    let (_, elem_proto_cls) = mk_closure(&mut m, b_entry, elem_proto_ctor, 0);
    let (_, elem_child) = emit_v(
        &mut m,
        b_entry,
        Op::Call {
            callee: elem_proto_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let idx0_entry = const_num_v(&mut m, b_entry, 0.0);
    emit_no_res(
        &mut m,
        b_entry,
        Op::StorePropIdx {
            object: nested_arr,
            index: idx0_entry,
            value: elem_child,
        },
    );
    let arr_sym = m.sym.intern("arr");
    emit_no_res(
        &mut m,
        b_entry,
        Op::StoreProp {
            object: outer_box,
            name: arr_sym,
            value: nested_arr,
        },
    );
    let (_, loaded_arr) = emit_v(
        &mut m,
        b_entry,
        Op::LoadProp {
            object: outer_box,
            name: arr_sym,
        },
    );
    // Delay `ElemProtoCtor.prototype = tainted_proto` by 2 call waves so `loaded_arr`
    // evaluates Wave 1 BEFORE `elem_child` gains its tainted prototype ancestor!
    let (_, tainted_proto) = mk_plain_obj(&mut m, b_entry);
    emit_no_res(
        &mut m,
        b_entry,
        Op::StorePropIdx {
            object: tainted_proto,
            index: idx0_entry,
            value: raw_hook,
        },
    );
    let (_, h2_proto_clos) = mk_closure(&mut m, b_entry, hop2_proto, 1);
    let (_, delayed_tproto) = emit_v(
        &mut m,
        b_entry,
        Op::Call {
            callee: h2_proto_clos,
            this: None,
            args: vec![tainted_proto],
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(
        &mut m,
        b_entry,
        Op::StoreProp {
            object: elem_proto_cls,
            name: prototype_sym,
            value: delayed_tproto,
        },
    );

    emit_no_res(
        &mut m,
        b_entry,
        Op::CondBranch {
            cond: main_p[3],
            true_dest: b_left,
            false_dest: b_right,
        },
    );
    m.blocks[b_left.index()].preds.push(erek_ir::Edge {
        from: b_entry,
        kind: erek_ir::EdgeKind::Normal,
    });
    m.blocks[b_right.index()].preds.push(erek_ir::Edge {
        from: b_entry,
        kind: erek_ir::EdgeKind::Normal,
    });

    // Wave 1 delivers `ti = true, tv = false` (`u_inst`); Wave 3 delivers `tv = true` (`hop2(raw_hook)`).
    let (_, fast_ti) = emit_v(&mut m, b_left, Op::Mov { src: u_inst });
    emit_no_res(&mut m, b_left, Op::Branch { dest: b_join });

    let (_, h2_tv_clos) = mk_closure(&mut m, b_right, hop2_tv, 1);
    let (_, slow_tv) = emit_v(
        &mut m,
        b_right,
        Op::Call {
            callee: h2_tv_clos,
            this: None,
            args: vec![raw_hook],
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_right, Op::Branch { dest: b_join });

    m.blocks[b_join.index()].preds.push(erek_ir::Edge {
        from: b_left,
        kind: erek_ir::EdgeKind::Normal,
    });
    m.blocks[b_join.index()].preds.push(erek_ir::Edge {
        from: b_right,
        kind: erek_ir::EdgeKind::Normal,
    });
    let (_, arg_phi) = emit_v(
        &mut m,
        b_join,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_left, fast_ti),
                PhiInput::normal(b_right, slow_tv),
            ],
        },
    );
    let undef_v = const_undef_v(&mut m, b_join);
    let (_, cs_clos) = mk_closure(&mut m, b_join, call_sink, 1);
    let (_, cs_call_m) = emit_v(
        &mut m,
        b_join,
        Op::LoadProp {
            object: cs_clos,
            name: call_sym,
        },
    );
    let _ = emit_v(
        &mut m,
        b_join,
        Op::Call {
            callee: cs_call_m,
            this: Some(cs_clos),
            args: vec![undef_v, arg_phi],
            kind: CallKind::Dynamic,
        },
    );

    let (_, as_clos) = mk_closure(&mut m, b_join, apply_sink, 1);
    let (_, as_apply_m) = emit_v(
        &mut m,
        b_join,
        Op::LoadProp {
            object: as_clos,
            name: apply_sym,
        },
    );
    let (_, apply_arr) = mk_plain_arr(&mut m, b_join);
    let idx0_join = const_num_v(&mut m, b_join, 0.0);
    emit_no_res(
        &mut m,
        b_join,
        Op::StorePropIdx {
            object: apply_arr,
            index: idx0_join,
            value: arg_phi,
        },
    );
    let _ = emit_v(
        &mut m,
        b_join,
        Op::Call {
            callee: as_apply_m,
            this: Some(as_clos),
            args: vec![undef_v, apply_arr],
            kind: CallKind::Dynamic,
        },
    );

    // Also unpack `loaded_arr` (whose nested `elem_child` gains `tainted_proto` in Wave 3) via `apply`.
    let (nested_elem_proto_sink, b_nes, nes_p) =
        add_fn_in_class(&mut m, cid, "nested_elem_sink", FunctionKind::Function, 1);
    let idx0_nes = const_num_v(&mut m, b_nes, 0.0);
    let (_, nes_el) = emit_v(
        &mut m,
        b_nes,
        Op::LoadPropIdx {
            object: nes_p[3],
            index: idx0_nes,
        },
    );
    let (nested_elem_proto_invoke, nes_r) = emit_v(
        &mut m,
        b_nes,
        Op::Call {
            callee: nes_el,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_nes, Op::Return { value: Some(nes_r) });

    let (_, nes_clos) = mk_closure(&mut m, b_join, nested_elem_proto_sink, 1);
    let (_, nes_apply_m) = emit_v(
        &mut m,
        b_join,
        Op::LoadProp {
            object: nes_clos,
            name: apply_sym,
        },
    );
    let _ = emit_v(
        &mut m,
        b_join,
        Op::Call {
            callee: nes_apply_m,
            this: Some(nes_clos),
            args: vec![undef_v, loaded_arr],
            kind: CallKind::Dynamic,
        },
    );
    // Include an actual `CallKind::Apply` reflective spread (`clean_fn.apply(...spread_pack)`)
    // so `solver.has_any_reflective_spread` is genuinely `true` while testing `sole_inst_cache`
    // suppression and `delta_esc \ delta_csites`!
    let (_, clean_refl_clos) = mk_closure(&mut m, b_join, clean_fn, 0);
    let (_, clean_refl_apply_m) = emit_v(
        &mut m,
        b_join,
        Op::LoadProp {
            object: clean_refl_clos,
            name: apply_sym,
        },
    );
    let (_, clean_spread_pack) = mk_plain_arr(&mut m, b_join);
    let _ = emit_v(
        &mut m,
        b_join,
        Op::Call {
            callee: clean_refl_apply_m,
            this: Some(clean_refl_clos),
            args: vec![clean_spread_pack],
            kind: CallKind::Apply,
        },
    );
    emit_no_res(&mut m, b_join, Op::Return { value: None });
    assert!(verify_module(&m).errors.is_empty());

    let links = ModuleLinkTable::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);
    let mut unsealed = FuncBitSet::new(m.functions.len());
    unsealed.set(unsealed_ctor.index());

    // 1. NoAliasOracle + independent field-insensitive superset oracle check.
    let reopened_no_pta =
        assert_sparse_sound_against_fi_oracle(&m, &links, &base_cg, &unsealed, false);
    assert!(reopened_no_pta.contains(esc_subsite_call.index()));
    assert!(!reopened_no_pta.contains(clean_subsite_call.index()));
    assert!(reopened_no_pta.contains(refl_call_invoke.index()));
    assert!(reopened_no_pta.contains(refl_apply_invoke.index()));
    assert!(reopened_no_pta.contains(nested_elem_proto_invoke.index()));

    // 2. Full Rung-2 PTA (`is_whole_module_rung2 == true`) exercising `delta_esc \ delta_csites`!
    let pta_parts = analyze_with_links_and_roots(&m, &links, &base_cg, &PtaConfig::default(), None)
        .into_parts();
    let r2_oracle = Rung2AliasOracle::new(&m, pta_parts.tables.clone(), pta_parts.stats);
    let reopened_r2 = assert_sparse_matches_dense(&m, &links, &base_cg, &r2_oracle, &unsealed);
    assert!(reopened_r2.contains(esc_subsite_call.index()));
    assert!(!reopened_r2.contains(clean_subsite_call.index()));
    assert!(reopened_r2.contains(refl_call_invoke.index()));
    assert!(reopened_r2.contains(refl_apply_invoke.index()));
    assert!(reopened_r2.contains(nested_elem_proto_invoke.index()));

    let closed_r2 =
        ClosedDispatchIndex::build_default(&m, &links, &pta_parts.graph, &r2_oracle, None);
    assert!(closed_r2.status().is_converged());
    assert!(!closed_r2.is_call_closed(esc_subsite_call));
    assert!(closed_r2.is_call_closed(sealed_clean_call));
    assert!(!closed_r2.is_call_closed(refl_call_invoke));
    assert!(!closed_r2.is_call_closed(refl_apply_invoke));
    assert!(!closed_r2.is_call_closed(nested_elem_proto_invoke));
}

#[test]
fn lazy_field_batch_lane_backfill_70_batches_and_unaliased_spread_cone() {
    let mut m = Module::new();
    let cid = add_record_class(
        &mut m,
        "Lcom.app/lazy_field_batch_70;",
        "com.app/lazy_field_batch_70",
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );
    let (unsealed_ctor, b_uct, uct_p) =
        add_fn_in_class(&mut m, cid, "Unsealed", FunctionKind::Constructor, 0);
    emit_no_res(
        &mut m,
        b_uct,
        Op::Return {
            value: Some(uct_p[2]),
        },
    );
    let (clean_fn, b_cf, _) = add_fn_in_class(&mut m, cid, "clean_fn", FunctionKind::Function, 0);
    let c1 = const_num_v(&mut m, b_cf, 1.0);
    emit_no_res(&mut m, b_cf, Op::Return { value: Some(c1) });

    let (_, b_main, main_p) =
        add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function, 1);
    let u_cls = mk_class(&mut m, b_main, unsealed_ctor, &[]);
    let (_, u_inst) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: u_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_object_define_property(&mut m, b_main, u_inst, "hook");
    let hook_sym = m.sym.intern("hook");
    let item_sym = m.sym.intern("item");
    let cb_sym = m.sym.intern("cb");
    let (_, tainted_hook) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: u_inst,
            name: hook_sym,
        },
    );
    let (_, clean_clos) = mk_closure(&mut m, b_main, clean_fn, 0);

    // Build two disjoint 18-site merged holder values (`> 16` threshold in `prepare_subsite_write`
    // / `write_target_csites_field_prepared`!), then store 70 distinct 8-site subsite batches
    // (`0..35` onto `clean_merged_holder.item`, `35..70` onto `hazard_merged_holder.item`) so
    // `FieldBatchLane::record_bid` on `"item"` genuinely crosses `64 -> 65..70` and backfills
    // `word_to_locals`!
    let mut clean_target_holders = Vec::with_capacity(18);
    let (_, clean_holder_arr) = mk_plain_arr(&mut m, b_main);
    for h_i in 0..18usize {
        let (_, th) = mk_plain_obj(&mut m, b_main);
        let idx_hi = const_num_v(&mut m, b_main, h_i as f64);
        emit_no_res(
            &mut m,
            b_main,
            Op::StorePropIdx {
                object: clean_holder_arr,
                index: idx_hi,
                value: th,
            },
        );
        clean_target_holders.push(th);
    }
    let (_, clean_merged_holder) = emit_v(
        &mut m,
        b_main,
        Op::LoadPropDyn {
            object: clean_holder_arr,
            key: main_p[3],
        },
    );

    let mut hazard_target_holders = Vec::with_capacity(18);
    let (_, hazard_holder_arr) = mk_plain_arr(&mut m, b_main);
    for h_i in 0..18usize {
        let (_, th) = mk_plain_obj(&mut m, b_main);
        let idx_hi = const_num_v(&mut m, b_main, h_i as f64);
        emit_no_res(
            &mut m,
            b_main,
            Op::StorePropIdx {
                object: hazard_holder_arr,
                index: idx_hi,
                value: th,
            },
        );
        hazard_target_holders.push(th);
    }
    let (_, hazard_merged_holder) = emit_v(
        &mut m,
        b_main,
        Op::LoadPropDyn {
            object: hazard_holder_arr,
            key: main_p[3],
        },
    );

    for idx in 0..70usize {
        let (_, pack_arr) = mk_plain_arr(&mut m, b_main);
        for s_i in 0..8usize {
            let (_, sub) = mk_plain_obj(&mut m, b_main);
            let fn_v = if idx == 68 && s_i == 7 {
                tainted_hook
            } else {
                clean_clos
            };
            emit_no_res(
                &mut m,
                b_main,
                Op::StoreProp {
                    object: sub,
                    name: cb_sym,
                    value: fn_v,
                },
            );
            let idx_si = const_num_v(&mut m, b_main, s_i as f64);
            emit_no_res(
                &mut m,
                b_main,
                Op::StorePropIdx {
                    object: pack_arr,
                    index: idx_si,
                    value: sub,
                },
            );
        }
        let (_, merged_sub) = emit_v(
            &mut m,
            b_main,
            Op::LoadPropDyn {
                object: pack_arr,
                key: main_p[3],
            },
        );
        let target_holder = if idx < 35 {
            clean_merged_holder
        } else {
            hazard_merged_holder
        };
        emit_no_res(
            &mut m,
            b_main,
            Op::StoreProp {
                object: target_holder,
                name: item_sym,
                value: merged_sub,
            },
        );
    }

    // 20 disjoint singleton-PTA holders `h_i.item = arr_i; Object.assign(dst_i, ...h_i.item)`:
    // exercises `PropWriteBucket` single-drain under `NoAliasOracle` and `by_site.remove(&s)`
    // across 20 disjoint singleton-PTA holders under `Rung2AliasOracle`!
    let obj_sym = m.sym.intern("Object");
    let assign_sym = m.sym.intern("assign");
    let (_, obj_g) = emit_v(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: obj_sym,
            default: None,
        },
    );
    let (_, assign_fn) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: obj_g,
            name: assign_sym,
        },
    );
    let mut spread_dsts = Vec::with_capacity(20);
    for s_idx in 0..20usize {
        let (_, h_i) = mk_plain_obj(&mut m, b_main);
        let (_, dst_i) = mk_plain_obj(&mut m, b_main);
        let (_, src_i) = mk_plain_obj(&mut m, b_main);
        let fn_v = if s_idx == 17 {
            tainted_hook
        } else {
            clean_clos
        };
        emit_no_res(
            &mut m,
            b_main,
            Op::StoreProp {
                object: src_i,
                name: cb_sym,
                value: fn_v,
            },
        );
        let (_, arr_i) = mk_plain_arr(&mut m, b_main);
        let idx0_arr = const_num_v(&mut m, b_main, 0.0);
        emit_no_res(
            &mut m,
            b_main,
            Op::StorePropIdx {
                object: arr_i,
                index: idx0_arr,
                value: src_i,
            },
        );
        emit_no_res(
            &mut m,
            b_main,
            Op::StoreProp {
                object: h_i,
                name: item_sym,
                value: arr_i,
            },
        );
        let (_, ld_hi_item) = emit_v(
            &mut m,
            b_main,
            Op::LoadProp {
                object: h_i,
                name: item_sym,
            },
        );
        let (_, pack_i) = mk_plain_arr(&mut m, b_main);
        let idx0_pk = const_num_v(&mut m, b_main, 0.0);
        let idx1_pk = const_num_v(&mut m, b_main, 1.0);
        emit_no_res(
            &mut m,
            b_main,
            Op::StorePropIdx {
                object: pack_i,
                index: idx0_pk,
                value: dst_i,
            },
        );
        let _ = emit_v(
            &mut m,
            b_main,
            Op::ArraySpread {
                dst: pack_i,
                index: idx1_pk,
                src: ld_hi_item,
            },
        );
        let _ = emit_v(
            &mut m,
            b_main,
            Op::Call {
                callee: assign_fn,
                this: Some(obj_g),
                args: vec![pack_i],
                kind: CallKind::Apply,
            },
        );
        spread_dsts.push(dst_i);
    }

    // Query clean 18-holder member vs tainted 18-holder member (`> 64` batches on `"item"`, post-backfill!).
    let (_, clean_item) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: clean_target_holders[5],
            name: item_sym,
        },
    );
    let (_, clean_cb) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: clean_item,
            name: cb_sym,
        },
    );
    let (clean_batch_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: clean_cb,
            this: Some(clean_item),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    let (_, hazard_item) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: hazard_target_holders[5],
            name: item_sym,
        },
    );
    let (_, hazard_cb) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: hazard_item,
            name: cb_sym,
        },
    );
    let (hazard_batch_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: hazard_cb,
            this: Some(hazard_item),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    let (_, clean_sp_cb) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: spread_dsts[4],
            name: cb_sym,
        },
    );
    let (clean_spread_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: clean_sp_cb,
            this: Some(spread_dsts[4]),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    let (_, hazard_sp_cb) = emit_v(
        &mut m,
        b_main,
        Op::LoadProp {
            object: spread_dsts[17],
            name: cb_sym,
        },
    );
    let (hazard_spread_call, _) = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: hazard_sp_cb,
            this: Some(spread_dsts[17]),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let mut wide_clean_args = Vec::with_capacity(32);
    wide_clean_args.extend_from_slice(&clean_target_holders);
    wide_clean_args.extend_from_slice(&spread_dsts[..14]);
    let _ = emit_v(
        &mut m,
        b_main,
        Op::Call {
            callee: clean_clos,
            this: None,
            args: wide_clean_args,
            kind: CallKind::Dynamic,
        },
    );
    emit_no_res(&mut m, b_main, Op::Return { value: None });
    assert!(verify_module(&m).errors.is_empty());

    let links = ModuleLinkTable::build(&m);
    let cg = CallGraph::build_with_links(&m, &links);
    let mut unsealed = FuncBitSet::new(m.functions.len());
    unsealed.set(unsealed_ctor.index());

    // 1. Unaliased `NoAliasOracle` path (`PropWriteBucket` `holder_sites == None` single-drain).
    let reopened = assert_sparse_sound_against_fi_oracle(&m, &links, &cg, &unsealed, false);
    assert!(!reopened.contains(clean_batch_call.index()));
    assert!(reopened.contains(hazard_batch_call.index()));
    assert!(reopened.contains(hazard_spread_call.index()));

    // 2. Full `Rung2AliasOracle` path (`PropWriteBucket::by_site.remove(&s)` across 20 disjoint
    // singleton-PTA holders + 70-batch 18-target-holder `FieldBatchLane` `word_to_locals` backfill).
    let pta_parts =
        analyze_with_links_and_roots(&m, &links, &cg, &PtaConfig::default(), None).into_parts();
    let r2_oracle = Rung2AliasOracle::new(&m, pta_parts.tables.clone(), pta_parts.stats);
    let reopened_r2 = assert_sparse_matches_dense(&m, &links, &cg, &r2_oracle, &unsealed);
    assert!(!reopened_r2.contains(clean_batch_call.index()));
    assert!(reopened_r2.contains(hazard_batch_call.index()));
    assert!(!reopened_r2.contains(clean_spread_call.index()));
    assert!(reopened_r2.contains(hazard_spread_call.index()));
}
