//! Name resolution for Stage A:
//!
//! 1. [`NameScopes`] — the lexical-environment chain, propagated over the
//!    CFG, resolving `GetLexVar`/`PutLexVar` `{level, slot}` and the
//!    private-name ops to their `NewLexEnvWithName` scope names /
//!    `CreatePrivateNames` registrations. IR gap G1 (registered by
//!    d-P0): unnamed env slots get *cosmetic* synthetic fallbacks
//!    (`v{level}_{slot}`, `ns{index}`) — never fabricated names. Gap G2
//!    (module-local slots) is CLOSED where file evidence exists:
//!    [`module_slot_names`] resolves slot↔name from the TDZ-guard names
//!    and stored definition names; only evidence-free slots keep the
//!    `m{index}` fallback.
//! 2. [`local_name_in`] — `DebugData.local_names` scope extents (mapped
//!    onto lifted instructions by the lift) → temporary names.
//! 3. [`op_name_hint`] — `Sym`s on the defining ops (`LoadProp.name`, …)
//!    as hints.
//!
//! Everything here returns RAW names; legalization/disambiguation is the
//! [`crate::legalize::Legalizer`]'s job at mint time.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::Arc;

use erek_ir::ValueDef;
use erek_ir::consts::ConstView;
use erek_ir::function::DebugData;
use erek_ir::id::{BlockId, ClassId, FuncId, InstId, ValueId};
use erek_ir::module::{EsModule, ExportDecl, ImportDecl, Module};
use erek_ir::op::{EnvBase, ModuleVarKind, Op};

use crate::consts::{ConstMethodRefCache, sym_str};
use crate::ident_set_dag::IdentSetDag;
use crate::legalize::sanitize;

/// Per-record ES module slot bindings for `--split-modules` (#26 Phase 2):
/// separates `External` (`RegularImport`), `Local` (`LocalExport` / `StoreModuleVar`),
/// and `Namespace` (`GetModuleNamespace`) slot indices per owning [`ClassId`].
#[derive(Clone, Debug, Default)]
pub struct RecordModuleEnv {
    /// Disambiguated legalized local identifier per `esm.imports[i]` entry.
    pub import_locals: Vec<String>,
    /// `ldexternalmodulevar idx` → `idx`-th `ImportDecl::Regular.local_name`.
    pub external_slots: BTreeMap<u32, String>,
    /// `ldlocalmodulevar idx` / `stmodulevar idx` → resolved local binding name.
    pub local_slots: BTreeMap<u32, String>,
    /// `getmodulenamespace idx` → `ImportDecl::Namespace.local_name` matching `module_requests[idx]`.
    pub namespace_slots: BTreeMap<u32, String>,
}

impl RecordModuleEnv {
    /// Resolve an external (imported) module slot index.
    pub fn external_name(&self, idx: u32) -> String {
        self.external_slots
            .get(&idx)
            .cloned()
            .unwrap_or_else(|| format!("ext{idx}"))
    }

    /// Resolve a local (exported/module-scoped) module slot index.
    pub fn local_name(&self, idx: u32) -> String {
        self.local_slots
            .get(&idx)
            .cloned()
            .unwrap_or_else(|| module_slot_fallback(idx))
    }
}

/// Module-wide pre-indexed lookup tables shared across per-function Stage A
/// recovery, `classfold`, and Stage C emission (#29).
///
/// Built once in `O(|Module|)` time (instead of rescanning `module.insts`,
/// `module.blocks`, and `module.functions` per function) and `Sync` for
/// parallel `rayon` recovery.
#[derive(Clone, Debug, Default)]
pub struct DecompileIndex {
    /// `func.index()` → first defining parent function in module order.
    parents: Vec<Option<FuncId>>,
    /// `func.index()` → precomputed inherited lexical-environment chain
    /// captured from `parents[func]` (`None` when empty).
    seed_chains: Vec<Option<Arc<[EnvFrame]>>>,
    /// Resolved G2 module-variable slot names (`module_slot_names(module)`).
    pub slot_names: BTreeMap<u32, String>,
    /// Optional per-class isolated ES module slot tables (`build_split`).
    pub per_class_env: Option<HashMap<ClassId, RecordModuleEnv>>,
    /// True when built for single-file emission (`DecompileIndex::build`), so
    /// single-file mode keeps inline `Expr::Closure` emission even when `has_esm`
    /// populates `per_class_env`.
    pub(crate) is_single_file_build: bool,
    /// Precomputed [`erek_ir::ClassRole::ModuleRecord`] entry functions promoted
    /// to split files when built via [`Self::build_split`].
    pub(crate) split_record_entries: Option<BTreeSet<FuncId>>,
    /// Constructors referenced by `DefineClass` / `DefineSendableClass`.
    pub class_ctors: HashSet<FuncId>,
    /// `(level, slot)` → closure bodies stored via `PutLexVar` anywhere in
    /// the module.
    pub lex_closure_stores: HashMap<(u16, u16), BTreeSet<FuncId>>,
    /// Memoized `ConstId` → sorted `MethodRef` [`FuncId`]s (`#103` `P3-DEC-1`).
    pub const_method_refs: ConstMethodRefCache,
    /// Shared persistent Patricia bit-tree arena for descendant bare globals.
    bare_globals_dag: Arc<IdentSetDag>,
    /// `func.index()` → `bare_globals_dag` trie ID of sanitized bare global
    /// names referenced by proper descendants of `func` (`0` = empty).
    descendant_bare_globals_trie: Vec<u32>,
    /// True when any live instruction in `module` is `Op::LoadGlobalObject`.
    has_load_global_object: bool,
    /// `func.index()` → outward chain of enclosing `DefineSendableClass`
    /// demangled/sanitized class identifiers (`level 0` = immediately enclosing
    /// sendable class, `level 1` = next outer sendable class).
    sendable_class_chains: Vec<Vec<String>>,
    /// `func.index()` → expected JS `.length` (`Function::expected_arg_count` /
    /// method affiliate / `DefineClassData::count`) when unambiguous across
    /// definition sites.
    func_expected_lengths: Vec<Option<u16>>,
    /// Functions defined via `Op::DefineMethod` or `Const::MethodRef` (concise
    /// methods / accessors carrying `[[HomeObject]]`).
    pub(crate) concise_method_funcs: HashSet<FuncId>,
    /// Private method functions materialized via `Op::CreatePrivateNames`.
    pub(crate) private_method_funcs: HashSet<FuncId>,
    /// Pre-analyzed `Dialect::StaticArkTS` synthesized closure-carrier classes (`#68`).
    pub(crate) static_lambdas: crate::static_folds::StaticLambdaRegistry,
    /// `class_id.index()` → functions declaring `fd.class_id == class_id` in
    /// strictly ascending [`FuncId`] order (`0..module.functions.len()`).
    class_funcs: Vec<Vec<FuncId>>,
    /// All [`FuncId`]s named `"__erek_hbc_create_generator"` in `module`
    /// (including duplicate helper definitions across merged bundles).
    pub(crate) hbc_create_gen_helpers: BTreeSet<FuncId>,
    /// All [`FuncId`]s named `"__erek_hbc_spawn_async"` in `module`
    /// (including duplicate helper definitions across merged bundles).
    pub(crate) hbc_spawn_async_helpers: BTreeSet<FuncId>,
    /// Module-wide IR inline-reference and constructor-binding summary keeping
    /// lexical-`this` and TS `enum` desugaring invariant across `BatchLimits`.
    pub(crate) desugar_summary: ModuleDesugarSummary,
}

/// Peel `Op::Mov` and `Op::AllocClosure` passthroughs to their underlying
/// [`ValueId`] without any fixed hop cap (cycle-safe, zero heap allocation on
/// 0-hop values).
pub(crate) fn peel_closure_def_val(module: &Module, mut v: ValueId) -> ValueId {
    let mut visited: HashSet<ValueId> = HashSet::new();
    while let Some(ValueDef::Inst(iid)) = module.value(v).map(|vd| vd.def) {
        let Some(inst) = module.inst(iid) else {
            break;
        };
        let next = match &inst.op {
            Op::Mov { src } => *src,
            Op::AllocClosure { func } => *func,
            _ => break,
        };
        if !visited.insert(v) {
            break;
        }
        v = next;
    }
    v
}

/// Resolve `val` (across `Op::Mov` and TDZ hole checks, supporting both direct
/// [`ValueDef::Const`] operands and [`Op::LoadConst`] instructions) to its
/// underlying string constant symbol when `val` is a compile-time string.
fn resolve_const_string_sym(module: &Module, mut val: ValueId) -> Option<erek_ir::Sym> {
    let mut visited: HashSet<ValueId> = HashSet::new();
    while let Some(vdef) = module.value(val).map(|vd| vd.def) {
        match vdef {
            ValueDef::Const(cid) => {
                return match module.consts.get(cid) {
                    Some(ConstView::String(sym)) => Some(sym),
                    _ => None,
                };
            }
            ValueDef::Inst(iid) => {
                let inst = module.inst(iid)?;
                match &inst.op {
                    Op::Mov { src }
                    | Op::ThrowUndefinedIfHole { value: src, .. }
                    | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                        if !visited.insert(val) {
                            return None;
                        }
                        val = *src;
                    }
                    Op::LoadConst(cid) => {
                        return match module.consts.get(*cid) {
                            Some(ConstView::String(sym)) => Some(sym),
                            _ => None,
                        };
                    }
                    _ => return None,
                }
            }
            ValueDef::Param(_) | ValueDef::ExceptionParam(_) => return None,
        }
    }
    None
}

/// Check whether `key` resolves (across `Op::Mov` / TDZ hole checks and either
/// [`ValueDef::Const`] or [`Op::LoadConst`]) to `"prototype"`.
#[inline]
fn is_const_prototype_key(module: &Module, key: ValueId) -> bool {
    resolve_const_string_sym(module, key)
        .is_some_and(|sym| module.sym.as_str(sym) == Some("prototype"))
}

#[inline]
fn lex_kind_tag(kind: erek_ir::LexEnvKind) -> u8 {
    match kind {
        erek_ir::LexEnvKind::Plain => 0,
        erek_ir::LexEnvKind::Sendable => 1,
        erek_ir::LexEnvKind::Patch => 2,
    }
}

/// Module-wide forward reachability set of SSA values carrying a module
/// namespace or external module binding (`Op::GetModuleNamespace` or external
/// `Op::LoadModuleVar`), propagated in `O(|Module|)` across `Mov`, TDZ hole
/// guards, `Phi`, local `StoreModuleVar` -> `LoadModuleVar`, and record-scoped
/// non-`Patch` `PutLexVar` -> `GetLexVar` relays.
struct NamespaceCarriers {
    dense: Vec<bool>,
    oob: HashSet<ValueId>,
}

impl NamespaceCarriers {
    fn from_module(module: &Module) -> Self {
        let n_vals = module.values.len();
        let mut dense = vec![false; n_vals];
        let mut oob: HashSet<ValueId> = HashSet::new();
        let mut work: Vec<ValueId> = Vec::new();
        let mut val_head = vec![u32::MAX; n_vals];
        let mut val_edges: Vec<(ValueId, u32)> = Vec::new();
        let mut oob_val_edges: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
        let mut val_to_mod_stores: HashMap<ValueId, Vec<(ClassId, u32)>> = HashMap::new();
        let mut mod_loads: HashMap<(ClassId, u32), Vec<ValueId>> = HashMap::new();
        let mut val_to_lex_stores: HashMap<ValueId, Vec<(ClassId, u8, u16)>> = HashMap::new();
        let mut lex_loads: HashMap<(ClassId, u8, u16), Vec<ValueId>> = HashMap::new();

        let mark = |v: ValueId,
                    dense: &mut [bool],
                    oob: &mut HashSet<ValueId>,
                    work: &mut Vec<ValueId>| {
            if let Some(slot) = dense.get_mut(v.index()) {
                if !*slot {
                    *slot = true;
                    work.push(v);
                }
            } else if oob.insert(v) {
                work.push(v);
            }
        };

        for fd in &module.functions {
            let owner_cid = fd.class_id;
            for &bid in &fd.blocks {
                let Some(block) = module.block(bid) else {
                    continue;
                };
                for &iid in &block.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::GetModuleNamespace { .. }
                        | Op::LoadModuleVar {
                            kind:
                                ModuleVarKind::External
                                | ModuleVarKind::SendableExternal
                                | ModuleVarKind::Lazy
                                | ModuleVarKind::LazySendable,
                            ..
                        } => {
                            if let Some(res) = inst.result {
                                mark(res, &mut dense, &mut oob, &mut work);
                            }
                        }
                        Op::Mov { src }
                        | Op::ThrowUndefinedIfHole { value: src, .. }
                        | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                            if let Some(res) = inst.result {
                                if let Some(h) = val_head.get_mut(src.index()) {
                                    let idx = val_edges.len() as u32;
                                    val_edges.push((res, *h));
                                    *h = idx;
                                } else {
                                    oob_val_edges.entry(*src).or_default().push(res);
                                }
                            }
                        }
                        Op::Phi { entries } => {
                            if let Some(res) = inst.result {
                                for entry in entries {
                                    if let Some(h) = val_head.get_mut(entry.value.index()) {
                                        let idx = val_edges.len() as u32;
                                        val_edges.push((res, *h));
                                        *h = idx;
                                    } else {
                                        oob_val_edges.entry(entry.value).or_default().push(res);
                                    }
                                }
                            }
                        }
                        Op::StoreModuleVar { index, value } => {
                            val_to_mod_stores
                                .entry(*value)
                                .or_default()
                                .push((owner_cid, *index));
                        }
                        Op::LoadModuleVar {
                            index,
                            kind: ModuleVarKind::Local | ModuleVarKind::SendableLocal,
                        } => {
                            if let Some(res) = inst.result {
                                mod_loads.entry((owner_cid, *index)).or_default().push(res);
                            }
                        }
                        Op::PutLexVar {
                            slot, value, kind, ..
                        } if *kind != erek_ir::LexEnvKind::Patch => {
                            val_to_lex_stores.entry(*value).or_default().push((
                                owner_cid,
                                lex_kind_tag(*kind),
                                *slot,
                            ));
                        }
                        Op::GetLexVar { slot, kind, .. } if *kind != erek_ir::LexEnvKind::Patch => {
                            if let Some(res) = inst.result {
                                lex_loads
                                    .entry((owner_cid, lex_kind_tag(*kind), *slot))
                                    .or_default()
                                    .push(res);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        let mut ns_mod_slots: HashSet<(ClassId, u32)> = HashSet::new();
        let mut ns_lex_slots: HashSet<(ClassId, u8, u16)> = HashSet::new();
        while let Some(v) = work.pop() {
            if let Some(&head_idx) = val_head.get(v.index()) {
                let mut cur = head_idx;
                while cur != u32::MAX {
                    let (dst, next) = val_edges[cur as usize];
                    mark(dst, &mut dense, &mut oob, &mut work);
                    cur = next;
                }
            } else if let Some(dsts) = oob_val_edges.get(&v) {
                for &dst in dsts {
                    mark(dst, &mut dense, &mut oob, &mut work);
                }
            }
            if let Some(mslots) = val_to_mod_stores.get(&v) {
                for &mslot in mslots {
                    if ns_mod_slots.insert(mslot)
                        && let Some(loads) = mod_loads.get(&mslot)
                    {
                        for &dst in loads {
                            mark(dst, &mut dense, &mut oob, &mut work);
                        }
                    }
                }
            }
            if let Some(lslots) = val_to_lex_stores.get(&v) {
                for &lslot in lslots {
                    if ns_lex_slots.insert(lslot)
                        && let Some(loads) = lex_loads.get(&lslot)
                    {
                        for &dst in loads {
                            mark(dst, &mut dense, &mut oob, &mut work);
                        }
                    }
                }
            }
        }

        Self { dense, oob }
    }

    #[inline]
    fn contains(&self, v: ValueId) -> bool {
        self.dense
            .get(v.index())
            .copied()
            .unwrap_or_else(|| self.oob.contains(&v))
    }
}

/// Module-wide IR inline-reference counts and constructor/prototype/heritage
/// binding summary cached on [`DecompileIndex`].
#[derive(Clone, Debug, Default)]
pub(crate) struct ModuleDesugarSummary {
    ir_closure_ref_count: Vec<u32>,
    oob_closure_ref_count: BTreeMap<FuncId, u32>,
    ir_shape_or_class_ref_count: Vec<u32>,
    oob_shape_or_class_ref_count: BTreeMap<FuncId, u32>,
    first_direct_inline_parent: Vec<u32>,
    extra_direct_inline_parents: BTreeMap<FuncId, Vec<FuncId>>,
    inline_parents_of_const: BTreeMap<erek_ir::ConstId, Vec<FuncId>>,
    inline_consts_of_func: BTreeMap<FuncId, Vec<erek_ir::ConstId>>,
    ir_multi_parent_inline: Vec<bool>,
    oob_multi_parent_inline: BTreeSet<FuncId>,
    in_multi_ref_inline_subtree: Vec<bool>,
    has_any_multi_ref_inline_subtree: bool,
    ir_accessor_or_method_def_funcs: HashSet<FuncId>,
    pub(crate) constructed_funcs: HashSet<FuncId>,
    pub(crate) constructed_global_names: BTreeSet<String>,
    pub(crate) constructed_module_names_any: BTreeSet<String>,
    pub(crate) constructed_module_names_by_class: BTreeMap<ClassId, BTreeSet<String>>,
    constructed_lex_dag: IdentSetDag,
    constructed_lex_trie_by_root: BTreeMap<FuncId, u32>,
}

fn single_parent_tree_root_memoized(
    start: FuncId,
    parents: &[Option<FuncId>],
    ir_multi_parent_inline: &[bool],
    oob_multi_parent_inline: &BTreeSet<FuncId>,
    memo: &mut HashMap<FuncId, (FuncId, bool)>,
) -> FuncId {
    if let Some(&(r, _)) = memo.get(&start) {
        return r;
    }
    let mut trail: Vec<FuncId> = Vec::new();
    let mut visited: HashSet<FuncId> = HashSet::new();
    let mut cur = start;
    loop {
        if let Some(&(cached_r, hits_cycle)) = memo.get(&cur) {
            if !hits_cycle {
                for &u in &trail {
                    memo.insert(u, (cached_r, false));
                }
                return cached_r;
            }
            let mut running = cached_r;
            for &u in trail.iter().rev() {
                running = running.min(u);
                memo.insert(u, (running, true));
            }
            return running;
        }
        if !visited.insert(cur) {
            let cycle_pos = trail.iter().position(|&x| x == cur).unwrap_or(0);
            let cycle_min = trail[cycle_pos..].iter().copied().min().unwrap_or(cur);
            for &u in &trail[cycle_pos..] {
                memo.insert(u, (cycle_min, true));
            }
            let mut running = cycle_min;
            for &u in trail[..cycle_pos].iter().rev() {
                running = running.min(u);
                memo.insert(u, (running, true));
            }
            return running;
        }
        trail.push(cur);
        let is_multi = ir_multi_parent_inline
            .get(cur.index())
            .copied()
            .unwrap_or_else(|| oob_multi_parent_inline.contains(&cur));
        let next = if is_multi {
            None
        } else {
            parents.get(cur.index()).copied().flatten()
        };
        match next {
            Some(p) => cur = p,
            None => {
                for &u in &trail {
                    memo.insert(u, (cur, false));
                }
                return cur;
            }
        }
    }
}

fn record_inline_parent_witness(
    owner: FuncId,
    target: FuncId,
    first_seen_parent: &mut [u32],
    oob_first_seen_parent: &mut HashMap<FuncId, FuncId>,
    ir_multi_parent_inline: &mut [bool],
    oob_multi_parent_inline: &mut BTreeSet<FuncId>,
) {
    if target == owner {
        return;
    }
    let ti = target.index();
    if ti < first_seen_parent.len() {
        let prev = first_seen_parent[ti];
        if prev == u32::MAX {
            first_seen_parent[ti] = owner.raw();
        } else if prev != owner.raw() {
            ir_multi_parent_inline[ti] = true;
        }
    } else {
        match oob_first_seen_parent.get(&target).copied() {
            None => {
                oob_first_seen_parent.insert(target, owner);
            }
            Some(prev) if prev != owner => {
                oob_multi_parent_inline.insert(target);
            }
            Some(_) => {}
        }
    }
}

impl ModuleDesugarSummary {
    pub(crate) fn build(
        module: &Module,
        method_refs: &ConstMethodRefCache,
        parents: &[Option<FuncId>],
        seed_chains: &[Option<Arc<[EnvFrame]>>],
        slot_names: &BTreeMap<u32, String>,
        per_class_env: Option<&HashMap<ClassId, RecordModuleEnv>>,
    ) -> Self {
        let n = module.functions.len();
        let mut ir_closure_ref_count = vec![0u32; n];
        let mut oob_closure_ref_count: BTreeMap<FuncId, u32> = BTreeMap::new();
        let mut ir_shape_or_class_ref_count = vec![0u32; n];
        let mut oob_shape_or_class_ref_count: BTreeMap<FuncId, u32> = BTreeMap::new();
        let mut first_direct_inline_parent = vec![u32::MAX; n];
        let mut extra_direct_inline_parents: BTreeMap<FuncId, Vec<FuncId>> = BTreeMap::new();
        let mut referenced_inline_consts: BTreeMap<erek_ir::ConstId, (u32, Vec<FuncId>)> =
            BTreeMap::new();
        let mut first_seen_parent = vec![u32::MAX; n];
        let mut oob_first_seen_parent: HashMap<FuncId, FuncId> = HashMap::new();
        let mut ir_multi_parent_inline = vec![false; n];
        let mut oob_multi_parent_inline: BTreeSet<FuncId> = BTreeSet::new();
        let mut ir_accessor_or_method_def_funcs: HashSet<FuncId> = HashSet::new();
        let mut inst_owner = vec![u32::MAX; module.insts.len()];
        let mut ctor_target_vals: Vec<ValueId> = Vec::new();
        let mut class_stored_local_slots: HashSet<(ClassId, u32)> = HashSet::new();

        let bump_closure_by =
            |target: FuncId, delta: u32, dense: &mut [u32], oob: &mut BTreeMap<FuncId, u32>| {
                if let Some(slot) = dense.get_mut(target.index()) {
                    *slot = slot.saturating_add(delta);
                } else {
                    let entry = oob.entry(target).or_insert(0);
                    *entry = entry.saturating_add(delta);
                }
            };

        for (fi, fd) in module.functions.iter().enumerate() {
            let owner_fid = FuncId::new(fi as u32);
            let owner_cid = fd.class_id;
            for &bid in &fd.blocks {
                let Some(block) = module.block(bid) else {
                    continue;
                };
                for &iid in &block.insts {
                    if let Some(slot) = inst_owner.get_mut(iid.index()) {
                        *slot = owner_fid.raw();
                    }
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::DefineFunc { body, .. } => {
                            bump_closure_by(
                                *body,
                                1,
                                &mut ir_closure_ref_count,
                                &mut oob_closure_ref_count,
                            );
                            if *body != owner_fid {
                                let ti = body.index();
                                if ti < first_direct_inline_parent.len() {
                                    let prev = first_direct_inline_parent[ti];
                                    if prev == u32::MAX {
                                        first_direct_inline_parent[ti] = owner_fid.raw();
                                    } else if prev != owner_fid.raw() {
                                        let ex =
                                            extra_direct_inline_parents.entry(*body).or_default();
                                        if ex.last() != Some(&owner_fid) {
                                            ex.push(owner_fid);
                                        }
                                    }
                                } else {
                                    let ex = extra_direct_inline_parents.entry(*body).or_default();
                                    if ex.last() != Some(&owner_fid) {
                                        ex.push(owner_fid);
                                    }
                                }
                                record_inline_parent_witness(
                                    owner_fid,
                                    *body,
                                    &mut first_seen_parent,
                                    &mut oob_first_seen_parent,
                                    &mut ir_multi_parent_inline,
                                    &mut oob_multi_parent_inline,
                                );
                            }
                        }
                        Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                            bump_closure_by(
                                cls.ctor,
                                1,
                                &mut ir_shape_or_class_ref_count,
                                &mut oob_shape_or_class_ref_count,
                            );
                            if cls.ctor != owner_fid {
                                let ti = cls.ctor.index();
                                if ti < first_direct_inline_parent.len() {
                                    let prev = first_direct_inline_parent[ti];
                                    if prev == u32::MAX {
                                        first_direct_inline_parent[ti] = owner_fid.raw();
                                    } else if prev != owner_fid.raw() {
                                        let ex = extra_direct_inline_parents
                                            .entry(cls.ctor)
                                            .or_default();
                                        if ex.last() != Some(&owner_fid) {
                                            ex.push(owner_fid);
                                        }
                                    }
                                } else {
                                    let ex =
                                        extra_direct_inline_parents.entry(cls.ctor).or_default();
                                    if ex.last() != Some(&owner_fid) {
                                        ex.push(owner_fid);
                                    }
                                }
                                record_inline_parent_witness(
                                    owner_fid,
                                    cls.ctor,
                                    &mut first_seen_parent,
                                    &mut oob_first_seen_parent,
                                    &mut ir_multi_parent_inline,
                                    &mut oob_multi_parent_inline,
                                );
                            }
                            if !method_refs.get(cls.members).is_empty() {
                                let entry = referenced_inline_consts
                                    .entry(cls.members)
                                    .or_insert_with(|| (0u32, Vec::new()));
                                entry.0 = entry.0.saturating_add(1);
                                if entry.1.last() != Some(&owner_fid) {
                                    entry.1.push(owner_fid);
                                }
                            }
                            if let Some(h) = cls.heritage {
                                ctor_target_vals.push(h);
                            }
                        }
                        Op::AllocObject { shape }
                        | Op::AllocArray { shape: Some(shape) }
                        | Op::LoadConst(shape)
                        | Op::CreatePrivateNames { names: shape, .. } => {
                            if !method_refs.get(*shape).is_empty() {
                                let entry = referenced_inline_consts
                                    .entry(*shape)
                                    .or_insert_with(|| (0u32, Vec::new()));
                                entry.0 = entry.0.saturating_add(1);
                                if entry.1.last() != Some(&owner_fid) {
                                    entry.1.push(owner_fid);
                                }
                            }
                        }
                        Op::DefineMethod { func, .. } => {
                            let root = peel_closure_def_val(module, *func);
                            if let Some(ValueDef::Inst(diid)) = module.value(root).map(|v| v.def)
                                && let Some(dinst) = module.inst(diid)
                                && let Op::DefineFunc { body, .. } = &dinst.op
                            {
                                ir_accessor_or_method_def_funcs.insert(*body);
                            } else if let Some(body) =
                                crate::classfold::peel_closure_body(module, *func)
                            {
                                ir_accessor_or_method_def_funcs.insert(body);
                            }
                        }
                        Op::DefineGetterSetterByValue { getter, setter, .. } => {
                            for &acc in [getter, setter] {
                                let root = peel_closure_def_val(module, acc);
                                if let Some(ValueDef::Inst(diid)) =
                                    module.value(root).map(|v| v.def)
                                    && let Some(dinst) = module.inst(diid)
                                    && let Op::DefineFunc { body, .. } = &dinst.op
                                {
                                    ir_accessor_or_method_def_funcs.insert(*body);
                                }
                            }
                        }
                        Op::StoreModuleVar { index: sidx, .. } => {
                            class_stored_local_slots.insert((owner_cid, *sidx));
                        }
                        Op::Call {
                            callee,
                            kind: erek_ir::op::CallKind::New | erek_ir::op::CallKind::NewSpread,
                            ..
                        } => {
                            ctor_target_vals.push(*callee);
                        }
                        Op::LoadProp { object, name }
                        | Op::StoreProp { object, name, .. }
                        | Op::StoreOwnPropName { object, name, .. }
                            if module.sym.as_str(*name) == Some("prototype") =>
                        {
                            ctor_target_vals.push(*object);
                        }
                        Op::LoadPropDyn { object, key }
                        | Op::StorePropDyn { object, key, .. }
                        | Op::StoreOwnPropDyn { object, key, .. }
                            if is_const_prototype_key(module, *key) =>
                        {
                            ctor_target_vals.push(*object);
                        }
                        Op::Compare {
                            op: erek_ir::op::CmpOp::InstanceOf,
                            rhs,
                            ..
                        } => {
                            ctor_target_vals.push(*rhs);
                        }
                        _ => {}
                    }
                }
            }
        }

        let mut inline_parents_of_const: BTreeMap<erek_ir::ConstId, Vec<FuncId>> = BTreeMap::new();
        let mut inline_consts_of_func: BTreeMap<FuncId, Vec<erek_ir::ConstId>> = BTreeMap::new();
        for (cid, (site_count, cparents)) in referenced_inline_consts {
            for &m in method_refs.get(cid) {
                bump_closure_by(
                    m,
                    site_count,
                    &mut ir_shape_or_class_ref_count,
                    &mut oob_shape_or_class_ref_count,
                );
                inline_consts_of_func.entry(m).or_default().push(cid);
                let mut fed = 0u8;
                for &cp in &cparents {
                    if cp != m {
                        record_inline_parent_witness(
                            cp,
                            m,
                            &mut first_seen_parent,
                            &mut oob_first_seen_parent,
                            &mut ir_multi_parent_inline,
                            &mut oob_multi_parent_inline,
                        );
                        fed += 1;
                        if fed == 2 {
                            break;
                        }
                    }
                }
            }
            inline_parents_of_const.insert(cid, cparents);
        }

        let mut constructed_funcs: HashSet<FuncId> = HashSet::new();
        let mut constructed_global_names: BTreeSet<String> = BTreeSet::new();
        let mut constructed_module_names_any: BTreeSet<String> = BTreeSet::new();
        let mut constructed_module_names_by_class: BTreeMap<ClassId, BTreeSet<String>> =
            BTreeMap::new();
        let mut constructed_lex_dag = IdentSetDag::new();
        let mut constructed_lex_trie_by_root: BTreeMap<FuncId, u32> = BTreeMap::new();

        if !ctor_target_vals.is_empty() {
            let any_class_has_esm = (0..module.classes.len())
                .any(|i| module.class_es_module(ClassId::new(i as u32)).is_some());

            // Pre-index global/module stores once in O(|Module|) so cross-function
            // and cross-initializer alias chains (`G = F; new G()`) resolve in a
            // single linear backward carrier pass.
            let mut stores_by_global_name: HashMap<String, Vec<ValueId>> = HashMap::new();
            let mut stores_by_class_local_slot: HashMap<(ClassId, u32), Vec<ValueId>> =
                HashMap::new();
            let mut stores_by_any_local_slot: HashMap<u32, Vec<ValueId>> = HashMap::new();
            let mut stores_by_class_slot_name: HashMap<(ClassId, String), Vec<ValueId>> =
                HashMap::new();
            let mut stores_by_any_slot_name: HashMap<String, Vec<ValueId>> = HashMap::new();

            for fd in &module.functions {
                let owner_cid = fd.class_id;
                for &bid in &fd.blocks {
                    let Some(block) = module.block(bid) else {
                        continue;
                    };
                    for &iid in &block.insts {
                        let Some(inst) = module.inst(iid) else {
                            continue;
                        };
                        match &inst.op {
                            Op::StoreGlobal { name, value }
                            | Op::TryStoreGlobal { name, value }
                            | Op::StoreGlobalRecord { name, value, .. } => {
                                let clean = sanitize(&sym_str(module, *name));
                                stores_by_global_name.entry(clean).or_default().push(*value);
                            }
                            Op::StoreModuleVar { index: sidx, value } => {
                                stores_by_class_local_slot
                                    .entry((owner_cid, *sidx))
                                    .or_default()
                                    .push(*value);
                                stores_by_any_local_slot
                                    .entry(*sidx)
                                    .or_default()
                                    .push(*value);
                                if let Some(env) = per_class_env.and_then(|m| m.get(&owner_cid)) {
                                    let lname = env.local_name(*sidx);
                                    stores_by_class_slot_name
                                        .entry((owner_cid, lname.clone()))
                                        .or_default()
                                        .push(*value);
                                    stores_by_any_slot_name
                                        .entry(lname)
                                        .or_default()
                                        .push(*value);
                                }
                                if let Some(sname) = slot_names.get(sidx) {
                                    stores_by_class_slot_name
                                        .entry((owner_cid, sname.clone()))
                                        .or_default()
                                        .push(*value);
                                    stores_by_any_slot_name
                                        .entry(sname.clone())
                                        .or_default()
                                        .push(*value);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }

            // Pre-index regular imports (dense 0-based `sidx -> import_name`) and
            // per-class ESM local exports (`export_name -> Vec<(ClassId, slot, clean_local)>`)
            // once in O(|Imports| + |Exports|).
            let standalone_reg_imports: Vec<erek_ir::Sym> = module
                .imports
                .iter()
                .filter_map(|imp| match imp {
                    ImportDecl::Regular { import_name, .. } => Some(*import_name),
                    ImportDecl::Namespace { .. } => None,
                })
                .collect();
            let mut reg_imports_by_class: HashMap<ClassId, Vec<erek_ir::Sym>> = HashMap::new();
            let mut exports_by_sym: HashMap<erek_ir::Sym, Vec<(ClassId, u32, String)>> =
                HashMap::new();
            let mut indirect_exports_by_sym: HashMap<erek_ir::Sym, Vec<erek_ir::Sym>> =
                HashMap::new();
            for exp in &module.exports {
                if let ExportDecl::Indirect {
                    export_name,
                    import_name,
                    ..
                } = exp
                {
                    indirect_exports_by_sym
                        .entry(*export_name)
                        .or_default()
                        .push(*import_name);
                }
            }
            for ci in 0..module.classes.len() {
                let cid = ClassId::new(ci as u32);
                let Some(esm) = module.class_es_module(cid) else {
                    continue;
                };
                let reg_imps: Vec<erek_ir::Sym> = esm
                    .imports
                    .iter()
                    .filter_map(|imp| match imp {
                        ImportDecl::Regular { import_name, .. } => Some(*import_name),
                        ImportDecl::Namespace { .. } => None,
                    })
                    .collect();
                reg_imports_by_class.insert(cid, reg_imps);

                let mut seen_locals: HashMap<String, u32> = HashMap::new();
                let mut next_slot = 0u32;
                for exp in &esm.exports {
                    match exp {
                        ExportDecl::Local {
                            local_name,
                            export_name,
                        } => {
                            let raw_local = sym_str(module, *local_name);
                            let sidx = *seen_locals.entry(raw_local.clone()).or_insert_with(|| {
                                let s = next_slot;
                                next_slot = next_slot.saturating_add(1);
                                s
                            });
                            exports_by_sym.entry(*export_name).or_default().push((
                                cid,
                                sidx,
                                sanitize(&raw_local),
                            ));
                        }
                        ExportDecl::Indirect {
                            export_name,
                            import_name,
                            ..
                        } => {
                            indirect_exports_by_sym
                                .entry(*export_name)
                                .or_default()
                                .push(*import_name);
                        }
                        ExportDecl::Star { .. } => {}
                    }
                }
            }

            let mut visited_vals = vec![false; module.values.len()];
            let mut oob_visited_vals: HashSet<ValueId> = HashSet::new();
            let mut val_work: Vec<ValueId> = Vec::new();
            let push_val = |v: ValueId,
                            visited_dense: &mut [bool],
                            visited_oob: &mut HashSet<ValueId>,
                            work: &mut Vec<ValueId>| {
                if let Some(slot) = visited_dense.get_mut(v.index()) {
                    if !*slot {
                        *slot = true;
                        work.push(v);
                    }
                } else if visited_oob.insert(v) {
                    work.push(v);
                }
            };

            for v in ctor_target_vals {
                push_val(v, &mut visited_vals, &mut oob_visited_vals, &mut val_work);
            }

            let mut enqueued_globals: HashSet<String> = HashSet::new();
            let mut enqueued_class_slots: HashSet<(ClassId, u32)> = HashSet::new();
            let mut enqueued_any_slots: HashSet<u32> = HashSet::new();
            let mut enqueued_class_names: HashSet<(ClassId, String)> = HashSet::new();
            let mut enqueued_any_names: HashSet<String> = HashSet::new();
            let mut enqueued_export_syms: HashSet<erek_ir::Sym> = HashSet::new();
            let mut export_sym_work: Vec<erek_ir::Sym> = Vec::new();
            let mut ns_carriers: Option<NamespaceCarriers> = None;
            let mut seen_lex_insts: HashSet<InstId> = HashSet::new();
            let mut pending_lex_insts_by_func: BTreeMap<FuncId, BTreeSet<InstId>> = BTreeMap::new();
            enum LexWorkNode {
                Root(FuncId),
                Const(erek_ir::ConstId),
            }
            let mut scopes_cache: HashMap<FuncId, NameScopes> = HashMap::new();
            let mut put_lex_by_func: HashMap<FuncId, (u32, HashMap<u32, Vec<ValueId>>)> =
                HashMap::new();
            let mut lex_root_memo: HashMap<FuncId, (FuncId, bool)> = HashMap::new();
            let mut const_lex_trie: BTreeMap<erek_ir::ConstId, u32> = BTreeMap::new();
            let mut lex_work: VecDeque<LexWorkNode> = VecDeque::new();
            let mut in_lex_root_q: HashSet<FuncId> = HashSet::new();
            let mut in_lex_const_q: HashSet<erek_ir::ConstId> = HashSet::new();

            while !val_work.is_empty()
                || !export_sym_work.is_empty()
                || !pending_lex_insts_by_func.is_empty()
            {
                let mut activate_local_slot =
                    |cid: ClassId,
                     slot_idx: u32,
                     by_cls: &mut BTreeMap<ClassId, BTreeSet<String>>,
                     visited_dense: &mut [bool],
                     visited_oob: &mut HashSet<ValueId>,
                     work: &mut Vec<ValueId>| {
                        let cls_set = by_cls.entry(cid).or_default();
                        let mut env_lname: Option<String> = None;
                        if let Some(env) = per_class_env.and_then(|m| m.get(&cid)) {
                            let ln = env.local_name(slot_idx);
                            cls_set.insert(ln.clone());
                            env_lname = Some(ln);
                        }
                        let fallback_or_global = slot_names
                            .get(&slot_idx)
                            .cloned()
                            .unwrap_or_else(|| module_slot_fallback(slot_idx));
                        cls_set.insert(fallback_or_global.clone());

                        if enqueued_class_slots.insert((cid, slot_idx))
                            && let Some(svs) = stores_by_class_local_slot.get(&(cid, slot_idx))
                        {
                            for &sv in svs {
                                push_val(sv, visited_dense, visited_oob, work);
                            }
                        }
                        if let Some(ref ln) = env_lname
                            && enqueued_class_names.insert((cid, ln.clone()))
                            && let Some(svs) = stores_by_class_slot_name.get(&(cid, ln.clone()))
                        {
                            for &sv in svs {
                                push_val(sv, visited_dense, visited_oob, work);
                            }
                        }
                        if enqueued_class_names.insert((cid, fallback_or_global.clone()))
                            && let Some(svs) =
                                stores_by_class_slot_name.get(&(cid, fallback_or_global.clone()))
                        {
                            for &sv in svs {
                                push_val(sv, visited_dense, visited_oob, work);
                            }
                        }
                        if !any_class_has_esm
                            || !class_stored_local_slots.contains(&(cid, slot_idx))
                        {
                            constructed_module_names_any.insert(fallback_or_global.clone());
                            if enqueued_any_slots.insert(slot_idx)
                                && let Some(svs) = stores_by_any_local_slot.get(&slot_idx)
                            {
                                for &sv in svs {
                                    push_val(sv, visited_dense, visited_oob, work);
                                }
                            }
                            if enqueued_any_names.insert(fallback_or_global.clone())
                                && let Some(svs) = stores_by_any_slot_name.get(&fallback_or_global)
                            {
                                for &sv in svs {
                                    push_val(sv, visited_dense, visited_oob, work);
                                }
                            }
                        }
                    };

                while let Some(v) = val_work.pop() {
                    let Some(ValueDef::Inst(iid)) = module.value(v).map(|vd| vd.def) else {
                        continue;
                    };
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    let owner_raw = inst_owner.get(iid.index()).copied().unwrap_or(u32::MAX);
                    let inst_fid = (owner_raw != u32::MAX).then(|| FuncId::new(owner_raw));
                    let inst_cid = inst_fid
                        .and_then(|fid| module.func(fid))
                        .map_or(ClassId::new(0), |fd| fd.class_id);

                    match &inst.op {
                        Op::Mov { src }
                        | Op::AllocClosure { func: src }
                        | Op::DefineMethod { func: src, .. }
                        | Op::ThrowUndefinedIfHole { value: src, .. }
                        | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                            push_val(
                                *src,
                                &mut visited_vals,
                                &mut oob_visited_vals,
                                &mut val_work,
                            );
                        }
                        Op::Phi { entries } => {
                            for entry in entries {
                                push_val(
                                    entry.value,
                                    &mut visited_vals,
                                    &mut oob_visited_vals,
                                    &mut val_work,
                                );
                            }
                        }
                        Op::DefineFunc { body, .. } => {
                            constructed_funcs.insert(*body);
                        }
                        Op::TryGetGlobal { name, .. } => {
                            let clean = sanitize(&sym_str(module, *name));
                            constructed_global_names.insert(clean.clone());
                            if enqueued_globals.insert(clean.clone())
                                && let Some(svs) = stores_by_global_name.get(&clean)
                            {
                                for &sv in svs {
                                    push_val(
                                        sv,
                                        &mut visited_vals,
                                        &mut oob_visited_vals,
                                        &mut val_work,
                                    );
                                }
                            }
                        }
                        Op::GetLexVar { .. } => {
                            if let Some(fid) = inst_fid
                                && seen_lex_insts.insert(iid)
                            {
                                pending_lex_insts_by_func
                                    .entry(fid)
                                    .or_default()
                                    .insert(iid);
                            }
                        }
                        Op::LoadProp { object, name } => {
                            let carriers = ns_carriers
                                .get_or_insert_with(|| NamespaceCarriers::from_module(module));
                            if carriers.contains(*object) && enqueued_export_syms.insert(*name) {
                                export_sym_work.push(*name);
                            }
                        }
                        Op::LoadPropDyn { object, key } => {
                            if let Some(prop_sym) = resolve_const_string_sym(module, *key) {
                                let carriers = ns_carriers
                                    .get_or_insert_with(|| NamespaceCarriers::from_module(module));
                                if carriers.contains(*object)
                                    && enqueued_export_syms.insert(prop_sym)
                                {
                                    export_sym_work.push(prop_sym);
                                }
                            }
                        }
                        Op::LoadModuleVar { index: sidx, kind } => match kind {
                            ModuleVarKind::Local | ModuleVarKind::SendableLocal => {
                                activate_local_slot(
                                    inst_cid,
                                    *sidx,
                                    &mut constructed_module_names_by_class,
                                    &mut visited_vals,
                                    &mut oob_visited_vals,
                                    &mut val_work,
                                );
                            }
                            ModuleVarKind::External
                            | ModuleVarKind::SendableExternal
                            | ModuleVarKind::Lazy
                            | ModuleVarKind::LazySendable => {
                                if let Some(env) = per_class_env.and_then(|m| m.get(&inst_cid)) {
                                    constructed_module_names_by_class
                                        .entry(inst_cid)
                                        .or_default()
                                        .insert(env.external_name(*sidx));
                                }
                                let reg_slice = reg_imports_by_class
                                    .get(&inst_cid)
                                    .map(Vec::as_slice)
                                    .unwrap_or(&standalone_reg_imports);
                                if let Some(&imp_sym) = reg_slice.get(*sidx as usize)
                                    && enqueued_export_syms.insert(imp_sym)
                                {
                                    export_sym_work.push(imp_sym);
                                }
                            }
                            ModuleVarKind::SendableClass => {}
                        },
                        _ => {}
                    }
                }

                while let Some(cur_sym) = export_sym_work.pop() {
                    if let Some(targets) = exports_by_sym.get(&cur_sym) {
                        for &(exp_cid, exp_sidx, ref clean_local) in targets {
                            constructed_module_names_by_class
                                .entry(exp_cid)
                                .or_default()
                                .insert(clean_local.clone());
                            activate_local_slot(
                                exp_cid,
                                exp_sidx,
                                &mut constructed_module_names_by_class,
                                &mut visited_vals,
                                &mut oob_visited_vals,
                                &mut val_work,
                            );
                        }
                    }
                    if let Some(upstream_syms) = indirect_exports_by_sym.get(&cur_sym) {
                        for &up_sym in upstream_syms {
                            if enqueued_export_syms.insert(up_sym) {
                                export_sym_work.push(up_sym);
                            }
                        }
                    }
                }

                let batch_lex = std::mem::take(&mut pending_lex_insts_by_func);
                let mut direct_put_checks: Vec<(FuncId, u32)> = Vec::new();
                for (fid, iids) in batch_lex {
                    let scopes = scopes_cache.entry(fid).or_insert_with(|| {
                        let seed = seed_chains
                            .get(fid.index())
                            .and_then(Option::as_deref)
                            .unwrap_or(&[]);
                        NameScopes::build_seeded(module, fid, seed, false)
                    });
                    let mut fid_trie = 0u32;
                    for iid in iids {
                        if let Some(raw) = scopes.name_of(iid) {
                            let clean = sanitize(raw);
                            let nid = constructed_lex_dag.intern(&clean);
                            let single = constructed_lex_dag.singleton(nid);
                            fid_trie = constructed_lex_dag.union(fid_trie, single);
                        }
                    }
                    if fid_trie == 0 {
                        continue;
                    }
                    let first_root = single_parent_tree_root_memoized(
                        fid,
                        parents,
                        &ir_multi_parent_inline,
                        &oob_multi_parent_inline,
                        &mut lex_root_memo,
                    );
                    if fid != first_root {
                        direct_put_checks.push((fid, fid_trie));
                    }
                    let slot = constructed_lex_trie_by_root.entry(first_root).or_insert(0);
                    let next = constructed_lex_dag.union(*slot, fid_trie);
                    if next != *slot {
                        *slot = next;
                        if in_lex_root_q.insert(first_root) {
                            lex_work.push_back(LexWorkNode::Root(first_root));
                        }
                    }
                }

                let mut chase_put_lex_trie =
                    |pfid: FuncId, active_trie: u32, dag: &mut IdentSetDag| {
                        if active_trie == 0 {
                            return;
                        }
                        let (unfired_trie, values_by_id) =
                            put_lex_by_func.entry(pfid).or_insert_with(|| {
                                let pscopes = scopes_cache.entry(pfid).or_insert_with(|| {
                                    let pseed = seed_chains
                                        .get(pfid.index())
                                        .and_then(Option::as_deref)
                                        .unwrap_or(&[]);
                                    NameScopes::build_seeded(module, pfid, pseed, false)
                                });
                                let mut unfired = 0u32;
                                let mut map: HashMap<u32, Vec<ValueId>> = HashMap::new();
                                if let Some(pfd) = module.func(pfid) {
                                    for &pbid in &pfd.blocks {
                                        let Some(pblk) = module.block(pbid) else {
                                            continue;
                                        };
                                        for &piid in &pblk.insts {
                                            if let Some(pinst) = module.inst(piid)
                                                && let Op::PutLexVar { value, .. } = &pinst.op
                                                && let Some(praw) = pscopes.name_of(piid)
                                            {
                                                let clean = sanitize(praw);
                                                let nid = dag.intern(&clean);
                                                let s = dag.singleton(nid);
                                                unfired = dag.union(unfired, s);
                                                map.entry(nid).or_default().push(*value);
                                            }
                                        }
                                    }
                                }
                                (unfired, map)
                            });
                        if *unfired_trie == 0 {
                            return;
                        }
                        let mut matched: Vec<u32> = Vec::new();
                        dag.for_each_intersection(active_trie, *unfired_trie, |nid| {
                            matched.push(nid);
                        });
                        for nid in matched {
                            *unfired_trie = dag.remove(*unfired_trie, nid);
                            if let Some(svs) = values_by_id.remove(&nid) {
                                for sv in svs {
                                    push_val(
                                        sv,
                                        &mut visited_vals,
                                        &mut oob_visited_vals,
                                        &mut val_work,
                                    );
                                }
                            }
                        }
                    };

                for (fid, fid_trie) in direct_put_checks {
                    chase_put_lex_trie(fid, fid_trie, &mut constructed_lex_dag);
                }
                while let Some(node) = lex_work.pop_front() {
                    match node {
                        LexWorkNode::Root(cur_root) => {
                            in_lex_root_q.remove(&cur_root);
                            let cur_trie = constructed_lex_trie_by_root
                                .get(&cur_root)
                                .copied()
                                .unwrap_or(0);
                            if cur_trie == 0 {
                                continue;
                            }
                            chase_put_lex_trie(cur_root, cur_trie, &mut constructed_lex_dag);
                            let is_multi = ir_multi_parent_inline
                                .get(cur_root.index())
                                .copied()
                                .unwrap_or_else(|| oob_multi_parent_inline.contains(&cur_root));
                            if !is_multi {
                                continue;
                            }
                            let mut step_parent =
                                |p: FuncId,
                                 dag: &mut IdentSetDag,
                                 by_root: &mut BTreeMap<FuncId, u32>,
                                 in_q: &mut HashSet<FuncId>,
                                 q: &mut VecDeque<LexWorkNode>| {
                                    let pr = single_parent_tree_root_memoized(
                                        p,
                                        parents,
                                        &ir_multi_parent_inline,
                                        &oob_multi_parent_inline,
                                        &mut lex_root_memo,
                                    );
                                    let slot = by_root.entry(pr).or_insert(0);
                                    let next = dag.union(*slot, cur_trie);
                                    if next != *slot {
                                        *slot = next;
                                        if in_q.insert(pr) {
                                            q.push_back(LexWorkNode::Root(pr));
                                        }
                                    }
                                };
                            if let Some(&first_raw) =
                                first_direct_inline_parent.get(cur_root.index())
                                && first_raw != u32::MAX
                            {
                                step_parent(
                                    FuncId::new(first_raw),
                                    &mut constructed_lex_dag,
                                    &mut constructed_lex_trie_by_root,
                                    &mut in_lex_root_q,
                                    &mut lex_work,
                                );
                            }
                            if let Some(extras) = extra_direct_inline_parents.get(&cur_root) {
                                for &ep in extras {
                                    step_parent(
                                        ep,
                                        &mut constructed_lex_dag,
                                        &mut constructed_lex_trie_by_root,
                                        &mut in_lex_root_q,
                                        &mut lex_work,
                                    );
                                }
                            }
                            if let Some(cids) = inline_consts_of_func.get(&cur_root) {
                                for &cid in cids {
                                    let cslot = const_lex_trie.entry(cid).or_insert(0);
                                    let cnext = constructed_lex_dag.union(*cslot, cur_trie);
                                    if cnext != *cslot {
                                        *cslot = cnext;
                                        if in_lex_const_q.insert(cid) {
                                            lex_work.push_back(LexWorkNode::Const(cid));
                                        }
                                    }
                                }
                            }
                        }
                        LexWorkNode::Const(cid) => {
                            in_lex_const_q.remove(&cid);
                            let ct = const_lex_trie.get(&cid).copied().unwrap_or(0);
                            if ct == 0 {
                                continue;
                            }
                            if let Some(cparents) = inline_parents_of_const.get(&cid) {
                                for &cp in cparents {
                                    let pr = single_parent_tree_root_memoized(
                                        cp,
                                        parents,
                                        &ir_multi_parent_inline,
                                        &oob_multi_parent_inline,
                                        &mut lex_root_memo,
                                    );
                                    let slot = constructed_lex_trie_by_root.entry(pr).or_insert(0);
                                    let next = constructed_lex_dag.union(*slot, ct);
                                    if next != *slot {
                                        *slot = next;
                                        if in_lex_root_q.insert(pr) {
                                            lex_work.push_back(LexWorkNode::Root(pr));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            constructed_lex_dag.drop_build_caches();
        }

        let mut in_multi_ref_inline_subtree = vec![false; n];
        let mut subtree_work: Vec<FuncId> = Vec::new();
        let mut visited_subtree_consts: HashSet<erek_ir::ConstId> = HashSet::new();
        for i in 0..n {
            if ir_closure_ref_count[i].saturating_add(ir_shape_or_class_ref_count[i]) > 1 {
                in_multi_ref_inline_subtree[i] = true;
                subtree_work.push(FuncId::new(i as u32));
            }
        }
        let has_any_multi_ref_inline_subtree = !subtree_work.is_empty();
        let push_subtree_child = |child: FuncId, marks: &mut [bool], work: &mut Vec<FuncId>| {
            let ci = child.index();
            if ci < marks.len() && !marks[ci] {
                marks[ci] = true;
                work.push(child);
            }
        };
        while let Some(cur_fid) = subtree_work.pop() {
            let Some(fd) = module.func(cur_fid) else {
                continue;
            };
            for &bid in &fd.blocks {
                let Some(block) = module.block(bid) else {
                    continue;
                };
                for &iid in &block.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::DefineFunc { body, .. } => {
                            push_subtree_child(
                                *body,
                                &mut in_multi_ref_inline_subtree,
                                &mut subtree_work,
                            );
                        }
                        Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                            push_subtree_child(
                                cls.ctor,
                                &mut in_multi_ref_inline_subtree,
                                &mut subtree_work,
                            );
                            if visited_subtree_consts.insert(cls.members) {
                                for &child in method_refs.get(cls.members) {
                                    push_subtree_child(
                                        child,
                                        &mut in_multi_ref_inline_subtree,
                                        &mut subtree_work,
                                    );
                                }
                            }
                        }
                        Op::AllocObject { shape }
                        | Op::AllocArray { shape: Some(shape) }
                        | Op::LoadConst(shape)
                        | Op::CreatePrivateNames { names: shape, .. } => {
                            if visited_subtree_consts.insert(*shape) {
                                for &child in method_refs.get(*shape) {
                                    push_subtree_child(
                                        child,
                                        &mut in_multi_ref_inline_subtree,
                                        &mut subtree_work,
                                    );
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        Self {
            ir_closure_ref_count,
            oob_closure_ref_count,
            ir_shape_or_class_ref_count,
            oob_shape_or_class_ref_count,
            first_direct_inline_parent,
            extra_direct_inline_parents,
            inline_parents_of_const,
            inline_consts_of_func,
            ir_multi_parent_inline,
            oob_multi_parent_inline,
            in_multi_ref_inline_subtree,
            has_any_multi_ref_inline_subtree,
            ir_accessor_or_method_def_funcs,
            constructed_funcs,
            constructed_global_names,
            constructed_module_names_any,
            constructed_module_names_by_class,
            constructed_lex_dag,
            constructed_lex_trie_by_root,
        }
    }

    #[inline]
    pub(crate) fn closure_refs(&self, fid: FuncId) -> u32 {
        self.ir_closure_ref_count
            .get(fid.index())
            .copied()
            .or_else(|| self.oob_closure_ref_count.get(&fid).copied())
            .unwrap_or(0)
    }

    #[inline]
    pub(crate) fn shape_or_class_refs(&self, fid: FuncId) -> u32 {
        self.ir_shape_or_class_ref_count
            .get(fid.index())
            .copied()
            .or_else(|| self.oob_shape_or_class_ref_count.get(&fid).copied())
            .unwrap_or(0)
    }

    #[inline]
    pub(crate) fn total_inline_refs(&self, fid: FuncId) -> u32 {
        self.closure_refs(fid)
            .saturating_add(self.shape_or_class_refs(fid))
    }

    #[inline]
    pub(crate) fn is_multi_parent_inline(&self, fid: FuncId) -> bool {
        self.ir_multi_parent_inline
            .get(fid.index())
            .copied()
            .unwrap_or_else(|| self.oob_multi_parent_inline.contains(&fid))
    }

    #[inline]
    pub(crate) fn for_each_direct_inline_parent(&self, fid: FuncId, mut f: impl FnMut(FuncId)) {
        if let Some(&first_raw) = self.first_direct_inline_parent.get(fid.index())
            && first_raw != u32::MAX
        {
            f(FuncId::new(first_raw));
        }
        if let Some(extras) = self.extra_direct_inline_parents.get(&fid) {
            for &ep in extras {
                f(ep);
            }
        }
    }

    #[inline]
    pub(crate) fn inline_consts_of(&self, fid: FuncId) -> &[erek_ir::ConstId] {
        self.inline_consts_of_func
            .get(&fid)
            .map_or(&[], Vec::as_slice)
    }

    #[inline]
    pub(crate) fn inline_parents_of_const(&self, cid: erek_ir::ConstId) -> &[FuncId] {
        self.inline_parents_of_const
            .get(&cid)
            .map_or(&[], Vec::as_slice)
    }

    #[inline]
    pub(crate) fn is_multi_ref_inline(&self, fid: FuncId) -> bool {
        self.total_inline_refs(fid) > 1 || self.is_multi_parent_inline(fid)
    }

    #[inline]
    pub(crate) fn is_in_multi_ref_inline_subtree(&self, fid: FuncId) -> bool {
        self.in_multi_ref_inline_subtree
            .get(fid.index())
            .copied()
            .unwrap_or(false)
    }

    #[inline]
    pub(crate) fn has_any_multi_ref_inline_subtree(&self) -> bool {
        self.has_any_multi_ref_inline_subtree
    }

    #[inline]
    pub(crate) fn is_multi_or_non_closure_ref(&self, fid: FuncId) -> bool {
        self.closure_refs(fid) > 1
            || self.shape_or_class_refs(fid) > 0
            || self.ir_accessor_or_method_def_funcs.contains(&fid)
    }

    #[inline]
    pub(crate) fn is_non_arrow_func(&self, fid: FuncId) -> bool {
        self.is_multi_ref_inline(fid)
            || self.shape_or_class_refs(fid) > 0
            || self.ir_accessor_or_method_def_funcs.contains(&fid)
            || self.constructed_funcs.contains(&fid)
    }

    #[inline]
    pub(crate) fn is_constructed_module_name(&self, cid: ClassId, clean_name: &str) -> bool {
        self.constructed_module_names_any.contains(clean_name)
            || self
                .constructed_module_names_by_class
                .get(&cid)
                .is_some_and(|s| s.contains(clean_name))
    }

    #[inline]
    pub(crate) fn is_constructed_global_name(&self, clean_name: &str) -> bool {
        self.constructed_global_names.contains(clean_name)
    }

    #[inline]
    pub(crate) fn is_constructed_lex_name(&self, tree_root: FuncId, clean_name: &str) -> bool {
        self.constructed_lex_trie_by_root
            .get(&tree_root)
            .is_some_and(|&trie| self.constructed_lex_dag.contains_str(trie, clean_name))
    }

    pub(crate) fn desugar_summary_approx_heap_bytes(&self) -> u64 {
        use crate::emit::prepared::{
            btreemap_heap_bytes, btreeset_heap_bytes, hashset_plain_heap_bytes, string_heap_bytes,
            vec_plain_heap_bytes,
        };

        vec_plain_heap_bytes(&self.ir_closure_ref_count)
            .saturating_add(btreemap_heap_bytes(
                &self.oob_closure_ref_count,
                |_| 0,
                |_| 0,
            ))
            .saturating_add(vec_plain_heap_bytes(&self.ir_shape_or_class_ref_count))
            .saturating_add(btreemap_heap_bytes(
                &self.oob_shape_or_class_ref_count,
                |_| 0,
                |_| 0,
            ))
            .saturating_add(vec_plain_heap_bytes(&self.first_direct_inline_parent))
            .saturating_add(btreemap_heap_bytes(
                &self.extra_direct_inline_parents,
                |_| 0,
                vec_plain_heap_bytes,
            ))
            .saturating_add(btreemap_heap_bytes(
                &self.inline_parents_of_const,
                |_| 0,
                vec_plain_heap_bytes,
            ))
            .saturating_add(btreemap_heap_bytes(
                &self.inline_consts_of_func,
                |_| 0,
                vec_plain_heap_bytes,
            ))
            .saturating_add(vec_plain_heap_bytes(&self.ir_multi_parent_inline))
            .saturating_add(btreeset_heap_bytes(&self.oob_multi_parent_inline, |_| 0))
            .saturating_add(vec_plain_heap_bytes(&self.in_multi_ref_inline_subtree))
            .saturating_add(hashset_plain_heap_bytes(
                &self.ir_accessor_or_method_def_funcs,
            ))
            .saturating_add(hashset_plain_heap_bytes(&self.constructed_funcs))
            .saturating_add(btreeset_heap_bytes(
                &self.constructed_global_names,
                string_heap_bytes,
            ))
            .saturating_add(btreeset_heap_bytes(
                &self.constructed_module_names_any,
                string_heap_bytes,
            ))
            .saturating_add(btreemap_heap_bytes(
                &self.constructed_module_names_by_class,
                |_| 0,
                |set| btreeset_heap_bytes(set, string_heap_bytes),
            ))
            .saturating_add(self.constructed_lex_dag.approx_heap_bytes())
            .saturating_add(btreemap_heap_bytes(
                &self.constructed_lex_trie_by_root,
                |_| 0,
                |_| 0,
            ))
    }
}

/// Visit every instruction belonging to a live function block (`fd.blocks`
/// across `module.functions` in deterministic `(FuncId, block, inst)` order),
/// skipping instructions stranded in `module.insts` / `module.blocks` after
/// dead-block sweeping (`#113`).
#[inline]
pub(crate) fn for_each_live_inst<F: FnMut(&erek_ir::function::Inst)>(module: &Module, mut f: F) {
    for fd in &module.functions {
        for &bid in &fd.blocks {
            let Some(block) = module.block(bid) else {
                continue;
            };
            for &iid in &block.insts {
                if let Some(inst) = module.inst(iid) {
                    f(inst);
                }
            }
        }
    }
}

impl DecompileIndex {
    /// Build all module-wide decompile lookup tables in one linear pass.
    pub fn build(module: &Module) -> Self {
        let const_method_refs = ConstMethodRefCache::build(module);
        let n_funcs = module.functions.len();
        let mut parents = vec![None; n_funcs];
        let mut direct_defined_parents: Vec<Vec<FuncId>> = vec![Vec::new(); n_funcs];
        let mut parents_of_defined_const: BTreeMap<erek_ir::ConstId, Vec<FuncId>> = BTreeMap::new();
        let mut bare_globals_dag = IdentSetDag::new();
        let mut own_bare_globals_trie: Vec<u32> = vec![0; n_funcs];
        let mut class_ctors = HashSet::new();
        let mut private_method_funcs = HashSet::new();
        let mut seen_priv_consts: HashSet<erek_ir::ConstId> = HashSet::new();
        let mut has_load_global_object = false;
        let mut lex_closure_stores: HashMap<(u16, u16), BTreeSet<FuncId>> = HashMap::new();
        let mut class_funcs: Vec<Vec<FuncId>> = vec![Vec::new(); module.classes.len()];
        let mut hbc_create_gen_helpers: BTreeSet<FuncId> = BTreeSet::new();
        let mut hbc_spawn_async_helpers: BTreeSet<FuncId> = BTreeSet::new();
        for (fi, f) in module.functions.iter().enumerate() {
            let p = FuncId::new(fi as u32);
            if let Some(bucket) = class_funcs.get_mut(f.class_id.index()) {
                bucket.push(p);
            }
            match module.sym.resolve(f.name) {
                Some("__erek_hbc_create_generator") => {
                    hbc_create_gen_helpers.insert(p);
                }
                Some("__erek_hbc_spawn_async") => {
                    hbc_spawn_async_helpers.insert(p);
                }
                _ => {}
            }
            for &b in &f.blocks {
                let Some(block) = module.block(b) else {
                    continue;
                };
                for &iid in &block.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::TryGetGlobal { name, .. }
                        | Op::StoreGlobal { name, .. }
                        | Op::StoreGlobalRecord { name, .. }
                        | Op::TryStoreGlobal { name, .. } => {
                            let clean = sanitize(&sym_str(module, *name));
                            let gid = bare_globals_dag.intern(&clean);
                            let single = bare_globals_dag.singleton(gid);
                            own_bare_globals_trie[fi] =
                                bare_globals_dag.union(own_bare_globals_trie[fi], single);
                        }
                        Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                            class_ctors.insert(cls.ctor);
                        }
                        Op::CreatePrivateNames { names, .. } => {
                            if seen_priv_consts.insert(*names) {
                                for_each_private_method_in_const(module, *names, |mf| {
                                    private_method_funcs.insert(mf);
                                });
                            }
                        }
                        Op::LoadGlobalObject => {
                            has_load_global_object = true;
                        }
                        Op::PutLexVar {
                            env,
                            level,
                            slot,
                            value,
                            kind: erek_ir::LexEnvKind::Plain | erek_ir::LexEnvKind::Sendable,
                        } => {
                            if let Some(body) = crate::classfold::peel_closure_body(module, *value)
                            {
                                let eff_level = effective_env_level(module, *env, *level);
                                lex_closure_stores
                                    .entry((eff_level, *slot))
                                    .or_default()
                                    .insert(body);
                            }
                        }
                        _ => {}
                    }
                    let mut note_direct_defined = |child: FuncId| {
                        if child != p {
                            if let Some(slot) = parents.get_mut(child.index()) {
                                slot.get_or_insert(p);
                            }
                            if let Some(plist) = direct_defined_parents.get_mut(child.index())
                                && plist.last() != Some(&p)
                            {
                                plist.push(p);
                            }
                        }
                    };
                    match &inst.op {
                        Op::DefineFunc { body, .. } => note_direct_defined(*body),
                        Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                            note_direct_defined(cls.ctor);
                            if !const_method_refs.get(cls.members).is_empty() {
                                let plist =
                                    parents_of_defined_const.entry(cls.members).or_default();
                                if plist.last() != Some(&p) {
                                    plist.push(p);
                                }
                            }
                        }
                        Op::AllocObject { shape } | Op::CreatePrivateNames { names: shape, .. }
                            if !const_method_refs.get(*shape).is_empty() =>
                        {
                            let plist = parents_of_defined_const.entry(*shape).or_default();
                            if plist.last() != Some(&p) {
                                plist.push(p);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        let mut defined_consts_of_func: Vec<Vec<erek_ir::ConstId>> = vec![Vec::new(); n_funcs];
        let mut active_defined_consts: Vec<(erek_ir::ConstId, Vec<FuncId>)> =
            Vec::with_capacity(parents_of_defined_const.len());
        for (cid, cparents) in parents_of_defined_const {
            let p0 = cparents[0];
            let p1 = cparents.get(1).copied();
            for &child in const_method_refs.get(cid) {
                let cand = if child != p0 { Some(p0) } else { p1 };
                if let (Some(cp), Some(slot)) = (cand, parents.get_mut(child.index())) {
                    match slot {
                        None => *slot = Some(cp),
                        Some(prev) if cp < *prev => *slot = Some(cp),
                        Some(_) => {}
                    }
                }
                if let Some(clist) = defined_consts_of_func.get_mut(child.index()) {
                    clist.push(cid);
                }
            }
            active_defined_consts.push((cid, cparents));
        }

        let mut descendant_bare_globals_trie: Vec<u32> = vec![0; n_funcs];
        if !bare_globals_dag.is_empty() {
            enum HelperNodeKind {
                /// Non-self `Const`: union of all valid `m.index() < n_funcs` in
                /// `const_method_refs.get(cid)`.
                FullConst(erek_ir::ConstId),
                /// Single-edge prefix/suffix leaf (`pref[0]` or `suff[L - 1]`): `-> target`.
                Pair1(u32),
                /// Two-edge prefix/suffix step (`pref[j]` or `suff[j]`): `-> (a, b)`.
                Pair2(u32, u32),
            }

            let mut func_out_edges: Vec<Vec<u32>> = vec![Vec::new(); n_funcs];
            for (ui, plist) in direct_defined_parents.iter().enumerate() {
                for &p in plist {
                    let pi = p.index();
                    if pi < n_funcs && pi != ui {
                        func_out_edges[pi].push(ui as u32);
                    }
                }
            }

            // Build a self-loop-free strict-descendant DAG/graph (`parent -> child`):
            // - Non-self `Const`s share a single `FullConst(cid)` helper node.
            // - Self-referencing `Const`s (`p in cparents ∩ methods`) expand into linear
            //   `pref[0..L]` and `suff[0..L]` helper chains (`2*L` nodes, `4*L - 2` edges)
            //   so `p = methods[idx]` links only to `pref[idx - 1]` and `suff[idx + 1]`
            //   with zero fake `p -> cid -> p` 2-cycles.
            let mut helpers: Vec<HelperNodeKind> = Vec::with_capacity(active_defined_consts.len());
            let mut valid_methods: Vec<FuncId> = Vec::new();
            for (cid, cparents) in &active_defined_consts {
                let raw_methods = const_method_refs.get(*cid);
                let any_self_parent = cparents
                    .iter()
                    .any(|p| p.index() < n_funcs && raw_methods.binary_search(p).is_ok());
                if !any_self_parent {
                    let h_id = (n_funcs + helpers.len()) as u32;
                    helpers.push(HelperNodeKind::FullConst(*cid));
                    for &p in cparents {
                        let pi = p.index();
                        if pi < n_funcs {
                            func_out_edges[pi].push(h_id);
                        }
                    }
                    continue;
                }

                valid_methods.clear();
                valid_methods.extend(raw_methods.iter().copied().filter(|m| m.index() < n_funcs));
                let len = valid_methods.len();
                if len == 0 {
                    continue;
                }
                if len == 1 {
                    let m0 = valid_methods[0];
                    let m0_u32 = m0.index() as u32;
                    for &p in cparents {
                        let pi = p.index();
                        if pi < n_funcs && p != m0 {
                            func_out_edges[pi].push(m0_u32);
                        }
                    }
                    continue;
                }

                let pref_base = n_funcs + helpers.len();
                helpers.push(HelperNodeKind::Pair1(valid_methods[0].index() as u32));
                for (j, &m) in valid_methods.iter().enumerate().skip(1) {
                    helpers.push(HelperNodeKind::Pair2(
                        (pref_base + j - 1) as u32,
                        m.index() as u32,
                    ));
                }
                let suff_base = n_funcs + helpers.len();
                for (j, &m) in valid_methods[..len - 1].iter().enumerate() {
                    helpers.push(HelperNodeKind::Pair2(
                        (suff_base + j + 1) as u32,
                        m.index() as u32,
                    ));
                }
                helpers.push(HelperNodeKind::Pair1(valid_methods[len - 1].index() as u32));

                for &p in cparents {
                    let pi = p.index();
                    if pi >= n_funcs {
                        continue;
                    }
                    match valid_methods.binary_search(&p) {
                        Err(_) => {
                            func_out_edges[pi].push((pref_base + len - 1) as u32);
                        }
                        Ok(idx) => {
                            if idx > 0 {
                                func_out_edges[pi].push((pref_base + idx - 1) as u32);
                            }
                            if idx + 1 < len {
                                func_out_edges[pi].push((suff_base + idx + 1) as u32);
                            }
                        }
                    }
                }
            }
            for edges in &mut func_out_edges {
                edges.sort_unstable();
                edges.dedup();
            }

            let total_nodes = n_funcs + helpers.len();
            let func_out_ref = &func_out_edges;
            let helpers_ref = &helpers;
            let method_refs_ref = &const_method_refs;
            let sccs =
                erek_ir::scc::tarjan_scc(total_nodes, |v| {
                    let vi = v as usize;
                    let mut pair_buf = [0u32; 2];
                    let mut pair_len = 0usize;
                    let mut func_slice: &[u32] = &[];
                    let mut method_slice: &[FuncId] = &[];
                    if vi < n_funcs {
                        func_slice = func_out_ref[vi].as_slice();
                    } else {
                        match helpers_ref[vi - n_funcs] {
                            HelperNodeKind::FullConst(cid) => {
                                method_slice = method_refs_ref.get(cid);
                            }
                            HelperNodeKind::Pair1(a) => {
                                pair_buf[0] = a;
                                pair_len = 1;
                            }
                            HelperNodeKind::Pair2(a, b) => {
                                pair_buf[0] = a;
                                pair_buf[1] = b;
                                pair_len = 2;
                            }
                        }
                    }
                    func_slice
                        .iter()
                        .copied()
                        .chain(pair_buf.into_iter().take(pair_len))
                        .chain(method_slice.iter().filter_map(move |&m| {
                            (m.index() < n_funcs).then_some(m.index() as u32)
                        }))
                });

            // Zero-iteration bottom-up evaluation (`tarjan_scc` emits children first):
            // every edge represents genuine strict-descendant reachability with zero
            // self-edges, so singleton SCCs evaluate in 1 `union_many` and cyclic SCCs
            // (`scc.len() > 1`) collapse in 1 `union_many` over own + cross-SCC tries.
            let mut out_trie: Vec<u32> = Vec::with_capacity(total_nodes);
            out_trie.extend_from_slice(&own_bare_globals_trie);
            out_trie.resize(total_nodes, 0);
            let mut scratch_tries: Vec<u32> = Vec::new();
            let mut scc_stamp: Vec<u32> = Vec::new();
            let mut cur_stamp: u32 = 0;

            let push_out_neighbor_tries =
                |vi: usize,
                 skip_stamp: u32,
                 stamps: &[u32],
                 tries: &[u32],
                 scratch: &mut Vec<u32>| {
                    if vi < n_funcs {
                        for &w in &func_out_ref[vi] {
                            let wi = w as usize;
                            if (skip_stamp == 0 || stamps[wi] != skip_stamp) && tries[wi] != 0 {
                                scratch.push(tries[wi]);
                            }
                        }
                    } else {
                        match helpers_ref[vi - n_funcs] {
                            HelperNodeKind::FullConst(cid) => {
                                for &m in method_refs_ref.get(cid) {
                                    let wi = m.index();
                                    if wi < n_funcs
                                        && (skip_stamp == 0 || stamps[wi] != skip_stamp)
                                        && tries[wi] != 0
                                    {
                                        scratch.push(tries[wi]);
                                    }
                                }
                            }
                            HelperNodeKind::Pair1(a) => {
                                let wi = a as usize;
                                if (skip_stamp == 0 || stamps[wi] != skip_stamp) && tries[wi] != 0 {
                                    scratch.push(tries[wi]);
                                }
                            }
                            HelperNodeKind::Pair2(a, b) => {
                                for w in [a, b] {
                                    let wi = w as usize;
                                    if (skip_stamp == 0 || stamps[wi] != skip_stamp)
                                        && tries[wi] != 0
                                    {
                                        scratch.push(tries[wi]);
                                    }
                                }
                            }
                        }
                    }
                };

            for scc in sccs {
                scratch_tries.clear();
                if scc.len() == 1 {
                    let vi = scc[0] as usize;
                    push_out_neighbor_tries(vi, 0, &scc_stamp, &out_trie, &mut scratch_tries);
                    let child_union = bare_globals_dag.union_many(&scratch_tries);
                    if vi < n_funcs {
                        descendant_bare_globals_trie[vi] = child_union;
                        out_trie[vi] =
                            bare_globals_dag.union(own_bare_globals_trie[vi], child_union);
                    } else {
                        out_trie[vi] = child_union;
                    }
                } else {
                    if scc_stamp.is_empty() {
                        scc_stamp.resize(total_nodes, 0);
                    }
                    cur_stamp = cur_stamp.wrapping_add(1);
                    if cur_stamp == 0 {
                        scc_stamp.fill(0);
                        cur_stamp = 1;
                    }
                    for &v in &scc {
                        scc_stamp[v as usize] = cur_stamp;
                    }
                    for &v in &scc {
                        let vi = v as usize;
                        if vi < n_funcs && own_bare_globals_trie[vi] != 0 {
                            scratch_tries.push(own_bare_globals_trie[vi]);
                        }
                        push_out_neighbor_tries(
                            vi,
                            cur_stamp,
                            &scc_stamp,
                            &out_trie,
                            &mut scratch_tries,
                        );
                    }
                    let scc_trie = bare_globals_dag.union_many(&scratch_tries);
                    for &v in &scc {
                        let vi = v as usize;
                        if vi < n_funcs {
                            descendant_bare_globals_trie[vi] = scc_trie;
                        }
                        out_trie[vi] = scc_trie;
                    }
                }
            }
            bare_globals_dag.drop_build_caches();
        }
        let bare_globals_dag = Arc::new(bare_globals_dag);

        let seed_chains = precompute_seed_chains(module, &parents, &defined_consts_of_func);
        let (sendable_class_chains, func_expected_lengths, concise_method_funcs) =
            precompute_method_and_sendable_metadata(module, &parents);

        let has_esm = !module.imports.is_empty()
            || !module.exports.is_empty()
            || !module.module_requests.is_empty()
            || (0..module.classes.len())
                .any(|i| module.class_es_module(ClassId::new(i as u32)).is_some());

        let slot_names = module_slot_names(module);
        let per_class_env =
            has_esm.then(|| build_per_class_module_envs(module, &const_method_refs));
        let desugar_summary = ModuleDesugarSummary::build(
            module,
            &const_method_refs,
            &parents,
            &seed_chains,
            &slot_names,
            per_class_env.as_ref(),
        );

        Self {
            parents,
            seed_chains,
            slot_names,
            per_class_env,
            is_single_file_build: true,
            split_record_entries: None,
            class_ctors,
            lex_closure_stores,
            const_method_refs,
            bare_globals_dag,
            descendant_bare_globals_trie,
            has_load_global_object,
            sendable_class_chains,
            func_expected_lengths,
            concise_method_funcs,
            private_method_funcs,
            static_lambdas: crate::static_folds::StaticLambdaRegistry::build(module),
            class_funcs,
            hbc_create_gen_helpers,
            hbc_spawn_async_helpers,
            desugar_summary,
        }
    }

    /// Build decompile lookup tables with isolated per-record [`RecordModuleEnv`]s
    /// for `--split-modules` (#26 Phase 2).
    pub fn build_split(module: &Module) -> Self {
        let mut base = Self::build(module);
        base.is_single_file_build = false;
        base.split_record_entries =
            Some(crate::split_records::collect_module_record_entries(module));
        if base.per_class_env.is_none() {
            base.per_class_env = Some(build_per_class_module_envs(module, &base.const_method_refs));
            base.desugar_summary = ModuleDesugarSummary::build(
                module,
                &base.const_method_refs,
                &base.parents,
                &base.seed_chains,
                &base.slot_names,
                base.per_class_env.as_ref(),
            );
        }
        base
    }

    /// Build decompile lookup tables suitable for both single-file and
    /// `--split-modules` on-demand rendering (`PreparedDecompile`, `#148`),
    /// always populating `per_class_env` and `split_record_entries`.
    pub(crate) fn build_unified(module: &Module) -> Self {
        let mut base = Self::build(module);
        base.split_record_entries =
            Some(crate::split_records::collect_module_record_entries(module));
        if base.per_class_env.is_none() {
            base.per_class_env = Some(build_per_class_module_envs(module, &base.const_method_refs));
            base.desugar_summary = ModuleDesugarSummary::build(
                module,
                &base.const_method_refs,
                &base.parents,
                &base.seed_chains,
                &base.slot_names,
                base.per_class_env.as_ref(),
            );
        }
        base
    }

    /// Capture parent of `func` (`O(1)` lookup matching `parent_of`).
    #[inline]
    pub fn parent_of(&self, func: FuncId) -> Option<FuncId> {
        self.parents.get(func.index()).copied().flatten()
    }

    /// Precomputed inherited lexical-environment seed chain of `func` (`O(1)`).
    #[inline]
    pub(crate) fn seed_of(&self, func: FuncId) -> &[EnvFrame] {
        self.seed_chains
            .get(func.index())
            .and_then(Option::as_deref)
            .unwrap_or(&[])
    }

    /// Non-empty `(arena, trie)` handle for sanitized bare global names
    /// referenced by proper descendants of `func` (`O(1)` lookup).
    #[inline]
    pub(crate) fn descendant_bare_globals_trie(
        &self,
        func: FuncId,
    ) -> Option<(&Arc<IdentSetDag>, u32)> {
        let trie = *self.descendant_bare_globals_trie.get(func.index())?;
        (trie != 0).then_some((&self.bare_globals_dag, trie))
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn bare_globals_dag_node_count(&self) -> usize {
        self.bare_globals_dag.node_count()
    }

    /// True when `name` is a sanitized bare global referenced by any proper
    /// descendant of `func` (`O(log(K/64))` lookup, zero allocation).
    #[inline]
    pub(crate) fn has_descendant_bare_global(&self, func: FuncId, name: &str) -> bool {
        let trie = self
            .descendant_bare_globals_trie
            .get(func.index())
            .copied()
            .unwrap_or(0);
        self.bare_globals_dag.contains_str(trie, name)
    }

    /// Materialize the sanitized bare global set of proper descendants of `func`
    /// for unit tests.
    #[cfg(test)]
    pub(crate) fn descendant_bare_globals_set(&self, func: FuncId) -> BTreeSet<String> {
        let trie = self
            .descendant_bare_globals_trie
            .get(func.index())
            .copied()
            .unwrap_or(0);
        self.bare_globals_dag.to_btree_set(trie)
    }

    /// True when any instruction in `module.insts` is `Op::LoadGlobalObject` (`O(1)` lookup).
    #[inline]
    pub(crate) fn has_load_global_object(&self) -> bool {
        self.has_load_global_object
    }

    /// Resolve `callruntime.ldsendableclass <level>` for `func` (`O(1)` lookup).
    #[inline]
    pub(crate) fn sendable_class_at(&self, func: FuncId, level: u32) -> Option<&str> {
        self.sendable_class_chains
            .get(func.index())
            .and_then(|chain| chain.get(level as usize))
            .map(String::as_str)
    }

    /// Expected JS `.length` of `func` from `DefineFunc`/`DefineMethod`/`DefineClass`/shape affiliate (`O(1)` lookup).
    #[inline]
    pub(crate) fn expected_length_of(&self, func: FuncId) -> Option<u16> {
        self.func_expected_lengths
            .get(func.index())
            .copied()
            .flatten()
    }

    /// Functions belonging to `class_id` (`fd.class_id == class_id`) in strictly
    /// ascending [`FuncId`] order (`O(1)` lookup; returns `&[]` if `class_id` is
    /// out of bounds).
    #[inline]
    #[must_use]
    pub fn class_funcs(&self, class_id: ClassId) -> &[FuncId] {
        self.class_funcs
            .get(class_id.index())
            .map_or(&[], Vec::as_slice)
    }

    pub(crate) fn index_approx_heap_bytes(&self) -> u64 {
        use crate::emit::prepared::{
            arc_box_heap_bytes, arc_slice_heap_bytes, btreemap_heap_bytes, btreeset_heap_bytes,
            hashmap_heap_bytes, hashset_plain_heap_bytes, string_heap_bytes, vec_heap_bytes,
            vec_plain_heap_bytes,
        };

        let mut seed_bytes = vec_plain_heap_bytes(&self.seed_chains);
        let mut seen_seed_arcs: HashSet<usize> = HashSet::new();
        for chain in self.seed_chains.iter().flatten() {
            let ptr = Arc::as_ptr(chain) as *const () as usize;
            if seen_seed_arcs.insert(ptr) {
                seed_bytes =
                    seed_bytes.saturating_add(arc_slice_heap_bytes::<EnvFrame>(chain.len()));
                for frame in chain.iter() {
                    seed_bytes = seed_bytes
                        .saturating_add(vec_heap_bytes(&frame.slots, |opt| {
                            opt.as_ref().map_or(0, string_heap_bytes)
                        }))
                        .saturating_add(vec_heap_bytes(&frame.priv_names, |opt| {
                            opt.as_ref().map_or(0, string_heap_bytes)
                        }));
                }
            }
        }

        let per_class_bytes = self.per_class_env.as_ref().map_or(0, |envs| {
            hashmap_heap_bytes(
                envs,
                |_| 0,
                |env| {
                    vec_heap_bytes(&env.import_locals, string_heap_bytes)
                        .saturating_add(btreemap_heap_bytes(
                            &env.external_slots,
                            |_| 0,
                            string_heap_bytes,
                        ))
                        .saturating_add(btreemap_heap_bytes(
                            &env.local_slots,
                            |_| 0,
                            string_heap_bytes,
                        ))
                        .saturating_add(btreemap_heap_bytes(
                            &env.namespace_slots,
                            |_| 0,
                            string_heap_bytes,
                        ))
                },
            )
        });

        let split_entries_bytes = self
            .split_record_entries
            .as_ref()
            .map_or(0, |s| btreeset_heap_bytes(s, |_| 0));

        vec_plain_heap_bytes(&self.parents)
            .saturating_add(seed_bytes)
            .saturating_add(btreemap_heap_bytes(
                &self.slot_names,
                |_| 0,
                string_heap_bytes,
            ))
            .saturating_add(per_class_bytes)
            .saturating_add(split_entries_bytes)
            .saturating_add(hashset_plain_heap_bytes(&self.class_ctors))
            .saturating_add(hashmap_heap_bytes(
                &self.lex_closure_stores,
                |_| 0,
                |set| btreeset_heap_bytes(set, |_| 0),
            ))
            .saturating_add(self.const_method_refs.const_method_refs_approx_heap_bytes())
            .saturating_add(arc_box_heap_bytes::<IdentSetDag>())
            .saturating_add(self.bare_globals_dag.approx_heap_bytes())
            .saturating_add(vec_plain_heap_bytes(&self.descendant_bare_globals_trie))
            .saturating_add(vec_heap_bytes(&self.sendable_class_chains, |chain| {
                vec_heap_bytes(chain, string_heap_bytes)
            }))
            .saturating_add(vec_plain_heap_bytes(&self.func_expected_lengths))
            .saturating_add(hashset_plain_heap_bytes(&self.concise_method_funcs))
            .saturating_add(hashset_plain_heap_bytes(&self.private_method_funcs))
            .saturating_add(self.static_lambdas.static_lambdas_approx_heap_bytes())
            .saturating_add(vec_heap_bytes(&self.class_funcs, |funcs| {
                vec_plain_heap_bytes(funcs)
            }))
            .saturating_add(btreeset_heap_bytes(&self.hbc_create_gen_helpers, |_| 0))
            .saturating_add(btreeset_heap_bytes(&self.hbc_spawn_async_helpers, |_| 0))
            .saturating_add(self.desugar_summary.desugar_summary_approx_heap_bytes())
    }
}

fn record_expected_len(slots: &mut [Option<Option<u16>>], fid: FuncId, len: u16) {
    let Some(slot) = slots.get_mut(fid.index()) else {
        return;
    };
    match slot {
        None => *slot = Some(Some(len)),
        Some(Some(prev)) if *prev == len => {}
        Some(_) => *slot = Some(None),
    }
}

fn scan_shape_buffer_affiliates(
    module: &Module,
    buf_cid: erek_ir::ConstId,
    expected_lens: &mut [Option<Option<u16>>],
    concise: &mut HashSet<FuncId>,
    mut on_method: impl FnMut(FuncId),
) {
    let Some(ConstView::ArrayLiteral(items)) = module.consts.get(buf_cid) else {
        return;
    };
    let mut i = 0usize;
    while i < items.len() {
        if let Some(ConstView::MethodRef { func: fid, .. }) = module.consts.get(items[i]) {
            concise.insert(fid);
            on_method(fid);
            if let Some(next_cid) = items.get(i + 1)
                && let Some(ConstView::MethodAffiliate(len)) = module.consts.get(*next_cid)
            {
                record_expected_len(expected_lens, fid, len);
            }
        }
        i += 1;
    }
}

fn sendable_class_ident(module: &Module, ctor: FuncId) -> Option<String> {
    let raw = sym_str(module, module.func(ctor)?.name);
    let clean = match crate::legalize::unmangle_es2abc_name(&raw) {
        Some("") => return None,
        Some(s) => sanitize(s),
        None => sanitize(&raw),
    };
    (!clean.is_empty() && clean != "_").then_some(clean)
}

fn precompute_method_and_sendable_metadata(
    module: &Module,
    first_defined_parent: &[Option<FuncId>],
) -> (Vec<Vec<String>>, Vec<Option<u16>>, HashSet<FuncId>) {
    let n = module.functions.len();
    let mut direct_sendable: Vec<Option<String>> = vec![None; n];
    // `None` = unseen, `Some(Some(len))` = consistent, `Some(None)` = poisoned.
    let mut expected_raw: Vec<Option<Option<u16>>> = vec![None; n];
    let mut concise_method_funcs: HashSet<FuncId> = HashSet::new();
    let mut scanned_shape_bufs: HashSet<erek_ir::ConstId> = HashSet::new();
    let mut sendable_named_bufs: HashSet<erek_ir::ConstId> = HashSet::new();

    for (fi, fd) in module.functions.iter().enumerate() {
        let _owner = FuncId::new(fi as u32);
        for &bid in &fd.blocks {
            let Some(block) = module.block(bid) else {
                continue;
            };
            for &iid in &block.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::DefineFunc { body, length, .. } => {
                        record_expected_len(&mut expected_raw, *body, *length);
                    }
                    Op::DefineMethod {
                        object,
                        func,
                        length,
                        ..
                    } => {
                        if let Some(body) = crate::classfold::peel_closure_body(module, *func) {
                            concise_method_funcs.insert(body);
                            record_expected_len(&mut expected_raw, body, *length);
                            // Static initializer `definemethod` targeting a `DefineSendableClass`
                            // result belongs to that sendable class's direct scope.
                            if let Some(cls_inst) = def_inst(module, *object)
                                && let Op::DefineSendableClass(cls) = &cls_inst.op
                                && let Some(cname) = sendable_class_ident(module, cls.ctor)
                                && let Some(slot) = direct_sendable.get_mut(body.index())
                            {
                                slot.get_or_insert(cname);
                            }
                        }
                    }
                    Op::DefineClass(cls) => {
                        record_expected_len(&mut expected_raw, cls.ctor, cls.count);
                        if scanned_shape_bufs.insert(cls.members) {
                            scan_shape_buffer_affiliates(
                                module,
                                cls.members,
                                &mut expected_raw,
                                &mut concise_method_funcs,
                                |_| {},
                            );
                        }
                    }
                    Op::DefineSendableClass(cls) => {
                        record_expected_len(&mut expected_raw, cls.ctor, cls.count);
                        let cname = sendable_class_ident(module, cls.ctor);
                        if let Some(ref c) = cname
                            && let Some(slot) = direct_sendable.get_mut(cls.ctor.index())
                        {
                            slot.get_or_insert_with(|| c.clone());
                        }
                        let first_scan = scanned_shape_bufs.insert(cls.members);
                        let first_sendable =
                            cname.is_some() && sendable_named_bufs.insert(cls.members);
                        if first_scan || first_sendable {
                            scan_shape_buffer_affiliates(
                                module,
                                cls.members,
                                &mut expected_raw,
                                &mut concise_method_funcs,
                                |mfid| {
                                    if let Some(ref c) = cname
                                        && let Some(slot) = direct_sendable.get_mut(mfid.index())
                                    {
                                        slot.get_or_insert_with(|| c.clone());
                                    }
                                },
                            );
                        }
                    }
                    Op::AllocObject { shape } | Op::CreatePrivateNames { names: shape, .. } => {
                        if scanned_shape_bufs.insert(*shape) {
                            scan_shape_buffer_affiliates(
                                module,
                                *shape,
                                &mut expected_raw,
                                &mut concise_method_funcs,
                                |_| {},
                            );
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let mut sendable_chains = vec![Vec::new(); n];
    let has_any_sendable = direct_sendable.iter().any(Option::is_some);
    if has_any_sendable {
        let mut visited = HashSet::new();
        for (fi, slot_chain) in sendable_chains.iter_mut().enumerate() {
            visited.clear();
            let mut chain = Vec::new();
            let mut cur = FuncId::new(fi as u32);
            while visited.insert(cur) {
                if let Some(Some(cname)) = direct_sendable.get(cur.index()) {
                    chain.push(cname.clone());
                }
                match first_defined_parent.get(cur.index()).copied().flatten() {
                    Some(p) => cur = p,
                    None => break,
                }
            }
            *slot_chain = chain;
        }
    }

    let expected_lengths = expected_raw.into_iter().map(Option::flatten).collect();
    (sendable_chains, expected_lengths, concise_method_funcs)
}

/// Unindexed fallback for resolving `callruntime.ldsendableclass <level>` when
/// `recover_func` is invoked without a prebuilt [`DecompileIndex`].
pub(crate) fn resolve_sendable_class_unindexed(
    module: &Module,
    func: FuncId,
    level: u32,
) -> Option<String> {
    let method_refs = ConstMethodRefCache::build(module);
    let n = module.functions.len();
    let mut first_defined_parent: Vec<Option<FuncId>> = vec![None; n];
    let mut parents_of_defined_const: BTreeMap<erek_ir::ConstId, Vec<FuncId>> = BTreeMap::new();
    for (fi, f) in module.functions.iter().enumerate() {
        let p = FuncId::new(fi as u32);
        for &b in &f.blocks {
            let Some(block) = module.block(b) else {
                continue;
            };
            for &iid in &block.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::DefineFunc { body, .. } => {
                        if *body != p
                            && let Some(slot) = first_defined_parent.get_mut(body.index())
                        {
                            slot.get_or_insert(p);
                        }
                    }
                    Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                        if cls.ctor != p
                            && let Some(slot) = first_defined_parent.get_mut(cls.ctor.index())
                        {
                            slot.get_or_insert(p);
                        }
                        if !method_refs.get(cls.members).is_empty() {
                            let plist = parents_of_defined_const.entry(cls.members).or_default();
                            if plist.last() != Some(&p) {
                                plist.push(p);
                            }
                        }
                    }
                    Op::AllocObject { shape } | Op::CreatePrivateNames { names: shape, .. } => {
                        if !method_refs.get(*shape).is_empty() {
                            let plist = parents_of_defined_const.entry(*shape).or_default();
                            if plist.last() != Some(&p) {
                                plist.push(p);
                            }
                        }
                    }
                    Op::DefineMethod { func: mf, .. } => {
                        if let Some(body) = crate::classfold::peel_closure_body(module, *mf)
                            && body != p
                            && let Some(slot) = first_defined_parent.get_mut(body.index())
                        {
                            slot.get_or_insert(p);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    for (&cid, cparents) in &parents_of_defined_const {
        let p0 = cparents[0];
        let p1 = cparents.get(1).copied();
        for &child in method_refs.get(cid) {
            let cand = if child != p0 { Some(p0) } else { p1 };
            if let (Some(cp), Some(slot)) = (cand, first_defined_parent.get_mut(child.index())) {
                match slot {
                    None => *slot = Some(cp),
                    Some(prev) if cp < *prev => *slot = Some(cp),
                    Some(_) => {}
                }
            }
        }
    }
    let (chains, _, _) = precompute_method_and_sendable_metadata(module, &first_defined_parent);
    chains
        .get(func.index())
        .and_then(|c| c.get(level as usize))
        .cloned()
}

/// Precompute inherited lexical-environment chains for every child function in
/// `module` in ONE top-down pass over parent functions using an explicit heap
/// workstack and cycle guard (zero call-stack recursion, zero redundant ancestor
/// re-walks).
fn precompute_seed_chains(
    module: &Module,
    parents: &[Option<FuncId>],
    defined_consts_of_func: &[Vec<erek_ir::ConstId>],
) -> Vec<Option<Arc<[EnvFrame]>>> {
    let n = module.functions.len();
    let mut children_of_parent: Vec<Vec<FuncId>> = vec![Vec::new(); n];
    for (ci, opt_p) in parents.iter().enumerate() {
        if let Some(p) = opt_p
            && let Some(bucket) = children_of_parent.get_mut(p.index())
        {
            bucket.push(FuncId::new(ci as u32));
        }
    }

    // 0 = uncomputed, 1 = on active ancestor stack (cycle guard), 2 = computed.
    let mut state = vec![0u8; n];
    let mut seed_chains: Vec<Option<Arc<[EnvFrame]>>> = vec![None; n];
    let mut work: Vec<FuncId> = Vec::new();

    for start in 0..n {
        if children_of_parent[start].is_empty() || state[start] != 0 {
            continue;
        }
        let mut cur = FuncId::new(start as u32);
        loop {
            let ci = cur.index();
            if ci >= n || state[ci] != 0 {
                break;
            }
            state[ci] = 1;
            work.push(cur);
            match parents[ci] {
                Some(p) => cur = p,
                None => break,
            }
        }

        while let Some(p) = work.pop() {
            let pi = p.index();
            let seed = seed_chains
                .get(pi)
                .and_then(Option::as_deref)
                .unwrap_or(&[]);
            let scopes = NameScopes::build_seeded(module, p, seed, true);
            for &child in &children_of_parent[pi] {
                let ci = child.index();
                if state[ci] != 2
                    && let Some(chain) =
                        scopes.defined_chain_via_consts(child, &defined_consts_of_func[ci])
                    && !chain.is_empty()
                {
                    seed_chains[ci] = Some(chain);
                }
            }
            state[pi] = 2;
        }
    }

    seed_chains
}

/// One lexical-environment frame (one `NewLexEnv*`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EnvFrame {
    /// Slot names (`None` = unnamed slot — gap G1, cosmetic fallback).
    pub slots: Vec<Option<String>>,
    /// Private names registered in this frame by `CreatePrivateNames`.
    pub priv_names: Vec<Option<String>>,
}

/// The propagated lexical-environment chain of one function.
///
/// Construction: forward walk in augmented-RPO (exceptional edges are
/// value-flow edges too); a block's entry chain is the longest common
/// prefix of its already-processed predecessors' exit chains (a
/// conservative meet — chains that disagree are truncated, producing
/// fallbacks, never wrong names). Loops resolve because the back edge's
/// exit chain is simply not a meet input on the first pass; a single
/// pass suffices since NewLexEnv/PopLexEnv discipline is lexical, not
/// loop-carried, in es2abc output — any residual disagreement degrades
/// to the cosmetic fallback.
///
/// The chain is SEEDED with the function's inherited environment: the
/// env stack of the parent function at the site that defines this one
/// (`DefineFunc`/`DefineClass`/`AllocObject` method refs), computed
/// transitively (`inherited_chain`). This makes cross-function captures
/// resolve to the SAME name the owning function stores under (dream
/// gate: for-update-continue-1 — `ldlexvar 2,1` in a nested closure
/// must name the binding the ancestor wrote, not an orphan).
#[derive(Debug)]
pub struct NameScopes {
    /// `(inst, resolved raw name)` for every lexvar/private-name op.
    resolved: BTreeMap<InstId, String>,
    /// `PutLexVar` instructions whose target frame was pushed inside this
    /// function (`total_level < chain.len() - seed_len`) rather than inherited
    /// from an outer closure.
    own_lex: HashSet<InstId>,
    /// Effective lexical hop count (`level + GetEnv hops`) for `GetLexVar` /
    /// `PutLexVar` instructions.
    effective_levels: HashMap<InstId, u16>,
    /// `(CreatePrivateNames inst, slot)` → `(resolved_name, level, own)` for
    /// private method closures installed into the current lexical environment.
    priv_method_slots: BTreeMap<(InstId, u16), (String, u16, bool)>,
    /// Direct child function (`DefineFunc` / `DefineClass.ctor`) → `(rpo_order, captured_chain)`
    /// (first site in augmented-RPO wins — deterministic).
    direct_defines: BTreeMap<FuncId, (u32, Arc<[EnvFrame]>)>,
    /// Referenced shape/member-buffer [`erek_ir::ConstId`] → `(rpo_order, captured_chain)`
    /// at its first definition site in augmented-RPO order.
    const_defines: HashMap<erek_ir::ConstId, (u32, Arc<[EnvFrame]>)>,
}

impl NameScopes {
    /// The resolved raw name of a lexvar/private-name instruction.
    pub fn name_of(&self, inst: InstId) -> Option<&str> {
        self.resolved.get(&inst).map(String::as_str)
    }

    /// Whether `inst` (`PutLexVar`) writes to an environment frame pushed
    /// inside this function (`true`) vs inherited from an enclosing closure.
    pub fn is_own_lex(&self, inst: InstId) -> bool {
        self.own_lex.contains(&inst)
    }

    /// Effective lexical hop count (`level` accumulated across any SSA
    /// [`EnvBase::Value`] / [`Op::GetEnv`] chain) for `inst`.
    pub(crate) fn effective_level_of(&self, inst: InstId) -> Option<u16> {
        self.effective_levels.get(&inst).copied()
    }

    /// Resolved `(name, level, own)` for a private method lexenv `slot`
    /// populated by `Op::CreatePrivateNames` at `inst`.
    pub(crate) fn create_private_slot(
        &self,
        inst: InstId,
        slot: u16,
    ) -> Option<&(String, u16, bool)> {
        self.priv_method_slots.get(&(inst, slot))
    }

    /// Whether any resolved raw name in this scope table sanitizes to the
    /// synthetic unnamed-lexenv fallback shape (`v<digits>_<digits>`).
    pub(crate) fn has_fallback_lexenv_name(&self) -> bool {
        self.resolved
            .values()
            .any(|raw| crate::emit::is_fallback_lexenv_name(&sanitize(raw)))
    }

    /// Build the chain of `func` in `module`, seeded with the
    /// function's inherited (captured) environment.
    pub fn build(module: &Module, func_id: FuncId) -> Self {
        Self::build_with_index(module, func_id, None)
    }

    /// [`NameScopes::build`] using a pre-built [`DecompileIndex`] when
    /// available (`O(1)` precomputed seed lookup instead of rescanning and
    /// re-running `build_seeded` on ancestor functions).
    pub fn build_with_index(
        module: &Module,
        func_id: FuncId,
        index: Option<&DecompileIndex>,
    ) -> Self {
        match index {
            Some(idx) => Self::build_seeded(module, func_id, idx.seed_of(func_id), false),
            None => {
                let method_refs = ConstMethodRefCache::build(module);
                let seed = Self::inherited_chain(module, func_id, &method_refs);
                Self::build_seeded(module, func_id, &seed, false)
            }
        }
    }

    fn defined_chain_via_consts(
        &self,
        child: FuncId,
        child_consts: &[erek_ir::ConstId],
    ) -> Option<Arc<[EnvFrame]>> {
        let mut best: Option<(u32, &Arc<[EnvFrame]>)> = self
            .direct_defines
            .get(&child)
            .map(|(ord, arc)| (*ord, arc));
        for &cid in child_consts {
            if let Some((ord, arc)) = self.const_defines.get(&cid)
                && best.is_none_or(|(b_ord, _)| *ord < b_ord)
            {
                best = Some((*ord, arc));
            }
        }
        best.map(|(_, arc)| arc.clone())
    }

    fn defined_chain_unindexed(
        &self,
        child: FuncId,
        method_refs: &ConstMethodRefCache,
    ) -> Option<Arc<[EnvFrame]>> {
        let mut best: Option<(u32, &Arc<[EnvFrame]>)> = self
            .direct_defines
            .get(&child)
            .map(|(ord, arc)| (*ord, arc));
        for (&cid, (ord, arc)) in &self.const_defines {
            if best.is_none_or(|(b_ord, _)| *ord < b_ord)
                && method_refs.get(cid).binary_search(&child).is_ok()
            {
                best = Some((*ord, arc));
            }
        }
        best.map(|(_, arc)| arc.clone())
    }

    /// The env chain a function INHERITS when no [`DecompileIndex`] is
    /// available: iterative ancestor collection with a cycle guard (malformed
    /// mutually nested functions degrade to no seed), walked top-down with zero
    /// call-stack recursion.
    fn inherited_chain(
        module: &Module,
        func: FuncId,
        method_refs: &ConstMethodRefCache,
    ) -> Arc<[EnvFrame]> {
        let mut chain: Vec<(FuncId, FuncId)> = Vec::new();
        let mut visited: HashSet<FuncId> = HashSet::new();
        visited.insert(func);
        let mut cur = func;
        while let Some(parent) = parent_of(module, method_refs, cur) {
            if !visited.insert(parent) {
                break;
            }
            chain.push((cur, parent));
            cur = parent;
        }
        let mut seed: Arc<[EnvFrame]> = Arc::from([]);
        for &(child, parent) in chain.iter().rev() {
            let scopes = Self::build_seeded(module, parent, &seed, true);
            seed = scopes
                .defined_chain_unindexed(child, method_refs)
                .unwrap_or_else(|| Arc::from([]));
        }
        seed
    }

    /// Build with an explicit seed chain (the inherited environment;
    /// empty for functions with no known definition site).
    fn build_seeded(
        module: &Module,
        func_id: FuncId,
        seed: &[EnvFrame],
        record_defines: bool,
    ) -> Self {
        let seed_len = seed.len();
        let mut scopes = NameScopes {
            resolved: BTreeMap::new(),
            own_lex: HashSet::new(),
            effective_levels: HashMap::new(),
            priv_method_slots: BTreeMap::new(),
            direct_defines: BTreeMap::new(),
            const_defines: HashMap::new(),
        };
        let Some(func) = module.func(func_id) else {
            return scopes;
        };
        let order = augmented_rpo(module, func_id);
        let block_set: HashSet<BlockId> = func.blocks.iter().copied().collect();

        // Predecessors (both edge kinds), in-function only.
        let mut preds: BTreeMap<BlockId, Vec<BlockId>> = BTreeMap::new();
        for &b in &func.blocks {
            if let Some(block) = module.block(b) {
                for e in &block.preds {
                    if block_set.contains(&e.from) {
                        preds.entry(b).or_default().push(e.from);
                    }
                }
            }
        }

        let seed_arcs: Vec<Arc<EnvFrame>> = seed.iter().cloned().map(Arc::new).collect();
        let mut exit_of: BTreeMap<BlockId, Vec<Arc<EnvFrame>>> = BTreeMap::new();
        let mut val_envs: HashMap<ValueId, EnvVal> = HashMap::new();
        let mut used_value_depths: HashSet<usize> = HashSet::new();
        let mut define_ord: u32 = 0;
        for &b in &order {
            // Meet: longest common prefix of the processed preds' exits.
            // Blocks with no processed predecessor (the entry, loop
            // headers on the first pass, unreached blocks) start from
            // the SEED — the inherited chain is every block's floor.
            let mut meet: Option<Vec<Arc<EnvFrame>>> = None;
            for p in preds.get(&b).into_iter().flatten() {
                if let Some(exit) = exit_of.get(p) {
                    meet = Some(match meet {
                        None => exit.clone(),
                        Some(m) => common_prefix(&m, exit),
                    });
                }
            }
            let mut stack = meet.unwrap_or_else(|| seed_arcs.clone());
            let mut cached_arc: Option<Arc<[EnvFrame]>> = None;
            if let Some(block) = module.block(b) {
                for &iid in &block.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    step_inst(
                        module,
                        &seed_arcs,
                        &mut stack,
                        &mut cached_arc,
                        &mut val_envs,
                        &mut used_value_depths,
                        seed_len,
                        record_defines,
                        &mut define_ord,
                        &inst.op,
                        inst.result,
                        iid,
                        &mut scopes,
                    );
                }
            }
            exit_of.insert(b, stack);
        }
        scopes
    }
}

/// SSA environment value state tracked across `GetEnv`, `NewLexEnv*`, `Mov`, and `Phi`.
#[derive(Clone, Debug)]
struct EnvVal {
    /// Lexical frame stack before `hops` upward traversals.
    chain: Vec<Arc<EnvFrame>>,
    /// Number of caller-seeded frames at the bottom of `chain`.
    seed_len: usize,
    /// Accumulated upward lexical-parent hops (`GetEnv.level` sum) from top of `chain`.
    hops: usize,
}

impl EnvVal {
    fn realized_chain(&self) -> (Vec<Arc<EnvFrame>>, usize) {
        if self.hops == 0 {
            return (self.chain.clone(), self.seed_len.min(self.chain.len()));
        }
        if self.hops <= self.chain.len() {
            let keep = self.chain.len() - self.hops;
            (self.chain[..keep].to_vec(), self.seed_len.min(keep))
        } else {
            (Vec::new(), 0)
        }
    }
}

/// Compute `base_level` plus any upward `Op::GetEnv` hops along an SSA
/// [`EnvBase::Value`] definition chain (iterative with cycle guard).
pub(crate) fn effective_env_level(module: &Module, env: EnvBase, base_level: u16) -> u16 {
    let Some(mut cur) = env.as_value() else {
        return base_level;
    };
    let mut total: usize = base_level as usize;
    let mut visited: HashSet<ValueId> = HashSet::new();
    while visited.insert(cur) {
        let Some(ValueDef::Inst(iid)) = module.value(cur).map(|v| v.def) else {
            break;
        };
        let Some(inst) = module.inst(iid) else {
            break;
        };
        match &inst.op {
            Op::Mov { src } => cur = *src,
            Op::GetEnv { env: next, level } => {
                total = total.saturating_add(*level as usize);
                match next.as_value() {
                    Some(v) => cur = v,
                    None => break,
                }
            }
            _ => break,
        }
    }
    total.min(u16::MAX as usize) as u16
}

/// Longest common prefix of two chains (pointer-fast-path + frame equality).
fn common_prefix(a: &[Arc<EnvFrame>], b: &[Arc<EnvFrame>]) -> Vec<Arc<EnvFrame>> {
    let n = a
        .iter()
        .zip(b.iter())
        .take_while(|(x, y)| Arc::ptr_eq(x, y) || x == y)
        .count();
    a[..n].to_vec()
}

/// Invoke `f` for every [`FuncId`] to which `op` gives a captured environment:
/// `DefineFunc`'s body, class ctors + member-buffer `MethodRef`s, and
/// object-shape `MethodRef`s (all emitted inline at the site, so their
/// captured chain is the site's env stack), resolved in `O(1)` via `method_refs`.
#[inline]
pub(crate) fn for_each_defined_child(
    method_refs: &ConstMethodRefCache,
    op: &Op,
    mut f: impl FnMut(FuncId),
) {
    match op {
        Op::DefineFunc { body, .. } => f(*body),
        Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
            f(cls.ctor);
            for &m in method_refs.get(cls.members) {
                f(m);
            }
        }
        Op::AllocObject { shape } | Op::CreatePrivateNames { names: shape, .. } => {
            for &m in method_refs.get(*shape) {
                f(m);
            }
        }
        _ => {}
    }
}

/// Visit every non-accessor private method [`FuncId`] (`Method`,
/// `GeneratorMethod`, `AsyncGeneratorMethod`) inside a `CreatePrivateNames`
/// literal-array [`erek_ir::ConstId`].
pub(crate) fn for_each_private_method_in_const(
    module: &Module,
    cid: erek_ir::ConstId,
    mut f: impl FnMut(FuncId),
) {
    let Some(ConstView::ArrayLiteral(elems)) = module.consts.get(cid) else {
        return;
    };
    for &ecid in elems {
        if let Some(ConstView::MethodRef { func, kind }) = module.consts.get(ecid)
            && matches!(
                kind,
                erek_ir::consts::LitMethodKind::Method
                    | erek_ir::consts::LitMethodKind::GeneratorMethod
                    | erek_ir::consts::LitMethodKind::AsyncGeneratorMethod
            )
        {
            f(func);
        }
    }
}

/// The first function (in module order) whose body defines `func`
/// (its capture parent). `None` for the entry and for functions whose
/// define site is unreachable/absent — they get no seed.
fn parent_of(module: &Module, method_refs: &ConstMethodRefCache, func: FuncId) -> Option<FuncId> {
    for i in 0..module.functions.len() {
        let p = FuncId::new(i as u32);
        if p == func {
            continue;
        }
        let Some(f) = module.func(p) else {
            continue;
        };
        for &b in &f.blocks {
            let Some(block) = module.block(b) else {
                continue;
            };
            for &iid in &block.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                let mut found = false;
                for_each_defined_child(method_refs, &inst.op, |child| {
                    if child == func {
                        found = true;
                    }
                });
                if found {
                    return Some(p);
                }
            }
        }
    }
    None
}

/// One instruction's effect on the env chain (+ name resolution).
/// `seed_len` marks the inherited prefix: private-name resolution is
/// scoped to the function's OWN frames (the legacy behavior — the
/// private-name printing/class-fold pipeline keys on it), and define
/// ops record the captured chain for their children.
#[allow(
    clippy::too_many_arguments,
    reason = "env-chain step threads module, stack, SSA env map, cache, seed boundary, and output table"
)]
fn step_inst(
    module: &Module,
    seed_arcs: &[Arc<EnvFrame>],
    stack: &mut Vec<Arc<EnvFrame>>,
    cached_arc: &mut Option<Arc<[EnvFrame]>>,
    val_envs: &mut HashMap<ValueId, EnvVal>,
    used_value_depths: &mut HashSet<usize>,
    seed_len: usize,
    record_defines: bool,
    define_ord: &mut u32,
    op: &Op,
    inst_result: Option<ValueId>,
    iid: InstId,
    scopes: &mut NameScopes,
) {
    // Record the captured chain for defined children BEFORE the op's
    // own effect (define ops do not push/pop the chain).
    if record_defines {
        let current_stack_arc = |stack: &[Arc<EnvFrame>],
                                 cached_arc: &mut Option<Arc<[EnvFrame]>>|
         -> Arc<[EnvFrame]> {
            if stack.is_empty() {
                Arc::from([])
            } else {
                cached_arc
                    .get_or_insert_with(|| {
                        let plain: Vec<EnvFrame> = stack.iter().map(|f| (**f).clone()).collect();
                        Arc::from(plain)
                    })
                    .clone()
            }
        };
        match op {
            Op::DefineFunc {
                body,
                env: EnvBase::Value(v),
                ..
            } => {
                let ord = *define_ord;
                *define_ord = define_ord.saturating_add(1);
                scopes.direct_defines.entry(*body).or_insert_with(|| {
                    let (cap_chain, _) = val_envs
                        .get(v)
                        .map(EnvVal::realized_chain)
                        .unwrap_or_else(|| (stack.clone(), seed_len.min(stack.len())));
                    let arc = if cap_chain.is_empty() {
                        Arc::from([])
                    } else {
                        let plain: Vec<EnvFrame> =
                            cap_chain.iter().map(|f| (**f).clone()).collect();
                        Arc::from(plain)
                    };
                    (ord, arc)
                });
            }
            Op::DefineFunc {
                body,
                env: EnvBase::Current,
                ..
            } => {
                let ord = *define_ord;
                *define_ord = define_ord.saturating_add(1);
                scopes
                    .direct_defines
                    .entry(*body)
                    .or_insert_with(|| (ord, current_stack_arc(stack, cached_arc)));
            }
            Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                let ord = *define_ord;
                *define_ord = define_ord.saturating_add(1);
                scopes
                    .direct_defines
                    .entry(cls.ctor)
                    .or_insert_with(|| (ord, current_stack_arc(stack, cached_arc)));
                scopes
                    .const_defines
                    .entry(cls.members)
                    .or_insert_with(|| (ord, current_stack_arc(stack, cached_arc)));
            }
            Op::AllocObject { shape } | Op::CreatePrivateNames { names: shape, .. } => {
                let ord = *define_ord;
                *define_ord = define_ord.saturating_add(1);
                scopes
                    .const_defines
                    .entry(*shape)
                    .or_insert_with(|| (ord, current_stack_arc(stack, cached_arc)));
            }
            _ => {}
        }
    }
    match op {
        Op::Mov { src } => {
            if let Some(res) = inst_result
                && let Some(ev) = val_envs.get(src).cloned()
            {
                val_envs.insert(res, ev);
            }
        }
        Op::Phi { entries } => {
            if let Some(res) = inst_result {
                let mut meet_chain: Option<(Vec<Arc<EnvFrame>>, usize)> = None;
                for entry in entries {
                    if let Some(ev) = val_envs.get(&entry.value) {
                        let (rc, rs) = ev.realized_chain();
                        meet_chain = Some(match meet_chain {
                            None => (rc, rs),
                            Some((m, ms)) => {
                                let cp = common_prefix(&m, &rc);
                                let cp_len = cp.len();
                                (cp, ms.min(rs).min(cp_len))
                            }
                        });
                    }
                }
                if let Some((chain, s_len)) = meet_chain {
                    val_envs.insert(
                        res,
                        EnvVal {
                            chain,
                            seed_len: s_len,
                            hops: 0,
                        },
                    );
                }
            }
        }
        Op::GetEnv { env, level } => {
            if let Some(res) = inst_result {
                let ev = match env {
                    EnvBase::Current => EnvVal {
                        chain: stack.clone(),
                        seed_len: seed_len.min(stack.len()),
                        hops: *level as usize,
                    },
                    EnvBase::Value(v) => {
                        let mut base = val_envs.get(v).cloned().unwrap_or_else(|| EnvVal {
                            chain: seed_arcs.to_vec(),
                            seed_len,
                            hops: effective_env_level(module, EnvBase::Value(*v), 0) as usize,
                        });
                        base.hops = base.hops.saturating_add(*level as usize);
                        base
                    }
                };
                val_envs.insert(res, ev);
            }
        }
        Op::NewLexEnv {
            parent, num_vars, ..
        } => match parent {
            EnvBase::Current => {
                let frame = Arc::new(EnvFrame {
                    slots: vec![None; *num_vars as usize],
                    priv_names: Vec::new(),
                });
                *cached_arc = None;
                stack.push(frame);
                if let Some(res) = inst_result {
                    val_envs.insert(
                        res,
                        EnvVal {
                            chain: stack.clone(),
                            seed_len: seed_len.min(stack.len()),
                            hops: 0,
                        },
                    );
                }
            }
            EnvBase::Value(v) => {
                let (mut pchain, pseed) = val_envs
                    .get(v)
                    .map(EnvVal::realized_chain)
                    .unwrap_or_else(|| (seed_arcs.to_vec(), seed_len));
                let target_depth = pchain.len();
                let collides = *num_vars > 0
                    && (target_depth < seed_len || !used_value_depths.insert(target_depth));
                let slots = if collides {
                    let tag = 1_000_000usize.saturating_add(iid.index());
                    (0..*num_vars)
                        .map(|s| Some(format!("v{tag}_{s}")))
                        .collect()
                } else {
                    vec![None; *num_vars as usize]
                };
                let frame = Arc::new(EnvFrame {
                    slots,
                    priv_names: Vec::new(),
                });
                pchain.push(frame);
                if let Some(res) = inst_result {
                    val_envs.insert(
                        res,
                        EnvVal {
                            chain: pchain,
                            seed_len: pseed,
                            hops: 0,
                        },
                    );
                }
            }
        },
        Op::NewLexEnvWithName {
            parent,
            num_vars,
            scope_names,
        } => {
            let names = string_array(module, *scope_names).unwrap_or_default();
            let mut slots: Vec<Option<String>> = names.into_iter().map(Some).collect();
            slots.resize(*num_vars as usize, None);
            let frame = Arc::new(EnvFrame {
                slots,
                priv_names: Vec::new(),
            });
            match parent {
                EnvBase::Current => {
                    *cached_arc = None;
                    stack.push(frame);
                    if let Some(res) = inst_result {
                        val_envs.insert(
                            res,
                            EnvVal {
                                chain: stack.clone(),
                                seed_len: seed_len.min(stack.len()),
                                hops: 0,
                            },
                        );
                    }
                }
                EnvBase::Value(v) => {
                    let (mut pchain, pseed) = val_envs
                        .get(v)
                        .map(EnvVal::realized_chain)
                        .unwrap_or_else(|| (seed_arcs.to_vec(), seed_len));
                    pchain.push(frame);
                    if let Some(res) = inst_result {
                        val_envs.insert(
                            res,
                            EnvVal {
                                chain: pchain,
                                seed_len: pseed,
                                hops: 0,
                            },
                        );
                    }
                }
            }
        }
        Op::PopLexEnv => {
            *cached_arc = None;
            stack.pop();
        }
        Op::CreatePrivateNames { count, names } => {
            if let Some(top) = stack.last_mut() {
                *cached_arc = None;
                let top_mut = Arc::make_mut(top);
                for n in string_array(module, *names).unwrap_or_default() {
                    top_mut.priv_names.push(Some(n));
                }
            }
            if let Some(ConstView::ArrayLiteral(elems)) = module.consts.get(*names) {
                let own = stack.len() > seed_len;
                let mut cur_slot = *count;
                for &ecid in elems {
                    if matches!(module.consts.get(ecid), Some(ConstView::MethodRef { .. })) {
                        let slot_name = resolve_slot_usize(stack.as_slice(), 0, cur_slot)
                            .unwrap_or_else(|| lex_fallback_usize(stack.len(), 0, cur_slot));
                        scopes
                            .priv_method_slots
                            .insert((iid, cur_slot), (slot_name, 0, own));
                        cur_slot = cur_slot.saturating_add(1);
                    }
                }
            }
        }
        Op::GetLexVar {
            env,
            level,
            slot,
            kind,
        }
        | Op::PutLexVar {
            env,
            level,
            slot,
            kind,
            ..
        } => {
            let (chain_ref, eff_seed, total_level) = match env {
                EnvBase::Current => (stack.as_slice(), seed_len, *level as usize),
                EnvBase::Value(v) => match val_envs.get(v) {
                    Some(ev) => (
                        ev.chain.as_slice(),
                        ev.seed_len,
                        (*level as usize).saturating_add(ev.hops),
                    ),
                    None => (
                        seed_arcs,
                        seed_len,
                        effective_env_level(module, *env, *level) as usize,
                    ),
                },
            };
            let eff_level_u16 = total_level.min(u16::MAX as usize) as u16;
            scopes.effective_levels.insert(iid, eff_level_u16);
            if matches!(
                op,
                Op::PutLexVar {
                    kind: erek_ir::LexEnvKind::Plain | erek_ir::LexEnvKind::Sendable,
                    ..
                }
            ) && total_level < chain_ref.len().saturating_sub(eff_seed)
            {
                scopes.own_lex.insert(iid);
            }
            let name = match kind {
                erek_ir::LexEnvKind::Patch => format!("v999999_{slot}"),
                erek_ir::LexEnvKind::Plain | erek_ir::LexEnvKind::Sendable => {
                    resolve_slot_usize(chain_ref, total_level, *slot)
                        .unwrap_or_else(|| lex_fallback_usize(chain_ref.len(), total_level, *slot))
                }
            };
            scopes.resolved.insert(iid, name);
        }
        Op::LoadPrivate { level, slot, .. }
        | Op::StorePrivate { level, slot, .. }
        | Op::DefinePrivate { level, slot, .. }
        | Op::TestPrivate { level, slot, .. } => {
            // Walk the FULL seeded lexical stack so nested methods and closures
            // inside a class resolve `#private` fields from the enclosing class
            // frame identically to the class body, falling back to absolute env
            // index `p{abs}_{slot}` (`R5-4`).
            let name = resolve_priv(stack, *level, *slot)
                .unwrap_or_else(|| priv_fallback(stack.len(), *level, *slot));
            scopes.resolved.insert(iid, name);
        }
        _ => {}
    }
}

/// The cosmetic fallback for an UNNAMED slot (gap G1): keyed by the
/// frame's ABSOLUTE index in the seeded chain (`v{abs}_{slot}`) so the
/// owning function and every capturing reader compute the SAME name for
/// the same frame — the relative `v{level}_{slot}` keyed by the access
/// site's depth was only self-consistent when reader and writer happened
/// to sit at the same depth (dream gate: for-update-continue-1,
/// "v2_1 is not defined"/"v2_1$1 is not a function"). When the chain
/// was meet-truncated above the target (frame unknown), the legacy
/// relative form is kept — the module-top orphan predeclarations
/// (`emit::orphan_lexenv_names`) cover those.
fn lex_fallback_usize(stack_len: usize, level: usize, slot: u16) -> String {
    match stack_len.checked_sub(1usize.saturating_add(level)) {
        Some(abs) => format!("v{abs}_{slot}"),
        None => format!("v{level}_{slot}"),
    }
}

fn priv_fallback(stack_len: usize, level: u16, slot: u16) -> String {
    match stack_len.checked_sub(1 + level as usize) {
        Some(abs) => format!("p{abs}_{slot}"),
        None => format!("p{level}_{slot}"),
    }
}

/// Resolve `{level, slot}` against the chain: `level` envs up from the
/// top, `slot` within that frame.
fn resolve_slot_usize(stack: &[Arc<EnvFrame>], level: usize, slot: u16) -> Option<String> {
    let idx = stack.len().checked_sub(1usize.saturating_add(level))?;
    stack.get(idx)?.slots.get(slot as usize)?.clone()
}

/// Resolve a private name `{level, slot}` (slot indexes the frame's
/// private-name table).
fn resolve_priv(stack: &[Arc<EnvFrame>], level: u16, slot: u16) -> Option<String> {
    let idx = stack.len().checked_sub(1 + level as usize)?;
    stack.get(idx)?.priv_names.get(slot as usize)?.clone()
}

/// Read a `Const::ArrayLiteral` of `Const::String` (scope names / private
/// names); `None` if the const has a different shape.
fn string_array(module: &Module, id: erek_ir::ConstId) -> Option<Vec<String>> {
    match module.consts.get(id)? {
        ConstView::ArrayLiteral(items) => items
            .iter()
            .map(|&cid| match module.consts.get(cid)? {
                ConstView::String(s) => Some(sym_str(module, s)),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

/// Augmented (Normal + Exceptional) reverse post-order from the entry;
/// unreached blocks appended in `func.blocks` order (deterministic).
fn augmented_rpo(module: &Module, func_id: FuncId) -> Vec<BlockId> {
    let Some(func) = module.func(func_id) else {
        return Vec::new();
    };
    let block_set: HashSet<BlockId> = func.blocks.iter().copied().collect();
    // Augmented successors: inverse of the stored preds (both kinds).
    let mut succs: BTreeMap<BlockId, Vec<BlockId>> = BTreeMap::new();
    for &b in &func.blocks {
        if let Some(block) = module.block(b) {
            for e in &block.preds {
                if block_set.contains(&e.from) {
                    succs.entry(e.from).or_default().push(b);
                }
            }
        }
    }
    let mut visited = std::collections::BTreeSet::new();
    let mut post = Vec::new();
    if let Some(entry) = func.entry()
        && visited.insert(entry)
    {
        let mut stack: Vec<(BlockId, usize)> = vec![(entry, 0)];
        while let Some((b, idx)) = stack.last_mut() {
            let cur = *b;
            let next_succ = succs.get(&cur).and_then(|s| s.get(*idx)).copied();
            if let Some(s) = next_succ {
                *idx += 1;
                if visited.insert(s) {
                    stack.push((s, 0));
                }
            } else {
                stack.pop();
                post.push(cur);
            }
        }
    }
    post.reverse();
    for &b in &func.blocks {
        if visited.insert(b) {
            post.push(b);
        }
    }
    post
}

/// The `DebugData.local_names` name whose scope extent contains `inst`
/// (first match in declaration order — deterministic; the extents are
/// the lift's instruction-mapped form of the debug info's start/end).
/// The caller still legalizes and dedups.
pub fn local_name_in(module: &Module, debug: &DebugData, inst: InstId) -> Option<String> {
    for ln in &debug.local_names {
        let Some(scope) = ln.scope else { continue };
        if scope.start <= inst && inst <= scope.end {
            return Some(sym_str(module, ln.name));
        }
    }
    None
}

/// Return `Some(ov)` when `overlay` is `Some` and `!ov.is_empty()`.
#[inline]
#[must_use]
pub(crate) fn active_symbol_overlay(
    overlay: Option<&erek_ir::SymbolOverlay>,
) -> Option<&erek_ir::SymbolOverlay> {
    overlay.filter(|ov| !ov.is_empty())
}

/// Extract the unqualified leaf stem of a qualified function display string
/// (splitting from the right on `"::"`, `"#"`, `"."`, or `"/"`).
#[must_use]
pub(crate) fn display_name_leaf_stem(display: &str) -> Option<&str> {
    let trimmed = display.trim();
    if trimmed.is_empty() {
        return None;
    }
    let stem = trimmed
        .rsplit([':', '#', '.', '/'])
        .find(|seg| !seg.is_empty())
        .unwrap_or(trimmed);
    (!stem.is_empty()).then_some(stem)
}

/// Resolve a zero-mutation [`erek_ir::SymbolOverlay`] leaf identifier override
/// for `func`, checking [`erek_ir::SymbolOverlay::function_leaf_name`] first and
/// falling back to the leaf stem of
/// [`erek_ir::SymbolOverlay::function_display_name`].
#[must_use]
pub(crate) fn overlay_func_leaf_name(
    overlay: Option<&erek_ir::SymbolOverlay>,
    func: FuncId,
) -> Option<String> {
    let ov = active_symbol_overlay(overlay)?;
    if let Some(leaf) = ov.function_leaf_name(func)
        && !leaf.is_empty()
    {
        return Some(leaf.to_string());
    }
    ov.function_display_name(func)
        .and_then(display_name_leaf_stem)
        .map(str::to_string)
}

/// Resolve a property [`erek_ir::Sym`] inside `class_id` against `overlay`
/// without mutating `module`.
#[inline]
#[must_use]
pub(crate) fn resolve_prop_sym(
    module: &Module,
    overlay: Option<&erek_ir::SymbolOverlay>,
    class_id: ClassId,
    prop_sym: erek_ir::Sym,
) -> String {
    if let Some(ov) = active_symbol_overlay(overlay)
        && let Some(restored) = ov.property_sym_in_class(&module.sym, class_id, prop_sym)
    {
        return restored.to_string();
    }
    sym_str(module, prop_sym)
}

/// Resolve a lossless UTF-8 property name inside `class_id` against `overlay`
/// (`None` when `prop_sym` is a lone-surrogate MUTF-8 symbol).
#[inline]
#[must_use]
pub(crate) fn resolve_prop_sym_lossless<'a>(
    module: &'a Module,
    overlay: Option<&'a erek_ir::SymbolOverlay>,
    class_id: ClassId,
    prop_sym: erek_ir::Sym,
) -> Option<&'a str> {
    if let Some(ov) = active_symbol_overlay(overlay)
        && let Some(restored) = ov.property_sym_in_class(&module.sym, class_id, prop_sym)
    {
        return Some(restored);
    }
    module.sym.as_str(prop_sym)
}

/// Resolve a raw property name string inside `class_id` against `overlay`
/// without mutating `module`.
#[inline]
#[must_use]
pub(crate) fn resolve_prop_str(
    overlay: Option<&erek_ir::SymbolOverlay>,
    class_id: ClassId,
    raw_name: &str,
) -> String {
    if let Some(ov) = active_symbol_overlay(overlay)
        && let Some(restored) = ov.property_name_in_class(class_id, raw_name)
    {
        return restored.to_string();
    }
    raw_name.to_string()
}

/// A raw name hint from the defining op's own `Sym` payload
/// (`Sym`s on the defining ops such as `LoadProp.name` as hints).
#[cfg(test)]
pub fn op_name_hint(module: &Module, op: &Op) -> Option<String> {
    op_name_hint_with_overlay(module, op, ClassId::new(0), None)
}

/// [`op_name_hint`] consulting an optional zero-mutation [`erek_ir::SymbolOverlay`].
pub(crate) fn op_name_hint_with_overlay(
    module: &Module,
    op: &Op,
    enclosing_class: ClassId,
    overlay: Option<&erek_ir::SymbolOverlay>,
) -> Option<String> {
    let ov = active_symbol_overlay(overlay);
    match op {
        Op::LoadProp { name, .. }
        | Op::StoreProp { name, .. }
        | Op::StoreOwnPropName { name, .. } => {
            Some(resolve_prop_sym(module, ov, enclosing_class, *name))
        }
        Op::TryGetGlobal { name, .. }
        | Op::StoreGlobal { name, .. }
        | Op::StoreGlobalRecord { name, .. }
        | Op::TryStoreGlobal { name, .. } => Some(sym_str(module, *name)),
        Op::EtsLoadByName { field: name, .. } | Op::EtsStoreByName { field: name, .. } => {
            let s = sym_str(module, *name);
            let peeled = s.strip_prefix("%%property-").unwrap_or(&s);
            Some(resolve_prop_str(ov, enclosing_class, peeled))
        }
        Op::EtsCallByName { method: name, .. } => {
            let s = sym_str(module, *name);
            if matches!(s.as_str(), "<ctor>" | "<cctor>")
                || crate::static_folds::is_ets_function_invoke_name(&s)
            {
                None
            } else {
                let peeled = s
                    .strip_prefix("%%get-")
                    .or_else(|| s.strip_prefix("%%set-"))
                    .unwrap_or(&s);
                Some(resolve_prop_str(ov, enclosing_class, peeled))
            }
        }
        Op::LoadField { class, field, .. } | Op::LoadStaticField { class, field } => module
            .class(*class)
            .and_then(|c| c.fields.get(field.index()))
            .map(|fd| {
                let s = sym_str(module, fd.name);
                let peeled = s.strip_prefix("%%property-").unwrap_or(&s);
                resolve_prop_str(ov, *class, peeled)
            }),
        Op::DefineFunc { body, .. } => overlay_func_leaf_name(ov, *body).or_else(|| {
            module.func(*body).and_then(|f| {
                let s = sym_str(module, f.name);
                match crate::legalize::unmangle_es2abc_name(&s) {
                    Some("") => None,
                    Some(clean) => Some(clean.to_string()),
                    None => Some(s),
                }
            })
        }),
        Op::CallStatic { callee: body, .. } | Op::CallVirt { callee: body, .. } => {
            module.func(*body).and_then(|f| {
                let s = sym_str(module, f.name);
                if matches!(s.as_str(), "<ctor>" | "<cctor>")
                    || crate::static_folds::is_ets_function_invoke_name(&s)
                {
                    None
                } else if let Some(prop) = s
                    .strip_prefix("%%get-")
                    .or_else(|| s.strip_prefix("%%set-"))
                {
                    Some(resolve_prop_str(ov, f.class_id, prop))
                } else {
                    Some(overlay_func_leaf_name(ov, *body).unwrap_or(s))
                }
            })
        }
        Op::DefineClass(cls) | Op::DefineSendableClass(cls) => overlay_func_leaf_name(ov, cls.ctor)
            .or_else(|| {
                module.func(cls.ctor).and_then(|f| {
                    let s = sym_str(module, f.name);
                    match crate::legalize::unmangle_es2abc_name(&s) {
                        Some("") => None,
                        Some(clean) => Some(clean.to_string()),
                        None => Some(s),
                    }
                })
            }),
        _ => None,
    }
}

/// The synthetic fallback for a module-local slot (gap G2 — used only
/// when [`module_slot_names`] finds no consistent file evidence).
pub fn module_slot_fallback(index: u32) -> String {
    format!("m{index}")
}

/// Resolve module-var slot indices to their source-level binding names
/// (gap G2 closure, d-P9). The format carries no slot↔name table (the
/// `_ESSlotNumberAnnotation` records per-function lexenv slot COUNTS —
/// unrelated), but two FILE FACTS pin a slot to its binding name:
///
/// 1. **TDZ guard name** — es2abc emits `throw.undefinedifholewithname
///    "<name>"` on every read of a module-level `let`/`const` binding;
///    a [`Op::ThrowUndefinedIfHoleWithName`] whose checked value is a
///    [`Op::LoadModuleVar`] result names that slot. (The runtime-name
///    form [`Op::ThrowUndefinedIfHole`] resolves likewise when its name
///    operand is a const string.)
/// 2. **Stored named definition** — a top-level `function f`/`class C`
///    compiles to `definefunc`/`defineclass` + `stmodulevar` into the
///    declaration's OWN slot: a [`Op::StoreModuleVar`] whose value
///    traces through `Mov`/`AllocClosure` passthroughs to a
///    `DefineFunc`/`DefineClass`/`DefineSendableClass` binds the slot to
///    that definition's file name.
///
/// Honesty rules (fallback, never fabrication): contradictory names for
/// one slot poison it; one name claimed by two slots poisons BOTH (one
/// binding = one slot); names colliding with an import local or a
/// `StoreGlobal` predeclaration are dropped (the emitted module-scope
/// `let` would be a duplicate declaration).
pub fn module_slot_names(module: &Module) -> BTreeMap<u32, String> {
    // slot → candidate name; `None` = poisoned by contradictory evidence.
    let mut candidates: BTreeMap<u32, Option<String>> = BTreeMap::new();
    // Names already bound at module scope by other predeclarations
    // (imports, global-store `var`s): a resolved `let` of the same name
    // would be a duplicate declaration, so the slot keeps its fallback.
    let mut taken: BTreeSet<String> = BTreeSet::new();
    for imp in &module.imports {
        let local = match imp {
            erek_ir::module::ImportDecl::Regular { local_name, .. }
            | erek_ir::module::ImportDecl::Namespace { local_name, .. } => *local_name,
        };
        taken.insert(sanitize(&sym_str(module, local)));
    }
    for_each_live_inst(module, |inst| match &inst.op {
        Op::ThrowUndefinedIfHoleWithName { name, value } => {
            if let Some(slot) = load_module_slot(module, *value) {
                consider(&mut candidates, slot, sym_str(module, *name));
            }
        }
        Op::ThrowUndefinedIfHole { name, value } => {
            if let Some(slot) = load_module_slot(module, *value)
                && let Some(n) = const_string(module, *name)
            {
                consider(&mut candidates, slot, n);
            }
        }
        Op::StoreModuleVar { index, value } => {
            if let Some(name) = defined_value_name(module, *value) {
                consider(&mut candidates, *index, name);
            }
        }
        Op::StoreGlobal { name, .. }
        | Op::StoreGlobalRecord { name, .. }
        | Op::TryStoreGlobal { name, .. } => {
            taken.insert(sanitize(&sym_str(module, *name)));
        }
        _ => {}
    });

    // One binding = one slot: a name claimed by two distinct slots is
    // contradictory; drop both.
    let mut name_count: BTreeMap<String, usize> = BTreeMap::new();
    for cand in candidates.values().flatten() {
        *name_count.entry(sanitize(cand)).or_insert(0) += 1;
    }

    let mut resolved = BTreeMap::new();
    for (slot, cand) in candidates {
        let Some(name) = cand else { continue };
        let name = sanitize(&name);
        if name_count.get(&name).copied().unwrap_or(0) > 1 || taken.contains(&name) {
            continue;
        }
        resolved.insert(slot, name);
    }
    resolved
}

/// Record a slot↔name candidate; a second DISTINCT name poisons the slot.
fn consider(candidates: &mut BTreeMap<u32, Option<String>>, slot: u32, name: String) {
    match candidates.entry(slot) {
        std::collections::btree_map::Entry::Vacant(v) => {
            v.insert(Some(name));
        }
        std::collections::btree_map::Entry::Occupied(mut o) => {
            if o.get().as_ref() != Some(&name) {
                o.insert(None);
            }
        }
    }
}

/// The defining instruction of an SSA value (params/globals have none).
fn def_inst(module: &Module, v: ValueId) -> Option<&erek_ir::function::Inst> {
    match module.value(v)?.def {
        ValueDef::Inst(iid) => module.inst(iid),
        _ => None,
    }
}

/// The module slot loaded by the value's defining op, when it is a
/// [`Op::LoadModuleVar`].
fn load_module_slot(module: &Module, v: ValueId) -> Option<u32> {
    match &def_inst(module, v)?.op {
        Op::LoadModuleVar {
            index,
            kind: ModuleVarKind::Local | ModuleVarKind::SendableLocal,
        } => Some(*index),
        _ => None,
    }
}

/// A const-string value's text (for the runtime-name TDZ form).
fn const_string(module: &Module, v: ValueId) -> Option<String> {
    match &def_inst(module, v)?.op {
        Op::LoadConst(cid) => match module.consts.get(*cid)? {
            ConstView::String(sym) => Some(sym_str(module, sym)),
            _ => None,
        },
        _ => None,
    }
}

/// The name of the definition a stored value traces to, following
/// `Mov`/`AllocClosure` passthroughs (bounded, like `closure_of`).
fn defined_value_name(module: &Module, v: ValueId) -> Option<String> {
    let mut cur = v;
    for _ in 0..16 {
        match &def_inst(module, cur)?.op {
            Op::Mov { src } => cur = *src,
            Op::AllocClosure { func } => cur = *func,
            Op::DefineFunc { body, .. } => {
                return module
                    .func(*body)
                    .map(|f| demangle_internal_name(sym_str(module, f.name)));
            }
            Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                return module
                    .func(cls.ctor)
                    .map(|f| demangle_internal_name(sym_str(module, f.name)));
            }
            _ => return None,
        }
    }
    None
}

/// Demangle an es2panda internal function name (12.0.6+/13/24 formats):
/// scope/kind tags are `#`-separated segments (es2panda
/// `util/helpers.h`: `FUNC_NAME_SEPARATOR` `#`, `FUNCTION_TAG` `*`,
/// `CLASS_SCOPE_TAG` `~`, `INDEX_NAME_SPICIFIER` `@`, `CTOR_TAG` `=`),
/// so a module-scope function compiles as `#*#add` and a class ctor as
/// `#~@0=#Box`. The segment after the LAST `#` is the source name (JS
/// identifiers never contain `#`). Unmangled names (≤12.0.2) pass
/// through verbatim. Applied ONLY to the module-slot evidence channel —
/// display names elsewhere keep the file's verbatim bytes.
fn demangle_internal_name(raw: String) -> String {
    if let Some(unmangled) = crate::legalize::unmangle_es2abc_name(&raw)
        && !unmangled.is_empty()
    {
        return unmangled.to_string();
    }
    match raw.rfind('#') {
        Some(i) if i + 1 < raw.len() && !raw[i + 1..].starts_with('^') => raw[i + 1..].to_string(),
        _ => raw,
    }
}

/// The synthetic fallback for a module namespace slot (gap G2).
pub fn namespace_fallback(index: u32) -> String {
    format!("ns{index}")
}

fn build_per_class_module_envs(
    module: &Module,
    method_refs: &ConstMethodRefCache,
) -> HashMap<ClassId, RecordModuleEnv> {
    let mut out = HashMap::with_capacity(module.classes.len());
    let any_class_has_esm =
        (0..module.classes.len()).any(|i| module.class_es_module(ClassId::new(i as u32)).is_some());
    let standalone_esm = if !module.imports.is_empty()
        || !module.exports.is_empty()
        || !module.module_requests.is_empty()
    {
        Some(EsModule {
            imports: module.imports.clone(),
            exports: module.exports.clone(),
            module_requests: module.module_requests.clone(),
        })
    } else {
        None
    };

    for (ci, cls) in module.classes.iter().enumerate() {
        let cid = ClassId::new(ci as u32);
        let desc = sym_str(module, cls.descriptor);
        let is_global_cls = cls.role.is_global() || desc == "L_GLOBAL;";
        let esm = module.class_es_module(cid).or_else(|| {
            (!any_class_has_esm || is_global_cls)
                .then_some(standalone_esm.as_ref())
                .flatten()
        });

        let mut env = RecordModuleEnv::default();
        let mut taken = BTreeSet::new();
        let mut module_top_bindings: HashSet<String> = HashSet::new();

        // Collect local-slot candidates and top-level/hoisted bindings first so
        // `import` local bindings can be disambiguated (`foo$1`) when they
        // collide with hoisted `var`/`let`/`function`/`class` bindings (`R5-6c`).
        let mut candidates: BTreeMap<u32, Option<String>> = BTreeMap::new();
        let mut inspect_op = |op: &Op, is_main_fn: bool| match op {
            Op::StoreGlobal { name, .. }
            | Op::StoreGlobalRecord { name, .. }
            | Op::TryStoreGlobal { name, .. } => {
                let s = sanitize(&sym_str(module, *name));
                taken.insert(s.clone());
                module_top_bindings.insert(s);
            }
            Op::NewLexEnvWithName { scope_names, .. } if is_main_fn => {
                if let Some(names) = string_array(module, *scope_names) {
                    for n in names {
                        module_top_bindings.insert(sanitize(&n));
                    }
                }
            }
            Op::ThrowUndefinedIfHoleWithName { name, value } => {
                if let Some(slot) = load_local_module_slot(module, *value) {
                    consider(&mut candidates, slot, sym_str(module, *name));
                }
            }
            Op::ThrowUndefinedIfHole { name, value } => {
                if let Some(slot) = load_local_module_slot(module, *value)
                    && let Some(n) = const_string(module, *name)
                {
                    consider(&mut candidates, slot, n);
                }
            }
            Op::StoreModuleVar { index, value } => {
                if let Some(name) = defined_value_name(module, *value) {
                    consider(&mut candidates, *index, name);
                }
            }
            _ => {}
        };
        let iter_methods: Vec<FuncId> = if !any_class_has_esm && standalone_esm.is_some() {
            (0..module.functions.len())
                .map(|i| FuncId::new(i as u32))
                .collect()
        } else {
            cls.methods.clone()
        };
        let mut inner_defined_fns: HashSet<FuncId> = HashSet::new();
        let mut seen_defined_consts: HashSet<erek_ir::ConstId> = HashSet::new();
        for &fid in &iter_methods {
            let Some(fd) = module.func(fid) else {
                continue;
            };
            let is_main_fn = fd.role.is_module_init() || sym_str(module, fd.name) == "func_main_0";
            for &bid in &fd.blocks {
                let Some(block) = module.block(bid) else {
                    continue;
                };
                for &iid in &block.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::DefineFunc { body, .. } => {
                            inner_defined_fns.insert(*body);
                        }
                        Op::DefineClass(c) | Op::DefineSendableClass(c) => {
                            inner_defined_fns.insert(c.ctor);
                            if seen_defined_consts.insert(c.members) {
                                inner_defined_fns
                                    .extend(method_refs.get(c.members).iter().copied());
                            }
                        }
                        Op::AllocObject { shape } | Op::CreatePrivateNames { names: shape, .. } => {
                            if seen_defined_consts.insert(*shape) {
                                inner_defined_fns.extend(method_refs.get(*shape).iter().copied());
                            }
                        }
                        _ => {}
                    }
                    inspect_op(&inst.op, is_main_fn);
                }
            }
        }
        for &fid in &iter_methods {
            if inner_defined_fns.contains(&fid) {
                continue;
            }
            if let Some(fd) = module.func(fid) {
                let fname = sym_str(module, fd.name);
                if !fd.role.is_singleton_init() && fname != "func_main_0" {
                    module_top_bindings.insert(sanitize(&demangle_internal_name(fname)));
                }
            }
        }
        for cand in candidates.values().flatten() {
            module_top_bindings.insert(sanitize(cand));
        }

        if let Some(esm) = esm {
            let mut req_slots_by_spec: HashMap<erek_ir::Sym, Vec<u32>> =
                HashMap::with_capacity(esm.module_requests.len());
            for (ridx, req) in esm.module_requests.iter().enumerate() {
                req_slots_by_spec
                    .entry(req.specifier)
                    .or_default()
                    .push(ridx as u32);
            }
            let mut imp_legal = crate::legalize::Legalizer::new();
            let mut ext_idx = 0u32;
            for imp in &esm.imports {
                match imp {
                    ImportDecl::Regular { local_name, .. } => {
                        let raw = sym_str(module, *local_name);
                        let local = imp_legal.mint_avoiding(&raw, &module_top_bindings);
                        taken.insert(local.clone());
                        env.import_locals.push(local.clone());
                        env.external_slots.insert(ext_idx, local);
                        ext_idx += 1;
                    }
                    ImportDecl::Namespace {
                        local_name,
                        module_request,
                    } => {
                        let raw = sym_str(module, *local_name);
                        let local = imp_legal.mint_avoiding(&raw, &module_top_bindings);
                        taken.insert(local.clone());
                        env.import_locals.push(local.clone());
                        if let Some(rindices) = req_slots_by_spec.get(module_request) {
                            for &ridx in rindices {
                                env.namespace_slots.insert(ridx, local.clone());
                            }
                        } else if esm.module_requests.is_empty() {
                            // Synthetic IR modules that populate `imports` without
                            // `module_requests` still bind slot 0 when unambiguous.
                            env.namespace_slots.entry(0).or_insert(local);
                        }
                    }
                }
            }
        }

        // Supplement unclaimed local slots from `ExportDecl::Local` in unique
        // `local_name` declaration order (upstream `SourceTextModule` local
        // export index assignment).
        if let Some(esm) = esm {
            let mut distinct_locals = Vec::new();
            let mut seen_locals = BTreeSet::new();
            for exp in &esm.exports {
                if let ExportDecl::Local { local_name, .. } = exp {
                    let raw = sym_str(module, *local_name);
                    if seen_locals.insert(raw.clone()) {
                        distinct_locals.push(raw);
                    }
                }
            }
            for (slot_idx, raw_name) in distinct_locals.into_iter().enumerate() {
                candidates.entry(slot_idx as u32).or_insert(Some(raw_name));
            }
        }

        let mut name_count: BTreeMap<String, usize> = BTreeMap::new();
        for cand in candidates.values().flatten() {
            *name_count.entry(sanitize(cand)).or_insert(0) += 1;
        }
        for (slot, cand) in candidates {
            let Some(name) = cand else { continue };
            let name = sanitize(&name);
            if name_count.get(&name).copied().unwrap_or(0) > 1 || taken.contains(&name) {
                continue;
            }
            env.local_slots.insert(slot, name);
        }

        out.insert(cid, env);
    }
    out
}

fn load_local_module_slot(module: &Module, v: ValueId) -> Option<u32> {
    match &def_inst(module, v)?.op {
        Op::LoadModuleVar {
            index,
            kind: ModuleVarKind::Local | ModuleVarKind::SendableLocal,
        } => Some(*index),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use erek_ir::consts::Const;
    use erek_ir::function::{Block, FunctionData, Inst, Value};
    use erek_ir::id::ClassId;
    use erek_ir::module::{ClassData, FunctionKind};
    use erek_ir::ty::Ty;

    // ── Hand-built module scaffolding (mirrors tests/common) ─────────

    fn mk_module() -> Module {
        let mut m = Module::new();
        let name = m.sym.intern("Ltest;");
        m.classes.push(ClassData::new(name, name));
        m
    }

    /// A fresh function with one empty entry block.
    fn add_fn(m: &mut Module, name: &str) -> FuncId {
        let sym = m.sym.intern(name);
        let id = FuncId::new(m.functions.len() as u32);
        m.functions.push(FunctionData::new(
            ClassId::new(0),
            sym,
            FunctionKind::Function,
        ));
        let b = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.func_mut(id).unwrap().blocks.push(b);
        id
    }

    fn entry_of(m: &Module, f: FuncId) -> BlockId {
        m.func(f).unwrap().blocks[0]
    }

    fn push_inst(m: &mut Module, b: BlockId, op: Op) -> InstId {
        let id = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op,
            result: None,
            block: b,
            loc: None,
        });
        m.block_mut(b).unwrap().insts.push(id);
        id
    }

    fn emit_val(m: &mut Module, b: BlockId, op: Op) -> ValueId {
        let inst = push_inst(m, b, op);
        let val = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Inst(inst),
            ty: Ty::Any,
        });
        m.inst_mut(inst).unwrap().result = Some(val);
        val
    }

    fn add_param(m: &mut Module, f: FuncId) -> ValueId {
        let idx = m.func(f).unwrap().params.len() as u16;
        let val = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(idx),
            ty: Ty::Any,
        });
        m.func_mut(f).unwrap().params.push(val);
        val
    }

    #[test]
    fn common_prefix_meet() {
        let f = |names: &[&str]| {
            Arc::new(EnvFrame {
                slots: names.iter().map(|s| Some(s.to_string())).collect(),
                priv_names: vec![],
            })
        };
        let a = vec![f(&["x", "y"]), f(&["z"])];
        let b = vec![f(&["x", "y"]), f(&["w"])];
        let m = common_prefix(&a, &b);
        assert_eq!(m, vec![f(&["x", "y"])]);
    }

    // ── CreatePrivateNames with an empty env stack (285) ─────────────

    #[test]
    fn create_private_names_empty_stack() {
        let mut m = mk_module();
        let f = add_fn(&mut m, "f");
        let b = entry_of(&m, f);
        let nx = m.sym.intern("x");
        let nx_cid = m.consts.intern(Const::String(nx));
        let names = m.consts.push_array(vec![nx_cid]);
        // No NewLexEnv precedes it: there is no frame to register into.
        let iid = push_inst(&mut m, b, Op::CreatePrivateNames { count: 1, names });
        let scopes = NameScopes::build(&m, f);
        // Nothing resolved, no panic.
        assert_eq!(scopes.name_of(iid), None);
    }

    // ── op_name_hint store/global arms (419-423) ─────────────────────

    #[test]
    fn op_name_hint_variants() {
        let mut m = mk_module();
        let f = add_fn(&mut m, "f");
        let v = add_param(&mut m, f);
        let s = m.sym.intern("hint");
        let cases = [
            Op::LoadProp { object: v, name: s },
            Op::StoreProp {
                object: v,
                name: s,
                value: v,
            },
            Op::StoreOwnPropName {
                object: v,
                name: s,
                value: v,
                kind: erek_ir::OwnStoreKind::OwnProp,
            },
            Op::TryGetGlobal {
                name: s,
                default: None,
            },
            Op::StoreGlobal { name: s, value: v },
            Op::StoreGlobalRecord {
                name: s,
                value: v,
                is_const: false,
            },
            Op::TryStoreGlobal { name: s, value: v },
        ];
        for op in &cases {
            assert_eq!(op_name_hint(&m, op).as_deref(), Some("hint"), "{op:?}");
        }
        assert_eq!(op_name_hint(&m, &Op::PopLexEnv), None);
        // Define-op hints resolve through the function table.
        let inner = add_fn(&mut m, "inner");
        let define = Op::DefineFunc {
            body: inner,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        };
        assert_eq!(op_name_hint(&m, &define).as_deref(), Some("inner"));
    }

    // ── Module-slot TDZ evidence (474-476) + const_string (559-567) ──

    #[test]
    fn module_slot_tdz_evidence() {
        let mut m = mk_module();
        let f = add_fn(&mut m, "f");
        let b = entry_of(&m, f);
        let slot = emit_val(
            &mut m,
            b,
            Op::LoadModuleVar {
                index: 7,
                kind: erek_ir::ModuleVarKind::Local,
            },
        );
        // A runtime-name guard whose name is a const string names slot 7.
        let name = {
            let sym = m.sym.intern("myVar");
            let cid = m.consts.push(Const::String(sym));
            emit_val(&mut m, b, Op::LoadConst(cid))
        };
        push_inst(&mut m, b, Op::ThrowUndefinedIfHole { name, value: slot });
        // A non-string const name: no evidence (const_string 563).
        let num = {
            let cid = m.consts.push(Const::number(1.0));
            emit_val(&mut m, b, Op::LoadConst(cid))
        };
        push_inst(
            &mut m,
            b,
            Op::ThrowUndefinedIfHole {
                name: num,
                value: slot,
            },
        );
        // A name not defined by a LoadConst: no evidence (565).
        let other = emit_val(
            &mut m,
            b,
            Op::LoadModuleVar {
                index: 8,
                kind: erek_ir::ModuleVarKind::Local,
            },
        );
        push_inst(
            &mut m,
            b,
            Op::ThrowUndefinedIfHole {
                name: other,
                value: slot,
            },
        );
        let names = module_slot_names(&m);
        assert_eq!(names, BTreeMap::from([(7u32, "myVar".to_string())]));
    }

    // ── defined_value_name: Mov follow (575) + AllocClosure (576) ────

    #[test]
    fn defined_value_name_passthroughs() {
        let mut m = mk_module();
        let f = add_fn(&mut m, "f");
        let b = entry_of(&m, f);
        let f2 = add_fn(&mut m, "#*#myFunc");
        let f3 = add_fn(&mut m, "other");
        // StoreModuleVar through a Mov of the DefineFunc result.
        let df = emit_val(
            &mut m,
            b,
            Op::DefineFunc {
                body: f2,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let mv = emit_val(&mut m, b, Op::Mov { src: df });
        push_inst(
            &mut m,
            b,
            Op::StoreModuleVar {
                index: 3,
                value: mv,
            },
        );
        // StoreModuleVar through an AllocClosure passthrough.
        let df3 = emit_val(
            &mut m,
            b,
            Op::DefineFunc {
                body: f3,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let clo = emit_val(&mut m, b, Op::AllocClosure { func: df3 });
        push_inst(
            &mut m,
            b,
            Op::StoreModuleVar {
                index: 4,
                value: clo,
            },
        );
        let names = module_slot_names(&m);
        // The es2panda-mangled `#*#myFunc` demangles to `myFunc`.
        assert_eq!(
            names,
            BTreeMap::from([(3u32, "myFunc".to_string()), (4u32, "other".to_string())])
        );
    }

    #[test]
    fn name_scopes_cached_index_matches_uncached_and_survives_deep_chain_on_256k_stack() {
        let mut m = mk_module();
        let depth = 3_000usize;
        // Build reverse-numbered functions so parents have HIGHER FuncId than children,
        // exercising out-of-order top-down seed precomputation in `DecompileIndex::build`.
        let fids: Vec<FuncId> = (0..depth)
            .map(|i| add_fn(&mut m, &format!("nest_{i}")))
            .collect();
        let outer_sym = m.sym.intern("capturedOuter");
        let outer_cid = m.consts.intern(Const::String(outer_sym));
        let scope_arr = m.consts.push_array(vec![outer_cid]);

        // Root is `fids[depth - 1]`, defining `fids[depth - 2]` -> ... -> `fids[0]`.
        let root_b = entry_of(&m, fids[depth - 1]);
        let _ = emit_val(
            &mut m,
            root_b,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 1,
                scope_names: scope_arr,
            },
        );
        for k in (1..depth).rev() {
            let b = entry_of(&m, fids[k]);
            let _ = emit_val(
                &mut m,
                b,
                Op::DefineFunc {
                    body: fids[k - 1],
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
            );
            push_inst(&mut m, b, Op::Return { value: None });
        }
        let leaf_b = entry_of(&m, fids[0]);
        let leaf_get_val = emit_val(
            &mut m,
            leaf_b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let ValueDef::Inst(leaf_get) = m.value(leaf_get_val).unwrap().def else {
            unreachable!()
        };
        push_inst(&mut m, leaf_b, Op::Return { value: None });

        // Also add a mutual cycle (`cyc_a <-> cyc_b`) to verify cycle safety.
        let cyc_a = add_fn(&mut m, "cyc_a");
        let cyc_b = add_fn(&mut m, "cyc_b");
        for (src, dst) in [(cyc_a, cyc_b), (cyc_b, cyc_a)] {
            let b = entry_of(&m, src);
            let _ = emit_val(
                &mut m,
                b,
                Op::DefineFunc {
                    body: dst,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
            );
            push_inst(&mut m, b, Op::Return { value: None });
        }

        std::thread::scope(|s| {
            let handle = std::thread::Builder::new()
                .name("names-256k-stack".to_string())
                .stack_size(256 * 1024)
                .spawn_scoped(s, || {
                    let index = DecompileIndex::build(&m);
                    let cached = NameScopes::build_with_index(&m, fids[0], Some(&index));
                    assert_eq!(cached.name_of(leaf_get), Some("capturedOuter"));
                    assert!(!cached.has_fallback_lexenv_name());

                    let uncached = NameScopes::build(&m, fids[0]);
                    assert_eq!(uncached.name_of(leaf_get), Some("capturedOuter"));

                    let _ = NameScopes::build_with_index(&m, cyc_a, Some(&index));
                    let _ = NameScopes::build(&m, cyc_a);
                })
                .expect("spawn 256k scoped thread");
            handle.join().expect("256k thread must not stack-overflow");
        });
    }

    #[test]
    fn patch_lexenv_and_nested_composite_children() {
        use erek_ir::consts::{ObjectEntry, TypedArrayTag};

        let mut m = mk_module();
        let child_a = add_fn(&mut m, "child_a");
        let child_b = add_fn(&mut m, "child_b");
        let parent = add_fn(&mut m, "parent");
        let pb = entry_of(&m, parent);

        // Push `NewLexEnvWithName` before defining children so the children
        // capture `parentNamed` at their definition sites.
        let named_sym = m.sym.intern("parentNamed");
        let named_cid = m.consts.intern(Const::String(named_sym));
        let scope_arr = m.consts.push_array(vec![named_cid]);
        let _ = emit_val(
            &mut m,
            pb,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 1,
                scope_names: scope_arr,
            },
        );

        // `parent` defines `child_a` through `ObjectLiteral -> TypedArrayLiteral -> MethodRef`
        // and `child_b` through `DefineClass` members behind nested `ArrayLiteral`.
        let k_sym = m.sym.intern("slot");
        let ck = m.consts.intern(Const::String(k_sym));
        let ma = m.consts.intern(Const::method_ref(child_a));
        let tarr = m.consts.push(Const::TypedArrayLiteral {
            tag: TypedArrayTag::I32,
            items: vec![ma],
        });
        let obj_a = m.consts.push_object([ObjectEntry::new(ck, tarr)]);
        let _ = emit_val(&mut m, pb, Op::AllocObject { shape: obj_a });

        let mb = m.consts.intern(Const::method_ref(child_b));
        let arr_b = m.consts.push_array(vec![mb]);
        let nested_b = m.consts.push_array(vec![arr_b]);
        let ctor = add_fn(&mut m, "C");
        let _ = emit_val(
            &mut m,
            pb,
            Op::DefineClass(Box::new(erek_ir::DefineClassData {
                ctor,
                heritage: None,
                members: nested_b,
                member_attrs: vec![],
                count: 0,
            })),
        );
        push_inst(&mut m, pb, Op::Return { value: None });

        for child in [child_a, child_b] {
            let cb = entry_of(&m, child);
            let get_plain_val = emit_val(
                &mut m,
                cb,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    kind: erek_ir::LexEnvKind::Plain,
                },
            );
            let ValueDef::Inst(get_plain) = m.value(get_plain_val).unwrap().def else {
                unreachable!()
            };
            let get_patch_val = emit_val(
                &mut m,
                cb,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    kind: erek_ir::LexEnvKind::Patch,
                },
            );
            let ValueDef::Inst(get_patch) = m.value(get_patch_val).unwrap().def else {
                unreachable!()
            };
            push_inst(&mut m, cb, Op::Return { value: None });
            let index = DecompileIndex::build(&m);
            let scopes = NameScopes::build_with_index(&m, child, Some(&index));
            assert_eq!(scopes.name_of(get_plain), Some("parentNamed"));
            assert_eq!(scopes.name_of(get_patch), Some("v999999_0"));
            assert!(scopes.has_fallback_lexenv_name());
        }
    }

    #[test]
    fn scan_shape_buffer_affiliates_requires_method_affiliate_tag() {
        let mut m = mk_module();
        let fn_with_aff = add_fn(&mut m, "withAff");
        let fn_before_trail = add_fn(&mut m, "beforeTrail");
        let fn_before_num_key = add_fn(&mut m, "beforeNumKey");
        let ctor = add_fn(&mut m, "C");
        let main = add_fn(&mut m, "main");
        let mb = entry_of(&m, main);

        for f in [fn_with_aff, fn_before_trail, fn_before_num_key, ctor] {
            let b = entry_of(&m, f);
            push_inst(&mut m, b, Op::Return { value: None });
        }

        // `DefineClass` member buffer: `withAff` carries `MethodAffiliate(2)`,
        // while `beforeTrail` has NO `MethodAffiliate` and is immediately followed
        // by trailing `Const::Int32(2)` (`nonStaticNum`).
        let s_with = m.sym.intern("withAff");
        let s_trail = m.sym.intern("beforeTrail");
        let c_with = m.consts.intern(Const::String(s_with));
        let c_m_with = m.consts.intern(Const::method_ref(fn_with_aff));
        let c_aff_2 = m.consts.intern(Const::MethodAffiliate(2));
        let c_trail = m.consts.intern(Const::String(s_trail));
        let c_m_trail = m.consts.intern(Const::method_ref(fn_before_trail));
        let c_non_static_num = m.consts.intern(Const::Int32(2));
        let cls_members = m.consts.push_array(vec![
            c_with,
            c_m_with,
            c_aff_2,
            c_trail,
            c_m_trail,
            c_non_static_num,
        ]);
        let _ = emit_val(
            &mut m,
            mb,
            Op::DefineClass(Box::new(erek_ir::DefineClassData {
                ctor,
                heritage: None,
                members: cls_members,
                member_attrs: vec![],
                count: 1,
            })),
        );

        // `AllocObject` array buffer: `beforeNumKey` has NO `MethodAffiliate` and is
        // followed by numeric property key `2: "val"`.
        let s_m = m.sym.intern("m");
        let s_val = m.sym.intern("val");
        let c_m_key = m.consts.intern(Const::String(s_m));
        let c_m_ref = m.consts.intern(Const::method_ref(fn_before_num_key));
        let c_key_2 = m.consts.intern(Const::Int32(2));
        let c_val = m.consts.intern(Const::String(s_val));
        let obj_shape = m.consts.push_array(vec![c_m_key, c_m_ref, c_key_2, c_val]);
        let _ = emit_val(&mut m, mb, Op::AllocObject { shape: obj_shape });
        push_inst(&mut m, mb, Op::Return { value: None });

        let index = DecompileIndex::build(&m);
        assert_eq!(index.expected_length_of(ctor), Some(1));
        assert_eq!(index.expected_length_of(fn_with_aff), Some(2));
        assert_eq!(index.expected_length_of(fn_before_trail), None);
        assert_eq!(index.expected_length_of(fn_before_num_key), None);
    }

    #[test]
    fn class_funcs_and_duplicate_hbc_helpers_populate_across_all_index_builders() {
        let mut m = mk_module();
        let c1_sym = m.sym.intern("Lempty;");
        m.classes.push(ClassData::new(c1_sym, c1_sym));
        let c2_sym = m.sym.intern("Lother;");
        m.classes.push(ClassData::new(c2_sym, c2_sym));

        let add_in_class = |m: &mut Module, cid: ClassId, name: &str| -> FuncId {
            let f = add_fn(m, name);
            m.func_mut(f).unwrap().class_id = cid;
            let b = entry_of(m, f);
            push_inst(m, b, Op::Return { value: None });
            f
        };

        let f0_c2 = add_in_class(&mut m, ClassId::new(2), "first_c2");
        let cg0_c0 = add_in_class(&mut m, ClassId::new(0), "__erek_hbc_create_generator");
        let sa0_c2 = add_in_class(&mut m, ClassId::new(2), "__erek_hbc_spawn_async");
        let f_oob = add_in_class(&mut m, ClassId::new(99), "dangling_class_fn");
        let f1_c0 = add_in_class(&mut m, ClassId::new(0), "mid_c0");
        let cg1_c2 = add_in_class(&mut m, ClassId::new(2), "__erek_hbc_create_generator");
        let sa1_c0 = add_in_class(&mut m, ClassId::new(0), "__erek_hbc_spawn_async");
        let _ = f_oob;

        // Intentionally leave every `ClassData::methods` empty so `class_funcs`
        // must derive strictly from `FunctionData::class_id` in ascending `FuncId` order.
        assert!(m.classes.iter().all(|c| c.methods.is_empty()));

        for idx in [
            DecompileIndex::build(&m),
            DecompileIndex::build_split(&m),
            DecompileIndex::build_unified(&m),
        ] {
            assert_eq!(
                idx.class_funcs(ClassId::new(0)),
                &[cg0_c0, f1_c0, sa1_c0],
                "ClassId(0) functions must be in strictly ascending FuncId order"
            );
            assert_eq!(idx.class_funcs(ClassId::new(1)), &[]);
            assert_eq!(
                idx.class_funcs(ClassId::new(2)),
                &[f0_c2, sa0_c2, cg1_c2],
                "ClassId(2) functions must be in strictly ascending FuncId order"
            );
            assert_eq!(idx.class_funcs(ClassId::new(3)), &[]);
            assert_eq!(idx.class_funcs(ClassId::new(99)), &[]);
            assert_eq!(idx.class_funcs(ClassId::new(u32::MAX)), &[]);
            assert_eq!(idx.hbc_create_gen_helpers, BTreeSet::from([cg0_c0, cg1_c2]));
            assert_eq!(
                idx.hbc_spawn_async_helpers,
                BTreeSet::from([sa0_c2, sa1_c0])
            );
            assert!(idx.index_approx_heap_bytes() > 0);
        }

        let empty_idx = DecompileIndex::default();
        assert_eq!(empty_idx.class_funcs(ClassId::new(0)), &[]);
        assert!(empty_idx.hbc_create_gen_helpers.is_empty());
        assert!(empty_idx.hbc_spawn_async_helpers.is_empty());
    }

    #[test]
    fn shared_512_method_object_literal_across_512_parents_uses_linear_bipartite_hub() {
        let mut m = mk_module();
        let count = 512usize;

        let mut parents = Vec::with_capacity(count);
        let mut local_closures = Vec::with_capacity(count);
        let mut ctor_closures = Vec::with_capacity(count);
        for i in 0..count {
            let p = add_fn(&mut m, &format!("parent_{i}"));
            m.classes[0].methods.push(p);
            parents.push(p);
        }
        for i in 0..count {
            let c = add_fn(&mut m, &format!("local_cb_{i}"));
            let cb = entry_of(&m, c);
            push_inst(&mut m, cb, Op::Return { value: None });
            local_closures.push(c);

            let ctor_fn = add_fn(&mut m, &format!("ctor_closure_{i}"));
            let ctb = entry_of(&m, ctor_fn);
            push_inst(&mut m, ctb, Op::Return { value: None });
            ctor_closures.push(ctor_fn);
        }

        let mut methods = Vec::with_capacity(count);
        let mut m0_get_lex = InstId::new(0);
        for j in 0..count {
            let mf = add_fn(&mut m, &format!("method_{j}"));
            let mb = entry_of(&m, mf);
            if j == 0 {
                let gv = emit_val(
                    &mut m,
                    mb,
                    Op::GetLexVar {
                        env: EnvBase::Current,
                        level: 0,
                        slot: 0,
                        kind: erek_ir::LexEnvKind::Plain,
                    },
                );
                let ValueDef::Inst(giid) = m.value(gv).unwrap().def else {
                    unreachable!()
                };
                m0_get_lex = giid;
            }
            let g_sym = m.sym.intern(&format!("g_{j}"));
            let _ = emit_val(
                &mut m,
                mb,
                Op::TryGetGlobal {
                    name: g_sym,
                    default: None,
                },
            );
            let s_ctor_j = m.sym.intern(&format!("Ctor_{j}"));
            let c_ctor_j = m.consts.intern(Const::String(s_ctor_j));
            let m_scope = m.consts.push_array(vec![c_ctor_j]);
            let _ = emit_val(
                &mut m,
                mb,
                Op::NewLexEnvWithName {
                    parent: EnvBase::Current,
                    num_vars: 1,
                    scope_names: m_scope,
                },
            );
            let ctor_v = emit_val(
                &mut m,
                mb,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    kind: erek_ir::LexEnvKind::Plain,
                },
            );
            let _ = emit_val(
                &mut m,
                mb,
                Op::Call {
                    callee: ctor_v,
                    this: None,
                    args: Vec::new(),
                    kind: erek_ir::op::CallKind::New,
                },
            );
            push_inst(&mut m, mb, Op::Return { value: None });
            methods.push(mf);
        }

        let mut obj_entries = Vec::with_capacity(count);
        for (j, &mf) in methods.iter().enumerate() {
            let ksym = m.sym.intern(&format!("m{j}"));
            let kcid = m.consts.intern(Const::String(ksym));
            let mcid = m.consts.intern(Const::method_ref(mf));
            obj_entries.push(erek_ir::ObjectEntry::new(kcid, mcid));
        }
        let shared_obj_cid = m.consts.push_object(obj_entries);

        let s_shared = m.sym.intern("sharedCaptured");
        let c_shared = m.consts.intern(Const::String(s_shared));

        for (i, &p) in parents.iter().enumerate() {
            let pb = entry_of(&m, p);
            let s_ctor_i = m.sym.intern(&format!("Ctor_{i}"));
            let c_ctor_i = m.consts.intern(Const::String(s_ctor_i));
            let scope_pair = m.consts.push_array(vec![c_shared, c_ctor_i]);
            let _ = emit_val(
                &mut m,
                pb,
                Op::NewLexEnvWithName {
                    parent: EnvBase::Current,
                    num_vars: 2,
                    scope_names: scope_pair,
                },
            );
            let def_ctor = emit_val(
                &mut m,
                pb,
                Op::DefineFunc {
                    body: ctor_closures[i],
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
            );
            push_inst(
                &mut m,
                pb,
                Op::PutLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 1,
                    value: def_ctor,
                    kind: erek_ir::LexEnvKind::Plain,
                },
            );
            let _ = emit_val(
                &mut m,
                pb,
                Op::DefineFunc {
                    body: local_closures[i],
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
            );
            let obj = emit_val(
                &mut m,
                pb,
                Op::AllocObject {
                    shape: shared_obj_cid,
                },
            );
            push_inst(&mut m, pb, Op::Return { value: Some(obj) });
        }

        let idx = DecompileIndex::build_unified(&m);
        for &mf in &methods {
            assert_eq!(idx.parent_of(mf), Some(parents[0]));
            assert_eq!(idx.desugar_summary.shape_or_class_refs(mf), count as u32);
            assert!(idx.desugar_summary.is_multi_parent_inline(mf));
            assert!(idx.desugar_summary.is_in_multi_ref_inline_subtree(mf));
            assert_eq!(idx.desugar_summary.inline_consts_of(mf), &[shared_obj_cid]);
        }
        assert_eq!(
            idx.desugar_summary.inline_parents_of_const(shared_obj_cid),
            parents.as_slice()
        );
        // Hash-consed Patricia trie sharing keeps both summary and full index O(N).
        assert!(
            idx.desugar_summary.desugar_summary_approx_heap_bytes() < 512 * 1024,
            "unexpectedly large summary heap: {} bytes",
            idx.desugar_summary.desugar_summary_approx_heap_bytes()
        );
        assert!(
            idx.index_approx_heap_bytes() < 4 * 1024 * 1024,
            "unexpectedly large DecompileIndex heap: {} bytes",
            idx.index_approx_heap_bytes()
        );

        let scopes_indexed = NameScopes::build_with_index(&m, methods[0], Some(&idx));
        let scopes_unindexed = NameScopes::build(&m, methods[0]);
        assert_eq!(scopes_indexed.name_of(m0_get_lex), Some("sharedCaptured"));
        assert_eq!(scopes_unindexed.name_of(m0_get_lex), Some("sharedCaptured"));

        assert!(idx.has_descendant_bare_global(parents[0], "g_511"));
        for &pi in &[0usize, count / 2, count - 1] {
            for j in 0..count {
                assert!(idx.has_descendant_bare_global(parents[pi], &format!("g_{j}")));
                assert!(
                    idx.desugar_summary
                        .is_constructed_lex_name(parents[pi], &format!("Ctor_{j}"))
                );
            }
        }
        assert!(!idx.has_descendant_bare_global(methods[0], "g_0"));
        assert!(!idx.has_descendant_bare_global(methods[count - 1], "g_511"));
        for i in 0..count {
            assert!(
                idx.desugar_summary
                    .constructed_funcs
                    .contains(&ctor_closures[i])
            );
            assert!(
                !idx.desugar_summary
                    .constructed_funcs
                    .contains(&local_closures[i])
            );
        }
    }
}
