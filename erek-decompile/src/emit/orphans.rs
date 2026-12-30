//! Module-top orphan lexical-slot (`G1`) scope ownership analysis.
//!
//! Unnamed `Op::NewLexEnv` frames mint synthetic `v{depth}_{slot}` names. When
//! an enclosing emitted function owns an unpopped root-block `Op::NewLexEnv`
//! at `depth` (`slot < num_vars`) and declares it at function top (via
//! [`super::lex_decls`], root `scope_fold`, or `own_child_only_lex_decls`),
//! the slot is self-contained and must NOT be duplicated as a module-top
//! `/* orphan lexenv slot (G1) */` predeclaration. Genuine cross-function free
//! slots (such as inner loop environments written only from nested closures,
//! `LexEnvKind::Patch` `v999999_*` slots, or meet-truncated chains) remain
//! conservatively predeclared at module top.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use erek_ir::ValueDef;
use erek_ir::cfg::normal_succs;
use erek_ir::function::FunctionData;
use erek_ir::id::{BlockId, FuncId};
use erek_ir::module::Module;
use erek_ir::op::{EnvBase, Op};
use rayon::prelude::*;

use super::{
    ORPHAN_SCAN_BATCH, PreparedFunc, func_may_have_orphan_lexenv, index_has_fallback_module_slot,
    is_fallback_lexenv_name, stmt_exprs,
};
use crate::expr::Expr;
use crate::folds::{leaf_exprs, push_expr_children_rev};
use crate::legalize::{sanitize, sanitize_cow};
use crate::names::DecompileIndex;
use crate::recover::{RecoveredFunc, Stmt, recover_func_with_index};
use crate::structure::{Leaf, SNode};

pub(crate) fn parse_fallback_lexenv(name: &str) -> Option<(usize, usize)> {
    if !is_fallback_lexenv_name(name) {
        return None;
    }
    let (d_str, s_str) = name[1..].split_once('_')?;
    let d = d_str.parse::<usize>().ok()?;
    let s = s_str.parse::<usize>().ok()?;
    Some((d, s))
}

/// Precomputed per-function root `Op::NewLexEnv` ownership table across `module`.
#[derive(Clone)]
pub(crate) struct OrphanScopeTable {
    owned_entry_frames: Vec<Option<(usize, u16)>>,
    consumed: std::sync::Arc<BTreeSet<FuncId>>,
    consumed_shared: bool,
    split_record_entries: BTreeSet<FuncId>,
    is_split: bool,
}

impl OrphanScopeTable {
    pub(crate) fn build(
        module: &Module,
        index: &DecompileIndex,
        consumed: &BTreeSet<FuncId>,
        unwrapped_inits: &BTreeSet<FuncId>,
    ) -> Self {
        Self::build_inner(
            module,
            index,
            std::sync::Arc::new(consumed.clone()),
            false,
            unwrapped_inits,
        )
    }

    pub(crate) fn build_with_shared_consumed(
        module: &Module,
        index: &DecompileIndex,
        consumed: std::sync::Arc<BTreeSet<FuncId>>,
        unwrapped_inits: &BTreeSet<FuncId>,
    ) -> Self {
        Self::build_inner(module, index, consumed, true, unwrapped_inits)
    }

    fn build_inner(
        module: &Module,
        index: &DecompileIndex,
        consumed: std::sync::Arc<BTreeSet<FuncId>>,
        consumed_shared: bool,
        unwrapped_inits: &BTreeSet<FuncId>,
    ) -> Self {
        let n = module.functions.len();
        let mut owned_entry_frames = vec![None; n];
        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if unwrapped_inits.contains(&fid) {
                continue;
            }
            if let Some(num_vars) = unpopped_root_entry_lexenv(module, fd) {
                let seed_len = index.seed_of(fid).len();
                owned_entry_frames[fi] = Some((seed_len, num_vars));
            }
        }
        Self {
            owned_entry_frames,
            consumed,
            consumed_shared,
            split_record_entries: index.split_record_entries.clone().unwrap_or_default(),
            is_split: !index.is_single_file_build,
        }
    }

    pub(crate) fn orphan_scope_approx_heap_bytes(&self) -> u64 {
        use super::prepared::{arc_box_heap_bytes, btreeset_heap_bytes, vec_plain_heap_bytes};

        let consumed_bytes = if self.consumed_shared {
            0
        } else {
            arc_box_heap_bytes::<BTreeSet<FuncId>>()
                .saturating_add(btreeset_heap_bytes(&self.consumed, |_| 0))
        };
        vec_plain_heap_bytes(&self.owned_entry_frames)
            .saturating_add(consumed_bytes)
            .saturating_add(btreeset_heap_bytes(&self.split_record_entries, |_| 0))
    }

    pub(crate) fn top_emitted_ancestor(
        &self,
        module: &Module,
        index: &DecompileIndex,
        start: FuncId,
    ) -> FuncId {
        let mut cur = start;
        let mut visited: HashSet<FuncId> = HashSet::new();
        while visited.insert(cur) {
            if !self.consumed.contains(&cur)
                || (self.is_split && self.split_record_entries.contains(&cur))
            {
                break;
            }
            let Some(parent) = index.parent_of(cur) else {
                break;
            };
            if self.is_split
                && module.func(cur).map(|f| f.class_id) != module.func(parent).map(|f| f.class_id)
            {
                break;
            }
            cur = parent;
        }
        cur
    }

    #[inline]
    pub(crate) fn has_owned_entry_frame(&self, fid: FuncId) -> bool {
        self.owned_entry_frames
            .get(fid.index())
            .copied()
            .flatten()
            .is_some()
    }

    pub(crate) fn is_provably_declared_in_scope(
        &self,
        module: &Module,
        index: &DecompileIndex,
        fid: FuncId,
        clean_name: &str,
        has_own_store_in_fid: bool,
        in_fid_params: bool,
    ) -> bool {
        if in_fid_params {
            return true;
        }
        let Some((d, s)) = parse_fallback_lexenv(clean_name) else {
            return false;
        };
        let mut cur = fid;
        let mut is_self = true;
        let mut visited: HashSet<FuncId> = HashSet::new();
        while visited.insert(cur) {
            if let Some((seed_len, num_vars)) =
                self.owned_entry_frames.get(cur.index()).copied().flatten()
                && d == seed_len
                && s < num_vars as usize
                && (!is_self || has_own_store_in_fid)
            {
                return true;
            }
            if !self.consumed.contains(&cur)
                || (self.is_split && self.split_record_entries.contains(&cur))
            {
                break;
            }
            let Some(parent) = index.parent_of(cur) else {
                break;
            };
            if self.is_split
                && module.func(cur).map(|f| f.class_id) != module.func(parent).map(|f| f.class_id)
            {
                break;
            }
            cur = parent;
            is_self = false;
        }
        false
    }

    pub(crate) fn orphans_in_recovered_func(
        &self,
        module: &Module,
        index: &DecompileIndex,
        rf: &RecoveredFunc,
    ) -> BTreeSet<String> {
        let mut referenced = BTreeSet::new();
        let mut own_stored = HashSet::new();
        let mut estack: Vec<&Expr> = Vec::new();
        for b in &rf.blocks {
            for st in &b.stmts {
                if let Stmt::LexStore { own, name, .. } = st {
                    let clean = sanitize_cow(name);
                    if is_fallback_lexenv_name(&clean) {
                        let owned = clean.into_owned();
                        if *own {
                            own_stored.insert(owned.clone());
                        }
                        referenced.insert(owned);
                    }
                }
                for e in stmt_exprs(st) {
                    collect_expr_fallback_idents(e, &mut estack, &mut referenced);
                }
            }
        }
        if referenced.is_empty() {
            return referenced;
        }
        let param_set: HashSet<String> = rf.params.iter().map(|p| sanitize(p)).collect();
        referenced
            .into_iter()
            .filter(|clean| {
                !self.is_provably_declared_in_scope(
                    module,
                    index,
                    rf.func,
                    clean,
                    own_stored.contains(clean),
                    param_set.contains(clean),
                )
            })
            .collect()
    }

    pub(crate) fn orphans_in_prepared_func(
        &self,
        module: &Module,
        index: &DecompileIndex,
        prep: &PreparedFunc,
        root_init_decls: &HashSet<String>,
    ) -> BTreeSet<String> {
        let mut referenced = BTreeSet::new();
        let mut own_stored = HashSet::new();
        collect_nodes_fallback_refs(&prep.body, &mut referenced, &mut own_stored);
        if referenced.is_empty() {
            return referenced;
        }
        let param_set: HashSet<String> = prep.rf.params.iter().map(|p| sanitize(p)).collect();
        referenced
            .into_iter()
            .filter(|clean| {
                !root_init_decls.contains(clean)
                    && !self.is_provably_declared_in_scope(
                        module,
                        index,
                        prep.rf.func,
                        clean,
                        own_stored.contains(clean),
                        param_set.contains(clean),
                    )
            })
            .collect()
    }
}

fn collect_expr_fallback_idents<'a>(
    root: &'a Expr,
    stack: &mut Vec<&'a Expr>,
    out: &mut BTreeSet<String>,
) {
    stack.clear();
    stack.push(root);
    while let Some(e) = stack.pop() {
        if let Expr::Ident(name) = e {
            let clean = sanitize_cow(name);
            if is_fallback_lexenv_name(&clean) && !out.contains(clean.as_ref()) {
                out.insert(clean.into_owned());
            }
        }
        push_expr_children_rev(e, stack);
    }
}

fn collect_nodes_fallback_refs(
    nodes: &[SNode],
    referenced: &mut BTreeSet<String>,
    own_stored: &mut HashSet<String>,
) {
    let mut estack: Vec<&Expr> = Vec::new();
    let mut nstack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = nstack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        match l {
                            Leaf::Decl { name, value, .. } => {
                                let clean = sanitize_cow(name);
                                if is_fallback_lexenv_name(&clean) {
                                    let owned = clean.into_owned();
                                    own_stored.insert(owned.clone());
                                    referenced.insert(owned);
                                }
                                if let Some(v) = value {
                                    collect_expr_fallback_idents(v, &mut estack, referenced);
                                }
                            }
                            Leaf::ObjDestructure { obj, keys, .. } => {
                                for (_, target) in keys {
                                    let clean = sanitize_cow(target);
                                    if is_fallback_lexenv_name(&clean) {
                                        let owned = clean.into_owned();
                                        own_stored.insert(owned.clone());
                                        referenced.insert(owned);
                                    }
                                }
                                collect_expr_fallback_idents(obj, &mut estack, referenced);
                            }
                            Leaf::Assign { target, value } => {
                                let clean = sanitize_cow(target);
                                if is_fallback_lexenv_name(&clean)
                                    && !referenced.contains(clean.as_ref())
                                {
                                    referenced.insert(clean.into_owned());
                                }
                                collect_expr_fallback_idents(value, &mut estack, referenced);
                            }
                            Leaf::Raw(Stmt::LexStore {
                                own, name, value, ..
                            }) => {
                                let clean = sanitize_cow(name);
                                if is_fallback_lexenv_name(&clean) {
                                    let owned = clean.into_owned();
                                    if *own {
                                        own_stored.insert(owned.clone());
                                    }
                                    referenced.insert(owned);
                                }
                                collect_expr_fallback_idents(value, &mut estack, referenced);
                            }
                            _ => {
                                for e in leaf_exprs(l) {
                                    collect_expr_fallback_idents(e, &mut estack, referenced);
                                }
                            }
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    collect_expr_fallback_idents(cond, &mut estack, referenced);
                    nstack.push(otherwise);
                    nstack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        collect_expr_fallback_idents(c, &mut estack, referenced);
                    }
                    nstack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    collect_expr_fallback_idents(cond, &mut estack, referenced);
                    nstack.push(body);
                }
                SNode::ForOf { iter, body, .. } => {
                    collect_expr_fallback_idents(iter, &mut estack, referenced);
                    nstack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    collect_expr_fallback_idents(obj, &mut estack, referenced);
                    nstack.push(body);
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => nstack.push(b),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(fin) = finally {
                        nstack.push(fin);
                    }
                    for c in catches {
                        nstack.push(&c.body);
                    }
                    nstack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    collect_expr_fallback_idents(disc, &mut estack, referenced);
                    for c in cases {
                        for t in &c.tests {
                            collect_expr_fallback_idents(t, &mut estack, referenced);
                        }
                        nstack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
}

pub(crate) fn collect_root_init_decls(prep: &PreparedFunc) -> HashSet<String> {
    let mut out = HashSet::new();
    for node in &prep.body {
        if let SNode::Stmts(leaves) = node {
            for l in leaves {
                match l {
                    Leaf::Decl { name, .. } => {
                        let clean = sanitize_cow(name);
                        if is_fallback_lexenv_name(&clean) {
                            out.insert(clean.into_owned());
                        }
                    }
                    Leaf::ObjDestructure { keys, .. } => {
                        for (_, target) in keys {
                            let clean = sanitize_cow(target);
                            if is_fallback_lexenv_name(&clean) {
                                out.insert(clean.into_owned());
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    out
}

fn unpopped_root_entry_lexenv(module: &Module, fd: &FunctionData) -> Option<u16> {
    let &entry_bid = fd.blocks.first()?;
    let entry_block = module.block(entry_bid)?;
    if !entry_block.preds.is_empty()
        || fd
            .try_regions
            .iter()
            .any(|tr| tr.protected.contains(&entry_bid))
    {
        return None;
    }

    let mut found: Option<(erek_ir::InstId, u16, bool)> = None;
    for &iid in &entry_block.insts {
        let Some(inst) = module.inst(iid) else {
            continue;
        };
        match &inst.op {
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars,
                ..
            } => {
                if *num_vars > 0 {
                    found = Some((iid, *num_vars, true));
                }
                break;
            }
            Op::NewLexEnv {
                parent: EnvBase::Value(ev),
                num_vars,
                ..
            } => {
                let is_entry_env = module.value(*ev).is_some_and(|vd| match vd.def {
                    ValueDef::Inst(eiid) => module.inst(eiid).is_some_and(|eins| {
                        matches!(
                            eins.op,
                            Op::GetEnv {
                                env: EnvBase::Current,
                                level: 0
                            }
                        )
                    }),
                    _ => false,
                });
                if is_entry_env && *num_vars > 0 {
                    found = Some((iid, *num_vars, false));
                    break;
                }
            }
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                ..
            }
            | Op::PopLexEnv => {
                return None;
            }
            _ => {}
        }
    }

    let (entry_iid, num_vars, uses_current_stack) = found?;
    if !uses_current_stack {
        return Some(num_vars);
    }

    // Fast path: zero `PopLexEnv` anywhere in `fd`.
    let any_pop = fd.blocks.iter().any(|&bid| {
        module.block(bid).is_some_and(|bl| {
            bl.insts.iter().any(|&iid| {
                module
                    .inst(iid)
                    .is_some_and(|ins| matches!(ins.op, Op::PopLexEnv))
            })
        })
    });
    if !any_pop {
        return Some(num_vars);
    }

    // General path: verify `EnvBase::Current` depth never drops back to `0` after `entry_iid`.
    let mut min_in_depth: HashMap<BlockId, usize> = HashMap::with_capacity(fd.blocks.len());
    min_in_depth.insert(entry_bid, 0);
    let mut work: Vec<BlockId> = vec![entry_bid];

    while let Some(bid) = work.pop() {
        let Some(&start_d) = min_in_depth.get(&bid) else {
            continue;
        };
        let Some(bl) = module.block(bid) else {
            continue;
        };
        let mut d = start_d;
        let mut past_entry = bid != entry_bid;
        for &iid in &bl.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            if iid == entry_iid {
                d += 1;
                past_entry = true;
            } else {
                match &inst.op {
                    Op::NewLexEnv {
                        parent: EnvBase::Current,
                        ..
                    }
                    | Op::NewLexEnvWithName {
                        parent: EnvBase::Current,
                        ..
                    } => {
                        d += 1;
                    }
                    Op::PopLexEnv => {
                        if past_entry && d <= 1 {
                            return None;
                        }
                        d = d.saturating_sub(1);
                    }
                    _ => {}
                }
            }
            if past_entry && d == 0 {
                return None;
            }
        }

        if let Some(&last_iid) = bl.insts.last()
            && let Some(last_inst) = module.inst(last_iid)
        {
            for &succ in &normal_succs(&last_inst.op) {
                if min_in_depth.get(&succ).is_none_or(|&prev| d < prev) {
                    min_in_depth.insert(succ, d);
                    work.push(succ);
                }
            }
        }
        for tr in &fd.try_regions {
            if tr.protected.contains(&bid) {
                for c in &tr.catches {
                    if min_in_depth.get(&c.handler).is_none_or(|&prev| d < prev) {
                        min_in_depth.insert(c.handler, d);
                        work.push(c.handler);
                    }
                }
            }
        }
    }

    Some(num_vars)
}

pub(crate) fn collect_orphans_in_prepared_batch_with_roots(
    module: &Module,
    index: &DecompileIndex,
    scope_table: &OrphanScopeTable,
    unwrapped_inits: &BTreeSet<FuncId>,
    precomputed_init_roots: &HashMap<FuncId, HashSet<String>>,
    prepared_batch: &BTreeMap<FuncId, PreparedFunc>,
    out: &mut BTreeSet<String>,
) {
    if prepared_batch.is_empty() {
        return;
    }
    let mut init_root_decls: HashMap<FuncId, HashSet<String>> = HashMap::new();
    if !unwrapped_inits.is_empty() {
        for (&fid, prep) in prepared_batch {
            if !precomputed_init_roots.contains_key(&fid) && unwrapped_inits.contains(&fid) {
                init_root_decls.insert(fid, collect_root_init_decls(prep));
            }
        }
    }
    let empty_decls = HashSet::new();
    for (&fid, prep) in prepared_batch {
        let root = scope_table.top_emitted_ancestor(module, index, fid);
        let root_decls = init_root_decls
            .get(&root)
            .or_else(|| precomputed_init_roots.get(&root))
            .unwrap_or(&empty_decls);
        out.extend(scope_table.orphans_in_prepared_func(module, index, prep, root_decls));
    }
}

pub(crate) fn collect_remaining_module_orphans(
    module: &Module,
    index: &DecompileIndex,
    scope_table: &OrphanScopeTable,
    visited_in_init_tree: &[bool],
    out: &mut BTreeSet<String>,
) {
    let has_fallback_slot = index_has_fallback_module_slot(index);
    let candidates: Vec<FuncId> = (0..module.functions.len())
        .into_par_iter()
        .map(|i| FuncId::new(i as u32))
        .filter(|&fid| {
            !visited_in_init_tree
                .get(fid.index())
                .copied()
                .unwrap_or(false)
                && func_may_have_orphan_lexenv(module, fid, index, has_fallback_slot)
        })
        .collect();

    for chunk in candidates.chunks(ORPHAN_SCAN_BATCH) {
        let sets: Vec<BTreeSet<String>> = chunk
            .par_iter()
            .map(|&fid| {
                let rf = recover_func_with_index(module, fid, index);
                scope_table.orphans_in_recovered_func(module, index, &rf)
            })
            .collect();
        for s in sets {
            out.extend(s);
        }
    }
}

#[inline]
fn sym_fallback_lexenv(module: &Module, sym: erek_ir::Sym) -> Option<String> {
    if let Some(s) = module.sym.as_str(sym) {
        if !s.as_bytes().starts_with(b"v") {
            return None;
        }
        let clean = sanitize_cow(s);
        return is_fallback_lexenv_name(&clean).then(|| clean.into_owned());
    }
    let raw = crate::consts::sym_str(module, sym);
    if !raw.as_bytes().starts_with(b"v") {
        return None;
    }
    let clean = sanitize_cow(&raw);
    is_fallback_lexenv_name(&clean).then(|| clean.into_owned())
}

/// Exact sound Pass-1 Stage-1B prefilter: returns `false` **only** when
/// [`OrphanScopeTable::orphans_in_prepared_func`] on `fid` (with `root_decls`)
/// is guaranteed to be empty (`∅`).
pub(crate) fn func_can_yield_unowned_orphan(
    module: &Module,
    fid: FuncId,
    index: &DecompileIndex,
    overlay: Option<&erek_ir::SymbolOverlay>,
    scope_table: &OrphanScopeTable,
    root_decls: &HashSet<String>,
    has_fallback_slot: bool,
) -> bool {
    let Some(fd) = module.func(fid) else {
        return false;
    };
    if module.func_dialect(fd) == erek_ir::Dialect::StaticArkTS {
        return true;
    }
    let is_covered_base = |clean: &str| -> bool {
        root_decls.contains(clean)
            || scope_table.is_provably_declared_in_scope(module, index, fid, clean, false, false)
    };

    if let Some(dbg) = &fd.debug {
        for &psym in &dbg.param_names {
            if let Some(clean) = sym_fallback_lexenv(module, psym)
                && !is_covered_base(&clean)
            {
                return true;
            }
        }
        for ln in &dbg.local_names {
            if let Some(clean) = sym_fallback_lexenv(module, ln.name)
                && !is_covered_base(&clean)
            {
                return true;
            }
        }
    }

    let mut has_lex_or_priv = false;
    let mut has_gen_create_ops = false;
    for &bid in &fd.blocks {
        let Some(block) = module.block(bid) else {
            continue;
        };
        for &iid in &block.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::TryGetGlobal { name, .. }
                | Op::StoreGlobal { name, .. }
                | Op::TryStoreGlobal { name, .. }
                | Op::StoreGlobalRecord { name, .. } => {
                    if let Some(clean) = sym_fallback_lexenv(module, *name)
                        && !is_covered_base(&clean)
                    {
                        return true;
                    }
                }
                Op::LoadProp { name, .. } => {
                    if let Some(raw) =
                        crate::names::resolve_prop_sym_lossless(module, overlay, fd.class_id, *name)
                    {
                        if raw.as_bytes().starts_with(b"v") {
                            let clean = sanitize_cow(raw);
                            if is_fallback_lexenv_name(&clean) && !is_covered_base(&clean) {
                                return true;
                            }
                        }
                    } else if let Some(clean) = sym_fallback_lexenv(module, *name)
                        && !is_covered_base(&clean)
                    {
                        return true;
                    }
                }
                Op::LoadModuleVar {
                    index: sidx,
                    kind: erek_ir::ModuleVarKind::SendableClass,
                } => {
                    if let Some(cname) = index.sendable_class_at(fid, *sidx) {
                        if is_fallback_lexenv_name(cname) && !is_covered_base(cname) {
                            return true;
                        }
                    } else if has_fallback_slot {
                        return true;
                    }
                }
                Op::LoadModuleVar { .. }
                | Op::StoreModuleVar { .. }
                | Op::GetModuleNamespace { .. } => {
                    if has_fallback_slot {
                        return true;
                    }
                }
                Op::GetLexVar { .. }
                | Op::PutLexVar { .. }
                | Op::LoadPrivate { .. }
                | Op::StorePrivate { .. }
                | Op::DefinePrivate { .. }
                | Op::TestPrivate { .. }
                | Op::CreatePrivateNames { .. } => {
                    has_lex_or_priv = true;
                }
                Op::CreateGenerator { .. } | Op::CreateAsyncGenerator { .. } => {
                    has_gen_create_ops = true;
                }
                _ => {}
            }
        }
    }

    if !has_lex_or_priv {
        return false;
    }

    let scopes = crate::names::NameScopes::build_with_index(module, fid, Some(index));
    let mut entry_own_stored: HashSet<String> = HashSet::new();
    if scope_table.has_owned_entry_frame(fid)
        && !has_gen_create_ops
        && let Some(&entry_bid) = fd.blocks.first()
        && let Some(entry_block) = module.block(entry_bid)
    {
        for &iid in &entry_block.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::SuspendGenerator { .. }
                | Op::ResumeGenerator { .. }
                | Op::CreateGenerator { .. }
                | Op::CreateAsyncGenerator { .. }
                | Op::Throw { .. }
                | Op::ThrowConstAssignment { .. }
                | Op::ThrowNotExists
                | Op::ThrowPatternNonCoercible
                | Op::Return { .. }
                | Op::Unreachable => break,
                Op::PutLexVar { value, .. } if scopes.is_own_lex(iid) => {
                    if let Some(raw) = scopes.name_of(iid)
                        && raw.as_bytes().starts_with(b"v")
                    {
                        let val_is_alloc_obj = matches!(
                            module
                                .value(crate::recover::chase_mov(module, *value))
                                .map(|v| v.def),
                            Some(ValueDef::Inst(viid))
                                if module
                                    .inst(viid)
                                    .is_some_and(|vi| matches!(vi.op, Op::AllocObject { .. }))
                        );
                        if !val_is_alloc_obj {
                            let clean = sanitize_cow(raw);
                            if is_fallback_lexenv_name(&clean) {
                                entry_own_stored.insert(clean.into_owned());
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let is_covered_lex = |clean: &str| -> bool {
        root_decls.contains(clean)
            || scope_table.is_provably_declared_in_scope(
                module,
                index,
                fid,
                clean,
                entry_own_stored.contains(clean),
                false,
            )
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
                Op::GetLexVar { .. } | Op::PutLexVar { .. } => {
                    let Some(raw) = scopes.name_of(iid) else {
                        return true;
                    };
                    if raw.as_bytes().starts_with(b"v") {
                        let clean = sanitize_cow(raw);
                        if is_fallback_lexenv_name(&clean) && !is_covered_lex(&clean) {
                            return true;
                        }
                    }
                }
                Op::LoadPrivate { .. }
                | Op::StorePrivate { .. }
                | Op::DefinePrivate { .. }
                | Op::TestPrivate { .. } => {
                    if let Some(raw) = scopes.name_of(iid)
                        && raw.as_bytes().starts_with(b"v")
                    {
                        let clean = sanitize_cow(raw);
                        if is_fallback_lexenv_name(&clean) && !is_covered_lex(&clean) {
                            return true;
                        }
                    }
                }
                Op::CreatePrivateNames { count, names } => {
                    if let Some(erek_ir::ConstView::ArrayLiteral(elems)) = module.consts.get(*names)
                    {
                        let mut cur_slot = *count;
                        for &ecid in elems {
                            if let Some(erek_ir::ConstView::MethodRef { kind, .. }) =
                                module.consts.get(ecid)
                            {
                                let slot = cur_slot;
                                cur_slot = cur_slot.saturating_add(1);
                                if matches!(
                                    kind,
                                    erek_ir::consts::LitMethodKind::Method
                                        | erek_ir::consts::LitMethodKind::GeneratorMethod
                                        | erek_ir::consts::LitMethodKind::AsyncGeneratorMethod
                                ) {
                                    let Some((var_name, _, _)) =
                                        scopes.create_private_slot(iid, slot)
                                    else {
                                        return true;
                                    };
                                    if var_name.as_bytes().starts_with(b"v") {
                                        let clean = sanitize_cow(var_name);
                                        if is_fallback_lexenv_name(&clean)
                                            && !is_covered_lex(&clean)
                                        {
                                            return true;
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

    false
}
