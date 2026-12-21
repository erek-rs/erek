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
use crate::folds::{expr_children, leaf_exprs};
use crate::legalize::sanitize;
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
        for b in &rf.blocks {
            for st in &b.stmts {
                if let Stmt::LexStore { own, name, .. } = st {
                    let clean = sanitize(name);
                    if is_fallback_lexenv_name(&clean) {
                        referenced.insert(clean.clone());
                        if *own {
                            own_stored.insert(clean);
                        }
                    }
                }
                for e in stmt_exprs(st) {
                    collect_expr_fallback_idents(e, &mut referenced);
                }
            }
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

fn collect_expr_fallback_idents(root: &Expr, out: &mut BTreeSet<String>) {
    let mut stack: Vec<&Expr> = vec![root];
    while let Some(e) = stack.pop() {
        if let Expr::Ident(name) = e {
            let clean = sanitize(name);
            if is_fallback_lexenv_name(&clean) {
                out.insert(clean);
            }
        }
        for c in expr_children(e).into_iter().rev() {
            stack.push(c);
        }
    }
}

fn collect_nodes_fallback_refs(
    nodes: &[SNode],
    referenced: &mut BTreeSet<String>,
    own_stored: &mut HashSet<String>,
) {
    let mut nstack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = nstack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        match l {
                            Leaf::Decl { name, value, .. } => {
                                let clean = sanitize(name);
                                if is_fallback_lexenv_name(&clean) {
                                    referenced.insert(clean.clone());
                                    own_stored.insert(clean);
                                }
                                if let Some(v) = value {
                                    collect_expr_fallback_idents(v, referenced);
                                }
                            }
                            Leaf::ObjDestructure { obj, keys, .. } => {
                                for (_, target) in keys {
                                    let clean = sanitize(target);
                                    if is_fallback_lexenv_name(&clean) {
                                        referenced.insert(clean.clone());
                                        own_stored.insert(clean);
                                    }
                                }
                                collect_expr_fallback_idents(obj, referenced);
                            }
                            Leaf::Assign { target, value } => {
                                let clean = sanitize(target);
                                if is_fallback_lexenv_name(&clean) {
                                    referenced.insert(clean);
                                }
                                collect_expr_fallback_idents(value, referenced);
                            }
                            Leaf::Raw(Stmt::LexStore {
                                own, name, value, ..
                            }) => {
                                let clean = sanitize(name);
                                if is_fallback_lexenv_name(&clean) {
                                    referenced.insert(clean.clone());
                                    if *own {
                                        own_stored.insert(clean);
                                    }
                                }
                                collect_expr_fallback_idents(value, referenced);
                            }
                            _ => {
                                for e in leaf_exprs(l) {
                                    collect_expr_fallback_idents(e, referenced);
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
                    collect_expr_fallback_idents(cond, referenced);
                    nstack.push(otherwise);
                    nstack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        collect_expr_fallback_idents(c, referenced);
                    }
                    nstack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    collect_expr_fallback_idents(cond, referenced);
                    nstack.push(body);
                }
                SNode::ForOf { iter, body, .. } => {
                    collect_expr_fallback_idents(iter, referenced);
                    nstack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    collect_expr_fallback_idents(obj, referenced);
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
                    collect_expr_fallback_idents(disc, referenced);
                    for c in cases {
                        for t in &c.tests {
                            collect_expr_fallback_idents(t, referenced);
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
                        let clean = sanitize(name);
                        if is_fallback_lexenv_name(&clean) {
                            out.insert(clean);
                        }
                    }
                    Leaf::ObjDestructure { keys, .. } => {
                        for (_, target) in keys {
                            let clean = sanitize(target);
                            if is_fallback_lexenv_name(&clean) {
                                out.insert(clean);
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

pub(crate) fn collect_module_orphans_with_inits(
    module: &Module,
    index: &DecompileIndex,
    consumed: &BTreeSet<FuncId>,
    unwrapped_inits: &BTreeSet<FuncId>,
    prepared_inits: &BTreeMap<FuncId, PreparedFunc>,
) -> BTreeSet<String> {
    let scope_table = OrphanScopeTable::build(module, index, consumed, unwrapped_inits);
    let mut orphan_names = BTreeSet::new();

    if !prepared_inits.is_empty() {
        let mut init_root_decls: HashMap<FuncId, HashSet<String>> = HashMap::new();
        for &init_fid in unwrapped_inits {
            if let Some(prep) = prepared_inits.get(&init_fid) {
                init_root_decls.insert(init_fid, collect_root_init_decls(prep));
            }
        }
        let empty_decls = HashSet::new();
        for (&fid, prep) in prepared_inits {
            let root = scope_table.top_emitted_ancestor(module, index, fid);
            let root_decls = init_root_decls.get(&root).unwrap_or(&empty_decls);
            orphan_names
                .extend(scope_table.orphans_in_prepared_func(module, index, prep, root_decls));
        }
    }

    let has_fallback_slot = index_has_fallback_module_slot(index);
    let candidates: Vec<FuncId> = (0..module.functions.len())
        .into_par_iter()
        .map(|i| FuncId::new(i as u32))
        .filter(|&fid| {
            !prepared_inits.contains_key(&fid)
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
            orphan_names.extend(s);
        }
    }
    orphan_names
}
