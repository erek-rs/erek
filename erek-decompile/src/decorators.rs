//! Framework-neutral TypeScript `@Decorator` recovery (`Issue #35` Wave 2B).
//!
//! Recognizes both `es2abc` inline class/field/method/accessor decorator
//! lowering sequences and `tslib` `__decorate([...], ...)` helper calls across
//! Stage-B structured [`SNode`] trees, producing deterministic
//! [`ClassDecoratorPlan`] metadata for Stage-C `--ts` emission and downstream
//! [`crate::DecompileExtension`] consumers.
//!
//! Every AST and statement-run traversal uses explicit heap workstacks (`Vec`)
//! — zero call-stack recursion.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use erek_ir::module::{FunctionKind, Module};
use erek_ir::op::{CallKind, UnOp};

use crate::consts::lit_of;
use crate::expr::{ArrayElem, Expr, Lit, LogicalOp};
use crate::folds::{leaf_exprs, push_expr_children};
use crate::legalize::{is_ident_name, is_legal_ident, sanitize, sanitize_cow};
use crate::recover::Stmt;
use crate::structure::{Leaf, SNode};

/// Target of a recovered TypeScript member decorator.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DecoratedMemberKey {
    /// `true` when applied to the constructor (`Cls`), `false` when applied to `Cls.prototype`.
    pub is_static: bool,
    /// Property, method, or accessor name.
    pub name: String,
}

/// Recovered TypeScript decorators for one class binding.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClassDecorators {
    /// Class-level `@dec` expressions in source application order.
    pub class_decorators: Vec<Expr>,
    /// Field / property `@dec` expressions (applied without property descriptor).
    pub field_decorators: BTreeMap<DecoratedMemberKey, Vec<Expr>>,
    /// Method / accessor `@dec` expressions (applied with `getOwnPropertyDescriptor` / `null` descriptor).
    pub method_decorators: BTreeMap<DecoratedMemberKey, Vec<Expr>>,
}

impl ClassDecorators {
    /// Whether no class, field, or method decorators were recovered.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.class_decorators.is_empty()
            && self.field_decorators.is_empty()
            && self.method_decorators.is_empty()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DecoratorTargetKind {
    Class,
    Field(DecoratedMemberKey),
    Method(DecoratedMemberKey),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DecoratorEntry {
    pub(crate) cls_name: String,
    pub(crate) target: DecoratorTargetKind,
    pub(crate) decorators: Vec<Expr>,
    pub(crate) consumed_leaves: Vec<(Vec<usize>, usize)>,
    pub(crate) consumed_nodes: Vec<(Vec<usize>, usize)>,
    pub(crate) decorate_helper: Option<String>,
}

/// Recovered TypeScript decorator plan across a function or module body,
/// pairing per-class [`ClassDecorators`] with the exact consumed statement
/// coordinates so emission can elide the lowered decorator plumbing cleanly.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClassDecoratorPlan {
    /// Per-class recovered decorators keyed by legalized class binding name.
    pub classes: BTreeMap<String, ClassDecorators>,
    /// Dead local helper bindings (such as `__decorate`) whose every reference
    /// in the inspected tree was consumed by recovered decorator calls.
    pub dead_helpers: BTreeSet<String>,
    /// Consumed leaf indices keyed by deterministic `SNode` container path.
    consumed_leaves: BTreeMap<Vec<usize>, BTreeSet<usize>>,
    /// Consumed `SNode` indices (such as `if (r) Object.defineProperty(...)`)
    /// keyed by parent `Vec<SNode>` container path.
    consumed_nodes: BTreeMap<Vec<usize>, BTreeSet<usize>>,
    /// Ordered provenance entries for selective claiming prior to stripping.
    entries: Vec<DecoratorEntry>,
}

impl ClassDecoratorPlan {
    /// Whether zero decorators were recovered across the inspected tree.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.classes.is_empty()
    }

    /// Look up recovered decorators for `class_name`.
    #[inline]
    #[must_use]
    pub fn get(&self, class_name: &str) -> Option<&ClassDecorators> {
        self.classes.get(class_name)
    }

    /// Whether the root-level `SNode` at `root_node_idx` was consumed as a
    /// standalone decorator control node (e.g. `if (r) Object.defineProperty(...)`).
    #[inline]
    #[must_use]
    pub fn is_consumed_root_node(&self, root_node_idx: usize) -> bool {
        self.is_consumed_node_at(&[], root_node_idx)
    }

    /// Whether `leaf_idx` inside the root-level `SNode::Stmts` at
    /// `root_node_idx` was consumed as decorator plumbing.
    #[inline]
    #[must_use]
    pub fn is_consumed_root_leaf(&self, root_node_idx: usize, leaf_idx: usize) -> bool {
        self.is_consumed_leaf_at(&[root_node_idx], leaf_idx)
    }

    /// Whether the `SNode` at `node_idx` inside the `Vec<SNode>` container
    /// addressed by `parent_path` (`&[]` for root `nodes`, `&[i]` for a
    /// root-level `Block`/`Labeled` body, `&[i, 0]` for a `Try` body,
    /// `&[i, 1 + c]` for catch `c`, `&[i, 1 + catches.len()]` for `finally`)
    /// was consumed as standalone decorator plumbing.
    #[inline]
    #[must_use]
    pub fn is_consumed_node_at(&self, parent_path: &[usize], node_idx: usize) -> bool {
        self.consumed_nodes
            .get(parent_path)
            .is_some_and(|set| set.contains(&node_idx))
    }

    /// Whether `leaf_idx` inside the `SNode::Stmts` container addressed by
    /// `stmts_path` (e.g. `&[root_node_idx]` for a root-level `SNode::Stmts`)
    /// was consumed as decorator plumbing.
    #[inline]
    #[must_use]
    pub fn is_consumed_leaf_at(&self, stmts_path: &[usize], leaf_idx: usize) -> bool {
        self.consumed_leaves
            .get(stmts_path)
            .is_some_and(|set| set.contains(&leaf_idx))
    }

    /// Whether `ident` (either raw or identifier-sanitized) was recorded as a
    /// dead local decorator helper binding whose declaration can be elided.
    #[inline]
    #[must_use]
    pub fn is_dead_helper(&self, ident: &str) -> bool {
        if self.dead_helpers.is_empty() {
            return false;
        }
        if self.dead_helpers.contains(ident) {
            return true;
        }
        let clean = sanitize_cow(ident);
        clean.as_ref() != ident && self.dead_helpers.contains(clean.as_ref())
    }

    /// Mark the `SNode` at `node_idx` inside the `Vec<SNode>` container at
    /// `parent_path` (`Vec::new()` for root-level `nodes`) as consumed
    /// decorator plumbing without cloning or mutating the [`SNode`] tree.
    pub fn mark_consumed_node(&mut self, parent_path: Vec<usize>, node_idx: usize) {
        self.consumed_nodes
            .entry(parent_path)
            .or_default()
            .insert(node_idx);
    }

    /// Mark `leaf_idx` inside the `SNode::Stmts` container at `stmts_path`
    /// (e.g. `vec![root_node_idx]` for a root-level `SNode::Stmts`) as consumed
    /// decorator plumbing without cloning or mutating the [`SNode`] tree.
    pub fn mark_consumed_leaf(&mut self, stmts_path: Vec<usize>, leaf_idx: usize) {
        self.consumed_leaves
            .entry(stmts_path)
            .or_default()
            .insert(leaf_idx);
    }

    /// Record `ident` as a dead local helper binding consumed by decorator
    /// recovery so non-cloning emission overlays or [`Self::strip_consumed`]
    /// elide its declaration.
    pub fn mark_dead_helper(&mut self, ident: String) {
        self.dead_helpers.insert(ident);
    }

    /// Retain only decorator entries that will be concretely claimed by a
    /// uniquely emitted `Expr::Class` declaration in `nodes` against `module`'s
    /// class member tables, leaving any unclaimed `__decorate(...)` or inline
    /// calls and their helper bindings unstripped in `nodes`.
    pub fn retain_claimed_in_module(&mut self, module: &Module, nodes: &[SNode]) {
        self.retain_claimed_in_module_with_index(module, None, nodes);
    }

    pub(crate) fn retain_claimed_in_module_with_index(
        &mut self,
        module: &Module,
        index: Option<&crate::names::DecompileIndex>,
        nodes: &[SNode],
    ) {
        if self.entries.is_empty() {
            return;
        }
        let census = DecoratorUseCensus::collect(nodes);
        let eligible_classes =
            collect_unique_emitted_classes(module, nodes, &census, &self.entries);
        self.entries.retain(|entry| {
            let Some(cls_info) = eligible_classes.get(&entry.cls_name) else {
                return false;
            };
            match &entry.target {
                DecoratorTargetKind::Class => true,
                DecoratorTargetKind::Method(mkey) => cls_info.claimable_methods.contains(mkey),
                DecoratorTargetKind::Field(mkey) => !cls_info.ambiguous_dup_methods.contains(mkey),
            }
        });
        let child_blocked = collect_child_referenced_helpers(module, index, &census);
        self.rebuild_from_entries(nodes, &census, Some(&child_blocked));
    }

    fn rebuild_from_entries(
        &mut self,
        nodes: &[SNode],
        census: &DecoratorUseCensus,
        child_blocked_helpers: Option<&HashSet<String>>,
    ) {
        self.classes.clear();
        self.dead_helpers.clear();
        self.consumed_leaves.clear();
        self.consumed_nodes.clear();

        let mut decorate_helper_consumed_reads: HashMap<String, usize> = HashMap::new();
        for entry in &self.entries {
            let cls_entry = self.classes.entry(entry.cls_name.clone()).or_default();
            match &entry.target {
                DecoratorTargetKind::Class => {
                    cls_entry
                        .class_decorators
                        .splice(0..0, entry.decorators.iter().cloned());
                }
                DecoratorTargetKind::Field(mkey) => {
                    cls_entry
                        .field_decorators
                        .entry(mkey.clone())
                        .or_default()
                        .splice(0..0, entry.decorators.iter().cloned());
                }
                DecoratorTargetKind::Method(mkey) => {
                    cls_entry
                        .method_decorators
                        .entry(mkey.clone())
                        .or_default()
                        .splice(0..0, entry.decorators.iter().cloned());
                }
            }
            for (lpath, lidx) in &entry.consumed_leaves {
                self.consumed_leaves
                    .entry(lpath.clone())
                    .or_default()
                    .insert(*lidx);
            }
            for (npath, nidx) in &entry.consumed_nodes {
                self.consumed_nodes
                    .entry(npath.clone())
                    .or_default()
                    .insert(*nidx);
            }
            if let Some(h) = &entry.decorate_helper {
                *decorate_helper_consumed_reads.entry(h.clone()).or_insert(0) += 1;
            }
        }

        // If `module` has not been inspected yet (`child_blocked_helpers.is_none()`)
        // and `nodes` contains nested closures, conservatively refrain from marking
        // `dead_helpers` so captured `__decorate` bindings cannot be stripped early.
        let suppress_dead_helpers = child_blocked_helpers.is_none() && census.has_nested_closures;
        if !suppress_dead_helpers {
            loop {
                let mut progressed = false;
                let current_candidates: Vec<(String, usize)> = decorate_helper_consumed_reads
                    .iter()
                    .map(|(k, v)| (k.clone(), *v))
                    .collect();
                for (hname, consumed_cnt) in current_candidates {
                    if !self.dead_helpers.contains(&hname)
                        && census.local_decorate_helpers.contains(&hname)
                        && !child_blocked_helpers.is_some_and(|b| b.contains(&hname))
                        && census.read_counts.get(&hname).copied().unwrap_or(0) == consumed_cnt
                    {
                        self.dead_helpers.insert(hname.clone());
                        if let Some(src_helper) = census.helper_alias_sources.get(&hname) {
                            *decorate_helper_consumed_reads
                                .entry(src_helper.clone())
                                .or_insert(0) += 1;
                        }
                        progressed = true;
                    }
                }
                if !progressed {
                    break;
                }
            }

            if (!census.proto_aliases.is_empty() || !census.array_aliases.is_empty())
                && (!self.consumed_leaves.is_empty() || !self.consumed_nodes.is_empty())
            {
                let mut consumed_setup_reads: HashMap<String, usize> = HashMap::new();
                mark_consumed_setup_temp_reads(nodes, self, census, &mut consumed_setup_reads);
                for (ptmp, cnt) in consumed_setup_reads {
                    if cnt > 0 && census.read_counts.get(&ptmp).copied() == Some(cnt) {
                        self.dead_helpers.insert(ptmp);
                    }
                }
            }
        }
    }

    /// Iteratively remove all consumed decorator leaves, helper declarations,
    /// and decorator `If` nodes from `nodes` in place.
    pub fn strip_consumed(&self, nodes: &mut Vec<SNode>) {
        if self.consumed_leaves.is_empty()
            && self.consumed_nodes.is_empty()
            && self.dead_helpers.is_empty()
        {
            return;
        }
        strip_in_container(nodes, self);
        if !self.classes.is_empty() {
            promote_single_root_lex_classes(nodes, &self.classes);
        }
    }
}

struct EmittedClassMemberInfo {
    claimable_methods: BTreeSet<DecoratedMemberKey>,
    ambiguous_dup_methods: BTreeSet<DecoratedMemberKey>,
}

fn extract_emitted_class_member_info(
    module: &Module,
    members: &[crate::expr::ClassMember],
) -> EmittedClassMemberInfo {
    let mut per_key_kinds: BTreeMap<DecoratedMemberKey, Vec<FunctionKind>> = BTreeMap::new();
    for m in members {
        let kind = m
            .attrs
            .as_ref()
            .map(|a| a.kind)
            .unwrap_or_else(|| crate::recover::effective_kind(module, m.func));
        let mkey = DecoratedMemberKey {
            is_static: m.attrs.as_ref().is_some_and(|a| a.is_static),
            name: m.name.clone(),
        };
        per_key_kinds.entry(mkey).or_default().push(kind);
    }
    let mut claimable_methods = BTreeSet::new();
    let mut ambiguous_dup_methods = BTreeSet::new();
    for (mkey, kinds) in per_key_kinds {
        let is_valid_accessor_pair = kinds.len() == 2
            && ((kinds[0] == FunctionKind::Getter && kinds[1] == FunctionKind::Setter)
                || (kinds[0] == FunctionKind::Setter && kinds[1] == FunctionKind::Getter));
        if kinds.len() == 1 || is_valid_accessor_pair {
            claimable_methods.insert(mkey);
        } else {
            ambiguous_dup_methods.insert(mkey);
        }
    }
    EmittedClassMemberInfo {
        claimable_methods,
        ambiguous_dup_methods,
    }
}

fn emitted_decorated_class_target_of_leaf(leaf: &Leaf) -> Option<String> {
    match leaf {
        Leaf::Decl { name, .. } => Some(name.clone()),
        Leaf::Assign { target, .. } => Some(target.clone()),
        Leaf::Raw(Stmt::Declare { name, .. }) => Some(name.clone()),
        Leaf::Raw(Stmt::LexStore { name, .. }) => {
            let clean = sanitize(name);
            is_legal_ident(&clean).then_some(clean)
        }
        Leaf::Raw(Stmt::GlobalStore { name, .. } | Stmt::ModuleStore { name, .. }) => {
            is_legal_ident(name).then(|| name.clone())
        }
        _ => None,
    }
}

fn leaf_direct_class_expr(leaf: &Leaf) -> Option<&[crate::expr::ClassMember]> {
    let val = match leaf {
        Leaf::Decl {
            value: Some(val), ..
        }
        | Leaf::Assign { value: val, .. }
        | Leaf::Raw(
            Stmt::Declare { value: val, .. }
            | Stmt::LexStore { value: val, .. }
            | Stmt::ModuleStore { value: val, .. }
            | Stmt::GlobalStore { value: val, .. },
        ) => val,
        _ => return None,
    };
    match val {
        Expr::Class { members, .. } => Some(members.as_slice()),
        _ => None,
    }
}

fn collect_unique_emitted_classes(
    module: &Module,
    nodes: &[SNode],
    census: &DecoratorUseCensus,
    entries: &[DecoratorEntry],
) -> HashMap<String, EmittedClassMemberInfo> {
    let targeted_names: HashSet<&str> = entries.iter().map(|e| e.cls_name.as_str()).collect();
    let mut found: HashMap<String, (usize, Option<EmittedClassMemberInfo>)> = HashMap::new();
    let mut stack: Vec<(&[SNode], bool)> = vec![(nodes, true)];
    while let Some((seq, scannable)) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(leaves) => {
                    let mut i = 0usize;
                    while i < leaves.len() {
                        if let Leaf::Raw(Stmt::Declare {
                            name: tmp_cls,
                            mutable: false,
                            value: Expr::Class { members, .. },
                            ..
                        }) = &leaves[i]
                            && i + 1 < leaves.len()
                            && census.is_local_temp_with_uses(tmp_cls, 1)
                            && !targeted_names.contains(tmp_cls.as_str())
                            && let Some((_, rhs)) = extract_store_to_binding(&leaves[i + 1])
                            && ident_or_temp_name(rhs).as_deref()
                                == Some(sanitize(tmp_cls).as_str())
                            && let Some(dst_name) =
                                emitted_decorated_class_target_of_leaf(&leaves[i + 1])
                            && targeted_names.contains(dst_name.as_str())
                        {
                            let slot = found.entry(dst_name).or_insert((0, None));
                            slot.0 += 1;
                            if scannable && slot.0 == 1 {
                                slot.1 = Some(extract_emitted_class_member_info(module, members));
                            } else {
                                slot.1 = None;
                            }
                            i += 2;
                            continue;
                        }
                        if let Some(members) = leaf_direct_class_expr(&leaves[i])
                            && let Some(emitted_name) =
                                emitted_decorated_class_target_of_leaf(&leaves[i])
                        {
                            let slot = found.entry(emitted_name).or_insert((0, None));
                            slot.0 += 1;
                            if scannable && slot.0 == 1 {
                                slot.1 = Some(extract_emitted_class_member_info(module, members));
                            } else {
                                slot.1 = None;
                            }
                        }
                        i += 1;
                    }
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => {
                    stack.push((b, scannable));
                }
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(fin) = finally {
                        stack.push((fin, scannable));
                    }
                    for c in catches {
                        stack.push((&c.body, scannable));
                    }
                    stack.push((body, scannable));
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push((otherwise, false));
                    stack.push((then, false));
                }
                SNode::While { body: b, .. }
                | SNode::DoWhile { body: b, .. }
                | SNode::ForOf { body: b, .. }
                | SNode::ForIn { body: b, .. } => stack.push((b, false)),
                SNode::Switch { cases, .. } => {
                    for c in cases {
                        stack.push((&c.body, false));
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }

    let mut unique = HashMap::new();
    for (name, (count, opt_info)) in found {
        if count == 1
            && let Some(info) = opt_info
        {
            unique.insert(name, info);
        }
    }
    unique
}

fn promote_single_root_lex_classes(
    nodes: &mut [SNode],
    classes: &BTreeMap<String, ClassDecorators>,
) {
    let post_census = DecoratorUseCensus::collect(nodes);
    let mut lex_write_counts: HashMap<String, usize> = HashMap::new();
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        if let Leaf::Raw(Stmt::LexStore { name, .. }) = l {
                            *lex_write_counts.entry(sanitize(name)).or_insert(0) += 1;
                        }
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::Block(b)
                | SNode::While { body: b, .. }
                | SNode::DoWhile { body: b, .. }
                | SNode::Labeled { body: b, .. }
                | SNode::ForOf { body: b, .. }
                | SNode::ForIn { body: b, .. } => stack.push(b),
                SNode::Try {
                    body: b,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push(f);
                    }
                    for c in catches {
                        stack.push(&c.body);
                    }
                    stack.push(b);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases {
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }

    crate::folds::walk_stmts_runs_mut(nodes, |leaves| {
        let mut i = 0usize;
        while i + 1 < leaves.len() {
            let fold_pair = match (&leaves[i], &leaves[i + 1]) {
                (
                    Leaf::Raw(Stmt::Declare {
                        name: tmp_cls,
                        mutable: false,
                        value: Expr::Class { .. },
                        ..
                    }),
                    next_leaf,
                ) if post_census.is_local_temp_with_uses(tmp_cls, 1) => {
                    extract_store_to_binding(next_leaf).and_then(|(dst, rhs)| {
                        (classes.contains_key(&dst)
                            && ident_or_temp_name(rhs).as_deref()
                                == Some(sanitize(tmp_cls).as_str()))
                        .then_some(dst)
                    })
                }
                _ => None,
            };
            if let Some(dst_name) = fold_pair
                && matches!(&leaves[i], Leaf::Raw(Stmt::Declare { .. }))
                && let Leaf::Raw(Stmt::Declare {
                    value: mut cls_expr,
                    ..
                }) = leaves.remove(i)
            {
                if let Expr::Class { name, .. } = &mut cls_expr {
                    *name = dst_name;
                }
                set_store_binding_rhs(&mut leaves[i], cls_expr);
                continue;
            }
            i += 1;
        }
    });

    for n in nodes.iter_mut() {
        if let SNode::Stmts(leaves) = n {
            for l in leaves.iter_mut() {
                if let Leaf::Raw(Stmt::LexStore {
                    level: 0,
                    own: true,
                    name,
                    value,
                    ..
                }) = l
                    && matches!(value, Expr::Class { .. })
                {
                    let clean = sanitize(name);
                    if classes.contains_key(&clean)
                        && lex_write_counts.get(&clean).copied() == Some(1)
                    {
                        let cls = value.clone();
                        *l = Leaf::Decl {
                            name: clean,
                            mutable: true,
                            value: Some(cls),
                        };
                    }
                }
            }
        }
    }
}

fn set_store_binding_rhs(leaf: &mut Leaf, new_rhs: Expr) {
    match leaf {
        Leaf::Decl { value, .. } => *value = Some(new_rhs),
        Leaf::Assign { value, .. } => *value = new_rhs,
        Leaf::Raw(
            Stmt::Declare { value, .. }
            | Stmt::LexStore { value, .. }
            | Stmt::ModuleStore { value, .. }
            | Stmt::GlobalStore { value, .. },
        ) => *value = new_rhs,
        _ => {}
    }
}

fn strip_in_container(root_nodes: &mut Vec<SNode>, plan: &ClassDecoratorPlan) {
    // Iterative path-tracked traversal over `Block`, `Labeled`, and `Try` containers
    // sharing a single push/pop `cur_path` buffer. Because paths were recorded
    // BEFORE deleting elements, we filter leaves at original node indices first,
    // then drop consumed/empty `SNode`s!
    enum StripStep<'a> {
        VisitSeq(&'a mut Vec<SNode>),
        PushPath(usize),
        PopPath,
    }
    let mut cur_path: Vec<usize> = Vec::new();
    let mut stack = vec![StripStep::VisitSeq(root_nodes)];
    while let Some(step) = stack.pop() {
        match step {
            StripStep::PushPath(p) => cur_path.push(p),
            StripStep::PopPath => {
                cur_path.pop();
            }
            StripStep::VisitSeq(seq) => {
                let dead_nodes = plan.consumed_nodes.get(&cur_path);
                for (idx, node) in seq.iter_mut().enumerate() {
                    if dead_nodes.is_some_and(|s| s.contains(&idx)) {
                        *node = SNode::Stmts(Vec::new());
                        continue;
                    }
                    match node {
                        SNode::Stmts(leaves) => {
                            cur_path.push(idx);
                            let dead_l = plan.consumed_leaves.get(&cur_path);
                            let mut li = 0usize;
                            leaves.retain(|leaf| {
                                let cur = li;
                                li += 1;
                                if dead_l.is_some_and(|s| s.contains(&cur)) {
                                    return false;
                                }
                                if !plan.dead_helpers.is_empty() && is_dead_helper_decl(leaf, plan)
                                {
                                    return false;
                                }
                                true
                            });
                            cur_path.pop();
                        }
                        SNode::Block(body) | SNode::Labeled { body, .. } => {
                            stack.push(StripStep::PopPath);
                            stack.push(StripStep::VisitSeq(body));
                            stack.push(StripStep::PushPath(idx));
                        }
                        SNode::Try {
                            body,
                            catches,
                            finally,
                            ..
                        } => {
                            let n_catches = catches.len();
                            stack.push(StripStep::PopPath);
                            if let Some(fin) = finally {
                                stack.push(StripStep::PopPath);
                                stack.push(StripStep::VisitSeq(fin));
                                stack.push(StripStep::PushPath(1 + n_catches));
                            }
                            for (ci, c) in catches.iter_mut().enumerate().rev() {
                                stack.push(StripStep::PopPath);
                                stack.push(StripStep::VisitSeq(&mut c.body));
                                stack.push(StripStep::PushPath(1 + ci));
                            }
                            stack.push(StripStep::PopPath);
                            stack.push(StripStep::VisitSeq(body));
                            stack.push(StripStep::PushPath(0));
                            stack.push(StripStep::PushPath(idx));
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    crate::folds::fold_snode_vecs_postorder(root_nodes, |seq| {
        seq.retain(|n| !matches!(n, SNode::Stmts(l) if l.is_empty()));
    });
}

fn is_dead_helper_decl(leaf: &Leaf, plan: &ClassDecoratorPlan) -> bool {
    match leaf {
        Leaf::Decl { name, .. } | Leaf::Raw(Stmt::Declare { name, .. }) => {
            plan.is_dead_helper(name)
        }
        _ => false,
    }
}

/// Extract TypeScript class, field, and method/accessor decorators across
/// `nodes`, recognizing both `es2abc` inline decorator sequences and `tslib`
/// `__decorate([...], ...)` calls.
///
/// `known_void_class_decorators` lists decorator root identifiers (e.g.
/// `["RegisterWidget", "TrackModel"]`) whose class-level lowering may appear as
/// a bare void statement `Dec(Cls);` / `Dec(args...)(Cls);` without reassigning
/// `Cls`.
#[must_use]
pub fn extract_ts_decorators(
    nodes: &[SNode],
    known_void_class_decorators: &[&str],
) -> ClassDecoratorPlan {
    let census = DecoratorUseCensus::collect(nodes);
    let void_allow: HashSet<&str> = known_void_class_decorators.iter().copied().collect();
    let mut plan = ClassDecoratorPlan::default();

    enum ExtractStep<'a> {
        VisitSeq(&'a [SNode]),
        PushPath(usize),
        PopPath,
    }

    let mut cur_path: Vec<usize> = Vec::new();
    let mut stack: Vec<ExtractStep<'_>> = vec![ExtractStep::VisitSeq(nodes)];
    while let Some(step) = stack.pop() {
        match step {
            ExtractStep::PushPath(p) => cur_path.push(p),
            ExtractStep::PopPath => {
                cur_path.pop();
            }
            ExtractStep::VisitSeq(seq) => {
                scan_seq_for_decorators(seq, &cur_path, &census, &void_allow, &mut plan);
                let dead_here = plan.consumed_nodes.get(&cur_path);
                for (idx, node) in seq.iter().enumerate().rev() {
                    if dead_here.is_some_and(|s| s.contains(&idx)) {
                        continue;
                    }
                    match node {
                        SNode::Block(body) | SNode::Labeled { body, .. } => {
                            stack.push(ExtractStep::PopPath);
                            stack.push(ExtractStep::VisitSeq(body));
                            stack.push(ExtractStep::PushPath(idx));
                        }
                        SNode::Try {
                            body,
                            catches,
                            finally,
                            ..
                        } => {
                            stack.push(ExtractStep::PopPath);
                            if let Some(fin) = finally {
                                stack.push(ExtractStep::PopPath);
                                stack.push(ExtractStep::VisitSeq(fin));
                                stack.push(ExtractStep::PushPath(1 + catches.len()));
                            }
                            for (ci, c) in catches.iter().enumerate().rev() {
                                stack.push(ExtractStep::PopPath);
                                stack.push(ExtractStep::VisitSeq(&c.body));
                                stack.push(ExtractStep::PushPath(1 + ci));
                            }
                            stack.push(ExtractStep::PopPath);
                            stack.push(ExtractStep::VisitSeq(body));
                            stack.push(ExtractStep::PushPath(0));
                            stack.push(ExtractStep::PushPath(idx));
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    plan.rebuild_from_entries(nodes, &census, None);
    plan
}

fn push_lit_method_refs(root: &Lit, out: &mut Vec<erek_ir::FuncId>) -> bool {
    let mut found = false;
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        match cur {
            Lit::MethodRef(f) => {
                found = true;
                out.push(*f);
            }
            Lit::Array(items) => stack.extend(items.iter()),
            Lit::Object(entries) => {
                for (k, v) in entries {
                    stack.push(k);
                    stack.push(v);
                }
            }
            _ => {}
        }
    }
    found
}

fn collect_child_referenced_helpers(
    module: &Module,
    index: Option<&crate::names::DecompileIndex>,
    census: &DecoratorUseCensus,
) -> HashSet<String> {
    let mut blocked = HashSet::new();
    if census.local_decorate_helpers.is_empty() {
        return blocked;
    }

    let mut work: Vec<erek_ir::FuncId> = census.direct_child_funcs.clone();
    for &cid in &census.direct_class_member_pools {
        if let Some(lit) = lit_of(module, cid) {
            push_lit_method_refs(&lit, &mut work);
        }
    }
    if work.is_empty() {
        return blocked;
    }

    let note_helper_use = |raw: &str, blocked: &mut HashSet<String>| {
        let clean = sanitize_cow(raw);
        if census.local_decorate_helpers.contains(clean.as_ref()) {
            blocked.insert(clean.as_ref().to_string());
        }
        let base = clean.split('$').next().unwrap_or(clean.as_ref());
        if census.local_decorate_helpers.contains(base) {
            blocked.insert(base.to_string());
        }
    };

    let mut visited: HashSet<erek_ir::FuncId> = HashSet::new();
    while let Some(fid) = work.pop() {
        if !visited.insert(fid) {
            continue;
        }
        let rf = match index {
            Some(idx) => crate::recover::recover_func_with_index(module, fid, idx),
            None => crate::recover::recover_func(module, fid),
        };
        let mut estack: Vec<&Expr> = Vec::new();
        for blk in &rf.blocks {
            for st in &blk.stmts {
                match st {
                    Stmt::LexStore {
                        own: false, name, ..
                    }
                    | Stmt::ModuleStore { name, .. }
                    | Stmt::GlobalStore { name, .. } => {
                        note_helper_use(name, &mut blocked);
                    }
                    _ => {}
                }
                for expr in crate::folds::stmt_exprs(st) {
                    estack.push(expr);
                    while let Some(cur) = estack.pop() {
                        match cur {
                            Expr::Ident(n) | Expr::Temp { name: n, .. } => {
                                note_helper_use(n, &mut blocked);
                            }
                            Expr::Closure { body, .. } => {
                                work.push(*body);
                            }
                            Expr::Class {
                                ctor,
                                member_buffer,
                                members,
                                ..
                            } => {
                                work.push(*ctor);
                                for m in members {
                                    work.push(m.func);
                                }
                                if let Some(lit) = lit_of(module, *member_buffer) {
                                    push_lit_method_refs(&lit, &mut work);
                                }
                            }
                            Expr::Lit(lit) => {
                                push_lit_method_refs(lit, &mut work);
                            }
                            Expr::ObjectLit { entries } => {
                                for (k, v) in entries {
                                    push_lit_method_refs(k, &mut work);
                                    push_lit_method_refs(v, &mut work);
                                }
                            }
                            Expr::ArrayLit { elements } => {
                                for el in elements {
                                    push_lit_method_refs(el, &mut work);
                                }
                            }
                            _ => {}
                        }
                        push_expr_children(cur, &mut estack);
                    }
                }
            }
        }
        if blocked.len() == census.local_decorate_helpers.len() {
            break;
        }
    }
    blocked
}

fn mark_consumed_setup_temp_reads<'a>(
    root_nodes: &'a [SNode],
    plan: &ClassDecoratorPlan,
    census: &DecoratorUseCensus,
    out: &mut HashMap<String, usize>,
) {
    let mut estack: Vec<&'a Expr> = Vec::new();
    let mut count_expr = |e: &'a Expr, out: &mut HashMap<String, usize>| {
        estack.clear();
        estack.push(e);
        while let Some(cur) = estack.pop() {
            if let Expr::Ident(n) | Expr::Temp { name: n, .. } = cur {
                let clean = sanitize_cow(n);
                if census.proto_aliases.contains_key(clean.as_ref())
                    || census.array_aliases.contains_key(clean.as_ref())
                {
                    *out.entry(clean.into_owned()).or_insert(0) += 1;
                }
            }
            push_expr_children(cur, &mut estack);
        }
    };
    enum SetupReadStep<'a> {
        VisitSeq { seq: &'a [SNode], parent_dead: bool },
        PushPath(usize),
        PopPath,
    }
    let mut cur_path: Vec<usize> = Vec::new();
    let mut stack: Vec<SetupReadStep<'_>> = vec![SetupReadStep::VisitSeq {
        seq: root_nodes,
        parent_dead: false,
    }];
    while let Some(step) = stack.pop() {
        match step {
            SetupReadStep::PushPath(p) => cur_path.push(p),
            SetupReadStep::PopPath => {
                cur_path.pop();
            }
            SetupReadStep::VisitSeq { seq, parent_dead } => {
                let dead_nodes = (!parent_dead)
                    .then(|| plan.consumed_nodes.get(&cur_path))
                    .flatten();
                for (idx, node) in seq.iter().enumerate() {
                    let node_dead = parent_dead || dead_nodes.is_some_and(|s| s.contains(&idx));
                    match node {
                        SNode::Stmts(leaves) => {
                            if node_dead {
                                for leaf in leaves {
                                    for e in leaf_exprs(leaf) {
                                        count_expr(e, out);
                                    }
                                }
                            } else {
                                cur_path.push(idx);
                                if let Some(dead_l) = plan.consumed_leaves.get(&cur_path) {
                                    for (li, leaf) in leaves.iter().enumerate() {
                                        if dead_l.contains(&li) {
                                            for e in leaf_exprs(leaf) {
                                                count_expr(e, out);
                                            }
                                        }
                                    }
                                }
                                cur_path.pop();
                            }
                        }
                        SNode::If {
                            cond,
                            then,
                            otherwise,
                        } => {
                            if node_dead {
                                count_expr(cond, out);
                                stack.push(SetupReadStep::VisitSeq {
                                    seq: otherwise,
                                    parent_dead: true,
                                });
                                stack.push(SetupReadStep::VisitSeq {
                                    seq: then,
                                    parent_dead: true,
                                });
                            }
                        }
                        SNode::Block(body) | SNode::Labeled { body, .. } => {
                            if node_dead {
                                stack.push(SetupReadStep::VisitSeq {
                                    seq: body,
                                    parent_dead: true,
                                });
                            } else {
                                stack.push(SetupReadStep::PopPath);
                                stack.push(SetupReadStep::VisitSeq {
                                    seq: body,
                                    parent_dead: false,
                                });
                                stack.push(SetupReadStep::PushPath(idx));
                            }
                        }
                        SNode::Try {
                            body,
                            catches,
                            finally,
                            ..
                        } => {
                            if node_dead {
                                if let Some(fin) = finally {
                                    stack.push(SetupReadStep::VisitSeq {
                                        seq: fin,
                                        parent_dead: true,
                                    });
                                }
                                for c in catches.iter().rev() {
                                    stack.push(SetupReadStep::VisitSeq {
                                        seq: &c.body,
                                        parent_dead: true,
                                    });
                                }
                                stack.push(SetupReadStep::VisitSeq {
                                    seq: body,
                                    parent_dead: true,
                                });
                            } else {
                                stack.push(SetupReadStep::PopPath);
                                if let Some(fin) = finally {
                                    stack.push(SetupReadStep::PopPath);
                                    stack.push(SetupReadStep::VisitSeq {
                                        seq: fin,
                                        parent_dead: false,
                                    });
                                    stack.push(SetupReadStep::PushPath(1 + catches.len()));
                                }
                                for (ci, c) in catches.iter().enumerate().rev() {
                                    stack.push(SetupReadStep::PopPath);
                                    stack.push(SetupReadStep::VisitSeq {
                                        seq: &c.body,
                                        parent_dead: false,
                                    });
                                    stack.push(SetupReadStep::PushPath(1 + ci));
                                }
                                stack.push(SetupReadStep::PopPath);
                                stack.push(SetupReadStep::VisitSeq {
                                    seq: body,
                                    parent_dead: false,
                                });
                                stack.push(SetupReadStep::PushPath(0));
                                stack.push(SetupReadStep::PushPath(idx));
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
}

struct DecoratorUseCensus {
    known_classes: HashSet<String>,
    class_aliases: Vec<(String, String)>,
    local_decorate_helpers: HashSet<String>,
    non_local_helper_writes: HashSet<String>,
    helper_alias_sources: HashMap<String, String>,
    proto_aliases: HashMap<String, String>,
    array_aliases: HashMap<String, Vec<Expr>>,
    read_counts: HashMap<String, usize>,
    write_counts: HashMap<String, usize>,
    has_nested_closures: bool,
    direct_child_funcs: Vec<erek_ir::FuncId>,
    direct_class_member_pools: Vec<erek_ir::ConstId>,
}

impl DecoratorUseCensus {
    fn collect(nodes: &[SNode]) -> Self {
        let mut out = Self {
            known_classes: HashSet::new(),
            class_aliases: Vec::new(),
            local_decorate_helpers: HashSet::new(),
            non_local_helper_writes: HashSet::new(),
            helper_alias_sources: HashMap::new(),
            proto_aliases: HashMap::new(),
            array_aliases: HashMap::new(),
            read_counts: HashMap::new(),
            write_counts: HashMap::new(),
            has_nested_closures: false,
            direct_child_funcs: Vec::new(),
            direct_class_member_pools: Vec::new(),
        };
        let mut nstack: Vec<&[SNode]> = vec![nodes];
        while let Some(slice) = nstack.pop() {
            for n in slice {
                match n {
                    SNode::Stmts(leaves) => {
                        for l in leaves {
                            out.record_leaf(l);
                        }
                    }
                    SNode::If {
                        cond,
                        then,
                        otherwise,
                    } => {
                        out.record_expr(cond);
                        nstack.push(otherwise);
                        nstack.push(then);
                    }
                    SNode::While { cond, body, .. } => {
                        if let Some(c) = cond {
                            out.record_expr(c);
                        }
                        nstack.push(body);
                    }
                    SNode::DoWhile { body, cond, .. } => {
                        out.record_expr(cond);
                        nstack.push(body);
                    }
                    SNode::ForOf {
                        binding,
                        iter,
                        body,
                        ..
                    } => {
                        *out.write_counts.entry(sanitize(binding)).or_insert(0) += 1;
                        out.record_expr(iter);
                        nstack.push(body);
                    }
                    SNode::ForIn {
                        binding, obj, body, ..
                    } => {
                        *out.write_counts.entry(sanitize(binding)).or_insert(0) += 1;
                        out.record_expr(obj);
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
                            if let Some(b) = &c.binding {
                                *out.write_counts.entry(sanitize(b)).or_insert(0) += 1;
                            }
                            nstack.push(&c.body);
                        }
                        nstack.push(body);
                    }
                    SNode::Switch { disc, cases } => {
                        out.record_expr(disc);
                        for c in cases {
                            for t in &c.tests {
                                out.record_expr(t);
                            }
                            nstack.push(&c.body);
                        }
                    }
                    SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
                }
            }
        }
        loop {
            let mut progressed = false;
            for (dst, src) in &out.class_aliases {
                if out.write_counts.get(src) == Some(&1)
                    && out.known_classes.contains(src)
                    && out.known_classes.insert(dst.clone())
                {
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
        out.local_decorate_helpers.retain(|h| {
            out.write_counts.get(h) == Some(&1) && !out.non_local_helper_writes.contains(h)
        });
        out.helper_alias_sources.retain(|dst, src| {
            out.write_counts.get(dst) == Some(&1) && out.local_decorate_helpers.contains(src)
        });
        out.proto_aliases.retain(|ptmp, cls| {
            out.write_counts.get(ptmp) == Some(&1) && out.known_classes.contains(cls)
        });
        out.array_aliases.retain(|atmp, _| {
            out.write_counts.get(atmp) == Some(&1) && out.read_counts.get(atmp) == Some(&1)
        });
        out
    }

    fn note_decl_binding(&mut self, raw_name: &str, val: Option<&Expr>, is_local_decl: bool) {
        let clean = sanitize(raw_name);
        *self.write_counts.entry(clean.clone()).or_insert(0) += 1;
        if !is_local_decl {
            self.non_local_helper_writes.insert(clean.clone());
        } else if is_decorate_helper_ident(&clean)
            && val.is_none_or(|v| !matches!(v, Expr::Lit(Lit::Undefined)))
        {
            self.local_decorate_helpers.insert(clean.clone());
            if let Some(v) = val
                && let Some(src) = ident_or_temp_name(v)
                && src != clean
                && is_decorate_helper_ident(&src)
            {
                self.helper_alias_sources.insert(clean.clone(), src);
            }
        }
        if let Some(Expr::Class { name: cname, .. }) = val {
            self.known_classes.insert(clean);
            let cclean = sanitize(cname);
            if !cclean.is_empty() && cclean != "_" {
                self.known_classes.insert(cclean);
            }
        } else if let Some(v) = val
            && let Some(src) = ident_or_temp_name(v)
            && src != clean
        {
            self.class_aliases.push((clean, src));
        } else if let Some(Expr::PropName {
            object,
            name,
            dot_legal: true,
        }) = val
            && name == "prototype"
            && let Some(cls) = ident_or_temp_name(object)
            && is_ident_name(&cls)
            && cls != "Object"
            && cls != "Reflect"
        {
            self.proto_aliases.insert(clean, cls);
        } else if let Some(v) = val
            && let Some(arr_items) = extract_direct_decorator_array(v)
        {
            self.array_aliases.insert(clean, arr_items);
        }
    }

    fn record_leaf(&mut self, leaf: &Leaf) {
        match leaf {
            Leaf::Decl { name, value, .. } => {
                self.note_decl_binding(name, value.as_ref(), true);
            }
            Leaf::Assign { target, value } => {
                self.note_decl_binding(target, Some(value), false);
            }
            Leaf::Destructure { keys, rest, .. } => {
                let rclean = sanitize(rest);
                *self.write_counts.entry(rclean.clone()).or_insert(0) += 1;
                self.non_local_helper_writes.insert(rclean);
                for (_, t) in keys {
                    let tclean = sanitize(t);
                    *self.write_counts.entry(tclean.clone()).or_insert(0) += 1;
                    self.non_local_helper_writes.insert(tclean);
                }
            }
            Leaf::ObjDestructure { keys, .. } => {
                for (_, t) in keys {
                    let tclean = sanitize(t);
                    *self.write_counts.entry(tclean.clone()).or_insert(0) += 1;
                    self.non_local_helper_writes.insert(tclean);
                }
            }
            Leaf::Raw(s) => match s {
                Stmt::Declare { name, value, .. } => {
                    self.note_decl_binding(name, Some(value), true);
                }
                Stmt::LexStore { name, value, .. }
                | Stmt::ModuleStore { name, value, .. }
                | Stmt::GlobalStore { name, value, .. } => {
                    self.note_decl_binding(name, Some(value), false);
                }
                Stmt::PhiDecl { name, .. } | Stmt::CatchBind { name } => {
                    let clean = sanitize(name);
                    *self.write_counts.entry(clean.clone()).or_insert(0) += 1;
                    self.non_local_helper_writes.insert(clean);
                }
                Stmt::PhiAssign { target, .. } => {
                    let clean = sanitize(target);
                    *self.write_counts.entry(clean.clone()).or_insert(0) += 1;
                    self.non_local_helper_writes.insert(clean);
                }
                _ => {}
            },
        }
        for e in leaf_exprs(leaf) {
            self.record_expr(e);
        }
    }

    fn record_expr(&mut self, root: &Expr) {
        let mut stack = vec![root];
        while let Some(cur) = stack.pop() {
            match cur {
                Expr::Ident(n) | Expr::Temp { name: n, .. } => {
                    *self.read_counts.entry(sanitize(n)).or_insert(0) += 1;
                }
                Expr::Closure { body, .. } => {
                    self.has_nested_closures = true;
                    self.direct_child_funcs.push(*body);
                }
                Expr::Class {
                    ctor,
                    member_buffer,
                    members,
                    ..
                } => {
                    self.direct_child_funcs.push(*ctor);
                    for m in members {
                        self.direct_child_funcs.push(m.func);
                    }
                    self.direct_class_member_pools.push(*member_buffer);
                }
                Expr::Lit(lit) => {
                    if push_lit_method_refs(lit, &mut self.direct_child_funcs) {
                        self.has_nested_closures = true;
                    }
                }
                Expr::ObjectLit { entries } => {
                    for (k, v) in entries {
                        if push_lit_method_refs(k, &mut self.direct_child_funcs)
                            | push_lit_method_refs(v, &mut self.direct_child_funcs)
                        {
                            self.has_nested_closures = true;
                        }
                    }
                }
                Expr::ArrayLit { elements } => {
                    for el in elements {
                        if push_lit_method_refs(el, &mut self.direct_child_funcs) {
                            self.has_nested_closures = true;
                        }
                    }
                }
                Expr::Call {
                    callee,
                    this: Some(t),
                    args,
                    kind: CallKind::Direct | CallKind::Dynamic,
                } if is_member_call(callee, t) => {
                    stack.extend(args.iter());
                    stack.push(callee);
                    continue;
                }
                _ => {}
            }
            push_expr_children(cur, &mut stack);
        }
    }

    fn is_local_temp_with_uses(&self, name: &str, expected_reads: usize) -> bool {
        let clean = sanitize_cow(name);
        self.write_counts.get(clean.as_ref()) == Some(&1)
            && self.read_counts.get(clean.as_ref()) == Some(&expected_reads)
    }
}

fn is_member_call(callee: &Expr, this_expr: &Expr) -> bool {
    match callee {
        Expr::PropName { object, .. }
        | Expr::PropIndex { object, .. }
        | Expr::PropDyn { object, .. } => object.as_ref() == this_expr,
        _ => false,
    }
}

fn ident_or_temp_name(e: &Expr) -> Option<String> {
    match e {
        Expr::Ident(n) | Expr::Temp { name: n, .. } => Some(sanitize(n)),
        _ => None,
    }
}

fn is_decorate_helper_ident(clean: &str) -> bool {
    clean == "__decorate" || clean.starts_with("__decorate$")
}

/// Match `__decorate` or `tslib.__decorate`, returning `(is_decorate, Option<local_helper_name>)`.
fn match_decorate_callee(callee: &Expr) -> Option<Option<String>> {
    match callee {
        Expr::Ident(n) | Expr::Temp { name: n, .. } => {
            let clean = sanitize(n);
            if is_decorate_helper_ident(&clean) {
                Some(Some(clean))
            } else {
                None
            }
        }
        Expr::PropName {
            name,
            dot_legal: true,
            ..
        } if is_decorate_helper_ident(name) => Some(None),
        _ => None,
    }
}

fn extract_direct_decorator_array(e: &Expr) -> Option<Vec<Expr>> {
    match e {
        Expr::ArrayLit { elements } => {
            if elements.is_empty() {
                return None;
            }
            Some(elements.iter().cloned().map(Expr::Lit).collect())
        }
        Expr::ArrayBuild { elements } => {
            if elements.is_empty() {
                return None;
            }
            let mut out = Vec::with_capacity(elements.len());
            for el in elements {
                match el {
                    ArrayElem::Item(it) => out.push(it.clone()),
                    ArrayElem::Spread(_) => return None,
                }
            }
            Some(out)
        }
        _ => None,
    }
}

fn extract_decorator_array(e: &Expr, census: &DecoratorUseCensus) -> Option<Vec<Expr>> {
    if let Some(direct) = extract_direct_decorator_array(e) {
        return Some(direct);
    }
    let aname = ident_or_temp_name(e)?;
    census.array_aliases.get(&aname).cloned()
}

/// Parse `Cls.prototype` (or single-assignment `proto_alias` for `Cls.prototype`)
/// -> `Some((Cls, false))` or `Cls` -> `Some((Cls, true))`.
fn parse_decorator_target(e: &Expr, census: &DecoratorUseCensus) -> Option<(String, bool)> {
    match e {
        Expr::PropName {
            object,
            name,
            dot_legal: true,
        } if name == "prototype" => {
            let cls = ident_or_temp_name(object)?;
            if is_ident_name(&cls) && cls != "Object" && cls != "Reflect" {
                Some((cls, false))
            } else {
                None
            }
        }
        _ => {
            let id = ident_or_temp_name(e)?;
            if let Some(cls) = census.proto_aliases.get(&id) {
                return Some((cls.clone(), false));
            }
            if is_ident_name(&id) && id != "Object" && id != "Reflect" {
                Some((id, true))
            } else {
                None
            }
        }
    }
}

fn extract_leaf_decl_value(leaf: &Leaf) -> Option<(String, &Expr)> {
    match leaf {
        Leaf::Raw(Stmt::Declare {
            name,
            mutable: false,
            value,
            ..
        }) => Some((sanitize(name), value)),
        Leaf::Decl {
            name,
            value: Some(value),
            ..
        } => Some((sanitize(name), value)),
        _ => None,
    }
}

fn extract_store_to_binding(leaf: &Leaf) -> Option<(String, &Expr)> {
    match leaf {
        Leaf::Assign { target, value } => Some((sanitize(target), value)),
        Leaf::Raw(
            Stmt::LexStore { name, value, .. }
            | Stmt::ModuleStore { name, value, .. }
            | Stmt::GlobalStore { name, value, .. },
        ) => Some((sanitize(name), value)),
        Leaf::Raw(Stmt::Declare { name, value, .. })
        | Leaf::Decl {
            name,
            value: Some(value),
            ..
        } => Some((sanitize(name), value)),
        _ => None,
    }
}

fn is_undefined_expr(e: &Expr) -> bool {
    matches!(e, Expr::Lit(Lit::Undefined))
        || matches!(e, Expr::Ident(s) if s == "undefined")
        || matches!(e, Expr::Unary { op: UnOp::Void, .. })
}

fn is_object_builtin_call<'a>(e: &'a Expr, method: &str) -> Option<&'a [Expr]> {
    let Expr::Call {
        callee,
        this,
        args,
        kind: CallKind::Direct | CallKind::Dynamic,
    } = e
    else {
        return None;
    };
    let Expr::PropName {
        object,
        name,
        dot_legal: true,
    } = callee.as_ref()
    else {
        return None;
    };
    if name != method || !matches!(object.as_ref(), Expr::Ident(id) if id == "Object") {
        return None;
    }
    if this
        .as_deref()
        .is_some_and(|t| !matches!(t, Expr::Ident(id) if id == "Object"))
    {
        return None;
    }
    Some(args)
}

fn is_builtin_or_helper_ident_base(clean: &str) -> bool {
    let base = clean.split('$').next().unwrap_or(clean);
    is_decorate_helper_ident(clean)
        || matches!(
            base,
            "Object"
                | "Reflect"
                | "require"
                | "_defineProperty"
                | "__defineProperty"
                | "__publicField"
                | "_createClass"
                | "__createClass"
                | "_defineEnumerableProperties"
                | "_classCallCheck"
        )
}

fn is_builtin_or_helper_callee(e: &Expr) -> bool {
    match e {
        Expr::Ident(n) | Expr::Temp { name: n, .. } => {
            is_builtin_or_helper_ident_base(&sanitize_cow(n))
        }
        Expr::PropName { object, name, .. } => {
            is_builtin_or_helper_ident_base(&sanitize_cow(name))
                || ident_or_temp_name(object)
                    .is_some_and(|id| matches!(id.as_str(), "Object" | "Reflect"))
        }
        Expr::PropDyn { object, .. } | Expr::PropIndex { object, .. } => {
            ident_or_temp_name(object).is_some_and(|id| matches!(id.as_str(), "Object" | "Reflect"))
        }
        _ => false,
    }
}

fn decorator_root_ident(mut e: &Expr) -> Option<String> {
    loop {
        match e {
            Expr::Ident(n) | Expr::Temp { name: n, .. } => return Some(sanitize(n)),
            Expr::Call {
                callee,
                kind: CallKind::Direct | CallKind::Dynamic,
                ..
            } => e = callee,
            Expr::PropName { name, .. } => return Some(name.clone()),
            _ => return None,
        }
    }
}

/// Match `val_when_defined || fallback`, `val_when_defined ?? fallback`, or
/// `r ? r : fallback` -> returning `Some(val_when_defined)`.
fn match_coalesce_with_fallback<'a>(expr: &'a Expr, fallback: &Expr) -> Option<&'a Expr> {
    match expr {
        Expr::Logical {
            op: LogicalOp::Or | LogicalOp::Nullish,
            left,
            right,
        } if right.as_ref() == fallback => Some(left),
        Expr::Conditional {
            cond,
            then_expr,
            else_expr,
        } => {
            if then_expr == cond && else_expr.as_ref() == fallback {
                Some(cond)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn match_if_redefine_node(
    node: &SNode,
    r_name: &str,
    target_cls: &str,
    target_static: bool,
    member_name: &str,
    census: &DecoratorUseCensus,
) -> bool {
    let SNode::If {
        cond,
        then,
        otherwise,
    } = node
    else {
        return false;
    };
    if !otherwise.is_empty() || ident_or_temp_name(cond).as_deref() != Some(r_name) {
        return false;
    }
    let [SNode::Stmts(leaves)] = then.as_slice() else {
        return false;
    };
    let [Leaf::Raw(Stmt::Expr(call_expr))] = leaves.as_slice() else {
        return false;
    };
    let Some(def_args) = is_object_builtin_call(call_expr, "defineProperty") else {
        return false;
    };
    def_args.len() == 3
        && parse_decorator_target(&def_args[0], census)
            == Some((target_cls.to_string(), target_static))
        && matches!(&def_args[1], Expr::Lit(Lit::String(s)) if s == member_name)
        && ident_or_temp_name(&def_args[2]).as_deref() == Some(r_name)
}

fn match_if_reassign_class_node(node: &SNode, r_name: &str, target_cls: &str) -> bool {
    let SNode::If {
        cond,
        then,
        otherwise,
    } = node
    else {
        return false;
    };
    if !otherwise.is_empty() || ident_or_temp_name(cond).as_deref() != Some(r_name) {
        return false;
    }
    let [SNode::Stmts(leaves)] = then.as_slice() else {
        return false;
    };
    if leaves.len() != 1 {
        return false;
    }
    extract_store_to_binding(&leaves[0]).is_some_and(|(lhs, rhs)| {
        lhs == target_cls && ident_or_temp_name(rhs).as_deref() == Some(r_name)
    })
}

fn next_non_elided_leaf(leaves: &[Leaf], mut idx: usize) -> Option<usize> {
    while idx < leaves.len() {
        if !matches!(leaves[idx], Leaf::Raw(Stmt::Elided { .. })) {
            return Some(idx);
        }
        idx += 1;
    }
    None
}

#[allow(
    clippy::too_many_lines,
    reason = "contiguous decorator scanner unifies tslib `__decorate` and es2abc member/field/class matchers over one active-class state machine"
)]
fn scan_seq_for_decorators(
    seq: &[SNode],
    seq_path: &[usize],
    census: &DecoratorUseCensus,
    void_allow: &HashSet<&str>,
    plan: &mut ClassDecoratorPlan,
) {
    let mut active_cls: HashSet<String> = HashSet::new();
    let mut consumed_nodes_here: HashSet<usize> = HashSet::new();

    for (node_idx, node) in seq.iter().enumerate() {
        if consumed_nodes_here.contains(&node_idx) {
            continue;
        }
        let SNode::Stmts(leaves) = node else {
            active_cls.clear();
            continue;
        };
        let mk_stmts_path = || {
            let mut p = Vec::with_capacity(seq_path.len() + 1);
            p.extend_from_slice(seq_path);
            p.push(node_idx);
            p
        };

        let mut li = 0usize;
        while let Some(cur) = next_non_elided_leaf(leaves, li) {
            // ── 0. Track strictly contiguous active class definitions / aliases (`P1-6`) ──
            if let Some((lhs_clean, rhs_val)) = extract_store_to_binding(&leaves[cur]) {
                if let Expr::Class { name: cname, .. } = rhs_val {
                    active_cls.clear();
                    if !lhs_clean.is_empty() && lhs_clean != "_" {
                        active_cls.insert(lhs_clean);
                    }
                    let cclean = sanitize(cname);
                    if !cclean.is_empty() && cclean != "_" {
                        active_cls.insert(cclean);
                    }
                    li = cur + 1;
                    continue;
                }
                if !active_cls.is_empty() {
                    if let Some(src_cls) = ident_or_temp_name(rhs_val)
                        && active_cls.contains(&src_cls)
                    {
                        if !lhs_clean.is_empty() && lhs_clean != "_" {
                            active_cls.insert(lhs_clean);
                        }
                        li = cur + 1;
                        continue;
                    }
                    if let Some(cls) = census.proto_aliases.get(&lhs_clean)
                        && active_cls.contains(cls)
                    {
                        li = cur + 1;
                        continue;
                    }
                    if is_decorate_helper_ident(&lhs_clean)
                        && census.is_local_temp_with_uses(&lhs_clean, 1)
                        && match_decorate_callee(rhs_val).is_some()
                    {
                        li = cur + 1;
                        continue;
                    }
                    if census.array_aliases.contains_key(&lhs_clean) {
                        li = cur + 1;
                        continue;
                    }
                }
            }

            if active_cls.is_empty() {
                li = cur + 1;
                continue;
            }

            let is_valid_active_class = |cls: &str| -> bool {
                census.known_classes.contains(cls) && active_cls.contains(cls)
            };

            // ── 1a. `tslib` `__decorate([...], target, "member", desc)` ─────
            // Sub-case (i): leading single-use `const desc = Object.getOwnPropertyDescriptor(...)` at `cur`.
            if let Some((dname, dval)) = extract_leaf_decl_value(&leaves[cur])
                && census.is_local_temp_with_uses(&dname, 1)
                && is_object_builtin_call(dval, "getOwnPropertyDescriptor").is_some()
                && let Some(call_idx) = next_non_elided_leaf(leaves, cur + 1)
                && let Leaf::Raw(Stmt::Expr(Expr::Call {
                    callee,
                    this: None,
                    args,
                    kind: CallKind::Direct | CallKind::Dynamic,
                })) = &leaves[call_idx]
                && let Some(opt_helper) = match_decorate_callee(callee)
                && args.len() >= 4
                && let Some(decs) = extract_decorator_array(&args[0], census)
                && let Some((cls_name, is_static)) = parse_decorator_target(&args[1], census)
                && is_valid_active_class(&cls_name)
                && let Expr::Lit(Lit::String(mname)) = &args[2]
                && !mname.is_empty()
                && ident_or_temp_name(&args[3]).as_deref() == Some(dname.as_str())
            {
                let sp = mk_stmts_path();
                plan.entries.push(DecoratorEntry {
                    cls_name,
                    target: DecoratorTargetKind::Method(DecoratedMemberKey {
                        is_static,
                        name: mname.clone(),
                    }),
                    decorators: decs,
                    consumed_leaves: vec![(sp.clone(), cur), (sp, call_idx)],
                    consumed_nodes: Vec::new(),
                    decorate_helper: opt_helper,
                });
                li = call_idx + 1;
                continue;
            }

            // Sub-case (ii): direct `__decorate([...], target, "member", ...)` at `cur`.
            if let Leaf::Raw(Stmt::Expr(Expr::Call {
                callee,
                this: None,
                args,
                kind: CallKind::Direct | CallKind::Dynamic,
            })) = &leaves[cur]
                && let Some(opt_helper) = match_decorate_callee(callee)
                && args.len() >= 3
                && let Some(decs) = extract_decorator_array(&args[0], census)
                && let Some((cls_name, is_static)) = parse_decorator_target(&args[1], census)
                && is_valid_active_class(&cls_name)
                && let Expr::Lit(Lit::String(mname)) = &args[2]
                && !mname.is_empty()
            {
                let kind_ok = match args.get(3) {
                    None => Some(false),
                    Some(a4) if is_undefined_expr(a4) => Some(false),
                    Some(Expr::Lit(Lit::Null)) => Some(true),
                    Some(a4)
                        if is_object_builtin_call(a4, "getOwnPropertyDescriptor").is_some() =>
                    {
                        Some(true)
                    }
                    Some(_) => None,
                };
                if let Some(is_method) = kind_ok {
                    let mkey = DecoratedMemberKey {
                        is_static,
                        name: mname.clone(),
                    };
                    let target = if is_method {
                        DecoratorTargetKind::Method(mkey)
                    } else {
                        DecoratorTargetKind::Field(mkey)
                    };
                    plan.entries.push(DecoratorEntry {
                        cls_name,
                        target,
                        decorators: decs,
                        consumed_leaves: vec![(mk_stmts_path(), cur)],
                        consumed_nodes: Vec::new(),
                        decorate_helper: opt_helper,
                    });
                    li = cur + 1;
                    continue;
                }
            }

            // ── 1b. `tslib` `Cls = __decorate([...], Cls)` ──────────────────
            if let Some((lhs_cls, rhs_val)) = extract_store_to_binding(&leaves[cur])
                && is_valid_active_class(&lhs_cls)
                && let Expr::Call {
                    callee,
                    this: None,
                    args,
                    kind: CallKind::Direct | CallKind::Dynamic,
                } = rhs_val
                && let Some(opt_helper) = match_decorate_callee(callee)
                && args.len() == 2
                && let Some(decs) = extract_decorator_array(&args[0], census)
                && ident_or_temp_name(&args[1]).as_deref() == Some(lhs_cls.as_str())
            {
                plan.entries.push(DecoratorEntry {
                    cls_name: lhs_cls,
                    target: DecoratorTargetKind::Class,
                    decorators: decs,
                    consumed_leaves: vec![(mk_stmts_path(), cur)],
                    consumed_nodes: Vec::new(),
                    decorate_helper: opt_helper,
                });
                li = cur + 1;
                continue;
            }

            // Optional leading single-use decorator temp `const d = Dec(args...);`.
            let opt_dec_temp: Option<(String, Expr, usize)> = if let Some((dname, dval)) =
                extract_leaf_decl_value(&leaves[cur])
                && census.is_local_temp_with_uses(&dname, 1)
                && !census.proto_aliases.contains_key(&dname)
                && !matches!(
                    dval,
                    Expr::Class { .. }
                        | Expr::Closure { .. }
                        | Expr::ObjectLit { .. }
                        | Expr::ObjectBuild { .. }
                )
                && !is_builtin_or_helper_callee(dval)
                && is_object_builtin_call(dval, "getOwnPropertyDescriptor").is_none()
                && let Some(next_i) = next_non_elided_leaf(leaves, cur + 1)
            {
                Some((dname, dval.clone(), next_i))
            } else {
                None
            };

            // ── 2. `es2abc` Method / Accessor Decorator ──────────────────────
            let desc_step_idx = opt_dec_temp.as_ref().map_or(cur, |(_, _, ni)| *ni);
            if let Some((desc_name, desc_rhs)) =
                leaves.get(desc_step_idx).and_then(extract_leaf_decl_value)
                && let Some(gopd_args) =
                    is_object_builtin_call(desc_rhs, "getOwnPropertyDescriptor")
                && gopd_args.len() == 2
                && let Some((cls_name, is_static)) = parse_decorator_target(&gopd_args[0], census)
                && is_valid_active_class(&cls_name)
                && let Expr::Lit(Lit::String(mname)) = &gopd_args[1]
                && !mname.is_empty()
                && let Some(after_desc) = next_non_elided_leaf(leaves, desc_step_idx + 1)
            {
                let desc_expr = Expr::Ident(desc_name.clone());
                let check_dec_call = |call_e: &Expr| -> Option<Expr> {
                    let Expr::Call {
                        callee,
                        this: None,
                        args,
                        kind: CallKind::Direct | CallKind::Dynamic,
                    } = call_e
                    else {
                        return None;
                    };
                    if args.len() != 3
                        || parse_decorator_target(&args[0], census)
                            != Some((cls_name.clone(), is_static))
                        || !matches!(&args[1], Expr::Lit(Lit::String(s)) if s == mname)
                        || ident_or_temp_name(&args[2]).as_deref() != Some(desc_name.as_str())
                    {
                        return None;
                    }
                    if let Some((dtemp, dval, _)) = &opt_dec_temp {
                        if ident_or_temp_name(callee).as_deref() == Some(dtemp.as_str())
                            && !is_builtin_or_helper_callee(dval)
                        {
                            return Some(dval.clone());
                        }
                        return None;
                    }
                    if is_builtin_or_helper_callee(callee) {
                        return None;
                    }
                    Some((**callee).clone())
                };

                // Case 2a: Folded `Object.defineProperty(target, "m", Dec(target, "m", desc) || desc);`
                if census.is_local_temp_with_uses(&desc_name, 2)
                    && let Leaf::Raw(Stmt::Expr(def_call)) = &leaves[after_desc]
                    && let Some(def_args) = is_object_builtin_call(def_call, "defineProperty")
                    && def_args.len() == 3
                    && parse_decorator_target(&def_args[0], census)
                        == Some((cls_name.clone(), is_static))
                    && matches!(&def_args[1], Expr::Lit(Lit::String(s)) if s == mname)
                    && let Some(inner_call) = match_coalesce_with_fallback(&def_args[2], &desc_expr)
                        .or_else(|| {
                            let Expr::Logical {
                                op: LogicalOp::Or | LogicalOp::Nullish,
                                left,
                                right,
                            } = &def_args[2]
                            else {
                                return None;
                            };
                            (ident_or_temp_name(right).as_deref() == Some(desc_name.as_str()))
                                .then_some(left.as_ref())
                        })
                    && let Some(dec_expr) = check_dec_call(inner_call)
                {
                    let sp = mk_stmts_path();
                    let mut cleaves = Vec::with_capacity(3);
                    if opt_dec_temp.is_some() {
                        cleaves.push((sp.clone(), cur));
                    }
                    cleaves.push((sp.clone(), desc_step_idx));
                    cleaves.push((sp, after_desc));
                    plan.entries.push(DecoratorEntry {
                        cls_name,
                        target: DecoratorTargetKind::Method(DecoratedMemberKey {
                            is_static,
                            name: mname.clone(),
                        }),
                        decorators: vec![dec_expr],
                        consumed_leaves: cleaves,
                        consumed_nodes: Vec::new(),
                        decorate_helper: None,
                    });
                    li = after_desc + 1;
                    continue;
                }

                // Case 2b: `const r = Dec(target, "m", desc);` + `Object.defineProperty` or trailing `if (r) ...`
                if let Some((r_name, r_rhs)) = extract_leaf_decl_value(&leaves[after_desc])
                    && let Some(dec_expr) = check_dec_call(r_rhs)
                {
                    // Sub-case 2b-i: `Object.defineProperty(target, "m", r ? r : desc)` in same run.
                    if let Some(def_idx) = next_non_elided_leaf(leaves, after_desc + 1)
                        && census.is_local_temp_with_uses(&desc_name, 2)
                        && (census.is_local_temp_with_uses(&r_name, 1)
                            || census.is_local_temp_with_uses(&r_name, 2))
                        && let Leaf::Raw(Stmt::Expr(def_call)) = &leaves[def_idx]
                        && let Some(def_args) = is_object_builtin_call(def_call, "defineProperty")
                        && def_args.len() == 3
                        && parse_decorator_target(&def_args[0], census)
                            == Some((cls_name.clone(), is_static))
                        && matches!(&def_args[1], Expr::Lit(Lit::String(s)) if s == mname)
                        && {
                            let d3 = &def_args[2];
                            match d3 {
                                Expr::Logical {
                                    op: LogicalOp::Or | LogicalOp::Nullish,
                                    left,
                                    right,
                                } => {
                                    ident_or_temp_name(left).as_deref() == Some(r_name.as_str())
                                        && ident_or_temp_name(right).as_deref()
                                            == Some(desc_name.as_str())
                                }
                                Expr::Conditional {
                                    cond,
                                    then_expr,
                                    else_expr,
                                } => {
                                    ident_or_temp_name(cond).as_deref() == Some(r_name.as_str())
                                        && ident_or_temp_name(then_expr).as_deref()
                                            == Some(r_name.as_str())
                                        && ident_or_temp_name(else_expr).as_deref()
                                            == Some(desc_name.as_str())
                                }
                                _ => false,
                            }
                        }
                    {
                        let sp = mk_stmts_path();
                        let mut cleaves = Vec::with_capacity(4);
                        if opt_dec_temp.is_some() {
                            cleaves.push((sp.clone(), cur));
                        }
                        cleaves.push((sp.clone(), desc_step_idx));
                        cleaves.push((sp.clone(), after_desc));
                        cleaves.push((sp, def_idx));
                        plan.entries.push(DecoratorEntry {
                            cls_name,
                            target: DecoratorTargetKind::Method(DecoratedMemberKey {
                                is_static,
                                name: mname.clone(),
                            }),
                            decorators: vec![dec_expr],
                            consumed_leaves: cleaves,
                            consumed_nodes: Vec::new(),
                            decorate_helper: None,
                        });
                        li = def_idx + 1;
                        continue;
                    }

                    // Sub-case 2b-ii: `after_desc` is the last non-elided leaf and `seq[node_idx + 1]`
                    // is `if (r) Object.defineProperty(target, "m", r)`.
                    if next_non_elided_leaf(leaves, after_desc + 1).is_none()
                        && census.is_local_temp_with_uses(&desc_name, 1)
                        && census.is_local_temp_with_uses(&r_name, 2)
                        && let Some(next_node) = seq.get(node_idx + 1)
                        && match_if_redefine_node(
                            next_node, &r_name, &cls_name, is_static, mname, census,
                        )
                    {
                        let sp = mk_stmts_path();
                        let mut cleaves = Vec::with_capacity(3);
                        if opt_dec_temp.is_some() {
                            cleaves.push((sp.clone(), cur));
                        }
                        cleaves.push((sp.clone(), desc_step_idx));
                        cleaves.push((sp, after_desc));
                        let next_idx = node_idx + 1;
                        consumed_nodes_here.insert(next_idx);
                        plan.consumed_nodes
                            .entry(seq_path.to_vec())
                            .or_default()
                            .insert(next_idx);
                        plan.entries.push(DecoratorEntry {
                            cls_name,
                            target: DecoratorTargetKind::Method(DecoratedMemberKey {
                                is_static,
                                name: mname.clone(),
                            }),
                            decorators: vec![dec_expr],
                            consumed_leaves: cleaves,
                            consumed_nodes: vec![(seq_path.to_vec(), next_idx)],
                            decorate_helper: None,
                        });
                        break;
                    }
                }
            }

            // ── 3. `es2abc` Inline Field Decorator (`P0-3`: strict 3-arg `(target, "prop", void 0)`) ──
            let call_step_idx = opt_dec_temp.as_ref().map_or(cur, |(_, _, ni)| *ni);
            if let Some(Leaf::Raw(Stmt::Expr(Expr::Call {
                callee,
                this: None,
                args,
                kind: CallKind::Direct | CallKind::Dynamic,
            }))) = leaves.get(call_step_idx)
                && args.len() == 3
                && is_undefined_expr(&args[2])
                && let Some((cls_name, is_static)) = parse_decorator_target(&args[0], census)
                && is_valid_active_class(&cls_name)
                && let Expr::Lit(Lit::String(mname)) = &args[1]
                && !mname.is_empty()
            {
                let matched_dec = if let Some((dtemp, dval, _)) = &opt_dec_temp {
                    (ident_or_temp_name(callee).as_deref() == Some(dtemp.as_str())
                        && !is_builtin_or_helper_callee(dval))
                    .then(|| dval.clone())
                } else if !is_builtin_or_helper_callee(callee) {
                    Some((**callee).clone())
                } else {
                    None
                };
                if let Some(dec_expr) = matched_dec {
                    let sp = mk_stmts_path();
                    let mut cleaves = Vec::with_capacity(2);
                    if opt_dec_temp.is_some() {
                        cleaves.push((sp.clone(), cur));
                    }
                    cleaves.push((sp, call_step_idx));
                    plan.entries.push(DecoratorEntry {
                        cls_name,
                        target: DecoratorTargetKind::Field(DecoratedMemberKey {
                            is_static,
                            name: mname.clone(),
                        }),
                        decorators: vec![dec_expr],
                        consumed_leaves: cleaves,
                        consumed_nodes: Vec::new(),
                        decorate_helper: None,
                    });
                    li = call_step_idx + 1;
                    continue;
                }
            }

            // ── 4. `es2abc` Inline Class Decorator ───────────────────────────
            // 4a: Folded `Cls = Dec(Cls) || Cls;` or `Cls = Dec(Cls) ?? Cls;`.
            if let Some((lhs_cls, rhs_val)) =
                leaves.get(call_step_idx).and_then(extract_store_to_binding)
                && is_valid_active_class(&lhs_cls)
                && let Expr::Logical {
                    op: LogicalOp::Or | LogicalOp::Nullish,
                    left,
                    right,
                } = rhs_val
                && ident_or_temp_name(right).as_deref() == Some(lhs_cls.as_str())
                && let Expr::Call {
                    callee,
                    this: None,
                    args,
                    kind: CallKind::Direct | CallKind::Dynamic,
                } = left.as_ref()
                && args.len() == 1
                && ident_or_temp_name(&args[0]).as_deref() == Some(lhs_cls.as_str())
            {
                let matched_dec = if let Some((dtemp, dval, _)) = &opt_dec_temp {
                    (ident_or_temp_name(callee).as_deref() == Some(dtemp.as_str())
                        && !is_builtin_or_helper_callee(dval))
                    .then(|| dval.clone())
                } else if !is_builtin_or_helper_callee(callee) {
                    Some((**callee).clone())
                } else {
                    None
                };
                if let Some(dec_expr) = matched_dec {
                    let sp = mk_stmts_path();
                    let mut cleaves = Vec::with_capacity(2);
                    if opt_dec_temp.is_some() {
                        cleaves.push((sp.clone(), cur));
                    }
                    cleaves.push((sp, call_step_idx));
                    plan.entries.push(DecoratorEntry {
                        cls_name: lhs_cls,
                        target: DecoratorTargetKind::Class,
                        decorators: vec![dec_expr],
                        consumed_leaves: cleaves,
                        consumed_nodes: Vec::new(),
                        decorate_helper: None,
                    });
                    li = call_step_idx + 1;
                    continue;
                }
            }

            // 4b: Unfolded `const r = Dec(Cls); Cls = r ? r : Cls;` (or `if (r) Cls = r`).
            if let Some((r_name, r_rhs)) =
                leaves.get(call_step_idx).and_then(extract_leaf_decl_value)
                && let Expr::Call {
                    callee,
                    this: None,
                    args,
                    kind: CallKind::Direct | CallKind::Dynamic,
                } = r_rhs
                && args.len() == 1
                && let Some(cls_name) = ident_or_temp_name(&args[0])
                && is_ident_name(&cls_name)
                && is_valid_active_class(&cls_name)
            {
                let matched_dec = if let Some((dtemp, dval, _)) = &opt_dec_temp {
                    (ident_or_temp_name(callee).as_deref() == Some(dtemp.as_str())
                        && !is_builtin_or_helper_callee(dval))
                    .then(|| dval.clone())
                } else if !is_builtin_or_helper_callee(callee) {
                    Some((**callee).clone())
                } else {
                    None
                };
                if let Some(dec_expr) = matched_dec {
                    if let Some(assign_idx) = next_non_elided_leaf(leaves, call_step_idx + 1)
                        && (census.is_local_temp_with_uses(&r_name, 1)
                            || census.is_local_temp_with_uses(&r_name, 2))
                        && let Some((lhs_cls, assign_rhs)) =
                            extract_store_to_binding(&leaves[assign_idx])
                        && lhs_cls == cls_name
                        && match assign_rhs {
                            Expr::Logical {
                                op: LogicalOp::Or | LogicalOp::Nullish,
                                left,
                                right,
                            } => {
                                ident_or_temp_name(left).as_deref() == Some(r_name.as_str())
                                    && ident_or_temp_name(right).as_deref()
                                        == Some(cls_name.as_str())
                            }
                            Expr::Conditional {
                                cond,
                                then_expr,
                                else_expr,
                            } => {
                                ident_or_temp_name(cond).as_deref() == Some(r_name.as_str())
                                    && ident_or_temp_name(then_expr).as_deref()
                                        == Some(r_name.as_str())
                                    && ident_or_temp_name(else_expr).as_deref()
                                        == Some(cls_name.as_str())
                            }
                            _ => false,
                        }
                    {
                        let sp = mk_stmts_path();
                        let mut cleaves = Vec::with_capacity(3);
                        if opt_dec_temp.is_some() {
                            cleaves.push((sp.clone(), cur));
                        }
                        cleaves.push((sp.clone(), call_step_idx));
                        cleaves.push((sp, assign_idx));
                        plan.entries.push(DecoratorEntry {
                            cls_name,
                            target: DecoratorTargetKind::Class,
                            decorators: vec![dec_expr],
                            consumed_leaves: cleaves,
                            consumed_nodes: Vec::new(),
                            decorate_helper: None,
                        });
                        li = assign_idx + 1;
                        continue;
                    }

                    if next_non_elided_leaf(leaves, call_step_idx + 1).is_none()
                        && census.is_local_temp_with_uses(&r_name, 2)
                        && let Some(next_node) = seq.get(node_idx + 1)
                        && match_if_reassign_class_node(next_node, &r_name, &cls_name)
                    {
                        let sp = mk_stmts_path();
                        let mut cleaves = Vec::with_capacity(2);
                        if opt_dec_temp.is_some() {
                            cleaves.push((sp.clone(), cur));
                        }
                        cleaves.push((sp, call_step_idx));
                        let next_idx = node_idx + 1;
                        consumed_nodes_here.insert(next_idx);
                        plan.consumed_nodes
                            .entry(seq_path.to_vec())
                            .or_default()
                            .insert(next_idx);
                        plan.entries.push(DecoratorEntry {
                            cls_name,
                            target: DecoratorTargetKind::Class,
                            decorators: vec![dec_expr],
                            consumed_leaves: cleaves,
                            consumed_nodes: vec![(seq_path.to_vec(), next_idx)],
                            decorate_helper: None,
                        });
                        break;
                    }
                }
            }

            // 4c: Void class decorator `Dec(Cls);` / `Dec(args...)(Cls);` when
            // root identifier is in `known_void_class_decorators`.
            if !void_allow.is_empty()
                && let Some(Leaf::Raw(Stmt::Expr(Expr::Call {
                    callee,
                    this: None,
                    args,
                    kind: CallKind::Direct | CallKind::Dynamic,
                }))) = leaves.get(call_step_idx)
                && args.len() == 1
                && let Some(cls_name) = ident_or_temp_name(&args[0])
                && is_ident_name(&cls_name)
                && is_valid_active_class(&cls_name)
            {
                let matched_dec = if let Some((dtemp, dval, _)) = &opt_dec_temp {
                    (ident_or_temp_name(callee).as_deref() == Some(dtemp.as_str()))
                        .then(|| dval.clone())
                } else {
                    Some((**callee).clone())
                };
                if let Some(dec_expr) = matched_dec
                    && let Some(root_id) = decorator_root_ident(&dec_expr)
                    && void_allow.contains(root_id.as_str())
                {
                    let sp = mk_stmts_path();
                    let mut cleaves = Vec::with_capacity(2);
                    if opt_dec_temp.is_some() {
                        cleaves.push((sp.clone(), cur));
                    }
                    cleaves.push((sp, call_step_idx));
                    plan.entries.push(DecoratorEntry {
                        cls_name,
                        target: DecoratorTargetKind::Class,
                        decorators: vec![dec_expr],
                        consumed_leaves: cleaves,
                        consumed_nodes: Vec::new(),
                        decorate_helper: None,
                    });
                    li = call_step_idx + 1;
                    continue;
                }
            }

            // Any non-decorator intervening statement terminates class contiguity (`P1-6`).
            active_cls.clear();
            li = cur + 1;
        }
    }
}
