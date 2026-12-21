//! Cross-arm shared-tail & tree-form duplication, handler-shim terminal
//! tail duplication, and Ramsey (*ICFP* 2022) forward labeled-block merges.

use std::collections::BTreeMap;

use super::*;

pub(in crate::structure) struct CrossArmDup {
    pub(in crate::structure) nodes: Vec<SNode>,
    pub(in crate::structure) stop: DupStop,
    pub(in crate::structure) block_count: usize,
    pub(in crate::structure) blocks: Vec<BlockId>,
}

pub(in crate::structure) struct DupBudget<'a> {
    pub(in crate::structure) visited: &'a mut BTreeSet<BlockId>,
    pub(in crate::structure) dup_order: &'a mut Vec<BlockId>,
    pub(in crate::structure) stmts: &'a mut usize,
}

impl<'m> Ctx<'m> {
    /// The es2abc `if (c) goto shared; else {…}` / short-circuit idiom
    /// leaves a forward edge from one conditional arm into its sibling
    /// (d-P1's `cross_arm_edges`). Such an edge has no structural
    /// action, so emission v1 dropped it (loudly). The fold duplicates
    /// the SHARED TAIL inline at the drop site: the target block's
    /// statements, then any further blocks chained through *recorded
    /// cross-arm edges only*, stopping at a terminal (return/throw) or
    /// at the first non-cross-arm edge, whose destination is reported
    /// to the caller as the rejoin point ([`DupStop::Rejoin`]) — the
    /// caller decides whether its emission context actually falls
    /// through to that block.
    ///
    /// Bounded: ≤ 8 blocks, ≤ 128 statements, never into a loop header,
    /// and never across a try-plan boundary (duplicating protected code
    /// into an unprotected context would change throw behavior).
    /// Conditional mid-tail blocks hand off to the tree form
    /// ([`Ctx::dup_tree`], N76). Returns `None` — the caller keeps the
    /// honest drop — when any bound trips. On success returns the
    /// duplicated nodes, the stop mode, and the block count.
    pub(in crate::structure) fn cross_arm_dup(
        &mut self,
        site: BlockId,
        target: BlockId,
    ) -> Option<CrossArmDup> {
        self.cross_arm_dup_inner(site, target, false)
    }

    pub(in crate::structure) fn cross_arm_dup_inner(
        &mut self,
        site: BlockId,
        target: BlockId,
        dry_run: bool,
    ) -> Option<CrossArmDup> {
        const MAX_BLOCKS: usize = 8;
        const MAX_STMTS: usize = 128;
        let site_plan = self.f_mut().plan_of(site);
        // The walk's universe: when the target enters a sibling ARM
        // region, the whole arm region is the tail (its blocks run
        // exactly on the path being repaired) — the walk follows any
        // in-region edge and stops at the region's exit (N76: the
        // cross-edge-only chain stopped mid-arm at try/S12.14_A15's
        // nested dispatch, whose continuation sat in a sibling arm and
        // was NOT fall-through-reachable). A recorded cross-arm edge
        // OUT of the current region chains into the NEXT arm, whose
        // blocks join the boundary (N76 follow-up: the corpus's
        // unused-ldhole IteratorClose dispatch chains two arms —
        // stopping at the first arm's exit trusted a fall-through that
        // does not exist there). Without an arm region (the
        // short-circuit chains of the d-P4 corpus), the legacy
        // discipline holds: recorded cross-arm edges only.
        let mut boundary = self.arm_region_blocks(target);
        let mut segs: Vec<(Option<usize>, Vec<SNode>)> = Vec::new();
        let mut cur = target;
        let mut visited = BTreeSet::new();
        let mut dup_order: Vec<BlockId> = Vec::new();
        let mut stmts = 0usize;
        let mut stop = None;
        loop {
            if !visited.insert(cur) || visited.len() > MAX_BLOCKS {
                return None;
            }
            dup_order.push(cur);
            if boundary.as_ref().is_some_and(|b| !b.contains(&cur)) {
                return None; // defensive: the walk stays in the arm
            }
            if self.f().loop_headers.contains(&cur) {
                return None;
            }
            let cur_plan = self.f_mut().plan_of(cur);
            let parts = self.block_parts(cur);
            // Try-plan crossing: protectedness is a property of the
            // executed instruction (the PC range), not of the path — a
            // segment whose plan differs from the site's must be
            // wrapped in its own try/catch (below), which is only
            // possible when the segment IS protected (unprotecting is
            // impossible) and, when the site is itself protected, the
            // segment's plan is nested inside the site's (laminar
            // subset) so the physical nesting matches reality — OR when
            // an unprotected segment duplicated into a protected site
            // contains exclusively non-throwing phi/literal/elided ops
            // (where over-protection is impossible, matching `d-P5`).
            if cur_plan != site_plan {
                if self.frames.len() > 16 {
                    return None;
                }
                let ok = match (site_plan, cur_plan) {
                    (None, Some(_)) => true,
                    (Some(q), Some(p)) => {
                        let (pp, qq) = (&self.f().plans[p].protected, &self.f().plans[q].protected);
                        pp.is_subset(qq)
                    }
                    (Some(_), None) => {
                        matches!(parts.term, Term::None | Term::Branch(_))
                            && parts.main.iter().all(|s| {
                                matches!(
                                    s,
                                    Stmt::PhiDecl { .. }
                                        | Stmt::PhiAssign {
                                            value: Expr::Lit(_)
                                                | Expr::Ident(_)
                                                | Expr::Temp { .. },
                                            ..
                                        }
                                        | Stmt::Elided { .. }
                                        | Stmt::Declare {
                                            value: Expr::Lit(_),
                                            ..
                                        }
                                ) && !matches!(
                                    s,
                                    Stmt::PhiAssign {
                                        value: Expr::Ident(id),
                                        ..
                                    } if !self.safe_idents.contains(id)
                                )
                            })
                    }
                    _ => false,
                };
                if !ok {
                    return None;
                }
            }
            stmts += parts.main.len() + parts.phi.len();
            if stmts > MAX_STMTS {
                return None;
            }
            let mut blk: Vec<SNode> = Vec::new();
            let term = match parts.term {
                Term::None => {
                    // Terminal (return/throw) or no out-edge.
                    self.push_main_phi(&mut blk, &parts.main, &parts.phi);
                    stop = Some(DupStop::Terminal);
                    None
                }
                Term::Switch { .. } => return None,
                Term::Branch(dest) => {
                    self.push_main_phi(&mut blk, &parts.main, &parts.phi);
                    let in_boundary = boundary.as_ref().is_some_and(|b| b.contains(&dest));
                    let is_cross = self.f().cross_arm.contains(&(cur, dest));
                    if in_boundary || is_cross {
                        if !in_boundary {
                            // Chaining into the NEXT arm through a
                            // recorded cross edge: its region joins the
                            // boundary (a bare target at least).
                            let extra = self
                                .arm_region_blocks(dest)
                                .unwrap_or_else(|| BTreeSet::from([dest]));
                            boundary = match boundary {
                                Some(mut b) => {
                                    b.extend(extra);
                                    Some(b)
                                }
                                None => Some(extra),
                            };
                        }
                        // The arm region's content continues — keep
                        // walking (its blocks run on this path).
                        Some(Some(dest))
                    } else {
                        // The tail rejoins the structural flow at
                        // `dest`; the caller checks its context falls
                        // through there.
                        stop = Some(DupStop::Rejoin(dest));
                        None
                    }
                }
                // A conditional mid-tail: switch to the tree form —
                // the nested dispatch duplicates as a nested `if/else`
                // (N76, try/S12.14_A15's finally-dispatch epilogue).
                // Only with a trivial plan prefix: the tree form keeps
                // the site's plan uniform (no segment wrapping).
                Term::Cond(cond, t, f) => {
                    if segs.len() > 1 || cur_plan != site_plan {
                        return None;
                    }
                    let Some(boundary) = boundary.clone() else {
                        // No arm region: the legacy walk never enters a
                        // conditional (it stops at the first ordinary
                        // edge), so this is unreachable — bail anyway.
                        return None;
                    };
                    // `cur`'s prologue was already accounted by the
                    // linear walk above; the tree walk owns the rest.
                    let (cond, t, f) = (cond.clone(), t, f);
                    let mut tree_nodes: Vec<SNode> = Vec::new();
                    let (phi_t, phi_f, rest) = Self::partition_phi(&parts.phi, t, f);
                    self.push_main_phi(&mut tree_nodes, &parts.main, &rest);
                    let local_stop = self.tail_merge(t, f, &boundary, None);
                    let mut walk_arm = |entry: BlockId,
                                        phi: Vec<Stmt>,
                                        budget: &mut DupBudget<'_>|
                     -> Option<(Vec<SNode>, DupStop)> {
                        let mut head: Vec<SNode> = Vec::new();
                        Self::push_stmts(&mut head, Self::stmts_leaves(&phi));
                        if Some(entry) == local_stop {
                            return Some((head, DupStop::Rejoin(entry)));
                        }
                        let (mut nodes, stop) =
                            self.dup_tree(entry, &boundary, local_stop, budget, 1)?;
                        head.append(&mut nodes);
                        Some((head, stop))
                    };
                    let mut budget = DupBudget {
                        visited: &mut visited,
                        dup_order: &mut dup_order,
                        stmts: &mut stmts,
                    };
                    let (then, then_stop) = walk_arm(t, phi_t, &mut budget)?;
                    let (otherwise, else_stop) = walk_arm(f, phi_f, &mut budget)?;
                    let cont = match (then_stop, else_stop) {
                        (DupStop::Terminal, DupStop::Terminal) => None,
                        (DupStop::Rejoin(a), DupStop::Rejoin(b)) if a == b => Some(a),
                        (DupStop::Terminal, DupStop::Rejoin(b)) => Some(b),
                        (DupStop::Rejoin(a), DupStop::Terminal) => Some(a),
                        _ => return None,
                    };
                    tree_nodes.push(SNode::If {
                        cond: cond.clone(),
                        then,
                        otherwise,
                    });
                    let tree_stop = match cont {
                        None => DupStop::Terminal,
                        Some(m) => {
                            let (mut tail, stop) =
                                self.dup_tree(m, &boundary, None, &mut budget, 0)?;
                            tree_nodes.append(&mut tail);
                            stop
                        }
                    };
                    match segs.last_mut() {
                        Some((_, nodes)) => nodes.append(&mut tree_nodes),
                        _ => segs.push((site_plan, tree_nodes)),
                    }
                    stop = Some(tree_stop);
                    break;
                }
            };
            // Append the block's nodes to the current plan segment.
            match segs.last_mut() {
                Some((p, nodes)) if *p == cur_plan => nodes.append(&mut blk),
                _ => segs.push((cur_plan, blk)),
            }
            match term {
                Some(Some(dest)) => {
                    cur = dest;
                }
                Some(None) => unreachable!(),
                None => break,
            }
        }
        let Some(stop) = stop else {
            unreachable!("the dup walk only breaks after setting `stop`")
        };
        if dry_run {
            return Some(CrossArmDup {
                nodes: Vec::new(),
                stop,
                block_count: visited.len(),
                blocks: dup_order,
            });
        }
        // Assemble: segments whose plan differs from the site's get
        // their own try/catch wrapper (catch clauses are populated iteratively
        // on `Ctx::run_emit_tasks` via `deferred_try_catches` — zero recursion).
        let mut out: Vec<SNode> = Vec::new();
        for (plan, nodes) in segs {
            if plan != site_plan
                && let Some(p) = plan
            {
                let handlers = self.f().plans[p].handlers.clone();
                let p_region = self.f().plans[p].region;
                let wraps = {
                    let w = self.f_mut().wrap_counts.entry(p).or_insert(0);
                    *w += 1;
                    *w
                };
                if wraps > 1 {
                    self.stats.try_splits += 1;
                }
                self.stats.try_catches += 1;
                let tok = self.deferred_try_counter;
                self.deferred_try_counter += 1;
                self.deferred_try_catches.push(DeferredTryCatch {
                    tok,
                    p_region,
                    entries: DeferredCatchEntries::Handlers(handlers),
                    wraps,
                });
                out.push(SNode::Try {
                    body: nodes,
                    catches: Vec::new(),
                    note: Some(deferred_try_marker(tok)),
                    finally: None,
                });
            } else {
                out.extend(nodes);
            }
        }
        Some(CrossArmDup {
            nodes: out,
            stop,
            block_count: visited.len(),
            blocks: dup_order,
        })
    }

    /// The block set of the tightest conditional ARM whose
    /// first-executed block is `entry` — the sibling-arm content a
    /// cross-arm edge jumps into. The tree-form tail duplication stays
    /// inside this boundary: it is exactly the content the sibling arm
    /// would have run. (Leaf `Block` nodes with the same entry are NOT
    /// arms; without one the edge's tail is not region-bounded and the
    /// caller keeps the legacy cross-edge-chain walk.)
    pub(in crate::structure) fn arm_region_blocks(
        &mut self,
        entry: BlockId,
    ) -> Option<BTreeSet<BlockId>> {
        let mut best: Option<BTreeSet<BlockId>> = None;
        for id in 0..self.f().tree.nodes().len() {
            let id = RegionId(id as u32);
            let children: Vec<RegionId> = match self.f().node(id) {
                RegionNode::If {
                    then, otherwise, ..
                } => [*then, *otherwise].into_iter().flatten().collect(),
                RegionNode::Switch { arms, .. } => arms.iter().map(|&(_, r)| r).collect(),
                _ => Vec::new(),
            };
            for child in children {
                if self.entry_of(child) != Follow::Entry(entry) {
                    continue;
                }
                let blocks = self.f_mut().node_blocks(child);
                if best.as_ref().is_none_or(|b| blocks.len() < b.len()) {
                    best = Some(blocks);
                }
            }
        }
        best
    }

    /// The merge of a conditional tail's arms within `boundary`: the
    /// earliest block reachable from both — an intersection member not
    /// reachable from any OTHER intersection member. `None` when the
    /// arms never reconverge inside the boundary (both must then be
    /// terminal). `stop_at` (an enclosing merge) is excluded: arms stop
    /// there, they do not merge there.
    pub(in crate::structure) fn tail_merge(
        &self,
        t: BlockId,
        f: BlockId,
        boundary: &BTreeSet<BlockId>,
        stop_at: Option<BlockId>,
    ) -> Option<BlockId> {
        let reach = |from: BlockId| {
            let mut seen = BTreeSet::from([from]);
            let mut queue = std::collections::VecDeque::from([from]);
            while let Some(b) = queue.pop_front() {
                if Some(b) == stop_at {
                    continue; // do not expand past the enclosing merge
                }
                for s in block_succs(self.module, b) {
                    if boundary.contains(&s) && Some(s) != stop_at && seen.insert(s) {
                        queue.push_back(s);
                    }
                }
                if seen.len() > 32 {
                    break; // bounded: the tree dup's own budget guards
                }
            }
            seen
        };
        let rt = reach(t);
        let rf = reach(f);
        let inter: Vec<BlockId> = rt.intersection(&rf).copied().collect();
        inter
            .iter()
            .copied()
            .find(|&m| inter.iter().all(|&x| x == m || !reach(x).contains(&m)))
    }

    /// The tree form of the tail duplication (N76): a shared tail whose
    /// head is CONDITIONAL (the es2abc nested dispatch — test262
    /// try/S12.14_A15's finally-dispatch epilogue) duplicates as a
    /// nested `if/else`. Each arm is walked until it terminates
    /// (throw/return — no fall-through) or reaches its merge block (the
    /// walk then continues once after the `if`); `stop_at` is an
    /// ENCLOSING merge whose content belongs to the caller — reaching
    /// it stops the walk with [`DupStop::Rejoin`] without emitting it.
    /// Every block must stay inside the sibling arm's region
    /// (`boundary`) and share the site's plan; budgets are shared
    /// across the whole tree via `visited`/`stmts`.
    pub(in crate::structure) fn dup_tree(
        &mut self,
        root_cur: BlockId,
        boundary: &BTreeSet<BlockId>,
        root_stop_at: Option<BlockId>,
        budget: &mut DupBudget<'_>,
        root_depth: usize,
    ) -> Option<(Vec<SNode>, DupStop)> {
        enum DupTask {
            Visit {
                cur: BlockId,
                stop_at: Option<BlockId>,
                depth: usize,
            },
            AfterBranchTail,
            AfterThen {
                cond: Expr,
                main: Vec<Stmt>,
                rest: Vec<Stmt>,
                f: BlockId,
                phi_f: Vec<Stmt>,
                local_stop: Option<BlockId>,
                stop_at: Option<BlockId>,
                depth: usize,
            },
            AfterElse {
                cond: Expr,
                main: Vec<Stmt>,
                rest: Vec<Stmt>,
                then: Vec<SNode>,
                then_stop: DupStop,
                stop_at: Option<BlockId>,
                depth: usize,
            },
            AfterMergeTail,
        }
        const MAX_BLOCKS: usize = 12;
        const MAX_STMTS: usize = 128;
        const MAX_DEPTH: usize = 3;

        let mut tasks: Vec<DupTask> = vec![DupTask::Visit {
            cur: root_cur,
            stop_at: root_stop_at,
            depth: root_depth,
        }];
        let mut results: Vec<(Vec<SNode>, DupStop)> = Vec::new();

        while let Some(task) = tasks.pop() {
            match task {
                DupTask::Visit {
                    cur,
                    stop_at,
                    depth,
                } => {
                    if depth > MAX_DEPTH {
                        return None;
                    }
                    if !budget.visited.insert(cur) || budget.visited.len() > MAX_BLOCKS {
                        return None;
                    }
                    budget.dup_order.push(cur);
                    if self.f().loop_headers.contains(&cur) {
                        return None;
                    }
                    if !boundary.contains(&cur) {
                        return None;
                    }
                    let parts = self.block_parts(cur);
                    *budget.stmts += parts.main.len() + parts.phi.len();
                    if *budget.stmts > MAX_STMTS {
                        return None;
                    }
                    match parts.term {
                        Term::Switch { .. } => return None,
                        Term::None => {
                            let last = parts
                                .main
                                .iter()
                                .rposition(|s| !matches!(s, Stmt::Unreachable));
                            match last {
                                Some(i)
                                    if matches!(
                                        parts.main[i],
                                        Stmt::Return(_) | Stmt::Throw(_)
                                    ) => {}
                                _ => return None,
                            }
                            let mut blk = Vec::new();
                            self.push_main_phi(&mut blk, &parts.main, &parts.phi);
                            results.push((blk, DupStop::Terminal));
                        }
                        Term::Branch(d) => {
                            let mut blk: Vec<SNode> = Vec::new();
                            self.push_main_phi(&mut blk, &parts.main, &parts.phi);
                            if Some(d) == stop_at || !boundary.contains(&d) {
                                results.push((blk, DupStop::Rejoin(d)));
                            } else {
                                results.push((blk, DupStop::Terminal));
                                tasks.push(DupTask::AfterBranchTail);
                                tasks.push(DupTask::Visit {
                                    cur: d,
                                    stop_at,
                                    depth,
                                });
                            }
                        }
                        Term::Cond(cond, t, f) => {
                            let (phi_t, phi_f, rest) = Self::partition_phi(&parts.phi, t, f);
                            let merge = self.tail_merge(t, f, boundary, stop_at);
                            let local_stop = merge.or(stop_at);
                            let mut head_t: Vec<SNode> = Vec::new();
                            Self::push_stmts(&mut head_t, Self::stmts_leaves(&phi_t));
                            tasks.push(DupTask::AfterThen {
                                cond,
                                main: parts.main,
                                rest,
                                f,
                                phi_f,
                                local_stop,
                                stop_at,
                                depth,
                            });
                            if Some(t) == local_stop {
                                results.push((head_t, DupStop::Rejoin(t)));
                            } else {
                                results.push((head_t, DupStop::Terminal));
                                tasks.push(DupTask::AfterBranchTail);
                                tasks.push(DupTask::Visit {
                                    cur: t,
                                    stop_at: local_stop,
                                    depth: depth + 1,
                                });
                            }
                        }
                    }
                }
                DupTask::AfterBranchTail | DupTask::AfterMergeTail => {
                    let (mut tail, stop) = results.pop()?;
                    let (mut head, _) = results.pop()?;
                    head.append(&mut tail);
                    results.push((head, stop));
                }
                DupTask::AfterThen {
                    cond,
                    main,
                    rest,
                    f,
                    phi_f,
                    local_stop,
                    stop_at,
                    depth,
                } => {
                    let (then, then_stop) = results.pop()?;
                    let mut head_f: Vec<SNode> = Vec::new();
                    Self::push_stmts(&mut head_f, Self::stmts_leaves(&phi_f));
                    tasks.push(DupTask::AfterElse {
                        cond,
                        main,
                        rest,
                        then,
                        then_stop,
                        stop_at,
                        depth,
                    });
                    if Some(f) == local_stop {
                        results.push((head_f, DupStop::Rejoin(f)));
                    } else {
                        results.push((head_f, DupStop::Terminal));
                        tasks.push(DupTask::AfterBranchTail);
                        tasks.push(DupTask::Visit {
                            cur: f,
                            stop_at: local_stop,
                            depth: depth + 1,
                        });
                    }
                }
                DupTask::AfterElse {
                    cond,
                    main,
                    rest,
                    then,
                    then_stop,
                    stop_at,
                    depth,
                } => {
                    let (otherwise, else_stop) = results.pop()?;
                    let cont = match (then_stop, else_stop) {
                        (DupStop::Terminal, DupStop::Terminal) => None,
                        (DupStop::Rejoin(a), DupStop::Rejoin(b)) if a == b => Some(a),
                        (DupStop::Terminal, DupStop::Rejoin(b)) => Some(b),
                        (DupStop::Rejoin(a), DupStop::Terminal) => Some(a),
                        _ => return None,
                    };
                    let mut nodes: Vec<SNode> = Vec::new();
                    self.push_main_phi(&mut nodes, &main, &rest);
                    nodes.push(SNode::If {
                        cond,
                        then,
                        otherwise,
                    });
                    match cont {
                        None => results.push((nodes, DupStop::Terminal)),
                        Some(r) if Some(r) == stop_at => results.push((nodes, DupStop::Rejoin(r))),
                        Some(m) => {
                            results.push((nodes, DupStop::Terminal));
                            tasks.push(DupTask::AfterMergeTail);
                            tasks.push(DupTask::Visit {
                                cur: m,
                                stop_at,
                                depth,
                            });
                        }
                    }
                }
            }
        }
        results.pop()
    }

    /// Whether a duplicated tail stopping at `stop` is correct in an
    /// emission context whose structural continuation is `follow`:
    /// terminal tails are always safe (they never fall through);
    /// rejoining tails must land exactly on the continuation (or the
    /// ancestor tail, where fall-through is definitionally correct).
    pub(in crate::structure) fn dup_ok_for_follow(stop: DupStop, follow: Follow) -> bool {
        match stop {
            DupStop::Terminal => !matches!(follow, Follow::Unknown | Follow::Irreducible(_)),
            DupStop::Rejoin(dest) => match follow {
                Follow::Entry(e) => e == dest,
                Follow::Tail => true,
                Follow::Irreducible(_) | Follow::Unknown => false,
            },
        }
    }

    pub(in crate::structure) fn if_arms_have_nested_cross_edge(
        &mut self,
        head: BlockId,
        then_r: Option<RegionId>,
        else_r: Option<RegionId>,
    ) -> bool {
        for r in [then_r, else_r].into_iter().flatten() {
            let blocks = self.f_mut().node_blocks(r);
            if self
                .f()
                .cross_arm
                .iter()
                .any(|&(u, _)| u != head && blocks.contains(&u))
            {
                return true;
            }
        }
        false
    }

    /// Fold attempt at one dropped edge `site → target` for a context
    /// whose continuation is `follow`: duplicate the shared tail when
    /// the walk succeeds AND its rejoin matches the continuation (or an
    /// active enclosing `If`-join scope reachable via labeled `break`).
    pub(in crate::structure) fn try_cross_arm_fold(
        &mut self,
        site: BlockId,
        target: BlockId,
        follow: Follow,
    ) -> Option<Vec<SNode>> {
        let CrossArmDup {
            mut nodes,
            stop,
            block_count: nblocks,
            blocks: dup_blocks,
        } = self.cross_arm_dup(site, target)?;
        if !Self::dup_ok_for_follow(stop, follow) {
            let DupStop::Rejoin(dest) = stop else {
                return None;
            };
            if self
                .f()
                .arm_bodies
                .last()
                .is_some_and(|ab| !ab.slice.contains(&dest))
            {
                return None;
            };
            let (_, label) = self
                .f()
                .if_join_scopes
                .iter()
                .rev()
                .find(|(b, _)| *b == dest)
                .cloned()?;
            if !nodes.last().is_some_and(is_terminal_node) {
                nodes.push(SNode::Break { label: Some(label) });
            }
        }
        self.stats.cross_arm_folds += 1;
        self.stats.cross_arm_dup_blocks += nblocks;
        self.folded_xarms.insert((site, target));
        self.emitted_blocks.extend(dup_blocks);
        Some(nodes)
    }

    /// Handler-shim cut-edge tail duplication (N76). A handler
    /// sub-CFG's Normal edge leaving the shim's block set targets the
    /// try's continuation in the MAIN universe. Falling out of the
    /// catch clause reaches it only when the enclosing emission placed
    /// the continuation right after the try/catch (the d-P5 join
    /// hoist); when the region tree buried the continuation in a
    /// sibling conditional arm (a terminal sibling poisons the
    /// post-dominator merge), the fall-out lands at the end of the
    /// enclosing construct instead and the path silently returns
    /// `undefined` (test262 try/S12.14_A15's `SwitchTest3` — the
    /// finally's `break` path must still reach `return result`).
    ///
    /// Duplicate the target's tail inline when it is small, acyclic,
    /// try-plan-clean in the main frame, and ends in a terminal
    /// (return/throw) — the same finally-style duplication es2abc
    /// itself uses. Returns `None` (keep the structural fall-out) when
    /// any bound trips or the tail rejoins live control flow (then the
    /// enclosing emission may still route to it).
    pub(in crate::structure) fn shim_tail_dup(
        &mut self,
        target: BlockId,
    ) -> Option<(Vec<SNode>, usize)> {
        let h = self.f().shim_of?;
        let shim_uniq = self.f().shim_uniq;
        let set = if shim_uniq {
            self.uniq_sets.get(&h).cloned()
        } else {
            self.shim_sets.get(&h).cloned()
        }?;
        if self.hoist_rejoins.contains(&target) || self.verified_fallout.contains(&target) {
            return None;
        }
        self.shim_tail_dup_for_set(&set, target, false)
    }

    fn shim_tail_dup_for_set(
        &mut self,
        set: &BTreeSet<BlockId>,
        target: BlockId,
        dry_run: bool,
    ) -> Option<(Vec<SNode>, usize)> {
        const MAX_BLOCKS: usize = 8;
        const MAX_STMTS: usize = 64;
        macro_rules! bail {
            ($why:expr) => {{
                let _ = $why;
                return None;
            }};
        }
        if set.contains(&target) {
            bail!("target in set");
        }
        let mut out: Vec<SNode> = Vec::new();
        let mut cur = target;
        let mut visited = BTreeSet::new();
        let mut dup_order: Vec<BlockId> = Vec::new();
        let mut stmts = 0usize;
        loop {
            if !visited.insert(cur) || visited.len() > MAX_BLOCKS {
                bail!("cycle/budget");
            }
            dup_order.push(cur);
            // Never duplicate into a loop (either frame's view)…
            if self.f().loop_headers.contains(&cur) || self.frames[0].loop_headers.contains(&cur) {
                bail!("loop header");
            }
            // …and never duplicate a block protected by a main-frame
            // try plan: its throw routing is a PC-range property the
            // duplication cannot reproduce.
            if self
                .frames
                .first_mut()
                .is_some_and(|rf| rf.plan_of(cur).is_some())
            {
                bail!("protected in main frame");
            }
            let parts = self.block_parts(cur);
            stmts += parts.main.len() + parts.phi.len();
            if stmts > MAX_STMTS {
                bail!("stmt budget");
            }
            match &parts.term {
                Term::None => {
                    // Terminal only when the block really returns or
                    // throws (a plain fall-off end would silently
                    // truncate the path).
                    let last = parts
                        .main
                        .iter()
                        .rposition(|s| !matches!(s, Stmt::Unreachable));
                    match last {
                        Some(i) if matches!(parts.main[i], Stmt::Return(_) | Stmt::Throw(_)) => {}
                        _ => bail!("not terminal"),
                    }
                    if !dry_run {
                        self.push_main_phi(&mut out, &parts.main, &parts.phi);
                        self.stats.handler_tail_dups += 1;
                        self.stats.handler_tail_dup_blocks += visited.len();
                        self.emitted_blocks.extend(dup_order);
                    }
                    return Some((out, visited.len()));
                }
                Term::Branch(d) => {
                    if set.contains(d) {
                        bail!("re-enters handler set");
                    }
                    if !dry_run {
                        self.push_main_phi(&mut out, &parts.main, &parts.phi);
                    }
                    cur = *d;
                }
                // A conditional or switch mid-tail is beyond this fold (the same
                // bound as the cross-arm fold).
                Term::Cond(..) | Term::Switch { .. } => bail!("conditional mid-tail"),
            }
        }
    }

    /// Non-Ramsey action check used by `try_run_fold`: speculative Ramsey
    /// scopes allow small plain `if` runs to fold inline without labels.
    pub(in crate::structure) fn edge_has_non_ramsey_action(
        &self,
        from: BlockId,
        to: BlockId,
    ) -> bool {
        self.edge_enters_irreducible(from, to).is_some()
            || self
                .f()
                .arm_scopes
                .iter()
                .any(|s| s.entry == to && !s.ramsey)
            || self
                .f()
                .arm_bodies
                .last()
                .is_some_and(|ab| !ab.slice.contains(&to))
            || self.shim_edge_loop_break_idx(to).is_some()
            || matches!(
                self.f().eclass.get(&(from, to)),
                Some(EdgeClass::Break { .. } | EdgeClass::Continue { .. })
            )
    }

    /// Whether the edge `from → to` forces a terminator action (a
    /// labeled/unlabeled break/continue, an alternates-arm jump, or an
    /// irreducible state-variable entry) — the pure counterpart of
    /// [`Ctx::edge_action`] (no stats).
    pub(in crate::structure) fn edge_has_action(&self, from: BlockId, to: BlockId) -> bool {
        self.edge_enters_irreducible(from, to).is_some()
            || self.f().arm_scopes.iter().any(|s| s.entry == to)
            || self
                .f()
                .arm_bodies
                .last()
                .is_some_and(|ab| !ab.slice.contains(&to))
            || self.shim_edge_loop_break_idx(to).is_some()
            || matches!(
                self.f().eclass.get(&(from, to)),
                Some(EdgeClass::Break { .. } | EdgeClass::Continue { .. })
            )
    }

    /// Whether `from → to` already carries a structural transfer that leaves
    /// `internal_blocks` to `to` (excluding `EdgeClass::Break` edges whose
    /// target loop header lies inside `internal_blocks`, since breaking an
    /// internal loop lands inside or right after that loop rather than
    /// routing to a sibling arm or forward sequence target).
    pub(in crate::structure) fn edge_has_external_action(
        &self,
        from: BlockId,
        to: BlockId,
        internal_blocks: &BTreeSet<BlockId>,
    ) -> bool {
        self.edge_enters_irreducible(from, to).is_some()
            || self.f().arm_scopes.iter().any(|s| s.entry == to)
            || self
                .f()
                .arm_bodies
                .last()
                .is_some_and(|ab| !ab.slice.contains(&to))
            || self.shim_edge_loop_break_idx(to).is_some()
            || match self.f().eclass.get(&(from, to)) {
                Some(EdgeClass::Continue { .. }) => true,
                Some(EdgeClass::Break { header, .. }) => !internal_blocks.contains(header),
                _ => false,
            }
    }

    fn edge_is_internal_loop_break(
        &self,
        from: BlockId,
        to: BlockId,
        internal_blocks: &BTreeSet<BlockId>,
    ) -> bool {
        matches!(
            self.f().eclass.get(&(from, to)),
            Some(EdgeClass::Break { header, .. }) if internal_blocks.contains(header)
        )
    }

    /// Push a speculative Ramsey scope for `tgt` onto the active [`Frame`] and
    /// return `(label, inner_follow, is_irr)`.
    pub(in crate::structure) fn open_ramsey_scope(
        &mut self,
        tgt: RamseyTarget,
    ) -> (String, Follow, bool) {
        self.open_ramsey_scope_with_fallthrough(tgt, true)
    }

    pub(in crate::structure) fn open_ramsey_scope_with_fallthrough(
        &mut self,
        tgt: RamseyTarget,
        fallthrough_ok: bool,
    ) -> (String, Follow, bool) {
        match tgt {
            RamseyTarget::Block(m) => {
                let label = format!("L${}", m.index());
                self.f_mut().arm_scopes.push(ArmScope {
                    entry: m,
                    label: label.clone(),
                    fallthrough_ok,
                    ramsey: true,
                });
                (label, Follow::Entry(m), false)
            }
            RamseyTarget::Irreducible(irr_id) => {
                let label = self
                    .f()
                    .irr_plans
                    .get(&irr_id)
                    .map(|p| p.entry_label.clone())
                    .unwrap_or_else(|| format!("L$irr{}", irr_id.0));
                self.f_mut().irr_scopes.push(IrrScope {
                    irr_id,
                    label: label.clone(),
                });
                (label, Follow::Irreducible(irr_id), true)
            }
        }
    }

    fn ramsey_target_at(
        &mut self,
        slice: &[RegionId],
        off: usize,
        active: Option<usize>,
        follow: Follow,
    ) -> Option<RamseyTarget> {
        self.ramsey_target_at_with_plan(slice, off, active, follow, None)
    }

    fn ramsey_target_at_with_plan(
        &mut self,
        slice: &[RegionId],
        off: usize,
        active: Option<usize>,
        follow: Follow,
        allow_same_plan: Option<usize>,
    ) -> Option<RamseyTarget> {
        let fl = if off < slice.len() {
            if self
                .f()
                .cut_defer
                .as_ref()
                .is_some_and(|cd| cd.ids.contains(&slice[off]))
            {
                return None;
            }
            if let Cov::Uniform(Some(p)) = self.f_mut().cov(slice[off - 1])
                && Some(p) != active
                && Some(p) != allow_same_plan
                && self.f_mut().cov(slice[off]) == Cov::Uniform(Some(p))
            {
                return None;
            }
            self.entry_of(slice[off])
        } else {
            follow
        };
        match fl {
            Follow::Entry(m) => {
                if self.f().arm_scopes.iter().any(|s| s.entry == m) {
                    return None;
                }
                if self.f().shim_of.is_some()
                    && self.frame_shim_set().is_some_and(|s| !s.contains(&m))
                    && !self.verified_fallout.contains(&m)
                    && !self.hoist_rejoins.contains(&m)
                {
                    return None;
                }
                if self
                    .f()
                    .arm_bodies
                    .last()
                    .is_some_and(|ab| !ab.slice.contains(&m))
                {
                    return None;
                }
                Some(RamseyTarget::Block(m))
            }
            Follow::Irreducible(irr_id) => {
                if self.f().irr_scopes.iter().any(|s| s.irr_id == irr_id) {
                    return None;
                }
                let irr_blocks = self.f_mut().node_blocks(irr_id);
                if self
                    .f()
                    .arm_bodies
                    .last()
                    .is_some_and(|ab| !irr_blocks.is_subset(&ab.slice))
                {
                    return None;
                }
                Some(RamseyTarget::Irreducible(irr_id))
            }
            Follow::Tail | Follow::Unknown => None,
        }
    }

    fn blocks_jump_to_ramsey_target(
        &mut self,
        src_blocks: &BTreeSet<BlockId>,
        tgt: RamseyTarget,
    ) -> bool {
        match tgt {
            RamseyTarget::Block(m) => {
                for &u in src_blocks {
                    if self.edge_has_external_action(u, m, src_blocks) {
                        continue;
                    }
                    let parts = self.block_parts(u);
                    let hits_m = match parts.term {
                        Term::Branch(d) => d == m,
                        Term::Cond(_, t, f) => t == m || f == m,
                        Term::Switch {
                            cases,
                            default_dest,
                            ..
                        } => default_dest == m || cases.iter().any(|(_, t)| *t == m),
                        Term::None => false,
                    };
                    if !hits_m {
                        continue;
                    }
                    if !self.edge_is_internal_loop_break(u, m, src_blocks)
                        && self.f().cross_arm.contains(&(u, m))
                        && self
                            .cross_arm_dup_inner(u, m, true)
                            .is_some_and(|res| Self::dup_ok_for_follow(res.stop, Follow::Entry(m)))
                    {
                        continue;
                    }
                    return true;
                }
                false
            }
            RamseyTarget::Irreducible(irr_id) => {
                for &u in src_blocks {
                    if self.f().irr_of_block.get(&u) == Some(&irr_id) {
                        continue;
                    }
                    let parts = self.block_parts(u);
                    let hits_irr = match parts.term {
                        Term::Branch(d) => self.f().irr_of_block.get(&d) == Some(&irr_id),
                        Term::Cond(_, t, f) => {
                            self.f().irr_of_block.get(&t) == Some(&irr_id)
                                || self.f().irr_of_block.get(&f) == Some(&irr_id)
                        }
                        Term::Switch {
                            cases,
                            default_dest,
                            ..
                        } => {
                            self.f().irr_of_block.get(&default_dest) == Some(&irr_id)
                                || cases
                                    .iter()
                                    .any(|(_, t)| self.f().irr_of_block.get(t) == Some(&irr_id))
                        }
                        Term::None => false,
                    };
                    if hits_irr {
                        return true;
                    }
                }
                false
            }
        }
    }

    /// Find the furthest forward merge `tgt` (`off >= 2`, skipping at least
    /// `slice[1]`) needed by `slice[0]` (closed upward over any further jumps
    /// out of `slice[1..off]` so nested Ramsey scopes stay strictly laminar).
    pub(in crate::structure) fn find_ramsey_forward_merge(
        &mut self,
        slice: &[RegionId],
        active: Option<usize>,
        follow: Follow,
    ) -> Option<(usize, RamseyTarget)> {
        if slice.len() < 2 {
            return None;
        }
        if self.f_mut().cov(slice[0]) != Cov::Uniform(active) {
            return None;
        }
        let src_blocks = self.f_mut().node_blocks(slice[0]);
        let mut best: Option<(usize, RamseyTarget)> = None;
        for off in (2..=slice.len()).rev() {
            let Some(tgt) = self.ramsey_target_at(slice, off, active, follow) else {
                continue;
            };
            if self.blocks_jump_to_ramsey_target(&src_blocks, tgt) {
                best = Some((off, tgt));
                break;
            }
        }
        let (mut reach_off, mut reach_tgt) = best?;

        // Laminar prefix closure: if `slice[0]` opens a scope over `slice[0..reach_off]`
        // and some `slice[k]` (`1 <= k < reach_off`) jumps even further forward to
        // `off2 > reach_off`, open the outer `off2` scope first so `slice[k]`'s
        // forward target is never stranded outside `slice[0..reach_off]`.
        let mut scan = 1usize;
        while scan < reach_off {
            let mid_blocks = self.f_mut().node_blocks(slice[scan]);
            for off2 in (reach_off + 1..=slice.len()).rev() {
                let Some(tgt2) = self.ramsey_target_at(slice, off2, active, follow) else {
                    continue;
                };
                if self.blocks_jump_to_ramsey_target(&mid_blocks, tgt2) {
                    reach_off = off2;
                    reach_tgt = tgt2;
                    break;
                }
            }
            scan += 1;
        }

        Some((reach_off, reach_tgt))
    }

    /// Collect handlers of all non-`active` `TryPlan`s whose protected block set
    /// intersects `outer_blocks`, looking up pre-indexed `Frame::plans_covering_block`
    /// and deduplicating handlers in deterministic ascending plan order (`#147`).
    fn collect_overlapping_plan_handlers(
        &mut self,
        outer_blocks: &BTreeSet<BlockId>,
        active: Option<usize>,
    ) -> Vec<BlockId> {
        let mut overlapping_plans: BTreeSet<usize> = BTreeSet::new();
        for &b in outer_blocks {
            for &p in self.f_mut().plans_covering_block(b) {
                if Some(p) != active {
                    overlapping_plans.insert(p);
                }
            }
        }
        if overlapping_plans.is_empty() {
            return Vec::new();
        }
        let mut seen_handlers: BTreeSet<BlockId> = BTreeSet::new();
        let mut candidate_handlers: Vec<BlockId> = Vec::new();
        for p in overlapping_plans {
            for &h in &self.f().plans[p].handlers {
                if seen_handlers.insert(h) {
                    candidate_handlers.push(h);
                }
            }
        }
        candidate_handlers
    }

    /// Precompute `ramsey_target_at_with_plan` once over `start_off..=slice.len()`
    /// and close `(reach_off, reach_tgt)` upward over `slice[1..reach_off]` in
    /// `O(slice.len() + |scanned_blocks|)` time (`#147`).
    fn close_handler_ramsey_reach(
        &mut self,
        slice: &[RegionId],
        start_off: usize,
        active: Option<usize>,
        follow: Follow,
        head_plan: Option<usize>,
        forward_cuts: &BTreeSet<BlockId>,
    ) -> Option<(usize, RamseyTarget)> {
        if start_off > slice.len() {
            return None;
        }
        let mut block_to_max_off: BTreeMap<BlockId, (usize, RamseyTarget)> = BTreeMap::new();
        let mut irr_to_max_off: BTreeMap<RegionId, (usize, RamseyTarget)> = BTreeMap::new();
        for off in start_off..=slice.len() {
            let Some(tgt) = self.ramsey_target_at_with_plan(slice, off, active, follow, head_plan)
            else {
                continue;
            };
            match tgt {
                RamseyTarget::Block(m) => {
                    block_to_max_off.insert(m, (off, tgt));
                }
                RamseyTarget::Irreducible(irr_id) => {
                    irr_to_max_off.insert(irr_id, (off, tgt));
                }
            }
        }
        let mut best: Option<(usize, RamseyTarget)> = None;
        for &cut_m in forward_cuts {
            if let Some(&(off, tgt)) = block_to_max_off.get(&cut_m)
                && best.is_none_or(|(boff, _)| off > boff)
            {
                best = Some((off, tgt));
            }
        }
        let (mut reach_off, mut reach_tgt) = best?;

        let mut scan = 1usize;
        while scan < reach_off && reach_off < slice.len() {
            let mid_blocks = self.f_mut().node_blocks(slice[scan]);
            let mut next_best: Option<(usize, RamseyTarget)> = None;
            for &u in &mid_blocks {
                let parts = self.block_parts(u);
                let mut dests: BTreeSet<BlockId> = BTreeSet::new();
                match parts.term {
                    Term::Branch(d) => {
                        dests.insert(d);
                    }
                    Term::Cond(_, t, f) => {
                        dests.insert(t);
                        dests.insert(f);
                    }
                    Term::Switch {
                        cases,
                        default_dest,
                        ..
                    } => {
                        dests.insert(default_dest);
                        for (_, d) in cases {
                            dests.insert(d);
                        }
                    }
                    Term::None => {}
                }
                let u_irr = self.f().irr_of_block.get(&u).copied();
                for d in dests {
                    if let Some(&(off2, tgt2)) = block_to_max_off.get(&d)
                        && off2 > reach_off
                        && next_best.is_none_or(|(boff, _)| off2 > boff)
                        && !self.edge_has_external_action(u, d, &mid_blocks)
                    {
                        let dup_handled = !self.edge_is_internal_loop_break(u, d, &mid_blocks)
                            && self.f().cross_arm.contains(&(u, d))
                            && self.cross_arm_dup_inner(u, d, true).is_some_and(|res| {
                                Self::dup_ok_for_follow(res.stop, Follow::Entry(d))
                            });
                        if !dup_handled {
                            next_best = Some((off2, tgt2));
                        }
                    }
                    if !irr_to_max_off.is_empty()
                        && let Some(&irr_id) = self.f().irr_of_block.get(&d)
                        && u_irr != Some(irr_id)
                        && let Some(&(off2, tgt2)) = irr_to_max_off.get(&irr_id)
                        && off2 > reach_off
                        && next_best.is_none_or(|(boff, _)| off2 > boff)
                    {
                        next_best = Some((off2, tgt2));
                    }
                }
            }
            if let Some((off2, tgt2)) = next_best {
                reach_off = off2;
                reach_tgt = tgt2;
            }
            scan += 1;
        }
        Some((reach_off, reach_tgt))
    }

    /// Find the furthest forward Ramsey merge `tgt` (`off >= 1`) needed when
    /// `slice[0]` is a `RegionNode::If` that encloses at least one inner loop
    /// and a catch handler of a `try` plan inside `slice[0]` has an out-of-shim
    /// Normal cut edge jumping past that inner loop to `slice[off]` (`#147`).
    pub(in crate::structure) fn find_if_loop_handler_ramsey_merge(
        &mut self,
        slice: &[RegionId],
        active: Option<usize>,
        follow: Follow,
    ) -> Option<(usize, RamseyTarget)> {
        if slice.len() < 2 || self.f().shim_of.is_some() || self.f().plans.is_empty() {
            return None;
        }
        let RegionNode::If { head: if_head, .. } = *self.f().node(slice[0]) else {
            return None;
        };
        let if_blocks = self.f_mut().node_blocks(slice[0]);
        if !self
            .f()
            .loop_headers
            .iter()
            .any(|lh| if_blocks.contains(lh))
        {
            return None;
        }
        let if_head_plan = self.f_mut().plan_of(if_head);
        let candidate_handlers = self.collect_overlapping_plan_handlers(&if_blocks, active);
        if candidate_handlers.is_empty() {
            return None;
        }
        let mut forward_cuts: BTreeSet<BlockId> = BTreeSet::new();
        for h in candidate_handlers {
            let Some(set) = self.shim_sets.get(&h).cloned() else {
                continue;
            };
            if !set.contains(&h) {
                continue;
            }
            for &b in &set {
                for s in block_succs(self.module, b) {
                    if set.contains(&s)
                        || if_blocks.contains(&s)
                        || self.shared_join.contains(&s)
                        || self.verified_fallout.contains(&s)
                        || self.hoist_rejoins.contains(&s)
                        || self.f().arm_scopes.iter().any(|sc| sc.entry == s)
                    {
                        continue;
                    }
                    if self.shim_tail_dup_for_set(&set, s, true).is_some() {
                        continue;
                    }
                    forward_cuts.insert(s);
                }
            }
        }
        if forward_cuts.is_empty() {
            return None;
        }

        let (reach_off, reach_tgt) =
            self.close_handler_ramsey_reach(slice, 1, active, follow, if_head_plan, &forward_cuts)?;

        if self
            .f()
            .cut_defer
            .as_ref()
            .is_some_and(|cd| slice[..reach_off].iter().any(|id| cd.ids.contains(id)))
        {
            return None;
        }

        Some((reach_off, reach_tgt))
    }

    /// Find the furthest forward Ramsey merge `tgt` (`off >= 2`, skipping at
    /// least `slice[1]`) needed by out-of-shim Normal cut edges from catch
    /// handlers of `try` plans nested inside `slice[0] = RegionNode::Loop`
    /// (for example, when a loop's normal `break` flows through an exit-phi
    /// block `slice[1]` while an inner `catch` jumps directly to the merge
    /// block `slice[off]`, `#147`).
    pub(in crate::structure) fn find_loop_handler_ramsey_merge(
        &mut self,
        slice: &[RegionId],
        active: Option<usize>,
        follow: Follow,
    ) -> Option<(usize, RamseyTarget)> {
        if slice.len() < 2 || self.f().shim_of.is_some() || self.f().plans.is_empty() {
            return None;
        }
        let RegionNode::Loop {
            header: loop_header,
            ..
        } = *self.f().node(slice[0])
        else {
            return None;
        };
        let loop_header_plan = self.f_mut().plan_of(loop_header);
        let loop_blocks = self.f_mut().node_blocks(slice[0]);
        let fallout_entry = match self.entry_of(slice[1]) {
            Follow::Entry(fb) => Some(fb),
            _ => None,
        };
        let candidate_handlers = self.collect_overlapping_plan_handlers(&loop_blocks, active);
        if candidate_handlers.is_empty() {
            return None;
        }
        let mut forward_cuts: BTreeSet<BlockId> = BTreeSet::new();
        for h in candidate_handlers {
            let Some(set) = self.shim_sets.get(&h).cloned() else {
                continue;
            };
            if !set.contains(&h) {
                continue;
            }
            for &b in &set {
                for s in block_succs(self.module, b) {
                    if set.contains(&s)
                        || loop_blocks.contains(&s)
                        || Some(s) == fallout_entry
                        || self.shared_join.contains(&s)
                        || self.verified_fallout.contains(&s)
                        || self.hoist_rejoins.contains(&s)
                        || self.f().arm_scopes.iter().any(|sc| sc.entry == s)
                    {
                        continue;
                    }
                    if self.shim_tail_dup_for_set(&set, s, true).is_some() {
                        continue;
                    }
                    forward_cuts.insert(s);
                }
            }
        }
        if forward_cuts.is_empty() {
            return None;
        }

        let (reach_off, reach_tgt) = self.close_handler_ramsey_reach(
            slice,
            2,
            active,
            follow,
            loop_header_plan,
            &forward_cuts,
        )?;

        if self
            .f()
            .cut_defer
            .as_ref()
            .is_some_and(|cd| slice[..reach_off].iter().any(|id| cd.ids.contains(id)))
        {
            return None;
        }

        Some((reach_off, reach_tgt))
    }

    /// Find the furthest forward Ramsey merge `tgt` (`off > try_len`, skipping
    /// at least `slice[try_len]`) needed by out-of-shim Normal cut edges from
    /// plan `p`'s catch handlers that neither fall out directly at
    /// `slice[try_len]` nor inline-duplicate as a small terminal tail.
    pub(in crate::structure) fn find_try_handler_ramsey_merge(
        &mut self,
        slice: &[RegionId],
        try_len: usize,
        p: usize,
        active: Option<usize>,
        follow: Follow,
    ) -> Option<(usize, RamseyTarget)> {
        if try_len == 0 || try_len >= slice.len() {
            return None;
        }
        let handlers = self.f().plans[p].handlers.clone();
        if handlers.is_empty() || !self.select_wrap_chain(p, &handlers).is_empty() {
            return None;
        }
        let fallout_fl = self.entry_of(slice[try_len]);
        let mut fallout_chain: Vec<BlockId> = Vec::new();
        if let Follow::Entry(fb) = fallout_fl {
            let mut cur = fb;
            loop {
                if !fallout_chain.contains(&cur) {
                    fallout_chain.push(cur);
                }
                let parts = self.block_parts(cur);
                if !parts.main.is_empty() || !parts.phi.is_empty() {
                    break;
                }
                match parts.term {
                    Term::Branch(d) if !fallout_chain.contains(&d) => cur = d,
                    _ => break,
                }
                if fallout_chain.len() > 16 {
                    break;
                }
            }
        }
        let try_entry = match self.entry_of(slice[0]) {
            Follow::Entry(te) if !self.f().loop_headers.contains(&te) => Some(te),
            _ => None,
        };
        let mut forward_cuts: BTreeSet<BlockId> = BTreeSet::new();
        for h in handlers {
            let Some(set) = self.shim_sets.get(&h).cloned() else {
                continue;
            };
            if !set.contains(&h) {
                continue;
            }
            for &b in &set {
                for s in block_succs(self.module, b) {
                    if set.contains(&s)
                        || Some(s) == try_entry
                        || fallout_chain.contains(&s)
                        || self.verified_fallout.contains(&s)
                        || self.hoist_rejoins.contains(&s)
                        || self.f().arm_scopes.iter().any(|sc| sc.entry == s)
                    {
                        continue;
                    }
                    if self.shim_tail_dup_for_set(&set, s, true).is_some() {
                        continue;
                    }
                    forward_cuts.insert(s);
                }
            }
        }
        if forward_cuts.is_empty() {
            return None;
        }

        let mut best: Option<(usize, RamseyTarget)> = None;
        for off in (try_len + 1..=slice.len()).rev() {
            let Some(tgt) = self.ramsey_target_at(slice, off, active, follow) else {
                continue;
            };
            if let RamseyTarget::Block(m) = tgt
                && forward_cuts.contains(&m)
            {
                best = Some((off, tgt));
                break;
            }
        }
        let (mut reach_off, mut reach_tgt) = best?;

        let mut scan = 0usize;
        while scan < reach_off {
            let mid_blocks = self.f_mut().node_blocks(slice[scan]);
            for off2 in (reach_off + 1..=slice.len()).rev() {
                let Some(tgt2) = self.ramsey_target_at(slice, off2, active, follow) else {
                    continue;
                };
                if self.blocks_jump_to_ramsey_target(&mid_blocks, tgt2) {
                    reach_off = off2;
                    reach_tgt = tgt2;
                    break;
                }
            }
            scan += 1;
        }

        if self
            .f()
            .cut_defer
            .as_ref()
            .is_some_and(|cd| slice[..reach_off].iter().any(|id| cd.ids.contains(id)))
        {
            return None;
        }

        Some((reach_off, reach_tgt))
    }

    /// Whether the arm `arm_r` (or bare `head -> branch_dest` when `arm_r` is
    /// `None`) contains a `cross_arm` edge to `target_entry` that
    /// `try_cross_arm_fold` cannot inline-duplicate.
    pub(in crate::structure) fn arm_has_unfoldable_cross_edge(
        &mut self,
        head: BlockId,
        branch_dest: BlockId,
        arm_r: Option<RegionId>,
        target_entry: BlockId,
        follow: Follow,
    ) -> bool {
        if self.f().arm_scopes.iter().any(|s| s.entry == target_entry) {
            return false;
        }
        match arm_r {
            None => {
                if branch_dest != target_entry
                    || !self.f().cross_arm.contains(&(head, target_entry))
                    || self.edge_has_action(head, target_entry)
                {
                    return false;
                }
                match self.cross_arm_dup_inner(head, target_entry, true) {
                    None => true,
                    Some(res) => !Self::dup_ok_for_follow(res.stop, follow),
                }
            }
            Some(ar) => {
                let ar_blocks = self.f_mut().node_blocks(ar);
                let candidates: Vec<BlockId> = ar_blocks
                    .iter()
                    .copied()
                    .filter(|&u| {
                        self.f().cross_arm.contains(&(u, target_entry))
                            && !self.edge_has_external_action(u, target_entry, &ar_blocks)
                    })
                    .collect();
                for u in candidates {
                    if self.edge_is_internal_loop_break(u, target_entry, &ar_blocks) {
                        return true;
                    }
                    let fails = match self.cross_arm_dup_inner(u, target_entry, true) {
                        None => true,
                        Some(res) => match res.stop {
                            DupStop::Terminal => {
                                matches!(follow, Follow::Unknown | Follow::Irreducible(_))
                            }
                            DupStop::Rejoin(dest) => {
                                !ar_blocks.contains(&dest)
                                    && !Self::dup_ok_for_follow(res.stop, follow)
                            }
                        },
                    };
                    if fails {
                        return true;
                    }
                }
                false
            }
        }
    }
}
