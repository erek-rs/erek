//! Resumable pointer-analysis session (`PtaSession`) supporting whole-module
//! and multi-wave incremental root-sliced demand expansion (`#98`).

use std::collections::BTreeSet;
use std::sync::Arc;

use erek_ir::{FuncId, Module, ValueDef, ValueId};

use crate::callgraph::CallGraph;
use crate::dataflow::heap::SingletonSiteClassifier;
use crate::execution::{ExecutionError, check_cancel};
use crate::module_link::ModuleLinkTable;

use super::env::{EnvAnalysisOut, EnvState, try_env_analysis};
use super::oracle::{INCOMPLETE_ANSWER_SLOT, NON_HEAP_ANSWER_SLOT, Rung2Tables};
use super::scan::compute_sliced_bfs;
use super::solver::Pta;
use super::{
    MAX_SLICED_BASE_HOP, PtaConfig, PtaOutcome, PtaStats, WHOLE_MODULE_0CFA_FUNC_THRESHOLD,
};

/// Resumable Rung-2 pointer-analysis session (`#98`).
///
/// Runs the lexical-environment capture pre-pass once in [`Self::new`], then
/// supports one or more monotone [`Self::expand_roots`] waves (either bounded
/// demand slices `Some(root_funcs)` or whole-module `None`) before consuming
/// the session into [`PtaOutcome`] via [`Self::finish`].
pub struct PtaSession<'m> {
    module: &'m Module,
    links: &'m ModuleLinkTable,
    base: &'m CallGraph,
    config: PtaConfig,
    engine: Option<Box<Pta<'m>>>,
    env_sites: Vec<bool>,
    env_rounds: usize,
    env_capped: bool,
    steps: usize,
    whole_module: bool,
    poisoned: bool,
    accumulated_roots: BTreeSet<FuncId>,
}

impl<'m> PtaSession<'m> {
    /// Construct a new resumable session over `module`, `links`, and `base`,
    /// running the lexical-environment capture analysis once up front.
    ///
    /// Executes **uncancelled** (`config.cancel` is forced to `None`). Use
    /// [`Self::try_new`] and [`Self::try_expand_roots`] when cooperative
    /// [`crate::CancelToken`] cancellation is needed.
    #[must_use]
    pub fn new(
        module: &'m Module,
        links: &'m ModuleLinkTable,
        base: &'m CallGraph,
        config: &PtaConfig,
    ) -> Self {
        let mut uncancelled = config.clone();
        uncancelled.cancel = None;
        match Self::try_new(module, links, base, &uncancelled) {
            Ok(session) => session,
            Err(_) => unreachable!("uncancelled PtaSession::new cannot return ExecutionError"),
        }
    }

    /// Construct a new cancellable resumable session over `module`, `links`,
    /// and `base`, polling `config.cancel` during the lexical-environment
    /// capture pre-pass and static table initialization.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutionError::Cancelled`] if `config.cancel` is triggered.
    pub fn try_new(
        module: &'m Module,
        links: &'m ModuleLinkTable,
        base: &'m CallGraph,
        config: &PtaConfig,
    ) -> Result<Self, ExecutionError> {
        check_cancel(config.cancel.as_ref())?;
        let mut cfg = config.clone();
        if cfg.harness_func.is_none() {
            cfg.harness_func = module.functions.iter().enumerate().find_map(|(fi, fd)| {
                (fd.role == erek_ir::FuncRole::SyntheticHarness).then_some(FuncId::new(fi as u32))
            });
        }
        let mut steps = 0usize;
        let EnvAnalysisOut {
            env_stack_at,
            env_sites,
            const_method_refs,
            rounds: env_rounds,
            capped: env_capped,
        } = try_env_analysis(
            module,
            cfg.max_env_depth,
            cfg.step_budget,
            cfg.cancel.as_ref(),
            &mut steps,
        )?;

        let engine_cfg = cfg.clone();
        let engine = if env_capped {
            None
        } else {
            Some(Pta::try_new_boxed(
                module,
                links,
                base,
                engine_cfg,
                env_stack_at,
                None,
                const_method_refs,
            )?)
        };

        Ok(Self {
            module,
            links,
            base,
            config: cfg,
            engine,
            env_sites,
            env_rounds,
            env_capped,
            steps,
            whole_module: false,
            poisoned: false,
            accumulated_roots: BTreeSet::new(),
        })
    }

    /// Whether `step_budget` or a prior cancelled [`Self::try_expand_roots`]
    /// call has already terminated this session.
    #[must_use]
    #[inline]
    pub fn is_capped(&self) -> bool {
        self.poisoned || self.env_capped || self.engine.as_ref().is_some_and(|e| e.stats.capped)
    }

    /// Total propagation steps consumed so far (including `env_analysis`).
    #[must_use]
    #[inline]
    pub fn steps_taken(&self) -> usize {
        self.steps
    }

    /// Expand the session to include `roots` (`None` = whole-module mode;
    /// `Some(root_funcs)` = monotone demand-driven expansion from `root_funcs`)
    /// and pump the delta worklist to fixed point (or `step_budget`).
    ///
    /// Executes **uncancelled** (`cancel` forced to `None` for the duration of
    /// this call). Use [`Self::try_expand_roots`] when cooperative
    /// [`crate::CancelToken`] cancellation is needed.
    ///
    /// Once [`Self::try_expand_roots`] returns
    /// `Err(ExecutionError::Cancelled)`, [`Self::is_capped`] is `true`,
    /// subsequent `expand_roots` calls no-op without panicking, and
    /// [`Self::finish`] returns a conservatively incomplete capped
    /// [`PtaOutcome`] (`stats.capped == true`, `steps_taken` preserved).
    pub fn expand_roots(&mut self, roots: Option<&[FuncId]>) {
        let saved_session_cancel = self.config.cancel.take();
        let saved_engine_cancel = self.engine.as_mut().and_then(|e| {
            e.cancelled = false;
            e.config.cancel.take()
        });
        let res = self.try_expand_roots(roots);
        self.config.cancel = saved_session_cancel;
        if let Some(engine) = &mut self.engine {
            engine.config.cancel = saved_engine_cancel;
        }
        if res.is_err() {
            unreachable!("uncancelled PtaSession::expand_roots cannot return ExecutionError");
        }
    }

    /// Cancellable counterpart to [`Self::expand_roots`], polling
    /// `config.cancel` across demand-slice BFS and the propagation worklist.
    ///
    /// Once `try_expand_roots` returns `Err(ExecutionError::Cancelled)`, the
    /// session is poisoned and drops its partially mutated solver state:
    /// [`Self::is_capped`] is `true`, subsequent [`Self::expand_roots`] calls
    /// no-op without panicking, and [`Self::finish`] returns a conservatively
    /// incomplete capped [`PtaOutcome`] (`stats.capped == true`, `steps_taken`
    /// preserved).
    ///
    /// # Errors
    ///
    /// Returns [`ExecutionError::Cancelled`] immediately if `config.cancel` is
    /// triggered.
    pub fn try_expand_roots(&mut self, roots: Option<&[FuncId]>) -> Result<(), ExecutionError> {
        let res = self.try_expand_roots_inner(roots);
        if res.is_err() {
            self.poisoned = true;
            self.engine = None;
        }
        res
    }

    fn try_expand_roots_inner(&mut self, roots: Option<&[FuncId]>) -> Result<(), ExecutionError> {
        check_cancel(self.config.cancel.as_ref())?;
        let was_whole_module = self.whole_module;
        match roots {
            None => {
                self.whole_module = true;
                self.accumulated_roots.clear();
            }
            Some(root_funcs) if !was_whole_module => {
                for &rf in root_funcs {
                    self.accumulated_roots.insert(rf);
                }
            }
            Some(_) => {}
        }

        if self.is_capped() || was_whole_module {
            return Ok(());
        }
        let Some(engine) = &mut self.engine else {
            return Ok(());
        };

        match roots {
            None => {
                engine.try_promote_to_whole_module(&mut self.steps)?;
            }
            Some(root_funcs) => {
                let all_roots: Vec<FuncId> = self.accumulated_roots.iter().copied().collect();
                let (new_allow, new_hop) = compute_sliced_bfs(
                    self.module,
                    self.links,
                    self.base,
                    &engine.reactive,
                    &engine.env_stack_at,
                    &engine.static_tables,
                    &all_roots,
                    &self.accumulated_roots,
                    MAX_SLICED_BASE_HOP,
                    self.config.harness_func,
                );
                check_cancel(self.config.cancel.as_ref())?;
                engine.try_expand_sliced(
                    &self.accumulated_roots,
                    &new_allow,
                    &new_hop,
                    root_funcs,
                    &mut self.steps,
                )?;
            }
        }
        Ok(())
    }

    /// Finalize the session, assembling the co-evolved [`CallGraph`], sparse
    /// [`Rung2Tables`], and [`PtaStats`].
    ///
    /// Executes **uncancelled** (`cancel` forced to `None`). Once a prior
    /// [`Self::try_expand_roots`] call returns
    /// `Err(ExecutionError::Cancelled)`, [`Self::is_capped`] is `true`,
    /// subsequent [`Self::expand_roots`] calls no-op without panicking, and
    /// `finish` returns a conservatively incomplete capped [`PtaOutcome`]
    /// (`stats.capped == true`, `steps_taken` preserved). Use
    /// [`super::try_analyze`] or [`super::try_analyze_with_links_and_roots`]
    /// when end-to-end cancellation is needed.
    #[must_use]
    pub fn finish(mut self) -> PtaOutcome {
        self.config.cancel = None;
        if let Some(engine) = &mut self.engine {
            engine.cancelled = false;
            engine.config.cancel = None;
        }
        match self.try_finish() {
            Ok(out) => out,
            Err(_) => unreachable!("uncancelled PtaSession::finish cannot return ExecutionError"),
        }
    }

    pub(super) fn try_finish(self) -> Result<PtaOutcome, ExecutionError> {
        let cancel = self.config.cancel.as_ref();
        check_cancel(cancel)?;
        let mut root_sliced = false;
        if !self.whole_module {
            for (fi, fd) in self.module.functions.iter().enumerate() {
                if (fi & 1023) == 0 {
                    check_cancel(cancel)?;
                }
                if !fd.is_bodyless()
                    && !fd.blocks.is_empty()
                    && !self.accumulated_roots.contains(&FuncId::new(fi as u32))
                {
                    root_sliced = true;
                    break;
                }
            }
        }

        let Some(engine) = self.engine else {
            let global_0cfa = self.whole_module
                && (self.config.context_collapse_threshold == Some(0)
                    || (self.config.context_collapse_threshold.is_some()
                        && self.module.functions.len() >= WHOLE_MODULE_0CFA_FUNC_THRESHOLD));
            let mut answer_slot = vec![INCOMPLETE_ANSWER_SLOT; self.module.values.len()];
            for (v, slot) in answer_slot.iter_mut().enumerate() {
                if (v & 1023) == 0 {
                    check_cancel(cancel)?;
                }
                if matches!(
                    self.module.value(ValueId::new(v as u32)).map(|val| val.def),
                    Some(ValueDef::Const(_))
                ) {
                    *slot = NON_HEAP_ANSWER_SLOT;
                }
            }
            check_cancel(cancel)?;
            let empty_env = Arc::new(EnvState::default());
            let mut env_stack_at = Vec::with_capacity(self.module.insts.len());
            for ii in 0..self.module.insts.len() {
                if (ii & 1023) == 0 {
                    check_cancel(cancel)?;
                }
                env_stack_at.push(Arc::clone(&empty_env));
            }
            check_cancel(cancel)?;
            let singletons = SingletonSiteClassifier::build_with_links(
                self.module,
                self.links,
                self.base,
                self.config.harness_func,
            );
            check_cancel(cancel)?;
            let n_funcs = self.module.functions.len();
            let mut externally_invocable_bits = vec![0u64; n_funcs.div_ceil(64)].into_boxed_slice();
            for fi in 0..n_funcs {
                if (fi & 1023) == 0 {
                    check_cancel(cancel)?;
                }
                externally_invocable_bits[fi >> 6] |= 1u64 << (fi & 63);
            }
            check_cancel(cancel)?;
            let mut graph = self.base.clone();
            let bound_tables = graph.ensure_bound_to(self.module);
            let canonical_ets_null_site = bound_tables.canonical_ets_null_site;
            return Ok(PtaOutcome {
                graph,
                tables: Rung2Tables {
                    answer_slot,
                    answer_entries: Vec::new(),
                    env_stack_at,
                    env_sites: self.env_sites,
                    singletons,
                    externally_invocable_bits,
                    escaped_site_bits: Box::new([]),
                    known_sites_valid_bits: Box::new([]),
                    scanned_complete_bits: Box::new([]),
                    closed_dispatch: None,
                    canonical_ets_null_site,
                },
                stats: PtaStats {
                    env_rounds: self.env_rounds,
                    steps_taken: self.steps,
                    global_0cfa,
                    capped: true,
                    root_sliced,
                    ..PtaStats::default()
                },
            });
        };

        let roots_vec: Option<Vec<FuncId>> =
            (!self.whole_module).then(|| self.accumulated_roots.into_iter().collect());
        let (
            graph,
            answer_slot,
            answer_entries,
            env_stack_at,
            singletons,
            externally_invocable_bits,
            escaped_site_bits,
            known_sites_valid_bits,
            scanned_complete_bits,
            closed_dispatch,
            canonical_ets_null_site,
            stats,
            scoped_uses,
        ) = engine.try_into_solved(
            self.env_rounds,
            self.steps,
            root_sliced,
            roots_vec.as_deref(),
            cancel,
        )?;
        #[cfg(test)]
        if super::solver::take_test_pta_cancel_before_try_finish_return()
            && let Some(tok) = cancel
        {
            debug_assert!(scoped_uses.is_some());
            tok.cancel();
        }
        check_cancel(cancel)?;
        if let Some(s) = scoped_uses {
            s.commit();
        }
        Ok(PtaOutcome {
            graph,
            tables: Rung2Tables {
                answer_slot,
                answer_entries,
                env_stack_at,
                env_sites: self.env_sites,
                singletons,
                externally_invocable_bits,
                escaped_site_bits,
                known_sites_valid_bits,
                scanned_complete_bits,
                closed_dispatch,
                canonical_ets_null_site,
            },
            stats,
        })
    }
}

#[cfg(test)]
mod tests {
    use erek_ir::Op;

    use crate::CancelToken;
    use crate::callgraph::CallGraph;
    use crate::dataflow::pta::{PtaConfig, PtaParts, PtaSession, Rung2AliasOracle};
    use crate::execution::ExecutionError;
    use crate::module_link::ModuleLinkTable;
    use crate::testutil::{add_func_named, alloc_object, emit, emit_void, mk_module};

    #[test]
    fn mid_pump_cancellation_poisons_session_and_returns_incomplete_capped_outcome() {
        let mut m = mk_module();
        let main = add_func_named(&mut m, "main");
        let b = m.func(main).unwrap().blocks[0];
        let mut cur = alloc_object(&mut m, b);
        for _ in 0..96 {
            cur = emit(&mut m, b, Op::Mov { src: cur });
        }
        let ret_iid = emit_void(&mut m, b, Op::Return { value: Some(cur) });

        let links = ModuleLinkTable::build(&m);
        let base = CallGraph::build_with_links(&m, &links);
        let token = CancelToken::new();
        let cfg = PtaConfig {
            cancel: Some(token),
            ..PtaConfig::default()
        };
        let mut session = PtaSession::try_new(&m, &links, &base, &cfg).expect("try_new");
        assert!(!session.is_capped());
        assert_eq!(session.steps_taken(), 0);

        // Trigger cooperative cancellation on tick 64 strictly inside `Pta::try_pump`.
        session
            .engine
            .as_mut()
            .expect("active engine")
            .cancel_on_poll_tick = Some(64);

        assert_eq!(
            session.try_expand_roots(Some(&[main])),
            Err(ExecutionError::Cancelled)
        );
        let steps_at_cancel = session.steps_taken();
        assert!(
            steps_at_cancel > 0,
            "expected mid-pump cancellation after >0 propagation steps"
        );
        assert!(session.is_capped());
        assert!(
            session.engine.is_none(),
            "poisoned session must drop partially mutated solver"
        );

        // Subsequent `expand_roots` calls no-op without panicking.
        session.expand_roots(Some(&[main]));
        session.expand_roots(None);
        assert_eq!(session.steps_taken(), steps_at_cancel);
        assert!(session.is_capped());

        // `finish()` returns a conservatively incomplete capped outcome preserving `steps_taken`.
        let PtaParts { tables, stats, .. } = session.finish().into_parts();
        assert!(stats.capped);
        assert_eq!(stats.steps_taken, steps_at_cancel);
        let oracle = Rung2AliasOracle::new(&m, tables, stats);
        let ans = oracle.query(cur, ret_iid);
        assert!(ans.capped);
        assert!(
            ans.sites.is_empty(),
            "poisoned session must not expose incomplete partial points-to answers as complete"
        );
    }

    #[test]
    fn late_and_pre_cancelled_token_during_session_try_finish_returns_cancelled() {
        use erek_ir::{Capture, EnvBase, LexEnvKind};

        let mut m = mk_module();
        let main = add_func_named(&mut m, "main");
        let child = add_func_named(&mut m, "child");
        {
            let cb = m.func(child).unwrap().blocks[0];
            let rv = emit(
                &mut m,
                cb,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            emit_void(&mut m, cb, Op::Return { value: Some(rv) });
        }
        {
            let mb = m.func(main).unwrap().blocks[0];
            let obj = alloc_object(&mut m, mb);
            let env = emit(
                &mut m,
                mb,
                Op::NewLexEnv {
                    parent: EnvBase::Current,
                    num_vars: 1,
                    kind: LexEnvKind::Plain,
                },
            );
            emit_void(
                &mut m,
                mb,
                Op::PutLexVar {
                    env: EnvBase::Value(env),
                    level: 0,
                    slot: 0,
                    value: obj,
                    kind: LexEnvKind::Plain,
                },
            );
            let cap_sym = m.sym.intern("cap");
            let _ = emit(
                &mut m,
                mb,
                Op::DefineFunc {
                    env: EnvBase::Value(env),
                    body: child,
                    captures: vec![Capture::new(cap_sym, obj)],
                    length: 0,
                },
            );
            let mut cur = obj;
            for _ in 0..1100 {
                cur = emit(&mut m, mb, Op::Mov { src: cur });
            }
            emit_void(&mut m, mb, Op::Return { value: Some(cur) });
        }
        for idx in 0..1100 {
            let f = add_func_named(&mut m, &format!("extra_{idx}"));
            let eb = m.func(f).unwrap().blocks[0];
            emit_void(&mut m, eb, Op::Return { value: None });
        }

        let links = ModuleLinkTable::build(&m);
        let base = CallGraph::build_with_links(&m, &links);

        // 1. Pre-cancelled token rejected immediately.
        let pre_tok = CancelToken::new();
        pre_tok.cancel();
        assert!(matches!(
            PtaSession::try_new(
                &m,
                &links,
                &base,
                &PtaConfig {
                    cancel: Some(pre_tok),
                    ..PtaConfig::default()
                },
            ),
            Err(ExecutionError::Cancelled)
        ));

        // 2. Late cancellation entering `try_finish` on an env-capped session (`engine == None`,
        //    >1,024 values, instructions, and functions).
        let env_cap_tok = CancelToken::new();
        let mut env_capped_sess = PtaSession::try_new(
            &m,
            &links,
            &base,
            &PtaConfig {
                step_budget: 0,
                cancel: Some(env_cap_tok.clone()),
                ..PtaConfig::default()
            },
        )
        .expect("uncancelled try_new at step_budget=0");
        assert!(env_capped_sess.engine.is_none());
        env_capped_sess
            .try_expand_roots(None)
            .expect("uncancelled expand_roots");
        env_cap_tok.cancel();
        assert!(matches!(
            env_capped_sess.try_finish(),
            Err(ExecutionError::Cancelled)
        ));

        // 3. Late cancellation entering `try_finish` on a converged whole-module session (`engine == Some`).
        let full_tok = CancelToken::new();
        let mut full_sess = PtaSession::try_new(
            &m,
            &links,
            &base,
            &PtaConfig {
                cancel: Some(full_tok.clone()),
                ..PtaConfig::default()
            },
        )
        .expect("uncancelled try_new");
        full_sess
            .try_expand_roots(Some(&[main]))
            .expect("uncancelled sliced expand_roots");
        full_tok.cancel();
        assert!(matches!(
            full_sess.try_finish(),
            Err(ExecutionError::Cancelled)
        ));
    }
}
