//! Engine-neutral [`CompositePlatform`], [`CompositeNameRules`], and
//! [`TaintConfig`] multi-model composition helpers (`#125`).
//!
//! Combines any ordered list of orthogonal [`TaintPlatformModel`]s (such as a
//! host VM model and a guest VM model linked via `erek_analysis::bridge`) with
//! zero cross-model crate dependencies.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use erek_analysis::bridge::{
    AnalysisPlatform, BRIDGE_INIT_FUNC, BridgeEventPayload, BridgeLinkReport, BridgeSurface,
    PrepareCtx, PrepareStatus, find_synthesized_array_elem_load,
};
use erek_analysis::callgraph::{ChannelCanaryPolicy, ChannelRegistry, ReactiveModelIndex};
use erek_analysis::dataflow::StaticLexEnvIndex;
use erek_analysis::lifecycle::{
    EntryPlan, LifecycleArgSpec, LifecycleComponentSpec, LifecycleHarnessConfig, LifecycleHookCall,
    plan_module_init_entries,
};
use erek_analysis::module_link::{ModuleLinkTable, SpecifierPolicy, SpecifierPolicyChain};
use erek_ir::function::{Inst, ValueDef};
use erek_ir::id::{ClassId, FuncId, InstId, ValueId};
use erek_ir::module::{FunctionKind, Module};
use erek_ir::op::{CallKind, LexEnvKind, Op};
use erek_ir::query::{CarrierPolicy, peel_closure_func_with_policy, peel_movs_and_hole_checks};

use crate::driver::{SinkSpec, SourceSpec, TaintConfig};
use crate::gap::resolve_callback_funcs;
use crate::reactive::{DeclareWatchInfo, ReactiveTaintIndex, channel_sym_or_any};
use crate::summary::{ArityMatch, Summary, SummaryRule};

use super::{
    CallbackPayloadSlot, JsBridgeRegistrationSpec, PlatformNameRules, ReactiveTaintBuildCtx,
    ReactiveTaintViewCtx, TaintPlatformModel,
};

static NEXT_COMPOSITE_RULES_ID: AtomicU64 = AtomicU64::new(1);

/// Composed [`PlatformNameRules`] delegating cold-path naming, specifier
/// normalization, and escape rules across an ordered slice of [`TaintPlatformModel`]s.
///
/// Each [`CompositeNameRules`] instance allocates a unique non-zero [`u64`]
/// [`PlatformNameRules::cache_instance_id`] so per-module name-resolution caches
/// never collide across distinct model compositions.
#[derive(Clone, Debug)]
pub struct CompositeNameRules {
    instance_id: u64,
    models: Box<[Arc<dyn TaintPlatformModel>]>,
    jsbridge_registrars: Box<[JsBridgeRegistrationSpec]>,
}

impl CompositeNameRules {
    /// Construct a [`CompositeNameRules`] delegating in order across `models`.
    #[must_use]
    pub fn new(models: Box<[Arc<dyn TaintPlatformModel>]>) -> Self {
        let instance_id = NEXT_COMPOSITE_RULES_ID.fetch_add(1, Ordering::Relaxed);
        let mut regs = Vec::new();
        for m in &models {
            for spec in m.name_rules().jsbridge_registrars() {
                if !regs.contains(spec) {
                    regs.push(*spec);
                }
            }
        }
        Self {
            instance_id,
            models,
            jsbridge_registrars: regs.into_boxed_slice(),
        }
    }
}

impl PlatformNameRules for CompositeNameRules {
    fn cache_instance_id(&self) -> u64 {
        self.instance_id
    }

    fn normalize_specifier<'a>(&self, raw: &'a str) -> Cow<'a, str> {
        for m in &self.models {
            let norm = m.name_rules().normalize_specifier(raw);
            if norm.as_ref() != raw {
                return norm;
            }
        }
        Cow::Borrowed(raw)
    }

    fn canonical_import_alias(&self, norm_spec: &str, binding: &str) -> Option<&'static str> {
        self.models
            .iter()
            .find_map(|m| m.name_rules().canonical_import_alias(norm_spec, binding))
    }

    fn factory_return_type(&self, callee_cand: &str) -> Option<&'static str> {
        self.models
            .iter()
            .find_map(|m| m.name_rules().factory_return_type(callee_cand))
    }

    fn property_return_type(&self, qualified_prop: &str) -> Option<&'static str> {
        self.models
            .iter()
            .find_map(|m| m.name_rules().property_return_type(qualified_prop))
    }

    fn factory_callback_payload_formal(
        &self,
        callee_cand: &str,
        declared_visible_formals: usize,
    ) -> CallbackPayloadSlot {
        for m in &self.models {
            let slot = m
                .name_rules()
                .factory_callback_payload_formal(callee_cand, declared_visible_formals);
            if slot != CallbackPayloadSlot::Unknown {
                return slot;
            }
        }
        CallbackPayloadSlot::Unknown
    }

    fn global_alias(&self, global_name: &str) -> Option<&'static str> {
        self.models
            .iter()
            .find_map(|m| m.name_rules().global_alias(global_name))
    }

    fn global_alias_cow(&self, global_name: &str) -> Option<Cow<'static, str>> {
        self.models
            .iter()
            .find_map(|m| m.name_rules().global_alias_cow(global_name))
    }

    fn this_prop_receiver_alias(&self, prop_leaf: &str) -> Option<&'static str> {
        self.models
            .iter()
            .find_map(|m| m.name_rules().this_prop_receiver_alias(prop_leaf))
    }

    fn intrinsic_method_prefix(&self, method_leaf: &str) -> Option<&'static str> {
        self.models
            .iter()
            .find_map(|m| m.name_rules().intrinsic_method_prefix(method_leaf))
    }

    fn is_sdk_receiver_candidate(&self, cand: &str) -> bool {
        self.models
            .iter()
            .any(|m| m.name_rules().is_sdk_receiver_candidate(cand))
    }

    fn may_alias_class_prop_leaf(&self, leaf: &str) -> bool {
        self.models
            .iter()
            .any(|m| m.name_rules().may_alias_class_prop_leaf(leaf))
    }

    fn returns_async_promise_unless_callback(&self, cand: &str) -> bool {
        self.models
            .iter()
            .any(|m| m.name_rules().returns_async_promise_unless_callback(cand))
    }

    fn default_import_tainted_props(
        &self,
        canon_spec: &str,
        requested_import: Option<&str>,
        actual_binding: Option<&str>,
    ) -> Option<&'static [&'static str]> {
        self.models.iter().find_map(|m| {
            m.name_rules().default_import_tainted_props(
                canon_spec,
                requested_import,
                actual_binding,
            )
        })
    }

    fn is_non_escaping_call(&self, cand: &str, arg_count: usize, arg0_non_heap: bool) -> bool {
        self.models.iter().any(|m| {
            m.name_rules()
                .is_non_escaping_call(cand, arg_count, arg0_non_heap)
        })
    }

    fn is_non_storing_ui_callee(&self, name: &str) -> bool {
        self.models
            .iter()
            .any(|m| m.name_rules().is_non_storing_ui_callee(name))
    }

    fn jsbridge_registrars(&self) -> &[JsBridgeRegistrationSpec] {
        &self.jsbridge_registrars
    }

    fn global_source_wildcard_depth(&self, global_name: &str) -> u8 {
        self.models
            .iter()
            .map(|m| m.name_rules().global_source_wildcard_depth(global_name))
            .max()
            .unwrap_or(0)
    }

    fn is_unshadowable_sdk_global(&self, global_name: &str) -> bool {
        self.models
            .iter()
            .any(|m| m.name_rules().is_unshadowable_sdk_global(global_name))
    }

    fn is_channel_has_method_name(&self, method_name: &str) -> bool {
        self.models
            .iter()
            .any(|m| m.name_rules().is_channel_has_method_name(method_name))
    }

    fn static_callee_candidates(
        &self,
        class_descriptor: &str,
        method_name: &str,
        is_static: bool,
        is_native: bool,
        out: &mut Vec<String>,
    ) {
        let mut scratch = Vec::new();
        for m in &self.models {
            scratch.clear();
            m.name_rules().static_callee_candidates(
                class_descriptor,
                method_name,
                is_static,
                is_native,
                &mut scratch,
            );
            for cand in scratch.drain(..) {
                if !cand.is_empty() && !out.contains(&cand) {
                    out.push(cand);
                }
            }
        }
    }
}

#[derive(Debug)]
struct NoopAnalysisPlatform;

impl AnalysisPlatform for NoopAnalysisPlatform {
    fn prepare_module_cow(
        &self,
        _module: &mut Cow<'_, Module>,
        _ctx: &mut PrepareCtx,
    ) -> PrepareStatus {
        PrepareStatus::Unchanged
    }
}

/// Framework-neutral [`TaintPlatformModel`] dynamically composing an ordered
/// sequence of child [`TaintPlatformModel`]s with disjoint [`ChannelRegistry`]
/// domain allocation (`#125`).
#[derive(Clone, Debug)]
pub struct CompositePlatform {
    models: Box<[Arc<dyn TaintPlatformModel>]>,
    name_rules: CompositeNameRules,
    channel_registry: ChannelRegistry,
}

impl CompositePlatform {
    /// Construct a [`CompositePlatform`] from an ordered vector of child platform models,
    /// iteratively flattening nested [`CompositePlatform`]s and binding disjoint
    /// [`erek_analysis::callgraph::ChannelDomain`] slots via [`TaintPlatformModel::bind_channels`].
    #[must_use]
    pub fn new(models: Vec<Arc<dyn TaintPlatformModel>>) -> Self {
        let mut flat = Vec::with_capacity(models.len());
        let mut stack: Vec<Arc<dyn TaintPlatformModel>> = models.into_iter().rev().collect();
        while let Some(cur) = stack.pop() {
            if let Some(children) = cur.leaf_models() {
                for child in children.iter().rev() {
                    stack.push(Arc::clone(child));
                }
            } else {
                flat.push(cur);
            }
        }

        let mut channel_registry = ChannelRegistry::new();
        let bound: Vec<Arc<dyn TaintPlatformModel>> = flat
            .into_iter()
            .map(|m| m.bind_channels(&mut channel_registry).unwrap_or(m))
            .collect();
        let boxed: Box<[Arc<dyn TaintPlatformModel>]> = bound.into_boxed_slice();
        let name_rules = CompositeNameRules::new(boxed.clone());
        Self {
            models: boxed,
            name_rules,
            channel_registry,
        }
    }

    /// Construct a [`CompositePlatform`] wrapped in [`Arc<dyn TaintPlatformModel>`].
    #[must_use]
    pub fn arc(models: Vec<Arc<dyn TaintPlatformModel>>) -> Arc<dyn TaintPlatformModel> {
        Arc::new(Self::new(models))
    }

    /// Borrow the ordered slice of flattened, channel-bound child [`TaintPlatformModel`]s.
    #[must_use]
    #[inline]
    pub fn models(&self) -> &[Arc<dyn TaintPlatformModel>] {
        &self.models
    }

    /// Borrow the [`ChannelRegistry`] populated during [`Self::new`].
    #[must_use]
    #[inline]
    pub fn channel_registry(&self) -> &ChannelRegistry {
        &self.channel_registry
    }

    /// Fallibly stream, prepare, merge, and wire `host_modules` and `guest_modules`
    /// across the channel-bound child [`AnalysisPlatform`]s of this
    /// [`CompositePlatform`] into a [`erek_analysis::bridge::LinkedBridgeModules`]
    /// snapshot with pre-`prepare_module` origin resolution and cooperative
    /// [`erek_analysis::CancelToken`] cancellation.
    ///
    /// - When [`Self::models`] is empty (`[]`), streams through a no-op
    ///   [`AnalysisPlatform`] so [`erek_analysis::bridge::LinkedBridgeModules`]
    ///   still populates exact `origins` and `inputs`.
    /// - When [`Self::models`] has one child (`[only]`), uses `only` for both
    ///   host and guest sides.
    /// - When [`Self::models`] has two or more children (`[host, guest, ..]`),
    ///   uses `host` for `host_modules` and `guest` for `guest_modules`.
    ///
    /// # Errors
    ///
    /// - [`erek_analysis::ExecutionError::Cancelled`] if `cancel` is triggered
    ///   before or during module preparation, streaming merge, link-table
    ///   construction, or bridge wiring.
    /// - [`erek_analysis::ExecutionError::ResourceLimit`] if any pre-prepare,
    ///   merged, or bridge-wired arena, symbol table, constant pool, or
    ///   reservation reaches its `< u32::MAX` sentinel capacity limit.
    pub fn try_link_bridge_modules<HI, GI, HS, GS>(
        &self,
        host_modules: HI,
        guest_modules: GI,
        cancel: Option<&erek_analysis::CancelToken>,
    ) -> Result<erek_analysis::bridge::LinkedBridgeModules, erek_analysis::ExecutionError>
    where
        HI: IntoIterator<Item = (HS, Module)>,
        GI: IntoIterator<Item = (GS, Module)>,
        HS: AsRef<str>,
        GS: AsRef<str>,
    {
        let (host_platform, guest_platform): (&dyn AnalysisPlatform, &dyn AnalysisPlatform) =
            match self.models.as_ref() {
                [] => (&NoopAnalysisPlatform, &NoopAnalysisPlatform),
                [only] => (&**only, &**only),
                [host, guest, ..] => (&**host, &**guest),
            };
        erek_analysis::bridge::try_link_bridge_modules(
            host_platform,
            guest_platform,
            host_modules,
            guest_modules,
            cancel,
        )
    }

    /// Prepare, merge, and wire `host_modules` and `guest_modules` across the
    /// channel-bound child [`AnalysisPlatform`]s of this [`CompositePlatform`].
    ///
    /// Uncancelled convenience wrapper around [`Self::try_link_bridge_modules`].
    ///
    /// # Panics
    ///
    /// Panics only if [`Self::try_link_bridge_modules`] returns
    /// [`erek_analysis::ExecutionError::ResourceLimit`]. Fallible or cancellable
    /// callers should use [`Self::try_link_bridge_modules`].
    #[must_use]
    pub fn link_bridge_modules(
        &self,
        host_modules: Vec<(String, Module)>,
        guest_modules: Vec<(String, Module)>,
    ) -> (Module, BridgeLinkReport) {
        match self.try_link_bridge_modules(host_modules, guest_modules, None) {
            Ok(linked) => (linked.module, linked.report),
            Err(err) => panic!(
                "CompositePlatform::link_bridge_modules exceeded resource limit (use try_link_bridge_modules to handle): {err}"
            ),
        }
    }
}

impl AnalysisPlatform for CompositePlatform {
    fn specifier_policy(&self) -> SpecifierPolicy {
        self.models
            .first()
            .map_or(SpecifierPolicy::STANDARD, |m| m.specifier_policy())
    }

    fn specifier_policy_chain(&self) -> SpecifierPolicyChain {
        let mut policies = Vec::new();
        for m in &self.models {
            policies.extend_from_slice(m.specifier_policy_chain().as_slice());
        }
        if policies.is_empty() {
            SpecifierPolicyChain::STANDARD
        } else {
            SpecifierPolicyChain::from_policies(policies)
        }
    }

    fn needs_prepare_module(&self, module: &Module) -> bool {
        self.models.iter().any(|m| m.needs_prepare_module(module))
    }

    fn prepare_module(&self, module: &mut Module) {
        for m in &self.models {
            m.prepare_module(module);
        }
    }

    fn prepare_module_cow(
        &self,
        module: &mut Cow<'_, Module>,
        ctx: &mut PrepareCtx,
    ) -> PrepareStatus {
        let mut status = PrepareStatus::Unchanged;
        for m in &self.models {
            if m.prepare_module_cow(module, ctx) == PrepareStatus::Mutated {
                ctx.invalidate_after_in_place_mutation();
                status = PrepareStatus::Mutated;
            }
        }
        status
    }

    fn extract_bridge_surface_in_range(
        &self,
        module: &Module,
        links: &ModuleLinkTable,
        func_range: Range<usize>,
    ) -> BridgeSurface {
        let mut surface = BridgeSurface::default();
        for m in &self.models {
            surface.merge(m.extract_bridge_surface_in_range(module, links, func_range.clone()));
        }
        surface
    }

    fn plan_entry(
        &self,
        module: &Module,
        links: &ModuleLinkTable,
        manifest_json: Option<&str>,
    ) -> EntryPlan {
        if self.models.is_empty() {
            return plan_module_init_entries(module, links);
        }

        let mut plans: Vec<EntryPlan> = self
            .models
            .iter()
            .map(|m| m.plan_entry(module, links, manifest_json))
            .collect();
        let surface = self.extract_bridge_surface(module, links);
        let host_emitted_events = collect_host_emitted_events(&surface);

        if !host_emitted_events.is_empty() && !surface.event_listeners.is_empty() {
            let lex_env = StaticLexEnvIndex::build(module, links);
            scrub_wired_event_listener_fallbacks(
                module,
                &lex_env,
                &surface,
                &host_emitted_events,
                &mut plans,
            );
        }

        assemble_composite_entry_plan(module, plans, &surface)
    }

    fn plan_entry_with_ctx(
        &self,
        module: &Module,
        ctx: &mut PrepareCtx,
        manifest_json: Option<&str>,
    ) -> EntryPlan {
        if self.models.is_empty() {
            let links = ctx.ensure_links(module);
            return plan_module_init_entries(module, links);
        }

        let mut plans: Vec<EntryPlan> = self
            .models
            .iter()
            .map(|m| m.plan_entry_with_ctx(module, ctx, manifest_json))
            .collect();
        let surface = {
            let links = ctx.ensure_links(module);
            self.extract_bridge_surface(module, links)
        };
        let host_emitted_events = collect_host_emitted_events(&surface);

        if !host_emitted_events.is_empty() && !surface.event_listeners.is_empty() {
            let (_, lex_env) = ctx.ensure_links_and_lex_env(module);
            scrub_wired_event_listener_fallbacks(
                module,
                lex_env,
                &surface,
                &host_emitted_events,
                &mut plans,
            );
        }

        assemble_composite_entry_plan(module, plans, &surface)
    }

    fn build_reactive_model(&self, module: &Module, links: &ModuleLinkTable) -> ReactiveModelIndex {
        let lex_env = StaticLexEnvIndex::build(module, links);
        self.build_reactive_model_with_lex_env(module, links, &lex_env)
    }

    fn build_reactive_model_with_ctx(
        &self,
        module: &Module,
        ctx: &mut PrepareCtx,
    ) -> ReactiveModelIndex {
        let mut iter = self.models.iter();
        let Some(first) = iter.next() else {
            let (links, lex_env) = ctx.ensure_links_and_lex_env(module);
            return ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(
                module, links, lex_env,
            );
        };
        let mut acc = first.build_reactive_model_with_ctx(module, ctx);
        self.seed_channel_registry(&mut acc);
        for m in iter {
            acc.merge(m.build_reactive_model_with_ctx(module, ctx));
        }
        acc
    }

    fn canary_policy(&self) -> ChannelCanaryPolicy {
        let mut iter = self.models.iter();
        let Some(first) = iter.next() else {
            return ChannelCanaryPolicy::default();
        };
        let mut acc = first.canary_policy();
        for m in iter {
            let p = m.canary_policy();
            acc.max_exact_catchall_writes = acc
                .max_exact_catchall_writes
                .max(p.max_exact_catchall_writes);
            acc.max_exact_wildcard_writes = acc
                .max_exact_wildcard_writes
                .max(p.max_exact_wildcard_writes);
        }
        acc
    }
}

impl TaintPlatformModel for CompositePlatform {
    fn name_rules(&self) -> &dyn PlatformNameRules {
        &self.name_rules
    }

    fn leaf_models(&self) -> Option<&[Arc<dyn TaintPlatformModel>]> {
        Some(&self.models)
    }

    fn is_stateless_for_session_cache(&self) -> bool {
        self.models
            .iter()
            .all(|m| m.is_stateless_for_session_cache())
    }

    fn build_reactive_model_with_lex_env(
        &self,
        module: &Module,
        links: &ModuleLinkTable,
        lex_env: &StaticLexEnvIndex,
    ) -> ReactiveModelIndex {
        let mut iter = self.models.iter();
        let mut acc = match iter.next() {
            Some(first) => first.build_reactive_model_with_lex_env(module, links, lex_env),
            None => {
                ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(module, links, lex_env)
            }
        };
        self.seed_channel_registry(&mut acc);
        for m in iter {
            acc.merge(m.build_reactive_model_with_lex_env(module, links, lex_env));
        }
        acc
    }

    fn build_reactive_model_for_taint(
        &self,
        module: &Module,
        ctx: &mut PrepareCtx,
    ) -> ReactiveModelIndex {
        let mut iter = self.models.iter();
        let Some(first) = iter.next() else {
            let (links, lex_env) = ctx.ensure_links_and_lex_env(module);
            return ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(
                module, links, lex_env,
            );
        };
        let mut acc = first.build_reactive_model_for_taint(module, ctx);
        self.seed_channel_registry(&mut acc);
        for m in iter {
            acc.merge(m.build_reactive_model_for_taint(module, ctx));
        }
        acc
    }

    fn framework_summaries(&self) -> Vec<SummaryRule> {
        let mut out = Vec::new();
        let mut seen: HashSet<(Cow<'static, str>, ArityMatch)> = HashSet::new();
        for m in &self.models {
            for rule in m.framework_summaries() {
                if seen.insert((rule.name.clone(), rule.arity)) {
                    out.push(rule);
                }
            }
        }
        out
    }

    fn lookup_framework_summary(&self, name: &str, argc: usize) -> Option<&Summary> {
        self.models
            .iter()
            .find_map(|m| m.lookup_framework_summary(name, argc))
    }

    fn has_any_framework_summary(&self, name: &str) -> bool {
        self.models
            .iter()
            .any(|m| m.has_any_framework_summary(name))
    }

    fn has_framework_callback_leaf(&self, leaf: &str) -> bool {
        self.models
            .iter()
            .any(|m| m.has_framework_callback_leaf(leaf))
    }

    fn build_reactive_taint(&self, ctx: &ReactiveTaintBuildCtx<'_>) -> ReactiveTaintIndex {
        let mut iter = self.models.iter();
        let Some(first) = iter.next() else {
            return ReactiveTaintIndex::from_reactive_model_bridges(ctx.module, ctx.reactive_model);
        };
        let mut acc = first.build_reactive_taint(ctx);
        for m in iter {
            acc.merge(m.build_reactive_taint(ctx));
        }
        acc
    }

    fn populate_reactive_view_edges(
        &self,
        ctx: &ReactiveTaintViewCtx<'_, '_>,
        index: &mut ReactiveTaintIndex,
        gap_edges: &mut BTreeMap<InstId, Vec<FuncId>>,
    ) {
        for m in &self.models {
            m.populate_reactive_view_edges(ctx, index, gap_edges);
        }

        let module = ctx.module();
        let surface = self.extract_bridge_surface(module, ctx.links());
        if surface.event_listeners.is_empty() || !surface.event_emits.iter().any(|em| em.from_host)
        {
            return;
        }

        let oracle = ctx.oracle();
        let mut listeners = Vec::new();
        for l in &surface.event_listeners {
            let mut cbs = resolve_callback_funcs(module, &oracle, l.callback, l.inst);
            if cbs.is_empty() {
                cbs = resolve_listener_callback_fids(module, ctx.static_lex_env(), l.callback);
            }
            if !cbs.is_empty() {
                listeners.push((l.event_name.as_deref(), l.channel_domain, cbs));
            }
        }
        if listeners.is_empty() {
            return;
        }

        let mut added_readers = false;
        for em in &surface.event_emits {
            if !em.from_host {
                continue;
            }
            let prop_arg_opt = match em.payload {
                BridgeEventPayload::Direct(v) => Some(v),
                BridgeEventPayload::ArrayElement {
                    array,
                    index: elem_idx,
                    direct_elem,
                } => direct_elem.or_else(|| {
                    find_synthesized_array_elem_load(module, em.block, em.inst, array, elem_idx)
                }),
            };
            let Some(prop_arg) = prop_arg_opt else {
                continue;
            };
            let Some(Inst {
                op:
                    Op::Call {
                        callee,
                        this,
                        kind: CallKind::Direct | CallKind::Dynamic,
                        ..
                    },
                ..
            }) = module.inst(em.inst)
            else {
                continue;
            };

            let mut matched: BTreeSet<FuncId> = BTreeSet::new();
            for &(listen_ev, listen_domain, ref cbs) in &listeners {
                let is_match = match (em.event_name.as_deref(), listen_ev) {
                    (Some(a), Some(b)) => a == b,
                    (None, _) | (_, None) => true,
                };
                if is_match {
                    let csym = channel_sym_or_any(listen_domain, em.event_sym);
                    for &cb_fid in cbs {
                        index.channel_global_readers.push((csym, cb_fid));
                        matched.insert(cb_fid);
                    }
                    added_readers = true;
                }
            }
            if matched.is_empty() {
                continue;
            }

            let recv = this.unwrap_or(*callee);
            let watch_funcs: Vec<FuncId> = matched.into_iter().collect();
            let dst = gap_edges.entry(em.inst).or_default();
            for &cb_fid in &watch_funcs {
                if !dst.contains(&cb_fid) {
                    dst.push(cb_fid);
                }
            }
            dst.sort();

            match index.declare_watch_calls.get_mut(&em.inst) {
                Some(existing) => {
                    existing.recv_this = recv;
                    existing.prop_arg = prop_arg;
                    for &cb_fid in &watch_funcs {
                        if !existing.watch_funcs.contains(&cb_fid) {
                            existing.watch_funcs.push(cb_fid);
                        }
                    }
                }
                None => {
                    index.declare_watch_calls.insert(
                        em.inst,
                        DeclareWatchInfo {
                            recv_this: recv,
                            prop_arg,
                            watch_funcs,
                        },
                    );
                }
            }
        }

        if added_readers {
            index.channel_global_readers.sort_unstable();
            index.channel_global_readers.dedup();
        }
    }
}

impl CompositePlatform {
    fn seed_channel_registry(&self, acc: &mut ReactiveModelIndex) {
        let mut reg = self.channel_registry.clone();
        for (name, _) in acc.channel_registry.iter() {
            let _ = reg.register(name);
        }
        acc.channel_registry = reg;
    }
}

fn collect_host_emitted_events(surface: &BridgeSurface) -> BTreeSet<&str> {
    let mut host_emitted_events: BTreeSet<&str> = BTreeSet::new();
    for em in &surface.event_emits {
        if em.from_host
            && let Some(ev) = em.event_name.as_deref().filter(|s| !s.is_empty())
        {
            host_emitted_events.insert(ev);
        }
    }
    host_emitted_events
}

fn scrub_wired_event_listener_fallbacks(
    module: &Module,
    lex_env: &StaticLexEnvIndex,
    surface: &BridgeSurface,
    host_emitted_events: &BTreeSet<&str>,
    plans: &mut [EntryPlan],
) {
    let mut wired_fids: BTreeSet<(FuncId, &'static str)> = BTreeSet::new();
    let mut preserve_fids: BTreeSet<(FuncId, &'static str)> = BTreeSet::new();
    let mut preserve_any_fids: BTreeSet<FuncId> = BTreeSet::new();

    for l in &surface.event_listeners {
        let cbs = resolve_listener_callback_fids(module, lex_env, l.callback);
        match l.unwired_payload_global {
            Some(pg) => {
                let is_wired = l
                    .event_name
                    .as_deref()
                    .is_some_and(|ev| host_emitted_events.contains(ev));
                for fid in cbs {
                    if is_wired {
                        wired_fids.insert((fid, pg));
                    } else {
                        preserve_fids.insert((fid, pg));
                    }
                }
            }
            None => {
                preserve_any_fids.extend(cbs);
            }
        }
    }

    if !wired_fids.is_empty() {
        for plan in plans {
            for comp in &mut plan.components {
                for hook in &mut comp.steady_calls {
                    if preserve_any_fids.contains(&hook.func) {
                        continue;
                    }
                    for arg in &mut hook.args {
                        if let LifecycleArgSpec::GlobalLoad(pg) = *arg
                            && wired_fids.contains(&(hook.func, pg))
                            && !preserve_fids.contains(&(hook.func, pg))
                        {
                            *arg = LifecycleArgSpec::Undefined;
                        }
                    }
                }
            }
        }
    }
}

fn assemble_composite_entry_plan(
    module: &Module,
    plans: Vec<EntryPlan>,
    surface: &BridgeSurface,
) -> EntryPlan {
    let bridge_init_fid = module.functions.iter().enumerate().find_map(|(fi, fd)| {
        (!fd.is_external
            && !fd.blocks.is_empty()
            && module.sym.resolve(fd.name) == Some(BRIDGE_INIT_FUNC))
        .then_some(FuncId::new(fi as u32))
    });

    let mut init_funcs = Vec::new();
    let mut seen_inits = BTreeSet::new();
    if let Some(bfid) = bridge_init_fid
        && seen_inits.insert(bfid)
    {
        init_funcs.push(bfid);
    }

    let harness_cfg = if plans.len() == 1 {
        plans[0].config.clone()
    } else {
        LifecycleHarnessConfig::default()
    };

    let mut shared_preamble = Vec::new();
    let mut pre_intern_syms = Vec::new();
    let mut components = Vec::new();

    for plan in plans {
        for fid in plan.init_funcs {
            if seen_inits.insert(fid) {
                init_funcs.push(fid);
            }
        }
        let preamble_offset = shared_preamble.len();
        shared_preamble.extend(plan.shared_preamble);
        for sym_name in plan.pre_intern_syms {
            if !pre_intern_syms.contains(&sym_name) {
                pre_intern_syms.push(sym_name);
            }
        }
        for mut comp in plan.components {
            if preamble_offset > 0 {
                offset_preamble_args(&mut comp.ctor_args, preamble_offset);
                for hook in &mut comp.creation_calls {
                    offset_preamble_args(&mut hook.args, preamble_offset);
                }
                for hook in &mut comp.steady_calls {
                    offset_preamble_args(&mut hook.args, preamble_offset);
                }
                for hook in &mut comp.teardown_calls {
                    offset_preamble_args(&mut hook.args, preamble_offset);
                }
            }
            components.push(comp);
        }
    }

    let mut scheduled_export_methods = BTreeSet::new();
    let mut export_steady_calls = Vec::new();
    for exp in &surface.module_exports {
        for fids in exp.methods.values() {
            for &mfid in fids {
                if scheduled_export_methods.insert(mfid)
                    && let Some(fd) = module.func(mfid)
                    && !fd.is_external
                    && !fd.blocks.is_empty()
                    && fd.kind != FunctionKind::Constructor
                {
                    export_steady_calls.push(LifecycleHookCall {
                        func: mfid,
                        args: Vec::new(),
                    });
                }
            }
        }
    }
    if !export_steady_calls.is_empty() {
        components.push(LifecycleComponentSpec {
            class_id: ClassId::new(0),
            ctor: FuncId::new(u32::MAX),
            ctor_args: Vec::new(),
            context_prop: None,
            creation_calls: Vec::new(),
            steady_calls: export_steady_calls,
            teardown_calls: Vec::new(),
        });
    }

    EntryPlan {
        config: harness_cfg,
        init_funcs,
        shared_preamble,
        pre_intern_syms,
        components,
        has_classes: !module.classes.is_empty(),
    }
}

fn offset_preamble_args(args: &mut [LifecycleArgSpec], offset: usize) {
    for arg in args {
        if let LifecycleArgSpec::SharedPreamble(idx) = arg {
            *arg = LifecycleArgSpec::SharedPreamble(*idx + offset);
        }
    }
}

fn resolve_listener_callback_fids(
    module: &Module,
    lex_env: &StaticLexEnvIndex,
    callback: ValueId,
) -> Vec<FuncId> {
    if let Some(fid) =
        peel_closure_func_with_policy(module, callback, CarrierPolicy::CALLABLE_NO_GENERATORS)
    {
        return vec![fid];
    }
    let root = peel_movs_and_hole_checks(module, callback);
    let Some(ValueDef::Inst(get_iid)) = module.value(root).map(|v| v.def) else {
        return Vec::new();
    };
    let Some(Op::GetLexVar { slot, kind, .. }) = module.inst(get_iid).map(|i| &i.op) else {
        return Vec::new();
    };
    if *kind == LexEnvKind::Patch {
        return Vec::new();
    }
    let target_slot = *slot;
    let target_eids: BTreeSet<u32> = lex_env.env_ids_at(get_iid).iter().copied().collect();
    if target_eids.is_empty() {
        return Vec::new();
    }
    let mut out = BTreeSet::new();
    for fd in &module.functions {
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                if let Some(Op::PutLexVar {
                    slot: pslot,
                    value,
                    kind: pkind,
                    ..
                }) = module.inst(iid).map(|i| &i.op)
                    && *pkind != LexEnvKind::Patch
                    && *pslot == target_slot
                    && lex_env
                        .env_ids_at(iid)
                        .iter()
                        .any(|e| target_eids.contains(e))
                    && let Some(fid) = peel_closure_func_with_policy(
                        module,
                        *value,
                        CarrierPolicy::CALLABLE_NO_GENERATORS,
                    )
                {
                    out.insert(fid);
                }
            }
        }
    }
    out.into_iter().collect()
}

/// Idempotently merge `src.sources`, `src.sinks`, and `src.extra_summaries` into
/// `dst` in deterministic order, OR-ing `dst.lifecycle_harness |= src.lifecycle_harness`.
pub fn apply_taint_config(dst: &mut TaintConfig, src: &TaintConfig) {
    dst.lifecycle_harness |= src.lifecycle_harness;

    let mut seen_sources: HashSet<SourceSpec> = dst.sources.iter().cloned().collect();
    for spec in &src.sources {
        if seen_sources.insert(spec.clone()) {
            dst.sources.push(spec.clone());
        }
    }

    let mut seen_sinks: HashSet<SinkSpec> = dst.sinks.iter().cloned().collect();
    for spec in &src.sinks {
        if seen_sinks.insert(spec.clone()) {
            dst.sinks.push(spec.clone());
        }
    }

    let mut seen_summaries: HashSet<(Cow<'static, str>, ArityMatch)> = dst
        .extra_summaries
        .iter()
        .map(|r| (r.name.clone(), r.arity))
        .collect();
    for rule in &src.extra_summaries {
        if seen_summaries.insert((rule.name.clone(), rule.arity)) {
            dst.extra_summaries.push(rule.clone());
        }
    }
}

/// Compose a unified [`TaintConfig`] backed by [`CompositePlatform::arc`]`(models)`
/// and idempotently folding every preset in `configs` via [`apply_taint_config`].
#[must_use]
pub fn compose_taint_configs(
    models: Vec<Arc<dyn TaintPlatformModel>>,
    configs: &[TaintConfig],
) -> TaintConfig {
    let mut out = TaintConfig {
        platform_model: Some(CompositePlatform::arc(models)),
        ..TaintConfig::default()
    };
    for cfg in configs {
        apply_taint_config(&mut out, cfg);
    }
    out
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::sync::Arc;

    use erek_analysis::bridge::{
        AnalysisPlatform, BridgeEventEmitSite, BridgeEventListenerSite, BridgeEventPayload,
        BridgeSurface,
    };
    use erek_analysis::callgraph::ChannelDomain;
    use erek_analysis::dataflow::heap::Rung0AliasOracle;
    use erek_analysis::dataflow::pta::{PtaConfig, Rung2AliasOracle, analyze_with_links_and_roots};
    use erek_analysis::dataflow::{Rung1AliasOracle, StaticLexEnvIndex};
    use erek_analysis::module_link::ModuleLinkTable;
    use erek_ir::{
        BlockId, CallKind, ClassData, ClassRole, Dialect, EnvBase, FrameAbi, FuncBuilder, FuncId,
        FuncRole, FunctionKind, InstId, LexEnvKind, Module, Op, Sym, Ty, ValueId, verify_module,
    };

    use super::{CompositePlatform, TaintPlatformModel, resolve_listener_callback_fids};
    use crate::driver::{SinkSpec, SourceSpec, TaintConfig, run_taint};
    use crate::gap::resolve_callback_funcs;
    use crate::oracle::Oracle;

    #[derive(Debug)]
    struct EventListenerTestModel {
        host_fn: FuncId,
        host_bb: BlockId,
        emit_cb_iid: InstId,
        emit_gen_iid: InstId,
        ev_cb_sym: Sym,
        ev_gen_sym: Sym,
        payload_val: ValueId,
        guest_fn: FuncId,
        guest_bb: BlockId,
        listen_cb_iid: InstId,
        cb_arg: ValueId,
        listen_gen_iid: InstId,
        gen_arg: ValueId,
        listen_async_gen_iid: InstId,
        async_gen_arg: ValueId,
        listen_lex_gen_iid: InstId,
        lex_gen_arg: ValueId,
        domain: ChannelDomain,
    }

    impl AnalysisPlatform for EventListenerTestModel {
        fn extract_bridge_surface_in_range(
            &self,
            _module: &Module,
            _links: &ModuleLinkTable,
            func_range: Range<usize>,
        ) -> BridgeSurface {
            let mut surf = BridgeSurface::default();
            if func_range.contains(&self.host_fn.index()) {
                surf.event_emits.push(BridgeEventEmitSite {
                    func: self.host_fn,
                    block: self.host_bb,
                    inst: self.emit_cb_iid,
                    event_name: Some("evt_cb".to_owned()),
                    event_sym: Some(self.ev_cb_sym),
                    payload: BridgeEventPayload::Direct(self.payload_val),
                    from_host: true,
                });
                surf.event_emits.push(BridgeEventEmitSite {
                    func: self.host_fn,
                    block: self.host_bb,
                    inst: self.emit_gen_iid,
                    event_name: Some("evt_gen".to_owned()),
                    event_sym: Some(self.ev_gen_sym),
                    payload: BridgeEventPayload::Direct(self.payload_val),
                    from_host: true,
                });
            }
            if func_range.contains(&self.guest_fn.index()) {
                surf.event_listeners.push(BridgeEventListenerSite {
                    func: self.guest_fn,
                    block: self.guest_bb,
                    inst: self.listen_cb_iid,
                    event_name: Some("evt_cb".to_owned()),
                    callback: self.cb_arg,
                    channel_domain: self.domain,
                    unwired_payload_global: None,
                });
                for (iid, arg) in [
                    (self.listen_gen_iid, self.gen_arg),
                    (self.listen_async_gen_iid, self.async_gen_arg),
                    (self.listen_lex_gen_iid, self.lex_gen_arg),
                ] {
                    surf.event_listeners.push(BridgeEventListenerSite {
                        func: self.guest_fn,
                        block: self.guest_bb,
                        inst: iid,
                        event_name: Some("evt_gen".to_owned()),
                        callback: arg,
                        channel_domain: self.domain,
                        unwired_payload_global: None,
                    });
                }
            }
            surf
        }
    }

    impl TaintPlatformModel for EventListenerTestModel {}

    #[test]
    fn resolve_listener_callback_fids_and_gap_reject_generator_objects_e2e() {
        let mut module = Module::new();
        let global_sym = module.sym.intern("L_GLOBAL;");
        let mut global_cls = ClassData::new(global_sym, global_sym);
        global_cls.role = ClassRole::Global;
        module.classes.push(global_cls);

        let dyn_params_0 = [Ty::Any, Ty::Any, Ty::Any];
        let dyn_params_1 = [Ty::Any, Ty::Any, Ty::Any, Ty::Any];
        let explicit_abi = FrameAbi {
            explicit: true,
            ..FrameAbi::DYNAMIC_DEFAULT
        };

        let sink_cb_sym = module.sym.intern("sink_cb");
        let sink_gen_sym = module.sym.intern("sink_gen");
        let secret_sym = module.sym.intern("HOST_SECRET");
        let bus_sym = module.sym.intern("EventBus");
        let emit_sym = module.sym.intern("emit");
        let on_sym = module.sym.intern("on");
        let hole_sym = module.sym.intern("cbLet");

        let cb_fn = {
            let name = module.sym.intern("listener_cb");
            let mut b = FuncBuilder::new(
                &mut module,
                name,
                FunctionKind::Function,
                Dialect::DynamicEcma,
                explicit_abi,
                &dyn_params_1,
            );
            let p_arg = b.param(3).expect("formal 0");
            let sink_fn = b.emit_val(
                Op::TryGetGlobal {
                    name: sink_cb_sym,
                    default: None,
                },
                Ty::Any,
            );
            let _ = b.emit_val(
                Op::Call {
                    callee: sink_fn,
                    this: None,
                    args: vec![p_arg],
                    kind: CallKind::Direct,
                },
                Ty::Any,
            );
            let u = b.const_undefined();
            b.ret(Some(u));
            b.finish()
        };

        let gen_fn = {
            let name = module.sym.intern("gen_body");
            let mut b = FuncBuilder::new(
                &mut module,
                name,
                FunctionKind::Generator,
                Dialect::DynamicEcma,
                explicit_abi,
                &dyn_params_1,
            );
            let p_arg = b.param(3).expect("formal 0");
            let sink_fn = b.emit_val(
                Op::TryGetGlobal {
                    name: sink_gen_sym,
                    default: None,
                },
                Ty::Any,
            );
            let _ = b.emit_val(
                Op::Call {
                    callee: sink_fn,
                    this: None,
                    args: vec![p_arg],
                    kind: CallKind::Direct,
                },
                Ty::Any,
            );
            let u = b.const_undefined();
            b.ret(Some(u));
            b.finish()
        };

        let async_gen_fn = {
            let name = module.sym.intern("async_gen_body");
            let mut b = FuncBuilder::new(
                &mut module,
                name,
                FunctionKind::AsyncGenerator,
                Dialect::DynamicEcma,
                explicit_abi,
                &dyn_params_1,
            );
            let p_arg = b.param(3).expect("formal 0");
            let sink_fn = b.emit_val(
                Op::TryGetGlobal {
                    name: sink_gen_sym,
                    default: None,
                },
                Ty::Any,
            );
            let _ = b.emit_val(
                Op::Call {
                    callee: sink_fn,
                    this: None,
                    args: vec![p_arg],
                    kind: CallKind::Direct,
                },
                Ty::Any,
            );
            let u = b.const_undefined();
            b.ret(Some(u));
            b.finish()
        };

        let (host_fn, host_bb, emit_cb_iid, emit_gen_iid, payload_val) = {
            let name = module.sym.intern("host_emitter");
            let mut b = FuncBuilder::new(
                &mut module,
                name,
                FunctionKind::Function,
                Dialect::DynamicEcma,
                explicit_abi,
                &dyn_params_0,
            );
            let bb = b.entry_block();
            let secret = b.emit_val(
                Op::TryGetGlobal {
                    name: secret_sym,
                    default: None,
                },
                Ty::Any,
            );
            let bus = b.emit_val(
                Op::TryGetGlobal {
                    name: bus_sym,
                    default: None,
                },
                Ty::Any,
            );
            let emit_callee = b.emit_val(
                Op::LoadProp {
                    object: bus,
                    name: emit_sym,
                },
                Ty::Any,
            );
            let ev_cb = b.const_str("evt_cb");
            let (emit_cb_iid, _) = b.emit_val_with_id(
                Op::Call {
                    callee: emit_callee,
                    this: Some(bus),
                    args: vec![ev_cb, secret],
                    kind: CallKind::Dynamic,
                },
                Ty::Any,
            );
            let ev_gen = b.const_str("evt_gen");
            let (emit_gen_iid, _) = b.emit_val_with_id(
                Op::Call {
                    callee: emit_callee,
                    this: Some(bus),
                    args: vec![ev_gen, secret],
                    kind: CallKind::Dynamic,
                },
                Ty::Any,
            );
            let u = b.const_undefined();
            b.ret(Some(u));
            (b.finish(), bb, emit_cb_iid, emit_gen_iid, secret)
        };

        let (
            main_fid,
            guest_bb,
            direct_cb,
            direct_gen,
            direct_async_gen,
            lex_cb,
            lex_gen,
            listen_cb_iid,
            listen_gen_iid,
            listen_async_gen_iid,
            listen_lex_gen_iid,
        ) = {
            let name = module.sym.intern("func_main_0");
            let mut b = FuncBuilder::new(
                &mut module,
                name,
                FunctionKind::Function,
                Dialect::DynamicEcma,
                explicit_abi,
                &dyn_params_0,
            );
            b.set_role(FuncRole::ModuleInit);
            let bb = b.entry_block();

            let _ = b.emit_val(
                Op::NewLexEnv {
                    parent: EnvBase::Current,
                    num_vars: 2,
                    kind: LexEnvKind::Plain,
                },
                Ty::Any,
            );
            let def_cb = b.emit_val(
                Op::DefineFunc {
                    body: cb_fn,
                    length: 1,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                },
                Ty::Any,
            );
            let clos_cb = b.emit_val(Op::AllocClosure { func: def_cb }, Ty::Any);
            let mov_cb = b.emit_val(Op::Mov { src: clos_cb }, Ty::Any);

            let def_gen = b.emit_val(
                Op::DefineFunc {
                    body: gen_fn,
                    length: 1,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                },
                Ty::Any,
            );
            let gen_obj = b.emit_val(Op::CreateGenerator { func: def_gen }, Ty::Any);

            let def_async_gen = b.emit_val(
                Op::DefineFunc {
                    body: async_gen_fn,
                    length: 1,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                },
                Ty::Any,
            );
            let async_gen_obj = b.emit_val(
                Op::CreateAsyncGenerator {
                    func: def_async_gen,
                },
                Ty::Any,
            );

            b.emit_void(Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: clos_cb,
                kind: LexEnvKind::Plain,
            });
            b.emit_void(Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                value: gen_obj,
                kind: LexEnvKind::Plain,
            });

            let get_cb = b.emit_val(
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
                Ty::Any,
            );
            b.emit_void(Op::ThrowUndefinedIfHoleWithName {
                name: hole_sym,
                value: get_cb,
            });
            let lex_cb_mov = b.emit_val(Op::Mov { src: get_cb }, Ty::Any);

            let get_gen = b.emit_val(
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 1,
                    kind: LexEnvKind::Plain,
                },
                Ty::Any,
            );
            b.emit_void(Op::ThrowUndefinedIfHoleWithName {
                name: hole_sym,
                value: get_gen,
            });
            let lex_gen_mov = b.emit_val(Op::Mov { src: get_gen }, Ty::Any);

            let bus = b.emit_val(
                Op::TryGetGlobal {
                    name: bus_sym,
                    default: None,
                },
                Ty::Any,
            );
            let on_callee = b.emit_val(
                Op::LoadProp {
                    object: bus,
                    name: on_sym,
                },
                Ty::Any,
            );
            let ev_cb = b.const_str("evt_cb");
            let (listen_cb_iid, _) = b.emit_val_with_id(
                Op::Call {
                    callee: on_callee,
                    this: Some(bus),
                    args: vec![ev_cb, lex_cb_mov],
                    kind: CallKind::Dynamic,
                },
                Ty::Any,
            );
            let ev_gen = b.const_str("evt_gen");
            let (listen_gen_iid, _) = b.emit_val_with_id(
                Op::Call {
                    callee: on_callee,
                    this: Some(bus),
                    args: vec![ev_gen, gen_obj],
                    kind: CallKind::Dynamic,
                },
                Ty::Any,
            );
            let (listen_async_gen_iid, _) = b.emit_val_with_id(
                Op::Call {
                    callee: on_callee,
                    this: Some(bus),
                    args: vec![ev_gen, async_gen_obj],
                    kind: CallKind::Dynamic,
                },
                Ty::Any,
            );
            let (listen_lex_gen_iid, _) = b.emit_val_with_id(
                Op::Call {
                    callee: on_callee,
                    this: Some(bus),
                    args: vec![ev_gen, lex_gen_mov],
                    kind: CallKind::Dynamic,
                },
                Ty::Any,
            );

            // Invoke `host_emitter()` after registering listeners so end-to-end taint runs both.
            let def_host = b.emit_val(
                Op::DefineFunc {
                    body: host_fn,
                    length: 0,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                },
                Ty::Any,
            );
            let _ = b.emit_val(
                Op::Call {
                    callee: def_host,
                    this: None,
                    args: Vec::new(),
                    kind: CallKind::Direct,
                },
                Ty::Any,
            );

            b.emit_void(Op::PopLexEnv);
            let u = b.const_undefined();
            b.ret(Some(u));
            (
                b.finish(),
                bb,
                mov_cb,
                gen_obj,
                async_gen_obj,
                lex_cb_mov,
                lex_gen_mov,
                listen_cb_iid,
                listen_gen_iid,
                listen_async_gen_iid,
                listen_lex_gen_iid,
            )
        };

        let vrep = verify_module(&module);
        assert!(
            vrep.is_ok(),
            "positive listener fixture must verify: {vrep:?}"
        );

        let links = ModuleLinkTable::build(&module);
        let lex_env = StaticLexEnvIndex::build(&module, &links);

        // 1. Direct `resolve_listener_callback_fids` checks on verifier-valid IR:
        assert_eq!(
            resolve_listener_callback_fids(&module, &lex_env, direct_cb),
            vec![cb_fn]
        );
        assert_eq!(
            resolve_listener_callback_fids(&module, &lex_env, lex_cb),
            vec![cb_fn]
        );
        for non_cb in [direct_gen, direct_async_gen, lex_gen] {
            assert!(
                resolve_listener_callback_fids(&module, &lex_env, non_cb).is_empty(),
                "generator object {non_cb:?} must not resolve via resolve_listener_callback_fids"
            );
        }

        // 2. `gap::resolve_callback_funcs` across Rung 0, Rung 1, and Rung 2:
        let cg = erek_analysis::callgraph::CallGraph::build_with_links(&module, &links);
        let r0 = Oracle::Rung0(Rung0AliasOracle::new(&module));
        let r1 = Oracle::rung1(Rung1AliasOracle::with_links(&module, &cg, &links, None));
        let pta_parts =
            analyze_with_links_and_roots(&module, &links, &cg, &PtaConfig::default(), None)
                .into_parts();
        let r2 = Oracle::rung2(Rung2AliasOracle::new(
            &module,
            pta_parts.tables,
            pta_parts.stats,
        ));
        for oracle in [&r0, &r1, &r2] {
            assert_eq!(
                resolve_callback_funcs(&module, oracle, direct_cb, listen_cb_iid),
                vec![cb_fn]
            );
            assert!(
                resolve_callback_funcs(&module, oracle, direct_gen, listen_gen_iid).is_empty(),
                "CreateGenerator object must not resolve as a callable callback in gap.rs"
            );
            assert!(
                resolve_callback_funcs(&module, oracle, direct_async_gen, listen_async_gen_iid)
                    .is_empty(),
                "CreateAsyncGenerator object must not resolve as a callable callback in gap.rs"
            );
            assert!(
                resolve_callback_funcs(&module, oracle, lex_gen, listen_lex_gen_iid).is_empty(),
                "lexical CreateGenerator object must not resolve as a callable callback in gap.rs"
            );
        }

        // 3. End-to-end `CompositePlatform` listener wiring (`populate_reactive_view_edges` + IFDS):
        let ev_cb_sym = module.sym.intern("evt_cb");
        let ev_gen_sym = module.sym.intern("evt_gen");
        let model = Arc::new(EventListenerTestModel {
            host_fn,
            host_bb,
            emit_cb_iid,
            emit_gen_iid,
            ev_cb_sym,
            ev_gen_sym,
            payload_val,
            guest_fn: main_fid,
            guest_bb,
            listen_cb_iid,
            cb_arg: lex_cb,
            listen_gen_iid,
            gen_arg: direct_gen,
            listen_async_gen_iid,
            async_gen_arg: direct_async_gen,
            listen_lex_gen_iid,
            lex_gen_arg: lex_gen,
            domain: ChannelDomain::new(4).expect("domain 4"),
        });
        let cfg = TaintConfig {
            sources: vec![SourceSpec::GlobalLoad {
                name: "HOST_SECRET".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_cb".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_gen".to_owned(),
                },
            ],
            platform_model: Some(CompositePlatform::arc(vec![model])),
            ..TaintConfig::default()
        };
        let report = run_taint(&module, &cfg);
        assert!(
            report.hits.iter().any(|h| h.sink == "sink_cb"),
            "valid AllocClosure listener callback must receive host event taint: {:?}",
            report.hits
        );
        assert!(
            !report.hits.iter().any(|h| h.sink == "sink_gen"),
            "CreateGenerator / CreateAsyncGenerator iterator objects must never fire as listener callbacks: {:?}",
            report.hits
        );

        // 4. Isolated unverified sub-fixture exercising defensive synthetic ValueId results
        //    on void `Op::ThrowUndefinedIfHoleWithName`:
        let mut unverified = module.clone();
        let unv_bb = unverified.func(main_fid).expect("main").blocks[0];
        let unv_term = unverified.blocks[unv_bb.index()]
            .insts
            .pop()
            .expect("terminator");
        let guard_iid = InstId::new(unverified.insts.len() as u32);
        let guard_vid = ValueId::new(unverified.values.len() as u32);
        unverified.values.push(erek_ir::Value {
            def: erek_ir::ValueDef::Inst(guard_iid),
            ty: Ty::Any,
        });
        unverified.insts.push(erek_ir::Inst {
            op: Op::ThrowUndefinedIfHoleWithName {
                name: hole_sym,
                value: lex_cb,
            },
            result: Some(guard_vid),
            block: unv_bb,
            loc: None,
        });
        unverified.blocks[unv_bb.index()].insts.push(guard_iid);
        unverified.blocks[unv_bb.index()].insts.push(unv_term);
        assert!(
            !verify_module(&unverified).is_ok(),
            "synthetic result on void ThrowUndefinedIfHoleWithName is intentionally unverified"
        );
        let unv_links = ModuleLinkTable::build(&unverified);
        let unv_lex = StaticLexEnvIndex::build(&unverified, &unv_links);
        assert_eq!(
            resolve_listener_callback_fids(&unverified, &unv_lex, guard_vid),
            vec![cb_fn],
            "defensive peel_movs_and_hole_checks must peel unverified hole-guard results"
        );
    }
}
