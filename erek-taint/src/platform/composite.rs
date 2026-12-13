//! Engine-neutral [`CompositePlatform`], [`CompositeNameRules`], and
//! [`TaintConfig`] composition helpers (`ADR-27`, `#125`).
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
    find_synthesized_array_elem_load,
};
use erek_analysis::callgraph::{ChannelCanaryPolicy, ChannelRegistry, ReactiveModelIndex};
use erek_analysis::dataflow::{StaticLexEnvIndex, peel_movs};
use erek_analysis::lifecycle::{
    EntryPlan, LifecycleArgSpec, LifecycleComponentSpec, LifecycleHarnessConfig, LifecycleHookCall,
    plan_module_init_entries,
};
use erek_analysis::module_link::{
    ModuleLinkTable, SpecifierPolicy, SpecifierPolicyChain,
    merge_ir_modules_owned_with_policy_chain,
};
use erek_ir::consts::Const;
use erek_ir::function::{Inst, ValueDef};
use erek_ir::id::{ClassId, FuncId, InstId, ValueId};
use erek_ir::module::{FunctionKind, Module};
use erek_ir::op::{CallKind, LexEnvKind, Op};

use crate::driver::{SinkSpec, SourceSpec, TaintConfig};
use crate::gap::resolve_callback_funcs;
use crate::reactive::{DeclareWatchInfo, ReactiveTaintIndex, channel_sym_or_any};
use crate::summary::Summary;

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

/// Framework-neutral [`TaintPlatformModel`] dynamically composing an ordered
/// sequence of child [`TaintPlatformModel`]s (`ADR-27`, `#125`).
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

    /// Prepare, merge, and wire `host_modules` and `guest_modules` across the
    /// channel-bound child [`AnalysisPlatform`]s of this [`CompositePlatform`].
    #[must_use]
    pub fn link_bridge_modules(
        &self,
        host_modules: Vec<(String, Module)>,
        guest_modules: Vec<(String, Module)>,
    ) -> (Module, BridgeLinkReport) {
        match self.models.as_ref() {
            [] => {
                if host_modules.is_empty() && guest_modules.is_empty() {
                    return (Module::new(), BridgeLinkReport::default());
                }
                let merged = merge_ir_modules_owned_with_policy_chain(
                    host_modules.into_iter().chain(guest_modules),
                    SpecifierPolicyChain::STANDARD,
                );
                (merged, BridgeLinkReport::default())
            }
            [only] => erek_analysis::bridge::link_bridge_modules(
                &**only,
                &**only,
                host_modules,
                guest_modules,
            ),
            [host, guest, ..] => erek_analysis::bridge::link_bridge_modules(
                &**host,
                &**guest,
                host_modules,
                guest_modules,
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

        let mut host_emitted_events: BTreeSet<&str> = BTreeSet::new();
        for em in &surface.event_emits {
            if em.from_host
                && let Some(ev) = em.event_name.as_deref().filter(|s| !s.is_empty())
            {
                host_emitted_events.insert(ev);
            }
        }

        if !host_emitted_events.is_empty() && !surface.event_listeners.is_empty() {
            let lex_env = StaticLexEnvIndex::build(module, links);
            let mut wired_fids: BTreeSet<(FuncId, &'static str)> = BTreeSet::new();
            let mut preserve_fids: BTreeSet<(FuncId, &'static str)> = BTreeSet::new();
            let mut preserve_any_fids: BTreeSet<FuncId> = BTreeSet::new();

            for l in &surface.event_listeners {
                let cbs = resolve_listener_callback_fids(module, &lex_env, l.callback);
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
                for plan in &mut plans {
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

    fn build_reactive_model(&self, module: &Module, links: &ModuleLinkTable) -> ReactiveModelIndex {
        let lex_env = StaticLexEnvIndex::build(module, links);
        self.build_reactive_model_with_lex_env(module, links, &lex_env)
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
        let mut reg = self.channel_registry.clone();
        for (name, _) in acc.channel_registry.iter() {
            let _ = reg.register(name);
        }
        acc.channel_registry = reg;
        for m in iter {
            acc.merge(m.build_reactive_model_with_lex_env(module, links, lex_env));
        }
        acc
    }

    fn framework_summaries(&self) -> Vec<(&'static str, Option<usize>, Summary)> {
        let mut out = Vec::new();
        let mut seen: HashSet<(&'static str, Option<usize>)> = HashSet::new();
        for m in &self.models {
            for (name, arity, summary) in m.framework_summaries() {
                if seen.insert((name, arity)) {
                    out.push((name, arity, summary));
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

fn offset_preamble_args(args: &mut [LifecycleArgSpec], offset: usize) {
    for arg in args {
        if let LifecycleArgSpec::SharedPreamble(idx) = arg {
            *arg = LifecycleArgSpec::SharedPreamble(*idx + offset);
        }
    }
}

fn peel_closure_func(module: &Module, mut val: ValueId) -> Option<FuncId> {
    let mut visited = BTreeSet::new();
    while visited.insert(val) {
        match module.value(val)?.def {
            ValueDef::Const(c) => match module.consts.get(c) {
                Some(Const::MethodRef { func, .. }) => return Some(*func),
                _ => return None,
            },
            ValueDef::Inst(iid) => match &module.inst(iid)?.op {
                Op::Mov { src }
                | Op::AllocClosure { func: src }
                | Op::DefineMethod { func: src, .. } => val = *src,
                Op::DefineFunc { body, .. } => return Some(*body),
                Op::LoadConst(c) => match module.consts.get(*c) {
                    Some(Const::MethodRef { func, .. }) => return Some(*func),
                    _ => return None,
                },
                _ => return None,
            },
            ValueDef::Param(_) | ValueDef::ExceptionParam(_) => return None,
        }
    }
    None
}

fn resolve_listener_callback_fids(
    module: &Module,
    lex_env: &StaticLexEnvIndex,
    callback: ValueId,
) -> Vec<FuncId> {
    if let Some(fid) = peel_closure_func(module, callback) {
        return vec![fid];
    }
    let root = peel_movs(module, callback);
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
                    && let Some(fid) = peel_closure_func(module, *value)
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

    let mut seen_summaries: HashSet<(String, Option<usize>)> = dst
        .extra_summaries
        .iter()
        .map(|(n, a, _)| (n.clone(), *a))
        .collect();
    for (name, arity, summary) in &src.extra_summaries {
        if seen_summaries.insert((name.clone(), *arity)) {
            dst.extra_summaries
                .push((name.clone(), *arity, summary.clone()));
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
