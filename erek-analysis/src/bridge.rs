//! Engine-neutral cross-VM module/event bridge protocol and coarse-phase
//! [`AnalysisPlatform`] adapter seam.
//!
//! Provides a 100% framework-neutral IR protocol connecting any host VM module
//! set (exporting native/host bridge modules and emitting/listening on cross-VM
//! events) with any guest VM module set (importing bridge modules and
//! listening/emitting on cross-VM events) over a unified [`erek_ir::Module`].

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::ops::Range;

use erek_ir::consts::{Const, ConstView};
use erek_ir::frame::FrameAbi;
use erek_ir::function::{Block, Edge, EdgeKind, FunctionData, Inst, Value, ValueDef};
use erek_ir::id::{BlockId, ClassId, ConstId, FuncId, InstId, Sym, ValueId};
use erek_ir::module::{ClassData, ClassRole, FuncRole, FunctionKind, Modifiers, Module};
use erek_ir::op::{CallKind, EnvBase, Op};
use erek_ir::ty::Ty;

use crate::callgraph::{ChannelCanaryPolicy, ChannelDomain, ReactiveModelIndex};
use crate::dataflow::heap::peel_movs;
use crate::execution::{CancelToken, ExecutionError, check_cancel};
pub use crate::facts::{ModuleFacts, ModuleShape, PrepareCtx, PrepareStatus};
use crate::lifecycle::EntryPlan;
use crate::module_link::{
    ModuleLinkTable, ModuleOriginMap, SpecifierPolicy, SpecifierPolicyChain,
    try_merge_ir_modules_with_origins_cancellable,
};

/// Name of the synthesized [`FuncRole::SyntheticHarness`] initializer function
/// instantiating exported cross-VM bridge modules and their method trampolines.
pub const BRIDGE_INIT_FUNC: &str = "__erek_bridge_init__";

/// Global binding prefix (`__erek_bridge_mod_<Name>`) storing each instantiated
/// cross-VM bridge module singleton.
pub const BRIDGE_MODULE_GLOBAL_PREFIX: &str = "__erek_bridge_mod_";

/// Global binding prefix (`__erek_bridge_evt_<EventName>`) storing cross-VM
/// event listener callbacks wired to matching event emitters.
pub const BRIDGE_EVENT_CB_GLOBAL_PREFIX: &str = "__erek_bridge_evt_";

const BRIDGE_HOST_CLASS_DESC: &str = "L__erek_bridge__;";
const BRIDGE_HOST_CLASS_NAME: &str = "__erek_bridge__";
const BRIDGE_COND_GLOBAL: &str = "__erek_bridge_cond__";

/// Declarative host-context object wiring synthesized for an exported bridge
/// module instance before and around constructor execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BridgeHostContextSpec {
    /// Global symbol loaded as the root host context (`""` when no root global is needed).
    pub root_context_global: &'static str,
    /// Properties on the synthesized wrapper context initialized to `root_context_global`.
    pub wrapper_context_props: &'static [&'static str],
    /// Properties on the synthesized wrapper context initialized to fresh empty objects.
    pub wrapper_fresh_obj_props: &'static [&'static str],
    /// Optional property on the bridge module instance storing the wrapper context.
    pub instance_wrapper_prop: Option<&'static str>,
    /// Optional property on the bridge module instance storing the root context directly.
    pub instance_root_prop: Option<&'static str>,
}

/// One bridge module implementation exported by a host (or guest) compilation unit.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BridgeModuleExport {
    /// Source class or module implementation name (diagnostic provenance).
    pub class_name: String,
    /// Bridge registry names under which this module is exposed across the bridge.
    pub registered_names: Vec<String>,
    /// Optional constructor [`FuncId`] invoked on the synthesized module instance.
    pub ctor: Option<FuncId>,
    /// Exported method name → candidate target [`FuncId`]s.
    pub methods: BTreeMap<String, Vec<FuncId>>,
    /// Optional host-context materialization spec for constructor/instance setup.
    pub host_context: Option<BridgeHostContextSpec>,
}

/// One static bridge module lookup site (`get("Mod")` / `getEnforcing("Mod")` / proxy read).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BridgeModuleImportSite {
    /// Enclosing function containing `inst`.
    pub func: FuncId,
    /// Basic block containing `inst`.
    pub block: BlockId,
    /// Instruction producing the imported bridge module reference.
    pub inst: InstId,
    /// Resolved constant bridge module name.
    pub module_name: String,
}

/// Payload representation of a cross-VM event emission site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BridgeEventPayload {
    /// Event payload passed directly as `ValueId`.
    Direct(ValueId),
    /// Event payload stored at constant `index` of an argument `array`.
    ArrayElement {
        /// Carrier array SSA value.
        array: ValueId,
        /// Zero-based constant element index inside `array`.
        index: u32,
        /// Optional pre-resolved element SSA value when statically known at extraction time.
        direct_elem: Option<ValueId>,
    },
}

/// One cross-VM event emission call site.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BridgeEventEmitSite {
    /// Enclosing function containing `inst`.
    pub func: FuncId,
    /// Basic block containing `inst`.
    pub block: BlockId,
    /// Emission call instruction.
    pub inst: InstId,
    /// Resolved constant event channel name (`None` when dynamic).
    pub event_name: Option<String>,
    /// Resolved interned [`Sym`] of `event_name`, when available.
    pub event_sym: Option<Sym>,
    /// Emitted payload descriptor.
    pub payload: BridgeEventPayload,
    /// `true` when emitted from the host side, `false` when emitted from the guest side.
    pub from_host: bool,
}

/// One cross-VM event listener registration call site.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BridgeEventListenerSite {
    /// Enclosing function containing `inst`.
    pub func: FuncId,
    /// Basic block containing `inst`.
    pub block: BlockId,
    /// Listener registration call instruction.
    pub inst: InstId,
    /// Resolved constant event channel name (`None` when dynamic).
    pub event_name: Option<String>,
    /// Registered listener callback SSA value.
    pub callback: ValueId,
    /// Optional fallback payload marker global when the event channel has no matching emitter.
    pub unwired_payload_global: Option<&'static str>,
    /// Associated [`ChannelDomain`] for intra-platform reactive/taint channel modeling.
    pub channel_domain: ChannelDomain,
}

/// Extracted cross-VM module and event bridge surface over a [`Module`] function range.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BridgeSurface {
    /// Exported bridge module implementations.
    pub module_exports: Vec<BridgeModuleExport>,
    /// Statically named bridge module import sites.
    pub module_imports: Vec<BridgeModuleImportSite>,
    /// Dynamic (non-constant-name) bridge module import instruction sites.
    pub dynamic_module_imports: Vec<InstId>,
    /// Cross-VM event emission sites with extracted payload descriptors.
    pub event_emits: Vec<BridgeEventEmitSite>,
    /// Count of recognized event emission calls whose event name or payload was unresolved.
    pub unresolved_emit_sites: usize,
    /// Cross-VM event listener registration sites.
    pub event_listeners: Vec<BridgeEventListenerSite>,
}

impl BridgeSurface {
    /// Whether this surface contains zero exports, imports, and event sites.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.module_exports.is_empty()
            && self.module_imports.is_empty()
            && self.dynamic_module_imports.is_empty()
            && self.event_emits.is_empty()
            && self.unresolved_emit_sites == 0
            && self.event_listeners.is_empty()
    }

    /// Append all exports, imports, and event sites from `other` into `self`.
    pub fn merge(&mut self, other: BridgeSurface) {
        self.module_exports.extend(other.module_exports);
        self.module_imports.extend(other.module_imports);
        for inst in other.dynamic_module_imports {
            if !self.dynamic_module_imports.contains(&inst) {
                self.dynamic_module_imports.push(inst);
            }
        }
        self.event_emits.extend(other.event_emits);
        self.unresolved_emit_sites = self
            .unresolved_emit_sites
            .saturating_add(other.unresolved_emit_sites);
        self.event_listeners.extend(other.event_listeners);
    }
}

/// Summary report produced by [`wire_bridge_surfaces`] / [`try_link_bridge_modules`] / [`link_bridge_modules`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BridgeLinkReport {
    /// Number of host [`Module`] inputs merged.
    pub host_module_count: usize,
    /// Number of guest [`Module`] inputs merged.
    pub guest_module_count: usize,
    /// Sorted names of all exported bridge modules.
    pub exported_bridge_modules: Vec<String>,
    /// Sorted names of exported bridge modules matched by at least one rewritten import site.
    pub linked_bridge_modules: Vec<String>,
    /// Number of static bridge module import sites rewritten to `TryGetGlobal`.
    pub rewritten_import_sites: usize,
    /// Number of static or dynamic bridge module import sites without a matching export.
    pub unresolved_import_sites: usize,
    /// Sorted event names wired between at least one emitter and one listener.
    pub linked_event_channels: Vec<String>,
    /// Count of unwired or dynamic event emission and listener sites.
    pub unresolved_event_sites: usize,
    /// Synthesized [`BRIDGE_INIT_FUNC`] [`FuncId`], when at least one export was wired.
    pub synthesized_init_func: Option<FuncId>,
}

/// Host or guest VM side of an input module in [`LinkedBridgeModules`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BridgeSide {
    /// Host VM module sequence passed to [`try_link_bridge_modules`].
    Host,
    /// Guest VM module sequence passed to [`try_link_bridge_modules`].
    Guest,
}

/// Pre-[`AnalysisPlatform::prepare_module`] arena lengths recorded for one
/// input [`Module`] streamed into [`try_link_bridge_modules`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BridgeInputBase {
    /// Originating [`BridgeSide`] (`Host` or `Guest`).
    pub side: BridgeSide,
    /// Zero-based module index within `side`.
    pub side_index: u32,
    /// Pre-`prepare_module` `module.classes.len()` (`< u32::MAX`).
    pub base_classes: u32,
    /// Pre-`prepare_module` `module.functions.len()` (`< u32::MAX`).
    pub base_funcs: u32,
    /// Pre-`prepare_module` `module.insts.len()` (`< u32::MAX`).
    pub base_insts: u32,
}

/// Pre-prepare vs. synthetic origin of a merged [`ClassId`] in [`LinkedBridgeModules`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BridgeClassOrigin {
    /// Originated in the lifted input module prior to [`AnalysisPlatform::prepare_module`].
    Input {
        /// Host or guest side of the input module.
        side: BridgeSide,
        /// Zero-based module index within `side`.
        side_index: u32,
        /// Original pre-prepare [`ClassId`] inside `(side, side_index)`.
        class_id: ClassId,
    },
    /// Appended by [`AnalysisPlatform::prepare_module`] on `(side, side_index)` prior to merging.
    PreparedSynthetic {
        /// Host or guest side of the prepared module.
        side: BridgeSide,
        /// Zero-based module index within `side`.
        side_index: u32,
    },
    /// Synthesized after merging during cross-VM bridge wiring (or outside merged input spans).
    BridgeSynthetic,
}

/// Pre-prepare vs. synthetic origin of a merged [`FuncId`] in [`LinkedBridgeModules`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BridgeFuncOrigin {
    /// Originated in the lifted input module prior to [`AnalysisPlatform::prepare_module`].
    Input {
        /// Host or guest side of the input module.
        side: BridgeSide,
        /// Zero-based module index within `side`.
        side_index: u32,
        /// Original pre-prepare [`FuncId`] inside `(side, side_index)`.
        func_id: FuncId,
    },
    /// Appended by [`AnalysisPlatform::prepare_module`] on `(side, side_index)` prior to merging.
    PreparedSynthetic {
        /// Host or guest side of the prepared module.
        side: BridgeSide,
        /// Zero-based module index within `side`.
        side_index: u32,
    },
    /// Synthesized after merging during cross-VM bridge wiring (such as
    /// [`BRIDGE_INIT_FUNC`] or method trampolines, or outside merged input spans).
    BridgeSynthetic,
}

/// Pre-prepare vs. synthetic origin of a merged [`InstId`] in [`LinkedBridgeModules`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BridgeInstOrigin {
    /// Originated in the lifted input module prior to [`AnalysisPlatform::prepare_module`].
    Input {
        /// Host or guest side of the input module.
        side: BridgeSide,
        /// Zero-based module index within `side`.
        side_index: u32,
        /// Original pre-prepare [`InstId`] inside `(side, side_index)`.
        inst_id: InstId,
    },
    /// Appended or spliced by [`AnalysisPlatform::prepare_module`] on `(side, side_index)` prior to merging.
    PreparedSynthetic {
        /// Host or guest side of the prepared module.
        side: BridgeSide,
        /// Zero-based module index within `side`.
        side_index: u32,
    },
    /// Synthesized after merging during cross-VM bridge wiring (such as
    /// trampoline bodies or spliced event-bus loads/calls, or outside merged input spans).
    BridgeSynthetic,
}

/// Output of [`try_link_bridge_modules`]: the unified hybrid [`Module`],
/// post-prepare [`ModuleOriginMap`], pre-prepare [`BridgeInputBase`] table,
/// and [`BridgeLinkReport`].
#[derive(Clone, Debug)]
pub struct LinkedBridgeModules {
    /// Unified host + guest [`Module`] with bridge trampolines, rewritten imports, and wired events.
    pub module: Module,
    /// Bidirectional `O(M)` post-prepare [`ModuleOriginMap`] across all merged host and guest modules.
    pub origins: ModuleOriginMap,
    /// Per-merged-module pre-`prepare_module` arena base lengths indexed by `module_index`.
    pub inputs: Box<[BridgeInputBase]>,
    /// Summary report of exported/linked bridge modules and wired event channels.
    pub report: BridgeLinkReport,
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<LinkedBridgeModules>();
};

impl LinkedBridgeModules {
    /// Classify and map a merged [`ClassId`] back to its pre-prepare [`BridgeClassOrigin`].
    #[must_use]
    pub fn resolve_class_origin(&self, merged: ClassId) -> BridgeClassOrigin {
        let Some(co) = self.origins.class_origin(merged) else {
            return BridgeClassOrigin::BridgeSynthetic;
        };
        let Some(base) = usize::try_from(co.module_index)
            .ok()
            .and_then(|idx| self.inputs.get(idx))
        else {
            return BridgeClassOrigin::BridgeSynthetic;
        };
        if co.class_id.raw() < base.base_classes {
            BridgeClassOrigin::Input {
                side: base.side,
                side_index: base.side_index,
                class_id: co.class_id,
            }
        } else {
            BridgeClassOrigin::PreparedSynthetic {
                side: base.side,
                side_index: base.side_index,
            }
        }
    }

    /// Classify and map a merged [`FuncId`] back to its pre-prepare [`BridgeFuncOrigin`].
    #[must_use]
    pub fn resolve_func_origin(&self, merged: FuncId) -> BridgeFuncOrigin {
        let Some(fo) = self.origins.func_origin(merged) else {
            return BridgeFuncOrigin::BridgeSynthetic;
        };
        let Some(base) = usize::try_from(fo.module_index)
            .ok()
            .and_then(|idx| self.inputs.get(idx))
        else {
            return BridgeFuncOrigin::BridgeSynthetic;
        };
        if fo.func_id.raw() < base.base_funcs {
            BridgeFuncOrigin::Input {
                side: base.side,
                side_index: base.side_index,
                func_id: fo.func_id,
            }
        } else {
            BridgeFuncOrigin::PreparedSynthetic {
                side: base.side,
                side_index: base.side_index,
            }
        }
    }

    /// Classify and map a merged [`InstId`] back to its pre-prepare [`BridgeInstOrigin`].
    #[must_use]
    pub fn resolve_inst_origin(&self, merged: InstId) -> BridgeInstOrigin {
        let Some(io) = self.origins.inst_origin(merged) else {
            return BridgeInstOrigin::BridgeSynthetic;
        };
        let Some(base) = usize::try_from(io.module_index)
            .ok()
            .and_then(|idx| self.inputs.get(idx))
        else {
            return BridgeInstOrigin::BridgeSynthetic;
        };
        if io.inst_id.raw() < base.base_insts {
            BridgeInstOrigin::Input {
                side: base.side,
                side_index: base.side_index,
                inst_id: io.inst_id,
            }
        } else {
            BridgeInstOrigin::PreparedSynthetic {
                side: base.side,
                side_index: base.side_index,
            }
        }
    }

    /// Map a pre-prepare `local` [`ClassId`] in `(side, side_index)` forward to its merged [`ClassId`].
    ///
    /// Returns `None` if `(side, side_index)` does not exist or `local.raw() >= base_classes`.
    #[must_use]
    pub fn merged_class_id(
        &self,
        side: BridgeSide,
        side_index: u32,
        local: ClassId,
    ) -> Option<ClassId> {
        let (merge_idx, base) = self.find_input_base(side, side_index)?;
        (local.raw() < base.base_classes)
            .then(|| self.origins.merged_class_id(merge_idx, local))
            .flatten()
    }

    /// Map a pre-prepare `local` [`FuncId`] in `(side, side_index)` forward to its merged [`FuncId`].
    ///
    /// Returns `None` if `(side, side_index)` does not exist or `local.raw() >= base_funcs`.
    #[must_use]
    pub fn merged_func_id(
        &self,
        side: BridgeSide,
        side_index: u32,
        local: FuncId,
    ) -> Option<FuncId> {
        let (merge_idx, base) = self.find_input_base(side, side_index)?;
        (local.raw() < base.base_funcs)
            .then(|| self.origins.merged_func_id(merge_idx, local))
            .flatten()
    }

    /// Map a pre-prepare `local` [`InstId`] in `(side, side_index)` forward to its merged [`InstId`].
    ///
    /// Returns `None` if `(side, side_index)` does not exist or `local.raw() >= base_insts`.
    #[must_use]
    pub fn merged_inst_id(
        &self,
        side: BridgeSide,
        side_index: u32,
        local: InstId,
    ) -> Option<InstId> {
        let (merge_idx, base) = self.find_input_base(side, side_index)?;
        (local.raw() < base.base_insts)
            .then(|| self.origins.merged_inst_id(merge_idx, local))
            .flatten()
    }

    fn find_input_base(
        &self,
        side: BridgeSide,
        side_index: u32,
    ) -> Option<(u32, &BridgeInputBase)> {
        let sidx = usize::try_from(side_index).ok()?;
        let fast_idx = match side {
            BridgeSide::Host => Some(sidx),
            BridgeSide::Guest => self.report.host_module_count.checked_add(sidx),
        };
        if let Some(idx) = fast_idx
            && let Some(base) = self.inputs.get(idx)
            && base.side == side
            && base.side_index == side_index
            && let Ok(merge_idx) = u32::try_from(idx)
        {
            return Some((merge_idx, base));
        }
        self.inputs
            .iter()
            .enumerate()
            .find(|(_, b)| b.side == side && b.side_index == side_index)
            .and_then(|(idx, b)| u32::try_from(idx).ok().map(|m| (m, b)))
    }
}

/// Composable platform analysis adapter supplying module-specifier policies,
/// lifecycle entry planning, reactive models, PTA canary thresholds, and
/// cross-VM [`BridgeSurface`] extraction across single-VM and hybrid bundles.
///
/// Called at coarse phase boundaries only — never inside hot IFDS or PTA inner loops.
pub trait AnalysisPlatform: std::fmt::Debug + Send + Sync {
    /// Primary [`SpecifierPolicy`] of this platform.
    fn specifier_policy(&self) -> SpecifierPolicy {
        SpecifierPolicy::STANDARD
    }

    /// Ordered [`SpecifierPolicyChain`] of this platform.
    fn specifier_policy_chain(&self) -> SpecifierPolicyChain {
        SpecifierPolicyChain::single(self.specifier_policy())
    }

    /// Return `true` when [`Self::prepare_module`] may mutate `module` and
    /// callers holding a shared [`Module`] must clone before invoking it.
    fn needs_prepare_module(&self, _module: &Module) -> bool {
        false
    }

    /// Pre-process or normalize an individual lifted [`Module`] in-place before merging.
    ///
    /// # Append-Only Arena Invariant
    ///
    /// Implementations may rewrite existing instruction [`Op`]s in-place, splice
    /// newly allocated [`InstId`]s into basic-block instruction lists, and append
    /// new synthetic classes, functions, blocks, instructions, values, and
    /// constants at the end of [`Module`] arenas, **never** compacting, deleting,
    /// or renumbering existing pre-prepare [`ClassId`] / [`FuncId`] / [`InstId`]
    /// indices `0..base_len`. [`BridgeInputBase`] and [`LinkedBridgeModules`]
    /// rely on `0..base_len` remaining stable for single-source pre-prepare
    /// origin resolution.
    fn prepare_module(&self, module: &mut Module) {
        let _ = module;
    }

    /// Pre-process `module` with copy-on-first-write [`std::borrow::Cow`]
    /// ownership and pass-through [`PrepareCtx`] index caching.
    ///
    /// - On [`std::borrow::Cow::Owned`]: runs [`Self::prepare_module`] in-place
    ///   and compares the pre/post [`ModuleShape`], returning
    ///   [`PrepareStatus::Unchanged`] (preserving `ctx`) when unmutated or
    ///   invalidating `ctx` and returning [`PrepareStatus::Mutated`] otherwise.
    /// - On [`std::borrow::Cow::Borrowed`]: when [`Self::needs_prepare_module`]
    ///   returns `true`, clones via [`std::borrow::Cow::to_mut`] and runs
    ///   [`Self::prepare_module`]; when `false`, probes [`Self::prepare_module`]
    ///   on a scratch clone so custom models overriding only
    ///   [`Self::prepare_module`] still promote `module` to
    ///   [`std::borrow::Cow::Owned`] and invalidate `ctx` if mutated while
    ///   leaving `module` borrowed and `ctx` valid when unchanged.
    fn prepare_module_cow(
        &self,
        module: &mut std::borrow::Cow<'_, Module>,
        ctx: &mut PrepareCtx,
    ) -> PrepareStatus {
        match module {
            std::borrow::Cow::Owned(owned) => {
                let before = crate::facts::ModuleShape::of(owned);
                self.prepare_module(owned);
                if before.matches(owned) {
                    PrepareStatus::Unchanged
                } else {
                    ctx.invalidate_after_in_place_mutation();
                    PrepareStatus::Mutated
                }
            }
            std::borrow::Cow::Borrowed(borrowed) => {
                let before = crate::facts::ModuleShape::of(borrowed);
                if self.needs_prepare_module(borrowed) {
                    let owned = module.to_mut();
                    self.prepare_module(owned);
                    if before.matches(owned) {
                        PrepareStatus::Unchanged
                    } else {
                        ctx.invalidate_after_in_place_mutation();
                        PrepareStatus::Mutated
                    }
                } else {
                    let mut probe = (*borrowed).clone();
                    self.prepare_module(&mut probe);
                    if before.matches(&probe) {
                        PrepareStatus::Unchanged
                    } else {
                        *module = std::borrow::Cow::Owned(probe);
                        ctx.invalidate_after_in_place_mutation();
                        PrepareStatus::Mutated
                    }
                }
            }
        }
    }

    /// Build the component/module-initializer [`EntryPlan`] for `module`.
    fn plan_entry(
        &self,
        module: &Module,
        links: &ModuleLinkTable,
        manifest_json: Option<&str>,
    ) -> EntryPlan {
        let _ = manifest_json;
        crate::lifecycle::plan_module_init_entries(module, links)
    }

    /// Build the component/module-initializer [`EntryPlan`] for `module`,
    /// reusing or populating cached structural indexes inside `ctx`.
    fn plan_entry_with_ctx(
        &self,
        module: &Module,
        ctx: &mut PrepareCtx,
        manifest_json: Option<&str>,
    ) -> EntryPlan {
        let links = ctx.ensure_links(module);
        self.plan_entry(module, links, manifest_json)
    }

    /// Build the pre-indexed [`ReactiveModelIndex`] for `module`.
    fn build_reactive_model(&self, module: &Module, links: &ModuleLinkTable) -> ReactiveModelIndex {
        let lex_env = crate::dataflow::StaticLexEnvIndex::build(module, links);
        ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(module, links, &lex_env)
    }

    /// Build the pre-indexed [`ReactiveModelIndex`] for `module`, reusing or
    /// populating cached structural indexes inside `ctx`.
    fn build_reactive_model_with_ctx(
        &self,
        module: &Module,
        ctx: &mut PrepareCtx,
    ) -> ReactiveModelIndex {
        let links = ctx.ensure_links(module);
        self.build_reactive_model(module, links)
    }

    /// Return the Rung-2 PTA [`ChannelCanaryPolicy`] for this platform.
    fn canary_policy(&self) -> ChannelCanaryPolicy {
        ChannelCanaryPolicy::default()
    }

    /// Extract the cross-VM [`BridgeSurface`] over `module.functions[func_range]`.
    fn extract_bridge_surface_in_range(
        &self,
        module: &Module,
        links: &ModuleLinkTable,
        func_range: Range<usize>,
    ) -> BridgeSurface {
        let _ = (module, links, func_range);
        BridgeSurface::default()
    }

    /// Extract the cross-VM [`BridgeSurface`] across all functions in `module`.
    fn extract_bridge_surface(&self, module: &Module, links: &ModuleLinkTable) -> BridgeSurface {
        self.extract_bridge_surface_in_range(module, links, 0..module.functions.len())
    }
}

/// Resolve `val` (peeling `Op::Mov` chains) to a non-negative `u32` constant
/// from integer, exact integer-valued float, or decimal-string pool constants.
#[must_use]
pub fn const_u32_of(module: &Module, val: ValueId) -> Option<u32> {
    let root = peel_movs(module, val);
    let cid = match module.value(root)?.def {
        ValueDef::Const(c) => c,
        ValueDef::Inst(iid) => match &module.inst(iid)?.op {
            Op::LoadConst(c) => *c,
            _ => return None,
        },
        ValueDef::Param(_) | ValueDef::ExceptionParam(_) => return None,
    };
    match module.consts.get(cid)? {
        ConstView::Int32(v) if (v as i32) >= 0 => Some(v),
        ConstView::Int64(v) => u32::try_from(v).ok(),
        ConstView::UInt64(v) => u32::try_from(v).ok(),
        ConstView::Float32(bits) => {
            let f = f32::from_bits(bits);
            (f.is_finite() && f >= 0.0 && f <= (u32::MAX as f32) && f.fract() == 0.0)
                .then_some(f as u32)
        }
        ConstView::Number(bits) => {
            let f = f64::from_bits(bits);
            (f.is_finite() && f >= 0.0 && f <= f64::from(u32::MAX) && f.fract() == 0.0)
                .then_some(f as u32)
        }
        ConstView::String(sym) => {
            let s = module.sym.resolve(sym)?;
            (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
                .then(|| s.parse::<u32>().ok())
                .flatten()
        }
        _ => None,
    }
}

/// Locate the SSA result of a synthesized `Op::LoadPropIdx { object, index }`
/// appended strictly after `anchor_inst` in `block` reading `array_val[elem_index]`.
#[must_use]
pub fn find_synthesized_array_elem_load(
    module: &Module,
    block: BlockId,
    anchor_inst: InstId,
    array_val: ValueId,
    elem_index: u32,
) -> Option<ValueId> {
    let bb = module.block(block)?;
    let pos = bb.insts.iter().position(|&iid| iid == anchor_inst)?;
    let target_arr = peel_movs(module, array_val);
    for &iid in &bb.insts[pos + 1..] {
        let Some(inst) = module.inst(iid) else {
            continue;
        };
        if let Op::LoadPropIdx { object, index } = &inst.op
            && peel_movs(module, *object) == target_arr
            && const_u32_of(module, *index) == Some(elem_index)
        {
            return inst.result;
        }
    }
    None
}

#[derive(Default)]
struct MergedExportSpec {
    ctors: Vec<FuncId>,
    methods: BTreeMap<String, Vec<FuncId>>,
    host_context: Option<BridgeHostContextSpec>,
}

/// Synthesize [`BRIDGE_INIT_FUNC`] trampolines, rewrite matched bridge module
/// imports in-place, and wire cross-VM event emitters and listeners on `m`.
///
/// # Panics
///
/// Panics only if arena/symbol/constant capacity reaches `u32::MAX`. Fallible
/// callers should use [`try_link_bridge_modules`].
pub fn wire_bridge_surfaces(
    m: &mut Module,
    host_module_count: usize,
    guest_module_count: usize,
    surface: &BridgeSurface,
) -> BridgeLinkReport {
    match try_wire_bridge_surfaces_with_guest_start(
        m,
        host_module_count,
        guest_module_count,
        None,
        surface,
        None,
    ) {
        Ok(report) => report,
        Err(err) => panic!(
            "wire_bridge_surfaces exceeded resource limit (use try_link_bridge_modules to handle): {err}"
        ),
    }
}

#[inline]
fn checked_bridge_len_u32(len: usize, arena_name: &'static str) -> Result<u32, ExecutionError> {
    u32::try_from(len)
        .ok()
        .filter(|&n| n < u32::MAX)
        .ok_or_else(|| ExecutionError::ResourceLimit {
            stage: "bridge_link",
            detail: format!("{arena_name} count reached u32::MAX sentinel limit ({len})"),
        })
}

fn validate_bridge_module_arenas(m: &Module) -> Result<(), ExecutionError> {
    let _ = checked_bridge_len_u32(m.classes.len(), "classes")?;
    let _ = checked_bridge_len_u32(m.functions.len(), "functions")?;
    let _ = checked_bridge_len_u32(m.blocks.len(), "blocks")?;
    let _ = checked_bridge_len_u32(m.insts.len(), "insts")?;
    let _ = checked_bridge_len_u32(m.values.len(), "values")?;
    let _ = checked_bridge_len_u32(m.module_records.len(), "module_records")?;
    Ok(())
}

#[inline]
fn try_push_arena<T>(
    arena: &mut Vec<T>,
    elem: T,
    arena_name: &'static str,
) -> Result<u32, ExecutionError> {
    let next_len = arena
        .len()
        .checked_add(1)
        .ok_or_else(|| ExecutionError::ResourceLimit {
            stage: "bridge_link",
            detail: format!("{arena_name} length overflowed usize"),
        })?;
    let _ = checked_bridge_len_u32(next_len, arena_name)?;
    let raw = arena.len() as u32;
    if arena.len() == arena.capacity() {
        arena
            .try_reserve(1)
            .map_err(|err| ExecutionError::ResourceLimit {
                stage: "bridge_link",
                detail: format!("failed to reserve {arena_name} slot: {err}"),
            })?;
    }
    arena.push(elem);
    Ok(raw)
}

#[inline]
fn try_intern_bridge_sym(m: &mut Module, s: &str) -> Result<Sym, ExecutionError> {
    m.sym
        .try_intern(s)
        .map_err(|err| ExecutionError::ResourceLimit {
            stage: "bridge_link",
            detail: err.to_string(),
        })
}

#[inline]
fn try_push_bridge_const(m: &mut Module, c: Const) -> Result<ConstId, ExecutionError> {
    m.consts
        .try_push(c)
        .map_err(|err| ExecutionError::ResourceLimit {
            stage: "bridge_link",
            detail: err.to_string(),
        })
}

#[inline]
fn try_intern_bridge_const(m: &mut Module, c: Const) -> Result<ConstId, ExecutionError> {
    m.consts
        .try_intern(c)
        .map_err(|err| ExecutionError::ResourceLimit {
            stage: "bridge_link",
            detail: err.to_string(),
        })
}

fn try_wire_bridge_surfaces_with_guest_start(
    m: &mut Module,
    host_module_count: usize,
    guest_module_count: usize,
    guest_func_start: Option<usize>,
    surface: &BridgeSurface,
    cancel: Option<&CancelToken>,
) -> Result<BridgeLinkReport, ExecutionError> {
    check_cancel(cancel)?;
    validate_bridge_module_arenas(m)?;

    let mut specs_by_name: BTreeMap<String, MergedExportSpec> = BTreeMap::new();
    for exp in &surface.module_exports {
        for reg_name in &exp.registered_names {
            if reg_name.is_empty() {
                continue;
            }
            let spec = specs_by_name.entry(reg_name.clone()).or_default();
            if let Some(ctor_fid) = exp.ctor
                && !spec.ctors.contains(&ctor_fid)
            {
                spec.ctors.push(ctor_fid);
            }
            for (method_name, fids) in &exp.methods {
                if method_name.is_empty() {
                    continue;
                }
                let dst = spec.methods.entry(method_name.clone()).or_default();
                for &fid in fids {
                    if !dst.contains(&fid) {
                        dst.push(fid);
                    }
                }
            }
            if spec.host_context.is_none() {
                spec.host_context = exp.host_context;
            }
        }
    }

    let exported_bridge_modules: Vec<String> = specs_by_name.keys().cloned().collect();
    let mut synthesized_init_func = None;

    if !m.functions.is_empty() && !specs_by_name.is_empty() {
        let synth_frame_abi = derive_synth_frame_abi(
            m,
            host_module_count,
            guest_module_count,
            guest_func_start,
            surface,
        );
        let bridge_desc = try_intern_bridge_sym(m, BRIDGE_HOST_CLASS_DESC)?;
        let bridge_name = try_intern_bridge_sym(m, BRIDGE_HOST_CLASS_NAME)?;
        let mut bridge_cls = ClassData::new(bridge_desc, bridge_name);
        bridge_cls.role = ClassRole::Global;
        let bridge_cid = ClassId::new(try_push_arena(&mut m.classes, bridge_cls, "classes")?);

        let init_sym = try_intern_bridge_sym(m, BRIDGE_INIT_FUNC)?;
        let init_fid = try_push_bridge_func(
            m,
            bridge_cid,
            init_sym,
            FunctionKind::Function,
            Modifiers::PUBLIC.union(Modifiers::STATIC),
            synth_frame_abi,
            FuncRole::SyntheticHarness,
            0,
        )?;
        let b_init = try_alloc_block(m, init_fid)?;
        let empty_shape =
            m.consts
                .try_push_object([])
                .map_err(|err| ExecutionError::ResourceLimit {
                    stage: "bridge_link",
                    detail: err.to_string(),
                })?;
        let mut host_ctx_cache: BTreeMap<BridgeHostContextSpec, (ValueId, Option<ValueId>)> =
            BTreeMap::new();

        for (mod_name, spec) in &specs_by_name {
            check_cancel(cancel)?;
            let tm_inst = try_emit_block_val(m, b_init, Op::AllocObject { shape: empty_shape })?;
            if let Some(ctx_spec) = spec.host_context {
                let (wrapper_ctx, root_ctx) = if let Some(&cached) = host_ctx_cache.get(&ctx_spec) {
                    cached
                } else {
                    let root_ctx = if ctx_spec.root_context_global.is_empty() {
                        None
                    } else {
                        let rsym = try_intern_bridge_sym(m, ctx_spec.root_context_global)?;
                        Some(try_emit_block_val(
                            m,
                            b_init,
                            Op::TryGetGlobal {
                                name: rsym,
                                default: None,
                            },
                        )?)
                    };
                    let wrapper_ctx =
                        try_emit_block_val(m, b_init, Op::AllocObject { shape: empty_shape })?;
                    if let Some(rc) = root_ctx {
                        for &prop in ctx_spec.wrapper_context_props {
                            let psym = try_intern_bridge_sym(m, prop)?;
                            try_emit_block_void(
                                m,
                                b_init,
                                Op::StoreProp {
                                    object: wrapper_ctx,
                                    name: psym,
                                    value: rc,
                                },
                            )?;
                        }
                    }
                    for &prop in ctx_spec.wrapper_fresh_obj_props {
                        let fresh =
                            try_emit_block_val(m, b_init, Op::AllocObject { shape: empty_shape })?;
                        let psym = try_intern_bridge_sym(m, prop)?;
                        try_emit_block_void(
                            m,
                            b_init,
                            Op::StoreProp {
                                object: wrapper_ctx,
                                name: psym,
                                value: fresh,
                            },
                        )?;
                    }
                    host_ctx_cache.insert(ctx_spec, (wrapper_ctx, root_ctx));
                    (wrapper_ctx, root_ctx)
                };
                if let Some(wprop) = ctx_spec.instance_wrapper_prop {
                    let wsym = try_intern_bridge_sym(m, wprop)?;
                    try_emit_block_void(
                        m,
                        b_init,
                        Op::StoreProp {
                            object: tm_inst,
                            name: wsym,
                            value: wrapper_ctx,
                        },
                    )?;
                }
                if let (Some(rprop), Some(rc)) = (ctx_spec.instance_root_prop, root_ctx) {
                    let rsym = try_intern_bridge_sym(m, rprop)?;
                    try_emit_block_void(
                        m,
                        b_init,
                        Op::StoreProp {
                            object: tm_inst,
                            name: rsym,
                            value: rc,
                        },
                    )?;
                }
                for &ctor_fid in &spec.ctors {
                    if is_invocable_internal(m, ctor_fid) {
                        let callee = try_const_method_val(m, ctor_fid)?;
                        let _ = try_emit_block_val(
                            m,
                            b_init,
                            Op::Call {
                                callee,
                                this: Some(tm_inst),
                                args: vec![wrapper_ctx],
                                kind: CallKind::Direct,
                            },
                        )?;
                        if let Some(wprop) = ctx_spec.instance_wrapper_prop {
                            let wsym = try_intern_bridge_sym(m, wprop)?;
                            try_emit_block_void(
                                m,
                                b_init,
                                Op::StoreProp {
                                    object: tm_inst,
                                    name: wsym,
                                    value: wrapper_ctx,
                                },
                            )?;
                        }
                    }
                }
            } else {
                for &ctor_fid in &spec.ctors {
                    if is_invocable_internal(m, ctor_fid) {
                        let callee = try_const_method_val(m, ctor_fid)?;
                        let _ = try_emit_block_val(
                            m,
                            b_init,
                            Op::Call {
                                callee,
                                this: Some(tm_inst),
                                args: Vec::new(),
                                kind: CallKind::Direct,
                            },
                        )?;
                    }
                }
            }

            let mod_global_sym =
                try_intern_bridge_sym(m, &format!("{BRIDGE_MODULE_GLOBAL_PREFIX}{mod_name}"))?;
            for (method_name, fids) in &spec.methods {
                let invocable: Vec<FuncId> = fids
                    .iter()
                    .copied()
                    .filter(|&fid| is_invocable_internal(m, fid))
                    .collect();
                if invocable.is_empty() {
                    continue;
                }
                let (tramp_fid, formal_arity) = try_synthesize_method_trampoline(
                    m,
                    bridge_cid,
                    mod_name,
                    method_name,
                    mod_global_sym,
                    synth_frame_abi,
                    &invocable,
                )?;
                let def_fn = try_emit_block_val(
                    m,
                    b_init,
                    Op::DefineFunc {
                        body: tramp_fid,
                        env: EnvBase::Current,
                        captures: Vec::new(),
                        length: formal_arity as u16,
                    },
                )?;
                let closure = try_emit_block_val(m, b_init, Op::AllocClosure { func: def_fn })?;
                let msym = try_intern_bridge_sym(m, method_name)?;
                try_emit_block_void(
                    m,
                    b_init,
                    Op::StoreProp {
                        object: tm_inst,
                        name: msym,
                        value: closure,
                    },
                )?;
            }

            try_emit_block_void(
                m,
                b_init,
                Op::StoreGlobal {
                    name: mod_global_sym,
                    value: tm_inst,
                },
            )?;
        }

        try_emit_block_void(m, b_init, Op::Return { value: None })?;
        synthesized_init_func = Some(init_fid);
    }

    check_cancel(cancel)?;

    // Rewrite static bridge module import sites in-place.
    let mut seen_imports: BTreeSet<InstId> = BTreeSet::new();
    let mut linked_mods_set: BTreeSet<String> = BTreeSet::new();
    let mut rewritten_import_sites = 0usize;
    let mut unresolved_import_sites = 0usize;

    for (site_idx, site) in surface.module_imports.iter().enumerate() {
        if (site_idx & 255) == 0 {
            check_cancel(cancel)?;
        }
        if !seen_imports.insert(site.inst) {
            continue;
        }
        let can_rewrite = specs_by_name.contains_key(&site.module_name)
            && m.inst(site.inst)
                .is_some_and(|i| i.result.is_some() && !i.op.is_terminator());
        if can_rewrite {
            let glob_sym = try_intern_bridge_sym(
                m,
                &format!("{BRIDGE_MODULE_GLOBAL_PREFIX}{}", site.module_name),
            )?;
            if let Some(inst) = m.inst_mut(site.inst) {
                inst.op = Op::TryGetGlobal {
                    name: glob_sym,
                    default: None,
                };
            }
            rewritten_import_sites += 1;
            linked_mods_set.insert(site.module_name.clone());
        } else {
            unresolved_import_sites += 1;
        }
    }
    for &dyn_inst in &surface.dynamic_module_imports {
        if seen_imports.insert(dyn_inst) {
            unresolved_import_sites += 1;
        }
    }

    // Wire cross-VM event emitters and listeners via a per-`BlockId` batch splice.
    let mut block_inst_sets: BTreeMap<BlockId, HashSet<InstId>> = BTreeMap::new();
    let mut pending_insertions: BTreeMap<BlockId, BTreeMap<InstId, Vec<InstId>>> = BTreeMap::new();

    let mut listener_events: BTreeSet<&str> = BTreeSet::new();
    for l in &surface.event_listeners {
        if let Some(ev) = l.event_name.as_deref().filter(|s| !s.is_empty())
            && block_has_non_term_inst_cached(m, &mut block_inst_sets, l.block, l.inst)
        {
            listener_events.insert(ev);
        }
    }

    let mut unresolved_event_sites = surface.unresolved_emit_sites;
    let mut wired_events: BTreeSet<String> = BTreeSet::new();

    for (em_idx, em) in surface.event_emits.iter().enumerate() {
        if (em_idx & 255) == 0 {
            check_cancel(cancel)?;
        }
        if let Some(ev) = em.event_name.as_deref().filter(|s| !s.is_empty())
            && listener_events.contains(ev)
            && block_has_non_term_inst_cached(m, &mut block_inst_sets, em.block, em.inst)
        {
            let ev_glob_sym =
                try_intern_bridge_sym(m, &format!("{BRIDGE_EVENT_CB_GLOBAL_PREFIX}{ev}"))?;
            match em.payload {
                BridgeEventPayload::Direct(pval) => {
                    let (cb_iid, cb_val) = try_alloc_detached_inst_val(
                        m,
                        em.block,
                        Op::TryGetGlobal {
                            name: ev_glob_sym,
                            default: None,
                        },
                    )?;
                    let (call_iid, _) = try_alloc_detached_inst_val(
                        m,
                        em.block,
                        Op::Call {
                            callee: cb_val,
                            this: None,
                            args: vec![pval],
                            kind: CallKind::Dynamic,
                        },
                    )?;
                    queue_insts_after(
                        &mut pending_insertions,
                        em.block,
                        em.inst,
                        &[cb_iid, call_iid],
                    );
                }
                BridgeEventPayload::ArrayElement { array, index, .. } => {
                    let c_idx = try_intern_bridge_const(m, Const::Int32(index))?;
                    let (idx_iid, idx_val) =
                        try_alloc_detached_inst_val(m, em.block, Op::LoadConst(c_idx))?;
                    let (pval_iid, pval) = try_alloc_detached_inst_val(
                        m,
                        em.block,
                        Op::LoadPropIdx {
                            object: array,
                            index: idx_val,
                        },
                    )?;
                    let (cb_iid, cb_val) = try_alloc_detached_inst_val(
                        m,
                        em.block,
                        Op::TryGetGlobal {
                            name: ev_glob_sym,
                            default: None,
                        },
                    )?;
                    let (call_iid, _) = try_alloc_detached_inst_val(
                        m,
                        em.block,
                        Op::Call {
                            callee: cb_val,
                            this: None,
                            args: vec![pval],
                            kind: CallKind::Dynamic,
                        },
                    )?;
                    queue_insts_after(
                        &mut pending_insertions,
                        em.block,
                        em.inst,
                        &[idx_iid, pval_iid, cb_iid, call_iid],
                    );
                }
            }
            wired_events.insert(ev.to_owned());
        } else {
            unresolved_event_sites += 1;
        }
    }

    for (l_idx, l) in surface.event_listeners.iter().enumerate() {
        if (l_idx & 255) == 0 {
            check_cancel(cancel)?;
        }
        if let Some(ev) = l.event_name.as_deref().filter(|s| !s.is_empty())
            && wired_events.contains(ev)
            && block_has_non_term_inst_cached(m, &mut block_inst_sets, l.block, l.inst)
        {
            let ev_glob_sym =
                try_intern_bridge_sym(m, &format!("{BRIDGE_EVENT_CB_GLOBAL_PREFIX}{ev}"))?;
            let st_iid = try_alloc_detached_inst_void(
                m,
                l.block,
                Op::StoreGlobal {
                    name: ev_glob_sym,
                    value: l.callback,
                },
            )?;
            queue_insts_after(&mut pending_insertions, l.block, l.inst, &[st_iid]);
        } else {
            unresolved_event_sites += 1;
        }
    }

    flush_queued_insts(m, pending_insertions);
    validate_bridge_module_arenas(m)?;

    Ok(BridgeLinkReport {
        host_module_count,
        guest_module_count,
        exported_bridge_modules,
        linked_bridge_modules: linked_mods_set.into_iter().collect(),
        rewritten_import_sites,
        unresolved_import_sites,
        linked_event_channels: wired_events.into_iter().collect(),
        unresolved_event_sites,
        synthesized_init_func,
    })
}

enum SideName<HS, GS> {
    Host(HS),
    Guest(GS),
}

impl<HS: AsRef<str>, GS: AsRef<str>> AsRef<str> for SideName<HS, GS> {
    #[inline]
    fn as_ref(&self) -> &str {
        match self {
            Self::Host(s) => s.as_ref(),
            Self::Guest(s) => s.as_ref(),
        }
    }
}

struct BridgePrepStream<'a, HI, GI> {
    host_platform: &'a dyn AnalysisPlatform,
    guest_platform: &'a dyn AnalysisPlatform,
    host_iter: Option<HI>,
    guest_iter: GI,
    cancel: Option<&'a CancelToken>,
    inputs: Vec<BridgeInputBase>,
    host_module_count: usize,
    guest_module_count: usize,
    host_func_end: usize,
    aborted: Option<ExecutionError>,
}

impl<HI, GI, HS, GS> BridgePrepStream<'_, HI, GI>
where
    HI: Iterator<Item = (HS, Module)>,
    GI: Iterator<Item = (GS, Module)>,
{
    fn prepare_one(&mut self, side: BridgeSide, mut m: Module) -> Result<Module, ExecutionError> {
        check_cancel(self.cancel)?;
        validate_bridge_module_arenas(&m)?;

        let side_count = match side {
            BridgeSide::Host => self.host_module_count,
            BridgeSide::Guest => self.guest_module_count,
        };
        let side_index = checked_bridge_len_u32(side_count, "modules")?;
        let next_total =
            self.inputs
                .len()
                .checked_add(1)
                .ok_or_else(|| ExecutionError::ResourceLimit {
                    stage: "bridge_link",
                    detail: "total bridge modules count overflowed usize".to_owned(),
                })?;
        let _ = checked_bridge_len_u32(next_total, "modules")?;

        let base_classes = checked_bridge_len_u32(m.classes.len(), "classes")?;
        let base_funcs = checked_bridge_len_u32(m.functions.len(), "functions")?;
        let base_insts = checked_bridge_len_u32(m.insts.len(), "insts")?;

        if self.inputs.len() == self.inputs.capacity() {
            self.inputs
                .try_reserve(1)
                .map_err(|err| ExecutionError::ResourceLimit {
                    stage: "bridge_link",
                    detail: format!("failed to reserve BridgeInputBase table: {err}"),
                })?;
        }
        self.inputs.push(BridgeInputBase {
            side,
            side_index,
            base_classes,
            base_funcs,
            base_insts,
        });

        match side {
            BridgeSide::Host => {
                self.host_platform.prepare_module(&mut m);
                check_cancel(self.cancel)?;
                validate_bridge_module_arenas(&m)?;
                self.host_module_count = side_count.saturating_add(1);
                self.host_func_end = self
                    .host_func_end
                    .checked_add(m.functions.len())
                    .ok_or_else(|| ExecutionError::ResourceLimit {
                        stage: "bridge_link",
                        detail: "host function count overflowed usize".to_owned(),
                    })?;
            }
            BridgeSide::Guest => {
                self.guest_platform.prepare_module(&mut m);
                check_cancel(self.cancel)?;
                validate_bridge_module_arenas(&m)?;
                self.guest_module_count = side_count.saturating_add(1);
            }
        }

        Ok(m)
    }
}

impl<HI, GI, HS, GS> Iterator for BridgePrepStream<'_, HI, GI>
where
    HI: Iterator<Item = (HS, Module)>,
    GI: Iterator<Item = (GS, Module)>,
{
    type Item = (SideName<HS, GS>, Module);

    fn next(&mut self) -> Option<Self::Item> {
        if self.aborted.is_some() {
            return None;
        }
        if let Err(err) = check_cancel(self.cancel) {
            self.aborted = Some(err);
            return None;
        }
        if let Some(host_iter) = &mut self.host_iter {
            if let Some((name, m)) = host_iter.next() {
                return match self.prepare_one(BridgeSide::Host, m) {
                    Ok(prepared) => Some((SideName::Host(name), prepared)),
                    Err(err) => {
                        self.aborted = Some(err);
                        None
                    }
                };
            }
            self.host_iter = None;
        }
        let (name, m) = self.guest_iter.next()?;
        match self.prepare_one(BridgeSide::Guest, m) {
            Ok(prepared) => Some((SideName::Guest(name), prepared)),
            Err(err) => {
                self.aborted = Some(err);
                None
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        if self.aborted.is_some() {
            return (0, Some(0));
        }
        let (g_lo, g_hi) = self.guest_iter.size_hint();
        let Some(host_iter) = &self.host_iter else {
            return (g_lo, g_hi);
        };
        let (h_lo, h_hi) = host_iter.size_hint();
        let lo = h_lo.saturating_add(g_lo);
        let hi = match (h_hi, g_hi) {
            (Some(a), Some(b)) => a.checked_add(b),
            _ => None,
        };
        (lo, hi)
    }
}

/// Fallibly stream, prepare, merge, and wire `host_modules` and `guest_modules`
/// across `host_platform` and `guest_platform` into a [`LinkedBridgeModules`]
/// snapshot with single-source pre-`prepare_module` origin resolution and
/// cooperative [`CancelToken`] cancellation (`#148`).
///
/// Consumes `host_modules` then `guest_modules` lazily one [`Module`] at a time:
/// each module's pre-prepare `(classes, functions, insts)` base lengths are
/// recorded in [`BridgeInputBase`], prepared in-place via
/// [`AnalysisPlatform::prepare_module`], and streamed directly into
/// [`crate::module_link::try_merge_ir_modules_with_origins`] so all input
/// modules never need to reside in memory simultaneously.
///
/// # Errors
///
/// - [`ExecutionError::Cancelled`] if `cancel` is triggered before or during
///   module preparation, streaming merge, link-table construction, or bridge
///   wiring.
/// - [`ExecutionError::ResourceLimit`] if any pre-prepare, merged, or
///   bridge-wired arena, symbol table, constant pool, or reservation reaches
///   its `< u32::MAX` sentinel capacity limit.
pub fn try_link_bridge_modules<HI, GI, HS, GS>(
    host_platform: &dyn AnalysisPlatform,
    guest_platform: &dyn AnalysisPlatform,
    host_modules: HI,
    guest_modules: GI,
    cancel: Option<&CancelToken>,
) -> Result<LinkedBridgeModules, ExecutionError>
where
    HI: IntoIterator<Item = (HS, Module)>,
    GI: IntoIterator<Item = (GS, Module)>,
    HS: AsRef<str>,
    GS: AsRef<str>,
{
    check_cancel(cancel)?;
    let chain = host_platform
        .specifier_policy_chain()
        .concat(&guest_platform.specifier_policy_chain());

    let mut stream = BridgePrepStream {
        host_platform,
        guest_platform,
        host_iter: Some(host_modules.into_iter()),
        guest_iter: guest_modules.into_iter(),
        cancel,
        inputs: Vec::new(),
        host_module_count: 0,
        guest_module_count: 0,
        host_func_end: 0,
        aborted: None,
    };

    let merge_res = try_merge_ir_modules_with_origins_cancellable(&mut stream, &chain, cancel);
    if let Some(err) = stream.aborted {
        return Err(err);
    }
    let mut merged = merge_res?;

    if stream.host_module_count == 0 && stream.guest_module_count == 0 {
        return Ok(LinkedBridgeModules {
            module: merged.module,
            origins: merged.origins,
            inputs: Box::new([]),
            report: BridgeLinkReport::default(),
        });
    }

    check_cancel(cancel)?;
    let links = ModuleLinkTable::build_with_policy_chain(&merged.module, None, chain);

    check_cancel(cancel)?;
    let split = stream.host_func_end.min(merged.module.functions.len());
    let mut surface =
        host_platform.extract_bridge_surface_in_range(&merged.module, &links, 0..split);
    surface.merge(guest_platform.extract_bridge_surface_in_range(
        &merged.module,
        &links,
        split..merged.module.functions.len(),
    ));

    check_cancel(cancel)?;
    let report = try_wire_bridge_surfaces_with_guest_start(
        &mut merged.module,
        stream.host_module_count,
        stream.guest_module_count,
        Some(split),
        &surface,
        cancel,
    )?;

    Ok(LinkedBridgeModules {
        module: merged.module,
        origins: merged.origins,
        inputs: stream.inputs.into_boxed_slice(),
        report,
    })
}

/// Prepare, merge, and wire `host_modules` and `guest_modules` across
/// `host_platform` and `guest_platform` into a single linked [`Module`].
///
/// Uncancelled convenience wrapper around [`try_link_bridge_modules`].
///
/// # Panics
///
/// Panics only if [`try_link_bridge_modules`] returns
/// [`ExecutionError::ResourceLimit`]. Fallible or cancellable callers should
/// use [`try_link_bridge_modules`] directly.
#[must_use]
pub fn link_bridge_modules(
    host_platform: &dyn AnalysisPlatform,
    guest_platform: &dyn AnalysisPlatform,
    host_modules: Vec<(String, Module)>,
    guest_modules: Vec<(String, Module)>,
) -> (Module, BridgeLinkReport) {
    match try_link_bridge_modules(
        host_platform,
        guest_platform,
        host_modules,
        guest_modules,
        None,
    ) {
        Ok(linked) => (linked.module, linked.report),
        Err(err) => panic!(
            "link_bridge_modules exceeded resource limit (use try_link_bridge_modules to handle): {err}"
        ),
    }
}

fn derive_synth_frame_abi(
    m: &Module,
    host_module_count: usize,
    guest_module_count: usize,
    guest_func_start: Option<usize>,
    surface: &BridgeSurface,
) -> FrameAbi {
    let guest_sampled = if guest_module_count > 0 {
        if let Some(start) = guest_func_start {
            m.functions
                .get(start..)
                .and_then(|slice| slice.iter().find(|fd| !fd.is_external))
                .map(|fd| fd.frame_abi)
        } else if host_module_count == 0 {
            m.functions
                .iter()
                .find(|fd| !fd.is_external)
                .map(|fd| fd.frame_abi)
        } else {
            surface
                .module_imports
                .iter()
                .map(|s| s.func)
                .chain(
                    surface
                        .event_emits
                        .iter()
                        .filter(|e| !e.from_host)
                        .map(|e| e.func),
                )
                .chain(surface.event_listeners.iter().map(|l| l.func))
                .find_map(|fid| {
                    m.func(fid)
                        .filter(|fd| !fd.is_external)
                        .map(|fd| fd.frame_abi)
                })
                .or_else(|| {
                    let max_host_fid = surface
                        .module_exports
                        .iter()
                        .flat_map(|exp| {
                            exp.ctor
                                .into_iter()
                                .chain(exp.methods.values().flat_map(|v| v.iter().copied()))
                        })
                        .map(FuncId::index)
                        .max();
                    max_host_fid.and_then(|hi| {
                        m.functions
                            .get(hi.saturating_add(1)..)
                            .and_then(|slice| slice.iter().find(|fd| !fd.is_external))
                            .map(|fd| fd.frame_abi)
                    })
                })
        }
    } else {
        None
    };

    let sampled = guest_sampled
        .or_else(|| {
            m.functions
                .iter()
                .find(|fd| !fd.is_external)
                .map(|fd| fd.frame_abi)
        })
        .unwrap_or_default();

    FrameAbi {
        explicit: true,
        ..sampled
    }
}

fn try_synthesize_method_trampoline(
    m: &mut Module,
    bridge_cid: ClassId,
    mod_name: &str,
    method_name: &str,
    mod_global_sym: Sym,
    frame_abi: FrameAbi,
    invocable: &[FuncId],
) -> Result<(FuncId, usize), ExecutionError> {
    let all_async = invocable.iter().all(|&fid| is_async_target(m, fid));
    let tramp_kind = if all_async {
        FunctionKind::Async
    } else {
        FunctionKind::Function
    };
    let formal_arity = invocable
        .iter()
        .filter_map(|&fid| m.func(fid).map(|fd| target_formal_arity(m, fd)))
        .max()
        .unwrap_or(0);

    let tramp_sym = try_intern_bridge_sym(m, &format!("__erek_tramp_{mod_name}_{method_name}"))?;
    let tramp_fid = try_push_bridge_func(
        m,
        bridge_cid,
        tramp_sym,
        tramp_kind,
        Modifiers::PUBLIC,
        frame_abi,
        FuncRole::Normal,
        formal_arity,
    )?;
    let formal_offset = frame_abi.slots.formal_offset();
    let formal_args: Vec<ValueId> = m.func(tramp_fid).map_or_else(Vec::new, |fd| {
        fd.params.iter().skip(formal_offset).copied().collect()
    });

    let b_entry = try_alloc_block(m, tramp_fid)?;
    let recv_val = try_emit_block_val(
        m,
        b_entry,
        Op::TryGetGlobal {
            name: mod_global_sym,
            default: None,
        },
    )?;

    if let [single_fid] = invocable {
        let callee = try_const_method_val(m, *single_fid)?;
        let ret_val = try_emit_block_val(
            m,
            b_entry,
            Op::Call {
                callee,
                this: Some(recv_val),
                args: formal_args,
                kind: CallKind::Direct,
            },
        )?;
        try_emit_block_void(
            m,
            b_entry,
            Op::Return {
                value: Some(ret_val),
            },
        )?;
    } else {
        let cond_sym = try_intern_bridge_sym(m, BRIDGE_COND_GLOBAL)?;
        let mut b_cur = b_entry;
        for &target_fid in &invocable[..invocable.len() - 1] {
            let b_hit = try_alloc_block(m, tramp_fid)?;
            let b_next = try_alloc_block(m, tramp_fid)?;
            let cond_val = try_emit_block_val(
                m,
                b_cur,
                Op::TryGetGlobal {
                    name: cond_sym,
                    default: None,
                },
            )?;
            try_emit_block_void(
                m,
                b_cur,
                Op::CondBranch {
                    cond: cond_val,
                    true_dest: b_hit,
                    false_dest: b_next,
                },
            )?;
            link_normal_edge(m, b_cur, b_hit);
            link_normal_edge(m, b_cur, b_next);

            let callee = try_const_method_val(m, target_fid)?;
            let ret_val = try_emit_block_val(
                m,
                b_hit,
                Op::Call {
                    callee,
                    this: Some(recv_val),
                    args: formal_args.clone(),
                    kind: CallKind::Direct,
                },
            )?;
            try_emit_block_void(
                m,
                b_hit,
                Op::Return {
                    value: Some(ret_val),
                },
            )?;
            b_cur = b_next;
        }
        let last_fid = invocable[invocable.len() - 1];
        let callee = try_const_method_val(m, last_fid)?;
        let ret_val = try_emit_block_val(
            m,
            b_cur,
            Op::Call {
                callee,
                this: Some(recv_val),
                args: formal_args,
                kind: CallKind::Direct,
            },
        )?;
        try_emit_block_void(
            m,
            b_cur,
            Op::Return {
                value: Some(ret_val),
            },
        )?;
    }

    Ok((tramp_fid, formal_arity))
}

fn is_invocable_internal(m: &Module, fid: FuncId) -> bool {
    m.func(fid)
        .is_some_and(|fd| !fd.is_external && !fd.blocks.is_empty())
}

fn is_async_target(m: &Module, fid: FuncId) -> bool {
    let Some(fd) = m.func(fid) else {
        return false;
    };
    if matches!(fd.kind, FunctionKind::Async | FunctionKind::AsyncArrow) {
        return true;
    }
    for &b in &fd.blocks {
        let Some(bb) = m.block(b) else { continue };
        for &iid in &bb.insts {
            if let Some(inst) = m.inst(iid)
                && matches!(inst.op, Op::AsyncFunctionEnter | Op::AsyncResolve { .. })
            {
                return true;
            }
        }
    }
    false
}

fn target_formal_arity(m: &Module, fd: &FunctionData) -> usize {
    let h = fd.frame_abi.slots.formal_offset();
    let declared = fd.params.len().saturating_sub(h);
    let mut uses_varargs = false;
    for &b in &fd.blocks {
        let Some(bb) = m.block(b) else { continue };
        for &iid in &bb.insts {
            if let Some(inst) = m.inst(iid)
                && matches!(inst.op, Op::GetUnmappedArgs | Op::CopyRestArgs { .. })
            {
                uses_varargs = true;
                break;
            }
        }
        if uses_varargs {
            break;
        }
    }
    let arity = if uses_varargs {
        declared.max(4)
    } else {
        declared
    };
    arity.min(16)
}

#[allow(
    clippy::too_many_arguments,
    reason = "bridge function builder takes explicit function header fields directly"
)]
fn try_push_bridge_func(
    m: &mut Module,
    class_id: ClassId,
    name: Sym,
    kind: FunctionKind,
    modifiers: Modifiers,
    frame_abi: FrameAbi,
    role: FuncRole,
    formal_arity: usize,
) -> Result<FuncId, ExecutionError> {
    let mut fd = FunctionData::new(class_id, name, kind);
    fd.modifiers = modifiers;
    fd.frame_abi = frame_abi;
    fd.role = role;
    let implicit = frame_abi.slots.implicit_count();
    let total_params = implicit.saturating_add(formal_arity);
    let _ = u16::try_from(total_params).map_err(|_| ExecutionError::ResourceLimit {
        stage: "bridge_link",
        detail: format!("bridge function param count exceeded u16::MAX ({total_params})"),
    })?;
    fd.params
        .try_reserve(total_params)
        .map_err(|err| ExecutionError::ResourceLimit {
            stage: "bridge_link",
            detail: format!("failed to reserve bridge function params: {err}"),
        })?;
    for idx in 0..total_params {
        let vid = ValueId::new(try_push_arena(
            &mut m.values,
            Value {
                def: ValueDef::Param(idx as u16),
                ty: Ty::Any,
            },
            "values",
        )?);
        fd.params.push(vid);
    }
    let fid = FuncId::new(try_push_arena(&mut m.functions, fd, "functions")?);
    if let Some(cls) = m.classes.get_mut(class_id.index()) {
        cls.methods.push(fid);
    }
    Ok(fid)
}

fn try_alloc_block(m: &mut Module, fid: FuncId) -> Result<BlockId, ExecutionError> {
    let bid = BlockId::new(try_push_arena(&mut m.blocks, Block::default(), "blocks")?);
    if let Some(fd) = m.func_mut(fid) {
        fd.blocks.push(bid);
    }
    Ok(bid)
}

fn link_normal_edge(m: &mut Module, from: BlockId, to: BlockId) {
    if let Some(bb) = m.block_mut(to) {
        bb.preds.push(Edge {
            from,
            kind: EdgeKind::Normal,
        });
    }
}

fn try_const_method_val(m: &mut Module, target: FuncId) -> Result<ValueId, ExecutionError> {
    let mref = try_push_bridge_const(m, Const::method_ref(target))?;
    let vid = ValueId::new(try_push_arena(
        &mut m.values,
        Value {
            def: ValueDef::Const(mref),
            ty: Ty::Any,
        },
        "values",
    )?);
    Ok(vid)
}

fn try_emit_block_val(m: &mut Module, block: BlockId, op: Op) -> Result<ValueId, ExecutionError> {
    let (iid, vid) = try_alloc_detached_inst_val(m, block, op)?;
    if let Some(bb) = m.block_mut(block) {
        bb.insts.push(iid);
    }
    Ok(vid)
}

fn try_emit_block_void(m: &mut Module, block: BlockId, op: Op) -> Result<(), ExecutionError> {
    let iid = try_alloc_detached_inst_void(m, block, op)?;
    if let Some(bb) = m.block_mut(block) {
        bb.insts.push(iid);
    }
    Ok(())
}

fn try_alloc_detached_inst_val(
    m: &mut Module,
    block: BlockId,
    op: Op,
) -> Result<(InstId, ValueId), ExecutionError> {
    debug_assert!(op.has_result());
    let next_insts = m
        .insts
        .len()
        .checked_add(1)
        .ok_or_else(|| ExecutionError::ResourceLimit {
            stage: "bridge_link",
            detail: "insts length overflowed usize".to_owned(),
        })?;
    let _ = checked_bridge_len_u32(next_insts, "insts")?;
    let iid = InstId::new(m.insts.len() as u32);
    let vid = ValueId::new(try_push_arena(
        &mut m.values,
        Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Any,
        },
        "values",
    )?);
    let pushed_iid = try_push_arena(
        &mut m.insts,
        Inst {
            op,
            result: Some(vid),
            block,
            loc: None,
        },
        "insts",
    )?;
    debug_assert_eq!(pushed_iid, iid.raw());
    Ok((iid, vid))
}

fn try_alloc_detached_inst_void(
    m: &mut Module,
    block: BlockId,
    op: Op,
) -> Result<InstId, ExecutionError> {
    debug_assert!(!op.has_result());
    let iid = InstId::new(try_push_arena(
        &mut m.insts,
        Inst {
            op,
            result: None,
            block,
            loc: None,
        },
        "insts",
    )?);
    Ok(iid)
}

fn block_has_non_term_inst_cached(
    m: &Module,
    cache: &mut BTreeMap<BlockId, HashSet<InstId>>,
    block: BlockId,
    inst: InstId,
) -> bool {
    if !m.inst(inst).is_some_and(|i| !i.op.is_terminator()) {
        return false;
    }
    let set = cache.entry(block).or_insert_with(|| {
        m.block(block)
            .map(|bb| bb.insts.iter().copied().collect())
            .unwrap_or_default()
    });
    set.contains(&inst)
}

fn queue_insts_after(
    pending: &mut BTreeMap<BlockId, BTreeMap<InstId, Vec<InstId>>>,
    block: BlockId,
    anchor: InstId,
    new_insts: &[InstId],
) {
    pending
        .entry(block)
        .or_default()
        .entry(anchor)
        .or_default()
        .extend_from_slice(new_insts);
}

fn flush_queued_insts(
    m: &mut Module,
    pending_insertions: BTreeMap<BlockId, BTreeMap<InstId, Vec<InstId>>>,
) {
    for (block, by_anchor) in pending_insertions {
        if by_anchor.is_empty() {
            continue;
        }
        if let Some(bb) = m.block_mut(block) {
            let extra: usize = by_anchor.values().map(Vec::len).sum();
            let mut rewritten = Vec::with_capacity(bb.insts.len() + extra);
            for &iid in &bb.insts {
                rewritten.push(iid);
                if let Some(spliced) = by_anchor.get(&iid) {
                    rewritten.extend_from_slice(spliced);
                }
            }
            bb.insts = rewritten;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use erek_ir::frame::FrameSlots;
    use erek_ir::verify::verify_module;

    use super::*;
    use crate::callgraph::{CallGraph, CallTargets};
    use crate::dataflow::pta::{PtaConfig, Rung2AliasOracle, analyze};

    #[allow(
        clippy::too_many_arguments,
        reason = "test helper mirrors try_push_bridge_func header parameters"
    )]
    fn push_bridge_func(
        m: &mut Module,
        class_id: ClassId,
        name: Sym,
        kind: FunctionKind,
        modifiers: Modifiers,
        frame_abi: FrameAbi,
        role: FuncRole,
        formal_arity: usize,
    ) -> FuncId {
        try_push_bridge_func(
            m,
            class_id,
            name,
            kind,
            modifiers,
            frame_abi,
            role,
            formal_arity,
        )
        .unwrap()
    }

    fn alloc_block(m: &mut Module, fid: FuncId) -> BlockId {
        try_alloc_block(m, fid).unwrap()
    }

    fn emit_block_val(m: &mut Module, block: BlockId, op: Op) -> ValueId {
        try_emit_block_val(m, block, op).unwrap()
    }

    fn emit_block_void(m: &mut Module, block: BlockId, op: Op) {
        try_emit_block_void(m, block, op).unwrap();
    }

    const TEST_RECEIVER_ABI: FrameAbi = FrameAbi {
        slots: FrameSlots::THIS_ONLY,
        has_extra_argc: false,
        explicit: true,
    };

    const MOCK_HOST_CTX_SPEC: BridgeHostContextSpec = BridgeHostContextSpec {
        root_context_global: "__mock_host_root_ctx__",
        wrapper_context_props: &["uiContext"],
        wrapper_fresh_obj_props: &["logger"],
        instance_wrapper_prop: Some("ctx"),
        instance_root_prop: Some("rawCtx"),
    };

    #[derive(Debug)]
    struct MockHostPlatform;

    impl AnalysisPlatform for MockHostPlatform {
        fn extract_bridge_surface_in_range(
            &self,
            module: &Module,
            _links: &ModuleLinkTable,
            func_range: Range<usize>,
        ) -> BridgeSurface {
            let mut surface = BridgeSurface::default();
            let mut ctor = None;
            let mut methods: BTreeMap<String, Vec<FuncId>> = BTreeMap::new();
            for fi in func_range {
                let fid = FuncId::new(fi as u32);
                let Some(fd) = module.func(fid) else {
                    continue;
                };
                match module.sym.resolve(fd.name) {
                    Some("HostAuthCtor") => ctor = Some(fid),
                    Some("fetchTokenA" | "fetchTokenB") => {
                        methods
                            .entry("fetchToken".to_owned())
                            .or_default()
                            .push(fid);
                    }
                    Some("emitHostEvent") => {
                        for &b in &fd.blocks {
                            let Some(bb) = module.block(b) else { continue };
                            for &iid in &bb.insts {
                                let Some(inst) = module.inst(iid) else {
                                    continue;
                                };
                                if let Op::Call { args, .. } = &inst.op
                                    && args.len() == 2
                                {
                                    let ev_sym = crate::dataflow::const_string_sym(module, args[0]);
                                    let ev_name = ev_sym
                                        .and_then(|s| module.sym.resolve(s))
                                        .map(str::to_owned);
                                    surface.event_emits.push(BridgeEventEmitSite {
                                        func: fid,
                                        block: b,
                                        inst: iid,
                                        event_name: ev_name,
                                        event_sym: ev_sym,
                                        payload: BridgeEventPayload::ArrayElement {
                                            array: args[1],
                                            index: 0,
                                            direct_elem: None,
                                        },
                                        from_host: true,
                                    });
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            if ctor.is_some() || !methods.is_empty() {
                surface.module_exports.push(BridgeModuleExport {
                    class_name: "HostAuthImpl".to_owned(),
                    registered_names: vec!["MockAuthBridge".to_owned()],
                    ctor,
                    methods,
                    host_context: Some(MOCK_HOST_CTX_SPEC),
                });
            }
            surface
        }
    }

    #[derive(Debug)]
    struct MockGuestPlatform;

    impl AnalysisPlatform for MockGuestPlatform {
        fn extract_bridge_surface_in_range(
            &self,
            module: &Module,
            _links: &ModuleLinkTable,
            func_range: Range<usize>,
        ) -> BridgeSurface {
            let mut surface = BridgeSurface::default();
            for fi in func_range {
                let fid = FuncId::new(fi as u32);
                let Some(fd) = module.func(fid) else {
                    continue;
                };
                for &b in &fd.blocks {
                    let Some(bb) = module.block(b) else { continue };
                    for &iid in &bb.insts {
                        let Some(inst) = module.inst(iid) else {
                            continue;
                        };
                        let Op::Call { callee, args, .. } = &inst.op else {
                            continue;
                        };
                        let callee_name = match module.value(*callee).map(|v| v.def) {
                            Some(ValueDef::Inst(liid)) => match module.inst(liid).map(|i| &i.op) {
                                Some(Op::TryGetGlobal { name, .. }) => module.sym.resolve(*name),
                                _ => None,
                            },
                            _ => None,
                        };
                        match callee_name {
                            Some("__get_bridge_mod__") if args.len() == 1 => {
                                if let Some(s) = crate::dataflow::const_string_sym(module, args[0])
                                    .and_then(|sym| module.sym.resolve(sym))
                                {
                                    surface.module_imports.push(BridgeModuleImportSite {
                                        func: fid,
                                        block: b,
                                        inst: iid,
                                        module_name: s.to_owned(),
                                    });
                                } else {
                                    surface.dynamic_module_imports.push(iid);
                                }
                            }
                            Some("__listen_bridge_evt__") if args.len() == 2 => {
                                let ev_name = crate::dataflow::const_string_sym(module, args[0])
                                    .and_then(|sym| module.sym.resolve(sym))
                                    .map(str::to_owned);
                                surface.event_listeners.push(BridgeEventListenerSite {
                                    func: fid,
                                    block: b,
                                    inst: iid,
                                    event_name: ev_name,
                                    callback: args[1],
                                    unwired_payload_global: None,
                                    channel_domain: ChannelDomain::DOMAIN_2,
                                });
                            }
                            _ => {}
                        }
                    }
                }
            }
            surface
        }
    }

    #[test]
    fn const_u32_of_handles_int_float_and_decimal_strings_while_rejecting_negatives() {
        let mut m = Module::new();
        let g = m.sym.intern("L__global__;");
        let mut cls = ClassData::new(g, g);
        cls.role = ClassRole::Global;
        m.classes.push(cls);
        let fn_sym = m.sym.intern("f");
        let fid = push_bridge_func(
            &mut m,
            ClassId::new(0),
            fn_sym,
            FunctionKind::Function,
            Modifiers::PUBLIC,
            TEST_RECEIVER_ABI,
            FuncRole::Normal,
            0,
        );
        let b = alloc_block(&mut m, fid);

        let c_i32 = m.consts.push(Const::Int32(7));
        let v_i32 = emit_block_val(&mut m, b, Op::LoadConst(c_i32));
        let v_mov = emit_block_val(&mut m, b, Op::Mov { src: v_i32 });
        assert_eq!(const_u32_of(&m, v_mov), Some(7));

        let c_neg = m.consts.push(Const::Int32((-1i32) as u32));
        let v_neg = emit_block_val(&mut m, b, Op::LoadConst(c_neg));
        assert_eq!(const_u32_of(&m, v_neg), None);

        let c_num = m.consts.push(Const::Number(12.0f64.to_bits()));
        let v_num = emit_block_val(&mut m, b, Op::LoadConst(c_num));
        assert_eq!(const_u32_of(&m, v_num), Some(12));

        let c_frac = m.consts.push(Const::Number(12.5f64.to_bits()));
        let v_frac = emit_block_val(&mut m, b, Op::LoadConst(c_frac));
        assert_eq!(const_u32_of(&m, v_frac), None);

        let s_str = m.sym.intern("25");
        let c_str = m.consts.push(Const::String(s_str));
        let v_str = emit_block_val(&mut m, b, Op::LoadConst(c_str));
        assert_eq!(const_u32_of(&m, v_str), Some(25));

        emit_block_void(&mut m, b, Op::Return { value: None });
        assert!(verify_module(&m).is_ok());
    }

    #[test]
    fn link_bridge_modules_synthesizes_multi_target_trampoline_rewrites_imports_and_wires_events() {
        assert_eq!(
            link_bridge_modules(
                &MockHostPlatform,
                &MockGuestPlatform,
                Vec::new(),
                Vec::new()
            )
            .1,
            BridgeLinkReport::default()
        );

        // Host module: `HostAuthCtor`, polymorphic async `fetchTokenA`/`fetchTokenB`
        // (with `GetUnmappedArgs`), and `emitHostEvent("onSessionReady", [secretObj])`.
        let mut host = Module::new();
        let gh = host.sym.intern("L__global__;");
        let mut cls_h = ClassData::new(gh, gh);
        cls_h.role = ClassRole::Global;
        host.classes.push(cls_h);

        let ctor_sym = host.sym.intern("HostAuthCtor");
        let ctor_fid = push_bridge_func(
            &mut host,
            ClassId::new(0),
            ctor_sym,
            FunctionKind::Constructor,
            Modifiers::PUBLIC,
            TEST_RECEIVER_ABI,
            FuncRole::Normal,
            1,
        );
        let b_ctor = alloc_block(&mut host, ctor_fid);
        let ctor_this = host.func(ctor_fid).unwrap().params[0];
        let undef_c = host.consts.push(Const::Undefined);
        let undef_v = emit_block_val(&mut host, b_ctor, Op::LoadConst(undef_c));
        let ctx_sym = host.sym.intern("ctx");
        // Attempt to clobber `this.ctx` inside constructor; `wire_bridge_surfaces`
        // must re-store `instance_wrapper_prop` afterward!
        emit_block_void(
            &mut host,
            b_ctor,
            Op::StoreProp {
                object: ctor_this,
                name: ctx_sym,
                value: undef_v,
            },
        );
        emit_block_void(&mut host, b_ctor, Op::Return { value: None });

        let empty_shape_h = host.consts.push_object([]);
        for mname in ["fetchTokenA", "fetchTokenB"] {
            let msym = host.sym.intern(mname);
            let mfid = push_bridge_func(
                &mut host,
                ClassId::new(0),
                msym,
                FunctionKind::Async,
                Modifiers::PUBLIC,
                TEST_RECEIVER_ABI,
                FuncRole::Normal,
                1,
            );
            let bm = alloc_block(&mut host, mfid);
            let _ = emit_block_val(&mut host, bm, Op::GetUnmappedArgs);
            let tok = emit_block_val(
                &mut host,
                bm,
                Op::AllocObject {
                    shape: empty_shape_h,
                },
            );
            emit_block_void(&mut host, bm, Op::Return { value: Some(tok) });
        }

        let em_sym = host.sym.intern("emitHostEvent");
        let em_fid = push_bridge_func(
            &mut host,
            ClassId::new(0),
            em_sym,
            FunctionKind::Function,
            Modifiers::PUBLIC,
            TEST_RECEIVER_ABI,
            FuncRole::ModuleInit,
            0,
        );
        let b_em = alloc_block(&mut host, em_fid);
        let arr_v = emit_block_val(&mut host, b_em, Op::AllocArray { shape: None });
        let payload_obj = emit_block_val(
            &mut host,
            b_em,
            Op::AllocObject {
                shape: empty_shape_h,
            },
        );
        let zero_c = host.consts.push(Const::Int32(0));
        let zero_v = emit_block_val(&mut host, b_em, Op::LoadConst(zero_c));
        emit_block_void(
            &mut host,
            b_em,
            Op::StorePropIdx {
                object: arr_v,
                index: zero_v,
                value: payload_obj,
            },
        );
        let bus_sym = host.sym.intern("__host_event_emit__");
        let bus_fn = emit_block_val(
            &mut host,
            b_em,
            Op::TryGetGlobal {
                name: bus_sym,
                default: None,
            },
        );
        let ev_s = host.sym.intern("onSessionReady");
        let ev_c = host.consts.push(Const::String(ev_s));
        let ev_v = emit_block_val(&mut host, b_em, Op::LoadConst(ev_c));
        let _ = emit_block_val(
            &mut host,
            b_em,
            Op::Call {
                callee: bus_fn,
                this: None,
                args: vec![ev_v, arr_v],
                kind: CallKind::Dynamic,
            },
        );
        emit_block_void(&mut host, b_em, Op::Return { value: None });
        assert!(verify_module(&host).is_ok());

        // Guest module: imports `"MockAuthBridge"`, imports `"MissingMod"`, calls
        // `auth.fetchToken()`, and registers listener on `"onSessionReady"`.
        let mut guest = Module::new();
        let gg = guest.sym.intern("L__global__;");
        let mut cls_g = ClassData::new(gg, gg);
        cls_g.role = ClassRole::Global;
        guest.classes.push(cls_g);

        let cb_sym = guest.sym.intern("onReadyCb");
        let cb_fid = push_bridge_func(
            &mut guest,
            ClassId::new(0),
            cb_sym,
            FunctionKind::Function,
            Modifiers::PUBLIC,
            TEST_RECEIVER_ABI,
            FuncRole::Normal,
            1,
        );
        let b_cb = alloc_block(&mut guest, cb_fid);
        let cb_arg = guest.func(cb_fid).unwrap().params[1];
        emit_block_void(
            &mut guest,
            b_cb,
            Op::Return {
                value: Some(cb_arg),
            },
        );

        let gmain_sym = guest.sym.intern("guestEntry");
        let gmain_fid = push_bridge_func(
            &mut guest,
            ClassId::new(0),
            gmain_sym,
            FunctionKind::Function,
            Modifiers::PUBLIC,
            TEST_RECEIVER_ABI,
            FuncRole::ModuleInit,
            0,
        );
        let bg = alloc_block(&mut guest, gmain_fid);
        let get_mod_sym = guest.sym.intern("__get_bridge_mod__");
        let get_mod_fn = emit_block_val(
            &mut guest,
            bg,
            Op::TryGetGlobal {
                name: get_mod_sym,
                default: None,
            },
        );
        let auth_s = guest.sym.intern("MockAuthBridge");
        let auth_c = guest.consts.push(Const::String(auth_s));
        let auth_v = emit_block_val(&mut guest, bg, Op::LoadConst(auth_c));
        let auth_mod = emit_block_val(
            &mut guest,
            bg,
            Op::Call {
                callee: get_mod_fn,
                this: None,
                args: vec![auth_v],
                kind: CallKind::Dynamic,
            },
        );
        let miss_s = guest.sym.intern("MissingBridge");
        let miss_c = guest.consts.push(Const::String(miss_s));
        let miss_v = emit_block_val(&mut guest, bg, Op::LoadConst(miss_c));
        let _ = emit_block_val(
            &mut guest,
            bg,
            Op::Call {
                callee: get_mod_fn,
                this: None,
                args: vec![miss_v],
                kind: CallKind::Dynamic,
            },
        );
        let fetch_sym = guest.sym.intern("fetchToken");
        let fetch_fn = emit_block_val(
            &mut guest,
            bg,
            Op::LoadProp {
                object: auth_mod,
                name: fetch_sym,
            },
        );
        let _ = emit_block_val(
            &mut guest,
            bg,
            Op::Call {
                callee: fetch_fn,
                this: Some(auth_mod),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );

        let listen_sym = guest.sym.intern("__listen_bridge_evt__");
        let listen_fn = emit_block_val(
            &mut guest,
            bg,
            Op::TryGetGlobal {
                name: listen_sym,
                default: None,
            },
        );
        let ev_gs = guest.sym.intern("onSessionReady");
        let ev_gc = guest.consts.push(Const::String(ev_gs));
        let ev_gv = emit_block_val(&mut guest, bg, Op::LoadConst(ev_gc));
        let cb_def = emit_block_val(
            &mut guest,
            bg,
            Op::DefineFunc {
                body: cb_fid,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let cb_clos = emit_block_val(&mut guest, bg, Op::AllocClosure { func: cb_def });
        let _ = emit_block_val(
            &mut guest,
            bg,
            Op::Call {
                callee: listen_fn,
                this: None,
                args: vec![ev_gv, cb_clos],
                kind: CallKind::Dynamic,
            },
        );
        emit_block_void(&mut guest, bg, Op::Return { value: None });
        assert!(verify_module(&guest).is_ok());

        let (merged, report) = link_bridge_modules(
            &MockHostPlatform,
            &MockGuestPlatform,
            vec![("host/auth".to_owned(), host)],
            vec![("guest/bundle".to_owned(), guest)],
        );
        // Synthesized `__erek_bridge_init__`, multi-target trampoline CFG, rewritten
        // imports, and spliced event bus instructions must pass IR verification!
        assert!(
            verify_module(&merged).is_ok(),
            "verify errors: {:?}",
            verify_module(&merged)
        );
        assert_eq!(report.host_module_count, 1);
        assert_eq!(report.guest_module_count, 1);
        assert_eq!(report.exported_bridge_modules, vec!["MockAuthBridge"]);
        assert_eq!(report.linked_bridge_modules, vec!["MockAuthBridge"]);
        assert_eq!(report.rewritten_import_sites, 1);
        assert_eq!(report.unresolved_import_sites, 1);
        assert_eq!(report.linked_event_channels, vec!["onSessionReady"]);
        assert_eq!(report.unresolved_event_sites, 0);
        let init_fid = report.synthesized_init_func.expect("bridge init func");
        assert_eq!(
            merged.sym.resolve(merged.func(init_fid).unwrap().name),
            Some(BRIDGE_INIT_FUNC)
        );

        // Trampoline must be `FunctionKind::Async` with `1 + 4 = 5` params (`GetUnmappedArgs` -> 4).
        let tramp_fid = merged
            .functions
            .iter()
            .enumerate()
            .find_map(|(fi, fd)| {
                (merged.sym.resolve(fd.name) == Some("__erek_tramp_MockAuthBridge_fetchToken"))
                    .then_some(FuncId::new(fi as u32))
            })
            .expect("synthesized trampoline");
        let tramp_fd = merged.func(tramp_fid).unwrap();
        assert_eq!(tramp_fd.kind, FunctionKind::Async);
        assert_eq!(tramp_fd.params.len(), 5);

        // Verify `find_synthesized_array_elem_load` finds the spliced `arr[0]` load in `emitHostEvent`.
        let merged_em_fid = FuncId::new(3);
        let merged_em_bb = merged.func(merged_em_fid).unwrap().blocks[0];
        let anchor_call = merged.block(merged_em_bb).unwrap().insts[6];
        let Op::Call { args: em_args, .. } = &merged.inst(anchor_call).unwrap().op else {
            panic!("expected emit call");
        };
        let elem_val =
            find_synthesized_array_elem_load(&merged, merged_em_bb, anchor_call, em_args[1], 0)
                .expect("synthesized LoadPropIdx[0]");

        // Run Rung-2 PTA across the linked module and verify both `fetchToken` call
        // resolution through the trampoline AND event payload flow into `onReadyCb`!
        let links = ModuleLinkTable::build(&merged);
        let base_cg = CallGraph::build_with_links(&merged, &links);
        let crate::dataflow::pta::PtaParts {
            graph: cg,
            tables,
            stats,
        } = analyze(
            &merged,
            &base_cg,
            &PtaConfig {
                reactive_model: Some(Arc::new(
                    MockHostPlatform.build_reactive_model(&merged, &links),
                )),
                ..PtaConfig::default()
            },
        )
        .into_parts();
        let oracle = Rung2AliasOracle::new(&merged, tables, stats);

        // Guest's `auth.fetchToken()` resolves to `[tramp_fid]`!
        let guest_entry_fid = FuncId::new(5);
        let guest_bb = merged.func(guest_entry_fid).unwrap().blocks[0];
        let fetch_call_iid = merged
            .block(guest_bb)
            .unwrap()
            .insts
            .iter()
            .copied()
            .find(|&iid| {
                matches!(
                    merged.inst(iid).map(|i| &i.op),
                    Some(Op::Call { this: Some(_), .. })
                )
            })
            .expect("guest auth.fetchToken() call");
        assert_eq!(
            cg.edge_at(fetch_call_iid).map(|e| &e.targets),
            Some(&CallTargets::Resolved(vec![tramp_fid]))
        );

        // `elem_val` (`arr[0]`) and guest listener `cb_arg` both receive `payload_obj`'s site!
        let em_ret_iid = *merged.block(merged_em_bb).unwrap().insts.last().unwrap();
        let payload_q = oracle.query(elem_val, em_ret_iid);
        assert_eq!(payload_q.sites.len(), 1);
        let merged_cb_fid = FuncId::new(4);
        let cb_param = merged.func(merged_cb_fid).unwrap().params[1];
        let cb_ret_iid = *merged
            .block(merged.func(merged_cb_fid).unwrap().blocks[0])
            .unwrap()
            .insts
            .last()
            .unwrap();
        let cb_q = oracle.query(cb_param, cb_ret_iid);
        assert_eq!(cb_q.sites.as_slice(), payload_q.sites.as_slice());
    }

    #[test]
    fn shared_host_context_spec_reuses_single_wrapper_ctx_and_derives_dynamic_frame_abi() {
        let mut m = Module::new();
        assert!(!MockHostPlatform.needs_prepare_module(&m));

        let g = m.sym.intern("L__global__;");
        let mut cls = ClassData::new(g, g);
        cls.role = ClassRole::Global;
        m.classes.push(cls);

        // Build two host methods using unannotated 3-slot `FrameAbi::default()`.
        let mut method_fids = Vec::new();
        for fname in ["modARead", "modBRead"] {
            let sym = m.sym.intern(fname);
            let fid = push_bridge_func(
                &mut m,
                ClassId::new(0),
                sym,
                FunctionKind::Function,
                Modifiers::PUBLIC,
                FrameAbi::default(),
                FuncRole::Normal,
                2,
            );
            let b = alloc_block(&mut m, fid);
            let first_formal = m.func(fid).unwrap().params[3];
            emit_block_void(
                &mut m,
                b,
                Op::Return {
                    value: Some(first_formal),
                },
            );
            method_fids.push(fid);
        }

        let mut methods_a = BTreeMap::new();
        methods_a.insert("read".to_owned(), vec![method_fids[0]]);
        let mut methods_b = BTreeMap::new();
        methods_b.insert("read".to_owned(), vec![method_fids[1]]);

        let surface = BridgeSurface {
            module_exports: vec![
                BridgeModuleExport {
                    class_name: "ModAImpl".to_owned(),
                    registered_names: vec!["MockModA".to_owned()],
                    ctor: None,
                    methods: methods_a,
                    host_context: Some(MOCK_HOST_CTX_SPEC),
                },
                BridgeModuleExport {
                    class_name: "ModBImpl".to_owned(),
                    registered_names: vec!["MockModB".to_owned()],
                    ctor: None,
                    methods: methods_b,
                    host_context: Some(MOCK_HOST_CTX_SPEC),
                },
            ],
            ..BridgeSurface::default()
        };

        let report = wire_bridge_surfaces(&mut m, 1, 0, &surface);
        assert!(
            verify_module(&m).is_ok(),
            "verify errors: {:?}",
            verify_module(&m)
        );
        let init_fid = report.synthesized_init_func.expect("synthesized init");
        let init_fd = m.func(init_fid).unwrap();
        assert_eq!(
            init_fd.frame_abi,
            FrameAbi {
                slots: FrameSlots::DEFAULT,
                has_extra_argc: true,
                explicit: true,
            }
        );

        let b_init = init_fd.blocks[0];

        // Both exported modules sharing `MOCK_HOST_CTX_SPEC` must store the exact
        // same `wrapper_ctx` `ValueId` onto `"ctx"`, and materialize `root_context_global`
        // at most once inside `__erek_bridge_init__`.
        let ctx_sym = m.sym.intern("ctx");
        let root_sym = m.sym.intern(MOCK_HOST_CTX_SPEC.root_context_global);
        let mut stored_ctx_vals = Vec::new();
        let mut root_global_loads = 0usize;
        for &iid in &m.block(b_init).unwrap().insts {
            let inst = m.inst(iid).unwrap();
            match &inst.op {
                Op::StoreProp { name, value, .. } if *name == ctx_sym => {
                    stored_ctx_vals.push(*value);
                }
                Op::TryGetGlobal { name, .. } if *name == root_sym => {
                    root_global_loads += 1;
                }
                _ => {}
            }
        }
        assert_eq!(root_global_loads, 1);
        assert_eq!(stored_ctx_vals.len(), 2);
        assert_eq!(stored_ctx_vals[0], stored_ctx_vals[1]);

        // Synthesized trampolines must inherit `FrameSlots::DEFAULT` (`3 + 2 = 5` params)
        // with `explicit = true` so `frame_slots_of` resolves them precisely.
        let tramp_a_fid = m
            .functions
            .iter()
            .enumerate()
            .find_map(|(fi, fd)| {
                (m.sym.resolve(fd.name) == Some("__erek_tramp_MockModA_read"))
                    .then_some(FuncId::new(fi as u32))
            })
            .expect("MockModA read trampoline");
        let tramp_a_fd = m.func(tramp_a_fid).unwrap();
        assert_eq!(tramp_a_fd.params.len(), 5);
        assert_eq!(
            crate::frame::frame_slots_of(&m, tramp_a_fid),
            Some(FrameSlots::DEFAULT)
        );
    }

    fn append_prepared_synthetics(
        module: &mut Module,
        class_desc: &str,
        helper_fn_name: &str,
        spliced_tag: i32,
    ) {
        // 1. Splice a newly allocated instruction before the terminator of function 0's entry block.
        if let Some(b0) = module
            .func(FuncId::new(0))
            .and_then(|fd| fd.blocks.first().copied())
        {
            let tag_c = module.consts.push(Const::Int32(spliced_tag as u32));
            let (spliced_iid, _) =
                try_alloc_detached_inst_val(module, b0, Op::LoadConst(tag_c)).unwrap();
            if let Some(bb) = module.block_mut(b0) {
                let insert_pos = bb.insts.len().saturating_sub(1);
                bb.insts.insert(insert_pos, spliced_iid);
            }
        }

        // 2. Append a synthetic class and synthetic helper function at the end of `module` arenas.
        let csym = module.sym.intern(class_desc);
        let synth_cid = ClassId::new(module.classes.len() as u32);
        module.classes.push(ClassData::new(csym, csym));

        let fsym = module.sym.intern(helper_fn_name);
        let synth_fid = push_bridge_func(
            module,
            synth_cid,
            fsym,
            FunctionKind::Function,
            Modifiers::PUBLIC,
            TEST_RECEIVER_ABI,
            FuncRole::Normal,
            0,
        );
        let b_synth = alloc_block(module, synth_fid);
        let c_undef = module.consts.push(Const::Undefined);
        let v_undef = emit_block_val(module, b_synth, Op::LoadConst(c_undef));
        emit_block_void(
            module,
            b_synth,
            Op::Return {
                value: Some(v_undef),
            },
        );
    }

    #[derive(Debug)]
    struct PreparingHostPlatform;

    impl AnalysisPlatform for PreparingHostPlatform {
        fn needs_prepare_module(&self, _module: &Module) -> bool {
            true
        }

        fn prepare_module(&self, module: &mut Module) {
            append_prepared_synthetics(
                module,
                "L__host_prepared_synth__;",
                "__host_prepared_helper__",
                101,
            );
        }

        fn extract_bridge_surface_in_range(
            &self,
            module: &Module,
            links: &ModuleLinkTable,
            func_range: Range<usize>,
        ) -> BridgeSurface {
            MockHostPlatform.extract_bridge_surface_in_range(module, links, func_range)
        }
    }

    #[derive(Debug)]
    struct PreparingGuestPlatform;

    impl AnalysisPlatform for PreparingGuestPlatform {
        fn needs_prepare_module(&self, _module: &Module) -> bool {
            true
        }

        fn prepare_module(&self, module: &mut Module) {
            append_prepared_synthetics(
                module,
                "L__guest_prepared_synth__;",
                "__guest_prepared_helper__",
                202,
            );
        }

        fn extract_bridge_surface_in_range(
            &self,
            module: &Module,
            links: &ModuleLinkTable,
            func_range: Range<usize>,
        ) -> BridgeSurface {
            MockGuestPlatform.extract_bridge_surface_in_range(module, links, func_range)
        }
    }

    #[test]
    fn try_link_bridge_modules_preserves_pre_prepare_origins_and_classifies_synthetics() {
        // Host 0: exports `HostAuthCtor` and `fetchTokenA`.
        let mut host0 = Module::new();
        let gh0 = host0.sym.intern("L__global__;");
        let mut cls_h0 = ClassData::new(gh0, gh0);
        cls_h0.role = ClassRole::Global;
        host0.classes.push(cls_h0);
        let ctor_sym = host0.sym.intern("HostAuthCtor");
        let ctor_fid = push_bridge_func(
            &mut host0,
            ClassId::new(0),
            ctor_sym,
            FunctionKind::Constructor,
            Modifiers::PUBLIC,
            TEST_RECEIVER_ABI,
            FuncRole::Normal,
            1,
        );
        let b_ctor = alloc_block(&mut host0, ctor_fid);
        emit_block_void(&mut host0, b_ctor, Op::Return { value: None });

        let ft_sym = host0.sym.intern("fetchTokenA");
        let ft_fid = push_bridge_func(
            &mut host0,
            ClassId::new(0),
            ft_sym,
            FunctionKind::Function,
            Modifiers::PUBLIC,
            TEST_RECEIVER_ABI,
            FuncRole::Normal,
            0,
        );
        let b_ft = alloc_block(&mut host0, ft_fid);
        let empty_shape_h0 = host0.consts.push_object([]);
        let tok_v = emit_block_val(
            &mut host0,
            b_ft,
            Op::AllocObject {
                shape: empty_shape_h0,
            },
        );
        emit_block_void(&mut host0, b_ft, Op::Return { value: Some(tok_v) });
        assert!(verify_module(&host0).is_ok());

        // Host 1: emits `"onSessionReady"` with `ArrayElement` payload (so bridge wiring splices loads/calls).
        let mut host1 = Module::new();
        let gh1 = host1.sym.intern("L__global__;");
        let mut cls_h1 = ClassData::new(gh1, gh1);
        cls_h1.role = ClassRole::Global;
        host1.classes.push(cls_h1);
        let em_sym = host1.sym.intern("emitHostEvent");
        let em_fid = push_bridge_func(
            &mut host1,
            ClassId::new(0),
            em_sym,
            FunctionKind::Function,
            Modifiers::PUBLIC,
            TEST_RECEIVER_ABI,
            FuncRole::ModuleInit,
            0,
        );
        let b_em = alloc_block(&mut host1, em_fid);
        let arr_v = emit_block_val(&mut host1, b_em, Op::AllocArray { shape: None });
        let bus_sym = host1.sym.intern("__host_event_emit__");
        let bus_fn = emit_block_val(
            &mut host1,
            b_em,
            Op::TryGetGlobal {
                name: bus_sym,
                default: None,
            },
        );
        let ev_hs = host1.sym.intern("onSessionReady");
        let ev_hc = host1.consts.push(Const::String(ev_hs));
        let ev_hv = emit_block_val(&mut host1, b_em, Op::LoadConst(ev_hc));
        let host1_emit_call_local = InstId::new(host1.insts.len() as u32);
        let _ = emit_block_val(
            &mut host1,
            b_em,
            Op::Call {
                callee: bus_fn,
                this: None,
                args: vec![ev_hv, arr_v],
                kind: CallKind::Dynamic,
            },
        );
        emit_block_void(&mut host1, b_em, Op::Return { value: None });
        assert!(verify_module(&host1).is_ok());

        // Guest 0: standalone helper module.
        let mut guest0 = Module::new();
        let gg0 = guest0.sym.intern("L__global__;");
        let mut cls_g0 = ClassData::new(gg0, gg0);
        cls_g0.role = ClassRole::Global;
        guest0.classes.push(cls_g0);
        let g0_sym = guest0.sym.intern("guestUtil");
        let g0_fid = push_bridge_func(
            &mut guest0,
            ClassId::new(0),
            g0_sym,
            FunctionKind::Function,
            Modifiers::PUBLIC,
            TEST_RECEIVER_ABI,
            FuncRole::Normal,
            0,
        );
        let b_g0 = alloc_block(&mut guest0, g0_fid);
        emit_block_void(&mut guest0, b_g0, Op::Return { value: None });
        assert!(verify_module(&guest0).is_ok());

        // Guest 1: imports `"MockAuthBridge"` (rewritten in-place) and registers `"onSessionReady"` listener.
        let mut guest1 = Module::new();
        let gg1 = guest1.sym.intern("L__global__;");
        let mut cls_g1 = ClassData::new(gg1, gg1);
        cls_g1.role = ClassRole::Global;
        guest1.classes.push(cls_g1);
        let cb_sym = guest1.sym.intern("onReadyCb");
        let cb_fid = push_bridge_func(
            &mut guest1,
            ClassId::new(0),
            cb_sym,
            FunctionKind::Function,
            Modifiers::PUBLIC,
            TEST_RECEIVER_ABI,
            FuncRole::Normal,
            1,
        );
        let b_cb = alloc_block(&mut guest1, cb_fid);
        let cb_arg = guest1.func(cb_fid).unwrap().params[1];
        emit_block_void(
            &mut guest1,
            b_cb,
            Op::Return {
                value: Some(cb_arg),
            },
        );

        let gmain_sym = guest1.sym.intern("guestEntry");
        let gmain_fid = push_bridge_func(
            &mut guest1,
            ClassId::new(0),
            gmain_sym,
            FunctionKind::Function,
            Modifiers::PUBLIC,
            TEST_RECEIVER_ABI,
            FuncRole::ModuleInit,
            0,
        );
        let bg1 = alloc_block(&mut guest1, gmain_fid);
        let get_mod_sym = guest1.sym.intern("__get_bridge_mod__");
        let get_mod_fn = emit_block_val(
            &mut guest1,
            bg1,
            Op::TryGetGlobal {
                name: get_mod_sym,
                default: None,
            },
        );
        let auth_s = guest1.sym.intern("MockAuthBridge");
        let auth_c = guest1.consts.push(Const::String(auth_s));
        let auth_v = emit_block_val(&mut guest1, bg1, Op::LoadConst(auth_c));
        let guest1_import_inst_local = InstId::new(guest1.insts.len() as u32);
        let _ = emit_block_val(
            &mut guest1,
            bg1,
            Op::Call {
                callee: get_mod_fn,
                this: None,
                args: vec![auth_v],
                kind: CallKind::Dynamic,
            },
        );
        let listen_sym = guest1.sym.intern("__listen_bridge_evt__");
        let listen_fn = emit_block_val(
            &mut guest1,
            bg1,
            Op::TryGetGlobal {
                name: listen_sym,
                default: None,
            },
        );
        let ev_gs = guest1.sym.intern("onSessionReady");
        let ev_gc = guest1.consts.push(Const::String(ev_gs));
        let ev_gv = emit_block_val(&mut guest1, bg1, Op::LoadConst(ev_gc));
        let cb_def = emit_block_val(
            &mut guest1,
            bg1,
            Op::DefineFunc {
                body: cb_fid,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let cb_clos = emit_block_val(&mut guest1, bg1, Op::AllocClosure { func: cb_def });
        let guest1_listen_inst_local = InstId::new(guest1.insts.len() as u32);
        let _ = emit_block_val(
            &mut guest1,
            bg1,
            Op::Call {
                callee: listen_fn,
                this: None,
                args: vec![ev_gv, cb_clos],
                kind: CallKind::Dynamic,
            },
        );
        emit_block_void(&mut guest1, bg1, Op::Return { value: None });
        assert!(verify_module(&guest1).is_ok());

        let expected_bases = [
            BridgeInputBase {
                side: BridgeSide::Host,
                side_index: 0,
                base_classes: host0.classes.len() as u32,
                base_funcs: host0.functions.len() as u32,
                base_insts: host0.insts.len() as u32,
            },
            BridgeInputBase {
                side: BridgeSide::Host,
                side_index: 1,
                base_classes: host1.classes.len() as u32,
                base_funcs: host1.functions.len() as u32,
                base_insts: host1.insts.len() as u32,
            },
            BridgeInputBase {
                side: BridgeSide::Guest,
                side_index: 0,
                base_classes: guest0.classes.len() as u32,
                base_funcs: guest0.functions.len() as u32,
                base_insts: guest0.insts.len() as u32,
            },
            BridgeInputBase {
                side: BridgeSide::Guest,
                side_index: 1,
                base_classes: guest1.classes.len() as u32,
                base_funcs: guest1.functions.len() as u32,
                base_insts: guest1.insts.len() as u32,
            },
        ];

        let tok = CancelToken::new();
        let linked = try_link_bridge_modules(
            &PreparingHostPlatform,
            &PreparingGuestPlatform,
            [("host/auth", host0), ("host/events", host1)],
            [
                ("guest/util".to_owned(), guest0),
                ("guest/entry".to_owned(), guest1),
            ],
            Some(&tok),
        )
        .expect("bridge link must succeed");

        assert!(
            verify_module(&linked.module).is_ok(),
            "verify errors: {:?}",
            verify_module(&linked.module)
        );
        assert_eq!(linked.inputs.as_ref(), &expected_bases);
        assert_eq!(linked.report.host_module_count, 2);
        assert_eq!(linked.report.guest_module_count, 2);
        assert_eq!(linked.report.rewritten_import_sites, 1);
        assert_eq!(linked.report.linked_event_channels, vec!["onSessionReady"]);

        // 1. Every pre-prepare ID across all 4 modules must roundtrip forward and reverse as `Input`.
        for base in &expected_bases {
            for ci in 0..base.base_classes {
                let local = ClassId::new(ci);
                let merged_cid = linked
                    .merged_class_id(base.side, base.side_index, local)
                    .expect("pre-prepare class must map forward");
                assert_eq!(
                    linked.resolve_class_origin(merged_cid),
                    BridgeClassOrigin::Input {
                        side: base.side,
                        side_index: base.side_index,
                        class_id: local,
                    }
                );
            }
            assert_eq!(
                linked.merged_class_id(base.side, base.side_index, ClassId::new(base.base_classes)),
                None,
                "post-prepare synthetic ClassId must not be accepted as pre-prepare local ID"
            );

            for fi in 0..base.base_funcs {
                let local = FuncId::new(fi);
                let merged_fid = linked
                    .merged_func_id(base.side, base.side_index, local)
                    .expect("pre-prepare func must map forward");
                assert_eq!(
                    linked.resolve_func_origin(merged_fid),
                    BridgeFuncOrigin::Input {
                        side: base.side,
                        side_index: base.side_index,
                        func_id: local,
                    }
                );
            }
            assert_eq!(
                linked.merged_func_id(base.side, base.side_index, FuncId::new(base.base_funcs)),
                None,
                "post-prepare synthetic FuncId must not be accepted as pre-prepare local ID"
            );

            for ii in 0..base.base_insts {
                let local = InstId::new(ii);
                let merged_iid = linked
                    .merged_inst_id(base.side, base.side_index, local)
                    .expect("pre-prepare inst must map forward");
                assert_eq!(
                    linked.resolve_inst_origin(merged_iid),
                    BridgeInstOrigin::Input {
                        side: base.side,
                        side_index: base.side_index,
                        inst_id: local,
                    }
                );
            }
            assert_eq!(
                linked.merged_inst_id(base.side, base.side_index, InstId::new(base.base_insts)),
                None,
                "post-prepare synthetic InstId must not be accepted as pre-prepare local ID"
            );
        }
        assert_eq!(
            linked.merged_class_id(BridgeSide::Host, 2, ClassId::new(0)),
            None
        );
        assert_eq!(
            linked.merged_func_id(BridgeSide::Guest, 2, FuncId::new(0)),
            None
        );
        assert_eq!(
            linked.merged_inst_id(BridgeSide::Host, 2, InstId::new(0)),
            None
        );

        // Rewritten in-place guest import site retains its pre-prepare `Input` origin!
        let merged_import_iid = linked
            .merged_inst_id(BridgeSide::Guest, 1, guest1_import_inst_local)
            .unwrap();
        assert!(matches!(
            linked.module.inst(merged_import_iid).map(|i| &i.op),
            Some(Op::TryGetGlobal { .. })
        ));
        assert_eq!(
            linked.resolve_inst_origin(merged_import_iid),
            BridgeInstOrigin::Input {
                side: BridgeSide::Guest,
                side_index: 1,
                inst_id: guest1_import_inst_local,
            }
        );

        // 2. `prepare_module`-appended classes, functions, and spliced instructions classify as `PreparedSynthetic`.
        for (merge_idx, base) in expected_bases.iter().enumerate() {
            let prep_cid = linked
                .origins
                .merged_class_id(merge_idx as u32, ClassId::new(base.base_classes))
                .expect("prepared synthetic class in ModuleOriginMap");
            assert_eq!(
                linked.resolve_class_origin(prep_cid),
                BridgeClassOrigin::PreparedSynthetic {
                    side: base.side,
                    side_index: base.side_index,
                }
            );

            let prep_fid = linked
                .origins
                .merged_func_id(merge_idx as u32, FuncId::new(base.base_funcs))
                .expect("prepared synthetic func in ModuleOriginMap");
            assert_eq!(
                linked.resolve_func_origin(prep_fid),
                BridgeFuncOrigin::PreparedSynthetic {
                    side: base.side,
                    side_index: base.side_index,
                }
            );

            // Both the spliced instruction (`base_insts`) and the prepared helper's own instructions
            // (`base_insts + 1..`) must classify as `PreparedSynthetic`.
            let spliced_iid = linked
                .origins
                .merged_inst_id(merge_idx as u32, InstId::new(base.base_insts))
                .expect("prepared spliced inst in ModuleOriginMap");
            assert_eq!(
                linked.resolve_inst_origin(spliced_iid),
                BridgeInstOrigin::PreparedSynthetic {
                    side: base.side,
                    side_index: base.side_index,
                }
            );
            // Verify the spliced instruction is actually seated inside pre-prepare function 0's block!
            let f0_merged = linked
                .merged_func_id(base.side, base.side_index, FuncId::new(0))
                .unwrap();
            let f0_b0 = linked.module.func(f0_merged).unwrap().blocks[0];
            assert!(
                linked
                    .module
                    .block(f0_b0)
                    .unwrap()
                    .insts
                    .contains(&spliced_iid)
            );
        }

        // 3. `wire_bridge_surfaces`-synthesized class, `__erek_bridge_init__`, trampolines, and
        //    spliced event-bus instructions classify as `BridgeSynthetic`.
        let init_fid = linked
            .report
            .synthesized_init_func
            .expect("synthesized __erek_bridge_init__");
        assert_eq!(
            linked.resolve_func_origin(init_fid),
            BridgeFuncOrigin::BridgeSynthetic
        );
        let bridge_cid = linked.module.func(init_fid).unwrap().class_id;
        assert_eq!(
            linked.resolve_class_origin(bridge_cid),
            BridgeClassOrigin::BridgeSynthetic
        );
        for &b in &linked.module.func(init_fid).unwrap().blocks {
            for &iid in &linked.module.block(b).unwrap().insts {
                assert_eq!(
                    linked.resolve_inst_origin(iid),
                    BridgeInstOrigin::BridgeSynthetic
                );
            }
        }

        let tramp_fid = linked
            .module
            .functions
            .iter()
            .enumerate()
            .find_map(|(fi, fd)| {
                (linked.module.sym.resolve(fd.name)
                    == Some("__erek_tramp_MockAuthBridge_fetchToken"))
                .then_some(FuncId::new(fi as u32))
            })
            .expect("synthesized trampoline");
        assert_eq!(
            linked.resolve_func_origin(tramp_fid),
            BridgeFuncOrigin::BridgeSynthetic
        );
        for &b in &linked.module.func(tramp_fid).unwrap().blocks {
            for &iid in &linked.module.block(b).unwrap().insts {
                assert_eq!(
                    linked.resolve_inst_origin(iid),
                    BridgeInstOrigin::BridgeSynthetic
                );
            }
        }

        // Spliced `ArrayElement` event load/dispatch instructions after `emitHostEvent`'s call
        // and spliced `StoreGlobal` after `guestEntry`'s listener registration must be `BridgeSynthetic`.
        let merged_emit_call = linked
            .merged_inst_id(BridgeSide::Host, 1, host1_emit_call_local)
            .unwrap();
        let emit_block = linked.module.inst(merged_emit_call).unwrap().block;
        let emit_insts = &linked.module.block(emit_block).unwrap().insts;
        let emit_pos = emit_insts
            .iter()
            .position(|&i| i == merged_emit_call)
            .unwrap();
        // `ArrayElement` splices 4 instructions (`LoadConst`, `LoadPropIdx`, `TryGetGlobal`, `Call`).
        for &spliced_evt_iid in &emit_insts[emit_pos + 1..emit_pos + 5] {
            assert_eq!(
                linked.resolve_inst_origin(spliced_evt_iid),
                BridgeInstOrigin::BridgeSynthetic
            );
        }

        let merged_listen_call = linked
            .merged_inst_id(BridgeSide::Guest, 1, guest1_listen_inst_local)
            .unwrap();
        let listen_block = linked.module.inst(merged_listen_call).unwrap().block;
        let listen_insts = &linked.module.block(listen_block).unwrap().insts;
        let listen_pos = listen_insts
            .iter()
            .position(|&i| i == merged_listen_call)
            .unwrap();
        assert_eq!(
            linked.resolve_inst_origin(listen_insts[listen_pos + 1]),
            BridgeInstOrigin::BridgeSynthetic
        );

        // Out-of-range sentinel IDs also classify cleanly as `BridgeSynthetic`.
        assert_eq!(
            linked.resolve_class_origin(ClassId::new(u32::MAX)),
            BridgeClassOrigin::BridgeSynthetic
        );
        assert_eq!(
            linked.resolve_func_origin(FuncId::new(u32::MAX)),
            BridgeFuncOrigin::BridgeSynthetic
        );
        assert_eq!(
            linked.resolve_inst_origin(InstId::new(u32::MAX)),
            BridgeInstOrigin::BridgeSynthetic
        );
    }

    #[test]
    fn try_link_bridge_modules_honors_precancelled_and_midstream_cancel_tokens() {
        #[derive(Debug)]
        struct CancellingPlatform {
            tok: CancelToken,
        }

        impl AnalysisPlatform for CancellingPlatform {
            fn prepare_module(&self, _module: &mut Module) {
                self.tok.cancel();
            }
        }

        // 1. Pre-cancelled token must abort immediately before even polling input iterators.
        let precancelled = CancelToken::new();
        precancelled.cancel();
        assert_eq!(
            try_link_bridge_modules(
                &MockHostPlatform,
                &MockGuestPlatform,
                Vec::<(String, Module)>::new(),
                Vec::<(String, Module)>::new(),
                Some(&precancelled),
            )
            .unwrap_err(),
            ExecutionError::Cancelled
        );

        let mut polled = false;
        let never_polled = std::iter::from_fn(|| {
            polled = true;
            Some(("host/0", Module::new()))
        });
        assert_eq!(
            try_link_bridge_modules(
                &MockHostPlatform,
                &MockGuestPlatform,
                never_polled,
                std::iter::empty::<(&str, Module)>(),
                Some(&precancelled),
            )
            .unwrap_err(),
            ExecutionError::Cancelled
        );
        assert!(
            !polled,
            "pre-cancelled token must not advance lazy input iterators"
        );

        // 2. Mid-stream cancellation during module 0's `prepare_module` stops streaming before module 1.
        let mid_tok = CancelToken::new();
        let cancelling_host = CancellingPlatform {
            tok: mid_tok.clone(),
        };
        let mut yielded = 0usize;
        let lazy_hosts = (0..3).map(|idx| {
            yielded += 1;
            (format!("host/{idx}"), Module::new())
        });
        assert_eq!(
            try_link_bridge_modules(
                &cancelling_host,
                &MockGuestPlatform,
                lazy_hosts,
                [("guest/0", Module::new())],
                Some(&mid_tok),
            )
            .unwrap_err(),
            ExecutionError::Cancelled
        );
        assert_eq!(
            yielded, 1,
            "mid-stream cancellation must stop pulling subsequent lazy modules"
        );
    }
}
