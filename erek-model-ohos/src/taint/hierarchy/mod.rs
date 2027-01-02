//! Local ArkUI `ViewPU` / `View` / `ViewV2` & OHOS lifecycle class hierarchy index.

mod methods;
mod queries;

use std::collections::{BTreeMap, HashMap, HashSet};

use erek_analysis::callgraph::ReactiveModelIndex;
use erek_analysis::dataflow::StaticLexEnvIndex;
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::collections::{DetHashMap, DetHashSet};
use erek_ir::{ClassId, FuncId, InstId, LexEnvKind, Module, Sym, ValueId};
use erek_taint::oracle::Oracle;
use erek_taint::platform::{ReactiveTaintBuildCtx, ReactiveTaintViewCtx};

use crate::reactive::hierarchy::{OhosMethodIntervals, OhosOverrideIntervals, OhosViewForest};
use crate::reactive::{EscapedClasses, PeeledVals};

#[inline]
pub(super) fn is_view_bookkeeping_method_name(name: &str) -> bool {
    crate::generated::arkui_tables::is_arkui_view_bookkeeping_method(name)
}

#[inline]
pub(super) fn is_modeled_sdk_view_method_name(name: &str) -> bool {
    matches!(
        name,
        "declareWatch"
            | "observeComponentCreation"
            | "observeComponentCreation2"
            | "observeRecycleComponentCreation"
            | "ifElseBranchUpdateFunction"
            | "forEachUpdateFunction"
            | "initParam"
            | "updateParam"
            | "createStorageLink"
            | "createStorageProp"
            | "createLocalStorageLink"
            | "createLocalStorageProp"
            | "initializeConsume"
    ) || is_view_bookkeeping_method_name(name)
}

const MAX_CARRIER_CLASS_SITES: usize = 32;

#[derive(Default)]
pub(super) struct HierarchyEulerIndex {
    pub(super) forest: OhosViewForest,
    pub(super) overrides: OhosOverrideIntervals,
    pub(super) methods: OhosMethodIntervals,
}

pub(super) struct LocalViewHierarchy {
    pub(super) ctor_to_class_site: HashMap<FuncId, InstId>,
    pub(super) non_self_return_class_sites: HashSet<InstId>,
    pub(super) saturated_val_cls: HashSet<ValueId>,
    pub(super) may_unknown_cls: HashSet<ValueId>,
    view_class_sites: HashSet<InstId>,
    sdk_base_class_sites: HashSet<InstId>,
    direct_sdk_base_classes: HashSet<InstId>,
    proto_mutated_classes: HashSet<InstId>,
    global_proto_mutated: bool,
    escaped_cls: EscapedClasses,
    escaped_view_sites: Box<[InstId]>,
    escaped_view_sites_saturated: bool,
    escaped_proto_overrides: DetHashSet<Sym>,
    escaped_proto_mutated: bool,
    escaped_dyn_overridden: bool,
    escaped_proto_methods_by_sym: DetHashMap<Sym, Vec<FuncId>>,
    saturated_proto_methods_by_sym: DetHashMap<Sym, Vec<FuncId>>,
    escaped_view_prop_closures: DetHashMap<Sym, Vec<FuncId>>,
    saturated_view_prop_closures: DetHashMap<Sym, Vec<FuncId>>,
    class_super_site: HashMap<InstId, InstId>,
    pub(super) view_func_class_sites: HashMap<FuncId, Vec<InstId>>,
    pub(super) saturated_view_funcs: HashSet<FuncId>,
    pub(super) escaped_proto_bound_funcs: DetHashSet<FuncId>,
    pub(super) non_view_owned_funcs: HashSet<FuncId>,
    pub(super) sdk_func_class_site: HashMap<FuncId, InstId>,
    pub(super) ambiguous_sdk_funcs: HashSet<FuncId>,
    ctor_of_sdk_func: HashMap<FuncId, FuncId>,
    direct_sdk_member_funcs: HashSet<FuncId>,
    definite_own_inst_overrides: HashSet<(InstId, Sym)>,
    own_inst_overrides: HashSet<(InstId, Sym)>,
    definite_method_sites: HashSet<(InstId, Sym)>,
    bridged_prop_set: HashSet<(InstId, Sym)>,
    dyn_overridden_classes: HashSet<InstId>,
    inst_methods_by_class: HashMap<(InstId, Sym), Vec<FuncId>>,
    overflow_method_groups: Vec<std::sync::Arc<[FuncId]>>,
    overflow_direct_groups: BTreeMap<crate::reactive::arkui_v2::ClassPropTarget, Vec<u32>>,
    shadowed_sdk_view_methods: HashSet<Sym>,
    all_sdk_view_methods_shadowed: bool,
    valid_sdk_this: HashMap<FuncId, HashSet<ValueId>>,
    any_may_view_this: HashSet<(FuncId, ValueId)>,
    this_lex_slots: HashSet<(u32, u16)>,
    non_this_lex_slots: HashSet<(u32, u16)>,
    conflicting_non_this_lex_slots: HashSet<(u32, u16)>,
    unmapped_non_this_slots: HashSet<(ClassId, LexEnvKind, u16)>,
    unmapped_conflicting_non_this_slots: HashSet<(ClassId, LexEnvKind, u16)>,
    euler: HierarchyEulerIndex,
}

pub(super) struct HierarchyBuildInputs<'a, 'm> {
    pub(super) module: &'m Module,
    pub(super) links: &'a ModuleLinkTable,
    pub(super) static_lex_env: &'a StaticLexEnvIndex,
    pub(super) reactive_model: Option<&'a ReactiveModelIndex>,
    pub(super) oracle: &'a Oracle<'m>,
    pub(super) harness_func: Option<FuncId>,
    pub(super) v2_scan: &'a crate::reactive::arkui_v2::ArkUiV2Scan,
}

impl LocalViewHierarchy {
    pub(super) fn build_with_peeled(
        ctx: &ReactiveTaintViewCtx<'_, '_>,
        v2_scan: &crate::reactive::arkui_v2::ArkUiV2Scan,
        peeled: &PeeledVals,
    ) -> Self {
        let oracle = ctx.oracle();
        Self::build_with_inputs(
            &HierarchyBuildInputs {
                module: ctx.module(),
                links: ctx.links(),
                static_lex_env: ctx.static_lex_env(),
                reactive_model: ctx.reactive_model(),
                oracle: &oracle,
                harness_func: ctx.harness_func(),
                v2_scan,
            },
            peeled,
        )
    }

    pub(super) fn build_for_pass1(
        ctx: &ReactiveTaintBuildCtx<'_>,
        v2_scan: &crate::reactive::arkui_v2::ArkUiV2Scan,
        peeled: &PeeledVals,
    ) -> Self {
        Self::build_with_inputs(
            &HierarchyBuildInputs {
                module: ctx.module,
                links: ctx.links,
                static_lex_env: ctx.static_lex_env,
                reactive_model: Some(ctx.reactive_model),
                oracle: ctx.oracle,
                harness_func: ctx.harness_func,
                v2_scan,
            },
            peeled,
        )
    }

    fn build_with_inputs(inputs: &HierarchyBuildInputs<'_, '_>, peeled: &PeeledVals) -> Self {
        let v2_scan = inputs.v2_scan;
        let prepared = &v2_scan.view_hierarchy;

        if prepared.sdk_base_class_sites.is_empty() {
            return Self {
                ctor_to_class_site: prepared.ctor_to_class_site.clone(),
                non_self_return_class_sites: HashSet::new(),
                saturated_val_cls: v2_scan.saturated_val_cls.clone(),
                may_unknown_cls: v2_scan.may_unknown_cls.clone(),
                view_class_sites: prepared.view_class_sites.clone(),
                sdk_base_class_sites: prepared.sdk_base_class_sites.clone(),
                direct_sdk_base_classes: prepared.direct_sdk_base_classes.clone(),
                proto_mutated_classes: HashSet::new(),
                global_proto_mutated: false,
                escaped_cls: EscapedClasses::default(),
                escaped_view_sites: Box::new([]),
                escaped_view_sites_saturated: false,
                escaped_proto_overrides: DetHashSet::default(),
                escaped_proto_mutated: false,
                escaped_dyn_overridden: false,
                escaped_proto_methods_by_sym: DetHashMap::default(),
                saturated_proto_methods_by_sym: DetHashMap::default(),
                escaped_view_prop_closures: DetHashMap::default(),
                saturated_view_prop_closures: DetHashMap::default(),
                class_super_site: prepared.class_super_site.clone(),
                view_func_class_sites: HashMap::new(),
                saturated_view_funcs: HashSet::new(),
                escaped_proto_bound_funcs: DetHashSet::default(),
                non_view_owned_funcs: HashSet::new(),
                sdk_func_class_site: HashMap::new(),
                ambiguous_sdk_funcs: HashSet::new(),
                ctor_of_sdk_func: HashMap::new(),
                direct_sdk_member_funcs: HashSet::new(),
                definite_own_inst_overrides: HashSet::new(),
                own_inst_overrides: HashSet::new(),
                definite_method_sites: HashSet::new(),
                bridged_prop_set: HashSet::new(),
                dyn_overridden_classes: HashSet::new(),
                inst_methods_by_class: HashMap::new(),
                overflow_method_groups: Vec::new(),
                overflow_direct_groups: BTreeMap::new(),
                shadowed_sdk_view_methods: HashSet::new(),
                all_sdk_view_methods_shadowed: false,
                valid_sdk_this: HashMap::new(),
                any_may_view_this: HashSet::new(),
                this_lex_slots: HashSet::new(),
                non_this_lex_slots: HashSet::new(),
                conflicting_non_this_lex_slots: HashSet::new(),
                unmapped_non_this_slots: HashSet::new(),
                unmapped_conflicting_non_this_slots: HashSet::new(),
                euler: HierarchyEulerIndex::default(),
            };
        }

        let mut bridged_prop_set: HashSet<(InstId, Sym)> = HashSet::new();
        if let Some(pi) = inputs.reactive_model {
            for &cs in &prepared.view_class_sites {
                for br in pi.bridges_of_class(cs) {
                    bridged_prop_set.insert((cs, br.prop));
                }
            }
        }

        let mut hier = Self {
            ctor_to_class_site: prepared.ctor_to_class_site.clone(),
            non_self_return_class_sites: prepared.non_self_return_class_sites.clone(),
            saturated_val_cls: v2_scan.saturated_val_cls.clone(),
            may_unknown_cls: v2_scan.may_unknown_cls.clone(),
            view_class_sites: prepared.view_class_sites.clone(),
            sdk_base_class_sites: prepared.sdk_base_class_sites.clone(),
            direct_sdk_base_classes: prepared.direct_sdk_base_classes.clone(),
            proto_mutated_classes: HashSet::new(),
            global_proto_mutated: false,
            escaped_cls: prepared.escaped_cls.clone(),
            escaped_view_sites: Box::new([]),
            escaped_view_sites_saturated: false,
            escaped_proto_overrides: DetHashSet::default(),
            escaped_proto_mutated: false,
            escaped_dyn_overridden: false,
            escaped_proto_methods_by_sym: DetHashMap::default(),
            saturated_proto_methods_by_sym: DetHashMap::default(),
            escaped_view_prop_closures: DetHashMap::default(),
            saturated_view_prop_closures: DetHashMap::default(),
            class_super_site: prepared.class_super_site.clone(),
            view_func_class_sites: HashMap::new(),
            saturated_view_funcs: HashSet::new(),
            escaped_proto_bound_funcs: DetHashSet::default(),
            non_view_owned_funcs: HashSet::new(),
            sdk_func_class_site: HashMap::new(),
            ambiguous_sdk_funcs: HashSet::new(),
            ctor_of_sdk_func: HashMap::new(),
            direct_sdk_member_funcs: HashSet::new(),
            definite_own_inst_overrides: HashSet::new(),
            own_inst_overrides: HashSet::new(),
            definite_method_sites: HashSet::new(),
            bridged_prop_set,
            dyn_overridden_classes: prepared.ambiguous_super_classes.clone(),
            inst_methods_by_class: HashMap::new(),
            overflow_method_groups: Vec::new(),
            overflow_direct_groups: BTreeMap::new(),
            shadowed_sdk_view_methods: HashSet::new(),
            all_sdk_view_methods_shadowed: false,
            valid_sdk_this: HashMap::new(),
            any_may_view_this: HashSet::new(),
            this_lex_slots: HashSet::new(),
            non_this_lex_slots: HashSet::new(),
            conflicting_non_this_lex_slots: HashSet::new(),
            unmapped_non_this_slots: HashSet::new(),
            unmapped_conflicting_non_this_slots: HashSet::new(),
            euler: HierarchyEulerIndex::default(),
        };
        hier.populate_methods_and_this(peeled, inputs);
        hier.rebuild_euler_index(&prepared.class_sites_ordered);
        hier
    }
}
