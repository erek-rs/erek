//! Helper routines for [`super::build_ohos_reactive_index_with_lex_env`]: SDK symbol
//! resolution, `ViewPU` / `ViewV2` `this` carrier tracking, `@Watch` (`this.declareWatch`),
//! render-closure calls, `@Param` sync (`initParam` / `updateParam`), and SDK bookkeeping
//! method indexing.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use erek_analysis::callgraph::reactive::{
    ChannelDomain, DeclareWatchCall, ReactiveAccessorBridge, ReactiveWrapperKind,
    ViewParamSyncCall, ViewRenderCall, peel_callable_func,
};
use erek_analysis::dataflow::const_strings::{
    AccessorKey, AccessorPair, Placement, peel_movs_and_hole_checks,
};
use erek_analysis::dataflow::{
    ParamBinding, StaticLexEnvIndex, const_string_sym, definitely_not_callable, param_binding,
};
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::collections::{DetHashMap, DetHashSet, Worklist};
use erek_ir::{CallKind, ClassId, FuncId, InstId, LexEnvKind, Module, Op, Sym, ValueDef, ValueId};

use super::accessors::{EscapedClasses, EscapedProtoMutations, PeeledVals, coalesce_intervals};
use super::lex_kind_tag;

type AccessorLookup = HashMap<AccessorKey, AccessorPair>;

/// Output of indexing `ViewPU` / `ViewV2` `this.<mname>(...)` SDK methods.
#[derive(Default)]
pub(super) struct IndexedViewSdkCalls {
    pub(super) declare_watch_calls: HashMap<InstId, DeclareWatchCall>,
    pub(super) view_render_calls: HashMap<InstId, ViewRenderCall>,
    pub(super) view_param_sync_calls: HashMap<InstId, ViewParamSyncCall>,
    pub(super) view_this_bookkeeping_calls: HashSet<InstId>,
    pub(super) view_cand_bookkeeping_calls: HashSet<InstId>,
    pub(super) view_method_loads: HashMap<InstId, ValueId>,
    pub(super) uncertain_view_sdk_calls: HashSet<InstId>,
}

/// Whether `name` is one of the pure void/primitive ArkUI `ViewPU` / `ViewV2`
/// SDK bookkeeping methods.
#[inline]
pub(super) fn is_view_bookkeeping_method_name(name: &str) -> bool {
    crate::generated::arkui_tables::is_arkui_view_bookkeeping_method(name)
}

/// Whether `name` is an ArkUI `ViewPU` / `View` / `ViewV2` / `BaseCustomDialog`
/// lifecycle/render method invoked by ACE Engine on mounted child components,
/// returning `Some(takes_params_obj)`.
#[inline]
pub(super) fn classify_view_lifecycle_method_name(name: &str) -> Option<bool> {
    if name == "initialRenderView" {
        return Some(false);
    }
    crate::generated::arkui_tables::classify_arkui_view_lifecycle_method(name)
}

/// Whether `s` is an ArkUI compiler-synthesized double-underscore backing state
/// slot (`this.__foo`) on `ViewPU` / `View` / `ViewV2` / `BaseCustomDialog`
/// proven free of inherited setters or non-writable descriptors on SDK base prototypes.
#[must_use]
pub(super) fn is_arkui_view_setter_free_backing_name(s: &str) -> bool {
    if !s.starts_with("__") || s.len() <= 2 {
        return false;
    }
    if s.ends_with("__Internal")
        || matches!(
            s,
            "__proto__"
                | "__localStorage_"
                | "__parent_"
                | "__reusableUpdateMethod__"
                | "__rootViewOfBuild__"
                | "__computedProps__"
                | "__monitorProps__"
                | "__syncMonitorProps__"
        )
    {
        return false;
    }
    !is_view_bookkeeping_method_name(s)
        && !crate::generated::arkui_tables::is_synthetic_view_method(s)
        && classify_view_lifecycle_method_name(s).is_none()
}

/// Whether `name` is one of the 21 OpenHarmony Stage/FA SDK lifecycle base
/// classes (`UIAbility`, `Ability`, `*ExtensionAbility`, `AbilityStage`).
pub(super) fn is_ohos_lifecycle_sdk_base_name(name: &str) -> bool {
    matches!(
        name,
        "UIAbility"
            | "Ability"
            | "UIExtensionAbility"
            | "FormExtensionAbility"
            | "BackupExtensionAbility"
            | "WorkSchedulerExtensionAbility"
            | "ServiceExtensionAbility"
            | "DataShareExtensionAbility"
            | "AccessibilityExtensionAbility"
            | "EnterpriseAdminExtensionAbility"
            | "InputMethodExtensionAbility"
            | "WallpaperExtensionAbility"
            | "DriverExtensionAbility"
            | "ShareExtensionAbility"
            | "ActionExtensionAbility"
            | "PhotoEditorExtensionAbility"
            | "AutoFillExtensionAbility"
            | "EmbeddedUIExtensionAbility"
            | "VpnExtensionAbility"
            | "ExtensionAbility"
            | "AbilityStage"
    )
}

/// Whether `name` is a native ArkUI or OHOS lifecycle class/wrapper/decorator/singleton
/// symbol injected by ACE Engine / ArkRuntime (shadowed only by explicit global writes to `name`).
pub(super) fn is_arkui_core_global_ident(name: &str) -> bool {
    crate::generated::arkui_tables::classify_arkui_view_base(name).is_some()
        || crate::generated::arkui_tables::is_arkui_state_mgmt_v2_global(name)
        || crate::generated::arkui_tables::classify_arkui_decorator_ident(name).is_some()
        || classify_wrapper_ctor_name(name).is_some()
        || is_ohos_lifecycle_sdk_base_name(name)
        || matches!(
            name,
            "ObservedObject"
                | "SubscriberManager"
                | "AppStorage"
                | "LocalStorage"
                | "loadDocument"
                | "registerNamedRoute"
        )
}

const MAX_VIEW_OWNER_SITES: usize = 32;

/// Build deterministic (`N20`) `parent_class_site -> sorted child_class_sites` map.
#[must_use]
pub(super) fn build_class_sub_sites(
    class_super_site: &HashMap<InstId, InstId>,
) -> BTreeMap<InstId, Vec<InstId>> {
    let mut class_sub_sites: BTreeMap<InstId, Vec<InstId>> = BTreeMap::new();
    for (&sub, &sup) in class_super_site {
        class_sub_sites.entry(sup).or_default().push(sub);
    }
    for subs in class_sub_sites.values_mut() {
        subs.sort_unstable_by_key(|id| id.raw());
        subs.dedup();
    }
    class_sub_sites
}

#[inline]
pub(crate) fn intervals_overlap(intervals: &[(u32, u32)], lo: u32, hi: u32) -> bool {
    if lo >= hi {
        return false;
    }
    let idx = intervals.partition_point(|&(_, b)| b <= lo);
    intervals.get(idx).is_some_and(|&(a, _)| a < hi)
}

/// Pre-indexed Euler-tour interval `[tin, tout)` (`O(1)` undeclared-property check,
/// `O(log K)` coalesced-interval ancestor/descendant lookup, `0` recursion).
pub(super) struct ViewFamilyMemberIndex {
    cls_to_idx: DetHashMap<InstId, u32>,
    tin: Vec<u32>,
    tout: Vec<u32>,
    family_opaque: Vec<bool>,
    family_escaped: Vec<bool>,
    definite_intervals_by_prop: DetHashMap<Sym, Box<[(u32, u32)]>>,
    inclusive_intervals_by_prop: DetHashMap<Sym, Box<[(u32, u32)]>>,
    escaped_proto_syms: DetHashSet<Sym>,
    escaped_proto_opaque: bool,
    all_classes_escaped: bool,
    global_props: HashSet<Sym>,
    global_opaque: bool,
}

impl ViewFamilyMemberIndex {
    #[expect(
        clippy::too_many_arguments,
        reason = "builds Euler-tour + coalesced interval index over finalized class/bridge/accessor tables"
    )]
    #[must_use]
    pub(super) fn build(
        class_super_site: &HashMap<InstId, InstId>,
        class_sub_sites: &BTreeMap<InstId, Vec<InstId>>,
        escaped_cls: &EscapedClasses,
        escaped_proto: &EscapedProtoMutations,
        own_non_bridge_inst_members: &HashSet<(InstId, Sym)>,
        may_own_non_bridge_inst_members: &HashSet<(InstId, Sym)>,
        global_own_non_bridge_inst_member_syms: &HashSet<Sym>,
        opaque_inst_member_classes: &HashSet<InstId>,
        global_opaque_inst_members: bool,
        bridges_by_class_prop: &HashMap<(InstId, Sym), ReactiveAccessorBridge>,
        accessor_lookup: &AccessorLookup,
    ) -> Self {
        let mut all_sites: Vec<InstId> = class_super_site
            .keys()
            .copied()
            .chain(class_super_site.values().copied())
            .chain(class_sub_sites.keys().copied())
            .chain(class_sub_sites.values().flat_map(|v| v.iter().copied()))
            .chain(escaped_cls.sites.iter().copied())
            .chain(own_non_bridge_inst_members.iter().map(|&(cs, _)| cs))
            .chain(may_own_non_bridge_inst_members.iter().map(|&(cs, _)| cs))
            .chain(opaque_inst_member_classes.iter().copied())
            .chain(bridges_by_class_prop.keys().map(|&(cs, _)| cs))
            .chain(
                accessor_lookup
                    .keys()
                    .filter(|k| k.placement == Placement::Instance)
                    .map(|k| k.class_site),
            )
            .collect();
        all_sites.sort_unstable_by_key(|id| id.raw());
        all_sites.dedup();

        let n = all_sites.len();
        let mut cls_to_idx: DetHashMap<InstId, u32> = DetHashMap::default();
        for (i, &cs) in all_sites.iter().enumerate() {
            if let Ok(u) = u32::try_from(i) {
                cls_to_idx.insert(cs, u);
            }
        }

        let mut forest_parent: Vec<Option<u32>> = vec![None; n];
        let is_escaped_node: Vec<bool> = all_sites
            .iter()
            .map(|cs| escaped_cls.all_escaped || escaped_cls.sites.contains(cs))
            .collect();
        let mut is_opaque_node: Vec<bool> = all_sites
            .iter()
            .enumerate()
            .map(|(i, cs)| {
                opaque_inst_member_classes.contains(cs)
                    || (is_escaped_node[i] && escaped_proto.opaque)
            })
            .collect();
        let mut visit_state: Vec<u8> = vec![0; n];
        let mut path: Vec<u32> = Vec::new();

        for start in 0..n {
            if visit_state[start] != 0 {
                continue;
            }
            path.clear();
            let mut cur = start;
            loop {
                visit_state[cur] = 1;
                path.push(cur as u32);
                let Some(sup_u) = class_super_site
                    .get(&all_sites[cur])
                    .and_then(|s| cls_to_idx.get(s).copied())
                else {
                    break;
                };
                let sup_i = sup_u as usize;
                match visit_state[sup_i] {
                    0 => {
                        forest_parent[cur] = Some(sup_u);
                        cur = sup_i;
                    }
                    1 => {
                        if let Some(cyc_pos) = path.iter().position(|&p| p == sup_u) {
                            for &cyc_u in &path[cyc_pos..] {
                                is_opaque_node[cyc_u as usize] = true;
                            }
                        }
                        break;
                    }
                    _ => {
                        forest_parent[cur] = Some(sup_u);
                        break;
                    }
                }
            }
            for &u in &path {
                visit_state[u as usize] = 2;
            }
        }

        let mut children: Vec<Vec<u32>> = vec![Vec::new(); n];
        for (u, &p_opt) in forest_parent.iter().enumerate() {
            if let Some(p) = p_opt
                && let Ok(uu) = u32::try_from(u)
            {
                children[p as usize].push(uu);
            }
        }

        let mut tin: Vec<u32> = vec![0; n];
        let mut tout: Vec<u32> = vec![0; n];
        let mut anc_opaque: Vec<bool> = vec![false; n];
        let mut sub_opaque: Vec<bool> = is_opaque_node.clone();
        let mut anc_escaped: Vec<bool> = vec![false; n];
        let mut sub_escaped: Vec<bool> = is_escaped_node.clone();
        let mut timer = 0u32;
        let mut dfs: Vec<(u32, u32)> = Vec::new();
        for (root, &p_opt) in forest_parent.iter().enumerate() {
            if p_opt.is_some() {
                continue;
            }
            let Ok(root_u) = u32::try_from(root) else {
                continue;
            };
            dfs.push((root_u, 0));
            while let Some(&mut (u, ref mut ci)) = dfs.last_mut() {
                let ui = u as usize;
                if *ci == 0 {
                    tin[ui] = timer;
                    timer += 1;
                    let p_op = forest_parent[ui].is_some_and(|p| anc_opaque[p as usize]);
                    anc_opaque[ui] = p_op || is_opaque_node[ui];
                    let p_esc = forest_parent[ui].is_some_and(|p| anc_escaped[p as usize]);
                    anc_escaped[ui] = p_esc || is_escaped_node[ui];
                }
                if (*ci as usize) < children[ui].len() {
                    let child = children[ui][*ci as usize];
                    *ci += 1;
                    dfs.push((child, 0));
                } else {
                    tout[ui] = timer;
                    if let Some(p) = forest_parent[ui] {
                        let pi = p as usize;
                        sub_opaque[pi] |= sub_opaque[ui];
                        sub_escaped[pi] |= sub_escaped[ui];
                    }
                    dfs.pop();
                }
            }
        }

        let family_opaque: Vec<bool> = (0..n).map(|i| anc_opaque[i] || sub_opaque[i]).collect();
        let family_escaped: Vec<bool> = (0..n).map(|i| anc_escaped[i] || sub_escaped[i]).collect();

        let mut raw_definite: DetHashMap<Sym, Vec<(u32, u32)>> = DetHashMap::default();
        let mut raw_intervals: DetHashMap<Sym, Vec<(u32, u32)>> = DetHashMap::default();
        let mut record_member = |cs: InstId, prop: Sym, is_definite: bool| {
            if let Some(&u) = cls_to_idx.get(&cs) {
                let ui = u as usize;
                let span = (tin[ui], tout[ui]);
                if is_definite {
                    raw_definite.entry(prop).or_default().push(span);
                }
                raw_intervals.entry(prop).or_default().push(span);
            }
        };
        for &(cs, prop) in own_non_bridge_inst_members {
            record_member(cs, prop, true);
        }
        for &(cs, prop) in bridges_by_class_prop.keys() {
            record_member(cs, prop, true);
        }
        for k in accessor_lookup.keys() {
            if k.placement == Placement::Instance {
                record_member(
                    k.class_site,
                    k.prop,
                    own_non_bridge_inst_members.contains(&(k.class_site, k.prop)),
                );
            }
        }
        for &(cs, prop) in may_own_non_bridge_inst_members {
            record_member(cs, prop, false);
        }
        let definite_intervals_by_prop: DetHashMap<Sym, Box<[(u32, u32)]>> = raw_definite
            .into_iter()
            .map(|(prop, raw)| (prop, coalesce_intervals(raw)))
            .collect();
        let inclusive_intervals_by_prop: DetHashMap<Sym, Box<[(u32, u32)]>> = raw_intervals
            .into_iter()
            .map(|(prop, raw)| (prop, coalesce_intervals(raw)))
            .collect();

        Self {
            cls_to_idx,
            tin,
            tout,
            family_opaque,
            family_escaped,
            definite_intervals_by_prop,
            inclusive_intervals_by_prop,
            escaped_proto_syms: escaped_proto.syms.clone(),
            escaped_proto_opaque: escaped_proto.opaque,
            all_classes_escaped: escaped_cls.all_escaped,
            global_props: global_own_non_bridge_inst_member_syms.clone(),
            global_opaque: global_opaque_inst_members,
        }
    }

    /// Whether `start_site` or any ancestor (`Ancestors ∪ {self}`) definitely defines `prop`.
    #[must_use]
    pub(super) fn is_method_overridden_on_or_above(&self, start_site: InstId, prop: Sym) -> bool {
        let Some(&u) = self.cls_to_idx.get(&start_site) else {
            return false;
        };
        let tin_u = self.tin[u as usize];
        self.definite_intervals_by_prop
            .get(&prop)
            .is_some_and(|iv| intervals_overlap(iv, tin_u, tin_u.saturating_add(1)))
    }

    /// Whether `start_site`, any ancestor, or any descendant (`Ancestors ∪ Descendants`,
    /// including may-overrides and escaped/opaque mutations) may define `prop`.
    #[must_use]
    pub(super) fn is_method_overridden_in_hierarchy(&self, start_site: InstId, prop: Sym) -> bool {
        if self.global_opaque
            || self.global_props.contains(&prop)
            || (self.all_classes_escaped
                && (self.escaped_proto_opaque || self.escaped_proto_syms.contains(&prop)))
        {
            return true;
        }
        let Some(&u) = self.cls_to_idx.get(&start_site) else {
            return false;
        };
        let ui = u as usize;
        if self.family_opaque[ui]
            || (self.family_escaped[ui] && self.escaped_proto_syms.contains(&prop))
        {
            return true;
        }
        self.inclusive_intervals_by_prop
            .get(&prop)
            .is_some_and(|iv| intervals_overlap(iv, self.tin[ui], self.tout[ui]))
    }

    #[must_use]
    #[inline]
    pub(super) fn family_defines_member(&self, start_site: InstId, prop: Sym) -> bool {
        self.is_method_overridden_in_hierarchy(start_site, prop)
    }
}

fn merge_owner_sites<K: Copy + Eq + std::hash::Hash>(
    map: &mut HashMap<K, Vec<InstId>>,
    saturated: &mut HashSet<K>,
    key: K,
    src_sites: &[InstId],
    src_sat: bool,
) -> bool {
    if src_sites.is_empty() && !src_sat {
        return false;
    }
    let dst = map.entry(key).or_default();
    let mut is_sat = saturated.contains(&key);
    let mut changed = false;
    for &s in src_sites {
        if dst.contains(&s) {
            continue;
        }
        if dst.len() < MAX_VIEW_OWNER_SITES {
            dst.push(s);
            changed = true;
        } else if !is_sat {
            is_sat = true;
            saturated.insert(key);
            changed = true;
        }
    }
    if src_sat && !is_sat {
        saturated.insert(key);
        changed = true;
    }
    changed
}

#[expect(
    clippy::too_many_arguments,
    reason = "indexes ViewPU/ViewV2 `this.<mname>` SDK calls against finalized class member/bridge tables"
)]
pub(super) fn index_view_sdk_member_calls(
    peeled: &PeeledVals,
    module: &Module,
    links: &ModuleLinkTable,
    lex_env: &StaticLexEnvIndex,
    view_class_sites: &HashSet<InstId>,
    view_related_funcs: &HashSet<FuncId>,
    view_inst_func_owners: &HashMap<FuncId, Vec<InstId>>,
    saturated_view_inst_funcs: &HashSet<FuncId>,
    non_view_owned_funcs: &HashSet<FuncId>,
    non_self_return_class_sites: &HashSet<InstId>,
    val_cls: &HashMap<ValueId, Vec<InstId>>,
    saturated_val_cls: &HashSet<ValueId>,
    may_unknown_cls: &HashSet<ValueId>,
    class_super_site: &HashMap<InstId, InstId>,
    escaped_cls: &EscapedClasses,
    escaped_proto: &EscapedProtoMutations,
    own_non_bridge_inst_members: &HashSet<(InstId, Sym)>,
    may_own_non_bridge_inst_members: &HashSet<(InstId, Sym)>,
    global_own_non_bridge_inst_member_syms: &HashSet<Sym>,
    opaque_inst_member_classes: &HashSet<InstId>,
    global_opaque_inst_members: bool,
    bridges_by_class_prop: &HashMap<(InstId, Sym), ReactiveAccessorBridge>,
    accessor_lookup: &AccessorLookup,
) -> IndexedViewSdkCalls {
    let mut out = IndexedViewSdkCalls::default();
    if view_class_sites.is_empty() {
        return out;
    }

    let class_sub_sites = build_class_sub_sites(class_super_site);

    let ViewThisCarriers {
        definite: mut view_this_vals,
        definite_saturated: mut sat_definite_view_this_vals,
        may: mut may_view_this_vals,
        saturated: mut sat_view_this_vals,
        pos_may: mut pos_may_view_this_vals,
        pos_saturated: mut sat_pos_may_view_this_vals,
    } = if view_related_funcs.is_empty() {
        ViewThisCarriers::default()
    } else {
        compute_view_this_vals_with_may(
            peeled,
            module,
            links,
            lex_env,
            view_related_funcs,
            view_inst_func_owners,
            saturated_view_inst_funcs,
            non_view_owned_funcs,
            non_self_return_class_sites,
        )
    };

    // Track freshly constructed `new ChildView(...)` instances (e.g. `const c = new ChildV2();`
    // followed by `c.initParam("k", v)` / `c.finalizeConstruction()` inside parent render closures
    // or `@Builder` helpers) across `Mov` / `ThrowUndefinedIfHole*` / `Phi` cleanly without `< 16`
    // truncation, marking saturated, unknown-constructor, or mixed non-view receivers unsealable.
    let mut funcs_with_new_view: BTreeSet<FuncId> = BTreeSet::new();
    let mut new_view_may: HashMap<ValueId, Vec<InstId>> = HashMap::new();
    let mut new_view_sat: HashSet<ValueId> = HashSet::new();
    let mut new_view_unsealable: HashSet<ValueId> = HashSet::new();
    let mut new_view_seeds: HashSet<ValueId> = HashSet::new();
    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.blocks.is_empty() {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Op::Call {
                    callee,
                    kind: CallKind::New | CallKind::NewSpread,
                    ..
                } = &inst.op
                    && let Some(r) = inst.result
                {
                    let pcal = peeled.mov(*callee);
                    let cal_sat =
                        saturated_val_cls.contains(callee) || saturated_val_cls.contains(&pcal);
                    let cal_unk =
                        may_unknown_cls.contains(callee) || may_unknown_cls.contains(&pcal);
                    let cs_opt = val_cls.get(callee).or_else(|| val_cls.get(&pcal));
                    let has_any_view =
                        cs_opt.is_some_and(|cs| cs.iter().any(|c| view_class_sites.contains(c)));
                    if has_any_view || cal_sat {
                        funcs_with_new_view.insert(fid);
                        new_view_seeds.insert(r);
                        if let Some(cs) = cs_opt {
                            let view_cs: Vec<InstId> = cs
                                .iter()
                                .copied()
                                .filter(|c| view_class_sites.contains(c))
                                .collect();
                            let mixed_non_view = view_cs.len() != cs.len();
                            let has_non_self_ctor = view_cs
                                .iter()
                                .any(|c| non_self_return_class_sites.contains(c));
                            let _ = merge_owner_sites(
                                &mut new_view_may,
                                &mut new_view_sat,
                                r,
                                &view_cs,
                                cal_sat,
                            );
                            if cal_sat || cal_unk || mixed_non_view || has_non_self_ctor {
                                new_view_unsealable.insert(r);
                            }
                        } else {
                            new_view_sat.insert(r);
                            new_view_unsealable.insert(r);
                        }
                    }
                }
            }
        }
    }

    if !funcs_with_new_view.is_empty() {
        let mut nv_carriers: Vec<InstId> = Vec::new();
        let mut nv_derived: HashSet<ValueId> = HashSet::new();
        let mut nv_readers: DetHashMap<ValueId, Vec<u32>> = DetHashMap::default();
        let push_reader = |list: &mut Vec<u32>, ci: u32| {
            if list.last() != Some(&ci) {
                list.push(ci);
            }
        };
        for &fid in &funcs_with_new_view {
            let Some(fd) = module.func(fid) else { continue };
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::Mov { src }
                        | Op::ThrowUndefinedIfHole { value: src, .. }
                        | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                            if let Some(r) = inst.result
                                && let Ok(ci) = u32::try_from(nv_carriers.len())
                            {
                                nv_carriers.push(iid);
                                push_reader(nv_readers.entry(*src).or_default(), ci);
                                if !new_view_seeds.contains(&r) {
                                    nv_derived.insert(r);
                                }
                            }
                        }
                        Op::Phi { entries } if !entries.is_empty() => {
                            if let Some(r) = inst.result
                                && let Ok(ci) = u32::try_from(nv_carriers.len())
                            {
                                nv_carriers.push(iid);
                                for e in entries {
                                    if e.value != r {
                                        push_reader(nv_readers.entry(e.value).or_default(), ci);
                                    }
                                }
                                if !new_view_seeds.contains(&r) {
                                    nv_derived.insert(r);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        let mut nv_wl = Worklist::<u32>::with_domain(nv_carriers.len());
        for idx_u in 0..nv_carriers.len() {
            if let Ok(ci) = u32::try_from(idx_u) {
                nv_wl.push(ci);
            }
        }
        while let Some(ci) = nv_wl.pop() {
            let Some(&iid) = nv_carriers.get(ci as usize) else {
                continue;
            };
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            let Some(r) = inst.result else { continue };
            let mut changed = false;
            match &inst.op {
                Op::Mov { src }
                | Op::ThrowUndefinedIfHole { value: src, .. }
                | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                    let s_sat = new_view_sat.contains(src);
                    let s_unseal = s_sat
                        || new_view_unsealable.contains(src)
                        || (!new_view_seeds.contains(src)
                            && !nv_derived.contains(src)
                            && !peeled.is_nullish(module, *src));
                    if let Some(cs) = new_view_may.get(src).cloned() {
                        changed |=
                            merge_owner_sites(&mut new_view_may, &mut new_view_sat, r, &cs, s_sat);
                    } else if s_sat {
                        changed |= new_view_sat.insert(r);
                    }
                    if s_unseal {
                        changed |= new_view_unsealable.insert(r);
                    }
                }
                Op::Phi { entries } => {
                    let mut acc = Vec::new();
                    let mut acc_sat = false;
                    let mut acc_unseal = false;
                    for e in entries {
                        if e.value == r || peeled.is_nullish(module, e.value) {
                            continue;
                        }
                        if new_view_sat.contains(&e.value) {
                            acc_sat = true;
                            acc_unseal = true;
                        }
                        if new_view_unsealable.contains(&e.value)
                            || (!new_view_seeds.contains(&e.value)
                                && !nv_derived.contains(&e.value))
                        {
                            acc_unseal = true;
                        }
                        if let Some(cs) = new_view_may.get(&e.value) {
                            for &c in cs {
                                if acc.contains(&c) {
                                    continue;
                                }
                                if acc.len() < MAX_VIEW_OWNER_SITES {
                                    acc.push(c);
                                } else {
                                    acc_sat = true;
                                    acc_unseal = true;
                                }
                            }
                        }
                    }
                    if !acc.is_empty() || acc_sat {
                        changed |= merge_owner_sites(
                            &mut new_view_may,
                            &mut new_view_sat,
                            r,
                            &acc,
                            acc_sat,
                        );
                    }
                    if acc_unseal {
                        changed |= new_view_unsealable.insert(r);
                    }
                }
                _ => {}
            }
            if changed && let Some(readers) = nv_readers.get(&r) {
                nv_wl.extend(readers.iter().copied());
            }
        }

        let mut sorted_new_view_keys: Vec<ValueId> = new_view_may
            .keys()
            .copied()
            .chain(new_view_sat.iter().copied())
            .collect();
        sorted_new_view_keys.sort_unstable_by_key(|v| v.raw());
        sorted_new_view_keys.dedup();
        for v in sorted_new_view_keys {
            let cs = new_view_may.get(&v).map_or(&[][..], Vec::as_slice);
            let is_sat = new_view_sat.contains(&v);
            let is_unseal = is_sat || new_view_unsealable.contains(&v);
            if !cs.is_empty() || is_sat {
                let _ = merge_owner_sites(
                    &mut may_view_this_vals,
                    &mut sat_view_this_vals,
                    v,
                    cs,
                    is_sat,
                );
                let _ = merge_owner_sites(
                    &mut pos_may_view_this_vals,
                    &mut sat_pos_may_view_this_vals,
                    v,
                    cs,
                    is_sat,
                );
                if is_unseal {
                    view_this_vals.remove(&v);
                    sat_definite_view_this_vals.remove(&v);
                } else {
                    let mut sat = false;
                    let dst = view_this_vals.entry(v).or_default();
                    for &c in cs {
                        if dst.contains(&c) {
                            continue;
                        }
                        if dst.len() < MAX_VIEW_OWNER_SITES {
                            dst.push(c);
                        } else {
                            sat = true;
                        }
                    }
                    if sat {
                        sat_view_this_vals.insert(v);
                        sat_definite_view_this_vals.insert(v);
                        view_this_vals.remove(&v);
                    }
                }
            }
        }
        for &v in &new_view_unsealable {
            view_this_vals.remove(&v);
            sat_definite_view_this_vals.remove(&v);
        }
    }

    let mut eff_may_own_inst_members: HashSet<(InstId, Sym)> =
        may_own_non_bridge_inst_members.clone();
    let mut eff_global_overridden_props: HashSet<Sym> =
        global_own_non_bridge_inst_member_syms.clone();
    let mut eff_opaque_inst_classes: HashSet<InstId> = opaque_inst_member_classes.clone();
    let mut eff_global_opaque = global_opaque_inst_members;
    let is_modeled_view_sdk_name = |mname: &str| -> bool {
        matches!(
            mname,
            "declareWatch"
                | "observeComponentCreation"
                | "observeComponentCreation2"
                | "observeRecycleComponentCreation"
                | "ifElseBranchUpdateFunction"
                | "forEachUpdateFunction"
                | "initParam"
                | "updateParam"
        ) || is_view_bookkeeping_method_name(mname)
    };
    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.blocks.is_empty() {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        if !view_related_funcs.contains(&fid) && !funcs_with_new_view.contains(&fid) {
            continue;
        }
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::StoreProp {
                        object,
                        name,
                        value,
                    }
                    | Op::StoreOwnPropName {
                        object,
                        name,
                        value,
                        ..
                    }
                    | Op::DefineMethod {
                        object,
                        name,
                        func: value,
                        ..
                    } => {
                        if !definitely_not_callable(module, peeled.mov(*value))
                            && module
                                .sym
                                .resolve(*name)
                                .is_some_and(is_modeled_view_sdk_name)
                        {
                            let po = peeled.mov(*object);
                            if let Some(owners) = may_view_this_vals
                                .get(object)
                                .or_else(|| may_view_this_vals.get(&po))
                                .or_else(|| view_this_vals.get(object))
                                .or_else(|| view_this_vals.get(&po))
                            {
                                for &cs in owners {
                                    eff_may_own_inst_members.insert((cs, *name));
                                }
                            }
                            if sat_view_this_vals.contains(object)
                                || sat_view_this_vals.contains(&po)
                            {
                                eff_global_overridden_props.insert(*name);
                            }
                        }
                    }
                    Op::StorePropDyn { object, key, value }
                    | Op::StoreOwnPropDyn {
                        object, key, value, ..
                    } if !definitely_not_callable(module, peeled.mov(*value)) => {
                        let po = peeled.mov(*object);
                        let pkey = peeled.mov(*key);
                        let is_sat_recv =
                            sat_view_this_vals.contains(object) || sat_view_this_vals.contains(&po);
                        if let Some(owners) = may_view_this_vals
                            .get(object)
                            .or_else(|| may_view_this_vals.get(&po))
                            .or_else(|| view_this_vals.get(object))
                            .or_else(|| view_this_vals.get(&po))
                        {
                            if let Some(ksym) = const_string_sym(module, pkey) {
                                if module
                                    .sym
                                    .resolve(ksym)
                                    .is_some_and(is_modeled_view_sdk_name)
                                {
                                    for &cs in owners {
                                        eff_may_own_inst_members.insert((cs, ksym));
                                    }
                                    if is_sat_recv {
                                        eff_global_overridden_props.insert(ksym);
                                    }
                                }
                            } else {
                                for &cs in owners {
                                    eff_opaque_inst_classes.insert(cs);
                                }
                                if is_sat_recv {
                                    eff_global_opaque = true;
                                }
                            }
                        } else if is_sat_recv {
                            if let Some(ksym) = const_string_sym(module, pkey) {
                                if module
                                    .sym
                                    .resolve(ksym)
                                    .is_some_and(is_modeled_view_sdk_name)
                                {
                                    eff_global_overridden_props.insert(ksym);
                                }
                            } else {
                                eff_global_opaque = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let family_idx = ViewFamilyMemberIndex::build(
        class_super_site,
        &class_sub_sites,
        escaped_cls,
        escaped_proto,
        own_non_bridge_inst_members,
        &eff_may_own_inst_members,
        &eff_global_overridden_props,
        &eff_opaque_inst_classes,
        eff_global_opaque,
        bridges_by_class_prop,
        accessor_lookup,
    );
    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.blocks.is_empty() {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        if !view_related_funcs.contains(&fid) && !funcs_with_new_view.contains(&fid) {
            continue;
        }
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                let Op::Call {
                    callee,
                    this,
                    args,
                    kind: CallKind::Direct | CallKind::Dynamic,
                } = &inst.op
                else {
                    continue;
                };
                let pcal = peeled.mov(*callee);
                let Some(ValueDef::Inst(load_iid)) = module.value(pcal).map(|v| v.def) else {
                    continue;
                };
                let Some(Op::LoadProp { object, name }) = module.inst(load_iid).map(|i| &i.op)
                else {
                    continue;
                };
                let recv = peeled.mov(*object);
                if !this.is_none_or(|t| peeled.mov(t) == recv) {
                    continue;
                }
                let Some(mname) = module.sym.resolve(*name) else {
                    continue;
                };

                if is_view_bookkeeping_method_name(mname) {
                    out.view_cand_bookkeeping_calls.insert(iid);
                    if !non_view_owned_funcs.contains(&fid)
                        && let Some(owner_sites) = view_this_vals
                            .get(object)
                            .or_else(|| view_this_vals.get(&recv))
                        && !owner_sites.is_empty()
                        && owner_sites
                            .iter()
                            .all(|&cs| !family_idx.is_method_overridden_in_hierarchy(cs, *name))
                    {
                        out.view_this_bookkeeping_calls.insert(iid);
                        out.view_method_loads.insert(load_iid, recv);
                    }
                    continue;
                }

                if !matches!(
                    mname,
                    "declareWatch"
                        | "observeComponentCreation"
                        | "observeComponentCreation2"
                        | "observeRecycleComponentCreation"
                        | "ifElseBranchUpdateFunction"
                        | "forEachUpdateFunction"
                        | "initParam"
                        | "updateParam"
                ) {
                    continue;
                }

                let exact_owner_sites = view_this_vals
                    .get(object)
                    .or_else(|| view_this_vals.get(&recv));
                let is_sat_definite_this = sat_definite_view_this_vals.contains(object)
                    || sat_definite_view_this_vals.contains(&recv);
                let has_non_view_owner = non_view_owned_funcs.contains(&fid);
                let (any_unoverridden, seal_load) = match exact_owner_sites {
                    Some(owner_sites) if !owner_sites.is_empty() => {
                        let all_clean = !has_non_view_owner
                            && owner_sites.iter().all(|&cs| {
                                !family_idx.is_method_overridden_in_hierarchy(cs, *name)
                            });
                        let any_clean = all_clean
                            || owner_sites
                                .iter()
                                .any(|&cs| !family_idx.is_method_overridden_on_or_above(cs, *name));
                        (any_clean, all_clean)
                    }
                    _ if is_sat_definite_this => (true, false),
                    _ => {
                        let may_owner_sites = pos_may_view_this_vals
                            .get(object)
                            .or_else(|| pos_may_view_this_vals.get(&recv));
                        let is_sat_may_this = sat_pos_may_view_this_vals.contains(object)
                            || sat_pos_may_view_this_vals.contains(&recv);
                        let any_may_clean = is_sat_may_this
                            || may_owner_sites.is_some_and(|sites| {
                                sites.iter().any(|&cs| {
                                    !family_idx.is_method_overridden_on_or_above(cs, *name)
                                })
                            });
                        (any_may_clean, false)
                    }
                };
                if !any_unoverridden {
                    continue;
                }

                match mname {
                    "declareWatch" if args.len() >= 2 => {
                        out.declare_watch_calls
                            .insert(iid, DeclareWatchCall { recv, cb: args[1] });
                        if seal_load {
                            out.view_method_loads.insert(load_iid, recv);
                        } else {
                            out.uncertain_view_sdk_calls.insert(iid);
                        }
                    }
                    "observeComponentCreation" | "observeComponentCreation2"
                        if !args.is_empty() =>
                    {
                        out.view_render_calls.insert(
                            iid,
                            ViewRenderCall::ObserveComponent {
                                cb: args[0],
                                view_class: args.get(1).copied(),
                            },
                        );
                        if seal_load {
                            out.view_method_loads.insert(load_iid, recv);
                        } else {
                            out.uncertain_view_sdk_calls.insert(iid);
                        }
                    }
                    "observeRecycleComponentCreation" if args.len() >= 2 => {
                        out.view_render_calls.insert(
                            iid,
                            ViewRenderCall::ObserveComponent {
                                cb: args[1],
                                view_class: None,
                            },
                        );
                        if seal_load {
                            out.view_method_loads.insert(load_iid, recv);
                        } else {
                            out.uncertain_view_sdk_calls.insert(iid);
                        }
                    }
                    "ifElseBranchUpdateFunction" if args.len() >= 2 => {
                        out.view_render_calls
                            .insert(iid, ViewRenderCall::IfElseBranch { cb: args[1] });
                        if seal_load {
                            out.view_method_loads.insert(load_iid, recv);
                        } else {
                            out.uncertain_view_sdk_calls.insert(iid);
                        }
                    }
                    "forEachUpdateFunction" if args.len() >= 3 => {
                        let gen_end = args.len().min(4);
                        out.view_render_calls.insert(
                            iid,
                            ViewRenderCall::ForEachUpdate {
                                arr: args[1],
                                generators: args[2..gen_end].to_vec().into_boxed_slice(),
                            },
                        );
                        if seal_load {
                            out.view_method_loads.insert(load_iid, recv);
                        } else {
                            out.uncertain_view_sdk_calls.insert(iid);
                        }
                    }
                    "initParam" | "updateParam" if args.len() >= 2 => {
                        out.view_param_sync_calls.insert(
                            iid,
                            ViewParamSyncCall {
                                recv,
                                prop: const_string_sym(module, peeled.mov(args[0])),
                                value: args[1],
                            },
                        );
                        if seal_load {
                            out.view_method_loads.insert(load_iid, recv);
                        } else {
                            out.uncertain_view_sdk_calls.insert(iid);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "propagates definite View `this` carriers while excluding functions with non-View owners"
)]
pub(super) fn compute_view_this_vals(
    peeled: &PeeledVals,
    module: &Module,
    links: &ModuleLinkTable,
    lex_env: &StaticLexEnvIndex,
    view_related_funcs: &HashSet<FuncId>,
    view_inst_func_owners: &HashMap<FuncId, Vec<InstId>>,
    saturated_view_inst_funcs: &HashSet<FuncId>,
    non_view_owned_funcs: &HashSet<FuncId>,
    non_self_return_class_sites: &HashSet<InstId>,
) -> HashMap<ValueId, Vec<InstId>> {
    compute_view_this_vals_with_may(
        peeled,
        module,
        links,
        lex_env,
        view_related_funcs,
        view_inst_func_owners,
        saturated_view_inst_funcs,
        non_view_owned_funcs,
        non_self_return_class_sites,
    )
    .definite
}

#[derive(Default)]
pub(super) struct ViewThisCarriers {
    pub(super) definite: HashMap<ValueId, Vec<InstId>>,
    pub(super) definite_saturated: HashSet<ValueId>,
    pub(super) may: HashMap<ValueId, Vec<InstId>>,
    pub(super) saturated: HashSet<ValueId>,
    pub(super) pos_may: HashMap<ValueId, Vec<InstId>>,
    pub(super) pos_saturated: HashSet<ValueId>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "propagates definite and may-View `this` carriers across Mov/Phi/LexVar with non-View owner poisoning"
)]
pub(super) fn compute_view_this_vals_with_may(
    peeled: &PeeledVals,
    module: &Module,
    links: &ModuleLinkTable,
    lex_env: &StaticLexEnvIndex,
    view_related_funcs: &HashSet<FuncId>,
    view_inst_func_owners: &HashMap<FuncId, Vec<InstId>>,
    saturated_view_inst_funcs: &HashSet<FuncId>,
    non_view_owned_funcs: &HashSet<FuncId>,
    non_self_return_class_sites: &HashSet<InstId>,
) -> ViewThisCarriers {
    let mut may_owners: HashMap<ValueId, Vec<InstId>> = HashMap::new();
    let mut sat_owners: HashSet<ValueId> = HashSet::new();
    let mut base_seeds: HashSet<ValueId> = HashSet::new();
    let mut mixed_non_view_seeds: HashSet<ValueId> = HashSet::new();

    // Propagate enclosing view owner classes down `DefineFunc` / `AllocClosure` / generator
    // children inside `view_related_funcs` so unknown/widened `GetLexVar` frames (`eids == &[]`)
    // still conservatively record `may_view_this_vals` for anti-sealing (`0` recursion).
    let mut enclosing_owners: HashMap<FuncId, Vec<InstId>> = HashMap::new();
    let mut sat_enclosing_owners: HashSet<FuncId> = HashSet::new();
    let mut fn_work: Worklist<u32> = Worklist::with_domain(module.functions.len());
    let mut sorted_owner_roots: Vec<FuncId> = view_inst_func_owners
        .keys()
        .copied()
        .chain(saturated_view_inst_funcs.iter().copied())
        .collect();
    sorted_owner_roots.sort_unstable_by_key(|f| f.raw());
    sorted_owner_roots.dedup();
    for root_f in sorted_owner_roots {
        let root_sat = saturated_view_inst_funcs.contains(&root_f);
        let owners = view_inst_func_owners
            .get(&root_f)
            .map_or(&[][..], Vec::as_slice);
        if merge_owner_sites(
            &mut enclosing_owners,
            &mut sat_enclosing_owners,
            root_f,
            owners,
            root_sat,
        ) {
            fn_work.push(root_f.raw());
        }
    }
    while let Some(raw_f) = fn_work.pop() {
        let vf = FuncId::new(raw_f);
        let Some(vfd) = module.func(vf) else { continue };
        let vf_sat = sat_enclosing_owners.contains(&vf);
        let vf_owners = enclosing_owners.get(&vf).cloned().unwrap_or_default();
        if vf_owners.is_empty() && !vf_sat {
            continue;
        }
        for &b in &vfd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                let inner_fid = match &inst.op {
                    Op::DefineFunc { body, .. } => Some(*body),
                    Op::AllocClosure { func }
                    | Op::CreateGenerator { func }
                    | Op::CreateAsyncGenerator { func } => {
                        peel_callable_func(module, peeled.mov(*func))
                    }
                    _ => None,
                };
                if let Some(cfid) = inner_fid
                    && view_related_funcs.contains(&cfid)
                    && merge_owner_sites(
                        &mut enclosing_owners,
                        &mut sat_enclosing_owners,
                        cfid,
                        &vf_owners,
                        vf_sat,
                    )
                {
                    fn_work.push(cfid.raw());
                }
            }
        }
    }

    for (fi, fd) in module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        let f_sat = saturated_view_inst_funcs.contains(&fid);
        let owners_opt = view_inst_func_owners.get(&fid);
        if owners_opt.is_none() && !f_sat {
            continue;
        }
        let owners = owners_opt.map_or(&[][..], Vec::as_slice);
        let has_non_view_owner = non_view_owned_funcs.contains(&fid);
        let super_may_ret_non_self = has_non_view_owner
            || f_sat
            || owners
                .iter()
                .any(|cs| non_self_return_class_sites.contains(cs));
        if let ParamBinding::Precise {
            this_slot: Some(ts),
            ..
        } = param_binding(module, fid)
            && let Some(&tp) = fd.params.get(ts)
        {
            if has_non_view_owner {
                mixed_non_view_seeds.insert(tp);
            } else {
                base_seeds.insert(tp);
            }
            let _ = merge_owner_sites(&mut may_owners, &mut sat_owners, tp, owners, f_sat);
        }
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Some(res) = inst.result
                    && matches!(
                        inst.op,
                        Op::Call {
                            kind: CallKind::Super
                                | CallKind::SuperSpread
                                | CallKind::SuperForwardAllArgs
                                | CallKind::SuperArrow,
                            ..
                        }
                    )
                {
                    if super_may_ret_non_self {
                        mixed_non_view_seeds.insert(res);
                    } else {
                        base_seeds.insert(res);
                    }
                    let _ = merge_owner_sites(&mut may_owners, &mut sat_owners, res, owners, f_sat);
                }
            }
        }
    }

    let mut non_this_lex: HashSet<(u32, u16)> = HashSet::new();
    let mut unmapped_poisoned_slots: HashSet<(ClassId, u8, u16)> = HashSet::new();
    let mut stored_lex: HashSet<(u32, u16)> = HashSet::new();
    let mut carriers: Vec<(FuncId, ClassId, InstId)> = Vec::new();
    let mut derived_vals: HashSet<ValueId> = HashSet::new();
    let mut val_readers: DetHashMap<ValueId, Vec<u32>> = DetHashMap::default();
    let mut lex_readers: DetHashMap<(u32, u16), Vec<u32>> = DetHashMap::default();
    let mut unmapped_get_readers: DetHashMap<(ClassId, u8, u16), Vec<u32>> = DetHashMap::default();
    let mut all_slot_get_readers: DetHashMap<(ClassId, u8, u16), Vec<u32>> = DetHashMap::default();

    let push_reader = |list: &mut Vec<u32>, ci: u32| {
        if list.last() != Some(&ci) {
            list.push(ci);
        }
    };
    let mut add_val_reader = |v: ValueId, ci: u32| {
        push_reader(val_readers.entry(v).or_default(), ci);
        let pv = peeled.mov(v);
        if pv != v {
            push_reader(val_readers.entry(pv).or_default(), ci);
        }
    };

    let mut may_non_this: HashSet<ValueId> = mixed_non_view_seeds.clone();

    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.blocks.is_empty() {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
        if !view_related_funcs.contains(&fid) {
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    if let Op::PutLexVar {
                        slot, value, kind, ..
                    } = &inst.op
                        && *kind != LexEnvKind::Patch
                        && !peeled.is_nullish(module, *value)
                    {
                        let eids = lex_env.env_ids_at(iid);
                        if eids.is_empty() {
                            unmapped_poisoned_slots.insert((f_cid, lex_kind_tag(*kind), *slot));
                        } else {
                            for &eid in eids {
                                non_this_lex.insert((eid, *slot));
                            }
                        }
                    }
                }
            }
            continue;
        }

        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::Mov { src }
                    | Op::ThrowUndefinedIfHole { value: src, .. }
                    | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                        if let Some(r) = inst.result
                            && let Ok(ci) = u32::try_from(carriers.len())
                        {
                            carriers.push((fid, f_cid, iid));
                            add_val_reader(*src, ci);
                            if !base_seeds.contains(&r) {
                                derived_vals.insert(r);
                            }
                        }
                    }
                    Op::Phi { entries } if !entries.is_empty() => {
                        if let Some(r) = inst.result
                            && let Ok(ci) = u32::try_from(carriers.len())
                        {
                            carriers.push((fid, f_cid, iid));
                            for entry in entries {
                                if entry.value != r {
                                    add_val_reader(entry.value, ci);
                                }
                            }
                            if !base_seeds.contains(&r) {
                                derived_vals.insert(r);
                            }
                        }
                    }
                    Op::PutLexVar {
                        slot, value, kind, ..
                    } if *kind != LexEnvKind::Patch => {
                        if let Ok(ci) = u32::try_from(carriers.len()) {
                            carriers.push((fid, f_cid, iid));
                            add_val_reader(*value, ci);
                        }
                        if !peeled.is_nullish(module, *value) {
                            for &eid in lex_env.env_ids_at(iid) {
                                stored_lex.insert((eid, *slot));
                            }
                        }
                    }
                    Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                        if let Some(r) = inst.result
                            && let Ok(ci) = u32::try_from(carriers.len())
                        {
                            carriers.push((fid, f_cid, iid));
                            let eids = lex_env.env_ids_at(iid);
                            let slot_key = (f_cid, lex_kind_tag(*kind), *slot);
                            if eids.is_empty() {
                                push_reader(unmapped_get_readers.entry(slot_key).or_default(), ci);
                                if !base_seeds.contains(&r) {
                                    may_non_this.insert(r);
                                }
                                if let Some(enc_cs) = enclosing_owners.get(&fid) {
                                    let _ = merge_owner_sites(
                                        &mut may_owners,
                                        &mut sat_owners,
                                        r,
                                        enc_cs,
                                        sat_enclosing_owners.contains(&fid),
                                    );
                                }
                            } else {
                                for &eid in eids {
                                    push_reader(lex_readers.entry((eid, *slot)).or_default(), ci);
                                }
                                push_reader(all_slot_get_readers.entry(slot_key).or_default(), ci);
                            }
                            if !base_seeds.contains(&r) {
                                derived_vals.insert(r);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let val_is_may_non_this = |may_non_this: &HashSet<ValueId>, v: ValueId| -> bool {
        if peeled.is_nullish(module, v) || base_seeds.contains(&v) {
            return false;
        }
        let pv = peeled.mov(v);
        if peeled.is_nullish(module, pv) || base_seeds.contains(&pv) {
            return false;
        }
        if may_non_this.contains(&v) || may_non_this.contains(&pv) {
            return true;
        }
        !derived_vals.contains(&v) && !derived_vals.contains(&pv)
    };

    let mut lex_pos: HashMap<(u32, u16), Vec<InstId>> = HashMap::new();
    let mut sat_lex_pos: HashSet<(u32, u16)> = HashSet::new();
    let mut any_slot_pos: HashMap<(ClassId, u8, u16), Vec<InstId>> = HashMap::new();
    let mut sat_any_slot_pos: HashSet<(ClassId, u8, u16)> = HashSet::new();
    let mut unmapped_slot_pos: HashMap<(ClassId, u8, u16), Vec<InstId>> = HashMap::new();
    let mut sat_unmapped_slot_pos: HashSet<(ClassId, u8, u16)> = HashSet::new();

    let mut worklist = Worklist::<u32>::with_domain(carriers.len());
    for idx_u in 0..carriers.len() {
        if let Ok(ci) = u32::try_from(idx_u) {
            worklist.push(ci);
        }
    }

    let wake_val =
        |v: ValueId, val_readers: &DetHashMap<ValueId, Vec<u32>>, wl: &mut Worklist<u32>| {
            if let Some(readers) = val_readers.get(&v) {
                wl.extend(readers.iter().copied());
            }
        };

    while let Some(ci) = worklist.pop() {
        let Some(&(_fid, f_cid, iid)) = carriers.get(ci as usize) else {
            continue;
        };
        let Some(inst) = module.inst(iid) else {
            continue;
        };
        match &inst.op {
            Op::Mov { src }
            | Op::ThrowUndefinedIfHole { value: src, .. }
            | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                if let Some(r) = inst.result {
                    let mut changed = false;
                    let s_sat = sat_owners.contains(src);
                    if let Some(cs) = may_owners.get(src).cloned() {
                        changed |=
                            merge_owner_sites(&mut may_owners, &mut sat_owners, r, &cs, s_sat);
                    } else if s_sat {
                        changed |=
                            merge_owner_sites(&mut may_owners, &mut sat_owners, r, &[], true);
                    }
                    if !base_seeds.contains(&r) && val_is_may_non_this(&may_non_this, *src) {
                        changed |= may_non_this.insert(r);
                    }
                    if changed {
                        wake_val(r, &val_readers, &mut worklist);
                    }
                }
            }
            Op::Phi { entries } => {
                if let Some(r) = inst.result {
                    let mut changed = false;
                    let mut acc = Vec::new();
                    let mut acc_sat = false;
                    for entry in entries {
                        if entry.value == r {
                            continue;
                        }
                        acc_sat |= sat_owners.contains(&entry.value);
                        if let Some(cs) = may_owners.get(&entry.value) {
                            for &c in cs {
                                if acc.contains(&c) {
                                    continue;
                                }
                                if acc.len() < MAX_VIEW_OWNER_SITES {
                                    acc.push(c);
                                } else {
                                    acc_sat = true;
                                }
                            }
                        }
                        if !base_seeds.contains(&r)
                            && val_is_may_non_this(&may_non_this, entry.value)
                        {
                            changed |= may_non_this.insert(r);
                        }
                    }
                    if !acc.is_empty() || acc_sat {
                        changed |=
                            merge_owner_sites(&mut may_owners, &mut sat_owners, r, &acc, acc_sat);
                    }
                    if changed {
                        wake_val(r, &val_readers, &mut worklist);
                    }
                }
            }
            Op::PutLexVar {
                slot, value, kind, ..
            } if *kind != LexEnvKind::Patch => {
                if peeled.is_nullish(module, *value) {
                    continue;
                }
                let pv = peeled.mov(*value);
                let v_sat = sat_owners.contains(value) || sat_owners.contains(&pv);
                let cs_opt = may_owners
                    .get(value)
                    .or_else(|| may_owners.get(&pv))
                    .cloned();
                let is_non_t = val_is_may_non_this(&may_non_this, *value);
                let eids = lex_env.env_ids_at(iid);
                let slot_key = (f_cid, lex_kind_tag(*kind), *slot);

                if (cs_opt.is_some() || v_sat)
                    && merge_owner_sites(
                        &mut any_slot_pos,
                        &mut sat_any_slot_pos,
                        slot_key,
                        cs_opt.as_deref().unwrap_or(&[]),
                        v_sat,
                    )
                    && let Some(readers) = unmapped_get_readers.get(&slot_key)
                {
                    worklist.extend(readers.iter().copied());
                }

                if eids.is_empty() {
                    let mut u_changed = false;
                    if cs_opt.is_some() || v_sat {
                        u_changed |= merge_owner_sites(
                            &mut unmapped_slot_pos,
                            &mut sat_unmapped_slot_pos,
                            slot_key,
                            cs_opt.as_deref().unwrap_or(&[]),
                            v_sat,
                        );
                    }
                    if is_non_t {
                        u_changed |= unmapped_poisoned_slots.insert(slot_key);
                    }
                    if u_changed {
                        if let Some(readers) = all_slot_get_readers.get(&slot_key) {
                            worklist.extend(readers.iter().copied());
                        }
                        if let Some(readers) = unmapped_get_readers.get(&slot_key) {
                            worklist.extend(readers.iter().copied());
                        }
                    }
                } else {
                    for &eid in eids {
                        let key = (eid, *slot);
                        let mut s_changed = false;
                        if cs_opt.is_some() || v_sat {
                            s_changed |= merge_owner_sites(
                                &mut lex_pos,
                                &mut sat_lex_pos,
                                key,
                                cs_opt.as_deref().unwrap_or(&[]),
                                v_sat,
                            );
                        }
                        if is_non_t {
                            s_changed |= non_this_lex.insert(key);
                        }
                        if s_changed && let Some(readers) = lex_readers.get(&key) {
                            worklist.extend(readers.iter().copied());
                        }
                    }
                }
            }
            Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                if let Some(r) = inst.result {
                    let mut changed = false;
                    let eids = lex_env.env_ids_at(iid);
                    let slot_key = (f_cid, lex_kind_tag(*kind), *slot);
                    if eids.is_empty() {
                        if !base_seeds.contains(&r) {
                            changed |= may_non_this.insert(r);
                        }
                        let a_sat = sat_any_slot_pos.contains(&slot_key);
                        if let Some(cs) = any_slot_pos.get(&slot_key).cloned() {
                            changed |=
                                merge_owner_sites(&mut may_owners, &mut sat_owners, r, &cs, a_sat);
                        } else if a_sat {
                            changed |=
                                merge_owner_sites(&mut may_owners, &mut sat_owners, r, &[], true);
                        }
                    } else {
                        for &eid in eids {
                            let key = (eid, *slot);
                            let l_sat = sat_lex_pos.contains(&key);
                            if let Some(cs) = lex_pos.get(&key).cloned() {
                                changed |= merge_owner_sites(
                                    &mut may_owners,
                                    &mut sat_owners,
                                    r,
                                    &cs,
                                    l_sat,
                                );
                            } else if l_sat {
                                changed |= merge_owner_sites(
                                    &mut may_owners,
                                    &mut sat_owners,
                                    r,
                                    &[],
                                    true,
                                );
                            }
                        }
                        let u_sat = sat_unmapped_slot_pos.contains(&slot_key);
                        if let Some(cs) = unmapped_slot_pos.get(&slot_key).cloned() {
                            changed |=
                                merge_owner_sites(&mut may_owners, &mut sat_owners, r, &cs, u_sat);
                        } else if u_sat {
                            changed |=
                                merge_owner_sites(&mut may_owners, &mut sat_owners, r, &[], true);
                        }
                        if !base_seeds.contains(&r)
                            && (unmapped_poisoned_slots.contains(&slot_key)
                                || eids.iter().any(|&eid| {
                                    non_this_lex.contains(&(eid, *slot))
                                        || !stored_lex.contains(&(eid, *slot))
                                }))
                        {
                            changed |= may_non_this.insert(r);
                        }
                    }
                    if changed {
                        wake_val(r, &val_readers, &mut worklist);
                    }
                }
            }
            _ => {}
        }
    }

    let mut definite_view_this: HashMap<ValueId, Vec<InstId>> = HashMap::new();
    for (&v, cs) in &may_owners {
        if !cs.is_empty() && !may_non_this.contains(&v) && !sat_owners.contains(&v) {
            definite_view_this.insert(v, cs.clone());
        }
    }
    let mut definite_saturated: HashSet<ValueId> = HashSet::new();
    for &v in &sat_owners {
        if !may_non_this.contains(&v) {
            definite_saturated.insert(v);
        }
    }

    // Post-fixed-point positive `may_view_this` pass excluding lexical slots poisoned by
    // conflicting pure-non-`this` `PutLexVar` stores (while keeping `may_owners` conservative
    // for negative anti-sealing).
    let mut conflict_lex: HashSet<(u32, u16)> = non_this_lex.clone();
    conflict_lex.retain(|k| !lex_pos.contains_key(k) && !sat_lex_pos.contains(k));
    let mut conflict_unmapped: HashSet<(ClassId, u8, u16)> = unmapped_poisoned_slots.clone();
    conflict_unmapped
        .retain(|k| !unmapped_slot_pos.contains_key(k) && !sat_unmapped_slot_pos.contains(k));
    for &(_fid, f_cid, iid) in &carriers {
        if let Some(Op::PutLexVar {
            slot, value, kind, ..
        }) = module.inst(iid).map(|i| &i.op)
            && *kind != LexEnvKind::Patch
            && !peeled.is_nullish(module, *value)
        {
            let pv = peeled.mov(*value);
            let has_any_this = may_owners.get(value).is_some_and(|cs| !cs.is_empty())
                || may_owners.get(&pv).is_some_and(|cs| !cs.is_empty())
                || sat_owners.contains(value)
                || sat_owners.contains(&pv);
            if !has_any_this && val_is_may_non_this(&may_non_this, *value) {
                let eids = lex_env.env_ids_at(iid);
                if eids.is_empty() {
                    conflict_unmapped.insert((f_cid, lex_kind_tag(*kind), *slot));
                } else {
                    for &eid in eids {
                        conflict_lex.insert((eid, *slot));
                    }
                }
            }
        }
    }

    let (pos_may, pos_saturated) = if conflict_lex.is_empty() && conflict_unmapped.is_empty() {
        (may_owners.clone(), sat_owners.clone())
    } else {
        let mut p_may: HashMap<ValueId, Vec<InstId>> = HashMap::new();
        let mut p_sat: HashSet<ValueId> = HashSet::new();
        for &v in base_seeds.iter().chain(mixed_non_view_seeds.iter()) {
            let cs = may_owners.get(&v).map_or(&[][..], Vec::as_slice);
            let s = sat_owners.contains(&v);
            let _ = merge_owner_sites(&mut p_may, &mut p_sat, v, cs, s);
        }
        let mut p_lex: HashMap<(u32, u16), Vec<InstId>> = HashMap::new();
        let mut p_sat_lex: HashSet<(u32, u16)> = HashSet::new();
        let mut p_any_slot: HashMap<(ClassId, u8, u16), Vec<InstId>> = HashMap::new();
        let mut p_sat_any_slot: HashSet<(ClassId, u8, u16)> = HashSet::new();
        let mut p_unmap: HashMap<(ClassId, u8, u16), Vec<InstId>> = HashMap::new();
        let mut p_sat_unmap: HashSet<(ClassId, u8, u16)> = HashSet::new();
        for idx_u in 0..carriers.len() {
            if let Ok(ci) = u32::try_from(idx_u) {
                worklist.push(ci);
            }
        }
        while let Some(ci) = worklist.pop() {
            let Some(&(fid, f_cid, iid)) = carriers.get(ci as usize) else {
                continue;
            };
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::Mov { src }
                | Op::ThrowUndefinedIfHole { value: src, .. }
                | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                    if let Some(r) = inst.result {
                        let s_sat = p_sat.contains(src);
                        let changed = if let Some(cs) = p_may.get(src).cloned() {
                            merge_owner_sites(&mut p_may, &mut p_sat, r, &cs, s_sat)
                        } else if s_sat {
                            merge_owner_sites(&mut p_may, &mut p_sat, r, &[], true)
                        } else {
                            false
                        };
                        if changed {
                            wake_val(r, &val_readers, &mut worklist);
                        }
                    }
                }
                Op::Phi { entries } => {
                    if let Some(r) = inst.result {
                        let mut acc = Vec::new();
                        let mut acc_sat = false;
                        for entry in entries {
                            if entry.value == r {
                                continue;
                            }
                            acc_sat |= p_sat.contains(&entry.value);
                            if let Some(cs) = p_may.get(&entry.value) {
                                for &c in cs {
                                    if acc.contains(&c) {
                                        continue;
                                    }
                                    if acc.len() < MAX_VIEW_OWNER_SITES {
                                        acc.push(c);
                                    } else {
                                        acc_sat = true;
                                    }
                                }
                            }
                        }
                        if (!acc.is_empty() || acc_sat)
                            && merge_owner_sites(&mut p_may, &mut p_sat, r, &acc, acc_sat)
                        {
                            wake_val(r, &val_readers, &mut worklist);
                        }
                    }
                }
                Op::PutLexVar {
                    slot, value, kind, ..
                } if *kind != LexEnvKind::Patch && !peeled.is_nullish(module, *value) => {
                    let pv = peeled.mov(*value);
                    let v_sat = p_sat.contains(value) || p_sat.contains(&pv);
                    let cs_opt = p_may.get(value).or_else(|| p_may.get(&pv)).cloned();
                    if cs_opt.is_none() && !v_sat {
                        continue;
                    }
                    let slot_key = (f_cid, lex_kind_tag(*kind), *slot);
                    if !conflict_unmapped.contains(&slot_key)
                        && merge_owner_sites(
                            &mut p_any_slot,
                            &mut p_sat_any_slot,
                            slot_key,
                            cs_opt.as_deref().unwrap_or(&[]),
                            v_sat,
                        )
                        && let Some(readers) = unmapped_get_readers.get(&slot_key)
                    {
                        worklist.extend(readers.iter().copied());
                    }
                    let eids = lex_env.env_ids_at(iid);
                    if eids.is_empty() {
                        if !conflict_unmapped.contains(&slot_key)
                            && merge_owner_sites(
                                &mut p_unmap,
                                &mut p_sat_unmap,
                                slot_key,
                                cs_opt.as_deref().unwrap_or(&[]),
                                v_sat,
                            )
                        {
                            if let Some(readers) = all_slot_get_readers.get(&slot_key) {
                                worklist.extend(readers.iter().copied());
                            }
                            if let Some(readers) = unmapped_get_readers.get(&slot_key) {
                                worklist.extend(readers.iter().copied());
                            }
                        }
                    } else {
                        for &eid in eids {
                            let key = (eid, *slot);
                            if !conflict_lex.contains(&key)
                                && merge_owner_sites(
                                    &mut p_lex,
                                    &mut p_sat_lex,
                                    key,
                                    cs_opt.as_deref().unwrap_or(&[]),
                                    v_sat,
                                )
                                && let Some(readers) = lex_readers.get(&key)
                            {
                                worklist.extend(readers.iter().copied());
                            }
                        }
                    }
                }
                Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                    if let Some(r) = inst.result {
                        let slot_key = (f_cid, lex_kind_tag(*kind), *slot);
                        if conflict_unmapped.contains(&slot_key) {
                            continue;
                        }
                        let mut changed = false;
                        let eids = lex_env.env_ids_at(iid);
                        if eids.is_empty() {
                            if let Some(enc_cs) = enclosing_owners.get(&fid) {
                                changed |= merge_owner_sites(
                                    &mut p_may,
                                    &mut p_sat,
                                    r,
                                    enc_cs,
                                    sat_enclosing_owners.contains(&fid),
                                );
                            }
                            let a_sat = p_sat_any_slot.contains(&slot_key);
                            if let Some(cs) = p_any_slot.get(&slot_key).cloned() {
                                changed |= merge_owner_sites(&mut p_may, &mut p_sat, r, &cs, a_sat);
                            } else if a_sat {
                                changed |= merge_owner_sites(&mut p_may, &mut p_sat, r, &[], true);
                            }
                        } else {
                            for &eid in eids {
                                let key = (eid, *slot);
                                if conflict_lex.contains(&key) {
                                    continue;
                                }
                                let l_sat = p_sat_lex.contains(&key);
                                if let Some(cs) = p_lex.get(&key).cloned() {
                                    changed |=
                                        merge_owner_sites(&mut p_may, &mut p_sat, r, &cs, l_sat);
                                } else if l_sat {
                                    changed |=
                                        merge_owner_sites(&mut p_may, &mut p_sat, r, &[], true);
                                }
                            }
                            let u_sat = p_sat_unmap.contains(&slot_key);
                            if let Some(cs) = p_unmap.get(&slot_key).cloned() {
                                changed |= merge_owner_sites(&mut p_may, &mut p_sat, r, &cs, u_sat);
                            } else if u_sat {
                                changed |= merge_owner_sites(&mut p_may, &mut p_sat, r, &[], true);
                            }
                        }
                        if changed {
                            wake_val(r, &val_readers, &mut worklist);
                        }
                    }
                }
                _ => {}
            }
        }
        (p_may, p_sat)
    };

    ViewThisCarriers {
        definite: definite_view_this,
        definite_saturated,
        may: may_owners,
        saturated: sat_owners,
        pos_may,
        pos_saturated,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "checks storage factory receiver against global/import shadowing and enclosing ViewPU context"
)]
pub(super) fn classify_confirmed_storage_recv(
    peeled: &PeeledVals,
    module: &Module,
    links: &ModuleLinkTable,
    global_written_syms: &HashSet<Sym>,
    explicit_global_written_syms: &HashSet<Sym>,
    view_related_funcs: &HashSet<FuncId>,
    channels: super::OhosChannelDomains,
    in_func: FuncId,
    object: ValueId,
    this: Option<ValueId>,
    method_name: &str,
) -> Option<ChannelDomain> {
    let pobj = peeled.mov(object);
    if this.is_some_and(|t| peeled.mov(t) != pobj) {
        return None;
    }
    match resolve_clean_sdk_ident_peeled(
        peeled,
        module,
        links,
        global_written_syms,
        explicit_global_written_syms,
        in_func,
        pobj,
    )
    .as_deref()
    {
        Some("AppStorage") => return Some(channels.app_storage),
        Some("LocalStorage") => return Some(channels.local_storage),
        _ => {}
    }
    if let Some(ValueDef::Inst(oiid)) = module.value(pobj).map(|v| v.def)
        && let Some(Op::Call {
            callee,
            kind: CallKind::New,
            ..
        }) = module.inst(oiid).map(|i| &i.op)
        && resolve_clean_sdk_ident_peeled(
            peeled,
            module,
            links,
            global_written_syms,
            explicit_global_written_syms,
            in_func,
            *callee,
        )
        .is_some_and(|s| s == "LocalStorage")
    {
        return Some(channels.local_storage);
    }
    if !view_related_funcs.contains(&in_func) {
        return None;
    }
    let ch = if method_name.starts_with("createStorage") {
        channels.app_storage
    } else if method_name.starts_with("createLocalStorage") {
        channels.local_storage
    } else {
        return None;
    };
    if let ParamBinding::Precise {
        this_slot: Some(ts),
        ..
    } = param_binding(module, in_func)
        && module
            .func(in_func)
            .and_then(|fd| fd.params.get(ts).copied())
            == Some(pobj)
    {
        return Some(ch);
    }
    matches!(
        module.value(pobj).and_then(|v| match v.def {
            ValueDef::Inst(si) => module.inst(si).map(|i| &i.op),
            _ => None,
        }),
        Some(Op::Call {
            kind: CallKind::Super | CallKind::SuperForwardAllArgs | CallKind::SuperSpread,
            ..
        })
    )
    .then_some(ch)
}

pub(super) fn classify_wrapper_ctor_name(name: &str) -> Option<ReactiveWrapperKind> {
    use crate::generated::arkui_tables::{ArkUiV1WrapperKind, classify_arkui_v1_wrapper};
    match classify_arkui_v1_wrapper(name)? {
        ArkUiV1WrapperKind::State | ArkUiV1WrapperKind::Abstract => {
            Some(ReactiveWrapperKind::ObservedLocal)
        }
        ArkUiV1WrapperKind::Prop => Some(ReactiveWrapperKind::SynchedOneWay),
        ArkUiV1WrapperKind::Link => Some(ReactiveWrapperKind::SynchedTwoWay),
        ArkUiV1WrapperKind::ObjectLink => Some(ReactiveWrapperKind::SynchedObjectLink),
    }
}

pub(super) fn is_global_obj_val(module: &Module, v: ValueId) -> bool {
    let pv = peel_movs_and_hole_checks(module, v);
    let Some(ValueDef::Inst(iid)) = module.value(pv).map(|val| val.def) else {
        return false;
    };
    match module.inst(iid).map(|i| &i.op) {
        Some(Op::LoadGlobalObject) => true,
        Some(Op::TryGetGlobal { name, .. }) => matches!(
            module.sym.resolve(*name),
            Some("globalThis" | "global" | "window" | "self")
        ),
        _ => false,
    }
}

pub(super) fn resolve_clean_sdk_ident_peeled(
    peeled: &PeeledVals,
    module: &Module,
    links: &ModuleLinkTable,
    global_written_syms: &HashSet<Sym>,
    explicit_global_written_syms: &HashSet<Sym>,
    in_func: FuncId,
    val: ValueId,
) -> Option<String> {
    resolve_clean_sdk_ident_core(
        Some(peeled),
        module,
        links,
        global_written_syms,
        explicit_global_written_syms,
        in_func,
        val,
    )
}

/// Resolve an unshadowed global or external SDK module import leaf identifier
/// (e.g. `"ViewPU"`, `"ObservedPropertyObjectPU"`, `"ObservedObject"`, `"Observed"`).
pub(super) fn resolve_clean_sdk_ident(
    module: &Module,
    links: &ModuleLinkTable,
    global_written_syms: &HashSet<Sym>,
    explicit_global_written_syms: &HashSet<Sym>,
    in_func: FuncId,
    val: ValueId,
) -> Option<String> {
    resolve_clean_sdk_ident_core(
        None,
        module,
        links,
        global_written_syms,
        explicit_global_written_syms,
        in_func,
        val,
    )
}

fn resolve_clean_sdk_ident_core(
    peeled: Option<&PeeledVals>,
    module: &Module,
    links: &ModuleLinkTable,
    global_written_syms: &HashSet<Sym>,
    explicit_global_written_syms: &HashSet<Sym>,
    in_func: FuncId,
    val: ValueId,
) -> Option<String> {
    let pv = peeled.map_or_else(|| peel_movs_and_hole_checks(module, val), |p| p.get(val));
    let ValueDef::Inst(iid) = module.value(pv)?.def else {
        return None;
    };
    let f_cid = links.func_class(in_func).unwrap_or_else(|| {
        module
            .func(in_func)
            .map_or(ClassId::new(0), |fd| fd.class_id)
    });
    let check_global = |name: Sym| -> Option<String> {
        let s = module.sym.resolve(name)?;
        let shadowed = if is_arkui_core_global_ident(s) {
            explicit_global_written_syms.contains(&name)
        } else {
            global_written_syms.contains(&name)
        };
        (!shadowed).then(|| s.to_owned())
    };
    match &module.inst(iid)?.op {
        Op::TryGetGlobal { name, .. } => check_global(*name),
        Op::LoadProp { object, name } => {
            let po_mov = peeled.map_or(*object, |p| p.mov(*object));
            if is_global_obj_val(module, po_mov) {
                return check_global(*name);
            }
            let po = peeled.map_or_else(
                || peel_movs_and_hole_checks(module, *object),
                |p| p.get(*object),
            );
            let ValueDef::Inst(oiid) = module.value(po)?.def else {
                return None;
            };
            match &module.inst(oiid)?.op {
                Op::LoadModuleVar { index, kind } if !kind.is_local() => {
                    let t = links.external_load(f_cid, *index)?;
                    if !t.slots.is_empty() || !t.namespace_classes.is_empty() {
                        return None;
                    }
                    let prop_s = module.sym.resolve(*name)?;
                    if prop_s != "default" {
                        return Some(prop_s.to_owned());
                    }
                    for &(spec, _) in &t.external_imports {
                        if let Some(spec_s) = module.sym.resolve(spec)
                            && let Some(tail) = spec_s.rsplit(['.', ':', '/']).next()
                            && !tail.is_empty()
                        {
                            return Some(tail.to_owned());
                        }
                    }
                    None
                }
                Op::GetModuleNamespace { index } => {
                    if links.namespace_target(f_cid, *index).is_some() {
                        return None;
                    }
                    let prop_s = module.sym.resolve(*name)?;
                    if prop_s != "default" {
                        return Some(prop_s.to_owned());
                    }
                    let spec_s = module
                        .class_es_module(f_cid)
                        .and_then(|em| em.module_requests.get(*index as usize))
                        .and_then(|mr| module.sym.resolve(mr.specifier))?;
                    let tail = spec_s.rsplit(['.', ':', '/']).next()?;
                    (!tail.is_empty()).then(|| tail.to_owned())
                }
                _ => None,
            }
        }
        Op::LoadModuleVar { index, kind } if !kind.is_local() => {
            let t = links.external_load(f_cid, *index)?;
            if !t.slots.is_empty() || !t.namespace_classes.is_empty() {
                return None;
            }
            for &(spec, imp) in &t.external_imports {
                let imp_s = module.sym.resolve(imp).unwrap_or("");
                if !imp_s.is_empty() && imp_s != "default" {
                    return Some(imp_s.to_owned());
                }
                if let Some(spec_s) = module.sym.resolve(spec)
                    && let Some(tail) = spec_s.rsplit(['.', ':', '/']).next()
                    && !tail.is_empty()
                {
                    return Some(tail.to_owned());
                }
            }
            None
        }
        _ => None,
    }
}

pub(super) fn is_view_prototype_val(
    peeled: &PeeledVals,
    module: &Module,
    links: &ModuleLinkTable,
    global_written_syms: &HashSet<Sym>,
    explicit_global_written_syms: &HashSet<Sym>,
    in_func: FuncId,
    val: ValueId,
) -> bool {
    let pv = peeled.mov(val);
    let Some(ValueDef::Inst(iid)) = module.value(pv).map(|v| v.def) else {
        return false;
    };
    let Some(Op::LoadProp { object, name }) = module.inst(iid).map(|i| &i.op) else {
        return false;
    };
    module.sym.resolve(*name) == Some("prototype")
        && resolve_clean_sdk_ident_peeled(
            peeled,
            module,
            links,
            global_written_syms,
            explicit_global_written_syms,
            in_func,
            *object,
        )
        .is_some_and(|s| crate::generated::arkui_tables::classify_arkui_view_base(&s).is_some())
}
