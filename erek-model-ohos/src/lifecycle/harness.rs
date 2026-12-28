//! Steady-state `while (*)` OpenHarmony lifecycle harness planning and synthesis.

use erek_analysis::lifecycle::{
    ContextPropSpec, EntryPlan, LifecycleArgSpec, LifecycleComponentSpec, LifecycleHarness,
    LifecycleHarnessConfig, LifecycleHookCall, SharedPreambleInit,
};
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::function::FunctionData;
use erek_ir::module::{Dialect, Modifiers};
use erek_ir::op::StaticScalarTy;
use erek_ir::ty::{StaticTy, Ty};
use erek_ir::{FuncId, Module};

use crate::ohmurl::OhmUrl;

use super::{
    LifecycleScanProvider, OhosComponentKind, OhosSymbols, discover_components_with_provider,
    func_calls_observe,
};

/// Creation-phase callbacks on `UIAbility` / `Ability` / `AbilityStage`
/// instances, paired with `(first_is_want, arity)`.
const ABILITY_CREATE: &[(&str, bool, usize)] = &[
    ("onCreate", true, 2),
    ("onAcceptWant", true, 1),
    ("onWindowStageCreate", false, 1),
    ("onWindowStageRestore", false, 1),
];

/// Steady-state re-entrant callbacks dispatched inside `while (*)` on
/// `UIAbility` / `Ability` / `AbilityStage` instances (`#94`).
const ABILITY_STEADY: &[(&str, bool, usize)] = &[
    ("onForeground", false, 0),
    ("onNewWant", true, 2),
    ("onShare", true, 1),
    ("onContinue", true, 1),
    ("onSaveState", true, 2),
    ("onBackground", false, 0),
];

/// Teardown-phase callbacks on `UIAbility` / `Ability` / `AbilityStage`.
const ABILITY_TEARDOWN: &[(&str, bool, usize)] =
    &[("onWindowStageDestroy", false, 0), ("onDestroy", false, 0)];

/// Creation-phase callbacks on `*ExtensionAbility` instances.
const EXTENSION_CREATE: &[(&str, bool, usize)] = &[("onCreate", true, 1)];

/// Steady-state re-entrant callbacks dispatched inside `while (*)` on
/// `*ExtensionAbility` instances (`#94`).
const EXTENSION_STEADY: &[(&str, bool, usize)] = &[
    ("onRequest", true, 2),
    ("onConnect", true, 1),
    ("onAddForm", true, 1),
    ("onCastToNormalForm", false, 1),
    ("onUpdateForm", false, 1),
    ("onFormEvent", false, 2),
    ("onWorkStart", true, 1),
    ("onWorkStop", true, 1),
    ("onReceive", true, 1),
    ("onSessionCreate", true, 2),
    ("onBackup", false, 0),
    ("onRestore", false, 1),
    ("onDisconnect", true, 1),
];

/// Teardown-phase callbacks on `*ExtensionAbility` instances.
const EXTENSION_TEARDOWN: &[(&str, bool, usize)] = &[("onDestroy", false, 0)];

/// Creation-phase hooks on ArkUI `ViewPU` / `View` / static struct instances.
///
/// In ArkTS 1.2 (`ets2panda`), decorated field initializers on `@Entry` /
/// `@Component` / `@ComponentV2` structs are lowered into `__initializeStruct`
/// rather than `<ctor>`, so `__initializeStruct` must execute before
/// `aboutToAppear` and steady-state `_build` / `build`.
const ARKUI_CREATE: &[&str] = &["__initializeStruct", "aboutToAppear"];

/// Steady-state render/page hooks dispatched inside `while (*)` on ArkUI
/// `ViewPU` / `View` / `ViewV2` instances (`#94`).
const ARKUI_STEADY: &[&str] = &[
    "onPageShow",
    "initialRender",
    "initialRenderView",
    "build",
    "_build",
    "onDidBuild",
    "rerender",
    "updateStateVars",
    "aboutToReuse",
    "resetStateVarsOnReuse",
    "onWillApplyTheme",
    "onBackPress",
    "onPageHide",
];

/// Teardown-phase hooks on ArkUI `ViewPU` / `View` instances.
const ARKUI_TEARDOWN: &[&str] = &["aboutToDisappear"];

fn build_hook_arg_specs(arity: usize, first_is_want: bool) -> Vec<LifecycleArgSpec> {
    (0..arity)
        .map(|i| {
            if i == 0 && first_is_want {
                LifecycleArgSpec::SharedPreamble(0)
            } else {
                LifecycleArgSpec::SharedPreamble(1)
            }
        })
        .collect()
}

fn static_explicit_arity_of_func(fd: &FunctionData) -> usize {
    let implicit = usize::from(!fd.modifiers.contains(Modifiers::STATIC));
    if !fd.params.is_empty() {
        fd.params.len().saturating_sub(implicit)
    } else if let Some(sig) = &fd.sig {
        sig.param_tys.len().saturating_sub(implicit)
    } else {
        0
    }
}

fn static_formal_ty<'m>(
    module: &'m Module,
    fd: &'m FunctionData,
    explicit_arity: usize,
    explicit_idx: usize,
) -> Option<&'m Ty> {
    let implicit = usize::from(!fd.modifiers.contains(Modifiers::STATIC));
    let param_ty = fd
        .params
        .get(implicit + explicit_idx)
        .and_then(|&vid| module.value(vid))
        .map(|v| &v.ty);
    if let Some(ty) = param_ty
        && !matches!(ty, Ty::Any)
    {
        return Some(ty);
    }
    if let Some(sig) = &fd.sig {
        if !fd.params.is_empty() && sig.param_tys.len() == fd.params.len() {
            if let Some(ty) = sig.param_tys.get(implicit + explicit_idx) {
                return Some(ty);
            }
        } else if sig.param_tys.len() == explicit_arity {
            if let Some(ty) = sig.param_tys.get(explicit_idx) {
                return Some(ty);
            }
        } else if let Some(ty) = sig.param_tys.get(implicit + explicit_idx) {
            return Some(ty);
        }
    }
    param_ty
}

fn dummy_arg_spec_for_static_formal(
    module: &Module,
    fd: &FunctionData,
    explicit_arity: usize,
    explicit_idx: usize,
    fallback_obj: LifecycleArgSpec,
) -> LifecycleArgSpec {
    match static_formal_ty(module, fd, explicit_arity, explicit_idx) {
        Some(Ty::Static(st))
            if StaticScalarTy::from_static_ty(*st).is_some() || matches!(st, StaticTy::Void) =>
        {
            LifecycleArgSpec::Undefined
        }
        _ => fallback_obj,
    }
}

fn build_hook_args_for_func(
    module: &Module,
    mfid: FuncId,
    default_arity: usize,
    first_is_want: bool,
    has_ability_preamble: bool,
) -> Vec<LifecycleArgSpec> {
    let mut specs = build_hook_arg_specs(default_arity, first_is_want);
    if let Some(mfd) = module.func(mfid)
        && mfd.dialect == Dialect::StaticArkTS
    {
        let exact_arity = static_explicit_arity_of_func(mfd);
        specs.truncate(exact_arity);
        let fallback_obj = if has_ability_preamble {
            LifecycleArgSpec::SharedPreamble(1)
        } else {
            LifecycleArgSpec::FreshEmptyObject
        };
        while specs.len() < exact_arity {
            let explicit_idx = specs.len();
            specs.push(dummy_arg_spec_for_static_formal(
                module,
                mfd,
                exact_arity,
                explicit_idx,
                fallback_obj,
            ));
        }
    }
    specs
}

fn build_ctor_args_for_component(
    module: &Module,
    ctor: FuncId,
    dynamic_default: Vec<LifecycleArgSpec>,
) -> Vec<LifecycleArgSpec> {
    if let Some(cfd) = module.func(ctor)
        && cfd.dialect == Dialect::StaticArkTS
    {
        let ctor_explicit = static_explicit_arity_of_func(cfd);
        return (0..ctor_explicit)
            .map(|idx| {
                dummy_arg_spec_for_static_formal(
                    module,
                    cfd,
                    ctor_explicit,
                    idx,
                    LifecycleArgSpec::FreshEmptyObject,
                )
            })
            .collect();
    }
    dynamic_default
}

fn collect_monitor_names_by_ctor(
    module: &Module,
    scan: &crate::reactive::arkui_v2::ArkUiV2Scan,
) -> std::collections::BTreeMap<FuncId, std::collections::BTreeSet<String>> {
    let mut by_ctor: std::collections::BTreeMap<FuncId, std::collections::BTreeSet<String>> =
        std::collections::BTreeMap::new();
    for (&cls_site, specs) in &scan.monitor_methods_by_class {
        let Some(erek_ir::Op::DefineClass(cls) | erek_ir::Op::DefineSendableClass(cls)) =
            module.inst(cls_site).map(|i| &i.op)
        else {
            continue;
        };
        let resolved = scan.resolved_monitor_funcs(module, cls_site);
        let dst = by_ctor.entry(cls.ctor).or_default();
        for spec in specs {
            let Some(mname) = module.sym.resolve(spec.method_sym) else {
                continue;
            };
            let watches_context_prop = spec.watched_paths.iter().any(|path| {
                path.first().is_some_and(|&seg0| {
                    scan.v2_context_props.iter().any(|cp| {
                        cp.cls_site == cls_site
                            && crate::reactive::arkui_v2::monitor_seg_matches(
                                module,
                                cp.prop_sym,
                                seg0,
                            )
                    })
                })
            });
            let all_lowered = !resolved.is_empty()
                && resolved
                    .iter()
                    .filter(|&&(msym, _)| msym == spec.method_sym)
                    .all(|&(_, mfid)| {
                        let synth_name =
                            format!("__erek_v2_mon${}${}", cls_site.index(), mfid.index());
                        module.sym.get(&synth_name).is_some()
                    });
            if !all_lowered || watches_context_prop {
                dst.insert(mname.to_owned());
            }
        }
    }
    by_ctor
}

fn has_static_monitor_annotation(module: &Module, mfid: FuncId) -> bool {
    let Some(mfd) = module.func(mfid) else {
        return false;
    };
    if mfd.dialect != Dialect::StaticArkTS {
        return false;
    }
    for ann in &mfd.annotations {
        let Some(acls) = module.class(ann.class) else {
            continue;
        };
        let desc = module.sym.resolve(acls.descriptor).unwrap_or("");
        let stripped = OhmUrl::peel_ohmurl_path(OhmUrl::strip_descriptor(desc));
        let leaf = stripped.rsplit(['/', '.', '$']).next().unwrap_or(stripped);
        let clean = leaf.strip_suffix("Annotation").unwrap_or(leaf);
        if matches!(clean, "Monitor" | "SyncMonitor") {
            return true;
        }
    }
    false
}

/// Plan OpenHarmony component discovery and module-initializer ordering over
/// `module` and a prebuilt [`ModuleLinkTable`] without cloning `module` or
/// rebuilding `links` (`#71`).
#[must_use]
pub fn plan_ohos_entry_model(
    module: &Module,
    links: &ModuleLinkTable,
    module_json: Option<&str>,
) -> EntryPlan {
    let mut provider = LifecycleScanProvider::Links {
        links,
        cached_scan: None,
    };
    plan_ohos_entry_model_with_provider(module, &mut provider, module_json)
}

/// Plan OpenHarmony component discovery and module-initializer ordering over
/// `module`, reusing or populating cached structural indexes (`ModuleLinkTable`,
/// `StaticLexEnvIndex`, and `Arc<ArkUiV2Scan>`) inside `ctx`.
#[must_use]
pub(crate) fn plan_ohos_entry_model_with_ctx(
    module: &Module,
    ctx: &mut erek_analysis::bridge::PrepareCtx,
    module_json: Option<&str>,
) -> EntryPlan {
    let mut provider = LifecycleScanProvider::Ctx(ctx);
    plan_ohos_entry_model_with_provider(module, &mut provider, module_json)
}

#[must_use]
fn plan_ohos_entry_model_with_provider(
    module: &Module,
    provider: &mut LifecycleScanProvider<'_>,
    module_json: Option<&str>,
) -> EntryPlan {
    let discovered = discover_components_with_provider(module, provider, module_json);
    let init_funcs = provider.cached_link_table(module).init_order().to_vec();

    let has_ability = discovered.iter().any(|c| {
        matches!(
            c.kind,
            OhosComponentKind::Ability | OhosComponentKind::ExtensionAbility
        )
    });
    let (shared_preamble, mut pre_intern_syms) = if has_ability {
        (
            vec![
                SharedPreambleInit::GlobalLoad(OhosSymbols::WANT_GLOBAL),
                SharedPreambleInit::EmptyObject,
            ],
            vec!["context"],
        )
    } else {
        (Vec::new(), Vec::new())
    };
    if module.sym.get("Repeat").is_some() {
        pre_intern_syms.push("item");
    }

    let monitor_names_by_ctor =
        if module.sym.get("Monitor").is_some() || module.sym.get("SyncMonitor").is_some() {
            provider.with_scan(module, |scan| collect_monitor_names_by_ctor(module, scan))
        } else {
            std::collections::BTreeMap::new()
        };

    let mut components = Vec::with_capacity(discovered.len());
    for comp in discovered {
        match comp.kind {
            OhosComponentKind::Ability => {
                let mut creation_calls = Vec::new();
                for &(mname, first_is_want, arity) in ABILITY_CREATE {
                    if let Some(fids) = comp.methods.get(mname) {
                        for &mfid in fids {
                            creation_calls.push(LifecycleHookCall {
                                func: mfid,
                                args: build_hook_args_for_func(
                                    module,
                                    mfid,
                                    arity,
                                    first_is_want,
                                    has_ability,
                                ),
                            });
                        }
                    }
                }
                let mut steady_calls = Vec::new();
                for &(mname, first_is_want, arity) in ABILITY_STEADY {
                    if let Some(fids) = comp.methods.get(mname) {
                        for &mfid in fids {
                            steady_calls.push(LifecycleHookCall {
                                func: mfid,
                                args: build_hook_args_for_func(
                                    module,
                                    mfid,
                                    arity,
                                    first_is_want,
                                    has_ability,
                                ),
                            });
                        }
                    }
                }
                let mut teardown_calls = Vec::new();
                for &(mname, first_is_want, arity) in ABILITY_TEARDOWN {
                    if let Some(fids) = comp.methods.get(mname) {
                        for &mfid in fids {
                            teardown_calls.push(LifecycleHookCall {
                                func: mfid,
                                args: build_hook_args_for_func(
                                    module,
                                    mfid,
                                    arity,
                                    first_is_want,
                                    has_ability,
                                ),
                            });
                        }
                    }
                }
                components.push(LifecycleComponentSpec {
                    class_id: comp.class_id,
                    ctor: comp.ctor,
                    ctor_args: build_ctor_args_for_component(module, comp.ctor, Vec::new()),
                    context_prop: Some(ContextPropSpec {
                        prop_name: "context",
                        global_marker: OhosSymbols::CONTEXT_GLOBAL,
                    }),
                    creation_calls,
                    steady_calls,
                    teardown_calls,
                });
            }
            OhosComponentKind::ExtensionAbility => {
                let mut creation_calls = Vec::new();
                for &(mname, first_is_want, arity) in EXTENSION_CREATE {
                    if let Some(fids) = comp.methods.get(mname) {
                        for &mfid in fids {
                            creation_calls.push(LifecycleHookCall {
                                func: mfid,
                                args: build_hook_args_for_func(
                                    module,
                                    mfid,
                                    arity,
                                    first_is_want,
                                    has_ability,
                                ),
                            });
                        }
                    }
                }
                let mut steady_calls = Vec::new();
                for &(mname, first_is_want, arity) in EXTENSION_STEADY {
                    if let Some(fids) = comp.methods.get(mname) {
                        for &mfid in fids {
                            steady_calls.push(LifecycleHookCall {
                                func: mfid,
                                args: build_hook_args_for_func(
                                    module,
                                    mfid,
                                    arity,
                                    first_is_want,
                                    has_ability,
                                ),
                            });
                        }
                    }
                }
                let mut teardown_calls = Vec::new();
                for &(mname, first_is_want, arity) in EXTENSION_TEARDOWN {
                    if let Some(fids) = comp.methods.get(mname) {
                        for &mfid in fids {
                            teardown_calls.push(LifecycleHookCall {
                                func: mfid,
                                args: build_hook_args_for_func(
                                    module,
                                    mfid,
                                    arity,
                                    first_is_want,
                                    has_ability,
                                ),
                            });
                        }
                    }
                }
                components.push(LifecycleComponentSpec {
                    class_id: comp.class_id,
                    ctor: comp.ctor,
                    ctor_args: build_ctor_args_for_component(module, comp.ctor, Vec::new()),
                    context_prop: Some(ContextPropSpec {
                        prop_name: "context",
                        global_marker: OhosSymbols::CONTEXT_GLOBAL,
                    }),
                    creation_calls,
                    steady_calls,
                    teardown_calls,
                });
            }
            OhosComponentKind::ArkUiView => {
                let mut creation_calls = Vec::new();
                for &mname in ARKUI_CREATE {
                    if let Some(fids) = comp.methods.get(mname) {
                        for &mfid in fids {
                            creation_calls.push(LifecycleHookCall {
                                func: mfid,
                                args: build_hook_args_for_func(module, mfid, 0, false, false),
                            });
                        }
                    }
                }
                let mut steady_calls = Vec::new();
                for &mname in ARKUI_STEADY {
                    if let Some(fids) = comp.methods.get(mname) {
                        for &mfid in fids {
                            steady_calls.push(LifecycleHookCall {
                                func: mfid,
                                args: build_hook_args_for_func(module, mfid, 0, false, false),
                            });
                        }
                    }
                }
                for (mname, fids) in &comp.methods {
                    let s = mname.as_str();
                    if ARKUI_CREATE.contains(&s)
                        || ARKUI_STEADY.contains(&s)
                        || ARKUI_TEARDOWN.contains(&s)
                    {
                        continue;
                    }
                    let is_monitor = monitor_names_by_ctor
                        .get(&comp.ctor)
                        .is_some_and(|set| set.contains(s));
                    for &mfid in fids {
                        if is_monitor
                            || has_static_monitor_annotation(module, mfid)
                            || func_calls_observe(module, mfid)
                        {
                            steady_calls.push(LifecycleHookCall {
                                func: mfid,
                                args: build_hook_args_for_func(module, mfid, 0, false, false),
                            });
                        }
                    }
                }
                let mut teardown_calls = Vec::new();
                for &mname in ARKUI_TEARDOWN {
                    if let Some(fids) = comp.methods.get(mname) {
                        for &mfid in fids {
                            teardown_calls.push(LifecycleHookCall {
                                func: mfid,
                                args: build_hook_args_for_func(module, mfid, 0, false, false),
                            });
                        }
                    }
                }
                components.push(LifecycleComponentSpec {
                    class_id: comp.class_id,
                    ctor: comp.ctor,
                    ctor_args: build_ctor_args_for_component(
                        module,
                        comp.ctor,
                        vec![
                            LifecycleArgSpec::Undefined,
                            LifecycleArgSpec::FreshEmptyObject,
                        ],
                    ),
                    context_prop: None,
                    creation_calls,
                    steady_calls,
                    teardown_calls,
                });
            }
        }
    }

    EntryPlan {
        config: LifecycleHarnessConfig {
            harness_func_name: OhosSymbols::HARNESS_FUNC,
            cond_global: OhosSymbols::COND_GLOBAL,
        },
        init_funcs,
        shared_preamble,
        pre_intern_syms,
        components,
        has_classes: !module.classes.is_empty(),
    }
}

/// Plan and append the OpenHarmony lifecycle harness onto `module` in-place
/// when `module` contains either multiple `func_main_0` initializers or at
/// least one discovered OpenHarmony / ArkUI component.
pub fn synthesize_ohos_harness(
    module: &mut Module,
    links: &ModuleLinkTable,
    module_json: Option<&str>,
) -> LifecycleHarness {
    plan_ohos_entry_model(module, links, module_json).append(module)
}
