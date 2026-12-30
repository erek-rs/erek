//! Bidirectional ArkTS 1.1 (`Dialect::DynamicEcma`) ↔ ArkTS 1.2
//! (`Dialect::StaticArkTS`) pre-analysis interop bridging (`#67`).
//!
//! Lowers resolvable cross-dialect interop sites in-place on [`Module`] before
//! call-graph, pointer, and taint analyses run:
//! - **Static 1.2 → Dynamic 1.1**: resolves `std.interop.ESValue.load(spec, ...)` /
//!   `JSRuntime.loadModule*(spec, ...)` + varargs (`NewArray` / `StoreElem`) or
//!   positional `invokeMethod("fn", ...)` / `getProperty("fn").invoke(...)` /
//!   `ESValue.getGlobal().getProperty("g").invoke(...)` directly to
//!   `Op::CallStatic { callee: dyn_fid, args }`.
//! - **Dynamic 1.1 → Static 1.2**: resolves ES `import` / `LoadModuleVar` /
//!   `GetModuleNamespace` and `Panda.getClass` / `Panda.getFunction` /
//!   `ETSRuntime` / `requireNapi` calls targeting `Dialect::StaticArkTS`
//!   `ETSGLOBAL` packages or static classes in `module`, synthesizing
//!   verifier-clean `Dialect::DynamicEcma` bridge trampolines and
//!   `Const::ObjectLiteral` method tables.

use std::collections::{BTreeMap, BTreeSet};

use erek_analysis::bridge::const_u32_of;
use erek_analysis::callgraph::reactive::peel_callable_func;
use erek_analysis::dataflow::peel_movs;
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::consts::{Const, ConstView, LitMethodKind, ObjectEntry};
use erek_ir::dom::Dominators;
use erek_ir::function::{Block, FunctionData, Inst, Value, ValueDef};
use erek_ir::id::{BlockId, ClassId, ConstId, FuncId, InstId, Sym, ValueId};
use erek_ir::module::{
    ClassData, ClassRole, Dialect, FuncRole, FunctionKind, ImportDecl, Modifiers, Module,
    ModuleRecordKind, ModuleRequest,
};
use erek_ir::op::{CallKind, EnvBase, Op, StaticElemTy};
use erek_ir::query::{CarrierPolicy, const_str_with_policy, peel_static_carriers};
use erek_ir::ty::{StaticTy, Ty};

use crate::ohmurl::{OHOS_SPECIFIER_POLICY, OhmUrl};

const STATIC_BRIDGE_PREFIX: &str = "__erek_ohos_static_bridge$";
const STATIC_CTOR_BRIDGE_PREFIX: &str = "__erek_ohos_static_ctor$";
const STATIC_INST_BRIDGE_PREFIX: &str = "__erek_ohos_static_inst$";
const STATIC_SELF_PROP: &str = "__erek_static_self__";
const MAX_VARARGS_UNPACK: u32 = 64;

#[inline]
fn is_synthesized_bridge_name(name: &str) -> bool {
    name.starts_with(STATIC_BRIDGE_PREFIX)
        || name.starts_with(STATIC_CTOR_BRIDGE_PREFIX)
        || name.starts_with(STATIC_INST_BRIDGE_PREFIX)
}

#[derive(Clone, Debug)]
enum UnpackedArg {
    Direct(ValueId),
    LoadArrayElem {
        arr: ValueId,
        index: u32,
        elem_ty: StaticElemTy,
        result_ty: Ty,
    },
}

#[derive(Clone, Debug)]
struct StaticCallRewrite {
    block: BlockId,
    call_inst: InstId,
    target_fid: FuncId,
    args: Vec<UnpackedArg>,
}

#[derive(Clone, Debug)]
enum DynSiteRewriteKind {
    /// Replace `site_inst` in-place with `Op::DefineFunc` targeting a bridge trampoline for `static_fid`.
    DirectFunc { static_fid: FuncId },
    /// Replace `site_inst` in-place with `Op::AllocObject { shape }` exposing static methods.
    NamespaceObj {
        static_methods: BTreeMap<String, FuncId>,
    },
    /// Replace `site_inst` in-place with a constructible `Op::DefineFunc` trampoline for `static_cid`
    /// (plus optional spliced static-method `StoreProp` attachments).
    ClassCtor {
        static_cid: ClassId,
        ctor_fid: Option<FuncId>,
        inst_methods: BTreeMap<String, FuncId>,
        static_methods: BTreeMap<String, FuncId>,
    },
}

#[derive(Clone, Debug)]
struct DynSiteRewrite {
    block: BlockId,
    site_inst: InstId,
    result_val: Option<ValueId>,
    kind: DynSiteRewriteKind,
}

#[derive(Default)]
struct InteropPlan {
    static_calls: Vec<StaticCallRewrite>,
    dyn_sites: Vec<DynSiteRewrite>,
}

impl InteropPlan {
    #[inline]
    fn is_empty(&self) -> bool {
        self.static_calls.is_empty() && self.dyn_sites.is_empty()
    }
}

/// Fast lightweight scan returning `true` when `module` mixes `Dialect::StaticArkTS`
/// and `Dialect::DynamicEcma` functions and still carries at least one unlowered
/// stdlib interop invocation (`std/interop` / `escompat`) or dynamic cross-dialect
/// `EsModule` / `Panda` / `ETSRuntime` / `requireNapi` lookup site.
#[must_use]
pub(crate) fn needs_prepare_interop_module(module: &Module) -> bool {
    let mut has_static_fn = false;
    let mut has_dynamic_fn = false;
    for fd in &module.functions {
        if fd.role == FuncRole::SyntheticHarness {
            continue;
        }
        match fd.dialect {
            Dialect::StaticArkTS => {
                if !fd.is_bodyless()
                    || module
                        .class(fd.class_id)
                        .is_some_and(|cls| !cls.is_external())
                {
                    has_static_fn = true;
                }
            }
            Dialect::DynamicEcma => {
                if !fd.is_bodyless()
                    && !fd.blocks.is_empty()
                    && !is_synthesized_bridge_name(sym_str(module, fd.name))
                {
                    has_dynamic_fn = true;
                }
            }
        }
        if has_static_fn && has_dynamic_fn {
            break;
        }
    }
    if !has_static_fn || !has_dynamic_fn {
        return false;
    }

    for fd in &module.functions {
        if fd.is_bodyless() || fd.blocks.is_empty() || fd.role == FuncRole::SyntheticHarness {
            continue;
        }
        match fd.dialect {
            Dialect::StaticArkTS => {
                for &b in &fd.blocks {
                    let Some(bb) = module.block(b) else { continue };
                    for &iid in &bb.insts {
                        let Some(inst) = module.inst(iid) else {
                            continue;
                        };
                        if let Some((cls_kind, method_name, _, _)) =
                            classify_static_interop_call(module, &inst.op)
                            && is_static_interop_invoke_method(cls_kind, method_name)
                        {
                            return true;
                        }
                    }
                }
            }
            Dialect::DynamicEcma => {
                if is_synthesized_bridge_name(sym_str(module, fd.name)) {
                    continue;
                }
                let esm_opt =
                    module
                        .class_module_record(fd.class_id)
                        .and_then(|rec| match &rec.kind {
                            ModuleRecordKind::Esm(esm) => Some(esm),
                            _ => None,
                        });
                for &b in &fd.blocks {
                    let Some(bb) = module.block(b) else { continue };
                    for &iid in &bb.insts {
                        let Some(inst) = module.inst(iid) else {
                            continue;
                        };
                        match &inst.op {
                            Op::LoadModuleVar { index, kind } if !kind.is_local() => {
                                let may_target_static = if let Some(esm) = esm_opt {
                                    regular_import_is_non_sdk(module, &esm.imports, *index)
                                } else if !module.imports.is_empty() {
                                    regular_import_is_non_sdk(module, &module.imports, *index)
                                } else {
                                    true
                                };
                                if may_target_static {
                                    return true;
                                }
                            }
                            Op::GetModuleNamespace { index } => {
                                let may_target_static = if let Some(esm) = esm_opt {
                                    module_request_is_non_sdk(module, &esm.module_requests, *index)
                                } else if !module.module_requests.is_empty() {
                                    module_request_is_non_sdk(
                                        module,
                                        &module.module_requests,
                                        *index,
                                    )
                                } else {
                                    true
                                };
                                if may_target_static {
                                    return true;
                                }
                            }
                            Op::Call {
                                callee,
                                args,
                                kind: CallKind::Direct | CallKind::Dynamic,
                                ..
                            } if classify_dynamic_static_lookup_call(module, *callee, args)
                                .is_some() =>
                            {
                                return true;
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }
    false
}

fn regular_import_is_non_sdk(module: &Module, imports: &[ImportDecl], index: u32) -> bool {
    imports
        .iter()
        .filter_map(|imp| match imp {
            ImportDecl::Regular { module_request, .. } => Some(*module_request),
            ImportDecl::Namespace { .. } => None,
        })
        .nth(index as usize)
        .is_some_and(|req_sym| {
            let spec = sym_str(module, req_sym).trim();
            !spec.is_empty() && !(OHOS_SPECIFIER_POLICY.is_external_sdk)(spec)
        })
}

fn module_request_is_non_sdk(module: &Module, requests: &[ModuleRequest], index: u32) -> bool {
    requests.get(index as usize).is_some_and(|req| {
        let spec = sym_str(module, req.specifier).trim();
        !spec.is_empty() && !(OHOS_SPECIFIER_POLICY.is_external_sdk)(spec)
    })
}

/// Idempotently bridge resolvable 1.1 ↔ 1.2 interop call/import sites in-place on `module`.
pub(crate) fn prepare_interop_module(module: &mut Module) {
    if !needs_prepare_interop_module(module) {
        return;
    }
    let links = ModuleLinkTable::build_with_policy(module, None, OHOS_SPECIFIER_POLICY);
    let plan = plan_interop_rewrites_with_links(module, &links);
    if plan.is_empty() {
        return;
    }
    apply_interop_plan(module, plan);
}

/// Copy-on-first-write counterpart to [`prepare_interop_module`] reusing
/// `ctx.ensure_links(...)` when planning cross-dialect rewrites and cloning
/// `module` via `module.to_mut()` only when `!plan.is_empty()`.
pub(crate) fn prepare_interop_module_cow(
    module: &mut std::borrow::Cow<'_, Module>,
    ctx: &mut erek_analysis::bridge::PrepareCtx,
) -> erek_analysis::bridge::PrepareStatus {
    if !needs_prepare_interop_module(module) {
        return erek_analysis::bridge::PrepareStatus::Unchanged;
    }
    let links = ctx.ensure_links(module);
    let plan = plan_interop_rewrites_with_links(module, links);
    if plan.is_empty() {
        return erek_analysis::bridge::PrepareStatus::Unchanged;
    }
    apply_interop_plan(module.to_mut(), plan);
    ctx.invalidate_after_in_place_mutation();
    erek_analysis::bridge::PrepareStatus::Mutated
}

// ── Planning ──────────────────────────────────────────────────────────────────

#[derive(Clone, Debug, PartialEq, Eq)]
enum InteropVal {
    LoadedModule(Vec<ClassId>),
    GlobalObject,
    ResolvedCallable(FuncId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InteropClassKind {
    EsValue,
    JsRuntime,
    DynamicFunction,
}

fn plan_interop_rewrites_with_links(module: &Module, links: &ModuleLinkTable) -> InteropPlan {
    let dyn_records = collect_dynamic_record_classes(module);
    let global_dyn_funcs = collect_global_dynamic_funcs(module);
    let mut plan = InteropPlan::default();

    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.is_bodyless() || fd.blocks.is_empty() || fd.role == FuncRole::SyntheticHarness {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        match fd.dialect {
            Dialect::StaticArkTS => {
                plan_static_func_rewrites(
                    module,
                    links,
                    &dyn_records,
                    &global_dyn_funcs,
                    fid,
                    fd,
                    &mut plan.static_calls,
                );
            }
            Dialect::DynamicEcma => {
                if !is_synthesized_bridge_name(sym_str(module, fd.name)) {
                    plan_dynamic_func_rewrites(module, links, fid, fd, &mut plan.dyn_sites);
                }
            }
        }
    }

    plan
}

fn collect_dynamic_record_classes(module: &Module) -> Vec<(ClassId, Vec<String>)> {
    let mut out = Vec::new();
    for (ci, cls) in module.classes.iter().enumerate() {
        let cid = ClassId::new(ci as u32);
        if cls.role.is_metadata() || is_static_class(module, cls) {
            continue;
        }
        let has_mod_rec = module.class_module_record(cid).is_some();
        let has_dyn_fn = cls.methods.iter().any(|&mfid| {
            module.func(mfid).is_some_and(|fd| {
                fd.dialect == Dialect::DynamicEcma
                    && fd.role != FuncRole::SyntheticHarness
                    && !is_synthesized_bridge_name(sym_str(module, fd.name))
            })
        });
        if !has_mod_rec && !has_dyn_fn {
            continue;
        }
        let mut keys = Vec::new();
        if let Some(rec) = module.class_module_record(cid) {
            push_normalized_path_keys(sym_str(module, rec.name), &mut keys);
        }
        push_normalized_path_keys(sym_str(module, cls.descriptor), &mut keys);
        push_normalized_path_keys(sym_str(module, cls.name), &mut keys);
        if !keys.is_empty() {
            out.push((cid, keys));
        }
    }
    out
}

fn collect_global_dynamic_funcs(module: &Module) -> BTreeMap<String, Vec<FuncId>> {
    let mut map: BTreeMap<String, Vec<FuncId>> = BTreeMap::new();
    for fd in &module.functions {
        if fd.dialect != Dialect::DynamicEcma
            || fd.blocks.is_empty()
            || fd.role == FuncRole::SyntheticHarness
            || is_synthesized_bridge_name(sym_str(module, fd.name))
        {
            continue;
        }
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::StoreGlobal { name, value }
                    | Op::StoreGlobalRecord { name, value, .. }
                    | Op::TryStoreGlobal { name, value } => {
                        if let Some(tfid) = peel_callable_func(module, *value) {
                            push_unique_fid(
                                map.entry(sym_str(module, *name).to_owned()).or_default(),
                                tfid,
                            );
                        }
                    }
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
                    } if is_global_obj_val(module, *object) => {
                        if let Some(tfid) = peel_callable_func(module, *value) {
                            push_unique_fid(
                                map.entry(sym_str(module, *name).to_owned()).or_default(),
                                tfid,
                            );
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    map
}

fn plan_static_func_rewrites(
    module: &Module,
    links: &ModuleLinkTable,
    dyn_records: &[(ClassId, Vec<String>)],
    global_dyn_funcs: &BTreeMap<String, Vec<FuncId>>,
    caller_fid: FuncId,
    fd: &FunctionData,
    out: &mut Vec<StaticCallRewrite>,
) {
    let mut vals: BTreeMap<ValueId, InteropVal> = BTreeMap::new();
    let mut dom_cache: Option<Dominators> = None;

    // Bounded 2-pass intra-procedural `InteropVal` sweep across `Mov` / `CheckCast` / `Phi`
    // (`#166`: truncation beyond 2 loop-carried hops leaves `vals` unpopulated, degrading
    // conservatively without rewriting the dynamic `ESValue` call — callers fall back to
    // unresolved `ESValue` interop summaries rather than silently dropping taint).
    for _ in 0..2 {
        let prev_len = vals.len();
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                let Some(res) = inst.result else {
                    continue;
                };
                match &inst.op {
                    Op::Mov { src }
                    | Op::CheckCast { val: src, .. }
                    | Op::EtsNullCheck { val: src } => {
                        let root = peel_static_carriers(module, *src);
                        if let Some(iv) = vals.get(src).or_else(|| vals.get(&root)).cloned() {
                            vals.insert(res, iv);
                        }
                    }
                    Op::Phi { entries } => {
                        let mut joined: Option<InteropVal> = None;
                        let mut conflict = false;
                        for entry in entries {
                            let v = &entry.value;
                            if *v == res {
                                continue;
                            }
                            let root = peel_static_carriers(module, *v);
                            if let Some(iv) = vals.get(v).or_else(|| vals.get(&root)) {
                                match &joined {
                                    None => joined = Some(iv.clone()),
                                    Some(prev) if prev == iv => {}
                                    Some(_) => {
                                        conflict = true;
                                        break;
                                    }
                                }
                            }
                        }
                        if !conflict && let Some(iv) = joined {
                            vals.insert(res, iv);
                        }
                    }
                    Op::CallStatic { .. } | Op::CallVirt { .. } => {
                        let Some((cls_kind, method_name, recv_opt, explicit_args)) =
                            classify_static_interop_call(module, &inst.op)
                        else {
                            continue;
                        };
                        if let Some(iv) = eval_static_interop_producer(
                            module,
                            links,
                            dyn_records,
                            global_dyn_funcs,
                            &vals,
                            cls_kind,
                            method_name,
                            recv_opt,
                            explicit_args,
                        ) {
                            vals.insert(res, iv);
                        }
                    }
                    _ => {}
                }
            }
        }
        if vals.len() == prev_len {
            break;
        }
    }

    if vals.is_empty() {
        return;
    }

    for &b in &fd.blocks {
        let Some(bb) = module.block(b) else { continue };
        for (pos, &iid) in bb.insts.iter().enumerate() {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            let Some((cls_kind, method_name, recv_opt, explicit_args)) =
                classify_static_interop_call(module, &inst.op)
            else {
                continue;
            };
            let lookup_val = |v: ValueId| -> Option<&InteropVal> {
                let root = peel_static_carriers(module, v);
                vals.get(&v).or_else(|| vals.get(&root))
            };

            let target_and_raw_args: Option<(FuncId, &[ValueId], usize)> =
                match (cls_kind, method_name) {
                    (InteropClassKind::EsValue, "invokeMethod") => {
                        let Some(recv_v) = recv_opt else { continue };
                        let Some(&fn_name_v) = explicit_args.first() else {
                            continue;
                        };
                        let Some(fn_name) = const_string_of(module, fn_name_v) else {
                            continue;
                        };
                        let target_fid = match lookup_val(recv_v) {
                            Some(InteropVal::LoadedModule(cids)) => {
                                resolve_unique_dynamic_export_func(module, links, cids, &fn_name)
                            }
                            Some(InteropVal::GlobalObject) => {
                                unique_fid_of_map(global_dyn_funcs, &fn_name)
                            }
                            _ => None,
                        };
                        target_fid.map(|tfid| (tfid, explicit_args.get(1..).unwrap_or(&[]), 0))
                    }
                    (InteropClassKind::EsValue, "invoke") => {
                        let Some(recv_v) = recv_opt else { continue };
                        match lookup_val(recv_v) {
                            Some(InteropVal::ResolvedCallable(tfid)) => {
                                Some((*tfid, explicit_args, 0))
                            }
                            _ => None,
                        }
                    }
                    (InteropClassKind::EsValue, "invokeWithRecv") => {
                        let Some(recv_v) = recv_opt else { continue };
                        match lookup_val(recv_v) {
                            Some(InteropVal::ResolvedCallable(tfid)) => {
                                Some((*tfid, explicit_args.get(1..).unwrap_or(&[]), 0))
                            }
                            _ => None,
                        }
                    }
                    (InteropClassKind::DynamicFunction, m)
                        if m == "invoke"
                            || m == "invokeDynamic"
                            || m == "unsafeCall"
                            || m.starts_with("invoke") =>
                    {
                        let Some(recv_v) = recv_opt else { continue };
                        let fixed_prefix = m
                            .strip_prefix("invokeR")
                            .and_then(|s| s.parse::<usize>().ok())
                            .unwrap_or(0);
                        match lookup_val(recv_v) {
                            Some(InteropVal::ResolvedCallable(tfid)) => {
                                Some((*tfid, explicit_args, fixed_prefix))
                            }
                            _ => None,
                        }
                    }
                    (InteropClassKind::JsRuntime, "invoke") => {
                        if let Some(&fn_v) = explicit_args.get(1)
                            && let Some(InteropVal::ResolvedCallable(tfid)) = lookup_val(fn_v)
                        {
                            Some((*tfid, explicit_args.get(2..).unwrap_or(&[]), 0))
                        } else if let Some(&fn_v) = explicit_args.first()
                            && let Some(InteropVal::ResolvedCallable(tfid)) = lookup_val(fn_v)
                        {
                            Some((*tfid, explicit_args.get(1..).unwrap_or(&[]), 0))
                        } else {
                            None
                        }
                    }
                    (InteropClassKind::JsRuntime, "invokeDynamicFunction") => {
                        if let Some(&fn_v) = explicit_args.first()
                            && let Some(InteropVal::ResolvedCallable(tfid)) = lookup_val(fn_v)
                        {
                            Some((*tfid, explicit_args.get(1..).unwrap_or(&[]), 0))
                        } else {
                            None
                        }
                    }
                    _ => None,
                };

            let Some((target_fid, raw_args, fixed_prefix)) = target_and_raw_args else {
                continue;
            };
            let Some(unpacked) = unpack_static_varargs(
                module,
                caller_fid,
                fd,
                b,
                pos,
                iid,
                &inst.op,
                raw_args,
                fixed_prefix,
                &mut dom_cache,
            ) else {
                continue;
            };
            out.push(StaticCallRewrite {
                block: b,
                call_inst: iid,
                target_fid,
                args: unpacked,
            });
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal interop producer evaluator over pre-indexed tables"
)]
fn eval_static_interop_producer(
    module: &Module,
    links: &ModuleLinkTable,
    dyn_records: &[(ClassId, Vec<String>)],
    global_dyn_funcs: &BTreeMap<String, Vec<FuncId>>,
    vals: &BTreeMap<ValueId, InteropVal>,
    cls_kind: InteropClassKind,
    method_name: &str,
    recv_opt: Option<ValueId>,
    explicit_args: &[ValueId],
) -> Option<InteropVal> {
    let lookup_val = |v: ValueId| -> Option<&InteropVal> {
        let root = peel_static_carriers(module, v);
        vals.get(&v).or_else(|| vals.get(&root))
    };
    match (cls_kind, method_name) {
        (InteropClassKind::EsValue, "load")
        | (InteropClassKind::JsRuntime, "loadModule" | "loadModuleWithBundleName") => {
            let spec_v = *explicit_args.first()?;
            let spec = const_string_of(module, spec_v)?;
            let cids = resolve_dynamic_module_specifier(dyn_records, &spec);
            (!cids.is_empty()).then_some(InteropVal::LoadedModule(cids))
        }
        (InteropClassKind::EsValue | InteropClassKind::JsRuntime, "getGlobal") => {
            Some(InteropVal::GlobalObject)
        }
        (InteropClassKind::EsValue, "getProperty" | "getPropertySafe") => {
            let base_v = recv_opt?;
            let prop_v = *explicit_args.first()?;
            let prop = const_string_of(module, prop_v)?;
            resolve_interop_property_read(
                module,
                links,
                global_dyn_funcs,
                lookup_val(base_v)?,
                &prop,
            )
        }
        (
            InteropClassKind::JsRuntime,
            "getProperty" | "getPropertyJSValue" | "getPropertyObject",
        ) => {
            let base_v = *explicit_args.first()?;
            let prop_v = *explicit_args.get(1)?;
            let prop = const_string_of(module, prop_v)?;
            resolve_interop_property_read(
                module,
                links,
                global_dyn_funcs,
                lookup_val(base_v)?,
                &prop,
            )
        }
        (InteropClassKind::DynamicFunction, "fromJSFunction") => {
            let src_v = *explicit_args.first()?;
            match lookup_val(src_v)? {
                InteropVal::ResolvedCallable(tfid) => Some(InteropVal::ResolvedCallable(*tfid)),
                _ => None,
            }
        }
        _ => None,
    }
}

fn resolve_interop_property_read(
    module: &Module,
    links: &ModuleLinkTable,
    global_dyn_funcs: &BTreeMap<String, Vec<FuncId>>,
    base: &InteropVal,
    prop: &str,
) -> Option<InteropVal> {
    match base {
        InteropVal::LoadedModule(cids) => {
            if let Some(tfid) = resolve_unique_dynamic_export_func(module, links, cids, prop) {
                return Some(InteropVal::ResolvedCallable(tfid));
            }
            if let Some(prop_sym) = module.sym.get(prop) {
                let mut sub_cids = Vec::new();
                for &cid in cids {
                    if let Some(subs) = links
                        .namespace_submodules(cid)
                        .and_then(|m| m.get(&prop_sym))
                    {
                        for &sc in subs {
                            if !sub_cids.contains(&sc) {
                                sub_cids.push(sc);
                            }
                        }
                    }
                }
                if !sub_cids.is_empty() {
                    return Some(InteropVal::LoadedModule(sub_cids));
                }
            }
            if prop == "default" {
                return Some(InteropVal::LoadedModule(cids.clone()));
            }
            None
        }
        InteropVal::GlobalObject => {
            unique_fid_of_map(global_dyn_funcs, prop).map(InteropVal::ResolvedCallable)
        }
        InteropVal::ResolvedCallable(_) => None,
    }
}

#[inline]
fn is_static_interop_invoke_method(cls_kind: InteropClassKind, method_name: &str) -> bool {
    match (cls_kind, method_name) {
        (InteropClassKind::EsValue, "invokeMethod" | "invoke" | "invokeWithRecv") => true,
        (InteropClassKind::DynamicFunction, m) => {
            m == "invoke" || m == "invokeDynamic" || m == "unsafeCall" || m.starts_with("invoke")
        }
        (InteropClassKind::JsRuntime, "invoke" | "invokeDynamicFunction") => true,
        _ => false,
    }
}

fn classify_static_interop_call<'m, 'a>(
    module: &'m Module,
    op: &'a Op,
) -> Option<(InteropClassKind, &'m str, Option<ValueId>, &'a [ValueId])> {
    let (callee, recv_opt, explicit_args) = match op {
        Op::CallVirt {
            callee,
            receiver,
            args,
        } => (*callee, Some(*receiver), args.as_ref()),
        Op::CallStatic { callee, args } => {
            let non_static = module
                .func(*callee)
                .is_some_and(|fd| !fd.modifiers.contains(Modifiers::STATIC));
            if non_static {
                (*callee, args.first().copied(), args.get(1..).unwrap_or(&[]))
            } else {
                (*callee, None, args.as_ref())
            }
        }
        _ => return None,
    };
    let fd = module.func(callee)?;
    if !fd.is_bodyless() {
        return None;
    }
    let cls = module.class(fd.class_id)?;
    if !cls.is_external() {
        return None;
    }
    let raw_mname = module.sym.resolve(fd.name)?;
    let mname = raw_mname.rsplit(['#', '.']).next().unwrap_or(raw_mname);
    let raw_desc = sym_str(module, cls.descriptor);
    let desc = OhmUrl::strip_descriptor(if raw_desc.is_empty() {
        sym_str(module, cls.name)
    } else {
        raw_desc
    });
    let kind = classify_interop_class_desc(desc)?;
    Some((kind, mname, recv_opt, explicit_args))
}

fn classify_interop_class_desc(desc: &str) -> Option<InteropClassKind> {
    let trimmed = desc.trim();
    let tail = trimmed
        .strip_prefix("std/interop/")
        .or_else(|| trimmed.strip_prefix("std.interop."))
        .or_else(|| trimmed.strip_prefix("escompat/"))
        .or_else(|| trimmed.strip_prefix("escompat."))?;
    match tail.rsplit(['/', '.']).next()? {
        "ESValue" => Some(InteropClassKind::EsValue),
        "JSRuntime" => Some(InteropClassKind::JsRuntime),
        "DynamicFunction" => Some(InteropClassKind::DynamicFunction),
        _ => None,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "varargs unpack analyzer inspects call site coordinates and caller CFG"
)]
fn unpack_static_varargs(
    module: &Module,
    caller_fid: FuncId,
    fd: &FunctionData,
    call_block: BlockId,
    call_pos: usize,
    call_iid: InstId,
    call_op: &Op,
    raw_args: &[ValueId],
    fixed_prefix: usize,
    dom_cache: &mut Option<Dominators>,
) -> Option<Vec<UnpackedArg>> {
    if raw_args.is_empty() {
        return Some(Vec::new());
    }
    let split = fixed_prefix.min(raw_args.len());
    let mut out: Vec<UnpackedArg> = raw_args[..split]
        .iter()
        .copied()
        .map(UnpackedArg::Direct)
        .collect();
    let tail = &raw_args[split..];
    if tail.is_empty() {
        return Some(out);
    }
    if tail.len() == 1 {
        let arr_root = peel_static_carriers(module, tail[0]);
        if let Some(ValueDef::Inst(alloc_iid)) = module.value(arr_root).map(|v| v.def)
            && let Some(Op::NewArray { array_class, len }) = module.inst(alloc_iid).map(|i| &i.op)
        {
            let arr_len = const_u32_of(module, *len)?;
            if arr_len > MAX_VARARGS_UNPACK {
                return None;
            }
            let unpacked_tail = analyze_non_escaping_varargs_array(
                module,
                caller_fid,
                fd,
                call_block,
                call_pos,
                call_iid,
                arr_root,
                alloc_iid,
                *array_class,
                arr_len,
                dom_cache,
            )?;
            out.extend(unpacked_tail);
            return Some(out);
        }
        if is_static_array_carrier_val(module, tail[0])
            || callee_tail_param_is_static_array(module, call_op, raw_args.len(), split)
        {
            return None;
        }
    }
    for &arg in tail {
        out.push(UnpackedArg::Direct(arg));
    }
    Some(out)
}

#[expect(
    clippy::too_many_arguments,
    reason = "whole-function array escape and dominance analysis over caller SSA"
)]
fn analyze_non_escaping_varargs_array(
    module: &Module,
    caller_fid: FuncId,
    fd: &FunctionData,
    call_block: BlockId,
    call_pos: usize,
    call_iid: InstId,
    arr_root: ValueId,
    alloc_iid: InstId,
    array_class: ClassId,
    arr_len: u32,
    dom_cache: &mut Option<Dominators>,
) -> Option<Vec<UnpackedArg>> {
    // 1. Collect all SSA aliases of `arr_root` (`Mov` / `CheckCast` / `EtsNullCheck`)
    //    and index instruction `(BlockId, pos)` across `fd`.
    let mut inst_loc: BTreeMap<InstId, (BlockId, usize)> = BTreeMap::new();
    let mut arr_aliases: BTreeSet<ValueId> = BTreeSet::new();
    arr_aliases.insert(arr_root);

    for &b in &fd.blocks {
        let Some(bb) = module.block(b) else { continue };
        for (pos, &iid) in bb.insts.iter().enumerate() {
            inst_loc.insert(iid, (b, pos));
        }
    }

    loop {
        let prev_len = arr_aliases.len();
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Some(res) = inst.result
                    && matches!(
                        &inst.op,
                        Op::Mov { src }
                            | Op::CheckCast { val: src, .. }
                            | Op::EtsNullCheck { val: src }
                            if arr_aliases.contains(src)
                    )
                {
                    arr_aliases.insert(res);
                }
            }
        }
        if arr_aliases.len() == prev_len {
            break;
        }
    }

    let &(alloc_block, alloc_pos) = inst_loc.get(&alloc_iid)?;

    // 2. Inspect ALL uses of `arr` across `fd`: reject any escape to another call,
    //    store, return, throw, phi, or any dynamic-index / out-of-bounds `StoreElem`.
    let mut stores: Vec<(BlockId, usize, u32, ValueId)> = Vec::new();
    let mut store_elem_ty_fallback: Option<StaticElemTy> = None;
    let mut store_val_ty_fallback: Option<Ty> = None;
    let mut store_val_ty_conflict = false;

    for &b in &fd.blocks {
        let Some(bb) = module.block(b) else { continue };
        for (pos, &iid) in bb.insts.iter().enumerate() {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            let mut alias_uses = 0usize;
            inst.op.for_each_operand(|v| {
                if arr_aliases.contains(&v) {
                    alias_uses += 1;
                }
            });
            if alias_uses == 0 {
                continue;
            }
            if iid == call_iid {
                if alias_uses != 1 {
                    return None;
                }
                continue;
            }
            match &inst.op {
                Op::Mov { .. }
                | Op::CheckCast { .. }
                | Op::EtsNullCheck { .. }
                | Op::ArrayLen { .. }
                | Op::StaticInstanceOf { .. }
                | Op::EtsTypeOf { .. }
                | Op::EtsIsTrue { .. }
                | Op::EtsIsNullValue { .. } => {}
                Op::LoadElem { arr, idx, .. } => {
                    if !arr_aliases.contains(arr) || arr_aliases.contains(idx) {
                        return None;
                    }
                }
                Op::StoreElem {
                    arr,
                    idx,
                    val,
                    elem_ty: st_elem_ty,
                } => {
                    if !arr_aliases.contains(arr)
                        || arr_aliases.contains(idx)
                        || arr_aliases.contains(val)
                    {
                        return None;
                    }
                    let k = const_u32_of(module, *idx)?;
                    if k >= arr_len {
                        return None;
                    }
                    store_elem_ty_fallback.get_or_insert(*st_elem_ty);
                    if !store_val_ty_conflict
                        && let Some(vty) = module.value(*val).map(|v| &v.ty)
                        && !matches!(vty, Ty::Any | Ty::Unknown)
                    {
                        match &store_val_ty_fallback {
                            None => store_val_ty_fallback = Some(vty.clone()),
                            Some(prev) if prev == vty => {}
                            Some(_) => {
                                store_val_ty_fallback = None;
                                store_val_ty_conflict = true;
                            }
                        }
                    }
                    stores.push((b, pos, k, *val));
                }
                _ => return None,
            }
        }
    }

    let dom = dom_cache.get_or_insert_with(|| Dominators::compute(module, caller_fid));
    if !inst_dominates_call(dom, alloc_block, alloc_pos, call_block, call_pos) {
        return None;
    }
    if arr_len == 0 {
        return Some(Vec::new());
    }

    // 3. Fast path: substitute `[v_0, ..., v_{n-1}]` directly ONLY when EVERY
    //    `StoreElem` targeting `arr` anywhere in `fd` dominates `(call_block, call_pos)`
    //    AND every slot `0..arr_len` has a unique latest dominating store whose SSA
    //    value dominates `(call_block, call_pos)`.
    let all_stores_dominate = stores
        .iter()
        .all(|&(sb, spos, _, _)| inst_dominates_call(dom, sb, spos, call_block, call_pos));
    if all_stores_dominate {
        let dom_stores = collect_latest_dominating_array_stores(
            module,
            call_block,
            call_pos,
            &arr_aliases,
            arr_len,
            dom,
        );
        if dom_stores.len() == arr_len as usize
            && dom_stores
                .values()
                .all(|&v| val_dominates_call(module, fd, dom, &inst_loc, v, call_block, call_pos))
        {
            let mut direct = Vec::with_capacity(arr_len as usize);
            for idx in 0..arr_len {
                direct.push(UnpackedArg::Direct(*dom_stores.get(&idx)?));
            }
            return Some(direct);
        }
    }

    // 4. Branch-sound path: emit `Op::LoadConst(i)` + `Op::LoadElem(arr_root, idx_i)`
    //    immediately before `call_iid`, deriving `(elem_ty, result_ty)` directly from
    //    `Op::NewArray`'s `array_class` descriptor (`[I`, `[D`, `[L...;`, `[[...`) with
    //    fallback to observed `StoreElem` / `std.core.Object` reference types.
    let (elem_ty, result_ty) = derive_new_array_elem_types(
        module,
        array_class,
        store_elem_ty_fallback,
        store_val_ty_fallback,
    );
    let mut loaded = Vec::with_capacity(arr_len as usize);
    for idx in 0..arr_len {
        loaded.push(UnpackedArg::LoadArrayElem {
            arr: arr_root,
            index: idx,
            elem_ty,
            result_ty: result_ty.clone(),
        });
    }
    Some(loaded)
}

fn find_class_by_descriptor(module: &Module, target_desc: &str) -> Option<ClassId> {
    let opt_sym = module.sym.get(target_desc);
    let mut fallback_ext = None;
    for (ci, cls) in module.classes.iter().enumerate() {
        let matched = match opt_sym {
            Some(sym) => cls.descriptor == sym,
            None => sym_str(module, cls.descriptor) == target_desc,
        };
        if matched {
            let cid = ClassId::new(ci as u32);
            if !cls.is_external() {
                return Some(cid);
            }
            if fallback_ext.is_none() {
                fallback_ext = Some(cid);
            }
        }
    }
    fallback_ext
}

const fn static_ty_of_elem_ty(elem_ty: StaticElemTy) -> Option<StaticTy> {
    match elem_ty {
        StaticElemTy::U1 => Some(StaticTy::U1),
        StaticElemTy::I8 => Some(StaticTy::I8),
        StaticElemTy::U8 => Some(StaticTy::U8),
        StaticElemTy::I16 => Some(StaticTy::I16),
        StaticElemTy::U16 => Some(StaticTy::U16),
        StaticElemTy::I32 => Some(StaticTy::I32),
        StaticElemTy::U32 => Some(StaticTy::U32),
        StaticElemTy::I64 => Some(StaticTy::I64),
        StaticElemTy::U64 => Some(StaticTy::U64),
        StaticElemTy::F32 => Some(StaticTy::F32),
        StaticElemTy::F64 => Some(StaticTy::F64),
        StaticElemTy::Ref => None,
    }
}

fn fallback_ref_elem_ty(module: &Module, store_val_ty: Option<Ty>) -> Ty {
    store_val_ty
        .or_else(|| {
            find_class_by_descriptor(module, "Lstd/core/Object;")
                .map(|cid| Ty::Static(StaticTy::Reference(cid)))
        })
        .unwrap_or(Ty::Any)
}

fn derive_new_array_elem_types(
    module: &Module,
    array_class: ClassId,
    store_elem_ty: Option<StaticElemTy>,
    store_val_ty: Option<Ty>,
) -> (StaticElemTy, Ty) {
    let array_desc = module
        .class(array_class)
        .map_or("", |cls| sym_str(module, cls.descriptor));
    if let Some(comp) = array_desc.strip_prefix('[') {
        match comp {
            "Z" => return (StaticElemTy::U1, Ty::Static(StaticTy::U1)),
            "B" => return (StaticElemTy::I8, Ty::Static(StaticTy::I8)),
            "H" => return (StaticElemTy::U8, Ty::Static(StaticTy::U8)),
            "S" => return (StaticElemTy::I16, Ty::Static(StaticTy::I16)),
            "C" => return (StaticElemTy::U16, Ty::Static(StaticTy::U16)),
            "I" => return (StaticElemTy::I32, Ty::Static(StaticTy::I32)),
            "U" => return (StaticElemTy::U32, Ty::Static(StaticTy::U32)),
            "J" => return (StaticElemTy::I64, Ty::Static(StaticTy::I64)),
            "Q" => return (StaticElemTy::U64, Ty::Static(StaticTy::U64)),
            "F" => return (StaticElemTy::F32, Ty::Static(StaticTy::F32)),
            "D" => return (StaticElemTy::F64, Ty::Static(StaticTy::F64)),
            "A" => return (StaticElemTy::Ref, Ty::Any),
            _ if comp.starts_with('[') || (comp.starts_with('L') && comp.ends_with(';')) => {
                let res_ty = match find_class_by_descriptor(module, comp) {
                    Some(comp_cid) => Ty::Static(StaticTy::Reference(comp_cid)),
                    None => fallback_ref_elem_ty(module, store_val_ty),
                };
                return (StaticElemTy::Ref, res_ty);
            }
            _ => {}
        }
    }

    let elem_ty = store_elem_ty.unwrap_or(StaticElemTy::Ref);
    let res_ty = match static_ty_of_elem_ty(elem_ty) {
        Some(st) => Ty::Static(st),
        None => fallback_ref_elem_ty(module, store_val_ty),
    };
    (elem_ty, res_ty)
}

#[inline]
fn inst_dominates_call(
    dom: &Dominators,
    def_block: BlockId,
    def_pos: usize,
    call_block: BlockId,
    call_pos: usize,
) -> bool {
    if def_block == call_block {
        def_pos < call_pos
    } else {
        dom.dominates(def_block, call_block)
    }
}

fn val_dominates_call(
    module: &Module,
    fd: &FunctionData,
    dom: &Dominators,
    inst_loc: &BTreeMap<InstId, (BlockId, usize)>,
    val: ValueId,
    call_block: BlockId,
    call_pos: usize,
) -> bool {
    let Some(v) = module.value(val) else {
        return false;
    };
    match v.def {
        ValueDef::Const(_) => true,
        ValueDef::Param(idx) => fd.params.get(idx as usize) == Some(&val),
        ValueDef::ExceptionParam(hb) => hb == call_block || dom.dominates(hb, call_block),
        ValueDef::Inst(def_iid) => inst_loc
            .get(&def_iid)
            .is_some_and(|&(db, dpos)| inst_dominates_call(dom, db, dpos, call_block, call_pos)),
    }
}

fn collect_latest_dominating_array_stores(
    module: &Module,
    call_block: BlockId,
    call_pos: usize,
    arr_aliases: &BTreeSet<ValueId>,
    arr_len: u32,
    dom: &Dominators,
) -> BTreeMap<u32, ValueId> {
    let mut found: BTreeMap<u32, ValueId> = BTreeMap::new();
    let scan_slice = |insts: &[InstId], found: &mut BTreeMap<u32, ValueId>| {
        for &iid in insts.iter().rev() {
            if found.len() >= arr_len as usize {
                break;
            }
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            if let Op::StoreElem { arr, idx, val, .. } = &inst.op
                && arr_aliases.contains(arr)
                && let Some(k) = const_u32_of(module, *idx)
                && k < arr_len
            {
                found.entry(k).or_insert(*val);
            }
        }
    };

    if let Some(bb) = module.block(call_block) {
        let end = call_pos.min(bb.insts.len());
        scan_slice(&bb.insts[..end], &mut found);
    }
    if found.len() < arr_len as usize {
        let mut visited = BTreeSet::new();
        visited.insert(call_block);
        let mut cur = dom.idom(call_block);
        while let Some(db) = cur {
            if !visited.insert(db) {
                break;
            }
            if let Some(dbb) = module.block(db) {
                scan_slice(&dbb.insts, &mut found);
            }
            if found.len() >= arr_len as usize {
                break;
            }
            cur = dom.idom(db);
        }
    }
    found
}

fn is_static_array_ty(module: &Module, ty: &Ty) -> bool {
    match ty {
        Ty::Static(StaticTy::Reference(cid)) => module
            .class(*cid)
            .is_some_and(|cls| sym_str(module, cls.descriptor).starts_with('[')),
        _ => false,
    }
}

fn is_static_array_carrier_val(module: &Module, start: ValueId) -> bool {
    let mut work = vec![start];
    let mut visited = BTreeSet::new();
    while let Some(v) = work.pop() {
        let root = peel_static_carriers(module, v);
        for cand in [v, root] {
            if !visited.insert(cand) {
                continue;
            }
            if let Some(val) = module.value(cand) {
                if is_static_array_ty(module, &val.ty) {
                    return true;
                }
                if let ValueDef::Inst(iid) = val.def
                    && let Some(inst) = module.inst(iid)
                {
                    match &inst.op {
                        Op::NewArray { .. } | Op::AllocArray { .. } => return true,
                        Op::Phi { entries } if visited.len() < 32 => {
                            for entry in entries {
                                work.push(entry.value);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    false
}

fn callee_tail_param_is_static_array(
    module: &Module,
    call_op: &Op,
    raw_args_len: usize,
    split: usize,
) -> bool {
    let (callee, explicit_len) = match call_op {
        Op::CallVirt { callee, args, .. } => (*callee, args.len()),
        Op::CallStatic { callee, args } => {
            let non_static = module
                .func(*callee)
                .is_some_and(|fd| !fd.modifiers.contains(Modifiers::STATIC));
            let exp = args.len().saturating_sub(usize::from(non_static));
            (*callee, exp)
        }
        _ => return false,
    };
    let Some(cfd) = module.func(callee) else {
        return false;
    };
    let skipped_explicit = explicit_len.saturating_sub(raw_args_len);
    let explicit_idx = skipped_explicit + split;
    let implicit = usize::from(!cfd.modifiers.contains(Modifiers::STATIC));
    let full_idx = implicit + explicit_idx;
    if let Some(&pvid) = cfd.params.get(full_idx)
        && let Some(pval) = module.value(pvid)
        && is_static_array_ty(module, &pval.ty)
    {
        return true;
    }
    cfd.sig
        .as_ref()
        .and_then(|s| {
            let sig_idx = if s.param_tys.len() >= cfd.params.len() && !cfd.params.is_empty() {
                full_idx
            } else if s.param_tys.len() > explicit_idx {
                if implicit == 1 && s.param_tys.first().is_some_and(|ty| {
                    matches!(ty, Ty::Static(StaticTy::Reference(rc)) if *rc == cfd.class_id)
                }) {
                    full_idx
                } else {
                    explicit_idx
                }
            } else {
                full_idx
            };
            s.param_tys.get(sig_idx)
        })
        .is_some_and(|ty| is_static_array_ty(module, ty))
}

fn resolve_dynamic_module_specifier(
    dyn_records: &[(ClassId, Vec<String>)],
    raw_spec: &str,
) -> Vec<ClassId> {
    let mut spec_keys = Vec::new();
    push_normalized_path_keys(raw_spec, &mut spec_keys);
    if spec_keys.is_empty() {
        return Vec::new();
    }

    let mut exact = Vec::new();
    for &(cid, ref rec_keys) in dyn_records {
        if rec_keys
            .iter()
            .any(|rk| spec_keys.iter().any(|sk| rk == sk))
        {
            exact.push(cid);
        }
    }
    if !exact.is_empty() {
        return exact;
    }

    let mut suffix = Vec::new();
    for &(cid, ref rec_keys) in dyn_records {
        let matched = rec_keys.iter().any(|rk| {
            rk != "_GLOBAL"
                && spec_keys.iter().any(|sk| {
                    (rk.len() > sk.len()
                        && rk.ends_with(sk.as_str())
                        && rk.as_bytes().get(rk.len() - sk.len() - 1) == Some(&b'/'))
                        || (sk.len() > rk.len()
                            && sk.ends_with(rk.as_str())
                            && sk.as_bytes().get(sk.len() - rk.len() - 1) == Some(&b'/'))
                })
        });
        if matched {
            suffix.push(cid);
        }
    }
    suffix
}

fn resolve_unique_dynamic_export_func(
    module: &Module,
    links: &ModuleLinkTable,
    cids: &[ClassId],
    fn_name: &str,
) -> Option<FuncId> {
    let mut found = Vec::new();
    let fn_sym_opt = module.sym.get(fn_name);
    let default_sym_opt = module.sym.get("default");

    for &cid in cids {
        // 1. Direct ESM export table (`local_exports`, `indirect_exports`, `export *`).
        if let Some(fn_sym) = fn_sym_opt
            && let Some(slots) = links.namespace_exports(cid).and_then(|m| m.get(&fn_sym))
        {
            for &sr in slots {
                for &(_, stored_val) in links.stored_values(sr) {
                    if let Some(tfid) = peel_callable_func(module, stored_val) {
                        push_unique_fid(&mut found, tfid);
                    }
                }
            }
        }

        // 2. `export default { fnName: ... }` property bag on default export slot.
        if found.is_empty()
            && fn_name != "default"
            && let (Some(def_sym), Some(fn_sym)) = (default_sym_opt, fn_sym_opt)
            && let Some(slots) = links.namespace_exports(cid).and_then(|m| m.get(&def_sym))
        {
            for &sr in slots {
                for &(store_fid, stored_val) in links.stored_values(sr) {
                    if let Some(tfid) =
                        resolve_object_prop_callable(module, store_fid, stored_val, fn_sym)
                    {
                        push_unique_fid(&mut found, tfid);
                    }
                }
            }
        }

        // 3. CJS `exports.fnName = ...` / top-level global store / named method in `cid`.
        if found.is_empty()
            && let Some(cls) = module.class(cid)
        {
            if let Some(fn_sym) = fn_sym_opt {
                for &mfid in &cls.methods {
                    let Some(mfd) = module.func(mfid) else {
                        continue;
                    };
                    if mfd.dialect != Dialect::DynamicEcma {
                        continue;
                    }
                    for &b in &mfd.blocks {
                        let Some(bb) = module.block(b) else { continue };
                        for &iid in &bb.insts {
                            let Some(inst) = module.inst(iid) else {
                                continue;
                            };
                            match &inst.op {
                                Op::StoreProp { name, value, .. }
                                | Op::StoreOwnPropName { name, value, .. }
                                | Op::DefineMethod {
                                    name, func: value, ..
                                } if *name == fn_sym => {
                                    if let Some(tfid) = peel_callable_func(module, *value) {
                                        push_unique_fid(&mut found, tfid);
                                    }
                                }
                                Op::StoreGlobal { name, value }
                                | Op::StoreGlobalRecord { name, value, .. }
                                | Op::TryStoreGlobal { name, value }
                                    if *name == fn_sym =>
                                {
                                    if let Some(tfid) = peel_callable_func(module, *value) {
                                        push_unique_fid(&mut found, tfid);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            if found.is_empty() && fn_name != "func_main_0" {
                for &mfid in &cls.methods {
                    let Some(mfd) = module.func(mfid) else {
                        continue;
                    };
                    if mfd.dialect != Dialect::DynamicEcma
                        || mfd.is_bodyless()
                        || mfd.role != FuncRole::Normal
                    {
                        continue;
                    }
                    let raw = sym_str(module, mfd.name);
                    let leaf = raw.rsplit(['#', '.']).next().unwrap_or(raw);
                    if leaf == fn_name {
                        push_unique_fid(&mut found, mfid);
                    }
                }
            }
        }
    }

    match found.as_slice() {
        [only] if module.func(*only).is_some_and(|fd| !fd.is_bodyless()) => Some(*only),
        _ => None,
    }
}

fn resolve_object_prop_callable(
    module: &Module,
    owner_fid: FuncId,
    obj_val: ValueId,
    prop_sym: Sym,
) -> Option<FuncId> {
    let root = peel_movs(module, obj_val);
    let ValueDef::Inst(alloc_iid) = module.value(root)?.def else {
        return None;
    };
    let Op::AllocObject { shape } = &module.inst(alloc_iid)?.op else {
        return None;
    };
    if let Some(ConstView::ObjectLiteral(entries)) = module.consts.get(*shape) {
        for entry in entries {
            if matches!(module.consts.get(entry.key), Some(ConstView::String(s)) if s == prop_sym)
                && let Some(ConstView::MethodRef { func, .. }) = module.consts.get(entry.value)
            {
                return Some(func);
            }
        }
    }
    let fd = module.func(owner_fid)?;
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
                } if *name == prop_sym && peel_movs(module, *object) == root => {
                    if let Some(tfid) = peel_callable_func(module, *value) {
                        return Some(tfid);
                    }
                }
                _ => {}
            }
        }
    }
    None
}

// ── Dynamic 1.1 → Static 1.2 Planning ─────────────────────────────────────────

fn plan_dynamic_func_rewrites(
    module: &Module,
    links: &ModuleLinkTable,
    caller_fid: FuncId,
    fd: &FunctionData,
    out: &mut Vec<DynSiteRewrite>,
) {
    let caller_cid = links.func_class(caller_fid).unwrap_or(fd.class_id);
    let esm_opt = module
        .class_module_record(caller_cid)
        .and_then(|rec| match &rec.kind {
            ModuleRecordKind::Esm(esm) => Some(esm),
            _ => None,
        });

    let regular_imports: Vec<(Sym, Sym)> = match esm_opt {
        Some(esm) => esm
            .imports
            .iter()
            .filter_map(|imp| match imp {
                ImportDecl::Regular {
                    import_name,
                    module_request,
                    ..
                } => Some((*import_name, *module_request)),
                ImportDecl::Namespace { .. } => None,
            })
            .collect(),
        None => Vec::new(),
    };

    let mut new_callees: BTreeSet<ValueId> = BTreeSet::new();
    for &b in &fd.blocks {
        let Some(bb) = module.block(b) else { continue };
        for &iid in &bb.insts {
            if let Some(Op::Call {
                callee,
                kind: CallKind::New | CallKind::NewSpread,
                ..
            }) = module.inst(iid).map(|i| &i.op)
            {
                new_callees.insert(*callee);
                new_callees.insert(peel_movs(module, *callee));
            }
        }
    }
    // Also detect indirect `StoreModuleVar` / local `LoadModuleVar` `new` invocations in `fd`.
    let mut local_slot_vals: BTreeMap<u32, ValueId> = BTreeMap::new();
    for &b in &fd.blocks {
        let Some(bb) = module.block(b) else { continue };
        for &iid in &bb.insts {
            if let Some(Op::StoreModuleVar { index, value }) = module.inst(iid).map(|i| &i.op) {
                local_slot_vals.insert(*index, peel_movs(module, *value));
            }
        }
    }

    let is_used_with_new = |res_opt: Option<ValueId>| -> bool {
        let Some(res) = res_opt else { return false };
        if new_callees.contains(&res) {
            return true;
        }
        local_slot_vals.values().any(|&sv| sv == res)
    };

    for &b in &fd.blocks {
        let Some(bb) = module.block(b) else { continue };
        for &iid in &bb.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::LoadModuleVar { index, kind } if !kind.is_local() => {
                    let has_dyn_target =
                        links.external_load(caller_cid, *index).is_some_and(|ext| {
                            !ext.slots.is_empty() || !ext.namespace_classes.is_empty()
                        });
                    if has_dyn_target {
                        continue;
                    }
                    let Some(&(import_sym, req_sym)) = regular_imports.get(*index as usize) else {
                        continue;
                    };
                    let import_name = sym_str(module, import_sym);
                    let spec = sym_str(module, req_sym);
                    if let Some(rw_kind) = resolve_static_target_for_import(
                        module,
                        links,
                        spec,
                        Some(import_name),
                        is_used_with_new(inst.result),
                    ) {
                        out.push(DynSiteRewrite {
                            block: b,
                            site_inst: iid,
                            result_val: inst.result,
                            kind: rw_kind,
                        });
                    }
                }
                Op::GetModuleNamespace { index } => {
                    if links.namespace_target(caller_cid, *index).is_some() {
                        continue;
                    }
                    let Some(esm) = esm_opt else { continue };
                    let Some(req) = esm.module_requests.get(*index as usize) else {
                        continue;
                    };
                    let spec = sym_str(module, req.specifier);
                    if let Some(rw_kind) =
                        resolve_static_target_for_import(module, links, spec, None, false)
                    {
                        out.push(DynSiteRewrite {
                            block: b,
                            site_inst: iid,
                            result_val: inst.result,
                            kind: rw_kind,
                        });
                    }
                }
                Op::Call {
                    callee,
                    args,
                    kind: CallKind::Direct | CallKind::Dynamic,
                    ..
                } => {
                    let Some((api_kind, spec, opt_fn_name)) =
                        classify_dynamic_static_lookup_call(module, *callee, args)
                    else {
                        continue;
                    };
                    let rw_opt = match api_kind {
                        DynLookupApi::GetFunction => {
                            let Some(fn_name) = opt_fn_name else {
                                continue;
                            };
                            resolve_static_target_for_import(
                                module,
                                links,
                                &spec,
                                Some(&fn_name),
                                false,
                            )
                        }
                        DynLookupApi::GetClassOrModule => resolve_static_target_for_import(
                            module,
                            links,
                            &spec,
                            None,
                            is_used_with_new(inst.result),
                        ),
                    };
                    if let Some(rw_kind) = rw_opt {
                        out.push(DynSiteRewrite {
                            block: b,
                            site_inst: iid,
                            result_val: inst.result,
                            kind: rw_kind,
                        });
                    }
                }
                _ => {}
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DynLookupApi {
    GetClassOrModule,
    GetFunction,
}

fn classify_dynamic_static_lookup_call(
    module: &Module,
    callee: ValueId,
    args: &[ValueId],
) -> Option<(DynLookupApi, String, Option<String>)> {
    let spec = const_string_of(module, *args.first()?)?;
    let pcal = peel_movs(module, callee);
    let ValueDef::Inst(ciid) = module.value(pcal)?.def else {
        return None;
    };
    match &module.inst(ciid)?.op {
        Op::TryGetGlobal { name, .. } => {
            let g = sym_str(module, *name);
            if matches!(g, "requireNapi" | "__ets_getClass") {
                return Some((DynLookupApi::GetClassOrModule, spec, None));
            }
            None
        }
        Op::LoadProp { object, name } => {
            let mname = sym_str(module, *name);
            if is_global_obj_val(module, *object)
                && matches!(mname, "requireNapi" | "__ets_getClass")
            {
                return Some((DynLookupApi::GetClassOrModule, spec, None));
            }
            let base_name = resolve_global_ident(module, *object)?;
            if !matches!(base_name, "Panda" | "ETSRuntime" | "globalThis") {
                return None;
            }
            match mname {
                "getClass" | "loadModule" | "getModule" | "requireNapi" => {
                    Some((DynLookupApi::GetClassOrModule, spec, None))
                }
                "getFunction" => {
                    let fn_name = args.get(1).and_then(|&v| const_string_of(module, v));
                    Some((DynLookupApi::GetFunction, spec, fn_name))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn resolve_static_target_for_import(
    module: &Module,
    links: &ModuleLinkTable,
    raw_spec: &str,
    import_name: Option<&str>,
    prefer_ctor: bool,
) -> Option<DynSiteRewriteKind> {
    let trimmed = raw_spec.trim();
    if trimmed.is_empty() {
        return None;
    }

    let (global_cids, direct_cls_opt, pkg_classes) =
        resolve_static_classes_for_specifier(module, links, trimmed);

    match import_name {
        Some(imp) if !matches!(imp, "default" | "*") => {
            // 1. Named static function on `ETSGLOBAL`: require an unambiguous match across
            //    all candidate `ETSGLOBAL` classes (`[only_fid]`) rather than silently binding
            //    an arbitrary first match when multiple packages export `imp`.
            let mut matched_fids = Vec::new();
            for &gcid in &global_cids {
                if let Some(sfid) = find_static_method_on_class(module, gcid, imp) {
                    push_unique_fid(&mut matched_fids, sfid);
                }
            }
            match matched_fids.as_slice() {
                [only_fid] => {
                    return Some(DynSiteRewriteKind::DirectFunc {
                        static_fid: *only_fid,
                    });
                }
                [_, _, ..] => return None,
                [] => {}
            }
            if let Some(dcid) = direct_cls_opt {
                if let Some(sfid) = find_static_method_on_class(module, dcid, imp) {
                    return Some(DynSiteRewriteKind::DirectFunc { static_fid: sfid });
                }
                if static_class_short_name(module, dcid).as_deref() == Some(imp) {
                    return build_static_class_binding(module, dcid, prefer_ctor);
                }
            }
            // 2. Named static class inside the resolved static package (`L<pkg>/<imp>;`):
            //    require an unambiguous single class match.
            let mut matched_cids = Vec::new();
            for &pcid in &pkg_classes {
                if static_class_short_name(module, pcid).as_deref() == Some(imp)
                    && !matched_cids.contains(&pcid)
                {
                    matched_cids.push(pcid);
                }
            }
            match matched_cids.as_slice() {
                [only_cid] => build_static_class_binding(module, *only_cid, prefer_ctor),
                _ => None,
            }
        }
        _ => {
            // Namespace / default / `Panda.getClass(...)` binding.
            if let Some(dcid) = direct_cls_opt
                && !global_cids.contains(&dcid)
            {
                return build_static_class_binding(module, dcid, prefer_ctor);
            }
            let mut static_methods: BTreeMap<String, Option<FuncId>> = BTreeMap::new();
            for &gcid in &global_cids {
                let mut cls_methods = BTreeMap::new();
                collect_class_static_methods(module, gcid, &mut cls_methods);
                for (mname, mfid) in cls_methods {
                    match static_methods.get_mut(&mname) {
                        None => {
                            static_methods.insert(mname, Some(mfid));
                        }
                        Some(slot) => {
                            if *slot != Some(mfid) {
                                *slot = None;
                            }
                        }
                    }
                }
            }
            let unambiguous_methods: BTreeMap<String, FuncId> = static_methods
                .into_iter()
                .filter_map(|(k, v)| v.map(|fid| (k, fid)))
                .collect();
            if !unambiguous_methods.is_empty() {
                return Some(DynSiteRewriteKind::NamespaceObj {
                    static_methods: unambiguous_methods,
                });
            }
            if let [only_cls] = pkg_classes.as_slice() {
                return build_static_class_binding(module, *only_cls, prefer_ctor);
            }
            None
        }
    }
}

fn build_static_class_binding(
    module: &Module,
    static_cid: ClassId,
    prefer_ctor: bool,
) -> Option<DynSiteRewriteKind> {
    let cls = module.class(static_cid)?;
    if cls.is_external() {
        return None;
    }
    let mut static_methods = BTreeMap::new();
    collect_class_static_methods(module, static_cid, &mut static_methods);
    let (ctor_fid, inst_methods) = collect_class_ctor_and_instance_methods(module, static_cid);

    if (prefer_ctor || static_methods.is_empty())
        && (ctor_fid.is_some() || !inst_methods.is_empty())
    {
        return Some(DynSiteRewriteKind::ClassCtor {
            static_cid,
            ctor_fid,
            inst_methods,
            static_methods,
        });
    }
    if !static_methods.is_empty() {
        return Some(DynSiteRewriteKind::NamespaceObj { static_methods });
    }
    None
}

fn resolve_static_classes_for_specifier(
    module: &Module,
    links: &ModuleLinkTable,
    raw_spec: &str,
) -> (Vec<ClassId>, Option<ClassId>, Vec<ClassId>) {
    let link_globals = links.static_global_classes_for_path(module, raw_spec);
    let direct_cls = links
        .static_class_by_descriptor(raw_spec)
        .filter(|&cid| module.class(cid).is_some_and(|c| !c.is_external()));

    let mut spec_keys = Vec::new();
    push_normalized_path_keys(raw_spec, &mut spec_keys);

    let mut exact_globals = link_globals;
    let mut suffix_globals = Vec::new();
    let mut exact_pkg_classes = Vec::new();
    let mut suffix_pkg_classes = Vec::new();

    for (ci, cls) in module.classes.iter().enumerate() {
        if cls.is_external() || cls.role.is_metadata() || !is_static_class(module, cls) {
            continue;
        }
        let cid = ClassId::new(ci as u32);
        let desc =
            OhmUrl::peel_ohmurl_path(OhmUrl::strip_descriptor(sym_str(module, cls.descriptor)));
        let is_etsglobal = desc == "ETSGLOBAL" || desc.ends_with("/ETSGLOBAL");
        let pkg_stem = if desc == "ETSGLOBAL" {
            ""
        } else if let Some(p) = desc.strip_suffix("/ETSGLOBAL") {
            p
        } else {
            desc.rsplit_once('/').map_or("", |(p, _)| p)
        };

        let mut pkg_exact = false;
        let mut pkg_suffix = false;
        if !pkg_stem.is_empty() {
            let pkg_norm = pkg_stem.trim_start_matches('/');
            pkg_exact = spec_keys.iter().any(|sk| pkg_norm == sk);
            if !pkg_exact {
                pkg_suffix = spec_keys.iter().any(|sk| {
                    (pkg_norm.len() > sk.len()
                        && pkg_norm.ends_with(sk.as_str())
                        && pkg_norm.as_bytes().get(pkg_norm.len() - sk.len() - 1) == Some(&b'/'))
                        || (sk.len() > pkg_norm.len()
                            && sk.ends_with(pkg_norm)
                            && sk.as_bytes().get(sk.len() - pkg_norm.len() - 1) == Some(&b'/'))
                });
            }
        }

        if is_etsglobal {
            if pkg_exact {
                if !exact_globals.contains(&cid) {
                    exact_globals.push(cid);
                }
            } else if pkg_suffix && !suffix_globals.contains(&cid) {
                suffix_globals.push(cid);
            }
        } else if cls.role == ClassRole::Normal {
            let desc_norm = desc.trim_start_matches('/');
            let direct_exact = spec_keys.iter().any(|sk| desc_norm == sk);
            let direct_suffix = !direct_exact
                && spec_keys.iter().any(|sk| {
                    desc_norm.len() > sk.len()
                        && desc_norm.ends_with(sk.as_str())
                        && desc_norm.as_bytes().get(desc_norm.len() - sk.len() - 1) == Some(&b'/')
                });
            if pkg_exact || direct_exact {
                if !exact_pkg_classes.contains(&cid) {
                    exact_pkg_classes.push(cid);
                }
            } else if (pkg_suffix || direct_suffix) && !suffix_pkg_classes.contains(&cid) {
                suffix_pkg_classes.push(cid);
            }
        }
    }

    let global_cids = if !exact_globals.is_empty() {
        exact_globals
    } else {
        suffix_globals
    };
    let pkg_classes = if !exact_pkg_classes.is_empty() {
        exact_pkg_classes
    } else {
        suffix_pkg_classes
    };

    let resolved_direct = direct_cls.or_else(|| {
        if global_cids.is_empty() && pkg_classes.len() == 1 {
            Some(pkg_classes[0])
        } else {
            None
        }
    });

    (global_cids, resolved_direct, pkg_classes)
}

fn is_exportable_static_member_name(short: &str) -> bool {
    !short.is_empty()
        && !short.contains("%%")
        && !short.starts_with("lambda$invoke$")
        && !short.contains("$lambda$")
        && !is_synthesized_bridge_name(short)
        && !matches!(
            short,
            "<cctor>" | "_cctor_" | "<ctor>" | "_ctor_" | "constructor" | "$init$_"
        )
}

fn find_static_method_on_class(module: &Module, cid: ClassId, method_name: &str) -> Option<FuncId> {
    if !is_exportable_static_member_name(method_name) {
        return None;
    }
    let cls = module.class(cid)?;
    for &mfid in &cls.methods {
        let Some(fd) = module.func(mfid) else {
            continue;
        };
        if fd.dialect != Dialect::StaticArkTS
            || !fd.modifiers.contains(Modifiers::STATIC)
            || fd.role != FuncRole::Normal
            || fd.kind == FunctionKind::Constructor
        {
            continue;
        }
        let raw = sym_str(module, fd.name);
        let short = raw.rsplit(['#', '.']).next().unwrap_or(raw);
        if short == method_name {
            return Some(mfid);
        }
    }
    None
}

fn collect_class_static_methods(module: &Module, cid: ClassId, out: &mut BTreeMap<String, FuncId>) {
    let Some(cls) = module.class(cid) else {
        return;
    };
    for &mfid in &cls.methods {
        let Some(fd) = module.func(mfid) else {
            continue;
        };
        if fd.dialect != Dialect::StaticArkTS
            || !fd.modifiers.contains(Modifiers::STATIC)
            || fd.role != FuncRole::Normal
            || fd.kind == FunctionKind::Constructor
        {
            continue;
        }
        let raw = sym_str(module, fd.name);
        let short = raw.rsplit(['#', '.']).next().unwrap_or(raw);
        if is_exportable_static_member_name(short) {
            out.entry(short.to_owned()).or_insert(mfid);
        }
    }
}

fn collect_class_ctor_and_instance_methods(
    module: &Module,
    cid: ClassId,
) -> (Option<FuncId>, BTreeMap<String, FuncId>) {
    let mut ctor = None;
    let mut methods = BTreeMap::new();
    let Some(cls) = module.class(cid) else {
        return (None, methods);
    };
    for &mfid in &cls.methods {
        let Some(fd) = module.func(mfid) else {
            continue;
        };
        if fd.dialect != Dialect::StaticArkTS || fd.modifiers.contains(Modifiers::STATIC) {
            continue;
        }
        let raw = sym_str(module, fd.name);
        let short = raw.rsplit(['#', '.']).next().unwrap_or(raw);
        if fd.kind == FunctionKind::Constructor
            || matches!(short, "<ctor>" | "_ctor_" | "constructor")
        {
            if !fd.is_bodyless() && ctor.is_none() {
                ctor = Some(mfid);
            }
        } else if is_exportable_static_member_name(short) {
            methods.entry(short.to_owned()).or_insert(mfid);
        }
    }
    (ctor, methods)
}

fn static_class_short_name(module: &Module, cid: ClassId) -> Option<String> {
    let cls = module.class(cid)?;
    let desc = OhmUrl::peel_ohmurl_path(OhmUrl::strip_descriptor(sym_str(module, cls.descriptor)));
    let leaf = desc.rsplit(['/', '.', '$']).next().unwrap_or(desc);
    if !leaf.is_empty() {
        return Some(leaf.to_owned());
    }
    let name = OhmUrl::strip_descriptor(sym_str(module, cls.name));
    let nleaf = name.rsplit(['/', '.', '$']).next().unwrap_or(name);
    (!nleaf.is_empty()).then(|| nleaf.to_owned())
}

// ── Plan Application (In-Place Mutation) ─────────────────────────────────────

fn apply_interop_plan(module: &mut Module, plan: InteropPlan) {
    let mut spliced_before: BTreeMap<BlockId, Vec<(InstId, Vec<InstId>)>> = BTreeMap::new();
    let mut spliced_after: BTreeMap<BlockId, Vec<(InstId, Vec<InstId>)>> = BTreeMap::new();

    // 1. Apply Static 1.2 → Dynamic 1.1 `Op::CallStatic` rewrites.
    for rw in plan.static_calls {
        let mut final_args = Vec::with_capacity(rw.args.len());
        let mut pre_insts = Vec::new();
        for arg in rw.args {
            match arg {
                UnpackedArg::Direct(v) => final_args.push(v),
                UnpackedArg::LoadArrayElem {
                    arr,
                    index,
                    elem_ty,
                    result_ty,
                } => {
                    let idx_cid = module.consts.push(Const::Int32(index));
                    let idx_val = alloc_detached_val_typed(
                        module,
                        rw.block,
                        Op::LoadConst(idx_cid),
                        Ty::Static(StaticTy::I32),
                        &mut pre_insts,
                    );
                    let elem_val = alloc_detached_val_typed(
                        module,
                        rw.block,
                        Op::LoadElem {
                            arr,
                            idx: idx_val,
                            elem_ty,
                        },
                        result_ty,
                        &mut pre_insts,
                    );
                    final_args.push(elem_val);
                }
            }
        }
        if !pre_insts.is_empty() {
            spliced_before
                .entry(rw.block)
                .or_default()
                .push((rw.call_inst, pre_insts));
        }
        if let Some(inst) = module.inst_mut(rw.call_inst) {
            inst.op = Op::CallStatic {
                callee: rw.target_fid,
                args: final_args.into_boxed_slice(),
            };
        }
    }

    // 2. Apply Dynamic 1.1 → Static 1.2 import / `Panda.getClass` rewrites.
    if !plan.dyn_sites.is_empty() {
        let host_cid = select_dynamic_bridge_host_class(module);
        let mut static_fn_tramps: BTreeMap<FuncId, (FuncId, u16)> = BTreeMap::new();
        let mut inst_fn_tramps: BTreeMap<FuncId, FuncId> = BTreeMap::new();
        let mut ctor_tramps: BTreeMap<ClassId, (FuncId, u16)> = BTreeMap::new();

        for rw in plan.dyn_sites {
            match rw.kind {
                DynSiteRewriteKind::DirectFunc { static_fid } => {
                    let (tramp_fid, arity) = ensure_static_fn_trampoline(
                        module,
                        host_cid,
                        static_fid,
                        &mut static_fn_tramps,
                    );
                    if let Some(inst) = module.inst_mut(rw.site_inst) {
                        inst.op = Op::DefineFunc {
                            env: EnvBase::Current,
                            body: tramp_fid,
                            captures: Vec::new(),
                            length: arity,
                        };
                    }
                }
                DynSiteRewriteKind::NamespaceObj { static_methods } => {
                    let shape = build_trampoline_object_shape(
                        module,
                        host_cid,
                        &static_methods,
                        &mut static_fn_tramps,
                    );
                    if let Some(inst) = module.inst_mut(rw.site_inst) {
                        inst.op = Op::AllocObject { shape };
                    }
                }
                DynSiteRewriteKind::ClassCtor {
                    static_cid,
                    ctor_fid,
                    inst_methods,
                    static_methods,
                } => {
                    let (ctor_tramp, ctor_arity) = ensure_class_ctor_trampoline(
                        module,
                        host_cid,
                        static_cid,
                        ctor_fid,
                        &inst_methods,
                        &mut ctor_tramps,
                        &mut inst_fn_tramps,
                    );
                    if let Some(inst) = module.inst_mut(rw.site_inst) {
                        inst.op = Op::DefineFunc {
                            env: EnvBase::Current,
                            body: ctor_tramp,
                            captures: Vec::new(),
                            length: ctor_arity,
                        };
                    }
                    if !static_methods.is_empty()
                        && let Some(cls_fn_val) = rw.result_val
                    {
                        let mut post_insts = Vec::new();
                        for (mname, sfid) in static_methods {
                            let (tramp_fid, arity) = ensure_static_fn_trampoline(
                                module,
                                host_cid,
                                sfid,
                                &mut static_fn_tramps,
                            );
                            let fn_v = alloc_detached_val_typed(
                                module,
                                rw.block,
                                Op::DefineFunc {
                                    env: EnvBase::Current,
                                    body: tramp_fid,
                                    captures: Vec::new(),
                                    length: arity,
                                },
                                Ty::Any,
                                &mut post_insts,
                            );
                            let msym = module.sym.intern(&mname);
                            let _ = alloc_detached_void(
                                module,
                                rw.block,
                                Op::StoreProp {
                                    object: cls_fn_val,
                                    name: msym,
                                    value: fn_v,
                                },
                                &mut post_insts,
                            );
                        }
                        if !post_insts.is_empty() {
                            spliced_after
                                .entry(rw.block)
                                .or_default()
                                .push((rw.site_inst, post_insts));
                        }
                    }
                }
            }
        }
    }

    for (bid, entries) in spliced_before {
        for (anchor_iid, insts) in entries {
            if let Some(bb) = module.block_mut(bid)
                && let Some(pos) = bb.insts.iter().position(|&x| x == anchor_iid)
            {
                bb.insts.splice(pos..pos, insts);
            }
        }
    }
    for (bid, entries) in spliced_after {
        for (anchor_iid, insts) in entries {
            if let Some(bb) = module.block_mut(bid)
                && let Some(pos) = bb.insts.iter().position(|&x| x == anchor_iid)
            {
                bb.insts.splice((pos + 1)..(pos + 1), insts);
            }
        }
    }
}

fn select_dynamic_bridge_host_class(module: &mut Module) -> ClassId {
    for (ci, cls) in module.classes.iter().enumerate() {
        if cls.role == ClassRole::Global && !is_static_class(module, cls) {
            return ClassId::new(ci as u32);
        }
    }
    for (ci, cls) in module.classes.iter().enumerate() {
        if !cls.role.is_metadata() && !is_static_class(module, cls) {
            return ClassId::new(ci as u32);
        }
    }
    let dsym = module.sym.intern("L_GLOBAL;");
    let nsym = module.sym.intern("_GLOBAL");
    let cid = ClassId::new(module.classes.len() as u32);
    let mut gcls = ClassData::new(dsym, nsym);
    gcls.role = ClassRole::Global;
    module.classes.push(gcls);
    cid
}

fn static_explicit_arity(fd: &FunctionData) -> usize {
    let implicit = usize::from(!fd.modifiers.contains(Modifiers::STATIC));
    if !fd.params.is_empty() {
        fd.params.len().saturating_sub(implicit)
    } else if let Some(sig) = &fd.sig {
        sig.param_tys.len().saturating_sub(implicit)
    } else {
        0
    }
}

fn ensure_static_fn_trampoline(
    module: &mut Module,
    host_cid: ClassId,
    static_fid: FuncId,
    cache: &mut BTreeMap<FuncId, (FuncId, u16)>,
) -> (FuncId, u16) {
    if let Some(&cached) = cache.get(&static_fid) {
        return cached;
    }
    let (explicit_arity, ret_ty) = module.func(static_fid).map_or((0, Ty::Any), |fd| {
        let rty = fd
            .sig
            .as_ref()
            .and_then(|s| s.return_ty.clone())
            .unwrap_or(Ty::Any);
        (static_explicit_arity(fd), rty)
    });
    let arity_u16 = u16::try_from(explicit_arity).unwrap_or(0);
    let fname = module
        .sym
        .intern(&format!("{STATIC_BRIDGE_PREFIX}{}", static_fid.index()));

    let (tramp_fid, bid, params) =
        alloc_dynamic_trampoline_func(module, host_cid, fname, 3 + explicit_arity);
    let call_args: Box<[ValueId]> = params[3..].to_vec().into_boxed_slice();
    let mut body = Vec::with_capacity(2);
    let is_void = matches!(ret_ty, Ty::Static(StaticTy::Void));
    let res = alloc_detached_val_typed(
        module,
        bid,
        Op::CallStatic {
            callee: static_fid,
            args: call_args,
        },
        ret_ty,
        &mut body,
    );
    let ret_val = (!is_void).then_some(res);
    let _ = alloc_detached_void(module, bid, Op::Return { value: ret_val }, &mut body);
    if let Some(bb) = module.block_mut(bid) {
        bb.insts = body;
    }

    let entry = (tramp_fid, arity_u16);
    cache.insert(static_fid, entry);
    entry
}

fn ensure_inst_method_trampoline(
    module: &mut Module,
    host_cid: ClassId,
    static_fid: FuncId,
    cache: &mut BTreeMap<FuncId, FuncId>,
) -> FuncId {
    if let Some(&cached) = cache.get(&static_fid) {
        return cached;
    }
    let (explicit_arity, is_non_virt, self_ty, ret_ty) =
        module
            .func(static_fid)
            .map_or((0, false, Ty::Any, Ty::Any), |fd| {
                let non_virt = fd.modifiers.contains(Modifiers::PRIVATE)
                    || fd.kind == FunctionKind::Constructor;
                let sty = Ty::Static(StaticTy::Reference(fd.class_id));
                let rty = fd
                    .sig
                    .as_ref()
                    .and_then(|s| s.return_ty.clone())
                    .unwrap_or(Ty::Any);
                (static_explicit_arity(fd), non_virt, sty, rty)
            });
    let self_sym = module.sym.intern(STATIC_SELF_PROP);
    let fname = module.sym.intern(&format!(
        "{STATIC_INST_BRIDGE_PREFIX}{}",
        static_fid.index()
    ));
    let (tramp_fid, bid, params) =
        alloc_dynamic_trampoline_func(module, host_cid, fname, 3 + explicit_arity);
    let this_wrapper = params[2];

    let mut body = Vec::with_capacity(3);
    let raw_self = alloc_detached_val_typed(
        module,
        bid,
        Op::LoadProp {
            object: this_wrapper,
            name: self_sym,
        },
        self_ty,
        &mut body,
    );
    let call_op = if is_non_virt {
        let mut full = Vec::with_capacity(1 + explicit_arity);
        full.push(raw_self);
        full.extend_from_slice(&params[3..]);
        Op::CallStatic {
            callee: static_fid,
            args: full.into_boxed_slice(),
        }
    } else {
        Op::CallVirt {
            callee: static_fid,
            receiver: raw_self,
            args: params[3..].to_vec().into_boxed_slice(),
        }
    };
    let is_void = matches!(ret_ty, Ty::Static(StaticTy::Void));
    let res = alloc_detached_val_typed(module, bid, call_op, ret_ty, &mut body);
    let ret_val = (!is_void).then_some(res);
    let _ = alloc_detached_void(module, bid, Op::Return { value: ret_val }, &mut body);
    if let Some(bb) = module.block_mut(bid) {
        bb.insts = body;
    }

    cache.insert(static_fid, tramp_fid);
    tramp_fid
}

fn ensure_class_ctor_trampoline(
    module: &mut Module,
    host_cid: ClassId,
    static_cid: ClassId,
    ctor_fid: Option<FuncId>,
    inst_methods: &BTreeMap<String, FuncId>,
    ctor_cache: &mut BTreeMap<ClassId, (FuncId, u16)>,
    inst_cache: &mut BTreeMap<FuncId, FuncId>,
) -> (FuncId, u16) {
    if let Some(&cached) = ctor_cache.get(&static_cid) {
        return cached;
    }
    let mut entries = Vec::with_capacity(inst_methods.len());
    for (mname, &mfid) in inst_methods {
        let tramp = ensure_inst_method_trampoline(module, host_cid, mfid, inst_cache);
        let ksym = module.sym.intern(mname);
        let key = module.consts.push(Const::String(ksym));
        let val = module.consts.push(Const::MethodRef {
            func: tramp,
            kind: LitMethodKind::Method,
        });
        entries.push(ObjectEntry::new(key, val));
    }
    let inst_shape = module.consts.push_object(&entries);

    let ctor_arity = ctor_fid
        .and_then(|cf| module.func(cf))
        .map_or(0, static_explicit_arity);
    let arity_u16 = u16::try_from(ctor_arity).unwrap_or(0);
    let self_sym = module.sym.intern(STATIC_SELF_PROP);
    let fname = module.sym.intern(&format!(
        "{STATIC_CTOR_BRIDGE_PREFIX}{}",
        static_cid.index()
    ));
    let (tramp_fid, bid, params) =
        alloc_dynamic_trampoline_func(module, host_cid, fname, 3 + ctor_arity);

    let mut body = Vec::with_capacity(5);
    let raw_obj = alloc_detached_val_typed(
        module,
        bid,
        Op::NewObject { class: static_cid },
        Ty::Static(StaticTy::Reference(static_cid)),
        &mut body,
    );
    if let Some(cfid) = ctor_fid {
        let mut full = Vec::with_capacity(1 + ctor_arity);
        full.push(raw_obj);
        full.extend_from_slice(&params[3..]);
        let _ = alloc_detached_val_typed(
            module,
            bid,
            Op::CallStatic {
                callee: cfid,
                args: full.into_boxed_slice(),
            },
            Ty::Static(StaticTy::Void),
            &mut body,
        );
    }
    let wrapper = alloc_detached_val_typed(
        module,
        bid,
        Op::AllocObject { shape: inst_shape },
        Ty::Any,
        &mut body,
    );
    let _ = alloc_detached_void(
        module,
        bid,
        Op::StoreProp {
            object: wrapper,
            name: self_sym,
            value: raw_obj,
        },
        &mut body,
    );
    let _ = alloc_detached_void(
        module,
        bid,
        Op::Return {
            value: Some(wrapper),
        },
        &mut body,
    );
    if let Some(bb) = module.block_mut(bid) {
        bb.insts = body;
    }

    let entry = (tramp_fid, arity_u16);
    ctor_cache.insert(static_cid, entry);
    entry
}

fn build_trampoline_object_shape(
    module: &mut Module,
    host_cid: ClassId,
    static_methods: &BTreeMap<String, FuncId>,
    cache: &mut BTreeMap<FuncId, (FuncId, u16)>,
) -> ConstId {
    let mut entries = Vec::with_capacity(static_methods.len());
    for (mname, &sfid) in static_methods {
        let (tramp_fid, _) = ensure_static_fn_trampoline(module, host_cid, sfid, cache);
        let ksym = module.sym.intern(mname);
        let key = module.consts.push(Const::String(ksym));
        let val = module.consts.push(Const::MethodRef {
            func: tramp_fid,
            kind: LitMethodKind::Method,
        });
        entries.push(ObjectEntry::new(key, val));
    }
    module.consts.push_object(&entries)
}

fn alloc_dynamic_trampoline_func(
    module: &mut Module,
    host_cid: ClassId,
    name: Sym,
    total_params: usize,
) -> (FuncId, BlockId, Vec<ValueId>) {
    let fid = FuncId::new(module.functions.len() as u32);
    let mut fd = FunctionData::new(host_cid, name, FunctionKind::Function);
    fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
    let bid = BlockId::new(module.blocks.len() as u32);
    module.blocks.push(Block::default());
    fd.blocks.push(bid);

    let mut params = Vec::with_capacity(total_params);
    for idx in 0..total_params {
        let p_idx = u16::try_from(idx).unwrap_or(u16::MAX);
        let vid = ValueId::new(module.values.len() as u32);
        module.values.push(Value {
            def: ValueDef::Param(p_idx),
            ty: Ty::Any,
        });
        params.push(vid);
    }
    fd.params = params.clone();
    module.functions.push(fd);
    if let Some(cls) = module.classes.get_mut(host_cid.index()) {
        cls.methods.push(fid);
    }
    (fid, bid, params)
}

fn alloc_detached_val_typed(
    module: &mut Module,
    block: BlockId,
    op: Op,
    ty: Ty,
    out: &mut Vec<InstId>,
) -> ValueId {
    let iid = InstId::new(module.insts.len() as u32);
    let vid = ValueId::new(module.values.len() as u32);
    module.insts.push(Inst {
        op,
        result: Some(vid),
        block,
        loc: None,
    });
    module.values.push(Value {
        def: ValueDef::Inst(iid),
        ty,
    });
    out.push(iid);
    vid
}

fn alloc_detached_void(
    module: &mut Module,
    block: BlockId,
    op: Op,
    out: &mut Vec<InstId>,
) -> InstId {
    let iid = InstId::new(module.insts.len() as u32);
    module.insts.push(Inst {
        op,
        result: None,
        block,
        loc: None,
    });
    out.push(iid);
    iid
}

// ── Value & Path Normalization Helpers ────────────────────────────────────────

#[inline]
fn const_string_of(module: &Module, v: ValueId) -> Option<String> {
    const_str_with_policy(module, v, CarrierPolicy::STATIC_PASS_THROUGH).map(str::to_owned)
}

fn is_global_obj_val(module: &Module, v: ValueId) -> bool {
    let root = peel_movs(module, v);
    matches!(
        module.value(root).and_then(|val| match val.def {
            ValueDef::Inst(iid) => module.inst(iid).map(|i| &i.op),
            _ => None,
        }),
        Some(Op::LoadGlobalObject)
    )
}

fn resolve_global_ident(module: &Module, v: ValueId) -> Option<&str> {
    let root = peel_movs(module, v);
    let ValueDef::Inst(iid) = module.value(root)?.def else {
        return None;
    };
    match &module.inst(iid)?.op {
        Op::TryGetGlobal { name, .. } => module.sym.resolve(*name),
        Op::LoadProp { object, name } if is_global_obj_val(module, *object) => {
            module.sym.resolve(*name)
        }
        Op::LoadGlobalObject => Some("globalThis"),
        _ => None,
    }
}

fn is_static_class(module: &Module, cls: &ClassData) -> bool {
    let desc = sym_str(module, cls.descriptor);
    if desc == "LETSGLOBAL;" || desc.ends_with("/ETSGLOBAL;") {
        return true;
    }
    let mut saw_method = false;
    for &mfid in &cls.methods {
        if let Some(fd) = module.func(mfid)
            && fd.role != FuncRole::SyntheticHarness
        {
            saw_method = true;
            if fd.dialect == Dialect::StaticArkTS {
                return true;
            }
        }
    }
    !saw_method && module.dialect == Dialect::StaticArkTS
}

fn push_normalized_path_keys(raw: &str, out: &mut Vec<String>) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return;
    }
    let stripped = OhmUrl::strip_descriptor(trimmed);
    let peeled = OhmUrl::peel_ohmurl_path(stripped);
    let mut s = peeled.trim();
    while let Some(rest) = s
        .strip_prefix("./")
        .or_else(|| s.strip_prefix("../"))
        .or_else(|| s.strip_prefix('/'))
    {
        s = rest;
    }
    for ext in [".ets", ".ts", ".js", ".mjs", ".cjs"] {
        if let Some(stem) = s.strip_suffix(ext)
            && !stem.is_empty()
        {
            s = stem;
            break;
        }
    }
    if s.is_empty() {
        return;
    }
    let push_uniq = |out: &mut Vec<String>, k: String| {
        if !k.is_empty() && !out.contains(&k) {
            out.push(k);
        }
    };
    push_uniq(out, s.to_owned());
    if let Some(without_idx) = s.strip_suffix("/index") {
        push_uniq(out, without_idx.to_owned());
    }
    if s.contains('.') && !s.contains('/') {
        let slashed = s.replace('.', "/");
        push_uniq(out, slashed.clone());
        if let Some(without_idx) = slashed.strip_suffix("/index") {
            push_uniq(out, without_idx.to_owned());
        }
    }
}

#[inline]
fn push_unique_fid(vec: &mut Vec<FuncId>, fid: FuncId) {
    if !vec.contains(&fid) {
        vec.push(fid);
    }
}

fn unique_fid_of_map(map: &BTreeMap<String, Vec<FuncId>>, key: &str) -> Option<FuncId> {
    match map.get(key).map(Vec::as_slice) {
        Some([only]) => Some(*only),
        _ => None,
    }
}

#[inline]
fn sym_str(module: &Module, sym: Sym) -> &str {
    module.sym.resolve(sym).unwrap_or("")
}
