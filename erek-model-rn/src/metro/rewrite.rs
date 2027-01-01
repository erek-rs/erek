//! Iterative `_$$_REQUIRE` / `_$$_IMPORT_DEFAULT` / `_$$_IMPORT_ALL` / `__r`
//! and Babel interop (`_interopRequireDefault` / `_interopRequireWildcard` /
//! `importDefault` / `importAll`) rewriting and constant/closure extraction
//! helpers for [`super::recover_metro_modules`].

use std::collections::{BTreeMap, BTreeSet, HashMap};

use erek_ir::consts::{Const, ConstView};
use erek_ir::frame::FrameSlots;
use erek_ir::function::{FunctionData, Inst, Value, ValueDef};
use erek_ir::id::{ClassId, ConstId, FuncId, InstId, Sym, ValueId};
use erek_ir::module::{ImportDecl, Module, ModuleRecordKind};
use erek_ir::op::{CallKind, EnvBase, LexEnvKind, Op};
pub(crate) use erek_ir::query::peel_closure_func;
use erek_ir::query::{CarrierPolicy, const_id_of, const_id_of_with_policy, const_str, peel_movs};
use erek_ir::ty::Ty;

/// Maximum bounded loop iterations when peeling nested 1-arg Babel/Metro interop calls.
const MAX_INTEROP_PEEL_STEPS: usize = 8;

/// Category of a 1-arg Babel / Metro module-interop wrapper helper.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InteropWrapperKind {
    /// Default-export interop wrapper (`_interopRequireDefault`, `importDefault`).
    Default,
    /// Namespace/wildcard interop wrapper (`_interopRequireWildcard`, `importAll`).
    Wildcard,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MetroRole {
    GlobalObj,
    RequireFn,
    ImportDefaultFn,
    ImportAllFn,
    InteropDefaultFn,
    InteropWildcardFn,
    DepMap,
    DepTarget(u32),
    RewrittenRequire,
}

impl InteropWrapperKind {
    const fn into_metro_role(self) -> MetroRole {
        match self {
            Self::Default => MetroRole::InteropDefaultFn,
            Self::Wildcard => MetroRole::InteropWildcardFn,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum RewriteAction {
    Require(u32),
    ForwardValue(ValueId),
}

pub(super) fn rewrite_factory_requires(
    module: &mut Module,
    factory_fid: FuncId,
    subtree_fids: &[FuncId],
    dep_map: &BTreeMap<u32, u32>,
    interop_modules: &BTreeMap<u32, InteropWrapperKind>,
    interop_tables: &mut InteropLookupTables,
) -> usize {
    let subtree_set: BTreeSet<FuncId> = subtree_fids.iter().copied().collect();
    let mut env_slot_roles: BTreeMap<(u32, u16), MetroRole> = BTreeMap::new();
    let mut named_capture_roles: BTreeMap<(FuncId, Sym), MetroRole> = BTreeMap::new();
    let mut rewrites: Vec<(InstId, RewriteAction)> = Vec::new();
    let mut visited_funcs: BTreeSet<FuncId> = BTreeSet::new();
    let mut work: Vec<(FuncId, Vec<u32>)> = vec![(factory_fid, Vec::new())];
    {
        while let Some((fid, parent_chain)) = work.pop() {
            if !subtree_set.contains(&fid) || !visited_funcs.insert(fid) {
                continue;
            }
            let Some(fd) = module.func(fid) else {
                continue;
            };

            let mut roles: BTreeMap<ValueId, MetroRole> = BTreeMap::new();
            if fid == factory_fid {
                let h = FrameSlots::of(module, fd).formal_offset();
                if let Some(&v) = fd.params.get(h) {
                    roles.insert(v, MetroRole::GlobalObj);
                }
                if let Some(&v) = fd.params.get(h + 1) {
                    roles.insert(v, MetroRole::RequireFn);
                }
                if let Some(&v) = fd.params.get(h + 2) {
                    roles.insert(v, MetroRole::ImportDefaultFn);
                }
                if let Some(&v) = fd.params.get(h + 3) {
                    roles.insert(v, MetroRole::ImportAllFn);
                }
                if let Some(&v) = fd.params.get(h + 6) {
                    roles.insert(v, MetroRole::DepMap);
                }
            }

            let mut current_chain = parent_chain.clone();
            let base_len = current_chain.len();
            let mut val_chains: BTreeMap<ValueId, Vec<u32>> = BTreeMap::new();
            let mut child_jobs: Vec<(FuncId, Vec<u32>)> = Vec::new();

            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::Mov { src } => {
                            if let Some(res) = inst.result {
                                if let Some(&r) = roles.get(src) {
                                    roles.insert(res, r);
                                }
                                if let Some(ch) = val_chains.get(src).cloned() {
                                    val_chains.insert(res, ch);
                                }
                            }
                        }
                        Op::Phi { entries } => {
                            if let Some(res) = inst.result {
                                let mut meet: Option<Vec<u32>> = None;
                                for entry in entries {
                                    let pinc = peel_movs(module, entry.value);
                                    if let Some(ch) = val_chains
                                        .get(&entry.value)
                                        .or_else(|| val_chains.get(&pinc))
                                    {
                                        meet = Some(match meet {
                                            None => ch.clone(),
                                            Some(prev) => {
                                                let n = prev
                                                    .iter()
                                                    .zip(ch.iter())
                                                    .take_while(|(a, b)| a == b)
                                                    .count();
                                                prev[..n].to_vec()
                                            }
                                        });
                                    }
                                }
                                if let Some(ch) = meet {
                                    val_chains.insert(res, ch);
                                }
                            }
                        }
                        Op::LoadGlobalObject => {
                            if let Some(res) = inst.result {
                                roles.insert(res, MetroRole::GlobalObj);
                            }
                        }
                        Op::TryGetGlobal { name, .. } => {
                            if let Some(res) = inst.result {
                                let gname = sym_str(module, *name);
                                match gname {
                                    "global" | "globalThis" | "window" => {
                                        roles.insert(res, MetroRole::GlobalObj);
                                    }
                                    "_$$_REQUIRE" => {
                                        roles.insert(res, MetroRole::RequireFn);
                                    }
                                    "_$$_IMPORT_DEFAULT" | "metroImportDefault" => {
                                        roles.insert(res, MetroRole::ImportDefaultFn);
                                    }
                                    "_$$_IMPORT_ALL" | "metroImportAll" => {
                                        roles.insert(res, MetroRole::ImportAllFn);
                                    }
                                    _ => {
                                        if let Some(ik) = classify_interop_wrapper_name(gname) {
                                            roles.insert(res, ik.into_metro_role());
                                        } else if let Some(&cap_role) =
                                            named_capture_roles.get(&(fid, *name))
                                        {
                                            roles.insert(res, cap_role);
                                        }
                                    }
                                }
                            }
                        }
                        Op::NewLexEnv { parent, .. } | Op::NewLexEnvWithName { parent, .. } => {
                            let mut next_chain =
                                resolve_env_chain(module, *parent, &current_chain, &val_chains);
                            next_chain.push(iid.raw());
                            if matches!(parent, EnvBase::Current) {
                                current_chain.clone_from(&next_chain);
                            }
                            if let Some(res) = inst.result {
                                val_chains.insert(res, next_chain);
                            }
                        }
                        Op::PopLexEnv => {
                            if current_chain.len() > base_len {
                                current_chain.pop();
                            }
                        }
                        Op::GetEnv { env, level } => {
                            if let Some(res) = inst.result {
                                let ch =
                                    resolve_env_chain(module, *env, &current_chain, &val_chains);
                                let keep = ch.len().saturating_sub(*level as usize);
                                val_chains.insert(res, ch[..keep].to_vec());
                            }
                        }
                        Op::PutLexVar {
                            env,
                            level,
                            slot,
                            value,
                            kind,
                        } if *kind != LexEnvKind::Patch => {
                            let pv = peel_movs(module, *value);
                            let role_opt = roles.get(value).or_else(|| roles.get(&pv)).copied();
                            if let Some(role) = role_opt
                                && let Some(eid) =
                                    target_env_id(module, *env, *level, &current_chain, &val_chains)
                            {
                                env_slot_roles.insert((eid, *slot), role);
                            }
                        }
                        Op::GetLexVar {
                            env,
                            level,
                            slot,
                            kind,
                        } if *kind != LexEnvKind::Patch => {
                            if let Some(res) = inst.result
                                && let Some(eid) =
                                    target_env_id(module, *env, *level, &current_chain, &val_chains)
                                && let Some(&role) = env_slot_roles.get(&(eid, *slot))
                            {
                                roles.insert(res, role);
                            }
                        }
                        Op::LoadPropIdx { object, index }
                        | Op::LoadPropDyn { object, key: index } => {
                            let po = peel_movs(module, *object);
                            let obj_role = roles.get(object).or_else(|| roles.get(&po)).copied();
                            if obj_role == Some(MetroRole::DepMap)
                                && let Some(slot) = const_u32_from_val(module, *index)
                                && let Some(&target_id) = dep_map.get(&slot)
                                && let Some(res) = inst.result
                            {
                                roles.insert(res, MetroRole::DepTarget(target_id));
                            } else if let Some(res) = inst.result
                                && let Some(prop) = const_string_sym_str(module, *index)
                                && let Some(p_role) = prop_interop_role(obj_role, prop)
                            {
                                roles.insert(res, p_role);
                            }
                        }
                        Op::LoadProp { object, name } => {
                            let po = peel_movs(module, *object);
                            let obj_role = roles.get(object).or_else(|| roles.get(&po)).copied();
                            let prop = sym_str(module, *name);
                            if obj_role == Some(MetroRole::DepMap)
                                && let Ok(slot) = prop.parse::<u32>()
                                && let Some(&target_id) = dep_map.get(&slot)
                                && let Some(res) = inst.result
                            {
                                roles.insert(res, MetroRole::DepTarget(target_id));
                            } else if let Some(res) = inst.result
                                && let Some(p_role) = prop_interop_role(obj_role, prop)
                            {
                                roles.insert(res, p_role);
                            }
                        }
                        Op::LoadConst(cid) => {
                            if let Some(res) = inst.result
                                && let Some(ConstView::MethodRef { func, .. }) =
                                    module.consts.get(*cid)
                                && let Some(ik) = func_interop_kind(module, func)
                            {
                                roles.insert(res, ik.into_metro_role());
                            }
                        }
                        Op::AllocObject { shape: cid } | Op::AllocArray { shape: Some(cid) } => {
                            module.consts.visit_method_refs(*cid, |child_fid, _| {
                                if !visited_funcs.contains(&child_fid) {
                                    child_jobs.push((child_fid, current_chain.clone()));
                                }
                            });
                        }
                        Op::DefineClass(dc) | Op::DefineSendableClass(dc) => {
                            if !visited_funcs.contains(&dc.ctor) {
                                child_jobs.push((dc.ctor, current_chain.clone()));
                            }
                            module.consts.visit_method_refs(dc.members, |child_fid, _| {
                                if !visited_funcs.contains(&child_fid) {
                                    child_jobs.push((child_fid, current_chain.clone()));
                                }
                            });
                        }
                        Op::AllocClosure { func } => {
                            let pf = peel_movs(module, *func);
                            if let Some(res) = inst.result
                                && let Some(&r) = roles.get(func).or_else(|| roles.get(&pf))
                            {
                                roles.insert(res, r);
                            }
                            if let Some(cid) =
                                const_id_of_with_policy(module, *func, CarrierPolicy::VALUE_GUARDS)
                                && let Some(ConstView::MethodRef {
                                    func: method_fid, ..
                                }) = module.consts.get(cid)
                                && !visited_funcs.contains(&method_fid)
                            {
                                child_jobs.push((method_fid, current_chain.clone()));
                            }
                        }
                        Op::DefineMethod { func, .. } => {
                            if let Some(cid) =
                                const_id_of_with_policy(module, *func, CarrierPolicy::VALUE_GUARDS)
                                && let Some(ConstView::MethodRef {
                                    func: method_fid, ..
                                }) = module.consts.get(cid)
                                && !visited_funcs.contains(&method_fid)
                            {
                                child_jobs.push((method_fid, current_chain.clone()));
                            }
                        }
                        Op::DefineFunc {
                            body,
                            env,
                            captures,
                            ..
                        } => {
                            if let Some(res) = inst.result
                                && let Some(ik) = func_interop_kind(module, *body)
                            {
                                roles.insert(res, ik.into_metro_role());
                            }
                            for cap in captures {
                                let pcv = peel_movs(module, cap.value);
                                if let Some(&r) = roles.get(&cap.value).or_else(|| roles.get(&pcv))
                                {
                                    named_capture_roles.insert((*body, cap.name), r);
                                }
                            }
                            let ch = resolve_env_chain(module, *env, &current_chain, &val_chains);
                            child_jobs.push((*body, ch));
                        }
                        Op::Call {
                            callee,
                            args,
                            kind: CallKind::Direct | CallKind::Dynamic,
                            ..
                        } if !args.is_empty() => {
                            let pc = peel_movs(module, *callee);
                            let c_role = roles
                                .get(callee)
                                .or_else(|| roles.get(&pc))
                                .copied()
                                .or_else(|| {
                                    (args.len() == 1)
                                        .then(|| {
                                            interop_tables
                                                .classify_callee(module, Some(fd.class_id), *callee)
                                                .map(InteropWrapperKind::into_metro_role)
                                        })
                                        .flatten()
                                });
                            let arg0 = args[0];
                            let pa0 = peel_movs(module, arg0);
                            let arg_role = roles.get(&arg0).or_else(|| roles.get(&pa0)).copied();
                            match c_role {
                                Some(
                                    MetroRole::RequireFn
                                    | MetroRole::ImportDefaultFn
                                    | MetroRole::ImportAllFn,
                                ) => {
                                    let resolved_id = match arg_role {
                                        Some(MetroRole::DepTarget(tid)) => Some(tid),
                                        _ => const_u32_from_val(module, arg0),
                                    };
                                    if let Some(target_id) = resolved_id {
                                        rewrites.push((iid, RewriteAction::Require(target_id)));
                                        if let Some(res) = inst.result {
                                            let next_role =
                                                if matches!(c_role, Some(MetroRole::RequireFn))
                                                    && let Some(&ik) =
                                                        interop_modules.get(&target_id)
                                                {
                                                    ik.into_metro_role()
                                                } else {
                                                    MetroRole::RewrittenRequire
                                                };
                                            roles.insert(res, next_role);
                                        }
                                    } else if args.len() == 1
                                        && matches!(
                                            c_role,
                                            Some(
                                                MetroRole::ImportDefaultFn | MetroRole::ImportAllFn
                                            )
                                        )
                                        && arg_role == Some(MetroRole::RewrittenRequire)
                                        && let Some(res) = inst.result
                                    {
                                        rewrites.push((iid, RewriteAction::ForwardValue(arg0)));
                                        roles.insert(res, MetroRole::RewrittenRequire);
                                    }
                                }
                                Some(
                                    MetroRole::InteropDefaultFn | MetroRole::InteropWildcardFn,
                                ) if args.len() == 1 => {
                                    if let Some(MetroRole::DepTarget(target_id)) = arg_role {
                                        rewrites.push((iid, RewriteAction::Require(target_id)));
                                        if let Some(res) = inst.result {
                                            roles.insert(res, MetroRole::RewrittenRequire);
                                        }
                                    } else if arg_role == Some(MetroRole::RewrittenRequire)
                                        && let Some(res) = inst.result
                                    {
                                        rewrites.push((iid, RewriteAction::ForwardValue(arg0)));
                                        roles.insert(res, MetroRole::RewrittenRequire);
                                    }
                                }
                                _ => {}
                            }
                        }
                        _ => {}
                    }
                }
            }

            for job in child_jobs.into_iter().rev() {
                if !visited_funcs.contains(&job.0) {
                    work.push(job);
                }
            }
        }
    }

    let mut rewritten = 0usize;
    for (iid, action) in rewrites {
        match action {
            RewriteAction::Require(target_id) => {
                let spec_val = alloc_const_u32_value(module, target_id);
                if let Some(inst) = module.inst_mut(iid) {
                    inst.op = Op::RequireModule {
                        specifier: spec_val,
                    };
                    rewritten += 1;
                }
            }
            RewriteAction::ForwardValue(src) => {
                if let Some(inst) = module.inst_mut(iid)
                    && inst.result.is_some()
                {
                    inst.op = Op::Mov { src };
                }
            }
        }
    }
    rewritten
}

fn match_global_r_call(module: &Module, fd: &FunctionData, inst: &Inst) -> Option<u32> {
    let Op::Call {
        callee,
        args,
        kind: CallKind::Direct | CallKind::Dynamic,
        ..
    } = &inst.op
    else {
        return None;
    };
    if args.is_empty() || !is_global_named_callee(module, fd, *callee, "__r") {
        return None;
    }
    const_u32_from_val(module, args[0])
}

#[cfg(any(feature = "analysis", test))]
pub(super) fn has_rewritable_global_r_calls(module: &Module) -> bool {
    if module.sym.get("__r").is_none() {
        return false;
    }
    for fd in &module.functions {
        if fd.is_external || fd.blocks.is_empty() {
            continue;
        }
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                if let Some(inst) = module.inst(iid)
                    && match_global_r_call(module, fd, inst).is_some()
                {
                    return true;
                }
            }
        }
    }
    false
}

pub(super) fn rewrite_global_r_calls(module: &mut Module) -> usize {
    if module.sym.get("__r").is_none() {
        return 0;
    }
    let mut sites: Vec<(InstId, u32)> = Vec::new();
    for fd in &module.functions {
        if fd.is_external || fd.blocks.is_empty() {
            continue;
        }
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                if let Some(inst) = module.inst(iid)
                    && let Some(target_id) = match_global_r_call(module, fd, inst)
                {
                    sites.push((iid, target_id));
                }
            }
        }
    }
    let count = sites.len();
    for (iid, target_id) in sites {
        let spec_val = alloc_const_u32_value(module, target_id);
        if let Some(inst) = module.inst_mut(iid) {
            inst.op = Op::RequireModule {
                specifier: spec_val,
            };
        }
    }
    count
}

fn alloc_const_u32_value(module: &mut Module, id: u32) -> ValueId {
    let c = if i32::try_from(id).is_ok() {
        Const::Int32(id)
    } else {
        Const::Number(f64::from(id).to_bits())
    };
    let cid = module.consts.intern(c);
    let vid = ValueId::new(module.values.len() as u32);
    module.values.push(Value {
        def: ValueDef::Const(cid),
        ty: Ty::Any,
    });
    vid
}

fn resolve_env_chain(
    module: &Module,
    env: EnvBase,
    current_chain: &[u32],
    val_chains: &BTreeMap<ValueId, Vec<u32>>,
) -> Vec<u32> {
    match env {
        EnvBase::Current => current_chain.to_vec(),
        EnvBase::Value(v) => {
            let pv = peel_movs(module, v);
            val_chains
                .get(&v)
                .or_else(|| val_chains.get(&pv))
                .cloned()
                .unwrap_or_default()
        }
    }
}

fn target_env_id(
    module: &Module,
    env: EnvBase,
    level: u16,
    current_chain: &[u32],
    val_chains: &BTreeMap<ValueId, Vec<u32>>,
) -> Option<u32> {
    let ch = match env {
        EnvBase::Current => current_chain,
        EnvBase::Value(v) => {
            let pv = peel_movs(module, v);
            val_chains
                .get(&v)
                .or_else(|| val_chains.get(&pv))?
                .as_slice()
        }
    };
    let idx = ch.len().checked_sub(1 + level as usize)?;
    ch.get(idx).copied()
}

pub(crate) fn is_global_named_callee(
    module: &Module,
    fd: &FunctionData,
    callee: ValueId,
    want: &str,
) -> bool {
    let root = peel_movs(module, callee);
    let Some(ValueDef::Inst(iid)) = module.value(root).map(|v| v.def) else {
        return false;
    };
    match module.inst(iid).map(|i| &i.op) {
        Some(Op::TryGetGlobal { name, .. }) => sym_str(module, *name) == want,
        Some(Op::LoadProp { object, name }) => {
            sym_str(module, *name) == want && is_global_like_obj(module, fd, *object)
        }
        Some(Op::LoadPropDyn { object, key }) => {
            const_string_from_val(module, *key).as_deref() == Some(want)
                && is_global_like_obj(module, fd, *object)
        }
        _ => false,
    }
}

fn is_global_like_obj(module: &Module, fd: &FunctionData, val: ValueId) -> bool {
    let root = peel_movs(module, val);
    match module.value(root).map(|v| v.def) {
        Some(ValueDef::Param(slot)) => {
            let h = FrameSlots::of(module, fd).formal_offset();
            (slot as usize) == h
        }
        Some(ValueDef::Inst(iid)) => match module.inst(iid).map(|i| &i.op) {
            Some(Op::LoadGlobalObject) => true,
            Some(Op::TryGetGlobal { name, .. }) => {
                matches!(sym_str(module, *name), "global" | "globalThis" | "window")
            }
            _ => false,
        },
        _ => false,
    }
}

pub(crate) fn const_u32_from_val(module: &Module, val: ValueId) -> Option<u32> {
    const_id_of(module, val).and_then(|cid| const_u32_from_const(module, cid))
}

pub(crate) fn const_u32_from_const(module: &Module, cid: ConstId) -> Option<u32> {
    match module.consts.get(cid)? {
        ConstView::Int32(n) if i32::try_from(n).is_ok() => Some(n),
        ConstView::Int64(n) => u32::try_from(n).ok(),
        ConstView::UInt64(n) => u32::try_from(n).ok(),
        ConstView::Number(bits) => {
            let f = f64::from_bits(bits);
            if f.is_finite() && f >= 0.0 && f <= f64::from(u32::MAX) && f.fract() == 0.0 {
                Some(f as u32)
            } else {
                None
            }
        }
        ConstView::Float32(bits) => {
            let f = f32::from_bits(bits);
            if f.is_finite() && f >= 0.0 && f64::from(f) <= f64::from(u32::MAX) && f.fract() == 0.0
            {
                Some(f as u32)
            } else {
                None
            }
        }
        ConstView::String(s) => sym_str(module, s).parse::<u32>().ok(),
        _ => None,
    }
}

fn match_foldable_interop_require_call(
    module: &Module,
    interop_tables: &mut InteropLookupTables,
    owner_cid: Option<ClassId>,
    inst: &Inst,
) -> Option<ValueId> {
    inst.result?;
    let Op::Call {
        callee,
        args,
        kind: CallKind::Direct | CallKind::Dynamic,
        ..
    } = &inst.op
    else {
        return None;
    };
    if args.len() == 1
        && interop_tables
            .classify_callee(module, owner_cid, *callee)
            .is_some()
        && interop_tables.peels_to_require_module(module, owner_cid, args[0])
    {
        Some(args[0])
    } else {
        None
    }
}

#[cfg(any(feature = "analysis", test))]
pub(super) fn has_foldable_interop_require_calls(module: &Module) -> bool {
    if !module
        .insts
        .iter()
        .any(|i| matches!(i.op, Op::RequireModule { .. }))
    {
        return false;
    }
    let mut interop_tables = InteropLookupTables::default();
    for fd in &module.functions {
        if fd.is_external || fd.blocks.is_empty() {
            continue;
        }
        let owner_cid = Some(fd.class_id);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                if let Some(inst) = module.inst(iid)
                    && match_foldable_interop_require_call(
                        module,
                        &mut interop_tables,
                        owner_cid,
                        inst,
                    )
                    .is_some()
                {
                    return true;
                }
            }
        }
    }
    false
}

pub(super) fn fold_interop_require_calls_with_tables(
    module: &mut Module,
    interop_tables: &mut InteropLookupTables,
) -> usize {
    if !module
        .insts
        .iter()
        .any(|i| matches!(i.op, Op::RequireModule { .. }))
    {
        return 0;
    }
    let mut sites: Vec<(InstId, ValueId)> = Vec::new();
    for fd in &module.functions {
        if fd.is_external || fd.blocks.is_empty() {
            continue;
        }
        let owner_cid = Some(fd.class_id);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                if let Some(inst) = module.inst(iid)
                    && let Some(src) =
                        match_foldable_interop_require_call(module, interop_tables, owner_cid, inst)
                {
                    sites.push((iid, src));
                }
            }
        }
    }
    let mut folded = 0usize;
    for (iid, src) in sites {
        if let Some(inst) = module.inst_mut(iid)
            && inst.result.is_some()
        {
            inst.op = Op::Mov { src };
            folded += 1;
        }
    }
    folded
}

fn prop_interop_role(obj_role: Option<MetroRole>, prop: &str) -> Option<MetroRole> {
    if prop == "default" {
        return match obj_role {
            Some(MetroRole::ImportDefaultFn | MetroRole::InteropDefaultFn) => {
                Some(MetroRole::InteropDefaultFn)
            }
            Some(MetroRole::ImportAllFn | MetroRole::InteropWildcardFn) => {
                Some(MetroRole::InteropWildcardFn)
            }
            _ => None,
        };
    }
    classify_interop_wrapper_name(prop).map(InteropWrapperKind::into_metro_role)
}

fn func_interop_kind(module: &Module, fid: FuncId) -> Option<InteropWrapperKind> {
    let fd = module.func(fid)?;
    classify_interop_wrapper_name(sym_str(module, fd.name))
}

pub(crate) fn const_string_sym_str(module: &Module, val: ValueId) -> Option<&str> {
    const_str(module, val)
}

pub(crate) fn const_string_from_val(module: &Module, val: ValueId) -> Option<String> {
    const_string_sym_str(module, val).map(str::to_owned)
}

#[inline]
pub(crate) fn sym_str(module: &Module, sym: Sym) -> &str {
    module.sym.resolve(sym).unwrap_or("")
}

#[must_use]
pub(crate) fn classify_interop_wrapper_name(raw: &str) -> Option<InteropWrapperKind> {
    let trimmed = crate::specifier::strip_rn_descriptor(raw.trim());
    let base = strip_interop_ext(trimmed);
    let s = base.strip_suffix(".default").unwrap_or(base);
    if s.is_empty() {
        return None;
    }
    if s == "_$$_IMPORT_DEFAULT"
        || s == "interopRequireDefault"
        || s.ends_with("_interopRequireDefault")
        || s.ends_with(".interopRequireDefault")
        || s.ends_with("/interopRequireDefault")
        || s.ends_with("importDefault")
        || s.ends_with("ImportDefault")
    {
        return Some(InteropWrapperKind::Default);
    }
    if s == "_$$_IMPORT_ALL"
        || s == "interopRequireWildcard"
        || s.ends_with("_interopRequireWildcard")
        || s.ends_with(".interopRequireWildcard")
        || s.ends_with("/interopRequireWildcard")
        || s.ends_with("importAll")
        || s.ends_with("ImportAll")
    {
        return Some(InteropWrapperKind::Wildcard);
    }
    None
}

fn strip_interop_ext(path: &str) -> &str {
    for ext in &[".tsx", ".ts", ".jsx", ".mjs", ".cjs", ".js"] {
        if let Some(stem) = path.strip_suffix(ext) {
            return stem;
        }
    }
    path
}

/// Decoupled lookup cache for numeric [`ModuleRecordKind::Metro`] /
/// [`ModuleRecordKind::Cjs`] interop classifications and per-class
/// [`ImportDecl::Regular`] slot interop classifications.
///
/// Owned independently of `&Module` so multi-factory mutation passes (such as
/// [`super::recover_metro_modules`]) can retain and incrementally populate it
/// across `&mut Module` rewrites in `Θ(F)` total work.
#[derive(Default)]
pub(super) struct InteropLookupTables {
    numeric_record_kinds: Option<HashMap<u32, Option<InteropWrapperKind>>>,
    esm_import_kinds: HashMap<ClassId, Vec<Option<InteropWrapperKind>>>,
}

impl InteropLookupTables {
    /// Incrementally record a newly appended [`ModuleRecordKind::Metro`] entry
    /// in `O(1)` when the numeric record cache has already been initialized,
    /// preserving first-record match precedence without rescanning
    /// [`Module::module_records`].
    #[inline]
    pub(super) fn record_added_metro_module(&mut self, module_id: u32, name_str: &str) {
        if let Some(map) = self.numeric_record_kinds.as_mut() {
            map.entry(module_id)
                .or_insert_with(|| classify_interop_wrapper_name(name_str));
        }
    }

    #[must_use]
    pub(super) fn classify_callee(
        &mut self,
        module: &Module,
        owner_cid: Option<ClassId>,
        mut callee: ValueId,
    ) -> Option<InteropWrapperKind> {
        for _step in 0..MAX_INTEROP_PEEL_STEPS {
            let root = peel_movs(module, callee);
            if let Some(fid) = peel_closure_func(module, root) {
                return func_interop_kind(module, fid);
            }
            let ValueDef::Inst(iid) = module.value(root)?.def else {
                return None;
            };
            match &module.inst(iid)?.op {
                Op::TryGetGlobal { name, .. } => {
                    return classify_interop_wrapper_name(sym_str(module, *name));
                }
                Op::LoadProp { object, name } => {
                    let prop = sym_str(module, *name);
                    if prop == "default" {
                        callee = *object;
                        continue;
                    }
                    return classify_interop_wrapper_name(prop);
                }
                Op::LoadPropDyn { object, key } => {
                    let prop = const_string_sym_str(module, *key)?;
                    if prop == "default" {
                        callee = *object;
                        continue;
                    }
                    return classify_interop_wrapper_name(prop);
                }
                Op::RequireModule { specifier } => {
                    return self.require_specifier_interop_kind(module, *specifier);
                }
                Op::LoadModuleVar { index, kind } if !kind.is_local() => {
                    return self.esm_import_interop_kind(module, owner_cid?, *index);
                }
                _ => return None,
            }
        }
        None
    }

    #[must_use]
    pub(super) fn peels_to_require_module(
        &mut self,
        module: &Module,
        owner_cid: Option<ClassId>,
        mut val: ValueId,
    ) -> bool {
        for step in 0..=MAX_INTEROP_PEEL_STEPS {
            let root = peel_movs(module, val);
            let Some(ValueDef::Inst(iid)) = module.value(root).map(|v| v.def) else {
                return false;
            };
            match module.inst(iid).map(|i| &i.op) {
                Some(Op::RequireModule { .. }) => return true,
                Some(Op::Call {
                    callee,
                    args,
                    kind: CallKind::Direct | CallKind::Dynamic,
                    ..
                }) if step < MAX_INTEROP_PEEL_STEPS
                    && args.len() == 1
                    && self.classify_callee(module, owner_cid, *callee).is_some() =>
                {
                    val = args[0];
                }
                _ => return false,
            }
        }
        false
    }

    #[cfg(feature = "analysis")]
    #[must_use]
    pub(super) fn peel_interop_wrapper_val(
        &mut self,
        module: &Module,
        owner_cid: Option<ClassId>,
        mut val: ValueId,
    ) -> ValueId {
        for _step in 0..MAX_INTEROP_PEEL_STEPS {
            let root = peel_movs(module, val);
            let Some(ValueDef::Inst(iid)) = module.value(root).map(|v| v.def) else {
                return root;
            };
            match module.inst(iid).map(|i| &i.op) {
                Some(Op::Call {
                    callee,
                    args,
                    kind: CallKind::Direct | CallKind::Dynamic,
                    ..
                }) if args.len() == 1
                    && self.classify_callee(module, owner_cid, *callee).is_some() =>
                {
                    val = args[0];
                }
                Some(Op::LoadProp { object, name })
                    if sym_str(module, *name) == "default"
                        && self.is_default_interop_call(module, owner_cid, *object) =>
                {
                    val = *object;
                }
                Some(Op::LoadPropDyn { object, key })
                    if const_string_sym_str(module, *key) == Some("default")
                        && self.is_default_interop_call(module, owner_cid, *object) =>
                {
                    val = *object;
                }
                _ => return root,
            }
        }
        peel_movs(module, val)
    }

    #[cfg(feature = "analysis")]
    fn is_default_interop_call(
        &mut self,
        module: &Module,
        owner_cid: Option<ClassId>,
        val: ValueId,
    ) -> bool {
        let root = peel_movs(module, val);
        let Some(ValueDef::Inst(iid)) = module.value(root).map(|v| v.def) else {
            return false;
        };
        let Some(Op::Call {
            callee,
            args,
            kind: CallKind::Direct | CallKind::Dynamic,
            ..
        }) = module.inst(iid).map(|i| &i.op)
        else {
            return false;
        };
        args.len() == 1
            && self.classify_callee(module, owner_cid, *callee) == Some(InteropWrapperKind::Default)
    }

    fn require_specifier_interop_kind(
        &mut self,
        module: &Module,
        specifier: ValueId,
    ) -> Option<InteropWrapperKind> {
        if let Some(s) = const_string_sym_str(module, specifier)
            && !s.bytes().all(|b| b.is_ascii_digit())
        {
            return classify_interop_wrapper_name(s);
        }
        let mid = const_u32_from_val(module, specifier)?;
        let table = self.numeric_record_kinds.get_or_insert_with(|| {
            let mut map = HashMap::default();
            for rec in &module.module_records {
                let rec_mid = match rec.kind {
                    ModuleRecordKind::Metro { module_id }
                    | ModuleRecordKind::Cjs {
                        module_id: Some(module_id),
                    } => Some(module_id),
                    _ => None,
                };
                if let Some(id) = rec_mid {
                    map.entry(id).or_insert_with(|| {
                        module
                            .sym
                            .resolve(rec.name)
                            .and_then(classify_interop_wrapper_name)
                    });
                }
            }
            map
        });
        table.get(&mid).copied().flatten()
    }

    fn esm_import_interop_kind(
        &mut self,
        module: &Module,
        cid: ClassId,
        slot: u32,
    ) -> Option<InteropWrapperKind> {
        let slot_idx = usize::try_from(slot).ok()?;
        let slots = self.esm_import_kinds.entry(cid).or_insert_with(|| {
            let imports = if let Some(esm) = module.class_es_module(cid) {
                esm.imports.as_slice()
            } else if cid == ClassId::new(0) {
                module.imports.as_slice()
            } else {
                &[]
            };
            let mut regular_kinds = Vec::new();
            for decl in imports {
                if let ImportDecl::Regular {
                    local_name,
                    import_name,
                    module_request,
                } = decl
                {
                    let kind = classify_interop_wrapper_name(sym_str(module, *module_request))
                        .or_else(|| classify_interop_wrapper_name(sym_str(module, *import_name)))
                        .or_else(|| classify_interop_wrapper_name(sym_str(module, *local_name)));
                    regular_kinds.push(kind);
                }
            }
            regular_kinds
        });
        slots.get(slot_idx).copied().flatten()
    }
}

/// Lazy per-pass read-only index pairing `&Module` with [`InteropLookupTables`]
/// so whole-module scans run in `O(|Insts| + |ModuleRecords| + |Imports|)`.
#[cfg(any(feature = "analysis", test))]
pub(crate) struct InteropCalleeIndex<'a> {
    module: &'a Module,
    tables: InteropLookupTables,
}

#[cfg(any(feature = "analysis", test))]
impl<'a> InteropCalleeIndex<'a> {
    #[must_use]
    pub(crate) fn new(module: &'a Module) -> Self {
        Self {
            module,
            tables: InteropLookupTables::default(),
        }
    }

    #[must_use]
    pub(crate) fn classify_callee(
        &mut self,
        owner_cid: Option<ClassId>,
        callee: ValueId,
    ) -> Option<InteropWrapperKind> {
        self.tables.classify_callee(self.module, owner_cid, callee)
    }

    /// Iteratively peel up to [`MAX_INTEROP_PEEL_STEPS`] 1-arg Babel/Metro interop
    /// wrapper calls (`_interopRequireDefault`, `_interopRequireWildcard`,
    /// `importDefault`, `importAll`), plus `.default` property loads directly on
    /// default-interop wrapper results.
    #[cfg(feature = "analysis")]
    #[must_use]
    pub(crate) fn peel_interop_wrapper_val(
        &mut self,
        owner_cid: Option<ClassId>,
        val: ValueId,
    ) -> ValueId {
        self.tables
            .peel_interop_wrapper_val(self.module, owner_cid, val)
    }
}

#[cfg(any(feature = "analysis", test))]
#[allow(
    dead_code,
    reason = "single-site convenience wrapper over InteropCalleeIndex::classify_callee"
)]
#[must_use]
pub(crate) fn classify_interop_callee_in_class(
    module: &Module,
    owner_cid: Option<ClassId>,
    callee: ValueId,
) -> Option<InteropWrapperKind> {
    InteropCalleeIndex::new(module).classify_callee(owner_cid, callee)
}

/// Iteratively peel up to [`MAX_INTEROP_PEEL_STEPS`] 1-arg Babel/Metro interop
/// wrapper calls (`_interopRequireDefault`, `_interopRequireWildcard`,
/// `importDefault`, `importAll`), plus `.default` property loads directly on
/// default-interop wrapper results.
#[cfg(feature = "analysis")]
#[allow(
    dead_code,
    reason = "single-site convenience wrapper over InteropCalleeIndex::peel_interop_wrapper_val"
)]
#[must_use]
pub(crate) fn peel_interop_wrapper_val(
    module: &Module,
    owner_cid: Option<ClassId>,
    val: ValueId,
) -> ValueId {
    InteropCalleeIndex::new(module).peel_interop_wrapper_val(owner_cid, val)
}
