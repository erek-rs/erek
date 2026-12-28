//! Metro bundler `__d` / `_$$_REQUIRE` / `__r` module graph recovery.
//!
//! Production React Native `.hbc` and JS bundles compiled by Metro wrap CommonJS
//! modules inside top-level `__d(factory, moduleId, dependencyMap?, verboseName?)`
//! calls in the global initializer (`global` / `func_main_0` /
//! [`FuncRole::ModuleInit`]). Each factory closure receives up to seven formal
//! arguments after [`erek_ir::frame::FrameSlots::formal_offset`]:
//! `(global, _$$_REQUIRE, _$$_IMPORT_DEFAULT, _$$_IMPORT_ALL, module, exports, _dependencyMap)`,
//! and resolves intra-bundle dependencies via `_$$_REQUIRE(_dependencyMap[slot])`,
//! `_$$_IMPORT_DEFAULT(_dependencyMap[slot])`, `_$$_IMPORT_ALL(_dependencyMap[slot])`,
//! 1-argument Babel interop helpers (`_interopRequireDefault`,
//! `_interopRequireWildcard`, `importDefault`, `importAll`), or global
//! `__r(moduleId)` calls.
//!
//! [`recover_metro_modules`] performs three idempotent, non-recursive passes:
//! 1. **Registration & `dependencyMap` Extraction**: Scans candidate module
//!    initializers for `__d` calls, resolving both pooled constant-array literals
//!    and imperative `AllocArray` + `StorePropIdx` / `StorePropDyn` element writes.
//! 2. **Closure-Subtree Re-homing**: Walks `DefineFunc`, `DefineClass`,
//!    `AllocObject` / `AllocArray` literal `MethodRef`s, `AllocClosure`, and
//!    `DefineMethod` edges via an explicit workstack to move each factory and its
//!    nested functions onto a dedicated [`ClassRole::ModuleRecord`] carrier class
//!    with a [`ModuleRecordKind::Metro`] entry in [`Module::module_records`],
//!    preserving [`erek_ir::verify_module`] class/method ownership invariants.
//! 3. **Lexical/Capture-Aware `RequireModule` Rewriting**: Tracks Metro factory
//!    parameter roles across `Mov`, `Phi` environment-chain meets, `NewLexEnv` /
//!    `GetEnv` / `PutLexVar` / `GetLexVar`, and `DefineFunc` named `Capture`s to
//!    rewrite resolved Metro require/import calls into canonical
//!    [`Op::RequireModule`] instructions and fold redundant interop wrappers.

mod rewrite;

#[cfg(any(feature = "analysis", test))]
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use erek_ir::consts::ConstView;
use erek_ir::function::{FunctionData, Inst, ValueDef};
use erek_ir::id::{ClassId, FuncId, ModuleRecordId, ValueId};
use erek_ir::module::{ClassData, ClassRole, FuncRole, Module, ModuleRecord, ModuleRecordKind};
use erek_ir::op::{CallKind, Op};
use erek_ir::query::peel_movs;

#[cfg(feature = "analysis")]
#[allow(
    unused_imports,
    reason = "convenience wrappers re-exported alongside InteropCalleeIndex for analysis/test callers"
)]
pub(crate) use self::rewrite::{
    InteropCalleeIndex, classify_interop_callee_in_class, const_string_from_val,
    const_string_sym_str, peel_closure_func, peel_interop_wrapper_val, sym_str,
};
use self::rewrite::{
    InteropLookupTables, InteropWrapperKind, classify_interop_wrapper_name, const_u32_from_const,
    const_u32_from_val, fold_interop_require_calls_with_tables, is_global_named_callee,
    rewrite_factory_requires, rewrite_global_r_calls,
};
#[cfg(not(feature = "analysis"))]
use self::rewrite::{const_string_from_val, peel_closure_func, sym_str};
#[cfg(any(feature = "analysis", test))]
use self::rewrite::{has_foldable_interop_require_calls, has_rewritable_global_r_calls};
use crate::specifier::strip_rn_descriptor;

/// Summary statistics returned by [`recover_metro_modules`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MetroRecoveryStats {
    /// Number of `__d(...)` module definitions recovered into [`ModuleRecordKind::Metro`].
    pub modules_recovered: usize,
    /// Number of functions (factories + nested closures/methods) re-homed onto
    /// dedicated [`ClassRole::ModuleRecord`] carrier classes.
    pub functions_rehomed: usize,
    /// Number of `_$$_REQUIRE` / `_$$_IMPORT_DEFAULT` / `_$$_IMPORT_ALL` calls
    /// rewritten into canonical [`Op::RequireModule`].
    pub factory_requires_rewritten: usize,
    /// Number of global `__r(moduleId)` calls rewritten into canonical [`Op::RequireModule`].
    pub global_requires_rewritten: usize,
    /// Number of 1-argument Babel/Metro interop wrapper calls over [`Op::RequireModule`]
    /// folded into [`Op::Mov`].
    pub interop_requires_folded: usize,
    /// Ordered metadata for each recovered Metro module.
    pub modules: Vec<MetroModuleInfo>,
}

/// Metadata for a single recovered Metro `__d` module definition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetroModuleInfo {
    /// Numeric Metro `moduleId`.
    pub module_id: u32,
    /// Assigned [`ModuleRecordId`] in [`Module::module_records`].
    pub record_id: ModuleRecordId,
    /// Owning [`ClassRole::ModuleRecord`] carrier class.
    pub owner_class: ClassId,
    /// Factory [`FuncId`].
    pub factory_func: FuncId,
    /// Logical module name (`verboseName` when supplied, otherwise `"metro_module_<id>"`).
    pub name: String,
    /// Resolved static dependency map (`slot -> target_module_id`).
    pub dep_map: Vec<(u32, u32)>,
}

#[derive(Clone, Debug)]
struct DiscoveredDefine {
    init_func: FuncId,
    factory_fid: FuncId,
    module_id: u32,
    dep_map: BTreeMap<u32, u32>,
    verbose_name: Option<String>,
}

/// Recover Metro `__d(...)` module definitions and rewrite `_$$_REQUIRE` / `__r`
/// calls into canonical [`Op::RequireModule`] instructions in-place.
///
/// Idempotent: when `module.module_records` already contains [`ModuleRecordKind::Metro`]
/// entries, `__d` discovery is skipped and only any remaining global `__r(const_id)`
/// calls are normalized.
pub fn recover_metro_modules(module: &mut Module) -> MetroRecoveryStats {
    let mut stats = MetroRecoveryStats::default();
    let mut interop_tables = InteropLookupTables::default();
    let already_has_metro = module
        .module_records
        .iter()
        .any(|r| matches!(r.kind, ModuleRecordKind::Metro { .. }));

    if !already_has_metro {
        let discovered = discover_metro_defines(module);
        let mut all_factory_roots: BTreeSet<FuncId> = BTreeSet::new();
        let mut interop_modules: BTreeMap<u32, InteropWrapperKind> = BTreeMap::new();
        for def in &discovered {
            all_factory_roots.insert(def.factory_fid);
            let ik = def
                .verbose_name
                .as_deref()
                .and_then(classify_interop_wrapper_name)
                .or_else(|| {
                    module
                        .func(def.factory_fid)
                        .and_then(|fd| classify_interop_wrapper_name(sym_str(module, fd.name)))
                });
            if let Some(kind) = ik {
                interop_modules.insert(def.module_id, kind);
            }
        }

        for def in discovered {
            let (owner_class, subtree_fids, rehomed_count) = rehome_factory_subtree(
                module,
                def.init_func,
                def.factory_fid,
                def.module_id,
                def.verbose_name.as_deref(),
                &all_factory_roots,
            );
            let mod_name_str = def
                .verbose_name
                .as_deref()
                .map(|s| strip_rn_descriptor(s.trim()))
                .filter(|s| !s.is_empty())
                .map_or_else(|| format!("metro_module_{}", def.module_id), str::to_owned);
            let name_sym = module.sym.intern(&mod_name_str);
            let record_id = module.add_module_record(ModuleRecord {
                name: name_sym,
                owner_class: Some(owner_class),
                entry_func: Some(def.factory_fid),
                kind: ModuleRecordKind::Metro {
                    module_id: def.module_id,
                },
            });
            interop_tables.record_added_metro_module(def.module_id, &mod_name_str);

            let rewritten = rewrite_factory_requires(
                module,
                def.factory_fid,
                &subtree_fids,
                &def.dep_map,
                &interop_modules,
                &mut interop_tables,
            );
            stats.modules_recovered += 1;
            stats.functions_rehomed += rehomed_count;
            stats.factory_requires_rewritten += rewritten;
            stats.modules.push(MetroModuleInfo {
                module_id: def.module_id,
                record_id,
                owner_class,
                factory_func: def.factory_fid,
                name: mod_name_str,
                dep_map: def.dep_map.into_iter().collect(),
            });
        }
    }

    stats.global_requires_rewritten = rewrite_global_r_calls(module);
    stats.interop_requires_folded =
        fold_interop_require_calls_with_tables(module, &mut interop_tables);
    stats
}

/// Exact read-only check reporting whether `module` contains unrecovered Metro
/// `__d(factory, moduleId, ...)` definitions, unrewritten global `__r(const_id)`
/// calls, or foldable 1-argument interop wrapper calls over [`Op::RequireModule`]
/// that [`recover_metro_modules`] would mutate.
#[cfg(any(feature = "analysis", test))]
#[must_use]
pub(crate) fn has_unrecovered_metro_work(module: &Module) -> bool {
    let has_d = module.sym.get("__d").is_some();
    let has_r = module.sym.get("__r").is_some();
    let already_has_metro = module
        .module_records
        .iter()
        .any(|r| matches!(r.kind, ModuleRecordKind::Metro { .. }));
    if !already_has_metro && has_d && has_discoverable_metro_defines(module) {
        return true;
    }
    if has_r && has_rewritable_global_r_calls(module) {
        return true;
    }
    has_foldable_interop_require_calls(module)
}

/// Copy-on-first-write counterpart to [`recover_metro_modules`]: inspects
/// `module` read-only via [`has_unrecovered_metro_work`] and promotes `module`
/// with [`Cow::to_mut`] only when actual Metro `__d` definitions, rewritable
/// global `__r(const_id)` calls, or foldable interop-require wrappers exist,
/// returning `true` iff `module` was mutated.
#[cfg(any(feature = "analysis", test))]
pub(crate) fn recover_metro_modules_cow(module: &mut Cow<'_, Module>) -> bool {
    if !has_unrecovered_metro_work(module) {
        return false;
    }
    let stats = recover_metro_modules(module.to_mut());
    stats.modules_recovered > 0
        || stats.functions_rehomed > 0
        || stats.factory_requires_rewritten > 0
        || stats.global_requires_rewritten > 0
        || stats.interop_requires_folded > 0
}

fn is_candidate_init_func(module: &Module, fid: FuncId, fd: &FunctionData) -> bool {
    if fd.is_external || fd.blocks.is_empty() {
        return false;
    }
    if fd.role == FuncRole::ModuleInit || fid == FuncId::new(0) {
        return true;
    }
    fd.role == FuncRole::Normal && matches!(sym_str(module, fd.name), "func_main_0" | "global")
}

fn match_metro_define_call(
    module: &Module,
    init_fid: FuncId,
    init_fd: &FunctionData,
    inst: &Inst,
) -> Option<(FuncId, u32)> {
    let Op::Call {
        callee,
        args,
        kind: CallKind::Direct | CallKind::Dynamic,
        ..
    } = &inst.op
    else {
        return None;
    };
    if args.len() < 2 || !is_global_named_callee(module, init_fd, *callee, "__d") {
        return None;
    }
    let factory_fid = peel_closure_func(module, args[0])?;
    if factory_fid == init_fid || module.func(factory_fid).is_none() {
        return None;
    }
    let module_id = const_u32_from_val(module, args[1])?;
    Some((factory_fid, module_id))
}

#[cfg(any(feature = "analysis", test))]
fn has_discoverable_metro_defines(module: &Module) -> bool {
    if module.sym.get("__d").is_none() {
        return false;
    }
    let mut found = false;
    'scan: for (fi, fd) in module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        if !is_candidate_init_func(module, fid, fd) {
            continue;
        }
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                if let Some(inst) = module.inst(iid)
                    && match_metro_define_call(module, fid, fd, inst).is_some()
                {
                    found = true;
                    break 'scan;
                }
            }
        }
    }
    debug_assert_eq!(found, !discover_metro_defines(module).is_empty());
    found
}

fn discover_metro_defines(module: &Module) -> Vec<DiscoveredDefine> {
    if module.sym.get("__d").is_none() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut seen_ids = BTreeSet::new();
    let mut seen_factories = BTreeSet::new();

    for (fi, fd) in module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        if !is_candidate_init_func(module, fid, fd) {
            continue;
        }
        let mut array_writes: Option<BTreeMap<ValueId, BTreeMap<u32, u32>>> = None;
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                let Some((factory_fid, module_id)) = match_metro_define_call(module, fid, fd, inst)
                else {
                    continue;
                };
                let Op::Call { args, .. } = &inst.op else {
                    continue;
                };
                if !seen_ids.insert(module_id) || !seen_factories.insert(factory_fid) {
                    continue;
                }
                let dep_map = args
                    .get(2)
                    .map(|&v| {
                        let writes = array_writes
                            .get_or_insert_with(|| collect_local_array_writes(module, fd));
                        extract_dep_map(module, v, writes)
                    })
                    .unwrap_or_default();
                let verbose_name = args.get(3).and_then(|&v| const_string_from_val(module, v));
                out.push(DiscoveredDefine {
                    init_func: fid,
                    factory_fid,
                    module_id,
                    dep_map,
                    verbose_name,
                });
            }
        }
    }
    out
}

fn collect_local_array_writes(
    module: &Module,
    fd: &FunctionData,
) -> BTreeMap<ValueId, BTreeMap<u32, u32>> {
    let mut out: BTreeMap<ValueId, BTreeMap<u32, u32>> = BTreeMap::new();
    for &b in &fd.blocks {
        let Some(bb) = module.block(b) else { continue };
        for &iid in &bb.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::StorePropIdx {
                    object,
                    index,
                    value,
                }
                | Op::StoreOwnPropIdx {
                    object,
                    index,
                    value,
                    ..
                }
                | Op::StorePropDyn {
                    object,
                    key: index,
                    value,
                }
                | Op::StoreOwnPropDyn {
                    object,
                    key: index,
                    value,
                    ..
                } => {
                    if let (Some(slot), Some(target_id)) = (
                        const_u32_from_val(module, *index),
                        const_u32_from_val(module, *value),
                    ) {
                        let root = peel_movs(module, *object);
                        out.entry(root).or_default().insert(slot, target_id);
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
                } => {
                    if let (Ok(slot), Some(target_id)) = (
                        sym_str(module, *name).parse::<u32>(),
                        const_u32_from_val(module, *value),
                    ) {
                        let root = peel_movs(module, *object);
                        out.entry(root).or_default().insert(slot, target_id);
                    }
                }
                _ => {}
            }
        }
    }
    out
}

fn extract_dep_map(
    module: &Module,
    val: ValueId,
    array_writes: &BTreeMap<ValueId, BTreeMap<u32, u32>>,
) -> BTreeMap<u32, u32> {
    let mut map = BTreeMap::new();
    let root = peel_movs(module, val);
    let shape_cid = match module.value(root).map(|v| v.def) {
        Some(ValueDef::Const(cid)) => Some(cid),
        Some(ValueDef::Inst(iid)) => match module.inst(iid).map(|i| &i.op) {
            Some(Op::LoadConst(cid)) => Some(*cid),
            Some(Op::AllocArray { shape }) => *shape,
            _ => None,
        },
        _ => None,
    };
    if let Some(cid) = shape_cid
        && let Some(ConstView::ArrayLiteral(items) | ConstView::TypedArrayLiteral { items, .. }) =
            module.consts.get(cid)
    {
        for (idx, &elem_cid) in items.iter().enumerate() {
            if let Some(tid) = const_u32_from_const(module, elem_cid) {
                map.insert(idx as u32, tid);
            }
        }
    }
    if let Some(writes) = array_writes.get(&root) {
        for (&slot, &tid) in writes {
            map.insert(slot, tid);
        }
    }
    map
}

fn rehome_factory_subtree(
    module: &mut Module,
    init_func: FuncId,
    factory_fid: FuncId,
    module_id: u32,
    verbose_name: Option<&str>,
    all_factory_roots: &BTreeSet<FuncId>,
) -> (ClassId, Vec<FuncId>, usize) {
    let old_cid = module.functions[factory_fid.index()].class_id;
    let subtree =
        collect_closure_subtree(module, init_func, factory_fid, old_cid, all_factory_roots);

    let can_reuse_existing = module.class(old_cid).is_some_and(|cls| {
        !cls.role.is_global()
            && sym_str(module, cls.descriptor) != "L_GLOBAL;"
            && cls.module_record.is_none()
            && !cls.methods.contains(&init_func)
            && cls
                .methods
                .iter()
                .all(|f| *f == factory_fid || !all_factory_roots.contains(f))
    });

    if can_reuse_existing {
        if let Some(cls) = module.classes.get_mut(old_cid.index()) {
            cls.role = ClassRole::ModuleRecord;
        }
        return (old_cid, subtree, 0);
    }

    let clean_name = verbose_name
        .map(|s| strip_rn_descriptor(s.trim()))
        .filter(|s| !s.is_empty())
        .map_or_else(|| format!("metro_module_{module_id}"), str::to_owned);
    let desc_str = format!("L{clean_name};");
    let desc_sym = module.sym.intern(&desc_str);
    let name_sym = module.sym.intern(&clean_name);
    let mut new_cls = ClassData::new(desc_sym, name_sym);
    new_cls.role = ClassRole::ModuleRecord;
    if verbose_name.is_some() {
        new_cls.source_file = Some(name_sym);
    }
    if let Some(old_cls) = module.class(old_cid) {
        new_cls.source_lang = old_cls.source_lang;
    }

    let subtree_set: BTreeSet<FuncId> = subtree.iter().copied().collect();
    if let Some(old_cls) = module.classes.get_mut(old_cid.index()) {
        old_cls.methods.retain(|f| !subtree_set.contains(f));
    }
    let new_cid = ClassId::new(module.classes.len() as u32);
    for &f in &subtree {
        if let Some(fd) = module.functions.get_mut(f.index()) {
            fd.class_id = new_cid;
        }
    }
    new_cls.methods.clone_from(&subtree);
    module.classes.push(new_cls);
    let rehomed_count = subtree.len();
    (new_cid, subtree, rehomed_count)
}

fn collect_closure_subtree(
    module: &Module,
    init_func: FuncId,
    factory_fid: FuncId,
    old_cid: ClassId,
    all_factory_roots: &BTreeSet<FuncId>,
) -> Vec<FuncId> {
    let mut visited: BTreeSet<FuncId> = BTreeSet::new();
    let mut ordered: Vec<FuncId> = Vec::new();
    let mut work: Vec<FuncId> = vec![factory_fid];

    while let Some(cur_fid) = work.pop() {
        if !visited.insert(cur_fid) {
            continue;
        }
        let Some(fd) = module.func(cur_fid) else {
            continue;
        };
        if fd.class_id != old_cid {
            continue;
        }
        if cur_fid != factory_fid && (cur_fid == init_func || all_factory_roots.contains(&cur_fid))
        {
            continue;
        }
        ordered.push(cur_fid);

        let mut children: Vec<FuncId> = Vec::new();
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::DefineFunc { body, .. } => {
                        if !visited.contains(body) {
                            children.push(*body);
                        }
                    }
                    Op::LoadConst(cid)
                    | Op::AllocObject { shape: cid }
                    | Op::AllocArray { shape: Some(cid) } => {
                        module.consts.visit_method_refs(*cid, |child_fid, _| {
                            if !visited.contains(&child_fid) {
                                children.push(child_fid);
                            }
                        });
                    }
                    Op::DefineClass(dc) | Op::DefineSendableClass(dc) => {
                        if !visited.contains(&dc.ctor) {
                            children.push(dc.ctor);
                        }
                        module.consts.visit_method_refs(dc.members, |child_fid, _| {
                            if !visited.contains(&child_fid) {
                                children.push(child_fid);
                            }
                        });
                    }
                    _ => {}
                }
                inst.op.for_each_operand(|ov| {
                    if let Some(ValueDef::Const(cid)) = module.value(ov).map(|v| v.def) {
                        module.consts.visit_method_refs(cid, |child_fid, _| {
                            if !visited.contains(&child_fid) {
                                children.push(child_fid);
                            }
                        });
                    }
                });
            }
        }
        for child in children.into_iter().rev() {
            if !visited.contains(&child) {
                work.push(child);
            }
        }
    }
    ordered
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use erek_ir::consts::Const;
    use erek_ir::frame::FrameAbi;
    use erek_ir::function::{Block, FunctionData, Inst, Value, ValueDef};
    use erek_ir::id::{BlockId, ClassId, FuncId, InstId, ValueId};
    use erek_ir::module::{
        ClassData, ClassRole, FuncRole, FunctionKind, Module, ModuleRecord, ModuleRecordKind,
    };
    use erek_ir::op::{CallKind, Op};
    use erek_ir::ty::Ty;
    use erek_ir::verify_module;

    use super::{has_unrecovered_metro_work, recover_metro_modules_cow};

    #[test]
    fn has_unrecovered_metro_work_detects_remaining_global_r_even_when_metro_record_exists() {
        let mut m = Module::new();
        let g_desc = m.sym.intern("L_GLOBAL;");
        let g_name = m.sym.intern("_GLOBAL");
        let mut g_cls = ClassData::new(g_desc, g_name);
        g_cls.role = ClassRole::Global;
        m.classes.push(g_cls);

        let rec_desc = m.sym.intern("Lmetro_module_0;");
        let rec_name = m.sym.intern("metro_module_0");
        let mut rec_cls = ClassData::new(rec_desc, rec_name);
        rec_cls.role = ClassRole::ModuleRecord;
        m.classes.push(rec_cls);

        // Existing Metro record (FuncId 1) + global entry (FuncId 0) still containing `__r(0)`.
        let f0_sym = m.sym.intern("global");
        let mut fd0 = FunctionData::new(ClassId::new(0), f0_sym, FunctionKind::Function);
        fd0.role = FuncRole::ModuleInit;
        fd0.frame_abi = FrameAbi::HERMES_DEFAULT;
        let p0 = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(0),
            ty: Ty::Any,
        });
        fd0.params.push(p0);
        let b0 = BlockId::new(0);
        fd0.blocks.push(b0);
        m.functions.push(fd0);
        m.classes[0].methods.push(FuncId::new(0));
        m.blocks.push(Block::default());

        let f1_sym = m.sym.intern("factory_0");
        let mut fd1 = FunctionData::new(ClassId::new(1), f1_sym, FunctionKind::Function);
        fd1.role = FuncRole::Normal;
        fd1.frame_abi = FrameAbi::HERMES_DEFAULT;
        let p1 = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(0),
            ty: Ty::Any,
        });
        fd1.params.push(p1);
        let b1 = BlockId::new(1);
        fd1.blocks.push(b1);
        m.functions.push(fd1);
        m.classes[1].methods.push(FuncId::new(1));
        let ret_f1 = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op: Op::Return { value: None },
            result: None,
            block: b1,
            loc: None,
        });
        m.blocks.push(Block {
            preds: Vec::new(),
            insts: vec![ret_f1],
        });

        m.add_module_record(ModuleRecord {
            name: rec_name,
            owner_class: Some(ClassId::new(1)),
            entry_func: Some(FuncId::new(1)),
            kind: ModuleRecordKind::Metro { module_id: 0 },
        });

        let r_sym = m.sym.intern("__r");
        let r_iid = InstId::new(m.insts.len() as u32);
        let r_vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Inst(r_iid),
            ty: Ty::Any,
        });
        m.insts.push(Inst {
            op: Op::TryGetGlobal {
                name: r_sym,
                default: None,
            },
            result: Some(r_vid),
            block: b0,
            loc: None,
        });
        let zero_cid = m.consts.intern(Const::Int32(0));
        let zero_iid = InstId::new(m.insts.len() as u32);
        let zero_vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Inst(zero_iid),
            ty: Ty::Any,
        });
        m.insts.push(Inst {
            op: Op::LoadConst(zero_cid),
            result: Some(zero_vid),
            block: b0,
            loc: None,
        });
        let call_iid = InstId::new(m.insts.len() as u32);
        let call_vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Inst(call_iid),
            ty: Ty::Any,
        });
        m.insts.push(Inst {
            op: Op::Call {
                callee: r_vid,
                this: None,
                args: vec![zero_vid],
                kind: CallKind::Direct,
            },
            result: Some(call_vid),
            block: b0,
            loc: None,
        });
        let ret_iid = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op: Op::Return { value: None },
            result: None,
            block: b0,
            loc: None,
        });
        m.blocks[b0.index()].insts = vec![r_iid, zero_iid, call_iid, ret_iid];
        assert!(verify_module(&m).is_ok());

        assert!(has_unrecovered_metro_work(&m));
        let mut cow = Cow::Borrowed(&m);
        assert!(recover_metro_modules_cow(&mut cow));
        assert!(matches!(cow, Cow::Owned(_)));
        assert!(!has_unrecovered_metro_work(&cow));

        let mut second_cow = Cow::Borrowed(&*cow);
        assert!(!recover_metro_modules_cow(&mut second_cow));
        assert!(matches!(second_cow, Cow::Borrowed(_)));
    }

    #[test]
    fn interop_require_folding_without_d_or_r_symbols_reports_work_and_stats() {
        let mut m = Module::new();
        let g_desc = m.sym.intern("L_GLOBAL;");
        let g_name = m.sym.intern("_GLOBAL");
        let mut g_cls = ClassData::new(g_desc, g_name);
        g_cls.role = ClassRole::Global;
        m.classes.push(g_cls);

        let f0_sym = m.sym.intern("entry");
        let mut fd0 = FunctionData::new(ClassId::new(0), f0_sym, FunctionKind::Function);
        fd0.role = FuncRole::ModuleInit;
        fd0.frame_abi = FrameAbi::HERMES_DEFAULT;
        let p0 = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(0),
            ty: Ty::Any,
        });
        fd0.params.push(p0);
        let b0 = BlockId::new(0);
        fd0.blocks.push(b0);
        m.functions.push(fd0);
        m.classes[0].methods.push(FuncId::new(0));
        m.blocks.push(Block::default());

        let spec_sym = m.sym.intern("./target");
        let spec_cid = m.consts.intern(Const::String(spec_sym));
        let spec_iid = InstId::new(m.insts.len() as u32);
        let spec_vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Inst(spec_iid),
            ty: Ty::Any,
        });
        m.insts.push(Inst {
            op: Op::LoadConst(spec_cid),
            result: Some(spec_vid),
            block: b0,
            loc: None,
        });

        let req_iid = InstId::new(m.insts.len() as u32);
        let req_vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Inst(req_iid),
            ty: Ty::Any,
        });
        m.insts.push(Inst {
            op: Op::RequireModule {
                specifier: spec_vid,
            },
            result: Some(req_vid),
            block: b0,
            loc: None,
        });

        let interop_sym = m.sym.intern("_interopRequireDefault");
        let interop_iid = InstId::new(m.insts.len() as u32);
        let interop_vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Inst(interop_iid),
            ty: Ty::Any,
        });
        m.insts.push(Inst {
            op: Op::TryGetGlobal {
                name: interop_sym,
                default: None,
            },
            result: Some(interop_vid),
            block: b0,
            loc: None,
        });

        let fold_iid = InstId::new(m.insts.len() as u32);
        let fold_vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Inst(fold_iid),
            ty: Ty::Any,
        });
        m.insts.push(Inst {
            op: Op::Call {
                callee: interop_vid,
                this: None,
                args: vec![req_vid],
                kind: CallKind::Direct,
            },
            result: Some(fold_vid),
            block: b0,
            loc: None,
        });

        let ret_iid = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op: Op::Return {
                value: Some(fold_vid),
            },
            result: None,
            block: b0,
            loc: None,
        });
        m.blocks[0].insts = vec![spec_iid, req_iid, interop_iid, fold_iid, ret_iid];
        assert!(verify_module(&m).is_ok());
        assert!(m.sym.get("__d").is_none());
        assert!(m.sym.get("__r").is_none());

        assert!(has_unrecovered_metro_work(&m));
        let mut direct = m.clone();
        let stats = super::recover_metro_modules(&mut direct);
        assert_eq!(stats.interop_requires_folded, 1);
        assert_eq!(
            direct.inst(fold_iid).map(|i| &i.op),
            Some(&Op::Mov { src: req_vid })
        );

        let mut cow = Cow::Borrowed(&m);
        assert!(recover_metro_modules_cow(&mut cow));
        assert!(matches!(cow, Cow::Owned(_)));
        assert_eq!(
            cow.inst(fold_iid).map(|i| &i.op),
            Some(&Op::Mov { src: req_vid })
        );
        assert!(!has_unrecovered_metro_work(&cow));

        let mut cow2 = Cow::Borrowed(&*cow);
        assert!(!recover_metro_modules_cow(&mut cow2));
        assert!(matches!(cow2, Cow::Borrowed(_)));
    }

    #[test]
    fn interop_callee_index_folds_numeric_metro_with_first_match_precedence_and_esm_regular_imports()
     {
        use erek_ir::module::{EsModule, ImportDecl, ModuleRequest};
        use erek_ir::op::ModuleVarKind;

        let mut m = Module::new();
        let g_desc = m.sym.intern("L_GLOBAL;");
        let g_name = m.sym.intern("_GLOBAL");
        let mut g_cls = ClassData::new(g_desc, g_name);
        g_cls.role = ClassRole::Global;
        m.classes.push(g_cls);

        // ClassId(1): ESM module with regular slot 0 (non-interop), a namespace import
        // (must not advance regular slot index), regular slot 1 (`interopRequireDefault`),
        // and regular slot 2 (non-interop).
        let app_desc = m.sym.intern("Lsrc/app.js;");
        let app_name = m.sym.intern("src/app.js");
        let mut app_cls = ClassData::new(app_desc, app_name);
        app_cls.role = ClassRole::ModuleRecord;
        let app_cid = ClassId::new(1);
        m.classes.push(app_cls);

        let f_app_sym = m.sym.intern("app_entry");
        let mut fd_app = FunctionData::new(app_cid, f_app_sym, FunctionKind::Function);
        fd_app.role = FuncRole::ModuleInit;
        fd_app.frame_abi = FrameAbi::HERMES_DEFAULT;
        let p_app = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(0),
            ty: Ty::Any,
        });
        fd_app.params.push(p_app);
        let b_app = BlockId::new(0);
        fd_app.blocks.push(b_app);
        let f_app = FuncId::new(0);
        m.functions.push(fd_app);
        m.classes[app_cid.index()].methods.push(f_app);
        m.blocks.push(Block::default());

        let mut esm = EsModule::default();
        let req_utils = m.sym.intern("./utils");
        let req_ns = m.sym.intern("./ns");
        let req_interop = m.sym.intern("@babel/runtime/helpers/interopRequireDefault");
        let req_bar = m.sym.intern("./bar");
        for &req_sym in &[req_utils, req_ns, req_interop, req_bar] {
            esm.module_requests.push(ModuleRequest {
                specifier: req_sym,
                lazy: false,
            });
        }
        let s_foo = m.sym.intern("foo");
        let s_ns = m.sym.intern("ns");
        let s_default = m.sym.intern("default");
        let s_imp_def = m.sym.intern("impDef");
        let s_bar = m.sym.intern("bar");
        esm.imports.push(ImportDecl::Regular {
            local_name: s_foo,
            import_name: s_foo,
            module_request: req_utils,
        });
        esm.imports.push(ImportDecl::Namespace {
            local_name: s_ns,
            module_request: req_ns,
        });
        esm.imports.push(ImportDecl::Regular {
            local_name: s_imp_def,
            import_name: s_default,
            module_request: req_interop,
        });
        esm.imports.push(ImportDecl::Regular {
            local_name: s_bar,
            import_name: s_default,
            module_request: req_bar,
        });
        m.add_module_record(ModuleRecord {
            name: app_name,
            owner_class: Some(app_cid),
            entry_func: Some(f_app),
            kind: ModuleRecordKind::Esm(esm),
        });

        // Numeric Metro module records including duplicate module_ids (20 and 30) to verify
        // exact first-record match precedence in `InteropCalleeIndex`.
        for (mid, rec_path) in [
            (10u32, "src/non_interop.js"),
            (20u32, "@babel/runtime/helpers/interopRequireWildcard.js"),
            (20u32, "src/duplicate_20_non_interop.js"),
            (30u32, "src/first_30_regular.js"),
            (30u32, "@babel/runtime/helpers/interopRequireDefault.js"),
            (40u32, "src/payload.js"),
        ] {
            let cid = ClassId::new(m.classes.len() as u32);
            let c_desc = m.sym.intern(&format!("Lmetro_{cid:?}_{mid};"));
            let c_name = m.sym.intern(rec_path);
            let mut cls = ClassData::new(c_desc, c_name);
            cls.role = ClassRole::ModuleRecord;
            let fid = FuncId::new(m.functions.len() as u32);
            let bid = BlockId::new(m.blocks.len() as u32);
            let f_sym = m.sym.intern(&format!("factory_{fid:?}"));
            let mut fd = FunctionData::new(cid, f_sym, FunctionKind::Function);
            fd.frame_abi = FrameAbi::HERMES_DEFAULT;
            let pv = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(0),
                ty: Ty::Any,
            });
            fd.params.push(pv);
            fd.blocks.push(bid);
            let ret_i = InstId::new(m.insts.len() as u32);
            m.insts.push(Inst {
                op: Op::Return { value: None },
                result: None,
                block: bid,
                loc: None,
            });
            m.blocks.push(Block {
                preds: Vec::new(),
                insts: vec![ret_i],
            });
            cls.methods.push(fid);
            m.classes.push(cls);
            m.functions.push(fd);
            m.add_module_record(ModuleRecord {
                name: c_name,
                owner_class: Some(cid),
                entry_func: Some(fid),
                kind: ModuleRecordKind::Metro { module_id: mid },
            });
        }

        let push_val_inst = |m: &mut Module, op: Op| -> (InstId, ValueId) {
            let iid = InstId::new(m.insts.len() as u32);
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty: Ty::Any,
            });
            m.insts.push(Inst {
                op,
                result: Some(vid),
                block: b_app,
                loc: None,
            });
            m.blocks[b_app.index()].insts.push(iid);
            (iid, vid)
        };

        let c40 = m.consts.intern(Const::Int32(40));
        let (_, v_id40) = push_val_inst(&mut m, Op::LoadConst(c40));
        let (_, target_req) = push_val_inst(&mut m, Op::RequireModule { specifier: v_id40 });

        // Call A: ESM regular slot 1 (`interopRequireDefault`, skipping Namespace import).
        let (_, esm_interop) = push_val_inst(
            &mut m,
            Op::LoadModuleVar {
                index: 1,
                kind: ModuleVarKind::External,
            },
        );
        let (call_a_iid, _) = push_val_inst(
            &mut m,
            Op::Call {
                callee: esm_interop,
                this: None,
                args: vec![target_req],
                kind: CallKind::Direct,
            },
        );

        // Call B: Numeric `RequireModule(20)` (first record for 20 is `interopRequireWildcard`).
        let c20 = m.consts.intern(Const::Int32(20));
        let (_, v_id20) = push_val_inst(&mut m, Op::LoadConst(c20));
        let (_, metro_interop_20) = push_val_inst(&mut m, Op::RequireModule { specifier: v_id20 });
        let (call_b_iid, _) = push_val_inst(
            &mut m,
            Op::Call {
                callee: metro_interop_20,
                this: None,
                args: vec![target_req],
                kind: CallKind::Direct,
            },
        );

        // Call C: Numeric `RequireModule(30)` (first record for 30 is non-interop, shadowing duplicate 30).
        let c30 = m.consts.intern(Const::Int32(30));
        let (_, v_id30) = push_val_inst(&mut m, Op::LoadConst(c30));
        let (_, metro_regular_30) = push_val_inst(&mut m, Op::RequireModule { specifier: v_id30 });
        let (call_c_iid, _) = push_val_inst(
            &mut m,
            Op::Call {
                callee: metro_regular_30,
                this: None,
                args: vec![target_req],
                kind: CallKind::Direct,
            },
        );

        // Call D: ESM regular slot 0 (`./utils`, non-interop).
        let (_, esm_regular_0) = push_val_inst(
            &mut m,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::External,
            },
        );
        let (call_d_iid, _) = push_val_inst(
            &mut m,
            Op::Call {
                callee: esm_regular_0,
                this: None,
                args: vec![target_req],
                kind: CallKind::Direct,
            },
        );

        let ret_app = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op: Op::Return { value: None },
            result: None,
            block: b_app,
            loc: None,
        });
        m.blocks[b_app.index()].insts.push(ret_app);
        assert!(verify_module(&m).is_ok());

        assert_eq!(
            super::rewrite::classify_interop_callee_in_class(&m, Some(app_cid), esm_interop),
            Some(super::InteropWrapperKind::Default)
        );
        assert_eq!(
            super::rewrite::classify_interop_callee_in_class(&m, Some(app_cid), metro_interop_20),
            Some(super::InteropWrapperKind::Wildcard)
        );
        assert_eq!(
            super::rewrite::classify_interop_callee_in_class(&m, Some(app_cid), metro_regular_30),
            None
        );
        assert_eq!(
            super::rewrite::classify_interop_callee_in_class(&m, Some(app_cid), esm_regular_0),
            None
        );

        assert!(has_unrecovered_metro_work(&m));
        let mut folded_m = m.clone();
        let stats = super::recover_metro_modules(&mut folded_m);
        assert_eq!(stats.interop_requires_folded, 2);
        assert_eq!(
            folded_m.inst(call_a_iid).map(|i| &i.op),
            Some(&Op::Mov { src: target_req })
        );
        assert_eq!(
            folded_m.inst(call_b_iid).map(|i| &i.op),
            Some(&Op::Mov { src: target_req })
        );
        assert!(matches!(
            folded_m.inst(call_c_iid).map(|i| &i.op),
            Some(Op::Call { .. })
        ));
        assert!(matches!(
            folded_m.inst(call_d_iid).map(|i| &i.op),
            Some(Op::Call { .. })
        ));
        assert!(!has_unrecovered_metro_work(&folded_m));

        let mut cow = Cow::Borrowed(&folded_m);
        assert!(!recover_metro_modules_cow(&mut cow));
        assert!(matches!(cow, Cow::Borrowed(_)));
    }

    #[test]
    fn sixty_four_chained_metro_factories_with_numeric_interop_requires_recover_and_match_cow() {
        use erek_ir::op::EnvBase;

        const F: usize = 64;
        let mut m = Module::new();
        let g_desc = m.sym.intern("L_GLOBAL;");
        let g_name = m.sym.intern("_GLOBAL");
        let mut g_cls = ClassData::new(g_desc, g_name);
        g_cls.role = ClassRole::Global;
        m.classes.push(g_cls);

        let add_fn = |m: &mut Module, name: &str, role: FuncRole, formals: usize| {
            let sym = m.sym.intern(name);
            let fid = FuncId::new(m.functions.len() as u32);
            let mut fd = FunctionData::new(ClassId::new(0), sym, FunctionKind::Function);
            fd.role = role;
            fd.frame_abi = FrameAbi::HERMES_DEFAULT;
            let total = 1 + formals;
            let mut params = Vec::with_capacity(total);
            for i in 0..total {
                let vid = ValueId::new(m.values.len() as u32);
                m.values.push(Value {
                    def: ValueDef::Param(i as u16),
                    ty: Ty::Any,
                });
                params.push(vid);
            }
            fd.params.clone_from(&params);
            let bid = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            fd.blocks.push(bid);
            m.functions.push(fd);
            m.classes[0].methods.push(fid);
            (fid, bid, params)
        };

        let emit_v = |m: &mut Module, block: BlockId, op: Op| -> ValueId {
            let iid = InstId::new(m.insts.len() as u32);
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty: Ty::Any,
            });
            m.insts.push(Inst {
                op,
                result: Some(vid),
                block,
                loc: None,
            });
            m.blocks[block.index()].insts.push(iid);
            vid
        };

        let emit_void = |m: &mut Module, block: BlockId, op: Op| {
            let iid = InstId::new(m.insts.len() as u32);
            m.insts.push(Inst {
                op,
                result: None,
                block,
                loc: None,
            });
            m.blocks[block.index()].insts.push(iid);
        };

        let (_f_global, b_global, _) = add_fn(&mut m, "global", FuncRole::ModuleInit, 0);

        let mut factories = Vec::with_capacity(F);
        for k in 0..F {
            let (fid, bid, params) = add_fn(&mut m, &format!("factory_{k}"), FuncRole::Normal, 7);
            factories.push((fid, bid, params));
        }

        // Factories 0, 1, and mid-loop 32 are Babel/Metro interop helpers; all other 61
        // factories chain `k -> (k + 1) % F` and exercise numeric `RequireModule(helper_id)`
        // callees (triggering `InteropLookupTables` on factory 2 and verifying incremental
        // `record_added_metro_module` for factory 32 on factories 33..63 + final fold).
        for (k, &(_, bid, ref params)) in factories.iter().enumerate() {
            if matches!(k, 0 | 1 | 32) {
                emit_void(&mut m, bid, Op::Return { value: None });
                continue;
            }
            let helper_id: u32 = if k > 32 {
                32
            } else if k % 2 == 0 {
                0
            } else {
                1
            };
            let helper_cid = m.consts.intern(Const::Int32(helper_id));
            let helper_id_val = emit_v(&mut m, bid, Op::LoadConst(helper_cid));
            let helper_fn = emit_v(
                &mut m,
                bid,
                Op::RequireModule {
                    specifier: helper_id_val,
                },
            );

            let zero_cid = m.consts.intern(Const::Int32(0));
            let zero_val = emit_v(&mut m, bid, Op::LoadConst(zero_cid));
            let dep0 = emit_v(
                &mut m,
                bid,
                Op::LoadPropIdx {
                    object: params[7], // _dependencyMap
                    index: zero_val,
                },
            );
            // 1) `helper_fn(dep0)` rewritten during `rewrite_factory_requires` via `interop_tables`
            let req_via_dep = emit_v(
                &mut m,
                bid,
                Op::Call {
                    callee: helper_fn,
                    this: None,
                    args: vec![dep0],
                    kind: CallKind::Direct,
                },
            );
            // 2) `helper_fn(RequireModule(next))` folded during `fold_interop_require_calls_with_tables`
            let next_id = ((k + 1) % F) as u32;
            let next_cid = m.consts.intern(Const::Int32(next_id));
            let next_val = emit_v(&mut m, bid, Op::LoadConst(next_cid));
            let direct_req = emit_v(
                &mut m,
                bid,
                Op::RequireModule {
                    specifier: next_val,
                },
            );
            let folded_req = emit_v(
                &mut m,
                bid,
                Op::Call {
                    callee: helper_fn,
                    this: None,
                    args: vec![direct_req],
                    kind: CallKind::Direct,
                },
            );
            let _ = req_via_dep;
            emit_void(
                &mut m,
                bid,
                Op::Return {
                    value: Some(folded_req),
                },
            );
        }

        let d_sym = m.sym.intern("__d");
        let d_fn = emit_v(
            &mut m,
            b_global,
            Op::TryGetGlobal {
                name: d_sym,
                default: None,
            },
        );
        for (k, &(fid, _, _)) in factories.iter().enumerate() {
            let clos = emit_v(
                &mut m,
                b_global,
                Op::DefineFunc {
                    body: fid,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 7,
                },
            );
            let id_c = m.consts.intern(Const::Int32(k as u32));
            let id_v = emit_v(&mut m, b_global, Op::LoadConst(id_c));
            let next_c = m.consts.intern(Const::Int32(((k + 1) % F) as u32));
            let dm_items = if matches!(k, 0 | 1 | 32) {
                Vec::new()
            } else {
                vec![next_c]
            };
            let dm_shape = m.consts.push_array(dm_items);
            let dm_v = emit_v(
                &mut m,
                b_global,
                Op::AllocArray {
                    shape: Some(dm_shape),
                },
            );
            let vname = match k {
                0 => "@babel/runtime/helpers/interopRequireDefault.js".to_owned(),
                1 => "@babel/runtime/helpers/interopRequireWildcard.js".to_owned(),
                32 => "src/helpers/custom_importDefault.js".to_owned(),
                _ => format!("src/chain_{k}.js"),
            };
            let vn_sym = m.sym.intern(&vname);
            let vn_c = m.consts.intern(Const::String(vn_sym));
            let vn_v = emit_v(&mut m, b_global, Op::LoadConst(vn_c));
            let _ = emit_v(
                &mut m,
                b_global,
                Op::Call {
                    callee: d_fn,
                    this: None,
                    args: vec![clos, id_v, dm_v, vn_v],
                    kind: CallKind::Direct,
                },
            );
        }
        let r_sym = m.sym.intern("__r");
        let r_fn = emit_v(
            &mut m,
            b_global,
            Op::TryGetGlobal {
                name: r_sym,
                default: None,
            },
        );
        let entry_c = m.consts.intern(Const::Int32(2));
        let entry_v = emit_v(&mut m, b_global, Op::LoadConst(entry_c));
        let _ = emit_v(
            &mut m,
            b_global,
            Op::Call {
                callee: r_fn,
                this: None,
                args: vec![entry_v],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_global, Op::Return { value: None });
        assert!(verify_module(&m).is_ok());

        let mut direct = m.clone();
        let stats = super::recover_metro_modules(&mut direct);
        assert_eq!(stats.modules_recovered, F);
        assert_eq!(stats.functions_rehomed, F);
        assert_eq!(stats.factory_requires_rewritten, F - 3);
        assert_eq!(stats.global_requires_rewritten, 1);
        assert_eq!(stats.interop_requires_folded, F - 3);
        assert!(verify_module(&direct).is_ok());

        let mut cow = Cow::Borrowed(&m);
        assert!(recover_metro_modules_cow(&mut cow));
        assert!(matches!(cow, Cow::Owned(_)));
        assert_eq!(cow.module_records, direct.module_records);
        assert_eq!(cow.insts, direct.insts);
        assert!(!has_unrecovered_metro_work(&cow));

        let mut cow2 = Cow::Borrowed(&*cow);
        assert!(!recover_metro_modules_cow(&mut cow2));
        assert!(matches!(cow2, Cow::Borrowed(_)));
    }
}
