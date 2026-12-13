//! Bounded class, prototype, object-literal, field-provenance, and lexical-slot
//! call-resolution index (`Issue #34` Step 1B).
//!
//! Complements `CallGraph`'s backward SSA def-chain trace when a callee flows
//! through class method tables (`this.m()`, `super.m()`, `super()`, `Cls.m()`),
//! prototype/static property attachments, object-literal methods, bounded
//! constructor/method field provenance (`this.service.doWork()`,
//! `Repo.getInstance().fetch()`), lexical-environment slots (ArkTS `stlexvar`
//! class self-bindings and arrow-captured `this`), or cross-module ES imports.
//!
//! ## Engineering invariants
//! - **Zero input-depth recursion**: every value, CFG, capture, and class
//!   hierarchy traversal uses an explicit heap workstack with visited guards
//!   and hard step caps (`<= 64`).
//! - **Bit-exact determinism (`N20`)**: `ClassDefId`s are assigned in arena
//!   `(FuncId, BlockId, InstId)` scan order; provenance sets and resolved
//!   target lists use `BTreeSet` ordering; `HashMap`s are lookup-only and never
//!   iterated to emit output order.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::rc::Rc;

use erek_ir::cfg::ExceptionHandlerMap;
use erek_ir::op::{EtsAsyncKind, LexEnvKind, MemberAttrs, ModuleVarKind, SuperKey};
use erek_ir::ty::{StaticTy, Ty};
use erek_ir::{
    BlockId, CallKind, ClassId, Const, ConstId, FieldId, FuncId, FunctionData, FunctionKind,
    InstId, Modifiers, Module, Op, SourceLang, Sym, ValueDef, ValueId,
};

use crate::callgraph::reactive::{ReactiveModelIndex, ReactiveWrapperKind, WrapperMethodOp};
use crate::callgraph::{CallEdge, CallEdgeKind, CallTargets};
use crate::control::awaited_values_for_resume;
use crate::dataflow::heap::peel_movs;
use crate::frame::frame_slots_of;
use crate::module_link::{ModuleLinkTable, ModuleSlotRef};
use erek_ir::cfg::augmented_succs_throwing;

/// Maximum worklist/hierarchy steps per provenance or ancestor query.
const MAX_STEPS: usize = 64;

/// Maximum abstract provenance items retained in any `BTreeSet<Prov>`.
const MAX_PROV_SET: usize = 16;

/// Maximum lexical-environment nesting depth tracked per instruction.
const MAX_ENV_DEPTH: usize = 8;

/// Maximum alternative `NewLexEnv` sites retained at a single lexical level.
const MAX_ENV_SITES_PER_SLOT: usize = 4;

/// Number of closure-capture propagation rounds for the fast lexical-slot index.
const LEX_CAPTURE_ROUNDS: usize = 2;

/// Number of monotone field/return provenance rounds.
const PROV_ROUNDS: usize = 3;

/// Deterministic identifier of an indexed `DefineClass` / `DefineSendableClass` site.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct ClassDefId(u32);

impl ClassDefId {
    fn index(self) -> usize {
        self.0 as usize
    }
}

/// Bounded value-provenance fact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Prov {
    /// Class constructor / static receiver object.
    ClassObj(ClassDefId),
    /// Exact constructed instance of a class (`NewObject`, `NewArray`, `new Cls()`).
    ClassInst(ClassDefId),
    /// Instance of `ClassDefId` or any transitive subtype/implementor (static-type cone).
    ConeInst(ClassDefId),
    /// Object literal allocated at `InstId` (`Op::AllocObject`).
    ObjLit(InstId),
    /// Direct callable function body.
    Callable(FuncId),
    /// ES module namespace object for internal record `ClassId`.
    ModuleNs(ClassId),
}

/// Indexed class metadata from `Op::DefineClass` / `Op::DefineSendableClass`,
/// static `ClassData` records, and same-function prototype/static attachments.
#[derive(Clone, Debug)]
struct ClassDef {
    ctor: Option<FuncId>,
    enclosing_func: Option<FuncId>,
    static_record: Option<ClassId>,
    heritage: Option<ValueId>,
    is_sendable: bool,
    super_classes: Vec<ClassDefId>,
    sub_classes: Vec<ClassDefId>,
    instance_methods: BTreeMap<Sym, Vec<FuncId>>,
    static_methods: BTreeMap<Sym, Vec<FuncId>>,
    instance_getters: BTreeMap<Sym, Vec<FuncId>>,
    static_getters: BTreeMap<Sym, Vec<FuncId>>,
    instance_setters: BTreeMap<Sym, Vec<FuncId>>,
    static_setters: BTreeMap<Sym, Vec<FuncId>>,
}

/// Indexed property entries on an `Op::AllocObject` literal.
#[derive(Clone, Debug, Default)]
struct ObjLitProp {
    /// Methods declared directly in `Const::ObjectLiteral`.
    methods: Vec<FuncId>,
    /// Values stored via `StoreProp` / `StoreOwnPropName` / `DefineMethod`.
    stores: Vec<(FuncId, ValueId)>,
}

type EnvStack = Vec<Vec<InstId>>;
type ClassSliceCacheMap = HashMap<ClassId, Rc<[ClassId]>>;
type ChaVirtualCacheMap = HashMap<(ClassId, FuncId), Rc<[FuncId]>>;
type ChaNamedCacheMap = HashMap<(ClassId, Sym, Option<usize>), Rc<[FuncId]>>;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct DualEnvStack {
    plain: EnvStack,
    sendable: EnvStack,
}

/// Whole-module class hierarchy, lexical-slot, and bounded field/return index.
pub(crate) struct ClassHierarchyIndex<'m> {
    module: &'m Module,
    links: &'m ModuleLinkTable,
    reactive: &'m ReactiveModelIndex,
    classes: Vec<ClassDef>,
    class_by_inst: Vec<Option<ClassDefId>>,
    class_def_inst: Vec<Option<InstId>>,
    record_to_class_def: Vec<Option<ClassDefId>>,
    canonical_static_record: Vec<ClassId>,
    ctor_to_classes: Vec<Vec<ClassDefId>>,
    method_owner: Vec<Option<(ClassDefId, bool)>>,
    super_owner: Vec<Option<(ClassDefId, bool)>>,
    this_param_of: Vec<Option<ValueId>>,
    func_obj_param_of: Vec<Option<ValueId>>,
    enclosing_sendable_class: Vec<Option<ClassDefId>>,
    obj_lits: BTreeMap<(InstId, Sym), ObjLitProp>,
    get_lex_sites: HashMap<InstId, Vec<InstId>>,
    lex_stores: HashMap<(InstId, u16), Vec<(FuncId, ValueId)>>,
    instance_fields: HashMap<(ClassDefId, Sym), BTreeSet<Prov>>,
    static_fields: HashMap<(ClassDefId, Sym), BTreeSet<Prov>>,
    static_class_fields: HashMap<(Sym, Sym), BTreeSet<Prov>>,
    unsealed_instance_field_names: HashSet<Sym>,
    unsealed_static_class_fields: HashSet<(Sym, Sym)>,
    func_returns: Vec<BTreeSet<Prov>>,
    func_returns_complete: Vec<bool>,
    static_cone_cache: RefCell<ClassSliceCacheMap>,
    transitive_ifaces_cache: RefCell<ClassSliceCacheMap>,
    cha_virtual_cache: RefCell<ChaVirtualCacheMap>,
    cha_named_cache: RefCell<ChaNamedCacheMap>,
}

enum LexAccessKind {
    Put {
        func: FuncId,
        level: u16,
        slot: u16,
        value: ValueId,
        sendable: bool,
    },
    Get {
        level: u16,
        sendable: bool,
    },
}

enum FrameCont {
    Root,
    LoadProp { name: Sym },
    Call { kind: CallKind },
    CheckCast { target: ClassId },
    CallVirt { callee: FuncId },
    EtsCallByName { method: Sym, explicit_arity: usize },
}

struct EvalFrame {
    origin: Option<(FuncId, ValueId)>,
    work: Vec<(FuncId, ValueId)>,
    visited: HashSet<(FuncId, ValueId)>,
    out: BTreeSet<Prov>,
    truncated: bool,
    incomplete: bool,
    cont: FrameCont,
}

impl<'m> ClassHierarchyIndex<'m> {
    /// Construct the class/prototype/field/lexical-slot index over `module`
    /// reusing a precomputed [`ReactiveModelIndex`].
    pub(crate) fn build_with_reactive(
        module: &'m Module,
        links: &'m ModuleLinkTable,
        reactive: &'m ReactiveModelIndex,
    ) -> Self {
        let num_funcs = module.functions.len();
        let num_insts = module.insts.len();

        let mut this_param_of = vec![None; num_funcs];
        let mut func_obj_param_of = vec![None; num_funcs];
        for fi in 0..num_funcs {
            let fid = FuncId::new(fi as u32);
            if let (Some(fd), Some(slots)) = (module.func(fid), frame_slots_of(module, fid)) {
                if let Some(idx) = slots.this_index() {
                    this_param_of[fi] = fd.params.get(idx).copied();
                }
                if slots.func {
                    func_obj_param_of[fi] = fd.params.first().copied();
                }
            }
        }

        let mut classes: Vec<ClassDef> = Vec::new();
        let mut class_by_inst: Vec<Option<ClassDefId>> = vec![None; num_insts];
        let mut class_def_inst: Vec<Option<InstId>> = Vec::new();
        let mut record_to_class_def: Vec<Option<ClassDefId>> = vec![None; module.classes.len()];
        let mut ctor_to_classes: Vec<Vec<ClassDefId>> = vec![Vec::new(); num_funcs];
        let mut method_owner: Vec<Option<(ClassDefId, bool)>> = vec![None; num_funcs];
        let mut enclosing_sendable_class: Vec<Option<ClassDefId>> = vec![None; num_funcs];
        let mut obj_lits: BTreeMap<(InstId, Sym), ObjLitProp> = BTreeMap::new();

        // Index static `ClassData` records (`super_class`, `interfaces`, static ArkTS classes).
        let canonical_static_record = build_canonical_static_records(module);
        let referenced_static = collect_referenced_static_classes(module, &canonical_static_record);
        let mut has_owner_module_record = vec![false; module.classes.len()];
        for rec in &module.module_records {
            if let Some(ocid) = rec.owner_class
                && let Some(slot) = has_owner_module_record.get_mut(ocid.index())
            {
                *slot = true;
            }
        }
        for (ci, cls_data) in module.classes.iter().enumerate() {
            let rcid = ClassId::new(ci as u32);
            if should_index_static_class(
                module,
                rcid,
                cls_data,
                referenced_static[ci],
                has_owner_module_record[ci],
            ) {
                let cdef_id = index_static_class_data(
                    module,
                    rcid,
                    cls_data,
                    &mut classes,
                    &mut ctor_to_classes,
                    &mut method_owner,
                );
                class_def_inst.push(None);
                record_to_class_def[ci] = Some(cdef_id);
            }
        }

        // Collected during the single Pass-1 scan for Pass 1B, 1C, and Pass 2.
        let mut prop_stores: Vec<(FuncId, ValueId, Sym, ValueId)> = Vec::new();
        let mut static_field_stores: Vec<(FuncId, (Sym, Sym), ValueId)> = Vec::new();
        let mut unsealed_instance_field_names: HashSet<Sym> = HashSet::new();
        let mut unsealed_static_class_fields: HashSet<(Sym, Sym)> = HashSet::new();
        let mut define_methods: Vec<(FuncId, ValueId, Sym, ValueId)> = Vec::new();
        let mut return_values: Vec<(FuncId, ValueId)> = Vec::new();
        let mut func_has_return_val = vec![false; num_funcs];
        let mut func_has_incomplete_exit = vec![false; num_funcs];
        for (fi, f) in module.functions.iter().enumerate() {
            if f.is_bodyless() || f.blocks.is_empty() {
                func_has_incomplete_exit[fi] = true;
            }
        }
        let mut capture_sites: Vec<(InstId, FuncId)> = Vec::new();
        let mut child_funcs_of: Vec<Vec<FuncId>> = vec![Vec::new(); num_funcs];
        let mut has_env_mut_ops = vec![false; num_funcs];
        let mut any_ssa_env = false;
        let mut is_lex_or_cap = vec![false; num_insts];
        let mut func_lex_or_cap_insts: Vec<Vec<InstId>> = vec![Vec::new(); num_funcs];
        let mut lex_accesses: Vec<(InstId, LexAccessKind)> = Vec::new();

        // ── Pass 1A: Linear `(FuncId, BlockId, InstId)` scan ─────────────
        for (fi, f) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            for &b in &f.blocks {
                let Some(bb) = module.block(b) else {
                    continue;
                };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    let mut mark_lex_or_cap = false;
                    match &inst.op {
                        Op::DefineClass(cls) => {
                            mark_lex_or_cap = true;
                            let cid = index_class_def(
                                module,
                                fid,
                                cls.ctor,
                                cls.heritage,
                                cls.members,
                                &cls.member_attrs,
                                false,
                                &mut classes,
                                &mut ctor_to_classes,
                                &mut method_owner,
                                &mut enclosing_sendable_class,
                                &mut capture_sites,
                                &mut child_funcs_of[fi],
                                iid,
                            );
                            class_def_inst.push(Some(iid));
                            if let Some(slot) = class_by_inst.get_mut(iid.index()) {
                                *slot = Some(cid);
                            }
                        }
                        Op::DefineSendableClass(cls) => {
                            mark_lex_or_cap = true;
                            let cid = index_class_def(
                                module,
                                fid,
                                cls.ctor,
                                cls.heritage,
                                cls.members,
                                &cls.member_attrs,
                                true,
                                &mut classes,
                                &mut ctor_to_classes,
                                &mut method_owner,
                                &mut enclosing_sendable_class,
                                &mut capture_sites,
                                &mut child_funcs_of[fi],
                                iid,
                            );
                            class_def_inst.push(Some(iid));
                            if let Some(slot) = class_by_inst.get_mut(iid.index()) {
                                *slot = Some(cid);
                            }
                        }
                        Op::AllocObject { shape } => {
                            if let Some(Const::ObjectLiteral { keys, values }) =
                                module.consts.get(*shape)
                            {
                                for (&k_cid, &v_cid) in keys.iter().zip(values.iter()) {
                                    if let (
                                        Some(Const::String(k_sym)),
                                        Some(Const::MethodRef { func: mfid, .. }),
                                    ) = (module.consts.get(k_cid), module.consts.get(v_cid))
                                    {
                                        obj_lits
                                            .entry((iid, *k_sym))
                                            .or_default()
                                            .methods
                                            .push(*mfid);
                                    }
                                }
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
                        }
                        | Op::EtsStoreByName {
                            obj: object,
                            field: name,
                            val: value,
                        } => {
                            prop_stores.push((fid, *object, *name, *value));
                        }
                        Op::StoreField {
                            obj,
                            class,
                            field,
                            val,
                        } => {
                            if let Some(fname) = resolve_field_sym(module, *class, *field) {
                                prop_stores.push((fid, *obj, fname, *val));
                            }
                        }
                        Op::StoreStaticField { class, field, val } => {
                            if let Some(key) = canonical_static_field_key(module, *class, *field) {
                                static_field_stores.push((fid, key, *val));
                            }
                        }
                        Op::DefineMethod {
                            object, name, func, ..
                        } => {
                            define_methods.push((fid, *object, *name, *func));
                            if let Some(body) = peel_closure_func(module, *func) {
                                mark_lex_or_cap = true;
                                capture_sites.push((iid, body));
                                push_unique_func(&mut child_funcs_of[fi], body);
                            }
                        }
                        Op::DefineGetterSetterByValue { getter, setter, .. } => {
                            for &inner in [getter, setter] {
                                if let Some(body) = peel_closure_func(module, inner) {
                                    mark_lex_or_cap = true;
                                    capture_sites.push((iid, body));
                                    push_unique_func(&mut child_funcs_of[fi], body);
                                }
                            }
                        }
                        Op::DefineFunc { body, env, .. } => {
                            if matches!(env, erek_ir::EnvBase::Value(_)) {
                                any_ssa_env = true;
                            }
                            mark_lex_or_cap = true;
                            capture_sites.push((iid, *body));
                            push_unique_func(&mut child_funcs_of[fi], *body);
                        }
                        Op::AllocClosure { func }
                        | Op::CreateGenerator { func }
                        | Op::CreateAsyncGenerator { func } => {
                            if let Some(body) = peel_closure_func(module, *func) {
                                mark_lex_or_cap = true;
                                capture_sites.push((iid, body));
                                push_unique_func(&mut child_funcs_of[fi], body);
                            }
                        }
                        Op::NewLexEnv { parent, .. } | Op::NewLexEnvWithName { parent, .. } => {
                            has_env_mut_ops[fi] = true;
                            if matches!(parent, erek_ir::EnvBase::Value(_)) {
                                any_ssa_env = true;
                            }
                        }
                        Op::PopLexEnv => {
                            has_env_mut_ops[fi] = true;
                        }
                        Op::GetEnv { .. } => {
                            any_ssa_env = true;
                        }
                        Op::PutLexVar {
                            env,
                            level,
                            slot,
                            value,
                            kind,
                        } if *kind != LexEnvKind::Patch => {
                            if matches!(env, erek_ir::EnvBase::Value(_)) {
                                any_ssa_env = true;
                            }
                            mark_lex_or_cap = true;
                            lex_accesses.push((
                                iid,
                                LexAccessKind::Put {
                                    func: fid,
                                    level: *level,
                                    slot: *slot,
                                    value: *value,
                                    sendable: *kind == LexEnvKind::Sendable,
                                },
                            ));
                        }
                        Op::GetLexVar {
                            env, level, kind, ..
                        } if *kind != LexEnvKind::Patch => {
                            if matches!(env, erek_ir::EnvBase::Value(_)) {
                                any_ssa_env = true;
                            }
                            mark_lex_or_cap = true;
                            lex_accesses.push((
                                iid,
                                LexAccessKind::Get {
                                    level: *level,
                                    sendable: *kind == LexEnvKind::Sendable,
                                },
                            ));
                        }
                        Op::Return { value: Some(v) }
                        | Op::AsyncResolve { value: v, .. }
                        | Op::EtsAsyncOp {
                            kind: EtsAsyncKind::Resolve,
                            arg: Some(v),
                        } => {
                            func_has_return_val[fi] = true;
                            return_values.push((fid, *v));
                        }
                        Op::Return { value: None } | Op::SuspendGenerator { .. } => {
                            func_has_incomplete_exit[fi] = true;
                        }
                        _ => {}
                    }
                    if mark_lex_or_cap {
                        if let Some(slot) = is_lex_or_cap.get_mut(iid.index()) {
                            *slot = true;
                        }
                        func_lex_or_cap_insts[fi].push(iid);
                    }
                }
            }
        }

        // ── Pass 1B: Prototype/static attachments & object-literal stores ─
        for &(func, object, name, val_or_func) in prop_stores.iter().chain(define_methods.iter()) {
            let root_obj = peel_movs(module, object);
            let Some(ValueDef::Inst(obj_iid)) = module.value(root_obj).map(|v| v.def) else {
                continue;
            };
            if let Some(cid) = class_by_inst.get(obj_iid.index()).copied().flatten() {
                if let Some(mfid) = peel_closure_func(module, val_or_func) {
                    attach_class_member(
                        module,
                        &mut classes[cid.index()],
                        cid,
                        name,
                        mfid,
                        true,
                        &mut method_owner,
                        &mut enclosing_sendable_class,
                    );
                }
                continue;
            }
            match module.inst(obj_iid).map(|i| &i.op) {
                Some(Op::LoadProp {
                    object: proto_base,
                    name: prop_name,
                }) if module.sym.resolve(*prop_name) == Some("prototype") => {
                    let cls_root = peel_movs(module, *proto_base);
                    if let Some(ValueDef::Inst(cls_iid)) = module.value(cls_root).map(|v| v.def)
                        && let Some(cid) = class_by_inst.get(cls_iid.index()).copied().flatten()
                        && let Some(mfid) = peel_closure_func(module, val_or_func)
                    {
                        attach_class_member(
                            module,
                            &mut classes[cid.index()],
                            cid,
                            name,
                            mfid,
                            false,
                            &mut method_owner,
                            &mut enclosing_sendable_class,
                        );
                    }
                }
                Some(Op::AllocObject { .. }) => {
                    obj_lits
                        .entry((obj_iid, name))
                        .or_default()
                        .stores
                        .push((func, val_or_func));
                }
                _ => {}
            }
        }

        // Attach `DefineGetterSetterByValue` accessors indexed on `Cls` / `Cls.prototype`.
        for acc in reactive.class_accessors() {
            if acc.attach_inst.is_none() {
                continue;
            }
            let Some(cid) = class_by_inst.get(acc.class_site.index()).copied().flatten() else {
                continue;
            };
            let cls = &mut classes[cid.index()];
            if let Some(gfid) = acc.getter {
                if let Some(slot) = method_owner.get_mut(gfid.index())
                    && slot.is_none()
                {
                    *slot = Some((cid, acc.is_static));
                }
                if cls.is_sendable
                    && let Some(slot) = enclosing_sendable_class.get_mut(gfid.index())
                    && slot.is_none()
                {
                    *slot = Some(cid);
                }
                let map = if acc.is_static {
                    &mut cls.static_getters
                } else {
                    &mut cls.instance_getters
                };
                map.entry(acc.prop).or_default().push(gfid);
            }
            if let Some(sfid) = acc.setter {
                if let Some(slot) = method_owner.get_mut(sfid.index())
                    && slot.is_none()
                {
                    *slot = Some((cid, acc.is_static));
                }
                if cls.is_sendable
                    && let Some(slot) = enclosing_sendable_class.get_mut(sfid.index())
                    && slot.is_none()
                {
                    *slot = Some(cid);
                }
                let map = if acc.is_static {
                    &mut cls.static_setters
                } else {
                    &mut cls.instance_setters
                };
                map.entry(acc.prop).or_default().push(sfid);
            }
        }

        for cls in &mut classes {
            sort_dedup_method_map(&mut cls.instance_methods);
            sort_dedup_method_map(&mut cls.static_methods);
            sort_dedup_method_map(&mut cls.instance_getters);
            sort_dedup_method_map(&mut cls.static_getters);
            sort_dedup_method_map(&mut cls.instance_setters);
            sort_dedup_method_map(&mut cls.static_setters);
        }
        for prop in obj_lits.values_mut() {
            prop.methods.sort();
            prop.methods.dedup();
        }

        // Propagate `enclosing_sendable_class` and arrow `super_owner` with explicit stacks.
        let mut sendable_wl: Vec<FuncId> = enclosing_sendable_class
            .iter()
            .enumerate()
            .filter_map(|(fi, s)| s.map(|_| FuncId::new(fi as u32)))
            .collect();
        while let Some(parent) = sendable_wl.pop() {
            let Some(scid) = enclosing_sendable_class
                .get(parent.index())
                .copied()
                .flatten()
            else {
                continue;
            };
            if let Some(children) = child_funcs_of.get(parent.index()) {
                for &child in children {
                    if let Some(slot) = enclosing_sendable_class.get_mut(child.index())
                        && slot.is_none()
                    {
                        *slot = Some(scid);
                        sendable_wl.push(child);
                    }
                }
            }
        }

        let mut super_owner = method_owner.clone();
        let mut super_wl: Vec<FuncId> = super_owner
            .iter()
            .enumerate()
            .filter_map(|(fi, s)| s.map(|_| FuncId::new(fi as u32)))
            .collect();
        while let Some(parent) = super_wl.pop() {
            let Some(owner) = super_owner.get(parent.index()).copied().flatten() else {
                continue;
            };
            if let Some(children) = child_funcs_of.get(parent.index()) {
                for &child in children {
                    let is_arrow = module.func(child).is_some_and(|fd| {
                        matches!(fd.kind, FunctionKind::Arrow | FunctionKind::AsyncArrow)
                    });
                    if is_arrow
                        && let Some(slot) = super_owner.get_mut(child.index())
                        && slot.is_none()
                    {
                        *slot = Some(owner);
                        super_wl.push(child);
                    }
                }
            }
        }

        // ── Pass 1C: Fast lexical-slot index (monotonic RPO worklist + 2 capture rounds) ────
        let mut rpo_by_func: Vec<Option<(Vec<BlockId>, ExceptionHandlerMap)>> =
            Vec::with_capacity(num_funcs);
        for (fi, &has_mut) in has_env_mut_ops.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if has_mut && let Some(exc_map) = ExceptionHandlerMap::build(module, fid) {
                let rpo = compute_augmented_rpo(module, fid, &exc_map);
                rpo_by_func.push(Some((rpo, exc_map)));
            } else {
                rpo_by_func.push(None);
            }
        }

        let mut captured_entry: Vec<DualEnvStack> = vec![DualEnvStack::default(); num_funcs];
        let mut stack_at: HashMap<InstId, DualEnvStack> = HashMap::new();

        for (fi, rpo_entry) in rpo_by_func.iter().enumerate() {
            if let Some((rpo, exc_map)) = rpo_entry {
                compute_func_env_stacks(
                    module,
                    rpo,
                    exc_map,
                    &captured_entry[fi],
                    &is_lex_or_cap,
                    &mut stack_at,
                );
            }
        }

        for _ in 0..LEX_CAPTURE_ROUNDS {
            let mut dirty = vec![false; num_funcs];
            for &(cap_iid, child_fn) in &capture_sites {
                if let Some(cap_stack) = stack_at.get(&cap_iid).cloned()
                    && let Some(dst) = captured_entry.get_mut(child_fn.index())
                    && merge_dual_env_stacks(dst, &cap_stack)
                    && let Some(d) = dirty.get_mut(child_fn.index())
                {
                    *d = true;
                }
            }
            if !dirty.iter().any(|&d| d) {
                break;
            }
            for (fi, &is_dirty) in dirty.iter().enumerate() {
                if !is_dirty {
                    continue;
                }
                if let Some((rpo, exc_map)) = &rpo_by_func[fi] {
                    compute_func_env_stacks(
                        module,
                        rpo,
                        exc_map,
                        &captured_entry[fi],
                        &is_lex_or_cap,
                        &mut stack_at,
                    );
                } else {
                    let entry_stack = &captured_entry[fi];
                    for &iid in &func_lex_or_cap_insts[fi] {
                        match stack_at.get_mut(&iid) {
                            Some(existing) => {
                                merge_dual_env_stacks(existing, entry_stack);
                            }
                            None => {
                                stack_at.insert(iid, entry_stack.clone());
                            }
                        }
                    }
                }
            }
        }

        let mut get_lex_sites: HashMap<InstId, Vec<InstId>> = HashMap::new();
        let mut lex_stores: HashMap<(InstId, u16), Vec<(FuncId, ValueId)>> = HashMap::new();
        let ssa_lex =
            any_ssa_env.then(|| crate::dataflow::lex_env::StaticLexEnvIndex::build(module, links));
        for (iid, access) in lex_accesses {
            if let Some(ref ssa) = ssa_lex {
                let sites = ssa.explicit_sites_at(iid);
                match access {
                    LexAccessKind::Put {
                        func, slot, value, ..
                    } => {
                        for &env_site in sites {
                            lex_stores
                                .entry((env_site, slot))
                                .or_default()
                                .push((func, value));
                        }
                    }
                    LexAccessKind::Get { .. } => {
                        if !sites.is_empty() {
                            get_lex_sites.insert(iid, sites.to_vec());
                        }
                    }
                }
                continue;
            }
            let Some(dual) = stack_at.get(&iid) else {
                continue;
            };
            match access {
                LexAccessKind::Put {
                    func,
                    level,
                    slot,
                    value,
                    sendable,
                } => {
                    let stack = if sendable {
                        &dual.sendable
                    } else {
                        &dual.plain
                    };
                    let lvl = level as usize;
                    if lvl < stack.len() {
                        for &env_site in &stack[stack.len() - 1 - lvl] {
                            lex_stores
                                .entry((env_site, slot))
                                .or_default()
                                .push((func, value));
                        }
                    }
                }
                LexAccessKind::Get { level, sendable } => {
                    let stack = if sendable {
                        &dual.sendable
                    } else {
                        &dual.plain
                    };
                    let lvl = level as usize;
                    if lvl < stack.len() {
                        let sites = &stack[stack.len() - 1 - lvl];
                        if !sites.is_empty() {
                            get_lex_sites.insert(iid, sites.clone());
                        }
                    }
                }
            }
        }

        let mut index = ClassHierarchyIndex {
            module,
            links,
            reactive,
            classes,
            class_by_inst,
            class_def_inst,
            record_to_class_def,
            canonical_static_record,
            ctor_to_classes,
            method_owner,
            super_owner,
            this_param_of,
            func_obj_param_of,
            enclosing_sendable_class,
            obj_lits,
            get_lex_sites,
            lex_stores,
            instance_fields: HashMap::new(),
            static_fields: HashMap::new(),
            static_class_fields: HashMap::new(),
            unsealed_instance_field_names: HashSet::new(),
            unsealed_static_class_fields: HashSet::new(),
            func_returns: vec![BTreeSet::new(); num_funcs],
            func_returns_complete: vec![false; num_funcs],
            static_cone_cache: RefCell::new(HashMap::new()),
            transitive_ifaces_cache: RefCell::new(HashMap::new()),
            cha_virtual_cache: RefCell::new(HashMap::new()),
            cha_named_cache: RefCell::new(HashMap::new()),
        };

        // Map static class descriptors (`L...;`) to defined vs `EXTERNAL` stub
        // `ClassDefId`s so cross-module merged `EXTERNAL` stub base/interface
        // records unify cleanly into a cycle-free hierarchy DAG (`#67`).
        let mut defined_desc_to_cdef: HashMap<Sym, Vec<ClassDefId>> = HashMap::new();
        let mut external_desc_to_cdef: HashMap<Sym, Vec<ClassDefId>> = HashMap::new();
        let mut std_object_cdef: Option<ClassDefId> = None;
        for (ci, cls) in index.classes.iter().enumerate() {
            if let Some(rcid) = cls.static_record
                && let Some(cd) = module.class(rcid)
                && is_static_type_descriptor(module, cd.descriptor)
            {
                if module.sym.resolve(cd.descriptor) == Some("Lstd/core/Object;")
                    && (std_object_cdef.is_none() || !cd.is_external())
                {
                    std_object_cdef = Some(ClassDefId(ci as u32));
                }
                if cd.is_external() {
                    external_desc_to_cdef
                        .entry(cd.descriptor)
                        .or_default()
                        .push(ClassDefId(ci as u32));
                } else {
                    defined_desc_to_cdef
                        .entry(cd.descriptor)
                        .or_default()
                        .push(ClassDefId(ci as u32));
                }
            }
        }

        // ── Pass 2A: Resolve `super_classes` & `sub_classes` ─────────────
        for ci in 0..index.classes.len() {
            let self_cid = ClassDefId(ci as u32);
            let mut supers = BTreeSet::new();
            if let Some(rcid) = index.classes[ci].static_record
                && let Some(cls_data) = module.class(rcid)
            {
                if !cls_data.is_external()
                    && let Some(stubs) = external_desc_to_cdef.get(&cls_data.descriptor)
                {
                    for &sc in stubs {
                        if sc != self_cid {
                            supers.insert(sc);
                        }
                    }
                }
                if let Some(sup_rcid) = cls_data.super_class {
                    if let Some(sc) = index
                        .record_to_class_def
                        .get(sup_rcid.index())
                        .copied()
                        .flatten()
                        && sc != self_cid
                    {
                        supers.insert(sc);
                    }
                    if let Some(sup_cd) = module.class(sup_rcid)
                        && sup_cd.is_external()
                        && let Some(defs) = defined_desc_to_cdef.get(&sup_cd.descriptor)
                    {
                        for &dc in defs {
                            if dc != self_cid {
                                supers.insert(dc);
                            }
                        }
                    }
                } else if let Some(obj_cdef) = std_object_cdef
                    && obj_cdef != self_cid
                    && is_static_type_descriptor(module, cls_data.descriptor)
                    && module.sym.resolve(cls_data.descriptor) != Some("Lstd/core/Object;")
                {
                    supers.insert(obj_cdef);
                }
                for &iface_rcid in &cls_data.interfaces {
                    if let Some(ic) = index
                        .record_to_class_def
                        .get(iface_rcid.index())
                        .copied()
                        .flatten()
                        && ic != self_cid
                    {
                        supers.insert(ic);
                    }
                    if let Some(iface_cd) = module.class(iface_rcid)
                        && iface_cd.is_external()
                        && let Some(defs) = defined_desc_to_cdef.get(&iface_cd.descriptor)
                    {
                        for &dc in defs {
                            if dc != self_cid {
                                supers.insert(dc);
                            }
                        }
                    }
                }
            }
            if let (Some(enclosing), Some(h)) =
                (index.classes[ci].enclosing_func, index.classes[ci].heritage)
            {
                for p in index.infer_prov(enclosing, h) {
                    if let Prov::ClassObj(sc) = p
                        && sc != self_cid
                    {
                        supers.insert(sc);
                    }
                }
            }
            index.classes[ci].super_classes = supers.into_iter().collect();
        }
        let mut subs_by_class = vec![BTreeSet::new(); index.classes.len()];
        for (ci, cls) in index.classes.iter().enumerate() {
            let sub_id = ClassDefId(ci as u32);
            for &sup_id in &cls.super_classes {
                if let Some(set) = subs_by_class.get_mut(sup_id.index()) {
                    set.insert(sub_id);
                }
            }
        }
        for (ci, subs) in subs_by_class.into_iter().enumerate() {
            index.classes[ci].sub_classes = subs.into_iter().collect();
        }

        // ── Pass 2B: 3 bounded monotone rounds of field/return provenance ─
        for _ in 0..PROV_ROUNDS {
            let mut changed = false;
            for &(func, object, name, value) in &prop_stores {
                let obj_provs = index.infer_prov(func, object);
                if !obj_provs.iter().any(|p| {
                    matches!(
                        p,
                        Prov::ClassInst(_) | Prov::ConeInst(_) | Prov::ClassObj(_)
                    )
                }) {
                    continue;
                }
                let val_provs = index.infer_prov(func, value);
                if val_provs.is_empty() {
                    continue;
                }
                for p in obj_provs {
                    match p {
                        Prov::ClassInst(c) | Prov::ConeInst(c) => {
                            let set = index.instance_fields.entry((c, name)).or_default();
                            changed |= union_prov_set(set, &val_provs);
                            if let Some(cls_site) =
                                index.class_def_inst.get(c.index()).copied().flatten()
                                && let Some(bridge) = reactive.bridge_for(cls_site, name)
                            {
                                let bset = index
                                    .instance_fields
                                    .entry((c, bridge.backing_prop))
                                    .or_default();
                                changed |= union_prov_set(bset, &val_provs);
                            }
                        }
                        Prov::ClassObj(c) => {
                            let set = index.static_fields.entry((c, name)).or_default();
                            changed |= union_prov_set(set, &val_provs);
                        }
                        _ => {}
                    }
                }
            }
            for (_call_iid, wsite) in reactive.wrapper_method_calls_iter() {
                let WrapperMethodOp::Set(val_arg) = wsite.op else {
                    continue;
                };
                let Some(ValueDef::Inst(recv_iid)) = module.value(wsite.recv).map(|v| v.def) else {
                    continue;
                };
                let Some(Op::LoadProp {
                    object: base_obj,
                    name: backing_prop,
                }) = module.inst(recv_iid).map(|i| &i.op)
                else {
                    continue;
                };
                let base_provs = index.infer_prov(wsite.func, *base_obj);
                if !base_provs
                    .iter()
                    .any(|p| matches!(p, Prov::ClassInst(_) | Prov::ConeInst(_)))
                {
                    continue;
                }
                let val_provs = index.infer_prov(wsite.func, val_arg);
                if val_provs.is_empty() {
                    continue;
                }
                for p in base_provs {
                    if let Prov::ClassInst(c) | Prov::ConeInst(c) = p {
                        let bset = index.instance_fields.entry((c, *backing_prop)).or_default();
                        changed |= union_prov_set(bset, &val_provs);
                    }
                }
            }
            for &(func, key, value) in &static_field_stores {
                let val_provs = index.infer_prov(func, value);
                if val_provs.is_empty() {
                    continue;
                }
                let set = index.static_class_fields.entry(key).or_default();
                changed |= union_prov_set(set, &val_provs);
            }
            let mut round_ret_complete: Vec<bool> = (0..num_funcs)
                .map(|fi| func_has_return_val[fi] && !func_has_incomplete_exit[fi])
                .collect();
            for &(func, ret_val) in &return_values {
                let (ret_provs, ret_ok) = index.infer_prov_inner(func, ret_val);
                if !ret_ok && let Some(slot) = round_ret_complete.get_mut(func.index()) {
                    *slot = false;
                }
                if ret_provs.is_empty() {
                    continue;
                }
                if let Some(set) = index.func_returns.get_mut(func.index()) {
                    let mut overflow = false;
                    changed |= union_prov_set_checked(set, &ret_provs, &mut overflow);
                    if overflow && let Some(slot) = round_ret_complete.get_mut(func.index()) {
                        *slot = false;
                    }
                }
            }
            if index.func_returns_complete != round_ret_complete {
                index.func_returns_complete = round_ret_complete;
                changed = true;
            }
            if !changed {
                break;
            }
        }

        // Certify which static/instance fields only ever receive closed concrete
        // `NewObject` values across closed non-external static receivers (with
        // zero dynamic property stores or external object escapes).
        let module_has_open_field_mutation = has_open_static_field_mutation(module);
        for &(func, object, name, value) in &prop_stores {
            if !index.is_sealed_instance_store(
                module_has_open_field_mutation,
                func,
                object,
                name,
                value,
            ) {
                unsealed_instance_field_names.insert(name);
            }
        }
        for (_call_iid, wsite) in reactive.wrapper_method_calls_iter() {
            let WrapperMethodOp::Set(val_arg) = wsite.op else {
                continue;
            };
            let Some(ValueDef::Inst(recv_iid)) = module.value(wsite.recv).map(|v| v.def) else {
                continue;
            };
            let Some(Op::LoadProp {
                object: base_obj,
                name: backing_prop,
            }) = module.inst(recv_iid).map(|i| &i.op)
            else {
                continue;
            };
            if !index.is_sealed_instance_store(
                module_has_open_field_mutation,
                wsite.func,
                *base_obj,
                *backing_prop,
                val_arg,
            ) {
                unsealed_instance_field_names.insert(*backing_prop);
            }
        }
        for &(func, key, value) in &static_field_stores {
            if !index.is_sealed_static_store(module_has_open_field_mutation, func, key, value) {
                unsealed_static_class_fields.insert(key);
            }
        }
        index.unsealed_instance_field_names = unsealed_instance_field_names;
        index.unsealed_static_class_fields = unsealed_static_class_fields;

        index
    }

    /// Resolve a call site that the base SSA def-chain trace could not resolve.
    /// Returns a sorted, deduplicated list of target [`FuncId`]s.
    pub(crate) fn resolve_call(
        &self,
        caller: FuncId,
        callee: ValueId,
        kind: CallKind,
    ) -> Vec<FuncId> {
        let mut targets = BTreeSet::new();
        match kind {
            CallKind::Super
            | CallKind::SuperArrow
            | CallKind::SuperSpread
            | CallKind::SuperForwardAllArgs => {
                let owned_ctors = self
                    .ctor_to_classes
                    .get(caller.index())
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                if !owned_ctors.is_empty() {
                    for &cid in owned_ctors {
                        if let Some(cls) = self.classes.get(cid.index()) {
                            for &sc in &cls.super_classes {
                                if let Some(ctor) =
                                    self.classes.get(sc.index()).and_then(|scls| scls.ctor)
                                {
                                    targets.insert(ctor);
                                }
                            }
                        }
                    }
                } else {
                    for p in self.infer_prov(caller, callee) {
                        match p {
                            Prov::Callable(f) if f != caller => {
                                let f_ctors = self
                                    .ctor_to_classes
                                    .get(f.index())
                                    .map(Vec::as_slice)
                                    .unwrap_or(&[]);
                                if !f_ctors.is_empty() {
                                    for &cid in f_ctors {
                                        if let Some(cls) = self.classes.get(cid.index()) {
                                            for &sc in &cls.super_classes {
                                                if let Some(ctor) = self
                                                    .classes
                                                    .get(sc.index())
                                                    .and_then(|scls| scls.ctor)
                                                    && ctor != caller
                                                {
                                                    targets.insert(ctor);
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    targets.insert(f);
                                }
                            }
                            Prov::ClassObj(sc) => {
                                let caller_cls = self
                                    .super_owner
                                    .get(caller.index())
                                    .copied()
                                    .flatten()
                                    .map(|(c, _)| c);
                                if caller_cls == Some(sc) {
                                    if let Some(cls) = self.classes.get(sc.index()) {
                                        for &sup in &cls.super_classes {
                                            if let Some(ctor) =
                                                self.classes.get(sup.index()).and_then(|s| s.ctor)
                                                && ctor != caller
                                            {
                                                targets.insert(ctor);
                                            }
                                        }
                                    }
                                } else if let Some(ctor) =
                                    self.classes.get(sc.index()).and_then(|scls| scls.ctor)
                                    && ctor != caller
                                {
                                    targets.insert(ctor);
                                }
                            }
                            _ => {}
                        }
                    }
                    if targets.is_empty()
                        && let Some((cid, _)) =
                            self.super_owner.get(caller.index()).copied().flatten()
                        && let Some(cls) = self.classes.get(cid.index())
                    {
                        for &sc in &cls.super_classes {
                            if let Some(ctor) =
                                self.classes.get(sc.index()).and_then(|scls| scls.ctor)
                                && ctor != caller
                            {
                                targets.insert(ctor);
                            }
                        }
                    }
                }
            }
            CallKind::New | CallKind::NewSpread => {
                for p in self.infer_prov(caller, callee) {
                    match p {
                        Prov::ClassObj(c) => {
                            if let Some(ctor) = self.classes.get(c.index()).and_then(|cls| cls.ctor)
                            {
                                targets.insert(ctor);
                            }
                        }
                        Prov::Callable(f) => {
                            targets.insert(f);
                        }
                        _ => {}
                    }
                }
            }
            _ => {
                for p in self.infer_prov(caller, callee) {
                    if let Prov::Callable(f) = p {
                        targets.insert(f);
                    }
                }
            }
        }
        targets.into_iter().collect()
    }

    #[inline]
    fn canonical_class_id(&self, cid: ClassId) -> ClassId {
        self.canonical_static_record
            .get(cid.index())
            .copied()
            .unwrap_or(cid)
    }

    #[inline]
    fn is_subtype(&self, sub: ClassId, sup: ClassId) -> bool {
        is_static_subtype_of_with(self.module, sub, sup, Some(&self.canonical_static_record))
    }

    fn is_sealed_instance_store(
        &self,
        module_has_open_field_mutation: bool,
        func: FuncId,
        object: ValueId,
        name: Sym,
        value: ValueId,
    ) -> bool {
        if module_has_open_field_mutation {
            return false;
        }
        let (obj_provs, obj_complete) = self.infer_prov_inner(func, object);
        if !obj_complete {
            return false;
        }
        if obj_provs.is_empty() {
            return is_static_null_val(self.module, object);
        }
        for &p in &obj_provs {
            let (Prov::ClassInst(recv_cdef) | Prov::ConeInst(recv_cdef)) = p else {
                return false;
            };
            let Some(raw_rcid) = self
                .classes
                .get(recv_cdef.index())
                .and_then(|c| c.static_record)
            else {
                return false;
            };
            let canon_rcid = self.canonical_class_id(raw_rcid);
            if self
                .module
                .class(canon_rcid)
                .is_none_or(|cls| cls.is_external())
            {
                return false;
            }
        }
        if is_static_null_val(self.module, value) {
            return true;
        }
        let Some(val_rcids) = self.trace_closed_local_new_objects(func, value) else {
            return false;
        };
        for &val_rcid in &val_rcids {
            let canon_val = self.canonical_class_id(val_rcid);
            let Some(val_cdef) = self
                .record_to_class_def
                .get(canon_val.index())
                .copied()
                .flatten()
            else {
                return false;
            };
            for &p in &obj_provs {
                if let Prov::ClassInst(recv_cdef) | Prov::ConeInst(recv_cdef) = p {
                    let recorded = self
                        .instance_fields
                        .get(&(recv_cdef, name))
                        .is_some_and(|fset| fset.contains(&Prov::ClassInst(val_cdef)));
                    if !recorded {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn is_sealed_static_store(
        &self,
        module_has_open_field_mutation: bool,
        func: FuncId,
        key: (Sym, Sym),
        value: ValueId,
    ) -> bool {
        if module_has_open_field_mutation {
            return false;
        }
        if is_static_null_val(self.module, value) {
            return true;
        }
        let Some(val_rcids) = self.trace_closed_local_new_objects(func, value) else {
            return false;
        };
        let Some(fset) = self.static_class_fields.get(&key) else {
            return false;
        };
        for &val_rcid in &val_rcids {
            let canon_val = self.canonical_class_id(val_rcid);
            let Some(val_cdef) = self
                .record_to_class_def
                .get(canon_val.index())
                .copied()
                .flatten()
            else {
                return false;
            };
            if !fset.contains(&Prov::ClassInst(val_cdef)) {
                return false;
            }
        }
        true
    }

    /// Iterative bounded provenance inference (`<= 64` pops, zero call-stack recursion).
    pub(crate) fn infer_prov(&self, root_func: FuncId, root_val: ValueId) -> BTreeSet<Prov> {
        self.infer_prov_inner(root_func, root_val).0
    }

    /// Iterative bounded provenance inference returning `(provs, is_complete)`.
    /// `is_complete` is `true` only when every reachable non-null value path is
    /// resolved without step/set-size truncation or open/untyped leaves.
    fn infer_prov_inner(&self, root_func: FuncId, root_val: ValueId) -> (BTreeSet<Prov>, bool) {
        let mut frames = vec![EvalFrame {
            origin: Some((root_func, root_val)),
            work: vec![(root_func, root_val)],
            visited: HashSet::new(),
            out: BTreeSet::new(),
            truncated: false,
            incomplete: false,
            cont: FrameCont::Root,
        }];
        let mut memo: HashMap<(FuncId, ValueId), (BTreeSet<Prov>, bool)> = HashMap::new();
        let mut steps = 0usize;

        while let Some(top_idx) = frames.len().checked_sub(1) {
            if let Some((func, val)) = frames[top_idx].work.pop() {
                if !frames[top_idx].visited.insert((func, val)) {
                    continue;
                }
                if frames[top_idx].out.len() >= MAX_PROV_SET || steps >= MAX_STEPS {
                    frames[top_idx].truncated = true;
                    frames[top_idx].work.clear();
                    continue;
                }
                if let Some((cached_out, cached_inc)) = memo.get(&(func, val)) {
                    let fr = &mut frames[top_idx];
                    union_prov_set_checked(&mut fr.out, cached_out, &mut fr.truncated);
                    fr.incomplete |= *cached_inc;
                    continue;
                }
                steps += 1;

                if is_static_null_val(self.module, val) {
                    continue;
                }
                let Some(v) = self.module.value(val) else {
                    frames[top_idx].incomplete = true;
                    continue;
                };
                let mut add_static_ty_fallback = false;
                match v.def {
                    ValueDef::Param(_) => {
                        if self.this_param_of.get(func.index()).copied().flatten() == Some(val) {
                            if let Some((cid, is_static)) =
                                self.method_owner.get(func.index()).copied().flatten()
                            {
                                let p = if is_static {
                                    Prov::ClassObj(cid)
                                } else if self
                                    .classes
                                    .get(cid.index())
                                    .is_some_and(|c| c.static_record.is_some())
                                {
                                    Prov::ConeInst(cid)
                                } else {
                                    Prov::ClassInst(cid)
                                };
                                let fr = &mut frames[top_idx];
                                insert_prov_checked(&mut fr.out, p, &mut fr.truncated);
                            } else {
                                add_static_ty_fallback = true;
                            }
                        } else if self.func_obj_param_of.get(func.index()).copied().flatten()
                            == Some(val)
                        {
                            let fr = &mut frames[top_idx];
                            insert_prov_checked(
                                &mut fr.out,
                                Prov::Callable(func),
                                &mut fr.truncated,
                            );
                        } else {
                            add_static_ty_fallback = true;
                        }
                    }
                    ValueDef::ExceptionParam(_) => {
                        add_static_ty_fallback = true;
                    }
                    ValueDef::Const(c) => {
                        if let Some(Const::MethodRef { func: f, .. }) = self.module.consts.get(c) {
                            let fr = &mut frames[top_idx];
                            insert_prov_checked(&mut fr.out, Prov::Callable(*f), &mut fr.truncated);
                        } else {
                            add_static_ty_fallback = true;
                        }
                    }
                    ValueDef::Inst(iid) => {
                        let Some(inst) = self.module.inst(iid) else {
                            frames[top_idx].incomplete = true;
                            continue;
                        };
                        match &inst.op {
                            Op::LoadFunction => {
                                let fr = &mut frames[top_idx];
                                insert_prov_checked(
                                    &mut fr.out,
                                    Prov::Callable(func),
                                    &mut fr.truncated,
                                );
                            }
                            Op::LoadConst(c) => {
                                if let Some(Const::MethodRef { func: f, .. }) =
                                    self.module.consts.get(*c)
                                {
                                    let fr = &mut frames[top_idx];
                                    insert_prov_checked(
                                        &mut fr.out,
                                        Prov::Callable(*f),
                                        &mut fr.truncated,
                                    );
                                } else {
                                    frames[top_idx].incomplete = true;
                                }
                            }
                            Op::Mov { src }
                            | Op::EtsNullCheck { val: src }
                            | Op::ThrowUndefinedIfHole { value: src, .. }
                            | Op::ThrowUndefinedIfHoleWithName { value: src, .. }
                            | Op::ThrowIfNotObject { value: src, .. }
                            | Op::ThrowIfSuperNotCalled { value: src, .. } => {
                                frames[top_idx].work.push((func, *src));
                            }
                            Op::Await { value: src, .. } | Op::AwaitUncaught { value: src, .. } => {
                                frames[top_idx].incomplete = true;
                                frames[top_idx].work.push((func, *src));
                            }
                            Op::EtsAsyncOp {
                                kind:
                                    EtsAsyncKind::Await | EtsAsyncKind::Unpack | EtsAsyncKind::Resolve,
                                arg: Some(src),
                            } => {
                                frames[top_idx].work.push((func, *src));
                            }
                            Op::NewObject { class }
                            | Op::NewArray {
                                array_class: class, ..
                            } => {
                                let canon = self.canonical_class_id(*class);
                                if let Some(cid) = self
                                    .record_to_class_def
                                    .get(canon.index())
                                    .copied()
                                    .flatten()
                                {
                                    let fr = &mut frames[top_idx];
                                    insert_prov_checked(
                                        &mut fr.out,
                                        Prov::ClassInst(cid),
                                        &mut fr.truncated,
                                    );
                                } else {
                                    frames[top_idx].incomplete = true;
                                }
                            }
                            Op::CheckCast {
                                val: src, target, ..
                            } => {
                                let sub = (func, *src);
                                if let Some((cached_out, cached_inc)) = memo.get(&sub).cloned() {
                                    self.apply_check_cast_frame(
                                        &cached_out,
                                        cached_inc,
                                        false,
                                        *target,
                                        &mut frames[top_idx],
                                    );
                                } else if !frames.iter().any(|fr| fr.origin == Some(sub)) {
                                    frames.push(EvalFrame {
                                        origin: Some(sub),
                                        work: vec![sub],
                                        visited: HashSet::new(),
                                        out: BTreeSet::new(),
                                        truncated: false,
                                        incomplete: false,
                                        cont: FrameCont::CheckCast { target: *target },
                                    });
                                } else {
                                    frames[top_idx].truncated = true;
                                }
                            }
                            Op::ResumeGenerator { genobj } => {
                                frames[top_idx].incomplete = true;
                                for awaited in
                                    awaited_values_for_resume(self.module, func, iid, *genobj)
                                {
                                    frames[top_idx].work.push((func, awaited));
                                }
                            }
                            Op::Phi { entries } => {
                                if entries.is_empty() {
                                    frames[top_idx].incomplete = true;
                                } else {
                                    for (_, incoming) in entries {
                                        frames[top_idx].work.push((func, *incoming));
                                    }
                                }
                            }
                            Op::AllocClosure { func: inner }
                            | Op::CreateGenerator { func: inner }
                            | Op::CreateAsyncGenerator { func: inner }
                            | Op::DefineMethod { func: inner, .. } => {
                                frames[top_idx].work.push((func, *inner));
                            }
                            Op::DefineFunc { body, .. } => {
                                let fr = &mut frames[top_idx];
                                insert_prov_checked(
                                    &mut fr.out,
                                    Prov::Callable(*body),
                                    &mut fr.truncated,
                                );
                            }
                            Op::DefineClass(_) | Op::DefineSendableClass(_) => {
                                if let Some(cid) =
                                    self.class_by_inst.get(iid.index()).copied().flatten()
                                {
                                    let fr = &mut frames[top_idx];
                                    insert_prov_checked(
                                        &mut fr.out,
                                        Prov::ClassObj(cid),
                                        &mut fr.truncated,
                                    );
                                } else {
                                    frames[top_idx].incomplete = true;
                                }
                            }
                            Op::AllocObject { .. } => {
                                let fr = &mut frames[top_idx];
                                insert_prov_checked(
                                    &mut fr.out,
                                    Prov::ObjLit(iid),
                                    &mut fr.truncated,
                                );
                            }
                            Op::LoadModuleVar { index, kind } => {
                                frames[top_idx].incomplete = true;
                                if *kind == ModuleVarKind::SendableClass {
                                    if let Some(cid) = self
                                        .enclosing_sendable_class
                                        .get(func.index())
                                        .copied()
                                        .flatten()
                                    {
                                        let fr = &mut frames[top_idx];
                                        insert_prov_checked(
                                            &mut fr.out,
                                            Prov::ClassObj(cid),
                                            &mut fr.truncated,
                                        );
                                    } else if self.links.has_multi_record_esm()
                                        && let Some(record_cid) = self.links.func_class(func)
                                    {
                                        let sr = ModuleSlotRef {
                                            class_id: record_cid,
                                            slot: *index,
                                        };
                                        for &(def_fn, def_val) in self.links.stored_values(sr) {
                                            frames[top_idx].work.push((def_fn, def_val));
                                        }
                                    }
                                } else if kind.is_local() {
                                    if self.links.has_multi_record_esm()
                                        && let Some(record_cid) = self.links.func_class(func)
                                    {
                                        let sr = ModuleSlotRef {
                                            class_id: record_cid,
                                            slot: *index,
                                        };
                                        for &(def_fn, def_val) in self.links.stored_values(sr) {
                                            frames[top_idx].work.push((def_fn, def_val));
                                        }
                                    }
                                } else if let Some(record_cid) = self.links.func_class(func)
                                    && let Some(target) =
                                        self.links.external_load(record_cid, *index)
                                {
                                    for &slot_ref in &target.slots {
                                        for &(def_fn, def_val) in self.links.stored_values(slot_ref)
                                        {
                                            frames[top_idx].work.push((def_fn, def_val));
                                        }
                                    }
                                    for &ns_cid in &target.namespace_classes {
                                        let fr = &mut frames[top_idx];
                                        insert_prov_checked(
                                            &mut fr.out,
                                            Prov::ModuleNs(ns_cid),
                                            &mut fr.truncated,
                                        );
                                    }
                                }
                            }
                            Op::GetModuleNamespace { index } => {
                                frames[top_idx].incomplete = true;
                                if let Some(record_cid) = self.links.func_class(func)
                                    && let Some(target_cid) =
                                        self.links.namespace_target(record_cid, *index)
                                {
                                    let fr = &mut frames[top_idx];
                                    insert_prov_checked(
                                        &mut fr.out,
                                        Prov::ModuleNs(target_cid),
                                        &mut fr.truncated,
                                    );
                                }
                            }
                            Op::GetLexVar { slot, .. } => {
                                frames[top_idx].incomplete = true;
                                if let Some(env_sites) = self.get_lex_sites.get(&iid) {
                                    for &env_site in env_sites {
                                        if let Some(stores) =
                                            self.lex_stores.get(&(env_site, *slot))
                                        {
                                            for &(def_fn, def_val) in stores {
                                                frames[top_idx].work.push((def_fn, def_val));
                                            }
                                        }
                                    }
                                }
                            }
                            Op::LoadSuper {
                                key: SuperKey::Name(name),
                                ..
                            } => {
                                frames[top_idx].incomplete = true;
                                if let Some((cid, is_static)) =
                                    self.super_owner.get(func.index()).copied().flatten()
                                {
                                    self.lookup_super_member(
                                        cid,
                                        is_static,
                                        *name,
                                        &mut frames[top_idx].out,
                                    );
                                }
                            }
                            Op::LoadProp { object, name }
                            | Op::EtsLoadByName {
                                obj: object,
                                field: name,
                            } => {
                                frames[top_idx].incomplete = true;
                                let sub = (func, *object);
                                if let Some((cached_out, _)) = memo.get(&sub).cloned() {
                                    self.apply_load_prop(&cached_out, *name, &mut frames[top_idx]);
                                } else if !frames.iter().any(|fr| fr.origin == Some(sub)) {
                                    frames.push(EvalFrame {
                                        origin: Some(sub),
                                        work: vec![sub],
                                        visited: HashSet::new(),
                                        out: BTreeSet::new(),
                                        truncated: false,
                                        incomplete: false,
                                        cont: FrameCont::LoadProp { name: *name },
                                    });
                                } else {
                                    frames[top_idx].truncated = true;
                                }
                            }
                            Op::LoadField { obj, class, field } => {
                                frames[top_idx].incomplete = true;
                                if let Some(fname) = resolve_field_sym(self.module, *class, *field)
                                {
                                    let sub = (func, *obj);
                                    if let Some((cached_out, _)) = memo.get(&sub).cloned() {
                                        self.apply_load_prop(
                                            &cached_out,
                                            fname,
                                            &mut frames[top_idx],
                                        );
                                    } else if !frames.iter().any(|fr| fr.origin == Some(sub)) {
                                        frames.push(EvalFrame {
                                            origin: Some(sub),
                                            work: vec![sub],
                                            visited: HashSet::new(),
                                            out: BTreeSet::new(),
                                            truncated: false,
                                            incomplete: false,
                                            cont: FrameCont::LoadProp { name: fname },
                                        });
                                    } else {
                                        frames[top_idx].truncated = true;
                                    }
                                }
                            }
                            Op::LoadStaticField { class, field } => {
                                frames[top_idx].incomplete = true;
                                if let Some((decl_cid, key)) =
                                    canonical_static_field_decl_and_key(self.module, *class, *field)
                                {
                                    if let Some(fset) = self.static_class_fields.get(&key) {
                                        let fr = &mut frames[top_idx];
                                        union_prov_set_checked(
                                            &mut fr.out,
                                            fset,
                                            &mut fr.truncated,
                                        );
                                    }
                                    let canon_decl = self.canonical_class_id(decl_cid);
                                    if self
                                        .module
                                        .class(canon_decl)
                                        .is_none_or(|c| c.is_external())
                                    {
                                        add_static_ty_fallback = true;
                                    }
                                } else {
                                    add_static_ty_fallback = true;
                                }
                            }
                            Op::CallStatic { callee, .. } => {
                                let is_bodyless =
                                    self.module.func(*callee).is_none_or(|fd| fd.is_bodyless());
                                if is_bodyless {
                                    add_static_ty_fallback = true;
                                } else {
                                    if !self
                                        .func_returns_complete
                                        .get(callee.index())
                                        .copied()
                                        .unwrap_or(false)
                                    {
                                        frames[top_idx].incomplete = true;
                                    }
                                    if let Some(rets) = self.func_returns.get(callee.index()) {
                                        let fr = &mut frames[top_idx];
                                        union_prov_set_checked(
                                            &mut fr.out,
                                            rets,
                                            &mut fr.truncated,
                                        );
                                    }
                                }
                            }
                            Op::CallVirt {
                                callee, receiver, ..
                            } => {
                                frames[top_idx].incomplete = true;
                                let sub = (func, *receiver);
                                if let Some((cached_out, _)) = memo.get(&sub).cloned() {
                                    self.apply_call_virt_result(
                                        &cached_out,
                                        *callee,
                                        &mut frames[top_idx].out,
                                    );
                                } else if !frames.iter().any(|fr| fr.origin == Some(sub)) {
                                    frames.push(EvalFrame {
                                        origin: Some(sub),
                                        work: vec![sub],
                                        visited: HashSet::new(),
                                        out: BTreeSet::new(),
                                        truncated: false,
                                        incomplete: false,
                                        cont: FrameCont::CallVirt { callee: *callee },
                                    });
                                } else {
                                    frames[top_idx].truncated = true;
                                }
                            }
                            Op::EtsCallByName {
                                receiver,
                                method,
                                args,
                            } => {
                                frames[top_idx].incomplete = true;
                                let sub = (func, *receiver);
                                if let Some((cached_out, _)) = memo.get(&sub).cloned() {
                                    self.apply_ets_call_by_name_result(
                                        &cached_out,
                                        *method,
                                        args.len(),
                                        &mut frames[top_idx].out,
                                    );
                                } else if !frames.iter().any(|fr| fr.origin == Some(sub)) {
                                    frames.push(EvalFrame {
                                        origin: Some(sub),
                                        work: vec![sub],
                                        visited: HashSet::new(),
                                        out: BTreeSet::new(),
                                        truncated: false,
                                        incomplete: false,
                                        cont: FrameCont::EtsCallByName {
                                            method: *method,
                                            explicit_arity: args.len(),
                                        },
                                    });
                                } else {
                                    frames[top_idx].truncated = true;
                                }
                            }
                            Op::Call {
                                callee, args, kind, ..
                            } => {
                                frames[top_idx].incomplete = true;
                                if let Some(wcall) = self.reactive.wrapper_call(iid) {
                                    match wcall.kind {
                                        ReactiveWrapperKind::ObservedLocal
                                        | ReactiveWrapperKind::SynchedOneWay
                                        | ReactiveWrapperKind::SynchedTwoWay
                                        | ReactiveWrapperKind::SynchedObjectLink => {
                                            if let Some(init_v) = wcall.init_arg {
                                                frames[top_idx].work.push((func, init_v));
                                            }
                                        }
                                        ReactiveWrapperKind::ContextConsume { alias } => {
                                            for prov_site in self.reactive.providers_for(alias) {
                                                frames[top_idx]
                                                    .work
                                                    .push((prov_site.func, prov_site.value));
                                            }
                                        }
                                        ReactiveWrapperKind::ChannelBacked => {}
                                    }
                                    continue;
                                }
                                if let Some(raw_arg) = self.reactive.get_raw_object_arg(iid) {
                                    frames[top_idx].work.push((func, raw_arg));
                                    continue;
                                }
                                if self.reactive.is_observed_decorator_call(iid)
                                    && let [arg0] = args.as_slice()
                                {
                                    frames[top_idx].work.push((func, *arg0));
                                    continue;
                                }
                                if let Some(wsite) = self.reactive.wrapper_method_call(iid)
                                    && wsite.op == WrapperMethodOp::Get
                                {
                                    frames[top_idx].work.push((func, wsite.recv));
                                }
                                if matches!(
                                    kind,
                                    CallKind::Super
                                        | CallKind::SuperForwardAllArgs
                                        | CallKind::SuperSpread
                                        | CallKind::SuperArrow
                                ) {
                                    if let Some(cids) = self.ctor_to_classes.get(func.index()) {
                                        for &cid in cids {
                                            insert_prov(
                                                &mut frames[top_idx].out,
                                                Prov::ClassInst(cid),
                                            );
                                            if let Some(cls) = self.classes.get(cid.index()) {
                                                for &sc in &cls.super_classes {
                                                    if let Some(sctor) = self
                                                        .classes
                                                        .get(sc.index())
                                                        .and_then(|s| s.ctor)
                                                        && let Some(srets) =
                                                            self.func_returns.get(sctor.index())
                                                    {
                                                        union_prov_set(
                                                            &mut frames[top_idx].out,
                                                            srets,
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                    } else if let Some((cid, false)) =
                                        self.super_owner.get(func.index()).copied().flatten()
                                    {
                                        insert_prov(&mut frames[top_idx].out, Prov::ClassInst(cid));
                                    }
                                    continue;
                                }
                                let sub = (func, *callee);
                                if let Some((cached_out, _)) = memo.get(&sub).cloned() {
                                    self.apply_call_result(
                                        &cached_out,
                                        *kind,
                                        &mut frames[top_idx].out,
                                    );
                                } else if !frames.iter().any(|fr| fr.origin == Some(sub)) {
                                    frames.push(EvalFrame {
                                        origin: Some(sub),
                                        work: vec![sub],
                                        visited: HashSet::new(),
                                        out: BTreeSet::new(),
                                        truncated: false,
                                        incomplete: false,
                                        cont: FrameCont::Call { kind: *kind },
                                    });
                                } else {
                                    frames[top_idx].truncated = true;
                                }
                            }
                            _ => {
                                add_static_ty_fallback = true;
                            }
                        }
                    }
                }
                if add_static_ty_fallback {
                    if let Ty::Static(StaticTy::Reference(rcid)) = &v.ty {
                        let canon = self.canonical_class_id(*rcid);
                        if let Some(cid) = self
                            .record_to_class_def
                            .get(canon.index())
                            .copied()
                            .flatten()
                        {
                            let fr = &mut frames[top_idx];
                            insert_prov_checked(
                                &mut fr.out,
                                Prov::ConeInst(cid),
                                &mut fr.truncated,
                            );
                        } else {
                            frames[top_idx].incomplete = true;
                        }
                    } else {
                        frames[top_idx].incomplete = true;
                    }
                }
            } else {
                let Some(finished) = frames.pop() else {
                    break;
                };
                if !finished.truncated
                    && steps < MAX_STEPS
                    && let Some(origin) = finished.origin
                {
                    memo.insert(origin, (finished.out.clone(), finished.incomplete));
                }
                match finished.cont {
                    FrameCont::Root => {
                        let is_complete =
                            !finished.truncated && !finished.incomplete && steps < MAX_STEPS;
                        return (finished.out, is_complete);
                    }
                    FrameCont::LoadProp { name } => {
                        if let Some(parent) = frames.last_mut() {
                            parent.truncated |= finished.truncated;
                            parent.incomplete = true;
                            self.apply_load_prop(&finished.out, name, parent);
                        }
                    }
                    FrameCont::Call { kind } => {
                        if let Some(parent) = frames.last_mut() {
                            parent.truncated |= finished.truncated;
                            parent.incomplete = true;
                            self.apply_call_result(&finished.out, kind, &mut parent.out);
                        }
                    }
                    FrameCont::CheckCast { target } => {
                        if let Some(parent) = frames.last_mut() {
                            self.apply_check_cast_frame(
                                &finished.out,
                                finished.incomplete,
                                finished.truncated,
                                target,
                                parent,
                            );
                        }
                    }
                    FrameCont::CallVirt { callee } => {
                        if let Some(parent) = frames.last_mut() {
                            parent.truncated |= finished.truncated;
                            parent.incomplete = true;
                            self.apply_call_virt_result(&finished.out, callee, &mut parent.out);
                        }
                    }
                    FrameCont::EtsCallByName {
                        method,
                        explicit_arity,
                    } => {
                        if let Some(parent) = frames.last_mut() {
                            parent.truncated |= finished.truncated;
                            parent.incomplete = true;
                            self.apply_ets_call_by_name_result(
                                &finished.out,
                                method,
                                explicit_arity,
                                &mut parent.out,
                            );
                        }
                    }
                }
            }
        }

        (BTreeSet::new(), false)
    }

    fn apply_load_prop(&self, obj_provs: &BTreeSet<Prov>, name: Sym, frame: &mut EvalFrame) {
        for &p in obj_provs {
            if frame.out.len() >= MAX_PROV_SET {
                frame.truncated = true;
                break;
            }
            match p {
                Prov::ClassInst(c) => {
                    self.lookup_class_member(c, false, name, false, &mut frame.out);
                }
                Prov::ConeInst(c) => {
                    self.lookup_class_member(c, false, name, true, &mut frame.out);
                }
                Prov::ClassObj(c) => {
                    self.lookup_class_member(c, true, name, false, &mut frame.out);
                }
                Prov::ObjLit(alloc_iid) => {
                    if let Some(prop) = self.obj_lits.get(&(alloc_iid, name)) {
                        for &mfid in &prop.methods {
                            insert_prov_checked(
                                &mut frame.out,
                                Prov::Callable(mfid),
                                &mut frame.truncated,
                            );
                        }
                        for &(def_fn, def_val) in &prop.stores {
                            frame.work.push((def_fn, def_val));
                        }
                    }
                }
                Prov::ModuleNs(target_cid) => {
                    if let Some(exports) = self.links.namespace_exports(target_cid)
                        && let Some(slots) = exports.get(&name)
                    {
                        for &sr in slots {
                            for &(def_fn, def_val) in self.links.stored_values(sr) {
                                frame.work.push((def_fn, def_val));
                            }
                        }
                    }
                    if let Some(subs) = self.links.namespace_submodules(target_cid)
                        && let Some(sub_cids) = subs.get(&name)
                    {
                        for &scid in sub_cids {
                            insert_prov_checked(
                                &mut frame.out,
                                Prov::ModuleNs(scid),
                                &mut frame.truncated,
                            );
                        }
                    }
                }
                Prov::Callable(_) => {}
            }
        }
    }

    fn apply_call_result(
        &self,
        callee_provs: &BTreeSet<Prov>,
        kind: CallKind,
        out: &mut BTreeSet<Prov>,
    ) {
        if matches!(kind, CallKind::New | CallKind::NewSpread) {
            for &p in callee_provs {
                if let Prov::ClassObj(c) = p {
                    insert_prov(out, Prov::ClassInst(c));
                }
            }
        } else {
            for &p in callee_provs {
                if let Prov::Callable(f) = p
                    && let Some(rets) = self.func_returns.get(f.index())
                {
                    union_prov_set(out, rets);
                }
            }
        }
    }

    fn apply_check_cast_frame(
        &self,
        val_provs: &BTreeSet<Prov>,
        child_incomplete: bool,
        child_truncated: bool,
        target: ClassId,
        parent: &mut EvalFrame,
    ) {
        let canon_target = self.canonical_class_id(target);
        let target_cdef = self
            .record_to_class_def
            .get(canon_target.index())
            .copied()
            .flatten();
        for &p in val_provs {
            match p {
                Prov::ClassInst(cdef) => {
                    let keep = self
                        .classes
                        .get(cdef.index())
                        .and_then(|c| c.static_record)
                        .is_none_or(|rcid| self.is_subtype(rcid, canon_target));
                    if keep {
                        insert_prov_checked(&mut parent.out, p, &mut parent.truncated);
                    }
                }
                Prov::ConeInst(base_cdef) => {
                    let Some(raw_base) = self
                        .classes
                        .get(base_cdef.index())
                        .and_then(|c| c.static_record)
                    else {
                        if let Some(tcdef) = target_cdef {
                            insert_prov_checked(
                                &mut parent.out,
                                Prov::ConeInst(tcdef),
                                &mut parent.truncated,
                            );
                        } else {
                            parent.incomplete = true;
                        }
                        continue;
                    };
                    let canon_base = self.canonical_class_id(raw_base);
                    if self.is_subtype(canon_target, canon_base) {
                        if let Some(tcdef) = target_cdef {
                            insert_prov_checked(
                                &mut parent.out,
                                Prov::ConeInst(tcdef),
                                &mut parent.truncated,
                            );
                        } else {
                            parent.incomplete = true;
                        }
                    } else if self.is_subtype(canon_base, canon_target) {
                        insert_prov_checked(
                            &mut parent.out,
                            Prov::ConeInst(base_cdef),
                            &mut parent.truncated,
                        );
                    } else {
                        let base_is_iface = self
                            .module
                            .class(canon_base)
                            .is_some_and(|c| c.modifiers.contains(Modifiers::INTERFACE));
                        let target_is_iface = self
                            .module
                            .class(canon_target)
                            .is_some_and(|c| c.modifiers.contains(Modifiers::INTERFACE));
                        let base_is_ext = self
                            .module
                            .class(canon_base)
                            .is_none_or(|c| c.is_external());
                        let target_is_ext = self
                            .module
                            .class(canon_target)
                            .is_none_or(|c| c.is_external());
                        if base_is_iface || target_is_iface {
                            let cone = self.cached_static_subtype_cone(canon_base);
                            for &rcid in cone.iter() {
                                if self.is_subtype(rcid, canon_target) {
                                    if let Some(cdef) = self
                                        .record_to_class_def
                                        .get(rcid.index())
                                        .copied()
                                        .flatten()
                                    {
                                        insert_prov_checked(
                                            &mut parent.out,
                                            Prov::ConeInst(cdef),
                                            &mut parent.truncated,
                                        );
                                    } else {
                                        parent.incomplete = true;
                                    }
                                }
                            }
                            if base_is_ext || target_is_ext {
                                if let Some(tcdef) = target_cdef {
                                    insert_prov_checked(
                                        &mut parent.out,
                                        Prov::ConeInst(tcdef),
                                        &mut parent.truncated,
                                    );
                                } else {
                                    parent.incomplete = true;
                                }
                            }
                        } else if base_is_ext || target_is_ext {
                            if let Some(tcdef) = target_cdef {
                                insert_prov_checked(
                                    &mut parent.out,
                                    Prov::ConeInst(tcdef),
                                    &mut parent.truncated,
                                );
                            } else {
                                parent.incomplete = true;
                            }
                        }
                    }
                }
                _ => {
                    insert_prov_checked(&mut parent.out, p, &mut parent.truncated);
                }
            }
        }
        if child_incomplete || child_truncated {
            if let Some(tcdef) = target_cdef {
                insert_prov_checked(
                    &mut parent.out,
                    Prov::ConeInst(tcdef),
                    &mut parent.truncated,
                );
                if !parent.out.contains(&Prov::ConeInst(tcdef)) {
                    parent.incomplete = true;
                }
            } else {
                parent.incomplete = true;
            }
        }
    }

    fn apply_call_virt_result(
        &self,
        recv_provs: &BTreeSet<Prov>,
        callee: FuncId,
        out: &mut BTreeSet<Prov>,
    ) {
        for &p in recv_provs {
            let (cdef, exact_alloc) = match p {
                Prov::ClassInst(c) => (c, true),
                Prov::ConeInst(c) => (c, false),
                _ => continue,
            };
            let Some(raw_rcid) = self.classes.get(cdef.index()).and_then(|c| c.static_record)
            else {
                continue;
            };
            let rcid = self.canonical_class_id(raw_rcid);
            let is_exact_concrete = is_concrete_instantiable_static_class(self.module, rcid)
                && (exact_alloc
                    || self
                        .module
                        .class(rcid)
                        .is_some_and(|c| c.modifiers.contains(Modifiers::FINAL)));
            if is_exact_concrete {
                if let Some(tfid) = resolve_static_virtual_method_on_class_with(
                    self.module,
                    rcid,
                    callee,
                    Some(&self.canonical_static_record),
                ) && let Some(rets) = self.func_returns.get(tfid.index())
                {
                    union_prov_set(out, rets);
                }
            } else {
                for &tfid in self.collect_static_cha_virtual_targets(rcid, callee).iter() {
                    if let Some(rets) = self.func_returns.get(tfid.index()) {
                        union_prov_set(out, rets);
                    }
                }
            }
        }
    }

    fn apply_ets_call_by_name_result(
        &self,
        recv_provs: &BTreeSet<Prov>,
        method: Sym,
        explicit_arity: usize,
        out: &mut BTreeSet<Prov>,
    ) {
        for &p in recv_provs {
            let (cdef, exact_alloc) = match p {
                Prov::ClassInst(c) => (c, true),
                Prov::ConeInst(c) => (c, false),
                _ => continue,
            };
            let Some(raw_rcid) = self.classes.get(cdef.index()).and_then(|c| c.static_record)
            else {
                continue;
            };
            let rcid = self.canonical_class_id(raw_rcid);
            let is_exact_concrete = is_concrete_instantiable_static_class(self.module, rcid)
                && (exact_alloc
                    || self
                        .module
                        .class(rcid)
                        .is_some_and(|c| c.modifiers.contains(Modifiers::FINAL)));
            if is_exact_concrete {
                if let Some(tfid) = resolve_static_named_method_on_class_with(
                    self.module,
                    rcid,
                    method,
                    Some(explicit_arity),
                    Some(&self.canonical_static_record),
                ) && let Some(rets) = self.func_returns.get(tfid.index())
                {
                    union_prov_set(out, rets);
                }
            } else {
                for &tfid in self
                    .collect_static_cha_named_targets(rcid, method, Some(explicit_arity))
                    .iter()
                {
                    if let Some(rets) = self.func_returns.get(tfid.index()) {
                        union_prov_set(out, rets);
                    }
                }
            }
        }
    }

    /// Resolve a static [`Op::CallVirt`] site using bounded closed concrete
    /// receiver provenance first, falling back to full-cone static CHA over
    /// `effective_root_cid` (`#67`).
    pub(crate) fn resolve_call_virt(
        &self,
        caller: FuncId,
        callee: FuncId,
        receiver: ValueId,
    ) -> CallEdge {
        if let Some(concrete_classes) = self.trace_closed_static_receivers(caller, receiver, true) {
            let mut targets = BTreeSet::new();
            let mut all_internal = true;
            for ocid in concrete_classes {
                match resolve_static_virtual_method_on_class_with(
                    self.module,
                    ocid,
                    callee,
                    Some(&self.canonical_static_record),
                ) {
                    Some(tfid) if self.module.func(tfid).is_some_and(|fd| !fd.is_bodyless()) => {
                        targets.insert(tfid);
                    }
                    _ => {
                        all_internal = false;
                    }
                }
            }
            if targets.is_empty() {
                return CallEdge {
                    caller,
                    kind: CallKind::Dynamic,
                    edge_kind: CallEdgeKind::UnknownCallees,
                    targets: CallTargets::UnknownCallees,
                    resolution_complete: false,
                };
            }
            return CallEdge {
                caller,
                kind: CallKind::Dynamic,
                edge_kind: CallEdgeKind::ResolvedValueFlow,
                targets: CallTargets::Resolved(targets.into_iter().collect()),
                resolution_complete: all_internal,
            };
        }

        let Some(callee_fd) = self.module.func(callee) else {
            return CallEdge {
                caller,
                kind: CallKind::Dynamic,
                edge_kind: CallEdgeKind::UnknownCallees,
                targets: CallTargets::UnknownCallees,
                resolution_complete: false,
            };
        };
        let decl_owner = self.canonical_class_id(callee_fd.class_id);
        let effective_root_cid = self.canonical_class_id(
            self.narrowed_receiver_static_class(receiver, Some(decl_owner))
                .unwrap_or(decl_owner),
        );

        let targets = self.collect_static_cha_virtual_targets(effective_root_cid, callee);
        if targets.is_empty() {
            return CallEdge {
                caller,
                kind: CallKind::Dynamic,
                edge_kind: CallEdgeKind::UnknownCallees,
                targets: CallTargets::UnknownCallees,
                resolution_complete: false,
            };
        }

        let effective_root_is_final = self.module.class(effective_root_cid).is_some_and(|cls| {
            cls.modifiers.contains(Modifiers::FINAL)
                && is_concrete_instantiable_static_class(self.module, effective_root_cid)
        });
        CallEdge {
            caller,
            kind: CallKind::Dynamic,
            edge_kind: CallEdgeKind::ResolvedValueFlow,
            targets: CallTargets::Resolved(targets.to_vec()),
            resolution_complete: effective_root_is_final,
        }
    }

    /// Resolve an [`Op::EtsCallByName`] site against concrete receiver
    /// provenance or static `Reference(cid)` CHA cone (`#67`).
    pub(crate) fn resolve_ets_call_by_name(
        &self,
        caller: FuncId,
        receiver: ValueId,
        method: Sym,
        explicit_arity: usize,
    ) -> CallEdge {
        if let Some(concrete_classes) = self.trace_closed_static_receivers(caller, receiver, true) {
            let mut targets = BTreeSet::new();
            let mut all_internal = true;
            for ocid in concrete_classes {
                match resolve_static_named_method_on_class_with(
                    self.module,
                    ocid,
                    method,
                    Some(explicit_arity),
                    Some(&self.canonical_static_record),
                ) {
                    Some(tfid) if self.module.func(tfid).is_some_and(|fd| !fd.is_bodyless()) => {
                        targets.insert(tfid);
                    }
                    _ => {
                        all_internal = false;
                    }
                }
            }
            if targets.is_empty() {
                return CallEdge {
                    caller,
                    kind: CallKind::Dynamic,
                    edge_kind: CallEdgeKind::UnknownCallees,
                    targets: CallTargets::UnknownCallees,
                    resolution_complete: false,
                };
            }
            return CallEdge {
                caller,
                kind: CallKind::Dynamic,
                edge_kind: CallEdgeKind::ResolvedValueFlow,
                targets: CallTargets::Resolved(targets.into_iter().collect()),
                resolution_complete: all_internal,
            };
        }

        if let Some(raw_root_cid) = self.narrowed_receiver_static_class(receiver, None) {
            let effective_root_cid = self.canonical_class_id(raw_root_cid);
            let targets = self.collect_static_cha_named_targets(
                effective_root_cid,
                method,
                Some(explicit_arity),
            );
            if !targets.is_empty() {
                let effective_root_is_final =
                    self.module.class(effective_root_cid).is_some_and(|cls| {
                        cls.modifiers.contains(Modifiers::FINAL)
                            && is_concrete_instantiable_static_class(
                                self.module,
                                effective_root_cid,
                            )
                    });
                return CallEdge {
                    caller,
                    kind: CallKind::Dynamic,
                    edge_kind: CallEdgeKind::ResolvedValueFlow,
                    targets: CallTargets::Resolved(targets.to_vec()),
                    resolution_complete: effective_root_is_final,
                };
            }
        }

        // Heuristic bounded provenance fallback when `receiver` carries `Ty::Any`.
        let mut fallback_targets = BTreeSet::new();
        for p in self.infer_prov(caller, receiver) {
            match p {
                Prov::ClassInst(cdef) | Prov::ConeInst(cdef) => {
                    if let Some(rcid) = self.classes.get(cdef.index()).and_then(|c| c.static_record)
                    {
                        for &tfid in self
                            .collect_static_cha_named_targets(rcid, method, Some(explicit_arity))
                            .iter()
                        {
                            fallback_targets.insert(tfid);
                        }
                    } else {
                        let mut mprovs = BTreeSet::new();
                        self.lookup_class_member(cdef, false, method, true, &mut mprovs);
                        for mp in mprovs {
                            if let Prov::Callable(fid) = mp
                                && self.module.func(fid).is_some_and(|fd| !fd.is_bodyless())
                            {
                                fallback_targets.insert(fid);
                            }
                        }
                    }
                }
                Prov::ObjLit(alloc_iid) => {
                    if let Some(prop) = self.obj_lits.get(&(alloc_iid, method)) {
                        for &mfid in &prop.methods {
                            if self.module.func(mfid).is_some_and(|fd| !fd.is_bodyless()) {
                                fallback_targets.insert(mfid);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if fallback_targets.is_empty() {
            CallEdge {
                caller,
                kind: CallKind::Dynamic,
                edge_kind: CallEdgeKind::UnknownCallees,
                targets: CallTargets::UnknownCallees,
                resolution_complete: false,
            }
        } else {
            CallEdge {
                caller,
                kind: CallKind::Dynamic,
                edge_kind: CallEdgeKind::ResolvedValueFlow,
                targets: CallTargets::Resolved(fallback_targets.into_iter().collect()),
                resolution_complete: false,
            }
        }
    }

    fn narrowed_receiver_static_class(
        &self,
        receiver: ValueId,
        must_subtype_of: Option<ClassId>,
    ) -> Option<ClassId> {
        let mut candidates = Vec::new();
        if let Some(Ty::Static(StaticTy::Reference(rcid))) =
            self.module.value(receiver).map(|v| &v.ty)
        {
            candidates.push(self.canonical_class_id(*rcid));
        }
        let mut cur = receiver;
        let mut vis = HashSet::new();
        while vis.len() < MAX_STEPS && vis.insert(cur) {
            let Some(ValueDef::Inst(iid)) = self.module.value(cur).map(|v| v.def) else {
                break;
            };
            match self.module.inst(iid).map(|i| &i.op) {
                Some(Op::Mov { src } | Op::EtsNullCheck { val: src }) => cur = *src,
                Some(Op::CheckCast { target, .. }) => {
                    candidates.push(self.canonical_class_id(*target));
                    break;
                }
                _ => break,
            }
        }
        let bound_opt = must_subtype_of.map(|b| self.canonical_class_id(b));
        let mut best: Option<ClassId> = None;
        for cand in candidates {
            if self.module.class(cand).is_none() {
                continue;
            }
            if let Some(bound) = bound_opt
                && !self.is_subtype(cand, bound)
            {
                continue;
            }
            match best {
                None => best = Some(cand),
                Some(prev) => {
                    if cand != prev && self.is_subtype(cand, prev) {
                        best = Some(cand);
                    }
                }
            }
        }
        best
    }

    fn trace_closed_local_new_objects(
        &self,
        root_func: FuncId,
        root_val: ValueId,
    ) -> Option<BTreeSet<ClassId>> {
        self.trace_closed_static_receivers(root_func, root_val, false)
    }

    /// Iterative closed concrete static `NewObject` receiver tracer (`<= 64` steps).
    /// Returns `Some(concrete_classes)` (non-empty) only when every feasible
    /// non-null value path terminates at an internal, concrete `Op::NewObject`.
    fn trace_closed_static_receivers(
        &self,
        root_func: FuncId,
        root_val: ValueId,
        allow_sealed_fields: bool,
    ) -> Option<BTreeSet<ClassId>> {
        enum ClosedCont {
            Root,
            CheckCast { target: ClassId },
            LoadInstanceField { name: Sym },
        }
        struct ClosedFrame {
            origin: (FuncId, ValueId),
            work: Vec<(FuncId, ValueId)>,
            visited: HashSet<(FuncId, ValueId)>,
            out: BTreeSet<ClassId>,
            cont: ClosedCont,
        }

        let mut frames = vec![ClosedFrame {
            origin: (root_func, root_val),
            work: vec![(root_func, root_val)],
            visited: HashSet::new(),
            out: BTreeSet::new(),
            cont: ClosedCont::Root,
        }];
        let mut steps = 0usize;

        while let Some(top_idx) = frames.len().checked_sub(1) {
            if let Some((func, val)) = frames[top_idx].work.pop() {
                if !frames[top_idx].visited.insert((func, val)) {
                    continue;
                }
                if steps >= MAX_STEPS || frames[top_idx].out.len() >= MAX_PROV_SET {
                    return None;
                }
                steps += 1;

                if is_static_null_val(self.module, val) {
                    continue;
                }
                let v = self.module.value(val)?;
                let ValueDef::Inst(iid) = v.def else {
                    return None;
                };
                let inst = self.module.inst(iid)?;
                match &inst.op {
                    Op::NewObject { class } => {
                        let canon_cls = self.canonical_class_id(*class);
                        if !is_concrete_instantiable_static_class(self.module, canon_cls) {
                            return None;
                        }
                        frames[top_idx].out.insert(canon_cls);
                    }
                    Op::Mov { src } | Op::EtsNullCheck { val: src } => {
                        frames[top_idx].work.push((func, *src));
                    }
                    Op::EtsAsyncOp {
                        kind: EtsAsyncKind::Await | EtsAsyncKind::Unpack | EtsAsyncKind::Resolve,
                        arg: Some(src),
                    } => {
                        frames[top_idx].work.push((func, *src));
                    }
                    Op::Phi { entries } => {
                        if entries.is_empty() {
                            return None;
                        }
                        for (_, inc) in entries {
                            frames[top_idx].work.push((func, *inc));
                        }
                    }
                    Op::CheckCast {
                        val: src, target, ..
                    } => {
                        let sub = (func, *src);
                        if frames.iter().any(|fr| fr.origin == sub) {
                            return None;
                        }
                        frames.push(ClosedFrame {
                            origin: sub,
                            work: vec![sub],
                            visited: HashSet::new(),
                            out: BTreeSet::new(),
                            cont: ClosedCont::CheckCast { target: *target },
                        });
                    }
                    Op::CallStatic { callee, .. } => {
                        let cfd = self.module.func(*callee)?;
                        if cfd.is_bodyless() || cfd.blocks.is_empty() {
                            return None;
                        }
                        let mut ret_vals = Vec::new();
                        for &b in &cfd.blocks {
                            let Some(bb) = self.module.block(b) else {
                                continue;
                            };
                            for &ciid in &bb.insts {
                                let Some(cinst) = self.module.inst(ciid) else {
                                    continue;
                                };
                                match &cinst.op {
                                    Op::Return { value: Some(rv) } => ret_vals.push(*rv),
                                    Op::AsyncResolve { .. }
                                    | Op::SuspendGenerator { .. }
                                    | Op::EtsAsyncOp {
                                        kind: EtsAsyncKind::Resolve,
                                        ..
                                    } => return None,
                                    _ => {}
                                }
                            }
                        }
                        if ret_vals.is_empty() {
                            return None;
                        }
                        for rv in ret_vals {
                            frames[top_idx].work.push((*callee, rv));
                        }
                    }
                    Op::LoadStaticField { class, field } if allow_sealed_fields => {
                        let (decl_cid, key) =
                            canonical_static_field_decl_and_key(self.module, *class, *field)?;
                        let canon_decl = self.canonical_class_id(decl_cid);
                        if self
                            .module
                            .class(canon_decl)
                            .is_none_or(|c| c.is_external())
                        {
                            return None;
                        }
                        if self.unsealed_static_class_fields.contains(&key) {
                            return None;
                        }
                        let fset = self.static_class_fields.get(&key)?;
                        if fset.is_empty() {
                            return None;
                        }
                        for &p in fset {
                            let Prov::ClassInst(cdef) = p else {
                                return None;
                            };
                            let raw_rcid = self.classes.get(cdef.index())?.static_record?;
                            let rcid = self.canonical_class_id(raw_rcid);
                            if !is_concrete_instantiable_static_class(self.module, rcid) {
                                return None;
                            }
                            frames[top_idx].out.insert(rcid);
                        }
                    }
                    Op::LoadField { obj, class, field } if allow_sealed_fields => {
                        let fname = resolve_field_sym(self.module, *class, *field)?;
                        if self.unsealed_instance_field_names.contains(&fname) {
                            return None;
                        }
                        let sub = (func, *obj);
                        if frames.iter().any(|fr| fr.origin == sub) {
                            return None;
                        }
                        frames.push(ClosedFrame {
                            origin: sub,
                            work: vec![sub],
                            visited: HashSet::new(),
                            out: BTreeSet::new(),
                            cont: ClosedCont::LoadInstanceField { name: fname },
                        });
                    }
                    Op::EtsLoadByName { obj, field } if allow_sealed_fields => {
                        if self.unsealed_instance_field_names.contains(field) {
                            return None;
                        }
                        let sub = (func, *obj);
                        if frames.iter().any(|fr| fr.origin == sub) {
                            return None;
                        }
                        frames.push(ClosedFrame {
                            origin: sub,
                            work: vec![sub],
                            visited: HashSet::new(),
                            out: BTreeSet::new(),
                            cont: ClosedCont::LoadInstanceField { name: *field },
                        });
                    }
                    _ => return None,
                }
            } else {
                let finished = frames.pop()?;
                if finished.out.is_empty() {
                    return None;
                }
                match finished.cont {
                    ClosedCont::Root => return Some(finished.out),
                    ClosedCont::CheckCast { target } => {
                        let parent = frames.last_mut()?;
                        let canon_target = self.canonical_class_id(target);
                        let mut any_kept = false;
                        for rcid in finished.out {
                            if self.is_subtype(rcid, canon_target) {
                                parent.out.insert(rcid);
                                any_kept = true;
                            }
                        }
                        if !any_kept {
                            return None;
                        }
                    }
                    ClosedCont::LoadInstanceField { name } => {
                        let parent = frames.last_mut()?;
                        let mut any_loaded = false;
                        for recv_rcid in finished.out {
                            let canon_recv = self.canonical_class_id(recv_rcid);
                            let cdef = self
                                .record_to_class_def
                                .get(canon_recv.index())
                                .copied()
                                .flatten()?;
                            let mut anc_q = VecDeque::from([cdef]);
                            let mut vis_anc = HashSet::from([cdef]);
                            let mut found_for_recv = false;
                            while let Some(cur_cdef) = anc_q.pop_front() {
                                if let Some(fset) = self.instance_fields.get(&(cur_cdef, name)) {
                                    for &p in fset {
                                        let Prov::ClassInst(val_cdef) = p else {
                                            return None;
                                        };
                                        let raw_val_rcid =
                                            self.classes.get(val_cdef.index())?.static_record?;
                                        let val_rcid = self.canonical_class_id(raw_val_rcid);
                                        if !is_concrete_instantiable_static_class(
                                            self.module,
                                            val_rcid,
                                        ) {
                                            return None;
                                        }
                                        parent.out.insert(val_rcid);
                                        found_for_recv = true;
                                        any_loaded = true;
                                    }
                                }
                                if let Some(cls) = self.classes.get(cur_cdef.index()) {
                                    for &sc in &cls.super_classes {
                                        if vis_anc.insert(sc) {
                                            anc_q.push_back(sc);
                                        }
                                    }
                                }
                            }
                            if !found_for_recv {
                                return None;
                            }
                        }
                        if !any_loaded {
                            return None;
                        }
                    }
                }
            }
        }
        None
    }

    /// Collect all concrete non-bodyless (`!fd.is_bodyless()`) targets across
    /// the full transitive subtype cone of `effective_root_cid` for `declared_callee`.
    /// Cached per `(canonical_root_cid, declared_callee)` and computed in
    /// `O(|cone| + depth(effective_root_cid))` over pre-indexed `sub_classes`
    /// with amortized class-chain and transitive-interface memoization (zero recursion).
    fn collect_static_cha_virtual_targets(
        &self,
        effective_root_cid: ClassId,
        declared_callee: FuncId,
    ) -> Rc<[FuncId]> {
        let canon_root = self.canonical_class_id(effective_root_cid);
        if let Some(hit) = self
            .cha_virtual_cache
            .borrow()
            .get(&(canon_root, declared_callee))
            .cloned()
        {
            return hit;
        }
        let Some(decl_fd) = self.module.func(declared_callee) else {
            return Rc::from([]);
        };
        if !is_virtual_candidate_func(self.module, decl_fd) {
            return Rc::from([]);
        }

        let mut targets = BTreeSet::new();
        let cone_rcids = self.cached_static_subtype_cone(canon_root);
        // Memoized class-chain lookup: `None` = not declared on class chain,
        // `Some(None)` = shadowed by `Modifiers::ABSTRACT`, `Some(Some(fid))` = resolved concrete `fid`.
        let mut chain_memo: HashMap<ClassId, Option<Option<FuncId>>> = HashMap::new();
        let mut chain_stack: Vec<ClassId> = Vec::new();
        let mut chain_vis: HashSet<ClassId> = HashSet::new();

        for &rcid in cone_rcids.iter() {
            let Some(cls_data) = self.module.class(rcid) else {
                continue;
            };
            let is_strict_sub = rcid != canon_root;
            if is_strict_sub
                && let Some(mfid) =
                    find_matching_virtual_method_on_single_class(self.module, cls_data, decl_fd)
                && self.module.func(mfid).is_some_and(|fd| !fd.is_bodyless())
            {
                targets.insert(mfid);
            }

            if cls_data
                .modifiers
                .intersects(Modifiers::INTERFACE.union(Modifiers::ABSTRACT))
            {
                continue;
            }

            let class_chain_res = eval_virtual_class_chain_memoized(
                self.module,
                rcid,
                decl_fd,
                &self.canonical_static_record,
                &mut chain_memo,
                &mut chain_stack,
                &mut chain_vis,
            );
            let resolved = match class_chain_res {
                Some(opt_fid) => opt_fid,
                None => self.resolve_cached_default_interface_virtual_method(rcid, decl_fd),
            };
            if let Some(tfid) = resolved
                && self.module.func(tfid).is_some_and(|fd| !fd.is_bodyless())
            {
                targets.insert(tfid);
            }
        }
        let out: Rc<[FuncId]> = targets.into_iter().collect();
        self.cha_virtual_cache
            .borrow_mut()
            .insert((canon_root, declared_callee), Rc::clone(&out));
        out
    }

    /// Collect all concrete non-bodyless (`!fd.is_bodyless()`) targets across
    /// the full transitive subtype cone of `effective_root_cid` matching
    /// `(method_name, explicit_arity)`.
    fn collect_static_cha_named_targets(
        &self,
        effective_root_cid: ClassId,
        method_name: Sym,
        explicit_arity: Option<usize>,
    ) -> Rc<[FuncId]> {
        let canon_root = self.canonical_class_id(effective_root_cid);
        let cache_key = (canon_root, method_name, explicit_arity);
        if let Some(hit) = self.cha_named_cache.borrow().get(&cache_key).cloned() {
            return hit;
        }
        let mut targets = BTreeSet::new();
        let cone_rcids = self.cached_static_subtype_cone(canon_root);
        let mut chain_memo: HashMap<ClassId, Option<Option<FuncId>>> = HashMap::new();
        let mut chain_stack: Vec<ClassId> = Vec::new();
        let mut chain_vis: HashSet<ClassId> = HashSet::new();

        for &rcid in cone_rcids.iter() {
            let Some(cls_data) = self.module.class(rcid) else {
                continue;
            };
            let is_strict_sub = rcid != canon_root;
            if is_strict_sub
                && let Some(mfid) = find_matching_named_method_on_single_class(
                    self.module,
                    cls_data,
                    method_name,
                    explicit_arity,
                )
                && self.module.func(mfid).is_some_and(|fd| !fd.is_bodyless())
            {
                targets.insert(mfid);
            }

            if cls_data
                .modifiers
                .intersects(Modifiers::INTERFACE.union(Modifiers::ABSTRACT))
            {
                continue;
            }

            let class_chain_res = eval_named_class_chain_memoized(
                self.module,
                rcid,
                method_name,
                explicit_arity,
                &self.canonical_static_record,
                &mut chain_memo,
                &mut chain_stack,
                &mut chain_vis,
            );
            let resolved = match class_chain_res {
                Some(opt_fid) => opt_fid,
                None => self.resolve_cached_default_interface_named_method(
                    rcid,
                    method_name,
                    explicit_arity,
                ),
            };
            if let Some(tfid) = resolved
                && self.module.func(tfid).is_some_and(|fd| !fd.is_bodyless())
            {
                targets.insert(tfid);
            }
        }
        let out: Rc<[FuncId]> = targets.into_iter().collect();
        self.cha_named_cache
            .borrow_mut()
            .insert(cache_key, Rc::clone(&out));
        out
    }

    fn cached_static_subtype_cone(&self, root_rcid: ClassId) -> Rc<[ClassId]> {
        let canon_root = self.canonical_class_id(root_rcid);
        if let Some(hit) = self.static_cone_cache.borrow().get(&canon_root).cloned() {
            return hit;
        }
        let mut out_rcids = BTreeSet::new();
        if self.module.class(canon_root).is_some() {
            out_rcids.insert(canon_root);
        }
        if let Some(root_cdef) = self
            .record_to_class_def
            .get(canon_root.index())
            .copied()
            .flatten()
        {
            let mut work = vec![root_cdef];
            let mut visited = HashSet::from([root_cdef]);
            while let Some(cur) = work.pop() {
                let Some(cls) = self.classes.get(cur.index()) else {
                    continue;
                };
                if let Some(rcid) = cls.static_record {
                    out_rcids.insert(self.canonical_class_id(rcid));
                }
                for &sub in &cls.sub_classes {
                    if visited.insert(sub) {
                        work.push(sub);
                    }
                }
            }
        }
        let out: Rc<[ClassId]> = out_rcids.into_iter().collect();
        self.static_cone_cache
            .borrow_mut()
            .insert(canon_root, Rc::clone(&out));
        out
    }

    fn cached_transitive_interfaces(&self, start_class: ClassId) -> Rc<[ClassId]> {
        let canon_start = self.canonical_class_id(start_class);
        if let Some(hit) = self
            .transitive_ifaces_cache
            .borrow()
            .get(&canon_start)
            .cloned()
        {
            return hit;
        }
        let out: Rc<[ClassId]> = collect_transitive_interfaces_of_class_with(
            self.module,
            canon_start,
            Some(&self.canonical_static_record),
        )
        .into();
        self.transitive_ifaces_cache
            .borrow_mut()
            .insert(canon_start, Rc::clone(&out));
        out
    }

    fn resolve_cached_default_interface_virtual_method(
        &self,
        start_class: ClassId,
        decl_fd: &FunctionData,
    ) -> Option<FuncId> {
        let mut candidates = Vec::new();
        for &icid in self.cached_transitive_interfaces(start_class).iter() {
            let Some(icls) = self.module.class(icid) else {
                continue;
            };
            if let Some(mfid) =
                find_matching_virtual_method_on_single_class(self.module, icls, decl_fd)
                && self
                    .module
                    .func(mfid)
                    .is_some_and(|fd| !fd.modifiers.contains(Modifiers::ABSTRACT))
            {
                candidates.push((icid, mfid));
            }
        }
        pick_maximally_specific_interface_method(
            self.module,
            &candidates,
            Some(&self.canonical_static_record),
        )
    }

    fn resolve_cached_default_interface_named_method(
        &self,
        start_class: ClassId,
        method_name: Sym,
        explicit_arity: Option<usize>,
    ) -> Option<FuncId> {
        let mut candidates = Vec::new();
        for &icid in self.cached_transitive_interfaces(start_class).iter() {
            let Some(icls) = self.module.class(icid) else {
                continue;
            };
            if let Some(mfid) = find_matching_named_method_on_single_class(
                self.module,
                icls,
                method_name,
                explicit_arity,
            ) && self
                .module
                .func(mfid)
                .is_some_and(|fd| !fd.modifiers.contains(Modifiers::ABSTRACT))
            {
                candidates.push((icid, mfid));
            }
        }
        pick_maximally_specific_interface_method(
            self.module,
            &candidates,
            Some(&self.canonical_static_record),
        )
    }

    /// Lookup `name` on `start_cid` (and `super_classes` ancestors — plus
    /// static-hierarchy `sub_classes` overrides/implementors — with cycle guard
    /// and `<= 64` step cap) for instance (`!is_static`) or static
    /// (`is_static`) methods, fields, and getters.
    fn lookup_class_member(
        &self,
        start_cid: ClassDefId,
        is_static: bool,
        name: Sym,
        include_sub_fields: bool,
        out: &mut BTreeSet<Prov>,
    ) {
        let mut concrete_methods = BTreeSet::new();
        let mut abstract_methods = BTreeSet::new();
        let record_method =
            |mfid: FuncId, concrete: &mut BTreeSet<FuncId>, abs: &mut BTreeSet<FuncId>| {
                let is_bodyless_abstract = self.module.func(mfid).is_some_and(|fd| {
                    fd.modifiers.contains(Modifiers::ABSTRACT)
                        && fd.blocks.is_empty()
                        && !fd.is_external
                });
                if is_bodyless_abstract {
                    abs.insert(mfid);
                } else {
                    concrete.insert(mfid);
                }
            };

        // 1a. Upward lookup on `start_cid`, falling back to `super_classes` on miss.
        let mut method_q = VecDeque::from([start_cid]);
        let mut visited_m = HashSet::from([start_cid]);
        let mut steps = 0usize;
        while let Some(cur) = method_q.pop_front() {
            if steps >= MAX_STEPS || concrete_methods.len() >= MAX_PROV_SET {
                break;
            }
            steps += 1;
            let Some(cls) = self.classes.get(cur.index()) else {
                continue;
            };
            let methods = if is_static {
                &cls.static_methods
            } else {
                &cls.instance_methods
            };
            if let Some(found) = methods.get(&name)
                && !found.is_empty()
            {
                for &m in found {
                    record_method(m, &mut concrete_methods, &mut abstract_methods);
                }
            } else {
                for &sc in &cls.super_classes {
                    if visited_m.insert(sc) {
                        method_q.push_back(sc);
                    }
                }
            }
        }

        // 1b. Subtype CHA (`ClassData` AND dynamic `DefineClass` / `DefineSendableClass`
        // `extends` hierarchies): collect subtype overrides/implementations (`#94`).
        if !is_static {
            let mut sub_q = VecDeque::new();
            let mut visited_sub = HashSet::from([start_cid]);
            if let Some(start_cls) = self.classes.get(start_cid.index()) {
                for &sub in &start_cls.sub_classes {
                    if visited_sub.insert(sub) {
                        sub_q.push_back(sub);
                    }
                }
            }
            let mut sub_steps = 0usize;
            while let Some(cur) = sub_q.pop_front() {
                if sub_steps >= MAX_STEPS || concrete_methods.len() >= MAX_PROV_SET {
                    break;
                }
                sub_steps += 1;
                let Some(cls) = self.classes.get(cur.index()) else {
                    continue;
                };
                if let Some(found) = cls.instance_methods.get(&name) {
                    for &m in found {
                        record_method(m, &mut concrete_methods, &mut abstract_methods);
                    }
                }
                for &sub in &cls.sub_classes {
                    if visited_sub.insert(sub) {
                        sub_q.push_back(sub);
                    }
                }
            }
        }

        let chosen = if !concrete_methods.is_empty() {
            &concrete_methods
        } else {
            &abstract_methods
        };
        for &m in chosen {
            insert_prov(out, Prov::Callable(m));
        }

        // 2. Fields & getters across `c` and ancestors (`c_or_anc`), plus
        // subtype cone when `start_cid` came from `Prov::ConeInst`.
        let mut anc_q = VecDeque::from([start_cid]);
        let mut visited_a = HashSet::from([start_cid]);
        let mut anc_steps = 0usize;
        let mut getter_resolved_on_branch = false;
        while let Some(cur) = anc_q.pop_front() {
            if anc_steps >= MAX_STEPS || out.len() >= MAX_PROV_SET {
                break;
            }
            anc_steps += 1;
            let fields_map = if is_static {
                &self.static_fields
            } else {
                &self.instance_fields
            };
            if let Some(fset) = fields_map.get(&(cur, name)) {
                union_prov_set(out, fset);
            }
            let Some(cls) = self.classes.get(cur.index()) else {
                continue;
            };
            let getters = if is_static {
                &cls.static_getters
            } else {
                &cls.instance_getters
            };
            if !getter_resolved_on_branch
                && let Some(gs) = getters.get(&name)
                && !gs.is_empty()
            {
                getter_resolved_on_branch = true;
                for &g in gs {
                    if let Some(rets) = self.func_returns.get(g.index()) {
                        union_prov_set(out, rets);
                    }
                }
            }
            for &sc in &cls.super_classes {
                if visited_a.insert(sc) {
                    anc_q.push_back(sc);
                }
            }
        }
        if include_sub_fields && !is_static && out.len() < MAX_PROV_SET {
            let mut sub_f_q = VecDeque::new();
            let mut vis_sub_f = HashSet::from([start_cid]);
            if let Some(start_cls) = self.classes.get(start_cid.index()) {
                for &sub in &start_cls.sub_classes {
                    if vis_sub_f.insert(sub) {
                        sub_f_q.push_back(sub);
                    }
                }
            }
            let mut sub_f_steps = 0usize;
            while let Some(cur) = sub_f_q.pop_front() {
                if sub_f_steps >= MAX_STEPS || out.len() >= MAX_PROV_SET {
                    break;
                }
                sub_f_steps += 1;
                if let Some(fset) = self.instance_fields.get(&(cur, name)) {
                    union_prov_set(out, fset);
                }
                let Some(cls) = self.classes.get(cur.index()) else {
                    continue;
                };
                if let Some(gs) = cls.instance_getters.get(&name) {
                    for &g in gs {
                        if let Some(rets) = self.func_returns.get(g.index()) {
                            union_prov_set(out, rets);
                        }
                    }
                }
                for &sub in &cls.sub_classes {
                    if vis_sub_f.insert(sub) {
                        sub_f_q.push_back(sub);
                    }
                }
            }
        }
    }

    /// Lookup `super.name` across `super_classes` of `cid` (BFS with cycle guard & `<= 64` cap).
    fn lookup_super_member(
        &self,
        cid: ClassDefId,
        is_static: bool,
        name: Sym,
        out: &mut BTreeSet<Prov>,
    ) {
        let Some(start_cls) = self.classes.get(cid.index()) else {
            return;
        };
        let mut q = VecDeque::new();
        let mut visited = HashSet::from([cid]);
        for &sc in &start_cls.super_classes {
            if visited.insert(sc) {
                q.push_back(sc);
            }
        }
        let mut steps = 0usize;
        while let Some(cur) = q.pop_front() {
            if steps >= MAX_STEPS || out.len() >= MAX_PROV_SET {
                break;
            }
            steps += 1;
            let Some(cls) = self.classes.get(cur.index()) else {
                continue;
            };
            let methods = if is_static {
                &cls.static_methods
            } else {
                &cls.instance_methods
            };
            let getters = if is_static {
                &cls.static_getters
            } else {
                &cls.instance_getters
            };
            let mut hit = false;
            if let Some(found) = methods.get(&name)
                && !found.is_empty()
            {
                hit = true;
                for &m in found {
                    insert_prov(out, Prov::Callable(m));
                }
            }
            if let Some(gs) = getters.get(&name)
                && !gs.is_empty()
            {
                hit = true;
                for &g in gs {
                    if let Some(rets) = self.func_returns.get(g.index()) {
                        union_prov_set(out, rets);
                    }
                }
            }
            let fields_map = if is_static {
                &self.static_fields
            } else {
                &self.instance_fields
            };
            if let Some(fset) = fields_map.get(&(cur, name)) {
                union_prov_set(out, fset);
            }
            if !hit {
                for &sc in &cls.super_classes {
                    if visited.insert(sc) {
                        q.push_back(sc);
                    }
                }
            }
        }
    }
}

fn build_canonical_static_records(module: &Module) -> Vec<ClassId> {
    let mut defined_by_desc: HashMap<Sym, ClassId> = HashMap::new();
    for (ci, cls) in module.classes.iter().enumerate() {
        if !cls.is_external() && is_static_type_descriptor(module, cls.descriptor) {
            defined_by_desc
                .entry(cls.descriptor)
                .or_insert_with(|| ClassId::new(ci as u32));
        }
    }
    module
        .classes
        .iter()
        .enumerate()
        .map(|(ci, cls)| {
            let cid = ClassId::new(ci as u32);
            if cls.is_external()
                && is_static_type_descriptor(module, cls.descriptor)
                && let Some(&def_cid) = defined_by_desc.get(&cls.descriptor)
            {
                def_cid
            } else {
                cid
            }
        })
        .collect()
}

#[inline]
pub(crate) fn canonicalize_static_class_id(module: &Module, cid: ClassId) -> ClassId {
    canonicalize_class_id_with(module, cid, None)
}

#[inline]
fn canonicalize_class_id_with(module: &Module, cid: ClassId, table: Option<&[ClassId]>) -> ClassId {
    if let Some(tbl) = table {
        return tbl.get(cid.index()).copied().unwrap_or(cid);
    }
    let Some(cls) = module.class(cid) else {
        return cid;
    };
    if !cls.is_external() || !is_static_type_descriptor(module, cls.descriptor) {
        return cid;
    }
    let target_desc = cls.descriptor;
    for (ci, cand) in module.classes.iter().enumerate() {
        if !cand.is_external() && cand.descriptor == target_desc {
            return ClassId::new(ci as u32);
        }
    }
    cid
}

fn mark_class_and_canonical_referenced(
    cid: ClassId,
    canonical_static_record: &[ClassId],
    referenced: &mut [bool],
) {
    if let Some(slot) = referenced.get_mut(cid.index()) {
        *slot = true;
    }
    if let Some(&canon) = canonical_static_record.get(cid.index())
        && let Some(slot) = referenced.get_mut(canon.index())
    {
        *slot = true;
    }
}

fn mark_static_ty_references(
    ty: &Ty,
    canonical_static_record: &[ClassId],
    referenced: &mut [bool],
) {
    let mut stack = vec![ty];
    while let Some(cur) = stack.pop() {
        match cur {
            Ty::Static(StaticTy::Reference(rcid)) => {
                mark_class_and_canonical_referenced(*rcid, canonical_static_record, referenced);
            }
            Ty::Union(items) => {
                for item in items.iter() {
                    stack.push(item);
                }
            }
            _ => {}
        }
    }
}

fn collect_referenced_static_classes(
    module: &Module,
    canonical_static_record: &[ClassId],
) -> Vec<bool> {
    let n = module.classes.len();
    let mut referenced = vec![false; n];
    for cls in &module.classes {
        if let Some(sup) = cls.super_class {
            mark_class_and_canonical_referenced(sup, canonical_static_record, &mut referenced);
        }
        for &iface in &cls.interfaces {
            mark_class_and_canonical_referenced(iface, canonical_static_record, &mut referenced);
        }
    }
    for val in &module.values {
        mark_static_ty_references(&val.ty, canonical_static_record, &mut referenced);
    }
    for fd in &module.functions {
        if let Some(ref sig) = fd.sig {
            for pty in &sig.param_tys {
                mark_static_ty_references(pty, canonical_static_record, &mut referenced);
            }
            if let Some(ref rty) = sig.return_ty {
                mark_static_ty_references(rty, canonical_static_record, &mut referenced);
            }
        }
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else {
                continue;
            };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::NewObject { class }
                    | Op::NewArray {
                        array_class: class, ..
                    }
                    | Op::LoadField { class, .. }
                    | Op::StoreField { class, .. }
                    | Op::LoadType { class }
                    | Op::CheckCast { target: class, .. }
                    | Op::StaticInstanceOf { target: class, .. } => {
                        mark_class_and_canonical_referenced(
                            *class,
                            canonical_static_record,
                            &mut referenced,
                        );
                    }
                    Op::CallVirt { callee, .. } => {
                        if let Some(cfd) = module.func(*callee) {
                            mark_class_and_canonical_referenced(
                                cfd.class_id,
                                canonical_static_record,
                                &mut referenced,
                            );
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    referenced
}

fn should_index_static_class(
    module: &Module,
    rcid: ClassId,
    cls_data: &erek_ir::ClassData,
    is_referenced: bool,
    has_owner_module_record: bool,
) -> bool {
    if cls_data.modifiers.contains(Modifiers::ANNOTATION)
        || crate::module_link::is_metadata_class(module, cls_data)
    {
        return false;
    }
    let desc = module.sym.resolve(cls_data.descriptor).unwrap_or("");
    if cls_data.super_class.is_some() || !cls_data.interfaces.is_empty() || is_referenced {
        return true;
    }
    let is_etsglobal = desc == "LETSGLOBAL;" || desc.ends_with("/ETSGLOBAL;");
    let has_dynamic_method = cls_data.methods.iter().any(|&fid| {
        module.func(fid).is_some_and(|f| {
            f.dialect == erek_ir::Dialect::DynamicEcma
                && f.role != erek_ir::module::FuncRole::SyntheticHarness
        })
    });
    !has_owner_module_record
        && module.class_module_record(rcid).is_none()
        && !cls_data.role.is_module_record()
        && !crate::module_link::is_global_class(module, cls_data)
        && !is_etsglobal
        && !has_dynamic_method
        && (cls_data.source_lang == SourceLang::ArkTS
            || cls_data.modifiers.intersects(
                Modifiers::INTERFACE
                    .union(Modifiers::ABSTRACT)
                    .union(Modifiers::EXTERNAL)
                    .union(Modifiers::FINAL)
                    .union(Modifiers::PUBLIC),
            )
            || desc.starts_with('[')
            || cls_data
                .fields
                .iter()
                .any(|f| matches!(f.ty, Ty::Static(_)))
            || cls_data.methods.iter().any(|&fid| {
                module
                    .func(fid)
                    .is_some_and(|f| f.dialect == erek_ir::Dialect::StaticArkTS)
            }))
}

fn is_static_type_descriptor(module: &Module, desc_sym: Sym) -> bool {
    let Some(desc) = module.sym.resolve(desc_sym) else {
        return false;
    };
    if desc == "L_GLOBAL;" || desc == "LETSGLOBAL;" || desc.ends_with("/ETSGLOBAL;") {
        return false;
    }
    (desc.starts_with('L') && desc.ends_with(';')) || desc.starts_with('[')
}

fn is_concrete_instantiable_static_class(module: &Module, cid: ClassId) -> bool {
    module.class(cid).is_some_and(|cls| {
        !cls.is_external()
            && !cls
                .modifiers
                .intersects(Modifiers::INTERFACE.union(Modifiers::ABSTRACT))
    })
}

fn is_static_null_val(module: &Module, val: ValueId) -> bool {
    match module.value(val).map(|v| v.def) {
        Some(ValueDef::Const(cid)) => matches!(module.consts.get(cid), Some(Const::Null)),
        Some(ValueDef::Inst(iid)) => match module.inst(iid).map(|i| &i.op) {
            Some(Op::EtsNullValue) => true,
            Some(Op::LoadConst(cid)) => matches!(module.consts.get(*cid), Some(Const::Null)),
            _ => false,
        },
        _ => false,
    }
}

fn has_open_static_field_mutation(module: &Module) -> bool {
    for (fi, fd) in module.functions.iter().enumerate() {
        let caller = FuncId::new(fi as u32);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else {
                continue;
            };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::StorePropDyn { .. } | Op::StoreOwnPropDyn { .. } => return true,
                    Op::CallStatic { callee, args }
                        if module.func(*callee).is_some_and(|cfd| cfd.is_bodyless())
                            && !args.is_empty()
                            && !is_clean_external_static_super_ctor_call(
                                module,
                                caller,
                                *callee,
                                args.len(),
                            )
                            && args
                                .iter()
                                .any(|&a| !is_definitely_static_scalar_val(module, a)) =>
                    {
                        return true;
                    }
                    _ => {}
                }
            }
        }
    }
    false
}

fn is_definitely_static_scalar_val(module: &Module, val: ValueId) -> bool {
    matches!(
        module.value(val).map(|v| &v.ty),
        Some(Ty::Static(
            StaticTy::Void
                | StaticTy::U1
                | StaticTy::I8
                | StaticTy::U8
                | StaticTy::I16
                | StaticTy::U16
                | StaticTy::I32
                | StaticTy::U32
                | StaticTy::I64
                | StaticTy::U64
                | StaticTy::F32
                | StaticTy::F64
        ))
    )
}

/// Whether a [`Op::CallStatic`] from `caller` to `callee` is a clean constructor
/// delegation (`super(...)`) to an `EXTERNAL` ancestor `<ctor>` passing only `this`
/// (or `this` plus scalar primitives), which initializes base object header slots
/// without escaping `this` to external mutators (`#67`).
pub(crate) fn is_clean_external_static_super_ctor_call(
    module: &Module,
    caller: FuncId,
    callee: FuncId,
    arg_count: usize,
) -> bool {
    if arg_count == 0 {
        return false;
    }
    let (Some(caller_fd), Some(callee_fd)) = (module.func(caller), module.func(callee)) else {
        return false;
    };
    if !callee_fd.is_external() || callee_fd.modifiers.contains(Modifiers::NATIVE) {
        return false;
    }
    let is_ctor = |fd: &FunctionData| {
        fd.kind == FunctionKind::Constructor || module.sym.resolve(fd.name) == Some("<ctor>")
    };
    is_ctor(caller_fd)
        && is_ctor(callee_fd)
        && caller_fd.class_id != callee_fd.class_id
        && is_static_subtype_of(module, caller_fd.class_id, callee_fd.class_id)
}

/// Resolve the field name [`Sym`] for `(class, field)` in `module`.
#[must_use]
pub(crate) fn resolve_field_sym(module: &Module, class: ClassId, field: FieldId) -> Option<Sym> {
    module
        .class(class)
        .and_then(|c| c.fields.get(field.index()))
        .map(|f| f.name)
}

/// Resolve both the canonical declaring [`ClassId`] (redirecting `EXTERNAL` stubs
/// to concrete merged-module definitions when present) and the canonical
/// `(declaring_class_descriptor_sym, field_name_sym)` key for
/// [`Op::LoadStaticField`] / [`Op::StoreStaticField`] (`#67`).
#[must_use]
pub(crate) fn canonical_static_field_decl_and_key(
    module: &Module,
    class: ClassId,
    field: FieldId,
) -> Option<(ClassId, (Sym, Sym))> {
    let field_name = resolve_field_sym(module, class, field)?;
    let canon_start = canonicalize_class_id_with(module, class, None);
    let mut decl_cid = canon_start;
    let mut found_on_chain = false;
    let mut cur = Some(canon_start);
    let mut visited = HashSet::new();
    while let Some(cid) = cur {
        if !visited.insert(cid) {
            break;
        }
        let Some(cls) = module.class(cid) else {
            break;
        };
        if cls
            .fields
            .iter()
            .any(|f| f.name == field_name && f.modifiers.contains(Modifiers::STATIC))
        {
            decl_cid = cid;
            found_on_chain = true;
        }
        cur = cls
            .super_class
            .map(|sup| canonicalize_class_id_with(module, sup, None));
    }
    if !found_on_chain {
        for icid in collect_transitive_interfaces_of_class_with(module, canon_start, None) {
            if module.class(icid).is_some_and(|ic| {
                ic.fields
                    .iter()
                    .any(|f| f.name == field_name && f.modifiers.contains(Modifiers::STATIC))
            }) {
                decl_cid = icid;
                break;
            }
        }
    }
    let decl_desc = module.class(decl_cid)?.descriptor;
    Some((decl_cid, (decl_desc, field_name)))
}

/// Resolve the canonical `(declaring_class_descriptor_sym, field_name_sym)` key
/// for [`Op::LoadStaticField`] / [`Op::StoreStaticField`], walking `super_class`
/// and transitive `interfaces` iteratively to the highest ancestor declaring
/// `field_name_sym` so inherited static field accesses alias identically (`#67`).
#[must_use]
pub(crate) fn canonical_static_field_key(
    module: &Module,
    class: ClassId,
    field: FieldId,
) -> Option<(Sym, Sym)> {
    canonical_static_field_decl_and_key(module, class, field).map(|(_, key)| key)
}

/// Whether `sub` is equal to or a transitive static subtype of `sup` across
/// [`erek_ir::ClassData::super_class`] and [`erek_ir::ClassData::interfaces`]
/// (`#67`).
///
/// Implemented iteratively with an explicit heap workstack and `HashSet<ClassId>`
/// cycle guard (zero call-stack recursion; `sub == sup` returns `true`).
#[must_use]
pub fn is_static_subtype_of(module: &Module, sub: ClassId, sup: ClassId) -> bool {
    is_static_subtype_of_with(module, sub, sup, None)
}

fn is_static_subtype_of_with(
    module: &Module,
    sub: ClassId,
    sup: ClassId,
    canon_table: Option<&[ClassId]>,
) -> bool {
    if sub == sup {
        return true;
    }
    let canon_sub = canonicalize_class_id_with(module, sub, canon_table);
    let canon_sup = canonicalize_class_id_with(module, sup, canon_table);
    if canon_sub == canon_sup {
        return true;
    }
    let sup_desc = module
        .class(canon_sup)
        .map(|c| c.descriptor)
        .filter(|&d| is_static_type_descriptor(module, d));
    if sup_desc.and_then(|d| module.sym.resolve(d)) == Some("Lstd/core/Object;")
        && module.class(canon_sub).is_some_and(|sub_cls| {
            is_static_type_descriptor(module, sub_cls.descriptor)
                && !sub_cls.role.is_module_record()
                && module.class_module_record(canon_sub).is_none()
        })
    {
        return true;
    }
    let mut stack = vec![canon_sub];
    let mut visited = HashSet::from([canon_sub]);
    while let Some(cur) = stack.pop() {
        if cur == canon_sup {
            return true;
        }
        let Some(cls) = module.class(cur) else {
            continue;
        };
        if sup_desc.is_some_and(|d| cls.descriptor == d) {
            return true;
        }
        if let Some(raw_parent) = cls.super_class {
            let parent = canonicalize_class_id_with(module, raw_parent, canon_table);
            if visited.insert(parent) {
                stack.push(parent);
            }
        }
        for &raw_iface in &cls.interfaces {
            let iface = canonicalize_class_id_with(module, raw_iface, canon_table);
            if visited.insert(iface) {
                stack.push(iface);
            }
        }
    }
    false
}

/// Resolve the concrete virtual or default-interface method dispatched when
/// invoking `declared_callee` on an instance of `concrete_class` (`#67`).
///
/// Walks `concrete_class` → `super_class` iteratively to find the most-specific
/// non-static method matching `declared_callee`'s name and explicit parameter
/// signature (`&sig.param_tys[formal_offset..]`, never comparing `param_tys[0]`
/// receiver `ClassId`), falling back to maximally-specific default interface
/// methods across transitive `interfaces`. Returns `Some(fid)` only when the
/// winning declaration does not carry [`Modifiers::ABSTRACT`].
#[must_use]
pub fn resolve_static_virtual_method_on_class(
    module: &Module,
    concrete_class: ClassId,
    declared_callee: FuncId,
) -> Option<FuncId> {
    resolve_static_virtual_method_on_class_with(module, concrete_class, declared_callee, None)
}

fn resolve_static_virtual_method_on_class_with(
    module: &Module,
    concrete_class: ClassId,
    declared_callee: FuncId,
    canon_table: Option<&[ClassId]>,
) -> Option<FuncId> {
    let decl_fd = module.func(declared_callee)?;
    if !is_virtual_candidate_func(module, decl_fd) {
        return None;
    }
    let start_cid = canonicalize_class_id_with(module, concrete_class, canon_table);
    module.class(start_cid)?;

    // Phase 1: Iterative `start_cid` -> `super_class` chain walk (redirecting external stubs).
    let mut cur = Some(start_cid);
    let mut visited = HashSet::new();
    while let Some(cid) = cur {
        if !visited.insert(cid) {
            break;
        }
        let Some(cls) = module.class(cid) else {
            break;
        };
        if !cls.modifiers.contains(Modifiers::INTERFACE)
            && let Some(mfid) = find_matching_virtual_method_on_single_class(module, cls, decl_fd)
        {
            let mfd = module.func(mfid)?;
            return (!mfd.modifiers.contains(Modifiers::ABSTRACT)).then_some(mfid);
        }
        cur = cls
            .super_class
            .map(|sup| canonicalize_class_id_with(module, sup, canon_table));
    }

    // Phase 2: Maximally-specific default interface method on transitive `interfaces`.
    resolve_default_interface_virtual_method_with(module, start_cid, decl_fd, canon_table)
}

/// Name-based static instance method resolution on `concrete_class` for
/// [`Op::EtsCallByName`] (`#67`).
///
/// Walks `concrete_class` → `super_class` iteratively and falls back to
/// maximally-specific default interface methods across transitive `interfaces`,
/// matching `method_name` and optional explicit source parameter count
/// `explicit_arity`. Returns `Some(fid)` only when `!fd.modifiers.contains(Modifiers::ABSTRACT)`.
#[must_use]
pub fn resolve_static_named_method_on_class(
    module: &Module,
    concrete_class: ClassId,
    method_name: Sym,
    explicit_arity: Option<usize>,
) -> Option<FuncId> {
    resolve_static_named_method_on_class_with(
        module,
        concrete_class,
        method_name,
        explicit_arity,
        None,
    )
}

fn resolve_static_named_method_on_class_with(
    module: &Module,
    concrete_class: ClassId,
    method_name: Sym,
    explicit_arity: Option<usize>,
    canon_table: Option<&[ClassId]>,
) -> Option<FuncId> {
    let start_cid = canonicalize_class_id_with(module, concrete_class, canon_table);
    module.class(start_cid)?;

    let mut cur = Some(start_cid);
    let mut visited = HashSet::new();
    while let Some(cid) = cur {
        if !visited.insert(cid) {
            break;
        }
        let Some(cls) = module.class(cid) else {
            break;
        };
        if !cls.modifiers.contains(Modifiers::INTERFACE)
            && let Some(mfid) =
                find_matching_named_method_on_single_class(module, cls, method_name, explicit_arity)
        {
            let mfd = module.func(mfid)?;
            return (!mfd.modifiers.contains(Modifiers::ABSTRACT)).then_some(mfid);
        }
        cur = cls
            .super_class
            .map(|sup| canonicalize_class_id_with(module, sup, canon_table));
    }

    resolve_default_interface_named_method_with(
        module,
        start_cid,
        method_name,
        explicit_arity,
        canon_table,
    )
}

fn static_formal_offset(fd: &FunctionData) -> usize {
    if fd.dialect == erek_ir::Dialect::StaticArkTS || fd.frame_abi.explicit {
        fd.frame_abi.slots.formal_offset()
    } else if fd.modifiers.contains(Modifiers::STATIC) {
        0
    } else {
        1
    }
}

fn static_explicit_arity(fd: &FunctionData) -> usize {
    let off = static_formal_offset(fd);
    fd.sig
        .as_ref()
        .and_then(|s| s.param_tys.len().checked_sub(off))
        .unwrap_or_else(|| fd.params.len().saturating_sub(off))
}

fn is_virtual_candidate_func(module: &Module, fd: &FunctionData) -> bool {
    !fd.modifiers.contains(Modifiers::STATIC)
        && fd.kind != FunctionKind::Constructor
        && module.sym.resolve(fd.name) != Some("<ctor>")
        && !crate::module_link::is_singleton_init_func(module, fd)
}

fn static_ty_equiv(module: &Module, lhs: &Ty, rhs: &Ty) -> bool {
    let mut stack = vec![(lhs, rhs)];
    while let Some((a, b)) = stack.pop() {
        if a == b {
            continue;
        }
        match (a, b) {
            (Ty::Static(StaticTy::Reference(ca)), Ty::Static(StaticTy::Reference(cb))) => {
                let same_desc = match (module.class(*ca), module.class(*cb)) {
                    (Some(da), Some(db)) => da.descriptor == db.descriptor,
                    _ => false,
                };
                if !same_desc {
                    return false;
                }
            }
            (Ty::Union(ua), Ty::Union(ub)) if ua.len() == ub.len() => {
                for (ea, eb) in ua.iter().zip(ub.iter()) {
                    stack.push((ea, eb));
                }
            }
            _ => return false,
        }
    }
    true
}

fn static_virtual_method_matches_declared(
    module: &Module,
    cand_fd: &FunctionData,
    decl_fd: &FunctionData,
) -> bool {
    if cand_fd.name != decl_fd.name || !is_virtual_candidate_func(module, cand_fd) {
        return false;
    }
    let cand_off = static_formal_offset(cand_fd);
    let decl_off = static_formal_offset(decl_fd);
    if let (Some(csig), Some(dsig)) = (&cand_fd.sig, &decl_fd.sig)
        && cand_off <= csig.param_tys.len()
        && decl_off <= dsig.param_tys.len()
    {
        let c_params = &csig.param_tys[cand_off..];
        let d_params = &dsig.param_tys[decl_off..];
        return c_params.len() == d_params.len()
            && c_params
                .iter()
                .zip(d_params.iter())
                .all(|(ct, dt)| static_ty_equiv(module, ct, dt));
    }
    static_explicit_arity(cand_fd) == static_explicit_arity(decl_fd)
}

fn static_named_method_matches(
    module: &Module,
    cand_fd: &FunctionData,
    method_name: Sym,
    explicit_arity: Option<usize>,
) -> bool {
    if cand_fd.name != method_name || !is_virtual_candidate_func(module, cand_fd) {
        return false;
    }
    let Some(req_arity) = explicit_arity else {
        return true;
    };
    let m_arity = static_explicit_arity(cand_fd);
    m_arity == req_arity
        || (cand_fd.modifiers.contains(Modifiers::VARARGS)
            && req_arity >= m_arity.saturating_sub(1))
}

fn find_matching_virtual_method_on_single_class(
    module: &Module,
    cls: &erek_ir::ClassData,
    decl_fd: &FunctionData,
) -> Option<FuncId> {
    let mut first_match: Option<FuncId> = None;
    for &mfid in &cls.methods {
        let Some(mfd) = module.func(mfid) else {
            continue;
        };
        if !static_virtual_method_matches_declared(module, mfd, decl_fd) {
            continue;
        }
        if first_match.is_none() {
            first_match = Some(mfid);
        }
        // Prefer non-synthetic or exact return-type match when covariant bridge
        // siblings coexist on the same class.
        if !mfd.is_synthetic() {
            let ret_exact = match (&mfd.sig, &decl_fd.sig) {
                (Some(cs), Some(ds)) => match (&cs.return_ty, &ds.return_ty) {
                    (Some(a), Some(b)) => static_ty_equiv(module, a, b),
                    (None, None) => true,
                    _ => false,
                },
                _ => true,
            };
            if ret_exact {
                return Some(mfid);
            }
            first_match = Some(mfid);
        }
    }
    first_match
}

fn find_matching_named_method_on_single_class(
    module: &Module,
    cls: &erek_ir::ClassData,
    method_name: Sym,
    explicit_arity: Option<usize>,
) -> Option<FuncId> {
    let mut first_match: Option<FuncId> = None;
    for &mfid in &cls.methods {
        let Some(mfd) = module.func(mfid) else {
            continue;
        };
        if !static_named_method_matches(module, mfd, method_name, explicit_arity) {
            continue;
        }
        if !mfd.is_synthetic() {
            return Some(mfid);
        }
        if first_match.is_none() {
            first_match = Some(mfid);
        }
    }
    first_match
}

fn collect_transitive_interfaces_of_class_with(
    module: &Module,
    start_class: ClassId,
    canon_table: Option<&[ClassId]>,
) -> Vec<ClassId> {
    let mut all_ifaces = Vec::new();
    let mut iface_q = VecDeque::new();
    let mut vis_iface = HashSet::new();

    let mut cur = Some(canonicalize_class_id_with(module, start_class, canon_table));
    let mut vis_cls = HashSet::new();
    while let Some(cid) = cur {
        if !vis_cls.insert(cid) {
            break;
        }
        let Some(cls) = module.class(cid) else {
            break;
        };
        if cls.modifiers.contains(Modifiers::INTERFACE) && vis_iface.insert(cid) {
            all_ifaces.push(cid);
            iface_q.push_back(cid);
        }
        for &raw_icid in &cls.interfaces {
            let icid = canonicalize_class_id_with(module, raw_icid, canon_table);
            if vis_iface.insert(icid) {
                all_ifaces.push(icid);
                iface_q.push_back(icid);
            }
        }
        cur = cls
            .super_class
            .map(|sup| canonicalize_class_id_with(module, sup, canon_table));
    }

    while let Some(icid) = iface_q.pop_front() {
        let Some(icls) = module.class(icid) else {
            continue;
        };
        if let Some(raw_isup) = icls.super_class {
            let isup = canonicalize_class_id_with(module, raw_isup, canon_table);
            if module
                .class(isup)
                .is_some_and(|c| c.modifiers.contains(Modifiers::INTERFACE))
                && vis_iface.insert(isup)
            {
                all_ifaces.push(isup);
                iface_q.push_back(isup);
            }
        }
        for &raw_parent_iface in &icls.interfaces {
            let parent_iface = canonicalize_class_id_with(module, raw_parent_iface, canon_table);
            if vis_iface.insert(parent_iface) {
                all_ifaces.push(parent_iface);
                iface_q.push_back(parent_iface);
            }
        }
    }
    all_ifaces
}

fn pick_maximally_specific_interface_method(
    module: &Module,
    candidates: &[(ClassId, FuncId)],
    canon_table: Option<&[ClassId]>,
) -> Option<FuncId> {
    if candidates.len() <= 1 {
        return candidates.first().map(|&(_, fid)| fid);
    }
    for &(icid, mfid) in candidates {
        let shadowed = candidates.iter().any(|&(other_icid, _)| {
            other_icid != icid && is_static_subtype_of_with(module, other_icid, icid, canon_table)
        });
        if !shadowed {
            return Some(mfid);
        }
    }
    candidates.first().map(|&(_, fid)| fid)
}

fn resolve_default_interface_virtual_method_with(
    module: &Module,
    start_class: ClassId,
    decl_fd: &FunctionData,
    canon_table: Option<&[ClassId]>,
) -> Option<FuncId> {
    let mut candidates = Vec::new();
    for icid in collect_transitive_interfaces_of_class_with(module, start_class, canon_table) {
        let Some(icls) = module.class(icid) else {
            continue;
        };
        if let Some(mfid) = find_matching_virtual_method_on_single_class(module, icls, decl_fd)
            && module
                .func(mfid)
                .is_some_and(|fd| !fd.modifiers.contains(Modifiers::ABSTRACT))
        {
            candidates.push((icid, mfid));
        }
    }
    pick_maximally_specific_interface_method(module, &candidates, canon_table)
}

fn resolve_default_interface_named_method_with(
    module: &Module,
    start_class: ClassId,
    method_name: Sym,
    explicit_arity: Option<usize>,
    canon_table: Option<&[ClassId]>,
) -> Option<FuncId> {
    let mut candidates = Vec::new();
    for icid in collect_transitive_interfaces_of_class_with(module, start_class, canon_table) {
        let Some(icls) = module.class(icid) else {
            continue;
        };
        if let Some(mfid) =
            find_matching_named_method_on_single_class(module, icls, method_name, explicit_arity)
            && module
                .func(mfid)
                .is_some_and(|fd| !fd.modifiers.contains(Modifiers::ABSTRACT))
        {
            candidates.push((icid, mfid));
        }
    }
    pick_maximally_specific_interface_method(module, &candidates, canon_table)
}

fn eval_virtual_class_chain_memoized(
    module: &Module,
    start_cid: ClassId,
    decl_fd: &FunctionData,
    canonical_static_record: &[ClassId],
    memo: &mut HashMap<ClassId, Option<Option<FuncId>>>,
    chain: &mut Vec<ClassId>,
    vis: &mut HashSet<ClassId>,
) -> Option<Option<FuncId>> {
    let canon_start = canonicalize_class_id_with(module, start_cid, Some(canonical_static_record));
    if let Some(&cached) = memo.get(&canon_start) {
        return cached;
    }
    chain.clear();
    vis.clear();
    let mut cur = Some(canon_start);
    let mut base_res: Option<Option<FuncId>> = None;
    while let Some(cid) = cur {
        if let Some(&cached) = memo.get(&cid) {
            base_res = cached;
            break;
        }
        if !vis.insert(cid) {
            break;
        }
        let Some(cls) = module.class(cid) else {
            break;
        };
        if cls.modifiers.contains(Modifiers::INTERFACE) {
            break;
        }
        chain.push(cid);
        cur = cls
            .super_class
            .map(|sup| canonicalize_class_id_with(module, sup, Some(canonical_static_record)));
    }
    let mut acc = base_res;
    while let Some(cid) = chain.pop() {
        if let Some(cls) = module.class(cid)
            && let Some(mfid) = find_matching_virtual_method_on_single_class(module, cls, decl_fd)
        {
            let non_abs = module
                .func(mfid)
                .is_some_and(|fd| !fd.modifiers.contains(Modifiers::ABSTRACT));
            acc = Some(non_abs.then_some(mfid));
        }
        memo.insert(cid, acc);
    }
    acc
}

#[expect(
    clippy::too_many_arguments,
    reason = "reusable heap workstacks and memo table passed across CHA cone scan"
)]
fn eval_named_class_chain_memoized(
    module: &Module,
    start_cid: ClassId,
    method_name: Sym,
    explicit_arity: Option<usize>,
    canonical_static_record: &[ClassId],
    memo: &mut HashMap<ClassId, Option<Option<FuncId>>>,
    chain: &mut Vec<ClassId>,
    vis: &mut HashSet<ClassId>,
) -> Option<Option<FuncId>> {
    let canon_start = canonicalize_class_id_with(module, start_cid, Some(canonical_static_record));
    if let Some(&cached) = memo.get(&canon_start) {
        return cached;
    }
    chain.clear();
    vis.clear();
    let mut cur = Some(canon_start);
    let mut base_res: Option<Option<FuncId>> = None;
    while let Some(cid) = cur {
        if let Some(&cached) = memo.get(&cid) {
            base_res = cached;
            break;
        }
        if !vis.insert(cid) {
            break;
        }
        let Some(cls) = module.class(cid) else {
            break;
        };
        if cls.modifiers.contains(Modifiers::INTERFACE) {
            break;
        }
        chain.push(cid);
        cur = cls
            .super_class
            .map(|sup| canonicalize_class_id_with(module, sup, Some(canonical_static_record)));
    }
    let mut acc = base_res;
    while let Some(cid) = chain.pop() {
        if let Some(cls) = module.class(cid)
            && let Some(mfid) =
                find_matching_named_method_on_single_class(module, cls, method_name, explicit_arity)
        {
            let non_abs = module
                .func(mfid)
                .is_some_and(|fd| !fd.modifiers.contains(Modifiers::ABSTRACT));
            acc = Some(non_abs.then_some(mfid));
        }
        memo.insert(cid, acc);
    }
    acc
}

fn index_static_class_data(
    module: &Module,
    rcid: ClassId,
    cls_data: &erek_ir::ClassData,
    classes: &mut Vec<ClassDef>,
    ctor_to_classes: &mut [Vec<ClassDefId>],
    method_owner: &mut [Option<(ClassDefId, bool)>],
) -> ClassDefId {
    let cid = ClassDefId(classes.len() as u32);
    let mut ctor: Option<FuncId> = None;
    let mut instance_methods: BTreeMap<Sym, Vec<FuncId>> = BTreeMap::new();
    let mut static_methods: BTreeMap<Sym, Vec<FuncId>> = BTreeMap::new();
    let mut instance_getters: BTreeMap<Sym, Vec<FuncId>> = BTreeMap::new();
    let mut static_getters: BTreeMap<Sym, Vec<FuncId>> = BTreeMap::new();
    let mut instance_setters: BTreeMap<Sym, Vec<FuncId>> = BTreeMap::new();
    let mut static_setters: BTreeMap<Sym, Vec<FuncId>> = BTreeMap::new();

    for &mfid in &cls_data.methods {
        let Some(fd) = module.func(mfid) else {
            continue;
        };
        let mname = module.sym.resolve(fd.name).unwrap_or("");
        if fd.kind == FunctionKind::Constructor || mname == "<ctor>" {
            if ctor.is_none() {
                ctor = Some(mfid);
            }
            if let Some(list) = ctor_to_classes.get_mut(mfid.index()) {
                list.push(cid);
            }
            if let Some(slot) = method_owner.get_mut(mfid.index())
                && slot.is_none()
            {
                *slot = Some((cid, false));
            }
            continue;
        }
        if crate::module_link::is_singleton_init_func(module, fd) {
            continue;
        }
        let is_static = fd.modifiers.contains(Modifiers::STATIC);
        if let Some(slot) = method_owner.get_mut(mfid.index())
            && slot.is_none()
        {
            *slot = Some((cid, is_static));
        }
        match fd.kind {
            FunctionKind::Setter => {
                let map = if is_static {
                    &mut static_setters
                } else {
                    &mut instance_setters
                };
                map.entry(fd.name).or_default().push(mfid);
            }
            FunctionKind::Getter => {
                let map = if is_static {
                    &mut static_getters
                } else {
                    &mut instance_getters
                };
                map.entry(fd.name).or_default().push(mfid);
            }
            _ => {
                let map = if is_static {
                    &mut static_methods
                } else {
                    &mut instance_methods
                };
                map.entry(fd.name).or_default().push(mfid);
            }
        }
    }

    classes.push(ClassDef {
        ctor,
        enclosing_func: None,
        static_record: Some(rcid),
        heritage: None,
        is_sendable: false,
        super_classes: Vec::new(),
        sub_classes: Vec::new(),
        instance_methods,
        static_methods,
        instance_getters,
        static_getters,
        instance_setters,
        static_setters,
    });
    cid
}

#[expect(
    clippy::too_many_arguments,
    reason = "flat arena index tables passed directly during single-pass class scan"
)]
fn index_class_def(
    module: &Module,
    enclosing_func: FuncId,
    ctor: FuncId,
    heritage: Option<ValueId>,
    members: ConstId,
    member_attrs: &[MemberAttrs],
    is_sendable: bool,
    classes: &mut Vec<ClassDef>,
    ctor_to_classes: &mut [Vec<ClassDefId>],
    method_owner: &mut [Option<(ClassDefId, bool)>],
    enclosing_sendable_class: &mut [Option<ClassDefId>],
    capture_sites: &mut Vec<(InstId, FuncId)>,
    parent_children: &mut Vec<FuncId>,
    def_iid: InstId,
) -> ClassDefId {
    let cid = ClassDefId(classes.len() as u32);
    if let Some(list) = ctor_to_classes.get_mut(ctor.index()) {
        list.push(cid);
    }
    if let Some(slot) = method_owner.get_mut(ctor.index()) {
        *slot = Some((cid, false));
    }
    if is_sendable && let Some(slot) = enclosing_sendable_class.get_mut(ctor.index()) {
        *slot = Some(cid);
    }
    capture_sites.push((def_iid, ctor));
    push_unique_func(parent_children, ctor);

    let mut instance_methods: BTreeMap<Sym, Vec<FuncId>> = BTreeMap::new();
    let mut static_methods: BTreeMap<Sym, Vec<FuncId>> = BTreeMap::new();
    let mut instance_getters: BTreeMap<Sym, Vec<FuncId>> = BTreeMap::new();
    let mut static_getters: BTreeMap<Sym, Vec<FuncId>> = BTreeMap::new();
    let mut instance_setters: BTreeMap<Sym, Vec<FuncId>> = BTreeMap::new();
    let mut static_setters: BTreeMap<Sym, Vec<FuncId>> = BTreeMap::new();

    if let Some(Const::ArrayLiteral(items)) = module.consts.get(members) {
        let tail_count = items
            .last()
            .and_then(|&tail_cid| match module.consts.get(tail_cid) {
                Some(Const::Int8(v)) => Some(*v as usize),
                Some(Const::Int32(v)) => ((*v as i32) >= 0).then_some(*v as usize),
                Some(Const::Number(bits)) => {
                    let v = f64::from_bits(*bits);
                    (v.is_finite() && v >= 0.0).then_some(v as usize)
                }
                Some(Const::Int64(v)) => (*v >= 0).then_some(*v as usize),
                Some(Const::UInt64(v)) => usize::try_from(*v).ok(),
                _ => None,
            });
        let mut idx = 0usize;
        let mut pair_idx = 0usize;
        while idx + 1 < items.len() {
            if let (
                Some(Const::String(name_sym)),
                Some(Const::MethodRef {
                    func: mfid,
                    kind: lit_kind,
                }),
            ) = (
                module.consts.get(items[idx]),
                module.consts.get(items[idx + 1]),
            ) {
                let fallback_kind = || match lit_kind {
                    erek_ir::LitMethodKind::Getter => Some(FunctionKind::Getter),
                    erek_ir::LitMethodKind::Setter => Some(FunctionKind::Setter),
                    _ => module.func(*mfid).map(|f| f.kind),
                };
                let (is_static, kind_opt) = if let Some(attr) = member_attrs.get(pair_idx) {
                    (attr.is_static, Some(attr.kind))
                } else if member_attrs.is_empty() {
                    let static_by_tail = tail_count.is_some_and(|n| pair_idx >= n);
                    (static_by_tail, fallback_kind())
                } else {
                    (false, fallback_kind())
                };

                if let Some(slot) = method_owner.get_mut(mfid.index()) {
                    *slot = Some((cid, is_static));
                }
                if is_sendable && let Some(slot) = enclosing_sendable_class.get_mut(mfid.index()) {
                    *slot = Some(cid);
                }
                capture_sites.push((def_iid, *mfid));
                push_unique_func(parent_children, *mfid);

                match kind_opt {
                    Some(FunctionKind::Setter) => {
                        let map = if is_static {
                            &mut static_setters
                        } else {
                            &mut instance_setters
                        };
                        map.entry(*name_sym).or_default().push(*mfid);
                    }
                    Some(FunctionKind::Getter) => {
                        let map = if is_static {
                            &mut static_getters
                        } else {
                            &mut instance_getters
                        };
                        map.entry(*name_sym).or_default().push(*mfid);
                    }
                    _ => {
                        let map = if is_static {
                            &mut static_methods
                        } else {
                            &mut instance_methods
                        };
                        map.entry(*name_sym).or_default().push(*mfid);
                    }
                }
                pair_idx += 1;
                idx += 2;
            } else {
                if let Some(Const::MethodRef { func: mfid, .. }) = module.consts.get(items[idx]) {
                    capture_sites.push((def_iid, *mfid));
                    push_unique_func(parent_children, *mfid);
                }
                idx += 1;
            }
        }
        if idx < items.len()
            && let Some(Const::MethodRef { func: mfid, .. }) = module.consts.get(items[idx])
        {
            capture_sites.push((def_iid, *mfid));
            push_unique_func(parent_children, *mfid);
        }
    }

    classes.push(ClassDef {
        ctor: Some(ctor),
        enclosing_func: Some(enclosing_func),
        static_record: None,
        heritage,
        is_sendable,
        super_classes: Vec::new(),
        sub_classes: Vec::new(),
        instance_methods,
        static_methods,
        instance_getters,
        static_getters,
        instance_setters,
        static_setters,
    });
    cid
}

#[expect(
    clippy::too_many_arguments,
    reason = "flat arena index tables passed directly during prototype/static attachment"
)]
fn attach_class_member(
    module: &Module,
    cls: &mut ClassDef,
    cid: ClassDefId,
    name: Sym,
    mfid: FuncId,
    is_static: bool,
    method_owner: &mut [Option<(ClassDefId, bool)>],
    enclosing_sendable_class: &mut [Option<ClassDefId>],
) {
    if let Some(slot) = method_owner.get_mut(mfid.index())
        && slot.is_none()
    {
        *slot = Some((cid, is_static));
    }
    if cls.is_sendable
        && let Some(slot) = enclosing_sendable_class.get_mut(mfid.index())
        && slot.is_none()
    {
        *slot = Some(cid);
    }
    match module.func(mfid).map(|f| f.kind) {
        Some(FunctionKind::Setter) => {
            let map = if is_static {
                &mut cls.static_setters
            } else {
                &mut cls.instance_setters
            };
            map.entry(name).or_default().push(mfid);
        }
        Some(FunctionKind::Getter) => {
            let map = if is_static {
                &mut cls.static_getters
            } else {
                &mut cls.instance_getters
            };
            map.entry(name).or_default().push(mfid);
        }
        _ => {
            let map = if is_static {
                &mut cls.static_methods
            } else {
                &mut cls.instance_methods
            };
            map.entry(name).or_default().push(mfid);
        }
    }
}

fn sort_dedup_method_map(map: &mut BTreeMap<Sym, Vec<FuncId>>) {
    for list in map.values_mut() {
        list.sort();
        list.dedup();
    }
}

fn push_unique_func(list: &mut Vec<FuncId>, f: FuncId) {
    if !list.contains(&f) {
        list.push(f);
    }
}

fn peel_closure_func(module: &Module, mut v: ValueId) -> Option<FuncId> {
    let mut visited = HashSet::new();
    while visited.insert(v) {
        let val = module.value(v)?;
        match val.def {
            ValueDef::Const(c) => {
                return match module.consts.get(c) {
                    Some(Const::MethodRef { func: f, .. }) => Some(*f),
                    _ => None,
                };
            }
            ValueDef::Inst(iid) => match &module.inst(iid)?.op {
                Op::Mov { src } => {
                    v = peel_movs(module, *src);
                }
                Op::AllocClosure { func: src }
                | Op::CreateGenerator { func: src }
                | Op::CreateAsyncGenerator { func: src }
                | Op::DefineMethod { func: src, .. } => {
                    v = *src;
                }
                Op::DefineFunc { body, .. } => return Some(*body),
                Op::LoadConst(c) => {
                    return match module.consts.get(*c) {
                        Some(Const::MethodRef { func: f, .. }) => Some(*f),
                        _ => None,
                    };
                }
                _ => return None,
            },
            ValueDef::Param(_) | ValueDef::ExceptionParam(_) => return None,
        }
    }
    None
}

fn compute_augmented_rpo(
    module: &Module,
    func_id: FuncId,
    exc_map: &ExceptionHandlerMap,
) -> Vec<BlockId> {
    let Some(func) = module.func(func_id) else {
        return Vec::new();
    };
    let Some(entry) = func.entry() else {
        return Vec::new();
    };
    erek_ir::cfg::compute_rpo_with(entry, &func.blocks, |bb| {
        augmented_succs_throwing(module, exc_map, bb)
    })
}

fn compute_func_env_stacks(
    module: &Module,
    rpo: &[BlockId],
    exc_map: &ExceptionHandlerMap,
    entry_stack: &DualEnvStack,
    is_lex_or_cap: &[bool],
    stack_at: &mut HashMap<InstId, DualEnvStack>,
) {
    if rpo.is_empty() {
        return;
    }
    let mut block_to_rpo: HashMap<BlockId, usize> = HashMap::with_capacity(rpo.len());
    for (idx, &b) in rpo.iter().enumerate() {
        block_to_rpo.entry(b).or_insert(idx);
    }

    let mut in_stacks: Vec<Option<DualEnvStack>> = vec![None; rpo.len()];
    let mut wl: BTreeSet<usize> = BTreeSet::new();
    let mut next_seed = 0usize;

    loop {
        while next_seed < rpo.len() && in_stacks[next_seed].is_some() {
            next_seed += 1;
        }
        if next_seed >= rpo.len() {
            break;
        }
        in_stacks[next_seed] = Some(entry_stack.clone());
        wl.insert(next_seed);

        while let Some(rpo_idx) = wl.pop_first() {
            let b = rpo[rpo_idx];
            let Some(bb) = module.block(b) else {
                continue;
            };
            let mut cur = in_stacks[rpo_idx]
                .clone()
                .unwrap_or_else(|| entry_stack.clone());
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if is_lex_or_cap.get(iid.index()).copied().unwrap_or(false) {
                    match stack_at.get_mut(&iid) {
                        Some(existing) => {
                            merge_dual_env_stacks(existing, &cur);
                        }
                        None => {
                            stack_at.insert(iid, cur.clone());
                        }
                    }
                }
                match &inst.op {
                    Op::NewLexEnv {
                        kind: LexEnvKind::Sendable,
                        ..
                    } => {
                        push_env_site(&mut cur.sendable, iid);
                    }
                    Op::NewLexEnv { .. } | Op::NewLexEnvWithName { .. } => {
                        push_env_site(&mut cur.plain, iid);
                    }
                    Op::PopLexEnv => {
                        // `PopLexEnv` (`poplexenv`) pops only `Plain` lexical environments;
                        // `Sendable` environments are NOT popped by `PopLexEnv`.
                        cur.plain.pop();
                    }
                    _ => {}
                }
            }
            for succ in augmented_succs_throwing(module, exc_map, b) {
                let Some(&succ_idx) = block_to_rpo.get(&succ) else {
                    continue;
                };
                let changed = match &mut in_stacks[succ_idx] {
                    Some(dst) => merge_dual_env_stacks(dst, &cur),
                    slot @ None => {
                        *slot = Some(cur.clone());
                        true
                    }
                };
                if changed {
                    wl.insert(succ_idx);
                }
            }
        }
    }
}

fn push_env_site(stack: &mut EnvStack, site: InstId) {
    stack.push(vec![site]);
    if stack.len() > MAX_ENV_DEPTH {
        let overflow = stack.len() - MAX_ENV_DEPTH;
        stack.drain(0..overflow);
    }
}

fn merge_dual_env_stacks(dst: &mut DualEnvStack, src: &DualEnvStack) -> bool {
    let c_plain = merge_env_stacks(&mut dst.plain, &src.plain);
    let c_sendable = merge_env_stacks(&mut dst.sendable, &src.sendable);
    c_plain || c_sendable
}

fn merge_env_stacks(dst: &mut EnvStack, src: &[Vec<InstId>]) -> bool {
    let src = &src[src.len().saturating_sub(MAX_ENV_DEPTH)..];
    if src.is_empty() {
        return false;
    }
    let mut changed = false;
    if src.len() > dst.len() {
        let extra = src.len() - dst.len();
        let mut expanded = Vec::with_capacity(src.len());
        for slot in &src[..extra] {
            expanded.push(slot.clone());
        }
        expanded.append(dst);
        *dst = expanded;
        changed = true;
    }
    let d_len = dst.len();
    let s_len = src.len();
    for off in 0..s_len {
        let d_slot = &mut dst[d_len - 1 - off];
        let s_slot = &src[s_len - 1 - off];
        for &site in s_slot {
            if !d_slot.contains(&site) && d_slot.len() < MAX_ENV_SITES_PER_SLOT {
                d_slot.push(site);
                d_slot.sort();
                changed = true;
            }
        }
    }
    changed
}

fn insert_prov(set: &mut BTreeSet<Prov>, p: Prov) -> bool {
    if set.contains(&p) || set.len() >= MAX_PROV_SET {
        return false;
    }
    set.insert(p)
}

fn insert_prov_checked(set: &mut BTreeSet<Prov>, p: Prov, truncated: &mut bool) -> bool {
    if set.contains(&p) {
        return false;
    }
    if set.len() >= MAX_PROV_SET {
        *truncated = true;
        return false;
    }
    set.insert(p)
}

fn union_prov_set(dst: &mut BTreeSet<Prov>, src: &BTreeSet<Prov>) -> bool {
    let mut changed = false;
    for &p in src {
        if dst.len() >= MAX_PROV_SET {
            break;
        }
        if dst.insert(p) {
            changed = true;
        }
    }
    changed
}

fn union_prov_set_checked(
    dst: &mut BTreeSet<Prov>,
    src: &BTreeSet<Prov>,
    truncated: &mut bool,
) -> bool {
    let mut changed = false;
    for &p in src {
        if dst.contains(&p) {
            continue;
        }
        if dst.len() >= MAX_PROV_SET {
            *truncated = true;
            break;
        }
        dst.insert(p);
        changed = true;
    }
    changed
}
