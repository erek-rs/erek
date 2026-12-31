//! Ergonomic, verifier-clean SSA [`FuncBuilder`] and [`Module`] fixture
//! builders.

use crate::cfg::normal_succs;
use crate::consts::{Const, ConstView, LitMethodKind};
use crate::frame::{FrameAbi, FrameSlots, this_param_index};
use crate::function::{Block, Edge, EdgeKind, FunctionData, Inst, Loc, TryRegion, Value, ValueDef};
use crate::id::{BlockId, ClassId, ConstId, FieldId, FuncId, InstId, ModuleRecordId, Sym, ValueId};
use crate::module::{
    ClassData, ClassRole, Dialect, EsModule, FuncRole, FunctionKind, Modifiers, Module,
    ModuleRecord, ModuleRecordKind, Signature, StaticCallableRole,
};
use crate::op::{
    CallKind, Capture, DefineClassData, EnvBase, EtsAsyncKind, LexEnvKind, MemberAttrs,
    ModuleVarKind, Op, OwnStoreKind, PhiInput, StaticBinOp, StaticCmpOp, StaticCmpTy, StaticElemTy,
    StaticScalarTy, StaticUnOp,
};
use crate::query::{CarrierPolicy, peel_value};
use crate::ty::{DynPrim, StaticTy, Ty};

#[inline]
const fn infer_const_ty(c: &Const) -> Ty {
    match c {
        Const::Undefined => Ty::DynPrim(DynPrim::Undefined),
        Const::Null => Ty::DynPrim(DynPrim::Null),
        Const::Bool(_) => Ty::DynPrim(DynPrim::Bool),
        Const::Int32(_) | Const::Float32(_) | Const::Number(_) => Ty::DynPrim(DynPrim::Number),
        Const::String(_) => Ty::DynPrim(DynPrim::String),
        Const::BigInt(_) => Ty::DynPrim(DynPrim::BigInt),
        Const::Int64(_) => Ty::Static(StaticTy::I64),
        Const::UInt64(_) => Ty::Static(StaticTy::U64),
        _ => Ty::Any,
    }
}

fn ensure_default_owner_class(module: &mut Module) -> ClassId {
    if let Some((idx, _)) = module
        .classes
        .iter()
        .enumerate()
        .find(|(_, c)| c.role == ClassRole::Global)
    {
        return ClassId::new(idx as u32);
    }
    if !module.classes.is_empty() {
        return ClassId::new(0);
    }
    let desc = module.sym.intern("LMain;");
    let name = module.sym.intern("Main");
    let mut cls = ClassData::new(desc, name);
    cls.role = ClassRole::Global;
    let cid = ClassId::new(module.classes.len() as u32);
    module.classes.push(cls);
    cid
}

#[inline]
fn formal_arity_u16(module: &Module, fid: FuncId) -> u16 {
    let Some(fd) = module.func(fid) else {
        return 0;
    };
    let offset = FrameSlots::of(module, fd).formal_offset();
    u16::try_from(fd.params.len().saturating_sub(offset)).unwrap_or(u16::MAX)
}

/// Maximum parameter count representable by [`ValueDef::Param`]`(u16)` (`0..=65_535`).
const MAX_FUNC_PARAMS: usize = (u16::MAX as usize) + 1;

#[inline]
fn infer_method_length(module: &Module, func: ValueId) -> u16 {
    let root = peel_value(module, func, CarrierPolicy::CALLABLE_NO_GENERATORS);
    let Some(val) = module.value(root) else {
        return 0;
    };
    match val.def {
        ValueDef::Inst(iid) => match module.inst(iid).map(|i| &i.op) {
            Some(Op::DefineFunc { length, .. }) => *length,
            _ => 0,
        },
        ValueDef::Const(cid) => match module.consts.get(cid) {
            Some(ConstView::MethodRef { func: fid, .. }) => formal_arity_u16(module, fid),
            _ => 0,
        },
        ValueDef::Param(_) | ValueDef::ExceptionParam(_) => 0,
    }
}

/// Method descriptor for constructing a class member buffer via
/// [`FuncBuilder::define_class`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ClassMethodSpec {
    /// Property name symbol in [`Module::sym`].
    pub name: Sym,
    /// Target function in [`Module::functions`].
    pub func: FuncId,
    /// Method-literal tag kind (`Method`, `Getter`, `Setter`,
    /// `GeneratorMethod`, or `AsyncGeneratorMethod`).
    pub kind: LitMethodKind,
    /// `true` when installed on the class constructor (`static`), `false` when
    /// installed on `.prototype`.
    pub is_static: bool,
}

impl ClassMethodSpec {
    /// Construct a [`ClassMethodSpec`] with explicit [`LitMethodKind`] and
    /// `is_static` placement.
    #[must_use]
    #[inline]
    pub const fn new(name: Sym, func: FuncId, kind: LitMethodKind, is_static: bool) -> Self {
        Self {
            name,
            func,
            kind,
            is_static,
        }
    }

    /// Construct an instance method specification (`LitMethodKind::Method`,
    /// `is_static = false`).
    #[must_use]
    #[inline]
    pub const fn instance(name: Sym, func: FuncId) -> Self {
        Self::new(name, func, LitMethodKind::Method, false)
    }

    /// Construct a `static` method specification (`LitMethodKind::Method`,
    /// `is_static = true`).
    #[must_use]
    #[inline]
    pub const fn static_method(name: Sym, func: FuncId) -> Self {
        Self::new(name, func, LitMethodKind::Method, true)
    }

    /// Construct an instance getter specification (`LitMethodKind::Getter`,
    /// `is_static = false`; chain [`Self::as_static`] for a `static` getter).
    #[must_use]
    #[inline]
    pub const fn getter(name: Sym, func: FuncId) -> Self {
        Self::new(name, func, LitMethodKind::Getter, false)
    }

    /// Construct an instance setter specification (`LitMethodKind::Setter`,
    /// `is_static = false`; chain [`Self::as_static`] for a `static` setter).
    #[must_use]
    #[inline]
    pub const fn setter(name: Sym, func: FuncId) -> Self {
        Self::new(name, func, LitMethodKind::Setter, false)
    }

    /// Mark this method specification as `static` (`is_static = true`).
    #[must_use]
    #[inline]
    pub const fn as_static(mut self) -> Self {
        self.is_static = true;
        self
    }
}

impl Module {
    /// Intern `descriptor` and `name` in [`Self::sym`], append a [`ClassData`]
    /// with `role` to [`Self::classes`], and return its [`ClassId`].
    pub fn add_class(&mut self, descriptor: &str, name: &str, role: ClassRole) -> ClassId {
        let desc_sym = self.sym.intern(descriptor);
        let name_sym = self.sym.intern(name);
        let mut cls = ClassData::new(desc_sym, name_sym);
        cls.role = role;
        let cid = ClassId::new(self.classes.len() as u32);
        self.classes.push(cls);
        cid
    }

    /// Create an [`ModuleRecordKind::Esm`] [`ModuleRecord`] owned by `class_id`
    /// (when `entry_func` is `Some(fid)`, `fid`'s `class_id` must equal
    /// `class_id` to satisfy module verification), wire
    /// `self.classes[class_id].module_record = Some(id)`, and return its
    /// [`ModuleRecordId`].
    pub fn attach_es_module(
        &mut self,
        class_id: ClassId,
        record_name: &str,
        entry_func: Option<FuncId>,
        esm: EsModule,
    ) -> ModuleRecordId {
        let name = self.sym.intern(record_name);
        self.add_module_record(ModuleRecord {
            name,
            owner_class: Some(class_id),
            entry_func,
            kind: ModuleRecordKind::Esm(esm),
        })
    }

    /// Start building a [`Dialect::DynamicEcma`] function owned by `class_id`,
    /// automatically allocating `frame_abi.slots.implicit_count() + formal_arity`
    /// [`Ty::Any`] parameter slots (clamped to `<= 65,536`, i.e.
    /// `usize::from(u16::MAX) + 1`, the [`ValueDef::Param`]`(u16)` index domain).
    ///
    /// Note: [`FrameAbi::DYNAMIC_DEFAULT`] models an unannotated dynamic frame
    /// (`explicit = false`); synthetic fixtures targeting downstream precise
    /// slot binding (`N66`) should either call
    /// `b.set_modifiers(Modifiers::STATIC)` or pass an `explicit = true`
    /// [`FrameAbi`] ([`FrameAbi::HERMES_DEFAULT`] or
    /// [`FrameAbi::from_call_type_bits`]).
    pub fn build_dynamic_func(
        &mut self,
        class_id: ClassId,
        name: &str,
        kind: FunctionKind,
        frame_abi: FrameAbi,
        formal_arity: usize,
    ) -> FuncBuilder<'_> {
        let name_sym = self.sym.intern(name);
        let total_params = frame_abi
            .slots
            .implicit_count()
            .saturating_add(formal_arity)
            .min(MAX_FUNC_PARAMS);
        let param_tys = vec![Ty::Any; total_params];
        FuncBuilder::in_class(
            self,
            class_id,
            name_sym,
            kind,
            Dialect::DynamicEcma,
            frame_abi,
            &param_tys,
        )
    }

    /// Start building a [`Dialect::StaticArkTS`] function body owned by
    /// `class_id` with an allocated entry block, configuring
    /// `FrameAbi::for_static_arkts(modifiers.contains(Modifiers::STATIC))`,
    /// `modifiers`, and `Signature { return_ty, param_tys }` (clamping
    /// `param_tys` to `<= 65,536` slots to match [`FuncBuilder::in_class`]).
    ///
    /// Note: `param_tys` follows [`FuncBuilder::in_class`] calling-convention
    /// order — on non-`Modifiers::STATIC` instance methods and constructors
    /// (`H = 1`, [`FrameSlots::STATIC_INSTANCE`]), `param_tys[0]` **must**
    /// include the explicit `this` receiver parameter followed by declared
    /// formals at `param_tys[1..]`, whereas on `Modifiers::STATIC` methods
    /// (`H = 0`, [`FrameSlots::NONE`]), `param_tys` contains only declared
    /// formals. Bodyless declarations (`EXTERNAL`, `ABSTRACT`, `NATIVE`) must
    /// not carry body blocks and should use [`FunctionData::with_dialect_and_modifiers`]
    /// directly instead.
    pub fn build_static_func(
        &mut self,
        class_id: ClassId,
        name: &str,
        kind: FunctionKind,
        modifiers: Modifiers,
        param_tys: &[Ty],
        return_ty: Option<Ty>,
    ) -> FuncBuilder<'_> {
        let name_sym = self.sym.intern(name);
        let capped_param_tys = &param_tys[..param_tys.len().min(MAX_FUNC_PARAMS)];
        let frame_abi = FrameAbi::for_static_arkts(modifiers.contains(Modifiers::STATIC));
        let mut b = FuncBuilder::in_class(
            self,
            class_id,
            name_sym,
            kind,
            Dialect::StaticArkTS,
            frame_abi,
            capped_param_tys,
        );
        b.set_modifiers(modifiers);
        b.set_sig(Some(Signature {
            return_ty,
            param_tys: capped_param_tys.to_vec(),
        }));
        b
    }
}

/// Ergonomic builder for constructing a verified [`FunctionData`] body inside a [`Module`].
pub struct FuncBuilder<'a> {
    module: &'a mut Module,
    func_id: FuncId,
    class_id: ClassId,
    entry: BlockId,
    cur_block: BlockId,
    cur_loc: Option<Loc>,
}

impl<'a> FuncBuilder<'a> {
    /// Start building a new function in `module`, automatically selecting or
    /// creating a top-level owning class, allocating the entry block, and
    /// materializing `ValueDef::Param` slots for `param_tys`.
    pub fn new(
        module: &'a mut Module,
        name: Sym,
        kind: FunctionKind,
        dialect: Dialect,
        frame_abi: FrameAbi,
        param_tys: &[Ty],
    ) -> Self {
        let class_id = ensure_default_owner_class(module);
        Self::in_class(module, class_id, name, kind, dialect, frame_abi, param_tys)
    }

    /// Start building a new function owned by an explicit `class_id` in
    /// `module`, materializing up to `65,536` (`usize::from(u16::MAX) + 1`)
    /// [`ValueDef::Param`]`(u16)` entries from `param_tys`.
    pub fn in_class(
        module: &'a mut Module,
        class_id: ClassId,
        name: Sym,
        kind: FunctionKind,
        dialect: Dialect,
        frame_abi: FrameAbi,
        param_tys: &[Ty],
    ) -> Self {
        let capped_param_tys = &param_tys[..param_tys.len().min(MAX_FUNC_PARAMS)];
        let entry = BlockId::new(module.blocks.len() as u32);
        module.blocks.push(Block::default());

        let mut fd = FunctionData::with_dialect(class_id, name, kind, dialect);
        fd.frame_abi = frame_abi;
        fd.blocks.push(entry);
        fd.params.reserve(capped_param_tys.len());
        for (idx, ty) in capped_param_tys.iter().enumerate() {
            let vid = ValueId::new(module.values.len() as u32);
            module.values.push(Value {
                def: ValueDef::Param(idx as u16),
                ty: ty.clone(),
            });
            fd.params.push(vid);
        }

        let func_id = FuncId::new(module.functions.len() as u32);
        module.functions.push(fd);
        if let Some(cls) = module.classes.get_mut(class_id.index())
            && !cls.methods.contains(&func_id)
        {
            cls.methods.push(func_id);
        }

        Self {
            module,
            func_id,
            class_id,
            entry,
            cur_block: entry,
            cur_loc: None,
        }
    }

    /// Reserved [`FuncId`] of the function being constructed.
    #[must_use]
    #[inline]
    pub const fn func_id(&self) -> FuncId {
        self.func_id
    }

    /// Owning [`ClassId`] of the function being constructed.
    #[must_use]
    #[inline]
    pub const fn class_id(&self) -> ClassId {
        self.class_id
    }

    /// Immutable access to the underlying [`Module`].
    #[must_use]
    #[inline]
    pub fn module(&self) -> &Module {
        self.module
    }

    /// Mutable access to the underlying [`Module`].
    #[must_use]
    #[inline]
    pub fn module_mut(&mut self) -> &mut Module {
        self.module
    }

    /// Entry [`BlockId`] of this function (`blocks[0]`).
    #[must_use]
    #[inline]
    pub const fn entry_block(&self) -> BlockId {
        self.entry
    }

    /// Currently active insertion [`BlockId`].
    #[must_use]
    #[inline]
    pub const fn current_block(&self) -> BlockId {
        self.cur_block
    }

    /// Allocate a new empty [`Block`], append it to this function's block list,
    /// and return its [`BlockId`].
    pub fn new_block(&mut self) -> BlockId {
        let bb = BlockId::new(self.module.blocks.len() as u32);
        self.module.blocks.push(Block::default());
        if let Some(fd) = self.module.functions.get_mut(self.func_id.index()) {
            fd.blocks.push(bb);
        }
        bb
    }

    /// Switch the insertion cursor to `bb`.
    #[inline]
    pub fn switch_to_block(&mut self, bb: BlockId) {
        self.cur_block = bb;
    }

    /// Set the source location attached to subsequently emitted instructions.
    #[inline]
    pub fn set_loc(&mut self, loc: Option<Loc>) {
        self.cur_loc = loc;
    }

    /// Set [`FunctionData::role`] on the function being constructed.
    #[inline]
    pub fn set_role(&mut self, role: FuncRole) {
        if let Some(fd) = self.module.functions.get_mut(self.func_id.index()) {
            fd.role = role;
        }
    }

    /// Set [`FunctionData::static_role`] on the function being constructed.
    #[inline]
    pub fn set_static_role(&mut self, static_role: StaticCallableRole) {
        if let Some(fd) = self.module.functions.get_mut(self.func_id.index()) {
            fd.static_role = static_role;
        }
    }

    /// Update [`FunctionData::modifiers`] (synchronizing [`FunctionData::is_external`]
    /// and static-dialect [`FrameAbi`] if needed).
    #[inline]
    pub fn set_modifiers(&mut self, modifiers: Modifiers) {
        if let Some(fd) = self.module.functions.get_mut(self.func_id.index()) {
            fd.set_modifiers(modifiers);
        }
    }

    /// Update external status on both [`FunctionData::is_external`] and
    /// [`Modifiers::EXTERNAL`] in [`FunctionData::modifiers`].
    #[inline]
    pub fn set_external(&mut self, is_external: bool) {
        if let Some(fd) = self.module.functions.get_mut(self.func_id.index()) {
            fd.set_external(is_external);
        }
    }

    /// Set [`FunctionData::sig`] on the function being constructed.
    #[inline]
    pub fn set_sig(&mut self, sig: Option<Signature>) {
        if let Some(fd) = self.module.functions.get_mut(self.func_id.index()) {
            fd.sig = sig;
        }
    }

    /// Look up parameter `idx` (`None` if `idx >= params.len()`).
    #[must_use]
    #[inline]
    pub fn param(&self, idx: usize) -> Option<ValueId> {
        self.module
            .functions
            .get(self.func_id.index())?
            .params
            .get(idx)
            .copied()
    }

    /// Slice of all parameter [`ValueId`]s of this function.
    #[must_use]
    #[inline]
    pub fn params(&self) -> &[ValueId] {
        self.module
            .functions
            .get(self.func_id.index())
            .map_or(&[], |fd| fd.params.as_slice())
    }

    /// Allocate a [`ValueDef::ExceptionParam`] bound to [`Self::current_block`].
    pub fn exception_param(&mut self, ty: Ty) -> ValueId {
        self.exception_param_for(self.cur_block, ty)
    }

    /// Allocate a [`ValueDef::ExceptionParam`] bound to `handler`.
    pub fn exception_param_for(&mut self, handler: BlockId, ty: Ty) -> ValueId {
        let vid = ValueId::new(self.module.values.len() as u32);
        self.module.values.push(Value {
            def: ValueDef::ExceptionParam(handler),
            ty,
        });
        vid
    }

    /// Materialize a function-scoped [`ValueDef::Const`] entry registered in
    /// [`FunctionData::frame_init_consts`].
    pub fn frame_const(&mut self, c: Const, ty: Ty) -> ValueId {
        let cid = self.module.consts.intern(c);
        let vid = ValueId::new(self.module.values.len() as u32);
        self.module.values.push(Value {
            def: ValueDef::Const(cid),
            ty,
        });
        if let Some(fd) = self.module.functions.get_mut(self.func_id.index()) {
            fd.frame_init_consts.push(vid);
        }
        vid
    }

    /// Intern `c` into [`Module::consts`] and emit a constant value in the
    /// current block (`Op::LoadConst` for loadable scalar constants;
    /// [`Self::frame_const`] for non-scalar shapes and `MethodRef`s).
    pub fn const_val(&mut self, c: Const) -> ValueId {
        let ty = infer_const_ty(&c);
        if c.is_loadable_scalar() {
            let cid = self.module.consts.intern(c);
            self.emit_val(Op::LoadConst(cid), ty)
        } else {
            self.frame_const(c, ty)
        }
    }

    /// Emit `undefined` in the current block.
    pub fn const_undefined(&mut self) -> ValueId {
        self.const_val(Const::Undefined)
    }

    /// Emit `null` in the current block.
    pub fn const_null(&mut self) -> ValueId {
        self.const_val(Const::Null)
    }

    /// Emit boolean literal `b` in the current block.
    pub fn const_bool(&mut self, b: bool) -> ValueId {
        self.const_val(Const::Bool(b))
    }

    /// Emit 32-bit signed integer literal `n` in the current block.
    pub fn const_i32(&mut self, n: i32) -> ValueId {
        self.const_val(Const::Int32(n as u32))
    }

    /// Emit IEEE-754 `f64` number literal `v` in the current block.
    pub fn const_f64(&mut self, v: f64) -> ValueId {
        self.const_val(Const::number(v))
    }

    /// Intern `s` in [`Module::sym`] and emit a [`Const::String`] in the current block.
    pub fn const_str(&mut self, s: &str) -> ValueId {
        let sym = self.module.sym.intern(s);
        self.const_val(Const::String(sym))
    }

    /// Append a result-producing instruction `(op, ty)` to [`Self::current_block`],
    /// returning `(inst_id, result_val)`. If `op` is [`Op::Phi`], inserts at the
    /// end of the block's leading phi prefix.
    pub fn emit_val_with_id(&mut self, op: Op, ty: Ty) -> (InstId, ValueId) {
        let is_phi = op.is_phi();
        let iid = InstId::new(self.module.insts.len() as u32);
        let vid = ValueId::new(self.module.values.len() as u32);
        self.module.values.push(Value {
            def: ValueDef::Inst(iid),
            ty,
        });
        self.module.insts.push(Inst {
            op,
            result: Some(vid),
            block: self.cur_block,
            loc: self.cur_loc,
        });
        let bb_idx = self.cur_block.index();
        if is_phi {
            let phi_len = self.module.blocks.get(bb_idx).map_or(0, |blk| {
                blk.insts
                    .iter()
                    .take_while(|&&existing| {
                        self.module
                            .insts
                            .get(existing.index())
                            .is_some_and(|i| i.op.is_phi())
                    })
                    .count()
            });
            if let Some(blk) = self.module.blocks.get_mut(bb_idx) {
                blk.insts.insert(phi_len, iid);
            }
        } else if let Some(blk) = self.module.blocks.get_mut(bb_idx) {
            blk.insts.push(iid);
        }
        (iid, vid)
    }

    /// Append a result-producing instruction `(op, ty)` to [`Self::current_block`],
    /// returning its result [`ValueId`].
    pub fn emit_val(&mut self, op: Op, ty: Ty) -> ValueId {
        self.emit_val_with_id(op, ty).1
    }

    /// Append a void/terminator instruction `op` to [`Self::current_block`],
    /// automatically wiring deduplicated [`EdgeKind::Normal`] predecessor edges
    /// when `op.is_terminator()` is `true`.
    pub fn emit_void(&mut self, op: Op) -> InstId {
        let succs = if op.is_terminator() {
            Some(normal_succs(&op))
        } else {
            None
        };
        let iid = InstId::new(self.module.insts.len() as u32);
        self.module.insts.push(Inst {
            op,
            result: None,
            block: self.cur_block,
            loc: self.cur_loc,
        });
        if let Some(blk) = self.module.blocks.get_mut(self.cur_block.index()) {
            blk.insts.push(iid);
            if let Some(targets) = succs {
                let from = self.cur_block;
                for &succ in targets.as_slice() {
                    if let Some(succ_bb) = self.module.blocks.get_mut(succ.index()) {
                        let edge = Edge {
                            from,
                            kind: EdgeKind::Normal,
                        };
                        if !succ_bb.preds.contains(&edge) {
                            succ_bb.preds.push(edge);
                        }
                    }
                }
            }
        }
        iid
    }

    /// Emit an [`Op::Phi`] at the leading phi prefix of [`Self::current_block`]
    /// from `(pred_block, value)` pairs, inferring [`EdgeKind::Exceptional`] when
    /// `pred_block` already connects solely via an exceptional edge and
    /// defaulting to [`EdgeKind::Normal`] otherwise.
    pub fn emit_phi(&mut self, inputs: Vec<(BlockId, ValueId)>, ty: Ty) -> ValueId {
        let preds = self
            .module
            .blocks
            .get(self.cur_block.index())
            .map_or(&[][..], |blk| blk.preds.as_slice());
        let entries: Vec<PhiInput> = inputs
            .into_iter()
            .map(|(pred_bb, val)| {
                let has_normal = preds
                    .iter()
                    .any(|e| e.from == pred_bb && e.kind == EdgeKind::Normal);
                let has_exc = preds
                    .iter()
                    .any(|e| e.from == pred_bb && e.kind == EdgeKind::Exceptional);
                let kind = if !has_normal && has_exc {
                    EdgeKind::Exceptional
                } else {
                    EdgeKind::Normal
                };
                PhiInput::new(
                    Edge {
                        from: pred_bb,
                        kind,
                    },
                    val,
                )
            })
            .collect();
        self.emit_phi_edges(entries, ty)
    }

    /// Emit an [`Op::Phi`] with explicit kind-qualified [`PhiInput`] entries at the
    /// leading phi prefix of [`Self::current_block`].
    pub fn emit_phi_edges(&mut self, entries: Vec<PhiInput>, ty: Ty) -> ValueId {
        self.emit_val(Op::Phi { entries }, ty)
    }

    /// Emit `Op::Return { value }` in [`Self::current_block`].
    pub fn ret(&mut self, value: Option<ValueId>) -> InstId {
        self.emit_void(Op::Return { value })
    }

    /// Emit `Op::Branch { dest: target }` and wire `current_block -> target` (`Normal`).
    pub fn branch(&mut self, target: BlockId) -> InstId {
        self.emit_void(Op::Branch { dest: target })
    }

    /// Emit `Op::CondBranch` and wire deduplicated `Normal` edges to `if_true` and `if_false`.
    pub fn cond_branch(&mut self, cond: ValueId, if_true: BlockId, if_false: BlockId) -> InstId {
        self.emit_void(Op::CondBranch {
            cond,
            true_dest: if_true,
            false_dest: if_false,
        })
    }

    /// Emit `Op::Throw { value: exc }` in [`Self::current_block`].
    pub fn throw(&mut self, exc: ValueId) -> InstId {
        self.emit_void(Op::Throw { value: exc })
    }

    // ── Frame slots, copies & dynamic ECMAScript helpers (`#177`) ──────

    /// Look up the `this`-receiver parameter [`ValueId`] of this function via
    /// [`this_param_index`], returning `None` when the [`FrameAbi`] carries no
    /// `this` slot or `params` is shorter than the implicit header.
    #[must_use]
    #[inline]
    pub fn this_param(&self) -> Option<ValueId> {
        let fd = self.module.func(self.func_id)?;
        let idx = this_param_index(self.module, fd)?;
        fd.params.get(idx).copied()
    }

    /// Look up declared formal parameter `idx` (`0`-based after the function's
    /// leading implicit [`FrameSlots`] prefix), returning `None` if out of
    /// bounds.
    #[must_use]
    #[inline]
    pub fn formal_param(&self, idx: usize) -> Option<ValueId> {
        let fd = self.module.func(self.func_id)?;
        let slot = FrameSlots::of(self.module, fd)
            .formal_offset()
            .checked_add(idx)?;
        fd.params.get(slot).copied()
    }

    /// Emit [`Const::Hole`] (the TDZ uninitialized-binding sentinel) in the
    /// current block.
    pub fn const_hole(&mut self) -> ValueId {
        self.const_val(Const::Hole)
    }

    /// Emit [`Op::Mov`] copying `src` while preserving `src`'s [`Ty`]
    /// ([`Ty::Any`] fallback if `src` is out of bounds).
    pub fn mov(&mut self, src: ValueId) -> ValueId {
        let ty = self.module.value(src).map_or(Ty::Any, |v| v.ty.clone());
        self.emit_val(Op::Mov { src }, ty)
    }

    /// Emit [`Op::Call`] with explicit `this`, `args`, and [`CallKind`],
    /// yielding [`Ty::Any`].
    pub fn call(
        &mut self,
        callee: ValueId,
        this: Option<ValueId>,
        args: impl Into<Vec<ValueId>>,
        kind: CallKind,
    ) -> ValueId {
        self.emit_val(
            Op::Call {
                callee,
                this,
                args: args.into(),
                kind,
            },
            Ty::Any,
        )
    }

    /// Emit a [`CallKind::Direct`] call to `callee` with `this` and `args`,
    /// yielding [`Ty::Any`].
    pub fn call_direct(
        &mut self,
        callee: ValueId,
        this: Option<ValueId>,
        args: impl Into<Vec<ValueId>>,
    ) -> ValueId {
        self.call(callee, this, args, CallKind::Direct)
    }

    /// Emit a [`CallKind::New`] constructor call (`new callee(args...)`),
    /// yielding [`Ty::Any`].
    pub fn call_new(&mut self, callee: ValueId, args: impl Into<Vec<ValueId>>) -> ValueId {
        self.call(callee, None, args, CallKind::New)
    }

    /// Load named property `method` from `recv` ([`Self::load_prop`]) and emit
    /// a [`CallKind::Dynamic`] method call with `this: Some(recv)`, yielding
    /// [`Ty::Any`].
    pub fn call_method(
        &mut self,
        recv: ValueId,
        method: &str,
        args: impl Into<Vec<ValueId>>,
    ) -> ValueId {
        let callee = self.load_prop(recv, method);
        self.call(callee, Some(recv), args, CallKind::Dynamic)
    }

    /// Intern an empty [`Const::ObjectLiteral`] shape and emit
    /// [`Op::AllocObject`], yielding [`Ty::Any`].
    pub fn alloc_empty_object(&mut self) -> ValueId {
        let shape = self.module.consts.intern_object([]);
        self.alloc_object(shape)
    }

    /// Emit [`Op::AllocObject`] for literal `shape`, yielding [`Ty::Any`].
    pub fn alloc_object(&mut self, shape: ConstId) -> ValueId {
        self.emit_val(Op::AllocObject { shape }, Ty::Any)
    }

    /// Emit [`Op::AllocArray`] with `shape: None` (`[]`), yielding [`Ty::Any`].
    pub fn alloc_empty_array(&mut self) -> ValueId {
        self.emit_val(Op::AllocArray { shape: None }, Ty::Any)
    }

    /// Emit [`Op::AllocArray`] with `shape: Some(shape)`, yielding [`Ty::Any`].
    pub fn alloc_array(&mut self, shape: ConstId) -> ValueId {
        self.emit_val(Op::AllocArray { shape: Some(shape) }, Ty::Any)
    }

    /// Intern `name` and emit [`Op::LoadProp`] (`object.name`), yielding
    /// [`Ty::Any`].
    pub fn load_prop(&mut self, object: ValueId, name: &str) -> ValueId {
        let sym = self.module.sym.intern(name);
        self.load_prop_sym(object, sym)
    }

    /// Emit [`Op::LoadProp`] for an already-interned symbol `name`, yielding
    /// [`Ty::Any`].
    pub fn load_prop_sym(&mut self, object: ValueId, name: Sym) -> ValueId {
        self.emit_val(Op::LoadProp { object, name }, Ty::Any)
    }

    /// Emit [`Op::LoadPropDyn`] (`object[key]`), yielding [`Ty::Any`].
    pub fn load_prop_dyn(&mut self, object: ValueId, key: ValueId) -> ValueId {
        self.emit_val(Op::LoadPropDyn { object, key }, Ty::Any)
    }

    /// Intern `name` and emit [`Op::StoreProp`] (`object.name = value`).
    pub fn store_prop(&mut self, object: ValueId, name: &str, value: ValueId) -> InstId {
        let sym = self.module.sym.intern(name);
        self.store_prop_sym(object, sym, value)
    }

    /// Emit [`Op::StoreProp`] (`object.name = value`) for an already-interned
    /// symbol `name`.
    pub fn store_prop_sym(&mut self, object: ValueId, name: Sym, value: ValueId) -> InstId {
        self.emit_void(Op::StoreProp {
            object,
            name,
            value,
        })
    }

    /// Intern `name` and emit [`Op::StoreOwnPropName`] with [`OwnStoreKind`].
    pub fn store_own_prop(
        &mut self,
        object: ValueId,
        name: &str,
        value: ValueId,
        kind: OwnStoreKind,
    ) -> InstId {
        let name = self.module.sym.intern(name);
        self.emit_void(Op::StoreOwnPropName {
            object,
            name,
            value,
            kind,
        })
    }

    /// Emit [`Op::StorePropDyn`] (`object[key] = value`).
    pub fn store_prop_dyn(&mut self, object: ValueId, key: ValueId, value: ValueId) -> InstId {
        self.emit_void(Op::StorePropDyn { object, key, value })
    }

    /// Intern `name` and emit [`Op::DefineMethod`] attaching closure `func` to
    /// `object` (inferring `.length` from `func`'s [`Op::DefineFunc`] or
    /// [`Const::MethodRef`] definition, defaulting to `0`), returning the
    /// instruction's defined closure [`ValueId`].
    pub fn define_method(&mut self, object: ValueId, name: &str, func: ValueId) -> ValueId {
        let name = self.module.sym.intern(name);
        let length = infer_method_length(self.module, func);
        self.emit_val(
            Op::DefineMethod {
                object,
                name,
                func,
                length,
            },
            Ty::Any,
        )
    }

    /// Emit [`Op::DefineGetterSetterByValue`] installing `getter` / `setter` on
    /// `obj[key]` with boolean SSA flag `set_name`, returning its result
    /// [`ValueId`].
    pub fn define_accessor_by_value(
        &mut self,
        obj: ValueId,
        key: ValueId,
        getter: ValueId,
        setter: ValueId,
        set_name: ValueId,
    ) -> ValueId {
        self.emit_val(
            Op::DefineGetterSetterByValue {
                obj,
                key,
                getter,
                setter,
                set_name,
            },
            Ty::Any,
        )
    }

    /// Emit [`Op::DefineFunc`] for `body` with [`EnvBase::Current`] and no
    /// explicit captures, yielding [`Ty::Any`].
    pub fn define_func(&mut self, body: FuncId, length: u16) -> ValueId {
        self.define_func_with_env(body, EnvBase::Current, [], length)
    }

    /// Emit [`Op::DefineFunc`] for `body` with explicit `env`, `captures`, and
    /// `length`, yielding [`Ty::Any`].
    pub fn define_func_with_env(
        &mut self,
        body: FuncId,
        env: EnvBase,
        captures: impl Into<Vec<Capture>>,
        length: u16,
    ) -> ValueId {
        self.emit_val(
            Op::DefineFunc {
                body,
                env,
                captures: captures.into(),
                length,
            },
            Ty::Any,
        )
    }

    /// Emit [`Op::AllocClosure`] wrapping a [`Op::DefineFunc`] (or
    /// [`Const::MethodRef`]) `func` value, yielding [`Ty::Any`].
    pub fn alloc_closure(&mut self, func: ValueId) -> ValueId {
        self.emit_val(Op::AllocClosure { func }, Ty::Any)
    }

    /// Emit [`Self::define_func`] followed immediately by
    /// [`Self::alloc_closure`] for `body` and `length`, returning the allocated
    /// closure [`ValueId`].
    pub fn define_closure(&mut self, body: FuncId, length: u16) -> ValueId {
        let df = self.define_func(body, length);
        self.alloc_closure(df)
    }

    /// Intern a canonical class member buffer ([`Const::ArrayLiteral`] with
    /// per-method [`Const::MethodAffiliate`] arities and trailing
    /// `nonStaticNum` count, stably ordering instance members before `static`
    /// members to satisfy the literal-buffer placement contract alongside
    /// [`DefineClassData::member_attrs`]) and emit [`Op::DefineClass`],
    /// yielding [`Ty::Any`].
    pub fn define_class(
        &mut self,
        ctor: FuncId,
        heritage: Option<ValueId>,
        methods: &[ClassMethodSpec],
    ) -> ValueId {
        let mut items = Vec::with_capacity(methods.len().saturating_mul(3).saturating_add(1));
        let mut member_attrs = Vec::with_capacity(methods.len());
        let mut non_static_count = 0usize;
        for pass_static in [false, true] {
            for spec in methods.iter().filter(|m| m.is_static == pass_static) {
                if !spec.is_static {
                    non_static_count += 1;
                }
                let key_cid = self.module.consts.intern(Const::String(spec.name));
                let mref_cid = self
                    .module
                    .consts
                    .intern(Const::method_ref_with_kind(spec.func, spec.kind));
                let aff_cid = self
                    .module
                    .consts
                    .intern(Const::MethodAffiliate(formal_arity_u16(
                        self.module,
                        spec.func,
                    )));
                items.push(key_cid);
                items.push(mref_cid);
                items.push(aff_cid);
                let fn_kind = match spec.kind {
                    LitMethodKind::Getter => FunctionKind::Getter,
                    LitMethodKind::Setter => FunctionKind::Setter,
                    LitMethodKind::GeneratorMethod => FunctionKind::Generator,
                    LitMethodKind::AsyncGeneratorMethod => FunctionKind::AsyncGenerator,
                    LitMethodKind::Method => FunctionKind::Function,
                };
                member_attrs.push(MemberAttrs {
                    is_static: spec.is_static,
                    kind: fn_kind,
                });
            }
        }
        let non_static_u32 = i32::try_from(non_static_count).unwrap_or(i32::MAX) as u32;
        items.push(self.module.consts.intern(Const::Int32(non_static_u32)));
        let members = self.module.consts.intern_array(&items);
        let count = formal_arity_u16(self.module, ctor);
        self.emit_val(
            Op::DefineClass(Box::new(DefineClassData {
                ctor,
                heritage,
                members,
                member_attrs,
                count,
            })),
            Ty::Any,
        )
    }

    /// Emit [`Op::NewLexEnv`] parented at [`EnvBase::Current`] with `num_vars`
    /// slots and flavor `kind`, yielding [`Ty::Any`].
    pub fn new_lex_env(&mut self, num_vars: u16, kind: LexEnvKind) -> ValueId {
        self.new_lex_env_with_parent(EnvBase::Current, num_vars, kind)
    }

    /// Emit [`Op::NewLexEnv`] with explicit `parent`, `num_vars`, and `kind`,
    /// yielding [`Ty::Any`].
    pub fn new_lex_env_with_parent(
        &mut self,
        parent: EnvBase,
        num_vars: u16,
        kind: LexEnvKind,
    ) -> ValueId {
        self.emit_val(
            Op::NewLexEnv {
                parent,
                num_vars,
                kind,
            },
            Ty::Any,
        )
    }

    /// Emit [`Op::PopLexEnv`].
    pub fn pop_lex_env(&mut self) -> InstId {
        self.emit_void(Op::PopLexEnv)
    }

    /// Emit [`Op::PutLexVar`] relative to [`EnvBase::Current`].
    pub fn put_lex_var(
        &mut self,
        level: u16,
        slot: u16,
        value: ValueId,
        kind: LexEnvKind,
    ) -> InstId {
        self.put_lex_var_in(EnvBase::Current, level, slot, value, kind)
    }

    /// Emit [`Op::PutLexVar`] relative to explicit `env`.
    pub fn put_lex_var_in(
        &mut self,
        env: EnvBase,
        level: u16,
        slot: u16,
        value: ValueId,
        kind: LexEnvKind,
    ) -> InstId {
        self.emit_void(Op::PutLexVar {
            env,
            level,
            slot,
            value,
            kind,
        })
    }

    /// Emit [`Op::GetLexVar`] relative to [`EnvBase::Current`], yielding
    /// [`Ty::Any`].
    pub fn get_lex_var(&mut self, level: u16, slot: u16, kind: LexEnvKind) -> ValueId {
        self.get_lex_var_in(EnvBase::Current, level, slot, kind)
    }

    /// Emit [`Op::GetLexVar`] relative to explicit `env`, yielding [`Ty::Any`].
    pub fn get_lex_var_in(
        &mut self,
        env: EnvBase,
        level: u16,
        slot: u16,
        kind: LexEnvKind,
    ) -> ValueId {
        self.emit_val(
            Op::GetLexVar {
                env,
                level,
                slot,
                kind,
            },
            Ty::Any,
        )
    }

    /// Emit [`Op::LoadGlobalObject`], yielding [`Ty::Any`].
    pub fn load_global_object(&mut self) -> ValueId {
        self.emit_val(Op::LoadGlobalObject, Ty::Any)
    }

    /// Intern `name` and emit [`Op::TryGetGlobal`] with `default: None`,
    /// yielding [`Ty::Any`].
    pub fn try_get_global(&mut self, name: &str) -> ValueId {
        let name = self.module.sym.intern(name);
        self.emit_val(
            Op::TryGetGlobal {
                name,
                default: None,
            },
            Ty::Any,
        )
    }

    /// Intern `name` and emit [`Op::StoreGlobal`].
    pub fn store_global(&mut self, name: &str, value: ValueId) -> InstId {
        let name = self.module.sym.intern(name);
        self.emit_void(Op::StoreGlobal { name, value })
    }

    /// Emit [`Op::LoadModuleVar`] for a [`ModuleVarKind::Local`] export slot
    /// `index`, yielding [`Ty::Any`].
    pub fn load_local_module_var(&mut self, index: u32) -> ValueId {
        self.emit_val(
            Op::LoadModuleVar {
                index,
                kind: ModuleVarKind::Local,
            },
            Ty::Any,
        )
    }

    /// Emit [`Op::LoadModuleVar`] for a [`ModuleVarKind::External`] import slot
    /// `index`, yielding [`Ty::Any`].
    pub fn load_external_module_var(&mut self, index: u32) -> ValueId {
        self.emit_val(
            Op::LoadModuleVar {
                index,
                kind: ModuleVarKind::External,
            },
            Ty::Any,
        )
    }

    /// Emit [`Op::StoreModuleVar`] writing `value` into local export slot
    /// `index`.
    pub fn store_module_var(&mut self, index: u32, value: ValueId) -> InstId {
        self.emit_void(Op::StoreModuleVar { index, value })
    }

    /// Emit [`Op::RequireModule`] for `specifier`, yielding [`Ty::Any`].
    pub fn require_module(&mut self, specifier: ValueId) -> ValueId {
        self.emit_val(Op::RequireModule { specifier }, Ty::Any)
    }

    // ── Static typed compute, OOP & ETS builders (`#65`) ───────────────

    /// Emit [`Op::StaticUnary`] with result type `Ty::Static(ty.to_static_ty())`.
    pub fn static_unary(&mut self, op: StaticUnOp, ty: StaticScalarTy, src: ValueId) -> ValueId {
        self.emit_val(
            Op::StaticUnary { op, ty, src },
            Ty::Static(ty.to_static_ty()),
        )
    }

    /// Emit [`Op::StaticBinary`] with result type `Ty::Static(op.result_ty(ty).to_static_ty())`.
    pub fn static_binary(
        &mut self,
        op: StaticBinOp,
        ty: StaticScalarTy,
        lhs: ValueId,
        rhs: ValueId,
    ) -> ValueId {
        let res_ty = Ty::Static(op.result_ty(ty).to_static_ty());
        self.emit_val(Op::StaticBinary { op, ty, lhs, rhs }, res_ty)
    }

    /// Emit [`Op::StaticCompare`] with result type `Ty::Static(StaticTy::U1)`.
    pub fn static_compare(
        &mut self,
        op: StaticCmpOp,
        ty: StaticCmpTy,
        lhs: ValueId,
        rhs: ValueId,
    ) -> ValueId {
        self.emit_val(
            Op::StaticCompare { op, ty, lhs, rhs },
            Ty::Static(StaticTy::U1),
        )
    }

    /// Emit [`Op::StaticCast`] with result type `Ty::Static(to.to_static_ty())`.
    pub fn static_cast(
        &mut self,
        from: StaticScalarTy,
        to: StaticScalarTy,
        src: ValueId,
    ) -> ValueId {
        self.emit_val(
            Op::StaticCast { from, to, src },
            Ty::Static(to.to_static_ty()),
        )
    }

    /// Emit [`Op::CheckCast`] yielding narrowed reference type
    /// `Ty::Static(StaticTy::Reference(target))`.
    pub fn check_cast(&mut self, val: ValueId, target: ClassId, non_null: bool) -> ValueId {
        self.emit_val(
            Op::CheckCast {
                val,
                target,
                non_null,
            },
            Ty::Static(StaticTy::Reference(target)),
        )
    }

    /// Emit [`Op::StaticInstanceOf`] yielding `Ty::Static(StaticTy::U1)`.
    pub fn static_instance_of(&mut self, val: ValueId, target: ClassId) -> ValueId {
        self.emit_val(
            Op::StaticInstanceOf { val, target },
            Ty::Static(StaticTy::U1),
        )
    }

    /// Emit [`Op::LoadType`] with result type `ty`.
    pub fn load_type(&mut self, class: ClassId, ty: Ty) -> ValueId {
        self.emit_val(Op::LoadType { class }, ty)
    }

    /// Emit [`Op::NewObject`] yielding `Ty::Static(StaticTy::Reference(class))`.
    pub fn new_object(&mut self, class: ClassId) -> ValueId {
        self.emit_val(
            Op::NewObject { class },
            Ty::Static(StaticTy::Reference(class)),
        )
    }

    /// Emit [`Op::NewArray`] yielding `Ty::Static(StaticTy::Reference(array_class))`.
    pub fn new_array(&mut self, array_class: ClassId, len: ValueId) -> ValueId {
        self.emit_val(
            Op::NewArray { array_class, len },
            Ty::Static(StaticTy::Reference(array_class)),
        )
    }

    /// Emit [`Op::ArrayLen`] yielding `Ty::Static(StaticTy::I32)`.
    pub fn array_len(&mut self, arr: ValueId) -> ValueId {
        self.emit_val(Op::ArrayLen { arr }, Ty::Static(StaticTy::I32))
    }

    /// Emit [`Op::LoadField`], inferring the field's declared [`Ty`] from
    /// `module.classes[class].fields[field]` (`Ty::Any` fallback if out-of-bounds).
    pub fn load_field(&mut self, obj: ValueId, class: ClassId, field: FieldId) -> ValueId {
        let ty = self
            .module
            .class(class)
            .and_then(|c| c.fields.get(field.index()))
            .map_or(Ty::Any, |f| f.ty.clone());
        self.emit_val(Op::LoadField { obj, class, field }, ty)
    }

    /// Emit [`Op::StoreField`].
    pub fn store_field(
        &mut self,
        obj: ValueId,
        class: ClassId,
        field: FieldId,
        val: ValueId,
    ) -> InstId {
        self.emit_void(Op::StoreField {
            obj,
            class,
            field,
            val,
        })
    }

    /// Emit [`Op::LoadStaticField`], inferring the field's declared [`Ty`] from
    /// `module.classes[class].fields[field]` (`Ty::Any` fallback if out-of-bounds).
    pub fn load_static_field(&mut self, class: ClassId, field: FieldId) -> ValueId {
        let ty = self
            .module
            .class(class)
            .and_then(|c| c.fields.get(field.index()))
            .map_or(Ty::Any, |f| f.ty.clone());
        self.emit_val(Op::LoadStaticField { class, field }, ty)
    }

    /// Emit [`Op::StoreStaticField`].
    pub fn store_static_field(&mut self, class: ClassId, field: FieldId, val: ValueId) -> InstId {
        self.emit_void(Op::StoreStaticField { class, field, val })
    }

    /// Emit [`Op::LoadElem`] with explicit result [`Ty`] (`Ty::Static` scalar or
    /// element reference class).
    pub fn load_elem(
        &mut self,
        arr: ValueId,
        idx: ValueId,
        elem_ty: StaticElemTy,
        ty: Ty,
    ) -> ValueId {
        self.emit_val(Op::LoadElem { arr, idx, elem_ty }, ty)
    }

    /// Emit [`Op::StoreElem`].
    pub fn store_elem(
        &mut self,
        arr: ValueId,
        idx: ValueId,
        val: ValueId,
        elem_ty: StaticElemTy,
    ) -> InstId {
        self.emit_void(Op::StoreElem {
            arr,
            idx,
            val,
            elem_ty,
        })
    }

    /// Emit [`Op::CallStatic`], inferring the return [`Ty`] from `callee`'s
    /// [`Signature::return_ty`] (`Ty::Any` fallback if absent or out-of-bounds).
    pub fn call_static(&mut self, callee: FuncId, args: impl Into<Box<[ValueId]>>) -> ValueId {
        let ty = self
            .module
            .func(callee)
            .and_then(|f| f.sig.as_ref())
            .and_then(|s| s.return_ty.clone())
            .unwrap_or(Ty::Any);
        self.emit_val(
            Op::CallStatic {
                callee,
                args: args.into(),
            },
            ty,
        )
    }

    /// Emit [`Op::CallVirt`], inferring the return [`Ty`] from `callee`'s
    /// [`Signature::return_ty`] (`Ty::Any` fallback if absent or out-of-bounds).
    pub fn call_virt(
        &mut self,
        callee: FuncId,
        receiver: ValueId,
        args: impl Into<Box<[ValueId]>>,
    ) -> ValueId {
        let ty = self
            .module
            .func(callee)
            .and_then(|f| f.sig.as_ref())
            .and_then(|s| s.return_ty.clone())
            .unwrap_or(Ty::Any);
        self.emit_val(
            Op::CallVirt {
                callee,
                receiver,
                args: args.into(),
            },
            ty,
        )
    }

    /// Emit [`Op::EtsLoadByName`] with result type `ty`.
    pub fn ets_load_by_name(&mut self, obj: ValueId, field: Sym, ty: Ty) -> ValueId {
        self.emit_val(Op::EtsLoadByName { obj, field }, ty)
    }

    /// Emit [`Op::EtsStoreByName`].
    pub fn ets_store_by_name(&mut self, obj: ValueId, field: Sym, val: ValueId) -> InstId {
        self.emit_void(Op::EtsStoreByName { obj, field, val })
    }

    /// Emit [`Op::EtsCallByName`] with result type `ty`.
    pub fn ets_call_by_name(
        &mut self,
        receiver: ValueId,
        method: Sym,
        args: impl Into<Box<[ValueId]>>,
        ty: Ty,
    ) -> ValueId {
        self.emit_val(
            Op::EtsCallByName {
                receiver,
                method,
                args: args.into(),
            },
            ty,
        )
    }

    /// Emit [`Op::EtsNullCheck`].
    pub fn ets_null_check(&mut self, val: ValueId) -> InstId {
        self.emit_void(Op::EtsNullCheck { val })
    }

    /// Emit [`Op::EtsEquals`] yielding `Ty::Static(StaticTy::U1)`.
    pub fn ets_equals(&mut self, strict: bool, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.emit_val(Op::EtsEquals { strict, lhs, rhs }, Ty::Static(StaticTy::U1))
    }

    /// Emit [`Op::EtsTypeOf`] with result type `ty`.
    pub fn ets_type_of(&mut self, val: ValueId, ty: Ty) -> ValueId {
        self.emit_val(Op::EtsTypeOf { val }, ty)
    }

    /// Emit [`Op::EtsIsTrue`] yielding `Ty::Static(StaticTy::U1)`.
    pub fn ets_is_true(&mut self, val: ValueId) -> ValueId {
        self.emit_val(Op::EtsIsTrue { val }, Ty::Static(StaticTy::U1))
    }

    /// Emit [`Op::EtsNullValue`] yielding `Ty::Any`.
    pub fn ets_null_value(&mut self) -> ValueId {
        self.emit_val(Op::EtsNullValue, Ty::Any)
    }

    /// Emit [`Op::EtsIsNullValue`] yielding `Ty::Static(StaticTy::U1)`.
    pub fn ets_is_null_value(&mut self, val: ValueId) -> ValueId {
        self.emit_val(Op::EtsIsNullValue { val }, Ty::Static(StaticTy::U1))
    }

    /// Emit [`Op::EtsAsyncOp`]: emits a void instruction returning `None` for
    /// [`EtsAsyncKind::Dispatch`], and a result-producing instruction returning
    /// `Some(result)` with `ty` for `Await | Unpack | Resolve | Reject`.
    pub fn ets_async_op(
        &mut self,
        kind: EtsAsyncKind,
        arg: Option<ValueId>,
        ty: Ty,
    ) -> Option<ValueId> {
        let op = Op::EtsAsyncOp { kind, arg };
        if kind.has_result() {
            Some(self.emit_val(op, ty))
        } else {
            let _ = self.emit_void(op);
            None
        }
    }

    /// Attach a [`TryRegion`] to the function and wire deduplicated
    /// [`EdgeKind::Exceptional`] edges from every `protected` block onto each
    /// catch handler's `Block::preds`.
    pub fn add_try_region(&mut self, region: TryRegion) {
        for &prot in &region.protected {
            for catch in &region.catches {
                if let Some(handler_bb) = self.module.blocks.get_mut(catch.handler.index()) {
                    let edge = Edge {
                        from: prot,
                        kind: EdgeKind::Exceptional,
                    };
                    if !handler_bb.preds.contains(&edge) {
                        handler_bb.preds.push(edge);
                    }
                }
            }
        }
        if let Some(fd) = self.module.functions.get_mut(self.func_id.index()) {
            fd.try_regions.push(region);
        }
    }

    /// Finalize construction and return the built [`FuncId`].
    #[must_use]
    #[inline]
    pub fn finish(self) -> FuncId {
        self.func_id
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::function::Catch;
    use crate::op::{BinOp, CallKind};
    use crate::verify::verify_module;

    #[test]
    fn func_builder_diamond_phi_and_try_catch_verify_cleanly() {
        let mut module = Module::new();
        let fname = module.sym.intern("compute");
        let param_tys = vec![Ty::Any; 5]; // DYNAMIC_DEFAULT H=3 + 2 formals
        let mut b = FuncBuilder::new(
            &mut module,
            fname,
            FunctionKind::Function,
            Dialect::DynamicEcma,
            FrameAbi::DYNAMIC_DEFAULT,
            &param_tys,
        );

        let entry = b.entry_block();
        let left = b.new_block();
        let right = b.new_block();
        let join = b.new_block();
        let handler = b.new_block();

        let p_a = b.param(3).unwrap();
        let p_b = b.param(4).unwrap();
        assert_eq!(b.param(99), None);

        let flag = b.const_bool(true);
        b.cond_branch(flag, left, right);

        b.switch_to_block(left);
        let ten = b.const_i32(10);
        let sum_l = b.emit_val(
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: p_a,
                rhs: ten,
            },
            Ty::Any,
        );
        b.branch(join);

        b.switch_to_block(right);
        let msg = b.const_str("boom");
        let _ = b.const_undefined();
        let _ = b.const_null();
        let half = b.const_f64(0.5);
        let call_v = b.emit_val(
            Op::Call {
                kind: CallKind::Dynamic,
                callee: p_b,
                this: None,
                args: vec![msg, half],
            },
            Ty::Any,
        );
        b.branch(join);

        b.switch_to_block(join);
        let merged = b.emit_phi(vec![(left, sum_l), (right, call_v)], Ty::Any);
        b.ret(Some(merged));

        b.switch_to_block(handler);
        let exc = b.exception_param(Ty::Any);
        b.ret(Some(exc));

        b.add_try_region(TryRegion {
            protected: vec![right],
            catches: vec![Catch {
                handler,
                exception: exc,
                type_class: None,
            }],
        });

        let fid = b.finish();
        assert_eq!(fid, FuncId::new(0));
        assert_eq!(module.functions[0].blocks[0], entry);

        let report = verify_module(&module);
        assert!(report.is_ok(), "verify errors: {:?}", report.errors);
    }

    #[test]
    fn func_builder_out_of_bounds_cursor_is_panic_free() {
        let mut module = Module::new();
        let fname = module.sym.intern("oob_safe");
        let mut b = FuncBuilder::new(
            &mut module,
            fname,
            FunctionKind::Function,
            Dialect::DynamicEcma,
            FrameAbi::HERMES_DEFAULT,
            &[Ty::Any],
        );
        let p0 = b.param(0).unwrap();
        let entry = b.entry_block();

        // Switching to a bogus out-of-bounds `BlockId` or `ValueId` must never panic on emit:
        b.switch_to_block(BlockId::new(9_999));
        let _ = b.const_i32(42);
        let oob_mov = b.mov(ValueId::new(99_999));
        assert_eq!(b.module().value(oob_mov).map(|v| &v.ty), Some(&Ty::Any));
        let oob_dm = b.define_method(p0, "oobMethod", ValueId::new(99_999));
        assert!(matches!(
            b.module()
                .value(oob_dm)
                .and_then(|v| match v.def {
                    ValueDef::Inst(iid) => b.module().inst(iid),
                    _ => None,
                })
                .map(|i| &i.op),
            Some(Op::DefineMethod { length: 0, .. })
        ));
        let _ = b.emit_phi(vec![(entry, p0)], Ty::Any);
        let _ = b.branch(entry);
        let _ = b.ret(None);

        // Entry block was not polluted with bogus predecessor edges from OOB block:
        assert!(b.module().blocks[entry.index()].preds.is_empty());
    }

    #[test]
    fn param_count_clamps_to_u16_domain_without_overflow_or_verify_mismatch() {
        let mut module = Module::new();
        let cls = module.add_class("LPkg/LargeFrame;", "LargeFrame", ClassRole::Normal);

        // 1. `DYNAMIC_DEFAULT` (H = 3) + 65_534 formals = 65_537 -> clamped to 65_536.
        let f_near = {
            let mut b = module.build_dynamic_func(
                cls,
                "nearCap",
                FunctionKind::Function,
                FrameAbi::DYNAMIC_DEFAULT,
                65_534,
            );
            assert_eq!(b.params().len(), MAX_FUNC_PARAMS);
            assert!(b.formal_param(65_532).is_some());
            assert_eq!(b.formal_param(65_533), None);
            let last = b.param(usize::from(u16::MAX)).expect("Param(u16::MAX)");
            b.ret(Some(last));
            b.finish()
        };
        assert_eq!(module.functions[f_near.index()].params.len(), 65_536);

        // 2. `formal_arity = usize::MAX` saturates and clamps cleanly to 65_536 without panicking.
        let f_max = {
            let mut b = module.build_dynamic_func(
                cls,
                "usizeMax",
                FunctionKind::Function,
                FrameAbi::DYNAMIC_DEFAULT,
                usize::MAX,
            );
            assert_eq!(b.params().len(), MAX_FUNC_PARAMS);
            let u = b.const_undefined();
            b.ret(Some(u));
            b.finish()
        };
        assert_eq!(module.functions[f_max.index()].params.len(), 65_536);

        // 3. `build_static_func` (> 65_536 param_tys) clamps both `fd.params` and `Signature::param_tys`.
        let i32_ty = Ty::Static(StaticTy::I32);
        let over_cap_tys = vec![i32_ty.clone(); MAX_FUNC_PARAMS + 5];
        let f_static = {
            let mut b = module.build_static_func(
                cls,
                "staticOverCap",
                FunctionKind::Function,
                Modifiers::PUBLIC | Modifiers::STATIC,
                &over_cap_tys,
                Some(i32_ty),
            );
            assert_eq!(b.params().len(), MAX_FUNC_PARAMS);
            let p_last = b
                .formal_param(usize::from(u16::MAX))
                .expect("last static formal");
            b.ret(Some(p_last));
            b.finish()
        };
        let static_fd = &module.functions[f_static.index()];
        assert_eq!(static_fd.params.len(), MAX_FUNC_PARAMS);
        assert_eq!(
            static_fd.sig.as_ref().map(|s| s.param_tys.len()),
            Some(MAX_FUNC_PARAMS)
        );

        let report = verify_module(&module);
        assert!(report.is_ok(), "verify errors: {:?}", report.errors);
    }

    #[test]
    fn ergonomic_module_and_func_builder_fixture_helpers_verify_cleanly() {
        use crate::consts::ObjectEntry;
        use crate::module::{ExportDecl, ImportDecl, ModuleRequest};

        let mut module = Module::new();

        // 1. Multi-record ESM setup (`add_class`, `attach_es_module`, `build_dynamic_func`).
        let dep_cls = module.add_class("LPkg/Dep;", "Dep", ClassRole::ModuleRecord);
        let app_cls = module.add_class("LPkg/App;", "App", ClassRole::ModuleRecord);
        let typed_cls = module.add_class("LPkg/Counter;", "Counter", ClassRole::Normal);

        // Dep module: base class constructor + instance/static/accessor methods + closure.
        let base_ctor = {
            let mut b = module.build_dynamic_func(
                dep_cls,
                "BaseCtor",
                FunctionKind::Constructor,
                FrameAbi::DYNAMIC_DEFAULT,
                1,
            );
            let this_v = b.this_param().expect("DYNAMIC_DEFAULT this at params[2]");
            let init_v = b.formal_param(0).expect("formal 0 at params[3]");
            assert_eq!(b.formal_param(1), None);
            assert_eq!(b.formal_param(usize::MAX), None);
            b.store_own_prop(this_v, "seed", init_v, OwnStoreKind::OwnProp);
            b.ret(Some(this_v));
            b.finish()
        };
        let inst_run = {
            let mut b = module.build_dynamic_func(
                dep_cls,
                "run",
                FunctionKind::Function,
                FrameAbi::HERMES_DEFAULT,
                1,
            );
            let this_v = b.this_param().expect("HERMES_DEFAULT this at params[0]");
            let delta = b
                .formal_param(0)
                .expect("HERMES_DEFAULT formal 0 at params[1]");
            let prev = b.load_prop(this_v, "seed");
            let sum = b.emit_val(
                Op::BinaryOp {
                    op: BinOp::Add,
                    lhs: prev,
                    rhs: delta,
                },
                Ty::Any,
            );
            b.store_prop(this_v, "seed", sum);
            b.ret(Some(sum));
            b.finish()
        };
        let prop_getter = {
            let mut b = module.build_dynamic_func(
                dep_cls,
                "getSeed",
                FunctionKind::Getter,
                FrameAbi::DYNAMIC_DEFAULT,
                0,
            );
            let this_v = b.this_param().expect("getter this");
            let sym_seed = b.module_mut().sym.intern("seed");
            let v = b.load_prop_sym(this_v, sym_seed);
            b.ret(Some(v));
            b.finish()
        };
        let prop_setter = {
            let mut b = module.build_dynamic_func(
                dep_cls,
                "setSeed",
                FunctionKind::Setter,
                FrameAbi::DYNAMIC_DEFAULT,
                1,
            );
            let this_v = b.this_param().expect("setter this");
            let v = b.formal_param(0).expect("setter val");
            let sym_seed = b.module_mut().sym.intern("seed");
            b.store_prop_sym(this_v, sym_seed, v);
            let u = b.const_undefined();
            b.ret(Some(u));
            b.finish()
        };
        let static_create = {
            let mut b = module.build_dynamic_func(
                dep_cls,
                "create",
                FunctionKind::Async,
                FrameAbi::DYNAMIC_DEFAULT,
                1,
            );
            let this_ctor = b.this_param().expect("static receiver");
            let arg = b.formal_param(0).expect("arg");
            let inst = b.call_new(this_ctor, [arg]);
            b.ret(Some(inst));
            b.finish()
        };
        let dep_init = {
            let s_run = module.sym.intern("run");
            let s_seed = module.sym.intern("seed");
            let s_create = module.sym.intern("create");
            let mut b = module.build_dynamic_func(
                dep_cls,
                "depInit",
                FunctionKind::Function,
                FrameAbi::DYNAMIC_DEFAULT,
                0,
            );
            b.set_role(FuncRole::ModuleInit);
            // Deliberately pass a static spec before an instance spec to verify stable partitioning.
            let specs = [
                ClassMethodSpec::static_method(s_create, static_create),
                ClassMethodSpec::instance(s_run, inst_run),
                ClassMethodSpec::getter(s_seed, prop_getter),
                ClassMethodSpec::setter(s_seed, prop_setter),
                ClassMethodSpec::new(s_create, prop_getter, LitMethodKind::Getter, false)
                    .as_static(),
            ];
            let base_cls_val = b.define_class(base_ctor, None, &specs);
            b.store_module_var(0, base_cls_val);
            let exported = b.load_local_module_var(0);
            b.ret(Some(exported));
            b.finish()
        };

        let s_base = module.sym.intern("Base");
        let s_dep_spec = module.sym.intern("./dep");
        let dep_rec = module.attach_es_module(
            dep_cls,
            "./dep",
            Some(dep_init),
            EsModule {
                imports: Vec::new(),
                exports: vec![ExportDecl::Local {
                    local_name: s_base,
                    export_name: s_base,
                }],
                module_requests: Vec::new(),
            },
        );
        assert_eq!(module.classes[dep_cls.index()].module_record, Some(dep_rec));

        // 2. App module: closures, lexical scopes, objects/arrays, accessors, dynamic calls & globals.
        let child_closure_fn = {
            let mut b = module.build_dynamic_func(
                app_cls,
                "childClosure",
                FunctionKind::Arrow,
                FrameAbi::DYNAMIC_DEFAULT,
                1,
            );
            let x = b.formal_param(0).expect("x");
            let captured = b.get_lex_var(1, 0, LexEnvKind::Plain);
            let res = b.emit_val(
                Op::BinaryOp {
                    op: BinOp::Add,
                    lhs: captured,
                    rhs: x,
                },
                Ty::Any,
            );
            b.ret(Some(res));
            b.finish()
        };
        let sub_ctor = {
            let mut b = module.build_dynamic_func(
                app_cls,
                "SubCtor",
                FunctionKind::Constructor,
                FrameAbi::DYNAMIC_DEFAULT,
                1,
            );
            let this_v = b.this_param().expect("sub this");
            b.ret(Some(this_v));
            b.finish()
        };
        let app_init = {
            let cap_sym = module.sym.intern("cap");
            let k_str = module.consts.intern(Const::String(cap_sym));
            let v_num = module.consts.intern(Const::Int32(7));
            let obj_shape = module
                .consts
                .intern_object([ObjectEntry::new(k_str, v_num)]);
            let arr_shape = module.consts.intern_array([v_num]);

            let mut b = module.build_dynamic_func(
                app_cls,
                "appInit",
                FunctionKind::Function,
                FrameAbi::DYNAMIC_DEFAULT,
                0,
            );
            b.set_role(FuncRole::ModuleInit);

            let outer_env = b.new_lex_env(2, LexEnvKind::Plain);
            let inner_env =
                b.new_lex_env_with_parent(EnvBase::Value(outer_env), 1, LexEnvKind::Plain);
            let hole = b.const_hole();
            b.put_lex_var(0, 0, hole, LexEnvKind::Plain);
            let forty = b.const_i32(40);
            let forty_copy = b.mov(forty);
            assert_eq!(
                b.module().value(forty_copy).map(|v| &v.ty),
                Some(&Ty::DynPrim(DynPrim::Number))
            );
            b.put_lex_var_in(
                EnvBase::Value(outer_env),
                0,
                0,
                forty_copy,
                LexEnvKind::Plain,
            );
            let loaded_lex = b.get_lex_var_in(EnvBase::Value(outer_env), 0, 0, LexEnvKind::Plain);

            let imported_base = b.load_external_module_var(0);
            let sub_cls = b.define_class(sub_ctor, Some(imported_base), &[]);

            let df_env = b.define_func_with_env(
                child_closure_fn,
                EnvBase::Value(inner_env),
                [Capture::new(cap_sym, loaded_lex)],
                1,
            );
            let clos_env = b.alloc_closure(df_env);
            let clos_simple = b.define_closure(child_closure_fn, 1);
            let mref_val = b.const_val(Const::method_ref(inst_run));

            let obj = b.alloc_empty_object();
            let shaped_obj = b.alloc_object(obj_shape);
            let empty_arr = b.alloc_empty_array();
            let shaped_arr = b.alloc_array(arr_shape);
            let def_m = b.define_method(obj, "invoke", clos_simple);
            let _def_mref = b.define_method(obj, "invokeRef", mref_val);
            let dyn_key = b.const_str("dynamicSlot");
            b.store_prop_dyn(obj, dyn_key, shaped_arr);
            let dyn_loaded = b.load_prop_dyn(obj, dyn_key);
            let set_name_flag = b.const_bool(true);
            let get_clos = b.define_closure(prop_getter, 0);
            let set_clos = b.define_closure(prop_setter, 1);
            let _ =
                b.define_accessor_by_value(shaped_obj, dyn_key, get_clos, set_clos, set_name_flag);

            let two = b.const_i32(2);
            let c1 = b.call(clos_env, None, [two], CallKind::Dynamic);
            let c2 = b.call_direct(def_m, Some(obj), [c1]);
            let inst = b.call_new(sub_cls, [c2]);
            let m_res = b.call_method(inst, "run", [dyn_loaded, empty_arr]);

            let g_obj = b.load_global_object();
            b.store_prop(g_obj, "lastResult", m_res);
            b.store_global("cachedResult", m_res);
            let g_cached = b.try_get_global("cachedResult");
            let req_spec = b.const_str("./cjs_helper");
            let req_mod = b.require_module(req_spec);
            b.pop_lex_env();
            b.pop_lex_env();
            let final_v = b.call_method(req_mod, "wrap", [g_cached]);
            b.ret(Some(final_v));
            b.finish()
        };

        let _app_rec = module.attach_es_module(
            app_cls,
            "./app",
            Some(app_init),
            EsModule {
                imports: vec![ImportDecl::Regular {
                    local_name: s_base,
                    import_name: s_base,
                    module_request: s_dep_spec,
                }],
                exports: Vec::new(),
                module_requests: vec![ModuleRequest {
                    specifier: s_dep_spec,
                    lazy: false,
                }],
            },
        );

        // 3. `build_static_func` (`Modifiers::STATIC` with H=0 vs instance method with H=1 `this`).
        let i32_ty = Ty::Static(StaticTy::I32);
        let counter_ref_ty = Ty::Static(StaticTy::Reference(typed_cls));
        let static_add = {
            let mut b = module.build_static_func(
                typed_cls,
                "addStatic",
                FunctionKind::Function,
                Modifiers::PUBLIC | Modifiers::STATIC,
                &[i32_ty.clone(), i32_ty.clone()],
                Some(i32_ty.clone()),
            );
            assert_eq!(b.this_param(), None);
            let a = b.formal_param(0).expect("static formal 0");
            let c = b.formal_param(1).expect("static formal 1");
            let sum = b.static_binary(StaticBinOp::Add, StaticScalarTy::I32, a, c);
            b.ret(Some(sum));
            b.finish()
        };
        let _inst_bump = {
            let mut b = module.build_static_func(
                typed_cls,
                "bump",
                FunctionKind::Function,
                Modifiers::PUBLIC,
                &[counter_ref_ty.clone(), i32_ty.clone()],
                Some(i32_ty.clone()),
            );
            let this_ref = b
                .this_param()
                .expect("instance StaticArkTS this at params[0]");
            let step = b
                .formal_param(0)
                .expect("instance StaticArkTS formal 0 at params[1]");
            assert_eq!(
                b.module().value(this_ref).map(|v| &v.ty),
                Some(&counter_ref_ty)
            );
            let doubled = b.call_static(static_add, [step, step]);
            b.ret(Some(doubled));
            b.finish()
        };

        // Verify class member projection, `DefineClassData.count`, buffer-only `nonStaticNum`
        // fallback (with `member_attrs` cleared), and `DefineMethod` inferred `.length`.
        let mut projected = Vec::new();
        let mut buffer_only_is_static = Vec::new();
        let mut class_counts = Vec::new();
        for inst in &module.insts {
            inst.op.for_each_class_method(&module, |m| {
                projected.push((m.key_sym, m.func, m.kind, m.is_static, m.affiliate));
            });
            if let Op::DefineClass(cls) = &inst.op {
                class_counts.push(cls.count);
                let mut stripped = (**cls).clone();
                stripped.member_attrs.clear();
                Op::DefineClass(Box::new(stripped)).for_each_class_method(&module, |m| {
                    buffer_only_is_static.push((m.key_sym, m.func, m.is_static));
                });
            }
            if let Op::DefineMethod { length, .. } = &inst.op {
                assert_eq!(
                    *length, 1,
                    "DefineMethod must infer .length from DefineFunc"
                );
            }
        }
        assert_eq!(
            class_counts,
            vec![1, 1],
            "both BaseCtor and SubCtor declare 1 formal parameter"
        );
        assert_eq!(
            buffer_only_is_static,
            projected
                .iter()
                .map(|&(k, f, _, s, _)| (k, f, s))
                .collect::<Vec<_>>(),
            "trailing ConstView::Int32(nonStaticNum) must match member_attrs placement"
        );
        assert_eq!(
            projected,
            vec![
                (
                    Some(module.sym.intern("run")),
                    inst_run,
                    FunctionKind::Function,
                    false,
                    Some(1),
                ),
                (
                    Some(module.sym.intern("seed")),
                    prop_getter,
                    FunctionKind::Getter,
                    false,
                    Some(0),
                ),
                (
                    Some(module.sym.intern("seed")),
                    prop_setter,
                    FunctionKind::Setter,
                    false,
                    Some(1),
                ),
                (
                    Some(module.sym.intern("create")),
                    static_create,
                    FunctionKind::Function,
                    true,
                    Some(1),
                ),
                (
                    Some(module.sym.intern("create")),
                    prop_getter,
                    FunctionKind::Getter,
                    true,
                    Some(0),
                ),
            ]
        );

        let report = verify_module(&module);
        assert!(report.is_ok(), "verify errors: {:?}", report.errors);
    }
}
